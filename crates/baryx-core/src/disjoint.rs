//! Confined Miri-audited parallel disjoint-index state access primitive (ADR-0007).
//!
//! Downgrades `&mut [T]` to `&[UnsafeCell<T>]` via `UnsafeCell::from_mut` before worker dispatch,
//! performs raw-pointer-only gather/scatter without ever materializing overlapping `&mut T`, keeps
//! static/kinematic states physically separated in read-only memory, redirects non-dynamic scatter
//! lanes to stack-local dummy storage, validates every dynamic index in $O(N)$ with zero heap
//! churn, enforces canonical hardware FP state on every worker, and uses overflow-proof capped
//! chunk claiming immune to adversarial `TaskScheduler` implementations.

use alloc::vec::Vec;
use core::cell::UnsafeCell;
use core::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

use baryx_foundation::error::PhysicsError;
use baryx_foundation::fp_guard::DeterministicFpGuard;

use crate::scheduler::{MAX_WORKERS, TaskKind, TaskScheduler};
pub use crate::solver_sets::DisjointSlotIdx;

impl DisjointSlotIdx {
    /// Tags a dynamic slot, rejecting values already using the tag bit.
    pub const fn dynamic(index: u32) -> Result<Self, PhysicsError> {
        if index >= DYNAMIC_STATE_BIT {
            Err(PhysicsError::InvalidHandle)
        } else {
            Ok(Self(encode_dynamic_state(index)))
        }
    }
    /// Validates a read-only slot without implicitly converting a signed cache index.
    pub const fn readonly(index: u32) -> Result<Self, PhysicsError> {
        if index >= DYNAMIC_STATE_BIT {
            Err(PhysicsError::InvalidHandle)
        } else {
            Ok(Self(index))
        }
    }
    /// Underlying dense index.
    pub const fn index(self) -> usize {
        decode_state_index(self.0)
    }
    /// Whether the slot is writable.
    pub const fn is_dynamic(self) -> bool {
        is_dynamic_state(self.0)
    }
}

/// Maximum parallel graph colors in the transposed per-body `u32` mask (`0..30`, plus `31` overflow).
pub const GRAPH_COLOR_COUNT: usize = 32;

/// Exclusive upper bound for dynamic–dynamic colors (`0..24`).
pub const DYNAMIC_COLOR_COUNT: usize = 24;

/// Serial scalar overflow color index (`31`).
pub const OVERFLOW_COLOR_INDEX: usize = 31;

/// High-bit tag identifying a mutable awake dynamic body state index.
pub const DYNAMIC_STATE_BIT: u32 = 1u32 << 31;

/// Mask extracting the raw slot index from an encoded solver state index.
pub const STATE_INDEX_MASK: u32 = !DYNAMIC_STATE_BIT;

/// Encoded index pointing to `readonly[0]` (the zero-velocity static dummy body state).
pub const STATIC_DUMMY_ENCODED: u32 = 0;

/// Encodes an awake dynamic body slot index for [`DisjointBodyStates`].
#[inline(always)]
pub const fn encode_dynamic_state(awake_index: u32) -> u32 {
    DYNAMIC_STATE_BIT | awake_index
}

/// Encodes a read-only static or kinematic state index (`0` = static dummy, `1..` = kinematic).
#[inline(always)]
pub const fn encode_readonly_state(readonly_index: u32) -> u32 {
    readonly_index & STATE_INDEX_MASK
}

/// Returns `true` if `encoded` references a mutable awake dynamic body state.
#[inline(always)]
pub const fn is_dynamic_state(encoded: u32) -> bool {
    (encoded & DYNAMIC_STATE_BIT) != 0
}

/// Extracts the underlying slice index from an encoded solver state handle.
#[inline(always)]
pub const fn decode_state_index(encoded: u32) -> usize {
    (encoded & STATE_INDEX_MASK) as usize
}

/// Asserts in debug/Miri builds that all dynamic indices within a parallel batch are pairwise distinct.
#[inline]
pub fn debug_assert_disjoint_batch(indices: &[u32]) {
    #[cfg(debug_assertions)]
    {
        for i in 0..indices.len() {
            let a = indices[i];
            if !is_dynamic_state(a) {
                continue;
            }
            for &b in &indices[(i + 1)..] {
                debug_assert!(
                    a != b,
                    "duplicate dynamic state index {} detected inside parallel graph color batch",
                    decode_state_index(a)
                );
            }
        }
    }
    #[cfg(not(debug_assertions))]
    let _ = indices;
}

/// Miri-clean concurrent gather/scatter view over dynamic awake states and read-only
/// static/kinematic states.
pub struct DisjointBodyStates<'a, T: Copy> {
    dynamic: &'a [UnsafeCell<T>],
    readonly: &'a [T],
}

// SAFETY: `DisjointBodyStates` exposes mutable writes strictly through `unsafe` methods whose
// caller contract guarantees that all indices are in bounds, concurrent threads never write the
// same dynamic index, and reads never race writes on the same dynamic index. Read-only
// static/kinematic states are never mutated.
unsafe impl<T: Copy + Send + Sync> Sync for DisjointBodyStates<'_, T> {}

impl<'a, T: Copy> DisjointBodyStates<'a, T> {
    /// Constructs a disjoint view by downgrading `&'a mut [T]` into `&'a [UnsafeCell<T>]`
    /// before any parallel worker scope begins. Returns `Err(PhysicsError::InvalidHandle)` if
    /// `readonly` is empty (it must hold the static dummy state at index `0`).
    #[inline]
    pub fn try_new(dynamic: &'a mut [T], readonly: &'a [T]) -> Result<Self, PhysicsError> {
        if readonly.is_empty() {
            return Err(PhysicsError::InvalidHandle);
        }
        let len = dynamic.len();
        let ptr = UnsafeCell::from_mut(dynamic).get().cast::<UnsafeCell<T>>();
        // SAFETY: `UnsafeCell<T>` is `#[repr(transparent)]` over `T`. Deriving `ptr` from
        // `UnsafeCell::from_mut(dynamic).get()` grants interior-mutability provenance over the
        // entire slice for lifetime `'a`, identical to `libcore`'s `Cell::as_slice_of_cells`.
        let cells = unsafe { core::slice::from_raw_parts(ptr, len) };
        Ok(Self {
            dynamic: cells,
            readonly,
        })
    }

    /// Number of awake dynamic body state slots.
    #[inline(always)]
    pub fn dynamic_len(&self) -> usize {
        self.dynamic.len()
    }

    /// Number of read-only static/kinematic state slots.
    #[inline(always)]
    pub fn readonly_len(&self) -> usize {
        self.readonly.len()
    }

    /// Reads one body state by encoded index.
    ///
    /// # Safety
    /// - If `is_dynamic_state(encoded)` is `true`, `decode_state_index(encoded) < self.dynamic_len()`
    ///   must hold, and no other thread may concurrently write that dynamic slot.
    /// - Otherwise, `decode_state_index(encoded) < self.readonly_len()` must hold.
    #[inline(always)]
    pub unsafe fn read(&self, encoded: u32) -> T {
        let idx = decode_state_index(encoded);
        if is_dynamic_state(encoded) {
            debug_assert!(
                idx < self.dynamic.len(),
                "dynamic state index out of bounds"
            );
            // SAFETY: Caller guarantees bounds and exclusive access to this dynamic slot; pointer
            // comes from `&[UnsafeCell<T>]` with no active `&mut T`.
            unsafe { self.dynamic.get_unchecked(idx).get().read() }
        } else {
            debug_assert!(
                idx < self.readonly.len(),
                "readonly state index out of bounds"
            );
            // SAFETY: Caller guarantees `idx < self.readonly.len()`.
            unsafe { *self.readonly.get_unchecked(idx) }
        }
    }

    /// Writes `value` into a dynamic slot, or redirects non-dynamic writes to `dummy`.
    ///
    /// # Safety
    /// If `is_dynamic_state(encoded)` is `true`, `decode_state_index(encoded) < self.dynamic_len()`
    /// must hold, and the caller must guarantee exclusive access to that slot across all
    /// concurrently executing workers.
    #[inline(always)]
    pub unsafe fn write_if_dynamic(&self, encoded: u32, value: T, dummy: &mut T) {
        if is_dynamic_state(encoded) {
            let idx = decode_state_index(encoded);
            debug_assert!(
                idx < self.dynamic.len(),
                "dynamic state index out of bounds"
            );
            // SAFETY: Caller guarantees bounds and exclusive ownership; raw-pointer write derived
            // from `&[UnsafeCell<T>]` never materializes overlapping `&mut T`.
            unsafe {
                self.dynamic.get_unchecked(idx).get().write(value);
            }
        } else {
            *dummy = value;
        }
    }

    /// Gathers `W` body states for a wide SIMD batch.
    ///
    /// # Safety
    /// Every index in `indices` must be in bounds of its respective slice (`dynamic` or `readonly`),
    /// and no other thread may concurrently write any dynamic index present in `indices`.
    #[inline(always)]
    pub unsafe fn gather_batch<const W: usize>(&self, indices: &[u32; W]) -> [T; W]
    where
        T: Default,
    {
        let mut out = [T::default(); W];
        for lane in 0..W {
            // SAFETY: Delegated to caller's bounds and color-disjointness guarantees.
            out[lane] = unsafe { self.read(indices[lane]) };
        }
        out
    }

    /// Scatters `W` body states for a wide SIMD batch, redirecting non-dynamic/padding lanes to a
    /// stack-local dummy buffer.
    ///
    /// # Safety
    /// Every dynamic index in `indices` must be `< self.dynamic_len()`, pairwise distinct within
    /// `indices`, and disjoint from dynamic indices accessed by any other concurrently running worker.
    #[inline(always)]
    pub unsafe fn scatter_batch<const W: usize>(&self, indices: &[u32; W], values: &[T; W])
    where
        T: Default,
    {
        debug_assert_disjoint_batch(indices);
        let mut dummy = [T::default(); W];
        for lane in 0..W {
            // SAFETY: Bounds, pairwise distinctness, and cross-thread disjointness guaranteed by caller.
            unsafe {
                self.write_if_dynamic(indices[lane], values[lane], &mut dummy[lane]);
            }
        }
    }
}

/// Reusable $O(N)$ zero-allocation epoch stamp table proving every dynamic index in a color
/// batch slice is strictly unique and in bounds (sound in both Debug and Release builds).
#[derive(Clone, Debug, Default)]
pub struct DisjointVerifier {
    stamps: Vec<u32>,
    epoch: u32,
}

/// Immutable proof of bounds and exclusivity. The borrow prevents topology edits between passes.
#[derive(Debug, Clone, Copy)]
pub struct VerifiedColorPairs<'a, const W: usize> {
    dynamic_len: usize,
    readonly_len: usize,
    pairs: &'a [([u32; W], [u32; W])],
}
impl<'a, const W: usize> VerifiedColorPairs<'a, W> {
    /// Restrict a proof to a contiguous range of batches in the same color.
    pub fn subview(&self, range: core::ops::Range<usize>) -> Result<Self, PhysicsError> {
        Ok(Self {
            pairs: self.pairs.get(range).ok_or(PhysicsError::InvalidHandle)?,
            ..*self
        })
    }
    /// Number of writable slots at verification.
    pub fn dynamic_len(&self) -> usize {
        self.dynamic_len
    }
    /// Number of read-only slots at verification.
    pub fn readonly_len(&self) -> usize {
        self.readonly_len
    }
    /// Immutable packed indices covered by the proof.
    pub fn pairs(&self) -> &'a [([u32; W], [u32; W])] {
        self.pairs
    }
}

/// Owned, immutable-once-verified color index table reusable across ticks when topology is steady.
///
/// Any mutable edit through [`Self::rebuild`] clears validity before exposing the index buffer,
/// so safe callers cannot invalidate a cached proof without re-running [`Self::verify_stages`].
#[derive(Clone, Debug)]
pub struct VerifiedColorTable<const W: usize> {
    indices: Vec<([u32; W], [u32; W])>,
    stages: Vec<(usize, usize, bool)>,
    dynamic_len: usize,
    readonly_len: usize,
    valid: bool,
}
impl<const W: usize> Default for VerifiedColorTable<W> {
    fn default() -> Self {
        Self {
            indices: Vec::new(),
            stages: Vec::new(),
            dynamic_len: 0,
            readonly_len: 0,
            valid: false,
        }
    }
}
impl<const W: usize> VerifiedColorTable<W> {
    /// Clears cached verification state without releasing buffer capacity.
    #[inline]
    pub fn invalidate(&mut self) {
        self.valid = false;
    }

    /// Returns `true` if the stored proofs are valid for the given state slice lengths.
    #[inline]
    pub fn is_valid_for(&self, dynamic_len: usize, readonly_len: usize) -> bool {
        self.valid && self.dynamic_len == dynamic_len && self.readonly_len == readonly_len
    }

    /// Read-only view over all stored packed index pairs (including serial overflow stages).
    #[inline]
    pub fn indices(&self) -> &[([u32; W], [u32; W])] {
        &self.indices
    }

    /// Invalidates existing proofs and allows `fill` to repopulate the owned index buffer in place.
    pub fn rebuild<F>(&mut self, fill: F) -> Result<(), PhysicsError>
    where
        F: FnOnce(&mut Vec<([u32; W], [u32; W])>) -> Result<(), PhysicsError>,
    {
        self.valid = false;
        fill(&mut self.indices)
    }

    /// Verifies every non-overflow stage range `(start, end, verify)` once and caches the proofs.
    pub fn verify_stages(
        &mut self,
        dynamic_len: usize,
        readonly_len: usize,
        stages: &[(usize, usize, bool)],
        verifier: &mut DisjointVerifier,
    ) -> Result<(), PhysicsError> {
        self.valid = false;
        crate::check_dense_len(dynamic_len)?;
        crate::check_dense_len(readonly_len)?;
        for &(start, end, check) in stages {
            if start > end || end > self.indices.len() {
                return Err(PhysicsError::InvalidHandle);
            }
            if check && end > start {
                if readonly_len == 0 {
                    return Err(PhysicsError::InvalidHandle);
                }
                verifier.verify_pairs(dynamic_len, readonly_len, &self.indices[start..end])?;
            }
        }
        self.stages.clear();
        self.stages.extend_from_slice(stages);
        self.dynamic_len = dynamic_len;
        self.readonly_len = readonly_len;
        self.valid = true;
        Ok(())
    }

    /// Borrows a cached [`VerifiedColorPairs`] proof for `stage`, or `None` if overflow/empty/unverified.
    #[inline]
    pub fn stage_proof(&self, stage: usize) -> Option<VerifiedColorPairs<'_, W>> {
        if !self.valid {
            return None;
        }
        let &(start, end, checked) = self.stages.get(stage)?;
        if !checked || end <= start {
            return None;
        }
        Some(VerifiedColorPairs {
            dynamic_len: self.dynamic_len,
            readonly_len: self.readonly_len,
            pairs: &self.indices[start..end],
        })
    }
}

impl DisjointVerifier {
    /// Verifies one color once for reuse across all passes with the same topology.
    pub fn verify_into_batch_view<'a, const W: usize>(
        &mut self,
        dynamic_len: usize,
        readonly_len: usize,
        pairs: &'a [([u32; W], [u32; W])],
    ) -> Result<VerifiedColorPairs<'a, W>, PhysicsError> {
        crate::check_dense_len(dynamic_len)?;
        if readonly_len == 0 && !pairs.is_empty() {
            return Err(PhysicsError::InvalidHandle);
        }
        self.verify_pairs(dynamic_len, readonly_len, pairs)?;
        Ok(VerifiedColorPairs {
            dynamic_len,
            readonly_len,
            pairs,
        })
    }

    /// Extends the stamp buffer without changing the proof epoch on failure.
    pub fn try_ensure_capacity(&mut self, dynamic_len: usize) -> Result<(), PhysicsError> {
        crate::check_dense_len(dynamic_len)?;
        if self.stamps.len() < dynamic_len {
            crate::reserve_to(&mut self.stamps, dynamic_len)?;
            self.stamps.resize(dynamic_len, 0);
        }
        Ok(())
    }

    /// Verifies that every dynamic index across `pairs` is in bounds (`< dynamic_len`), every
    /// read-only index is in bounds (`< readonly_len`), and no dynamic index appears more than once.
    pub fn verify_pairs<const W: usize>(
        &mut self,
        dynamic_len: usize,
        readonly_len: usize,
        pairs: &[([u32; W], [u32; W])],
    ) -> Result<(), PhysicsError> {
        crate::check_dense_len(readonly_len)?;
        self.try_ensure_capacity(dynamic_len)?;
        self.epoch = self.epoch.wrapping_add(1);
        if self.epoch == 0 {
            self.stamps.fill(0);
            self.epoch = 1;
        }
        let stamp = self.epoch;
        for (a_arr, b_arr) in pairs {
            for &enc in a_arr.iter().chain(b_arr.iter()) {
                let slot = DisjointSlotIdx(enc);
                let idx = slot.index();
                if slot.is_dynamic() {
                    if idx >= dynamic_len || self.stamps[idx] == stamp {
                        return Err(PhysicsError::InvalidHandle);
                    }
                    self.stamps[idx] = stamp;
                } else if idx >= readonly_len {
                    return Err(PhysicsError::InvalidHandle);
                }
            }
        }
        Ok(())
    }
}

/// Scoped, verified-disjoint access to `W` body states for one side (`A` or `B`) of a batch.
///
/// Created exclusively inside [`DisjointColorSlice::for_each_batch_io`] and
/// [`DisjointColorSlice::for_each_batch_b_only_io`] after `DisjointVerifier` has proven that
/// every dynamic index across all pairs in the color is strictly unique and in bounds.
/// Deliberately non-`Copy` and non-`Clone` so Rust's borrow rules prevent overlapping reads
/// and writes on the same side.
pub struct BatchStates<'a, T: Copy, const W: usize> {
    states: &'a DisjointBodyStates<'a, T>,
    indices: &'a [u32; W],
}

impl<T: Copy, const W: usize> BatchStates<'_, T, W> {
    /// Visits each lane `0..W` in place without copying untouched fields onto the stack.
    #[inline(always)]
    pub fn visit(&self, mut f: impl FnMut(usize, &T)) {
        for lane in 0..W {
            let encoded = self.indices[lane];
            let idx = decode_state_index(encoded);
            if is_dynamic_state(encoded) {
                debug_assert!(
                    idx < self.states.dynamic.len(),
                    "dynamic state index out of bounds"
                );
                // SAFETY: `VerifiedColorPairs` guarantees bounds and that no concurrent worker
                // accesses this dynamic slot; `&self` prevents overlapping mutable scatter on
                // this same `BatchStates`.
                let slot = unsafe { &*self.states.dynamic.get_unchecked(idx).get() };
                f(lane, slot);
            } else {
                debug_assert!(
                    idx < self.states.readonly.len(),
                    "readonly state index out of bounds"
                );
                // SAFETY: `VerifiedColorPairs` guarantees `idx < self.states.readonly.len()`.
                let slot = unsafe { self.states.readonly.get_unchecked(idx) };
                f(lane, slot);
            }
        }
    }

    /// Reads one lane by value.
    #[inline(always)]
    pub fn get(&self, lane: usize) -> T {
        debug_assert!(lane < W);
        // SAFETY: `VerifiedColorPairs` guarantees bounds and exclusive access to dynamic slots.
        unsafe { self.states.read(self.indices[lane]) }
    }

    /// Updates active dynamic lanes in place, skipping inactive, static, kinematic, and padding
    /// lanes without overwriting untouched fields or allocating a dummy stack buffer.
    #[inline(always)]
    pub fn scatter_with(&mut self, active: &[bool; W], mut f: impl FnMut(usize, &mut T)) {
        debug_assert_disjoint_batch(self.indices);
        for (lane, &is_active) in active.iter().enumerate() {
            if !is_active {
                continue;
            }
            let encoded = self.indices[lane];
            if is_dynamic_state(encoded) {
                let idx = decode_state_index(encoded);
                debug_assert!(
                    idx < self.states.dynamic.len(),
                    "dynamic state index out of bounds"
                );
                // SAFETY: `VerifiedColorPairs` guarantees `idx < self.states.dynamic.len()`,
                // pairwise distinctness across both sides of the batch, and disjointness across
                // all concurrent workers. The transient `&mut T` lives only for this iteration
                // and never aliases any other reference.
                let slot = unsafe { &mut *self.states.dynamic.get_unchecked(idx).get() };
                f(lane, slot);
            }
        }
    }

    /// Updates every dynamic lane in `0..W` in place (for uniform full-active batches).
    /// Non-dynamic / padding lanes (encoded with clear dynamic bit) are skipped automatically.
    #[inline(always)]
    pub fn scatter_all_with(&mut self, mut f: impl FnMut(usize, &mut T)) {
        debug_assert_disjoint_batch(self.indices);
        for lane in 0..W {
            let encoded = self.indices[lane];
            if is_dynamic_state(encoded) {
                let idx = decode_state_index(encoded);
                debug_assert!(
                    idx < self.states.dynamic.len(),
                    "dynamic state index out of bounds"
                );
                // SAFETY: `VerifiedColorPairs` guarantees `idx < self.states.dynamic.len()`,
                // pairwise distinctness across both sides of the batch, and disjointness across
                // all concurrent workers. The transient `&mut T` lives only for this iteration
                // and never aliases any other reference.
                let slot = unsafe { &mut *self.states.dynamic.get_unchecked(idx).get() };
                f(lane, slot);
            }
        }
    }
}

/// Worker-owned slice of a verified graph color allowing `#![forbid(unsafe_code)]` crates
/// (`baryx-2d`, `baryx-3d`) to run whole-stage wide-SIMD kernels safely over disjoint states
/// and mutable constraint batches.
pub struct DisjointColorSlice<'a, T: Copy, B, const W: usize> {
    states: &'a DisjointBodyStates<'a, T>,
    pairs: &'a [([u32; W], [u32; W])],
    batches: &'a mut [B],
    batch_start: usize,
}

impl<'a, T: Copy + Default, B, const W: usize> DisjointColorSlice<'a, T, B, W> {
    /// Global batch range `[start, end)` owned by this worker.
    #[inline(always)]
    pub fn batch_range(&self) -> (usize, usize) {
        (self.batch_start, self.batch_start + self.batches.len())
    }

    /// Iterates over every batch owned by this worker, providing scoped in-place read/update
    /// views ([`BatchStates`]) for both endpoints so callers can gather only required fields
    /// and scatter back only mutated fields (e.g. velocities) without rewriting untouched state.
    #[inline(always)]
    pub fn for_each_batch_io<F>(&mut self, mut f: F)
    where
        F: FnMut(&mut B, BatchStates<'_, T, W>, BatchStates<'_, T, W>),
    {
        for (local_i, batch) in self.batches.iter_mut().enumerate() {
            let (idx_a, idx_b) = &self.pairs[self.batch_start + local_i];
            f(
                batch,
                BatchStates {
                    states: self.states,
                    indices: idx_a,
                },
                BatchStates {
                    states: self.states,
                    indices: idx_b,
                },
            );
        }
    }

    /// B-only variant of [`Self::for_each_batch_io`] when all A endpoints are known static
    /// read-only lanes.
    #[inline(always)]
    pub fn for_each_batch_b_only_io<F>(&mut self, mut f: F)
    where
        F: FnMut(&mut B, BatchStates<'_, T, W>),
    {
        for (local_i, batch) in self.batches.iter_mut().enumerate() {
            let (_idx_a, idx_b) = &self.pairs[self.batch_start + local_i];
            f(
                batch,
                BatchStates {
                    states: self.states,
                    indices: idx_b,
                },
            );
        }
    }

    /// Iterates over every batch owned by this worker, safely gathering `[T; W]` for both bodies,
    /// invoking `f(batch, &mut states_a, &mut states_b)`, and scattering back updated dynamic
    /// lanes while discarding static/kinematic/padding writes.
    #[inline(always)]
    pub fn for_each_batch<F>(&mut self, mut f: F)
    where
        F: FnMut(&mut B, &mut [T; W], &mut [T; W]),
    {
        for (local_i, batch) in self.batches.iter_mut().enumerate() {
            let (idx_a, idx_b) = &self.pairs[self.batch_start + local_i];
            // SAFETY: `run_disjoint_color_stage` proved via `DisjointVerifier` that all dynamic
            // indices across all pairs in this color are strictly unique and in bounds, and
            // capped atomic chunk claiming guarantees each chunk is visited at most once.
            let mut sa = unsafe { self.states.gather_batch(idx_a) };
            // SAFETY: Same bounds and uniqueness proof covers `idx_b`.
            let mut sb = unsafe { self.states.gather_batch(idx_b) };
            f(batch, &mut sa, &mut sb);
            // SAFETY: Same uniqueness proof; raw-pointer scatter never creates overlapping `&mut`.
            unsafe {
                self.states.scatter_batch(idx_a, &sa);
                self.states.scatter_batch(idx_b, &sb);
            }
        }
    }

    /// Iterates over every batch owned by this worker when all A endpoints are known static
    /// read-only lanes, gathering and scattering only B endpoints.
    #[inline(always)]
    pub fn for_each_batch_b_only<F>(&mut self, mut f: F)
    where
        F: FnMut(&mut B, &mut [T; W]),
    {
        for (local_i, batch) in self.batches.iter_mut().enumerate() {
            let (_idx_a, idx_b) = &self.pairs[self.batch_start + local_i];
            // SAFETY: `run_disjoint_color_stage` / `run_solver_gang` proved via
            // `DisjointVerifier` that all dynamic indices across all pairs in this color are
            // strictly unique and in bounds, and capped atomic chunk claiming guarantees each
            // chunk is visited at most once.
            let mut sb = unsafe { self.states.gather_batch(idx_b) };
            f(batch, &mut sb);
            // SAFETY: Same uniqueness proof; raw-pointer scatter never creates overlapping `&mut`.
            unsafe {
                self.states.scatter_batch(idx_b, &sb);
            }
        }
    }
}

/// Full-slice raw pointer wrapper preserving `SharedReadWrite` provenance across all `len` batches
/// (avoids narrowing provenance to a single `UnsafeCell<B>` element under Stacked/Tree Borrows).
struct SyncBatchPtr<B> {
    base: *mut B,
    len: usize,
}

// SAFETY: Access to disjoint sub-slices `[start..end)` is strictly partitioned by capped
// `AtomicUsize::fetch_update` so each chunk index `c in 0..total_chunks` is claimed at most once.
unsafe impl<B: Send> Sync for SyncBatchPtr<B> {}

impl<B> SyncBatchPtr<B> {
    #[inline(always)]
    fn from_slice(batches: &mut [B]) -> Self {
        let len = batches.len();
        // Downgrade `&mut [B]` through `UnsafeCell::from_mut` so `base` carries full-slice
        // `SharedReadWrite` provenance across the entire `[0..len)` range.
        let base = UnsafeCell::from_mut(batches).get().cast::<B>();
        Self { base, len }
    }

    /// # Safety
    /// Caller must guarantee `[start..end)` is strictly disjoint from all other live slices
    /// derived from `self` and that `start <= end <= self.len`.
    #[allow(clippy::mut_from_ref)]
    #[inline(always)]
    unsafe fn subslice_mut(&self, start: usize, end: usize) -> &mut [B] {
        debug_assert!(start <= end && end <= self.len);
        // SAFETY: `self.base` retains full-slice `SharedReadWrite` provenance for `0..self.len`;
        // caller guarantees uniqueness of `[start..end)`.
        unsafe { core::slice::from_raw_parts_mut(self.base.add(start), end - start) }
    }
}

// Ownership follows the capped claim, never an untrusted scheduler worker ID.
fn dense_ranges(
    len: usize,
    width: usize,
    kind: TaskKind,
    scheduler: &dyn TaskScheduler,
    f: impl Fn(usize, usize) + Sync,
) -> Result<(), PhysicsError> {
    if width == 0 {
        return Err(PhysicsError::InvalidParameter);
    }
    if len == 0 {
        return Ok(());
    }
    let workers = scheduler
        .worker_count()
        .clamp(1, MAX_WORKERS)
        .min(len.div_ceil(width));
    if workers <= 1 {
        let _guard = DeterministicFpGuard::enter();
        f(0, len);
        return Ok(());
    }
    let next = AtomicUsize::new(0);
    let done = AtomicUsize::new(0);
    let aborted = AtomicBool::new(false);
    struct AbortClaim<'a> {
        flag: &'a AtomicBool,
        completed: bool,
    }
    impl Drop for AbortClaim<'_> {
        fn drop(&mut self) {
            if !self.completed {
                self.flag.store(true, Ordering::Release);
            }
        }
    }
    let help = |_: usize| {
        let _guard = DeterministicFpGuard::enter();
        while !aborted.load(Ordering::Acquire) {
            let mut cur = next.load(Ordering::Relaxed);
            let claimed = loop {
                if cur >= len {
                    break None;
                }
                let next_val = cur.saturating_add(width).min(len);
                match next.compare_exchange_weak(
                    cur,
                    next_val,
                    Ordering::Relaxed,
                    Ordering::Relaxed,
                ) {
                    Ok(prev) => break Some(prev),
                    Err(actual) => cur = actual,
                }
            };
            let Some(start) = claimed else {
                break;
            };
            let end = start.saturating_add(width).min(len);
            debug_assert!(start < end && end <= len);
            let mut claim = AbortClaim {
                flag: &aborted,
                completed: false,
            };
            f(start, end);
            claim.completed = true;
            done.fetch_add(end - start, Ordering::Release);
        }
    };
    scheduler.scope_workers(kind, workers, &help);
    help(0);
    if done.load(Ordering::Acquire) != len {
        return Err(PhysicsError::InvalidHandle);
    }
    Ok(())
}

/// Visits disjoint contiguous chunks with their starting index. A serial
/// execution may coalesce all chunks. A zero chunk size is invalid.
pub fn for_each_dense_chunk<A: Send>(
    a: &mut [A],
    chunk: usize,
    kind: TaskKind,
    scheduler: &dyn TaskScheduler,
    f: impl Fn(usize, &mut [A]) + Sync,
) -> Result<(), PhysicsError> {
    let a = SyncBatchPtr::from_slice(a);
    dense_ranges(a.len, chunk, kind, scheduler, |start, end| {
        // SAFETY: dense_ranges claims each in-bounds interval exactly once,
        // joins before returning and the callback cannot retain the subslice.
        unsafe { f(start, a.subslice_mut(start, end)) }
    })
}

/// Processes two equally sized dense slices with the global base index.
pub fn for_each_dense_pair<A: Send, B: Send>(
    a: &mut [A],
    b: &mut [B],
    chunk: usize,
    kind: TaskKind,
    scheduler: &dyn TaskScheduler,
    f: impl Fn(usize, &mut [A], &mut [B]) + Sync,
) -> Result<(), PhysicsError> {
    if a.len() != b.len() {
        return Err(PhysicsError::InvalidHandle);
    }
    let b = SyncBatchPtr::from_slice(b);
    for_each_dense_chunk(a, chunk, kind, scheduler, |start, a| {
        // SAFETY: b is independently exclusively borrowed, has the same length
        // and receives exactly the unique scoped interval assigned to a.
        unsafe { f(start, a, b.subslice_mut(start, start + a.len())) }
    })
}

/// Processes three equally sized dense slices with the global base index.
pub fn for_each_dense_indexed<A: Send, B: Send, C: Send>(
    a: &mut [A],
    b: &mut [B],
    c: &mut [C],
    kind: TaskKind,
    scheduler: &dyn TaskScheduler,
    f: impl Fn(usize, &mut [A], &mut [B], &mut [C]) + Sync,
) -> Result<(), PhysicsError> {
    if a.len() != c.len() {
        return Err(PhysicsError::InvalidHandle);
    }
    let c = SyncBatchPtr::from_slice(c);
    for_each_dense_pair(a, b, 128, kind, scheduler, |start, a, b| {
        // SAFETY: c is an independent exclusive slice with the same length.
        // Each pair's unique interval is borrowed only for this invocation.
        unsafe { f(start, a, b, c.subslice_mut(start, start + a.len())) }
    })
}

/// Process corresponding dense, disjoint slices without allocating a work list.
/// The caller also drains unclaimed ranges for cooperative host schedulers.
pub fn for_each_dense_range<A: Send, B: Send, C: Send>(
    a: &mut [A],
    b: &mut [B],
    c: &mut [C],
    scheduler: &dyn TaskScheduler,
    f: impl Fn(&mut [A], &mut [B], &mut [C]) + Sync,
) -> Result<(), PhysicsError> {
    for_each_dense_indexed(
        a,
        b,
        c,
        TaskKind::FinalizeBodies,
        scheduler,
        |_, a, b, c| f(a, b, c),
    )
}

/// Safely executes a single parallel graph color stage across `scheduler` workers using
/// `DisjointBodyStates`, after proving global dynamic-index uniqueness via `verifier`.
///
/// Enforces canonical hardware FP control (`DeterministicFpGuard`) on every worker thread, uses
/// overflow-proof capped `fetch_update` chunk claiming (sound even under adversarial 32-bit
/// `TaskScheduler` implementations), and checks `total_constraints >= min_parallel_constraints`
/// before spawning workers.
#[allow(clippy::too_many_arguments)]
pub fn run_disjoint_color_stage<T, B, const W: usize, F>(
    dynamic: &mut [T],
    readonly: &[T],
    pairs: &[([u32; W], [u32; W])],
    batches: &mut [B],
    total_constraints: usize,
    verifier: &mut DisjointVerifier,
    scheduler: &dyn TaskScheduler,
    min_parallel_constraints: usize,
    worker_stage: F,
) -> Result<(), PhysicsError>
where
    T: Copy + Default + Send + Sync,
    B: Send,
    F: Fn(DisjointColorSlice<'_, T, B, W>) + Send + Sync,
{
    let proof = verifier.verify_into_batch_view(dynamic.len(), readonly.len(), pairs)?;
    run_verified_color_stage(
        dynamic,
        readonly,
        &proof,
        batches,
        total_constraints,
        scheduler,
        min_parallel_constraints,
        worker_stage,
    )
}

/// Runs a verified color, checking only slice lengths on each pass. Index storage remains borrowed.
#[allow(clippy::too_many_arguments)]
pub fn run_verified_color_stage<T, B, const W: usize, F>(
    dynamic: &mut [T],
    readonly: &[T],
    verified: &VerifiedColorPairs<'_, W>,
    batches: &mut [B],
    total_constraints: usize,
    scheduler: &dyn TaskScheduler,
    min_parallel_constraints: usize,
    worker_stage: F,
) -> Result<(), PhysicsError>
where
    T: Copy + Default + Send + Sync,
    B: Send,
    F: Fn(DisjointColorSlice<'_, T, B, W>) + Send + Sync,
{
    run_verified_color_stage_with_grain(
        dynamic,
        readonly,
        verified,
        batches,
        total_constraints,
        scheduler,
        min_parallel_constraints,
        32,
        worker_stage,
    )
}

/// As [run_verified_color_stage], with a nonzero claim size in logical constraints.
/// Claims round up to whole batches and never change the verified partition.
#[allow(clippy::too_many_arguments)]
pub fn run_verified_color_stage_with_grain<T, B, const W: usize, F>(
    dynamic: &mut [T],
    readonly: &[T],
    verified: &VerifiedColorPairs<'_, W>,
    batches: &mut [B],
    total_constraints: usize,
    scheduler: &dyn TaskScheduler,
    min_parallel_constraints: usize,
    grain: usize,
    worker_stage: F,
) -> Result<(), PhysicsError>
where
    T: Copy + Default + Send + Sync,
    B: Send,
    F: Fn(DisjointColorSlice<'_, T, B, W>) + Send + Sync,
{
    if grain == 0 {
        return Err(PhysicsError::InvalidParameter);
    }
    if verified.dynamic_len != dynamic.len() || verified.readonly_len != readonly.len() {
        return Err(PhysicsError::InvalidHandle);
    }
    let pairs = verified.pairs;
    if pairs.len() != batches.len() {
        return Err(PhysicsError::InvalidHandle);
    }
    if pairs.is_empty() {
        return Ok(());
    }
    let view = DisjointBodyStates::try_new(dynamic, readonly)?;

    let chunk = if total_constraints < min_parallel_constraints {
        batches.len()
    } else {
        // A partial tail does not change the full-batch width. Some callers
        // represent an entire narrowphase block with one scalar batch.
        let per_batch = W.max(total_constraints.div_ceil(batches.len())).max(1);
        grain.div_ceil(per_batch)
    };
    for_each_dense_chunk(
        batches,
        chunk,
        TaskKind::SolverGang,
        scheduler,
        |batch_start, batches| {
            worker_stage(DisjointColorSlice {
                states: &view,
                pairs,
                batches,
                batch_start,
            });
        },
    )
}

/// Mutable slice bundle managed by [`run_solver_gang`] across consecutive solver stages.
pub struct GangSlices<'a, T, U, A, B, C, E> {
    /// Awake dynamic body states (`len == N`).
    pub states: &'a mut [T],
    /// Read-only static dummy at `0` plus kinematic mirror in `1..=N` (`len == N + 1`).
    pub read: &'a mut [T],
    /// Per-body solver budgets (`len == N`).
    pub budgets: &'a mut [U],
    /// First constraint batch storage (e.g. contacts).
    pub s0: &'a mut [A],
    /// Second constraint batch storage (e.g. spherical joints).
    pub s1: &'a mut [B],
    /// Third constraint batch storage (e.g. general joints).
    pub s2: &'a mut [C],
    /// Caller-thread-only extra state accessible inside [`GangWorker::serial`].
    pub extra: &'a mut E,
}

/// Caller-only orchestrator. Helpers only receive a shared stage closure.
pub struct GangWorker<'a, T, U, A, B, C, E> {
    slices: GangSlices<'a, T, U, A, B, C, E>,
    runner: StageRunner<'a>,
    _not_send_sync: core::marker::PhantomData<*mut ()>,
}

struct StageRunner<'a> {
    scheduler: &'a dyn TaskScheduler,
    status: Result<(), PhysicsError>,
}

impl StageRunner<'_> {
    // Poison before calling user code so even a panic caught inside the body
    // permanently closes the gang to subsequent serial and parallel stages.
    fn stage(
        &mut self,
        run: impl FnOnce(&dyn TaskScheduler) -> Result<(), PhysicsError>,
    ) -> Result<(), PhysicsError> {
        self.status?;
        self.status = Err(PhysicsError::InvalidHandle);
        self.status = run(self.scheduler);
        self.status
    }
}

impl<T, U, A, B, C, E> GangWorker<'_, T, U, A, B, C, E>
where
    T: Copy + Default + Send + Sync,
    U: Send + Sync,
    A: Send,
    B: Send,
    C: Send,
{
    /// Runs exclusively on the caller without publishing a stage or waking helpers.
    pub fn serial<F>(&mut self, f: F) -> Result<(), PhysicsError>
    where
        F: FnOnce(
            &mut [T],
            &mut [T],
            &mut [U],
            &mut [A],
            &mut [B],
            &mut [C],
            &mut E,
        ) -> Result<(), PhysicsError>,
    {
        let s = &mut self.slices;
        self.runner
            .stage(|_| f(s.states, s.read, s.budgets, s.s0, s.s1, s.s2, s.extra))
    }

    /// Processes states, budgets and the corresponding mirror in disjoint chunks.
    pub fn for_each_dense_tri<F>(&mut self, chunk: usize, f: F) -> Result<(), PhysicsError>
    where
        F: Fn(usize, &mut [T], &mut [U], &mut [T]) + Sync,
    {
        let s = &mut self.slices;
        self.runner.stage(|scheduler| {
            let budgets = SyncBatchPtr::from_slice(s.budgets);
            let mirror = SyncBatchPtr::from_slice(&mut s.read[1..]);
            for_each_dense_chunk(
                s.states,
                chunk,
                TaskKind::SolverGang,
                scheduler,
                |start, states| {
                    let end = start + states.len();
                    // SAFETY: Both slices have the validated states length. The same
                    // unique claim covers all three and expires before the join.
                    unsafe {
                        f(
                            start,
                            states,
                            budgets.subslice_mut(start, end),
                            mirror.subslice_mut(start, end),
                        )
                    }
                },
            )
        })
    }

    /// Processes s0 in disjoint chunks with read-only access to budgets.
    pub fn for_each_dense_s0<F>(&mut self, chunk: usize, f: F) -> Result<(), PhysicsError>
    where
        F: Fn(&[U], &mut [A]) + Sync,
    {
        self.runner.stage(|scheduler| {
            let budgets = &*self.slices.budgets;
            for_each_dense_chunk(
                self.slices.s0,
                chunk,
                TaskKind::SolverGang,
                scheduler,
                |_, batches| f(budgets, batches),
            )
        })
    }

    /// Processes `s1` in parallel disjoint chunks with read-only access to `budgets`.
    pub fn for_each_dense_s1<F>(&mut self, chunk: usize, f: F) -> Result<(), PhysicsError>
    where
        F: Fn(&[U], &mut [B]) + Sync,
    {
        self.runner.stage(|scheduler| {
            let budgets = &*self.slices.budgets;
            for_each_dense_chunk(
                self.slices.s1,
                chunk,
                TaskKind::SolverGang,
                scheduler,
                |_, batches| f(budgets, batches),
            )
        })
    }

    /// Processes `s2` in parallel disjoint chunks with read-only access to `budgets`.
    pub fn for_each_dense_s2<F>(&mut self, chunk: usize, f: F) -> Result<(), PhysicsError>
    where
        F: Fn(&[U], &mut [C]) + Sync,
    {
        self.runner.stage(|scheduler| {
            let budgets = &*self.slices.budgets;
            for_each_dense_chunk(
                self.slices.s2,
                chunk,
                TaskKind::SolverGang,
                scheduler,
                |_, batches| f(budgets, batches),
            )
        })
    }

    /// Runs a verified parallel color stage over `s0[range]`.
    #[allow(clippy::too_many_arguments)]
    pub fn for_each_color_s0<const W: usize, F>(
        &mut self,
        range: core::ops::Range<usize>,
        verified: &VerifiedColorPairs<'_, W>,
        total_constraints: usize,
        min_parallel_constraints: usize,
        grain: usize,
        worker_stage: F,
    ) -> Result<(), PhysicsError>
    where
        F: Fn(DisjointColorSlice<'_, T, A, W>) + Send + Sync,
    {
        self.runner.stage(|scheduler| {
            let batches = self
                .slices
                .s0
                .get_mut(range)
                .ok_or(PhysicsError::InvalidHandle)?;
            run_verified_color_stage_with_grain(
                self.slices.states,
                self.slices.read,
                verified,
                batches,
                total_constraints,
                scheduler,
                min_parallel_constraints,
                grain,
                worker_stage,
            )
        })
    }

    /// Runs a verified parallel color stage over `s1[range]`.
    #[allow(clippy::too_many_arguments)]
    pub fn for_each_color_s1<const W: usize, F>(
        &mut self,
        range: core::ops::Range<usize>,
        verified: &VerifiedColorPairs<'_, W>,
        total_constraints: usize,
        min_parallel_constraints: usize,
        grain: usize,
        worker_stage: F,
    ) -> Result<(), PhysicsError>
    where
        F: Fn(DisjointColorSlice<'_, T, B, W>) + Send + Sync,
    {
        self.runner.stage(|scheduler| {
            let batches = self
                .slices
                .s1
                .get_mut(range)
                .ok_or(PhysicsError::InvalidHandle)?;
            run_verified_color_stage_with_grain(
                self.slices.states,
                self.slices.read,
                verified,
                batches,
                total_constraints,
                scheduler,
                min_parallel_constraints,
                grain,
                worker_stage,
            )
        })
    }

    /// Runs a verified parallel color stage over `s2[range]`.
    #[allow(clippy::too_many_arguments)]
    pub fn for_each_color_s2<const W: usize, F>(
        &mut self,
        range: core::ops::Range<usize>,
        verified: &VerifiedColorPairs<'_, W>,
        total_constraints: usize,
        min_parallel_constraints: usize,
        grain: usize,
        worker_stage: F,
    ) -> Result<(), PhysicsError>
    where
        F: Fn(DisjointColorSlice<'_, T, C, W>) + Send + Sync,
    {
        self.runner.stage(|scheduler| {
            let batches = self
                .slices
                .s2
                .get_mut(range)
                .ok_or(PhysicsError::InvalidHandle)?;
            run_verified_color_stage_with_grain(
                self.slices.states,
                self.slices.read,
                verified,
                batches,
                total_constraints,
                scheduler,
                min_parallel_constraints,
                grain,
                worker_stage,
            )
        })
    }
}

/// Runs the solver body once on the caller. A resident pool keeps helpers
/// available across stages. Other schedulers fork and join each parallel stage.
pub fn run_solver_gang<T, U, A, B, C, E, F>(
    slices: GangSlices<'_, T, U, A, B, C, E>,
    scheduler: &dyn TaskScheduler,
    body: F,
) -> Result<(), PhysicsError>
where
    T: Copy + Default + Send + Sync,
    U: Send + Sync,
    A: Send,
    B: Send,
    C: Send,
    F: FnOnce(&mut GangWorker<'_, T, U, A, B, C, E>) -> Result<(), PhysicsError>,
{
    if slices.read.len().checked_sub(1) != Some(slices.states.len())
        || slices.budgets.len() != slices.states.len()
    {
        return Err(PhysicsError::InvalidHandle);
    }
    let _fp = DeterministicFpGuard::enter();
    let run = |scheduler: &dyn TaskScheduler| {
        let mut gang = GangWorker {
            slices,
            runner: StageRunner {
                scheduler,
                status: Ok(()),
            },
            _not_send_sync: core::marker::PhantomData,
        };
        body(&mut gang)?;
        gang.runner.status
    };
    #[cfg(feature = "std")]
    if let Some(pool) = scheduler.resident_pool() {
        return pool.0.solve(run);
    }
    run(scheduler)
}

// The callback borrows solver scratch. Keep lifetime erasure and the entire join protocol
// private together so safe callers cannot retain a callback or forge a completion.
#[cfg(feature = "std")]
pub(crate) mod resident {
    use super::{DeterministicFpGuard, TaskKind, TaskScheduler};
    use alloc::{boxed::Box, sync::Arc, vec::Vec};
    use std::{
        panic::{AssertUnwindSafe, catch_unwind, resume_unwind},
        sync::{Condvar, Mutex, PoisonError, TryLockError},
        thread::{self, JoinHandle},
    };
    type Callback<'a> = dyn Fn(usize) + Send + Sync + 'a;
    type Panic = Box<dyn core::any::Any + Send>;
    #[derive(Clone, Copy)]
    struct Job {
        callback: *const Callback<'static>,
        count: usize,
        stride: usize,
        solver: bool,
    }
    use core::{
        cell::UnsafeCell,
        hint::spin_loop,
        sync::atomic::{AtomicBool, AtomicPtr, AtomicUsize, Ordering},
    };
    // The publisher and waiters use the same lock when parking. Sequentially
    // consistent registration and recheck prevent a lost notification even
    // when the publisher takes the hot path without acquiring that lock.
    #[repr(align(64))]
    #[derive(Default)]
    struct Signal {
        value: AtomicUsize,
        parked: AtomicUsize,
        lock: Mutex<()>,
        wake: Condvar,
    }
    impl Signal {
        fn warm(&self) {
            let _guard = self.lock.lock().unwrap_or_else(PoisonError::into_inner);
            self.wake.notify_all();
        }
        fn notify(&self) {
            if self.parked.load(Ordering::SeqCst) != 0 {
                let _guard = self.lock.lock().unwrap_or_else(PoisonError::into_inner);
                self.wake.notify_all();
            }
        }
        fn wait(&self, spins: usize, pending: impl Fn(usize) -> bool) -> usize {
            for _ in 0..spins {
                let v = self.value.load(Ordering::Acquire);
                if !pending(v) {
                    return v;
                }
                spin_loop();
            }
            if spins == SHORT_SPINS {
                thread::yield_now();
            }
            let mut guard = self.lock.lock().unwrap_or_else(PoisonError::into_inner);
            self.parked.fetch_add(1, Ordering::SeqCst);
            loop {
                let v = self.value.load(Ordering::SeqCst);
                if !pending(v) {
                    self.parked.fetch_sub(1, Ordering::SeqCst);
                    return v;
                }
                guard = self
                    .wake
                    .wait(guard)
                    .unwrap_or_else(PoisonError::into_inner);
            }
        }
    }
    // A sized stack descriptor. The trait object's vtable supplies the erased
    // trampoline. Its closure borrows the single partition and claim cursor.
    struct Stage<'a>(&'a Callback<'a>);
    struct GangShared<'a> {
        workers: usize,
        spins: usize,
        start: &'a Signal,
        remaining: &'a Signal,
        stage: AtomicPtr<()>,
        aborted: AtomicBool,
        done: AtomicBool,
    }
    const SHORT_SPINS: usize = 64;
    fn spin_budget(count: usize) -> usize {
        if cfg!(miri) {
            0
        } else if count
            > thread::available_parallelism()
                .map(|n| n.get())
                .unwrap_or(usize::MAX)
        {
            SHORT_SPINS
        } else {
            4096
        }
    }

    struct Arrival<'a> {
        gang: &'a GangShared<'a>,
        owner: bool,
        completed: bool,
    }
    impl Drop for Arrival<'_> {
        fn drop(&mut self) {
            let g = self.gang;
            if !self.completed {
                g.aborted.store(true, Ordering::Release);
            }
            // Aborting may stop work, but never shortens the lifetime fence.
            if g.remaining.value.fetch_sub(1, Ordering::SeqCst) == 1 {
                g.remaining.notify();
            }
            if self.owner {
                g.remaining.wait(g.spins, |n| n != 0);
                g.stage.store(core::ptr::null_mut(), Ordering::Release);
            }
        }
    }
    struct Shutdown<'a>(&'a GangShared<'a>);
    impl Drop for Shutdown<'_> {
        fn drop(&mut self) {
            self.0.done.store(true, Ordering::Release);
            self.0.wake();
        }
    }
    impl GangShared<'_> {
        fn wake(&self) {
            self.start.value.fetch_add(1, Ordering::SeqCst);
            self.start.notify();
        }
        fn help(&self, worker: usize) {
            let mut seen = 0;
            loop {
                seen = self.start.wait(self.spins, |epoch| epoch == seen);
                if self.done.load(Ordering::Acquire) {
                    return;
                }
                let mut arrival = Arrival {
                    gang: self,
                    owner: false,
                    completed: false,
                };
                let ptr = self.stage.load(Ordering::Acquire);
                // SAFETY: Only this pool's full, exclusively locked dispatch runs
                // help. Each start publishes one live Stage before advancing the
                // epoch. The caller cannot clear or drop it until every helper
                // has dropped its callback borrows and acknowledged this epoch.
                let stage = unsafe { &*ptr.cast::<Stage<'_>>() };
                (stage.0)(worker);
                arrival.completed = true;
            }
        }
    }
    // Kept private to StageRunner. Only the caller receives this scheduler.
    impl TaskScheduler for GangShared<'_> {
        fn worker_count(&self) -> usize {
            self.workers
        }
        fn scope_workers(&self, _: TaskKind, count: usize, f: &Callback<'_>) {
            let run = |id| {
                if id < count {
                    f(id);
                }
            };
            let stage = Stage(&run);
            let ptr = core::ptr::from_ref(&stage).cast_mut().cast();
            if self.aborted.load(Ordering::Acquire) {
                return;
            }
            // Reserve the single publication slot before changing the join count.
            // Only the owner has this scheduler, even for recursive dispatches.
            if self
                .stage
                .compare_exchange(
                    core::ptr::null_mut(),
                    ptr,
                    Ordering::AcqRel,
                    Ordering::Acquire,
                )
                .is_err()
            {
                return;
            }
            self.remaining.value.store(self.workers, Ordering::Relaxed);
            let mut arrival = Arrival {
                gang: self,
                owner: true,
                completed: false,
            };
            self.wake();
            run(0);
            arrival.completed = true;
            // Arrival joins before the stack descriptor expires, including unwind.
        }
    }

    #[derive(Default)]
    struct Shared {
        // Short dispatches signal and join only participating helpers.
        ready: [Signal; super::MAX_WORKERS],
        spins: usize,
        gang_signals: [Signal; 2],
        booted: Signal,
        remaining: Signal,
        shutdown: AtomicBool,
        job: UnsafeCell<Option<Job>>,
        panics: Mutex<[Option<Panic>; super::MAX_WORKERS]>,
        failed: AtomicBool,
    }
    // SAFETY: The exclusive dispatch guard serializes writes. Every helper
    // acquires the epoch before reading and releases its acknowledgement
    // after the last use. Only signalled helpers can read the job. The caller
    // joins every signalled helper before reuse, even on panic. The callback is Send + Sync.
    unsafe impl Sync for Shared {}
    // SAFETY: Only moved behind Arc, with the same publication protocol.
    unsafe impl Send for Shared {}
    pub(crate) struct Pool {
        shared: Arc<Shared>,
        threads: Vec<JoinHandle<()>>,
        dispatch: Mutex<()>,
    }
    fn execute(worker: usize, shared: &Shared, job: Job) {
        if worker >= job.stride {
            return;
        }
        let result = catch_unwind(AssertUnwindSafe(|| {
            // SAFETY: The dispatcher's stack borrow survives the join, including unwind.
            let callback = unsafe { &*job.callback };
            let _fp = DeterministicFpGuard::enter();
            for i in (worker..job.count).step_by(job.stride) {
                callback(i);
            }
        }));
        if let Err(payload) = result {
            shared.panics.lock().unwrap_or_else(PoisonError::into_inner)[worker] = Some(payload);
            shared.failed.store(true, Ordering::Release);
        }
    }
    fn run(worker: usize, shared: &Shared) {
        shared.booted.value.fetch_add(1, Ordering::SeqCst);
        shared.booted.notify();
        let mut seen = 0;
        let mut spins = 0;
        loop {
            seen = shared.ready[worker].wait(spins, |v| v == seen);
            if shared.shutdown.load(Ordering::Acquire) {
                return;
            }
            // SAFETY: One read per epoch. No subsequent publication is possible
            // until this signalled worker decrements remaining.
            if let Some(job) = unsafe { *shared.job.get() } {
                // Adjacent solver colors arrive in bursts. Bound spinning so an
                // idle pool returns to sleep after the last color.
                spins = if job.solver {
                    shared.spins
                } else {
                    shared.spins.min(480)
                };
                execute(worker, shared, job);
            }
            if shared.remaining.value.fetch_sub(1, Ordering::SeqCst) == 1 {
                shared.remaining.notify();
            }
        }
    }
    impl Pool {
        pub(crate) fn new(count: usize) -> Self {
            let count = count.clamp(1, super::MAX_WORKERS);
            let shared = Arc::new(Shared {
                spins: spin_budget(count),
                ..Default::default()
            });
            // Pre-initialize all resident OS mutex/condvar boxes (e.g., macOS OnceBox)
            // before returning so steady-state solver steps never allocate on contention.
            for park in &shared.gang_signals {
                park.warm();
            }
            shared.remaining.warm();
            for ready in &shared.ready[1..count] {
                ready.warm();
            }
            let dispatch = Mutex::new(());
            {
                let _g = dispatch.lock().unwrap_or_else(PoisonError::into_inner);
            }
            let mut threads = Vec::with_capacity(count);
            for worker in 1..count {
                let shared = shared.clone();
                let Ok(handle) = thread::Builder::new().spawn(move || run(worker, &shared)) else {
                    break;
                };
                threads.push(handle);
            }
            let spawned = threads.len();
            if spawned > 0 {
                shared.booted.wait(0, |v| v < spawned);
            }
            Self {
                threads,
                shared,
                dispatch,
            }
        }
        pub(crate) fn count(&self) -> usize {
            self.threads.len() + 1
        }
        pub(crate) fn dispatch(&self, solver: bool, count: usize, f: &Callback<'_>) {
            if count == 0 {
                return;
            }
            let stride = self.count().min(count);
            let inline = || {
                // Includes recursive calls from resident workers. Never wait on our own gang.
                for i in 0..count {
                    let _fp = DeterministicFpGuard::enter();
                    f(i);
                }
            };
            if stride == 1 {
                return inline();
            }
            let Some(exclusive) = self.try_acquire() else {
                return inline();
            };
            self.dispatch_locked(exclusive, solver, count, stride, f, || {
                for i in (0..count).step_by(stride) {
                    f(i);
                }
            });
        }
        fn try_acquire(&self) -> Option<std::sync::MutexGuard<'_, ()>> {
            match self.dispatch.try_lock() {
                Ok(guard) => Some(guard),
                Err(TryLockError::Poisoned(e)) => Some(e.into_inner()),
                Err(TryLockError::WouldBlock) => None,
            }
        }
        pub(super) fn solve<R>(&self, body: impl FnOnce(&dyn TaskScheduler) -> R) -> R {
            // The lock and the stack-local gang replace ambient TLS. Neither
            // ordinary jobs nor recursive/contended calls can inherit a gang.
            let workers = self.count();
            let Some(exclusive) = self.try_acquire().filter(|_| workers > 1) else {
                return body(&crate::scheduler::InlineScheduler);
            };
            let [start, remaining] = &self.shared.gang_signals;
            start.value.store(0, Ordering::Relaxed);
            let gang = GangShared {
                spins: self.shared.spins,
                workers,
                start,
                remaining,
                stage: AtomicPtr::default(),
                aborted: AtomicBool::new(false),
                done: AtomicBool::new(false),
            };
            self.dispatch_locked(
                exclusive,
                true,
                workers,
                workers,
                &|id| gang.help(id),
                || {
                    let _shutdown = Shutdown(&gang);
                    body(&gang)
                },
            )
        }
        fn dispatch_locked<R>(
            &self,
            exclusive: std::sync::MutexGuard<'_, ()>,
            solver: bool,
            count: usize,
            stride: usize,
            f: &Callback<'_>,
            owner: impl FnOnce() -> R,
        ) -> R {
            let _fp = DeterministicFpGuard::enter();
            let shared = &self.shared;
            // SAFETY: Only erase the lifetime. All callbacks, including worker
            // zero, run under catch_unwind. No payload is dropped before join.
            let callback =
                unsafe { core::mem::transmute::<*const Callback<'_>, *const Callback<'static>>(f) };
            let job = Job {
                callback,
                solver,
                count,
                stride,
            };
            // SAFETY: Exclusive dispatch, previous generation fully joined.
            unsafe {
                *shared.job.get() = Some(job);
            }
            shared.remaining.value.store(stride - 1, Ordering::Relaxed);
            for ready in &shared.ready[1..stride] {
                ready.value.fetch_add(1, Ordering::SeqCst);
                ready.notify();
            }
            let result = catch_unwind(AssertUnwindSafe(owner));
            let wait_spins = if solver {
                shared.spins
            } else {
                shared.spins.min(480)
            };
            shared.remaining.wait(wait_spins, |v| v != 0);
            // SAFETY: Acquire of zero joins the release sequence of every helper.
            unsafe {
                *shared.job.get() = None;
            }
            let panics = shared.failed.swap(false, Ordering::Acquire).then(|| {
                core::mem::take(&mut *shared.panics.lock().unwrap_or_else(PoisonError::into_inner))
            });
            drop(exclusive);
            match result {
                Err(payload) => resume_unwind(payload),
                Ok(value) => {
                    if let Some(payload) = panics.into_iter().flatten().flatten().next() {
                        resume_unwind(payload);
                    }
                    value
                }
            }
        }
    }
    impl Drop for Pool {
        fn drop(&mut self) {
            self.shared.shutdown.store(true, Ordering::Release);
            for ready in &self.shared.ready[1..self.count()] {
                ready.value.fetch_add(1, Ordering::SeqCst);
                ready.notify();
            }
            for t in self.threads.drain(..) {
                let _ = t.join();
            }
        }
    }
}
#[cfg(feature = "std")]
static NEXT_COUNTING_THREAD_TAG: AtomicUsize = AtomicUsize::new(1);

#[cfg(feature = "std")]
std::thread_local! {
    static COUNTING_THREAD_TAG: core::cell::Cell<usize> = const { core::cell::Cell::new(0) };
}

#[cfg(feature = "std")]
#[inline]
fn counting_thread_tag() -> usize {
    COUNTING_THREAD_TAG
        .try_with(|cell| {
            let tag = cell.get();
            if tag != 0 {
                tag
            } else {
                let next = NEXT_COUNTING_THREAD_TAG.fetch_add(1, Ordering::Relaxed);
                cell.set(next);
                next
            }
        })
        .unwrap_or(0)
}

/// Optional process-wide allocation counter for auditing disjoint worker stages.
/// Only takes effect when explicitly installed as the host global allocator.
#[cfg(feature = "std")]
#[derive(Default)]
pub struct CountingSystem {
    first_thread: AtomicUsize,
    allocations: AtomicUsize,
    reallocations: AtomicUsize,
    worker_allocations: AtomicUsize,
    worker_reallocations: AtomicUsize,
}
#[cfg(feature = "std")]
impl CountingSystem {
    /// Create an allocator backed by the native system allocator.
    pub const fn new() -> Self {
        Self {
            first_thread: AtomicUsize::new(0),
            allocations: AtomicUsize::new(0),
            reallocations: AtomicUsize::new(0),
            worker_allocations: AtomicUsize::new(0),
            worker_reallocations: AtomicUsize::new(0),
        }
    }

    #[inline]
    fn first_thread_tag(&self, current: usize) -> usize {
        let first = self.first_thread.load(Ordering::Relaxed);
        if first != 0 || current == 0 {
            return first;
        }
        match self
            .first_thread
            .compare_exchange(0, current, Ordering::AcqRel, Ordering::Acquire)
        {
            Ok(_) => current,
            Err(existing) => existing,
        }
    }

    /// Cumulative (alloc, realloc) calls across the calling thread and all worker threads,
    /// excluding concurrent harness bookkeeping on the process main thread when called from
    /// a spawned test thread.
    pub fn counts(&self) -> (usize, usize) {
        let first = self.first_thread.load(Ordering::Acquire);
        let tag = counting_thread_tag();
        if first != 0 && tag != first {
            (
                self.worker_allocations.load(Ordering::SeqCst),
                self.worker_reallocations.load(Ordering::SeqCst),
            )
        } else {
            (
                self.allocations.load(Ordering::SeqCst),
                self.reallocations.load(Ordering::SeqCst),
            )
        }
    }
}
#[cfg(feature = "std")]
// SAFETY: Every allocation and deallocation uses System, with the original
// pointer, layout and size. Atomic counters and const-initialized Copy TLS
// cannot allocate or unwind.
unsafe impl std::alloc::GlobalAlloc for CountingSystem {
    unsafe fn alloc(&self, l: std::alloc::Layout) -> *mut u8 {
        let tag = counting_thread_tag();
        let first = self.first_thread_tag(tag);
        self.allocations.fetch_add(1, Ordering::Relaxed);
        if first != 0 && tag != first {
            self.worker_allocations.fetch_add(1, Ordering::Relaxed);
        }
        // SAFETY: Forward the caller's valid layout unchanged.
        unsafe { std::alloc::System.alloc(l) }
    }
    unsafe fn dealloc(&self, p: *mut u8, l: std::alloc::Layout) {
        // SAFETY: All returned pointers originate from System with this layout.
        unsafe { std::alloc::System.dealloc(p, l) }
    }
    unsafe fn realloc(&self, p: *mut u8, l: std::alloc::Layout, n: usize) -> *mut u8 {
        let tag = counting_thread_tag();
        let first = self.first_thread_tag(tag);
        self.reallocations.fetch_add(1, Ordering::Relaxed);
        if first != 0 && tag != first {
            self.worker_reallocations.fetch_add(1, Ordering::Relaxed);
        }
        // SAFETY: Preserve the allocation's provenance, layout and requested size.
        unsafe { std::alloc::System.realloc(p, l, n) }
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    use alloc::vec;

    #[test]
    fn oversized_proofs_leave_scratch_unchanged() {
        let mut verifier = DisjointVerifier::default();
        verifier.verify_pairs::<1>(2, 1, &[]).unwrap();
        let before = verifier.clone();
        for (dynamic, readonly) in [(0x2000_0000, 1), (9, usize::MAX)] {
            assert_eq!(
                verifier.verify_pairs::<1>(dynamic, readonly, &[]),
                Err(PhysicsError::CapacityExceeded)
            );
            assert_eq!(
                verifier
                    .verify_into_batch_view::<1>(dynamic, readonly, &[])
                    .unwrap_err(),
                PhysicsError::CapacityExceeded
            );
        }
        assert!(verifier.try_ensure_capacity(usize::MAX).is_err());
        assert_eq!(verifier.stamps, before.stamps);
        assert_eq!(verifier.epoch, before.epoch);
    }

    #[test]
    fn disjoint_gather_scatter_isolates_static_and_updates_dynamic() {
        let mut dyn_states = vec![10u32, 20, 30, 40, 50, 60, 70, 80];
        let ro_states = [0u32, 999];
        let view = DisjointBodyStates::try_new(&mut dyn_states, &ro_states).unwrap();

        let indices = [
            encode_dynamic_state(0),
            STATIC_DUMMY_ENCODED,
            encode_dynamic_state(3),
            encode_readonly_state(1),
        ];

        // SAFETY: Indices 0 and 3 are distinct dynamic slots in bounds; single-threaded test.
        unsafe {
            let mut vals = view.gather_batch(&indices);
            assert_eq!(vals, [10, 0, 40, 999]);
            for v in &mut vals {
                *v += 5;
            }
            view.scatter_batch(&indices, &vals);
        }

        assert_eq!(dyn_states[0], 15);
        assert_eq!(dyn_states[3], 45);
        assert_eq!(ro_states, [0, 999]);
    }

    #[cfg(feature = "std")]
    #[test]
    fn run_disjoint_color_stage_multi_element_chunks_are_miri_clean() {
        use crate::scheduler::ScopedThreadScheduler;

        // 17 batches × 4 lanes = 68 disjoint pairs across 4 workers -> multi-element chunks!
        let mut dyn_states = vec![0u32; 136];
        let ro_states = [0u32, 5];
        let mut pairs = Vec::new();
        let mut batches = Vec::new();
        for b in 0..17u32 {
            let base = b * 8;
            let a = [
                encode_dynamic_state(base),
                encode_dynamic_state(base + 2),
                encode_dynamic_state(base + 4),
                encode_dynamic_state(base + 6),
            ];
            let c = [
                encode_dynamic_state(base + 1),
                encode_dynamic_state(base + 3),
                encode_dynamic_state(base + 5),
                encode_dynamic_state(base + 7),
            ];
            pairs.push((a, c));
            batches.push(b + 1);
        }

        let mut verifier = DisjointVerifier::default();
        let sched = ScopedThreadScheduler::new(4);
        run_disjoint_color_stage(
            &mut dyn_states,
            &ro_states,
            &pairs,
            &mut batches,
            68,
            &mut verifier,
            &sched,
            1,
            |mut slice| {
                slice.for_each_batch(|batch, sa, sb| {
                    for i in 0..4 {
                        sa[i] = *batch;
                        sb[i] = *batch * 10;
                    }
                    *batch += 100;
                });
            },
        )
        .unwrap();

        for (b, &batch_val) in batches.iter().enumerate() {
            assert_eq!(batch_val, (b as u32) + 101);
            let base = b * 8;
            for i in 0..4 {
                assert_eq!(dyn_states[base + 2 * i], (b as u32) + 1);
                assert_eq!(dyn_states[base + 2 * i + 1], ((b as u32) + 1) * 10);
            }
        }
    }

    #[cfg(feature = "std")]
    #[test]
    fn indexed_ranges_cover_partial_tail_once() {
        let pool = crate::scheduler::ResidentThreadPool::new(4);
        let mut a = [0; 263];
        let mut b = [0; 263];
        let mut c = [0; 263];
        for_each_dense_indexed(
            &mut a,
            &mut b,
            &mut c,
            TaskKind::SolverGang,
            &pool,
            |start, a, b, c| {
                for i in 0..a.len() {
                    a[i] += start + i + 1;
                    b[i] += a[i];
                    c[i] += b[i];
                }
            },
        )
        .unwrap();
        assert_eq!(a, core::array::from_fn(|i| i + 1));
        assert_eq!(a, b);
        assert_eq!(a, c);
        assert!(
            for_each_dense_pair(
                &mut a,
                &mut b[..1],
                1,
                TaskKind::SolverGang,
                &pool,
                |_, _, _| unreachable!()
            )
            .is_err()
        );
        assert!(
            for_each_dense_chunk(
                &mut a,
                0,
                TaskKind::SolverGang,
                &pool,
                |_, _| unreachable!()
            )
            .is_err()
        );
    }

    #[test]
    fn duplicate_dynamic_index_returns_typed_error_without_panicking() {
        let mut dyn_states = vec![0u32; 4];
        let ro_states = [0u32];
        let pairs = [(
            [encode_dynamic_state(1), encode_dynamic_state(1)],
            [STATIC_DUMMY_ENCODED, STATIC_DUMMY_ENCODED],
        )];
        let mut batches = [0u32];
        let mut verifier = DisjointVerifier::default();
        let res = run_disjoint_color_stage(
            &mut dyn_states,
            &ro_states,
            &pairs,
            &mut batches,
            2,
            &mut verifier,
            &crate::scheduler::InlineScheduler,
            1,
            |_| {},
        );
        assert_eq!(res, Err(PhysicsError::InvalidHandle));
    }

    #[test]
    fn logical_grain_preserves_partial_batches_and_rejects_zero() {
        let mut verifier = DisjointVerifier::default();
        let pairs = [
            ([encode_dynamic_state(0), encode_dynamic_state(1)], [0; 2]),
            ([encode_dynamic_state(2), encode_dynamic_state(3)], [0; 2]),
            ([encode_dynamic_state(4), 0], [0; 2]),
        ];
        let proof = verifier.verify_into_batch_view(5, 1, &pairs).unwrap();
        #[cfg(feature = "std")]
        let scheduler = crate::scheduler::ResidentThreadPool::new(2);
        #[cfg(not(feature = "std"))]
        let scheduler = crate::scheduler::InlineScheduler;
        for grain in [0, 1, 3, 128, usize::MAX] {
            let mut dynamic = [0; 5];
            let mut batches = [0; 3];
            let result = run_verified_color_stage_with_grain(
                &mut dynamic,
                &[1],
                &proof,
                &mut batches,
                5,
                &scheduler,
                1,
                grain,
                |mut slice| {
                    slice.for_each_batch(|batch, a, b| {
                        *batch += 1;
                        for i in 0..2 {
                            a[i] += b[i];
                        }
                    })
                },
            );
            if grain == 0 {
                assert_eq!(result, Err(PhysicsError::InvalidParameter));
                assert_eq!(dynamic, [0; 5]);
            } else {
                result.unwrap();
                assert_eq!(dynamic, [1; 5]);
                assert_eq!(batches, [1; 3]);
            }
        }
    }

    #[test]
    fn reusable_proof_rejects_changed_lengths() {
        let mut verifier = DisjointVerifier::default();
        let pairs = [
            ([encode_dynamic_state(0)], [0]),
            ([encode_dynamic_state(1)], [0]),
        ];
        let proof = verifier.verify_into_batch_view(2, 1, &pairs).unwrap();
        let mut dynamic = [0, 0];
        let mut batches = [0, 0];
        #[cfg(feature = "std")]
        let sched = crate::scheduler::ResidentThreadPool::new(2);
        #[cfg(not(feature = "std"))]
        let sched = crate::scheduler::InlineScheduler;
        for _ in 0..17 {
            run_verified_color_stage(
                &mut dynamic,
                &[2],
                &proof,
                &mut batches,
                2,
                &sched,
                1,
                |mut slice| {
                    slice.for_each_batch(|batch, a, b| {
                        a[0] += b[0];
                        *batch += 1;
                    })
                },
            )
            .unwrap();
        }
        assert_eq!(verifier.epoch, 1);
        assert_eq!(dynamic, [34, 34]);
        assert_eq!(batches, [17, 17]);
        assert_eq!(
            run_verified_color_stage(
                &mut dynamic[..1],
                &[2],
                &proof,
                &mut batches,
                2,
                &sched,
                1,
                |_| {}
            ),
            Err(PhysicsError::InvalidHandle)
        );
    }

    #[test]
    fn verified_color_table_caches_and_invalidates_cleanly() {
        let mut verifier = DisjointVerifier::default();
        let mut table = VerifiedColorTable::<2>::default();
        table
            .rebuild(|indices| {
                indices.clear();
                indices.push(([encode_dynamic_state(0), encode_dynamic_state(1)], [0; 2]));
                indices.push(([encode_dynamic_state(2), 0], [0; 2]));
                // Overflow stage with duplicate dynamic index 0 (not verified).
                indices.push(([encode_dynamic_state(0), 0], [0; 2]));
                Ok(())
            })
            .unwrap();
        assert!(!table.is_valid_for(3, 1));
        assert!(table.stage_proof(0).is_none());

        table
            .verify_stages(3, 1, &[(0, 2, true), (2, 3, false)], &mut verifier)
            .unwrap();
        assert!(table.is_valid_for(3, 1));
        assert!(!table.is_valid_for(4, 1));
        assert!(table.stage_proof(1).is_none());

        let proof = table.stage_proof(0).unwrap();
        assert_eq!(proof.pairs().len(), 2);
        let mut dynamic = [0u32; 3];
        let mut batches = [0u32; 2];
        #[cfg(feature = "std")]
        let sched = crate::scheduler::ResidentThreadPool::new(2);
        #[cfg(not(feature = "std"))]
        let sched = crate::scheduler::InlineScheduler;
        run_verified_color_stage(
            &mut dynamic,
            &[7],
            &proof,
            &mut batches,
            3,
            &sched,
            1,
            |mut s| {
                s.for_each_batch(|b, a, r| {
                    *b += 1;
                    for i in 0..2 {
                        a[i] += r[i];
                    }
                });
            },
        )
        .unwrap();
        assert_eq!(dynamic, [7, 7, 7]);
        assert_eq!(batches, [1, 1]);

        // Rebuilding with duplicate index fails verification and clears validity.
        table
            .rebuild(|indices| {
                indices[1] = ([encode_dynamic_state(0), 0], [0; 2]);
                Ok(())
            })
            .unwrap();
        assert!(!table.is_valid_for(3, 1));
        assert_eq!(
            table.verify_stages(3, 1, &[(0, 2, true)], &mut verifier),
            Err(PhysicsError::InvalidHandle)
        );
        assert!(!table.is_valid_for(3, 1));
        assert!(table.stage_proof(0).is_none());
    }

    #[cfg(feature = "std")]
    #[test]
    fn persistent_solver_gang_is_miri_clean_and_panic_safe() {
        use crate::scheduler::{InlineScheduler, ResidentThreadPool, ScopedThreadScheduler};
        let mut verifier = DisjointVerifier::default();
        // 8 batches of width 2 = 16 disjoint dynamic bodies in color 0, and 4 batches in color 1.
        let mut pairs0 = Vec::new();
        for b in 0..8u32 {
            let base = b * 4;
            pairs0.push((
                [encode_dynamic_state(base), encode_dynamic_state(base + 2)],
                [
                    encode_dynamic_state(base + 1),
                    encode_dynamic_state(base + 3),
                ],
            ));
        }
        let pairs1 = [
            ([0; 2], [encode_dynamic_state(0), encode_dynamic_state(4)]),
            ([0; 2], [encode_dynamic_state(8), encode_dynamic_state(12)]),
        ];
        let p0 = verifier.verify_into_batch_view(32, 33, &pairs0).unwrap();
        let p1 = verifier.verify_into_batch_view(32, 33, &pairs1).unwrap();

        let run_with = |sched: &dyn TaskScheduler| {
            let mut states = vec![0u32; 32];
            let mut read = vec![0u32; 33];
            let mut budgets = vec![1u32; 32];
            let mut s0 = vec![10u32; 10];
            let mut s1 = vec![0u32; 4];
            let mut s2 = vec![0u32; 2];
            let mut extra = 0usize;
            run_solver_gang(
                GangSlices {
                    states: &mut states,
                    read: &mut read,
                    budgets: &mut budgets,
                    s0: &mut s0,
                    s1: &mut s1,
                    s2: &mut s2,
                    extra: &mut extra,
                },
                sched,
                |gang| {
                    for step in 0..3u32 {
                        gang.for_each_dense_tri(4, |base, st, bg, mirror| {
                            for (i, ((v, b), m)) in st.iter_mut().zip(bg).zip(mirror).enumerate() {
                                *v += *b + step;
                                *m = (base + i) as u32;
                            }
                        })?;
                        // Parallel color stage over s0[0..8]
                        gang.for_each_color_s0(0..8, &p0, 16, 1, 2, |mut slice| {
                            slice.for_each_batch(|batch, a, b| {
                                for i in 0..2 {
                                    a[i] += *batch;
                                    b[i] += *batch;
                                }
                                *batch += 1;
                            });
                        })?;
                        // Two consecutive serial stages coalesce with zero barrier in between.
                        gang.serial(|st, _, _, _, _, _, ex| {
                            st[0] += 1;
                            *ex += 1;
                            Ok(())
                        })?;
                        gang.for_each_color_s0(8..10, &p1, 4, 100, 2, |mut slice| {
                            slice.for_each_batch_b_only(|batch, b| {
                                for item in b.iter_mut() {
                                    *item += 2;
                                }
                                *batch += 1;
                            });
                        })?;
                        // Dense refresh stage reading budgets & mutating s0
                        gang.for_each_dense_s0(2, |bg, batches| {
                            for b in batches {
                                *b += bg[0];
                            }
                        })?;
                    }
                    Ok(())
                },
            )
            .unwrap();
            (states, read, s0, extra)
        };

        let expected = run_with(&InlineScheduler);
        assert_eq!(run_with(&ScopedThreadScheduler::new(4)), expected);
        let pool = ResidentThreadPool::new(4);
        assert_eq!(run_with(&pool), expected);

        // Verify worker panic propagates cleanly without hanging peer workers.
        let mut states = vec![0u32; 32];
        let mut read = vec![0u32; 33];
        let mut budgets = vec![1u32; 32];
        let mut s0 = vec![0u32; 8];
        let mut s1 = vec![0u32; 0];
        let mut s2 = vec![0u32; 0];
        let mut extra = ();
        let panic = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            let _ = run_solver_gang(
                GangSlices {
                    states: &mut states,
                    read: &mut read,
                    budgets: &mut budgets,
                    s0: &mut s0,
                    s1: &mut s1,
                    s2: &mut s2,
                    extra: &mut extra,
                },
                &pool,
                |gang| {
                    gang.for_each_dense_tri(4, |base, _, _, _| {
                        if base == 8 {
                            panic!("synthetic worker panic");
                        }
                    })?;
                    gang.for_each_dense_s0(2, |_, _| {})
                },
            );
        }));
        assert!(panic.is_err());
        // Pool remains reusable after a gang panic.
        assert_eq!(run_with(&pool), expected);
    }

    #[test]
    fn first_stage_error_survives_an_ignored_result() {
        let result = run_solver_gang(
            GangSlices {
                states: &mut [0u32],
                read: &mut [0; 2],
                budgets: &mut [()],
                s0: &mut [()],
                s1: &mut [()],
                s2: &mut [()],
                extra: &mut (),
            },
            &crate::scheduler::InlineScheduler,
            |gang| {
                let _ = gang.for_each_dense_s1(0, |_, _| panic!("invalid chunk"));
                assert_eq!(
                    gang.serial(|_, _, _, _, _, _, _| panic!("after abort")),
                    Err(PhysicsError::InvalidParameter)
                );
                Ok(())
            },
        );
        assert_eq!(result, Err(PhysicsError::InvalidParameter));
    }

    #[cfg(feature = "std")]
    #[test]
    fn gang_owner_is_thread_local_and_runs_once() {
        use std::{cell::Cell, rc::Rc};
        type Worker = GangWorker<'static, u32, u32, (), (), (), ()>;
        trait AmbiguousIfSend<A> {
            fn check() {}
        }
        impl<T> AmbiguousIfSend<()> for T {}
        impl<T: Send> AmbiguousIfSend<u8> for T {}
        let _ = <Worker as AmbiguousIfSend<_>>::check;
        trait AmbiguousIfSync<A> {
            fn check() {}
        }
        impl<T> AmbiguousIfSync<()> for T {}
        impl<T: Sync> AmbiguousIfSync<u8> for T {}
        let _ = <Worker as AmbiguousIfSync<_>>::check;

        let pool = crate::scheduler::ResidentThreadPool::new(3);
        let mut extra = Rc::new(Cell::new(0u32));
        let local = extra.clone();
        let caller = std::thread::current().id();
        run_solver_gang(
            GangSlices {
                states: &mut [0u32; 6],
                read: &mut [0; 7],
                budgets: &mut [(); 6],
                s0: &mut [(); 0],
                s1: &mut [(); 0],
                s2: &mut [(); 0],
                extra: &mut extra,
            },
            &pool,
            move |gang| {
                assert_eq!(caller, std::thread::current().id());
                drop(local);
                gang.for_each_dense_tri(1, |_, s, _, _| s.fill(1))?;
                gang.serial(|s, _, _, _, _, _, e| {
                    e.set(e.get() + s.iter().sum::<u32>());
                    Ok(())
                })
            },
        )
        .unwrap();
        assert_eq!(extra.get(), 6);
    }

    #[cfg(feature = "std")]
    #[test]
    fn gang_panics_join_every_chunk_and_poison_serial() {
        use std::{
            panic::{AssertUnwindSafe, catch_unwind},
            sync::Barrier,
            thread,
        };
        let pool = crate::scheduler::ResidentThreadPool::new(3);
        assert_eq!(pool.worker_count(), 3);
        let caller = thread::current().id();
        let pairs = core::array::from_fn::<_, 3, _>(|i| ([0], [encode_dynamic_state(i as u32)]));
        let proof = DisjointVerifier::default()
            .verify_into_batch_view(3, 4, &pairs)
            .unwrap();
        for color in [false, true] {
            for panic_on_owner in [false, true] {
                let entered = Barrier::new(3);
                let failed = AtomicBool::new(false);
                let finished = AtomicUsize::new(0);
                let mut checked = false;
                let work = |slot: &mut u32| {
                    entered.wait();
                    if (caller == thread::current().id()) == panic_on_owner
                        && !failed.swap(true, Ordering::AcqRel)
                    {
                        panic!("stage failure");
                    }
                    thread::yield_now();
                    *slot += 1;
                    finished.fetch_add(1, Ordering::Release);
                };
                let result = catch_unwind(AssertUnwindSafe(|| {
                    run_solver_gang(
                        GangSlices {
                            states: &mut [0u32; 3],
                            read: &mut [0; 4],
                            budgets: &mut [(); 3],
                            s0: &mut [0u32; 3],
                            s1: &mut [(); 0],
                            s2: &mut [(); 0],
                            extra: &mut (),
                        },
                        &pool,
                        |gang| {
                            let stage = catch_unwind(AssertUnwindSafe(|| {
                                if color {
                                    gang.for_each_color_s0(0..3, &proof, 3, 1, 1, |mut view| {
                                        view.for_each_batch_b_only(|slot, _| work(slot));
                                    })
                                } else {
                                    gang.for_each_dense_tri(1, |_, s, _, _| work(&mut s[0]))
                                }
                            }));
                            assert_eq!(stage.is_err(), panic_on_owner);
                            assert!(!matches!(stage, Ok(Ok(()))));
                            assert_eq!(finished.load(Ordering::Acquire), 2);
                            assert!(
                                gang.serial(|_, _, _, _, _, _, _| panic!("entered serial"))
                                    .is_err()
                            );
                            assert!(
                                gang.for_each_dense_s0(1, |_, _| panic!("entered dense"))
                                    .is_err()
                            );
                            checked = true;
                            Ok(())
                        },
                    )
                }));
                assert!(checked);
                assert_eq!(result.is_err(), !panic_on_owner);
                assert!(!matches!(result, Ok(Ok(()))));
            }
        }
    }

    #[test]
    fn batch_io_updates_only_selected_fields_and_preserves_untouched_tail() {
        #[derive(Clone, Copy, Debug, Default, PartialEq)]
        struct SplitState {
            vel: [f32; 2],
            pose_sentinel: u64,
        }
        let mut dynamic: Vec<SplitState> = (0..12)
            .map(|i| SplitState {
                vel: [i as f32, -(i as f32)],
                pose_sentinel: 0xDEAD_BEEF_0000_0000 | (i as u64),
            })
            .collect();
        let readonly = [
            SplitState {
                vel: [0.0, 0.0],
                pose_sentinel: 0xAAAA,
            },
            SplitState {
                vel: [100.0, 200.0],
                pose_sentinel: 0xBBBB,
            },
        ];
        // Mix dynamic-dynamic, kinematic-dynamic, and static-dummy padding lanes.
        let pairs: [([u32; 4], [u32; 4]); 2] = [
            (
                [
                    encode_dynamic_state(0),
                    encode_dynamic_state(2),
                    encode_readonly_state(1),
                    STATIC_DUMMY_ENCODED,
                ],
                [
                    encode_dynamic_state(1),
                    encode_dynamic_state(3),
                    encode_dynamic_state(4),
                    STATIC_DUMMY_ENCODED,
                ],
            ),
            (
                [
                    encode_dynamic_state(5),
                    encode_dynamic_state(7),
                    encode_dynamic_state(9),
                    encode_dynamic_state(11),
                ],
                [
                    encode_dynamic_state(6),
                    encode_dynamic_state(8),
                    encode_dynamic_state(10),
                    encode_readonly_state(1),
                ],
            ),
        ];
        let mut verifier = DisjointVerifier::default();
        let proof = verifier
            .verify_into_batch_view(dynamic.len(), readonly.len(), &pairs)
            .unwrap();
        let mut batches = [([true, false, true, false], 10.0f32), ([true; 4], 20.0f32)];
        run_verified_color_stage_with_grain(
            &mut dynamic,
            &readonly,
            &proof,
            &mut batches,
            8,
            &crate::scheduler::InlineScheduler,
            1,
            4,
            |mut slice| {
                slice.for_each_batch_io(|(active, delta), mut a, mut b| {
                    let mut va = [[0.0f32; 2]; 4];
                    let mut vb = [[0.0f32; 2]; 4];
                    a.visit(|i, st| va[i] = st.vel);
                    b.visit(|i, st| vb[i] = st.vel);
                    let all = active.iter().all(|&x| x);
                    if all {
                        a.scatter_all_with(|i, st| st.vel[0] = va[i][0] + *delta);
                        b.scatter_all_with(|i, st| st.vel[1] = vb[i][1] - *delta);
                    } else {
                        a.scatter_with(active, |i, st| st.vel[0] = va[i][0] + *delta);
                        b.scatter_with(active, |i, st| st.vel[1] = vb[i][1] - *delta);
                    }
                });
            },
        )
        .unwrap();
        // Verify untouched pose_sentinel on every dynamic slot.
        for (i, st) in dynamic.iter().enumerate() {
            assert_eq!(st.pose_sentinel, 0xDEAD_BEEF_0000_0000 | (i as u64));
        }
        // Batch 0: lane 0 active (dyn 0, dyn 1), lane 1 inactive (dyn 2, dyn 3 untouched),
        // lane 2 active (readonly 1, dyn 4), lane 3 inactive dummy.
        assert_eq!(dynamic[0].vel, [10.0, 0.0]);
        assert_eq!(dynamic[1].vel, [1.0, -11.0]);
        assert_eq!(dynamic[2].vel, [2.0, -2.0]);
        assert_eq!(dynamic[3].vel, [3.0, -3.0]);
        assert_eq!(dynamic[4].vel, [4.0, -14.0]);
        // Batch 1: all active, delta = 20.0.
        assert_eq!(dynamic[5].vel, [25.0, -5.0]);
        assert_eq!(dynamic[6].vel, [6.0, -26.0]);
        assert_eq!(dynamic[11].vel, [31.0, -11.0]);

        // Also test B-only path under multi-threaded resident pool when std is enabled.
        let pairs_b: [([u32; 4], [u32; 4]); 2] = [
            (
                [STATIC_DUMMY_ENCODED; 4],
                [
                    encode_dynamic_state(0),
                    encode_dynamic_state(1),
                    encode_dynamic_state(2),
                    encode_dynamic_state(3),
                ],
            ),
            (
                [STATIC_DUMMY_ENCODED; 4],
                [
                    encode_dynamic_state(4),
                    encode_dynamic_state(5),
                    STATIC_DUMMY_ENCODED,
                    STATIC_DUMMY_ENCODED,
                ],
            ),
        ];
        let mut read_mut = vec![SplitState::default(); dynamic.len() + 1];
        let proof_b = verifier
            .verify_into_batch_view(dynamic.len(), read_mut.len(), &pairs_b)
            .unwrap();
        let mut budgets = vec![(); dynamic.len()];
        let mut s0 = [1.0f32, 2.0f32];
        #[cfg(feature = "std")]
        let sched = crate::scheduler::ResidentThreadPool::new(2);
        #[cfg(not(feature = "std"))]
        let sched = crate::scheduler::InlineScheduler;
        run_solver_gang(
            GangSlices {
                states: &mut dynamic,
                read: &mut read_mut,
                budgets: &mut budgets,
                s0: &mut s0,
                s1: &mut [(); 0],
                s2: &mut [(); 0],
                extra: &mut (),
            },
            &sched,
            |gang| {
                gang.for_each_color_s0(0..2, &proof_b, 6, 1, 4, |mut slice| {
                    slice.for_each_batch_b_only_io(|delta, mut b| {
                        let mut v0 = [0.0f32; 4];
                        b.visit(|i, st| v0[i] = st.vel[0]);
                        b.scatter_all_with(|i, st| st.vel[0] = v0[i] + *delta);
                    });
                })
            },
        )
        .unwrap();
        assert_eq!(dynamic[0].vel[0], 11.0);
        assert_eq!(dynamic[2].vel[0], 3.0);
        assert_eq!(dynamic[4].vel[0], 6.0);
        assert_eq!(dynamic[5].vel[0], 27.0);
        for (i, st) in dynamic.iter().enumerate() {
            assert_eq!(st.pose_sentinel, 0xDEAD_BEEF_0000_0000 | (i as u64));
        }
    }

    #[cfg(feature = "std")]
    #[test]
    fn counting_system_isolates_first_thread_from_spawned_workers() {
        use std::alloc::{GlobalAlloc, Layout};

        let counter = CountingSystem::new();
        let layout = Layout::from_size_align(16, 8).unwrap();

        // First allocation claims this thread as the harness/main thread.
        // SAFETY: Valid non-zero layout allocated and immediately freed via `counter`.
        unsafe {
            let ptr = counter.alloc(layout);
            assert!(!ptr.is_null());
            let ptr = counter.realloc(ptr, layout, 32);
            assert!(!ptr.is_null());
            counter.dealloc(ptr, Layout::from_size_align(32, 8).unwrap());
        }
        assert_eq!(counter.counts(), (1, 1));

        std::thread::scope(|scope| {
            let child = scope.spawn(|| {
                // Spawned test thread sees zero prior harness allocations.
                assert_eq!(counter.counts(), (0, 0));

                // Allocations on the test thread itself are counted.
                // SAFETY: Valid non-zero layout allocated and immediately freed via `counter`.
                unsafe {
                    let ptr = counter.alloc(layout);
                    assert!(!ptr.is_null());
                    counter.dealloc(ptr, layout);
                }
                assert_eq!(counter.counts(), (1, 0));

                // Allocations on nested worker threads are also counted.
                std::thread::scope(|inner| {
                    inner.spawn(|| {
                        // SAFETY: Valid non-zero layout allocated and freed via `counter`.
                        unsafe {
                            let ptr = counter.alloc(layout);
                            assert!(!ptr.is_null());
                            let ptr = counter.realloc(ptr, layout, 32);
                            assert!(!ptr.is_null());
                            counter.dealloc(ptr, Layout::from_size_align(32, 8).unwrap());
                        }
                    });
                });
                assert_eq!(counter.counts(), (2, 1));
            });

            // Concurrent allocations on the first/harness thread must not pollute the child.
            // SAFETY: Valid non-zero layout allocated and immediately freed via `counter`.
            unsafe {
                let ptr = counter.alloc(layout);
                assert!(!ptr.is_null());
                counter.dealloc(ptr, layout);
            }
            child.join().unwrap();
        });

        // Calling counts() from the first thread still reports all process allocations.
        assert_eq!(counter.counts(), (4, 2));
    }
}
