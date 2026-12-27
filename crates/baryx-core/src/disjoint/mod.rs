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

use baryx_foundation::error::PhysicsError;

mod color;
#[cfg(feature = "std")]
mod counting;
mod gang;
#[cfg(feature = "std")]
pub(crate) mod resident;
#[cfg(test)]
mod tests;

pub use color::{
    BatchStates, DisjointColorSlice, for_each_dense_chunk, for_each_dense_indexed,
    for_each_dense_pair, for_each_dense_range, run_verified_color_stage,
    run_verified_color_stage_with_grain,
};
#[cfg(feature = "std")]
pub use counting::CountingSystem;
pub use gang::{GangSlices, GangWorker, run_solver_gang};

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
                let idx = decode_state_index(enc);
                if is_dynamic_state(enc) {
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
