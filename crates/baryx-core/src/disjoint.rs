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
use core::sync::atomic::{AtomicUsize, Ordering};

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
    let help = |_: usize| {
        let _guard = DeterministicFpGuard::enter();
        loop {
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
            f(start, end);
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

// The callback borrows solver scratch. Keep lifetime erasure and the entire join protocol
// private together so safe callers cannot retain a callback or forge a completion.
#[cfg(feature = "std")]
pub(crate) mod resident {
    use super::DeterministicFpGuard;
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
        sync::atomic::{AtomicBool, AtomicUsize, Ordering},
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
    #[derive(Default)]
    struct Shared {
        // Short dispatches signal and join only participating helpers.
        ready: [Signal; super::MAX_WORKERS],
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
            for i in (worker..job.count).step_by(job.stride) {
                let _fp = DeterministicFpGuard::enter();
                callback(i);
            }
        }));
        if let Err(payload) = result {
            shared.panics.lock().unwrap_or_else(PoisonError::into_inner)[worker] = Some(payload);
            shared.failed.store(true, Ordering::Release);
        }
    }
    fn run(worker: usize, shared: &Shared) {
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
                spins = if job.solver && !cfg!(miri) { 2048 } else { 480 };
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
            let shared = Arc::new(Shared::default());
            let mut threads = Vec::with_capacity(count);
            for worker in 1..count {
                let shared = shared.clone();
                let Ok(handle) = thread::Builder::new().spawn(move || run(worker, &shared)) else {
                    break;
                };
                threads.push(handle);
            }
            Self {
                threads,
                shared,
                dispatch: Mutex::new(()),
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
            let exclusive = match self.dispatch.try_lock() {
                Ok(guard) => guard,
                Err(TryLockError::Poisoned(e)) => e.into_inner(),
                Err(TryLockError::WouldBlock) => return inline(),
            };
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
            execute(0, shared, job);
            shared.remaining.wait(480, |v| v != 0);
            // SAFETY: Acquire of zero joins the release sequence of every helper.
            unsafe {
                *shared.job.get() = None;
            }
            if !shared.failed.swap(false, Ordering::Acquire) {
                return;
            }
            let panics =
                core::mem::take(&mut *shared.panics.lock().unwrap_or_else(PoisonError::into_inner));
            drop(exclusive);
            let panic = panics.into_iter().flatten().next();
            if let Some(payload) = panic {
                resume_unwind(payload);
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
/// Optional process-wide allocation counter for auditing disjoint worker stages.
/// Only takes effect when explicitly installed as the host global allocator.
#[cfg(feature = "std")]
#[derive(Default)]
pub struct CountingSystem {
    allocations: AtomicUsize,
    reallocations: AtomicUsize,
}
#[cfg(feature = "std")]
impl CountingSystem {
    /// Create an allocator backed by the native system allocator.
    pub const fn new() -> Self {
        Self {
            allocations: AtomicUsize::new(0),
            reallocations: AtomicUsize::new(0),
        }
    }
    /// Cumulative (alloc, realloc) calls across all workers.
    pub fn counts(&self) -> (usize, usize) {
        (
            self.allocations.load(Ordering::SeqCst),
            self.reallocations.load(Ordering::SeqCst),
        )
    }
}
#[cfg(feature = "std")]
// SAFETY: Every allocation and deallocation uses System, with the original
// pointer, layout and size. Atomic counters cannot allocate or unwind.
unsafe impl std::alloc::GlobalAlloc for CountingSystem {
    unsafe fn alloc(&self, l: std::alloc::Layout) -> *mut u8 {
        self.allocations.fetch_add(1, Ordering::Relaxed);
        // SAFETY: Forward the caller's valid layout unchanged.
        unsafe { std::alloc::System.alloc(l) }
    }
    unsafe fn dealloc(&self, p: *mut u8, l: std::alloc::Layout) {
        // SAFETY: All returned pointers originate from System with this layout.
        unsafe { std::alloc::System.dealloc(p, l) }
    }
    unsafe fn realloc(&self, p: *mut u8, l: std::alloc::Layout, n: usize) -> *mut u8 {
        self.reallocations.fetch_add(1, Ordering::Relaxed);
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
}
