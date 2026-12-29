//! Scoped access to verified color batches and disjoint dense chunks.

use super::{
    DisjointBodyStates, VerifiedColorPairs, debug_assert_disjoint_batch, decode_state_index,
    is_dynamic_state,
};
use crate::scheduler::{MAX_WORKERS, TaskKind, TaskScheduler};
use baryx_foundation::{error::PhysicsError, fp_guard::DeterministicFpGuard};
use core::cell::UnsafeCell;
use core::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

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
            // SAFETY: `run_verified_color_stage_with_grain` proved via `DisjointVerifier` that all dynamic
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
use super::gang::Schedule;

fn dense_ranges(
    len: usize,
    width: usize,
    kind: TaskKind,
    schedule: Schedule<'_>,
    f: impl Fn(usize, usize) + Sync,
) -> Result<(), PhysicsError> {
    if width == 0 {
        return Err(PhysicsError::InvalidParameter);
    }
    if len == 0 {
        return Ok(());
    }
    let scheduler = schedule.scheduler;
    let workers = scheduler
        .worker_count()
        .clamp(1, MAX_WORKERS)
        .min(len.div_ceil(width));
    if workers <= 1 {
        let _guard = DeterministicFpGuard::enter();
        f(0, len);
        return Ok(());
    }
    #[cfg(feature = "std")]
    if schedule.contiguous
        && let Some(pool) = schedule.resident
    {
        // Each resident ID occurs once. Partition by quotient and remainder
        // so even a ZST slice of length usize::MAX cannot overflow.
        let (size, extra) = (len / workers, len % workers);
        let ok = pool.partition(workers, &|id| {
            let start = id * size + id.min(extra);
            let end = start + size + usize::from(id < extra);
            debug_assert!(id < workers && start < end && end <= len);
            let _guard = DeterministicFpGuard::enter();
            f(start, end);
        });
        return if ok {
            Ok(())
        } else {
            Err(PhysicsError::InvalidHandle)
        };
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
    if done.load(Ordering::Acquire) != len {
        help(0);
        if done.load(Ordering::Acquire) != len {
            return Err(PhysicsError::InvalidHandle);
        }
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
    dense(a, chunk, kind, Schedule::external(scheduler), f)
}

pub(super) fn dense<A: Send>(
    a: &mut [A],
    chunk: usize,
    kind: TaskKind,
    scheduler: Schedule<'_>,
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
    pair(a, b, chunk, kind, Schedule::external(scheduler), f)
}

pub(super) fn pair<A: Send, B: Send>(
    a: &mut [A],
    b: &mut [B],
    chunk: usize,
    kind: TaskKind,
    scheduler: Schedule<'_>,
    f: impl Fn(usize, &mut [A], &mut [B]) + Sync,
) -> Result<(), PhysicsError> {
    if a.len() != b.len() {
        return Err(PhysicsError::InvalidHandle);
    }
    let b = SyncBatchPtr::from_slice(b);
    dense(a, chunk, kind, scheduler, |start, a| {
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
    for_each_dense_triple(a, b, c, 128, kind, scheduler, f)
}

pub(super) fn for_each_dense_triple<A: Send, B: Send, C: Send>(
    a: &mut [A],
    b: &mut [B],
    c: &mut [C],
    chunk: usize,
    kind: TaskKind,
    scheduler: &dyn TaskScheduler,
    f: impl Fn(usize, &mut [A], &mut [B], &mut [C]) + Sync,
) -> Result<(), PhysicsError> {
    triple(a, b, c, chunk, kind, Schedule::external(scheduler), f)
}

pub(super) fn triple<A: Send, B: Send, C: Send>(
    a: &mut [A],
    b: &mut [B],
    c: &mut [C],
    chunk: usize,
    kind: TaskKind,
    scheduler: Schedule<'_>,
    f: impl Fn(usize, &mut [A], &mut [B], &mut [C]) + Sync,
) -> Result<(), PhysicsError> {
    if a.len() != c.len() {
        return Err(PhysicsError::InvalidHandle);
    }
    let c = SyncBatchPtr::from_slice(c);
    pair(a, b, chunk, kind, scheduler, |start, a, b| {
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
    color(
        dynamic,
        readonly,
        verified,
        batches,
        total_constraints,
        Schedule::external(scheduler),
        min_parallel_constraints,
        grain,
        worker_stage,
    )
}

#[allow(clippy::too_many_arguments)]
pub(super) fn color<T, B, const W: usize, F>(
    dynamic: &mut [T],
    readonly: &[T],
    verified: &VerifiedColorPairs<'_, W>,
    batches: &mut [B],
    total_constraints: usize,
    scheduler: Schedule<'_>,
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
    dense(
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
