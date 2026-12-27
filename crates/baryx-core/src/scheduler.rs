//! Zero-dependency pluggable `TaskScheduler` trait, `InlineScheduler`, and `std` multi-worker
//! `ScopedThreadScheduler` (ADR-0007).

/// Upper bound on logical workers clamped by Baryx (`1..=MAX_WORKERS`).
pub const MAX_WORKERS: usize = 16;

/// Execution phase classification passed to host task schedulers.
#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub enum TaskKind {
    /// Dual-tree BVTT candidate pair discovery.
    BroadPhasePairs,
    /// Narrowphase contact generation.
    NarrowPhaseCollide,
    /// Background BVH rebuild overlapped with collide and solve.
    TreeRebuild,
    /// Amortized single-island split overlapped with solve.
    IslandSplit,
    /// Cooperative solver gang running completion-gated `StageSync`.
    SolverGang,
    /// Post-solve body finalization and AABB refit.
    FinalizeBodies,
    /// Continuous collision detection sweeps.
    ContinuousCcd,
}

/// Host-pluggable parallel execution contract (zero mandatory `rayon` dependency).
///
/// Implementations must never alter simulation ordering; determinism guarantees that
/// `worker_count() == 1` produces bit-identical state to any `worker_count() > 1`.
pub trait TaskScheduler: Send + Sync {
    /// Parallelism hint clamped by the engine to `1..=MAX_WORKERS`.
    fn worker_count(&self) -> usize;

    /// Supplies a concrete pool for exclusive solver dispatch. Logical worker
    /// indices from host schedulers never grant access to a resident gang.
    #[cfg(feature = "std")]
    #[doc(hidden)]
    fn resident_pool(&self) -> Option<&ResidentThreadPool> {
        None
    }

    /// Executes `count` logical worker indices (`0..count`) in a fork-join scope.
    fn scope_workers(&self, kind: TaskKind, count: usize, f: &(dyn Fn(usize) + Send + Sync));
}

/// Zero-overhead single-threaded scheduler (`#![no_std]` and default `wasm32` executor).
#[derive(Copy, Clone, Debug, Default)]
pub struct InlineScheduler;

impl TaskScheduler for InlineScheduler {
    #[inline(always)]
    fn worker_count(&self) -> usize {
        1
    }

    #[inline(always)]
    fn scope_workers(&self, _kind: TaskKind, count: usize, f: &(dyn Fn(usize) + Send + Sync)) {
        let _fp = DeterministicFpGuard::enter();
        for worker_index in 0..count {
            f(worker_index);
        }
    }
}

/// Zero-dependency multi-threaded `std::thread::scope` scheduler for native execution and
/// deterministic `1 vs N` worker invariance verification.
#[cfg(feature = "std")]
#[derive(Copy, Clone, Debug)]
pub struct ScopedThreadScheduler {
    workers: usize,
}

#[cfg(feature = "std")]
impl ScopedThreadScheduler {
    /// Creates a scoped multi-worker scheduler clamped to `1..=MAX_WORKERS`.
    #[inline]
    pub fn new(workers: usize) -> Self {
        Self {
            workers: workers.clamp(1, MAX_WORKERS),
        }
    }
}

#[cfg(feature = "std")]
impl TaskScheduler for ScopedThreadScheduler {
    #[inline(always)]
    fn worker_count(&self) -> usize {
        self.workers
    }

    fn scope_workers(&self, _kind: TaskKind, count: usize, f: &(dyn Fn(usize) + Send + Sync)) {
        let actual = count.min(self.workers);
        let _fp = DeterministicFpGuard::enter();
        if actual <= 1 {
            for worker_index in 0..count {
                f(worker_index);
            }
            return;
        }
        let stripe = |t| {
            for index in (t..count).step_by(actual) {
                f(index);
            }
        };
        std::thread::scope(|scope| {
            run_stripes(actual, stripe, |t| {
                std::thread::Builder::new()
                    .spawn_scoped(scope, move || {
                        let _fp = DeterministicFpGuard::enter();
                        stripe(t);
                    })
                    .is_ok()
            });
        });
    }
}

#[cfg(feature = "std")]
fn run_stripes(actual: usize, run: impl Fn(usize), mut spawn: impl FnMut(usize) -> bool) {
    let mut first_inline = 1;
    while first_inline < actual && spawn(first_inline) {
        first_inline += 1;
    }
    run(0);
    for stripe in first_inline..actual {
        run(stripe);
    }
}

use alloc::vec::Vec;
use baryx_foundation::fp_guard::DeterministicFpGuard;
use core::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

/// Persistent native gang. Nested and concurrent calls can always drain inline.
///
/// Both drop and [Self::shutdown] synchronously join all helpers. Move the pool to a
/// blocking thread for teardown in latency-sensitive UI, rendering or async code.
#[cfg(feature = "std")]
pub struct ResidentThreadPool(pub(crate) crate::disjoint::resident::Pool);
#[cfg(feature = "std")]
impl ResidentThreadPool {
    /// Runs worker zero on the caller and spawns up to MAX_WORKERS - 1 helpers.
    /// If the host denies spawning, work runs inline.
    pub fn new(workers: usize) -> Self {
        Self(crate::disjoint::resident::Pool::new(workers))
    }

    /// Consumes the pool and waits for every resident thread to exit.
    /// This gives the caller explicit control over when the blocking join occurs.
    pub fn shutdown(self) {
        drop(self);
    }
}
#[cfg(feature = "std")]
impl TaskScheduler for ResidentThreadPool {
    fn resident_pool(&self) -> Option<&ResidentThreadPool> {
        Some(self)
    }
    fn worker_count(&self) -> usize {
        self.0.count()
    }
    fn scope_workers(&self, kind: TaskKind, count: usize, f: &(dyn Fn(usize) + Send + Sync)) {
        self.0.dispatch(kind == TaskKind::SolverGang, count, f);
    }
}

/// One barrier-delimited stage in a step plan.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct StepStage {
    /// Phase executed by each unit.
    pub kind: TaskKind,
    /// Number of independently claimable units.
    pub units: usize,
}
/// Counters for one stage epoch. Claiming the last unit never unlocks its successor.
#[derive(Debug, Default)]
pub struct StageSync {
    claimed: AtomicUsize,
    started: AtomicUsize,
    completed: AtomicUsize,
}
impl StageSync {
    /// Counts claimed, executing-or-finished and completed units respectively.
    pub fn progress(&self) -> (usize, usize, usize) {
        let completed = self.completed.load(Ordering::Acquire);
        let started = self.started.load(Ordering::Acquire);
        (self.claimed.load(Ordering::Acquire), started, completed)
    }
}
/// A single-use claim bound to one generation by the session borrow. It may migrate before run.
/// Dropping a claim or unwinding its callback aborts the generation. Already running callbacks
/// may finish, but outstanding claims skip their callbacks once they observe the abort.
#[must_use = "Execute each claim exactly once to release the next stage"]
pub struct StepWork<'a>(StepBatch<'a>);
impl StepWork<'_> {
    /// Stable session generation supplied by the host.
    pub fn generation(&self) -> u64 {
        self.0.generation()
    }
    /// Execution phase classification for this claimed unit.
    pub fn kind(&self) -> TaskKind {
        self.0.kind()
    }
    /// Stage ordinal in the plan.
    pub fn stage(&self) -> usize {
        self.0.stage()
    }
    /// Unit ordinal in the stage.
    pub fn index(&self) -> usize {
        self.0.start
    }
    /// Enters deterministic FP mode on the executing thread and publishes completion on return.
    pub fn execute(self, run: impl FnOnce(TaskKind, usize, usize)) {
        let mut run = Some(run);
        self.0.execute(|kind, stage, index| {
            if let Some(run) = run.take() {
                run(kind, stage, index);
            }
        });
    }
}
/// A contiguous range of pull-claimed units belonging to one stage and generation.
///
/// Built for external job systems and async/fiber executors that want to amortize atomic
/// claims and [`DeterministicFpGuard`] entry across a batch of work units. Like [`StepWork`],
/// dropping a batch before [`Self::execute`] completes (or unwinding mid-batch) aborts the
/// generation without advancing the stage barrier.
#[must_use = "Execute each claimed batch exactly once to release the next stage"]
pub struct StepBatch<'a> {
    sync: &'a StageSync,
    aborted: &'a AtomicBool,
    completed: bool,
    kind: TaskKind,
    stage: usize,
    start: usize,
    end: usize,
    generation: u64,
}
impl StepBatch<'_> {
    /// Stable session generation supplied by the host.
    pub fn generation(&self) -> u64 {
        self.generation
    }
    /// Execution phase classification for every unit in this batch.
    pub fn kind(&self) -> TaskKind {
        self.kind
    }
    /// Stage ordinal in the plan.
    pub fn stage(&self) -> usize {
        self.stage
    }
    /// Contiguous half-open unit range `start..end` owned exclusively by this claim.
    pub fn range(&self) -> core::ops::Range<usize> {
        self.start..self.end
    }
    /// Number of claimed work units (`>= 1`).
    pub fn len(&self) -> usize {
        self.end - self.start
    }
    /// Always `false` for a live claimed batch (`len() >= 1`).
    pub fn is_empty(&self) -> bool {
        self.start == self.end
    }
    /// Enters deterministic FP mode once for the batch, executes every unit in ascending index
    /// order, and publishes completion atomically on return.
    pub fn execute(mut self, mut run: impl FnMut(TaskKind, usize, usize)) {
        if self.aborted.load(Ordering::Acquire) {
            return;
        }
        let count = self.len();
        {
            let _fp = DeterministicFpGuard::enter();
            for index in self.start..self.end {
                if self.aborted.load(Ordering::Acquire) {
                    return;
                }
                self.sync.started.fetch_add(1, Ordering::Release);
                run(self.kind, self.stage, index);
            }
        }
        self.sync.completed.fetch_add(count, Ordering::Release);
        self.completed = true;
    }
}
impl Drop for StepBatch<'_> {
    fn drop(&mut self) {
        if !self.completed {
            self.aborted.store(true, Ordering::Release);
        }
    }
}
/// A nonblocking attempt to claim a contiguous batch of units from the current stage.
#[must_use]
pub enum StepBatchPoll<'a> {
    /// A contiguous batch of claimed units ready to execute.
    Work(StepBatch<'a>),
    /// All currently available work in the active stage is in flight. Yield to the executor.
    Pending,
    /// A claim was abandoned or unwound. Begin a new generation to resume.
    Aborted,
    /// All stages have completed.
    Complete,
}
/// A nonblocking attempt to advance the current step.
#[must_use]
pub enum StepPoll<'a> {
    /// A claimed unit ready to execute.
    Work(StepWork<'a>),
    /// All currently available work is in flight. Yield to the executor.
    Pending,
    /// A claim was abandoned or unwound. Begin a new generation to resume.
    Aborted,
    /// All stages have completed.
    Complete,
}
/// Pull scheduler with independent counters per stage. No work unit waits for a peer.
#[derive(Debug, Default)]
pub struct StepSession {
    generation: u64,
    stages: Vec<(StepStage, StageSync)>,
    current: AtomicUsize,
    aborted: AtomicBool,
}
impl StepSession {
    /// Creates a fresh session.
    pub fn new(generation: u64, plan: &[StepStage]) -> Self {
        let mut s = Self::default();
        s.begin_step(generation, plan);
        s
    }
    /// Resets counters while retaining capacity. Outstanding claims prevent reuse at compile time.
    pub fn begin_step(&mut self, generation: u64, plan: &[StepStage]) {
        self.generation = generation;
        self.stages.clear();
        self.stages
            .extend(plan.iter().map(|&stage| (stage, StageSync::default())));
        *self.current.get_mut() = 0;
        *self.aborted.get_mut() = false;
    }
    /// Returns the host-supplied session generation.
    pub fn generation(&self) -> u64 {
        self.generation
    }
    /// Returns the number of stages in the active plan.
    pub fn stage_count(&self) -> usize {
        self.stages.len()
    }
    /// Returns the descriptor for stage `index`, if in range.
    pub fn stage(&self, index: usize) -> Option<StepStage> {
        self.stages.get(index).map(|s| s.0)
    }
    /// Returns the currently active stage ordinal (`stage_count()` once complete),
    /// advancing past completed or empty stages so `finish() == true` always implies
    /// `current_stage() == stage_count()`.
    pub fn current_stage(&self) -> usize {
        let mut stage = self.current.load(Ordering::Acquire);
        while let Some((desc, sync)) = self.stages.get(stage) {
            if sync.completed.load(Ordering::Acquire) != desc.units {
                break;
            }
            match self.current.compare_exchange(
                stage,
                stage + 1,
                Ordering::AcqRel,
                Ordering::Acquire,
            ) {
                Ok(_) => stage += 1,
                Err(actual) => stage = actual,
            }
        }
        stage
    }
    /// Returns `true` if a claim in this generation was dropped or unwound.
    pub fn is_aborted(&self) -> bool {
        self.aborted.load(Ordering::Acquire)
    }
    /// Returns counters for an existing stage.
    pub fn stage_sync(&self, index: usize) -> Option<&StageSync> {
        self.stages.get(index).map(|s| &s.1)
    }
    // A scoped drain must never claim units from a successor with a different task kind.
    fn claim_batch(&self, stage: usize, max_units: usize) -> Option<StepBatch<'_>> {
        let (desc, sync) = &self.stages[stage];
        let mut start = sync.claimed.load(Ordering::Relaxed);
        while start < desc.units {
            let end = start.saturating_add(max_units.max(1)).min(desc.units);
            match sync.claimed.compare_exchange_weak(
                start,
                end,
                Ordering::Relaxed,
                Ordering::Relaxed,
            ) {
                Ok(_) => {
                    return Some(StepBatch {
                        sync,
                        aborted: &self.aborted,
                        completed: false,
                        kind: desc.kind,
                        stage,
                        start,
                        end,
                        generation: self.generation,
                    });
                }
                Err(actual) => start = actual,
            }
        }
        None
    }

    /// Tries to claim a contiguous batch of up to `max_units.max(1)` units from the active stage,
    /// skipping completed or empty stages with acquire ordering.
    pub fn poll_batch(&self, max_units: usize) -> StepBatchPoll<'_> {
        loop {
            if self.is_aborted() {
                return StepBatchPoll::Aborted;
            }
            let stage = self.current_stage();
            if stage == self.stages.len() {
                return StepBatchPoll::Complete;
            }
            if let Some(batch) = self.claim_batch(stage, max_units) {
                return StepBatchPoll::Work(batch);
            }
            if self.current_stage() == stage {
                return StepBatchPoll::Pending;
            }
        }
    }
    /// Tries to claim one unit, skipping completed or empty stages with acquire ordering.
    pub fn poll_work(&self) -> StepPoll<'_> {
        match self.poll_batch(1) {
            StepBatchPoll::Work(batch) => StepPoll::Work(StepWork(batch)),
            StepBatchPoll::Pending => StepPoll::Pending,
            StepBatchPoll::Aborted => StepPoll::Aborted,
            StepBatchPoll::Complete => StepPoll::Complete,
        }
    }
    /// Reports completion even when the last worker has not polled again.
    pub fn finish(&self) -> bool {
        self.stages[self.current.load(Ordering::Acquire)..]
            .iter()
            .all(|(desc, s)| s.completed.load(Ordering::Acquire) == desc.units)
    }
    /// Helps drain a step synchronously in batches of up to `batch_size.max(1)` units per claim.
    /// Returns `false` if claims remain outstanding or the generation was aborted.
    pub fn drain_batched(
        &self,
        scheduler: &dyn TaskScheduler,
        batch_size: usize,
        run: impl Fn(TaskKind, usize, usize) + Send + Sync,
    ) -> bool {
        let workers = scheduler.worker_count().clamp(1, MAX_WORKERS);
        loop {
            let stage = self.current_stage();
            let Some((desc, sync)) = self.stages.get(stage) else {
                return true;
            };
            if self.is_aborted() {
                return false;
            }
            let help = |_: usize| {
                while !self.is_aborted() {
                    let Some(batch) = self.claim_batch(stage, batch_size) else {
                        break;
                    };
                    batch.execute(&run);
                }
            };
            scheduler.scope_workers(desc.kind, workers, &help);
            // Cooperative schedulers may leave work unclaimed. Never wait for external claims.
            if sync.claimed.load(Ordering::Relaxed) < desc.units {
                help(0);
            }
            if sync.completed.load(Ordering::Acquire) != desc.units {
                return false;
            }
        }
    }
    /// Helps drain a step synchronously. Returns false for outstanding claims or an aborted step.
    pub fn drain(
        &self,
        scheduler: &dyn TaskScheduler,
        run: impl Fn(TaskKind, usize, usize) + Send + Sync,
    ) -> bool {
        self.drain_batched(scheduler, 1, run)
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    use core::sync::atomic::{AtomicUsize, Ordering};

    #[test]
    fn drains_route_each_nonempty_stage_to_its_own_task_kind() {
        struct RecordingScheduler(AtomicUsize);
        const KINDS: [TaskKind; 3] = [
            TaskKind::BroadPhasePairs,
            TaskKind::SolverGang,
            TaskKind::FinalizeBodies,
        ];
        impl TaskScheduler for RecordingScheduler {
            fn worker_count(&self) -> usize {
                2
            }
            fn scope_workers(
                &self,
                kind: TaskKind,
                count: usize,
                f: &(dyn Fn(usize) + Send + Sync),
            ) {
                let ordinal = self.0.fetch_add(1, Ordering::Relaxed);
                assert_eq!(kind, KINDS[ordinal]);
                InlineScheduler.scope_workers(kind, count, f);
            }
        }
        let plan = [
            StepStage {
                kind: TaskKind::IslandSplit,
                units: 0,
            },
            StepStage {
                kind: KINDS[0],
                units: 3,
            },
            StepStage {
                kind: KINDS[1],
                units: 2,
            },
            StepStage {
                kind: KINDS[2],
                units: 1,
            },
        ];
        for batched in [false, true] {
            let scheduler = RecordingScheduler(AtomicUsize::new(0));
            let session = StepSession::new(1, &plan);
            let run = |kind, stage, _| {
                assert_eq!(scheduler.0.load(Ordering::Relaxed), stage);
                assert_eq!(kind, KINDS[stage - 1]);
            };
            if batched {
                assert!(session.drain_batched(&scheduler, 2, run));
            } else {
                assert!(session.drain(&scheduler, run));
            }
            assert_eq!(scheduler.0.load(Ordering::Relaxed), KINDS.len());
        }
    }

    #[test]
    fn inline_scheduler_executes_all_workers() {
        let sched = InlineScheduler;
        assert_eq!(sched.worker_count(), 1);

        let sum = AtomicUsize::new(0);
        sched.scope_workers(TaskKind::SolverGang, 4, &|idx| {
            sum.fetch_add(idx + 1, Ordering::Relaxed);
        });
        assert_eq!(sum.load(Ordering::Relaxed), 10);
    }

    #[cfg(feature = "std")]
    #[test]
    fn failed_spawn_runs_remaining_stripes_inline_once() {
        let calls = [const { AtomicUsize::new(0) }; 5];
        let run = |i: usize| {
            calls[i].fetch_add(1, Ordering::Relaxed);
        };
        run_stripes(5, run, |i| {
            assert!(i <= 2);
            if i == 2 {
                return false;
            }
            run(i);
            true
        });
        assert!(calls.iter().all(|n| n.load(Ordering::Relaxed) == 1));
    }

    #[test]
    fn dropped_claim_aborts_generation_until_reset() {
        let plan = [StepStage {
            kind: TaskKind::SolverGang,
            units: 3,
        }; 2];
        let mut session = StepSession::new(1, &plan);
        let StepPoll::Work(first) = session.poll_work() else {
            panic!()
        };
        let StepPoll::Work(second) = session.poll_work() else {
            panic!()
        };
        drop(first);
        second.execute(|_, _, _| panic!("cancelled work ran"));
        assert!(matches!(session.poll_work(), StepPoll::Aborted));
        assert!(!session.drain(&InlineScheduler, |_, _, _| panic!()));
        assert_eq!(session.stage_sync(0).unwrap().progress(), (2, 0, 0));
        session.begin_step(2, &plan);
        assert!(session.drain(&InlineScheduler, |_, _, _| {}));
    }

    #[cfg(feature = "std")]
    #[test]
    fn callback_unwind_aborts_without_publishing_completion() {
        let session = StepSession::new(
            1,
            &[StepStage {
                kind: TaskKind::SolverGang,
                units: 1,
            }],
        );
        let StepPoll::Work(work) = session.poll_work() else {
            panic!()
        };
        assert!(std::panic::catch_unwind(|| work.execute(|_, _, _| panic!())).is_err());
        assert!(matches!(session.poll_work(), StepPoll::Aborted));
        assert!(!session.finish());
        assert_eq!(session.stage_sync(0).unwrap().progress(), (1, 1, 0));
    }

    #[cfg(feature = "std")]
    #[test]
    fn scoped_thread_scheduler_runs_all_workers() {
        let sched = ScopedThreadScheduler::new(4);
        assert_eq!(sched.worker_count(), 4);
        let sum = AtomicUsize::new(0);
        sched.scope_workers(TaskKind::SolverGang, 4, &|idx| {
            sum.fetch_add(idx + 1, Ordering::Relaxed);
        });
        assert_eq!(sum.load(Ordering::Relaxed), 10);
    }
    #[test]
    fn partial_pull_requires_completion_before_next_stage() {
        let plan = [
            StepStage {
                kind: TaskKind::IslandSplit,
                units: 0,
            },
            StepStage {
                kind: TaskKind::SolverGang,
                units: 2,
            },
            StepStage {
                kind: TaskKind::FinalizeBodies,
                units: 3,
            },
        ];
        let session = StepSession::new(7, &plan);
        let StepPoll::Work(first) = session.poll_work() else {
            panic!()
        };
        assert_eq!(first.generation(), 7);
        let StepPoll::Work(second) = session.poll_work() else {
            panic!()
        };
        second.execute(|_, _, _| {});
        assert!(matches!(session.poll_work(), StepPoll::Pending));
        assert!(!session.finish());
        assert_eq!(session.stage_sync(1).unwrap().progress(), (2, 1, 1));
        first.execute(|_, _, _| {});
        assert!(session.drain(&InlineScheduler, |_, stage, _| assert_eq!(stage, 2)));
        assert_eq!(session.stage_sync(2).unwrap().progress(), (3, 3, 3));
    }
    #[cfg(feature = "std")]
    #[test]
    fn recursive_resident_solver_never_waits_on_outer_workers() {
        use crate::disjoint::{GangSlices, run_solver_gang};
        let pool = ResidentThreadPool::new(2);
        for kind in [TaskKind::NarrowPhaseCollide, TaskKind::SolverGang] {
            pool.scope_workers(kind, 2, &|i| {
                if i != 0 {
                    return;
                }
                let mut states = [0u32; 4];
                run_solver_gang(
                    GangSlices {
                        states: &mut states,
                        read: &mut [0; 5],
                        budgets: &mut [(); 4],
                        s0: &mut [(); 0],
                        s1: &mut [(); 0],
                        s2: &mut [(); 0],
                        extra: &mut (),
                    },
                    &pool,
                    |gang| gang.for_each_dense_tri(1, |_, s, _, _| s.fill(1)),
                )
                .unwrap();
                assert_eq!(states, [1; 4]);
            });
        }
    }

    #[cfg(feature = "std")]
    #[test]
    fn resident_workers_reuse_threads_and_match_inline() {
        for n in 1..=MAX_WORKERS {
            let pool = ResidentThreadPool::new(n);
            assert_eq!(pool.worker_count(), n);
            let ids: Vec<_> = (0..n).map(|_| std::sync::OnceLock::new()).collect();
            for _ in 0..3 {
                pool.scope_workers(TaskKind::SolverGang, n, &|i| {
                    let id = std::thread::current().id();
                    assert_eq!(*ids[i].get_or_init(|| id), id);
                    pool.scope_workers(TaskKind::NarrowPhaseCollide, 1, &|j| assert_eq!(j, 0));
                });
            }
            let plan = [StepStage {
                kind: TaskKind::SolverGang,
                units: 33,
            }; 4];
            let session = StepSession::new(1, &plan);
            let sum = AtomicUsize::new(0);
            assert!(session.drain(&pool, |_, s, i| {
                let old = sum.fetch_add(i + 1, Ordering::Relaxed);
                assert!(old >= s * 561);
            }));
            assert_eq!(sum.load(Ordering::Relaxed), 4 * 561);
        }
    }
    #[cfg(feature = "std")]
    #[test]
    fn resident_short_dispatch_and_helper_panic_do_not_leak_between_epochs() {
        let pool = ResidentThreadPool::new(4);
        let caller = std::thread::current().id();
        let calls = [const { AtomicUsize::new(0) }; 11];
        for epoch in 0..if cfg!(miri) { 5 } else { 512 } {
            let count = [2, 0, 11, 1, 3][epoch % 5];
            pool.scope_workers(TaskKind::SolverGang, count, &|i| {
                if i == 0 {
                    assert_eq!(std::thread::current().id(), caller);
                }
                pool.scope_workers(TaskKind::NarrowPhaseCollide, 2, &|_| {
                    calls[i].fetch_add(1, Ordering::Relaxed);
                });
            });
            for (i, n) in calls.iter().enumerate() {
                assert_eq!(n.swap(0, Ordering::Relaxed), if i < count { 2 } else { 0 });
            }
        }
        let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            pool.scope_workers(TaskKind::SolverGang, 4, &|i| assert_ne!(i, 1))
        }));
        assert!(result.is_err());
        pool.scope_workers(TaskKind::SolverGang, 4, &|i| {
            calls[i].fetch_add(1, Ordering::Relaxed);
        });
        assert!(calls[..4].iter().all(|n| n.load(Ordering::Relaxed) == 1));
    }

    #[cfg(feature = "std")]
    #[test]
    fn single_task_unwind_preserves_parallel_dispatch() {
        let pool = ResidentThreadPool::new(4);
        let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            pool.scope_workers(TaskKind::SolverGang, 1, &|_| panic!("single task"));
        }));
        assert!(result.is_err());
        let caller = std::thread::current().id();
        let helpers = AtomicUsize::new(0);
        pool.scope_workers(TaskKind::SolverGang, 8, &|_| {
            if std::thread::current().id() != caller {
                helpers.fetch_add(1, Ordering::Relaxed);
            }
        });
        assert_eq!(helpers.load(Ordering::Relaxed), 6);
    }

    #[cfg(feature = "std")]
    #[test]
    fn callback_unwind_joins_and_releases_the_pool() {
        let pool = ResidentThreadPool::new(2);
        let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            pool.scope_workers(TaskKind::SolverGang, 2, &|i| assert_ne!(i, 0))
        }));
        assert!(result.is_err());
        let sum = AtomicUsize::new(0);
        pool.scope_workers(TaskKind::SolverGang, 3, &|_| {
            sum.fetch_add(1, Ordering::Relaxed);
        });
        assert_eq!(sum.load(Ordering::Relaxed), 3);
    }

    #[test]
    fn poll_batch_claims_contiguous_ranges_and_respects_stage_barriers() {
        let plan = [
            StepStage {
                kind: TaskKind::IslandSplit,
                units: 0,
            },
            StepStage {
                kind: TaskKind::NarrowPhaseCollide,
                units: 5,
            },
            StepStage {
                kind: TaskKind::FinalizeBodies,
                units: 3,
            },
        ];
        let session = StepSession::new(42, &plan);
        assert_eq!(session.generation(), 42);
        assert_eq!(session.stage_count(), 3);
        assert_eq!(session.stage(1), Some(plan[1]));
        assert!(!session.is_aborted());

        let StepBatchPoll::Work(b1) = session.poll_batch(3) else {
            panic!("expected first batch");
        };
        assert_eq!(b1.generation(), 42);
        assert_eq!(b1.kind(), TaskKind::NarrowPhaseCollide);
        assert_eq!(b1.stage(), 1);
        assert_eq!(b1.range(), 0..3);
        assert_eq!(b1.len(), 3);
        assert!(!b1.is_empty());

        let StepBatchPoll::Work(b2) = session.poll_batch(3) else {
            panic!("expected second batch");
        };
        assert_eq!(b2.range(), 3..5);
        assert!(matches!(session.poll_batch(2), StepBatchPoll::Pending));

        let mut seen = Vec::new();
        b2.execute(|kind, stage, index| {
            assert_eq!(kind, TaskKind::NarrowPhaseCollide);
            seen.push((stage, index));
        });
        assert_eq!(session.stage_sync(1).unwrap().progress(), (5, 2, 2));
        assert!(matches!(session.poll_batch(2), StepBatchPoll::Pending));

        b1.execute(|_, stage, index| seen.push((stage, index)));
        assert_eq!(session.stage_sync(1).unwrap().progress(), (5, 5, 5));

        assert!(
            session.drain_batched(&InlineScheduler, 2, |kind, stage, index| {
                assert_eq!(kind, TaskKind::FinalizeBodies);
                assert_eq!(stage, 2);
                assert!(index < 3);
            })
        );
        assert!(matches!(session.poll_batch(2), StepBatchPoll::Complete));
        assert_eq!(session.current_stage(), 3);
        seen.sort_unstable();
        assert_eq!(seen, [(1, 0), (1, 1), (1, 2), (1, 3), (1, 4)]);
    }

    #[test]
    fn dropped_batch_aborts_generation_and_cancels_remaining_claims() {
        let plan = [StepStage {
            kind: TaskKind::SolverGang,
            units: 6,
        }];
        let mut session = StepSession::new(9, &plan);
        let StepBatchPoll::Work(b1) = session.poll_batch(2) else {
            panic!();
        };
        let StepBatchPoll::Work(b2) = session.poll_batch(2) else {
            panic!();
        };
        drop(b1);
        assert!(session.is_aborted());
        b2.execute(|_, _, _| panic!("cancelled batch must not execute"));
        assert!(matches!(session.poll_batch(2), StepBatchPoll::Aborted));
        assert!(!session.finish());

        session.begin_step(10, &plan);
        assert!(!session.is_aborted());
        assert!(session.drain_batched(&InlineScheduler, 4, |_, _, _| {}));
    }

    #[test]
    fn batch_started_counts_per_unit_and_current_stage_advances_without_extra_poll() {
        // 1. Mid-batch abort must count only units that actually started, never skipped units.
        let plan = [StepStage {
            kind: TaskKind::SolverGang,
            units: 5,
        }];
        let session = StepSession::new(1, &plan);
        let StepBatchPoll::Work(b1) = session.poll_batch(4) else {
            panic!();
        };
        let StepBatchPoll::Work(b2) = session.poll_batch(1) else {
            panic!();
        };
        let mut peer = Some(b2);
        let mut observed_progress = Vec::new();
        b1.execute(|_, _, idx| {
            observed_progress.push((idx, session.stage_sync(0).unwrap().progress()));
            if idx == 1 {
                // Dropping the sibling claim aborts the generation mid-batch.
                drop(peer.take());
            }
        });
        assert_eq!(observed_progress, [(0, (5, 1, 0)), (1, (5, 2, 0))]);
        assert!(session.is_aborted());
        assert_eq!(session.stage_sync(0).unwrap().progress(), (5, 2, 0));

        // 2. Completing the final unit (plus trailing empty stages) advances `current_stage()`
        //    to `stage_count()` immediately without requiring an extra `poll_work`/`poll_batch`.
        let multi = [
            StepStage {
                kind: TaskKind::IslandSplit,
                units: 0,
            },
            StepStage {
                kind: TaskKind::NarrowPhaseCollide,
                units: 2,
            },
            StepStage {
                kind: TaskKind::FinalizeBodies,
                units: 0,
            },
        ];
        let session = StepSession::new(2, &multi);
        // Leading empty stage is skipped immediately by `current_stage()`.
        assert_eq!(session.current_stage(), 1);
        let StepBatchPoll::Work(batch) = session.poll_batch(2) else {
            panic!();
        };
        assert_eq!(session.current_stage(), 1);
        batch.execute(|_, _, _| {});
        assert!(session.finish());
        assert_eq!(session.current_stage(), session.stage_count());
    }

    #[cfg(feature = "std")]
    #[test]
    fn batched_drain_matches_resident_pool_across_worker_counts() {
        let workers = if cfg!(miri) {
            &[1usize, 2][..]
        } else {
            &[1, 2, 4, 8][..]
        };
        for &n in workers {
            let pool = ResidentThreadPool::new(n);
            let plan = [
                StepStage {
                    kind: TaskKind::NarrowPhaseCollide,
                    units: 17,
                },
                StepStage {
                    kind: TaskKind::FinalizeBodies,
                    units: 19,
                },
            ];
            let session = StepSession::new(1, &plan);
            let sum = AtomicUsize::new(0);
            assert!(session.drain_batched(&pool, 4, |_, stage, idx| {
                sum.fetch_add((stage + 1) * (idx + 1), Ordering::Relaxed);
            }));
            assert_eq!(sum.load(Ordering::Relaxed), 153 + 2 * 190);
        }
    }
}
