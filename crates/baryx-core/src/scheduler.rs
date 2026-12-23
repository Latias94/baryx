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
    /// Sensor overlap evaluation.
    Sensors,
}

/// Host-pluggable parallel execution contract (zero mandatory `rayon` dependency).
///
/// Implementations must never alter simulation ordering; determinism guarantees that
/// `worker_count() == 1` produces bit-identical state to any `worker_count() > 1`.
pub trait TaskScheduler: Send + Sync {
    /// Parallelism hint clamped by the engine to `1..=MAX_WORKERS`.
    fn worker_count(&self) -> usize;

    /// Executes `count` logical worker indices (`0..count`) in a fork-join scope.
    fn scope_workers(&self, kind: TaskKind, count: usize, f: &(dyn Fn(usize) + Send + Sync));

    /// Runs `side_task` concurrently with `foreground` when supported; defaults to serial inline.
    fn join_overlapped(
        &self,
        _side_kind: TaskKind,
        side_task: &mut (dyn FnMut() + Send),
        foreground: &mut dyn FnMut(),
    ) {
        foreground();
        side_task();
    }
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
        if actual <= 1 {
            for worker_index in 0..count {
                f(worker_index);
            }
            return;
        }
        std::thread::scope(|scope| {
            // Spawn `actual - 1` helper threads and run stripe 0 on the calling thread.
            for t in 1..actual {
                scope.spawn(move || {
                    let _fp = baryx_foundation::fp_guard::DeterministicFpGuard::enter();
                    let mut worker_index = t;
                    while worker_index < count {
                        f(worker_index);
                        worker_index += actual;
                    }
                });
            }
            let _fp = baryx_foundation::fp_guard::DeterministicFpGuard::enter();
            let mut worker_index = 0usize;
            while worker_index < count {
                f(worker_index);
                worker_index += actual;
            }
        });
    }

    fn join_overlapped(
        &self,
        _side_kind: TaskKind,
        side_task: &mut (dyn FnMut() + Send),
        foreground: &mut dyn FnMut(),
    ) {
        if self.workers <= 1 {
            foreground();
            side_task();
            return;
        }
        std::thread::scope(|scope| {
            scope.spawn(side_task);
            foreground();
        });
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use core::sync::atomic::{AtomicUsize, Ordering};

    #[test]
    fn inline_scheduler_executes_all_workers_and_overlapped_tasks() {
        let sched = InlineScheduler;
        assert_eq!(sched.worker_count(), 1);

        let sum = AtomicUsize::new(0);
        sched.scope_workers(TaskKind::SolverGang, 4, &|idx| {
            sum.fetch_add(idx + 1, Ordering::Relaxed);
        });
        assert_eq!(sum.load(Ordering::Relaxed), 10);

        let mut order = [0u8; 2];
        let (first, second) = order.split_at_mut(1);
        let mut side = || {
            second[0] = 2;
        };
        let mut fg = || {
            first[0] = 1;
        };
        sched.join_overlapped(TaskKind::TreeRebuild, &mut side, &mut fg);
        assert_eq!(order, [1, 2]);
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
}
