//! Caller-owned orchestration of consecutive solver stages.

use super::{
    DisjointColorSlice, VerifiedColorPairs, color::for_each_dense_triple, for_each_dense_chunk,
    run_verified_color_stage_with_grain,
};
use crate::scheduler::{TaskKind, TaskScheduler};
use baryx_foundation::{error::PhysicsError, fp_guard::DeterministicFpGuard};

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

// Each storage has its own batch type but shares the same claim and verification rules.
macro_rules! batch_stages {
    ($field:ident, $batch:ident, $dense:ident, $color:ident) => {
        #[doc = concat!("Processes ", stringify!($field), " in disjoint chunks with read-only access to budgets.")]
        pub fn $dense<F>(&mut self, chunk: usize, f: F) -> Result<(), PhysicsError>
        where
            F: Fn(&[U], &mut [$batch]) + Sync,
        {
            self.runner.stage(|scheduler| {
                let budgets = &*self.slices.budgets;
                for_each_dense_chunk(
                    self.slices.$field,
                    chunk,
                    TaskKind::SolverGang,
                    scheduler,
                    |_, batches| f(budgets, batches),
                )
            })
        }

        #[doc = concat!("Runs a verified parallel color stage over `", stringify!($field), "[range]`.")]
        #[allow(clippy::too_many_arguments)]
        pub fn $color<const W: usize, F>(
            &mut self,
            range: core::ops::Range<usize>,
            verified: &VerifiedColorPairs<'_, W>,
            total_constraints: usize,
            min_parallel_constraints: usize,
            grain: usize,
            worker_stage: F,
        ) -> Result<(), PhysicsError>
        where
            F: Fn(DisjointColorSlice<'_, T, $batch, W>) + Send + Sync,
        {
            self.runner.stage(|scheduler| {
                let batches = self
                    .slices
                    .$field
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
    };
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
            for_each_dense_triple(
                s.states,
                s.budgets,
                &mut s.read[1..],
                chunk,
                TaskKind::SolverGang,
                scheduler,
                f,
            )
        })
    }

    batch_stages!(s0, A, for_each_dense_s0, for_each_color_s0);
    batch_stages!(s1, B, for_each_dense_s1, for_each_color_s1);
    batch_stages!(s2, C, for_each_dense_s2, for_each_color_s2);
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
