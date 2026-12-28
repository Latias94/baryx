//! Caller-owned orchestration of consecutive solver stages.

use super::{
    DisjointColorSlice, VerifiedColorPairs, color::for_each_dense_triple, for_each_dense_chunk,
    run_verified_color_stage_with_grain,
};
use crate::scheduler::{TaskKind, TaskScheduler};
use baryx_foundation::{error::PhysicsError, fp_guard::DeterministicFpGuard};

/// Caller-only orchestration for a solver session. Each stage borrows its own
/// data until all participating workers have joined.
pub struct SolverGang<'a> {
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

impl SolverGang<'_> {
    /// Runs exclusively on the caller without publishing a stage or waking helpers.
    pub fn serial<F>(&mut self, f: F) -> Result<(), PhysicsError>
    where
        F: FnOnce() -> Result<(), PhysicsError>,
    {
        self.runner.stage(|_| f())
    }

    /// Processes disjoint chunks with their base indices in the supplied slice.
    pub fn for_each_dense<T: Send, F>(
        &mut self,
        items: &mut [T],
        chunk: usize,
        f: F,
    ) -> Result<(), PhysicsError>
    where
        F: Fn(usize, &mut [T]) + Sync,
    {
        self.runner.stage(|scheduler| {
            for_each_dense_chunk(items, chunk, TaskKind::SolverGang, scheduler, f)
        })
    }

    /// Processes matching chunks, rejecting unequal lengths before dispatch.
    pub fn for_each_dense_triple<T: Send, U: Send, V: Send, F>(
        &mut self,
        a: &mut [T],
        b: &mut [U],
        c: &mut [V],
        chunk: usize,
        f: F,
    ) -> Result<(), PhysicsError>
    where
        F: Fn(usize, &mut [T], &mut [U], &mut [V]) + Sync,
    {
        self.runner.stage(|scheduler| {
            for_each_dense_triple(a, b, c, chunk, TaskKind::SolverGang, scheduler, f)
        })
    }

    /// Runs one verified color over its corresponding batch slice.
    #[allow(clippy::too_many_arguments)]
    pub fn for_each_color<const W: usize, T, B, F>(
        &mut self,
        states: &mut [T],
        read: &[T],
        verified: &VerifiedColorPairs<'_, W>,
        batches: &mut [B],
        total_constraints: usize,
        min_parallel_constraints: usize,
        grain: usize,
        worker_stage: F,
    ) -> Result<(), PhysicsError>
    where
        T: Copy + Default + Send + Sync,
        B: Send,
        F: Fn(DisjointColorSlice<'_, T, B, W>) + Send + Sync,
    {
        self.runner.stage(|scheduler| {
            run_verified_color_stage_with_grain(
                states,
                read,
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
/// A failed or panicking stage prevents subsequent stages from running.
pub fn run_solver_gang<F>(scheduler: &dyn TaskScheduler, body: F) -> Result<(), PhysicsError>
where
    F: FnOnce(&mut SolverGang<'_>) -> Result<(), PhysicsError>,
{
    let _fp = DeterministicFpGuard::enter();
    let run = |scheduler: &dyn TaskScheduler| {
        let mut gang = SolverGang {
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
