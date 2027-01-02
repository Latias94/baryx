//! Caller-owned orchestration of consecutive solver stages.

use super::{
    DisjointColorSlice, VerifiedColorPairs,
    color::{color, dense, pair, triple},
};
use crate::scheduler::{TaskKind, TaskScheduler};
use baryx_foundation::{error::PhysicsError, fp_guard::DeterministicFpGuard};

/// Caller-only orchestration for a solver session. Each stage borrows its own
/// data until all participating workers have joined.
pub struct SolverGang<'a> {
    runner: StageRunner<'a>,
    _not_send_sync: core::marker::PhantomData<*mut ()>,
}

// The capability is constructed here only from Pool::solve. No host
// scheduler can assert uniqueness of callback indices on its own behalf.
#[derive(Clone, Copy)]
pub(super) struct Schedule<'a> {
    pub(super) scheduler: &'a dyn TaskScheduler,
    #[cfg(feature = "std")]
    pub(super) resident: Option<&'a super::resident::GangShared<'a>>,
    pub(super) contiguous: bool,
}
impl<'a> Schedule<'a> {
    pub(super) fn external(scheduler: &'a dyn TaskScheduler) -> Self {
        Self {
            scheduler,
            #[cfg(feature = "std")]
            resident: None,
            contiguous: false,
        }
    }
}
struct StageRunner<'a> {
    schedule: Schedule<'a>,
    status: Result<(), PhysicsError>,
}

impl StageRunner<'_> {
    // Poison before calling user code so even a panic caught inside the body
    // permanently closes the gang to subsequent serial and parallel stages.
    fn stage(
        &mut self,
        run: impl FnOnce(Schedule<'_>) -> Result<(), PhysicsError>,
    ) -> Result<(), PhysicsError> {
        self.status?;
        self.status = Err(PhysicsError::InvalidHandle);
        self.status = run(self.schedule);
        self.status
    }
}

impl SolverGang<'_> {
    /// Opt into balanced contiguous ranges for this session's resident stages.
    /// External schedulers always use validated dynamic claiming.
    pub fn use_contiguous_ranges(&mut self) {
        self.runner.schedule.contiguous = true;
    }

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
        self.runner
            .stage(|scheduler| dense(items, chunk, TaskKind::SolverGang, scheduler, f))
    }

    /// Processes matching chunks of two equally sized slices, rejecting unequal lengths before dispatch.
    pub fn for_each_dense_pair<T: Send, U: Send, F>(
        &mut self,
        a: &mut [T],
        b: &mut [U],
        chunk: usize,
        f: F,
    ) -> Result<(), PhysicsError>
    where
        F: Fn(usize, &mut [T], &mut [U]) + Sync,
    {
        self.runner
            .stage(|scheduler| pair(a, b, chunk, TaskKind::SolverGang, scheduler, f))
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
        self.runner
            .stage(|scheduler| triple(a, b, c, chunk, TaskKind::SolverGang, scheduler, f))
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
            color(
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
    let run = |schedule: Schedule<'_>| {
        let mut gang = SolverGang {
            runner: StageRunner {
                schedule,
                status: Ok(()),
            },
            _not_send_sync: core::marker::PhantomData,
        };
        body(&mut gang)?;
        gang.runner.status
    };
    #[cfg(feature = "std")]
    if let Some(pool) = scheduler.resident_pool() {
        return pool.0.solve(|scheduler, resident| {
            run(Schedule {
                scheduler,
                resident,
                contiguous: false,
            })
        });
    }
    run(Schedule::external(scheduler))
}
