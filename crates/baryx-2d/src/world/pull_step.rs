//! Pull-model 2D simulation stepping (`begin_step` / `continue_step` / `finish_step`) backed by
//! [`baryx_core::scheduler::StepSession::poll_batch`] with RAII borrow guard and bit-exact parity
//! to [`World2d::step`].
//!
//! Splits a tick into five deterministic stages (`BroadPhasePairs`, `NarrowPhaseCollide`,
//! `IslandSplit`, `SolverGang(substeps)`, `FinalizeBodies`) backed by the same transactional
//! [`StepTrial`] machinery as [`World2d::step`]. Dropping an unfinished [`WorldStep2d`] or
//! [`WorldStep2dF64`] rolls back transactional state cleanly and returns the reusable
//! [`StepSession`] to the world with zero steady-state heap allocations.

use super::*;
use crate::solver::{PreparedStep2d, finish_2d_step, solve_2d_substep_range};
use baryx_core::scheduler::{
    InlineScheduler, StepBatch, StepBatchPoll, StepSession, StepStage, StepWork, TaskKind,
};

const ALL_NON_SOLVER_STAGES_MASK: u8 = (1 << 0) | (1 << 1) | (1 << 2) | (1 << 4);
const PRE_FINALIZE_STAGES_MASK: u8 = (1 << 0) | (1 << 1) | (1 << 2);

fn build_pull_plan(total_substeps: u32) -> [StepStage; 5] {
    [
        StepStage {
            kind: TaskKind::BroadPhasePairs,
            units: 1,
        },
        StepStage {
            kind: TaskKind::NarrowPhaseCollide,
            units: 1,
        },
        StepStage {
            kind: TaskKind::IslandSplit,
            units: 1,
        },
        StepStage {
            kind: TaskKind::SolverGang,
            units: total_substeps as usize,
        },
        StepStage {
            kind: TaskKind::FinalizeBodies,
            units: 1,
        },
    ]
}

struct PullStepCore<'a> {
    dt: f32,
    tick: u64,
    total_substeps: u32,
    scheduler: &'a dyn TaskScheduler,
    filter: &'a dyn PureParallelContactFilter,
    hooks: Option<&'a dyn PhysicsHooks2d>,
    generation: u64,
    executed_stages_mask: u8,
    executed_substeps: u32,
    cacheable: bool,
    prep: PreparedStep2d,
    retry_requested: bool,
    failed: Option<PhysicsError>,
    committed: bool,
    already_aborted: bool,
}

impl<'a> PullStepCore<'a> {
    fn new(
        dt: f32,
        tick: u64,
        total_substeps: u32,
        scheduler: &'a dyn TaskScheduler,
        filter: &'a dyn PureParallelContactFilter,
        hooks: Option<&'a dyn PhysicsHooks2d>,
    ) -> Self {
        Self {
            dt,
            tick,
            total_substeps,
            scheduler,
            filter,
            hooks,
            generation: tick,
            executed_stages_mask: 0,
            executed_substeps: 0,
            cacheable: false,
            prep: PreparedStep2d::default(),
            retry_requested: false,
            failed: None,
            committed: false,
            already_aborted: false,
        }
    }

    #[inline]
    fn is_stages_complete(&self) -> bool {
        !self.retry_requested
            && self.executed_stages_mask == ALL_NON_SOLVER_STAGES_MASK
            && self.executed_substeps == self.total_substeps
    }

    fn execute_stage(
        &mut self,
        world: &mut World2d,
        mut positions: Option<WorldPositions<'_>>,
        kind: TaskKind,
        stage: usize,
        range: core::ops::Range<usize>,
    ) -> Result<(), PhysicsError> {
        let _fp_guard = DeterministicFpGuard::enter();
        if let Some(err) = self.failed {
            return Err(err);
        }
        if self.retry_requested || range.is_empty() {
            self.failed = Some(PhysicsError::InvalidParameter);
            return Err(PhysicsError::InvalidParameter);
        }

        let res = match stage {
            0 if kind == TaskKind::BroadPhasePairs && range == (0..1) => {
                if self.executed_stages_mask != 0 {
                    Err(PhysicsError::InvalidParameter)
                } else {
                    let isolated = core::mem::take(&mut world.trial.isolated);
                    let r = world.step_stage_broadphase(
                        self.tick,
                        self.dt,
                        self.filter,
                        positions.as_ref(),
                        &isolated,
                    );
                    world.trial.isolated = isolated;
                    if r.is_ok() {
                        self.executed_stages_mask |= 1 << 0;
                    }
                    r
                }
            }
            1 if kind == TaskKind::NarrowPhaseCollide && range == (0..1) => {
                if (self.executed_stages_mask & (1 << 0)) == 0
                    || (self.executed_stages_mask & (1 << 1)) != 0
                {
                    Err(PhysicsError::InvalidParameter)
                } else {
                    let r = world.step_stage_narrowphase(
                        self.tick,
                        self.filter,
                        self.hooks,
                        self.scheduler,
                        positions.as_ref(),
                    );
                    if r.is_ok() {
                        self.executed_stages_mask |= 1 << 1;
                    }
                    r
                }
            }
            2 if kind == TaskKind::IslandSplit && range == (0..1) => {
                if (self.executed_stages_mask & 0b011) != 0b011
                    || (self.executed_stages_mask & (1 << 2)) != 0
                {
                    Err(PhysicsError::InvalidParameter)
                } else {
                    match world.step_stage_islands_and_prepare(
                        self.tick,
                        self.dt,
                        self.scheduler,
                        positions.as_ref(),
                    ) {
                        Ok((c, p)) => {
                            self.cacheable = c;
                            self.prep = p;
                            self.executed_stages_mask |= 1 << 2;
                            Ok(())
                        }
                        Err(e) => Err(e),
                    }
                }
            }
            3 if kind == TaskKind::SolverGang => {
                let start = range.start as u32;
                let end = range.end as u32;
                if (self.executed_stages_mask & PRE_FINALIZE_STAGES_MASK)
                    != PRE_FINALIZE_STAGES_MASK
                    || start != self.executed_substeps
                    || end > self.total_substeps
                {
                    Err(PhysicsError::InvalidParameter)
                } else {
                    let inline = InlineScheduler;
                    let solver_scheduler: &dyn TaskScheduler = if world.active.len()
                        < PARALLEL_WORLD_BODIES
                        && (!world.graph.color(1).contacts.is_empty()
                            || !world.graph.color(1).joints.is_empty())
                    {
                        &inline
                    } else {
                        self.scheduler
                    };
                    let r = solve_2d_substep_range(
                        &mut self.prep,
                        start..end,
                        &world.config,
                        &mut world.bodies,
                        &world.graph,
                        &mut world.solver_scratch,
                        &world.pairs_by_color,
                        &mut world.extensions,
                        &mut world.custom,
                        solver_scheduler,
                    );
                    if r.is_ok() {
                        self.executed_substeps = end;
                    }
                    r
                }
            }
            4 if kind == TaskKind::FinalizeBodies && range == (0..1) => {
                if (self.executed_stages_mask & PRE_FINALIZE_STAGES_MASK)
                    != PRE_FINALIZE_STAGES_MASK
                    || self.executed_substeps != self.total_substeps
                    || (self.executed_stages_mask & (1 << 4)) != 0
                {
                    Err(PhysicsError::InvalidParameter)
                } else {
                    let inline = InlineScheduler;
                    let solver_scheduler: &dyn TaskScheduler = if world.active.len()
                        < PARALLEL_WORLD_BODIES
                        && (!world.graph.color(1).contacts.is_empty()
                            || !world.graph.color(1).joints.is_empty())
                    {
                        &inline
                    } else {
                        self.scheduler
                    };
                    (|| -> Result<(), PhysicsError> {
                        let post_warm_digest = finish_2d_step(
                            &self.prep,
                            &world.config,
                            &mut world.bodies,
                            &mut world.contacts,
                            &mut world.joints,
                            &world.graph,
                            &mut world.solver_scratch,
                            &world.pairs_by_color,
                            &mut world.extensions,
                            &mut world.custom,
                            solver_scheduler,
                        )?;
                        world.step_stage_finalize_and_republish(
                            self.tick,
                            self.dt,
                            self.cacheable,
                            post_warm_digest,
                            self.filter,
                            self.hooks,
                            positions.as_mut().map(WorldPositions::borrow),
                        )?;
                        if world.collect_trial_retries() {
                            self.retry_requested = true;
                        } else {
                            self.executed_stages_mask |= 1 << 4;
                        }
                        Ok(())
                    })()
                }
            }
            _ => Err(PhysicsError::InvalidParameter),
        };

        if let Err(e) = res {
            self.failed = Some(e);
            return Err(e);
        }
        Ok(())
    }

    fn execute_batch(
        &mut self,
        world: &mut World2d,
        mut positions: Option<WorldPositions<'_>>,
        batch: StepBatch<'_>,
    ) -> Result<(), PhysicsError> {
        if let Some(err) = self.failed {
            return Err(err);
        }
        if batch.generation() != self.generation {
            self.failed = Some(PhysicsError::InvalidParameter);
            return Err(PhysicsError::InvalidParameter);
        }
        let kind = batch.kind();
        let stage = batch.stage();
        let range = batch.range();
        let mut ran = false;
        let mut result = Ok(());
        batch.execute(|_, _, _| {
            if !ran {
                ran = true;
                result = self.execute_stage(world, positions.take(), kind, stage, range.clone());
            }
        });
        if !ran {
            self.failed = Some(PhysicsError::InvalidParameter);
            return Err(PhysicsError::InvalidParameter);
        }
        result
    }

    fn execute_work(
        &mut self,
        world: &mut World2d,
        mut positions: Option<WorldPositions<'_>>,
        work: StepWork<'_>,
    ) -> Result<(), PhysicsError> {
        if let Some(err) = self.failed {
            return Err(err);
        }
        if work.generation() != self.generation {
            self.failed = Some(PhysicsError::InvalidParameter);
            return Err(PhysicsError::InvalidParameter);
        }
        let mut ran = false;
        let mut result = Ok(());
        work.execute(|kind, stage, index| {
            ran = true;
            result = self.execute_stage(world, positions.take(), kind, stage, index..(index + 1));
        });
        if !ran {
            self.failed = Some(PhysicsError::InvalidParameter);
            return Err(PhysicsError::InvalidParameter);
        }
        result
    }

    fn restart_for_retry(
        &mut self,
        world: &mut World2d,
        session: &mut StepSession,
        positions: Option<&mut [DVec2]>,
    ) -> Result<(), PhysicsError> {
        let _fp_guard = DeterministicFpGuard::enter();
        self.retry_requested = false;
        // Roll back the failed/woken trial attempt and restart the 5-stage plan so
        // pull-stepping produces 0-bit parity with `World2d::step` on wake & quarantine retries.
        world.abort_trial_attempt(positions, false);
        if let Err(e) = world.begin_trial_attempt() {
            world.restore_trial_outputs();
            self.already_aborted = true;
            self.failed = Some(e);
            return Err(e);
        }
        let plan = build_pull_plan(self.total_substeps);
        session.begin_step(self.generation, &plan);
        self.executed_stages_mask = 0;
        self.executed_substeps = 0;
        self.cacheable = false;
        self.prep = PreparedStep2d::default();
        Ok(())
    }

    fn rollback_if_needed(&mut self, world: &mut World2d, positions: Option<&mut [DVec2]>) {
        if self.committed {
            return;
        }
        self.committed = true;
        if !self.already_aborted {
            let _fp_guard = DeterministicFpGuard::enter();
            world.abort_trial_attempt(positions, true);
            self.already_aborted = true;
        }
    }

    fn finish_commit(
        &mut self,
        world: &mut World2d,
        mut positions: Option<WorldPositions<'_>>,
    ) -> Result<(), PhysicsError> {
        let _fp_guard = DeterministicFpGuard::enter();
        if let Some(err) = self.failed {
            self.rollback_if_needed(world, positions.as_mut().map(|p| &mut *p.positions));
            return Err(err);
        }
        world.undo.recording = false;
        if let Err(err) = world.commit_breakage() {
            self.failed = Some(err);
            self.rollback_if_needed(world, positions.as_mut().map(|p| &mut *p.positions));
            return Err(err);
        }
        world.targets.clear();
        world.record_stage_digest(
            world.step_index,
            DeterminismStage::PostSleepAndEvents,
            positions.as_ref(),
        );
        self.committed = true;
        Ok(())
    }
}

/// Stage executor paired with [`StepSession`] inside [`WorldStep2d::split`].
pub struct WorldStepExecutor2d<'a> {
    world: &'a mut World2d,
    core: PullStepCore<'a>,
}

impl WorldStepExecutor2d<'_> {
    /// Executes every unit in a claimed [`StepBatch`] in ascending order.
    pub fn execute_batch(&mut self, batch: StepBatch<'_>) -> Result<(), PhysicsError> {
        self.core.execute_batch(self.world, None, batch)
    }

    /// Executes a single claimed [`StepWork`] unit.
    pub fn execute_work(&mut self, work: StepWork<'_>) -> Result<(), PhysicsError> {
        self.core.execute_work(self.world, None, work)
    }
}

/// Active pull-model simulation tick created by [`World2d::begin_step`] or
/// [`World2d::begin_step_with_options`].
///
/// Advance with [`Self::continue_step`], [`Self::continue_step_batched`], or split out the
/// underlying [`StepSession`] via [`Self::split`] to drive [`StepSession::poll_batch`] directly,
/// then finalize with [`Self::finish_step`]. Dropping an unfinished `WorldStep2d` restores the
/// world's reusable session buffer and rolls back transactional state.
pub struct WorldStep2d<'a> {
    session: Option<StepSession>,
    exec: WorldStepExecutor2d<'a>,
}

impl<'a> WorldStep2d<'a> {
    #[inline]
    fn raw_session(&self) -> &StepSession {
        self.session.as_ref().expect("active step session")
    }

    /// Returns the currently active stage ordinal (`stage_count()` once all stages finish).
    #[inline]
    pub fn current_stage(&self) -> usize {
        self.raw_session().current_stage()
    }

    /// Returns the number of stages in this step plan (`5`).
    #[inline]
    pub fn stage_count(&self) -> usize {
        self.raw_session().stage_count()
    }

    /// Returns `true` if a claimed work unit or batch was abandoned or an executor error aborted
    /// this step.
    #[inline]
    pub fn is_aborted(&self) -> bool {
        self.raw_session().is_aborted() || self.exec.core.failed.is_some()
    }

    /// Returns `true` once all physical stages have been executed through the bound executor.
    #[inline]
    pub fn is_complete(&self) -> bool {
        self.raw_session().finish() && !self.is_aborted() && self.exec.core.is_stages_complete()
    }

    /// Splits this pull-step into its [`StepSession`] and [`WorldStepExecutor2d`] so an external
    /// scheduler or fiber loop can call [`StepSession::poll_batch`] directly.
    ///
    /// Every claimed batch/unit must be executed through the returned [`WorldStepExecutor2d`];
    /// skipping physical execution causes [`Self::finish_step`] to reject and roll back cleanly.
    #[inline]
    pub fn split(&mut self) -> (&StepSession, &mut WorldStepExecutor2d<'a>) {
        (
            self.session.as_ref().expect("active step session"),
            &mut self.exec,
        )
    }

    /// Claims and executes the next single unit of work.
    ///
    /// Returns `Ok(true)` if work was executed and more stages may remain, or `Ok(false)` once
    /// all stages are complete.
    pub fn continue_step(&mut self) -> Result<bool, PhysicsError> {
        self.continue_step_batched(1)
    }

    /// Claims and executes up to `max_units.max(1)` units from the active stage via
    /// [`StepSession::poll_batch`].
    ///
    /// Returns `Ok(true)` if a batch was executed (or a trial retry was armed), or `Ok(false)`
    /// once all stages are complete.
    pub fn continue_step_batched(&mut self, max_units: usize) -> Result<bool, PhysicsError> {
        if let Some(err) = self.exec.core.failed {
            return Err(err);
        }
        if self.exec.core.retry_requested {
            let session = self.session.as_mut().expect("active step session");
            self.exec
                .core
                .restart_for_retry(self.exec.world, session, None)?;
        }
        let outcome = {
            let session = self.session.as_ref().expect("active step session");
            match session.poll_batch(max_units.max(1)) {
                StepBatchPoll::Work(batch) => {
                    self.exec.execute_batch(batch)?;
                    Ok(true)
                }
                StepBatchPoll::Complete => Ok(false),
                StepBatchPoll::Pending => Ok(true),
                StepBatchPoll::Aborted => {
                    self.exec.core.failed = Some(PhysicsError::InvalidParameter);
                    Err(PhysicsError::InvalidParameter)
                }
            }
        }?;
        if outcome && self.exec.core.retry_requested {
            let session = self.session.as_mut().expect("active step session");
            self.exec
                .core
                .restart_for_retry(self.exec.world, session, None)?;
        }
        Ok(outcome)
    }

    /// Drains any remaining stages (including any trial wake/quarantine retry), verifies every
    /// physical stage actually executed through the bound executor, commits step outputs, and
    /// returns the reusable [`StepSession`] to the world.
    ///
    /// # Errors
    ///
    /// Returns [`PhysicsError::InvalidParameter`] if the session was aborted or any stage was
    /// bypassed, or propagates any solver/hook error after rolling back to the exact pre-step
    /// committed state.
    pub fn finish_step(mut self) -> Result<(), PhysicsError> {
        let drain = (|| -> Result<(), PhysicsError> {
            while self.continue_step()? {}
            if self.raw_session().is_aborted() || !self.exec.core.is_stages_complete() {
                self.exec.core.failed = Some(PhysicsError::InvalidParameter);
                return Err(PhysicsError::InvalidParameter);
            }
            Ok(())
        })();
        let result = match drain {
            Ok(()) => self.exec.core.finish_commit(self.exec.world, None),
            Err(err) => {
                self.exec.core.rollback_if_needed(self.exec.world, None);
                Err(err)
            }
        };
        if let Some(session) = self.session.take() {
            self.exec.world.step_session = session;
        }
        result
    }
}

impl Drop for WorldStep2d<'_> {
    fn drop(&mut self) {
        if !self.exec.core.committed {
            self.exec.core.rollback_if_needed(self.exec.world, None);
        }
        if let Some(session) = self.session.take() {
            self.exec.world.step_session = session;
        }
    }
}

impl World2d {
    fn prepare_pull_step(&mut self, dt: f32) -> Result<(u64, u32), PhysicsError> {
        if !dt.is_finite() || !self.gravity.is_finite() {
            return Err(PhysicsError::NonFinite);
        }
        if !(1.0e-8..=1.0e3).contains(&dt) {
            return Err(PhysicsError::InvalidParameter);
        }
        self.config.validate()?;
        let _fp_guard = DeterministicFpGuard::enter();

        self.compact_contacts();
        self.begin_trial_capture();
        if let Err(e) = self.begin_trial_attempt() {
            self.restore_trial_outputs();
            return Err(e);
        }

        let tick = self.step_index + 1;
        let total_substeps = self
            .config
            .substeps
            .saturating_add(self.config.extra_substeps)
            .max(1);
        Ok((tick, total_substeps))
    }

    /// Starts a pull-model fixed tick using [`InlineScheduler`] and [`AllowAllContactFilter`].
    ///
    /// Produces a bit-identical simulation state to [`Self::step`] with zero steady-state heap
    /// allocations. Dropping the returned [`WorldStep2d`] without calling
    /// [`WorldStep2d::finish_step`] rolls back the world to its exact pre-step committed state.
    ///
    /// # Errors
    ///
    /// Returns [`PhysicsError::NonFinite`] if `dt` or world gravity is non-finite, or
    /// [`PhysicsError::InvalidParameter`] if `dt` is outside `1e-8..=1e3` or the solver config
    /// is invalid.
    pub fn begin_step(&mut self, dt: f32) -> Result<WorldStep2d<'_>, PhysicsError> {
        self.begin_step_with_options(dt, &InlineScheduler, &AllowAllContactFilter, None)
    }

    /// Starts a pull-model fixed tick with an explicit host scheduler, parallel pair filter, and
    /// optional ordered physics hooks.
    ///
    /// # Errors
    ///
    /// Returns [`PhysicsError::NonFinite`] if `dt` or world gravity is non-finite, or
    /// [`PhysicsError::InvalidParameter`] if `dt` is outside `1e-8..=1e3` or the solver config
    /// is invalid.
    pub fn begin_step_with_options<'a>(
        &'a mut self,
        dt: f32,
        scheduler: &'a dyn TaskScheduler,
        filter: &'a dyn PureParallelContactFilter,
        hooks: Option<&'a dyn PhysicsHooks2d>,
    ) -> Result<WorldStep2d<'a>, PhysicsError> {
        let (tick, total_substeps) = self.prepare_pull_step(dt)?;
        let plan = build_pull_plan(total_substeps);
        let mut session = core::mem::take(&mut self.step_session);
        session.begin_step(tick, &plan);
        Ok(WorldStep2d {
            session: Some(session),
            exec: WorldStepExecutor2d {
                world: self,
                core: PullStepCore::new(dt, tick, total_substeps, scheduler, filter, hooks),
            },
        })
    }
}

/// Stage executor paired with [`StepSession`] inside [`WorldStep2dF64::split`].
#[cfg(feature = "f64-world")]
pub struct WorldStepExecutor2dF64<'a> {
    world: &'a mut World2dF64,
    core: PullStepCore<'a>,
}

#[cfg(feature = "f64-world")]
impl WorldStepExecutor2dF64<'_> {
    /// Executes every unit in a claimed [`StepBatch`] in ascending order.
    pub fn execute_batch(&mut self, batch: StepBatch<'_>) -> Result<(), PhysicsError> {
        let positions = Some(WorldPositions {
            origin: self.world.origin,
            positions: &mut self.world.world_positions,
            previous: &mut self.world.previous,
        });
        self.core
            .execute_batch(&mut self.world.inner, positions, batch)
    }

    /// Executes a single claimed [`StepWork`] unit.
    pub fn execute_work(&mut self, work: StepWork<'_>) -> Result<(), PhysicsError> {
        let positions = Some(WorldPositions {
            origin: self.world.origin,
            positions: &mut self.world.world_positions,
            previous: &mut self.world.previous,
        });
        self.core
            .execute_work(&mut self.world.inner, positions, work)
    }
}

/// Active pull-model simulation tick created by [`World2dF64::begin_step`] or
/// [`World2dF64::begin_step_with_options`].
///
/// Advance with [`Self::continue_step`], [`Self::continue_step_batched`], or [`Self::split`],
/// then finalize with [`Self::finish_step`] to publish authoritative `f64` moved bodies. Dropping
/// an unfinished `WorldStep2dF64` restores exact pre-step committed state including `f64` world
/// positions.
#[cfg(feature = "f64-world")]
pub struct WorldStep2dF64<'a> {
    session: Option<StepSession>,
    exec: WorldStepExecutor2dF64<'a>,
}

#[cfg(feature = "f64-world")]
impl<'a> WorldStep2dF64<'a> {
    #[inline]
    fn raw_session(&self) -> &StepSession {
        self.session.as_ref().expect("active step session")
    }

    /// Returns the currently active stage ordinal (`stage_count()` once all stages finish).
    #[inline]
    pub fn current_stage(&self) -> usize {
        self.raw_session().current_stage()
    }

    /// Returns the number of stages in this step plan (`5`).
    #[inline]
    pub fn stage_count(&self) -> usize {
        self.raw_session().stage_count()
    }

    /// Returns `true` if a claimed work unit or batch was abandoned or an executor error aborted
    /// this step.
    #[inline]
    pub fn is_aborted(&self) -> bool {
        self.raw_session().is_aborted() || self.exec.core.failed.is_some()
    }

    /// Returns `true` once all physical stages have been executed through the bound executor.
    #[inline]
    pub fn is_complete(&self) -> bool {
        self.raw_session().finish() && !self.is_aborted() && self.exec.core.is_stages_complete()
    }

    /// Splits this pull-step into its [`StepSession`] and [`WorldStepExecutor2dF64`] so an
    /// external scheduler or fiber loop can call [`StepSession::poll_batch`] directly.
    #[inline]
    pub fn split(&mut self) -> (&StepSession, &mut WorldStepExecutor2dF64<'a>) {
        (
            self.session.as_ref().expect("active step session"),
            &mut self.exec,
        )
    }

    /// Claims and executes the next single unit of work.
    pub fn continue_step(&mut self) -> Result<bool, PhysicsError> {
        self.continue_step_batched(1)
    }

    /// Claims and executes up to `max_units.max(1)` units from the active stage via
    /// [`StepSession::poll_batch`].
    pub fn continue_step_batched(&mut self, max_units: usize) -> Result<bool, PhysicsError> {
        if let Some(err) = self.exec.core.failed {
            return Err(err);
        }
        if self.exec.core.retry_requested {
            let session = self.session.as_mut().expect("active step session");
            self.exec.core.restart_for_retry(
                &mut self.exec.world.inner,
                session,
                Some(&mut self.exec.world.world_positions),
            )?;
        }
        let outcome = {
            let session = self.session.as_ref().expect("active step session");
            match session.poll_batch(max_units.max(1)) {
                StepBatchPoll::Work(batch) => {
                    self.exec.execute_batch(batch)?;
                    Ok(true)
                }
                StepBatchPoll::Complete => Ok(false),
                StepBatchPoll::Pending => Ok(true),
                StepBatchPoll::Aborted => {
                    self.exec.core.failed = Some(PhysicsError::InvalidParameter);
                    Err(PhysicsError::InvalidParameter)
                }
            }
        }?;
        if outcome && self.exec.core.retry_requested {
            let session = self.session.as_mut().expect("active step session");
            self.exec.core.restart_for_retry(
                &mut self.exec.world.inner,
                session,
                Some(&mut self.exec.world.world_positions),
            )?;
        }
        Ok(outcome)
    }

    /// Drains any remaining stages, commits step outputs, publishes authoritative `f64` moved
    /// bodies, and returns the reusable [`StepSession`] to the world.
    pub fn finish_step(mut self) -> Result<(), PhysicsError> {
        let drain = (|| -> Result<(), PhysicsError> {
            while self.continue_step()? {}
            if self.raw_session().is_aborted() || !self.exec.core.is_stages_complete() {
                self.exec.core.failed = Some(PhysicsError::InvalidParameter);
                return Err(PhysicsError::InvalidParameter);
            }
            Ok(())
        })();
        let result = match drain {
            Ok(()) => {
                let positions = Some(WorldPositions {
                    origin: self.exec.world.origin,
                    positions: &mut self.exec.world.world_positions,
                    previous: &mut self.exec.world.previous,
                });
                let res = self
                    .exec
                    .core
                    .finish_commit(&mut self.exec.world.inner, positions);
                if res.is_ok() {
                    self.exec.world.publish_moves_f64();
                }
                res
            }
            Err(err) => {
                self.exec.core.rollback_if_needed(
                    &mut self.exec.world.inner,
                    Some(&mut self.exec.world.world_positions),
                );
                Err(err)
            }
        };
        if let Some(session) = self.session.take() {
            self.exec.world.inner.step_session = session;
        }
        result
    }
}

#[cfg(feature = "f64-world")]
impl Drop for WorldStep2dF64<'_> {
    fn drop(&mut self) {
        if !self.exec.core.committed {
            self.exec.core.rollback_if_needed(
                &mut self.exec.world.inner,
                Some(&mut self.exec.world.world_positions),
            );
        }
        if let Some(session) = self.session.take() {
            self.exec.world.inner.step_session = session;
        }
    }
}

#[cfg(feature = "f64-world")]
impl World2dF64 {
    /// Starts a pull-model fixed tick on this hybrid `f64` world using [`InlineScheduler`] and
    /// [`AllowAllContactFilter`].
    ///
    /// # Errors
    ///
    /// Returns [`PhysicsError::NonFinite`] if `dt` or world gravity is non-finite, or
    /// [`PhysicsError::InvalidParameter`] if `dt` is outside `1e-8..=1e3` or the solver config
    /// is invalid.
    pub fn begin_step(&mut self, dt: f32) -> Result<WorldStep2dF64<'_>, PhysicsError> {
        self.begin_step_with_options(dt, &InlineScheduler, &AllowAllContactFilter, None)
    }

    /// Starts a pull-model fixed tick on this hybrid `f64` world with an explicit host scheduler,
    /// parallel pair filter, and optional ordered physics hooks.
    ///
    /// # Errors
    ///
    /// Returns [`PhysicsError::NonFinite`] if `dt` or world gravity is non-finite, or
    /// [`PhysicsError::InvalidParameter`] if `dt` is outside `1e-8..=1e3` or the solver config
    /// is invalid.
    pub fn begin_step_with_options<'a>(
        &'a mut self,
        dt: f32,
        scheduler: &'a dyn TaskScheduler,
        filter: &'a dyn PureParallelContactFilter,
        hooks: Option<&'a dyn PhysicsHooks2d>,
    ) -> Result<WorldStep2dF64<'a>, PhysicsError> {
        let (tick, total_substeps) = self.inner.prepare_pull_step(dt)?;
        let plan = build_pull_plan(total_substeps);
        let mut session = core::mem::take(&mut self.inner.step_session);
        session.begin_step(tick, &plan);
        Ok(WorldStep2dF64 {
            session: Some(session),
            exec: WorldStepExecutor2dF64 {
                world: self,
                core: PullStepCore::new(dt, tick, total_substeps, scheduler, filter, hooks),
            },
        })
    }
}
impl World2d {
    /// Begin a pull tick with the hook's own pair filter.
    pub fn begin_step_with_hooks<'a>(
        &'a mut self,
        dt: f32,
        scheduler: &'a dyn TaskScheduler,
        hooks: &'a dyn PhysicsHooks2d,
    ) -> Result<WorldStep2d<'a>, PhysicsError> {
        self.begin_step_with_options(dt, scheduler, hooks.pair_filter(), Some(hooks))
    }
}
#[cfg(feature = "f64-world")]
impl World2dF64 {
    /// Begin a pull tick with the hook's own pair filter.
    pub fn begin_step_with_hooks<'a>(
        &'a mut self,
        dt: f32,
        scheduler: &'a dyn TaskScheduler,
        hooks: &'a dyn PhysicsHooks2d,
    ) -> Result<WorldStep2dF64<'a>, PhysicsError> {
        self.begin_step_with_options(dt, scheduler, hooks.pair_filter(), Some(hooks))
    }
}
