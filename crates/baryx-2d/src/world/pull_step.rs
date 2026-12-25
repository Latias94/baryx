//! Pull-model 2D simulation stepping built on [`baryx_core::scheduler::StepSession::poll_batch`].
//!
//! Splits a tick into five deterministic stages (`BroadPhasePairs`, `NarrowPhaseCollide`,
//! `IslandSplit`, `SolverGang(substeps)`, `FinalizeBodies`) backed by the same transactional
//! [`StepTrial`] machinery as [`World2d::step`], so hosts with custom frame budgets or
//! fiber/async executors can pull work incrementally (or cancel cleanly via [`World2d::cancel_step`])
//! while producing **0-bit identical** results to [`World2d::step`].

use super::*;
use crate::solver::{PreparedStep2d, finish_2d_step, solve_2d_substep_range};
use baryx_core::scheduler::{InlineScheduler, StepBatchPoll, StepSession, StepStage, TaskKind};

/// Progress status returned by [`World2d::continue_step`] and
/// [`World2d::continue_step_with_scheduler`].
#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub enum StepStatus2d {
    /// One pull batch executed; keep calling `continue_step` until [`Self::Complete`].
    InProgress {
        /// Phase classification of the executed batch.
        kind: TaskKind,
        /// Zero-based stage ordinal in the active step plan.
        stage: usize,
        /// Total number of stages in the active plan.
        stage_count: usize,
        /// Number of units executed during this call (`>= 1`).
        units_executed: usize,
    },
    /// All stages finished and the tick is committed (`moved_bodies()` and `events()` are ready).
    Complete,
}

/// Read-only progress view of a pull-model 2D step session.
#[derive(Copy, Clone, Debug, Eq, PartialEq, Default)]
pub struct StepProgress2d {
    /// Zero-based currently active stage ordinal (`stage_count` once complete, `0` when idle).
    pub stage: usize,
    /// Total number of stages in the active plan (`0` when idle).
    pub stage_count: usize,
    /// `true` if the active session was aborted.
    pub aborted: bool,
    /// `true` if all stages in the session have finished.
    pub complete: bool,
}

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

#[derive(Default)]
pub(super) struct PullStepState2d {
    session: StepSession,
    active: bool,
    dt: f32,
    tick: u64,
    total_substeps: u32,
    executed_stages_mask: u8,
    executed_substeps: u32,
    cacheable: bool,
    prep: PreparedStep2d,
}

impl Clone for PullStepState2d {
    fn clone(&self) -> Self {
        // Cloned worlds start with an idle pull-step session (rolled back to committed state by
        // `World2d::clone` whenever a pull-step was active).
        Self::default()
    }
}

impl core::fmt::Debug for PullStepState2d {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("PullStepState2d")
            .field("active", &self.active)
            .field("dt", &self.dt)
            .field("tick", &self.tick)
            .field("total_substeps", &self.total_substeps)
            .field("executed_stages_mask", &self.executed_stages_mask)
            .field("executed_substeps", &self.executed_substeps)
            .finish()
    }
}

impl PullStepState2d {
    #[inline]
    pub(super) fn is_active(&self) -> bool {
        self.active
    }

    #[inline]
    pub(super) fn reset(&mut self) {
        self.active = false;
        self.dt = 0.0;
        self.tick = 0;
        self.total_substeps = 0;
        self.executed_stages_mask = 0;
        self.executed_substeps = 0;
        self.cacheable = false;
        self.prep = PreparedStep2d::default();
    }

    #[inline]
    pub(super) fn progress(&self) -> StepProgress2d {
        if !self.active {
            return StepProgress2d::default();
        }
        StepProgress2d {
            stage: self.session.current_stage(),
            stage_count: self.session.stage_count(),
            aborted: self.session.is_aborted(),
            complete: self.session.finish()
                && self.executed_stages_mask == ALL_NON_SOLVER_STAGES_MASK
                && self.executed_substeps == self.total_substeps,
        }
    }
}

impl World2d {
    /// Returns `true` while a pull-model step initiated via [`Self::begin_step`] is in progress.
    #[inline]
    pub fn is_step_in_progress(&self) -> bool {
        self.pull_step.is_active()
    }

    /// Returns a read-only progress snapshot of the active pull-model step session.
    #[inline]
    pub fn step_progress(&self) -> StepProgress2d {
        self.pull_step.progress()
    }

    /// Returns the zero-based active stage ordinal of the pull-model step (`0` when idle).
    #[inline]
    pub fn pull_step_stage(&self) -> usize {
        self.pull_step.progress().stage
    }

    /// Returns the total number of stages in the active pull-model step plan (`0` when idle).
    #[inline]
    pub fn pull_step_stage_count(&self) -> usize {
        self.pull_step.progress().stage_count
    }

    /// Cancels an active pull-model step and restores the exact committed pre-step world state
    /// (including previous `events()`, `moved_bodies()`, and solver scratch mappings).
    /// No-op when no pull-model step is active.
    pub fn cancel_step(&mut self) {
        self.cancel_step_inner(None);
    }

    pub(super) fn cancel_step_inner(&mut self, positions: Option<&mut [DVec2]>) {
        if !self.pull_step.is_active() {
            return;
        }
        let _fp_guard = DeterministicFpGuard::enter();
        self.pull_step.reset();
        self.abort_trial_attempt(positions, true);
    }

    /// Begins a pull-model fixed-timestep tick (`dt > 0.0`) backed by an internal [`StepSession`].
    ///
    /// Advance the step by calling [`Self::continue_step`] or
    /// [`Self::continue_step_with_scheduler`] until [`StepStatus2d::Complete`] is returned, or
    /// roll back cleanly at any stage via [`Self::cancel_step`]. Direct world mutators are
    /// rejected with [`PhysicsError::InvalidParameter`] while a pull-model step is active.
    /// Produces **0-bit identical** simulation state to [`Self::step`] for any `max_units` batch
    /// size and worker count.
    pub fn begin_step(&mut self, dt: f32) -> Result<(), PhysicsError> {
        if self.pull_step.is_active() {
            return Err(PhysicsError::InvalidParameter);
        }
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
        let plan = build_pull_plan(total_substeps);
        self.pull_step.session.begin_step(tick, &plan);
        self.pull_step.active = true;
        self.pull_step.dt = dt;
        self.pull_step.tick = tick;
        self.pull_step.total_substeps = total_substeps;
        self.pull_step.executed_stages_mask = 0;
        self.pull_step.executed_substeps = 0;
        self.pull_step.cacheable = false;
        self.pull_step.prep = PreparedStep2d::default();
        Ok(())
    }

    /// Advances an active pull-model step by up to `max_units` work units on the calling thread.
    pub fn continue_step(&mut self, max_units: usize) -> Result<StepStatus2d, PhysicsError> {
        self.continue_step_with_scheduler(max_units, &InlineScheduler)
    }

    /// Advances an active pull-model step by up to `max_units` work units using `scheduler`.
    pub fn continue_step_with_scheduler(
        &mut self,
        max_units: usize,
        scheduler: &dyn TaskScheduler,
    ) -> Result<StepStatus2d, PhysicsError> {
        self.continue_step_inner(max_units, scheduler, None)
    }

    pub(super) fn continue_step_inner(
        &mut self,
        max_units: usize,
        scheduler: &dyn TaskScheduler,
        mut positions: Option<WorldPositions<'_>>,
    ) -> Result<StepStatus2d, PhysicsError> {
        if !self.pull_step.is_active() {
            return Err(PhysicsError::InvalidParameter);
        }
        let _fp_guard = DeterministicFpGuard::enter();
        let mut ps = core::mem::take(&mut self.pull_step);
        let dt = ps.dt;
        let tick = ps.tick;
        let total_substeps = ps.total_substeps;
        let stage_count = ps.session.stage_count();

        let mut retry_info: Option<(TaskKind, usize, usize)> = None;
        let mut already_aborted = false;
        let status = {
            let PullStepState2d {
                session,
                executed_stages_mask,
                executed_substeps,
                cacheable,
                prep,
                ..
            } = &mut ps;
            let poll_res = match session.poll_batch(max_units.max(1)) {
                StepBatchPoll::Work(batch) => {
                    let kind = batch.kind();
                    let stage = batch.stage();
                    let range = batch.range();
                    let units_executed = batch.len();
                    let mut err: Option<PhysicsError> = None;

                    match stage {
                        0 => {
                            let isolated = core::mem::take(&mut self.trial.isolated);
                            batch.execute(|_, _, _| {
                                if let Err(e) = self.step_stage_broadphase(
                                    tick,
                                    dt,
                                    &AllowAllContactFilter,
                                    positions.as_ref(),
                                    &isolated,
                                ) {
                                    err = Some(e);
                                } else {
                                    *executed_stages_mask |= 1 << 0;
                                }
                            });
                            self.trial.isolated = isolated;
                        }
                        1 => {
                            batch.execute(|_, _, _| {
                                if (*executed_stages_mask & (1 << 0)) == 0 {
                                    err = Some(PhysicsError::InvalidParameter);
                                    return;
                                }
                                if let Err(e) = self.step_stage_narrowphase(
                                    tick,
                                    &AllowAllContactFilter,
                                    None,
                                    scheduler,
                                    positions.as_ref(),
                                ) {
                                    err = Some(e);
                                } else {
                                    *executed_stages_mask |= 1 << 1;
                                }
                            });
                        }
                        2 => {
                            batch.execute(|_, _, _| {
                                if (*executed_stages_mask & 0b011) != 0b011 {
                                    err = Some(PhysicsError::InvalidParameter);
                                    return;
                                }
                                match self.step_stage_islands_and_prepare(
                                    tick,
                                    dt,
                                    scheduler,
                                    positions.as_ref(),
                                ) {
                                    Ok((c, p)) => {
                                        *cacheable = c;
                                        *prep = p;
                                        *executed_stages_mask |= 1 << 2;
                                    }
                                    Err(e) => err = Some(e),
                                }
                            });
                        }
                        3 => {
                            let inline = InlineScheduler;
                            let solver_scheduler: &dyn TaskScheduler = if self.active.len()
                                < PARALLEL_WORLD_BODIES
                                && (!self.graph.color(1).contacts.is_empty()
                                    || !self.graph.color(1).joints.is_empty())
                            {
                                &inline
                            } else {
                                scheduler
                            };
                            let sub_range = (range.start as u32)..(range.end as u32);
                            let mut ran = false;
                            batch.execute(|_, _, _| {
                                if !ran {
                                    ran = true;
                                    if (*executed_stages_mask & PRE_FINALIZE_STAGES_MASK)
                                        != PRE_FINALIZE_STAGES_MASK
                                    {
                                        err = Some(PhysicsError::InvalidParameter);
                                        return;
                                    }
                                    if let Err(e) = solve_2d_substep_range(
                                        prep,
                                        sub_range.clone(),
                                        &self.config,
                                        &mut self.bodies,
                                        &self.graph,
                                        &mut self.solver_scratch,
                                        &self.pairs_by_color,
                                        &mut self.extensions,
                                        &mut self.custom,
                                        solver_scheduler,
                                    ) {
                                        err = Some(e);
                                    } else {
                                        *executed_substeps = executed_substeps
                                            .saturating_add(sub_range.len() as u32);
                                    }
                                }
                            });
                        }
                        4 => {
                            let inline = InlineScheduler;
                            let solver_scheduler: &dyn TaskScheduler = if self.active.len()
                                < PARALLEL_WORLD_BODIES
                                && (!self.graph.color(1).contacts.is_empty()
                                    || !self.graph.color(1).joints.is_empty())
                            {
                                &inline
                            } else {
                                scheduler
                            };
                            batch.execute(|_, _, _| {
                                if (*executed_stages_mask & PRE_FINALIZE_STAGES_MASK)
                                    != PRE_FINALIZE_STAGES_MASK
                                    || *executed_substeps != total_substeps
                                {
                                    err = Some(PhysicsError::InvalidParameter);
                                    return;
                                }
                                let res = (|| -> Result<(), PhysicsError> {
                                    let post_warm_digest = finish_2d_step(
                                        prep,
                                        &self.config,
                                        &mut self.bodies,
                                        &mut self.contacts,
                                        &mut self.joints,
                                        &self.graph,
                                        &mut self.solver_scratch,
                                        &self.pairs_by_color,
                                        &mut self.extensions,
                                        &mut self.custom,
                                        solver_scheduler,
                                    )?;
                                    self.step_stage_finalize_and_republish(
                                        tick,
                                        dt,
                                        *cacheable,
                                        post_warm_digest,
                                        &AllowAllContactFilter,
                                        None,
                                        positions.as_mut().map(WorldPositions::borrow),
                                    )?;
                                    if self.collect_trial_retries() {
                                        retry_info = Some((kind, stage, units_executed));
                                        return Ok(());
                                    }
                                    self.undo.recording = false;
                                    self.commit_breakage()?;
                                    self.targets.clear();
                                    self.record_stage_digest(
                                        self.step_index,
                                        DeterminismStage::PostSleepAndEvents,
                                        positions.as_ref(),
                                    );
                                    *executed_stages_mask |= 1 << 4;
                                    Ok(())
                                })();
                                if let Err(e) = res {
                                    err = Some(e);
                                }
                            });
                        }
                        _ => {
                            err = Some(PhysicsError::InvalidParameter);
                        }
                    }

                    if let Some(e) = err {
                        Err(e)
                    } else if retry_info.is_some() {
                        Ok(StepStatus2d::InProgress {
                            kind,
                            stage,
                            stage_count,
                            units_executed,
                        })
                    } else if session.finish() {
                        if *executed_stages_mask == ALL_NON_SOLVER_STAGES_MASK
                            && *executed_substeps == total_substeps
                        {
                            Ok(StepStatus2d::Complete)
                        } else {
                            Err(PhysicsError::InvalidParameter)
                        }
                    } else {
                        Ok(StepStatus2d::InProgress {
                            kind,
                            stage,
                            stage_count,
                            units_executed,
                        })
                    }
                }
                StepBatchPoll::Complete => {
                    if *executed_stages_mask == ALL_NON_SOLVER_STAGES_MASK
                        && *executed_substeps == total_substeps
                    {
                        Ok(StepStatus2d::Complete)
                    } else {
                        Err(PhysicsError::InvalidParameter)
                    }
                }
                StepBatchPoll::Pending | StepBatchPoll::Aborted => {
                    Err(PhysicsError::InvalidParameter)
                }
            };
            if let Some((kind, stage, units_executed)) = retry_info {
                // Roll back the failed/woken trial attempt and restart the 5-stage plan so
                // pull-stepping produces 0-bit parity with `World2d::step` on wake &
                // quarantine retries.
                self.abort_trial_attempt(positions.as_mut().map(|p| &mut *p.positions), false);
                if let Err(e) = self.begin_trial_attempt() {
                    self.restore_trial_outputs();
                    already_aborted = true;
                    Err(e)
                } else {
                    let plan = build_pull_plan(total_substeps);
                    session.begin_step(tick, &plan);
                    *executed_stages_mask = 0;
                    *executed_substeps = 0;
                    *cacheable = false;
                    *prep = PreparedStep2d::default();
                    Ok(StepStatus2d::InProgress {
                        kind,
                        stage,
                        stage_count,
                        units_executed,
                    })
                }
            } else {
                poll_res
            }
        };

        if let Err(e) = status {
            ps.reset();
            self.pull_step = ps;
            if !already_aborted {
                self.abort_trial_attempt(positions.as_mut().map(|p| &mut *p.positions), true);
            }
            return Err(e);
        }
        if matches!(status, Ok(StepStatus2d::Complete)) {
            ps.reset();
        }
        self.pull_step = ps;
        status
    }
}

#[cfg(feature = "f64-world")]
impl World2dF64 {
    /// Returns `true` while a pull-model step initiated via [`Self::begin_step`] is in progress.
    #[inline]
    pub fn is_step_in_progress(&self) -> bool {
        self.inner.is_step_in_progress()
    }

    /// Returns a read-only progress snapshot of the active pull-model step session.
    #[inline]
    pub fn step_progress(&self) -> StepProgress2d {
        self.inner.step_progress()
    }

    /// Returns the zero-based active stage ordinal of the pull-model step (`0` when idle).
    #[inline]
    pub fn pull_step_stage(&self) -> usize {
        self.inner.pull_step_stage()
    }

    /// Returns the total number of stages in the active pull-model step plan (`0` when idle).
    #[inline]
    pub fn pull_step_stage_count(&self) -> usize {
        self.inner.pull_step_stage_count()
    }

    /// Cancels an active pull-model step and restores the exact committed pre-step state
    /// including authoritative `f64` world positions.
    #[inline]
    pub fn cancel_step(&mut self) {
        self.inner
            .cancel_step_inner(Some(&mut self.world_positions));
    }

    /// Begins a pull-model fixed-timestep tick on this hybrid `f64` world.
    #[inline]
    pub fn begin_step(&mut self, dt: f32) -> Result<(), PhysicsError> {
        self.inner.begin_step(dt)
    }

    /// Advances an active pull-model step by up to `max_units` work units on the calling thread.
    pub fn continue_step(&mut self, max_units: usize) -> Result<StepStatus2d, PhysicsError> {
        self.continue_step_with_scheduler(max_units, &InlineScheduler)
    }

    /// Advances an active pull-model step by up to `max_units` work units using `scheduler`,
    /// publishing authoritative `f64` moved bodies when [`StepStatus2d::Complete`] is reached.
    pub fn continue_step_with_scheduler(
        &mut self,
        max_units: usize,
        scheduler: &dyn TaskScheduler,
    ) -> Result<StepStatus2d, PhysicsError> {
        let status = self.inner.continue_step_inner(
            max_units,
            scheduler,
            Some(WorldPositions {
                origin: self.origin,
                positions: &mut self.world_positions,
                previous: &mut self.previous,
            }),
        )?;
        if status == StepStatus2d::Complete {
            self.publish_moves_f64();
        }
        Ok(status)
    }
}
