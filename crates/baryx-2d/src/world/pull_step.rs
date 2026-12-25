//! Pull-model 2D simulation stepping built on [`baryx_core::scheduler::StepSession::poll_batch`].
//!
//! Splits a tick into five deterministic stages (`BroadPhasePairs`, `NarrowPhaseCollide`,
//! `IslandSplit`, `SolverGang(substeps)`, `FinalizeBodies`) so hosts with custom frame budgets or
//! fiber/async executors can pull work incrementally while producing **0-bit identical** results to
//! [`World2d::step`].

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
        /// Zero-based stage ordinal in the active [`StepSession`] plan.
        stage: usize,
        /// Total number of stages in the active plan.
        stage_count: usize,
        /// Number of units executed during this call (`>= 1`).
        units_executed: usize,
    },
    /// All stages finished and the tick is committed (`moved_bodies()` and `events()` are ready).
    Complete,
}

#[derive(Default)]
pub(super) struct PullStepState2d {
    session: StepSession,
    active: bool,
    dt: f32,
    tick: u64,
    cacheable: bool,
    prep: PreparedStep2d,
}

impl Clone for PullStepState2d {
    fn clone(&self) -> Self {
        // Cloned worlds start with an idle pull-step session.
        Self::default()
    }
}

impl core::fmt::Debug for PullStepState2d {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("PullStepState2d")
            .field("active", &self.active)
            .field("dt", &self.dt)
            .field("tick", &self.tick)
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
        self.cacheable = false;
        self.prep = PreparedStep2d::default();
    }

    #[inline]
    pub(super) fn session(&self) -> &StepSession {
        &self.session
    }
}

impl World2d {
    /// Returns `true` while a pull-model step initiated via [`Self::begin_step`] is in progress.
    #[inline]
    pub fn is_step_in_progress(&self) -> bool {
        self.pull_step.is_active()
    }

    /// Borrows the underlying [`StepSession`] for inspecting stage counts and progress counters.
    #[inline]
    pub fn step_session(&self) -> &StepSession {
        self.pull_step.session()
    }

    /// Begins a pull-model fixed-timestep tick (`dt > 0.0`) backed by [`StepSession::poll_batch`].
    ///
    /// Advance the step by calling [`Self::continue_step`] or
    /// [`Self::continue_step_with_scheduler`] until [`StepStatus2d::Complete`] is returned.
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
        let tick = self.step_index + 1;
        let total_substeps = self
            .config
            .substeps
            .saturating_add(self.config.extra_substeps)
            .max(1);
        let plan = [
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
        ];
        self.pull_step.session.begin_step(tick, &plan);
        self.pull_step.active = true;
        self.pull_step.dt = dt;
        self.pull_step.tick = tick;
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
        let stage_count = ps.session.stage_count();

        let status = {
            let PullStepState2d {
                session,
                cacheable,
                prep,
                ..
            } = &mut ps;
            match session.poll_batch(max_units.max(1)) {
                StepBatchPoll::Work(batch) => {
                    let kind = batch.kind();
                    let stage = batch.stage();
                    let range = batch.range();
                    let units_executed = batch.len();
                    let mut err: Option<PhysicsError> = None;

                    match stage {
                        0 => {
                            batch.execute(|_, _, _| {
                                if let Err(e) = self.step_stage_broadphase(
                                    tick,
                                    dt,
                                    &AllowAllContactFilter,
                                    positions.as_ref(),
                                    &[],
                                ) {
                                    err = Some(e);
                                }
                            });
                        }
                        1 => {
                            batch.execute(|_, _, _| {
                                if let Err(e) = self.step_stage_narrowphase(
                                    tick,
                                    &AllowAllContactFilter,
                                    None,
                                    scheduler,
                                    positions.as_ref(),
                                ) {
                                    err = Some(e);
                                }
                            });
                        }
                        2 => {
                            batch.execute(|_, _, _| {
                                match self.step_stage_islands_and_prepare(
                                    tick,
                                    dt,
                                    scheduler,
                                    positions.as_ref(),
                                ) {
                                    Ok((c, p)) => {
                                        *cacheable = c;
                                        *prep = p;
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
                                    self.commit_breakage()?;
                                    self.targets.clear();
                                    self.record_stage_digest(
                                        self.step_index,
                                        DeterminismStage::PostSleepAndEvents,
                                        positions.as_ref(),
                                    );
                                    Ok(())
                                })();
                                if let Err(e) = res {
                                    err = Some(e);
                                }
                            });
                        }
                        _ => {}
                    }

                    if let Some(e) = err {
                        Err(e)
                    } else if session.finish() {
                        Ok(StepStatus2d::Complete)
                    } else {
                        Ok(StepStatus2d::InProgress {
                            kind,
                            stage,
                            stage_count,
                            units_executed,
                        })
                    }
                }
                StepBatchPoll::Complete => Ok(StepStatus2d::Complete),
                StepBatchPoll::Pending | StepBatchPoll::Aborted => {
                    Err(PhysicsError::InvalidParameter)
                }
            }
        };

        if matches!(status, Ok(StepStatus2d::Complete) | Err(_)) {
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

    /// Borrows the underlying [`StepSession`] for inspecting stage counts and progress counters.
    #[inline]
    pub fn step_session(&self) -> &StepSession {
        self.inner.step_session()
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
