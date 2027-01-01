//! Pull-model step execution (`begin_step` / `continue_step` / `finish_step`) backed by
//! [`StepSession::poll_batch`] with bit-exact parity to [`World3dCore::step`].
use super::*;

const STEP_PLAN: [StepStage; 4] = [
    StepStage {
        kind: TaskKind::BroadPhasePairs,
        units: 1,
    },
    StepStage {
        kind: TaskKind::NarrowPhaseCollide,
        units: 1,
    },
    StepStage {
        kind: TaskKind::SolverGang,
        units: 1,
    },
    StepStage {
        kind: TaskKind::FinalizeBodies,
        units: 1,
    },
];

/// Stage executor paired with [`StepSession`] inside [`WorldStep3d::split`].
pub struct WorldStepExecutor3d<'a, P: WorldPos3 = Vec3> {
    world: &'a mut World3dCore<P>,
    dt: f32,
    scheduler: &'a dyn TaskScheduler,
    filter: &'a dyn PureParallelContactFilter,
    hooks: Option<&'a dyn PhysicsHooks3d>,
    generation: u64,
    executed_stages: usize,
    failed: Option<PhysicsError>,
    checkpoint: Option<Box<CoreCheckpoint3d<P>>>,
    saved_epoch: u64,
    saved_kind: QueryEpoch3d,
    saved_dirty: bool,
    saved_profile: StepProfile3d,
    outer_cow: Option<CowPoolUndo>,
    committed: bool,
}

impl<P: WorldPos3> WorldStepExecutor3d<'_, P> {
    /// Executes every unit in a claimed [`StepBatch`] in ascending order.
    pub fn execute_batch(&mut self, batch: StepBatch<'_>) -> Res {
        if let Some(err) = self.failed {
            return Err(err);
        }
        if batch.generation() != self.generation {
            self.failed = Some(PhysicsError::InvalidParameter);
            return Err(PhysicsError::InvalidParameter);
        }
        let mut stage_err: Option<PhysicsError> = None;
        let mut ran_any = false;
        batch.execute(|kind, stage, index| {
            if stage_err.is_some() {
                return;
            }
            ran_any = true;
            if stage != self.executed_stages
                || stage >= STEP_PLAN.len()
                || kind != STEP_PLAN[stage].kind
                || index != 0
            {
                stage_err = Some(PhysicsError::InvalidParameter);
                return;
            }
            if let Err(e) = self.world.execute_step_stage(
                kind,
                self.dt,
                self.scheduler,
                self.filter,
                self.hooks,
            ) {
                stage_err = Some(e);
            } else {
                self.executed_stages += 1;
            }
        });
        if let Some(e) = stage_err {
            self.failed = Some(e);
            return Err(e);
        }
        if !ran_any {
            self.failed = Some(PhysicsError::InvalidParameter);
            return Err(PhysicsError::InvalidParameter);
        }
        Ok(())
    }

    /// Executes a single claimed [`StepWork`] unit.
    pub fn execute_work(&mut self, work: StepWork<'_>) -> Res {
        if let Some(err) = self.failed {
            return Err(err);
        }
        if work.generation() != self.generation {
            self.failed = Some(PhysicsError::InvalidParameter);
            return Err(PhysicsError::InvalidParameter);
        }
        let mut stage_err: Option<PhysicsError> = None;
        let mut ran = false;
        work.execute(|kind, stage, index| {
            ran = true;
            if stage != self.executed_stages
                || stage >= STEP_PLAN.len()
                || kind != STEP_PLAN[stage].kind
                || index != 0
            {
                stage_err = Some(PhysicsError::InvalidParameter);
                return;
            }
            if let Err(e) = self.world.execute_step_stage(
                kind,
                self.dt,
                self.scheduler,
                self.filter,
                self.hooks,
            ) {
                stage_err = Some(e);
            } else {
                self.executed_stages += 1;
            }
        });
        if let Some(e) = stage_err {
            self.failed = Some(e);
            return Err(e);
        }
        if !ran {
            self.failed = Some(PhysicsError::InvalidParameter);
            return Err(PhysicsError::InvalidParameter);
        }
        Ok(())
    }

    fn rollback_if_needed(&mut self) -> Res {
        if self.committed {
            return Ok(());
        }
        self.committed = true;
        let undo = self.world.pools.cow_undo.take().unwrap_or_default();
        let mut result = Ok(());
        if let Some(mut j) = self.checkpoint.take() {
            match self.world.restore_checkpoint(&mut j, undo.original) {
                Ok(()) => {
                    self.world.epoch = self.saved_epoch;
                    self.world.epoch_kind = self.saved_kind;
                    self.world.dirty = self.saved_dirty;
                    self.world.profile.clone_from(&self.saved_profile);
                }
                Err(e) => {
                    self.world.dirty = true;
                    result = Err(e);
                }
            }
            ::core::mem::swap(&mut j.events, &mut self.world.events);
            ::core::mem::swap(&mut j.log, &mut self.world.log);
            self.world.release_checkpoint(&mut j);
            self.world.journal = Some(j);
        }
        self.world.pools.cow_undo = self.outer_cow.take();
        result
    }

    fn finish_commit(&mut self) -> Res {
        if let Some(err) = self.failed {
            self.rollback_if_needed()?;
            return Err(err);
        }
        let commit_res = self.world.commit_step_stages(self.hooks);
        if let Err(err) = commit_res {
            self.failed = Some(err);
            self.rollback_if_needed()?;
            return Err(err);
        }
        self.committed = true;
        let undo = self.world.pools.cow_undo.take().unwrap_or_default();
        if let Some(parent) = &mut self.outer_cow
            && parent.original.is_none()
        {
            parent.original = undo.original;
        }
        self.world.pools.cow_undo = self.outer_cow.take();
        if let Some(mut j) = self.checkpoint.take() {
            if self.world.s.tick == j.before.step_index() {
                ::core::mem::swap(&mut j.events, &mut self.world.events);
                ::core::mem::swap(&mut j.log, &mut self.world.log);
            }
            self.world.release_checkpoint(&mut j);
            self.world.journal = Some(j);
        }
        Ok(())
    }
}

/// Active pull-model simulation tick created by [`World3dCore::begin_step`] or
/// [`World3dCore::begin_step_with_options`].
///
/// Advance with [`Self::continue_step`], [`Self::continue_step_batched`], or split out the
/// underlying [`StepSession`] via [`Self::split`] to drive [`StepSession::poll_batch`] directly,
/// then finalize with [`Self::finish_step`]. Dropping an unfinished `WorldStep3d` restores the
/// world's reusable session buffer and rolls back transactional state.
pub struct WorldStep3d<'a, P: WorldPos3 = Vec3> {
    session: Option<StepSession>,
    exec: WorldStepExecutor3d<'a, P>,
}

impl<'a, P: WorldPos3> WorldStep3d<'a, P> {
    #[inline]
    fn raw_session(&self) -> &StepSession {
        self.session.as_ref().expect("active step session")
    }

    /// Returns the currently active stage ordinal (`stage_count()` once all stages finish).
    #[inline]
    pub fn current_stage(&self) -> usize {
        self.raw_session().current_stage()
    }

    /// Returns the number of stages in this step plan.
    #[inline]
    pub fn stage_count(&self) -> usize {
        self.raw_session().stage_count()
    }

    /// Returns `true` if a claimed work unit or batch was abandoned or an executor error aborted
    /// this step.
    #[inline]
    pub fn is_aborted(&self) -> bool {
        self.raw_session().is_aborted() || self.exec.failed.is_some()
    }

    /// Returns `true` once all physical stages have been executed through the bound executor.
    #[inline]
    pub fn is_complete(&self) -> bool {
        self.raw_session().finish()
            && !self.is_aborted()
            && self.exec.executed_stages == STEP_PLAN.len()
    }

    /// Splits this pull-step into its [`StepSession`] and [`WorldStepExecutor3d`] so an external
    /// scheduler or fiber loop can call [`StepSession::poll_batch`] directly.
    ///
    /// Every claimed batch/unit must be executed through the returned [`WorldStepExecutor3d`];
    /// skipping physical execution causes [`Self::finish_step`] to reject and roll back cleanly.
    #[inline]
    pub fn split(&mut self) -> (&StepSession, &mut WorldStepExecutor3d<'a, P>) {
        (
            self.session.as_ref().expect("active step session"),
            &mut self.exec,
        )
    }

    /// Claims and executes the next single unit of work.
    ///
    /// Returns `Ok(true)` if work was executed and more stages may remain, or `Ok(false)` once
    /// all stages are complete.
    pub fn continue_step(&mut self) -> Res<bool> {
        self.continue_step_batched(1)
    }

    /// Claims and executes up to `max_units.max(1)` units from the active stage via
    /// [`StepSession::poll_batch`].
    ///
    /// Returns `Ok(true)` if a batch was executed, or `Ok(false)` once all stages are complete.
    pub fn continue_step_batched(&mut self, max_units: usize) -> Res<bool> {
        if let Some(err) = self.exec.failed {
            return Err(err);
        }
        let session = self.session.as_ref().expect("active step session");
        match session.poll_batch(max_units.max(1)) {
            StepBatchPoll::Work(batch) => {
                self.exec.execute_batch(batch)?;
                Ok(true)
            }
            StepBatchPoll::Complete => Ok(false),
            StepBatchPoll::Pending => Ok(true),
            StepBatchPoll::Aborted => {
                self.exec.failed = Some(PhysicsError::InvalidParameter);
                Err(PhysicsError::InvalidParameter)
            }
        }
    }

    /// Discard the step and report any failure to restore the checkpoint.
    /// Queries remain dirty if restoration fails.
    pub fn abort_step(mut self) -> Res {
        self.exec.rollback_if_needed()
    }

    /// Drains any remaining stages (if not already complete), verifies every physical stage
    /// actually executed through the bound executor, commits step outputs, and returns the
    /// reusable [`StepSession`] to the world.
    pub fn finish_step(mut self) -> Res {
        let drain = (|| -> Res {
            while self.continue_step()? {}
            if self.raw_session().is_aborted() || self.exec.executed_stages != STEP_PLAN.len() {
                self.exec.failed = Some(PhysicsError::InvalidParameter);
                return Err(PhysicsError::InvalidParameter);
            }
            Ok(())
        })();
        let result = match drain {
            Ok(()) => self.exec.finish_commit(),
            Err(err) => self.exec.rollback_if_needed().and(Err(err)),
        };
        if let Some(session) = self.session.take() {
            self.exec.world.session = session;
        }
        result
    }
}

impl<P: WorldPos3> Drop for WorldStep3d<'_, P> {
    fn drop(&mut self) {
        if !self.exec.committed {
            let _ = self.exec.rollback_if_needed();
        }
        if let Some(session) = self.session.take() {
            self.exec.world.session = session;
        }
    }
}

impl<P> State<P> {
    pub(super) fn next_tick(&self) -> Res<u64> {
        self.tick
            .checked_add(1)
            .ok_or(PhysicsError::InvalidParameter)
    }
}

impl<P: WorldPos3> World3dCore<P> {
    fn reserved_step_can_fail_late(&self) -> bool {
        if self.limits.is_none() {
            return false;
        }
        // Ordinary rigid pairs are capacity-checked before solving. Tree substeps,
        // sleeping migrations and sensor sweeps can exceed a reservation later.
        #[cfg(feature = "articulation")]
        if !self.s.trees.is_empty() {
            return true;
        }
        // Fixtureless custom supports can wake before pair capacity is checked,
        // and an exhausted CoW pool on shared snapshot pages can fail late if quarantine migrates.
        let non_sleeping = self.s.sets.awake_set.sims.len()
            + self.s.cold.static_set.sims.len()
            + self.s.cold.disabled_set.sims.len();
        let cow_exhausted_on_shared = (self.pools.cow.body.available_pages()
            < self.s.slots.page_count()
            && self.s.slots.has_shared_pages())
            || (self.pools.cow.shape.available_pages() < self.s.shapes.page_count()
                && self.s.shapes.has_shared_pages());
        cow_exhausted_on_shared
            || !self.s.sensors.ids.is_empty()
            || self.body_count() > non_sleeping
    }
    pub(super) fn has_due_operations(&self) -> bool {
        self.s
            .queue
            .first()
            .is_some_and(|op| op.tick() <= self.s.tick)
    }

    pub(super) fn needs_step_journal(&self, dt: f32, hooks: Option<&dyn PhysicsHooks3d>) -> bool {
        hooks.is_some()
            || self.combiners.friction.is_some()
            || self.combiners.restitution.is_some()
            || (self.s.config.enable_determinism_log && !self.s.custom.is_empty())
            || self.s.custom.requires_step_journal()
            || self.reserved_step_can_fail_late()
            || self.has_due_operations()
            // Target velocities are applied while computing motion budgets,
            // before packing can fail. A wake likewise migrates durable state.
            || self.s.continuous.iter().any(|&id| self.s.slot(id).is_ok_and(|slot|
                slot.body_type()==BodyType::Kinematic && self.s.sim(slot).target.is_some()))
            || (!self.s.sets.awake_set.sims.is_empty() && self.layers.sleeping.active_proxy(0).is_some())
            || self.kinematic_spin_may_exceed_parts(dt)
    }

    pub(super) fn prepare_step_stages(&mut self, dt: f32) -> Res {
        if self.has_due_operations() {
            self.commit_due(true)?;
        }
        self.preflight_trajectories(dt)?;
        self.preflight_sleep(dt)?;
        self.refresh_passage()?;
        self.profile.begin();
        self.events.clear_preserving_capacity();
        self.log.clear();
        Ok(())
    }

    pub(super) fn execute_step_stage(
        &mut self,
        kind: TaskKind,
        dt: f32,
        scheduler: &dyn TaskScheduler,
        filter: &dyn PureParallelContactFilter,
        hooks: Option<&dyn PhysicsHooks3d>,
    ) -> Res {
        match kind {
            TaskKind::BroadPhasePairs => self.publish_with(scheduler).map(|_| self.profile.mark(0)),
            TaskKind::NarrowPhaseCollide => self.detect(dt, scheduler, filter, hooks),
            TaskKind::SolverGang => self.solve(
                dt,
                scheduler,
                #[cfg(feature = "articulation")]
                trees::Policy {
                    filter,
                    hooks,
                    combiners: self.combiners,
                    pairs: self.limits.map_or(usize::MAX, |v| {
                        v.2.saturating_sub(self.broad.candidates.len())
                    }),
                },
            ),
            _ => {
                if hooks.is_some() {
                    self.broad.hook_cache.collect_solved(
                        &self.s.contacts,
                        &self.broad.merge_pair_offsets,
                        &self.broad.override_indices,
                        &self.broad.override_pool,
                    );
                    #[cfg(feature = "articulation")]
                    self.s.trees.collect_solved(&mut self.broad.hook_cache);
                }
                self.stage_moves();
                self.finalize(dt, filter, scheduler, hooks)?;
                // Dense solver indices are no longer in use. Retire rigid endpoints through
                // the normal disable path before publishing contacts and query proxies, pushing
                // quarantine closures directly to `self.events` so `self.s.pending` stays untouched
                // until `commit_step_stages`.
                for i in 0..self.events.quarantined.len() {
                    let id = self.events.quarantined[i].body_id;
                    if let Ok(slot) = self.s.slot(id)
                        && slot.set_index == SET_AWAKE
                    {
                        self.migrate_inner(id, slot.body_type(), false, true)?;
                        self.slot_mut(id.index)?
                            .set_flags(slot.flags() | body_flags::QUARANTINED);
                    }
                }
                // CCD can quarantine a link after the solver finished its tick.
                #[cfg(feature = "articulation")]
                self.s.custom.sync_live_articulation_supports(&self.s.trees);
                Ok(())
            }
            .and_then(|_| {
                self.profile.mark(7);
                self.publish_with_optimization(scheduler, Some(self.s.tick.wrapping_add(1)))?;
                self.profile.mark(8);
                Ok(())
            }),
        }
    }

    pub(super) fn commit_step_stages(&mut self, hooks: Option<&dyn PhysicsHooks3d>) -> Res {
        if hooks.is_some() {
            self.broad.hook_cache.commit(&mut self.s.passage);
        }
        self.refresh_passage()?;
        #[cfg(feature = "articulation")]
        if hooks.is_some() && !self.s.trees.is_empty() {
            self.s.commit_link_sensors(&mut self.events)?;
        }
        self.s.sensors.publish_passes(&mut self.events);
        self.s.pending.finish(&mut self.events);
        // Hash the prospective publication before advancing any public clocks or moves.
        let next_tick = self.s.next_tick()?;
        let final_digest = if self.s.config.enable_determinism_log {
            Some(self.final_stage_digest(next_tick)?)
        } else {
            None
        };
        let next_epoch = self.epoch.wrapping_add(1);
        // Avoid scanning large static scenery on every moving-world tick.
        // Mixed scenes can explicitly synchronize for repeated queries.
        if self.layers.awake.active_count() == 0 && self.layers.sleeping.active_count() == 0 {
            self.publish_static_query(next_epoch);
        }
        self.epoch = next_epoch;
        self.s.tick = next_tick;
        self.epoch_kind = QueryEpoch3d::Committed;
        self.finish_moves();
        if let Some(digest) = final_digest {
            self.log
                .record(next_tick, DeterminismStage::PostSleepAndEvents, digest);
        }
        if let Some(h) = hooks {
            self.broad
                .hook_cache
                .publish_solved(h, &self.events.quarantined);
        }
        debug_assert!(
            self.s
                .contacts
                .live_pairs()
                .is_sorted_by(|a, b| a.key < b.key)
        );
        debug_assert!(self.s.links.iter().is_sorted_by(|a, b| a.id < b.id));
        self.profile.mark(9);
        Ok(())
    }

    /// Starts a pull-model fixed tick (`dt` in `s`, `1e-8..=1e3`) using [`InlineScheduler`] and
    /// [`AllowAllContactFilter`].
    ///
    /// Produces a bit-identical simulation state to [`Self::step`] with zero steady-state heap
    /// allocations. Dropping the handle attempts to roll back world state.
    /// Use [WorldStep3d::abort_step] to observe any rollback error.
    ///
    /// # Errors
    /// - [`PhysicsError::NonFinite`] if `dt` is `NaN` or infinite.
    /// - [`PhysicsError::InvalidParameter`] if `dt` is outside `1e-8..=1e3` seconds.
    /// - [`PhysicsError::CapacityExceeded`] if preparing step staging exceeds reserved rollback
    ///   capacity.
    pub fn begin_step(&mut self, dt: f32) -> Res<WorldStep3d<'_, P>> {
        self.begin_step_with_options(dt, &InlineScheduler, &AllowAllContactFilter, None)
    }

    /// Starts a pull-model fixed tick (`dt` in `s`, `1e-8..=1e3`) with an explicit host scheduler
    /// and ordered per-manifold physics hooks.
    pub fn begin_step_with_hooks<'a>(
        &'a mut self,
        dt: f32,
        scheduler: &'a dyn TaskScheduler,
        hooks: &'a dyn PhysicsHooks3d,
    ) -> Res<WorldStep3d<'a, P>> {
        self.begin_step_with_options(dt, scheduler, hooks.pair_filter(), Some(hooks))
    }

    /// Starts a pull-model fixed tick (`dt` in `s`, `1e-8..=1e3`) with an explicit host scheduler,
    /// parallel pair filter, and optional ordered physics hooks.
    ///
    /// # Errors
    /// - [`PhysicsError::NonFinite`] if `dt` is `NaN` or infinite.
    /// - [`PhysicsError::InvalidParameter`] if `dt` is outside `1e-8..=1e3` seconds.
    /// - [`PhysicsError::CapacityExceeded`] if preparing step staging exceeds reserved rollback
    ///   capacity.
    pub fn begin_step_with_options<'a>(
        &'a mut self,
        dt: f32,
        scheduler: &'a dyn TaskScheduler,
        filter: &'a dyn PureParallelContactFilter,
        hooks: Option<&'a dyn PhysicsHooks3d>,
    ) -> Res<WorldStep3d<'a, P>> {
        finite(dt.is_finite())?;
        check((1e-8..=1e3).contains(&dt))?;
        self.s.next_tick()?;
        // Always capture the reusable CoW checkpoint so dropping, aborting, or erroring a
        // `WorldStep3d` on any world rolls back cleanly with zero steady-state heap allocations.
        let (saved_epoch, saved_kind, saved_dirty) = (self.epoch, self.epoch_kind, self.dirty);
        let mut j = self.journal.take().unwrap_or_default();
        self.capture_step_checkpoint(&mut j);
        let outer_cow = self.pools.cow_undo.replace(CowPoolUndo::default());
        let checkpoint = Some(j);
        let generation = self.s.tick;
        let mut session = ::core::mem::take(&mut self.session);
        session.begin_step(generation, &STEP_PLAN);
        let saved_profile = self.profile.clone();
        let mut step = WorldStep3d {
            session: Some(session),
            exec: WorldStepExecutor3d {
                world: self,
                dt,
                scheduler,
                filter,
                hooks,
                generation,
                executed_stages: 0,
                failed: None,
                checkpoint,
                saved_epoch,
                saved_kind,
                saved_dirty,
                saved_profile,
                outer_cow,
                committed: false,
            },
        };
        if let Err(err) = step.exec.world.prepare_step_stages(dt) {
            step.exec.failed = Some(err);
            step.exec.rollback_if_needed()?;
            return Err(err);
        }
        step.exec.hooks = step.exec.world.s.effective_hooks(hooks);
        Ok(step)
    }
}

#[test]
fn reserved_free_flight_skips_journal_and_replays() {
    let mut w = World3d::new();
    w.reserve_rollback_capacity(16, 16, 128, 16).unwrap();
    w.create_body(BodyDesc3d::dynamic_at(Vec3::Y)).unwrap();
    let dt = 1. / 60.;
    assert!(!w.needs_step_journal(dt, None));
    let mut snap = World3dSnapshot::default();
    w.capture_snapshot(&mut snap);
    w.step(dt).unwrap();
    let expected = w.state_digest(DigestMode::ExactInternal).unwrap();
    w.restore_snapshot(&snap).unwrap();
    w.step(dt).unwrap();
    assert_eq!(expected, w.state_digest(DigestMode::ExactInternal).unwrap());
}

#[test]
fn late_custom_digest_failure_restores_publication_and_motion() {
    let mut w = World3d::try_with_config(
        Vec3::Y,
        SolverConfig {
            enable_determinism_log: true,
            ..Default::default()
        },
    )
    .unwrap();
    let body = w.create_body(BodyDesc3d::dynamic_at(Vec3::ZERO)).unwrap();
    let sensor = w.create_body(BodyDesc3d::static_at(Vec3::ZERO)).unwrap();
    for id in [body, sensor] {
        let mut shape = ShapeDesc3d::new(Shape3d::Sphere(Sphere3d::try_new(1.).unwrap()));
        shape.is_sensor = id == sensor;
        w.attach_shape(id, shape).unwrap();
    }
    let dt = 1. / 60.;
    w.step(dt).unwrap();
    let mut clean = World3d::new();
    let mut snap = World3dSnapshot::default();
    w.capture_snapshot(&mut snap);
    clean.restore_snapshot(&snap).unwrap();
    w.register_user_constraint(RejectDigest([body])).unwrap();
    assert!(matches!(
        diff_world_state_3d(&clean, &w),
        Some(WorldStateDiff3d::GlobalField {
            field: "ExactInternal",
            ..
        })
    ));
    let clocks = (w.s.tick, w.epoch, w.epoch_kind);
    let pose = w.body_transform(body);
    let velocity = w.body_velocity(body);
    let moves = w.moves.clone();
    let events = w.events.clone();
    let log = w.log.clone();
    assert!(!events.sensors.is_empty() && !log.entries().is_empty());
    for pull in [false, true] {
        let result = if pull {
            w.begin_step(dt).unwrap().finish_step()
        } else {
            w.step(dt)
        };
        assert_eq!(result, Err(BAD));
        assert_eq!((w.s.tick, w.epoch, w.epoch_kind), clocks);
        assert_eq!(w.body_transform(body), pose);
        assert_eq!(w.body_velocity(body), velocity);
        assert_eq!(w.moves, moves);
        assert_eq!(w.events.contacts, events.contacts);
        assert_eq!(w.events.sensors, events.sensors);
        assert_eq!(w.events.quarantined, events.quarantined);
        assert_eq!(w.events.broken_joints, events.broken_joints);
        assert_eq!(w.log.entries(), log.entries());
    }
}

#[test]
fn pair_overflow_and_cancel_preserve_one_way_requests_and_publication() {
    let mut w = World3d::new();
    w.reserve_rollback_capacity(8, 8, 1, 8).unwrap();
    let floor = w.create_body(BodyDesc3d::static_at(Vec3::ZERO)).unwrap();
    let ball = || ShapeDesc3d::new(Shape3d::Sphere(Sphere3d::try_new(1.).unwrap()));
    let platform = w.attach_shape(floor, ball()).unwrap();
    w.set_one_way_surface(platform, Some(OneWaySurface3d { normal: Vec3::Y }))
        .unwrap();
    for _ in 0..3 {
        let id = w.create_body(BodyDesc3d::dynamic_at(Vec3::Y)).unwrap();
        w.attach_shape(id, ball()).unwrap();
        w.request_drop_through(id, platform).unwrap();
    }
    w.profile.active = 17;
    let observe = |w: &World3d| {
        (
            w.state_digest(DigestMode::ExactInternal).unwrap(),
            w.s.passage.requests.clone(),
            w.s.passage.active.clone(),
            w.epoch,
            w.epoch_kind,
            w.dirty,
            alloc::format!("{:?}", w.profile),
        )
    };
    let before = observe(&w);
    let dt = 1. / 64.;
    assert!(!w.needs_step_journal(dt, None));
    assert_eq!(w.step(dt), Err(PhysicsError::CapacityExceeded));
    assert!(w.broad.candidates.is_empty());
    assert!(w.broad.moved.is_empty() && w.broad.found.is_empty());
    assert_eq!(observe(&w), before);
    {
        let mut step = w.begin_step(dt).unwrap();
        assert!(step.continue_step().unwrap());
    }
    assert_eq!(observe(&w), before);
    w.reserve_rollback_capacity(8, 8, 8, 8).unwrap();
    w.step(dt).unwrap();
    assert_eq!(w.broad.candidates.len(), 6);
    assert!(w.s.passage.requests.is_empty());
}

#[cfg(test)]
#[derive(Clone)]
struct RejectDigest([BodyId; 1]);
#[cfg(test)]
impl UserConstraint for RejectDigest {
    fn bodies(&self) -> &[BodyId] {
        &self.0
    }
}
#[cfg(test)]
impl UserConstraint3d for RejectDigest {
    fn quarantine_on_solver_error(&self) -> bool {
        true
    }
    fn jacobian(&self, _: usize, _: BodyId) -> (Vec3, Vec3) {
        (Vec3::ZERO, Vec3::ZERO)
    }
    fn encode_deterministic(&self, _: &mut CanonicalHasher) -> Res {
        Err(BAD)
    }
}

#[test]
fn passage_requests_remain_visible_when_both_digests_fail() {
    let scene = || {
        let mut w = World3d::new();
        let body = w.create_body(BodyDesc3d::dynamic_at(Vec3::Y)).unwrap();
        let floor = w.create_body(BodyDesc3d::static_at(Vec3::ZERO)).unwrap();
        let shape = ShapeDesc3d::new(Shape3d::Sphere(Sphere3d::try_new(1.).unwrap()));
        w.attach_shape(body, shape.clone()).unwrap();
        let platform = w.attach_shape(floor, shape).unwrap();
        w.set_one_way_surface(platform, Some(OneWaySurface3d { normal: Vec3::Y }))
            .unwrap();
        w.register_user_constraint(RejectDigest([body])).unwrap();
        (w, body, platform)
    };
    let (a, _, _) = scene();
    let (mut b, body, platform) = scene();
    assert!(matches!(
        diff_world_state_3d(&a, &b),
        Some(WorldStateDiff3d::DigestUnavailable)
    ));
    b.request_drop_through(body, platform).unwrap();
    assert!(matches!(
        diff_world_state_3d(&a, &b),
        Some(WorldStateDiff3d::Passage)
    ));
}

#[test]
fn failed_pair_reservation_restores_fixtureless_custom_support() {
    #[derive(Clone)]
    struct Support([BodyId; 1], BodyId);
    impl UserConstraint for Support {
        fn bodies(&self) -> &[BodyId] {
            &self.0
        }
    }
    impl UserConstraint3d for Support {
        fn quarantine_on_solver_error(&self) -> bool {
            true
        }
        fn dynamic_support_bodies(&self, out: &mut Vec<BodyId>) {
            out.push(self.1);
        }
        fn jacobian(&self, _: usize, _: BodyId) -> (Vec3, Vec3) {
            (Vec3::ZERO, Vec3::ZERO)
        }
        fn encode_deterministic(&self, h: &mut CanonicalHasher) -> Res {
            h.push_u64(self.1.raw());
            Ok(())
        }
    }
    let mut w = World3d::new();
    w.reserve_rollback_capacity(8, 8, 1, 8).unwrap();
    let ids = [(); 3].map(|_| {
        let id = w.create_body(BodyDesc3d::dynamic_at(Vec3::ZERO)).unwrap();
        w.attach_shape(
            id,
            ShapeDesc3d::new(Shape3d::Sphere(Sphere3d::try_new(1.).unwrap())),
        )
        .unwrap();
        id
    });
    let mut d = BodyDesc3d::dynamic_at(Vec3::Y * 4.);
    d.start_asleep = true;
    let support = w.create_body(d).unwrap();
    w.register_user_constraint(Support([ids[0]], support))
        .unwrap();
    assert_eq!(w.is_body_awake(support), Some(false));
    let before = w.state_digest(DigestMode::ExactInternal).unwrap();
    assert_eq!(w.step(1. / 64.), Err(PhysicsError::CapacityExceeded));
    assert_eq!(w.is_body_awake(support), Some(false));
    assert_eq!(w.state_digest(DigestMode::ExactInternal).unwrap(), before);
}

#[test]
fn terminal_snapshot_tick_rejects_push_and_pull_before_mutation() {
    let mut w = World3d::new();
    w.create_body(BodyDesc3d::dynamic_at(Vec3::Y)).unwrap();
    w.s.tick = u64::MAX;
    let mut bytes = Vec::new();
    w.encode_binary_state(&mut bytes).unwrap();
    let mut copy = World3d::new();
    copy.decode_binary_state(&bytes).unwrap();
    let before = copy.state_digest(DigestMode::ExactInternal).unwrap();
    assert_eq!(copy.step(1. / 64.), Err(PhysicsError::InvalidParameter));
    assert!(matches!(
        copy.begin_step(1. / 64.),
        Err(PhysicsError::InvalidParameter)
    ));
    assert_eq!(
        copy.state_digest(DigestMode::ExactInternal).unwrap(),
        before
    );
}

#[test]
fn custom_origin_shift_is_atomic() {
    #[derive(Clone)]
    struct Anchor([BodyId; 1], DVec3, bool);
    impl UserConstraint for Anchor {
        fn bodies(&self) -> &[BodyId] {
            &self.0
        }
    }
    impl UserConstraint3d for Anchor {
        fn shift_origin(&mut self, d: DVec3) -> Res {
            self.1 -= d;
            check(!self.2)
        }
        fn jacobian(&self, _: usize, _: BodyId) -> (Vec3, Vec3) {
            (Vec3::X, Vec3::ZERO)
        }
        fn encode_deterministic(&self, h: &mut CanonicalHasher) -> Res {
            h.push_dvec3(self.1)
        }
    }
    let mut w = World3d::new();
    let id = w.create_body(BodyDesc3d::dynamic_at(Vec3::Y)).unwrap();
    let a = w
        .register_user_constraint(Anchor([id], DVec3::X, false))
        .unwrap();
    let b = w
        .register_user_constraint(Anchor([id], DVec3::Y, true))
        .unwrap();
    assert_eq!(w.shift_origin(Vec3::X), Err(PhysicsError::InvalidParameter));
    assert_eq!(w.body_transform(id).unwrap().p, Vec3::Y);
    assert_eq!(w.user_constraint::<Anchor>(a).unwrap().1, DVec3::X);
    assert_eq!(w.user_constraint::<Anchor>(b).unwrap().1, DVec3::Y);
    w.user_constraint_mut::<Anchor>(b).unwrap().2 = false;
    w.shift_origin(Vec3::X).unwrap();
    assert_eq!(w.user_constraint::<Anchor>(a).unwrap().1, DVec3::ZERO);
}

#[test]
fn semantic_motion_material_and_disabled_mobility() {
    let mut w = World3d::new();
    let id = w.create_body(BodyDesc3d::dynamic_at(Vec3::ZERO)).unwrap();
    let sid = w
        .attach_shape(
            id,
            ShapeDesc3d::new(Shape3d::Sphere(Sphere3d::try_new(1.).unwrap())),
        )
        .unwrap();
    w.set_shape_twist_resistance(sid, 0.3).unwrap();
    w.set_shape_tangent_speed(sid, 1.).unwrap();
    w.set_shape_material(sid, 0.1, 0.2, 0.4).unwrap();
    let d = w.shape(sid).unwrap();
    assert_eq!(
        (d.twist_resistance, d.rolling_resistance, d.tangent_speed),
        (0.3, 0.4, 1.)
    );
    let hash = |w: &World3d| w.state_digest(DigestMode::Semantic).unwrap();
    let before = hash(&w);
    w.set_gravity(Vec3::X).unwrap();
    assert_ne!(before, hash(&w));
    w.set_body_enabled(id, false).unwrap();
    assert_eq!(
        w.body_mobility_world(id),
        Some((Vec3::ZERO, Vec3::ZERO, SymMat3::ZERO))
    );
    assert_eq!(w.try_inverse_mass_at_point(id, Vec3::X, Vec3::Y), Ok(0.));
    assert_eq!(w.velocity_at_point(id, Vec3::ZERO), None);
    w.set_body_enabled(id, true).unwrap();
    let before = hash(&w);
    w.set_body_type(id, BodyType::Kinematic).unwrap();
    assert_ne!(before, hash(&w));
    w.set_body_target_transform(id, BodyPose3d::new(Vec3::Y, Quat::IDENTITY), 0.5)
        .unwrap();
    assert_eq!(w.body_velocity(id).unwrap().0, Vec3::Y * 2.);
    assert!(w.pending_kinematic_target(id).is_none());
}
