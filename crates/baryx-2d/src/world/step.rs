//! 2D fixed-tick stepping pipeline, constraint-graph construction, and substep dispatch.

use super::*;

impl<Pos: WorldPos2> storage::World2d<Pos> {
    fn propagate_joint_wakes(&mut self) {
        if self.bodies.sleeping_count() == 0
            && self.custom.is_empty()
            && self.unstepped_start_asleep.is_empty()
        {
            return;
        }
        loop {
            let before = self.active.len();
            for &ji in &self.active_joints {
                let j = &self.joints[ji].desc;
                for (a, b) in [(j.body_a, j.body_b), (j.body_b, j.body_a)] {
                    let ia = a.index as usize;
                    let ib = b.index as usize;
                    let source = &self.bodies[ia];
                    if !source.awake || self.bodies[ib].awake {
                        continue;
                    }
                    let wake_partner = match self.body_slots.get(ia).map(|s| s.body_type()) {
                        Some(BodyType::Dynamic) => true,
                        Some(BodyType::Kinematic) => {
                            source.teleported
                                || source.lin_vel != Vec2::ZERO
                                || source.ang_vel != 0.
                        }
                        _ => false,
                    };
                    if wake_partner {
                        self.wake_queue.push(ib);
                    }
                }
            }
            self.custom.collect_wakes(
                &self.body_ids,
                &self.body_slots,
                &self.bodies,
                &mut self.wake_queue,
            );
            self.flush_wakes();
            if self.custom.is_empty() || self.active.len() == before {
                break;
            }
            self.refresh_joints();
        }
    }

    pub(super) fn validate_step(&self, dt: f32) -> Result<u64, PhysicsError> {
        if !dt.is_finite() || !self.gravity.is_finite() {
            return Err(PhysicsError::NonFinite);
        }
        if !(1.0e-8..=1.0e3).contains(&dt) {
            return Err(PhysicsError::InvalidParameter);
        }
        self.config.validate()?;
        self.step_index
            .checked_add(1)
            .ok_or(PhysicsError::InvalidParameter)
    }

    pub(super) fn step_internal(
        &mut self,
        dt: f32,
        scheduler: &dyn TaskScheduler,
        filter: Option<&dyn PureParallelContactFilter>,
        hooks: Option<&dyn PhysicsHooks2d>,
    ) -> Result<(), PhysicsError> {
        let tick = self.validate_step(dt)?;
        let hooks = self.effective_hooks(hooks);
        let _fp_guard = DeterministicFpGuard::enter();

        self.compact_contacts();
        if hooks.is_some()
            || self.friction_combiner.is_some()
            || self.restitution_combiner.is_some()
            || !self.custom.is_empty()
            || self.limits.is_some()
        {
            self.step_trial(tick, dt, scheduler, filter, hooks)?;
        } else {
            self.advance(tick, dt, scheduler, filter, hooks, &[])?;
        }
        self.commit_breakage()?;
        self.targets.clear();
        self.record_stage_digest(self.step_index, DeterminismStage::PostSleepAndEvents);
        Pos::publish(self);
        self.publish_solved(hooks);
        Ok(())
    }

    pub(super) fn step_stage_broadphase(
        &mut self,
        tick: u64,
        dt: f32,
        filter: &dyn PureParallelContactFilter,
        hooks: Option<&dyn PhysicsHooks2d>,
        isolated: &[BodyId],
        scheduler: &dyn TaskScheduler,
    ) -> Result<(), PhysicsError> {
        self.disabled_pairs.clear();

        self.profile.begin();
        if !self.targets.is_empty() {
            self.drive_targets(dt)?;
        }
        self.events.clear_preserving_capacity();

        self.last_log.clear();

        // Only parked dynamics can join later. Commit exceptional rows in slot order.
        use core::sync::atomic::{AtomicBool, Ordering};
        let invalid = AtomicBool::new(false);
        let kinematics = AtomicBool::new(false);
        let sleep_candidates = AtomicBool::new(false);
        let bad = |idx: usize, b: &BodyData2d| {
            isolated.iter().any(|id| id.index as usize == idx)
                || !b.transform.p.is_finite()
                || !b.transform.q.is_finite()
                || !b.lin_vel.is_finite()
                || !b.ang_vel.is_finite()
                || !b.world_center.is_finite()
                || !b.force.is_finite()
                || !b.torque.is_finite()
        };
        let (ids, rows) = self.bodies.awake_rows_mut();
        baryx_core::disjoint::for_each_dense_chunk(
            rows,
            self.config.min_parallel_color_constraints.max(768),
            baryx_core::scheduler::TaskKind::BroadPhasePairs,
            scheduler,
            |base, rows| {
                let mut kin = false;
                let mut sleep = false;
                let mut failed = false;
                for (&id, (b, _)) in ids[base..].iter().zip(rows) {
                    let i = id as usize;
                    failed |= !b.quarantined && bad(i, b);
                    if let Some(slot) = self.body_slots.get(i) {
                        kin |= slot.body_type() == BodyType::Kinematic;
                        sleep |= slot.body_type() == BodyType::Dynamic
                            && slot.flags() & body_flags::ENABLE_SLEEP != 0;
                    }
                }
                if sleep {
                    sleep_candidates.store(true, Ordering::Relaxed);
                }
                if failed {
                    invalid.store(true, Ordering::Relaxed);
                }
                if kin {
                    kinematics.store(true, Ordering::Relaxed);
                }
            },
        )?;
        self.islands.sleep_candidates = sleep_candidates.into_inner();
        if invalid.into_inner() {
            self.active.sort_unstable();
            for &idx in &self.active {
                let b = &mut self.bodies[idx];
                if b.quarantined || !bad(idx, b) {
                    continue;
                }
                if !b.transform.p.is_finite()
                    || !b.transform.q.is_finite()
                    || !b.world_center.is_finite()
                {
                    b.transform = Transform2::default();
                    b.prev_transform = Transform2::default();
                    b.world_center = Vec2::ZERO;
                }
                b.lin_vel = Vec2::ZERO;
                b.ang_vel = 0.0;
                b.force = Vec2::ZERO;
                b.torque = 0.0;
                b.awake = false;
                b.quarantined = true;
                b.reset_sleep();
                self.awake_bvh_dirty = true;
                if let Some(gen_val) = self.body_ids.generation_of(idx as u32) {
                    self.events.quarantined.push(QuarantineEvent {
                        body_id: BodyId::from_raw(idx as u32, gen_val),
                        reason: PhysicsError::NonFinite,
                    });
                }
            }
        }
        // Stage 1: publish edits and sweep kinematics before collecting awake pairs.
        if !self.events.quarantined.is_empty() {
            self.active.retain(|&i| self.bodies[i].awake);
            self.publish_quarantined();
        }
        self.custom
            .refresh_supports(&self.body_ids, &self.body_slots, &self.bodies)?;
        self.flush_wakes();
        if self.joints_dirty {
            self.resume_contacts();
        }
        self.commit_query_epoch();
        self.refresh_joints();
        self.check_static_edits(filter);
        self.prune_latches();
        self.hook_cache.clear();
        self.sweep_sensor_hits.clear();
        if kinematics.into_inner() {
            self.wake_swept_sleepers(dt, filter, hooks)?;
        }
        self.propagate_joint_wakes();
        if self.awake_bvh_dirty {
            self.resume_contacts();
            self.commit_query_epoch();
        }
        self.gather_pairs()?;
        self.profile.broadphase_pairs = self.candidate_pairs.len();
        self.profile.mark(0);
        self.record_stage_digest(tick, DeterminismStage::BroadPhasePairs);
        Ok(())
    }

    pub(super) fn step_stage_narrowphase(
        &mut self,
        tick: u64,
        filter: &dyn PureParallelContactFilter,
        hooks: Option<&dyn PhysicsHooks2d>,
        scheduler: &dyn TaskScheduler,
    ) -> Result<(), PhysicsError> {
        // Stage 2: Sorted narrowphase merge with warm-start matching.
        self.prune_passages(true);
        self.update_contacts_narrowphase(filter, scheduler)?;
        // A new impact or withdrawn support can wake a whole component. Rejoin the previous
        // sorted table before rebuilding manifolds so warm starts, hooks (cached per pair),
        // and BVH coherence survive across wake retries.
        loop {
            if let Some(hooks) = hooks {
                self.modify_contacts(hooks)?;
                self.islands.all_matched &= self.hook_cache.is_empty();
            }
            self.weld_contacts();
            // A one-to-one merge already proves no support vanished before hooks.
            if !self.islands.all_matched {
                self.wake_dropped_supports();
            }
            self.wake_from_contacts();
            if !self.custom.is_empty() {
                self.refresh_joints();
                self.propagate_joint_wakes();
            }
            if !self.awake_bvh_dirty {
                break;
            }
            self.joint_topology_len = None;
            core::mem::swap(&mut self.contacts, &mut self.next_contacts);
            self.resume_contacts();
            self.commit_query_epoch();
            self.gather_pairs()?;
            self.update_contacts_narrowphase(filter, scheduler)?;
        }
        self.profile.broadphase_pairs = self.candidate_pairs.len();
        self.profile.mark(1);
        self.record_stage_digest(tick, DeterminismStage::NarrowPhaseManifolds);
        Ok(())
    }

    pub(super) fn step_stage_islands_and_prepare(
        &mut self,
        tick: u64,
        dt: f32,
        scheduler: &dyn TaskScheduler,
    ) -> Result<(bool, crate::solver::PreparedStep2d), PhysicsError> {
        let cacheable = self.stage_islands(tick, dt, scheduler)?;
        let prep = self.prepare_solver(tick, dt, self.config, scheduler, None)?;
        Ok((cacheable, prep))
    }
    fn stage_islands(
        &mut self,
        tick: u64,
        dt: f32,
        scheduler: &dyn TaskScheduler,
    ) -> Result<bool, PhysicsError> {
        // Stage 3: Persistent island connectivity & wake propagation across touching contacts/joints.
        self.refresh_joints();
        if self.awake_bvh_dirty {
            self.active.sort_unstable();
        }
        // Joint edits and body-type transitions invalidate the joint revision
        // in refresh_joints. Compare active slots and every contact ordinal too.
        let cacheable = self.custom.is_empty()
            && self.events.quarantined.is_empty()
            && (!self.contacts.is_empty() || !self.active_joints.is_empty());
        let reuse = self.solver_scratch.plan_ready
            && cacheable
            && self.joint_topology_len == Some(self.active.len())
            && self.islands.same_edges
            && self.active == self.islands.active_slots;
        self.dense.resize(self.bodies.len(), u32::MAX);
        let scratch = &mut self.solver_scratch;
        let reuse_dense = reuse
            && scratch.readonly_states.len() == 1
            && scratch.dynamic_awake_bodies.len() == self.active.len();
        if reuse_dense {
            scratch
                .body_to_encoded
                .resize(self.bodies.len(), STATIC_DUMMY_ENCODED);
        }
        for (d, &i) in self.active.iter().enumerate() {
            self.dense[i] = d as u32;
            if reuse_dense {
                scratch.body_to_encoded[i] = encode_dynamic_state(d as u32);
            }
        }
        if cacheable && !reuse {
            self.islands.active_slots.clone_from(&self.active);
        }
        self.joint_topology_len = None;
        if !reuse {
            self.connect_active(false)?;
        }
        self.profile.islands = self.islands.islands().len();
        self.profile.mark(2);

        // Capture before any group writes joint impulses, including on trial retries.
        if self.undo.recording {
            for &ji in &self.active_joints {
                self.undo.joints.push((ji, self.joints[ji]));
            }
        }

        self.plan_solve_groups();
        let grouped = !self.solver_scratch.groups.budgets.is_empty();
        let base = (
            self.config.extra_substeps,
            self.config.extra_solver_iterations,
        );
        for i in 0..self.solver_scratch.groups.budgets.len() {
            let budget = self.solver_scratch.groups.budgets[i];
            let cfg = SolverConfig {
                extra_substeps: budget.0,
                extra_solver_iterations: budget.1,
                ..self.config
            };
            self.build_constraint_graph_and_states(false, scheduler, Some(budget))?;
            self.prepare_custom(tick, dt, &cfg)?;
            let digest = self.solve_group(tick, dt, &cfg, scheduler, None)?;
            self.collect_breakage();
            self.save_group(digest);
        }
        self.build_constraint_graph_and_states(
            reuse && !grouped,
            scheduler,
            grouped.then_some(base),
        )?;
        let config = self.config;
        self.prepare_custom(tick, dt, &config)?;
        self.profile.awake_bodies = self.solver_scratch.dynamic_awake_bodies.len();
        self.profile.active_joints = self.active_joints.len();
        self.profile.mark(3);
        self.record_stage_digest(tick, DeterminismStage::IslandsAndColoring);

        Ok(cacheable && !grouped)
    }
    fn prepare_custom(
        &mut self,
        tick: u64,
        dt: f32,
        config: &SolverConfig,
    ) -> Result<(), PhysicsError> {
        let total_substeps = config.substeps + config.extra_substeps;
        let substep_h = dt / (total_substeps as f32);
        self.custom.prepare(
            &self.body_ids,
            &self.body_slots,
            &self.bodies,
            &self.dense,
            &self.solver_scratch,
            &mut self.graph,
            tick,
            substep_h,
            total_substeps,
            config.enable_warm_starting,
        )
    }
    fn prepare_solver(
        &mut self,
        tick: u64,
        dt: f32,
        config: SolverConfig,
        scheduler: &dyn TaskScheduler,
        session: Option<&mut baryx_core::disjoint::SolverGang<'_>>,
    ) -> Result<crate::solver::PreparedStep2d, PhysicsError> {
        crate::solver::prepare_2d_step(
            tick,
            dt,
            self.prev_substep_h,
            self.gravity,
            &config,
            &mut self.bodies,
            &self.shapes,
            &self.contacts,
            &self.joints,
            &self.graph,
            !self.custom.is_empty(),
            &mut self.solver_scratch,
            &mut self.pairs_by_color,
            scheduler,
            session,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn step_stage_finalize_and_republish(
        &mut self,
        tick: u64,
        dt: f32,
        scheduler: &dyn TaskScheduler,
        cacheable: bool,
        post_warm_digest: [u8; 32],
        filter: &dyn PureParallelContactFilter,
        hooks: Option<&dyn PhysicsHooks2d>,
    ) -> Result<(), PhysicsError> {
        self.collect_breakage();
        self.joint_topology_len = cacheable.then_some(self.active.len());
        let total_substeps = self
            .config
            .substeps
            .saturating_add(self.config.extra_substeps)
            .max(1);
        self.profile.substeps = total_substeps;
        let post_warm_digest = self.merge_solve_groups(post_warm_digest, scheduler)?;
        self.profile.mark(4);
        if self.config.enable_determinism_log {
            self.last_log
                .record(tick, DeterminismStage::PostWarmStart, post_warm_digest);
        }

        // Stage 6: Finalize transforms, CCD, output quarantine, sleep timers, events, MovedBodies.
        self.finalize_step(tick, scheduler, dt, filter, hooks)?;
        self.prune_passages(false);
        self.prune_latches();
        self.pending_lifecycle_events.clear_preserving_capacity();
        self.profile.islands = self.islands.islands().len();
        self.profile.sleeping_bodies = self.bodies.sleeping_count();
        self.profile.mark(5);
        // Keep exact fixture bounds current. Reuse the tree while every padded
        // bound still fits the proxy used for its last build.
        if self.sleeping_bvh_dirty || !self.events.quarantined.is_empty() {
            self.awake_bvh_dirty = true;
        }
        self.update_awake_bounds(tick);
        self.commit_query_epoch();
        self.prev_substep_h = dt / (total_substeps as f32);
        self.unstepped_start_asleep.clear();
        self.step_index = tick;
        self.profile.mark(6);
        Ok(())
    }

    pub(super) fn advance(
        &mut self,
        tick: u64,
        dt: f32,
        scheduler: &dyn TaskScheduler,
        filter: Option<&dyn PureParallelContactFilter>,
        hooks: Option<&dyn PhysicsHooks2d>,
        isolated: &[BodyId],
    ) -> Result<(), PhysicsError> {
        let filter = filter.unwrap_or(&AllowAllContactFilter);
        self.step_stage_broadphase(tick, dt, filter, hooks, isolated, scheduler)?;
        self.step_stage_narrowphase(tick, filter, hooks, scheduler)?;
        let cacheable = self.stage_islands(tick, dt, scheduler)?;
        // Pull steps retain their independent scopes. Keep joint-specific
        // scheduling outside an exclusive resident session.
        let shared = self.active_joints.is_empty()
            && self.contacts.len() >= self.config.min_parallel_color_constraints.max(256)
            && scheduler.worker_count() > 1;
        let config = self.config;
        let mut digest = None;
        let mut solve = |session: Option<&mut baryx_core::disjoint::SolverGang<'_>>| {
            digest = Some(self.solve_group(tick, dt, &config, scheduler, session)?);
            Ok(())
        };
        if shared {
            baryx_core::disjoint::run_solver_gang(scheduler, |gang| {
                gang.use_contiguous_ranges();
                solve(Some(gang))
            })?;
        } else {
            solve(None)?;
        }
        let post_warm_digest = digest.ok_or(PhysicsError::InvalidHandle)?;
        self.step_stage_finalize_and_republish(
            tick,
            dt,
            scheduler,
            cacheable,
            post_warm_digest,
            filter,
            hooks,
        )
    }

    fn solve_group(
        &mut self,
        tick: u64,
        dt: f32,
        config: &SolverConfig,
        scheduler: &dyn TaskScheduler,
        mut session: Option<&mut baryx_core::disjoint::SolverGang<'_>>,
    ) -> Result<[u8; 32], PhysicsError> {
        let mut prep = self.prepare_solver(tick, dt, *config, scheduler, session.as_deref_mut())?;
        // Stage 5: TGS Soft wide-SIMD substep solver.
        let substeps = prep.substeps;
        crate::solver::solve_2d_substep_range_in(
            &mut prep,
            0..substeps,
            config,
            &mut self.solver_scratch,
            &self.pairs_by_color,
            &mut self.custom,
            scheduler,
            session.as_deref_mut(),
        )?;
        crate::solver::finish_2d_step_in(
            &prep,
            config,
            &mut self.bodies,
            &mut self.contacts,
            if self.active_joints.is_empty() {
                &mut []
            } else {
                &mut self.joints
            },
            &mut self.solver_scratch,
            &self.pairs_by_color,
            &mut self.custom,
            scheduler,
            session,
        )
    }
    pub(super) fn build_constraint_graph_and_states(
        &mut self,
        reuse: bool,
        scheduler: &dyn TaskScheduler,
        budget: Option<(u32, u32)>,
    ) -> Result<(), PhysicsError> {
        let scratch = &mut self.solver_scratch;
        scratch.reset_reaction_iterations(
            budget.map_or(self.config.extra_solver_iterations, |b| b.1) as usize,
        );
        scratch.reuse_joint_graph = reuse;
        scratch.need_sweep = self.one_way_count != 0;
        scratch.fast_static = None;
        scratch.single_fixture_sources = false;
        scratch
            .body_to_encoded
            .resize(self.bodies.len(), STATIC_DUMMY_ENCODED);
        scratch.plan_ready = false;
        // A reused all-dynamic layout has a stable ordinal for every row.
        // Refresh velocities and mutable bullet flags without repacking IDs.
        if reuse
            && scratch.readonly_states.len() == 1
            && scratch.dynamic_awake_bodies.len() == self.active.len()
        {
            // The dense indexing pass already populated body_to_encoded.
            let grain = if self.active.len() < self.config.min_parallel_color_constraints.max(1024)
            {
                self.active.len().max(1)
            } else {
                256
            };
            baryx_core::disjoint::for_each_dense_pair(
                &mut scratch.awake_states,
                &mut scratch.awake_allow_fast_rot,
                grain,
                baryx_core::scheduler::TaskKind::SolverGang,
                scheduler,
                |base, states, flags| {
                    for ((st, flag), &idx) in states.iter_mut().zip(flags).zip(&self.active[base..])
                    {
                        let b = &self.bodies[idx];
                        *st = BodyState2d {
                            lin_vel: b.lin_vel,
                            ang_vel: b.ang_vel,
                            delta_rot: Rot2::IDENTITY,
                            ..BodyState2d::default()
                        };
                        *flag = self
                            .body_slots
                            .get(idx)
                            .is_some_and(|s| s.flags() & body_flags::IS_BULLET != 0);
                    }
                },
            )?;
            scratch.need_sweep |= scratch.awake_allow_fast_rot.contains(&true);
            return Ok(());
        }
        scratch.dynamic_awake_bodies.clear();
        scratch.awake_allow_fast_rot.clear();
        scratch.awake_states.clear();
        scratch.readonly_states.clear();
        scratch.readonly_states.push(BodyState2d::default()); // Index 0 = static dummy.
        scratch.target_angles.clear();

        for &idx in &self.active {
            if let Some(key) = budget
                && scratch.groups.by_dense[self.dense[idx] as usize] != key
            {
                scratch.body_to_encoded[idx] = STATIC_DUMMY_ENCODED;
                continue;
            }
            let Some(slot) = self.body_slots.get(idx).copied() else {
                continue;
            };
            if !slot.is_alive() || self.bodies[idx].quarantined {
                continue;
            }
            let b = &self.bodies[idx];
            match slot.body_type() {
                BodyType::Static => {
                    scratch.body_to_encoded[idx] = STATIC_DUMMY_ENCODED;
                }
                BodyType::Kinematic => {
                    let ro_idx = scratch.readonly_states.len() as u32;
                    scratch.readonly_states.push(BodyState2d {
                        lin_vel: b.lin_vel,
                        ang_vel: b.ang_vel,
                        delta_pos: Vec2::ZERO,
                        delta_rot: Rot2::IDENTITY,
                        signed_angle: 0.,
                    });
                    scratch.body_to_encoded[idx] = encode_readonly_state(ro_idx);
                }
                BodyType::Dynamic => {
                    if b.awake {
                        let is_bullet = slot.flags() & body_flags::IS_BULLET != 0;
                        scratch.need_sweep |= is_bullet;
                        let awake_idx = scratch.awake_states.len() as u32;
                        scratch.dynamic_awake_bodies.push(idx as u32);
                        scratch.awake_allow_fast_rot.push(is_bullet);
                        scratch.awake_states.push(BodyState2d {
                            lin_vel: b.lin_vel,
                            ang_vel: b.ang_vel,
                            delta_pos: Vec2::ZERO,
                            delta_rot: Rot2::IDENTITY,
                            signed_angle: 0.,
                        });
                        scratch.body_to_encoded[idx] = encode_dynamic_state(awake_idx);
                    } else {
                        scratch.body_to_encoded[idx] = STATIC_DUMMY_ENCODED;
                    }
                }
            }
        }

        for target in &self.targets {
            let index = target.id.index as usize;
            let encoded = scratch.body_to_encoded[index];
            if encoded != STATIC_DUMMY_ENCODED && !is_dynamic_state(encoded) {
                scratch.target_angles.push((
                    decode_state_index(encoded),
                    target.angle(self.bodies[index].transform.q),
                ));
            }
        }

        if reuse {
            return Ok(());
        }
        // Populate 32-color `ConstraintGraph` in canonical contact/joint index order.
        self.graph.clear_for_awake_set(self.active.len());
        self.graph.try_ensure_body_capacity(self.active.len())?;

        for (ci, c) in self.contacts.iter().enumerate() {
            if c.is_sensor || !c.has_manifold || c.manifold.point_count == 0 {
                continue;
            }
            let ba = c.body_a.index as usize;
            let bb = c.body_b.index as usize;
            if self.bodies[ba].quarantined || self.bodies[bb].quarantined {
                continue;
            }
            let da = is_dynamic_state(scratch.body_to_encoded[ba]);
            let db = is_dynamic_state(scratch.body_to_encoded[bb]);
            match (da, db) {
                (true, true) => {
                    self.graph
                        .try_add_contact(ci as u32, &[self.dense[ba], self.dense[bb]])?;
                }
                (true, false) => {
                    self.graph.try_add_contact(ci as u32, &[self.dense[ba]])?;
                }
                (false, true) => {
                    self.graph.try_add_contact(ci as u32, &[self.dense[bb]])?;
                }
                (false, false) => {}
            }
        }

        for &ji in &self.active_joints {
            let j = &self.joints[ji];
            if !j.alive || matches!(j.desc.kind, JointKind2d::Filter) {
                continue;
            }
            let ba = j.desc.body_a.index as usize;
            let bb = j.desc.body_b.index as usize;
            if self.bodies[ba].quarantined || self.bodies[bb].quarantined {
                continue;
            }
            let da = is_dynamic_state(scratch.body_to_encoded[ba]);
            let db = is_dynamic_state(scratch.body_to_encoded[bb]);
            match (da, db) {
                (true, true) => {
                    self.graph
                        .try_add_joint(ji as u32, &[self.dense[ba], self.dense[bb]])?;
                }
                (true, false) => {
                    self.graph.try_add_joint(ji as u32, &[self.dense[ba]])?;
                }
                (false, true) => {
                    self.graph.try_add_joint(ji as u32, &[self.dense[bb]])?;
                }
                (false, false) => {}
            }
        }
        Ok(())
    }
}
impl<Pos: WorldPos2> storage::World2d<Pos> {
    /// Advances the simulation by fixed timestep `dt` (`> 0.0`) using `scheduler`.
    ///
    /// Performs **zero heap allocations in steady state** once internal scratch capacities warm up.
    pub fn step_with_scheduler(
        &mut self,
        dt: f32,
        scheduler: &dyn TaskScheduler,
    ) -> Result<(), PhysicsError> {
        self.step_internal(dt, scheduler, None, None)
    }

    /// Advances the simulation by `dt` with a pure read-only [`PureParallelContactFilter`].
    pub fn step_with_filter(
        &mut self,
        dt: f32,
        scheduler: &dyn TaskScheduler,
        filter: &dyn PureParallelContactFilter,
    ) -> Result<(), PhysicsError> {
        self.step_internal(dt, scheduler, Some(filter), None)
    }
}
impl<Pos: WorldPos2> storage::World2d<Pos> {
    /// Step with an explicit pair filter and optional ordered hooks.
    pub fn step_with_options(
        &mut self,
        dt: f32,
        scheduler: &dyn TaskScheduler,
        filter: &dyn PureParallelContactFilter,
        hooks: Option<&dyn PhysicsHooks2d>,
    ) -> Result<(), PhysicsError> {
        self.step_internal(dt, scheduler, Some(filter), hooks)
    }
}
