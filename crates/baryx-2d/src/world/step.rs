//! 2D fixed-tick stepping pipeline, constraint-graph construction, and substep dispatch.

use super::*;

impl World2d {
    /// Advances the simulation by fixed timestep `dt` (`> 0.0`) using `scheduler`.
    ///
    /// Performs **zero heap allocations in steady state** once internal scratch capacities warm up.
    pub fn step_with_scheduler(
        &mut self,
        dt: f32,
        scheduler: &dyn TaskScheduler,
    ) -> Result<(), PhysicsError> {
        self.step_internal(dt, scheduler, None, None, None)
    }

    /// Advances the simulation by `dt` with a pure read-only [`PureParallelContactFilter`].
    pub fn step_with_filter(
        &mut self,
        dt: f32,
        scheduler: &dyn TaskScheduler,
        filter: &dyn PureParallelContactFilter,
    ) -> Result<(), PhysicsError> {
        self.step_internal(dt, scheduler, Some(filter), None, None)
    }

    pub(super) fn step_internal(
        &mut self,
        dt: f32,
        scheduler: &dyn TaskScheduler,
        filter: Option<&dyn PureParallelContactFilter>,
        hooks: Option<&dyn PhysicsHooks2d>,
        mut positions: Option<WorldPositions<'_>>,
    ) -> Result<(), PhysicsError> {
        if !dt.is_finite() || !self.gravity.is_finite() {
            return Err(PhysicsError::NonFinite);
        }
        if !(1.0e-8..=1.0e3).contains(&dt) {
            return Err(PhysicsError::InvalidParameter);
        }
        self.config.validate()?;
        let _fp_guard = DeterministicFpGuard::enter();

        self.compact_contacts();
        if hooks.is_some() || self.extensions.has_blocks() || !self.custom.is_empty() {
            self.step_trial(
                dt,
                scheduler,
                filter,
                hooks,
                positions.as_mut().map(WorldPositions::borrow),
            )?;
        } else {
            self.advance(
                dt,
                scheduler,
                filter,
                hooks,
                positions.as_mut().map(WorldPositions::borrow),
                &[],
            )?;
        }
        self.commit_breakage()?;
        self.targets.clear();
        self.record_stage_digest(
            self.step_index,
            DeterminismStage::PostSleepAndEvents,
            positions.as_ref(),
        );
        Ok(())
    }

    pub(super) fn step_stage_broadphase(
        &mut self,
        tick: u64,
        dt: f32,
        filter: &dyn PureParallelContactFilter,
        positions: Option<&WorldPositions<'_>>,
        isolated: &[BodyId],
    ) -> Result<(), PhysicsError> {
        self.profile.begin();
        if !self.targets.is_empty() {
            self.drive_targets(dt)?;
        }
        self.events.clear_preserving_capacity();

        self.moved_bodies.clear();
        self.last_log.clear();

        // Count during validation so a rollback, retry or slot reuse cannot leave
        // a stale count. Only parked dynamics can join the active set below.
        let mut active_kinematics = 0usize;
        // Keep prior poses through both discrete and continuous one-way tests.
        for &idx in &self.active {
            let Some(slot) = self.body_slots.get(idx).copied() else {
                continue;
            };
            if !slot.is_alive() || self.bodies[idx].quarantined {
                continue;
            }
            let b = &mut self.bodies[idx];
            if isolated.iter().any(|id| id.index as usize == idx)
                || !b.transform.p.is_finite()
                || !b.transform.q.is_finite()
                || !b.lin_vel.is_finite()
                || !b.ang_vel.is_finite()
                || !b.world_center.is_finite()
                || !b.force.is_finite()
                || !b.torque.is_finite()
            {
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
                if slot.body_type() == BodyType::Static {
                    self.static_bvh_dirty = true;
                } else {
                    self.awake_bvh_dirty = true;
                }
                if let Some(gen_val) = self.body_ids.generation_of(idx as u32) {
                    self.events.quarantined.push(QuarantineEvent {
                        body_id: BodyId::from_raw(idx as u32, gen_val),
                        reason: PhysicsError::NonFinite,
                    });
                }
            } else if slot.body_type() == BodyType::Kinematic {
                active_kinematics += 1;
            }
        }

        // Stage 1: publish edits and sweep kinematics before collecting awake pairs.
        if !self.events.quarantined.is_empty() {
            self.active.retain(|&i| self.bodies[i].awake);
        }
        self.extensions.dependencies(
            &self.body_ids,
            &mut self.bodies,
            &self.body_slots,
            &mut self.wake_queue,
        )?;
        self.custom
            .refresh_supports(&self.body_ids, &self.body_slots, &self.bodies);
        self.flush_wakes();
        if self.joints_dirty {
            self.resume_contacts();
        }
        self.rebuild_broadphase();
        self.refresh_joints();
        self.check_static_edits(filter);
        if active_kinematics != 0 {
            self.wake_swept_sleepers(dt);
        }
        if self.custom.is_empty() {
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
            self.flush_wakes();
        } else {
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
                if self.active.len() == before {
                    break;
                }
                self.refresh_joints();
            }
        }
        if self.awake_bvh_dirty {
            self.resume_contacts();
            self.rebuild_broadphase();
        }
        self.gather_pairs();
        self.profile.broadphase_pairs = self.candidate_pairs.len();
        self.profile.mark(0);
        self.record_stage_digest(tick, DeterminismStage::BroadPhasePairs, positions);
        Ok(())
    }

    pub(super) fn step_stage_narrowphase(
        &mut self,
        tick: u64,
        filter: &dyn PureParallelContactFilter,
        hooks: Option<&dyn PhysicsHooks2d>,
        scheduler: &dyn TaskScheduler,
        positions: Option<&WorldPositions<'_>>,
    ) -> Result<(), PhysicsError> {
        // Stage 2: Narrowphase & sorted $O(C + P)$ merge-join persistence with warm-start matching.
        self.prune_passages(true);
        self.prune_latches();
        self.hook_cache.clear();
        self.update_contacts_narrowphase(filter, scheduler)?;
        // A new impact or withdrawn support can wake a whole component. Rejoin the previous
        // sorted table before rebuilding manifolds so warm starts, hooks (cached per pair),
        // and BVH coherence survive across wake retries.
        loop {
            if let Some(hooks) = hooks {
                self.modify_contacts(hooks)?;
            }
            let mut current = 0;
            for i in 0..self.next_contacts.len() {
                let old = &self.next_contacts[i];
                if old.is_sensor || !old.touching {
                    continue;
                }
                while current < self.contacts.len() && self.contacts[current].key < old.key {
                    current += 1
                }
                if self.contacts.get(current).is_none_or(|c| c.key != old.key) {
                    let (a, b) = (old.body_a, old.body_b);
                    self.wake_body_internal(a.index as usize);
                    self.wake_body_internal(b.index as usize);
                }
            }
            self.wake_from_contacts();
            if !self.custom.is_empty() {
                loop {
                    let before = self.active.len();
                    self.refresh_joints();
                    for &ji in &self.active_joints {
                        let j = &self.joints[ji].desc;
                        for (a, b) in [(j.body_a, j.body_b), (j.body_b, j.body_a)] {
                            let ia = a.index as usize;
                            let ib = b.index as usize;
                            let source = &self.bodies[ia];
                            if !source.awake || self.bodies[ib].awake {
                                continue;
                            }
                            let wake_partner = match self.body_slots.get(ia).map(|s| s.body_type())
                            {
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
                    if self.active.len() == before {
                        break;
                    }
                }
            }
            if !self.awake_bvh_dirty {
                break;
            }
            core::mem::swap(&mut self.contacts, &mut self.next_contacts);
            self.resume_contacts();
            self.rebuild_broadphase();
            self.gather_pairs();
            self.update_contacts_narrowphase(filter, scheduler)?;
        }
        self.profile.broadphase_pairs = self.candidate_pairs.len();
        let mut active_manifolds = 0usize;
        let mut max_penetration = 0.0_f32;
        for c in &self.contacts {
            if !c.retired && !c.is_sensor && c.has_manifold && c.manifold.point_count > 0 {
                active_manifolds += 1;
                for p in c.manifold.points() {
                    if p.separation < 0.0 {
                        max_penetration = max_f32(max_penetration, -p.separation);
                    }
                }
            }
        }
        self.profile.narrowphase_manifolds = active_manifolds;
        self.profile.max_penetration = max_penetration;
        self.profile.mark(1);
        self.record_stage_digest(tick, DeterminismStage::NarrowPhaseManifolds, positions);
        Ok(())
    }

    pub(super) fn step_stage_islands_and_prepare(
        &mut self,
        tick: u64,
        dt: f32,
        scheduler: &dyn TaskScheduler,
        positions: Option<&WorldPositions<'_>>,
    ) -> Result<(bool, crate::solver::PreparedStep2d), PhysicsError> {
        // Stage 3: Persistent island connectivity & wake propagation across touching contacts/joints.
        self.refresh_joints();
        if self.awake_bvh_dirty {
            self.active.sort_unstable();
        }
        self.dense.resize(self.bodies.len(), u32::MAX);
        for (d, &i) in self.active.iter().enumerate() {
            self.dense[i] = d as u32;
        }
        // With no contact edges, sleeping, extensions, or custom constraints, the sorted active
        // slots and the joint list completely determine islands and colors.
        let cacheable = !self.config.enable_sleeping
            && self.contacts.is_empty()
            && !self.active_joints.is_empty()
            && self.extensions.is_empty()
            && self.custom.is_empty()
            && self.events.quarantined.is_empty();
        let reuse = cacheable && self.joint_topology_len == Some(self.active.len());
        self.joint_topology_len = None;
        if !reuse {
            self.connect_active(false)?;
        }
        self.profile.islands = self.islands.islands().len();
        self.profile.mark(2);

        // Stage 4: Build awake solver states + 32-color `ConstraintGraph`.
        self.build_constraint_graph_and_states(reuse)?;
        self.extensions.reserve(&mut self.graph, &self.dense)?;
        let total_substeps = self
            .config
            .substeps
            .saturating_add(self.config.extra_substeps)
            .max(1);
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
            self.config.enable_warm_starting,
        )?;
        self.profile.awake_bodies = self.solver_scratch.dynamic_awake_bodies.len();
        self.profile.active_joints = self.active_joints.len();
        self.profile.mark(3);
        self.record_stage_digest(tick, DeterminismStage::IslandsAndColoring, positions);

        if self.undo.recording {
            for &ji in &self.active_joints {
                self.undo.joints.push((ji, self.joints[ji]));
            }
            if let Some(p) = positions {
                for &i in &self.active {
                    self.undo.positions.push((i, p.positions[i]));
                }
            }
        }
        let inline = baryx_core::scheduler::InlineScheduler;
        let solver_scheduler: &dyn TaskScheduler = if self.active.len() < PARALLEL_WORLD_BODIES
            && (!self.graph.color(1).contacts.is_empty() || !self.graph.color(1).joints.is_empty())
        {
            &inline
        } else {
            scheduler
        };
        let prep = crate::solver::prepare_2d_step(
            tick,
            dt,
            self.prev_substep_h,
            self.gravity,
            &self.config,
            &mut self.bodies,
            &self.shapes,
            &self.contacts,
            &self.joints,
            &self.graph,
            &mut self.solver_scratch,
            &mut self.pairs_by_color,
            &mut self.extensions,
            solver_scheduler,
        )?;
        Ok((cacheable, prep))
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn step_stage_finalize_and_republish(
        &mut self,
        tick: u64,
        dt: f32,
        cacheable: bool,
        post_warm_digest: [u8; 32],
        filter: &dyn PureParallelContactFilter,
        hooks: Option<&dyn PhysicsHooks2d>,
        positions: Option<WorldPositions<'_>>,
    ) -> Result<(), PhysicsError> {
        self.collect_breakage();
        self.joint_topology_len = cacheable.then_some(self.active.len());
        let total_substeps = self
            .config
            .substeps
            .saturating_add(self.config.extra_substeps)
            .max(1);
        self.profile.substeps = total_substeps;
        self.profile.mark(4);
        if self.config.enable_determinism_log {
            self.last_log
                .record(tick, DeterminismStage::PostWarmStart, post_warm_digest);
        }

        // Stage 6: Finalize transforms, CCD, output quarantine, sleep timers, events, MovedBodies.
        self.finalize_step(tick, dt, filter, hooks, positions)?;
        self.prune_passages(false);
        self.prune_latches();
        self.pending_lifecycle_events.clear_preserving_capacity();
        self.profile.islands = self.islands.islands().len();
        let mut sleeping_bodies = 0usize;
        for (idx, b) in self.bodies.iter().enumerate() {
            if let Some(slot) = self.body_slots.get(idx)
                && slot.is_alive()
                && slot.body_type() == BodyType::Dynamic
                && !b.disabled
                && !b.quarantined
                && !b.awake
            {
                sleeping_bodies += 1;
            }
        }
        self.profile.sleeping_bodies = sleeping_bodies;
        self.profile.mark(5);
        // Keep exact fixture bounds current. Reuse the tree while every padded
        // bound still fits the proxy used for its last build.
        if self.sleeping_bvh_dirty || !self.events.quarantined.is_empty() {
            self.awake_bvh_dirty = true;
        }
        if !self.awake_bvh_dirty {
            self.update_awake_bounds();
        }
        self.rebuild_broadphase();
        self.prev_substep_h = dt / (total_substeps as f32);
        self.unstepped_start_asleep.clear();
        self.step_index = tick;
        self.profile.mark(6);
        Ok(())
    }

    pub(super) fn advance(
        &mut self,
        dt: f32,
        scheduler: &dyn TaskScheduler,
        filter: Option<&dyn PureParallelContactFilter>,
        hooks: Option<&dyn PhysicsHooks2d>,
        mut positions: Option<WorldPositions<'_>>,
        isolated: &[BodyId],
    ) -> Result<(), PhysicsError> {
        let filter = filter.unwrap_or(&AllowAllContactFilter);
        let tick = self.step_index + 1;
        self.step_stage_broadphase(tick, dt, filter, positions.as_ref(), isolated)?;
        self.step_stage_narrowphase(tick, filter, hooks, scheduler, positions.as_ref())?;
        let (cacheable, mut prep) =
            self.step_stage_islands_and_prepare(tick, dt, scheduler, positions.as_ref())?;

        // Stage 5: TGS Soft wide-SIMD substep solver.
        let inline = baryx_core::scheduler::InlineScheduler;
        let solver_scheduler: &dyn TaskScheduler = if self.active.len() < PARALLEL_WORLD_BODIES
            && (!self.graph.color(1).contacts.is_empty() || !self.graph.color(1).joints.is_empty())
        {
            &inline
        } else {
            scheduler
        };
        let substeps = prep.substeps;
        crate::solver::solve_2d_substep_range(
            &mut prep,
            0..substeps,
            &self.config,
            &mut self.bodies,
            &self.graph,
            &mut self.solver_scratch,
            &self.pairs_by_color,
            &mut self.extensions,
            &mut self.custom,
            solver_scheduler,
        )?;
        let post_warm_digest = crate::solver::finish_2d_step(
            &prep,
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
            cacheable,
            post_warm_digest,
            filter,
            hooks,
            positions.as_mut().map(WorldPositions::borrow),
        )
    }

    pub(super) fn build_constraint_graph_and_states(
        &mut self,
        reuse: bool,
    ) -> Result<(), PhysicsError> {
        let scratch = &mut self.solver_scratch;
        scratch.reset_reaction_iterations(self.config.extra_solver_iterations as usize);
        scratch.reuse_joint_graph = reuse;
        scratch.need_sweep = self.one_way_count != 0;
        scratch.dynamic_awake_bodies.clear();
        scratch.awake_allow_fast_rot.clear();
        scratch.awake_states.clear();
        scratch.readonly_states.clear();
        scratch.readonly_states.push(BodyState2d::default()); // Index 0 = static dummy.
        scratch.target_angles.clear();

        scratch
            .body_to_encoded
            .resize(self.bodies.len(), STATIC_DUMMY_ENCODED);

        for &idx in &self.active {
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
impl World2d {
    /// Step with an explicit pair filter and optional ordered hooks.
    pub fn step_with_options(
        &mut self,
        dt: f32,
        scheduler: &dyn TaskScheduler,
        filter: &dyn PureParallelContactFilter,
        hooks: Option<&dyn PhysicsHooks2d>,
    ) -> Result<(), PhysicsError> {
        self.step_internal(dt, scheduler, Some(filter), hooks, None)
    }
}
#[cfg(feature = "f64-world")]
impl World2dF64 {
    /// Step with an explicit pair filter and optional ordered hooks.
    pub fn step_with_options(
        &mut self,
        dt: f32,
        scheduler: &dyn TaskScheduler,
        filter: &dyn PureParallelContactFilter,
        hooks: Option<&dyn PhysicsHooks2d>,
    ) -> Result<(), PhysicsError> {
        self.step_hybrid(dt, scheduler, Some(filter), hooks)
    }
}
