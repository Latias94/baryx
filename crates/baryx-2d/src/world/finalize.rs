//! 2D step finalization, motion commit, contact/sensor event transitions, and stage digests.

use super::*;

impl<Pos: WorldPos2> storage::World2d<Pos> {
    /// Commit solver motion, then resolve sleep and contact transitions.
    pub(super) fn finalize_step(
        &mut self,
        tick: u64,
        scheduler: &dyn TaskScheduler,
        dt: f32,
        filter: &dyn PureParallelContactFilter,
        hooks: Option<&dyn PhysicsHooks2d>,
    ) -> Result<(), PhysicsError> {
        let lin_thresh = self.config.sleep_linear_threshold;
        let ang_thresh = self.config.sleep_angular_threshold;
        let inv_dt = 1.0 / dt;
        let resting = |b: &BodyData2d, delta_pos: Vec2, delta_rot: Rot2| {
            let max_vel = b.lin_vel.length() + abs_f32(b.ang_vel) * b.max_extent;
            let rot_chord =
                baryx_foundation::math::sqrt_f32(max_f32(0.0, 2.0 * (1.0 - delta_rot.cos)));
            let max_delta = delta_pos.length() + rot_chord * b.max_extent;
            let sleep_vel = max_f32(max_vel, 0.5 * inv_dt * max_delta);
            sleep_vel <= lin_thresh && abs_f32(b.ang_vel) <= ang_thresh
        };

        let start = self.profile.clock.map(|clock| (clock, clock()));
        self.resolve_sweeps(dt, scheduler, filter, hooks)?;
        if let Some((clock, t)) = start {
            self.profile.ccd_nanos = self
                .profile
                .ccd_nanos
                .saturating_add(clock().saturating_sub(t));
        }
        if Pos::DOUBLE {
            for &i in self.active.iter().chain(&self.changed_statics) {
                let h = self.bodies.history_mut(i);
                if self.undo.recording {
                    self.undo.positions.push((i, *h));
                }
                h.previous = h.current;
            }
        }
        // A wake after the input scan may have introduced a sleep-enabled body.
        self.islands.ownership_changed |= self.sleeping_bvh_dirty || self.pending_contact_wake;
        let check_sleep = self.config.enable_sleeping
            && (self.islands.sleep_candidates || self.islands.ownership_changed);
        if check_sleep {
            self.classify_sleep();
        }
        // Write movement output beside the dense rows. Only exceptional
        // transitions require a second visit to body storage. Generation zero
        // marks holes (kinematics have their own target-aware commit below).
        use core::sync::atomic::{AtomicBool, Ordering};
        let eligible = AtomicBool::new(false);
        let failed = AtomicBool::new(false);
        let (ids, rows) = self.bodies.awake_rows_mut();
        self.moved_bodies.resize(
            rows.len(),
            BodyMoveRecord2d {
                body_id: BodyId::from_raw(0, 0),
                user_data: 0,
                pose: Transform2::default(),
                prev_pose: Transform2::default(),
                linear_velocity: Vec2::ZERO,
                angular_velocity: 0.,
                went_to_sleep: false,
                teleported: false,
                woke_up: false,
            },
        );
        use crate::solver::MotionBounds;
        let stage_bounds = !Pos::DOUBLE && self.awake_bvh.active_count() != 0;
        self.solver_scratch.motion_bounds.resize(
            if stage_bounds { rows.len() } else { 0 },
            MotionBounds::Restage,
        );
        let integrate = |base: usize,
                         rows: &mut [(BodyData2d, Pos::History)],
                         moves: &mut [BodyMoveRecord2d],
                         bounds: &mut [MotionBounds]| {
            let mut bounds = bounds.iter_mut();
            let mut any = false;
            for ((&body_idx, (b, history)), movement) in ids[base..].iter().zip(rows).zip(moves) {
                let idx = body_idx as usize;
                let mut update = bounds.next();
                if let Some(dst) = update.as_deref_mut() {
                    *dst = MotionBounds::Restage;
                }
                let encoded = self.solver_scratch.body_to_encoded[idx];
                if !is_dynamic_state(encoded) {
                    movement.body_id = BodyId::from_raw(0, 0);
                    continue;
                }
                let mut st = self.solver_scratch.awake_states[decode_state_index(encoded)];
                crate::solver::apply_limits(&mut st, b);
                let delta_pos = b.linear_locks.mask(st.delta_pos);
                let delta_rot = st.delta_rot;
                let next_v = b.linear_locks.mask(st.lin_vel.flush_subnormal());
                let next_w = flush_subnormal_f32(st.ang_vel);

                let history = history.as_mut().first_mut();
                b.prev_transform = b.transform;
                if !next_v.is_finite()
                    || !next_w.is_finite()
                    || !commit_motion(b, delta_pos, delta_rot, history, self.origin.to_dvec2())
                {
                    b.lin_vel = Vec2::ZERO;
                    b.ang_vel = 0.0;
                    b.force = Vec2::ZERO;
                    b.torque = 0.0;
                    b.awake = false;
                    b.quarantined = true;
                    b.reset_sleep();
                    movement.body_id = BodyId::from_raw(0, 0);
                    failed.store(true, Ordering::Relaxed);
                    continue;
                }
                b.lin_vel = next_v;
                b.ang_vel = next_w;
                b.force = Vec2::ZERO;
                b.torque = 0.0;

                // CCD can wake a body after the discrete islands were built.
                let allow_sleep = check_sleep
                    && self.dense[idx] != u32::MAX
                    && self
                        .body_slots
                        .get(idx)
                        .is_some_and(|slot| slot.flags() & body_flags::ENABLE_SLEEP != 0);
                let eligible = allow_sleep
                    && resting(b, delta_pos, delta_rot)
                    && b.within_sleep_window(delta_pos, &self.config, dt)
                    && {
                        let flags =
                            self.sleep_flags[self.islands.island_root(self.dense[idx]) as usize];
                        !flags.driven
                            && (flags.supported
                                || b.linear_locks.mask(self.gravity) == Vec2::ZERO
                                || b.gravity_scale == 0.
                                || b.inv_mass == 0.)
                    };
                b.sleep_time = baryx_core::sleep::advance_sleep_time(b.sleep_time, dt, eligible);
                if !eligible {
                    b.sleep_drift = [Vec2::ZERO; 2];
                }
                let ready =
                    baryx_core::sleep::sleep_ready(b.sleep_time, self.config.sleep_time_threshold);
                any |= ready;
                if let Some(generation) = self.body_ids.generation_of(body_idx) {
                    *movement = BodyMoveRecord2d {
                        body_id: BodyId::from_raw(body_idx, generation),
                        user_data: self.body_user_data.get(idx).copied().unwrap_or_default(),
                        prev_pose: b.prev_transform,
                        pose: b.transform,
                        linear_velocity: b.lin_vel,
                        angular_velocity: b.ang_vel,
                        went_to_sleep: ready,
                        teleported: b.teleported,
                        woke_up: b.woke_up,
                    };
                } else {
                    movement.body_id = BodyId::from_raw(0, 0);
                }
                if let Some(dst) = update {
                    *dst = contacts::classify_motion(b, &self.shapes, &self.shape_proxies);
                }
                b.teleported = false;
                b.woke_up = false;
            }
            if any {
                eligible.store(true, Ordering::Relaxed);
            }
        };
        let kind = baryx_core::scheduler::TaskKind::FinalizeBodies;
        let scheduler: &dyn TaskScheduler =
            if rows.len() < self.config.min_parallel_color_constraints {
                &crate::InlineScheduler
            } else {
                scheduler
            };
        if stage_bounds {
            baryx_core::disjoint::for_each_dense_indexed(
                rows,
                &mut self.moved_bodies,
                &mut self.solver_scratch.motion_bounds,
                kind,
                scheduler,
                integrate,
            )?;
        } else {
            baryx_core::disjoint::for_each_dense_pair(
                rows,
                &mut self.moved_bodies,
                128,
                kind,
                scheduler,
                |base, rows, moves| integrate(base, rows, moves, &mut []),
            )?;
        }
        if failed.into_inner() {
            for &id in &self.solver_scratch.dynamic_awake_bodies {
                if self.bodies[id as usize].quarantined
                    && let Some(generation) = self.body_ids.generation_of(id)
                {
                    self.events.quarantined.push(QuarantineEvent {
                        body_id: BodyId::from_raw(id, generation),
                        reason: PhysicsError::NonFinite,
                    });
                }
            }
        }
        if self.moved_bodies.len() != self.solver_scratch.dynamic_awake_bodies.len()
            || !self.events.quarantined.is_empty()
        {
            self.moved_bodies.retain(|m| m.body_id.generation != 0);
        }
        let any_eligible = eligible.into_inner();
        if any_eligible {
            for m in &self.moved_bodies {
                if m.went_to_sleep {
                    self.islands.try_register_dynamic(
                        self.dense[m.body_id.index as usize],
                        true,
                        true,
                    )?;
                }
            }
        }

        // Advance kinematic transforms using the solver's exact substep trajectory (`readonly_states`)
        // and check finiteness / emit MovedBodies on movement or stationary teleport.
        let moving = if self.solver_scratch.readonly_states.len() > 1 {
            self.active.as_slice()
        } else {
            &[]
        };
        for &idx in moving.iter().chain(&self.changed_statics) {
            let Some(slot) = self.body_slots.get(idx).copied() else {
                continue;
            };
            if !slot.is_alive() || self.bodies[idx].quarantined {
                continue;
            }
            if slot.body_type() != BodyType::Dynamic || !self.bodies[idx].awake {
                self.bodies[idx].prev_transform = self.bodies[idx].transform;
            }
            if slot.body_type() == BodyType::Static {
                if self.bodies[idx].teleported {
                    let b = &mut self.bodies[idx];
                    if let Some(gen_val) = self.body_ids.generation_of(idx as u32) {
                        self.moved_bodies.push(BodyMoveRecord2d {
                            body_id: BodyId::from_raw(idx as u32, gen_val),
                            user_data: self.body_user_data.get(idx).copied().unwrap_or_default(),
                            prev_pose: b.prev_transform,
                            pose: b.transform,
                            linear_velocity: Vec2::ZERO,
                            angular_velocity: 0.0,
                            went_to_sleep: false,
                            teleported: true,
                            woke_up: false,
                        });
                    }
                    b.teleported = false;
                    b.woke_up = false;
                }
                continue;
            }
            if slot.body_type() != BodyType::Kinematic {
                continue;
            }
            let enc = self.solver_scratch.body_to_encoded[idx];
            let ro = if !is_dynamic_state(enc) {
                self.solver_scratch.readonly_states[decode_state_index(enc)]
            } else {
                BodyState2d::default()
            };
            let (b, history) = self.bodies.row_mut(idx);
            let mut history = history.as_mut().first_mut();
            if let Some(target) = prediction::target_for(&self.targets, idx) {
                b.transform = target.local;
                b.world_center = target.local.p;
                b.lin_vel = Vec2::ZERO;
                b.ang_vel = 0.;
                if let Some(h) = history.as_deref_mut() {
                    h.current = precision::WidePosition2d {
                        hi: target.world,
                        lo: target.error,
                    };
                }
            } else if !commit_motion(
                b,
                ro.delta_pos,
                ro.delta_rot,
                history.as_deref_mut(),
                self.origin.to_dvec2(),
            ) {
                b.lin_vel = Vec2::ZERO;
                b.ang_vel = 0.0;
                b.awake = false;
                b.quarantined = true;
                b.reset_sleep();
                b.teleported = false;
                b.woke_up = false;
                if let Some(gen_val) = self.body_ids.generation_of(idx as u32) {
                    self.events.quarantined.push(QuarantineEvent {
                        body_id: BodyId::from_raw(idx as u32, gen_val),
                        reason: PhysicsError::NonFinite,
                    });
                }
                continue;
            }
            if b.transform != b.prev_transform
                || b.teleported
                || (history.is_some_and(|h| h.current != h.previous))
            {
                if let Some(gen_val) = self.body_ids.generation_of(idx as u32) {
                    self.moved_bodies.push(BodyMoveRecord2d {
                        body_id: BodyId::from_raw(idx as u32, gen_val),
                        user_data: self.body_user_data.get(idx).copied().unwrap_or_default(),
                        prev_pose: b.prev_transform,
                        pose: b.transform,
                        linear_velocity: b.lin_vel,
                        angular_velocity: b.ang_vel,
                        went_to_sleep: false,
                        teleported: b.teleported,
                        woke_up: b.woke_up,
                    });
                }
                b.teleported = false;
                b.woke_up = false;
            }
        }

        // A non-finite solve may have contaminated the constraint caches as well as
        // its output velocities. Retire affected contacts before sleep and events.
        if !self.events.quarantined.is_empty() {
            self.events
                .quarantined
                .sort_unstable_by_key(|q| q.body_id.raw());
            self.joint_topology_len = None;
            let isolated = |id: BodyId| self.bodies[id.index as usize].quarantined;
            self.contacts
                .retain(|c| !isolated(c.body_a) && !isolated(c.body_b));
            for (ji, joint) in self.joints.iter_mut().enumerate() {
                if joint.alive && (isolated(joint.desc.body_a) || isolated(joint.desc.body_b)) {
                    if self.undo.recording {
                        self.undo.joints.push((ji, *joint));
                    }
                    joint.linear_impulse = Vec2::ZERO;
                    joint.angular_impulse = 0.0;
                    joint.motor_impulse = 0.0;
                    joint.limit_impulse = 0.0;
                    joint.spring_impulse = 0.0;
                }
            }
        }
        self.record_stage_digest(tick, DeterminismStage::PostIntegration);

        // The solve can promote speculative contacts. Joints and extension
        // dependencies are fixed for this trial, so only add new dynamic edges.
        let mut merged = false;
        for c in &mut self.contacts {
            if !c.touching && !c.is_sensor && c.total_normal_impulse > 0.0 {
                c.touching = true;
                if self.config.enable_sleeping {
                    let a = self.dense[c.body_a.index as usize];
                    let b = self.dense[c.body_b.index as usize];
                    let ra = self.islands.island_root(a);
                    let rb = self.islands.island_root(b);
                    if ra != u32::MAX && rb != u32::MAX && ra != rb {
                        self.islands.union_dynamic(a, b);
                        merged = true;
                    }
                }
            }
        }
        let rebuilt = self.config.enable_sleeping && !self.events.quarantined.is_empty();
        if rebuilt {
            // Removing a quarantined member can split a component.
            self.connect_active(true)?;
        } else if merged || any_eligible {
            // The next pre-solve needs fresh eligibility flags and unpromoted edges.
            self.joint_topology_len = None;
            self.finalize_islands(any_eligible, merged);
        }

        if !self.moved_bodies.is_sorted_by_key(|r| r.body_id.raw()) {
            self.moved_bodies.sort_unstable_by_key(|r| r.body_id.raw());
        }
        if any_eligible || rebuilt {
            // A split recomputes eligibility, including zero-duration sleep windows.
            // Link sleeping lists in solver ordinal order, independent of dense swaps.
            for m in &mut self.moved_bodies {
                let body_idx = m.body_id.index;
                let idx = body_idx as usize;
                if !(m.went_to_sleep
                    || rebuilt && is_dynamic_state(self.solver_scratch.body_to_encoded[idx]))
                {
                    continue;
                }
                m.went_to_sleep =
                    self.dense[idx] != u32::MAX && !self.islands.is_island_awake(self.dense[idx]);
                if !m.went_to_sleep {
                    continue;
                }
                let b = &mut self.bodies[idx];
                b.awake = false;
                b.lin_vel = Vec2::ZERO;
                b.ang_vel = 0.;
                b.sleep_drift = [Vec2::ZERO; 2];
                m.linear_velocity = Vec2::ZERO;
                m.angular_velocity = 0.;
                let root = b.island_root as usize;
                b.sleep_next = body_idx;
                if root != idx {
                    let next = self.bodies[root].sleep_next;
                    self.bodies[root].sleep_next = body_idx;
                    self.bodies[idx].sleep_next = next;
                }
                self.sleeping_bvh_dirty = true;
                self.joints_dirty = true;
            }
        }
        self.emit_step_events();
        self.changed_statics.clear();
        if self.active.len() >= self.dense.len() / 2 {
            self.dense.fill(u32::MAX);
            self.solver_scratch
                .body_to_encoded
                .fill(STATIC_DUMMY_ENCODED);
        } else {
            for &i in &self.active {
                self.dense[i] = u32::MAX;
                self.solver_scratch.body_to_encoded[i] = STATIC_DUMMY_ENCODED;
            }
        }
        if self.sleeping_bvh_dirty || !self.events.quarantined.is_empty() {
            self.active.retain(|&i| self.bodies[i].awake);
        }
        if self.sleeping_bvh_dirty {
            for j in 0..self.moved_bodies.len() {
                let m = &self.moved_bodies[j];
                if m.went_to_sleep {
                    let i = m.body_id.index as usize;
                    if self.bodies[i].island_root == m.body_id.index {
                        self.bodies.park(i);
                    }
                    self.stage_body(i);
                }
            }
            self.publish_edits();
        }
        // Manual sleep edits are published once, even if the island woke again this tick.
        let sorted = self.moved_bodies.len();
        for id in self.pending_sleep.drain(..) {
            let i = id.index as usize;
            let b = &self.bodies[i];
            if b.quarantined || b.disabled {
                continue;
            }
            if let Ok(k) =
                self.moved_bodies[..sorted].binary_search_by_key(&id.raw(), |m| m.body_id.raw())
            {
                self.moved_bodies[k].went_to_sleep = true;
            } else {
                self.moved_bodies.push(BodyMoveRecord2d {
                    body_id: id,
                    user_data: self.body_user_data.get(i).copied().unwrap_or_default(),
                    prev_pose: b.transform,
                    pose: b.transform,
                    linear_velocity: b.lin_vel,
                    angular_velocity: b.ang_vel,
                    went_to_sleep: true,
                    teleported: false,
                    woke_up: b.awake,
                });
            }
        }
        if sorted != self.moved_bodies.len() {
            self.moved_bodies.sort_unstable_by_key(|m| m.body_id.raw());
        }
        self.publish_quarantined();
        self.islands.ownership_changed |= self.sleeping_bvh_dirty;
        if self.islands.ownership_changed {
            self.park_contacts();
        }
        Ok(())
    }

    pub(super) fn publish_quarantined(&mut self) {
        if !self.events.quarantined.is_empty() {
            for i in 0..self.events.quarantined.len() {
                let idx = self.events.quarantined[i].body_id.index as usize;
                if let Some(slot) = self.body_slots.get(idx) {
                    self.bodies.assign(idx, self.bodies[idx], slot.body_type());
                }
                self.stage_body(idx);
            }
            self.publish_edits();
        }
    }
    pub(super) fn emit_step_events(&mut self) {
        // The scratch table holds the previous sorted frame after the narrowphase swap.
        // Walk both tables once, after promotion and quarantine are final.
        // CCD only adds keys. Once every previous key survived the narrowphase,
        // only output quarantine can still withdraw a support in this stage.
        let previous = if self.islands.all_matched && self.events.quarantined.is_empty() {
            &[][..]
        } else {
            &self.next_contacts[..]
        };
        let mut previous = previous.iter().peekable();
        for c in &self.contacts {
            while let Some(dropped) = previous.next_if(|old| old.key < c.key) {
                if dropped.touching {
                    emit_transition(&mut self.events, dropped, false);
                }
            }
            if let Some(old) = previous.next_if(|old| old.key == c.key)
                && old.is_sensor != c.is_sensor
                && old.touching
            {
                emit_transition(&mut self.events, old, false);
            }
            if c.touching != c.was_touching {
                emit_transition(&mut self.events, c, c.touching);
            }
            if c.is_sensor {
                continue;
            }
            let hit_threshold = if self.config.hit_event_speed_threshold > 0.0 {
                self.config.hit_event_speed_threshold
            } else {
                self.config.restitution_threshold
            };
            if c.enable_hit_events
                && c.max_approach_speed >= hit_threshold
                && c.total_normal_impulse > 0.0
            {
                self.events.contacts.push(ContactEvent {
                    shape_a: c.shape_a,
                    shape_b: c.shape_b,
                    body_a: c.body_a,
                    body_b: c.body_b,
                    kind: ContactEventKind::Hit {
                        normal_impulse: c.total_normal_impulse,
                        approach_speed: c.max_approach_speed,
                    },
                });
            }
        }
        for dropped in previous {
            if dropped.touching {
                emit_transition(&mut self.events, dropped, false);
            }
        }
        self.events
            .finalize_with_pending(&mut self.pending_lifecycle_events);
    }

    pub(super) fn record_stage_digest(&mut self, step_num: u64, stage: DeterminismStage) {
        if !self.config.enable_determinism_log {
            return;
        }
        let mut h = CanonicalHasher::new("baryx.stage2d.v1");
        h.push_u64(step_num);
        match stage {
            DeterminismStage::BroadPhasePairs => {
                h.push_u32(self.candidate_pairs.len() as u32);
                for &(a, b) in &self.candidate_pairs {
                    h.push_u32(a);
                    h.push_u32(b);
                }
            }
            DeterminismStage::NarrowPhaseManifolds => {
                h.push_u32(self.contacts.len() as u32);
                for c in &self.contacts {
                    h.push_u32(c.key.shape_a);
                    h.push_u32(c.key.shape_b);
                    h.push_u32(c.manifold.point_count as u32);
                    let _ = h.push_vec2(c.manifold.normal);
                    for pt in c.manifold.points() {
                        h.push_u32(u32::from(pt.feature_id.0));
                        let _ = h.push_vec2(pt.local_anchor_a);
                        let _ = h.push_vec2(pt.local_anchor_b);
                        let _ = h.push_f32(pt.separation);
                    }
                }
            }
            DeterminismStage::IslandsAndColoring => {
                h.push_u32(self.islands.islands().len() as u32);
                for isl in self.islands.islands() {
                    h.push_u32(isl.root_body);
                    h.push_u32(isl.body_count);
                    h.push_u32(u32::from(isl.awake));
                }
                for &m in self.graph.body_color_masks() {
                    h.push_u32(m);
                }
            }
            // Recorded inside the solver before the first bias pass.
            DeterminismStage::PostWarmStart => return,
            DeterminismStage::PostIntegration => {
                for (idx, b) in self.bodies.iter().enumerate() {
                    if self.body_slots.get(idx).is_some_and(|slot| slot.is_alive()) {
                        h.push_u32(idx as u32);
                        if Pos::DOUBLE {
                            let _ = h.push_dvec2(self.bodies.position(idx));
                        }
                        let _ = h.push_vec2(b.transform.p);
                        let _ = h.push_rot2(b.transform.q);
                        let _ = h.push_vec2(b.lin_vel);
                        let _ = h.push_f32(b.ang_vel);
                    }
                }
            }
            DeterminismStage::PostSleepAndEvents => {
                if Pos::DOUBLE {
                    let _ = h.push_dvec2(self.origin.to_dvec2());
                }
                let _ = self.hash_state(&mut h, DigestMode::ExactInternal);
                digest::hash_events(&mut h, &self.events);
            }
        }
        self.last_log.record(step_num, stage, h.finalize());
    }
}

// Compute the body-origin displacement before adding it to a potentially large f32 position.
pub(super) fn commit_motion(
    b: &mut BodyData2d,
    delta: Vec2,
    rotation: Rot2,
    history: Option<&mut precision::PoseHistory2d>,
    origin: DVec2,
) -> bool {
    let old_q = b.transform.q;
    let q = if rotation.cos != 1.0 || rotation.sin != 0.0 {
        (rotation * old_q).normalize()
    } else {
        old_q
    };
    let arm = q.rotate(b.local_center);
    let (p, center, update) = if let Some(h) = history {
        let displacement = delta + (old_q.rotate(b.local_center) - arm);
        // Integrate both components with their own residual, including motion
        // smaller than one ulp of the current world coordinate.
        let next = h.current.shifted(-DVec2::from(displacement));
        let p = next.local(origin);
        let center = p + arm;
        (p, center, Some((&mut h.current, next)))
    } else {
        let center = b.world_center + delta;
        (center - arm, center, None)
    };
    if !p.is_finite() || !center.is_finite() || !q.is_finite() {
        return false;
    }
    if let Some((position, next)) = update {
        *position = next;
    }
    b.transform = Transform2 {
        p: Vec2::new(canonicalize_zero_f32(p.x), canonicalize_zero_f32(p.y)),
        q,
    };
    b.world_center = center;
    true
}

pub(super) fn emit_pending_end(pending: &mut PendingEndEvents, c: &ContactRecord2d) {
    if c.is_sensor {
        let (sens_s, vis_s, sens_b, vis_b) = if c.sensor_is_b {
            (c.shape_b, c.shape_a, c.body_b, c.body_a)
        } else {
            (c.shape_a, c.shape_b, c.body_a, c.body_b)
        };
        pending.push_sensor_exit(sens_s, vis_s, sens_b, vis_b);
    } else {
        pending.push_contact_end(c.shape_a, c.shape_b, c.body_a, c.body_b);
    }
}

fn emit_transition(events: &mut StepEvents, c: &ContactRecord2d, entered: bool) {
    if c.is_sensor {
        let (sens_s, vis_s, sens_b, vis_b) = if c.sensor_is_b {
            (c.shape_b, c.shape_a, c.body_b, c.body_a)
        } else {
            (c.shape_a, c.shape_b, c.body_a, c.body_b)
        };
        events.sensors.push(SensorEvent {
            sensor_shape: sens_s,
            visitor_shape: vis_s,
            sensor_body: sens_b,
            visitor_body: vis_b,
            entered,
        });
    } else {
        events.contacts.push(ContactEvent {
            shape_a: c.shape_a,
            shape_b: c.shape_b,
            body_a: c.body_a,
            body_b: c.body_b,
            kind: if entered {
                ContactEventKind::Begin
            } else {
                ContactEventKind::End
            },
        });
    }
}

#[test]
fn reused_motion_output_drops_kinematic_holes_and_skips_sleep_classification() {
    let mut w = World2d::try_with_config(
        Vec2::ZERO,
        SolverConfig {
            enable_sleeping: true,
            ..Default::default()
        },
    )
    .unwrap();
    let mut desc = BodyDesc2d::dynamic_at(Vec2::ZERO);
    desc.enable_sleep = false;
    let a = w.create_body(desc).unwrap();
    let b = w.create_body(desc).unwrap();
    let dt = 1. / 60.;
    w.step(dt).unwrap();
    assert_eq!(w.moved_bodies().len(), 2);
    w.destroy_body(b).unwrap();
    w.create_body(BodyDesc2d::kinematic_at(Vec2::Y)).unwrap();
    w.step(dt).unwrap();
    w.sleep_flags.clear();
    w.step(dt).unwrap();
    assert!(w.sleep_flags.is_empty());
    assert_eq!(w.moved_bodies().len(), 1);
    assert_eq!(w.moved_bodies()[0].body_id, a);
    w.set_body_can_sleep(a, true).unwrap();
    w.step(dt).unwrap();
    assert!(!w.sleep_flags.is_empty());
}
