//! 2D body creation, destruction, kinematic/dynamic state updates, waking, and origin rebasing.

use super::*;

pub(super) fn validate_rot2(q: Rot2) -> Result<Rot2, PhysicsError> {
    if !q.is_finite() {
        return Err(PhysicsError::NonFinite);
    }
    if q.dot(q) <= 1.0e-12 {
        return Err(PhysicsError::InvalidParameter);
    }
    Ok(q.normalize())
}
impl<Pos: WorldPos2> storage::World2d<Pos> {
    pub(super) fn mark_static_changed(&mut self, idx: usize) {
        if !self.changed_statics.contains(&idx) {
            self.changed_statics.push(idx);
        }
    }

    pub(super) fn validate_body_pose(
        &self,
        idx: usize,
        p: Vec2,
        q: Rot2,
    ) -> Result<(), PhysicsError> {
        self.validate_pose_bounds(idx, p, q, None, false)
    }

    pub(super) fn validate_pose_bounds(
        &self,
        idx: usize,
        p: Vec2,
        q: Rot2,
        precise_position: Option<(precision::WidePosition2d, DVec2)>,
        allow_high_word_collapse: bool,
    ) -> Result<(), PhysicsError> {
        if !p.is_finite() || !q.is_finite() {
            return Err(PhysicsError::NonFinite);
        }
        let frame = precision::FixtureFrame {
            body: Transform2 { p, q },
            precise: precise_position,
        };
        let mut link = self.bodies[idx].first_shape;
        while let Some(s) = self.shapes.get(link as usize) {
            link = s.next_body_shape;
            if !s.alive {
                continue;
            }
            let tf = frame.compose(s.local_transform);
            let a = s.shape.compute_aabb(tf);
            if !tf.p.is_finite() || !a.min.is_finite() || !a.max.is_finite() {
                return Err(PhysicsError::NonFinite);
            }
            // Axis-aligned segments legitimately have zero width on one axis.
            let segment = matches!(
                s.shape.primitive(),
                Shape2d::Segment(_) | Shape2d::ChainSegment(_)
            );
            let valid = |min: DVec2, max: DVec2| {
                min.x <= max.x
                    && min.y <= max.y
                    && min != max
                    && (segment || (min.x < max.x && min.y < max.y))
            };
            if !valid(a.min.into(), a.max.into()) {
                if precise_position.is_none() {
                    return Err(PhysicsError::NonFinite);
                }
                // The absolute high word may erase the entire fixture extent.
                // Validate in the fixture frame and require finite outward bounds.
                let position = frame.position(s.local_transform.p);
                let relative = s.shape.compute_aabb(Transform2 {
                    p: Vec2::ZERO,
                    q: tf.q,
                });
                if !relative.min.is_finite()
                    || !relative.max.is_finite()
                    || position.x.abs() >= f64::from(f32::MAX)
                    || position.y.abs() >= f64::from(f32::MAX)
                    || if allow_high_word_collapse {
                        !valid(relative.min.into(), relative.max.into())
                    } else {
                        !valid(position.offset(relative.min), position.offset(relative.max))
                    }
                {
                    return Err(PhysicsError::NonFinite);
                }
            }
        }
        Ok(())
    }

    /// Creates a rigid body, validating all finite transform and velocity fields.
    pub(super) fn local_create_body(&mut self, desc: BodyDesc2d) -> Result<BodyId, PhysicsError> {
        let rot = Self::validate_body_desc(&desc)?;
        if self.limits.is_some_and(|l| self.body_count() >= l.0) {
            return Err(PhysicsError::CapacityExceeded);
        }
        if self.body_ids.next_slot() >= baryx_core::MAX_DENSE_SLOTS {
            return Err(PhysicsError::CapacityExceeded);
        }
        let len = self.body_ids.next_slot() + 1;
        self.body_slots.try_resize_default(len)?;
        self.body_user_data.try_resize_default(len)?;
        let (index, generation) = self.body_ids.try_alloc()?;
        let id = BodyId::from_raw(index, generation);
        let (body, flags) = Self::prepare_body(desc, rot);
        self.insert_prepared_body(id, desc, body, flags);
        Ok(id)
    }

    pub(super) fn prepare_body(desc: BodyDesc2d, rot: Rot2) -> (BodyData2d, u32) {
        let mut flags = 0u32;
        if desc.enable_sleep {
            flags |= body_flags::ENABLE_SLEEP;
        }
        let fixed = desc.fixed_rotation || desc.locked_axes.contains(LockedAxes2d::LOCK_ROT);
        let linear_locks = desc.locked_axes & LockedAxes2d::TRANSLATION_LOCKED;
        if fixed {
            flags |= body_flags::FIXED_ROTATION;
        }
        if desc.is_bullet {
            flags |= body_flags::IS_BULLET;
        }

        let tf = Transform2 {
            p: desc.position,
            q: rot,
        };
        let is_dyn = desc.body_type == BodyType::Dynamic;
        let body = BodyData2d {
            transform: tf,
            prev_transform: tf,
            lin_vel: if desc.start_asleep || desc.body_type == BodyType::Static {
                Vec2::ZERO
            } else {
                linear_locks.mask(desc.linear_velocity.flush_subnormal())
            },
            ang_vel: if desc.start_asleep || desc.body_type == BodyType::Static || fixed {
                0.0
            } else {
                flush_subnormal_f32(desc.angular_velocity)
            },
            world_center: desc.position,
            linear_locks,
            mass: if is_dyn { 1.0 } else { 0.0 },
            inv_mass: if is_dyn { 1.0 } else { 0.0 },
            inertia: if is_dyn && !fixed { 1.0 } else { 0.0 },
            inv_inertia: if is_dyn && !fixed { 1.0 } else { 0.0 },
            linear_damping: flush_subnormal_f32(desc.linear_damping),
            angular_damping: flush_subnormal_f32(desc.angular_damping),
            gravity_scale: flush_subnormal_f32(desc.gravity_scale),
            velocity_limits: (
                flush_subnormal_f32(desc.max_linear_velocity),
                flush_subnormal_f32(desc.max_angular_velocity),
            ),
            extra_substeps: desc.extra_substeps,
            extra_solver_iterations: desc.extra_solver_iterations,
            awake: desc.body_type != BodyType::Static,
            ..BodyData2d::default()
        };

        (body, flags)
    }

    pub(super) fn insert_prepared_body(
        &mut self,
        id: BodyId,
        desc: BodyDesc2d,
        body: BodyData2d,
        flags: u32,
    ) {
        let index = id.index;
        let idx = index as usize;
        if self.bodies.len() <= idx {
            self.removals.invalidate();
        }

        if let Some(slot) = self.body_slots.get_mut_pooled(idx, &mut self.slot_pool) {
            *slot = BodySlot::default();
            slot.set_body_type(desc.body_type);
            slot.set_flags(flags);
            slot.set_locked_axes(baryx_core::solver_sets::LockedAxes3d(body.linear_locks.0));
            slot.set_alive(true);
        }
        if let Some(data) = self.body_user_data.get_mut_pooled(idx, &mut self.user_pool) {
            *data = desc.user_data;
        }

        self.bodies.assign(idx, body, desc.body_type);
        if body.disabled {
            return;
        }
        if desc.start_asleep {
            let b = &mut self.bodies[idx];
            b.awake = false;
            b.sleep_next = index;
            b.island_root = index;
            self.bodies.park(idx);
            self.unstepped_start_asleep.push(index);
            self.sleeping_bvh_dirty = true;
        } else if desc.body_type != BodyType::Static {
            if self.active.last().is_some_and(|&last| last > idx) {
                self.awake_bvh_dirty = true;
            }
            self.push_active(idx);
        }
    }

    /// Destroys a body together with its attached shapes and connected joints.
    /// Active contact ends and sensor exits are delivered by the next step, with their
    /// original handles even if the slots have since been reused.
    pub fn destroy_body(&mut self, body_id: BodyId) -> Result<(), PhysicsError> {
        if !self.body_ids.is_valid(body_id.index, body_id.generation) {
            return Err(PhysicsError::InvalidHandle);
        }
        let b_idx = body_id.index as usize;
        self.pending_sleep.retain(|&key| key != body_id);
        self.wake_body_footprint_sleepers(b_idx);
        self.unstepped_start_asleep
            .retain(|&idx| idx != body_id.index);
        self.wake_body_internal(b_idx);
        self.remove_body_edges(b_idx);
        self.joints_dirty = true;
        let was_static = self
            .body_slots
            .get(b_idx)
            .is_some_and(|s| s.body_type() == BodyType::Static);

        if was_static {
            self.changed_statics.retain(|&i| i != b_idx);
        }
        self.passages.retain(|p| {
            p.body != body_id && self.shapes[p.surface.index as usize].body_id != body_id
        });
        self.latches.retain(|l| {
            self.shapes[l.a.index as usize].body_id != body_id
                && self.shapes[l.b.index as usize].body_id != body_id
        });
        self.ignored.retire(body_id);
        if !self.compounds.0.is_empty() {
            Arc::make_mut(&mut self.compounds).retire(body_id);
        }
        self.custom.remove_body(body_id);
        self.cancel_target(body_id);
        Arc::make_mut(&mut self.shape_revision);
        // Detach owned shapes in O(k) via intrusive per-body shape list.
        let mut s_cursor = self.bodies[b_idx].first_shape;
        while s_cursor != u32::MAX {
            let s_idx = s_cursor as usize;
            let next = self.shapes[s_idx].next_body_shape;
            if self.shapes[s_idx].alive {
                self.sensor_count -= usize::from(self.shapes[s_idx].is_sensor);
                self.hooked_shape_count -= u32::from(self.shapes[s_idx].enable_contact_hooks);
                self.one_way_count -= usize::from(self.shapes[s_idx].one_way.is_some());
                self.shapes[s_idx] = ShapeRecord2d::default();
                self.stage_shape(s_cursor);
                if let Some(gen_val) = self.shape_ids.generation_of(s_cursor) {
                    self.shape_ids.free(s_cursor, gen_val);
                }
            }
            s_cursor = next;
        }
        if let Some(slot) = self.body_slots.get_mut_pooled(b_idx, &mut self.slot_pool) {
            slot.set_alive(false);
            slot.set_locked_axes(Default::default());
            slot.shape_count = 0;
        }
        self.bodies.remove(b_idx);

        self.body_ids.free(body_id.index, body_id.generation);
        if was_static {
            self.static_bvh_dirty = true;
        } else {
            self.awake_bvh_dirty = true;
        }
        Ok(())
    }

    /// Pose relative to the solver origin, for validating local fixture bounds.
    #[inline]
    pub fn body_local_transform(&self, body_id: BodyId) -> Option<Transform2> {
        if !self.body_ids.is_valid(body_id.index, body_id.generation) {
            return None;
        }
        Some(self.bodies[body_id.index as usize].transform)
    }

    /// Reads `(linear_velocity, angular_velocity)` of `body_id`.
    #[inline]
    pub fn body_velocity(&self, body_id: BodyId) -> Option<(Vec2, f32)> {
        if !self.body_ids.is_valid(body_id.index, body_id.generation) {
            return None;
        }
        let b = &self.bodies[body_id.index as usize];
        Some((b.lin_vel, b.ang_vel))
    }

    /// Returns `true` if `body_id` is currently awake.
    #[inline]
    pub fn is_body_awake(&self, body_id: BodyId) -> Option<bool> {
        if !self.body_ids.is_valid(body_id.index, body_id.generation) {
            return None;
        }
        Some(self.bodies[body_id.index as usize].awake)
    }

    /// Apply an authoritative pose, preserving contact history on ordinary motion.
    pub(super) fn local_sync_body_transform(
        &mut self,
        body_id: BodyId,
        transform: Transform2,
        absolute: Option<DVec2>,
        teleported: bool,
    ) -> Result<(), PhysicsError> {
        if !self.body_ids.is_valid(body_id.index, body_id.generation) {
            return Err(PhysicsError::InvalidHandle);
        }
        if self.bodies[body_id.index as usize].quarantined {
            return Err(PhysicsError::InvalidParameter);
        }
        if !transform.p.is_finite() || !transform.q.is_finite() {
            return Err(PhysicsError::NonFinite);
        }
        let idx = body_id.index as usize;
        let tf = Transform2 {
            p: transform.p,
            // A position-only update or teleport notification must leave rotation bits intact.
            q: if transform.q == self.bodies[idx].transform.q {
                self.bodies[idx].transform.q
            } else {
                validate_rot2(transform.q)?
            },
        };
        self.validate_pose_bounds(
            idx,
            tf.p,
            tf.q,
            absolute.map(|p| (p.into(), self.local_origin())),
            false,
        )?;
        let center = tf.p + tf.q.rotate(self.bodies[idx].local_center);
        if !center.is_finite() {
            return Err(PhysicsError::NonFinite);
        }
        self.wake_body_footprint_sleepers(idx);
        if let Some(p) = absolute {
            self.bodies.set_position(idx, p);
        }
        let b = &mut self.bodies[idx];
        b.transform = tf;
        b.world_center = center;
        b.teleported |= teleported;
        let disabled = b.disabled;
        self.cancel_target(body_id);
        if !disabled {
            self.wake_body_internal(idx);
            self.wake_contact_neighbors(body_id);
            self.wake_joint_neighbors(body_id);
            self.stage_body(idx);
            if self
                .body_slots
                .get(idx)
                .is_some_and(|s| s.body_type() == BodyType::Static)
            {
                self.mark_static_changed(idx);
                self.static_bvh_dirty = true;
            } else {
                self.awake_bvh_dirty = true;
            }
        }
        Ok(())
    }

    /// Sets linear and angular velocities of a dynamic or kinematic body.
    pub fn set_body_velocity(
        &mut self,
        body_id: BodyId,
        linear: Vec2,
        angular: f32,
    ) -> Result<(), PhysicsError> {
        if !self.body_ids.is_valid(body_id.index, body_id.generation) {
            return Err(PhysicsError::InvalidHandle);
        }
        if !linear.is_finite() || !angular.is_finite() {
            return Err(PhysicsError::NonFinite);
        }
        let idx = body_id.index as usize;
        let slot = self.body_slots.get(idx).copied().unwrap_or_default();
        if slot.body_type() == BodyType::Static
            || self.bodies[idx].disabled
            || self.bodies[idx].quarantined
        {
            return Err(PhysicsError::InvalidParameter);
        }
        let b = &mut self.bodies[idx];
        (b.lin_vel, b.ang_vel) =
            b.constrained_velocity(slot.body_type(), slot.flags(), linear, angular);
        self.wake_body_internal(idx);
        Ok(())
    }

    /// Applies a continuous force (Newtons) to `body_id`'s center of mass for the next step.
    pub fn apply_force(&mut self, body_id: BodyId, force: Vec2) -> Result<(), PhysicsError> {
        let idx = self.dynamic_index(body_id)?;
        if !force.is_finite() {
            return Err(PhysicsError::NonFinite);
        }
        {
            if self.bodies[idx].inv_mass == 0.0 {
                return Ok(());
            }
            let next = self.bodies[idx].force + force;
            if !next.is_finite() {
                return Err(PhysicsError::NonFinite);
            }
            self.bodies[idx].force = next.flush_subnormal();
            self.wake_body_internal(idx);
        }
        Ok(())
    }

    /// Applies an instantaneous linear impulse (N*s) at `body_id`'s center of mass.
    pub fn apply_impulse(&mut self, body_id: BodyId, impulse: Vec2) -> Result<(), PhysicsError> {
        let idx = self.dynamic_index(body_id)?;
        if !impulse.is_finite() {
            return Err(PhysicsError::NonFinite);
        }
        {
            let inv_m = self.bodies[idx].inv_mass;
            if inv_m == 0.0 {
                return Ok(());
            }
            let next =
                self.bodies[idx].lin_vel + self.bodies[idx].linear_locks.mask(impulse) * inv_m;
            if !next.is_finite() {
                return Err(PhysicsError::NonFinite);
            }
            self.bodies[idx].lin_vel = next.flush_subnormal();
            self.wake_body_internal(idx);
        }
        Ok(())
    }

    // Validate local publications before changing poses.
    pub(super) fn rebase_publications(
        &mut self,
        frame_delta: precision::WidePosition2d,
        world_delta: DVec2,
        moved: impl Fn(
            &[BodyMoveRecord2d<Pos::Transform>],
            &[[DVec2; 2]],
            usize,
            &BodyMoveRecord2d,
        ) -> (Vec2, Vec2),
    ) -> Result<(), PhysicsError> {
        let delta = frame_delta.local(DVec2::ZERO);
        // A manifold belongs to its impact pose, which may precede both final
        // body transforms. Carry the projection remainder with the publication.
        let project = |c: &ContactRecord2d, i: usize| {
            let p = c.manifold.points[i].point;
            #[cfg(feature = "f64-world")]
            if Pos::DOUBLE {
                // Keep the subtraction residual of the two origins as well as the
                // original f32 projection error. Neither is an independent motion.
                let next = precision::WidePosition2d {
                    hi: p.into(),
                    lo: c.point_error[i],
                }
                .shifted(frame_delta.hi)
                .shifted(frame_delta.lo);
                let local = next.local(DVec2::ZERO);
                return (local, next.relative(DVec2::from(local).into()));
            }
            (p - delta, DVec2::ZERO)
        };
        if self
            .contacts
            .iter()
            .chain(&self.sleeping_contacts)
            .any(|c| (0..c.manifold.points().len()).any(|i| !project(c, i).0.is_finite()))
            || self.moved_bodies.iter().enumerate().any(|(i, m)| {
                let (prev, next) = moved(&self.moves, &self.move_errors, i, m);
                !prev.is_finite() || !next.is_finite()
            })
        {
            return Err(PhysicsError::NonFinite);
        }
        if world_delta != DVec2::ZERO {
            self.custom.shift_origin(world_delta)?;
        }
        for c in self.contacts.iter_mut().chain(&mut self.sleeping_contacts) {
            for i in 0..c.manifold.points().len() {
                let (point, _error) = project(c, i);
                c.manifold.points[i].point = point;
                #[cfg(feature = "f64-world")]
                {
                    c.point_error[i] = _error;
                }
            }
        }
        for (i, m) in self.moved_bodies.iter_mut().enumerate() {
            (m.prev_pose.p, m.pose.p) = moved(&self.moves, &self.move_errors, i, m);
        }
        Ok(())
    }

    /// Shifts body transforms and synchronizes query BVHs.
    ///
    /// # Errors
    ///
    /// Returns [`PhysicsError::NonFinite`] if `delta` or any shifted body, target, contact, or
    /// move coordinate overflows single precision.
    pub(super) fn shift_local(&mut self, delta: Vec2) -> Result<(), PhysicsError> {
        if !delta.is_finite() {
            return Err(PhysicsError::NonFinite);
        }
        // Pre-validate finiteness so an extreme shift never leaves half-shifted NaN/Inf state.
        if self.targets.iter().any(|t| {
            let p = t.local.p - delta;
            !p.is_finite()
                || !(p - (self.bodies[t.id.index as usize].transform.p - delta)).is_finite()
        }) {
            return Err(PhysicsError::NonFinite);
        }
        for idx in 0..self.bodies.len() {
            if self.body_slots.get(idx).is_some_and(|s| s.is_alive()) {
                let b = &self.bodies[idx];
                if !b.quarantined {
                    self.validate_body_pose(idx, b.transform.p - delta, b.transform.q)?;
                }
                if !(b.transform.p - delta).is_finite()
                    || !(b.prev_transform.p - delta).is_finite()
                    || !(b.world_center - delta).is_finite()
                {
                    return Err(PhysicsError::NonFinite);
                }
            }
        }
        self.rebase_publications(
            DVec2::from(delta).into(),
            DVec2::from(delta),
            |_, _, _, m| (m.prev_pose.p - delta, m.pose.p - delta),
        )?;
        for idx in 0..self.bodies.len() {
            if self.body_slots.get(idx).is_some_and(|s| s.is_alive()) {
                let b = &mut self.bodies[idx];
                b.transform.p -= delta;
                b.prev_transform.p -= delta;
                b.world_center -= delta;
            }
        }
        for t in &mut self.targets {
            t.local.p -= delta;
            t.world = DVec2::ZERO.offset(t.local.p);
            t.displacement = t.local.p - self.bodies[t.id.index as usize].transform.p;
        }
        self.static_bvh_dirty = true;
        self.sleeping_bvh_dirty = true;
        self.awake_bvh_dirty = true;
        self.refresh_all_proxies();
        self.sync_queries()?;
        Ok(())
    }

    pub(super) fn has_sleeping_dynamic_shape(&self) -> bool {
        self.sleeping_bvh.active_count() > 0
    }

    pub(super) fn wake_sleepers(&mut self, gravity_only: bool) {
        for idx in 0..self.bodies.len() {
            let b = &self.bodies[idx];
            if (!gravity_only && !b.awake) || (gravity_only && b.gravity_scale != 0.0) {
                self.wake_body_internal(idx);
            }
        }
    }

    pub(super) fn wake_body_internal(&mut self, idx: usize) {
        if let Some(slot) = self.body_slots.get(idx)
            && slot.is_alive()
            && slot.body_type() != BodyType::Static
            && !self.bodies[idx].quarantined
            && !self.bodies[idx].disabled
        {
            if !self.bodies[idx].awake {
                // A circular list lets any member wake its entire parked component.
                self.pending_contact_wake = true;
                self.bodies.wake(idx);
                let mut member = idx;
                loop {
                    let body = &mut self.bodies[member];
                    if self.undo.recording {
                        self.undo.bodies.push((member, *body));
                    }
                    body.woke_up = true;
                    body.awake = true;
                    body.reset_sleep();
                    let next = core::mem::replace(&mut body.sleep_next, u32::MAX);
                    if !self.unstepped_start_asleep.is_empty() {
                        self.unstepped_start_asleep.retain(|&u| u != member as u32);
                    }
                    self.push_active(member);
                    self.stage_body(member);
                    member = next as usize;
                    if member == idx {
                        break;
                    }
                }
                self.sleeping_bvh_dirty = true;
                self.awake_bvh_dirty = true;
                self.joints_dirty = true;
            }
            self.bodies[idx].reset_sleep();
        }
    }
}
impl BodyData2d {
    pub(super) fn constrained_velocity(
        &self,
        kind: BodyType,
        flags: u32,
        linear: Vec2,
        angular: f32,
    ) -> (Vec2, f32) {
        let dynamic = kind == BodyType::Dynamic;
        let v = if dynamic && self.inv_mass == 0.0 {
            Vec2::ZERO
        } else {
            self.linear_locks.mask(linear.flush_subnormal())
        };
        let w = if flags & body_flags::FIXED_ROTATION != 0 || (dynamic && self.inv_inertia == 0.0) {
            0.0
        } else {
            flush_subnormal_f32(angular)
        };
        (v, w)
    }
}

impl<Pos: WorldPos2> storage::World2d<Pos> {
    pub(super) fn validate_body_desc(desc: &BodyDesc2d) -> Result<Rot2, PhysicsError> {
        if !desc.position.is_finite()
            || !desc.rotation.is_finite()
            || !desc.linear_velocity.is_finite()
            || !desc.angular_velocity.is_finite()
            || !desc.linear_damping.is_finite()
            || !desc.angular_damping.is_finite()
            || !desc.gravity_scale.is_finite()
            || !desc.max_linear_velocity.is_finite()
            || !desc.max_angular_velocity.is_finite()
        {
            return Err(PhysicsError::NonFinite);
        }
        if desc.locked_axes.0 > LockedAxes2d::ALL_LOCKED.0
            || (desc.start_asleep && (desc.body_type != BodyType::Dynamic || !desc.enable_sleep))
            || desc.max_linear_velocity < 0.0
            || desc.max_angular_velocity < 0.0
            || desc.extra_substeps > 64
            || desc.extra_solver_iterations > 64
            || desc.linear_damping < 0.0
            || desc.angular_damping < 0.0
        {
            return Err(PhysicsError::InvalidParameter);
        }

        validate_rot2(desc.rotation)
    }
}
