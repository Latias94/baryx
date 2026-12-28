use super::*;
/// Persistent solver impulses for a 2D joint.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct JointWarmStart2d {
    /// Linear impulse.
    pub linear: Vec2,
    /// Angular impulse.
    pub angular: f32,
    /// Motor impulse.
    pub motor: f32,
    /// Limit impulse.
    pub limit: f32,
    /// Spring impulse.
    pub spring: f32,
    /// Last substep duration.
    pub last_h: f32,
}
impl World2d {
    /// Seconds accumulated towards sleep for a live body.
    pub fn body_sleep_time(&self, id: BodyId) -> Option<f32> {
        Some(self.bodies[self.body_index(id).ok()?].sleep_time)
    }
    /// Pose before the last integration.
    pub fn body_prev_transform(&self, id: BodyId) -> Option<Transform2> {
        Some(self.bodies[self.body_index(id).ok()?].prev_transform)
    }
    /// Cached impulses and previous substep duration.
    pub fn joint_warm_start(&self, id: JointId) -> Option<JointWarmStart2d> {
        if !self.joint_ids.is_valid(id.index, id.generation) {
            return None;
        }
        let j = self.joints.get(id.index as usize)?;
        Some(JointWarmStart2d {
            linear: j.linear_impulse,
            angular: j.angular_impulse,
            motor: j.motor_impulse,
            limit: j.limit_impulse,
            spring: j.spring_impulse,
            last_h: j.last_h,
        })
    }
    /// Stored contact hook latch, or zero if unset.
    pub fn one_way_latch(&self, a: ShapeId, b: ShapeId) -> u64 {
        u64::from(hooks::latch_value(&self.latches, a.min(b), a.max(b)))
    }

    /// Suppress contacts and sweeps for two distinct bodies until removal or destruction.
    pub fn ignore_body_pair(&mut self, a: BodyId, b: BodyId) -> Result<(), PhysicsError> {
        self.edit_pair(a, b, 0, true)
    }
    /// Allow the pair again, subject to other filters and joint exclusions.
    pub fn remove_ignored_body_pair(&mut self, a: BodyId, b: BodyId) -> Result<(), PhysicsError> {
        self.edit_pair(a, b, 0, false)
    }
    /// Test a persistent exclusion in either order.
    pub fn is_body_pair_ignored(&self, a: BodyId, b: BodyId) -> bool {
        self.ignored.contains(a, b)
    }
    /// Add an idempotent exclusion in layer 0 (host) or 1..=63 (independent sources).
    pub fn ignore_pair_in_layer(
        &mut self,
        a: BodyId,
        b: BodyId,
        layer: u8,
    ) -> Result<(), PhysicsError> {
        self.edit_pair(a, b, layer, true)
    }
    /// Release only this source's exclusion, retaining all other layers.
    pub fn unignore_pair_in_layer(
        &mut self,
        a: BodyId,
        b: BodyId,
        layer: u8,
    ) -> Result<(), PhysicsError> {
        self.edit_pair(a, b, layer, false)
    }
    fn edit_pair(
        &mut self,
        a: BodyId,
        b: BodyId,
        layer: u8,
        value: bool,
    ) -> Result<(), PhysicsError> {
        if a == b {
            return Err(PhysicsError::InvalidParameter);
        }
        let i = self.body_index(a)?;
        let j = self.body_index(b)?;
        let bit = 1u64
            .checked_shl(layer.into())
            .ok_or(PhysicsError::InvalidParameter)?;
        let old = self.ignored.mask(a, b);
        let new = if value { old | bit } else { old & !bit };
        if (old == 0) != (new == 0) {
            self.wake_body_internal(i);
            self.wake_body_internal(j);
        }
        self.ignored.set_mask(a, b, new);
        Ok(())
    }
}

type Res<T = ()> = Result<T, PhysicsError>;
impl World2d {
    /// Generation-checked owner lookup in constant time.
    pub fn shape_owner(&self, id: ShapeId) -> Option<BodyId> {
        if !self.shape_ids.is_valid(id.index, id.generation) {
            return None;
        }
        Some(self.shapes.get(id.index as usize)?.body_id)
    }
    /// Replace the linear velocity while retaining angular velocity.
    pub fn set_body_linear_velocity(&mut self, id: BodyId, v: Vec2) -> Res {
        let (_, w) = self.body_velocity(id).ok_or(PhysicsError::InvalidHandle)?;
        self.set_body_velocity(id, v, w)
    }
    /// Replace the angular velocity while retaining linear velocity.
    pub fn set_body_angular_velocity(&mut self, id: BodyId, w: f32) -> Res {
        let (v, _) = self.body_velocity(id).ok_or(PhysicsError::InvalidHandle)?;
        self.set_body_velocity(id, v, w)
    }
    /// Additional speed limits in m/s and rad/s. Both default to f32::MAX.
    pub fn body_velocity_limits(&self, id: BodyId) -> Option<(f32, f32)> {
        Some(self.bodies[self.body_index(id).ok()?].velocity_limits)
    }
    /// Set finite nonnegative speed limits on a dynamic body.
    pub fn set_body_velocity_limits(&mut self, id: BodyId, linear: f32, angular: f32) -> Res {
        if !linear.is_finite() || !angular.is_finite() {
            return Err(PhysicsError::NonFinite);
        }
        if linear < 0. || angular < 0. {
            return Err(PhysicsError::InvalidParameter);
        }
        let i = self.dynamic_index(id)?;
        if self.bodies[i].disabled {
            return Err(PhysicsError::InvalidParameter);
        }
        self.wake_body_internal(i);
        self.bodies[i].velocity_limits =
            (flush_subnormal_f32(linear), flush_subnormal_f32(angular));
        Ok(())
    }
    /// World-space translation and rotation locks, including fixed rotation.
    pub fn body_locked_axes(&self, id: BodyId) -> Option<LockedAxes2d> {
        let i = self.body_index(id).ok()?;
        let mut locks = self.bodies[i].linear_locks;
        if self.body_slots.get(i)?.flags() & body_flags::FIXED_ROTATION != 0 {
            locks |= LockedAxes2d::LOCK_ROT;
        }
        Some(locks)
    }
    /// Change mobility in place, retaining attached fixtures, joints and contact witnesses.
    pub fn set_body_locked_axes(&mut self, id: BodyId, locks: LockedAxes2d) -> Res {
        if locks.0 > LockedAxes2d::ALL_LOCKED.0 {
            return Err(PhysicsError::InvalidParameter);
        }
        let old = self
            .body_locked_axes(id)
            .ok_or(PhysicsError::InvalidHandle)?;
        let i = id.index as usize;
        let b = &self.bodies[i];
        if b.quarantined {
            return Err(PhysicsError::NonFinite);
        }
        if locks == old {
            return Ok(());
        }
        let fixed = locks.contains(LockedAxes2d::LOCK_ROT);
        let mut inertia = b.inertia;
        let mut inv = b.inv_inertia;
        if fixed {
            inv = 0.;
        } else if old.contains(LockedAxes2d::LOCK_ROT) && b.inv_mass > 0. {
            // Frozen fixed-rotation bodies may omit their physical inertia.
            if inertia == 0. {
                inertia = 1.;
                if let Some(head) = self.shapes.get(b.first_shape as usize) {
                    let mut rebuilt = *b;
                    self.compute_mass(&mut rebuilt, head, true, false)?;
                    if rebuilt.mass > 0. {
                        inertia = rebuilt.inertia;
                    }
                }
            }
            inv = 1. / inertia;
            if !inv.is_finite() {
                return Err(PhysicsError::NonFinite);
            }
        }
        let linear = locks & LockedAxes2d::TRANSLATION_LOCKED;
        let slot = self
            .body_slots
            .get_mut_pooled(i, &mut self.slot_pool)
            .ok_or(PhysicsError::InvalidHandle)?;
        slot.set_locked_axes(baryx_core::solver_sets::LockedAxes3d(linear.0));
        slot.set_flags(
            (slot.flags() & !body_flags::FIXED_ROTATION)
                | if fixed { body_flags::FIXED_ROTATION } else { 0 },
        );
        let b = &mut self.bodies[i];
        b.linear_locks = linear;
        b.lin_vel = linear.mask(b.lin_vel);
        b.inertia = inertia;
        b.inv_inertia = inv;
        if fixed {
            b.ang_vel = 0.;
        }
        self.cancel_target(id);
        self.wake_body_internal(i);
        self.wake_contact_neighbors(id);
        self.wake_joint_neighbors(id);
        self.reset_constraints(id);
        self.joints_dirty = true;
        Ok(())
    }
    fn body_index(&self, id: BodyId) -> Res<usize> {
        self.body_ids
            .is_valid(id.index, id.generation)
            .then_some(id.index as usize)
            .ok_or(PhysicsError::InvalidHandle)
    }
    pub(super) fn dynamic_index(&self, id: BodyId) -> Res<usize> {
        let i = self.body_index(id)?;
        if self.bodies[i].quarantined
            || self
                .body_slots
                .get(i)
                .is_none_or(|s| s.body_type() != BodyType::Dynamic)
        {
            return Err(PhysicsError::InvalidParameter);
        }
        Ok(i)
    }
    /// Advance on the calling thread.
    pub fn step_default(&mut self, dt: f32) -> Res {
        self.step(dt)
    }
    /// Advance one fixed tick on the calling thread.
    pub fn step(&mut self, dt: f32) -> Result<(), PhysicsError> {
        self.step_with_scheduler(dt, &baryx_core::scheduler::InlineScheduler)
    }
    /// Host metadata for a live body.
    pub fn body_user_data(&self, id: BodyId) -> Option<u64> {
        self.body_user_data.get(self.body_index(id).ok()?).copied()
    }
    /// Copy the current fixture descriptor, excluding derived broadphase data.
    pub fn shape(&self, id: ShapeId) -> Option<ShapeDesc2d> {
        if !self.shape_ids.is_valid(id.index, id.generation) {
            return None;
        }
        let s = self.shapes.get(id.index as usize)?;
        Some(ShapeDesc2d {
            shape: s.shape.clone(),
            material: s.material,
            local_transform: s.local_transform,
            density: s.density,
            friction: s.friction,
            restitution: s.restitution,
            friction_combine_rule: Some(s.friction_combine_rule),
            restitution_combine_rule: Some(s.restitution_combine_rule),
            rolling_resistance: s.rolling_resistance,
            tangent_speed: s.tangent_speed,
            filter: s.filter,
            is_sensor: s.is_sensor,
            enable_hit_events: s.enable_hit_events,
            user_data: s.user_data,
        })
    }
    /// Apply a world impulse and its angular moment about the current mass center.
    pub fn apply_impulse_at_point(&mut self, id: BodyId, impulse: Vec2, world_point: Vec2) -> Res {
        let i = self.dynamic_index(id)?;
        self.apply_impulse_with_arm(id, impulse, world_point - self.bodies[i].world_center)
    }
    pub(super) fn apply_impulse_with_arm(&mut self, id: BodyId, impulse: Vec2, r: Vec2) -> Res {
        let b = self.bodies[id.index as usize];
        let w = b.ang_vel + (r.x * impulse.y - r.y * impulse.x) * b.inv_inertia;
        let v = b.lin_vel + b.linear_locks.mask(impulse) * b.inv_mass;
        if !v.is_finite() || !w.is_finite() {
            return Err(PhysicsError::NonFinite);
        }
        self.set_body_velocity(id, v, w)
    }
    /// Apply a continuous scalar torque (N*m) for the next step.
    pub fn apply_torque(&mut self, id: BodyId, torque: f32) -> Res {
        if !torque.is_finite() {
            return Err(PhysicsError::NonFinite);
        }
        let i = self.dynamic_index(id)?;
        if self.bodies[i].inv_inertia == 0.0 {
            return Ok(());
        }
        let next = self.bodies[i].torque + torque;
        if !next.is_finite() {
            return Err(PhysicsError::NonFinite);
        }
        self.bodies[i].torque = flush_subnormal_f32(next);
        self.wake_body_internal(i);
        Ok(())
    }
    /// Apply an instantaneous angular impulse (N*m*s).
    pub fn apply_angular_impulse(&mut self, id: BodyId, impulse: f32) -> Res {
        if !impulse.is_finite() {
            return Err(PhysicsError::NonFinite);
        }
        let i = self.dynamic_index(id)?;
        let inv_i = self.bodies[i].inv_inertia;
        if inv_i == 0.0 {
            return Ok(());
        }
        let next = self.bodies[i].ang_vel + impulse * inv_i;
        if !next.is_finite() {
            return Err(PhysicsError::NonFinite);
        }
        self.bodies[i].ang_vel = flush_subnormal_f32(next);
        self.wake_body_internal(i);
        Ok(())
    }
    /// Wake a live body (and its sleeping island, if any).
    pub fn wake_body(&mut self, id: BodyId) -> Res {
        let i = self.body_index(id)?;
        self.wake_body_internal(i);
        Ok(())
    }
    /// Wake every sleeping body currently touching or jointed to `id`
    /// (for example, after dynamically changing a filter or hook predicate).
    pub fn wake_touching(&mut self, id: BodyId) -> Res {
        let i = self.body_index(id)?;
        self.wake_body_footprint_sleepers(i);
        self.wake_contact_neighbors(id);
        self.wake_joint_neighbors(id);
        Ok(())
    }
    fn change_flag(&mut self, id: BodyId, flag: u32, enabled: bool) -> Res {
        let i = self.dynamic_index(id)?;
        let slot = self
            .body_slots
            .get_mut_pooled(i, &mut self.slot_pool)
            .ok_or(PhysicsError::InvalidHandle)?;
        slot.set_flags(if enabled {
            slot.flags() | flag
        } else {
            slot.flags() & !flag
        });
        self.wake_body_internal(i);
        Ok(())
    }
    /// Allow or prevent automatic sleep, waking the island.
    pub fn set_body_can_sleep(&mut self, id: BodyId, enabled: bool) -> Res {
        self.change_flag(id, body_flags::ENABLE_SLEEP, enabled)
    }
    /// Toggle continuous bullet sweeps.
    pub fn set_body_bullet(&mut self, id: BodyId, enabled: bool) -> Res {
        self.change_flag(id, body_flags::IS_BULLET, enabled)
    }
    /// Set nonnegative linear and angular damping rates in inverse seconds.
    pub fn set_body_damping(&mut self, id: BodyId, linear: f32, angular: f32) -> Res {
        let i = self.dynamic_index(id)?;
        if !linear.is_finite() || !angular.is_finite() {
            return Err(PhysicsError::NonFinite);
        }
        if linear < 0. || angular < 0. {
            return Err(PhysicsError::InvalidParameter);
        }
        self.wake_body_internal(i);
        self.bodies[i].linear_damping = flush_subnormal_f32(linear);
        self.bodies[i].angular_damping = flush_subnormal_f32(angular);
        Ok(())
    }
    /// Set a finite multiplier for world gravity.
    pub fn set_body_gravity_scale(&mut self, id: BodyId, scale: f32) -> Res {
        let i = self.dynamic_index(id)?;
        if !scale.is_finite() {
            return Err(PhysicsError::NonFinite);
        }
        self.wake_body_internal(i);
        self.bodies[i].gravity_scale = flush_subnormal_f32(scale);
        Ok(())
    }
    pub(super) fn reset_constraints(&mut self, id: BodyId) {
        for j in &mut self.joints {
            if j.alive && (j.desc.body_a == id || j.desc.body_b == id) {
                *j = JointRecord2d {
                    alive: true,
                    desc: j.desc,
                    spring: j.spring,
                    ..Default::default()
                };
            }
        }
        for c in self.contacts.iter_mut().chain(&mut self.sleeping_contacts) {
            if c.body_a == id || c.body_b == id {
                for p in c.manifold.points_mut() {
                    p.normal_impulse = 0.;
                    p.tangent_impulse = 0.;
                }
                c.manifold.rolling_impulse = 0.;
            }
        }
    }
    /// Override mass, local center and central inertia until the next fixture mass rebuild.
    pub fn set_body_mass_properties(
        &mut self,
        id: BodyId,
        mass: f32,
        center: Vec2,
        inertia: f32,
    ) -> Res {
        let i = self.dynamic_index(id)?;
        if !center.is_finite() || !mass.is_finite() || !inertia.is_finite() {
            return Err(PhysicsError::NonFinite);
        }
        if mass <= 0. || inertia <= 0. || !(1. / mass).is_finite() || !(1. / inertia).is_finite() {
            return Err(PhysicsError::InvalidParameter);
        }
        let b = self.bodies[i];
        let p = b.transform.p + b.transform.q.rotate(center);
        let r = b.transform.q.rotate(center - b.local_center);
        let v = b.lin_vel + Vec2::new(-r.y, r.x) * b.ang_vel;
        if !p.is_finite() || !v.is_finite() {
            return Err(PhysicsError::NonFinite);
        }
        self.wake_body_internal(i);
        self.reset_constraints(id);
        let b = &mut self.bodies[i];
        if let Some(slot) = self.body_slots.get_mut_pooled(i, &mut self.slot_pool) {
            slot.set_flags(slot.flags() | body_flags::MASS_OVERRIDE);
        }
        b.mass = mass;
        b.inv_mass = 1. / mass;
        b.local_center = center;
        b.world_center = p;
        b.lin_vel = b.linear_locks.mask(v.flush_subnormal());
        b.inertia = inertia;
        b.inv_inertia = if self
            .body_slots
            .get(i)
            .is_some_and(|s| s.flags() & body_flags::FIXED_ROTATION != 0)
        {
            0.
        } else {
            1. / inertia
        };
        let b_copy = *b;
        self.bodies[i].max_extent = self.compute_body_max_extent(&b_copy);
        Ok(())
    }
    fn update_membership(&mut self, id: BodyId, ty: BodyType, enabled: bool) -> Res {
        let i = self.body_index(id)?;
        let old = self
            .body_slots
            .get(i)
            .ok_or(PhysicsError::InvalidHandle)?
            .body_type();
        let mut b = self.bodies[i];
        if b.quarantined {
            return Err(PhysicsError::NonFinite);
        }
        if ty == old && enabled != b.disabled {
            return Ok(());
        }
        if ty != old {
            b.mass = 0.;
            b.inv_mass = 0.;
            b.inertia = 0.;
            b.inv_inertia = 0.;
            b.local_center = Vec2::ZERO;
            b.world_center = b.transform.p;
            if ty == BodyType::Dynamic {
                if let Some(head) = self.shapes.get(b.first_shape as usize) {
                    if core::iter::successors(Some(head), |s| {
                        self.shapes.get(s.next_body_shape as usize)
                    })
                    .any(|s| {
                        matches!(
                            s.shape.primitive(),
                            Shape2d::Segment(_) | Shape2d::ChainSegment(_)
                        )
                    }) {
                        return Err(PhysicsError::DegenerateShape);
                    }
                    if core::iter::successors(Some(head), |s| {
                        self.shapes.get(s.next_body_shape as usize)
                    })
                    .any(|s| s.one_way.is_some())
                    {
                        return Err(PhysicsError::InvalidParameter);
                    }
                    self.recompute_body_mass(&mut b, head, true)?;
                } else {
                    b.mass = 1.;
                    b.inv_mass = 1.;
                    if self
                        .body_slots
                        .get(i)
                        .is_some_and(|s| s.flags() & body_flags::FIXED_ROTATION == 0)
                    {
                        b.inertia = 1.;
                        b.inv_inertia = 1.;
                    }
                }
            }
            b.max_extent = self.compute_body_max_extent(&b);
        }
        self.wake_body_footprint_sleepers(i);
        self.wake_body_internal(i);
        self.wake_contact_neighbors(id);
        self.wake_joint_neighbors(id);
        self.unstepped_start_asleep.retain(|&idx| idx != id.index);
        self.resume_contacts();
        for c in self.contacts.iter_mut().chain(&mut self.sleeping_contacts) {
            if !c.retired && (c.body_a == id || c.body_b == id) {
                if c.touching {
                    emit_pending_end(&mut self.pending_lifecycle_events, c);
                }
                c.retired = true;
                self.removals.retired = true;
            }
        }
        self.compact_contacts();
        self.pending_lifecycle_events.sort_canonical();
        self.cancel_target(id);
        self.active.retain(|&j| j != i);
        self.changed_statics.retain(|&j| j != i);
        b.disabled = !enabled;
        b.awake = enabled && ty != BodyType::Static;
        b.sleep_next = u32::MAX;
        b.reset_sleep();
        b.island_root = u32::MAX;
        b.force = Vec2::ZERO;
        b.torque = 0.;
        if b.awake {
            self.active.push(i);
        } else if ty == BodyType::Static {
            b.velocity_limits = BodyData2d::UNLIMITED;
            b.lin_vel = Vec2::ZERO;
            b.ang_vel = 0.;
            if enabled {
                self.mark_static_changed(i);
            }
        }
        self.bodies[i] = b;
        self.body_slots
            .get_mut_pooled(i, &mut self.slot_pool)
            .ok_or(PhysicsError::InvalidHandle)?
            .set_body_type(ty);
        self.reset_constraints(id);
        self.publish_body(i);
        self.static_bvh_dirty = true;
        self.sleeping_bvh_dirty = true;
        self.awake_bvh_dirty = true;
        self.joints_dirty = true;
        Ok(())
    }
    /// Change mobility and rebuild mass from fixtures on entry to dynamic mode.
    pub fn set_body_type(&mut self, id: BodyId, ty: BodyType) -> Res {
        let i = self.body_index(id)?;
        self.update_membership(id, ty, !self.bodies[i].disabled)
    }
    /// Remove or restore a body in simulation and queries without changing its handles.
    pub fn set_body_enabled(&mut self, id: BodyId, enabled: bool) -> Res {
        let i = self.body_index(id)?;
        let ty = self
            .body_slots
            .get(i)
            .ok_or(PhysicsError::InvalidHandle)?
            .body_type();
        self.update_membership(id, ty, enabled)
    }
    fn teleported_manifold(
        c: &ContactRecord2d,
        bodies: &[BodyData2d],
        shapes: &[ShapeRecord2d],
        linear_slop: f32,
    ) -> Option<baryx_geom2d::Manifold2d> {
        let sa = &shapes[c.shape_a.index as usize];
        let sb = &shapes[c.shape_b.index as usize];
        if !sa.alive || !sb.alive {
            return None;
        }
        let tf_a = compose_transform_2d(
            bodies[c.body_a.index as usize].transform,
            sa.local_transform,
        );
        let tf_b = compose_transform_2d(
            bodies[c.body_b.index as usize].transform,
            sb.local_transform,
        );
        let slop = if c.is_sensor { 0.0 } else { linear_slop };
        let mut m = boxes::collide(&sa.shape, tf_a, &sb.shape, tf_b, slop);
        if m.point_count == 0 {
            return None;
        }
        for pt in m.points_mut() {
            pt.local_anchor_a =
                sa.local_transform.p + sa.local_transform.q.rotate(pt.local_anchor_a);
            pt.local_anchor_b =
                sb.local_transform.p + sb.local_transform.q.rotate(pt.local_anchor_b);
        }
        Some(m)
    }
    fn reconcile_teleported_contacts(
        &mut self,
        mut predicate: impl FnMut(&ContactRecord2d, &[BodyData2d]) -> bool,
    ) {
        let mut any_retired = false;
        let bodies = &self.bodies;
        let shapes = &self.shapes;
        let linear_slop = self.config.linear_slop;
        let pending = &mut self.pending_lifecycle_events;
        self.contacts.retain_mut(|c| {
            if c.retired || !predicate(c, bodies) {
                return true;
            }
            let Some(m) = Self::teleported_manifold(c, bodies, shapes, linear_slop) else {
                if c.touching {
                    emit_pending_end(pending, c);
                }
                any_retired = true;
                return false;
            };
            c.manifold = m;
            true
        });
        if any_retired {
            self.removals.invalidate();
            self.pending_lifecycle_events.sort_canonical();
        }
    }

    /// Park the connected dynamic component, or wake its circular sleep list.
    pub fn set_body_sleeping(&mut self, id: BodyId, sleeping: bool) -> Res {
        let i = self.dynamic_index(id)?;
        if self.bodies[i].disabled {
            return Err(PhysicsError::InvalidParameter);
        }
        if !sleeping {
            self.wake_body_internal(i);
            return Ok(());
        }
        if self
            .body_slots
            .get(i)
            .is_none_or(|s| s.flags() & body_flags::ENABLE_SLEEP == 0)
        {
            return Err(PhysicsError::InvalidParameter);
        }
        if !self.bodies[i].awake {
            return Ok(());
        }
        let teleported = |c: &ContactRecord2d, bodies: &[BodyData2d]| {
            (c.body_a == id || c.body_b == id)
                && (bodies[c.body_a.index as usize].teleported
                    || bodies[c.body_b.index as usize].teleported)
        };
        // Build from live edges as joints may have changed since the last solver pass.
        // Use body indices here so no stale dense solver indices can enter a manual edit.
        let mut graph = IslandTracker::new();
        graph.try_begin_frame(self.bodies.len())?;
        for &k in &self.active {
            if let Some(slot) = self.body_slots.get(k)
                && slot.body_type() == BodyType::Dynamic
            {
                graph.try_register_dynamic(
                    k as u32,
                    true,
                    slot.flags() & body_flags::ENABLE_SLEEP != 0,
                )?;
            }
        }
        for j in self.joints.iter().filter(|j| j.alive) {
            graph.union_dynamic(j.desc.body_a.index, j.desc.body_b.index);
        }
        // Preview the live edges without migrating contacts or publishing End events.
        for c in self.contacts.iter().chain(&self.sleeping_contacts) {
            if c.retired || !c.touching || c.is_sensor {
                continue;
            }
            if teleported(c, &self.bodies)
                && Self::teleported_manifold(c, &self.bodies, &self.shapes, self.config.linear_slop)
                    .is_none()
            {
                continue;
            }
            graph.union_dynamic(c.body_a.index, c.body_b.index);
        }
        if !self.custom.is_empty() {
            let indices: Vec<_> = (0..self.bodies.len() as u32).collect();
            self.custom.connect(
                &mut graph,
                &self.body_ids,
                &self.body_slots,
                &self.bodies,
                &indices,
            );
        }
        graph.finalize(true);
        let root = graph.island_root(id.index);
        if root == u32::MAX || graph.is_island_awake(id.index) {
            return Err(PhysicsError::InvalidParameter);
        }
        self.resume_contacts();
        self.reconcile_teleported_contacts(teleported);
        let mut next = root;
        for &k in &self.active {
            if graph.island_root(k as u32) != root {
                continue;
            }
            let b = &mut self.bodies[k];
            b.awake = false;
            b.woke_up = false;
            b.island_root = root;
            b.lin_vel = Vec2::ZERO;
            b.ang_vel = 0.;
            b.force = Vec2::ZERO;
            b.torque = 0.;
            b.reset_sleep();
            if k as u32 != root {
                b.sleep_next = next;
                next = k as u32;
            }
            self.unstepped_start_asleep.retain(|&idx| idx != k as u32);
        }
        self.bodies[root as usize].sleep_next = next;
        self.active.retain(|&k| self.bodies[k].awake);
        // Also retire stale teleported contacts on any other island member about to be parked.
        self.reconcile_teleported_contacts(|c, bodies| {
            let a = &bodies[c.body_a.index as usize];
            let b = &bodies[c.body_b.index as usize];
            !a.awake && !b.awake && (a.teleported || b.teleported)
        });
        // Clear teleported flag on the newly parked island so stale flags do not linger.
        let mut cur = root as usize;
        loop {
            self.bodies[cur].teleported = false;
            self.stage_body(cur);
            cur = self.bodies[cur].sleep_next as usize;
            if cur == root as usize || cur >= self.bodies.len() {
                break;
            }
        }
        self.sleeping_bvh_dirty = true;
        self.awake_bvh_dirty = true;
        self.joints_dirty = true;
        self.publish_edits();
        self.park_contacts();
        Ok(())
    }
}

/// A hinge or slider velocity target and its effort budget.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct JointDrive2d {
    /// Angular speed in rad/s or linear speed in m/s.
    pub speed: f32,
    /// Maximum torque or force.
    pub max_effort: f32,
}
impl World2d {
    /// Borrow the live joint descriptor without waking either endpoint.
    pub fn joint_desc(&self, id: JointId) -> Option<&JointDesc2d> {
        self.breakable_joint_desc(id).map(|d| &d.joint)
    }
    /// Borrow the live descriptor including its optional reaction limits.
    pub fn breakable_joint_desc(&self, id: JointId) -> Option<&BreakableJointDesc2d> {
        if !self.joint_ids.is_valid(id.index, id.generation) {
            return None;
        }
        self.joints
            .get(id.index as usize)
            .filter(|j| j.alive)
            .map(|j| &j.desc.descriptor)
    }
    /// Return the force and torque limits, or None for a stale handle.
    pub fn joint_break_limits(&self, id: JointId) -> Option<(Option<f32>, Option<f32>)> {
        self.breakable_joint_desc(id)
            .map(|d| (d.break_force, d.break_torque))
    }
    fn edit_joint(
        &mut self,
        id: JointId,
        d: BreakableJointDesc2d,
        motor: bool,
        limits: bool,
    ) -> Res {
        let old = self.joint_desc(id).ok_or(PhysicsError::InvalidHandle)?;
        if !d.hertz.is_finite() || !d.damping_ratio.is_finite() {
            return Err(PhysicsError::NonFinite);
        }
        if old.body_a != d.body_a
            || old.body_b != d.body_b
            || old.collide_connected != d.collide_connected
            || core::mem::discriminant(&old.kind) != core::mem::discriminant(&d.kind)
            || d.hertz < 0.
            || d.damping_ratio < 0.
        {
            return Err(PhysicsError::InvalidParameter);
        }
        d.validate_limits()?;
        validate_joint_kind(&d.kind)?;
        let j = &mut self.joints[id.index as usize];
        j.desc.descriptor = d;
        if motor {
            j.motor_impulse = 0.;
        }
        if limits {
            j.limit_impulse = 0.;
        }
        if motor && limits {
            j.linear_impulse = Vec2::ZERO;
            j.angular_impulse = 0.;
            j.spring_impulse = 0.;
        }
        if limits && matches!(j.desc.kind, JointKind2d::Distance { .. }) {
            j.spring_impulse = 0.;
            j.linear_impulse = Vec2::ZERO;
        }
        self.wake_body_internal(d.body_a.index as usize);
        self.wake_body_internal(d.body_b.index as usize);
        self.joints_dirty = true;
        Ok(())
    }
    /// Update friction, restitution, rolling resistance, and conveyor tangent speed in place
    /// without retiring existing contacts or resetting warm-start impulses.
    pub fn set_shape_material(
        &mut self,
        id: ShapeId,
        friction: f32,
        restitution: f32,
        rolling_resistance: f32,
        tangent_speed: f32,
    ) -> Res {
        if !self.shape_ids.is_valid(id.index, id.generation) {
            return Err(PhysicsError::InvalidHandle);
        }
        let i = id.index as usize;
        if !self.shapes.get(i).is_some_and(|s| s.alive) {
            return Err(PhysicsError::InvalidHandle);
        }
        if !friction.is_finite()
            || !restitution.is_finite()
            || !rolling_resistance.is_finite()
            || !tangent_speed.is_finite()
        {
            return Err(PhysicsError::NonFinite);
        }
        if friction < 0.0 || !(0.0..=1.0).contains(&restitution) || rolling_resistance < 0.0 {
            return Err(PhysicsError::InvalidParameter);
        }
        let owner = self.shapes[i].body_id;
        let bi = owner.index as usize;
        if self.bodies[bi].quarantined {
            return Err(PhysicsError::NonFinite);
        }
        let body_type = self
            .body_slots
            .get(bi)
            .ok_or(PhysicsError::InvalidHandle)?
            .body_type();
        self.shapes[i].friction = friction;
        self.shapes[i].restitution = restitution;
        self.shapes[i].rolling_resistance = rolling_resistance;
        self.shapes[i].tangent_speed = tangent_speed;
        Arc::make_mut(&mut self.shape_revision);
        self.refresh_shape_contacts(id);
        if self.shapes[i].is_sensor {
            return Ok(());
        }
        self.wake_shape_footprint(id.index);
        if body_type == BodyType::Static {
            self.wake_shape_contact_neighbors(id);
        } else {
            self.wake_body_internal(bi);
            self.wake_contact_neighbors(owner);
            self.wake_joint_neighbors(owner);
        }
        self.resume_contacts();
        Ok(())
    }

    fn refresh_shape_contacts(&mut self, id: ShapeId) {
        for i in 0..self.contacts.len() {
            let c = self.contacts[i];
            if !c.retired && (c.shape_a == id || c.shape_b == id) {
                let sa = &self.shapes[c.shape_a.index as usize];
                let sb = &self.shapes[c.shape_b.index as usize];
                let mixed = self.mix_contact_material(sa, sb);
                let roll =
                    ContactRecord2d::mix_rolling(sa.rolling_resistance, sb.rolling_resistance);
                let dst = &mut self.contacts[i];
                dst.friction = mixed.friction;
                dst.restitution = mixed.restitution;
                dst.rolling_resistance = roll;
                dst.tangent_speed = mixed.tangent_velocity;
            }
        }
        for i in 0..self.sleeping_contacts.len() {
            let c = self.sleeping_contacts[i];
            if !c.retired && (c.shape_a == id || c.shape_b == id) {
                let sa = &self.shapes[c.shape_a.index as usize];
                let sb = &self.shapes[c.shape_b.index as usize];
                let mixed = self.mix_contact_material(sa, sb);
                let roll =
                    ContactRecord2d::mix_rolling(sa.rolling_resistance, sb.rolling_resistance);
                let dst = &mut self.sleeping_contacts[i];
                dst.friction = mixed.friction;
                dst.restitution = mixed.restitution;
                dst.rolling_resistance = roll;
                dst.tangent_speed = mixed.tangent_velocity;
            }
        }
    }

    fn refresh_all_contacts_material(&mut self) {
        for i in 0..self.contacts.len() {
            let c = self.contacts[i];
            if !c.retired {
                let sa = &self.shapes[c.shape_a.index as usize];
                let sb = &self.shapes[c.shape_b.index as usize];
                let mixed = self.mix_contact_material(sa, sb);
                let dst = &mut self.contacts[i];
                dst.friction = mixed.friction;
                dst.restitution = mixed.restitution;
                dst.tangent_speed = mixed.tangent_velocity;
            }
        }
        for i in 0..self.sleeping_contacts.len() {
            let c = self.sleeping_contacts[i];
            if !c.retired {
                let sa = &self.shapes[c.shape_a.index as usize];
                let sb = &self.shapes[c.shape_b.index as usize];
                let mixed = self.mix_contact_material(sa, sb);
                let dst = &mut self.sleeping_contacts[i];
                dst.friction = mixed.friction;
                dst.restitution = mixed.restitution;
                dst.tangent_speed = mixed.tangent_velocity;
            }
        }
    }

    /// Updates per-shape friction and restitution [`baryx_core::CoefficientCombineRule`]s in place
    /// without retiring existing contacts.
    pub fn set_shape_combine_rules(
        &mut self,
        id: ShapeId,
        friction_rule: baryx_core::CoefficientCombineRule,
        restitution_rule: baryx_core::CoefficientCombineRule,
    ) -> Res {
        if !self.shape_ids.is_valid(id.index, id.generation) {
            return Err(PhysicsError::InvalidHandle);
        }
        let i = id.index as usize;
        if !self.shapes.get(i).is_some_and(|s| s.alive) {
            return Err(PhysicsError::InvalidHandle);
        }
        let owner = self.shapes[i].body_id;
        let bi = owner.index as usize;
        if self.bodies[bi].quarantined {
            return Err(PhysicsError::NonFinite);
        }
        let body_type = self
            .body_slots
            .get(bi)
            .ok_or(PhysicsError::InvalidHandle)?
            .body_type();
        self.shapes[i].friction_combine_rule = friction_rule;
        self.shapes[i].restitution_combine_rule = restitution_rule;
        Arc::make_mut(&mut self.shape_revision);
        self.refresh_shape_contacts(id);
        if self.shapes[i].is_sensor {
            return Ok(());
        }
        self.wake_shape_footprint(id.index);
        if body_type == BodyType::Static {
            self.wake_shape_contact_neighbors(id);
        } else {
            self.wake_body_internal(bi);
            self.wake_contact_neighbors(owner);
            self.wake_joint_neighbors(owner);
        }
        self.resume_contacts();
        Ok(())
    }

    /// Returns `(friction_combine_rule, restitution_combine_rule)` for a live shape.
    pub fn shape_combine_rules(
        &self,
        id: ShapeId,
    ) -> Option<(
        baryx_core::CoefficientCombineRule,
        baryx_core::CoefficientCombineRule,
    )> {
        if !self.shape_ids.is_valid(id.index, id.generation) {
            return None;
        }
        let s = self.shapes.get(id.index as usize).filter(|s| s.alive)?;
        Some((s.friction_combine_rule, s.restitution_combine_rule))
    }

    /// Installs or clears a deterministic world-level custom friction combiner callback
    /// `(friction_a, material_a, friction_b, material_b) -> combined_friction`.
    ///
    /// When installed, it overrides per-shape friction combine rules; outputs are sanitized to
    /// finite non-negative values.
    pub fn set_friction_combiner(&mut self, combiner: Option<MaterialCombinerFn>) {
        self.friction_combiner = combiner.map(Combiner2d);
        self.refresh_all_contacts_material();
        self.wake_sleepers(false);
        self.resume_contacts();
    }

    /// Installs or clears a deterministic world-level custom restitution combiner callback
    /// `(restitution_a, material_a, restitution_b, material_b) -> combined_restitution`.
    ///
    /// When installed, it overrides per-shape restitution combine rules; outputs are clamped to
    /// `[0.0, 1.0]`.
    pub fn set_restitution_combiner(&mut self, combiner: Option<MaterialCombinerFn>) {
        self.restitution_combiner = combiner.map(Combiner2d);
        self.refresh_all_contacts_material();
        self.wake_sleepers(false);
        self.resume_contacts();
    }
    /// Toggle endpoint collision suppression on a live joint without destroying or recreating it.
    pub fn set_joint_collide_connected(&mut self, id: JointId, collide_connected: bool) -> Res {
        let old = *self.joint_desc(id).ok_or(PhysicsError::InvalidHandle)?;
        if matches!(old.kind, JointKind2d::Filter) && collide_connected {
            return Err(PhysicsError::InvalidParameter);
        }
        if old.collide_connected == collide_connected {
            return Ok(());
        }
        let ba = old.body_a.index as usize;
        let bb = old.body_b.index as usize;
        self.joints[id.index as usize].desc.collide_connected = collide_connected;
        if collide_connected {
            self.bodies[ba].non_colliding_joint_count =
                self.bodies[ba].non_colliding_joint_count.saturating_sub(1);
            self.bodies[bb].non_colliding_joint_count =
                self.bodies[bb].non_colliding_joint_count.saturating_sub(1);
        } else {
            self.bodies[ba].non_colliding_joint_count += 1;
            self.bodies[bb].non_colliding_joint_count += 1;
        }
        self.joints_dirty = true;
        self.wake_body_internal(ba);
        self.wake_body_internal(bb);
        self.resume_contacts();
        Ok(())
    }
    /// Replace targets, offsets, motor budgets and compliance on an existing joint.
    /// Preserve reaction limits. The kind, endpoints and collision policy must match.
    pub fn set_joint_parameters(&mut self, id: JointId, joint: JointDesc2d) -> Res {
        let old = *self
            .breakable_joint_desc(id)
            .ok_or(PhysicsError::InvalidHandle)?;
        self.set_breakable_joint_parameters(id, BreakableJointDesc2d { joint, ..old })
    }
    /// Replace joint parameters and both optional reaction limits together.
    pub fn set_breakable_joint_parameters(&mut self, id: JointId, d: BreakableJointDesc2d) -> Res {
        self.edit_joint(id, d, true, true)
    }
    /// Update frequency in Hz and dimensionless damping ratio.
    pub fn set_joint_softness(&mut self, id: JointId, hertz: f32, damping_ratio: f32) -> Res {
        let mut d = *self.joint_desc(id).ok_or(PhysicsError::InvalidHandle)?;
        d.hertz = hertz;
        d.damping_ratio = damping_ratio;
        self.set_joint_parameters(id, d)
    }
    /// Configures or clears a unified damped [`crate::joint::JointSpring2d`] on a live
    /// `Revolute`, `Prismatic`, or `Distance` joint without altering its limits or motor.
    pub fn set_joint_spring(
        &mut self,
        id: JointId,
        spring: Option<crate::joint::JointSpring2d>,
    ) -> Res {
        let old = *self.joint_desc(id).ok_or(PhysicsError::InvalidHandle)?;
        let is_distance = match old.kind {
            JointKind2d::Revolute { .. } | JointKind2d::Prismatic { .. } => false,
            JointKind2d::Distance { .. } => true,
            _ => return Err(PhysicsError::InvalidParameter),
        };
        if let Some(sp) = spring {
            sp.validate(is_distance)?;
        }
        let j = &mut self.joints[id.index as usize];
        j.spring = spring;
        j.spring_impulse = 0.0;
        self.wake_body_internal(old.body_a.index as usize);
        self.wake_body_internal(old.body_b.index as usize);
        self.joints_dirty = true;
        Ok(())
    }

    /// Returns the unified [`crate::joint::JointSpring2d`] configured on `id`, if any.
    pub fn joint_spring(&self, id: JointId) -> Option<crate::joint::JointSpring2d> {
        if !self.joint_ids.is_valid(id.index, id.generation) {
            return None;
        }
        self.joints
            .get(id.index as usize)
            .filter(|j| j.alive)
            .and_then(|j| j.spring)
    }

    /// Updates the target angle (rad), translation (m), or length (m) of an active
    /// [`crate::joint::JointSpring2d`] on `id`, preserving its warm-start impulse.
    pub fn set_joint_spring_target(&mut self, id: JointId, target: f32) -> Res {
        let old = *self.joint_desc(id).ok_or(PhysicsError::InvalidHandle)?;
        let is_distance = matches!(old.kind, JointKind2d::Distance { .. });
        let mut sp = self.joints[id.index as usize]
            .spring
            .ok_or(PhysicsError::InvalidParameter)?;
        sp.target = target;
        sp.validate(is_distance)?;
        self.joints[id.index as usize].spring = Some(sp);
        self.wake_body_internal(old.body_a.index as usize);
        self.wake_body_internal(old.body_b.index as usize);
        Ok(())
    }

    /// Updates the optional maximum force/torque cap of an active [`crate::joint::JointSpring2d`].
    pub fn set_joint_spring_limits(&mut self, id: JointId, max_effort: Option<f32>) -> Res {
        let old = *self.joint_desc(id).ok_or(PhysicsError::InvalidHandle)?;
        let is_distance = matches!(old.kind, JointKind2d::Distance { .. });
        let mut sp = self.joints[id.index as usize]
            .spring
            .ok_or(PhysicsError::InvalidParameter)?;
        sp.max_effort = max_effort;
        sp.validate(is_distance)?;
        self.joints[id.index as usize].spring = Some(sp);
        self.wake_body_internal(old.body_a.index as usize);
        self.wake_body_internal(old.body_b.index as usize);
        Ok(())
    }

    /// Set a hinge, slider, or wheel motor. Pass None to disable it.
    pub fn set_joint_drive(&mut self, id: JointId, drive: Option<JointDrive2d>) -> Res {
        let mut d = *self
            .breakable_joint_desc(id)
            .ok_or(PhysicsError::InvalidHandle)?;
        match &mut d.kind {
            JointKind2d::Revolute {
                enable_motor,
                motor_speed,
                max_motor_torque: budget,
                ..
            }
            | JointKind2d::Prismatic {
                enable_motor,
                motor_speed,
                max_motor_force: budget,
                ..
            }
            | JointKind2d::Wheel {
                enable_motor,
                motor_speed,
                max_motor_torque: budget,
                ..
            } => {
                *enable_motor = drive.is_some();
                if let Some(v) = drive {
                    *motor_speed = v.speed;
                    *budget = v.max_effort;
                }
            }
            _ => return Err(PhysicsError::InvalidParameter),
        }
        self.edit_joint(id, d, true, false)
    }
    /// Update distance bounds or optional hinge/slider/wheel limits. Equal distance bounds set a rest length.
    pub fn set_joint_limits(&mut self, id: JointId, limits: Option<(f32, f32)>) -> Res {
        let mut d = *self
            .breakable_joint_desc(id)
            .ok_or(PhysicsError::InvalidHandle)?;
        match &mut d.kind {
            JointKind2d::Revolute {
                enable_limit,
                lower_angle: l,
                upper_angle: u,
                ..
            }
            | JointKind2d::Prismatic {
                enable_limit,
                lower_translation: l,
                upper_translation: u,
                ..
            }
            | JointKind2d::Wheel {
                enable_limit,
                lower_translation: l,
                upper_translation: u,
                ..
            } => {
                *enable_limit = limits.is_some();
                if let Some(pair) = limits {
                    (*l, *u) = pair;
                }
            }
            JointKind2d::Distance {
                length,
                min_length,
                max_length,
                ..
            } => {
                (*min_length, *max_length) = limits.ok_or(PhysicsError::InvalidParameter)?;
                if min_length == max_length {
                    *length = *min_length;
                }
            }
            _ => return Err(PhysicsError::InvalidParameter),
        }
        self.edit_joint(id, d, false, true)
    }
}

/// Cached impulse components of a single two-point contact manifold.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct ContactImpulse2d {
    /// Canonical contact normal.
    pub normal: Vec2,
    /// Solved tick impulse for elastic impacts, otherwise the cached normal load.
    pub load: f32,
    /// Final warm-start impulses in manifold point order, possibly zero after separation.
    pub point_loads: [f32; 2],
    /// Total signed tangential impulse.
    pub friction: f32,
    /// Rolling resistance impulse.
    pub rolling: f32,
}
impl World2d {
    /// Accumulate a force and its moment about the center of mass atomically.
    pub fn apply_force_at_point(&mut self, id: BodyId, force: Vec2, point: Vec2) -> Res {
        let i = self.dynamic_index(id)?;
        self.apply_force_with_arm(i, force, point - self.bodies[i].world_center)
    }
    fn apply_force_with_arm(&mut self, i: usize, force: Vec2, arm: Vec2) -> Res {
        let b = &mut self.bodies[i];
        let next = b.force + force;
        let torque = if b.inv_inertia == 0.0 {
            b.torque
        } else {
            b.torque + arm.perp_dot(force)
        };
        if !arm.is_finite() || !next.is_finite() || !torque.is_finite() {
            return Err(PhysicsError::NonFinite);
        }
        if b.inv_mass != 0.0 {
            b.force = next.flush_subnormal();
            b.torque = flush_subnormal_f32(torque);
            self.wake_body_internal(i);
        }
        Ok(())
    }
    /// Clear pending force and torque without changing velocities.
    pub fn clear_body_forces(&mut self, id: BodyId) -> Res {
        let i = self.body_index(id)?;
        self.bodies[i].force = Vec2::ZERO;
        self.bodies[i].torque = 0.;
        Ok(())
    }
    /// Return the gravity multiplier of a live body.
    pub fn body_gravity_scale(&self, id: BodyId) -> Option<f32> {
        Some(self.bodies[self.body_index(id).ok()?].gravity_scale)
    }
    fn pair_contact(&self, a: ShapeId, b: ShapeId) -> Option<&ContactRecord2d> {
        let key = ContactKey2d::new(a.index, b.index);
        [&self.contacts, &self.sleeping_contacts]
            .into_iter()
            .find_map(|stream| {
                let i = stream.binary_search_by_key(&key, |c| c.key).ok()?;
                let c = &stream[i];
                (!c.retired
                    && !c.is_sensor
                    && c.has_manifold
                    && ((c.shape_a == a && c.shape_b == b) || (c.shape_a == b && c.shape_b == a)))
                    .then_some(c)
            })
    }
    /// Number of cached physical manifolds for this exact pair (zero or one).
    pub fn manifold_count(&self, a: ShapeId, b: ShapeId) -> usize {
        usize::from(self.pair_contact(a, b).is_some())
    }
    /// Inspect cached impulses for a live or sleeping pair. The only valid patch is zero.
    pub fn contact_impulse(
        &self,
        a: ShapeId,
        b: ShapeId,
        patch: usize,
    ) -> Option<ContactImpulse2d> {
        if patch != 0 {
            return None;
        }
        let contact = self.pair_contact(a, b)?;
        let m = &contact.manifold;
        let mut result = ContactImpulse2d {
            normal: m.normal,
            rolling: m.rolling_impulse,
            ..Default::default()
        };
        for (load, p) in result.point_loads.iter_mut().zip(m.points()) {
            *load = p.normal_impulse;
            result.load += p.normal_impulse;
            result.friction += p.tangent_impulse;
        }
        // The last substep may have released an elastic contact. Its warm-start
        // cache then contains no trace of the load reported by the tick's Hit.
        if contact.restitution > 0. && contact.total_normal_impulse > 0. {
            result.load = contact.total_normal_impulse;
        }
        Some(result)
    }
    /// Read a joint's opaque host tag.
    pub fn joint_user_data(&self, id: JointId) -> Option<u64> {
        Some(self.joint_desc(id)?.user_data)
    }
    /// Set a host tag without waking the joint or discarding impulses.
    pub fn set_joint_user_data(&mut self, id: JointId, data: u64) -> Res {
        self.joint_desc(id).ok_or(PhysicsError::InvalidHandle)?;
        self.joints[id.index as usize].desc.user_data = data;
        Ok(())
    }
    /// Clear all impulses on one joint and wake its endpoints.
    pub fn reset_joint_warm_start(&mut self, id: JointId) -> Res {
        self.joint_desc(id).ok_or(PhysicsError::InvalidHandle)?;
        let j = &mut self.joints[id.index as usize];
        let desc = j.desc;
        *j = JointRecord2d {
            alive: true,
            desc,
            spring: j.spring,
            ..Default::default()
        };
        self.wake_body_internal(desc.body_a.index as usize);
        self.wake_body_internal(desc.body_b.index as usize);
        Ok(())
    }
    /// Clone the installed friction callback handle.
    pub fn friction_combiner(&self) -> Option<MaterialCombinerFn> {
        self.friction_combiner.as_ref().map(|c| c.0.clone())
    }
    /// Clone the installed restitution callback handle.
    pub fn restitution_combiner(&self) -> Option<MaterialCombinerFn> {
        self.restitution_combiner.as_ref().map(|c| c.0.clone())
    }
}
#[cfg(feature = "f64-world")]
impl World2dF64 {
    /// See [World2d::shape_owner].
    pub fn shape_owner(&self, id: ShapeId) -> Option<BodyId> {
        self.inner.shape_owner(id)
    }
    /// See [World2d::set_body_linear_velocity].
    pub fn set_body_linear_velocity(&mut self, id: BodyId, v: Vec2) -> Res {
        self.inner.set_body_linear_velocity(id, v)
    }
    /// See [World2d::set_body_angular_velocity].
    pub fn set_body_angular_velocity(&mut self, id: BodyId, w: f32) -> Res {
        self.inner.set_body_angular_velocity(id, w)
    }
    /// See [World2d::body_velocity_limits].
    pub fn body_velocity_limits(&self, id: BodyId) -> Option<(f32, f32)> {
        self.inner.body_velocity_limits(id)
    }
    /// See [World2d::set_body_velocity_limits].
    pub fn set_body_velocity_limits(&mut self, id: BodyId, linear: f32, angular: f32) -> Res {
        self.inner.set_body_velocity_limits(id, linear, angular)
    }
    /// See [World2d::body_locked_axes].
    pub fn body_locked_axes(&self, id: BodyId) -> Option<LockedAxes2d> {
        self.inner.body_locked_axes(id)
    }
    /// See [World2d::set_body_locked_axes].
    pub fn set_body_locked_axes(&mut self, id: BodyId, locks: LockedAxes2d) -> Res {
        self.inner.set_body_locked_axes(id, locks)
    }

    /// Apply a force at an absolute world point.
    pub fn apply_force_at_point(&mut self, id: BodyId, force: Vec2, point: DVec2) -> Res {
        let i = self.inner.dynamic_index(id)?;
        let b = &self.inner.bodies[i];
        let arm = point.sub_to_f32(self.world_positions[i]) - b.transform.q.rotate(b.local_center);
        self.inner.apply_force_with_arm(i, force, arm)
    }
    /// See [World2d::set_shape_local_transform].
    pub fn set_shape_local_transform(&mut self, id: ShapeId, value: Transform2) -> Res {
        self.inner.set_shape_local_transform(id, value)
    }
    /// See [World2d::set_shape_filter].
    pub fn set_shape_filter(
        &mut self,
        id: ShapeId,
        value: baryx_foundation::bvh::CollisionFilter,
    ) -> Res {
        self.inner.set_shape_filter(id, value)
    }
    /// See [World2d::set_shape_sensor].
    pub fn set_shape_sensor(&mut self, id: ShapeId, value: bool) -> Res {
        self.inner.set_shape_sensor(id, value)
    }
    /// See [World2d::set_shape_density].
    pub fn set_shape_density(&mut self, id: ShapeId, value: f32) -> Res {
        self.inner.set_shape_density(id, value)
    }
    /// See [World2d::set_shape_tangent_speed].
    pub fn set_shape_tangent_speed(&mut self, id: ShapeId, value: f32) -> Res {
        self.inner.set_shape_tangent_speed(id, value)
    }
    /// See [World2d::set_joint_user_data].
    pub fn set_joint_user_data(&mut self, id: JointId, value: u64) -> Res {
        self.inner.set_joint_user_data(id, value)
    }
    /// See [World2d::reset_joint_warm_start].
    pub fn reset_joint_warm_start(&mut self, id: JointId) -> Res {
        self.inner.reset_joint_warm_start(id)
    }
    /// See [World2d::clear_body_forces].
    pub fn clear_body_forces(&mut self, id: BodyId) -> Res {
        self.inner.clear_body_forces(id)
    }
}
