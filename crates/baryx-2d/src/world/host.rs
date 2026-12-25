use super::*;
impl World2d {
    /// Suppress contacts and sweeps for two distinct bodies until removal or destruction.
    pub fn ignore_body_pair(&mut self, a: BodyId, b: BodyId) -> Result<(), PhysicsError> {
        self.edit_pair(a, b, true)
    }
    /// Allow the pair again, subject to other filters and joint exclusions.
    pub fn remove_ignored_body_pair(&mut self, a: BodyId, b: BodyId) -> Result<(), PhysicsError> {
        self.edit_pair(a, b, false)
    }
    /// Test a persistent exclusion in either order.
    pub fn is_body_pair_ignored(&self, a: BodyId, b: BodyId) -> bool {
        self.ignored.contains(a, b)
    }
    fn edit_pair(&mut self, a: BodyId, b: BodyId, value: bool) -> Result<(), PhysicsError> {
        if a == b {
            return Err(PhysicsError::InvalidParameter);
        }
        let i = self.body_index(a)?;
        let j = self.body_index(b)?;
        if self.is_body_pair_ignored(a, b) != value {
            self.wake_body_internal(i);
            self.wake_body_internal(j);
            self.pairs_dirty = true;
            self.ignored.set(a, b, value);
        }
        Ok(())
    }
}

type Res<T = ()> = Result<T, PhysicsError>;
impl World2d {
    fn body_index(&self, id: BodyId) -> Res<usize> {
        self.body_ids
            .is_valid(id.index, id.generation)
            .then_some(id.index as usize)
            .ok_or(PhysicsError::InvalidHandle)
    }
    fn dynamic_index(&self, id: BodyId) -> Res<usize> {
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
        self.step(dt, &baryx_core::scheduler::InlineScheduler)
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
        let b = self.bodies[i];
        let r = world_point - b.world_center;
        let w = b.ang_vel + (r.x * impulse.y - r.y * impulse.x) * b.inv_inertia;
        let v = b.lin_vel + impulse * b.inv_mass;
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
        let _ = self.body_index(id)?;
        self.wake_contact_neighbors(id);
        self.wake_joint_neighbors(id);
        Ok(())
    }
    fn change_flag(&mut self, id: BodyId, flag: u32, enabled: bool) -> Res {
        let i = self.dynamic_index(id)?;
        let slot = self
            .body_slots
            .get_mut(i)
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
    fn reset_constraints(&mut self, id: BodyId) {
        for j in &mut self.joints {
            if j.alive && (j.desc.body_a == id || j.desc.body_b == id) {
                *j = JointRecord2d {
                    alive: true,
                    desc: j.desc,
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
        b.mass = mass;
        b.inv_mass = 1. / mass;
        b.local_center = center;
        b.world_center = p;
        b.lin_vel = v.flush_subnormal();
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
        b.sleep_time = 0.;
        b.island_root = u32::MAX;
        b.force = Vec2::ZERO;
        b.torque = 0.;
        if b.awake {
            self.active.push(i);
        } else if ty == BodyType::Static {
            b.lin_vel = Vec2::ZERO;
            b.ang_vel = 0.;
            if enabled {
                self.changed_statics.push(i);
            }
        }
        self.bodies[i] = b;
        self.body_slots
            .get_mut(i)
            .ok_or(PhysicsError::InvalidHandle)?
            .set_body_type(ty);
        self.reset_constraints(id);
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
            let sa = &shapes[c.shape_a.index as usize];
            let sb = &shapes[c.shape_b.index as usize];
            if !sa.alive || !sb.alive {
                if c.touching {
                    emit_pending_end(pending, c);
                }
                any_retired = true;
                return false;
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
                if c.touching {
                    emit_pending_end(pending, c);
                }
                any_retired = true;
                return false;
            }
            for pt in m.points_mut() {
                pt.local_anchor_a =
                    sa.local_transform.p + sa.local_transform.q.rotate(pt.local_anchor_a);
                pt.local_anchor_b =
                    sb.local_transform.p + sb.local_transform.q.rotate(pt.local_anchor_b);
            }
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
        if !self.bodies[i].awake {
            return Ok(());
        }
        self.resume_contacts();
        // Retire or refresh any stale contact on `id` invalidated by a preceding
        // `set_body_transform` BEFORE building islands so teleported bodies never drag
        // former neighbors to sleep or strand touching contacts in `sleeping_contacts` (`LC-09`).
        self.reconcile_teleported_contacts(|c, bodies| {
            (c.body_a == id || c.body_b == id)
                && (bodies[c.body_a.index as usize].teleported
                    || bodies[c.body_b.index as usize].teleported)
        });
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
        for c in self.contacts.iter().filter(|c| c.touching && !c.is_sensor) {
            graph.union_dynamic(c.body_a.index, c.body_b.index);
        }
        if self.extensions.has_blocks() {
            let indices: Vec<_> = (0..self.bodies.len() as u32).collect();
            self.extensions
                .connect(&mut graph, &self.body_slots, &self.bodies, &indices);
        }
        graph.finalize(true);
        let root = graph.island_root(id.index);
        if root == u32::MAX || graph.is_island_awake(id.index) {
            return Err(PhysicsError::InvalidParameter);
        }
        let mut next = root;
        for &k in &self.active {
            if graph.island_root(k as u32) != root {
                continue;
            }
            let b = &mut self.bodies[k];
            b.awake = false;
            b.island_root = root;
            b.lin_vel = Vec2::ZERO;
            b.ang_vel = 0.;
            b.force = Vec2::ZERO;
            b.torque = 0.;
            b.sleep_time = 0.;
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
            cur = self.bodies[cur].sleep_next as usize;
            if cur == root as usize || cur >= self.bodies.len() {
                break;
            }
        }
        self.sleeping_bvh_dirty = true;
        self.awake_bvh_dirty = true;
        self.joints_dirty = true;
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
            .map(|j| &j.desc)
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
        j.desc = d;
        if motor {
            j.motor_impulse = 0.;
        }
        if limits {
            j.limit_impulse = 0.;
        }
        if motor && limits {
            j.linear_impulse = Vec2::ZERO;
            j.angular_impulse = 0.;
        }
        if limits && matches!(j.desc.kind, JointKind2d::Distance { .. }) {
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
        for list in [&mut self.contacts, &mut self.sleeping_contacts] {
            for c in list.iter_mut() {
                if !c.retired && (c.shape_a == id || c.shape_b == id) {
                    let sa = &self.shapes[c.shape_a.index as usize];
                    let sb = &self.shapes[c.shape_b.index as usize];
                    let mixed = SolverContact2d::mixed(sa, sb);
                    c.friction = mixed.friction;
                    c.restitution = mixed.restitution;
                    c.rolling_resistance =
                        ContactRecord2d::mix_rolling(sa.rolling_resistance, sb.rolling_resistance);
                    c.tangent_speed = mixed.tangent_velocity;
                }
            }
        }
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
    /// Toggle endpoint collision suppression on a live joint without destroying or recreating it.
    pub fn set_joint_collide_connected(&mut self, id: JointId, collide_connected: bool) -> Res {
        let old = *self.joint_desc(id).ok_or(PhysicsError::InvalidHandle)?;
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
    /// Set a hinge or slider motor. Pass None to disable it.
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
    /// Update distance bounds or optional hinge/slider limits. Equal distance bounds set a rest length.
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
