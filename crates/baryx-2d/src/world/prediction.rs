//! Sparse one-step kinematic targets and read-only motion queries.
use super::*;
use crate::solver::{integrate_position_2d, integrate_velocity_2d};
type Res<T> = Result<T, PhysicsError>;

// Keep the solver's dense body records unchanged. The sorted list also makes
// snapshot encoding independent of the order in which targets were submitted.
#[derive(Clone, Copy, Debug)]
pub(super) struct KinematicTarget {
    pub id: BodyId,
    pub local: Transform2,
    pub world: DVec2,
    pub error: DVec2,
    // Subtract authoritative positions before narrowing hybrid displacements.
    pub displacement: Vec2,
}
impl KinematicTarget {
    pub(super) fn angle(self, q: Rot2) -> f32 {
        crate::joint::relative_angle(q, self.local.q)
    }

    fn velocity(self, q: Rot2, dt: f32) -> Res<(Vec2, f32)> {
        let v = self.displacement * (1. / dt);
        let w = self.angle(q) * (1. / dt);
        if !v.is_finite() || !w.is_finite() {
            return Err(PhysicsError::NonFinite);
        }
        Ok((v.flush_subnormal(), flush_subnormal_f32(w)))
    }
}
pub(super) fn target_for(targets: &[KinematicTarget], index: usize) -> Option<&KinematicTarget> {
    let i = targets
        .binary_search_by_key(&index, |t| t.id.index as usize)
        .ok()?;
    targets.get(i)
}
impl<Pos: WorldPos2> storage::World2d<Pos> {
    /// Whether the numerical firewall permanently isolated this live body.
    pub fn is_body_quarantined(&self, id: BodyId) -> Option<bool> {
        self.body_ids
            .is_valid(id.index, id.generation)
            .then(|| self.bodies[id.index as usize].quarantined)
    }
    /// Mobility class of a live body.
    pub fn body_type(&self, id: BodyId) -> Option<BodyType> {
        if !self.body_ids.is_valid(id.index, id.generation) {
            return None;
        }
        Some(self.body_slots.get(id.index as usize)?.body_type())
    }
    /// Whether a live body participates in simulation. Sleeping bodies remain enabled.
    pub fn is_body_enabled(&self, id: BodyId) -> Option<bool> {
        self.body_ids.is_valid(id.index, id.generation).then(|| {
            let b = &self.bodies[id.index as usize];
            !b.disabled && !b.quarantined
        })
    }

    fn set_body_target_transform_core(
        &mut self,
        id: BodyId,
        delta_origin: Vec2,
        target_rot: Rot2,
        dt: f32,
    ) -> Res<()> {
        let i = id.index as usize;
        let slot = *self.body_slots.get(i).ok_or(PhysicsError::InvalidHandle)?;
        if slot.body_type() != BodyType::Kinematic
            || self.bodies[i].disabled
            || self.bodies[i].quarantined
        {
            return Err(PhysicsError::InvalidParameter);
        }
        if !delta_origin.is_finite() || !target_rot.is_finite() || !dt.is_finite() {
            return Err(PhysicsError::NonFinite);
        }
        if dt <= 0.0 || !(1.0 / dt).is_finite() || (target_rot.cos == 0.0 && target_rot.sin == 0.0)
        {
            return Err(PhysicsError::InvalidParameter);
        }
        let fixed_rot = (slot.flags() & body_flags::FIXED_ROTATION) != 0;
        let b = self.bodies[i];
        let q_target = if fixed_rot {
            b.transform.q
        } else {
            target_rot.normalize()
        };
        let delta_center =
            delta_origin + (q_target.rotate(b.local_center) - b.transform.q.rotate(b.local_center));
        let inv_dt = 1.0 / dt;
        let lin_vel = b
            .linear_locks
            .mask((delta_center * inv_dt).flush_subnormal());
        // Match the solver's `atan(w * h)` per-substep rotation integration (`integrate_rotation_2d`)
        // by inverting `atan` via `w = tan(delta_theta / substeps) / h` so both `step(dt)` and
        // `predicted_step_pose(id, dt)` reach `target_rot` accurately for any substep count.
        let ang_vel = if fixed_rot {
            0.0
        } else {
            let delta_theta = crate::joint::relative_angle(b.transform.q, q_target);
            let steps = self
                .config
                .substeps
                .saturating_add(self.config.extra_substeps.max(u32::from(b.extra_substeps)))
                .max(1);
            let h = dt / (steps as f32);
            let sub_theta = delta_theta / (steps as f32);
            const MAX_TAN_SUB_ANGLE: f32 = core::f32::consts::FRAC_PI_2 - 1.0e-4;
            let clamped =
                baryx_foundation::math::clamp_f32(sub_theta, -MAX_TAN_SUB_ANGLE, MAX_TAN_SUB_ANGLE);
            let (s, c) = baryx_foundation::math::sin_cos(clamped);
            let dw = if abs_f32(c) > 1.0e-20 {
                s / c
            } else {
                sub_theta
            };
            flush_subnormal_f32(dw / h)
        };
        if !lin_vel.is_finite() || !ang_vel.is_finite() {
            return Err(PhysicsError::NonFinite);
        }
        self.cancel_target(id);
        self.bodies[i].lin_vel = lin_vel;
        self.bodies[i].ang_vel = ang_vel;
        let max_vel = lin_vel.length() + abs_f32(ang_vel) * b.max_extent;
        if max_vel > self.config.sleep_linear_threshold
            || abs_f32(ang_vel) > self.config.sleep_angular_threshold
        {
            self.wake_body_internal(i);
            self.wake_contact_neighbors(id);
            self.wake_joint_neighbors(id);
        }
        Ok(())
    }
    fn queue_target(
        &mut self,
        id: BodyId,
        mut local: Transform2,
        world: precision::WidePosition2d,
        displacement: Vec2,
    ) -> Res<()> {
        let i = id.index as usize;
        let slot = self.body_slots.get(i).ok_or(PhysicsError::InvalidHandle)?;
        if slot.body_type() != BodyType::Kinematic
            || self.bodies[i].disabled
            || self.bodies[i].quarantined
        {
            return Err(PhysicsError::InvalidParameter);
        }
        if !local.p.is_finite() || !local.q.is_finite() || !displacement.is_finite() {
            return Err(PhysicsError::NonFinite);
        }
        if local.q.cos == 0. && local.q.sin == 0. {
            return Err(PhysicsError::InvalidParameter);
        }
        local.q = if slot.flags() & body_flags::FIXED_ROTATION != 0 {
            self.bodies[i].transform.q
        } else {
            local.q.normalize()
        };
        let target = KinematicTarget {
            id,
            local,
            world: world.hi,
            error: world.lo,
            displacement,
        };
        match self.targets.binary_search_by_key(&id.index, |t| t.id.index) {
            Ok(i) => self.targets[i] = target,
            Err(i) => self.targets.insert(i, target),
        }
        Ok(())
    }
    pub(super) fn cancel_target(&mut self, id: BodyId) {
        if let Ok(i) = self.targets.binary_search_by_key(&id.index, |t| t.id.index) {
            self.targets.remove(i);
        }
    }
    pub(super) fn target(&self, id: BodyId) -> Option<&KinematicTarget> {
        target_for(&self.targets, id.index as usize).filter(|t| t.id == id)
    }
    pub(super) fn drive_targets(&mut self, dt: f32) -> Res<()> {
        // Validate all derived speeds before changing the first body.
        for t in &self.targets {
            t.velocity(self.bodies[t.id.index as usize].transform.q, dt)?;
        }
        for t in &self.targets {
            let b = &mut self.bodies[t.id.index as usize];
            (b.lin_vel, b.ang_vel) = t.velocity(b.transform.q, dt)?;
        }
        Ok(())
    }
    /// Predict end-of-step center-of-mass and angular velocity, including gravity
    /// or the drive from a pending target. Sleeping bodies are assumed to stay asleep.
    /// Damping, applied forces, and constraint impulses are excluded.
    pub fn try_predicted_step_velocity(&self, id: BodyId, dt: f32) -> Res<(Vec2, f32)> {
        let _fp_guard = DeterministicFpGuard::enter();
        let state = self.predicted_state(id, dt, false)?.unwrap_or_default();
        Ok((state.lin_vel, state.ang_vel))
    }

    pub(super) fn predicted_state(
        &self,
        id: BodyId,
        dt: f32,
        free: bool,
    ) -> Res<Option<BodyState2d>> {
        let kind = self.body_type(id).ok_or(PhysicsError::InvalidHandle)?;
        if !dt.is_finite() {
            return Err(PhysicsError::NonFinite);
        }
        if dt <= 0. {
            return Err(PhysicsError::InvalidParameter);
        }
        let b = &self.bodies[id.index as usize];
        if b.disabled
            || b.quarantined
            || kind == BodyType::Static
            || (kind == BodyType::Dynamic && !b.awake)
        {
            return Ok(None);
        }
        let mut state = BodyState2d {
            lin_vel: b.lin_vel,
            ang_vel: b.ang_vel,
            ..Default::default()
        };
        if let Some(target) = self.target(id) {
            (state.lin_vel, state.ang_vel) = target.velocity(b.transform.q, dt)?;
            return Ok(Some(state));
        }
        let gravity_only = BodyData2d {
            force: Vec2::ZERO,
            torque: 0.,
            linear_damping: 0.,
            angular_damping: 0.,
            ..*b
        };
        let steps =
            self.config.substeps + self.config.extra_substeps.max(u32::from(b.extra_substeps));
        let h = dt / steps as f32;
        for _ in 0..steps {
            if kind == BodyType::Dynamic {
                integrate_velocity_2d(
                    &mut state,
                    if free { b } else { &gravity_only },
                    self.gravity,
                    h,
                );
            }
            if !integrate_position_2d(&mut state, h).is_finite() {
                return Err(PhysicsError::NonFinite);
            }
        }
        if !state.lin_vel.is_finite() || !state.ang_vel.is_finite() {
            return Err(PhysicsError::NonFinite);
        }
        Ok(Some(state))
    }

    fn predict_transform(&self, id: BodyId, dt: f32) -> Res<Pos::Transform> {
        let _fp_guard = DeterministicFpGuard::enter();
        let state = self.predicted_state(id, dt, false)?;
        let i = id.index as usize;
        let mut b = self.bodies[i];
        let mut history = self.bodies.pose_history(i).copied();
        let Some(state) = state else {
            return Ok(Pos::pose(b.transform, history.as_ref(), false));
        };
        if let Some(target) = self.target(id) {
            if let Some(h) = history.as_mut() {
                h.current = target.world.into();
            }
            return Ok(Pos::pose(target.local, history.as_ref(), false));
        }
        if !commit_motion(
            &mut b,
            state.delta_pos,
            state.delta_rot,
            history.as_mut(),
            self.local_origin(),
        ) {
            return Err(PhysicsError::NonFinite);
        }
        Ok(Pos::pose(b.transform, history.as_ref(), false))
    }
    /// Sets the linear and angular velocities of a kinematic body so it reaches `target` in `dt`
    /// seconds (`Box2D v3` `b2Body_SetTargetTransform`), waking touching or jointed bodies when
    /// the resulting motion exceeds the configured sleep thresholds.
    ///
    /// Unlike [`Self::set_kinematic_target`], this drives the body purely through its velocity and
    /// does not snap its pose at end-of-step; call with the stationary pose to stop smoothly so
    /// resting dynamic riders can fall asleep.
    pub fn set_body_target_transform(
        &mut self,
        id: BodyId,
        target: Pos::Transform,
        dt: f32,
    ) -> Res<()> {
        Pos::set_body_target_transform(self, id, target, dt)
    }

    /// Prescribe the next kinematic end pose. Fixed rotation keeps the current orientation.
    /// A successful step consumes the target and stops the body. Teleporting cancels it.
    pub fn set_kinematic_target(&mut self, id: BodyId, p: Pos, q: Rot2) -> Res<()> {
        Pos::set_kinematic_target(self, id, p, q)
    }

    /// Prescribed end pose of a live kinematic body, if any.
    pub fn pending_kinematic_target(&self, id: BodyId) -> Option<Pos::Transform> {
        Pos::pending_kinematic_target(self, id)
    }

    /// Return the prescribed target exactly, or predict the body origin and rotation
    /// from the unconstrained substep motion. Sleeping bodies keep their current pose.
    pub fn predicted_step_pose(&self, id: BodyId, dt: f32) -> Res<Pos::Transform> {
        self.predict_transform(id, dt)
    }
}
impl World2d {
    pub(super) fn set_body_target_transform_f32(
        &mut self,
        id: BodyId,
        target: Transform2,
        dt: f32,
    ) -> Res<()> {
        if !target.p.is_finite() || !target.q.is_finite() || !dt.is_finite() {
            return Err(PhysicsError::NonFinite);
        }
        let current = self.body_transform(id).ok_or(PhysicsError::InvalidHandle)?;
        self.set_body_target_transform_core(id, target.p - current.p, target.q, dt)
    }

    pub(super) fn set_kinematic_target_f32(&mut self, id: BodyId, p: Vec2, q: Rot2) -> Res<()> {
        let current = self.body_transform(id).ok_or(PhysicsError::InvalidHandle)?;
        if !p.is_finite() {
            return Err(PhysicsError::NonFinite);
        }
        let locks = self
            .body_locked_axes(id)
            .ok_or(PhysicsError::InvalidHandle)?;
        let mut p = p;
        if locks.contains(LockedAxes2d::LOCK_LIN_X) {
            p.x = current.p.x;
        }
        if locks.contains(LockedAxes2d::LOCK_LIN_Y) {
            p.y = current.p.y;
        }
        self.queue_target(
            id,
            Transform2 { p, q },
            DVec2::from(p).into(),
            p - current.p,
        )
    }
}
#[cfg(feature = "f64-world")]
impl World2dF64 {
    pub(super) fn set_body_target_transform_f64(
        &mut self,
        id: BodyId,
        target: WorldTransform2F64,
        dt: f32,
    ) -> Res<()> {
        if !target.p.is_finite() || !target.q.is_finite() || !dt.is_finite() {
            return Err(PhysicsError::NonFinite);
        }
        self.body_transform(id).ok_or(PhysicsError::InvalidHandle)?;
        let delta_origin = -self
            .bodies
            .history(id.index as usize)
            .current
            .local(target.p);
        self.set_body_target_transform_core(id, delta_origin, target.q, dt)
    }

    pub(super) fn set_kinematic_target_f64(&mut self, id: BodyId, p: DVec2, q: Rot2) -> Res<()> {
        let current = self.body_transform(id).ok_or(PhysicsError::InvalidHandle)?;
        if !p.is_finite() {
            return Err(PhysicsError::NonFinite);
        }
        let locks = self
            .body_locked_axes(id)
            .ok_or(PhysicsError::InvalidHandle)?;
        let old = self.bodies.history(id.index as usize).current;
        let mut next = precision::WidePosition2d::from(p);
        if locks.contains(LockedAxes2d::LOCK_LIN_X) {
            next.hi.x = current.p.x;
            next.lo.x = old.lo.x;
        }
        if locks.contains(LockedAxes2d::LOCK_LIN_Y) {
            next.hi.y = current.p.y;
            next.lo.y = old.lo.y;
        }
        self.queue_target(
            id,
            Transform2 {
                p: next.local(self.origin),
                q,
            },
            next,
            next.relative(old).sub_to_f32(DVec2::ZERO),
        )
    }
}
