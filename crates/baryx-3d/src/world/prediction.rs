//! Read-only motion estimates in the world's native position precision.
use super::*;

impl<P: WorldPos3> World3dCore<P> {
    /// Mobility class of a live body, including parked bodies.
    pub fn body_type(&self, id: BodyId) -> Option<BodyType> {
        Some(self.s.slot(id).ok()?.body_type())
    }
    /// Whether a live body is enabled. Sleeping bodies remain enabled.
    pub fn is_body_enabled(&self, id: BodyId) -> Option<bool> {
        Some(self.s.slot(id).ok()?.set_index != SET_DISABLED)
    }
    /// Multiplier applied to world gravity.
    pub fn body_gravity_scale(&self, id: BodyId) -> Option<f32> {
        Some(self.s.sim(self.s.slot(id).ok()?).gravity_scale)
    }
    /// Effective world-space locks, including fixed rotation.
    pub fn body_locked_axes(&self, id: BodyId) -> Option<LockedAxes3d> {
        Some(self.s.slot(id).ok()?.locked_axes())
    }
    /// End pose prescribed for the next kinematic step, after axis locks.
    pub fn pending_kinematic_target(&self, id: BodyId) -> Option<BodyPose3d<P>> {
        let slot = self.s.slot(id).ok()?;
        if slot.body_type() != BodyType::Kinematic || slot.set_index != SET_AWAKE {
            return None;
        }
        let (p, q) = self.s.sim(slot).target?;
        Some(BodyPose3d::new(p, q))
    }
    /// Predict end-of-step center-of-mass and world angular velocity, or the drive
    /// from a pending kinematic target. Dynamics include gravity and gyroscopic
    /// motion, without damping, applied forces, or constraint impulses.
    /// Static, disabled, and sleeping bodies are assumed to stay at rest.
    pub fn try_predicted_step_velocity(&self, id: BodyId, dt: f32) -> Res<(Vec3, Vec3)> {
        self.predicted_velocity(self.s.slot(id)?, dt)
    }
    fn predicted_state(&self, slot: BodySlot, dt: f32) -> Res<Option<BodyState3d>> {
        finite(dt.is_finite())?;
        check((1e-8..=1e3).contains(&dt))?;
        if slot.set_index != SET_AWAKE {
            return Ok(None);
        }
        let b = self.s.sim(slot);
        let mut v = self.s.state(slot);
        if slot.body_type() == BodyType::Kinematic
            && let Some((p, q)) = b.target
        {
            (v.lin_vel, v.ang_vel) = solver::target_velocity(b, p, q, dt);
            finite(v.lin_vel.is_finite() && v.ang_vel.is_finite())?;
            return Ok(Some(v));
        }
        self.predict_unconstrained(b, v, slot, dt).map(Some)
    }
    fn predicted_velocity(&self, slot: BodySlot, dt: f32) -> Res<(Vec3, Vec3)> {
        let state = self.predicted_state(slot, dt)?.unwrap_or_default();
        Ok((state.lin_vel, state.ang_vel))
    }
    /// Free end-of-step point velocity including pending forces, torque and damping.
    /// Impulses already applied to the body are part of its starting velocity.
    pub fn try_free_velocity_at_point(&self, id: BodyId, world_point: P, dt: f32) -> Res<Vec3> {
        let slot = self.s.slot(id)?;
        let b = self.s.sim(slot);
        if slot.set_index != SET_AWAKE
            || slot.body_type() != BodyType::Dynamic
            || (b.force == Vec3::ZERO
                && b.torque == Vec3::ZERO
                && b.linear_damping == 0.
                && b.angular_damping == 0.)
        {
            return self.try_predicted_velocity_at_point(id, world_point, dt);
        }
        finite(valid_pos(world_point) && dt.is_finite())?;
        check((1e-8..=1e3).contains(&dt))?;
        let cfg = self.s.config;
        let steps = cfg.substeps + cfg.extra_substeps.max(b.steps);
        #[cfg(feature = "articulation")]
        let steps = if self.s.trees.is_empty() {
            steps
        } else {
            self.tree_substeps(dt)?
        };
        let h = dt / steps as f32;
        let bits = slot.locked_axes().0;
        let rigid = b.rigid(bits);
        let linear = self.s.gravity * b.gravity_scale + product(b.force, rigid.inv_mass);
        let angular = rigid.inv_i.mul_vec3(b.torque);
        let mut v = self.s.state(slot);
        // Match the solver's substep damping and frozen world-space inertia.
        let m = b.inertia;
        let asymmetric = bits & 56 == 0
            && m.xx > 0.
            && m.yy > 0.
            && m.zz > 0.
            && (m.xx != m.yy || m.yy != m.zz || m.xy != 0. || m.xz != 0. || m.yz != 0.);
        let cap = ::core::f32::consts::FRAC_PI_2 / h;
        for _ in 0..steps {
            v.lin_vel = mask(
                ((v.lin_vel + linear * h) * (1. / (1. + h * b.linear_damping))).flush_subnormal(),
                bits,
            );
            let mut w = mask(
                (v.ang_vel + angular * h) * (1. / (1. + h * b.angular_damping)),
                bits >> 3,
            );
            if w.length() > cap {
                w = w * (cap / w.length());
            }
            if asymmetric && w != Vec3::ZERO {
                let q = v.delta_rot * b.rotation;
                let w0 = q.inv_rotate(w);
                let w1 = gyro(m, w0, h);
                let offset = q.rotate((w0 - w1) * 0.5);
                w = q.rotate(w1).flush_subnormal();
                let mid = w + offset;
                let speed = mid.length();
                if speed > 1e-20 {
                    let dq = Quat::from_axis_angle(
                        mid * (1. / speed),
                        min_f32(speed * h, ::core::f32::consts::FRAC_PI_2),
                    );
                    v.delta_rot = (dq * v.delta_rot).normalize();
                    if offset != Vec3::ZERO {
                        w = dq.rotate(w);
                    }
                }
            }
            v.ang_vel = w.flush_subnormal();
        }
        v.finish_velocities(bits);
        let velocity = v.lin_vel + v.ang_vel.cross(world_point.sub_to_f32(b.com()));
        finite(velocity.is_finite())?;
        Ok(velocity.flush_subnormal())
    }

    /// Predicted velocity at a world point, using the current center of mass.
    pub fn try_predicted_velocity_at_point(
        &self,
        id: BodyId,
        world_point: P,
        dt: f32,
    ) -> Res<Vec3> {
        finite(valid_pos(world_point))?;
        let slot = self.s.slot(id)?;
        let (v, w) = self.predicted_velocity(slot, dt)?;
        if w == Vec3::ZERO {
            return Ok(v);
        }
        let velocity = v + w.cross(world_point.sub_to_f32(self.s.sim(slot).com()));
        finite(velocity.is_finite())?;
        Ok(velocity.flush_subnormal())
    }
    /// Return the prescribed target exactly, or predict the body origin and rotation
    /// from the unconstrained substep motion. Sleeping bodies keep their current pose.
    pub fn predicted_step_pose(&self, id: BodyId, dt: f32) -> Res<BodyPose3d<P>> {
        let slot = self.s.slot(id)?;
        let state = self.predicted_state(slot, dt)?;
        let b = self.s.sim(slot);
        let Some(state) = state else {
            return Ok(BodyPose3d::new(b.position, b.rotation));
        };
        if slot.body_type() == BodyType::Kinematic
            && let Some((p, q)) = b.target
        {
            return Ok(BodyPose3d::new(p, q));
        }
        let (p, q) = b.integrated_pose(state);
        finite(valid_pos(p) && q.is_finite())?;
        Ok(BodyPose3d::new(p, q))
    }
}
