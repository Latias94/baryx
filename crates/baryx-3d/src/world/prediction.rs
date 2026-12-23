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
    /// Predict center-of-mass and world angular velocity for a step of duration `dt`.
    /// Dynamics include only gravity, without damping, applied forces or constraints.
    /// Static and disabled bodies have zero predicted velocity.
    pub fn try_predicted_step_velocity(&self, id: BodyId, dt: f32) -> Res<(Vec3, Vec3)> {
        self.predicted_velocity(self.s.slot(id)?, dt)
    }
    fn predicted_velocity(&self, slot: BodySlot, dt: f32) -> Res<(Vec3, Vec3)> {
        finite(dt.is_finite())?;
        check((1e-8..=1e3).contains(&dt))?;
        if slot.set_index == SET_DISABLED || slot.body_type() == BodyType::Static {
            return Ok((Vec3::ZERO, Vec3::ZERO));
        }
        let b = self.s.sim(slot);
        let v = self.s.state(slot);
        let (linear, angular) = if slot.body_type() == BodyType::Dynamic {
            let delta = self.s.gravity * b.gravity_scale * dt;
            finite(delta.is_finite())?;
            (
                (v.lin_vel + mask(delta, slot.locked_axes().0)).flush_subnormal(),
                v.ang_vel,
            )
        } else if let Some((p, q)) = b.target {
            // locked_target has already projected the pose. Match solver initialization
            // exactly, including the order of the angular frame conversion and scaling.
            (
                p.sub_to_f32(b.position) * (1. / dt),
                b.rotation
                    .rotate(crate::joint::angular_error(b.rotation, q))
                    * (1. / dt),
            )
        } else {
            (v.lin_vel, v.ang_vel)
        };
        finite(linear.is_finite() && angular.is_finite())?;
        Ok((linear, angular))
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
    /// Return the prescribed target exactly, or advance the body origin by the
    /// predicted center-of-mass motion and a finite world-space rotation.
    pub fn predicted_step_pose(&self, id: BodyId, dt: f32) -> Res<BodyPose3d<P>> {
        let slot = self.s.slot(id)?;
        let (v, w) = self.predicted_velocity(slot, dt)?;
        let b = self.s.sim(slot);
        if slot.body_type() == BodyType::Kinematic
            && let Some((p, q)) = b.target
        {
            return Ok(BodyPose3d::new(p, q));
        }
        let spin = w * dt;
        let angle = spin.length();
        finite(angle.is_finite())?;
        let q = if angle > 0. {
            rotation(Quat::from_axis_angle(spin * (1. / angle), angle) * b.rotation)?
        } else {
            b.rotation
        };
        let p = b
            .position
            .add_f32(v * dt + (b.rotation.rotate(b.center) - q.rotate(b.center)));
        finite(valid_pos(p))?;
        Ok(BodyPose3d::new(p, q))
    }
}
