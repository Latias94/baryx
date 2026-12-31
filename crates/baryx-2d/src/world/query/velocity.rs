use super::*;

impl<P: WorldPos2> World2dCore<P> {
    /// Predicted point velocity including rotation around the current center of mass.
    pub fn try_predicted_velocity_at_point(
        &self,
        id: BodyId,
        world_point: P,
        dt: f32,
    ) -> Res<Vec2> {
        if !world_point.to_dvec2().is_finite() {
            return Err(PhysicsError::NonFinite);
        }
        let (v, w) = self.try_predicted_step_velocity(id, dt)?;
        if w == 0. {
            return Ok(v);
        }
        let frame = self.frame(world_point);
        let (_, r) = frame.arm(id).ok_or(PhysicsError::NonFinite)?;
        let velocity = v + Vec2::new(-r.y, r.x) * w;
        if !velocity.is_finite() {
            return Err(PhysicsError::NonFinite);
        }
        Ok(velocity.flush_subnormal())
    }
    /// Linear velocity including rotation about the center of mass.
    pub fn velocity_at_point(&self, id: BodyId, point: P) -> Option<Vec2> {
        self.try_velocity_at_point(id, point).ok()
    }
    /// Checked point velocity. Disabled bodies have no live velocity state.
    pub fn try_velocity_at_point(&self, id: BodyId, point: P) -> Res<Vec2> {
        if !point.to_dvec2().is_finite() {
            return Err(PhysicsError::NonFinite);
        }
        if !self
            .is_body_enabled(id)
            .ok_or(PhysicsError::InvalidHandle)?
        {
            return Err(PhysicsError::InvalidParameter);
        }
        if self.body_type(id) == Some(BodyType::Static) {
            return Ok(Vec2::ZERO);
        }
        let frame = self.frame(point);
        let (b, r) = frame.arm(id).ok_or(PhysicsError::NonFinite)?;
        let v = b.lin_vel + Vec2::new(-r.y, r.x) * b.ang_vel;
        v.is_finite().then_some(v).ok_or(PhysicsError::NonFinite)
    }
    /// Free end-of-step velocity including accumulated forces, torque and damping.
    pub fn try_free_velocity_at_point(&self, id: BodyId, point: P, dt: f32) -> Res<Vec2> {
        let _guard = DeterministicFpGuard::enter();
        if !point.to_dvec2().is_finite() || !dt.is_finite() {
            return Err(PhysicsError::NonFinite);
        }
        if !(1e-8..=1e3).contains(&dt) {
            return Err(PhysicsError::InvalidParameter);
        }
        let Some(v) = self.predicted_state(id, dt, true)? else {
            return Ok(Vec2::ZERO);
        };
        if v.ang_vel == 0. {
            return Ok(v.lin_vel);
        }
        let (_, r) = self.frame(point).arm(id).ok_or(PhysicsError::NonFinite)?;
        let result = v.lin_vel + Vec2::new(-r.y, r.x) * v.ang_vel;
        result
            .is_finite()
            .then(|| result.flush_subnormal())
            .ok_or(PhysicsError::NonFinite)
    }
    /// Effective inverse mass along a nonzero direction.
    pub fn inverse_mass_at_point(&self, id: BodyId, point: P, dir: Vec2) -> Option<f32> {
        self.try_inverse_mass_at_point(id, point, dir).ok()
    }
    /// Checked effective inverse mass. Disabled bodies have zero mobility.
    pub fn try_inverse_mass_at_point(&self, id: BodyId, point: P, dir: Vec2) -> Res<f32> {
        if !dir.is_finite() || !point.to_dvec2().is_finite() {
            return Err(PhysicsError::NonFinite);
        }
        let scale = max_f32(abs_f32(dir.x), abs_f32(dir.y));
        if scale == 0. {
            return Err(PhysicsError::InvalidParameter);
        }
        let dir = Vec2::new(dir.x / scale, dir.y / scale).normalize_or_zero();
        if !self
            .is_body_enabled(id)
            .ok_or(PhysicsError::InvalidHandle)?
        {
            return Ok(0.);
        }
        let frame = self.frame(point);
        let (b, r) = frame.arm(id).ok_or(PhysicsError::NonFinite)?;
        if b.inv_inertia == 0. {
            return Ok(b.inverse_mass_along(dir));
        }
        let cross = r.x * dir.y - r.y * dir.x;
        let m = b.inverse_mass_along(dir) + b.inv_inertia * cross * cross;
        m.is_finite().then_some(m).ok_or(PhysicsError::NonFinite)
    }
}
