//! Sparse one-step kinematic targets and read-only motion queries.
use super::*;
type Res<T> = Result<T, PhysicsError>;

// Keep the solver's dense body records unchanged. The sorted list also makes
// snapshot encoding independent of the order in which targets were submitted.
#[derive(Clone, Copy, Debug)]
pub(super) struct KinematicTarget {
    pub id: BodyId,
    pub local: Transform2,
    pub world: DVec2,
    // Subtract authoritative positions before narrowing hybrid displacements.
    pub displacement: Vec2,
}
impl KinematicTarget {
    fn velocity(self, q: Rot2, dt: f32) -> Res<(Vec2, f32)> {
        let v = self.displacement * (1. / dt);
        let w = crate::joint::relative_angle(q, self.local.q) * (1. / dt);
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
impl World2d {
    /// Mobility class of a live body.
    pub fn body_type(&self, id: BodyId) -> Option<BodyType> {
        if !self.body_ids.is_valid(id.index, id.generation) {
            return None;
        }
        Some(self.body_slots.get(id.index as usize)?.body_type())
    }
    /// Whether a live body participates in simulation. Sleeping bodies remain enabled.
    pub fn is_body_enabled(&self, id: BodyId) -> Option<bool> {
        self.body_ids
            .is_valid(id.index, id.generation)
            .then(|| !self.bodies[id.index as usize].quarantined)
    }
    /// Prescribe the next kinematic end pose. Fixed rotation keeps the current orientation.
    /// A successful step consumes the target and stops the body. Teleporting cancels it.
    pub fn set_kinematic_target(&mut self, id: BodyId, p: Vec2, q: Rot2) -> Res<()> {
        let current = self.body_transform(id).ok_or(PhysicsError::InvalidHandle)?;
        self.queue_target(
            id,
            Transform2 { p, q },
            DVec2::ZERO.offset(p),
            p - current.p,
        )
    }
    fn queue_target(
        &mut self,
        id: BodyId,
        mut local: Transform2,
        world: DVec2,
        displacement: Vec2,
    ) -> Res<()> {
        let i = id.index as usize;
        let slot = self.body_slots.get(i).ok_or(PhysicsError::InvalidHandle)?;
        if slot.body_type() != BodyType::Kinematic || self.bodies[i].quarantined {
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
            world,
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
    fn target(&self, id: BodyId) -> Option<&KinematicTarget> {
        target_for(&self.targets, id.index as usize).filter(|t| t.id == id)
    }
    /// Prescribed end pose of a live kinematic body, if any.
    pub fn pending_kinematic_target(&self, id: BodyId) -> Option<Transform2> {
        Some(self.target(id)?.local)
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
    /// Predict center-of-mass and angular velocity, including pending targets or
    /// gravity only. Damping, applied forces and constraint impulses are excluded.
    pub fn try_predicted_step_velocity(&self, id: BodyId, dt: f32) -> Res<(Vec2, f32)> {
        let kind = self.body_type(id).ok_or(PhysicsError::InvalidHandle)?;
        if !dt.is_finite() {
            return Err(PhysicsError::NonFinite);
        }
        if dt <= 0. {
            return Err(PhysicsError::InvalidParameter);
        }
        let b = &self.bodies[id.index as usize];
        if b.quarantined || kind == BodyType::Static {
            return Ok((Vec2::ZERO, 0.));
        }
        let v = if kind == BodyType::Dynamic {
            (b.lin_vel + self.gravity * b.gravity_scale * dt).flush_subnormal()
        } else if let Some(target) = self.target(id) {
            return target.velocity(b.transform.q, dt);
        } else {
            b.lin_vel
        };
        if !v.is_finite() || !b.ang_vel.is_finite() {
            return Err(PhysicsError::NonFinite);
        }
        Ok((v, b.ang_vel))
    }
    pub(super) fn predicted_motion(
        &self,
        id: BodyId,
        dt: f32,
        v: Vec2,
        w: f32,
    ) -> Res<(Vec2, Rot2)> {
        let b = &self.bodies[id.index as usize];
        // Match the read-only solver state, including each substep's rounding.
        let steps = self.config.substeps + self.config.extra_substeps;
        let h = dt / steps as f32;
        let mut delta = Vec2::ZERO;
        let mut spin = Rot2::IDENTITY;
        for _ in 0..steps {
            delta += v * h;
            spin = crate::solver::integrate_rotation_2d(spin, h * w);
        }
        let old = b.transform.q;
        let q = if spin == Rot2::IDENTITY {
            old
        } else {
            (spin * old).normalize()
        };
        let offset = delta + (old.rotate(b.local_center) - q.rotate(b.local_center));
        if !offset.is_finite() || !q.is_finite() || !(h * w).is_finite() {
            return Err(PhysicsError::NonFinite);
        }
        Ok((offset, q))
    }
}
#[cfg(feature = "f64-world")]
impl World2dF64 {
    /// Prescribe the next kinematic end pose in authoritative world coordinates.
    pub fn set_kinematic_target(&mut self, id: BodyId, p: DVec2, q: Rot2) -> Res<()> {
        let current = self.body_transform(id).ok_or(PhysicsError::InvalidHandle)?;
        self.inner.queue_target(
            id,
            Transform2 {
                p: p.sub_to_f32(self.origin),
                q,
            },
            p,
            p.sub_to_f32(current.p),
        )
    }
    /// Prescribed end pose in authoritative world coordinates, if any.
    pub fn pending_kinematic_target(&self, id: BodyId) -> Option<WorldTransform2F64> {
        let t = self.inner.target(id)?;
        Some(WorldTransform2F64 {
            p: t.world,
            q: t.local.q,
        })
    }
}
