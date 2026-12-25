//! Flat deterministic 2D ECS command buffer (`M5-P0-7`).
use super::*;

/// A single ordered 2D ECS update. Positions use the world's native precision.
#[derive(Clone, Debug)]
#[non_exhaustive]
pub enum BodyWrite2d<P = Vec2> {
    /// Teleport body origin.
    Pose(P, Rot2),
    /// Prescribe the next kinematic pose.
    Target(P, Rot2),
    /// Replace both linear and angular velocities.
    Velocity(Vec2, f32),
    /// Add a center-of-mass force for one tick.
    Force(Vec2),
    /// Apply a center-of-mass impulse.
    Impulse(Vec2),
    /// Apply a world-space impulse at a world-space point.
    ImpulseAtPoint(Vec2, P),
    /// Add a scalar torque for one tick.
    Torque(f32),
    /// Apply an angular impulse.
    AngularImpulse(f32),
    /// Replace an existing fixture in place (retaining its handle).
    SetShape(ShapeId, ShapeDesc2d),
    /// Explicitly activate the owning island.
    Wake,
}

/// Body reference valid within one producer's command sequence.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BodyRef2d {
    /// Existing live body handle.
    Live(BodyId),
    /// Local creation index within the same [`CommandBuffer2d`].
    Deferred(usize),
}

impl From<BodyId> for BodyRef2d {
    #[inline(always)]
    fn from(id: BodyId) -> Self {
        Self::Live(id)
    }
}

/// One deterministic 2D producer stream. Local writes retain insertion order.
#[derive(Clone, Debug)]
pub struct CommandBuffer2d<P = Vec2> {
    key: (u64, u32, u64),
    creates: Vec<(P, BodyDesc2d)>,
    writes: Vec<(BodyRef2d, BodyWrite2d<P>)>,
    resolved: Vec<BodyId>,
}

impl<P> Default for CommandBuffer2d<P> {
    fn default() -> Self {
        Self {
            key: (0, 0, 0),
            creates: Vec::new(),
            writes: Vec::new(),
            resolved: Vec::new(),
        }
    }
}

impl<P: Copy> CommandBuffer2d<P> {
    /// Create a stream tagged by `(tick, phase, producer)` independent of worker arrival order.
    pub fn new(tick: u64, phase: u32, producer: u64) -> Self {
        Self {
            key: (tick, phase, producer),
            creates: Vec::new(),
            writes: Vec::new(),
            resolved: Vec::new(),
        }
    }

    /// Append a write targeting a live or deferred body.
    pub fn push(&mut self, id: impl Into<BodyRef2d>, op: BodyWrite2d<P>) {
        self.writes.push((id.into(), op));
    }

    /// Resolve a live or deferred body handle after a successful submission.
    pub fn resolve(&self, id: BodyRef2d) -> Option<BodyId> {
        match id {
            BodyRef2d::Live(i) => Some(i),
            BodyRef2d::Deferred(i) => self.resolved.get(i).copied(),
        }
    }

    /// Reset for a new tick while retaining allocated capacity.
    pub fn clear(&mut self, tick: u64) {
        self.key.0 = tick;
        self.creates.clear();
        self.writes.clear();
        self.resolved.clear();
    }
}

impl CommandBuffer2d<Vec2> {
    /// Queue a body creation (`desc.position` is used as the initial position).
    pub fn create_body(&mut self, desc: BodyDesc2d) -> BodyRef2d {
        let idx = self.creates.len();
        self.creates.push((desc.position, desc));
        BodyRef2d::Deferred(idx)
    }
}

#[cfg(feature = "f64-world")]
impl CommandBuffer2d<DVec2> {
    /// Queue a hybrid `f64` body creation at authoritative `world_pos`.
    pub fn create_body_f64(&mut self, world_pos: DVec2, desc: BodyDesc2d) -> BodyRef2d {
        let idx = self.creates.len();
        self.creates.push((world_pos, desc));
        BodyRef2d::Deferred(idx)
    }
}

impl World2d {
    /// Pre-validate streams and apply writes atomically in `(tick, phase, producer, sequence)` order.
    pub fn apply_batch_ordered(
        &mut self,
        buffers: &mut [CommandBuffer2d<Vec2>],
    ) -> Result<(), PhysicsError> {
        self.reject_if_stepping()?;
        buffers.sort_unstable_by_key(|b| b.key);
        if buffers.windows(2).any(|p| p[0].key == p[1].key) {
            return Err(PhysicsError::DuplicateOrderKey);
        }
        let mut rollback = World2dSnapshot::default();
        self.capture_snapshot(&mut rollback);

        let mut staged_all: Vec<Vec<BodyId>> = Vec::with_capacity(buffers.len());
        let apply = (|| -> Result<(), PhysicsError> {
            for b in buffers.iter() {
                let mut staged = Vec::with_capacity(b.creates.len());
                for &(pos, mut desc) in &b.creates {
                    desc.position = pos;
                    staged.push(self.create_body(desc)?);
                }
                for (id_ref, op) in &b.writes {
                    let id = match *id_ref {
                        BodyRef2d::Live(id) => id,
                        BodyRef2d::Deferred(i) => {
                            *staged.get(i).ok_or(PhysicsError::InvalidParameter)?
                        }
                    };
                    match op {
                        BodyWrite2d::Pose(p, q) => {
                            self.set_body_transform(id, Transform2 { p: *p, q: *q })?;
                        }
                        BodyWrite2d::Target(p, q) => {
                            self.set_kinematic_target(id, *p, *q)?;
                        }
                        BodyWrite2d::Velocity(v, w) => {
                            self.set_body_velocity(id, *v, *w)?;
                        }
                        BodyWrite2d::Force(f) => {
                            self.apply_force(id, *f)?;
                        }
                        BodyWrite2d::Impulse(imp) => {
                            self.apply_impulse(id, *imp)?;
                        }
                        BodyWrite2d::ImpulseAtPoint(imp, pt) => {
                            self.apply_impulse_at_point(id, *imp, *pt)?;
                        }
                        BodyWrite2d::Torque(t) => {
                            self.apply_torque(id, *t)?;
                        }
                        BodyWrite2d::AngularImpulse(imp) => {
                            self.apply_angular_impulse(id, *imp)?;
                        }
                        BodyWrite2d::SetShape(sid, desc) => {
                            if !self.shape_ids.is_valid(sid.index, sid.generation) {
                                return Err(PhysicsError::InvalidHandle);
                            }
                            if self.shapes[sid.index as usize].body_id != id {
                                return Err(PhysicsError::InvalidParameter);
                            }
                            self.replace_shape(*sid, desc.clone())?;
                        }
                        BodyWrite2d::Wake => {
                            self.wake_body(id)?;
                        }
                    }
                }
                staged_all.push(staged);
            }
            Ok(())
        })();

        if let Err(err) = apply {
            self.restore_state(&rollback)?;
            return Err(err);
        }
        for (b, staged) in buffers.iter_mut().zip(staged_all) {
            b.resolved = staged;
            b.creates.clear();
            b.writes.clear();
        }
        Ok(())
    }
}

#[cfg(feature = "f64-world")]
impl World2dF64 {
    /// Pre-validate streams and apply writes atomically in `(tick, phase, producer, sequence)` order.
    pub fn apply_batch_ordered(
        &mut self,
        buffers: &mut [CommandBuffer2d<DVec2>],
    ) -> Result<(), PhysicsError> {
        self.inner.reject_if_stepping()?;
        buffers.sort_unstable_by_key(|b| b.key);
        if buffers.windows(2).any(|p| p[0].key == p[1].key) {
            return Err(PhysicsError::DuplicateOrderKey);
        }
        let mut rollback = World2dF64Snapshot::default();
        self.capture_snapshot(&mut rollback);

        let mut staged_all: Vec<Vec<BodyId>> = Vec::with_capacity(buffers.len());
        let apply = (|| -> Result<(), PhysicsError> {
            for b in buffers.iter() {
                let mut staged = Vec::with_capacity(b.creates.len());
                for &(world_pos, desc) in &b.creates {
                    staged.push(self.create_body_f64(world_pos, desc)?);
                }
                for (id_ref, op) in &b.writes {
                    let id = match *id_ref {
                        BodyRef2d::Live(id) => id,
                        BodyRef2d::Deferred(i) => {
                            *staged.get(i).ok_or(PhysicsError::InvalidParameter)?
                        }
                    };
                    match op {
                        BodyWrite2d::Pose(p, q) => {
                            self.set_body_transform_f64(id, WorldTransform2F64 { p: *p, q: *q })?;
                        }
                        BodyWrite2d::Target(p, q) => {
                            self.set_kinematic_target(id, *p, *q)?;
                        }
                        BodyWrite2d::Velocity(v, w) => {
                            self.set_body_velocity(id, *v, *w)?;
                        }
                        BodyWrite2d::Force(f) => {
                            self.apply_force(id, *f)?;
                        }
                        BodyWrite2d::Impulse(imp) => {
                            self.apply_impulse(id, *imp)?;
                        }
                        BodyWrite2d::ImpulseAtPoint(imp, pt) => {
                            self.apply_impulse_at_point(id, *imp, *pt)?;
                        }
                        BodyWrite2d::Torque(t) => {
                            self.apply_torque(id, *t)?;
                        }
                        BodyWrite2d::AngularImpulse(imp) => {
                            self.apply_angular_impulse(id, *imp)?;
                        }
                        BodyWrite2d::SetShape(sid, desc) => {
                            if !self.inner.shape_ids.is_valid(sid.index, sid.generation) {
                                return Err(PhysicsError::InvalidHandle);
                            }
                            if self.inner.shapes[sid.index as usize].body_id != id {
                                return Err(PhysicsError::InvalidParameter);
                            }
                            self.replace_shape(*sid, desc.clone())?;
                        }
                        BodyWrite2d::Wake => {
                            self.wake_body(id)?;
                        }
                    }
                }
                staged_all.push(staged);
            }
            Ok(())
        })();

        if let Err(err) = apply {
            self.restore_state(&rollback)?;
            return Err(err);
        }
        for (b, staged) in buffers.iter_mut().zip(staged_all) {
            b.resolved = staged;
            b.creates.clear();
            b.writes.clear();
        }
        Ok(())
    }
}
