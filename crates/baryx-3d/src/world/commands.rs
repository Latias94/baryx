use super::*;
/// A single ordered ECS update. Positions use the world's native precision.
#[derive(Clone, Copy, Debug)]
#[non_exhaustive]
pub enum BodyWrite3d<P = Vec3> {
    /// Teleport body origin.
    Pose(P, Quat),
    /// Prescribe the next kinematic pose.
    Target(P, Quat),
    /// Replace both velocities.
    Velocity(Vec3, Vec3),
    /// Add a force for one tick.
    Force(Vec3),
    /// Apply a centre impulse.
    Impulse(Vec3),
    /// Add torque for one tick.
    Torque(Vec3),
    /// Apply a world-frame angular impulse.
    AngularImpulse(Vec3),
    /// Explicitly activate the owning island.
    Wake,
}
/// Body reference valid within one producer's command sequence.
#[derive(Clone, Copy, Debug)]
pub enum BodyRef3d {
    /// Existing body.
    Live(BodyId),
    /// Local creation index.
    Deferred(usize),
}
impl From<BodyId> for BodyRef3d {
    fn from(id: BodyId) -> Self {
        Self::Live(id)
    }
}
/// One deterministic producer stream. Local writes retain insertion order.
#[derive(Default)]
pub struct CommandBuffer3d<P = Vec3> {
    key: (u64, u32, u64),
    creates: Vec<BodyDesc3d<P>>,
    writes: Vec<(BodyRef3d, BodyWrite3d<P>)>,
    resolved: Vec<BodyId>,
}
impl<P: WorldPos3> CommandBuffer3d<P> {
    /// Use a stable producer key independent of worker arrival order.
    pub fn new(tick: u64, phase: u32, producer: u64) -> Self {
        Self {
            key: (tick, phase, producer),
            ..Default::default()
        }
    }
    /// Reserve a local body. Creations precede writes within each stream.
    pub fn create_body(&mut self, d: BodyDesc3d<P>) -> BodyRef3d {
        let i = self.creates.len();
        self.creates.push(d);
        BodyRef3d::Deferred(i)
    }
    /// Append a pose, velocity or force update.
    pub fn push(&mut self, id: impl Into<BodyRef3d>, op: BodyWrite3d<P>) {
        self.writes.push((id.into(), op));
    }
    /// Read the resolved handle after a successful submission.
    pub fn resolve(&self, id: BodyRef3d) -> Option<BodyId> {
        match id {
            BodyRef3d::Live(i) => Some(i),
            BodyRef3d::Deferred(i) => self.resolved.get(i).copied(),
        }
    }
    /// Reset for a new tick, reusing the allocation.
    pub fn clear(&mut self, tick: u64) {
        self.key.0 = tick;
        self.creates.clear();
        self.writes.clear();
        self.resolved.clear();
    }
}
impl<P: WorldPos3> World3dCore<P> {
    /// Prevalidate streams, then consume writes in (tick, phase, producer, sequence) order.
    pub fn apply_batch_ordered(&mut self, buffers: &mut [CommandBuffer3d<P>]) -> Res {
        use BodyWrite3d::*;
        buffers.sort_unstable_by_key(|b| b.key);
        if buffers.windows(2).any(|p| p[0].key == p[1].key) {
            return Err(PhysicsError::DuplicateOrderKey);
        }
        let mut count = self.body_count();
        let mut base = self.s.ids.body.high_water_mark();
        self.pools.writes.clear();
        self.pools.writes.resize(base, None);
        for b in buffers.iter() {
            count = count.saturating_add(b.creates.len());
            for d in &b.creates {
                let rotation = validate_body(d)?;
                let bits = d.locked_axes.0 | if d.fixed_rotation { 56 } else { 0 };
                let sim = BodySim3d {
                    position: d.position,
                    rotation,
                    ..Default::default()
                };
                self.pools
                    .writes
                    .push(Some((sim, BodyState3d::default(), bits)));
            }
            for &(id, op) in &b.writes {
                let (ty, k) = match id {
                    BodyRef3d::Live(i) => {
                        let s = self.s.editable(i)?;
                        check(s.set_index != SET_DISABLED)?;
                        self.preflight_wake(i)?;
                        if matches!(op, Pose(..)) {
                            if s.set_index == SET_STATIC {
                                self.preflight_body(i)?;
                            }
                            self.plan_dependents(i)?;
                        }
                        let k = i.index as usize;
                        self.pools.writes[k].get_or_insert((
                            *self.s.sim(s),
                            self.s.state(s),
                            s.locked_axes().0,
                        ));
                        (s.body_type(), k)
                    }
                    BodyRef3d::Deferred(i) => (b.creates.get(i).ok_or(BAD)?.body_type, base + i),
                };
                let (mut sim, mut state, bits) = self.pools.writes[k].ok_or(BAD)?;
                match op {
                    Pose(p, q) | Target(p, q) => {
                        finite(valid_pos(p))?;
                        let q = rotation(q)?;
                        if matches!(op, Pose(..)) {
                            self.validate_pose(&sim, p, q)?;
                            sim.position = p;
                            sim.rotation = q;
                            if ty == BodyType::Static {
                                self.plan_static_body(sim)?;
                            }
                        } else {
                            finite(p.sub_to_f32(sim.position).is_finite())?;
                        }
                        check(!matches!(op, Target(..)) || ty == BodyType::Kinematic)?;
                    }
                    Velocity(v, w) => {
                        finite(v.is_finite() && w.is_finite())?;
                        check(ty != BodyType::Static)?;
                        state.lin_vel = mask(v, bits);
                        state.ang_vel = mask(w, bits >> 3);
                    }
                    Force(v) | Torque(v) | Impulse(v) | AngularImpulse(v) => {
                        finite(v.is_finite())?;
                        check(ty == BodyType::Dynamic)?;
                        match op {
                            Force(v) => sim.force += v,
                            Torque(v) => sim.torque += v,
                            Impulse(v) => state.lin_vel += product(v, sim.rigid(bits).inv_mass),
                            AngularImpulse(v) => state.ang_vel += sim.rigid(bits).inv_i.mul_vec3(v),
                            _ => {}
                        }
                        finite(
                            sim.force.is_finite()
                                && sim.torque.is_finite()
                                && state.lin_vel.is_finite()
                                && state.ang_vel.is_finite(),
                        )?;
                    }
                    Wake => {}
                }
                self.pools.writes[k] = Some((sim, state, bits));
            }
            base += b.creates.len();
        }
        if self.limits.is_some_and(|l| count > l.0) {
            return Err(PhysicsError::CapacityExceeded);
        }
        self.preflight_creates(count - self.body_count())?;
        for b in buffers {
            b.resolved.clear();
            for d in b.creates.drain(..) {
                b.resolved.push(self.create_body(d)?);
            }
            for &(id, op) in &b.writes {
                let id = b.resolve(id).ok_or(BAD)?;
                match op {
                    Pose(p, q) => self.set_body_transform(id, p, q)?,
                    Target(p, q) => self.set_kinematic_target(id, p, q)?,
                    Velocity(v, w) => {
                        self.set_body_linear_velocity(id, v)?;
                        self.set_body_angular_velocity(id, w)?;
                    }
                    Force(v) => self.apply_force(id, v)?,
                    Torque(v) => self.apply_torque(id, v)?,
                    Impulse(v) => self.apply_impulse(id, v)?,
                    AngularImpulse(v) => self.apply_angular_impulse(id, v)?,
                    Wake => self.wake_body(id)?,
                }
            }
            b.writes.clear();
        }
        Ok(())
    }
}
