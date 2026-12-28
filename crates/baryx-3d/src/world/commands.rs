use super::*;
/// A single ordered ECS update. Positions use the world's native precision.
#[derive(Clone, Debug)]
#[non_exhaustive]
pub enum BodyWrite3d<P = Vec3> {
    /// Teleport body origin without deriving velocity from the jump.
    Pose(P, Quat),
    /// Prescribe the next kinematic pose.
    Target(P, Quat),
    /// Replace both velocities.
    Velocity(Vec3, Vec3),
    /// Add a force for one tick.
    Force(Vec3),
    /// Accumulate a continuous field load for one tick. Wake sleeping bodies while
    /// preserving the quiet time and drift of bodies already awake.
    ContinuousLoad {
        /// World-space force at the centre of mass.
        force: Vec3,
        /// World-space torque.
        torque: Vec3,
    },
    /// Apply a centre impulse.
    Impulse(Vec3),
    /// Apply a world-space impulse at a world-space point, inducing linear and angular velocity change.
    ImpulseAtPoint {
        /// Linear impulse in world space.
        impulse: Vec3,
        /// Application point in world space.
        point: P,
    },
    /// Add torque for one tick.
    Torque(Vec3),
    /// Apply a world-frame angular impulse.
    AngularImpulse(Vec3),
    /// Replace the geometry of an attached shape (`None` targets the body's primary shape).
    SetShape {
        /// Optional target shape handle belonging to this body; `None` selects the primary shape.
        shape_id: Option<ShapeId>,
        /// Replacement collision geometry.
        shape: Shape3d,
    },
    /// Explicitly activate the owning island.
    Wake,
}
/// A single ordered ECS update targeting a reduced-coordinate articulation link.
#[cfg(feature = "articulation")]
#[derive(Clone, Debug)]
#[non_exhaustive]
pub enum ArticulationWrite3d<P = Vec3> {
    /// Apply a world-space point impulse and an independent angular impulse to the link,
    /// waking the owning articulation tree on success.
    ImpulseAtPoint {
        /// Linear impulse in world space.
        linear: Vec3,
        /// Pure angular impulse in world space.
        angular: Vec3,
        /// Application point in world space.
        point: P,
    },
    /// Explicitly activate the owning articulation tree.
    Wake,
}
#[derive(Clone, Debug)]
enum CommandEntry3d<P> {
    Body(BodyRef3d, BodyWrite3d<P>),
    #[cfg(feature = "articulation")]
    Articulation(ArticulationLinkId, ArticulationWrite3d<P>),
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
    writes: Vec<CommandEntry3d<P>>,
    resolved: Vec<BodyId>,
    staged: Vec<BodyId>,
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
        self.writes.push(CommandEntry3d::Body(id.into(), op));
    }
    /// Append an ordered impulse or wake update targeting an articulation link.
    #[cfg(feature = "articulation")]
    pub fn push_articulation(&mut self, id: ArticulationLinkId, op: ArticulationWrite3d<P>) {
        self.writes.push(CommandEntry3d::Articulation(id, op));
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
impl<P> BodySim3d<P> {
    pub(super) fn add_continuous_load(&mut self, force: Vec3, torque: Vec3) {
        self.force = (self.force + force).flush_subnormal();
        self.torque = (self.torque + torque).flush_subnormal();
    }
}
impl<P: WorldPos3> World3dCore<P> {
    fn preflight_batch(&mut self, buffers: &[CommandBuffer3d<P>], creates: usize) -> Res {
        let mut plan = ::core::mem::take(&mut self.pools.plan);
        plan.clear();
        for i in next_indices(&self.s.ids.body).take(creates) {
            plan.bodies.push(i / 256);
            plan.users.push(i / 512);
        }
        for buffer in buffers {
            for entry in &buffer.writes {
                let (id, op) = match entry {
                    CommandEntry3d::Body(id, op) => (id, op),
                    #[cfg(feature = "articulation")]
                    CommandEntry3d::Articulation(_, _) => continue,
                };
                let BodyRef3d::Live(id) = *id else { continue };
                let slot = self.s.slot(id)?;
                plan.wake(&self.s, slot)?;
                match op {
                    BodyWrite3d::Pose(p, q) => {
                        if let Some(list) = self.broad.supports.get(id.index as usize) {
                            for &key in list {
                                plan.wake(&self.s, self.s.slot(key)?)?;
                            }
                        }
                        if slot.set_index == SET_STATIC {
                            let mut sim = *self.s.sim(slot);
                            plan.body(&self.s, &sim)?;
                            self.collect_static_body(sim)?;
                            sim.position = *p;
                            sim.rotation = rotation(*q)?;
                            self.append_static_body(sim)?;
                            for &key in &self.broad.wakes.bodies {
                                plan.wake(&self.s, self.s.slot(key)?)?;
                            }
                        }
                    }
                    BodyWrite3d::SetShape { shape_id, shape } => {
                        let sim = *self.s.sim(slot);
                        plan.body(&self.s, &sim)?;
                        if slot.set_index == SET_STATIC {
                            if let Some(list) = self.broad.supports.get(id.index as usize) {
                                for &key in list {
                                    plan.wake(&self.s, self.s.slot(key)?)?;
                                }
                            }
                            let sid = match *shape_id {
                                Some(sid) => sid,
                                None => sim.head.ok_or(BAD)?,
                            };
                            let mut d = self.s.shape(sid)?.data().clone();
                            d.shape = shape.clone();
                            self.broad.wakes.clear();
                            if matches!(d.shape.baked(), Shape3d::HalfSpace(_)) {
                                self.collect_plane(sim, &d);
                            } else if !d.shape.is_empty() {
                                self.collect_aabb(
                                    proxy_bounds(&sim, &d, self.s.config.speculative_distance),
                                    d.filter,
                                );
                            }
                            for &key in &self.broad.wakes.bodies {
                                plan.wake(&self.s, self.s.slot(key)?)?;
                            }
                        }
                    }
                    _ => {}
                }
            }
        }
        let result = plan.check(self);
        self.pools.plan = plan;
        result
    }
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
            for entry in &b.writes {
                let (id, op) = match entry {
                    CommandEntry3d::Body(id, op) => (id, op),
                    #[cfg(feature = "articulation")]
                    CommandEntry3d::Articulation(link, op) => {
                        self.s.trees.validate_write(*link, op)?;
                        continue;
                    }
                };
                let (ty, k, live_id) = match *id {
                    BodyRef3d::Live(i) => {
                        let s = self.s.editable(i)?;
                        check(s.set_index != SET_DISABLED)?;
                        let k = i.index as usize;
                        self.pools.writes[k].get_or_insert((
                            *self.s.sim(s),
                            self.s.state(s),
                            s.locked_axes().0,
                        ));
                        (s.body_type(), k, Some(i))
                    }
                    BodyRef3d::Deferred(i) => {
                        (b.creates.get(i).ok_or(BAD)?.body_type, base + i, None)
                    }
                };
                let (mut sim, mut state, bits) = self.pools.writes[k].ok_or(BAD)?;
                match op {
                    Pose(p, q) => {
                        finite(valid_pos(*p))?;
                        let q = rotation(*q)?;
                        self.validate_pose(&sim, *p, q)?;
                        sim.position = *p;
                        sim.rotation = q;
                        sim.target = None;
                    }
                    Target(p, q) => {
                        check(ty == BodyType::Kinematic)?;
                        sim.target = Some(self.locked_target(&sim, bits, *p, *q)?);
                    }
                    Velocity(v, w) => {
                        finite(v.is_finite() && w.is_finite())?;
                        check(ty != BodyType::Static)?;
                        state.lin_vel = mask(*v, bits);
                        state.ang_vel = mask(*w, bits >> 3);
                    }
                    ContinuousLoad { force, torque } => {
                        check(ty == BodyType::Dynamic)?;
                        finite(force.is_finite() && torque.is_finite())?;
                        sim.add_continuous_load(*force, *torque);
                        finite(sim.force.is_finite() && sim.torque.is_finite())?;
                    }
                    Force(v) | Torque(v) | Impulse(v) | AngularImpulse(v) => {
                        finite(v.is_finite())?;
                        check(ty == BodyType::Dynamic)?;
                        match op {
                            Force(v) => sim.force += *v,
                            Torque(v) => sim.torque += *v,
                            Impulse(v) => state.lin_vel += product(*v, sim.rigid(bits).inv_mass),
                            AngularImpulse(v) => {
                                state.ang_vel += sim.rigid(bits).inv_i.mul_vec3(*v)
                            }
                            _ => {}
                        }
                        finite(
                            sim.force.is_finite()
                                && sim.torque.is_finite()
                                && state.lin_vel.is_finite()
                                && state.ang_vel.is_finite(),
                        )?;
                    }
                    ImpulseAtPoint { impulse, point } => {
                        finite(impulse.is_finite() && valid_pos(*point))?;
                        check(ty == BodyType::Dynamic)?;
                        let lever = point.sub_to_f32(sim.com());
                        let r = sim.rigid(bits);
                        state.lin_vel += product(*impulse, r.inv_mass);
                        state.ang_vel += r.inv_i.mul_vec3(lever.cross(*impulse));
                        finite(
                            lever.is_finite()
                                && state.lin_vel.is_finite()
                                && state.ang_vel.is_finite(),
                        )?;
                    }
                    SetShape { shape_id, shape } => {
                        let owner = live_id.ok_or(BAD)?;
                        let sid = match *shape_id {
                            Some(sid) => {
                                check(self.s.shape(sid)?.owner == owner)?;
                                sid
                            }
                            None => sim.head.ok_or(BAD)?,
                        };
                        check(
                            !matches!(shape.baked(), Shape3d::HalfSpace(_) | Shape3d::Empty(_))
                                || !self
                                    .s
                                    .ids
                                    .compounds
                                    .0
                                    .iter()
                                    .any(|c| c.shapes.iter().flatten().any(|&x| x == sid)),
                        )?;
                        let mut d = self.s.shape(sid)?.data().clone();
                        d.shape = shape.clone();
                        validate_shape(&mut d, ty)?;
                        self.validate_bounds(&sim, &d)?;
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
        if self.limits.is_some() {
            self.preflight_batch(buffers, count - self.body_count())?;
        }
        for b in buffers.iter_mut() {
            b.staged.clear();
            b.staged
                .try_reserve(b.creates.len())
                .map_err(|_| PhysicsError::CapacityExceeded)?;
        }
        self.transaction(|world| {
            for b in buffers.iter_mut() {
                for &d in &b.creates {
                    b.staged.push(world.create_body(d)?);
                }
                for entry in &b.writes {
                    let (id, op) = match entry {
                        CommandEntry3d::Body(id, op) => (id, op),
                        #[cfg(feature = "articulation")]
                        CommandEntry3d::Articulation(link, op) => {
                            match op {
                                ArticulationWrite3d::ImpulseAtPoint {
                                    linear,
                                    angular,
                                    point,
                                } => world.apply_articulation_link_impulse(
                                    *link, *point, *linear, *angular,
                                )?,
                                ArticulationWrite3d::Wake => {
                                    world.wake_articulation(link.articulation())?;
                                }
                            }
                            continue;
                        }
                    };
                    let id = match *id {
                        BodyRef3d::Live(id) => id,
                        BodyRef3d::Deferred(i) => *b.staged.get(i).ok_or(BAD)?,
                    };
                    match op {
                        Pose(p, q) => world.set_body_transform(id, *p, *q)?,
                        Target(p, q) => world.set_kinematic_target(id, *p, *q)?,
                        Velocity(v, w) => {
                            world.set_body_linear_velocity(id, *v)?;
                            world.set_body_angular_velocity(id, *w)?;
                        }
                        ContinuousLoad { force, torque } => {
                            if world.s.slot(id)?.set_index >= FIRST_SLEEPING_SET {
                                world.wake_body(id)?;
                            }
                            let slot = world.s.slot(id)?;
                            world.s.sim_mut(slot).add_continuous_load(*force, *torque);
                        }
                        Force(v) => world.apply_force(id, *v)?,
                        Torque(v) => world.apply_torque(id, *v)?,
                        Impulse(v) => world.apply_impulse(id, *v)?,
                        ImpulseAtPoint { impulse, point } => {
                            world.apply_impulse_at_point(id, *impulse, *point)?;
                        }
                        AngularImpulse(v) => world.apply_angular_impulse(id, *v)?,
                        SetShape { shape_id, shape } => {
                            let sid = match *shape_id {
                                Some(sid) => {
                                    check(world.s.shape(sid)?.owner == id)?;
                                    sid
                                }
                                None => world.s.sim(world.s.slot(id)?).head.ok_or(BAD)?,
                            };
                            world.replace_shape(sid, shape.clone())?;
                        }
                        Wake => world.wake_body(id)?,
                    }
                }
            }
            Ok(())
        })?;
        for b in buffers {
            ::core::mem::swap(&mut b.resolved, &mut b.staged);
            b.creates.clear();
            b.writes.clear();
        }
        Ok(())
    }
}

#[derive(Default)]
pub(super) struct WritePlan {
    bodies: Vec<usize>,
    shapes: Vec<usize>,
    users: Vec<usize>,
}
impl WritePlan {
    pub(super) fn clear(&mut self) {
        self.bodies.clear();
        self.shapes.clear();
        self.users.clear();
    }
    pub(super) fn slot(&mut self, id: BodyId) {
        self.bodies.push(id.index as usize / 256);
    }
    pub(super) fn body<P: WorldPos3>(&mut self, s: &State<P>, b: &BodySim3d<P>) -> Res {
        self.slot(b.id);
        let mut cursor = b.head;
        while let Some(id) = cursor {
            self.shapes.push(id.index as usize / 256);
            cursor = s.shape(id)?.next;
        }
        Ok(())
    }
    pub(super) fn wake<P: WorldPos3>(&mut self, s: &State<P>, slot: BodySlot) -> Res {
        if slot.set_index >= FIRST_SLEEPING_SET {
            let slab = s.sets.sleeping_directory()[(slot.set_index - FIRST_SLEEPING_SET) as usize]
                .as_ref()
                .ok_or(BAD)?;
            for b in &slab.bodies {
                self.body(s, b)?;
            }
        }
        Ok(())
    }
    pub(super) fn check<P: WorldPos3>(&mut self, w: &mut World3dCore<P>) -> Res {
        w.prepare_query_write();
        check_pages(
            &mut self.bodies,
            &mut w.s.slots,
            &mut w.pools.cow.body,
            w.pages,
        )?;
        check_pages(
            &mut self.shapes,
            &mut w.s.shapes,
            &mut w.pools.cow.shape,
            w.pages,
        )?;
        check_pages(
            &mut self.users,
            &mut w.s.users,
            &mut w.pools.cow.user,
            w.pages,
        )
    }
}
// An empty cache accepts only unique writes. Probe the remaining, distinct
// pages on a disposable directory so an exhausted pool never detaches live data.
fn check_pages<T: Clone + Default, const N: usize>(
    pages: &mut Vec<usize>,
    data: &mut PagedCowVec<T, N>,
    pool: &mut CowPagePool<T, N>,
    limit: usize,
) -> Res {
    pages.sort_unstable();
    pages.dedup();
    let mut empty = CowPagePool::default();
    pages.retain(|&p| !matches!(data.try_get_mut_pooled(p * N, &mut empty), Ok(Some(_))));
    if pages.is_empty() {
        return Ok(());
    }
    if pages.len() > limit {
        return Err(PhysicsError::CapacityExceeded);
    }
    let mut probe = data.clone();
    let result = pages
        .iter()
        .try_for_each(|p| pooled(&mut probe, p * N, pool, true).map(|_| ()));
    probe.recycle_into(pool);
    result
}

#[test]
fn invalid_sleep_in_middle_preserves_entire_batch_for_retry() {
    let mut w = World3d::new();
    let before = w.state_digest(DigestMode::ExactInternal).unwrap();
    let mut buffers = [CommandBuffer3d::default()];
    let refs = [0., 1., 2.].map(|x| buffers[0].create_body(BodyDesc3d::dynamic_at(Vec3::X * x)));
    buffers[0].push(refs[2], BodyWrite3d::Velocity(Vec3::Y, Vec3::ZERO));
    for ty in [BodyType::Static, BodyType::Kinematic, BodyType::Dynamic] {
        let desc = &mut buffers[0].creates[1];
        desc.body_type = ty;
        desc.enable_sleep = ty != BodyType::Dynamic;
        desc.start_asleep = true;
        assert_eq!(w.create_body(*desc), Err(PhysicsError::InvalidParameter));
        assert_eq!(
            w.apply_batch_ordered(&mut buffers),
            Err(PhysicsError::InvalidParameter)
        );
        assert_eq!(w.body_count(), 0);
        assert_eq!(w.state_digest(DigestMode::ExactInternal).unwrap(), before);
        assert_eq!(buffers[0].creates.len(), 3);
        assert_eq!(buffers[0].writes.len(), 1);
        assert!(refs.iter().all(|r| buffers[0].resolve(*r).is_none()));
    }
    buffers[0].creates[1].start_asleep = false;
    w.apply_batch_ordered(&mut buffers).unwrap();
    assert_eq!(w.body_count(), 3);
    assert_eq!(
        w.body_velocity(buffers[0].resolve(refs[2]).unwrap())
            .unwrap()
            .0,
        Vec3::Y
    );
}
