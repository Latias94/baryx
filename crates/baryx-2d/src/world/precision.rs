//! Position precision and authoritative transforms for the shared simulation.
use super::*;
mod sealed {
    use super::*;
    pub trait Sealed: Sized {
        fn pose(local: Transform2, history: &[DVec2], previous: bool) -> Self::Transform
        where
            Self: WorldPos2;
        fn center(local: Vec2, history: &[DVec2], offset: Vec2) -> Self;
        fn create(world: &mut World2dCore<Self>, desc: BodyDesc2d) -> Result<BodyId, PhysicsError>
        where
            Self: WorldPos2;
        fn sync(
            world: &mut World2dCore<Self>,
            id: BodyId,
            tf: Self::Transform,
            teleported: bool,
        ) -> Result<(), PhysicsError>
        where
            Self: WorldPos2;
        fn publish(world: &mut World2dCore<Self>)
        where
            Self: WorldPos2;
        fn translate(world: &mut World2dCore<Self>, delta: Self) -> Result<(), PhysicsError>
        where
            Self: WorldPos2;
    }
}
/// Sealed position types supported by the 2D solver. Velocities and rotations remain f32.
pub trait WorldPos2:
    sealed::Sealed + Copy + Default + core::fmt::Debug + Send + Sync + 'static
{
    /// Additional position storage per solver row. Empty for local f32 positions.
    type History: Copy + Default + core::fmt::Debug + AsRef<[DVec2]> + AsMut<[DVec2]> + Send + Sync;
    /// Whether authoritative positions use double precision.
    const DOUBLE: bool;
    /// Widen an absolute position.
    fn to_dvec2(self) -> DVec2;
    /// Split an authoritative transform into position and rotation.
    fn pose_parts(tf: Self::Transform) -> (Self, Rot2);
    /// Pose in the selected coordinate type.
    type Transform: Copy + core::fmt::Debug + Send + Sync;
}
impl WorldPos2 for Vec2 {
    type History = [DVec2; 0];
    const DOUBLE: bool = false;
    fn to_dvec2(self) -> DVec2 {
        self.into()
    }
    fn pose_parts(tf: Self::Transform) -> (Self, Rot2) {
        (tf.p, tf.q)
    }
    type Transform = Transform2;
}
impl sealed::Sealed for Vec2 {
    fn pose(local: Transform2, _: &[DVec2], _: bool) -> Transform2 {
        local
    }
    fn center(local: Vec2, _: &[DVec2], _: Vec2) -> Self {
        local
    }
    fn create(world: &mut World2d, desc: BodyDesc2d) -> Result<BodyId, PhysicsError> {
        world.local_create_body(desc)
    }
    fn sync(
        world: &mut World2d,
        id: BodyId,
        tf: Transform2,
        teleported: bool,
    ) -> Result<(), PhysicsError> {
        world.local_sync_body_transform(id, tf, None, teleported)
    }
    fn publish(_: &mut World2d) {}
    fn translate(world: &mut World2d, delta: Self) -> Result<(), PhysicsError> {
        world.shift_local(delta)
    }
}
#[cfg(feature = "f64-world")]
impl WorldPos2 for DVec2 {
    type History = [DVec2; 2];
    const DOUBLE: bool = true;
    fn to_dvec2(self) -> DVec2 {
        self
    }
    fn pose_parts(tf: Self::Transform) -> (Self, Rot2) {
        (tf.p, tf.q)
    }
    type Transform = WorldTransform2F64;
}
#[cfg(feature = "f64-world")]
impl sealed::Sealed for DVec2 {
    fn pose(local: Transform2, history: &[DVec2], previous: bool) -> WorldTransform2F64 {
        WorldTransform2F64 {
            p: history[usize::from(previous)],
            q: local.q,
        }
    }
    fn center(_: Vec2, history: &[DVec2], offset: Vec2) -> Self {
        history[0].offset(offset)
    }
    fn create(world: &mut World2dF64, desc: BodyDesc2d) -> Result<BodyId, PhysicsError> {
        world.create_body_f64(world.origin.offset(desc.position), desc)
    }
    fn sync(
        world: &mut World2dF64,
        id: BodyId,
        tf: WorldTransform2F64,
        teleported: bool,
    ) -> Result<(), PhysicsError> {
        world.sync_body_transform_f64(id, tf, teleported)
    }
    fn publish(world: &mut World2dF64) {
        world.publish_moves_f64();
    }
    fn translate(world: &mut World2dF64, delta: Self) -> Result<(), PhysicsError> {
        world.change_frame(world.origin, delta)
    }
}
impl<P: WorldPos2> storage::World2d<P> {
    // Compose before narrowing so a large fixture offset can cancel the body position.
    pub(super) fn fixture_position(&self, s: &ShapeRecord2d) -> DVec2 {
        let i = s.body_id.index as usize;
        let q = self.bodies[i].transform.q;
        let p = s.local_transform.p;
        let (c, sin) = (f64::from(q.cos), f64::from(q.sin));
        let (x, y) = (f64::from(p.x), f64::from(p.y));
        self.bodies.position(i) + DVec2::new(c * x - sin * y, sin * x + c * y)
    }
    pub(super) fn fixture_transform(&self, s: &ShapeRecord2d) -> Transform2 {
        let tf = self.bodies[s.body_id.index as usize].transform;
        if P::DOUBLE {
            Transform2 {
                p: self.fixture_position(s).sub_to_f32(self.origin.to_dvec2()),
                q: tf.q * s.local_transform.q,
            }
        } else {
            compose_transform_2d(tf, s.local_transform)
        }
    }
    /// Create a rigid body. The descriptor position is relative to the solver origin.
    pub fn create_body(&mut self, desc: BodyDesc2d) -> Result<BodyId, PhysicsError> {
        P::create(self, desc)
    }
    /// Current authoritative pose of this generation.
    pub fn body_transform(&self, id: BodyId) -> Option<P::Transform> {
        let local = self.body_local_transform(id)?;
        Some(P::pose(
            local,
            self.bodies.history(id.index as usize),
            false,
        ))
    }
    /// Authoritative pose before the last integration.
    pub fn body_prev_transform(&self, id: BodyId) -> Option<P::Transform> {
        if !self.body_ids.is_valid(id.index, id.generation) {
            return None;
        }
        let i = id.index as usize;
        Some(P::pose(
            self.bodies[i].prev_transform,
            self.bodies.history(i),
            true,
        ))
    }
    /// World center of mass, inverse mass vector and inverse rotational inertia.
    pub fn body_mobility_world(&self, id: BodyId) -> Option<(P, Vec2, f32)> {
        if !self.body_ids.is_valid(id.index, id.generation) {
            return None;
        }
        let i = id.index as usize;
        let b = &self.bodies[i];
        let center = P::center(
            b.world_center,
            self.bodies.history(i),
            b.transform.q.rotate(b.local_center),
        );
        if b.disabled || b.quarantined {
            return Some((center, Vec2::ZERO, 0.));
        }
        Some((center, b.mobility(), b.inv_inertia))
    }
    /// Teleport to an authoritative position and wake the body.
    pub fn set_body_transform(&mut self, id: BodyId, tf: P::Transform) -> Result<(), PhysicsError> {
        self.sync_body_transform(id, tf, true)
    }
    /// Apply an authoritative pose, preserving contact history on ordinary motion.
    pub fn sync_body_transform(
        &mut self,
        id: BodyId,
        tf: P::Transform,
        teleported: bool,
    ) -> Result<(), PhysicsError> {
        P::sync(self, id, tf, teleported)
    }
    /// Visit live handles and authoritative poses in slot order, including sleeping bodies.
    pub fn visit_bodies(&self, mut visit: impl FnMut(BodyId, P::Transform)) {
        for (i, b) in self.bodies.iter().enumerate() {
            if self.body_slots.get(i).is_some_and(|s| s.is_alive())
                && let Some(g) = self.body_ids.generation_of(i as u32)
            {
                visit(
                    BodyId::from_raw(i as u32, g),
                    P::pose(b.transform, self.bodies.history(i), false),
                );
            }
        }
    }
    /// Solver origin in absolute coordinates.
    pub fn local_origin(&self) -> DVec2 {
        self.origin.to_dvec2()
    }
    /// Subtract delta from all authoritative positions, targets and published moves.
    pub fn shift_origin(&mut self, delta: P) -> Result<(), PhysicsError> {
        P::translate(self, delta)
    }
}
#[cfg(feature = "f64-world")]
use baryx_foundation::math::canonicalize_zero_f64;
#[cfg(feature = "f64-world")]
pub(super) fn canonical_position(p: DVec2) -> DVec2 {
    DVec2::new(canonicalize_zero_f64(p.x), canonicalize_zero_f64(p.y))
}

#[cfg(feature = "f64-world")]
impl World2dF64 {
    /// Creates a hybrid 2D world anchored at `origin: DVec2` (e.g. `100_000_000.0` m).
    pub fn try_with_origin(
        origin: DVec2,
        gravity: Vec2,
        config: SolverConfig,
    ) -> Result<Self, PhysicsError> {
        if !origin.is_finite() {
            return Err(PhysicsError::NonFinite);
        }
        Ok(Self {
            origin: canonical_position(origin),
            ..Self::try_with_config(gravity, config)?
        })
    }

    /// Active floating world origin (`DVec2`).
    #[inline(always)]
    pub const fn origin(&self) -> DVec2 {
        self.origin
    }
    /// Creates a body using an `f64` world position, storing the authoritative `DVec2` and
    /// converting to local `f32` relative to [`Self::origin`].
    pub fn create_body_f64(
        &mut self,
        world_pos: DVec2,
        mut desc: BodyDesc2d,
    ) -> Result<BodyId, PhysicsError> {
        if !world_pos.is_finite() {
            return Err(PhysicsError::NonFinite);
        }
        let world_pos = canonical_position(world_pos);
        desc.position = world_pos.sub_to_f32(self.origin);
        let id = self.local_create_body(desc)?;
        self.init_position(id, world_pos);
        Ok(id)
    }
    pub(super) fn init_position(&mut self, id: BodyId, world_pos: DVec2) {
        let world_pos = canonical_position(world_pos);
        let idx = id.index as usize;
        self.bodies.history_mut(idx).fill(world_pos);
    }

    /// Teleports `body_id` to an authoritative `f64` world transform.
    pub fn set_body_transform_f64(
        &mut self,
        body_id: BodyId,
        transform: WorldTransform2F64,
    ) -> Result<(), PhysicsError> {
        self.sync_body_transform_f64(body_id, transform, true)
    }

    /// Apply an authoritative pose, preserving contact history on ordinary motion.
    pub fn sync_body_transform_f64(
        &mut self,
        body_id: BodyId,
        transform: WorldTransform2F64,
        teleported: bool,
    ) -> Result<(), PhysicsError> {
        if !transform.p.is_finite() || !transform.q.is_finite() {
            return Err(PhysicsError::NonFinite);
        }
        let local_tf = Transform2 {
            p: transform.p.sub_to_f32(self.origin),
            q: transform.q,
        };
        self.local_sync_body_transform(
            body_id,
            local_tf,
            Some(canonical_position(transform.p)),
            teleported,
        )
    }

    /// Returns the authoritative `f64` world transform of `body_id`.
    #[inline]
    pub fn body_transform_f64(&self, body_id: BodyId) -> Option<WorldTransform2F64> {
        self.body_transform(body_id)
    }
    /// Published absolute poses for bodies that moved during the last step.
    pub fn moved_bodies(&self) -> &[BodyMoveRecord2d<WorldTransform2F64>] {
        &self.moves
    }
    /// Visit live handles and authoritative `f64` poses, including disabled and sleeping bodies.
    pub fn visit_bodies_f64(&self, f: impl FnMut(BodyId, WorldTransform2F64)) {
        self.visit_bodies(f)
    }

    /// Advances the local solver floating origin by `delta` (`origin <- origin + delta`).
    ///
    /// Authoritative world positions remain unchanged. See [Self::set_origin].
    ///
    /// # Errors
    ///
    /// Returns [`PhysicsError::NonFinite`] if `delta`, `origin + delta`, or any rebased local
    /// coordinate overflows `f32`.
    pub fn rebase_local_origin(&mut self, delta: DVec2) -> Result<(), PhysicsError> {
        self.set_origin(self.origin + delta)
    }

    /// Rebases the internal `f32` local solver frame to an absolute floating origin `new_origin`,
    /// rebuilding local coordinates directly from authoritative `f64` world positions without
    /// accumulating drift and synchronizing query BVHs.
    ///
    /// # Errors
    ///
    /// Returns [`PhysicsError::NonFinite`] if `new_origin`, the origin delta, or any rebased
    /// local body, contact, or move coordinate overflows `f32`.
    pub fn set_origin(&mut self, new_origin: DVec2) -> Result<(), PhysicsError> {
        self.change_frame(new_origin, DVec2::ZERO)
    }
    fn change_frame(&mut self, new_origin: DVec2, shift: DVec2) -> Result<(), PhysicsError> {
        let new_origin = canonical_position(new_origin);
        let shifted = |p: DVec2| canonical_position(p - shift);
        let project = |p: DVec2| shifted(p).sub_to_f32(new_origin);
        if !shift.is_finite()
            || self.moves.iter().any(|m| {
                !shifted(m.prev_transform.p).is_finite() || !shifted(m.transform.p).is_finite()
            })
        {
            return Err(PhysicsError::NonFinite);
        }
        if !new_origin.is_finite() {
            return Err(PhysicsError::NonFinite);
        }
        for idx in 0..self.bodies.len() {
            if self.body_slots.get(idx).is_some_and(|s| s.is_alive())
                && !self.bodies[idx].quarantined
            {
                let wp = shifted(self.bodies.position(idx));
                let local_p = wp.sub_to_f32(new_origin);
                let b = &self.bodies[idx];
                self.validate_pose_bounds(idx, local_p, b.transform.q, Some(wp - new_origin))?;
                if !shifted(self.bodies.previous(idx)).is_finite()
                    || !local_p.is_finite()
                    || !project(self.bodies.previous(idx)).is_finite()
                    || !(local_p + b.transform.q.rotate(b.local_center)).is_finite()
                {
                    return Err(PhysicsError::NonFinite);
                }
            }
        }
        let delta = if shift == DVec2::ZERO {
            new_origin.sub_to_f32(self.origin)
        } else {
            shift.sub_to_f32(DVec2::ZERO)
        };
        if !delta.is_finite() {
            return Err(PhysicsError::NonFinite);
        }
        if self.targets.iter().any(|t| !project(t.world).is_finite()) {
            return Err(PhysicsError::NonFinite);
        }

        self.rebase_publications(delta, shift != DVec2::ZERO, |moves, i, m| {
            if let Some(record) = moves.get(i) {
                (
                    project(record.prev_transform.p),
                    project(record.transform.p),
                )
            } else {
                (m.prev_transform.p - delta, m.transform.p - delta)
            }
        })?;
        for t in &mut self.targets {
            t.world = shifted(t.world);
            t.local.p = t.world.sub_to_f32(new_origin);
        }
        for idx in 0..self.bodies.len() {
            if self.body_slots.get(idx).is_some_and(|s| s.is_alive())
                && !self.bodies[idx].quarantined
            {
                let wp = shifted(self.bodies.position(idx));
                let local_p = wp.sub_to_f32(new_origin);
                let h = self.bodies.history_mut(idx);
                h[0] = wp;
                h[1] = shifted(h[1]);
                let local_prev = h[1].sub_to_f32(new_origin);
                let b = &mut self.bodies[idx];

                b.transform.p = local_p;
                b.prev_transform.p = local_prev;
                b.world_center = local_p + b.transform.q.rotate(b.local_center);
            }
        }
        for m in &mut self.moves {
            m.transform.p = shifted(m.transform.p);
            m.prev_transform.p = shifted(m.prev_transform.p);
        }
        self.origin = new_origin;
        self.refresh_all_proxies();
        self.static_bvh_dirty = true;
        self.sleeping_bvh_dirty = true;
        self.awake_bvh_dirty = true;
        self.sync_queries()?;
        Ok(())
    }

    /// Published moves in absolute world coordinates, independent of the floating origin.
    pub fn moved_bodies_f64(&self) -> &[BodyMoveRecord2d<WorldTransform2F64>] {
        &self.moves
    }
    pub(super) fn publish_moves_f64(&mut self) {
        self.moves.clear();
        self.moves.extend(self.moved_bodies.iter().map(|m| {
            let i = m.body_id.index as usize;
            BodyMoveRecord2d {
                body_id: m.body_id,
                user_data: m.user_data,
                prev_transform: WorldTransform2F64 {
                    p: self.bodies.previous(i),
                    q: m.prev_transform.q,
                },
                transform: WorldTransform2F64 {
                    p: self.bodies.position(i),
                    q: m.transform.q,
                },
                linear_velocity: m.linear_velocity,
                angular_velocity: m.angular_velocity,
                fell_asleep: m.fell_asleep,
                teleported: m.teleported,
                woke_up: m.woke_up,
            }
        }));
    }
}
