//! Additive hybrid double-precision (`f64` world positions, `f32` local solver) 2D world.

use super::*;
use baryx_foundation::math::canonicalize_zero_f64;

pub(super) fn canonical_position(p: DVec2) -> DVec2 {
    DVec2::new(canonicalize_zero_f64(p.x), canonicalize_zero_f64(p.y))
}

/// Zero-allocation rollback snapshot for [`World2dF64`].
#[derive(Clone, Debug, Default)]
pub struct World2dF64Snapshot {
    pub(super) origin: DVec2,
    pub(super) world_positions: Vec<DVec2>,
    pub(super) inner: World2dSnapshot,
}

impl RollbackSnapshot for World2dF64Snapshot {
    #[inline(always)]
    fn step_index(&self) -> u64 {
        self.inner.step_index()
    }
}

/// Additive hybrid double-precision (`f64` world position, `f32` local SIMD solver) 2D world
/// enabled strictly by `feature = "f64-world"` (ADR-0002).
///
/// Stores authoritative `DVec2` world positions per body so arbitrary repeated
/// [`Self::shift_origin`] / [`Self::set_origin`] floating-origin rebasing (`0 -> 1e8 -> 0`) is
/// 100% lossless without shifting authoritative world coordinates.
///
/// Implements `Deref<Target = World2d>` for read-only local-space queries and inspection helpers
/// while shadowing spatial accessors (`body_transform`, `body_mobility_world`, `query_view`,
/// `debug_draw_relative_to`, `query_buoyancy`, etc.) with authoritative `f64` variants.
#[derive(Clone, Debug)]
pub struct World2dF64 {
    pub(super) origin: DVec2,
    pub(super) world_positions: Vec<DVec2>,
    pub(super) previous: Vec<DVec2>,
    pub(super) moves: Vec<BodyMoveRecord2d<WorldTransform2F64>>,
    pub(super) inner: World2d,
}

impl Default for World2dF64 {
    fn default() -> Self {
        Self::new()
    }
}

impl World2dF64 {
    /// Previous pose in absolute coordinates.
    pub fn body_prev_transform(&self, id: BodyId) -> Option<WorldTransform2F64> {
        let prev = self.inner.body_prev_transform(id)?;
        let current = self.inner.body_transform(id)?;
        let p = self.moves.iter().find(|m| m.body_id == id).map_or_else(
            || self.world_positions[id.index as usize].offset(prev.p - current.p),
            |m| m.prev_transform.p,
        );
        Some(WorldTransform2F64 { p, q: prev.q })
    }

    /// Creates an empty hybrid `f64`-position 2D physics world anchored at `(0.0, 0.0)`.
    pub fn new() -> Self {
        Self {
            origin: DVec2::ZERO,
            world_positions: Vec::new(),
            previous: Vec::new(),
            moves: Vec::new(),
            inner: World2d::new(),
        }
    }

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
            world_positions: Vec::new(),
            previous: Vec::new(),
            moves: Vec::new(),
            inner: World2d::try_with_config(gravity, config)?,
        })
    }

    /// Active floating world origin (`DVec2`).
    #[inline(always)]
    pub const fn origin(&self) -> DVec2 {
        self.origin
    }

    /// Current fixed simulation tick index.
    #[inline(always)]
    pub const fn step_index(&self) -> u64 {
        self.inner.step_index()
    }

    /// Current solver configuration.
    pub const fn config(&self) -> &SolverConfig {
        self.inner.config()
    }

    /// Validates and replaces the local solver configuration atomically.
    pub fn set_config(&mut self, config: SolverConfig) -> Result<(), PhysicsError> {
        self.inner.set_config(config)
    }

    /// Canonically ordered events from the last completed step.
    pub fn events(&self) -> &StepEvents {
        self.inner.events()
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
        let id = self.inner.create_body(desc)?;
        let idx = id.index as usize;
        if self.world_positions.len() <= idx {
            self.world_positions.resize(idx + 1, DVec2::ZERO);
        }
        self.world_positions[idx] = world_pos;
        Ok(id)
    }

    /// Destroys a body and its attached shapes/joints.
    #[inline]
    pub fn destroy_body(&mut self, body_id: BodyId) -> Result<(), PhysicsError> {
        self.inner.destroy_body(body_id)?;
        let idx = body_id.index as usize;
        if idx < self.world_positions.len() {
            self.world_positions[idx] = DVec2::ZERO;
        }
        Ok(())
    }

    /// Attaches a shape to `body_id`.
    #[inline]
    pub fn attach_shape(
        &mut self,
        body_id: BodyId,
        desc: ShapeDesc2d,
    ) -> Result<ShapeId, PhysicsError> {
        self.inner.attach_shape(body_id, desc)
    }

    /// Creates a 2D constraint joint between two bodies.
    #[inline]
    pub fn create_joint(
        &mut self,
        desc: impl Into<crate::JointOptions2d>,
    ) -> Result<JointId, PhysicsError> {
        self.inner.create_joint(desc)
    }

    /// Destroys a previously created joint.
    #[inline]
    pub fn destroy_joint(&mut self, joint_id: JointId) -> Result<(), PhysicsError> {
        self.inner.destroy_joint(joint_id)
    }

    /// Updates shape friction, restitution, rolling resistance, and conveyor tangent speed in place
    /// without retiring existing contacts.
    #[inline]
    pub fn set_shape_material(
        &mut self,
        id: ShapeId,
        friction: f32,
        restitution: f32,
        rolling_resistance: f32,
        tangent_speed: f32,
    ) -> Result<(), PhysicsError> {
        self.inner
            .set_shape_material(id, friction, restitution, rolling_resistance, tangent_speed)
    }

    /// Toggles endpoint collision suppression on a live joint without destroying it.
    #[inline]
    pub fn set_joint_collide_connected(
        &mut self,
        id: JointId,
        collide_connected: bool,
    ) -> Result<(), PhysicsError> {
        self.inner
            .set_joint_collide_connected(id, collide_connected)
    }

    /// Updates per-shape friction and restitution [`baryx_core::CoefficientCombineRule`]s in place.
    #[inline]
    pub fn set_shape_combine_rules(
        &mut self,
        id: ShapeId,
        friction_rule: baryx_core::CoefficientCombineRule,
        restitution_rule: baryx_core::CoefficientCombineRule,
    ) -> Result<(), PhysicsError> {
        self.inner
            .set_shape_combine_rules(id, friction_rule, restitution_rule)
    }

    /// Installs or clears a world-level custom friction combiner callback.
    #[inline]
    pub fn set_friction_combiner(&mut self, combiner: Option<MaterialCombinerFn>) {
        self.inner.set_friction_combiner(combiner);
    }

    /// Installs or clears a world-level custom restitution combiner callback.
    #[inline]
    pub fn set_restitution_combiner(&mut self, combiner: Option<MaterialCombinerFn>) {
        self.inner.set_restitution_combiner(combiner);
    }

    /// Configures or clears a unified [`crate::joint::JointSpring2d`] on a live `Revolute`,
    /// `Prismatic`, or `Distance` joint.
    #[inline]
    pub fn set_joint_spring(
        &mut self,
        id: JointId,
        spring: Option<crate::joint::JointSpring2d>,
    ) -> Result<(), PhysicsError> {
        self.inner.set_joint_spring(id, spring)
    }

    /// Updates the target angle/translation/length of an active [`crate::joint::JointSpring2d`].
    #[inline]
    pub fn set_joint_spring_target(
        &mut self,
        id: JointId,
        target: f32,
    ) -> Result<(), PhysicsError> {
        self.inner.set_joint_spring_target(id, target)
    }

    /// Updates the maximum effort cap of an active [`crate::joint::JointSpring2d`].
    #[inline]
    pub fn set_joint_spring_limits(
        &mut self,
        id: JointId,
        max_effort: Option<f32>,
    ) -> Result<(), PhysicsError> {
        self.inner.set_joint_spring_limits(id, max_effort)
    }

    /// Sets or clears a hinge, slider, or wheel motor.
    #[inline]
    pub fn set_joint_drive(
        &mut self,
        id: JointId,
        drive: Option<JointDrive2d>,
    ) -> Result<(), PhysicsError> {
        self.inner.set_joint_drive(id, drive)
    }

    /// Updates distance bounds or optional hinge, slider, or wheel limits.
    #[inline]
    pub fn set_joint_limits(
        &mut self,
        id: JointId,
        limits: Option<(f32, f32)>,
    ) -> Result<(), PhysicsError> {
        self.inner.set_joint_limits(id, limits)
    }

    /// Updates frequency in Hz and dimensionless damping ratio of a live joint.
    #[inline]
    pub fn set_joint_softness(
        &mut self,
        id: JointId,
        hertz: f32,
        damping_ratio: f32,
    ) -> Result<(), PhysicsError> {
        self.inner.set_joint_softness(id, hertz, damping_ratio)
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
        self.inner
            .sync_body_transform(body_id, local_tf, teleported)?;
        let idx = body_id.index as usize;
        if self.world_positions.len() <= idx {
            self.world_positions.resize(idx + 1, DVec2::ZERO);
        }
        self.world_positions[idx] = canonical_position(transform.p);
        Ok(())
    }

    /// Returns the authoritative `f64` world transform of `body_id`.
    #[inline]
    pub fn body_transform_f64(&self, body_id: BodyId) -> Option<WorldTransform2F64> {
        let local = self.inner.body_transform(body_id)?;
        let p = self
            .world_positions
            .get(body_id.index as usize)
            .copied()
            .unwrap_or_else(|| self.origin.offset(local.p));
        Some(WorldTransform2F64 { p, q: local.q })
    }

    /// O(1) authoritative `f64` world-space center of mass, inverse mass vector, and inverse
    /// rotational inertia for a live body.
    ///
    /// Returns `Some((world_com, inv_mass_xy, inv_inertia))`, or `None` if `id` is not a live
    /// body handle. Static, kinematic, disabled, and quarantined bodies report zero mobility.
    #[inline]
    pub fn body_mobility_world(&self, id: BodyId) -> Option<(DVec2, Vec2, f32)> {
        if !self.inner.body_ids.is_valid(id.index, id.generation) {
            return None;
        }
        let idx = id.index as usize;
        let b = &self.inner.bodies[idx];
        let p = self
            .world_positions
            .get(idx)
            .copied()
            .unwrap_or_else(|| self.origin.offset(b.transform.p));
        let world_com = p.offset(b.transform.q.rotate(b.local_center));
        if b.disabled || b.quarantined {
            return Some((world_com, Vec2::ZERO, 0.0));
        }
        Some((world_com, Vec2::splat(b.inv_mass), b.inv_inertia))
    }

    /// Visit live handles and authoritative `f64` poses, including disabled and sleeping bodies.
    pub fn visit_bodies_f64(&self, mut f: impl FnMut(BodyId, WorldTransform2F64)) {
        for (i, b) in self.inner.bodies.iter().enumerate() {
            if self.inner.body_slots.get(i).is_some_and(|s| s.is_alive())
                && let Some(g) = self.inner.body_ids.generation_of(i as u32)
            {
                let p = self
                    .world_positions
                    .get(i)
                    .copied()
                    .unwrap_or_else(|| self.origin.offset(b.transform.p));
                f(
                    BodyId::from_raw(i as u32, g),
                    WorldTransform2F64 {
                        p,
                        q: b.transform.q,
                    },
                );
            }
        }
    }

    /// Add a source-owned collision exclusion.
    pub fn ignore_pair_in_layer(
        &mut self,
        a: BodyId,
        b: BodyId,
        layer: u8,
    ) -> Result<(), PhysicsError> {
        self.inner.ignore_pair_in_layer(a, b, layer)
    }
    /// Release a source-owned collision exclusion.
    pub fn unignore_pair_in_layer(
        &mut self,
        a: BodyId,
        b: BodyId,
        layer: u8,
    ) -> Result<(), PhysicsError> {
        self.inner.unignore_pair_in_layer(a, b, layer)
    }
    /// Suppress contacts and sweeps for two distinct bodies until removal or destruction.
    #[inline]
    pub fn ignore_body_pair(&mut self, a: BodyId, b: BodyId) -> Result<(), PhysicsError> {
        self.inner.ignore_body_pair(a, b)
    }

    /// Allow the pair again, subject to other filters and joint exclusions.
    #[inline]
    pub fn remove_ignored_body_pair(&mut self, a: BodyId, b: BodyId) -> Result<(), PhysicsError> {
        self.inner.remove_ignored_body_pair(a, b)
    }

    /// Allow or prevent automatic sleep on `id`, waking its island.
    #[inline]
    pub fn set_body_can_sleep(&mut self, id: BodyId, enabled: bool) -> Result<(), PhysicsError> {
        self.inner.set_body_can_sleep(id, enabled)
    }

    /// Toggle continuous bullet sweeps on `id`.
    #[inline]
    pub fn set_body_bullet(&mut self, id: BodyId, enabled: bool) -> Result<(), PhysicsError> {
        self.inner.set_body_bullet(id, enabled)
    }

    /// Set nonnegative linear and angular damping rates in inverse seconds.
    #[inline]
    pub fn set_body_damping(
        &mut self,
        id: BodyId,
        linear: f32,
        angular: f32,
    ) -> Result<(), PhysicsError> {
        self.inner.set_body_damping(id, linear, angular)
    }

    /// Set a finite multiplier for world gravity on `id`.
    #[inline]
    pub fn set_body_gravity_scale(&mut self, id: BodyId, scale: f32) -> Result<(), PhysicsError> {
        self.inner.set_body_gravity_scale(id, scale)
    }

    /// Override mass, local center, and central inertia until the next fixture mass rebuild.
    #[inline]
    pub fn set_body_mass_properties(
        &mut self,
        id: BodyId,
        mass: f32,
        center: Vec2,
        inertia: f32,
    ) -> Result<(), PhysicsError> {
        self.inner
            .set_body_mass_properties(id, mass, center, inertia)
    }

    /// Change mobility class and rebuild mass from fixtures on entry to dynamic mode.
    #[inline]
    pub fn set_body_type(&mut self, id: BodyId, ty: BodyType) -> Result<(), PhysicsError> {
        self.inner.set_body_type(id, ty)
    }

    /// Remove or restore a body in simulation and queries without changing its handles.
    #[inline]
    pub fn set_body_enabled(&mut self, id: BodyId, enabled: bool) -> Result<(), PhysicsError> {
        self.inner.set_body_enabled(id, enabled)
    }

    /// Advances the local solver floating origin by `delta` (`origin <- origin + delta`).
    ///
    /// Unlike [`World2d::shift_origin`]—which translates every body's world coordinates by
    /// `-delta` and invokes [`WorldExtension::on_shift_origin_2d`]—`World2dF64::shift_origin`
    /// only rebases the internal `f32` solver frame around the new origin. Authoritative `f64`
    /// world positions remain unchanged, and registered [`WorldExtension`]s are **not** notified
    /// via `on_shift_origin_2d`. Use [`Self::set_origin`] for an absolute destination.
    ///
    /// # Errors
    ///
    /// Returns [`PhysicsError::NonFinite`] if `delta`, `origin + delta`, or any rebased local
    /// coordinate overflows `f32`.
    pub fn shift_origin(&mut self, delta: DVec2) -> Result<(), PhysicsError> {
        self.set_origin(self.origin + delta)
    }

    /// Rebases the internal `f32` local solver frame to an absolute floating origin `new_origin`,
    /// rebuilding local coordinates directly from authoritative `f64` world positions without
    /// accumulating drift and synchronizing query BVHs.
    ///
    /// Authoritative `f64` world positions do not change, so registered [`WorldExtension`]s are
    /// **not** notified via [`WorldExtension::on_shift_origin_2d`]. (Contrast with
    /// [`World2d::shift_origin`], which translates the world frame itself.)
    ///
    /// # Errors
    ///
    /// Returns [`PhysicsError::NonFinite`] if `new_origin`, the origin delta, or any rebased
    /// local body, contact, or move coordinate overflows `f32`.
    pub fn set_origin(&mut self, new_origin: DVec2) -> Result<(), PhysicsError> {
        let new_origin = canonical_position(new_origin);
        if !new_origin.is_finite() {
            return Err(PhysicsError::NonFinite);
        }
        for idx in 0..self.inner.bodies.len() {
            if self.inner.body_slots.get(idx).is_some_and(|s| s.is_alive())
                && !self.inner.bodies[idx].quarantined
            {
                let wp = self.world_positions[idx];
                let local_p = wp.sub_to_f32(new_origin);
                let b = &self.inner.bodies[idx];
                self.inner.validate_pose_bounds(
                    idx,
                    local_p,
                    b.transform.q,
                    Some(wp - new_origin),
                )?;
                if !local_p.is_finite()
                    || !(local_p + (b.prev_transform.p - b.transform.p)).is_finite()
                    || !(local_p + b.transform.q.rotate(b.local_center)).is_finite()
                {
                    return Err(PhysicsError::NonFinite);
                }
            }
        }
        let delta = new_origin.sub_to_f32(self.origin);
        if !delta.is_finite() {
            return Err(PhysicsError::NonFinite);
        }
        if self
            .inner
            .targets
            .iter()
            .any(|t| !t.world.sub_to_f32(new_origin).is_finite())
        {
            return Err(PhysicsError::NonFinite);
        }
        self.inner.rebase_publications(delta, false, |i, m| {
            if let Some(record) = self.moves.get(i) {
                (
                    record.prev_transform.p.sub_to_f32(new_origin),
                    record.transform.p.sub_to_f32(new_origin),
                )
            } else {
                (m.prev_transform.p - delta, m.transform.p - delta)
            }
        })?;
        for t in &mut self.inner.targets {
            t.local.p = t.world.sub_to_f32(new_origin);
        }
        for idx in 0..self.inner.bodies.len() {
            if self.inner.body_slots.get(idx).is_some_and(|s| s.is_alive())
                && !self.inner.bodies[idx].quarantined
            {
                let wp = self.world_positions[idx];
                let local_p = wp.sub_to_f32(new_origin);
                let b = &mut self.inner.bodies[idx];
                let prev_delta = b.prev_transform.p - b.transform.p;
                b.transform.p = local_p;
                b.prev_transform.p = local_p + prev_delta;
                b.world_center = local_p + b.transform.q.rotate(b.local_center);
            }
        }
        self.origin = new_origin;
        self.inner.static_bvh_dirty = true;
        self.inner.sleeping_bvh_dirty = true;
        self.inner.awake_bvh_dirty = true;
        self.inner.sync_queries()?;
        Ok(())
    }

    /// Rebuilds dirty query BVHs before calling [`Self::cast_ray_f64`].
    #[inline]
    pub fn sync_queries(&mut self) -> Result<QueryView2d<'_, Self>, PhysicsError> {
        self.inner.sync_queries()?;
        self.query_view()
    }

    /// Raycast relative to each authoritative fixture position using conservative `f64`-slab
    /// BVH traversal with dynamic `limit` tightening and `f64` maximum distance.
    pub fn cast_ray_f64(
        &self,
        world_origin: DVec2,
        dir: Vec2,
        max_t: f64,
        filter: impl Into<QueryFilter2d>,
    ) -> Option<WorldRayHit2dF64> {
        self.cast_ray_f64_impl::<true>(world_origin, dir, max_t, filter.into(), |_, _| true)
    }

    /// Raycast relative to each authoritative fixture position with a read-only predicate
    /// and `f64` maximum distance.
    pub fn cast_ray_f64_with_predicate<P>(
        &self,
        world_origin: DVec2,
        dir: Vec2,
        max_t: f64,
        filter: impl Into<QueryFilter2d>,
        predicate: P,
    ) -> Option<WorldRayHit2dF64>
    where
        P: FnMut(ShapeId, BodyId) -> bool,
    {
        self.cast_ray_f64_impl::<false>(world_origin, dir, max_t, filter.into(), predicate)
    }

    pub(super) fn cast_ray_f64_impl<const CLOSEST: bool>(
        &self,
        world_origin: DVec2,
        dir: Vec2,
        max_t: f64,
        filter: QueryFilter2d,
        mut predicate: impl FnMut(ShapeId, BodyId) -> bool,
    ) -> Option<WorldRayHit2dF64> {
        if !world_origin.is_finite()
            || !dir.is_finite()
            || (dir.x == 0.0 && dir.y == 0.0)
            || !max_t.is_finite()
            || max_t < 0.0
        {
            return None;
        }
        let direction = RayDirection2d::new(dir);
        let mut best: Option<WorldRayHit2dF64> = None;
        let dx = f64::from(dir.x);
        let dy = f64::from(dir.y);
        let mut limit = max_t;
        let mut test = |i: u32, cur_limit: f64| -> Option<f64> {
            let s = &self.inner.shapes[i as usize];
            if !s.alive || !filter.accepts(&self.inner, i, s) {
                return None;
            }
            let bi = s.body_id.index as usize;
            let b = &self.inner.bodies[bi];
            if b.quarantined {
                return None;
            }
            let generation = self.inner.shape_ids.generation_of(i)?;
            let shape_id = ShapeId::from_raw(i, generation);
            if !predicate(shape_id, s.body_id) {
                return None;
            }
            let tf = Transform2 {
                p: Vec2::ZERO,
                q: b.transform.q * s.local_transform.q,
            };
            let pos = self.world_positions[bi].offset(b.transform.q.rotate(s.local_transform.p));
            let x = world_origin.x - pos.x;
            let y = world_origin.y - pos.y;
            let bounds = s.shape.compute_aabb(tf);
            let mut base = 0_f64;
            for (o, d, lo, hi) in [
                (x, dx, bounds.min.x, bounds.max.x),
                (y, dy, bounds.min.y, bounds.max.y),
            ] {
                if d != 0. {
                    let near = if d > 0. { lo } else { hi };
                    let t = (f64::from(near) - o) / d - 1. / d.abs();
                    if t > base {
                        base = t
                    }
                }
            }
            if base > cur_limit {
                return None;
            }
            let origin = Vec2::new((x + dx * base) as f32, (y + dy * base) as f32);
            let local_max_t = baryx_foundation::math::narrow_up_f32(
                baryx_foundation::math::min_f64(cur_limit - base, f64::from(f32::MAX)),
            );
            let hit = direction.cast(&s.shape, tf, origin, local_max_t)?;
            let t = base + f64::from(hit.t);
            if t > cur_limit
                || (t == cur_limit && best.is_some_and(|old| old.shape_id.raw() <= shape_id.raw()))
            {
                return None;
            }
            if best.is_none_or(|old| (t, shape_id.raw()) < (old.t, old.shape_id.raw())) {
                best = Some(WorldRayHit2dF64 {
                    started_inside: base == 0. && point_in_shape_2d(&s.shape, tf, origin),
                    t,
                    point: DVec2::new(world_origin.x + dx * t, world_origin.y + dy * t),
                    normal: hit.normal,
                    shape_id,
                    body_id: s.body_id,
                    user_data: s.user_data,
                });
            }
            Some(t)
        };
        let local_origin = DVec2::new(
            world_origin.x - self.origin.x,
            world_origin.y - self.origin.y,
        );
        if self.inner.static_bvh_dirty
            || self.inner.sleeping_bvh_dirty
            || self.inner.awake_bvh_dirty
            || !local_origin.is_finite()
        {
            for i in 0..self.inner.shapes.len() {
                if let Some(t) = test(i as u32, limit)
                    && t < limit
                {
                    limit = t;
                }
            }
        } else {
            let rel_pad = 8.0 * f64::from(f32::EPSILON);
            for tree in [
                &self.inner.static_bvh,
                &self.inner.sleeping_bvh,
                &self.inner.awake_bvh,
            ] {
                let mut tree_limit = limit;
                tree.cast_ray_slab(
                    local_origin,
                    dir,
                    limit,
                    rel_pad,
                    filter.collision,
                    |leaf, _, cur_limit| {
                        let t = test(leaf.leaf_id, cur_limit)?;
                        if t < tree_limit {
                            tree_limit = t;
                        }
                        Some(t)
                    },
                );
                if CLOSEST && tree_limit < limit {
                    limit = tree_limit;
                }
            }
        }
        best
    }

    /// Captures a rollback snapshot of this `World2dF64` in-place.
    pub fn capture_snapshot_read_only(
        &self,
        dst: &mut World2dF64Snapshot,
    ) -> Result<(), PhysicsError> {
        if dst.inner.valid {
            return Err(PhysicsError::InvalidParameter);
        }
        self.capture_snapshot(dst);
        Ok(())
    }
    /// Release shared roots while retaining storage for subsequent captures.
    pub fn reclaim_snapshot(&mut self, dst: &mut World2dF64Snapshot) {
        self.recycle_snapshot(dst);
    }
    /// Capture into a reusable slot, replacing any previous contents.
    pub fn capture_snapshot(&self, dst: &mut World2dF64Snapshot) {
        dst.origin = self.origin;
        dst.world_positions.clear();
        dst.world_positions.extend_from_slice(&self.world_positions);
        self.inner.capture_snapshot(&mut dst.inner);
    }

    /// Run a fallible synchronization batch, including steps or keyframe restores.
    /// On error restore the prior publication as well as the simulation and extensions.
    /// A failed rollback takes precedence over the original error.
    pub fn try_sync_transaction<T, E: From<PhysicsError>>(
        &mut self,
        run: impl FnOnce(&mut Self) -> Result<T, E>,
    ) -> Result<T, E> {
        let mut before = World2dF64Snapshot::default();
        self.capture_snapshot(&mut before);
        let moves = self.moves.clone();
        let previous = self.previous.clone();
        let publication = self.inner.sync_publication();
        let result = run(self);
        if result.is_err() {
            self.restore_snapshot(&before)?;
            self.inner.restore_publication(publication, &before.inner);
            self.moves = moves;
            self.previous = previous;
        }
        result
    }

    /// Restores this `World2dF64` bit-for-bit from `snapshot`.
    /// Restore authoritative positions only after successful extension decoding.
    pub fn restore_snapshot(&mut self, snapshot: &World2dF64Snapshot) -> Result<(), PhysicsError> {
        self.restore_state(snapshot)?;
        self.previous.clear();
        self.moves.clear();
        self.inner.finish_snapshot_restore();
        Ok(())
    }

    pub(super) fn restore_state(
        &mut self,
        snapshot: &World2dF64Snapshot,
    ) -> Result<(), PhysicsError> {
        self.inner.restore_state(&snapshot.inner)?;
        self.origin = snapshot.origin;
        self.world_positions.clear();
        self.world_positions
            .extend_from_slice(&snapshot.world_positions);
        Ok(())
    }

    /// Advances the hybrid-precision 2D world by `dt` on the calling thread and updates
    /// authoritative `DVec2` positions.
    #[inline]
    pub fn step_default(&mut self, dt: f32) -> Result<(), PhysicsError> {
        self.step(dt)
    }
    /// Advance one fixed tick on the calling thread.
    pub fn step(&mut self, dt: f32) -> Result<(), PhysicsError> {
        self.step_with_scheduler(dt, &baryx_core::scheduler::InlineScheduler)
    }

    /// Advances the hybrid-precision 2D world by `dt` and updates authoritative `DVec2` positions.
    pub fn step_with_scheduler(
        &mut self,
        dt: f32,
        scheduler: &dyn TaskScheduler,
    ) -> Result<(), PhysicsError> {
        self.step_hybrid(dt, scheduler, None, None)
    }
    /// Published moves in absolute world coordinates, independent of the floating origin.
    pub fn moved_bodies_f64(&self) -> &[BodyMoveRecord2d<WorldTransform2F64>] {
        &self.moves
    }
    pub(super) fn publish_moves_f64(&mut self) {
        self.moves.clear();
        self.moves.extend(self.inner.moved_bodies().iter().map(|m| {
            let i = m.body_id.index as usize;
            BodyMoveRecord2d {
                body_id: m.body_id,
                user_data: m.user_data,
                prev_transform: WorldTransform2F64 {
                    p: self.previous[i],
                    q: m.prev_transform.q,
                },
                transform: WorldTransform2F64 {
                    p: self.world_positions[i],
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

    pub(super) fn step_hybrid(
        &mut self,
        dt: f32,
        scheduler: &dyn TaskScheduler,
        filter: Option<&dyn PureParallelContactFilter>,
        hooks: Option<&dyn PhysicsHooks2d>,
    ) -> Result<(), PhysicsError> {
        self.inner.step_internal(
            dt,
            scheduler,
            filter,
            hooks,
            Some(WorldPositions {
                origin: self.origin,
                positions: &mut self.world_positions,
                previous: &mut self.previous,
            }),
        )?;
        self.publish_moves_f64();
        Ok(())
    }

    /// Read-only access to the underlying `f32` local world.
    #[inline(always)]
    pub fn inner(&self) -> &World2d {
        &self.inner
    }

    /// Enable optional wall time sampling using a monotonic nanosecond clock.
    #[inline]
    pub fn set_profile_clock(&mut self, clock: Option<fn() -> u64>) {
        self.inner.set_profile_clock(clock);
    }

    /// Diagnostics from the last step. Timing is disabled by default.
    #[inline(always)]
    pub fn step_profile(&self) -> &StepProfile2d {
        self.inner.step_profile()
    }

    /// Live entity, constraint, island, and broadphase statistics.
    #[inline]
    pub fn stats(&self) -> WorldStats2d {
        self.inner.stats()
    }
}

impl World2dF64 {
    /// Synchronize an absolute pose and optionally mark it as a teleport.
    pub fn sync_body_transform(
        &mut self,
        id: BodyId,
        tf: WorldTransform2F64,
        teleported: bool,
    ) -> Result<(), PhysicsError> {
        self.sync_body_transform_f64(id, tf, teleported)
    }
}
