//! Deterministic 2D raycasts, AABB queries, and point-overlap tests across all three BVH trees.

use super::*;

/// Exact raycast hit returned by [`World2d::cast_ray`].
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct WorldRayHit2d {
    /// Hit ray parameter `t` in `[0.0, ray.max_t]`.
    pub t: f32,
    /// Hit point in world coordinates.
    pub point: Vec2,
    /// True for an origin contained in the solid, including its boundary.
    pub started_inside: bool,
    /// Surface normal. An inside hit uses a fallback direction with no unique surface normal.
    pub normal: Vec2,
    /// Hit shape handle.
    pub shape_id: ShapeId,
    /// Owning rigid body handle.
    pub body_id: BodyId,
    /// Shape user data.
    pub user_data: u64,
}

/// Ray hit with an authoritative double-precision world point.
#[cfg(feature = "f64-world")]
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct WorldRayHit2dF64 {
    /// Double-precision parameter along the input ray.
    pub t: f64,
    /// World-space hit point.
    pub point: DVec2,
    /// True for an origin contained in the solid, including its boundary.
    pub started_inside: bool,
    /// Surface normal. An inside hit uses a fallback direction with no unique surface normal.
    pub normal: Vec2,
    /// Hit shape.
    pub shape_id: ShapeId,
    /// Owner of the hit shape.
    pub body_id: BodyId,
    /// Hit shape's user data.
    pub user_data: u64,
}

impl World2d {
    /// Deterministic nearest 2D raycast across all three trees (**0 allocations**).
    pub fn cast_ray(&self, ray: Ray2d, filter: impl Into<QueryFilter2d>) -> Option<WorldRayHit2d> {
        self.cast_ray_impl::<true>(ray, filter.into(), |_, _| true)
    }

    /// Deterministic nearest 2D raycast with a read-only filter predicate.
    pub fn cast_ray_with_predicate<P>(
        &self,
        ray: Ray2d,
        filter: impl Into<QueryFilter2d>,
        predicate: P,
    ) -> Option<WorldRayHit2d>
    where
        P: FnMut(ShapeId, BodyId) -> bool,
    {
        self.cast_ray_impl::<false>(ray, filter.into(), predicate)
    }

    pub(super) fn cast_ray_impl<const CLOSEST: bool>(
        &self,
        ray: Ray2d,
        filter: QueryFilter2d,
        mut predicate: impl FnMut(ShapeId, BodyId) -> bool,
    ) -> Option<WorldRayHit2d> {
        if ray.dir == Vec2::ZERO {
            return None;
        }
        let direction = RayDirection2d::new(ray.dir);
        let mut best: Option<WorldRayHit2d> = None;
        let mut test = |index: u32, max_t: f32| {
            let s = self.shapes.get(index as usize)?;
            if !s.alive || !filter.accepts(self, index, s) {
                return None;
            }
            let b = self.bodies.get(s.body_id.index as usize)?;
            let id = ShapeId::from_raw(index, self.shape_ids.generation_of(index)?);
            if b.quarantined || !predicate(id, s.body_id) {
                return None;
            }
            let tf = compose_transform_2d(b.transform, s.local_transform);
            let h = direction.cast(&s.shape, tf, ray.origin, max_t)?;
            if best.is_none_or(|prev| (h.t, id.raw()) < (prev.t, prev.shape_id.raw())) {
                best = Some(WorldRayHit2d {
                    started_inside: point_in_shape_2d(&s.shape, tf, ray.origin),
                    t: h.t,
                    point: h.point,
                    normal: h.normal,
                    shape_id: id,
                    body_id: s.body_id,
                    user_data: s.user_data,
                });
            }
            Some(h.t)
        };
        {
            let origin_f64 = DVec2::new(f64::from(ray.origin.x), f64::from(ray.origin.y));
            let mut limit = f64::from(ray.max_t);
            for tree in [&self.static_bvh, &self.sleeping_bvh, &self.awake_bvh] {
                let mut tree_limit = limit;
                tree.committed().cast_ray_slab(
                    origin_f64,
                    ray.dir,
                    limit,
                    0.0,
                    filter.collision,
                    |leaf, _, cur_limit| {
                        let max_f32 = baryx_foundation::math::narrow_up_f32(cur_limit);
                        let t = f64::from(test(leaf.leaf_id, max_f32)?);
                        if t < tree_limit {
                            tree_limit = t;
                        }
                        Some(t)
                    },
                );
                // Ordered predicates must still see the original candidate stream across trees.
                if CLOSEST && tree_limit < limit {
                    limit = tree_limit;
                }
            }
        }
        best
    }

    /// Queries all shapes whose exact AABB overlaps `aabb` and matches `filter` (**0 allocations**
    /// once caller's `out` buffer has capacity).
    pub fn query_aabb(
        &self,
        aabb: Aabb2,
        filter: impl Into<QueryFilter2d>,
        out: &mut Vec<ShapeId>,
    ) {
        out.clear();
        let filter = filter.into();
        if !aabb.min.is_finite() || !aabb.max.is_finite() {
            return;
        }
        let mut push_if_exact = |idx: u32| {
            let Some(srec) = self.shapes.get(idx as usize) else {
                return;
            };
            if !srec.alive || !filter.accepts(self, idx, srec) {
                return;
            }
            let b_idx = srec.body_id.index as usize;
            if self.bodies.get(b_idx).is_some_and(|b| b.quarantined) {
                return;
            }
            let bounds = srec.aabb;
            if !bounds.intersects(aabb) {
                return;
            }
            if let Some(gen_val) = self.shape_ids.generation_of(idx) {
                out.push(ShapeId::from_raw(idx, gen_val));
            }
        };
        {
            self.static_bvh.committed().query_aabb_with(
                aabb,
                filter.collision,
                self.config.simd_mode,
                &mut push_if_exact,
            );
            self.sleeping_bvh.committed().query_aabb_with(
                aabb,
                filter.collision,
                self.config.simd_mode,
                &mut push_if_exact,
            );
            self.awake_bvh.committed().query_aabb_with(
                aabb,
                filter.collision,
                self.config.simd_mode,
                &mut push_if_exact,
            );
        }
        out.sort_unstable_by_key(|sid| sid.raw());
        out.dedup();
    }

    /// Returns all shapes containing `point` and matching `filter` (**0 allocations** once `out`
    /// has capacity).
    pub fn overlap_point(
        &self,
        point: Vec2,
        filter: impl Into<QueryFilter2d>,
        out: &mut Vec<ShapeId>,
    ) {
        out.clear();
        if !point.is_finite() {
            return;
        }
        let eps = Vec2::splat(1.0e-5);
        self.query_aabb(Aabb2::new(point - eps, point + eps), filter, out);
        out.retain(|sid| {
            let Some(srec) = self.shapes.get(sid.index as usize) else {
                return false;
            };
            let Some(bdata) = self.bodies.get(srec.body_id.index as usize) else {
                return false;
            };
            let w_tf = compose_transform_2d(bdata.transform, srec.local_transform);
            point_in_shape_2d(&srec.shape, w_tf, point)
        });
    }
}

#[cfg(feature = "f64-world")]
/// Local or absolute point accepted by [World2dF64::overlap_point].
pub enum QueryPoint2dF64 {
    /// Position relative to the floating origin.
    Local(Vec2),
    /// Absolute double-precision position.
    Absolute(DVec2),
}
#[cfg(feature = "f64-world")]
impl From<Vec2> for QueryPoint2dF64 {
    fn from(point: Vec2) -> Self {
        Self::Local(point)
    }
}
#[cfg(feature = "f64-world")]
impl From<DVec2> for QueryPoint2dF64 {
    fn from(point: DVec2) -> Self {
        Self::Absolute(point)
    }
}
#[cfg(feature = "f64-world")]
/// Hybrid query bounds in the local solver frame or absolute world coordinates.
pub enum WorldAabb2F64 {
    /// Single-precision bounds relative to the current origin.
    Local(Aabb2),
    /// Absolute double-precision lower and upper corners.
    Absolute(DVec2, DVec2),
}
#[cfg(feature = "f64-world")]
impl From<(DVec2, DVec2)> for WorldAabb2F64 {
    fn from((min, max): (DVec2, DVec2)) -> Self {
        Self::Absolute(min, max)
    }
}
#[cfg(feature = "f64-world")]
impl From<Aabb2> for WorldAabb2F64 {
    fn from(b: Aabb2) -> Self {
        Self::Local(b)
    }
}
#[cfg(feature = "f64-world")]
impl World2dF64 {
    /// Query a local Aabb2 or absolute (min, max) double-precision corners.
    pub fn query_aabb(
        &self,
        bounds: impl Into<WorldAabb2F64>,
        filter: impl Into<QueryFilter2d>,
        out: &mut Vec<ShapeId>,
    ) {
        out.clear();
        let (min, max) = match bounds.into() {
            WorldAabb2F64::Local(local) => return self.inner.query_aabb(local, filter, out),
            WorldAabb2F64::Absolute(min, max) => (min, max),
        };
        if !min.is_finite() || !max.is_finite() || min.x > max.x || min.y > max.y {
            return;
        }
        let filter = filter.into();
        // Round outwards in the solver frame. Exact inclusion still uses
        // authoritative positions, including sub-ULP offsets at large origins.
        let bound = |value: f64, origin: f64, sign: f64| {
            let local = value - origin;
            if !local.is_finite() {
                return if local.is_sign_negative() {
                    -f32::MAX
                } else {
                    f32::MAX
                };
            }
            let pad = (local.abs() + 1.) * (4. * f32::EPSILON as f64);
            baryx_foundation::math::clamp_f64(
                local + sign * pad,
                -(f32::MAX as f64),
                f32::MAX as f64,
            ) as f32
        };
        let area = Aabb2::new(
            Vec2::new(
                bound(min.x, self.origin.x, -1.),
                bound(min.y, self.origin.y, -1.),
            ),
            Vec2::new(
                bound(max.x, self.origin.x, 1.),
                bound(max.y, self.origin.y, 1.),
            ),
        );
        let mut visit = |i: u32| {
            let s = &self.inner.shapes[i as usize];
            if !s.alive || !filter.accepts(&self.inner, i, s) {
                return;
            }
            let bi = s.body_id.index as usize;
            let b = &self.inner.bodies[bi];
            if b.quarantined {
                return;
            }
            let bounds = s.shape.compute_aabb(compose_transform_2d(
                Transform2 {
                    p: Vec2::ZERO,
                    q: b.transform.q,
                },
                s.local_transform,
            ));
            let p = self.world_positions[bi];
            let lo = p.offset(bounds.min);
            let hi = p.offset(bounds.max);
            if lo.x <= max.x
                && lo.y <= max.y
                && hi.x >= min.x
                && hi.y >= min.y
                && let Some(g) = self.inner.shape_ids.generation_of(i)
            {
                out.push(ShapeId::from_raw(i, g));
            }
        };
        for tree in [
            &self.inner.static_bvh,
            &self.inner.sleeping_bvh,
            &self.inner.awake_bvh,
        ] {
            tree.committed().query_aabb_with(
                area,
                filter.collision,
                self.inner.config.simd_mode,
                &mut visit,
            );
        }
        out.sort_unstable_by_key(|id| id.index);
    }
    /// Collect fixtures containing a local Vec2 or an absolute DVec2.
    pub fn overlap_point(
        &self,
        point: impl Into<QueryPoint2dF64>,
        filter: impl Into<QueryFilter2d>,
        out: &mut Vec<ShapeId>,
    ) {
        let p = match point.into() {
            QueryPoint2dF64::Local(local) => return self.inner.overlap_point(local, filter, out),
            QueryPoint2dF64::Absolute(absolute) => absolute,
        };
        self.query_aabb((p, p), filter, out);
        out.retain(|id| {
            let s = &self.inner.shapes[id.index as usize];
            let bi = s.body_id.index as usize;
            let tf = Transform2 {
                p: self.world_positions[bi].sub_to_f32(p),
                q: self.inner.bodies[bi].transform.q,
            };
            point_in_shape_2d(
                &s.shape,
                compose_transform_2d(tf, s.local_transform),
                Vec2::ZERO,
            )
        });
    }
}
