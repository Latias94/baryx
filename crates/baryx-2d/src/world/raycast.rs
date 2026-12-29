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

impl<Pos: WorldPos2> storage::World2d<Pos> {
    /// Queries all shapes whose exact AABB overlaps `aabb` and matches `filter` (**0 allocations**
    /// once caller's `out` buffer has capacity).
    pub(super) fn local_query_aabb<'a>(
        &self,
        aabb: Aabb2,
        filter: impl Into<QueryFilter2d<'a>>,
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
    pub(super) fn local_overlap_point<'a>(
        &self,
        point: Vec2,
        filter: impl Into<QueryFilter2d<'a>>,
        out: &mut Vec<ShapeId>,
    ) {
        out.clear();
        if !point.is_finite() {
            return;
        }
        let eps = Vec2::splat(1.0e-5);
        self.local_query_aabb(Aabb2::new(point - eps, point + eps), filter, out);
        out.retain(|sid| {
            let Some(srec) = self.shapes.get(sid.index as usize) else {
                return false;
            };
            let w_tf = self.fixture_transform(srec);
            point_in_shape_2d(&srec.shape, w_tf, point)
        });
    }
}
impl World2d {
    /// Deterministic nearest 2D raycast across all three trees (**0 allocations**).
    pub fn cast_ray<'a>(
        &self,
        ray: Ray2d,
        filter: impl Into<QueryFilter2d<'a>>,
    ) -> Option<WorldRayHit2d> {
        self.cast_ray_impl::<true>(ray, filter.into(), |_, _| true)
    }

    /// Deterministic nearest 2D raycast with a read-only filter predicate.
    pub fn cast_ray_with_predicate<'a, P>(
        &self,
        ray: Ray2d,
        filter: impl Into<QueryFilter2d<'a>>,
        predicate: P,
    ) -> Option<WorldRayHit2d>
    where
        P: FnMut(ShapeId, BodyId) -> bool,
    {
        self.cast_ray_impl::<false>(ray, filter.into(), predicate)
    }

    /// Queries all shapes whose exact AABB overlaps `aabb` and matches `filter` (**0 allocations**
    /// once caller's `out` buffer has capacity).
    pub fn query_aabb<'a>(
        &self,
        aabb: Aabb2,
        filter: impl Into<QueryFilter2d<'a>>,
        out: &mut Vec<ShapeId>,
    ) {
        self.local_query_aabb(aabb, filter, out)
    }

    /// Returns all shapes containing `point` and matching `filter` (**0 allocations** once `out`
    /// has capacity).
    pub fn overlap_point<'a>(
        &self,
        point: Vec2,
        filter: impl Into<QueryFilter2d<'a>>,
        out: &mut Vec<ShapeId>,
    ) {
        self.local_overlap_point(point, filter, out)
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
    pub fn query_aabb<'a>(
        &self,
        bounds: impl Into<WorldAabb2F64>,
        filter: impl Into<QueryFilter2d<'a>>,
        out: &mut Vec<ShapeId>,
    ) {
        out.clear();
        let (min, max) = match bounds.into() {
            WorldAabb2F64::Local(local) => return self.local_query_aabb(local, filter, out),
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
            let s = &self.shapes[i as usize];
            if !s.alive || !filter.accepts(self, i, s) {
                return;
            }
            let bi = s.body_id.index as usize;
            let b = &self.bodies[bi];
            if b.quarantined {
                return;
            }
            let bounds = s.shape.compute_aabb(Transform2 {
                p: Vec2::ZERO,
                q: b.transform.q * s.local_transform.q,
            });
            let p = self.fixture_offset(s, min);
            let size = max - min;
            let lo = p.offset(bounds.min);
            let hi = p.offset(bounds.max);
            if lo.x <= size.x
                && lo.y <= size.y
                && hi.x >= 0.
                && hi.y >= 0.
                && let Some(g) = self.shape_ids.generation_of(i)
            {
                out.push(ShapeId::from_raw(i, g));
            }
        };
        for tree in [&self.static_bvh, &self.sleeping_bvh, &self.awake_bvh] {
            tree.committed().query_aabb_with(
                area,
                filter.collision,
                self.config.simd_mode,
                &mut visit,
            );
        }
        out.sort_unstable_by_key(|id| id.index);
    }
    /// Collect fixtures containing a local Vec2 or an absolute DVec2.
    pub fn overlap_point<'a>(
        &self,
        point: impl Into<QueryPoint2dF64>,
        filter: impl Into<QueryFilter2d<'a>>,
        out: &mut Vec<ShapeId>,
    ) {
        let p = match point.into() {
            QueryPoint2dF64::Local(local) => return self.local_overlap_point(local, filter, out),
            QueryPoint2dF64::Absolute(absolute) => absolute,
        };
        self.query_aabb((p, p), filter, out);
        out.retain(|id| {
            let s = &self.shapes[id.index as usize];
            let tf = self.bodies.relocated_fixture_transform(s, p);
            point_in_shape_2d(&s.shape, tf, Vec2::ZERO)
        });
    }
}

#[cfg(feature = "f64-world")]
impl World2dF64 {
    /// Raycast relative to each authoritative fixture position using conservative `f64`-slab
    /// BVH traversal with dynamic `limit` tightening and `f64` maximum distance.
    pub fn cast_ray_f64<'a>(
        &self,
        world_origin: DVec2,
        dir: Vec2,
        max_t: f64,
        filter: impl Into<QueryFilter2d<'a>>,
    ) -> Option<WorldRayHit2dF64> {
        self.cast_ray_f64_impl::<true>(world_origin, dir, max_t, filter.into(), |_, _| true)
    }

    /// Raycast relative to each authoritative fixture position with a read-only predicate
    /// and `f64` maximum distance.
    pub fn cast_ray_f64_with_predicate<'a, P>(
        &self,
        world_origin: DVec2,
        dir: Vec2,
        max_t: f64,
        filter: impl Into<QueryFilter2d<'a>>,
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
        filter: QueryFilter2d<'_>,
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
            let s = &self.shapes[i as usize];
            if !s.alive || !filter.accepts(self, i, s) {
                return None;
            }
            let bi = s.body_id.index as usize;
            let b = &self.bodies[bi];
            if b.quarantined {
                return None;
            }
            let generation = self.shape_ids.generation_of(i)?;
            let shape_id = ShapeId::from_raw(i, generation);
            if !predicate(shape_id, s.body_id) {
                return None;
            }
            let tf = Transform2 {
                p: Vec2::ZERO,
                q: b.transform.q * s.local_transform.q,
            };
            let pos = self.fixture_offset(s, world_origin);
            let (x, y) = (-pos.x, -pos.y);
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
            // Another fixture's rounded hit must never truncate the normalized cast.
            let local_max_t = baryx_foundation::math::narrow_up_f32(
                baryx_foundation::math::min_f64(max_t - base, f64::from(f32::MAX)),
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
        if !local_origin.is_finite() {
            for i in 0..self.shapes.len() {
                if let Some(t) = test(i as u32, limit)
                    && t < limit
                {
                    limit = t;
                }
            }
        } else {
            // Preserve ties across rounded projections within and between trees.
            let clip = |t: f64| {
                baryx_foundation::math::min_f64(
                    max_t,
                    (t * (1. + 8. * f64::from(f32::EPSILON))).next_up(),
                )
            };
            for tree in [&self.static_bvh, &self.sleeping_bvh, &self.awake_bvh] {
                let mut tree_limit = limit;
                bvh::visit_hybrid_ray(
                    tree.committed(),
                    local_origin,
                    dir,
                    limit,
                    filter.collision,
                    self.config.simd_mode,
                    |id, cur_limit| {
                        let t = clip(test(id, cur_limit)?);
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
}

impl<P: WorldPos2> storage::World2d<P> {
    pub(super) fn cast_ray_impl<const CLOSEST: bool>(
        &self,
        ray: Ray2d,
        filter: QueryFilter2d<'_>,
        mut predicate: impl FnMut(ShapeId, BodyId) -> bool,
    ) -> Option<WorldRayHit2d> {
        if ray.dir == Vec2::ZERO {
            return None;
        }
        let direction = RayDirection2d::new(ray.dir);
        let mut best: Option<WorldRayHit2d> = None;
        let mut test = |index: u32, max_t: f32, best: &mut Option<WorldRayHit2d>| {
            let s = self.shapes.get(index as usize)?;
            if !s.alive || !filter.accepts(self, index, s) {
                return None;
            }
            let b = self.bodies.get(s.body_id.index as usize)?;
            let id = ShapeId::from_raw(index, self.shape_ids.generation_of(index)?);
            if b.quarantined || !predicate(id, s.body_id) {
                return None;
            }
            let tf = self.fixture_transform(s);
            // The normalized cast may round at its endpoint. Only prune the tree,
            // never feed another fixture's result back into the shape test.
            let h = direction.cast(&s.shape, tf, ray.origin, ray.max_t)?;
            if h.t > max_t {
                return None;
            }
            if best.is_none_or(|prev| (h.t, id.raw()) < (prev.t, prev.shape_id.raw())) {
                *best = Some(WorldRayHit2d {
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
        // Slab entries can lie just above the rounded f32 hit. Widen the BVH
        // clip for direction normalization and the two rounded projections.
        let clip = |t: f32| min_f32(ray.max_t, (t * (1. + 8. * f32::EPSILON)).next_up());
        for tree in [&self.static_bvh, &self.sleeping_bvh, &self.awake_bvh] {
            let max_t = match best {
                Some(hit) if CLOSEST => clip(hit.t),
                _ => ray.max_t,
            };
            tree.committed().visit_ray(
                Ray2d { max_t, ..ray },
                filter.collision,
                self.config.simd_mode,
                |leaf, _, bound| match test(leaf.leaf_id, bound, &mut best) {
                    Some(t) => VisitControl::Clip(clip(t)),
                    None => VisitControl::Continue,
                },
            );
        }
        best
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{Segment2d, SimdMode};

    fn check_segment_tie(cross_tree: bool) {
        let x = 2_097_152.;
        let ray = Ray2d {
            origin: Vec2::ZERO,
            dir: Vec2::X * 25.,
            max_t: 100_000.,
        };
        let t = x / ray.dir.x;
        assert!(f64::from(t) * 25. < f64::from(x));
        for vertical_first in [true, false] {
            let mut world = World2d::new();
            let mut attach = |vertical: bool| {
                let pos = Vec2::X * x;
                let desc = if cross_tree && vertical {
                    BodyDesc2d::kinematic_at(pos)
                } else {
                    BodyDesc2d::static_at(pos)
                };
                let body = world.create_body(desc).unwrap();
                // The angled segment enters the BVH earlier but hits at the same t.
                let end = if vertical { Vec2::Y } else { Vec2::new(4., 1.) };
                let segment = Segment2d::try_new(-end, end).unwrap();
                world
                    .attach_shape(body, ShapeDesc2d::new(Shape2d::Segment(segment)))
                    .unwrap()
            };
            let first = attach(vertical_first);
            let second = attach(!vertical_first);
            assert!(first.raw() < second.raw());
            for mode in [SimdMode::Scalar4, SimdMode::Wide4, SimdMode::Auto] {
                world.config.simd_mode = mode;
                for id in [first, second] {
                    let hit = world
                        .cast_ray_with_predicate(ray, QueryFilter2d::ALL, |s, _| s == id)
                        .unwrap();
                    assert_eq!(hit.t, t);
                }
                let hit = world.cast_ray(ray, QueryFilter2d::ALL).unwrap();
                assert_eq!((hit.t, hit.shape_id), (t, first));
                let pred_hit = world
                    .cast_ray_with_predicate(ray, QueryFilter2d::ALL, |_, _| true)
                    .unwrap();
                assert_eq!((pred_hit.t, pred_hit.shape_id), (t, first));
            }
        }
    }

    #[test]
    #[cfg(feature = "f64-world")]
    fn hybrid_ray_ties_preserve_smaller_handle_across_trees() {
        let mut w =
            World2dF64::try_with_origin(DVec2::ZERO, Vec2::ZERO, Default::default()).unwrap();
        let p = Vec2::new(1., 2.2);
        let mut attach = |desc| {
            let b = w.create_body(desc).unwrap();
            w.attach_shape(
                b,
                ShapeDesc2d::new(Shape2d::Segment(
                    Segment2d::try_new(-Vec2::Y * 4., Vec2::Y * 4.).unwrap(),
                )),
            )
            .unwrap()
        };
        let first = attach(BodyDesc2d::kinematic_at(p));
        let second = attach(BodyDesc2d::static_at(p));
        let dir = Vec2::new(5., 11.);
        for mode in [SimdMode::Scalar4, SimdMode::Wide4, SimdMode::Auto] {
            w.config.simd_mode = mode;
            let only = |id| {
                w.cast_ray_f64_with_predicate(DVec2::ZERO, dir, 1., CollisionFilter::ALL, |s, _| {
                    s == id
                })
                .unwrap()
            };
            let t = only(first).t;
            assert_eq!(only(second).t, t);
            let hit = w
                .cast_ray_f64(DVec2::ZERO, dir, 1., CollisionFilter::ALL)
                .unwrap();
            assert_eq!((hit.t, hit.shape_id), (t, first));
            assert!(
                w.cast_ray_f64(DVec2::ZERO, dir, t.next_down(), CollisionFilter::ALL)
                    .is_none()
            );
        }
    }

    #[test]
    fn oblique_equal_hits_survive_normalization_and_cross_tree_clipping() {
        let mut w = World2d::new();
        let pos = Vec2::new(2_097_152., 4_613_734.5);
        let mut add = |desc| {
            let b = w.create_body(desc).unwrap();
            w.attach_shape(
                b,
                ShapeDesc2d::new(Shape2d::Segment(
                    Segment2d::try_new(-Vec2::Y * 4., Vec2::Y * 4.).unwrap(),
                )),
            )
            .unwrap()
        };
        let first = add(BodyDesc2d::kinematic_at(pos));
        let second = add(BodyDesc2d::static_at(pos));
        let ray = Ray2d {
            origin: Vec2::ZERO,
            dir: Vec2::new(5., 11.),
            max_t: 500_000.,
        };
        for mode in [SimdMode::Scalar4, SimdMode::Wide4, SimdMode::Auto] {
            w.config.simd_mode = mode;
            let mut t = None;
            for id in [second, first] {
                let h = w
                    .cast_ray_with_predicate(ray, CollisionFilter::ALL, |s, _| s == id)
                    .unwrap();
                assert!(f64::from(h.t.next_up()) * 5. < f64::from(pos.x));
                assert_eq!(*t.get_or_insert(h.t), h.t);
            }
            let h = w.cast_ray(ray, CollisionFilter::ALL).unwrap();
            assert_eq!((h.shape_id, Some(h.t)), (first, t));
        }
    }
    #[test]
    fn closest_ray_breaks_rounded_segment_ties_within_a_tree() {
        check_segment_tie(false);
    }

    #[test]
    fn closest_ray_breaks_rounded_segment_ties_across_trees() {
        check_segment_tie(true);
    }
}
