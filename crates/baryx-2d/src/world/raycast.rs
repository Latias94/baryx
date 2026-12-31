//! Deterministic 2D raycasts, AABB queries, and point-overlap tests across all three BVH trees.

use super::*;

/// Exact raycast hit returned by [`World2d::cast_ray`].
#[derive(Copy, Clone, Debug, PartialEq)]
#[non_exhaustive]
pub struct WorldRayHit2d<P = Vec2> {
    /// Hit ray parameter `t` in `[0.0, ray.max_t]`.
    pub t: f64,
    /// Hit point in world coordinates.
    pub point: P,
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
    /// Reverse side of a surface, including convex exits.
    pub back_face: bool,
    /// Primitive within the fixture.
    pub subshape_id: u32,
    /// Host material identifier.
    pub material: u16,
}
/// Ray hit in an authoritative double-precision world.
#[cfg(feature = "f64-world")]
pub type WorldRayHit2dF64 = WorldRayHit2d<DVec2>;
/// Early-out control returned by raycast callbacks during BVH traversal.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum CastControl2d {
    /// Keep the current search limit and continue visiting candidates.
    Continue,
    /// Tighten the ray search limit to `t` (monotonically clamped to `[0.0, current_limit]`).
    Clip(f64),
    /// Stop traversal immediately.
    Stop,
}
impl<Pos: WorldPos2> storage::World2d<Pos> {
    /// Queries all shapes whose exact AABB overlaps `aabb` and matches `filter` (**0 allocations**
    /// once caller's `out` buffer has capacity).
    pub(super) fn local_query_aabb_checked(
        &self,
        aabb: Aabb2,
        filter: QueryFilter2d<'_>,
        out: &mut Vec<ShapeId>,
    ) -> Result<(), PhysicsError> {
        if !aabb.min.is_finite() || !aabb.max.is_finite() {
            return Err(PhysicsError::NonFinite);
        }
        if aabb.min.x > aabb.max.x || aabb.min.y > aabb.max.y || filter.body_types & !7 != 0 {
            return Err(PhysicsError::InvalidParameter);
        }
        out.clear();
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
        self.visit_aabb_layers(
            contacts::LAYER_ALL,
            aabb,
            filter.collision,
            &mut push_if_exact,
        );
        out.sort_unstable_by_key(|sid| sid.raw());
        out.dedup();
        Ok(())
    }

    /// Returns all shapes containing `point` and matching `filter` (**0 allocations** once `out`
    /// has capacity).
    pub(super) fn local_overlap_point_checked(
        &self,
        point: Vec2,
        filter: QueryFilter2d<'_>,
        out: &mut Vec<ShapeId>,
    ) -> Result<(), PhysicsError> {
        if !point.is_finite() {
            return Err(PhysicsError::NonFinite);
        }
        if filter.body_types & !7 != 0 {
            return Err(PhysicsError::InvalidParameter);
        }
        let eps = Vec2::splat(1.0e-5);
        self.local_query_aabb_checked(Aabb2::new(point - eps, point + eps), filter, out)?;
        out.retain(|sid| {
            let Some(srec) = self.shapes.get(sid.index as usize) else {
                return false;
            };
            let w_tf = self.fixture_transform(srec);
            point_matches(&srec.shape, w_tf, point, filter, self.config.simd_mode)
        });
        Ok(())
    }

    /// Queries all shapes whose exact local AABB overlaps `aabb` and matches `filter`
    /// (**0 allocations** once caller's `out` buffer has capacity).
    ///
    /// Returns [`PhysicsError::NonFinite`] for non-finite bounds and
    /// [`PhysicsError::InvalidParameter`] for inverted bounds or invalid `filter.body_types`.
    pub fn query_aabb<'a>(
        &self,
        aabb: Aabb2,
        filter: impl Into<QueryFilter2d<'a>>,
        out: &mut Vec<ShapeId>,
    ) -> Result<(), PhysicsError> {
        self.local_query_aabb_checked(aabb, filter.into(), out)
    }

    /// Returns all shapes containing authoritative `point` and matching `filter`
    /// (**0 allocations** once `out` has capacity).
    ///
    /// Returns [`PhysicsError::NonFinite`] for a non-finite point and
    /// [`PhysicsError::InvalidParameter`] for invalid `filter.body_types`.
    pub fn overlap_point<'a>(
        &self,
        point: Pos,
        filter: impl Into<QueryFilter2d<'a>>,
        out: &mut Vec<ShapeId>,
    ) -> Result<(), PhysicsError> {
        Pos::overlap_point(self, point, filter.into(), out)
    }
}
#[cfg(feature = "f64-world")]
impl World2dF64 {
    /// Queries all shapes whose exact authoritative bounds overlap the double-precision box
    /// `[min, max]` (**0 allocations** once `out` has capacity).
    pub fn query_aabb_f64<'a>(
        &self,
        min: DVec2,
        max: DVec2,
        filter: impl Into<QueryFilter2d<'a>>,
        out: &mut Vec<ShapeId>,
    ) -> Result<(), PhysicsError> {
        if !min.is_finite() || !max.is_finite() {
            return Err(PhysicsError::NonFinite);
        }
        let filter = filter.into();
        if min.x > max.x || min.y > max.y || filter.body_types & !7 != 0 {
            return Err(PhysicsError::InvalidParameter);
        }
        out.clear();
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
            let bounds = baryx_geom2d::compute_validated_aabb_2d(
                &s.shape,
                Transform2 {
                    p: Vec2::ZERO,
                    q: b.transform.q * s.local_transform.q,
                },
            );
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
        self.visit_aabb_layers(contacts::LAYER_ALL, area, filter.collision, &mut visit);
        out.sort_unstable_by_key(|sid| sid.raw());
        out.dedup();
        Ok(())
    }

    /// Returns all shapes containing a point expressed in the current local solver frame
    /// (relative to [`Self::origin`]), preserving sub-ULP offsets at extreme world origins.
    pub fn overlap_point_local<'a>(
        &self,
        point: Vec2,
        filter: impl Into<QueryFilter2d<'a>>,
        out: &mut Vec<ShapeId>,
    ) -> Result<(), PhysicsError> {
        self.local_overlap_point_checked(point, filter.into(), out)
    }

    pub(super) fn overlap_point_f64_checked(
        &self,
        p: DVec2,
        filter: QueryFilter2d<'_>,
        out: &mut Vec<ShapeId>,
    ) -> Result<(), PhysicsError> {
        self.query_aabb_f64(p, p, filter, out)?;
        out.retain(|id| {
            let s = &self.shapes[id.index as usize];
            let tf = self.bodies.relocated_fixture_transform(s, p);
            point_matches(&s.shape, tf, Vec2::ZERO, filter, self.config.simd_mode)
        });
        Ok(())
    }
}

fn point_matches(
    shape: &Shape2d,
    tf: Transform2,
    p: Vec2,
    filter: QueryFilter2d<'_>,
    mode: crate::SimdMode,
) -> bool {
    if filter.treat_convex_as_solid {
        point_in_shape_2d(shape, tf, p)
    } else {
        baryx_geom2d::project_point_2d(shape, tf, p, mode).distance == 0.
    }
}

#[derive(Clone, Copy)]
enum WorldRay {
    Single(Ray2d),
    Double(DVec2, Vec2, f64),
}
impl WorldRay {
    fn parts(self) -> (DVec2, Vec2, f64) {
        match self {
            Self::Single(r) => (r.origin.into(), r.dir, r.max_t.into()),
            Self::Double(o, d, t) => (o, d, t),
        }
    }
}
impl<P: WorldPos2> World2dCore<P> {
    /// Return the nearest hit, breaking equal parameters by shape handle.
    pub fn cast_ray<'a>(
        &self,
        ray: Ray2d,
        filter: impl Into<QueryFilter2d<'a>>,
    ) -> Result<Option<WorldRayHit2d<P>>, PhysicsError> {
        self.closest_ray(WorldRay::Single(ray), filter.into(), |_, _| true, |_| true)
    }
    /// Filter candidate handles before narrowphase.
    pub fn cast_ray_with_predicate<'a>(
        &self,
        ray: Ray2d,
        filter: impl Into<QueryFilter2d<'a>>,
        predicate: impl FnMut(ShapeId, BodyId) -> bool,
    ) -> Result<Option<WorldRayHit2d<P>>, PhysicsError> {
        self.closest_ray(WorldRay::Single(ray), filter.into(), predicate, |_| true)
    }
    /// Return the nearest accepted ray intersection.
    pub fn cast_ray_with_collector<'a>(
        &self,
        ray: Ray2d,
        filter: impl Into<QueryFilter2d<'a>>,
        accept: impl FnMut(&WorldRayHit2d<P>) -> bool,
    ) -> Result<Option<WorldRayHit2d<P>>, PhysicsError> {
        self.closest_ray(WorldRay::Single(ray), filter.into(), |_, _| true, accept)
    }
    /// Visit intersections with explicit clipping and early termination.
    pub fn cast_ray_with_control<'a>(
        &self,
        ray: Ray2d,
        filter: impl Into<QueryFilter2d<'a>>,
        visit: impl FnMut(&WorldRayHit2d<P>) -> CastControl2d,
    ) -> Result<(), PhysicsError> {
        self.visit_ray(WorldRay::Single(ray), filter.into(), |_, _| true, visit)
    }
    /// Return the nearest hit, breaking equal parameters by shape handle.
    pub fn cast_ray_f64<'a>(
        &self,
        origin: DVec2,
        dir: Vec2,
        max_t: f64,
        filter: impl Into<QueryFilter2d<'a>>,
    ) -> Result<Option<WorldRayHit2d<P>>, PhysicsError> {
        self.closest_ray(
            WorldRay::Double(origin, dir, max_t),
            filter.into(),
            |_, _| true,
            |_| true,
        )
    }
    /// Filter candidate handles before narrowphase.
    pub fn cast_ray_f64_with_predicate<'a>(
        &self,
        origin: DVec2,
        dir: Vec2,
        max_t: f64,
        filter: impl Into<QueryFilter2d<'a>>,
        predicate: impl FnMut(ShapeId, BodyId) -> bool,
    ) -> Result<Option<WorldRayHit2d<P>>, PhysicsError> {
        self.closest_ray(
            WorldRay::Double(origin, dir, max_t),
            filter.into(),
            predicate,
            |_| true,
        )
    }
    /// Return the nearest accepted ray intersection.
    pub fn cast_ray_f64_with_collector<'a>(
        &self,
        origin: DVec2,
        dir: Vec2,
        max_t: f64,
        filter: impl Into<QueryFilter2d<'a>>,
        accept: impl FnMut(&WorldRayHit2d<P>) -> bool,
    ) -> Result<Option<WorldRayHit2d<P>>, PhysicsError> {
        self.closest_ray(
            WorldRay::Double(origin, dir, max_t),
            filter.into(),
            |_, _| true,
            accept,
        )
    }
    /// Visit intersections with explicit clipping and early termination.
    pub fn cast_ray_f64_with_control<'a>(
        &self,
        origin: DVec2,
        dir: Vec2,
        max_t: f64,
        filter: impl Into<QueryFilter2d<'a>>,
        visit: impl FnMut(&WorldRayHit2d<P>) -> CastControl2d,
    ) -> Result<(), PhysicsError> {
        self.visit_ray(
            WorldRay::Double(origin, dir, max_t),
            filter.into(),
            |_, _| true,
            visit,
        )
    }
    fn closest_ray(
        &self,
        ray: WorldRay,
        filter: QueryFilter2d<'_>,
        predicate: impl FnMut(ShapeId, BodyId) -> bool,
        mut accept: impl FnMut(&WorldRayHit2d<P>) -> bool,
    ) -> Result<Option<WorldRayHit2d<P>>, PhysicsError> {
        let mut best: Option<WorldRayHit2d<P>> = None;
        self.visit_ray(ray, filter, predicate, |hit| {
            if accept(hit)
                && best.is_none_or(|old| (hit.t, hit.shape_id.raw()) < (old.t, old.shape_id.raw()))
            {
                best = Some(*hit);
                CastControl2d::Clip(hit.t)
            } else {
                CastControl2d::Continue
            }
        })?;
        Ok(best)
    }
    fn visit_ray(
        &self,
        ray: WorldRay,
        filter: QueryFilter2d<'_>,
        mut predicate: impl FnMut(ShapeId, BodyId) -> bool,
        mut visit: impl FnMut(&WorldRayHit2d<P>) -> CastControl2d,
    ) -> Result<(), PhysicsError> {
        let (world_origin, dir, max_t) = ray.parts();
        if !world_origin.is_finite() || !dir.is_finite() || !max_t.is_finite() {
            return Err(PhysicsError::NonFinite);
        }
        if dir == Vec2::ZERO || max_t < 0. || filter.body_types & !7 != 0 {
            return Err(PhysicsError::InvalidParameter);
        }
        let direction = RayDirection2d::new(dir);
        let single = match ray {
            WorldRay::Single(r) if !P::DOUBLE => Some(r),
            _ => None,
        };
        let mut cutoff = max_t;
        let mut stopped = false;
        let dx = f64::from(dir.x);
        let dy = f64::from(dir.y);
        let mut test = |i: u32, cur_limit: f64| -> Option<f64> {
            if stopped {
                return Some(0.);
            }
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
            let (tf, t, normal, inside, single_point) = if let Some(r) = single {
                let tf = if s.local_transform == Transform2::IDENTITY {
                    b.transform
                } else {
                    self.fixture_transform(s)
                };
                let hit = direction.cast(&s.shape, tf, r.origin, r.max_t)?;
                let inside = hit.t == 0. && point_in_shape_2d(&s.shape, tf, r.origin);
                (tf, f64::from(hit.t), hit.normal, inside, Some(hit.point))
            } else {
                let tf = Transform2 {
                    p: Vec2::ZERO,
                    q: b.transform.q * s.local_transform.q,
                };
                let origin = -self.fixture_offset(s, world_origin);
                let (t, normal, inside) = direction.cast_relative_f64(
                    &s.shape,
                    tf.q,
                    origin,
                    filter.treat_convex_as_solid,
                )?;
                (tf, t, normal, inside, None)
            };
            let exit = inside
                && !filter.treat_convex_as_solid
                && !matches!(
                    s.shape.primitive(),
                    Shape2d::Segment(_) | Shape2d::ChainSegment(_)
                );
            let back_face = exit || baryx_geom2d::target_surface_2d(&s.shape, tf, normal).1;
            if back_face && filter.back_face_mode == BackFaceMode::IgnoreBackFaces {
                return None;
            }
            let (t, normal) = if exit && let Some(r) = single {
                convex_exit(&s.shape, tf, r.origin, dir)?
            } else {
                (t, normal)
            };
            if t > cutoff || t > cur_limit {
                return None;
            }
            let point = if let Some(p) = single_point
                && !exit
            {
                P::from_dvec2(p.into())
            } else {
                P::from_dvec2(DVec2::new(world_origin.x + dx * t, world_origin.y + dy * t))
            };
            if !point.to_dvec2().is_finite() {
                return None;
            }
            let sample = WorldRayHit2d {
                t,
                point,
                normal,
                started_inside: inside,
                back_face,
                shape_id,
                body_id: s.body_id,
                subshape_id: 0,
                material: s.material,
                user_data: s.user_data,
            };
            match visit(&sample) {
                CastControl2d::Continue => None,
                CastControl2d::Clip(next) if next.is_finite() && next < cutoff => {
                    cutoff = baryx_foundation::math::max_f64(0., next);
                    Some(cutoff)
                }
                CastControl2d::Clip(_) => None,
                CastControl2d::Stop => {
                    stopped = true;
                    Some(0.)
                }
            }
        };
        if let Some(ray) = single {
            let mut test = |i, t: f32| test(i, t.into()).map(baryx_foundation::math::narrow_up_f32);
            // Widen for normalization and the two rounded projections.
            let clip = |t: f32| min_f32(ray.max_t, (t * (1. + 8. * f32::EPSILON)).next_up());
            let layers = [&self.static_bvh, &self.sleeping_bvh, &self.awake_bvh];
            if (ray.dir.x == 0. || ray.dir.y == 0.) && layers.iter().all(|tree| !tree.has_pending())
            {
                let mut limit = ray.max_t;
                for layer in layers {
                    let tree = layer.committed();
                    if tree.node_count() == 0 {
                        continue;
                    }
                    tree.visit_aabb_sweep_closest(
                        Aabb2::new(ray.origin, ray.origin),
                        ray.dir,
                        limit,
                        filter.collision,
                        self.config.simd_mode,
                        |i| {
                            limit = min_f32(limit, clip(test(i, limit)?));
                            Some(limit)
                        },
                    );
                }
            } else {
                self.visit_ray_layers(ray, filter.collision, true, clip, test);
            }
            return Ok(());
        }
        let local_origin = world_origin - self.local_origin();
        let mut limit = max_t;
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
            self.visit_hybrid_ray_layers(
                local_origin,
                dir,
                limit,
                filter.collision,
                true,
                clip,
                test,
            );
        }
        Ok(())
    }
}

// Reverse a ray from outside the convex bounds. Its first entry is the
// original ray's exit, including for rounded polygons and capsules.
fn convex_exit(
    shape: &ValidatedShape2d,
    tf: Transform2,
    origin: Vec2,
    dir: Vec2,
) -> Option<(f64, Vec2)> {
    let origin = origin - tf.p;
    let tf = Transform2 {
        p: Vec2::ZERO,
        ..tf
    };
    let bounds = baryx_geom2d::compute_validated_aabb_2d(shape, tf);
    let scale = max_f32(dir.x.abs(), dir.y.abs());
    let d = Vec2::new(dir.x / scale, dir.y / scale);
    let distance = |v: f32, lo: f32, hi: f32| {
        if v > 0. {
            hi / v
        } else if v < 0. {
            lo / v
        } else {
            f32::INFINITY
        }
    };
    let lo = bounds.min - origin;
    let hi = bounds.max - origin;
    let span = min_f32(distance(d.x, lo.x, hi.x), distance(d.y, lo.y, hi.y));
    if span <= 0. {
        return Some((
            0.,
            baryx_geom2d::project_point_2d(shape.shape(), tf, origin, crate::SimdMode::Scalar4)
                .normal,
        ));
    }
    let span = span * 2.;
    let hit = RayDirection2d::new(-d).cast(shape, tf, origin + d * span, span.next_up())?;
    Some((
        f64::from(max_f32(0., span - hit.t)) / f64::from(scale),
        hit.normal,
    ))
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
        let t = f64::from(x / ray.dir.x);
        assert!(t * 25. < f64::from(x));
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
                        .unwrap()
                        .unwrap();
                    assert_eq!(hit.t, t);
                }
                let hit = world.cast_ray(ray, QueryFilter2d::ALL).unwrap().unwrap();
                assert_eq!((hit.t, hit.shape_id), (t, first));
                let pred_hit = world
                    .cast_ray_with_predicate(ray, QueryFilter2d::ALL, |_, _| true)
                    .unwrap()
                    .unwrap();
                assert_eq!((pred_hit.t, pred_hit.shape_id), (t, first));
            }
        }
    }

    #[test]
    #[cfg(feature = "f64-world")]
    fn hybrid_ray_endpoint_is_closed_at_one_third() {
        let mut w =
            World2dF64::try_with_origin(DVec2::ZERO, Vec2::ZERO, Default::default()).unwrap();
        let id = w
            .create_body(BodyDesc2d::static_at(DVec2::new(50_002., 0.)))
            .unwrap();
        w.attach_shape(
            id,
            ShapeDesc2d::new(Shape2d::Box(
                baryx_geom2d::Box2d::try_new(Vec2::ONE).unwrap(),
            )),
        )
        .unwrap();
        for synced in [false, true] {
            if synced {
                w.sync_queries().unwrap();
            }
            for dir in [Vec2::X * 3., Vec2::new(3., 1.)] {
                let cast = |t| {
                    w.cast_ray_f64(DVec2::new(50_000., 0.), dir, t, QueryFilter2d::ALL)
                        .unwrap()
                };
                let t = 1.0_f64 / 3.0;
                assert_eq!(cast(t).unwrap().t, t);
                assert!(cast(t.next_down()).is_none());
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
        let first = attach(BodyDesc2d::kinematic_at(p.into()));
        let second = attach(BodyDesc2d::static_at(p.into()));
        let dir = Vec2::new(5., 11.);
        for mode in [SimdMode::Scalar4, SimdMode::Wide4, SimdMode::Auto] {
            w.config.simd_mode = mode;
            let only = |id| {
                w.cast_ray_f64_with_predicate(DVec2::ZERO, dir, 1., CollisionFilter::ALL, |s, _| {
                    s == id
                })
                .unwrap()
                .unwrap()
            };
            let t = only(first).t;
            assert_eq!(only(second).t, t);
            let hit = w
                .cast_ray_f64(DVec2::ZERO, dir, 1., CollisionFilter::ALL)
                .unwrap()
                .unwrap();
            assert_eq!((hit.t, hit.shape_id), (t, first));
            assert!(
                w.cast_ray_f64(DVec2::ZERO, dir, t.next_down(), CollisionFilter::ALL)
                    .unwrap()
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
                    .unwrap()
                    .unwrap();
                assert!(f64::from((h.t as f32).next_up()) * 5. < f64::from(pos.x));
                assert_eq!(*t.get_or_insert(h.t), h.t);
            }
            let h = w.cast_ray(ray, CollisionFilter::ALL).unwrap().unwrap();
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

#[cfg(test)]
mod filter_tests {
    use crate::prelude::*;
    use alloc::vec::Vec;
    #[test]
    fn surface_exits_clipping_rejection_and_validation() {
        let mut w = World2d::new();
        let mut add = |x, material_id| {
            let body = w.create_body(BodyDesc2d::static_at(Vec2::X * x)).unwrap();
            let mut desc = ShapeDesc2d::new(Shape2d::Circle(Circle2d::try_new(1.).unwrap()));
            desc.material_id = material_id;
            w.attach_shape(body, desc).unwrap()
        };
        let near = add(0., 7);
        let far = add(4., 11);
        let r = Ray2d {
            origin: Vec2::ZERO,
            dir: Vec2::X * 2.,
            max_t: 4.,
        };
        let hollow = QueryFilter2d {
            treat_convex_as_solid: false,
            back_face_mode: BackFaceMode::CollideWithBackFaces,
            ..QueryFilter2d::ALL
        };
        for synced in [false, true] {
            if synced {
                w.sync_queries().unwrap();
            }
            let h = w.cast_ray(r, hollow).unwrap().unwrap();
            assert_eq!(
                (h.shape_id, h.t, h.point, h.normal, h.material),
                (near, 0.5, Vec2::X, Vec2::X, 7)
            );
            assert!(h.back_face && h.started_inside);
            let front = QueryFilter2d {
                back_face_mode: BackFaceMode::IgnoreBackFaces,
                ..hollow
            };
            assert_eq!(w.cast_ray(r, front).unwrap().unwrap().shape_id, far);
            let short = Ray2d { max_t: 0.5, ..r };
            assert!(w.cast_ray(short, front).unwrap().is_none());
            let exit = w
                .cast_ray_f64(DVec2::ZERO, r.dir, 0.5, hollow)
                .unwrap()
                .unwrap();
            assert!(exit.started_inside && exit.back_face);
            assert!(
                w.cast_ray_f64(DVec2::ZERO, r.dir, 0.5, front)
                    .unwrap()
                    .is_none()
            );
            let accepted = w
                .cast_ray_with_collector(r, hollow, |h| h.material == 11)
                .unwrap()
                .unwrap();
            assert_eq!(accepted.shape_id, far);
            let mut count = 0;
            w.cast_ray_f64_with_control(DVec2::ZERO, r.dir, 4., hollow, |_| {
                count += 1;
                CastControl2d::Stop
            })
            .unwrap();
            assert_eq!(count, 1);
            w.cast_ray_with_control(r, hollow, |_| {
                count += 1;
                CastControl2d::Continue
            })
            .unwrap();
            assert_eq!(count, 3);
            let mut clipped = false;
            w.cast_ray_with_control(r, hollow, |hit| {
                if clipped {
                    assert!(hit.t <= 0.25);
                }
                clipped = true;
                CastControl2d::Clip(0.25)
            })
            .unwrap();
            assert!(clipped);
        }
        for (ray, error) in [
            (
                Ray2d {
                    origin: Vec2::splat(f32::NAN),
                    ..r
                },
                PhysicsError::NonFinite,
            ),
            (
                Ray2d {
                    dir: Vec2::splat(f32::INFINITY),
                    ..r
                },
                PhysicsError::NonFinite,
            ),
            (
                Ray2d {
                    dir: Vec2::ZERO,
                    ..r
                },
                PhysicsError::InvalidParameter,
            ),
            (
                Ray2d {
                    max_t: f32::INFINITY,
                    ..r
                },
                PhysicsError::NonFinite,
            ),
            (Ray2d { max_t: -1., ..r }, PhysicsError::InvalidParameter),
        ] {
            assert_eq!(w.cast_ray(ray, CollisionFilter::ALL), Err(error));
        }
        assert_eq!(
            w.cast_ray(
                r,
                QueryFilter2d {
                    body_types: 8,
                    ..hollow
                }
            ),
            Err(PhysicsError::InvalidParameter)
        );
        let mut ids = Vec::new();
        let query = Shape2d::Circle(Circle2d::try_new(0.25).unwrap());
        w.overlap_shape(&query, Transform2::IDENTITY, hollow, &mut ids)
            .unwrap();
        assert!(ids.is_empty());
        w.overlap_shape(&query, Transform2::IDENTITY, CollisionFilter::ALL, &mut ids)
            .unwrap();
        assert_eq!(ids, [near]);
        w.overlap_point(Vec2::ZERO, hollow, &mut ids).unwrap();
        assert!(ids.is_empty());
        w.overlap_point(Vec2::X, hollow, &mut ids).unwrap();
        assert_eq!(ids, [near]);
        let tf = Transform2::IDENTITY;
        let front = QueryFilter2d {
            back_face_mode: BackFaceMode::IgnoreBackFaces,
            ..hollow
        };
        for angle in [0., 0.5] {
            let cast = |d, filter| {
                w.cast_shape_nonlinear(&query, tf, d, angle, filter)
                    .unwrap()
            };
            assert!(cast(Vec2::X * 0.5, hollow).is_none());
            assert!(cast(Vec2::X, front).is_none());
            let hit = cast(Vec2::X, hollow).unwrap();
            assert!(hit.back_face);
            assert!((hit.fraction - 0.75).abs() < 1e-5);
            assert_eq!(hit.contact_normal, -Vec2::X);
            assert_eq!(hit.witness_target, Vec2::X);
        }
        let mut contacts = Vec::new();
        w.collide_shape(&query, tf, 0.74, hollow, &mut contacts)
            .unwrap();
        assert!(contacts.is_empty());
        w.collide_shape(&query, tf, 0.75, hollow, &mut contacts)
            .unwrap();
        assert_eq!(contacts.len(), 1);
        assert!(contacts[0].back_face);
        assert_eq!(contacts[0].separation, 0.75);
    }

    #[test]
    fn oriented_segments_share_back_face_policy_across_queries() {
        let mut w = World2d::new();
        let body = w.create_body(BodyDesc2d::static_at(Vec2::ZERO)).unwrap();
        let edge = Shape2d::Segment(Segment2d::try_new(-Vec2::X, Vec2::X).unwrap());
        w.attach_shape(body, ShapeDesc2d::new(edge)).unwrap();
        w.sync_queries().unwrap();
        let query = Shape2d::Circle(Circle2d::try_new(0.25).unwrap());
        let front_only = QueryFilter2d {
            back_face_mode: BackFaceMode::IgnoreBackFaces,
            ..QueryFilter2d::ALL
        };
        for side in [-1., 1.] {
            let origin = Vec2::Y * side;
            let ray = Ray2d {
                origin,
                dir: -origin,
                max_t: 2.,
            };
            let front = side > 0.;
            assert_eq!(
                w.cast_ray(ray, CollisionFilter::ALL)
                    .unwrap()
                    .unwrap()
                    .back_face,
                !front
            );
            assert_eq!(w.cast_ray(ray, front_only).unwrap().is_some(), front);
            assert_eq!(
                w.project_point(origin, 1., front_only).unwrap().is_some(),
                front
            );
            let pose = |p| Transform2 {
                p,
                q: Rot2::IDENTITY,
            };
            assert_eq!(
                w.cast_shape(&query, pose(origin), -origin, front_only)
                    .unwrap()
                    .is_some(),
                front
            );
            let mut contacts = Vec::new();
            let mut overlaps = Vec::new();
            w.collide_shape(&query, pose(origin * 0.2), 0., front_only, &mut contacts)
                .unwrap();
            w.overlap_shape(&query, pose(origin * 0.2), front_only, &mut overlaps)
                .unwrap();
            assert_eq!(!contacts.is_empty(), front);
            assert_eq!(!overlaps.is_empty(), front);
        }
    }
}
