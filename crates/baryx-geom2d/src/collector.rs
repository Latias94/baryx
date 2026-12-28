//! Collector policies shared by analytic and indexed ray queries.
use crate::{
    PointProjection2d, ShapeParts2d, ShapeRayHit2d,
    precision::{outward, wide},
    query::RayDirection2d,
    valid_tf,
};
use alloc::vec::Vec;
use baryx_foundation::{
    bvh::{Bvh4Tree2d, CollisionFilter, Ray2d, VisitControl},
    math::{Transform2, Vec2},
    simd::SimdMode,
};
use core::cmp::Ordering;

/// A ray hit carrying its source identity.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct QueryHit2d {
    /// Parameter along the unnormalized ray.
    pub t: f32,
    /// World intersection point.
    pub point: Vec2,
    /// World surface normal.
    pub normal: Vec2,
    /// Scene index or original primitive ordinal.
    pub item_index: u32,
    /// Original primitive or compound child ordinal.
    pub subshape_id: u32,
    /// Caller payload, zero outside a scene.
    pub user_data: u64,
}
impl QueryHit2d {
    pub(crate) fn new(h: ShapeRayHit2d, id: u32) -> Self {
        Self {
            t: h.t + 0.,
            point: h.point,
            normal: h.normal,
            item_index: id,
            subshape_id: id,
            user_data: 0,
        }
    }
    fn compare(&self, b: &Self) -> Ordering {
        self.t.total_cmp(&b.t).then_with(|| {
            (self.item_index, self.user_data, self.subshape_id).cmp(&(
                b.item_index,
                b.user_data,
                b.subshape_id,
            ))
        })
    }
}
/// Stateful ray traversal policy. Bounds are inclusive so equal hits can break ties.
pub trait QueryCollector2d {
    /// Current upper parameter limit.
    fn max_t(&self) -> f32 {
        f32::INFINITY
    }
    /// Whether traversal should stop immediately.
    fn finished(&self) -> bool {
        false
    }
    /// Receives one exact hit.
    fn add_hit(&mut self, hit: QueryHit2d);
    /// Finalizes a traversal, e.g. sorting all hits in place.
    fn finish(&mut self) {}
}
/// Nearest hit, with ties resolved by input index then payload.
#[derive(Default, Debug)]
pub struct ClosestHitCollector2d {
    /// Best hit so far.
    pub hit: Option<QueryHit2d>,
}
impl QueryCollector2d for ClosestHitCollector2d {
    fn max_t(&self) -> f32 {
        self.hit.map_or(f32::INFINITY, |h| h.t)
    }
    fn add_hit(&mut self, h: QueryHit2d) {
        if self.hit.is_none_or(|old| h.compare(&old).is_lt()) {
            self.hit = Some(h)
        }
    }
}
/// Stops at the first exact hit in deterministic traversal order.
#[derive(Default, Debug)]
pub struct AnyHitCollector2d {
    /// First accepted hit.
    pub hit: Option<QueryHit2d>,
}
impl QueryCollector2d for AnyHitCollector2d {
    fn finished(&self) -> bool {
        self.hit.is_some()
    }
    fn add_hit(&mut self, h: QueryHit2d) {
        self.hit.get_or_insert(h);
    }
}
/// Collects sorted hits using caller storage and in-place unstable sorting.
pub struct AllHitsCollector2d<'a> {
    hits: &'a mut Vec<QueryHit2d>,
}
impl<'a> AllHitsCollector2d<'a> {
    /// Clears the output, retaining its capacity.
    pub fn new(hits: &'a mut Vec<QueryHit2d>) -> Self {
        hits.clear();
        Self { hits }
    }
    /// Borrow collected hits.
    pub fn hits(&self) -> &[QueryHit2d] {
        self.hits
    }
}
impl QueryCollector2d for AllHitsCollector2d<'_> {
    fn add_hit(&mut self, h: QueryHit2d) {
        self.hits.push(h)
    }
    fn finish(&mut self) {
        self.hits.sort_unstable_by(QueryHit2d::compare)
    }
}
/// Emits the first surface hit per primitive, respecting the collector's live bound.
pub fn raycast_shape_2d_with_collector(
    s: &impl ShapeParts2d,
    t: Transform2,
    ray: Ray2d,
    c: &mut impl QueryCollector2d,
) {
    if valid_tf(t)
        && !c.finished()
        && ray.origin.is_finite()
        && ray.dir.is_finite()
        && ray.max_t.is_finite()
        && ray.max_t >= 0.
    {
        let dir = RayDirection2d::new(ray.dir);
        let end = wide(ray.origin) + wide(ray.dir) * f64::from(ray.max_t);
        let region = outward(end, end, 0., 0.)
            .union(baryx_foundation::math::Aabb2::new(ray.origin, ray.origin));
        s.visit_region(t, region, |id, s, t| {
            if let Some(h) = dir.cast(s, t, ray.origin, ray.max_t)
                && h.t <= c.max_t()
            {
                c.add_hit(QueryHit2d::new(h, id))
            }
            c.finished()
        });
    }
    c.finish()
}

// Keep the analytic test on the original ray. The BVH limit is inclusive so
// equal rounded hits can still compete by source ordinal.
pub(crate) fn collect_ray(
    tree: &Bvh4Tree2d,
    ray: Ray2d,
    filter: CollisionFilter,
    mode: SimdMode,
    c: &mut impl QueryCollector2d,
    mut test: impl FnMut(u32) -> Option<QueryHit2d>,
) {
    if !c.finished() && ray.max_t.is_finite() {
        // A collector reused across trees may already hold a rounded hit.
        let max_t = baryx_foundation::math::min_f32(ray.max_t, c.max_t().next_up());
        tree.visit_ray(Ray2d { max_t, ..ray }, filter, mode, |leaf, _, limit| {
            if let Some(h) = test(leaf.leaf_id)
                && h.t <= limit
                && h.t <= c.max_t()
            {
                c.add_hit(h);
            }
            if c.finished() {
                VisitControl::Stop
            } else {
                // The BVH accepts an exact endpoint. Keep the rest of the
                // hit's rounding bin for ties, filtered by c.max_t() above.
                VisitControl::Clip(c.max_t().next_up())
            }
        });
    }
    c.finish();
}

pub(crate) fn nearest_projection(
    tree: &Bvh4Tree2d,
    p: Vec2,
    filter: CollisionFilter,
    mut test: impl FnMut(u32) -> Option<PointProjection2d>,
) -> Option<(u32, PointProjection2d)> {
    let mut best: Option<(u32, PointProjection2d)> = None;
    tree.visit_closest_point(p, f32::INFINITY, filter, |leaf, _, _| {
        let i = leaf.leaf_id;
        if let Some(h) = test(i)
            && best.is_none_or(|(j, b)| (h.distance, i) < (b.distance, j))
        {
            best = Some((i, h));
            // Account for the rounded distance and the BVH's f32 squared norm.
            let d = h.distance * (1. + 4. * f32::EPSILON);
            VisitControl::Clip((d * d).next_up())
        } else {
            VisitControl::Continue
        }
    });
    best
}
