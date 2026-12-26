//! Collector policies shared by analytic and indexed ray queries.
use crate::{ShapeParts2d, ShapeRayHit2d, raycast_shape_2d, sweep::valid};
use alloc::vec::Vec;
use baryx_foundation::{
    bvh::Ray2d,
    math::{Transform2, Vec2},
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
    if valid(t) && !c.finished() {
        s.visit_parts(t, |id, s, t| {
            if valid(t)
                && s.validate().is_ok()
                && let Some(h) = raycast_shape_2d(s, t, ray)
                && h.t <= c.max_t()
            {
                c.add_hit(QueryHit2d::new(h, id))
            }
            c.finished()
        });
    }
    c.finish()
}
