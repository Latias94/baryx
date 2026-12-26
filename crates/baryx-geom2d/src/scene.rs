//! Static queries without bodies or solver state.
use crate::{
    AllHitsCollector2d, AnyHitCollector2d, ClosestHitCollector2d, PointProjection2d,
    QueryCollector2d, QueryHit2d, Shape2d, ShapeCastHit2d, cast_shape_2d,
    distance::query_bounds,
    intersection_test_2d, raycast_shape_2d,
    spatial::{Index, valid_box},
    sweep::valid,
    try_project_point_2d,
};
use alloc::vec::Vec;
use baryx_foundation::{
    bvh::{Bvh4Leaf2d, CollisionFilter, Ray2d},
    error::PhysicsError,
    math::{Aabb2, Transform2, Vec2},
    simd::SimdMode,
};

/// Placed geometry and bilateral query masks.
#[derive(Clone, Debug)]
pub struct StaticSceneItem2d {
    /// Local geometry.
    pub shape: Shape2d,
    /// World pose.
    pub transform: Transform2,
    /// Query memberships and masks.
    pub filter: CollisionFilter,
    /// Opaque caller key.
    pub user_data: u64,
}
/// A result with its insertion ordinal and caller payload.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SceneHit2d<T> {
    /// Insertion ordinal.
    pub item_index: u32,
    /// Item payload.
    pub user_data: u64,
    /// Exact query result.
    pub hit: T,
}
/// Stages items in insertion order. Validation occurs on build.
#[derive(Default, Debug)]
pub struct StaticSceneBuilder2d {
    items: Vec<StaticSceneItem2d>,
}
impl StaticSceneBuilder2d {
    /// Empty builder.
    pub fn new() -> Self {
        Self::default()
    }
    /// Append one item.
    pub fn add(&mut self, item: StaticSceneItem2d) -> &mut Self {
        self.items.push(item);
        self
    }
    /// Build an immutable query index.
    pub fn build(self) -> Result<StaticScene2d, PhysicsError> {
        StaticScene2d::try_new(self.items)
    }
}
/// Read-only BVH. Queries use bounded stack storage and reusable output vectors.
#[derive(Default, Debug, Clone)]
pub struct StaticScene2d {
    items: Vec<StaticSceneItem2d>,
    index: Index,
}
impl StaticScene2d {
    /// Begin a scene.
    pub fn builder() -> StaticSceneBuilder2d {
        StaticSceneBuilder2d::default()
    }
    /// Validate every item and build the SAH hierarchy.
    pub fn try_new(items: Vec<StaticSceneItem2d>) -> Result<Self, PhysicsError> {
        let mut leaves = Vec::with_capacity(items.len());
        for (i, item) in items.iter().enumerate() {
            item.shape.validate()?;
            if !valid(item.transform) {
                return Err(PhysicsError::InvalidParameter);
            }
            leaves.push(Bvh4Leaf2d {
                bounds: query_bounds(&item.shape, item.transform),
                leaf_id: i as u32,
                tie_key: i as u64,
                filter: item.filter,
            });
        }
        Ok(Self {
            items,
            index: Index::build(leaves)?,
        })
    }
    /// Replace all items atomically on success.
    pub fn rebuild(&mut self, items: Vec<StaticSceneItem2d>) -> Result<(), PhysicsError> {
        *self = Self::try_new(items)?;
        Ok(())
    }
    /// Items in original insertion order.
    pub fn items(&self) -> &[StaticSceneItem2d] {
        &self.items
    }
    /// Ray query with live bounds and early termination.
    pub fn raycast_with_collector(
        &self,
        ray: Ray2d,
        filter: CollisionFilter,
        mode: SimdMode,
        c: &mut impl QueryCollector2d,
    ) {
        self.index.ray(ray, filter, mode, c, |i| {
            let a = &self.items[i as usize];
            let h = raycast_shape_2d(&a.shape, a.transform, ray)?;
            Some(QueryHit2d {
                user_data: a.user_data,
                item_index: i,
                ..QueryHit2d::new(h, 0)
            })
        })
    }
    /// Nearest hit. Equal distances prefer lower insertion ordinals.
    pub fn raycast_closest(
        &self,
        ray: Ray2d,
        filter: CollisionFilter,
        mode: SimdMode,
    ) -> Option<QueryHit2d> {
        let mut c = ClosestHitCollector2d::default();
        self.raycast_with_collector(ray, filter, mode, &mut c);
        c.hit
    }
    /// First accepted hit in traversal order.
    pub fn raycast_any(
        &self,
        ray: Ray2d,
        filter: CollisionFilter,
        mode: SimdMode,
    ) -> Option<QueryHit2d> {
        let mut c = AnyHitCollector2d::default();
        self.raycast_with_collector(ray, filter, mode, &mut c);
        c.hit
    }
    /// Replace output with all hits sorted by parameter and insertion ordinal.
    pub fn raycast_all(
        &self,
        ray: Ray2d,
        filter: CollisionFilter,
        mode: SimdMode,
        out: &mut Vec<QueryHit2d>,
    ) {
        self.raycast_with_collector(ray, filter, mode, &mut AllHitsCollector2d::new(out))
    }
    /// Replace output with one closest result per input ray, in order.
    pub fn raycast_batch(
        &self,
        rays: &[Ray2d],
        filter: CollisionFilter,
        mode: SimdMode,
        out: &mut Vec<Option<QueryHit2d>>,
    ) {
        out.clear();
        out.extend(rays.iter().map(|&r| self.raycast_closest(r, filter, mode)))
    }
    /// Replace output with sorted indices whose world bounds intersect the region.
    pub fn overlap_aabb(
        &self,
        region: Aabb2,
        filter: CollisionFilter,
        mode: SimdMode,
        out: &mut Vec<u32>,
    ) {
        out.clear();
        if valid_box(region) {
            self.index.tree.query_aabb(region, filter, mode, out);
            out.sort_unstable()
        }
    }
    /// Replace output with sorted indices of geometrically intersecting shapes.
    pub fn overlap_shape(
        &self,
        s: &Shape2d,
        t: Transform2,
        filter: CollisionFilter,
        mode: SimdMode,
        out: &mut Vec<u32>,
    ) {
        out.clear();
        if !valid(t) || s.validate().is_err() {
            return;
        }
        self.overlap_aabb(query_bounds(s, t), filter, mode, out);
        out.retain(|&i| {
            let a = &self.items[i as usize];
            intersection_test_2d(s, t, &a.shape, a.transform)
        })
    }
    /// Cast a solid along the full displacement, returning the earliest fraction in [0, 1].
    pub fn cast_shape(
        &self,
        s: &Shape2d,
        t: Transform2,
        d: Vec2,
        filter: CollisionFilter,
        mode: SimdMode,
    ) -> Option<SceneHit2d<ShapeCastHit2d>> {
        if !valid(t) || s.validate().is_err() || !d.is_finite() {
            return None;
        }
        let start = query_bounds(s, t);
        let region = start.union(Aabb2::from_f64_offset(start, d.into()));
        let mut best: Option<SceneHit2d<ShapeCastHit2d>> = None;
        self.index.tree.query_aabb_with(region, filter, mode, |i| {
            let a = &self.items[i as usize];
            if let Some(mut h) = cast_shape_2d(s, t, d, &a.shape, a.transform, 1., mode)
                && best.is_none_or(|b| (h.fraction, i) < (b.hit.fraction, b.item_index))
            {
                h.target_id = a.user_data;
                best = Some(SceneHit2d {
                    hit: h,
                    item_index: i,
                    user_data: a.user_data,
                })
            }
        });
        best
    }
    /// Closest item boundary by near-first branch and bound.
    pub fn project_point(
        &self,
        p: Vec2,
        filter: CollisionFilter,
        mode: SimdMode,
    ) -> Option<SceneHit2d<PointProjection2d>> {
        let (i, hit) = self.index.nearest(p, filter, mode, |i| {
            let a = &self.items[i as usize];
            try_project_point_2d(&a.shape, a.transform, p, mode)
        })?;
        Some(SceneHit2d {
            item_index: i,
            user_data: self.items[i as usize].user_data,
            hit,
        })
    }
}
