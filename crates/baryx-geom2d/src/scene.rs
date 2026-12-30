//! Static queries without bodies or solver state.
use crate::{
    AllHitsCollector2d, AnyHitCollector2d, ClosestHitCollector2d, PointProjection2d,
    QueryCollector2d, QueryHit2d, Shape2d, ShapeCastHit2d,
    bounds::valid_box,
    cast_shape_2d,
    collector::{collect_ray, nearest_projection},
    distance::query_bounds,
    intersection_test_2d, raycast_shape_2d, try_project_point_2d, valid_tf,
};
use alloc::vec::Vec;
use baryx_foundation::{
    bvh::{Bvh4Leaf2d, Bvh4Tree2d, CollisionFilter, Ray2d},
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
impl<T> core::ops::Deref for SceneHit2d<T> {
    type Target = T;
    fn deref(&self) -> &T {
        &self.hit
    }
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
    index: Bvh4Tree2d,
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
            if !valid_tf(item.transform) {
                return Err(PhysicsError::InvalidParameter);
            }
            let bounds = query_bounds(&item.shape, item.transform);
            if !valid_box(bounds) {
                return Err(PhysicsError::NonFinite);
            }
            leaves.push(Bvh4Leaf2d {
                bounds,
                leaf_id: i as u32,
                tie_key: i as u64,
                filter: item.filter,
            });
        }
        Ok(Self {
            items,
            index: Bvh4Tree2d::try_build_sah(leaves)?,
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
        collect_ray(&self.index, ray, filter, mode, c, |i| {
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
    /// Whether any item accepts the ray.
    pub fn raycast_any(&self, ray: Ray2d, filter: CollisionFilter, mode: SimdMode) -> bool {
        let mut c = AnyHitCollector2d::default();
        self.raycast_with_collector(ray, filter, mode, &mut c);
        c.hit.is_some()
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
            self.index.query_aabb(region, filter, mode, out);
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
        if !valid_tf(t) || s.validate().is_err() {
            return;
        }
        self.overlap_aabb(query_bounds(s, t), filter, mode, out);
        out.retain(|&i| {
            let a = &self.items[i as usize];
            intersection_test_2d(s, t, &a.shape, a.transform)
        })
    }
    /// Earliest sweep hit up to the inclusive fraction limit in [0, 1].
    /// The target ID is the insertion index, independent of the caller payload.
    pub fn cast_shape(
        &self,
        s: &Shape2d,
        t: Transform2,
        d: Vec2,
        max_fraction: f32,
        filter: CollisionFilter,
        mode: SimdMode,
    ) -> Option<SceneHit2d<ShapeCastHit2d>> {
        if !valid_tf(t)
            || s.validate().is_err()
            || !d.is_finite()
            || !(0.0..=1.).contains(&max_fraction)
        {
            return None;
        }
        let start = query_bounds(s, t);
        let region = start.union(Aabb2::from_f64_offset(
            start,
            crate::precision::wide(d) * f64::from(max_fraction),
        ));
        let mut best: Option<SceneHit2d<ShapeCastHit2d>> = None;
        self.index.query_aabb_with(region, filter, mode, |i| {
            let a = &self.items[i as usize];
            if let Some(mut h) = cast_shape_2d(s, t, d, &a.shape, a.transform, max_fraction, mode)
                && best.is_none_or(|b| (h.fraction, i) < (b.hit.fraction, b.item_index))
            {
                h.target_id = u64::from(i);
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
        let (i, hit) = nearest_projection(&self.index, p, filter, |i| {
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

#[test]
fn scene_cast_limits_and_target_ids_are_independent_of_payloads() {
    let mode: baryx_foundation::BackFaceMode = crate::BackFaceMode::default();
    assert_eq!(mode, crate::BackFaceMode::CollideWithBackFaces);
    let ball = Shape2d::Circle(crate::Circle2d::try_new(0.5).unwrap());
    let t = Transform2::IDENTITY;
    let filter = CollisionFilter::ALL;
    let scene = StaticScene2d::try_new(
        [-3., 3.]
            .map(|x| StaticSceneItem2d {
                shape: ball.clone(),
                transform: Transform2 {
                    p: Vec2::X * x,
                    ..t
                },
                filter,
                user_data: 0,
            })
            .into(),
    )
    .unwrap();
    for mode in [SimdMode::Scalar4, SimdMode::Auto] {
        let ray = Ray2d {
            origin: Vec2::ZERO,
            dir: Vec2::X,
            max_t: 3.,
        };
        assert!(scene.raycast_any(ray, filter, mode));
        assert!(!scene.raycast_any(ray, CollisionFilter::NONE, mode));
        for (index, d) in [(0, -Vec2::X * 4.), (1, Vec2::X * 4.)] {
            let cast = |limit| scene.cast_shape(&ball, t, d, limit, filter, mode);
            for limit in [-1., f32::NAN, f32::INFINITY, 0.25] {
                assert!(cast(limit).is_none());
            }
            let h = cast(0.5).unwrap();
            assert_eq!(h.item_index, index);
            assert_eq!(h.target_id, u64::from(index));
            assert_eq!(h.user_data, 0);
            // The conservative sweep rounds down by at most one ULP here.
            assert!((0.5_f32.next_down()..=0.5).contains(&h.fraction));
            assert_eq!(h.fraction, cast(1.).unwrap().fraction);
        }
    }
}
