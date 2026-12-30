//! World-free static geometry index.
use crate::{picking::RayQuery, precision::wide, *};
use alloc::{sync::Arc, vec::Vec};
use baryx_foundation::{
    bvh::*,
    error::PhysicsError,
    math::{Aabb3, Transform3, Vec3},
    simd::SimdMode,
};
/// A collision shape or lightweight picking mesh.
#[derive(Clone, Debug)]
pub enum StaticGeometry3d {
    /// Built-in shape, including terrain and scaled instances.
    Shape(Shape3d),
    /// Shared triangle index without contact data.
    Triangles(Arc<TriangleBvh3d>),
}
impl From<Shape3d> for StaticGeometry3d {
    fn from(s: Shape3d) -> Self {
        Self::Shape(s)
    }
}
impl From<Arc<TriangleBvh3d>> for StaticGeometry3d {
    fn from(m: Arc<TriangleBvh3d>) -> Self {
        Self::Triangles(m)
    }
}
/// Scene instance with stable insertion index.
#[derive(Clone, Debug)]
pub struct StaticSceneItem3d {
    /// Geometry in the instance frame.
    pub geometry: StaticGeometry3d,
    /// Rigid placement.
    pub transform: Transform3,
    /// Bilateral masks.
    pub filter: CollisionFilter,
    /// Application identifier.
    pub user_data: u64,
}
impl StaticSceneItem3d {
    /// Creates an instance from either geometry type.
    pub fn new(
        geometry: impl Into<StaticGeometry3d>,
        transform: Transform3,
        filter: CollisionFilter,
        user_data: u64,
    ) -> Self {
        Self {
            geometry: geometry.into(),
            transform,
            filter,
            user_data,
        }
    }
}
/// Scene query result with application context.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SceneHit3d<T> {
    /// Stable insertion index.
    pub item_index: u32,
    /// Application identifier.
    pub user_data: u64,
    /// Geometric result in world space.
    pub hit: T,
}
impl<T> core::ops::Deref for SceneHit3d<T> {
    type Target = T;
    fn deref(&self) -> &T {
        &self.hit
    }
}
/// Stages items in insertion order. Validation occurs on build.
#[derive(Default, Debug)]
pub struct StaticSceneBuilder3d {
    items: Vec<StaticSceneItem3d>,
}
impl StaticSceneBuilder3d {
    /// Empty builder.
    pub fn new() -> Self {
        Self::default()
    }
    /// Append one item.
    pub fn add(&mut self, item: StaticSceneItem3d) -> &mut Self {
        self.items.push(item);
        self
    }
    /// Build an immutable query index.
    pub fn build(self) -> Result<StaticScene3d, PhysicsError> {
        StaticScene3d::try_new(self.items)
    }
}
/// Static top-level BVH. All query buffers belong to the caller.
#[derive(Clone, Debug, Default)]
pub struct StaticScene3d {
    items: Vec<StaticSceneItem3d>,
    tree: Bvh4Tree3d,
    planes: Vec<u32>,
}
impl StaticScene3d {
    /// Begin a scene.
    pub fn builder() -> StaticSceneBuilder3d {
        StaticSceneBuilder3d::default()
    }
    /// Replace all items atomically on success.
    pub fn rebuild(&mut self, items: Vec<StaticSceneItem3d>) -> Result<(), PhysicsError> {
        *self = Self::try_new(items)?;
        Ok(())
    }
    /// Builds a static scene. Infinite half-spaces are tested separately. Empty items retain their slot.
    pub fn try_new(items: Vec<StaticSceneItem3d>) -> Result<Self, PhysicsError> {
        if items.len() > u32::MAX as usize {
            return Err(PhysicsError::CapacityExceeded);
        }
        let mut leaves = Vec::new();
        let mut planes = Vec::new();
        for (i, item) in items.iter().enumerate() {
            let tf = item.transform;
            if !valid_tf(tf) {
                return Err(PhysicsError::InvalidParameter);
            }
            let bounds = match &item.geometry {
                StaticGeometry3d::Shape(s) => {
                    s.validate()?;
                    if s.is_empty() {
                        continue;
                    }
                    if matches!(s.baked(), Shape3d::HalfSpace(_)) {
                        planes.push(i as u32);
                        continue;
                    }
                    s.compute_aabb(tf)
                }
                StaticGeometry3d::Triangles(m) => {
                    if m.indices().is_empty() {
                        continue;
                    }
                    heightfield::grid_world_aabb(m.bvh().root_bounds(), tf)
                }
            };
            if !export::valid_box(bounds) {
                return Err(PhysicsError::NonFinite);
            }
            leaves.push(Bvh4Leaf3d {
                bounds,
                leaf_id: i as u32,
                tie_key: i as u64,
                filter: item.filter,
            });
        }
        Ok(Self {
            items,
            planes,
            tree: Bvh4Tree3d::try_build_sah(leaves)?,
        })
    }
    /// Input order, including empty slots.
    pub fn items(&self) -> &[StaticSceneItem3d] {
        &self.items
    }
    /// Visits ray intersections until the collector terminates or the tree is exhausted.
    pub fn raycast_with_collector(
        &self,
        ray: Ray3d,
        filter: CollisionFilter,
        back: BackFaceMode,
        mode: SimdMode,
        c: &mut dyn QueryCollector3d,
    ) {
        let Some(q) = RayQuery::new(ray, back, mode) else {
            return;
        };
        let visit = |id: u32, c: &mut dyn QueryCollector3d| {
            let a = &self.items[id as usize];
            let q = q.at(a.transform, id, a.user_data);
            match &a.geometry {
                StaticGeometry3d::Shape(s) => picking::collect_shape(s, q, c),
                StaticGeometry3d::Triangles(m) => m.collect(q, c),
            }
        };
        for &id in &self.planes {
            if filter.matches(self.items[id as usize].filter) && !visit(id, c) {
                return;
            }
        }
        q.walk(&self.tree, filter, c, visit);
    }
    /// Writes one nearest hit or miss per input ray, preserving input order and buffer capacity.
    pub fn raycast_batch(
        &self,
        rays: &[Ray3d],
        filter: CollisionFilter,
        back: BackFaceMode,
        mode: SimdMode,
        out: &mut Vec<Option<QueryHit3d>>,
    ) {
        out.clear();
        out.extend(
            rays.iter()
                .map(|&ray| self.raycast_closest(ray, filter, back, mode)),
        );
    }
    /// Projects a batch of world positions, preserving input order and reusing caller storage.
    pub fn project_points(
        &self,
        points: &[Vec3],
        filter: CollisionFilter,
        mode: SimdMode,
        out: &mut Vec<Option<SceneHit3d<PointProjection3d>>>,
    ) {
        out.clear();
        out.extend(points.iter().map(|&p| self.project_point(p, filter, mode)));
    }
    /// Closest filtered intersection.
    pub fn raycast_closest(
        &self,
        ray: Ray3d,
        filter: CollisionFilter,
        back: BackFaceMode,
        mode: SimdMode,
    ) -> Option<QueryHit3d> {
        let mut c = ClosestHitCollector3d::default();
        self.raycast_with_collector(ray, filter, back, mode, &mut c);
        c.hit
    }
    /// Stops on the first filtered intersection.
    pub fn raycast_any(
        &self,
        ray: Ray3d,
        filter: CollisionFilter,
        back: BackFaceMode,
        mode: SimdMode,
    ) -> bool {
        let mut c = AnyHitCollector3d::default();
        self.raycast_with_collector(ray, filter, back, mode, &mut c);
        c.hit.is_some()
    }
    /// Writes sorted intersections into reusable storage.
    pub fn raycast_all(
        &self,
        ray: Ray3d,
        filter: CollisionFilter,
        back: BackFaceMode,
        mode: SimdMode,
        out: &mut Vec<QueryHit3d>,
    ) {
        let mut c = AllHitsCollector3d::new(out);
        self.raycast_with_collector(ray, filter, back, mode, &mut c);
        c.finish();
    }
    /// Writes sorted indices of overlapping instance bounds.
    pub fn overlap_aabb(
        &self,
        b: Aabb3,
        filter: CollisionFilter,
        mode: SimdMode,
        out: &mut Vec<u32>,
    ) {
        out.clear();
        if !export::valid_box(b) {
            return;
        }
        self.tree
            .query_aabb_with(b, filter, mode, |id| out.push(id));
        for &id in &self.planes {
            let a = &self.items[id as usize];
            if filter.matches(a.filter)
                && let StaticGeometry3d::Shape(s) = &a.geometry
                && let Shape3d::HalfSpace(h) = s.baked()
            {
                let n = precision::rotate(a.transform.q, wide(h.normal));
                if visible(b, n, a.transform.p, h.offset) {
                    out.push(id)
                }
            }
        }
        out.sort_unstable();
    }
    /// Writes sorted indices of geometrically intersecting instances.
    pub fn overlap_shape(
        &self,
        s: &Shape3d,
        t: Transform3,
        filter: CollisionFilter,
        mode: SimdMode,
        out: &mut Vec<u32>,
    ) {
        out.clear();
        if !valid_tf(t) || s.validate().is_err() || s.is_empty() {
            return;
        }
        let infinite = matches!(s.baked(), Shape3d::HalfSpace(_));
        let b = if infinite {
            self.tree.root_bounds()
        } else {
            s.compute_aabb(t)
        };
        if infinite {
            out.extend(
                self.items
                    .iter()
                    .enumerate()
                    .filter(|(_, a)| filter.matches(a.filter))
                    .map(|(i, _)| i as u32),
            )
        } else {
            self.overlap_aabb(b, filter, mode, out);
        }
        out.retain(|&id| {
            let a = &self.items[id as usize];
            match &a.geometry {
                StaticGeometry3d::Shape(other) => {
                    intersection_test_3d(s, t, other, a.transform, mode)
                }
                StaticGeometry3d::Triangles(m) => {
                    let mut hit = false;
                    let area = if infinite {
                        m.bvh().root_bounds()
                    } else {
                        export::local_box(a.transform, b)
                    };
                    m.bvh()
                        .query_aabb_with(area, CollisionFilter::ALL, mode, |k| {
                            hit = hit
                                || separation::overlaps_triangle(
                                    s,
                                    t,
                                    m.face(k).vertices,
                                    a.transform,
                                    mode,
                                )
                        });
                    hit
                }
            }
        });
    }
    /// Earliest linear convex sweep hit in [0, max_fraction].
    pub fn cast_shape(
        &self,
        s: &Shape3d,
        t: Transform3,
        d: Vec3,
        max_fraction: f32,
        filter: CollisionFilter,
        mode: SimdMode,
    ) -> Option<SceneHit3d<ShapeCastHit3d>> {
        if !d.is_finite() || !max_fraction.is_finite() || max_fraction < 0. {
            return None;
        }
        let b = s.compute_aabb(t);
        if !export::valid_box(b) {
            return None;
        }
        let swept = b.union(Aabb3::from_f64_offset(b, wide(d) * (max_fraction as f64)));
        let mut best: Option<SceneHit3d<ShapeCastHit3d>> = None;
        let mut visit = |id: u32| {
            let a = &self.items[id as usize];
            let end = best.map_or(max_fraction, |h| {
                baryx_foundation::math::min_f32(h.fraction.next_up(), max_fraction)
            });
            let hit = match &a.geometry {
                StaticGeometry3d::Shape(other) => {
                    cast_shape_3d(s, t, d, other, a.transform, end, mode)
                }
                StaticGeometry3d::Triangles(m) => {
                    sweep::cast_index(s, t, d, m, a.transform, end, mode)
                }
            };
            if let Some(mut hit) = hit
                && best.is_none_or(|old| {
                    (hit.precise_fraction, id) < (old.precise_fraction, old.item_index)
                })
            {
                hit.target_id = id as u64;
                best = Some(SceneHit3d {
                    hit,
                    user_data: a.user_data,
                    item_index: id,
                });
            }
        };
        for &id in &self.planes {
            if filter.matches(self.items[id as usize].filter) {
                visit(id)
            }
        }
        self.tree.query_aabb_with(swept, filter, mode, visit);
        best
    }
    /// Nearest boundary, pruned by squared point-to-node distance.
    pub fn project_point(
        &self,
        p: Vec3,
        filter: CollisionFilter,
        mode: SimdMode,
    ) -> Option<SceneHit3d<PointProjection3d>> {
        if !p.is_finite() {
            return None;
        }
        let mut best: Option<SceneHit3d<PointProjection3d>> = None;
        let mut limit = f64::INFINITY;
        let mut visit = |id: u32, l: &mut f64| {
            let a = &self.items[id as usize];
            if !filter.matches(a.filter) {
                return;
            }
            let h = match &a.geometry {
                StaticGeometry3d::Shape(s) => sweep::project_precise(s, a.transform, p, *l, mode),
                StaticGeometry3d::Triangles(m) => m.project_at(a.transform, p, *l, mode),
            };
            if let Some((hit, d2)) = h
                && best.is_none_or(|old| (d2, id) < (*l, old.item_index))
            {
                *l = d2;
                best = Some(SceneHit3d {
                    hit,
                    item_index: id,
                    user_data: a.user_data,
                });
            }
        };
        for &id in &self.planes {
            visit(id, &mut limit)
        }
        heightfield::visit_nearest(
            self.tree.nodes(),
            self.tree.leaves(),
            [wide(p), wide(p)],
            &mut limit,
            mode,
            visit,
        );
        best
    }
    /// Culls finite bounds against six outward planes (inside means n dot p <= offset).
    /// Infinite half-spaces are conservatively included.
    pub fn query_frustum(&self, planes: &[Plane3; 6], filter: CollisionFilter, out: &mut Vec<u32>) {
        out.clear();
        if planes
            .iter()
            .any(|p| !p.normal.is_finite() || p.normal == Vec3::ZERO || !p.offset.is_finite())
        {
            return;
        }
        fn walk(
            tree: &Bvh4Tree3d,
            k: usize,
            planes: &[Plane3; 6],
            filter: CollisionFilter,
            out: &mut Vec<u32>,
        ) {
            let Some(n) = tree.nodes().get(k) else {
                return;
            };
            for (i, id) in n.child_id.iter().copied().enumerate() {
                if id == EMPTY_SLOT
                    || !planes.iter().all(|&p| {
                        visible(picking::lane(n, i), wide(p.normal), Vec3::ZERO, p.offset)
                    })
                {
                    continue;
                }
                let idx = (id & CHILD_INDEX_MASK) as usize;
                if id & IS_LEAF_BIT != 0 {
                    let l = tree.leaves()[idx];
                    if filter.matches(l.filter) {
                        out.push(l.leaf_id)
                    }
                } else {
                    walk(tree, idx, planes, filter, out)
                }
            }
        }
        walk(&self.tree, 0, planes, filter, out);
        out.extend(
            self.planes
                .iter()
                .copied()
                .filter(|&id| filter.matches(self.items[id as usize].filter)),
        );
        out.sort_unstable();
    }
}
fn visible(b: Aabb3, n: baryx_foundation::math::DVec3, origin: Vec3, offset: f32) -> bool {
    let v = Vec3::new(
        if n.x >= 0. { b.min.x } else { b.max.x },
        if n.y >= 0. { b.min.y } else { b.max.y },
        if n.z >= 0. { b.min.z } else { b.max.z },
    );
    n.dot(wide(v) - wide(origin)) <= offset as f64
}

#[cfg(test)]
#[test]
fn builder_preserves_order_and_rebuild_is_atomic() {
    let item = |key| {
        StaticSceneItem3d::new(
            Shape3d::Sphere(Sphere3d::try_new(1.).unwrap()),
            Transform3::IDENTITY,
            CollisionFilter::ALL,
            key,
        )
    };
    let mut builder = StaticScene3d::builder();
    builder.add(item(7)).add(item(4));
    let mut scene = builder.build().unwrap();
    let mut bad = item(5);
    bad.transform.p.x = f32::NAN;
    assert!(scene.rebuild(alloc::vec![bad]).is_err());
    assert_eq!(scene.items()[0].user_data, 7);
    assert_eq!(scene.items()[1].user_data, 4);
    scene.rebuild(alloc::vec![item(11)]).unwrap();
    assert_eq!(scene.items().len(), 1);
    assert_eq!(scene.items()[0].user_data, 11);
}
