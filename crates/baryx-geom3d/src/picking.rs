//! Shared ray collectors and a triangle index without collision cooking.
use crate::{
    precision::{narrow, rotate, wide},
    trimesh::{SurfaceTriangle, triangle_normal},
    *,
};
use alloc::vec::Vec;
use baryx_foundation::{
    bvh::*,
    error::PhysicsError,
    math::{Aabb3, DVec3, Transform3, Vec3, max_f64, min_f64},
    simd::{Simd4, Simd4Dispatch, SimdMode, dispatch_simd4},
};

#[allow(non_upper_case_globals)]
impl BackFaceMode {
    /// Reject reverse faces.
    pub const Cull: Self = Self::IgnoreBackFaces;
    /// Accept both orientations.
    pub const DoubleSided: Self = Self::CollideWithBackFaces;
}
/// Ray hit with original double precision parameter and optional scene context.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct QueryHit3d {
    /// Geometric hit, accessible through dereferencing.
    pub hit: ShapeRayHit3d,
    /// Parameter before narrowing for the public shape representation.
    pub precise_t: f64,
    /// Scene insertion index, zero for standalone geometry.
    pub item_index: u32,
    /// Application payload, zero for standalone geometry.
    pub user_data: u64,
}
impl core::ops::Deref for QueryHit3d {
    type Target = ShapeRayHit3d;
    fn deref(&self) -> &Self::Target {
        &self.hit
    }
}
fn cmp(a: &QueryHit3d, b: &QueryHit3d) -> core::cmp::Ordering {
    a.precise_t
        .total_cmp(&b.precise_t)
        .then(a.item_index.cmp(&b.item_index))
        .then(a.subshape_id.cmp(&b.subshape_id))
}
/// Receives candidates in traversal order. A false return stops the entire query.
pub trait QueryCollector3d {
    /// Inclusive upper bound, read again after every candidate.
    fn max_t(&self) -> f64 {
        f64::INFINITY
    }
    /// Accept, ignore or terminate traversal.
    fn add_hit(&mut self, hit: QueryHit3d) -> bool;
}
/// Tracks the nearest hit, breaking ties by scene index and original ordinal.
#[derive(Default, Debug)]
pub struct ClosestHitCollector3d {
    /// Current closest candidate.
    pub hit: Option<QueryHit3d>,
}
impl QueryCollector3d for ClosestHitCollector3d {
    fn max_t(&self) -> f64 {
        self.hit.map_or(f64::INFINITY, |h| h.precise_t)
    }
    fn add_hit(&mut self, h: QueryHit3d) -> bool {
        if self.hit.is_none_or(|old| cmp(&h, &old).is_lt()) {
            self.hit = Some(h)
        }
        true
    }
}
/// Terminates on the first confirmed hit.
#[derive(Default, Debug)]
pub struct AnyHitCollector3d {
    /// First encountered candidate.
    pub hit: Option<QueryHit3d>,
}
impl QueryCollector3d for AnyHitCollector3d {
    fn add_hit(&mut self, h: QueryHit3d) -> bool {
        self.hit = Some(h);
        false
    }
}
/// Appends to reusable storage and orders hits on finish or drop.
pub struct AllHitsCollector3d<'a> {
    out: &'a mut Vec<QueryHit3d>,
}
impl<'a> AllHitsCollector3d<'a> {
    /// Clears the output without releasing capacity.
    pub fn new(out: &'a mut Vec<QueryHit3d>) -> Self {
        out.clear();
        Self { out }
    }
    /// Finalizes ordering and releases the output borrow immediately.
    pub fn finish(self) {
        drop(self);
    }
}
impl Drop for AllHitsCollector3d<'_> {
    fn drop(&mut self) {
        if !self.out.is_sorted_by(|a, b| cmp(a, b).is_le()) {
            self.out.sort_unstable_by(cmp);
        }
    }
}
impl QueryCollector3d for AllHitsCollector3d<'_> {
    fn add_hit(&mut self, h: QueryHit3d) -> bool {
        self.out.push(h);
        true
    }
}

pub(crate) fn lane(n: &Bvh4Node3d, i: usize) -> Aabb3 {
    Aabb3::new(
        Vec3::new(n.min_x[i], n.min_y[i], n.min_z[i]),
        Vec3::new(n.max_x[i], n.max_y[i], n.max_z[i]),
    )
}
#[derive(Clone, Copy)]
pub(crate) struct RayQuery {
    pub ray: Ray3d,
    pub origin: DVec3,
    pub dir: DVec3,
    pub tf: Transform3,
    pub back: BackFaceMode,
    pub mode: SimdMode,
    pub item_index: u32,
    pub user_data: u64,
}
impl RayQuery {
    pub fn new(ray: Ray3d, back: BackFaceMode, mode: SimdMode) -> Option<Self> {
        (ray.origin.is_finite() && ray.dir.is_finite() && ray.max_t.is_finite() && ray.max_t >= 0.)
            .then_some(Self {
                ray,
                origin: wide(ray.origin),
                dir: wide(ray.dir),
                tf: Transform3::IDENTITY,
                back,
                mode,
                item_index: 0,
                user_data: 0,
            })
    }
    pub fn at(self, tf: Transform3, item_index: u32, user_data: u64) -> Self {
        Self {
            origin: rotate(tf.q.conjugate(), wide(self.ray.origin) - wide(tf.p)),
            dir: rotate(tf.q.conjugate(), wide(self.ray.dir)),
            tf,
            item_index,
            user_data,
            ..self
        }
    }
    pub fn walk(
        self,
        tree: &Bvh4Tree3d,
        filter: CollisionFilter,
        c: &mut dyn QueryCollector3d,
        mut leaf: impl FnMut(u32, &mut dyn QueryCollector3d) -> bool,
    ) -> bool {
        self.walk_tree(
            RayTree::Full(tree.nodes(), tree.leaves(), filter),
            c,
            &mut leaf,
        )
    }
    fn walk_tree(
        self,
        tree: RayTree<'_>,
        c: &mut dyn QueryCollector3d,
        mut leaf: impl FnMut(u32, &mut dyn QueryCollector3d) -> bool,
    ) -> bool {
        walk_ray(
            tree,
            self.origin,
            self.dir,
            self.ray.max_t as f64,
            self.mode,
            |id, limit| {
                let keep = leaf(id, c);
                *limit = min_f64(*limit, c.max_t());
                keep
            },
        )
    }
    fn triangle(self, f: SurfaceTriangle, c: &mut dyn QueryCollector3d) -> bool {
        let back_face = trimesh::area_vector(f.vertices).dot(self.dir) > 0.;
        if back_face && self.back == BackFaceMode::Cull {
            return true;
        }
        let r = crate::precision::TriangleRay::new(
            self.origin,
            self.dir,
            min_f64(c.max_t(), self.ray.max_t as f64),
        );
        let Some(t) = r.triangle(f.vertices) else {
            return true;
        };
        let normal = unit_or(
            self.tf
                .q
                .rotate(if back_face { -f.normal } else { f.normal }),
            Vec3::Y,
        );
        let point = narrow(wide(self.ray.origin) + (wide(self.ray.dir) * t));
        c.add_hit(QueryHit3d {
            hit: ShapeRayHit3d {
                t: t as f32,
                normal,
                point,
                triangle_index: Some(f.tri_idx),
                subshape_id: f.id,
                back_face,
            },
            precise_t: if t == 0. { 0. } else { t },
            item_index: self.item_index,
            user_data: self.user_data,
        })
    }
}
pub(crate) fn entry(origin: DVec3, dir: DVec3, b: Aabb3, limit: f64) -> Option<f64> {
    let mut lo = 0.;
    let mut hi = limit;
    for (p, d, a, z) in [
        (origin.x, dir.x, b.min.x, b.max.x),
        (origin.y, dir.y, b.min.y, b.max.y),
        (origin.z, dir.z, b.min.z, b.max.z),
    ] {
        let x = (a as f64 - p).next_down();
        let y = (z as f64 - p).next_up();
        if d == 0. {
            if x > 0. || y < 0. {
                return None;
            }
        } else {
            lo = max_f64(lo, min_f64(x / d, y / d).next_down());
            hi = min_f64(hi, max_f64(x / d, y / d).next_up());
            if lo > hi {
                return None;
            }
        }
    }
    Some(lo)
}
pub(crate) enum RayTree<'a> {
    Full(&'a [Bvh4Node3d], &'a [Bvh4Leaf3d], CollisionFilter),
    Mesh(&'a TriMesh3d),
}
struct Walk<'a, F> {
    tree: RayTree<'a>,
    origin: DVec3,
    dir: DVec3,
    limit: f64,
    leaf: F,
}
pub(crate) fn walk_ray(
    tree: RayTree<'_>,
    origin: DVec3,
    dir: DVec3,
    limit: f64,
    mode: SimdMode,
    leaf: impl FnMut(u32, &mut f64) -> bool,
) -> bool {
    dispatch_simd4(
        mode,
        Walk {
            tree,
            origin,
            dir,
            limit,
            leaf,
        },
    )
}
impl<F: FnMut(u32, &mut f64) -> bool> Simd4Dispatch for Walk<'_, F> {
    type Output = bool;
    fn call<S: Simd4>(self, s: S) -> bool {
        let Walk {
            tree,
            origin,
            dir,
            mut limit,
            mut leaf,
        } = self;
        let root = match tree {
            RayTree::Full(nodes, _, _) => {
                if nodes.is_empty() {
                    return true;
                }
                0
            }
            RayTree::Mesh(m) => (m.accel.nodes.len() - 1) as u32,
        };
        // Reject lanes outside the segment envelope before the precise f64 slab test.
        let end = origin + (dir * limit);
        let span = |p: f64, e: f64| {
            let pad = (p.abs() + e.abs()) * 8. * f64::EPSILON;
            ((min_f64(p, e) - pad) as f32, (max_f64(p, e) + pad) as f32)
        };
        let x = span(origin.x, end.x);
        let y = span(origin.y, end.y);
        let z = span(origin.z, end.z);
        let mask = |a: &[f32; 4], b: &[f32; 4], (l, h): (f32, f32)| {
            s.mask_and(
                s.cmp_le(s.load_f32s(a), s.splat_f32(h.next_up())),
                s.cmp_ge(s.load_f32s(b), s.splat_f32(l.next_down())),
            )
        };
        let mut stack = [(0., root); 128];
        let mut len = 1;
        while len > 0 {
            len -= 1;
            let (near, id) = stack[len];
            let max_t = limit;
            if near > max_t {
                continue;
            }
            let idx = (id & CHILD_INDEX_MASK) as usize;
            if id & IS_LEAF_BIT != 0 {
                match tree {
                    RayTree::Full(_, leaves, filter) => {
                        let l = leaves[idx];
                        if filter.matches(l.filter) && !leaf(l.leaf_id, &mut limit) {
                            return false;
                        }
                    }
                    RayTree::Mesh(m) => {
                        let p = &m.accel.packets[idx];
                        for &i in &p.ids[..p.valid.count_ones() as usize] {
                            if !leaf(i, &mut limit) {
                                return false;
                            }
                        }
                    }
                }
                continue;
            }
            let mut decoded = Bvh4Node3d::EMPTY;
            let n = match tree {
                RayTree::Full(nodes, _, _) => &nodes[idx],
                RayTree::Mesh(m) => {
                    let node = &m.accel.nodes[idx];
                    decoded.child_id = node.child;
                    for (k, (a, b)) in [
                        (&mut decoded.min_x, &mut decoded.max_x),
                        (&mut decoded.min_y, &mut decoded.max_y),
                        (&mut decoded.min_z, &mut decoded.max_z),
                    ]
                    .into_iter()
                    .enumerate()
                    {
                        let (lo, hi) = m.accel.slab(s, node, k);
                        s.store_f32s(lo, a);
                        s.store_f32s(hi, b);
                    }
                    &decoded
                }
            };
            let active = s.bitmask(s.mask_and(
                mask(&n.min_x, &n.max_x, x),
                s.mask_and(mask(&n.min_y, &n.max_y, y), mask(&n.min_z, &n.max_z, z)),
            ));
            let base = len;
            for i in 0..4 {
                let child = n.child_id[i];
                if child == EMPTY_SLOT || active & (1 << i) == 0 {
                    continue;
                }
                if let Some(t) = entry(origin, dir, lane(n, i), max_t) {
                    if len == stack.len() {
                        return false;
                    }
                    let mut j = len;
                    while j > base && stack[j - 1].0 < t {
                        stack[j] = stack[j - 1];
                        j -= 1;
                    }
                    stack[j] = (t, child);
                    len += 1;
                }
            }
        }
        true
    }
}

/// Immutable triangle soup. Only positions, retained faces, ordinals and a BVH4 are stored.
#[derive(Clone, Debug)]
pub struct TriangleBvh3d {
    vertices: Vec<Vec3>,
    indices: Vec<[u32; 3]>,
    originals: Vec<u32>,
    tree: Bvh4Tree3d,
}
impl TriangleBvh3d {
    /// Validates indices and skips zero-area faces without renumbering public IDs.
    pub fn try_new(vertices: Vec<Vec3>, mut indices: Vec<[u32; 3]>) -> Result<Self, PhysicsError> {
        if vertices.iter().any(|v| !v.is_finite()) {
            return Err(PhysicsError::NonFinite);
        }
        if indices.len() > u32::MAX as usize {
            return Err(PhysicsError::CapacityExceeded);
        }
        let mut originals = Vec::new();
        let mut leaves = Vec::new();
        for i in 0..indices.len() {
            let ids = indices[i];
            if ids.iter().any(|&id| id as usize >= vertices.len()) {
                return Err(PhysicsError::InvalidParameter);
            }
            let t = ids.map(|id| vertices[id as usize]);
            if trimesh::area_vector(t).length_squared() == 0. {
                continue;
            }
            let k = originals.len();
            indices[k] = ids;
            originals.push(i as u32);
            leaves.push(Bvh4Leaf3d {
                bounds: export::bounds(t),
                leaf_id: k as u32,
                tie_key: i as u64,
                filter: CollisionFilter::ALL,
            });
        }
        indices.truncate(originals.len());
        let tree = Bvh4Tree3d::try_build_sah(leaves)?;
        Ok(Self {
            vertices,
            indices,
            originals,
            tree,
        })
    }
    /// Copies a borrowed position buffer, including glam vectors with the glam feature.
    pub fn from_slice<V: Copy + Into<Vec3>>(v: &[V], i: &[[u32; 3]]) -> Result<Self, PhysicsError> {
        Self::try_new(v.iter().copied().map(Into::into).collect(), i.to_vec())
    }
    /// Copies plain XYZ arrays without layout assumptions.
    pub fn from_f32_arrays(v: &[[f32; 3]], i: &[[u32; 3]]) -> Result<Self, PhysicsError> {
        Self::try_new(
            v.iter().map(|&[x, y, z]| Vec3::new(x, y, z)).collect(),
            i.to_vec(),
        )
    }
    /// Original positions.
    pub fn vertices(&self) -> &[Vec3] {
        &self.vertices
    }
    /// Retained triangle indices.
    pub fn indices(&self) -> &[[u32; 3]] {
        &self.indices
    }
    /// Original ordinal of each retained triangle.
    pub fn original_indices(&self) -> &[u32] {
        &self.originals
    }
    /// Local hierarchy.
    pub fn bvh(&self) -> &Bvh4Tree3d {
        &self.tree
    }
    /// Estimated bytes including geometry capacities, live BVH nodes, leaves and filters, excluding allocator metadata.
    pub fn memory_bytes(&self) -> usize {
        size_of::<Self>()
            + self.vertices.capacity() * size_of::<Vec3>()
            + self.indices.capacity() * 12
            + self.originals.capacity() * 4
            + core::mem::size_of_val(self.tree.leaves())
            + self.tree.node_count() * (size_of::<Bvh4Node3d>() + size_of::<[u32; 4]>())
    }
    pub(crate) fn face(&self, id: u32) -> SurfaceTriangle {
        let k = id as usize;
        let vertices = self.indices[k].map(|j| self.vertices[j as usize]);
        SurfaceTriangle {
            vertices,
            normal: triangle_normal(vertices),
            id: self.originals[k],
            tri_idx: id,
            angles: [0; 3],
        }
    }
    pub(crate) fn collect(&self, q: RayQuery, c: &mut dyn QueryCollector3d) -> bool {
        q.walk(&self.tree, CollisionFilter::ALL, c, |id, c| {
            q.triangle(self.face(id), c)
        })
    }
    /// Traverses local triangles with a dynamic upper bound.
    pub fn raycast_with_collector(
        &self,
        ray: Ray3d,
        back: BackFaceMode,
        mode: SimdMode,
        c: &mut dyn QueryCollector3d,
    ) {
        if let Some(q) = RayQuery::new(ray, back, mode) {
            self.collect(q, c);
        }
    }
    /// Nearest intersection in local coordinates.
    pub fn raycast_closest(
        &self,
        ray: Ray3d,
        back: BackFaceMode,
        mode: SimdMode,
    ) -> Option<QueryHit3d> {
        let mut c = ClosestHitCollector3d::default();
        self.raycast_with_collector(ray, back, mode, &mut c);
        c.hit
    }
    /// Stops at the first occluder.
    pub fn raycast_any(&self, ray: Ray3d, back: BackFaceMode, mode: SimdMode) -> bool {
        let mut c = AnyHitCollector3d::default();
        self.raycast_with_collector(ray, back, mode, &mut c);
        c.hit.is_some()
    }
    /// Replaces output with all intersections sorted by time and original ordinal.
    pub fn raycast_all(
        &self,
        ray: Ray3d,
        back: BackFaceMode,
        mode: SimdMode,
        out: &mut Vec<QueryHit3d>,
    ) {
        let mut c = AllHitsCollector3d::new(out);
        self.raycast_with_collector(ray, back, mode, &mut c);
        c.finish();
    }
    /// Nearest point in local space. Triangle soups have no interior.
    pub fn project_point(&self, p: Vec3, mode: SimdMode) -> Option<PointProjection3d> {
        self.project_at(Transform3::IDENTITY, p, f64::INFINITY, mode)
            .map(|(h, _)| h)
    }
    pub(crate) fn project_at(
        &self,
        tf: Transform3,
        p: Vec3,
        mut limit: f64,
        mode: SimdMode,
    ) -> Option<(PointProjection3d, f64)> {
        if !p.is_finite() {
            return None;
        }
        let p = rotate(tf.q.conjugate(), wide(p) - wide(tf.p));
        let mut best = None;
        heightfield::visit_nearest(
            self.tree.nodes(),
            self.tree.leaves(),
            [p, p],
            &mut limit,
            mode,
            |id, l| heightfield::project_triangle_into(p, self.face(id), l, &mut best),
        );
        let (v, n, id) = best?;
        let point = narrow(rotate(tf.q, v) + wide(tf.p));
        let distance = precision::sqrt(limit) as f32;
        (point.is_finite() && distance.is_finite()).then_some((
            PointProjection3d {
                point,
                normal: tf.q.rotate(n),
                distance,
                inside: false,
                is_inside: false,
                feature_id: FeatureId3d(id),
                triangle_index: self.originals.binary_search(&id).ok().map(|k| k as u32),
                subshape: id,
                subshape_id: id,
            },
            limit,
        ))
    }
    /// Replaces output with sorted original ordinals of triangles intersecting the local box.
    pub fn query_aabb(&self, b: Aabb3, mode: SimdMode, out: &mut Vec<u32>) {
        out.clear();
        if export::valid_box(b) {
            self.tree
                .query_aabb_with(b, CollisionFilter::ALL, mode, |id| {
                    let f = self.face(id);
                    if export::intersects(f.vertices, b) {
                        out.push(f.id)
                    }
                });
            out.sort_unstable()
        }
    }
    /// Appends intersecting triangles in local space.
    pub fn get_triangles_in_aabb(
        &self,
        b: Aabb3,
        mode: SimdMode,
        v: &mut Vec<Vec3>,
        i: &mut Vec<[u32; 3]>,
    ) {
        if !export::valid_box(b) {
            return;
        }
        let mut w = export::Writer::new(v, i);
        self.tree
            .query_aabb_with(b, CollisionFilter::ALL, mode, |id| {
                let f = self.face(id);
                if export::intersects(f.vertices, b) {
                    w.push(f.vertices)
                }
            })
    }
}
/// Visits one entry per solid or every intersected surface triangle, subject to collector limits.
pub fn raycast_shape_3d_with_collector(
    shape: &Shape3d,
    tf: Transform3,
    ray: Ray3d,
    back: BackFaceMode,
    mode: SimdMode,
    c: &mut dyn QueryCollector3d,
) {
    if let Some(q) = RayQuery::new(ray, back, mode)
        && valid_tf(tf)
        && shape.validate().is_ok()
    {
        collect_shape(shape, q.at(tf, 0, 0), c);
    }
}
pub(crate) fn collect_shape(shape: &Shape3d, q: RayQuery, c: &mut dyn QueryCollector3d) -> bool {
    match shape.baked() {
        Shape3d::TriMesh(m) => q.walk_tree(RayTree::Mesh(m), c, |id, c| {
            q.triangle(m.surface_face(id), c)
        }),
        s @ (Shape3d::HeightField(_) | Shape3d::Voxels(_)) => {
            let blocks = match s {
                Shape3d::HeightField(h) => &h.blocks,
                Shape3d::Voxels(v) => v.blocks(),
                _ => return true,
            };
            let mut leaf = |id, c: &mut dyn QueryCollector3d| {
                let mut keep = true;
                let mut test = |f| {
                    if keep {
                        keep = q.triangle(f, c);
                    }
                };
                match s {
                    Shape3d::HeightField(h) => h.visit_block(id, &mut test),
                    Shape3d::Voxels(v) => v.visit_block(id, None, &mut test),
                    _ => {}
                }
                keep
            };
            q.walk_tree(
                RayTree::Full(blocks.nodes(), blocks.leaves(), CollisionFilter::ALL),
                c,
                &mut leaf,
            )
        }
        _ => {
            if let Some((hit, precise_t)) = query::raycast_shape_3d_precise(
                shape,
                q.tf,
                q.ray,
                RayCastOptions3d::default(),
                q.mode,
            ) && precise_t <= c.max_t()
            {
                return c.add_hit(QueryHit3d {
                    precise_t,
                    hit,
                    item_index: q.item_index,
                    user_data: q.user_data,
                });
            }
            true
        }
    }
}
