//! Read-only indexed linework and conforming triangular regions.
use crate::{
    ClosestHitCollector2d, FeatureId, Outline2d, PointProjection2d, ProjectPoint2d,
    QueryCollector2d, QueryHit2d, ShapeRayHit2d, TessellationConfig2d,
    distance::project_core,
    outline::{emit, local_box},
    precision::{Vector64, wide},
    spatial::{Index, slab, valid_box},
    sweep::valid,
};
use alloc::{collections::BTreeMap, vec::Vec};
use baryx_foundation::{
    bvh::{Bvh4Leaf2d, CollisionFilter, Ray2d},
    error::PhysicsError,
    math::{Aabb2, Transform2, Vec2},
    simd::SimdMode,
};

fn turn(a: Vec2, b: Vec2, p: Vec2) -> f64 {
    wide(b).sub(wide(a)).cross(wide(p).sub(wide(a)))
}
fn triangle(v: [Vec2; 3], p: Vec2) -> bool {
    let [a, b, c] = v;
    let s = [turn(a, b, p), turn(b, c, p), turn(c, a, p)];
    s.iter().all(|&x| x >= 0.) || s.iter().all(|&x| x <= 0.)
}
pub(crate) fn ray_edge(ray: Ray2d, a: Vec2, b: Vec2) -> Option<ShapeRayHit2d> {
    let e = wide(b).sub(wide(a));
    let d = wide(ray.dir);
    let w = wide(a).sub(wide(ray.origin));
    let det = d.cross(e);
    if det == 0. {
        return None;
    }
    let t = w.cross(e) / det;
    let u = w.cross(d) / det;
    if !(0. ..=ray.max_t as f64).contains(&t) || !(0. ..=1.).contains(&u) {
        return None;
    }
    let normal = Vec2::new(-e.y as f32, e.x as f32).normalize_or_zero();
    Some(ShapeRayHit2d {
        t: t as f32 + 0.,
        point: wide(ray.origin).add(d.scale(t)).narrow(),
        normal: (if det > 0. { normal } else { -normal }).flush_subnormal(),
    })
}
#[derive(Clone, Debug)]
struct Indexed<const N: usize, V> {
    vertices: V,
    faces: Vec<[u32; N]>,
    index: Index,
}
impl<const N: usize, V: AsRef<[Vec2]>> Indexed<N, V> {
    fn build(storage: V, faces: Vec<[u32; N]>) -> Result<Self, PhysicsError> {
        let vertices = storage.as_ref();
        if vertices.iter().any(|v| !v.is_finite()) {
            return Err(PhysicsError::NonFinite);
        }
        let mut leaves = Vec::with_capacity(faces.len());
        for (id, f) in faces.iter().enumerate() {
            if f.iter().any(|&i| i as usize >= vertices.len()) {
                return Err(PhysicsError::InvalidParameter);
            }
            let v = f.map(|i| vertices[i as usize]);
            if v[0] == v[1] || (N == 3 && turn(v[0], v[1], v[2]) == 0.) {
                return Err(PhysicsError::DegenerateShape);
            }
            let bounds = v
                .iter()
                .fold(Aabb2::EMPTY, |a, &p| a.union(Aabb2::new(p, p)));
            leaves.push(Bvh4Leaf2d {
                bounds,
                leaf_id: id as u32,
                tie_key: id as u64,
                filter: CollisionFilter::ALL,
            });
        }
        Ok(Self {
            vertices: storage,
            faces,
            index: Index::build(leaves)?,
        })
    }
    fn points(&self, id: u32) -> [Vec2; N] {
        self.faces[id as usize].map(|i| self.vertices.as_ref()[i as usize])
    }
}
/// Two-sided independent segments with stable input indices.
#[derive(Clone, Debug)]
pub struct PolylineBvh2d<V = Vec<Vec2>> {
    data: Indexed<2, V>,
}
/// A conforming mesh of filled triangles. Projection excludes shared indexed
/// edges, so interior diagonals do not contribute to boundary distance.
#[derive(Clone, Debug)]
pub struct TriangleMesh2d<V = Vec<Vec2>> {
    data: Indexed<3, V>,
    boundary: Vec<u8>,
}
macro_rules! indexed_api {
    ($name:ident,$n:literal,$faces:ident) => {
        impl $name {
            /// Copy vertices and indices from borrowed slices.
            pub fn try_new(vertices: &[Vec2], indices: &[[u32; $n]]) -> Result<Self, PhysicsError> {
                Self::from_vecs(vertices.to_vec(), indices.to_vec())
            }
            /// Read a tightly packed array buffer without intermediate conversion storage.
            pub fn from_arrays(
                vertices: &[[f32; 2]],
                indices: &[[u32; $n]],
            ) -> Result<Self, PhysicsError> {
                Self::from_vecs(
                    vertices.iter().map(|&[x, y]| Vec2::new(x, y)).collect(),
                    indices.to_vec(),
                )
            }
            /// Adopt the original allocations without copying either input buffer.
            pub fn from_vecs(
                vertices: Vec<Vec2>,
                indices: Vec<[u32; $n]>,
            ) -> Result<Self, PhysicsError> {
                Self::finish(Indexed::build(vertices, indices)?)
            }
            /// Index a borrowed vertex slice in place. Only topology and BVH storage
            /// are allocated. This accepts a checked cast of a caller's POD buffer.
            pub fn from_slice<'a>(
                vertices: &'a [Vec2],
                indices: &[[u32; $n]],
            ) -> Result<$name<&'a [Vec2]>, PhysicsError> {
                $name::finish(Indexed::build(vertices, indices.to_vec())?)
            }
        }
        impl<V: AsRef<[Vec2]>> $name<V> {
            /// Vertex buffer in supplied order.
            pub fn vertices(&self) -> &[Vec2] {
                self.data.vertices.as_ref()
            }
            /// Original index buffer.
            pub fn $faces(&self) -> &[[u32; $n]] {
                &self.data.faces
            }
            /// Replace output with sorted primitive ordinals intersecting the closed region.
            pub fn query_aabb(&self, r: Aabb2, mode: SimdMode, out: &mut Vec<u32>) {
                out.clear();
                if valid_box(r) {
                    self.data
                        .index
                        .tree
                        .query_aabb_with(r, CollisionFilter::ALL, mode, |id| {
                            let v = self.data.points(id);
                            let edge_hit = |a, b| slab(r, a, wide(b).sub(wide(a)), 1.).is_some();
                            let hit = match v.as_slice() {
                                &[a, b] => edge_hit(a, b),
                                &[a, b, c] => {
                                    triangle([a, b, c], r.min)
                                        || edge_hit(a, b)
                                        || edge_hit(b, c)
                                        || edge_hit(c, a)
                                }
                                _ => false,
                            };
                            if hit {
                                out.push(id)
                            }
                        });
                    out.sort_unstable()
                }
            }
            /// Nearest local-space hit.
            pub fn raycast(&self, r: Ray2d, mode: SimdMode) -> Option<QueryHit2d> {
                let mut c = ClosestHitCollector2d::default();
                self.raycast_with_collector(r, mode, &mut c);
                c.hit
            }
            /// At most one hit per indexed primitive.
            pub fn raycast_with_collector(
                &self,
                r: Ray2d,
                mode: SimdMode,
                c: &mut impl QueryCollector2d,
            ) {
                self.data.index.ray(r, CollisionFilter::ALL, mode, c, |id| {
                    self.cast(id, r).map(|h| QueryHit2d::new(h, id))
                })
            }
            /// Append boundary segments clipped to a local region.
            pub fn get_segments_in_aabb(&self, r: Aabb2, out: &mut Vec<[Vec2; 2]>) {
                crate::get_segments_in_aabb_2d(
                    self,
                    Transform2::IDENTITY,
                    r,
                    TessellationConfig2d::default(),
                    out,
                )
            }
        }
        impl<V: AsRef<[Vec2]>> ProjectPoint2d for $name<V> {
            fn project_at(&self, t: Transform2, p: Vec2, m: SimdMode) -> Option<PointProjection2d> {
                if !valid(t) {
                    return None;
                }
                self.project_point(t.q.inv_rotate(p - t.p), m)?
                    .transformed(t)
            }
        }
        impl<V: AsRef<[Vec2]>> Outline2d for $name<V> {
            fn append_outline(
                &self,
                t: Transform2,
                r: Option<Aabb2>,
                _: TessellationConfig2d,
                out: &mut Vec<[Vec2; 2]>,
            ) {
                if !valid(t) {
                    return;
                }
                let mut visit = |i| self.for_edges(i, |_, _, a, b| emit(t, r, a, b, out));
                if let Some(b) = r {
                    self.data.index.tree.query_aabb_with(
                        local_box(t, b),
                        CollisionFilter::ALL,
                        SimdMode::Auto,
                        visit,
                    )
                } else {
                    for i in 0..self.data.faces.len() {
                        visit(i as u32)
                    }
                }
            }
        }
    };
}
indexed_api!(PolylineBvh2d, 2, segments);
indexed_api!(TriangleMesh2d, 3, triangles);
impl<V: AsRef<[Vec2]>> PolylineBvh2d<V> {
    fn finish(data: Indexed<2, V>) -> Result<Self, PhysicsError> {
        Ok(Self { data })
    }
    fn for_edges(&self, i: u32, mut f: impl FnMut(usize, [usize; 2], Vec2, Vec2)) {
        let [a, b] = self.data.points(i);
        f(0, [0, 1], a, b)
    }
    fn cast(&self, i: u32, r: Ray2d) -> Option<ShapeRayHit2d> {
        let [a, b] = self.data.points(i);
        ray_edge(r, a, b)
    }
    /// Closest point on the segment soup, preserving original segment ordinal.
    pub fn project_point(&self, p: Vec2, m: SimdMode) -> Option<PointProjection2d> {
        self.data
            .index
            .nearest(p, CollisionFilter::ALL, m, |i| {
                project_core(&self.data.points(i), 0., p, i)
            })
            .map(|(_, h)| h)
    }
}
impl<V: AsRef<[Vec2]>> TriangleMesh2d<V> {
    fn finish(data: Indexed<3, V>) -> Result<Self, PhysicsError> {
        let mut boundary = alloc::vec![7;data.faces.len()];
        let mut map = BTreeMap::new();
        for (i, f) in data.faces.iter().enumerate() {
            for k in 0..3 {
                let a = f[k];
                let b = f[(k + 1) % 3];
                let key = (a.min(b), a.max(b));
                if let Some((j, l)) = map.insert(key, (i, k)) {
                    if boundary[j] & (1 << l) == 0 {
                        return Err(PhysicsError::InvalidParameter);
                    }
                    boundary[i] &= !(1 << k);
                    boundary[j] &= !(1 << l);
                }
            }
        }
        Ok(Self { data, boundary })
    }
    fn for_edges(&self, i: u32, mut f: impl FnMut(usize, [usize; 2], Vec2, Vec2)) {
        let v = self.data.points(i);
        let ccw = turn(v[0], v[1], v[2]) > 0.;
        for k in 0..3 {
            if self.boundary[i as usize] & (1 << k) != 0 {
                let next = (k + 1) % 3;
                let [a, b] = if ccw { [k, next] } else { [next, k] };
                f(k, [a, b], v[a], v[b]);
            }
        }
    }
    fn cast(&self, i: u32, r: Ray2d) -> Option<ShapeRayHit2d> {
        let v = self.data.points(i);
        if triangle(v, r.origin) {
            return Some(ShapeRayHit2d {
                t: 0.,
                point: r.origin,
                normal: Vec2::Y,
            });
        }
        (0..3)
            .filter_map(|k| ray_edge(r, v[k], v[(k + 1) % 3]))
            .min_by(|a, b| a.t.total_cmp(&b.t))
    }
    /// Boundary-inclusive barycentric sign test on BVH candidates.
    pub fn contains_point(&self, p: Vec2) -> bool {
        self.contains_point_with_mode(p, SimdMode::Auto)
    }
    /// Boundary-inclusive containment with explicit SIMD selection.
    pub fn contains_point_with_mode(&self, p: Vec2, m: SimdMode) -> bool {
        let mut inside = false;
        self.data
            .index
            .tree
            .query_aabb_with(Aabb2::new(p, p), CollisionFilter::ALL, m, |i| {
                inside = inside || triangle(self.data.points(i), p)
            });
        inside
    }
    /// Project to the closest exposed edge, including from inside a filled triangle.
    pub fn project_point(&self, p: Vec2, m: SimdMode) -> Option<PointProjection2d> {
        let inside = self.contains_point_with_mode(p, m);
        self.data
            .index
            .nearest(p, CollisionFilter::ALL, m, |i| {
                let mut best: Option<PointProjection2d> = None;
                self.for_edges(i, |k, [start, end], a, b| {
                    if let Some(mut h) = project_core(&[a, b], 0., p, i)
                        && best.is_none_or(|b| h.distance < b.distance)
                    {
                        h.feature_id = if h.feature_id == FeatureId::new(0, 0, false) {
                            FeatureId::new(start as u8, 0, false)
                        } else if h.feature_id == FeatureId::new(1, 0, false) {
                            FeatureId::new(end as u8, 0, false)
                        } else {
                            FeatureId::new(k as u8, 1, false)
                        };
                        h.inside = inside;
                        h.is_inside = inside && h.distance > 0.;
                        if inside {
                            h.normal = (-h.normal).flush_subnormal()
                        }
                        best = Some(h)
                    }
                });
                best
            })
            .map(|(_, h)| h)
    }
}
