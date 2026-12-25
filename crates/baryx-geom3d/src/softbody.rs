//! Zero-allocation soft-body vertex collision primitives against all 3D shapes.
use crate::{
    BackFaceMode, ConvexSupport3d, CustomConvexShape3d, Shape3d,
    gjk::collide_convex_gjk_epa,
    manifold::segment_point,
    perpendicular,
    precision::{Vector64, rotate, sqrt, wide},
    query::{hull_edges, in_face},
    trimesh::SurfaceTriangle,
    unit_or, valid_tf,
};
use baryx_foundation::{
    math::{
        DVec3, Transform3, Vec3, abs_f32, clamp_f32, flush_subnormal_f32, max_f64, min_f32,
        min_f64, sqrt_f32,
    },
    simd::SimdMode,
};

/// Result of colliding a single soft-body vertex (with `vertex_radius`) against an obstacle shape.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SoftBodyVertexHit3d {
    /// Unit outward normal pointing from the obstacle surface toward the vertex.
    pub normal: Vec3,
    /// Positive signed penetration depth (including `vertex_radius`).
    pub penetration: f32,
    /// Stable primitive or subshape ID (`0` for convex solids and half-spaces).
    pub sub_shape_id: u32,
}

#[derive(Clone, Copy)]
pub(crate) enum TriFeature {
    Face,
    Edge(usize),
    Vertex(usize),
}

#[derive(Clone, Copy)]
pub(crate) struct ClosestTri {
    d2: f64,
    q: DVec3,
    feature: TriFeature,
    face_normal: Vec3,
    angles: [i8; 3],
    sub_shape_id: u32,
    a: DVec3,
}

/// Stack-only accumulator for distance-pruned BVH soft-body vertex vs triangle traversal.
pub(crate) struct SoftBodyTriAccumulator {
    pub(crate) best_d2: f64,
    closest: Option<ClosestTri>,
    vertex_radius: f32,
    triangle_thickness: f32,
    back_face_mode: BackFaceMode,
}

impl SoftBodyTriAccumulator {
    pub(crate) fn new(
        vertex_radius: f32,
        triangle_thickness: f32,
        back_face_mode: BackFaceMode,
    ) -> Self {
        let r = f64::from(vertex_radius);
        let t = f64::from(triangle_thickness);
        let max_d2 = (r * r + t * t).next_up();
        Self {
            best_d2: max_d2,
            closest: None,
            vertex_radius,
            triangle_thickness,
            back_face_mode,
        }
    }

    pub(crate) fn test_triangle(&mut self, p: DVec3, f: SurfaceTriangle) {
        let [a, b, c] = f.vertices.map(wide);
        let dx = max_f64(
            0.0,
            max_f64(
                min_f64(a.x, min_f64(b.x, c.x)) - p.x,
                p.x - max_f64(a.x, max_f64(b.x, c.x)),
            ),
        );
        let dy = max_f64(
            0.0,
            max_f64(
                min_f64(a.y, min_f64(b.y, c.y)) - p.y,
                p.y - max_f64(a.y, max_f64(b.y, c.y)),
            ),
        );
        let dz = max_f64(
            0.0,
            max_f64(
                min_f64(a.z, min_f64(b.z, c.z)) - p.z,
                p.z - max_f64(a.z, max_f64(b.z, c.z)),
            ),
        );
        if dx * dx + dy * dy + dz * dz > self.best_d2 {
            return;
        }
        let (q, feature) = closest_point_on_triangle_f64(p, a, b, c);
        let d2 = p.sub(q).norm2();
        if d2 > self.best_d2 {
            return;
        }
        let cand = ClosestTri {
            d2,
            q,
            feature,
            face_normal: f.normal,
            angles: f.angles,
            sub_shape_id: f.id,
            a,
        };
        let take = match self.closest {
            None => true,
            Some(old) => {
                if d2 < old.d2 {
                    true
                } else if d2 == old.d2 {
                    // Deterministic exact-distance tie-break: prefer a penetrating triangle,
                    // then deeper penetration, then lowest stable primitive ID.
                    let new_hit = self.resolve(p, cand);
                    let old_hit = self.resolve(p, old);
                    match (new_hit, old_hit) {
                        (Some(_), None) => true,
                        (None, Some(_)) => false,
                        (Some(nh), Some(oh)) => {
                            if nh.penetration != oh.penetration {
                                nh.penetration > oh.penetration
                            } else {
                                cand.sub_shape_id < old.sub_shape_id
                            }
                        }
                        (None, None) => cand.sub_shape_id < old.sub_shape_id,
                    }
                } else {
                    false
                }
            }
        };
        if take {
            self.best_d2 = d2;
            self.closest = Some(cand);
        }
    }

    pub(crate) fn finish(self, p: DVec3) -> Option<SoftBodyVertexHit3d> {
        let tri = self.closest?;
        self.resolve(p, tri)
    }

    fn resolve(&self, p: DVec3, tri: ClosestTri) -> Option<SoftBodyVertexHit3d> {
        let r = f64::from(self.vertex_radius);
        let t_thick = f64::from(self.triangle_thickness);
        let n_tri = wide(tri.face_normal);
        let delta = p.sub(tri.q);
        let dist = sqrt(tri.d2);
        let signed_plane_dist = p.sub(tri.a).dot(n_tri);

        if signed_plane_dist >= 0.0 {
            let pen = r - dist;
            if pen > 0.0 && pen.is_finite() {
                let raw = if dist > 1.0e-12 {
                    delta.unit()
                } else {
                    tri.face_normal
                };
                let normal = if raw == Vec3::ZERO {
                    tri.face_normal
                } else {
                    raw
                };
                return Some(SoftBodyVertexHit3d {
                    normal: normal.flush_subnormal(),
                    penetration: flush_subnormal_f32(pen as f32),
                    sub_shape_id: tri.sub_shape_id,
                });
            }
            return None;
        }

        let depth_behind = -signed_plane_dist;
        if depth_behind <= t_thick {
            let in_plane_sq = max_f64(0.0, tri.d2 - depth_behind * depth_behind);
            let edge_halo = r + 1.0e-5;
            let inside_slab = match tri.feature {
                TriFeature::Face => true,
                TriFeature::Edge(e) => {
                    in_plane_sq <= edge_halo * edge_halo
                        || (tri.angles[e] != 0 && depth_behind >= 0.5 * dist)
                }
                TriFeature::Vertex(vi) => {
                    in_plane_sq <= edge_halo * edge_halo
                        || ((tri.angles[vi] != 0 || tri.angles[(vi + 2) % 3] != 0)
                            && depth_behind >= 0.5 * dist)
                }
            };
            if inside_slab {
                let pen = r + depth_behind;
                if pen > 0.0 && pen.is_finite() {
                    return Some(SoftBodyVertexHit3d {
                        normal: tri.face_normal.flush_subnormal(),
                        penetration: flush_subnormal_f32(pen as f32),
                        sub_shape_id: tri.sub_shape_id,
                    });
                }
            }
            return None;
        }

        if self.back_face_mode == BackFaceMode::IgnoreBackFaces {
            return None;
        }
        let pen = r - dist;
        if pen > 0.0 && pen.is_finite() {
            let raw = if dist > 1.0e-12 {
                delta.unit()
            } else {
                -tri.face_normal
            };
            let normal = if raw == Vec3::ZERO {
                -tri.face_normal
            } else {
                raw
            };
            return Some(SoftBodyVertexHit3d {
                normal: normal.flush_subnormal(),
                penetration: flush_subnormal_f32(pen as f32),
                sub_shape_id: tri.sub_shape_id,
            });
        }
        None
    }
}

/// Exact Ericson Voronoi-region closest point on triangle `(a, b, c)` in `f64`, zero allocations.
pub(crate) fn closest_point_on_triangle_f64(
    p: DVec3,
    a: DVec3,
    b: DVec3,
    c: DVec3,
) -> (DVec3, TriFeature) {
    let ab = b.sub(a);
    let ac = c.sub(a);
    let ap = p.sub(a);
    let d1 = ab.dot(ap);
    let d2 = ac.dot(ap);
    if d1 <= 0.0 && d2 <= 0.0 {
        return (a, TriFeature::Vertex(0));
    }

    let bp = p.sub(b);
    let d3 = ab.dot(bp);
    let d4 = ac.dot(bp);
    if d3 >= 0.0 && d4 <= d3 {
        return (b, TriFeature::Vertex(1));
    }

    let vc = d1 * d4 - d3 * d2;
    if vc <= 0.0 && d1 >= 0.0 && d3 <= 0.0 {
        let denom = d1 - d3;
        let v = if denom != 0.0 { d1 / denom } else { 0.0 };
        return (a.add(ab.scale(v)), TriFeature::Edge(0));
    }

    let cp = p.sub(c);
    let d5 = ab.dot(cp);
    let d6 = ac.dot(cp);
    if d6 >= 0.0 && d5 <= d6 {
        return (c, TriFeature::Vertex(2));
    }

    let vb = d5 * d2 - d1 * d6;
    if vb <= 0.0 && d2 >= 0.0 && d6 <= 0.0 {
        let denom = d2 - d6;
        let w = if denom != 0.0 { d2 / denom } else { 0.0 };
        return (a.add(ac.scale(w)), TriFeature::Edge(2));
    }

    let va = d3 * d6 - d5 * d4;
    if va <= 0.0 && (d4 - d3) >= 0.0 && (d5 - d6) >= 0.0 {
        let num = d4 - d3;
        let denom = num + (d5 - d6);
        let w = if denom != 0.0 { num / denom } else { 0.0 };
        return (b.add(c.sub(b).scale(w)), TriFeature::Edge(1));
    }

    let sum = va + vb + vc;
    if sum > 0.0 && sum.is_finite() {
        let inv = 1.0 / sum;
        let v = vb * inv;
        let w = vc * inv;
        return (a.add(ab.scale(v)).add(ac.scale(w)), TriFeature::Face);
    }

    // Degenerate zero-area fallback: closest of the three boundary edges.
    let mut best_q = crate::precision::closest_segment(a, b, p);
    let mut best_d2 = p.sub(best_q).norm2();
    let mut best_feat = TriFeature::Edge(0);
    for (edge_idx, (u, v)) in [(1usize, (b, c)), (2usize, (c, a))] {
        let q = crate::precision::closest_segment(u, v, p);
        let d2 = p.sub(q).norm2();
        if d2 < best_d2 {
            best_d2 = d2;
            best_q = q;
            best_feat = TriFeature::Edge(edge_idx);
        }
    }
    (best_q, best_feat)
}

struct PointSphereSupport {
    center: Vec3,
    radius: f32,
}

impl ConvexSupport3d for PointSphereSupport {
    fn support(&self, _: Vec3) -> Vec3 {
        self.center
    }
    fn radius(&self) -> f32 {
        self.radius
    }
    fn is_valid(&self) -> bool {
        self.center.is_finite() && self.radius.is_finite() && self.radius >= 0.0
    }
}

/// Collides a soft-body vertex (at `local_point` with `vertex_radius`) against any
/// [`CustomConvexShape3d`] with true signed penetration depth and zero heap allocations.
pub fn collide_softbody_vertex_custom_convex(
    shape: &dyn CustomConvexShape3d,
    local_point: Vec3,
    vertex_radius: f32,
) -> Option<SoftBodyVertexHit3d> {
    if !local_point.is_finite()
        || !vertex_radius.is_finite()
        || vertex_radius < 0.0
        || !shape.radius().is_finite()
        || shape.radius() < 0.0
    {
        return None;
    }
    let pt = PointSphereSupport {
        center: local_point,
        radius: vertex_radius,
    };
    let m = collide_convex_gjk_epa(&shape, Transform3::IDENTITY, &pt, Transform3::IDENTITY, 0.0);
    let p = m.points().first()?;
    let pen = -p.separation;
    if pen > 0.0 && pen.is_finite() && m.normal.is_finite() && m.normal != Vec3::ZERO {
        Some(SoftBodyVertexHit3d {
            normal: unit_or(m.normal, Vec3::Y),
            penetration: flush_subnormal_f32(pen),
            sub_shape_id: 0,
        })
    } else {
        None
    }
}

impl Shape3d {
    /// Collides a soft-body vertex in this shape's local space with zero heap allocations.
    ///
    /// - Convex solids and [`HalfSpace3d`](crate::HalfSpace3d) compute true signed penetration
    ///   depth with no `vertex_radius` cutoff for deeply embedded vertices.
    /// - Concave surfaces (`TriMesh3d`, `HeightField3d`, `VoxelGrid3d`) use distance-pruned
    ///   QBVH/BVH4 traversal and single-sided `triangle_thickness` recovery so vertices behind a
    ///   triangle within `triangle_thickness` push out along the triangle's front-facing normal.
    pub fn collide_softbody_vertex(
        &self,
        local_point: Vec3,
        vertex_radius: f32,
        triangle_thickness: f32,
    ) -> Option<SoftBodyVertexHit3d> {
        self.collide_softbody_vertex_with_mode(
            local_point,
            vertex_radius,
            triangle_thickness,
            SimdMode::Auto,
        )
    }

    /// Like [`Self::collide_softbody_vertex`], specifying an explicit [`SimdMode`].
    pub fn collide_softbody_vertex_with_mode(
        &self,
        local_point: Vec3,
        vertex_radius: f32,
        triangle_thickness: f32,
        mode: SimdMode,
    ) -> Option<SoftBodyVertexHit3d> {
        if !local_point.is_finite()
            || !vertex_radius.is_finite()
            || vertex_radius < 0.0
            || !triangle_thickness.is_finite()
            || triangle_thickness < 0.0
            || self.validate().is_err()
        {
            return None;
        }
        collide_baked_local(
            self.baked(),
            wide(local_point),
            local_point,
            vertex_radius,
            triangle_thickness,
            mode,
        )
    }

    /// Collides a world-space soft-body vertex against this shape placed at `shape_tf`
    /// with zero heap allocations.
    pub fn collide_softbody_vertex_world(
        &self,
        shape_tf: Transform3,
        world_point: Vec3,
        vertex_radius: f32,
        triangle_thickness: f32,
    ) -> Option<SoftBodyVertexHit3d> {
        self.collide_softbody_vertex_world_with_mode(
            shape_tf,
            world_point,
            vertex_radius,
            triangle_thickness,
            SimdMode::Auto,
        )
    }

    /// Like [`Self::collide_softbody_vertex_world`], specifying an explicit [`SimdMode`].
    pub fn collide_softbody_vertex_world_with_mode(
        &self,
        shape_tf: Transform3,
        world_point: Vec3,
        vertex_radius: f32,
        triangle_thickness: f32,
        mode: SimdMode,
    ) -> Option<SoftBodyVertexHit3d> {
        if !valid_tf(shape_tf)
            || !world_point.is_finite()
            || !vertex_radius.is_finite()
            || vertex_radius < 0.0
            || !triangle_thickness.is_finite()
            || triangle_thickness < 0.0
            || self.validate().is_err()
        {
            return None;
        }
        let p_local_f64 = rotate(
            shape_tf.q.conjugate(),
            wide(world_point).sub(wide(shape_tf.p)),
        );
        let p_local = p_local_f64.narrow();
        if !p_local.is_finite() {
            return None;
        }
        let mut hit = collide_baked_local(
            self.baked(),
            p_local_f64,
            p_local,
            vertex_radius,
            triangle_thickness,
            mode,
        )?;
        hit.normal = unit_or(shape_tf.q.rotate(hit.normal), Vec3::Y);
        Some(hit)
    }
}

fn collide_baked_local(
    shape: &Shape3d,
    p_f64: DVec3,
    p: Vec3,
    vertex_radius: f32,
    triangle_thickness: f32,
    mode: SimdMode,
) -> Option<SoftBodyVertexHit3d> {
    let emit = |normal: Vec3, penetration: f32| -> Option<SoftBodyVertexHit3d> {
        if penetration > 0.0 && penetration.is_finite() && normal.is_finite() {
            Some(SoftBodyVertexHit3d {
                normal: unit_or(normal, Vec3::Y),
                penetration: flush_subnormal_f32(penetration),
                sub_shape_id: 0,
            })
        } else {
            None
        }
    };
    match shape {
        Shape3d::HalfSpace(h) => {
            let sd = (p_f64.dot(wide(h.normal)) - f64::from(h.offset)) as f32;
            emit(h.normal, vertex_radius - sd)
        }
        Shape3d::Sphere(s) => {
            let delta = p - s.center;
            let dist = delta.length();
            let pen = (s.radius + vertex_radius) - dist;
            emit(unit_or(delta, Vec3::Y), pen)
        }
        Shape3d::Box(b) => {
            let h = b.half_extents;
            let q = p.abs() - h;
            if q.x <= 0.0 && q.y <= 0.0 && q.z <= 0.0 {
                let dx = -q.x;
                let dy = -q.y;
                let dz = -q.z;
                let (axis, depth, coord) = if dx <= dy && dx <= dz {
                    (Vec3::X, dx, p.x)
                } else if dy <= dz {
                    (Vec3::Y, dy, p.y)
                } else {
                    (Vec3::Z, dz, p.z)
                };
                let n = if coord < 0.0 { -axis } else { axis };
                emit(n, depth + vertex_radius)
            } else {
                let clamped = p.min(h).max(-h);
                let delta = p - clamped;
                let dist = delta.length();
                emit(unit_or(delta, Vec3::Y), vertex_radius - dist)
            }
        }
        Shape3d::Capsule(c) => {
            let q = segment_point(c.a, c.b, p);
            let delta = p - q;
            let dist = delta.length();
            let pen = (c.radius + vertex_radius) - dist;
            emit(unit_or(delta, perpendicular(c.b - c.a)), pen)
        }
        Shape3d::Empty(_) => None,
        Shape3d::TaperedCapsule(c) => {
            let (q, n, inside) = c.project(p);
            let dist = (p - q).length();
            let sd = if inside { -dist } else { dist };
            emit(n, vertex_radius - sd)
        }
        Shape3d::TaperedCylinder(c) => {
            let (q, n, inside) = c.project(p);
            let dist = (p - q).length();
            let sd = if inside { -dist } else { dist };
            emit(n, vertex_radius - sd)
        }
        Shape3d::Cylinder(c) => {
            let radial = Vec3::new(p.x, 0.0, p.z);
            let r_len = radial.length();
            let d_side = r_len - c.radius;
            let d_cap = abs_f32(p.y) - c.half_height;
            let axis = unit_or(radial, Vec3::X);
            let up = if p.y < 0.0 { -Vec3::Y } else { Vec3::Y };
            if d_side <= 0.0 && d_cap <= 0.0 {
                let cap_depth = -d_cap;
                let side_depth = -d_side;
                if cap_depth <= side_depth {
                    emit(up, cap_depth + vertex_radius)
                } else {
                    emit(axis, side_depth + vertex_radius)
                }
            } else {
                let q = axis * min_f32(r_len, c.radius)
                    + Vec3::Y * clamp_f32(p.y, -c.half_height, c.half_height);
                let delta = p - q;
                let dist = delta.length();
                let fallback = if d_cap >= d_side { up } else { axis };
                emit(unit_or(delta, fallback), vertex_radius - dist)
            }
        }
        Shape3d::ConvexHull(h) => {
            let mut max_sep = f32::NEG_INFINITY;
            let mut max_n = Vec3::Y;
            for plane in h.planes() {
                let d = plane.separation(p);
                if d > max_sep {
                    max_sep = d;
                    max_n = plane.normal;
                }
            }
            let reach = vertex_radius + h.radius();
            if max_sep <= 0.0 {
                return emit(max_n, reach - max_sep);
            }
            if max_sep >= reach {
                return None;
            }
            // Outside core within reach: exact closest point lies either on a positively-separated
            // face containing the projection or on one of the undirected core edges.
            let mut best_dist = reach;
            let mut best_n = max_n;
            let mut found = false;
            for (i, plane) in h.planes().iter().enumerate() {
                let d = plane.separation(p);
                if d > 0.0 && d < best_dist && in_face(h, i, p) {
                    best_dist = d;
                    best_n = plane.normal;
                    found = true;
                }
            }
            let mut best_d2 = best_dist * best_dist;
            for (a, b) in hull_edges(h) {
                let q = segment_point(a, b, p);
                let delta = p - q;
                let d2 = delta.length_squared();
                if d2 < best_d2 {
                    best_d2 = d2;
                    best_dist = sqrt_f32(d2);
                    best_n = unit_or(delta, max_n);
                    found = true;
                }
            }
            if found {
                emit(best_n, reach - best_dist)
            } else {
                None
            }
        }
        Shape3d::TriMesh(m) => {
            let mut leaves = 0usize;
            m.collide_softbody_vertex_counted(
                p_f64,
                vertex_radius,
                triangle_thickness,
                mode,
                &mut leaves,
            )
        }
        Shape3d::HeightField(hf) => {
            hf.collide_softbody_vertex_local(p_f64, vertex_radius, triangle_thickness)
        }
        Shape3d::Voxels(v) => {
            v.collide_softbody_vertex_local(p_f64, vertex_radius, triangle_thickness)
        }
        Shape3d::Scaled(s) => {
            collide_baked_local(s.shape(), p_f64, p, vertex_radius, triangle_thickness, mode)
        }
        Shape3d::OffsetCenterOfMass(o) => {
            collide_baked_local(o.inner(), p_f64, p, vertex_radius, triangle_thickness, mode)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::TriMesh3d;
    use alloc::vec::Vec;

    #[test]
    fn trimesh_10k_softbody_vertex_bvh_prunes_below_64_leaves() {
        // 72x72 quad grid = 71*71*2 = 10,082 triangles across [0, 71] x [0, 71] at y = 0.
        let n = 72usize;
        let mut verts = Vec::with_capacity(n * n);
        for z in 0..n {
            for x in 0..n {
                verts.push(Vec3::new(x as f32, 0.0, z as f32));
            }
        }
        let mut tris = Vec::with_capacity((n - 1) * (n - 1) * 2);
        for z in 0..(n - 1) {
            for x in 0..(n - 1) {
                let a = (z * n + x) as u32;
                let b = a + n as u32;
                let c = b + 1;
                let d = a + 1;
                tris.push([a, b, c]);
                tris.push([a, c, d]);
            }
        }
        assert!(tris.len() >= 10_000);
        let mesh = TriMesh3d::try_new(verts, tris)
            .unwrap()
            .with_back_face_mode(BackFaceMode::IgnoreBackFaces);

        // Cloth vertex 2 cm behind the single-sided terrain near the center.
        let p = DVec3::new(35.3, -0.02, 35.7);
        let mut visited_leaves = 0usize;
        let hit = mesh
            .collide_softbody_vertex_counted(p, 0.01, 0.10, SimdMode::Scalar4, &mut visited_leaves)
            .expect("expected single-sided thickness hit");
        assert!(hit.normal.dot(Vec3::Y) > 0.9999, "hit={hit:?}");
        assert!(abs_f32(hit.penetration - 0.03) < 1.0e-5, "hit={hit:?}");
        assert!(
            visited_leaves < 64,
            "QBVH should prune 10k-tri mesh to < 64 leaf visits, got {visited_leaves}"
        );

        // Vertex 5 m above terrain -> 0 leaf visits!
        let mut air_leaves = 0usize;
        assert!(
            mesh.collide_softbody_vertex_counted(
                DVec3::new(35.3, 5.0, 35.7),
                0.01,
                0.10,
                SimdMode::Scalar4,
                &mut air_leaves
            )
            .is_none()
        );
        assert_eq!(air_leaves, 0);
    }
}
