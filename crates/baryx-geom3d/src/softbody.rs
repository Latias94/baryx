//! Zero-allocation soft-body vertex collision primitives against all 3D shapes.
use crate::{
    BackFaceMode, CustomConvexShape3d, Shape3d, Sphere3d,
    gjk::{InflatedSupport, ShapeSupport, collide_supports},
    precision::{TriFeature, closest_point_on_triangle_f64, narrow, rotate, sqrt, unit, wide},
    trimesh::SurfaceTriangle,
    unit_or, valid_tf,
};
use baryx_foundation::{
    math::{DVec3, Transform3, Vec3, flush_subnormal_f32, max_f64, min_f64},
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
        let d2 = (p - q).length_squared();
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
        let delta = p - tri.q;
        let dist = sqrt(tri.d2);
        let signed_plane_dist = (p - tri.a).dot(n_tri);

        if signed_plane_dist >= 0.0 {
            let pen = r - dist;
            if pen > 0.0 && pen.is_finite() {
                let raw = if dist > 1.0e-12 {
                    unit(delta)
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
                unit(delta)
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
    let pt = Sphere3d {
        center: local_point,
        radius: vertex_radius,
    };
    let m = collide_supports(
        &InflatedSupport {
            inner: ShapeSupport::UserShape(shape),
            extra: 0.,
        },
        Transform3::IDENTITY,
        &ShapeSupport::Sphere(&pt),
        Transform3::IDENTITY,
        0.0,
    );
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
        let p_local_f64 = rotate(shape_tf.q.conjugate(), wide(world_point) - wide(shape_tf.p));
        let p_local = narrow(p_local_f64);
        if !p_local.is_finite() {
            return None;
        }
        let mut hit = collide_baked_local(
            self.baked(),
            p_local_f64,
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
        // Preserve the replay contract for sphere coupling. Round the local
        // displacement to f32 and add the radii before subtracting distance.
        Shape3d::Sphere(s) => {
            let d = narrow(p_f64) - s.center;
            emit(unit_or(d, Vec3::Y), (s.radius + vertex_radius) - d.length())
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
        _ => {
            let (q, n, inside, _) = crate::sweep::project_convex_local(shape, p_f64)?;
            let d = (q - p_f64).length();
            let signed = if inside { -d } else { d };
            emit(n, (f64::from(vertex_radius) - signed) as f32)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::TriMesh3d;
    use alloc::vec::Vec;
    use baryx_foundation::math::abs_f32;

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
