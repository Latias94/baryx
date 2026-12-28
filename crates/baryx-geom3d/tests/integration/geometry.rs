//! Numerical regression cases for contact, cooking, bounds and ray queries.
use baryx_foundation::{
    bvh::Ray3d,
    math::{DVec3, Quat, Transform3, Vec3, sin_cos},
    simd::SimdMode,
};
use baryx_geom3d::*;
use std::sync::Arc;

mod scale_regressions;

const MODES: &[SimdMode] = &[
    SimdMode::Scalar4,
    SimdMode::Wide4,
    SimdMode::Auto,
    #[cfg(target_arch = "x86_64")]
    SimdMode::Avx2,
];

// One period of the comparison terrain, including the alternating diagonals.
fn terrain_strip(x0: u32, z0: u32) -> Shape3d {
    let mut vertices = Vec::new();
    let mut indices = Vec::new();
    for z in z0..=z0 + 2 {
        for x in x0..=x0 + 16 {
            let a = vertices.len() as u32;
            let b = a + 17;
            let h = (x % 16).abs_diff(8).max(2) as f32 / 16.;
            vertices.push(Vec3::new(x as f32, h, z as f32));
            if x < x0 + 16 && z < z0 + 2 {
                indices.extend(if (x + z) % 2 == 0 {
                    [[a, b, a + 1], [a + 1, b, b + 1]]
                } else {
                    [[a, b, b + 1], [a, b + 1, a + 1]]
                });
            }
        }
    }
    Shape3d::TriMesh(Arc::new(TriMesh3d::try_new(vertices, indices).unwrap()))
}

#[test]
fn terrain_drop_has_centered_impact_on_flat_vertex_seams() {
    let mesh = terrain_strip(0, 126);
    let body = Shape3d::Box(Box3d::try_new(Vec3::new(0.18, 0.65, 0.18)).unwrap());
    let mut out = Vec::with_capacity(8);
    for x in (1u32..16).step_by(2) {
        let h = x.abs_diff(8).max(2) as f32 / 16.;
        let pose = at(Vec3::new(x as f32, h + 0.65, 127.));
        collide_surface_3d(
            &body,
            pose,
            &mesh,
            Transform3::IDENTITY,
            0.02,
            SimdMode::Scalar4,
            &mut out,
        );
        assert_eq!(out.len(), 1, "x={x}");
        let m = out[0];
        assert!(m.normal.y < -0.99 && m.normal.z == 0., "x={x} {m:?}");
        if x == 7 || x == 9 {
            assert_eq!(m.point_count, 4);
            let start = Vec3::new(x as f32, 3., 127.);
            let cast = |mode| {
                cast_shape_3d(
                    &body,
                    at(start),
                    -Vec3::Y * 3.,
                    &mesh,
                    Transform3::IDENTITY,
                    1.,
                    mode,
                )
                .unwrap()
            };
            let hit = cast(SimdMode::Scalar4);
            for &mode in MODES {
                assert_eq!(cast(mode), hit);
            }
            assert_eq!(hit.contact_normal, Vec3::Y);
            assert_eq!(hit.witness_query.x, start.x, "{hit:?}");
            assert_eq!(hit.witness_query.z, start.z, "{hit:?}");
        }
    }
}

#[test]
fn terrain_internal_edges_keep_rotated_octahedra_on_the_incident_side() {
    let points = [Vec3::X, -Vec3::X, Vec3::Y, -Vec3::Y, Vec3::Z, -Vec3::Z].map(|v| v * 0.4);
    let body = Shape3d::ConvexHull(Arc::new(
        ConvexHull3d::try_from_points(&points, 0.).unwrap(),
    ));
    let mut out = Vec::with_capacity(8);
    // Poses from the mixed pile where the old SAT correction returned a
    // back-facing patch or dropped the only valid supporting triangle.
    for (p, q) in [
        (
            Vec3::new(58.55666, 0.30175927, 66.786446),
            Quat::from_xyzw(0.38407612, -0.007872048, 0.37462053, 0.84385014),
        ),
        (
            Vec3::new(66.68419, 0.48210916, 60.708763),
            Quat::from_xyzw(-0.39484927, -0.31223094, 0.16910973, 0.8473534),
        ),
    ] {
        let mesh = terrain_strip(56, p.z as u32);
        let Shape3d::TriMesh(m) = &mesh else {
            unreachable!()
        };
        let reversed = m.indices().iter().map(|&[a, b, c]| [a, c, b]).collect();
        let back = Shape3d::TriMesh(Arc::new(
            TriMesh3d::try_new(m.vertices().to_vec(), reversed).unwrap(),
        ));
        for surface in [&mesh, &back] {
            let mut reference = None;
            for &mode in MODES {
                collide_surface_3d(
                    &body,
                    Transform3 { p, q },
                    surface,
                    Transform3::IDENTITY,
                    0.02,
                    mode,
                    &mut out,
                );
                assert!(
                    !out.is_empty() && out.iter().all(|m| m.normal.y < -0.99),
                    "{p:?} {out:?}"
                );
                assert_eq!(&out, reference.get_or_insert_with(|| out.clone()));
            }
        }
    }
}

#[test]
fn terrain_tilted_box_keeps_its_support_polygon_across_interior_edges() {
    let mesh = terrain_strip(56, 57);
    let body = Shape3d::Box(Box3d::try_new(Vec3::splat(0.4)).unwrap());
    let pose = Transform3 {
        p: Vec3::new(67.474365, 0.64074373, 57.82712),
        q: Quat::from_xyzw(0.028724693, 0.21659407, -0.07989727, 0.97256273),
    };
    let m = collide_shapes_3d(
        &body,
        pose,
        &mesh,
        Transform3::IDENTITY,
        0.02,
        SimdMode::Scalar4,
    );
    assert!(m.point_count >= 3, "{m:?}");
    assert!(m.points().iter().any(|p| p.separation < -0.1));
}

#[test]
fn terrain_axial_rays_keep_vertex_ties_and_precise_endpoints() {
    let shape = terrain_strip(0, 0);
    let tf = Transform3::IDENTITY;
    let Shape3d::TriMesh(mesh) = &shape else {
        unreachable!()
    };
    for x in [1u32, 7, 9, 15] {
        let vertex = 17 + x;
        let expected: Vec<_> = mesh
            .indices()
            .iter()
            .enumerate()
            .filter_map(|(i, tri)| tri.contains(&vertex).then_some(i as u32))
            .collect();
        let v = mesh.vertices()[vertex as usize];
        for dir in [Vec3::Y, -Vec3::Y] {
            let origin = v - dir * 2.;
            let ray = Ray3d {
                origin,
                dir,
                max_t: 2.,
            };
            for &mode in MODES {
                let hit = raycast_shape_3d(&shape, tf, ray, mode).unwrap();
                assert_eq!(
                    (hit.t.to_bits(), hit.subshape_id),
                    (2f32.to_bits(), expected[0])
                );
            }
            // The offset is below one f32 ulp at the origin. Rounding to f32
            // before triangle testing would admit hits beyond the shorter ray.
            let t = 2. + 1. / (1u64 << 32) as f64;
            let o = DVec3::new(v.x as f64, v.y as f64 - dir.y as f64 * t, v.z as f64);
            let mut ids = Vec::new();
            visit_surface_ray_3d(&shape, tf, o, dir, t.next_down(), |_, _, id| ids.push(id));
            assert!(ids.is_empty());
            visit_surface_ray_3d(&shape, tf, o, dir, t, |time, n, id| {
                assert_eq!(time.to_bits(), t.to_bits());
                assert!(n.dot(dir) < 0.);
                ids.push(id);
            });
            ids.sort_unstable();
            assert_eq!(ids, expected);
        }
    }
}

fn at(p: Vec3) -> Transform3 {
    Transform3 {
        p,
        ..Transform3::default()
    }
}

#[test]
fn box_corner_reduction_precedes_world_translation() {
    let cube = Shape3d::Box(Box3d::try_new(Vec3::splat(0.5)).unwrap());
    let patch = |p| collide_shapes_3d(&cube, at(p), &cube, at(p + Vec3::Y), 0.0, SimdMode::Auto);
    let near = patch(Vec3::ZERO);
    let far = patch(Vec3::new(1e8, 0., 1e8));
    assert_eq!((near.point_count, far.point_count), (4, 4));
    assert_eq!(near.normal, far.normal);
    for (p, q) in near.points.iter().zip(far.points) {
        assert_eq!(p.feature_id, q.feature_id);
        assert_eq!(p.separation.to_bits(), q.separation.to_bits());
        assert_eq!(p.local_anchor_a, q.local_anchor_a);
        assert_eq!(p.local_anchor_b, q.local_anchor_b);
        assert_eq!(q.point, Vec3::new(1e8, 0.5, 1e8));
    }
}

#[test]
fn one_sided_deep_contacts_clamp_to_small_triangle() {
    let mesh = TriMesh3d::try_new(
        vec![
            Vec3::new(0.1, 0., -0.1),
            Vec3::new(0.1, 0., 0.1),
            Vec3::new(0.3, 0., 0.),
        ],
        vec![[0, 1, 2]],
    )
    .unwrap()
    .with_back_face_mode(BackFaceMode::IgnoreBackFaces);
    for shape in [
        Shape3d::Cylinder(Cylinder3d::try_new(0.5, 0.5).unwrap()),
        Shape3d::TaperedCylinder(TaperedCylinder3d::try_new(0.5, 0.45, 0.5, 0.05).unwrap()),
        Shape3d::TaperedCapsule(
            TaperedCapsule3d::try_new(-Vec3::Y * 0.2, Vec3::Y * 0.2, 0.5, 0.4).unwrap(),
        ),
    ] {
        for &mode in MODES {
            let mut out = Vec::new();
            let tf = at(-Vec3::Y * 0.4);
            collide_shape_trimesh_3d(&shape, tf, &mesh, Transform3::IDENTITY, 0., mode, &mut out);
            assert_eq!(out.len(), 1, "{shape:?} {out:?}");
            let m = out[0];
            assert_eq!(m.normal, -Vec3::Y);
            for p in m.points() {
                let v = p.local_anchor_b;
                assert!(
                    v.y.abs() < 1e-5 && v.x >= 0.09999 && v.x + 2. * v.z.abs() <= 0.30001,
                    "{m:?}"
                );
                assert!(p.separation < -0.8);
                assert!((v - (tf.p + p.local_anchor_a) - m.normal * p.separation).length() < 1e-5);
            }
            collide_shape_trimesh_3d(
                &shape,
                at(-Vec3::Y * 2.),
                &mesh,
                Transform3::IDENTITY,
                0.,
                mode,
                &mut out,
            );
            assert!(out.is_empty());
        }
    }
}

#[test]
fn yaw_crossing_keeps_impulses_on_incident_box_vertices() {
    let floor = Shape3d::Box(Box3d::try_new(Vec3::new(4., 0.5, 4.)).unwrap());
    let body = Shape3d::Box(Box3d::try_new(Vec3::splat(0.5)).unwrap());
    for reverse in [false, true] {
        let patch = |yaw: f32, mode| {
            let q = Quat::from_axis_angle(Vec3::Y, yaw.to_radians())
                * Quat::from_axis_angle(Vec3::X, 0.001);
            let tf = Transform3 {
                p: Vec3::new(0.3, 1., -0.2),
                q,
            };
            if reverse {
                collide_shapes_3d(&body, tf, &floor, Transform3::IDENTITY, 0.002, mode).flip()
            } else {
                collide_shapes_3d(&floor, Transform3::IDENTITY, &body, tf, 0.002, mode)
            }
        };
        let impulse = |b: Vec3| f32::from(1 + u8::from(b.x > 0.) + 2 * u8::from(b.z > 0.));
        let mut prev = patch(44.9, SimdMode::Scalar4);
        assert_eq!(prev.point_count, 4);
        for p in prev.points_mut() {
            p.normal_impulse = impulse(p.local_anchor_b);
        }
        for &mode in MODES {
            let mut next = patch(45.1, mode);
            assert_eq!(next.point_count, 4);
            assert_eq!(next, patch(45.1, SimdMode::Scalar4));
            next.match_warm_start(&prev);
            for p in next.points() {
                assert_eq!(p.normal_impulse, impulse(p.local_anchor_b));
            }
        }
    }
}

#[test]
fn tilted_box_corners_recover_their_own_warm_impulses() {
    let cube = Shape3d::Box(Box3d::try_new(Vec3::splat(0.5)).unwrap());
    for x in [0., -0.525, 0.525] {
        let patch = |q| {
            collide_shapes_3d(
                &cube,
                at(Vec3::ZERO),
                &cube,
                Transform3 {
                    p: Vec3::new(x, 1., 0.),
                    q,
                },
                0.002,
                SimdMode::Scalar4,
            )
        };
        let corner = |a: Vec3| u8::from(a.z > 0.) | (u8::from(a.x > x * 0.5) << 1);
        let mut flat = patch(Quat::IDENTITY);
        assert_eq!(flat.point_count, 4);
        for p in flat.points_mut() {
            let c = corner(p.local_anchor_a);
            assert_eq!(p.feature_id, FeatureId3d::new(1, 26, 0xf0 | c, false));
            p.normal_impulse = f32::from(c + 1);
        }
        for axis in [Vec3::X, Vec3::Y, Vec3::Z] {
            for angle in [1e-7, 1e-5, 1e-3, -1e-3] {
                let mut m = patch(Quat::from_axis_angle(axis, angle));
                assert_eq!(m.point_count, 4, "{axis:?} {angle} {x}");
                m.match_warm_start(&flat);
                let mut seen = 0;
                for p in m.points() {
                    let c = corner(p.local_anchor_a);
                    seen |= 1 << c;
                    assert_eq!(
                        p.normal_impulse,
                        f32::from(c + 1),
                        "{axis:?} {angle} {x} {m:?}"
                    );
                }
                assert_eq!(seen, 15);
            }
        }
    }
}

#[test]
fn coaxial_cylinder_segment_contains_origin() {
    let c = Cylinder3d::try_new(100.0, 1.0).unwrap();
    let a = at(Vec3::ZERO);
    let b = at(Vec3::Y * 7.0);
    assert_eq!(distance(&c, a, &c, b), 0.0);
    let (x, y) = closest_points(&c, a, &c, b).unwrap();
    assert_eq!(x, y);
    let m = collide_convex_gjk_epa(&c, a, &c, b, 0.0);
    assert_eq!(m.point_count, 1);
    assert!((m.points[0].separation + 2.0).abs() < 1.0e-5, "{m:?}");
    let b = at(Vec3::new(2.0_f32.next_up(), 7.0, 0.0));
    assert!(distance(&c, a, &c, b) > 0.0);
    assert_eq!(collide_convex_gjk_epa(&c, a, &c, b, 0.0).point_count, 0);
}

#[test]
fn slender_cylinder_has_radial_penetration() {
    let c = Cylinder3d::try_new(1000.0, 0.1).unwrap();
    let t = at(Vec3::ZERO);
    let m = collide_convex_gjk_epa(&c, t, &c, t, 0.0);
    assert_eq!(m.point_count, 1);
    assert!((m.points[0].separation + 0.2).abs() < 1.0e-6, "{m:?}");
    assert!(m.normal.y.abs() < 1.0e-4);
}

#[test]
fn distant_oblique_rays_hit_small_curved_surfaces() {
    let xy = Vec3::X + Vec3::Y;
    let xz = Vec3::X + Vec3::Z;
    let hull = ConvexHull3d::from_box(Vec3::splat(1.0)).unwrap();
    for (s, d, center) in [
        (
            Shape3d::Sphere(Sphere3d::try_new(0.01).unwrap()),
            xy,
            Vec3::ZERO,
        ),
        (
            Shape3d::Capsule(Capsule3d::try_from_segment(Vec3::ZERO, Vec3::Y, 0.01).unwrap()),
            xy,
            Vec3::ZERO,
        ),
        (
            Shape3d::Cylinder(Cylinder3d::try_new(1.0, 0.01).unwrap()),
            xz,
            Vec3::ZERO,
        ),
        (
            Shape3d::ConvexHull(Arc::new(
                ConvexHull3d::try_from_points(hull.vertices(), 0.01).unwrap(),
            )),
            xy,
            -xy,
        ),
    ] {
        let ray = Ray3d {
            origin: center - d * 200_000.0,
            dir: d,
            max_t: 300_000.0,
        };
        let cast = |ray| raycast_shape_3d(&s, at(Vec3::ZERO), ray, SimdMode::Scalar4);
        let h = cast(ray).unwrap_or_else(|| panic!("{s:?}"));
        assert_eq!(h.t, 200_000.0);
        // The public t rounds to the center, while the surface point still
        // resolves the chord at the origin.
        assert!(
            (h.point - center + d.normalize_or_zero() * 0.01).length() < 1.0e-6,
            "{h:?}"
        );
        assert!(h.normal.dot(-d.normalize_or_zero()) > 0.99999, "{h:?}");
        assert!(
            cast(Ray3d {
                max_t: 200_000.0_f32.next_down(),
                ..ray
            })
            .is_none()
        );
        assert!(
            cast(Ray3d {
                origin: ray.origin - Vec3::X * 0.03125,
                max_t: 200_000.0,
                ..ray
            })
            .is_none()
        );
    }
}

#[test]
fn rounded_world_witnesses_do_not_erase_sphere_gap() {
    let s = Sphere3d::try_new(0.04).unwrap();
    let shape = Shape3d::Sphere(s);
    let a = at(Vec3::X * 1_000_000.0);
    let b = at(a.p + Vec3::X * 0.125);
    for limit in [0.0, 0.05] {
        for m in [
            collide_shapes_3d(&shape, a, &shape, b, limit, SimdMode::Auto),
            collide_convex_gjk_epa(&s, a, &s, b, limit),
        ] {
            assert_eq!(m.point_count, u8::from(limit > 0.0));
            if limit > 0.0 {
                let p = m.points[0];
                assert!((p.separation - 0.045).abs() < 1.0e-7);
                assert_eq!(p.point, a.p + Vec3::X * 0.0625);
                assert!((p.local_anchor_a - Vec3::X * 0.04).length() < 1.0e-7);
                assert!((p.local_anchor_b + Vec3::X * 0.04).length() < 1.0e-7);
            }
        }
    }
}

#[test]
fn large_tetrahedron_passes_plane_check_but_thin_solid_fails() {
    let mut v = [
        Vec3::ZERO,
        Vec3::X * 1000.0,
        Vec3::Y * 600.0,
        Vec3::Z * 600.0,
    ];
    let h = ConvexHull3d::try_from_points(&v, 0.0).unwrap();
    assert_eq!(h.faces().len(), 4);
    assert_eq!(h.vertices().len(), 4);
    v[3].z = 0.004;
    assert!(ConvexHull3d::try_from_points(&v, 0.0).is_err());
}

#[test]
fn area_one_triangle_survives_cyclic_permutation() {
    let v = vec![
        Vec3::ZERO,
        Vec3::new(1_000_000.0, 999_999.0, 0.0),
        Vec3::new(999_999.0, 999_998.0, 0.0),
    ];
    for ids in [[0, 1, 2], [1, 2, 0], [2, 0, 1]] {
        let mesh = TriMesh3d::try_new(v.clone(), vec![ids]).unwrap();
        assert_eq!(mesh.normals(), &[-Vec3::Z]);
    }
}

#[test]
fn backside_of_concave_fold_keeps_convex_edge_normal() {
    let sphere = Shape3d::Sphere(Sphere3d::try_new(0.5).unwrap());
    for ids in [vec![[0, 1, 2], [1, 0, 3]], vec![[1, 0, 2], [0, 1, 3]]] {
        let mesh = TriMesh3d::try_new(vec![Vec3::ZERO, Vec3::Z, Vec3::X, Vec3::Y], ids).unwrap();
        let mut patches = Vec::new();
        collide_shape_trimesh_3d(
            &sphere,
            at(Vec3::new(-0.3, -0.3, 0.5)),
            &mesh,
            at(Vec3::ZERO),
            0.0,
            SimdMode::Auto,
            &mut patches,
        );
        assert_eq!(patches.len(), 1, "{patches:?}");
        let m = patches[0];
        assert!(m.normal.dot((Vec3::X + Vec3::Y).normalize_or_zero()) > 0.99999);
        assert!((m.points[0].separation + 0.075736).abs() < 1.0e-6);
        assert!((m.points[0].local_anchor_b - Vec3::Z * 0.5).length() < 1.0e-6);
    }
}

#[test]
fn long_crossing_capsules_use_interior_common_normal() {
    let cap = |y| {
        let end = Vec3::new(10_000.0, y, 0.0);
        Shape3d::Capsule(Capsule3d::try_from_segment(-end, end, 0.003).unwrap())
    };
    let t = at(Vec3::ZERO);
    let m = collide_shapes_3d(&cap(0.0), t, &cap(0.008), t, 0.0, SimdMode::Auto);
    assert_eq!(m.point_count, 1);
    assert!(m.normal.z.abs() > 0.99999, "{m:?}");
    assert_eq!(m.points[0].point, Vec3::ZERO);
    assert!((m.points[0].separation + 0.006).abs() < 1.0e-7);
}

#[test]
fn rotated_bounds_enclose_transformed_surface_samples() {
    let h = Vec3::new(10.0, 1.0, 1.0);
    let cube = Shape3d::Box(Box3d::try_new(h).unwrap());
    let hull = Arc::new(ConvexHull3d::from_box(h).unwrap());
    let poly = Shape3d::ConvexHull(hull.clone());
    let capsule = Shape3d::Capsule(Capsule3d::try_vertical(10.0, 1.0).unwrap());
    let cylinder = Shape3d::Cylinder(Cylinder3d::try_new(10.0, 1.0).unwrap());
    for i in 0..96 {
        let q = if i == 0 {
            Quat {
                x: 0.0,
                y: 0.0,
                z: core::f32::consts::FRAC_1_SQRT_2,
                w: core::f32::consts::FRAC_1_SQRT_2,
            }
        } else {
            Quat::from_axis_angle(
                Vec3::new(0.2, 0.7, 0.3).normalize_or_zero(),
                i as f32 * 0.13,
            )
        };
        for p in [
            Vec3::ZERO,
            Vec3::new(10.0, -10.0, 1.0),
            Vec3::splat(1_000_000.0),
        ] {
            let tf = Transform3 { p, q };
            for s in [&cube, &poly, &capsule, &cylinder] {
                let bounds = s.compute_aabb(tf);
                let check = |v| {
                    let x = p + q.rotate(v);
                    assert!(
                        x.min(bounds.min) == bounds.min && x.max(bounds.max) == bounds.max,
                        "{i} {x:?} {bounds:?}"
                    );
                };
                if matches!(s, Shape3d::Box(_) | Shape3d::ConvexHull(_)) {
                    for &v in hull.vertices() {
                        check(v)
                    }
                } else {
                    for y in [-10.0, 10.0] {
                        for j in 0..32 {
                            let (u, v) = sin_cos(core::f32::consts::TAU * j as f32 / 32.0);
                            check(Vec3::new(u, y, v));
                        }
                        if matches!(s, Shape3d::Capsule(_)) {
                            for axis in [Vec3::X, Vec3::Y, Vec3::Z] {
                                check(Vec3::Y * y + q.inv_rotate(axis));
                                check(Vec3::Y * y - q.inv_rotate(axis));
                            }
                        }
                    }
                }
            }
        }
    }
}

// PartialEq also checks feature IDs, statuses and child identity. Record the
// floating-point payload separately so that opposite signed zeros cannot tie.
fn query_bits(m: &Manifold3d, ray: &ShapeRayHit3d, cast: &ShapeCastHit3d) -> Vec<u64> {
    let mut words = Vec::new();
    let scalar = |x: f32| {
        assert!(x.is_finite());
        u64::from(x.to_bits())
    };
    let vector = |v: Vec3| [v.x, v.y, v.z].map(scalar);
    for n in [
        m.normal,
        ray.normal,
        cast.contact_normal,
        cast.surface_normal,
    ] {
        assert!((n.length_squared() - 1.).abs() < 1e-4, "{n:?}");
        words.extend(vector(n));
    }
    for v in [
        m.friction_impulse,
        m.rolling_impulse,
        ray.point,
        cast.witness_query,
        cast.witness_target,
    ] {
        words.extend(vector(v));
    }
    for p in m.points() {
        for v in [p.local_anchor_a, p.local_anchor_b, p.point] {
            words.extend(vector(v));
        }
        words.extend([p.separation, p.normal_impulse].map(scalar));
    }
    words.extend([m.twist_impulse, ray.t, cast.fraction, cast.separation].map(scalar));
    assert!((0.0..=1.).contains(&cast.precise_fraction));
    words.push(cast.precise_fraction.to_bits());
    for v in cast.precise_witnesses {
        for x in [v.x, v.y, v.z] {
            assert!(x.is_finite());
            words.push(x.to_bits());
        }
    }
    words
}

// Compounds are represented by independently transformed children in the
// geometry API. Sample every child and retain the child index for each hit.
#[track_caller]
fn check_children(children: &[(Shape3d, Transform3)], surface: Vec3, expected: usize) {
    let probe = Shape3d::Box(Box3d::try_new(Vec3::new(0.5, 0.025, 0.05)).unwrap());
    let pose = Transform3 {
        p: surface + Vec3::Y * 0.02499,
        q: Quat::from_axis_angle(Vec3::Z, 1e-5),
    };
    let ray = Ray3d {
        origin: surface + Vec3::Y * 2.,
        dir: -Vec3::Y,
        max_t: 4.,
    };
    let mut reference = None;
    for &mode in MODES {
        let mut hits = Vec::new();
        for (i, (shape, tf)) in children.iter().enumerate() {
            let m = collide_shapes_3d(&probe, pose, shape, *tf, 0.002, mode);
            let r = raycast_shape_3d(shape, *tf, ray, mode);
            let c = cast_shape_3d(
                &probe,
                Transform3 {
                    p: ray.origin,
                    ..pose
                },
                -Vec3::Y * 4.,
                shape,
                *tf,
                1.,
                mode,
            );
            if i != expected {
                assert_eq!(m.point_count, 0);
                assert!(r.is_none() && c.is_none());
                continue;
            }
            assert!(
                (1..=4).contains(&m.point_count),
                "{mode:?} surface={surface:?} contacts={} ray={} sweep={}",
                m.point_count,
                r.is_some(),
                c.is_some()
            );
            let r = r.expect("ray through child");
            let c = c.expect("sweep through child");
            assert!((r.t - 2.).abs() < 1e-4, "{r:?}");
            assert!((0.0..1.0).contains(&c.fraction));
            hits.push((i, m, r, c, query_bits(&m, &r, &c)));
        }
        assert_eq!(hits.len(), 1);
        assert_eq!(
            &hits,
            reference.get_or_insert_with(|| hits.clone()),
            "{mode:?} surface={surface:?}"
        );
    }
}

fn scaled_child(shape: Shape3d, scale: Vec3) -> Shape3d {
    Shape3d::Scaled(Arc::new(ScaledShape3d::try_new(shape, scale).unwrap()))
}

#[test]
fn grazing_slender_box_against_scaled_compound_children() {
    let scales = [
        Vec3::new(0.2, 3., 0.5),
        Vec3::new(-1., 1., 1.),
        Vec3::new(-0.5, 2., -1.5),
    ];
    let children: Vec<_> = scales
        .iter()
        .enumerate()
        .map(|(i, &scale)| {
            let shape = Shape3d::Box(Box3d::try_new(Vec3::new(1., 0.05, 0.25)).unwrap());
            (scaled_child(shape, scale), at(Vec3::X * (i as f32 * 4.)))
        })
        .collect();
    for (i, (_, tf)) in children.iter().enumerate() {
        check_children(&children, tf.p + Vec3::Y * (0.05 * scales[i].y), i);
    }
}

fn folded_mesh(rise: f32, width: f32, strip: f32) -> Shape3d {
    // Adjacent rows share the fold vertex. The narrow middle strip creates
    // long slivers on both sides of the fold without degenerate faces.
    let mut vertices = Vec::new();
    let mut indices = Vec::new();
    for z in [-3., 0., strip, 3.] {
        for x in [-width, 0., width] {
            vertices.push(Vec3::new(x, x.abs() * rise, z));
        }
    }
    for row in 0..3 {
        for column in 0..2 {
            let a = row * 3 + column;
            indices.extend([[a, a + 3, a + 4], [a, a + 4, a + 1]]);
        }
    }
    let mesh = TriMesh3d::try_new(vertices, indices).unwrap();
    assert_eq!(mesh.indices().len(), 12);
    Shape3d::TriMesh(Arc::new(mesh))
}

#[test]
fn scaled_sliver_below_minimum_altitude_is_rejected() {
    let mesh = folded_mesh(0., 2., 0.01);
    // Valid sub-5mm bevel triangles remain accepted; only degenerate/collapsed areas fail.
    assert!(ScaledShape3d::try_new(mesh.clone(), Vec3::new(0.2, 3., 0.5)).is_ok());
    let collapsed = Shape3d::TriMesh(Arc::new(
        TriMesh3d::try_new(
            vec![
                Vec3::ZERO,
                Vec3::new(1e-17, 0.0, 0.0),
                Vec3::new(0.0, 1e-17, 0.0),
            ],
            vec![[0, 1, 2]],
        )
        .unwrap(),
    ));
    assert!(matches!(
        ScaledShape3d::try_new(collapsed, Vec3::splat(1e-4)),
        Err(baryx_foundation::error::PhysicsError::DegenerateShape)
    ));
}

#[test]
fn scaled_flat_strip_spanning_both_edges() {
    let shape = scaled_child(folded_mesh(0., 2., 0.012), Vec3::new(0.2, 3., 0.5));
    check_children(&[(shape, Transform3::IDENTITY)], Vec3::ZERO, 0);
}

#[test]
fn needle_triangles_and_signed_fold_vertex_seams() {
    for rise in [-1., 0., 1.] {
        let mesh = folded_mesh(rise, 3., 0.012);
        for scale in [
            Vec3::splat(1.),
            Vec3::new(0.2, 3., 0.5),
            Vec3::new(-1., 1., 1.),
            Vec3::new(-0.5, 2., -1.5),
        ] {
            let shape = if scale == Vec3::splat(1.) {
                mesh.clone()
            } else {
                scaled_child(mesh.clone(), scale)
            };
            let children = [(shape, Transform3::IDENTITY)];
            for z in [0., 0.006] {
                check_children(&children, Vec3::Z * (z * scale.z), 0);
            }
        }
    }
}

#[test]
fn packed_mesh_rays_match_the_all_hit_visitor_after_load() {
    let Shape3d::TriMesh(strip) = terrain_strip(0, 0) else {
        unreachable!()
    };
    let mut indices = vec![[0, 0, 0]];
    indices.extend_from_slice(strip.indices());
    indices.extend_from_slice(&strip.indices()[..7]);
    let original = TriMesh3d::try_new(strip.vertices().to_vec(), indices).unwrap();
    let blob = CookedMeshBlob::cook(&original);
    let mesh = blob.verify_and_load().unwrap();
    assert_eq!(CookedMeshBlob::cook(&mesh).to_bytes(), blob.to_bytes());
    assert_eq!(mesh.original_subshape_id(0), Some(1));
    let shape = Shape3d::TriMesh(Arc::new(mesh));
    let Shape3d::TriMesh(mesh) = &shape else {
        unreachable!()
    };
    let check = |tf, o, d, limit| {
        let mut expected = None;
        visit_surface_ray_3d(&shape, tf, o, d, limit, |t, n, id| {
            if expected.is_none_or(|(old, _, i)| (t, id) < (old, i)) {
                expected = Some((t, n, id));
            }
        });
        let bits = |hit: Option<(f64, Vec3, u32)>| {
            hit.map(|(t, n, id)| (t.to_bits(), [n.x, n.y, n.z].map(f32::to_bits), id))
        };
        for &mode in MODES {
            let hit = mesh.closest_ray_f64(tf, o, d, limit, mode);
            assert_eq!(
                bits(hit),
                bits(expected),
                "{tf:?} {o:?} {d:?} {limit} {mode:?}"
            );
        }
    };
    for &v in mesh.vertices() {
        let o = DVec3::new(v.x as f64, v.y as f64 + 2., v.z as f64);
        for t in [1_f64.next_down(), 1., 1_f64.next_up()] {
            check(Transform3::IDENTITY, o, -Vec3::Y * 2., t);
        }
    }
    for i in 0..256 {
        let o = DVec3::new((i * 71 % 269) as f64 / 16., 3., (i * 13 % 39) as f64 / 16.);
        let d = Vec3::new(
            (i % 11) as f32 * 0.125 - 0.625,
            -2.,
            (i % 7) as f32 * 0.1 - 0.3,
        );
        check(Transform3::IDENTITY, o, d, 3.);
        check(
            Transform3 {
                p: Vec3::X,
                q: Quat::from_axis_angle(Vec3::Z, 0.15),
            },
            o,
            d,
            4.,
        );
    }
    check(
        Transform3::IDENTITY,
        DVec3::new(0.25, 2., 0.5),
        Vec3::new(1e-22, -1., 0.),
        5.,
    );
    check(
        Transform3::IDENTITY,
        DVec3::new(0.25, 1e20, 0.5),
        -Vec3::Y,
        1e20,
    );
}

#[test]
fn packet_cache_rechecks_bounds_asset_and_overflow() {
    let Shape3d::TriMesh(strip) = terrain_strip(0, 0) else {
        unreachable!()
    };
    let dense = TriMesh3d::try_new(strip.vertices().to_vec(), strip.indices().repeat(20)).unwrap();
    let body = Shape3d::Box(Box3d::try_new(Vec3::splat(0.35)).unwrap());
    let mut cache = trimesh::MeshCandidateCache3d::default();
    let mut expected = Vec::with_capacity(8);
    for mesh in [&*strip, &dense, &*strip] {
        for k in 0..12 {
            let tf = Transform3 {
                p: Vec3::new(1.35 + k as f32 * 0.01, 0.73, 1.),
                q: Quat::from_axis_angle(Vec3::Z, 0.11),
            };
            collide_shape_trimesh_3d(
                &body,
                tf,
                mesh,
                Transform3::IDENTITY,
                0.02,
                SimdMode::Scalar4,
                &mut expected,
            );
            assert!(!expected.is_empty());
            for &mode in MODES {
                let mut out = Vec::with_capacity(8);
                manifold::visit_cached_trimesh_3d(
                    &body,
                    tf,
                    mesh,
                    Transform3::IDENTITY,
                    0.02,
                    mode,
                    &mut cache,
                    |m| out.push(m),
                );
                assert_eq!(out, expected);
            }
        }
    }
}

#[test]
fn packed_box_sat_matches_single_triangle_intersections() {
    // Compare the dedicated contact kernel with the general polyhedral SAT
    // used by the unclustered collector. Include both sides and edge contacts.
    let mesh = Shape3d::TriMesh(Arc::new(
        TriMesh3d::try_new(
            vec![
                Vec3::new(-1., 0., -1.),
                Vec3::new(-0.7, 0.2, 1.2),
                Vec3::new(1.5, 0., 0.5),
            ],
            vec![[0, 1, 2]],
        )
        .unwrap(),
    ));
    let shape = Shape3d::Box(Box3d::try_new(Vec3::new(0.2, 0.3, 0.37)).unwrap());
    for i in 0..1024 {
        let p = Vec3::new(
            (i * 31 % 129) as f32 / 40. - 1.6,
            (i * 97 % 113) as f32 / 100. - 0.5,
            (i * 37 % 109) as f32 / 40. - 1.3,
        );
        let q = Quat::from_axis_angle(Vec3::new(1., 2., 3.).normalize_or_zero(), i as f32 * 0.07);
        let tf = Transform3 { p, q };
        let mut expected = Manifold3d::default();
        manifold::visit_contact_patches_3d(
            &shape,
            tf,
            &mesh,
            Transform3::IDENTITY,
            0.,
            SimdMode::Scalar4,
            |_, m, _| expected = m,
        );
        let m = collide_shapes_3d(&shape, tf, &mesh, Transform3::IDENTITY, 0., SimdMode::Auto);
        assert_eq!(
            m.point_count != 0,
            expected.point_count != 0,
            "case {i}: {m:?} {expected:?}"
        );
        if m.point_count > 0 {
            assert!(
                m.normal.dot(expected.normal) > 0.999,
                "case {i}: {m:?} {expected:?}"
            );
        }
    }
}

#[test]
fn cooked_halo_preserves_query_and_contact_bits() {
    let source = TriMesh3d::try_new_with_ghost_halo(
        vec![Vec3::ZERO, Vec3::Z, Vec3::X],
        vec![[0, 0, 1], [0, 1, 2], [0, 0, 0]],
        vec![[Vec3::X, Vec3::Z, Vec3::X + Vec3::Z]],
    )
    .unwrap()
    .with_triangle_materials(vec![0, 65535, 11])
    .unwrap();
    let blob = CookedTriMeshBlob::cook(&source);
    let copy = CookedTriMeshBlob::load_bytes(blob.to_bytes()).unwrap();
    assert_eq!(copy.ghost_halo(), source.ghost_halo());
    assert_eq!(copy.triangle_materials(), source.triangle_materials());
    let ray = Ray3d {
        origin: Vec3::new(0.25, 2., 0.25),
        dir: -Vec3::Y,
        max_t: 4.,
    };
    let probe = Shape3d::Sphere(Sphere3d::try_new(0.5).unwrap());
    let sample = |mesh, mode| {
        let s = Shape3d::TriMesh(Arc::new(mesh));
        let tf = Transform3::IDENTITY;
        let at = |p| Transform3 { p, ..tf };
        let m = collide_shapes_3d(&probe, at(Vec3::new(0.25, 0.48, 0.25)), &s, tf, 0., mode);
        assert!(m.point_count > 0);
        let r = raycast_shape_3d(&s, tf, ray, mode).unwrap();
        let c = cast_shape_3d(&probe, at(ray.origin), ray.dir * 4., &s, tf, 1., mode).unwrap();
        let p = project_point_3d(&s, tf, ray.origin, mode);
        (m, r, c, p, query_bits(&m, &r, &c))
    };
    let reference = sample(source, MODES[0]);
    for &mode in MODES {
        assert_eq!(sample(copy.clone(), mode), reference);
    }
}
