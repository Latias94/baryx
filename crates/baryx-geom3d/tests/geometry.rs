//! Numerical regression cases for contact, cooking, bounds and ray queries.
use baryx_foundation::{
    bvh::Ray3d,
    math::{Quat, Transform3, Vec3, sin_cos},
    simd::SimdMode,
};
use baryx_geom3d::*;
use std::sync::Arc;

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
