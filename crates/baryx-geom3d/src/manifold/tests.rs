use super::{
    cylinder::enrich_poly_cylinder_face,
    poly::{AXES, Core, Poly},
    sat::{EdgeAxis, poly_sat},
    types::{area, edge_axis_bias},
    *,
};
use crate::{
    BackFaceMode, Box3d, ConvexHull3d, Cylinder3d, TriMesh3d,
    precision::{unit, wide},
    world,
};
use crate::{Capsule3d, Sphere3d};
use alloc::vec::Vec;
use alloc::{sync::Arc, vec};
use baryx_foundation::math::Quat;
use baryx_foundation::math::{Vec3, abs_f32, max_f32};
const I: Transform3 = Transform3 {
    p: Vec3::ZERO,
    q: Quat::IDENTITY,
};
const AUTO: SimdMode = SimdMode::Auto;
fn at(p: Vec3) -> Transform3 {
    Transform3 { p, ..I }
}
fn cube() -> Shape3d {
    Shape3d::Box(Box3d::try_new(Vec3::splat(1.0)).unwrap())
}
fn hull(h: Vec3) -> Shape3d {
    Shape3d::ConvexHull(Arc::new(ConvexHull3d::from_box(h).unwrap()))
}
fn assert_patch(m: Manifold3d, n: Vec3, gap: f32, count: u8) {
    assert_eq!(m.point_count, count, "{m:?}");
    assert!((m.normal - n).length() < 1.0e-4, "{m:?}");
    for (i, p) in m.points().iter().enumerate() {
        assert!(abs_f32(p.separation - gap) < 1.0e-5, "{m:?}");
        assert!(
            m.points()[..i].iter().all(|q| q.feature_id != p.feature_id),
            "{m:?}"
        )
    }
}
#[test]
fn box_corner_frame_tracks_area_across_yaw_and_breaks_ties_toward_b() {
    let small = [0.5; 3];
    let wide = [2., 0.5, 0.4];
    assert!(box_corner_from_a(small, 2, wide, 3));
    assert!(!box_corner_from_a(wide, 3, small, 2));
    assert!(!box_corner_from_a(small, 2, small, 3));
    let a = Box3d::try_new(Vec3::splat(0.5)).unwrap();
    let b = Box3d::try_new(Vec3::new(2., 0.5, 0.4)).unwrap();
    for yaw in [0., 0.04] {
        let t = Transform3 {
            p: Vec3::Y,
            q: Quat::from_axis_angle(Vec3::Y, yaw),
        };
        let patch = collide_boxes_3d_direct(a, t, b, I, 0.);
        assert_eq!(patch.point_count, 4);
        let mut ids = patch.points.map(|p| p.feature_id);
        ids.sort_unstable();
        assert_eq!(
            ids,
            [0, 1, 2, 3].map(|c| FeatureId3d::box_corner(19, true, c))
        );
    }
}

#[test]
fn axis_aligned_interface_is_invariant_under_quaternion_sign() {
    let h = ConvexHull3d::from_box(Vec3::splat(0.5)).unwrap();
    for distance in [1., 1. + f32::EPSILON] {
        let other = at(Vec3::X * distance);
        let expected = convex_interface_3d(&h, I, &h, other, 0.);
        assert_eq!(expected.map(|p| p.area), (distance == 1.).then_some(1.));
        for qa in [I.q, -I.q] {
            for qb in [I.q, -I.q] {
                let a = Transform3 { q: qa, ..I };
                let b = Transform3 { q: qb, ..other };
                assert_eq!(convex_interface_3d(&h, a, &h, b, 0.), expected);
            }
        }
    }
}

#[test]
fn tall_hulls_require_proximity_across_a_short_axis_gap() {
    let h = ConvexHull3d::from_box(Vec3::new(0.5, 1024., 0.5)).unwrap();
    for gap in [f32::EPSILON, 1. / 2048.] {
        let other = at(Vec3::X * (1. + gap));
        assert!(convex_interface_3d(&h, I, &h, other, 0.).is_none());
        assert_eq!(
            convex_interface_3d(&h, I, &h, other, gap).unwrap().area,
            2048.
        );
    }
}

#[test]
fn cylinder_oblique_projection_and_tilted_support() {
    let shape = cube();
    let poly = Poly::new(&shape, I, AUTO).unwrap();
    let cyl = Cylinder3d::try_new(0.5, 0.5).unwrap();
    let n = Vec3::new(0.05, 1., 0.02).normalize_or_zero();
    for angle in [0., core::f32::consts::FRAC_PI_2] {
        let tb = Transform3 {
            p: Vec3::Y * 1.49,
            q: Quat::from_axis_angle(Vec3::Z, angle),
        };
        let m =
            enrich_poly_cylinder_face(poly, 3, Vec3::Y, Manifold3d::with_normal(n), cyl, tb, 0.1);
        assert!(m.point_count >= 2, "{m:?}");
        for p in m.points() {
            let q = world(tb, p.local_anchor_b);
            assert!((p.local_anchor_a.y - 1.).abs() < 1e-5);
            assert!((p.separation - (q.y - 1.) / n.y).abs() < 1e-5);
        }
    }
    let axis = Vec3::new(0.38, 0., 0.92).normalize_or_zero();
    let tb = Transform3 {
        p: Vec3::Y * 1.54,
        q: Quat::from_axis_angle(axis, 0.1),
    };
    let m = enrich_poly_cylinder_face(
        poly,
        3,
        Vec3::Y,
        Manifold3d::with_normal(Vec3::Y),
        cyl,
        tb,
        0.1,
    );
    let a = tb.q.rotate(Vec3::Y);
    let lowest = tb.p.y - 0.5 * a.y - 0.5 * Vec3::new(a.x, 0., a.z).length() - 1.;
    assert!(
        m.points()
            .iter()
            .any(|p| (p.separation - lowest).abs() < 1e-5),
        "{m:?} {lowest}"
    );
}
#[test]
fn cylinder_pair_projects_to_true_cap_and_protects_witness() {
    let ca = Cylinder3d::try_new(0.5, 1.).unwrap();
    let cb = Cylinder3d::try_new(0.5, 0.5).unwrap();
    let tb = at(Vec3::Y * 0.99);
    let n = Vec3::new(0.06, 1., 0.).normalize_or_zero();
    let mut base = Manifold3d::with_normal(n);
    let q = tb.p - Vec3::Y * 0.5;
    base.add(I, tb, q + n * 0.03, q, FeatureId3d(99), 0.1);
    let mut a = clip::SupportingFace::EMPTY;
    let mut b = clip::SupportingFace::EMPTY;
    supporting_face_along(&Shape3d::Cylinder(ca), I, n, 0., AUTO, &mut a);
    supporting_face_along(&Shape3d::Cylinder(cb), tb, -n, 0., AUTO, &mut b);
    let m = clip_supporting_faces(I, tb, &a, &b, base, 0.1);
    assert_eq!(m.point_count, 4);
    assert!(m.points().contains(&base.points[0]));
    for p in m
        .points()
        .iter()
        .filter(|p| p.feature_id != FeatureId3d(99))
    {
        assert!((p.local_anchor_a.y - 0.5).abs() < 1e-5);
        assert!((p.separation + 0.01 / n.y).abs() < 1e-5);
    }
}
#[test]
fn cylinder_rim_ids_follow_sources_when_deepest_changes() {
    let shape = cube();
    let poly = Poly::new(&shape, I, AUTO).unwrap();
    let cyl = Cylinder3d::try_new(0.5, 0.5).unwrap();
    let tb = at(Vec3::Y * 1.5);
    let patch = |sign: f32| {
        let face = Vec3::new(sign * 0.02, 1., 0.).normalize_or_zero();
        enrich_poly_cylinder_face(
            poly,
            3,
            face,
            Manifold3d::with_normal(Vec3::Y),
            cyl,
            tb,
            0.1,
        )
    };
    let (a, b) = (patch(1.), patch(-1.));
    assert_eq!((a.point_count, b.point_count), (4, 4));
    for p in a.points() {
        let q = b
            .points()
            .iter()
            .find(|q| q.feature_id == p.feature_id)
            .unwrap();
        assert_eq!(p.local_anchor_b, q.local_anchor_b);
    }
}
#[test]
fn cylinder_exterior_edge_keeps_witness_normal_next_to_seam() {
    let face = crate::trimesh::SurfaceTriangle {
        vertices: [-Vec3::Z, -Vec3::X, Vec3::Z],
        normal: Vec3::Y,
        angles: [-1, -1, 0],
        id: 0,
        tri_idx: 0,
    };
    let shape = Shape3d::Cylinder(Cylinder3d::try_new(0.5, 0.5).unwrap());
    let ta = Transform3 {
        p: Vec3::new(-0.3, 0.51, 0.),
        q: Quat::from_axis_angle(Vec3::Z, -0.08),
    };
    let raw =
        crate::collide_convex_gjk_epa(&convex(&shape, AUTO).unwrap(), ta, &face.vertices, I, 0.1);
    assert!(raw.point_count > 0 && raw.normal.x.abs() > 0.01, "{raw:?}");
    assert!(raw.points().iter().all(|p| {
        face.classify_contact_normal(p.local_anchor_b, -raw.normal, false)
            == crate::trimesh::EdgeFilterResult::Keep
    }));
    let m = triangle_patch_with_options(
        &shape,
        ta,
        face,
        I,
        0.1,
        AUTO,
        BackFaceMode::CollideWithBackFaces,
        None,
        0.0,
        None,
    );
    assert_eq!(m.normal, raw.normal);
    assert!(
        m.points().iter().any(|p| {
            face.classify_contact_normal(p.local_anchor_b, -m.normal, false)
                != crate::trimesh::EdgeFilterResult::Keep
        }),
        "{m:?}"
    );
}
#[test]
fn face_clipping_rotated_stacks_and_warm_start() {
    for angle in [0.0, 0.2, core::f32::consts::FRAC_PI_4] {
        let tb = Transform3 {
            p: Vec3::Y * 1.875,
            q: Quat::from_axis_angle(Vec3::Y, angle),
        };
        let mut m = collide_shapes_3d(&cube(), I, &cube(), tb, 0.0, AUTO);
        assert_patch(m, Vec3::Y, -0.125, 4);
        assert!(area(&m.points, m.normal) > 4.0, "{angle} {m:?}");
        for (i, p) in m.points_mut().iter_mut().enumerate() {
            p.normal_impulse = i as f32 + 1.0;
            assert!(abs_f32(p.local_anchor_a.y - 1.0) < 1.0e-5);
            assert!(abs_f32(p.local_anchor_b.y + 1.0) < 1.0e-5)
        }
        m.friction_impulse = Vec3::X;
        m.rolling_impulse = Vec3::Z;
        m.twist_impulse = 3.0;
        let mut next = m;
        next.points.reverse();
        for p in next.points_mut() {
            p.normal_impulse = 0.0
        }
        next.match_warm_start(&m);
        assert_eq!(next.points[0].normal_impulse, 4.0);
        assert_eq!(next.flip().friction_impulse, -Vec3::X);
        assert_eq!(next.flip().twist_impulse, -3.0);
        assert_eq!(next.flip().rolling_impulse, -Vec3::Z);
        assert_eq!(next.flip().flip(), next);
        next.point_count = 255;
        assert_eq!(next.points().len(), 4);
        assert_eq!(next.points_mut().len(), 4);
    }
}
#[test]
fn skew_rods_select_the_common_perpendicular_and_edge_witnesses() {
    let h = Vec3::new(2.0, 0.15, 0.15);
    let rod = Shape3d::Box(Box3d::try_new(h).unwrap());
    let poly = hull(h);
    let rot = Quat::from_axis_angle(Vec3::new(1.0, 2.0, 3.0).normalize_or_zero(), 1.1);
    let n = Vec3::X.cross(rot.rotate(Vec3::X)).normalize_or_zero();
    let gap = n.abs().dot(h) + rot.inv_rotate(n).abs().dot(h);
    for a in [&rod, &poly] {
        for b in [&rod, &poly] {
            let mut tb = Transform3 {
                p: n * (gap - 0.02),
                q: rot,
            };
            let m = collide_shapes_3d(a, I, b, tb, 0.0, AUTO);
            assert_patch(m, n, -0.02, 1);
            let pt = m.points[0];
            assert!(
                (world(tb, pt.local_anchor_b) - pt.local_anchor_a + n * 0.02).length() < 1.0e-5
            );
            tb.p = n * (gap + 0.02);
            assert_eq!(collide_shapes_3d(a, I, b, tb, 0.0, AUTO).point_count, 0)
        }
    }
}
#[test]
fn hull_sat_is_bit_exact_across_widths() {
    let h = hull(Vec3::splat(1.0));
    let bits = |v: Vec3| [v.x.to_bits(), v.y.to_bits(), v.z.to_bits()];
    for i in 0..40 {
        let tb = Transform3 {
            p: Vec3::new(0.3, 1.92, -0.13),
            q: Quat::from_axis_angle(
                Vec3::new(0.1, 1.0, 0.2).normalize_or_zero(),
                i as f32 * 0.15,
            ),
        };
        let scalar = collide_shapes_3d(&h, I, &h, tb, 0.01, SimdMode::Scalar4);
        assert!(scalar.point_count > 0);
        for mode in [SimdMode::Wide4, AUTO] {
            let m = collide_shapes_3d(&h, I, &h, tb, 0.01, mode);
            assert_eq!(scalar, m);
            assert_eq!(bits(scalar.normal), bits(m.normal));
            for (p, q) in m.points().iter().zip(scalar.points()) {
                assert_eq!(bits(p.point), bits(q.point));
                assert_eq!(bits(p.local_anchor_a), bits(q.local_anchor_a));
                assert_eq!(bits(p.local_anchor_b), bits(q.local_anchor_b));
                assert_eq!(p.separation.to_bits(), q.separation.to_bits())
            }
        }
    }
}
#[test]
fn parallel_capsules_skew_crossings_and_polyhedron_features() {
    let cap = Shape3d::Capsule(Capsule3d::try_vertical(1.0, 0.5).unwrap());
    let side = at(Vec3::new(0.875, 0.25, 0.0));
    assert_patch(
        collide_shapes_3d(&cap, I, &cap, side, 0.0, AUTO),
        Vec3::X,
        -0.125,
        2,
    );
    let skew = Shape3d::Capsule(Capsule3d::try_from_segment(-Vec3::X, Vec3::X, 0.5).unwrap());
    assert_patch(
        collide_shapes_3d(&cap, I, &skew, at(Vec3::Z * 0.75), 0.0, AUTO),
        Vec3::Z,
        -0.25,
        1,
    );
    let sphere = Shape3d::Sphere(Sphere3d::try_new(0.5).unwrap());
    for (is_cap, s) in [(false, &sphere), (true, &cap)] {
        assert_patch(
            collide_shapes_3d(&sphere, I, s, side, 0.1, AUTO),
            if is_cap {
                Vec3::X
            } else {
                side.p.normalize_or_zero()
            },
            if is_cap {
                -0.125
            } else {
                side.p.length() - 1.0
            },
            1,
        )
    }
    for p in [cube(), hull(Vec3::splat(1.0))] {
        assert_patch(
            collide_shapes_3d(&p, I, &cap, at(Vec3::X * 1.375), 0.0, AUTO),
            Vec3::X,
            -0.125,
            2,
        );
        let n = Vec3::new(1.0, 1.0, 1.0).normalize_or_zero();
        assert_patch(
            collide_shapes_3d(&p, I, &sphere, at(Vec3::splat(1.0) + n * 0.375), 0.0, AUTO),
            n,
            -0.125,
            1,
        );
        let n = (Vec3::Y + Vec3::Z).normalize_or_zero();
        let c = Shape3d::Capsule(
            Capsule3d::try_from_segment(Vec3::new(-1.0, 0.4, -0.4), Vec3::new(1.0, -0.4, 0.4), 0.5)
                .unwrap(),
        );
        assert_patch(
            collide_shapes_3d(&p, I, &c, at(Vec3::Y + Vec3::Z + n * 0.375), 0.0, AUTO),
            n,
            -0.125,
            1,
        )
    }
}
#[test]
fn rounded_hull_corners_and_contained_ball() {
    let core = ConvexHull3d::from_box(Vec3::splat(1.0)).unwrap();
    let rounded = Shape3d::ConvexHull(Arc::new(
        ConvexHull3d::try_from_points(core.vertices(), 0.25).unwrap(),
    ));
    let n = Vec3::splat(1.0).normalize_or_zero();
    for gap in [0.375, 0.625] {
        let t = at(Vec3::splat(2.0) + n * gap);
        let m = collide_shapes_3d(&rounded, I, &rounded, t, 0.0, AUTO);
        if gap < 0.5 {
            assert_patch(m, n, gap - 0.5, 1)
        } else {
            assert_eq!(m.point_count, 0)
        }
    }
    let sphere = Shape3d::Sphere(Sphere3d::try_new(0.25).unwrap());
    assert_patch(
        collide_shapes_3d(&cube(), I, &sphere, at(Vec3::Z * 0.75), 0.0, AUTO),
        Vec3::Z,
        -0.5,
        1,
    );
}
#[test]
fn sliding_over_a_diagonal_has_no_horizontal_impulse() {
    let v = vec![
        Vec3::new(-5.0, 0.0, -5.0),
        Vec3::new(-5.0, 0.0, 5.0),
        Vec3::new(5.0, 0.0, 5.0),
        Vec3::new(5.0, 0.0, -5.0),
    ];
    let mesh = Arc::new(TriMesh3d::try_new(v, vec![[0, 1, 2], [0, 2, 3]]).unwrap());
    assert!(!mesh.is_edge_active(0, 2));
    assert!(!mesh.is_edge_active(1, 0));
    assert!(mesh.is_edge_active(1, 1));
    let floor = Shape3d::TriMesh(mesh.clone());
    let mut out = Vec::with_capacity(8);
    let ptr = out.as_ptr();
    for s in [
        Shape3d::Sphere(Sphere3d::try_new(1.0).unwrap()),
        cube(),
        hull(Vec3::splat(1.0)),
        Shape3d::Capsule(Capsule3d::try_from_segment(-Vec3::X, Vec3::X, 1.0).unwrap()),
    ] {
        for i in -25..=25 {
            let t = at(Vec3::new(i as f32 * 0.05, 0.95, 0.0));
            collide_shape_trimesh_3d(&s, t, &mesh, I, 0.01, AUTO, &mut out);
            assert_eq!(out.len(), 1, "{i} {s:?} {out:?}");
            assert_eq!(out[0].normal, -Vec3::Y);
            assert!(abs_f32(out[0].depth() + 0.05) < 1.0e-5);
            assert_eq!(out.as_ptr(), ptr);
            if matches!(s, Shape3d::Sphere(_)) {
                assert_eq!(out[0].point_count, 1);
                assert_eq!(out[0].points[0].local_anchor_a, -Vec3::Y)
            }
            let m = collide_shapes_3d(&floor, I, &s, t, 0.01, AUTO);
            assert_eq!(m.normal, Vec3::Y);
            assert_eq!(m, out[0].flip());
            if matches!(s, Shape3d::Box(_) | Shape3d::ConvexHull(_)) {
                assert_eq!(m.point_count, 4);
                assert!(area(&m.points, m.normal) > 7.99, "{i} {m:?}")
            }
        }
    }
    // Active outer corner shared with an inactive diagonal must keep its outward side normal.
    let corner_sphere = Shape3d::Sphere(Sphere3d::try_new(0.5).unwrap());
    let side_hit = collide_shapes_3d(
        &floor,
        I,
        &corner_sphere,
        at(Vec3::new(-5.3, 0.0, -5.0)),
        0.0,
        AUTO,
    );
    assert_eq!(side_hit.point_count, 1);
    assert!(side_hit.normal.x < -0.99, "{side_hit:?}");
}

#[cfg(test)]
mod oracle_tests {
    use super::*;
    use alloc::sync::Arc;
    use baryx_foundation::math::{Quat, sin_cos};
    // Reference path constructs every edge before comparing projections.
    fn reference_edges(a: Poly<'_>, b: Poly<'_>, mut threshold: f32) -> Option<EdgeAxis> {
        let mut best = None;
        let edge = |p: Poly<'_>, i: usize, n: Vec3| {
            let v = p.tf.q.inv_rotate(n);
            let c = [v.x, v.y, v.z];
            p.edge(4 * i + usize::from(c[(i + 1) % 3] > 0.) + 2 * usize::from(c[(i + 2) % 3] > 0.))
        };
        for (i, x) in AXES.into_iter().enumerate() {
            for (j, y) in AXES.into_iter().enumerate() {
                let u = a.tf.q.rotate(x);
                let v = b.tf.q.rotate(y);
                let cross = u.cross(v);
                let mut n = if cross.length_squared() < 1.0e-3 {
                    unit(wide(u).cross(wide(v)))
                } else {
                    cross.normalize_or_zero()
                };
                if n == Vec3::ZERO {
                    continue;
                }
                if (b.tf.p - a.tf.p).dot(n) < 0. {
                    n = -n;
                }
                let ea = edge(a, i, n)?;
                let eb = edge(b, j, -n)?;
                let gap = (eb.line[0] - ea.line[0]).dot(n);
                if gap > threshold {
                    threshold = gap;
                    best = Some(EdgeAxis {
                        gap,
                        n,
                        a: ea,
                        b: eb,
                    });
                }
            }
        }
        best
    }
    #[test]
    fn box_fast_path_preserves_sat_witness_bits() {
        let bits = |v: Vec3| [v.x.to_bits(), v.y.to_bits(), v.z.to_bits()];
        for i in 0..2048 {
            let f = i as f32;
            let (s, c) = sin_cos(f * 0.41);
            let h = if i % 7 == 0 {
                Vec3::new(256., 0.5, 256.)
            } else {
                Vec3::splat(0.5)
            };
            let angle = if i % 3 == 0 { f * 1e-8 } else { f * 0.337 };
            let a = Poly {
                core: Core::Box(Box3d { half_extents: h }),
                mode: SimdMode::Auto,
                extra_margin: 0.0,
                tf: Transform3 {
                    p: Vec3::ZERO,
                    q: Quat::from_axis_angle(Vec3::Z, angle),
                },
            };
            let b = Poly {
                core: Core::Box(Box3d {
                    half_extents: Vec3::splat(0.5),
                }),
                tf: Transform3 {
                    p: Vec3::new(s, 0.999 + c * 0.1, c),
                    q: Quat::from_axis_angle(Vec3::X, angle),
                },
                ..a
            };
            let x = polys(a, b, 0.02);
            let y = poly_sat::<256>(a, b, 0.02, reference_edges);
            assert_eq!(x, y);
            assert_eq!(bits(x.normal), bits(y.normal));
            for (p, q) in x.points().iter().zip(y.points()) {
                assert_eq!(bits(p.local_anchor_a), bits(q.local_anchor_a));
                assert_eq!(bits(p.local_anchor_b), bits(q.local_anchor_b));
                assert_eq!(bits(p.point), bits(q.point));
                assert_eq!(p.separation.to_bits(), q.separation.to_bits());
            }
        }
    }
    #[test]
    fn local_box_clipping_preserves_witnesses_and_width_parity() {
        let a = Shape3d::Box(Box3d::try_new(Vec3::splat(1.)).unwrap());
        let b = Shape3d::Box(Box3d::try_new(Vec3::new(0.8, 0.5, 1.1)).unwrap());
        for i in 0..512 {
            let f = i as f32;
            let (s, c) = sin_cos(f * 0.73);
            let ta = Transform3 {
                p: Vec3::new(-2., 3., 7.),
                q: Quat::from_axis_angle(Vec3::X, f * 0.13),
            };
            let tb = Transform3 {
                p: ta.p + ta.q.rotate(Vec3::new(c, 1.5 + 0.12 * s, s)),
                q: ta.q
                    * Quat::from_axis_angle(Vec3::Z, if i % 3 == 0 { 1e-6 * f } else { f * 0.21 }),
            };
            let oracle = collide_shapes_3d(&a, ta, &b, tb, 0.02, SimdMode::Scalar4);
            for mode in [SimdMode::Wide4, SimdMode::Auto] {
                let result = collide_shapes_3d(&a, ta, &b, tb, 0.02, mode);
                assert_eq!(result, oracle);
                for (k, p) in result.points().iter().enumerate() {
                    let delta = world(tb, p.local_anchor_b) - world(ta, p.local_anchor_a);
                    assert!(abs_f32(delta.dot(result.normal) - p.separation) < 1e-5);
                    assert!(p.separation <= 0.02);
                    assert!(
                        result.points()[..k]
                            .iter()
                            .all(|q| q.feature_id != p.feature_id)
                    );
                }
            }
        }
    }
    #[test]
    fn box_and_hull_dispatch_agree_with_full_projection_sat() {
        let h = Vec3::new(1.25, 0.4, 0.7);
        let box_shape = Shape3d::Box(Box3d::try_new(h).unwrap());
        let hull = Shape3d::ConvexHull(Arc::new(ConvexHull3d::from_box(h).unwrap()));
        let ta = Transform3::default();
        for i in 1..=300 {
            let f = i as f32;
            let (s, c) = sin_cos(f * 1.715);
            let (u, v) = sin_cos(f * 0.41);
            let tb = Transform3 {
                p: Vec3::new(s, u, c) * (1.3 + 0.65 * v),
                q: Quat::from_axis_angle(Vec3::new(c, v, s).normalize_or_zero(), f * 0.337),
            };
            let axes = AXES.map(|a| tb.q.rotate(a));
            let mut face_sep = f32::NEG_INFINITY;
            for axis in AXES.into_iter().chain(axes) {
                let n = axis.normalize_or_zero();
                let gap = abs_f32(n.dot(tb.p)) - h.dot(n.abs()) - h.dot(tb.q.inv_rotate(n).abs());
                face_sep = max_f32(face_sep, gap);
            }
            let mut edge_sep = f32::NEG_INFINITY;
            for axis in AXES.into_iter().flat_map(|a| axes.map(move |b| a.cross(b))) {
                if axis.length_squared() < 1.0e-12 {
                    continue;
                }
                let n = axis.normalize_or_zero();
                let gap = abs_f32(n.dot(tb.p)) - h.dot(n.abs()) - h.dot(tb.q.inv_rotate(n).abs());
                edge_sep = max_f32(edge_sep, gap);
            }
            let sep = max_f32(face_sep, edge_sep);
            let expected_depth = if edge_sep > face_sep + edge_axis_bias(h.length(), h.length()) {
                edge_sep
            } else {
                face_sep
            };
            for (a, b) in [
                (&box_shape, &box_shape),
                (&box_shape, &hull),
                (&hull, &hull),
            ] {
                let m = collide_shapes_3d(a, ta, b, tb, 0.0, SimdMode::Auto);
                assert_eq!(m.point_count > 0, sep <= 0.0, "{i} {sep} {m:?}");
                if sep < 0.0 {
                    assert!(
                        m.depth() >= expected_depth - 2.0e-4 && m.depth() <= sep + 2.0e-4,
                        "{i} sep={sep} expected={expected_depth} {m:?}"
                    );
                    assert!(m.normal.dot(tb.p) > 0.0)
                }
            }
        }
    }
    #[test]
    fn box_direct_entry_and_near_parallel_skip_agree_with_full_sat() {
        let a = Box3d::try_new(Vec3::new(0.5, 0.5, 0.5)).unwrap();
        let floor = Box3d::try_new(Vec3::new(50.0, 0.5, 50.0)).unwrap();
        let rod = Box3d::try_new(Vec3::new(25.0, 0.01, 0.01)).unwrap();
        let sa = Shape3d::Box(a);
        let sfloor = Shape3d::Box(floor);
        let srod = Shape3d::Box(rod);
        for angle in [0.0_f32, 1e-4, 0.004, 0.015, core::f32::consts::FRAC_PI_4] {
            let ta = Transform3 {
                p: Vec3::new(17.5, 0.999, -12.25),
                q: Quat::from_axis_angle(Vec3::Y, angle) * Quat::from_axis_angle(Vec3::X, 0.002),
            };
            let direct = collide_boxes_3d_direct(a, ta, floor, Transform3::IDENTITY, 0.02);
            let general = collide_shapes_3d(&sa, ta, &sfloor, Transform3::IDENTITY, 0.02, AUTO);
            assert_eq!(direct, general);
            assert_eq!(direct.point_count, 4);
        }
        for angle in [0.0005_f32, 0.002, 0.004, 0.01] {
            let tb = Transform3 {
                p: Vec3::new(0.0, 0.04, -0.04),
                q: Quat::from_axis_angle(Vec3::new(0.0, -1.0, 1.0).normalize_or_zero(), angle),
            };
            let direct = collide_boxes_3d_direct(rod, Transform3::IDENTITY, rod, tb, 0.002);
            let general = collide_shapes_3d(&srod, Transform3::IDENTITY, &srod, tb, 0.002, AUTO);
            assert_eq!(direct, general);
            assert_eq!(direct.point_count, 0, "angle={angle} {direct:?}");
        }
        for x in [
            0.0_f64,
            f64::from_bits(1),
            1.0e-310,
            1.0e-20,
            2.0,
            1.0e100,
            1.0e300,
        ] {
            let s = crate::precision::sqrt(x);
            assert!(s.is_finite());
            if x > 0.0 {
                let rel = ((s * s - x) / x).abs();
                assert!(rel < 1.0e-14, "x={x:e} s={s:e} rel={rel:e}");
            } else {
                assert_eq!(s, 0.0);
            }
        }
    }

    #[test]
    fn tilted_rotated_stacks_keep_four_point_face_manifold_and_miniature_edge_contacts() {
        let half = Vec3::new(0.48, 0.30, 0.48);
        let b = Shape3d::Box(Box3d::try_new(half).unwrap());
        let h = hull(half);
        let mesh = Arc::new(
            TriMesh3d::try_new(
                vec![
                    Vec3::new(-4.0, 0.0, -4.0),
                    Vec3::new(-4.0, 0.0, 4.0),
                    Vec3::new(4.0, 0.0, 4.0),
                    Vec3::new(4.0, 0.0, -4.0),
                ],
                vec![[0, 1, 2], [0, 2, 3]],
            )
            .unwrap(),
        );
        let floor = Shape3d::TriMesh(mesh);
        for yaw in [
            core::f32::consts::FRAC_PI_6,
            core::f32::consts::FRAC_PI_4,
            core::f32::consts::FRAC_PI_3,
        ] {
            for tilt_deg in [0.01_f32, 0.1, 0.5, 1.0, 2.0] {
                let tilt = tilt_deg.to_radians();
                let q_tilt = Quat::from_axis_angle(Vec3::X, tilt * 0.7)
                    * Quat::from_axis_angle(Vec3::Z, tilt)
                    * Quat::from_axis_angle(Vec3::Y, yaw);
                let tb = Transform3 {
                    p: Vec3::Y * 0.599,
                    q: q_tilt,
                };
                for (sa, sb) in [(&b, &b), (&b, &h), (&h, &h)] {
                    let m = collide_shapes_3d(sa, Transform3::IDENTITY, sb, tb, 0.02, AUTO);
                    assert_eq!(
                        m.point_count, 4,
                        "yaw={yaw} tilt={tilt_deg} deg hijacked into non-face contact: {m:?}"
                    );
                    assert!(m.normal.y > 0.99, "{m:?}");
                }
                let tm = Transform3 {
                    p: Vec3::Y * 0.299,
                    q: q_tilt,
                };
                let mf = collide_shapes_3d(&floor, Transform3::IDENTITY, &b, tm, 0.02, AUTO);
                assert_eq!(
                    mf.point_count, 4,
                    "box-on-trimesh yaw={yaw} tilt={tilt_deg} deg lost face contact: {mf:?}"
                );
                assert!(mf.normal.y > 0.99, "{mf:?}");
            }
        }
        // Miniature 2 cm cubes in genuine 45-deg X vs 45-deg Z crossed-edge contact must still
        // select the edge-edge axis (kind 3) rather than being swallowed by an unscaled 5 mm bias.
        let mini = Shape3d::Box(Box3d::try_new(Vec3::splat(0.01)).unwrap());
        let ta = Transform3 {
            p: Vec3::ZERO,
            q: Quat::from_axis_angle(Vec3::X, core::f32::consts::FRAC_PI_4),
        };
        let reach = 0.01 * core::f32::consts::SQRT_2;
        let tb = Transform3 {
            p: Vec3::Y * (2.0 * reach - 0.001),
            q: Quat::from_axis_angle(Vec3::Z, core::f32::consts::FRAC_PI_4),
        };
        let m = collide_shapes_3d(&mini, ta, &mini, tb, 0.0, AUTO);
        assert_eq!(
            m.point_count, 1,
            "miniature crossed edges expected 1-pt edge contact: {m:?}"
        );
        assert_eq!((m.points[0].feature_id.0 >> 16) & 0xff, 3, "{m:?}");
        assert!(abs_f32(m.depth() + 0.001) < 1.0e-5, "{m:?}");
    }

    #[test]
    fn clip_polygon_preserves_single_vertex_corner_touch() {
        let reference = [
            Vec3::new(0.0, 0.0, 0.0),
            Vec3::new(1.0, 0.0, 0.0),
            Vec3::new(1.0, 0.0, 1.0),
            Vec3::new(0.0, 0.0, 1.0),
        ];
        // Incident quad touches reference only at shared corner (1, 0, 1).
        let incident = [
            Vec3::new(1.0, 0.0, 1.0),
            Vec3::new(2.0, 0.0, 1.0),
            Vec3::new(2.0, 0.0, 2.0),
            Vec3::new(1.0, 0.0, 2.0),
        ];
        let mut src = [super::clip::ClipVertex::default(); 16];
        let mut dst = src;
        let clipped = super::clip::clip_polygon(
            &incident,
            &reference,
            Vec3::Y,
            &mut src,
            &mut dst,
            |r, i| if r { i as u8 } else { 0x80 | i as u8 },
        )
        .unwrap();
        assert_eq!(clipped.len(), 1);
        let p = crate::precision::narrow(clipped[0].p);
        assert!((p - Vec3::new(1.0, 0.0, 1.0)).length() < 1.0e-5, "{p:?}");
    }

    #[test]
    fn reduce_cluster_points_preserves_collinear_span_and_exact_triangles() {
        let pt = |x: f32, z: f32, sep: f32, id: u32| ManifoldPoint3d {
            point: Vec3::new(x, 0.0, z),
            separation: sep,
            feature_id: FeatureId3d(id),
            ..Default::default()
        };
        // 3 collinear samples where the midpoint is slightly deeper (within slop):
        // the reducer must keep the full [0, 2] lever arm rather than dropping one end.
        let mut col3 = [
            pt(0.0, 0.0, -0.001, 1),
            pt(1.0, 0.0, -0.002, 2),
            pt(2.0, 0.0, -0.001, 3),
        ];
        let k3 = super::types::reduce_cluster_points(&mut col3, 3, Vec3::Y);
        assert_eq!(k3, 2);
        let span3 = abs_f32(col3[0].point.x - col3[1].point.x);
        assert!(
            abs_f32(span3 - 2.0) < 1.0e-5,
            "collinear span lost: {col3:?}"
        );

        // 5 samples forming a triangle with two extra edge points: must emit the
        // exact 3 triangle corners with no duplicate or redundant edge vertex.
        let mut tri5 = [
            pt(0.0, 0.0, -0.005, 1),
            pt(1.0, 0.0, -0.004, 2),
            pt(2.0, 0.0, -0.004, 3),
            pt(1.0, 1.0, -0.004, 4),
            pt(0.0, 2.0, -0.004, 5),
        ];
        let k5 = super::types::reduce_cluster_points(&mut tri5, 5, Vec3::Y);
        assert_eq!(k5, 3, "expected 3 triangle corners: {:?}", &tri5[..k5]);
        let mut xs: Vec<i32> = tri5[..k5]
            .iter()
            .map(|p| (p.point.x as i32) * 10 + (p.point.z as i32))
            .collect();
        xs.sort_unstable();
        assert_eq!(
            xs,
            vec![0, 2, 20],
            "wrong triangle corners: {:?}",
            &tri5[..k5]
        );
    }
}

#[test]
fn rotated_triangle_midpoints_and_vertical_offsets_preserve_support() {
    use super::types::reduce_cluster_points;
    let mut seed = 12345u32;
    let mut random = || {
        seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
        seed as f32 / u32::MAX as f32
    };
    for trial in 0..200 {
        let axis = Vec3::new(random() - 0.5, random() - 0.5, random() - 0.5).normalize_or_zero();
        let q = Quat::from_axis_angle(axis, random() * core::f32::consts::TAU);
        let n = q.rotate(Vec3::Y);
        let pt = |id, x, y, z| ManifoldPoint3d {
            point: q.rotate(Vec3::new(x, y, z)),
            separation: if id == 0 { -0.005 } else { -0.004 },
            feature_id: FeatureId3d(id),
            ..Default::default()
        };
        let mut tri = [
            pt(0, 0., 0., 0.),
            pt(1, 2., 0., 0.),
            pt(2, 0., 0., 2.),
            pt(3, 1., 0., (random() - 0.5) * 2e-5),
            pt(4, 1., 0., 1. + (random() - 0.5) * 2e-5),
        ];
        tri.rotate_left(trial % 5);
        assert_eq!(reduce_cluster_points(&mut tri, 5, n), 3, "trial {trial}");
        let mut ids = [tri[0], tri[1], tri[2]].map(|p| p.feature_id.0);
        ids.sort_unstable();
        assert_eq!(ids, [0, 1, 2]);
        let mut line = [
            pt(0, 1., 0., 0.),
            pt(1, 0., 0., 0.),
            pt(2, 2., 0., 0.),
            pt(3, 1., 10., 0.),
        ];
        assert_eq!(reduce_cluster_points(&mut line, 4, n), 2);
        assert!(((line[1].point - line[0].point).length() - 2.).abs() < 1e-5);
    }
}

#[test]
fn balanced_patch_keeps_the_peak_between_nearly_tied_endpoints() {
    let polygon = [
        (0., 0.),
        (49.5, 39.9964),
        (50., 40.),
        (50.5, 39.9964),
        (100., 0.),
        (50., -40.),
    ];
    let expected = [
        Vec3::ZERO,
        Vec3::new(50., -40., 0.),
        Vec3::X * 100.,
        Vec3::new(50., 40., 0.),
    ];
    for sign in [-1., 1.] {
        for shift in 0..polygon.len() {
            let mut points = polygon.map(|(x, y)| ManifoldPoint3d {
                point: Vec3::new(x, sign * y, 0.),
                ..Default::default()
            });
            points.rotate_left(shift);
            let kept = super::types::reduce_cluster_points(&mut points, polygon.len(), Vec3::Z);
            assert_eq!(kept, 4);
            let patch = &points[..kept];
            for point in expected {
                assert!(
                    patch.iter().any(|p| p.point == point),
                    "missing {point:?} in {patch:?}"
                );
            }
            let sum = patch.iter().fold(Vec3::ZERO, |sum, p| sum + p.point);
            assert_eq!(sum * 0.25, Vec3::new(50., 0., 0.));
        }
    }
}

#[test]
fn rotated_regular_even_polygons_reduce_to_balanced_rectangles() {
    use super::types::reduce_cluster_points;
    for sides in [6usize, 10usize] {
        let radius = 0.45_f32;
        for step in 0..64 {
            let yaw = step as f32 * (core::f32::consts::TAU / 64.0) + 0.0137;
            let tilt = Quat::from_axis_angle(
                Vec3::new(0.6, 0.0, 0.8).normalize_or_zero(),
                if step % 3 == 0 { 0.35 } else { 0.0 },
            );
            let q = tilt * Quat::from_axis_angle(Vec3::Y, yaw);
            let n = q.rotate(Vec3::Y);
            let mut pts = Vec::with_capacity(sides);
            for k in 0..sides {
                let a = k as f32 * (core::f32::consts::TAU / sides as f32);
                let (s, c) = baryx_foundation::math::sin_cos(a);
                let p = q.rotate(Vec3::new(radius * c, 0.0, radius * s));
                pts.push(ManifoldPoint3d {
                    point: p,
                    separation: if k == step % sides {
                        -0.00011
                    } else {
                        -0.00010
                    },
                    feature_id: FeatureId3d(k as u32),
                    ..Default::default()
                });
            }
            pts.rotate_left(step % sides);
            let kept = reduce_cluster_points(&mut pts, sides, n);
            assert_eq!(kept, 4, "sides={sides} step={step}");
            let centroid = (pts[0].point + pts[1].point + pts[2].point + pts[3].point) * 0.25;
            assert!(
                centroid.length() < 1.0e-5,
                "sides={sides} step={step} picked off-center kite: centroid={centroid:?} pts={:?}",
                &pts[..4]
            );
            let expected_area = 2.0
                * radius
                * radius
                * baryx_foundation::math::sin_cos(
                    core::f32::consts::TAU * ((sides / 4) as f32 / sides as f32),
                )
                .0;
            let quad = [pts[0], pts[1], pts[2], pts[3]];
            let actual_area = 0.5 * super::types::area(&quad, n);
            assert!(
                abs_f32(actual_area - expected_area) < 1.0e-4,
                "sides={sides} step={step} area mismatch: {actual_area} vs {expected_area}"
            );
        }
    }
}

#[test]
fn prepared_mesh_survivors_match_unfiltered_triangle_contacts() {
    use super::{
        poly::HullGeometry,
        triangle::{PreparedMeshShape, prepared_triangle_patch},
    };
    use crate::trimesh::MeshCandidateCache3d;
    let mut verts = Vec::new();
    let mut indices = Vec::new();
    for i in 0..9 {
        for j in 0..9 {
            let y = if i < 4 { 0. } else { 0.08 * (i - 4) as f32 };
            verts.push(Vec3::new(i as f32 * 0.25 - 1., y, j as f32 * 0.25 - 1.));
            if i < 8 && j < 8 {
                let a = i * 9 + j;
                indices.extend([[a, a + 1, a + 9], [a + 9, a + 1, a + 10]]);
            }
        }
    }
    let mesh = TriMesh3d::try_new(verts, indices).unwrap();
    let mut cache = MeshCandidateCache3d::default();
    let area = baryx_foundation::math::Aabb3::new(Vec3::splat(-2.), Vec3::splat(2.));
    let mut hits = 0;
    for shape in [
        Shape3d::Sphere(Sphere3d::try_new(0.25).unwrap()),
        Shape3d::Capsule(Capsule3d::try_vertical(0.23, 0.12).unwrap()),
        hull(Vec3::new(0.22, 0.18, 0.25)),
    ] {
        for i in 0..14 {
            let ta = Transform3 {
                q: Quat::from_axis_angle(Vec3::Z, 0.12 * i as f32),
                ..I
            };
            let tb = at(Vec3::new(
                0.33 - i as f32 * 0.05,
                0.18 - i as f32 * 0.06,
                0.02,
            ));
            let extra = if i % 2 == 0 { 0. } else { 0.04 };
            let limit = 0.02;
            let reference = PreparedMeshShape::new(&shape, ta, tb, SimdMode::Scalar4, extra, None);
            let mut geometry = HullGeometry::default();
            let pair = PreparedMeshShape::new(&shape, ta, tb, AUTO, extra, Some(&mut geometry));
            for bf in [
                BackFaceMode::IgnoreBackFaces,
                BackFaceMode::CollideWithBackFaces,
            ] {
                let patch = |p: &PreparedMeshShape<'_>, face| {
                    prepared_triangle_patch(p, face, limit, bf, None, None, Some(&mesh), false)
                };
                let mut expected = Vec::new();
                mesh.visit_packets(area, SimdMode::Scalar4, true, None, |face| {
                    let m = patch(&reference, face);
                    if m.point_count > 0 {
                        expected.push((face.id, m));
                    }
                });
                hits += expected.len();
                for mode in [SimdMode::Scalar4, AUTO] {
                    let mut actual = Vec::new();
                    mesh.visit_filtered_packets(
                        area,
                        mode,
                        true,
                        Some(&mut cache),
                        pair.packet_filter(limit, bf == BackFaceMode::IgnoreBackFaces),
                        |face| {
                            let m = patch(&pair, face);
                            if m.point_count > 0 {
                                actual.push((face.id, m));
                            }
                        },
                    );
                    assert_eq!(actual, expected);
                    for ((_, a), (_, b)) in actual.iter().zip(&expected) {
                        super::mesh::tests::assert_patch_bits(a, b);
                    }
                }
            }
        }
    }
    assert!(hits > 0);

    // Also verify warm <=16-packet cache replay when switching shapes/rotations/back-face modes
    // on an identical padded query AABB, plus standalone `visit_cached_trimesh_3d` Box reuse.
    let small_area = baryx_foundation::math::Aabb3::new(
        Vec3::new(-0.35, -0.35, -0.35),
        Vec3::new(0.35, 0.35, 0.35),
    );
    let mut warm_cache = MeshCandidateCache3d::default();
    let mut warm_hits = 0usize;
    for (idx, shape) in [
        Shape3d::Sphere(Sphere3d::try_new(0.22).unwrap()),
        Shape3d::Capsule(Capsule3d::try_vertical(0.18, 0.10).unwrap()),
        hull(Vec3::new(0.20, 0.16, 0.20)),
    ]
    .into_iter()
    .enumerate()
    {
        let ta = Transform3 {
            p: Vec3::new(0.0, 0.15, 0.0),
            q: Quat::from_axis_angle(Vec3::Y, 0.35 * idx as f32),
        };
        let mut geometry = HullGeometry::default();
        let reference = PreparedMeshShape::new(&shape, ta, I, SimdMode::Scalar4, 0.0, None);
        let pair = PreparedMeshShape::new(&shape, ta, I, AUTO, 0.0, Some(&mut geometry));
        for bf in [
            BackFaceMode::IgnoreBackFaces,
            BackFaceMode::CollideWithBackFaces,
        ] {
            let patch = |p: &PreparedMeshShape<'_>, face| {
                prepared_triangle_patch(p, face, 0.02, bf, None, None, Some(&mesh), false)
            };
            let mut expected = Vec::new();
            mesh.visit_packets(small_area, SimdMode::Scalar4, true, None, |face| {
                let m = patch(&reference, face);
                if m.point_count > 0 {
                    expected.push((face.id, m));
                }
            });
            warm_hits += expected.len();
            let mut actual = Vec::new();
            mesh.visit_filtered_packets(
                small_area,
                AUTO,
                true,
                Some(&mut warm_cache),
                pair.packet_filter(0.02, bf == BackFaceMode::IgnoreBackFaces),
                |face| {
                    let m = patch(&pair, face);
                    if m.point_count > 0 {
                        actual.push((face.id, m));
                    }
                },
            );
            assert!(
                warm_cache.is_bound_to(&mesh),
                "query must fit <=16 packet cache"
            );
            assert_eq!(actual, expected);
            for ((_, a), (_, b)) in actual.iter().zip(&expected) {
                super::mesh::tests::assert_patch_bits(a, b);
            }
        }
    }
    assert!(warm_hits > 0);

    // Public `visit_cached_trimesh_3d` must populate and hit the standalone patch on repeat calls
    // for single-cluster contact (flat half x in [-0.75, -0.25]), without mis-hitting when moved
    // onto the x=0 crease (two normal clusters).
    let box_shape = Shape3d::Box(Box3d::try_new(Vec3::splat(0.25)).unwrap());
    let flat_tf = at(Vec3::new(-0.5, 0.24, 0.0));
    let mut standalone_cache = MeshCandidateCache3d::default();
    let mut first_out = Vec::new();
    visit_cached_trimesh_3d(
        &box_shape,
        flat_tf,
        &mesh,
        I,
        0.02,
        AUTO,
        &mut standalone_cache,
        |m| first_out.push(m),
    );
    assert_eq!(first_out.len(), 1);
    assert!(
        standalone_cache
            .standalone
            .as_ref()
            .unwrap()
            .has_saved_patch()
    );
    let mut second_out = Vec::new();
    visit_cached_trimesh_3d(
        &box_shape,
        flat_tf,
        &mesh,
        I,
        0.02,
        AUTO,
        &mut standalone_cache,
        |m| second_out.push(m),
    );
    assert_eq!(second_out.len(), 1);
    super::mesh::tests::assert_patch_bits(&first_out[0], &second_out[0]);
    let mut crease_out = Vec::new();
    visit_cached_trimesh_3d(
        &box_shape,
        at(Vec3::new(0.0, 0.24, 0.0)),
        &mesh,
        I,
        0.02,
        AUTO,
        &mut standalone_cache,
        |m| crease_out.push(m),
    );
    assert_eq!(crease_out.len(), 2);
}

#[test]
fn sphere_interior_and_boundary_witnesses_match_f64_voronoi_bits() {
    use crate::precision::{TriFeature, closest_point_on_triangle_f64};
    let key = |f| match f {
        TriFeature::Face => (0, 0),
        TriFeature::Edge(i) => (1, i),
        TriFeature::Vertex(i) => (2, i),
    };
    for scale in [1e-5, 1., 4096.] {
        for height in [1., 0.0001] {
            let [a, b, c] = [Vec3::ZERO, Vec3::new(0.37, 0.1 * height, height), Vec3::X]
                .map(|v| wide(v * scale));
            for i in -1..=17 {
                for j in -1..=17 {
                    let p = b * (i as f64 / 16.) + c * (j as f64 / 16.) + wide(Vec3::Y * 0.1);
                    let (expected, feature) = closest_point_on_triangle_f64(p, a, b, c);
                    let (actual, f) = triangle::sphere_witness(p, [a, b, c]);
                    assert_eq!(key(f), key(feature));
                    assert_eq!(
                        [actual.x, actual.y, actual.z].map(f64::to_bits),
                        [expected.x, expected.y, expected.z].map(f64::to_bits)
                    );
                }
            }
        }
    }
}
