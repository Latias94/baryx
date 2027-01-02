use super::*;
use crate::{
    Box3d, ConvexHull3d, Shape3d, ShapeQueryOptions3d, collide_shapes_3d,
    collide_shapes_3d_with_options, precision::rotate,
};
use baryx_foundation::{
    math::{DVec3, Quat, max_f64, sin_cos, sqrt_f32},
    simd::SimdMode,
};

fn ellipsoid(radius: f32) -> Shape3d {
    let points: [Vec3; 32] = core::array::from_fn(|i| {
        let x = 2. * i as f32 / 31. - 1.;
        let r = sqrt_f32(1. - x * x);
        let (s, c) = sin_cos(2.399_963_1 * i as f32);
        Vec3::new(x, 0.73 * r * s, 0.86 * r * c)
    });
    let hull = ConvexHull3d::try_from_points(&points, radius).unwrap();
    assert_eq!(
        (hull.vertices().len(), hull.faces().len(), hull.edges.len()),
        (32, 60, 90)
    );
    Shape3d::ConvexHull(hull.into())
}

fn pose(i: usize) -> Transform3 {
    let f = i as f32;
    let (s, c) = sin_cos(f * 0.67);
    let axis = Vec3::new(c, s, 0.53).normalize_or_zero();
    Transform3 {
        p: Vec3::new(c, s, 0.23) * (1.2 + (i % 9) as f32 * 0.09),
        q: Quat::from_axis_angle(
            axis,
            if i.is_multiple_of(5) {
                f * 1e-6
            } else {
                f * 0.29
            },
        ),
    }
}

fn assert_bits(a: Manifold3d, b: Manifold3d) {
    let bits = |v: Vec3| [v.x.to_bits(), v.y.to_bits(), v.z.to_bits()];
    assert_eq!(a, b);
    assert_eq!(bits(a.normal), bits(b.normal));
    assert_eq!(bits(a.friction_impulse), bits(b.friction_impulse));
    assert_eq!(bits(a.rolling_impulse), bits(b.rolling_impulse));
    assert_eq!(a.twist_impulse.to_bits(), b.twist_impulse.to_bits());
    for (x, y) in a.points.into_iter().zip(b.points) {
        assert_eq!(bits(x.local_anchor_a), bits(y.local_anchor_a));
        assert_eq!(bits(x.local_anchor_b), bits(y.local_anchor_b));
        assert_eq!(bits(x.point), bits(y.point));
        assert_eq!(x.separation.to_bits(), y.separation.to_bits());
        assert_eq!(x.normal_impulse.to_bits(), y.normal_impulse.to_bits());
    }
}

#[test]
fn ellipsoid_manifolds_match_scalar4_sse2_and_avx2_bits() {
    let h = ellipsoid(0.006);
    let floor = Shape3d::Box(Box3d::try_new(Vec3::new(30., 0.5, 30.)).unwrap());
    let mut edge_hits = 0;
    for i in 0..96 {
        let ta = Transform3 {
            p: Vec3::new(1., -0.2, 0.),
            q: Quat::from_axis_angle(Vec3::Z, 0.13 * i as f32),
        };
        let mut tb = pose(i);
        tb.p += ta.p;
        for (a, b) in [(&h, &h), (&floor, &h), (&h, &floor)] {
            let patch = |mode| {
                collide_shapes_3d_with_options(
                    a,
                    ta,
                    b,
                    tb,
                    0.025,
                    ShapeQueryOptions3d {
                        extra_convex_radius: 0.004,
                        ..Default::default()
                    },
                    mode,
                )
            };
            let scalar = patch(SimdMode::Scalar4);
            if scalar.point_count > 0 && scalar.points[0].feature_id.0 >> 16 == 3 {
                edge_hits += 1;
            }
            assert_bits(scalar, patch(SimdMode::Wide4));
            #[cfg(target_arch = "x86_64")]
            assert_bits(scalar, patch(SimdMode::Avx2));
        }
    }
    assert!(edge_hits > 0);
}

// Independent world-space oracle. Construct the directions from the original
// half-edge loops and project the full vertex sets on both axis orientations.
fn full_sat(a: Poly<'_>, b: Poly<'_>) -> f64 {
    let mut best = f64::NEG_INFINITY;
    let mut test = |axis: DVec3| {
        if axis.length_squared() > 0. {
            let n = axis.normalize_or_zero();
            best = max_f64(best, max_f64(a.gap(b, n), a.gap(b, -n)));
        }
    };
    for poly in [a, b] {
        for i in 0..poly.face_count() {
            test(rotate(poly.tf.q, wide(poly.local_normal(i))));
        }
    }
    let direction = |p: Poly<'_>, e: Edge| rotate(p.tf.q, wide(e.line[1]) - wide(e.line[0]));
    for ea in a.local_edges() {
        let u = direction(a, ea);
        for eb in b.local_edges() {
            test(u.cross(direction(b, eb)));
        }
    }
    best
}

#[test]
fn pruned_sat_matches_all_world_axes() {
    let hull = ellipsoid(0.);
    let slab = Shape3d::Box(Box3d::try_new(Vec3::new(0.5, 4., 3.)).unwrap());
    for (other, span) in [(&hull, 2.), (&slab, 1.5)] {
        let check = |ta: Transform3, tb: Transform3, limit: f32| {
            let a = Poly::new(&hull, ta, SimdMode::Scalar4).unwrap();
            let b = Poly::new(other, tb, SimdMode::Scalar4).unwrap();
            let gap = full_sat(a, b);
            for (x, tx, y, ty) in [(&hull, ta, other, tb), (other, tb, &hull, ta)] {
                let patch = collide_shapes_3d(x, tx, y, ty, limit, SimdMode::Auto);
                assert_eq!(
                    patch.point_count > 0,
                    gap <= f64::from(limit),
                    "{ta:?} {tb:?} {gap} {limit} {patch:?}"
                );
                if patch.point_count > 0 {
                    assert!(
                        (f64::from(patch.depth()) - gap).abs() < 0.0052,
                        "{ta:?} {tb:?} {gap} {patch:?}"
                    );
                }
            }
        };
        // The two poles lie exactly on X. The speculative distances here
        // are attainable by actual witnesses, including after an axial twist.
        for (offset, angle, limit) in [
            (0., 0., 0.),
            (-0.02, 1e-5, 0.),
            (0.012, 0.002, 0.02),
            (0.04, 0., 0.02),
        ] {
            check(
                Transform3::IDENTITY,
                Transform3 {
                    p: Vec3::X * (span + offset),
                    q: Quat::from_axis_angle(Vec3::X, angle),
                },
                limit,
            );
        }
        for i in 1..=24 {
            let ta = Transform3 {
                q: Quat::from_axis_angle(Vec3::Y, i as f32 * 0.19),
                p: Vec3::ZERO,
            };
            check(ta, pose(i), 0.);
        }
    }
}

#[test]
fn rotated_bounds_contain_both_vertex_evaluations_and_margin() {
    let shape = ellipsoid(0.0321);
    let Shape3d::ConvexHull(h) = &shape else {
        unreachable!()
    };
    for i in 0..64 {
        let mut tf = pose(i);
        if i % 2 == 0 {
            tf.p = tf.p * 1.0e5;
        }
        let bounds = shape.compute_aabb(tf);
        let r = DVec3::splat(f64::from(h.radius()));
        for &v in h.vertices() {
            for p in [wide(world(tf, v)), wide(tf.p) + rotate(tf.q, wide(v))] {
                assert_eq!(wide(bounds.min).min(p - r), wide(bounds.min));
                assert_eq!(wide(bounds.max).max(p + r), wide(bounds.max));
            }
        }
    }
}

#[test]
fn speculative_slabs_preserve_closest_segment_witness() {
    use crate::manifold::capsule::closest_segments;
    use baryx_foundation::simd::Scalar4Token;
    let shape = ellipsoid(0.003);
    let a = Poly::new_with_extra(&shape, Transform3::IDENTITY, SimdMode::Auto, 0.002).unwrap();
    let mut corners = [Vec3::ZERO; 8];
    let a = Solid::new(a, &mut corners).unwrap();
    let limit = 0.015;
    for offset in [Vec3::new(0.012, 0.002, 0.), Vec3::new(0.022, 0.01, 0.)] {
        let tf = Transform3 {
            p: Vec3::X * 2. + offset,
            q: Quat::IDENTITY,
        };
        let b = Poly::new(&shape, tf, SimdMode::Auto).unwrap();
        let mut corners = [Vec3::ZERO; 8];
        let b = Solid::new(b, &mut corners).unwrap();
        let max_gap = limit + a.poly.margin() + b.poly.margin();
        let fa = super::super::sat::face_axis(a.poly, b.poly, f32::INFINITY).unwrap();
        let fb = super::super::sat::face_axis(b.poly, a.poly, f32::INFINITY).unwrap();
        let ab = Frame {
            r: Mat3::from_quat(tf.q),
            p: tf.p,
        };
        let inv = ab.r.transpose();
        let sup_b = b.support(Scalar4Token, -inv.mul_vec3(fa.n));
        let sup_a = a.support(Scalar4Token, -fb.n);
        let m = speculative_gjk(
            Scalar4Token,
            a,
            b,
            ab,
            inv,
            fa.n,
            sup_a,
            sup_b,
            limit,
            max_gap,
        );
        let mut best = f32::INFINITY;
        for ea in a.poly.edges() {
            for eb in b.poly.edges() {
                let (x, y) = closest_segments(ea.line, eb.line);
                let d = (y - x).length_squared();
                if d < best {
                    best = d;
                }
            }
        }
        assert_eq!(m.point_count != 0, best <= max_gap * max_gap);
        if m.point_count != 0 {
            assert_eq!(
                m.points[0].feature_id,
                crate::FeatureId3d::new(7, 0, 0, false)
            );
            let expected_sep =
                baryx_foundation::math::sqrt_f32(best) - a.poly.margin() - b.poly.margin();
            assert!((m.points[0].separation - expected_sep).abs() < 1e-4);
        }
    }
}

const MODES: &[SimdMode] = &[
    SimdMode::Scalar4,
    SimdMode::Wide4,
    #[cfg(target_arch = "x86_64")]
    SimdMode::Avx2,
];

#[test]
fn support_max_dot_matches_indexed_and_scalar_projections() {
    struct Project<'a>(&'a ConvexHull3d, Vec3);
    impl SimdDispatch for Project<'_> {
        type Output = (u32, usize);
        fn call<S: Simd>(self, s: S) -> Self::Output {
            let (dot, index) = self.0.support_projection::<S, true>(s, self.1);
            assert_eq!(dot.to_bits(), self.0.support_max_dot(s, self.1).to_bits());
            assert_eq!(index, self.0.support_index_with_simd(s, self.1));
            (
                self.0.support_max_dot(s, self.1).to_bits(),
                self.0.support_index_with_simd(s, self.1),
            )
        }
    }
    let Shape3d::ConvexHull(h) = ellipsoid(0.) else {
        unreachable!()
    };
    // A partial packet duplicates vertex zero, which must still win ties.
    let padded = ConvexHull3d::try_from_points(&h.vertices()[..29], 0.).unwrap();
    let cube = ConvexHull3d::from_box(Vec3::ONE).unwrap();
    for hull in [h.as_ref(), &padded, &cube] {
        for d in [
            Vec3::ZERO,
            -Vec3::ZERO,
            Vec3::X,
            -Vec3::Y,
            Vec3::new(1., 1e-7, 0.),
        ]
        .into_iter()
        .chain((0..96).map(|i| pose(i).p))
        {
            let vertices = hull.vertices();
            let best = (1..vertices.len()).fold(0, |best, i| {
                if vertices[i].dot(d) > vertices[best].dot(d) {
                    i
                } else {
                    best
                }
            });
            let expected = (vertices[best].dot(d) + 0.).to_bits();
            for &mode in MODES {
                assert_eq!(
                    dispatch_simd(SimdLevel::resolve(mode), Project(hull, d)),
                    (expected, best)
                );
                assert_eq!(hull.support_vertex_simd(d, mode), (best, vertices[best]));
            }
        }
    }
}

#[test]
fn incident_face_from_vertex_matches_fresh_lookup() {
    let Shape3d::ConvexHull(h) = ellipsoid(0.) else {
        unreachable!()
    };
    let cube = ConvexHull3d::from_box(Vec3::new(1., 2., 3.)).unwrap();
    for hull in [h.as_ref(), &cube] {
        for n in hull
            .planes()
            .iter()
            .map(|p| p.normal)
            .chain((0..96).map(|i| pose(i).p))
        {
            let (index, _) = hull.support_vertex_simd(-n, SimdMode::Scalar4);
            let face = hull.find_incident_face_from_vertex(index, n);
            assert!(hull.face_vertex_indices(face).any(|v| v as usize == index));
            for &mode in MODES {
                assert_eq!(face, hull.find_incident_face(n, mode));
            }
        }
    }
}

fn solid<'a>(shape: &'a Shape3d, tf: Transform3, corners: &'a mut [Vec3; 8]) -> Solid<'a> {
    Solid::new(Poly::new(shape, tf, SimdMode::Scalar4).unwrap(), corners).unwrap()
}

#[test]
fn floor_b_preserves_the_winning_face_and_rejections() {
    let s = baryx_foundation::simd::Scalar4Token;
    let h = ellipsoid(0.);
    let slab = Shape3d::Box(Box3d::try_new(Vec3::new(0.5, 4., 3.)).unwrap());
    let mut scratch = [0.; NF];
    let mut changed = 0;
    let mut b_wins = 0;
    let mut rejected = 0;
    for (x, y) in [(&h, &h), (&slab, &h), (&h, &slab)] {
        let mut ca = [Vec3::ZERO; 8];
        let a = solid(x, Transform3::IDENTITY, &mut ca);
        for i in 0..192 {
            let tf = pose(i);
            let mut cb = [Vec3::ZERO; 8];
            let b = solid(y, tf, &mut cb);
            let ab = Frame {
                r: Mat3::from_quat(tf.q),
                p: tf.p,
            };
            let inv = ab.r.transpose();
            let ba = Frame {
                r: inv,
                p: inv.mul_vec3(-tf.p),
            };
            let bounds = FaceBounds {
                radius_bound: a.radius + b.radius - 0.01,
                max_gap: 0.025,
                error: 1e-4,
            };
            let Ok(fa) = faces(s, a, b, ab, bounds, f32::NEG_INFINITY, &mut scratch, None) else {
                continue;
            };
            let baseline = faces(s, b, a, ba, bounds, f32::NEG_INFINITY, &mut scratch, None);
            let pruned = faces(s, b, a, ba, bounds, fa.axis.gap, &mut scratch, None);
            assert_eq!(baseline.is_err(), pruned.is_err());
            let (Ok(full), Ok(fast)) = (baseline, pruned) else {
                rejected += 1;
                continue;
            };
            changed += usize::from(full.axis.index != fast.axis.index);
            let winner = |fb: FaceHit| {
                let use_b = fb.axis.gap > fa.axis.gap + 1e-6;
                let index = if use_b { fb.axis.index } else { fa.axis.index };
                (use_b, index, max_f32(fa.axis.gap, fb.axis.gap).to_bits())
            };
            b_wins += usize::from(winner(full).0);
            assert_eq!(winner(full), winner(fast));
        }
    }
    assert!(changed > 0 && b_wins > 0 && rejected > 0);
}

#[test]
fn edge_query_cap_tiers_match_full_capacity_and_eager_transforms() {
    struct Query<'a>(EdgeQuery<'a>);
    impl SimdDispatch for Query<'_> {
        type Output = Option<EdgeAxis>;
        fn call<S: Simd>(self, s: S) -> Self::Output {
            self.0.run(s)
        }
    }
    let h = ellipsoid(0.);
    let mut corners_a = [Vec3::ZERO; 8];
    let a = solid(&h, Transform3::IDENTITY, &mut corners_a);
    let key = |axis: EdgeAxis| {
        (
            axis.a.id,
            axis.b.id,
            axis.gap.to_bits(),
            [axis.n.x.to_bits(), axis.n.y.to_bits(), axis.n.z.to_bits()],
        )
    };
    for len in [1, 7, 8, 9, 16, 17, 32, 33, 64, 65, 90] {
        let mut hits = 0;
        for i in 1..=24 {
            let tf = pose(i);
            let mut corners_b = [Vec3::ZERO; 8];
            let b = solid(&h, tf, &mut corners_b);
            let ab = Frame {
                r: Mat3::from_quat(tf.q),
                p: tf.p,
            };
            let ids: [_; 90] = core::array::from_fn(|j| ((j + 7 * i) % 90) as u8);
            for count in [4, 5, 90] {
                let query = EdgeQuery {
                    a,
                    b,
                    ca: &ids[..len],
                    cb: &ids[..count],
                    ab,
                    threshold: f32::NEG_INFINITY,
                    max_gap: f32::INFINITY,
                    error: 0.,
                };
                let expected = query
                    .edge_query_cap::<_, NE>(baryx_foundation::simd::Scalar4Token, None)
                    .map(key);
                hits += usize::from(expected.is_some());
                for &mode in MODES {
                    assert_eq!(
                        dispatch_simd(SimdLevel::resolve(mode), Query(EdgeQuery { ..query }))
                            .map(key),
                        expected
                    );
                }
            }
        }
        assert!(hits > 0, "no edge axes at length {len}");
    }
}

#[test]
fn packed_edge_planes_match_scalar_arc_filter_in_order() {
    struct Collect<'a>(Solid<'a>, Vec3, f32);
    impl SimdDispatch for Collect<'_> {
        type Output = Candidates;
        fn call<S: Simd>(self, s: S) -> Candidates {
            let mut dots = [0.; NF];
            self.0
                .dots::<S, false>(s, self.1 - self.0.center, &mut dots);
            Candidates::collect_from_dots(s, self.0, &mut dots, self.2)
        }
    }
    let h = ellipsoid(0.);
    let cube = Shape3d::ConvexHull(ConvexHull3d::from_box(Vec3::ONE).unwrap().into());
    for shape in [&h, &cube] {
        let mut corners = [Vec3::ZERO; 8];
        let a = solid(shape, Transform3::IDENTITY, &mut corners);
        for i in 0..48 {
            let p = pose(i).p;
            for bound in [-2., -0.25, 0., 0.15, 0.9, 2.] {
                let mut dots = [0.; NF];
                let scalar_s = baryx_foundation::simd::Scalar4Token;
                a.dots::<_, false>(scalar_s, p - a.center, &mut dots);
                if let Core::Hull(hull, _) = a.poly.core {
                    for (d, &c) in dots.iter_mut().zip(&hull.face_centroid_sep) {
                        *d += c;
                    }
                } else {
                    let ext = a.bounds.max;
                    for (k, e) in [ext.x, ext.y, ext.z].into_iter().enumerate() {
                        dots[2 * k] -= e;
                        dots[2 * k + 1] -= e;
                    }
                }
                let mut scalar_indices = [0u8; NE];
                let mut scalar_len = 0;
                for (id, e) in a.edges.iter().enumerate() {
                    if test_edge_candidate_sorted(
                        dots[e.face0 as usize],
                        dots[e.face1 as usize],
                        e.cos_dihedral,
                        bound,
                    ) {
                        scalar_indices[scalar_len] = id as u8;
                        scalar_len += 1;
                    }
                }
                for &mode in MODES {
                    let packed = dispatch_simd(SimdLevel::resolve(mode), Collect(a, p, bound));
                    assert_eq!(packed.slice(), &scalar_indices[..scalar_len]);
                }
            }
        }
    }
}

#[test]
fn translated_hull_with_more_than_64_faces_matches_world_axes() {
    let offset = Vec3::new(4096., -2048., 1024.);
    let points: [Vec3; 40] = core::array::from_fn(|i| {
        let x = 2. * i as f32 / 39. - 1.;
        let r = sqrt_f32(1. - x * x);
        let (s, c) = sin_cos(2.399_963_1 * i as f32);
        offset + Vec3::new(x, r * s, r * c)
    });
    let hull = ConvexHull3d::try_from_points(&points, 0.).unwrap();
    assert!(hull.faces().len() > 64);
    let h = Shape3d::ConvexHull(hull.into());
    let slab = Shape3d::Box(Box3d::try_new(Vec3::new(0.5, 4., 3.)).unwrap());
    let ta = Transform3 {
        p: -offset,
        q: Quat::IDENTITY,
    };
    for gap in [-0.01, 0., 0.01] {
        let tb = Transform3 {
            p: Vec3::X * (1.5 + gap),
            q: Quat::IDENTITY,
        };
        let a = Poly::new(&h, ta, SimdMode::Scalar4).unwrap();
        let b = Poly::new(&slab, tb, SimdMode::Scalar4).unwrap();
        let touching = full_sat(a, b) <= 0.;
        for (a, ta, b, tb) in [(&h, ta, &slab, tb), (&slab, tb, &h, ta)] {
            let patch = |mode| collide_shapes_3d(a, ta, b, tb, 0., mode);
            let scalar = patch(SimdMode::Scalar4);
            assert_eq!(scalar.point_count != 0, touching);
            for &mode in MODES {
                assert_bits(scalar, patch(mode));
            }
        }
    }
}

fn check_hints(shape: &Shape3d, ta: Transform3, tb: Transform3, limit: f32) -> Manifold3d {
    use crate::manifold::{collide_boxes_with_hint, collide_hulls_with_hint};
    let expected = collide_shapes_3d(shape, ta, shape, tb, limit, SimdMode::Scalar4);
    for &mode in MODES {
        let query = |hint: &mut AxisHint| match shape {
            Shape3d::Box(b) => collide_boxes_with_hint(*b, ta, *b, tb, limit, hint),
            _ => collide_hulls_with_hint(shape, ta, shape, tb, limit, mode, hint),
        };
        let mut hint = AxisHint::None;
        assert_bits(expected, query(&mut hint));
        assert_bits(expected, query(&mut hint));
        for i in 0..=u8::MAX {
            for mut wrong in [
                AxisHint::FaceA(i),
                AxisHint::FaceB(i),
                AxisHint::Edge {
                    a: i,
                    b: i.wrapping_mul(7),
                },
            ] {
                assert_bits(expected, query(&mut wrong));
                if expected.point_count != 0 {
                    assert_eq!(wrong, AxisHint::None);
                }
            }
        }
    }
    expected
}

#[test]
fn every_hint_preserves_gap_boundary_and_nearly_parallel_witnesses() {
    let ta = Transform3::IDENTITY;
    let h = Vec3::splat(0.5);
    for shape in [
        Shape3d::ConvexHull(ConvexHull3d::from_box(h).unwrap().into()),
        Shape3d::Box(Box3d::try_new(h).unwrap()),
    ] {
        // 3.5 and 2.5 have the same ulp, and both subtractions are exact.
        for distance in [3.5_f32.next_down(), 3.5, 3.5_f32.next_up()] {
            let tb = Transform3 {
                p: Vec3::X * distance,
                ..ta
            };
            let m = check_hints(&shape, ta, tb, 2.5);
            assert_eq!(m.point_count != 0, distance <= 3.5);
            if distance > 3.5 {
                let mut hint = AxisHint::None;
                if let Shape3d::Box(b) = shape {
                    crate::manifold::collide_boxes_with_hint(b, ta, b, tb, 2.5, &mut hint);
                } else {
                    crate::manifold::collide_hulls_with_hint(
                        &shape,
                        ta,
                        &shape,
                        tb,
                        2.5,
                        SimdMode::Scalar4,
                        &mut hint,
                    );
                }
                assert!(matches!(hint, AxisHint::FaceA(_)));
            }
        }
        for angle in [1e-7, 1e-4, 0.013] {
            let tb = Transform3 {
                p: Vec3::new(0.999, 0.02, 0.17),
                q: Quat::from_axis_angle(Vec3::Y, angle),
            };
            assert!(check_hints(&shape, ta, tb, 0.02).point_count > 0);
        }
    }
    let h = ellipsoid(0.006);
    for i in [1, 5, 8] {
        check_hints(&h, ta, pose(i), 0.02);
        check_hints(&h, pose(i), ta, 0.02);
    }
}

#[test]
fn active_features_match_cold_sat_through_motion_and_stale_indices() {
    let hull = ellipsoid(0.006);
    let slab = Shape3d::Box(Box3d::try_new(Vec3::new(0.6, 1.2, 0.7)).unwrap());
    for &mode in MODES {
        let mut hint = AxisHint::None;
        let mut feature = HullFeature::None;
        let mut seen = [false; 3];
        for (left, right) in [(&hull, &hull), (&slab, &hull), (&hull, &slab)] {
            for step in 0..96 {
                let mut transform = pose(step);
                for delta in [0., 0., 0.0001, -0.02] {
                    transform.p.x += delta;
                    let query = |hint: &mut AxisHint, feature: &mut HullFeature| {
                        crate::manifold::collide_hulls_cached(
                            left,
                            Transform3::IDENTITY,
                            right,
                            transform,
                            0.025,
                            mode,
                            hint,
                            feature,
                        )
                    };
                    let expected = collide_shapes_3d(
                        left,
                        Transform3::IDENTITY,
                        right,
                        transform,
                        0.025,
                        SimdMode::Scalar4,
                    );
                    assert_bits(expected, query(&mut hint, &mut feature));
                    if expected.point_count != 0 {
                        match feature {
                            HullFeature::Face { on_b, .. } => seen[usize::from(on_b)] = true,
                            HullFeature::Edge { .. } => seen[2] = true,
                            HullFeature::None => {}
                        }
                    }
                    for mut stale in [
                        HullFeature::Face {
                            on_b: false,
                            index: 0,
                            support: 255,
                            incident: 255,
                        },
                        HullFeature::Face {
                            on_b: true,
                            index: 255,
                            support: 0,
                            incident: 0,
                        },
                        HullFeature::Edge { a: 255, b: 255 },
                    ] {
                        assert_bits(expected, query(&mut AxisHint::None, &mut stale));
                    }
                }
            }
        }
        assert_eq!(seen, [true; 3]);
    }
}

#[test]
fn face_certificate_requires_both_the_pruning_bound_and_verified_gap() {
    let s = baryx_foundation::simd::Scalar4Token;
    let shape = Shape3d::ConvexHull(ConvexHull3d::from_box(Vec3::splat(0.5)).unwrap().into());
    let mut ca = [Vec3::ZERO; 8];
    let mut cb = ca;
    let a = solid(&shape, Transform3::IDENTITY, &mut ca);
    let tf = Transform3 {
        p: Vec3::X * 1.25,
        ..Transform3::IDENTITY
    };
    let b = solid(&shape, tf, &mut cb);
    let ab = Frame {
        p: tf.p,
        r: Mat3::IDENTITY,
    };
    let face = (0..a.poly.face_count())
        .find(|&i| a.poly.local_normal(i) == Vec3::X)
        .unwrap() as u8;
    let bounds = FaceBounds {
        max_gap: 0.125,
        radius_bound: 1.125,
        error: 0.25,
    };
    assert!(bounds.rejects(s, a, b, ab, face));
    assert!(
        !FaceBounds {
            radius_bound: 1.125_f32.next_up(),
            ..bounds
        }
        .rejects(s, a, b, ab, face)
    );
    assert!(
        !FaceBounds {
            radius_bound: 0.,
            max_gap: 0.25,
            ..bounds
        }
        .rejects(s, a, b, ab, face)
    );
    for invalid in [f32::NAN, f32::NEG_INFINITY, f32::INFINITY] {
        assert!(
            !FaceBounds {
                radius_bound: invalid,
                ..bounds
            }
            .rejects(s, a, b, ab, face)
        );
        assert!(
            !FaceBounds {
                max_gap: invalid,
                ..bounds
            }
            .rejects(s, a, b, ab, face)
        );
    }
}

#[test]
fn triangular_hull_clipping_matches_original_capacity() {
    use super::super::sat::clip_incident;
    let h = ellipsoid(0.006);
    let a = Poly::new(&h, Transform3::IDENTITY, SimdMode::Scalar4).unwrap();
    let mut count = 0;
    for i in 0..32 {
        let b = Poly::new(&h, pose(i), SimdMode::Scalar4).unwrap();
        for index in 0..a.face_count() {
            let n = a.local_normal(index);
            let face = FaceAxis { index, n, gap: 0. };
            let incident = b.find_incident_face(n);
            let small = clip_incident::<8>(a, b, face, 0.025, None, false, incident);
            let original = clip_incident::<16>(a, b, face, 0.025, None, false, incident);
            assert_bits(original, small);
            count += usize::from(original.point_count != 0);
        }
    }
    assert!(count > 0);
}

#[test]
fn separating_edge_hint_and_direct_hull_entry_match_cold_sat() {
    let shape = ellipsoid(0.006);
    let Shape3d::ConvexHull(hull) = &shape else {
        unreachable!()
    };
    let cube = ConvexHull3d::from_box(Vec3::splat(0.5)).unwrap();
    // Two 45°-rotated cubes facing edge-to-edge along +X separate strictly on an edge axis.
    let ta = Transform3 {
        p: Vec3::new(0.5, -0.25, 0.75),
        q: Quat::from_axis_angle(Vec3::Z, core::f32::consts::FRAC_PI_4),
    };
    let tb = Transform3 {
        p: ta.p + Vec3::X * 1.44,
        q: Quat::from_axis_angle(Vec3::Y, core::f32::consts::FRAC_PI_4),
    };
    let mut hint = AxisHint::None;
    let mut feature = HullFeature::None;
    let m1 = crate::manifold::collide_hulls_direct(
        &cube,
        ta,
        &cube,
        tb,
        0.01,
        SimdMode::Scalar4,
        &mut hint,
        &mut feature,
    );
    assert_eq!(m1.point_count, 0);
    assert!(
        matches!(hint, AxisHint::Edge { .. }),
        "expected separating edge hint, got {hint:?}"
    );
    // Re-running with cached `AxisHint::Edge` rejects immediately and matches cold SAT.
    let m2 = crate::manifold::collide_hulls_direct(
        &cube,
        ta,
        &cube,
        tb,
        0.01,
        SimdMode::Auto,
        &mut hint,
        &mut feature,
    );
    assert_eq!(m2.point_count, 0);
    assert!(matches!(hint, AxisHint::Edge { .. }));

    // Direct entry matches `collide_shapes_3d` bit-for-bit across all SIMD modes.
    for i in 0..48 {
        let tf_a = Transform3 {
            p: Vec3::new(1.25, -0.5, 0.25),
            q: Quat::from_axis_angle(Vec3::Z, 0.17 * i as f32),
        };
        let mut tf_b = pose(i);
        tf_b.p += tf_a.p;
        let expected = collide_shapes_3d(&shape, tf_a, &shape, tf_b, 0.025, SimdMode::Scalar4);
        for &mode in MODES {
            let mut h = AxisHint::None;
            let mut f = HullFeature::None;
            let direct = crate::manifold::collide_hulls_direct(
                hull, tf_a, hull, tf_b, 0.025, mode, &mut h, &mut f,
            );
            assert_bits(expected, direct);
            let cached = crate::manifold::collide_hulls_direct(
                hull, tf_a, hull, tf_b, 0.025, mode, &mut h, &mut f,
            );
            assert_bits(expected, cached);
        }
    }
}
