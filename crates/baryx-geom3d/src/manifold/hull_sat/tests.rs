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
        let mut transformed = [Vec3::ZERO; NV];
        for (dst, &p) in transformed.iter_mut().zip(b.vertices) {
            *dst = world(tf, p);
        }
        let m = speculative_edges(a, b, &transformed, fa, fb, limit, max_gap);
        let mut best = f32::INFINITY;
        let mut pair = (0, 0);
        for ea in a.poly.edges() {
            for eb in b.poly.edges() {
                let (x, y) = closest_segments(ea.line, eb.line);
                let d = (y - x).length_squared();
                if d < best {
                    best = d;
                    pair = (ea.id, eb.id);
                }
            }
        }
        assert_eq!(m.point_count != 0, best <= max_gap * max_gap);
        if m.point_count != 0 {
            assert_eq!(
                m.points[0].feature_id,
                crate::FeatureId3d::new(7, pair.0 as u8, pair.1 as u8, false)
            );
        }
    }
}
