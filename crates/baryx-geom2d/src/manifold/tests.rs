use super::chain::collide_chain_circle;
use super::primitives::{closest_points_segments_2d, collide_capsules, collide_segment_capsule};
use super::*;
use crate::shape::Box2d;
use crate::shape::{Capsule2d, ChainSegment2d, Circle2d, Segment2d};
use baryx_foundation::math::Rot2;
use baryx_foundation::math::{abs_f32, sqrt_f32};

#[test]
fn collapsed_world_segment_uses_circle_normal_inside_polygon() {
    let poly = Shape2d::Polygon(
        Box2d::try_new(Vec2::splat(1_000_001.))
            .unwrap()
            .to_polygon(),
    );
    let cap = Shape2d::Capsule(Capsule2d::try_vertical(0.01, 0.25).unwrap());
    let circle = Shape2d::Circle(Circle2d::try_new(0.25).unwrap());
    let tf = Transform2 {
        p: Vec2::Y * 1_000_000.,
        ..Default::default()
    };
    let expected = collide_shapes_2d(&poly, Transform2::default(), &circle, tf, 0.);
    let actual = collide_shapes_2d(&poly, Transform2::default(), &cap, tf, 0.);
    assert_eq!(actual.normal.length_squared(), 1.);
    assert_eq!(actual.point_count, 1);
    assert_eq!(actual.normal, expected.normal);
    assert_eq!(actual.points[0].separation, expected.points[0].separation);
}

#[test]
fn stacked_boxes_produce_two_point_manifold_with_upward_normal() {
    let floor = Shape2d::Box(Box2d::try_new(Vec2::new(10.0, 0.5)).unwrap());
    let cube = Shape2d::Box(Box2d::try_new(Vec2::new(0.5, 0.5)).unwrap());
    let tf_a = Transform2 {
        p: Vec2::new(0.0, -0.5),
        q: Rot2::IDENTITY,
    };
    let tf_b = Transform2 {
        p: Vec2::new(0.0, 0.49),
        q: Rot2::IDENTITY,
    };
    let m = collide_shapes_2d(&floor, tf_a, &cube, tf_b, 0.02);
    assert_eq!(m.point_count, 2);
    assert!(abs_f32(m.normal.x) < 1.0e-5);
    assert!(abs_f32(m.normal.y - 1.0) < 1.0e-5);
    for pt in m.points() {
        assert!(abs_f32(pt.separation - (-0.01)) < 1.0e-4);
    }
}

#[test]
fn chain_segment_eliminates_internal_vertex_ghost_normal() {
    // Two flat floor segments: (-10,0)->(0,0) and (0,0)->(10,0).
    // Test the second segment with ghost1 = (-10, 0) as a circle approaches vertex (0, 0) from left.
    let seg = Shape2d::ChainSegment(
        ChainSegment2d::try_new(
            Vec2::new(-10.0, 0.0),
            Vec2::new(0.0, 0.0),
            Vec2::new(10.0, 0.0),
            Vec2::new(20.0, 0.0),
        )
        .unwrap(),
    );
    let circle = Shape2d::Circle(Circle2d::try_new(0.5).unwrap());
    let tf_seg = Transform2::default();
    let tf_cir = Transform2 {
        p: Vec2::new(-0.02, 0.495),
        q: Rot2::IDENTITY,
    };
    let m = collide_shapes_2d(&seg, tf_seg, &circle, tf_cir, 0.02);
    assert_eq!(m.point_count, 0, "the preceding edge owns this contact");
    let left = Shape2d::ChainSegment(
        ChainSegment2d::try_new(Vec2::X * -20., Vec2::X * -10., Vec2::ZERO, Vec2::X * 10.).unwrap(),
    );
    let m = collide_shapes_2d(&left, tf_seg, &circle, tf_cir, 0.02);
    assert_eq!(m.point_count, 1);
    assert!(abs_f32(m.points[0].local_anchor_b.perp_dot(m.normal)) < 1e-6);
    // Normal must be clamped strictly upward (0, 1) — zero horizontal snag impulse!
    assert!(abs_f32(m.normal.x) < 1.0e-5);
    assert!(abs_f32(m.normal.y - 1.0) < 1.0e-5);
}

#[test]
fn rotated_box_on_segment_and_long_crossing_capsules_and_convex_chain_corner() {
    // 1. 45-degree rotated box resting on horizontal Segment2d must get vertical upward normal.
    let floor =
        Shape2d::Segment(Segment2d::try_new(Vec2::new(-10.0, 0.0), Vec2::new(10.0, 0.0)).unwrap());
    let box_s = Shape2d::Box(Box2d::try_new(Vec2::new(0.5, 0.5)).unwrap());
    let tf_box = Transform2 {
        p: Vec2::new(0.0, sqrt_f32(0.5) - 0.01),
        q: Rot2::from_radians(core::f32::consts::FRAC_PI_4),
    };
    let m = collide_shapes_2d(&floor, Transform2::default(), &box_s, tf_box, 0.02);
    assert_eq!(m.point_count, 1);
    assert!(
        abs_f32(m.normal.x) < 1.0e-4,
        "expected vertical normal, got {:?}",
        m.normal
    );
    assert!(abs_f32(m.normal.y - 1.0) < 1.0e-4);

    // 2. Long shallowly crossing segments `(-64,0)-(64,0)` vs `(-64,-1/64)-(64,1/64)` must find
    // exact intersection `(0, 0)` without `a*e - b*b` cancellation.
    let (pa, pb) = closest_points_segments_2d(
        Vec2::new(-64.0, 0.0),
        Vec2::new(64.0, 0.0),
        Vec2::new(-64.0, -1.0 / 64.0),
        Vec2::new(64.0, 1.0 / 64.0),
    );
    assert!((pa - Vec2::ZERO).length() < 1.0e-4);
    assert!((pb - Vec2::ZERO).length() < 1.0e-4);

    // 3. Parallel horizontal capsules emit 2 symmetric contact points.
    let cap_a = Shape2d::Capsule(
        Capsule2d::try_from_segment(Vec2::new(-1.0, 0.0), Vec2::new(1.0, 0.0), 0.25).unwrap(),
    );
    let cap_b = Shape2d::Capsule(
        Capsule2d::try_from_segment(Vec2::new(-1.0, 0.0), Vec2::new(1.0, 0.0), 0.25).unwrap(),
    );
    let mc = collide_shapes_2d(
        &cap_a,
        Transform2::default(),
        &cap_b,
        Transform2 {
            p: Vec2::new(0.0, 0.49),
            q: Rot2::IDENTITY,
        },
        0.02,
    );
    assert_eq!(mc.point_count, 2);

    // 4. Convex chain corner skips normals belonging to the neighboring slope.
    let roof_right = Shape2d::ChainSegment(
        ChainSegment2d::try_new(
            Vec2::new(-10.0, -10.0),
            Vec2::new(0.0, 0.0),
            Vec2::new(10.0, 0.0),
            Vec2::new(20.0, 0.0),
        )
        .unwrap(),
    );
    let circle = Shape2d::Circle(Circle2d::try_new(0.5).unwrap());
    let on_left_slope = Transform2 {
        p: Vec2::new(-0.4, 0.25),
        q: Rot2::IDENTITY,
    };
    let skipped = collide_shapes_2d(
        &roof_right,
        Transform2::default(),
        &circle,
        on_left_slope,
        0.02,
    );
    assert_eq!(
        skipped.point_count, 0,
        "contact outside convex Voronoi cone must be skipped"
    );
}

#[test]
fn snapped_circle_support_has_no_tangential_offset() {
    // The short adjacent edge lies inside the flat-turn tolerance.
    let chain = ChainSegment2d::try_new(
        Vec2::new(-0.001, -0.000008),
        Vec2::ZERO,
        Vec2::X,
        Vec2::X * 2.,
    )
    .unwrap();
    let tf = Transform2 {
        p: Vec2::new(-0.002, 0.495),
        ..Default::default()
    };
    let m = collide_chain_circle(
        chain,
        Transform2::default(),
        Circle2d::try_new(0.5).unwrap(),
        tf,
        0.,
    );
    assert_eq!(m.point_count, 1);
    assert_eq!(m.normal, Vec2::Y);
    assert_eq!(m.points[0].local_anchor_b, -Vec2::Y * 0.5);
    assert!((m.points[0].separation + 0.005).abs() < 1e-6);
}

#[test]
fn skew_capsules_use_only_the_shared_interval() {
    let tf = Transform2::default();
    let flat = Capsule2d::try_from_segment(Vec2::ZERO, Vec2::X, 0.1).unwrap();
    let segment = Segment2d::try_new(flat.a, flat.b).unwrap();
    for y in [0.3, 0.19] {
        let long =
            Capsule2d::try_from_segment(Vec2::new(0., y), Vec2::new(100., y - 0.8), 0.1).unwrap();
        assert_eq!(
            collide_segment_capsule(segment, tf, long, tf, 0.).point_count,
            0
        );
        let m = collide_capsules(flat, tf, long, tf, 0.);
        if y > 0.2 {
            assert_eq!(m.point_count, 0);
        } else {
            assert_eq!(m.point_count, 2);
            assert_eq!(m.normal, Vec2::Y);
            assert!(m.points().iter().all(|p| p.separation > -0.02));
        }
    }
}

#[test]
fn crossing_capsules_choose_shortest_escape_independent_of_endpoint_order() {
    let tf = Transform2::default();
    let cap = |a, b| Capsule2d::try_from_segment(a, b, 0.1).unwrap();
    for sign in [-1., 1.] {
        let a = cap(Vec2::X * sign * 3., Vec2::X * -sign * 3.);
        for (lo, hi) in [(-0.25, 2.), (2., -0.25)] {
            let b = cap(Vec2::Y * lo, Vec2::Y * hi);
            for (x, y, n) in [(a, b, Vec2::Y), (b, a, -Vec2::Y)] {
                let m = collide_capsules(x, tf, y, tf, 0.);
                assert_eq!(m.normal, n);
                assert!((m.points[0].separation + 0.45).abs() < 1e-6);
            }
        }
    }
}

#[test]
fn sharp_diagonal_corners_use_euclidean_gap() {
    let b = Box2d::try_new(Vec2::splat(0.5)).unwrap();
    let tf = Transform2 {
        p: Vec2::new(1.03, 1.04),
        ..Default::default()
    };
    for shape in [Shape2d::Box(b), Shape2d::Polygon(b.to_polygon())] {
        let contacts =
            |margin| collide_shapes_2d(&shape, Transform2::default(), &shape, tf, margin);
        assert_eq!(contacts(0.049).point_count, 0);
        let m = contacts(0.051);
        assert_eq!(m.point_count, 1);
        assert!((m.normal - Vec2::new(0.6, 0.8)).length() < 1e-5);
        assert!((m.points[0].separation - 0.05).abs() < 1e-6);
    }
}

#[test]
fn corner_touching_2d_boxes_emit_one_unique_contact() {
    let shape = Shape2d::Box(Box2d::try_new(Vec2::new(0.5, 0.5)).unwrap());
    for x in [-1., 1.] {
        for y in [-1., 1.] {
            let pose = Transform2 {
                p: Vec2::new(x, y),
                q: Rot2::IDENTITY,
            };
            let m = collide_shapes_2d(&shape, Transform2::default(), &shape, pose, 0.);
            assert_eq!(m.point_count, 1);
            assert_eq!(m.points[0].point, pose.p * 0.5);
            assert_eq!(m.points[0].separation, 0.);
        }
    }
}

#[test]
fn both_contact_apis_flush_rebased_points_and_share_segment_witnesses() {
    let at = |p| Transform2 {
        p,
        ..Transform2::IDENTITY
    };
    let contacts = |a: &Shape2d, ta, b: &Shape2d, tb| {
        let m = collide_shapes_2d(a, ta, b, tb, 0.5);
        assert_eq!(
            m,
            crate::collide_shape_2d(a, ta, b, tb, 0.5, baryx_foundation::simd::SimdMode::Scalar4)
        );
        m
    };
    let ball = Shape2d::Circle(Circle2d::try_new(1.).unwrap());
    let t = at(Vec2::new(-1e-25, 2.));
    let m = contacts(&ball, t, &ball, t);
    assert_eq!(m.point_count, 1);
    assert_eq!(m.points[0].point.x.to_bits(), 0);
    assert_eq!(m.points[0].point.y, 2.);
    let far = Vec2::X * f32::MAX;
    assert_eq!(contacts(&ball, at(far), &ball, at(-far)).point_count, 0);
    let segment = |axis: Vec2| Shape2d::Segment(Segment2d::try_new(-axis, axis).unwrap());
    let h = segment(Vec2::X);
    let v = segment(Vec2::Y);
    let t = at(Vec2::new(4., 2.));
    let crossing = contacts(&h, t, &v, t);
    assert_eq!(crossing.point_count, 1);
    assert_eq!(crossing.points[0].point, t.p);
    assert_eq!(crossing.points[0].separation, 0.);
    let overlap = contacts(&h, t, &h, at(t.p + Vec2::X));
    assert_eq!(overlap.point_count, 1);
    // A's end and B's start both lie on the shared interval. Prefer A's end.
    assert_eq!(overlap.points[0].point, t.p + Vec2::X);
    assert_eq!(contacts(&h, t, &h, at(t.p + Vec2::Y * 0.25)).point_count, 0);
}
