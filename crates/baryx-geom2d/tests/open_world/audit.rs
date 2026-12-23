use super::*;
use core::f32::consts::TAU;

fn round(center: V, radius: f32) -> Shape2d {
    Shape2d::Circle(Circle2d::try_new_at(center, radius).unwrap())
}

#[test]
fn fast_thin_target() {
    let small = round(V::ZERO, 1. / 256.);
    let mut first = None;
    for mode in [
        MODE,
        M::Wide4,
        #[cfg(target_arch = "x86_64")]
        M::Avx2,
    ] {
        let h = cast_shape_2d(
            &small,
            T::default(),
            V::X * 851968.,
            &small,
            at(V::X * 458752.),
            1.,
            mode,
        )
        .unwrap();
        assert_eq!(h.status, ShapeCastStatus2d::Hit);
        assert!(h.fraction as f64 <= (458752.0 - 2. / 256.) / 851968.0);
        assert_eq!(h.contact_normal, -V::X);
        near(h.separation, 0.);
        assert_eq!(*first.get_or_insert(h), h);
    }
}
#[test]
fn rotating_stack_closing_witness() {
    for w in [-1., 1.] {
        let h = cast_shape_nonlinear_2d(
            &cube(),
            at(V::Y),
            V::ZERO,
            w,
            &cube(),
            T::default(),
            1.,
            64,
            MODE,
        )
        .unwrap();
        assert_eq!(h.status, ShapeCastStatus2d::Hit);
        assert!(h.witness_query.x * w < 0.);
    }
}
#[test]
fn shallow_outward_overlap() {
    let s = round(V::ZERO, 1.);
    for d in [V::X, V::ZERO] {
        let h = cast_shape_2d(
            &s,
            at(V::X * (2. - 1. / 1048576.)),
            d,
            &s,
            T::default(),
            1.,
            MODE,
        )
        .unwrap();
        assert!(h.separation < 0.);
        assert_eq!(h.status, ShapeCastStatus2d::InitialOverlap);
    }
}
#[test]
fn sliding_plane_residual() {
    let n = V::X * 5. + V::Y;
    let v = solve_planes_2d(&[ConstraintPlane2d::fixed(n)], -V::X * 20., V::splat(100.));
    assert!((v - (-V::X * 10. + V::Y * 50.) * (1. / 13.)).length() < 1e-6);
    assert!(n.dot(v) >= 0.);
}
#[test]
fn near_parallel_planes() {
    let planes = [
        ConstraintPlane2d::fixed(V::X),
        ConstraintPlane2d {
            normal: -V::X + V::Y * (1. / 2097152.),
            offset: 1. / 262144.,
        },
    ];
    assert_eq!(solve_planes_2d(&planes, V::ZERO, V::splat(16.)), V::Y * 8.);
}
#[test]
fn large_finite_plane() {
    let n = V::X * ((1_u128 << 65) as f32);
    assert_eq!(
        solve_planes_2d(&[ConstraintPlane2d::fixed(n)], -V::X, V::splat(2.)),
        V::ZERO
    );
}
#[test]
fn rotating_platforms_keep_later_edge() {
    // The eccentric ball leaves the first platform and returns over the second corner.
    let cast = |x, end| {
        cast_shape_nonlinear_2d(
            &round(V::X * 0.15, 0.5),
            at(V::Y - V::X * 0.15),
            V::ZERO,
            TAU,
            &cube(),
            at(V::X * x),
            end,
            128,
            MODE,
        )
        .unwrap()
    };
    // Restrict the face sample to the outbound arc for the seam test.
    let face = cast(0.4, 0.25);
    let edge = cast(-0.9, 1.);
    assert_eq!(face.status, ShapeCastStatus2d::Separating);
    assert_eq!(edge.status, ShapeCastStatus2d::Hit);
    assert!(edge.fraction > 0.5 && edge.contact_normal.x > 0.);
    let mut c = InternalEdgeRemovingCollector2d::new();
    let mut out = vec![];
    c.add_face(face, 1, 1);
    c.add_edge(edge, 1, 1);
    c.flush(0.5, &mut out);
    assert_eq!(out, [face, edge]);
    let mut earlier = face;
    earlier.status = ShapeCastStatus2d::Hit;
    c.add_face(earlier, 1, 1);
    c.add_edge(edge, 1, 1);
    c.flush(0.5, &mut out);
    assert_eq!(out, [earlier, edge]);
}
#[test]
fn collector_stable_target_order() {
    let mut first = direct(-3., 0., V::X * 4.).unwrap();
    first.target_id = 9;
    first.subshape = 1;
    let mut second = first;
    second.target_id = 10;
    second.subshape = 0;
    second.witness_target += V::Y;
    for order in [[first, second], [second, first]] {
        let mut c = InternalEdgeRemovingCollector2d::new();
        for h in order {
            c.add_face(h, 1, 1);
        }
        let mut out = vec![];
        c.flush(0.5, &mut out);
        assert_eq!(out, [first, second]);
    }
}
#[test]
fn reject_unrepresentable_unit_inertia() {
    for s in [ball(), cube()] {
        assert!(ScaledShape2d::try_new(s, V::splat(1e10)).is_err());
    }
}

#[test]
fn chain_reentry_after_back_face() {
    let chain = Shape2d::ChainSegment(
        ChainSegment2d::try_new(-V::X * 3., -V::X * 2., V::X * 2., V::X * 3.).unwrap(),
    );
    let run = |budget| {
        cast_shape_nonlinear_2d(
            &round(-V::Y, 0.5),
            T::default(),
            V::ZERO,
            TAU,
            &chain,
            T::default(),
            1.,
            budget,
            MODE,
        )
        .unwrap()
    };
    let h = run(64);
    assert_eq!(h.status, ShapeCastStatus2d::Hit);
    near(h.fraction, 2. / 3.);
    assert_eq!(h.contact_normal, V::Y);
    assert_eq!(run(12).status, ShapeCastStatus2d::IterationCap);
}
#[test]
fn far_origin_local_centers() {
    for sign in [-1., 1.] {
        let a = round(-V::X * (sign * 0.003), 0.5);
        let b = round(V::X * (sign * 0.003), 0.5);
        let ta = at(V::X * 100000.);
        let tb = at(V::X * 100001.);
        let hit = cast_shape_2d(&a, ta, V::ZERO, &b, tb, 1., MODE);
        assert_eq!(hit.is_some(), sign < 0.);
        assert_eq!(overlap_shape_2d(&a, ta, &b, tb, MODE), hit.is_some());
        let m = collide_shape_2d(&a, ta, &b, tb, 0.01, MODE);
        near(m.points()[0].separation, sign * 0.006);
        assert_eq!(m.points()[0].point.x, 100000.5);
    }
}
#[test]
fn capsule_medial_axis() {
    let c = Shape2d::Capsule(Capsule2d::try_from_segment(V::ZERO, V::X * 3., 0.5).unwrap());
    let p = project_point_2d(&c, T::default(), V::X * 1.4, MODE);
    assert!(p.inside);
    assert_eq!(p.point, V::new(1.4, 0.5));
    assert_eq!(p.normal, V::Y);
    near(p.distance, 0.5);
}

#[test]
fn rotating_separation_finds_return_impact() {
    let hit = cast_shape_nonlinear_2d(
        &round(V::X * 0.15, 0.5),
        at(V::Y - V::X * 0.15),
        V::ZERO,
        TAU,
        &cube(),
        at(V::X * 0.4),
        1.,
        64,
        MODE,
    )
    .unwrap();
    assert_eq!(hit.status, ShapeCastStatus2d::Hit);
    assert!(hit.fraction > 0.5 && hit.fraction < 1., "{hit:?}");
}
#[test]
fn malformed_polygon_against_scaled_and_polygon_is_empty() {
    let poly = Box2d::try_new(V::splat(1.)).unwrap().to_polygon();
    let mut bad = poly;
    bad.count = 0;
    let bad = Shape2d::Polygon(bad);
    for other in [
        Shape2d::Polygon(poly),
        Shape2d::Scaled(ScaledShape2d::try_new(ball(), V::splat(2.)).unwrap().into()),
    ] {
        for (a, b) in [(&bad, &other), (&other, &bad)] {
            assert_eq!(
                collide_shapes_2d(a, T::default(), b, T::default(), 0.).point_count,
                0
            );
        }
    }
}
#[test]
fn scaled_ray_validates_rotation_and_flushes_tiny_point() {
    let s = Shape2d::Scaled(ScaledShape2d::try_new(ball(), V::splat(2.)).unwrap().into());
    for dir in [V::ZERO, V::X] {
        let mut tf = T::default();
        tf.q.cos = 2.;
        let ray = Ray2d {
            origin: V::X * 1e-25,
            dir,
            max_t: 2.,
        };
        assert!(raycast_shape_2d(&s, tf, ray).is_none());
    }
    let hit = raycast_shape_2d(
        &s,
        T::default(),
        Ray2d {
            origin: V::X * 1e-25,
            dir: V::ZERO,
            max_t: 2.,
        },
    )
    .unwrap();
    assert_eq!(hit.point, V::ZERO);
}
