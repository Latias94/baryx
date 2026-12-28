//! Open-world geometry contracts.
use baryx_foundation::{
    bvh::Ray2d,
    error::PhysicsError,
    math::{Transform2 as T, Vec2 as V},
    simd::SimdMode as M,
};
use baryx_geom2d::*;
const MODE: M = M::Scalar4;
fn at(p: V) -> T {
    T { p, ..T::default() }
}
fn ball() -> Shape2d {
    Shape2d::Circle(Circle2d::try_new(0.5).unwrap())
}
fn cube() -> Shape2d {
    Shape2d::Box(Box2d::try_new(V::splat(0.5)).unwrap())
}
fn near(a: f32, b: f32) {
    assert!((a - b).abs() < 0.00005, "{a} != {b}")
}
fn direct(x: f32, y: f32, d: V) -> Option<ShapeCastHit2d> {
    cast_shape_2d(
        &ball(),
        at(V::X * x + V::Y * y),
        d,
        &cube(),
        T::default(),
        1.,
        MODE,
    )
}
#[test]
fn cast_status_and_witnesses() {
    let h = direct(-3., 0., V::X * 4.).unwrap();
    assert_eq!(h.status, ShapeCastStatus2d::Hit);
    near(h.fraction, 0.5);
    assert_eq!(h.contact_normal, -V::X);
    near(h.witness_target.x, -0.5);
    near(h.witness_query.x, -0.5);
    assert!(direct(-3., 1.002, V::X * 6.).is_none());
    assert!(direct(-3., 0., -V::X).is_none());
    assert!(direct(-3., 0., V::ZERO).is_none());
    let deep = direct(-0.6, 0., V::X).unwrap();
    let light = direct(-0.9, 0., V::X).unwrap();
    assert_eq!(deep.status, ShapeCastStatus2d::InitialOverlap);
    assert!(cmp_cast_hit_2d(&deep, &light).is_lt());
    near(deep.separation, -0.4);
    assert_eq!(
        direct(-1., 0., -V::X).unwrap().status,
        ShapeCastStatus2d::Separating
    );
    assert_eq!(
        direct(-1., 0., V::ZERO).unwrap().status,
        ShapeCastStatus2d::ZeroMotion
    );
    assert!(overlap_shape_2d(
        &cube(),
        T::default(),
        &ball(),
        at(V::Y * 0.9),
        MODE
    ));
    let m = collide_shape_2d(&cube(), T::default(), &ball(), at(V::Y * 1.01), 0.02, MODE);
    near(m.points()[0].separation, 0.01);
    assert!(
        cast_shape_2d(
            &ball(),
            at(-V::X * 3.),
            V::X * 4.,
            &cube(),
            T::default(),
            0.49,
            MODE
        )
        .is_none()
    );
    assert!(direct(0., 0., V::splat(f32::NAN)).is_none());
}
#[test]
fn rotation_corner_and_simd_agreement() {
    let rod = Shape2d::Box(Box2d::try_new(V::splat(0.08) + V::X * 1.92).unwrap());
    let target = at(V::Y * 1.4 + V::X * 1.4);
    let run = |mode, iterations| {
        cast_shape_nonlinear_2d(
            &rod,
            T::default(),
            V::ZERO,
            core::f32::consts::FRAC_PI_2,
            &cube(),
            target,
            1.,
            iterations,
            mode,
        )
        .unwrap()
    };
    let h = run(MODE, 80);
    assert_eq!(h.status, ShapeCastStatus2d::Hit, "{h:?}");
    assert!(h.fraction > 0.2 && h.fraction < 0.5);
    assert_eq!(run(MODE, 1).status, ShapeCastStatus2d::IterationCap);
    let linear = |mode| {
        cast_shape_2d(
            &ball(),
            at(V::X * 3.),
            -V::X * 4.,
            &rod,
            T::default(),
            1.,
            mode,
        )
        .unwrap()
    };
    let check = |mode| {
        assert_eq!(run(mode, 80), h);
        assert_eq!(linear(mode), linear(MODE));
        assert_eq!(run(mode, 80).fraction.to_bits(), h.fraction.to_bits());
    };
    check(M::Wide4);
    #[cfg(target_arch = "x86_64")]
    check(M::Avx2);
}
#[test]
fn projections_and_signed_scaling() {
    let p = project_point_2d(&cube(), T::default(), V::X * 0.3, MODE);
    assert!(p.inside);
    near(p.distance, 0.2);
    assert_eq!(p.normal, V::X);
    assert_eq!(p.point, V::X * 0.5);
    let s = ScaledShape2d::try_new(cube(), -V::X * 3. + V::splat(1.)).unwrap();
    assert!(s.is_mirrored());
    assert!(!s.is_uniform());
    near(s.mass_properties(1.).mass, 2.);
    near(s.world_aabb(T::default()).max.x, 1.);
    let ray = Ray2d {
        origin: V::X * 3.,
        dir: -V::X,
        max_t: 5.,
    };
    let r = s.raycast(T::default(), ray).unwrap();
    near(r.t, 2.);
    assert_eq!(r.normal, V::X);
    let h = s
        .cast(
            &ball(),
            at(ray.origin),
            ray.dir * 3.,
            T::default(),
            1.,
            MODE,
        )
        .unwrap();
    near(h.fraction, 0.5);
    assert_eq!(h.contact_normal, V::X);
    let m = s.collide(&ball(), at(V::X * 1.4), T::default(), 0., MODE);
    assert_eq!(m.normal, -V::X);
    assert!(
        !ScaledShape2d::try_new(cube(), V::splat(1.) - V::X * 2. - V::Y * 2.)
            .unwrap()
            .is_mirrored()
    );
    assert!(
        ScaledShape2d::try_new(ball(), -V::splat(2.))
            .unwrap()
            .is_uniform()
    );
    for (s, e) in [
        (V::ZERO, PhysicsError::InvalidParameter),
        (V::splat(1e-5), PhysicsError::InvalidParameter),
        (V::splat(0.001), PhysicsError::DegenerateShape),
        (V::splat(f32::NAN), PhysicsError::NonFinite),
        (V::splat(1.) + V::X, PhysicsError::InvalidParameter),
    ] {
        assert_eq!(ScaledShape2d::try_new(ball(), s).unwrap_err(), e)
    }
}
#[test]
fn plane_active_sets() {
    let wall = ConstraintPlane2d::fixed;
    let cap = V::splat(10.);
    let v = -V::X - V::Y;
    assert_eq!(solve_planes_2d(&[wall(V::Y)], v, cap), v + V::Y);
    assert_eq!(solve_planes_2d(&[wall(V::X), wall(V::Y)], v, cap), V::ZERO);
    assert_eq!(
        solve_planes_2d(&[wall(V::X), wall(-V::X)], v, cap),
        v + V::X
    );

    let floor = ConstraintPlane2d {
        normal: V::Y,
        offset: 0.75,
    };
    assert_eq!(
        solve_planes_2d(&[floor, wall(V::Y - V::X)], V::X, V::splat(0.8)),
        V::Y * 0.75 + V::X * 0.75
    );
}
#[test]
fn moving_collector_retains_steps_and_distinct_layers() {
    let cast = |x: f32, y: f32| {
        cast_shape_2d(
            &ball(),
            at(V::Y * 2.),
            -V::Y * 3.,
            &cube(),
            at(V::X * x + V::Y * y),
            1.,
            MODE,
        )
        .unwrap()
    };
    let face = cast(-0.4, 0.);
    let edge = cast(0.6, 0.);
    let step = cast(0.6, 0.2);
    let mut c = InternalEdgeRemovingCollector2d::new();
    c.add_edge(edge, 1, 1);
    c.add_edge(step, 1, 1);
    c.add_face(face, 1, 1);
    let mut out = vec![];
    c.flush(0.5, &mut out);
    assert_eq!(out, [step, face]);
    c.add_face(face, 1, 1);
    c.add_edge(edge, 2, 1);
    c.add_edge(edge, 1, 2);
    c.flush(0.5, &mut out);
    assert_eq!(out.len(), 3);
    c.flush(0.5, &mut out);
    assert!(out.is_empty());
}

#[test]
fn chain_ghost_and_mirror_orientation() {
    let chain =
        Shape2d::ChainSegment(ChainSegment2d::try_new(-V::X, V::ZERO, V::X, V::X * 2.).unwrap());
    for s in [
        V::new(1., 1.),
        V::new(-1., 2.),
        V::new(1., -1.),
        V::splat(-1.),
    ] {
        let scaled = ScaledShape2d::try_new(chain.clone(), s).unwrap();
        let n = if s.y < 0. { -V::Y } else { V::Y };
        let q = V::X * s.x * 0.5;
        let Shape2d::ChainSegment(c) = scaled.shape() else {
            panic!()
        };
        assert_eq!(c.outward_normal(), n);
        assert!((c.a - c.ghost1).dot(c.b - c.a) > 0.);
        let r = Ray2d {
            origin: q + n * 2.,
            dir: -n,
            max_t: 4.,
        };
        assert_eq!(scaled.raycast(T::default(), r).unwrap().normal, n);
        assert!(
            scaled
                .cast(&ball(), at(q - n * 2.), n * 3., T::default(), 1., MODE)
                .is_none()
        );
        // Only the owning edge should report each cast, including exact seams.
        for x in [-0.01, 0., 0.5, 0.99, 1., 1.01] {
            let mut hits = [-1., 0., 1.].into_iter().filter_map(|offset| {
                scaled.cast(
                    &ball(),
                    at(n * 2. + V::X * (x * s.x)),
                    -n * 3.,
                    at(V::X * (offset * s.x)),
                    1.,
                    MODE,
                )
            });
            let h = hits.next().unwrap();
            assert!(hits.next().is_none());
            assert_eq!(h.contact_normal, n);
            assert_eq!(h.surface_normal, n);
            near(h.fraction, 0.5);
        }
    }
}
#[test]
fn mirrored_polygon_and_segment_targets() {
    let poly = Shape2d::Polygon(Box2d::try_new(V::splat(0.5)).unwrap().to_polygon());
    let p = ScaledShape2d::try_new(poly.clone(), V::new(-2., 1.)).unwrap();
    near(p.mass_properties(1.).mass, 2.);
    p.shape().validate().unwrap();
    let segment = Shape2d::Segment(Segment2d::try_new(-V::X, V::X).unwrap());
    for a in [
        cube(),
        poly,
        ball(),
        Shape2d::Capsule(Capsule2d::try_vertical(0.2, 0.3).unwrap()),
    ] {
        let h = cast_shape_2d(
            &a,
            at(V::Y * 2.),
            -V::Y * 3.,
            &segment,
            T::default(),
            1.,
            MODE,
        )
        .unwrap();
        near(h.fraction, 0.5);
        assert_eq!(h.contact_normal, V::Y);
        assert!(!h.back_face)
    }
}
#[test]
fn oblique_sphere_box_matches_rounded_boundary() {
    for i in 0..100 {
        let y = 0.5 + i as f32 * 0.005;
        let h = direct(-3., y, V::X * 6.).unwrap();
        assert_eq!(h.status, ShapeCastStatus2d::Hit, "{i} {h:?}");
        let dx = baryx_foundation::math::sqrt_f32(0.25 - (y - 0.5) * (y - 0.5));
        near(h.fraction, (2.5 - dx) / 6.);
    }
}

#[test]
fn far_origin_preserves_fraction_and_manifold_witnesses() {
    let cast = |origin: V| {
        cast_shape_2d(
            &ball(),
            at(origin + V::X * 3.),
            -V::X * 3.,
            &cube(),
            at(origin),
            1.,
            MODE,
        )
        .unwrap()
    };
    let far = V::splat(100_000.);
    let h = cast(far);
    assert_eq!(cast(V::ZERO).fraction.to_bits(), h.fraction.to_bits());
    let ta = at(V::Y * 0.95);
    let tb = T::default();
    let m = collide_shape_2d(&ball(), ta, &cube(), tb, 0., MODE);
    let sample = ShapeCastHit2d::from_manifold(&m, 0, ta, tb, 9).unwrap();
    assert_eq!(sample.contact_normal, V::Y);
    near(sample.witness_query.y, 0.45);
    near(sample.witness_target.y, 0.5);
    near(sample.separation, -0.05);
    assert_eq!(sample.subshape, 9);
    assert!(ShapeCastHit2d::from_manifold(&m, usize::MAX, ta, tb, 9).is_none());
}

#[path = "open_world/audit.rs"]
mod audit;

#[test]
fn shared_scaled_variants_match_explicit_reflections() {
    let original = Box2d::try_new(V::new(1., 0.25)).unwrap().to_polygon();
    let mut reflected = original;
    for v in &mut reflected.vertices[..4] {
        v.x = -v.x;
    }
    reflected.vertices[1..4].reverse();
    for i in 0..4 {
        let d = reflected.vertices[(i + 1) % 4] - reflected.vertices[i];
        reflected.normals[i] = V::new(d.y, -d.x).normalize_or_zero();
    }
    let segment = |a, b| Shape2d::Segment(Segment2d::try_new(a, b).unwrap());
    for (src, explicit) in [
        (Shape2d::Polygon(original), Shape2d::Polygon(reflected)),
        (segment(-V::X, V::X * 2.), segment(-V::X * 2., V::X)),
    ] {
        let s = Shape2d::Scaled(ScaledShape2d::try_new(src, V::new(-1., 1.)).unwrap().into());
        let nested = ScaledShape2d::try_new(s.clone(), V::splat(2.)).unwrap();
        assert_eq!(nested.scale(), V::new(-2., 2.));
        let direct = ScaledShape2d::try_new(explicit.clone(), V::splat(2.)).unwrap();
        assert_eq!(nested.shape(), direct.shape());
        let t = T::default();
        let q = at(V::Y * 0.3);
        let r = Ray2d {
            origin: V::Y * 3.,
            dir: -V::Y,
            max_t: 5.,
        };
        assert_eq!(s.world_aabb(t), explicit.world_aabb(t));
        assert_eq!(s.mass_properties(1.), explicit.mass_properties(1.));
        let sample = |b: &Shape2d| {
            (
                raycast_shape_2d(b, t, r).unwrap(),
                collide_shapes_2d(&ball(), q, b, t, 0.),
                cast_shape_2d(&ball(), at(r.origin), r.dir * 4., b, t, 1., MODE).unwrap(),
                project_point_2d(b, t, r.origin, MODE),
            )
        };
        assert_eq!(sample(&s), sample(&explicit));
        assert!(overlap_shape_2d(&ball(), q, &s, t, MODE));
    }
}

#[test]
fn concave_chain_circle_does_not_invent_penetration() {
    for mirror in [false, true] {
        for scale in [1., 1.75] {
            let corner = V::new(1., 3.0_f32.sqrt()) * scale;
            let end = V::X * (2. * scale);
            let segment = Shape2d::ChainSegment(ChainSegment2d {
                ghost1: if mirror { -end } else { corner },
                a: V::ZERO,
                b: end,
                ghost2: if mirror { corner } else { end * 2. },
            });
            let x = if mirror { 2.51 } else { -0.51 };
            let disk = Shape2d::Circle(Circle2d::try_new(0.5 * scale).unwrap());
            let m = collide_shapes_2d(
                &segment,
                T::default(),
                &disk,
                at(V::new(x, 0.05) * scale),
                0.02 * scale,
            );
            assert_eq!(m.point_count, 0);
        }
    }
}
#[test]
fn translation_enters_chain_from_ghost_region() {
    for ghost1 in [-V::X, V::Y * 2.] {
        let segment = Shape2d::ChainSegment(ChainSegment2d {
            ghost1,
            a: V::ZERO,
            b: V::X * 2.,
            ghost2: V::X * 4.,
        });
        let cast = |y| {
            cast_shape_2d(
                &ball(),
                at(V::new(-0.6, y)),
                V::X * 1.6,
                &segment,
                T::default(),
                1.,
                MODE,
            )
        };
        let h = cast(0.4).unwrap();
        assert_eq!(h.status, ShapeCastStatus2d::Hit);
        near(h.fraction, 0.375);
        assert!(cast(-0.4).is_none());
    }
}

#[test]
fn plane_projection_retracts_redundant_pushes_and_clips_caps() {
    let wall = ConstraintPlane2d::fixed;
    let cap = V::splat(100.);
    let input = V::new(-3., -1.);
    assert_eq!(solve_planes_2d(&[wall(V::X * 3.)], input, cap), -V::Y);
    // The first diagonal pushes y positive. Its entire impulse must retract
    // once the moving wall alone determines the closest velocity.
    let moving = ConstraintPlane2d {
        normal: V::X,
        offset: 2.,
    };
    for n in [3, 64] {
        let mut planes = [wall(V::ONE); 64];
        planes[n - 1] = moving;
        assert_eq!(solve_planes_2d(&planes[..n], input, cap), V::new(2., -1.));
    }
    assert_eq!(
        solve_planes_2d(&[], input, V::new(2., 0.25)),
        V::new(-2., -0.25)
    );
    assert_eq!(
        solve_planes_2d(&[wall(V::Y - V::X)], V::X * 10., V::new(6., 2.)),
        V::splat(2.)
    );
    assert_eq!(solve_planes_2d(&[moving, wall(-V::X)], input, cap), V::ZERO);
    assert_eq!(solve_planes_2d(&[moving], input, V::ONE), V::ZERO);
}

#[test]
fn plane_projection_handles_acute_obtuse_and_streamed_walls() {
    let wall = ConstraintPlane2d::fixed;
    let cap = V::splat(20.);
    let corner = V::new(2., 3.);
    for n in [V::new(-3., 1.), V::ONE] {
        let active = [V::X, n].map(|normal| ConstraintPlane2d {
            normal,
            offset: normal.dot(corner),
        });
        let input = corner - V::X * 4. - n;
        assert_eq!(solve_planes_2d(&active, input, cap), corner);
    }
    let mut planes = [wall(V::X); 128];
    planes[127] = ConstraintPlane2d {
        normal: V::Y,
        offset: 3.,
    };
    assert_eq!(solve_planes_2d(&planes, -V::ONE, cap), V::Y * 3.);
    for invalid in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
        let bad = V::new(invalid, 0.);
        assert_eq!(solve_planes_2d(&[], bad, cap), V::ZERO);
        assert_eq!(solve_planes_2d(&[], V::ONE, bad), V::ZERO);
        for plane in [
            wall(bad),
            ConstraintPlane2d {
                normal: V::Y,
                offset: invalid,
            },
            ConstraintPlane2d {
                normal: V::ZERO,
                offset: 1.,
            },
        ] {
            assert_eq!(solve_planes_2d(&[plane], V::ONE, cap), V::ZERO);
        }
    }
}

#[test]
fn crowded_plane_corners_recover_known_projections() {
    // Construct a feasible vertex with input displacement in the negative
    // normal cone. The KKT conditions give the exact answer without a solver.
    let mut seed = 4321_u32;
    let mut random = || {
        seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
        ((seed >> 16) % 21) as f32 - 10.
    };
    for _ in 0..2048 {
        let target = V::new(random(), random());
        let mut rows = [ConstraintPlane2d::fixed(V::X); 12];
        for (i, p) in rows.iter_mut().enumerate() {
            p.normal = V::new(random(), random());
            p.offset = p.normal.dot(target) - if i < 2 { 0. } else { random().abs() };
        }
        let v0 = target - rows[0].normal * random().abs() - rows[1].normal * random().abs();
        rows.rotate_left(random().abs() as usize);
        let got = solve_planes_2d(&rows, v0, V::splat(1000.));
        assert!(
            (got - target).length() < 0.0001,
            "{v0:?} -> {got:?}, expected {target:?}"
        );
        assert!(rows.iter().all(|p| p.normal.dot(got) >= p.offset));
    }
}
