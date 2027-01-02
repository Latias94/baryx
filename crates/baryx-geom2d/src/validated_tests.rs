use super::*;
use baryx_foundation::math::{Rot2, Vec2};
fn shapes() -> alloc::vec::Vec<Shape2d> {
    let rect = Box2d::try_new(Vec2::splat(0.5)).unwrap();
    let mut shapes = alloc::vec![
        Shape2d::Box(rect),
        Shape2d::Polygon(rect.to_polygon()),
        Shape2d::Circle(Circle2d::try_new(0.45).unwrap()),
        Shape2d::Segment(Segment2d::try_new(-Vec2::X, Vec2::X).unwrap()),
        Shape2d::Capsule(Capsule2d {
            a: -Vec2::X,
            b: Vec2::X,
            radius: 0.2
        }),
        Shape2d::ChainSegment(
            ChainSegment2d::try_new(-Vec2::X * 2., -Vec2::X, Vec2::X, Vec2::X * 2.).unwrap()
        ),
    ];
    for n in 3..=8 {
        let ring: [Vec2; 8] = core::array::from_fn(|i| {
            Rot2::from_radians(core::f32::consts::TAU * i as f32 / n as f32).rotate(Vec2::X * 0.5)
        });
        for r in [0., 0.025] {
            let p = ConvexPolygon2d::try_from_points(&ring[..n], r).unwrap();
            assert_eq!(p.count as usize, n);
            shapes.push(Shape2d::Polygon(p));
        }
    }
    shapes.push(Shape2d::Scaled(alloc::sync::Arc::new(
        ScaledShape2d::try_new(shapes[1].clone(), Vec2::new(-1.5, 0.8)).unwrap(),
    )));
    shapes
}
fn words(m: Manifold2d) -> [u32; 19] {
    let mut bits = [0; 19];
    bits[..3].copy_from_slice(&[
        m.normal.x.to_bits(),
        m.normal.y.to_bits(),
        m.point_count as u32,
    ]);
    for (dst, p) in bits[3..].as_chunks_mut::<8>().0.iter_mut().zip(m.points()) {
        dst.copy_from_slice(&[
            p.point.x.to_bits(),
            p.point.y.to_bits(),
            p.local_anchor_a.x.to_bits(),
            p.local_anchor_a.y.to_bits(),
            p.local_anchor_b.x.to_bits(),
            p.local_anchor_b.y.to_bits(),
            p.separation.to_bits(),
            p.feature_id.0 as u32,
        ]);
    }
    bits
}
#[test]
fn validated_geometry_matches_checked_and_df48c09() {
    let shapes: alloc::vec::Vec<_> = shapes()
        .into_iter()
        .map(|s| ValidatedShape2d::try_new(s).unwrap())
        .collect();
    let mut signature = 0xcbf29ce484222325u64;
    for a in &shapes {
        for (p, delta, angle, margin) in [
            (Vec2::ZERO, Vec2::X, 0., 0.),
            (Vec2::ZERO, Vec2::new(f32::EPSILON, 1.), 0., 0.02),
            (Vec2::ZERO, Vec2::splat(1.01), 0., 0.02),
            (Vec2::new(-1.75, 2.5), Vec2::new(0.82, 0.31), 0.321, 0.02),
            (Vec2::new(32768., -8192.), Vec2::new(0.7, -0.4), -0.732, 0.),
            (Vec2::X, Vec2::Y * 2., 1.1, 0.05),
        ] {
            let ta = Transform2 {
                p,
                q: Rot2::from_radians(angle),
            };
            let tb = Transform2 {
                p: p + delta,
                q: Rot2::from_radians(-angle * 0.7),
            };
            let bounds = a.compute_aabb(ta);
            let fast = compute_validated_aabb_2d(a, ta);
            let bits = |v: Vec2| [v.x.to_bits(), v.y.to_bits()];
            assert_eq!(
                [bits(bounds.min), bits(bounds.max)],
                [bits(fast.min), bits(fast.max)]
            );
            for v in [bounds.min.x, bounds.min.y, bounds.max.x, bounds.max.y] {
                signature = (signature ^ v.to_bits() as u64).wrapping_mul(0x100000001b3);
            }
            for b in &shapes {
                let expected = words(collide_shapes_2d(a, ta, b, tb, margin));
                assert_eq!(
                    expected,
                    words(collide_validated_shapes_2d(a, ta, b, tb, margin))
                );
                if let (Some(ra), Some(rb)) =
                    (prepare_polygon_2d(a, ta.q), prepare_polygon_2d(b, tb.q))
                {
                    assert_eq!(
                        expected,
                        words(collide_prepared_shapes_2d(&ra, ta.p, &rb, tb.p, margin))
                    );
                }
                for v in expected {
                    signature = (signature ^ v as u64).wrapping_mul(0x100000001b3);
                }
            }
        }
    }
    // Frozen signature across all validated 2D primitive pairs (world-space direct-min SAT + O(1) speculative fallback).
    assert_eq!(signature, 10292328188085207978);
}

#[test]
fn validated_dispatch_still_checks_pose_and_margin() {
    let valid = Transform2::IDENTITY;
    let invalid = Transform2 {
        p: Vec2::new(f32::NAN, 0.),
        ..valid
    };
    for shape in shapes() {
        let shape = ValidatedShape2d::try_new(shape).unwrap();
        assert_eq!(
            compute_validated_aabb_2d(&shape, invalid),
            baryx_foundation::math::Aabb2::EMPTY
        );
        for (a, b, d) in [
            (invalid, valid, 0.),
            (valid, invalid, 0.),
            (valid, valid, -1.),
            (valid, valid, f32::NAN),
        ] {
            assert_eq!(
                collide_validated_shapes_2d(&shape, a, &shape, b, d),
                Manifold2d::default()
            );
        }
    }
}

#[test]
fn rejects_repeated_boundary_and_forged_normals() {
    let square = Box2d::try_new(Vec2::splat(1.)).unwrap().to_polygon();
    let mut twice = square;
    twice.count = 8;
    twice.vertices.copy_within(..4, 4);
    twice.normals.copy_within(..4, 4);
    let mut crossed = square;
    crossed.vertices.swap(1, 2);
    for i in 0..4 {
        crossed.normals[i] =
            crate::shape::baked_edge_normal(crossed.vertices[i], crossed.vertices[(i + 1) % 4]);
    }
    assert!(crossed.validate().is_err());
    let mut inflated = square;
    inflated.normals[1] = Vec2::new(1.009, 0.);
    let mut missing = square;
    missing.normals[1] = Vec2::ZERO;
    let mut overflow = square;
    overflow.count = 9;
    for bad in [twice, inflated, missing, overflow] {
        assert!(bad.validate().is_err());
        assert!(ValidatedShape2d::try_new(Shape2d::Polygon(bad)).is_err());
    }
    let mut source = square;
    let checked = ValidatedShape2d::try_new(Shape2d::Polygon(source)).unwrap();
    source.count = 9;
    assert!(source.validate().is_err());
    let disk = ValidatedShape2d::try_new(Shape2d::Circle(Circle2d::try_new(1.).unwrap())).unwrap();
    let pose = Transform2 {
        p: Vec2::new(1.995, 0.),
        q: Rot2::IDENTITY,
    };
    let hit = collide_validated_shapes_2d(&checked, Transform2::IDENTITY, &disk, pose, 0.);
    assert_eq!(hit.point_count, 1);
    assert!((hit.points[0].separation + 0.005).abs() < 1e-6);
    assert!(prepare_polygon_2d(&checked, Rot2 { cos: 0., sin: 0. }).is_none());
}

#[test]
fn signed_zero_bounds_match_on_every_axis() {
    for mask in 0..256 {
        let z = |i: u32| if mask & (1 << i) != 0 { -0.0 } else { 0.0 };
        let mut p = Box2d::try_new(Vec2::splat(0.5)).unwrap().to_polygon();
        p.vertices[..4].copy_from_slice(&[
            Vec2::new(z(0), z(1)),
            Vec2::new(1., z(2)),
            Vec2::splat(1.),
            Vec2::new(z(3), 1.),
        ]);
        p.radius = z(4);
        let raw = Shape2d::Polygon(p);
        let proof = ValidatedShape2d::try_new(raw.clone()).unwrap();
        for (cos, sin) in [(1., z(7)), (-1., z(7)), (z(7), 1.), (z(7), -1.)] {
            let t = Transform2 {
                p: Vec2::new(z(5), z(6)),
                q: Rot2 { cos, sin },
            };
            let checked = raw.compute_aabb(t);
            let fast = compute_validated_aabb_2d(&proof, t);
            for (a, b) in [(checked.min, fast.min), (checked.max, fast.max)] {
                for (x, y) in [(a.x, b.x), (a.y, b.y)] {
                    assert_eq!(x.to_bits(), y.to_bits());
                    if x == 0. {
                        assert_eq!(x.to_bits(), 0);
                    }
                }
            }
        }
    }
}

#[test]
fn prepared_simd_matches_scalar_faces_and_clipping_bits() {
    use baryx_foundation::simd::{SimdLevel, SimdMode};
    let polys: alloc::vec::Vec<_> = shapes()
        .into_iter()
        .filter(|s| matches!(s, Shape2d::Polygon(p) if matches!(p.count,4|6|8)))
        .map(|s| ValidatedShape2d::try_new(s).unwrap())
        .collect();
    let pose = |x, y, angle| Transform2 {
        p: Vec2::new(x, y),
        q: Rot2::from_radians(angle),
    };
    let a = pose(-0., 0., -0.);
    for left in &polys {
        let ra = prepare_polygon_2d(left, a.q).unwrap();
        for right in &polys {
            for mode in [
                SimdMode::Scalar4,
                SimdMode::Wide4,
                #[cfg(target_arch = "x86_64")]
                SimdMode::Avx2,
            ] {
                let level = SimdLevel::resolve(mode);
                let mut hint = 0;
                // Parallel supports tie. A separation of 0.05 is the crossover
                // of equal A/B separations and the reference-face bias.
                for b in [
                    pose(1.2, 0., 0.),
                    pose(1., -0., 0.),
                    pose(1.0_f32.next_down(), 0., 0.),
                    pose(1.0_f32.next_up(), 0., 0.),
                    pose(1.05_f32.next_down(), 0., 0.),
                    pose(1.05, 0., 0.),
                    pose(1.05_f32.next_up(), 0., 0.),
                    pose(-0., 0., -0.),
                    pose(0.72, 0.4, 0.721),
                    pose(-0.13, -0.88, -0.142),
                    pose(0.8, 0.8, 1.3),
                ] {
                    let rb = prepare_polygon_2d(right, b.q).unwrap();
                    for margin in [0., 0.02, 0.0625] {
                        let oracle = words(collide_validated_shapes_2d(left, a, right, b, margin));
                        for h in [&mut hint, &mut 0, &mut 255] {
                            let got =
                                collide_prepared_cached_2d(&ra, a.p, &rb, b.p, margin, level, h);
                            assert_eq!(oracle, words(got), "{mode:?} {b:?} {margin}");
                            if got.point_count != 0 {
                                assert_eq!(*h, 0);
                            }
                        }
                    }
                }
            }
        }
    }
}

#[test]
fn cached_b_face_short_circuits_before_a_and_retests_strict_limit() {
    use baryx_foundation::simd::SimdLevel;
    let shape = ValidatedShape2d::try_new(Shape2d::Polygon(
        Box2d::try_new(Vec2::splat(0.5)).unwrap().to_polygon(),
    ))
    .unwrap();
    let p = prepare_polygon_2d(&shape, Rot2::IDENTITY).unwrap();
    let collide = |delta, hint: &mut u8| {
        collide_prepared_cached_2d(
            &p,
            Vec2::ZERO,
            &p,
            delta,
            0.03125,
            SimdLevel::detect(),
            hint,
        )
    };
    // Both A-right and B-left separate. Full SAT always returns A first,
    // so retaining B proves each warm query stopped before the full scan.
    let mut warm = 12;
    let mut hits = 0;
    for i in 0..64 {
        let delta = Vec2::new(1.03125_f32.next_up(), i as f32 / 128.);
        let mut cold = 0;
        assert_eq!(
            words(collide(delta, &mut cold)),
            words(collide(delta, &mut warm))
        );
        assert_eq!(cold, 2);
        hits += usize::from(warm == 12);
    }
    assert_eq!(hits, 64);
    assert_eq!(collide(Vec2::Y * 1.04, &mut warm).point_count, 0);
    assert_eq!(warm, 3);
    assert_eq!(collide(Vec2::Y * 1.03125, &mut warm).point_count, 2);
    assert_eq!(warm, 0);
}
