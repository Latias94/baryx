//! Solver and joint containment and rollback contracts.
use baryx_2d::*;
use foundation::math::{max_f32, min_f32};

fn solid(half: Vec2) -> ShapeDesc2d {
    ShapeDesc2d::new(Shape2d::Box(Box2d::try_new(half).unwrap()))
}

#[test]
fn rotating_tumbler_contains_packed_boxes() {
    let mut w = World2d::try_with_config(
        -Vec2::Y * 9.81,
        SolverConfig {
            substeps: 1,
            ..Default::default()
        },
    )
    .unwrap();
    let mut wall = BodyDesc2d::kinematic_at(Vec2::ZERO);
    wall.angular_velocity = 8.;
    let rotor = w.create_body(wall).unwrap();
    let side = 1.815;
    for axis in [Vec2::X, Vec2::Y] {
        for sign in [-1., 1.] {
            let mut s = solid(Vec2::splat(side) - axis * (side - 0.25));
            s.local_transform.p = axis * (sign * (side + 0.25));
            w.attach_shape(rotor, s).unwrap();
        }
    }
    let half = 0.3;
    let mut bodies = Vec::new();
    for y in 0..6 {
        for x in 0..6 {
            let id = w
                .create_body(BodyDesc2d::dynamic_at(
                    Vec2::new(x as f32 - 2.5, y as f32 - 2.5) * 0.603,
                ))
                .unwrap();
            w.attach_shape(id, solid(Vec2::splat(half))).unwrap();
            bodies.push(id);
        }
    }
    let mut peak = 0.0_f32;
    for tick in 0..60 {
        w.step(1. / 60.).unwrap();
        let frame = w.body_transform(rotor).unwrap();
        for &id in &bodies {
            let p = w.body_transform(id).unwrap();
            let c = frame.q.inv_rotate(p.p - frame.p).abs();
            let q = frame.q.inv_mul(p.q);
            let edge = max_f32(c.x, c.y) + half * (q.cos.abs() + q.sin.abs());
            assert!(
                edge.is_finite() && max_f32(c.x, c.y) < side,
                "escape at {tick}"
            );
            peak = max_f32(peak, edge - side);
        }
    }
    println!("peak wall depth {peak} m");
    assert!(peak <= 0.025, "wall penetration {peak} m");
}

#[test]
fn spinning_boxes_switch_support_corners_above_floor() {
    let mut min_y = f32::INFINITY;
    let half = Vec2::new(0.42, 0.085);
    for spin in [-68.0_f32, -34., 34., 68.] {
        for (angle, gap) in [(0.12, 0.), (0.25, 0.), (0.5, 0.001)] {
            let mut w = World2d::try_with_config(
                -Vec2::Y * 9.81,
                SolverConfig {
                    substeps: 1,
                    ..Default::default()
                },
            )
            .unwrap();
            let floor = w
                .create_body(BodyDesc2d::static_at(-Vec2::Y * 0.25))
                .unwrap();
            w.attach_shape(floor, solid(Vec2::new(8., 0.25))).unwrap();
            let rotation = Rot2::from_radians(-spin.signum() * angle);
            let height = half.y * rotation.cos.abs() + half.x * rotation.sin.abs();
            let mut d = BodyDesc2d::dynamic_at(Vec2::Y * (height + gap));
            d.rotation = rotation;
            d.angular_velocity = spin;
            d.linear_velocity = -Vec2::Y * 15.;
            let id = w.create_body(d).unwrap();
            w.attach_shape(id, solid(half)).unwrap();
            for _ in 0..30 {
                w.step(1. / 60.).unwrap();
                let pose = w.body_transform(id).unwrap();
                let low = pose.p.y - half.x * pose.q.sin.abs() - half.y * pose.q.cos.abs();
                assert!(low.is_finite());
                min_y = min_f32(min_y, low);
            }
        }
    }
    println!("minimum corner height {min_y} m");
    assert!(min_y >= -0.015, "lowest corner {min_y} m");
}

#[test]
fn ownership_mass_layers_and_sleep_round_trip() {
    let mut w = World2d::new();
    let a = w.create_body(BodyDesc2d::dynamic_at(Vec2::ZERO)).unwrap();
    let b = w.create_body(BodyDesc2d::dynamic_at(Vec2::X * 3.)).unwrap();
    let shape = w.attach_shape(a, solid(Vec2::splat(0.25))).unwrap();
    w.set_body_mass_properties(a, 7., Vec2::ZERO, 2.).unwrap();
    w.set_shape_filter(shape, CollisionFilter::new(1, 3))
        .unwrap();
    w.replace_shape(shape, solid(Vec2::splat(0.5))).unwrap();
    let q = w.sync_queries().unwrap();
    assert_eq!(q.shape_owner(shape), Some(a));
    assert_eq!(
        q.inverse_mass_at_point(a, Vec2::ZERO, Vec2::X).unwrap(),
        1. / 7.
    );
    w.ignore_body_pair(a, b).unwrap();
    w.ignore_pair_in_layer(b, a, 4).unwrap();
    let mut bytes = Vec::new();
    w.encode_binary_state(&mut bytes).unwrap();
    let mut other = World2d::new();
    other.decode_binary_state(&bytes).unwrap();
    other.unignore_pair_in_layer(a, b, 4).unwrap();
    assert!(other.is_body_pair_ignored(b, a));
    other.remove_ignored_body_pair(a, b).unwrap();
    assert!(!other.is_body_pair_ignored(a, b));
    for sleeping in [true, false] {
        other
            .reconcile_body_state_with_sleep(
                a,
                other.body_transform(a).unwrap(),
                Vec2::ZERO,
                0.,
                Default::default(),
                Some(sleeping),
            )
            .unwrap();
        assert_eq!(other.is_body_awake(a), Some(!sleeping));
    }
    other.detach_shape(shape).unwrap();
    other.attach_shape(b, solid(Vec2::splat(0.2))).unwrap();
    assert_eq!(other.sync_queries().unwrap().shape_owner(shape), None);
}

#[test]
fn tumbler_rolls_past_eighty_percent_moving_and_matches_scalar_simd_and_workers() {
    const DT: f32 = 1.0 / 60.0;
    const SIDE: f32 = 3.0;
    let build = |simd_mode: baryx_2d::foundation::simd::SimdMode| {
        let mut w = World2d::try_with_config(
            -Vec2::Y * 9.81,
            SolverConfig {
                simd_mode,
                ..Default::default()
            },
        )
        .unwrap();
        let rotor = w.create_body(BodyDesc2d::kinematic_at(Vec2::ZERO)).unwrap();
        for axis in [Vec2::X, Vec2::Y] {
            for sign in [-1.0_f32, 1.0] {
                let mut s = solid(Vec2::splat(SIDE) - axis * (SIDE - 0.25));
                s.local_transform.p = axis * (sign * (SIDE + 0.25));
                w.attach_shape(rotor, s).unwrap();
            }
        }
        let mut bodies = Vec::new();
        for i in 0..144 {
            let x = ((i % 12) as f32 - 5.5) * 0.42;
            let y = ((i / 12) as f32 - 5.5) * 0.42;
            let id = w
                .create_body(BodyDesc2d::dynamic_at(Vec2::new(x, y)))
                .unwrap();
            let shape = match i % 4 {
                0 | 1 => solid(Vec2::splat(0.15)),
                2 => ShapeDesc2d::new(Shape2d::Circle(Circle2d::try_new(0.15).unwrap())),
                _ => ShapeDesc2d::new(Shape2d::Capsule(
                    Capsule2d::try_vertical(0.075, 0.075).unwrap(),
                )),
            };
            w.attach_shape(id, shape).unwrap();
            bodies.push((id, i % 4));
        }
        (w, rotor, bodies)
    };

    // 1. Stability & rolling check over 180 ticks (90 deg at 30 deg/s, matching 2D-Tumbler-1k).
    let (mut w, rotor, bodies) = build(baryx_2d::foundation::simd::SimdMode::Auto);
    let mut prev_local: Vec<Vec2> = bodies
        .iter()
        .map(|&(id, _)| w.body_transform(id).unwrap().p)
        .collect();
    let mut prev_world = prev_local.clone();
    let mut local_travel = vec![0.0_f32; bodies.len()];
    let mut world_travel = vec![0.0_f32; bodies.len()];
    let mut peak = 0.0_f32;
    let ticks = 180u32;
    for tick in 1..=ticks {
        let angle = tick as f32 * (std::f32::consts::PI / 360.0);
        w.set_kinematic_target(rotor, Vec2::ZERO, Rot2::from_radians(angle))
            .unwrap();
        w.step(DT).unwrap();
        let frame = w.body_transform(rotor).unwrap();
        for (idx, &(id, kind)) in bodies.iter().enumerate() {
            let tf = w.body_transform(id).unwrap();
            let local = frame.q.inv_rotate(tf.p - frame.p);
            let rel_q = frame.q.inv_mul(tf.q);
            let (rx, ry) = match kind {
                0 | 1 => {
                    let e = 0.15 * (rel_q.cos.abs() + rel_q.sin.abs());
                    (e, e)
                }
                2 => (0.15, 0.15),
                _ => (
                    0.075 + 0.075 * rel_q.sin.abs(),
                    0.075 + 0.075 * rel_q.cos.abs(),
                ),
            };
            assert!(
                local.is_finite() && max_f32(local.x.abs(), local.y.abs()) < SIDE,
                "body {idx} escaped at tick {tick}: {local:?}"
            );
            peak = max_f32(peak, max_f32(local.x.abs() + rx, local.y.abs() + ry) - SIDE);
            local_travel[idx] += (local - prev_local[idx]).length();
            world_travel[idx] += (tf.p - prev_world[idx]).length();
            prev_local[idx] = local;
            prev_world[idx] = tf.p;
        }
    }
    let moving = local_travel
        .iter()
        .zip(&world_travel)
        .filter(|&(&lt, &wt)| min_f32(lt, wt) > 0.5)
        .count();
    let moving_fraction = moving as f32 / bodies.len() as f32;
    assert!(peak <= 0.025, "tumbler peak wall depth {peak} m > 25 mm");
    assert!(
        moving_fraction >= 0.80,
        "tumbler moving_fraction {moving_fraction:.3} < 0.80"
    );

    // 2. Bit-exact determinism across Scalar4 / Wide4 / Auto and 1T vs 8T.
    let run_digest = |simd_mode, scheduler: &dyn TaskScheduler| {
        let (mut w, rotor, _) = build(simd_mode);
        for tick in 1..=20 {
            let angle = tick as f32 * (std::f32::consts::PI / 360.0);
            w.set_kinematic_target(rotor, Vec2::ZERO, Rot2::from_radians(angle))
                .unwrap();
            w.step_with_scheduler(DT, scheduler).unwrap();
        }
        w.state_digest(DigestMode::ExactInternal).unwrap()
    };
    let baseline = run_digest(
        baryx_2d::foundation::simd::SimdMode::Scalar4,
        &InlineScheduler,
    );
    assert_eq!(
        baseline,
        run_digest(
            baryx_2d::foundation::simd::SimdMode::Wide4,
            &InlineScheduler
        )
    );
    assert_eq!(
        baseline,
        run_digest(baryx_2d::foundation::simd::SimdMode::Auto, &InlineScheduler)
    );
    #[cfg(feature = "std")]
    {
        let pool = baryx_2d::core::scheduler::ResidentThreadPool::new(8);
        assert_eq!(
            baseline,
            run_digest(baryx_2d::foundation::simd::SimdMode::Scalar4, &pool)
        );
        assert_eq!(
            baseline,
            run_digest(baryx_2d::foundation::simd::SimdMode::Auto, &pool)
        );
    }
}

#[test]
fn rain_churn_static_ccd_is_bit_exact_across_simd_and_workers() {
    const DT: f32 = 1.0 / 60.0;
    let run = |simd_mode, scheduler: &dyn TaskScheduler| {
        let mut w = World2d::try_with_config(
            -Vec2::Y * 9.81,
            SolverConfig {
                simd_mode,
                ..Default::default()
            },
        )
        .unwrap();
        let floor = w
            .create_body(BodyDesc2d::static_at(Vec2::new(0.0, -0.05)))
            .unwrap();
        w.attach_shape(floor, solid(Vec2::new(64.0, 0.05))).unwrap();
        let mut ring = Vec::new();
        for i in 0..128 {
            let x = ((i % 16) as f32 - 7.5) * 0.7;
            let y = 0.35 + (i / 16) as f32 * 0.55;
            let b = w
                .create_body(BodyDesc2d {
                    linear_velocity: -Vec2::Y * 10.0,
                    ..BodyDesc2d::dynamic_at(Vec2::new(x, y))
                })
                .unwrap();
            w.attach_shape(b, solid(Vec2::splat(0.2))).unwrap();
            ring.push(b);
        }
        for tick in 1..=30 {
            if tick % 10 == 0 {
                let first = ((tick / 10 - 1) % 8) * 16;
                for slot in &mut ring[first..first + 16] {
                    w.destroy_body(*slot).unwrap();
                }
                for (k, slot) in ring[first..first + 16].iter_mut().enumerate() {
                    let x = (k as f32 - 7.5) * 0.7;
                    let b = w
                        .create_body(BodyDesc2d {
                            linear_velocity: -Vec2::Y * 12.0,
                            ..BodyDesc2d::dynamic_at(Vec2::new(x, 6.0))
                        })
                        .unwrap();
                    w.attach_shape(b, solid(Vec2::splat(0.2))).unwrap();
                    *slot = b;
                }
            }
            w.step_with_scheduler(DT, scheduler).unwrap();
            for &b in &ring {
                assert!(
                    w.body_transform(b).unwrap().p.y > 0.05,
                    "rain body tunneled at tick {tick}"
                );
            }
        }
        w.state_digest(DigestMode::ExactInternal).unwrap()
    };
    let baseline = run(
        baryx_2d::foundation::simd::SimdMode::Scalar4,
        &InlineScheduler,
    );
    assert_eq!(
        baseline,
        run(baryx_2d::foundation::simd::SimdMode::Auto, &InlineScheduler)
    );
    #[cfg(feature = "std")]
    {
        let pool = baryx_2d::core::scheduler::ResidentThreadPool::new(8);
        assert_eq!(
            baseline,
            run(baryx_2d::foundation::simd::SimdMode::Auto, &pool)
        );
    }
}
