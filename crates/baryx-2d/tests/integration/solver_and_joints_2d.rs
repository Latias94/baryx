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
    w.replace_shape(shape, solid(Vec2::splat(0.5)).shape)
        .unwrap();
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
fn rain_free_fall_crosses_speculative_gap_at_tick_36() {
    let mut world = rain_world(SolverConfig::default());
    let id = rain_box(&mut world, 0., 1.95, 0.);
    for tick in 1..=60 {
        world.step(1. / 60.).unwrap();
        let bottom = world.body_transform(id).unwrap().p.y - 0.23;
        if tick == 35 {
            assert!((bottom - 0.03902).abs() < 0.0001, "bottom {bottom}");
        }
        assert!(bottom >= -0.025, "tick {tick}, bottom {bottom}");
    }
}

fn rain_world(config: SolverConfig) -> World2d {
    let mut world = World2d::try_with_config(-Vec2::Y * 9.81, config).unwrap();
    let floor = world
        .create_body(BodyDesc2d::static_at(-Vec2::Y * 0.5))
        .unwrap();
    world
        .attach_shape(floor, solid(Vec2::new(2048., 0.5)))
        .unwrap();
    world
}

fn rain_box(world: &mut World2d, x: f32, y: f32, vy: f32) -> BodyId {
    let mut desc = BodyDesc2d::dynamic_at(Vec2::new(x, y));
    desc.linear_velocity = Vec2::Y * vy;
    let id = world.create_body(desc).unwrap();
    let mut shape = solid(Vec2::splat(0.23));
    shape.density = 1. / (0.46 * 0.46);
    world.attach_shape(id, shape).unwrap();
    id
}

#[test]
fn rain_churn_contains_all_layers_through_warmup_and_timed_ticks() {
    // Four central columns of the benchmark, retaining all 32 replacement batches.
    let mut world = rain_world(SolverConfig {
        enable_sleeping: false,
        ..Default::default()
    });
    let xs = [-1.2, -0.4, 0.4, 1.2];
    let mut layers = Vec::new();
    for row in 0..32 {
        layers.push(xs.map(|x| rain_box(&mut world, x, 0.3 + 0.55 * row as f32, 0.)));
    }
    for tick in 1..=440 {
        if tick % 10 == 0 {
            let layer = &mut layers[(tick / 10 - 1) % 32];
            for id in *layer {
                world.destroy_body(id).unwrap();
            }
            *layer = xs.map(|x| rain_box(&mut world, x, 20., -3.));
        }
        world.step(1. / 60.).unwrap();
        for &id in layers.iter().flatten() {
            let pose = world.body_transform(id).unwrap();
            let bottom = pose.p.y - 0.23 * (pose.q.cos.abs() + pose.q.sin.abs());
            assert!(
                bottom >= -0.025 && pose.p.y <= 21.,
                "tick {tick}, bottom {bottom}, {pose:?}"
            );
        }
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

#[test]
fn filtered_out_kinematic_matches_across_binary_roundtrip_2d() {
    const DT: f32 = 1.0 / 60.0;
    let build = || {
        let mut w = World2d::try_with_config(Vec2::ZERO, SolverConfig::default()).unwrap();
        let circle = |r: f32| ShapeDesc2d::new(Shape2d::Circle(Circle2d::try_new(r).unwrap()));
        let a = w
            .create_body(BodyDesc2d {
                linear_velocity: Vec2::new(12.0, 0.0),
                ..BodyDesc2d::dynamic_at(Vec2::ZERO)
            })
            .unwrap();
        w.attach_shape(a, circle(0.5)).unwrap();
        let b = w
            .create_body(BodyDesc2d::dynamic_at(Vec2::new(1.1, 0.0)))
            .unwrap();
        w.attach_shape(b, circle(0.5)).unwrap();
        let kin = w
            .create_body(BodyDesc2d {
                linear_velocity: Vec2::new(0.0, 12.0),
                ..BodyDesc2d::kinematic_at(Vec2::new(0.0, 0.7))
            })
            .unwrap();
        let mut kd = circle(0.1);
        kd.filter = CollisionFilter::NONE;
        w.attach_shape(kin, kd).unwrap();
        w
    };
    let mut live = build();
    let mut bytes = Vec::new();
    live.encode_binary_state(&mut bytes).unwrap();
    let mut restored = World2d::new();
    restored.decode_binary_state(&bytes).unwrap();
    for tick in 1..=5 {
        live.step(DT).unwrap();
        restored.step(DT).unwrap();
        assert_eq!(
            live.state_digest(DigestMode::ExactInternal).unwrap(),
            restored.state_digest(DigestMode::ExactInternal).unwrap(),
            "binary roundtrip diverged at tick {tick} with CollisionFilter::NONE kinematic"
        );
    }
}

#[test]
fn short_slide_catches_high_speed_bullet_and_single_substep_initial_overlap_caps_penetration() {
    const DT: f32 = 1.0 / 60.0;
    // 1. Short kinematic slide (~0.018m < 0.02m) must still sweep against a fast bullet.
    let mut w = World2d::try_with_config(Vec2::ZERO, SolverConfig::default()).unwrap();
    let a = w.create_body(BodyDesc2d::dynamic_at(Vec2::ZERO)).unwrap();
    w.attach_shape(
        a,
        ShapeDesc2d::new(Shape2d::Circle(Circle2d::try_new(0.1).unwrap())),
    )
    .unwrap();
    let wall = w
        .create_body(BodyDesc2d {
            linear_velocity: Vec2::new(0.048 * 60.0, 0.0),
            ..BodyDesc2d::kinematic_at(Vec2::new(-0.63, 0.0))
        })
        .unwrap();
    w.attach_shape(wall, solid(Vec2::new(0.5, 1.0))).unwrap();
    let bullet = w
        .create_body(BodyDesc2d {
            is_bullet: true,
            linear_velocity: Vec2::new(0.0, 3.0 * 60.0),
            ..BodyDesc2d::dynamic_at(Vec2::new(0.204, -2.55))
        })
        .unwrap();
    w.attach_shape(
        bullet,
        ShapeDesc2d::new(Shape2d::Circle(Circle2d::try_new(0.1).unwrap())),
    )
    .unwrap();
    w.step(DT).unwrap();
    let bp = w.body_transform(bullet).unwrap().p;
    assert!(
        bp.y < 0.25,
        "bullet tunneled past short-sliding circle A: bullet_pos={bp:?}"
    );

    // 2. Non-bullet InitialOverlap obeys the Box2D v3 core invariant (`0.25 * min_width`):
    //    (a) against a thin static wall (thickness = 0.04 m), core budget is 10 mm -> no tunneling;
    //    (b) against a thick floor at extreme 2400 m/s (`substeps = 1`), advances smoothly to the
    //        core ceiling (<= 0.25 * width = 0.25 m) without tunneling or stalling at t = 0;
    //    (c) with `is_bullet = true`, 240 m/s stays tightly clamped within `linear_slop`.
    let run_overlap = |floor_half_y: f32, speed: f32, is_bullet: bool| -> f32 {
        let mut w2 = World2d::try_with_config(
            Vec2::ZERO,
            SolverConfig {
                substeps: 1,
                ..Default::default()
            },
        )
        .unwrap();
        let floor = w2
            .create_body(BodyDesc2d::static_at(Vec2::new(0.0, -floor_half_y)))
            .unwrap();
        w2.attach_shape(floor, solid(Vec2::new(5.0, floor_half_y)))
            .unwrap();
        let fast = w2
            .create_body(BodyDesc2d {
                is_bullet,
                linear_velocity: Vec2::new(0.0, -speed),
                ..BodyDesc2d::dynamic_at(Vec2::new(0.0, 0.499))
            })
            .unwrap();
        w2.attach_shape(
            fast,
            ShapeDesc2d::new(Shape2d::Circle(Circle2d::try_new(0.5).unwrap())),
        )
        .unwrap();
        w2.step(DT).unwrap();
        0.5 - w2.body_transform(fast).unwrap().p.y
    };
    let thin_pen = run_overlap(0.02, 240.0, false);
    assert!(
        thin_pen <= 0.015,
        "thin-wall non-bullet InitialOverlap tunneled past core cap: pen={thin_pen:.4}m"
    );
    let thick_extreme_pen = run_overlap(1.0, 2400.0, false);
    assert!(
        thick_extreme_pen <= 0.015,
        "extreme core-crossing non-bullet InitialOverlap must clamp cleanly: pen={thick_extreme_pen:.4}m"
    );
    let bullet_pen = run_overlap(1.0, 240.0, true);
    assert!(
        bullet_pen <= 0.01,
        "bullet InitialOverlap must stay within linear_slop: pen={bullet_pen:.4}m"
    );

    // 3. `enable_kinematic_containment` host toggle round-trips via snapshot/binary/diff
    //    and cleanly bypasses post-CCD carried projection when disabled.
    let w_off = World2d::try_with_config(
        Vec2::ZERO,
        SolverConfig {
            enable_kinematic_containment: false,
            ..Default::default()
        },
    )
    .unwrap();
    let w_on = World2d::new();
    assert!(diff_world_state_2d(&w_off, &w_on).is_some());
    assert_ne!(
        w_off.state_digest(DigestMode::ExactInternal).unwrap(),
        w_on.state_digest(DigestMode::ExactInternal).unwrap()
    );
    let mut bytes = Vec::new();
    w_off.encode_binary_state(&mut bytes).unwrap();
    let mut restored = World2d::new();
    restored.decode_binary_state(&bytes).unwrap();
    assert!(!restored.config().enable_kinematic_containment);
    assert_eq!(diff_world_state_2d(&restored, &w_off), None);
}

#[test]
fn carried_projection_resolves_slow_closing_pair_and_respects_mid_iteration_hook_veto() {
    const DT: f32 = 1.0 / 60.0;
    // 1. Two slow circles (0.019 m each, initial gap 0.021 m > speculative_distance) inside
    // a moving kinematic region must still be projected within linear_slop.
    let mut w = World2d::try_with_config(Vec2::ZERO, SolverConfig::default()).unwrap();
    let circle = ShapeDesc2d::new(Shape2d::Circle(Circle2d::try_new(0.5).unwrap()));
    let a = w
        .create_body(BodyDesc2d {
            linear_velocity: Vec2::new(0.019 * 60.0, 0.0),
            ..BodyDesc2d::dynamic_at(Vec2::ZERO)
        })
        .unwrap();
    w.attach_shape(a, circle.clone()).unwrap();
    let b = w
        .create_body(BodyDesc2d {
            linear_velocity: Vec2::new(-0.019 * 60.0, 0.0),
            ..BodyDesc2d::dynamic_at(Vec2::new(1.021, 0.0))
        })
        .unwrap();
    w.attach_shape(b, circle.clone()).unwrap();
    let kin = w
        .create_body(BodyDesc2d {
            linear_velocity: Vec2::new(0.0, 0.03 * 60.0),
            ..BodyDesc2d::kinematic_at(Vec2::new(0.5, 0.55))
        })
        .unwrap();
    w.attach_shape(kin, solid(Vec2::new(2.0, 0.01))).unwrap();
    w.step(DT).unwrap();
    let dist = (w.body_transform(b).unwrap().p - w.body_transform(a).unwrap().p).length();
    let overlap = 1.0 - dist;
    assert!(
        overlap <= 0.006,
        "slow closing pair in kinematic region left excessive overlap={overlap:.4}m"
    );

    // 2. Mid-iteration newly emerging B-C overlap vetoed by PhysicsHooks2d must not move C.
    struct VetoPair(BodyId, BodyId);
    impl PhysicsHooks2d for VetoPair {
        fn hook_scope(&self) -> baryx_2d::ContactHookScope {
            baryx_2d::ContactHookScope::All
        }
        fn modify_solver_contacts(&self, ctx: ContactContext2d, out: &mut SolverContact2d) {
            let pair = (ctx.a.1, ctx.b.1);
            if pair == (self.0, self.1) || pair == (self.1, self.0) {
                out.enabled = false;
            }
        }
    }
    let mut wh = World2d::try_with_config(Vec2::ZERO, SolverConfig::default()).unwrap();
    let ca = wh
        .create_body(BodyDesc2d {
            linear_velocity: Vec2::new(0.3 * 60.0, 0.0),
            ..BodyDesc2d::dynamic_at(Vec2::new(0.0, 0.0))
        })
        .unwrap();
    wh.attach_shape(ca, circle.clone()).unwrap();
    let cb = wh
        .create_body(BodyDesc2d::dynamic_at(Vec2::new(1.1, 0.0)))
        .unwrap();
    wh.attach_shape(cb, circle.clone()).unwrap();
    let cc = wh
        .create_body(BodyDesc2d {
            linear_velocity: Vec2::new(-0.09 * 60.0, 0.0),
            ..BodyDesc2d::dynamic_at(Vec2::new(2.2, 0.0))
        })
        .unwrap();
    wh.attach_shape(cc, circle).unwrap();
    let k = wh
        .create_body(BodyDesc2d {
            linear_velocity: Vec2::new(0.0, 0.05 * 60.0),
            ..BodyDesc2d::kinematic_at(Vec2::new(1.1, 0.56))
        })
        .unwrap();
    wh.attach_shape(k, solid(Vec2::new(3.0, 0.01))).unwrap();
    let hook = VetoPair(cb, cc);
    wh.step_with_hooks(DT, &InlineScheduler, &hook).unwrap();
    let cx = wh.body_transform(cc).unwrap().p.x;
    assert!(
        (cx - 2.11).abs() < 1.0e-4,
        "vetoed pair B-C shifted C unexpectedly: cx={cx:.6} (expected ~2.11)"
    );
}
