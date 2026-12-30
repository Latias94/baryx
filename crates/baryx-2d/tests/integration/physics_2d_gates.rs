//! End-to-end verification gates for `baryx-2d`:
//! - 8-layer (36-box) pyramid stacking stability & atomic island sleep/wake
//! - Bit-exact `Avx2 (W8) == Sse2 (W4) == Scalar4` BLAKE3 digest parity
//! - Bit-exact `1..=16` OS worker thread-count invariance
//! - 60 Hz GGPO Two-Tier CoW rollback exactness
//! - Analytical physics oracles, ghost-free chain sliding, events, raycasts, and `World2dF64`

mod rollback;

use baryx_2d::core::events::ContactEventKind;
use baryx_2d::core::rollback::{DigestMode, RollbackRing};
use baryx_2d::core::scheduler::{InlineScheduler, TaskScheduler};
#[cfg(feature = "std")]
use baryx_2d::core::scheduler::{ResidentThreadPool, ScopedThreadScheduler};
use baryx_2d::core::solver_sets::SolverConfig;
use baryx_2d::foundation::bvh::{CollisionFilter, Ray2d};
use baryx_2d::foundation::math::{Rot2, Transform2, Vec2, abs_f32, sqrt_f32};
use baryx_2d::foundation::simd::SimdMode;
use baryx_2d::geom::{Box2d, Capsule2d, ChainSegment2d, Circle2d, ConvexPolygon2d, Shape2d};
use baryx_2d::{BodyDesc2d, JointDesc2d, JointKind2d, ShapeDesc2d, World2d, World2dSnapshot};

fn build_chaotic_scene(simd_mode: SimdMode, min_parallel: usize) -> World2d {
    let config = SolverConfig {
        simd_mode,
        min_parallel_color_constraints: min_parallel,
        ..SolverConfig::default()
    };
    let mut world = World2d::try_with_config(Vec2::new(0.0, -9.81), config).unwrap();

    // Static floor and side walls.
    let floor = world
        .create_body(BodyDesc2d::static_at(Vec2::new(0.0, -1.0)))
        .unwrap();
    world
        .attach_shape(
            floor,
            ShapeDesc2d::new(Shape2d::Box(Box2d::try_new(Vec2::new(25.0, 1.0)).unwrap())),
        )
        .unwrap();

    for side in [-12.0f32, 12.0f32] {
        let wall = world
            .create_body(BodyDesc2d::static_at(Vec2::new(side, 6.0)))
            .unwrap();
        world
            .attach_shape(
                wall,
                ShapeDesc2d::new(Shape2d::Box(Box2d::try_new(Vec2::new(0.5, 8.0)).unwrap())),
            )
            .unwrap();
    }

    // 40 mixed dynamic shapes in a dense tumbling grid (forces wide SIMD batches & parallel colors).
    let box_shape = Shape2d::Box(Box2d::try_new(Vec2::new(0.45, 0.45)).unwrap());
    let circle_shape = Shape2d::Circle(Circle2d::try_new(0.42).unwrap());
    let cap_shape = Shape2d::Capsule(Capsule2d::try_vertical(0.25, 0.25).unwrap());
    let tri_shape = Shape2d::Polygon(
        ConvexPolygon2d::try_from_points(
            &[
                Vec2::new(-0.45, -0.35),
                Vec2::new(0.45, -0.35),
                Vec2::new(0.0, 0.5),
            ],
            0.0,
        )
        .unwrap(),
    );

    let mut bodies = Vec::new();
    for row in 0..5usize {
        for col in 0..8usize {
            let x = -4.2 + (col as f32) * 1.15 + ((row % 2) as f32) * 0.25;
            let y = 0.7 + (row as f32) * 1.1;
            let mut desc = BodyDesc2d::dynamic_at(Vec2::new(x, y));
            desc.rotation = Rot2::from_radians(((row * 7 + col * 3) as f32) * 0.13);
            desc.linear_velocity = Vec2::new(((col as f32) - 3.5) * 0.35, -0.5);
            let b = world.create_body(desc).unwrap();
            let shape = match (row + col) % 4 {
                0 => box_shape.clone(),
                1 => circle_shape.clone(),
                2 => cap_shape.clone(),
                _ => tri_shape.clone(),
            };
            let mut sdesc = ShapeDesc2d::new(shape);
            sdesc.restitution = if (row + col) % 3 == 0 { 0.35 } else { 0.0 };
            sdesc.friction = 0.5;
            world.attach_shape(b, sdesc).unwrap();
            bodies.push(b);
        }
    }

    // Add revolute, distance, and weld joints across top bodies.
    world
        .create_joint(JointDesc2d::revolute(
            bodies[0],
            bodies[1],
            Vec2::new(0.55, 0.0),
            Vec2::new(-0.55, 0.0),
        ))
        .unwrap();
    world
        .create_joint(JointDesc2d::distance(
            bodies[2],
            bodies[3],
            Vec2::ZERO,
            Vec2::ZERO,
            1.2,
        ))
        .unwrap();
    world
        .create_joint(JointDesc2d::weld(
            bodies[4],
            bodies[5],
            Vec2::new(0.55, 0.0),
            Vec2::new(-0.55, 0.0),
        ))
        .unwrap();

    world
}

#[test]
fn pyramid_8_layers_stacks_stably_sleeps_and_wakes_on_impact() {
    let mut world = World2d::new();
    let floor = world
        .create_body(BodyDesc2d::static_at(Vec2::new(0.0, -0.5)))
        .unwrap();
    world
        .attach_shape(
            floor,
            ShapeDesc2d::new(Shape2d::Box(Box2d::try_new(Vec2::new(30.0, 0.5)).unwrap())),
        )
        .unwrap();

    let half = 0.5f32;
    let box_shape = Shape2d::Box(Box2d::try_new(Vec2::splat(half)).unwrap());
    let layers = 8usize;
    let mut top_body = None;

    for row in 0..layers {
        let count = layers - row;
        let y = half + (row as f32) * (2.0 * half) + 0.002;
        let x_start = -((count as f32 - 1.0) * 1.04) * 0.5;
        for col in 0..count {
            let x = x_start + (col as f32) * 1.04;
            let b = world
                .create_body(BodyDesc2d::dynamic_at(Vec2::new(x, y)))
                .unwrap();
            let mut sdesc = ShapeDesc2d::new(box_shape.clone());
            sdesc.friction = 0.7;
            world.attach_shape(b, sdesc).unwrap();
            if row == layers - 1 {
                top_body = Some(b);
            }
        }
    }
    let top_body = top_body.unwrap();
    let sched = InlineScheduler;

    // Simulate 5 seconds (300 ticks @ 60 Hz).
    for _ in 0..300 {
        world.step_with_scheduler(1.0 / 60.0, &sched).unwrap();
    }

    let top_tf = world.body_transform(top_body).unwrap();
    let expected_top_y = (layers as f32) - half; // 7.5 m
    assert!(
        abs_f32(top_tf.p.y - expected_top_y) < 0.12,
        "8-layer pyramid sagged or collapsed: top y = {}, expected ~{expected_top_y}",
        top_tf.p.y
    );
    assert!(
        abs_f32(top_tf.p.x) < 0.25,
        "pyramid drifted horizontally: top x = {}",
        top_tf.p.x
    );
    assert_eq!(
        world.awake_dynamic_body_count(),
        0,
        "settled 36-box pyramid should fall completely asleep"
    );

    // Drop a heavy ball onto the apex -> must atomically wake the sleeping island.
    let mut ball_desc = BodyDesc2d::dynamic_at(Vec2::new(0.0, expected_top_y + 2.5));
    ball_desc.linear_velocity = Vec2::new(0.0, -8.0);
    let ball = world.create_body(ball_desc).unwrap();
    let mut ball_shape = ShapeDesc2d::new(Shape2d::Circle(Circle2d::try_new(0.5).unwrap()));
    ball_shape.density = 5.0;
    world.attach_shape(ball, ball_shape).unwrap();

    for _ in 0..30 {
        world.step_with_scheduler(1.0 / 60.0, &sched).unwrap();
    }
    assert!(
        world.awake_dynamic_body_count() > 5,
        "impact must propagate wake through sleeping pyramid island"
    );
}

#[test]
fn simd_w8_w4_scalar_are_bit_exact_over_120_chaotic_frames() {
    let sched = InlineScheduler;
    let modes = [SimdMode::Scalar4, SimdMode::Wide4, SimdMode::Auto];

    let mut digests = Vec::new();
    let mut logs = Vec::new();

    for mode in modes {
        let mut world = build_chaotic_scene(mode, 1);
        for _ in 0..120 {
            world.step_with_scheduler(1.0 / 60.0, &sched).unwrap();
        }
        digests.push(world.state_digest(DigestMode::ExactInternal).unwrap());
        logs.push(world.last_determinism_log().clone());
    }

    for i in 1..modes.len() {
        if digests[i] != digests[0] {
            let div = logs[0].first_divergence(&logs[i]);
            panic!(
                "SIMD mode {:?} diverged from Scalar4! First diverging stage: {:?}",
                modes[i], div
            );
        }
    }
}

fn resting_row(count: usize) -> (World2d, Vec<baryx_2d::foundation::id::BodyId>) {
    let mut world = World2d::try_with_config(
        Vec2::ZERO,
        SolverConfig {
            enable_sleeping: false,
            min_parallel_color_constraints: count,
            ..SolverConfig::default()
        },
    )
    .unwrap();
    let ground = world
        .create_body(BodyDesc2d::static_at(Vec2::new(0.0, -0.5)))
        .unwrap();
    world
        .attach_shape(
            ground,
            ShapeDesc2d::new(Shape2d::Box(
                Box2d::try_new(Vec2::new(2.0 * count as f32, 0.5)).unwrap(),
            )),
        )
        .unwrap();
    let mut ids = Vec::with_capacity(count);
    for i in 0..count {
        let id = world
            .create_body(BodyDesc2d::dynamic_at(Vec2::new(i as f32 * 2.0, 0.5)))
            .unwrap();
        world
            .attach_shape(
                id,
                ShapeDesc2d::new(Shape2d::Circle(Circle2d::try_new(0.5).unwrap())),
            )
            .unwrap();
        ids.push(id);
    }
    (world, ids)
}

#[cfg(feature = "std")]
#[test]
fn worker_count_invariance_all_integers_1_to_16_is_bit_exact() {
    // 513 contacts exceed the serial cutoff and leave one lane in the final batch.
    let (mut wide, ids) = resting_row(513);
    for (i, id) in ids.into_iter().enumerate() {
        wide.set_body_velocity(id, Vec2::new(0.25, -1.0 - i as f32 / 128.0), 0.0)
            .unwrap();
    }
    let wide_digest = |sched: &dyn TaskScheduler, simd_mode| {
        let mut world = wide.clone();
        world
            .set_config(SolverConfig {
                simd_mode,
                ..*wide.config()
            })
            .unwrap();
        world.step_with_scheduler(1.0 / 60.0, sched).unwrap();
        assert_eq!(world.events().contacts.len(), 513);
        world.state_digest(DigestMode::ExactInternal).unwrap()
    };
    let wide_expected = wide_digest(&InlineScheduler, SimdMode::Scalar4);
    let run = |sched: &dyn TaskScheduler| {
        let mut world = build_chaotic_scene(SimdMode::Auto, 1);
        core::array::from_fn::<_, 80, _>(|_| {
            world.step_with_scheduler(1.0 / 60.0, sched).unwrap();
            world.state_digest(DigestMode::ExactInternal).unwrap()
        })
    };
    let expected = run(&InlineScheduler);
    for workers in 1..=16 {
        let pool = ResidentThreadPool::new(workers);
        assert_eq!(pool.worker_count(), workers);
        let scoped = ScopedThreadScheduler::new(workers);
        for scheduler in [&pool as &dyn TaskScheduler, &scoped] {
            for mode in [SimdMode::Scalar4, SimdMode::Wide4, SimdMode::Auto] {
                assert_eq!(
                    wide_digest(scheduler, mode),
                    wide_expected,
                    "wide color at {workers} workers on {mode:?}"
                );
            }
            for (frame, actual) in run(scheduler).iter().enumerate() {
                assert_eq!(
                    *actual, expected[frame],
                    "{workers} workers at frame {frame}"
                );
            }
        }
    }
}

#[test]
fn ggpo_cow_rollback_replays_bit_identically() {
    let sched = InlineScheduler;
    let mut world = build_chaotic_scene(SimdMode::Auto, 8);
    let mut ring = RollbackRing::<World2dSnapshot>::try_with_capacity(16).unwrap();

    for frame in 1..=100u64 {
        world.step_with_scheduler(1.0 / 60.0, &sched).unwrap();
        if (25..=40).contains(&frame) {
            world.capture_snapshot(ring.next_capture_slot());
        }
    }
    let expected_hash = world.state_digest(DigestMode::ExactInternal).unwrap();

    // Roll back 65 frames to frame 35 and replay to frame 100.
    let snap35 = ring
        .find_step(35)
        .expect("frame 35 snapshot must be in ring");
    world.restore_snapshot(snap35).unwrap();
    assert_eq!(world.step_index(), 35);

    for _ in 36..=100 {
        world.step_with_scheduler(1.0 / 60.0, &sched).unwrap();
    }
    let replayed_hash = world.state_digest(DigestMode::ExactInternal).unwrap();
    assert_eq!(
        replayed_hash, expected_hash,
        "GGPO rollback replay diverged from original timeline"
    );
}

#[test]
fn analytical_oracles_freefall_bounce_pendulum_and_ghost_free_chain() {
    let sched = InlineScheduler;

    // 1. Free-fall oracle (no contacts, zero damping, exact symplectic Euler substeps).
    {
        let mut world = World2d::new();
        let b = world
            .create_body(BodyDesc2d::dynamic_at(Vec2::new(0.0, 20.0)))
            .unwrap();
        world
            .attach_shape(
                b,
                ShapeDesc2d::new(Shape2d::Circle(Circle2d::try_new(0.5).unwrap())),
            )
            .unwrap();
        let dt = 1.0 / 60.0;
        for _ in 0..60 {
            world.step_with_scheduler(dt, &sched).unwrap();
        }
        // Symplectic Euler with 4 substeps per 1/60s (240 Hz) closely tracks y0 - 0.5*g*t^2.
        let y = world.body_transform(b).unwrap().p.y;
        let expected = 20.0 - 0.5 * 9.81 * 1.0 * 1.0;
        assert!(
            abs_f32(y - expected) < 0.05,
            "free-fall oracle mismatch: got {y}, analytical {expected}"
        );
    }

    // 2. Energy-bounded elastic bounce (`restitution = 0.8`) + Hit event.
    {
        let mut world = World2d::new();
        let floor = world
            .create_body(BodyDesc2d::static_at(Vec2::new(0.0, -0.5)))
            .unwrap();
        world
            .attach_shape(
                floor,
                ShapeDesc2d::new(Shape2d::Box(Box2d::try_new(Vec2::new(10.0, 0.5)).unwrap())),
            )
            .unwrap();

        let ball = world
            .create_body(BodyDesc2d::dynamic_at(Vec2::new(0.0, 5.5)))
            .unwrap();
        let mut sdesc = ShapeDesc2d::new(Shape2d::Circle(Circle2d::try_new(0.5).unwrap()));
        sdesc.restitution = 0.8;
        sdesc.enable_hit_events = true;
        world.attach_shape(ball, sdesc).unwrap();

        let mut saw_hit = false;
        let mut post_bounce_peak = 0.0f32;
        let mut touched = false;
        for _ in 0..160 {
            world.step_with_scheduler(1.0 / 60.0, &sched).unwrap();
            for ev in &world.events().contacts {
                if matches!(ev.kind, ContactEventKind::Hit { .. }) {
                    saw_hit = true;
                }
                if matches!(ev.kind, ContactEventKind::Begin) {
                    touched = true;
                }
            }
            if touched {
                let y = world.body_transform(ball).unwrap().p.y;
                if y > post_bounce_peak {
                    post_bounce_peak = y;
                }
            }
        }
        assert!(
            saw_hit,
            "expected ContactEventKind::Hit on high-speed bounce"
        );
        // Drop height above contact = 5.0 m; e=0.8 -> bounce rise ~ 0.64 * 5.0 = 3.2 m (+0.5 radius = 3.7 m).
        assert!(
            post_bounce_peak > 2.5 && post_bounce_peak < 4.5,
            "unexpected elastic bounce peak y = {post_bounce_peak}"
        );
    }

    // 3. Revolute pendulum anchor fidelity.
    {
        let mut world = World2d::new();
        let anchor = world
            .create_body(BodyDesc2d::static_at(Vec2::new(0.0, 5.0)))
            .unwrap();
        let bob = world
            .create_body(BodyDesc2d::dynamic_at(Vec2::new(2.0, 5.0)))
            .unwrap();
        world
            .attach_shape(
                bob,
                ShapeDesc2d::new(Shape2d::Box(Box2d::try_new(Vec2::new(0.25, 0.25)).unwrap())),
            )
            .unwrap();
        world
            .create_joint(JointDesc2d::revolute(
                anchor,
                bob,
                Vec2::ZERO,
                Vec2::new(-2.0, 0.0),
            ))
            .unwrap();

        for _ in 0..120 {
            world.step_with_scheduler(1.0 / 60.0, &sched).unwrap();
            let tf = world.body_transform(bob).unwrap();
            let pin_world = tf.p + tf.q.rotate(Vec2::new(-2.0, 0.0));
            let err = (pin_world - Vec2::new(0.0, 5.0)).length();
            assert!(err < 0.02, "revolute pin error drifted to {err} m");
        }
    }

    // 4. Ghost-free ChainSegment2d sliding across internal seam at x = 0.
    {
        let mut world = World2d::new();
        let terrain = world
            .create_body(BodyDesc2d::static_at(Vec2::ZERO))
            .unwrap();
        let pts = [
            Vec2::new(-10.0, 0.0),
            Vec2::new(-5.0, 0.0),
            Vec2::new(0.0, 0.0),
            Vec2::new(5.0, 0.0),
            Vec2::new(10.0, 0.0),
        ];
        for i in 1..3 {
            let cs = ChainSegment2d::try_new(pts[i - 1], pts[i], pts[i + 1], pts[i + 2]).unwrap();
            let mut sdesc = ShapeDesc2d::new(Shape2d::ChainSegment(cs));
            sdesc.friction = 0.0;
            world.attach_shape(terrain, sdesc).unwrap();
        }
        let mut sled_desc = BodyDesc2d::dynamic_at(Vec2::new(-2.5, 0.5));
        sled_desc.linear_velocity = Vec2::new(6.0, 0.0);
        sled_desc.fixed_rotation = true;
        let sled = world.create_body(sled_desc).unwrap();
        let mut sled_shape = ShapeDesc2d::new(Shape2d::Circle(Circle2d::try_new(0.5).unwrap()));
        sled_shape.friction = 0.0;
        world.attach_shape(sled, sled_shape).unwrap();

        for _ in 0..50 {
            world.step_with_scheduler(1.0 / 60.0, &sched).unwrap();
            let (v, _) = world.body_velocity(sled).unwrap();
            assert!(
                abs_f32(v.y) < 0.08,
                "ghost collision vertical snag detected across chain seam: vy = {}",
                v.y
            );
        }
        assert!(
            world.body_transform(sled).unwrap().p.x > 1.5,
            "sled failed to glide past x = 0 seam"
        );
    }

    // 5. Spatial raycast accuracy.
    {
        let mut world = World2d::new();
        let target = world
            .create_body(BodyDesc2d::static_at(Vec2::new(5.0, 0.0)))
            .unwrap();
        let sid = world
            .attach_shape(
                target,
                ShapeDesc2d::new(Shape2d::Circle(Circle2d::try_new(1.0).unwrap())),
            )
            .unwrap();
        world.step_with_scheduler(1.0 / 60.0, &sched).unwrap();
        let hit = world
            .cast_ray(
                Ray2d {
                    origin: Vec2::ZERO,
                    dir: Vec2::X,
                    max_t: 20.0,
                },
                CollisionFilter::ALL,
            )
            .unwrap()
            .expect("expected world raycast hit");
        assert_eq!(hit.shape_id, sid);
        assert_eq!(hit.body_id, target);
        assert!((hit.t - 4.0).abs() < 1.0e-4);
    }
}

#[cfg(feature = "f64-world")]
#[test]
fn world2d_f64_preserves_submillimeter_stacking_at_100000km() {
    use baryx_2d::World2dF64;
    use baryx_2d::foundation::math::DVec2;

    let origin = DVec2::new(100_000_000.0, -50_000_000.0);
    let mut world =
        World2dF64::try_with_origin(origin, Vec2::new(0.0, -9.81), SolverConfig::default())
            .unwrap();

    let floor = world
        .create_body_f64(
            DVec2::new(origin.x, origin.y - 0.5),
            BodyDesc2d::static_at(Vec2::ZERO),
        )
        .unwrap();
    world
        .attach_shape(
            floor,
            ShapeDesc2d::new(Shape2d::Box(Box2d::try_new(Vec2::new(20.0, 0.5)).unwrap())),
        )
        .unwrap();

    let box_body = world
        .create_body_f64(
            DVec2::new(origin.x, origin.y + 0.52),
            BodyDesc2d::dynamic_at(Vec2::ZERO),
        )
        .unwrap();
    world
        .attach_shape(
            box_body,
            ShapeDesc2d::new(Shape2d::Box(Box2d::try_new(Vec2::new(0.5, 0.5)).unwrap())),
        )
        .unwrap();

    let sched = InlineScheduler;
    for _ in 0..120 {
        world.step_with_scheduler(1.0 / 60.0, &sched).unwrap();
    }
    let tf = world.body_transform_f64(box_body).unwrap();
    let dy = (tf.p.y - (origin.y + 0.5)).abs();
    assert!(
        dy < 0.01,
        "World2dF64 box drifted at 100,000 km: dy = {dy} m"
    );

    // Lossless round-trip origin shift: 100,000 km -> 0 -> 100,000 km must have zero drift.
    let probe = world
        .create_body_f64(DVec2::new(0.125, 0.5), BodyDesc2d::static_at(Vec2::ZERO))
        .unwrap();
    world
        .attach_shape(
            probe,
            ShapeDesc2d::new(Shape2d::Circle(Circle2d::try_new(0.25).unwrap())),
        )
        .unwrap();
    world.set_origin(DVec2::ZERO).unwrap();
    let after_zero = world.body_transform_f64(probe).unwrap();
    assert_eq!(after_zero.p, DVec2::new(0.125, 0.5));
    world.set_origin(origin).unwrap();
    world.set_origin(DVec2::ZERO).unwrap();
    let after_roundtrip = world.body_transform_f64(probe).unwrap();
    assert_eq!(after_roundtrip.p, DVec2::new(0.125, 0.5));

    // Snapshot & raycast_f64 round-trip.
    let mut snap = baryx_2d::World2dF64Snapshot::default();
    world.capture_snapshot(&mut snap);
    world.sync_queries().unwrap();
    let hit = world
        .cast_ray_f64(DVec2::new(-5.0, 0.5), Vec2::X, 10.0, CollisionFilter::ALL)
        .unwrap()
        .expect("cast_ray_f64 should hit probe");
    assert_eq!(hit.body_id, probe);
    world.set_origin(origin).unwrap();
    world.restore_snapshot(&snap).unwrap();
    assert_eq!(world.origin(), DVec2::ZERO);
    assert_eq!(
        world.body_transform_f64(probe).unwrap().p,
        DVec2::new(0.125, 0.5)
    );
}

#[test]
fn compound_offset_shapes_and_poisson_restitution_energy_bound() {
    let sched = InlineScheduler;

    // 1. 1:N compound body with offset shapes must compute exact body-local lever arms & rest flat.
    {
        let mut world = World2d::new();
        let floor = world
            .create_body(BodyDesc2d::static_at(Vec2::new(0.0, -0.5)))
            .unwrap();
        world
            .attach_shape(
                floor,
                ShapeDesc2d::new(Shape2d::Box(Box2d::try_new(Vec2::new(20.0, 0.5)).unwrap())),
            )
            .unwrap();

        let body = world
            .create_body(BodyDesc2d::dynamic_at(Vec2::new(0.0, 1.5)))
            .unwrap();
        let foot_shape = Shape2d::Box(Box2d::try_new(Vec2::new(0.4, 0.25)).unwrap());
        let mut left_foot = ShapeDesc2d::new(foot_shape.clone());
        left_foot.local_transform.p = Vec2::new(-1.0, -0.75);
        let mut right_foot = ShapeDesc2d::new(foot_shape);
        right_foot.local_transform.p = Vec2::new(1.0, -0.75);
        world.attach_shape(body, left_foot).unwrap();
        world.attach_shape(body, right_foot).unwrap();

        for _ in 0..180 {
            world.step_with_scheduler(1.0 / 60.0, &sched).unwrap();
        }
        // Foot bottom is at local y = -0.75 - 0.25 = -1.0 -> body origin must rest at y ~= 1.0.
        let tf = world.body_transform(body).unwrap();
        assert!(
            abs_f32(tf.p.y - 1.0) < 0.03,
            "1:N offset compound body drifted: y = {} (expected ~1.0)",
            tf.p.y
        );
        assert!(
            abs_f32(tf.q.sin) < 0.02,
            "symmetric compound tilted unexpectedly"
        );
    }

    // 2. Dual-contact elastic bounce (e = 1.0) must NEVER gain kinetic energy (Poisson allowance).
    {
        let mut world = World2d::try_with_config(Vec2::ZERO, SolverConfig::default()).unwrap();
        let floor = world
            .create_body(BodyDesc2d::static_at(Vec2::new(0.0, -0.5)))
            .unwrap();
        let mut floor_s =
            ShapeDesc2d::new(Shape2d::Box(Box2d::try_new(Vec2::new(10.0, 0.5)).unwrap()));
        floor_s.restitution = 1.0;
        world.attach_shape(floor, floor_s).unwrap();

        let v0 = sqrt_f32(5.0);
        let mut desc = BodyDesc2d::dynamic_at(Vec2::new(0.0, 1.02));
        desc.linear_velocity = Vec2::new(0.0, -v0);
        let tall_box = world.create_body(desc).unwrap();
        let mut bs = ShapeDesc2d::new(Shape2d::Box(Box2d::try_new(Vec2::new(0.25, 1.0)).unwrap()));
        bs.restitution = 1.0;
        bs.friction = 0.0;
        world.attach_shape(tall_box, bs).unwrap();

        for _ in 0..10 {
            world.step_with_scheduler(1.0 / 60.0, &sched).unwrap();
        }
        let (v, w) = world.body_velocity(tall_box).unwrap();
        assert!(v.y > 1.5, "elastic box failed to bounce: vy = {}", v.y);
        // Tall box mass = 1.0, I = (0.5^2 + 2.0^2)/12 = 4.25/12 = 0.354167 -> 2*KE = |v|^2 + I*w^2.
        let two_ke = v.length_squared() + (4.25 / 12.0) * (w * w);
        assert!(
            two_ke <= 5.05,
            "Poisson restitution violated energy conservation: 2*KE = {two_ke} > 5.0 (v={v:?}, w={w})"
        );
        assert!(
            abs_f32(w) < 0.05,
            "flat bounce picked up spurious spin w = {w}"
        );
    }
}

#[test]
fn joints_prismatic_motor_pi_crossing_and_limit_release() {
    let sched = InlineScheduler;

    // 1. Prismatic slider with motor + upper limit + warm-start.
    {
        let mut world = World2d::try_with_config(Vec2::ZERO, SolverConfig::default()).unwrap();
        let anchor = world
            .create_body(BodyDesc2d::static_at(Vec2::ZERO))
            .unwrap();
        let slider = world
            .create_body(BodyDesc2d::dynamic_at(Vec2::new(0.0, 0.0)))
            .unwrap();
        world
            .attach_shape(
                slider,
                ShapeDesc2d::new(Shape2d::Box(Box2d::try_new(Vec2::splat(0.5)).unwrap())),
            )
            .unwrap();
        let jdesc = JointDesc2d {
            break_force: None,
            break_torque: None,
            break_impulse: None,
            limit_spring: None,
            body_a: anchor,
            body_b: slider,
            kind: JointKind2d::Prismatic {
                local_anchor_a: Vec2::ZERO,
                local_anchor_b: Vec2::ZERO,
                local_axis_a: Vec2::X,
                reference_angle: 0.0,
                enable_limit: true,
                lower_translation: -1.0,
                upper_translation: 2.0,
                enable_motor: true,
                motor_speed: 4.0,
                max_motor_force: 40.0,
            },
            hertz: 0.0,
            damping_ratio: 1.0,
            collide_connected: false,
            user_data: 0,
        };
        world.create_joint(jdesc).unwrap();

        for _ in 0..90 {
            world.step_with_scheduler(1.0 / 60.0, &sched).unwrap();
        }
        let tf = world.body_transform(slider).unwrap();
        assert!(
            abs_f32(tf.p.x - 2.0) < 0.05,
            "prismatic slider missed upper limit 2.0: x = {}",
            tf.p.x
        );
        assert!(
            abs_f32(tf.p.y) < 0.01,
            "prismatic slider drifted off axis: y = {}",
            tf.p.y
        );
    }

    // 2. Motor joint crossing ±PI branch cut takes shortest arc rather than 360-deg spin.
    {
        let mut world = World2d::try_with_config(Vec2::ZERO, SolverConfig::default()).unwrap();
        let anchor = world
            .create_body(BodyDesc2d::static_at(Vec2::ZERO))
            .unwrap();
        let mut desc = BodyDesc2d::dynamic_at(Vec2::ZERO);
        desc.rotation = Rot2::from_radians(3.0);
        let rotor = world.create_body(desc).unwrap();
        world
            .attach_shape(
                rotor,
                ShapeDesc2d::new(Shape2d::Box(Box2d::try_new(Vec2::splat(0.5)).unwrap())),
            )
            .unwrap();
        let jdesc = JointDesc2d {
            break_force: None,
            break_torque: None,
            break_impulse: None,
            limit_spring: None,
            body_a: anchor,
            body_b: rotor,
            kind: JointKind2d::Motor {
                linear_offset: Vec2::ZERO,
                angular_offset: -3.0,
                max_force: 100.0,
                max_torque: 50.0,
                correction_factor: 0.3,
            },
            hertz: 0.0,
            damping_ratio: 1.0,
            collide_connected: false,
            user_data: 0,
        };
        world.create_joint(jdesc).unwrap();

        world.step_with_scheduler(1.0 / 60.0, &sched).unwrap();
        let (_, w) = world.body_velocity(rotor).unwrap();
        assert!(
            w > 0.0,
            "motor across +3.0 -> -3.0 must rotate positively through PI (shortest arc), got w = {w}"
        );
    }
}

fn build_overflow_hub(mode: SimdMode) -> (World2d, baryx_2d::foundation::id::BodyId) {
    let mut world = World2d::try_with_config(
        Vec2::ZERO,
        SolverConfig {
            simd_mode: mode,
            min_parallel_color_constraints: 1,
            ..SolverConfig::default()
        },
    )
    .unwrap();
    let hub = world
        .create_body(BodyDesc2d::dynamic_at(Vec2::ZERO))
        .unwrap();
    world
        .attach_shape(
            hub,
            ShapeDesc2d::new(Shape2d::Circle(Circle2d::try_new(2.0).unwrap())),
        )
        .unwrap();
    // 30 spokes overlapping the hub force > 24 dynamic-dynamic contacts -> overflow color 31!
    for i in 0..30usize {
        let angle = (i as f32) * (core::f32::consts::TAU / 30.0);
        let rot = Rot2::from_radians(angle);
        let dir = Vec2::new(rot.cos, rot.sin);
        let mut desc = BodyDesc2d::dynamic_at(dir * 2.25);
        desc.linear_velocity = -dir * 1.5;
        let spoke = world.create_body(desc).unwrap();
        world
            .attach_shape(
                spoke,
                ShapeDesc2d::new(Shape2d::Circle(Circle2d::try_new(0.3).unwrap())),
            )
            .unwrap();
    }
    // Saturate the ground partition of the same hub as well.
    for i in 0..9 {
        let rot = Rot2::from_radians(i as f32 * 0.65);
        let floor = world
            .create_body(BodyDesc2d::static_at(Vec2::new(rot.cos, rot.sin) * 2.075))
            .unwrap();
        world
            .attach_shape(
                floor,
                ShapeDesc2d::new(Shape2d::Circle(Circle2d::try_new(0.1).unwrap())),
            )
            .unwrap();
    }
    (world, hub)
}

#[test]
fn inactive_custom_row_keeps_dynamic_and_ground_spills_in_order() {
    use baryx_2d::{
        UserConstraint, UserConstraint2d,
        foundation::{error::PhysicsError, hash::CanonicalHasher, id::BodyId},
    };
    #[derive(Clone)]
    struct Passive([BodyId; 1]);
    impl UserConstraint for Passive {
        fn bodies(&self) -> &[BodyId] {
            &self.0
        }
    }
    impl UserConstraint2d for Passive {
        fn jacobian(&self, _: usize, _: BodyId) -> (Vec2, f32) {
            (Vec2::X, 0.)
        }
        fn encode_deterministic(&self, _: &mut CanonicalHasher) -> Result<(), PhysicsError> {
            Ok(())
        }
    }
    let (mut plain, hub) = build_overflow_hub(SimdMode::Wide4);
    let mut custom = plain.clone();
    custom.register_user_constraint(Passive([hub])).unwrap();
    for _ in 0..4 {
        for w in [&mut plain, &mut custom] {
            w.step_with_scheduler(1. / 60., &InlineScheduler).unwrap();
        }
        let bits = |w: &World2d| {
            let (v, omega) = w.body_velocity(hub).unwrap();
            [v.x.to_bits(), v.y.to_bits(), omega.to_bits()]
        };
        assert_eq!(bits(&plain), bits(&custom));
    }
}

#[test]
fn overflow_color_31_and_1_to_16_workers_are_bit_exact() {
    let run = |mode: SimdMode, sched: &dyn TaskScheduler| -> [u8; 32] {
        let (mut w, _) = build_overflow_hub(mode);
        for _ in 0..30 {
            w.step_with_scheduler(1.0 / 60.0, sched).unwrap();
        }
        w.state_digest(DigestMode::ExactInternal).unwrap()
    };

    let ref_scalar = run(SimdMode::Scalar4, &InlineScheduler);
    assert_eq!(ref_scalar, run(SimdMode::Wide4, &InlineScheduler));
    assert_eq!(ref_scalar, run(SimdMode::Auto, &InlineScheduler));
    #[cfg(feature = "std")]
    for threads in 1..=16 {
        let pool = ResidentThreadPool::new(threads);
        for mode in [
            SimdMode::Scalar4,
            SimdMode::Wide4,
            SimdMode::Auto,
            #[cfg(target_arch = "x86_64")]
            SimdMode::Avx2,
        ] {
            assert_eq!(
                ref_scalar,
                run(mode, &pool),
                "{mode:?} overflow hub diverged at {threads} workers"
            );
        }
        assert_eq!(
            ref_scalar,
            run(SimdMode::Auto, &ScopedThreadScheduler::new(threads)),
            "overflow hub diverged at {threads} workers"
        );
    }
}

#[test]
fn bullet_ccd_kinematic_wake_sensor_end_and_post_rollback_queries() {
    let sched = InlineScheduler;

    // 1. 120 m/s bullet CCD must not tunnel through a 2 cm static wall.
    {
        let mut world = World2d::try_with_config(Vec2::ZERO, SolverConfig::default()).unwrap();
        let wall = world
            .create_body(BodyDesc2d::static_at(Vec2::new(1.0, 0.0)))
            .unwrap();
        world
            .attach_shape(
                wall,
                ShapeDesc2d::new(Shape2d::Box(Box2d::try_new(Vec2::new(0.01, 5.0)).unwrap())),
            )
            .unwrap();
        let mut bdesc = BodyDesc2d::dynamic_at(Vec2::new(0.0, 0.0));
        bdesc.linear_velocity = Vec2::new(120.0, 0.0);
        bdesc.is_bullet = true;
        let bullet = world.create_body(bdesc).unwrap();
        world
            .attach_shape(
                bullet,
                ShapeDesc2d::new(Shape2d::Circle(Circle2d::try_new(0.05).unwrap())),
            )
            .unwrap();
        for _ in 0..5 {
            world.step_with_scheduler(1.0 / 60.0, &sched).unwrap();
        }
        let x = world.body_transform(bullet).unwrap().p.x;
        assert!(
            x < 1.0,
            "120 m/s bullet tunneled through 2 cm wall: x = {x}"
        );
    }

    // 2. Sensor End event when `shape_b` is the sensor (shape index > visitor index) + kinematic wake.
    {
        let mut world = World2d::try_with_config(Vec2::ZERO, SolverConfig::default()).unwrap();
        let mut vdesc = BodyDesc2d::kinematic_at(Vec2::new(0.0, 0.0));
        vdesc.linear_velocity = Vec2::new(10.0, 0.0);
        let visitor_body = world.create_body(vdesc).unwrap();
        let visitor_shape = world
            .attach_shape(
                visitor_body,
                ShapeDesc2d::new(Shape2d::Circle(Circle2d::try_new(0.5).unwrap())),
            )
            .unwrap();

        let sensor_body = world
            .create_body(BodyDesc2d::static_at(Vec2::ZERO))
            .unwrap();
        let mut sdesc = ShapeDesc2d::new(Shape2d::Circle(Circle2d::try_new(0.5).unwrap()));
        sdesc.is_sensor = true;
        let sensor_shape = world.attach_shape(sensor_body, sdesc).unwrap();
        assert!(sensor_shape.index > visitor_shape.index);

        world.step_with_scheduler(1.0 / 60.0, &sched).unwrap();
        let enter_ev = world
            .events()
            .sensors
            .iter()
            .find(|e| e.entered)
            .expect("expected kinematic-static sensor enter event");
        assert_eq!(enter_ev.sensor_shape, sensor_shape);
        assert_eq!(enter_ev.visitor_shape, visitor_shape);

        // Move far away so pair drops out of broadphase -> End event must preserve sensor_shape!
        let mut saw_exit = false;
        for _ in 0..20 {
            world.step_with_scheduler(1.0 / 60.0, &sched).unwrap();
            for ev in &world.events().sensors {
                if !ev.entered {
                    assert_eq!(ev.sensor_shape, sensor_shape);
                    assert_eq!(ev.visitor_shape, visitor_shape);
                    saw_exit = true;
                }
            }
        }
        assert!(
            saw_exit,
            "expected sensor exit event with preserved sensor_shape"
        );
    }

    // 3. Post-rollback cast_ray after shrinking body count & teleporting static body (no OOB panic).
    {
        let mut world = World2d::try_with_config(Vec2::ZERO, SolverConfig::default()).unwrap();
        let st = world
            .create_body(BodyDesc2d::static_at(Vec2::new(5.0, 0.0)))
            .unwrap();
        world
            .attach_shape(
                st,
                ShapeDesc2d::new(Shape2d::Circle(Circle2d::try_new(1.0).unwrap())),
            )
            .unwrap();
        world.step_with_scheduler(1.0 / 60.0, &sched).unwrap();

        let mut snap = World2dSnapshot::default();
        world.capture_snapshot(&mut snap);

        // Spawn extra shapes and teleport static body away, then step so BVH has higher leaf IDs.
        for i in 0..8 {
            let b = world
                .create_body(BodyDesc2d::dynamic_at(Vec2::new(20.0 + i as f32, 0.0)))
                .unwrap();
            world
                .attach_shape(
                    b,
                    ShapeDesc2d::new(Shape2d::Circle(Circle2d::try_new(0.5).unwrap())),
                )
                .unwrap();
        }
        world
            .set_body_transform(
                st,
                Transform2 {
                    p: Vec2::new(50.0, 0.0),
                    q: Rot2::IDENTITY,
                },
            )
            .unwrap();
        world.step_with_scheduler(1.0 / 60.0, &sched).unwrap();

        // Roll back -> immediately raycast (must not panic and must hit `st` back at x = 5.0!).
        world.restore_snapshot(&snap).unwrap();
        let hit = world
            .cast_ray(
                Ray2d {
                    origin: Vec2::ZERO,
                    dir: Vec2::X,
                    max_t: 10.0,
                },
                CollisionFilter::ALL,
            )
            .unwrap()
            .expect("post-rollback raycast must hit restored static circle at x=5");
        assert_eq!(hit.body_id, st);
        assert!((hit.t - 4.0).abs() < 1.0e-4);
    }
}

#[test]
fn steady_state_reuses_event_buffers_and_queries_after_rollback() {
    use baryx_2d::foundation::math::Aabb2;

    let (mut world, ids) = resting_row(59);
    let sensor = world
        .create_body(BodyDesc2d::static_at(Vec2::new(1.0, 0.5)))
        .unwrap();
    let mut desc = ShapeDesc2d::new(Shape2d::Circle(Circle2d::try_new(1.0).unwrap()));
    desc.is_sensor = true;
    world.attach_shape(sensor, desc).unwrap();
    world
        .step_with_scheduler(1.0 / 60.0, &InlineScheduler)
        .unwrap();
    let mut reverse = world.clone();
    world.destroy_body(ids[0]).unwrap();
    world.destroy_body(ids[1]).unwrap();
    reverse.destroy_body(ids[1]).unwrap();
    reverse.destroy_body(ids[0]).unwrap();
    assert_eq!(
        world.state_digest(DigestMode::ExactInternal).unwrap(),
        reverse.state_digest(DigestMode::ExactInternal).unwrap()
    );
    // 57 remaining contacts span eight batches on the resident scheduler.
    world
        .set_config(SolverConfig {
            min_parallel_color_constraints: 1,
            ..*world.config()
        })
        .unwrap();
    let mut queued = World2dSnapshot::default();
    world.capture_snapshot(&mut queued);
    let mut snapshot = World2dSnapshot::default();
    let ray = Ray2d {
        origin: Vec2::new(4.0, 2.0),
        dir: -Vec2::Y,
        max_t: 4.0,
    };
    let bounds = Aabb2::new(Vec2::new(3.5, 0.1), Vec2::new(4.5, 0.9));
    let mut out = Vec::new();
    #[cfg(feature = "std")]
    let pool = ResidentThreadPool::new(8);
    for scheduler in [
        &InlineScheduler as &dyn TaskScheduler,
        #[cfg(feature = "std")]
        &pool,
    ] {
        world.restore_snapshot(&queued).unwrap();
        let mut tick = |w: &mut World2d| {
            let replay_exits = w.step_index() == 1;
            w.capture_snapshot(&mut snapshot);
            w.restore_snapshot(&snapshot).unwrap();
            w.step_with_scheduler(1.0 / 60.0, scheduler).unwrap();
            if replay_exits {
                assert_eq!(w.events().contacts.len(), 2);
                assert_eq!(w.events().sensors.len(), 2);
                assert!(w.events().contacts[0].shape_b < w.events().contacts[1].shape_b);
                assert!(w.events().sensors[0].visitor_shape < w.events().sensors[1].visitor_shape);
            } else {
                assert!(w.events().contacts.is_empty());
                assert!(w.events().sensors.is_empty());
            }
            assert_eq!(
                w.cast_ray(ray, CollisionFilter::ALL)
                    .unwrap()
                    .unwrap()
                    .body_id,
                ids[2]
            );
            w.query_aabb(bounds, CollisionFilter::ALL, &mut out)
                .unwrap();
            assert_eq!(out.len(), 1);
            w.overlap_point(Vec2::new(4.0, 0.5), CollisionFilter::ALL, &mut out)
                .unwrap();
            assert_eq!(out.len(), 1);
            (
                w.events().contacts.as_ptr(),
                w.events().sensors.as_ptr(),
                out.as_ptr(),
            )
        };
        let buffers = tick(&mut world);
        assert_eq!(tick(&mut world), buffers);
        for i in 0..1_000 {
            if i % 16 == 0 {
                world.restore_snapshot(&queued).unwrap();
            }
            assert_eq!(tick(&mut world), buffers);
        }
    }
}

#[test]
fn pyramid_dispatch_respects_configured_cutoff() {
    struct NoDispatch;
    impl TaskScheduler for NoDispatch {
        fn worker_count(&self) -> usize {
            8
        }
        fn scope_workers(
            &self,
            kind: baryx_2d::core::scheduler::TaskKind,
            _: usize,
            _: &(dyn Fn(usize) + Send + Sync),
        ) {
            panic!("unexpected parallel stage {kind:?}");
        }
    }
    let mut w = World2d::try_with_config(
        -Vec2::Y * 9.81,
        SolverConfig {
            enable_sleeping: false,
            ..Default::default()
        },
    )
    .unwrap();
    let ground = w
        .create_body(BodyDesc2d::static_at(-Vec2::Y * 0.5))
        .unwrap();
    w.attach_shape(
        ground,
        ShapeDesc2d::new(Shape2d::Box(Box2d::try_new(Vec2::new(32., 0.5)).unwrap())),
    )
    .unwrap();
    // One rear traversal must not serialize the unrelated stack or lose its latch.
    let platform = w
        .create_body(BodyDesc2d::static_at(Vec2::new(50., 0.)))
        .unwrap();
    let surface = w
        .attach_shape(
            platform,
            ShapeDesc2d::new(Shape2d::Box(Box2d::try_new(Vec2::new(2., 0.1)).unwrap())),
        )
        .unwrap();
    w.set_one_way_surface(
        surface,
        Some(baryx_2d::OneWaySurface2d {
            normal: Vec2::Y,
            tolerance: 0.,
        }),
    )
    .unwrap();
    let mut visitor = BodyDesc2d::dynamic_at(Vec2::new(50., -0.25));
    visitor.linear_velocity = Vec2::Y * 4.;
    let moving = w.create_body(visitor).unwrap();
    w.attach_shape(
        moving,
        ShapeDesc2d::new(Shape2d::Circle(Circle2d::try_new(0.25).unwrap())),
    )
    .unwrap();
    for row in 0..32 {
        for col in 0..32 - row {
            let p = Vec2::new(
                (col as f32 - 15.5 + row as f32 * 0.5) * 1.05,
                row as f32 + 0.5,
            );
            let b = w.create_body(BodyDesc2d::dynamic_at(p)).unwrap();
            w.attach_shape(
                b,
                ShapeDesc2d::new(Shape2d::Box(Box2d::try_new(Vec2::splat(0.5)).unwrap())),
            )
            .unwrap();
        }
    }
    let mut serial = w.clone();
    serial
        .set_config(SolverConfig {
            min_parallel_color_constraints: usize::MAX,
            ..*w.config()
        })
        .unwrap();
    for _ in 0..12 {
        serial.step_with_scheduler(1. / 60., &NoDispatch).unwrap();
    }
    #[cfg(feature = "std")]
    {
        use std::sync::atomic::{AtomicBool, Ordering};
        struct Counted(ResidentThreadPool, AtomicBool, AtomicBool);
        impl TaskScheduler for Counted {
            fn worker_count(&self) -> usize {
                self.0.worker_count()
            }
            fn scope_workers(
                &self,
                kind: baryx_2d::core::scheduler::TaskKind,
                count: usize,
                f: &(dyn Fn(usize) + Send + Sync),
            ) {
                if kind == baryx_2d::core::scheduler::TaskKind::SolverGang {
                    self.1.store(true, Ordering::Relaxed);
                }
                if kind == baryx_2d::core::scheduler::TaskKind::FinalizeBodies {
                    self.2.store(true, Ordering::Relaxed);
                }
                self.0.scope_workers(kind, count, f);
            }
        }
        let pool = Counted(
            ResidentThreadPool::new(4),
            AtomicBool::new(false),
            AtomicBool::new(false),
        );
        for _ in 0..12 {
            w.step_with_scheduler(1. / 60., &pool).unwrap();
        }
        assert!(pool.1.load(Ordering::Relaxed));
        assert!(pool.2.load(Ordering::Relaxed));
        serial.set_config(*w.config()).unwrap();
        assert_eq!(
            serial.state_digest(DigestMode::ExactInternal).unwrap(),
            w.state_digest(DigestMode::ExactInternal).unwrap()
        );
    }
}

#[cfg(feature = "std")]
#[test]
fn pin_batches_and_mixed_joint_tails_match_across_workers() {
    // 1,921 pins fill a 16-worker dispatch with one active lane in the tail.
    // The same color contains 41 springs. A later color shares a static body.
    let mut base = World2d::try_with_config(
        -Vec2::Y,
        SolverConfig {
            enable_sleeping: false,
            ..Default::default()
        },
    )
    .unwrap();
    let ground = base.create_body(BodyDesc2d::static_at(Vec2::ZERO)).unwrap();
    for i in 0..1962 {
        let x = 3. * i as f32;
        let a = base
            .create_body(BodyDesc2d::dynamic_at(Vec2::new(x, 0.)))
            .unwrap();
        let b = base
            .create_body(BodyDesc2d::dynamic_at(Vec2::new(x + 1., 0.)))
            .unwrap();
        for body in [a, b] {
            let mut shape = ShapeDesc2d::new(Shape2d::Circle(Circle2d::try_new(0.4).unwrap()));
            shape.filter = CollisionFilter::NONE;
            base.attach_shape(body, shape).unwrap();
        }
        base.set_body_velocity(b, Vec2::new(0.125, 0.25), i as f32 * 0.002)
            .unwrap();
        let arm = Vec2::new(0.5, 0.125);
        let mut d = JointDesc2d::revolute(a, b, arm, arm - Vec2::X);
        if i >= 1921 {
            d.hertz = 10.;
        }
        base.create_joint(d).unwrap();
        base.create_joint(JointDesc2d::revolute(
            ground,
            a,
            Vec2::new(x, 0.),
            Vec2::ZERO,
        ))
        .unwrap();
    }
    let run = |simd_mode, scheduler: &dyn TaskScheduler| {
        let mut w = base.clone();
        for warm in [true, true, false, true] {
            w.set_config(SolverConfig {
                simd_mode,
                enable_warm_starting: warm,
                ..*w.config()
            })
            .unwrap();
            w.step_with_scheduler(1. / 60., scheduler).unwrap();
        }
        assert!(w.events().quarantined.is_empty());
        w.state_digest(DigestMode::ExactInternal).unwrap()
    };
    let expected = run(SimdMode::Scalar4, &InlineScheduler);
    for workers in 1..=16 {
        let pool = ResidentThreadPool::new(workers);
        for mode in [SimdMode::Scalar4, SimdMode::Wide4, SimdMode::Auto] {
            assert_eq!(expected, run(mode, &pool), "{mode:?}, {workers} workers");
        }
    }
}

#[test]
fn two_point_heavy_on_light_settles_below_ten_millimeters() {
    let mut w = World2d::try_with_config(
        Vec2::new(0., -9.81),
        SolverConfig {
            enable_sleeping: false,
            ..Default::default()
        },
    )
    .unwrap();
    let ground = w
        .create_body(BodyDesc2d::static_at(Vec2::new(0., -0.5)))
        .unwrap();
    let a = w
        .create_body(BodyDesc2d::dynamic_at(Vec2::new(0., 0.5)))
        .unwrap();
    let b = w
        .create_body(BodyDesc2d::dynamic_at(Vec2::new(0., 1.5)))
        .unwrap();
    for id in [ground, a, b] {
        let mut shape = ShapeDesc2d::new(Shape2d::Box(
            Box2d::try_new(Vec2::new(if id == ground { 2048. } else { 0.5 }, 0.5)).unwrap(),
        ));
        shape.density = if id == b { 100. } else { 1. };
        shape.friction = 0.6;
        w.attach_shape(id, shape).unwrap();
    }
    for tick in 1..=360 {
        w.step_with_scheduler(1. / 60., &InlineScheduler).unwrap();
        let low = w.body_transform(a).unwrap().p.y;
        let top = w.body_transform(b).unwrap().p.y;
        assert!(w.events().quarantined.is_empty());
        if tick > 120 {
            assert!(
                (low - 0.5).abs() < 0.01 && (top - low - 1.).abs() < 0.01,
                "tick {tick}: {low}, {top}"
            );
        }
    }
}
