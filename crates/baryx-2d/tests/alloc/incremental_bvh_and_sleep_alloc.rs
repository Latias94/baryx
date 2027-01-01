//! Incremental BVH publication, sleep and sensor contracts.
use baryx_2d::{
    BodyDesc2d, DigestMode, JointDesc2d, QueryFilter2d, ShapeDesc2d, World2d, World2dSnapshot,
    core::{scheduler::ResidentThreadPool, solver_sets::SolverConfig},
    foundation::{
        bvh::{CollisionFilter, Ray2d},
        math::{Transform2, Vec2},
        simd::SimdMode,
    },
    geom::{Box2d, Circle2d, Shape2d},
};
const DT: f32 = 1. / 60.;
fn disk(sensor: bool) -> ShapeDesc2d {
    let mut d = ShapeDesc2d::new(Shape2d::Circle(Circle2d::try_new(0.2).unwrap()));
    d.is_sensor = sensor;
    d
}
fn digest(w: &World2d) -> [u8; 32] {
    w.state_digest(DigestMode::ExactInternal).unwrap()
}
fn forks(w: &World2d) -> [World2d; 2] {
    let mut snap = World2dSnapshot::default();
    w.capture_snapshot_read_only(&mut snap).unwrap();
    let mut a = World2d::new();
    a.restore_snapshot(&snap).unwrap();
    let mut bytes = Vec::new();
    w.encode_binary_state(&mut bytes).unwrap();
    let mut b = World2d::new();
    b.decode_binary_state(&bytes).unwrap();
    assert_eq!(digest(w), digest(&a));
    assert_eq!(digest(w), digest(&b));
    [a, b]
}

fn static_churn() {
    let mut w = World2d::try_with_config(
        Vec2::ZERO,
        SolverConfig {
            sleep_time_threshold: 2. * DT,
            ..Default::default()
        },
    )
    .unwrap();
    let mut last = None;
    for i in 0..50_000 {
        let p = Vec2::new((i % 500) as f32, (i / 500) as f32);
        let id = w.create_body(BodyDesc2d::static_at(p)).unwrap();
        last = Some(w.attach_shape(id, disk(false)).unwrap());
    }
    let ray = Ray2d {
        origin: Vec2::new(499., 101.),
        dir: -Vec2::Y,
        max_t: 3.,
    };
    assert_eq!(
        w.sync_queries()
            .unwrap()
            .cast_ray(ray, QueryFilter2d::ALL)
            .unwrap()
            .unwrap()
            .shape_id,
        last.unwrap()
    );
    let initial = w.stats().static_bvh_rebuilds;
    assert_eq!(initial, 1);
    let mut movers = Vec::new();
    for i in 0..500 {
        let id = w
            .create_body(BodyDesc2d::dynamic_at(Vec2::new(i as f32, -2.)))
            .unwrap();
        w.attach_shape(id, disk(false)).unwrap();
        movers.push(id);
    }
    let mut snapshot = World2dSnapshot::default();
    let mut cycle = || {
        for &id in &movers {
            w.wake_body(id).unwrap();
        }
        w.step(DT).unwrap();
        assert_eq!(w.awake_dynamic_body_count(), 500);
        w.capture_snapshot(&mut snapshot);
        w.step(DT).unwrap();
        assert_eq!(w.stats().sleeping_dynamic_body_count, 500);
        w.restore_snapshot(&snapshot).unwrap();
        assert_eq!(w.awake_dynamic_body_count(), 500);
        w.step(DT).unwrap();
        assert_eq!(w.stats().sleeping_dynamic_body_count, 500);
        assert_eq!(
            w.cast_ray(ray, QueryFilter2d::ALL)
                .unwrap()
                .unwrap()
                .shape_id,
            last.unwrap()
        );
        assert_eq!(w.stats().static_bvh_rebuilds, initial);
    };
    for _ in 0..3 {
        cycle();
    }
    let before = crate::ALLOC.counts();
    for _ in 0..3 {
        cycle();
    }
    assert_eq!(crate::ALLOC.counts(), before);
}

fn drift_and_settling() {
    // Below both instantaneous thresholds for the entire window. Translation
    // and pure rotation must independently escape their anchor spheres.
    let mut w = World2d::try_with_config(Vec2::ZERO, Default::default()).unwrap();
    let linear = w
        .create_body(BodyDesc2d {
            linear_velocity: Vec2::X * 0.03,
            ..Default::default()
        })
        .unwrap();
    let spin = w
        .create_body(BodyDesc2d {
            angular_velocity: 0.02,
            ..BodyDesc2d::dynamic_at(Vec2::Y * 4.)
        })
        .unwrap();
    w.attach_shape(linear, disk(false)).unwrap();
    w.attach_shape(
        spin,
        ShapeDesc2d::new(Shape2d::Box(Box2d::try_new(Vec2::new(1., 0.1)).unwrap())),
    )
    .unwrap();
    for _ in 0..7 {
        w.step(DT).unwrap();
    }
    assert!(w.body_sleep_time(linear).unwrap() > 0.);
    let mut copies = forks(&w);
    for _ in 0..60 {
        w.step(DT).unwrap();
        for id in [linear, spin] {
            assert_eq!(w.is_body_awake(id), Some(true));
        }
        for copy in &mut copies {
            copy.step(DT).unwrap();
            assert_eq!(digest(&w), digest(copy));
        }
    }
    // A weak compressed spring moves more slowly than either sleep threshold.
    let mut spring = World2d::try_with_config(Vec2::ZERO, Default::default()).unwrap();
    let base = spring
        .create_body(BodyDesc2d::static_at(Vec2::ZERO))
        .unwrap();
    let load = spring
        .create_body(BodyDesc2d::dynamic_at(Vec2::Y * 0.8))
        .unwrap();
    spring.attach_shape(load, disk(false)).unwrap();
    spring
        .create_joint(JointDesc2d::pogo(
            base,
            load,
            Vec2::ZERO,
            Vec2::ZERO,
            Vec2::Y,
            1.,
            0.02,
            0.7,
        ))
        .unwrap();
    for _ in 0..60 {
        spring.step(DT).unwrap();
        assert_eq!(spring.is_body_awake(load), Some(true));
        assert_eq!(spring.body_sleep_time(load), Some(0.));
    }
    assert!(spring.body_velocity(load).unwrap().0.y > 0.);
    let mut expected = None;
    for workers in 1..=8 {
        let pool = ResidentThreadPool::new(workers);
        for simd_mode in [SimdMode::Scalar4, SimdMode::Wide4, SimdMode::Auto] {
            let mut w = World2d::try_with_config(
                -Vec2::Y * 9.81,
                SolverConfig {
                    simd_mode,
                    min_parallel_color_constraints: 1,
                    sleep_linear_threshold: 0.6,
                    sleep_angular_threshold: 0.6,
                    ..Default::default()
                },
            )
            .unwrap();
            let anchor = w
                .create_body(BodyDesc2d::static_at(Vec2::new(0., 4.)))
                .unwrap();
            let offset = Vec2::new(0.1, -1.);
            let bob = w
                .create_body(BodyDesc2d::dynamic_at(Vec2::new(0., 4.) + offset))
                .unwrap();
            w.attach_shape(bob, disk(false)).unwrap();
            w.create_joint(JointDesc2d::revolute(anchor, bob, Vec2::ZERO, -offset))
                .unwrap();
            // Keep a full wide color after the stack sleeps so the pool also
            // exercises the parallel solver path on the turning-point frames.
            for j in 1..16 {
                let arm = -Vec2::X * (j as f32);
                let other = w
                    .create_body(BodyDesc2d::dynamic_at(Vec2::new(0., 4.) + arm + offset))
                    .unwrap();
                w.attach_shape(other, disk(false)).unwrap();
                w.create_joint(JointDesc2d::revolute(anchor, other, arm, -offset))
                    .unwrap();
            }
            let mut stack = Vec::new();
            for i in 0..=3 {
                let p = Vec2::new(4., i as f32);
                let b = w
                    .create_body(if i == 0 {
                        BodyDesc2d::static_at(p)
                    } else {
                        BodyDesc2d::dynamic_at(p)
                    })
                    .unwrap();
                w.attach_shape(
                    b,
                    ShapeDesc2d::new(Shape2d::Box(Box2d::try_new(Vec2::splat(0.5)).unwrap())),
                )
                .unwrap();
                if i != 0 {
                    stack.push(b);
                }
            }
            let mut turns = 0;
            let mut previous = 0.;
            let mut trace = Vec::new();
            for _ in 0..150 {
                w.step_with_scheduler(DT, &pool).unwrap();
                let v = w.body_velocity(bob).unwrap().0.x;
                if previous * v < 0. {
                    turns += 1;
                }
                previous = v;
                assert_eq!(w.is_body_awake(bob), Some(true));
                trace.push(digest(&w));
            }
            assert!(turns >= 2);
            assert!(stack.iter().all(|&id| w.is_body_awake(id) == Some(false)));
            if let Some(reference) = &expected {
                assert_eq!(reference, &trace);
            } else {
                expected = Some(trace);
            }
        }
    }
}

fn sensors() {
    let mut w = World2d::try_with_config(Vec2::ZERO, Default::default()).unwrap();
    let zone = w.create_body(BodyDesc2d::static_at(Vec2::ZERO)).unwrap();
    let first = w.attach_shape(zone, disk(true)).unwrap();
    let sleeper = w
        .create_body(BodyDesc2d {
            start_asleep: true,
            ..Default::default()
        })
        .unwrap();
    let visitor = w.attach_shape(sleeper, disk(false)).unwrap();
    let fixed = w.create_body(BodyDesc2d::static_at(Vec2::X * 2.)).unwrap();
    let wall = w.attach_shape(fixed, disk(false)).unwrap();
    let mover = w
        .create_body(BodyDesc2d::kinematic_at(-Vec2::X * 2.))
        .unwrap();
    let trigger = w.attach_shape(mover, disk(true)).unwrap();
    w.step(DT).unwrap();
    assert_eq!(w.events().sensors.len(), 1);
    let enter = w.events().sensors[0];
    assert!(enter.entered);
    assert_eq!((enter.sensor_shape, enter.visitor_shape), (first, visitor));
    // Repeated crossings and stationary overlaps share the same warmed table.
    let mut sweep = w.clone();
    let mut cross = || {
        for speed in [360., -360.] {
            sweep.set_body_velocity(mover, Vec2::X * speed, 0.).unwrap();
            sweep.step(DT).unwrap();
            assert_eq!(sweep.events().sensors.len(), 6);
            assert_eq!(sweep.is_body_awake(sleeper), Some(false));
        }
    };
    for _ in 0..3 {
        cross();
    }
    let before = crate::ALLOC.counts();
    for _ in 0..8 {
        cross();
    }
    assert_eq!(crate::ALLOC.counts(), before);
    let [a, b] = forks(&w);
    let mut worlds = [w, a, b];
    for tick in 0..7 {
        for w in &mut worlds {
            match tick {
                0 => w.set_body_velocity(mover, Vec2::X * 360., 0.).unwrap(),
                1 => w.set_body_velocity(mover, Vec2::ZERO, 0.).unwrap(),
                2 => w.set_shape_filter(first, CollisionFilter::NONE).unwrap(),
                3 => w.set_shape_filter(first, CollisionFilter::ALL).unwrap(),
                4 => w.set_body_transform(mover, Transform2::default()).unwrap(),
                5 => w.destroy_body(zone).unwrap(),
                _ => (),
            }
            w.step(DT).unwrap();
            assert_eq!(w.is_body_awake(sleeper), Some(false));
            let events = &w.events().sensors;
            if tick == 0 {
                assert_eq!(events.len(), 6);
                for (pair, (a, b)) in events.as_chunks::<2>().0.iter().zip([
                    (first, trigger),
                    (trigger, visitor),
                    (trigger, wall),
                ]) {
                    assert!(pair[0].entered && !pair[1].entered);
                    assert!(
                        pair.iter()
                            .all(|e| (e.sensor_shape, e.visitor_shape) == (a, b))
                    );
                }
            } else if tick == 2 || tick == 3 {
                assert_eq!(events.len(), 1);
                assert_eq!(events[0].entered, tick == 3);
            } else if tick == 4 || tick == 5 {
                assert_eq!(events.len(), 2);
                assert!(events.iter().all(|e| e.entered == (tick == 4)));
                assert!(
                    events
                        .iter()
                        .any(|e| e.sensor_shape == first && e.visitor_shape == trigger)
                );
            } else {
                assert!(events.is_empty());
            }
        }
        for copy in &worlds[1..] {
            assert_eq!(digest(&worlds[0]), digest(copy));
            assert_eq!(worlds[0].events().sensors, copy.events().sensors);
        }
    }
}

#[test]
fn publication_sleep_and_sensor_contracts() {
    crate::measure();
    sensors();
    drift_and_settling();
    static_churn();
}

#[test]
fn passive_hinge_replay_and_allocation_contract() {
    crate::measure();
    let mut w = World2d::try_with_config(
        Vec2::ZERO,
        SolverConfig {
            enable_sleeping: false,
            min_parallel_color_constraints: 1,
            ..Default::default()
        },
    )
    .unwrap();
    let a = w.create_body(BodyDesc2d::static_at(Vec2::ZERO)).unwrap();
    for i in 0..32 {
        let p = Vec2::X * (i as f32);
        let b = w.create_body(BodyDesc2d::dynamic_at(p)).unwrap();
        w.attach_shape(b, disk(false)).unwrap();
        w.set_body_angular_velocity(b, 12.).unwrap();
        w.create_joint(JointDesc2d::revolute(a, b, p, Vec2::ZERO).with_max_friction_torque(0.001))
            .unwrap();
    }
    for _ in 0..4 {
        w.step(DT).unwrap();
    }
    let before = crate::ALLOC.counts();
    for _ in 0..8 {
        w.step(DT).unwrap();
    }
    assert_eq!(crate::ALLOC.counts(), before);
    let [mut snap, mut decoded] = forks(&w);
    let mut bytes = Vec::new();
    w.encode_binary_state(&mut bytes).unwrap();
    let mut again = Vec::new();
    decoded.encode_binary_state(&mut again).unwrap();
    assert_eq!(bytes, again);
    snap.step(DT).unwrap();
    decoded.step(DT).unwrap();
    assert_eq!(digest(&snap), digest(&decoded));
    let mut baseline = None;
    for n in 1..=16 {
        let pool = ResidentThreadPool::new(n);
        for simd_mode in [
            SimdMode::Scalar4,
            SimdMode::Wide4,
            #[cfg(target_arch = "x86_64")]
            SimdMode::Avx2,
        ] {
            decoded.decode_binary_state(&bytes).unwrap();
            decoded
                .set_config(SolverConfig {
                    simd_mode,
                    enable_sleeping: false,
                    min_parallel_color_constraints: 1,
                    ..Default::default()
                })
                .unwrap();
            for _ in 0..3 {
                decoded.step_with_scheduler(DT, &pool).unwrap();
            }
            let result = digest(&decoded);
            assert_eq!(*baseline.get_or_insert(result), result, "{n} {simd_mode:?}");
        }
    }
}

#[test]
fn polygon_pile_is_bit_exact_and_allocation_free_after_warmup() {
    use baryx_2d::{foundation::math::Rot2, geom::ConvexPolygon2d};
    crate::measure();
    let config = SolverConfig {
        enable_sleeping: false,
        min_parallel_color_constraints: 1,
        ..Default::default()
    };
    let mut seed = World2d::try_with_config(-Vec2::Y * 9.81, config).unwrap();
    let floor = seed
        .create_body(BodyDesc2d::static_at(-Vec2::Y * 0.5))
        .unwrap();
    seed.attach_shape(
        floor,
        ShapeDesc2d::new(Shape2d::Box(Box2d::try_new(Vec2::new(20., 0.5)).unwrap())),
    )
    .unwrap();
    let ring: [Vec2; 8] = core::array::from_fn(|i| {
        Rot2::from_radians(i as f32 * core::f32::consts::FRAC_PI_4).rotate(Vec2::X * 0.49)
    });
    let poly = ConvexPolygon2d::try_from_points(&ring, 0.01).unwrap();
    // Diagonal broadphase neighbors take this above the 512-pair distribution cutoff.
    for i in 0..180 {
        let p = Vec2::new((i % 18) as f32 - 8.5, (i / 18) as f32 + 0.5);
        let id = seed.create_body(BodyDesc2d::dynamic_at(p)).unwrap();
        let mut shape = ShapeDesc2d::new(Shape2d::Polygon(poly));
        shape.local_transform.q = Rot2::from_radians(0.007 * (i % 5) as f32);
        shape.friction = if i % 2 == 0 { 0.25 } else { 0.6 };
        seed.attach_shape(id, shape).unwrap();
    }
    let mut snap = World2dSnapshot::default();
    seed.capture_snapshot(&mut snap);
    let mut baseline = None;
    for n in 1..=16 {
        let pool = ResidentThreadPool::new(n);
        for simd_mode in [
            SimdMode::Scalar4,
            SimdMode::Wide4,
            #[cfg(target_arch = "x86_64")]
            SimdMode::Avx2,
        ] {
            let mut w = World2d::new();
            w.restore_snapshot(&snap).unwrap();
            w.set_config(SolverConfig {
                simd_mode,
                ..config
            })
            .unwrap();
            let mut trace = [[0; 32]; 4];
            for state in &mut trace {
                w.step_with_scheduler(DT, &pool).unwrap();
                *state = digest(&w);
            }
            assert_eq!(*baseline.get_or_insert(trace), trace, "{n} {simd_mode:?}");
            if n == 1 || n == 8 {
                // Warm both alternating contact buffers and the graph as the stack settles.
                for _ in 0..20 {
                    w.step_with_scheduler(DT, &pool).unwrap();
                }
                let before = crate::ALLOC.counts();
                for _ in 0..3 {
                    w.step_with_scheduler(DT, &pool).unwrap();
                }
                assert_eq!(before, crate::ALLOC.counts(), "{n} {simd_mode:?}");
            }
        }
    }
}

#[test]
fn polygon_delta_merge_and_axis_replay_allocate_nothing() {
    crate::measure();
    let mut w = World2d::try_with_config(
        Vec2::ZERO,
        SolverConfig {
            enable_sleeping: false,
            ..Default::default()
        },
    )
    .unwrap();
    let poly = ShapeDesc2d::new(Shape2d::Polygon(
        Box2d::try_new(Vec2::splat(0.5)).unwrap().to_polygon(),
    ));
    let mut movers = Vec::new();
    for i in 0..16 {
        let p = Vec2::X * (i as f32 * 5.);
        for offset in [0., 2.] {
            let b = w
                .create_body(BodyDesc2d::static_at(p + Vec2::X * offset))
                .unwrap();
            w.attach_shape(b, poly.clone()).unwrap();
        }
        let b = w
            .create_body(BodyDesc2d::dynamic_at(p + Vec2::Y * 1.03))
            .unwrap();
        w.attach_shape(b, poly.clone()).unwrap();
        movers.push((b, p));
    }
    let mut snap = World2dSnapshot::default();
    let mut cycle = || {
        for x in [0., 0.125, 2., 2.125] {
            for &(b, p) in &movers {
                w.set_body_transform(
                    b,
                    Transform2 {
                        p: p + Vec2::new(x, 1.03),
                        ..Transform2::IDENTITY
                    },
                )
                .unwrap();
            }
            w.step(DT).unwrap();
            w.step(DT).unwrap();
        }
        w.capture_snapshot(&mut snap);
        w.restore_snapshot(&snap).unwrap();
        w.step(DT).unwrap();
    };
    for _ in 0..4 {
        cycle();
    }
    let before = crate::ALLOC.counts();
    for _ in 0..4 {
        cycle();
    }
    assert_eq!(crate::ALLOC.counts(), before);
}
