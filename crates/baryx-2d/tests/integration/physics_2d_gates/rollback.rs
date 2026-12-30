//! Configuration, lifecycle and rollback invariants shared by the 2D gates.

use super::*;
use baryx_2d::core::events::{ContactEvent, SensorEvent};
use baryx_2d::foundation::error::PhysicsError;
use baryx_2d::foundation::id::BodyId;

const DT: f32 = 1.0 / 60.0;

fn exact(world: &World2d) -> [u8; 32] {
    world.state_digest(DigestMode::ExactInternal).unwrap()
}

fn circle(radius: f32) -> ShapeDesc2d {
    ShapeDesc2d::new(Shape2d::Circle(Circle2d::try_new(radius).unwrap()))
}

#[test]
fn set_config_validates_before_replacing_any_field() {
    let mut world = World2d::new();
    let valid = SolverConfig {
        substeps: 2,
        contact_hertz: 17.0,
        ..SolverConfig::default()
    };
    world.set_config(valid).unwrap();
    let before = exact(&world);
    #[cfg(feature = "f64-world")]
    let mut hybrid = baryx_2d::World2dF64::new();
    #[cfg(feature = "f64-world")]
    hybrid.set_config(valid).unwrap();
    let mut reject = |config, error| {
        assert_eq!(world.set_config(config), Err(error));
        assert_eq!(*world.config(), valid);
        assert_eq!(exact(&world), before);
        #[cfg(feature = "f64-world")]
        {
            assert_eq!(hybrid.set_config(config), Err(error));
            assert_eq!(*hybrid.config(), valid);
        }
    };
    let invalid = PhysicsError::InvalidParameter;
    reject(
        SolverConfig {
            substeps: 0,
            ..valid
        },
        invalid,
    );
    reject(
        SolverConfig {
            static_hertz_multiplier: 0.0,
            ..valid
        },
        invalid,
    );
    let fields: [fn(&mut SolverConfig) -> &mut f32; 10] = [
        |c| &mut c.contact_hertz,
        |c| &mut c.static_hertz_multiplier,
        |c| &mut c.contact_damping_ratio,
        |c| &mut c.max_contact_push_speed,
        |c| &mut c.restitution_threshold,
        |c| &mut c.speculative_distance,
        |c| &mut c.linear_slop,
        |c| &mut c.sleep_linear_threshold,
        |c| &mut c.sleep_angular_threshold,
        |c| &mut c.sleep_time_threshold,
    ];
    for field in fields {
        for (value, error) in [
            (f32::NAN, PhysicsError::NonFinite),
            (f32::INFINITY, PhysicsError::NonFinite),
            (-1.0, invalid),
        ] {
            let mut config = valid;
            *field(&mut config) = value;
            reject(config, error);
        }
    }
}

#[test]
fn destruction_queues_both_ends_once_across_slot_reuse_and_rollback() {
    let mut world = World2d::try_with_config(Vec2::ZERO, SolverConfig::default()).unwrap();
    let solid = world.create_body(BodyDesc2d::static_at(Vec2::X)).unwrap();
    let a = world.attach_shape(solid, circle(0.5)).unwrap();
    let visitor = world.create_body(BodyDesc2d::default()).unwrap();
    let b = world.attach_shape(visitor, circle(0.5)).unwrap();
    let sensor = world
        .create_body(BodyDesc2d::static_at(Vec2::ZERO))
        .unwrap();
    let s = world
        .attach_shape(sensor, {
            let mut desc = circle(2.0);
            desc.is_sensor = true;
            desc
        })
        .unwrap();
    world.step_with_scheduler(DT, &InlineScheduler).unwrap();
    assert_eq!(world.events().contacts[0].kind, ContactEventKind::Begin);
    assert!(world.events().sensors[0].entered);
    let exit = SensorEvent {
        sensor_shape: s,
        visitor_shape: b,
        sensor_body: sensor,
        visitor_body: visitor,
        entered: false,
    };
    let end = ContactEvent {
        shape_a: a,
        shape_b: b,
        body_a: solid,
        body_b: visitor,
        kind: ContactEventKind::End,
    };

    let mut sensor_first = world.clone();
    sensor_first.destroy_body(sensor).unwrap();
    sensor_first
        .step_with_scheduler(DT, &InlineScheduler)
        .unwrap();
    assert_eq!(sensor_first.events().sensors, [exit]);
    assert!(sensor_first.events().contacts.is_empty());

    world.destroy_body(visitor).unwrap();
    assert_eq!(world.events().contacts[0].kind, ContactEventKind::Begin);
    let replacement = world
        .create_body(BodyDesc2d::dynamic_at(Vec2::new(10.0, 0.0)))
        .unwrap();
    let new_shape = world.attach_shape(replacement, circle(0.5)).unwrap();
    assert_eq!(new_shape.index, b.index);
    assert_ne!(new_shape.generation, b.generation);
    let mut pending = World2dSnapshot::default();
    world.capture_snapshot(&mut pending);
    let queued = exact(&world);
    assert!(
        world
            .step_with_scheduler(f32::NAN, &InlineScheduler)
            .is_err()
    );
    for _ in 0..2 {
        assert_eq!(exact(&world), queued);
        world.step_with_scheduler(DT, &InlineScheduler).unwrap();
        assert_eq!(world.events().contacts, [end]);
        assert_eq!(world.events().sensors, [exit]);
        world.step_with_scheduler(DT, &InlineScheduler).unwrap();
        assert!(world.events().contacts.is_empty());
        assert!(world.events().sensors.is_empty());
        world.restore_snapshot(&pending).unwrap();
    }
}

#[test]
fn exact_internal_distinguishes_descriptors_and_free_generations() {
    let build = |body: BodyDesc2d, shape: ShapeDesc2d, length: f32| {
        let mut w = World2d::new();
        let a = w.create_body(BodyDesc2d::static_at(Vec2::X)).unwrap();
        // Static geometry isolates the descriptor from derived dynamic mass properties.
        w.attach_shape(a, shape).unwrap();
        let b = w.create_body(body).unwrap();
        w.create_joint(JointDesc2d::distance(a, b, Vec2::ZERO, Vec2::ZERO, length))
            .unwrap();
        w
    };
    let body = BodyDesc2d::default();
    let shape = circle(0.5);
    let base = build(body, shape.clone(), 1.0);
    let check = |other: &World2d| {
        assert_eq!(
            base.state_digest(DigestMode::Semantic),
            other.state_digest(DigestMode::Semantic)
        );
        assert_ne!(exact(&base), exact(other));
    };
    check(&build(
        BodyDesc2d {
            gravity_scale: 0.5,
            ..body
        },
        shape.clone(),
        1.0,
    ));
    check(&build(
        BodyDesc2d {
            user_data: 33,
            ..body
        },
        shape.clone(),
        1.0,
    ));
    check(&build(
        BodyDesc2d {
            is_bullet: true,
            ..body
        },
        shape.clone(),
        1.0,
    ));
    check(&build(body, circle(0.6), 1.0));
    check(&build(
        body,
        {
            let mut desc = shape.clone();
            desc.density = 3.0;
            desc
        },
        1.0,
    ));
    check(&build(
        body,
        {
            let mut desc = shape.clone();
            desc.enable_hit_events = true;
            desc
        },
        1.0,
    ));
    check(&build(
        body,
        {
            let mut desc = shape.clone();
            desc.user_data = 44;
            desc
        },
        1.0,
    ));
    check(&build(body, shape, 1.1));
    let mut changed = base.clone();
    changed
        .set_config(SolverConfig {
            contact_hertz: 24.0,
            ..*base.config()
        })
        .unwrap();
    check(&changed);
    changed
        .set_config(SolverConfig {
            enable_determinism_log: true,
            simd_mode: SimdMode::Scalar4,
            ..*base.config()
        })
        .unwrap();
    assert_eq!(exact(&base), exact(&changed));

    let mut recycled = base.clone();
    let id = recycled.create_body(body).unwrap();
    recycled.destroy_body(id).unwrap();
    check(&recycled);
    let first = exact(&recycled);
    let id = recycled.create_body(body).unwrap();
    recycled.destroy_body(id).unwrap();
    assert_ne!(first, exact(&recycled));
}

#[cfg(feature = "f64-world")]
#[test]
fn hybrid_digest_preserves_world_precision_and_pending_exits() {
    use baryx_2d::foundation::math::DVec2;
    use baryx_2d::{World2dF64, World2dF64Snapshot};
    let mut w = World2dF64::new();
    let p = DVec2::new(100_000_000.0, 0.0);
    let mut other = w.clone();
    other
        .create_body_f64(DVec2::new(p.x + 0.001, p.y), BodyDesc2d::default())
        .unwrap();
    let visitor = w.create_body_f64(p, BodyDesc2d::default()).unwrap();
    assert_eq!(
        p.sub_to_f32(w.origin()),
        other
            .body_transform(visitor)
            .unwrap()
            .p
            .sub_to_f32(other.origin())
    );
    for mode in [DigestMode::Semantic, DigestMode::ExactInternal] {
        assert_ne!(
            w.state_digest(mode).unwrap(),
            other.state_digest(mode).unwrap()
        );
    }
    let semantic = w.state_digest(DigestMode::Semantic).unwrap();
    w.set_origin(p).unwrap();
    assert_eq!(semantic, w.state_digest(DigestMode::Semantic).unwrap());
    w.attach_shape(visitor, circle(0.5)).unwrap();
    let sensor = w
        .create_body_f64(p, BodyDesc2d::static_at(Vec2::ZERO))
        .unwrap();
    w.attach_shape(sensor, {
        let mut desc = circle(1.0);
        desc.is_sensor = true;
        desc
    })
    .unwrap();
    w.step_with_scheduler(DT, &InlineScheduler).unwrap();
    w.destroy_body(sensor).unwrap();
    let mut saved = World2dF64Snapshot::default();
    w.capture_snapshot(&mut saved);
    let hash = w.state_digest(DigestMode::ExactInternal).unwrap();
    for _ in 0..2 {
        assert_eq!(hash, w.state_digest(DigestMode::ExactInternal).unwrap());
        w.step_with_scheduler(DT, &InlineScheduler).unwrap();
        assert_eq!(w.events().sensors.len(), 1);
        assert!(!w.events().sensors[0].entered);
        w.restore_snapshot(&saved).unwrap();
    }
}

#[test]
fn nested_replay_matches_confirmed_ticks_over_10_000_steps() {
    fn advance(w: &mut World2d, id: BodyId, inputs: &[f32]) {
        let impulse = inputs[w.step_index() as usize];
        if impulse != 0.0 {
            w.apply_impulse(id, Vec2::new(0.0, impulse)).unwrap();
        }
        w.step_with_scheduler(DT, &InlineScheduler).unwrap();
    }
    let mut predicted = World2d::new();
    let floor = predicted
        .create_body(BodyDesc2d::static_at(Vec2::new(0.0, -0.5)))
        .unwrap();
    predicted
        .attach_shape(
            floor,
            ShapeDesc2d::new(Shape2d::Box(Box2d::try_new(Vec2::new(5.0, 0.5)).unwrap())),
        )
        .unwrap();
    let id = predicted
        .create_body(BodyDesc2d::dynamic_at(Vec2::new(0.0, 0.5)))
        .unwrap();
    predicted.attach_shape(id, circle(0.5)).unwrap();
    let mut oracle = predicted.clone();
    let mut confirmed = World2d::new();
    let mut ring = RollbackRing::try_with_capacity(16).unwrap();
    predicted.capture_snapshot(ring.next_capture_slot());
    let mut inputs = vec![0.0; 10_000];
    let mut arrival = 8;
    let mut sequence = 0;
    for tick in 1..=10_000 {
        advance(&mut predicted, id, &inputs);
        predicted.capture_snapshot(ring.next_capture_slot());
        if tick == arrival {
            let delay = 1 + sequence % 8;
            inputs[(tick - delay) as usize] += 0.25;
            predicted
                .restore_snapshot(ring.find_step(tick - delay).unwrap())
                .unwrap();
            ring.truncate_after(tick - delay);
            // A second, earlier correction arrives during replay, before catching up.
            if delay > 2 && delay < 8 {
                advance(&mut predicted, id, &inputs);
                predicted.capture_snapshot(ring.next_capture_slot());
                let earlier = tick - delay - 1;
                inputs[earlier as usize] += 0.125;
                predicted
                    .restore_snapshot(ring.find_step(earlier).unwrap())
                    .unwrap();
                ring.truncate_after(earlier);
            }
            while predicted.step_index() < tick {
                advance(&mut predicted, id, &inputs);
                predicted.capture_snapshot(ring.next_capture_slot());
            }
            arrival += 3 + sequence % 15;
            sequence += 1;
        }
        // No later packet can change inputs eight ticks behind the prediction frontier.
        if tick > 8 {
            advance(&mut oracle, id, &inputs);
            confirmed
                .restore_snapshot(ring.find_step(tick - 8).unwrap())
                .unwrap();
            assert_eq!(
                exact(&confirmed),
                exact(&oracle),
                "confirmed tick {}",
                tick - 8
            );
        }
    }
    while oracle.step_index() < predicted.step_index() {
        advance(&mut oracle, id, &inputs);
        confirmed
            .restore_snapshot(ring.find_step(oracle.step_index()).unwrap())
            .unwrap();
        assert_eq!(exact(&confirmed), exact(&oracle));
    }
    assert_eq!(exact(&predicted), exact(&oracle));
}
