//! Cross-system regression cases for host edits, swept contacts and sleep.

use baryx_2d::prelude::*;
const DT: f32 = 1. / 60.;
fn world() -> World2d {
    World2d::try_with_config(Vec2::ZERO, SolverConfig::default()).unwrap()
}

fn round_trip(w: &World2d) -> World2d {
    let mut bytes = Vec::new();
    w.encode_binary_state(&mut bytes).unwrap();
    let mut copy = world();
    copy.decode_binary_state(&bytes).unwrap();
    let mut encoded = Vec::new();
    copy.encode_binary_state(&mut encoded).unwrap();
    assert_eq!(encoded, bytes);
    assert_eq!(diff_world_state_2d(w, &copy), None);
    let mut snapshot = World2dSnapshot::default();
    w.capture_snapshot(&mut snapshot);
    copy.restore_snapshot(&snapshot).unwrap();
    assert_eq!(diff_world_state_2d(w, &copy), None);
    copy
}

fn rect(x: f32, y: f32) -> ShapeDesc2d {
    let mut d = ShapeDesc2d::new(Shape2d::Box(Box2d::try_new(Vec2::new(x, y)).unwrap()));
    d.friction = 0.;
    d
}

fn add(w: &mut World2d, d: BodyDesc2d, s: ShapeDesc2d) -> (BodyId, ShapeId) {
    let b = w.create_body(d).unwrap();
    (b, w.attach_shape(b, s).unwrap())
}

#[test]
fn positive_contact_frequency_required() {
    for (hz, e) in [
        (0., PhysicsError::InvalidParameter),
        (-1., PhysicsError::InvalidParameter),
        (f32::NAN, PhysicsError::NonFinite),
    ] {
        let c = SolverConfig {
            contact_hertz: hz,
            ..Default::default()
        };
        assert_eq!(c.validate(), Err(e));
        assert_eq!(World2d::try_with_config(Vec2::ZERO, c).err(), Some(e));
        assert_eq!(world().set_config(c), Err(e));
        #[cfg(feature = "f64-world")]
        {
            assert_eq!(
                World2dF64::try_with_origin(DVec2::ZERO, Vec2::ZERO, c).err(),
                Some(e)
            );
            assert_eq!(
                World2dF64::try_with_origin(DVec2::ZERO, Vec2::ZERO, Default::default())
                    .unwrap()
                    .set_config(c),
                Err(e)
            );
        }
    }
}

#[test]
fn static_conversion_resets_limits() {
    let mut w = world();
    let b = w.create_body(BodyDesc2d::dynamic_at(Vec2::ZERO)).unwrap();
    w.set_body_velocity_limits(b, 2., 3.).unwrap();
    w.set_body_type(b, BodyType::Static).unwrap();
    assert_eq!(w.body_velocity_limits(b), Some((f32::MAX, f32::MAX)));
}

#[test]
fn locked_gravity_axis_sleeps() {
    let mut w = World2d::try_with_config(-Vec2::Y * 10., Default::default()).unwrap();
    let (b, _) = add(
        &mut w,
        BodyDesc2d {
            locked_axes: LockedAxes2d::LOCK_LIN_Y,
            ..BodyDesc2d::dynamic_at(Vec2::ZERO)
        },
        rect(0.5, 0.5),
    );
    for _ in 0..90 {
        w.step_default(DT).unwrap();
    }
    assert_eq!(w.is_body_awake(b), Some(false));
}

fn traverse(ccd: bool, wall: bool) {
    let mut w = world();
    add(
        &mut w,
        BodyDesc2d::static_at(Vec2::new(1., -0.5)),
        rect(1., 0.5),
    );
    if !ccd {
        add(
            &mut w,
            BodyDesc2d::static_at(Vec2::new(1., 1.5)),
            rect(1., 0.5),
        );
    }
    if wall {
        let h = if ccd { 1. } else { 0.5 };
        add(
            &mut w,
            BodyDesc2d::static_at(Vec2::new(2.5, h)),
            rect(0.5, h),
        );
    } else {
        add(
            &mut w,
            BodyDesc2d::static_at(Vec2::new(5., -0.5)),
            rect(3., 0.5),
        );
    }
    let (b, _) = add(
        &mut w,
        BodyDesc2d {
            is_bullet: ccd,
            linear_velocity: Vec2::X * if ccd { 300. } else { 0.6 },
            ..BodyDesc2d::dynamic_at(Vec2::new(1., 0.5))
        },
        rect(0.5, 0.5),
    );
    for _ in 0..if ccd { 1 } else { 150 } {
        w.step_default(DT).unwrap();
    }
    let x = w.body_transform(b).unwrap().p.x;
    let v = w.body_velocity(b).unwrap().0.x;
    if wall {
        assert!((1.45..1.52).contains(&x) && v.abs() < 0.1, "{x} {v}");
    } else {
        assert!(x > 2.45 && v > 0.59, "{x} {v}");
    }
}

#[test]
fn flush_bullet_stops_at_wall() {
    traverse(true, true);
}

#[test]
fn corridor_preserves_end_wall() {
    traverse(false, true);
}

#[test]
fn floor_seam_glides() {
    traverse(false, false);
    traverse(true, false);
}

fn sensor() -> ShapeDesc2d {
    let mut s = rect(0.2, 0.2);
    s.is_sensor = true;
    s
}

#[test]
fn static_sensors_are_silent() {
    let mut w = world();
    for _ in 0..2 {
        add(&mut w, BodyDesc2d::static_at(Vec2::ZERO), sensor());
    }
    w.step_default(DT).unwrap();
    assert!(w.events().sensors.is_empty());
}

#[test]
fn older_sensor_keeps_role_after_recycling() {
    let mut w = world();
    let d = BodyDesc2d::dynamic_at(Vec2::ZERO);
    let (dummy, _) = add(&mut w, d, sensor());
    // Give the older fixture a higher generation as well as a higher index.
    for _ in 0..2 {
        let (discard, _) = add(&mut w, d, sensor());
        w.destroy_body(discard).unwrap();
    }
    let (_, a) = add(&mut w, d, sensor());
    w.destroy_body(dummy).unwrap();
    let (_, b) = add(&mut w, d, sensor());
    assert!(b.index < a.index && b.generation < a.generation);
    w.step_default(DT).unwrap();
    let [e] = w.events().sensors.as_slice() else {
        panic!()
    };
    assert_eq!((e.sensor_shape, e.visitor_shape), (a, b));
    let mut restored = round_trip(&w);
    restored.destroy_body(e.visitor_body).unwrap();
    restored.step_default(DT).unwrap();
    let exit = &restored.events().sensors[0];
    assert!(!exit.entered);
    assert_eq!((exit.sensor_shape, exit.visitor_shape), (a, b));
}

fn sweep_sensor(kin: bool) {
    let mut w = world();
    let start = -Vec2::X * 2.;
    let (m, s) = if kin {
        add(
            &mut w,
            BodyDesc2d::kinematic_at(Vec2::ZERO),
            rect(0.25, 0.25),
        );
        add(&mut w, BodyDesc2d::kinematic_at(start), sensor())
    } else {
        let (b, s) = add(&mut w, BodyDesc2d::dynamic_at(Vec2::ZERO), sensor());
        w.set_body_sleeping(b, true).unwrap();
        let (m, _) = add(&mut w, BodyDesc2d::dynamic_at(start), rect(0.25, 0.25));
        (m, s)
    };
    w.set_body_velocity(m, Vec2::X * 240., 0.).unwrap();
    w.step_default(DT).unwrap();
    assert_eq!(
        w.events()
            .sensors
            .iter()
            .map(|e| (e.sensor_shape, e.entered))
            .collect::<Vec<_>>(),
        [(s, true), (s, false)]
    );
}

#[test]
fn kinematic_trigger_crosses_kinematic_solid() {
    sweep_sensor(true);
}

#[test]
fn fast_nonbullet_crosses_sleeping_trigger() {
    sweep_sensor(false);
}

#[test]
fn disabled_batch_preserves_sleep_and_atomicity() {
    let mut w = world();
    let d = BodyDesc2d::dynamic_at(Vec2::ZERO);
    let (b, _) = add(&mut w, d, rect(0.5, 0.5));
    w.set_body_sleeping(b, true).unwrap();
    w.sync_queries().unwrap();
    let shapes = [rect(0.5, 0.5)];
    let item = BodyBatchItem2d {
        body: d,
        shapes: &shapes,
        enabled: false,
    };
    let mut out = vec![];
    let mut bad = item;
    bad.body.position.x = f32::NAN;
    let before = w.canonical_digest(DigestMode::ExactInternal).unwrap();
    assert!(w.create_bodies_batch(&[item, bad, item], &mut out).is_err());
    assert!(out.is_empty());
    assert_eq!(
        before,
        w.canonical_digest(DigestMode::ExactInternal).unwrap()
    );
    w.create_bodies_batch(&[item], &mut out).unwrap();
    assert_eq!(w.is_body_awake(b), Some(false));
}

#[test]
fn elastic_hit_matches_contact_load() {
    let mut w = world();
    let (_, floor) = add(
        &mut w,
        BodyDesc2d::static_at(Vec2::new(0., -0.5)),
        rect(2., 0.5),
    );
    let mut ball = ShapeDesc2d::new(Shape2d::Circle(Circle2d::try_new(0.5).unwrap()));
    ball.restitution = 0.9;
    ball.enable_hit_events = true;
    let (_, a) = add(
        &mut w,
        BodyDesc2d {
            linear_velocity: -Vec2::Y * 10.,
            ..BodyDesc2d::dynamic_at(Vec2::Y * 0.5)
        },
        ball,
    );
    w.step_default(DT).unwrap();
    let impulse = w
        .events()
        .contacts
        .iter()
        .find_map(|e| {
            if let ContactEventKind::Hit { normal_impulse, .. } = e.kind {
                Some(normal_impulse)
            } else {
                None
            }
        })
        .unwrap();
    assert!(impulse > 0.);
    assert_eq!(w.contact_impulse(a, floor, 0).unwrap().load, impulse);
    assert_eq!(
        round_trip(&w).contact_impulse(floor, a, 0).unwrap().load,
        impulse
    );
}

#[test]
fn pinned_waterwheel_spins() {
    let mut w = world();
    let (b, _) = add(
        &mut w,
        BodyDesc2d {
            locked_axes: LockedAxes2d::TRANSLATION_LOCKED,
            ..BodyDesc2d::dynamic_at(Vec2::ZERO)
        },
        rect(0.5, 0.5),
    );
    let mut water = BuoyancySurface2d::try_new(Vec2::ZERO, Vec2::Y, 1.).unwrap();
    water.fluid_velocity = Vec2::X * 3.;
    water.linear_drag = 10.;
    w.apply_buoyancy_impulse(b, &water, DT).unwrap();
    let (v, spin) = w.body_velocity(b).unwrap();
    assert_eq!(v, Vec2::ZERO);
    assert!(spin > 0.);
}

#[test]
fn locked_vertical_drag_excludes_gravity() {
    let mut w = World2d::try_with_config(-Vec2::Y * 10., Default::default()).unwrap();
    let (b, _) = add(
        &mut w,
        BodyDesc2d {
            locked_axes: LockedAxes2d::LOCK_LIN_Y,
            ..BodyDesc2d::dynamic_at(Vec2::ZERO)
        },
        rect(0.5, 0.5),
    );
    let mut water = BuoyancySurface2d::try_new(Vec2::ZERO, Vec2::Y, 1.).unwrap();
    water.linear_drag = 10.;
    let result = w.apply_buoyancy_impulse(b, &water, DT).unwrap();
    assert_eq!(result.linear_drag_impulse.y, 0.);
    w.step_default(DT).unwrap();
    assert_eq!(w.body_velocity(b).unwrap().0.y, 0.);
}

#[test]
fn carried_bullet_hits_dynamic_box() {
    let mut w = world();
    let (b, _) = add(
        &mut w,
        BodyDesc2d {
            is_bullet: true,
            ..BodyDesc2d::dynamic_at(Vec2::ZERO)
        },
        rect(0.12, 0.12),
    );
    add(
        &mut w,
        BodyDesc2d {
            linear_velocity: Vec2::X * 120.,
            ..BodyDesc2d::kinematic_at(-Vec2::X * 0.6)
        },
        rect(0.05, 1.),
    );
    let (obstacle, _) = add(&mut w, BodyDesc2d::dynamic_at(Vec2::X), rect(0.05, 1.));
    w.step_default(DT).unwrap();
    let p = w.body_transform(b).unwrap().p;
    assert!((p.x - 0.83).abs() < 0.006, "{p:?}");
    assert!(w.body_velocity(obstacle).unwrap().0.x > 0.);
}

#[test]
fn grazing_bullet_wakes_and_hits_sibling() {
    island_impact(true);
}

#[test]
fn unstruck_sibling_publishes_wake_once() {
    island_impact(false);
}

fn island_impact(graze: bool) {
    let mut w = world();
    let (j, _) = add(&mut w, BodyDesc2d::dynamic_at(Vec2::ZERO), rect(0.5, 0.5));
    let (k, _) = add(
        &mut w,
        BodyDesc2d::dynamic_at(Vec2::new(-0.4, 1.)),
        rect(0.5, 0.5),
    );
    for _ in 0..60 {
        w.step_default(DT).unwrap();
    }
    for b in [j, k] {
        assert_eq!(w.is_body_awake(b), Some(false));
    }
    let mut shot = ShapeDesc2d::new(Shape2d::Circle(Circle2d::try_new(0.16).unwrap()));
    shot.enable_hit_events = true;
    let (i, _) = add(
        &mut w,
        BodyDesc2d {
            is_bullet: true,
            linear_velocity: Vec2::Y * 240.,
            ..BodyDesc2d::dynamic_at(Vec2::new(if graze { -0.65 } else { 0. }, -2.))
        },
        shot,
    );
    w.step_default(DT).unwrap();
    for b in [j, k] {
        assert!(
            w.moved_bodies().iter().any(|m| m.body_id == b && m.woke_up),
            "{b:?} {:?}",
            w.moved_bodies()
        );
    }
    let hit = |body| {
        w.events().contacts.iter().any(|e| {
            matches!(e.kind, ContactEventKind::Hit{normal_impulse,..} if normal_impulse>0.)
                && ((e.body_a == i && e.body_b == body) || (e.body_a == body && e.body_b == i))
        })
    };
    assert!(hit(j));
    assert_eq!(hit(k), graze, "{:?}", w.events().contacts);
    w.step_default(DT).unwrap();
    assert!(!w.moved_bodies().iter().any(|m| m.woke_up));
}

#[test]
fn recycled_sweep_preserves_sensor_owner() {
    let mut w = world();
    let (dummy, _) = add(&mut w, BodyDesc2d::static_at(Vec2::ZERO), sensor());
    let (_, a) = add(&mut w, BodyDesc2d::kinematic_at(Vec2::ZERO), sensor());
    w.destroy_body(dummy).unwrap();
    let (m, b) = add(&mut w, BodyDesc2d::kinematic_at(-Vec2::X * 2.), sensor());
    assert!(b.index < a.index);
    w.set_body_velocity(m, Vec2::X * 240., 0.).unwrap();
    w.step_default(DT).unwrap();
    assert_eq!(
        w.events()
            .sensors
            .iter()
            .map(|e| (e.sensor_shape, e.visitor_shape, e.entered))
            .collect::<Vec<_>>(),
        [(a, b, true), (a, b, false)]
    );
}
