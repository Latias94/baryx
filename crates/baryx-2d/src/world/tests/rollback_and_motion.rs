use super::*;

const DT: f32 = 1. / 60.;

fn world() -> World2d {
    World2d::try_with_config(
        Vec2::ZERO,
        SolverConfig {
            enable_dynamic_ccd: true,
            ..Default::default()
        },
    )
    .unwrap()
}
fn disk(w: &mut World2d, desc: BodyDesc2d) -> BodyId {
    let id = w.create_body(desc).unwrap();
    w.attach_shape(
        id,
        ShapeDesc2d::new(Shape2d::Circle(Circle2d::try_new(0.1).unwrap())),
    )
    .unwrap();
    id
}
fn bullet(w: &mut World2d, p: Vec2, v: Vec2) -> BodyId {
    disk(
        w,
        BodyDesc2d {
            is_bullet: true,
            linear_velocity: v,
            ..BodyDesc2d::dynamic_at(p)
        },
    )
}
fn touching(w: &World2d, a: BodyId, b: BodyId) -> bool {
    w.contacts
        .iter()
        .any(|c| c.touching && ((c.body_a, c.body_b) == (a, b) || (c.body_a, c.body_b) == (b, a)))
}

#[test]
fn stale_bullet_predictions_leave_the_other_body_in_free_flight() {
    let mut w = world();
    let wall = disk(&mut w, BodyDesc2d::static_at(Vec2::X * 1.2));
    let b = bullet(&mut w, Vec2::ZERO, Vec2::X * 240.);
    let c = w
        .create_body(BodyDesc2d {
            linear_velocity: Vec2::X * 60.,
            ..BodyDesc2d::dynamic_at(Vec2::X * 2.)
        })
        .unwrap();
    for _ in 0..65 {
        w.attach_shape(
            c,
            ShapeDesc2d::new(Shape2d::Circle(Circle2d::try_new(0.1).unwrap())),
        )
        .unwrap();
    }
    w.step(DT).unwrap();
    assert_eq!(w.sweep_hits.len(), 66 - 64);
    assert!(touching(&w, wall, b));
    assert!((w.body_transform(b).unwrap().p.x - 1.).abs() < 0.001);
    assert!(!touching(&w, b, c));
    assert_eq!(w.body_transform(c).unwrap().p.x, 3.);
}

#[test]
fn restoring_fork_replaces_sleeping_proxies_with_equal_disabled_counts() {
    let mut left = world();
    let far = Vec2::X * 20.;
    let a = disk(&mut left, BodyDesc2d::dynamic_at(Vec2::ZERO));
    let b = disk(&mut left, BodyDesc2d::dynamic_at(far));
    for id in [a, b] {
        left.set_body_enabled(id, false).unwrap();
    }
    let mut right = left.clone();
    for (w, id) in [(&mut left, a), (&mut right, b)] {
        w.set_body_enabled(id, true).unwrap();
        w.set_body_sleeping(id, true).unwrap();
    }
    let mut snapshot = World2dSnapshot::default();
    right.capture_snapshot(&mut snapshot);
    left.restore_snapshot(&snapshot).unwrap();
    let mut overlaps = Vec::new();
    for (p, expected) in [(Vec2::ZERO, None), (far, Some(b))] {
        let ray = Ray2d {
            origin: p - Vec2::X,
            dir: Vec2::X,
            max_t: 2.,
        };
        let hit = left.cast_ray(ray, CollisionFilter::ALL).unwrap();
        assert_eq!(hit.map(|h| h.body_id), expected);
        left.overlap_point(p, CollisionFilter::ALL, &mut overlaps)
            .unwrap();
        assert_eq!(overlaps, hit.map(|h| h.shape_id).as_slice());
    }
}

#[test]
fn exhausted_tick_rejects_all_step_entries_without_mutation() {
    struct Hooks;
    impl PhysicsHooks2d for Hooks {}
    let mut w = world();
    bullet(&mut w, Vec2::ZERO, Vec2::X);
    w.step_index = u64::MAX - 1;
    w.step(DT).unwrap();
    assert_eq!(w.step_index, u64::MAX);
    let mut bytes = Vec::new();
    w.encode_binary_state(&mut bytes).unwrap();
    w.decode_binary_state(&bytes).unwrap();
    let before = w.state_digest(DigestMode::ExactInternal).unwrap();
    assert_eq!(w.step(DT), Err(PhysicsError::InvalidParameter));
    assert_eq!(
        w.step_with_hooks(DT, &InlineScheduler, &Hooks),
        Err(PhysicsError::InvalidParameter)
    );
    assert_eq!(w.begin_step(DT).err(), Some(PhysicsError::InvalidParameter));
    assert_eq!(w.step_index, u64::MAX);
    let mut after = Vec::new();
    w.encode_binary_state(&mut after).unwrap();
    assert_eq!(after, bytes);
    assert_eq!(w.state_digest(DigestMode::ExactInternal).unwrap(), before);
}

#[test]
fn restoring_awake_over_disabled_republishes_queries_contacts_and_ccd() {
    let mut w = world();
    let body = disk(&mut w, BodyDesc2d::dynamic_at(Vec2::ZERO));
    let mut awake = World2dSnapshot::default();
    let mut disabled = World2dSnapshot::default();
    w.capture_snapshot(&mut awake);
    w.set_body_enabled(body, false).unwrap();
    w.capture_snapshot(&mut disabled);
    assert!(!awake.bodies.same_fixed_sets(&disabled.bodies));
    let ray = Ray2d {
        origin: -Vec2::X,
        dir: Vec2::X,
        max_t: 2.,
    };
    assert!(w.cast_ray(ray, CollisionFilter::ALL).unwrap().is_none());
    w.restore_snapshot(&awake).unwrap();
    let hit = w.cast_ray(ray, CollisionFilter::ALL).unwrap().unwrap();
    assert_eq!(hit.body_id, body);
    let mut found = Vec::new();
    w.query_aabb(
        Aabb2::new(-Vec2::splat(0.01), Vec2::splat(0.01)),
        CollisionFilter::ALL,
        &mut found,
    )
    .unwrap();
    assert_eq!(found, [hit.shape_id]);
    let mut discrete = w.clone();
    let wall = disk(&mut discrete, BodyDesc2d::static_at(Vec2::Y * 0.19));
    discrete.step(DT).unwrap();
    assert!(touching(&discrete, body, wall));
    let c = bullet(&mut w, -Vec2::X * 2., Vec2::X * 240.);
    w.step(DT).unwrap();
    assert!(touching(&w, body, c));
    assert!(w.body_transform(c).unwrap().p.x < 0.);
}

fn slide(w: &mut World2d) -> (BodyId, BodyId) {
    let a = bullet(w, Vec2::ZERO, Vec2::splat(240.));
    let support = disk(
        w,
        BodyDesc2d {
            start_asleep: true,
            ..BodyDesc2d::dynamic_at(Vec2::new(1.2, 1.))
        },
    );
    (a, support)
}

#[test]
fn earlier_bullet_collision_supersedes_slide_prediction() {
    let mut w = world();
    let (a, _) = slide(&mut w);
    let b = bullet(&mut w, Vec2::new(1., 2.), Vec2::Y * 60.);
    let c = bullet(&mut w, Vec2::new(-0.24, 2.15), Vec2::X * 240.);
    w.step(DT).unwrap();
    assert!(touching(&w, b, c));
    for id in [b, c] {
        let t = w.final_solid_time[id.index as usize];
        assert!((t - 0.27).abs() < 0.002, "{t}");
    }
    // At their new stops C is the first obstacle on the slide (y = 2.03).
    assert!(touching(&w, a, c));
    assert!(!touching(&w, a, b));
    assert!((w.body_transform(a).unwrap().p.y - 2.03).abs() < 0.01);
}

#[test]
fn compound_recasts_cannot_skip_an_earlier_static_wall() {
    let mut w = world();
    slide(&mut w);
    let b = bullet(&mut w, Vec2::new(1., 2.), Vec2::Y * 60.);
    for _ in 0..4 {
        w.attach_shape(
            b,
            ShapeDesc2d::new(Shape2d::Circle(Circle2d::try_new(0.1).unwrap())),
        )
        .unwrap();
    }
    let c = bullet(&mut w, Vec2::new(-2.6, 2.65), Vec2::X * 240.);
    // The five fixtures share one parking event. C continues to the actual TOI.
    let mut jammed = w.clone();
    jammed.step(DT).unwrap();
    let stop = jammed.final_solid_time[b.index as usize];
    assert!((stop - 0.6).abs() < 0.002);
    let t = jammed.final_solid_time[c.index as usize];
    assert!((t - 0.85).abs() < 0.005, "{t}");
    assert!(touching(&jammed, b, c));

    let wall = disk(&mut w, BodyDesc2d::static_at(Vec2::new(-1., 2.65)));
    w.step(DT).unwrap();
    assert!(touching(&w, c, wall));
    assert!((w.final_solid_time[c.index as usize] - 0.35).abs() < 0.002);
    assert!((w.body_transform(c).unwrap().p.x + 1.2).abs() < 0.001);
}

#[test]
fn slide_crosses_sensor_on_parked_support() {
    let mut w = world();
    let (a, support) = slide(&mut w);
    let mut sensor = ShapeDesc2d::new(Shape2d::Circle(Circle2d::try_new(0.05).unwrap()));
    sensor.local_transform.p = Vec2::new(-0.2, 1.);
    sensor.is_sensor = true;
    sensor.density = 0.;
    let id = w.attach_shape(support, sensor).unwrap();
    w.set_body_sleeping(support, true).unwrap();
    w.step(DT).unwrap();
    assert_eq!(w.events.sensors.len(), 2);
    for (event, entered) in w.events.sensors.iter().zip([true, false]) {
        assert_eq!(
            (event.sensor_shape, event.visitor_body, event.entered),
            (id, a, entered)
        );
    }
}

#[test]
fn slide_recasts_sensors_when_moving_target_parks() {
    let mut w = world();
    let (a, _) = slide(&mut w);
    let target = bullet(&mut w, Vec2::new(0.2, 2.5), Vec2::X * 60.);
    disk(&mut w, BodyDesc2d::static_at(Vec2::new(0.7, 2.5)));
    // Target stops at x = 0.5 after the slide starts. Only the first sensor
    // lies on the slide then. The second would cross it during free flight.
    let mut attach = |offset| {
        let mut sensor = ShapeDesc2d::new(Shape2d::Circle(Circle2d::try_new(0.05).unwrap()));
        sensor.local_transform.p = Vec2::X * offset;
        sensor.is_sensor = true;
        sensor.density = 0.;
        w.attach_shape(target, sensor).unwrap()
    };
    let parked = attach(0.5);
    attach(0.175);
    w.step(DT).unwrap();
    assert!((w.final_solid_time[target.index as usize] - 0.3).abs() < 0.002);
    let mut passes = w
        .events
        .sensors
        .iter()
        .filter(|e| e.visitor_body == a)
        .map(|e| (e.sensor_shape, e.entered));
    assert_eq!(passes.next(), Some((parked, true)));
    assert_eq!(passes.next(), Some((parked, false)));
    assert_eq!(passes.next(), None);
}

#[test]
fn third_bullet_hits_circle_stopped_during_slide() {
    let mut w = world();
    let (a, _) = slide(&mut w);
    let b = bullet(&mut w, Vec2::new(1., 2.), Vec2::Y * 60.);
    let c = bullet(&mut w, Vec2::new(-2.6, 2.65), Vec2::X * 240.);
    w.step(DT).unwrap();
    let pos = |id| w.body_transform(id).unwrap().p;
    assert!((pos(a).x - 1.).abs() < 0.01, "{:?}", pos(a));
    assert!((pos(b).y - 2.6).abs() < 0.01, "{:?}", pos(b));
    assert!((w.final_solid_time[b.index as usize] - 0.6).abs() < 0.01);
    assert!(
        (w.final_solid_time[c.index as usize] - 0.85).abs() < 0.01,
        "{:?}",
        pos(c)
    );
    assert!(touching(&w, a, b) && touching(&w, b, c));
}
#[test]
fn slide_sensor_passes_exclude_discarded_free_and_blocked_travel() {
    let mut w = world();
    let (a, _) = slide(&mut w);
    disk(&mut w, BodyDesc2d::static_at(Vec2::new(1., 3.)));
    let mut sensor = |p| {
        let id = w.create_body(BodyDesc2d::static_at(p)).unwrap();
        let mut s = ShapeDesc2d::new(Shape2d::Circle(Circle2d::try_new(0.05).unwrap()));
        s.is_sensor = true;
        w.attach_shape(id, s).unwrap()
    };
    let pass = sensor(Vec2::new(1., 2.));
    sensor(Vec2::new(1., 3.5));
    sensor(Vec2::new(2., 2.));
    w.step(DT).unwrap();
    assert_eq!(w.events.sensors.len(), 2, "{:?}", w.events.sensors);
    for (event, entered) in w.events.sensors.iter().zip([true, false]) {
        assert_eq!(
            (event.sensor_shape, event.visitor_body, event.entered),
            (pass, a, entered)
        );
    }
}

#[test]
fn identical_proxy_rebinds_owner_when_restoring_reused_slot() {
    let mut w = world();
    let a = w.create_body(BodyDesc2d::dynamic_at(Vec2::ZERO)).unwrap();
    let b = w.create_body(BodyDesc2d::dynamic_at(Vec2::ZERO)).unwrap();
    let visitor = w.create_body(BodyDesc2d::static_at(Vec2::ZERO)).unwrap();
    w.attach_shape(visitor, circle()).unwrap();
    let mut s = circle();
    s.is_sensor = true;
    let first = w.attach_shape(a, s.clone()).unwrap();
    w.step(DT).unwrap();
    let mut snapshot = World2dSnapshot::default();
    w.capture_snapshot(&mut snapshot);
    w.detach_shape(first).unwrap();
    let second = w.attach_shape(b, s).unwrap();
    assert_eq!(first.index, second.index);
    w.step(DT).unwrap();
    assert!(touching(&w, b, visitor));
    w.restore_snapshot(&snapshot).unwrap();
    w.refresh_pairs().unwrap();
    let mut count = 0;
    w.pair_table.visit_body_pairs(a.index, |_| count += 1);
    assert_eq!(count, 1);
    w.pair_table
        .visit_body_pairs(b.index, |_| panic!("stale owner"));
    w.set_body_enabled(b, false).unwrap();
    w.step(DT).unwrap();
    assert!(w.events.sensors.is_empty(), "{:?}", w.events.sensors);
    assert!(touching(&w, a, visitor));
}

#[test]
fn variable_steps_preserve_unsolved_filter_and_sensor_history() {
    let mut w = world();
    let a = disk(&mut w, BodyDesc2d::dynamic_at(Vec2::ZERO));
    let b = disk(&mut w, BodyDesc2d::dynamic_at(Vec2::X));
    let sensor = w.create_body(BodyDesc2d::static_at(Vec2::ZERO)).unwrap();
    let mut s = circle();
    s.is_sensor = true;
    w.attach_shape(sensor, s).unwrap();
    let filter = w.create_joint(JointDesc2d::filter(a, b)).unwrap();
    w.step(DT).unwrap();
    assert!(touching(&w, a, sensor));
    let mut bytes = Vec::new();
    w.encode_binary_state(&mut bytes).unwrap();
    let mut restored = world();
    restored.decode_binary_state(&bytes).unwrap();
    assert_eq!(restored.joints[filter.index as usize].last_h.to_bits(), 0);
    assert_eq!(restored.contacts[0].last_h.to_bits(), 0);
    for dt in [1. / 90., 1. / 30., 1. / 120.] {
        w.step(dt).unwrap();
        restored.step(dt).unwrap();
        assert_eq!(diff_world_state_2d(&w, &restored), None);
        assert_eq!(
            w.state_digest(DigestMode::ExactInternal).unwrap(),
            restored.state_digest(DigestMode::ExactInternal).unwrap()
        );
        let mut replay = Vec::new();
        restored.encode_binary_state(&mut replay).unwrap();
        w.encode_binary_state(&mut bytes).unwrap();
        assert_eq!(bytes, replay);
    }
}

#[test]
fn saturated_diagonal_motor_breaks_only_below_force_cap() {
    for limit in [64., 63.] {
        let mut w = World2d::try_with_config(
            Vec2::ZERO,
            SolverConfig {
                substeps: 1,
                ..Default::default()
            },
        )
        .unwrap();
        let a = w.create_body(BodyDesc2d::static_at(Vec2::ZERO)).unwrap();
        let b = w.create_body(BodyDesc2d::dynamic_at(Vec2::ZERO)).unwrap();
        let id = w
            .create_joint(JointDesc2d {
                kind: JointKind2d::Motor {
                    linear_offset: Vec2::new(3., 4.),
                    angular_offset: 0.,
                    max_force: 64.,
                    max_torque: 0.,
                    correction_factor: 1.,
                },
                break_force: Some(limit),
                ..JointDesc2d::weld(a, b, Vec2::ZERO, Vec2::ZERO)
            })
            .unwrap();
        w.step(1. / 64.).unwrap();
        assert_eq!(w.broken_joints().len(), usize::from(limit < 64.));
        if limit == 64. {
            let impulse = w.joints[id.index as usize].linear_impulse;
            assert!((impulse.length() - 1.).abs() < 1e-6);
        }
    }
}

#[test]
fn stretched_implicit_distance_drive_keeps_island_awake() {
    for hertz in [0., 0.001] {
        let mut w = world();
        let a = w.create_body(BodyDesc2d::static_at(Vec2::ZERO)).unwrap();
        let b = disk(&mut w, BodyDesc2d::dynamic_at(Vec2::X * 2.));
        let mut desc = JointDesc2d::distance(a, b, Vec2::ZERO, Vec2::ZERO, 1.);
        if let JointKind2d::Distance {
            min_length,
            max_length,
            ..
        } = &mut desc.kind
        {
            *min_length = 0.5;
            *max_length = 3.;
        }
        desc.hertz = hertz;
        w.create_joint(desc).unwrap();
        for _ in 0..120 {
            w.step(DT).unwrap();
        }
        assert_eq!(w.is_body_awake(b), Some(hertz > 0.));
    }
}

#[test]
fn sleeping_batch_discards_velocity_before_offset_mass_validation() {
    let desc = BodyDesc2d {
        start_asleep: true,
        angular_velocity: f32::MAX,
        ..BodyDesc2d::dynamic_at(Vec2::ZERO)
    };
    let mut s = circle();
    s.local_transform.p = Vec2::X * 4.;
    let mut single = world();
    let id = single.create_body(desc).unwrap();
    single.attach_shape(id, s.clone()).unwrap();
    let mut batch = world();
    let mut ids = Vec::new();
    batch
        .create_bodies_batch(
            &[BodyBatchItem2d {
                body: desc,
                shapes: &[s],
                enabled: true,
            }],
            &mut ids,
        )
        .unwrap();
    assert_eq!(ids, [id]);
    assert_eq!(diff_world_state_2d(&single, &batch), None);
}

#[test]
fn filtered_kinematic_sweep_does_not_wake_sleeper() {
    struct Deny;
    impl PureParallelContactFilter for Deny {
        fn should_collide(
            &self,
            _: ShapeId,
            _: BodyId,
            _: u64,
            _: ShapeId,
            _: BodyId,
            _: u64,
        ) -> bool {
            false
        }
    }
    let mut w = world();
    disk(
        &mut w,
        BodyDesc2d {
            linear_velocity: Vec2::X * 240.,
            ..BodyDesc2d::kinematic_at(Vec2::ZERO)
        },
    );
    let b = disk(
        &mut w,
        BodyDesc2d {
            start_asleep: true,
            ..BodyDesc2d::dynamic_at(Vec2::X * 2.)
        },
    );
    assert_eq!(w.is_body_awake(b), Some(false));
    let mut allowed = w.clone();
    w.step_with_filter(DT, &InlineScheduler, &Deny).unwrap();
    allowed.step(DT).unwrap();
    assert_eq!(w.is_body_awake(b), Some(false));
    assert_eq!(allowed.is_body_awake(b), Some(true));
}

#[cfg(feature = "f64-world")]
#[test]
fn cancelling_fixture_offset_keeps_world_and_local_query_center() {
    let mut w = World2dF64::try_with_origin(DVec2::ZERO, Vec2::ZERO, Default::default()).unwrap();
    let body = w
        .create_body_f64(
            DVec2::new(-99_999_997., 0.),
            BodyDesc2d::static_at(Vec2::ZERO),
        )
        .unwrap();
    let mut s = circle();
    s.local_transform.p = Vec2::X * 100_000_000.;
    let id = w.attach_shape(body, s).unwrap();
    let verify = |w: &World2dF64| {
        let mut out = Vec::new();
        let p = DVec2::new(3., 0.);
        let f = CollisionFilter::ALL;
        let local = p.sub_to_f32(w.origin());
        w.query_aabb_f64(p, p, f, &mut out).unwrap();
        assert_eq!(out, [id]);
        w.query_aabb(Aabb2::new(local, local), f, &mut out).unwrap();
        assert_eq!(out, [id]);
        w.overlap_point(p, f, &mut out).unwrap();
        assert_eq!(out, [id]);
        w.overlap_point_local(local, f, &mut out).unwrap();
        assert_eq!(out, [id]);
        let hit = w
            .cast_ray_f64(DVec2::ZERO, Vec2::X, 5., f)
            .unwrap()
            .unwrap();
        assert_eq!((hit.shape_id, hit.t), (id, 2.5));
        let surface = DVec2::new(3.5, 0.);
        for projection in [
            w.project_point(surface, f32::INFINITY, QueryFilter2d::ALL),
            w.project_point(surface, 0.1, QueryFilter2d::ALL),
        ] {
            let h = projection.unwrap().unwrap();
            assert_eq!((h.shape, h.point, h.distance), (id, surface, 0.));
        }
    };
    verify(&w);
    w.set_origin(DVec2::new(1., 0.)).unwrap();
    verify(&w);
    let mut bytes = Vec::new();
    w.encode_binary_state(&mut bytes).unwrap();
    w.decode_binary_state(&bytes).unwrap();
    verify(&w);
}

#[cfg(feature = "f64-world")]
#[test]
fn authoritative_previous_pose_survives_rebase_diff_and_binary() {
    let mut w = World2dF64::try_with_origin(DVec2::ZERO, Vec2::ZERO, Default::default()).unwrap();
    let start = DVec2::new(0.100_000_000_001, 0.);
    let id = w
        .create_body_f64(
            start,
            BodyDesc2d {
                linear_velocity: Vec2::X,
                ..BodyDesc2d::dynamic_at(Vec2::ZERO)
            },
        )
        .unwrap();
    w.step(DT).unwrap();
    let initial = w.clone();
    w.set_origin(DVec2::new(50_000., 0.)).unwrap();
    w.set_origin(DVec2::ZERO).unwrap();
    assert_eq!(w.body_prev_transform(id).unwrap().p, start);
    assert_eq!(diff_world_state_2d_f64(&initial, &w), None);
    let mut other = w.clone();
    other.bodies.history_mut(id.index as usize).previous.hi.x += 1e-12;
    assert!(matches!(
        diff_world_state_2d_f64(&w, &other),
        Some(WorldStateDiff2d::BodyField {
            field: "prev_world_position.x",
            ..
        })
    ));
    assert_ne!(
        w.state_digest(DigestMode::ExactInternal).unwrap(),
        other.state_digest(DigestMode::ExactInternal).unwrap()
    );
    let mut bytes = Vec::new();
    w.encode_binary_state(&mut bytes).unwrap();
    other.decode_binary_state(&bytes).unwrap();
    assert_eq!(diff_world_state_2d_f64(&w, &other), None);
    let mut replay = Vec::new();
    other.encode_binary_state(&mut replay).unwrap();
    assert_eq!(bytes, replay);
}

#[test]
fn kinematic_sensor_crosses_parked_bullet_after_impact() {
    let mut w = world();
    let b = bullet(&mut w, Vec2::ZERO, Vec2::X * 240.);
    disk(&mut w, BodyDesc2d::static_at(Vec2::X * 1.2));
    let k = w
        .create_body(BodyDesc2d {
            linear_velocity: Vec2::Y * 240.,
            ..BodyDesc2d::kinematic_at(Vec2::new(1., -3.))
        })
        .unwrap();
    let mut s = ShapeDesc2d::new(Shape2d::Circle(Circle2d::try_new(0.05).unwrap()));
    s.is_sensor = true;
    let sensor = w.attach_shape(k, s).unwrap();
    w.step(DT).unwrap();
    assert!((w.final_solid_time[b.index as usize] - 0.25).abs() < 0.001);
    assert!((w.body_transform(b).unwrap().p.x - 1.).abs() < 0.001);
    let events = w
        .events
        .sensors
        .iter()
        .filter(|e| e.visitor_body == b && e.sensor_shape == sensor)
        .map(|e| e.entered);
    assert!(events.eq([true, false]));
}

#[cfg(feature = "f64-world")]
mod fixture_precision {
    use super::*;
    fn scene(origin: DVec2) -> World2dF64 {
        World2dF64::try_with_origin(origin, Vec2::ZERO, Default::default()).unwrap()
    }
    fn cancelling_static(w: &mut World2dF64) -> BodyId {
        let id = w
            .create_body_f64(
                DVec2::new(-99_999_997., 0.),
                BodyDesc2d::static_at(Vec2::ZERO),
            )
            .unwrap();
        let mut shape = circle();
        shape.local_transform.p = Vec2::X * 100_000_000.;
        w.attach_shape(id, shape).unwrap();
        id
    }
    #[test]
    fn cancelling_static_penetration_resolves_from_narrowphase_depth() {
        let mut w = World2dF64::try_with_origin(
            DVec2::ZERO,
            Vec2::ZERO,
            SolverConfig {
                enable_sleeping: false,
                ..Default::default()
            },
        )
        .unwrap();
        let b = w
            .create_body_f64(DVec2::new(3.75, 0.), BodyDesc2d::dynamic_at(Vec2::ZERO))
            .unwrap();
        w.attach_shape(b, circle()).unwrap();
        let mut reference = w.clone();
        let wall = reference
            .create_body(BodyDesc2d::static_at((Vec2::X * 3.).into()))
            .unwrap();
        reference.attach_shape(wall, circle()).unwrap();
        cancelling_static(&mut w);
        for step in 0..16 {
            w.step(DT).unwrap();
            reference.step(DT).unwrap();
            if step == 0 {
                assert_eq!(w.contacts[0].manifold.points()[0].separation, -0.25);
                assert!(w.body_transform(b).unwrap().p.x > 3.75);
            }
            assert_eq!(w.body_transform(b), reference.body_transform(b));
        }
        let x = w.body_transform(b).unwrap().p.x;
        assert!((x - 4.).abs() < 0.005, "{x}");
    }

    const LARGE: f64 = (1_u64 << 54) as f64;
    #[test]
    fn sensor_transit_survives_shift_beyond_double_spacing() {
        let mut w = scene(DVec2::ZERO);
        let k = w
            .create_body(BodyDesc2d {
                linear_velocity: Vec2::X * 120.,
                ..BodyDesc2d::kinematic_at((-Vec2::X).into())
            })
            .unwrap();
        let mut shape = ShapeDesc2d::new(Shape2d::Circle(Circle2d::try_new(0.125).unwrap()));
        shape.is_sensor = true;
        let sensor = w.attach_shape(k, shape).unwrap();
        let b = w
            .create_body(BodyDesc2d::static_at(Vec2::ZERO.into()))
            .unwrap();
        let visitor = w.attach_shape(b, circle()).unwrap();
        let shift = DVec2::new(LARGE, 0.);
        w.shift_origin(shift).unwrap();
        w.step(DT).unwrap();
        assert!(
            w.events
                .sensors
                .iter()
                .map(|e| (e.sensor_shape, e.visitor_shape, e.entered))
                .eq([(sensor, visitor, true), (sensor, visitor, false)])
        );
        w.shift_origin(-shift).unwrap();
        assert!((w.body_transform(k).unwrap().p.x - 1.).abs() < 1e-6);
    }

    #[test]
    fn generated_contact_recovers_offset_after_inverse_shift() {
        let mut w = scene(DVec2::ZERO);
        for d in [
            BodyDesc2d::static_at(DVec2::ZERO),
            BodyDesc2d::dynamic_at(DVec2::new(0.75, 0.)),
        ] {
            let b = w.create_body(d).unwrap();
            w.attach_shape(b, circle()).unwrap();
        }
        let shift = DVec2::new(LARGE, 0.);
        w.shift_origin(shift).unwrap();
        w.step(DT).unwrap();
        w.shift_origin(-shift).unwrap();
        assert_eq!(w.contacts[0].manifold.points()[0].point, Vec2::X * 0.375);
        assert_eq!(w.contacts[0].point_error, [DVec2::ZERO; 2]);
    }

    #[test]
    fn mobility_retains_rotated_center_products_before_cancellation() {
        let mut w = scene(DVec2::ZERO);
        let b = w
            .create_body(BodyDesc2d {
                rotation: Rot2::from_radians(0.7),
                ..BodyDesc2d::dynamic_at((Vec2::new(-80_000_000., -60_000_000.)).into())
            })
            .unwrap();
        w.set_body_mass_properties(b, 1., Vec2::new(100_000_000., 3.), 1.)
            .unwrap();
        let tf = w.body_transform(b).unwrap();
        let (c, s) = (f64::from(tf.q.cos), f64::from(tf.q.sin));
        let expected = DVec2::new(
            tf.p.x + c * 100_000_000. - s * 3.,
            tf.p.y + s * 100_000_000. + c * 3.,
        );
        assert_eq!(w.body_mobility_world(b).unwrap().0, expected);
    }

    const OFFSETS: [(f64, f32, f64, Vec2); 2] = [
        (-LARGE, LARGE as f32, 1., Vec2::new(-1., 0.)),
        (LARGE, 1., LARGE, Vec2::X),
    ];
    fn offset_wall(w: &mut World2dF64, body: f64, offset: f32) -> ShapeId {
        let b = w
            .create_body_f64(DVec2::new(body, 0.), BodyDesc2d::static_at(Vec2::ZERO))
            .unwrap();
        let mut s = circle();
        s.local_transform.p = Vec2::X * offset;
        w.attach_shape(b, s).unwrap()
    }

    #[test]
    fn rotated_and_shifted_fixtures_share_query_contact_and_sweep_centers() {
        for rotated in [true, false] {
            let mut w = scene(DVec2::ZERO);
            let q = Rot2 { cos: 0.6, sin: 0.8 };
            let (id, center) = if rotated {
                let origin = DVec2::new(-f64::from(q.cos) * LARGE, -f64::from(q.sin) * LARGE);
                let b = w
                    .create_body_f64(
                        origin,
                        BodyDesc2d {
                            rotation: q,
                            ..BodyDesc2d::static_at(Vec2::ZERO)
                        },
                    )
                    .unwrap();
                let mut shape = circle();
                shape.local_transform.p = Vec2::new(LARGE as f32, 1.);
                (w.attach_shape(b, shape).unwrap(), Vec2::new(-0.8, 0.6))
            } else {
                let id = offset_wall(&mut w, LARGE, -(LARGE as f32));
                w.shift_origin(DVec2::new(1., 0.)).unwrap();
                (id, -Vec2::X)
            };
            w.sync_queries().unwrap();
            assert_eq!(
                w.fixture_offset(&w.shapes[id.index as usize], DVec2::ZERO),
                DVec2::from(center)
            );
            let start = DVec2::from(center).offset(-Vec2::X * 2.);
            let hit = w
                .cast_ray_f64(start, Vec2::X, 4., CollisionFilter::ALL)
                .unwrap()
                .unwrap();
            assert_eq!(hit.shape_id, id);
            assert!((hit.t - 1.5).abs() < 1e-6);
            let mut out = Vec::new();
            w.overlap_point(DVec2::from(center), CollisionFilter::ALL, &mut out)
                .unwrap();
            assert_eq!(out, [id]);
            let mut discrete = w.clone();
            let b = discrete
                .create_body(BodyDesc2d::dynamic_at((center + Vec2::X * 0.75).into()))
                .unwrap();
            discrete.attach_shape(b, circle()).unwrap();
            discrete.step(DT).unwrap();
            assert!((discrete.contacts[0].manifold.points()[0].separation + 0.25).abs() < 1e-6);
            let b = w
                .create_body_f64(
                    start,
                    BodyDesc2d {
                        is_bullet: true,
                        linear_velocity: Vec2::X * 240.,
                        ..BodyDesc2d::default()
                    },
                )
                .unwrap();
            w.attach_shape(b, circle()).unwrap();
            w.step(DT).unwrap();
            assert!((w.final_solid_time[b.index as usize] - 0.25).abs() < 0.001);
        }
    }
    #[test]
    fn local_projection_and_ccd_cancel_both_translation_residuals() {
        let mut w = scene(DVec2::ZERO);
        let wall = w
            .create_body(BodyDesc2d::static_at((Vec2::X * 1.75).into()))
            .unwrap();
        w.attach_shape(wall, circle()).unwrap();
        let body = w
            .create_body(BodyDesc2d {
                is_bullet: true,
                linear_velocity: Vec2::X * 120.,
                ..BodyDesc2d::dynamic_at((Vec2::X * 0.25).into())
            })
            .unwrap();
        w.attach_shape(body, circle()).unwrap();
        let delta = DVec2::new(LARGE, 0.);
        w.shift_origin(delta).unwrap();
        w.set_origin(-delta).unwrap();
        assert_eq!(w.body_local_transform(body).unwrap().p.x, 0.25);
        let mut bytes = Vec::new();
        w.encode_binary_state(&mut bytes).unwrap();
        let mut replay = scene(DVec2::ZERO);
        replay.decode_binary_state(&bytes).unwrap();
        for world in [&mut w, &mut replay] {
            world.step(DT).unwrap();
            assert!((world.final_solid_time[body.index as usize] - 0.25).abs() < 0.001);
        }
        assert_eq!(diff_world_state_2d_f64(&w, &replay), None);
    }
    #[test]
    fn coincident_high_words_preserve_pair_separation_and_joint_sleep() {
        let mut w = scene(DVec2::ZERO);
        let wall = w
            .create_body(BodyDesc2d::static_at(Vec2::ZERO.into()))
            .unwrap();
        w.attach_shape(wall, circle()).unwrap();
        let body = w
            .create_body(BodyDesc2d::dynamic_at((Vec2::X * 0.75).into()))
            .unwrap();
        w.attach_shape(body, circle()).unwrap();
        let shift = DVec2::new(LARGE, 0.);
        w.shift_origin(shift).unwrap();
        w.step(DT).unwrap();
        assert_eq!(w.contacts[0].manifold.points()[0].separation, -0.25);
        let mut w = scene(DVec2::ZERO);
        let a = w
            .create_body(BodyDesc2d::static_at(Vec2::ZERO.into()))
            .unwrap();
        let b = w
            .create_body(BodyDesc2d::dynamic_at(Vec2::X.into()))
            .unwrap();
        w.attach_shape(b, circle()).unwrap();
        let mut desc = JointDesc2d::distance(a, b, Vec2::ZERO, Vec2::ZERO, 1.);
        if let JointKind2d::Distance {
            min_length,
            max_length,
            ..
        } = &mut desc.kind
        {
            *min_length = 0.;
            *max_length = 3.;
        }
        desc.hertz = 0.001;
        w.create_joint(desc).unwrap();
        w.shift_origin(shift).unwrap();
        w.set_origin(-shift).unwrap();
        for _ in 0..120 {
            w.step(DT).unwrap();
        }
        assert_eq!(w.is_body_awake(b), Some(false));
    }
    #[test]
    fn fractional_rebases_restore_contact_residuals_and_digest() {
        let mut w = scene(DVec2::ZERO);
        for desc in [
            BodyDesc2d::static_at(DVec2::ZERO),
            BodyDesc2d::dynamic_at(DVec2::new(0.75, 0.)),
        ] {
            let b = w.create_body(desc).unwrap();
            w.attach_shape(b, circle()).unwrap();
        }
        w.step(DT).unwrap();
        let before = w.state_digest(DigestMode::ExactInternal).unwrap();
        for _ in 0..8 {
            for x in [0.1, 50000., 0.] {
                w.set_origin(DVec2::new(x, -x)).unwrap();
            }
            assert_eq!(w.contacts[0].point_error, [DVec2::ZERO; 2]);
            assert_eq!(w.state_digest(DigestMode::ExactInternal).unwrap(), before);
        }
    }
    #[test]
    fn move_residual_survives_teleport_with_the_same_high_word() {
        let mut w = scene(DVec2::ZERO);
        let b = w
            .create_body(BodyDesc2d {
                linear_velocity: Vec2::X * 15.,
                ..BodyDesc2d::dynamic_at((Vec2::X * 0.25).into())
            })
            .unwrap();
        w.step(DT).unwrap();
        let delta = DVec2::new(LARGE, 0.);
        w.shift_origin(delta).unwrap();
        w.set_body_transform(
            b,
            WorldTransform2F64 {
                p: -delta,
                q: Rot2::IDENTITY,
            },
        )
        .unwrap();
        let mut bytes = Vec::new();
        w.encode_binary_state(&mut bytes).unwrap();
        let mut replay = scene(DVec2::ZERO);
        replay.decode_binary_state(&bytes).unwrap();
        for world in [&mut w, &mut replay] {
            world.shift_origin(-delta).unwrap();
            let m = &world.moved_bodies()[0];
            assert_eq!(m.prev_pose.p.x, 0.25);
            assert_eq!(m.pose.p.x, 0.5);
            assert_eq!(world.body_transform(b).unwrap().p.x, 0.);
        }
    }
    #[test]
    fn fixture_relative_rays_preserve_either_small_term() {
        for (body, offset, anchor, dir) in OFFSETS {
            let origin = DVec2::new(anchor, 0.);
            let mut w = scene(origin);
            let id = offset_wall(&mut w, body, offset);
            w.sync_queries().unwrap();
            let hit = w
                .cast_ray_f64(origin, dir, 2., CollisionFilter::ALL)
                .unwrap()
                .unwrap();
            assert_eq!((hit.shape_id, hit.t), (id, 0.5));
            let mut out = Vec::new();
            w.overlap_point_local(dir, CollisionFilter::ALL, &mut out)
                .unwrap();
            assert_eq!(out, [id]);
            w.overlap_point(origin, CollisionFilter::ALL, &mut out)
                .unwrap();
            assert!(out.is_empty());
        }
    }

    #[test]
    fn impulse_uses_the_compensated_center_to_point_arm() {
        for (body, offset, anchor, dir) in OFFSETS {
            let point = DVec2::new(anchor, 0.);
            let mut w = scene(point);
            let b = w
                .create_body_f64(DVec2::new(body, 0.), BodyDesc2d::dynamic_at(Vec2::ZERO))
                .unwrap();
            w.set_body_mass_properties(b, 1., Vec2::X * offset, 1.)
                .unwrap();
            w.apply_impulse_at_point(b, Vec2::Y, point).unwrap();
            assert_eq!(w.body_velocity(b), Some((Vec2::Y, -dir.x)));
        }
    }

    #[test]
    fn fluid_line_preserves_the_fixture_relative_distance() {
        for (body, offset, anchor, dir) in OFFSETS {
            let origin = DVec2::new(anchor, 0.);
            let mut w = scene(origin);
            let wall = offset_wall(&mut w, body, offset);
            let b = w.shape_owner(wall).unwrap();
            for (normal, fraction) in [(dir, 0.), (-dir, 1.)] {
                let water = BuoyancySurface2d::try_new(origin, normal, 1.).unwrap();
                let sample = w.query_buoyancy(b, &water).unwrap();
                assert_eq!(sample.submerged_fraction, fraction);
            }
        }
    }

    #[test]
    fn offset_wall_wakes_sleepers_at_the_measured_gap() {
        for (body, offset, anchor, _) in OFFSETS {
            let mut w = scene(DVec2::new(anchor, 0.));
            let b = w
                .create_body(BodyDesc2d {
                    start_asleep: true,
                    ..BodyDesc2d::dynamic_at(w.origin().offset(Vec2::ZERO))
                })
                .unwrap();
            w.attach_shape(
                b,
                ShapeDesc2d::new(Shape2d::Circle(Circle2d::try_new(0.75).unwrap())),
            )
            .unwrap();
            w.step(DT).unwrap();
            assert_eq!(w.is_body_awake(b), Some(false));
            offset_wall(&mut w, body, offset);
            w.step(DT).unwrap();
            assert_eq!(w.is_body_awake(b), Some(true));
            assert_eq!(w.contacts[0].manifold.points()[0].separation, -0.25);
        }
    }

    #[test]
    fn offset_wall_stops_a_bullet_after_a_quarter_unit() {
        for (body, offset, anchor, dir) in OFFSETS {
            let mut w = scene(DVec2::new(anchor, 0.));
            offset_wall(&mut w, body, offset);
            let b = w
                .create_body(BodyDesc2d {
                    is_bullet: true,
                    linear_velocity: dir * 60.,
                    ..BodyDesc2d::dynamic_at(w.origin().offset(Vec2::ZERO))
                })
                .unwrap();
            w.attach_shape(
                b,
                ShapeDesc2d::new(Shape2d::Circle(Circle2d::try_new(0.25).unwrap())),
            )
            .unwrap();
            w.step(DT).unwrap();
            let t = w.final_solid_time[b.index as usize];
            assert!((t - 0.25).abs() < 0.001, "{t}");
        }
    }

    #[test]
    fn vertical_motion_preserves_shifted_x_through_snapshot_restore() {
        let mut w = scene(DVec2::ZERO);
        let b = w
            .create_body(BodyDesc2d {
                linear_velocity: Vec2::Y * 60.,
                ..BodyDesc2d::dynamic_at((Vec2::X * 0.25).into())
            })
            .unwrap();
        let shift = DVec2::new(LARGE, 0.);
        w.shift_origin(shift).unwrap();
        let mut snapshot = Default::default();
        w.capture_snapshot(&mut snapshot);
        w.shift_origin(-shift).unwrap();
        w.restore_snapshot(&snapshot).unwrap();
        w.step(DT).unwrap();
        w.shift_origin(-shift).unwrap();
        assert_eq!(w.body_transform(b).unwrap().p, DVec2::new(0.25, 1.));
    }

    #[test]
    fn sub_ulp_motion_accumulates_for_dynamic_and_kinematic_poses() {
        let shift = DVec2::new(LARGE, 0.);
        for desc in [
            BodyDesc2d::dynamic_at(DVec2::ZERO),
            BodyDesc2d::kinematic_at(DVec2::ZERO),
        ] {
            let mut w = scene(DVec2::ZERO);
            let b = w
                .create_body(BodyDesc2d {
                    linear_velocity: Vec2::X * 60.,
                    ..desc
                })
                .unwrap();
            w.shift_origin(shift).unwrap();
            for _ in 0..3 {
                let predicted = w.predicted_step_pose(b, DT).unwrap();
                w.step(DT).unwrap();
                assert_eq!(w.body_transform(b), Some(predicted));
            }
            w.shift_origin(-shift).unwrap();
            assert_eq!(w.body_transform(b).unwrap().p.x, 3.);
            assert_eq!(w.body_prev_transform(b).unwrap().p.x, 2.);
        }
    }

    #[test]
    fn bullet_stops_at_cancelling_static_fixture() {
        let mut w = scene(DVec2::ZERO);
        let wall = cancelling_static(&mut w);
        let b = w
            .create_body(BodyDesc2d {
                is_bullet: true,
                linear_velocity: Vec2::X * 240.,
                ..BodyDesc2d::dynamic_at(Vec2::X.into())
            })
            .unwrap();
        w.attach_shape(b, circle()).unwrap();
        w.step(DT).unwrap();
        let x = w.body_transform(b).unwrap().p.x;
        assert!((x - 2.).abs() < 0.001, "{x}");
        assert!(
            w.contacts
                .iter()
                .any(|c| c.touching && c.body_a == wall && c.body_b == b)
        );
    }
    #[test]
    fn cancelling_static_edit_wakes_sleeping_overlap() {
        let mut w = scene(DVec2::ZERO);
        let b = w
            .create_body(BodyDesc2d {
                start_asleep: true,
                ..BodyDesc2d::dynamic_at((Vec2::X * 3.25).into())
            })
            .unwrap();
        w.attach_shape(b, circle()).unwrap();
        w.step(DT).unwrap();
        assert_eq!(w.is_body_awake(b), Some(false));
        cancelling_static(&mut w);
        w.step(DT).unwrap();
        assert_eq!(w.is_body_awake(b), Some(true));
    }
    #[test]
    fn cancelling_kinematic_sensor_crosses_stationary_visitor() {
        let mut w = scene(DVec2::ZERO);
        let visitor = w
            .create_body(BodyDesc2d::static_at(Vec2::X.into()))
            .unwrap();
        w.attach_shape(visitor, circle()).unwrap();
        let k = w
            .create_body_f64(
                DVec2::new(-100_000_001., 0.),
                BodyDesc2d {
                    linear_velocity: Vec2::X * 240.,
                    ..BodyDesc2d::kinematic_at(Vec2::ZERO)
                },
            )
            .unwrap();
        let mut s = circle();
        s.local_transform.p = Vec2::X * 100_000_000.;
        s.is_sensor = true;
        let id = w.attach_shape(k, s).unwrap();
        w.step(DT).unwrap();
        let events = w
            .events
            .sensors
            .iter()
            .map(|e| (e.sensor_shape, e.visitor_body, e.entered));
        assert!(events.eq([(id, visitor, true), (id, visitor, false)]));
    }
    #[test]
    fn huge_origin_preserves_sub_ulp_fixture_offset() {
        let origin = DVec2::new(18_014_398_509_481_984., 0.);
        let mut w = scene(origin);
        let b = w
            .create_body(BodyDesc2d::static_at(w.origin().offset(Vec2::ZERO)))
            .unwrap();
        let mut s = circle();
        s.local_transform.p = Vec2::X;
        let id = w.attach_shape(b, s).unwrap();
        w.sync_queries().unwrap();
        let mut out = Vec::new();
        w.overlap_point_local(Vec2::X, CollisionFilter::ALL, &mut out)
            .unwrap();
        assert_eq!(out, [id]);
        w.overlap_point(origin, CollisionFilter::ALL, &mut out)
            .unwrap();
        assert!(out.is_empty());
        assert_eq!(
            w.cast_ray_f64(origin, Vec2::X, 2., CollisionFilter::ALL)
                .unwrap()
                .unwrap()
                .t,
            0.5
        );
    }
    #[test]
    fn contact_publication_survives_origin_round_trip() {
        let mut w = scene(DVec2::ZERO);
        for desc in [
            BodyDesc2d::static_at(DVec2::ZERO),
            BodyDesc2d::dynamic_at(DVec2::new(0.75, 0.)),
        ] {
            let b = w.create_body(desc).unwrap();
            w.attach_shape(b, circle()).unwrap();
        }
        w.step(DT).unwrap();
        let k = w
            .create_body_f64(DVec2::new(5.123, 0.), BodyDesc2d::kinematic_at(Vec2::ZERO))
            .unwrap();
        w.set_kinematic_target(k, DVec2::new(6.125_000_000_1, 0.), Rot2::IDENTITY)
            .unwrap();
        let before = w.clone();
        let point = w.contacts[0].manifold.points()[0].point;
        let digest = w.state_digest(DigestMode::ExactInternal).unwrap();
        let delta = DVec2::new(100_000_000., 0.);
        w.shift_origin(delta).unwrap();
        let mut bytes = Vec::new();
        w.encode_binary_state(&mut bytes).unwrap();
        let mut replay = scene(DVec2::ZERO);
        replay.decode_binary_state(&bytes).unwrap();
        let mut encoded = Vec::new();
        replay.encode_binary_state(&mut encoded).unwrap();
        assert_eq!(encoded, bytes);
        w.shift_origin(-delta).unwrap();
        replay.shift_origin(-delta).unwrap();
        assert_eq!(diff_world_state_2d_f64(&w, &replay), None);
        assert_eq!(w.contacts[0].manifold.points()[0].point, point);
        assert_eq!(diff_world_state_2d_f64(&before, &w), None);
        for (original, shifted) in before.moved_bodies().iter().zip(w.moved_bodies()) {
            assert_eq!(original.pose.p, shifted.pose.p);
            assert_eq!(original.prev_pose.p, shifted.prev_pose.p);
        }
        assert_eq!(w.state_digest(DigestMode::ExactInternal).unwrap(), digest);
    }
}

#[test]
fn distant_anchors_preserve_implicit_distance_spring_sleep_decision() {
    for (offset, awake) in [(1., false), (2., true)] {
        let mut w = world();
        let p = Vec2::X * 100_000_000.;
        let a = w.create_body(BodyDesc2d::static_at(p)).unwrap();
        let b = disk(&mut w, BodyDesc2d::dynamic_at(p));
        let mut desc = JointDesc2d::distance(a, b, Vec2::ZERO, Vec2::X * offset, 1.);
        if let JointKind2d::Distance {
            min_length,
            max_length,
            ..
        } = &mut desc.kind
        {
            *min_length = 0.;
            *max_length = 3.;
        }
        desc.hertz = 0.001;
        w.create_joint(desc).unwrap();
        for _ in 0..120 {
            w.step(DT).unwrap();
        }
        assert_eq!(w.is_body_awake(b), Some(awake));
    }
}

#[test]
fn shape_group_filter_controls_discrete_and_swept_pairs() {
    use baryx_core::{GroupFilterTable, GroupFilterTag};
    for enabled in [false, true] {
        let mut filter = GroupFilterTable::try_new(3).unwrap();
        assert!(filter.disable_collision(1, 2));
        if enabled {
            assert!(filter.enable_collision(1, 2));
        }
        for (swept, sensor) in [(false, false), (true, false), (false, true), (true, true)] {
            let mut w = world();
            let mut add = |desc: BodyDesc2d, subgroup| {
                assert_eq!(desc.user_data, 0);
                let b = w.create_body(desc).unwrap();
                let mut shape = ShapeDesc2d::new(Shape2d::Circle(Circle2d::try_new(0.1).unwrap()));
                shape.user_data = GroupFilterTag::encode(42, subgroup);
                shape.is_sensor = sensor && subgroup == 1;
                w.attach_shape(b, shape).unwrap();
                b
            };
            let wall = add(BodyDesc2d::static_at(Vec2::ZERO), 1);
            let mover = add(
                BodyDesc2d {
                    linear_velocity: if swept { Vec2::X * 120. } else { Vec2::ZERO },
                    is_bullet: swept,
                    ..BodyDesc2d::dynamic_at(-Vec2::X * if swept { 1. } else { 0.15 })
                },
                2,
            );
            w.step_with_filter(DT, &InlineScheduler, &filter).unwrap();
            if sensor {
                let expected: &[bool] = match (enabled, swept) {
                    (false, _) => &[],
                    (true, false) => &[true],
                    (true, true) => &[true, false],
                };
                assert!(
                    w.events
                        .sensors
                        .iter()
                        .map(|e| e.entered)
                        .eq(expected.iter().copied())
                );
            } else {
                assert_eq!(touching(&w, wall, mover), enabled);
                if swept {
                    assert_eq!(w.body_transform(mover).unwrap().p.x < 0., enabled);
                }
            }
        }
    }
}

#[test]
fn rotating_long_segment_sensor_reports_transit_near_pivot() {
    let mut w = world();
    let k = w
        .create_body(BodyDesc2d {
            angular_velocity: core::f32::consts::FRAC_PI_2 / DT,
            ..BodyDesc2d::kinematic_at(Vec2::ZERO)
        })
        .unwrap();
    let mut shape = ShapeDesc2d::new(Shape2d::Segment(
        baryx_geom2d::Segment2d::try_new(-Vec2::X * 100., Vec2::X * 100.).unwrap(),
    ));
    shape.is_sensor = true;
    let sensor = w.attach_shape(k, shape).unwrap();
    let visitor = disk(&mut w, BodyDesc2d::static_at(Vec2::new(0.25, 0.125)));
    disk(&mut w, BodyDesc2d::static_at(Vec2::new(-0.25, 0.125)));
    w.step(DT).unwrap();
    assert!(
        w.events
            .sensors
            .iter()
            .map(|e| (e.sensor_shape, e.visitor_body, e.entered))
            .eq([(sensor, visitor, true), (sensor, visitor, false)])
    );
}

#[derive(Clone)]
struct StageProbe {
    body: [BodyId; 1],
    seen: [u32; 5],
}
impl StageProbe {
    fn record(&mut self, stage: usize, ctx: &crate::ConstraintStageContext<'_>) {
        assert_eq!(ctx.substeps, 4);
        assert!(ctx.substep < ctx.substeps);
        assert_eq!(ctx.substep + 1 == ctx.substeps, ctx.substep == 3);
        self.seen[stage] |= 1 << ctx.substep;
    }
}
impl crate::UserConstraint for StageProbe {
    fn bodies(&self) -> &[BodyId] {
        &self.body
    }
    fn prepare_step(&mut self, ctx: &mut crate::ConstraintStageContext<'_>) {
        self.record(0, ctx);
    }
    fn prepare_substep(&mut self, ctx: &mut crate::ConstraintStageContext<'_>) {
        self.record(1, ctx);
    }
    fn warm_start(&mut self, ctx: &mut crate::ConstraintStageContext<'_>) {
        self.record(2, ctx);
    }
    fn solve_rows(&mut self, ctx: &mut crate::ConstraintStageContext<'_>) {
        self.record(3, ctx);
    }
    fn store_impulses(&mut self, ctx: &crate::ConstraintStageContext<'_>) {
        self.record(4, ctx);
    }
}
impl UserConstraint2d for StageProbe {
    fn jacobian(&self, _: usize, _: BodyId) -> (Vec2, f32) {
        (Vec2::X, 0.)
    }
    fn encode_deterministic(&self, _: &mut CanonicalHasher) -> Result<(), PhysicsError> {
        Err(PhysicsError::InvalidParameter)
    }
}
fn probe_world() -> (World2d, UserConstraintId) {
    let mut w = World2d::try_with_config(
        Vec2::ZERO,
        SolverConfig {
            substeps: 4,
            ..Default::default()
        },
    )
    .unwrap();
    let b = disk(&mut w, BodyDesc2d::dynamic_at(Vec2::ZERO));
    let id = w
        .register_user_constraint(StageProbe {
            body: [b],
            seen: [0; 5],
        })
        .unwrap();
    (w, id)
}
#[test]
fn substep_context_covers_every_custom_constraint_stage() {
    let (mut w, id) = probe_world();
    w.step(DT).unwrap();
    assert_eq!(
        w.user_constraint::<StageProbe>(id).unwrap().seen,
        [1, 15, 15, 15, 8]
    );
}
#[test]
fn unavailable_digests_do_not_imply_equal_worlds() {
    let (a, _) = probe_world();
    let (b, _) = probe_world();
    for w in [&a, &b] {
        assert!(w.state_digest(DigestMode::ExactInternal).is_err());
    }
    assert_eq!(
        diff_world_state_2d(&a, &b),
        Some(WorldStateDiff2d::DigestUnavailable)
    );
}

#[test]
fn reverse_destruction_preserves_canonical_contact_and_sensor_ends() {
    let mut w = world();
    let mut ids = Vec::new();
    for i in 0..126 {
        let p = Vec2::X * (i as f32 * 6.);
        let b = w.create_body(BodyDesc2d::dynamic_at(p)).unwrap();
        let mut shape = circle();
        shape.is_sensor = i % 2 == 0;
        w.attach_shape(b, shape).unwrap();
        ids.push(b);
        let other = w
            .create_body(BodyDesc2d::static_at(p + Vec2::X * 0.25))
            .unwrap();
        w.attach_shape(other, circle()).unwrap();
    }
    w.step(DT).unwrap();
    ids.reverse();
    w.destroy_bodies_batch(&ids).unwrap();
    let pending = &w.pending_lifecycle_events;
    assert_eq!(pending.contacts().len(), 63);
    assert_eq!(pending.sensors().len(), 63);
    let mut sorted = w.clone();
    sorted.pending_lifecycle_events.sort_canonical();
    assert_eq!(
        w.state_digest(DigestMode::ExactInternal).unwrap(),
        sorted.state_digest(DigestMode::ExactInternal).unwrap()
    );
    assert_eq!(diff_world_state_2d(&w, &sorted), None);
}
