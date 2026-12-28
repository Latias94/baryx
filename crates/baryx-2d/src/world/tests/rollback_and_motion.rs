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
    assert!(w.cast_ray(ray, CollisionFilter::ALL).is_none());
    w.restore_snapshot(&awake).unwrap();
    let hit = w.cast_ray(ray, CollisionFilter::ALL).unwrap();
    assert_eq!(hit.body_id, body);
    let mut found = Vec::new();
    w.query_aabb(
        Aabb2::new(-Vec2::splat(0.01), Vec2::splat(0.01)),
        CollisionFilter::ALL,
        &mut found,
    );
    assert_eq!(found, [hit.shape_id]);
    let mut discrete = w.clone();
    let wall = disk(&mut discrete, BodyDesc2d::static_at(Vec2::Y * 0.19));
    discrete.step_default(DT).unwrap();
    assert!(touching(&discrete, body, wall));
    let c = bullet(&mut w, -Vec2::X * 2., Vec2::X * 240.);
    w.step_default(DT).unwrap();
    assert!(touching(&w, body, c));
    assert!(w.body_transform(c).unwrap().p.x < 0.);
}

fn slide(w: &mut World2d) -> BodyId {
    let a = bullet(w, Vec2::ZERO, Vec2::splat(240.));
    disk(
        w,
        BodyDesc2d {
            start_asleep: true,
            ..BodyDesc2d::dynamic_at(Vec2::new(1.2, 1.))
        },
    );
    a
}
#[test]
fn third_bullet_hits_circle_stopped_during_slide() {
    let mut w = world();
    let a = slide(&mut w);
    let b = bullet(&mut w, Vec2::new(1., 2.), Vec2::Y * 60.);
    let c = bullet(&mut w, Vec2::new(-2.6, 2.65), Vec2::X * 240.);
    w.step_default(DT).unwrap();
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
    let a = slide(&mut w);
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
    w.step_default(DT).unwrap();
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
    w.step_default(DT).unwrap();
    let mut snapshot = World2dSnapshot::default();
    w.capture_snapshot(&mut snapshot);
    w.detach_shape(first).unwrap();
    let second = w.attach_shape(b, s).unwrap();
    assert_eq!(first.index, second.index);
    w.step_default(DT).unwrap();
    assert!(touching(&w, b, visitor));
    w.restore_snapshot(&snapshot).unwrap();
    w.refresh_pairs().unwrap();
    let mut count = 0;
    w.pair_table.visit_body_pairs(a.index, |_| count += 1);
    assert_eq!(count, 1);
    w.pair_table
        .visit_body_pairs(b.index, |_| panic!("stale owner"));
    w.set_body_enabled(b, false).unwrap();
    w.step_default(DT).unwrap();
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
    w.step_default(DT).unwrap();
    assert!(touching(&w, a, sensor));
    let mut bytes = Vec::new();
    w.encode_binary_state(&mut bytes).unwrap();
    let mut restored = world();
    restored.decode_binary_state(&bytes).unwrap();
    assert_eq!(restored.joints[filter.index as usize].last_h.to_bits(), 0);
    assert_eq!(restored.contacts[0].last_h.to_bits(), 0);
    for dt in [1. / 90., 1. / 30., 1. / 120.] {
        w.step_default(dt).unwrap();
        restored.step_default(dt).unwrap();
        assert_eq!(diff_world_state_2d(&w, &restored), None);
        assert_eq!(
            w.canonical_digest(DigestMode::ExactInternal).unwrap(),
            restored
                .canonical_digest(DigestMode::ExactInternal)
                .unwrap()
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
        w.step_default(1. / 64.).unwrap();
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
            w.step_default(DT).unwrap();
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
    allowed.step_default(DT).unwrap();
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
        w.query_aabb((p, p), f, &mut out);
        assert_eq!(out, [id]);
        w.query_aabb(Aabb2::new(local, local), f, &mut out);
        assert_eq!(out, [id]);
        w.overlap_point(p, f, &mut out);
        assert_eq!(out, [id]);
        w.overlap_point(local, f, &mut out);
        assert_eq!(out, [id]);
        let hit = w.cast_ray_f64(DVec2::ZERO, Vec2::X, 5., f).unwrap();
        assert_eq!((hit.shape_id, hit.t), (id, 2.5));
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
    w.step_default(DT).unwrap();
    let initial = w.clone();
    w.set_origin(DVec2::new(50_000., 0.)).unwrap();
    w.set_origin(DVec2::ZERO).unwrap();
    assert_eq!(w.body_prev_transform(id).unwrap().p, start);
    assert_eq!(diff_world_state_2d_f64(&initial, &w), None);
    let mut other = w.clone();
    other.bodies.history_mut(id.index as usize)[1].x += 1e-12;
    assert!(matches!(
        diff_world_state_2d_f64(&w, &other),
        Some(WorldStateDiff2d::BodyField {
            field: "prev_world_position.x",
            ..
        })
    ));
    assert_ne!(
        w.canonical_digest(DigestMode::ExactInternal).unwrap(),
        other.canonical_digest(DigestMode::ExactInternal).unwrap()
    );
    let mut bytes = Vec::new();
    w.encode_binary_state(&mut bytes).unwrap();
    other.decode_binary_state(&bytes).unwrap();
    assert_eq!(diff_world_state_2d_f64(&w, &other), None);
    let mut replay = Vec::new();
    other.encode_binary_state(&mut replay).unwrap();
    assert_eq!(bytes, replay);
}
