use super::*;

#[test]
fn nonfinite_mass_scale_precedes_negative_friction() {
    let mut out = SolverContact2d {
        friction: -1.,
        ..Default::default()
    };
    out.mass_scale.inv_mass[0] = f32::NAN;
    assert_eq!(out.validate(), Err(PhysicsError::NonFinite));
}

#[test]
fn ordered_hook_retains_direct_latch_edits_unless_the_argument_changes() {
    struct Edit(bool);
    impl PhysicsHooks2d for Edit {
        fn ordered_pre_solve(
            &self,
            _: ContactContext2d,
            out: &mut SolverContact2d,
            latch: &mut u64,
        ) {
            assert_eq!(*latch, 7);
            out.latch_state = 11;
            if self.0 {
                *latch = 13;
            }
        }
    }
    let w = World2d::new();
    let pair = ContactContext2d {
        a: (ShapeId::from_raw(0, 1), BodyId::from_raw(0, 1)),
        b: (ShapeId::from_raw(1, 1), BodyId::from_raw(1, 1)),
        normal: Vec2::X,
        continuous: false,
    };
    for (edit, expected) in [(false, 11), (true, 13)] {
        let mut out = SolverContact2d {
            latch_state: 7,
            ..Default::default()
        };
        out.finish(&Edit(edit), pair, &w.bodies).unwrap();
        assert_eq!(out.latch_state, expected);
    }
}

#[test]
fn hook_footprint_wakes_only_compatible_sleepers() {
    for synced in [false, true] {
        let mut w = World2d::new();
        let mut attach = |desc, layer| {
            let id = w.create_body(desc).unwrap();
            let mut s = circle();
            s.filter = CollisionFilter::new(layer, layer);
            (id, w.attach_shape(id, s).unwrap())
        };
        let (_, wall) = attach(BodyDesc2d::static_at(Vec2::ZERO), 1);
        let (a, _) = attach(BodyDesc2d::dynamic_at(Vec2::X), 1);
        let (b, _) = attach(BodyDesc2d::dynamic_at(-Vec2::X), 2);
        w.set_body_sleeping(a, true).unwrap();
        w.set_body_sleeping(b, true).unwrap();
        if synced {
            w.sync_queries().unwrap();
        }
        w.set_shape_contact_hooks(wall, true).unwrap();
        assert_eq!(w.is_body_awake(a), Some(true));
        assert_eq!(w.is_body_awake(b), Some(false));
    }
}

#[test]
fn cached_candidate_over_budget_is_a_capacity_error() {
    let mut w = World2d::new();
    for desc in [
        BodyDesc2d::static_at(Vec2::ZERO),
        BodyDesc2d::dynamic_at(Vec2::Y),
    ] {
        let id = w.create_body(desc).unwrap();
        w.attach_shape(id, circle()).unwrap();
    }
    w.step(0.01).unwrap();
    assert_eq!(w.candidate_pairs.len(), 1);
    assert_eq!(
        w.validate_rollback_capacity(2, 2, 0, 0),
        Err(PhysicsError::CapacityExceeded)
    );
    assert_eq!(
        w.validate_rollback_capacity(2, 2, 0, 8193),
        Err(PhysicsError::InvalidParameter)
    );
    w.validate_rollback_capacity(2, 2, 1, 0).unwrap();
}

#[test]
fn live_invariants_reject_excess_body_work_and_invalid_joint_constraints() {
    let mut w = World2d::new();
    let a = w.create_body(BodyDesc2d::dynamic_at(Vec2::ZERO)).unwrap();
    let b = w.create_body(BodyDesc2d::dynamic_at(Vec2::X)).unwrap();
    let desc = JointDesc2d::revolute(a, b, Vec2::ZERO, Vec2::ZERO);
    let j = w.create_joint(desc).unwrap().index as usize;
    let i = a.index as usize;
    let invalid = Err(PhysicsError::InvalidParameter);
    let nonfinite = Err(PhysicsError::NonFinite);
    w.bodies[i].extra_substeps = 65;
    assert_eq!(w.validate_invariants(), invalid);
    w.bodies[i].extra_substeps = 64;
    w.bodies[i].extra_solver_iterations = 65;
    assert_eq!(w.validate_invariants(), invalid);
    w.bodies[i].extra_solver_iterations = 64;
    w.validate_invariants().unwrap();
    for (bad, expected) in [
        (
            JointDesc2d {
                break_impulse: Some(0.),
                ..desc
            },
            invalid,
        ),
        (
            JointDesc2d {
                break_impulse: Some(f32::NAN),
                ..desc
            },
            nonfinite,
        ),
        (
            desc.with_limit_spring(crate::LimitSpring2d::new(0., 1.)),
            invalid,
        ),
        (
            desc.with_limit_spring(crate::LimitSpring2d::new(1., f32::INFINITY)),
            nonfinite,
        ),
        (
            JointDesc2d {
                hertz: f32::NAN,
                ..desc
            },
            nonfinite,
        ),
        (
            JointDesc2d {
                damping_ratio: -1.,
                ..desc
            },
            invalid,
        ),
    ] {
        w.joints[j].desc = bad;
        assert_eq!(w.validate_invariants(), expected);
    }
}

#[test]
fn shift_preserves_quarantine_and_translates_readable_history() {
    let mut w = World2d::new();
    let id = w.create_body(BodyDesc2d::dynamic_at(Vec2::X)).unwrap();
    let s = w.attach_shape(id, circle()).unwrap();
    let i = id.index as usize;
    w.bodies[i].force.x = f32::INFINITY;
    w.step(0.01).unwrap();
    let prev = w.body_prev_transform(id).unwrap().p;
    w.shift_origin(Vec2::Y).unwrap();
    assert_eq!(w.body_transform(id).unwrap().p, Vec2::X - Vec2::Y);
    assert_eq!(w.body_prev_transform(id).unwrap().p, prev - Vec2::Y);
    assert_eq!(w.is_body_quarantined(id), Some(true));
    assert!(w.shape_proxies[s.index as usize].is_none());
}

#[cfg(feature = "f64-world")]
#[test]
fn shift_translates_quarantined_wide_history() {
    let mut w = World2dF64::new();
    let x = DVec2::new(50_000.001, 1.);
    let id = w.create_body(BodyDesc2d::dynamic_at(x)).unwrap();
    let s = w.attach_shape(id, circle()).unwrap();
    let i = id.index as usize;
    w.bodies[i].force.x = f32::INFINITY;
    w.step(0.01).unwrap();
    let prev = w.body_prev_transform(id).unwrap().p;
    let shift = DVec2::new(50_000., 0.);
    w.shift_origin(shift).unwrap();
    assert_eq!(w.body_transform(id).unwrap().p, x - shift);
    assert_eq!(w.body_prev_transform(id).unwrap().p, prev - shift);
    assert_eq!(w.is_body_quarantined(id), Some(true));
    assert!(w.shape_proxies[s.index as usize].is_none());
}

#[cfg(feature = "f64-world")]
#[test]
fn sleeping_support_uses_relative_separation_on_both_sides_of_slop() {
    for distance in [0.9945, 1.0055] {
        let mut w =
            World2dF64::try_with_origin(DVec2::ZERO, Vec2::ZERO, Default::default()).unwrap();
        let id = w
            .create_body(BodyDesc2d::dynamic_at(DVec2::new(50_001., 0.)))
            .unwrap();
        let wall = w
            .create_body(BodyDesc2d::static_at(DVec2::new(50_000., 0.)))
            .unwrap();
        for b in [id, wall] {
            w.attach_shape(b, circle()).unwrap();
        }
        w.step(0.01).unwrap();
        assert!(w.contacts.iter().any(|c| c.touching));
        w.set_body_sleeping(id, true).unwrap();
        let mut pose = w.body_transform(id).unwrap();
        pose.p.x = 50_000. + distance;
        let outcome = w
            .reconcile_body_state(id, pose, Vec2::ZERO, 0., Default::default())
            .unwrap();
        assert_eq!(outcome, ReconcileOutcome::SoftReconciled);
        assert_eq!(w.is_body_awake(id), Some(true));
    }
}

#[cfg(feature = "f64-world")]
#[test]
fn new_sensor_overlap_refines_the_conservative_query_before_waking() {
    let mut w = World2dF64::try_with_origin(DVec2::ZERO, Vec2::ZERO, Default::default()).unwrap();
    let wall = w
        .create_body(BodyDesc2d::static_at(DVec2::new(50_000., 0.)))
        .unwrap();
    let mut sensor = circle();
    sensor.is_sensor = true;
    w.attach_shape(wall, sensor).unwrap();
    let id = w
        .create_body(BodyDesc2d::dynamic_at(DVec2::new(50_001.02, 0.)))
        .unwrap();
    w.attach_shape(id, circle()).unwrap();
    w.set_body_sleeping(id, true).unwrap();
    w.sync_queries().unwrap();
    let mut pose = w.body_transform(id).unwrap();
    for (x, awake) in [(50_001.001, false), (50_000.999, true)] {
        pose.p.x = x;
        w.reconcile_body_state(id, pose, Vec2::ZERO, 0., Default::default())
            .unwrap();
        assert_eq!(w.is_body_awake(id), Some(awake));
    }
}

#[cfg(feature = "f64-world")]
#[test]
fn sub_ulp_sensor_exit_wakes_and_applies_authoritative_velocity() {
    for velocity in [Vec2::ZERO, Vec2::X * 0.005] {
        let mut w =
            World2dF64::try_with_origin(DVec2::ZERO, Vec2::ZERO, Default::default()).unwrap();
        let wall = w
            .create_body(BodyDesc2d::static_at(DVec2::new(50_000., 0.)))
            .unwrap();
        let mut sensor = circle();
        sensor.is_sensor = true;
        w.attach_shape(wall, sensor).unwrap();
        let id = w
            .create_body(BodyDesc2d::dynamic_at(DVec2::new(50_000.999, 0.)))
            .unwrap();
        w.attach_shape(id, circle()).unwrap();
        w.step(0.01).unwrap();
        assert!(w.events().sensors.iter().any(|e| e.entered));
        w.set_body_sleeping(id, true).unwrap();
        let mut pose = w.body_transform(id).unwrap();
        for (x, awake) in [(50_000.999_5, false), (50_001.001, true)] {
            if velocity == Vec2::ZERO && !awake {
                continue;
            }
            pose.p.x = x;
            let outcome = w
                .reconcile_body_state_with_sleep(id, pose, velocity, 0., Default::default(), None)
                .unwrap();
            assert_eq!(outcome, ReconcileOutcome::SoftReconciled);
            assert_eq!(w.is_body_awake(id), Some(awake));
            assert_eq!(
                w.body_velocity(id),
                Some((if awake { velocity } else { Vec2::ZERO }, 0.))
            );
        }
        w.step(0.01).unwrap();
        assert!(w.events().sensors.iter().any(|e| !e.entered));
    }
}

#[cfg(feature = "f64-world")]
#[test]
fn kinematic_containment_projects_sub_ulp_excess_at_a_distant_endpoint() {
    let run = |x: f64, enabled| {
        let config = SolverConfig {
            substeps: 1,
            linear_slop: 0.005,
            enable_kinematic_containment: enabled,
            ..Default::default()
        };
        let mut w = World2dF64::try_with_origin(DVec2::ZERO, Vec2::ZERO, config).unwrap();
        let wall = w
            .create_body(BodyDesc2d::kinematic_at(DVec2::new(
                x - 0.9945 - 1. / 256.,
                0.,
            )))
            .unwrap();
        let id = w
            .create_body(BodyDesc2d::dynamic_at(DVec2::new(x, 0.)))
            .unwrap();
        for b in [wall, id] {
            w.attach_shape(
                b,
                ShapeDesc2d::new(Shape2d::Box(
                    baryx_geom2d::Box2d::try_new(Vec2::splat(0.5)).unwrap(),
                )),
            )
            .unwrap();
        }
        // Feed the post-solver displacement directly to CCD. Starting within the
        // skin keeps the initial-overlap sweep from carrying the visitor first.
        w.sync_queries().unwrap();
        w.build_constraint_graph_and_states(false, &InlineScheduler, None)
            .unwrap();
        let scratch = &mut w.solver_scratch;
        scratch
            .readonly_travel
            .resize(scratch.readonly_states.len(), 0.);
        let slot = decode_state_index(scratch.body_to_encoded[wall.index as usize]);
        scratch.readonly_states[slot].delta_pos.x = 1. / 256.;
        w.resolve_sweeps(1. / 64., &InlineScheduler, &AllowAllContactFilter, None)
            .unwrap();
        let slot = decode_state_index(w.solver_scratch.body_to_encoded[id.index as usize]);
        w.solver_scratch.awake_states[slot].delta_pos.x
    };
    assert_eq!(run(50_000., false), 0.);
    let projected = run(0., true);
    assert!((projected - 0.0005).abs() < 1e-7, "{projected}");
    assert_eq!(run(50_000., true), projected);
}

#[test]
fn bullet_grazing_parked_dynamic_carries_while_slam_stops_at_toi_2d() {
    const DT: f32 = 1. / 60.;
    let cfg = SolverConfig {
        substeps: 1,
        speculative_distance: 0.,
        ..Default::default()
    };

    // 1. Bullet grazing a dynamic box already parked against the floor (`Segment::Parked`)
    // must carry tangentially instead of pinning at dx = 0.
    let mut w = World2d::try_with_config(Vec2::ZERO, cfg).unwrap();
    let floor = w
        .create_body(BodyDesc2d::static_at(Vec2::new(0., -0.5)))
        .unwrap();
    let mut floor_shape = ShapeDesc2d::new(Shape2d::Box(
        baryx_geom2d::Box2d::try_new(Vec2::new(10., 0.5)).unwrap(),
    ));
    floor_shape.friction = 0.;
    w.attach_shape(floor, floor_shape).unwrap();

    let mut box_desc = BodyDesc2d::dynamic_at(Vec2::new(0., 0.5));
    box_desc.linear_velocity = Vec2::new(0., -60.);
    let parked_box = w.create_body(box_desc).unwrap();
    let mut box_shape = ShapeDesc2d::new(Shape2d::Box(
        baryx_geom2d::Box2d::try_new(Vec2::splat(0.5)).unwrap(),
    ));
    box_shape.friction = 0.;
    w.attach_shape(parked_box, box_shape).unwrap();

    let mut bullet_desc = BodyDesc2d::dynamic_at(Vec2::new(0., 1.249));
    bullet_desc.is_bullet = true;
    bullet_desc.linear_velocity = Vec2::new(120., 0.);
    let bullet = w.create_body(bullet_desc).unwrap();
    let mut bullet_shape = ShapeDesc2d::new(Shape2d::Circle(
        baryx_geom2d::Circle2d::try_new(0.25).unwrap(),
    ));
    bullet_shape.friction = 0.;
    w.attach_shape(bullet, bullet_shape).unwrap();

    w.step(DT).unwrap();
    let bx = w.body_transform(bullet).unwrap().p.x;
    assert!(
        bx > 1.5,
        "2D bullet grazing parked dynamic box stalled at x={bx}"
    );

    // 2. High-speed normal slam into an already-parked dynamic circle stops at TOI.
    let mut w = World2d::try_with_config(Vec2::ZERO, cfg).unwrap();
    let wall = w
        .create_body(BodyDesc2d::static_at(Vec2::new(0.1875, 0.)))
        .unwrap();
    w.attach_shape(
        wall,
        ShapeDesc2d::new(Shape2d::Box(
            baryx_geom2d::Box2d::try_new(Vec2::new(0.0625, 0.5)).unwrap(),
        )),
    )
    .unwrap();
    let mut a_desc = BodyDesc2d::dynamic_at(Vec2::new(-1., 0.));
    a_desc.is_bullet = true;
    a_desc.linear_velocity = Vec2::new(2. / DT, 0.);
    let a = w.create_body(a_desc).unwrap();
    let ball = ShapeDesc2d::new(Shape2d::Circle(
        baryx_geom2d::Circle2d::try_new(0.125).unwrap(),
    ));
    w.attach_shape(a, ball.clone()).unwrap();

    let mut b_desc = BodyDesc2d::dynamic_at(Vec2::new(-0.0625, -1.625));
    b_desc.is_bullet = true;
    b_desc.linear_velocity = Vec2::new(0., 2. / DT);
    let b = w.create_body(b_desc).unwrap();
    w.attach_shape(b, ball).unwrap();

    w.step(DT).unwrap();
    let by = w.body_transform(b).unwrap().p.y;
    assert!(
        (by - -0.24206).abs() < 0.005,
        "2D ballistic slam into parked dynamic target must stop at TOI: y={by}"
    );
}
