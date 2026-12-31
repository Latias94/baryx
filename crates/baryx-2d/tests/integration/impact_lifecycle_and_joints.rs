//! Impact, lifecycle, and joint contracts.
use baryx_2d::prelude::*;
const DT: f32 = 1. / 60.;
fn world(gravity: f32) -> World2d {
    World2d::try_with_config(Vec2::Y * gravity, SolverConfig::default()).unwrap()
}
fn at(p: Vec2) -> Transform2 {
    Transform2 {
        p,
        ..Transform2::IDENTITY
    }
}
fn rect(x: f32, y: f32) -> ShapeDesc2d {
    ShapeDesc2d::new(Shape2d::Box(Box2d::try_new(Vec2::new(x, y)).unwrap()))
}
fn disk(r: f32) -> ShapeDesc2d {
    ShapeDesc2d::new(Shape2d::Circle(Circle2d::try_new(r).unwrap()))
}
fn add(w: &mut World2d, bd: BodyDesc2d, s: ShapeDesc2d) -> BodyId {
    let b = w.create_body(bd).unwrap();
    w.attach_shape(b, s).unwrap();
    b
}
fn projectile(w: &mut World2d, p: Vec2, v: Vec2, bullet: bool) -> BodyId {
    add(
        w,
        BodyDesc2d {
            is_bullet: bullet,
            linear_velocity: v,
            ..BodyDesc2d::dynamic_at(p)
        },
        disk(0.12),
    )
}
fn check_recast(kinematics: usize) {
    let mut w = world(0.);
    let first = projectile(&mut w, -Vec2::X, Vec2::X * 120., true);
    let free = projectile(&mut w, Vec2::Y * 5., Vec2::X * 84., true);
    add(&mut w, BodyDesc2d::static_at(Vec2::X * 0.1), rect(0.1, 0.4));
    if kinematics == 2 {
        add(&mut w, BodyDesc2d::kinematic_at(Vec2::Y * 20.), disk(0.17));
    }
    // Read-only state 2 is out of range. State 1 aliases the unrelated bullet.
    let k = add(
        &mut w,
        BodyDesc2d {
            linear_velocity: Vec2::Y * 120.,
            ..BodyDesc2d::kinematic_at(Vec2::new(-0.12, -1.5))
        },
        disk(0.1),
    );
    w.step(DT).unwrap();
    assert!((w.body_transform(first).unwrap().p.x + 0.12).abs() < 0.001);
    assert!((w.body_transform(free).unwrap().p.x - 1.4).abs() < 1e-5);
    assert_eq!(w.body_velocity(free).unwrap().0, Vec2::X * 84.);
    assert!((w.body_transform(k).unwrap().p.y - 0.5).abs() < 1e-5);
}
#[test]
fn recast_cannot_index_past_awake_states() {
    check_recast(2);
}
#[test]
fn recast_cannot_overwrite_an_unrelated_bullet() {
    check_recast(1);
}
#[test]
fn restored_padding_does_not_wake_a_separated_sleeper() {
    for moving in [false, true] {
        let config = SolverConfig {
            linear_slop: 0.,
            speculative_distance: 0.,
            ..Default::default()
        };
        let mut w = World2d::try_with_config(Vec2::ZERO, config).unwrap();
        let source = if moving {
            BodyDesc2d {
                linear_velocity: Vec2::Y,
                ..BodyDesc2d::kinematic_at(Vec2::ZERO)
            }
        } else {
            BodyDesc2d::static_at(Vec2::ZERO)
        };
        let a = add(&mut w, source, disk(0.1));
        let b = add(&mut w, BodyDesc2d::dynamic_at(Vec2::X * 0.21), disk(0.1));
        w.set_body_sleeping(b, true).unwrap();
        w.sync_queries().unwrap();
        let mut snap = World2dSnapshot::default();
        w.capture_snapshot(&mut snap);
        let check = |w: &mut World2d| {
            if moving {
                w.step(DT).unwrap();
            } else {
                w.wake_touching(a).unwrap();
            }
            assert_eq!(w.is_body_awake(b), Some(false));
            w.state_digest(DigestMode::ExactInternal).unwrap()
        };
        let direct = check(&mut w);
        w.set_config(SolverConfig {
            speculative_distance: 0.02,
            ..config
        })
        .unwrap();
        w.sync_queries().unwrap();
        w.restore_snapshot(&snap).unwrap();
        assert_eq!(direct, check(&mut w));
    }
}

#[test]
fn mass_override_does_not_hide_solid_to_sensor_transition() {
    let mut w = world(-10.);
    add(&mut w, BodyDesc2d::static_at(-Vec2::Y * 0.1), rect(2., 0.1));
    let id = w
        .create_body(BodyDesc2d::dynamic_at(Vec2::Y * 0.5))
        .unwrap();
    let shape = w.attach_shape(id, disk(0.5)).unwrap();
    w.set_body_mass_properties(id, 2., Vec2::ZERO, 1.).unwrap();
    w.set_body_sleeping(id, true).unwrap();
    assert_eq!(w.is_body_awake(id), Some(false));
    w.set_shape_sensor(shape, true).unwrap();
    assert_eq!(w.is_body_awake(id), Some(true));
    // Toggling sensor participation clears manual mass override and leaves a sensor-only body
    // weightless (matching 3D); re-applying custom mass verifies the floor contact was retired.
    assert_eq!(w.body_mobility_world(id).unwrap().1, Vec2::ZERO);
    w.set_body_mass_properties(id, 2., Vec2::ZERO, 1.).unwrap();
    w.step(DT).unwrap();
    assert!(w.body_transform(id).unwrap().p.y < 0.5);
}

struct RecastFilter(Vec<ShapeId>);
impl PureParallelContactFilter for RecastFilter {
    fn should_collide(&self, a: ShapeId, _: BodyId, _: u64, b: ShapeId, _: BodyId, _: u64) -> bool {
        !self.0.contains(&a) && !self.0.contains(&b)
    }
}
fn recast_scene(extra: usize) -> (World2d, BodyId, RecastFilter) {
    let mut w = world(0.);
    add(
        &mut w,
        BodyDesc2d::static_at(-Vec2::Y * 0.1),
        rect(0.4, 0.1),
    );
    let falling = projectile(&mut w, Vec2::Y, -Vec2::Y * 120., false);
    let mut filter = RecastFilter(Vec::new());
    for _ in 0..extra {
        let mut fixture = disk(0.12);
        fixture.density = 0.;
        filter.0.push(w.attach_shape(falling, fixture).unwrap());
    }
    let bullet = projectile(&mut w, Vec2::new(-1.8, 0.12), Vec2::X * 132., true);
    (w, bullet, filter)
}
#[test]
fn excluded_overlapping_fixtures_do_not_spend_recast_budget() {
    let impact = |extra| {
        let (mut w, b, filter) = recast_scene(extra);
        w.step_with_filter(DT, &InlineScheduler, &filter).unwrap();
        w.body_transform(b).unwrap().p.x
    };
    let clean = impact(0);
    assert!((clean + 0.24).abs() < 0.001);
    assert_eq!(impact(16), clean);
}
#[test]
fn compound_recast_after_hook_rollback_matches_clean_step() {
    struct Disable(BodyId, std::cell::Cell<usize>);
    impl PhysicsHooks2d for Disable {
        fn hook_scope(&self) -> baryx_2d::ContactHookScope {
            baryx_2d::ContactHookScope::All
        }
        fn modify_solver_contacts(&self, ctx: ContactContext2d, out: &mut SolverContact2d) {
            if ctx.a.1 == self.0 || ctx.b.1 == self.0 {
                self.1.set(self.1.get() + 1);
                out.enabled = false;
            }
        }
    }
    let (mut w, b, _) = recast_scene(16);
    let mut snap = World2dSnapshot::default();
    w.capture_snapshot(&mut snap);
    let step = |w: &mut World2d| {
        w.step_with_filter(DT, &InlineScheduler, &RecastFilter(Vec::new()))
            .unwrap();
        assert!((w.body_transform(b).unwrap().p.x + 0.24).abs() < 0.001);
        w.state_digest(DigestMode::ExactInternal).unwrap()
    };
    let clean = step(&mut w);
    w.restore_snapshot(&snap).unwrap();
    // Overlap the bullet with every fixture so even the final recast pair is disabled.
    w.set_body_transform(b, at(Vec2::Y)).unwrap();
    let disable = Disable(b, std::cell::Cell::new(0));
    w.step_with_hooks(DT, &InlineScheduler, &disable).unwrap();
    assert!(disable.1.get() >= 17);
    w.restore_snapshot(&snap).unwrap();
    assert_eq!(clean, step(&mut w));
}

#[test]
fn lone_bullet_recasts_against_clamped_nonbullet() {
    let mut w = world(0.);
    add(
        &mut w,
        BodyDesc2d::static_at(-Vec2::Y * 0.1),
        rect(0.4, 0.1),
    );
    projectile(&mut w, Vec2::Y, -Vec2::Y * 120., false);
    let b = projectile(&mut w, Vec2::new(-1.8, 0.12), Vec2::X * 132., true);
    w.step(DT).unwrap();
    let x = w.body_transform(b).unwrap().p.x;
    assert!((x + 0.24).abs() < 0.001, "{x}");
}
#[test]
fn ccd_respects_restitution_threshold() {
    for (threshold, expected) in [(42., 0.), (36., -27.)] {
        let mut w = World2d::try_with_config(
            Vec2::ZERO,
            SolverConfig {
                restitution_threshold: threshold,
                ..Default::default()
            },
        )
        .unwrap();
        let mut s = disk(0.1);
        s.restitution = 0.75;
        add(&mut w, BodyDesc2d::static_at(Vec2::ZERO), s.clone());
        let b = add(
            &mut w,
            BodyDesc2d {
                linear_velocity: Vec2::X * 36.,
                is_bullet: true,
                ..BodyDesc2d::dynamic_at(-Vec2::X * 0.5)
            },
            s,
        );
        w.step(DT).unwrap();
        assert!((w.body_velocity(b).unwrap().0.x - expected).abs() < 1e-4);
    }
}
#[test]
fn diagonal_bullet_enters_floor_from_l_corner() {
    let mut w = world(0.);
    let edge = w.create_body(BodyDesc2d::static_at(Vec2::ZERO)).unwrap();
    let pts = [
        Vec2::Y * 4.,
        Vec2::Y * 2.,
        Vec2::ZERO,
        Vec2::X * 2.,
        Vec2::X * 4.,
    ];
    for p in pts.windows(4) {
        let c = ChainSegment2d::try_new(p[0], p[1], p[2], p[3]).unwrap();
        w.attach_shape(edge, ShapeDesc2d::new(Shape2d::ChainSegment(c)))
            .unwrap();
    }
    let b = add(
        &mut w,
        BodyDesc2d {
            linear_velocity: Vec2::new(72., -72.),
            is_bullet: true,
            ..BodyDesc2d::dynamic_at(Vec2::new(-0.6, 0.98))
        },
        disk(0.5),
    );
    w.step(DT).unwrap();
    let p = w.body_transform(b).unwrap().p;
    assert!(p.y > 0.37 && p.x.abs() < 0.001, "{p:?}");
}
#[test]
fn kinematic_sweeps_visit_awake_and_sleeping_sensor_pairs() {
    for sleeping in [true, false] {
        for sensor in [true, false] {
            let mut w = world(0.);
            let mut s = rect(0.18, 0.24);
            s.is_sensor = !sensor;
            let b = add(
                &mut w,
                BodyDesc2d {
                    start_asleep: sleeping,
                    ..Default::default()
                },
                s,
            );
            let mut k = rect(0.08, 0.25);
            k.is_sensor = sensor;
            let mover = add(
                &mut w,
                BodyDesc2d {
                    linear_velocity: Vec2::X * 120.,
                    ..BodyDesc2d::kinematic_at(-Vec2::X)
                },
                k,
            );
            w.step(DT).unwrap();
            let events = &w.events().sensors;
            assert_eq!(events.len(), 2, "{sleeping} {sensor}");
            assert_eq!(w.is_body_awake(b), Some(!sleeping));
            assert_ne!(events[0].entered, events[1].entered);
            assert!(
                events
                    .iter()
                    .all(|e| e.sensor_body == if sensor { mover } else { b })
            );
            assert_eq!(w.body_velocity(b).unwrap().0, Vec2::ZERO);
        }
    }
}
fn floor(w: &mut World2d) -> BodyId {
    add(w, BodyDesc2d::static_at(-Vec2::Y * 0.25), rect(3., 0.25))
}
#[test]
fn edits_wake_new_sleepers_even_without_contact_edges() {
    for edit in 0..4 {
        let mut w = world(-9.81);
        let ground = floor(&mut w);
        let b = add(
            &mut w,
            BodyDesc2d {
                start_asleep: true,
                ..BodyDesc2d::dynamic_at(Vec2::Y * 0.4)
            },
            rect(0.3, 0.4),
        );
        match edit {
            0 => w.destroy_body(ground),
            1 => w.set_body_transform(ground, at(-Vec2::Y * 3.)),
            2 => w.set_body_enabled(ground, false),
            _ => w.set_body_type(ground, BodyType::Dynamic),
        }
        .unwrap();
        assert_eq!(w.is_body_awake(b), Some(true));
        w.step(DT).unwrap();
        assert!(w.body_velocity(b).unwrap().0.y < -0.1);
    }
}
#[test]
fn static_sensor_edits_discover_parked_overlaps() {
    for (teleport, sensor) in [(false, true), (true, true), (true, false)] {
        let mut w = world(0.);
        let mut s = rect(0.31, 0.29);
        s.is_sensor = !sensor;
        let b = add(
            &mut w,
            BodyDesc2d {
                start_asleep: true,
                ..Default::default()
            },
            s,
        );
        let mut s = rect(0.19, 0.13);
        s.is_sensor = sensor;
        let fixed = add(
            &mut w,
            BodyDesc2d::static_at(if teleport { Vec2::X * 3. } else { Vec2::ZERO }),
            s,
        );
        if teleport {
            w.step(DT).unwrap();
            assert_eq!(w.is_body_awake(b), Some(false));
            w.set_body_transform(fixed, at(Vec2::ZERO)).unwrap();
        }
        w.step(DT).unwrap();
        assert_eq!(w.is_body_awake(b), Some(false));
        assert!(
            w.events()
                .sensors
                .iter()
                .any(|e| e.entered && e.sensor_body == if sensor { fixed } else { b })
        );
    }
}
#[test]
fn lifted_sleeper_returns_to_support() {
    let mut w = world(-9.81);
    floor(&mut w);
    let b = add(
        &mut w,
        BodyDesc2d::dynamic_at(Vec2::Y * 0.4),
        rect(0.3, 0.4),
    );
    w.step(DT).unwrap();
    w.set_body_sleeping(b, true).unwrap();
    let mut t = w.body_transform(b).unwrap();
    t.p.y += 0.03;
    assert_eq!(
        w.reconcile_body_state(b, t, Vec2::ZERO, 0., ReconcilePolicy::default())
            .unwrap(),
        ReconcileOutcome::SoftReconciled
    );
    assert_eq!(w.is_body_awake(b), Some(true));
    for _ in 0..20 {
        w.step(DT).unwrap();
    }
    assert!((w.body_transform(b).unwrap().p.y - 0.4).abs() < 0.006);
}
#[test]
fn binary_preserves_fixture_attach_sleep_policy_independent_of_tick() {
    for tick in [0, 3] {
        for fresh in [false, true] {
            let mut w = world(0.);
            for _ in 0..tick {
                w.step(DT).unwrap();
            }
            let b = w
                .create_body(BodyDesc2d {
                    start_asleep: fresh,
                    ..BodyDesc2d::dynamic_at(Vec2::Y * 1.8)
                })
                .unwrap();
            if !fresh {
                w.set_body_sleeping(b, true).unwrap();
            }
            let mut bytes = Vec::new();
            w.encode_binary_state(&mut bytes).unwrap();
            let mut dst = World2d::new();
            dst.decode_binary_state(&bytes).unwrap();
            assert_eq!(
                dst.state_digest(DigestMode::ExactInternal),
                w.state_digest(DigestMode::ExactInternal)
            );
            for x in [&mut dst, &mut w] {
                x.attach_shape(b, disk(0.27)).unwrap();
                assert_eq!(x.is_body_awake(b), Some(!fresh));
            }
        }
    }
}
fn elastic(gravity: f32) -> World2d {
    World2d::try_with_config(
        Vec2::Y * gravity,
        SolverConfig {
            enable_restitution_propagation: true,
            restitution_iterations: 8,
            substeps: 4,
            restitution_threshold: 0.15,
            enable_sleeping: false,
            ..Default::default()
        },
    )
    .unwrap()
}
#[test]
fn elasticity_does_not_raise_successive_apices() {
    for radius in [0.5, 0.32] {
        let mut w = elastic(-9.81);
        floor(&mut w);
        let mut ball = disk(radius);
        ball.restitution = 1.;
        let b = add(
            &mut w,
            BodyDesc2d::dynamic_at(Vec2::Y * (radius + 1.67)),
            ball,
        );
        w.set_body_mass_properties(b, 1., Vec2::ZERO, 0.5 * radius * radius)
            .unwrap();
        let mut apex = 1.67;
        let mut up = false;
        let mut peaks = 0;
        for _ in 0..480 {
            w.step(DT).unwrap();
            let v = w.body_velocity(b).unwrap().0.y;
            if up && v <= 0. {
                let y = w.body_transform(b).unwrap().p.y - radius;
                assert!(y <= apex + 0.002, "apex {apex} -> {y}");
                apex = y;
                peaks += 1;
            }
            up = v > 0.;
        }
        assert!(peaks >= 5, "{peaks}");
    }
}
#[test]
fn speculative_gap_cannot_finance_rebound() {
    for v in [-0.72, -1.2] {
        let mut w = elastic(0.);
        floor(&mut w);
        let mut ball = disk(0.5);
        ball.restitution = 1.;
        let b = add(
            &mut w,
            BodyDesc2d {
                linear_velocity: Vec2::Y * v,
                ..BodyDesc2d::dynamic_at(Vec2::Y * 0.515)
            },
            ball,
        );
        w.step(DT).unwrap();
        let y = w.body_transform(b).unwrap().p.y;
        if v == -0.72 {
            assert!(y > 0.5 && w.body_velocity(b).unwrap().0.y < 0.);
        } else {
            assert!((y - 0.5).abs() < 1e-4, "{y}");
        }
    }
}
#[test]
fn cradle_transmits_across_inelastic_middle_contact() {
    for speed in [3.7, 6.4] {
        let mut w = elastic(0.);
        let mut balls = Vec::new();
        for (i, e) in [1., 0., 0., 1.].into_iter().enumerate() {
            let mut s = disk(0.38);
            s.restitution = e;
            s.friction = 0.;
            balls.push(add(
                &mut w,
                BodyDesc2d {
                    linear_velocity: if i == 0 { Vec2::X * speed } else { Vec2::ZERO },
                    ..BodyDesc2d::dynamic_at(Vec2::X * (i as f32 * 0.76))
                },
                s,
            ));
        }
        w.step(DT).unwrap();
        let vs: Vec<_> = balls
            .iter()
            .map(|&b| w.body_velocity(b).unwrap().0.x)
            .collect();
        assert!(vs[3] >= speed * 0.49, "{vs:?}");
        assert!((vs.iter().sum::<f32>() - speed).abs() < 1e-4);
        assert!(vs.iter().map(|v| v * v).sum::<f32>() <= speed * speed + 1e-4);
    }
}
#[test]
fn motor_gain_is_per_frame() {
    for substeps in [1, 3, 4, 8] {
        let mut w = World2d::try_with_config(
            Vec2::ZERO,
            SolverConfig {
                substeps,
                ..Default::default()
            },
        )
        .unwrap();
        let a = w.create_body(BodyDesc2d::static_at(Vec2::ZERO)).unwrap();
        let b = w
            .create_body(BodyDesc2d::dynamic_at(Vec2::X * 2.5))
            .unwrap();
        w.create_joint(JointDesc2d {
            kind: JointKind2d::Motor {
                linear_offset: Vec2::X * 0.5,
                angular_offset: 0.,
                max_force: 1e6,
                max_torque: 0.,
                correction_factor: 0.36,
            },
            ..JointDesc2d::weld(a, b, Vec2::ZERO, Vec2::ZERO)
        })
        .unwrap();
        w.step(DT).unwrap();
        let x = w.body_transform(b).unwrap().p.x;
        assert!((x - 1.78).abs() < 1e-5, "{substeps} {x}");
    }
}
#[test]
fn ranged_distance_drives_rest_length_inside_hard_stops() {
    let mut w = world(0.);
    let a = w.create_body(BodyDesc2d::static_at(Vec2::ZERO)).unwrap();
    let b = w
        .create_body(BodyDesc2d::dynamic_at(Vec2::X * 2.2))
        .unwrap();
    let joint = |lo, hi| JointDesc2d {
        kind: JointKind2d::Distance {
            local_anchor_a: Vec2::ZERO,
            local_anchor_b: Vec2::ZERO,
            length: 1.4,
            min_length: lo,
            max_length: hi,
        },
        hertz: 4.2,
        ..JointDesc2d::distance(a, b, Vec2::ZERO, Vec2::ZERO, 1.4)
    };
    assert_eq!(
        w.create_joint(joint(2., 2.)),
        Err(PhysicsError::InvalidParameter)
    );
    w.create_joint(joint(0.8, 2.4)).unwrap();
    w.step(DT).unwrap();
    assert!(w.body_velocity(b).unwrap().0.x < -0.1);
    let mut bytes = Vec::new();
    w.encode_binary_state(&mut bytes).unwrap();
    let mut restored = World2d::new();
    restored.decode_binary_state(&bytes).unwrap();
    for x in [&mut restored, &mut w] {
        for _ in 0..50 {
            x.step(DT).unwrap();
        }
        assert!((x.body_transform(b).unwrap().p.x - 1.4).abs() < 0.001);
        x.set_body_velocity(b, Vec2::X * 170., 0.).unwrap();
        x.step(DT).unwrap();
        assert!(x.body_transform(b).unwrap().p.x <= 2.401);
    }
    assert_eq!(
        restored.state_digest(DigestMode::ExactInternal),
        w.state_digest(DigestMode::ExactInternal)
    );
}
#[test]
fn cantilever_slider_resists_sag_and_rotation() {
    let mut w = world(-9.81);
    let a = w.create_body(BodyDesc2d::static_at(Vec2::ZERO)).unwrap();
    let b = w.create_body(BodyDesc2d::dynamic_at(Vec2::X * 3.)).unwrap();
    w.set_body_mass_properties(b, 1., Vec2::ZERO, 0.05).unwrap();
    w.create_joint(JointDesc2d::prismatic(
        a,
        b,
        Vec2::ZERO,
        -Vec2::X * 3.,
        Vec2::X,
    ))
    .unwrap();
    for _ in 0..120 {
        w.step(DT).unwrap();
        let t = w.body_transform(b).unwrap();
        assert!(t.p.y.abs() < 0.002 && t.q.sin.abs() < 1e-4, "{t:?}");
    }
}

#[test]
fn first_compression_cannot_return_more_energy_than_incident() {
    for speed in [2.4, 3.2, 4.7] {
        let mut w = elastic(-9.81);
        floor(&mut w);
        let mut ball = disk(0.5);
        ball.restitution = 1.;
        let b = add(
            &mut w,
            BodyDesc2d {
                linear_velocity: -Vec2::Y * speed,
                ..BodyDesc2d::dynamic_at(Vec2::Y * 0.515)
            },
            ball,
        );
        w.set_body_mass_properties(b, 1., Vec2::ZERO, 0.125)
            .unwrap();
        let energy = |w: &World2d| {
            9.81 * w.body_transform(b).unwrap().p.y
                + 0.5 * w.body_velocity(b).unwrap().0.length_squared()
        };
        let before = energy(&w);
        w.step(DT).unwrap();
        let after = energy(&w);
        assert!(
            w.body_velocity(b).unwrap().0.y > 0. && after <= before + 1e-5,
            "{before} -> {after}"
        );
    }
}

#[test]
fn supported_impact_does_not_reapply_the_wall_reaction() {
    let mut w = elastic(0.);
    add(
        &mut w,
        BodyDesc2d::static_at(Vec2::X * 0.25),
        rect(0.25, 1.5),
    );
    let mut ball = disk(0.4);
    ball.restitution = 1.;
    ball.friction = 0.;
    let front = add(&mut w, BodyDesc2d::dynamic_at(-Vec2::X * 0.4), ball.clone());
    let rear = add(
        &mut w,
        BodyDesc2d {
            linear_velocity: Vec2::X * 4.2,
            ..BodyDesc2d::dynamic_at(-Vec2::X * 1.2)
        },
        ball,
    );
    w.step(DT).unwrap();
    let x = w.body_velocity(front).unwrap().0.x;
    let y = w.body_velocity(rear).unwrap().0.x;
    assert!(x * x + y * y <= 4.2 * 4.2 + 1e-4, "{x} {y}");
}

#[cfg(feature = "std")]
#[test]
fn propagation_digest_matches_across_widths_and_all_worker_counts() {
    let run = |simd_mode, scheduler: &dyn TaskScheduler| {
        let mut w = World2d::try_with_config(
            Vec2::ZERO,
            SolverConfig {
                simd_mode,
                min_parallel_color_constraints: 1,
                enable_restitution_propagation: true,
                restitution_iterations: 6,
                restitution_threshold: 0.2,
                ..Default::default()
            },
        )
        .unwrap();
        // Reach the parallel cutoff with mixed elastic and inelastic rows in each batch.
        for row in 0..256 {
            for i in 0..4 {
                let mut s = disk(0.375);
                s.restitution = if (row + i) % 3 == 0 { 0.85 } else { 0. };
                let p = Vec2::new(i as f32 * 0.75, row as f32 * 1.25);
                add(
                    &mut w,
                    BodyDesc2d {
                        linear_velocity: if i == 0 { Vec2::X * 3.7 } else { Vec2::ZERO },
                        ..BodyDesc2d::dynamic_at(p)
                    },
                    s,
                );
            }
        }
        w.step_with_scheduler(DT, scheduler).unwrap();
        w.state_digest(DigestMode::ExactInternal).unwrap()
    };
    let baseline = run(SimdMode::Scalar4, &InlineScheduler);
    for workers in 1..=16 {
        let pool = ResidentThreadPool::new(workers);
        for mode in [SimdMode::Scalar4, SimdMode::Wide4, SimdMode::Auto] {
            assert_eq!(baseline, run(mode, &pool), "{mode:?} {workers}");
        }
    }
}

mod track_c;

#[test]
fn fast_ordinary_disk_recasts_against_a_parked_bullet() {
    let mut w = world(0.);
    add(
        &mut w,
        BodyDesc2d::static_at(-Vec2::Y * 0.1),
        rect(0.4, 0.1),
    );
    let falling = projectile(&mut w, Vec2::Y, -Vec2::Y * 120., true);
    let runner = projectile(&mut w, Vec2::new(-1.8, 0.12), Vec2::X * 132., false);
    w.step(DT).unwrap();
    assert!((w.body_transform(falling).unwrap().p.y - 0.12).abs() < 0.001);
    let x = w.body_transform(runner).unwrap().p.x;
    assert!((x + 0.24).abs() < 0.001, "{x}");
}

#[test]
fn segment_sensor_sweeps_keep_original_visitor_identity() {
    for edge in [
        Shape2d::Segment(Segment2d::try_new(-Vec2::X, Vec2::X).unwrap()),
        Shape2d::ChainSegment(
            ChainSegment2d::try_new(-Vec2::X * 2., -Vec2::X, Vec2::X, Vec2::X * 2.).unwrap(),
        ),
    ] {
        let mut w = world(0.);
        let mut s = ShapeDesc2d::new(edge);
        s.is_sensor = true;
        let sensor = add(
            &mut w,
            BodyDesc2d {
                linear_velocity: Vec2::Y * 120.,
                ..BodyDesc2d::kinematic_at(-Vec2::Y)
            },
            s,
        );
        let visitor = add(&mut w, BodyDesc2d::static_at(Vec2::ZERO), disk(0.1));
        w.step(DT).unwrap();
        assert!(
            w.events()
                .sensors
                .iter()
                .map(|e| (e.sensor_body, e.visitor_body, e.entered))
                .eq([(sensor, visitor, true), (sensor, visitor, false)])
        );
    }
}

#[test]
fn carried_disk_sweeps_thin_walls_and_stationary_dynamics_before_reporting_sensors() {
    for dynamic in [false, true] {
        let mut w = world(0.);
        let b = add(&mut w, BodyDesc2d::dynamic_at(Vec2::ZERO), disk(0.12));
        add(
            &mut w,
            BodyDesc2d {
                linear_velocity: Vec2::X * 180.,
                ..BodyDesc2d::kinematic_at(-Vec2::X * 0.6)
            },
            rect(0.05, 1.),
        );
        let obstacle = add(
            &mut w,
            if dynamic {
                BodyDesc2d::dynamic_at(Vec2::X)
            } else {
                BodyDesc2d::static_at(Vec2::X)
            },
            rect(0.01, 1.),
        );
        let mut trigger = |x| {
            let mut s = rect(0.01, 0.2);
            s.is_sensor = true;
            add(&mut w, BodyDesc2d::static_at(Vec2::X * x), s)
        };
        let near = trigger(0.4);
        trigger(1.6);
        w.step(DT).unwrap();
        let p = w.body_transform(b).unwrap().p;
        assert!((p.x - 0.87).abs() < 0.006, "{dynamic} {p:?}");
        if dynamic {
            assert!(w.body_velocity(obstacle).unwrap().0.x > 0.);
        }
        assert!(
            w.events()
                .sensors
                .iter()
                .filter(|e| e.visitor_body == b)
                .map(|e| (e.sensor_body, e.entered))
                .eq([(near, true), (near, false)])
        );
    }
}
