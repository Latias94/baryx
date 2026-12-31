use super::*;

/// SL-02: Solving joints BEFORE contacts prevents 200x heavier boxes from tunneling through
/// spring-suspended light balls across multi-color constraint graphs.
#[test]
fn sl_02_joints_solve_before_contacts_preventing_heavy_tunnel_through_light_springs() {
    let mut w = World2d::try_with_config(
        Vec2::new(0.0, -9.81),
        SolverConfig {
            substeps: 4,
            extra_solver_iterations: 0,
            ..SolverConfig::default()
        },
    )
    .unwrap();
    let mut pairs = Vec::with_capacity(16);
    for i in 0..16 {
        let x = 3.0 * i as f32;
        let ceiling = w
            .create_body(BodyDesc2d::static_at(Vec2::new(x, 4.0)))
            .unwrap();
        let ball = w
            .create_body(BodyDesc2d::dynamic_at(Vec2::new(x, 2.0)))
            .unwrap();
        let mut bd = circle_desc(0.3);
        bd.density = 1.0;
        w.attach_shape(ball, bd).unwrap();

        let mut jd = JointDesc2d::distance(ceiling, ball, Vec2::ZERO, Vec2::ZERO, 2.0);
        jd.hertz = 4.0;
        jd.damping_ratio = 0.5;
        w.create_joint(jd).unwrap();

        let heavy = w
            .create_body(BodyDesc2d::dynamic_at(Vec2::new(x, 3.2)))
            .unwrap();
        let mut hd = box_desc(0.5, 0.5);
        hd.density = 56.0;
        w.attach_shape(heavy, hd).unwrap();
        pairs.push((ball, heavy));
    }

    for tick in 0..180 {
        w.step(DT).unwrap();
        for (idx, &(ball, heavy)) in pairs.iter().enumerate() {
            let by = w.body_transform(ball).unwrap().p.y;
            let hy = w.body_transform(heavy).unwrap().p.y;
            assert!(
                hy > by + 0.3,
                "pair {idx} tunneled on tick {tick}: heavy.y={hy} <= ball.y+0.3={}",
                by + 0.3
            );
        }
    }
}

/// LC-02: Zero-inv_mass (sensor-only) dynamic bodies do not integrate gravity as unstoppable
/// infinite-mass anchors dragging jointed dynamic bodies through static shelves.
#[test]
fn lc_02_zero_inv_mass_dynamic_body_does_not_fall_under_gravity() {
    let mut w = World2d::new();
    // Create dynamic body A with a temporary solid + sensor, then detach the solid so inv_mass == 0.
    let a = w
        .create_body(BodyDesc2d::dynamic_at(Vec2::new(0.0, 5.0)))
        .unwrap();
    let solid = w.attach_shape(a, circle_desc(0.25)).unwrap();
    let mut sensor = circle_desc(0.5);
    sensor.is_sensor = true;
    sensor.density = 0.0;
    w.attach_shape(a, sensor).unwrap();
    w.detach_shape(solid).unwrap();

    // Dynamic box B resting on a static shelf at y = 4.0, joined to A by a Distance joint.
    let shelf = w
        .create_body(BodyDesc2d::static_at(Vec2::new(2.0, 3.75)))
        .unwrap();
    w.attach_shape(shelf, box_desc(2.0, 0.25)).unwrap();

    let b = w
        .create_body(BodyDesc2d::dynamic_at(Vec2::new(2.0, 4.5)))
        .unwrap();
    w.attach_shape(b, box_desc(0.5, 0.5)).unwrap();
    w.create_joint(JointDesc2d::distance(a, b, Vec2::ZERO, Vec2::ZERO, 2.0))
        .unwrap();

    step_n(&mut w, 60);
    let pa = w.body_transform(a).unwrap().p;
    let (va, _) = w.body_velocity(a).unwrap();
    let pb = w.body_transform(b).unwrap().p;
    assert!(
        (pa.y - 5.0).abs() < 1.0e-5 && va == Vec2::ZERO,
        "zero-inv_mass dynamic body must not accelerate under gravity: pa={pa:?}, va={va:?}"
    );
    assert!(
        pb.y >= 4.48,
        "jointed body B must not be dragged through static shelf: pb={pb:?}"
    );
}

/// LC-03: Detaching or replacing a pure sensor fixture preserves custom `set_body_mass_properties`.
#[test]
fn lc_03_sensor_detach_and_replace_preserve_custom_mass_properties() {
    let mut w = World2d::try_with_config(Vec2::ZERO, SolverConfig::default()).unwrap();
    let b = w.create_body(BodyDesc2d::dynamic_at(Vec2::ZERO)).unwrap();
    w.attach_shape(b, box_desc(0.5, 0.5)).unwrap();
    w.set_body_mass_properties(b, 10.0, Vec2::new(0.0, -0.3), 5.0)
        .unwrap();

    let mut s1 = circle_desc(1.0);
    s1.density = 0.0;
    s1.is_sensor = true;
    let sid = w.attach_shape(b, s1).unwrap();
    step_n(&mut w, 5);

    let mut s2 = box_desc(0.8, 0.8);
    s2.density = 0.0;
    s2.is_sensor = true;
    w.replace_shape(sid, s2.shape).unwrap();
    w.detach_shape(sid).unwrap();

    // Also preserve custom mass across disable/re-enable same-type migration.
    w.set_body_enabled(b, false).unwrap();
    w.set_body_enabled(b, true).unwrap();

    // Impulse (10, 0) at world (0, 0) produces dv = (1, 0) and dw = r x J / I = (0.3 * 10) / 5 = -0.6.
    // Wait: world_center = (0, -0.3), so r = (0, 0) - (0, -0.3) = (0, +0.3),
    // r x J = 0*0 - 0.3*10 = -3.0 -> dw = -3.0 / 5.0 = -0.6.
    w.apply_impulse_at_point(b, Vec2::new(10.0, 0.0), Vec2::ZERO)
        .unwrap();
    let (v, ang_v) = w.body_velocity(b).unwrap();
    assert!(
        (v.x - 1.0).abs() < 1.0e-5 && v.y.abs() < 1.0e-5,
        "got v={v:?}"
    );
    assert!((ang_v - (-0.6)).abs() < 1.0e-5, "got ang_v={ang_v}");
}

/// LC-09: `set_body_transform` + immediate `set_body_sleeping(true)` retires stale contacts and
/// sensors instead of stranding them in `sleeping_contacts` or dragging former neighbors to sleep.
#[test]
fn lc_09_teleport_and_immediate_sleep_retires_contacts_and_sensors() {
    // Part 1: Touching static floor + static sensor -> teleport + immediate sleep.
    let mut w = World2d::new();
    let floor = w
        .create_body(BodyDesc2d::static_at(Vec2::new(0.0, -0.5)))
        .unwrap();
    w.attach_shape(floor, box_desc(10.0, 0.5)).unwrap();
    let sensor_body = w
        .create_body(BodyDesc2d::static_at(Vec2::new(0.0, 0.5)))
        .unwrap();
    let mut sd = box_desc(1.0, 1.0);
    sd.is_sensor = true;
    w.attach_shape(sensor_body, sd).unwrap();

    let box_id = w
        .create_body(BodyDesc2d::dynamic_at(Vec2::new(0.0, 0.5)))
        .unwrap();
    w.attach_shape(box_id, box_desc(0.5, 0.5)).unwrap();

    w.step(DT).unwrap();
    assert!(
        w.events()
            .contacts
            .iter()
            .any(|e| e.kind == ContactEventKind::Begin)
    );
    assert!(w.events().sensors.iter().any(|e| e.entered));

    // Exact Rapier #448 batch: teleport to pool pos + zero vel + immediate sleep before stepping.
    let pool_tf = at(Vec2::new(0.0, 20.0));
    w.set_body_transform(box_id, pool_tf).unwrap();
    w.set_body_velocity(box_id, Vec2::ZERO, 0.0).unwrap();
    w.set_body_sleeping(box_id, true).unwrap();
    assert_eq!(w.is_body_awake(box_id), Some(false));

    let mut saw_end = false;
    let mut saw_exit = false;
    for _ in 0..10 {
        w.step(DT).unwrap();
        saw_end |= w
            .events()
            .contacts
            .iter()
            .any(|e| e.kind == ContactEventKind::End);
        saw_exit |= w.events().sensors.iter().any(|e| !e.entered);
    }
    assert!(
        saw_end,
        "ContactEventKind::End must fire after teleport+sleep"
    );
    assert!(saw_exit, "SensorEvent exit must fire after teleport+sleep");
    assert_eq!(w.is_body_awake(box_id), Some(false));
    assert_eq!(w.body_transform(box_id), Some(pool_tf));

    // Part 2: Dynamic-dynamic touching pair: teleporting B away + sleeping B must not sleep A.
    let mut w2 = World2d::try_with_config(Vec2::ZERO, SolverConfig::default()).unwrap();
    let a = w2
        .create_body(BodyDesc2d {
            enable_sleep: false,
            ..BodyDesc2d::dynamic_at(Vec2::ZERO)
        })
        .unwrap();
    w2.attach_shape(a, box_desc(0.5, 0.5)).unwrap();
    let b = w2
        .create_body(BodyDesc2d::dynamic_at(Vec2::new(0.95, 0.0)))
        .unwrap();
    w2.attach_shape(b, box_desc(0.5, 0.5)).unwrap();
    w2.step(DT).unwrap();
    assert!(
        w2.events()
            .contacts
            .iter()
            .any(|e| e.kind == ContactEventKind::Begin)
    );

    w2.set_body_transform(b, at(Vec2::new(0.0, 20.0))).unwrap();
    w2.set_body_velocity(b, Vec2::ZERO, 0.0).unwrap();
    // Previously failed with InvalidParameter because A had enable_sleep=false and stayed unioned!
    w2.set_body_sleeping(b, true).unwrap();
    assert_eq!(w2.is_body_awake(b), Some(false));
    assert_eq!(w2.is_body_awake(a), Some(true));
    w2.step(DT).unwrap();
    assert!(
        w2.events()
            .contacts
            .iter()
            .any(|e| e.kind == ContactEventKind::End)
    );
}

/// CPR-P1-4: Zero-length slack Distance joint (`min_length=0, max_length=1`) produces zero
/// artificial +X brake when endpoints coincide and brakes symmetrically when exceeding `max_length`.
#[test]
fn cpr_p1_4_zero_length_slack_distance_joint_is_rotationally_symmetric() {
    let run_vel = |v0: Vec2, steps: usize| {
        let mut w = World2d::try_with_config(Vec2::ZERO, SolverConfig::default()).unwrap();
        let a = w.create_body(BodyDesc2d::dynamic_at(Vec2::ZERO)).unwrap();
        let b = w
            .create_body(BodyDesc2d {
                linear_velocity: v0,
                ..BodyDesc2d::dynamic_at(Vec2::ZERO)
            })
            .unwrap();
        let mut jd = JointDesc2d::distance(a, b, Vec2::ZERO, Vec2::ZERO, 0.5);
        jd.kind = JointKind2d::Distance {
            local_anchor_a: Vec2::ZERO,
            local_anchor_b: Vec2::ZERO,
            length: 0.5,
            min_length: 0.0,
            max_length: 1.0,
        };
        w.create_joint(jd).unwrap();
        step_n(&mut w, steps);
        let pa = w.body_transform(a).unwrap().p;
        let pb = w.body_transform(b).unwrap().p;
        let (vb, _) = w.body_velocity(b).unwrap();
        ((pb - pa).length(), vb)
    };

    // Slow slack motion across all cardinal & diagonal directions must remain completely free.
    for v0 in [
        Vec2::new(-1.0, 0.0),
        Vec2::new(1.0, 0.0),
        Vec2::new(0.0, 1.0),
        Vec2::new(0.0, -1.0),
        Vec2::new(-0.6, 0.8),
    ] {
        let (dist, vb) = run_vel(v0, 10);
        assert!(
            (vb - v0).length() < 1.0e-5,
            "slack rope braked motion for v0={v0:?}: vb={vb:?}"
        );
        assert!(
            (dist - (10.0 * DT)).abs() < 1.0e-4,
            "unexpected travel for v0={v0:?}: dist={dist}"
        );
    }

    // Fast motion exceeding `max_length = 1.0` in a single step brakes symmetrically in all axes.
    let (d_neg_x, _) = run_vel(Vec2::new(-120.0, 0.0), 1);
    let (d_pos_x, _) = run_vel(Vec2::new(120.0, 0.0), 1);
    let (d_pos_y, _) = run_vel(Vec2::new(0.0, 120.0), 1);
    assert!(d_neg_x <= 1.02 && d_pos_x <= 1.02 && d_pos_y <= 1.02);
    assert!((d_neg_x - d_pos_x).abs() < 1.0e-4 && (d_neg_x - d_pos_y).abs() < 1.0e-4);

    // Passing through the origin from (+0.001, 0) with v = (-10, 0) must not bounce off r = 0.
    let mut w = World2d::try_with_config(Vec2::ZERO, SolverConfig::default()).unwrap();
    let a = w.create_body(BodyDesc2d::static_at(Vec2::ZERO)).unwrap();
    let b = w
        .create_body(BodyDesc2d {
            linear_velocity: Vec2::new(-10.0, 0.0),
            ..BodyDesc2d::dynamic_at(Vec2::new(0.001, 0.0))
        })
        .unwrap();
    let mut jd = JointDesc2d::distance(a, b, Vec2::ZERO, Vec2::ZERO, 0.5);
    jd.kind = JointKind2d::Distance {
        local_anchor_a: Vec2::ZERO,
        local_anchor_b: Vec2::ZERO,
        length: 0.5,
        min_length: 0.0,
        max_length: 1.0,
    };
    w.create_joint(jd).unwrap();
    w.step(DT).unwrap();
    let (vb, _) = w.body_velocity(b).unwrap();
    assert!(
        (vb.x - (-10.0)).abs() < 1.0e-5,
        "zero-min slack rope bounced body at r=0: vb={vb:?}"
    );
}

/// CD-06: `World2d::step(dt)` enforces the exact same `[1e-8, 1e3]` finite safe range as `World3d`.
#[test]
fn cd_06_step_dt_matches_3d_finite_safe_range() {
    let mut w = World2d::new();
    let b = w.create_body(BodyDesc2d::dynamic_at(Vec2::Y)).unwrap();
    w.attach_shape(b, circle_desc(0.5)).unwrap();
    let before = w.state_digest(DigestMode::ExactInternal).unwrap();

    for bad_dt in [0.0f32, -0.016, 1.0e-20, 1.0e-9, 1.0e6] {
        assert_eq!(
            w.step(bad_dt),
            Err(PhysicsError::InvalidParameter),
            "dt={bad_dt} must return InvalidParameter"
        );
    }
    for non_finite in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
        assert_eq!(
            w.step(non_finite),
            Err(PhysicsError::NonFinite),
            "dt={non_finite} must return NonFinite"
        );
    }
    assert_eq!(
        w.state_digest(DigestMode::ExactInternal).unwrap(),
        before,
        "rejected dt must leave world state untouched"
    );

    // Valid endpoints `1e-8` and `1e3` are accepted cleanly without NaNs.
    w.step(1.0e-8).unwrap();
    assert!(w.body_transform(b).unwrap().p.is_finite());
    w.step(1.0e3).unwrap();
    assert!(w.body_transform(b).unwrap().p.is_finite());
}

#[cfg(all(feature = "std", feature = "f64-world"))]
#[test]
fn hybrid_parked_branch_replay_matches_all_workers_and_widths() {
    let origin = DVec2::new(1e9, -1e9);
    let run = |simd_mode, workers| {
        let pool = ResidentThreadPool::new(workers);
        let mut w = World2dF64::try_with_origin(
            origin,
            Vec2::ZERO,
            SolverConfig {
                simd_mode,
                min_parallel_color_constraints: 1,
                sleep_time_threshold: 0.,
                ..Default::default()
            },
        )
        .unwrap();
        let mut ids = Vec::new();
        for i in 0..32 {
            let p = DVec2::new(origin.x + i as f64 + 0.000125, origin.y);
            let id = w
                .create_body_f64(p, BodyDesc2d::dynamic_at(Vec2::ZERO))
                .unwrap();
            w.attach_shape(id, circle_desc(0.5)).unwrap();
            ids.push(id);
        }
        w.step_with_scheduler(DT, &pool).unwrap();
        assert_eq!(w.stats().sleeping_dynamic_body_count, 32);
        let mut snapshot = baryx_2d::World2dF64Snapshot::default();
        let before = w.state_digest(DigestMode::ExactInternal).unwrap();
        w.capture_snapshot(&mut snapshot);
        let replay = |w: &mut World2dF64| {
            w.apply_impulse(ids[0], Vec2::X).unwrap();
            for _ in 0..3 {
                w.step_with_scheduler(DT, &pool).unwrap();
            }
            w.state_digest(DigestMode::ExactInternal).unwrap()
        };
        let expected = replay(&mut w);
        w.restore_snapshot(&snapshot).unwrap();
        assert_eq!(w.state_digest(DigestMode::ExactInternal).unwrap(), before);
        w.capture_snapshot(&mut snapshot);
        w.restore_snapshot(&snapshot).unwrap();
        assert_eq!(replay(&mut w), expected);
        expected
    };
    let expected = run(SimdMode::Scalar4, 1);
    for workers in 1..=16 {
        for mode in [
            SimdMode::Scalar4,
            SimdMode::Wide4,
            #[cfg(target_arch = "x86_64")]
            SimdMode::Avx2,
        ] {
            assert_eq!(
                run(mode, workers),
                expected,
                "{mode:?} at {workers} workers"
            );
        }
    }
}
