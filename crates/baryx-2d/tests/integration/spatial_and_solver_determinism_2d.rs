//! Comprehensive 2D integration regression tests covering every confirmed
//! 2D P0 and P1 finding from cross-engine audits M1–M5 plus SIMD/worker determinism.

use std::sync::atomic::{AtomicUsize, Ordering};

use baryx_2d::prelude::*;
#[cfg(feature = "std")]
use baryx_core::scheduler::ResidentThreadPool;
use baryx_foundation::hash::CanonicalHasher;

const DT: f32 = 1.0 / 60.0;

fn at(p: Vec2) -> Transform2 {
    Transform2 {
        p,
        q: Rot2::IDENTITY,
    }
}

fn box_desc(hx: f32, hy: f32) -> ShapeDesc2d {
    ShapeDesc2d::new(Shape2d::Box(Box2d::try_new(Vec2::new(hx, hy)).unwrap()))
}

fn circle_desc(r: f32) -> ShapeDesc2d {
    ShapeDesc2d::new(Shape2d::Circle(Circle2d::try_new(r).unwrap()))
}

fn step_n(w: &mut World2d, n: usize) {
    for _ in 0..n {
        w.step_with_scheduler(DT, &InlineScheduler).unwrap();
    }
}

/// M1-08: 5-box stack at `(100_000, 100_000)` matches origin stack with full precision.
#[test]
fn m1_08_large_coord_5_box_stack_matches_origin() {
    let run = |offset: Vec2| {
        let mut w = World2d::new();
        let floor = w
            .create_body(BodyDesc2d::static_at(offset + Vec2::new(0.0, -0.5)))
            .unwrap();
        w.attach_shape(floor, box_desc(10.0, 0.5)).unwrap();
        let mut boxes = Vec::new();
        for i in 0..5 {
            let b = w
                .create_body(BodyDesc2d::dynamic_at(
                    offset + Vec2::new(0.0, 0.5 + i as f32 * 1.0),
                ))
                .unwrap();
            w.attach_shape(b, box_desc(0.5, 0.5)).unwrap();
            boxes.push(b);
        }
        step_n(&mut w, 120);
        boxes
            .into_iter()
            .map(|b| w.body_transform(b).unwrap().p - offset)
            .collect::<Vec<_>>()
    };

    let at_origin = run(Vec2::ZERO);
    let at_far = run(Vec2::new(100_000.0, 100_000.0));
    for (p0, p1) in at_origin.iter().zip(at_far.iter()) {
        // At 100_000.0 in f32, 1 ULP = 0.0078125m; rebasing keeps the stack upright within ~1 ULP.
        assert!(
            (*p0 - *p1).length() < 0.01,
            "large-coord stack diverged: origin={p0:?} far={p1:?}"
        );
    }

    // And in World2dF64 at 100_000.0, sub-millimeter precision is preserved identically to origin.
    #[cfg(feature = "f64-world")]
    {
        let origin = DVec2::new(100_000.0, 100_000.0);
        let mut wf =
            World2dF64::try_with_origin(origin, Vec2::new(0.0, -9.81), SolverConfig::default())
                .unwrap();
        let floor = wf
            .create_body_f64(
                origin.offset(Vec2::new(0.0, -0.5)),
                BodyDesc2d::static_at(Vec2::ZERO),
            )
            .unwrap();
        wf.attach_shape(floor, box_desc(10.0, 0.5)).unwrap();
        let mut fboxes = Vec::new();
        for i in 0..5 {
            let b = wf
                .create_body_f64(
                    origin.offset(Vec2::new(0.0, 0.5 + i as f32)),
                    BodyDesc2d::dynamic_at(Vec2::ZERO),
                )
                .unwrap();
            wf.attach_shape(b, box_desc(0.5, 0.5)).unwrap();
            fboxes.push(b);
        }
        for _ in 0..120 {
            wf.step_with_scheduler(DT, &InlineScheduler).unwrap();
        }
        for (p0, &b) in at_origin.iter().zip(fboxes.iter()) {
            let pf = wf.body_transform_f64(b).unwrap().p.sub_to_f32(origin);
            assert!(
                (*p0 - pf).length() < 1.0e-4,
                "World2dF64 stack diverged: origin={p0:?} far={pf:?}"
            );
        }
    }
}

/// M2-01: Soft-spring (`hertz > 0`, `damping_ratio = 0`) Distance, Weld, and Revolute joints
/// retain `self.softness` during `Pass::Relax` instead of annihilating velocity every substep.
#[test]
fn m2_01_soft_spring_joints_oscillate_without_relax_velocity_annihilation() {
    // 1. Soft Distance spring (harmonic oscillator).
    {
        let mut w = World2d::try_with_config(Vec2::ZERO, SolverConfig::default()).unwrap();
        let anchor = w.create_body(BodyDesc2d::static_at(Vec2::ZERO)).unwrap();
        let bob = w
            .create_body(BodyDesc2d::dynamic_at(Vec2::new(2.0, 0.0)))
            .unwrap();
        w.attach_shape(bob, circle_desc(0.25)).unwrap();
        let mut desc = JointDesc2d::distance(anchor, bob, Vec2::ZERO, Vec2::ZERO, 1.0);
        desc.hertz = 2.0;
        desc.damping_ratio = 0.0;
        w.create_joint(desc).unwrap();

        let mut max_speed = 0.0f32;
        let mut crossed_rest = false;
        for _ in 0..45 {
            w.step_default(DT).unwrap();
            let (v, _) = w.body_velocity(bob).unwrap();
            let x = w.body_transform(bob).unwrap().p.x;
            max_speed = baryx_foundation::math::max_f32(max_speed, v.x.abs());
            if x < 0.85 {
                crossed_rest = true;
            }
        }
        assert!(
            max_speed > 5.0 && crossed_rest,
            "soft Distance spring velocity was damped away: max_speed={max_speed}, crossed={crossed_rest}"
        );
    }

    // 2. Soft Weld rotational spring.
    {
        let mut w = World2d::try_with_config(Vec2::ZERO, SolverConfig::default()).unwrap();
        let anchor = w.create_body(BodyDesc2d::static_at(Vec2::ZERO)).unwrap();
        let rotor = w
            .create_body(BodyDesc2d {
                rotation: Rot2::from_radians(0.8),
                ..BodyDesc2d::dynamic_at(Vec2::ZERO)
            })
            .unwrap();
        w.attach_shape(rotor, box_desc(0.5, 0.2)).unwrap();
        let mut desc = JointDesc2d::weld(anchor, rotor, Vec2::ZERO, Vec2::ZERO);
        desc.hertz = 2.0;
        desc.damping_ratio = 0.0;
        w.create_joint(desc).unwrap();

        let mut max_w = 0.0f32;
        let mut overshot = false;
        for _ in 0..45 {
            w.step_default(DT).unwrap();
            let (_, ang_v) = w.body_velocity(rotor).unwrap();
            let q = w.body_transform(rotor).unwrap().q;
            max_w = baryx_foundation::math::max_f32(max_w, ang_v.abs());
            if q.sin < -0.2 {
                overshot = true;
            }
        }
        assert!(
            max_w > 4.0 && overshot,
            "soft Weld angular spring lost velocity in Relax: max_w={max_w}, overshot={overshot}"
        );
    }

    // 3. Soft Revolute linear spring (displaced anchor).
    {
        let mut w = World2d::try_with_config(Vec2::ZERO, SolverConfig::default()).unwrap();
        let anchor = w.create_body(BodyDesc2d::static_at(Vec2::ZERO)).unwrap();
        let bob = w
            .create_body(BodyDesc2d::dynamic_at(Vec2::new(1.0, 0.0)))
            .unwrap();
        w.attach_shape(bob, circle_desc(0.25)).unwrap();
        let mut desc = JointDesc2d::revolute(anchor, bob, Vec2::ZERO, Vec2::ZERO);
        desc.hertz = 2.0;
        desc.damping_ratio = 0.0;
        w.create_joint(desc).unwrap();

        let mut overshot = false;
        for _ in 0..45 {
            w.step_default(DT).unwrap();
            if w.body_transform(bob).unwrap().p.x < -0.2 {
                overshot = true;
            }
        }
        assert!(
            overshot,
            "soft Revolute spring failed to oscillate past origin"
        );
    }
}

/// M2-08: Warm-start impulse scaling (`h_new / h_old`) keeps stacks calm across dt & extra_substeps changes.
#[test]
fn m2_08_variable_dt_and_extra_substeps_warm_start_scaling() {
    let mut w = World2d::new();
    let floor = w
        .create_body(BodyDesc2d::static_at(Vec2::new(0.0, -0.5)))
        .unwrap();
    w.attach_shape(floor, box_desc(10.0, 0.5)).unwrap();
    let mut stack = Vec::new();
    for i in 0..3 {
        let b = w
            .create_body(BodyDesc2d::dynamic_at(Vec2::new(0.0, 0.5 + i as f32)))
            .unwrap();
        w.attach_shape(b, box_desc(0.5, 0.5)).unwrap();
        stack.push(b);
    }
    step_n(&mut w, 40);

    // Cut dt in half and add extra_substeps -> h drops sharply; warm-start scaling avoids upward pop.
    let mut cfg = *w.config();
    cfg.extra_substeps = 8;
    w.set_config(cfg).unwrap();
    w.step_default(1.0 / 120.0).unwrap();
    for &b in &stack {
        let (v, _) = w.body_velocity(b).unwrap();
        assert!(
            v.y.abs() < 0.05,
            "unexpected vertical pop on substep shrink: {v:?}"
        );
    }

    // Verify binary roundtrip preserves `prev_substep_h` deterministically.
    let mut bytes = Vec::new();
    w.encode_binary_state(&mut bytes).unwrap();
    let mut restored = World2d::new();
    restored.decode_binary_state(&bytes).unwrap();
    w.step_default(1.0 / 30.0).unwrap();
    restored.step_default(1.0 / 30.0).unwrap();
    assert_eq!(
        w.canonical_digest(DigestMode::ExactInternal).unwrap(),
        restored
            .canonical_digest(DigestMode::ExactInternal)
            .unwrap()
    );
}

/// M2-10: Extreme squeeze impulse (`1e9 N*s`) is cleanly velocity-clamped without quarantining.
#[test]
fn m2_10_extreme_squeeze_impulse_clamped_without_quarantine() {
    let mut w = World2d::try_with_config(Vec2::ZERO, SolverConfig::default()).unwrap();
    let b = w.create_body(BodyDesc2d::dynamic_at(Vec2::ZERO)).unwrap();
    w.attach_shape(b, box_desc(0.5, 0.5)).unwrap();
    w.apply_impulse(b, Vec2::new(1.0e9, 0.5e9)).unwrap();
    w.apply_angular_impulse(b, 1.0e7).unwrap();
    w.step_default(DT).unwrap();

    assert!(w.events().quarantined.is_empty());
    let (v, ang) = w.body_velocity(b).unwrap();
    let tf = w.body_transform(b).unwrap();
    assert!(
        v.length() <= 400.0 + 1.0e-3,
        "linear speed unclamped: {v:?}"
    );
    let max_w = std::f32::consts::FRAC_PI_4 / DT;
    assert!(
        ang.abs() <= max_w + 1.0e-2,
        "angular speed unclamped: {ang}"
    );
    assert!((tf.q.cos * tf.q.cos + tf.q.sin * tf.q.sin - 1.0).abs() < 1.0e-4);
}

/// M2-13: 2D Revolute rejects out-of-domain limits (> pi) and supports branch-cut straddling.
#[test]
fn m2_13_revolute_pi_validation_and_branch_cut_straddling() {
    let mut w = World2d::try_with_config(Vec2::ZERO, SolverConfig::default()).unwrap();
    let a = w.create_body(BodyDesc2d::static_at(Vec2::ZERO)).unwrap();
    let b = w
        .create_body(BodyDesc2d {
            rotation: Rot2::from_radians(3.0),
            ..BodyDesc2d::dynamic_at(Vec2::ZERO)
        })
        .unwrap();
    w.attach_shape(b, box_desc(0.5, 0.2)).unwrap();

    // Out-of-domain limits (> pi) and inverted limits (l > u) must be rejected.
    for (l, u) in [(2.0, 4.0), (-4.0, 0.0), (1.0, -1.0)] {
        let bad = JointDesc2d {
            break_force: None,
            break_torque: None,
            break_impulse: None,
            limit_spring: None,
            body_a: a,
            body_b: b,
            kind: JointKind2d::Revolute {
                local_anchor_a: Vec2::ZERO,
                local_anchor_b: Vec2::ZERO,
                reference_angle: 0.0,
                enable_limit: true,
                lower_angle: l,
                upper_angle: u,
                enable_motor: false,
                motor_speed: 0.0,
                max_motor_torque: 0.0,
            },
            ..JointDesc2d::revolute(a, b, Vec2::ZERO, Vec2::ZERO)
        };
        assert_eq!(w.create_joint(bad), Err(PhysicsError::InvalidParameter));
    }

    // Valid near-pi range `[2.5, 3.05]`: body stays cleanly bounded without ±pi branch-cut snap.
    let near_pi = JointDesc2d {
        break_force: None,
        break_torque: None,
        break_impulse: None,
        limit_spring: None,
        body_a: a,
        body_b: b,
        kind: JointKind2d::Revolute {
            local_anchor_a: Vec2::ZERO,
            local_anchor_b: Vec2::ZERO,
            reference_angle: 0.0,
            enable_limit: true,
            lower_angle: 2.5,
            upper_angle: 3.05,
            enable_motor: false,
            motor_speed: 0.0,
            max_motor_torque: 0.0,
        },
        ..JointDesc2d::revolute(a, b, Vec2::ZERO, Vec2::ZERO)
    };
    w.create_joint(near_pi).unwrap();
    w.set_body_velocity(b, Vec2::ZERO, 2.0).unwrap();
    step_n(&mut w, 60);
    let q = w.body_transform(b).unwrap().q;
    let angle = baryx_foundation::math::atan2(q.sin, q.cos);
    assert!(
        (2.45..=3.10).contains(&angle),
        "body escaped near-pi limit [2.5, 3.05]: angle={angle}"
    );
}

/// M3-P0-4: Disabling or converting a stationary Kinematic body jointed to a sleeping Dynamic
/// body always wakes the Dynamic partner.
#[test]
fn m3_p0_4_kinematic_disable_and_type_change_wake_jointed_dynamic() {
    for convert_to_dynamic in [false, true] {
        let mut w = World2d::new();
        let k = w
            .create_body(BodyDesc2d::kinematic_at(Vec2::new(0.0, 5.0)))
            .unwrap();
        let d = w
            .create_body(BodyDesc2d::dynamic_at(Vec2::new(0.0, 5.0)))
            .unwrap();
        w.attach_shape(d, box_desc(0.5, 0.5)).unwrap();
        w.create_joint(JointDesc2d::revolute(k, d, Vec2::ZERO, Vec2::ZERO))
            .unwrap();
        step_n(&mut w, 90);
        assert_eq!(w.is_body_awake(d), Some(false), "dynamic body should sleep");

        let y0 = w.body_transform(d).unwrap().p.y;
        if convert_to_dynamic {
            w.attach_shape(k, box_desc(0.5, 0.5)).unwrap();
            w.set_body_type(k, BodyType::Dynamic).unwrap();
        } else {
            w.set_body_enabled(k, false).unwrap();
        }
        step_n(&mut w, 15);
        assert_eq!(w.is_body_awake(d), Some(true));
        let y1 = w.body_transform(d).unwrap().p.y;
        assert!(
            y1 < y0 - 0.1,
            "convert={convert_to_dynamic}: jointed dynamic stayed frozen (y0={y0}, y1={y1})"
        );
    }
}

/// M3-P0-5 & M3-P2-5: Disabling or converting to Static retires contacts & sensors immediately,
/// emitting `End` and `Exit` even if an unrelated `set_body_sleeping` runs before `step()`,
/// and rejects converting a one-way body to Dynamic.
#[test]
fn m3_p0_5_disable_and_static_conversion_emit_contact_end_and_sensor_exit() {
    for make_static in [false, true] {
        let mut w = World2d::new();
        let floor = w
            .create_body(BodyDesc2d::static_at(Vec2::new(0.0, -0.5)))
            .unwrap();
        w.attach_shape(floor, box_desc(5.0, 0.5)).unwrap();

        let sensor_body = w
            .create_body(BodyDesc2d::static_at(Vec2::new(0.0, 0.5)))
            .unwrap();
        let mut s_desc = box_desc(1.0, 1.0);
        s_desc.is_sensor = true;
        let sensor_shape = w.attach_shape(sensor_body, s_desc).unwrap();

        let a = w
            .create_body(BodyDesc2d::dynamic_at(Vec2::new(0.0, 0.49)))
            .unwrap();
        let a_shape = w.attach_shape(a, box_desc(0.5, 0.5)).unwrap();

        let unrelated = w
            .create_body(BodyDesc2d::dynamic_at(Vec2::new(20.0, 0.49)))
            .unwrap();
        w.attach_shape(unrelated, box_desc(0.5, 0.5)).unwrap();

        w.step_default(DT).unwrap();
        assert!(
            w.events()
                .contacts
                .iter()
                .any(|e| e.kind == ContactEventKind::Begin)
        );
        assert!(w.events().sensors.iter().any(|e| e.entered));

        if make_static {
            w.set_body_type(a, BodyType::Static).unwrap();
        } else {
            w.set_body_enabled(a, false).unwrap();
        }
        // Trigger `park_contacts` via an unrelated body sleep before the next step.
        w.set_body_sleeping(unrelated, true).unwrap();
        w.step_default(DT).unwrap();

        assert!(
            w.events()
                .contacts
                .iter()
                .any(|e| e.kind == ContactEventKind::End
                    && (e.shape_a == a_shape || e.shape_b == a_shape)),
            "make_static={make_static}: missing ContactEventKind::End"
        );
        assert!(
            w.events().sensors.iter().any(|e| !e.entered
                && e.sensor_shape == sensor_shape
                && e.visitor_shape == a_shape),
            "make_static={make_static}: missing SensorEvent exit"
        );
    }

    // M3-P2-5: One-way body cannot be converted to Dynamic.
    let mut w = World2d::new();
    let plat = w.create_body(BodyDesc2d::static_at(Vec2::ZERO)).unwrap();
    let s = w.attach_shape(plat, box_desc(2.0, 0.2)).unwrap();
    w.set_one_way_surface(
        s,
        Some(OneWaySurface2d {
            normal: Vec2::Y,
            tolerance: 0.05,
        }),
    )
    .unwrap();
    assert_eq!(
        w.set_body_type(plat, BodyType::Dynamic),
        Err(PhysicsError::InvalidParameter)
    );
}

/// M3-P0-6: `attach_shape` wakes an auto-slept dynamic body (tipping counterweight),
/// while an unstepped `start_asleep` body stays asleep during initial setup.
#[test]
fn m3_p0_6_attach_shape_wakes_auto_slept_dynamic_body() {
    let mut w = World2d::new();
    // Narrow pedestal so an offset counterweight will tip the box over.
    let pedestal = w
        .create_body(BodyDesc2d::static_at(Vec2::new(0.0, -0.5)))
        .unwrap();
    w.attach_shape(pedestal, box_desc(0.25, 0.5)).unwrap();

    // Unstepped `start_asleep` body must stay asleep on initial attach_shape.
    let init_asleep = w
        .create_body(BodyDesc2d {
            start_asleep: true,
            ..BodyDesc2d::dynamic_at(Vec2::new(10.0, 5.0))
        })
        .unwrap();
    w.attach_shape(init_asleep, box_desc(0.5, 0.5)).unwrap();
    assert_eq!(w.is_body_awake(init_asleep), Some(false));

    let b = w
        .create_body(BodyDesc2d::dynamic_at(Vec2::new(0.0, 0.5)))
        .unwrap();
    w.attach_shape(b, box_desc(0.5, 0.5)).unwrap();
    step_n(&mut w, 120);
    assert_eq!(w.is_body_awake(b), Some(false));

    // Attach heavy offset counterweight on the right overhang -> must wake & tip clockwise!
    let mut weight = box_desc(0.25, 0.25);
    weight.local_transform.p = Vec2::new(1.5, 0.0);
    weight.density = 20.0;
    w.attach_shape(b, weight).unwrap();
    assert_eq!(w.is_body_awake(b), Some(true));
    step_n(&mut w, 60);
    let tf = w.body_transform(b).unwrap();
    assert!(
        tf.q.sin < -0.3 || tf.p.y < 0.0,
        "counterweight did not tip auto-slept box: tf={tf:?}"
    );
}

/// M3-P1-4: Sleep threshold accounts for `delta_pos` push-out and `max_extent * |ang_vel|`.
#[test]
fn m3_p1_4_sleep_respects_delta_pos_and_rotational_max_extent() {
    // 1. Deeply penetrating box with `sleep_time_threshold = 0.0` must stay awake while pushing out.
    let mut w = World2d::try_with_config(
        Vec2::new(0.0, -9.81),
        SolverConfig {
            sleep_time_threshold: 0.0,
            ..Default::default()
        },
    )
    .unwrap();
    let floor = w
        .create_body(BodyDesc2d::static_at(Vec2::new(0.0, -0.5)))
        .unwrap();
    w.attach_shape(floor, box_desc(10.0, 0.5)).unwrap();
    let deep = w
        .create_body(BodyDesc2d::dynamic_at(Vec2::new(0.0, 0.35)))
        .unwrap();
    w.attach_shape(deep, box_desc(0.5, 0.5)).unwrap();
    w.step_default(DT).unwrap();
    assert_eq!(
        w.is_body_awake(deep),
        Some(true),
        "deeply penetrating body fell asleep mid-pushout"
    );

    // 2. 10m beam rotating at 0.04 rad/s (<= sleep_angular_threshold = 0.05, but tip speed 0.20 > 0.05).
    let mut w2 = World2d::try_with_config(Vec2::ZERO, SolverConfig::default()).unwrap();
    let beam = w2
        .create_body(BodyDesc2d {
            angular_velocity: 0.04,
            ..BodyDesc2d::dynamic_at(Vec2::ZERO)
        })
        .unwrap();
    w2.attach_shape(beam, box_desc(5.0, 0.1)).unwrap();
    step_n(&mut w2, 60);
    assert_eq!(
        w2.is_body_awake(beam),
        Some(true),
        "10m beam with 0.20 m/s tip speed prematurely slept"
    );
}

/// M3-P1-6: Soft `reconcile_body_state` (`preserve_sleep: true`) wakes sleeper on sensor exit
/// or new wall overlap.
#[test]
fn m3_p1_6_soft_reconcile_wakes_sleeper_on_sensor_exit_and_wall_overlap() {
    let policy = ReconcilePolicy::default();

    // 1. Sensor exit via soft reconcile.
    {
        let mut w = World2d::try_with_config(Vec2::ZERO, SolverConfig::default()).unwrap();
        let sb = w.create_body(BodyDesc2d::static_at(Vec2::ZERO)).unwrap();
        let mut sd = box_desc(0.5, 0.5);
        sd.is_sensor = true;
        w.attach_shape(sb, sd).unwrap();

        let b = w
            .create_body(BodyDesc2d::dynamic_at(Vec2::new(0.99, 0.0)))
            .unwrap();
        w.attach_shape(b, box_desc(0.5, 0.5)).unwrap();
        w.step_default(DT).unwrap();
        assert!(w.events().sensors.iter().any(|e| e.entered));

        w.set_body_sleeping(b, true).unwrap();
        let out = w
            .reconcile_body_state(b, at(Vec2::new(1.02, 0.0)), Vec2::ZERO, 0.0, policy)
            .unwrap();
        assert_eq!(out, ReconcileOutcome::SoftReconciled);
        assert_eq!(w.is_body_awake(b), Some(true));
        w.step_default(DT).unwrap();
        assert!(w.events().sensors.iter().any(|e| !e.entered));
    }

    // 2. New wall overlap via soft reconcile.
    {
        let mut w = World2d::try_with_config(Vec2::ZERO, SolverConfig::default()).unwrap();
        let wall = w.create_body(BodyDesc2d::static_at(Vec2::ZERO)).unwrap();
        w.attach_shape(wall, box_desc(0.5, 0.5)).unwrap();

        let b = w
            .create_body(BodyDesc2d::dynamic_at(Vec2::new(1.01, 0.0)))
            .unwrap();
        w.attach_shape(b, box_desc(0.5, 0.5)).unwrap();
        w.step_default(DT).unwrap();
        w.set_body_sleeping(b, true).unwrap();
        let out = w
            .reconcile_body_state(b, at(Vec2::new(0.98, 0.0)), Vec2::ZERO, 0.0, policy)
            .unwrap();
        assert_eq!(out, ReconcileOutcome::SoftReconciled);
        assert_eq!(w.is_body_awake(b), Some(true));
    }
}

/// M3-P1-7: Wake-retry loop completes under `step_with_hooks` with single-call hook cache
/// and ZERO hook invocations on distant sleeping contacts.
#[test]
fn m3_p1_7_hooks_wake_retry_completes_and_skips_sleeping_contacts() {
    struct CountingHooks {
        calls: AtomicUsize,
        sleeper_body: BodyId,
        sleeper_hits: AtomicUsize,
    }
    impl PhysicsHooks2d for CountingHooks {
        fn modify_solver_contacts(&self, pair: ContactContext2d, _out: &mut SolverContact2d) {
            self.calls.fetch_add(1, Ordering::Relaxed);
            if pair.a.1 == self.sleeper_body || pair.b.1 == self.sleeper_body {
                self.sleeper_hits.fetch_add(1, Ordering::Relaxed);
            }
        }
    }

    let mut w = World2d::try_with_config(Vec2::ZERO, SolverConfig::default()).unwrap();
    // Distant sleeping pair (static + sleeping dynamic).
    let far_floor = w
        .create_body(BodyDesc2d::static_at(Vec2::new(100.0, -0.5)))
        .unwrap();
    w.attach_shape(far_floor, box_desc(2.0, 0.5)).unwrap();
    let far_sleeper = w
        .create_body(BodyDesc2d::dynamic_at(Vec2::new(100.0, 0.49)))
        .unwrap();
    w.attach_shape(far_sleeper, box_desc(0.5, 0.5)).unwrap();

    // Two touching sleeping boxes in *distinct* sleeping rings (start_asleep) so waking `s1`
    // must trigger a wake-retry pass to discover and wake `s2` on the exact same tick!
    let s1 = w
        .create_body(BodyDesc2d {
            start_asleep: true,
            ..BodyDesc2d::dynamic_at(Vec2::new(1.0, 0.0))
        })
        .unwrap();
    w.attach_shape(s1, box_desc(0.5, 0.5)).unwrap();
    let s2 = w
        .create_body(BodyDesc2d {
            start_asleep: true,
            ..BodyDesc2d::dynamic_at(Vec2::new(2.002, 0.0))
        })
        .unwrap();
    w.attach_shape(s2, box_desc(0.5, 0.5)).unwrap();
    step_n(&mut w, 60);
    assert_eq!(w.is_body_awake(far_sleeper), Some(false));
    assert_eq!(w.is_body_awake(s1), Some(false));
    assert_eq!(w.is_body_awake(s2), Some(false));

    // Awake ball striking `s1` (which is touching/adjacent to `s2`).
    let ball = w
        .create_body(BodyDesc2d {
            linear_velocity: Vec2::new(10.0, 0.0),
            ..BodyDesc2d::dynamic_at(Vec2::new(-0.01, 0.0))
        })
        .unwrap();
    w.attach_shape(ball, box_desc(0.5, 0.5)).unwrap();

    let hooks = CountingHooks {
        calls: AtomicUsize::new(0),
        sleeper_body: far_sleeper,
        sleeper_hits: AtomicUsize::new(0),
    };
    w.step_with_hooks(DT, &InlineScheduler, &hooks).unwrap();
    assert_eq!(w.is_body_awake(s1), Some(true));
    assert_eq!(w.is_body_awake(s2), Some(true));
    assert_eq!(
        hooks.sleeper_hits.load(Ordering::Relaxed),
        0,
        "hooks must NOT scan distant sleeping contacts"
    );
    assert_eq!(w.is_body_awake(far_sleeper), Some(false));
}

/// M3-P1-8: `remove_custom_constraint` wakes sleeping bodies, and `JointKind2d::Motor` prevents sleep.
#[test]
fn m3_p1_8_remove_custom_constraint_wakes_and_motor_prevents_sleep() {
    #[derive(Clone)]
    struct DummyConstraint(Vec<BodyId>);
    impl UserConstraint2d for DummyConstraint {
        fn prevents_sleep(&self) -> bool {
            false
        }
        fn jacobian(&self, _: usize, _: BodyId) -> (Vec2, f32) {
            (Vec2::X, 0.)
        }
        fn encode_deterministic(&self, _: &mut CanonicalHasher) -> Result<(), PhysicsError> {
            Ok(())
        }
    }
    impl UserConstraint for DummyConstraint {
        fn bodies(&self) -> &[BodyId] {
            &self.0
        }
    }

    // 1. remove_custom_constraint wakes sleeping body.
    {
        let mut w = World2d::new();
        let b = w
            .create_body(BodyDesc2d::dynamic_at(Vec2::new(0.0, 5.0)))
            .unwrap();
        w.attach_shape(b, box_desc(0.5, 0.5)).unwrap();
        let key = w.add_custom_constraint(DummyConstraint(vec![b])).unwrap();
        w.set_body_sleeping(b, true).unwrap();
        assert_eq!(w.is_body_awake(b), Some(false));
        w.remove_custom_constraint(key).unwrap();
        assert_eq!(w.is_body_awake(b), Some(true));
        step_n(&mut w, 10);
        assert!(w.body_transform(b).unwrap().p.y < 4.9);
    }

    // 2. Weak `JointKind2d::Motor` with offset target keeps island awake until target reached.
    {
        let mut w = World2d::try_with_config(Vec2::ZERO, SolverConfig::default()).unwrap();
        let a = w.create_body(BodyDesc2d::static_at(Vec2::ZERO)).unwrap();
        let b = w.create_body(BodyDesc2d::dynamic_at(Vec2::ZERO)).unwrap();
        w.attach_shape(b, box_desc(0.5, 0.5)).unwrap();
        let motor = JointDesc2d {
            break_force: None,
            break_torque: None,
            break_impulse: None,
            limit_spring: None,
            body_a: a,
            body_b: b,
            kind: JointKind2d::Motor {
                linear_offset: Vec2::new(1.0, 0.0),
                angular_offset: 0.0,
                max_force: 0.02,
                max_torque: 0.0,
                correction_factor: 0.2,
            },
            hertz: 0.0,
            damping_ratio: 0.0,
            collide_connected: false,
            user_data: 0,
        };
        w.create_joint(motor).unwrap();
        step_n(&mut w, 60);
        assert_eq!(
            w.is_body_awake(b),
            Some(true),
            "active Motor joint with remaining error must prevent sleep"
        );
    }
}

/// M3-P1-9: `replace_shape`, `detach_shape`, and `set_one_way_surface` wake only local sleepers.
#[test]
fn m3_p1_9_fixture_edits_wake_locally_without_waking_distant_sleepers() {
    let mut w = World2d::new();
    let floor = w
        .create_body(BodyDesc2d::static_at(Vec2::new(0.0, -0.5)))
        .unwrap();
    let s_near = w.attach_shape(floor, box_desc(2.0, 0.5)).unwrap();
    let mut far_floor_desc = box_desc(2.0, 0.5);
    far_floor_desc.local_transform.p = Vec2::new(50.0, 0.0);
    w.attach_shape(floor, far_floor_desc).unwrap();

    let near_box = w
        .create_body(BodyDesc2d::dynamic_at(Vec2::new(0.0, 0.5)))
        .unwrap();
    w.attach_shape(near_box, box_desc(0.5, 0.5)).unwrap();
    let far_box = w
        .create_body(BodyDesc2d::dynamic_at(Vec2::new(50.0, 0.5)))
        .unwrap();
    w.attach_shape(far_box, box_desc(0.5, 0.5)).unwrap();

    step_n(&mut w, 120);
    assert_eq!(w.is_body_awake(near_box), Some(false));
    assert_eq!(w.is_body_awake(far_box), Some(false));

    w.set_one_way_surface(
        s_near,
        Some(OneWaySurface2d {
            normal: Vec2::Y,
            tolerance: 0.05,
        }),
    )
    .unwrap();
    assert_eq!(w.is_body_awake(near_box), Some(true));
    assert_eq!(w.is_body_awake(far_box), Some(false));

    step_n(&mut w, 120);
    assert_eq!(w.is_body_awake(near_box), Some(false));
    assert_eq!(w.is_body_awake(far_box), Some(false));

    w.replace_shape(s_near, box_desc(2.1, 0.5)).unwrap();
    assert_eq!(w.is_body_awake(near_box), Some(true));
    assert_eq!(w.is_body_awake(far_box), Some(false));

    step_n(&mut w, 120);
    w.detach_shape(s_near).unwrap();
    assert_eq!(w.is_body_awake(near_box), Some(true));
    assert_eq!(w.is_body_awake(far_box), Some(false));
}

/// M4-P0-2 & M3-P2-3: Fast bullet emits Enter+Exit through thin sensor, suppressed if blocked by
/// solid wall in front; sensor-vs-sensor emits one canonical event.
#[test]
fn m4_p0_2_bullet_continuous_sensor_ccd_and_wall_occlusion() {
    // 1. Standalone thin sensor at x = 2.0, bullet travels x = 0 -> x = 5 in one tick.
    {
        let mut w = World2d::try_with_config(Vec2::ZERO, SolverConfig::default()).unwrap();
        let sb = w
            .create_body(BodyDesc2d::static_at(Vec2::new(2.0, 0.0)))
            .unwrap();
        let mut sd = box_desc(0.025, 2.0);
        sd.is_sensor = true;
        let sens = w.attach_shape(sb, sd).unwrap();

        let bullet = w
            .create_body(BodyDesc2d {
                is_bullet: true,
                linear_velocity: Vec2::new(300.0, 0.0),
                ..BodyDesc2d::dynamic_at(Vec2::ZERO)
            })
            .unwrap();
        let bs = w.attach_shape(bullet, circle_desc(0.05)).unwrap();

        w.step_default(DT).unwrap();
        let entered = w
            .events()
            .sensors
            .iter()
            .filter(|e| e.sensor_shape == sens && e.visitor_shape == bs && e.entered)
            .count();
        let exited = w
            .events()
            .sensors
            .iter()
            .filter(|e| e.sensor_shape == sens && e.visitor_shape == bs && !e.entered)
            .count();
        assert_eq!(entered, 1, "expected continuous sensor Enter");
        assert_eq!(exited, 1, "expected continuous sensor Exit");
    }

    // 2. Solid wall at x = 1.0 in front of thin sensor at x = 2.0 -> sensor must NOT fire.
    {
        let mut w = World2d::try_with_config(Vec2::ZERO, SolverConfig::default()).unwrap();
        let wall = w
            .create_body(BodyDesc2d::static_at(Vec2::new(1.0, 0.0)))
            .unwrap();
        w.attach_shape(wall, box_desc(0.05, 2.0)).unwrap();

        let sb = w
            .create_body(BodyDesc2d::static_at(Vec2::new(2.0, 0.0)))
            .unwrap();
        let mut sd = box_desc(0.025, 2.0);
        sd.is_sensor = true;
        w.attach_shape(sb, sd).unwrap();

        let bullet = w
            .create_body(BodyDesc2d {
                is_bullet: true,
                linear_velocity: Vec2::new(300.0, 0.0),
                ..BodyDesc2d::dynamic_at(Vec2::ZERO)
            })
            .unwrap();
        w.attach_shape(bullet, circle_desc(0.05)).unwrap();

        w.step_default(DT).unwrap();
        assert!(
            w.events().sensors.is_empty(),
            "sensor behind blocking wall must not fire"
        );
        assert!(w.body_transform(bullet).unwrap().p.x < 1.0);
    }

    // 3. P1-8: Sensor-vs-sensor overlap has one canonical direction.
    {
        let mut w = World2d::try_with_config(Vec2::ZERO, SolverConfig::default()).unwrap();
        let a = w.create_body(BodyDesc2d::static_at(Vec2::ZERO)).unwrap();
        let mut sa = box_desc(1.0, 1.0);
        sa.is_sensor = true;
        w.attach_shape(a, sa).unwrap();

        let b = w.create_body(BodyDesc2d::dynamic_at(Vec2::ZERO)).unwrap();
        let mut sb = box_desc(0.5, 0.5);
        sb.is_sensor = true;
        w.attach_shape(b, sb).unwrap();

        w.step_default(DT).unwrap();
        assert_eq!(w.events().sensors.len(), 1);
        let event = &w.events().sensors[0];
        assert!(event.entered);
        assert_eq!((event.sensor_body, event.visitor_body), (a, b));
    }
}

/// M4-P0-4 & M4-P1-3: Non-bullet slender spinning plank triggers fast-static CCD via rotational
/// tip travel and stops cleanly without tunneling through thin walls or finite floors.
#[test]
fn m4_p0_4_non_bullet_spinning_plank_static_ccd() {
    let mut w = World2d::try_with_config(Vec2::ZERO, SolverConfig::default()).unwrap();
    // Thin static wall positioned so the plank tip sweeps straight across it during 1 step.
    let wall = w
        .create_body(BodyDesc2d::static_at(Vec2::new(1.8, 0.4)))
        .unwrap();
    w.attach_shape(wall, box_desc(0.04, 0.25)).unwrap();

    // Non-bullet 4m x 0.06m plank with zero COM velocity and angular speed = 25 rad/s (clamped ~47 rad/s).
    let plank = w
        .create_body(BodyDesc2d {
            is_bullet: false,
            angular_velocity: 25.0,
            ..BodyDesc2d::dynamic_at(Vec2::ZERO)
        })
        .unwrap();
    w.attach_shape(plank, box_desc(2.0, 0.03)).unwrap();

    w.step_default(DT).unwrap();
    let q = w.body_transform(plank).unwrap().q;
    let angle = baryx_foundation::math::atan2(q.sin, q.cos);
    // Wall bottom is at y = 0.15 at x = 1.8 -> angle ~ atan2(0.15, 1.8) ~ 0.083 rad.
    // Without rotational CCD, plank sweeps to angle ~ 0.41 rad (completely past the wall top y=0.65!).
    assert!(
        angle < 0.20,
        "non-bullet spinning plank tunneled past thin wall: angle={angle}"
    );
}

/// M4-P1-1: Kinematic crusher pressing dynamic boxes against a static wall never pushes boxes
/// through the static wall, even when a fast bullet exists elsewhere in the world.
#[test]
fn m4_p1_1_static_wall_crusher_containment_and_distant_bullet() {
    let mut w = World2d::try_with_config(Vec2::ZERO, SolverConfig::default()).unwrap();
    let wall = w
        .create_body(BodyDesc2d::static_at(Vec2::new(2.0, 0.0)))
        .unwrap();
    w.attach_shape(wall, box_desc(0.25, 4.0)).unwrap();

    let piston = w
        .create_body(BodyDesc2d::kinematic_at(Vec2::new(-1.5, 0.0)))
        .unwrap();
    w.attach_shape(piston, box_desc(0.25, 4.0)).unwrap();

    let mut boxes = Vec::new();
    for i in 0..2 {
        let b = w
            .create_body(BodyDesc2d::dynamic_at(Vec2::new(
                -0.6 + i as f32 * 0.9,
                0.0,
            )))
            .unwrap();
        w.attach_shape(b, box_desc(0.4, 0.4)).unwrap();
        boxes.push(b);
    }

    // Unrelated distant fast bullet that previously bloated `limit_carried_pairs` globally.
    let bullet = w
        .create_body(BodyDesc2d {
            is_bullet: true,
            linear_velocity: Vec2::new(350.0, 0.0),
            ..BodyDesc2d::dynamic_at(Vec2::new(500.0, 500.0))
        })
        .unwrap();
    w.attach_shape(bullet, circle_desc(0.1)).unwrap();

    // Push piston from x = -1.5 to x = -0.10 (right face at +0.15, leaving a 1.60m exact cavity
    // against static wall left face at +1.75 for the two 0.80m boxes).
    for step in 1..=14 {
        let target_x = -1.5 + step as f32 * 0.10;
        w.set_kinematic_target(piston, Vec2::new(target_x, 0.0), Rot2::IDENTITY)
            .unwrap();
        w.step_default(DT).unwrap();
    }

    for (idx, &b) in boxes.iter().enumerate() {
        let x = w.body_transform(b).unwrap().p.x;
        // Static wall left face is at x = 1.75; box half-width = 0.4 -> center must stay <= 1.35 (+slop).
        assert!(x < 1.40, "box {idx} was crushed through static wall: x={x}");
    }
}

/// M4-P1-7: Tiny-direction rays in `World2d::cast_ray` never collapse or falsely prune.
#[test]
fn m4_p1_7_world_raycast_tiny_directions() {
    let mut w = World2d::new();
    let b = w
        .create_body(BodyDesc2d::static_at(Vec2::new(10.0, 0.0)))
        .unwrap();
    w.attach_shape(b, box_desc(0.5, 0.5)).unwrap();
    w.sync_queries().unwrap();

    let hit = w
        .cast_ray(
            Ray2d {
                origin: Vec2::ZERO,
                dir: Vec2::new(1.0e-12, 0.0),
                max_t: 1.0e14,
            },
            QueryFilter2d::ALL,
        )
        .expect("tiny-direction world ray must hit");
    assert_eq!(hit.body_id, b);
    assert!((hit.t - 9.5e12).abs() / 9.5e12 < 1.0e-4);
}

/// M5-P1-4 & M5-P1-6: 2D tilemap `World2d::sweep` eliminates internal-edge snags while preserving
/// real step-ups, plus `extra_convex_radius` and `BackFaceMode2d::IgnoreBackFaces`.
#[test]
fn m5_p1_4_tilemap_sweep_zero_snag_and_options() {
    let mut w = World2d::new();
    for i in 0..20 {
        let tile = w
            .create_body(BodyDesc2d::static_at(Vec2::new(i as f32, -0.5)))
            .unwrap();
        w.attach_shape(tile, box_desc(0.5, 0.5)).unwrap();
    }
    w.sync_queries().unwrap();

    let cap = Shape2d::Capsule(
        Capsule2d::try_from_segment(Vec2::new(0.0, 0.25), Vec2::new(0.0, 0.75), 0.25).unwrap(),
    );
    let bx = Shape2d::Box(Box2d::try_new(Vec2::new(0.25, 0.5)).unwrap());
    let delta = Vec2::new(15.0, 0.0);

    // Capsule slightly grazed into floor (-1e-4) sliding across 15 tile seams -> ZERO snags!
    let cap_hit = w
        .cast_shape_with_collector(
            &cap,
            at(Vec2::new(0.0, -1.0e-4)),
            delta,
            QueryFilter2d::ALL,
            |h| h.contact_normal.dot(delta) < -1.0e-5,
        )
        .unwrap();
    assert!(
        cap_hit.is_none(),
        "capsule snagged on coplanar tilemap internal edge: {cap_hit:?}"
    );

    // Box slightly grazed into floor (-1e-4) sliding across 15 tile seams -> ZERO snags!
    let box_hit = w
        .cast_shape_with_collector(
            &bx,
            at(Vec2::new(0.0, 0.5 - 1.0e-4)),
            delta,
            QueryFilter2d::ALL,
            |h| h.contact_normal.dot(delta) < -1.0e-5,
        )
        .unwrap();
    assert!(
        box_hit.is_none(),
        "box snagged on coplanar tilemap internal edge: {box_hit:?}"
    );

    // A genuine +0.2m step-up at x = 10.0 MUST still block!
    let step_up = w
        .create_body(BodyDesc2d::static_at(Vec2::new(10.0, -0.3)))
        .unwrap();
    w.attach_shape(step_up, box_desc(0.5, 0.5)).unwrap();
    w.sync_queries().unwrap();
    let step_hit = w
        .cast_shape_with_collector(
            &cap,
            at(Vec2::new(0.0, -1.0e-4)),
            delta,
            QueryFilter2d::ALL,
            |h| h.contact_normal.dot(delta) < -1.0e-5,
        )
        .unwrap()
        .expect("real +0.2m step-up must still be detected");
    assert_eq!(step_hit.body, step_up);

    // BackFaceMode2d::IgnoreBackFaces & extra_convex_radius.
    let mut w2 = World2d::new();
    let seg_body = w2.create_body(BodyDesc2d::static_at(Vec2::ZERO)).unwrap();
    w2.attach_shape(
        seg_body,
        ShapeDesc2d::new(Shape2d::Segment(
            Segment2d::try_new(Vec2::new(0.0, -1.0), Vec2::new(0.0, 1.0)).unwrap(),
        )),
    )
    .unwrap();
    w2.sync_queries().unwrap();
    let probe = Shape2d::Circle(Circle2d::try_new(0.2).unwrap());
    // Outward normal of vertical segment (0,-1)->(0,1) is (-1, 0); sweeping from +X toward -X hits back face.
    let ignore_opt = ShapeCastOptions2d {
        extra_convex_radius: 0.0,
        back_face_mode: BackFaceMode2d::IgnoreBackFaces,
        weld_internal_edges: true,
    };
    let back_hit = w2
        .cast_shape_with_options(
            &probe,
            at(Vec2::new(1.0, 0.0)),
            Vec2::new(-2.0, 0.0),
            QueryFilter2d::ALL,
            ignore_opt,
            |_| true,
        )
        .unwrap();
    assert!(back_hit.is_none(), "back face should be ignored");

    // Front face with extra_convex_radius = 0.1 hits 0.1m earlier than uninflated.
    let plain = w2
        .cast_shape(
            &probe,
            at(Vec2::new(-1.0, 0.0)),
            Vec2::new(2.0, 0.0),
            QueryFilter2d::ALL,
        )
        .unwrap()
        .unwrap();
    let inflated = w2
        .cast_shape_with_options(
            &probe,
            at(Vec2::new(-1.0, 0.0)),
            Vec2::new(2.0, 0.0),
            QueryFilter2d::ALL,
            ShapeCastOptions2d {
                extra_convex_radius: 0.1,
                ..ShapeCastOptions2d::default()
            },
            |_| true,
        )
        .unwrap()
        .unwrap();
    assert!(inflated.fraction < plain.fraction - 0.04);
}

/// M5-P0-7: `CommandBuffer2d` supports `Pose`, `SetShape`, `ImpulseAtPoint`, deterministic ordering,
/// `DuplicateOrderKey` rejection, and atomic rollback on failure.
#[test]
fn m5_p0_7_command_buffer_2d_ordered_and_atomic() {
    let mut w = World2d::try_with_config(Vec2::ZERO, SolverConfig::default()).unwrap();
    let b = w.create_body(BodyDesc2d::dynamic_at(Vec2::ZERO)).unwrap();
    let s = w.attach_shape(b, box_desc(0.5, 0.5)).unwrap();

    // Two buffers submitted in reverse order must execute deterministically by (tick, phase, producer).
    let mut c2 = CommandBuffer2d::new(1, 0, 2);
    c2.push(
        b,
        BodyWrite2d::ImpulseAtPoint(Vec2::new(0.0, 2.0), Vec2::new(0.5, 0.0)),
    );
    c2.push(b, BodyWrite2d::SetShape(s, circle_desc(0.4)));

    let mut c1 = CommandBuffer2d::new(1, 0, 1);
    let created = c1.create_body(BodyDesc2d::dynamic_at(Vec2::new(5.0, 0.0)));
    c1.push(
        created,
        BodyWrite2d::Pose(Vec2::new(6.0, 1.0), Rot2::IDENTITY),
    );
    c1.push(b, BodyWrite2d::Velocity(Vec2::new(1.0, 0.0), 0.0));

    let mut bufs = [c2, c1];
    w.apply_batch_ordered(&mut bufs).unwrap();
    let (v, ang) = w.body_velocity(b).unwrap();
    assert!(
        v.x > 0.9 && v.y > 0.0 && ang > 0.0,
        "off-center impulse must impart spin: v={v:?}, ang={ang}"
    );
    assert_eq!(w.shape(s).unwrap().shape, circle_desc(0.4).shape);
    // Note: `bufs` was sorted by key so `c1` is now at index 0.
    let new_id = bufs[0].resolve(created).unwrap();
    assert_eq!(w.body_transform(new_id).unwrap().p, Vec2::new(6.0, 1.0));

    // Duplicate key rejected atomically.
    let dup_a = CommandBuffer2d::new(2, 0, 7);
    let dup_b = CommandBuffer2d::new(2, 0, 7);
    assert_eq!(
        w.apply_batch_ordered(&mut [dup_a, dup_b]),
        Err(PhysicsError::DuplicateOrderKey)
    );

    // Mid-batch invalid write rolls back the entire batch atomically.
    let before = w.canonical_digest(DigestMode::ExactInternal).unwrap();
    let mut bad = CommandBuffer2d::new(3, 0, 0);
    bad.create_body(BodyDesc2d::dynamic_at(Vec2::new(9.0, 9.0)));
    bad.push(b, BodyWrite2d::Pose(Vec2::new(99.0, 0.0), Rot2::IDENTITY));
    bad.push(b, BodyWrite2d::Force(Vec2::new(f32::NAN, 0.0)));
    assert_eq!(
        w.apply_batch_ordered(&mut [bad]),
        Err(PhysicsError::NonFinite)
    );
    assert_eq!(
        w.canonical_digest(DigestMode::ExactInternal).unwrap(),
        before
    );
}

/// Cross-SIMD (`Scalar4 == Wide4 == Auto`) and `1..=16` worker bit-exact determinism across
/// all refactored 2D subsystems (chains, soft springs, bullets, sensors, sleeping).
#[cfg(feature = "std")]
#[test]
fn world_2d_cross_simd_and_worker_determinism() {
    let run = |simd_mode: SimdMode, workers: usize| {
        let mut w = World2d::try_with_config(
            Vec2::new(0.0, -9.81),
            SolverConfig {
                simd_mode,
                min_parallel_color_constraints: 1,
                ..Default::default()
            },
        )
        .unwrap();
        // Chain floor.
        let floor = w.create_body(BodyDesc2d::static_at(Vec2::ZERO)).unwrap();
        for i in -3..3 {
            let x0 = i as f32 * 2.0;
            let seg = ChainSegment2d {
                ghost1: Vec2::new(x0 - 2.0, 0.0),
                a: Vec2::new(x0, 0.0),
                b: Vec2::new(x0 + 2.0, 0.0),
                ghost2: Vec2::new(x0 + 4.0, 0.0),
            };
            w.attach_shape(floor, ShapeDesc2d::new(Shape2d::ChainSegment(seg)))
                .unwrap();
        }
        // Thin sensor gate.
        let sb = w
            .create_body(BodyDesc2d::static_at(Vec2::new(0.0, 2.5)))
            .unwrap();
        let mut sd = box_desc(0.03, 1.0);
        sd.is_sensor = true;
        w.attach_shape(sb, sd).unwrap();

        // Boxes + soft spring + bullet.
        let mut prev = floor;
        for i in 0..8 {
            let b = w
                .create_body(BodyDesc2d::dynamic_at(Vec2::new(
                    -2.5 + i as f32 * 0.7,
                    1.0 + (i % 3) as f32 * 0.8,
                )))
                .unwrap();
            w.attach_shape(b, box_desc(0.3, 0.3)).unwrap();
            if i == 2 {
                let mut jd = JointDesc2d::distance(prev, b, Vec2::ZERO, Vec2::ZERO, 1.0);
                jd.hertz = 3.0;
                jd.damping_ratio = 0.2;
                w.create_joint(jd).unwrap();
            }
            prev = b;
        }
        let bullet = w
            .create_body(BodyDesc2d {
                is_bullet: true,
                linear_velocity: Vec2::new(150.0, 0.0),
                ..BodyDesc2d::dynamic_at(Vec2::new(-2.0, 2.5))
            })
            .unwrap();
        w.attach_shape(bullet, circle_desc(0.06)).unwrap();

        let pool = ResidentThreadPool::new(workers);
        for _ in 0..40 {
            w.step_with_scheduler(DT, &pool).unwrap();
        }
        w.canonical_digest(DigestMode::ExactInternal).unwrap()
    };

    let baseline = run(SimdMode::Scalar4, 1);
    assert_eq!(run(SimdMode::Wide4, 1), baseline);
    assert_eq!(run(SimdMode::Auto, 1), baseline);
    for workers in [2, 4, 8, 16] {
        assert_eq!(run(SimdMode::Auto, workers), baseline);
    }
}

/// CPR-P1-3: Shallow-angle intersecting capsules trigger sensor entry in World2d.
#[test]
fn cpr_p1_3_shallow_angle_sensor_capsule_enters_in_world() {
    let mut w = World2d::try_with_config(Vec2::ZERO, SolverConfig::default()).unwrap();
    let a = w.create_body(BodyDesc2d::dynamic_at(Vec2::ZERO)).unwrap();
    w.attach_shape(
        a,
        ShapeDesc2d::new(Shape2d::Capsule(
            Capsule2d::try_from_segment(Vec2::new(-8192.0, 0.0), Vec2::new(8192.0, 0.0), 0.003)
                .unwrap(),
        )),
    )
    .unwrap();
    let b = w.create_body(BodyDesc2d::static_at(Vec2::ZERO)).unwrap();
    let mut sensor = ShapeDesc2d::new(Shape2d::Capsule(
        Capsule2d::try_from_segment(
            Vec2::new(-8192.0, -0.007_812_5),
            Vec2::new(8192.0, 0.007_812_5),
            0.003,
        )
        .unwrap(),
    ));
    sensor.is_sensor = true;
    w.attach_shape(b, sensor).unwrap();
    w.step_default(DT).unwrap();
    assert!(
        w.events().sensors.iter().any(|e| e.entered),
        "shallow intersecting sensor capsule must emit SensorEvent {{ entered: true }}"
    );
}

/// NP-02: Dynamic box grazing a standalone degenerate-ghost chain endpoint deflects cleanly.
#[test]
fn np_02_degenerate_chain_ghost_dynamic_graze_deflects_cleanly() {
    let mut w = World2d::try_with_config(Vec2::ZERO, SolverConfig::default()).unwrap();
    let floor = w.create_body(BodyDesc2d::static_at(Vec2::ZERO)).unwrap();
    let seg = ChainSegment2d {
        ghost1: Vec2::new(0.0, 0.0),
        a: Vec2::new(0.0, 0.0),
        b: Vec2::new(4.0, 0.0),
        ghost2: Vec2::new(4.0, 0.0),
    };
    w.attach_shape(floor, ShapeDesc2d::new(Shape2d::ChainSegment(seg)))
        .unwrap();
    let b = w
        .create_body(BodyDesc2d {
            linear_velocity: Vec2::new(2.0, -2.0),
            ..BodyDesc2d::dynamic_at(Vec2::new(-0.26, 0.26))
        })
        .unwrap();
    w.attach_shape(b, box_desc(0.25, 0.25)).unwrap();
    for _ in 0..30 {
        w.step_default(DT).unwrap();
        assert!(w.events().quarantined.is_empty());
    }
    let tf = w.body_transform(b).unwrap();
    let (v, ang_v) = w.body_velocity(b).unwrap();
    assert!(tf.p.is_finite() && tf.q.is_finite() && v.is_finite() && ang_v.is_finite());
}

/// NP-04: Aligned boxes dropped with tiny horizontal offsets land flat without tipping.
#[test]
fn np_04_aligned_box_drop_lands_flat_without_tipping() {
    for dx in [0.0f32, 1.0e-7, -1.0e-7, 1.0e-5, -1.0e-5] {
        let mut w = World2d::new();
        let floor = w.create_body(BodyDesc2d::static_at(Vec2::ZERO)).unwrap();
        let mut fd = box_desc(0.5, 0.5);
        fd.friction = 0.3;
        fd.restitution = 0.0;
        w.attach_shape(floor, fd).unwrap();

        let crate_body = w
            .create_body(BodyDesc2d {
                linear_velocity: Vec2::new(0.0, -5.0),
                ..BodyDesc2d::dynamic_at(Vec2::new(dx, 1.015))
            })
            .unwrap();
        let mut cd = box_desc(0.5, 0.5);
        cd.friction = 0.3;
        cd.restitution = 0.0;
        w.attach_shape(crate_body, cd).unwrap();

        step_n(&mut w, 60);
        let tf = w.body_transform(crate_body).unwrap();
        let (_, ang_vel) = w.body_velocity(crate_body).unwrap();
        let angle = baryx_foundation::math::atan2(tf.q.sin, tf.q.cos).abs();
        assert!(
            angle < 1.0e-4 && ang_vel.abs() < 1.0e-3,
            "aligned box at dx={dx} tipped: angle={angle}, ang_vel={ang_vel}"
        );
    }
}

/// SL-01: Fast rolling circle & capsule on flat ground have zero curvature-induced sinking,
/// while preserving cross-SIMD bit-exactness (`Scalar4 == Wide4 == Avx2`).
#[test]
fn sl_01_fast_rolling_circle_and_capsule_do_not_sink_into_flat_ground() {
    let run = |mode: SimdMode, speed: f32, use_capsule: bool| {
        let mut w = World2d::try_with_config(
            Vec2::new(0.0, -9.81),
            SolverConfig {
                simd_mode: mode,
                substeps: 4,
                ..SolverConfig::default()
            },
        )
        .unwrap();
        let floor = w
            .create_body(BodyDesc2d::static_at(Vec2::new(0.0, -0.5)))
            .unwrap();
        let mut fd = box_desc(200.0, 0.5);
        fd.friction = 0.8;
        fd.rolling_resistance = 0.0;
        w.attach_shape(floor, fd).unwrap();

        let radius = 0.5;
        let omega = -speed / radius;
        let ball = w
            .create_body(BodyDesc2d {
                // Non-bullet 2D bodies clamp angular speed to `FRAC_PI_4 / dt ~= 47.12 rad/s`;
                // enable bullet fast rotation when testing `50 rad/s` (`25 m/s`).
                is_bullet: speed > 20.0,
                linear_velocity: Vec2::new(speed, 0.0),
                angular_velocity: omega,
                ..BodyDesc2d::dynamic_at(Vec2::new(0.0, radius))
            })
            .unwrap();
        let mut bd = if use_capsule {
            ShapeDesc2d::new(Shape2d::Capsule(
                Capsule2d::try_vertical(0.0, radius).unwrap(),
            ))
        } else {
            circle_desc(radius)
        };
        bd.friction = 0.8;
        bd.rolling_resistance = 0.0;
        w.attach_shape(ball, bd).unwrap();

        let mut min_y = f32::INFINITY;
        for _ in 0..120 {
            w.step_default(DT).unwrap();
            let y = w.body_transform(ball).unwrap().p.y;
            if y < min_y {
                min_y = y;
            }
        }
        let (v, _) = w.body_velocity(ball).unwrap();
        let digest = w.canonical_digest(DigestMode::ExactInternal).unwrap();
        (min_y, v.x, digest)
    };

    // 30 rad/s (15 m/s) and 50 rad/s (25 m/s) pure rolling circles.
    for speed in [15.0f32, 25.0] {
        let (min_y, vx, d_scalar) = run(SimdMode::Scalar4, speed, false);
        assert!(
            min_y >= 0.5 - 0.005,
            "rolling circle at speed={speed} sank below 5mm: min_y={min_y}"
        );
        assert!(
            vx >= speed * 0.98,
            "rolling circle at speed={speed} lost >2% horizontal speed: vx={vx}"
        );
        let (_, _, d_wide4) = run(SimdMode::Wide4, speed, false);
        let (_, _, d_auto) = run(SimdMode::Auto, speed, false);
        assert_eq!(d_wide4, d_scalar);
        assert_eq!(d_auto, d_scalar);
        #[cfg(target_arch = "x86_64")]
        {
            let (_, _, d_avx2) = run(SimdMode::Avx2, speed, false);
            assert_eq!(d_avx2, d_scalar);
        }
    }

    // Rolling zero-length capsule matches circle behavior without sinking.
    let (cap_min_y, cap_vx, _) = run(SimdMode::Auto, 15.0, true);
    assert!(
        cap_min_y >= 0.5 - 0.005,
        "rolling capsule sank: {cap_min_y}"
    );
    assert!(cap_vx >= 15.0 * 0.98, "rolling capsule slowed: {cap_vx}");
}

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
        w.step_default(DT).unwrap();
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
    w.replace_shape(sid, s2).unwrap();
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

    w.step_default(DT).unwrap();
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
        w.step_default(DT).unwrap();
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
    w2.step_default(DT).unwrap();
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
    w2.step_default(DT).unwrap();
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
    w.step_default(DT).unwrap();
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
    let before = w.canonical_digest(DigestMode::ExactInternal).unwrap();

    for bad_dt in [0.0f32, -0.016, 1.0e-20, 1.0e-9, 1.0e6] {
        assert_eq!(
            w.step_default(bad_dt),
            Err(PhysicsError::InvalidParameter),
            "dt={bad_dt} must return InvalidParameter"
        );
    }
    for non_finite in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
        assert_eq!(
            w.step_default(non_finite),
            Err(PhysicsError::NonFinite),
            "dt={non_finite} must return NonFinite"
        );
    }
    assert_eq!(
        w.canonical_digest(DigestMode::ExactInternal).unwrap(),
        before,
        "rejected dt must leave world state untouched"
    );

    // Valid endpoints `1e-8` and `1e3` are accepted cleanly without NaNs.
    w.step_default(1.0e-8).unwrap();
    assert!(w.body_transform(b).unwrap().p.is_finite());
    w.step_default(1.0e3).unwrap();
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
        let before = w.canonical_digest(DigestMode::ExactInternal).unwrap();
        w.capture_snapshot(&mut snapshot);
        let replay = |w: &mut World2dF64| {
            w.apply_impulse(ids[0], Vec2::X).unwrap();
            for _ in 0..3 {
                w.step_with_scheduler(DT, &pool).unwrap();
            }
            w.canonical_digest(DigestMode::ExactInternal).unwrap()
        };
        let expected = replay(&mut w);
        w.restore_snapshot(&snapshot).unwrap();
        assert_eq!(
            w.canonical_digest(DigestMode::ExactInternal).unwrap(),
            before
        );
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
