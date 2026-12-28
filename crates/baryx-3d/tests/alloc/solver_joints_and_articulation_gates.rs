//! Comprehensive regression gates covering 3D solver & joints (`M2-01..12`, `S1`,
//! `CPR-P1-6/7/8`, `CA2-P2-5`, `M8-R2/R6`), `ArticulationTree` full TGS integration (`CA3-P0-1`,
//! `CPR-P0-5`, `CPR-P1-5`, `M8-A1..A8`), and the concrete multi-row `UserConstraint3d` vehicle seam
//! (`CPR-P1-13`, `M6-01/02`).

use std::f32::consts::{FRAC_PI_2, PI};

use baryx_3d::foundation::hash::CanonicalHasher;
use baryx_3d::foundation::math::{abs_f32, max_f32, min_f32, sqrt_f32};
use baryx_3d::foundation::simd::SimdMode;
use baryx_3d::*;

const DT: f32 = 1.0 / 60.0;

fn box_shape(hx: f32, hy: f32, hz: f32) -> ShapeDesc3d {
    ShapeDesc3d::new(Shape3d::Box(Box3d::try_new(Vec3::new(hx, hy, hz)).unwrap()))
}

fn sphere_shape(r: f32) -> ShapeDesc3d {
    ShapeDesc3d::new(Shape3d::Sphere(Sphere3d::try_new(r).unwrap()))
}

fn capsule_shape(r: f32, hh: f32) -> ShapeDesc3d {
    ShapeDesc3d::new(Shape3d::Capsule(Capsule3d::try_vertical(hh, r).unwrap()))
}

fn static_floor(w: &mut World3d, y_top: f32) -> BodyId {
    let id = w
        .create_body(BodyDesc3d::static_at(Vec3::new(0.0, y_top - 0.5, 0.0)))
        .unwrap();
    w.attach_shape(id, box_shape(50.0, 0.5, 50.0)).unwrap();
    id
}

// ============================================================================
// Part A: 3D Rigid Contact & Joint Solver (M2-01..12, S1, CPR-P1-6/7/8, M8-R2/R6)
// ============================================================================

#[test]
fn m2_01_undamped_soft_spring_oscillates_in_relax_across_joint_kinds() {
    #[cfg(feature = "std")]
    crate::measure();
    let hz = 2.0_f32;
    let omega = 2.0 * PI * hz;
    let x0 = 0.5_f32;

    for kind_idx in 0..4 {
        let mut w = World3d::try_with_config(
            Vec3::ZERO,
            SolverConfig {
                enable_sleeping: false,
                substeps: 4,
                ..Default::default()
            },
        )
        .unwrap();
        let rest_x = if kind_idx == 0 { 0.5_f32 } else { 0.0_f32 };
        let anchor = w.create_body(BodyDesc3d::static_at(Vec3::ZERO)).unwrap();
        let dyn_b = w
            .create_body(BodyDesc3d::dynamic_at(Vec3::new(rest_x + x0, 0.0, 0.0)))
            .unwrap();
        w.attach_shape(dyn_b, sphere_shape(0.5)).unwrap();
        w.set_body_mass_properties(dyn_b, 1.0, Vec3::ZERO, SymMat3::from_diagonal(Vec3::ONE))
            .unwrap();

        let frame = JointFrame3d {
            local_anchor_a: Vec3::ZERO,
            local_anchor_b: Vec3::ZERO,
            local_rot_a: Quat::IDENTITY,
            local_rot_b: Quat::IDENTITY,
        };
        let mut jd = match kind_idx {
            0 => JointDesc3d::distance(anchor, dyn_b, frame, rest_x, rest_x),
            1 => JointDesc3d::spherical(anchor, dyn_b, frame),
            2 => JointDesc3d::fixed(anchor, dyn_b, frame),
            _ => JointDesc3d::revolute(anchor, dyn_b, frame, None, None),
        };
        jd.hertz = hz;
        jd.zeta = 0.0;
        w.create_joint(jd).unwrap();

        let mut peak_v = 0.0_f32;
        let mut first_zero_t = None;
        let mut prev_dx = x0;
        for step in 1..=60 {
            w.step(DT).unwrap();
            let dx = w.body_transform(dyn_b).unwrap().p.x - rest_x;
            let vx = w.body_velocity(dyn_b).unwrap().0.x;
            peak_v = max_f32(peak_v, abs_f32(vx));
            if first_zero_t.is_none() && prev_dx > 0.0 && dx <= 0.0 {
                let frac = prev_dx / (prev_dx - dx);
                first_zero_t = Some(((step - 1) as f32 + frac) * DT);
            }
            prev_dx = dx;
        }
        let expected_v = omega * x0;
        let expected_t = PI / (2.0 * omega);
        let t_zero = first_zero_t.unwrap_or_else(|| {
            panic!("kind {kind_idx} spring never crossed zero (still frozen in Relax!)")
        });
        assert!(
            abs_f32(peak_v - expected_v) / expected_v < 0.15,
            "kind {kind_idx} peak_v={peak_v} expected≈{expected_v}"
        );
        assert!(
            abs_f32(t_zero - expected_t) / expected_t < 0.10,
            "kind {kind_idx} t_zero={t_zero} expected≈{expected_t}"
        );
    }
}

#[test]
fn m2_03_m8_r2_swing_twist_cone_motor_feedforward_user_data_and_roundtrip() {
    #[cfg(feature = "std")]
    crate::measure();
    let mut w = World3d::try_with_config(
        Vec3::ZERO,
        SolverConfig {
            enable_sleeping: false,
            substeps: 4,
            ..Default::default()
        },
    )
    .unwrap();
    let root = w.create_body(BodyDesc3d::static_at(Vec3::ZERO)).unwrap();
    let arm = w
        .create_body(BodyDesc3d::dynamic_at(Vec3::new(1.0, 0.0, 0.0)))
        .unwrap();
    w.attach_shape(arm, box_shape(0.5, 0.1, 0.1)).unwrap();

    let mut st = SwingTwistJoint3d::new(
        60.0_f32.to_radians(),
        30.0_f32.to_radians(),
        -20.0_f32.to_radians(),
        20.0_f32.to_radians(),
    );
    st.motor = Some(AngularMotor3d::position_and_velocity(
        Quat::from_axis_angle(Vec3::Z, 0.4) * Quat::from_axis_angle(Vec3::X, 0.2),
        Vec3::new(0.0, 0.0, 2.0),
        AngularMotorSpring3d::new(8.0, 1.0, 120.0),
        AngularMotorSpring3d::new(8.0, 1.0, 80.0),
    ));
    let frame = JointFrame3d {
        local_anchor_a: Vec3::ZERO,
        local_anchor_b: Vec3::new(-1.0, 0.0, 0.0),
        local_rot_a: Quat::IDENTITY,
        local_rot_b: Quat::IDENTITY,
    };
    let jd = JointDesc3d::swing_twist(root, arm, frame, st).with_user_data(0xDEAD_BEEF_1234_5678);
    let jid = w.create_joint(jd).unwrap();
    assert_eq!(w.joint_user_data(jid), Some(0xDEAD_BEEF_1234_5678));
    w.set_joint_user_data(jid, 0xCAFE_BABE).unwrap();
    assert_eq!(w.joint_user_data(jid), Some(0xCAFE_BABE));

    for _ in 0..45 {
        w.step(DT).unwrap();
    }

    // Verify snapshot & binary round-trip preserves SwingTwist + user_data bit-for-bit.
    let mut snap = World3dSnapshot::default();
    w.capture_snapshot(&mut snap);
    let mut bytes = Vec::new();
    w.encode_binary_state(&mut bytes).unwrap();
    let mut restored = World3d::new();
    restored.decode_binary_state(&bytes).unwrap();
    assert_eq!(
        w.state_digest(DigestMode::ExactInternal).unwrap(),
        restored.state_digest(DigestMode::ExactInternal).unwrap()
    );
    assert_eq!(restored.joint_user_data(jid), Some(0xCAFE_BABE));

    // Verify reset_joint_warm_start clears warm cache cleanly without error.
    let before_reset = restored.state_digest(DigestMode::ExactInternal).unwrap();
    restored.reset_joint_warm_start(jid).unwrap();
    assert_ne!(
        restored.state_digest(DigestMode::ExactInternal).unwrap(),
        before_reset
    );

    // Push arm hard against elliptical cone limits (Z = normal cone 60 deg, Y = plane cone 30 deg).
    w.set_joint_swing_twist_motor(jid, None).unwrap();
    w.set_body_angular_velocity(arm, Vec3::new(10.0, 10.0, 10.0))
        .unwrap();
    for _ in 0..30 {
        w.step(DT).unwrap();
    }
    let q = w.body_transform(arm).unwrap().q;
    let twist = q.twist_angle(Vec3::X);
    let swung_x = q.rotate(Vec3::X);
    let swing_angle = baryx_3d::foundation::math::acos(baryx_3d::foundation::math::clamp_f32(
        swung_x.x, -1.0, 1.0,
    ));
    assert!(
        abs_f32(twist) <= 20.0_f32.to_radians() + 0.08,
        "twist exceeded limit: {twist}"
    );
    assert!(
        swing_angle <= 60.0_f32.to_radians() + 0.08,
        "swing exceeded major cone axis: {swing_angle}"
    );

    // 179-degree swing singularity stress: no NaN, no quarantine, finite velocity.
    w.set_body_transform(
        arm,
        Vec3::new(-1.0, 0.02, 0.0),
        Quat::from_axis_angle(Vec3::Z, 179.0_f32.to_radians()),
    )
    .unwrap();
    w.set_body_angular_velocity(arm, Vec3::ZERO).unwrap();
    for _ in 0..10 {
        w.step(DT).unwrap();
        assert!(w.events().quarantined.is_empty());
        let (v, om) = w.body_velocity(arm).unwrap();
        assert!(v.is_finite() && om.is_finite());
    }

    // Feedforward velocity tracking with zero spring stiffness tracks target angular velocity.
    let mut wf = World3d::try_with_config(
        Vec3::ZERO,
        SolverConfig {
            enable_sleeping: false,
            substeps: 4,
            ..Default::default()
        },
    )
    .unwrap();
    let ra = wf.create_body(BodyDesc3d::static_at(Vec3::ZERO)).unwrap();
    let rb = wf.create_body(BodyDesc3d::dynamic_at(Vec3::ZERO)).unwrap();
    wf.attach_shape(rb, sphere_shape(0.5)).unwrap();
    let stf = SwingTwistJoint3d {
        motor: Some(AngularMotor3d::position_and_velocity(
            Quat::IDENTITY,
            Vec3::new(3.0, 0.0, 0.0),
            AngularMotorSpring3d::OFF,
            AngularMotorSpring3d::new(0.0, 1.0, 50.0),
        )),
        ..SwingTwistJoint3d::default()
    };
    wf.create_joint(JointDesc3d::swing_twist(
        ra,
        rb,
        JointFrame3d::default(),
        stf,
    ))
    .unwrap();
    for _ in 0..20 {
        wf.step(DT).unwrap();
    }
    let (_, om) = wf.body_velocity(rb).unwrap();
    assert!(
        abs_f32(om.x - 3.0) < 0.05,
        "feedforward velocity motor missed target: {om:?}"
    );
}

#[test]
fn m2_03_cantilevered_revolute_pi_crossing_and_6dof_motorized_170deg() {
    #[cfg(feature = "std")]
    crate::measure();
    // 1. Cantilevered Revolute wheel spun through +-PI under gravity has zero off-axis kick.
    let mut w = World3d::try_with_config(
        Vec3::new(0.0, -9.81, 0.0),
        SolverConfig {
            enable_sleeping: false,
            substeps: 4,
            ..Default::default()
        },
    )
    .unwrap();
    let hub = w.create_body(BodyDesc3d::static_at(Vec3::ZERO)).unwrap();
    let mut bd = BodyDesc3d::dynamic_at(Vec3::new(0.5, 0.0, 0.0));
    bd.angular_velocity = Vec3::new(6.0, 0.0, 0.0);
    let wheel = w.create_body(bd).unwrap();
    w.attach_shape(wheel, box_shape(0.1, 0.4, 0.4)).unwrap();
    let frame = JointFrame3d {
        local_anchor_a: Vec3::new(0.5, 0.0, 0.0),
        local_anchor_b: Vec3::ZERO,
        local_rot_a: Quat::IDENTITY,
        local_rot_b: Quat::IDENTITY,
    };
    w.create_joint(JointDesc3d::revolute(hub, wheel, frame, None, None))
        .unwrap();

    let mut max_off_axis = 0.0_f32;
    for _ in 0..120 {
        w.step(DT).unwrap();
        let (_, om) = w.body_velocity(wheel).unwrap();
        max_off_axis = max_f32(max_off_axis, sqrt_f32(om.y * om.y + om.z * om.z));
    }
    assert!(
        max_off_axis < 0.05,
        "cantilevered Revolute kicked across +-PI: max_off_axis={max_off_axis}"
    );

    // 2. Generic6Dof Motorized at 170 deg off-axis delivers exact speed & stays finite at 179 deg.
    let mut w6 = World3d::try_with_config(
        Vec3::ZERO,
        SolverConfig {
            enable_sleeping: false,
            substeps: 4,
            ..Default::default()
        },
    )
    .unwrap();
    let a = w6.create_body(BodyDesc3d::static_at(Vec3::ZERO)).unwrap();
    let mut bd6 = BodyDesc3d::dynamic_at(Vec3::ZERO);
    bd6.rotation = Quat::from_axis_angle(Vec3::Y, 170.0_f32.to_radians());
    let b = w6.create_body(bd6).unwrap();
    w6.attach_shape(b, sphere_shape(0.5)).unwrap();
    let axes = [
        JointAxis3d::Locked,
        JointAxis3d::Locked,
        JointAxis3d::Locked,
        JointAxis3d::Motorized(JointDrive3d {
            speed: 4.0,
            max_effort: 100.0,
        }),
        JointAxis3d::Free,
        JointAxis3d::Free,
    ];
    w6.create_joint(JointDesc3d::generic_6dof(
        a,
        b,
        JointFrame3d::default(),
        axes,
    ))
    .unwrap();
    for _ in 0..10 {
        w6.step(DT).unwrap();
    }
    let (_, om) = w6.body_velocity(b).unwrap();
    assert!(
        abs_f32(om.x - 4.0) < 0.05,
        "6DOF Motorized speed distorted at 170 deg: {om:?}"
    );
}

#[test]
fn cpr_p1_6_unified_full_turn_twist_is_free_across_rigid_and_articulation() {
    #[cfg(feature = "std")]
    crate::measure();
    assert_eq!(normalize_angular_limits(-PI, PI), AngularLimitRange3d::Free);
    assert_eq!(
        normalize_angular_limits(0.5, 0.5),
        AngularLimitRange3d::Locked(0.5)
    );
    assert_eq!(
        normalize_angular_limits(-1.0, 1.0),
        AngularLimitRange3d::Limited(-1.0, 1.0)
    );

    // 1. Rigid Revolute with Some((-PI, PI)) crosses +-PI continuously without braking.
    let mut wr = World3d::try_with_config(
        Vec3::ZERO,
        SolverConfig {
            enable_sleeping: false,
            ..Default::default()
        },
    )
    .unwrap();
    let a = wr.create_body(BodyDesc3d::static_at(Vec3::ZERO)).unwrap();
    let mut bd = BodyDesc3d::dynamic_at(Vec3::ZERO);
    bd.rotation = Quat::from_axis_angle(Vec3::X, 3.05);
    bd.angular_velocity = Vec3::new(4.0, 0.0, 0.0);
    let b = wr.create_body(bd).unwrap();
    wr.attach_shape(b, sphere_shape(0.5)).unwrap();
    wr.create_joint(JointDesc3d::revolute(
        a,
        b,
        JointFrame3d::default(),
        Some((-PI, PI)),
        None,
    ))
    .unwrap();
    for _ in 0..15 {
        wr.step(DT).unwrap();
    }
    assert!(
        abs_f32(wr.body_velocity(b).unwrap().1.x - 4.0) < 0.05,
        "rigid Revolute [-PI, PI] braked across +-PI"
    );

    #[cfg(feature = "articulation")]
    {
        // 2. Articulation Spherical with twist_limit: Some((-PI, PI)) normalizes to Free and crosses +-PI cleanly.
        let mut tree = ArticulationTree::new(Base::Fixed, Transform3::IDENTITY).unwrap();
        tree.add_link(
            0,
            Transform3::IDENTITY,
            LinkBody::from_diagonal(1.0, Vec3::ZERO, Vec3::ONE),
            ArticulationJoint::Spherical {
                swing_limit: None,
                twist_limit: Some((-PI, PI)),
                drive: None,
            },
            JointState {
                orientation: Quat::from_axis_angle(Vec3::X, 3.05),
                velocity: Vec3::new(4.0, 0.0, 0.0),
                ..Default::default()
            },
        )
        .unwrap();
        for _ in 0..15 {
            tree.substep(DT, Vec3::ZERO).unwrap();
        }
        assert!(
            abs_f32(tree.joint_state(1).unwrap().velocity.x - 4.0) < 0.05,
            "Articulation Spherical [-PI, PI] braked across +-PI: {:?}",
            tree.joint_state(1).unwrap()
        );
    }
}

#[test]
fn m2_04_cpr_p1_8_locked_translation_contact_compliance_and_zero_nan() {
    #[cfg(feature = "std")]
    crate::measure();
    // Test both 4-point box (2x2 paired Sweep::row) and 1-point sphere (single-row update_push)
    // on a TRANSLATION_LOCKED eccentric arm.
    let run_arm = |use_sphere: bool, hertz: f32, zeta: f32, init_wz: f32, steps: usize| {
        let mut w = World3d::try_with_config(
            Vec3::ZERO,
            SolverConfig {
                enable_sleeping: false,
                substeps: 4,
                contact_hertz: hertz,
                contact_damping_ratio: zeta,
                ..Default::default()
            },
        )
        .unwrap();
        static_floor(&mut w, 0.0);
        let mut bd = BodyDesc3d::dynamic_at(Vec3::new(0.0, 0.5, 0.0));
        bd.locked_axes = LockedAxes3d::TRANSLATION_LOCKED;
        bd.angular_velocity = Vec3::new(0.0, 0.0, init_wz);
        let arm = w.create_body(bd).unwrap();
        let mut sh = if use_sphere {
            sphere_shape(0.1)
        } else {
            box_shape(0.5, 0.1, 0.1)
        };
        sh.local_transform.p = Vec3::new(0.5, -0.45, 0.0);
        w.attach_shape(arm, sh).unwrap();
        // Pin COM at the body origin so the eccentric lever arm (r_x = 0.5) generates
        // pure rotational contact impulse with zero linear inverse mass.
        w.set_body_mass_properties(arm, 1.0, Vec3::ZERO, SymMat3::from_diagonal(Vec3::ONE))
            .unwrap();
        for _ in 0..steps {
            w.step(DT).unwrap();
            assert!(w.events().quarantined.is_empty());
        }
        (
            w.body_velocity(arm).unwrap().1.z,
            w.body_transform(arm).unwrap().q.z,
        )
    };

    for use_sphere in [false, true] {
        // 1. Extreme contact_hertz = 1e-20 -> finite, zero NaN, zero quarantine.
        let (wz_tiny, qz_tiny) = run_arm(use_sphere, 1e-20, 1.0, -5.0, 8);
        assert!(wz_tiny.is_finite() && qz_tiny.is_finite());

        // 2. Soft 1 Hz vs stiff 30 Hz (same zeta = 1.0) angular contact on a penetrating
        // locked-translation arm: soft compliance rotates out gently, stiff compliance drives
        // a much larger integrated rotation angle, while Relax removes Baumgarte velocity pop.
        let (wz_soft, qz_soft) = run_arm(use_sphere, 1.0, 1.0, 0.0, 1);
        let (wz_stiff, qz_stiff) = run_arm(use_sphere, 30.0, 1.0, 0.0, 1);
        assert!(wz_soft.is_finite() && wz_stiff.is_finite());
        assert!(
            qz_soft > 1e-4 && qz_stiff > qz_soft * 5.0,
            "locked-translation contact (sphere={use_sphere}) lost angular compliance: soft=({wz_soft}, {qz_soft}) stiff=({wz_stiff}, {qz_stiff})"
        );
        assert!(
            abs_f32(wz_soft) < 1e-2 && abs_f32(wz_stiff) < 1e-2,
            "TGS Relax left Baumgarte bounce pop (sphere={use_sphere}): soft={wz_soft} stiff={wz_stiff}"
        );
    }
}

#[test]
fn ca2_p2_5_four_point_balanced_contact_flushes_subnormal_share_identically() {
    #[cfg(feature = "std")]
    crate::measure();
    // A 4-point flat box resting under ultra-tiny 1e-19 gravity produces share = next * 0.25
    // in the subnormal flush zone (< 1e-20). Cache flushing must stay finite and bit-exact across
    // Scalar4, Wide4, and Auto SIMD backends.
    let mut digests = Vec::new();
    for mode in [SimdMode::Scalar4, SimdMode::Wide4, SimdMode::Auto] {
        let mut w = World3d::try_with_config(
            Vec3::new(0.0, -1e-19, 0.0),
            SolverConfig {
                enable_sleeping: false,
                simd_mode: mode,
                ..Default::default()
            },
        )
        .unwrap();
        static_floor(&mut w, 0.0);
        let b = w
            .create_body(BodyDesc3d::dynamic_at(Vec3::new(0.0, 0.5, 0.0)))
            .unwrap();
        w.attach_shape(b, box_shape(0.5, 0.5, 0.5)).unwrap();
        for _ in 0..10 {
            w.step(DT).unwrap();
            assert!(w.events().quarantined.is_empty());
        }
        digests.push((mode, w.state_digest(DigestMode::ExactInternal).unwrap()));
    }
    for (mode, d) in &digests[1..] {
        assert_eq!(
            *d, digests[0].1,
            "4-point balanced contact flush parity mismatch for {mode:?}"
        );
    }
}

#[test]
fn s1_fast_rolling_3d_sphere_and_capsule_never_sink() {
    #[cfg(feature = "std")]
    crate::measure();
    for is_capsule in [false, true] {
        let mut w = World3d::try_with_config(
            Vec3::new(0.0, -9.81, 0.0),
            SolverConfig {
                enable_sleeping: false,
                ..Default::default()
            },
        )
        .unwrap();
        static_floor(&mut w, 0.0);
        let r = 0.5_f32;
        let mut bd = BodyDesc3d::dynamic_at(Vec3::new(0.0, r, 0.0));
        if is_capsule {
            // Lay capsule horizontally along Z so rolling about Z rotates its cylindrical radius.
            bd.rotation = Quat::from_axis_angle(Vec3::X, FRAC_PI_2);
        }
        let omega = 40.0_f32;
        bd.linear_velocity = Vec3::new(omega * r, 0.0, 0.0);
        bd.angular_velocity = Vec3::new(0.0, 0.0, -omega);
        let id = w.create_body(bd).unwrap();
        let sh = if is_capsule {
            capsule_shape(r, 0.4)
        } else {
            sphere_shape(r)
        };
        w.attach_shape(id, sh).unwrap();

        let mut min_y = f32::INFINITY;
        for _ in 0..120 {
            w.step(DT).unwrap();
            let y = w.body_transform(id).unwrap().p.y;
            min_y = min_f32(min_y, y);
        }
        assert!(
            min_y >= r - 0.005,
            "fast-rolling (capsule={is_capsule}) sank into flat floor: min_y={min_y} < {}",
            r - 0.005
        );
    }
}

#[test]
fn m2_06_cpr_p1_7_per_point_restitution_and_resting_ball_zero_bounce() {
    #[cfg(feature = "std")]
    crate::measure();
    // 1. Resting bouncy ball with restitution_threshold == 0.0 does NOT gain energy from gravity.
    let mut w = World3d::try_with_config(
        Vec3::new(0.0, -9.81, 0.0),
        SolverConfig {
            enable_sleeping: false,
            restitution_threshold: 0.0,
            ..Default::default()
        },
    )
    .unwrap();
    static_floor(&mut w, 0.0);
    let ball = w
        .create_body(BodyDesc3d::dynamic_at(Vec3::new(0.0, 0.5, 0.0)))
        .unwrap();
    let mut sh = sphere_shape(0.5);
    sh.restitution = 1.0;
    w.attach_shape(ball, sh).unwrap();
    for _ in 0..60 {
        w.step(DT).unwrap();
        let y = w.body_transform(ball).unwrap().p.y;
        assert!(y < 0.51, "resting ball bounced under gravity: y={y}");
    }

    // 2. Two-point tilting box: fast edge (2.0 m/s) > threshold (1.0 m/s), slow edge (0.2 m/s) < threshold.
    let mut wt = World3d::try_with_config(
        Vec3::ZERO,
        SolverConfig {
            enable_sleeping: false,
            substeps: 1,
            restitution_threshold: 1.0,
            ..Default::default()
        },
    )
    .unwrap();
    static_floor(&mut wt, 0.0);
    let mut bd = BodyDesc3d::dynamic_at(Vec3::new(0.0, 0.5, 0.0));
    // Box corners at x = -1 and x = +1: v_y(x) = vy + wz * x.
    // Choose vy = -1.1, wz = -0.9 -> right corner (+1): -2.0 m/s (eligible), left corner (-1): -0.2 m/s (ineligible).
    bd.linear_velocity = Vec3::new(0.0, -1.1, 0.0);
    bd.angular_velocity = Vec3::new(0.0, 0.0, -0.9);
    let bx = wt.create_body(bd).unwrap();
    let mut bsh = box_shape(1.0, 0.5, 0.5);
    bsh.restitution = 1.0;
    bsh.friction = 0.0;
    wt.attach_shape(bx, bsh).unwrap();
    wt.step(DT).unwrap();
    let (v, om) = wt.body_velocity(bx).unwrap();
    let v_right = v.y + om.z * 1.0;
    let v_left = v.y - om.z * 1.0;
    assert!(
        v_right > v_left + 0.5,
        "fast corner did not selectively rebound: v_left={v_left} v_right={v_right}"
    );
}

#[test]
fn m2_05_motorized_wheel_climbs_incline_with_relax_friction() {
    #[cfg(feature = "std")]
    crate::measure();
    let mut w = World3d::try_with_config(
        Vec3::new(0.0, -9.81, 0.0),
        SolverConfig {
            enable_sleeping: false,
            ..Default::default()
        },
    )
    .unwrap();
    let slope = 12.0_f32.to_radians();
    let mut ramp_desc = BodyDesc3d::static_at(Vec3::new(0.0, -0.5, 0.0));
    ramp_desc.rotation = Quat::from_axis_angle(Vec3::Z, slope);
    let ramp = w.create_body(ramp_desc).unwrap();
    let mut rsh = box_shape(20.0, 0.5, 5.0);
    rsh.friction = 1.0;
    w.attach_shape(ramp, rsh).unwrap();

    // Carrier body restricted to slide along ramp + wheel driven by Revolute motor.
    let carrier = w
        .create_body(BodyDesc3d::dynamic_at(Vec3::new(0.0, 0.6, 0.0)))
        .unwrap();
    let mut csh = box_shape(0.1, 0.1, 0.1);
    csh.filter = CollisionFilter {
        memberships: 2,
        filters: 0,
    };
    w.attach_shape(carrier, csh).unwrap();
    let wheel = w
        .create_body(BodyDesc3d::dynamic_at(Vec3::new(0.0, 0.6, 0.0)))
        .unwrap();
    let mut wsh = sphere_shape(0.5);
    wsh.friction = 1.0;
    w.attach_shape(wheel, wsh).unwrap();

    let mut jd = JointDesc3d::revolute(
        carrier,
        wheel,
        JointFrame3d {
            local_rot_a: Quat::from_axis_angle(Vec3::Y, -FRAC_PI_2),
            local_rot_b: Quat::from_axis_angle(Vec3::Y, -FRAC_PI_2),
            ..Default::default()
        },
        None,
        Some(JointDrive3d {
            speed: -6.0,
            max_effort: 40.0,
        }),
    );
    jd.collide_connected = false;
    w.create_joint(jd).unwrap();
    // Lock carrier rotation so motor torque reacts cleanly into wheel-ground traction.
    w.set_body_locked_axes(carrier, LockedAxes3d::ROTATION_LOCKED)
        .unwrap();

    for _ in 0..90 {
        w.step(DT).unwrap();
    }
    let pos = w.body_transform(wheel).unwrap().p;
    assert!(
        pos.x > 1.5 && pos.y > 0.7,
        "motorized wheel failed to climb incline: pos={pos:?}"
    );
}

#[test]
fn m2_07_dzhanibekov_flip_and_constrained_anisotropic_rod_stability() {
    #[cfg(feature = "std")]
    crate::measure();
    // 1. Free anisotropic box spun near intermediate axis flips (Tennis Racket theorem) and conserves L.
    let mut w = World3d::try_with_config(
        Vec3::ZERO,
        SolverConfig {
            enable_sleeping: false,
            substeps: 4,
            ..Default::default()
        },
    )
    .unwrap();
    let mut bd = BodyDesc3d::dynamic_at(Vec3::ZERO);
    bd.angular_velocity = Vec3::new(0.1, 15.0, 0.0);
    let body = w.create_body(bd).unwrap();
    w.attach_shape(body, box_shape(0.1, 0.4, 1.0)).unwrap();

    let mut min_wy_local = f32::INFINITY;
    let mut max_wy_local = f32::NEG_INFINITY;
    for _ in 0..240 {
        w.step(DT).unwrap();
        let tf = w.body_transform(body).unwrap();
        let (_, om) = w.body_velocity(body).unwrap();
        let wy_local = tf.q.inv_rotate(om).y;
        min_wy_local = min_f32(min_wy_local, wy_local);
        max_wy_local = max_f32(max_wy_local, wy_local);
    }
    assert!(
        max_wy_local > 10.0 && min_wy_local < -10.0,
        "expected Dzhanibekov intermediate-axis flip: min={min_wy_local} max={max_wy_local}"
    );

    // 2. Fixed-constrained anisotropic rod has zero phantom gyroscopic drift.
    let mut wc = World3d::try_with_config(
        Vec3::ZERO,
        SolverConfig {
            enable_sleeping: false,
            ..Default::default()
        },
    )
    .unwrap();
    let anchor = wc.create_body(BodyDesc3d::static_at(Vec3::ZERO)).unwrap();
    let rod = wc
        .create_body(BodyDesc3d::dynamic_at(Vec3::new(1.0, 0.0, 0.0)))
        .unwrap();
    wc.attach_shape(rod, box_shape(1.0, 0.05, 0.2)).unwrap();
    wc.create_joint(JointDesc3d::fixed(
        anchor,
        rod,
        JointFrame3d {
            local_anchor_a: Vec3::new(1.0, 0.0, 0.0),
            ..Default::default()
        },
    ))
    .unwrap();
    for _ in 0..60 {
        wc.step(DT).unwrap();
    }
    assert!(wc.body_velocity(rod).unwrap().1.length() < 1e-5);
}

#[test]
fn m2_08_09_10_11_12_variable_dt_breakage_clamps_retraction_and_mechanisms() {
    #[cfg(feature = "std")]
    crate::measure();
    // M2-08: variable dt stack stability (1/60 -> 1/120 -> 1/30) without pop.
    let mut w = World3d::try_with_config(
        Vec3::new(0.0, -9.81, 0.0),
        SolverConfig {
            enable_sleeping: false,
            ..Default::default()
        },
    )
    .unwrap();
    static_floor(&mut w, 0.0);
    let mut stack = Vec::new();
    for i in 0..4 {
        let b = w
            .create_body(BodyDesc3d::dynamic_at(Vec3::new(0.0, 0.5 + i as f32, 0.0)))
            .unwrap();
        w.attach_shape(b, box_shape(0.5, 0.5, 0.5)).unwrap();
        stack.push(b);
    }
    for _ in 0..30 {
        w.step(1.0 / 60.0).unwrap();
    }
    for dt in [1.0 / 120.0, 1.0 / 30.0, 1.0 / 120.0, 1.0 / 60.0] {
        for _ in 0..10 {
            w.step(dt).unwrap();
        }
    }
    for &b in &stack {
        let (v, _) = w.body_velocity(b).unwrap();
        assert!(v.length() < 0.2, "variable dt stack popped: v={v:?}");
    }

    // M2-09: breakable Fixed joint pulled by kinematic body breaks in Push.
    let mut wb = World3d::try_with_config(
        Vec3::ZERO,
        SolverConfig {
            enable_sleeping: false,
            ..Default::default()
        },
    )
    .unwrap();
    let kin = wb
        .create_body(BodyDesc3d::kinematic_at(Vec3::ZERO))
        .unwrap();
    let load = wb
        .create_body(BodyDesc3d::dynamic_at(Vec3::new(1.0, 0.0, 0.0)))
        .unwrap();
    wb.attach_shape(load, box_shape(0.5, 0.5, 0.5)).unwrap();
    let mut jd = JointDesc3d::fixed(
        kin,
        load,
        JointFrame3d {
            local_anchor_a: Vec3::new(1.0, 0.0, 0.0),
            ..Default::default()
        },
    );
    jd.break_force = Some(5.0);
    wb.create_joint(jd).unwrap();
    wb.set_kinematic_target(kin, Vec3::new(-2.0, 0.0, 0.0), Quat::IDENTITY)
        .unwrap();
    wb.step(DT).unwrap();
    assert!(
        !wb.events().broken_joints.is_empty(),
        "breakable Fixed joint failed to break in Push"
    );

    // M2-10: extreme dynamic impulse clamped to <= 400 m/s, while 1e19 velocity still quarantines.
    let mut wc = World3d::try_with_config(
        Vec3::ZERO,
        SolverConfig {
            enable_sleeping: false,
            ..Default::default()
        },
    )
    .unwrap();
    let fast = wc.create_body(BodyDesc3d::dynamic_at(Vec3::ZERO)).unwrap();
    wc.attach_shape(fast, sphere_shape(0.5)).unwrap();
    wc.apply_impulse(fast, Vec3::new(1e9, 0.0, 0.0)).unwrap();
    wc.step(DT).unwrap();
    assert!(wc.events().quarantined.is_empty());
    let speed = wc.body_velocity(fast).unwrap().0.length();
    assert!(
        speed <= 400.0 + 1e-3 && speed > 300.0,
        "expected deterministic 400 m/s clamp, got {speed}"
    );
    // Near-FLT_MAX velocity bomb must bypass the 400 m/s clamp and trigger quarantine.
    wc.set_body_transform(fast, Vec3::new(3.39e38, 0.0, 0.0), Quat::IDENTITY)
        .unwrap();
    wc.set_body_linear_velocity(fast, Vec3::new(1e38, 0.0, 0.0))
        .unwrap();
    wc.step(DT).unwrap();
    assert!(
        !wc.events().quarantined.is_empty(),
        "1e38 m/s velocity bomb bypassed quarantine firewall"
    );

    // M2-11: unilateral limit retracts stale warm-start impulse when entering interior.
    let mut wl = World3d::try_with_config(
        Vec3::ZERO,
        SolverConfig {
            enable_sleeping: false,
            ..Default::default()
        },
    )
    .unwrap();
    let la = wl.create_body(BodyDesc3d::static_at(Vec3::ZERO)).unwrap();
    let lb = wl
        .create_body(BodyDesc3d::dynamic_at(Vec3::new(1.0, 0.0, 0.0)))
        .unwrap();
    wl.attach_shape(lb, sphere_shape(0.25)).unwrap();
    wl.create_joint(JointDesc3d::distance(
        la,
        lb,
        JointFrame3d::default(),
        0.0,
        1.0,
    ))
    .unwrap();
    wl.set_body_linear_velocity(lb, Vec3::new(5.0, 0.0, 0.0))
        .unwrap();
    wl.step(DT).unwrap(); // Hit upper limit, populates warm-start impulse.
    wl.set_body_linear_velocity(lb, Vec3::new(-2.0, 0.0, 0.0))
        .unwrap();
    wl.step(DT).unwrap(); // Moves into slack interior; must NOT feel stale pull impulse.
    let vx_interior = wl.body_velocity(lb).unwrap().0.x;
    assert!(
        abs_f32(vx_interior - (-2.0)) < 0.05,
        "stale warm-start impulse corrupted slack Distance interior: vx={vx_interior}"
    );

    // M2-12: Gear extreme ratios & zero-span Pulley remain finite with zero quarantine.
    let mut wm = World3d::try_with_config(
        Vec3::new(0.0, -9.81, 0.0),
        SolverConfig {
            enable_sleeping: false,
            ..Default::default()
        },
    )
    .unwrap();
    let g1 = wm.create_body(BodyDesc3d::dynamic_at(Vec3::ZERO)).unwrap();
    let g2 = wm
        .create_body(BodyDesc3d::dynamic_at(Vec3::new(2.0, 0.0, 0.0)))
        .unwrap();
    wm.attach_shape(g1, sphere_shape(0.5)).unwrap();
    wm.attach_shape(g2, sphere_shape(0.5)).unwrap();
    wm.create_joint(JointDesc3d::gear(g1, g2, Vec3::X, Vec3::X, 1e20))
        .unwrap();
    let p1 = wm
        .create_body(BodyDesc3d::dynamic_at(Vec3::new(0.0, 5.0, 0.0)))
        .unwrap();
    let p2 = wm
        .create_body(BodyDesc3d::dynamic_at(Vec3::new(3.0, 5.0, 0.0)))
        .unwrap();
    wm.attach_shape(p1, sphere_shape(0.5)).unwrap();
    wm.attach_shape(p2, sphere_shape(0.5)).unwrap();
    // Start p1 directly ON its ground anchor (zero initial span!) with zeta = 0.0.
    let mut pulley = JointDesc3d::pulley(
        p1,
        p2,
        Vec3::new(0.0, 5.0, 0.0),
        Vec3::new(3.0, 7.0, 0.0),
        Vec3::ZERO,
        Vec3::ZERO,
        1.0,
        2.0,
        false,
    );
    pulley.zeta = 0.0;
    wm.create_joint(pulley).unwrap();
    for _ in 0..20 {
        wm.step(DT).unwrap();
        assert!(wm.events().quarantined.is_empty());
    }
    assert!(wm.body_velocity(p1).unwrap().0.is_finite());
    assert!(wm.body_velocity(g1).unwrap().1.is_finite());
}

// ============================================================================
// Part B: ArticulationTree Full TGS Integration (CA3-P0-1, CPR-P0-5, CPR-P1-5, M8-A1..A8)
// ============================================================================

#[cfg(feature = "articulation")]
#[test]
fn ca3_p0_1_m8_a6_sleeping_stack_hit_by_tree_never_panics_on_stale_pair_start() {
    #[cfg(feature = "std")]
    crate::measure();
    let mut w = World3d::new();
    static_floor(&mut w, 0.0);

    // Build a 6-box rigid stack and let it settle completely to sleep so sleeping slabs
    // store multiple cached contacts with non-zero historical Pair.start offsets.
    let mut boxes = Vec::new();
    for i in 0..6 {
        let b = w
            .create_body(BodyDesc3d::dynamic_at(Vec3::new(
                0.0,
                0.5 + i as f32 * 1.0,
                0.0,
            )))
            .unwrap();
        w.attach_shape(b, box_shape(0.5, 0.5, 0.5)).unwrap();
        boxes.push(b);
    }
    for _ in 0..180 {
        w.step(DT).unwrap();
    }
    assert!(
        boxes.iter().all(|&b| w.is_body_awake(b) == Some(false)),
        "expected entire rigid stack to be asleep before tree strike"
    );

    // Now step once more with empty awake rigid set (broad.narrow is empty!), then spawn
    // a fast-moving floating articulation striking the sleeping stack.
    let tree = ArticulationTree::new(
        Base::Floating(LinkBody::from_diagonal(5.0, Vec3::ZERO, Vec3::splat(2.0))),
        Transform3 {
            p: Vec3::new(-1.3, 1.5, 0.0),
            q: Quat::IDENTITY,
        },
    )
    .unwrap();
    let tid = w.create_articulation(tree).unwrap();
    let link = w.articulation_link(tid, 0).unwrap();
    w.attach_articulation_shape(link, sphere_shape(0.5))
        .unwrap();
    w.apply_articulation_link_impulse(
        link,
        Vec3::new(-1.3, 1.5, 0.0),
        Vec3::new(80.0, 0.0, 0.0),
        Vec3::ZERO,
    )
    .unwrap();

    // Must NOT panic with out-of-bounds narrowphase index; must wake stack and transfer momentum.
    for _ in 0..20 {
        w.step(DT).unwrap();
    }
    assert!(
        boxes.iter().any(|&b| w.is_body_awake(b) == Some(true)),
        "sleeping stack should have woken from swept tree collision"
    );
    assert!(
        boxes
            .iter()
            .any(|&b| w.body_transform(b).unwrap().p.x > 0.05),
        "stack should have moved after tree impact"
    );
}

#[cfg(feature = "articulation")]
#[test]
fn cpr_p0_5_m8_a1_articulation_penetration_recovers_without_bounce() {
    #[cfg(feature = "std")]
    crate::measure();
    let mut w = World3d::try_with_config(
        Vec3::ZERO,
        SolverConfig {
            enable_sleeping: false,
            restitution_threshold: 0.0,
            ..Default::default()
        },
    )
    .unwrap();
    static_floor(&mut w, 0.0);

    // Spawn a bouncy (e = 1.0) floating articulation deeply penetrated (-0.03 m) at rest.
    let tree = ArticulationTree::new(
        Base::Floating(LinkBody::from_diagonal(1.0, Vec3::ZERO, Vec3::ONE)),
        Transform3 {
            p: Vec3::new(0.0, 0.47, 0.0),
            q: Quat::IDENTITY,
        },
    )
    .unwrap();
    let tid = w.create_articulation(tree).unwrap();
    let link = w.articulation_link(tid, 0).unwrap();
    let mut sh = sphere_shape(0.5);
    sh.restitution = 1.0;
    w.attach_articulation_shape(link, sh).unwrap();

    for _ in 0..10 {
        w.step(DT).unwrap();
    }
    let y = w.articulation_link_pose(link).unwrap().p.y;
    let vy = w.articulation_link_velocity(link).unwrap().linear.y;
    assert!(
        y > 0.49,
        "penetration failed to recover before Relax (CPR-P0-5): y={y}"
    );
    assert!(
        abs_f32(vy) < 0.05,
        "penetration recovery leaked artificial Baumgarte/restitution bounce: vy={vy}"
    );
}

#[cfg(feature = "articulation")]
#[test]
fn cpr_p1_5_two_slider_unilateral_limit_releases_falsely_activated_parent_stop() {
    #[cfg(feature = "std")]
    crate::measure();
    // Codex P1-5 analytic oracle: 2 coaxial 1 kg sliders on X with M^-1 = [[1, -1], [-1, 2]].
    // Parent at upper stop q1 = 0 (limits [-1, 0]), child at lower stop q2 = 0 (limits [0, 1]).
    // Initial generalized velocity (1, -4) -> exact feasible solution (-1, 0) (parent stop releases!).
    let mut tree = ArticulationTree::new(Base::Fixed, Transform3::IDENTITY).unwrap();
    let l1 = tree
        .add_link(
            0,
            Transform3::IDENTITY,
            LinkBody::from_diagonal(1.0, Vec3::ZERO, Vec3::ONE),
            ArticulationJoint::Prismatic {
                axis: Vec3::X,
                limits: Some((-1.0, 0.0)),
                drive: None,
            },
            JointState {
                position: 0.0,
                velocity: Vec3::new(1.0, 0.0, 0.0),
                ..Default::default()
            },
        )
        .unwrap();
    let l2 = tree
        .add_link(
            l1,
            Transform3::IDENTITY,
            LinkBody::from_diagonal(1.0, Vec3::ZERO, Vec3::ONE),
            ArticulationJoint::Prismatic {
                axis: Vec3::X,
                limits: Some((0.0, 1.0)),
                drive: None,
            },
            JointState {
                position: 0.0,
                velocity: Vec3::new(-4.0, 0.0, 0.0),
                ..Default::default()
            },
        )
        .unwrap();

    tree.substep(1e-4, Vec3::ZERO).unwrap();
    let v1 = tree.joint_state(l1).unwrap().velocity.x;
    let v2 = tree.joint_state(l2).unwrap().velocity.x;
    assert!(
        abs_f32(v1 - (-1.0)) < 1e-4 && abs_f32(v2) < 1e-4,
        "2-slider unilateral limit failed to release parent stop: got ({v1}, {v2}), expected (-1, 0)"
    );

    // Reverse sign symmetry: parent at lower stop (-1), child at upper stop (+4) -> (+1, 0).
    let mut rev = ArticulationTree::new(Base::Fixed, Transform3::IDENTITY).unwrap();
    let r1 = rev
        .add_link(
            0,
            Transform3::IDENTITY,
            LinkBody::from_diagonal(1.0, Vec3::ZERO, Vec3::ONE),
            ArticulationJoint::Prismatic {
                axis: Vec3::X,
                limits: Some((0.0, 1.0)),
                drive: None,
            },
            JointState {
                position: 0.0,
                velocity: Vec3::new(-1.0, 0.0, 0.0),
                ..Default::default()
            },
        )
        .unwrap();
    let r2 = rev
        .add_link(
            r1,
            Transform3::IDENTITY,
            LinkBody::from_diagonal(1.0, Vec3::ZERO, Vec3::ONE),
            ArticulationJoint::Prismatic {
                axis: Vec3::X,
                limits: Some((-1.0, 0.0)),
                drive: None,
            },
            JointState {
                position: 0.0,
                velocity: Vec3::new(4.0, 0.0, 0.0),
                ..Default::default()
            },
        )
        .unwrap();
    rev.substep(1e-4, Vec3::ZERO).unwrap();
    let rv1 = rev.joint_state(r1).unwrap().velocity.x;
    let rv2 = rev.joint_state(r2).unwrap().velocity.x;
    assert!(
        abs_f32(rv1 - 1.0) < 1e-4 && abs_f32(rv2) < 1e-4,
        "reverse 2-slider unilateral limit failed: got ({rv1}, {rv2}), expected (1, 0)"
    );
}

#[cfg(feature = "articulation")]
#[test]
fn m8_a2_spherical_coupled_momentum_conservation_and_zero_damping_quat_drive() {
    #[cfg(feature = "std")]
    crate::measure();
    // 1. Floating-base spherical joint hitting swing cone stop conserves total angular momentum.
    let mut tree = ArticulationTree::new(
        Base::Floating(LinkBody::from_diagonal(1.0, Vec3::ZERO, Vec3::ONE)),
        Transform3::IDENTITY,
    )
    .unwrap();
    tree.add_link(
        0,
        Transform3::IDENTITY,
        LinkBody::from_diagonal(1.0, Vec3::ZERO, Vec3::ONE),
        ArticulationJoint::Spherical {
            swing_limit: Some(0.5),
            twist_limit: None,
            drive: None,
        },
        JointState {
            orientation: Quat::from_axis_angle(Vec3::Z, 0.49),
            velocity: Vec3::new(0.0, 0.0, 6.0),
            ..Default::default()
        },
    )
    .unwrap();
    let l0_before = tree.link_velocity(0).unwrap().angular + tree.link_velocity(1).unwrap().angular;
    tree.substep(0.01, Vec3::ZERO).unwrap();
    let w0 = tree.link_velocity(0).unwrap().angular;
    let w1 = tree.link_velocity(1).unwrap().angular;
    let l_after = w0 + w1;
    assert!(
        (l_after - l0_before).length() < 1e-4,
        "floating spherical stop violated angular momentum conservation: before={l0_before:?} after={l_after:?}"
    );
    assert!(
        w0.z > 2.5 && abs_f32(w1.z - w0.z) < 1e-3,
        "floating root did not absorb coupled spherical stop reaction: w0={w0:?} w1={w1:?}"
    );

    // 2. Explicit Quat target_orientation with damping == 0.0 drives through wide [-2.9, 2.9] without +-PI wrap.
    let mut dtree = ArticulationTree::new(Base::Fixed, Transform3::IDENTITY).unwrap();
    let target_q = Quat::from_axis_angle(Vec3::X, -2.5);
    dtree
        .add_link(
            0,
            Transform3::IDENTITY,
            LinkBody::from_diagonal(1.0, Vec3::ZERO, Vec3::ONE),
            ArticulationJoint::Spherical {
                swing_limit: Some(0.5),
                twist_limit: Some((-2.9, 2.9)),
                drive: Some(Drive {
                    stiffness: 15.0,
                    damping: 0.0,
                    max_force: 100.0,
                    target_orientation: Some(target_q),
                    ..Default::default()
                }),
            },
            JointState {
                orientation: Quat::from_axis_angle(Vec3::Y, 0.15)
                    * Quat::from_axis_angle(Vec3::X, 2.5),
                ..Default::default()
            },
        )
        .unwrap();
    dtree.substep(0.01, Vec3::ZERO).unwrap();
    let q = dtree.joint_state(1).unwrap();
    assert!(
        q.velocity.x < -0.1,
        "zero-damping Quat drive wrapped across +-PI instead of driving across legal interval: {q:?}"
    );
}

#[cfg(feature = "articulation")]
#[test]
fn m8_a3_sleeping_tree_in_large_static_world_rigid_sleep_and_decoupled_subdivisions() {
    #[cfg(feature = "std")]
    crate::measure();
    let mut w = World3d::new();
    // Populate 2,000 distant static boxes to verify O(log N) BVH4 queries + sleeping tree skip.
    for i in 0..2000 {
        let x = 20.0 + (i % 50) as f32 * 3.0;
        let z = (i / 50) as f32 * 3.0;
        let b = w
            .create_body(BodyDesc3d::static_at(Vec3::new(x, -2.0, z)))
            .unwrap();
        w.attach_shape(b, box_shape(0.5, 0.5, 0.5)).unwrap();
    }
    static_floor(&mut w, 0.0);

    // Fixed-base articulation platform + dynamic rigid box resting on top of it.
    let tree = ArticulationTree::new(Base::Fixed, Transform3::IDENTITY).unwrap();
    let tid = w.create_articulation(tree).unwrap();
    let base_link = w.articulation_link(tid, 0).unwrap();
    w.attach_articulation_shape(base_link, box_shape(2.0, 0.5, 2.0))
        .unwrap();

    let crate_id = w
        .create_body(BodyDesc3d::dynamic_at(Vec3::new(0.0, 1.0, 0.0)))
        .unwrap();
    w.attach_shape(crate_id, box_shape(0.5, 0.5, 0.5)).unwrap();

    for _ in 0..120 {
        w.step(DT).unwrap();
    }
    assert_eq!(
        w.is_articulation_sleeping(tid),
        Some(true),
        "stationary articulation failed to sleep"
    );
    assert_eq!(
        w.is_body_awake(crate_id),
        Some(false),
        "rigid box resting on stationary articulation failed to sleep"
    );

    // Dropping an awake ball onto the sleeping articulation wakes it cleanly.
    let dropper = w
        .create_body(BodyDesc3d::dynamic_at(Vec3::new(0.0, 2.5, 0.0)))
        .unwrap();
    w.attach_shape(dropper, sphere_shape(0.4)).unwrap();
    for _ in 0..35 {
        w.step(DT).unwrap();
    }
    assert_eq!(w.is_articulation_sleeping(tid), Some(false));

    // Decoupled subdivisions: a heavy anchored tree needing subdivisions > 1 must NOT
    // alter the free-fall trajectory of an unrelated rigid body.
    let mut w_ref = World3d::new();
    let free_ref = w_ref
        .create_body(BodyDesc3d::dynamic_at(Vec3::new(10.0, 5.0, 0.0)))
        .unwrap();
    w_ref.attach_shape(free_ref, sphere_shape(0.5)).unwrap();
    w_ref.step(DT).unwrap();
    let ref_pose = w_ref.body_transform(free_ref).unwrap();

    let mut w_heavy = World3d::new();
    let free_heavy = w_heavy
        .create_body(BodyDesc3d::dynamic_at(Vec3::new(10.0, 5.0, 0.0)))
        .unwrap();
    w_heavy.attach_shape(free_heavy, sphere_shape(0.5)).unwrap();
    let mut heavy_tree = ArticulationTree::new(Base::Fixed, Transform3::IDENTITY).unwrap();
    let h1 = heavy_tree
        .add_link(
            0,
            Transform3::IDENTITY,
            LinkBody::from_diagonal(1.0, Vec3::new(0.0, -0.5, 0.0), Vec3::splat(0.05)),
            ArticulationJoint::Revolute {
                axis: Vec3::Z,
                limits: None,
                drive: None,
            },
            JointState::default(),
        )
        .unwrap();
    heavy_tree
        .add_link(
            h1,
            Transform3 {
                p: Vec3::new(0.0, -1.0, 0.0),
                q: Quat::IDENTITY,
            },
            LinkBody::from_diagonal(500.0, Vec3::ZERO, Vec3::splat(100.0)),
            ArticulationJoint::Fixed,
            JointState::default(),
        )
        .unwrap();
    w_heavy.create_articulation(heavy_tree).unwrap();
    w_heavy.step(DT).unwrap();
    assert_eq!(
        w_heavy.body_transform(free_heavy).unwrap(),
        ref_pose,
        "heavy tree subdivisions bled into unrelated rigid body substeps"
    );
}

#[cfg(feature = "articulation")]
#[test]
fn m8_a5_paired_aba_self_collision_matches_finite_difference_and_conserves_momentum() {
    #[cfg(feature = "std")]
    crate::measure();
    // 6-link curled floating chain so link 0 and link 5 can meet.
    let mut tree = ArticulationTree::new(
        Base::Floating(LinkBody::from_diagonal(1.0, Vec3::ZERO, Vec3::splat(0.3))),
        Transform3::IDENTITY,
    )
    .unwrap();
    let mut parent = 0;
    for _ in 0..5 {
        parent = tree
            .add_link(
                parent,
                Transform3 {
                    p: Vec3::new(0.6, 0.0, 0.0),
                    q: Quat::IDENTITY,
                },
                LinkBody::from_diagonal(1.0, Vec3::new(0.3, 0.0, 0.0), Vec3::splat(0.3)),
                ArticulationJoint::Revolute {
                    axis: Vec3::Z,
                    limits: None,
                    drive: None,
                },
                JointState {
                    position: 0.9,
                    ..Default::default()
                },
            )
            .unwrap();
    }
    tree.set_self_collision(true);
    assert!(!tree.is_self_collision_allowed(0, 1)); // parent-child implicitly disabled
    assert!(tree.is_self_collision_allowed(0, 5));
    tree.disable_self_collision_pair(0, 5).unwrap();
    assert!(!tree.is_self_collision_allowed(0, 5));
    tree.enable_self_collision_pair(0, 5).unwrap();
    assert!(tree.is_self_collision_allowed(0, 5));

    // Verify paired_impulse_response matches finite-difference (dv_a - dv_b) . n from apply_paired_impulse.
    let pa = tree.link_world_pose(0).unwrap().p;
    let pb = tree.link_world_pose(5).unwrap().p;
    let n = Vec3::new(0.6, 0.8, 0.0).normalize_or_zero();
    let k_paired = tree.paired_impulse_response(0, pa, 5, pb, n).unwrap();
    let k_sum = tree.link_impulse_response(0, pa, n).unwrap()
        + tree.link_impulse_response(5, pb, -n).unwrap();
    // Cross-coupling -2 J_a M^-1 J_b^T is non-zero, so paired differs from naive sum!
    assert!(abs_f32(k_paired - k_sum) > 1e-3);

    let mut probe = tree.clone();
    let eps = 1e-2_f32;
    probe
        .apply_paired_impulse(0, pa, 5, pb, n * eps, Vec3::ZERO)
        .unwrap();
    let dva = probe.link_velocity_at_point(0, pa).unwrap();
    let dvb = probe.link_velocity_at_point(5, pb).unwrap();
    let fd = (dva - dvb).dot(n) / eps;
    assert!(
        abs_f32(k_paired - fd) < 1e-5,
        "paired_impulse_response {k_paired} != finite-difference {fd}"
    );

    // Self-collision inside World3d blocks interpenetration on a curled 4-link chain.
    let mut w = World3d::try_with_config(
        Vec3::ZERO,
        SolverConfig {
            enable_sleeping: false,
            ..Default::default()
        },
    )
    .unwrap();
    let mut curled = ArticulationTree::new(
        Base::Floating(LinkBody::from_diagonal(1.0, Vec3::ZERO, Vec3::splat(0.5))),
        Transform3::IDENTITY,
    )
    .unwrap();
    let l1 = curled
        .add_link(
            0,
            Transform3 {
                p: Vec3::new(0.8, 0.0, 0.0),
                q: Quat::IDENTITY,
            },
            LinkBody::from_diagonal(1.0, Vec3::ZERO, Vec3::splat(0.5)),
            ArticulationJoint::Revolute {
                axis: Vec3::Z,
                limits: None,
                drive: None,
            },
            JointState {
                position: 2.2,
                ..Default::default()
            },
        )
        .unwrap();
    let l2 = curled
        .add_link(
            l1,
            Transform3 {
                p: Vec3::new(0.8, 0.0, 0.0),
                q: Quat::IDENTITY,
            },
            LinkBody::from_diagonal(1.0, Vec3::ZERO, Vec3::splat(0.5)),
            ArticulationJoint::Revolute {
                axis: Vec3::Z,
                limits: None,
                drive: None,
            },
            JointState {
                position: 2.0,
                velocity: Vec3::new(3.0, 0.0, 0.0),
                ..Default::default()
            },
        )
        .unwrap();
    curled.set_self_collision(true);
    let tid = w.create_articulation(curled).unwrap();
    for idx in [0, l1, l2] {
        w.attach_articulation_shape(w.articulation_link(tid, idx).unwrap(), sphere_shape(0.35))
            .unwrap();
    }
    for _ in 0..20 {
        w.step(DT).unwrap();
    }
    let p0 = w
        .articulation_link_pose(w.articulation_link(tid, 0).unwrap())
        .unwrap()
        .p;
    let p2 = w
        .articulation_link_pose(w.articulation_link(tid, l2).unwrap())
        .unwrap()
        .p;
    assert!(
        (p2 - p0).length() >= 0.65,
        "self-colliding links interpenetrated: dist={}",
        (p2 - p0).length()
    );
}

#[cfg(all(feature = "articulation", feature = "f64-world"))]
#[test]
fn m8_a7_floating_tree_recenters_at_100km_f64_world() {
    #[cfg(feature = "std")]
    crate::measure();
    let mut w = World3dF64::try_with_config(
        Vec3::ZERO,
        SolverConfig {
            enable_sleeping: false,
            ..Default::default()
        },
    )
    .unwrap();
    let origin = DVec3::new(100_000.0, 0.0, 0.0);
    let tree = ArticulationTree::new(
        Base::Floating(LinkBody::from_diagonal(1.0, Vec3::ZERO, Vec3::ONE)),
        Transform3::IDENTITY,
    )
    .unwrap();
    let tid = w.create_articulation_at(tree, origin).unwrap();
    let link = w.articulation_link(tid, 0).unwrap();
    w.apply_articulation_link_impulse(link, origin, Vec3::new(60.0, 0.0, 0.0), Vec3::ZERO)
        .unwrap();

    // Travel 20 meters (> 16 m recenter threshold) at 100 km from origin.
    for _ in 0..20 {
        w.step(DT).unwrap();
    }
    let pose = w.articulation_link_pose(link).unwrap();
    let expected_x = 100_000.0 + 60.0 * 20.0 * (DT as f64);
    assert!(
        (pose.p.x - expected_x).abs() < 1e-3,
        "100 km floating tree lost accuracy on recenter: got {} expected {}",
        pose.p.x,
        expected_x
    );
    // Verify binary round-trip after recenter.
    let mut bytes = Vec::new();
    w.encode_binary_state(&mut bytes).unwrap();
    let mut w2 = World3dF64::new();
    w2.decode_binary_state(&bytes).unwrap();
    assert_eq!(
        w.state_digest(DigestMode::ExactInternal).unwrap(),
        w2.state_digest(DigestMode::ExactInternal).unwrap()
    );
    w.step(DT).unwrap();
    w2.step(DT).unwrap();
    assert_eq!(
        w.state_digest(DigestMode::ExactInternal).unwrap(),
        w2.state_digest(DigestMode::ExactInternal).unwrap()
    );
}

#[cfg(feature = "articulation")]
#[test]
fn m8_a8_full_symmat3_inertia_armature_damping_and_friction() {
    #[cfg(feature = "std")]
    crate::measure();
    // 1. Tilted capsule full SymMat3 inertia matches equivalent rigid body angular impulse response.
    let cap = Shape3d::Capsule(Capsule3d::try_vertical(0.8, 0.2).unwrap());
    let tilt = Quat::from_axis_angle(Vec3::Z, std::f32::consts::FRAC_PI_4);
    let props = cap.try_mass_properties(10.0).unwrap();
    let full_inertia = SymMat3::rotate_sym(
        baryx_3d::foundation::math::Mat3::from_quat(tilt),
        props.inertia,
    );
    assert!(
        abs_f32(full_inertia.xy) > 0.05,
        "expected non-zero off-diagonal xy"
    );

    let mut tree = ArticulationTree::new(
        Base::Floating(LinkBody {
            mass: props.mass,
            com: Vec3::ZERO,
            inertia: full_inertia,
        }),
        Transform3::IDENTITY,
    )
    .unwrap();
    tree.apply_external_impulse(0, Vec3::ZERO, Vec3::ZERO, Vec3::X)
        .unwrap();
    let w_tree = tree.link_velocity(0).unwrap().angular;
    let w_rigid = full_inertia.inverse_or_zero().mul_vec3(Vec3::X);
    assert!(
        (w_tree - w_rigid).length() < 1e-5,
        "full SymMat3 inertia response mismatch: tree={w_tree:?} rigid={w_rigid:?}"
    );

    // 2. Armature reduces required subdivisions on 1000:1 chain & stabilizes motion.
    let mut light_armature = ArticulationTree::new(Base::Fixed, Transform3::IDENTITY).unwrap();
    let a1 = light_armature
        .add_link_with_dynamics(
            0,
            Transform3::IDENTITY,
            LinkBody::from_diagonal(1.0, Vec3::new(0.0, -0.5, 0.0), Vec3::splat(1e-3)),
            ArticulationJoint::Revolute {
                axis: Vec3::Z,
                limits: None,
                drive: None,
            },
            JointState::default(),
            ArticulationJointDynamics {
                armature: 5.0,
                damping: 0.0,
                friction: 0.0,
            },
        )
        .unwrap();
    light_armature
        .add_link(
            a1,
            Transform3 {
                p: Vec3::new(0.0, -1.0, 0.0),
                q: Quat::IDENTITY,
            },
            LinkBody::from_diagonal(1000.0, Vec3::ZERO, Vec3::splat(100.0)),
            ArticulationJoint::Fixed,
            JointState::default(),
        )
        .unwrap();
    for _ in 0..30 {
        light_armature
            .substep(DT, Vec3::new(0.0, -9.81, 0.0))
            .unwrap();
    }
    assert!(light_armature.link_world_pose(2).unwrap().p.is_finite());

    // 3. Passive damping and Coulomb friction stop a spinning joint with zero Drive.
    let mut ftree = ArticulationTree::new(Base::Fixed, Transform3::IDENTITY).unwrap();
    ftree
        .add_link_with_dynamics(
            0,
            Transform3::IDENTITY,
            LinkBody::from_diagonal(1.0, Vec3::ZERO, Vec3::ONE),
            ArticulationJoint::Revolute {
                axis: Vec3::Z,
                limits: None,
                drive: None,
            },
            JointState {
                velocity: Vec3::new(5.0, 0.0, 0.0),
                ..Default::default()
            },
            ArticulationJointDynamics {
                armature: 0.0,
                damping: 2.0,
                friction: 4.0,
            },
        )
        .unwrap();
    for _ in 0..60 {
        ftree.substep(DT, Vec3::ZERO).unwrap();
    }
    assert!(
        abs_f32(ftree.joint_state(1).unwrap().velocity.x) < 1e-4,
        "passive damping + dry friction failed to stop joint: {:?}",
        ftree.joint_state(1).unwrap()
    );
}

// ============================================================================
// Part C: Concrete Multi-Row UserConstraint3d Vehicle Seam (CPR-P1-13, M6-01/02)
// ============================================================================

#[derive(Clone)]
struct MockVehicleSeam {
    chassis: [BodyId; 1],
    supports: [Option<BodyId>; 4],
    allow_sleep: bool,
    row_count: usize,
    target_y: f32,
}

impl UserConstraint for MockVehicleSeam {
    fn bodies(&self) -> &[BodyId] {
        &self.chassis
    }
    fn prepare_substep(&mut self, ctx: &mut ConstraintStageContext<'_>) {
        let rows = ctx.rows_mut();
        for (i, r) in rows.iter_mut().enumerate() {
            let wheel = i / 4;
            let active = self.supports[wheel].is_some();
            if i % 4 == 0 && active {
                // Vertical suspension row on wheel `wheel`
                r.effective_mass = 0.25;
                r.bias = -0.2;
                r.min_impulse = 0.0;
                r.max_impulse = 200.0;
                r.softness = baryx_3d::core::solver_sets::Softness::RIGID;
            } else {
                r.effective_mass = 0.0;
                r.bias = 0.0;
                r.min_impulse = 0.0;
                r.max_impulse = 0.0;
                r.impulse = 0.0;
            }
        }
    }
    fn solve_rows(&mut self, ctx: &mut ConstraintStageContext<'_>) {
        let use_bias = ctx.use_bias;
        for r in ctx.rows_mut() {
            let _ = solve_tgs_row(r, 0.0, use_bias);
        }
    }
}

impl UserConstraint3d for MockVehicleSeam {
    fn prevents_sleep(&self) -> bool {
        !self.allow_sleep
    }
    fn dynamic_support_bodies(&self, out: &mut Vec<BodyId>) {
        for s in self.supports.into_iter().flatten() {
            out.push(s);
        }
    }
    fn row_count(&self) -> usize {
        self.row_count
    }
    fn jacobian(&self, row: usize, body: BodyId) -> (Vec3, Vec3) {
        let wheel = row / 4;
        if !row.is_multiple_of(4) || self.supports[wheel].is_none() {
            return (Vec3::ZERO, Vec3::ZERO);
        }
        if body == self.chassis[0] {
            (Vec3::Y, Vec3::ZERO)
        } else if self.supports[wheel] == Some(body) {
            (-Vec3::Y, Vec3::ZERO)
        } else {
            (Vec3::ZERO, Vec3::ZERO)
        }
    }
    fn encode_deterministic(&self, h: &mut CanonicalHasher) -> Result<(), PhysicsError> {
        h.push_u32(self.allow_sleep as u32);
        h.push_u32(self.row_count as u32);
        h.push_f32(self.target_y)?;
        for s in self.supports {
            h.push_u64(s.map_or(0, BodyId::raw));
        }
        Ok(())
    }
}

struct MockVehicleCodec;
impl UserConstraintCodec3d for MockVehicleCodec {
    fn codec_id(&self) -> u32 {
        0x5645_4833
    }
    fn schema_version(&self) -> u32 {
        1
    }
    fn validate_payload(&self, bytes: &[u8]) -> Result<(), PhysicsError> {
        if bytes.len() == 41 {
            Ok(())
        } else {
            Err(PhysicsError::BinaryMalformed)
        }
    }
    fn encode_payload(
        &self,
        object: &dyn std::any::Any,
        out: &mut Vec<u8>,
    ) -> Result<bool, PhysicsError> {
        let Some(v) = object.downcast_ref::<MockVehicleSeam>() else {
            return Ok(false);
        };
        out.push(v.allow_sleep as u8);
        out.extend_from_slice(&(v.row_count as u32).to_le_bytes());
        out.extend_from_slice(&v.target_y.to_le_bytes());
        for s in v.supports {
            out.extend_from_slice(&s.map_or(0u64, BodyId::raw).to_le_bytes());
        }
        Ok(true)
    }
    fn decode_payload(
        &self,
        bodies: &[BodyId],
        bytes: &[u8],
    ) -> Result<DecodedConstraint3d, PhysicsError> {
        let allow_sleep = bytes[0] != 0;
        let row_count = u32::from_le_bytes(bytes[1..5].try_into().unwrap()) as usize;
        let target_y = f32::from_le_bytes(bytes[5..9].try_into().unwrap());
        let mut supports = [None; 4];
        for (i, slot) in supports.iter_mut().enumerate() {
            let raw = u64::from_le_bytes(bytes[9 + i * 8..17 + i * 8].try_into().unwrap());
            if raw != 0 {
                *slot = Some(BodyId::from_raw((raw >> 32) as u32, raw as u32));
            }
        }
        Ok(DecodedConstraint3d::new(MockVehicleSeam {
            chassis: [bodies[0]],
            supports,
            allow_sleep,
            row_count,
            target_y,
        }))
    }
}

#[test]
fn cpr_p1_13_multi_row_vehicle_seam_sleep_and_transient_support_survival() {
    #[cfg(feature = "std")]
    crate::measure();
    let mut w = World3d::new();
    static_floor(&mut w, 0.0);

    // Two dynamic ferry planks resting on the floor + one vehicle chassis straddling them.
    let plank_a = w
        .create_body(BodyDesc3d::dynamic_at(Vec3::new(-1.0, 0.5, 0.0)))
        .unwrap();
    let plank_b = w
        .create_body(BodyDesc3d::dynamic_at(Vec3::new(1.0, 0.5, 0.0)))
        .unwrap();
    w.attach_shape(plank_a, box_shape(0.9, 0.5, 2.0)).unwrap();
    w.attach_shape(plank_b, box_shape(0.9, 0.5, 2.0)).unwrap();

    let chassis = w
        .create_body(BodyDesc3d::dynamic_at(Vec3::new(0.0, 1.5, 0.0)))
        .unwrap();
    w.attach_shape(chassis, box_shape(1.5, 0.5, 1.0)).unwrap();

    // Register 16-row (> 6!) UserConstraint3d with permanent body = [chassis] only.
    let vehicle = MockVehicleSeam {
        chassis: [chassis],
        supports: [Some(plank_a), Some(plank_a), Some(plank_b), Some(plank_b)],
        allow_sleep: true,
        row_count: 16,
        target_y: 1.5,
    };
    let cid = w.register_user_constraint(vehicle).unwrap();
    const { assert!(MAX_USER_CONSTRAINT_ROWS_3D >= 16) };

    // 1. Verify binary round-trip with 16 rows.
    let mut reg = CustomConstraintRegistry3d::new();
    reg.register(MockVehicleCodec).unwrap();
    w.step(DT).unwrap();
    let mut bytes = Vec::new();
    w.encode_binary_state_with_registry(&mut bytes, &reg)
        .unwrap();
    let mut w2 = World3d::new();
    w2.decode_binary_state_with_registry(&bytes, &reg).unwrap();
    assert_eq!(
        w.state_digest(DigestMode::ExactInternal).unwrap(),
        w2.state_digest(DigestMode::ExactInternal).unwrap()
    );

    // 2. Destroying transient ferry plank_a MUST NOT retire the vehicle constraint!
    w.destroy_body(plank_a).unwrap();
    for _ in 0..5 {
        w.step(DT).unwrap();
    }
    // Constraint is still registered (remove_user_constraint would succeed; plank_b still coupled).
    assert!(w.body_transform(chassis).unwrap().p.is_finite());

    // 3. Disabling transient plank_b also does NOT fail or retire the constraint.
    w.set_body_enabled(plank_b, false).unwrap();
    w.step(DT).unwrap();
    w.set_body_enabled(plank_b, true).unwrap();

    // 4. With prevents_sleep() == false and settled resting pose, chassis + plank_b sleep cleanly.
    let mut ws = World3d::try_with_config(
        Vec3::new(0.0, -9.81, 0.0),
        SolverConfig {
            enable_sleeping: true,
            ..Default::default()
        },
    )
    .unwrap();
    static_floor(&mut ws, 0.0);
    let ferry = ws
        .create_body(BodyDesc3d::dynamic_at(Vec3::new(0.0, 0.5, 0.0)))
        .unwrap();
    ws.attach_shape(ferry, box_shape(3.0, 0.5, 3.0)).unwrap();
    let car = ws
        .create_body(BodyDesc3d::dynamic_at(Vec3::new(0.0, 1.5, 0.0)))
        .unwrap();
    ws.attach_shape(car, box_shape(1.0, 0.5, 1.0)).unwrap();
    let parked = MockVehicleSeam {
        chassis: [car],
        supports: [None, None, None, None], // Zero push bias when parked.
        allow_sleep: true,
        row_count: 16,
        target_y: 1.5,
    };
    let _parked_id = ws.register_user_constraint(parked).unwrap();
    for _ in 0..120 {
        ws.step(DT).unwrap();
    }
    assert_eq!(
        ws.is_body_awake(car),
        Some(false),
        "chassis with prevents_sleep()==false failed to sleep"
    );
    assert_eq!(
        ws.is_body_awake(ferry),
        Some(false),
        "ferry beneath sleeping chassis failed to sleep"
    );

    w.remove_user_constraint(cid).unwrap();
}

// ============================================================================
// Parity (Scalar4 == Wide4 == Avx2, 1..=16 workers) & Steady-State Zero Alloc
// ============================================================================

fn build_combined_solver_articulation_world(simd_mode: SimdMode) -> World3d {
    let mut w = World3d::try_with_config(
        Vec3::new(0.0, -9.81, 0.0),
        SolverConfig {
            enable_sleeping: false,
            simd_mode,
            ..Default::default()
        },
    )
    .unwrap();
    static_floor(&mut w, 0.0);

    // Rigid bodies + SwingTwist joint
    let anchor = w
        .create_body(BodyDesc3d::static_at(Vec3::new(-3.0, 3.0, 0.0)))
        .unwrap();
    let bob = w
        .create_body(BodyDesc3d::dynamic_at(Vec3::new(-2.0, 3.0, 0.0)))
        .unwrap();
    w.attach_shape(bob, box_shape(0.4, 0.2, 0.2)).unwrap();
    let mut st = SwingTwistJoint3d::new(0.9, 0.5, -0.4, 0.4);
    st.motor = Some(AngularMotor3d::position_and_velocity(
        Quat::from_axis_angle(Vec3::Z, 0.2),
        Vec3::ZERO,
        AngularMotorSpring3d::new(6.0, 0.8, 40.0),
        AngularMotorSpring3d::new(6.0, 0.8, 40.0),
    ));
    w.create_joint(JointDesc3d::swing_twist(
        anchor,
        bob,
        JointFrame3d {
            local_anchor_a: Vec3::ZERO,
            local_anchor_b: Vec3::new(-1.0, 0.0, 0.0),
            ..Default::default()
        },
        st,
    ))
    .unwrap();

    #[cfg(feature = "articulation")]
    {
        // Articulation with coupled limits, dynamics, and contact
        let mut tree = ArticulationTree::new(
            Base::Floating(LinkBody::from_diagonal(2.0, Vec3::ZERO, Vec3::splat(0.8))),
            Transform3 {
                p: Vec3::new(2.0, 1.2, 0.0),
                q: Quat::IDENTITY,
            },
        )
        .unwrap();
        tree.add_link_with_dynamics(
            0,
            Transform3 {
                p: Vec3::new(0.6, 0.0, 0.0),
                q: Quat::IDENTITY,
            },
            LinkBody::from_diagonal(1.0, Vec3::ZERO, Vec3::splat(0.4)),
            ArticulationJoint::Spherical {
                swing_limit: Some(0.6),
                twist_limit: Some((-0.5, 0.5)),
                drive: Some(Drive {
                    stiffness: 10.0,
                    damping: 1.0,
                    max_force: 30.0,
                    target_orientation: Some(Quat::from_axis_angle(Vec3::Z, 0.3)),
                    ..Default::default()
                }),
            },
            JointState::default(),
            ArticulationJointDynamics {
                armature: 0.1,
                damping: 0.2,
                friction: 0.5,
            },
        )
        .unwrap();
        let tid = w.create_articulation(tree).unwrap();
        for i in 0..2 {
            w.attach_articulation_shape(w.articulation_link(tid, i).unwrap(), sphere_shape(0.4))
                .unwrap();
        }
    }

    // Multi-row UserConstraint3d
    let car = w
        .create_body(BodyDesc3d::dynamic_at(Vec3::new(0.0, 1.5, 2.0)))
        .unwrap();
    w.attach_shape(car, box_shape(0.8, 0.4, 0.8)).unwrap();
    w.register_user_constraint(MockVehicleSeam {
        chassis: [car],
        supports: [None, None, None, None],
        allow_sleep: false,
        row_count: 16,
        target_y: 1.5,
    })
    .unwrap();
    w
}

#[cfg(all(feature = "articulation", feature = "std"))]
#[test]
fn alternating_link_ccd_reuses_warmed_sweep_storage() {
    crate::measure();
    let mut w = World3d::new();
    let tree = ArticulationTree::new(
        Base::Floating(LinkBody::from_diagonal(1., Vec3::ZERO, Vec3::ONE)),
        Transform3::IDENTITY,
    )
    .unwrap();
    let id = w.create_articulation(tree).unwrap();
    let link = w.articulation_link(id, 0).unwrap();
    w.attach_articulation_shape(link, sphere_shape(0.5))
        .unwrap();
    let mut snap = World3dSnapshot::default();
    let mut cycle = || {
        for enable_dynamic_ccd in [true, false] {
            w.set_config(SolverConfig {
                enable_dynamic_ccd,
                ..*w.config()
            })
            .unwrap();
            w.capture_snapshot(&mut snap);
            w.step(DT).unwrap();
        }
    };
    for _ in 0..8 {
        cycle();
    }
    let before = crate::ALLOC.counts();
    for _ in 0..32 {
        cycle();
    }
    assert_eq!(crate::ALLOC.counts(), before);
}

#[test]
fn solver_articulation_simd_worker_parity_and_steady_state_zero_alloc() {
    #[cfg(feature = "std")]
    crate::measure();
    let mut digests = Vec::new();
    for mode in [SimdMode::Scalar4, SimdMode::Wide4, SimdMode::Auto] {
        let mut w = build_combined_solver_articulation_world(mode);
        for _ in 0..30 {
            w.step(DT).unwrap();
        }
        digests.push((mode, w.state_digest(DigestMode::ExactInternal).unwrap()));
    }
    for (mode, d) in &digests[1..] {
        assert_eq!(*d, digests[0].1, "SIMD parity mismatch for {mode:?}");
    }

    // Worker parity across 1..=16 workers using real OS threads via std::thread::scope.
    struct WorkerCountScheduler(usize);
    impl TaskScheduler for WorkerCountScheduler {
        fn worker_count(&self) -> usize {
            self.0
        }
        fn scope_workers(
            &self,
            _kind: TaskKind,
            workers: usize,
            body: &(dyn Fn(usize) + Send + Sync),
        ) {
            let count = workers.min(self.0).max(1);
            if count == 1 {
                body(0);
                return;
            }
            std::thread::scope(|s| {
                for id in 0..count {
                    s.spawn(move || body(id));
                }
            });
        }
    }
    for workers in [1usize, 2, 4, 8, 16] {
        let sched = WorkerCountScheduler(workers);
        let mut w = build_combined_solver_articulation_world(SimdMode::Auto);
        for _ in 0..30 {
            w.step_with_scheduler(DT, &sched).unwrap();
        }
        assert_eq!(
            w.state_digest(DigestMode::ExactInternal).unwrap(),
            digests[0].1,
            "worker-count parity mismatch for workers={workers}"
        );
    }

    #[cfg(feature = "std")]
    {
        // Steady-state zero allocations across step, capture_snapshot, restore_snapshot.
        let mut w = build_combined_solver_articulation_world(SimdMode::Auto);
        w.reserve_rollback_capacity(16, 16, 64, 16).unwrap();
        let mut snap = World3dSnapshot::default();
        // Warm past free-fall (~25 ticks) so the articulation and vehicle have landed and all
        // contact/graph/cache buffers are at steady-state high-water mark.
        for _ in 0..45 {
            w.step(DT).unwrap();
            w.capture_snapshot(&mut snap);
            w.restore_snapshot(&snap).unwrap();
        }
        let mut step_allocs = 0usize;
        let mut cap_allocs = 0usize;
        let mut rest_allocs = 0usize;
        for _ in 0..20 {
            let before = crate::ALLOC.counts();
            w.step(DT).unwrap();
            let after = crate::ALLOC.counts();
            step_allocs += (after.0 - before.0) + (after.1 - before.1);

            let before = crate::ALLOC.counts();
            w.capture_snapshot(&mut snap);
            let after = crate::ALLOC.counts();
            cap_allocs += (after.0 - before.0) + (after.1 - before.1);

            let before = crate::ALLOC.counts();
            w.restore_snapshot(&snap).unwrap();
            let after = crate::ALLOC.counts();
            rest_allocs += (after.0 - before.0) + (after.1 - before.1);
        }
        assert_eq!(
            (step_allocs, cap_allocs, rest_allocs),
            (0, 0, 0),
            "steady-state allocated (step={step_allocs}, capture={cap_allocs}, restore={rest_allocs})"
        );
    }
}
