use super::*;
use crate::body::{BodyData2d, BodyState2d};
const H: f32 = 1.0 / 60.0;
#[test]
fn nonfinite_samples_do_not_mask_independent_reactions() {
    let mut peak = ReactionPeak::default();
    peak.record(Vec2::new(3., 4.), f32::NAN, 0.5);
    peak.record(Vec2::splat(f32::INFINITY), -6., 0.5);
    peak.record(Vec2::splat(f32::NAN), f32::INFINITY, 0.5);
    assert_eq!((peak.force, peak.torque), (10., 12.));
}
fn limits() -> [JointKind2d; 3] {
    [
        JointKind2d::Distance {
            local_anchor_a: Vec2::ZERO,
            local_anchor_b: Vec2::ZERO,
            length: 1.5,
            min_length: 1.0,
            max_length: 2.0,
        },
        JointKind2d::Revolute {
            local_anchor_a: Vec2::ZERO,
            local_anchor_b: Vec2::ZERO,
            reference_angle: 0.0,
            enable_limit: true,
            lower_angle: 1.0,
            upper_angle: 2.0,
            enable_motor: false,
            motor_speed: 0.0,
            max_motor_torque: 0.0,
            max_friction_torque: 0.0,
        },
        JointKind2d::Prismatic {
            local_anchor_a: Vec2::ZERO,
            local_anchor_b: Vec2::ZERO,
            reference_angle: 0.0,
            local_axis_a: Vec2::X,
            enable_limit: true,
            lower_translation: 1.0,
            upper_translation: 2.0,
            enable_motor: false,
            motor_speed: 0.0,
            max_motor_force: 0.0,
        },
    ]
}
fn cached(kind: JointKind2d, value: f32, teleported: bool) -> PreparedJoint2d {
    let mut record = JointRecord2d::default();
    record.desc.kind = kind;
    if matches!(kind, JointKind2d::Distance { .. }) {
        record.linear_impulse.x = -1.0;
    } else {
        record.limit_impulse = -1.0;
    }
    let mut b = BodyData2d {
        inv_mass: 1.0,
        inv_inertia: 1.0,
        teleported,
        ..Default::default()
    };
    if matches!(kind, JointKind2d::Revolute { .. }) {
        b.transform.q = Rot2::from_radians(value);
    } else {
        b.world_center = Vec2::X * value;
    }
    PreparedJoint2d::prepare(0, &record, &BodyData2d::default(), &b, 0, 1, H, 1.0)
}
#[test]
fn disabled_motors_discard_stale_warm_start() {
    let [_, hinge, slider] = limits();
    let motor = JointKind2d::Motor {
        linear_offset: Vec2::ZERO,
        angular_offset: 0.,
        max_force: 0.,
        max_torque: 0.,
        correction_factor: 0.3,
    };
    for mut kind in [hinge, slider, motor] {
        for enabled in [false, true] {
            match &mut kind {
                JointKind2d::Revolute {
                    enable_motor,
                    max_motor_torque: cap,
                    ..
                }
                | JointKind2d::Prismatic {
                    enable_motor,
                    max_motor_force: cap,
                    ..
                } => {
                    *enable_motor = enabled;
                    *cap = if enabled { 0. } else { 3.7 };
                }
                _ => {}
            }
            let mut j = cached(kind, 1.5, false);
            j.limit_impulse = 0.;
            if kind == motor {
                j.linear_impulse = Vec2::splat(2.5);
                j.angular_impulse = 0.32;
            } else {
                j.motor_impulse = 0.45;
            }
            let mut b = BodyState2d::default();
            j.warm_start(&mut BodyState2d::default(), &mut b);
            assert_eq!((b.lin_vel, b.ang_vel), (Vec2::ZERO, 0.));
            assert_eq!(
                (j.linear_impulse, j.angular_impulse, j.motor_impulse),
                (Vec2::ZERO, 0., 0.)
            );
        }
    }
}
#[test]
fn inactive_or_teleported_joint_skips_stale_warm_start() {
    for kind in limits() {
        for (value, teleported) in [(1.5, true), (1.5, false), (2.1, true), (0.9, false)] {
            let mut joint = cached(kind, value, teleported);
            let mut b = BodyState2d::default();
            joint.warm_start(&mut BodyState2d::default(), &mut b);
            assert_eq!((b.lin_vel, b.ang_vel), (Vec2::ZERO, 0.0), "{kind:?}");
            assert_eq!((joint.linear_impulse.x, joint.limit_impulse), (0.0, 0.0));
        }
    }
}
#[test]
fn release_after_integration_reverses_applied_warm_start() {
    for kind in limits() {
        let mut joint = cached(kind, 2.1, false);
        let mut a = BodyState2d::default();
        let mut b = BodyState2d::default();
        joint.warm_start(&mut a, &mut b);
        if matches!(kind, JointKind2d::Revolute { .. }) {
            assert_eq!(b.ang_vel, -1.0);
            b.delta_rot = Rot2::from_radians(-0.6);
        } else {
            assert_eq!(b.lin_vel.x, -1.0);
            b.delta_pos = -Vec2::X * 0.6;
        }
        joint.solve(&mut a, &mut b, H, false);
        assert_eq!((b.lin_vel, b.ang_vel), (Vec2::ZERO, 0.0), "{kind:?}");
        assert_eq!((joint.linear_impulse.x, joint.limit_impulse), (0.0, 0.0));
    }
}

#[test]
fn predictive_rows_reach_both_stops_and_hold_at_equality() {
    for kind in limits() {
        let angular = matches!(kind, JointKind2d::Revolute { .. });
        for sign in [-1.0, 1.0] {
            for gap in [0.5, 0.0] {
                let mut joint = cached(kind, 1.5 + sign * (0.5 - gap), true);
                let mut a = BodyState2d::default();
                let mut b = BodyState2d::default();
                if angular {
                    b.ang_vel = 120. * sign;
                } else {
                    b.lin_vel.x = 120. * sign;
                }
                for bias in [true, true, false] {
                    joint.solve(&mut a, &mut b, H, bias);
                    let v = if angular { b.ang_vel } else { b.lin_vel.x };
                    assert!((v * H - sign * gap).abs() < 1e-5, "{kind:?} {v}");
                }
            }
        }
    }
}

#[test]
fn locked_hinge_crosses_pi_by_short_arc() {
    let mut kind = limits()[1];
    if let JointKind2d::Revolute {
        lower_angle,
        upper_angle,
        ..
    } = &mut kind
    {
        *lower_angle = core::f32::consts::PI - 0.01;
        *upper_angle = *lower_angle;
    }
    let mut joint = cached(kind, -core::f32::consts::PI + 0.01, true);
    let mut b = BodyState2d::default();
    joint.solve(&mut BodyState2d::default(), &mut b, H, true);
    assert!(b.ang_vel < 0.0 && b.ang_vel > -1.2);
}

#[test]
fn long_pin_preserves_radial_stiffness_and_dissipates_energy() {
    let arm = Vec2::new(12000., 16000.);
    let inv = anchor_mass(Vec2::splat(1.), 1., 0., arm, Vec2::ZERO);
    let radial = Vec2::new(0.6, 0.8);
    let impulse = inv.mul_vec2(radial);
    assert!((impulse - radial).length() < 1e-5);
    let spin = arm.perp_dot(impulse);
    assert!((radial - impulse).length_squared() + spin * spin < 1e-4);
    let rank_one = anchor_mass(Vec2::ZERO, 1., 0., arm, Vec2::ZERO);
    let tangent = Vec2::new(-0.8, 0.6);
    assert!((rank_one.mul_vec2(tangent) * arm.length_squared() - tangent).length() < 1e-5);
}

#[test]
fn passive_hinge_obeys_angular_impulse_budget_and_stops_without_reversal() {
    let mut record = JointRecord2d::default();
    record.desc.kind = limits()[1];
    let JointKind2d::Revolute { enable_limit, .. } = &mut record.desc.kind else {
        unreachable!()
    };
    *enable_limit = false;
    assert!(rigid_pin(&record));
    record.desc = record.desc.with_max_friction_torque(2.);
    assert!(!rigid_pin(&record));
    let body = BodyData2d {
        inv_inertia: 1.,
        inv_mass: 1.,
        ..Default::default()
    };
    let h = 0.125;
    // Two equal inertias give I_eff = 1/2 and a maximum relative change of 0.5.
    for speed in [-3., -0.5, -0.125, 0., 0.125, 0.5, 3.] {
        let mut joint = PreparedJoint2d::prepare(0, &record, &body, &body, 0, 1, h, 1.);
        let mut a = BodyState2d::default();
        let mut b = BodyState2d {
            ang_vel: speed,
            ..Default::default()
        };
        for _ in 0..3 {
            joint.solve(&mut a, &mut b, h, true);
        }
        let residual = b.ang_vel - a.ang_vel;
        assert_eq!(
            residual,
            speed - baryx_foundation::math::clamp_f32(speed, -0.5, 0.5)
        );
        assert!(residual * speed >= 0. && (speed - residual).abs() * 0.5 <= 2. * h);
        assert_eq!(joint.motor_impulse, (residual - speed) * 0.5);
    }
    record.motor_impulse = -0.25;
    record.last_h = h;
    let joint = PreparedJoint2d::prepare(0, &record, &body, &body, 0, 1, h * 0.25, 1.);
    assert_eq!(joint.motor_impulse, -0.0625);
}

#[test]
fn eccentric_passive_revolute_stays_energy_passive_with_warm_start() {
    use crate::{BodyDesc2d, JointDesc2d, SolverConfig, World2d};

    let cfg = SolverConfig {
        substeps: 1,
        extra_solver_iterations: 0,
        enable_sleeping: false,
        enable_warm_starting: true,
        ..Default::default()
    };
    let mut w = World2d::try_with_config(Vec2::ZERO, cfg).unwrap();
    let pivot = w.create_body(BodyDesc2d::static_at(Vec2::ZERO)).unwrap();
    let mut desc = BodyDesc2d::dynamic_at(Vec2::new(-1.0, 0.0));
    desc.linear_damping = 0.0;
    desc.angular_damping = 0.0;
    let arm = w.create_body(desc).unwrap();
    w.set_body_mass_properties(arm, 1.0, Vec2::ZERO, 1.0)
        .unwrap();
    w.create_joint(
        JointDesc2d::revolute(pivot, arm, Vec2::ZERO, Vec2::new(1.0, 0.0))
            .with_max_friction_torque(120.0),
    )
    .unwrap();
    // Initial motion is pure rotation around the coincident pivot: v + omega x r = 0.
    w.set_body_velocity(arm, Vec2::new(0.0, -1.0), 1.0).unwrap();

    let energy = |w: &World2d| -> f64 {
        let (v, omega) = w.body_velocity(arm).unwrap();
        0.5 * ((v.x as f64).powi(2) + (v.y as f64).powi(2) + (omega as f64).powi(2))
    };
    let mut prev = energy(&w);
    for step in 0..10 {
        w.step(1.0 / 60.0).unwrap();
        let (_, omega) = w.body_velocity(arm).unwrap();
        let cur = energy(&w);
        assert!(
            omega >= -1e-5,
            "step {step}: eccentric revolute friction reversed angular velocity to {omega}"
        );
        assert!(
            cur <= prev + 1e-6,
            "step {step}: eccentric revolute friction injected energy ({prev} -> {cur})"
        );
        prev = cur;
    }
    assert!(
        prev < 1e-6,
        "eccentric revolute should brake to rest: {prev}"
    );
}
