use super::*;
#[test]
fn corotating_rail_has_zero_impulse() {
    let mut axes = [JointAxis3d::Free; 6];
    axes[1] = JointAxis3d::Locked;
    for kind in [
        JointKind3d::Prismatic(None, None),
        JointKind3d::Generic6Dof(axes),
    ] {
        let mut a = Rigid {
            inv_mass: Vec3::splat(1.),
            inv_i: SymMat3::from_diagonal(Vec3::splat(1.)),
            ..Default::default()
        };
        a.state.ang_vel = Vec3::Z;
        let mut b = a;
        b.state.lin_vel = Vec3::Y;
        let mut j = Joint::new(Default::default(), kind);
        j.prepare(Vec3::X, &a, &b, 0.01);
        j.solve(&mut a, &mut b, 0.01, Phase::Push, &PathRegistry::default());
        assert_eq!(j.rows, [0.; 7]);
        assert_eq!(b.state.lin_vel, Vec3::Y);
    }
}
#[test]
fn angular_jacobians_match_finite_differences() {
    let q = Quat::from_axis_angle(Vec3::Y, PI * 0.5) * Quat::from_axis_angle(Vec3::X, PI * 0.5);
    let r = angular_error(Quat::IDENTITY, q);
    for e in [Vec3::X, Vec3::Y, Vec3::Z] {
        for n in [Vec3::X, Vec3::Y, Vec3::Z] {
            let h = 0.001;
            let p = Quat::from_axis_angle(n, h) * q;
            let m = Quat::from_axis_angle(n, -h) * q;
            let diff = (angular_error(Quat::IDENTITY, p) - angular_error(Quat::IDENTITY, m)).dot(e)
                / (2. * h);
            assert!(abs_f32(diff - log_gradient(r, e).dot(n)) < 0.001);
            let coordinate = |q| {
                let (swing, twist) = decompose_swing_twist_x(q);
                if e == Vec3::X {
                    2. * atan2(twist.x, twist.w)
                } else if e == Vec3::Y {
                    2. * atan2(swing.y, swing.w)
                } else {
                    2. * atan2(swing.z, swing.w)
                }
            };
            let derivative = wrap(coordinate(p) - coordinate(m)) / (2. * h);
            let (axis, scale) = coordinate_axis(Quat::IDENTITY, decompose_swing_twist_x(q).0, e);
            assert!(abs_f32(derivative * scale - axis.dot(n)) < 0.001);
            let diff = wrap(p.twist_angle(e) - m.twist_angle(e)) / (2. * h);
            assert!(abs_f32(diff - twist_gradient(q, e).dot(n)) < 0.001);
        }
    }
    assert_eq!(bounded(Vec3::X * 1e20, 3.), Vec3::X * 3.);
}
#[test]
fn opposite_limit_drops_cached_impulse() {
    for sign in [-1., 1.] {
        let mut j = Joint::new(
            Default::default(),
            JointKind3d::Prismatic(Some((-1., 1.)), None),
        );
        let mut a = Rigid::default();
        let mut b = Rigid {
            inv_mass: Vec3::splat(1.),
            ..Default::default()
        };
        j.rows[0] = sign;
        j.prepare(Vec3::X * (sign * 2.), &a, &b, 0.01);
        j.solve(&mut a, &mut b, 0.01, Phase::Warm, &PathRegistry::default());
        assert_eq!(j.rows[0], 0.);
        assert_eq!(b.state.lin_vel, Vec3::ZERO);
    }
}

#[test]
fn generic_warm_start_applies_one_physical_torque_even_at_the_pole() {
    for pole in [Vec3::Y, Vec3::Z] {
        for delta in [0., 0.00004, 0.001414, 0.002, 0.01] {
            for index in 3..6 {
                let mut axes = [JointAxis3d::Free; 6];
                axes[index] = JointAxis3d::Locked;
                let mut j = Joint::new(Default::default(), JointKind3d::Generic6Dof(axes));
                let mut a = Rigid::default();
                let mut b = Rigid {
                    rotation: Quat::from_axis_angle(pole, PI - delta),
                    inv_i: SymMat3::from_diagonal(Vec3::ONE),
                    ..Default::default()
                };
                j.prepare(Vec3::ZERO, &a, &b, 0.01);
                j.rows[index] = 1.;
                j.solve(&mut a, &mut b, 0.01, Phase::Warm, &PathRegistry::default());
                assert!(abs_f32(b.state.ang_vel.length() - 1.) < 1e-5);
            }
        }
    }
}

#[test]
fn limited_revolute_closes_offset_anchor_after_high_speed_stop() {
    let h = 1. / 240.;
    let mut a = Rigid::default();
    let mut b = Rigid {
        inv_mass: Vec3::splat(1.),
        inv_i: SymMat3::from_diagonal(Vec3::splat(4.)),
        ..Default::default()
    };
    let arm = Vec3::Y * 0.5;
    // Initially rotating about the pivot. The upper stop must remove spin
    // and correct the resulting velocity at the pivot in the same pass.
    b.state.ang_vel = Vec3::X * 96.;
    b.state.lin_vel = -b.state.ang_vel.cross(arm);
    let mut joint = Joint::new(
        JointFrame3d {
            local_anchor_b: arm,
            ..Default::default()
        },
        JointKind3d::Revolute(crate::RevoluteJoint3d {
            limits: Some((-1., 0.)),
            drive: None,
            max_friction_torque: 0.0,
        }),
    );
    joint.prepare(-arm, &a, &b, h);
    joint.solve(&mut a, &mut b, h, Phase::Push, &PathRegistry::default());
    assert!(joint.rows[3] < -10.);
    let drift = b.velocity_at(arm).length() * h;
    assert!(drift < 0.025, "anchor drift {drift} m");
    joint.solve(&mut a, &mut b, h, Phase::Relax, &PathRegistry::default());
    assert!(b.velocity_at(arm).length() < 1e-5);
}

fn friction_row(kind: JointKind3d, omega: Vec3) -> (Joint, Rigid) {
    let mut a = Rigid::default();
    let mut b = Rigid {
        inv_mass: Vec3::ONE,
        inv_i: SymMat3::from_diagonal(Vec3::ONE),
        ..Default::default()
    };
    b.state.ang_vel = omega;
    let mut j = Joint::new(Default::default(), kind);
    j.prepare(Vec3::ZERO, &a, &b, 0.25);
    j.solve(&mut a, &mut b, 0.25, Phase::Push, &PathRegistry::default());
    (j, b)
}

#[test]
fn passive_friction_unit_inertia_hold_slide_and_reclamp() {
    let r = RevoluteJoint3d::new().with_max_friction_torque(2.);
    for speed in [-2., -0.5, -0.125, 0., 0.125, 0.5, 2.] {
        for drive in [
            None,
            Some(JointDrive3d {
                speed: 3.,
                max_effort: 0.,
            }),
        ] {
            let (mut j, mut b) = friction_row(
                JointKind3d::Revolute(crate::RevoluteJoint3d { drive, ..r }),
                Vec3::X * speed,
            );
            let expected = -clamp_f32(speed, -0.5, 0.5);
            assert_eq!(j.rows[6], expected);
            assert_eq!(b.state.ang_vel.x, speed + expected);
            assert!(b.state.ang_vel.x * speed >= 0.);
            j.solve(
                &mut Rigid::default(),
                &mut b,
                0.03125,
                Phase::Warm,
                &PathRegistry::default(),
            );
            assert_eq!(j.rows[6], clamp_f32(expected, -0.0625, 0.0625));
        }
    }
    let driven = r.with_drive(JointDrive3d {
        speed: 1.,
        max_effort: 1.,
    });
    assert_eq!(
        friction_row(JointKind3d::Revolute(driven), Vec3::ZERO)
            .0
            .rows[6],
        0.25
    );
}

#[test]
fn passive_friction_swing_disk_locks_and_motor_override() {
    let solve = |st: SwingTwistJoint3d| {
        friction_row(
            JointKind3d::SwingTwist(st.with_max_friction_torque(2.)),
            Vec3::new(1., 3., 4.),
        )
    };
    let free = SwingTwistJoint3d::default();
    let (mut j, mut b) = solve(free);
    assert_eq!(j.angular, Vec3::new(-0.5, -0.3, -0.4));
    j.solve(
        &mut Rigid::default(),
        &mut b,
        0.03125,
        Phase::Warm,
        &PathRegistry::default(),
    );
    assert_eq!(j.angular, Vec3::new(-0.5, -0.3, -0.4) * 0.125);
    for (normal, plane, expected) in [
        (0., 0., Vec3::ZERO),
        (0., PI, -Vec3::Y * 0.5),
        (PI, 0., -Vec3::Z * 0.5),
    ] {
        assert_eq!(
            solve(SwingTwistJoint3d::new(normal, plane, 0., 0.))
                .0
                .angular,
            expected
        );
    }
    assert_eq!(
        solve(SwingTwistJoint3d::new(0., 0., -PI, PI)).0.angular,
        -Vec3::X * 0.5
    );
    let motor = AngularMotorSpring3d::new(0., 0., 1.);
    for twist in [false, true] {
        let off = AngularMotorSpring3d::OFF;
        let m = AngularMotor3d::position_and_velocity(
            Quat::IDENTITY,
            Vec3::new(4., 6., 8.),
            if twist { off } else { motor },
            if twist { motor } else { off },
        );
        let j = solve(free.with_motor(m)).0;
        assert_eq!(
            j.angular,
            if twist {
                Vec3::new(0.25, -0.3, -0.4)
            } else {
                Vec3::new(-0.5, 0.15, 0.2)
            }
        );
    }
}

#[test]
fn eccentric_revolute_and_off_diagonal_swing_twist_friction_stay_energy_passive() {
    use crate::{BodyDesc3d, JointDesc3d, SolverConfig, World3d};

    // 1. Eccentric 3D Revolute (1 substep, 0 extra iters, warm-starting on).
    let cfg = SolverConfig {
        substeps: 1,
        extra_solver_iterations: 0,
        enable_sleeping: false,
        enable_warm_starting: true,
        ..Default::default()
    };
    let mut w = World3d::try_with_config(Vec3::ZERO, cfg).unwrap();
    let pivot = w.create_body(BodyDesc3d::static_at(Vec3::ZERO)).unwrap();
    let mut desc = BodyDesc3d::dynamic_at(Vec3::new(0.0, -1.0, 0.0));
    desc.linear_damping = 0.0;
    desc.angular_damping = 0.0;
    desc.apply_gyroscopic_force = false;
    let arm = w.create_body(desc).unwrap();
    w.set_body_mass_properties(arm, 1.0, Vec3::ZERO, SymMat3::from_diagonal(Vec3::ONE))
        .unwrap();
    let frame = JointFrame3d {
        local_anchor_a: Vec3::ZERO,
        local_anchor_b: Vec3::new(0.0, 1.0, 0.0),
        local_rot_a: Quat::IDENTITY,
        local_rot_b: Quat::IDENTITY,
    };
    w.create_joint(
        JointDesc3d::revolute(pivot, arm, frame, None, None).with_max_friction_torque(120.0),
    )
    .unwrap();
    // omega = +X, r_b = +Y => omega x r_b = +Z, so v = -Z gives zero pivot velocity.
    w.set_body_velocity(arm, Vec3::new(0.0, 0.0, -1.0), Vec3::new(1.0, 0.0, 0.0))
        .unwrap();
    let rev_energy = |w: &World3d| -> f64 {
        let (v, omega) = w.body_velocity(arm).unwrap();
        0.5 * (v.dot(v) as f64 + omega.dot(omega) as f64)
    };
    let mut prev = rev_energy(&w);
    for step in 0..10 {
        w.step(1.0 / 60.0).unwrap();
        let (_, omega) = w.body_velocity(arm).unwrap();
        let cur = rev_energy(&w);
        assert!(
            omega.x >= -1e-5,
            "step {step}: eccentric 3D revolute reversed omega.x = {}",
            omega.x
        );
        assert!(
            cur <= prev + 1e-6,
            "step {step}: eccentric 3D revolute injected energy ({prev} -> {cur})"
        );
        prev = cur;
    }
    assert!(prev < 1e-6, "eccentric 3D revolute should stop: {prev}");

    // 2. Off-diagonal inertia 3D SwingTwist (exact Audit A counterexample).
    let inv_i = SymMat3 {
        xx: 1.0,
        xy: 0.8,
        xz: 0.0,
        yy: 1.0,
        yz: 0.0,
        zz: 0.2,
    };
    // Exact inverse of `inv_i`: det(upper 2x2) = 1 - 0.64 = 0.36.
    let inertia = SymMat3 {
        xx: 1.0 / 0.36,
        xy: -0.8 / 0.36,
        xz: 0.0,
        yy: 1.0 / 0.36,
        yz: 0.0,
        zz: 5.0,
    };
    let mut a = Rigid::default();
    let mut b = Rigid {
        inv_mass: Vec3::ONE,
        inv_i,
        rotation: Quat::IDENTITY,
        state: BodyState3d {
            ang_vel: Vec3::new(0.0, 1.0, 0.0),
            ..Default::default()
        },
    };
    let mut j = Joint::new(
        JointFrame3d::default(),
        JointKind3d::SwingTwist(SwingTwistJoint3d::default().with_max_friction_torque(120.0)),
    );
    let h = 1.0 / 60.0;
    let paths = PathRegistry::default();
    let ke = |omega: Vec3| -> f64 {
        let i_w = inertia.mul_vec3(omega);
        0.5 * (omega.x as f64 * i_w.x as f64
            + omega.y as f64 * i_w.y as f64
            + omega.z as f64 * i_w.z as f64)
    };
    let mut prev_ke = ke(b.state.ang_vel);
    for step in 0..10 {
        j.prepare(Vec3::ZERO, &a, &b, h);
        j.solve(&mut a, &mut b, h, Phase::Warm, &paths);
        j.solve(&mut a, &mut b, h, Phase::Push, &paths);
        j.solve(&mut a, &mut b, h, Phase::Relax, &paths);
        let cur_ke = ke(b.state.ang_vel);
        assert!(
            cur_ke <= prev_ke + 1e-5,
            "step {step}: off-diagonal SwingTwist friction injected energy ({prev_ke} -> {cur_ke}), w={:?}",
            b.state.ang_vel
        );
        prev_ke = cur_ke;
    }
    assert!(
        prev_ke < 1e-6,
        "off-diagonal SwingTwist should brake cleanly to rest: {prev_ke}"
    );
}
