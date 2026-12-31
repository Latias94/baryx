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
        JointKind3d::Revolute(Some((-1., 0.)), None),
    );
    joint.prepare(-arm, &a, &b, h);
    joint.solve(&mut a, &mut b, h, Phase::Push, &PathRegistry::default());
    assert!(joint.rows[3] < -10.);
    let drift = b.velocity_at(arm).length() * h;
    assert!(drift < 0.025, "anchor drift {drift} m");
    joint.solve(&mut a, &mut b, h, Phase::Relax, &PathRegistry::default());
    assert!(b.velocity_at(arm).length() < 1e-5);
}
