use super::*;

#[test]
fn joint_breakability_tracks_each_public_threshold() {
    let joint = JointDesc3d::fixed(
        BodyId::from_raw(0, 1),
        BodyId::from_raw(1, 1),
        JointFrame3d::default(),
    );
    assert!(!joint.breakable());
    assert!(joint.with_break_force(1.).breakable());
    assert!(joint.with_break_torque(1.).breakable());
    assert!(joint.with_break_impulse(1.).breakable());
}

#[test]
fn spherical_respects_partially_locked_translation() {
    for bits in 1..=7 {
        let mut w = world(Vec3::ZERO);
        let a = w.create_body(BodyDesc3d::static_at(Vec3::ZERO)).unwrap();
        let mut d = BodyDesc3d::dynamic_at(Vec3::splat(0.25));
        d.locked_axes = LockedAxes3d(bits);
        let (b, _) = add(&mut w, d, unit());
        w.create_joint(JointDesc3d::spherical(a, b, JointFrame3d::default()))
            .unwrap();
        tick(&mut w, 60);
        let p = pos(&w, b);
        for (bit, value) in [(1, p.x), (2, p.y), (4, p.z)] {
            if bits & bit == 0 {
                assert!(abs_f32(value) < 0.001, "locks {bits}, pose {p:?}");
            } else {
                assert_eq!(value, 0.25);
            }
        }
    }
}

#[test]
fn joint_families() {
    use JointKind3d::*;
    for kind in [
        Spherical,
        Distance(1., 1.),
        Revolute(baryx_3d::RevoluteJoint3d {
            limits: Some((3., -3.)),
            drive: None,
            max_friction_torque: 0.0,
        }),
        Prismatic(Some((-0.5, 0.5)), None),
        Fixed,
        Motor(Vec3::X, Vec3::ZERO, 100., 1.),
        Generic6Dof([JointAxis3d::Locked; 6]),
    ] {
        let mut w = world(Vec3::ZERO);
        let a = w.create_body(BodyDesc3d::static_at(Vec3::ZERO)).unwrap();
        let mut d = BodyDesc3d::dynamic_at(Vec3::Y * 0.25);
        if matches!(kind, Revolute(..)) {
            d.rotation = Quat::from_axis_angle(Vec3::X, 3.13);
            d.angular_velocity = Vec3::X;
        }
        let (b, _) = add(&mut w, d, unit());
        w.create_joint(JointDesc3d::new(a, b, JointFrame3d::default(), kind))
            .unwrap();
        tick(&mut w, 90);
        let p = pos(&w, b);
        match kind {
            Distance(..) => assert!(abs_f32(p.length() - 1.) < 0.01),
            Motor(..) => assert!(p.x > 1.),
            Revolute(..) => {
                let angle = w.body_transform(b).unwrap().q.twist_angle(Vec3::X);
                assert!(abs_f32(angle) >= 2.99 && p.length() < 0.01, "{angle}");
            }
            _ => assert!(p.length() < 0.01, "{kind:?} {p:?}"),
        }
    }
}
#[test]
fn mini_joint_grid() {
    let mut w = world(Vec3::Y * (-9.81));
    let mut ids = Vec::new();
    let mut joints = Vec::new();
    for y in 0..4 {
        for x in 0..4 {
            let p = Vec3::new(x as f32, -(y as f32), 0.);
            let mut d = if y == 0 {
                BodyDesc3d::static_at(p)
            } else {
                BodyDesc3d::dynamic_at(p)
            };
            if x == 3 && y == 3 {
                d.extra_solver_iterations = 3;
            }
            let (b, _) = add(
                &mut w,
                d,
                ShapeDesc3d::new(Shape3d::Sphere(Sphere3d::try_new(0.1).unwrap())),
            );
            for (offset, n, yes) in [(1, Vec3::X, x > 0), (4, -Vec3::Y, y > 0)] {
                if yes {
                    let a = ids[ids.len() - offset];
                    let f = JointFrame3d {
                        local_anchor_a: n * 0.5,
                        local_anchor_b: n * (-0.5),
                        ..Default::default()
                    };
                    w.create_joint(JointDesc3d::spherical(a, b, f)).unwrap();
                    joints.push((a, b, n));
                }
            }
            ids.push(b);
        }
    }
    tick(&mut w, 120);
    for (a, b, n) in joints {
        let qa = w.body_transform(a).unwrap().q;
        let qb = w.body_transform(b).unwrap().q;
        let e = (pos(&w, b) - pos(&w, a)) - (qa.rotate(n) + qb.rotate(n)) * 0.5;
        assert!(e.length() < 0.01, "{e:?}");
    }
}

fn one_step_world(mode: SimdMode) -> World3d {
    World3d::try_with_config(
        Vec3::ZERO,
        SolverConfig {
            substeps: 1,
            simd_mode: mode,
            ..Default::default()
        },
    )
    .unwrap()
}

#[test]
fn rank_one_spherical_and_invalid_lane_are_isolated() {
    let run = |mode| {
        let mut w = one_step_world(mode);
        let ground = w.create_body(BodyDesc3d::static_at(Vec3::ZERO)).unwrap();
        // Locked translation and only Z free give K = [[9,-3,0],[-3,1,0],[0,0,0]].
        let arm = Vec3::new(1., 3., 0.);
        let mut ids = Vec::new();
        for i in 0..9 {
            let p = Vec3::X * (i as f32 * 3.);
            let mut body = BodyDesc3d::dynamic_at(p);
            body.locked_axes = LockedAxes3d(7 | 8 | 16);
            body.angular_velocity = Vec3::Z;
            let (b, _) = add(&mut w, body, unit());
            w.set_body_mass_properties(b, 1., Vec3::ZERO, SymMat3::from_diagonal(Vec3::splat(1.)))
                .unwrap();
            w.create_joint(JointDesc3d::spherical(
                ground,
                b,
                JointFrame3d {
                    local_anchor_a: p + arm,
                    local_anchor_b: arm,
                    ..Default::default()
                },
            ))
            .unwrap();
            ids.push(b);
        }
        let mut moving = BodyDesc3d::dynamic_at(-Vec3::X * 3.);
        moving.linear_velocity = Vec3::Y;
        let (a, _) = add(&mut w, moving, unit());
        moving.position = -Vec3::X * 6.;
        let (b, _) = add(&mut w, moving, unit());
        w.create_joint(JointDesc3d::spherical(
            ground,
            a,
            JointFrame3d {
                local_anchor_b: Vec3::X * 1e38,
                ..Default::default()
            },
        ))
        .unwrap();
        w.create_joint(JointDesc3d::spherical(
            a,
            b,
            JointFrame3d {
                local_anchor_a: -Vec3::X * 3.,
                ..Default::default()
            },
        ))
        .unwrap();
        tick(&mut w, 1);
        assert_eq!(w.events().quarantined.len(), 1);
        assert_eq!(w.events().quarantined[0].body_id, a);
        assert_eq!(w.body_velocity(b).unwrap().0, Vec3::Y);
        for id in ids {
            assert!(w.body_velocity(id).unwrap().1.length() < 1e-4);
        }
        digest(&w)
    };
    let expected = run(SimdMode::Scalar4);
    for mode in [SimdMode::Wide4, SimdMode::Auto] {
        assert_eq!(run(mode), expected);
    }
}

#[test]
fn off_center_motor_brakes_after_applying_linear_impulse() {
    let mut w = one_step_world(SimdMode::Auto);
    let a = w.create_body(BodyDesc3d::static_at(Vec3::ZERO)).unwrap();
    let mut d = BodyDesc3d::dynamic_at(Vec3::ZERO);
    d.locked_axes = LockedAxes3d(7 | 8 | 16);
    d.angular_velocity = Vec3::Z * 3.;
    let (b, _) = add(&mut w, d, unit());
    w.create_joint(JointDesc3d::new(
        a,
        b,
        JointFrame3d {
            local_anchor_b: Vec3::X,
            ..Default::default()
        },
        JointKind3d::Motor(Vec3::ZERO, Vec3::ZERO, 1e5, 1e5),
    ))
    .unwrap();
    for _ in 0..6 {
        tick(&mut w, 1);
        assert!(w.body_velocity(b).unwrap().1.length() < 1e-5);
    }
}

#[test]
fn corotating_rail_tail_and_drive_edits_match_all_widths() {
    let run = |mode| {
        let mut w = one_step_world(mode);
        #[cfg(target_arch = "x86_64")]
        if mode == SimdMode::Avx2 && std::is_x86_feature_detected!("avx2") {
            assert_eq!(w.provenance().simd_lanes, 8);
        }
        let mut rails = Vec::new();
        for i in 0..9 {
            let mut d = BodyDesc3d::dynamic_at(Vec3::X * (i as f32 * 4.));
            d.angular_velocity = Vec3::Z;
            let a = add(&mut w, d, unit()).0;
            d.position += Vec3::X;
            d.linear_velocity = Vec3::Y;
            let b = add(&mut w, d, unit()).0;
            let rail = w
                .create_joint(JointDesc3d::prismatic(a, b, Default::default(), None, None))
                .unwrap();
            rails.push((a, b, rail));
        }
        tick(&mut w, 1);
        // Only Push affects this pose. The transverse speed must include
        // the derivative of the rail direction attached to A.
        for &(a, b, _) in &rails {
            assert_eq!(pos(&w, a).y, 0.);
            assert_eq!(pos(&w, b).y, DT);
        }
        let mut frames = vec![digest(&w)];
        for enabled in [true, false] {
            for &(_, _, id) in rails.iter().step_by(2) {
                w.set_joint_drive(
                    id,
                    enabled.then_some(JointDrive3d {
                        speed: 1.,
                        max_effort: 5.,
                    }),
                )
                .unwrap();
                w.set_joint_limits(id, enabled.then_some((-0.5, 1.)))
                    .unwrap();
            }
            tick(&mut w, 2);
            frames.push(digest(&w));
        }
        frames
    };
    let expected = run(SimdMode::Scalar4);
    for mode in [
        SimdMode::Wide4,
        SimdMode::Auto,
        #[cfg(target_arch = "x86_64")]
        SimdMode::Avx2,
    ] {
        assert_eq!(run(mode), expected);
    }
}

#[test]
fn coincident_distance_predicts_upper_stop_along_motion() {
    let mut w = one_step_world(SimdMode::Auto);
    let a = w.create_body(BodyDesc3d::static_at(Vec3::ZERO)).unwrap();
    let mut d = BodyDesc3d::dynamic_at(Vec3::ZERO);
    d.linear_velocity = Vec3::new(0., 30., 40.);
    let (b, _) = add(&mut w, d, unit());
    w.create_joint(JointDesc3d::distance(a, b, Default::default(), 0., 0.25))
        .unwrap();
    tick(&mut w, 1);
    assert!((pos(&w, b) - Vec3::new(0., 0.15, 0.2)).length() < 1e-5);
}

#[test]
fn full_turn_limits_do_not_brake_at_branch_cut() {
    use std::f32::consts::PI;
    let mut axes = [JointAxis3d::Free; 6];
    axes[3] = JointAxis3d::Limited(-PI, PI);
    for kind in [
        JointKind3d::Revolute(baryx_3d::RevoluteJoint3d {
            limits: Some((-PI, PI)),
            drive: None,
            max_friction_torque: 0.0,
        }),
        JointKind3d::Generic6Dof(axes),
    ] {
        let mut w = one_step_world(SimdMode::Auto);
        let a = w.create_body(BodyDesc3d::static_at(Vec3::ZERO)).unwrap();
        let mut d = BodyDesc3d::dynamic_at(Vec3::ZERO);
        d.rotation = Quat::from_axis_angle(Vec3::X, PI - 0.001);
        d.angular_velocity = Vec3::X * 3.;
        let (b, _) = add(&mut w, d, unit());
        w.create_joint(JointDesc3d::new(a, b, Default::default(), kind))
            .unwrap();
        tick(&mut w, 1);
        assert_eq!(w.body_velocity(b).unwrap().1, d.angular_velocity);
    }
}

#[test]
fn cold_substeps_match_fresh_joint_sweeps() {
    for kind in [JointKind3d::Fixed, JointKind3d::Spherical] {
        let run = |steps| {
            let mut w = World3d::try_with_config(
                Vec3::ZERO,
                SolverConfig {
                    substeps: steps,
                    enable_warm_starting: false,
                    ..Default::default()
                },
            )
            .unwrap();
            let mut parent = w.create_body(BodyDesc3d::static_at(Vec3::ZERO)).unwrap();
            for i in 1..=3 {
                let mut d = BodyDesc3d::dynamic_at(Vec3::X * (i as f32 * 2.));
                d.linear_velocity = Vec3::X * (i as f32);
                let (id, _) = add(&mut w, d, unit());
                w.create_joint(JointDesc3d::new(
                    parent,
                    id,
                    JointFrame3d {
                        local_anchor_a: Vec3::X * 2.,
                        ..Default::default()
                    },
                    kind,
                ))
                .unwrap();
                parent = id;
            }
            for _ in 0..4 / steps {
                w.step(DT * steps as f32 / 4.).unwrap();
            }
            w.body_velocity(parent).unwrap().0
        };
        let (a, b) = (run(1), run(4));
        assert!((a - b).length() < 1e-4, "{kind:?} {a:?} {b:?}");
    }
}

#[test]
fn extreme_anchor_inverse_overflow_falls_back_without_quarantine() {
    for mode in [SimdMode::Scalar4, SimdMode::Wide4, SimdMode::Auto] {
        for joint in [JointDesc3d::spherical, JointDesc3d::fixed, |a, b, f| {
            JointDesc3d::revolute(a, b, f, None, None)
        }] {
            let mut w = one_step_world(mode);
            let mut desc = BodyDesc3d::dynamic_at(Vec3::ZERO);
            desc.locked_axes = LockedAxes3d(6);
            let other = w.create_body(desc).unwrap();
            let body = w.create_body(BodyDesc3d::default()).unwrap();
            // K = diag(1.01e-35,1e-37,1e-37). Its inverse is representable
            // but inv_scale / det exceeds f32::MAX before cofactor scaling.
            for (id, mass) in [(other, 1e35), (body, 1e37)] {
                w.set_body_mass_properties(
                    id,
                    mass,
                    Vec3::ZERO,
                    SymMat3::from_diagonal(Vec3::splat(1.)),
                )
                .unwrap();
            }
            w.create_joint(joint(other, body, JointFrame3d::default()))
                .unwrap();
            tick(&mut w, 1);
            assert!(w.events().quarantined.is_empty());
            assert_eq!(w.body_velocity(body), Some((Vec3::ZERO, Vec3::ZERO)));
        }
    }
}
