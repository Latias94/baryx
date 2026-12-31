use super::*;

fn three_link_arm(limits: Option<(f32, f32)>) -> ArticulationTree {
    let mut tree = ArticulationTree::new(Base::Fixed, Transform3::IDENTITY).unwrap();
    let body = LinkBody::from_diagonal(1.5, Vec3::new(0.5, 0.0, 0.0), Vec3::splat(0.15));
    for i in 0..3 {
        let parent = i;
        let rest = Transform3 {
            p: if i == 0 {
                Vec3::ZERO
            } else {
                Vec3::new(1.0, 0.0, 0.0)
            },
            q: Quat::IDENTITY,
        };
        tree.add_link(
            parent,
            rest,
            body,
            ArticulationJoint::Revolute {
                axis: Vec3::Z,
                limits,
                drive: None,
            },
            JointState::default(),
        )
        .unwrap();
    }
    tree
}

#[test]
fn rnea_gravity_and_inverse_dynamics_match_analytical_and_aba() {
    let g = Vec3::new(0.0, -9.81, 0.0);
    let mut tree = three_link_arm(None);
    assert_eq!(tree.dof_count(), 3);
    let mut tau_g = [0.0f32; 3];
    tree.compute_generalized_gravity_force(g, &mut tau_g)
        .unwrap();
    // Analytical cantilever static moments for 3 links of m=1.5, L=1.0, com=0.5:
    // tau3 = 1.5 * 9.81 * 0.5 = 7.3575
    // tau2 = 1.5 * 9.81 * (0.5 + 1.5) = 29.43
    // tau1 = 1.5 * 9.81 * (0.5 + 1.5 + 2.5) = 66.2175
    assert!(abs_f32(tau_g[2] - 7.3575) < 1e-4, "{tau_g:?}");
    assert!(abs_f32(tau_g[1] - 29.43) < 1e-4, "{tau_g:?}");
    assert!(abs_f32(tau_g[0] - 66.2175) < 1e-4, "{tau_g:?}");

    // Move to non-zero poses and velocities and check RNEA == g + C and RNEA/ABA roundtrip.
    tree.set_joint_state(
        1,
        JointState {
            position: 0.4,
            velocity: Vec3::X * 1.2,
            ..Default::default()
        },
    )
    .unwrap();
    tree.set_joint_state(
        2,
        JointState {
            position: -0.7,
            velocity: Vec3::X * -0.9,
            ..Default::default()
        },
    )
    .unwrap();
    tree.set_joint_state(
        3,
        JointState {
            position: 0.3,
            velocity: Vec3::X * 1.7,
            ..Default::default()
        },
    )
    .unwrap();
    tree.set_joint_dynamics(
        1,
        ArticulationJointDynamics {
            armature: 0.25,
            damping: 0.0,
            friction: 0.0,
        },
    )
    .unwrap();

    let mut g_vec = [0.0f32; 3];
    let mut c_vec = [0.0f32; 3];
    let mut id0 = [0.0f32; 3];
    tree.compute_generalized_gravity_force(g, &mut g_vec)
        .unwrap();
    tree.compute_coriolis_and_centrifugal_force(&mut c_vec)
        .unwrap();
    tree.compute_inverse_dynamics(g, None, &mut id0).unwrap();
    for i in 0..3 {
        assert!(
            abs_f32(id0[i] - (g_vec[i] + c_vec[i])) < 1e-4,
            "idx {i}: id0={} g={} c={}",
            id0[i],
            g_vec[i],
            c_vec[i]
        );
    }

    // Exact RNEA -> ABA roundtrip: apply tau = RNEA(qdd_target), verify ABA recovers qdd_target.
    let qdd_target = [1.5f32, -2.25, 3.1];
    let mut tau_req = [0.0f32; 3];
    tree.compute_inverse_dynamics(g, Some(&qdd_target), &mut tau_req)
        .unwrap();
    for (i, &tau) in tau_req.iter().enumerate() {
        tree.set_joint_feedforward_torque(i + 1, Vec3::X * tau)
            .unwrap();
    }
    tree.prepare(1.0 / 60.0, g, false).unwrap();
    tree.solve().unwrap();
    for (i, &expected) in qdd_target.iter().enumerate() {
        let actual = tree.work[i + 1].qdd[0] as f32;
        assert!(
            abs_f32(actual - expected) < 1e-4,
            "joint {}: aba qdd={actual} expected={expected}",
            i + 1
        );
    }
}

#[test]
fn gravity_compensation_holds_three_link_arm_horizontal_120_ticks() {
    let g = Vec3::new(0.0, -9.81, 0.0);
    let mut tree = three_link_arm(None);
    tree.set_gravity_compensation(1.0).unwrap();
    let initial_tip = tree
        .link_world_pose(3)
        .unwrap()
        .transform_point(Vec3::new(1.0, 0.0, 0.0));
    for _ in 0..120 {
        tree.substep(1.0 / 60.0, g).unwrap();
    }
    let final_tip = tree
        .link_world_pose(3)
        .unwrap()
        .transform_point(Vec3::new(1.0, 0.0, 0.0));
    let sag = (final_tip - initial_tip).length();
    assert!(sag < 1e-4, "arm tip sag {sag} m exceeded 1e-4 m");
}

#[test]
fn free_floating_tree_conserves_momentum_and_energy() {
    let root_body = LinkBody::from_diagonal(5.0, Vec3::ZERO, Vec3::new(0.8, 1.0, 0.9));
    let mut tree = ArticulationTree::new(Base::Floating(root_body), Transform3::IDENTITY).unwrap();
    let arm_body = LinkBody::from_diagonal(1.2, Vec3::new(0.4, 0.0, 0.0), Vec3::splat(0.12));
    let l1 = tree
        .add_link(
            0,
            Transform3 {
                p: Vec3::new(0.3, 0.1, 0.0),
                q: Quat::IDENTITY,
            },
            arm_body,
            ArticulationJoint::Spherical {
                swing_limit: None,
                twist_limit: None,
                drive: None,
            },
            JointState {
                velocity: Vec3::new(0.8, -0.5, 0.6),
                ..Default::default()
            },
        )
        .unwrap();
    tree.add_link(
        l1,
        Transform3 {
            p: Vec3::new(0.8, 0.0, 0.0),
            q: Quat::IDENTITY,
        },
        arm_body,
        ArticulationJoint::Revolute {
            axis: Vec3::Z,
            limits: None,
            drive: None,
        },
        JointState {
            position: 0.35,
            velocity: Vec3::X * -1.1,
            ..Default::default()
        },
    )
    .unwrap();
    tree.set_base_state(
        Transform3::IDENTITY,
        SpatialVec6 {
            angular: Vec3::new(0.4, -0.6, 0.3),
            linear: Vec3::new(0.5, -0.2, 0.3),
        },
    )
    .unwrap();

    let p0 = tree.total_spatial_momentum(Vec3::ZERO).unwrap();
    let e0 = tree.total_mechanical_energy(Vec3::ZERO).unwrap();
    assert!(e0 > 0.1);
    let dt = 1.0 / 240.0;
    for _ in 0..240 {
        tree.substep(dt, Vec3::ZERO).unwrap();
    }
    let p1 = tree.total_spatial_momentum(Vec3::ZERO).unwrap();
    let e1 = tree.total_mechanical_energy(Vec3::ZERO).unwrap();
    let ang_drift = (p1.angular - p0.angular).length() / max_f32(p0.angular.length(), 1e-6);
    let lin_drift = (p1.linear - p0.linear).length() / max_f32(p0.linear.length(), 1e-6);
    let energy_drift = abs_f64(e1 - e0) / e0;
    assert!(ang_drift < 1e-3, "angular momentum drift {ang_drift}");
    assert!(lin_drift < 1e-4, "linear momentum drift {lin_drift}");
    assert!(
        energy_drift < 0.01,
        "mechanical energy drift {energy_drift}"
    );
}

#[test]
fn multibody_ik_converges_three_link_arm_within_limits() {
    let mut tree = three_link_arm(Some((-1.4, 1.4)));
    let target_pos = Vec3::new(1.6, 1.35, 0.0);
    let mut deltas = [0.0f32; 3];
    let res = tree
        .solve_ik_target(
            IkTarget3d::position(3, Vec3::new(1.0, 0.0, 0.0), target_pos),
            IkSettings3d {
                damping: 0.05,
                max_iterations: 64,
                max_step: 0.4,
                position_tolerance: 1e-4,
                orientation_tolerance: 1e-3,
                allow_floating_base: false,
                apply_to_tree: true,
            },
            Some(&mut deltas),
        )
        .unwrap();
    assert!(res.converged, "IK did not converge: {res:?}");
    assert!(res.position_error < 1e-3, "IK err {}", res.position_error);
    for i in 1..=3 {
        let q = tree.joint_state(i).unwrap().position;
        assert!(
            (-1.4001..=1.4001).contains(&q),
            "joint {i} out of limits: {q}"
        );
        assert!(abs_f32(q - deltas[i - 1]) < 1e-5);
    }
    let tip = tree
        .link_world_pose(3)
        .unwrap()
        .transform_point(Vec3::new(1.0, 0.0, 0.0));
    assert!((tip - target_pos).length() < 1e-3);
}

#[test]
fn soft_limits_decelerate_smoothly_without_velocity_spike() {
    let build = |soft: ArticulationSoftLimit| {
        let mut tree = ArticulationTree::new(Base::Fixed, Transform3::IDENTITY).unwrap();
        let body = LinkBody::from_diagonal(1.0, Vec3::new(0.5, 0.0, 0.0), Vec3::splat(0.1));
        tree.add_link(
            0,
            Transform3::IDENTITY,
            body,
            ArticulationJoint::Revolute {
                axis: Vec3::Z,
                limits: Some((-0.5, 0.5)),
                drive: None,
            },
            JointState {
                position: 0.4,
                velocity: Vec3::X * 6.0,
                ..Default::default()
            },
        )
        .unwrap();
        tree.set_joint_soft_limit(1, soft).unwrap();
        tree
    };
    let mut hard = build(ArticulationSoftLimit::HARD);
    let mut soft = build(ArticulationSoftLimit::new(250.0, 20.0));
    let dt = 1.0 / 120.0;
    let mut max_dv_hard = 0.0f32;
    let mut max_dv_soft = 0.0f32;
    let mut prev_h = hard.joint_state(1).unwrap().velocity.x;
    let mut prev_s = soft.joint_state(1).unwrap().velocity.x;
    let mut max_soft_q = 0.0f32;
    for _ in 0..120 {
        hard.substep(dt, Vec3::ZERO).unwrap();
        soft.substep(dt, Vec3::ZERO).unwrap();
        let vh = hard.joint_state(1).unwrap().velocity.x;
        let vs = soft.joint_state(1).unwrap().velocity.x;
        max_dv_hard = max_f32(max_dv_hard, abs_f32(vh - prev_h));
        max_dv_soft = max_f32(max_dv_soft, abs_f32(vs - prev_s));
        prev_h = vh;
        prev_s = vs;
        max_soft_q = max_f32(max_soft_q, soft.joint_state(1).unwrap().position);
    }
    // Soft limit briefly overshoots compliantly and rebounds cleanly with far smaller single-tick dv spike.
    assert!(
        max_soft_q > 0.501,
        "expected compliant overshoot, got {max_soft_q}"
    );
    assert!(
        max_dv_soft < max_dv_hard * 0.5,
        "soft max dv {max_dv_soft} should be well below hard max dv {max_dv_hard}"
    );
    let final_q = soft.joint_state(1).unwrap().position;
    assert!(final_q <= 0.52, "soft limit failed to rebound: {final_q}");
}

#[test]
fn spherical_soft_twist_pi_crossing_continuity_and_exact_unnormalized_gradient() {
    // 1. Crossing +pi on twist_limit = [-0.1, 3.14] stays continuous and bounded in energy.
    let mut tree = ArticulationTree::new(Base::Fixed, Transform3::IDENTITY).unwrap();
    let body = LinkBody::from_diagonal(1.0, Vec3::ZERO, Vec3::splat(0.2));
    tree.add_link(
        0,
        Transform3::IDENTITY,
        body,
        ArticulationJoint::Spherical {
            swing_limit: Some(0.0),
            twist_limit: Some((-0.1, PI - 0.0015)),
            drive: None,
        },
        JointState {
            orientation: Quat::from_axis_angle(Vec3::X, 3.05),
            velocity: Vec3::new(4.0, 0.0, 0.0),
            ..Default::default()
        },
    )
    .unwrap();
    tree.set_joint_soft_limit(1, ArticulationSoftLimit::new(200.0, 8.0))
        .unwrap();
    let e0 = tree.total_mechanical_energy(Vec3::ZERO).unwrap();
    let mut crossed_pi = false;
    let mut prev_branch = tree.soft_twist_branch[1].unwrap();
    let dt = 1.0 / 120.0;
    for _ in 0..180 {
        tree.substep(dt, Vec3::ZERO).unwrap();
        let branch = tree.soft_twist_branch[1].unwrap();
        assert!(
            abs_f32(branch - prev_branch) < 0.15,
            "discontinuous twist branch jump: prev={prev_branch} now={branch}"
        );
        prev_branch = branch;
        if branch > PI {
            crossed_pi = true;
        }
        let ke = tree.total_mechanical_energy(Vec3::ZERO).unwrap();
        assert!(
            ke <= e0 + 0.05,
            "energy spiked across +-pi crossing: ke={ke} e0={e0} branch={branch}"
        );
    }
    assert!(crossed_pi, "expected twist to compliantly overshoot +pi");
    let final_branch = tree.soft_twist_branch[1].unwrap();
    assert!(
        (-0.15..=PI).contains(&final_branch),
        "expected twist to rebound into legal range [-0.1, pi], got {final_branch}"
    );

    // 2. Exact unnormalized twist gradient at 120 deg swing has magnitude 1/cos(60 deg) = 2.0.
    let swing_120 = Quat::from_axis_angle(Vec3::Y, 2.0 * PI / 3.0);
    let twist_06 = Quat::from_axis_angle(Vec3::X, 0.6);
    let q = (swing_120 * twist_06).normalize().canonical_hemisphere();
    let grad = safe_twist_gradient(q).unwrap();
    let grad_norm = sqrt_f64(grad[0] * grad[0] + grad[1] * grad[1] + grad[2] * grad[2]);
    assert!(
        abs_f64(grad_norm - 2.0) < 1e-4,
        "expected twist gradient norm 2.0 at 120 deg swing, got {grad_norm}"
    );

    // Verify torque applied by Work::soft_limit scales with unnormalized gradient (2x unit axis).
    let mut w = Work::default();
    let joint = ArticulationJoint::Spherical {
        swing_limit: None,
        twist_limit: Some((-0.5, 0.5)),
        drive: None,
    };
    let state = JointState {
        orientation: q,
        velocity: Vec3::ZERO,
        ..Default::default()
    };
    w.soft_limit(
        joint,
        state,
        dt,
        ArticulationSoftLimit::new(100.0, 0.0),
        Some(0.6),
    );
    let tau_norm = sqrt_f64(
        w.passive_tau[0] * w.passive_tau[0]
            + w.passive_tau[1] * w.passive_tau[1]
            + w.passive_tau[2] * w.passive_tau[2],
    );
    // k * (0.6 - 0.5) * |grad| = 100 * 0.1 * 2.0 = 20.0 N m
    assert!(
        abs_f64(tau_norm - 20.0) < 0.05,
        "expected ~20 N m restoring torque at 120 deg swing, got {tau_norm}"
    );
}

#[test]
fn soft_limit_predictive_first_crossing_is_passive_for_undamped_boundary_start() {
    let mut tree = ArticulationTree::new(Base::Fixed, Transform3::IDENTITY).unwrap();
    let body = LinkBody::from_diagonal(1.0, Vec3::ZERO, Vec3::splat(0.1));
    tree.add_link(
        0,
        Transform3::IDENTITY,
        body,
        ArticulationJoint::Prismatic {
            axis: Vec3::X,
            limits: Some((-0.5, 0.5)),
            drive: None,
        },
        JointState {
            position: 0.5,
            velocity: Vec3::new(1.0, 0.0, 0.0),
            ..Default::default()
        },
    )
    .unwrap();
    let k = 400.0f32;
    tree.set_joint_soft_limit(1, ArticulationSoftLimit::new(k, 0.0))
        .unwrap();
    let dt = 1.0 / 60.0;
    let e0 = 0.5 * 1.0 * 1.0_f64;
    tree.substep(dt, Vec3::ZERO).unwrap();
    let js = tree.joint_state(1).unwrap();
    assert!(
        js.velocity.x < 1.0 - 1e-3,
        "expected immediate implicit deceleration on first crossing step, got v={}",
        js.velocity.x
    );
    let overshoot = max_f64(0.0, js.position as f64 - 0.5);
    let e1 = 0.5 * (js.velocity.x as f64).powi(2) + 0.5 * (k as f64) * overshoot * overshoot;
    assert!(
        e1 <= e0 + 1e-6,
        "undamped boundary crossing gained energy: e0={e0} e1={e1}"
    );
}

#[test]
fn soft_limit_lifecycle_drive_update_hard_clamp_locked_axes_sleep_and_binary_roundtrip() {
    use crate::{DigestMode, World3d};

    let mut tree = ArticulationTree::new(Base::Fixed, Transform3::IDENTITY).unwrap();
    let body = LinkBody::from_diagonal(1.0, Vec3::new(0.5, 0.0, 0.0), Vec3::splat(0.15));
    // Link 1: soft-limited revolute
    tree.add_link(
        0,
        Transform3::IDENTITY,
        body,
        ArticulationJoint::Revolute {
            axis: Vec3::Z,
            limits: Some((-0.5, 0.5)),
            drive: None,
        },
        JointState::default(),
    )
    .unwrap();
    // Link 2: soft-limited spherical with locked swing=0 and twist in [-0.1, 3.14]
    tree.add_link(
        1,
        Transform3 {
            p: Vec3::new(1.0, 0.0, 0.0),
            q: Quat::IDENTITY,
        },
        body,
        ArticulationJoint::Spherical {
            swing_limit: Some(0.0),
            twist_limit: Some((-0.1, PI - 0.0015)),
            drive: None,
        },
        JointState {
            orientation: Quat::from_axis_angle(Vec3::X, 3.05),
            velocity: Vec3::new(3.5, 0.0, 0.0),
            ..Default::default()
        },
    )
    .unwrap();
    // Link 3: locked revolute (lo == hi) with soft limit enabled
    tree.add_link(
        2,
        Transform3 {
            p: Vec3::new(1.0, 0.0, 0.0),
            q: Quat::IDENTITY,
        },
        body,
        ArticulationJoint::Revolute {
            axis: Vec3::Z,
            limits: Some((0.2, 0.2)),
            drive: None,
        },
        JointState {
            position: 0.2,
            ..Default::default()
        },
    )
    .unwrap();

    tree.set_joint_soft_limit(1, ArticulationSoftLimit::new(120.0, 10.0))
        .unwrap();
    tree.set_joint_soft_limit(2, ArticulationSoftLimit::new(150.0, 8.0))
        .unwrap();
    tree.set_joint_soft_limit(3, ArticulationSoftLimit::new(100.0, 5.0))
        .unwrap();
    tree.set_gravity_compensation(0.75).unwrap();
    tree.set_joint_feedforward_torque(1, Vec3::X * 2.5).unwrap();

    // Locked axes must still be enforced in `set_joint_state` even when soft limits are active.
    assert_eq!(
        tree.set_joint_state(
            3,
            JointState {
                position: 0.4,
                ..Default::default()
            }
        ),
        Err(PhysicsError::InvalidParameter)
    );
    // Non-locked overshoot is allowed on link 1.
    tree.set_joint_state(
        1,
        JointState {
            position: 0.72,
            velocity: Vec3::ZERO,
            ..Default::default()
        },
    )
    .unwrap();
    // `can_sleep` must return false whenever any soft-limited link is overshooting.
    let mut sleep_tree = tree.clone();
    sleep_tree
        .set_joint_feedforward_torque(1, Vec3::ZERO)
        .unwrap();
    sleep_tree.zero_velocities();
    assert!(!sleep_tree.can_sleep(1e-2, 1e-2));

    // Step link 2 across +pi so `soft_twist_branch[2] > pi`.
    for _ in 0..8 {
        tree.substep(1.0 / 120.0, Vec3::ZERO).unwrap();
    }
    assert!(tree.soft_twist_branch[2].unwrap() > PI);
    assert!(tree.state_bytes() > tree.link_count() * size_of::<State>());

    // Binary persistence with active soft-limit overshoot, gravity comp, feedforward, and twist branch.
    let mut world = World3d::new();
    let aid = world.create_articulation(tree).unwrap();
    let link1 = world.articulation_link(aid, 1).unwrap();
    let link2 = world.articulation_link(aid, 2).unwrap();

    // Updating drive gains while link 1 is overshooting must succeed without clamping.
    let pos_before = world.articulation_joint_state(link1).unwrap().position;
    assert!(pos_before > 0.55);
    world
        .set_articulation_joint_drive(
            link1,
            Some(Drive {
                stiffness: 20.0,
                damping: 2.0,
                max_force: 50.0,
                ..Default::default()
            }),
        )
        .unwrap();
    assert_eq!(
        world.articulation_joint_state(link1).unwrap().position,
        pos_before
    );

    let digest_before = world.state_digest(DigestMode::ExactInternal).unwrap();
    let mut bytes = Vec::new();
    world.encode_binary_state(&mut bytes).unwrap();
    let mut decoded = World3d::new();
    decoded.decode_binary_state(&bytes).unwrap();
    assert_eq!(
        decoded.state_digest(DigestMode::ExactInternal).unwrap(),
        digest_before
    );
    let mut reencoded = Vec::new();
    decoded.encode_binary_state(&mut reencoded).unwrap();
    assert_eq!(bytes, reencoded);
    assert_eq!(
        decoded.articulation_gravity_compensation(aid).unwrap(),
        0.75
    );
    assert_eq!(
        decoded
            .articulation_joint_feedforward_torque(link1)
            .unwrap(),
        Vec3::X * 2.5
    );
    assert_eq!(
        decoded.articulation_joint_soft_limit(link1).unwrap(),
        ArticulationSoftLimit::new(120.0, 10.0)
    );
    for _ in 0..10 {
        world.step(1.0 / 120.0).unwrap();
        decoded.step(1.0 / 120.0).unwrap();
    }
    assert_eq!(
        world.state_digest(DigestMode::ExactInternal).unwrap(),
        decoded.state_digest(DigestMode::ExactInternal).unwrap()
    );

    // Restoring HARD limits clamps overshooting 1-DOF and spherical twist cleanly back inside limits.
    decoded
        .set_articulation_joint_soft_limit(link1, ArticulationSoftLimit::HARD)
        .unwrap();
    assert!(decoded.articulation_joint_state(link1).unwrap().position <= 0.5001);
    decoded
        .set_articulation_joint_soft_limit(link2, ArticulationSoftLimit::HARD)
        .unwrap();
    let (_, tw2) = swing_twist_parts(decoded.articulation_joint_state(link2).unwrap().orientation);
    assert!(
        (-0.1001..=3.1401).contains(&tw2),
        "spherical twist not clamped on HARD transition: {tw2}"
    );
}

#[test]
fn multibody_ik_projects_initial_overshoot_and_escapes_asymmetric_collinear_singularity() {
    // 1. Out-of-limit soft-limited joint already at target must project inside limits before
    //    checking convergence (never returning converged=true with out-of-limit coordinates).
    let mut tree = three_link_arm(Some((-0.5, 0.5)));
    tree.set_joint_soft_limit(1, ArticulationSoftLimit::new(100.0, 5.0))
        .unwrap();
    tree.set_joint_state(
        1,
        JointState {
            position: 1.2,
            ..Default::default()
        },
    )
    .unwrap();
    let overshoot_tip = tree
        .link_world_pose(3)
        .unwrap()
        .transform_point(Vec3::new(1.0, 0.0, 0.0));
    let res = tree
        .solve_ik_target(
            IkTarget3d::position(3, Vec3::new(1.0, 0.0, 0.0), overshoot_tip),
            IkSettings3d {
                apply_to_tree: true,
                ..IkSettings3d::default()
            },
            None,
        )
        .unwrap();
    assert!(
        tree.joint_state(1).unwrap().position <= 0.5001,
        "IK left joint 1 out of limits: {}",
        tree.joint_state(1).unwrap().position
    );
    let projected_tip = tree
        .link_world_pose(3)
        .unwrap()
        .transform_point(Vec3::new(1.0, 0.0, 0.0));
    if res.converged {
        assert!((projected_tip - overshoot_tip).length() <= 1e-4);
    }

    // 2. Codex's asymmetric collinear 2-link arm: q1 in [-pi, 0], q2 in [0, pi], target (1, 0, 0).
    let mut arm = ArticulationTree::new(Base::Fixed, Transform3::IDENTITY).unwrap();
    let body = LinkBody::from_diagonal(1.0, Vec3::new(0.5, 0.0, 0.0), Vec3::splat(0.1));
    arm.add_link(
        0,
        Transform3::IDENTITY,
        body,
        ArticulationJoint::Revolute {
            axis: Vec3::Z,
            limits: Some((-PI, 0.0)),
            drive: None,
        },
        JointState::default(),
    )
    .unwrap();
    arm.add_link(
        1,
        Transform3 {
            p: Vec3::new(1.0, 0.0, 0.0),
            q: Quat::IDENTITY,
        },
        body,
        ArticulationJoint::Revolute {
            axis: Vec3::Z,
            limits: Some((0.0, PI)),
            drive: None,
        },
        JointState::default(),
    )
    .unwrap();
    let ik = arm
        .solve_ik_target(
            IkTarget3d::position(2, Vec3::new(1.0, 0.0, 0.0), Vec3::new(1.0, 0.0, 0.0)),
            IkSettings3d {
                damping: 0.05,
                max_iterations: 64,
                max_step: 0.4,
                position_tolerance: 1e-4,
                orientation_tolerance: 1e-3,
                allow_floating_base: false,
                apply_to_tree: true,
            },
            None,
        )
        .unwrap();
    assert!(ik.converged, "asymmetric collinear arm failed IK: {ik:?}");
    assert!(ik.position_error < 1e-3, "pos_err={}", ik.position_error);
    let q1 = arm.joint_state(1).unwrap().position;
    let q2 = arm.joint_state(2).unwrap().position;
    assert!((-PI - 1e-4..=1e-4).contains(&q1), "q1={q1}");
    assert!((-1e-4..=PI + 1e-4).contains(&q2), "q2={q2}");

    // 3. Orientation-only target (position_weight == 0.0) must skip collinearity kick.
    let mut ori_arm = ArticulationTree::new(Base::Fixed, Transform3::IDENTITY).unwrap();
    ori_arm
        .add_link(
            0,
            Transform3::IDENTITY,
            body,
            ArticulationJoint::Revolute {
                axis: Vec3::Z,
                limits: Some((-PI, PI)),
                drive: None,
            },
            JointState::default(),
        )
        .unwrap();
    let mut ori_target = IkTarget3d::pose(
        1,
        Vec3::new(1.0, 0.0, 0.0),
        Vec3::new(-1.0, 0.0, 0.0), // collinear far position, ignored because position_weight=0
        Quat::IDENTITY,
    );
    ori_target.position_weight = 0.0;
    let ori_res = ori_arm
        .solve_ik_target(ori_target, IkSettings3d::default(), None)
        .unwrap();
    assert!(ori_res.converged);
    assert_eq!(ori_arm.joint_state(1).unwrap().position, 0.0);
}

#[test]
fn prepared_point_columns_match_direct_aba_before_and_after_integration() {
    let mut tree = three_link_arm(None);
    assert_eq!(tree.response_mode(0.01), ResponseMode::Linear);
    let mut columns = Vec::with_capacity(6 * tree.link_count());
    let impulse = Vec3::new(0.3, -0.7, 0.4);
    let torque = Vec3::new(-0.2, 0.1, 0.5);
    for _ in 0..2 {
        for second in [None, Some((1, Vec3::new(0.1, 0.3, 0.2)))] {
            let first = (3, Vec3::new(-0.1, 0.2, 0.3));
            columns.clear();
            let responses = [false, true].map(|angular| {
                let prepared = tree
                    .prepare_response(first, second, angular, &mut columns)
                    .unwrap();
                for dir in [Vec3::X, Vec3::Y, Vec3::Z, impulse.normalize_or_zero()] {
                    let direct = tree.contact_response(first, second, dir, angular).unwrap();
                    assert!(abs_f32(prepared.inverse(dir).unwrap() - direct) < 2e-6);
                }
                Some(prepared)
            });
            assert_eq!(columns.len(), 6 * tree.link_count());
            let mut direct = tree.clone();
            direct
                .apply_contact_impulse(first, second, impulse, torque)
                .unwrap();
            tree.stage_prepared(responses, &columns, impulse, torque)
                .unwrap();
            tree.commit_contact();
            for i in 0..tree.link_count() {
                let a = tree.link_velocity(i).unwrap();
                let b = direct.link_velocity(i).unwrap();
                assert!(
                    (a.linear - b.linear).length() < 2e-6
                        && (a.angular - b.angular).length() < 2e-6
                );
            }
        }
        tree.substep(0.01, -Vec3::Y).unwrap();
    }
    assert_eq!(
        three_link_arm(Some((-3., 3.))).response_mode(0.01),
        ResponseMode::Linear
    );
    assert_eq!(
        three_link_arm(Some((-0.01, 0.01))).response_mode(0.01),
        ResponseMode::StopAware
    );
}
