//! Wave 3 Track 3D — 6-Layer Ragdoll & Articulation Parity Verification Suite.

#[cfg(feature = "articulation")]
use baryx_3d::{
    ArticulationJoint, ArticulationSoftLimit, ArticulationTree, Base, IkSettings3d, IkTarget3d,
    JointState, LinkBody, SpatialVec6,
};
use baryx_3d::{
    BodyDesc3d, BodyId, BodyPose3d, Box3d, Capsule3d, DigestMode, JointFrame3d, Quat, Shape3d,
    ShapeDesc3d, Sphere3d, Transform3, Vec3, World3d, World3dSnapshot,
};
#[cfg(feature = "f64-world")]
use baryx_3d::{DVec3, World3dF64, World3dF64Snapshot};
#[cfg(feature = "std")]
use baryx_3d::{ResidentThreadPool, SimdMode};
use baryx_core::RollbackParticipant;
use baryx_foundation::math::{atan2, max_f32, sqrt_f32};
#[cfg(feature = "f64-world")]
use baryx_ragdoll::RagdollPool3dF64;
#[cfg(feature = "articulation")]
use baryx_ragdoll::{ArticulatedRagdoll3d, ClosedLoopEndpoint3d, ClosedLoopJoint3d};
use baryx_ragdoll::{
    BoneControl3d, PhysicsControlSettings3d, RagdollAsset3d, RagdollBoneDesc3d, RagdollDrive3d,
    RagdollJointDesc3d, RagdollJointLimits3d, RagdollMaterial3d, RagdollMode, RagdollPool3d,
    StabilizeParams, WorldSpaceControl3d, attach_closed_loop_joint,
};
use core::f32::consts::PI;

const DT: f32 = 1.0 / 120.0;

fn add_floor(world: &mut World3d) -> BodyId {
    let body = world
        .create_body(BodyDesc3d::static_at(Vec3::new(0.0, -0.25, 0.0)))
        .unwrap();
    let mut shape = ShapeDesc3d::new(Shape3d::Box(
        Box3d::try_new(Vec3::new(20.0, 0.25, 20.0)).unwrap(),
    ));
    shape.friction = 0.9;
    world.attach_shape(body, shape).unwrap();
    body
}

fn bind_poses(asset: &RagdollAsset3d, origin: BodyPose3d) -> Vec<BodyPose3d> {
    let mut out = vec![origin; asset.bones().len()];
    asset.write_bind_poses(origin, &mut out).unwrap();
    out
}

fn max_pivot_separation(asset: &RagdollAsset3d, poses: &[Transform3]) -> f32 {
    let mut worst = 0.0f32;
    for (i, (bone, pose)) in asset.bones().iter().zip(poses).enumerate() {
        assert!(
            pose.p.is_finite() && pose.q.is_finite(),
            "non-finite bone {i}"
        );
        if let (Some(parent), Some(joint)) = (bone.parent, bone.joint) {
            let p_parent = poses[parent].transform_point(joint.parent_frame.p);
            let p_child = pose.transform_point(joint.child_frame.p);
            let err = (p_parent - p_child).length();
            if err > worst {
                worst = err;
            }
        }
    }
    worst
}

fn elliptical_limit_violation(joint: RagdollJointDesc3d, parent_q: Quat, child_q: Quat) -> f32 {
    let local = parent_q.inv_mul(child_q).normalize().canonical_hemisphere();
    let q = joint
        .parent_frame
        .q
        .inv_mul(local * joint.child_frame.q)
        .normalize()
        .canonical_hemisphere();
    let (normal_cone, plane_cone, (twist_min, twist_max)) = match joint.limits {
        RagdollJointLimits3d::Revolute { angle } => (0.0, 0.0, angle),
        RagdollJointLimits3d::SwingTwist { swing, twist } => (swing, swing, twist),
        RagdollJointLimits3d::EllipticalSwingTwist {
            normal_cone,
            plane_cone,
            twist,
        } => (normal_cone, plane_cone, twist),
    };
    let twist = q.twist_angle(Vec3::X);
    let twist_err = if twist < twist_min {
        twist_min - twist
    } else if twist > twist_max {
        twist - twist_max
    } else {
        0.0
    };
    let swing = (q * Quat::from_axis_angle(Vec3::X, -twist))
        .normalize()
        .canonical_hemisphere();
    let sy = sqrt_f32(swing.y * swing.y + swing.z * swing.z);
    let swing_angle = 2.0 * atan2(sy, swing.w.abs());
    let max_cone = max_f32(normal_cone, plane_cone);
    let swing_err = if swing_angle > max_cone {
        swing_angle - max_cone
    } else {
        0.0
    };
    max_f32(twist_err, swing_err)
}

// ============================================================================
// Layer 1: Inverse Dynamics Gravity Compensation & Conservation Oracles
// ============================================================================

#[cfg(feature = "articulation")]
#[test]
fn layer1_inverse_dynamics_gravity_compensation_and_conservation_oracle() {
    let gravity = Vec3::new(0.0, -9.81, 0.0);

    // 1A: Horizontal 3-link articulated arm inside World3d with PD stiffness = 0.0
    // and gravity_compensation = 1.0 holds horizontal for 120 ticks with tip sag < 1e-4 m.
    let mut tree = ArticulationTree::new(Base::Fixed, Transform3::IDENTITY).unwrap();
    let link_body = LinkBody::from_diagonal(1.5, Vec3::new(0.5, 0.0, 0.0), Vec3::splat(0.15));
    for i in 0..3 {
        tree.add_link(
            i,
            Transform3 {
                p: if i == 0 {
                    Vec3::ZERO
                } else {
                    Vec3::new(1.0, 0.0, 0.0)
                },
                q: Quat::IDENTITY,
            },
            link_body,
            ArticulationJoint::Revolute {
                axis: Vec3::Z,
                limits: None,
                drive: None, // PD stiffness = 0.0!
            },
            JointState::default(),
        )
        .unwrap();
    }
    tree.set_gravity_compensation(1.0).unwrap();

    // Verify exact RNEA gravity torque buffer before stepping.
    let mut g_tau = [0.0f32; 3];
    tree.compute_generalized_gravity_force(gravity, &mut g_tau)
        .unwrap();
    assert!((g_tau[2] - 7.3575).abs() < 1e-4, "{g_tau:?}");
    assert!((g_tau[1] - 29.43).abs() < 1e-4, "{g_tau:?}");
    assert!((g_tau[0] - 66.2175).abs() < 1e-4, "{g_tau:?}");

    let mut world = World3d::new();
    let aid = world
        .create_articulation_at(tree, Vec3::new(0.0, 2.0, 0.0))
        .unwrap();
    let tip_link = world.articulation_link(aid, 3).unwrap();
    let tip_start = {
        let p = world.articulation_link_pose(tip_link).unwrap();
        p.p + p.q.rotate(Vec3::new(1.0, 0.0, 0.0))
    };
    for _ in 0..120 {
        world.step(1.0 / 60.0).unwrap();
    }
    let tip_end = {
        let p = world.articulation_link_pose(tip_link).unwrap();
        p.p + p.q.rotate(Vec3::new(1.0, 0.0, 0.0))
    };
    let sag = (tip_end - tip_start).length();
    assert!(
        sag < 1e-4,
        "3-link articulated arm tip sag under gravity_compensation=1.0: {sag} m"
    );

    // 1B: Free-floating articulated tree with zero external torque conserves angular momentum
    // and mechanical energy (< 1% drift).
    let root_body = LinkBody::from_diagonal(6.0, Vec3::ZERO, Vec3::new(0.9, 1.1, 0.8));
    let mut free_tree =
        ArticulationTree::new(Base::Floating(root_body), Transform3::IDENTITY).unwrap();
    let limb_body = LinkBody::from_diagonal(1.0, Vec3::new(0.35, 0.0, 0.0), Vec3::splat(0.1));
    let l1 = free_tree
        .add_link(
            0,
            Transform3 {
                p: Vec3::new(0.3, 0.0, 0.0),
                q: Quat::IDENTITY,
            },
            limb_body,
            ArticulationJoint::Spherical {
                swing_limit: None,
                twist_limit: None,
                drive: None,
            },
            JointState {
                velocity: Vec3::new(0.6, -0.7, 0.4),
                ..Default::default()
            },
        )
        .unwrap();
    free_tree
        .add_link(
            l1,
            Transform3 {
                p: Vec3::new(0.7, 0.0, 0.0),
                q: Quat::IDENTITY,
            },
            limb_body,
            ArticulationJoint::Revolute {
                axis: Vec3::Z,
                limits: None,
                drive: None,
            },
            JointState {
                position: 0.4,
                velocity: Vec3::X * -0.9,
                ..Default::default()
            },
        )
        .unwrap();
    free_tree
        .set_base_state(
            Transform3::IDENTITY,
            SpatialVec6 {
                angular: Vec3::new(0.3, -0.5, 0.4),
                linear: Vec3::new(0.4, 0.2, -0.3),
            },
        )
        .unwrap();

    let p0 = free_tree.total_spatial_momentum(Vec3::ZERO).unwrap();
    let e0 = free_tree.total_mechanical_energy(Vec3::ZERO).unwrap();
    for _ in 0..240 {
        free_tree.substep(1.0 / 240.0, Vec3::ZERO).unwrap();
    }
    let p1 = free_tree.total_spatial_momentum(Vec3::ZERO).unwrap();
    let e1 = free_tree.total_mechanical_energy(Vec3::ZERO).unwrap();
    let ang_drift = (p1.angular - p0.angular).length() / max_f32(p0.angular.length(), 1e-6);
    let lin_drift = (p1.linear - p0.linear).length() / max_f32(p0.linear.length(), 1e-6);
    let energy_drift = (e1 - e0).abs() / e0;
    assert!(ang_drift < 0.005, "angular momentum drift {ang_drift}");
    assert!(lin_drift < 0.001, "linear momentum drift {lin_drift}");
    assert!(
        energy_drift < 0.01,
        "mechanical energy drift {energy_drift}"
    );

    // 1C: ArticulatedRagdoll3d RNEA gravity & Coriolis torque queries + soft-limit spawn.
    let mut rworld = World3d::new();
    let asset = RagdollAsset3d::humanoid_preset().unwrap();
    let soft_limits = vec![ArticulationSoftLimit::new(180.0, 14.0); asset.bones().len() - 1];
    let mut art = ArticulatedRagdoll3d::spawn_with_control(
        &mut rworld,
        asset.clone(),
        BodyPose3d::new(Vec3::Y * 2.0, Quat::IDENTITY),
        false,
        &[],
        &soft_limits,
        PhysicsControlSettings3d {
            enabled: true,
            gravity_compensation: 1.0,
            ..Default::default()
        },
    )
    .unwrap();
    let mut grav_buf = vec![0.0f32; art.dof_count()];
    let mut cor_buf = vec![0.0f32; art.dof_count()];
    art.compute_gravity_torques(&rworld, &mut grav_buf).unwrap();
    art.compute_coriolis_torques(&rworld, &mut cor_buf).unwrap();
    assert!(grav_buf.iter().all(|v| v.is_finite()));
    assert!(grav_buf.iter().any(|&v| v.abs() > 1.0));
    assert!(cor_buf.iter().all(|&v| v.abs() < 1e-5));
}

// ============================================================================
// Layer 2: Multibody IK Oracle + Closed-Loop Weapon / Four-Bar Attachment
// ============================================================================

#[cfg(feature = "articulation")]
#[test]
fn layer2_multibody_ik_and_closed_loop_attachment_oracle() {
    // 2A: 3-link 3D arm (spherical shoulder + revolute elbow + spherical wrist) converges
    // end-effector to reachable 3D target within < 1e-3 m while respecting all joint limits.
    let mut tree = ArticulationTree::new(Base::Fixed, Transform3::IDENTITY).unwrap();
    let body = LinkBody::from_diagonal(1.0, Vec3::new(0.4, 0.0, 0.0), Vec3::splat(0.1));
    let l1 = tree
        .add_link(
            0,
            Transform3::IDENTITY,
            body,
            ArticulationJoint::Spherical {
                swing_limit: Some(1.4),
                twist_limit: Some((-1.1, 1.1)),
                drive: None,
            },
            JointState::default(),
        )
        .unwrap();
    let l2 = tree
        .add_link(
            l1,
            Transform3 {
                p: Vec3::new(0.8, 0.0, 0.0),
                q: Quat::IDENTITY,
            },
            body,
            ArticulationJoint::Revolute {
                axis: Vec3::Z,
                limits: Some((-0.1, 2.2)),
                drive: None,
            },
            JointState::default(),
        )
        .unwrap();
    let l3 = tree
        .add_link(
            l2,
            Transform3 {
                p: Vec3::new(0.8, 0.0, 0.0),
                q: Quat::IDENTITY,
            },
            body,
            ArticulationJoint::Revolute {
                axis: Vec3::Y,
                limits: Some((-1.2, 1.2)),
                drive: None,
            },
            JointState::default(),
        )
        .unwrap();

    let target_pos = Vec3::new(1.15, 0.95, 0.65);
    let mut deltas = vec![0.0f32; tree.dof_count()];
    let result = tree
        .solve_ik_target(
            IkTarget3d::position(l3, Vec3::new(0.6, 0.0, 0.0), target_pos),
            IkSettings3d {
                damping: 0.04,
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
    assert!(result.converged, "3D IK failed to converge: {result:?}");
    assert!(
        result.position_error < 1e-3,
        "err={}",
        result.position_error
    );
    let q2 = tree.joint_state(l2).unwrap().position;
    let q3 = tree.joint_state(l3).unwrap().position;
    assert!((-0.1001..=2.2001).contains(&q2), "l2 out of limits: {q2}");
    assert!((-1.2001..=1.2001).contains(&q3), "l3 out of limits: {q3}");
    let tip = tree
        .link_world_pose(l3)
        .unwrap()
        .transform_point(Vec3::new(0.6, 0.0, 0.0));
    assert!((tip - target_pos).length() < 1e-3);

    // 2B: Closed-loop two-handed weapon grip attaching both articulated hands to a rigid bar
    // plus ArticulatedRagdoll3d::solve_ik readback.
    let mut world = World3d::new();
    let asset = RagdollAsset3d::humanoid_preset().unwrap();
    let origin = BodyPose3d::new(Vec3::new(0.0, 2.0, 0.0), Quat::IDENTITY);
    let mut art = ArticulatedRagdoll3d::spawn(&mut world, asset.clone(), origin).unwrap();
    let mut ik_local = vec![Transform3::IDENTITY; asset.bones().len()];
    let left_hand = 5;
    let right_hand = 7;
    let lh_pose = world
        .articulation_link_pose(art.link_ids()[left_hand])
        .unwrap();
    let rh_pose = world
        .articulation_link_pose(art.link_ids()[right_hand])
        .unwrap();
    let ik_res = art
        .solve_ik(
            &world,
            IkTarget3d::position(
                left_hand,
                Vec3::ZERO,
                bind_poses(&asset, origin)[left_hand].p + Vec3::new(0.05, 0.1, 0.15),
            ),
            IkSettings3d::default(),
            &mut ik_local,
        )
        .unwrap();
    assert!(ik_res.position_error < 0.05 && ik_local[left_hand].q.is_finite());

    // Place the weapon bar 0.25 m in front of the hands (+Z) so it is clear of the torso.
    let forward = Vec3::new(0.0, 0.0, 0.25);
    let weapon_pos = (lh_pose.p + rh_pose.p) * 0.5 + forward;
    let weapon = world
        .create_body(BodyDesc3d::dynamic_at(weapon_pos))
        .unwrap();
    world
        .attach_shape(
            weapon,
            ShapeDesc3d::new(Shape3d::Box(
                Box3d::try_new(Vec3::new(0.32, 0.03, 0.03)).unwrap(),
            )),
        )
        .unwrap();
    let loop_left = ClosedLoopJoint3d::spherical(
        ClosedLoopEndpoint3d::ArticulationLink {
            link: art.link_ids()[left_hand],
            local_anchor: forward,
            local_rot: Quat::IDENTITY,
        },
        ClosedLoopEndpoint3d::RigidBody {
            body: weapon,
            local_anchor: (lh_pose.p + forward) - weapon_pos,
            local_rot: Quat::IDENTITY,
        },
        900.0,
        45.0,
        600.0,
    )
    .unwrap();
    let loop_right = ClosedLoopJoint3d::spherical(
        ClosedLoopEndpoint3d::ArticulationLink {
            link: art.link_ids()[right_hand],
            local_anchor: forward,
            local_rot: Quat::IDENTITY,
        },
        ClosedLoopEndpoint3d::RigidBody {
            body: weapon,
            local_anchor: (rh_pose.p + forward) - weapon_pos,
            local_rot: Quat::IDENTITY,
        },
        900.0,
        45.0,
        600.0,
    )
    .unwrap();
    let mut final_sep_l = 0.0;
    let mut final_sep_r = 0.0;
    for _ in 0..60 {
        final_sep_l = loop_left.solve(&mut world, DT).unwrap();
        final_sep_r = loop_right.solve(&mut world, DT).unwrap();
        world.step(DT).unwrap();
    }
    assert!(final_sep_l < 0.03, "left grip sep {final_sep_l}");
    assert!(final_sep_r < 0.03, "right grip sep {final_sep_r}");

    // 2C: Parallel four-bar closed loop connecting two articulated branches via Link-to-Link
    // ClosedLoopJoint3d.
    let mut loop_world = World3d::new();
    let mut fb_tree = ArticulationTree::new(Base::Fixed, Transform3::IDENTITY).unwrap();
    let bar = LinkBody::from_diagonal(1.0, Vec3::new(0.0, 0.25, 0.0), Vec3::splat(0.04));
    let left_crank = fb_tree
        .add_link(
            0,
            Transform3 {
                p: Vec3::new(-0.3, 0.0, 0.0),
                q: Quat::IDENTITY,
            },
            bar,
            ArticulationJoint::Revolute {
                axis: Vec3::Z,
                limits: None,
                drive: None,
            },
            JointState::default(),
        )
        .unwrap();
    let coupler = fb_tree
        .add_link(
            left_crank,
            Transform3 {
                p: Vec3::new(0.0, 0.5, 0.0),
                q: Quat::IDENTITY,
            },
            LinkBody::from_diagonal(1.0, Vec3::new(0.3, 0.0, 0.0), Vec3::splat(0.05)),
            ArticulationJoint::Revolute {
                axis: Vec3::Z,
                limits: None,
                drive: None,
            },
            JointState::default(),
        )
        .unwrap();
    let right_crank = fb_tree
        .add_link(
            0,
            Transform3 {
                p: Vec3::new(0.3, 0.0, 0.0),
                q: Quat::IDENTITY,
            },
            bar,
            ArticulationJoint::Revolute {
                axis: Vec3::Z,
                limits: None,
                drive: None,
            },
            JointState::default(),
        )
        .unwrap();
    let fb_id = loop_world.create_articulation(fb_tree).unwrap();
    let coupler_link = loop_world.articulation_link(fb_id, coupler).unwrap();
    let right_link = loop_world.articulation_link(fb_id, right_crank).unwrap();
    let four_bar_loop = ClosedLoopJoint3d::spherical(
        ClosedLoopEndpoint3d::ArticulationLink {
            link: coupler_link,
            local_anchor: Vec3::new(0.6, 0.0, 0.0),
            local_rot: Quat::IDENTITY,
        },
        ClosedLoopEndpoint3d::ArticulationLink {
            link: right_link,
            local_anchor: Vec3::new(0.0, 0.5, 0.0),
            local_rot: Quat::IDENTITY,
        },
        1500.0,
        60.0,
        800.0,
    )
    .unwrap();
    let mut fb_sep = 0.0;
    for _ in 0..80 {
        fb_sep = four_bar_loop.solve(&mut loop_world, DT).unwrap();
        loop_world.step(DT).unwrap();
    }
    assert!(fb_sep < 0.02, "four-bar closed loop sep {fb_sep}");
}

// ============================================================================
// Layer 3: 100:1 Mass-Ratio 50 m/s Impact Stability + Constraint Priorities
// ============================================================================

#[test]
fn layer3_hundred_to_one_mass_ratio_fifty_mps_impact_and_priorities() {
    let preset = RagdollAsset3d::humanoid_preset().unwrap();
    let mut bones = preset.bones().to_vec();

    // Give shoulders and hips explicit elliptical swing-twist cones.
    for shoulder in [4, 6] {
        bones[shoulder].joint.as_mut().unwrap().limits =
            RagdollJointLimits3d::EllipticalSwingTwist {
                normal_cone: 1.5,
                plane_cone: 1.1,
                twist: (-1.0, 1.0),
            };
    }
    for hip in [8, 11] {
        bones[hip].joint.as_mut().unwrap().limits = RagdollJointLimits3d::EllipticalSwingTwist {
            normal_cone: 1.1,
            plane_cone: 0.75,
            twist: (-0.6, 0.6),
        };
    }

    // Author exact 100:1 mass ratio: 40 kg chest vs 0.4 kg distal hands/feet.
    for (idx, target_mass) in [(2, 40.0f32), (5, 0.4), (7, 0.4), (10, 0.4), (13, 0.4)] {
        let cur = preset.mass_properties()[idx].mass;
        bones[idx].density *= target_mass / cur;
    }
    let raw = RagdollAsset3d::new(bones, preset.disabled_pairs()).unwrap();
    let mass_ratio = raw.mass_properties()[2].mass / raw.mass_properties()[5].mass;
    assert!((mass_ratio - 100.0).abs() < 0.1, "mass ratio {mass_ratio}");

    let asset = raw
        .stabilized(StabilizeParams::high_impact())
        .unwrap()
        .calculate_constraint_priorities(10)
        .unwrap()
        .disable_parent_child_collisions_with_separation(None, 0.005)
        .unwrap();
    assert!(asset.has_constraint_priorities());
    // Root priority must strictly exceed leaf priorities; hip/spine appear before distal joints.
    let prio = asset.constraint_priorities();
    assert!(prio[0] > prio[1] && prio[1] > prio[5]);
    let order = asset.constraint_creation_order();
    let hip_pos = order.iter().position(|&b| b == 8).unwrap();
    let hand_pos = order.iter().position(|&b| b == 5).unwrap();
    assert!(
        hip_pos < hand_pos,
        "hips should be submitted before distal hands: {order:?}"
    );

    let mut world = World3d::new();
    add_floor(&mut world);
    let origin = BodyPose3d::new(Vec3::new(0.0, 0.92, 0.0), Quat::IDENTITY);
    let poses = bind_poses(&asset, origin);
    let mut pool = RagdollPool3d::new(&mut world, asset.clone(), 1, origin).unwrap();
    let slot = pool
        .spawn(&mut world, RagdollMode::Dynamic, &poses, &poses, DT)
        .unwrap();

    // Fire a 50 m/s bullet projectile directly into the upper chest / shoulder.
    let mut proj_desc = BodyDesc3d::dynamic_at(Vec3::new(0.0, 1.28, -1.2));
    proj_desc.is_bullet = true;
    let proj = world.create_body(proj_desc).unwrap();
    let mut proj_shape = ShapeDesc3d::new(Shape3d::Sphere(Sphere3d::try_new(0.12).unwrap()));
    proj_shape.density = 180.0; // ~1.3 kg high-speed projectile
    world.attach_shape(proj, proj_shape).unwrap();
    world
        .set_body_linear_velocity(proj, Vec3::new(0.0, 0.0, 50.0))
        .unwrap();

    let mut out = vec![Transform3::IDENTITY; asset.bones().len()];
    let mut peak_sep = 0.0f32;
    let mut peak_angle_err = 0.0f32;
    let mut impacted = false;
    for _ in 0..180 {
        pool.step(&mut world, DT).unwrap();
        assert!(world.events().quarantined.is_empty());
        pool.instance(slot)
            .unwrap()
            .read_world_poses(&world, &mut out)
            .unwrap();
        peak_sep = max_f32(peak_sep, max_pivot_separation(&asset, &out));
        for (i, bone) in asset.bones().iter().enumerate() {
            if let (Some(parent), Some(joint)) = (bone.parent, bone.joint) {
                let err = elliptical_limit_violation(joint, out[parent].q, out[i].q);
                peak_angle_err = max_f32(peak_angle_err, err);
            }
        }
        let chest_v = world
            .body_velocity(pool.instance(slot).unwrap().body_ids()[2])
            .unwrap()
            .0;
        if chest_v.z > 0.5 {
            impacted = true;
        }
    }
    assert!(impacted, "50 m/s projectile never impacted the ragdoll");
    assert!(
        peak_sep < 0.02,
        "max pivot separation under 50 m/s impact was {peak_sep:.4} m (>= 0.02 m)"
    );
    assert!(
        peak_angle_err < 0.08,
        "elliptical swing-twist limit overshoot {peak_angle_err:.4} rad"
    );

    // Verify clean settling to sleep on the floor (no perpetual jitter).
    for _ in 0..900 {
        pool.step(&mut world, DT).unwrap();
        if world.awake_dynamic_body_count() == 0 {
            break;
        }
    }
    let bodies = pool.instance(slot).unwrap().body_ids();
    let max_speed = bodies
        .iter()
        .map(|&b| world.body_velocity(b).unwrap().0.length())
        .fold(0.0f32, max_f32);
    assert!(
        max_speed < 0.15,
        "100:1 stabilized humanoid failed to settle: max_speed={max_speed}"
    );
}

// ============================================================================
// Layer 4: Dual-Space PhysicsControl + Hit Reaction + Partial Ragdoll + Detach
// ============================================================================

#[test]
fn layer4_dual_space_physics_control_hit_reaction_partial_and_detach() {
    // 4A: Upright character stays standing under WorldSpaceControl3d, absorbs upper-body
    // hit reaction with local relaxation, and recovers smoothly back to animation pose.
    {
        let mut world = World3d::new();
        add_floor(&mut world);
        let asset = RagdollAsset3d::humanoid_preset()
            .unwrap()
            .calculate_constraint_priorities(0)
            .unwrap();
        let origin = BodyPose3d::new(Vec3::new(0.0, 0.88, 0.0), Quat::IDENTITY);
        let poses = bind_poses(&asset, origin);
        let local_bind: Vec<_> = asset.bones().iter().map(|b| b.bind_pose).collect();

        let mut pool = RagdollPool3d::new(&mut world, asset.clone(), 1, origin).unwrap();
        let mode = RagdollMode::ActiveDrive {
            stiffness: 1200.0,
            damping: 70.0,
            max_torque: 260.0,
        };
        let slot = pool.spawn(&mut world, mode, &poses, &poses, DT).unwrap();
        pool.set_active_target(slot, &local_bind).unwrap();
        pool.set_physics_control(
            slot,
            PhysicsControlSettings3d {
                enabled: true,
                gravity_compensation: 0.8,
                world_controls: vec![WorldSpaceControl3d {
                    bone_index: 0,
                    linear_stiffness: Vec3::new(1400.0, 2400.0, 1400.0),
                    linear_damping: Vec3::new(140.0, 220.0, 140.0),
                    max_force: 3500.0,
                    angular_stiffness: 900.0,
                    angular_damping: 70.0,
                    max_torque: 1200.0,
                    gravity_support: 0.45,
                }],
                bone_controls: vec![BoneControl3d::default(); asset.bones().len()],
            },
        )
        .unwrap();
        pool.set_world_control_poses(slot, &poses).unwrap();

        // Settle upright under WorldSpaceControl3d.
        for _ in 0..80 {
            pool.step(&mut world, DT).unwrap();
        }
        let pelvis_before = world
            .body_transform(pool.instance(slot).unwrap().body_ids()[0])
            .unwrap();
        assert!(
            pelvis_before.p.y > 0.78 && pelvis_before.q.rotate(Vec3::Y).y > 0.92,
            "character failed to stand upright: {pelvis_before:?}"
        );

        // Apply localized hit reaction on chest (bone 2): relaxes upper body while legs/pelvis hold.
        pool.apply_hit_reaction(&mut world, slot, 2, Vec3::new(0.0, 0.0, 45.0), 0.85, 0.35)
            .unwrap();
        assert!(pool.hit_reaction(slot).unwrap().is_active());

        let mut max_chest_deflection = 0.0f32;
        for _ in 0..45 {
            pool.step(&mut world, DT).unwrap();
            let chest_q = world
                .body_transform(pool.instance(slot).unwrap().body_ids()[2])
                .unwrap()
                .q;
            let tilt = 1.0 - chest_q.rotate(Vec3::Y).y;
            max_chest_deflection = max_f32(max_chest_deflection, tilt);
        }
        assert!(
            max_chest_deflection > 0.005,
            "upper body did not visibly yield to hit impulse: {max_chest_deflection}"
        );

        // Continue stepping past recovery_seconds: hit reaction finishes and character recovers upright.
        for _ in 0..140 {
            pool.step(&mut world, DT).unwrap();
        }
        assert!(!pool.hit_reaction(slot).unwrap().is_active());
        let pelvis_after = world
            .body_transform(pool.instance(slot).unwrap().body_ids()[0])
            .unwrap();
        let chest_after = world
            .body_transform(pool.instance(slot).unwrap().body_ids()[2])
            .unwrap();
        assert!(
            pelvis_after.p.y > 0.76 && pelvis_after.q.rotate(Vec3::Y).y > 0.90,
            "pelvis lost upright balance: {pelvis_after:?}"
        );
        assert!(
            chest_after.q.rotate(Vec3::Y).y > 0.92,
            "chest failed to recover upright pose: {chest_after:?}"
        );
    }

    // 4B: Partial ragdoll — lower-body kinematic walk + upper-body dynamic hit blend
    // transitions cleanly back to kinematic without velocity spikes.
    {
        let mut world = World3d::new();
        let asset = RagdollAsset3d::humanoid_preset().unwrap();
        let origin = BodyPose3d::new(Vec3::new(0.0, 1.0, 0.0), Quat::IDENTITY);
        let mut anim = bind_poses(&asset, origin);
        let mut pool = RagdollPool3d::new(&mut world, asset.clone(), 1, origin).unwrap();
        let slot = pool
            .spawn(&mut world, RagdollMode::Kinematic, &anim, &anim, DT)
            .unwrap();

        // Put upper body (spine = bone 1 subtree: spine, chest, head, both arms) into ActiveDrive.
        let upper_mode = RagdollMode::ActiveDrive {
            stiffness: 500.0,
            damping: 35.0,
            max_torque: 140.0,
        };
        pool.set_subtree_mode(&mut world, slot, 1, upper_mode)
            .unwrap();
        assert!(pool.instance(slot).unwrap().is_partial());
        assert_eq!(
            pool.instance(slot).unwrap().bone_mode(0),
            Some(RagdollMode::Kinematic)
        );
        assert_eq!(
            pool.instance(slot).unwrap().bone_mode(8),
            Some(RagdollMode::Kinematic)
        );
        assert_eq!(pool.instance(slot).unwrap().bone_mode(2), Some(upper_mode));
        let local_bind: Vec<_> = asset.bones().iter().map(|b| b.bind_pose).collect();
        pool.set_active_target(slot, &local_bind).unwrap();

        let step_dx = Vec3::new(1.2 * DT, 0.0, 0.0);
        for tick in 0..40 {
            let prev = anim.clone();
            for p in &mut anim {
                p.p += step_dx;
            }
            pool.drive_kinematic(&mut world, slot, &prev, &anim, DT)
                .unwrap();
            if tick == 10 {
                pool.apply_hit_reaction(&mut world, slot, 4, Vec3::new(0.0, 0.0, 18.0), 0.8, 0.2)
                    .unwrap();
            }
            pool.step(&mut world, DT).unwrap();
        }
        // Lower-body pelvis followed exact kinematic walk while upper-body arm reacted dynamically.
        let pelvis_p = world
            .body_transform(pool.instance(slot).unwrap().body_ids()[0])
            .unwrap()
            .p;
        assert!((pelvis_p - anim[0].p).length() < 1e-4);

        // Transition upper body back to Kinematic and confirm zero velocity spike.
        let chest_body = pool.instance(slot).unwrap().body_ids()[2];
        let (v_before, w_before) = world.body_velocity(chest_body).unwrap();
        pool.set_subtree_mode(&mut world, slot, 1, RagdollMode::Kinematic)
            .unwrap();
        let (v_after, w_after) = world.body_velocity(chest_body).unwrap();
        assert!(
            (v_after - v_before).length() < 0.25 && (w_after - w_before).length() < 1e-4,
            "velocity spike on partial ragdoll transition: before=({v_before:?},{w_before:?}) after=({v_after:?},{w_after:?})"
        );
    }

    // 4C: Detachable limb (`detach_limb`) cleanly detaches limb, re-enables torso collision,
    // supports rollback across detachment, and `park -> respawn` restores full intact ragdoll
    // with zero residual state.
    {
        let mut world = World3d::new();
        add_floor(&mut world);
        let asset = RagdollAsset3d::humanoid_preset().unwrap();
        let origin = BodyPose3d::new(Vec3::new(0.0, 1.4, 0.0), Quat::IDENTITY);
        let poses = bind_poses(&asset, origin);
        let mut pool = RagdollPool3d::new(&mut world, asset.clone(), 1, origin).unwrap();
        let slot = pool
            .spawn(&mut world, RagdollMode::Dynamic, &poses, &poses, DT)
            .unwrap();
        let bodies = pool.instance(slot).unwrap().body_ids().to_vec();

        // Snapshot before detachment.
        let mut snap_intact = World3dSnapshot::default();
        world.capture_snapshot(&mut snap_intact);
        let mut snap_intact_payload = Vec::new();
        pool.capture_state(&mut snap_intact_payload);
        let intact_digest = world.state_digest(DigestMode::ExactInternal).unwrap();

        // Detach left upper arm (bone 4): torso/spine collision re-enabled, forearm stays attached to upper arm!
        assert!(
            !pool
                .collision_filter()
                .should_collide_bodies(bodies[2], bodies[4])
        );
        assert!(
            !pool
                .collision_filter()
                .should_collide_bodies(bodies[1], bodies[4])
        );
        assert!(
            !pool
                .collision_filter()
                .should_collide_bodies(bodies[4], bodies[5])
        );
        pool.detach_limb(&mut world, slot, 4).unwrap();
        assert_eq!(pool.is_limb_detached(slot, 4), Some(true));
        assert!(pool.instance(slot).unwrap().live_joint_id(3).is_none());
        assert!(
            pool.collision_filter()
                .should_collide_bodies(bodies[2], bodies[4])
        );
        assert!(
            pool.collision_filter()
                .should_collide_bodies(bodies[1], bodies[4])
        );
        assert!(
            !pool
                .collision_filter()
                .should_collide_bodies(bodies[4], bodies[5])
        );

        // Launch the severed arm away from the torso and step.
        world
            .apply_impulse(bodies[4], Vec3::new(-8.0, 2.0, 0.0))
            .unwrap();
        for _ in 0..40 {
            pool.step(&mut world, DT).unwrap();
        }
        let chest_p = world.body_transform(bodies[2]).unwrap().p;
        let arm_p = world.body_transform(bodies[4]).unwrap().p;
        assert!(
            (arm_p - chest_p).length() > 0.8,
            "detached limb did not separate cleanly: dist={}",
            (arm_p - chest_p).length()
        );

        // Snapshot after detachment, roll back to intact, verify bit-exact restore.
        let mut snap_detached = World3dSnapshot::default();
        world.capture_snapshot(&mut snap_detached);
        let mut snap_detached_payload = Vec::new();
        pool.capture_state(&mut snap_detached_payload);
        world.restore_snapshot(&snap_intact).unwrap();
        pool.restore_state(&snap_intact_payload).unwrap();
        assert_eq!(pool.is_limb_detached(slot, 4), Some(false));
        assert!(pool.instance(slot).unwrap().live_joint_id(3).is_some());
        assert!(
            !pool
                .collision_filter()
                .should_collide_bodies(bodies[2], bodies[4])
        );
        assert_eq!(
            world.state_digest(DigestMode::ExactInternal).unwrap(),
            intact_digest
        );

        // Restore detached snapshot, then park -> respawn and verify full intact restoration.
        world.restore_snapshot(&snap_detached).unwrap();
        pool.restore_state(&snap_detached_payload).unwrap();
        assert_eq!(pool.is_limb_detached(slot, 4), Some(true));
        pool.park(&mut world, slot).unwrap();
        let respawned = pool
            .spawn(&mut world, RagdollMode::Dynamic, &poses, &poses, DT)
            .unwrap();
        assert_eq!(respawned, slot);
        assert_eq!(pool.is_limb_detached(slot, 4), Some(false));
        assert!(pool.instance(slot).unwrap().live_joint_id(3).is_some());
        assert!(
            !pool
                .collision_filter()
                .should_collide_bodies(bodies[2], bodies[4])
        );
        for &b in &bodies {
            let (v, w) = world.body_velocity(b).unwrap();
            assert_eq!(v, Vec3::ZERO);
            assert_eq!(w, Vec3::ZERO);
        }
        // Step respawned ragdoll and confirm left shoulder pivot stays tightly joined!
        for _ in 0..30 {
            pool.step(&mut world, DT).unwrap();
        }
        let mut out = vec![Transform3::IDENTITY; asset.bones().len()];
        pool.instance(slot)
            .unwrap()
            .read_world_poses(&world, &mut out)
            .unwrap();
        assert!(
            max_pivot_separation(&asset, &out) < 0.02,
            "reattached shoulder stretched after park->respawn"
        );
    }

    // 4D: Ergonomic rigid closed-loop helper (`attach_closed_loop_joint`).
    {
        let mut world = World3d::new();
        let asset = RagdollAsset3d::humanoid_preset().unwrap();
        let origin = BodyPose3d::new(Vec3::new(0.0, 2.0, 0.0), Quat::IDENTITY);
        let poses = bind_poses(&asset, origin);
        let mut pool = RagdollPool3d::new(&mut world, asset.clone(), 1, origin).unwrap();
        let slot = pool
            .spawn(&mut world, RagdollMode::Dynamic, &poses, &poses, DT)
            .unwrap();
        let bodies = pool.instance(slot).unwrap().body_ids().to_vec();
        let forward = Vec3::new(0.0, 0.0, 0.25);
        let midpoint = (poses[5].p + poses[7].p) * 0.5 + forward;
        let weapon = world.create_body(BodyDesc3d::dynamic_at(midpoint)).unwrap();
        world
            .attach_shape(
                weapon,
                ShapeDesc3d::new(Shape3d::Box(
                    Box3d::try_new(Vec3::new(0.32, 0.03, 0.03)).unwrap(),
                )),
            )
            .unwrap();
        let free_ball = RagdollJointLimits3d::SwingTwist {
            swing: PI,
            twist: (-PI, PI),
        };
        attach_closed_loop_joint(
            &mut world,
            bodies[5],
            weapon,
            JointFrame3d {
                local_anchor_a: forward,
                local_anchor_b: (poses[5].p + forward) - midpoint,
                ..Default::default()
            },
            free_ball,
        )
        .unwrap();
        attach_closed_loop_joint(
            &mut world,
            bodies[7],
            weapon,
            JointFrame3d {
                local_anchor_a: forward,
                local_anchor_b: (poses[7].p + forward) - midpoint,
                ..Default::default()
            },
            free_ball,
        )
        .unwrap();
        for _ in 0..40 {
            pool.step(&mut world, DT).unwrap();
        }
        let w_pose = world.body_transform(weapon).unwrap();
        let lh_pose = world.body_transform(bodies[5]).unwrap();
        let lh = lh_pose.p + lh_pose.q.rotate(forward);
        let anchor_w = w_pose.p + w_pose.q.rotate((poses[5].p + forward) - midpoint);
        assert!(
            (lh - anchor_w).length() < 0.01,
            "weapon anchor sep {}",
            (lh - anchor_w).length()
        );
    }

    // 4E: Breakable limb threshold (`set_limb_break_thresholds`) automatically breaks under
    // excessive impulse, re-enables torso collision, and restores cleanly on `park -> respawn`.
    {
        let mut world = World3d::new();
        let asset = RagdollAsset3d::humanoid_preset().unwrap();
        let origin = BodyPose3d::new(Vec3::new(0.0, 2.0, 0.0), Quat::IDENTITY);
        let poses = bind_poses(&asset, origin);
        let mut pool = RagdollPool3d::new(&mut world, asset.clone(), 1, origin).unwrap();
        let slot = pool
            .spawn(&mut world, RagdollMode::Dynamic, &poses, &poses, DT)
            .unwrap();
        pool.set_limb_break_thresholds(&mut world, slot, 5, Some(50.0), Some(10.0))
            .unwrap();
        let forearm = pool.instance(slot).unwrap().body_ids()[5];
        world
            .apply_impulse(forearm, Vec3::new(-40.0, 0.0, 0.0))
            .unwrap();
        for _ in 0..6 {
            pool.step(&mut world, DT).unwrap();
            if !world.broken_joints().is_empty() {
                assert_eq!(pool.is_limb_detached(slot, 5), Some(true));
            }
        }
        assert_eq!(
            pool.is_limb_detached(slot, 5),
            Some(true),
            "forearm joint should break automatically above threshold"
        );
        pool.park(&mut world, slot).unwrap();
        pool.spawn(&mut world, RagdollMode::Dynamic, &poses, &poses, DT)
            .unwrap();
        assert_eq!(pool.is_limb_detached(slot, 5), Some(false));
    }

    // 4F: ArticulatedRagdoll3d dual-space PhysicsControl + WorldSpaceControl3d + hit reaction.
    #[cfg(feature = "articulation")]
    {
        let mut world = World3d::new();
        add_floor(&mut world);
        let asset = RagdollAsset3d::humanoid_preset().unwrap();
        let origin = BodyPose3d::new(Vec3::new(0.0, 0.88, 0.0), Quat::IDENTITY);
        let poses = bind_poses(&asset, origin);
        let local_bind: Vec<_> = asset.bones().iter().map(|b| b.bind_pose).collect();
        let mut art = ArticulatedRagdoll3d::spawn_with_control(
            &mut world,
            asset.clone(),
            origin,
            false,
            &[],
            &[],
            PhysicsControlSettings3d {
                enabled: true,
                gravity_compensation: 0.8,
                world_controls: vec![WorldSpaceControl3d {
                    bone_index: 0,
                    linear_stiffness: Vec3::new(1000.0, 1800.0, 1000.0),
                    linear_damping: Vec3::new(120.0, 180.0, 120.0),
                    max_force: 2800.0,
                    angular_stiffness: 650.0,
                    angular_damping: 55.0,
                    max_torque: 900.0,
                    gravity_support: 0.5,
                }],
                bone_controls: Vec::new(),
            },
        )
        .unwrap();
        art.set_world_control_poses(&poses).unwrap();
        let gains = RagdollDrive3d {
            stiffness: 800.0,
            damping: 50.0,
            max_torque: 200.0,
        };
        for _ in 0..40 {
            art.step_control(&mut world, &local_bind, gains, DT)
                .unwrap();
        }
        art.apply_hit_reaction(&mut world, 2, Vec3::new(0.0, 0.0, 18.0), 0.75, 0.25)
            .unwrap();
        assert!(art.hit_reaction().is_active());
        for _ in 0..70 {
            art.step_control(&mut world, &local_bind, gains, DT)
                .unwrap();
        }
        assert!(!art.hit_reaction().is_active());
        let pelvis = world.articulation_link_pose(art.link_ids()[0]).unwrap();
        assert!(
            pelvis.p.y > 0.72 && pelvis.q.rotate(Vec3::Y).y > 0.85,
            "articulated ragdoll lost balance under WorldSpaceControl3d: {pelvis:?}"
        );
    }
}

// ============================================================================
// Layer 5: Separation-Based Auto Self-Collision Pruning
// ============================================================================

#[test]
fn layer5_disable_parent_child_collisions_with_separation_prevents_bind_explosion() {
    // Build a 3-bone chain where bone 0 (pelvis) and bone 2 (non-parent-child limb)
    // deliberately overlap / lie closer than min_separation = 0.03 m in bind pose!
    let mk_joint = |p_a: Vec3, p_b: Vec3| RagdollJointDesc3d {
        max_friction_torque: 0.0,
        parent_frame: Transform3 {
            p: p_a,
            q: Quat::IDENTITY,
        },
        child_frame: Transform3 {
            p: p_b,
            q: Quat::IDENTITY,
        },
        limits: RagdollJointLimits3d::SwingTwist {
            swing: 1.2,
            twist: (-1.0, 1.0),
        },
        drive: RagdollDrive3d {
            stiffness: 100.0,
            damping: 10.0,
            max_torque: 50.0,
        },
    };
    let bones = vec![
        // Bone 0: pelvis box at origin, half-extent 0.15
        RagdollBoneDesc3d {
            parent: None,
            bind_pose: Transform3::IDENTITY,
            shape: Shape3d::Box(Box3d::try_new(Vec3::splat(0.15)).unwrap()),
            shape_local_pose: Transform3::IDENTITY,
            density: 900.0,
            material: RagdollMaterial3d::default(),
            joint: None,
        },
        // Bone 1: intermediate connector at +X 0.25
        RagdollBoneDesc3d {
            parent: Some(0),
            bind_pose: Transform3 {
                p: Vec3::new(0.25, 0.0, 0.0),
                q: Quat::IDENTITY,
            },
            shape: Shape3d::Capsule(
                Capsule3d::try_from_segment(
                    Vec3::new(-0.08, 0.0, 0.0),
                    Vec3::new(0.08, 0.0, 0.0),
                    0.05,
                )
                .unwrap(),
            ),
            shape_local_pose: Transform3::IDENTITY,
            density: 900.0,
            material: RagdollMaterial3d::default(),
            joint: Some(mk_joint(
                Vec3::new(0.125, 0.0, 0.0),
                Vec3::new(-0.125, 0.0, 0.0),
            )),
        },
        // Bone 2: folded back near pelvis (origin at X = 0.20, Y = 0.16, radius = 0.12 -> overlaps bone 0!)
        RagdollBoneDesc3d {
            parent: Some(1),
            bind_pose: Transform3 {
                p: Vec3::new(-0.05, 0.16, 0.0),
                q: Quat::IDENTITY,
            },
            shape: Shape3d::Sphere(Sphere3d::try_new(0.12).unwrap()),
            shape_local_pose: Transform3::IDENTITY,
            density: 900.0,
            material: RagdollMaterial3d::default(),
            joint: Some(mk_joint(
                Vec3::new(-0.025, 0.08, 0.0),
                Vec3::new(0.025, -0.08, 0.0),
            )),
        },
        // Bone 3: far away (X = 0.90) — must NOT be pruned!
        RagdollBoneDesc3d {
            parent: Some(1),
            bind_pose: Transform3 {
                p: Vec3::new(0.65, 0.0, 0.0),
                q: Quat::IDENTITY,
            },
            shape: Shape3d::Sphere(Sphere3d::try_new(0.08).unwrap()),
            shape_local_pose: Transform3::IDENTITY,
            density: 900.0,
            material: RagdollMaterial3d::default(),
            joint: Some(mk_joint(
                Vec3::new(0.325, 0.0, 0.0),
                Vec3::new(-0.325, 0.0, 0.0),
            )),
        },
    ];

    let unpruned = RagdollAsset3d::new(bones, &[]).unwrap();
    assert!(unpruned.disabled_pairs().binary_search(&(0, 2)).is_err());

    let pruned = unpruned
        .disable_parent_child_collisions_with_separation(None, 0.03)
        .unwrap();
    assert!(
        pruned.disabled_pairs().binary_search(&(0, 2)).is_ok(),
        "overlapping non-parent-child pair (0, 2) was not pruned: {:?}",
        pruned.disabled_pairs()
    );
    assert!(
        pruned.disabled_pairs().binary_search(&(0, 3)).is_err(),
        "well-separated pair (0, 3) should stay enabled"
    );

    // Spawn the pruned ragdoll in zero gravity at rest: zero initial velocity explosion!
    let mut world = World3d::new();
    world.set_gravity(Vec3::ZERO).unwrap();
    let origin = BodyPose3d::new(Vec3::ZERO, Quat::IDENTITY);
    let poses = bind_poses(&pruned, origin);
    let mut pool = RagdollPool3d::new(&mut world, pruned.clone(), 1, origin).unwrap();
    let slot = pool
        .spawn(&mut world, RagdollMode::Dynamic, &poses, &poses, DT)
        .unwrap();
    for _ in 0..30 {
        pool.step(&mut world, DT).unwrap();
        assert!(world.events().contacts.is_empty());
    }
    for &body in pool.instance(slot).unwrap().body_ids() {
        let (v, w) = world.body_velocity(body).unwrap();
        assert!(
            v.length() < 1e-4 && w.length() < 1e-4,
            "pruned ragdoll exploded on spawn: v={v:?}, w={w:?}"
        );
    }
}

// ============================================================================
// Layer 6: 50x Pool Reuse + W8 == W4 == Scalar x 1..=16 + Rollback + f64 25 km
// ============================================================================

#[test]
fn layer6_fifty_cycle_pool_reuse_determinism_rollback_and_f64_25km() {
    // 6A: 50x spawn -> simulate -> detach/hit -> park -> respawn cycle with stable handles & zero drift.
    {
        let mut world = World3d::new();
        add_floor(&mut world);
        let asset = RagdollAsset3d::humanoid_preset()
            .unwrap()
            .calculate_constraint_priorities(0)
            .unwrap();
        let origin = BodyPose3d::new(Vec3::new(0.0, 1.2, 0.0), Quat::IDENTITY);
        let poses = bind_poses(&asset, origin);
        let mut pool = RagdollPool3d::new(&mut world, asset.clone(), 1, origin).unwrap();
        let initial_bodies = pool.instance(0).unwrap().body_ids().to_vec();
        let initial_body_count = world.body_count();

        for cycle in 0..50 {
            let slot = pool
                .spawn(&mut world, RagdollMode::Dynamic, &poses, &poses, DT)
                .unwrap();
            assert_eq!(slot, 0);
            if cycle % 5 == 0 {
                pool.detach_limb(&mut world, slot, 5).unwrap();
            }
            for _ in 0..4 {
                pool.step(&mut world, DT).unwrap();
            }
            pool.park(&mut world, slot).unwrap();
            assert_eq!(pool.instance(0).unwrap().mode(), RagdollMode::Parked);
            assert_eq!(pool.instance(0).unwrap().body_ids(), initial_bodies);
            assert_eq!(world.body_count(), initial_body_count);
        }
        // Final spawn must be completely intact.
        let slot = pool
            .spawn(&mut world, RagdollMode::Dynamic, &poses, &poses, DT)
            .unwrap();
        assert_eq!(pool.is_limb_detached(slot, 5), Some(false));
        assert!(pool.instance(slot).unwrap().live_joint_id(4).is_some());
    }

    // 6B: W8 == W4 == Scalar x 1..=16 workers 0-bit BLAKE3 determinism with PhysicsControl,
    // hit reaction, partial ragdoll, and detachable limb!
    #[cfg(feature = "std")]
    {
        let run = |mode: SimdMode, workers: usize| -> [u8; 32] {
            let mut world = World3d::new();
            let mut cfg = *world.config();
            cfg.simd_mode = mode;
            world.set_config(cfg).unwrap();
            let scheduler = ResidentThreadPool::new(workers);
            add_floor(&mut world);
            let asset = RagdollAsset3d::humanoid_preset()
                .unwrap()
                .stabilized(StabilizeParams::default())
                .unwrap()
                .calculate_constraint_priorities(0)
                .unwrap();
            let origin = BodyPose3d::new(Vec3::new(0.0, 0.9, 0.0), Quat::IDENTITY);
            let poses = bind_poses(&asset, origin);
            let local_bind: Vec<_> = asset.bones().iter().map(|b| b.bind_pose).collect();
            let mut pool = RagdollPool3d::new(&mut world, asset.clone(), 2, origin).unwrap();
            let active = RagdollMode::ActiveDrive {
                stiffness: 900.0,
                damping: 55.0,
                max_torque: 200.0,
            };
            pool.activate(&mut world, 0, active, &poses, &poses, DT)
                .unwrap();
            pool.set_active_target(0, &local_bind).unwrap();
            pool.set_physics_control(
                0,
                PhysicsControlSettings3d {
                    enabled: true,
                    gravity_compensation: 0.75,
                    world_controls: vec![WorldSpaceControl3d::upright_pelvis()],
                    bone_controls: Vec::new(),
                },
            )
            .unwrap();
            pool.set_world_control_poses(0, &poses).unwrap();

            let poses2 = bind_poses(
                &asset,
                BodyPose3d::new(Vec3::new(3.0, 1.3, 0.0), Quat::IDENTITY),
            );
            pool.activate(&mut world, 1, RagdollMode::Kinematic, &poses2, &poses2, DT)
                .unwrap();
            pool.set_subtree_mode(&mut world, 1, 1, RagdollMode::Dynamic)
                .unwrap();

            for tick in 0..24 {
                if tick == 4 {
                    pool.apply_hit_reaction(&mut world, 0, 2, Vec3::new(0.0, 0.0, 20.0), 0.7, 0.25)
                        .unwrap();
                }
                if tick == 8 {
                    pool.detach_limb(&mut world, 1, 5).unwrap();
                }
                pool.step_with_scheduler(&mut world, DT, &scheduler)
                    .unwrap();
            }
            world.state_digest(DigestMode::ExactInternal).unwrap()
        };

        let reference = run(SimdMode::Scalar4, 1);
        for mode in [
            SimdMode::Scalar4,
            SimdMode::Wide4,
            #[cfg(target_arch = "x86_64")]
            SimdMode::Avx2,
        ] {
            for workers in 1..=16 {
                assert_eq!(
                    run(mode, workers),
                    reference,
                    "determinism mismatch under {mode:?} with {workers} workers"
                );
            }
        }
    }

    // 6C: RagdollPool3dF64 at 25 km with PhysicsControl + hit reaction + rollback parity.
    #[cfg(feature = "f64-world")]
    {
        let mut world = World3dF64::new();
        let origin_p = DVec3::new(25_000.0, 2.0, -25_000.0);
        let origin = BodyPose3d::new(origin_p, Quat::IDENTITY);
        let asset = RagdollAsset3d::humanoid_preset()
            .unwrap()
            .calculate_constraint_priorities(0)
            .unwrap();
        let mut poses = vec![origin; asset.bones().len()];
        asset.write_bind_poses(origin, &mut poses).unwrap();
        let local_bind: Vec<_> = asset.bones().iter().map(|b| b.bind_pose).collect();

        let mut pool: RagdollPool3dF64 =
            RagdollPool3dF64::new(&mut world, asset.clone(), 1, origin).unwrap();
        let mode = RagdollMode::ActiveDrive {
            stiffness: 900.0,
            damping: 55.0,
            max_torque: 200.0,
        };
        let slot = pool.spawn(&mut world, mode, &poses, &poses, DT).unwrap();
        pool.set_active_target(slot, &local_bind).unwrap();
        pool.set_physics_control(
            slot,
            PhysicsControlSettings3d {
                enabled: true,
                gravity_compensation: 1.0,
                world_controls: vec![WorldSpaceControl3d {
                    gravity_support: 1.0,
                    ..WorldSpaceControl3d::upright_pelvis()
                }],
                bone_controls: Vec::new(),
            },
        )
        .unwrap();
        pool.set_world_control_poses(slot, &poses).unwrap();

        let mut snap = World3dF64Snapshot::default();
        world.capture_snapshot(&mut snap);
        let mut snap_payload = Vec::new();
        pool.capture_state(&mut snap_payload);
        let mut out = vec![Transform3::IDENTITY; asset.bones().len()];
        for tick in 0..20 {
            if tick == 5 {
                pool.apply_hit_reaction(&mut world, slot, 4, Vec3::new(0.0, 0.0, 12.0), 0.7, 0.2)
                    .unwrap();
            }
            pool.step(&mut world, DT).unwrap();
        }
        let expected_digest = world.state_digest(DigestMode::ExactInternal).unwrap();
        pool.instance(slot)
            .unwrap()
            .read_world_poses_relative_to(&world, origin_p, &mut out)
            .unwrap();
        assert!(max_pivot_separation(&asset, &out) < 0.02);
        assert!(
            out[0].p.length() < 0.5,
            "25 km balance drifted: {:?}",
            out[0]
        );

        world.restore_snapshot(&snap).unwrap();
        pool.restore_state(&snap_payload).unwrap();
        for tick in 0..20 {
            if tick == 5 {
                pool.apply_hit_reaction(&mut world, slot, 4, Vec3::new(0.0, 0.0, 12.0), 0.7, 0.2)
                    .unwrap();
            }
            pool.step(&mut world, DT).unwrap();
        }
        assert_eq!(
            world.state_digest(DigestMode::ExactInternal).unwrap(),
            expected_digest
        );
    }
}

// ============================================================================
// Wave 3 Audit Regression Suite (Findings 5, 6, 7, 8)
// ============================================================================

#[cfg(feature = "articulation")]
#[test]
fn audit_f5_closed_loop_real_effective_inertia_passivity_and_kinematic_atomicity() {
    // 5A: 0.1 kg articulation link & 0.1 kg rigid body with pure damping (k = 0, c > 0)
    // must be unconditionally passive (never inject kinetic energy), including linear + angular!
    let mut world = World3d::new();
    world.set_gravity(Vec3::ZERO).unwrap();

    let light_body = LinkBody::from_diagonal(0.1, Vec3::ZERO, Vec3::splat(0.002));
    let mut tree = ArticulationTree::new(Base::Floating(light_body), Transform3::IDENTITY).unwrap();
    let l1 = tree
        .add_link(
            0,
            Transform3 {
                p: Vec3::new(0.25, 0.0, 0.0),
                q: Quat::IDENTITY,
            },
            light_body,
            ArticulationJoint::Spherical {
                swing_limit: None,
                twist_limit: None,
                drive: None,
            },
            JointState {
                velocity: Vec3::new(4.0, -3.0, 5.0),
                ..Default::default()
            },
        )
        .unwrap();
    tree.set_base_state(
        Transform3::IDENTITY,
        SpatialVec6 {
            linear: Vec3::new(2.0, -1.5, 1.0),
            angular: Vec3::new(-2.0, 3.0, 1.5),
        },
    )
    .unwrap();
    let aid = world.create_articulation(tree).unwrap();
    let link0 = world.articulation_link(aid, 0).unwrap();
    let link1 = world.articulation_link(aid, l1).unwrap();

    // Paired same-tree pure damping loop (linear + angular, high damping c = 500)
    let paired_damp = ClosedLoopJoint3d::new(
        ClosedLoopEndpoint3d::ArticulationLink {
            link: link0,
            local_anchor: Vec3::new(0.1, 0.05, 0.0),
            local_rot: Quat::IDENTITY,
        },
        ClosedLoopEndpoint3d::ArticulationLink {
            link: link1,
            local_anchor: Vec3::new(0.15, -0.05, 0.0),
            local_rot: Quat::IDENTITY,
        },
        0.0,
        500.0,
        10_000.0,
        0.0,
        500.0,
        10_000.0,
    )
    .unwrap();

    let kinetic_tree = |w: &World3d| -> f32 {
        let mut ke = 0.0f32;
        for l in [link0, link1] {
            let v = w.articulation_link_velocity(l).unwrap();
            ke += 0.5 * 0.1 * v.linear.length_squared() + 0.5 * 0.002 * v.angular.length_squared();
        }
        ke
    };
    let ke_before = kinetic_tree(&world);
    assert!(ke_before > 0.05);
    paired_damp.solve(&mut world, DT).unwrap();
    let ke_after = kinetic_tree(&world);
    assert!(
        ke_after <= ke_before + 1e-5,
        "paired 0.1 kg pure damping loop injected energy: before={ke_before} after={ke_after}"
    );

    // 5B: Dynamic articulation link vs Kinematic rigid anchor succeeds atomically and never
    // modifies the kinematic anchor; Dynamic vs Static anchor also succeeds; invalid second
    // endpoint leaves first endpoint completely untouched!
    let kin = world
        .create_body(BodyDesc3d::kinematic_at(Vec3::new(0.5, 0.0, 0.0)))
        .unwrap();
    world
        .set_body_linear_velocity(kin, Vec3::new(0.0, 1.0, 0.0))
        .unwrap();
    let dyn_vs_kin = ClosedLoopJoint3d::new(
        ClosedLoopEndpoint3d::ArticulationLink {
            link: link1,
            local_anchor: Vec3::ZERO,
            local_rot: Quat::IDENTITY,
        },
        ClosedLoopEndpoint3d::RigidBody {
            body: kin,
            local_anchor: Vec3::ZERO,
            local_rot: Quat::IDENTITY,
        },
        200.0,
        50.0,
        1000.0,
        50.0,
        10.0,
        500.0,
    )
    .unwrap();
    dyn_vs_kin.solve(&mut world, DT).unwrap();
    assert_eq!(
        world.body_velocity(kin).unwrap(),
        (Vec3::new(0.0, 1.0, 0.0), Vec3::ZERO)
    );

    let stat = world
        .create_body(BodyDesc3d::static_at(Vec3::new(0.5, 0.2, 0.0)))
        .unwrap();
    let dyn_vs_stat = ClosedLoopJoint3d::spherical(
        ClosedLoopEndpoint3d::ArticulationLink {
            link: link1,
            local_anchor: Vec3::ZERO,
            local_rot: Quat::IDENTITY,
        },
        ClosedLoopEndpoint3d::RigidBody {
            body: stat,
            local_anchor: Vec3::ZERO,
            local_rot: Quat::IDENTITY,
        },
        200.0,
        50.0,
        1000.0,
    )
    .unwrap();
    dyn_vs_stat.solve(&mut world, DT).unwrap();

    // Invalid second endpoint must fail BEFORE mutating endpoint A!
    let dead = world
        .create_body(BodyDesc3d::dynamic_at(Vec3::ZERO))
        .unwrap();
    world.destroy_body(dead).unwrap();
    let before_digest = world.state_digest(DigestMode::ExactInternal).unwrap();
    let broken_loop = ClosedLoopJoint3d::spherical(
        ClosedLoopEndpoint3d::ArticulationLink {
            link: link1,
            local_anchor: Vec3::ZERO,
            local_rot: Quat::IDENTITY,
        },
        ClosedLoopEndpoint3d::RigidBody {
            body: dead,
            local_anchor: Vec3::ZERO,
            local_rot: Quat::IDENTITY,
        },
        200.0,
        50.0,
        1000.0,
    )
    .unwrap();
    assert_eq!(
        broken_loop.solve(&mut world, DT),
        Err(baryx_3d::PhysicsError::InvalidHandle)
    );
    assert_eq!(
        world.state_digest(DigestMode::ExactInternal).unwrap(),
        before_digest
    );
}

#[cfg(feature = "articulation")]
fn floating_loop_endpoint(world: &mut World3d, position: Vec3) -> ClosedLoopEndpoint3d {
    let tree = ArticulationTree::new(
        Base::Floating(LinkBody::from_diagonal(1., Vec3::ZERO, Vec3::ONE)),
        Transform3 {
            p: position,
            q: Quat::IDENTITY,
        },
    )
    .unwrap();
    let tree = world.create_articulation(tree).unwrap();
    ClosedLoopEndpoint3d::ArticulationLink {
        link: world.articulation_link(tree, 0).unwrap(),
        local_anchor: Vec3::ZERO,
        local_rot: Quat::IDENTITY,
    }
}

#[cfg(feature = "articulation")]
#[test]
fn closed_loop_preserves_the_first_endpoint_when_the_second_load_overflows() {
    use baryx_3d::PhysicsError;

    let mut world = World3d::new();
    let end_a = floating_loop_endpoint(&mut world, Vec3::ZERO);
    let mut desc = BodyDesc3d::dynamic_at(Vec3::ZERO);
    desc.fixed_rotation = true;
    let body = world.create_body(desc).unwrap();
    world
        .attach_shape(
            body,
            ShapeDesc3d::new(Shape3d::Box(Box3d::try_new(Vec3::splat(0.5)).unwrap())),
        )
        .unwrap();
    let joint = ClosedLoopJoint3d::spherical(
        end_a,
        ClosedLoopEndpoint3d::RigidBody {
            body,
            local_anchor: Vec3::new(1e20, 1e20, 0.),
            local_rot: Quat::IDENTITY,
        },
        100.,
        10.,
        1e25,
    )
    .unwrap();
    let before = world.state_digest(DigestMode::ExactInternal).unwrap();
    assert_eq!(joint.solve(&mut world, DT), Err(PhysicsError::NonFinite));
    assert_eq!(
        world.state_digest(DigestMode::ExactInternal).unwrap(),
        before
    );

    let invalid_anchor = ClosedLoopJoint3d {
        end_b: ClosedLoopEndpoint3d::RigidBody {
            body,
            local_anchor: Vec3::splat(f32::NAN),
            local_rot: Quat::IDENTITY,
        },
        ..joint
    };
    assert_eq!(
        invalid_anchor.solve(&mut world, DT),
        Err(PhysicsError::NonFinite)
    );
    assert_eq!(
        world.state_digest(DigestMode::ExactInternal).unwrap(),
        before
    );

    world.set_body_enabled(body, false).unwrap();
    let before = world.state_digest(DigestMode::ExactInternal).unwrap();
    assert_eq!(
        joint.solve(&mut world, DT),
        Err(PhysicsError::InvalidParameter)
    );
    assert_eq!(
        world.state_digest(DigestMode::ExactInternal).unwrap(),
        before
    );

    world.destroy_body(body).unwrap();
    let before = world.state_digest(DigestMode::ExactInternal).unwrap();
    assert_eq!(
        joint.solve(&mut world, DT),
        Err(PhysicsError::InvalidHandle)
    );
    assert_eq!(
        world.state_digest(DigestMode::ExactInternal).unwrap(),
        before
    );
}

#[cfg(feature = "articulation")]
#[test]
fn mixed_and_cross_tree_closed_loops_converge() {
    for mixed in [true, false] {
        let mut world = World3d::new();
        world.set_gravity(Vec3::ZERO).unwrap();
        let end_a = floating_loop_endpoint(&mut world, Vec3::ZERO);
        let end_b = if mixed {
            let body = world.create_body(BodyDesc3d::dynamic_at(Vec3::X)).unwrap();
            world
                .attach_shape(
                    body,
                    ShapeDesc3d::new(Shape3d::Box(Box3d::try_new(Vec3::splat(0.5)).unwrap())),
                )
                .unwrap();
            ClosedLoopEndpoint3d::RigidBody {
                body,
                local_anchor: Vec3::ZERO,
                local_rot: Quat::IDENTITY,
            }
        } else {
            floating_loop_endpoint(&mut world, Vec3::X)
        };
        let joint = ClosedLoopJoint3d::spherical(end_a, end_b, 150., 25., 1000.).unwrap();
        assert_eq!(joint.solve(&mut world, DT).unwrap(), 1.);
        for _ in 0..180 {
            world.step(DT).unwrap();
            joint.solve(&mut world, DT).unwrap();
        }
        let separation = joint.solve(&mut world, DT).unwrap();
        assert!(separation < 1e-3, "mixed={mixed}, separation={separation}");
    }
}

#[cfg(feature = "articulation")]
#[test]
fn audit_f6_articulated_per_bone_grav_comp_native_feedforward_and_transactional_step() {
    let mut world = World3d::new();
    let asset = RagdollAsset3d::humanoid_preset().unwrap();
    // Pitch the skeleton forward so elbow hinge (local X) has a strong gravitational moment.
    let origin = BodyPose3d::new(
        Vec3::new(0.0, 2.0, 0.0),
        Quat::from_axis_angle(Vec3::X, PI * 0.4),
    );
    let local_bind: Vec<_> = asset.bones().iter().map(|b| b.bind_pose).collect();

    let mut bone_controls = vec![BoneControl3d::default(); asset.bones().len()];
    // Disable gravity compensation on bone 5 ONLY while global gravity_compensation == 1.0
    // (which equals native_gc == 1.0!).
    bone_controls[5].gravity_compensation_scale = 0.0;
    let mut art = ArticulatedRagdoll3d::spawn_with_control(
        &mut world,
        asset.clone(),
        origin,
        false,
        &[],
        &[],
        PhysicsControlSettings3d {
            enabled: true,
            gravity_compensation: 1.0,
            world_controls: vec![WorldSpaceControl3d::upright_pelvis()],
            bone_controls,
        },
    )
    .unwrap();

    // Use max_torque = 0.0 to prove native feedforward handles per-bone gravity compensation
    // without ever hijacking target_vel or overriding max_torque = 0!
    let zero_gains = RagdollDrive3d {
        stiffness: 0.0,
        damping: 0.0,
        max_torque: 0.0,
    };
    art.prepare_control(&mut world, &local_bind, zero_gains, DT)
        .unwrap();
    // All drives must remain None (max_torque = 0 respected!).
    for &link in art.link_ids().iter().skip(1) {
        assert_eq!(world.articulation_joint_drive(link).unwrap(), None);
    }
    // Bone 5 must have non-zero native feedforward torque cancelling native gravity comp,
    // while bone 6 (bone_scale = 1.0 == native_gc) has exact zero feedforward!
    assert_eq!(
        world
            .articulation_joint_feedforward_torque(art.link_ids()[6])
            .unwrap(),
        Vec3::ZERO
    );
    let ff5 = world
        .articulation_joint_feedforward_torque(art.link_ids()[5])
        .unwrap();
    assert!(
        ff5.length() > 1e-4,
        "expected non-zero residual feedforward torque on bone 5, got {ff5:?}"
    );

    // Transactional step_control rollback: fail via NaN in local_targets / invalid dt
    // and confirm drives, feedforward, world-control impulses, and hit_reaction all roll back!
    world.step(DT).unwrap();
    art.apply_hit_reaction(&mut world, 2, Vec3::new(0.0, 0.0, 5.0), 0.7, 0.25)
        .unwrap();
    let hit_before = art.hit_reaction();
    let digest_before = world.state_digest(DigestMode::ExactInternal).unwrap();
    assert_eq!(
        art.step_control(&mut world, &local_bind, zero_gains, f32::NAN),
        Err(baryx_3d::PhysicsError::NonFinite)
    );
    assert_eq!(art.hit_reaction(), hit_before);
    assert_eq!(
        world.state_digest(DigestMode::ExactInternal).unwrap(),
        digest_before
    );

    // Trigger failure inside `world.step` (dt = 100.0 passes `timestep(dt)` <= 1e3, fails world step
    // or invalid target fails prepare_control): verify full rollback!
    let mut bad_targets = local_bind.clone();
    bad_targets.last_mut().unwrap().q.x = f32::NAN;
    assert_eq!(
        art.step_control(
            &mut world,
            &bad_targets,
            RagdollDrive3d {
                stiffness: 100.0,
                damping: 10.0,
                max_torque: 50.0,
            },
            DT,
        ),
        Err(baryx_3d::PhysicsError::NonFinite)
    );
    assert_eq!(art.hit_reaction(), hit_before);
    assert_eq!(
        world.state_digest(DigestMode::ExactInternal).unwrap(),
        digest_before
    );
}

#[test]
fn audit_f7_physics_control_rollback_binary_shift_origin_bone_origin_vel_and_atomic_poses() {
    // 7A: RagdollPool3d controls + world_targets + hit_reaction survive snapshot, binary,
    // ExactInternal digest, and shift_origin(512.0)!
    {
        let mut world = World3d::new();
        let asset = RagdollAsset3d::humanoid_preset().unwrap();
        let origin = BodyPose3d::new(Vec3::new(512.0, 2.0, 0.0), Quat::IDENTITY);
        let poses = bind_poses(&asset, origin);
        let local_bind: Vec<_> = asset.bones().iter().map(|b| b.bind_pose).collect();
        let mut pool = RagdollPool3d::new(&mut world, asset.clone(), 1, origin).unwrap();
        let mode = RagdollMode::ActiveDrive {
            stiffness: 600.0,
            damping: 40.0,
            max_torque: 160.0,
        };
        let slot = pool.spawn(&mut world, mode, &poses, &poses, DT).unwrap();
        pool.set_active_target(slot, &local_bind).unwrap();

        let ctrl_a = PhysicsControlSettings3d {
            enabled: true,
            gravity_compensation: 0.9,
            world_controls: vec![WorldSpaceControl3d {
                gravity_support: 1.0,
                ..WorldSpaceControl3d::upright_pelvis()
            }],
            bone_controls: Vec::new(),
        };
        pool.set_physics_control(slot, ctrl_a.clone()).unwrap();
        pool.set_world_control_poses(slot, &poses).unwrap();

        // Atomic set_world_control_poses: NaN in last entry must not overwrite earlier targets!
        let digest_pre_bad = world.state_digest(DigestMode::ExactInternal).unwrap();
        let mut bad_poses = poses.clone();
        bad_poses[0].p.x += 10.0;
        bad_poses.last_mut().unwrap().p.y = f32::NAN;
        assert_eq!(
            pool.set_world_control_poses(slot, &bad_poses),
            Err(baryx_3d::PhysicsError::NonFinite)
        );
        assert_eq!(
            world.state_digest(DigestMode::ExactInternal).unwrap(),
            digest_pre_bad
        );

        // Snapshot + mutate controls + restore -> must restore `ctrl_a` and digest identically!
        let mut snap = World3dSnapshot::default();
        world.capture_snapshot(&mut snap);
        let mut snap_payload = Vec::new();
        pool.capture_state(&mut snap_payload);
        let digest_a = world.state_digest(DigestMode::ExactInternal).unwrap();

        pool.set_physics_control(slot, PhysicsControlSettings3d::default())
            .unwrap();
        let mut changed = Vec::new();
        pool.capture_state(&mut changed);
        assert_ne!(changed, snap_payload);
        world.restore_snapshot(&snap).unwrap();
        pool.restore_state(&snap_payload).unwrap();
        assert_eq!(pool.physics_control(slot), Some(ctrl_a.clone()));
        assert_eq!(
            world.state_digest(DigestMode::ExactInternal).unwrap(),
            digest_a
        );

        // Binary encode/decode roundtrip into a second pool with same topology!
        let mut bytes = Vec::new();
        world.encode_binary_state(&mut bytes).unwrap();
        let mut bytes_payload = Vec::new();
        pool.capture_state(&mut bytes_payload);
        let mut world2 = World3d::new();
        let mut pool2 = RagdollPool3d::new(&mut world2, asset.clone(), 1, origin).unwrap();
        world2.decode_binary_state(&bytes).unwrap();
        pool2.restore_state(&bytes_payload).unwrap();
        assert_eq!(pool2.physics_control(0), Some(ctrl_a.clone()));
        assert_eq!(
            world2.state_digest(DigestMode::ExactInternal).unwrap(),
            digest_a
        );

        // shift_origin(512.0, 0, 0) shifts world_targets in lockstep -> zero tracking error!
        world.set_gravity(Vec3::ZERO).unwrap();
        world.shift_origin(Vec3::new(512.0, 0.0, 0.0)).unwrap();
        pool.shift_origin(Vec3::new(512.0, 0.0, 0.0)).unwrap();
        let pelvis_before = world
            .body_transform(pool.instance(slot).unwrap().body_ids()[0])
            .unwrap();
        assert!(pelvis_before.p.x.abs() < 1e-4);
        pool.step(&mut world, DT).unwrap();
        let pelvis_after = world
            .body_transform(pool.instance(slot).unwrap().body_ids()[0])
            .unwrap();
        assert!(
            (pelvis_after.p - pelvis_before.p).length() < 1e-4,
            "shift_origin left unshifted world_targets: before={pelvis_before:?} after={pelvis_after:?}"
        );
    }

    // 7B: ArticulatedRagdoll3d controls + world_targets + hit_reaction survive snapshot,
    // binary, digest, shift_origin(512.0), and atomic set_world_control_poses!
    #[cfg(feature = "articulation")]
    {
        let mut world = World3d::new();
        world.set_gravity(Vec3::ZERO).unwrap();
        let asset = RagdollAsset3d::humanoid_preset().unwrap();
        let origin = BodyPose3d::new(Vec3::new(512.0, 2.0, 0.0), Quat::IDENTITY);
        let poses = bind_poses(&asset, origin);
        let local_bind: Vec<_> = asset.bones().iter().map(|b| b.bind_pose).collect();
        let ctrl = PhysicsControlSettings3d {
            enabled: true,
            gravity_compensation: 0.0,
            world_controls: vec![WorldSpaceControl3d::upright_pelvis()],
            bone_controls: Vec::new(),
        };
        let mut art = ArticulatedRagdoll3d::spawn_with_control(
            &mut world,
            asset.clone(),
            origin,
            false,
            &[],
            &[],
            ctrl.clone(),
        )
        .unwrap();
        art.set_world_control_poses(&poses).unwrap();

        let digest0 = world.state_digest(DigestMode::ExactInternal).unwrap();
        let mut bad_poses = poses.clone();
        bad_poses[0].p.x += 5.0;
        bad_poses.last_mut().unwrap().q.w = f32::NAN;
        assert_eq!(
            art.set_world_control_poses(&bad_poses),
            Err(baryx_3d::PhysicsError::NonFinite)
        );
        assert_eq!(
            world.state_digest(DigestMode::ExactInternal).unwrap(),
            digest0
        );

        let mut snap = World3dSnapshot::default();
        world.capture_snapshot(&mut snap);
        let mut snap_payload = Vec::new();
        art.capture_state(&mut snap_payload);
        art.set_physics_control(PhysicsControlSettings3d::default())
            .unwrap();
        let mut changed = Vec::new();
        art.capture_state(&mut changed);
        assert_ne!(changed, snap_payload);
        world.restore_snapshot(&snap).unwrap();
        art.restore_state(&snap_payload).unwrap();
        assert_eq!(art.physics_control(), ctrl);
        assert_eq!(
            world.state_digest(DigestMode::ExactInternal).unwrap(),
            digest0
        );

        world.shift_origin(Vec3::new(512.0, 0.0, 0.0)).unwrap();
        art.shift_origin(Vec3::new(512.0, 0.0, 0.0)).unwrap();
        let p0 = world.articulation_link_pose(art.link_ids()[0]).unwrap().p;
        assert!(p0.x.abs() < 1e-4);
        let gains = RagdollDrive3d {
            stiffness: 200.0,
            damping: 20.0,
            max_torque: 100.0,
        };
        art.step_control(&mut world, &local_bind, gains, DT)
            .unwrap();
        let p1 = world.articulation_link_pose(art.link_ids()[0]).unwrap().p;
        assert!(
            (p1 - p0).length() < 1e-4,
            "ArticulatedRagdoll3d shift_origin left unshifted world_targets: p0={p0:?} p1={p1:?}"
        );
    }

    // 7B-f64: f64 shift_origin(512.0) on BOTH RagdollPool3dF64 and ArticulatedRagdoll3d!
    #[cfg(feature = "f64-world")]
    {
        let mut world = World3dF64::new();
        world.set_gravity(Vec3::ZERO).unwrap();
        let asset = RagdollAsset3d::humanoid_preset().unwrap();
        let origin = BodyPose3d::new(DVec3::new(1024.0, 2.0, -512.0), Quat::IDENTITY);
        let mut poses = vec![origin; asset.bones().len()];
        asset.write_bind_poses(origin, &mut poses).unwrap();
        let local_bind: Vec<_> = asset.bones().iter().map(|b| b.bind_pose).collect();
        let mut pool: RagdollPool3dF64 =
            RagdollPool3dF64::new(&mut world, asset.clone(), 1, origin).unwrap();
        let slot = pool
            .spawn(
                &mut world,
                RagdollMode::ActiveDrive {
                    stiffness: 600.0,
                    damping: 40.0,
                    max_torque: 160.0,
                },
                &poses,
                &poses,
                DT,
            )
            .unwrap();
        pool.set_active_target(slot, &local_bind).unwrap();
        pool.set_physics_control(
            slot,
            PhysicsControlSettings3d {
                enabled: true,
                gravity_compensation: 0.0,
                world_controls: vec![WorldSpaceControl3d::upright_pelvis()],
                bone_controls: Vec::new(),
            },
        )
        .unwrap();
        pool.set_world_control_poses(slot, &poses).unwrap();

        #[cfg(feature = "articulation")]
        let mut art = {
            let art_origin = BodyPose3d::new(DVec3::new(1028.0, 2.0, -512.0), Quat::IDENTITY);
            let mut art_poses = vec![art_origin; asset.bones().len()];
            asset.write_bind_poses(art_origin, &mut art_poses).unwrap();
            let mut a = ArticulatedRagdoll3d::spawn_with_control(
                &mut world,
                asset.clone(),
                art_origin,
                false,
                &[],
                &[],
                PhysicsControlSettings3d {
                    enabled: true,
                    gravity_compensation: 0.0,
                    world_controls: vec![WorldSpaceControl3d::upright_pelvis()],
                    bone_controls: Vec::new(),
                },
            )
            .unwrap();
            a.set_world_control_poses(&art_poses).unwrap();
            a
        };

        world.shift_origin(DVec3::new(512.0, 0.0, -512.0)).unwrap();
        pool.shift_origin(DVec3::new(512.0, 0.0, -512.0)).unwrap();
        #[cfg(feature = "articulation")]
        art.shift_origin(DVec3::new(512.0, 0.0, -512.0)).unwrap();
        let p_pool_before = world
            .body_transform(pool.instance(slot).unwrap().body_ids()[0])
            .unwrap()
            .p;
        #[cfg(feature = "articulation")]
        let p_art_before = world.articulation_link_pose(art.link_ids()[0]).unwrap().p;

        pool.prepare_step(&mut world, DT).unwrap();
        #[cfg(feature = "articulation")]
        art.prepare_control(
            &mut world,
            &local_bind,
            RagdollDrive3d {
                stiffness: 200.0,
                damping: 20.0,
                max_torque: 100.0,
            },
            DT,
        )
        .unwrap();
        world.step(DT).unwrap();

        let p_pool_after = world
            .body_transform(pool.instance(slot).unwrap().body_ids()[0])
            .unwrap()
            .p;
        assert!(p_pool_after.sub_to_f32(p_pool_before).length() < 1e-4);
        #[cfg(feature = "articulation")]
        {
            let p_art_after = world.articulation_link_pose(art.link_ids()[0]).unwrap().p;
            assert!(p_art_after.sub_to_f32(p_art_before).length() < 1e-4);
        }
    }

    // 7C: Bone with non-zero COM offset spinning purely around COM (v_com == 0, v_origin != 0)
    // under pure world-space linear damping (k = 0, c > 0) must strictly lose kinetic energy!
    {
        let mut world = World3d::new();
        world.set_gravity(Vec3::ZERO).unwrap();
        let mut root = RagdollAsset3d::humanoid_preset().unwrap().bones()[0].clone();
        root.shape_local_pose = Transform3 {
            p: Vec3::new(0.5, 0.0, 0.0), // COM offset 0.5 m from bone origin
            q: Quat::IDENTITY,
        };
        let asset = RagdollAsset3d::new(vec![root], &[]).unwrap();
        let origin = BodyPose3d::new(Vec3::ZERO, Quat::IDENTITY);
        let poses = [origin];
        let mut pool = RagdollPool3d::new(&mut world, asset.clone(), 1, origin).unwrap();
        let slot = pool
            .spawn(&mut world, RagdollMode::Dynamic, &poses, &poses, DT)
            .unwrap();
        pool.set_physics_control(
            slot,
            PhysicsControlSettings3d {
                enabled: true,
                gravity_compensation: 0.0,
                world_controls: vec![WorldSpaceControl3d {
                    bone_index: 0,
                    linear_stiffness: Vec3::ZERO,
                    linear_damping: Vec3::splat(20.0),
                    max_force: 1000.0,
                    angular_stiffness: 0.0,
                    angular_damping: 0.0,
                    max_torque: 0.0,
                    gravity_support: 0.0,
                }],
                bone_controls: Vec::new(),
            },
        )
        .unwrap();
        let body = pool.instance(slot).unwrap().body_ids()[0];
        let m = asset.mass_properties()[0];
        // Pure spin around COM: v_com == 0, w == (0, 0, 4) -> v_origin = w x (-0.5, 0, 0) = (0, -2, 0).
        world
            .set_body_velocity(body, Vec3::ZERO, Vec3::new(0.0, 0.0, 4.0))
            .unwrap();
        let ke = |w: &World3d| -> f32 {
            let (v, omega) = w.body_velocity(body).unwrap();
            let q = w.body_transform(body).unwrap().q;
            let wl = q.inv_rotate(omega);
            0.5 * (m.mass * v.length_squared() + wl.dot(m.inertia.mul_vec3(wl)))
        };
        let ke0 = ke(&world);
        pool.step(&mut world, DT).unwrap();
        let ke1 = ke(&world);
        assert!(
            ke1 < ke0,
            "pure world-space linear damping at bone origin failed to dissipate spin energy: ke0={ke0} ke1={ke1}"
        );
    }
}

#[test]
fn audit_f8_pool_atomicity_autobreak_braces_subtree_root_and_respawn_parity() {
    use baryx_ragdoll::AdditionalJointDesc3d;

    // 8A: Auto-break destroys cross-cut additional_joints (shoulder brace), park->respawn
    // restores priority-sorted braces with extra_solver_iterations = 4 AND resets limb break
    // thresholds to asset defaults (None, None)!
    {
        let raw = RagdollAsset3d::humanoid_preset().unwrap();
        let pivot = raw.bind_poses()[2].p;
        let brace = AdditionalJointDesc3d {
            max_friction_torque: 0.0,
            bone_a: 4,
            bone_b: 6,
            frame: JointFrame3d {
                local_anchor_a: pivot - raw.bind_poses()[4].p,
                local_anchor_b: pivot - raw.bind_poses()[6].p,
                ..Default::default()
            },
            limits: RagdollJointLimits3d::SwingTwist {
                swing: PI,
                twist: (-PI, PI),
            },
        };
        let asset = raw
            .with_additional_joints(&[brace])
            .unwrap()
            .calculate_constraint_priorities(0)
            .unwrap();
        let mut world = World3d::new();
        let origin = BodyPose3d::new(Vec3::new(0.0, 2.0, 0.0), Quat::IDENTITY);
        let poses = bind_poses(&asset, origin);
        let mut pool = RagdollPool3d::new(&mut world, asset.clone(), 1, origin).unwrap();
        let slot = pool
            .spawn(&mut world, RagdollMode::Dynamic, &poses, &poses, DT)
            .unwrap();
        let brace_idx = asset.bones().len() - 1;
        assert!(
            pool.instance(slot)
                .unwrap()
                .live_joint_id(brace_idx)
                .is_some()
        );

        // Set break threshold on bone 4 (left upper arm) and break it via impulse.
        pool.set_limb_break_thresholds(&mut world, slot, 4, Some(40.0), Some(10.0))
            .unwrap();
        // Also set break threshold on bone 6 (right upper arm) WITHOUT breaking it, to verify
        // activate resets unbroken thresholds too!
        pool.set_limb_break_thresholds(&mut world, slot, 6, Some(999.0), Some(999.0))
            .unwrap();

        let left_arm = pool.instance(slot).unwrap().body_ids()[4];
        world
            .apply_impulse(left_arm, Vec3::new(-45.0, 0.0, 0.0))
            .unwrap();
        for _ in 0..8 {
            pool.step(&mut world, DT).unwrap();
        }
        assert_eq!(pool.is_limb_detached(slot, 4), Some(true));
        // Cross-cut shoulder brace (4 <-> 6) MUST be destroyed automatically!
        assert!(
            pool.instance(slot)
                .unwrap()
                .live_joint_id(brace_idx)
                .is_none(),
            "auto-break left cross-cut shoulder brace alive"
        );

        // Park -> respawn restores brace with extra_solver_iterations = 4 AND clears bone 6 thresholds!
        pool.park(&mut world, slot).unwrap();
        pool.spawn(&mut world, RagdollMode::Dynamic, &poses, &poses, DT)
            .unwrap();
        let restored_brace = pool
            .instance(slot)
            .unwrap()
            .live_joint_id(brace_idx)
            .expect("brace must be restored on respawn");
        assert_eq!(
            world
                .joint_desc(restored_brace)
                .unwrap()
                .extra_solver_iterations,
            4
        );
        let j6 = pool.instance(slot).unwrap().live_joint_id(5).unwrap();
        let d6 = world.joint_desc(j6).unwrap();
        assert_eq!(d6.break_force, None);
        assert_eq!(d6.break_torque, None);
    }

    // 8B: set_subtree_mode(slot, 0, mode) delegates to set_mode and syncs uniform mode.
    {
        let mut world = World3d::new();
        let asset = RagdollAsset3d::humanoid_preset().unwrap();
        let origin = BodyPose3d::new(Vec3::Y * 2.0, Quat::IDENTITY);
        let poses = bind_poses(&asset, origin);
        let mut pool = RagdollPool3d::new(&mut world, asset, 1, origin).unwrap();
        let slot = pool
            .spawn(&mut world, RagdollMode::Kinematic, &poses, &poses, DT)
            .unwrap();
        pool.set_subtree_mode(&mut world, slot, 1, RagdollMode::Dynamic)
            .unwrap();
        assert!(pool.instance(slot).unwrap().is_partial());
        pool.set_subtree_mode(&mut world, slot, 0, RagdollMode::Dynamic)
            .unwrap();
        assert_eq!(pool.instance(slot).unwrap().mode(), RagdollMode::Dynamic);
        assert!(!pool.instance(slot).unwrap().is_partial());
    }

    // 8C: Failed prepare_step rolls back SlotState (hit_reaction, detached, live_joints, tick) atomically!
    {
        let mut world = World3d::new();
        let asset = RagdollAsset3d::humanoid_preset().unwrap();
        let origin = BodyPose3d::new(Vec3::Y * 2.0, Quat::IDENTITY);
        let poses = bind_poses(&asset, origin);
        let mut pool = RagdollPool3d::new(&mut world, asset, 2, origin).unwrap();
        pool.activate(&mut world, 0, RagdollMode::Dynamic, &poses, &poses, DT)
            .unwrap();
        pool.activate(&mut world, 1, RagdollMode::Dynamic, &poses, &poses, DT)
            .unwrap();
        pool.apply_hit_reaction(&mut world, 0, 2, Vec3::new(0.0, 0.0, 10.0), 0.7, 0.25)
            .unwrap();
        let hit0_before = pool.hit_reaction(0).unwrap();
        // Destroy a body in slot 1 so `prepare_step` advances slot 0 then fails on slot 1!
        let bad_body = pool.instance(1).unwrap().body_ids()[0];
        world.destroy_body(bad_body).unwrap();
        let digest_before = world.state_digest(DigestMode::ExactInternal).unwrap();
        assert_eq!(
            pool.prepare_step(&mut world, DT),
            Err(baryx_3d::PhysicsError::InvalidHandle)
        );
        assert_eq!(
            pool.hit_reaction(0).unwrap(),
            hit0_before,
            "failed prepare_step leaked slot 0 hit_reaction advance"
        );
        assert_eq!(
            world.state_digest(DigestMode::ExactInternal).unwrap(),
            digest_before
        );
    }

    // 8D: Mid-activate and mid-park CapacityExceeded (tight 1-page CoW budget pinned by snapshot)
    // rolls back ALL bodies atomically so controller & world never desync!
    {
        let mut world = World3d::new();
        // Create 256 filler bodies so the ragdoll's bodies straddle CoW page 0 and page 1.
        for i in 0..250 {
            world
                .create_body(BodyDesc3d::static_at(Vec3::new(
                    100.0 + i as f32,
                    -10.0,
                    0.0,
                )))
                .unwrap();
        }
        let asset = RagdollAsset3d::humanoid_preset().unwrap();
        let origin = BodyPose3d::new(Vec3::Y * 2.0, Quat::IDENTITY);
        let poses = bind_poses(&asset, origin);
        let mut pool = RagdollPool3d::new(&mut world, asset, 1, origin).unwrap();
        // Reserve only 1 spare CoW page while ragdoll spans 2 body pages; capture a snapshot to
        // share both pages, so migrating body #0 consumes the lone spare page and body #6 fails
        // with CapacityExceeded!
        world.reserve_rollback_capacity(280, 64, 64, 1).unwrap();
        let mut snap = World3dSnapshot::default();
        world.capture_snapshot(&mut snap);
        let digest_parked = world.state_digest(DigestMode::ExactInternal).unwrap();
        assert_eq!(
            pool.activate(&mut world, 0, RagdollMode::Dynamic, &poses, &poses, DT),
            Err(baryx_3d::PhysicsError::CapacityExceeded)
        );
        assert_eq!(pool.instance(0).unwrap().mode(), RagdollMode::Parked);
        assert!(
            pool.instance(0)
                .unwrap()
                .body_ids()
                .iter()
                .all(|&b| world.is_body_enabled(b) == Some(false)),
            "failed mid-activate left partial bodies enabled"
        );
        assert_eq!(
            world.state_digest(DigestMode::ExactInternal).unwrap(),
            digest_parked
        );

        // Now drop the snapshot, allow 2 spare pages so activate succeeds cleanly, then drop back
        // to 1 spare page with a fresh snapshot pinning both pages and verify mid-park
        // CapacityExceeded also rolls back atomically!
        drop(snap);
        world.reserve_rollback_capacity(280, 64, 64, 2).unwrap();
        pool.activate(&mut world, 0, RagdollMode::Dynamic, &poses, &poses, DT)
            .unwrap();
        world.reserve_rollback_capacity(280, 64, 64, 1).unwrap();
        let mut snap_live = World3dSnapshot::default();
        world.capture_snapshot(&mut snap_live);
        let digest_live = world.state_digest(DigestMode::ExactInternal).unwrap();
        assert_eq!(
            pool.park(&mut world, 0),
            Err(baryx_3d::PhysicsError::CapacityExceeded)
        );
        assert_eq!(pool.instance(0).unwrap().mode(), RagdollMode::Dynamic);
        assert!(
            pool.instance(0)
                .unwrap()
                .body_ids()
                .iter()
                .all(|&b| world.is_body_enabled(b) == Some(true)),
            "failed mid-park left partial bodies disabled"
        );
        assert_eq!(
            world.state_digest(DigestMode::ExactInternal).unwrap(),
            digest_live
        );
    }
}
