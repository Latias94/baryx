//! Wave 3 Track 3D — 6-Layer Ragdoll & Articulation Parity Verification Suite.
#![forbid(unsafe_code)]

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
use baryx_foundation::math::{atan2, max_f32, sqrt_f32};
#[cfg(feature = "articulation")]
use baryx_ragdoll::ArticulatedRagdoll3d;
#[cfg(feature = "f64-world")]
use baryx_ragdoll::RagdollPool3dF64;
use baryx_ragdoll::{
    BoneControl3d, ClosedLoopEndpoint3d, ClosedLoopJoint3d, PhysicsControlSettings3d,
    RagdollAsset3d, RagdollBoneDesc3d, RagdollDrive3d, RagdollJointDesc3d, RagdollJointLimits3d,
    RagdollMaterial3d, RagdollMode, RagdollPool3d, StabilizeParams, WorldSpaceControl3d,
    attach_closed_loop_joint,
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
                lh_pose.p + Vec3::new(0.05, 0.1, 0.15),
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
        world.restore_snapshot(&snap_intact).unwrap();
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
