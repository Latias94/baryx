//! Dual-space `PhysicsControl` on an `ArticulatedRagdoll3d` (world-space pelvis balance,
//! parent-space PD gains, RNEA gravity compensation, and damped least-squares multibody IK),
//! paired with native world-owned `ClosedLoopJoint3d` (`attach_native`) two-handed holds and
//! a `RagdollPool3d` demonstrating partial ragdoll (`set_subtree_mode`) and runtime limb
//! detachment (`detach_limb`).

use baryx::d3::prelude::*;
use baryx::math::{cos, sin};
use baryx::ragdoll::*;

const DT: f32 = 1.0 / 120.0;

fn main() -> Result<(), PhysicsError> {
    let mut world = World3d::new();
    let floor = world.create_body(BodyDesc3d::static_at(Vec3::new(0.0, -0.25, 0.0)))?;
    world.attach_shape(
        floor,
        ShapeDesc3d::new(Shape3d::Box(Box3d::try_new(Vec3::new(16.0, 0.25, 16.0))?)),
    )?;

    // 1. Harden humanoid preset with root-to-leaf constraint priorities & bind-pose separation.
    let asset = RagdollAsset3d::humanoid_preset()?
        .calculate_constraint_priorities(1)?
        .disable_parent_child_collisions_with_separation(None, 0.01)?;
    assert!(asset.has_constraint_priorities());
    assert!(asset.constraint_priorities()[0] > asset.constraint_priorities()[5]);

    // 2. Spawn an ArticulatedRagdoll3d with dual-space PhysicsControl + RNEA gravity compensation.
    let spawn = BodyPose3d::new(Vec3::new(0.0, 0.95, 0.0), Quat::IDENTITY);
    let mut pelvis_ctrl = WorldSpaceControl3d::upright_pelvis();
    pelvis_ctrl.gravity_support = 0.85;
    let control = PhysicsControlSettings3d {
        enabled: true,
        gravity_compensation: 1.0,
        world_controls: vec![pelvis_ctrl],
        bone_controls: vec![BoneControl3d::default(); asset.bones().len()],
    };
    let mut art = ArticulatedRagdoll3d::spawn_with_control(
        &mut world,
        asset.clone(),
        spawn,
        false,
        &[],
        &[],
        control,
    )?;
    art.set_world_control_target(0, spawn, Vec3::ZERO, Vec3::ZERO)?;

    // Inspect exact RNEA generalized gravity torques `g(q)`.
    let mut grav_tau = vec![0.0_f32; art.dof_count()];
    art.compute_gravity_torques(&world, &mut grav_tau)?;
    let grav_norm: f32 = grav_tau.iter().map(|t| t * t).sum();
    assert!(grav_norm > 0.0, "RNEA gravity torques must be non-zero");

    // 3. Standalone `ArticulationTree::solve_ik_target` reaching a moving 3D waypoint.
    let mut arm_tree = ArticulationTree::new(Base::Fixed, Transform3::IDENTITY)?;
    let link_body =
        LinkBody::from_diagonal(1.5, Vec3::new(0.0, 0.25, 0.0), Vec3::new(0.03, 0.01, 0.03));
    arm_tree.add_link(
        0,
        Transform3::IDENTITY,
        link_body,
        ArticulationJoint::Spherical {
            swing_limit: Some(2.4),
            twist_limit: Some((-1.5, 1.5)),
            drive: None,
        },
        JointState::default(),
    )?;
    arm_tree.add_link(
        1,
        Transform3 {
            p: Vec3::new(0.0, 0.5, 0.0),
            q: Quat::IDENTITY,
        },
        link_body,
        ArticulationJoint::Revolute {
            axis: Vec3::Z,
            limits: Some((-2.2, 2.2)),
            drive: None,
        },
        JointState::default(),
    )?;
    let moving_target = Vec3::new(0.45, 0.55, 0.25);
    let ik_res = arm_tree.solve_ik_target(
        IkTarget3d::position(2, Vec3::new(0.0, 0.5, 0.0), moving_target),
        IkSettings3d {
            max_iterations: 48,
            ..Default::default()
        },
        None,
    )?;
    assert!(
        ik_res.position_error < 0.02,
        "DLS IK should converge to moving target: err={}",
        ik_res.position_error
    );

    // 4. Two-handed baton held via two `ClosedLoopJoint3d` constraints on left/right forearms (bones 5 & 7).
    let baton_pos = Vec3::new(0.0, 1.05, 0.32);
    let baton = world.create_body(BodyDesc3d::dynamic_at(baton_pos))?;
    let mut baton_shape =
        ShapeDesc3d::new(Shape3d::Box(Box3d::try_new(Vec3::new(0.32, 0.03, 0.03))?));
    baton_shape.density = 120.0;
    world.attach_shape(baton, baton_shape)?;

    let grip_in_link = Vec3::new(0.0, -0.10, 0.0);
    let grip_in_bone = asset.bones()[5]
        .joint
        .ok_or(PhysicsError::InvalidParameter)?
        .child_frame
        .transform_point(grip_in_link);
    let left_grip = ClosedLoopJoint3d::spherical(
        ClosedLoopEndpoint3d::ArticulationLink {
            link: art.link_ids()[5],
            local_anchor: grip_in_link,
            local_rot: Quat::IDENTITY,
        },
        ClosedLoopEndpoint3d::RigidBody {
            body: baton,
            local_anchor: Vec3::new(-0.24, 0.0, 0.0),
            local_rot: Quat::IDENTITY,
        },
        900.0,
        45.0,
        600.0,
    )?;
    let right_grip = ClosedLoopJoint3d::spherical(
        ClosedLoopEndpoint3d::ArticulationLink {
            link: art.link_ids()[7],
            local_anchor: Vec3::new(0.0, -0.10, 0.0),
            local_rot: Quat::IDENTITY,
        },
        ClosedLoopEndpoint3d::RigidBody {
            body: baton,
            local_anchor: Vec3::new(0.24, 0.0, 0.0),
            local_rot: Quat::IDENTITY,
        },
        900.0,
        45.0,
        600.0,
    )?;
    left_grip.attach_native(&mut world)?;
    right_grip.attach_native(&mut world)?;
    assert_eq!(world.articulation_loop_count(), 2);

    // 5. Maximal-coordinate `RagdollPool3d` slot for partial ragdoll (`set_subtree_mode`) + `detach_limb`.
    let pool_origin = BodyPose3d::new(Vec3::new(3.0, 1.05, 0.0), Quat::IDENTITY);
    let mut pool = RagdollPool3d::new(&mut world, asset.clone(), 1, pool_origin)?;
    let mut bind_world = vec![pool_origin; asset.bones().len()];
    asset.write_bind_poses(pool_origin, &mut bind_world)?;
    let slot = pool.spawn(
        &mut world,
        RagdollMode::Kinematic,
        &bind_world,
        &bind_world,
        DT,
    )?;
    // Keep pelvis/legs kinematic while letting the upper torso & arms go dynamically active.
    pool.set_subtree_mode(
        &mut world,
        slot,
        2, // chest + head + both arms
        RagdollMode::ActiveDrive {
            stiffness: 900.0,
            damping: 55.0,
            max_torque: 180.0,
        },
    )?;
    assert!(pool.instance(slot).unwrap().is_partial());

    let mut local_targets: Vec<Transform3> = asset.bones().iter().map(|b| b.bind_pose).collect();
    pool.set_active_target(slot, &local_targets)?;

    let gains = RagdollDrive3d {
        stiffness: 1200.0,
        damping: 65.0,
        max_torque: 240.0,
    };

    let mut ragdoll_ik_err = 0.0_f32;

    for tick in 1..=120u32 {
        let phase = tick as f32 * DT * 2.5;
        let reach = Vec3::new(-0.26, 1.08 + 0.08 * sin(phase), 0.30 + 0.05 * cos(phase));
        let res = art.solve_ik(
            &world,
            IkTarget3d::position(5, grip_in_bone, reach),
            IkSettings3d {
                max_iterations: 16,
                ..Default::default()
            },
            &mut local_targets,
        )?;
        ragdoll_ik_err = res.position_error;

        if tick == 60 {
            // Runtime limb detachment on right forearm (bone 7) of the pooled partial ragdoll.
            pool.detach_limb(&mut world, slot, 7)?;
            assert_eq!(pool.is_limb_detached(slot, 7), Some(true));
        }

        art.prepare_control(&mut world, &local_targets, gains, DT)?;
        pool.prepare_step(&mut world, DT)?;
        world.step(DT)?;
    }

    let mut art_poses = vec![Transform3::IDENTITY; art.link_ids().len()];
    art.read_world_poses(&world, &mut art_poses)?;
    let pelvis_y = art_poses[0].p.y;
    let baton_tf = world.body_transform(baton).unwrap();
    let baton_y = baton_tf.p.y;
    let left_link = world.articulation_link_pose(art.link_ids()[5])?;
    let right_link = world.articulation_link_pose(art.link_ids()[7])?;
    let last_left_sep = (left_link.p + left_link.q.rotate(grip_in_link)
        - (baton_tf.p + baton_tf.q.rotate(Vec3::new(-0.24, 0.0, 0.0))))
    .length();
    let last_right_sep = (right_link.p + right_link.q.rotate(Vec3::new(0.0, -0.10, 0.0))
        - (baton_tf.p + baton_tf.q.rotate(Vec3::new(0.24, 0.0, 0.0))))
    .length();

    assert!(
        pelvis_y > 0.70,
        "world-space balance + RNEA gravity comp should keep pelvis upright: pelvis_y={pelvis_y}"
    );
    assert!(
        baton_y > 0.55 && last_left_sep < 0.20 && last_right_sep < 0.20,
        "two-handed ClosedLoopJoint3d should keep baton held: y={baton_y} sep=({last_left_sep},{last_right_sep})"
    );
    assert_eq!(pool.is_limb_detached(slot, 7), Some(true));

    println!(
        "pelvis_priority={} arm_ik_err={:.4}m ragdoll_ik_err={ragdoll_ik_err:.4}m pelvis_y={pelvis_y:.3}m baton_y={baton_y:.3}m grip_sep=({last_left_sep:.3},{last_right_sep:.3})m partial_ragdoll={} limb7_detached={}",
        asset.constraint_priorities()[0],
        ik_res.position_error,
        pool.instance(slot).unwrap().is_partial(),
        pool.is_limb_detached(slot, 7).unwrap_or(false),
    );
    Ok(())
}
