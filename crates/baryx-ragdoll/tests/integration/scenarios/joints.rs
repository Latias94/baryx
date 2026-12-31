use super::*;
use baryx_3d::{InlineScheduler, Sphere3d};
use baryx_core::RollbackParticipant;
use baryx_foundation::math::{max_f32, sin};
use baryx_ragdoll::{
    RagdollBoneDesc3d, RagdollDrive3d, RagdollJointDesc3d,
    RagdollJointLimits3d::{self, Revolute, SwingTwist},
    RagdollMode, RagdollPool3d,
};
use core::f32::consts::PI;

const ACTIVE: RagdollMode = RagdollMode::ActiveDrive {
    stiffness: 120.0,
    damping: 15.0,
    max_torque: 80.0,
};

fn pair(limits: RagdollJointLimits3d, rotation: Quat) -> RagdollAsset3d {
    // Concentric, mutually filtered spheres isolate the angular response.
    let root = RagdollBoneDesc3d {
        parent: None,
        bind_pose: Transform3::IDENTITY,
        shape: Shape3d::Sphere(Sphere3d::try_new(0.2).unwrap()),
        shape_local_pose: Transform3::IDENTITY,
        density: 1000.0,
        material: Default::default(),
        joint: None,
    };
    let child = RagdollBoneDesc3d {
        parent: Some(0),
        bind_pose: Transform3 {
            q: rotation,
            ..Transform3::IDENTITY
        },
        joint: Some(RagdollJointDesc3d {
            max_friction_torque: 0.0,
            parent_frame: Transform3::IDENTITY,
            child_frame: Transform3::IDENTITY,
            limits,
            drive: RagdollDrive3d {
                stiffness: 120.0,
                damping: 15.0,
                max_torque: 80.0,
            },
        }),
        ..root.clone()
    };
    RagdollAsset3d::new(vec![root, child], &[]).unwrap()
}

fn start(asset: RagdollAsset3d, mode: RagdollMode) -> (World3d, RagdollPool3d) {
    let mut world = World3d::new();
    world.set_gravity(Vec3::ZERO).unwrap();
    let origin = BodyPose3d::new(Vec3::ZERO, Quat::IDENTITY);
    let poses = bind(&asset, origin);
    let mut pool = RagdollPool3d::new(&mut world, asset, 1, origin).unwrap();
    pool.spawn(&mut world, mode, &poses, &poses, DT).unwrap();
    (world, pool)
}

fn half_turn() -> Quat {
    Quat::from_xyzw(-1.0, 0.0, 0.0, 0.0)
}

fn target(q: Quat) -> [Transform3; 2] {
    [
        Transform3::IDENTITY,
        Transform3 {
            q,
            ..Transform3::IDENTITY
        },
    ]
}

fn track(asset: RagdollAsset3d, q: Quat) -> Quat {
    let (mut world, mut pool) = start(asset, ACTIVE);
    pool.set_active_target(0, &target(q)).unwrap();
    for _ in 0..180 {
        pool.step(&mut world, DT).unwrap();
    }
    let mut poses = [Transform3::IDENTITY; 2];
    pool.instance(0)
        .unwrap()
        .read_local_bone_poses(&world, &mut poses)
        .unwrap();
    poses[1].q
}

#[test]
fn hinge_projects_half_turn_and_nearest_wrapped_stop() {
    let limits = Revolute { angle: (-PI, 0.0) };
    let exact = track(pair(limits, half_turn()), half_turn());
    assert!(exact.x.abs() > 0.9999, "{exact:?}");
    let driven = track(pair(limits, Quat::IDENTITY), half_turn());
    assert!(driven.x.abs() > 0.9999, "{driven:?}");
    let wrapped = track(
        pair(Revolute { angle: (-3.0, 0.0) }, Quat::IDENTITY),
        Quat::from_axis_angle(Vec3::X, -3.15),
    );
    assert!(
        (wrapped.twist_angle(Vec3::X) + 3.0).abs() < 0.01,
        "{wrapped:?}"
    );
}

fn hinges(angle: (f32, f32)) -> [RagdollJointLimits3d; 3] {
    [
        Revolute { angle },
        SwingTwist {
            swing: 0.0,
            twist: angle,
        },
        SwingTwist {
            swing: 1e-30,
            twist: angle,
        },
    ]
}

#[test]
fn wide_hinge_drive_traverses_the_admissible_arc() {
    for limits in hinges((-2.5, 2.5)) {
        let initial = Quat::from_axis_angle(Vec3::X, -2.0);
        let result = track(pair(limits, initial), Quat::from_axis_angle(Vec3::X, 2.0));
        assert!(
            (result.twist_angle(Vec3::X) - 2.0).abs() < 0.01,
            "{limits:?} {result:?}"
        );
    }
}

#[cfg(feature = "articulation")]
#[test]
fn articulated_half_turn_and_wrapped_targets_use_revolute_coordinates() {
    use baryx_ragdoll::ArticulatedRagdoll3d;
    for (angle, initial, goal, expected) in [
        ((-PI, 0.0), half_turn(), half_turn(), -PI),
        ((-PI, 0.0), Quat::IDENTITY, half_turn(), -PI),
        (
            (-3.0, 0.0),
            Quat::IDENTITY,
            Quat::from_axis_angle(Vec3::X, -3.15),
            -3.0,
        ),
    ] {
        for limits in hinges(angle) {
            let mut world = World3d::new();
            world.set_gravity(Vec3::ZERO).unwrap();
            let asset = pair(limits, initial);
            let gains = asset.bones()[1].joint.unwrap().drive;
            let tree = ArticulatedRagdoll3d::spawn(&mut world, asset, drop_pose()).unwrap();
            let child = tree.link_ids()[1];
            let state = world.articulation_joint_state(child).unwrap();
            assert_eq!(
                state.position,
                if initial == half_turn() { -PI } else { 0.0 }
            );
            tree.set_active_target(&mut world, &target(goal), gains)
                .unwrap();
            for _ in 0..180 {
                world.step(DT).unwrap();
            }
            let final_angle = world.articulation_joint_state(child).unwrap().position;
            assert!(
                (final_angle - expected).abs() < 0.01,
                "{limits:?} {final_angle}"
            );
        }
    }
}

#[test]
fn passive_swing_overhang_does_not_wake_sleeping_pair() {
    let asset = pair(
        SwingTwist {
            swing: 0.2,
            twist: (-1.0, 1.0),
        },
        Quat::IDENTITY,
    );
    let (mut world, mut pool) = start(asset, RagdollMode::Dynamic);
    let child = pool.instance(0).unwrap().body_ids()[1];
    world
        .set_body_transform(child, Vec3::ZERO, Quat::from_axis_angle(Vec3::Y, 0.2001))
        .unwrap();
    // No preparation is needed for passive limits.
    for _ in 0..120 {
        world
            .step_with_filter(DT, &InlineScheduler, &pool.collision_filter())
            .unwrap();
    }
    assert_eq!(world.awake_dynamic_body_count(), 0);
    for _ in 0..120 {
        pool.step(&mut world, DT).unwrap();
        assert_eq!(world.awake_dynamic_body_count(), 0);
    }
    world
        .set_body_transform(child, Vec3::ZERO, Quat::from_axis_angle(Vec3::Y, 0.28))
        .unwrap();
    pool.prepare_step(&mut world, DT).unwrap();
    assert_eq!(world.body_velocity(child).unwrap().1, Vec3::ZERO);
    world.step(DT).unwrap();
    assert!(world.body_transform(child).unwrap().q.y < Quat::from_axis_angle(Vec3::Y, 0.28).y);
}

#[test]
fn finite_huge_damping_torque_is_capped_before_squaring() {
    let asset = pair(Revolute { angle: (-PI, PI) }, Quat::IDENTITY);
    let inertia = asset.bones()[0]
        .shape
        .try_mass_properties(1000.0)
        .unwrap()
        .inertia
        .xx;
    let (mut world, mut pool) = start(asset, ACTIVE);
    let ids = pool.instance(0).unwrap().body_ids();
    let (parent, child) = (ids[0], ids[1]);
    world
        .set_body_angular_velocity(child, Vec3::X * 1e25)
        .unwrap();
    pool.prepare_step(&mut world, DT).unwrap();
    assert_eq!(world.body_velocity(parent).unwrap().1, Vec3::ZERO);
    world.set_body_damping(parent, 0., 0.).unwrap();
    world.step(DT).unwrap();
    let angular = world.body_velocity(parent).unwrap().1;
    assert!(
        (angular.x * inertia - 80.0 * DT).abs() < 1e-5,
        "{angular:?}"
    );
}

#[test]
fn failed_world_step_undoes_drives_and_preparation_replays_once() {
    use baryx_3d::{DigestMode, PhysicsError, World3dSnapshot};
    let asset = pair(Revolute { angle: (-1., 1.) }, Quat::IDENTITY);
    let (mut world, mut pool) = start(asset, ACTIVE);
    let child = pool.instance(0).unwrap().body_ids()[1];
    pool.set_active_target(0, &target(Quat::from_axis_angle(Vec3::X, 0.5)))
        .unwrap();
    floor(&mut world);
    world.reserve_rollback_capacity(4, 4, 0, 8).unwrap();
    let digest = |w: &World3d| w.state_digest(DigestMode::ExactInternal).unwrap();
    let before = digest(&world);
    assert_eq!(
        pool.step(&mut world, DT),
        Err(PhysicsError::CapacityExceeded)
    );
    assert_eq!(digest(&world), before);
    world.reserve_rollback_capacity(4, 4, 16, 8).unwrap();
    let mut unprepared = World3dSnapshot::default();
    world.capture_snapshot(&mut unprepared);
    let mut unprepared_payload = Vec::new();
    pool.capture_state(&mut unprepared_payload);
    pool.step(&mut world, DT).unwrap();
    let success = digest(&world);
    world.restore_snapshot(&unprepared).unwrap();
    pool.restore_state(&unprepared_payload).unwrap();
    pool.prepare_step(&mut world, DT).unwrap();
    assert_eq!(world.body_velocity(child).unwrap().1, Vec3::ZERO);
    let mut prepared = World3dSnapshot::default();
    world.capture_snapshot(&mut prepared);
    let mut prepared_payload = Vec::new();
    pool.capture_state(&mut prepared_payload);
    world.restore_snapshot(&unprepared).unwrap();
    pool.restore_state(&unprepared_payload).unwrap();
    world.restore_snapshot(&prepared).unwrap();
    pool.restore_state(&prepared_payload).unwrap();
    let driven = digest(&world);
    assert_eq!(
        pool.prepare_step(&mut world, DT),
        Err(PhysicsError::InvalidParameter)
    );
    assert_eq!(digest(&world), driven);
    world
        .step_with_filter(DT, &InlineScheduler, &pool.collision_filter())
        .unwrap();
    assert!(world.body_velocity(child).unwrap().1.x > 0.);
    assert_eq!(digest(&world), success);
}

#[test]
fn slot_reuse_and_live_reactivation_discard_pending_force_and_torque() {
    for count in [1, 2] {
        let run = |reuse: Option<bool>| {
            let pair = pair(Revolute { angle: (-1., 1.) }, Quat::IDENTITY);
            let asset = RagdollAsset3d::new(pair.bones()[..count].to_vec(), &[]).unwrap();
            let poses = bind(&asset, BodyPose3d::new(Vec3::ZERO, Quat::IDENTITY));
            let (mut world, mut pool) = start(asset, RagdollMode::Dynamic);
            let body = pool.instance(0).unwrap().body_ids()[0];
            if let Some(park) = reuse {
                world.apply_force(body, Vec3::Y * 100.).unwrap();
                world.apply_torque(body, Vec3::X * 20.).unwrap();
                if park {
                    pool.park(&mut world, 0).unwrap();
                    pool.spawn(&mut world, RagdollMode::Dynamic, &poses, &poses, DT)
                        .unwrap();
                } else {
                    pool.activate(&mut world, 0, RagdollMode::Dynamic, &poses, &poses, DT)
                        .unwrap();
                }
            }
            pool.step(&mut world, DT).unwrap();
            world.body_velocity(body).unwrap()
        };
        let fresh = run(None);
        assert_eq!(run(Some(false)), fresh);
        assert_eq!(run(Some(true)), fresh);
    }
}

#[test]
fn wide_twist_with_swing_tracks_the_legal_arc() {
    for tilt in [0., 0.12] {
        let swing = Quat::from_axis_angle(Vec3::Y, tilt);
        let initial = swing * Quat::from_axis_angle(Vec3::X, -2.);
        let goal = swing * Quat::from_axis_angle(Vec3::X, 2.);
        let asset = pair(
            SwingTwist {
                swing: 0.2,
                twist: (-2.5, 2.5),
            },
            initial,
        );
        let result = track(asset.clone(), goal);
        assert!(
            (result.twist_angle(Vec3::X) - 2.).abs() < 0.01 && result.dot(goal).abs() > 0.9999,
            "{result:?}"
        );
        #[cfg(feature = "articulation")]
        {
            let mut world = World3d::new();
            world.set_gravity(Vec3::ZERO).unwrap();
            let gains = asset.bones()[1].joint.unwrap().drive;
            let tree =
                baryx_ragdoll::ArticulatedRagdoll3d::spawn(&mut world, asset, drop_pose()).unwrap();
            tree.set_active_target(&mut world, &target(goal), gains)
                .unwrap();
            for _ in 0..180 {
                world.step(DT).unwrap();
            }
            let result = world
                .articulation_joint_state(tree.link_ids()[1])
                .unwrap()
                .orientation;
            assert!(
                (result.twist_angle(Vec3::X) - 2.).abs() < 0.01 && result.dot(goal).abs() > 0.9999,
                "{result:?}"
            );
        }
    }
}

fn free_ball(q: Quat) -> RagdollAsset3d {
    pair(
        SwingTwist {
            swing: PI,
            twist: (-PI, PI),
        },
        q,
    )
}

#[test]
fn native_feedforward_tracks_ten_radians_per_second_and_sleeps_at_rest() {
    use baryx_3d::JointKind3d;
    let run = |feedforward: bool| {
        let (mut world, mut pool) = start(free_ball(Quat::IDENTITY), ACTIVE);
        let mut prev = target(Quat::IDENTITY);
        let mut poses = prev;
        let mut worst = 0_f32;
        for i in 1..=180 {
            let curr = target(Quat::from_axis_angle(Vec3::X, 10. * DT * i as f32));
            if feedforward {
                pool.set_active_target_with_velocity(0, &prev, &curr, DT)
                    .unwrap();
            } else {
                pool.set_active_target(0, &curr).unwrap();
            }
            pool.step(&mut world, DT).unwrap();
            let instance = pool.instance(0).unwrap();
            instance.read_local_bone_poses(&world, &mut poses).unwrap();
            if i > 60 {
                let error = poses[1].q.inv_mul(curr[1].q).twist_angle(Vec3::X).abs();
                worst = max_f32(worst, error);
            }
            let JointKind3d::SwingTwist(st) =
                world.joint_desc(instance.joint_ids()[0]).unwrap().kind
            else {
                panic!()
            };
            assert!(
                (st.motor.unwrap().target_angular_velocity.x - if feedforward { 10. } else { 0. })
                    .abs()
                    < 0.001
            );
            prev = curr;
        }
        worst
    };
    let lag = run(true);
    assert!(lag < 5_f32.to_radians() && lag < run(false), "{lag} rad");
    let (mut world, mut pool) = start(free_ball(Quat::IDENTITY), ACTIVE);
    let pose = target(Quat::IDENTITY);
    for _ in 0..150 {
        pool.set_active_target_with_velocity(0, &pose, &pose, DT)
            .unwrap();
        pool.step(&mut world, DT).unwrap();
    }
    assert_eq!(world.awake_dynamic_body_count(), 0);
}

#[test]
fn full_turn_crosses_the_seam_with_zero_damping() {
    let from = Quat::from_axis_angle(Vec3::X, 179_f32.to_radians());
    let to = Quat::from_axis_angle(Vec3::X, -179_f32.to_radians());
    for swing in [0., PI] {
        let asset = pair(
            SwingTwist {
                swing,
                twist: (-PI, PI),
            },
            from,
        );
        let (mut world, mut pool) = start(
            asset.clone(),
            RagdollMode::ActiveDrive {
                stiffness: 120.,
                damping: 0.,
                max_torque: 80.,
            },
        );
        let mut poses = target(from);
        pool.set_active_target(0, &target(to)).unwrap();
        for _ in 0..11 {
            pool.step(&mut world, DT).unwrap();
        }
        pool.instance(0)
            .unwrap()
            .read_local_bone_poses(&world, &mut poses)
            .unwrap();
        let assert_crossed = |q: Quat| {
            let delta = from.inv_mul(q).twist_angle(Vec3::X);
            assert!(
                (1_f32.to_radians()..4.1_f32.to_radians()).contains(&delta),
                "{swing}: {delta}"
            );
        };
        assert_crossed(poses[1].q);
        #[cfg(feature = "articulation")]
        {
            let mut w = World3d::new();
            w.set_gravity(Vec3::ZERO).unwrap();
            let tree =
                baryx_ragdoll::ArticulatedRagdoll3d::spawn(&mut w, asset, drop_pose()).unwrap();
            tree.set_active_target_with_velocity(
                &mut w,
                &target(from),
                &target(to),
                DT,
                RagdollDrive3d {
                    stiffness: 120.,
                    damping: 0.,
                    max_torque: 80.,
                },
            )
            .unwrap();
            for _ in 0..11 {
                w.step(DT).unwrap();
            }
            assert_crossed(
                w.articulation_joint_state(tree.link_ids()[1])
                    .unwrap()
                    .orientation,
            );
        }
    }
}

#[test]
fn projected_targets_respect_both_ellipse_axes_and_diagonal() {
    let limits = RagdollJointLimits3d::EllipticalSwingTwist {
        plane_cone: 0.2,
        normal_cone: 0.4,
        twist: (-PI, PI),
    };
    for axis in [Vec3::Y, Vec3::Z, (Vec3::Y + Vec3::Z).normalize_or_zero()] {
        let q = track(
            pair(limits, Quat::IDENTITY),
            Quat::from_axis_angle(axis, 0.6),
        );
        let y = q.y / sin(0.1);
        let z = q.z / sin(0.2);
        assert!((y * y + z * z - 1.).abs() < 0.02, "{q:?}");
    }
}

#[test]
fn bind_overlap_filter_is_native_and_slot_local() {
    use baryx_3d::ContactEventKind;
    let mut bones = free_ball(Quat::IDENTITY).bones().to_vec();
    let mut third = bones[1].clone();
    third.parent = Some(1);
    bones.push(third);
    bones[2].shape_local_pose.p = Vec3::X * 0.41;
    let gap = RagdollAsset3d::new(bones.clone(), &[]).unwrap();
    assert_eq!(
        gap.with_auto_disabled_overlaps(0.)
            .unwrap()
            .disabled_pairs()
            .len(),
        2
    );
    assert_eq!(
        gap.with_auto_disabled_overlaps(0.02)
            .unwrap()
            .disabled_pairs()
            .len(),
        3
    );
    bones[2].shape_local_pose.p = Vec3::X * 0.1;
    let asset = RagdollAsset3d::new(bones, &[])
        .unwrap()
        .with_auto_disabled_overlaps(0.)
        .unwrap();
    assert_eq!(asset.disabled_pairs(), &[(0, 1), (0, 2), (1, 2)]);
    let mut w = World3d::new();
    let mut pool = RagdollPool3d::new(&mut w, asset.clone(), 2, drop_pose()).unwrap();
    for i in 0..2 {
        let pose = bind(
            &asset,
            BodyPose3d::new(Vec3::Z * (0.35 * i as f32), Quat::IDENTITY),
        );
        pool.activate(&mut w, i, RagdollMode::Dynamic, &pose, &pose, DT)
            .unwrap();
        let ids = pool.instance(i).unwrap().body_ids();
        for &(a, b) in asset.disabled_pairs() {
            assert!(w.is_body_pair_ignored(ids[a], ids[b]));
        }
    }
    let mut bytes = Vec::new();
    w.encode_binary_state(&mut bytes).unwrap();
    let mut bytes_payload = Vec::new();
    pool.capture_state(&mut bytes_payload);
    w.decode_binary_state(&bytes).unwrap();
    pool.restore_state(&bytes_payload).unwrap();
    w.step(DT).unwrap();
    let ids = pool.instance(0).unwrap().body_ids();
    assert!(
        w.events()
            .contacts
            .iter()
            .any(|e| e.kind == ContactEventKind::Begin)
    );
    for e in &w.events().contacts {
        assert_ne!(ids.contains(&e.body_a), ids.contains(&e.body_b));
    }
}

#[test]
fn noisy_kinematic_samples_do_not_restart_contacts() {
    use baryx_3d::ContactEventKind;
    let mut w = World3d::new();
    let mut root = free_ball(Quat::IDENTITY).bones()[0].clone();
    root.shape = Shape3d::Box(Box3d::try_new(Vec3::new(2., 0.1, 2.)).unwrap());
    let asset = RagdollAsset3d::new(vec![root], &[]).unwrap();
    let mut pose = BodyPose3d::new(Vec3::ZERO, Quat::IDENTITY);
    let mut pool = RagdollPool3d::new(&mut w, asset, 1, pose).unwrap();
    pool.spawn(&mut w, RagdollMode::Kinematic, &[pose], &[pose], DT)
        .unwrap();
    let body = w
        .create_body(BodyDesc3d::dynamic_at(Vec3::Y * 0.299))
        .unwrap();
    w.attach_shape(
        body,
        ShapeDesc3d::new(Shape3d::Box(Box3d::try_new(Vec3::splat(0.2)).unwrap())),
    )
    .unwrap();
    let mut begins = 0;
    for tick in 0..120 {
        pose.p.x = if tick % 2 == 0 { 1e-6 } else { -1e-6 };
        pool.drive_kinematic_to(&mut w, 0, &[pose], DT).unwrap();
        w.step(DT).unwrap();
        begins += w
            .events()
            .contacts
            .iter()
            .filter(|e| e.kind == ContactEventKind::Begin)
            .count();
    }
    assert_eq!(begins, 1);
    assert!((w.body_transform(body).unwrap().p.y - 0.3).abs() < 0.01);
}

#[test]
fn elliptical_arm_hits_a_corner_inside_pivot_and_cone_budgets() {
    let limits = RagdollJointLimits3d::EllipticalSwingTwist {
        normal_cone: 0.09,
        plane_cone: 0.14,
        twist: (-0.2, 0.2),
    };
    let mut bones = pair(limits, Quat::IDENTITY).bones().to_vec();
    bones[1].density *= 0.25;
    bones[1].bind_pose.p = Vec3::X * 0.46;
    let joint = bones[1].joint.as_mut().unwrap();
    joint.parent_frame.p = Vec3::X * 0.23;
    joint.child_frame.p = -Vec3::X * 0.23;
    let asset = RagdollAsset3d::new(bones, &[]).unwrap();
    let mut w = World3d::new();
    let mut config = *w.config();
    config.substeps = 8;
    w.set_config(config).unwrap();
    let corner = w
        .create_body(BodyDesc3d::static_at(Vec3::new(0.8, -0.25, 0.32)))
        .unwrap();
    w.attach_shape(
        corner,
        ShapeDesc3d::new(Shape3d::Box(Box3d::try_new(Vec3::splat(0.25)).unwrap())),
    )
    .unwrap();
    let origin = BodyPose3d::new(Vec3::Y, Quat::IDENTITY);
    let poses = bind(&asset, origin);
    let mut pool = RagdollPool3d::new(&mut w, asset.clone(), 1, origin).unwrap();
    pool.spawn(&mut w, RagdollMode::Dynamic, &poses, &poses, DT)
        .unwrap();
    let mut hit = false;
    let mut peak = 0_f32;
    for _ in 0..120 {
        w.step(DT).unwrap();
        hit |= w
            .events()
            .contacts
            .iter()
            .any(|e| e.body_a == corner || e.body_b == corner);
        let mut out = [Transform3::IDENTITY; 2];
        pool.instance(0)
            .unwrap()
            .read_world_poses(&w, &mut out)
            .unwrap();
        assert_coherent(&asset, &out, 0.002);
        let q = out[0].q.inv_mul(out[1].q);
        let swing = q * Quat::from_axis_angle(Vec3::X, -q.twist_angle(Vec3::X));
        let y = swing.y / sin((0.14 + 1_f32.to_radians()) * 0.5);
        let z = swing.z / sin((0.09 + 1_f32.to_radians()) * 0.5);
        assert!(
            y * y + z * z < 1.,
            "normalized ellipse residual {}",
            y * y + z * z
        );
        let ny = swing.y / sin(0.07);
        let nz = swing.z / sin(0.045);
        peak = max_f32(peak, ny * ny + nz * nz);
    }
    assert!(
        hit && peak > 0.8,
        "corner hit {hit}, normalized peak {peak}"
    );
}

#[cfg(feature = "articulation")]
#[test]
fn articulated_dynamics_and_self_collision_respect_asset_exclusions() {
    use baryx_3d::ArticulationJointDynamics;
    use baryx_ragdoll::ArticulatedRagdoll3d;
    let mut bones = free_ball(Quat::IDENTITY).bones().to_vec();
    bones[1].shape = Shape3d::Box(Box3d::try_new(Vec3::new(0.08, 0.13, 0.15)).unwrap());
    bones[1].shape_local_pose.q = Quat::from_axis_angle(Vec3::Z, 0.6);
    bones[1].shape_local_pose.p = Vec3::Y * 0.24;
    let mut third = bones[1].clone();
    third.shape_local_pose.p += Vec3::X * 0.14;
    bones.push(third);
    let asset = RagdollAsset3d::new(bones, &[])
        .unwrap()
        .stabilized(Default::default())
        .unwrap();
    assert!(asset.mass_properties()[1].inertia.xy.abs() > 1e-4);
    let run = |asset: RagdollAsset3d, enabled| {
        let d = ArticulationJointDynamics {
            armature: 0.01,
            damping: 0.2,
            friction: 0.1,
        };
        let mut w = World3d::new();
        w.set_gravity(Vec3::ZERO).unwrap();
        let tree =
            ArticulatedRagdoll3d::spawn_with_options(&mut w, asset, drop_pose(), enabled, &[d; 2])
                .unwrap();
        let link = tree.link_ids()[1];
        assert_eq!(w.articulation_joint_dynamics(link).unwrap(), d);
        for _ in 0..6 {
            w.step(DT).unwrap();
        }
        w.articulation_joint_state(link).unwrap().orientation
    };
    let passive = run(asset.clone(), false);
    assert_eq!(
        passive,
        run(asset.with_auto_disabled_overlaps(0.).unwrap(), true)
    );
    assert_ne!(passive, run(asset, true));
}

#[cfg(feature = "articulation")]
#[test]
fn articulated_feedforward_tracks_ten_radians_per_second() {
    let mut w = World3d::new();
    w.set_gravity(Vec3::ZERO).unwrap();
    let asset = free_ball(Quat::IDENTITY);
    let gains = asset.bones()[1].joint.unwrap().drive;
    let tree = baryx_ragdoll::ArticulatedRagdoll3d::spawn(&mut w, asset, drop_pose()).unwrap();
    let mut prev = target(Quat::IDENTITY);
    for i in 1..=180 {
        let curr = target(Quat::from_axis_angle(Vec3::X, 10. * DT * i as f32));
        tree.set_active_target_with_velocity(&mut w, &prev, &curr, DT, gains)
            .unwrap();
        w.step(DT).unwrap();
        let q = w
            .articulation_joint_state(tree.link_ids()[1])
            .unwrap()
            .orientation;
        if i > 60 {
            let lag = q.inv_mul(curr[1].q).twist_angle(Vec3::X).abs();
            assert!(lag < 5_f32.to_radians(), "{lag}");
        }
        prev = curr;
    }
}

#[test]
fn velocity_uses_parent_joint_frame_and_bounded_twist_arc() {
    use baryx_3d::JointKind3d;
    let frame = Quat::from_axis_angle(Vec3::Y, 0.9);
    let mut bones = free_ball(Quat::IDENTITY).bones().to_vec();
    let joint = bones[1].joint.as_mut().unwrap();
    joint.parent_frame.q = frame;
    joint.child_frame.q = frame;
    let (mut w, mut pool) = start(RagdollAsset3d::new(bones, &[]).unwrap(), ACTIVE);
    let from = Quat::from_axis_angle(Vec3::Z, 0.6);
    let to = Quat::from_axis_angle(Vec3::X, DT * 10.) * from;
    let get_velocity = |w: &World3d, pool: &RagdollPool3d| {
        let id = pool.instance(0).unwrap().joint_ids()[0];
        let JointKind3d::SwingTwist(st) = w.joint_desc(id).unwrap().kind else {
            panic!()
        };
        st.motor.unwrap().target_angular_velocity
    };
    pool.set_active_target_with_velocity(0, &target(from), &target(to), DT)
        .unwrap();
    pool.prepare_step(&mut w, DT).unwrap();
    assert!((get_velocity(&w, &pool) - frame.inv_rotate(Vec3::X * 10.)).length() < 1e-4);
    let (mut w, mut pool) = start(
        pair(Revolute { angle: (-2.5, 2.5) }, Quat::IDENTITY),
        ACTIVE,
    );
    let pose = |a| target(Quat::from_axis_angle(Vec3::X, a));
    pool.set_active_target_with_velocity(0, &pose(-2.), &pose(2.), 0.5)
        .unwrap();
    pool.prepare_step(&mut w, DT).unwrap();
    assert!((get_velocity(&w, &pool).x - 8.).abs() < 1e-5);
}

#[test]
fn projection_preserves_sleep_and_residual_drift_for_150_ticks() {
    let (mut world, mut pool) = start(
        pair(Revolute { angle: (0., 0.) }, Quat::IDENTITY),
        RagdollMode::Dynamic,
    );
    for _ in 0..150 {
        pool.step(&mut world, DT).unwrap();
        pool.project_joint_positions(&mut world, 4).unwrap();
    }
    assert_eq!(world.awake_dynamic_body_count(), 0);
    // Reproduce a restored sleeping island with a sub-slop anchor residual.
    let child = pool.instance(0).unwrap().body_ids()[1];
    world
        .set_body_transform(child, Vec3::X * 0.0001, Quat::IDENTITY)
        .unwrap();
    world.set_body_sleeping(child, true).unwrap();
    let before = world.body_transform(child);
    assert_eq!(world.awake_dynamic_body_count(), 0);
    for _ in 0..150 {
        pool.project_joint_positions(&mut world, 4).unwrap();
        assert_eq!(world.body_transform(child), before);
        pool.step(&mut world, DT).unwrap();
        assert_eq!(world.awake_dynamic_body_count(), 0);
    }
}

#[test]
fn projection_respects_locked_revolute_and_swing_twist() {
    for limits in [
        Revolute { angle: (0., 0.) },
        SwingTwist {
            swing: 0.,
            twist: (0., 0.),
        },
    ] {
        let mut bones = pair(limits, Quat::IDENTITY).bones().to_vec();
        bones[1].bind_pose.p = Vec3::Y;
        bones[1].joint.as_mut().unwrap().parent_frame.p = Vec3::Y;
        let (mut world, mut pool) = start(
            RagdollAsset3d::new(bones, &[]).unwrap(),
            RagdollMode::Dynamic,
        );
        let ids = pool.instance(0).unwrap().body_ids();
        let (a, b) = (ids[0], ids[1]);
        world
            .set_body_transform(b, Vec3::Y + Vec3::X, Quat::IDENTITY)
            .unwrap();
        pool.project_joint_positions(&mut world, 8).unwrap();
        let a = world.body_transform(a).unwrap();
        let b = world.body_transform(b).unwrap();
        assert_eq!(a.q, b.q);
        assert!((a.p + Vec3::Y - b.p).length() < 1e-5);
    }
}

#[test]
fn passive_friction_settles_preserves_motor_and_survives_detachment() {
    let raw = pair(Revolute { angle: (-PI, PI) }, Quat::IDENTITY);
    let asset = raw.clone().with_passive_joint_friction(20.).unwrap();
    let (mut w, mut pool) = start(asset.clone(), RagdollMode::Dynamic);
    let instance = pool.instance(0).unwrap();
    let (a, b) = (instance.body_ids()[0], instance.body_ids()[1]);
    let id = instance.joint_ids()[0];
    w.set_body_velocity(b, Vec3::ZERO, Vec3::X * 2.).unwrap();
    for _ in 0..15 {
        pool.step(&mut w, DT).unwrap();
    }
    assert!((w.body_velocity(a).unwrap().1 - w.body_velocity(b).unwrap().1).length() < 1e-4);
    let q = Quat::from_axis_angle(Vec3::X, 0.5);
    assert!(track(asset.clone(), q).dot(q).abs() > 0.999);
    let mut snap = baryx_3d::World3dSnapshot::default();
    w.capture_snapshot(&mut snap);
    let mut payload = Vec::new();
    pool.capture_state(&mut payload);
    let (_, mut other) = start(raw, RagdollMode::Dynamic);
    assert!(other.restore_state(&payload).is_err());
    pool.detach_limb(&mut w, 0, 1).unwrap();
    assert!(w.joint_desc(id).is_none());
    pool.park(&mut w, 0).unwrap();
    let poses = bind(&asset, BodyPose3d::new(Vec3::ZERO, Quat::IDENTITY));
    pool.spawn(&mut w, RagdollMode::Dynamic, &poses, &poses, DT)
        .unwrap();
    let check = |w: &World3d, pool: &RagdollPool3d| {
        let id = pool.instance(0).unwrap().live_joint_id(0).unwrap();
        let baryx_3d::JointKind3d::SwingTwist(st) = w.joint_desc(id).unwrap().kind else {
            panic!()
        };
        assert_eq!(st.max_friction_torque, 20.);
    };
    check(&w, &pool);
    w.restore_snapshot(&snap).unwrap();
    pool.restore_state(&payload).unwrap();
    check(&w, &pool);
}

#[test]
fn passive_friction_asset_validation_and_weights() {
    let raw = RagdollAsset3d::humanoid_preset().unwrap();
    assert!(
        raw.bones()
            .iter()
            .filter_map(|b| b.joint)
            .all(|j| j.max_friction_torque.to_bits() == 0)
    );
    let asset = RagdollAsset3d::humanoid_with_passive_friction(32.).unwrap();
    let torque = |i: usize| asset.bones()[i].joint.unwrap().max_friction_torque;
    assert_eq!(torque(8), 32.);
    assert!(torque(5) > 0. && torque(5) < torque(8));
    for t in [-1e-25, -1., f32::INFINITY, f32::NAN] {
        assert!(raw.clone().with_passive_joint_friction(t).is_err());
        let mut bones = raw.bones().to_vec();
        bones[1].joint.as_mut().unwrap().max_friction_torque = t;
        assert!(RagdollAsset3d::new(bones, &[]).is_err());
    }
}

#[cfg(feature = "articulation")]
#[test]
fn articulated_passive_friction_respects_explicit_dynamics() {
    let asset = free_ball(Quat::IDENTITY)
        .with_passive_joint_friction(2.)
        .unwrap();
    let mut w = World3d::new();
    for (dynamics, expected) in [
        (&[][..], 2.),
        (&[baryx_3d::ArticulationJointDynamics::default()][..], 0.),
    ] {
        let tree = baryx_ragdoll::ArticulatedRagdoll3d::spawn_with_options(
            &mut w,
            asset.clone(),
            drop_pose(),
            false,
            dynamics,
        )
        .unwrap();
        assert_eq!(
            w.articulation_joint_dynamics(tree.link_ids()[1])
                .unwrap()
                .friction,
            expected
        );
    }
}

#[test]
fn passive_friction_brace_is_validated_and_rebuilt() {
    use baryx_ragdoll::AdditionalJointDesc3d;
    let raw = free_ball(Quat::IDENTITY);
    assert_eq!(
        RagdollJointDesc3d::default().max_friction_torque.to_bits(),
        0
    );
    let mut brace = AdditionalJointDesc3d::default();
    assert_eq!(brace.max_friction_torque.to_bits(), 0);
    for t in [-1e-25, -1., f32::NAN, f32::INFINITY] {
        brace.max_friction_torque = t;
        assert!(raw.with_additional_joints(&[brace]).is_err());
    }
    brace.max_friction_torque = 1e-25;
    assert_eq!(
        raw.with_additional_joints(&[brace])
            .unwrap()
            .additional_joints()[0]
            .max_friction_torque
            .to_bits(),
        0
    );
    brace.max_friction_torque = 1.5;
    let asset = raw.with_additional_joints(&[brace]).unwrap();
    let (mut w, mut pool) = start(asset.clone(), RagdollMode::Dynamic);
    let poses = bind(&asset, BodyPose3d::new(Vec3::ZERO, Quat::IDENTITY));
    for life in 0..2 {
        if life == 1 {
            pool.detach_limb(&mut w, 0, 1).unwrap();
            assert!(pool.instance(0).unwrap().live_joint_id(1).is_none());
            pool.park(&mut w, 0).unwrap();
            pool.spawn(&mut w, RagdollMode::Dynamic, &poses, &poses, DT)
                .unwrap();
        }
        let id = pool.instance(0).unwrap().live_joint_id(1).unwrap();
        assert!(
            matches!(w.joint_desc(id).unwrap().kind,baryx_3d::JointKind3d::SwingTwist(st) if st.max_friction_torque == 1.5)
        );
    }
}
