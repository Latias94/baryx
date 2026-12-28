use super::*;
use baryx_3d::{ContactEventKind, DigestMode, PhysicsError, World3dSnapshot};
#[cfg(feature = "f64-world")]
use baryx_3d::{DVec3, World3dF64Snapshot};
use baryx_core::RollbackParticipant;
use baryx_ragdoll::{ArticulatedRagdoll3d, RagdollDrive3d};

fn drive() -> RagdollDrive3d {
    RagdollDrive3d {
        stiffness: 600.0,
        damping: 45.0,
        max_torque: 170.0,
    }
}

#[test]
fn same_humanoid_lands_and_keeps_pivots_coincident_under_impulse() {
    let mut world = World3d::new();
    let ground = floor(&mut world);
    let asset = RagdollAsset3d::humanoid_preset().unwrap();
    let spawn = drop_pose();
    let tree = ArticulatedRagdoll3d::spawn(&mut world, asset.clone(), spawn).unwrap();
    let bind = bind(&asset, spawn);
    let links = tree.link_ids();
    let mut output = vec![Transform3::IDENTITY; links.len()];
    tree.read_world_poses(&world, &mut output).unwrap();
    for (pose, expected) in output.iter().zip(bind) {
        assert!((pose.p - expected.p).length() < 1e-5);
        assert!(pose.q.dot(expected.q).abs() > 0.99999);
    }
    let mut landed = false;
    for _ in 0..420 {
        world.step(DT).unwrap();
        tree.read_world_poses(&world, &mut output).unwrap();
        assert_coherent(&asset, &output, 1e-5);
        landed |= world.events().contacts.iter().any(|event| {
            (event.body_a == ground || event.body_b == ground)
                && matches!(event.kind, ContactEventKind::Hit { normal_impulse, .. } if normal_impulse > 0.0)
        });
        if landed
            && (0.07..0.55).contains(&output[0].p.y)
            && world
                .articulation_link_velocity(links[0])
                .unwrap()
                .linear
                .length()
                < 0.3
        {
            break;
        }
    }
    assert!(landed);
    assert!(
        (0.07..0.55).contains(&output[0].p.y),
        "root {:?}",
        output[0]
    );
    let velocity = world.articulation_link_velocity(links[0]).unwrap().linear;
    assert!(velocity.length() < 0.3, "root velocity {velocity:?}");
    let head = world.articulation_link_pose(links[3]).unwrap();
    let before_v = world.articulation_link_velocity(links[3]).unwrap();
    let world_impulse = Vec3::new(54.0, 0.0, 12.0);
    world
        .apply_articulation_link_impulse(links[3], head.p, world_impulse, Vec3::Y * 2.0)
        .unwrap();
    let after_v = world.articulation_link_velocity(links[3]).unwrap();
    let dv = after_v.linear - before_v.linear;
    let dw = after_v.angular - before_v.angular;
    // Even if the humanoid lands axially aligned with +X, pushing the head by
    // 54 N*s accelerates the full ~70 kg chain by > 0.7 m/s along the impulse
    // and imparts strong angular velocity around the neck.
    let impulse_dir = world_impulse.normalize_or_zero();
    assert!(
        dv.dot(impulse_dir) > 0.7 && dv.x > 0.5 && dw.length() > 1.0,
        "head impulse response too small: before={before_v:?} after={after_v:?}"
    );
    for _ in 0..14 {
        world.step(DT).unwrap();
        tree.read_world_poses(&world, &mut output).unwrap();
        assert_coherent(&asset, &output, 1e-5);
    }
}

#[test]
fn native_active_targets_track_and_rollback_through_floor_contact() {
    let mut world = World3d::new();
    floor(&mut world);
    let asset = RagdollAsset3d::humanoid_preset().unwrap();
    let mut tree = ArticulatedRagdoll3d::spawn(&mut world, asset.clone(), drop_pose()).unwrap();
    let mut target: Vec<_> = asset.bones().iter().map(|bone| bone.bind_pose).collect();
    target[5].q = Quat::from_axis_angle(Vec3::X, -0.8);
    tree.set_active_target(&mut world, &target, drive())
        .unwrap();
    for _ in 0..25 {
        world.step(DT).unwrap();
    }
    assert!(
        world
            .articulation_joint_state(tree.link_ids()[5])
            .unwrap()
            .position
            < -0.65
    );
    let mut snapshot = World3dSnapshot::default();
    world.capture_snapshot(&mut snapshot);
    let mut snapshot_payload = Vec::new();
    tree.capture_state(&mut snapshot_payload);
    let rewind_digest = world.state_digest(DigestMode::ExactInternal).unwrap();
    let mut output = vec![Transform3::IDENTITY; asset.bones().len()];
    let mut expected = Vec::new();
    for _ in 0..170 {
        world.step(DT).unwrap();
        tree.read_world_poses(&world, &mut output).unwrap();
        assert_coherent(&asset, &output, 1e-5);
        expected.push((
            world.state_digest(DigestMode::ExactInternal).unwrap(),
            output.clone(),
        ));
    }
    assert!(output[0].p.y < 1.0);
    assert!(
        (world
            .articulation_joint_state(tree.link_ids()[5])
            .unwrap()
            .position
            + 0.8)
            .abs()
            < 0.25
    );
    tree.clear_active_target(&mut world).unwrap();
    assert_ne!(
        world.state_digest(DigestMode::ExactInternal).unwrap(),
        expected.last().unwrap().0
    );
    world.restore_snapshot(&snapshot).unwrap();
    tree.restore_state(&snapshot_payload).unwrap();
    assert_eq!(
        rewind_digest,
        world.state_digest(DigestMode::ExactInternal).unwrap()
    );
    for (digest, poses) in expected {
        world.step(DT).unwrap();
        tree.read_world_poses(&world, &mut output).unwrap();
        assert_eq!(
            digest,
            world.state_digest(DigestMode::ExactInternal).unwrap()
        );
        assert_eq!(poses, output);
    }
    let root = tree.link_ids()[0];
    tree.destroy(&mut world).unwrap();
    assert_eq!(
        world.articulation_link_pose(root),
        Err(PhysicsError::InvalidHandle)
    );
}

#[cfg(feature = "f64-world")]
#[test]
fn articulated_poses_keep_high_precision_origin() {
    let mut world = baryx_3d::World3dF64::new();
    let asset = RagdollAsset3d::humanoid_preset().unwrap();
    let origin = DVec3::new(50_000.0, 50_000.0, 50_000.0);
    let spawn = BodyPose3d::new(origin, Quat::IDENTITY);
    let mut tree = ArticulatedRagdoll3d::spawn(&mut world, asset.clone(), spawn).unwrap();
    let mut snapshot = World3dF64Snapshot::default();
    world.capture_snapshot(&mut snapshot);
    let mut snapshot_payload = Vec::new();
    tree.capture_state(&mut snapshot_payload);
    for _ in 0..12 {
        world.step(DT).unwrap();
    }
    let mut output = vec![Transform3::IDENTITY; asset.bones().len()];
    tree.read_world_poses_relative_to(&world, origin, &mut output)
        .unwrap();
    assert_coherent(&asset, &output, 1e-5);
    assert!(output[0].p.y < -0.03 && output[0].p.y > -0.08);
    world.restore_snapshot(&snapshot).unwrap();
    tree.restore_state(&snapshot_payload).unwrap();
    tree.read_world_poses_relative_to(&world, origin, &mut output)
        .unwrap();
    assert!(output[0].p.length() < 1e-6);
}

#[test]
fn batched_drives_validate_the_last_link_before_changing_the_first() {
    let mut world = World3d::new();
    let asset = RagdollAsset3d::humanoid_preset().unwrap();
    let mut poses: Vec<_> = asset.bones().iter().map(|bone| bone.bind_pose).collect();
    let tree = ArticulatedRagdoll3d::spawn(&mut world, asset, drop_pose()).unwrap();
    let digest = |world: &World3d| world.state_digest(DigestMode::ExactInternal).unwrap();
    let passive = digest(&world);
    tree.set_active_target(&mut world, &poses, drive()).unwrap();
    let active = digest(&world);
    assert_ne!(passive, active);
    poses.last_mut().unwrap().q.w = f32::NAN;
    assert_eq!(
        tree.set_active_target(
            &mut world,
            &poses,
            RagdollDrive3d {
                stiffness: 0.,
                ..drive()
            }
        ),
        Err(PhysicsError::NonFinite)
    );
    assert_eq!(digest(&world), active);
    assert_eq!(
        world.set_articulation_targets(tree.id(), [Ok(None)]),
        Err(PhysicsError::InvalidParameter)
    );
    assert_eq!(digest(&world), active);
    tree.clear_active_target(&mut world).unwrap();
    assert_eq!(digest(&world), passive);
}
