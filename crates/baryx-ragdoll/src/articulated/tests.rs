use super::*;
use baryx_3d::{DigestMode, Quat, SpatialVec6, World3d};

#[test]
fn failed_finish_restores_motor_loads_sleep_and_hit_recovery() {
    let dt = 1. / 60.;
    for sleeping in [true, false] {
        let mut world = World3d::new();
        world.set_gravity(Vec3::ZERO).unwrap();
        let asset = RagdollAsset3d::humanoid_preset().unwrap();
        let local: Vec<_> = asset.bones().iter().map(|b| b.bind_pose).collect();
        let mut art = ArticulatedRagdoll3d::spawn(
            &mut world,
            asset,
            BodyPose3d::new(Vec3::ZERO, Quat::IDENTITY),
        )
        .unwrap();
        let id = art.id();
        let link = art.link_ids()[1];
        let gains = RagdollDrive3d {
            stiffness: 100.,
            damping: 5.,
            max_torque: 90.,
        };
        if sleeping {
            for _ in 0..90 {
                world.step(dt).unwrap();
            }
        } else {
            art.set_active_target(&mut world, &local, gains).unwrap();
            world
                .set_articulation_joint_feedforward_torque(link, Vec3::X)
                .unwrap();
            world
                .set_articulation_link_external_wrench(
                    link,
                    SpatialVec6 {
                        linear: Vec3::Y,
                        angular: Vec3::Z,
                    },
                )
                .unwrap();
        }
        art.apply_hit_reaction(&mut world, 1, Vec3::ZERO, 0.75, 0.5)
            .unwrap();
        let hit = art.hit_reaction();
        let drive = world.articulation_joint_drive(link).unwrap();
        let tau = world.articulation_joint_feedforward_torque(link).unwrap();
        assert_eq!(world.is_articulation_sleeping(id), Some(sleeping));
        let before = world.state_digest(DigestMode::ExactInternal).unwrap();
        let mut bytes = Vec::new();
        world.encode_binary_state(&mut bytes).unwrap();
        let result = art.control_transaction(&mut world, &local, gains, dt, |w| {
            assert_ne!(w.articulation_joint_drive(link)?, drive);
            assert_eq!(w.articulation_joint_feedforward_torque(link)?, Vec3::ZERO);
            assert_eq!(w.is_articulation_sleeping(id), Some(false));
            w.step(dt)?;
            Err(PhysicsError::CapacityExceeded)
        });
        assert_eq!(result, Err(PhysicsError::CapacityExceeded));
        assert_eq!(art.hit_reaction(), hit);
        assert_eq!(world.articulation_joint_drive(link).unwrap(), drive);
        assert_eq!(
            world.articulation_joint_feedforward_torque(link).unwrap(),
            tau
        );
        assert_eq!(world.is_articulation_sleeping(id), Some(sleeping));
        assert_eq!(
            world.state_digest(DigestMode::ExactInternal).unwrap(),
            before
        );
        let mut restored = Vec::new();
        world.encode_binary_state(&mut restored).unwrap();
        assert_eq!(restored, bytes);
        art.prepare_control(&mut world, &local, gains, dt).unwrap();
        assert_ne!(art.hit_reaction(), hit);
    }
}

#[test]
fn ik_tracks_the_moving_root_without_publishing_a_pose() {
    let mut world = World3d::new();
    let asset = RagdollAsset3d::humanoid_preset().unwrap();
    let mut poses = vec![Transform3::IDENTITY; asset.bones().len()];
    let mut art = ArticulatedRagdoll3d::spawn(
        &mut world,
        asset,
        BodyPose3d::new(Vec3::Y * 5., Quat::IDENTITY),
    )
    .unwrap();
    for _ in 0..20 {
        world.step(1. / 60.).unwrap();
    }
    art.read_world_poses(&world, &mut poses).unwrap();
    let root = poses[0];
    assert!(root.p.y < 4.9);
    let before = world.state_digest(DigestMode::ExactInternal).unwrap();
    let target = IkTarget3d::position(5, Vec3::ZERO, poses[5].p);
    let status = art
        .solve_ik(&world, target, Default::default(), &mut poses)
        .unwrap();
    assert!(status.position_error < 1e-5);
    assert_eq!(poses[0].p, root.p);
    assert_eq!(
        world.state_digest(DigestMode::ExactInternal).unwrap(),
        before
    );
}

#[test]
fn failed_step_control_preserves_awake_sleep_timer_and_feedforward() {
    let dt = 1. / 60.;
    let mut world = World3d::new();
    world.set_gravity(Vec3::ZERO).unwrap();
    let asset = RagdollAsset3d::humanoid_preset().unwrap();
    let local: Vec<_> = asset.bones().iter().map(|b| b.bind_pose).collect();
    let mut changed = local.clone();
    changed[1].q = (changed[1].q * Quat::from_axis_angle(Vec3::X, 0.25)).normalize();
    let mut art = ArticulatedRagdoll3d::spawn(
        &mut world,
        asset,
        BodyPose3d::new(Vec3::ZERO, Quat::IDENTITY),
    )
    .unwrap();
    let id = art.id();
    let link = art.link_ids()[1];
    let gains = RagdollDrive3d {
        stiffness: 120.,
        damping: 6.,
        max_torque: 90.,
    };
    art.set_active_target(&mut world, &local, gains).unwrap();
    world
        .set_articulation_joint_feedforward_torque(link, Vec3::X * 3.0)
        .unwrap();
    let mut scratch = ArticulationTree::new(Base::Fixed, Transform3::IDENTITY).unwrap();
    world.save_articulation_state(id, &mut scratch).unwrap();
    world
        .restore_articulation_state(id, &scratch, false, 0.25)
        .unwrap();
    assert_eq!(
        world.save_articulation_state(id, &mut scratch).unwrap(),
        (false, 0.25)
    );
    let before = world.state_digest(DigestMode::ExactInternal).unwrap();
    let mut before_bytes = Vec::new();
    world.encode_binary_state(&mut before_bytes).unwrap();
    let err = art.control_transaction(&mut world, &changed, gains, dt, |w| {
        w.step(dt)?;
        Err(PhysicsError::CapacityExceeded)
    });
    assert_eq!(err, Err(PhysicsError::CapacityExceeded));
    assert_eq!(
        world.save_articulation_state(id, &mut scratch).unwrap(),
        (false, 0.25)
    );
    assert_eq!(
        world.articulation_joint_feedforward_torque(link).unwrap(),
        Vec3::X * 3.0
    );
    assert_eq!(
        world.state_digest(DigestMode::ExactInternal).unwrap(),
        before
    );
    let mut after_bytes = Vec::new();
    world.encode_binary_state(&mut after_bytes).unwrap();
    assert_eq!(after_bytes, before_bytes);
}
