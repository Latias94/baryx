//! Isolated allocation counter for warmed f64 simulation, readback and rollback.
#![cfg(all(feature = "std", feature = "f64-world"))]
#![forbid(unsafe_code)]

use baryx_3d::{BodyPose3d, DVec3, Quat, Transform3, Vec3, World3dF64, World3dF64Snapshot};
use baryx_core::disjoint::CountingSystem;
use baryx_ragdoll::{RagdollAsset3d, RagdollMode, RagdollPool3d};

#[global_allocator]
static COUNTER: CountingSystem = CountingSystem::new();

#[test]
fn high_precision_active_ragdoll_readback_and_rollback_do_not_allocate() {
    const DT: f32 = 1.0 / 120.0;
    let mut world = World3dF64::new();
    let origin = DVec3::new(50_000.0, 50_000.0, -50_000.0);
    let start = BodyPose3d::new(origin, Quat::IDENTITY);
    let asset = RagdollAsset3d::humanoid_preset().unwrap();
    let count = asset.bones().len();
    let mut current = vec![start; count];
    let mut previous = vec![start; count];
    let delta = 0.0004;
    asset.write_bind_poses(start, &mut current).unwrap();
    asset
        .write_bind_poses(
            BodyPose3d::new(origin.offset(-Vec3::X * delta), Quat::IDENTITY),
            &mut previous,
        )
        .unwrap();
    let mut pool = RagdollPool3d::new(&mut world, asset.clone(), 1, start).unwrap();
    world.reserve_rollback_capacity(32, 32, 256, 12).unwrap();
    let mode = RagdollMode::ActiveDrive {
        stiffness: 260.0,
        damping: 36.0,
        max_torque: 80.0,
    };
    pool.activate(&mut world, 0, mode, &previous, &current, DT)
        .unwrap();
    let root = pool.instance(0).unwrap().body_ids()[0];
    assert!((world.body_velocity(root).unwrap().0.x - delta / DT).abs() < 1e-6);
    let mut target: Vec<_> = asset.bones().iter().map(|bone| bone.bind_pose).collect();
    let mut output = vec![Transform3::IDENTITY; count];
    let mut snapshot = World3dF64Snapshot::default();
    let mut frame = 0;
    let mut advance = || {
        frame += 1;
        let angle = if frame % 2 == 0 { -0.55 } else { -0.42 };
        target[5].q = Quat::from_axis_angle(Vec3::X, angle);
        pool.set_active_target(0, &target).unwrap();
        pool.step(&mut world, DT).unwrap();
        world.capture_snapshot(&mut snapshot);
        world.restore_snapshot(&snapshot).unwrap();
        let instance = pool.instance(0).unwrap();
        instance
            .read_world_poses_relative_to(&world, origin, &mut output)
            .unwrap();
        assert!(output[0].p.x > 0.0 && output[0].p.y.is_finite());
        instance
            .read_local_bone_poses_relative_to(&world, origin, &mut output)
            .unwrap();
        assert!((output[1].p - asset.bones()[1].bind_pose.p).length() < 1e-3);
        assert!(
            !pool
                .collision_filter()
                .should_collide_bodies(root, instance.body_ids()[1])
        );
    };
    for _ in 0..32 {
        advance();
    }
    let before = COUNTER.counts();
    for _ in 0..96 {
        advance();
    }
    assert_eq!(COUNTER.counts(), before);
}
