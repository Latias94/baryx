use super::*;
use baryx_3d::{DigestMode, HeightField3d, PhysicsError, Sphere3d};
use baryx_core::RollbackParticipant;
use baryx_ragdoll::{RagdollAsset3d, RagdollMode, RagdollPool3d};
use std::sync::Arc;

#[test]
fn validates_asset_topology_transforms_shapes_and_pairs() {
    let preset = RagdollAsset3d::humanoid_preset().unwrap();
    assert_eq!(preset.bones().len(), 14);
    assert_eq!(
        RagdollAsset3d::new(vec![], &[]).unwrap_err(),
        PhysicsError::InvalidParameter
    );
    for mutate in [
        (|bones: &mut [baryx_ragdoll::RagdollBoneDesc3d]| bones[2].parent = Some(2))
            as fn(&mut [_]),
        |bones| bones[2].parent = None,
        |bones| bones[2].joint = None,
        |bones| bones[0].joint = bones[2].joint,
        |bones| bones[0].bind_pose.q = Quat::from_xyzw(0.0, 0.0, 0.0, 2.0),
        |bones| bones[0].density = 0.0,
        |bones| bones[0].material.restitution = 1.1,
        |bones| bones[2].joint.as_mut().unwrap().child_frame.p.z += 0.1,
    ] {
        let mut bones = preset.bones().to_vec();
        mutate(&mut bones);
        assert_eq!(
            RagdollAsset3d::new(bones, &[]).unwrap_err(),
            PhysicsError::InvalidParameter
        );
    }
    let mut bones = preset.bones().to_vec();
    bones[0].shape_local_pose.p.x = f32::NAN;
    assert_eq!(
        RagdollAsset3d::new(bones, &[]).unwrap_err(),
        PhysicsError::NonFinite
    );
    let mut bones = preset.bones().to_vec();
    let mut sphere = Sphere3d::try_new(0.1).unwrap();
    sphere.radius = 0.0;
    bones[0].shape = Shape3d::Sphere(sphere);
    assert_eq!(
        RagdollAsset3d::new(bones, &[]).unwrap_err(),
        PhysicsError::DegenerateShape
    );
    let mut bones = preset.bones().to_vec();
    let terrain = HeightField3d::try_new(2, 2, Vec3::splat(1.0), vec![0.0; 4], None, None).unwrap();
    bones[0].shape = Shape3d::HeightField(Arc::new(terrain));
    assert_eq!(
        RagdollAsset3d::new(bones, &[]).unwrap_err(),
        PhysicsError::ConcaveDynamicBody
    );

    for pair in [(0, 0), (0, preset.bones().len())] {
        assert_eq!(
            RagdollAsset3d::new(preset.bones().to_vec(), &[pair]).unwrap_err(),
            PhysicsError::InvalidParameter
        );
    }
    let asset = RagdollAsset3d::new(preset.bones().to_vec(), &[(2, 0), (0, 2), (1, 0)]).unwrap();
    assert_eq!(asset.disabled_pairs().len(), asset.bones().len());
    assert_eq!(asset.disabled_pairs()[0..2], [(0, 1), (0, 2)]);
}

#[test]
fn failed_activation_does_not_publish_partial_bodies_or_occupancy() {
    let mut world = World3d::new();
    let origin = drop_pose();
    let asset = RagdollAsset3d::humanoid_preset().unwrap();
    let poses = bind(&asset, origin);
    let mut pool = RagdollPool3d::new(&mut world, asset, 1, origin).unwrap();
    let last = *pool.instance(0).unwrap().body_ids().last().unwrap();
    let mut nonfinite = poses.clone();
    nonfinite.last_mut().unwrap().p.z = f32::INFINITY;
    let before = world.state_digest(DigestMode::ExactInternal).unwrap();
    assert_eq!(
        pool.activate(&mut world, 0, RagdollMode::Dynamic, &poses, &nonfinite, DT),
        Err(PhysicsError::NonFinite)
    );
    assert_eq!(
        before,
        world.state_digest(DigestMode::ExactInternal).unwrap()
    );

    world.destroy_body(last).unwrap();
    let before = world.state_digest(DigestMode::ExactInternal).unwrap();
    let mut moved = poses.clone();
    for pose in &mut moved {
        pose.p += Vec3::X;
    }
    assert_eq!(
        pool.activate(&mut world, 0, RagdollMode::Dynamic, &poses, &moved, DT),
        Err(PhysicsError::InvalidHandle)
    );
    assert_eq!(
        before,
        world.state_digest(DigestMode::ExactInternal).unwrap()
    );
    assert_eq!(pool.instance(0).unwrap().mode(), RagdollMode::Parked);
    assert_eq!(world.awake_dynamic_body_count(), 0);
}

#[test]
fn snapshots_cannot_replace_filter_topology_and_pools_are_independent() {
    let origin = drop_pose();
    let asset = RagdollAsset3d::humanoid_preset().unwrap();
    let different = RagdollAsset3d::new(asset.bones().to_vec(), &[]).unwrap();
    let mut first = World3d::new();
    let mut second = World3d::new();
    let pool = RagdollPool3d::new(&mut first, asset.clone(), 1, origin).unwrap();
    let mut other = RagdollPool3d::new(&mut second, different, 1, origin).unwrap();
    let before = second.state_digest(DigestMode::ExactInternal).unwrap();
    let mut snapshot = Vec::new();
    pool.capture_state(&mut snapshot);
    assert_eq!(
        other.restore_state(&snapshot),
        Err(PhysicsError::InvalidParameter)
    );
    assert_eq!(
        before,
        second.state_digest(DigestMode::ExactInternal).unwrap()
    );
    let another = RagdollPool3d::new(&mut second, asset, 1, origin).unwrap();
    assert_ne!(
        another.instance(0).unwrap().body_ids(),
        other.instance(0).unwrap().body_ids()
    );
}

#[test]
fn rotated_inertia_and_inverse_must_both_survive_world_flush() {
    let preset = RagdollAsset3d::humanoid_preset().unwrap();
    // The requested tiny sphere fails the minimum diameter check first. A valid
    // sphere at lower density exercises the same sub-threshold inertia directly.
    for (shape, density, expected) in [
        (
            Shape3d::Sphere(Sphere3d {
                center: Vec3::ZERO,
                radius: 1e-4,
            }),
            1e-3,
            PhysicsError::DegenerateShape,
        ),
        (
            // Wave R1.5 preserves tiny inertias down to `f32::MIN_POSITIVE` via f64 rescaling
            // in `SymMat3::rotate_sym`; `density = 1e-29` keeps `1/m ≈ 2.4e34` finite while
            // yielding `I ≈ 8.38e-39 < f32::MIN_POSITIVE` (while `1/I ≈ 1.19e38` stays finite),
            // which flushes to 0 in `SymMat3::rotate_sym`.
            Shape3d::Sphere(Sphere3d::try_new(0.01).unwrap()),
            5e-29,
            PhysicsError::InvalidParameter,
        ),
        (
            // Wave E3 preserves valid normal inverse inertias down to `f32::MIN_POSITIVE`;
            // `density = 5e22` keeps `mass = 4e32` and `I ≈ 2.67e38` finite while
            // yielding `1/I ≈ 3.75e-39 < f32::MIN_POSITIVE`, which flushes to 0.
            Shape3d::Box(Box3d::try_new(Vec3::splat(1000.0)).unwrap()),
            5e22,
            PhysicsError::InvalidParameter,
        ),
    ] {
        let mut bone = preset.bones()[0].clone();
        bone.density = density;
        bone.shape = shape.clone();
        let mut world = World3d::new();
        let id = world
            .create_body(BodyDesc3d::dynamic_at(Vec3::ZERO))
            .unwrap();
        let mut collider = ShapeDesc3d::new(shape);
        collider.density = density;
        let error = world.attach_shape(id, collider).unwrap_err();
        assert_eq!(error, expected);
        assert_eq!(RagdollAsset3d::new(vec![bone], &[]).unwrap_err(), error);
    }
}

#[test]
fn overflowing_pivot_and_pivot_difference_report_nonfinite() {
    let preset = RagdollAsset3d::humanoid_preset().unwrap();
    for (child, parent) in [(f32::MAX, 0.0), (0.0, -f32::MAX)] {
        let mut bones = preset.bones()[..2].to_vec();
        bones[1].bind_pose.p.x = f32::MAX;
        let joint = bones[1].joint.as_mut().unwrap();
        joint.child_frame.p.x = child;
        joint.parent_frame.p.x = parent;
        assert_eq!(
            RagdollAsset3d::new(bones, &[]).unwrap_err(),
            PhysicsError::NonFinite
        );
    }
}

#[test]
fn stored_limits_canonicalize_tiny_angles_and_negative_zero() {
    use baryx_ragdoll::RagdollJointLimits3d::{Revolute, SwingTwist};
    let preset = RagdollAsset3d::humanoid_preset().unwrap();
    for limits in [
        Revolute {
            angle: (-1e-30, -0.0),
        },
        SwingTwist {
            swing: 1e-30,
            twist: (-0.0, 1e-30),
        },
    ] {
        let mut bones = preset.bones()[..2].to_vec();
        bones[1].joint.as_mut().unwrap().limits = limits;
        let asset = RagdollAsset3d::new(bones, &[]).unwrap();
        let (lo, hi) = match asset.bones()[1].joint.unwrap().limits {
            baryx_ragdoll::RagdollJointLimits3d::EllipticalSwingTwist { .. } => unreachable!(),
            Revolute { angle } => angle,
            SwingTwist { swing, twist } => {
                assert_eq!(swing.to_bits(), 0);
                twist
            }
        };
        assert_eq!((lo.to_bits(), hi.to_bits()), (0, 0));
    }
}

#[test]
fn same_mobility_mode_changes_validate_the_last_body_before_publish() {
    let active = RagdollMode::ActiveDrive {
        stiffness: 10.0,
        damping: 1.0,
        max_torque: 5.0,
    };
    for (from, to) in [
        (RagdollMode::Dynamic, active),
        (active, RagdollMode::Dynamic),
    ] {
        let mut world = World3d::new();
        let asset = RagdollAsset3d::humanoid_preset().unwrap();
        let samples = bind(&asset, drop_pose());
        let mut pool = RagdollPool3d::new(&mut world, asset, 1, drop_pose()).unwrap();
        pool.spawn(&mut world, from, &samples, &samples, DT)
            .unwrap();
        let last = *pool.instance(0).unwrap().body_ids().last().unwrap();
        world.destroy_body(last).unwrap();
        assert_eq!(
            pool.set_mode(&mut world, 0, to),
            Err(PhysicsError::InvalidHandle)
        );
        assert_eq!(pool.park(&mut world, 0), Err(PhysicsError::InvalidHandle));
        assert_eq!(pool.instance(0).unwrap().mode(), from);
    }
}

#[test]
fn overflowing_com_velocity_does_not_change_mobility_or_slot_state() {
    let mut root = RagdollAsset3d::humanoid_preset().unwrap().bones()[0].clone();
    root.shape_local_pose.p = Vec3::X * 2.0;
    let asset = RagdollAsset3d::new(vec![root], &[]).unwrap();
    let mut world = World3d::new();
    let sample = [BodyPose3d::new(Vec3::ZERO, Quat::IDENTITY)];
    let mut pool = RagdollPool3d::new(&mut world, asset, 1, sample[0]).unwrap();
    pool.spawn(&mut world, RagdollMode::Kinematic, &sample, &sample, DT)
        .unwrap();
    let body = pool.instance(0).unwrap().body_ids()[0];
    world
        .set_body_angular_velocity(body, Vec3::Z * f32::MAX)
        .unwrap();
    let before = world.state_digest(DigestMode::ExactInternal).unwrap();
    assert_eq!(
        pool.set_mode(&mut world, 0, RagdollMode::Dynamic),
        Err(PhysicsError::NonFinite)
    );
    assert_eq!(pool.instance(0).unwrap().mode(), RagdollMode::Kinematic);
    assert_eq!(
        world.state_digest(DigestMode::ExactInternal).unwrap(),
        before
    );
}

#[test]
fn restore_rejects_an_asset_with_a_different_local_center() {
    let mut root = RagdollAsset3d::humanoid_preset().unwrap().bones()[0].clone();
    let mut world = World3d::new();
    let mut other = World3d::new();
    let mut snapshot = Vec::new();
    let asset = RagdollAsset3d::new(vec![root.clone()], &[]).unwrap();
    let pool = RagdollPool3d::new(&mut world, asset, 1, drop_pose()).unwrap();
    pool.capture_state(&mut snapshot);
    root.shape_local_pose.p.x += 0.1;
    let mut target = RagdollPool3d::new(
        &mut other,
        RagdollAsset3d::new(vec![root], &[]).unwrap(),
        1,
        drop_pose(),
    )
    .unwrap();
    assert_eq!(
        target.restore_state(&snapshot),
        Err(PhysicsError::InvalidParameter)
    );
}

#[test]
fn filter_handles_recycled_slots_and_rejects_excess_capacity_before_creation() {
    let mut world = World3d::new();
    let asset = RagdollAsset3d::humanoid_preset().unwrap();
    let before = world.state_digest(DigestMode::ExactInternal).unwrap();
    assert!(matches!(
        RagdollPool3d::new(&mut world, asset.clone(), usize::MAX, drop_pose()),
        Err(PhysicsError::CapacityExceeded)
    ));
    assert_eq!(
        world.state_digest(DigestMode::ExactInternal).unwrap(),
        before
    );
    let old: Vec<_> = (0..32)
        .map(|_| world.create_body(BodyDesc3d::default()).unwrap())
        .collect();
    for &id in old.iter().step_by(2) {
        world.destroy_body(id).unwrap();
    }
    let pool = RagdollPool3d::new(&mut world, asset.clone(), 2, drop_pose()).unwrap();
    let filter = pool.collision_filter();
    let first = pool.instance(0).unwrap().body_ids();
    let other = pool.instance(1).unwrap().body_ids();
    for &(a, b) in asset.disabled_pairs() {
        assert!(!filter.should_collide_bodies(first[b], first[a]));
        assert!(filter.should_collide_bodies(first[a], other[b]));
        assert!(filter.should_collide_bodies(old[first[a].index as usize], first[b]));
    }
}
