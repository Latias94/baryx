use super::*;
use baryx_3d::{DigestMode, HeightField3d, PhysicsError, Sphere3d, World3dSnapshot};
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
fn snapshots_cannot_replace_filter_topology_and_duplicate_registration_is_atomic() {
    let origin = drop_pose();
    let asset = RagdollAsset3d::humanoid_preset().unwrap();
    let different = RagdollAsset3d::new(asset.bones().to_vec(), &[]).unwrap();
    let mut first = World3d::new();
    let mut second = World3d::new();
    let _pool = RagdollPool3d::new(&mut first, asset.clone(), 1, origin).unwrap();
    let _other = RagdollPool3d::new(&mut second, different, 1, origin).unwrap();
    let before = second.state_digest(DigestMode::ExactInternal).unwrap();
    let mut snapshot = World3dSnapshot::default();
    first.capture_snapshot(&mut snapshot);
    assert_eq!(
        second.restore_snapshot(&snapshot),
        Err(PhysicsError::InvalidParameter)
    );
    assert_eq!(
        before,
        second.state_digest(DigestMode::ExactInternal).unwrap()
    );
    assert!(matches!(
        RagdollPool3d::new(&mut second, asset, 1, origin),
        Err(PhysicsError::DuplicateOrderKey)
    ));
    assert_eq!(
        before,
        second.state_digest(DigestMode::ExactInternal).unwrap()
    );
}
