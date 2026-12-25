//! End-to-end tests using only the two crates' public APIs.
#![forbid(unsafe_code)]

mod fuzz;
mod joints;
mod lifecycle;
mod rigid;
mod validation;

#[cfg(feature = "articulation")]
mod articulated;

use baryx_3d::{
    BodyDesc3d, BodyId, BodyPose3d, Box3d, Quat, Shape3d, ShapeDesc3d, Transform3, Vec3, World3d,
};
use baryx_ragdoll::RagdollAsset3d;

const DT: f32 = 1.0 / 120.0;

fn floor(world: &mut World3d) -> BodyId {
    let body = world
        .create_body(BodyDesc3d::static_at(-Vec3::Y * 0.25))
        .unwrap();
    let mut shape = ShapeDesc3d::new(Shape3d::Box(
        Box3d::try_new(Vec3::new(12.0, 0.25, 12.0)).unwrap(),
    ));
    shape.friction = 0.9;
    shape.enable_hit_events = true;
    world.attach_shape(body, shape).unwrap();
    body
}

fn bind(asset: &RagdollAsset3d, origin: BodyPose3d) -> Vec<BodyPose3d> {
    let mut output = vec![origin; asset.bones().len()];
    asset.write_bind_poses(origin, &mut output).unwrap();
    output
}

fn drop_pose() -> BodyPose3d {
    BodyPose3d::new(Vec3::Y * 2.2, Quat::from_axis_angle(Vec3::Z, 0.4))
}

#[track_caller]
fn assert_coherent(asset: &RagdollAsset3d, poses: &[Transform3], tolerance: f32) {
    for (index, (bone, pose)) in asset.bones().iter().zip(poses).enumerate() {
        assert!(
            pose.p.is_finite() && pose.q.is_finite(),
            "bone {index}: {pose:?}"
        );
        if let (Some(parent), Some(joint)) = (bone.parent, bone.joint) {
            let parent_pivot = poses[parent].transform_point(joint.parent_frame.p);
            let child_pivot = pose.transform_point(joint.child_frame.p);
            let stretch = (parent_pivot - child_pivot).length();
            assert!(stretch < tolerance, "bone {index}: stretch {stretch} m");
        }
    }
}
