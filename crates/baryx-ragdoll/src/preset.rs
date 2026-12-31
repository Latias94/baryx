use alloc::vec::Vec;
use baryx_3d::{Box3d, Capsule3d, Quat, Shape3d, Transform3, Vec3};
use core::f32::consts::FRAC_PI_2;

use crate::math::Res;
use crate::{
    RagdollAsset3d, RagdollBoneDesc3d, RagdollDrive3d, RagdollJointDesc3d, RagdollJointLimits3d,
    RagdollMaterial3d,
};

impl RagdollAsset3d {
    /// Humanoid with passive friction weighted by each joint's drive torque ceiling.
    pub fn humanoid_with_passive_friction(base_torque: f32) -> Res<Self> {
        Self::humanoid_preset()?.with_passive_joint_friction(base_torque)
    }

    /// Builds a 14-bone, Y-up, +Z-forward adult humanoid in metres.
    ///
    /// Order: pelvis, spine, chest, head, left upper/lower arm, right upper/lower arm,
    /// left thigh/shin/foot, right thigh/shin/foot. Place the pelvis about 0.88 m above the soles.
    pub fn humanoid_preset() -> Res<Self> {
        use RagdollJointLimits3d::{Revolute, SwingTwist};

        let mut builder = Preset {
            bones: Vec::with_capacity(14),
            centers: Vec::with_capacity(14),
        };
        let joint = |pivot, frame, limits, max_torque| Some((pivot, frame, limits, max_torque));
        let cone = |swing, twist: f32| SwingTwist {
            swing,
            twist: (-twist, twist),
        };
        let long_axis = Quat::from_axis_angle(Vec3::Z, -FRAC_PI_2);

        builder.add(None, Vec3::ZERO, capsule(Vec3::X, 0.102, 0.121)?, None);
        builder.add(
            Some(0),
            Vec3::Y * 0.178,
            capsule(Vec3::Y, 0.062, 0.095)?,
            joint(Vec3::Y * 0.098, long_axis, cone(0.35, 0.32), 220.0),
        );
        builder.add(
            Some(1),
            Vec3::Y * 0.370,
            capsule(Vec3::X, 0.115, 0.127)?,
            joint(Vec3::Y * 0.253, long_axis, cone(0.4, 0.35), 220.0),
        );
        builder.add(
            Some(2),
            Vec3::Y * 0.632,
            capsule(Vec3::Y, 0.041, 0.096)?,
            joint(Vec3::Y * 0.522, long_axis, cone(0.65, 0.85), 65.0),
        );

        for side in [-1.0, 1.0] {
            let upper = builder.bones.len();
            builder.add(
                Some(2),
                Vec3::new(side * 0.280, 0.274, 0.0),
                capsule(Vec3::Y, 0.078, 0.069)?,
                joint(
                    Vec3::new(side * 0.249, 0.407, 0.0),
                    long_axis,
                    cone(1.75, 1.15),
                    110.0,
                ),
            );
            builder.add(
                Some(upper),
                Vec3::new(side * 0.300, 0.012, 0.0),
                capsule(Vec3::Y, 0.084, 0.052)?,
                joint(
                    Vec3::new(side * 0.295, 0.142, 0.0),
                    Quat::IDENTITY,
                    Revolute {
                        angle: (-2.45, 0.12),
                    },
                    90.0,
                ),
            );
        }

        for side in [-1.0, 1.0] {
            let thigh = builder.bones.len();
            let hip = side * 0.116;
            builder.add(
                Some(0),
                Vec3::new(hip, -0.216, 0.0),
                capsule(Vec3::Y, 0.111, 0.086)?,
                joint(
                    Vec3::new(hip, -0.052, 0.0),
                    long_axis,
                    cone(1.15, 0.63),
                    320.0,
                ),
            );
            builder.add(
                Some(thigh),
                Vec3::new(hip, -0.610, 0.0),
                capsule(Vec3::Y, 0.119, 0.065)?,
                joint(
                    Vec3::new(hip, -0.417, 0.0),
                    Quat::IDENTITY,
                    Revolute {
                        angle: (-0.12, 2.45),
                    },
                    290.0,
                ),
            );
            builder.add(
                Some(thigh + 1),
                Vec3::new(hip, -0.830, 0.046),
                Shape3d::Box(Box3d::try_new(Vec3::new(0.066, 0.045, 0.124))?),
                joint(
                    Vec3::new(hip, -0.788, 0.0),
                    Quat::IDENTITY,
                    cone(0.58, 0.35),
                    210.0,
                ),
            );
        }

        Self::new(builder.bones, &[(0, 2), (0, 5), (0, 7), (1, 4), (1, 6)])
    }
}

fn capsule(axis: Vec3, half_segment: f32, radius: f32) -> Res<Shape3d> {
    let end = axis * half_segment;
    Ok(Shape3d::Capsule(Capsule3d::try_from_segment(
        -end, end, radius,
    )?))
}

struct Preset {
    bones: Vec<RagdollBoneDesc3d>,
    centers: Vec<Vec3>,
}

impl Preset {
    fn add(
        &mut self,
        parent: Option<usize>,
        center: Vec3,
        shape: Shape3d,
        joint: Option<(Vec3, Quat, RagdollJointLimits3d, f32)>,
    ) {
        let parent_center = parent.map_or(Vec3::ZERO, |parent| self.centers[parent]);
        let joint = joint.map(|(pivot, frame, limits, max_torque)| RagdollJointDesc3d {
            max_friction_torque: 0.0,
            parent_frame: Transform3 {
                p: pivot - parent_center,
                q: frame,
            },
            child_frame: Transform3 {
                p: pivot - center,
                q: frame,
            },
            limits,
            drive: RagdollDrive3d {
                stiffness: 1600.0,
                damping: 90.0,
                max_torque,
            },
        });
        self.bones.push(RagdollBoneDesc3d {
            parent,
            bind_pose: Transform3 {
                p: center - parent_center,
                q: Quat::IDENTITY,
            },
            shape,
            shape_local_pose: Transform3::IDENTITY,
            density: 950.0,
            material: RagdollMaterial3d::default(),
            joint,
        });
        self.centers.push(center);
    }
}
