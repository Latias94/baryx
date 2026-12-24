use alloc::{boxed::Box, vec, vec::Vec};
use baryx_3d::{
    ArticulationId, ArticulationJoint, ArticulationLinkId, ArticulationTree, Base, BodyPose3d,
    CoreCheckpoint3d, Drive, JointState, LinkBody, PhysicsError, Quat, Transform3, Vec3,
    World3dCore, WorldPos3,
};
use baryx_foundation::math::{Mat3, SymMat3};

use crate::math::{
    Res, check, clamp_angle, compose, finite, read_poses, rotation, rotvec, transform,
    validate_position,
};
use crate::{RagdollAsset3d, RagdollBoneDesc3d, RagdollDrive3d, RagdollJointLimits3d};

/// A floating-base Featherstone ragdoll compiled from the same asset as an impulse pool.
///
/// The world owns generalized coordinates, motor targets, and collider state, so its normal
/// snapshots and digests cover the whole tree. Create the tree before taking snapshots you
/// intend to replay through this handle. Parked pooling is specific to the impulse backend.
pub struct ArticulatedRagdoll3d {
    asset: RagdollAsset3d,
    id: ArticulationId,
    links: Box<[ArticulationLinkId]>,
    bone_in_link: Vec<Transform3>,
}

impl ArticulatedRagdoll3d {
    /// Builds a floating pelvis and parent-first revolute or spherical links at the bind pose.
    ///
    /// Each collider retains its original geometry, COM and mass. The native ABA API accepts
    /// only diagonal inertia in the link frame: for non-principal pivot frames the diagonal
    /// moments are retained, and products of inertia are omitted.
    /// Intra-tree contacts are excluded by the native articulation channel; links still contact
    /// terrain, rigid bodies, and other trees.
    pub fn spawn<P: WorldPos3>(
        world: &mut World3dCore<P>,
        asset: RagdollAsset3d,
        origin: BodyPose3d<P>,
    ) -> Res<Self> {
        validate_position(origin.p)?;
        let spawn = Transform3 {
            p: Vec3::ZERO,
            q: rotation(origin.q)?,
        };
        let bones = asset.bones();
        let root = spawn * bones[0].bind_pose;
        let mut tree = ArticulationTree::new(
            Base::Floating(link_body(&bones[0], Transform3::IDENTITY)?),
            root,
        )?;
        let mut bone_in_link = vec![Transform3::IDENTITY; bones.len()];
        for (index, bone) in bones.iter().enumerate().skip(1) {
            let parent = bone.parent.ok_or(PhysicsError::InvalidParameter)?;
            let desc = bone.joint.ok_or(PhysicsError::InvalidParameter)?;
            bone_in_link[index] = desc.child_frame.inv_mul(Transform3::IDENTITY);
            let rest = bone_in_link[parent] * desc.parent_frame;
            let bind = desc.target(bone.bind_pose.q);
            let (joint, initial) = match desc.limits {
                RagdollJointLimits3d::Revolute { angle }
                | RagdollJointLimits3d::SwingTwist {
                    swing: 0.0,
                    twist: angle,
                } => (
                    ArticulationJoint::Revolute {
                        axis: Vec3::X,
                        limits: Some(angle),
                        drive: None,
                    },
                    JointState {
                        position: clamp_angle(bind.twist_angle(Vec3::X), angle.0, angle.1),
                        ..JointState::default()
                    },
                ),
                RagdollJointLimits3d::SwingTwist { swing, twist } => (
                    ArticulationJoint::Spherical {
                        swing_limit: Some(swing),
                        twist_limit: Some(twist),
                        drive: None,
                    },
                    JointState {
                        orientation: bind,
                        ..JointState::default()
                    },
                ),
            };
            tree.add_link(
                parent,
                rest,
                link_body(bone, bone_in_link[index])?,
                joint,
                initial,
            )?;
        }
        for (index, bone) in bones.iter().enumerate() {
            let collider =
                tree.link_world_pose(index)? * bone_in_link[index] * bone.shape_local_pose;
            let bounds = origin
                .p
                .conservative_world_aabb(bone.shape.compute_aabb(collider));
            finite(bounds.min.is_finite() && bounds.max.is_finite())?;
        }

        let (id, links) =
            world.try_core_transaction(&mut CoreCheckpoint3d::default(), |world| {
                let id = world.create_articulation_at(tree, origin.p)?;
                let links = attach_colliders(world, id, bones, &bone_in_link)?;
                Ok((id, links))
            })?;
        Ok(Self {
            asset,
            id,
            links,
            bone_in_link,
        })
    }

    /// Native world handle of the floating tree.
    pub fn id(&self) -> ArticulationId {
        self.id
    }

    /// Native link handles in the original bone order (including the floating base).
    pub fn link_ids(&self) -> &[ArticulationLinkId] {
        &self.links
    }

    /// Writes each bone's world transform, not its inboard pivot transform.
    pub fn read_world_poses<P: WorldPos3>(
        &self,
        world: &World3dCore<P>,
        out: &mut [Transform3],
    ) -> Res {
        self.read_world_poses_relative_to(world, P::default(), out)
    }

    /// Writes world-oriented skinning transforms relative to a render origin.
    pub fn read_world_poses_relative_to<P: WorldPos3>(
        &self,
        world: &World3dCore<P>,
        origin: P,
        out: &mut [Transform3],
    ) -> Res {
        read_poses(
            self.links.len(),
            out,
            |index| self.pose(world, index),
            |_| None,
            origin,
        )
    }

    /// Writes parent-local bone transforms, with the root relative to the world origin.
    pub fn read_local_bone_poses<P: WorldPos3>(
        &self,
        world: &World3dCore<P>,
        out: &mut [Transform3],
    ) -> Res {
        self.read_local_bone_poses_relative_to(world, P::default(), out)
    }

    /// Writes parent-local bone transforms, with only the root relative to the supplied origin.
    pub fn read_local_bone_poses_relative_to<P: WorldPos3>(
        &self,
        world: &World3dCore<P>,
        origin: P,
        out: &mut [Transform3],
    ) -> Res {
        read_poses(
            self.links.len(),
            out,
            |index| self.pose(world, index),
            |index| self.asset.bones()[index].parent,
            origin,
        )
    }

    /// Sets native PD drives from parent-local animation orientations, projected into limits.
    /// The root position and orientation are integrated freely; translations are not driven.
    pub fn set_active_target<P: WorldPos3>(
        &self,
        world: &mut World3dCore<P>,
        local_poses: &[Transform3],
        gains: RagdollDrive3d,
    ) -> Res {
        check(local_poses.len() == self.links.len())?;
        let gains = gains.validated()?;
        transform(local_poses[0])?;
        let targets = self.asset.bones()[1..]
            .iter()
            .zip(&local_poses[1..])
            .map(|(bone, &pose)| {
                let joint = bone.joint.ok_or(PhysicsError::InvalidParameter)?;
                let target = joint.target(transform(pose)?.q);
                let gains = gains.limited_by(joint.drive);
                let mut target_vel = Vec3::ZERO;
                let target_pos = match joint.limits {
                    RagdollJointLimits3d::Revolute { angle }
                    | RagdollJointLimits3d::SwingTwist {
                        swing: 0.0,
                        twist: angle,
                    } => Vec3::X * clamp_angle(target.twist_angle(Vec3::X), angle.0, angle.1),
                    RagdollJointLimits3d::SwingTwist { twist, .. }
                        if twist.1 - twist.0 > core::f32::consts::PI && gains.damping > 0. =>
                    {
                        // The native spherical motor takes a principal logarithm. Center
                        // its spring on the legal interval so neither stop wraps. Encode
                        // the remaining constant spring torque in the PD velocity term:
                        // k * (desired - mid) = damping * target_vel along the swung axis.
                        let (swing, desired) = crate::drive::swing_and_twist(target, twist);
                        let mid = 0.5 * (twist.0 + twist.1);
                        target_vel = swing.rotate(Vec3::X)
                            * ((desired - mid) * gains.stiffness / gains.damping);
                        rotvec(swing * Quat::from_axis_angle(Vec3::X, mid))
                    }
                    RagdollJointLimits3d::SwingTwist { .. } => rotvec(target),
                };
                let drive = (gains.max_torque > 0.0).then_some(Drive {
                    stiffness: gains.stiffness,
                    damping: gains.damping,
                    max_force: gains.max_torque,
                    target_pos,
                    target_vel,
                });
                Ok(drive)
            });
        world.set_articulation_targets(self.id, targets)
    }

    /// Disables all motors while retaining joint limits and collision shapes.
    pub fn clear_active_target<P: WorldPos3>(&self, world: &mut World3dCore<P>) -> Res {
        world.set_articulation_targets(
            self.id,
            core::iter::repeat_n(Ok(None), self.links.len() - 1),
        )
    }

    /// Retires this tree and its colliders. Do not call while replaying its topology.
    pub fn destroy<P: WorldPos3>(self, world: &mut World3dCore<P>) -> Res {
        world.destroy_articulation(self.id)
    }

    fn pose<P: WorldPos3>(&self, world: &World3dCore<P>, index: usize) -> Res<BodyPose3d<P>> {
        let link = world.articulation_link_pose(self.links[index])?;
        Ok(compose(link, self.bone_in_link[index]))
    }
}

fn link_body(bone: &RagdollBoneDesc3d, bone_in_link: Transform3) -> Res<LinkBody> {
    let collider = bone_in_link * bone.shape_local_pose;
    let mass = bone.shape.try_mass_properties(bone.density)?;
    let inertia = SymMat3::rotate_sym(Mat3::from_quat(collider.q), mass.inertia);
    Ok(LinkBody {
        mass: mass.mass,
        com: collider.transform_point(mass.center),
        inertia: Vec3::new(inertia.xx, inertia.yy, inertia.zz),
    })
}

fn attach_colliders<P: WorldPos3>(
    world: &mut World3dCore<P>,
    id: ArticulationId,
    bones: &[RagdollBoneDesc3d],
    bone_in_link: &[Transform3],
) -> Res<Box<[ArticulationLinkId]>> {
    let mut links = Vec::with_capacity(bones.len());
    for (index, bone) in bones.iter().enumerate() {
        let link = world.articulation_link(id, index)?;
        let mut collider = bone.collider();
        collider.local_transform = bone_in_link[index] * collider.local_transform;
        world.attach_articulation_shape(link, collider)?;
        links.push(link);
    }
    Ok(links.into_boxed_slice())
}
