use alloc::{boxed::Box, vec, vec::Vec};
use baryx_3d::{
    AngularLimitRange3d, ArticulationId, ArticulationJoint, ArticulationJointDynamics,
    ArticulationLinkId, ArticulationTree, Base, BodyPose3d, CoreCheckpoint3d, Drive, JointState,
    LinkBody, PhysicsError, Transform3, Vec3, World3dCore, WorldPos3, normalize_angular_limits,
};
use baryx_foundation::math::{Mat3, SymMat3};

use crate::math::{
    Res, check, clamp_angle, compose, finite, read_poses, rotation, timestep, transform,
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
    /// Uses the full central tensor in the pivot frame. The tree backend supports circular
    /// cones and tree edges only. Unequal half angles or loop joints return InvalidParameter.
    pub fn spawn<P: WorldPos3>(
        world: &mut World3dCore<P>,
        asset: RagdollAsset3d,
        origin: BodyPose3d<P>,
    ) -> Res<Self> {
        Self::spawn_with_options(world, asset, origin, false, &[])
    }

    /// Configure intra-tree collisions and optional armature, damping and friction per
    /// child in bone order. An empty slice selects native defaults for all child links.
    pub fn spawn_with_options<P: WorldPos3>(
        world: &mut World3dCore<P>,
        asset: RagdollAsset3d,
        origin: BodyPose3d<P>,
        self_collision: bool,
        dynamics: &[ArticulationJointDynamics],
    ) -> Res<Self> {
        check(
            asset.additional_joints().is_empty()
                && (dynamics.is_empty() || dynamics.len() == asset.bones().len() - 1),
        )?;
        validate_position(origin.p)?;
        let spawn = Transform3 {
            p: Vec3::ZERO,
            q: rotation(origin.q)?,
        };
        let bones = asset.bones();
        let root = spawn * bones[0].bind_pose;
        let mut tree = ArticulationTree::new(
            Base::Floating(link_body(&asset, 0, Transform3::IDENTITY)),
            root,
        )?;
        let mut bone_in_link = vec![Transform3::IDENTITY; bones.len()];
        for (index, bone) in bones.iter().enumerate().skip(1) {
            let parent = bone.parent.ok_or(PhysicsError::InvalidParameter)?;
            let desc = bone.joint.ok_or(PhysicsError::InvalidParameter)?;
            bone_in_link[index] = desc.child_frame.inv_mul(Transform3::IDENTITY);
            let rest = bone_in_link[parent] * desc.parent_frame;
            let bind = desc.target(bone.bind_pose.q);
            let st = desc.limits.settings();
            check(st.normal_half_cone_angle == st.plane_half_cone_angle)?;
            let limits = twist_limits(desc.limits);
            let (joint, initial) = if let Some((lo, hi)) = limits
                && st.normal_half_cone_angle == 0.
            {
                (
                    ArticulationJoint::Revolute {
                        axis: Vec3::X,
                        limits,
                        drive: None,
                    },
                    JointState {
                        position: clamp_angle(bind.twist_angle(Vec3::X), lo, hi),
                        ..Default::default()
                    },
                )
            } else {
                // A free hinge uses a swing-locked quaternion so the servo wraps across pi.
                (
                    ArticulationJoint::Spherical {
                        swing_limit: Some(st.normal_half_cone_angle),
                        twist_limit: limits,
                        drive: None,
                    },
                    JointState {
                        orientation: bind,
                        ..Default::default()
                    },
                )
            };
            tree.add_link(
                parent,
                rest,
                link_body(&asset, index, bone_in_link[index]),
                joint,
                initial,
            )?;
            if let Some(&d) = dynamics.get(index - 1) {
                tree.set_joint_dynamics(index, d)?;
            }
        }
        tree.set_self_collision(self_collision);
        for &(a, b) in asset.disabled_pairs() {
            if bones[b].parent != Some(a) {
                tree.disable_self_collision_pair(a, b)?;
            }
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

    /// Immutable skeleton asset compiled into this articulated ragdoll.
    pub fn asset(&self) -> &RagdollAsset3d {
        &self.asset
    }

    pub(crate) fn bone_in_link(&self) -> &[Transform3] {
        &self.bone_in_link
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
        self.set_targets(world, None, local_poses, 1., gains)
    }

    /// Set native orientation and parent-frame velocity targets from consecutive samples.
    pub fn set_active_target_with_velocity<P: WorldPos3>(
        &self,
        world: &mut World3dCore<P>,
        prev_local: &[Transform3],
        curr_local: &[Transform3],
        dt: f32,
        gains: RagdollDrive3d,
    ) -> Res {
        timestep(dt)?;
        self.set_targets(world, Some(prev_local), curr_local, dt, gains)
    }

    fn set_targets<P: WorldPos3>(
        &self,
        world: &mut World3dCore<P>,
        previous: Option<&[Transform3]>,
        current: &[Transform3],
        dt: f32,
        gains: RagdollDrive3d,
    ) -> Res {
        check(
            current.len() == self.links.len() && previous.is_none_or(|p| p.len() == current.len()),
        )?;
        let gains = gains.validated()?;
        transform(current[0])?;
        if let Some(prev) = previous {
            transform(prev[0])?;
        }
        let targets = self
            .asset
            .bones()
            .iter()
            .enumerate()
            .skip(1)
            .map(|(i, bone)| {
                let joint = bone.joint.ok_or(PhysicsError::InvalidParameter)?;
                let prev = previous.map(|p| transform(p[i])).transpose()?.map(|p| p.q);
                let target = joint.sample(prev, transform(current[i])?.q, dt);
                let gains = gains.limited_by(joint.drive);
                let (target_pos, target_orientation) = if let Some((lo, hi)) =
                    twist_limits(joint.limits)
                    && joint.limits.settings().normal_half_cone_angle == 0.
                {
                    (
                        Vec3::X * clamp_angle(target.orientation.twist_angle(Vec3::X), lo, hi),
                        None,
                    )
                } else {
                    (Vec3::ZERO, Some(target.orientation))
                };
                Ok((gains.max_torque > 0.).then_some(Drive {
                    stiffness: gains.stiffness,
                    damping: gains.damping,
                    max_force: gains.max_torque,
                    target_pos,
                    target_orientation,
                    target_vel: target.velocity,
                }))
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

fn twist_limits(limits: RagdollJointLimits3d) -> Option<(f32, f32)> {
    let st = limits.settings();
    match normalize_angular_limits(st.twist_min, st.twist_max) {
        AngularLimitRange3d::Free => None,
        AngularLimitRange3d::Locked(x) => Some((x, x)),
        AngularLimitRange3d::Limited(lo, hi) => Some((lo, hi)),
    }
}

fn link_body(asset: &RagdollAsset3d, index: usize, bone_in_link: Transform3) -> LinkBody {
    let m = asset.mass_properties()[index];
    LinkBody {
        mass: m.mass,
        com: bone_in_link.transform_point(m.center),
        inertia: SymMat3::rotate_sym(Mat3::from_quat(bone_in_link.q), m.inertia),
    }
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
