use alloc::{boxed::Box, vec, vec::Vec};
use baryx_3d::{
    AngularLimitRange3d, ArticulationId, ArticulationJoint, ArticulationJointDynamics,
    ArticulationLinkId, ArticulationSoftLimit, ArticulationTree, Base, BodyPose3d,
    CoreCheckpoint3d, DVec3, Drive, IkResult3d, IkSettings3d, IkTarget3d, JointState, LinkBody,
    PhysicsError, Transform3, Vec3, World3dCore, WorldPos3, normalize_angular_limits,
};
use baryx_foundation::math::{Mat3, SymMat3, abs_f32, flush_subnormal_f32, max_f32};

use crate::control::{HitReactionBlend3d, PhysicsControlSettings3d};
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
    shadow: ArticulationTree,
    tau_scratch: Vec<f32>,
    control: PhysicsControlSettings3d,
    world_targets: Vec<(BodyPose3d<DVec3>, Vec3, Vec3)>,
    hit_reaction: HitReactionBlend3d,
    native_gravity_compensation: f32,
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
        Self::spawn_with_control(
            world,
            asset,
            origin,
            self_collision,
            dynamics,
            &[],
            PhysicsControlSettings3d::default(),
        )
    }

    /// Configure intra-tree collisions, per-child joint dynamics, compliant soft limits,
    /// and dual-space [`PhysicsControlSettings3d`] (including native RNEA gravity compensation).
    #[allow(clippy::too_many_arguments)]
    pub fn spawn_with_control<P: WorldPos3>(
        world: &mut World3dCore<P>,
        asset: RagdollAsset3d,
        origin: BodyPose3d<P>,
        self_collision: bool,
        dynamics: &[ArticulationJointDynamics],
        soft_limits: &[ArticulationSoftLimit],
        control: PhysicsControlSettings3d,
    ) -> Res<Self> {
        let child_count = asset.bones().len() - 1;
        check(
            asset.additional_joints().is_empty()
                && (dynamics.is_empty() || dynamics.len() == child_count)
                && (soft_limits.is_empty() || soft_limits.len() == child_count),
        )?;
        let control = control.validated(asset.bones().len())?;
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
            if let Some(&sl) = soft_limits.get(index - 1) {
                tree.set_joint_soft_limit(index, sl)?;
            }
        }
        let native_gravity_compensation = if control.enabled {
            control.gravity_compensation
        } else {
            0.0
        };
        if native_gravity_compensation > 0.0 {
            tree.set_gravity_compensation(native_gravity_compensation)?;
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

        let shadow = tree.clone();
        let tau_scratch = vec![0.0f32; shadow.dof_count()];
        let mut bind_p = vec![origin; bones.len()];
        asset.write_bind_poses(origin, &mut bind_p)?;
        let world_targets = bind_p
            .into_iter()
            .map(|p| (BodyPose3d::new(p.p.to_dvec3(), p.q), Vec3::ZERO, Vec3::ZERO))
            .collect();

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
            shadow,
            tau_scratch,
            control,
            world_targets,
            hit_reaction: HitReactionBlend3d::default(),
            native_gravity_compensation,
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

    /// Updates dual-space [`PhysicsControlSettings3d`] for this articulated ragdoll.
    pub fn set_physics_control(&mut self, settings: PhysicsControlSettings3d) -> Res {
        self.control = settings.validated(self.links.len())?;
        Ok(())
    }

    /// Borrows the active [`PhysicsControlSettings3d`].
    pub fn physics_control(&self) -> &PhysicsControlSettings3d {
        &self.control
    }

    /// Updates the desired world-space pose and velocity for a controlled bone without allocating.
    pub fn set_world_control_target<P: WorldPos3>(
        &mut self,
        bone_index: usize,
        pose: BodyPose3d<P>,
        linear_vel: Vec3,
        angular_vel: Vec3,
    ) -> Res {
        let dst = self
            .world_targets
            .get_mut(bone_index)
            .ok_or(PhysicsError::InvalidParameter)?;
        validate_position(pose.p)?;
        let q = rotation(pose.q)?;
        finite(linear_vel.is_finite() && angular_vel.is_finite())?;
        *dst = (
            BodyPose3d::new(pose.p.to_dvec3(), q),
            linear_vel.flush_subnormal(),
            angular_vel.flush_subnormal(),
        );
        Ok(())
    }

    /// Updates all bone world-space control targets from a world-space animation pose slice.
    pub fn set_world_control_poses<P: WorldPos3>(&mut self, poses: &[BodyPose3d<P>]) -> Res {
        check(poses.len() == self.world_targets.len())?;
        for (dst, &pose) in self.world_targets.iter_mut().zip(poses) {
            validate_position(pose.p)?;
            let q = rotation(pose.q)?;
            *dst = (
                BodyPose3d::new(pose.p.to_dvec3(), q),
                Vec3::ZERO,
                Vec3::ZERO,
            );
        }
        Ok(())
    }

    /// Applies an impact impulse to `bone_index` and relaxes stiffness across its subtree,
    /// recovering smoothly over `recovery_seconds`.
    pub fn apply_hit_reaction<P: WorldPos3>(
        &mut self,
        world: &mut World3dCore<P>,
        bone_index: usize,
        impulse: Vec3,
        relax_strength: f32,
        recovery_seconds: f32,
    ) -> Res {
        finite(impulse.is_finite())?;
        let hit = HitReactionBlend3d::new_active(
            bone_index,
            self.links.len(),
            relax_strength,
            recovery_seconds,
        )?;
        let bone_pose = self.pose(world, bone_index)?;
        let com_world = bone_pose.p.add_f32(
            bone_pose
                .q
                .rotate(self.asset.mass_properties()[bone_index].center),
        );
        world.apply_articulation_link_impulse(
            self.links[bone_index],
            com_world,
            impulse.flush_subnormal(),
            Vec3::ZERO,
        )?;
        self.hit_reaction = hit;
        Ok(())
    }

    /// Returns the currently active localized hit-reaction state.
    pub fn hit_reaction(&self) -> HitReactionBlend3d {
        self.hit_reaction
    }

    /// Computes exact RNEA generalized gravity torques `g(q)` into `out_tau` (`len == dof_count`)
    /// with zero steady-state allocations.
    pub fn compute_gravity_torques<P: WorldPos3>(
        &mut self,
        world: &World3dCore<P>,
        out_tau: &mut [f32],
    ) -> Res {
        self.sync_shadow(world)?;
        self.shadow
            .compute_generalized_gravity_force(world.gravity(), out_tau)
    }

    /// Computes exact RNEA generalized Coriolis & centrifugal torques `C(q, qdot) * qdot`
    /// into `out_tau` (`len == dof_count`) with zero steady-state allocations.
    pub fn compute_coriolis_torques<P: WorldPos3>(
        &mut self,
        world: &World3dCore<P>,
        out_tau: &mut [f32],
    ) -> Res {
        self.sync_shadow(world)?;
        self.shadow.compute_coriolis_and_centrifugal_force(out_tau)
    }

    /// Total generalized DOFs of the underlying Featherstone tree (including 6 floating base DOFs).
    pub fn dof_count(&self) -> usize {
        self.shadow.dof_count()
    }

    /// Solves Damped Least-Squares multibody IK on the articulated skeleton and writes the
    /// resulting parent-local bone poses into `out_local_poses` (ready for [`Self::set_active_target`]).
    pub fn solve_ik<P: WorldPos3>(
        &mut self,
        world: &World3dCore<P>,
        mut target: IkTarget3d,
        mut settings: IkSettings3d,
        out_local_poses: &mut [Transform3],
    ) -> Res<IkResult3d> {
        check(out_local_poses.len() == self.links.len())?;
        let base_origin = self.sync_shadow(world)?;
        // Express target position in the shadow tree's local frame (origin at current root position).
        target.target_position -= base_origin.sub_to_f32(P::default());
        settings.apply_to_tree = true;
        let result = self.shadow.solve_ik_target(target, settings, None)?;
        let bones = self.asset.bones();
        for (i, dst) in out_local_poses.iter_mut().enumerate() {
            let link_world = self.shadow.link_world_pose(i)?;
            let bone_world = link_world * self.bone_in_link[i];
            if let Some(parent) = bones[i].parent {
                let parent_world = self.shadow.link_world_pose(parent)? * self.bone_in_link[parent];
                *dst = parent_world.inv_mul(bone_world);
            } else {
                *dst = Transform3 {
                    p: bone_world.p + base_origin.sub_to_f32(P::default()),
                    q: bone_world.q,
                };
            }
        }
        Ok(result)
    }

    /// Publishes dual-space `PhysicsControl` parent-space drives (scaled by [`crate::BoneControl3d`]
    /// and [`HitReactionBlend3d`]), residual RNEA gravity compensation feedforward, and
    /// [`crate::WorldSpaceControl3d`] root/chest balance impulses before a world step.
    pub fn prepare_control<P: WorldPos3>(
        &mut self,
        world: &mut World3dCore<P>,
        local_targets: &[Transform3],
        base_gains: RagdollDrive3d,
        dt: f32,
    ) -> Res {
        timestep(dt)?;
        check(local_targets.len() == self.links.len())?;
        let base_gains = base_gains.validated()?;
        transform(local_targets[0])?;

        let hit = self.hit_reaction;
        let hit_active = hit.is_active();
        let hit_stiff = hit.stiffness_scale();
        let hit_damp = hit.damping_scale();

        let residual_gc = if self.control.enabled {
            self.control.gravity_compensation - self.native_gravity_compensation
        } else {
            -self.native_gravity_compensation
        };
        let need_rnea = abs_f32(residual_gc) > 1e-6 && world.gravity() != Vec3::ZERO;
        if need_rnea {
            self.sync_shadow(world)?;
            self.shadow
                .compute_generalized_gravity_force(world.gravity(), &mut self.tau_scratch)?;
        }

        let bones = self.asset.bones();
        let shadow = &self.shadow;
        let tau_scratch = &self.tau_scratch;
        let control = &self.control;
        let targets = bones.iter().enumerate().skip(1).map(|(i, bone)| {
            let joint = bone.joint.ok_or(PhysicsError::InvalidParameter)?;
            let target = joint.sample(None, transform(local_targets[i])?.q, dt);
            let mut g = base_gains;
            if control.enabled {
                let bc = control.bone_control(i);
                g.stiffness = flush_subnormal_f32(g.stiffness * bc.stiffness_scale);
                g.damping = flush_subnormal_f32(g.damping * bc.damping_scale);
                g.max_torque = flush_subnormal_f32(g.max_torque * bc.max_torque_scale);
            }
            if hit_active && self.asset.is_in_subtree(i, hit.bone_index) {
                g.stiffness = flush_subnormal_f32(g.stiffness * hit_stiff);
                g.damping = flush_subnormal_f32(g.damping * hit_damp);
            }
            let gains = g.limited_by(joint.drive);
            let is_revolute = twist_limits(joint.limits).is_some()
                && joint.limits.settings().normal_half_cone_angle == 0.;
            let (target_pos, target_orientation) = if is_revolute {
                let (lo, hi) = twist_limits(joint.limits).unwrap();
                (
                    Vec3::X * clamp_angle(target.orientation.twist_angle(Vec3::X), lo, hi),
                    None,
                )
            } else {
                (Vec3::ZERO, Some(target.orientation))
            };
            let mut damping = gains.damping;
            let mut max_force = gains.max_torque;
            let mut target_vel = target.velocity;
            if need_rnea {
                let (off, n) = shadow.link_dof_range(i)?;
                let bone_gc = if control.enabled {
                    residual_gc * control.bone_control(i).gravity_compensation_scale
                } else {
                    residual_gc
                };
                let tau_vec = match n {
                    1 => Vec3::X * (tau_scratch[off] * bone_gc),
                    3 => Vec3::new(
                        tau_scratch[off] * bone_gc,
                        tau_scratch[off + 1] * bone_gc,
                        tau_scratch[off + 2] * bone_gc,
                    ),
                    _ => Vec3::ZERO,
                };
                if tau_vec != Vec3::ZERO {
                    if damping <= 1e-4 {
                        damping = 1e-4;
                    }
                    let ff_vel = if is_revolute {
                        tau_vec * (1.0 / damping)
                    } else {
                        let q_cur = shadow.joint_state(i)?.orientation;
                        q_cur.rotate(tau_vec * (1.0 / damping))
                    };
                    target_vel = (target_vel + ff_vel).flush_subnormal();
                    max_force = max_f32(max_force, tau_vec.length() * 2.0 + 1.0);
                }
            }
            Ok(
                (max_force > 0. && (gains.stiffness > 0. || damping > 0.)).then_some(Drive {
                    stiffness: gains.stiffness,
                    damping,
                    max_force,
                    target_pos,
                    target_orientation,
                    target_vel,
                }),
            )
        });
        world.set_articulation_targets(self.id, targets)?;

        if self.control.enabled && !self.control.world_controls.is_empty() {
            let gravity = world.gravity();
            let total_mass: f32 = self.asset.mass_properties().iter().map(|m| m.mass).sum();
            for ctrl in &self.control.world_controls {
                let idx = ctrl.bone_index;
                let bone_pose = self.pose(world, idx)?;
                let link_pose = world.articulation_link_pose(self.links[idx])?;
                let link_vel = world.articulation_link_velocity(self.links[idx])?;
                let com_offset_world = bone_pose.q.rotate(self.asset.mass_properties()[idx].center);
                let com_world = bone_pose.p.add_f32(com_offset_world);
                let arm_from_link = com_world.sub_to_f32(link_pose.p);
                let lin_vel = link_vel.linear + link_vel.angular.cross(arm_from_link);
                let (target_d, target_lin, target_ang) = self.world_targets[idx];
                let target_pose = BodyPose3d::new(P::from_dvec3(target_d.p), target_d.q);
                let relax_scale = if hit_active && self.asset.is_in_subtree(idx, hit.bone_index) {
                    hit_stiff
                } else {
                    1.0
                };
                let (force, torque) = ctrl.evaluate(
                    bone_pose,
                    lin_vel,
                    link_vel.angular,
                    target_pose,
                    target_lin,
                    target_ang,
                    gravity,
                    total_mass,
                    relax_scale,
                );
                let lin_imp = (force * dt).flush_subnormal();
                let ang_imp = (torque * dt).flush_subnormal();
                if lin_imp != Vec3::ZERO || ang_imp != Vec3::ZERO {
                    world.apply_articulation_link_impulse(
                        self.links[idx],
                        com_world,
                        lin_imp,
                        ang_imp,
                    )?;
                }
            }
        }
        if hit_active {
            self.hit_reaction.advance(dt);
        }
        Ok(())
    }

    /// Calls [`Self::prepare_control`] and advances the world by `dt`.
    pub fn step_control<P: WorldPos3>(
        &mut self,
        world: &mut World3dCore<P>,
        local_targets: &[Transform3],
        base_gains: RagdollDrive3d,
        dt: f32,
    ) -> Res {
        self.prepare_control(world, local_targets, base_gains, dt)?;
        world.step(dt)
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

    fn sync_shadow<P: WorldPos3>(&mut self, world: &World3dCore<P>) -> Res<P> {
        let root_pose = world.articulation_link_pose(self.links[0])?;
        let root_vel = world.articulation_link_velocity(self.links[0])?;
        self.shadow.set_base_state(
            Transform3 {
                p: Vec3::ZERO,
                q: root_pose.q,
            },
            root_vel,
        )?;
        for i in 1..self.links.len() {
            let js = world.articulation_joint_state(self.links[i])?;
            self.shadow.set_joint_state(i, js)?;
        }
        Ok(root_pose.p)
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
