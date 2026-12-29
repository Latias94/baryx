use alloc::{boxed::Box, vec, vec::Vec};
use baryx_3d::{
    ArticulationId, ArticulationJoint, ArticulationJointDynamics, ArticulationLinkId,
    ArticulationPredictScratch, ArticulationSoftLimit, ArticulationTree, Base, BodyPose3d,
    CoreCheckpoint3d, Drive, IkResult3d, IkSettings3d, IkTarget3d, JointState, LinkBody,
    PhysicsError, Transform3, Vec3, World3dCore, WorldPos3,
};
use baryx_core::RollbackParticipant;
use baryx_foundation::hash::CanonicalHasher;
use baryx_foundation::math::{Mat3, SymMat3, abs_f32, flush_subnormal_f32};

use crate::control::{ClosedLoopEndpoint3d, HitReactionBlend3d, PhysicsControlSettings3d};
use crate::drive::{articulation_drive, controlled_gains, twist_limits};
use crate::math::{
    Res, check, clamp_angle, compose, finite, read_poses, rotation, timestep, transform,
    validate_position,
};
use crate::state::ArticulatedControlState;
use crate::{RagdollAsset3d, RagdollBoneDesc3d, RagdollDrive3d};

/// A floating-base Featherstone ragdoll compiled from the same asset as an impulse pool.
///
/// The world owns generalized coordinates, motors and colliders. Capture this
/// participant alongside it for controls, world-space targets and hit reactions.
pub struct ArticulatedRagdoll3d<P: WorldPos3 = Vec3> {
    asset: RagdollAsset3d,
    id: ArticulationId,
    links: Box<[ArticulationLinkId]>,
    bone_in_link: Vec<Transform3>,
    dof_count: usize,
    checkpoint: CoreCheckpoint3d<P>,
    ik_scratch: ArticulationPredictScratch,
    pose_scratch: Vec<Transform3>,
    tau_scratch: Vec<f32>,
    drives: DriveJournal,
    support: Vec<Vec3>,
    state: ArticulatedControlState,
}

impl<P: WorldPos3> ArticulatedRagdoll3d<P> {
    /// Replace the buffer with one snapshot. Use [RollbackParticipant::capture_state]
    /// explicitly to append to a shared buffer.
    pub fn capture_state(&self, out: &mut Vec<u8>) {
        out.clear();
        <Self as RollbackParticipant<P>>::capture_state(self, out);
    }

    /// Builds a floating pelvis and parent-first revolute or spherical links at the bind pose.
    ///
    /// Uses the full central tensor in the pivot frame. The tree backend supports circular
    /// cones and tree edges only. Unequal half angles or loop joints return InvalidParameter.
    pub fn spawn(
        world: &mut World3dCore<P>,
        asset: RagdollAsset3d,
        origin: BodyPose3d<P>,
    ) -> Res<Self> {
        Self::spawn_with_options(world, asset, origin, false, &[])
    }

    /// Configure intra-tree collisions and optional armature, damping and friction per
    /// child in bone order. An empty slice selects native defaults for all child links.
    pub fn spawn_with_options(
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
    pub fn spawn_with_control(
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

        let mut checkpoint = CoreCheckpoint3d::default();
        let mut bind_p = vec![origin; bones.len()];
        asset.write_bind_poses(origin, &mut bind_p)?;
        let mut state = ArticulatedControlState::new(&bind_p, &control)?;
        let (id, links, dof_count) = world.try_core_transaction(&mut checkpoint, |world| {
            let id = world.create_articulation_at(tree, origin.p)?;
            let links = attach_colliders(world, id, bones, &bone_in_link)?;
            state.topology = articulated_topology_digest(&asset, id, &state)?;
            Ok((id, links, world.articulation_dof_count(id)?))
        })?;
        let pose_scratch = vec![Transform3::IDENTITY; bones.len()];
        let support = vec![Vec3::ZERO; bones.len()];
        Ok(Self {
            asset,
            support,
            id,
            links,
            bone_in_link,
            dof_count,
            checkpoint,
            ik_scratch: ArticulationPredictScratch::default(),
            pose_scratch,
            drives: DriveJournal::new(child_count),
            tau_scratch: vec![0.; dof_count],
            state,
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
        let validated = settings.validated(self.links.len())?;
        self.state.control.set_settings(&validated)
    }

    /// Reads the rollback-authoritative [`PhysicsControlSettings3d`] for this articulated ragdoll.
    pub fn physics_control(&self) -> PhysicsControlSettings3d {
        self.state.control().to_settings()
    }

    /// Updates the desired world-space pose and velocity for a controlled bone without allocating.
    pub fn set_world_control_target(
        &mut self,
        bone_index: usize,
        pose: BodyPose3d<P>,
        linear_vel: Vec3,
        angular_vel: Vec3,
    ) -> Res {
        self.state
            .control
            .set_world_target(bone_index, pose, linear_vel, angular_vel, true)
    }

    /// Atomically validates and updates all bone world-space control targets from a world-space
    /// animation pose slice. Any invalid pose leaves existing targets untouched.
    pub fn set_world_control_poses(&mut self, poses: &[BodyPose3d<P>]) -> Res {
        self.state.control.set_world_targets_from_poses(poses, true)
    }

    /// Applies an impact impulse to `bone_index` and relaxes stiffness across its subtree,
    /// recovering smoothly over `recovery_seconds`.
    pub fn apply_hit_reaction(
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
        let impulse = impulse.flush_subnormal();
        if impulse != Vec3::ZERO {
            world.apply_articulation_link_impulse(
                self.links[bone_index],
                com_world,
                impulse,
                Vec3::ZERO,
            )?;
        }
        self.state.set_hit_reaction(hit);
        Ok(())
    }

    /// Returns the currently active localized hit-reaction state.
    pub fn hit_reaction(&self) -> HitReactionBlend3d {
        self.state.hit_reaction()
    }

    /// Computes exact RNEA generalized gravity torques `g(q)` into `out_tau` (`len == dof_count`)
    /// with zero steady-state allocations.
    pub fn compute_gravity_torques(&mut self, world: &World3dCore<P>, out_tau: &mut [f32]) -> Res {
        world.articulation_generalized_gravity_force(self.id, world.gravity(), out_tau)
    }

    /// Computes exact RNEA generalized Coriolis & centrifugal torques `C(q, qdot) * qdot`
    /// into `out_tau` (`len == dof_count`) with zero steady-state allocations.
    pub fn compute_coriolis_torques(&mut self, world: &World3dCore<P>, out_tau: &mut [f32]) -> Res {
        world.articulation_coriolis_and_centrifugal_force(self.id, out_tau)
    }

    /// Total generalized DOFs of the underlying Featherstone tree (including 6 floating base DOFs).
    pub fn dof_count(&self) -> usize {
        self.dof_count
    }

    /// The target point is local to the bone, and the desired world orientation
    /// is that of the bone. For large worlds see [Self::solve_ik_relative_to].
    /// Solves Damped Least-Squares multibody IK on the articulated skeleton and writes the
    /// resulting parent-local bone poses into `out_local_poses` (ready for [`Self::set_active_target`]).
    pub fn solve_ik(
        &mut self,
        world: &World3dCore<P>,
        target: IkTarget3d,
        settings: IkSettings3d,
        out_local_poses: &mut [Transform3],
    ) -> Res<IkResult3d> {
        self.solve_ik_relative_to(world, P::default(), target, settings, out_local_poses)
    }

    /// As [Self::solve_ik], with target position and output root translation
    /// relative to a precise world origin. The point and orientation refer to
    /// the bone frame, independent of how the inboard pivot was authored.
    pub fn solve_ik_relative_to(
        &mut self,
        world: &World3dCore<P>,
        origin: P,
        mut target: IkTarget3d,
        settings: IkSettings3d,
        out_local_poses: &mut [Transform3],
    ) -> Res<IkResult3d> {
        check(out_local_poses.len() == self.links.len())?;
        validate_position(origin)?;
        let bone = *self
            .bone_in_link
            .get(target.link)
            .ok_or(PhysicsError::InvalidParameter)?;
        // The world recenters floating trees independently of the caller's origin.
        // A converged root-only query reads the current tree-space offset even
        // when the requested solve is allowed to move the base.
        let base_origin = world.articulation_link_pose(self.links[0])?.p;
        world.articulation_solve_ik(
            self.id,
            IkTarget3d::position(0, Vec3::ZERO, Vec3::ZERO),
            IkSettings3d {
                position_tolerance: f32::MAX,
                ..Default::default()
            },
            &mut self.ik_scratch,
            &mut self.pose_scratch,
        )?;
        let root_offset = self.pose_scratch[0].p;
        target.local_point = bone.transform_point(target.local_point);
        target.target_orientation = target
            .target_orientation
            .map(rotation)
            .transpose()?
            .map(|q| (q * bone.q.conjugate()).normalize());
        target.target_position = origin
            .add_f32(target.target_position)
            .sub_to_f32(base_origin);
        target.target_position += root_offset;
        let result = world.articulation_solve_ik(
            self.id,
            target,
            settings,
            &mut self.ik_scratch,
            &mut self.pose_scratch,
        )?;
        let bones = self.asset.bones();
        for (i, dst) in out_local_poses.iter_mut().enumerate() {
            let link_world = self.pose_scratch[i];
            let bone_world = link_world * self.bone_in_link[i];
            if let Some(parent) = bones[i].parent {
                let parent_world = self.pose_scratch[parent] * self.bone_in_link[parent];
                *dst = parent_world.inv_mul(bone_world);
            } else {
                *dst = Transform3 {
                    p: base_origin
                        .add_f32(bone_world.p - root_offset)
                        .sub_to_f32(origin),
                    q: bone_world.q,
                };
            }
        }
        Ok(result)
    }

    /// Atomically publishes dual-space `PhysicsControl` parent-space drives (scaled by
    /// [`crate::BoneControl3d`] and [`HitReactionBlend3d`]), per-bone residual RNEA gravity
    /// compensation via native feedforward torques, and [`crate::WorldSpaceControl3d`] root/chest
    /// balance impulses before a world step. Preparing the same world tick twice returns
    /// [`PhysicsError::InvalidParameter`].
    pub fn prepare_control(
        &mut self,
        world: &mut World3dCore<P>,
        local_targets: &[Transform3],
        base_gains: RagdollDrive3d,
        dt: f32,
    ) -> Res {
        self.control_transaction(world, local_targets, base_gains, dt, |_| Ok(()))
    }

    fn control_transaction(
        &mut self,
        world: &mut World3dCore<P>,
        local_targets: &[Transform3],
        base_gains: RagdollDrive3d,
        dt: f32,
        finish: impl FnOnce(&mut World3dCore<P>) -> Res,
    ) -> Res {
        timestep(dt)?;
        let tick = world.step_index();
        check(self.state.prepared_tick != Some(tick))?;
        check(local_targets.len() == self.links.len())?;
        let base_gains = base_gains.validated()?;
        transform(local_targets[0])?;

        let control = self.state.control();
        let ctrl_enabled = control.control_enabled();
        let base_gc = if ctrl_enabled {
            control.gravity_compensation()
        } else {
            0.0
        };
        let mut hit = self.state.hit_reaction();
        let hit_active = hit.is_active();
        let hit_stiff = hit.stiffness_scale();

        let bones = self.asset.bones();
        let targets = bones.iter().enumerate().skip(1).map(|(i, bone)| {
            let joint = bone.joint.ok_or(PhysicsError::InvalidParameter)?;
            let target = joint.sample(None, transform(local_targets[i])?.q, dt);
            let gains =
                controlled_gains(base_gains, &self.asset, i, control, hit).limited_by(joint.drive);
            Ok(if gains.stiffness > 0. || gains.damping > 0. {
                articulation_drive(joint, gains, target)
            } else {
                None
            })
        });
        let changes = self
            .drives
            .stage(world, self.id, &self.links[1..], targets)?;
        if changes == DriveUpdate::Journaled {
            self.drives.publish(world, self.id)?;
        }
        let result = world.try_core_transaction(&mut self.checkpoint, |world| {
            if changes == DriveUpdate::Checkpointed {
                self.drives.publish(world, self.id)?;
            }
            let gravity = world.gravity();
            let native_gc = world.articulation_gravity_compensation(self.id)?;
            let residual = |asset: &RagdollAsset3d, i: usize, bone_scale: f32| {
                let relaxation = if hit_active && asset.is_in_subtree(i, hit.bone_index) {
                    hit_stiff
                } else {
                    1.0
                };
                base_gc * bone_scale * relaxation - native_gc
            };
            let need_rnea = gravity != Vec3::ZERO
                && (1..self.links.len()).any(|i| {
                    let bone_scale = if ctrl_enabled {
                        control.bone_control(i).gravity_compensation_scale
                    } else {
                        0.0
                    };
                    let eff_scale = residual(&self.asset, i, bone_scale);
                    abs_f32(eff_scale) > 1e-6
                });

            if need_rnea {
                world.articulation_generalized_gravity_force(
                    self.id,
                    gravity,
                    &mut self.tau_scratch,
                )?;
            }

            // Apply per-link residual RNEA gravity compensation via native feedforward torques
            // without hijacking drive damping, target_vel, or max_torque caps.
            for i in 1..self.links.len() {
                let ff_tau = if need_rnea {
                    let bone_scale = if ctrl_enabled {
                        control.bone_control(i).gravity_compensation_scale
                    } else {
                        0.0
                    };
                    let eff_scale = residual(&self.asset, i, bone_scale);
                    if abs_f32(eff_scale) > 1e-6 {
                        let (off, n) = world.articulation_link_dof_range(self.links[i])?;
                        match n {
                            1 => Vec3::X * flush_subnormal_f32(self.tau_scratch[off] * eff_scale),
                            3 => Vec3::new(
                                self.tau_scratch[off] * eff_scale,
                                self.tau_scratch[off + 1] * eff_scale,
                                self.tau_scratch[off + 2] * eff_scale,
                            )
                            .flush_subnormal(),
                            _ => Vec3::ZERO,
                        }
                    } else {
                        Vec3::ZERO
                    }
                } else {
                    Vec3::ZERO
                };
                if world.articulation_joint_feedforward_torque(self.links[i])? != ff_tau {
                    world.set_articulation_joint_feedforward_torque(self.links[i], ff_tau)?;
                }
            }

            self.support.fill(Vec3::ZERO);
            if ctrl_enabled && control.world_control_count() > 0 {
                let total_mass: f32 = self.asset.mass_properties().iter().map(|m| m.mass).sum();
                let wc_count = control.world_control_count();
                for wc_idx in 0..wc_count {
                    let ctrl = control.world_control(wc_idx);
                    let idx = ctrl.bone_index;
                    let bone = self.bone_in_link[idx];
                    let endpoint = ClosedLoopEndpoint3d::ArticulationLink {
                        link: self.links[idx],
                        local_anchor: bone.p,
                        local_rot: bone.q,
                    };
                    let (target_d, target_lin, target_ang) = control.world_target(idx);
                    let target_pose = BodyPose3d::new(P::from_dvec3(target_d.p), target_d.q);
                    let relax_scale = if hit_active && self.asset.is_in_subtree(idx, hit.bone_index)
                    {
                        hit_stiff
                    } else {
                        1.0
                    };
                    self.support[idx] += ctrl.solve(
                        world,
                        endpoint,
                        target_pose,
                        target_lin,
                        target_ang,
                        total_mass,
                        relax_scale,
                        dt,
                    )?;
                }
            }
            // With no joint drives or compensation, support each free segment at
            // its COM, as for a fully dynamic pool. Feedback stays at the anchor.
            let distributed = base_gc == 0.0
                && (base_gains.max_torque == 0.0
                    || (base_gains.stiffness == 0.0 && base_gains.damping == 0.0));
            if distributed && control.world_control_count() > 0 {
                let masses = self.asset.mass_properties();
                let mass: f32 = masses.iter().map(|m| m.mass).sum();
                let support = self.support.iter().fold(Vec3::ZERO, |f, &v| f + v);
                for (force, m) in self.support.iter_mut().zip(masses) {
                    *force = support * (m.mass / mass);
                }
            }
            // Replace persistent weight support in O(1) per link without dirtying ABA/AABB/queries.
            for (i, &linear) in self.support.iter().enumerate() {
                let wrench = if linear == Vec3::ZERO {
                    baryx_3d::SpatialVec6 {
                        linear: Vec3::ZERO,
                        angular: Vec3::ZERO,
                    }
                } else {
                    let local = if distributed {
                        self.bone_in_link[i].transform_point(self.asset.mass_properties()[i].center)
                    } else {
                        self.bone_in_link[i].p
                    };
                    let arm = world.articulation_link_pose(self.links[i])?.q.rotate(local);
                    baryx_3d::SpatialVec6 {
                        linear,
                        angular: arm.cross(linear),
                    }
                };
                world.set_articulation_link_external_wrench(self.links[i], wrench)?;
            }
            if hit_active {
                hit.advance(dt);
            }
            finish(world)?;
            Ok(hit)
        });
        if result.is_err() && changes == DriveUpdate::Journaled {
            self.drives.restore(world, self.id)?;
        }
        self.state.set_hit_reaction(result?);
        self.drives.commit();
        self.state.prepared_tick = Some(tick);
        Ok(())
    }

    /// Atomically calls [`Self::prepare_control`] and advances the world by `dt`.
    /// On any error, rolls back drives, feedforward torques, world-control impulses,
    /// sleep state, and [`HitReactionBlend3d`].
    pub fn step_control(
        &mut self,
        world: &mut World3dCore<P>,
        local_targets: &[Transform3],
        base_gains: RagdollDrive3d,
        dt: f32,
    ) -> Res {
        self.control_transaction(world, local_targets, base_gains, dt, |world| world.step(dt))
    }

    /// Writes each bone's world transform, not its inboard pivot transform.
    pub fn read_world_poses(&self, world: &World3dCore<P>, out: &mut [Transform3]) -> Res {
        self.read_world_poses_relative_to(world, P::default(), out)
    }

    /// Writes world-oriented skinning transforms relative to a render origin.
    pub fn read_world_poses_relative_to(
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
    pub fn read_local_bone_poses(&self, world: &World3dCore<P>, out: &mut [Transform3]) -> Res {
        self.read_local_bone_poses_relative_to(world, P::default(), out)
    }

    /// Writes parent-local bone transforms, with only the root relative to the supplied origin.
    pub fn read_local_bone_poses_relative_to(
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
    pub fn set_active_target(
        &self,
        world: &mut World3dCore<P>,
        local_poses: &[Transform3],
        gains: RagdollDrive3d,
    ) -> Res {
        self.set_targets(world, None, local_poses, 1., gains)
    }

    /// Set native orientation and parent-frame velocity targets from consecutive samples.
    pub fn set_active_target_with_velocity(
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

    fn set_targets(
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
                Ok(articulation_drive(
                    joint,
                    gains.limited_by(joint.drive),
                    target,
                ))
            });
        world.set_articulation_targets(self.id, targets)
    }

    /// Disables all motors while retaining joint limits and collision shapes.
    pub fn clear_active_target(&self, world: &mut World3dCore<P>) -> Res {
        world.set_articulation_targets(
            self.id,
            core::iter::repeat_n(Ok(None), self.links.len() - 1),
        )
    }

    /// Retires this tree and its colliders. Do not call while replaying its topology.
    pub fn destroy(self, world: &mut World3dCore<P>) -> Res {
        world.destroy_articulation(self.id)
    }

    fn pose(&self, world: &World3dCore<P>, index: usize) -> Res<BodyPose3d<P>> {
        let link = world.articulation_link_pose(self.links[index])?;
        Ok(compose(link, self.bone_in_link[index]))
    }
}

impl<P: WorldPos3> RollbackParticipant<P> for ArticulatedRagdoll3d<P> {
    fn capture_state(&self, out: &mut Vec<u8>) {
        self.state.capture_tier1(out);
    }

    fn validate_state(&self, bytes: &[u8]) -> Result<(), PhysicsError> {
        self.state.validate(bytes)
    }
    fn restore_state(&mut self, bytes: &[u8]) -> Res {
        self.state.restore(bytes)
    }
    fn shift_origin(&mut self, delta: P) -> Result<(), PhysicsError> {
        self.state.on_shift_origin_3d(delta.to_dvec3())
    }

    fn encode_deterministic(&self, hasher: &mut CanonicalHasher) {
        self.state.encode_deterministic(hasher);
    }
}

fn articulated_topology_digest(
    asset: &RagdollAsset3d,
    id: ArticulationId,
    state: &ArticulatedControlState,
) -> Res<[u8; 32]> {
    let mut hash = CanonicalHasher::new("baryx.ragdoll.articulated.v1");
    hash.push_u64(id.raw());
    state.control.hash_initial_targets(&mut hash);
    crate::pool::hash_asset(&mut hash, asset)?;
    crate::pool::hash_priorities(&mut hash, asset);
    Ok(hash.finalize())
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

// The world checkpoint shares the tree's immutable link array. Publishing
// motors into shared links detaches the entire array, even for identical
// targets. Journal only the motor inputs when waking is already a no-op.
#[derive(PartialEq, Eq)]
enum DriveUpdate {
    Unchanged,
    Journaled,
    Checkpointed,
}

struct DriveJournal {
    previous: Vec<Option<Drive>>,
    next: Vec<Option<Drive>>,
}

impl DriveJournal {
    fn new(n: usize) -> Self {
        Self {
            previous: vec![None; n],
            next: vec![None; n],
        }
    }

    // Match the world's normalization before comparing. Keep the original
    // inputs for rollback as normalizing a unit quaternion twice can change bits.
    fn normalized(mut d: Drive) -> Drive {
        d.target_orientation = d
            .target_orientation
            .map(|q| q.normalize().canonical_hemisphere());
        d.target_pos = d.target_pos.flush_subnormal();
        d.target_vel = d.target_vel.flush_subnormal();
        d
    }

    fn stage<P: WorldPos3>(
        &mut self,
        world: &World3dCore<P>,
        id: ArticulationId,
        links: &[ArticulationLinkId],
        targets: impl Iterator<Item = Res<Option<Drive>>>,
    ) -> Res<DriveUpdate> {
        let mut changed = false;
        let mut reversible = true;
        let mut loaded = false;
        for (i, (&link, target)) in links.iter().zip(targets).enumerate() {
            let live = world.articulation_joint_drive(link)?;
            self.next[i] = target?;
            changed |= self.next[i].map(Self::normalized) != live;
            if self.previous[i].map(Self::normalized) != live {
                self.previous[i] = live;
                reversible &= live.map(Self::normalized) == live;
            }
            // Setting nonzero feedforward wakes the tree and can_sleep rejects
            // it on every tick. Otherwise the hidden sleep timer may be nonzero
            // even on an awake tree and must be protected by the checkpoint.
            if !loaded {
                loaded = world.articulation_joint_feedforward_torque(link)? != Vec3::ZERO;
            }
        }
        Ok(if !changed {
            DriveUpdate::Unchanged
        } else if loaded && reversible && world.is_articulation_sleeping(id) == Some(false) {
            DriveUpdate::Journaled
        } else {
            DriveUpdate::Checkpointed
        })
    }

    fn publish<P: WorldPos3>(&self, world: &mut World3dCore<P>, id: ArticulationId) -> Res {
        world.set_articulation_targets(id, self.next.iter().copied().map(Ok))
    }
    fn restore<P: WorldPos3>(&self, world: &mut World3dCore<P>, id: ArticulationId) -> Res {
        world.set_articulation_targets(id, self.previous.iter().copied().map(Ok))
    }
    fn commit(&mut self) {
        core::mem::swap(&mut self.previous, &mut self.next);
    }
}

#[cfg(test)]
mod tests;
