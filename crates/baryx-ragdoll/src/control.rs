//! Dual-space `PhysicsControl` descriptors, hit-reaction blending, and closed-loop attachments.

use alloc::vec::Vec;
#[cfg(feature = "articulation")]
use baryx_3d::ArticulationLinkId;
use baryx_3d::{
    BodyId, BodyPose3d, JointDesc3d, JointFrame3d, JointId, PhysicsError, Quat, Vec3, World3dCore,
    WorldPos3,
};
use baryx_foundation::math::{clamp_f32, flush_subnormal_f32, max_f32};

use crate::RagdollJointLimits3d;
use crate::math::{Res, check, finite, rotation, rotvec, timestep};

/// World-space PD drive targeting a bone's world position and orientation.
///
/// Apply to root/pelvis or chest bones to keep an active ragdoll balanced upright
/// without writing hand-rolled host PID loops.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct WorldSpaceControl3d {
    /// Bone index controlled in world space (typically `0` for pelvis or `2` for chest).
    pub bone_index: usize,
    /// Per-axis world linear spring stiffness in N/m (`>= 0.0`).
    pub linear_stiffness: Vec3,
    /// Per-axis world linear viscous damping in N s/m (`>= 0.0`).
    pub linear_damping: Vec3,
    /// Maximum world-space linear force in N (`0.0` disables linear force).
    pub max_force: f32,
    /// World-space angular spring stiffness in N m/rad (`>= 0.0`).
    pub angular_stiffness: f32,
    /// World-space angular viscous damping in N m s/rad (`>= 0.0`).
    pub angular_damping: f32,
    /// Maximum world-space angular torque in N m (`0.0` disables angular torque).
    pub max_torque: f32,
    /// Fraction in `0.0..=1.0` of total skeleton weight supported against world gravity.
    pub gravity_support: f32,
}

impl Default for WorldSpaceControl3d {
    fn default() -> Self {
        Self::upright_pelvis()
    }
}

impl WorldSpaceControl3d {
    /// Default upright humanoid pelvis balance controller.
    pub const fn upright_pelvis() -> Self {
        Self {
            bone_index: 0,
            linear_stiffness: Vec3::new(1800.0, 2600.0, 1800.0),
            linear_damping: Vec3::new(160.0, 220.0, 160.0),
            max_force: 4000.0,
            angular_stiffness: 900.0,
            angular_damping: 70.0,
            max_torque: 1200.0,
            gravity_support: 0.0,
        }
    }

    pub(crate) fn validated(mut self, bone_count: usize) -> Res<Self> {
        check(self.bone_index < bone_count)?;
        finite(
            self.linear_stiffness.is_finite()
                && self.linear_damping.is_finite()
                && self.max_force.is_finite()
                && self.angular_stiffness.is_finite()
                && self.angular_damping.is_finite()
                && self.max_torque.is_finite()
                && self.gravity_support.is_finite(),
        )?;
        check(
            self.linear_stiffness.x >= 0.0
                && self.linear_stiffness.y >= 0.0
                && self.linear_stiffness.z >= 0.0
                && self.linear_damping.x >= 0.0
                && self.linear_damping.y >= 0.0
                && self.linear_damping.z >= 0.0
                && self.max_force >= 0.0
                && self.angular_stiffness >= 0.0
                && self.angular_damping >= 0.0
                && self.max_torque >= 0.0
                && (0.0..=1.0).contains(&self.gravity_support),
        )?;
        self.linear_stiffness = self.linear_stiffness.flush_subnormal();
        self.linear_damping = self.linear_damping.flush_subnormal();
        self.max_force = flush_subnormal_f32(self.max_force);
        self.angular_stiffness = flush_subnormal_f32(self.angular_stiffness);
        self.angular_damping = flush_subnormal_f32(self.angular_damping);
        self.max_torque = flush_subnormal_f32(self.max_torque);
        self.gravity_support = flush_subnormal_f32(self.gravity_support);
        Ok(self)
    }

    /// Evaluates clamped `(world_force, world_torque)` driving `(current_pos, current_rot)`
    /// toward `(target_pos, target_rot)` with optional gravity support.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn evaluate<P: WorldPos3>(
        self,
        current_pose: BodyPose3d<P>,
        current_lin_vel: Vec3,
        current_ang_vel: Vec3,
        target_pose: BodyPose3d<P>,
        target_lin_vel: Vec3,
        target_ang_vel: Vec3,
        gravity: Vec3,
        total_mass: f32,
        relax_scale: f32,
    ) -> (Vec3, Vec3) {
        let pos_err = target_pose.p.sub_to_f32(current_pose.p);
        let vel_err = target_lin_vel - current_lin_vel;
        let damp_scale = max_f32(0.25, relax_scale);
        let mut force = Vec3::new(
            pos_err.x * self.linear_stiffness.x * relax_scale
                + vel_err.x * self.linear_damping.x * damp_scale,
            pos_err.y * self.linear_stiffness.y * relax_scale
                + vel_err.y * self.linear_damping.y * damp_scale,
            pos_err.z * self.linear_stiffness.z * relax_scale
                + vel_err.z * self.linear_damping.z * damp_scale,
        );
        if self.gravity_support > 0.0 {
            force -= gravity * (total_mass * self.gravity_support);
        }
        force = clamp_vec3_len(force, self.max_force);

        let rot_err = rotvec(target_pose.q * current_pose.q.conjugate());
        let ang_err = target_ang_vel - current_ang_vel;
        let torque = clamp_vec3_len(
            rot_err * (self.angular_stiffness * relax_scale)
                + ang_err * (self.angular_damping * damp_scale),
            self.max_torque,
        );
        (force.flush_subnormal(), torque.flush_subnormal())
    }
}

/// Per-bone parent-space drive scaling and gravity-compensation multiplier.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct BoneControl3d {
    /// Multiplier applied to parent-space spring stiffness (`>= 0.0`).
    pub stiffness_scale: f32,
    /// Multiplier applied to parent-space viscous damping (`>= 0.0`).
    pub damping_scale: f32,
    /// Multiplier applied to parent-space max torque budget (`>= 0.0`).
    pub max_torque_scale: f32,
    /// Per-bone gravity-compensation weight in `0.0..=1.0`.
    pub gravity_compensation_scale: f32,
}

impl Default for BoneControl3d {
    fn default() -> Self {
        Self {
            stiffness_scale: 1.0,
            damping_scale: 1.0,
            max_torque_scale: 1.0,
            gravity_compensation_scale: 1.0,
        }
    }
}

impl BoneControl3d {
    pub(crate) fn validated(mut self) -> Res<Self> {
        let values = [
            self.stiffness_scale,
            self.damping_scale,
            self.max_torque_scale,
            self.gravity_compensation_scale,
        ];
        finite(values.into_iter().all(f32::is_finite))?;
        check(
            self.stiffness_scale >= 0.0
                && self.damping_scale >= 0.0
                && self.max_torque_scale >= 0.0
                && (0.0..=1.0).contains(&self.gravity_compensation_scale),
        )?;
        self.stiffness_scale = flush_subnormal_f32(self.stiffness_scale);
        self.damping_scale = flush_subnormal_f32(self.damping_scale);
        self.max_torque_scale = flush_subnormal_f32(self.max_torque_scale);
        self.gravity_compensation_scale = flush_subnormal_f32(self.gravity_compensation_scale);
        Ok(self)
    }
}

/// Active localized hit-reaction relaxation state on a struck bone subtree.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct HitReactionBlend3d {
    /// Root bone index of the struck subtree.
    pub bone_index: usize,
    /// Peak relaxation strength in `0.0..=1.0` (`1.0` relaxes stiffness completely on hit).
    pub relax_strength: f32,
    /// Total recovery duration in seconds.
    pub recovery_seconds: f32,
    /// Remaining recovery duration in seconds (`0.0` = inactive / fully recovered).
    pub remaining_seconds: f32,
}

impl Default for HitReactionBlend3d {
    fn default() -> Self {
        Self {
            bone_index: 0,
            relax_strength: 0.0,
            recovery_seconds: 0.0,
            remaining_seconds: 0.0,
        }
    }
}

impl HitReactionBlend3d {
    /// Returns `true` while a localized hit-reaction relaxation is active.
    pub const fn is_active(self) -> bool {
        self.remaining_seconds > 0.0 && self.recovery_seconds > 0.0
    }

    /// Current smoothstep blend factor in `0.0..=1.0` (`1.0` at impact, `0.0` when recovered).
    pub fn blend_factor(self) -> f32 {
        if !self.is_active() {
            return 0.0;
        }
        let t = clamp_f32(self.remaining_seconds / self.recovery_seconds, 0.0, 1.0);
        flush_subnormal_f32(t * t * (3.0 - 2.0 * t))
    }

    /// Stiffness multiplier in `0.0..=1.0` for a bone in the struck subtree.
    pub fn stiffness_scale(self) -> f32 {
        clamp_f32(1.0 - self.relax_strength * self.blend_factor(), 0.0, 1.0)
    }

    /// Damping multiplier in `0.2..=1.0` for a bone in the struck subtree.
    pub fn damping_scale(self) -> f32 {
        clamp_f32(
            1.0 - 0.5 * self.relax_strength * self.blend_factor(),
            0.2,
            1.0,
        )
    }

    /// Advances the hit-reaction recovery timer by `dt` seconds.
    pub fn advance(&mut self, dt: f32) {
        if self.remaining_seconds > 0.0 {
            self.remaining_seconds = max_f32(0.0, self.remaining_seconds - dt);
            if self.remaining_seconds == 0.0 {
                *self = Self::default();
            }
        }
    }

    pub(crate) fn new_active(
        bone_index: usize,
        bone_count: usize,
        relax_strength: f32,
        recovery_seconds: f32,
    ) -> Res<Self> {
        check(bone_index < bone_count)?;
        finite(relax_strength.is_finite() && recovery_seconds.is_finite())?;
        check((0.0..=1.0).contains(&relax_strength) && recovery_seconds > 0.0)?;
        let recovery_seconds = flush_subnormal_f32(recovery_seconds);
        check(recovery_seconds > 0.0)?;
        Ok(Self {
            bone_index,
            relax_strength: flush_subnormal_f32(relax_strength),
            recovery_seconds,
            remaining_seconds: recovery_seconds,
        })
    }
}

/// Dual-space physics control settings combining world-space balance, parent-space PD scaling,
/// inverse-dynamics gravity compensation, and hit-reaction blending.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct PhysicsControlSettings3d {
    /// Enables or disables dual-space physics control evaluation.
    pub enabled: bool,
    /// Global inverse-dynamics gravity compensation factor in `0.0..=1.0`.
    pub gravity_compensation: f32,
    /// World-space balance / tracking controllers (typically root/pelvis and/or chest).
    pub world_controls: Vec<WorldSpaceControl3d>,
    /// Optional per-bone parent-space overrides (empty = default `BoneControl3d::default()`).
    pub bone_controls: Vec<BoneControl3d>,
}

impl PhysicsControlSettings3d {
    pub(crate) fn validated(mut self, bone_count: usize) -> Res<Self> {
        finite(self.gravity_compensation.is_finite())?;
        check((0.0..=1.0).contains(&self.gravity_compensation))?;
        self.gravity_compensation = flush_subnormal_f32(self.gravity_compensation);
        for ctrl in &mut self.world_controls {
            *ctrl = ctrl.validated(bone_count)?;
        }
        check(self.bone_controls.is_empty() || self.bone_controls.len() == bone_count)?;
        for ctrl in &mut self.bone_controls {
            *ctrl = ctrl.validated()?;
        }
        Ok(self)
    }

    /// Returns the parent-space bone control multiplier for `bone_index`.
    pub fn bone_control(&self, bone_index: usize) -> BoneControl3d {
        self.bone_controls
            .get(bone_index)
            .copied()
            .unwrap_or_default()
    }
}

/// Endpoint of a closed-loop kinematic attachment spanning articulation links and/or rigid bodies.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum ClosedLoopEndpoint3d {
    /// A link belonging to a Featherstone articulation tree.
    #[cfg(feature = "articulation")]
    ArticulationLink {
        /// Target link handle.
        link: ArticulationLinkId,
        /// Attachment point in the link's local inboard frame.
        local_anchor: Vec3,
        /// Attachment orientation in the link's local inboard frame.
        local_rot: Quat,
    },
    /// A maximal-coordinate rigid body.
    RigidBody {
        /// Target rigid body handle.
        body: BodyId,
        /// Attachment point in the body's local frame.
        local_anchor: Vec3,
        /// Attachment orientation in the body's local frame.
        local_rot: Quat,
    },
}

impl ClosedLoopEndpoint3d {
    fn validated(self) -> Res<Self> {
        match self {
            #[cfg(feature = "articulation")]
            Self::ArticulationLink {
                link,
                local_anchor,
                local_rot,
            } => {
                finite(local_anchor.is_finite())?;
                Ok(Self::ArticulationLink {
                    link,
                    local_anchor: local_anchor.flush_subnormal(),
                    local_rot: rotation(local_rot)?,
                })
            }
            Self::RigidBody {
                body,
                local_anchor,
                local_rot,
            } => {
                finite(local_anchor.is_finite())?;
                Ok(Self::RigidBody {
                    body,
                    local_anchor: local_anchor.flush_subnormal(),
                    local_rot: rotation(local_rot)?,
                })
            }
        }
    }

    fn world_state<P: WorldPos3>(self, world: &World3dCore<P>) -> Res<(BodyPose3d<P>, Vec3, Vec3)> {
        match self {
            #[cfg(feature = "articulation")]
            Self::ArticulationLink {
                link,
                local_anchor,
                local_rot,
            } => {
                let pose = world.articulation_link_pose(link)?;
                let vel = world.articulation_link_velocity(link)?;
                let arm = pose.q.rotate(local_anchor);
                let anchor_pos = pose.p.add_f32(arm);
                let anchor_rot = (pose.q * local_rot).normalize().canonical_hemisphere();
                let anchor_vel = vel.linear + vel.angular.cross(arm);
                Ok((
                    BodyPose3d::new(anchor_pos, anchor_rot),
                    anchor_vel,
                    vel.angular,
                ))
            }
            Self::RigidBody {
                body,
                local_anchor,
                local_rot,
            } => {
                let pose = world
                    .body_transform(body)
                    .ok_or(PhysicsError::InvalidHandle)?;
                let (_, ang_vel) = world
                    .body_velocity(body)
                    .ok_or(PhysicsError::InvalidHandle)?;
                let arm = pose.q.rotate(local_anchor);
                let anchor_pos = pose.p.add_f32(arm);
                let anchor_rot = (pose.q * local_rot).normalize().canonical_hemisphere();
                let anchor_vel = world
                    .velocity_at_point(body, anchor_pos)
                    .ok_or(PhysicsError::InvalidHandle)?;
                Ok((BodyPose3d::new(anchor_pos, anchor_rot), anchor_vel, ang_vel))
            }
        }
    }

    fn inv_mass_along<P: WorldPos3>(
        &self,
        world: &World3dCore<P>,
        anchor_pos: P,
        axis: Vec3,
    ) -> f32 {
        match *self {
            #[cfg(feature = "articulation")]
            Self::ArticulationLink { .. } => 1.0,
            Self::RigidBody { body, .. } => world
                .inverse_mass_at_point(body, anchor_pos, axis)
                .unwrap_or(0.0),
        }
    }

    fn apply_impulse<P: WorldPos3>(
        self,
        world: &mut World3dCore<P>,
        anchor_pos: P,
        linear: Vec3,
        angular: Vec3,
    ) -> Res {
        match self {
            #[cfg(feature = "articulation")]
            Self::ArticulationLink { link, .. } => {
                world.apply_articulation_link_impulse(link, anchor_pos, linear, angular)
            }
            Self::RigidBody { body, .. } => {
                if linear != Vec3::ZERO {
                    world.apply_impulse_at_point(body, linear, anchor_pos)?;
                }
                if angular != Vec3::ZERO {
                    world.apply_angular_impulse(body, angular)?;
                }
                Ok(())
            }
        }
    }
}

/// Ergonomic closed-loop attachment connecting two articulation links or an articulation link
/// and a rigid body (for parallel four-bar linkages or two-handed weapon grips).
///
/// Zero steady-state heap allocations and `f64-world` precision safe.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ClosedLoopJoint3d {
    /// First loop endpoint.
    pub end_a: ClosedLoopEndpoint3d,
    /// Second loop endpoint.
    pub end_b: ClosedLoopEndpoint3d,
    /// Positional Baumgarte stiffness in N/m.
    pub linear_stiffness: f32,
    /// Positional viscous damping in N s/m.
    pub linear_damping: f32,
    /// Maximum linear corrective force in N.
    pub max_force: f32,
    /// Optional angular weld stiffness in N m/rad (`0.0` = spherical/ball loop).
    pub angular_stiffness: f32,
    /// Optional angular weld damping in N m s/rad.
    pub angular_damping: f32,
    /// Maximum angular corrective torque in N m (`0.0` = spherical/ball loop).
    pub max_torque: f32,
}

impl ClosedLoopJoint3d {
    /// Creates a spherical (ball-and-socket) closed-loop attachment between two endpoints.
    pub fn spherical(
        end_a: ClosedLoopEndpoint3d,
        end_b: ClosedLoopEndpoint3d,
        linear_stiffness: f32,
        linear_damping: f32,
        max_force: f32,
    ) -> Res<Self> {
        Self::new(
            end_a,
            end_b,
            linear_stiffness,
            linear_damping,
            max_force,
            0.0,
            0.0,
            0.0,
        )
    }

    /// Creates a rigid (position + orientation) closed-loop attachment between two endpoints.
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        end_a: ClosedLoopEndpoint3d,
        end_b: ClosedLoopEndpoint3d,
        linear_stiffness: f32,
        linear_damping: f32,
        max_force: f32,
        angular_stiffness: f32,
        angular_damping: f32,
        max_torque: f32,
    ) -> Res<Self> {
        let end_a = end_a.validated()?;
        let end_b = end_b.validated()?;
        let values = [
            linear_stiffness,
            linear_damping,
            max_force,
            angular_stiffness,
            angular_damping,
            max_torque,
        ];
        finite(values.into_iter().all(f32::is_finite))?;
        check(values.into_iter().all(|v| v >= 0.0))?;
        Ok(Self {
            end_a,
            end_b,
            linear_stiffness: flush_subnormal_f32(linear_stiffness),
            linear_damping: flush_subnormal_f32(linear_damping),
            max_force: flush_subnormal_f32(max_force),
            angular_stiffness: flush_subnormal_f32(angular_stiffness),
            angular_damping: flush_subnormal_f32(angular_damping),
            max_torque: flush_subnormal_f32(max_torque),
        })
    }

    /// Computes and applies unconditionally stable ERP/CFM loop-closure impulses for one
    /// timestep `dt`. Returns the current anchor separation in metres.
    pub fn solve<P: WorldPos3>(&self, world: &mut World3dCore<P>, dt: f32) -> Res<f32> {
        timestep(dt)?;
        let (pose_a, vel_a, ang_a) = self.end_a.world_state(world)?;
        let (pose_b, vel_b, ang_b) = self.end_b.world_state(world)?;
        let err_p = pose_b.p.sub_to_f32(pose_a.p);
        let rel_v = vel_b - vel_a;
        let lin_imp =
            if self.max_force > 0.0 && (self.linear_stiffness > 0.0 || self.linear_damping > 0.0) {
                let k = self.linear_stiffness;
                let c = self.linear_damping;
                let denom_kc = c + dt * k;
                let cfm = 1.0 / (dt * denom_kc);
                let bias_rate = k / denom_kc;
                let axes = [Vec3::X, Vec3::Y, Vec3::Z];
                let mut imp = Vec3::ZERO;
                for axis in axes {
                    let inv_m = self.end_a.inv_mass_along(world, pose_a.p, axis)
                        + self.end_b.inv_mass_along(world, pose_b.p, axis);
                    let v_err = rel_v.dot(axis) + bias_rate * err_p.dot(axis);
                    let j = v_err / (inv_m + cfm);
                    imp += axis * j;
                }
                clamp_vec3_len(imp, self.max_force * dt).flush_subnormal()
            } else {
                Vec3::ZERO
            };
        let ang_imp = if self.max_torque > 0.0
            && (self.angular_stiffness > 0.0 || self.angular_damping > 0.0)
        {
            let err_q = rotvec(pose_b.q * pose_a.q.conjugate());
            let rel_w = ang_b - ang_a;
            let k = self.angular_stiffness;
            let c = self.angular_damping;
            let denom_kc = c + dt * k;
            let cfm = 1.0 / (dt * denom_kc);
            let bias_rate = k / denom_kc;
            let w_err = rel_w + err_q * bias_rate;
            let imp = w_err * (1.0 / (2.0 + cfm));
            clamp_vec3_len(imp, self.max_torque * dt).flush_subnormal()
        } else {
            Vec3::ZERO
        };
        if lin_imp != Vec3::ZERO || ang_imp != Vec3::ZERO {
            self.end_a
                .apply_impulse(world, pose_a.p, lin_imp, ang_imp)?;
            self.end_b
                .apply_impulse(world, pose_b.p, -lin_imp, -ang_imp)?;
        }
        Ok(err_p.length())
    }
}

/// Creates a native rigid closed-loop swing-twist joint between two bodies (for example,
/// binding both hands of a pooled ragdoll to a two-handed weapon or closing a four-bar linkage).
pub fn attach_closed_loop_joint<P: WorldPos3>(
    world: &mut World3dCore<P>,
    body_a: BodyId,
    body_b: BodyId,
    frame: JointFrame3d,
    limits: RagdollJointLimits3d,
) -> Res<JointId> {
    let mut desc = JointDesc3d::swing_twist(body_a, body_b, frame, limits.settings());
    desc.extra_solver_iterations = 4;
    world.create_joint(desc)
}

pub(crate) fn clamp_vec3_len(v: Vec3, max_len: f32) -> Vec3 {
    if max_len <= 0.0 {
        return Vec3::ZERO;
    }
    let len_sq = v.length_squared();
    if len_sq > max_len * max_len {
        v.normalize_or_zero() * max_len
    } else {
        v
    }
}
