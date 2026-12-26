//! Dual-space `PhysicsControl` descriptors, hit-reaction blending, and closed-loop attachments.

use alloc::vec::Vec;
#[cfg(feature = "articulation")]
use baryx_3d::ArticulationLinkId;
use baryx_3d::{
    BodyId, BodyPose3d, BodyType, JointDesc3d, JointFrame3d, JointId, PhysicsError, Quat, Vec3,
    World3dCore, WorldPos3,
};
use baryx_foundation::math::{clamp_f32, flush_subnormal_f32, max_f32, max_f64, sqrt_f64};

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
    /// Per-axis target-frame linear spring stiffness in N/m (`>= 0.0`).
    pub linear_stiffness: Vec3,
    /// Per-axis target-frame linear viscous damping in N s/m (`>= 0.0`).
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
            gravity_support: 1.0,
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

    /// Solve at the bone origin. Project both the errors and the full spatial
    /// inverse mass into the target frame, retaining translation/rotation coupling.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn solve<P: WorldPos3>(
        self,
        world: &mut World3dCore<P>,
        endpoint: ClosedLoopEndpoint3d,
        target: BodyPose3d<P>,
        target_v: Vec3,
        target_w: Vec3,
        total_mass: f32,
        relax: f32,
        dt: f32,
    ) -> Res<Vec3> {
        let (pose, v, w, dynamic) = endpoint.world_state(world)?;
        let support = -world.gravity() * (total_mass * self.gravity_support * dt);
        let err = [
            target.p.sub_to_f32(pose.p),
            rotvec(target.q * pose.q.conjugate()),
        ];
        let speed = [target_v - v, target_w - w];
        if err == [Vec3::ZERO; 2] && speed == [Vec3::ZERO; 2] && support == Vec3::ZERO {
            return Ok(Vec3::ZERO);
        }
        let lin_active = self.max_force > 0.0
            && (self.linear_stiffness != Vec3::ZERO || self.linear_damping != Vec3::ZERO);
        let ang_active =
            self.max_torque > 0.0 && (self.angular_stiffness > 0.0 || self.angular_damping > 0.0);
        let response = endpoint.spatial_response(world, pose.p, dynamic, lin_active, ang_active)?;
        let basis = [Vec3::X, Vec3::Y, Vec3::Z].map(|axis| target.q.rotate(axis));
        let k = [
            self.linear_stiffness.x,
            self.linear_stiffness.y,
            self.linear_stiffness.z,
            self.angular_stiffness,
            self.angular_stiffness,
            self.angular_stiffness,
        ];
        let c = [
            self.linear_damping.x,
            self.linear_damping.y,
            self.linear_damping.z,
            self.angular_damping,
            self.angular_damping,
            self.angular_damping,
        ];
        let limits = [self.max_force, self.max_torque];
        let h = dt as f64;
        let mut a = [[0.0; 6]; 6];
        let mut rhs = [0.0; 6];
        let mut enabled = [false; 6];
        for i in 0..6 {
            let block = i / 3;
            let axis = basis[i % 3];
            let stiffness = k[i] as f64 * relax as f64;
            let s = c[i] as f64 * max_f32(0.25, relax) as f64 + h * stiffness;
            if limits[block] == 0.0 || s == 0.0 {
                // Eliminate disabled rows, including their off-diagonal terms.
                a[i][i] = 1.0;
                continue;
            }
            enabled[i] = true;
            rhs[i] = axis.dot(speed[block]) as f64 + stiffness / s * axis.dot(err[block]) as f64;
            for j in 0..=i {
                if !enabled[j] {
                    continue;
                }
                let other = basis[j % 3];
                let mut value = 0.0;
                for (u, x) in [axis.x, axis.y, axis.z].into_iter().enumerate() {
                    for (v, y) in [other.x, other.y, other.z].into_iter().enumerate() {
                        value += x as f64 * response[3 * block + u][3 * (j / 3) + v] * y as f64;
                    }
                }
                a[i][j] = value;
                a[j][i] = value;
            }
            a[i][i] += 1.0 / (h * s);
        }
        let p = solve_spd(a, rhs).ok_or(PhysicsError::InvalidParameter)?;
        let impulse = |i: usize| {
            target
                .q
                .rotate(Vec3::new(p[i] as f32, p[i + 1] as f32, p[i + 2] as f32))
        };
        // Reserve the weight budget first. Apply this part as a sustained load
        // over the same substeps as gravity, avoiding a split-impulse drift.
        let support = clamp_vec3_len(support, self.max_force * dt);
        let lin =
            (clamp_vec3_len(impulse(0) + support, self.max_force * dt) - support).flush_subnormal();
        let ang = clamp_vec3_len(impulse(3), self.max_torque * dt).flush_subnormal();
        endpoint.apply_impulse(world, pose.p, lin, ang, dynamic)?;
        Ok((support * (1.0 / dt)).flush_subnormal())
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

    fn world_state<P: WorldPos3>(
        self,
        world: &World3dCore<P>,
    ) -> Res<(BodyPose3d<P>, Vec3, Vec3, bool)> {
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
                crate::math::validate_position(anchor_pos)?;
                let anchor_rot = (pose.q * local_rot).normalize().canonical_hemisphere();
                let anchor_vel = vel.linear + vel.angular.cross(arm);
                finite(anchor_vel.is_finite() && vel.angular.is_finite())?;
                Ok((
                    BodyPose3d::new(anchor_pos, anchor_rot),
                    anchor_vel,
                    vel.angular,
                    true,
                ))
            }
            Self::RigidBody {
                body,
                local_anchor,
                local_rot,
            } => {
                let ty = world.body_type(body).ok_or(PhysicsError::InvalidHandle)?;
                let enabled = world
                    .is_body_enabled(body)
                    .ok_or(PhysicsError::InvalidHandle)?;
                check(enabled)?;
                let pose = world
                    .body_transform(body)
                    .ok_or(PhysicsError::InvalidHandle)?;
                let (_, ang_vel) = world
                    .body_velocity(body)
                    .ok_or(PhysicsError::InvalidHandle)?;
                let arm = pose.q.rotate(local_anchor);
                let anchor_pos = pose.p.add_f32(arm);
                crate::math::validate_position(anchor_pos)?;
                let anchor_rot = (pose.q * local_rot).normalize().canonical_hemisphere();
                let anchor_vel = world
                    .velocity_at_point(body, anchor_pos)
                    .ok_or(PhysicsError::InvalidHandle)?;
                finite(anchor_vel.is_finite() && ang_vel.is_finite())?;
                Ok((
                    BodyPose3d::new(anchor_pos, anchor_rot),
                    anchor_vel,
                    ang_vel,
                    ty == BodyType::Dynamic,
                ))
            }
        }
    }

    fn spatial_response<P: WorldPos3>(
        self,
        world: &mut World3dCore<P>,
        anchor_pos: P,
        is_dynamic: bool,
        need_lin: bool,
        need_ang: bool,
    ) -> Res<[[f64; 6]; 6]> {
        if !is_dynamic || (!need_lin && !need_ang) {
            return Ok([[0.0; 6]; 6]);
        }
        match self {
            #[cfg(feature = "articulation")]
            Self::ArticulationLink { link, .. } => {
                world.articulation_link_spatial_response(link, anchor_pos)
            }
            Self::RigidBody { body, .. } => {
                rigid_body_spatial_response(world, body, anchor_pos, need_lin, need_ang)
            }
        }
    }

    fn apply_impulse<P: WorldPos3>(
        self,
        world: &mut World3dCore<P>,
        anchor_pos: P,
        linear: Vec3,
        angular: Vec3,
        is_dynamic: bool,
    ) -> Res {
        if !is_dynamic || (linear == Vec3::ZERO && angular == Vec3::ZERO) {
            return Ok(());
        }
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

// Reconstructs the requested blocks of the exact 6x6 rigid-body Delassus matrix at `anchor_pos`
// `[m⁻¹ + [r]×ᵀ I⁻¹ [r]×, -[r]× I⁻¹; I⁻¹ [r]×, I⁻¹]` from `try_inverse_mass_at_point`
// via polarization and centered spatial differences, zero heap allocations.
// For linear-only (spherical) loops, skips all 22 angular/cross-coupling probes (6 probes vs 28).
fn rigid_body_spatial_response<P: WorldPos3>(
    world: &World3dCore<P>,
    body: BodyId,
    p: P,
    need_lin: bool,
    need_ang: bool,
) -> Res<[[f64; 6]; 6]> {
    const INV_SQRT2: f32 = core::f32::consts::FRAC_1_SQRT_2;
    let eval =
        |pt: P, n: Vec3| -> Res<f64> { Ok(world.try_inverse_mass_at_point(body, pt, n)? as f64) };
    let mut k = [[0.0f64; 6]; 6];

    let f_x = eval(p, Vec3::X)?;
    let f_y = eval(p, Vec3::Y)?;
    let f_z = eval(p, Vec3::Z)?;
    let (f_xy, f_yz) = if need_lin {
        // Linear 3x3 block K_ll = m⁻¹ + [r]×ᵀ I⁻¹ [r]×
        let f_xy = eval(p, Vec3::new(INV_SQRT2, INV_SQRT2, 0.0))?;
        let f_xz = eval(p, Vec3::new(INV_SQRT2, 0.0, INV_SQRT2))?;
        let f_yz = eval(p, Vec3::new(0.0, INV_SQRT2, INV_SQRT2))?;
        k[0][0] = f_x;
        k[1][1] = f_y;
        k[2][2] = f_z;
        let k_xy = f_xy - 0.5 * (f_x + f_y);
        let k_xz = f_xz - 0.5 * (f_x + f_z);
        let k_yz = f_yz - 0.5 * (f_y + f_z);
        k[0][1] = k_xy;
        k[1][0] = k_xy;
        k[0][2] = k_xz;
        k[2][0] = k_xz;
        k[1][2] = k_yz;
        k[2][1] = k_yz;
        (f_xy, f_yz)
    } else {
        (0.0, 0.0)
    };
    if !need_ang {
        return Ok(k);
    }

    // Centered differences around `p` recover exact world inverse inertia `K_aa = I_w⁻¹`
    // and cross-coupling `K_la = -[r]× I_w⁻¹` (`d × n` picks the torque direction):
    //   0.5 * (f(p+d, n) + f(p-d, n)) - f(p, n) = (d × n)ᵀ I_w⁻¹ (d × n)
    //   0.25 * (f(p+d, n) - f(p-d, n))          = nᵀ K_la (d × n)
    let diff_pair = |d: Vec3, n: Vec3, f0: f64| -> Res<(f64, f64)> {
        let fp = eval(p.add_f32(d), n)?;
        let fm = eval(p.add_f32(-d), n)?;
        Ok((0.5 * (fp + fm) - f0, 0.25 * (fp - fm)))
    };

    // d = +Y, n = +Z -> d × n = +X  => (I_xx, K_la[2][0])
    let (i_xx, kla_20) = diff_pair(Vec3::Y, Vec3::Z, f_z)?;
    // d = +Z, n = +X -> d × n = +Y  => (I_yy, K_la[0][1])
    let (i_yy, kla_01) = diff_pair(Vec3::Z, Vec3::X, f_x)?;
    // d = +X, n = +Y -> d × n = +Z  => (I_zz, K_la[1][2])
    let (i_zz, kla_12) = diff_pair(Vec3::X, Vec3::Y, f_y)?;

    // Off-diagonal I_w⁻¹ entries:
    // d = (X-Y)/√2, n = Z -> d × n = (-Y-X)/√2 => 0.5*(I_xx + I_yy + 2*I_xy)
    let (s_xy, _) = diff_pair(Vec3::new(INV_SQRT2, -INV_SQRT2, 0.0), Vec3::Z, f_z)?;
    // d = (X-Z)/√2, n = Y -> d × n = (Z+X)/√2  => 0.5*(I_xx + I_zz + 2*I_xz)
    let (s_xz, _) = diff_pair(Vec3::new(INV_SQRT2, 0.0, -INV_SQRT2), Vec3::Y, f_y)?;
    // d = (Y-Z)/√2, n = X -> d × n = (-Z-Y)/√2 => 0.5*(I_yy + I_zz + 2*I_yz)
    let (s_yz, _) = diff_pair(Vec3::new(0.0, INV_SQRT2, -INV_SQRT2), Vec3::X, f_x)?;

    let i_xx = if i_xx > 1e-12 { i_xx } else { 0.0 };
    let i_yy = if i_yy > 1e-12 { i_yy } else { 0.0 };
    let i_zz = if i_zz > 1e-12 { i_zz } else { 0.0 };
    let i_xy = if i_xx > 0.0 && i_yy > 0.0 {
        s_xy - 0.5 * (i_xx + i_yy)
    } else {
        0.0
    };
    let i_xz = if i_xx > 0.0 && i_zz > 0.0 {
        s_xz - 0.5 * (i_xx + i_zz)
    } else {
        0.0
    };
    let i_yz = if i_yy > 0.0 && i_zz > 0.0 {
        s_yz - 0.5 * (i_yy + i_zz)
    } else {
        0.0
    };
    k[3][3] = i_xx;
    k[4][4] = i_yy;
    k[5][5] = i_zz;
    k[3][4] = i_xy;
    k[4][3] = i_xy;
    k[3][5] = i_xz;
    k[5][3] = i_xz;
    k[4][5] = i_yz;
    k[5][4] = i_yz;

    if !need_lin {
        return Ok(k);
    }

    // Remaining off-diagonal K_la entries:
    // d = -Z, n = +Y -> d × n = +X  => K_la[1][0]
    let (_, kla_10) = diff_pair(-Vec3::Z, Vec3::Y, f_y)?;
    // d = -X, n = +Z -> d × n = +Y  => K_la[2][1]
    let (_, kla_21) = diff_pair(-Vec3::X, Vec3::Z, f_z)?;
    // d = -Y, n = +X -> d × n = +Z  => K_la[0][2]
    let (_, kla_02) = diff_pair(-Vec3::Y, Vec3::X, f_x)?;

    // Diagonal K_la entries from traceless identity tr(-[r]× I_w⁻¹) = 0 plus two orthogonal pairs:
    let (_, diff_xy) = diff_pair(Vec3::Z, Vec3::new(INV_SQRT2, INV_SQRT2, 0.0), f_xy)?;
    let (_, diff_yz) = diff_pair(Vec3::X, Vec3::new(0.0, INV_SQRT2, INV_SQRT2), f_yz)?;
    let delta_10 = 2.0 * diff_xy + kla_10 - kla_01;
    let delta_21 = 2.0 * diff_yz + kla_21 - kla_12;
    let kla_11 = (delta_10 - delta_21) / 3.0;
    let kla_00 = kla_11 - delta_10;
    let kla_22 = kla_11 + delta_21;

    let kla = [
        [kla_00, kla_01, kla_02],
        [kla_10, kla_11, kla_12],
        [kla_20, kla_21, kla_22],
    ];
    for r in 0..3 {
        for c in 0..3 {
            let val = if k[3 + c][3 + c] > 0.0 {
                kla[r][c]
            } else {
                0.0
            };
            k[r][3 + c] = val;
            k[3 + c][r] = val;
        }
    }
    Ok(k)
}

fn solve_spd<const N: usize>(a: [[f64; N]; N], b: [f64; N]) -> Option<[f64; N]> {
    let mut l = [[0.0f64; N]; N];
    for i in 0..N {
        for j in 0..=i {
            let mut sum = a[i][j];
            for k in 0..j {
                sum -= l[i][k] * l[j][k];
            }
            if i == j {
                if !sum.is_finite() || sum <= 1e-30 {
                    return None;
                }
                l[i][j] = sqrt_f64(sum);
            } else {
                l[i][j] = sum / l[j][j];
            }
        }
    }
    let mut y = [0.0f64; N];
    for i in 0..N {
        let mut sum = b[i];
        for k in 0..i {
            sum -= l[i][k] * y[k];
        }
        y[i] = sum / l[i][i];
    }
    let mut x = [0.0f64; N];
    for i in (0..N).rev() {
        let mut sum = y[i];
        for k in (i + 1)..N {
            sum -= l[k][i] * x[k];
        }
        x[i] = sum / l[i][i];
        if !x[i].is_finite() {
            return None;
        }
    }
    Some(x)
}

fn solve_block_3(k: [[f64; 3]; 3], cfm: f64, rhs: [f64; 3], max_impulse: f32) -> Vec3 {
    let mut a = k;
    for (i, row) in a.iter_mut().enumerate() {
        row[i] += cfm;
    }
    let sol = solve_spd::<3>(a, rhs).unwrap_or_else(|| {
        [
            rhs[0] / (max_f64(k[0][0], 0.0) + cfm),
            rhs[1] / (max_f64(k[1][1], 0.0) + cfm),
            rhs[2] / (max_f64(k[2][2], 0.0) + cfm),
        ]
    });
    clamp_vec3_len(
        Vec3::new(sol[0] as f32, sol[1] as f32, sol[2] as f32),
        max_impulse,
    )
    .flush_subnormal()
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
        // Reject self-loops on the same body or link before mutating any state.
        match (self.end_a, self.end_b) {
            (
                ClosedLoopEndpoint3d::RigidBody { body: a, .. },
                ClosedLoopEndpoint3d::RigidBody { body: b, .. },
            ) if a == b => return Err(PhysicsError::InvalidParameter),
            #[cfg(feature = "articulation")]
            (
                ClosedLoopEndpoint3d::ArticulationLink { link: a, .. },
                ClosedLoopEndpoint3d::ArticulationLink { link: b, .. },
            ) if a == b => return Err(PhysicsError::InvalidParameter),
            _ => (),
        }
        // Pre-validate BOTH endpoints before computing or applying any impulse.
        let (pose_a, vel_a, ang_a, dyn_a) = self.end_a.world_state(world)?;
        let (pose_b, vel_b, ang_b, dyn_b) = self.end_b.world_state(world)?;
        let err_p = pose_b.p.sub_to_f32(pose_a.p);
        finite(err_p.is_finite())?;
        if !dyn_a && !dyn_b {
            return Ok(err_p.length());
        }

        let lin_active =
            self.max_force > 0.0 && (self.linear_stiffness > 0.0 || self.linear_damping > 0.0);
        let ang_active =
            self.max_torque > 0.0 && (self.angular_stiffness > 0.0 || self.angular_damping > 0.0);
        if !lin_active && !ang_active {
            return Ok(err_p.length());
        }

        let dt64 = dt as f64;
        #[cfg(feature = "articulation")]
        let same_tree_pair = match (self.end_a, self.end_b) {
            (
                ClosedLoopEndpoint3d::ArticulationLink { link: la, .. },
                ClosedLoopEndpoint3d::ArticulationLink { link: lb, .. },
            ) => {
                // Probe paired response when both links belong to the same tree.
                match world.articulation_paired_spatial_response(la, pose_a.p, lb, pose_b.p) {
                    Ok(k_paired) => Some((la, lb, k_paired)),
                    Err(PhysicsError::InvalidParameter) => None,
                    Err(err) => return Err(err),
                }
            }
            _ => None,
        };
        #[cfg(feature = "articulation")]
        let paired_k = same_tree_pair.map(|(_, _, k_paired)| k_paired);
        #[cfg(not(feature = "articulation"))]
        let paired_k: Option<[[f64; 6]; 6]> = None;
        let k_total = if let Some(k_paired) = paired_k {
            k_paired
        } else {
            let k_a = self
                .end_a
                .spatial_response(world, pose_a.p, dyn_a, lin_active, ang_active)?;
            let k_b = self
                .end_b
                .spatial_response(world, pose_b.p, dyn_b, lin_active, ang_active)?;
            let mut sum = [[0.0f64; 6]; 6];
            if lin_active && ang_active {
                for r in 0..6 {
                    for c in 0..6 {
                        sum[r][c] = k_a[r][c] + k_b[r][c];
                    }
                }
            } else if lin_active {
                for r in 0..3 {
                    for c in 0..3 {
                        sum[r][c] = k_a[r][c] + k_b[r][c];
                    }
                }
            } else {
                for r in 3..6 {
                    for c in 3..6 {
                        sum[r][c] = k_a[r][c] + k_b[r][c];
                    }
                }
            }
            sum
        };

        let rel_v = vel_b - vel_a;
        let rel_w = ang_b - ang_a;
        let (lin_cfm, rhs_l) = if lin_active {
            let k = self.linear_stiffness as f64;
            let c = self.linear_damping as f64;
            let denom_kc = c + dt64 * k;
            let cfm = 1.0 / (dt64 * denom_kc);
            let bias_rate = k / denom_kc;
            let v_err = [
                rel_v.x as f64 + bias_rate * err_p.x as f64,
                rel_v.y as f64 + bias_rate * err_p.y as f64,
                rel_v.z as f64 + bias_rate * err_p.z as f64,
            ];
            (cfm, v_err)
        } else {
            (0.0, [0.0; 3])
        };
        let (ang_cfm, rhs_a) = if ang_active {
            let err_q = rotvec(pose_b.q * pose_a.q.conjugate());
            let k = self.angular_stiffness as f64;
            let c = self.angular_damping as f64;
            let denom_kc = c + dt64 * k;
            let cfm = 1.0 / (dt64 * denom_kc);
            let bias_rate = k / denom_kc;
            let w_err = [
                rel_w.x as f64 + bias_rate * err_q.x as f64,
                rel_w.y as f64 + bias_rate * err_q.y as f64,
                rel_w.z as f64 + bias_rate * err_q.z as f64,
            ];
            (cfm, w_err)
        } else {
            (0.0, [0.0; 3])
        };

        let max_lin_imp = self.max_force * dt;
        let max_ang_imp = self.max_torque * dt;
        let k_ll = [
            [k_total[0][0], k_total[0][1], k_total[0][2]],
            [k_total[1][0], k_total[1][1], k_total[1][2]],
            [k_total[2][0], k_total[2][1], k_total[2][2]],
        ];
        let k_aa = [
            [k_total[3][3], k_total[3][4], k_total[3][5]],
            [k_total[4][3], k_total[4][4], k_total[4][5]],
            [k_total[5][3], k_total[5][4], k_total[5][5]],
        ];

        let (lin_imp, ang_imp) = if lin_active && ang_active {
            let mut a6 = k_total;
            for i in 0..3 {
                a6[i][i] += lin_cfm;
                a6[3 + i][3 + i] += ang_cfm;
            }
            let rhs6 = [rhs_l[0], rhs_l[1], rhs_l[2], rhs_a[0], rhs_a[1], rhs_a[2]];
            let coupled = solve_spd::<6>(a6, rhs6).and_then(|sol| {
                let l = Vec3::new(sol[0] as f32, sol[1] as f32, sol[2] as f32);
                let a = Vec3::new(sol[3] as f32, sol[4] as f32, sol[5] as f32);
                if l.length_squared() <= max_lin_imp * max_lin_imp
                    && a.length_squared() <= max_ang_imp * max_ang_imp
                {
                    Some((l.flush_subnormal(), a.flush_subnormal()))
                } else {
                    None
                }
            });
            if let Some(pair) = coupled {
                pair
            } else {
                // When a cap saturates, solve sequential radially-clamped 3x3 blocks so each
                // block remains individually passive under pure damping.
                let l = solve_block_3(k_ll, lin_cfm, rhs_l, max_lin_imp);
                let l64 = [l.x as f64, l.y as f64, l.z as f64];
                let mut rhs_a_adj = rhs_a;
                for r in 0..3 {
                    for c in 0..3 {
                        rhs_a_adj[r] -= k_total[3 + r][c] * l64[c];
                    }
                }
                let a = solve_block_3(k_aa, ang_cfm, rhs_a_adj, max_ang_imp);
                (l, a)
            }
        } else if lin_active {
            (solve_block_3(k_ll, lin_cfm, rhs_l, max_lin_imp), Vec3::ZERO)
        } else {
            (Vec3::ZERO, solve_block_3(k_aa, ang_cfm, rhs_a, max_ang_imp))
        };

        finite(lin_imp.is_finite() && ang_imp.is_finite())?;
        if lin_imp != Vec3::ZERO || ang_imp != Vec3::ZERO {
            #[cfg(feature = "articulation")]
            if let Some((la, lb, _)) = same_tree_pair {
                world.apply_articulation_paired_impulse(
                    la, pose_a.p, lb, pose_b.p, lin_imp, ang_imp,
                )?;
                return Ok(err_p.length());
            }
            self.end_a
                .apply_impulse(world, pose_a.p, lin_imp, ang_imp, dyn_a)?;
            self.end_b
                .apply_impulse(world, pose_b.p, -lin_imp, -ang_imp, dyn_b)?;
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

#[cfg(test)]
mod tests {
    use super::*;
    use baryx_3d::{BodyDesc3d, Box3d, Shape3d, ShapeDesc3d, World3d};

    #[test]
    fn rigid_body_spatial_response_block_subsets_match_full_matrix_bit_exact() {
        let mut world = World3d::new();
        let mut desc = BodyDesc3d::dynamic_at(Vec3::new(1.5, 2.0, -0.7));
        desc.rotation = Quat::from_axis_angle(Vec3::new(0.3, 0.7, -0.5).normalize_or_zero(), 0.85);
        let body = world.create_body(desc).unwrap();
        let shape = Shape3d::Box(Box3d::try_new(Vec3::new(0.4, 0.25, 0.9)).unwrap());
        world.attach_shape(body, ShapeDesc3d::new(shape)).unwrap();

        let anchor = Vec3::new(1.9, 1.6, -0.2);
        let full = rigid_body_spatial_response(&world, body, anchor, true, true).unwrap();
        let lin_only = rigid_body_spatial_response(&world, body, anchor, true, false).unwrap();
        let ang_only = rigid_body_spatial_response(&world, body, anchor, false, true).unwrap();

        for r in 0..3 {
            for c in 0..3 {
                assert_eq!(lin_only[r][c].to_bits(), full[r][c].to_bits());
                assert_eq!(
                    ang_only[3 + r][3 + c].to_bits(),
                    full[3 + r][3 + c].to_bits()
                );
            }
        }
    }
}
