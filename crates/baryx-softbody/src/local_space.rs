//! Local-space character reference frame simulation, inertia scaling, and teleport reset.

use crate::{Result, finite, require};
use baryx_3d::{Quat, Vec3};
use baryx_foundation::{
    hash::CanonicalHasher,
    math::{abs_f32, atan2, clamp_f32, flush_subnormal_f32},
};

/// Configuration for simulating cloth or hair in a moving character's local reference frame.
///
/// Controls how much of the character's world translation and rotation leaks into the simulated
/// particles as inertial motion, caps dodge/dash velocity spikes, and optionally adds
/// character-motion induced wind.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct LocalSpaceConfig3d {
    /// Fraction of character translation transmitted as inertia (`0.0..=1.0`).
    /// `0.0` rigidly follows character translation; `1.0` preserves full world-space inertia.
    pub linear_inertia_scale: f32,
    /// Fraction of character rotation transmitted as inertia (`0.0..=1.0`).
    /// `0.0` follows character turns with zero centrifugal fling; `1.0` preserves full world inertia.
    pub angular_inertia_scale: f32,
    /// Maximum frame linear speed in metres per second allowed to enter inertial lag (`>= 0.0`).
    pub max_frame_linear_velocity: f32,
    /// Maximum frame angular speed in radians per second allowed to enter inertial lag (`>= 0.0`).
    pub max_frame_angular_velocity: f32,
    /// Multiplier converting character linear velocity into apparent headwind (`>= 0.0`).
    pub induced_wind_scale: f32,
}

impl Default for LocalSpaceConfig3d {
    fn default() -> Self {
        Self {
            linear_inertia_scale: 1.0,
            angular_inertia_scale: 1.0,
            max_frame_linear_velocity: 20.0,
            max_frame_angular_velocity: 20.0,
            induced_wind_scale: 0.0,
        }
    }
}

impl LocalSpaceConfig3d {
    pub(crate) fn flushed(self) -> Self {
        Self {
            linear_inertia_scale: flush_subnormal_f32(self.linear_inertia_scale),
            angular_inertia_scale: flush_subnormal_f32(self.angular_inertia_scale),
            max_frame_linear_velocity: flush_subnormal_f32(self.max_frame_linear_velocity),
            max_frame_angular_velocity: flush_subnormal_f32(self.max_frame_angular_velocity),
            induced_wind_scale: flush_subnormal_f32(self.induced_wind_scale),
        }
    }

    /// Validates all parameters for finiteness and valid bounds.
    pub(crate) fn validate(self) -> Result {
        finite(
            self.linear_inertia_scale.is_finite()
                && self.angular_inertia_scale.is_finite()
                && self.max_frame_linear_velocity.is_finite()
                && self.max_frame_angular_velocity.is_finite()
                && self.induced_wind_scale.is_finite(),
        )?;
        require(
            (0.0..=1.0).contains(&self.linear_inertia_scale)
                && (0.0..=1.0).contains(&self.angular_inertia_scale)
                && self.max_frame_linear_velocity >= 0.0
                && self.max_frame_angular_velocity >= 0.0
                && self.induced_wind_scale >= 0.0,
        )
    }

    pub(crate) fn hash(self, h: &mut CanonicalHasher) -> Result {
        h.push_f32(self.linear_inertia_scale)?;
        h.push_f32(self.angular_inertia_scale)?;
        h.push_f32(self.max_frame_linear_velocity)?;
        h.push_f32(self.max_frame_angular_velocity)?;
        h.push_f32(self.induced_wind_scale)?;
        Ok(())
    }
}

/// Precomputed per-tick clamped SE(3) reference frame motion plan.
///
/// Generates exact consecutive substep relative transforms `T_s^{-1} * T_{s-1}` so simultaneous
/// translation and large rotation over `substeps >= 2` telescopes identically to the exact
/// full-tick rigid inverse `T_N^{-1} * T_0` with zero world drift when inertia is `1.0`.
#[derive(Clone, Copy, Debug)]
pub(crate) struct FrameMotionPlan {
    /// Clamped world-space translation per substep (`(p_N - p_0) / substeps`).
    world_dp_sub: Vec3,
    /// Start orientation of the tick (`q_0`).
    prev_rot: Quat,
    /// Unit rotation axis of the forward relative rotation `q_0^{-1} * q_N` in body frame.
    fwd_axis: Vec3,
    /// Clamped forward rotation angle per substep (`>= 0.0`).
    fwd_angle_sub: f32,
    /// Substep duration `h = tick_dt / substeps` (used to convert deltas to velocities).
    inv_h: f32,
    /// True if there is any non-zero translation or rotation delta to apply.
    pub has_motion: bool,
}

/// Exact per-substep relative frame transform `T_s^{-1} * T_{s-1}` evaluated at substep `s`.
#[derive(Clone, Copy, Debug)]
pub(crate) struct SubstepFrameDelta {
    /// Clamped local-frame translation step of the character during substep `s` expressed in
    /// frame `s`'s orientation: `q_s^{-1} * (p_s - p_{s-1})`. World-fixed points shift by `-dp_local`.
    pub dp_local: Vec3,
    /// Inverse rotation axis (`q_s^{-1} * q_{s-1}`), equal to `-fwd_axis`.
    pub rot_axis: Vec3,
    /// Clamped inverse rotation angle for this substep (`>= 0.0`).
    pub rot_angle: f32,
    /// Clamped substep frame linear velocity in frame `s`'s local orientation (`dp_local / h`).
    pub frame_lin_vel_local: Vec3,
    /// Clamped substep frame forward angular velocity in frame `s`'s local orientation (`+fwd_axis * rot_angle / h`).
    pub frame_ang_vel_local: Vec3,
    /// True if there is any non-zero translation or rotation delta to apply.
    pub has_motion: bool,
}

impl FrameMotionPlan {
    pub const ZERO: Self = Self {
        world_dp_sub: Vec3::ZERO,
        prev_rot: Quat::IDENTITY,
        fwd_axis: Vec3::Y,
        fwd_angle_sub: 0.0,
        inv_h: 0.0,
        has_motion: false,
    };

    /// Builds the clamped SE(3) motion plan from full tick displacement `world_dp = p_curr - p_prev`,
    /// start/end orientations `prev_rot -> curr_rot`, elapsed duration `tick_dt`, `substeps`, and `cfg`.
    pub fn compute(
        world_dp: Vec3,
        prev_rot: Quat,
        curr_rot: Quat,
        tick_dt: f32,
        substeps: u32,
        cfg: LocalSpaceConfig3d,
    ) -> Self {
        if tick_dt <= 1e-12 || substeps == 0 {
            return Self::ZERO;
        }
        let inv_substeps = 1.0 / (substeps as f32);
        let inv_dt = 1.0 / tick_dt;
        let inv_h = (substeps as f32) * inv_dt;

        // Cap world linear speed before splitting per substep.
        let lin_speed = world_dp.length() * inv_dt;
        let world_dp_clamped = if lin_speed > cfg.max_frame_linear_velocity && lin_speed > 1e-12 {
            world_dp * (cfg.max_frame_linear_velocity / lin_speed)
        } else {
            world_dp
        };
        let world_dp_sub = (world_dp_clamped * inv_substeps).flush_subnormal();

        // Forward body-frame relative rotation q_fwd = prev_rot^{-1} * curr_rot (shortest hemisphere).
        let mut q_fwd = prev_rot.inv_mul(curr_rot).normalize();
        if q_fwd.w < 0.0 {
            q_fwd = -q_fwd;
        }
        let v_part = Vec3::new(q_fwd.x, q_fwd.y, q_fwd.z);
        let v_len = v_part.length();
        let (fwd_axis, fwd_angle_sub) = if v_len > 1e-10 {
            let full_angle = 2.0 * atan2(v_len, abs_f32(q_fwd.w));
            let ang_speed = full_angle * inv_dt;
            let clamped_angle = if ang_speed > cfg.max_frame_angular_velocity {
                cfg.max_frame_angular_velocity * tick_dt
            } else {
                full_angle
            };
            (
                v_part * (1.0 / v_len),
                flush_subnormal_f32(clamped_angle * inv_substeps),
            )
        } else {
            (Vec3::Y, 0.0)
        };

        let has_motion = world_dp_sub.length_squared() > 0.0 || fwd_angle_sub > 0.0;
        Self {
            world_dp_sub,
            prev_rot,
            fwd_axis,
            fwd_angle_sub,
            inv_h,
            has_motion,
        }
    }

    /// Evaluates the exact consecutive SE(3) relative frame delta `T_s^{-1} * T_{s-1}`
    /// at 1-based substep `step in 1..=substeps`.
    #[inline]
    pub fn substep(&self, step: u32) -> SubstepFrameDelta {
        if !self.has_motion {
            return SubstepFrameDelta::ZERO;
        }
        let q_s = if self.fwd_angle_sub > 0.0 {
            (self.prev_rot
                * Quat::from_axis_angle(self.fwd_axis, self.fwd_angle_sub * (step as f32)))
            .normalize()
        } else {
            self.prev_rot
        };
        let dp_local = q_s.inv_rotate(self.world_dp_sub).flush_subnormal();
        let frame_lin_vel_local = (dp_local * self.inv_h).flush_subnormal();
        let frame_ang_vel_local = if self.fwd_angle_sub > 0.0 {
            (self.fwd_axis * (self.fwd_angle_sub * self.inv_h)).flush_subnormal()
        } else {
            Vec3::ZERO
        };
        SubstepFrameDelta {
            dp_local,
            rot_axis: -self.fwd_axis,
            rot_angle: self.fwd_angle_sub,
            frame_lin_vel_local,
            frame_ang_vel_local,
            has_motion: true,
        }
    }
}

impl SubstepFrameDelta {
    pub const ZERO: Self = Self {
        dp_local: Vec3::ZERO,
        rot_axis: Vec3::Y,
        rot_angle: 0.0,
        frame_lin_vel_local: Vec3::ZERO,
        frame_ang_vel_local: Vec3::ZERO,
        has_motion: false,
    };

    /// Computes the effective rotation quaternion for a vertex/rod with angular inertia `k_ang`.
    #[inline]
    pub fn scaled_rotation(&self, k_ang: f32) -> Quat {
        let a = self.rot_angle * k_ang;
        if a > 1e-12 {
            Quat::from_axis_angle(self.rot_axis, a).normalize()
        } else {
            Quat::IDENTITY
        }
    }

    /// Carried inertial velocity in local axes for a particle at local position `x`
    /// with per-vertex `world_transform_influence`.
    ///
    /// A particle stationary in the character's local frame (`dx_local/dt = 0`) has stored
    /// velocity `v_stored = carried_velocity(x, cfg, inf)`, so its apparent local velocity is
    /// `v_local = v_stored - carried_velocity(x, cfg, inf)`.
    #[inline]
    pub fn carried_velocity(
        &self,
        x: Vec3,
        cfg: LocalSpaceConfig3d,
        vertex_world_influence: f32,
    ) -> Vec3 {
        if !self.has_motion {
            return Vec3::ZERO;
        }
        let inf = clamp_f32(vertex_world_influence, 0.0, 1.0);
        let k_lin = clamp_f32(cfg.linear_inertia_scale * inf, 0.0, 1.0);
        let k_ang = clamp_f32(cfg.angular_inertia_scale * inf, 0.0, 1.0);
        (self.frame_lin_vel_local * k_lin + self.frame_ang_vel_local.cross(x) * k_ang)
            .flush_subnormal()
    }

    /// Applies scaled inertial displacement and velocity rotation to a single movable particle.
    #[inline]
    pub fn apply_particle(
        &self,
        x: &mut Vec3,
        vel: &mut Vec3,
        cfg: LocalSpaceConfig3d,
        vertex_world_influence: f32,
    ) {
        if !self.has_motion {
            return;
        }
        let inf = clamp_f32(vertex_world_influence, 0.0, 1.0);
        let k_lin = clamp_f32(cfg.linear_inertia_scale * inf, 0.0, 1.0);
        let k_ang = clamp_f32(cfg.angular_inertia_scale * inf, 0.0, 1.0);

        if k_ang > 0.0 && self.rot_angle > 0.0 {
            let q = self.scaled_rotation(k_ang);
            *x = q.rotate(*x);
            *vel = q.rotate(*vel).flush_subnormal();
        }
        if k_lin > 0.0 {
            *x = (*x - self.dp_local * k_lin).flush_subnormal();
        } else {
            *x = x.flush_subnormal();
        }
    }

    /// Applies scaled inertial angular rotation to a Cosserat rod orientation and angular velocity.
    #[inline]
    pub fn apply_rod(
        &self,
        rot: &mut Quat,
        ang_vel: &mut Vec3,
        cfg: LocalSpaceConfig3d,
        rod_world_influence: f32,
    ) {
        if !self.has_motion || self.rot_angle <= 0.0 {
            return;
        }
        let inf = clamp_f32(rod_world_influence, 0.0, 1.0);
        let k_ang = clamp_f32(cfg.angular_inertia_scale * inf, 0.0, 1.0);
        if k_ang > 0.0 {
            let q = self.scaled_rotation(k_ang);
            *rot = (q * *rot).normalize();
            *ang_vel = q.rotate(*ang_vel).flush_subnormal();
        }
    }

    /// Apparent headwind velocity in local space induced by character linear velocity.
    #[inline]
    pub fn induced_wind(&self, cfg: LocalSpaceConfig3d) -> Vec3 {
        if cfg.induced_wind_scale > 0.0 {
            (-self.frame_lin_vel_local * cfg.induced_wind_scale).flush_subnormal()
        } else {
            Vec3::ZERO
        }
    }
}
