//! Local-space character reference frame simulation, inertia scaling, and teleport reset.

use crate::{Result, finite, require};
use baryx_3d::{Quat, Vec3};
use baryx_foundation::{
    hash::CanonicalHasher,
    math::{abs_f32, atan2, clamp_f32, flush_subnormal_f32, min_f32, sqrt_f32},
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

    pub(crate) fn is_default(self) -> bool {
        self == Self::default()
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

/// Precomputed per-substep clamped inertial frame delta (expressing how a world-fixed point
/// moves inside the moving local reference frame during one substep).
#[derive(Clone, Copy, Debug)]
pub(crate) struct SubstepFrameDelta {
    /// Clamped local-frame translation step of the character during this substep (`p_curr - p_prev`
    /// expressed in the substep's local orientation). World-fixed points shift by `-dp_local`.
    pub dp_local: Vec3,
    /// Clamped inverse rotation step (`q_curr^{-1} * q_prev`) as axis-angle `(axis, angle)`.
    pub rot_axis: Vec3,
    pub rot_angle: f32,
    /// Full (un-clamped-by-inertia) substep frame linear velocity in local space for induced wind.
    pub frame_lin_vel_local: Vec3,
    /// True if there is any non-zero translation or rotation delta to apply.
    pub has_motion: bool,
}

impl SubstepFrameDelta {
    pub const ZERO: Self = Self {
        dp_local: Vec3::ZERO,
        rot_axis: Vec3::Y,
        rot_angle: 0.0,
        frame_lin_vel_local: Vec3::ZERO,
        has_motion: false,
    };

    /// Builds the clamped per-substep frame delta from the full tick displacement `world_dp`
    /// (in metres, `ref_pos - prev_ref_pos`), start/end orientations `prev_rot -> curr_rot`,
    /// tick duration `tick_dt`, number of `substeps`, and `cfg`.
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

        // Express character displacement in the new local orientation and cap frame linear velocity.
        let dp_local_raw = curr_rot.inv_rotate(world_dp);
        let lin_speed = dp_local_raw.length() * inv_dt;
        let dp_clamped_tick = if lin_speed > cfg.max_frame_linear_velocity && lin_speed > 1e-12 {
            dp_local_raw * (cfg.max_frame_linear_velocity / lin_speed)
        } else {
            dp_local_raw
        };
        let dp_sub = (dp_clamped_tick * inv_substeps).flush_subnormal();
        let frame_lin_vel_local = (dp_clamped_tick * inv_dt).flush_subnormal();

        // Relative rotation q_delta = curr_rot^{-1} * prev_rot (shortest hemisphere, w >= 0).
        let mut q_delta = curr_rot.inv_mul(prev_rot).normalize();
        if q_delta.w < 0.0 {
            q_delta = -q_delta;
        }
        let v_part = Vec3::new(q_delta.x, q_delta.y, q_delta.z);
        let v_len = v_part.length();
        let (rot_axis, rot_angle) = if v_len > 1e-10 {
            let full_angle = 2.0 * atan2(v_len, abs_f32(q_delta.w));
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

        let has_motion = dp_sub.length_squared() > 0.0 || rot_angle > 0.0;
        Self {
            dp_local: dp_sub,
            rot_axis,
            rot_angle,
            frame_lin_vel_local,
            has_motion,
        }
    }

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

/// Computes the exact frame angular velocity vector (in local space, rad/s) from `prev_rot -> curr_rot`.
pub(crate) fn compute_frame_angular_velocity(prev_rot: Quat, curr_rot: Quat, dt: f32) -> Vec3 {
    if dt <= 1e-12 {
        return Vec3::ZERO;
    }
    let mut dq = prev_rot.inv_mul(curr_rot).normalize();
    if dq.w < 0.0 {
        dq = -dq;
    }
    let v = Vec3::new(dq.x, dq.y, dq.z);
    let len = v.length();
    if len <= 1e-10 {
        return Vec3::ZERO;
    }
    let angle = 2.0 * atan2(len, abs_f32(dq.w));
    let speed = min_f32(angle / dt, 1e6);
    let axis_local = curr_rot.inv_rotate(prev_rot.rotate(v * (1.0 / len)));
    (axis_local * speed).flush_subnormal()
}

/// Clamps a vector's magnitude to `max_len` deterministically.
#[inline]
pub(crate) fn clamp_vec3_len(v: Vec3, max_len: f32) -> Vec3 {
    let len_sq = v.length_squared();
    if len_sq > max_len * max_len && len_sq > 1e-24 {
        (v * (max_len / sqrt_f32(len_sq))).flush_subnormal()
    } else {
        v
    }
}
