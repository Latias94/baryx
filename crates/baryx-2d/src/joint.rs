//! 2D TGS Soft impulse joints (`Revolute`, `Distance`, `Weld`, `Prismatic`, `Motor`, ADR-0007).

use baryx_core::solver_sets::Softness;
use baryx_foundation::id::BodyId;
use baryx_foundation::math::{Rot2, SymMat2, Vec2, atan2, clamp_f32, flush_subnormal_f32, max_f32};

use crate::body::{BodyData2d, BodyState2d};

/// Specific 2D joint constraint geometry and limits/motor parameters.
#[derive(Copy, Clone, Debug, PartialEq)]
pub enum JointKind2d {
    /// Pin / hinge joint coupling two local anchor points with optional angle limits and motor.
    Revolute {
        /// Anchor point in body A's local frame.
        local_anchor_a: Vec2,
        /// Anchor point in body B's local frame.
        local_anchor_b: Vec2,
        /// Reference angle `angle_b - angle_a` at zero relative rotation.
        reference_angle: f32,
        /// Enable rotational limits `[lower_angle, upper_angle]`.
        enable_limit: bool,
        /// Lower angular limit (radians).
        lower_angle: f32,
        /// Upper angular limit (radians).
        upper_angle: f32,
        /// Enable rotational motor.
        enable_motor: bool,
        /// Target relative angular velocity (rad/s).
        motor_speed: f32,
        /// Maximum motor torque (N*m).
        max_motor_torque: f32,
    },
    /// Distance constraint maintaining anchor separation within `[min_length, max_length]`.
    Distance {
        /// Anchor point in body A's local frame.
        local_anchor_a: Vec2,
        /// Anchor point in body B's local frame.
        local_anchor_b: Vec2,
        /// Rest length when `min_length == max_length`.
        length: f32,
        /// Minimum allowed distance (`>= 0.0`).
        min_length: f32,
        /// Maximum allowed distance (`>= min_length`).
        max_length: f32,
    },
    /// Rigid or compliant weld gluing both translation and orientation between two bodies.
    Weld {
        /// Anchor point in body A's local frame.
        local_anchor_a: Vec2,
        /// Anchor point in body B's local frame.
        local_anchor_b: Vec2,
        /// Reference relative angle (radians).
        reference_angle: f32,
    },
    /// Slider / prismatic joint constraining motion along `local_axis_a` and locking rotation.
    Prismatic {
        /// Anchor point in body A's local frame.
        local_anchor_a: Vec2,
        /// Anchor point in body B's local frame.
        local_anchor_b: Vec2,
        /// Unit slide axis in body A's local frame.
        local_axis_a: Vec2,
        /// Reference relative angle (radians).
        reference_angle: f32,
        /// Enable translation limits.
        enable_limit: bool,
        /// Lower translation bound (m).
        lower_translation: f32,
        /// Upper translation bound (m).
        upper_translation: f32,
        /// Enable linear motor along slide axis.
        enable_motor: bool,
        /// Target slide velocity (m/s).
        motor_speed: f32,
        /// Maximum motor force (N).
        max_motor_force: f32,
    },
    /// Velocity/position motor pulling body B toward a target offset relative to body A.
    Motor {
        /// Target position of body B in body A's local frame.
        linear_offset: Vec2,
        /// Target angle of body B relative to body A (radians).
        angular_offset: f32,
        /// Maximum linear force (N).
        max_force: f32,
        /// Maximum angular torque (N*m).
        max_torque: f32,
        /// Position error gain factor (`0.0..=1.0`, default `0.3`).
        correction_factor: f32,
    },
}

/// Builder descriptor for creating a 2D joint in [`crate::World2d`].
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct JointDesc2d {
    /// First body handle.
    pub body_a: BodyId,
    /// Second body handle.
    pub body_b: BodyId,
    /// Concrete joint kinematics and limits.
    pub kind: JointKind2d,
    /// Constraint compliance frequency in Hz (`0.0` = maximally stiff within substep).
    pub hertz: f32,
    /// Damping ratio `zeta` (`1.0` = critically damped).
    pub damping_ratio: f32,
    /// Whether the two joined bodies still collide with each other (default `false`).
    pub collide_connected: bool,
    /// Opaque 64-bit caller metadata.
    pub user_data: u64,
}

impl JointDesc2d {
    /// Creates a revolute (hinge) joint descriptor with sensible rigid defaults.
    #[inline]
    pub fn revolute(
        body_a: BodyId,
        body_b: BodyId,
        local_anchor_a: Vec2,
        local_anchor_b: Vec2,
    ) -> Self {
        Self {
            body_a,
            body_b,
            kind: JointKind2d::Revolute {
                local_anchor_a,
                local_anchor_b,
                reference_angle: 0.0,
                enable_limit: false,
                lower_angle: 0.0,
                upper_angle: 0.0,
                enable_motor: false,
                motor_speed: 0.0,
                max_motor_torque: 0.0,
            },
            hertz: 0.0,
            damping_ratio: 1.0,
            collide_connected: false,
            user_data: 0,
        }
    }

    /// Creates a distance joint descriptor at rest distance `length`.
    #[inline]
    pub fn distance(
        body_a: BodyId,
        body_b: BodyId,
        local_anchor_a: Vec2,
        local_anchor_b: Vec2,
        length: f32,
    ) -> Self {
        Self {
            body_a,
            body_b,
            kind: JointKind2d::Distance {
                local_anchor_a,
                local_anchor_b,
                length,
                min_length: length,
                max_length: length,
            },
            hertz: 0.0,
            damping_ratio: 1.0,
            collide_connected: false,
            user_data: 0,
        }
    }

    /// Creates a weld joint descriptor gluing two bodies together.
    #[inline]
    pub fn weld(
        body_a: BodyId,
        body_b: BodyId,
        local_anchor_a: Vec2,
        local_anchor_b: Vec2,
    ) -> Self {
        Self {
            body_a,
            body_b,
            kind: JointKind2d::Weld {
                local_anchor_a,
                local_anchor_b,
                reference_angle: 0.0,
            },
            hertz: 0.0,
            damping_ratio: 1.0,
            collide_connected: false,
            user_data: 0,
        }
    }
}

/// Flat Tier-1 POD persistent joint state indexed by `JointId.index`.
#[derive(Copy, Clone, Debug, PartialEq)]
pub(crate) struct JointRecord2d {
    /// Whether this joint slot is alive.
    pub alive: bool,
    /// Joint definition.
    pub desc: JointDesc2d,
    /// Cached linear warm-start impulse.
    pub linear_impulse: Vec2,
    /// Cached angular/weld warm-start impulse.
    pub angular_impulse: f32,
    /// Cached motor warm-start impulse.
    pub motor_impulse: f32,
    /// Cached limit warm-start impulse.
    pub limit_impulse: f32,
}

impl Default for JointRecord2d {
    fn default() -> Self {
        Self {
            alive: false,
            desc: JointDesc2d::revolute(BodyId::NULL, BodyId::NULL, Vec2::ZERO, Vec2::ZERO),
            linear_impulse: Vec2::ZERO,
            angular_impulse: 0.0,
            motor_impulse: 0.0,
            limit_impulse: 0.0,
        }
    }
}

/// Transient substep-prepared 2D joint data.
#[derive(Copy, Clone, Debug)]
pub(crate) struct PreparedJoint2d {
    pub joint_index: u32,
    pub encoded_a: u32,
    pub encoded_b: u32,
    pub inv_mass_a: f32,
    pub inv_mass_b: f32,
    pub inv_i_a: f32,
    pub inv_i_b: f32,
    pub r_a0: Vec2,
    pub r_b0: Vec2,
    pub base_delta_c: Vec2,
    pub pin_mass: Option<SymMat2>,
    pub base_q_a: Rot2,
    pub base_q_b: Rot2,
    pub softness: Softness,
    pub kind: JointKind2d,
    pub linear_impulse: Vec2,
    pub angular_impulse: f32,
    pub motor_impulse: f32,
    pub limit_impulse: f32,
}

/// Computes signed relative angle from `q_a` to `q_b` in `[-PI, PI]`.
#[inline(always)]
pub(crate) fn relative_angle(q_a: Rot2, q_b: Rot2) -> f32 {
    // q_rel = inv(q_a) * q_b
    let cos = (q_a.cos * q_b.cos) + (q_a.sin * q_b.sin);
    let sin = (q_a.cos * q_b.sin) - (q_a.sin * q_b.cos);
    atan2(sin, cos)
}

/// Shortest-arc signed angular error `wrap_pi(angle(q_b) - angle(q_a) - target_angle)` in
/// `[-PI, PI]`, free of `±PI` branch-cut discontinuities.
#[inline(always)]
fn relative_angle_error(q_a: Rot2, q_b: Rot2, target_angle: f32) -> f32 {
    let q_target = (q_a * Rot2::from_radians(target_angle)).normalize();
    relative_angle(q_target, q_b)
}

// A unilateral cache is valid only on the side that generated its sign.
fn active_limit(impulse: f32, value: f32, lower: f32, upper: f32) -> bool {
    lower >= upper || (value <= lower && impulse >= 0.0) || (value >= upper && impulse <= 0.0)
}

// As in the 3D point constraint, freeze the velocity Jacobian and its
// inverse together for a rigid pin. The positional gap still follows both
// substep rotations. Explicit springs and axial rows retain their moving arms.
pub(crate) fn rigid_pin(desc: &JointDesc2d) -> bool {
    desc.hertz == 0.0
        && matches!(
            desc.kind,
            JointKind2d::Revolute {
                enable_limit: false,
                enable_motor: false,
                ..
            }
        )
}

#[inline]
pub(crate) fn anchor_mass(m: f32, i_a: f32, i_b: f32, r_a: Vec2, r_b: Vec2) -> SymMat2 {
    SymMat2 {
        xx: m + (r_a.y * r_a.y * i_a) + (r_b.y * r_b.y * i_b),
        xy: (-r_a.x * r_a.y * i_a) - (r_b.x * r_b.y * i_b),
        yy: m + (r_a.x * r_a.x * i_a) + (r_b.x * r_b.x * i_b),
    }
    .inverse_or_zero()
}

pub(crate) fn rigid_softness(h: f32) -> Softness {
    // Box2D v3 constraint tuning, capped at a quarter of the substep frequency.
    Softness::from_hertz_zeta_with_cap(60.0, 2.0, h, 0.25)
}

impl PreparedJoint2d {
    #[allow(clippy::too_many_arguments)]
    pub fn prepare(
        joint_index: u32,
        record: &JointRecord2d,
        body_a: &BodyData2d,
        body_b: &BodyData2d,
        encoded_a: u32,
        encoded_b: u32,
        h: f32,
        warm_start_scale: f32,
    ) -> Self {
        let (loc_a, loc_b) = match record.desc.kind {
            JointKind2d::Revolute {
                local_anchor_a,
                local_anchor_b,
                ..
            }
            | JointKind2d::Distance {
                local_anchor_a,
                local_anchor_b,
                ..
            }
            | JointKind2d::Weld {
                local_anchor_a,
                local_anchor_b,
                ..
            }
            | JointKind2d::Prismatic {
                local_anchor_a,
                local_anchor_b,
                ..
            } => (local_anchor_a, local_anchor_b),
            JointKind2d::Motor { linear_offset, .. } => (linear_offset, Vec2::ZERO),
        };

        let r_a0 = body_a.transform.q.rotate(loc_a - body_a.local_center);
        let r_b0 = body_b.transform.q.rotate(loc_b - body_b.local_center);
        let base_delta_c = body_b.world_center - body_a.world_center;
        let softness = if record.desc.hertz > 0.0 {
            Softness::from_hertz_zeta(record.desc.hertz, record.desc.damping_ratio, h)
        } else {
            rigid_softness(h)
        };

        let warm_start_scale = if body_a.teleported || body_b.teleported {
            0.0
        } else {
            warm_start_scale
        };
        Self {
            joint_index,
            encoded_a,
            encoded_b,
            inv_mass_a: body_a.inv_mass,
            inv_mass_b: body_b.inv_mass,
            inv_i_a: body_a.inv_inertia,
            inv_i_b: body_b.inv_inertia,
            r_a0,
            r_b0,
            base_delta_c,
            pin_mass: rigid_pin(&record.desc).then(|| {
                anchor_mass(
                    body_a.inv_mass + body_b.inv_mass,
                    body_a.inv_inertia,
                    body_b.inv_inertia,
                    r_a0,
                    r_b0,
                )
            }),
            base_q_a: body_a.transform.q,
            base_q_b: body_b.transform.q,
            softness,
            kind: record.desc.kind,
            linear_impulse: record.linear_impulse * warm_start_scale,
            angular_impulse: record.angular_impulse * warm_start_scale,
            motor_impulse: record.motor_impulse * warm_start_scale,
            limit_impulse: record.limit_impulse * warm_start_scale,
        }
    }

    #[inline(always)]
    pub fn clear_substep_impulses(&mut self) {
        self.linear_impulse = Vec2::ZERO;
        self.angular_impulse = 0.0;
        self.motor_impulse = 0.0;
        self.limit_impulse = 0.0;
    }

    pub fn warm_start(&mut self, sa: &mut BodyState2d, sb: &mut BodyState2d) {
        let (r_a, r_b) = if self.pin_mass.is_some() {
            (self.r_a0, self.r_b0)
        } else {
            (
                sa.delta_rot.rotate(self.r_a0),
                sb.delta_rot.rotate(self.r_b0),
            )
        };
        let dc = self.base_delta_c + (sb.delta_pos - sa.delta_pos);
        match self.kind {
            JointKind2d::Revolute {
                enable_limit,
                lower_angle,
                upper_angle,
                reference_angle,
                ..
            } => {
                if !enable_limit
                    || !active_limit(
                        self.limit_impulse,
                        relative_angle_error(
                            (sa.delta_rot * self.base_q_a).normalize(),
                            (sb.delta_rot * self.base_q_b).normalize(),
                            reference_angle,
                        ),
                        lower_angle,
                        upper_angle,
                    )
                {
                    self.limit_impulse = 0.0;
                }
                let p = self.linear_impulse;
                sa.lin_vel -= p * self.inv_mass_a;
                sa.ang_vel -=
                    self.inv_i_a * (r_a.perp_dot(p) + self.motor_impulse + self.limit_impulse);
                sb.lin_vel += p * self.inv_mass_b;
                sb.ang_vel +=
                    self.inv_i_b * (r_b.perp_dot(p) + self.motor_impulse + self.limit_impulse);
            }
            JointKind2d::Distance {
                min_length,
                max_length,
                ..
            } => {
                let d = (dc + r_b) - r_a;
                let cur_len = d.length();
                if min_length < max_length
                    && ((min_length..=max_length).contains(&cur_len)
                        || !active_limit(self.linear_impulse.x, cur_len, min_length, max_length))
                {
                    self.linear_impulse = Vec2::ZERO;
                    return;
                }
                let axis = if cur_len > 1.0e-6 {
                    d * (1.0 / cur_len)
                } else {
                    Vec2::X
                };
                let p = axis * self.linear_impulse.x;
                sa.lin_vel -= p * self.inv_mass_a;
                sa.ang_vel -= self.inv_i_a * r_a.perp_dot(p);
                sb.lin_vel += p * self.inv_mass_b;
                sb.ang_vel += self.inv_i_b * r_b.perp_dot(p);
            }
            JointKind2d::Weld { .. } => {
                let p = self.linear_impulse;
                sa.lin_vel -= p * self.inv_mass_a;
                sa.ang_vel -= self.inv_i_a * (r_a.perp_dot(p) + self.angular_impulse);
                sb.lin_vel += p * self.inv_mass_b;
                sb.ang_vel += self.inv_i_b * (r_b.perp_dot(p) + self.angular_impulse);
            }
            JointKind2d::Prismatic {
                local_axis_a,
                enable_limit,
                lower_translation,
                upper_translation,
                ..
            } => {
                let axis = (sa.delta_rot * self.base_q_a)
                    .normalize()
                    .rotate(local_axis_a)
                    .normalize_or_zero();
                let perp = Vec2::new(-axis.y, axis.x);
                let d = (dc + r_b) - r_a;
                let s1 = (d + r_a).perp_dot(perp);
                let s2 = r_b.perp_dot(perp);
                let a1 = (d + r_a).perp_dot(axis);
                let a2 = r_b.perp_dot(axis);
                let perp_imp = self.linear_impulse.x;
                if !enable_limit
                    || !active_limit(
                        self.limit_impulse,
                        axis.dot(d),
                        lower_translation,
                        upper_translation,
                    )
                {
                    self.limit_impulse = 0.0;
                }
                let axial_imp = self.motor_impulse + self.limit_impulse;
                let p = (perp * perp_imp) + (axis * axial_imp);
                sa.lin_vel -= p * self.inv_mass_a;
                sa.ang_vel -=
                    self.inv_i_a * ((s1 * perp_imp) + (a1 * axial_imp) + self.angular_impulse);
                sb.lin_vel += p * self.inv_mass_b;
                sb.ang_vel +=
                    self.inv_i_b * ((s2 * perp_imp) + (a2 * axial_imp) + self.angular_impulse);
            }
            JointKind2d::Motor { .. } => {
                let p = self.linear_impulse;
                sa.lin_vel -= p * self.inv_mass_a;
                sa.ang_vel -= self.inv_i_a * (r_a.perp_dot(p) + self.angular_impulse);
                sb.lin_vel += p * self.inv_mass_b;
                sb.ang_vel += self.inv_i_b * (r_b.perp_dot(p) + self.angular_impulse);
            }
        }
    }

    pub fn solve(&mut self, sa: &mut BodyState2d, sb: &mut BodyState2d, h: f32, use_bias: bool) {
        let m_a = self.inv_mass_a;
        let m_b = self.inv_mass_b;
        let i_a = self.inv_i_a;
        let i_b = self.inv_i_b;

        let r_a = sa.delta_rot.rotate(self.r_a0);
        let r_b = sb.delta_rot.rotate(self.r_b0);
        let dc = self.base_delta_c + (sb.delta_pos - sa.delta_pos);

        match self.kind {
            JointKind2d::Revolute {
                reference_angle,
                enable_limit,
                lower_angle,
                upper_angle,
                enable_motor,
                motor_speed,
                max_motor_torque,
                ..
            } => {
                let inv_i_sum = i_a + i_b;
                let axial_mass = if inv_i_sum > 0.0 {
                    1.0 / inv_i_sum
                } else {
                    0.0
                };

                if enable_motor && axial_mass > 0.0 {
                    let cdot = (sb.ang_vel - sa.ang_vel) - motor_speed;
                    let mut impulse = -axial_mass * cdot;
                    let old = self.motor_impulse;
                    let max_imp = max_motor_torque * h;
                    self.motor_impulse = clamp_f32(old + impulse, -max_imp, max_imp);
                    impulse = self.motor_impulse - old;
                    sa.ang_vel -= i_a * impulse;
                    sb.ang_vel += i_b * impulse;
                }

                if enable_limit && axial_mass > 0.0 {
                    let angle = relative_angle_error(
                        (sa.delta_rot * self.base_q_a).normalize(),
                        (sb.delta_rot * self.base_q_b).normalize(),
                        reference_angle,
                    );
                    let (ms, is) = if use_bias {
                        (self.softness.mass_scale, self.softness.impulse_scale)
                    } else {
                        (1.0, 0.0)
                    };
                    if lower_angle >= upper_angle {
                        let c = angle - lower_angle;
                        let bias = if use_bias {
                            self.softness.mass_scale * self.softness.bias_rate * c
                        } else {
                            0.0
                        };
                        let cdot = sb.ang_vel - sa.ang_vel;
                        let impulse =
                            (-axial_mass * (ms * cdot + bias)) - (is * self.limit_impulse);
                        self.limit_impulse += impulse;
                        sa.ang_vel -= i_a * impulse;
                        sb.ang_vel += i_b * impulse;
                    } else if angle <= lower_angle {
                        let c = angle - lower_angle;
                        let bias = if use_bias {
                            self.softness.mass_scale * self.softness.bias_rate * c
                        } else {
                            0.0
                        };
                        let cdot = sb.ang_vel - sa.ang_vel;
                        let old = self.limit_impulse;
                        let next =
                            max_f32(old - (axial_mass * (ms * cdot + bias)) - (is * old), 0.0);
                        let imp = next - old;
                        self.limit_impulse = next;
                        sa.ang_vel -= i_a * imp;
                        sb.ang_vel += i_b * imp;
                    } else if angle >= upper_angle {
                        let c = angle - upper_angle;
                        let bias = if use_bias {
                            self.softness.mass_scale * self.softness.bias_rate * c
                        } else {
                            0.0
                        };
                        let cdot = sb.ang_vel - sa.ang_vel;
                        let old = self.limit_impulse;
                        let next = clamp_f32(
                            old - (axial_mass * (ms * cdot + bias)) - (is * old),
                            f32::NEG_INFINITY,
                            0.0,
                        );
                        let imp = next - old;
                        self.limit_impulse = next;
                        sa.ang_vel -= i_a * imp;
                        sb.ang_vel += i_b * imp;
                    } else {
                        sa.ang_vel += i_a * self.limit_impulse;
                        sb.ang_vel -= i_b * self.limit_impulse;
                        self.limit_impulse = 0.0;
                    }
                }

                // Point-to-point 2×2 coupled constraint.
                let c = (dc + r_b) - r_a;
                let (r_a, r_b, inv_k) = if let Some(mass) = self.pin_mass {
                    (self.r_a0, self.r_b0, mass)
                } else {
                    (r_a, r_b, anchor_mass(m_a + m_b, i_a, i_b, r_a, r_b))
                };
                let va = sa.lin_vel + Vec2::new(-sa.ang_vel * r_a.y, sa.ang_vel * r_a.x);
                let vb = sb.lin_vel + Vec2::new(-sb.ang_vel * r_b.y, sb.ang_vel * r_b.x);
                let cdot = vb - va;
                let (bias, ms, is) = if use_bias {
                    (
                        c * (self.softness.mass_scale * self.softness.bias_rate),
                        self.softness.mass_scale,
                        self.softness.impulse_scale,
                    )
                } else {
                    (Vec2::ZERO, 1.0, 0.0)
                };
                let rhs = (cdot * ms) + bias;
                let impulse = (-inv_k.mul_vec2(rhs)) - (self.linear_impulse * is);
                self.linear_impulse += impulse;
                sa.lin_vel -= impulse * m_a;
                sa.ang_vel -= i_a * r_a.perp_dot(impulse);
                sb.lin_vel += impulse * m_b;
                sb.ang_vel += i_b * r_b.perp_dot(impulse);
            }
            JointKind2d::Distance {
                length,
                min_length,
                max_length,
                ..
            } => {
                let d = (dc + r_b) - r_a;
                let cur_len = d.length();
                let axis = if cur_len > 1.0e-6 {
                    d * (1.0 / cur_len)
                } else {
                    Vec2::X
                };
                let cr_a = r_a.perp_dot(axis);
                let cr_b = r_b.perp_dot(axis);
                let inv_mass = (m_a + m_b) + (i_a * cr_a * cr_a) + (i_b * cr_b * cr_b);
                if inv_mass <= 1.0e-20 {
                    return;
                }
                let eff_mass = 1.0 / inv_mass;
                let va = sa.lin_vel + Vec2::new(-sa.ang_vel * r_a.y, sa.ang_vel * r_a.x);
                let vb = sb.lin_vel + Vec2::new(-sb.ang_vel * r_b.y, sb.ang_vel * r_b.x);
                let cdot = axis.dot(vb - va);

                let (c, clamp_min, clamp_max) = if min_length >= max_length {
                    (cur_len - length, f32::NEG_INFINITY, f32::INFINITY)
                } else if cur_len < min_length {
                    (cur_len - min_length, 0.0, f32::INFINITY)
                } else if cur_len > max_length {
                    (cur_len - max_length, f32::NEG_INFINITY, 0.0)
                } else {
                    // Clamp to zero through the normal delta path to undo the applied impulse.
                    (0.0, 0.0, 0.0)
                };
                let (bias, ms, is) = if use_bias {
                    (
                        self.softness.mass_scale * self.softness.bias_rate * c,
                        self.softness.mass_scale,
                        self.softness.impulse_scale,
                    )
                } else {
                    (0.0, 1.0, 0.0)
                };
                let old_scalar = self.linear_impulse.x;
                let delta = (-eff_mass * (ms * cdot + bias)) - (is * old_scalar);
                let next_scalar = clamp_f32(old_scalar + delta, clamp_min, clamp_max);
                let applied = next_scalar - old_scalar;
                self.linear_impulse = Vec2::new(next_scalar, 0.0);
                let p = axis * applied;
                sa.lin_vel -= p * m_a;
                sa.ang_vel -= i_a * r_a.perp_dot(p);
                sb.lin_vel += p * m_b;
                sb.ang_vel += i_b * r_b.perp_dot(p);
            }
            JointKind2d::Weld {
                reference_angle, ..
            } => {
                // Angular weld row (branch-cut free at ±PI).
                let inv_i_sum = i_a + i_b;
                if inv_i_sum > 0.0 {
                    let axial_mass = 1.0 / inv_i_sum;
                    let cdot_ang = sb.ang_vel - sa.ang_vel;
                    let (bias, ms, is) = if use_bias {
                        let c_ang = relative_angle_error(
                            (sa.delta_rot * self.base_q_a).normalize(),
                            (sb.delta_rot * self.base_q_b).normalize(),
                            reference_angle,
                        );
                        (
                            self.softness.mass_scale * self.softness.bias_rate * c_ang,
                            self.softness.mass_scale,
                            self.softness.impulse_scale,
                        )
                    } else {
                        (0.0, 1.0, 0.0)
                    };
                    let d_ang =
                        (-axial_mass * (ms * cdot_ang + bias)) - (is * self.angular_impulse);
                    self.angular_impulse += d_ang;
                    sa.ang_vel -= i_a * d_ang;
                    sb.ang_vel += i_b * d_ang;
                }

                // Linear 2×2 weld row.
                let c = (dc + r_b) - r_a;
                let inv_k = anchor_mass(m_a + m_b, i_a, i_b, r_a, r_b);
                let va = sa.lin_vel + Vec2::new(-sa.ang_vel * r_a.y, sa.ang_vel * r_a.x);
                let vb = sb.lin_vel + Vec2::new(-sb.ang_vel * r_b.y, sb.ang_vel * r_b.x);
                let cdot = vb - va;
                let (bias, ms, is) = if use_bias {
                    (
                        c * (self.softness.mass_scale * self.softness.bias_rate),
                        self.softness.mass_scale,
                        self.softness.impulse_scale,
                    )
                } else {
                    (Vec2::ZERO, 1.0, 0.0)
                };
                let impulse = (-inv_k.mul_vec2((cdot * ms) + bias)) - (self.linear_impulse * is);
                self.linear_impulse += impulse;
                sa.lin_vel -= impulse * m_a;
                sa.ang_vel -= i_a * r_a.perp_dot(impulse);
                sb.lin_vel += impulse * m_b;
                sb.ang_vel += i_b * r_b.perp_dot(impulse);
            }
            JointKind2d::Prismatic {
                local_axis_a,
                reference_angle,
                enable_limit,
                lower_translation,
                upper_translation,
                enable_motor,
                motor_speed,
                max_motor_force,
                ..
            } => {
                let q_a = (sa.delta_rot * self.base_q_a).normalize();
                let axis = q_a.rotate(local_axis_a).normalize_or_zero();
                let perp = Vec2::new(-axis.y, axis.x);
                let d = (dc + r_b) - r_a;
                let (ms, is) = if use_bias {
                    (self.softness.mass_scale, self.softness.impulse_scale)
                } else {
                    (1.0, 0.0)
                };

                // Lock rotation (branch-cut free at ±PI).
                let inv_i_sum = i_a + i_b;
                if inv_i_sum > 0.0 {
                    let axial_mass = 1.0 / inv_i_sum;
                    let cdot_ang = sb.ang_vel - sa.ang_vel;
                    let bias = if use_bias {
                        let c_ang = relative_angle_error(
                            q_a,
                            (sb.delta_rot * self.base_q_b).normalize(),
                            reference_angle,
                        );
                        self.softness.mass_scale * self.softness.bias_rate * c_ang
                    } else {
                        0.0
                    };
                    let d_ang =
                        (-axial_mass * (ms * cdot_ang + bias)) - (is * self.angular_impulse);
                    self.angular_impulse += d_ang;
                    sa.ang_vel -= i_a * d_ang;
                    sb.ang_vel += i_b * d_ang;
                }

                // Lock perpendicular translation.
                let s1 = (d + r_a).perp_dot(perp);
                let s2 = r_b.perp_dot(perp);
                let k_perp = (m_a + m_b) + (i_a * s1 * s1) + (i_b * s2 * s2);
                if k_perp > 1.0e-20 {
                    let c_perp = perp.dot(d);
                    let cdot_perp =
                        perp.dot(sb.lin_vel - sa.lin_vel) + (s2 * sb.ang_vel) - (s1 * sa.ang_vel);
                    let bias = if use_bias {
                        self.softness.mass_scale * self.softness.bias_rate * c_perp
                    } else {
                        0.0
                    };
                    let old_p = self.linear_impulse.x;
                    let dp = (-(1.0 / k_perp) * (ms * cdot_perp + bias)) - (is * old_p);
                    self.linear_impulse.x = old_p + dp;
                    self.linear_impulse.y = 0.0;
                    let p = perp * dp;
                    sa.lin_vel -= p * m_a;
                    sa.ang_vel -= i_a * s1 * dp;
                    sb.lin_vel += p * m_b;
                    sb.ang_vel += i_b * s2 * dp;
                }

                // Motor and limits along slide axis.
                let a1 = (d + r_a).perp_dot(axis);
                let a2 = r_b.perp_dot(axis);
                let k_axis = (m_a + m_b) + (i_a * a1 * a1) + (i_b * a2 * a2);
                if k_axis > 1.0e-20 {
                    let axis_mass = 1.0 / k_axis;
                    if enable_motor {
                        let cdot = axis.dot(sb.lin_vel - sa.lin_vel) + (a2 * sb.ang_vel)
                            - (a1 * sa.ang_vel)
                            - motor_speed;
                        let old = self.motor_impulse;
                        let max_imp = max_motor_force * h;
                        self.motor_impulse = clamp_f32(old - axis_mass * cdot, -max_imp, max_imp);
                        let dp = self.motor_impulse - old;
                        let p = axis * dp;
                        sa.lin_vel -= p * m_a;
                        sa.ang_vel -= i_a * a1 * dp;
                        sb.lin_vel += p * m_b;
                        sb.ang_vel += i_b * a2 * dp;
                    }
                    if enable_limit {
                        let trans = axis.dot(d);
                        let cdot = axis.dot(sb.lin_vel - sa.lin_vel) + (a2 * sb.ang_vel)
                            - (a1 * sa.ang_vel);
                        if lower_translation >= upper_translation {
                            let c = trans - lower_translation;
                            let bias = if use_bias {
                                self.softness.mass_scale * self.softness.bias_rate * c
                            } else {
                                0.0
                            };
                            let old = self.limit_impulse;
                            let dp = (-axis_mass * (ms * cdot + bias)) - (is * old);
                            self.limit_impulse = old + dp;
                            let p = axis * dp;
                            sa.lin_vel -= p * m_a;
                            sa.ang_vel -= i_a * a1 * dp;
                            sb.lin_vel += p * m_b;
                            sb.ang_vel += i_b * a2 * dp;
                        } else if trans <= lower_translation {
                            let c = trans - lower_translation;
                            let bias = if use_bias {
                                self.softness.mass_scale * self.softness.bias_rate * c
                            } else {
                                0.0
                            };
                            let old = self.limit_impulse;
                            let next =
                                max_f32(old - (axis_mass * (ms * cdot + bias)) - (is * old), 0.0);
                            let dp = next - old;
                            self.limit_impulse = next;
                            let p = axis * dp;
                            sa.lin_vel -= p * m_a;
                            sa.ang_vel -= i_a * a1 * dp;
                            sb.lin_vel += p * m_b;
                            sb.ang_vel += i_b * a2 * dp;
                        } else if trans >= upper_translation {
                            let c = trans - upper_translation;
                            let bias = if use_bias {
                                self.softness.mass_scale * self.softness.bias_rate * c
                            } else {
                                0.0
                            };
                            let old = self.limit_impulse;
                            let next = clamp_f32(
                                old - (axis_mass * (ms * cdot + bias)) - (is * old),
                                f32::NEG_INFINITY,
                                0.0,
                            );
                            let dp = next - old;
                            self.limit_impulse = next;
                            let p = axis * dp;
                            sa.lin_vel -= p * m_a;
                            sa.ang_vel -= i_a * a1 * dp;
                            sb.lin_vel += p * m_b;
                            sb.ang_vel += i_b * a2 * dp;
                        } else {
                            let dp = -self.limit_impulse;
                            let p = axis * dp;
                            sa.lin_vel -= p * m_a;
                            sa.ang_vel -= i_a * a1 * dp;
                            sb.lin_vel += p * m_b;
                            sb.ang_vel += i_b * a2 * dp;
                            self.limit_impulse = 0.0;
                        }
                    }
                }
            }
            JointKind2d::Motor {
                angular_offset,
                max_force,
                max_torque,
                correction_factor,
                ..
            } => {
                // Position/angle drive motors only run on the biased pass; skipping the unbiased
                // relaxation pass prevents the motor from braking its own target velocity to zero.
                if !use_bias {
                    return;
                }
                // Full 2×2 coupled body-origin linear motor with lever arms `r_a` and `r_b`.
                let lin_err = (dc + r_b) - r_a;
                let inv_k = anchor_mass(m_a + m_b, i_a, i_b, r_a, r_b);
                if max_force > 0.0 && (inv_k.xx > 0.0 || inv_k.yy > 0.0) {
                    let bias = lin_err * (correction_factor / h);
                    let va = sa.lin_vel + Vec2::new(-sa.ang_vel * r_a.y, sa.ang_vel * r_a.x);
                    let vb = sb.lin_vel + Vec2::new(-sb.ang_vel * r_b.y, sb.ang_vel * r_b.x);
                    let cdot = (vb - va) + bias;
                    let old = self.linear_impulse;
                    let mut next = old - inv_k.mul_vec2(cdot);
                    let max_imp = max_force * h;
                    let len = next.length();
                    if len > max_imp && len > 1.0e-20 {
                        next = next * (max_imp / len);
                    }
                    let dp = next - old;
                    self.linear_impulse = next;
                    sa.lin_vel -= dp * m_a;
                    sa.ang_vel -= i_a * r_a.perp_dot(dp);
                    sb.lin_vel += dp * m_b;
                    sb.ang_vel += i_b * r_b.perp_dot(dp);
                }
                let inv_i = i_a + i_b;
                if inv_i > 1.0e-20 && max_torque > 0.0 {
                    let ang_err = relative_angle_error(
                        (sa.delta_rot * self.base_q_a).normalize(),
                        (sb.delta_rot * self.base_q_b).normalize(),
                        angular_offset,
                    );
                    let bias = (correction_factor / h) * ang_err;
                    let cdot = (sb.ang_vel - sa.ang_vel) + bias;
                    let old = self.angular_impulse;
                    let max_imp = max_torque * h;
                    let next = clamp_f32(old - (cdot / inv_i), -max_imp, max_imp);
                    let dp = next - old;
                    self.angular_impulse = next;
                    sa.ang_vel -= i_a * dp;
                    sb.ang_vel += i_b * dp;
                }
            }
        }
    }

    pub fn store_into(&self, record: &mut JointRecord2d) {
        record.linear_impulse = Vec2::new(
            flush_subnormal_f32(self.linear_impulse.x),
            flush_subnormal_f32(self.linear_impulse.y),
        );
        record.angular_impulse = flush_subnormal_f32(self.angular_impulse);
        record.motor_impulse = flush_subnormal_f32(self.motor_impulse);
        record.limit_impulse = flush_subnormal_f32(self.limit_impulse);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    const H: f32 = 1.0 / 60.0;
    fn limits() -> [JointKind2d; 3] {
        [
            JointKind2d::Distance {
                local_anchor_a: Vec2::ZERO,
                local_anchor_b: Vec2::ZERO,
                length: 1.5,
                min_length: 1.0,
                max_length: 2.0,
            },
            JointKind2d::Revolute {
                local_anchor_a: Vec2::ZERO,
                local_anchor_b: Vec2::ZERO,
                reference_angle: 0.0,
                enable_limit: true,
                lower_angle: 1.0,
                upper_angle: 2.0,
                enable_motor: false,
                motor_speed: 0.0,
                max_motor_torque: 0.0,
            },
            JointKind2d::Prismatic {
                local_anchor_a: Vec2::ZERO,
                local_anchor_b: Vec2::ZERO,
                reference_angle: 0.0,
                local_axis_a: Vec2::X,
                enable_limit: true,
                lower_translation: 1.0,
                upper_translation: 2.0,
                enable_motor: false,
                motor_speed: 0.0,
                max_motor_force: 0.0,
            },
        ]
    }
    fn cached(kind: JointKind2d, value: f32, teleported: bool) -> PreparedJoint2d {
        let mut record = JointRecord2d::default();
        record.desc.kind = kind;
        if matches!(kind, JointKind2d::Distance { .. }) {
            record.linear_impulse.x = -1.0;
        } else {
            record.limit_impulse = -1.0;
        }
        let mut b = BodyData2d {
            inv_mass: 1.0,
            inv_inertia: 1.0,
            teleported,
            ..Default::default()
        };
        if matches!(kind, JointKind2d::Revolute { .. }) {
            b.transform.q = Rot2::from_radians(value);
        } else {
            b.world_center = Vec2::X * value;
        }
        PreparedJoint2d::prepare(0, &record, &BodyData2d::default(), &b, 0, 1, H, 1.0)
    }
    #[test]
    fn inactive_or_teleported_joint_skips_stale_warm_start() {
        for kind in limits() {
            for (value, teleported) in [(1.5, true), (1.5, false), (2.1, true), (0.9, false)] {
                let mut joint = cached(kind, value, teleported);
                let mut b = BodyState2d::default();
                joint.warm_start(&mut BodyState2d::default(), &mut b);
                assert_eq!((b.lin_vel, b.ang_vel), (Vec2::ZERO, 0.0), "{kind:?}");
                assert_eq!((joint.linear_impulse.x, joint.limit_impulse), (0.0, 0.0));
            }
        }
    }
    #[test]
    fn release_after_integration_reverses_applied_warm_start() {
        for kind in limits() {
            let mut joint = cached(kind, 2.1, false);
            let mut a = BodyState2d::default();
            let mut b = BodyState2d::default();
            joint.warm_start(&mut a, &mut b);
            if matches!(kind, JointKind2d::Revolute { .. }) {
                assert_eq!(b.ang_vel, -1.0);
                b.delta_rot = Rot2::from_radians(-0.6);
            } else {
                assert_eq!(b.lin_vel.x, -1.0);
                b.delta_pos = -Vec2::X * 0.6;
            }
            joint.solve(&mut a, &mut b, H, false);
            assert_eq!((b.lin_vel, b.ang_vel), (Vec2::ZERO, 0.0), "{kind:?}");
            assert_eq!((joint.linear_impulse.x, joint.limit_impulse), (0.0, 0.0));
        }
    }
}
