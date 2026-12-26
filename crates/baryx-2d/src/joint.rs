//! 2D TGS Soft impulse joints (`Revolute`, `Distance`, `Weld`, `Prismatic`, `Motor`, `Wheel`,
//! `Filter`, `Mover`, `Pogo`) and optional unified springs (ADR-0007).

use baryx_core::solver_sets::Softness;
use baryx_foundation::error::PhysicsError;
use baryx_foundation::id::BodyId;
use baryx_foundation::math::{
    Rot2, SUBNORMAL_FLUSH_THRESHOLD, SymMat2, Vec2, abs_f32, atan2, clamp_f32, flush_subnormal_f32,
    max_f32, max_f64, sqrt_f64,
};
use core::f32::consts::TAU;

use crate::body::{BodyData2d, BodyState2d};

/// Optional unified spring drive attachable to [`JointKind2d::Revolute`],
/// [`JointKind2d::Prismatic`], or [`JointKind2d::Distance`] without breaking existing joint
/// descriptors or v0.3 binary frames when omitted.
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct JointSpring2d {
    /// Spring frequency in Hz (`> 0.0` enables the spring; `0.0` disables it).
    pub hertz: f32,
    /// Dimensionless damping ratio `zeta >= 0.0` (`1.0` = critically damped).
    pub damping_ratio: f32,
    /// Target angle (radians for `Revolute`), slide translation (m for `Prismatic`), or rest
    /// length (m for `Distance`).
    pub target: f32,
    /// Optional maximum spring torque (N*m for `Revolute`) or force (N for `Prismatic`/`Distance`).
    /// `None` leaves spring effort unbounded.
    pub max_effort: Option<f32>,
}

impl JointSpring2d {
    /// Creates an unbounded spring with frequency `hertz`, damping ratio `damping_ratio`, and
    /// rest `target`.
    #[inline]
    pub const fn new(hertz: f32, damping_ratio: f32, target: f32) -> Self {
        Self {
            hertz,
            damping_ratio,
            target,
            max_effort: None,
        }
    }

    /// Sets an upper bound on spring force (N) or torque (N*m).
    #[inline]
    pub const fn with_max_effort(mut self, max_effort: f32) -> Self {
        self.max_effort = Some(max_effort);
        self
    }

    pub(crate) fn validate(&self, is_distance: bool) -> Result<(), PhysicsError> {
        if !self.hertz.is_finite() || !self.damping_ratio.is_finite() || !self.target.is_finite() {
            return Err(PhysicsError::NonFinite);
        }
        if self.hertz < 0.0 || self.damping_ratio < 0.0 || (is_distance && self.target < 0.0) {
            return Err(PhysicsError::InvalidParameter);
        }
        if let Some(limit) = self.max_effort {
            if !limit.is_finite() {
                return Err(PhysicsError::NonFinite);
            }
            if limit < 0.0 {
                return Err(PhysicsError::InvalidParameter);
            }
        }
        Ok(())
    }
}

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
        /// Spring rest length or fixed distance when `min_length == max_length`.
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
        /// Per-frame position error gain factor (`0.0..=1.0`, default `0.3`).
        correction_factor: f32,
    },
    /// Suspension wheel joint constraining body B along body A's `local_axis_a` with a damped
    /// linear suspension spring, optional linear limits, and free wheel rotation with an optional
    /// rotational motor (matching Box2D v3 `b2WheelJoint`).
    Wheel {
        /// Anchor point in body A's local frame.
        local_anchor_a: Vec2,
        /// Anchor point in body B's local frame.
        local_anchor_b: Vec2,
        /// Unit suspension axis in body A's local frame.
        local_axis_a: Vec2,
        /// Enable linear suspension limits `[lower_translation, upper_translation]`.
        enable_limit: bool,
        /// Lower translation bound along `local_axis_a` (m).
        lower_translation: f32,
        /// Upper translation bound along `local_axis_a` (m).
        upper_translation: f32,
        /// Enable rotational wheel motor.
        enable_motor: bool,
        /// Target relative angular velocity (rad/s).
        motor_speed: f32,
        /// Maximum wheel motor torque (N*m).
        max_motor_torque: f32,
        /// Suspension spring frequency in Hz (`0.0` disables the spring).
        spring_hertz: f32,
        /// Suspension spring damping ratio `zeta >= 0.0`.
        spring_damping_ratio: f32,
    },
    /// Collision-filter joint disabling contact between `body_a` and `body_b` while keeping them
    /// in the same simulation island (0 solver constraint rows, `collide_connected = false`).
    Filter,
    /// Dynamic character linear velocity drive applying per-axis force-capped impulses along
    /// world X and Y (leaving axes with `max_force == 0.0` completely free for gravity/jumping).
    Mover {
        /// Target relative linear velocity `v_b - v_a` (m/s).
        target_linear_velocity: Vec2,
        /// Per-axis maximum drive force `(max_fx, max_fy)` in Newtons (`>= 0.0`).
        max_force: Vec2,
    },
    /// Floating pogo/hover suspension spring maintaining `rest_length` along body A's
    /// `local_axis_a` while leaving perpendicular motion and rotation free.
    Pogo {
        /// Anchor point in body A's local frame.
        local_anchor_a: Vec2,
        /// Anchor point in body B's local frame.
        local_anchor_b: Vec2,
        /// Unit suspension axis in body A's local frame.
        local_axis_a: Vec2,
        /// Target equilibrium distance along `local_axis_a` (m, `>= 0.0`).
        rest_length: f32,
        /// Suspension spring frequency in Hz (`0.0` = rigid rest-length constraint).
        spring_hertz: f32,
        /// Suspension spring damping ratio `zeta >= 0.0`.
        spring_damping_ratio: f32,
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

/// A [JointDesc2d] with optional reaction limits. Kept separate so existing
/// exhaustive descriptor literals remain valid. Both forms can be passed to create_joint.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct BreakableJointDesc2d {
    /// Joint geometry and drive parameters.
    pub joint: JointDesc2d,
    /// Maximum force in newtons, or no force limit.
    pub break_force: Option<f32>,
    /// Maximum torque in newton metres, or no torque limit.
    pub break_torque: Option<f32>,
}
impl core::ops::Deref for BreakableJointDesc2d {
    type Target = JointDesc2d;
    fn deref(&self) -> &JointDesc2d {
        &self.joint
    }
}
impl core::ops::DerefMut for BreakableJointDesc2d {
    fn deref_mut(&mut self) -> &mut JointDesc2d {
        &mut self.joint
    }
}
impl From<JointDesc2d> for BreakableJointDesc2d {
    fn from(joint: JointDesc2d) -> Self {
        Self {
            joint,
            break_force: None,
            break_torque: None,
        }
    }
}
impl BreakableJointDesc2d {
    /// Whether either threshold is configured.
    pub fn breakable(&self) -> bool {
        self.break_force.is_some() || self.break_torque.is_some()
    }
    /// Set the force limit in newtons.
    pub fn with_break_force(mut self, force: f32) -> Self {
        self.break_force = Some(force);
        self
    }
    /// Set the torque limit in newton metres.
    pub fn with_break_torque(mut self, torque: f32) -> Self {
        self.break_torque = Some(torque);
        self
    }
    pub(crate) fn validate_limits(&self) -> Result<(), baryx_foundation::error::PhysicsError> {
        use baryx_foundation::error::PhysicsError;
        for x in [self.break_force, self.break_torque].into_iter().flatten() {
            if !x.is_finite() {
                return Err(PhysicsError::NonFinite);
            }
            if x <= 0. {
                return Err(PhysicsError::InvalidParameter);
            }
        }
        Ok(())
    }
}
impl JointDesc2d {
    /// Plain descriptors have no reaction limits.
    pub fn breakable(&self) -> bool {
        false
    }
    /// Add a force limit in newtons, validated at creation.
    pub fn with_break_force(self, force: f32) -> BreakableJointDesc2d {
        BreakableJointDesc2d::from(self).with_break_force(force)
    }
    /// Add a torque limit in newton metres, validated at creation.
    pub fn with_break_torque(self, torque: f32) -> BreakableJointDesc2d {
        BreakableJointDesc2d::from(self).with_break_torque(torque)
    }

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

    /// Creates a prismatic (slider) joint descriptor along `local_axis_a`.
    #[inline]
    pub fn prismatic(
        body_a: BodyId,
        body_b: BodyId,
        local_anchor_a: Vec2,
        local_anchor_b: Vec2,
        local_axis_a: Vec2,
    ) -> Self {
        Self {
            body_a,
            body_b,
            kind: JointKind2d::Prismatic {
                local_anchor_a,
                local_anchor_b,
                local_axis_a,
                reference_angle: 0.0,
                enable_limit: false,
                lower_translation: 0.0,
                upper_translation: 0.0,
                enable_motor: false,
                motor_speed: 0.0,
                max_motor_force: 0.0,
            },
            hertz: 0.0,
            damping_ratio: 1.0,
            collide_connected: false,
            user_data: 0,
        }
    }

    /// Creates a wheel suspension joint descriptor along `local_axis_a` with default 4 Hz spring.
    #[inline]
    pub fn wheel(
        body_a: BodyId,
        body_b: BodyId,
        local_anchor_a: Vec2,
        local_anchor_b: Vec2,
        local_axis_a: Vec2,
    ) -> Self {
        Self {
            body_a,
            body_b,
            kind: JointKind2d::Wheel {
                local_anchor_a,
                local_anchor_b,
                local_axis_a,
                enable_limit: false,
                lower_translation: 0.0,
                upper_translation: 0.0,
                enable_motor: false,
                motor_speed: 0.0,
                max_motor_torque: 0.0,
                spring_hertz: 4.0,
                spring_damping_ratio: 0.7,
            },
            hertz: 0.0,
            damping_ratio: 1.0,
            collide_connected: false,
            user_data: 0,
        }
    }

    /// Creates a zero-row filter joint disabling collision between `body_a` and `body_b` while
    /// keeping them in the same simulation island.
    #[inline]
    pub fn filter(body_a: BodyId, body_b: BodyId) -> Self {
        Self {
            body_a,
            body_b,
            kind: JointKind2d::Filter,
            hertz: 0.0,
            damping_ratio: 1.0,
            collide_connected: false,
            user_data: 0,
        }
    }

    /// Creates a per-axis force-capped linear velocity mover joint for dynamic characters.
    #[inline]
    pub fn mover(
        body_a: BodyId,
        body_b: BodyId,
        target_linear_velocity: Vec2,
        max_force: Vec2,
    ) -> Self {
        Self {
            body_a,
            body_b,
            kind: JointKind2d::Mover {
                target_linear_velocity,
                max_force,
            },
            hertz: 0.0,
            damping_ratio: 1.0,
            collide_connected: false,
            user_data: 0,
        }
    }

    /// Creates a floating pogo suspension spring along `local_axis_a`.
    #[inline]
    #[allow(clippy::too_many_arguments)]
    pub fn pogo(
        body_a: BodyId,
        body_b: BodyId,
        local_anchor_a: Vec2,
        local_anchor_b: Vec2,
        local_axis_a: Vec2,
        rest_length: f32,
        spring_hertz: f32,
        spring_damping_ratio: f32,
    ) -> Self {
        Self {
            body_a,
            body_b,
            kind: JointKind2d::Pogo {
                local_anchor_a,
                local_anchor_b,
                local_axis_a,
                rest_length,
                spring_hertz,
                spring_damping_ratio,
            },
            hertz: 0.0,
            damping_ratio: 1.0,
            collide_connected: false,
            user_data: 0,
        }
    }

    /// Returns `true` if this joint has an active motor drive or unresolved positional/limit
    /// residual beyond `tol` that must keep its island awake.
    pub(crate) fn prevents_sleep(&self, ba: &BodyData2d, bb: &BodyData2d, tol: f32) -> bool {
        let (pa, qa) = (ba.transform.p, ba.transform.q);
        let (pb, qb) = (bb.transform.p, bb.transform.q);
        let tol_sq = tol * tol;
        match self.kind {
            JointKind2d::Revolute {
                local_anchor_a,
                local_anchor_b,
                reference_angle,
                enable_limit,
                lower_angle,
                upper_angle,
                enable_motor,
                motor_speed,
                max_motor_torque,
            } => {
                let gap = (pb + qb.rotate(local_anchor_b)) - (pa + qa.rotate(local_anchor_a));
                if gap.length_squared() > tol_sq {
                    return true;
                }
                if enable_motor && motor_speed != 0.0 && max_motor_torque > 0.0 {
                    return true;
                }
                if enable_limit {
                    if lower_angle == upper_angle {
                        if abs_f32(relative_angle_error(qa, qb, reference_angle + lower_angle))
                            > tol
                        {
                            return true;
                        }
                    } else {
                        let angle = relative_angle_error(qa, qb, reference_angle);
                        let (lo, hi) = angular_limit_gaps(angle, lower_angle, upper_angle);
                        if lo < -tol || hi < -tol {
                            return true;
                        }
                    }
                }
                false
            }
            JointKind2d::Distance {
                local_anchor_a,
                local_anchor_b,
                length,
                min_length,
                max_length,
            } => {
                let dist =
                    ((pb + qb.rotate(local_anchor_b)) - (pa + qa.rotate(local_anchor_a))).length();
                if min_length >= max_length {
                    abs_f32(dist - length) > tol
                } else {
                    dist < (min_length - tol) || dist > (max_length + tol)
                }
            }
            JointKind2d::Weld {
                local_anchor_a,
                local_anchor_b,
                reference_angle,
            } => {
                let gap = (pb + qb.rotate(local_anchor_b)) - (pa + qa.rotate(local_anchor_a));
                gap.length_squared() > tol_sq
                    || abs_f32(relative_angle_error(qa, qb, reference_angle)) > tol
            }
            JointKind2d::Prismatic {
                local_anchor_a,
                local_anchor_b,
                local_axis_a,
                reference_angle,
                enable_limit,
                lower_translation,
                upper_translation,
                enable_motor,
                motor_speed,
                max_motor_force,
            } => {
                let d = (pb + qb.rotate(local_anchor_b)) - (pa + qa.rotate(local_anchor_a));
                let axis = qa.rotate(local_axis_a).normalize_or_zero();
                let perp = Vec2::new(-axis.y, axis.x);
                if abs_f32(perp.dot(d)) > tol
                    || abs_f32(relative_angle_error(qa, qb, reference_angle)) > tol
                {
                    return true;
                }
                if enable_motor && motor_speed != 0.0 && max_motor_force > 0.0 {
                    return true;
                }
                if enable_limit {
                    let trans = axis.dot(d);
                    if trans < (lower_translation - tol) || trans > (upper_translation + tol) {
                        return true;
                    }
                }
                false
            }
            JointKind2d::Motor {
                linear_offset,
                angular_offset,
                max_force,
                max_torque,
                correction_factor,
            } => {
                if correction_factor <= 0.0 {
                    return false;
                }
                let lin_err = pb - (pa + qa.rotate(linear_offset));
                let ang_err = abs_f32(relative_angle_error(qa, qb, angular_offset));
                (max_force > 0.0 && lin_err.length_squared() > tol_sq)
                    || (max_torque > 0.0 && ang_err > tol)
            }
            JointKind2d::Wheel {
                local_anchor_a,
                local_anchor_b,
                local_axis_a,
                enable_limit,
                lower_translation,
                upper_translation,
                enable_motor,
                motor_speed,
                max_motor_torque,
                ..
            } => {
                let d = (pb + qb.rotate(local_anchor_b)) - (pa + qa.rotate(local_anchor_a));
                let axis = qa.rotate(local_axis_a).normalize_or_zero();
                let perp = Vec2::new(-axis.y, axis.x);
                if abs_f32(perp.dot(d)) > tol {
                    return true;
                }
                if enable_motor && motor_speed != 0.0 && max_motor_torque > 0.0 {
                    return true;
                }
                if enable_limit {
                    let trans = axis.dot(d);
                    if trans < (lower_translation - tol) || trans > (upper_translation + tol) {
                        return true;
                    }
                }
                false
            }
            JointKind2d::Filter => false,
            JointKind2d::Mover {
                target_linear_velocity,
                max_force,
            } => {
                (max_force.x > 0.0 && target_linear_velocity.x != 0.0)
                    || (max_force.y > 0.0 && target_linear_velocity.y != 0.0)
            }
            JointKind2d::Pogo {
                local_anchor_a,
                local_anchor_b,
                local_axis_a,
                rest_length,
                spring_hertz,
                ..
            } => {
                if spring_hertz == 0.0 {
                    let d = (pb + qb.rotate(local_anchor_b)) - (pa + qa.rotate(local_anchor_a));
                    let axis = qa.rotate(local_axis_a).normalize_or_zero();
                    abs_f32(axis.dot(d) - rest_length) > tol
                } else {
                    false
                }
            }
        }
    }
}

impl JointKind2d {
    pub(crate) fn clear_disabled_motors(
        self,
        linear: &mut Vec2,
        angular: &mut f32,
        motor: &mut f32,
    ) {
        match self {
            Self::Revolute {
                enable_motor,
                max_motor_torque: cap,
                ..
            }
            | Self::Prismatic {
                enable_motor,
                max_motor_force: cap,
                ..
            }
            | Self::Wheel {
                enable_motor,
                max_motor_torque: cap,
                ..
            } if !enable_motor || cap <= 0. => *motor = 0.,
            Self::Motor {
                max_force,
                max_torque,
                ..
            } => {
                if max_force <= 0. {
                    *linear = Vec2::ZERO;
                }
                if max_torque <= 0. {
                    *angular = 0.;
                }
            }
            _ => {}
        }
    }
    pub(crate) fn ranged_distance(self) -> Option<f32> {
        match self {
            Self::Distance {
                length,
                min_length,
                max_length,
                ..
            } if min_length < max_length => Some(length),
            _ => None,
        }
    }
}

/// Flat Tier-1 POD persistent joint state indexed by `JointId.index`.
#[derive(Copy, Clone, Debug, PartialEq)]
pub(crate) struct JointRecord2d {
    /// Whether this joint slot is alive.
    pub alive: bool,
    /// Joint definition.
    pub desc: BreakableJointDesc2d,
    /// Optional unified spring overlay (for `Revolute`, `Prismatic`, or `Distance`).
    pub spring: Option<JointSpring2d>,
    /// Cached linear warm-start impulse.
    pub linear_impulse: Vec2,
    /// Cached angular/weld warm-start impulse.
    pub angular_impulse: f32,
    /// Cached motor warm-start impulse.
    pub motor_impulse: f32,
    /// Cached limit warm-start impulse.
    pub limit_impulse: f32,
    /// Cached unified spring warm-start impulse.
    pub spring_impulse: f32,
}

impl Default for JointRecord2d {
    fn default() -> Self {
        Self {
            alive: false,
            desc: JointDesc2d::revolute(BodyId::NULL, BodyId::NULL, Vec2::ZERO, Vec2::ZERO).into(),
            spring: None,
            linear_impulse: Vec2::ZERO,
            angular_impulse: 0.0,
            motor_impulse: 0.0,
            limit_impulse: 0.0,
            spring_impulse: 0.0,
        }
    }
}

/// Worker-local reaction maxima. Cleared on prepare, independent of warm starts.
#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct ReactionPeak {
    pub enabled: bool,
    pub force: f64,
    pub torque: f64,
    pub force_impulse: f64,
    pub torque_impulse: f64,
    pub h: f32,
}
impl ReactionPeak {
    pub fn new(desc: &BreakableJointDesc2d) -> Self {
        Self {
            enabled: desc.breakable(),
            ..Self::default()
        }
    }
    pub fn record(&mut self, p: Vec2, t: f32, h: f32) {
        // Widen before squaring and keep each finite peak independent of the other channel.
        let (x, y, h64) = (f64::from(p.x), f64::from(p.y), f64::from(h));
        let force_imp = sqrt_f64(x * x + y * y);
        let torque_imp = f64::from(abs_f32(t));
        let force = force_imp / h64;
        let torque = torque_imp / h64;
        // Preserve the simulation's software flush without narrowing a large peak.
        let floor = f64::from(SUBNORMAL_FLUSH_THRESHOLD);
        self.h = h;
        if force.is_finite() && force >= floor && force > self.force {
            self.force = force;
            self.force_impulse = force_imp;
        }
        if torque.is_finite() && torque >= floor && torque > self.torque {
            self.torque = torque;
            self.torque_impulse = torque_imp;
        }
    }
    /// Compares peak linear reaction against `limit` without 1-ULP `f32(limit * h) / h`
    /// false-positives when a force-capped joint saturates at exact `max_force == break_force`,
    /// while preserving `f64` overflow protection for extreme reactions.
    pub fn exceeds_force(self, limit: f32) -> bool {
        let lim64 = f64::from(limit);
        if self.force <= lim64 {
            return false;
        }
        if self.h > 0.0 {
            let lim_imp_f32 = limit * self.h;
            if lim_imp_f32.is_finite() && lim_imp_f32 > 0.0 {
                let threshold_imp = max_f64(lim64 * f64::from(self.h), f64::from(lim_imp_f32));
                return self.force_impulse > threshold_imp;
            }
        }
        true
    }
    /// Compares peak angular reaction against `limit` without 1-ULP `f32(limit * h) / h`
    /// false-positives when a torque-capped drive saturates at exact `max_torque == break_torque`,
    /// while preserving `f64` overflow protection for extreme reactions.
    pub fn exceeds_torque(self, limit: f32) -> bool {
        let lim64 = f64::from(limit);
        if self.torque <= lim64 {
            return false;
        }
        if self.h > 0.0 {
            let lim_imp_f32 = limit * self.h;
            if lim_imp_f32.is_finite() && lim_imp_f32 > 0.0 {
                let threshold_imp = max_f64(lim64 * f64::from(self.h), f64::from(lim_imp_f32));
                return self.torque_impulse > threshold_imp;
            }
        }
        true
    }
}

/// Transient substep-prepared 2D joint data.
#[derive(Copy, Clone, Debug)]
pub(crate) struct PreparedJoint2d {
    pub joint_index: u32,
    pub peak: ReactionPeak,
    pub encoded_a: u32,
    pub encoded_b: u32,
    pub inv_mass_a: f32,
    pub inv_mass_b: f32,
    pub inv_i_a: f32,
    pub inv_i_b: f32,
    pub r_a0: Vec2,
    pub r_b0: Vec2,
    pub base_delta_c: Vec2,
    pub base_q_a: Rot2,
    pub base_q_b: Rot2,
    pub softness: Softness,
    pub is_soft: bool,
    pub kind: JointKind2d,
    pub spring: Option<JointSpring2d>,
    pub spring_softness: Softness,
    pub wheel_spring_softness: Softness,
    pub linear_impulse: Vec2,
    pub angular_impulse: f32,
    pub motor_impulse: f32,
    pub limit_impulse: f32,
    pub spring_impulse: f32,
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

/// Signed distances `(above_lower, below_upper)` from angular limits `[l, u]` (supporting
/// branch-cut straddling when `l > u`). Both values are `>= 0.0` strictly inside the allowed arc.
#[inline(always)]
pub(crate) fn angular_limit_gaps(x: f32, l: f32, u: f32) -> (f32, f32) {
    let width = if l > u { (u - l) + TAU } else { u - l };
    let mut d = x - l;
    if d < 0.0 {
        d += TAU;
    }
    if d > width && (TAU - d) < (d - width) {
        d -= TAU;
    }
    (d, width - d)
}

// A unilateral cache is valid only on the side that generated its sign.
fn active_limit(impulse: f32, value: f32, lower: f32, upper: f32) -> bool {
    lower >= upper || (value <= lower && impulse >= 0.0) || (value >= upper && impulse <= 0.0)
}

fn active_angular_limit(impulse: f32, angle: f32, lower: f32, upper: f32) -> bool {
    if lower == upper {
        return true;
    }
    let (lo, hi) = angular_limit_gaps(angle, lower, upper);
    (lo <= 0.0 && impulse >= 0.0) || (hi <= 0.0 && impulse <= 0.0)
}

// Wide pin batches keep only unconstrained rigid revolute joints without an attached spring.
// Both the wide kernel and the serial overflow path rotate lever arms per substep and share the
// exact same 2x2 effective-mass inverse.
pub(crate) fn rigid_pin(record: &JointRecord2d) -> bool {
    record.desc.hertz == 0.0
        && record.spring.is_none()
        && matches!(
            record.desc.kind,
            JointKind2d::Revolute {
                enable_limit: false,
                enable_motor: false,
                ..
            }
        )
}

#[inline]
pub(crate) fn anchor_mass(m: f32, i_a: f32, i_b: f32, r_a: Vec2, r_b: Vec2) -> SymMat2 {
    fast_anchor_mass(m, i_a, i_b, r_a, r_b)
        .unwrap_or_else(|| anchor_mass_f64(m, i_a, i_b, r_a, r_b))
}

#[inline]
fn fast_anchor_mass(m: f32, i_a: f32, i_b: f32, r_a: Vec2, r_b: Vec2) -> Option<SymMat2> {
    let kxx = (m + ((r_a.y * r_a.y) * i_a)) + ((r_b.y * r_b.y) * i_b);
    let kxy = (-(r_a.x * r_a.y) * i_a) - ((r_b.x * r_b.y) * i_b);
    let kyy = (m + ((r_a.x * r_a.x) * i_a)) + ((r_b.x * r_b.x) * i_b);
    let scale = max_f32(kxx, kyy);
    if scale > 0.0 && scale.is_finite() {
        let inv_s = 1.0 / scale;
        let xx = kxx * inv_s;
        let xy = kxy * inv_s;
        let yy = kyy * inv_s;
        let det = (xx * yy) - (xy * xy);
        if det > 1.0e-5 && det.is_finite() {
            let inv_det = inv_s / det;
            return Some(SymMat2 {
                xx: yy * inv_det,
                xy: (-xy) * inv_det,
                yy: xx * inv_det,
            });
        }
    }
    None
}

// Rounding K before inversion can reverse the determinant's sign.
pub(crate) fn anchor_mass_f64(inv_m: f32, ia: f32, ib: f32, ra: Vec2, rb: Vec2) -> SymMat2 {
    let [xx, xy, yy] = anchor_coefficients(inv_m, ia, ib, ra, rb);
    SymMat2 {
        xx: xx as f32,
        xy: xy as f32,
        yy: yy as f32,
    }
}

fn anchor_coefficients(inv_m: f32, ia: f32, ib: f32, ra: Vec2, rb: Vec2) -> [f64; 3] {
    let (m, ia, ib) = (inv_m as f64, ia as f64, ib as f64);
    let (ax, ay, bx, by) = (ra.x as f64, ra.y as f64, rb.x as f64, rb.y as f64);
    let xx = m + ay * ay * ia + by * by * ib;
    let xy = -ax * ay * ia - bx * by * ib;
    let yy = m + ax * ax * ia + bx * bx * ib;
    let trace = xx + yy;
    if trace <= 0.0 || !trace.is_finite() {
        return [0.; 3];
    }
    let det = xx * yy - xy * xy;
    let (xx, xy, yy, divisor) = if det > 1.0e-12 * trace * trace {
        (yy, -xy, xx, det)
    } else {
        // Rank-one PSD pseudoinverse.
        (xx, xy, yy, trace * trace)
    };
    [xx / divisor, xy / divisor, yy / divisor]
}

// A long arm amplifies even one ulp in the transverse component. Keep the
// same inverse in f64 through both dot products and the torque calculation.
pub(crate) fn anchor_impulse_f64(
    m: f32,
    ia: f32,
    ib: f32,
    ra: Vec2,
    rb: Vec2,
    rhs: Vec2,
    decay: Vec2,
) -> (Vec2, f32, f32) {
    let [xx, xy, yy] = anchor_coefficients(m, ia, ib, ra, rb);
    let x = -(xx * rhs.x as f64 + xy * rhs.y as f64) - decay.x as f64;
    let y = -(xy * rhs.x as f64 + yy * rhs.y as f64) - decay.y as f64;
    let torque = |arm: Vec2| (arm.x as f64 * y - arm.y as f64 * x) as f32;
    (Vec2::new(x as f32, y as f32), torque(ra), torque(rb))
}

// Project both unilateral rows from the same free momentum. Only one can
// be positive, so their signed difference is a lossless warm-start cache.
#[allow(clippy::too_many_arguments)]
fn solve_limit(
    cache: &mut f32,
    speed: f32,
    mass: f32,
    lower_gap: f32,
    upper_gap: Option<f32>,
    soft: Softness,
    h: f32,
    use_bias: bool,
) -> f32 {
    let old = *cache;
    let free = old - mass * speed;
    let row = |momentum: f32, gap: f32| {
        let impulse = if gap >= 0.0 {
            momentum - mass * (gap / h)
        } else if use_bias {
            soft.mass_scale * (momentum - mass * (soft.bias_rate * gap))
        } else {
            momentum
        };
        max_f32(impulse, 0.0)
    };
    *cache = if let Some(upper) = upper_gap {
        row(free, lower_gap) - row(-free, upper)
    } else if use_bias {
        old - mass * (soft.mass_scale * speed + soft.mass_scale * soft.bias_rate * lower_gap)
            - soft.impulse_scale * old
    } else {
        free
    };
    *cache - old
}

// Upper-only unilateral row used by zero-lower-bound slack distance ropes (`min_length == 0`).
#[allow(clippy::too_many_arguments)]
fn solve_upper_limit(
    cache: &mut f32,
    speed: f32,
    mass: f32,
    upper_gap: f32,
    soft: Softness,
    h: f32,
    use_bias: bool,
) -> f32 {
    let old = *cache;
    let free = old - mass * speed;
    let upper = if upper_gap >= 0.0 {
        (-free) - mass * (upper_gap / h)
    } else if use_bias {
        soft.mass_scale * ((-free) - mass * (soft.bias_rate * upper_gap))
    } else {
        -free
    };
    *cache = -max_f32(upper, 0.0);
    *cache - old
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
        substeps: u32,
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
            }
            | JointKind2d::Wheel {
                local_anchor_a,
                local_anchor_b,
                ..
            }
            | JointKind2d::Pogo {
                local_anchor_a,
                local_anchor_b,
                ..
            } => (local_anchor_a, local_anchor_b),
            JointKind2d::Motor { linear_offset, .. } => (linear_offset, Vec2::ZERO),
            JointKind2d::Filter | JointKind2d::Mover { .. } => (Vec2::ZERO, Vec2::ZERO),
        };

        let r_a0 = body_a.transform.q.rotate(loc_a - body_a.local_center);
        let r_b0 = body_b.transform.q.rotate(loc_b - body_b.local_center);
        let base_delta_c = body_b.world_center - body_a.world_center;
        // A ranged distance has independent spring and unilateral impulses.
        // An explicit spring overrides the descriptor's rest-length drive.
        let distance = record.desc.kind.ranged_distance();
        let spring = record.spring.or_else(|| {
            distance.filter(|_| record.desc.hertz > 0.).map(|length| {
                JointSpring2d::new(record.desc.hertz, record.desc.damping_ratio, length)
            })
        });
        let is_soft = record.desc.hertz > 0.0 && distance.is_none();
        let mut kind = record.desc.kind;
        if let JointKind2d::Motor {
            correction_factor, ..
        } = &mut kind
        {
            // Compose the same frame gain over any number of substeps.
            *correction_factor =
                1. - baryx_foundation::math::powf(1. - *correction_factor, 1. / substeps as f32);
        }
        let softness = if is_soft {
            Softness::from_hertz_zeta(record.desc.hertz, record.desc.damping_ratio, h)
        } else {
            rigid_softness(h)
        };
        let spring_softness = match spring {
            Some(sp) if sp.hertz > 0.0 => Softness::from_hertz_zeta(sp.hertz, sp.damping_ratio, h),
            _ => Softness::RIGID,
        };
        let wheel_spring_softness = match record.desc.kind {
            JointKind2d::Wheel {
                spring_hertz,
                spring_damping_ratio,
                ..
            }
            | JointKind2d::Pogo {
                spring_hertz,
                spring_damping_ratio,
                ..
            } if spring_hertz > 0.0 => {
                Softness::from_hertz_zeta(spring_hertz, spring_damping_ratio, h)
            }
            _ => rigid_softness(h),
        };

        let warm_start_scale = if body_a.teleported || body_b.teleported {
            0.0
        } else {
            warm_start_scale
        };
        let spring_impulse = match spring {
            Some(sp) if sp.hertz > 0.0 => {
                let scaled = record.spring_impulse * warm_start_scale;
                if let Some(max_e) = sp.max_effort {
                    let cap = max_e * h;
                    clamp_f32(scaled, -cap, cap)
                } else {
                    scaled
                }
            }
            _ => 0.0,
        };
        Self {
            joint_index,
            peak: ReactionPeak::new(&record.desc),
            encoded_a,
            encoded_b,
            inv_mass_a: body_a.inv_mass,
            inv_mass_b: body_b.inv_mass,
            inv_i_a: body_a.inv_inertia,
            inv_i_b: body_b.inv_inertia,
            r_a0,
            r_b0,
            base_delta_c,
            base_q_a: body_a.transform.q,
            base_q_b: body_b.transform.q,
            softness,
            is_soft,
            kind,
            spring,
            spring_softness,
            wheel_spring_softness,
            linear_impulse: record.linear_impulse * warm_start_scale,
            angular_impulse: record.angular_impulse * warm_start_scale,
            motor_impulse: record.motor_impulse * warm_start_scale,
            limit_impulse: record.limit_impulse * warm_start_scale,
            spring_impulse,
        }
    }

    #[inline(always)]
    pub fn clear_substep_impulses(&mut self) {
        self.linear_impulse = Vec2::ZERO;
        self.angular_impulse = 0.0;
        self.motor_impulse = 0.0;
        self.limit_impulse = 0.0;
        self.spring_impulse = 0.0;
    }

    pub fn warm_start(&mut self, sa: &mut BodyState2d, sb: &mut BodyState2d) {
        self.kind.clear_disabled_motors(
            &mut self.linear_impulse,
            &mut self.angular_impulse,
            &mut self.motor_impulse,
        );
        let r_a = sa.delta_rot.rotate(self.r_a0);
        let r_b = sb.delta_rot.rotate(self.r_b0);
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
                    || !active_angular_limit(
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
                let has_spring = self.spring.is_some_and(|sp| sp.hertz > 0.0);
                if !has_spring {
                    self.spring_impulse = 0.0;
                }
                let p = self.linear_impulse;
                let ang = if has_spring {
                    self.motor_impulse + self.limit_impulse + self.spring_impulse
                } else {
                    self.motor_impulse + self.limit_impulse
                };
                sa.lin_vel -= p * self.inv_mass_a;
                sa.ang_vel -= self.inv_i_a * (r_a.perp_dot(p) + ang);
                sb.lin_vel += p * self.inv_mass_b;
                sb.ang_vel += self.inv_i_b * (r_b.perp_dot(p) + ang);
            }
            JointKind2d::Distance {
                min_length,
                max_length,
                ..
            } => {
                let has_spring = self.spring.is_some_and(|sp| sp.hertz > 0.0);
                if !has_spring {
                    self.spring_impulse = 0.0;
                }
                let d = (dc + r_b) - r_a;
                let cur_len = d.length();
                let limit_inactive = min_length < max_length
                    && ((min_length == 0.0 && cur_len <= max_length)
                        || (min_length..=max_length).contains(&cur_len)
                        || !active_limit(self.linear_impulse.x, cur_len, min_length, max_length));
                if limit_inactive {
                    self.linear_impulse = Vec2::ZERO;
                    if !has_spring {
                        return;
                    }
                }
                if cur_len <= 1.0e-6 && min_length == 0.0 && !has_spring {
                    self.linear_impulse = Vec2::ZERO;
                    return;
                }
                let axis = if cur_len > 1.0e-6 {
                    d * (1.0 / cur_len)
                } else {
                    (sa.delta_rot * self.base_q_a).normalize().rotate(Vec2::X)
                };
                let total_axial = if has_spring {
                    self.linear_impulse.x + self.spring_impulse
                } else {
                    self.linear_impulse.x
                };
                let p = axis * total_axial;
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
                let has_spring = self.spring.is_some_and(|sp| sp.hertz > 0.0);
                if !has_spring {
                    self.spring_impulse = 0.0;
                }
                let axial_imp = if has_spring {
                    self.motor_impulse + self.limit_impulse + self.spring_impulse
                } else {
                    self.motor_impulse + self.limit_impulse
                };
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
            JointKind2d::Wheel {
                local_axis_a,
                enable_limit,
                lower_translation,
                upper_translation,
                spring_hertz,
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
                if spring_hertz <= 0.0 {
                    self.linear_impulse.y = 0.0;
                }
                let perp_imp = self.linear_impulse.x;
                let axial_imp = self.linear_impulse.y + self.limit_impulse;
                let p = (perp * perp_imp) + (axis * axial_imp);
                sa.lin_vel -= p * self.inv_mass_a;
                sa.ang_vel -=
                    self.inv_i_a * ((s1 * perp_imp) + (a1 * axial_imp) + self.motor_impulse);
                sb.lin_vel += p * self.inv_mass_b;
                sb.ang_vel +=
                    self.inv_i_b * ((s2 * perp_imp) + (a2 * axial_imp) + self.motor_impulse);
            }
            JointKind2d::Filter => {}
            JointKind2d::Mover { max_force, .. } => {
                if max_force.x <= 0.0 {
                    self.linear_impulse.x = 0.0;
                }
                if max_force.y <= 0.0 {
                    self.linear_impulse.y = 0.0;
                }
                let p = self.linear_impulse;
                sa.lin_vel -= p * self.inv_mass_a;
                sb.lin_vel += p * self.inv_mass_b;
            }
            JointKind2d::Pogo { local_axis_a, .. } => {
                let axis = (sa.delta_rot * self.base_q_a)
                    .normalize()
                    .rotate(local_axis_a)
                    .normalize_or_zero();
                let d = (dc + r_b) - r_a;
                let a1 = (d + r_a).perp_dot(axis);
                let a2 = r_b.perp_dot(axis);
                let dp = self.linear_impulse.x;
                let p = axis * dp;
                sa.lin_vel -= p * self.inv_mass_a;
                sa.ang_vel -= self.inv_i_a * (a1 * dp);
                sb.lin_vel += p * self.inv_mass_b;
                sb.ang_vel += self.inv_i_b * (a2 * dp);
            }
        }
    }

    fn solve_anchor(
        &mut self,
        sa: &mut BodyState2d,
        sb: &mut BodyState2d,
        ra: Vec2,
        rb: Vec2,
        dc: Vec2,
        use_bias: bool,
    ) {
        let (ia, ib) = (self.inv_i_a, self.inv_i_b);
        let mass = self.inv_mass_a + self.inv_mass_b;
        let va = sa.lin_vel + Vec2::new(-sa.ang_vel * ra.y, sa.ang_vel * ra.x);
        let vb = sb.lin_vel + Vec2::new(-sb.ang_vel * rb.y, sb.ang_vel * rb.x);
        let use_soft = use_bias || self.is_soft;
        let soft = if use_soft {
            self.softness
        } else {
            Softness::RIGID
        };
        let bias = if use_soft {
            ((dc + rb) - ra) * (soft.mass_scale * soft.bias_rate)
        } else {
            Vec2::ZERO
        };
        let rhs = (vb - va) * soft.mass_scale + bias;
        let decay = self.linear_impulse * soft.impulse_scale;
        let (p, ta, tb) = if let Some(k) = fast_anchor_mass(mass, ia, ib, ra, rb) {
            let p = -k.mul_vec2(rhs) - decay;
            (p, ra.perp_dot(p), rb.perp_dot(p))
        } else {
            anchor_impulse_f64(mass, ia, ib, ra, rb, rhs, decay)
        };
        self.linear_impulse += p;
        sa.lin_vel -= p * self.inv_mass_a;
        sa.ang_vel -= ia * ta;
        sb.lin_vel += p * self.inv_mass_b;
        sb.ang_vel += ib * tb;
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

                if let Some(sp) = self.spring
                    && sp.hertz > 0.0
                    && axial_mass > 0.0
                {
                    let qa = (sa.delta_rot * self.base_q_a).normalize();
                    let qb = (sb.delta_rot * self.base_q_b).normalize();
                    let c_ang = relative_angle_error(qa, qb, reference_angle + sp.target);
                    let cdot = sb.ang_vel - sa.ang_vel;
                    let soft = self.spring_softness;
                    let mut d_imp = (-axial_mass
                        * (soft.mass_scale * (cdot + (soft.bias_rate * c_ang))))
                        - (soft.impulse_scale * self.spring_impulse);
                    if let Some(max_t) = sp.max_effort {
                        let old = self.spring_impulse;
                        let cap = max_t * h;
                        self.spring_impulse = clamp_f32(old + d_imp, -cap, cap);
                        d_imp = self.spring_impulse - old;
                    } else {
                        self.spring_impulse += d_imp;
                    }
                    sa.ang_vel -= i_a * d_imp;
                    sb.ang_vel += i_b * d_imp;
                }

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
                    let qa = (sa.delta_rot * self.base_q_a).normalize();
                    let qb = (sb.delta_rot * self.base_q_b).normalize();
                    let (gap, upper) = if lower_angle == upper_angle {
                        (
                            relative_angle_error(qa, qb, reference_angle + lower_angle),
                            None,
                        )
                    } else {
                        let angle = relative_angle_error(qa, qb, reference_angle);
                        let (lo, hi) = angular_limit_gaps(angle, lower_angle, upper_angle);
                        (lo, Some(hi))
                    };
                    let impulse = solve_limit(
                        &mut self.limit_impulse,
                        sb.ang_vel - sa.ang_vel,
                        axial_mass,
                        gap,
                        upper,
                        self.softness,
                        h,
                        use_bias || self.is_soft,
                    );
                    sa.ang_vel -= i_a * impulse;
                    sb.ang_vel += i_b * impulse;
                }

                // Point-to-point 2×2 coupled constraint.
                self.solve_anchor(sa, sb, r_a, r_b, dc, use_bias);
            }
            JointKind2d::Distance {
                length,
                min_length,
                max_length,
                ..
            } => {
                let d = (dc + r_b) - r_a;
                let cur_len = d.length();
                let va = sa.lin_vel + Vec2::new(-sa.ang_vel * r_a.y, sa.ang_vel * r_a.x);
                let vb = sb.lin_vel + Vec2::new(-sb.ang_vel * r_b.y, sb.ang_vel * r_b.x);
                let rel_v = vb - va;
                let has_spring = self.spring.is_some_and(|sp| sp.hertz > 0.0);
                let zero_slack = min_length == 0.0 && min_length < max_length;
                let axis = if cur_len > 1.0e-6 {
                    d * (1.0 / cur_len)
                } else if has_spring {
                    (sa.delta_rot * self.base_q_a).normalize().rotate(Vec2::X)
                } else if zero_slack {
                    // Coincident endpoints on a zero-lower-bound slack rope have no radial
                    // direction: stay inactive unless free substep motion exceeds `max_length`,
                    // in which case brake symmetrically along the free relative velocity.
                    let speed = rel_v.length();
                    if max_length <= 0.0 || speed <= 1.0e-20 || speed * h <= max_length - cur_len {
                        self.linear_impulse = Vec2::ZERO;
                        return;
                    }
                    rel_v * (1.0 / speed)
                } else if min_length >= max_length && length == 0.0 {
                    let speed = rel_v.length();
                    if speed <= 1.0e-20 {
                        self.linear_impulse = Vec2::ZERO;
                        return;
                    }
                    rel_v * (1.0 / speed)
                } else {
                    (sa.delta_rot * self.base_q_a).normalize().rotate(Vec2::X)
                };
                let cr_a = r_a.perp_dot(axis);
                let cr_b = r_b.perp_dot(axis);
                let inv_mass = (m_a + m_b) + (i_a * cr_a * cr_a) + (i_b * cr_b * cr_b);
                if inv_mass <= 1.0e-20 {
                    return;
                }
                let eff_mass = 1.0 / inv_mass;
                if let Some(sp) = self.spring
                    && sp.hertz > 0.0
                {
                    let c_dist = cur_len - sp.target;
                    let cdot_sp = axis.dot(rel_v);
                    let soft = self.spring_softness;
                    let mut d_imp = (-eff_mass
                        * (soft.mass_scale * (cdot_sp + (soft.bias_rate * c_dist))))
                        - (soft.impulse_scale * self.spring_impulse);
                    if let Some(max_f) = sp.max_effort {
                        let old = self.spring_impulse;
                        let cap = max_f * h;
                        self.spring_impulse = clamp_f32(old + d_imp, -cap, cap);
                        d_imp = self.spring_impulse - old;
                    } else {
                        self.spring_impulse += d_imp;
                    }
                    let p_sp = axis * d_imp;
                    sa.lin_vel -= p_sp * m_a;
                    sa.ang_vel -= i_a * r_a.perp_dot(p_sp);
                    sb.lin_vel += p_sp * m_b;
                    sb.ang_vel += i_b * r_b.perp_dot(p_sp);
                }
                let va_now = sa.lin_vel + Vec2::new(-sa.ang_vel * r_a.y, sa.ang_vel * r_a.x);
                let vb_now = sb.lin_vel + Vec2::new(-sb.ang_vel * r_b.y, sb.ang_vel * r_b.x);
                let cdot = axis.dot(if has_spring { vb_now - va_now } else { rel_v });

                let applied = if zero_slack {
                    solve_upper_limit(
                        &mut self.linear_impulse.x,
                        cdot,
                        eff_mass,
                        max_length - cur_len,
                        self.softness,
                        h,
                        use_bias || self.is_soft,
                    )
                } else {
                    let (gap, upper) = if min_length >= max_length {
                        (cur_len - length, None)
                    } else {
                        (cur_len - min_length, Some(max_length - cur_len))
                    };
                    solve_limit(
                        &mut self.linear_impulse.x,
                        cdot,
                        eff_mass,
                        gap,
                        upper,
                        self.softness,
                        h,
                        use_bias || self.is_soft,
                    )
                };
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
                    let use_soft = use_bias || self.is_soft;
                    let (bias, ms, is) = if use_soft {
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
                self.solve_anchor(sa, sb, r_a, r_b, dc, use_bias);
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
                let use_soft = use_bias || self.is_soft;
                let (ms, is) = if use_soft {
                    (self.softness.mass_scale, self.softness.impulse_scale)
                } else {
                    (1.0, 0.0)
                };

                // Motor and limits along slide axis.
                let a1 = (d + r_a).perp_dot(axis);
                let a2 = r_b.perp_dot(axis);
                let k_axis = (m_a + m_b) + (i_a * a1 * a1) + (i_b * a2 * a2);
                if k_axis > 1.0e-20 {
                    let axis_mass = 1.0 / k_axis;
                    if let Some(sp) = self.spring
                        && sp.hertz > 0.0
                    {
                        let trans = axis.dot(d);
                        let c_trans = trans - sp.target;
                        let cdot = axis.dot(sb.lin_vel - sa.lin_vel) + (a2 * sb.ang_vel)
                            - (a1 * sa.ang_vel);
                        let soft = self.spring_softness;
                        let mut dp = (-axis_mass
                            * (soft.mass_scale * (cdot + (soft.bias_rate * c_trans))))
                            - (soft.impulse_scale * self.spring_impulse);
                        if let Some(max_f) = sp.max_effort {
                            let old = self.spring_impulse;
                            let cap = max_f * h;
                            self.spring_impulse = clamp_f32(old + dp, -cap, cap);
                            dp = self.spring_impulse - old;
                        } else {
                            self.spring_impulse += dp;
                        }
                        let p = axis * dp;
                        sa.lin_vel -= p * m_a;
                        sa.ang_vel -= i_a * a1 * dp;
                        sb.lin_vel += p * m_b;
                        sb.ang_vel += i_b * a2 * dp;
                    }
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
                        let upper = (lower_translation < upper_translation)
                            .then_some(upper_translation - trans);
                        let dp = solve_limit(
                            &mut self.limit_impulse,
                            cdot,
                            axis_mass,
                            trans - lower_translation,
                            upper,
                            self.softness,
                            h,
                            use_soft,
                        );
                        let p = axis * dp;
                        sa.lin_vel -= p * m_a;
                        sa.ang_vel -= i_a * a1 * dp;
                        sb.lin_vel += p * m_b;
                        sb.ang_vel += i_b * a2 * dp;
                    }
                }

                // The two rows share angular degrees of freedom. Eliminate them
                // together, after the axial drive and limits (Box2D slider).
                let s1 = (d + r_a).perp_dot(perp);
                let s2 = r_b.perp_dot(perp);
                let cdot = Vec2::new(
                    perp.dot(sb.lin_vel - sa.lin_vel) + s2 * sb.ang_vel - s1 * sa.ang_vel,
                    sb.ang_vel - sa.ang_vel,
                );
                let bias = if use_soft {
                    Vec2::new(
                        perp.dot(d),
                        relative_angle_error(
                            q_a,
                            (sb.delta_rot * self.base_q_b).normalize(),
                            reference_angle,
                        ),
                    ) * self.softness.bias_rate
                } else {
                    Vec2::ZERO
                };
                // Expand the determinant to avoid cancellation on long arms.
                let (ia, ib, x, y) = (i_a as f64, i_b as f64, s1 as f64, s2 as f64);
                let mass = m_a as f64 + m_b as f64;
                let k11 = mass + ia * x * x + ib * y * y;
                let k12 = ia * x + ib * y;
                let k22 = if ia + ib > 0. { ia + ib } else { 1. };
                let det = mass * k22 + ia * ib * (x - y) * (x - y);
                if det > 0. {
                    let rhs = cdot + bias;
                    let (u, v) = (rhs.x as f64, rhs.y as f64);
                    let dp = -ms * ((k22 * u - k12 * v) / det) as f32 - is * self.linear_impulse.x;
                    let da = -ms * ((k11 * v - k12 * u) / det) as f32 - is * self.angular_impulse;
                    self.linear_impulse = Vec2::new(self.linear_impulse.x + dp, 0.);
                    self.angular_impulse += da;
                    let p = perp * dp;
                    sa.lin_vel -= p * m_a;
                    sa.ang_vel -= i_a * (s1 * dp + da);
                    sb.lin_vel += p * m_b;
                    sb.ang_vel += i_b * (s2 * dp + da);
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
            JointKind2d::Wheel {
                local_axis_a,
                enable_limit,
                lower_translation,
                upper_translation,
                enable_motor,
                motor_speed,
                max_motor_torque,
                spring_hertz,
                ..
            } => {
                let q_a = (sa.delta_rot * self.base_q_a).normalize();
                let axis = q_a.rotate(local_axis_a).normalize_or_zero();
                let perp = Vec2::new(-axis.y, axis.x);
                let d = (dc + r_b) - r_a;

                // 1. Rotational wheel motor.
                let inv_i_sum = i_a + i_b;
                if enable_motor && inv_i_sum > 0.0 {
                    let motor_mass = 1.0 / inv_i_sum;
                    let cdot = (sb.ang_vel - sa.ang_vel) - motor_speed;
                    let old = self.motor_impulse;
                    let max_imp = max_motor_torque * h;
                    self.motor_impulse = clamp_f32(old - (motor_mass * cdot), -max_imp, max_imp);
                    let dp = self.motor_impulse - old;
                    sa.ang_vel -= i_a * dp;
                    sb.ang_vel += i_b * dp;
                }

                // 2. Suspension axial spring and optional linear travel limits along `axis`.
                let a1 = (d + r_a).perp_dot(axis);
                let a2 = r_b.perp_dot(axis);
                let k_axis = (m_a + m_b) + (i_a * a1 * a1) + (i_b * a2 * a2);
                if k_axis > 1.0e-20 {
                    let axis_mass = 1.0 / k_axis;
                    if spring_hertz > 0.0 {
                        // Real suspension spring runs on both Push and Relax (matching Box2D v3).
                        let translation = axis.dot(d);
                        let soft = self.wheel_spring_softness;
                        let bias = soft.bias_rate * translation;
                        let cdot = axis.dot(sb.lin_vel - sa.lin_vel) + (a2 * sb.ang_vel)
                            - (a1 * sa.ang_vel);
                        let dp = (-axis_mass * (soft.mass_scale * (cdot + bias)))
                            - (soft.impulse_scale * self.linear_impulse.y);
                        self.linear_impulse.y += dp;
                        let p = axis * dp;
                        sa.lin_vel -= p * m_a;
                        sa.ang_vel -= i_a * a1 * dp;
                        sb.lin_vel += p * m_b;
                        sb.ang_vel += i_b * a2 * dp;
                    }
                    if enable_limit {
                        let translation = axis.dot(d);
                        let cdot = axis.dot(sb.lin_vel - sa.lin_vel) + (a2 * sb.ang_vel)
                            - (a1 * sa.ang_vel);
                        let upper = (lower_translation < upper_translation)
                            .then_some(upper_translation - translation);
                        let dp = solve_limit(
                            &mut self.limit_impulse,
                            cdot,
                            axis_mass,
                            translation - lower_translation,
                            upper,
                            self.softness,
                            h,
                            use_bias || self.is_soft,
                        );
                        let p = axis * dp;
                        sa.lin_vel -= p * m_a;
                        sa.ang_vel -= i_a * a1 * dp;
                        sb.lin_vel += p * m_b;
                        sb.ang_vel += i_b * a2 * dp;
                    }
                }

                // 3. Point-to-line perpendicular suspension axle constraint.
                let s1 = (d + r_a).perp_dot(perp);
                let s2 = r_b.perp_dot(perp);
                let k_perp = (m_a + m_b) + (i_a * s1 * s1) + (i_b * s2 * s2);
                if k_perp > 1.0e-20 {
                    let use_soft = use_bias || self.is_soft;
                    let (bias, ms, is) = if use_soft {
                        let c_perp = perp.dot(d);
                        (
                            self.softness.mass_scale * self.softness.bias_rate * c_perp,
                            self.softness.mass_scale,
                            self.softness.impulse_scale,
                        )
                    } else {
                        (0.0, 1.0, 0.0)
                    };
                    let cdot_perp =
                        perp.dot(sb.lin_vel - sa.lin_vel) + (s2 * sb.ang_vel) - (s1 * sa.ang_vel);
                    let old_p = self.linear_impulse.x;
                    let dp = (-(1.0 / k_perp) * ((ms * cdot_perp) + bias)) - (is * old_p);
                    self.linear_impulse.x = old_p + dp;
                    let p = perp * dp;
                    sa.lin_vel -= p * m_a;
                    sa.ang_vel -= i_a * s1 * dp;
                    sb.lin_vel += p * m_b;
                    sb.ang_vel += i_b * s2 * dp;
                }
            }
            JointKind2d::Filter => {}
            JointKind2d::Mover {
                target_linear_velocity,
                max_force,
            } => {
                let inv_m = m_a + m_b;
                if inv_m <= 1.0e-20 {
                    return;
                }
                let eff_m = 1.0 / inv_m;
                if max_force.x > 0.0 {
                    let cdot_x = (sb.lin_vel.x - sa.lin_vel.x) - target_linear_velocity.x;
                    let old = self.linear_impulse.x;
                    let cap = max_force.x * h;
                    let next = clamp_f32(old - (eff_m * cdot_x), -cap, cap);
                    let dx = next - old;
                    self.linear_impulse.x = next;
                    sa.lin_vel.x -= dx * m_a;
                    sb.lin_vel.x += dx * m_b;
                } else {
                    self.linear_impulse.x = 0.0;
                }
                if max_force.y > 0.0 {
                    let cdot_y = (sb.lin_vel.y - sa.lin_vel.y) - target_linear_velocity.y;
                    let old = self.linear_impulse.y;
                    let cap = max_force.y * h;
                    let next = clamp_f32(old - (eff_m * cdot_y), -cap, cap);
                    let dy = next - old;
                    self.linear_impulse.y = next;
                    sa.lin_vel.y -= dy * m_a;
                    sb.lin_vel.y += dy * m_b;
                } else {
                    self.linear_impulse.y = 0.0;
                }
            }
            JointKind2d::Pogo {
                local_axis_a,
                rest_length,
                spring_hertz,
                ..
            } => {
                let q_a = (sa.delta_rot * self.base_q_a).normalize();
                let axis = q_a.rotate(local_axis_a).normalize_or_zero();
                let d = (dc + r_b) - r_a;
                let a1 = (d + r_a).perp_dot(axis);
                let a2 = r_b.perp_dot(axis);
                let k_axis = (m_a + m_b) + (i_a * a1 * a1) + (i_b * a2 * a2);
                if k_axis > 1.0e-20 {
                    let axis_mass = 1.0 / k_axis;
                    let use_soft = use_bias || spring_hertz > 0.0;
                    let soft = if use_soft {
                        self.wheel_spring_softness
                    } else {
                        Softness::RIGID
                    };
                    let c = axis.dot(d) - rest_length;
                    let bias = if use_soft { soft.bias_rate * c } else { 0.0 };
                    let cdot =
                        axis.dot(sb.lin_vel - sa.lin_vel) + (a2 * sb.ang_vel) - (a1 * sa.ang_vel);
                    let old = self.linear_impulse.x;
                    let dp = (-axis_mass * (soft.mass_scale * (cdot + bias)))
                        - (soft.impulse_scale * old);
                    self.linear_impulse.x = old + dp;
                    self.linear_impulse.y = 0.0;
                    let p = axis * dp;
                    sa.lin_vel -= p * m_a;
                    sa.ang_vel -= i_a * a1 * dp;
                    sb.lin_vel += p * m_b;
                    sb.ang_vel += i_b * a2 * dp;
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
        record.spring_impulse = flush_subnormal_f32(self.spring_impulse);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    const H: f32 = 1.0 / 60.0;
    #[test]
    fn nonfinite_samples_do_not_mask_independent_reactions() {
        let mut peak = ReactionPeak::default();
        peak.record(Vec2::new(3., 4.), f32::NAN, 0.5);
        peak.record(Vec2::splat(f32::INFINITY), -6., 0.5);
        peak.record(Vec2::splat(f32::NAN), f32::INFINITY, 0.5);
        assert_eq!((peak.force, peak.torque), (10., 12.));
    }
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
        PreparedJoint2d::prepare(0, &record, &BodyData2d::default(), &b, 0, 1, H, 1, 1.0)
    }
    #[test]
    fn disabled_motors_discard_stale_warm_start() {
        let [_, hinge, slider] = limits();
        let motor = JointKind2d::Motor {
            linear_offset: Vec2::ZERO,
            angular_offset: 0.,
            max_force: 0.,
            max_torque: 0.,
            correction_factor: 0.3,
        };
        for mut kind in [hinge, slider, motor] {
            for enabled in [false, true] {
                match &mut kind {
                    JointKind2d::Revolute {
                        enable_motor,
                        max_motor_torque: cap,
                        ..
                    }
                    | JointKind2d::Prismatic {
                        enable_motor,
                        max_motor_force: cap,
                        ..
                    } => {
                        *enable_motor = enabled;
                        *cap = if enabled { 0. } else { 3.7 };
                    }
                    _ => {}
                }
                let mut j = cached(kind, 1.5, false);
                j.limit_impulse = 0.;
                if kind == motor {
                    j.linear_impulse = Vec2::splat(2.5);
                    j.angular_impulse = 0.32;
                } else {
                    j.motor_impulse = 0.45;
                }
                let mut b = BodyState2d::default();
                j.warm_start(&mut BodyState2d::default(), &mut b);
                assert_eq!((b.lin_vel, b.ang_vel), (Vec2::ZERO, 0.));
                assert_eq!(
                    (j.linear_impulse, j.angular_impulse, j.motor_impulse),
                    (Vec2::ZERO, 0., 0.)
                );
            }
        }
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

    #[test]
    fn predictive_rows_reach_both_stops_and_hold_at_equality() {
        for kind in limits() {
            let angular = matches!(kind, JointKind2d::Revolute { .. });
            for sign in [-1.0, 1.0] {
                for gap in [0.5, 0.0] {
                    let mut joint = cached(kind, 1.5 + sign * (0.5 - gap), true);
                    let mut a = BodyState2d::default();
                    let mut b = BodyState2d::default();
                    if angular {
                        b.ang_vel = 120. * sign;
                    } else {
                        b.lin_vel.x = 120. * sign;
                    }
                    for bias in [true, true, false] {
                        joint.solve(&mut a, &mut b, H, bias);
                        let v = if angular { b.ang_vel } else { b.lin_vel.x };
                        assert!((v * H - sign * gap).abs() < 1e-5, "{kind:?} {v}");
                    }
                }
            }
        }
    }

    #[test]
    fn locked_hinge_crosses_pi_by_short_arc() {
        let mut kind = limits()[1];
        if let JointKind2d::Revolute {
            lower_angle,
            upper_angle,
            ..
        } = &mut kind
        {
            *lower_angle = core::f32::consts::PI - 0.01;
            *upper_angle = *lower_angle;
        }
        let mut joint = cached(kind, -core::f32::consts::PI + 0.01, true);
        let mut b = BodyState2d::default();
        joint.solve(&mut BodyState2d::default(), &mut b, H, true);
        assert!(b.ang_vel < 0.0 && b.ang_vel > -1.2);
    }

    #[test]
    fn long_pin_preserves_radial_stiffness_and_dissipates_energy() {
        let arm = Vec2::new(12000., 16000.);
        let inv = anchor_mass(1., 1., 0., arm, Vec2::ZERO);
        let radial = Vec2::new(0.6, 0.8);
        let impulse = inv.mul_vec2(radial);
        assert!((impulse - radial).length() < 1e-5);
        let spin = arm.perp_dot(impulse);
        assert!((radial - impulse).length_squared() + spin * spin < 1e-4);
        let rank_one = anchor_mass(0., 1., 0., arm, Vec2::ZERO);
        let tangent = Vec2::new(-0.8, 0.6);
        assert!((rank_one.mul_vec2(tangent) * arm.length_squared() - tangent).length() < 1e-5);
    }
}
