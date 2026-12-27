//! Public 2D joint descriptors, springs, and builder methods.

use baryx_foundation::error::PhysicsError;
use baryx_foundation::id::BodyId;
use baryx_foundation::math::{Vec2, abs_f32};

use crate::body::BodyData2d;

use super::{angular_limit_gaps, relative_angle_error};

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
        /// Position error gain per 1/60 second (`0.0..=1.0`, default `0.3`).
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

/// Compliance applied only to the active joint stop, independent of the drive spring.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct LimitSpring2d {
    /// Positive stop frequency in Hz.
    pub hertz: f32,
    /// Nonnegative damping ratio.
    pub damping_ratio: f32,
}
impl LimitSpring2d {
    /// Create a stop spring. Parameters are validated at joint creation.
    pub const fn new(hertz: f32, damping_ratio: f32) -> Self {
        Self {
            hertz,
            damping_ratio,
        }
    }
}

/// Additional joint settings. Both older descriptor types convert with no options set.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct JointOptions2d {
    /// Geometry, drive, and reaction limits.
    pub descriptor: BreakableJointDesc2d,
    /// Independent compliance for revolute, prismatic or distance limits.
    pub limit_spring: Option<LimitSpring2d>,
    /// Maximum linear reaction impulse per substep, in N s.
    pub break_impulse: Option<f32>,
}
impl From<BreakableJointDesc2d> for JointOptions2d {
    fn from(descriptor: BreakableJointDesc2d) -> Self {
        Self {
            descriptor,
            limit_spring: None,
            break_impulse: None,
        }
    }
}
impl From<JointDesc2d> for JointOptions2d {
    fn from(d: JointDesc2d) -> Self {
        BreakableJointDesc2d::from(d).into()
    }
}
impl core::ops::Deref for JointOptions2d {
    type Target = BreakableJointDesc2d;
    fn deref(&self) -> &Self::Target {
        &self.descriptor
    }
}
impl core::ops::DerefMut for JointOptions2d {
    fn deref_mut(&mut self) -> &mut Self::Target {
        &mut self.descriptor
    }
}
impl JointOptions2d {
    /// Set independent stop compliance.
    pub fn with_limit_spring(mut self, spring: LimitSpring2d) -> Self {
        self.limit_spring = Some(spring);
        self
    }
    /// Set the peak linear impulse limit in N s.
    pub fn with_break_impulse(mut self, impulse: f32) -> Self {
        self.break_impulse = Some(impulse);
        self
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
    /// Whether any reaction threshold is configured.
    pub fn breakable(&self) -> bool {
        self.break_impulse.is_some() || self.descriptor.breakable()
    }
    pub(crate) fn validate_limits(&self) -> Result<(), baryx_foundation::error::PhysicsError> {
        use baryx_foundation::error::PhysicsError;
        self.descriptor.validate_limits()?;
        if let Some(x) = self.break_impulse {
            if !x.is_finite() {
                return Err(PhysicsError::NonFinite);
            }
            if x <= 0. {
                return Err(PhysicsError::InvalidParameter);
            }
        }
        if let Some(sp) = self.limit_spring {
            if !sp.hertz.is_finite() || !sp.damping_ratio.is_finite() {
                return Err(PhysicsError::NonFinite);
            }
            if sp.hertz <= 0.
                || sp.damping_ratio < 0.
                || !matches!(
                    self.kind,
                    JointKind2d::Revolute { .. }
                        | JointKind2d::Prismatic { .. }
                        | JointKind2d::Distance { .. }
                )
            {
                return Err(PhysicsError::InvalidParameter);
            }
        }
        Ok(())
    }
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
    /// Attach independent limit compliance, preserving the drive.
    pub fn with_limit_spring(self, spring: LimitSpring2d) -> JointOptions2d {
        JointOptions2d::from(self).with_limit_spring(spring)
    }
    /// Set a linear impulse threshold in N s.
    pub fn with_break_impulse(self, impulse: f32) -> JointOptions2d {
        JointOptions2d::from(self).with_break_impulse(impulse)
    }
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
    /// Attach independent limit compliance, preserving the drive.
    pub fn with_limit_spring(self, spring: LimitSpring2d) -> JointOptions2d {
        JointOptions2d::from(self).with_limit_spring(spring)
    }
    /// Set a linear impulse threshold in N s.
    pub fn with_break_impulse(self, impulse: f32) -> JointOptions2d {
        JointOptions2d::from(self).with_break_impulse(impulse)
    }
    /// Associates opaque host metadata with this joint.
    pub const fn with_user_data(mut self, data: u64) -> Self {
        self.user_data = data;
        self
    }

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
    pub(crate) fn prevents_sleep(
        &self,
        ba: &BodyData2d,
        bb: &BodyData2d,
        tol: f32,
        spring: Option<JointSpring2d>,
    ) -> bool {
        let (pa, qa) = (ba.transform.p, ba.transform.q);
        let (pb, qb) = (bb.transform.p, bb.transform.q);
        let spring = spring.filter(|s| s.hertz > 0.0 && s.max_effort != Some(0.0));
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
                if spring.is_some_and(|s| {
                    abs_f32(relative_angle_error(qa, qb, reference_angle + s.target)) > tol
                }) || gap.length_squared() > tol_sq
                {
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
                if spring.is_some_and(|s| abs_f32(dist - s.target) > tol) {
                    return true;
                }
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
                if spring.is_some_and(|s| abs_f32(axis.dot(d) - s.target) > tol)
                    || abs_f32(perp.dot(d)) > tol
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
                spring_hertz,
                ..
            } => {
                let d = (pb + qb.rotate(local_anchor_b)) - (pa + qa.rotate(local_anchor_a));
                let axis = qa.rotate(local_axis_a).normalize_or_zero();
                let perp = Vec2::new(-axis.y, axis.x);
                if abs_f32(perp.dot(d)) > tol || (spring_hertz > 0. && abs_f32(axis.dot(d)) > tol) {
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
                ..
            } => {
                let d = (pb + qb.rotate(local_anchor_b)) - (pa + qa.rotate(local_anchor_a));
                let axis = qa.rotate(local_axis_a).normalize_or_zero();
                abs_f32(axis.dot(d) - rest_length) > tol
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
