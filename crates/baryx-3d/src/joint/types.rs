use super::*;

/// Local joint frames measured from the two principal frames.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct JointFrame3d {
    /// First local lever arm.
    pub local_anchor_a: Vec3,
    /// Second local lever arm.
    pub local_anchor_b: Vec3,
    /// Orientation relative to A.
    pub local_rot_a: Quat,
    /// Orientation relative to B.
    pub local_rot_b: Quat,
}
/// Velocity servo with a force or torque budget.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct JointDrive3d {
    /// Desired relative speed.
    pub speed: f32,
    /// Maximum force (linear) or torque (angular).
    pub max_effort: f32,
}
/// Canonicalized angular limit interval over `[-PI, PI]`.
///
/// Shared across rigid joints, [`SwingTwistJoint3d`], and articulation trees so that
/// full-turn intervals such as `[-PI, PI]` have identical `Free` semantics everywhere.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum AngularLimitRange3d {
    /// Unrestricted full-turn rotation (span `>= 2*PI - 1e-5`).
    Free,
    /// Zero-width locked angle.
    Locked(f32),
    /// Bounded angular interval `[lower, upper]` (may straddle `±PI` when `lower > upper`).
    Limited(f32, f32),
}
/// Normalize a validated angular limit interval `(lower, upper)` with `|lower|, |upper| <= PI`
/// into unified `Free`, `Locked`, or `Limited` semantics.
pub fn normalize_angular_limits(lower: f32, upper: f32) -> AngularLimitRange3d {
    if lower == upper {
        return AngularLimitRange3d::Locked(lower);
    }
    let width = if lower > upper {
        (upper - lower) + TAU
    } else {
        upper - lower
    };
    if width <= 1e-6 {
        AngularLimitRange3d::Locked(lower)
    } else if width >= TAU - 1e-5 {
        AngularLimitRange3d::Free
    } else {
        AngularLimitRange3d::Limited(lower, upper)
    }
}
/// Spring-damper and torque budget parameters for one motor channel of [`AngularMotor3d`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct AngularMotorSpring3d {
    /// Frequency in Hz, or negated stiffness in direct mode. See [Self::stiffness_damping].
    pub frequency: f32,
    /// Damping ratio, or negated viscous damping in direct mode.
    pub damping_ratio: f32,
    /// Maximum motor torque in N m (`>= 0.0`; `0.0` disables this channel).
    pub max_torque: f32,
}
impl AngularMotorSpring3d {
    /// A frequency (Hz) and damping ratio drive, equivalent to [Self::new].
    pub const fn frequency_damping(frequency: f32, damping_ratio: f32, max_torque: f32) -> Self {
        Self::new(frequency, damping_ratio, max_torque)
    }

    /// Physical spring (N m/rad) and damper (N m s/rad), independent of inertia.
    /// The nonpositive quadrant encodes direct gains in the existing three-float
    /// snapshot layout. The origin is reserved for the legacy velocity motor.
    pub const fn stiffness_damping(k: f32, c: f32, max_torque: f32) -> Self {
        if max_torque <= 0.0 || (k == 0.0 && c == 0.0) {
            return Self::OFF;
        }
        if k < 0.0 || c < 0.0 {
            return Self::new(-1.0, 1.0, max_torque);
        }
        Self::new(
            if k == 0.0 { 0.0 } else { -k },
            if c == 0.0 { 0.0 } else { -c },
            max_torque,
        )
    }

    pub(super) fn drives_position(self) -> bool {
        self.frequency != 0.0
    }

    pub(super) fn coefficients(self, h: f32) -> (Softness, f32) {
        if self.frequency < 0.0 || self.damping_ratio < 0.0 {
            let k = -self.frequency;
            let s = -self.damping_ratio + h * k;
            let hs = h * s;
            if s > 1.0e-20 && hs > 1.0e-20 && hs.is_finite() {
                let bias_rate = k / s;
                let cfm = 1.0 / hs;
                if bias_rate.is_finite() && cfm.is_finite() {
                    return (
                        Softness {
                            bias_rate,
                            ..Softness::RIGID
                        },
                        cfm,
                    );
                }
            }
            (Softness::RIGID, 0.0)
        } else if self.drives_position() {
            (
                Softness::from_hertz_zeta(self.frequency, self.damping_ratio, h),
                0.0,
            )
        } else {
            (Softness::RIGID, 0.0)
        }
    }
    /// Disabled motor channel with zero torque budget.
    pub const OFF: Self = Self {
        frequency: 0.0,
        damping_ratio: 1.0,
        max_torque: 0.0,
    };
    /// Build a motor channel with natural frequency (Hz), damping ratio, and maximum torque (N m).
    pub const fn new(frequency: f32, damping_ratio: f32, max_torque: f32) -> Self {
        Self {
            frequency,
            damping_ratio,
            max_torque,
        }
    }
}
impl Default for AngularMotorSpring3d {
    fn default() -> Self {
        Self::OFF
    }
}
/// Target orientation and feedforward angular velocity motor (`PositionAndVelocity`) for [`SwingTwistJoint3d`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct AngularMotor3d {
    /// Desired orientation of body B's joint frame relative to body A's joint frame.
    pub target_orientation: Quat,
    /// Feedforward relative angular velocity of body B wrt body A in body A's joint frame (rad/s).
    pub target_angular_velocity: Vec3,
    /// Spring-damper and torque cap for swing axes (joint Y/Z).
    pub swing: AngularMotorSpring3d,
    /// Spring-damper and torque cap for twist axis (joint X).
    pub twist: AngularMotorSpring3d,
}
impl AngularMotor3d {
    /// Build a combined orientation and feedforward angular velocity motor.
    pub const fn position_and_velocity(
        target_orientation: Quat,
        target_angular_velocity: Vec3,
        swing: AngularMotorSpring3d,
        twist: AngularMotorSpring3d,
    ) -> Self {
        Self {
            target_orientation,
            target_angular_velocity,
            swing,
            twist,
        }
    }
}
impl Default for AngularMotor3d {
    fn default() -> Self {
        Self {
            target_orientation: Quat::IDENTITY,
            target_angular_velocity: Vec3::ZERO,
            swing: AngularMotorSpring3d::OFF,
            twist: AngularMotorSpring3d::OFF,
        }
    }
}
/// Hinge around joint X with optional stops, drive and passive friction.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct RevoluteJoint3d {
    /// Angular interval in radians.
    pub limits: Option<(f32, f32)>,
    /// Speed drive with a torque cap.
    pub drive: Option<JointDrive3d>,
    /// Passive torque cap in N m per inactive motor channel. Zero disables friction.
    pub max_friction_torque: f32,
}
impl RevoluteJoint3d {
    /// Construct a freely rotating hinge.
    pub const fn new() -> Self {
        Self {
            limits: None,
            drive: None,
            max_friction_torque: 0.0,
        }
    }
    /// Set angular bounds in radians.
    pub const fn with_limits(mut self, lower: f32, upper: f32) -> Self {
        self.limits = Some((lower, upper));
        self
    }
    /// Attach a speed drive.
    pub const fn with_drive(mut self, drive: JointDrive3d) -> Self {
        self.drive = Some(drive);
        self
    }
    pub(crate) fn is_plain(self) -> bool {
        self.limits.is_none() && self.drive.is_none() && self.max_friction_torque == 0.0
    }
    /// Limit passive friction when a motor channel is inactive, in N m.
    pub const fn with_max_friction_torque(mut self, torque: f32) -> Self {
        self.max_friction_torque = torque;
        self
    }
}
/// Elliptical swing-cone and twist constraint with optional orientation + velocity motor,
/// solved inside every TGS substep alongside pivot linear rows and contacts.
///
/// The joint frame's local X axis is the twist axis, Z is the plane axis, and
/// Y (`plane × twist`) is the normal axis. Rotation about Y sweeps the twist axis within the
/// twist-plane up to `plane_half_cone_angle`; rotation about Z sweeps it toward the normal axis
/// up to `normal_half_cone_angle`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SwingTwistJoint3d {
    /// Maximum swing half-cone angle toward the normal axis (rotation about joint Z), in `[0, PI]`.
    pub normal_half_cone_angle: f32,
    /// Maximum swing half-cone angle in the plane axis (rotation about joint Y), in `[0, PI]`.
    pub plane_half_cone_angle: f32,
    /// Minimum twist angle about joint X, in `[-PI, PI]`.
    pub twist_min: f32,
    /// Maximum twist angle about joint X, in `[-PI, PI]`.
    pub twist_max: f32,
    /// Optional angular orientation and feedforward velocity motor.
    pub motor: Option<AngularMotor3d>,
    /// Passive torque cap in N m per inactive motor channel. Zero disables friction.
    pub max_friction_torque: f32,
}
impl SwingTwistJoint3d {
    /// Limit passive friction when a motor channel is inactive, in N m.
    pub const fn with_max_friction_torque(mut self, torque: f32) -> Self {
        self.max_friction_torque = torque;
        self
    }

    /// Construct a swing-twist constraint with elliptical half-cone and twist limits.
    pub const fn new(
        normal_half_cone_angle: f32,
        plane_half_cone_angle: f32,
        twist_min: f32,
        twist_max: f32,
    ) -> Self {
        Self {
            normal_half_cone_angle,
            plane_half_cone_angle,
            twist_min,
            twist_max,
            motor: None,
            max_friction_torque: 0.0,
        }
    }
    /// Attach an angular orientation and feedforward velocity motor.
    pub const fn with_motor(mut self, motor: AngularMotor3d) -> Self {
        self.motor = Some(motor);
        self
    }
}
impl Default for SwingTwistJoint3d {
    fn default() -> Self {
        Self {
            normal_half_cone_angle: PI,
            plane_half_cone_angle: PI,
            twist_min: -PI,
            twist_max: PI,
            motor: None,
            max_friction_torque: 0.0,
        }
    }
}
/// Rule for an individual joint coordinate.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum JointAxis3d {
    /// No row.
    Free,
    /// Hold at zero.
    Locked,
    /// Lower and upper bounds. Angular bounds may straddle the branch cut.
    Limited(f32, f32),
    /// JointDrive3d relative speed.
    Motorized(JointDrive3d),
}
/// Two shafts with continuous angles measured from the initial pose.
/// The constraint is `theta_a + ratio * theta_b = constant`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct GearJoint3d {
    /// Nonzero shaft axis in A.
    pub axis_a: Vec3,
    /// Nonzero shaft axis in B.
    pub axis_b: Vec3,
    /// Signed, nonzero multiplier of B. A value of 0.5 gives B twice A's speed in reverse.
    pub ratio: f32,
}

/// Couples A's travel along its rail to B's unwrapped shaft rotation.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct RackAndPinionJoint3d {
    /// Local rail direction on the rack.
    pub slide_axis_a: Vec3,
    /// Local shaft direction on the pinion.
    pub hinge_axis_b: Vec3,
    /// Positive pitch radius in metres per radian. Travel equals pitch radius times angle.
    pub pitch_radius: f32,
}

/// A cable between body-local attachments in [JointFrame3d] via fixed world
/// anchors. The weighted length is the first span plus `ratio` times the second.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PulleyJoint3d {
    /// First fixed support, rebased by origin shifts even while sleeping.
    pub ground_anchor_a: DVec3,
    /// Second fixed support, stored at world precision.
    pub ground_anchor_b: DVec3,
    /// Positive multiplier for span B.
    pub ratio: f32,
    /// Nonnegative weighted length in metres.
    pub max_length: f32,
    /// If true, enforce only the upper bound. Otherwise enforce equality.
    pub allow_slack: bool,
}

/// Joint equations in deterministic linear XYZ, angular XYZ order.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum JointKind3d {
    /// Coupled point-to-point constraint.
    Spherical,
    /// Radial bounds in metres. Equal bounds give a spring at that length.
    Distance(f32, f32),
    /// Hinge with optional angular interval and motor.
    Revolute(RevoluteJoint3d),
    /// Slider with optional displacement interval and motor.
    Prismatic(Option<(f32, f32)>, Option<JointDrive3d>),
    /// Weld both frames.
    Fixed,
    /// Linear and angular target velocities in A, maximum force and torque.
    Motor(Vec3, Vec3, f32, f32),
    /// Independent rows, translation first.
    Generic6Dof([JointAxis3d; 6]),
    /// Two coupled shafts.
    Gear(GearJoint3d),
    /// Translation coupled to shaft rotation.
    RackAndPinion(RackAndPinionJoint3d),
    /// Two weighted cable spans.
    Pulley(PulleyJoint3d),
    /// Point-to-point pivot with elliptical swing-cone, twist limits, and optional angular motor.
    SwingTwist(SwingTwistJoint3d),
    /// Constrains body B's anchor onto a cubic Hermite spline defined in body A's joint frame.
    Path(PathConstraint3d),
}

impl JointKind3d {
    // Add the signed displacement of one endpoint. The other endpoint may
    // be static, driven, or teleported between ticks.
    pub(crate) fn phase_delta(&self, first: bool, from: Quat, to: Quat, travel: Vec3) -> f32 {
        match self {
            Self::Gear(g) if first => from.inv_mul(to).twist_angle(g.axis_a),
            Self::Gear(g) => g.ratio * from.inv_mul(to).twist_angle(g.axis_b),
            Self::RackAndPinion(r) if first => travel.dot(from.rotate(r.slide_axis_a)),
            Self::RackAndPinion(r) => {
                -r.pitch_radius * from.inv_mul(to).twist_angle(r.hinge_axis_b)
            }
            _ => 0.,
        }
    }
}
