//! Scalar soft constraints. Joint-frame X is the hinge or slide axis.
use crate::{
    BodyId, PhysicsError,
    body::*,
    path::{PathConstraint3d, PathMotor3d, PathRegistry, PathRotationMode3d},
};
use baryx_core::solver_sets::Softness;
use baryx_foundation::math::*;
use core::f32::consts::{PI, TAU};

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

    fn drives_position(self) -> bool {
        self.frequency != 0.0
    }

    fn coefficients(self, h: f32) -> (Softness, f32) {
        if self.frequency < 0.0 || self.damping_ratio < 0.0 {
            let k = -self.frequency;
            let s = -self.damping_ratio + h * k;
            (
                Softness {
                    bias_rate: k / s,
                    ..Softness::RIGID
                },
                1.0 / (h * s),
            )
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
}
impl SwingTwistJoint3d {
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
    Revolute(Option<(f32, f32)>, Option<JointDrive3d>),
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

/// Persistent warm-start impulses and tick-local Jacobians for one joint.
#[derive(Clone, Copy)]
pub(crate) struct Joint {
    pub(crate) frame: JointFrame3d,
    pub(crate) kind: JointKind3d,
    /// Frequency in Hz, capped at one eighth of the substep rate.
    pub hertz: f32,
    /// Damping ratio.
    pub zeta: f32,
    pub(crate) soft: Softness,
    pub(crate) ra: Vec3,
    pub(crate) rb: Vec3,
    pub(crate) base: Vec3,
    pub(crate) mass: SymMat3,
    pub(crate) angular_mass: SymMat3,
    pub(crate) linear: Vec3,
    pub(crate) angular: Vec3,
    pub(crate) rows: [f32; 7],
    // Unwrapped combined coordinate. Accumulate small increments instead of
    // subtracting two ever-growing angles, which loses low bits after many turns.
    pub(crate) phase: f32,
    previous: [Quat; 2],
    // Pulley COM offsets from fixed supports. Rack uses slot A for the
    // previous substep translation when integrating travel along its rail.
    pub(crate) spans: [Vec3; 2],
}
fn wrap(x: f32) -> f32 {
    if x > PI {
        x - TAU
    } else if x < -PI {
        x + TAU
    } else {
        x
    }
}
pub(crate) fn angular_error(a: Quat, b: Quat) -> Vec3 {
    let q = a.inv_mul(if a.dot(b) < 0.0 { -b } else { b });
    let v = Vec3::new(q.x, q.y, q.z);
    let len = v.length();
    if len > 1e-8 {
        v * (2.0 * atan2(len, q.w) / len)
    } else {
        v * 2.0
    }
}
/// Decompose a unit quaternion `q` into `q = q_swing * q_twist` about local X, with
/// `q_swing.x == 0`, `q_twist.y == 0`, `q_twist.z == 0`, and both canonicalized (`w >= 0`).
/// Handles the 180-degree swing singularity (`q.w^2 + q.x^2 <= 1e-12`) deterministically.
pub(crate) fn decompose_swing_twist_x(q: Quat) -> (Quat, Quat) {
    let q = if q.w < 0.0 { -q } else { q };
    let len_sq = q.w * q.w + q.x * q.x;
    if len_sq <= 1e-12 {
        let syz = sqrt_f32(q.y * q.y + q.z * q.z);
        let swing = if syz > 1e-12 {
            let inv = 1.0 / syz;
            Quat::from_xyzw(0.0, q.y * inv, q.z * inv, 0.0)
        } else {
            Quat::from_xyzw(0.0, 0.0, 1.0, 0.0)
        };
        return (swing, Quat::IDENTITY);
    }
    let inv_len = 1.0 / sqrt_f32(len_sq);
    let mut twist = Quat::from_xyzw(q.x * inv_len, 0.0, 0.0, q.w * inv_len);
    if twist.w < 0.0 {
        twist = -twist;
    }
    let raw = q * twist.conjugate();
    let sw_len = sqrt_f32(raw.y * raw.y + raw.z * raw.z + raw.w * raw.w);
    let mut swing = if sw_len > 1e-12 {
        let inv = 1.0 / sw_len;
        Quat::from_xyzw(0.0, raw.y * inv, raw.z * inv, raw.w * inv)
    } else {
        Quat::IDENTITY
    };
    if swing.w < 0.0 {
        swing = -swing;
    }
    (swing, twist)
}
/// Hemisphere- and spin-invariant perpendicular hinge alignment rows (`a2 · b1 = 0, a2 · c1 = 0`),
/// with a deterministic angle-axis recovery branch when `a1 · a2 <= 0.2` (including 180°).
pub(crate) fn hinge_perpendicular_rows(qa: Quat, qb: Quat) -> ([Vec3; 2], [f32; 2]) {
    let a1 = qa.rotate(Vec3::X);
    let b1 = qa.rotate(Vec3::Y);
    let c1 = qa.rotate(Vec3::Z);
    let a2 = qb.rotate(Vec3::X);
    let dot = a1.dot(a2);
    if dot > 0.2 {
        ([a2.cross(b1), a2.cross(c1)], [a2.dot(b1), a2.dot(c1)])
    } else {
        let cross = a1.cross(a2);
        let sin_a = cross.length();
        let axis = if sin_a > 1e-6 {
            cross * (1.0 / sin_a)
        } else {
            c1
        };
        let rot = axis * atan2(sin_a, dot);
        let nb = -b1;
        ([c1, nb], [rot.dot(c1), rot.dot(nb)])
    }
}
/// Closest point on the axis-aligned ellipse `(x/a)^2 + (y/b)^2 = 1` to an exterior point `(px, py)`
/// via Gino van den Bergen / Jolt's safeguarded Newton-Raphson iteration.
pub(crate) fn ellipse_closest_point(a: f32, b: f32, px: f32, py: f32) -> (f32, f32) {
    let a_sq = a * a;
    let b_sq = b * b;
    let mut t = max_f32(0.0, max_f32(a * abs_f32(px) - a_sq, b * abs_f32(py) - b_sq));
    for _ in 0..32 {
        let ta = t + a_sq;
        let tb = t + b_sq;
        let gx = (a * px) / ta;
        let gy = (b * py) / tb;
        let gx_sq = gx * gx;
        let gy_sq = gy * gy;
        let gt = gx_sq + gy_sq - 1.0;
        if !gt.is_finite() || abs_f32(gt) < 1e-6 {
            return (a_sq * px / ta, b_sq * py / tb);
        }
        let deriv = -2.0 * (gx_sq / ta + gy_sq / tb);
        if deriv >= 0.0 || !deriv.is_finite() {
            break;
        }
        t -= gt / deriv;
    }
    let ta = t + a_sq;
    let tb = t + b_sq;
    (a_sq * px / ta, b_sq * py / tb)
}
fn clamp_disk_2d(x: f32, y: f32, cap: f32) -> (f32, f32) {
    if cap <= 0.0 {
        return (0.0, 0.0);
    }
    let scale = max_f32(abs_f32(x), abs_f32(y));
    if scale == 0.0 {
        return (0.0, 0.0);
    }
    let sx = x / scale;
    let sy = y / scale;
    let len = sqrt_f32(sx * sx + sy * sy);
    let mag = scale * len;
    if mag > cap {
        let k = cap / len;
        (flush_subnormal_f32(sx * k), flush_subnormal_f32(sy * k))
    } else {
        (flush_subnormal_f32(x), flush_subnormal_f32(y))
    }
}
fn hinge_frame_for_axis(q: Quat, free_axis: usize) -> Quat {
    match free_axis {
        0 => q,
        1 => q * Quat::from_axis_angle(Vec3::Z, core::f32::consts::FRAC_PI_2),
        _ => q * Quat::from_axis_angle(Vec3::Y, -core::f32::consts::FRAC_PI_2),
    }
}
fn apply(a: &mut Rigid, b: &mut Rigid, ra: Vec3, rb: Vec3, p: Vec3) {
    a.impulse(ra, -p);
    b.impulse(rb, p);
}
fn torque(a: &mut Rigid, b: &mut Rigid, p: Vec3) {
    a.state.ang_vel -= a.inv_i.mul_vec3(p);
    b.state.ang_vel += b.inv_i.mul_vec3(p);
}

#[derive(Clone, Copy)]
pub(crate) enum Phase {
    Warm,
    Push,
    Relax,
}
impl Joint {
    /// Creates a constraint between distinct body indices of one island.
    pub fn new(frame: JointFrame3d, kind: JointKind3d) -> Self {
        Self {
            frame,
            kind,
            hertz: 0.0,
            zeta: 1.0,
            soft: Softness::RIGID,
            ra: Vec3::ZERO,
            rb: Vec3::ZERO,
            base: Vec3::ZERO,
            mass: SymMat3::ZERO,
            angular_mass: SymMat3::ZERO,
            linear: Vec3::ZERO,
            angular: Vec3::ZERO,
            rows: [0.0; 7],
            phase: 0.,
            previous: [Quat::IDENTITY; 2],
            spans: [Vec3::ZERO; 2],
        }
    }
    pub(crate) fn is_soft(&self) -> bool {
        self.hertz > 0.0
    }
    pub(crate) fn prepare(&mut self, base: Vec3, a: &Rigid, b: &Rigid, h: f32) {
        self.ra = a.rotation.rotate(self.frame.local_anchor_a);
        self.rb = b.rotation.rotate(self.frame.local_anchor_b);
        self.base = base;
        self.previous = [a.rotation, b.rotation];
        // Spherical batches solve K at the current pose. A positive linear
        // floor bounds the inverse. Keep full PSD validation for locked,
        // extreme or degenerate inputs where that argument does not apply.
        let linear = a.inv_mass + b.inv_mass;
        let bounded = |r: Vec3, m: SymMat3| {
            r.length_squared() < 1e12
                && [m.xx, m.xy, m.xz, m.yy, m.yz, m.zz]
                    .into_iter()
                    .all(|x| abs_f32(x) < 1e12)
        };
        if !matches!(self.kind, JointKind3d::Spherical)
            || ![linear.x, linear.y, linear.z]
                .into_iter()
                .all(|x| (1e-12..1e12).contains(&x))
            || !bounded(self.ra, a.inv_i)
            || !bounded(self.rb, b.inv_i)
        {
            self.mass = anchor_mass(a, b, self.ra, self.rb);
        }
        if matches!(
            self.kind,
            JointKind3d::Fixed | JointKind3d::Prismatic(..) | JointKind3d::Motor(..)
        ) {
            self.angular_mass = crate::mass::solve_spd3(a.inv_i + b.inv_i);
        }
        self.soft = if self.hertz == 0.0 {
            if matches!(
                self.kind,
                JointKind3d::Gear(_) | JointKind3d::RackAndPinion(_) | JointKind3d::Pulley(_)
            ) {
                Softness::from_hertz_zeta_with_cap(30., max_f32(self.zeta, 1.0), h, 0.125)
            } else {
                Softness::from_hertz_zeta_with_cap(60., 2., h, 0.25)
            }
        } else {
            Softness::from_hertz_zeta(self.hertz, self.zeta, h)
        };
    }
    #[inline]
    pub(crate) fn solve(
        &mut self,
        a: &mut Rigid,
        b: &mut Rigid,
        h: f32,
        phase: Phase,
        paths: &PathRegistry,
    ) {
        let ra = a.state.delta_rot.rotate(self.ra);
        let rb = b.state.delta_rot.rotate(self.rb);
        if let JointKind3d::Path(pc) = self.kind {
            return self.solve_path(pc, a, b, ra, rb, h, phase, paths);
        }
        if matches!(
            self.kind,
            JointKind3d::Gear(_) | JointKind3d::RackAndPinion(_) | JointKind3d::Pulley(_)
        ) {
            return self.solve_mechanism(a, b, ra, rb, h, phase);
        }
        let solve_linear_anchor = |joint: &mut Self, a: &mut Rigid, b: &mut Rigid| {
            let p = if matches!(phase, Phase::Warm) {
                joint.linear
            } else {
                let v = b.velocity_at(rb) - a.velocity_at(ra);
                let mass = anchor_mass(a, b, ra, rb);
                let dp = if matches!(phase, Phase::Relax) && !joint.is_soft() {
                    mass.mul_vec3(-v)
                } else {
                    let s = joint.soft;
                    let gap = joint.base + (b.state.delta_pos - a.state.delta_pos) + (rb - ra);
                    mass.mul_vec3(v + gap * s.bias_rate) * (-s.mass_scale)
                        - joint.linear * s.impulse_scale
                };
                joint.linear = (joint.linear + dp).flush_subnormal();
                dp
            };
            apply(a, b, ra, rb, p);
        };
        if matches!(self.kind, JointKind3d::SwingTwist(_)) {
            // Solve angular motor & swing/twist limits BEFORE the 3D point-to-point anchor
            // (matching Jolt SwingTwistConstraint::SolveVelocityConstraint) so angular impulses
            // applied at offset bone pivots never tear open the anchor on the final iteration.
            self.solve_remaining(a, b, ra, rb, h, phase);
            solve_linear_anchor(self, a, b);
            return;
        }
        if matches!(self.kind, JointKind3d::Fixed | JointKind3d::Revolute(..)) {
            solve_linear_anchor(self, a, b);
        }
        self.solve_remaining(a, b, ra, rb, h, phase);
    }
    // Dynamic increments are bounded. Driven shafts can turn many times per substep.
    pub(crate) fn advance_phase(&mut self, a: &Rigid, b: &Rigid, h: f32) {
        let [qa, qb] = self.previous;
        let travel = a.state.delta_pos - self.spans[0];
        let angle = |body: &Rigid, from: Quat, axis: Vec3| {
            if body.inv_mass == Vec3::ZERO
                && body.inv_i == SymMat3::ZERO
                && body.state.ang_vel.length() * h >= PI
            {
                from.rotate(axis).dot(body.state.ang_vel) * h
            } else {
                from.inv_mul(body.orientation()).twist_angle(axis)
            }
        };
        let delta = match self.kind {
            JointKind3d::Gear(g) => angle(a, qa, g.axis_a) + g.ratio * angle(b, qb, g.axis_b),
            JointKind3d::RackAndPinion(r) => {
                travel.dot(qa.rotate(r.slide_axis_a))
                    - r.pitch_radius * angle(b, qb, r.hinge_axis_b)
            }
            _ => return,
        };
        self.spans[0] = a.state.delta_pos;
        self.previous = [a.orientation(), b.orientation()];
        self.phase = flush_subnormal_f32(self.phase + delta);
    }

    fn solve_mechanism(
        &mut self,
        a: &mut Rigid,
        b: &mut Rigid,
        ra: Vec3,
        rb: Vec3,
        h: f32,
        phase: Phase,
    ) {
        use JointKind3d::*;
        let z = Vec3::ZERO;
        let mut collapsed = [false; 2];
        // (u,x) and (v,y) are the two linear/angular Jacobian pairs.
        let (u, x, v, y, error, slack) = match self.kind {
            Gear(g) => (
                z,
                a.orientation().rotate(g.axis_a),
                z,
                b.orientation().rotate(g.axis_b) * g.ratio,
                self.phase,
                false,
            ),
            RackAndPinion(r) => (
                a.orientation().rotate(r.slide_axis_a),
                z,
                z,
                b.orientation().rotate(r.hinge_axis_b) * (-r.pitch_radius),
                self.phase,
                false,
            ),
            Pulley(p) => {
                let da = self.spans[0] + a.state.delta_pos + ra;
                let db = self.spans[1] + b.state.delta_pos + rb;
                // At the pivot the directional derivative of length is |v|.
                collapsed = [da, db].map(|d| d.length_squared() <= 1e-16);
                let u_dir = if collapsed[0] { a.velocity_at(ra) } else { da }.normalize_or_zero();
                let v_dir = if collapsed[1] { b.velocity_at(rb) } else { db }.normalize_or_zero();
                if collapsed.contains(&true) && matches!(phase, Phase::Warm) {
                    self.rows[0] = 0.;
                }
                self.rows[1] = u_dir.x;
                self.rows[2] = u_dir.y;
                self.rows[3] = u_dir.z;
                self.rows[4] = v_dir.x;
                self.rows[5] = v_dir.y;
                self.rows[6] = v_dir.z;
                let v = v_dir * p.ratio;
                (
                    u_dir,
                    ra.cross(u_dir),
                    v,
                    rb.cross(v),
                    da.length() + p.ratio * db.length() - p.max_length,
                    p.allow_slack,
                )
            }
            _ => return,
        };
        let du = product(u, a.inv_mass);
        let dv = product(v, b.inv_mass);
        let dx = a.inv_i.mul_vec3(x);
        let dy = b.inv_i.mul_vec3(y);
        let k = (u.dot(du) + x.dot(dx)) + (v.dot(dv) + y.dot(dy));
        if !k.is_finite() || k <= 1e-20 {
            self.rows[0] = 0.;
            return;
        }
        let old = self.rows[0];
        let impulse = if matches!(phase, Phase::Warm) {
            if slack && error < 0. {
                self.rows[0] = 0.;
            }
            self.rows[0]
        } else {
            let speed = (u.dot(a.state.lin_vel) + x.dot(a.state.ang_vel))
                + (v.dot(b.state.lin_vel) + y.dot(b.state.ang_vel));
            let next = if slack && error < 0. {
                old - (speed + error / h) / k
            } else if self.is_soft() {
                let s = self.soft;
                let dp = -s.mass_scale * (speed + s.bias_rate * error) / k - s.impulse_scale * old;
                old + dp
            } else {
                // Structural rigid mechanism: project velocity rigidly and cap
                // positional drift bias so zeta == 0 never induces undamped Baumgarte.
                let bias = if matches!(phase, Phase::Push) {
                    min_f32(self.soft.bias_rate, 0.2 / h) * error
                } else {
                    0.
                };
                old - (speed + bias) / k
            };
            if !next.is_finite() {
                self.rows[0] = 0.;
                return;
            }
            self.rows[0] = flush_subnormal_f32(if slack { min_f32(0., next) } else { next });
            self.rows[0] - old
        };
        // Clamp a collapsed end at zero outward speed and transfer residual
        // tension to the other end. No impulse can shorten a zero-length leg.
        let ka = u.dot(du) + x.dot(dx);
        let kb = v.dot(dv) + y.dot(dy);
        let floor = |collapsed: bool, speed: f32, k: f32| {
            if collapsed && k > 0. {
                -max_f32(0., speed) / k
            } else {
                -f32::MAX
            }
        };
        let fa = floor(collapsed[0], u.dot(a.velocity_at(ra)), ka);
        let fb = floor(collapsed[1], v.dot(b.velocity_at(rb)), kb);
        let (ia, ib) = if impulse < fa && fa >= fb && kb > 0. {
            (fa, max_f32(fb, impulse + (impulse - fa) * ka / kb))
        } else if impulse < fb && ka > 0. {
            (max_f32(fa, impulse + (impulse - fb) * kb / ka), fb)
        } else {
            (max_f32(impulse, fa), max_f32(impulse, fb))
        };
        if collapsed.contains(&true) {
            self.rows[0] = old + min_f32(ia, ib);
        }
        let d_va = du * ia;
        let d_wa = dx * ia;
        let d_vb = dv * ib;
        let d_wb = dy * ib;
        if !(d_va.is_finite() && d_wa.is_finite() && d_vb.is_finite() && d_wb.is_finite()) {
            self.rows[0] = 0.;
            return;
        }
        a.state.lin_vel += d_va;
        a.state.ang_vel += d_wa;
        b.state.lin_vel += d_vb;
        b.state.ang_vel += d_wb;
    }

    #[allow(clippy::too_many_arguments)]
    fn solve_path(
        &mut self,
        pc: PathConstraint3d,
        a: &mut Rigid,
        b: &mut Rigid,
        ra: Vec3,
        rb: Vec3,
        h: f32,
        phase: Phase,
        paths: &PathRegistry,
    ) {
        let Some(path) = paths.get(pc.path_id) else {
            return;
        };
        let warm = matches!(phase, Phase::Warm);
        let relax = matches!(phase, Phase::Relax);
        let qa = a.orientation() * self.frame.local_rot_a;
        let qb = b.orientation() * self.frame.local_rot_b;
        let delta_world = self.base + (b.state.delta_pos - a.state.delta_pos) + (rb - ra);
        let pos_local = qa.inv_rotate(delta_world);
        let frac = path.closest_point(pos_local, self.phase);
        self.phase = frac;
        let sample = path.evaluate(frac);

        let t_world = qa.rotate(sample.tangent).normalize_or_zero();
        let n_world = qa.rotate(sample.normal).normalize_or_zero();
        let b_world = qa.rotate(sample.binormal).normalize_or_zero();
        if t_world == Vec3::ZERO || n_world == Vec3::ZERO || b_world == Vec3::ZERO {
            return;
        }
        // Co-rotating rail lever arm on body A (matches Prismatic):
        // d/dt(n_world · (p_B + rb - p_A - ra_point)) uses ra_eff = ra + delta_world.
        let ra_eff = ra + delta_world;
        let err_world = delta_world - qa.rotate(sample.position);

        // Rigid rails use critically damped high-gain Push (beta = 0.8/h) and bias-free Relax
        // for sub-millimetre curve tracking with zero velocity energy injection.
        let s_lin = if self.is_soft() {
            self.soft
        } else if relax {
            Softness::RIGID
        } else {
            Softness {
                bias_rate: 0.8 / h,
                mass_scale: 1.0,
                impulse_scale: 0.0,
            }
        };
        let s_ang = if relax && !self.is_soft() {
            Softness::RIGID
        } else {
            self.soft
        };

        // 1. Coupled 2x2 perpendicular linear rows locking body B's anchor onto the spline.
        let [dp0, dp1] = if warm {
            [self.rows[0], self.rows[1]]
        } else {
            let rn = response(a, b, ra_eff, rb, n_world);
            let rbi = response(a, b, ra_eff, rb, b_world);
            let mass = crate::mass::solve_spd2(SymMat2 {
                xx: n_world.dot(rn),
                xy: b_world.dot(rn),
                yy: b_world.dot(rbi),
            });
            let v_rel = b.velocity_at(rb) - a.velocity_at(ra_eff);
            let rhs0 = n_world.dot(v_rel) + s_lin.bias_rate * n_world.dot(err_world);
            let rhs1 = b_world.dot(v_rel) + s_lin.bias_rate * b_world.dot(err_world);
            let dp0 = -(mass.xx * rhs0 + mass.xy * rhs1) * s_lin.mass_scale
                - self.rows[0] * s_lin.impulse_scale;
            let dp1 = -(mass.xy * rhs0 + mass.yy * rhs1) * s_lin.mass_scale
                - self.rows[1] * s_lin.impulse_scale;
            let n0 = flush_subnormal_f32(self.rows[0] + dp0);
            let n1 = flush_subnormal_f32(self.rows[1] + dp1);
            let d0 = n0 - self.rows[0];
            let d1 = n1 - self.rows[1];
            self.rows[0] = n0;
            self.rows[1] = n1;
            [d0, d1]
        };
        apply(a, b, ra_eff, rb, n_world * dp0 + b_world * dp1);

        // 2. Along-path motor or passive tangential friction (stored in self.rows[2]).
        // Solved before along-path limits so hard path stops always take precedence.
        if let Some(motor) = pc.motor {
            match motor {
                PathMotor3d::Velocity {
                    target_speed,
                    max_force,
                } => {
                    if max_force > 0.0 {
                        let cap = max_force * h;
                        let p = if warm {
                            self.rows[2] = clamp_f32(self.rows[2], -cap, cap);
                            self.rows[2]
                        } else {
                            let den = t_world.dot(response(a, b, ra_eff, rb, t_world));
                            if den > 1e-20 && den.is_finite() {
                                let v_t = t_world.dot(b.velocity_at(rb) - a.velocity_at(ra_eff));
                                let old = self.rows[2];
                                let dp = -(v_t - target_speed) / den;
                                let next = flush_subnormal_f32(clamp_f32(old + dp, -cap, cap));
                                self.rows[2] = next;
                                next - old
                            } else {
                                0.0
                            }
                        };
                        apply(a, b, ra_eff, rb, t_world * p);
                    } else {
                        self.rows[2] = 0.0;
                    }
                }
                PathMotor3d::Position {
                    target_fraction,
                    frequency,
                    damping_ratio,
                    max_force,
                } => {
                    if max_force > 0.0 {
                        let cap = max_force * h;
                        let p = if warm {
                            self.rows[2] = clamp_f32(self.rows[2], -cap, cap);
                            self.rows[2]
                        } else {
                            let den = t_world.dot(response(a, b, ra_eff, rb, t_world));
                            if den > 1e-20 && den.is_finite() {
                                let sm = Softness::from_hertz_zeta(frequency, damping_ratio, h);
                                let v_t = t_world.dot(b.velocity_at(rb) - a.velocity_at(ra_eff));
                                let arc_err = path.signed_arc_delta(frac, target_fraction)
                                    + err_world.dot(t_world);
                                let old = self.rows[2];
                                let dp = -sm.mass_scale * (v_t + sm.bias_rate * arc_err) / den
                                    - sm.impulse_scale * old;
                                let next = flush_subnormal_f32(clamp_f32(old + dp, -cap, cap));
                                self.rows[2] = next;
                                next - old
                            } else {
                                0.0
                            }
                        };
                        apply(a, b, ra_eff, rb, t_world * p);
                    } else {
                        self.rows[2] = 0.0;
                    }
                }
            }
        } else if pc.max_friction_force > 0.0 {
            let cap = pc.max_friction_force * h;
            let p = if warm {
                self.rows[2] = clamp_f32(self.rows[2], -cap, cap);
                self.rows[2]
            } else {
                let den = t_world.dot(response(a, b, ra_eff, rb, t_world));
                if den > 1e-20 && den.is_finite() {
                    let v_t = t_world.dot(b.velocity_at(rb) - a.velocity_at(ra_eff));
                    let old = self.rows[2];
                    let dp = -v_t / den;
                    let next = flush_subnormal_f32(clamp_f32(old + dp, -cap, cap));
                    self.rows[2] = next;
                    next - old
                } else {
                    0.0
                }
            };
            apply(a, b, ra_eff, rb, t_world * p);
        } else {
            self.rows[2] = 0.0;
        }

        // 3. Along-path fraction limits (stored in self.rows[3]).
        // Open paths automatically enforce [0, max_fraction] when custom limits are None.
        let eff_limits = pc
            .limits
            .or_else(|| (!path.is_loop()).then_some((0.0, path.max_fraction())));
        if let Some((lo_f, hi_f)) = eff_limits {
            let cur_s = path.arc_length_at_fraction_f64(f64::from(frac))
                + f64::from(err_world.dot(t_world));
            let v_t = t_world.dot(b.velocity_at(rb) - a.velocity_at(ra_eff));
            let cache = &mut self.rows[3];
            let mut speculative = false;
            let (error, lo_imp, hi_imp, target, active) = match path
                .classify_limit_arc(cur_s, lo_f, hi_f)
            {
                crate::path::LimitArcClass::Locked(err) => (err, -f32::MAX, f32::MAX, 0.0, true),
                crate::path::LimitArcClass::Inside { dist_lo, dist_hi } => {
                    if warm {
                        *cache = 0.0;
                        (0.0, 0.0, 0.0, 0.0, false)
                    } else if v_t * h < -dist_lo {
                        speculative = true;
                        (0.0, 0.0, f32::MAX, -dist_lo / h, true)
                    } else if v_t * h > dist_hi {
                        speculative = true;
                        (0.0, -f32::MAX, 0.0, dist_hi / h, true)
                    } else if *cache > 0.0 {
                        speculative = true;
                        (0.0, 0.0, f32::MAX, -dist_lo / h, true)
                    } else if *cache < 0.0 {
                        speculative = true;
                        (0.0, -f32::MAX, 0.0, dist_hi / h, true)
                    } else {
                        (0.0, 0.0, 0.0, 0.0, false)
                    }
                }
                crate::path::LimitArcClass::Below(err) => (err, 0.0, f32::MAX, 0.0, true),
                crate::path::LimitArcClass::Above(err) => (err, -f32::MAX, 0.0, 0.0, true),
            };
            if active {
                if warm {
                    *cache = clamp_f32(*cache, lo_imp, hi_imp);
                }
                let mut p = *cache;
                if !warm {
                    let den = t_world.dot(response(a, b, ra_eff, rb, t_world));
                    if den > 1e-20 && den.is_finite() {
                        let c = if speculative { Softness::RIGID } else { s_lin };
                        let dp = -c.mass_scale * (v_t - target + c.bias_rate * error) / den
                            - c.impulse_scale * p;
                        *cache = flush_subnormal_f32(clamp_f32(p + dp, lo_imp, hi_imp));
                        p = *cache - p;
                    } else {
                        p = 0.0;
                    }
                }
                apply(a, b, ra_eff, rb, t_world * p);
            }
        } else {
            self.rows[3] = 0.0;
        }

        // 4. Optional rotational alignment to path frame (tangent, normal, binormal) with exact
        // curved-path Darboux angular velocity coupling `omega_path(s) * v_tangent` and its
        // coupled linear-angular Jacobian so moving carts track curves without steady-state lag.
        let omega_darboux = if pc.rotation_mode != PathRotationMode3d::Free {
            qa.rotate(path.darboux_rate(frac)).flush_subnormal()
        } else {
            Vec3::ZERO
        };
        // Row 6 records the tangential resultant of the angular Jacobian for reaction().
        self.rows[6] = 0.0;
        let t_lin_inv = t_world.dot(product(t_world, a.inv_mass + b.inv_mass));
        let ra_x_t = ra_eff.cross(t_world);
        let rb_x_t = rb.cross(t_world);
        match pc.rotation_mode {
            PathRotationMode3d::Free => {
                self.angular = Vec3::ZERO;
                self.rows[4] = 0.0;
                self.rows[5] = 0.0;
            }
            PathRotationMode3d::Tangent | PathRotationMode3d::Normal => {
                let q_path = qa * sample.rotation();
                let ([n0, n1], errs_2) = if pc.rotation_mode == PathRotationMode3d::Tangent {
                    hinge_perpendicular_rows(q_path, qb)
                } else {
                    hinge_perpendicular_rows(
                        hinge_frame_for_axis(q_path, 1),
                        hinge_frame_for_axis(qb, 1),
                    )
                };
                let k0 = n0.dot(omega_darboux);
                let k1 = n1.dot(omega_darboux);
                let [dp0, dp1] = if warm {
                    [self.rows[4], self.rows[5]]
                } else {
                    let wa0 = -n0 + ra_x_t * k0;
                    let wa1 = -n1 + ra_x_t * k1;
                    let wb0 = n0 - rb_x_t * k0;
                    let wb1 = n1 - rb_x_t * k1;
                    let ia0 = a.inv_i.mul_vec3(wa0);
                    let ia1 = a.inv_i.mul_vec3(wa1);
                    let ib0 = b.inv_i.mul_vec3(wb0);
                    let ib1 = b.inv_i.mul_vec3(wb1);
                    let mass = crate::mass::solve_spd2(SymMat2 {
                        xx: wa0.dot(ia0) + wb0.dot(ib0) + k0 * k0 * t_lin_inv,
                        xy: wa0.dot(ia1) + wb0.dot(ib1) + k0 * k1 * t_lin_inv,
                        yy: wa1.dot(ia1) + wb1.dot(ib1) + k1 * k1 * t_lin_inv,
                    });
                    let v_t = t_world.dot(b.velocity_at(rb) - a.velocity_at(ra_eff));
                    let w = (b.state.ang_vel - a.state.ang_vel) - omega_darboux * v_t;
                    let rhs0 = n0.dot(w) + errs_2[0] * s_ang.bias_rate;
                    let rhs1 = n1.dot(w) + errs_2[1] * s_ang.bias_rate;
                    let dp0 = -(mass.xx * rhs0 + mass.xy * rhs1) * s_ang.mass_scale
                        - self.rows[4] * s_ang.impulse_scale;
                    let dp1 = -(mass.xy * rhs0 + mass.yy * rhs1) * s_ang.mass_scale
                        - self.rows[5] * s_ang.impulse_scale;
                    self.rows[4] = flush_subnormal_f32(self.rows[4] + dp0);
                    self.rows[5] = flush_subnormal_f32(self.rows[5] + dp1);
                    [dp0, dp1]
                };
                self.angular = n0 * self.rows[4] + n1 * self.rows[5];
                torque(a, b, n0 * dp0 + n1 * dp1);
                self.rows[6] = -(k0 * self.rows[4] + k1 * self.rows[5]);
                let lin_couple = -(k0 * dp0 + k1 * dp1);
                if lin_couple != 0.0 {
                    apply(a, b, ra_eff, rb, t_world * lin_couple);
                }
            }
            PathRotationMode3d::FullyConstrained => {
                self.rows[4] = 0.0;
                self.rows[5] = 0.0;
                let q_path = qa * sample.rotation();
                let dp = if warm {
                    self.angular
                } else {
                    let axes = [Vec3::X, Vec3::Y, Vec3::Z];
                    let ks = [omega_darboux.x, omega_darboux.y, omega_darboux.z];
                    let wa = [
                        -axes[0] + ra_x_t * ks[0],
                        -axes[1] + ra_x_t * ks[1],
                        -axes[2] + ra_x_t * ks[2],
                    ];
                    let wb = [
                        axes[0] - rb_x_t * ks[0],
                        axes[1] - rb_x_t * ks[1],
                        axes[2] - rb_x_t * ks[2],
                    ];
                    let ia = wa.map(|v| a.inv_i.mul_vec3(v));
                    let ib = wb.map(|v| b.inv_i.mul_vec3(v));
                    let k_mat = SymMat3 {
                        xx: wa[0].dot(ia[0]) + wb[0].dot(ib[0]) + ks[0] * ks[0] * t_lin_inv,
                        xy: wa[0].dot(ia[1]) + wb[0].dot(ib[1]) + ks[0] * ks[1] * t_lin_inv,
                        xz: wa[0].dot(ia[2]) + wb[0].dot(ib[2]) + ks[0] * ks[2] * t_lin_inv,
                        yy: wa[1].dot(ia[1]) + wb[1].dot(ib[1]) + ks[1] * ks[1] * t_lin_inv,
                        yz: wa[1].dot(ia[2]) + wb[1].dot(ib[2]) + ks[1] * ks[2] * t_lin_inv,
                        zz: wa[2].dot(ia[2]) + wb[2].dot(ib[2]) + ks[2] * ks[2] * t_lin_inv,
                    };
                    let ang_mass = crate::mass::solve_spd3(k_mat);
                    let v_t = t_world.dot(b.velocity_at(rb) - a.velocity_at(ra_eff));
                    let w = (b.state.ang_vel - a.state.ang_vel) - omega_darboux * v_t;
                    let err = angular_error(q_path, qb);
                    let dp = ang_mass.mul_vec3(w + q_path.rotate(err) * s_ang.bias_rate)
                        * (-s_ang.mass_scale)
                        - self.angular * s_ang.impulse_scale;
                    self.angular = (self.angular + dp).flush_subnormal();
                    dp
                };
                torque(a, b, dp);
                self.rows[6] = -omega_darboux.dot(self.angular);
                let lin_couple = -omega_darboux.dot(dp);
                if lin_couple != 0.0 {
                    apply(a, b, ra_eff, rb, t_world * lin_couple);
                }
            }
        }
    }

    // Reconstruct the final resultant in the same row bases as the solver.
    // A drive and a limit can oppose one another on the same coordinate.
    pub(crate) fn reaction(&self, linear: Vec3, qa: Quat, qb: Quat) -> (f32, f32) {
        use JointKind3d::*;
        let r = self.rows;
        let magnitude = abs_f32(r[0]);
        match self.kind {
            Distance(..) => (magnitude, 0.),
            Gear(g) => (0., magnitude * max_f32(1., abs_f32(g.ratio))),
            RackAndPinion(p) => (magnitude, magnitude * p.pitch_radius),
            Pulley(p) => (magnitude * max_f32(1., p.ratio), 0.),
            Path(pc) => {
                let lin = Vec3::new(r[2] + r[3] + r[6], r[0], r[1]).length();
                let ang = if pc.rotation_mode == PathRotationMode3d::Free {
                    0.
                } else {
                    self.angular.length()
                };
                (lin, ang)
            }
            Prismatic(..) => (
                Vec3::new(r[0] + r[6], r[1], r[2]).length(),
                self.angular.length(),
            ),
            Revolute(..) => {
                let qa = qa * self.frame.local_rot_a;
                let qb = qb * self.frame.local_rot_b;
                let ([n0, n1], _) = hinge_perpendicular_rows(qa, qb);
                let relative = qa.inv_mul(if qa.dot(qb) < 0. { -qb } else { qb });
                let (q_swing, _) = decompose_swing_twist_x(relative);
                let twist_axis = (qa * q_swing).rotate(Vec3::X);
                let angular = n0 * r[4] + n1 * r[5] + twist_axis * (r[3] + r[6]);
                (linear.length(), angular.length())
            }
            SwingTwist(st) => {
                let qa = qa * self.frame.local_rot_a;
                let qb = qb * self.frame.local_rot_b;
                let relative = qa.inv_mul(if qa.dot(qb) < 0. { -qb } else { qb });
                let (q_swing, _) = decompose_swing_twist_x(relative);
                let twist_to_world = qa * q_swing;
                let ax = twist_to_world.rotate(Vec3::X);
                let ay = twist_to_world.rotate(Vec3::Y);
                let az = twist_to_world.rotate(Vec3::Z);
                let mut angular =
                    ax * (self.angular.x + r[2]) + ay * self.angular.y + az * self.angular.z;
                let y_locked = st.plane_half_cone_angle <= 1e-4;
                let z_locked = st.normal_half_cone_angle <= 1e-4;
                if y_locked && z_locked {
                    let ([n0, n1], _) = hinge_perpendicular_rows(qa, qb);
                    angular += n0 * r[0] + n1 * r[1];
                } else if y_locked || z_locked {
                    angular += ay * r[0] + az * r[1];
                } else if r[0] != 0.0 {
                    let axis = swing_cone_axis(qa, twist_to_world, q_swing, st);
                    angular += axis * r[0];
                }
                (linear.length(), angular.length())
            }
            Generic6Dof(spec) => {
                let qa = qa * self.frame.local_rot_a;
                let qb = qb * self.frame.local_rot_b;
                let relative = qa.inv_mul(if qa.dot(qb) < 0. { -qb } else { qb });
                let basis = [Vec3::X, Vec3::Y, Vec3::Z];
                let locked_count = (0..3)
                    .filter(|&i| matches!(spec[i + 3], JointAxis3d::Locked))
                    .count();
                let mut angular = Vec3::ZERO;
                if locked_count == 2 {
                    let free_i = (0..3)
                        .find(|&i| !matches!(spec[i + 3], JointAxis3d::Locked))
                        .unwrap_or(0);
                    let ([n0, n1], _) = hinge_perpendicular_rows(
                        hinge_frame_for_axis(qa, free_i),
                        hinge_frame_for_axis(qb, free_i),
                    );
                    let locked_indices = [(free_i + 1) % 3, (free_i + 2) % 3];
                    angular += n0 * r[3 + locked_indices[0]] + n1 * r[3 + locked_indices[1]];
                    let e = basis[free_i];
                    let axis = match spec[3 + free_i] {
                        JointAxis3d::Limited(..) => coordinate_axis(qa, relative, e),
                        _ => qa.rotate(e),
                    };
                    angular += axis * r[3 + free_i];
                } else {
                    for (i, e) in basis.into_iter().enumerate() {
                        let axis = match spec[i + 3] {
                            JointAxis3d::Limited(..) => coordinate_axis(qa, relative, e),
                            JointAxis3d::Locked if locked_count == 1 => {
                                coordinate_axis(qa, relative, e)
                            }
                            _ => qa.rotate(e),
                        };
                        angular += axis * r[i + 3];
                    }
                }
                let force = Vec3::new(r[0], r[1], r[2]);
                (force.length(), angular.length())
            }
            _ => (linear.length(), self.angular.length()),
        }
    }
    fn solve_remaining(
        &mut self,
        a: &mut Rigid,
        b: &mut Rigid,
        ra: Vec3,
        rb: Vec3,
        h: f32,
        phase: Phase,
    ) {
        use JointKind3d::*;
        let warm = matches!(phase, Phase::Warm);
        let relax = matches!(phase, Phase::Relax);
        let s = if relax && !self.is_soft() {
            Softness::RIGID
        } else {
            self.soft
        };
        let gap = self.base + (b.state.delta_pos - a.state.delta_pos) + (rb - ra);
        let qa = a.orientation() * self.frame.local_rot_a;
        let qb = b.orientation() * self.frame.local_rot_b;
        let err = angular_error(qa, qb);
        let angular_k = a.inv_i + b.inv_i;
        if matches!(self.kind, Fixed | Prismatic(..)) {
            let p = if warm {
                self.angular
            } else {
                let w = b.state.ang_vel - a.state.ang_vel;
                let dp = self.angular_mass.mul_vec3(w + qa.rotate(err) * s.bias_rate)
                    * (-s.mass_scale)
                    - self.angular * s.impulse_scale;
                self.angular = (self.angular + dp).flush_subnormal();
                dp
            };
            torque(a, b, p);
        }
        if let Motor(v, w, f, t) = self.kind {
            let mut p = self.linear;
            let mut l = self.angular;
            if !warm {
                let mass = anchor_mass(a, b, ra, rb);
                self.linear = bounded(
                    p + mass.mul_vec3(qa.rotate(v) - (b.velocity_at(rb) - a.velocity_at(ra))),
                    f * h,
                );
                p = self.linear - p;
            }
            apply(a, b, ra, rb, p);
            if !warm {
                self.angular = bounded(
                    l + self
                        .angular_mass
                        .mul_vec3(qa.rotate(w) - (b.state.ang_vel - a.state.ang_vel)),
                    t * h,
                );
                l = self.angular - l;
            }
            torque(a, b, l);
            return;
        }
        if let SwingTwist(st) = self.kind {
            self.solve_swing_twist(st, a, b, qa, qb, angular_k, h, phase, s);
            return;
        }
        // d(n.gap)/dt includes (omega_a x n).gap for axes attached to A.
        let ra = if matches!(self.kind, Prismatic(..) | Generic6Dof(_)) {
            ra + gap
        } else {
            ra
        };
        let basis = [Vec3::X, Vec3::Y, Vec3::Z];
        let relative = qa.inv_mul(if qa.dot(qb) < 0. { -qb } else { qb });
        let (q_swing, q_twist) = decompose_swing_twist_x(relative);
        let twist_to_world = qa * q_swing;
        let swing_twist_angles = [
            2.0 * atan2(q_twist.x, q_twist.w),
            2.0 * atan2(q_swing.y, q_swing.w),
            2.0 * atan2(q_swing.z, q_swing.w),
        ];
        let generic = if let Generic6Dof(mut spec) = self.kind {
            // Locked linear coordinates form a PSD block.
            let lin_cols = from_locked_linear(&mut spec[0..3], qa);
            if lin_cols != [Vec3::ZERO; 3] {
                let [x, y, z] = lin_cols;
                let mut p = Vec3::new(self.rows[0], self.rows[1], self.rows[2]);
                if !warm {
                    let [rx, ry, rz] = lin_cols.map(|n| response(a, b, ra, rb, n));
                    let mass = crate::mass::solve_spd3(SymMat3 {
                        xx: x.dot(rx),
                        xy: y.dot(rx),
                        xz: z.dot(rx),
                        yy: y.dot(ry),
                        yz: z.dot(ry),
                        zz: z.dot(rz),
                    });
                    let v = (b.velocity_at(rb) - a.velocity_at(ra)) + gap * s.bias_rate;
                    let rhs = Vec3::new(x.dot(v), y.dot(v), z.dot(v));
                    let dp = mass.mul_vec3(rhs) * (-s.mass_scale) - p * s.impulse_scale;
                    let next = (p + dp).flush_subnormal();
                    for (i, val) in [next.x, next.y, next.z].into_iter().enumerate() {
                        if lin_cols[i] != Vec3::ZERO {
                            self.rows[i] = val;
                        }
                    }
                    p = dp;
                }
                apply(a, b, ra, rb, x * p.x + y * p.y + z * p.z);
            }
            // Locked angular coordinates: hemisphere-invariant for 2 locked (hinge),
            // unit-axis 3x3 for all 3 locked (weld), or unit swing-twist axis for 1 locked.
            let locked_ang = (0..3)
                .filter(|&i| matches!(spec[i + 3], JointAxis3d::Locked))
                .count();
            if locked_ang == 3 {
                let columns = [qa.rotate(Vec3::X), qa.rotate(Vec3::Y), qa.rotate(Vec3::Z)];
                let [x, y, z] = columns;
                let mut p = Vec3::new(self.rows[3], self.rows[4], self.rows[5]);
                if !warm {
                    let [rx, ry, rz] = columns.map(|n| angular_k.mul_vec3(n));
                    let mass = crate::mass::solve_spd3(SymMat3 {
                        xx: x.dot(rx),
                        xy: y.dot(rx),
                        xz: z.dot(rx),
                        yy: y.dot(ry),
                        yz: z.dot(ry),
                        zz: z.dot(rz),
                    });
                    let v = (b.state.ang_vel - a.state.ang_vel) + qa.rotate(err) * s.bias_rate;
                    let rhs = Vec3::new(x.dot(v), y.dot(v), z.dot(v));
                    let dp = mass.mul_vec3(rhs) * (-s.mass_scale) - p * s.impulse_scale;
                    let next = (p + dp).flush_subnormal();
                    self.rows[3] = next.x;
                    self.rows[4] = next.y;
                    self.rows[5] = next.z;
                    p = dp;
                }
                torque(a, b, x * p.x + y * p.y + z * p.z);
                spec[3..6].fill(JointAxis3d::Free);
            } else if locked_ang == 2 {
                let free_i = (0..3)
                    .find(|&i| !matches!(spec[i + 3], JointAxis3d::Locked))
                    .unwrap_or(0);
                let l0 = (free_i + 1) % 3;
                let l1 = (free_i + 2) % 3;
                let (axes_2, errs_2) = hinge_perpendicular_rows(
                    hinge_frame_for_axis(qa, free_i),
                    hinge_frame_for_axis(qb, free_i),
                );
                let mut pair = [self.rows[3 + l0], self.rows[3 + l1]];
                solve_angular_pair_2x2(a, b, angular_k, axes_2, errs_2, &mut pair, warm, s);
                self.rows[3 + l0] = pair[0];
                self.rows[3 + l1] = pair[1];
                spec[3 + l0] = JointAxis3d::Free;
                spec[3 + l1] = JointAxis3d::Free;
            } else if locked_ang == 1 {
                let idx = (0..3)
                    .find(|&i| matches!(spec[i + 3], JointAxis3d::Locked))
                    .unwrap_or(0);
                let n = coordinate_axis(qa, relative, basis[idx]);
                let x = swing_twist_angles[idx];
                let cache = &mut self.rows[3 + idx];
                let mut p = *cache;
                if !warm {
                    let den = n.dot(angular_k.mul_vec3(n));
                    if den > 0.0 {
                        let speed = n.dot(b.state.ang_vel - a.state.ang_vel);
                        let dp =
                            -s.mass_scale * (speed + s.bias_rate * x) / den - s.impulse_scale * p;
                        *cache = flush_subnormal_f32(p + dp);
                        p = *cache - p;
                    } else {
                        p = 0.0;
                    }
                }
                torque(a, b, n * p);
                spec[3 + idx] = JointAxis3d::Free;
            }
            spec
        } else {
            [JointAxis3d::Free; 6]
        };
        let coincident = if matches!(self.kind, Distance(..)) && gap.length() <= 1e-8 {
            Some(b.velocity_at(rb) - a.velocity_at(ra))
        } else {
            None
        };
        let mut axes = [JointAxis3d::Free; 6];
        let mut drive = None;
        let mut distance_args = None;
        match self.kind {
            Distance(min, max) => {
                let len = gap.length();
                let mut min = min;
                let n = if let Some(dv) = coincident {
                    let travel = dv.length() * h;
                    if travel >= min {
                        min = 0.;
                    }
                    if travel <= max && min == 0. {
                        self.rows[0] = 0.;
                        return;
                    }
                    if dv.length_squared() > 1e-16 {
                        dv.normalize_or_zero()
                    } else {
                        qa.rotate(Vec3::X)
                    }
                } else {
                    gap * (1. / len)
                };
                distance_args = Some((n, len, min, max));
            }
            Revolute(bounds, motor) => {
                let (axes_2, errs_2) = hinge_perpendicular_rows(qa, qb);
                let mut pair = [self.rows[4], self.rows[5]];
                solve_angular_pair_2x2(a, b, angular_k, axes_2, errs_2, &mut pair, warm, s);
                self.rows[4] = pair[0];
                self.rows[5] = pair[1];
                if let Some((l, u)) = bounds {
                    axes[3] = JointAxis3d::Limited(l, u);
                }
                drive = motor.map(|d| (true, d));
            }
            Prismatic(bounds, motor) => {
                axes[1..3].fill(JointAxis3d::Locked);
                if let Some((l, u)) = bounds {
                    axes[0] = JointAxis3d::Limited(l, u);
                }
                drive = motor.map(|d| (false, d));
            }
            Generic6Dof(_) => axes = generic,
            _ => return,
        }
        let mut row = |index: usize, n: Vec3, angular: bool, x: f32, axis: JointAxis3d| {
            let cache = &mut self.rows[index];
            let relative = if angular {
                b.state.ang_vel - a.state.ang_vel
            } else {
                b.velocity_at(rb) - a.velocity_at(ra)
            };
            let speed = n.dot(relative);
            let mut speculative = false;
            let (error, lo, hi, target) = match axis {
                JointAxis3d::Free => return,
                JointAxis3d::Locked => (x, -f32::MAX, f32::MAX, 0.0),
                JointAxis3d::Motorized(d) => (0.0, -d.max_effort * h, d.max_effort * h, d.speed),
                JointAxis3d::Limited(min, max) => {
                    if min == max {
                        (
                            if angular { wrap(x - min) } else { x - min },
                            -f32::MAX,
                            f32::MAX,
                            0.0,
                        )
                    } else {
                        let (lower, upper) = limit_gaps(x, min, max, angular);
                        if lower >= 0. && upper <= 0. {
                            if warm {
                                *cache = 0.;
                                return;
                            }
                            speculative = true;
                            if speed * h < -lower {
                                (0., 0., f32::MAX, -lower / h)
                            } else if speed * h > -upper {
                                (0., -f32::MAX, 0., -upper / h)
                            } else if *cache > 0.0 {
                                (0., 0., f32::MAX, -lower / h)
                            } else if *cache < 0.0 {
                                (0., -f32::MAX, 0., -upper / h)
                            } else {
                                return;
                            }
                        } else if lower < 0. {
                            (lower, 0., f32::MAX, 0.)
                        } else {
                            (upper, -f32::MAX, 0., 0.)
                        }
                    }
                }
            };
            // The sign of a unilateral impulse encodes its active side.
            if warm {
                *cache = clamp_f32(*cache, lo, hi);
            }
            let mut p = *cache;
            if !warm {
                let k = if angular {
                    angular_k.mul_vec3(n)
                } else {
                    response(a, b, ra, rb, n)
                };
                let den = n.dot(k);
                if den <= 0.0 {
                    return;
                }
                let c = if speculative || matches!(axis, JointAxis3d::Motorized(_)) {
                    Softness::RIGID
                } else {
                    s
                };
                let dp = -c.mass_scale * (speed - target + c.bias_rate * error) / den
                    - c.impulse_scale * p;
                *cache = flush_subnormal_f32(clamp_f32(p + dp, lo, hi));
                p = *cache - p;
            }
            if angular {
                torque(a, b, n * p)
            } else {
                apply(a, b, ra, rb, n * p)
            }
        };
        if let Some((n, len, min, max)) = distance_args {
            row(
                0,
                n,
                false,
                len,
                JointAxis3d::Limited(if min == 0. { -f32::MAX } else { min }, max),
            );
            return;
        }
        for axis in &mut axes[3..] {
            if let JointAxis3d::Limited(lo, hi) = *axis {
                *axis = match normalize_angular_limits(lo, hi) {
                    AngularLimitRange3d::Free => JointAxis3d::Free,
                    AngularLimitRange3d::Locked(v) => JointAxis3d::Limited(v, v),
                    AngularLimitRange3d::Limited(l, u) => JointAxis3d::Limited(l, u),
                };
            }
        }
        // Project the servo first. The limit row gets the last word even when
        // a different row couples into this coordinate through the lever arm.
        if let Some((angular, mut d)) = drive {
            let n = if angular {
                twist_to_world.rotate(Vec3::X)
            } else {
                qa.rotate(Vec3::X)
            };
            if let JointAxis3d::Limited(l, u) = axes[if angular { 3 } else { 0 }] {
                let x = if angular {
                    swing_twist_angles[0]
                } else {
                    gap.dot(n)
                };
                let (lo, hi) = limit_gaps(x, l, u, angular);
                d.speed = clamp_f32(d.speed, min_f32(0., -lo / h), max_f32(0., -hi / h));
            }
            row(6, n, angular, 0., JointAxis3d::Motorized(d));
        }
        let last = match self.kind {
            Prismatic(..) => 0,
            Revolute(..) => 3,
            _ => 6,
        };
        for i in (0..6)
            .filter(|&i| i != last)
            .chain((last < 6).then_some(last))
        {
            let axis = axes[i];
            if matches!(axis, JointAxis3d::Free) {
                continue;
            }
            let e = basis[i % 3];
            let (n, x) = if i < 3 {
                let n = qa.rotate(e);
                (n, gap.dot(n))
            } else if matches!(axis, JointAxis3d::Limited(..)) {
                (
                    if matches!(self.kind, Generic6Dof(_)) {
                        coordinate_axis(qa, relative, e)
                    } else {
                        twist_to_world.rotate(e)
                    },
                    swing_twist_angles[i - 3],
                )
            } else {
                // Unit-length axis for Motorized angular rows (never non-unit log_gradient).
                (qa.rotate(e), err.dot(e))
            };
            row(i, n, i >= 3, x, axis);
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn solve_swing_twist(
        &mut self,
        st: SwingTwistJoint3d,
        a: &mut Rigid,
        b: &mut Rigid,
        qa: Quat,
        qb: Quat,
        angular_k: SymMat3,
        h: f32,
        phase: Phase,
        s: Softness,
    ) {
        let warm = matches!(phase, Phase::Warm);
        let relative = qa.inv_mul(if qa.dot(qb) < 0. { -qb } else { qb });
        let (q_swing, q_twist) = decompose_swing_twist_x(relative);
        let twist_to_world = qa * q_swing;
        let axis_x = twist_to_world.rotate(Vec3::X);
        let axis_y = twist_to_world.rotate(Vec3::Y);
        let axis_z = twist_to_world.rotate(Vec3::Z);

        // 1. Solve optional angular PositionAndVelocity motor first so hard limits get last word.
        if let Some(m) = st.motor {
            let q_desired = qa * m.target_orientation;
            let e_world = q_desired.rotate(angular_error(q_desired, qb));
            let w_target = qa.rotate(m.target_angular_velocity);

            // Twist motor channel (about axis_x, stored in self.angular.x).
            if m.twist.max_torque > 0.0 {
                let cap = m.twist.max_torque * h;
                if warm {
                    self.angular.x = clamp_f32(self.angular.x, -cap, cap);
                    torque(a, b, axis_x * self.angular.x);
                } else {
                    let den = axis_x.dot(angular_k.mul_vec3(axis_x));
                    if den > 1e-20 && den.is_finite() {
                        let (sm, cfm) = m.twist.coefficients(h);
                        let old = self.angular.x;
                        let w_err = (b.state.ang_vel - a.state.ang_vel) - w_target;
                        let v = axis_x.dot(w_err);
                        let err_x = axis_x.dot(e_world);
                        let dp = -sm.mass_scale * (v + sm.bias_rate * err_x + cfm * old)
                            / (den + cfm)
                            - sm.impulse_scale * old;
                        let next = flush_subnormal_f32(clamp_f32(old + dp, -cap, cap));
                        self.angular.x = next;
                        torque(a, b, axis_x * (next - old));
                    }
                }
            } else {
                self.angular.x = 0.0;
            }

            // Coupled 2x2 swing motor channel (about axis_y & axis_z, stored in self.angular.y/z).
            if m.swing.max_torque > 0.0 {
                let cap = m.swing.max_torque * h;
                if warm {
                    let (py, pz) = clamp_disk_2d(self.angular.y, self.angular.z, cap);
                    self.angular.y = py;
                    self.angular.z = pz;
                    torque(a, b, axis_y * py + axis_z * pz);
                } else {
                    let ky = angular_k.mul_vec3(axis_y);
                    let kz = angular_k.mul_vec3(axis_z);
                    let (sm, cfm) = m.swing.coefficients(h);
                    let mass = crate::mass::solve_spd2(SymMat2 {
                        xx: axis_y.dot(ky) + cfm,
                        xy: axis_z.dot(ky),
                        yy: axis_z.dot(kz) + cfm,
                    });
                    let old_y = self.angular.y;
                    let old_z = self.angular.z;
                    let w_err = (b.state.ang_vel - a.state.ang_vel) - w_target;
                    let rhs_y = axis_y.dot(w_err + e_world * sm.bias_rate) + cfm * old_y;
                    let rhs_z = axis_z.dot(w_err + e_world * sm.bias_rate) + cfm * old_z;
                    let dy = -(mass.xx * rhs_y + mass.xy * rhs_z) * sm.mass_scale
                        - old_y * sm.impulse_scale;
                    let dz = -(mass.xy * rhs_y + mass.yy * rhs_z) * sm.mass_scale
                        - old_z * sm.impulse_scale;
                    let (ny, nz) = clamp_disk_2d(old_y + dy, old_z + dz, cap);
                    self.angular.y = ny;
                    self.angular.z = nz;
                    torque(a, b, axis_y * (ny - old_y) + axis_z * (nz - old_z));
                }
            } else {
                self.angular.y = 0.0;
                self.angular.z = 0.0;
            }
        } else {
            self.angular = Vec3::ZERO;
        }

        // 2. Elliptical swing cone limit (stored in self.rows[0..2]).
        let ay_max = st.plane_half_cone_angle;
        let az_max = st.normal_half_cone_angle;
        let y_locked = ay_max <= 1e-4;
        let z_locked = az_max <= 1e-4;
        let y_free = ay_max >= PI - 1e-5;
        let z_free = az_max >= PI - 1e-5;
        if y_locked && z_locked {
            let (axes_2, errs_2) = hinge_perpendicular_rows(qa, qb);
            let mut pair = [self.rows[0], self.rows[1]];
            solve_angular_pair_2x2(a, b, angular_k, axes_2, errs_2, &mut pair, warm, s);
            self.rows[0] = pair[0];
            self.rows[1] = pair[1];
        } else if y_locked {
            let err_y = locked_swing_error(q_swing.y, q_swing.w);
            solve_angular_bilateral(a, b, angular_k, axis_y, err_y, &mut self.rows[0], warm, s);
            if z_free {
                self.rows[1] = 0.0;
            } else {
                let ang_z = 2.0 * atan2(q_swing.z, q_swing.w);
                solve_angular_limit(
                    a,
                    b,
                    angular_k,
                    axis_z,
                    ang_z,
                    -az_max,
                    az_max,
                    &mut self.rows[1],
                    h,
                    warm,
                    s,
                );
            }
        } else if z_locked {
            let err_z = locked_swing_error(q_swing.z, q_swing.w);
            solve_angular_bilateral(a, b, angular_k, axis_z, err_z, &mut self.rows[1], warm, s);
            if y_free {
                self.rows[0] = 0.0;
            } else {
                let ang_y = 2.0 * atan2(q_swing.y, q_swing.w);
                solve_angular_limit(
                    a,
                    b,
                    angular_k,
                    axis_y,
                    ang_y,
                    -ay_max,
                    ay_max,
                    &mut self.rows[0],
                    h,
                    warm,
                    s,
                );
            }
        } else if y_free && z_free {
            self.rows[0] = 0.0;
            self.rows[1] = 0.0;
        } else {
            self.rows[1] = 0.0;
            let a_el = sin(ay_max * 0.5);
            let b_el = sin(az_max * 0.5);
            let px = q_swing.y;
            let py = q_swing.z;
            let nx = px / a_el;
            let ny = py / b_el;
            let f = nx * nx + ny * ny;
            if f > 1.0 {
                let (cx, cy) = ellipse_closest_point(a_el, b_el, px, py);
                let cw = sqrt_f32(max_f32(0.0, 1.0 - cx * cx - cy * cy));
                let q_clamped = Quat::from_xyzw(0.0, cx, cy, cw).normalize();
                let cur_x = twist_to_world.rotate(Vec3::X);
                let des_x = (qa * q_clamped).rotate(Vec3::X);
                let cross = des_x.cross(cur_x);
                let sin_err = cross.length();
                let cos_err = des_x.dot(cur_x);
                let axis = if sin_err > 1e-6 {
                    cross * (1.0 / sin_err)
                } else {
                    twist_to_world
                        .rotate(Vec3::new(0.0, px / (a_el * a_el), py / (b_el * b_el)))
                        .normalize_or_zero()
                };
                let err = atan2(sin_err, cos_err);
                if axis != Vec3::ZERO {
                    if warm {
                        self.rows[0] = min_f32(self.rows[0], 0.0);
                        torque(a, b, axis * self.rows[0]);
                    } else {
                        let den = axis.dot(angular_k.mul_vec3(axis));
                        if den > 1e-20 && den.is_finite() {
                            let old = self.rows[0];
                            let v = axis.dot(b.state.ang_vel - a.state.ang_vel);
                            let dp = -s.mass_scale * (v + s.bias_rate * err) / den
                                - s.impulse_scale * old;
                            let next = flush_subnormal_f32(min_f32(old + dp, 0.0));
                            self.rows[0] = next;
                            torque(a, b, axis * (next - old));
                        }
                    }
                }
            } else if warm {
                self.rows[0] = 0.0;
            } else if f > 1e-12 {
                let gradient = Vec3::new(0.0, px / (a_el * a_el), py / (b_el * b_el));
                let axis = twist_to_world.rotate(gradient).normalize_or_zero();
                if axis != Vec3::ZERO {
                    let margin = if a_el == b_el {
                        // On a circle the normal is radial and its exact angular arc is known.
                        let r = sqrt_f32(px * px + py * py);
                        let bound = min_f32(r / sqrt_f32(f), 1.0);
                        max_f32(0.0, 2.0 * (asin(bound) - asin(min_f32(r, 1.0))))
                    } else {
                        // Positive root along the ellipse normal, rationalized near the rim.
                        let normal = gradient.normalize_or_zero();
                        let dx = normal.y / a_el;
                        let dy = normal.z / b_el;
                        let a2 = dx * dx + dy * dy;
                        let half_b = nx * dx + ny * dy;
                        let t = (1.0 - f) / (half_b + sqrt_f32(half_b * half_b + a2 * (1.0 - f)));
                        2.0 * t / sqrt_f32(max_f32(1e-12, 1.0 - px * px - py * py))
                    };
                    let v = axis.dot(b.state.ang_vel - a.state.ang_vel);
                    let old = self.rows[0];
                    if v * h > margin || old != 0.0 {
                        let den = axis.dot(angular_k.mul_vec3(axis));
                        if den > 1e-20 && den.is_finite() {
                            let dp = -(v - margin / h) / den;
                            let next = flush_subnormal_f32(min_f32(old + dp, 0.0));
                            self.rows[0] = next;
                            torque(a, b, axis * (next - old));
                        }
                    }
                } else {
                    self.rows[0] = 0.0;
                }
            } else {
                self.rows[0] = 0.0;
            }
        }

        // 3. Twist is undefined at antipodal swing. Discard stale stop impulses too.
        if relative.w * relative.w + relative.x * relative.x < 1e-6 {
            self.rows[2] = 0.0;
            return;
        }
        let twist_angle = 2.0 * atan2(q_twist.x, q_twist.w);
        match normalize_angular_limits(st.twist_min, st.twist_max) {
            AngularLimitRange3d::Free => {
                self.rows[2] = 0.0;
            }
            AngularLimitRange3d::Locked(target) => {
                solve_angular_bilateral(
                    a,
                    b,
                    angular_k,
                    axis_x,
                    wrap(twist_angle - target),
                    &mut self.rows[2],
                    warm,
                    s,
                );
            }
            AngularLimitRange3d::Limited(lo, hi) => {
                solve_angular_limit(
                    a,
                    b,
                    angular_k,
                    axis_x,
                    twist_angle,
                    lo,
                    hi,
                    &mut self.rows[2],
                    h,
                    warm,
                    s,
                );
            }
        }
    }
}
fn swing_cone_axis(qa: Quat, twist_to_world: Quat, q_swing: Quat, st: SwingTwistJoint3d) -> Vec3 {
    let a_el = sin(st.plane_half_cone_angle * 0.5);
    let b_el = sin(st.normal_half_cone_angle * 0.5);
    if a_el <= 1e-6 || b_el <= 1e-6 {
        return Vec3::ZERO;
    }
    let px = q_swing.y;
    let py = q_swing.z;
    let nx = px / a_el;
    let ny = py / b_el;
    if nx * nx + ny * ny > 1.0 {
        let (cx, cy) = ellipse_closest_point(a_el, b_el, px, py);
        let cw = sqrt_f32(max_f32(0.0, 1.0 - cx * cx - cy * cy));
        let q_clamped = Quat::from_xyzw(0.0, cx, cy, cw).normalize();
        let cross = (qa * q_clamped)
            .rotate(Vec3::X)
            .cross(twist_to_world.rotate(Vec3::X));
        let len = cross.length();
        if len > 1e-6 {
            return cross * (1.0 / len);
        }
    }
    twist_to_world
        .rotate(Vec3::new(0.0, px / (a_el * a_el), py / (b_el * b_el)))
        .normalize_or_zero()
}
#[allow(clippy::too_many_arguments)]
fn solve_angular_pair_2x2(
    a: &mut Rigid,
    b: &mut Rigid,
    angular_k: SymMat3,
    axes: [Vec3; 2],
    errors: [f32; 2],
    cache: &mut [f32; 2],
    warm: bool,
    s: Softness,
) {
    let [n0, n1] = axes;
    let [dp0, dp1] = if warm {
        *cache
    } else {
        let k0 = angular_k.mul_vec3(n0);
        let k1 = angular_k.mul_vec3(n1);
        let mass = crate::mass::solve_spd2(SymMat2 {
            xx: n0.dot(k0),
            xy: n1.dot(k0),
            yy: n1.dot(k1),
        });
        let w = b.state.ang_vel - a.state.ang_vel;
        let rhs0 = n0.dot(w) + errors[0] * s.bias_rate;
        let rhs1 = n1.dot(w) + errors[1] * s.bias_rate;
        let dp0 = -(mass.xx * rhs0 + mass.xy * rhs1) * s.mass_scale - cache[0] * s.impulse_scale;
        let dp1 = -(mass.xy * rhs0 + mass.yy * rhs1) * s.mass_scale - cache[1] * s.impulse_scale;
        cache[0] = flush_subnormal_f32(cache[0] + dp0);
        cache[1] = flush_subnormal_f32(cache[1] + dp1);
        [dp0, dp1]
    };
    torque(a, b, n0 * dp0 + n1 * dp1);
}
// Along the swung child axis, d(2 asin(u))/dtheta = sqrt(1-u²)/w.
// Convert the out-of-plane error to the unit row's displacement. Without
// this factor a small corrective rotation can flip the twist near pi.
fn locked_swing_error(component: f32, w: f32) -> f32 {
    let u = clamp_f32(component, -1.0, 1.0);
    let scale = sqrt_f32(max_f32(0.0, 1.0 - u * u));
    2.0 * asin(u) * if scale > w { w / scale } else { 1.0 }
}

#[allow(clippy::too_many_arguments)]
fn solve_angular_bilateral(
    a: &mut Rigid,
    b: &mut Rigid,
    angular_k: SymMat3,
    axis: Vec3,
    error: f32,
    cache: &mut f32,
    warm: bool,
    s: Softness,
) {
    let p = if warm {
        *cache
    } else {
        let den = axis.dot(angular_k.mul_vec3(axis));
        if den <= 1e-20 || !den.is_finite() {
            return;
        }
        let old = *cache;
        let v = axis.dot(b.state.ang_vel - a.state.ang_vel);
        let dp = -s.mass_scale * (v + s.bias_rate * error) / den - s.impulse_scale * old;
        *cache = flush_subnormal_f32(old + dp);
        *cache - old
    };
    torque(a, b, axis * p);
}
#[allow(clippy::too_many_arguments)]
fn solve_angular_limit(
    a: &mut Rigid,
    b: &mut Rigid,
    angular_k: SymMat3,
    axis: Vec3,
    angle: f32,
    lo_angle: f32,
    hi_angle: f32,
    cache: &mut f32,
    h: f32,
    warm: bool,
    s: Softness,
) {
    let (lower, upper) = limit_gaps(angle, lo_angle, hi_angle, true);
    let speed = axis.dot(b.state.ang_vel - a.state.ang_vel);
    let mut speculative = false;
    let (error, lo, hi, target) = if lower >= 0.0 && upper <= 0.0 {
        if warm {
            *cache = 0.0;
            return;
        }
        speculative = true;
        if speed * h < -lower {
            (0.0, 0.0, f32::MAX, -lower / h)
        } else if speed * h > -upper {
            (0.0, -f32::MAX, 0.0, -upper / h)
        } else if *cache > 0.0 {
            (0.0, 0.0, f32::MAX, -lower / h)
        } else if *cache < 0.0 {
            (0.0, -f32::MAX, 0.0, -upper / h)
        } else {
            return;
        }
    } else if lower < 0.0 {
        (lower, 0.0, f32::MAX, 0.0)
    } else {
        (upper, -f32::MAX, 0.0, 0.0)
    };
    if warm {
        *cache = clamp_f32(*cache, lo, hi);
    }
    let mut p = *cache;
    if !warm {
        let den = axis.dot(angular_k.mul_vec3(axis));
        if den <= 1e-20 || !den.is_finite() {
            return;
        }
        let c = if speculative { Softness::RIGID } else { s };
        let dp = -c.mass_scale * (speed - target + c.bias_rate * error) / den - c.impulse_scale * p;
        *cache = flush_subnormal_f32(clamp_f32(p + dp, lo, hi));
        p = *cache - p;
    }
    torque(a, b, axis * p);
}
fn from_locked_linear(axes: &mut [JointAxis3d], q: Quat) -> [Vec3; 3] {
    let mut columns = [Vec3::ZERO; 3];
    for (i, e) in [Vec3::X, Vec3::Y, Vec3::Z].into_iter().enumerate() {
        if matches!(axes[i], JointAxis3d::Locked) {
            columns[i] = q.rotate(e);
            axes[i] = JointAxis3d::Free;
        }
    }
    columns
}
// Signed displacement from each boundary, unwrapped inside the allowed arc.
fn limit_gaps(x: f32, l: f32, u: f32, angular: bool) -> (f32, f32) {
    if !angular {
        return (x - l, x - u);
    }
    let width = if l > u { u - l + TAU } else { u - l };
    let mut d = x - l;
    if d < 0. {
        d += TAU;
    }
    if d > width && TAU - d < d - width {
        d -= TAU;
    }
    (d, d - width)
}
// Transpose of the inverse left Jacobian of log(R_a^T R_b).
#[cfg(test)]
fn log_gradient(r: Vec3, e: Vec3) -> Vec3 {
    let t2 = r.length_squared();
    let k = if t2 < 0.001 {
        1. / 12. + t2 / 720.
    } else {
        let h = 0.5 * sqrt_f32(t2);
        let (sin, cos) = sin_cos(h);
        (1. - h * cos / sin) / t2
    };
    e + r.cross(e) * 0.5 + r.cross(r.cross(e)) * k
}
// Differentiate the swing and twist atan2 coordinates under a left increment in A.
fn coordinate_axis(qa: Quat, q: Quat, e: Vec3) -> Vec3 {
    let d = q.w * q.w + q.x * q.x;
    if d <= 1e-10 {
        return qa.rotate(e);
    }
    if e == Vec3::X {
        return qa.rotate(twist_gradient(q, e));
    }
    let v = Vec3::new(q.x, q.y, q.z);
    let grad = |axis: Vec3| axis * q.w + v.cross(axis);
    let dx = grad(Vec3::X);
    let dd = (dx * q.x - v * q.w) * 2.;
    let (a, da) = if e == Vec3::Y {
        (
            q.w * q.y - q.x * q.z,
            grad(Vec3::Y) * q.w - v * q.y - dx * q.z - grad(Vec3::Z) * q.x,
        )
    } else {
        (
            q.w * q.z + q.x * q.y,
            grad(Vec3::Z) * q.w - v * q.z + dx * q.y + grad(Vec3::Y) * q.x,
        )
    };
    qa.rotate((da * d - dd * a) * (1. / (d * d + a * a)))
}
fn twist_gradient(q: Quat, e: Vec3) -> Vec3 {
    let v = Vec3::new(q.x, q.y, q.z);
    let t = v.dot(e);
    let den = q.w * q.w + t * t;
    if den <= 1e-12 {
        return Vec3::ZERO;
    }
    (e * (q.w * q.w) + v.cross(e) * q.w + v * t) * (1. / den)
}
fn bounded(v: Vec3, cap: f32) -> Vec3 {
    let a = v.abs();
    let scale = max_f32(a.x, max_f32(a.y, a.z));
    if scale == 0. {
        return Vec3::ZERO;
    }
    let unit = v * (1. / scale);
    let bound = cap / unit.length();
    if scale > bound { unit * bound } else { v }
}
fn basis_quat_from_twist_plane(twist: Vec3, plane: Vec3) -> Quat {
    let x = twist.normalize_or_zero();
    let y = plane.cross(x).normalize_or_zero();
    if x == Vec3::ZERO || y == Vec3::ZERO {
        return Quat::from_xyzw(0.0, 0.0, 0.0, 0.0);
    }
    let z = x.cross(y);
    Quat::from_mat3(Mat3 {
        x_axis: x,
        y_axis: y,
        z_axis: z,
    })
}

impl Default for Joint {
    fn default() -> Self {
        Self::new(Default::default(), JointKind3d::Spherical)
    }
}
/// Describes how two bodies may move relative to one another.
///
/// Each [JointFrame3d] anchor is local to its body. The frame's X axis is the
/// hinge axis for [Self::revolute] and the direction of travel for [Self::prismatic].
/// Create the joint once and keep its handle across ticks. Connected bodies
/// ignore one another in collision detection by default.
///
/// ```rust
/// use baryx_3d::{BodyDesc3d, JointDesc3d, JointFrame3d, PhysicsError, Vec3, World3d};
/// # fn main() -> Result<(), PhysicsError> {
/// let mut world = World3d::new();
/// let rail = world.create_body(BodyDesc3d::static_at(Vec3::ZERO))?;
/// let slider = world.create_body(BodyDesc3d::dynamic_at(Vec3::ZERO))?;
/// let travel = Some((0.0, 1.5));
/// let joint = JointDesc3d::prismatic(rail, slider, JointFrame3d::default(), travel, None);
/// let id = world.create_joint(joint)?;
/// world.step(1.0 / 60.0)?;
/// world.destroy_joint(id)?;
/// # Ok(()) }
/// ```
///
/// # Errors
///
/// Constructors only build the descriptor. [crate::World3dCore::create_joint]
/// rejects stale or identical handles, non-finite data, degenerate axes,
/// invalid ratios or limits, nonpositive failure thresholds and negative
/// motor effort budgets with [PhysicsError].
#[derive(Clone, Copy, Debug, PartialEq)]
#[non_exhaustive]
pub struct JointDesc3d {
    /// First endpoint.
    pub body_a: BodyId,
    /// Second endpoint.
    pub body_b: BodyId,
    /// Joint coordinates.
    pub frame: JointFrame3d,
    /// Equation set.
    pub kind: JointKind3d,
    /// Allow endpoint collisions.
    pub collide_connected: bool,
    /// Break when the peak linear reaction strictly exceeds this positive force (N).
    pub break_force: Option<f32>,
    /// Break when the peak angular reaction strictly exceeds this positive torque (N m).
    pub break_torque: Option<f32>,
    /// Positive frequencies configure a compliant user spring (retained in both Push and Relax).
    /// Zero selects the structural rigid constraint preset (60 Hz, damping ratio 2, quarter-cycle
    /// cap in Push and rigid velocity projection in Relax).
    pub hertz: f32,
    /// Damping ratio.
    pub zeta: f32,
    /// Additional component substeps.
    pub extra_substeps: u32,
    /// Extra sweeps per phase.
    pub extra_solver_iterations: u32,
    /// Opaque host tag persisted through snapshots and binary archives.
    pub user_data: u64,
}
impl JointDesc3d {
    /// Build a rigid joint with collision suppression (`hertz = 0.0`).
    pub fn new(body_a: BodyId, body_b: BodyId, frame: JointFrame3d, kind: JointKind3d) -> Self {
        Self {
            body_a,
            body_b,
            frame,
            kind,
            hertz: 0.0,
            zeta: 1.0,
            collide_connected: false,
            break_force: None,
            break_torque: None,
            extra_substeps: 0,
            extra_solver_iterations: 0,
            user_data: 0,
        }
    }
    /// Attach an opaque host tag to this joint.
    pub fn with_user_data(mut self, user_data: u64) -> Self {
        self.user_data = user_data;
        self
    }
    /// Set a positive linear failure threshold in newtons.
    pub fn with_break_force(mut self, force: f32) -> Self {
        self.break_force = Some(force);
        self
    }
    /// Set a positive angular failure threshold in newton metres.
    pub fn with_break_torque(mut self, torque: f32) -> Self {
        self.break_torque = Some(torque);
        self
    }
    /// Couple shaft velocities so that omega_a + ratio * omega_b = 0.
    pub fn gear(body_a: BodyId, body_b: BodyId, axis_a: Vec3, axis_b: Vec3, ratio: f32) -> Self {
        Self::new(
            body_a,
            body_b,
            Default::default(),
            JointKind3d::Gear(GearJoint3d {
                axis_a,
                axis_b,
                ratio,
            }),
        )
    }
    /// Couple rack travel to pinion angle with pitch radius in metres per radian.
    pub fn rack_and_pinion(
        rack_body: BodyId,
        pinion_body: BodyId,
        rack_axis: Vec3,
        pinion_axis: Vec3,
        pitch_radius: f32,
    ) -> Self {
        Self::new(
            rack_body,
            pinion_body,
            Default::default(),
            JointKind3d::RackAndPinion(RackAndPinionJoint3d {
                slide_axis_a: rack_axis,
                hinge_axis_b: pinion_axis,
                pitch_radius,
            }),
        )
    }
    /// Attach two local points to a cable via world supports (Vec3 or DVec3).
    /// With slack enabled the cable can pull but never push.
    #[allow(clippy::too_many_arguments)]
    pub fn pulley(
        body_a: BodyId,
        body_b: BodyId,
        ground_anchor_a: impl Into<DVec3>,
        ground_anchor_b: impl Into<DVec3>,
        local_anchor_a: Vec3,
        local_anchor_b: Vec3,
        ratio: f32,
        max_length: f32,
        allow_slack: bool,
    ) -> Self {
        Self::new(
            body_a,
            body_b,
            JointFrame3d {
                local_anchor_a,
                local_anchor_b,
                ..Default::default()
            },
            JointKind3d::Pulley(PulleyJoint3d {
                ground_anchor_a: ground_anchor_a.into(),
                ground_anchor_b: ground_anchor_b.into(),
                ratio,
                max_length,
                allow_slack,
            }),
        )
    }
    /// Construct a Spherical joint.
    pub fn spherical(a: BodyId, b: BodyId, frame: JointFrame3d) -> Self {
        Self::new(a, b, frame, JointKind3d::Spherical)
    }
    /// Construct a Fixed joint.
    pub fn fixed(a: BodyId, b: BodyId, frame: JointFrame3d) -> Self {
        Self::new(a, b, frame, JointKind3d::Fixed)
    }
    /// Construct a Distance joint.
    pub fn distance(a: BodyId, b: BodyId, frame: JointFrame3d, min: f32, max: f32) -> Self {
        Self::new(a, b, frame, JointKind3d::Distance(min, max))
    }
    /// Construct a Revolute joint.
    pub fn revolute(
        a: BodyId,
        b: BodyId,
        frame: JointFrame3d,
        limits: Option<(f32, f32)>,
        drive: Option<JointDrive3d>,
    ) -> Self {
        Self::new(a, b, frame, JointKind3d::Revolute(limits, drive))
    }
    /// Construct a Prismatic joint.
    pub fn prismatic(
        a: BodyId,
        b: BodyId,
        frame: JointFrame3d,
        limits: Option<(f32, f32)>,
        drive: Option<JointDrive3d>,
    ) -> Self {
        Self::new(a, b, frame, JointKind3d::Prismatic(limits, drive))
    }
    /// Construct a Motor joint.
    pub fn motor(
        a: BodyId,
        b: BodyId,
        frame: JointFrame3d,
        linear: Vec3,
        angular: Vec3,
        force: f32,
        torque: f32,
    ) -> Self {
        Self::new(
            a,
            b,
            frame,
            JointKind3d::Motor(linear, angular, force, torque),
        )
    }
    /// Construct a Generic6Dof joint.
    pub fn generic_6dof(a: BodyId, b: BodyId, frame: JointFrame3d, axes: [JointAxis3d; 6]) -> Self {
        Self::new(a, b, frame, JointKind3d::Generic6Dof(axes))
    }
    /// Construct a native SwingTwist joint from an explicit joint frame.
    pub fn swing_twist(
        a: BodyId,
        b: BodyId,
        frame: JointFrame3d,
        settings: SwingTwistJoint3d,
    ) -> Self {
        Self::new(a, b, frame, JointKind3d::SwingTwist(settings))
    }
    /// Construct a [`PathConstraint3d`] binding body B's joint anchor onto a spline registered in
    /// the world and expressed in body A's joint frame.
    pub fn path(a: BodyId, b: BodyId, frame: JointFrame3d, settings: PathConstraint3d) -> Self {
        Self::new(a, b, frame, JointKind3d::Path(settings))
    }
    /// Construct a native SwingTwist joint from local anchors and `(twist, plane)` axis pairs.
    #[allow(clippy::too_many_arguments)]
    pub fn swing_twist_from_axes(
        body_a: BodyId,
        body_b: BodyId,
        local_anchor_a: Vec3,
        local_anchor_b: Vec3,
        local_twist_axis_a: Vec3,
        local_plane_axis_a: Vec3,
        local_twist_axis_b: Vec3,
        local_plane_axis_b: Vec3,
        settings: SwingTwistJoint3d,
    ) -> Self {
        let frame = JointFrame3d {
            local_anchor_a,
            local_anchor_b,
            local_rot_a: basis_quat_from_twist_plane(local_twist_axis_a, local_plane_axis_a),
            local_rot_b: basis_quat_from_twist_plane(local_twist_axis_b, local_plane_axis_b),
        };
        Self::new(body_a, body_b, frame, JointKind3d::SwingTwist(settings))
    }
    pub(crate) fn breakable(&self) -> bool {
        self.break_force.is_some() || self.break_torque.is_some()
    }
    pub(crate) fn validate(&mut self) -> Result<(), PhysicsError> {
        if self.body_a == self.body_b {
            return Err(PhysicsError::InvalidHandle);
        }
        for threshold in [self.break_force, self.break_torque].into_iter().flatten() {
            finite(threshold.is_finite())?;
            check(threshold > 0.)?;
        }
        let normalize = |axis: &mut Vec3| {
            finite(axis.is_finite())?;
            *axis = axis.normalize_or_zero();
            check(*axis != Vec3::ZERO)
        };
        match &mut self.kind {
            Gear(g) => {
                normalize(&mut g.axis_a)?;
                normalize(&mut g.axis_b)?;
            }
            RackAndPinion(r) => {
                normalize(&mut r.slide_axis_a)?;
                normalize(&mut r.hinge_axis_b)?;
            }
            SwingTwist(st) => {
                if let Some(m) = &mut st.motor {
                    m.target_orientation = rotation(m.target_orientation)?;
                }
            }
            Path(pc) => {
                pc.validate_basic()?;
            }
            _ => {}
        }
        self.frame.local_rot_a = rotation(self.frame.local_rot_a)?;
        self.frame.local_rot_b = rotation(self.frame.local_rot_b)?;
        finite(
            self.frame.local_anchor_a.is_finite()
                && self.frame.local_anchor_b.is_finite()
                && self.hertz.is_finite()
                && self.zeta.is_finite(),
        )?;
        check(
            self.hertz >= 0.0
                && self.zeta >= 0.0
                && self.extra_substeps <= 64
                && self.extra_solver_iterations <= 64,
        )?;
        let drive = |d: JointDrive3d| {
            d.speed.is_finite() && d.max_effort.is_finite() && d.max_effort >= 0.0
        };
        let bounds = |(l, u): (f32, f32), ang: bool| {
            l.is_finite()
                && u.is_finite()
                && if ang {
                    abs_f32(l) <= PI && abs_f32(u) <= PI
                } else {
                    l <= u
                }
        };
        let spring_finite = |sp: AngularMotorSpring3d| {
            sp.frequency.is_finite() && sp.damping_ratio.is_finite() && sp.max_torque.is_finite()
        };
        let spring_valid = |sp: AngularMotorSpring3d| {
            ((sp.frequency >= 0.0 && sp.damping_ratio >= 0.0)
                || (sp.frequency <= 0.0 && sp.damping_ratio <= 0.0))
                && sp.max_torque >= 0.0
        };
        use JointKind3d::*;
        let drive_finite = |d: JointDrive3d| d.speed.is_finite() && d.max_effort.is_finite();
        finite(match self.kind {
            Gear(g) => g.ratio.is_finite(),
            RackAndPinion(r) => r.pitch_radius.is_finite(),
            Pulley(p) => {
                p.ground_anchor_a.is_finite()
                    && p.ground_anchor_b.is_finite()
                    && p.ratio.is_finite()
                    && p.max_length.is_finite()
            }
            Spherical | Fixed => true,
            Distance(l, u) => l.is_finite() && u.is_finite(),
            Prismatic(b, d) | Revolute(b, d) => {
                b.is_none_or(|(l, u)| l.is_finite() && u.is_finite()) && d.is_none_or(drive_finite)
            }
            Motor(v, w, f, t) => v.is_finite() && w.is_finite() && f.is_finite() && t.is_finite(),
            Generic6Dof(spec) => spec.into_iter().all(|a| match a {
                JointAxis3d::Limited(l, u) => l.is_finite() && u.is_finite(),
                JointAxis3d::Motorized(d) => drive_finite(d),
                _ => true,
            }),
            SwingTwist(st) => {
                st.normal_half_cone_angle.is_finite()
                    && st.plane_half_cone_angle.is_finite()
                    && st.twist_min.is_finite()
                    && st.twist_max.is_finite()
                    && st.motor.is_none_or(|m| {
                        m.target_orientation.is_finite()
                            && m.target_angular_velocity.is_finite()
                            && spring_finite(m.swing)
                            && spring_finite(m.twist)
                    })
            }
            Path(_) => true,
        })?;
        check(match self.kind {
            Gear(g) => g.ratio != 0.,
            RackAndPinion(r) => r.pitch_radius > 0.,
            Pulley(p) => p.ratio > 0. && p.max_length >= 0.,
            Spherical | Fixed | Path(_) => true,
            Distance(l, u) => l >= 0.0 && u > 0.0 && bounds((l, u), false),
            Revolute(b, d) | Prismatic(b, d) => {
                b.is_none_or(|v| bounds(v, matches!(self.kind, Revolute(..))))
                    && d.is_none_or(drive)
            }
            Motor(v, w, f, t) => {
                v.is_finite()
                    && w.is_finite()
                    && f.is_finite()
                    && t.is_finite()
                    && f >= 0.0
                    && t >= 0.0
            }
            Generic6Dof(spec) => spec.into_iter().enumerate().all(|(i, a)| match a {
                JointAxis3d::Limited(l, u) => bounds((l, u), i >= 3),
                JointAxis3d::Motorized(d) => drive(d),
                _ => true,
            }),
            SwingTwist(st) => {
                st.normal_half_cone_angle >= 0.0
                    && st.normal_half_cone_angle <= PI
                    && st.plane_half_cone_angle >= 0.0
                    && st.plane_half_cone_angle <= PI
                    && abs_f32(st.twist_min) <= PI
                    && abs_f32(st.twist_max) <= PI
                    && st
                        .motor
                        .is_none_or(|m| spring_valid(m.swing) && spring_valid(m.twist))
            }
        })
    }
}

impl JointDesc3d {
    pub(crate) fn prevents_sleep<P: WorldPos3>(
        &self,
        body_a: &BodySim3d<P>,
        body_b: &BodySim3d<P>,
        phase: f32,
        tol: f32,
        paths: &PathRegistry,
    ) -> bool {
        let (qa, qb) = (body_a.rotation, body_b.rotation);
        let gap = body_b.position.sub_to_f32(body_a.position);
        use JointKind3d::*;
        let f = self.frame;
        let gap = gap + qb.rotate(f.local_anchor_b) - qa.rotate(f.local_anchor_a);
        let a = qa * f.local_rot_a;
        let b = qb * f.local_rot_b;
        let x = a.inv_rotate(gap);
        let err = angular_error(a, b);
        let q = a.inv_mul(if a.dot(b) < 0. { -b } else { b });
        let (q_swing, q_twist) = decompose_swing_twist_x(q);
        let st_angles = [
            2.0 * atan2(q_twist.x, q_twist.w),
            2.0 * atan2(q_swing.y, q_swing.w),
            2.0 * atan2(q_swing.z, q_swing.w),
        ];
        let drive = |d: JointDrive3d| d.max_effort > 0. && d.speed != 0.;
        let outside = |v, l, u, angular| {
            if angular {
                match normalize_angular_limits(l, u) {
                    AngularLimitRange3d::Free => false,
                    AngularLimitRange3d::Locked(target) => abs_f32(wrap(v - target)) > tol,
                    AngularLimitRange3d::Limited(lo, hi) => {
                        let (dl, du) = limit_gaps(v, lo, hi, true);
                        dl < -tol || du > tol
                    }
                }
            } else {
                let (lo, hi) = limit_gaps(v, l, u, false);
                lo < -tol || hi > tol
            }
        };
        let anchor = gap.length_squared() > tol * tol;
        match self.kind {
            // Mechanical coordinates have independent world references. The
            // endpoint gap alone does not indicate an unsupported load.
            Gear(_) | RackAndPinion(_) => abs_f32(phase) > tol,
            Pulley(p) => {
                let da = body_a.position.to_dvec3().sub_to_f32(p.ground_anchor_a)
                    + qa.rotate(f.local_anchor_a);
                let db = body_b.position.to_dvec3().sub_to_f32(p.ground_anchor_b)
                    + qb.rotate(f.local_anchor_b);
                let error = da.length() + p.ratio * db.length() - p.max_length;
                error > tol || (!p.allow_slack && error < -tol)
            }
            Spherical => anchor,
            Fixed => anchor || err.length_squared() > tol * tol,
            Distance(l, u) => outside(gap.length(), l, u, false),
            Motor(v, w, f, t) => (f > 0. && v != Vec3::ZERO) || (t > 0. && w != Vec3::ZERO),
            Revolute(bounds, d) => {
                let (_, [c0, c1]) = hinge_perpendicular_rows(a, b);
                anchor
                    || d.is_some_and(drive)
                    || c0 * c0 + c1 * c1 > tol * tol
                    || bounds.is_some_and(|(l, u)| outside(st_angles[0], l, u, true))
            }
            Prismatic(bounds, d) => {
                x.y * x.y + x.z * x.z > tol * tol
                    || err.length_squared() > tol * tol
                    || d.is_some_and(drive)
                    || bounds.is_some_and(|(l, u)| outside(x.x, l, u, false))
            }
            SwingTwist(st) => {
                if anchor || outside(st_angles[0], st.twist_min, st.twist_max, true) {
                    return true;
                }
                if let Some(m) = st.motor {
                    let q_desired = a * m.target_orientation;
                    let motor_frame = a * q_swing;
                    let me = motor_frame.inv_rotate(q_desired.rotate(angular_error(q_desired, b)));
                    let target = motor_frame.inv_rotate(a.rotate(m.target_angular_velocity));
                    if m.twist.max_torque > 0.0
                        && (target.x != 0.0 || (m.twist.drives_position() && abs_f32(me.x) > tol))
                    {
                        return true;
                    }
                    if m.swing.max_torque > 0.0
                        && (target.y != 0.0
                            || target.z != 0.0
                            || (m.swing.drives_position() && me.y * me.y + me.z * me.z > tol * tol))
                    {
                        return true;
                    }
                }
                let ay = st.plane_half_cone_angle;
                let az = st.normal_half_cone_angle;
                if ay <= 1e-4 && az <= 1e-4 {
                    let (_, [c0, c1]) = hinge_perpendicular_rows(a, b);
                    c0 * c0 + c1 * c1 > tol * tol
                } else if ay <= 1e-4 {
                    abs_f32(st_angles[1]) > tol
                        || (az < PI - 1e-5 && abs_f32(st_angles[2]) > az + tol)
                } else if az <= 1e-4 {
                    abs_f32(st_angles[2]) > tol
                        || (ay < PI - 1e-5 && abs_f32(st_angles[1]) > ay + tol)
                } else if ay >= PI - 1e-5 && az >= PI - 1e-5 {
                    false
                } else {
                    let a_el = sin(min_f32(ay + tol, PI) * 0.5);
                    let b_el = sin(min_f32(az + tol, PI) * 0.5);
                    let nx = q_swing.y / a_el;
                    let ny = q_swing.z / b_el;
                    nx * nx + ny * ny > 1.0
                }
            }
            Generic6Dof(axes) => axes.into_iter().enumerate().any(|(i, axis)| {
                let e = [Vec3::X, Vec3::Y, Vec3::Z][i % 3];
                match axis {
                    JointAxis3d::Free => false,
                    JointAxis3d::Motorized(d) => drive(d),
                    JointAxis3d::Locked => {
                        abs_f32(if i < 3 { x.dot(e) } else { st_angles[i - 3] }) > tol
                    }
                    JointAxis3d::Limited(l, u) => outside(
                        if i < 3 { x.dot(e) } else { st_angles[i - 3] },
                        l,
                        u,
                        i >= 3,
                    ),
                }
            }),
            Path(pc) => {
                let Some(path) = paths.get(pc.path_id) else {
                    return false;
                };
                let frac = path.closest_point(x, phase);
                let sample = path.evaluate(frac);
                let off = x - sample.position;
                let perp_sq = off.dot(sample.normal) * off.dot(sample.normal)
                    + off.dot(sample.binormal) * off.dot(sample.binormal);
                if perp_sq > tol * tol {
                    return true;
                }
                if let Some(motor) = pc.motor {
                    match motor {
                        PathMotor3d::Velocity {
                            target_speed,
                            max_force,
                        } if max_force > 0.0 && target_speed != 0.0 => return true,
                        PathMotor3d::Position {
                            target_fraction,
                            max_force,
                            ..
                        } if max_force > 0.0
                            && abs_f32(path.signed_arc_delta(frac, target_fraction)) > tol =>
                        {
                            return true;
                        }
                        _ => {}
                    }
                }
                let eff_limits = pc
                    .limits
                    .or_else(|| (!path.is_loop()).then_some((0.0, path.max_fraction())));
                if let Some((lo_f, hi_f)) = eff_limits {
                    let cur_s = path.arc_length_at_fraction_f64(f64::from(frac))
                        + f64::from(off.dot(sample.tangent));
                    let violates = match path.classify_limit_arc(cur_s, lo_f, hi_f) {
                        crate::path::LimitArcClass::Locked(err) => abs_f32(err) > tol,
                        crate::path::LimitArcClass::Inside { .. } => false,
                        crate::path::LimitArcClass::Below(err) => -err > tol,
                        crate::path::LimitArcClass::Above(err) => err > tol,
                    };
                    if violates {
                        return true;
                    }
                }
                let q_path = a * sample.rotation();
                match pc.rotation_mode {
                    PathRotationMode3d::Free => false,
                    PathRotationMode3d::Tangent => {
                        let (_, [c0, c1]) = hinge_perpendicular_rows(q_path, b);
                        c0 * c0 + c1 * c1 > tol * tol
                    }
                    PathRotationMode3d::Normal => {
                        let (_, [c0, c1]) = hinge_perpendicular_rows(
                            hinge_frame_for_axis(q_path, 1),
                            hinge_frame_for_axis(b, 1),
                        );
                        c0 * c0 + c1 * c1 > tol * tol
                    }
                    PathRotationMode3d::FullyConstrained => {
                        angular_error(q_path, b).length_squared() > tol * tol
                    }
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn corotating_rail_has_zero_impulse() {
        let mut axes = [JointAxis3d::Free; 6];
        axes[1] = JointAxis3d::Locked;
        for kind in [
            JointKind3d::Prismatic(None, None),
            JointKind3d::Generic6Dof(axes),
        ] {
            let mut a = Rigid {
                inv_mass: Vec3::splat(1.),
                inv_i: SymMat3::from_diagonal(Vec3::splat(1.)),
                ..Default::default()
            };
            a.state.ang_vel = Vec3::Z;
            let mut b = a;
            b.state.lin_vel = Vec3::Y;
            let mut j = Joint::new(Default::default(), kind);
            j.prepare(Vec3::X, &a, &b, 0.01);
            j.solve(&mut a, &mut b, 0.01, Phase::Push, &PathRegistry::default());
            assert_eq!(j.rows, [0.; 7]);
            assert_eq!(b.state.lin_vel, Vec3::Y);
        }
    }
    #[test]
    fn angular_jacobians_match_finite_differences() {
        let q = Quat::from_axis_angle(Vec3::Y, PI * 0.5) * Quat::from_axis_angle(Vec3::X, PI * 0.5);
        let r = angular_error(Quat::IDENTITY, q);
        for e in [Vec3::X, Vec3::Y, Vec3::Z] {
            for n in [Vec3::X, Vec3::Y, Vec3::Z] {
                let h = 0.001;
                let p = Quat::from_axis_angle(n, h) * q;
                let m = Quat::from_axis_angle(n, -h) * q;
                let diff = (angular_error(Quat::IDENTITY, p) - angular_error(Quat::IDENTITY, m))
                    .dot(e)
                    / (2. * h);
                assert!(abs_f32(diff - log_gradient(r, e).dot(n)) < 0.001);
                let diff = wrap(p.twist_angle(e) - m.twist_angle(e)) / (2. * h);
                assert!(abs_f32(diff - twist_gradient(q, e).dot(n)) < 0.001);
            }
        }
        assert_eq!(bounded(Vec3::X * 1e20, 3.), Vec3::X * 3.);
    }
    #[test]
    fn opposite_limit_drops_cached_impulse() {
        for sign in [-1., 1.] {
            let mut j = Joint::new(
                Default::default(),
                JointKind3d::Prismatic(Some((-1., 1.)), None),
            );
            let mut a = Rigid::default();
            let mut b = Rigid {
                inv_mass: Vec3::splat(1.),
                ..Default::default()
            };
            j.rows[0] = sign;
            j.prepare(Vec3::X * (sign * 2.), &a, &b, 0.01);
            j.solve(&mut a, &mut b, 0.01, Phase::Warm, &PathRegistry::default());
            assert_eq!(j.rows[0], 0.);
            assert_eq!(b.state.lin_vel, Vec3::ZERO);
        }
    }
}
