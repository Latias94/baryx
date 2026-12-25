//! Scalar Featherstone ABA and the ADR-0013 contact channel.
//!
//! Link frames sit at the inboard joint, parallel to the principal axes.
//! The recursion uses angular-first local vectors. Contact inputs and outputs
//! are in world space. Each ABA pass takes linear work. Saturated drives and active stops may require additional passes.
//! All links in one tree share a single solver owner.
use alloc::{sync::Arc, vec, vec::Vec};
use baryx_foundation::{error::PhysicsError, math::*};
use core::{array, f32::consts::PI};

type Checked<T> = Result<T, PhysicsError>;
const INVALID: PhysicsError = PhysicsError::InvalidParameter;
const AXES: [Vec3; 3] = [Vec3::X, Vec3::Y, Vec3::Z];

fn finite(x: f32) -> Checked<f32> {
    if x.is_finite() {
        Ok(flush_subnormal_f32(x))
    } else {
        Err(PhysicsError::NonFinite)
    }
}
fn vector(v: Vec3) -> Checked<Vec3> {
    if v.is_finite() {
        Ok(v.flush_subnormal())
    } else {
        Err(PhysicsError::NonFinite)
    }
}
fn rotation(q: Quat) -> Checked<Quat> {
    if !q.is_finite() {
        return Err(PhysicsError::NonFinite);
    }
    if q.dot(q) < 1e-38 {
        return Err(INVALID);
    }
    Ok(q.normalize().canonical_hemisphere())
}
fn pose(t: Transform3) -> Checked<Transform3> {
    Ok(Transform3 {
        p: vector(t.p)?,
        q: rotation(t.q)?,
    })
}

/// Twist (angular velocity, origin velocity) or wrench (moment, force).
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct SpatialVec6 {
    /// Angular part about the frame origin.
    pub angular: Vec3,
    /// Linear part at the frame origin.
    pub linear: Vec3,
}
impl SpatialVec6 {
    fn checked(self) -> Checked<Self> {
        Ok(Self {
            angular: vector(self.angular)?,
            linear: vector(self.linear)?,
        })
    }
    fn rotate(self, q: Quat) -> Self {
        Self {
            angular: q.rotate(self.angular),
            linear: q.rotate(self.linear),
        }
    }
    /// Motion cross product v × m.
    pub fn cross_motion(self, m: Self) -> Checked<Self> {
        Self {
            angular: self.angular.cross(m.angular),
            linear: self.angular.cross(m.linear) + self.linear.cross(m.angular),
        }
        .checked()
    }
    /// Force cross product v ×* f (negative transpose of motion cross).
    pub fn cross_force(self, f: Self) -> Checked<Self> {
        Self {
            angular: self.angular.cross(f.angular) + self.linear.cross(f.linear),
            linear: self.angular.cross(f.linear),
        }
        .checked()
    }
    fn wide(self) -> Six {
        let a = self.angular;
        let b = self.linear;
        [a.x, a.y, a.z, b.x, b.y, b.z].map(f64::from)
    }
}

// Keep Schur subtraction, transformations and child sums in f64. Narrow
// and flush at the boundary to physical state.
type Six = [f64; 6];
const ZERO: Six = [0.; 6];
fn narrow(x: Six) -> Checked<SpatialVec6> {
    let [a, b, c, d, e, f] = x.map(|v| v as f32);
    SpatialVec6 {
        angular: Vec3::new(a, b, c),
        linear: Vec3::new(d, e, f),
    }
    .checked()
}
fn dot(a: Six, b: Six) -> f64 {
    a.into_iter().zip(b).map(|(x, y)| x * y).sum()
}
fn add_scaled(a: &mut Six, b: Six, scale: f64) {
    for (x, y) in a.iter_mut().zip(b) {
        *x += scale * y;
    }
}

/// Row-major spatial matrix. Inertias are symmetric, motion maps generally are not.
#[derive(Clone, Copy, Debug, Default)]
pub struct SpatialMat6(pub(crate) [Six; 6]);
impl SpatialMat6 {
    /// Plücker motion map X from parent to child, given the child's pose in the parent.
    pub fn motion_map(child: Transform3) -> Checked<Self> {
        Ok(Self::x(pose(child)?))
    }
    pub(crate) fn x(child: Transform3) -> Self {
        // Rows of [R^T 0; -R^T [p]x R^T].
        let mut x = Self::default();
        for (i, axis) in AXES.into_iter().enumerate() {
            let r = child.q.rotate(axis);
            x.0[i] = SpatialVec6 {
                angular: r,
                linear: Vec3::ZERO,
            }
            .wide();
            x.0[i + 3] = SpatialVec6 {
                angular: child.p.cross(r),
                linear: r,
            }
            .wide();
        }
        x
    }
    /// Transforms motion into the child frame.
    pub fn motion(&self, v: SpatialVec6) -> Checked<SpatialVec6> {
        narrow(self.mul(v.wide()))
    }
    /// Maps a child wrench back to the parent by Xᵀ.
    pub fn force_to_parent(&self, f: SpatialVec6) -> Checked<SpatialVec6> {
        narrow(self.transpose_mul(f.wide()))
    }
    fn mul(&self, v: Six) -> Six {
        self.0.map(|row| dot(row, v))
    }
    fn transpose_mul(&self, v: Six) -> Six {
        let mut y = ZERO;
        for (row, w) in self.0.iter().zip(v) {
            add_scaled(&mut y, *row, w);
        }
        y
    }
    // Accumulate Xᵀ I X without forming another pair of full matrices.
    fn accumulate(&mut self, x: &Self, inertia: &Self) {
        for i in 0..6 {
            let col = array::from_fn(|j| x.0[j][i]);
            let row = x.transpose_mul(inertia.mul(col));
            add_scaled(&mut self.0[i], row, 1.);
        }
    }
    // Equilibrate the active SPD block with exact powers of two. A small
    // scaled pivot means the model has lost rank. Reject before division.
    pub(crate) fn inverse(&self, n: usize) -> Checked<Self> {
        let mut scale = ZERO;
        for (i, s) in scale.iter_mut().enumerate().take(n) {
            let d = self.0[i][i];
            if !d.is_finite() || d <= 0. {
                return Err(INVALID);
            }
            let exponent = (d.to_bits() >> 52) as i32 - 1023;
            *s = f64::from_bits(((1023 - exponent.div_euclid(2)) as u64) << 52);
        }
        let mut a = Self::default();
        let mut inv = Self::default();
        for i in 0..n {
            for j in 0..n {
                a.0[i][j] = self.0[i][j] * scale[i] * scale[j];
            }
            inv.0[i][i] = scale[i];
        }
        for k in 0..n {
            let pivot = a.0[k][k];
            if !pivot.is_finite() || pivot <= 64. * f64::EPSILON {
                return Err(INVALID);
            }
            a.0[k] = a.0[k].map(|x| x / pivot);
            inv.0[k] = inv.0[k].map(|x| x / pivot);
            let (row, rhs) = (a.0[k], inv.0[k]);
            for i in 0..n {
                if i != k {
                    let w = -a.0[i][k];
                    add_scaled(&mut a.0[i], row, w);
                    add_scaled(&mut inv.0[i], rhs, w);
                }
            }
        }
        for (row, s) in inv.0.iter_mut().zip(scale) {
            *row = row.map(|x| x * s);
        }
        Ok(inv)
    }
}

/// Mass properties in the inboard link frame (centered at [`Self::com`]).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct LinkBody {
    /// Positive mass in kg.
    pub mass: f32,
    /// Offset from joint to center of mass in meters.
    pub com: Vec3,
    /// Symmetric positive-definite rotational inertia tensor at the center of mass in kg m².
    pub inertia: SymMat3,
}
impl LinkBody {
    /// Construct a link body with a diagonal principal inertia tensor at [`Self::com`].
    pub const fn from_diagonal(mass: f32, com: Vec3, diagonal: Vec3) -> Self {
        Self {
            mass,
            com,
            inertia: SymMat3 {
                xx: diagonal.x,
                yy: diagonal.y,
                zz: diagonal.z,
                xy: 0.,
                xz: 0.,
                yz: 0.,
            },
        }
    }
    fn matrix_and_min_inertia(self) -> Checked<(SpatialMat6, f64)> {
        let m = finite(self.mass)?;
        let com = vector(self.com)?;
        let xx = finite(self.inertia.xx)? as f64;
        let xy = finite(self.inertia.xy)? as f64;
        let xz = finite(self.inertia.xz)? as f64;
        let yy = finite(self.inertia.yy)? as f64;
        let yz = finite(self.inertia.yz)? as f64;
        let zz = finite(self.inertia.zz)? as f64;
        if m <= 0. || xx <= 0. || yy <= 0. || zz <= 0. {
            return Err(INVALID);
        }
        // Sylvester's criterion in f64 ensures strict positive-definiteness.
        let minor2 = xx * yy - xy * xy;
        let det3 = xx * (yy * zz - yz * yz) - xy * (xy * zz - yz * xz) + xz * (xy * yz - yy * xz);
        if !minor2.is_finite() || minor2 <= 0. || !det3.is_finite() || det3 <= 0. {
            return Err(INVALID);
        }
        let mut center = SpatialMat6::default();
        center.0[0][0] = xx;
        center.0[0][1] = xy;
        center.0[0][2] = xz;
        center.0[1][0] = xy;
        center.0[1][1] = yy;
        center.0[1][2] = yz;
        center.0[2][0] = xz;
        center.0[2][1] = yz;
        center.0[2][2] = zz;
        center.0[3][3] = m as f64;
        center.0[4][4] = m as f64;
        center.0[5][5] = m as f64;
        let min_i = min_eigenvalue_lower_bound(&center)?;
        let x = SpatialMat6::x(Transform3 {
            p: com,
            q: Quat::IDENTITY,
        });
        let mut result = SpatialMat6::default();
        result.accumulate(&x, &center);
        Ok((result, min_i))
    }
}

fn min_eigenvalue_lower_bound(center: &SpatialMat6) -> Checked<f64> {
    let inv3 = center.inverse(3)?;
    // Gershgorin bound on I^-1 is exact for diagonal tensors and a strict
    // upper bound on lambda_max(I^-1) = 1 / lambda_min(I) for any SPD tensor.
    let r0 = inv3.0[0][0] + abs_f64(inv3.0[0][1]) + abs_f64(inv3.0[0][2]);
    let r1 = abs_f64(inv3.0[1][0]) + inv3.0[1][1] + abs_f64(inv3.0[1][2]);
    let r2 = abs_f64(inv3.0[2][0]) + abs_f64(inv3.0[2][1]) + inv3.0[2][2];
    let max_inv = max_f64(r0, max_f64(r1, r2));
    if !max_inv.is_finite() || max_inv <= 0. {
        return Err(INVALID);
    }
    Ok(1. / max_inv)
}

pub(crate) fn link_min_inertia_at_com(link: &Link) -> Checked<f64> {
    // Shift link.inertia from the inboard joint frame back to the center of mass.
    let x = SpatialMat6::x(Transform3 {
        p: -link.com,
        q: Quat::IDENTITY,
    });
    let mut center = SpatialMat6::default();
    center.accumulate(&x, &link.inertia);
    min_eigenvalue_lower_bound(&center)
}

/// Passive per-joint dynamical properties in generalized joint coordinates.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct ArticulationJointDynamics {
    /// Reflected rotor inertia added to the joint's generalized diagonal (`>= 0`).
    pub armature: f32,
    /// Passive viscous joint damping (`>= 0`, implicit backward-Euler).
    pub damping: f32,
    /// Dry Coulomb joint friction force or torque limit (`>= 0`).
    pub friction: f32,
}
impl ArticulationJointDynamics {
    pub(crate) fn validated(mut self) -> Checked<Self> {
        self.armature = finite(self.armature)?;
        self.damping = finite(self.damping)?;
        self.friction = finite(self.friction)?;
        if self.armature < 0. || self.damping < 0. || self.friction < 0. {
            return Err(INVALID);
        }
        Ok(self)
    }
}

/// Optional compliant spring-damper parameters for soft joint limits on an [`ArticulationTree`].
///
/// When [`Self::stiffness`] is `0.0` (the default), joint limits act as hard unilateral stops.
/// When [`Self::stiffness`] is strictly positive, exceeding a non-locked anatomical limit engages
/// an implicit backward-Euler restoring spring-damper without discontinuous velocity spikes.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct ArticulationSoftLimit {
    /// Restoring spring stiffness in N m/rad (or N/m for prismatic). `0.0` selects a hard stop.
    pub stiffness: f32,
    /// Viscous damping active past the limit in N m s/rad (or N s/m). Must be `>= 0.0`.
    pub damping: f32,
}
impl ArticulationSoftLimit {
    /// Default hard stop (`stiffness = 0.0`, `damping = 0.0`).
    pub const HARD: Self = Self {
        stiffness: 0.0,
        damping: 0.0,
    };
    /// Constructs a soft-limit spring-damper descriptor.
    pub const fn new(stiffness: f32, damping: f32) -> Self {
        Self { stiffness, damping }
    }
    /// Returns `true` when compliant soft-limit spring dynamics are enabled.
    pub const fn is_soft(self) -> bool {
        self.stiffness > 0.0
    }
    pub(crate) fn validated(mut self) -> Checked<Self> {
        self.stiffness = finite(self.stiffness)?;
        self.damping = finite(self.damping)?;
        if self.stiffness < 0. || self.damping < 0. {
            return Err(INVALID);
        }
        if self.stiffness == 0. && self.damping > 0. {
            return Err(INVALID);
        }
        Ok(self)
    }
}

/// End-effector target for deterministic Damped Least-Squares multibody inverse kinematics.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct IkTarget3d {
    /// Link index in the [`ArticulationTree`] (`0..link_count()`).
    pub link: usize,
    /// Material point in `link`'s local inboard frame to drive toward [`Self::target_position`].
    pub local_point: Vec3,
    /// Desired world-space position of [`Self::local_point`].
    pub target_position: Vec3,
    /// Optional desired world-space orientation of `link`.
    pub target_orientation: Option<Quat>,
    /// Linear error weight (`>= 0.0`).
    pub position_weight: f32,
    /// Angular error weight (`>= 0.0`, used when [`Self::target_orientation`] is `Some`).
    pub orientation_weight: f32,
}
impl IkTarget3d {
    /// Creates a position-only IK target for `local_point` on `link`.
    pub const fn position(link: usize, local_point: Vec3, target_position: Vec3) -> Self {
        Self {
            link,
            local_point,
            target_position,
            target_orientation: None,
            position_weight: 1.0,
            orientation_weight: 0.0,
        }
    }
    /// Creates a combined position-and-orientation IK target for `link`.
    pub const fn pose(
        link: usize,
        local_point: Vec3,
        target_position: Vec3,
        target_orientation: Quat,
    ) -> Self {
        Self {
            link,
            local_point,
            target_position,
            target_orientation: Some(target_orientation),
            position_weight: 1.0,
            orientation_weight: 1.0,
        }
    }
    fn validated(mut self, link_count: usize) -> Checked<Self> {
        if self.link >= link_count {
            return Err(PhysicsError::InvalidHandle);
        }
        self.local_point = vector(self.local_point)?;
        self.target_position = vector(self.target_position)?;
        if let Some(q) = &mut self.target_orientation {
            *q = rotation(*q)?;
        }
        self.position_weight = finite(self.position_weight)?;
        self.orientation_weight = finite(self.orientation_weight)?;
        if self.position_weight < 0. || self.orientation_weight < 0. {
            return Err(INVALID);
        }
        if self.position_weight == 0.
            && (self.target_orientation.is_none() || self.orientation_weight == 0.)
        {
            return Err(INVALID);
        }
        Ok(self)
    }
}

/// Solver settings for [`ArticulationTree::solve_ik_target`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct IkSettings3d {
    /// Levenberg-Marquardt singular-value damping factor (`> 0.0`).
    pub damping: f32,
    /// Maximum number of DLS iterations (`>= 1`).
    pub max_iterations: u32,
    /// Maximum per-iteration coordinate step in radians or metres (`> 0.0`).
    pub max_step: f32,
    /// Linear convergence threshold in metres (`>= 0.0`).
    pub position_tolerance: f32,
    /// Angular convergence threshold in radians (`>= 0.0`).
    pub orientation_tolerance: f32,
    /// Whether a floating root (`Base::Floating`) may move during IK.
    pub allow_floating_base: bool,
    /// When `true`, commits the solved configuration to the tree; when `false`, leaves the tree untouched.
    pub apply_to_tree: bool,
}
impl Default for IkSettings3d {
    fn default() -> Self {
        Self {
            damping: 0.05,
            max_iterations: 32,
            max_step: 0.5,
            position_tolerance: 1e-4,
            orientation_tolerance: 1e-3,
            allow_floating_base: false,
            apply_to_tree: true,
        }
    }
}
impl IkSettings3d {
    pub(crate) fn validated(mut self) -> Checked<Self> {
        self.damping = finite(self.damping)?;
        self.max_step = finite(self.max_step)?;
        self.position_tolerance = finite(self.position_tolerance)?;
        self.orientation_tolerance = finite(self.orientation_tolerance)?;
        if self.damping <= 0.
            || self.max_iterations == 0
            || self.max_step <= 0.
            || self.position_tolerance < 0.
            || self.orientation_tolerance < 0.
        {
            return Err(INVALID);
        }
        Ok(self)
    }
}

/// Convergence report returned by [`ArticulationTree::solve_ik_target`].
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct IkResult3d {
    /// Number of iterations executed.
    pub iterations: u32,
    /// Final Euclidean distance error in metres.
    pub position_error: f32,
    /// Final shortest-arc angular error in radians (`0.0` for position-only targets).
    pub orientation_error: f32,
    /// `true` when all enabled tolerances were met.
    pub converged: bool,
}

/// Backward-Euler PD parameters. Scalar joints use x. Ball joints use
/// [`Self::target_orientation`] when set, otherwise the rotation vector [`Self::target_pos`],
/// and angular rates in the zero-pose joint frame.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Drive {
    /// Spring coefficient.
    pub stiffness: f32,
    /// Viscous coefficient.
    pub damping: f32,
    /// Desired displacement or rotation vector (ignored on spherical joints when `target_orientation` is `Some`).
    pub target_pos: Vec3,
    /// Desired velocity.
    pub target_vel: Vec3,
    /// Force or torque magnitude cap, in N or N m.
    pub max_force: f32,
    /// Optional explicit target orientation for [`ArticulationJoint::Spherical`] drives.
    /// Avoids `±π` logarithm wrapping even when [`Self::damping`] is zero.
    pub target_orientation: Option<Quat>,
}

impl Drive {
    pub(crate) fn validated(mut self) -> Checked<Self> {
        self.stiffness = finite(self.stiffness)?;
        self.damping = finite(self.damping)?;
        self.max_force = finite(self.max_force)?;
        if self.stiffness < 0. || self.damping < 0. || self.max_force < 0. {
            return Err(INVALID);
        }
        self.target_pos = vector(self.target_pos)?;
        self.target_vel = vector(self.target_vel)?;
        if let Some(q) = &mut self.target_orientation {
            *q = rotation(*q)?;
        }
        Ok(self)
    }
}

/// Child mobilizer. Limits are inclusive, in radians or meters.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub enum ArticulationJoint {
    /// Weld.
    #[default]
    Fixed,
    /// One angular degree of freedom.
    Revolute {
        /// Local hinge direction.
        axis: Vec3,
        /// Unwrapped angle bounds.
        limits: Option<(f32, f32)>,
        /// Optional torque drive.
        drive: Option<Drive>,
    },
    /// One linear degree of freedom.
    Prismatic {
        /// Local translation direction.
        axis: Vec3,
        /// Distance bounds.
        limits: Option<(f32, f32)>,
        /// Optional force drive.
        drive: Option<Drive>,
    },
    /// Three angular degrees of freedom, integrated as a quaternion.
    Spherical {
        /// Maximum tilt of local X relative to rest.
        swing_limit: Option<f32>,
        /// Signed twist interval around local X.
        twist_limit: Option<(f32, f32)>,
        /// Optional torque drive.
        drive: Option<Drive>,
    },
}
use ArticulationJoint::*;

/// Generalized joint coordinates. Unused components must be zero or identity.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct JointState {
    /// Scalar angle or displacement.
    pub position: f32,
    /// Ball joint orientation relative to rest.
    pub orientation: Quat,
    /// Scalar rate in x or ball joint angular velocity in child coordinates.
    pub velocity: Vec3,
}

fn exp(v: Vec3) -> Checked<Quat> {
    let angle = finite(v.length())?;
    if angle == 0. {
        Ok(Quat::IDENTITY)
    } else {
        rotation(Quat::from_axis_angle(v.normalize_or_zero(), angle))
    }
}
fn log(q: Quat) -> Vec3 {
    let q = q.canonical_hemisphere();
    let v = Vec3::new(q.x, q.y, q.z);
    v.normalize_or_zero() * (2. * atan2(v.length(), q.w))
}
// Gradient of 2 atan2(q.x, q.w) with respect to child-frame rotation.
// Returns None near the 180-degree swing singularity (q.w^2 + q.x^2 < 1e-6)
// where twist angle is ill-conditioned.
fn safe_twist_axis(q: Quat) -> Option<Vec3> {
    if q.w * q.w + q.x * q.x < 1e-6 {
        return None;
    }
    let axis = Vec3::new(
        q.w * q.w + q.x * q.x,
        q.x * q.y - q.w * q.z,
        q.w * q.y + q.x * q.z,
    )
    .normalize_or_zero();
    if axis == Vec3::ZERO { None } else { Some(axis) }
}
// Exact unnormalized gradient d(twist)/d(r_child) with magnitude 1 / sqrt(q.w^2 + q.x^2).
// Used for spherical soft-limit springs and implicit damping so potential energy and
// Rayleigh dissipation are exact even at large swing angles (e.g. 120 deg).
fn safe_twist_gradient(q: Quat) -> Option<[f64; 3]> {
    let qw = q.w as f64;
    let qx = q.x as f64;
    let qy = q.y as f64;
    let qz = q.z as f64;
    let s = qw * qw + qx * qx;
    if s < 1e-6 {
        return None;
    }
    Some([1.0, (qx * qy - qw * qz) / s, (qw * qy + qx * qz) / s])
}
fn floor_f64_int(x: f64) -> f64 {
    if abs_f64(x) >= 4_503_599_627_370_496.0 {
        return x;
    }
    let i = x as i64;
    let f = i as f64;
    if x < f { (i - 1) as f64 } else { f }
}
fn unwrap_twist_f64(prev_unwrapped: f64, raw: f64) -> f64 {
    const PI_64: f64 = core::f64::consts::PI;
    const TAU_64: f64 = core::f64::consts::TAU;
    let diff = raw - prev_unwrapped;
    let turns = floor_f64_int((diff + PI_64) / TAU_64);
    raw - turns * TAU_64
}
pub(crate) fn init_soft_twist_branch(
    joint: ArticulationJoint,
    q: Quat,
    soft: ArticulationSoftLimit,
) -> Option<f32> {
    if !soft.is_soft() {
        return None;
    }
    if let Spherical {
        twist_limit: Some((lo, hi)),
        ..
    } = joint
        && lo < hi
        && safe_twist_axis(q).is_some()
    {
        let (_, raw) = swing_twist_parts(q);
        Some(flush_subnormal_f32(raw))
    } else {
        None
    }
}
pub(crate) fn verify_soft_twist_branch_matches(q: Quat, branch: f32) -> bool {
    if !branch.is_finite() || safe_twist_axis(q).is_none() {
        return false;
    }
    let (_, raw) = swing_twist_parts(q);
    let expected = unwrap_twist_f64(branch as f64, raw as f64);
    abs_f64(expected - branch as f64) <= 1e-4
}
fn swing_twist_parts(q: Quat) -> (Vec3, f32) {
    let (q_swing, q_twist) = crate::joint::decompose_swing_twist_x(q);
    let swing = log(q_swing);
    let twist = 2. * atan2(q_twist.x, q_twist.w);
    (swing, twist)
}
fn bounds(range: &mut Option<(f32, f32)>) -> Checked<()> {
    if let Some((lo, hi)) = range {
        *lo = finite(*lo)?;
        *hi = finite(*hi)?;
        if *lo > *hi {
            return Err(INVALID);
        }
    }
    Ok(())
}
impl ArticulationJoint {
    fn drive_mut(&mut self) -> Option<&mut Option<Drive>> {
        match self {
            Fixed => None,
            Revolute { drive, .. } | Prismatic { drive, .. } | Spherical { drive, .. } => {
                Some(drive)
            }
        }
    }
    pub(crate) fn drive(self) -> Option<Drive> {
        match self {
            Fixed => None,
            Revolute { drive, .. } | Prismatic { drive, .. } | Spherical { drive, .. } => drive,
        }
    }
    pub(crate) fn validate(&mut self, state: &mut JointState) -> Checked<()> {
        state.position = finite(state.position)?;
        state.velocity = vector(state.velocity)?;
        state.orientation = rotation(state.orientation)?;
        if let Some(Some(d)) = self.drive_mut() {
            *d = d.validated()?;
        }
        match self {
            Fixed => {
                if *state != JointState::default() {
                    return Err(INVALID);
                }
            }
            Revolute { axis, limits, .. } | Prismatic { axis, limits, .. } => {
                bounds(limits)?;
                *axis = vector(*axis)?.normalize_or_zero().flush_subnormal();
                if *axis == Vec3::ZERO
                    || state.orientation != Quat::IDENTITY
                    || state.velocity.y != 0.
                    || state.velocity.z != 0.
                    || limits.is_some_and(|(a, b)| state.position < a || state.position > b)
                {
                    return Err(INVALID);
                }
                if limits.is_some_and(|(a, b)| a == b) {
                    state.velocity = Vec3::ZERO;
                }
            }
            Spherical {
                swing_limit,
                twist_limit,
                ..
            } => {
                bounds(twist_limit)?;
                if state.position != 0. || twist_limit.is_some_and(|(a, b)| a < -PI || b > PI) {
                    return Err(INVALID);
                }
                if let Some((lo, hi)) = *twist_limit {
                    match crate::joint::normalize_angular_limits(lo, hi) {
                        crate::joint::AngularLimitRange3d::Free => *twist_limit = None,
                        crate::joint::AngularLimitRange3d::Locked(a) => *twist_limit = Some((a, a)),
                        crate::joint::AngularLimitRange3d::Limited(a, b) => {
                            *twist_limit = Some((a, b))
                        }
                    }
                }
                if let Some(angle) = swing_limit {
                    *angle = finite(*angle)?;
                    if !(0.0..=PI).contains(angle) {
                        return Err(INVALID);
                    }
                    if *angle >= PI - 1e-5 {
                        *swing_limit = None;
                    }
                }
                let lock_swing = *swing_limit == Some(0.);
                let lock_twist = twist_limit.is_some_and(|(a, b)| a == b);
                self.limit_ball_pose(state, None, true)?;
                if lock_swing {
                    state.velocity = Vec3::X * state.velocity.x;
                }
                if lock_twist && let Some(axis) = safe_twist_axis(state.orientation) {
                    state.velocity -= axis * state.velocity.dot(axis);
                }
            }
        }
        Ok(())
    }
    // Validate joint descriptor and state when compliant soft limits are enabled:
    // enforces finiteness, unit orientation, drive validity, and locked axes (`lo == hi`,
    // `swing_limit == Some(0.)`, `twist_limit == Some((a, a))`) without clamping compliant
    // overshoot on non-locked axes.
    pub(crate) fn validate_soft(&mut self, state: &mut JointState) -> Checked<()> {
        state.position = finite(state.position)?;
        state.velocity = vector(state.velocity)?;
        state.orientation = rotation(state.orientation)?;
        if let Some(Some(d)) = self.drive_mut() {
            *d = d.validated()?;
        }
        match self {
            Fixed => {
                if *state != JointState::default() {
                    return Err(INVALID);
                }
            }
            Revolute { axis, limits, .. } | Prismatic { axis, limits, .. } => {
                bounds(limits)?;
                *axis = vector(*axis)?.normalize_or_zero().flush_subnormal();
                if *axis == Vec3::ZERO
                    || state.orientation != Quat::IDENTITY
                    || state.velocity.y != 0.
                    || state.velocity.z != 0.
                    || limits.is_some_and(|(a, b)| a == b && state.position != a)
                {
                    return Err(INVALID);
                }
                if limits.is_some_and(|(a, b)| a == b) {
                    state.velocity = Vec3::ZERO;
                }
            }
            Spherical {
                swing_limit,
                twist_limit,
                ..
            } => {
                bounds(twist_limit)?;
                if state.position != 0. || twist_limit.is_some_and(|(a, b)| a < -PI || b > PI) {
                    return Err(INVALID);
                }
                if let Some((lo, hi)) = *twist_limit {
                    match crate::joint::normalize_angular_limits(lo, hi) {
                        crate::joint::AngularLimitRange3d::Free => *twist_limit = None,
                        crate::joint::AngularLimitRange3d::Locked(a) => *twist_limit = Some((a, a)),
                        crate::joint::AngularLimitRange3d::Limited(a, b) => {
                            *twist_limit = Some((a, b))
                        }
                    }
                }
                if let Some(angle) = swing_limit {
                    *angle = finite(*angle)?;
                    if !(0.0..=PI).contains(angle) {
                        return Err(INVALID);
                    }
                    if *angle >= PI - 1e-5 {
                        *swing_limit = None;
                    }
                }
                let lock_swing = *swing_limit == Some(0.);
                let lock_twist = twist_limit.is_some_and(|(a, b)| a == b);
                if lock_swing || lock_twist {
                    Spherical {
                        swing_limit: lock_swing.then_some(0.),
                        twist_limit: lock_twist.then_some(twist_limit.unwrap()),
                        drive: None,
                    }
                    .limit_ball_pose(state, None, true)?;
                }
                if lock_swing {
                    state.velocity = Vec3::X * state.velocity.x;
                }
                if lock_twist && let Some(axis) = safe_twist_axis(state.orientation) {
                    state.velocity -= axis * state.velocity.dot(axis);
                }
            }
        }
        Ok(())
    }
    fn limit_ball_pose(
        self,
        state: &mut JointState,
        previous: Option<f32>,
        clamp_velocity: bool,
    ) -> Checked<()> {
        let Spherical {
            swing_limit,
            twist_limit,
            ..
        } = self
        else {
            return Ok(());
        };
        if swing_limit.is_none() && twist_limit.is_none() {
            return Ok(());
        }
        let q = state.orientation;
        let (swing, mut twist) = swing_twist_parts(q);
        let tilt = swing.length();
        if let Some(start) = previous {
            twist = unwrap_twist_f64(start as f64, twist as f64) as f32;
        }
        let t = twist_limit.map_or(twist, |(a, b)| clamp_f32(twist, a, b));
        let s = min_f32(tilt, swing_limit.unwrap_or(PI));
        if s < tilt || twist != t {
            state.orientation =
                rotation(exp(swing.normalize_or_zero() * s)? * Quat::from_axis_angle(Vec3::X, t))?;
            if clamp_velocity {
                let mut w = state.velocity;
                if s < tilt {
                    let outward = q.inv_rotate(swing.normalize_or_zero());
                    w -= outward * max_zero_f32(w.dot(outward));
                }
                if let Some(axis) = safe_twist_axis(q)
                    && (twist - t) * axis.dot(w) > 0.
                {
                    w -= axis * axis.dot(w);
                }
                state.velocity = vector(w)?;
            }
        }
        Ok(())
    }
    fn advance(self, state: &mut JointState, h: f32, soft: bool) -> Checked<()> {
        match self {
            Fixed => (),
            Revolute { limits, .. } | Prismatic { limits, .. } => {
                let q = finite(state.position + h * state.velocity.x)?;
                state.position = q;
                if let Some((lo, hi)) = limits
                    && (!soft || lo == hi)
                {
                    // The tree projects all coupled rates via ABA after advancing poses.
                    state.position = finite(clamp_f32(q, lo, hi))?;
                }
            }
            Spherical {
                swing_limit,
                twist_limit,
                ..
            } => {
                let previous = safe_twist_axis(state.orientation)
                    .map(|_| swing_twist_parts(state.orientation).1);
                state.orientation = rotation(state.orientation * exp(state.velocity * h)?)?;
                if !soft {
                    // Clamp orientation only; coupled ABA PGS in resolve_limits projects velocities.
                    self.limit_ball_pose(state, previous, false)?;
                } else {
                    // Soft limits keep locked axes pinned while allowing compliant overshoot on non-locked limits.
                    let locked_swing = swing_limit.filter(|&l| l == 0.);
                    let locked_twist = twist_limit.filter(|&(a, b)| a == b);
                    if locked_swing.is_some() || locked_twist.is_some() {
                        Spherical {
                            swing_limit: locked_swing,
                            twist_limit: locked_twist,
                            drive: None,
                        }
                        .limit_ball_pose(state, previous, false)?;
                    }
                }
            }
        }
        Ok(())
    }
}

/// Link zero is either a stationary support or a free rigid body.
#[derive(Clone, Copy, Debug)]
pub enum Base {
    /// Massless world anchor.
    Fixed,
    /// Six unconstrained degrees of freedom at the root frame.
    Floating(LinkBody),
}

#[derive(Clone, Copy, Default)]
pub(crate) struct Link {
    pub(crate) parent: usize,
    pub(crate) rest: Transform3,
    pub(crate) joint: ArticulationJoint,
    pub(crate) inertia: SpatialMat6,
    pub(crate) com: Vec3,
    // Active rows of Sᵀ. Generalized vectors use the first n lanes.
    pub(crate) st: SpatialMat6,
    pub(crate) n: usize,
    pub(crate) wrench: SpatialVec6,
    pub(crate) armature: f32,
    pub(crate) damping: f32,
    pub(crate) friction: f32,
}
#[derive(Clone, Copy, Default)]
pub(crate) struct State {
    pub(crate) joint: JointState,
    pub(crate) world: Transform3,
    pub(crate) x: SpatialMat6,
    pub(crate) v: SpatialVec6,
}

impl Link {
    fn configure_motion(&mut self) {
        let link = self;
        match link.joint {
            Fixed => (),
            Revolute { axis, .. } | Prismatic { axis, .. } => {
                link.n = 1;
                let angular = matches!(link.joint, Revolute { .. });
                link.st.0[0] = SpatialVec6 {
                    angular: if angular { axis } else { Vec3::ZERO },
                    linear: if angular { Vec3::ZERO } else { axis },
                }
                .wide();
            }
            Spherical { .. } => {
                link.n = 3;
                for (i, row) in link.st.0.iter_mut().enumerate().take(3) {
                    row[i] = 1.;
                }
            }
        }
    }
    pub(crate) fn verify_state(&self, state: State, parent: Option<State>) -> Checked<()> {
        let mut expected = Link {
            joint: self.joint,
            ..Link::default()
        };
        expected.configure_motion();
        if parent.is_none() && self.n == 6 {
            expected.n = 6;
            for (i, row) in expected.st.0.iter_mut().enumerate().take(6) {
                row[i] = 1.;
            }
        }
        if expected.n != self.n || expected.st.0 != self.st.0 {
            return Err(INVALID);
        }
        if let Some(p) = parent {
            let mut fk = state;
            fk.refresh(self, p)?;
            // Recentring translates world positions independently.
            let scale = 1. + p.world.p.length() + self.rest.p.length() + state.world.p.length();
            let error = (fk.world.p - state.world.p).length();
            if fk.x.0 != state.x.0
                || fk.world.q != state.world.q
                || !error.is_finite()
                || error > 16. * f32::EPSILON * scale
                || fk.v != state.v
            {
                return Err(INVALID);
            }
        } else {
            if state.x.0 != SpatialMat6::default().0 {
                return Err(INVALID);
            }
            if self.n == 0 {
                return if self.inertia.0 == SpatialMat6::default().0
                    && state.v == SpatialVec6::default()
                {
                    Ok(())
                } else {
                    Err(INVALID)
                };
            }
        }
        // Symmetric elimination with strictly positive pivots.
        let mut m = self.inertia.0;
        for k in 0..6 {
            if !m[k][k].is_finite() || m[k][k] <= 0. {
                return Err(INVALID);
            }
            for i in k + 1..6 {
                if self.inertia.0[i][k] != self.inertia.0[k][i] {
                    return Err(INVALID);
                }
                for j in k + 1..6 {
                    m[i][j] -= m[i][k] / m[k][k] * m[k][j];
                }
            }
        }
        self.inertia.inverse(6)?;
        link_min_inertia_at_com(self)?;
        Ok(())
    }
}
impl State {
    fn point_velocity(self, p: Vec3, v: SpatialVec6) -> Checked<Vec3> {
        let w = v.rotate(self.world.q);
        vector(w.linear + w.angular.cross(p - self.world.p))
    }
    fn joint_motion(self, link: &Link) -> Checked<SpatialVec6> {
        let rate = SpatialVec6 {
            angular: self.joint.velocity,
            linear: Vec3::ZERO,
        };
        narrow(link.st.transpose_mul(rate.wide()))
    }
    fn refresh(&mut self, link: &Link, parent: Self) -> Checked<()> {
        let mut local = link.rest;
        match link.joint {
            Fixed => (),
            Revolute { axis, .. } => {
                local.q = rotation(local.q * Quat::from_axis_angle(axis, self.joint.position))?
            }
            Prismatic { axis, .. } => {
                local.p = vector(local.transform_point(axis * self.joint.position))?
            }
            Spherical { .. } => local.q = rotation(local.q * self.joint.orientation)?,
        }
        self.world = pose(parent.world * local)?;
        self.x = SpatialMat6::x(local);
        self.refresh_velocity(link, parent.v)
    }
    fn refresh_velocity(&mut self, link: &Link, parent: SpatialVec6) -> Checked<()> {
        let mut v = self.x.mul(parent.wide());
        add_scaled(&mut v, self.joint_motion(link)?.wide(), 1.);
        self.v = narrow(v)?;
        Ok(())
    }
}

#[derive(Clone, Copy, Default)]
struct CachedAbLink {
    ia: SpatialMat6,
    ut: SpatialMat6,
    inv: SpatialMat6,
    // Precomputed columns of U D^-1 (first link.n entries are populated).
    u_inv: [Six; 6],
}

#[derive(Clone, Copy)]
enum LimitRowKind {
    // Scalar unilateral or bilateral stop on joint axis (`axis` is unit in child frame; Vec3::X for 1-DOF).
    ScalarStop {
        axis: Vec3,
        lo: f64,
        hi: f64,
        k: f64,
        lambda: f64,
        hard_stop: bool,
    },
    // Isotropic 3D Coulomb joint friction ball on a spherical joint (`|lambda| <= cap`).
    SphericalFriction {
        cap: f64,
        k: [f64; 3],
        lambda: [f64; 3],
    },
}

#[derive(Clone, Copy)]
struct LimitRow {
    link: usize,
    kind: LimitRowKind,
}

#[derive(Clone, Copy, Default)]
struct Work {
    ia: SpatialMat6,
    p: Six,
    c: Six,
    ut: SpatialMat6,
    inv: SpatialMat6,
    u: Six,
    a: Six,
    qdd: Six,
    passive_tau: Six,
    motor_tau: Six,
    passive_gamma: f64,
    motor_gamma: f64,
    soft_gamma: [[f64; 3]; 3],
    stops: [Vec3; 3],
}
impl Work {
    // tau(q+h v',v') = passive_tau + motor_tau - (passive_gamma + motor_gamma) qdd.
    fn passive(&mut self, link: &Link, q: JointState, h: f32) {
        self.passive_gamma = link.armature as f64;
        if link.damping > 0. && h > 0. {
            let damp = link.damping as f64;
            for (i, axis) in AXES.into_iter().enumerate().take(link.n.min(3)) {
                self.passive_tau[i] = -(q.velocity.dot(axis) as f64) * damp;
            }
            self.passive_gamma += h as f64 * damp;
        }
    }
    fn soft_limit(
        &mut self,
        joint: ArticulationJoint,
        q: JointState,
        h: f32,
        soft: ArticulationSoftLimit,
        soft_twist_branch: Option<f32>,
    ) {
        if !soft.is_soft() || h <= 0. {
            return;
        }
        let k = soft.stiffness as f64;
        let c = soft.damping as f64;
        let h64 = h as f64;
        let hk_c = h64 * k + c;
        let gamma = h64 * hk_c;
        match joint {
            Fixed => (),
            Revolute { limits, .. } | Prismatic { limits, .. } => {
                let Some((lo, hi)) = limits else {
                    return;
                };
                if lo == hi {
                    return;
                }
                let pos = q.position as f64;
                let v = q.velocity.x as f64;
                let q_pred = pos + h64 * v;
                let lo64 = lo as f64;
                let hi64 = hi as f64;
                if pos < lo64 || q_pred < lo64 {
                    let tau = k * (lo64 - pos) - hk_c * v;
                    if tau > 0. {
                        self.passive_tau[0] += tau;
                        self.soft_gamma[0][0] += gamma;
                    }
                }
                if pos > hi64 || q_pred > hi64 {
                    let tau = -k * (pos - hi64) - hk_c * v;
                    if tau < 0. {
                        self.passive_tau[0] += tau;
                        self.soft_gamma[0][0] += gamma;
                    }
                }
            }
            Spherical {
                swing_limit,
                twist_limit,
                ..
            } => {
                let (swing, raw_twist) = swing_twist_parts(q.orientation);
                if let Some(limit) = swing_limit
                    && limit > 0.
                    && limit < PI - 1e-5
                {
                    let limit64 = limit as f64;
                    let tilt = swing.length() as f64;
                    let outward = if tilt > 1e-7 {
                        q.orientation.inv_rotate(swing.normalize_or_zero())
                    } else if let Ok(step_q) = exp(q.velocity * h)
                        && let Ok(q_pred) = rotation(q.orientation * step_q)
                    {
                        let (swing_pred, _) = swing_twist_parts(q_pred);
                        if swing_pred.length() > limit {
                            q.orientation.inv_rotate(swing_pred.normalize_or_zero())
                        } else {
                            Vec3::ZERO
                        }
                    } else {
                        Vec3::ZERO
                    };
                    if outward != Vec3::ZERO {
                        let v_out = q.velocity.dot(outward) as f64;
                        let tilt_pred = tilt + h64 * v_out;
                        if tilt > limit64 || tilt_pred > limit64 {
                            let mag = k * (tilt - limit64) + hk_c * v_out;
                            if mag > 0. {
                                let n = [outward.x as f64, outward.y as f64, outward.z as f64];
                                for i in 0..3 {
                                    self.passive_tau[i] -= n[i] * mag;
                                    for j in 0..3 {
                                        self.soft_gamma[i][j] += gamma * n[i] * n[j];
                                    }
                                }
                            }
                        }
                    }
                }
                if let Some((lo, hi)) = twist_limit
                    && lo < hi
                    && let Some(grad) = safe_twist_gradient(q.orientation)
                {
                    let twist = soft_twist_branch.unwrap_or(raw_twist) as f64;
                    let v_tw = grad[0] * q.velocity.x as f64
                        + grad[1] * q.velocity.y as f64
                        + grad[2] * q.velocity.z as f64;
                    let twist_pred = twist + h64 * v_tw;
                    let lo64 = lo as f64;
                    let hi64 = hi as f64;
                    let mut signed_mag = 0.0f64;
                    if twist < lo64 || twist_pred < lo64 {
                        let m = k * (lo64 - twist) - hk_c * v_tw;
                        if m > 0. {
                            signed_mag = m;
                        }
                    }
                    if twist > hi64 || twist_pred > hi64 {
                        let m = k * (twist - hi64) + hk_c * v_tw;
                        if m > 0. {
                            signed_mag = -m;
                        }
                    }
                    if signed_mag != 0. {
                        for i in 0..3 {
                            self.passive_tau[i] += grad[i] * signed_mag;
                            for j in 0..3 {
                                self.soft_gamma[i][j] += gamma * grad[i] * grad[j];
                            }
                        }
                    }
                }
            }
        }
    }
    fn motor(
        &mut self,
        joint: ArticulationJoint,
        q: JointState,
        h: f32,
        soft_twist_branch: Option<f32>,
    ) -> Checked<()> {
        let Some(d) = joint.drive() else {
            return Ok(());
        };
        let (error, target) = if let Spherical { twist_limit, .. } = joint {
            let goal = match d.target_orientation {
                Some(ori) => ori,
                None => exp(d.target_pos)?,
            };
            let error = if let Some((lo, hi)) = twist_limit
                && hi - lo < 2. * PI - 1e-5
                && let Some(axis) = safe_twist_axis(q.orientation)
            {
                let from = soft_twist_branch.unwrap_or_else(|| swing_twist_parts(q.orientation).1);
                let (_, to) = swing_twist_parts(goal);
                let delta = clamp_f32(to, lo, hi) - from;
                // Follow the admissible interval across a wide cone. Compare
                // swings at equal twist, then add the unwrapped child-X turn.
                let aligned = goal * Quat::from_axis_angle(Vec3::X, from - to);
                let swing = log(q.orientation.inv_mul(aligned));
                swing - axis * axis.dot(swing) + Vec3::X * delta
            } else {
                log(q.orientation.inv_mul(goal))
            };
            (error, q.orientation.inv_rotate(d.target_vel))
        } else {
            (
                Vec3::X * (d.target_pos.x - q.position),
                Vec3::X * d.target_vel.x,
            )
        };
        for (i, axis) in AXES.into_iter().enumerate() {
            let rate = q.velocity.dot(axis) as f64;
            self.motor_tau[i] = (error.dot(axis) as f64 - rate * h as f64) * d.stiffness as f64
                + (target.dot(axis) as f64 - rate) * d.damping as f64;
        }
        self.motor_gamma = h as f64 * (d.damping as f64 + h as f64 * d.stiffness as f64);
        Ok(())
    }
    fn factor(&mut self, link: &Link) -> Checked<()> {
        let mut d = SpatialMat6::default();
        let gamma = self.passive_gamma + self.motor_gamma;
        for i in 0..link.n {
            let s = link.st.0[i];
            self.ut.0[i] = self.ia.mul(s);
            self.u[i] = (self.passive_tau[i] + self.motor_tau[i]) - dot(s, self.p);
            for j in 0..link.n {
                d.0[i][j] = dot(self.ut.0[i], link.st.0[j]);
            }
            d.0[i][i] += gamma;
        }
        if link.n <= 3 {
            for i in 0..link.n {
                for j in 0..link.n {
                    d.0[i][j] += self.soft_gamma[i][j];
                }
            }
        }
        self.inv = d.inverse(link.n)?;
        // Restrict D^-1 to the tangent space of the active stops before
        // propagating child inertia. Swing and twist need not be principal axes.
        for axis in self.stops {
            if axis == Vec3::ZERO {
                continue;
            }
            if link.n == 1 {
                self.inv = SpatialMat6::default();
                break;
            }
            let n = SpatialVec6 {
                angular: axis,
                linear: Vec3::ZERO,
            }
            .wide();
            let col = self.inv.mul(n);
            let k = dot(n, col);
            if k > 0. {
                for (row, x) in self.inv.0.iter_mut().zip(col) {
                    add_scaled(row, col, -x / k);
                }
            }
        }
        Ok(())
    }
    // Each newly blocked direction requires another coupled ABA solve.
    fn activate_stops(
        &mut self,
        joint: ArticulationJoint,
        q: JointState,
        soft: bool,
    ) -> Checked<bool> {
        let old = self.stops;
        let (range, position, axis) = match joint {
            Fixed => return Ok(false),
            Revolute { limits, .. } | Prismatic { limits, .. } => (limits, q.position, Vec3::X),
            Spherical {
                swing_limit,
                twist_limit,
                ..
            } => {
                let (swing, twist) = swing_twist_parts(q.orientation);
                if let Some(limit) = swing_limit {
                    if limit == 0. {
                        self.stops[1] = Vec3::Y;
                        self.stops[2] = Vec3::Z;
                    } else if !soft && limit < PI - 1e-5 {
                        let outward = q.orientation.inv_rotate(swing.normalize_or_zero());
                        if swing.length() >= limit - 1e-6
                            && q.velocity.dot(outward) >= 0.
                            && narrow(self.qdd)?.angular.dot(outward) > 0.
                        {
                            self.stops[1] = outward;
                        }
                    }
                }
                if let Some(t_axis) = safe_twist_axis(q.orientation) {
                    (twist_limit, twist, t_axis)
                } else {
                    (None, 0., Vec3::X)
                }
            }
        };
        if let Some((lo, hi)) = range {
            let v = q.velocity.dot(axis);
            let dv = narrow(self.qdd)?.angular.dot(axis);
            if lo == hi
                || (!soft
                    && ((position <= lo && v <= 0. && dv < 0.)
                        || (position >= hi && v >= 0. && dv > 0.)))
            {
                self.stops[0] = axis;
            }
        }
        Ok(old != self.stops)
    }
    fn propagate(&self, n: usize, x: &SpatialMat6, parent: &mut Work) {
        // Ia = IA - U D^-1 Uᵀ, pa = pA + Ia c + U D^-1 u.
        let mut reduced = self.ia;
        let mut pa = self.p;
        for i in 0..n {
            let column = self.ut.transpose_mul(self.inv.0[i]);
            for (row, w) in reduced.0.iter_mut().zip(column) {
                add_scaled(row, self.ut.0[i], -w);
            }
            add_scaled(&mut pa, column, self.u[i]);
        }
        add_scaled(&mut pa, reduced.mul(self.c), 1.);
        parent.ia.accumulate(x, &reduced);
        add_scaled(&mut parent.p, x.transpose_mul(pa), 1.);
    }
    fn recover(&mut self, link: &Link, mut a: Six) -> Checked<()> {
        add_scaled(&mut a, self.c, 1.);
        let mut rhs = self.u;
        add_scaled(&mut rhs, self.ut.mul(a), -1.);
        self.qdd = self.inv.mul(rhs);
        add_scaled(&mut a, link.st.transpose_mul(self.qdd), 1.);
        self.a = a;
        if !a.iter().all(|x| x.is_finite()) {
            return Err(PhysicsError::NonFinite);
        }
        Ok(())
    }
}

// A transaction can drop its reference to the live topology without discarding
// the per-link state and work buffers needed by the next clone_from.
#[derive(Default)]
pub(crate) struct EmptyLinks(Arc<Vec<Link>>);

/// Dense, parent-before-child tree. State and scratch capacity grow only on insertion.
/// Mutations build a candidate state and commit only after successful validation.
pub struct ArticulationTree {
    pub(crate) links: Arc<Vec<Link>>,
    pub(crate) states: Vec<State>,
    next: Vec<State>,
    work: Vec<Work>,
    ab_cache: Vec<CachedAbLink>,
    ab_cache_valid: bool,
    limit_rows: Vec<LimitRow>,
    targets: Vec<Option<Drive>>,
    checkpoint: Vec<State>,
    pub(crate) soft_limits: Vec<ArticulationSoftLimit>,
    pub(crate) gravity_compensation: f32,
    pub(crate) feedforward_tau: Vec<Vec3>,
    pub(crate) soft_twist_branch: Vec<Option<f32>>,
    next_soft_twist_branch: Vec<Option<f32>>,
    checkpoint_soft_twist_branch: Vec<Option<f32>>,
    rnea_a: Vec<Six>,
    rnea_f: Vec<Six>,
    ik_chain: Vec<usize>,
    ik_jac: Vec<Six>,
    ik_delta: Vec<f64>,
    pub(crate) max_mass: f64,
    pub(crate) min_mass_moment: f64,
    pub(crate) self_collision: bool,
    pub(crate) disabled_pairs: Vec<(usize, usize)>,
}
impl ArticulationTree {
    pub(crate) fn has_v04_ext(&self) -> bool {
        self.gravity_compensation != 0.
            || self.soft_limits.iter().any(|s| s.is_soft())
            || self.feedforward_tau.iter().any(|&t| t != Vec3::ZERO)
            || self.soft_twist_branch.iter().any(|b| b.is_some())
    }
    // Reinitialize per-step scratch buffers only after all wire records have been checked.
    // Preserves persistent v0.4 fields (`soft_limits`, `gravity_compensation`,
    // `feedforward_tau`, `soft_twist_branch`) already populated by `read_tree`.
    pub(crate) fn reset_binary_scratch(&mut self) {
        let n = self.states.len();
        self.next.clone_from(&self.states);
        self.checkpoint.clone_from(&self.states);
        self.work.resize_with(n, Work::default);
        self.ab_cache.resize_with(n, CachedAbLink::default);
        self.ab_cache_valid = false;
        self.limit_rows.clear();
        self.limit_rows.reserve(n * 4);
        self.targets.resize(n.saturating_sub(1), None);
        if self.soft_limits.len() != n {
            self.soft_limits.resize(n, ArticulationSoftLimit::HARD);
        }
        if self.feedforward_tau.len() != n {
            self.feedforward_tau.resize(n, Vec3::ZERO);
        }
        if self.soft_twist_branch.len() != n {
            self.soft_twist_branch.resize(n, None);
        }
        self.next_soft_twist_branch
            .clone_from(&self.soft_twist_branch);
        self.checkpoint_soft_twist_branch
            .clone_from(&self.soft_twist_branch);
        self.rnea_a.resize(n, ZERO);
        self.rnea_f.resize(n, ZERO);
        self.ik_chain.clear();
        self.ik_chain.reserve(n);
        let dofs = self.dof_count();
        self.ik_jac.clear();
        self.ik_jac.reserve(dofs);
        self.ik_delta.clear();
        self.ik_delta.reserve(dofs);
    }
    pub(crate) fn release_checkpoint_links(&mut self, empty: &EmptyLinks) {
        self.links.clone_from(&empty.0);
    }
    /// Creates a tree at rest. The base always has index zero.
    pub fn new(base: Base, world: Transform3) -> Checked<Self> {
        let mut root = Link::default();
        if let Base::Floating(body) = base {
            let (inertia, _) = body.matrix_and_min_inertia()?;
            inertia.inverse(6)?;
            root.inertia = inertia;
            root.com = vector(body.com)?;
            root.n = 6;
            for (i, row) in root.st.0.iter_mut().enumerate() {
                row[i] = 1.;
            }
        }
        let state = State {
            world: pose(world)?,
            ..State::default()
        };
        let root_dofs = root.n;
        Ok(Self {
            links: Arc::new(vec![root]),
            states: vec![state],
            next: vec![state],
            work: vec![Work::default()],
            ab_cache: vec![CachedAbLink::default()],
            ab_cache_valid: false,
            limit_rows: Vec::new(),
            targets: Vec::new(),
            checkpoint: vec![state],
            soft_limits: vec![ArticulationSoftLimit::HARD],
            gravity_compensation: 0.,
            feedforward_tau: vec![Vec3::ZERO],
            soft_twist_branch: vec![None],
            next_soft_twist_branch: vec![None],
            checkpoint_soft_twist_branch: vec![None],
            rnea_a: vec![ZERO],
            rnea_f: vec![ZERO],
            ik_chain: Vec::with_capacity(1),
            ik_jac: Vec::with_capacity(root_dofs),
            ik_delta: Vec::with_capacity(root_dofs),
            max_mass: 0.,
            min_mass_moment: f64::MAX,
            self_collision: false,
            disabled_pairs: Vec::new(),
        })
    }
    /// Appends a child with zero armature, passive damping, and joint friction.
    /// Rest maps the joint's zero frame into parent coordinates.
    pub fn add_link(
        &mut self,
        parent: usize,
        rest: Transform3,
        body: LinkBody,
        joint: ArticulationJoint,
        initial: JointState,
    ) -> Checked<usize> {
        self.add_link_with_dynamics(
            parent,
            rest,
            body,
            joint,
            initial,
            ArticulationJointDynamics::default(),
        )
    }
    /// Appends a child with explicit joint armature, passive damping, and Coulomb friction.
    pub fn add_link_with_dynamics(
        &mut self,
        parent: usize,
        rest: Transform3,
        body: LinkBody,
        mut joint: ArticulationJoint,
        mut initial: JointState,
        dynamics: ArticulationJointDynamics,
    ) -> Checked<usize> {
        let parent_state = *self.get(parent)?;
        let dynamics = dynamics.validated()?;
        if matches!(joint, Fixed)
            && (dynamics.armature != 0. || dynamics.damping != 0. || dynamics.friction != 0.)
        {
            return Err(INVALID);
        }
        joint.validate(&mut initial)?;
        let (inertia, min_i) = body.matrix_and_min_inertia()?;
        let mut link = Link {
            parent,
            rest: pose(rest)?,
            joint,
            inertia,
            com: vector(body.com)?,
            armature: dynamics.armature,
            damping: dynamics.damping,
            friction: dynamics.friction,
            ..Link::default()
        };
        link.configure_motion();
        let mut state = State {
            joint: initial,
            ..State::default()
        };
        state.refresh(&link, parent_state)?;
        let i = self.links.len();
        let added_dofs = link.n;
        Arc::make_mut(&mut self.links).push(link);
        self.states.push(state);
        self.next.push(state);
        self.work.push(Work::default());
        self.ab_cache.push(CachedAbLink::default());
        self.ab_cache_valid = false;
        self.limit_rows.reserve(4);
        self.targets.push(None);
        self.checkpoint.push(state);
        self.soft_limits.push(ArticulationSoftLimit::HARD);
        self.feedforward_tau.push(Vec3::ZERO);
        self.soft_twist_branch.push(None);
        self.next_soft_twist_branch.push(None);
        self.checkpoint_soft_twist_branch.push(None);
        self.rnea_a.push(ZERO);
        self.rnea_f.push(ZERO);
        self.ik_chain.reserve(1);
        self.ik_jac.reserve(added_dofs);
        self.ik_delta.reserve(added_dofs);
        let m = body.mass as f64;
        self.max_mass = max_f64(self.max_mass, m);
        let eff_min_i = if matches!(joint, Revolute { .. } | Spherical { .. }) {
            min_i + dynamics.armature as f64
        } else {
            min_i
        };
        self.min_mass_moment = min_f64(self.min_mass_moment, m * eff_min_i);
        Ok(i)
    }
    /// Returns the passive joint dynamics (armature, damping, friction) of a child link.
    pub fn joint_dynamics(&self, link: usize) -> Checked<ArticulationJointDynamics> {
        if link == 0 {
            return Err(INVALID);
        }
        let l = self.links.get(link).ok_or(PhysicsError::InvalidHandle)?;
        Ok(ArticulationJointDynamics {
            armature: l.armature,
            damping: l.damping,
            friction: l.friction,
        })
    }
    /// Updates passive joint armature, viscous damping, and Coulomb friction on a child link.
    pub fn set_joint_dynamics(
        &mut self,
        link: usize,
        dynamics: ArticulationJointDynamics,
    ) -> Checked<()> {
        if link == 0 {
            return Err(INVALID);
        }
        let dynamics = dynamics.validated()?;
        let cur = self.links.get(link).ok_or(PhysicsError::InvalidHandle)?;
        if matches!(cur.joint, Fixed)
            && (dynamics.armature != 0. || dynamics.damping != 0. || dynamics.friction != 0.)
        {
            return Err(INVALID);
        }
        let l = &mut Arc::make_mut(&mut self.links)[link];
        l.armature = dynamics.armature;
        l.damping = dynamics.damping;
        l.friction = dynamics.friction;
        self.ab_cache_valid = false;
        self.recompute_mass_bounds()
    }
    pub(crate) fn recompute_mass_bounds(&mut self) -> Checked<()> {
        let mut max_mass = 0.0f64;
        let mut min_mass_moment = f64::MAX;
        for l in self.links.iter().skip(1) {
            let m = l.inertia.0[3][3];
            let min_i = link_min_inertia_at_com(l)?;
            let eff_min_i = if matches!(l.joint, Revolute { .. } | Spherical { .. }) {
                min_i + l.armature as f64
            } else {
                min_i
            };
            max_mass = max_f64(max_mass, m);
            min_mass_moment = min_f64(min_mass_moment, m * eff_min_i);
        }
        self.max_mass = max_mass;
        self.min_mass_moment = min_mass_moment;
        Ok(())
    }
    /// Returns whether intra-tree self-collision between non-adjacent links is enabled.
    pub fn self_collision(&self) -> bool {
        self.self_collision
    }
    /// Enables or disables intra-tree self-collision between non-adjacent links.
    pub fn set_self_collision(&mut self, enabled: bool) {
        self.self_collision = enabled;
    }
    /// Suppresses intra-tree self-collision between two link indices.
    pub fn disable_self_collision_pair(&mut self, a: usize, b: usize) -> Checked<()> {
        if a >= self.links.len() || b >= self.links.len() || a == b {
            return Err(INVALID);
        }
        let pair = if a < b { (a, b) } else { (b, a) };
        if let Err(pos) = self.disabled_pairs.binary_search(&pair) {
            self.disabled_pairs.insert(pos, pair);
        }
        Ok(())
    }
    /// Re-enables intra-tree self-collision between two non-adjacent links.
    pub fn enable_self_collision_pair(&mut self, a: usize, b: usize) -> Checked<()> {
        if a >= self.links.len() || b >= self.links.len() || a == b {
            return Err(INVALID);
        }
        let pair = if a < b { (a, b) } else { (b, a) };
        if let Ok(pos) = self.disabled_pairs.binary_search(&pair) {
            self.disabled_pairs.remove(pos);
        }
        Ok(())
    }
    /// Returns whether intra-tree contacts between links `a` and `b` are permitted.
    pub fn is_self_collision_allowed(&self, a: usize, b: usize) -> bool {
        if !self.self_collision || a == b || a >= self.links.len() || b >= self.links.len() {
            return false;
        }
        if (a > 0 && self.links[a].parent == b) || (b > 0 && self.links[b].parent == a) {
            return false;
        }
        let pair = if a < b { (a, b) } else { (b, a) };
        self.disabled_pairs.binary_search(&pair).is_err()
    }
    fn get(&self, i: usize) -> Checked<&State> {
        self.states.get(i).ok_or(PhysicsError::InvalidHandle)
    }
    /// World pose at the inboard joint (or the base frame).
    pub fn link_world_pose(&self, link: usize) -> Checked<Transform3> {
        Ok(self.get(link)?.world)
    }
    /// World angular velocity and world linear velocity at the frame origin.
    pub fn link_velocity(&self, link: usize) -> Checked<SpatialVec6> {
        let s = self.get(link)?;
        s.v.rotate(s.world.q).checked()
    }
    /// World velocity of a material point on a link.
    pub fn link_velocity_at_point(&self, link: usize, world_point: Vec3) -> Checked<Vec3> {
        let s = self.get(link)?;
        s.point_velocity(vector(world_point)?, s.v)
    }
    /// Returns the reduced coordinates of a child joint.
    pub fn joint_state(&self, link: usize) -> Checked<JointState> {
        if link == 0 {
            return Err(INVALID);
        }
        Ok(self.get(link)?.joint)
    }
    /// Sets a persistent world-space force and moment about the moving link origin.
    pub fn set_external_wrench(&mut self, link: usize, wrench: SpatialVec6) -> Checked<()> {
        Arc::make_mut(&mut self.links)
            .get_mut(link)
            .ok_or(PhysicsError::InvalidHandle)?
            .wrench = wrench.checked()?;
        Ok(())
    }
    // Backward factorization and forward substitution are identical for
    // accelerations and impulsive velocity changes. Only the RHS differs.
    fn solve(&mut self) -> Checked<()> {
        Self::solve_at(&self.links, &self.states, &mut self.work)
    }
    fn solve_at(links: &[Link], states: &[State], work: &mut [Work]) -> Checked<()> {
        for i in (0..links.len()).rev() {
            let link = &links[i];
            let (parents, children) = work.split_at_mut(i);
            let w = &mut children[0];
            w.factor(link)?;
            if i > 0 {
                w.propagate(link.n, &states[i].x, &mut parents[link.parent]);
            }
        }
        for (i, link) in links.iter().enumerate() {
            let a = if i == 0 {
                ZERO
            } else {
                states[i].x.mul(work[link.parent].a)
            };
            work[i].recover(link, a)?;
        }
        Ok(())
    }

    // Factorize base-state ABA (no active stops, armature included) once per pose.
    fn build_ab_cache_for(
        links: &[Link],
        states: &[State],
        cache: &mut [CachedAbLink],
    ) -> Checked<()> {
        for (c, l) in cache.iter_mut().zip(links) {
            c.ia = l.inertia;
        }
        for i in (0..links.len()).rev() {
            let link = &links[i];
            let (parents, children) = cache.split_at_mut(i);
            let c = &mut children[0];
            let mut d = SpatialMat6::default();
            let armature = link.armature as f64;
            for r in 0..link.n {
                let s = link.st.0[r];
                c.ut.0[r] = c.ia.mul(s);
                for j in 0..link.n {
                    d.0[r][j] = dot(c.ut.0[r], link.st.0[j]);
                }
                d.0[r][r] += armature;
            }
            c.inv = d.inverse(link.n)?;
            let mut reduced = c.ia;
            for r in 0..link.n {
                let column = c.ut.transpose_mul(c.inv.0[r]);
                c.u_inv[r] = column;
                if i > 0 {
                    for (row, w) in reduced.0.iter_mut().zip(column) {
                        add_scaled(row, c.ut.0[r], -w);
                    }
                }
            }
            if i > 0 {
                parents[link.parent].ia.accumulate(&states[i].x, &reduced);
            }
        }
        Ok(())
    }

    fn ensure_ab_cache(&mut self) -> Checked<()> {
        if !self.ab_cache_valid {
            Self::build_ab_cache_for(&self.links, &self.states, &mut self.ab_cache)?;
            self.ab_cache_valid = true;
        }
        Ok(())
    }

    // Vector-only backward RHS propagation + forward recovery using cached ABA factors.
    // Bit-identical to `solve_at` when c == ZERO and no stops are active.
    fn solve_rhs_cached(
        links: &[Link],
        states: &[State],
        cache: &[CachedAbLink],
        work: &mut [Work],
    ) -> Checked<()> {
        for i in (0..links.len()).rev() {
            let link = &links[i];
            let c = &cache[i];
            let (parents, children) = work.split_at_mut(i);
            let w = &mut children[0];
            let mut pa = w.p;
            for r in 0..link.n {
                let u = (w.passive_tau[r] + w.motor_tau[r]) - dot(link.st.0[r], w.p);
                w.u[r] = u;
                if i > 0 {
                    add_scaled(&mut pa, c.u_inv[r], u);
                }
            }
            if i > 0 {
                add_scaled(
                    &mut parents[link.parent].p,
                    states[i].x.transpose_mul(pa),
                    1.,
                );
            }
        }
        for (i, link) in links.iter().enumerate() {
            let c = &cache[i];
            let mut a = if i == 0 {
                ZERO
            } else {
                states[i].x.mul(work[link.parent].a)
            };
            let w = &mut work[i];
            let mut rhs = w.u;
            add_scaled(&mut rhs, c.ut.mul(a), -1.);
            w.qdd = c.inv.mul(rhs);
            add_scaled(&mut a, link.st.transpose_mul(w.qdd), 1.);
            w.a = a;
            if !a.iter().all(|x| x.is_finite()) {
                return Err(PhysicsError::NonFinite);
            }
        }
        Ok(())
    }

    // Pass 1 uses the kinematics cached on insertion or the preceding commit.
    // Also collect the target momentum about the old root, including external loads.
    fn prepare(&mut self, h: f32, gravity: Vec3, project: bool) -> Checked<Six> {
        let mut momentum = ZERO;
        let use_grav_comp = self.gravity_compensation > 0. && gravity != Vec3::ZERO;
        if use_grav_comp {
            for (i, (&link, &s)) in self.links.iter().zip(&self.states).enumerate() {
                let g = SpatialVec6 {
                    angular: Vec3::ZERO,
                    linear: s.world.q.conjugate().rotate(gravity),
                };
                self.rnea_f[i] = link.inertia.mul(g.wide()).map(|x| -x);
            }
            for i in (1..self.links.len()).rev() {
                let parent = self.links[i].parent;
                let f_child = self.rnea_f[i];
                add_scaled(
                    &mut self.rnea_f[parent],
                    self.states[i].x.transpose_mul(f_child),
                    1.,
                );
            }
        }
        let g_scale = self.gravity_compensation as f64;
        for (i, (&link, &s)) in self.links.iter().zip(&self.states).enumerate() {
            let mut w = Work {
                ia: link.inertia,
                ..Work::default()
            };
            let inv = s.world.q.conjugate();
            let g = SpatialVec6 {
                angular: Vec3::ZERO,
                linear: inv.rotate(gravity),
            };
            let mut load = link.inertia.mul(g.wide());
            add_scaled(&mut load, link.wrench.rotate(inv).wide(), 1.);
            let mut mv = link.inertia.mul(s.v.wide());
            w.p = s.v.cross_force(narrow(mv)?)?.wide();
            add_scaled(&mut w.p, load, -1.);
            if i > 0 {
                w.c = s.v.cross_motion(s.joint_motion(&link)?)?.wide();
            }
            if self.links[0].n == 6 {
                add_scaled(&mut mv, load, h as f64);
                let x = about(s.world, self.states[0].world.p);
                add_scaled(&mut momentum, x.transpose_mul(mv), 1.);
            }
            w.passive(&link, s.joint, h);
            if i > 0 {
                if use_grav_comp {
                    for r in 0..link.n {
                        w.passive_tau[r] += g_scale * dot(link.st.0[r], self.rnea_f[i]);
                    }
                }
                let ff = self.feedforward_tau[i];
                if ff != Vec3::ZERO {
                    let ff_arr = [ff.x as f64, ff.y as f64, ff.z as f64];
                    for (r, &val) in ff_arr.iter().enumerate().take(link.n.min(3)) {
                        w.passive_tau[r] += val;
                    }
                }
                let soft = self.soft_limits[i];
                if soft.is_soft() {
                    w.soft_limit(link.joint, s.joint, h, soft, self.soft_twist_branch[i]);
                }
            }
            if project {
                w.motor_tau = self.work[i].motor_tau;
                w.motor_gamma = self.work[i].motor_gamma;
            } else {
                w.motor(link.joint, s.joint, h, self.soft_twist_branch[i])?;
            }
            self.work[i] = w;
        }
        Ok(momentum)
    }
    // Grow the active set monotonically. A spherical motor has a single
    // magnitude cap, so all three lanes enter the active set together.
    // Passive damping and armature remain untouched when a motor saturates.
    fn project_drives(&mut self) -> bool {
        let mut changed = false;
        for (link, w) in self.links.iter().zip(&mut self.work) {
            let Some(d) = link.joint.drive() else {
                continue;
            };
            if w.motor_gamma == 0. {
                continue;
            }
            let mut effort = w.motor_tau;
            add_scaled(&mut effort, w.qdd, -w.motor_gamma);
            let cap = d.max_force as f64;
            if dot(effort, effort) > cap * cap {
                // Scale before the portable square root, even for a one-newton cap.
                let peak = effort.iter().fold(0., |a, x| max_f64(a, abs_f64(*x)));
                let unit = effort.map(|x| x / peak);
                let norm = sqrt_f32(dot(unit, unit) as f32) as f64;
                w.motor_tau = unit.map(|x| x * cap / norm);
                w.motor_gamma = 0.;
                changed = true;
            }
        }
        changed
    }
    // Estimate the fast transverse mode of a loaded, anchored chain.
    // Tension T ≈ M g, radius of gyration r = sqrt(I/m), ω² ≈ T/(m r).
    // Use (h ω)^4 to avoid a square root. This conservative scale estimate
    // is a heuristic, not a stability guarantee for arbitrary forcing.
    pub(crate) fn subdivisions(&self, h: f32, gravity: Vec3) -> Checked<usize> {
        if self.links[0].n == 6 {
            return Ok(1);
        }
        let load = h as f64 * h as f64 * self.max_mass;
        let mut ratio =
            load * load * finite(gravity.length_squared())? as f64 / self.min_mass_moment;
        let mut count = 1;
        while ratio > 1. {
            if count == 16 {
                return Err(INVALID);
            }
            ratio *= 1. / 16.;
            count *= 2;
        }
        Ok(count)
    }
    /// Advances one positive semi-implicit substep under world gravity.
    /// Heavy anchored systems can split it into up to 16 equal increments.
    /// Returns an error without changing state if a smaller step is required.
    pub fn substep(&mut self, h: f32, gravity: Vec3) -> Checked<()> {
        let h = finite(h)?;
        if h <= 0. {
            return Err(INVALID);
        }
        let gravity = vector(gravity)?;
        let count = self.subdivisions(h, gravity)?;
        if count == 1 {
            return self.advance(h, gravity);
        }
        self.checkpoint.copy_from_slice(&self.states);
        self.checkpoint_soft_twist_branch
            .copy_from_slice(&self.soft_twist_branch);
        for _ in 0..count {
            if let Err(e) = self.advance(h / count as f32, gravity) {
                core::mem::swap(&mut self.states, &mut self.checkpoint);
                core::mem::swap(
                    &mut self.soft_twist_branch,
                    &mut self.checkpoint_soft_twist_branch,
                );
                self.ab_cache_valid = false;
                return Err(e);
            }
        }
        Ok(())
    }
    fn advance(&mut self, h: f32, gravity: Vec3) -> Checked<()> {
        let target = self.accelerate(h, gravity)?;
        self.finish(h, target)
    }
    fn accelerate(&mut self, h: f32, gravity: Vec3) -> Checked<Six> {
        let target = self.prepare(h, gravity, false)?;
        self.solve()?;
        // Each retry freezes at least one more motor.
        for _ in 1..self.links.len() {
            if !self.project_drives() {
                break;
            }
            self.prepare(h, gravity, true)?;
            self.solve()?;
        }
        Ok(target)
    }
    // The world inserts contact impulses between velocity and pose integration.
    // Its transaction protects the intermediate state if either phase fails.
    pub(crate) fn begin_contacts(&mut self, h: f32, gravity: Vec3) -> Checked<Six> {
        let target = self.accelerate(h, gravity)?;
        self.integrate(h, false)?;
        core::mem::swap(&mut self.states, &mut self.next);
        Ok(target)
    }
    // Integrates poses, refreshes FK, resolves coupled joint limits + dry friction,
    // and balances floating-base momentum at the rigid Integrate boundary (BEFORE Pass::Relax).
    pub(crate) fn integrate_poses(&mut self, h: f32, target: Six) -> Checked<()> {
        for w in &mut self.work {
            w.qdd = ZERO;
        }
        self.finish(h, target)
    }
    fn finish(&mut self, h: f32, target: Six) -> Checked<()> {
        self.integrate(h, true)?;
        let cache_ready = self.resolve_limits(h)?;
        if self.links[0].n == 6 {
            self.translate_com(target, h)?;
            self.balance(target)?;
        }
        core::mem::swap(&mut self.states, &mut self.next);
        core::mem::swap(
            &mut self.soft_twist_branch,
            &mut self.next_soft_twist_branch,
        );
        // `translate_com` shifts world origins uniformly (preserving relative `x`)
        // and `balance` only adjusts velocities, so the cache built on `self.next`
        // remains valid for `self.states` during `Pass::Relax` and `Pass::Finish`.
        self.ab_cache_valid = cache_ready;
        Ok(())
    }
    // Coupled PGS solver over active unilateral/bilateral joint limits (Revolute,
    // Prismatic, and Spherical swing/twist) and dry joint friction using cached ABA.
    // Maintains signed bounded accumulated impulses so over-constrained stops can
    // release cleanly (e.g. two-slider `(1, -4) -> (-1, 0)`), and conserves floating-base
    // momentum via exact ABA coupling. Returns true if `self.ab_cache` was populated for `self.next`.
    fn resolve_limits(&mut self, h: f32) -> Checked<bool> {
        self.limit_rows.clear();
        let h64 = h as f64;
        for (i, link) in self.links.iter().enumerate().skip(1) {
            let q = self.next[i].joint;
            let soft = self.soft_limits[i].is_soft();
            let mut locked_all = false;
            match link.joint {
                Fixed => continue,
                Revolute { limits, .. } | Prismatic { limits, .. } => {
                    if let Some((lo, hi)) = limits {
                        if lo == hi {
                            locked_all = true;
                            self.limit_rows.push(LimitRow {
                                link: i,
                                kind: LimitRowKind::ScalarStop {
                                    axis: Vec3::X,
                                    lo: -f64::INFINITY,
                                    hi: f64::INFINITY,
                                    k: 0.,
                                    lambda: 0.,
                                    hard_stop: true,
                                },
                            });
                        } else if !soft {
                            if q.position <= lo + 1e-6 {
                                self.limit_rows.push(LimitRow {
                                    link: i,
                                    kind: LimitRowKind::ScalarStop {
                                        axis: Vec3::X,
                                        lo: 0.,
                                        hi: f64::INFINITY,
                                        k: 0.,
                                        lambda: 0.,
                                        hard_stop: true,
                                    },
                                });
                            }
                            if q.position >= hi - 1e-6 {
                                self.limit_rows.push(LimitRow {
                                    link: i,
                                    kind: LimitRowKind::ScalarStop {
                                        axis: Vec3::X,
                                        lo: -f64::INFINITY,
                                        hi: 0.,
                                        k: 0.,
                                        lambda: 0.,
                                        hard_stop: true,
                                    },
                                });
                            }
                        }
                    }
                    if !locked_all && link.friction > 0. && h64 > 0. {
                        let cap = link.friction as f64 * h64;
                        self.limit_rows.push(LimitRow {
                            link: i,
                            kind: LimitRowKind::ScalarStop {
                                axis: Vec3::X,
                                lo: -cap,
                                hi: cap,
                                k: 0.,
                                lambda: 0.,
                                hard_stop: false,
                            },
                        });
                    }
                }
                Spherical {
                    swing_limit,
                    twist_limit,
                    ..
                } => {
                    let (swing, twist) = swing_twist_parts(q.orientation);
                    let mut swing_locked = false;
                    if let Some(limit) = swing_limit {
                        if limit == 0. {
                            swing_locked = true;
                            for axis in [Vec3::Y, Vec3::Z] {
                                self.limit_rows.push(LimitRow {
                                    link: i,
                                    kind: LimitRowKind::ScalarStop {
                                        axis,
                                        lo: -f64::INFINITY,
                                        hi: f64::INFINITY,
                                        k: 0.,
                                        lambda: 0.,
                                        hard_stop: true,
                                    },
                                });
                            }
                        } else if !soft && limit < PI - 1e-5 {
                            let tilt = swing.length();
                            if tilt >= limit - 1e-5 {
                                let outward = q.orientation.inv_rotate(swing.normalize_or_zero());
                                if outward != Vec3::ZERO {
                                    self.limit_rows.push(LimitRow {
                                        link: i,
                                        kind: LimitRowKind::ScalarStop {
                                            axis: outward,
                                            lo: -f64::INFINITY,
                                            hi: 0.,
                                            k: 0.,
                                            lambda: 0.,
                                            hard_stop: true,
                                        },
                                    });
                                }
                            }
                        }
                    }
                    let mut twist_locked = false;
                    if let Some((lo, hi)) = twist_limit
                        && let Some(axis) = safe_twist_axis(q.orientation)
                    {
                        if lo == hi {
                            twist_locked = true;
                            self.limit_rows.push(LimitRow {
                                link: i,
                                kind: LimitRowKind::ScalarStop {
                                    axis,
                                    lo: -f64::INFINITY,
                                    hi: f64::INFINITY,
                                    k: 0.,
                                    lambda: 0.,
                                    hard_stop: true,
                                },
                            });
                        } else if !soft {
                            if twist <= lo + 1e-5 {
                                self.limit_rows.push(LimitRow {
                                    link: i,
                                    kind: LimitRowKind::ScalarStop {
                                        axis,
                                        lo: 0.,
                                        hi: f64::INFINITY,
                                        k: 0.,
                                        lambda: 0.,
                                        hard_stop: true,
                                    },
                                });
                            }
                            if twist >= hi - 1e-5 {
                                self.limit_rows.push(LimitRow {
                                    link: i,
                                    kind: LimitRowKind::ScalarStop {
                                        axis,
                                        lo: -f64::INFINITY,
                                        hi: 0.,
                                        k: 0.,
                                        lambda: 0.,
                                        hard_stop: true,
                                    },
                                });
                            }
                        }
                    }
                    if !(swing_locked && twist_locked) && link.friction > 0. && h64 > 0. {
                        self.limit_rows.push(LimitRow {
                            link: i,
                            kind: LimitRowKind::SphericalFriction {
                                cap: link.friction as f64 * h64,
                                k: [0.; 3],
                                lambda: [0.; 3],
                            },
                        });
                    }
                }
            }
        }
        if self.limit_rows.is_empty() {
            return Ok(false);
        }
        Self::build_ab_cache_for(&self.links, &self.next, &mut self.ab_cache)?;
        // Precompute diagonal effective inverse mass for every candidate row via cached ABA.
        for row_idx in 0..self.limit_rows.len() {
            let link = self.limit_rows[row_idx].link;
            match self.limit_rows[row_idx].kind {
                LimitRowKind::ScalarStop { axis, .. } => {
                    for w in &mut self.work {
                        w.p = ZERO;
                        w.passive_tau = ZERO;
                        w.motor_tau = ZERO;
                    }
                    self.work[link].motor_tau[0] = axis.x as f64;
                    self.work[link].motor_tau[1] = axis.y as f64;
                    self.work[link].motor_tau[2] = axis.z as f64;
                    Self::solve_rhs_cached(
                        &self.links,
                        &self.next,
                        &self.ab_cache,
                        &mut self.work,
                    )?;
                    let qdd = self.work[link].qdd;
                    let k =
                        qdd[0] * axis.x as f64 + qdd[1] * axis.y as f64 + qdd[2] * axis.z as f64;
                    if k <= 0. || !k.is_finite() {
                        return Err(INVALID);
                    }
                    if let LimitRowKind::ScalarStop { k: dst, .. } =
                        &mut self.limit_rows[row_idx].kind
                    {
                        *dst = k;
                    }
                }
                LimitRowKind::SphericalFriction { .. } => {
                    let mut ks = [0.; 3];
                    for (a, axis) in AXES.into_iter().enumerate() {
                        for w in &mut self.work {
                            w.p = ZERO;
                            w.passive_tau = ZERO;
                            w.motor_tau = ZERO;
                        }
                        self.work[link].motor_tau[a] = 1.;
                        Self::solve_rhs_cached(
                            &self.links,
                            &self.next,
                            &self.ab_cache,
                            &mut self.work,
                        )?;
                        let k = self.work[link].qdd[a];
                        let _ = axis;
                        if k <= 0. || !k.is_finite() {
                            return Err(INVALID);
                        }
                        ks[a] = k;
                    }
                    if let LimitRowKind::SphericalFriction { k: dst, .. } =
                        &mut self.limit_rows[row_idx].kind
                    {
                        *dst = ks;
                    }
                }
            }
        }
        // Keep generalized velocities in f64 during PGS using `work[i].c` as scratch
        // (zero extra allocations; `c` is unused during cached impulse solves).
        self.work[0].c = self.next[0].v.wide();
        for i in 1..self.links.len() {
            let v = self.next[i].joint.velocity;
            self.work[i].c = [v.x as f64, v.y as f64, v.z as f64, 0., 0., 0.];
        }
        let max_iters = (self.limit_rows.len() * 6).clamp(24, 256);
        let mut any_changed = false;
        for _ in 0..max_iters {
            let mut max_delta = 0.0f64;
            for row_idx in 0..self.limit_rows.len() {
                let link = self.limit_rows[row_idx].link;
                match self.limit_rows[row_idx].kind {
                    LimitRowKind::ScalarStop {
                        axis,
                        lo,
                        hi,
                        k,
                        lambda,
                        ..
                    } => {
                        let vel = self.work[link].c;
                        let v = vel[0] * axis.x as f64
                            + vel[1] * axis.y as f64
                            + vel[2] * axis.z as f64;
                        let next_lambda = min_f64(max_f64(lambda - v / k, lo), hi);
                        let delta = next_lambda - lambda;
                        if abs_f64(delta) <= 1e-15 {
                            continue;
                        }
                        max_delta = max_f64(max_delta, abs_f64(delta));
                        any_changed = true;
                        if let LimitRowKind::ScalarStop { lambda: dst, .. } =
                            &mut self.limit_rows[row_idx].kind
                        {
                            *dst = next_lambda;
                        }
                        for w in &mut self.work {
                            w.p = ZERO;
                            w.passive_tau = ZERO;
                            w.motor_tau = ZERO;
                        }
                        self.work[link].motor_tau[0] = axis.x as f64 * delta;
                        self.work[link].motor_tau[1] = axis.y as f64 * delta;
                        self.work[link].motor_tau[2] = axis.z as f64 * delta;
                        Self::solve_rhs_cached(
                            &self.links,
                            &self.next,
                            &self.ab_cache,
                            &mut self.work,
                        )?;
                        let root_dq = self.work[0].qdd;
                        add_scaled(&mut self.work[0].c, root_dq, 1.);
                        for j in 1..self.links.len() {
                            let dq = self.work[j].qdd;
                            self.work[j].c[0] += dq[0];
                            self.work[j].c[1] += dq[1];
                            self.work[j].c[2] += dq[2];
                        }
                    }
                    LimitRowKind::SphericalFriction { cap, k, lambda } => {
                        let vel = self.work[link].c;
                        let mut cand = [
                            lambda[0] - vel[0] / k[0],
                            lambda[1] - vel[1] / k[1],
                            lambda[2] - vel[2] / k[2],
                        ];
                        let n2 = cand[0] * cand[0] + cand[1] * cand[1] + cand[2] * cand[2];
                        if n2 > cap * cap {
                            let peak = max_f64(
                                abs_f64(cand[0]),
                                max_f64(abs_f64(cand[1]), abs_f64(cand[2])),
                            );
                            if peak > 0. {
                                let u = [cand[0] / peak, cand[1] / peak, cand[2] / peak];
                                let norm =
                                    sqrt_f32((u[0] * u[0] + u[1] * u[1] + u[2] * u[2]) as f32)
                                        as f64;
                                let s = cap / norm;
                                cand = [u[0] * s, u[1] * s, u[2] * s];
                            }
                        }
                        let delta = [
                            cand[0] - lambda[0],
                            cand[1] - lambda[1],
                            cand[2] - lambda[2],
                        ];
                        let dmax = max_f64(
                            abs_f64(delta[0]),
                            max_f64(abs_f64(delta[1]), abs_f64(delta[2])),
                        );
                        if dmax <= 1e-15 {
                            continue;
                        }
                        max_delta = max_f64(max_delta, dmax);
                        any_changed = true;
                        if let LimitRowKind::SphericalFriction { lambda: dst, .. } =
                            &mut self.limit_rows[row_idx].kind
                        {
                            *dst = cand;
                        }
                        for w in &mut self.work {
                            w.p = ZERO;
                            w.passive_tau = ZERO;
                            w.motor_tau = ZERO;
                        }
                        self.work[link].motor_tau[0] = delta[0];
                        self.work[link].motor_tau[1] = delta[1];
                        self.work[link].motor_tau[2] = delta[2];
                        Self::solve_rhs_cached(
                            &self.links,
                            &self.next,
                            &self.ab_cache,
                            &mut self.work,
                        )?;
                        let root_dq = self.work[0].qdd;
                        add_scaled(&mut self.work[0].c, root_dq, 1.);
                        for j in 1..self.links.len() {
                            let dq = self.work[j].qdd;
                            self.work[j].c[0] += dq[0];
                            self.work[j].c[1] += dq[1];
                            self.work[j].c[2] += dq[2];
                        }
                    }
                }
            }
            if max_delta <= 1e-12 {
                break;
            }
        }
        if any_changed {
            self.next[0].v = narrow(self.work[0].c)?;
            for i in 1..self.links.len() {
                let c = self.work[i].c;
                self.next[i].joint.velocity =
                    vector(Vec3::new(c[0] as f32, c[1] as f32, c[2] as f32))?;
            }
            // Snap sub-1e-5 residuals along actively holding hard stops to exact 0.0.
            for row in &self.limit_rows {
                if let LimitRowKind::ScalarStop {
                    axis,
                    lambda,
                    hard_stop: true,
                    lo,
                    hi,
                    ..
                } = row.kind
                    && (lambda != 0. || (!lo.is_finite() && !hi.is_finite()))
                {
                    if self.links[row.link].n == 1 {
                        if abs_f32(self.next[row.link].joint.velocity.x) < 1e-5 {
                            self.next[row.link].joint.velocity.x = 0.;
                        }
                    } else {
                        let v_along = self.next[row.link].joint.velocity.dot(axis);
                        if abs_f32(v_along) < 1e-5 {
                            self.next[row.link].joint.velocity =
                                (self.next[row.link].joint.velocity - axis * v_along)
                                    .flush_subnormal();
                        }
                    }
                }
            }
            for (i, link) in self.links.iter().enumerate().skip(1) {
                let parent = self.next[link.parent].v;
                self.next[i].refresh_velocity(link, parent)?;
            }
        }
        Ok(true)
    }
    pub(crate) fn shift_world_origin(&mut self, shift: Vec3) -> Checked<()> {
        for s in &mut self.states {
            s.world.p = vector(s.world.p - shift)?;
        }
        Ok(())
    }
    pub(crate) fn zero_velocities(&mut self) {
        for s in &mut self.states {
            s.v = SpatialVec6::default();
            s.joint.velocity = Vec3::ZERO;
        }
    }
    pub(crate) fn can_sleep(&self, lin_sq: f32, ang_sq: f32) -> bool {
        for (i, (l, s)) in self.links.iter().zip(&self.states).enumerate() {
            if s.v.linear.length_squared() > lin_sq || s.v.angular.length_squared() > ang_sq {
                return false;
            }
            if l.wrench.linear != Vec3::ZERO
                || l.wrench.angular != Vec3::ZERO
                || self.feedforward_tau[i] != Vec3::ZERO
            {
                return false;
            }
            if i == 0 {
                continue;
            }
            if self.soft_limits[i].is_soft() {
                const SOFT_OVERSHOOT_TOL: f32 = 1e-6;
                match l.joint {
                    Fixed => (),
                    Revolute {
                        limits: Some((lo, hi)),
                        ..
                    }
                    | Prismatic {
                        limits: Some((lo, hi)),
                        ..
                    } if lo < hi => {
                        if s.joint.position < lo - SOFT_OVERSHOOT_TOL
                            || s.joint.position > hi + SOFT_OVERSHOOT_TOL
                        {
                            return false;
                        }
                    }
                    Spherical {
                        swing_limit,
                        twist_limit,
                        ..
                    } => {
                        let (swing, raw_twist) = swing_twist_parts(s.joint.orientation);
                        if let Some(limit) = swing_limit
                            && limit > 0.
                            && limit < PI - 1e-5
                            && swing.length() > limit + SOFT_OVERSHOOT_TOL
                        {
                            return false;
                        }
                        if let Some((lo, hi)) = twist_limit
                            && lo < hi
                            && safe_twist_axis(s.joint.orientation).is_some()
                        {
                            let twist = self.soft_twist_branch[i].unwrap_or(raw_twist);
                            if twist < lo - SOFT_OVERSHOOT_TOL || twist > hi + SOFT_OVERSHOOT_TOL {
                                return false;
                            }
                        }
                    }
                    _ => (),
                }
            }
            if let Some(d) = l.joint.drive()
                && d.max_force > 0.
            {
                if d.target_vel != Vec3::ZERO {
                    return false;
                }
                if d.stiffness > 0. {
                    let err_sq = match l.joint {
                        Fixed => 0.,
                        Revolute { .. } | Prismatic { .. } => {
                            let e = d.target_pos.x - s.joint.position;
                            e * e
                        }
                        Spherical { .. } => {
                            let goal = match d.target_orientation {
                                Some(q) => q,
                                None => match exp(d.target_pos) {
                                    Ok(q) => q,
                                    Err(_) => return false,
                                },
                            };
                            log(s.joint.orientation.inv_mul(goal)).length_squared()
                        }
                    };
                    if err_sq > 1e-8 {
                        return false;
                    }
                }
            }
        }
        true
    }
    pub(crate) fn has_external_wrench(&self) -> bool {
        self.links
            .iter()
            .any(|l| l.wrench.linear != Vec3::ZERO || l.wrench.angular != Vec3::ZERO)
    }
    pub(crate) fn is_floating(&self) -> bool {
        self.links[0].n == 6
    }
    fn integrate(&mut self, scale: f32, advance: bool) -> Checked<()> {
        self.next.copy_from_slice(&self.states);
        if advance {
            self.next_soft_twist_branch
                .copy_from_slice(&self.soft_twist_branch);
        }
        let root = &mut self.next[0];
        if self.links[0].n == 6 {
            let mut v = root.v.wide();
            add_scaled(&mut v, self.work[0].qdd, scale as f64);
            root.v = narrow(v)?;
            if advance {
                // ABA gives the time derivative of body-frame components.
                let delta = exp(root.v.angular * scale)?;
                root.world.q = rotation(root.world.q * delta)?;
                // Translation follows total linear momentum after updating all joint poses.
            }
        }
        for (i, link) in self.links.iter().enumerate().skip(1) {
            let parent = self.next[link.parent];
            let s = &mut self.next[i];
            let dv = narrow(self.work[i].qdd)?.angular;
            s.joint.velocity = vector(s.joint.velocity + dv * scale)?;
            if advance {
                let soft = self.soft_limits[i].is_soft();
                link.joint.advance(&mut s.joint, scale, soft)?;
                if soft
                    && let Spherical {
                        twist_limit: Some((lo, hi)),
                        ..
                    } = link.joint
                    && lo < hi
                {
                    if safe_twist_axis(s.joint.orientation).is_some() {
                        let (_, raw) = swing_twist_parts(s.joint.orientation);
                        let next_ang = match self.soft_twist_branch[i] {
                            Some(prev) => unwrap_twist_f64(prev as f64, raw as f64) as f32,
                            None => raw,
                        };
                        self.next_soft_twist_branch[i] = Some(finite(next_ang)?);
                    } else {
                        self.next_soft_twist_branch[i] = None;
                    }
                }
                s.refresh(link, parent)?;
            } else {
                s.refresh_velocity(link, parent.v)?;
            }
        }
        Ok(())
    }
    // Both sets of poses are relative to the old root translation.
    fn translate_com(&mut self, momentum: Six, h: f32) -> Checked<()> {
        let mut delta = [momentum[3], momentum[4], momentum[5]].map(|p| p * h as f64);
        let mut mass = 0.;
        for ((old, new), link) in self.states.iter().zip(&self.next).zip(self.links.iter()) {
            let m = link.inertia.0[3][3];
            let d = (old.world.p - new.world.p)
                + (old.world.q.rotate(link.com) - new.world.q.rotate(link.com));
            for (x, v) in delta.iter_mut().zip([d.x, d.y, d.z]) {
                *x += m * v as f64;
            }
            mass += m;
        }
        let [x, y, z] = delta.map(|x| (x / mass) as f32);
        for s in &mut self.next {
            s.world.p = vector(s.world.p + Vec3::new(x, y, z))?;
        }
        Ok(())
    }
    // After a finite configuration change even exact instantaneous qdd
    // incurs O(h²) momentum error. Solve one locked-body 6x6 system for
    // a rigid velocity correction, preserving every relative joint rate.
    fn balance(&mut self, target: Six) -> Checked<()> {
        let origin = self.next[0].world.p;
        let shift = about(
            Transform3 {
                p: self.states[0].world.p,
                q: Quat::IDENTITY,
            },
            origin,
        );
        let mut residual = shift.transpose_mul(target);
        let mut locked = SpatialMat6::default();
        for (s, link) in self.next.iter().zip(self.links.iter()) {
            let x = about(s.world, origin);
            locked.accumulate(&x, &link.inertia);
            add_scaled(
                &mut residual,
                x.transpose_mul(link.inertia.mul(s.v.wide())),
                -1.,
            );
        }
        let correction = locked.inverse(6)?.mul(residual);
        let mut v = self.next[0].v.wide();
        add_scaled(
            &mut v,
            about(self.next[0].world, origin).mul(correction),
            1.,
        );
        self.next[0].v = narrow(v)?;
        for (i, link) in self.links.iter().enumerate().skip(1) {
            let parent = self.next[link.parent].v;
            self.next[i].refresh_velocity(link, parent)?;
        }
        Ok(())
    }
    fn impulse(&mut self, link: usize, p: Vec3, linear: Vec3, angular: Vec3) -> Checked<()> {
        let world = self.get(link)?.world;
        let linear = vector(linear)?;
        let wrench = SpatialVec6 {
            linear,
            angular: vector(angular)? + (vector(p)? - world.p).cross(linear),
        };
        let local = wrench.rotate(world.q.conjugate()).checked()?;
        let neg_local = local.wide().map(|x| -x);
        // Fast path: vector-only solve on the substep-cached base ABA factorization.
        self.ensure_ab_cache()?;
        for w in &mut self.work {
            w.p = ZERO;
            w.passive_tau = ZERO;
            w.motor_tau = ZERO;
            w.stops = [Vec3::ZERO; 3];
        }
        self.work[link].p = neg_local;
        Self::solve_rhs_cached(&self.links, &self.states, &self.ab_cache, &mut self.work)?;
        let mut changed = false;
        for (i, ((l, s), w)) in self
            .links
            .iter()
            .zip(&self.states)
            .zip(&mut self.work)
            .enumerate()
        {
            changed |= w.activate_stops(l.joint, s.joint, self.soft_limits[i].is_soft())?;
        }
        if !changed {
            return Ok(());
        }
        // Active stop path: fall back to full constrained ABA factorization with stops.
        loop {
            for (w, l) in self.work.iter_mut().zip(self.links.iter()) {
                *w = Work {
                    ia: l.inertia,
                    passive_gamma: l.armature as f64,
                    stops: w.stops,
                    ..Work::default()
                };
            }
            self.work[link].p = neg_local;
            self.solve()?;
            let mut more = false;
            for (i, ((l, s), w)) in self
                .links
                .iter()
                .zip(&self.states)
                .zip(&mut self.work)
                .enumerate()
            {
                more |= w.activate_stops(l.joint, s.joint, self.soft_limits[i].is_soft())?;
            }
            if !more {
                return Ok(());
            }
        }
    }
    fn paired_impulse(
        &mut self,
        link_a: usize,
        p_a: Vec3,
        link_b: usize,
        p_b: Vec3,
        linear: Vec3,
        angular: Vec3,
    ) -> Checked<()> {
        if link_a == link_b {
            return Err(INVALID);
        }
        let world_a = self.get(link_a)?.world;
        let world_b = self.get(link_b)?.world;
        let linear = vector(linear)?;
        let angular = vector(angular)?;
        let wrench_a = SpatialVec6 {
            linear,
            angular: angular + (vector(p_a)? - world_a.p).cross(linear),
        };
        let wrench_b = SpatialVec6 {
            linear: -linear,
            angular: -angular + (vector(p_b)? - world_b.p).cross(-linear),
        };
        let neg_a = wrench_a
            .rotate(world_a.q.conjugate())
            .checked()?
            .wide()
            .map(|x| -x);
        let neg_b = wrench_b
            .rotate(world_b.q.conjugate())
            .checked()?
            .wide()
            .map(|x| -x);
        self.ensure_ab_cache()?;
        for w in &mut self.work {
            w.p = ZERO;
            w.passive_tau = ZERO;
            w.motor_tau = ZERO;
            w.stops = [Vec3::ZERO; 3];
        }
        self.work[link_a].p = neg_a;
        self.work[link_b].p = neg_b;
        Self::solve_rhs_cached(&self.links, &self.states, &self.ab_cache, &mut self.work)?;
        let mut changed = false;
        for (i, ((l, s), w)) in self
            .links
            .iter()
            .zip(&self.states)
            .zip(&mut self.work)
            .enumerate()
        {
            changed |= w.activate_stops(l.joint, s.joint, self.soft_limits[i].is_soft())?;
        }
        if !changed {
            return Ok(());
        }
        loop {
            for (w, l) in self.work.iter_mut().zip(self.links.iter()) {
                *w = Work {
                    ia: l.inertia,
                    passive_gamma: l.armature as f64,
                    stops: w.stops,
                    ..Work::default()
                };
            }
            self.work[link_a].p = neg_a;
            self.work[link_b].p = neg_b;
            self.solve()?;
            let mut more = false;
            for (i, ((l, s), w)) in self
                .links
                .iter()
                .zip(&self.states)
                .zip(&mut self.work)
                .enumerate()
            {
                more |= w.activate_stops(l.joint, s.joint, self.soft_limits[i].is_soft())?;
            }
            if !more {
                return Ok(());
            }
        }
    }
    pub(crate) fn angular_response(&mut self, link: usize, axis: Vec3) -> Checked<f32> {
        self.impulse(link, Vec3::ZERO, Vec3::ZERO, axis)?;
        let angular = self.states[link]
            .world
            .q
            .rotate(narrow(self.work[link].a)?.angular);
        finite(angular.dot(axis))
    }
    /// Directional inverse effective mass nᵀ J M⁻¹ Jᵀ n. Mutates scratch only.
    /// This instantaneous response excludes drives and gravity and respects active joint stops.
    pub fn link_impulse_response(
        &mut self,
        link: usize,
        world_point: Vec3,
        unit_dir: Vec3,
    ) -> Checked<f32> {
        let n = vector(unit_dir)?;
        if abs_f32(n.length_squared() - 1.) > 1e-5 {
            return Err(INVALID);
        }
        self.impulse(link, world_point, n, Vec3::ZERO)?;
        let dv = self.states[link].point_velocity(world_point, narrow(self.work[link].a)?)?;
        Ok(max_zero_f32(finite(dv.dot(n))?))
    }
    /// Applies a world point impulse and an additional pure angular impulse.
    /// Updates the base and every coupled joint rate without advancing time.
    pub fn apply_external_impulse(
        &mut self,
        link: usize,
        world_point: Vec3,
        linear_impulse: Vec3,
        angular_impulse: Vec3,
    ) -> Checked<()> {
        self.impulse(link, world_point, linear_impulse, angular_impulse)?;
        self.integrate(1., false)?;
        core::mem::swap(&mut self.states, &mut self.next);
        Ok(())
    }
    /// Exact paired self-collision inverse effective mass `(J_a - J_b) M⁻¹ (J_a - J_b)ᵀ` along `unit_dir`
    /// computed in one ABA pass with `+n` on `link_a` and `-n` on `link_b`.
    pub fn paired_impulse_response(
        &mut self,
        link_a: usize,
        p_a: Vec3,
        link_b: usize,
        p_b: Vec3,
        unit_dir: Vec3,
    ) -> Checked<f32> {
        let n = vector(unit_dir)?;
        if abs_f32(n.length_squared() - 1.) > 1e-5 {
            return Err(INVALID);
        }
        self.paired_impulse(link_a, p_a, link_b, p_b, n, Vec3::ZERO)?;
        let dv_a = self.states[link_a].point_velocity(p_a, narrow(self.work[link_a].a)?)?;
        let dv_b = self.states[link_b].point_velocity(p_b, narrow(self.work[link_b].a)?)?;
        Ok(max_zero_f32(finite((dv_a - dv_b).dot(n))?))
    }
    pub(crate) fn paired_angular_response(
        &mut self,
        link_a: usize,
        link_b: usize,
        axis: Vec3,
    ) -> Checked<f32> {
        self.paired_impulse(link_a, Vec3::ZERO, link_b, Vec3::ZERO, Vec3::ZERO, axis)?;
        let w_a = self.states[link_a]
            .world
            .q
            .rotate(narrow(self.work[link_a].a)?.angular);
        let w_b = self.states[link_b]
            .world
            .q
            .rotate(narrow(self.work[link_b].a)?.angular);
        Ok(max_zero_f32(finite((w_a - w_b).dot(axis))?))
    }
    /// Applies equal-and-opposite internal impulses (`+linear_a, +angular_a` at `p_a` on `link_a`
    /// and `-linear_a, -angular_a` at `p_b` on `link_b`) in one coupled ABA pass.
    pub fn apply_paired_impulse(
        &mut self,
        link_a: usize,
        p_a: Vec3,
        link_b: usize,
        p_b: Vec3,
        linear_a: Vec3,
        angular_a: Vec3,
    ) -> Checked<()> {
        self.paired_impulse(link_a, p_a, link_b, p_b, linear_a, angular_a)?;
        self.integrate(1., false)?;
        core::mem::swap(&mut self.states, &mut self.next);
        Ok(())
    }
    /// Exact 6x6 symmetric positive-semidefinite inverse effective mass/inertia matrix
    /// `J M⁻¹ Jᵀ` at `world_point` on `link` in linear-first world coordinates
    /// `[vx, vy, vz, wx, wy, wz]` per `[px, py, pz, tx, ty, tz]`.
    pub fn link_spatial_impulse_response(
        &mut self,
        link: usize,
        world_point: Vec3,
    ) -> Checked<[[f64; 6]; 6]> {
        let world = self.get(link)?.world;
        let point = vector(world_point)?;
        let arm = vector(point - world.p)?;
        let inv_q = world.q.conjugate();
        self.ensure_ab_cache()?;
        let mut out = [[0.0f64; 6]; 6];
        for col in 0..6 {
            let (linear, angular) = if col < 3 {
                (AXES[col], Vec3::ZERO)
            } else {
                (Vec3::ZERO, AXES[col - 3])
            };
            let wrench = SpatialVec6 {
                linear,
                angular: angular + arm.cross(linear),
            };
            let neg_local = wrench.rotate(inv_q).checked()?.wide().map(|x| -x);
            for w in &mut self.work {
                w.p = ZERO;
                w.passive_tau = ZERO;
                w.motor_tau = ZERO;
            }
            self.work[link].p = neg_local;
            Self::solve_rhs_cached(&self.links, &self.states, &self.ab_cache, &mut self.work)?;
            let acc_local = self.work[link].a;
            let acc_w = SpatialVec6 {
                angular: Vec3::new(
                    acc_local[0] as f32,
                    acc_local[1] as f32,
                    acc_local[2] as f32,
                ),
                linear: Vec3::new(
                    acc_local[3] as f32,
                    acc_local[4] as f32,
                    acc_local[5] as f32,
                ),
            }
            .rotate(world.q);
            let dv = vector(acc_w.linear + acc_w.angular.cross(arm))?;
            let dw = vector(acc_w.angular)?;
            out[0][col] = dv.x as f64;
            out[1][col] = dv.y as f64;
            out[2][col] = dv.z as f64;
            out[3][col] = dw.x as f64;
            out[4][col] = dw.y as f64;
            out[5][col] = dw.z as f64;
        }
        for i in 0..6 {
            for j in (i + 1)..6 {
                let sym = 0.5 * (out[i][j] + out[j][i]);
                out[i][j] = sym;
                out[j][i] = sym;
            }
            if out[i][i] < 0.0 {
                out[i][i] = 0.0;
            }
        }
        Ok(out)
    }
    /// Exact 6x6 paired inverse effective mass/inertia matrix `(J_a - J_b) M⁻¹ (J_a - J_b)ᵀ`
    /// between `link_a` at `p_a` and `link_b` at `p_b` in linear-first world coordinates.
    pub fn paired_spatial_impulse_response(
        &mut self,
        link_a: usize,
        p_a: Vec3,
        link_b: usize,
        p_b: Vec3,
    ) -> Checked<[[f64; 6]; 6]> {
        if link_a == link_b {
            return Err(INVALID);
        }
        let world_a = self.get(link_a)?.world;
        let world_b = self.get(link_b)?.world;
        let arm_a = vector(vector(p_a)? - world_a.p)?;
        let arm_b = vector(vector(p_b)? - world_b.p)?;
        let inv_qa = world_a.q.conjugate();
        let inv_qb = world_b.q.conjugate();
        self.ensure_ab_cache()?;
        let mut out = [[0.0f64; 6]; 6];
        for col in 0..6 {
            let (linear, angular) = if col < 3 {
                (AXES[col], Vec3::ZERO)
            } else {
                (Vec3::ZERO, AXES[col - 3])
            };
            let wrench_a = SpatialVec6 {
                linear,
                angular: angular + arm_a.cross(linear),
            };
            let wrench_b = SpatialVec6 {
                linear: -linear,
                angular: -angular + arm_b.cross(-linear),
            };
            let neg_a = wrench_a.rotate(inv_qa).checked()?.wide().map(|x| -x);
            let neg_b = wrench_b.rotate(inv_qb).checked()?.wide().map(|x| -x);
            for w in &mut self.work {
                w.p = ZERO;
                w.passive_tau = ZERO;
                w.motor_tau = ZERO;
            }
            self.work[link_a].p = neg_a;
            self.work[link_b].p = neg_b;
            Self::solve_rhs_cached(&self.links, &self.states, &self.ab_cache, &mut self.work)?;
            let read_resp = |idx: usize, w_pose: Transform3, arm: Vec3| -> Checked<(Vec3, Vec3)> {
                let a = self.work[idx].a;
                let aw = SpatialVec6 {
                    angular: Vec3::new(a[0] as f32, a[1] as f32, a[2] as f32),
                    linear: Vec3::new(a[3] as f32, a[4] as f32, a[5] as f32),
                }
                .rotate(w_pose.q);
                Ok((
                    vector(aw.linear + aw.angular.cross(arm))?,
                    vector(aw.angular)?,
                ))
            };
            let (dv_a, dw_a) = read_resp(link_a, world_a, arm_a)?;
            let (dv_b, dw_b) = read_resp(link_b, world_b, arm_b)?;
            let dv = dv_a - dv_b;
            let dw = dw_a - dw_b;
            out[0][col] = dv.x as f64;
            out[1][col] = dv.y as f64;
            out[2][col] = dv.z as f64;
            out[3][col] = dw.x as f64;
            out[4][col] = dw.y as f64;
            out[5][col] = dw.z as f64;
        }
        for i in 0..6 {
            for j in (i + 1)..6 {
                let sym = 0.5 * (out[i][j] + out[j][i]);
                out[i][j] = sym;
                out[j][i] = sym;
            }
            if out[i][i] < 0.0 {
                out[i][i] = 0.0;
            }
        }
        Ok(out)
    }
}
fn about(world: Transform3, origin: Vec3) -> SpatialMat6 {
    SpatialMat6::x(Transform3 {
        p: world.p - origin,
        q: world.q,
    })
}

// Only topology and committed state participate in rollback. Scratch is overwritten
// by the first factorization and never needs to be copied between timelines.
impl Clone for ArticulationTree {
    fn clone(&self) -> Self {
        let n = self.states.len();
        let dofs = self.dof_count();
        Self {
            links: self.links.clone(),
            states: self.states.clone(),
            next: vec![State::default(); n],
            checkpoint: vec![State::default(); n],
            work: vec![Work::default(); n],
            ab_cache: vec![CachedAbLink::default(); n],
            ab_cache_valid: false,
            limit_rows: Vec::with_capacity(n * 4),
            targets: vec![None; n - 1],
            soft_limits: self.soft_limits.clone(),
            gravity_compensation: self.gravity_compensation,
            feedforward_tau: self.feedforward_tau.clone(),
            soft_twist_branch: self.soft_twist_branch.clone(),
            next_soft_twist_branch: vec![None; n],
            checkpoint_soft_twist_branch: vec![None; n],
            rnea_a: vec![ZERO; n],
            rnea_f: vec![ZERO; n],
            ik_chain: Vec::with_capacity(n),
            ik_jac: Vec::with_capacity(dofs),
            ik_delta: Vec::with_capacity(dofs),
            max_mass: self.max_mass,
            min_mass_moment: self.min_mass_moment,
            self_collision: self.self_collision,
            disabled_pairs: self.disabled_pairs.clone(),
        }
    }
    fn clone_from(&mut self, src: &Self) {
        self.links.clone_from(&src.links);
        self.states.clone_from(&src.states);
        let n = self.states.len();
        self.next.resize(n, State::default());
        self.checkpoint.resize(n, State::default());
        self.work.resize(n, Work::default());
        self.ab_cache.resize(n, CachedAbLink::default());
        self.ab_cache_valid = false;
        self.limit_rows.clear();
        self.targets.resize(n - 1, None);
        self.soft_limits.clone_from(&src.soft_limits);
        self.gravity_compensation = src.gravity_compensation;
        self.feedforward_tau.clone_from(&src.feedforward_tau);
        self.soft_twist_branch.clone_from(&src.soft_twist_branch);
        self.next_soft_twist_branch.resize(n, None);
        self.checkpoint_soft_twist_branch.resize(n, None);
        self.rnea_a.resize(n, ZERO);
        self.rnea_f.resize(n, ZERO);
        self.ik_chain.clear();
        self.ik_jac.clear();
        self.ik_delta.clear();
        self.max_mass = src.max_mass;
        self.min_mass_moment = src.min_mass_moment;
        self.self_collision = src.self_collision;
        self.disabled_pairs.clone_from(&src.disabled_pairs);
    }
}
impl ArticulationTree {
    // Copy committed tree state without sharing `Arc<Vec<Link>>`, so subsequent in-place
    // mutations (`set_targets`, `set_joint_drive`) never trigger `Arc::make_mut` heap clones.
    pub(crate) fn copy_state_uniquely_from(&mut self, src: &Self) {
        if let Some(dst_links) = Arc::get_mut(&mut self.links) {
            dst_links.clone_from(&src.links);
        } else {
            self.links = Arc::new((*src.links).clone());
        }
        self.states.clone_from(&src.states);
        let n = self.states.len();
        self.next.resize(n, State::default());
        self.checkpoint.resize(n, State::default());
        self.work.resize(n, Work::default());
        self.ab_cache.resize(n, CachedAbLink::default());
        self.ab_cache_valid = false;
        self.limit_rows.clear();
        self.targets.resize(n.saturating_sub(1), None);
        self.soft_limits.clone_from(&src.soft_limits);
        self.gravity_compensation = src.gravity_compensation;
        self.feedforward_tau.clone_from(&src.feedforward_tau);
        self.soft_twist_branch.clone_from(&src.soft_twist_branch);
        self.next_soft_twist_branch.resize(n, None);
        self.checkpoint_soft_twist_branch.resize(n, None);
        self.rnea_a.resize(n, ZERO);
        self.rnea_f.resize(n, ZERO);
        self.ik_chain.clear();
        self.ik_jac.clear();
        self.ik_delta.clear();
        self.max_mass = src.max_mass;
        self.min_mass_moment = src.min_mass_moment;
        self.self_collision = src.self_collision;
        self.disabled_pairs.clone_from(&src.disabled_pairs);
    }
    pub(crate) fn state_bytes(&self) -> usize {
        self.states.len()
            * (size_of::<State>()
                + size_of::<ArticulationSoftLimit>()
                + size_of::<Vec3>()
                + size_of::<Option<f32>>())
            + size_of::<f32>()
    }
    /// Number of frames, including the base.
    pub fn link_count(&self) -> usize {
        self.links.len()
    }
    /// Replaces all child motors in link order, excluding the base. Supply one result
    /// per child, including an empty drive for fixed joints. Any error leaves the tree intact.
    pub fn set_targets(
        &mut self,
        targets: impl IntoIterator<Item = Checked<Option<Drive>>>,
    ) -> Checked<()> {
        let mut targets = targets.into_iter();
        for (slot, link) in self.targets.iter_mut().zip(&self.links[1..]) {
            let value = targets.next().ok_or(INVALID)??;
            if value.is_some() && matches!(link.joint, Fixed) {
                return Err(INVALID);
            }
            *slot = value.map(Drive::validated).transpose()?;
        }
        if targets.next().is_some() {
            return Err(INVALID);
        }
        // Motors affect the next factorization only. Poses and velocities remain valid,
        // so detach shared topology once without refreshing any descendants.
        for (link, &target) in Arc::make_mut(&mut self.links)[1..]
            .iter_mut()
            .zip(&self.targets)
        {
            if let Some(drive) = link.joint.drive_mut() {
                *drive = target;
            }
        }
        Ok(())
    }

    /// Replaces the motor drive on child link `i` without re-projecting joint coordinates,
    /// so drive gains can be updated while a soft-limited joint is compliantly overshooting.
    pub(crate) fn set_joint_drive(&mut self, i: usize, value: Option<Drive>) -> Checked<()> {
        self.joint_state(i)?;
        if matches!(self.links[i].joint, Fixed) {
            return Err(INVALID);
        }
        let validated = value.map(Drive::validated).transpose()?;
        if let Some(drive) = Arc::make_mut(&mut self.links)[i].joint.drive_mut() {
            *drive = validated;
        }
        Ok(())
    }

    pub(crate) fn configure(
        &mut self,
        i: usize,
        change: impl FnOnce(&mut ArticulationJoint) -> Checked<()>,
    ) -> Checked<()> {
        let mut state = self.joint_state(i)?;
        let mut joint = self.links[i].joint;
        change(&mut joint)?;
        if self.soft_limits[i].is_soft() {
            joint.validate_soft(&mut state)?;
        } else {
            joint.validate(&mut state)?;
        }
        let mut link = self.links[i];
        link.joint = joint;
        self.next.copy_from_slice(&self.states);
        self.next[i].joint = state;
        for j in i..self.links.len() {
            let l = if j == i { &link } else { &self.links[j] };
            let parent = self.next[l.parent];
            self.next[j].refresh(l, parent)?;
        }
        Arc::make_mut(&mut self.links)[i] = link;
        core::mem::swap(&mut self.states, &mut self.next);
        self.soft_twist_branch[i] =
            init_soft_twist_branch(joint, self.states[i].joint.orientation, self.soft_limits[i]);
        self.ab_cache_valid = false;
        Ok(())
    }
    pub(crate) fn hash(
        &self,
        h: &mut baryx_foundation::hash::CanonicalHasher,
        exact: bool,
    ) -> Checked<()> {
        h.push_u64(self.states.len() as u64);
        for (s, l) in self.states.iter().zip(self.links.iter()) {
            h.push_vec3(s.world.p)?;
            h.push_quat(s.world.q)?;
            h.push_vec3(s.v.linear)?;
            h.push_vec3(s.v.angular)?;
            h.push_f32(s.joint.position)?;
            h.push_quat(s.joint.orientation)?;
            h.push_vec3(s.joint.velocity)?;
            if !exact {
                continue;
            }
            h.push_u64(l.parent as u64);
            h.push_u64(l.n as u64);
            h.push_vec3(l.rest.p)?;
            h.push_quat(l.rest.q)?;
            for &x in l.inertia.0.iter().flatten().chain(l.st.0.iter().flatten()) {
                h.push_f64(x)?;
            }
            h.push_vec3(l.com)?;
            h.push_vec3(l.wrench.linear)?;
            h.push_vec3(l.wrench.angular)?;
            h.push_f32(l.armature)?;
            h.push_f32(l.damping)?;
            h.push_f32(l.friction)?;
            let bounds = match l.joint {
                Fixed => {
                    h.push_u32(0);
                    None
                }
                Revolute { axis, limits, .. } => {
                    h.push_u32(1);
                    h.push_vec3(axis)?;
                    limits
                }
                Prismatic { axis, limits, .. } => {
                    h.push_u32(2);
                    h.push_vec3(axis)?;
                    limits
                }
                Spherical {
                    swing_limit,
                    twist_limit,
                    ..
                } => {
                    h.push_u32(3);
                    h.push_f32(swing_limit.unwrap_or(-1.))?;
                    twist_limit
                }
            };
            h.push_u32(bounds.is_some() as u32);
            if let Some((lo, hi)) = bounds {
                h.push_f32(lo)?;
                h.push_f32(hi)?;
            }
            let drive = l.joint.drive();
            h.push_u32(drive.is_some() as u32);
            if let Some(d) = drive {
                h.push_vec3(d.target_pos)?;
                h.push_vec3(d.target_vel)?;
                h.push_f32(d.max_force)?;
                h.push_f32(d.damping)?;
                h.push_f32(d.stiffness)?;
                h.push_u32(d.target_orientation.is_some() as u32);
                if let Some(q) = d.target_orientation {
                    h.push_quat(q)?;
                }
            }
        }
        if exact {
            h.push_f64(self.max_mass)?;
            h.push_f64(self.min_mass_moment)?;
            h.push_u32(self.self_collision as u32);
            h.push_u64(self.disabled_pairs.len() as u64);
            for &(a, b) in &self.disabled_pairs {
                h.push_u64(a as u64);
                h.push_u64(b as u64);
            }
            let has_soft = self.soft_limits.iter().any(|s| s.is_soft());
            let has_ff = self.feedforward_tau.iter().any(|&t| t != Vec3::ZERO);
            let has_twist_branch = self.soft_twist_branch.iter().any(|b| b.is_some());
            if self.gravity_compensation != 0. || has_soft || has_ff || has_twist_branch {
                h.push_u32(0x5733_534C);
                h.push_f32(self.gravity_compensation)?;
                for s in &self.soft_limits {
                    h.push_f32(s.stiffness)?;
                    h.push_f32(s.damping)?;
                }
                for &t in &self.feedforward_tau {
                    h.push_vec3(t)?;
                }
                if has_twist_branch {
                    h.push_u32(0x5457_4252);
                    for &b in &self.soft_twist_branch {
                        h.push_u32(b.is_some() as u32);
                        if let Some(ang) = b {
                            h.push_f32(ang)?;
                        }
                    }
                }
            }
        }
        Ok(())
    }
}

fn cross_vec3_f64(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

fn cross_motion_6(v: Six, m: Six) -> Six {
    let va = [v[0], v[1], v[2]];
    let vl = [v[3], v[4], v[5]];
    let ma = [m[0], m[1], m[2]];
    let ml = [m[3], m[4], m[5]];
    let ang = cross_vec3_f64(va, ma);
    let lin1 = cross_vec3_f64(va, ml);
    let lin2 = cross_vec3_f64(vl, ma);
    [
        ang[0],
        ang[1],
        ang[2],
        lin1[0] + lin2[0],
        lin1[1] + lin2[1],
        lin1[2] + lin2[2],
    ]
}

fn cross_force_6(v: Six, f: Six) -> Six {
    let va = [v[0], v[1], v[2]];
    let vl = [v[3], v[4], v[5]];
    let fa = [f[0], f[1], f[2]];
    let fl = [f[3], f[4], f[5]];
    let a1 = cross_vec3_f64(va, fa);
    let a2 = cross_vec3_f64(vl, fl);
    let lin = cross_vec3_f64(va, fl);
    [
        a1[0] + a2[0],
        a1[1] + a2[1],
        a1[2] + a2[2],
        lin[0],
        lin[1],
        lin[2],
    ]
}

impl ArticulationTree {
    /// Total number of generalized degrees of freedom across all links (including 6 for a floating base).
    pub fn dof_count(&self) -> usize {
        self.links.iter().map(|l| l.n).sum()
    }

    /// Returns `(offset, dof_count)` for `link` inside a full-tree generalized slice of length [`Self::dof_count`].
    pub fn link_dof_range(&self, link: usize) -> Checked<(usize, usize)> {
        if link >= self.links.len() {
            return Err(PhysicsError::InvalidHandle);
        }
        let offset = self.links[..link].iter().map(|l| l.n).sum();
        Ok((offset, self.links[link].n))
    }

    /// Returns the parent index of `link`, or `None` for root link `0`.
    pub fn link_parent(&self, link: usize) -> Checked<Option<usize>> {
        if link >= self.links.len() {
            return Err(PhysicsError::InvalidHandle);
        }
        Ok((link > 0).then_some(self.links[link].parent))
    }

    /// Returns the soft-limit parameters for a child link (`ArticulationSoftLimit::HARD` by default).
    pub fn joint_soft_limit(&self, link: usize) -> Checked<ArticulationSoftLimit> {
        if link == 0 {
            return Err(INVALID);
        }
        self.soft_limits
            .get(link)
            .copied()
            .ok_or(PhysicsError::InvalidHandle)
    }

    /// Configures optional compliant soft-limit spring-damper parameters on a child link.
    ///
    /// Pass [`ArticulationSoftLimit::HARD`] (`stiffness = 0.0`) to restore hard stops; any
    /// compliant overshoot on `link` is projected cleanly back inside hard limits and FK refreshed.
    pub fn set_joint_soft_limit(
        &mut self,
        link: usize,
        soft_limit: ArticulationSoftLimit,
    ) -> Checked<()> {
        if link == 0 {
            return Err(INVALID);
        }
        let cur = *self.links.get(link).ok_or(PhysicsError::InvalidHandle)?;
        let soft_limit = soft_limit.validated()?;
        if matches!(cur.joint, Fixed) && soft_limit.is_soft() {
            return Err(INVALID);
        }
        if soft_limit.is_soft() {
            let prev = self.soft_twist_branch[link];
            self.soft_limits[link] = soft_limit;
            self.soft_twist_branch[link] = prev.or_else(|| {
                init_soft_twist_branch(cur.joint, self.states[link].joint.orientation, soft_limit)
            });
            return Ok(());
        }
        let mut state = self.states[link].joint;
        match cur.joint {
            Fixed => (),
            Revolute {
                limits: Some((lo, hi)),
                ..
            }
            | Prismatic {
                limits: Some((lo, hi)),
                ..
            } => {
                if lo == hi {
                    state.position = lo;
                    state.velocity = Vec3::ZERO;
                } else if state.position < lo {
                    state.position = lo;
                    if state.velocity.x < 0. {
                        state.velocity.x = 0.;
                    }
                } else if state.position > hi {
                    state.position = hi;
                    if state.velocity.x > 0. {
                        state.velocity.x = 0.;
                    }
                }
            }
            Spherical {
                swing_limit,
                twist_limit,
                ..
            } => {
                let prev_twist = self.soft_twist_branch[link];
                cur.joint.limit_ball_pose(&mut state, prev_twist, true)?;
                if swing_limit == Some(0.) {
                    state.velocity = Vec3::X * state.velocity.x;
                }
                if twist_limit.is_some_and(|(a, b)| a == b)
                    && let Some(axis) = safe_twist_axis(state.orientation)
                {
                    state.velocity -= axis * state.velocity.dot(axis);
                }
            }
            _ => (),
        }
        if state != self.states[link].joint {
            self.next.copy_from_slice(&self.states);
            self.next[link].joint = state;
            for j in link..self.links.len() {
                let l = &self.links[j];
                let parent = self.next[l.parent];
                self.next[j].refresh(l, parent)?;
            }
            core::mem::swap(&mut self.states, &mut self.next);
            self.ab_cache_valid = false;
        }
        self.soft_limits[link] = soft_limit;
        self.soft_twist_branch[link] = None;
        Ok(())
    }

    /// Returns the active RNEA gravity-compensation fraction in `0.0..=1.0`.
    pub fn gravity_compensation(&self) -> f32 {
        self.gravity_compensation
    }

    /// Sets the RNEA inverse-dynamics gravity-compensation fraction in `0.0..=1.0` applied on
    /// every substep to child joints (`0.0` = disabled, `1.0` = exact gravity cancellation).
    pub fn set_gravity_compensation(&mut self, factor: f32) -> Checked<()> {
        let factor = finite(factor)?;
        if !(0.0..=1.0).contains(&factor) {
            return Err(INVALID);
        }
        self.gravity_compensation = factor;
        Ok(())
    }

    /// Returns the persistent generalized feedforward torque/force vector on a child link.
    pub fn joint_feedforward_torque(&self, link: usize) -> Checked<Vec3> {
        if link == 0 {
            return Err(INVALID);
        }
        self.feedforward_tau
            .get(link)
            .copied()
            .ok_or(PhysicsError::InvalidHandle)
    }

    /// Sets a persistent generalized feedforward torque/force on a child link (1-DOF joints use `.x`).
    pub fn set_joint_feedforward_torque(&mut self, link: usize, torque: Vec3) -> Checked<()> {
        if link == 0 {
            return Err(INVALID);
        }
        let cur = self.links.get(link).ok_or(PhysicsError::InvalidHandle)?;
        let torque = vector(torque)?;
        match cur.joint {
            Fixed => {
                if torque != Vec3::ZERO {
                    return Err(INVALID);
                }
            }
            Revolute { .. } | Prismatic { .. } => {
                if torque.y != 0. || torque.z != 0. {
                    return Err(INVALID);
                }
            }
            Spherical { .. } => (),
        }
        self.feedforward_tau[link] = torque;
        Ok(())
    }

    /// Directly updates a child joint's generalized coordinates and velocities and refreshes FK.
    pub fn set_joint_state(&mut self, link: usize, mut state: JointState) -> Checked<()> {
        if link == 0 {
            return Err(INVALID);
        }
        let mut joint = self
            .links
            .get(link)
            .ok_or(PhysicsError::InvalidHandle)?
            .joint;
        if self.soft_limits[link].is_soft() {
            joint.validate_soft(&mut state)?;
        } else {
            joint.validate(&mut state)?;
        }
        self.next.copy_from_slice(&self.states);
        self.next[link].joint = state;
        for j in link..self.links.len() {
            let l = &self.links[j];
            let parent = self.next[l.parent];
            self.next[j].refresh(l, parent)?;
        }
        core::mem::swap(&mut self.states, &mut self.next);
        self.soft_twist_branch[link] = init_soft_twist_branch(
            joint,
            self.states[link].joint.orientation,
            self.soft_limits[link],
        );
        self.ab_cache_valid = false;
        Ok(())
    }

    /// Updates the root base pose and world-space twist and refreshes all descendant link kinematics.
    pub fn set_base_state(
        &mut self,
        world: Transform3,
        world_velocity: SpatialVec6,
    ) -> Checked<()> {
        let world = pose(world)?;
        let world_velocity = world_velocity.checked()?;
        if self.links[0].n == 0
            && (world_velocity.linear != Vec3::ZERO || world_velocity.angular != Vec3::ZERO)
        {
            return Err(INVALID);
        }
        self.next.copy_from_slice(&self.states);
        self.next[0].world = world;
        self.next[0].v = world_velocity.rotate(world.q.conjugate()).checked()?;
        for j in 1..self.links.len() {
            let l = &self.links[j];
            let parent = self.next[l.parent];
            self.next[j].refresh(l, parent)?;
        }
        core::mem::swap(&mut self.states, &mut self.next);
        self.ab_cache_valid = false;
        Ok(())
    }

    /// Exact Recursive Newton-Euler Algorithm (RNEA) inverse dynamics in internal `f64` precision.
    ///
    /// Computes `out_tau = M(q) * qdd + C(q, qdot) * qdot + g(q)` (including joint rotor `armature`
    /// on the diagonal of `M(q)`). `out_tau` must have length [`Self::dof_count`]. Zero heap
    /// allocations in steady state.
    pub fn compute_inverse_dynamics(
        &mut self,
        gravity: Vec3,
        qdd: Option<&[f32]>,
        out_tau: &mut [f32],
    ) -> Checked<()> {
        self.rnea_solve(gravity, qdd, true, out_tau)
    }

    /// Computes the generalized gravitational torque/force vector `g(q)` needed to hold the
    /// current configuration stationary against `gravity` (`qdot = 0`, `qdd = 0`).
    ///
    /// `out_tau` must have length [`Self::dof_count`]. Zero heap allocations in steady state.
    pub fn compute_generalized_gravity_force(
        &mut self,
        gravity: Vec3,
        out_tau: &mut [f32],
    ) -> Checked<()> {
        self.rnea_solve(gravity, None, false, out_tau)
    }

    /// Computes the generalized Coriolis and centrifugal velocity-product vector `C(q, qdot) * qdot`
    /// at the current configuration and velocities (`gravity = 0`, `qdd = 0`).
    ///
    /// `out_tau` must have length [`Self::dof_count`]. Zero heap allocations in steady state.
    pub fn compute_coriolis_and_centrifugal_force(&mut self, out_tau: &mut [f32]) -> Checked<()> {
        self.rnea_solve(Vec3::ZERO, None, true, out_tau)
    }

    fn rnea_solve(
        &mut self,
        gravity: Vec3,
        qdd: Option<&[f32]>,
        include_velocity: bool,
        out_tau: &mut [f32],
    ) -> Checked<()> {
        let gravity = vector(gravity)?;
        let total_dofs = self.dof_count();
        if out_tau.len() != total_dofs {
            return Err(INVALID);
        }
        if let Some(acc) = qdd {
            if acc.len() != total_dofs {
                return Err(INVALID);
            }
            for &x in acc {
                finite(x)?;
            }
        }
        let mut dof_offset = 0usize;
        for (i, (&link, &s)) in self.links.iter().zip(&self.states).enumerate() {
            let mut qdd_i = ZERO;
            if let Some(acc) = qdd {
                for r in 0..link.n {
                    qdd_i[r] = acc[dof_offset + r] as f64;
                }
            }
            let mut a_i = if i == 0 {
                if link.n == 6 { qdd_i } else { ZERO }
            } else {
                let mut a = s.x.mul(self.rnea_a[link.parent]);
                add_scaled(&mut a, link.st.transpose_mul(qdd_i), 1.);
                if include_velocity {
                    let v_i = s.v.wide();
                    let vj = s.joint_motion(&link)?.wide();
                    add_scaled(&mut a, cross_motion_6(v_i, vj), 1.);
                }
                a
            };
            if !a_i.iter().all(|x| x.is_finite()) {
                return Err(PhysicsError::NonFinite);
            }
            self.rnea_a[i] = a_i;

            let mut f_i = link.inertia.mul(a_i);
            if include_velocity {
                let v_i = s.v.wide();
                let iv = link.inertia.mul(v_i);
                add_scaled(&mut f_i, cross_force_6(v_i, iv), 1.);
            }
            if gravity != Vec3::ZERO {
                let g_local = SpatialVec6 {
                    angular: Vec3::ZERO,
                    linear: s.world.q.conjugate().rotate(gravity),
                };
                add_scaled(&mut f_i, link.inertia.mul(g_local.wide()), -1.);
            }
            if !f_i.iter().all(|x| x.is_finite()) {
                return Err(PhysicsError::NonFinite);
            }
            self.rnea_f[i] = f_i;
            a_i = ZERO;
            let _ = a_i;
            dof_offset += link.n;
        }
        for i in (0..self.links.len()).rev() {
            let link = &self.links[i];
            dof_offset -= link.n;
            let f_i = self.rnea_f[i];
            for r in 0..link.n {
                let mut tau = dot(link.st.0[r], f_i);
                if i > 0
                    && let Some(acc) = qdd
                {
                    tau += link.armature as f64 * acc[dof_offset + r] as f64;
                }
                out_tau[dof_offset + r] = finite(tau as f32)?;
            }
            if i > 0 {
                add_scaled(
                    &mut self.rnea_f[link.parent],
                    self.states[i].x.transpose_mul(f_i),
                    1.,
                );
            }
        }
        Ok(())
    }

    /// Deterministic Damped Least-Squares (Levenberg-Marquardt) multibody IK solver.
    ///
    /// Computes joint coordinate deltas pulling `target.local_point` on `target.link` toward
    /// `target.target_position` (and optionally `target.target_orientation`) while respecting
    /// all joint limits. If `out_deltas` is `Some`, it must have length [`Self::dof_count`] and
    /// receives the net generalized displacement per DOF. Zero heap allocations in steady state.
    pub fn solve_ik_target(
        &mut self,
        target: IkTarget3d,
        settings: IkSettings3d,
        out_deltas: Option<&mut [f32]>,
    ) -> Checked<IkResult3d> {
        let target = target.validated(self.links.len())?;
        let settings = settings.validated()?;
        let total_dofs = self.dof_count();
        if let Some(out) = out_deltas.as_deref()
            && out.len() != total_dofs
        {
            return Err(INVALID);
        }

        // Trace the kinematic branch from target.link to root in parent-first order.
        self.ik_chain.clear();
        let mut cursor = target.link;
        loop {
            self.ik_chain.push(cursor);
            if cursor == 0 {
                break;
            }
            cursor = self.links[cursor].parent;
        }
        self.ik_chain.reverse();

        self.next.copy_from_slice(&self.states);
        // Project constrained IK joints strictly inside hard limits and refresh FK before
        // checking initial convergence so an out-of-limit soft-limit overshoot never reports
        // `converged = true` without projecting back into limits.
        let mut projected_any = false;
        for &idx in &self.ik_chain {
            if idx == 0 {
                continue;
            }
            let link = &self.links[idx];
            match link.joint {
                Fixed => (),
                Revolute {
                    limits: Some((lo, hi)),
                    ..
                }
                | Prismatic {
                    limits: Some((lo, hi)),
                    ..
                } => {
                    let clamped = finite(clamp_f32(self.next[idx].joint.position, lo, hi))?;
                    if clamped != self.next[idx].joint.position {
                        self.next[idx].joint.position = clamped;
                        projected_any = true;
                    }
                }
                Spherical { .. } => {
                    let before = self.next[idx].joint.orientation;
                    let previous = self.soft_twist_branch[idx]
                        .or_else(|| safe_twist_axis(before).map(|_| swing_twist_parts(before).1));
                    link.joint
                        .limit_ball_pose(&mut self.next[idx].joint, previous, false)?;
                    if self.next[idx].joint.orientation != before {
                        projected_any = true;
                    }
                }
                _ => (),
            }
            if projected_any {
                let parent = self.next[link.parent];
                self.next[idx].refresh(link, parent)?;
            }
        }
        let has_ori = target.target_orientation.is_some() && target.orientation_weight > 0.;
        let dim = if has_ori { 6 } else { 3 };
        let w_p = target.position_weight as f64;
        let w_r = target.orientation_weight as f64;
        let lam2 = settings.damping as f64 * settings.damping as f64;
        let mut result = IkResult3d::default();
        let mut escape_probe = 0usize;

        for iter in 0..settings.max_iterations {
            let eff_world = self.next[target.link].world;
            let p_eff = eff_world.transform_point(target.local_point);
            let e_p = target.target_position - p_eff;
            let e_r = if let Some(goal_q) = target.target_orientation {
                log(goal_q * eff_world.q.conjugate())
            } else {
                Vec3::ZERO
            };
            let pos_err = finite(e_p.length())?;
            let ori_err = if has_ori { finite(e_r.length())? } else { 0. };
            result.position_error = pos_err;
            result.orientation_error = ori_err;
            if (target.position_weight == 0. || pos_err <= settings.position_tolerance)
                && (!has_ori || ori_err <= settings.orientation_tolerance)
            {
                result.converged = true;
                break;
            }
            result.iterations = iter + 1;

            // Assemble weighted geometric Jacobian columns along `ik_chain`.
            self.ik_jac.clear();
            for &idx in &self.ik_chain {
                let link = &self.links[idx];
                if idx == 0 {
                    if link.n == 6 && settings.allow_floating_base {
                        let q0 = self.next[0].world.q;
                        let r = p_eff - self.next[0].world.p;
                        for axis in AXES {
                            let w = q0.rotate(axis);
                            let jl = w.cross(r);
                            self.ik_jac.push([
                                w_p * jl.x as f64,
                                w_p * jl.y as f64,
                                w_p * jl.z as f64,
                                w_r * w.x as f64,
                                w_r * w.y as f64,
                                w_r * w.z as f64,
                            ]);
                        }
                        for axis in AXES {
                            let u = q0.rotate(axis);
                            self.ik_jac.push([
                                w_p * u.x as f64,
                                w_p * u.y as f64,
                                w_p * u.z as f64,
                                0.,
                                0.,
                                0.,
                            ]);
                        }
                    }
                    continue;
                }
                let t_k = self.next[idx].world;
                let r = p_eff - t_k.p;
                match link.joint {
                    Fixed => (),
                    Revolute { axis, .. } => {
                        let w = t_k.q.rotate(axis);
                        let jl = w.cross(r);
                        self.ik_jac.push([
                            w_p * jl.x as f64,
                            w_p * jl.y as f64,
                            w_p * jl.z as f64,
                            w_r * w.x as f64,
                            w_r * w.y as f64,
                            w_r * w.z as f64,
                        ]);
                    }
                    Prismatic { axis, .. } => {
                        let u = t_k.q.rotate(axis);
                        self.ik_jac.push([
                            w_p * u.x as f64,
                            w_p * u.y as f64,
                            w_p * u.z as f64,
                            0.,
                            0.,
                            0.,
                        ]);
                    }
                    Spherical { .. } => {
                        for axis in AXES {
                            let w = t_k.q.rotate(axis);
                            let jl = w.cross(r);
                            self.ik_jac.push([
                                w_p * jl.x as f64,
                                w_p * jl.y as f64,
                                w_p * jl.z as f64,
                                w_r * w.x as f64,
                                w_r * w.y as f64,
                                w_r * w.z as f64,
                            ]);
                        }
                    }
                }
            }
            if self.ik_jac.is_empty() {
                break;
            }

            // Solve (J J^T + lambda^2 I) y = e, then dq = J^T y.
            let mut a = SpatialMat6::default();
            for (r, row) in a.0.iter_mut().enumerate().take(dim) {
                row[r] = lam2;
            }
            for col in &self.ik_jac {
                for r in 0..dim {
                    let cr = col[r];
                    for c in 0..dim {
                        a.0[r][c] += cr * col[c];
                    }
                }
            }
            let rhs = [
                w_p * e_p.x as f64,
                w_p * e_p.y as f64,
                w_p * e_p.z as f64,
                if has_ori { w_r * e_r.x as f64 } else { 0. },
                if has_ori { w_r * e_r.y as f64 } else { 0. },
                if has_ori { w_r * e_r.z as f64 } else { 0. },
            ];
            let y = a.inverse(dim)?.mul(rhs);
            self.ik_delta.clear();
            let mut max_abs = 0.0f64;
            for col in &self.ik_jac {
                let dq = dot(*col, y);
                max_abs = max_f64(max_abs, abs_f64(dq));
                self.ik_delta.push(dq);
            }

            // Deterministic collinear singularity escape: skip when position is unweighted,
            // and probe available `+` and `-` directions across DOFs that have limit headroom.
            if max_abs <= 1e-10 {
                if target.position_weight > 0. && pos_err > settings.position_tolerance {
                    let kick = min_f64(0.05, settings.max_step as f64);
                    let total_probes = self.ik_jac.len() * 2;
                    let mut escaped = false;
                    while escape_probe < total_probes {
                        let target_col = escape_probe / 2;
                        let sign = if escape_probe.is_multiple_of(2) {
                            1.0
                        } else {
                            -1.0
                        };
                        escape_probe += 1;
                        let mut col_cursor = 0usize;
                        let mut candidate_step = None;
                        for &idx in &self.ik_chain {
                            let link = &self.links[idx];
                            if idx == 0 {
                                if link.n == 6 && settings.allow_floating_base {
                                    if target_col < col_cursor + 6 {
                                        candidate_step = Some(sign * kick);
                                        break;
                                    }
                                    col_cursor += 6;
                                }
                                continue;
                            }
                            match link.joint {
                                Fixed => (),
                                Revolute { limits, .. } | Prismatic { limits, .. } => {
                                    if target_col == col_cursor {
                                        let q = self.next[idx].joint.position as f64;
                                        let room = match limits {
                                            None => kick,
                                            Some((lo, hi)) => {
                                                if sign > 0. {
                                                    hi as f64 - q
                                                } else {
                                                    q - lo as f64
                                                }
                                            }
                                        };
                                        if room > 1e-5 {
                                            candidate_step = Some(sign * min_f64(kick, room));
                                        }
                                        break;
                                    }
                                    col_cursor += 1;
                                }
                                Spherical { .. } => {
                                    if target_col < col_cursor + 3 {
                                        let axis = AXES[target_col - col_cursor];
                                        let before = self.next[idx].joint.orientation;
                                        let mut cand = self.next[idx].joint;
                                        cand.orientation =
                                            rotation(before * exp(axis * (sign * kick) as f32)?)?;
                                        let prev = safe_twist_axis(before)
                                            .map(|_| swing_twist_parts(before).1);
                                        link.joint.limit_ball_pose(&mut cand, prev, false)?;
                                        if log(before.inv_mul(cand.orientation)).length() > 1e-5 {
                                            candidate_step = Some(sign * kick);
                                        }
                                        break;
                                    }
                                    col_cursor += 3;
                                }
                            }
                        }
                        if let Some(step) = candidate_step {
                            self.ik_delta.fill(0.0);
                            self.ik_delta[target_col] = step;
                            max_abs = abs_f64(step);
                            escaped = true;
                            break;
                        }
                    }
                    if !escaped {
                        break;
                    }
                } else {
                    break;
                }
            }
            let scale = if max_abs > settings.max_step as f64 {
                settings.max_step as f64 / max_abs
            } else {
                1.0
            };

            // Apply generalized deltas and clamp strictly to joint limits.
            let mut col_cursor = 0usize;
            for &idx in &self.ik_chain {
                let link = &self.links[idx];
                if idx == 0 {
                    if link.n == 6 && settings.allow_floating_base {
                        let d_ang = Vec3::new(
                            (self.ik_delta[col_cursor] * scale) as f32,
                            (self.ik_delta[col_cursor + 1] * scale) as f32,
                            (self.ik_delta[col_cursor + 2] * scale) as f32,
                        );
                        let d_lin = Vec3::new(
                            (self.ik_delta[col_cursor + 3] * scale) as f32,
                            (self.ik_delta[col_cursor + 4] * scale) as f32,
                            (self.ik_delta[col_cursor + 5] * scale) as f32,
                        );
                        col_cursor += 6;
                        let q0 = self.next[0].world.q;
                        self.next[0].world.p = vector(self.next[0].world.p + q0.rotate(d_lin))?;
                        self.next[0].world.q = rotation(q0 * exp(d_ang)?)?;
                    }
                    continue;
                }
                match link.joint {
                    Fixed => (),
                    Revolute { limits, .. } | Prismatic { limits, .. } => {
                        let dq = (self.ik_delta[col_cursor] * scale) as f32;
                        col_cursor += 1;
                        let mut q = finite(self.next[idx].joint.position + dq)?;
                        if let Some((lo, hi)) = limits {
                            q = finite(clamp_f32(q, lo, hi))?;
                        }
                        self.next[idx].joint.position = q;
                    }
                    Spherical { .. } => {
                        let dq = Vec3::new(
                            (self.ik_delta[col_cursor] * scale) as f32,
                            (self.ik_delta[col_cursor + 1] * scale) as f32,
                            (self.ik_delta[col_cursor + 2] * scale) as f32,
                        );
                        col_cursor += 3;
                        let previous = safe_twist_axis(self.next[idx].joint.orientation)
                            .map(|_| swing_twist_parts(self.next[idx].joint.orientation).1);
                        self.next[idx].joint.orientation =
                            rotation(self.next[idx].joint.orientation * exp(dq)?)?;
                        link.joint
                            .limit_ball_pose(&mut self.next[idx].joint, previous, false)?;
                    }
                }
                let parent = self.next[link.parent];
                self.next[idx].refresh(link, parent)?;
            }
        }

        // Compute final post-iteration error.
        let eff_world = self.next[target.link].world;
        let p_eff = eff_world.transform_point(target.local_point);
        let pos_err = finite((target.target_position - p_eff).length())?;
        let ori_err = if let Some(goal_q) = target.target_orientation
            && has_ori
        {
            finite(log(goal_q * eff_world.q.conjugate()).length())?
        } else {
            0.
        };
        result.position_error = pos_err;
        result.orientation_error = ori_err;
        result.converged = (target.position_weight == 0. || pos_err <= settings.position_tolerance)
            && (!has_ori || ori_err <= settings.orientation_tolerance);

        if let Some(out) = out_deltas {
            let mut offset = 0usize;
            for (i, link) in self.links.iter().enumerate() {
                if i == 0 {
                    if link.n == 6 {
                        let d_ang = log(self.states[0].world.q.inv_mul(self.next[0].world.q));
                        let d_lin = self.states[0]
                            .world
                            .q
                            .inv_rotate(self.next[0].world.p - self.states[0].world.p);
                        out[0] = finite(d_ang.x)?;
                        out[1] = finite(d_ang.y)?;
                        out[2] = finite(d_ang.z)?;
                        out[3] = finite(d_lin.x)?;
                        out[4] = finite(d_lin.y)?;
                        out[5] = finite(d_lin.z)?;
                    }
                    offset += link.n;
                    continue;
                }
                match link.joint {
                    Fixed => (),
                    Revolute { .. } | Prismatic { .. } => {
                        out[offset] =
                            finite(self.next[i].joint.position - self.states[i].joint.position)?;
                    }
                    Spherical { .. } => {
                        let d_ang = log(self.states[i]
                            .joint
                            .orientation
                            .inv_mul(self.next[i].joint.orientation));
                        out[offset] = finite(d_ang.x)?;
                        out[offset + 1] = finite(d_ang.y)?;
                        out[offset + 2] = finite(d_ang.z)?;
                    }
                }
                offset += link.n;
            }
        }

        if settings.apply_to_tree {
            for j in 1..self.links.len() {
                let l = &self.links[j];
                let parent = self.next[l.parent];
                self.next[j].refresh(l, parent)?;
            }
            core::mem::swap(&mut self.states, &mut self.next);
            for &idx in &self.ik_chain {
                if idx > 0 {
                    self.soft_twist_branch[idx] = init_soft_twist_branch(
                        self.links[idx].joint,
                        self.states[idx].joint.orientation,
                        self.soft_limits[idx],
                    );
                }
            }
            self.ab_cache_valid = false;
        }
        Ok(result)
    }

    /// Total mechanical energy (kinetic + gravitational potential) of the tree in Joules (`f64`).
    pub fn total_mechanical_energy(&self, gravity: Vec3) -> Checked<f64> {
        let gravity = vector(gravity)?;
        let g64 = [gravity.x as f64, gravity.y as f64, gravity.z as f64];
        let mut energy = 0.0f64;
        for (i, (link, s)) in self.links.iter().zip(&self.states).enumerate() {
            let m = link.inertia.0[3][3];
            if m == 0. {
                continue;
            }
            let v = s.v.wide();
            energy += 0.5 * dot(v, link.inertia.mul(v));
            if i > 0 && link.armature > 0. {
                let qd = s.joint.velocity;
                let qd_sq = (qd.x as f64) * (qd.x as f64)
                    + (qd.y as f64) * (qd.y as f64)
                    + (qd.z as f64) * (qd.z as f64);
                energy += 0.5 * link.armature as f64 * qd_sq;
            }
            let com_w = s.world.transform_point(link.com);
            let h_dot = com_w.x as f64 * g64[0] + com_w.y as f64 * g64[1] + com_w.z as f64 * g64[2];
            energy -= m * h_dot;
        }
        if !energy.is_finite() {
            return Err(PhysicsError::NonFinite);
        }
        Ok(energy)
    }

    /// Total spatial momentum `(angular about origin, linear)` of the tree in world coordinates.
    pub fn total_spatial_momentum(&self, origin: Vec3) -> Checked<SpatialVec6> {
        let origin = vector(origin)?;
        let mut total = ZERO;
        for (link, s) in self.links.iter().zip(&self.states) {
            if link.inertia.0[3][3] == 0. {
                continue;
            }
            let mv = link.inertia.mul(s.v.wide());
            let x = about(s.world, origin);
            add_scaled(&mut total, x.transpose_mul(mv), 1.);
        }
        narrow(total)
    }
}

#[cfg(test)]
mod wave3_articulation_tests {
    use super::*;

    fn three_link_arm(limits: Option<(f32, f32)>) -> ArticulationTree {
        let mut tree = ArticulationTree::new(Base::Fixed, Transform3::IDENTITY).unwrap();
        let body = LinkBody::from_diagonal(1.5, Vec3::new(0.5, 0.0, 0.0), Vec3::splat(0.15));
        for i in 0..3 {
            let parent = i;
            let rest = Transform3 {
                p: if i == 0 {
                    Vec3::ZERO
                } else {
                    Vec3::new(1.0, 0.0, 0.0)
                },
                q: Quat::IDENTITY,
            };
            tree.add_link(
                parent,
                rest,
                body,
                ArticulationJoint::Revolute {
                    axis: Vec3::Z,
                    limits,
                    drive: None,
                },
                JointState::default(),
            )
            .unwrap();
        }
        tree
    }

    #[test]
    fn rnea_gravity_and_inverse_dynamics_match_analytical_and_aba() {
        let g = Vec3::new(0.0, -9.81, 0.0);
        let mut tree = three_link_arm(None);
        assert_eq!(tree.dof_count(), 3);
        let mut tau_g = [0.0f32; 3];
        tree.compute_generalized_gravity_force(g, &mut tau_g)
            .unwrap();
        // Analytical cantilever static moments for 3 links of m=1.5, L=1.0, com=0.5:
        // tau3 = 1.5 * 9.81 * 0.5 = 7.3575
        // tau2 = 1.5 * 9.81 * (0.5 + 1.5) = 29.43
        // tau1 = 1.5 * 9.81 * (0.5 + 1.5 + 2.5) = 66.2175
        assert!(abs_f32(tau_g[2] - 7.3575) < 1e-4, "{tau_g:?}");
        assert!(abs_f32(tau_g[1] - 29.43) < 1e-4, "{tau_g:?}");
        assert!(abs_f32(tau_g[0] - 66.2175) < 1e-4, "{tau_g:?}");

        // Move to non-zero poses and velocities and check RNEA == g + C and RNEA/ABA roundtrip.
        tree.set_joint_state(
            1,
            JointState {
                position: 0.4,
                velocity: Vec3::X * 1.2,
                ..Default::default()
            },
        )
        .unwrap();
        tree.set_joint_state(
            2,
            JointState {
                position: -0.7,
                velocity: Vec3::X * -0.9,
                ..Default::default()
            },
        )
        .unwrap();
        tree.set_joint_state(
            3,
            JointState {
                position: 0.3,
                velocity: Vec3::X * 1.7,
                ..Default::default()
            },
        )
        .unwrap();
        tree.set_joint_dynamics(
            1,
            ArticulationJointDynamics {
                armature: 0.25,
                damping: 0.0,
                friction: 0.0,
            },
        )
        .unwrap();

        let mut g_vec = [0.0f32; 3];
        let mut c_vec = [0.0f32; 3];
        let mut id0 = [0.0f32; 3];
        tree.compute_generalized_gravity_force(g, &mut g_vec)
            .unwrap();
        tree.compute_coriolis_and_centrifugal_force(&mut c_vec)
            .unwrap();
        tree.compute_inverse_dynamics(g, None, &mut id0).unwrap();
        for i in 0..3 {
            assert!(
                abs_f32(id0[i] - (g_vec[i] + c_vec[i])) < 1e-4,
                "idx {i}: id0={} g={} c={}",
                id0[i],
                g_vec[i],
                c_vec[i]
            );
        }

        // Exact RNEA -> ABA roundtrip: apply tau = RNEA(qdd_target), verify ABA recovers qdd_target.
        let qdd_target = [1.5f32, -2.25, 3.1];
        let mut tau_req = [0.0f32; 3];
        tree.compute_inverse_dynamics(g, Some(&qdd_target), &mut tau_req)
            .unwrap();
        for (i, &tau) in tau_req.iter().enumerate() {
            tree.set_joint_feedforward_torque(i + 1, Vec3::X * tau)
                .unwrap();
        }
        tree.prepare(1.0 / 60.0, g, false).unwrap();
        tree.solve().unwrap();
        for (i, &expected) in qdd_target.iter().enumerate() {
            let actual = tree.work[i + 1].qdd[0] as f32;
            assert!(
                abs_f32(actual - expected) < 1e-4,
                "joint {}: aba qdd={actual} expected={expected}",
                i + 1
            );
        }
    }

    #[test]
    fn gravity_compensation_holds_three_link_arm_horizontal_120_ticks() {
        let g = Vec3::new(0.0, -9.81, 0.0);
        let mut tree = three_link_arm(None);
        tree.set_gravity_compensation(1.0).unwrap();
        let initial_tip = tree
            .link_world_pose(3)
            .unwrap()
            .transform_point(Vec3::new(1.0, 0.0, 0.0));
        for _ in 0..120 {
            tree.substep(1.0 / 60.0, g).unwrap();
        }
        let final_tip = tree
            .link_world_pose(3)
            .unwrap()
            .transform_point(Vec3::new(1.0, 0.0, 0.0));
        let sag = (final_tip - initial_tip).length();
        assert!(sag < 1e-4, "arm tip sag {sag} m exceeded 1e-4 m");
    }

    #[test]
    fn free_floating_tree_conserves_momentum_and_energy() {
        let root_body = LinkBody::from_diagonal(5.0, Vec3::ZERO, Vec3::new(0.8, 1.0, 0.9));
        let mut tree =
            ArticulationTree::new(Base::Floating(root_body), Transform3::IDENTITY).unwrap();
        let arm_body = LinkBody::from_diagonal(1.2, Vec3::new(0.4, 0.0, 0.0), Vec3::splat(0.12));
        let l1 = tree
            .add_link(
                0,
                Transform3 {
                    p: Vec3::new(0.3, 0.1, 0.0),
                    q: Quat::IDENTITY,
                },
                arm_body,
                ArticulationJoint::Spherical {
                    swing_limit: None,
                    twist_limit: None,
                    drive: None,
                },
                JointState {
                    velocity: Vec3::new(0.8, -0.5, 0.6),
                    ..Default::default()
                },
            )
            .unwrap();
        tree.add_link(
            l1,
            Transform3 {
                p: Vec3::new(0.8, 0.0, 0.0),
                q: Quat::IDENTITY,
            },
            arm_body,
            ArticulationJoint::Revolute {
                axis: Vec3::Z,
                limits: None,
                drive: None,
            },
            JointState {
                position: 0.35,
                velocity: Vec3::X * -1.1,
                ..Default::default()
            },
        )
        .unwrap();
        tree.set_base_state(
            Transform3::IDENTITY,
            SpatialVec6 {
                angular: Vec3::new(0.4, -0.6, 0.3),
                linear: Vec3::new(0.5, -0.2, 0.3),
            },
        )
        .unwrap();

        let p0 = tree.total_spatial_momentum(Vec3::ZERO).unwrap();
        let e0 = tree.total_mechanical_energy(Vec3::ZERO).unwrap();
        assert!(e0 > 0.1);
        let dt = 1.0 / 240.0;
        for _ in 0..240 {
            tree.substep(dt, Vec3::ZERO).unwrap();
        }
        let p1 = tree.total_spatial_momentum(Vec3::ZERO).unwrap();
        let e1 = tree.total_mechanical_energy(Vec3::ZERO).unwrap();
        let ang_drift = (p1.angular - p0.angular).length() / max_f32(p0.angular.length(), 1e-6);
        let lin_drift = (p1.linear - p0.linear).length() / max_f32(p0.linear.length(), 1e-6);
        let energy_drift = abs_f64(e1 - e0) / e0;
        assert!(ang_drift < 1e-3, "angular momentum drift {ang_drift}");
        assert!(lin_drift < 1e-4, "linear momentum drift {lin_drift}");
        assert!(
            energy_drift < 0.01,
            "mechanical energy drift {energy_drift}"
        );
    }

    #[test]
    fn multibody_ik_converges_three_link_arm_within_limits() {
        let mut tree = three_link_arm(Some((-1.4, 1.4)));
        let target_pos = Vec3::new(1.6, 1.35, 0.0);
        let mut deltas = [0.0f32; 3];
        let res = tree
            .solve_ik_target(
                IkTarget3d::position(3, Vec3::new(1.0, 0.0, 0.0), target_pos),
                IkSettings3d {
                    damping: 0.05,
                    max_iterations: 64,
                    max_step: 0.4,
                    position_tolerance: 1e-4,
                    orientation_tolerance: 1e-3,
                    allow_floating_base: false,
                    apply_to_tree: true,
                },
                Some(&mut deltas),
            )
            .unwrap();
        assert!(res.converged, "IK did not converge: {res:?}");
        assert!(res.position_error < 1e-3, "IK err {}", res.position_error);
        for i in 1..=3 {
            let q = tree.joint_state(i).unwrap().position;
            assert!(
                (-1.4001..=1.4001).contains(&q),
                "joint {i} out of limits: {q}"
            );
            assert!(abs_f32(q - deltas[i - 1]) < 1e-5);
        }
        let tip = tree
            .link_world_pose(3)
            .unwrap()
            .transform_point(Vec3::new(1.0, 0.0, 0.0));
        assert!((tip - target_pos).length() < 1e-3);
    }

    #[test]
    fn soft_limits_decelerate_smoothly_without_velocity_spike() {
        let build = |soft: ArticulationSoftLimit| {
            let mut tree = ArticulationTree::new(Base::Fixed, Transform3::IDENTITY).unwrap();
            let body = LinkBody::from_diagonal(1.0, Vec3::new(0.5, 0.0, 0.0), Vec3::splat(0.1));
            tree.add_link(
                0,
                Transform3::IDENTITY,
                body,
                ArticulationJoint::Revolute {
                    axis: Vec3::Z,
                    limits: Some((-0.5, 0.5)),
                    drive: None,
                },
                JointState {
                    position: 0.4,
                    velocity: Vec3::X * 6.0,
                    ..Default::default()
                },
            )
            .unwrap();
            tree.set_joint_soft_limit(1, soft).unwrap();
            tree
        };
        let mut hard = build(ArticulationSoftLimit::HARD);
        let mut soft = build(ArticulationSoftLimit::new(250.0, 20.0));
        let dt = 1.0 / 120.0;
        let mut max_dv_hard = 0.0f32;
        let mut max_dv_soft = 0.0f32;
        let mut prev_h = hard.joint_state(1).unwrap().velocity.x;
        let mut prev_s = soft.joint_state(1).unwrap().velocity.x;
        let mut max_soft_q = 0.0f32;
        for _ in 0..120 {
            hard.substep(dt, Vec3::ZERO).unwrap();
            soft.substep(dt, Vec3::ZERO).unwrap();
            let vh = hard.joint_state(1).unwrap().velocity.x;
            let vs = soft.joint_state(1).unwrap().velocity.x;
            max_dv_hard = max_f32(max_dv_hard, abs_f32(vh - prev_h));
            max_dv_soft = max_f32(max_dv_soft, abs_f32(vs - prev_s));
            prev_h = vh;
            prev_s = vs;
            max_soft_q = max_f32(max_soft_q, soft.joint_state(1).unwrap().position);
        }
        // Soft limit briefly overshoots compliantly and rebounds cleanly with far smaller single-tick dv spike.
        assert!(
            max_soft_q > 0.501,
            "expected compliant overshoot, got {max_soft_q}"
        );
        assert!(
            max_dv_soft < max_dv_hard * 0.5,
            "soft max dv {max_dv_soft} should be well below hard max dv {max_dv_hard}"
        );
        let final_q = soft.joint_state(1).unwrap().position;
        assert!(final_q <= 0.52, "soft limit failed to rebound: {final_q}");
    }

    #[test]
    fn spherical_soft_twist_pi_crossing_continuity_and_exact_unnormalized_gradient() {
        // 1. Crossing +pi on twist_limit = [-0.1, 3.14] stays continuous and bounded in energy.
        let mut tree = ArticulationTree::new(Base::Fixed, Transform3::IDENTITY).unwrap();
        let body = LinkBody::from_diagonal(1.0, Vec3::ZERO, Vec3::splat(0.2));
        tree.add_link(
            0,
            Transform3::IDENTITY,
            body,
            ArticulationJoint::Spherical {
                swing_limit: Some(0.0),
                twist_limit: Some((-0.1, PI - 0.0015)),
                drive: None,
            },
            JointState {
                orientation: Quat::from_axis_angle(Vec3::X, 3.05),
                velocity: Vec3::new(4.0, 0.0, 0.0),
                ..Default::default()
            },
        )
        .unwrap();
        tree.set_joint_soft_limit(1, ArticulationSoftLimit::new(200.0, 8.0))
            .unwrap();
        let e0 = tree.total_mechanical_energy(Vec3::ZERO).unwrap();
        let mut crossed_pi = false;
        let mut prev_branch = tree.soft_twist_branch[1].unwrap();
        let dt = 1.0 / 120.0;
        for _ in 0..180 {
            tree.substep(dt, Vec3::ZERO).unwrap();
            let branch = tree.soft_twist_branch[1].unwrap();
            assert!(
                abs_f32(branch - prev_branch) < 0.15,
                "discontinuous twist branch jump: prev={prev_branch} now={branch}"
            );
            prev_branch = branch;
            if branch > PI {
                crossed_pi = true;
            }
            let ke = tree.total_mechanical_energy(Vec3::ZERO).unwrap();
            assert!(
                ke <= e0 + 0.05,
                "energy spiked across +-pi crossing: ke={ke} e0={e0} branch={branch}"
            );
        }
        assert!(crossed_pi, "expected twist to compliantly overshoot +pi");
        let final_branch = tree.soft_twist_branch[1].unwrap();
        assert!(
            (-0.15..=PI).contains(&final_branch),
            "expected twist to rebound into legal range [-0.1, pi], got {final_branch}"
        );

        // 2. Exact unnormalized twist gradient at 120 deg swing has magnitude 1/cos(60 deg) = 2.0.
        let swing_120 = Quat::from_axis_angle(Vec3::Y, 2.0 * PI / 3.0);
        let twist_06 = Quat::from_axis_angle(Vec3::X, 0.6);
        let q = (swing_120 * twist_06).normalize().canonical_hemisphere();
        let grad = safe_twist_gradient(q).unwrap();
        let grad_norm = sqrt_f64(grad[0] * grad[0] + grad[1] * grad[1] + grad[2] * grad[2]);
        assert!(
            abs_f64(grad_norm - 2.0) < 1e-4,
            "expected twist gradient norm 2.0 at 120 deg swing, got {grad_norm}"
        );

        // Verify torque applied by Work::soft_limit scales with unnormalized gradient (2x unit axis).
        let mut w = Work::default();
        let joint = ArticulationJoint::Spherical {
            swing_limit: None,
            twist_limit: Some((-0.5, 0.5)),
            drive: None,
        };
        let state = JointState {
            orientation: q,
            velocity: Vec3::ZERO,
            ..Default::default()
        };
        w.soft_limit(
            joint,
            state,
            dt,
            ArticulationSoftLimit::new(100.0, 0.0),
            Some(0.6),
        );
        let tau_norm = sqrt_f64(
            w.passive_tau[0] * w.passive_tau[0]
                + w.passive_tau[1] * w.passive_tau[1]
                + w.passive_tau[2] * w.passive_tau[2],
        );
        // k * (0.6 - 0.5) * |grad| = 100 * 0.1 * 2.0 = 20.0 N m
        assert!(
            abs_f64(tau_norm - 20.0) < 0.05,
            "expected ~20 N m restoring torque at 120 deg swing, got {tau_norm}"
        );
    }

    #[test]
    fn soft_limit_predictive_first_crossing_is_passive_for_undamped_boundary_start() {
        let mut tree = ArticulationTree::new(Base::Fixed, Transform3::IDENTITY).unwrap();
        let body = LinkBody::from_diagonal(1.0, Vec3::ZERO, Vec3::splat(0.1));
        tree.add_link(
            0,
            Transform3::IDENTITY,
            body,
            ArticulationJoint::Prismatic {
                axis: Vec3::X,
                limits: Some((-0.5, 0.5)),
                drive: None,
            },
            JointState {
                position: 0.5,
                velocity: Vec3::new(1.0, 0.0, 0.0),
                ..Default::default()
            },
        )
        .unwrap();
        let k = 400.0f32;
        tree.set_joint_soft_limit(1, ArticulationSoftLimit::new(k, 0.0))
            .unwrap();
        let dt = 1.0 / 60.0;
        let e0 = 0.5 * 1.0 * 1.0_f64;
        tree.substep(dt, Vec3::ZERO).unwrap();
        let js = tree.joint_state(1).unwrap();
        assert!(
            js.velocity.x < 1.0 - 1e-3,
            "expected immediate implicit deceleration on first crossing step, got v={}",
            js.velocity.x
        );
        let overshoot = max_f64(0.0, js.position as f64 - 0.5);
        let e1 = 0.5 * (js.velocity.x as f64).powi(2) + 0.5 * (k as f64) * overshoot * overshoot;
        assert!(
            e1 <= e0 + 1e-6,
            "undamped boundary crossing gained energy: e0={e0} e1={e1}"
        );
    }

    #[test]
    fn soft_limit_lifecycle_drive_update_hard_clamp_locked_axes_sleep_and_binary_roundtrip() {
        use crate::{DigestMode, World3d};

        let mut tree = ArticulationTree::new(Base::Fixed, Transform3::IDENTITY).unwrap();
        let body = LinkBody::from_diagonal(1.0, Vec3::new(0.5, 0.0, 0.0), Vec3::splat(0.15));
        // Link 1: soft-limited revolute
        tree.add_link(
            0,
            Transform3::IDENTITY,
            body,
            ArticulationJoint::Revolute {
                axis: Vec3::Z,
                limits: Some((-0.5, 0.5)),
                drive: None,
            },
            JointState::default(),
        )
        .unwrap();
        // Link 2: soft-limited spherical with locked swing=0 and twist in [-0.1, 3.14]
        tree.add_link(
            1,
            Transform3 {
                p: Vec3::new(1.0, 0.0, 0.0),
                q: Quat::IDENTITY,
            },
            body,
            ArticulationJoint::Spherical {
                swing_limit: Some(0.0),
                twist_limit: Some((-0.1, PI - 0.0015)),
                drive: None,
            },
            JointState {
                orientation: Quat::from_axis_angle(Vec3::X, 3.05),
                velocity: Vec3::new(3.5, 0.0, 0.0),
                ..Default::default()
            },
        )
        .unwrap();
        // Link 3: locked revolute (lo == hi) with soft limit enabled
        tree.add_link(
            2,
            Transform3 {
                p: Vec3::new(1.0, 0.0, 0.0),
                q: Quat::IDENTITY,
            },
            body,
            ArticulationJoint::Revolute {
                axis: Vec3::Z,
                limits: Some((0.2, 0.2)),
                drive: None,
            },
            JointState {
                position: 0.2,
                ..Default::default()
            },
        )
        .unwrap();

        tree.set_joint_soft_limit(1, ArticulationSoftLimit::new(120.0, 10.0))
            .unwrap();
        tree.set_joint_soft_limit(2, ArticulationSoftLimit::new(150.0, 8.0))
            .unwrap();
        tree.set_joint_soft_limit(3, ArticulationSoftLimit::new(100.0, 5.0))
            .unwrap();
        tree.set_gravity_compensation(0.75).unwrap();
        tree.set_joint_feedforward_torque(1, Vec3::X * 2.5).unwrap();

        // Locked axes must still be enforced in `set_joint_state` even when soft limits are active.
        assert_eq!(
            tree.set_joint_state(
                3,
                JointState {
                    position: 0.4,
                    ..Default::default()
                }
            ),
            Err(PhysicsError::InvalidParameter)
        );
        // Non-locked overshoot is allowed on link 1.
        tree.set_joint_state(
            1,
            JointState {
                position: 0.72,
                velocity: Vec3::ZERO,
                ..Default::default()
            },
        )
        .unwrap();
        // `can_sleep` must return false whenever any soft-limited link is overshooting.
        let mut sleep_tree = tree.clone();
        sleep_tree
            .set_joint_feedforward_torque(1, Vec3::ZERO)
            .unwrap();
        sleep_tree.zero_velocities();
        assert!(!sleep_tree.can_sleep(1e-2, 1e-2));

        // Step link 2 across +pi so `soft_twist_branch[2] > pi`.
        for _ in 0..8 {
            tree.substep(1.0 / 120.0, Vec3::ZERO).unwrap();
        }
        assert!(tree.soft_twist_branch[2].unwrap() > PI);
        assert!(tree.state_bytes() > tree.link_count() * size_of::<State>());

        // Binary persistence with active soft-limit overshoot, gravity comp, feedforward, and twist branch.
        let mut world = World3d::new();
        let aid = world.create_articulation(tree).unwrap();
        let link1 = world.articulation_link(aid, 1).unwrap();
        let link2 = world.articulation_link(aid, 2).unwrap();

        // Updating drive gains while link 1 is overshooting must succeed without clamping.
        let pos_before = world.articulation_joint_state(link1).unwrap().position;
        assert!(pos_before > 0.55);
        world
            .set_articulation_joint_drive(
                link1,
                Some(Drive {
                    stiffness: 20.0,
                    damping: 2.0,
                    max_force: 50.0,
                    ..Default::default()
                }),
            )
            .unwrap();
        assert_eq!(
            world.articulation_joint_state(link1).unwrap().position,
            pos_before
        );

        let digest_before = world.state_digest(DigestMode::ExactInternal).unwrap();
        let mut bytes = Vec::new();
        world.encode_binary_state(&mut bytes).unwrap();
        let mut decoded = World3d::new();
        decoded.decode_binary_state(&bytes).unwrap();
        assert_eq!(
            decoded.state_digest(DigestMode::ExactInternal).unwrap(),
            digest_before
        );
        let mut reencoded = Vec::new();
        decoded.encode_binary_state(&mut reencoded).unwrap();
        assert_eq!(bytes, reencoded);
        assert_eq!(
            decoded.articulation_gravity_compensation(aid).unwrap(),
            0.75
        );
        assert_eq!(
            decoded
                .articulation_joint_feedforward_torque(link1)
                .unwrap(),
            Vec3::X * 2.5
        );
        assert_eq!(
            decoded.articulation_joint_soft_limit(link1).unwrap(),
            ArticulationSoftLimit::new(120.0, 10.0)
        );
        for _ in 0..10 {
            world.step(1.0 / 120.0).unwrap();
            decoded.step(1.0 / 120.0).unwrap();
        }
        assert_eq!(
            world.state_digest(DigestMode::ExactInternal).unwrap(),
            decoded.state_digest(DigestMode::ExactInternal).unwrap()
        );

        // Restoring HARD limits clamps overshooting 1-DOF and spherical twist cleanly back inside limits.
        decoded
            .set_articulation_joint_soft_limit(link1, ArticulationSoftLimit::HARD)
            .unwrap();
        assert!(decoded.articulation_joint_state(link1).unwrap().position <= 0.5001);
        decoded
            .set_articulation_joint_soft_limit(link2, ArticulationSoftLimit::HARD)
            .unwrap();
        let (_, tw2) =
            swing_twist_parts(decoded.articulation_joint_state(link2).unwrap().orientation);
        assert!(
            (-0.1001..=3.1401).contains(&tw2),
            "spherical twist not clamped on HARD transition: {tw2}"
        );
    }

    #[test]
    fn multibody_ik_projects_initial_overshoot_and_escapes_asymmetric_collinear_singularity() {
        // 1. Out-of-limit soft-limited joint already at target must project inside limits before
        //    checking convergence (never returning converged=true with out-of-limit coordinates).
        let mut tree = three_link_arm(Some((-0.5, 0.5)));
        tree.set_joint_soft_limit(1, ArticulationSoftLimit::new(100.0, 5.0))
            .unwrap();
        tree.set_joint_state(
            1,
            JointState {
                position: 1.2,
                ..Default::default()
            },
        )
        .unwrap();
        let overshoot_tip = tree
            .link_world_pose(3)
            .unwrap()
            .transform_point(Vec3::new(1.0, 0.0, 0.0));
        let res = tree
            .solve_ik_target(
                IkTarget3d::position(3, Vec3::new(1.0, 0.0, 0.0), overshoot_tip),
                IkSettings3d {
                    apply_to_tree: true,
                    ..IkSettings3d::default()
                },
                None,
            )
            .unwrap();
        assert!(
            tree.joint_state(1).unwrap().position <= 0.5001,
            "IK left joint 1 out of limits: {}",
            tree.joint_state(1).unwrap().position
        );
        let projected_tip = tree
            .link_world_pose(3)
            .unwrap()
            .transform_point(Vec3::new(1.0, 0.0, 0.0));
        if res.converged {
            assert!((projected_tip - overshoot_tip).length() <= 1e-4);
        }

        // 2. Codex's asymmetric collinear 2-link arm: q1 in [-pi, 0], q2 in [0, pi], target (1, 0, 0).
        let mut arm = ArticulationTree::new(Base::Fixed, Transform3::IDENTITY).unwrap();
        let body = LinkBody::from_diagonal(1.0, Vec3::new(0.5, 0.0, 0.0), Vec3::splat(0.1));
        arm.add_link(
            0,
            Transform3::IDENTITY,
            body,
            ArticulationJoint::Revolute {
                axis: Vec3::Z,
                limits: Some((-PI, 0.0)),
                drive: None,
            },
            JointState::default(),
        )
        .unwrap();
        arm.add_link(
            1,
            Transform3 {
                p: Vec3::new(1.0, 0.0, 0.0),
                q: Quat::IDENTITY,
            },
            body,
            ArticulationJoint::Revolute {
                axis: Vec3::Z,
                limits: Some((0.0, PI)),
                drive: None,
            },
            JointState::default(),
        )
        .unwrap();
        let ik = arm
            .solve_ik_target(
                IkTarget3d::position(2, Vec3::new(1.0, 0.0, 0.0), Vec3::new(1.0, 0.0, 0.0)),
                IkSettings3d {
                    damping: 0.05,
                    max_iterations: 64,
                    max_step: 0.4,
                    position_tolerance: 1e-4,
                    orientation_tolerance: 1e-3,
                    allow_floating_base: false,
                    apply_to_tree: true,
                },
                None,
            )
            .unwrap();
        assert!(ik.converged, "asymmetric collinear arm failed IK: {ik:?}");
        assert!(ik.position_error < 1e-3, "pos_err={}", ik.position_error);
        let q1 = arm.joint_state(1).unwrap().position;
        let q2 = arm.joint_state(2).unwrap().position;
        assert!((-PI - 1e-4..=1e-4).contains(&q1), "q1={q1}");
        assert!((-1e-4..=PI + 1e-4).contains(&q2), "q2={q2}");

        // 3. Orientation-only target (position_weight == 0.0) must skip collinearity kick.
        let mut ori_arm = ArticulationTree::new(Base::Fixed, Transform3::IDENTITY).unwrap();
        ori_arm
            .add_link(
                0,
                Transform3::IDENTITY,
                body,
                ArticulationJoint::Revolute {
                    axis: Vec3::Z,
                    limits: Some((-PI, PI)),
                    drive: None,
                },
                JointState::default(),
            )
            .unwrap();
        let mut ori_target = IkTarget3d::pose(
            1,
            Vec3::new(1.0, 0.0, 0.0),
            Vec3::new(-1.0, 0.0, 0.0), // collinear far position, ignored because position_weight=0
            Quat::IDENTITY,
        );
        ori_target.position_weight = 0.0;
        let ori_res = ori_arm
            .solve_ik_target(ori_target, IkSettings3d::default(), None)
            .unwrap();
        assert!(ori_res.converged);
        assert_eq!(ori_arm.joint_state(1).unwrap().position, 0.0);
    }
}
