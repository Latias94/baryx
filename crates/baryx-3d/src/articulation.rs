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

/// Mass properties in the principal frame.
#[derive(Clone, Copy, Debug)]
pub struct LinkBody {
    /// Positive mass in kg.
    pub mass: f32,
    /// Offset from joint to center of mass in meters.
    pub com: Vec3,
    /// Positive principal moments at the center of mass in kg m².
    pub inertia: Vec3,
}
impl LinkBody {
    fn matrix(self) -> Checked<SpatialMat6> {
        let m = finite(self.mass)?;
        let i = vector(self.inertia)?;
        if m <= 0. || i.x <= 0. || i.y <= 0. || i.z <= 0. {
            return Err(INVALID);
        }
        let x = SpatialMat6::x(Transform3 {
            p: vector(self.com)?,
            q: Quat::IDENTITY,
        });
        let mut center = SpatialMat6::default();
        for (j, v) in [i.x, i.y, i.z, m, m, m].into_iter().enumerate() {
            center.0[j][j] = v as f64;
        }
        let mut result = SpatialMat6::default();
        result.accumulate(&x, &center);
        Ok(result)
    }
}

/// Backward-Euler PD parameters. Scalar joints use x. Ball joints use
/// rotation vectors and angular rates in the zero-pose joint frame.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Drive {
    /// Spring coefficient.
    pub stiffness: f32,
    /// Viscous coefficient.
    pub damping: f32,
    /// Desired displacement or rotation vector.
    pub target_pos: Vec3,
    /// Desired velocity.
    pub target_vel: Vec3,
    /// Force or torque magnitude cap, in N or N m.
    pub max_force: f32,
}

impl Drive {
    fn validated(mut self) -> Checked<Self> {
        self.stiffness = finite(self.stiffness)?;
        self.damping = finite(self.damping)?;
        self.max_force = finite(self.max_force)?;
        if self.stiffness < 0. || self.damping < 0. || self.max_force < 0. {
            return Err(INVALID);
        }
        self.target_pos = vector(self.target_pos)?;
        self.target_vel = vector(self.target_vel)?;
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
fn twist_axis(q: Quat) -> Vec3 {
    let axis = Vec3::new(
        q.w * q.w + q.x * q.x,
        q.x * q.y - q.w * q.z,
        q.w * q.y + q.x * q.z,
    )
    .normalize_or_zero();
    if axis == Vec3::ZERO { Vec3::X } else { axis }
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
                if let Some(angle) = swing_limit {
                    *angle = finite(*angle)?;
                    if !(0.0..=PI).contains(angle) {
                        return Err(INVALID);
                    }
                }
                let lock_swing = *swing_limit == Some(0.);
                let lock_twist = twist_limit.is_some_and(|(a, b)| a == b);
                self.limit_ball(state, None)?;
                if lock_swing {
                    state.velocity = Vec3::X * state.velocity.x;
                }
                if lock_twist {
                    let axis = twist_axis(state.orientation);
                    state.velocity -= axis * state.velocity.dot(axis);
                }
            }
        }
        Ok(())
    }
    fn limit_ball(self, state: &mut JointState, previous: Option<f32>) -> Checked<()> {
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
        let twist = q.twist_angle(Vec3::X);
        let swing = log(q * Quat::from_axis_angle(Vec3::X, -twist));
        let tilt = swing.length();
        let mut twist = twist;
        if let Some(start) = previous {
            if twist - start > PI {
                twist -= 2. * PI;
            } else if twist - start < -PI {
                twist += 2. * PI;
            }
        }
        let t = twist_limit.map_or(twist, |(a, b)| clamp_f32(twist, a, b));
        let s = min_f32(tilt, swing_limit.unwrap_or(PI));
        if s < tilt || twist != t {
            let mut w = state.velocity;
            if s < tilt {
                let outward = q.inv_rotate(swing.normalize_or_zero());
                w -= outward * max_zero_f32(w.dot(outward));
            }
            let axis = twist_axis(q);
            if (twist - t) * axis.dot(w) > 0. {
                w -= axis * axis.dot(w);
            }
            state.orientation =
                rotation(exp(swing.normalize_or_zero() * s)? * Quat::from_axis_angle(Vec3::X, t))?;
            state.velocity = vector(w)?;
        }
        Ok(())
    }
    fn advance(self, state: &mut JointState, h: f32) -> Checked<()> {
        match self {
            Fixed => (),
            Revolute { limits, .. } | Prismatic { limits, .. } => {
                let q = finite(state.position + h * state.velocity.x)?;
                state.position = q;
                if let Some((lo, hi)) = limits {
                    // The tree projects all coupled rates after advancing the poses.
                    state.position = finite(clamp_f32(q, lo, hi))?;
                }
            }
            Spherical { .. } => {
                let previous = state.orientation.twist_angle(Vec3::X);
                state.orientation = rotation(state.orientation * exp(state.velocity * h)?)?;
                self.limit_ball(state, Some(previous))?;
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
}
#[derive(Clone, Copy, Default)]
pub(crate) struct State {
    pub(crate) joint: JointState,
    pub(crate) world: Transform3,
    pub(crate) x: SpatialMat6,
    pub(crate) v: SpatialVec6,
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
struct Work {
    ia: SpatialMat6,
    p: Six,
    c: Six,
    ut: SpatialMat6,
    inv: SpatialMat6,
    u: Six,
    a: Six,
    qdd: Six,
    tau: Six,
    gamma: f64,
    stops: [Vec3; 3],
}
impl Work {
    // tau(q+h v',v') = tau0 - h (b + h k) qdd.
    fn motor(&mut self, joint: ArticulationJoint, q: JointState, h: f32) -> Checked<()> {
        let Some(d) = joint.drive() else {
            return Ok(());
        };
        let (error, target) = if let Spherical { twist_limit, .. } = joint {
            let goal = exp(d.target_pos)?;
            let error = if let Some((lo, hi)) = twist_limit
                && hi - lo < 2. * PI
            {
                let from = q.orientation.twist_angle(Vec3::X);
                let to = goal.twist_angle(Vec3::X);
                let delta = clamp_f32(to, lo, hi) - from;
                // Follow the admissible interval across a wide cone. Compare
                // swings at equal twist, then add the unwrapped child-X turn.
                let aligned = goal * Quat::from_axis_angle(Vec3::X, from - to);
                let swing = log(q.orientation.inv_mul(aligned));
                let axis = twist_axis(q.orientation);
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
            self.tau[i] = (error.dot(axis) as f64 - rate * h as f64) * d.stiffness as f64
                + (target.dot(axis) as f64 - rate) * d.damping as f64;
        }
        self.gamma = h as f64 * (d.damping as f64 + h as f64 * d.stiffness as f64);
        Ok(())
    }
    fn factor(&mut self, link: &Link) -> Checked<()> {
        let mut d = SpatialMat6::default();
        self.u = self.tau;
        for i in 0..link.n {
            let s = link.st.0[i];
            self.ut.0[i] = self.ia.mul(s);
            self.u[i] -= dot(s, self.p);
            for j in 0..link.n {
                d.0[i][j] = dot(self.ut.0[i], link.st.0[j]);
            }
            d.0[i][i] += self.gamma;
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
    fn activate_stops(&mut self, joint: ArticulationJoint, q: JointState) -> Checked<bool> {
        let old = self.stops;
        let (range, position, axis) = match joint {
            Fixed => return Ok(false),
            Revolute { limits, .. } | Prismatic { limits, .. } => (limits, q.position, Vec3::X),
            Spherical {
                swing_limit,
                twist_limit,
                ..
            } => {
                let twist = q.orientation.twist_angle(Vec3::X);
                if let Some(limit) = swing_limit {
                    if limit == 0. {
                        self.stops[1] = Vec3::Y;
                        self.stops[2] = Vec3::Z;
                    } else if limit < PI {
                        let swing = log(q.orientation * Quat::from_axis_angle(Vec3::X, -twist));
                        let outward = q.orientation.inv_rotate(swing.normalize_or_zero());
                        if swing.length() >= limit - 1e-6
                            && q.velocity.dot(outward) >= 0.
                            && narrow(self.qdd)?.angular.dot(outward) > 0.
                        {
                            self.stops[1] = outward;
                        }
                    }
                }
                (twist_limit, twist, twist_axis(q.orientation))
            }
        };
        if let Some((lo, hi)) = range {
            let v = q.velocity.dot(axis);
            let dv = narrow(self.qdd)?.angular.dot(axis);
            if lo == hi
                || (position <= lo && v <= 0. && dv < 0.)
                || (position >= hi && v >= 0. && dv > 0.)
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
// the four per-link state and work buffers needed by the next clone_from.
#[derive(Default)]
pub(crate) struct EmptyLinks(Arc<Vec<Link>>);

/// Dense, parent-before-child tree. State and scratch capacity grow only on insertion.
/// Mutations build a candidate state and commit only after successful validation.
pub struct ArticulationTree {
    pub(crate) links: Arc<Vec<Link>>,
    pub(crate) states: Vec<State>,
    next: Vec<State>,
    work: Vec<Work>,
    targets: Vec<Option<Drive>>,
    checkpoint: Vec<State>,
    pub(crate) max_mass: f64,
    pub(crate) min_mass_moment: f64,
}
impl ArticulationTree {
    // Reinitialize per-step buffers only after all wire records have been checked.
    pub(crate) fn reset_binary_scratch(&mut self) {
        self.next.clone_from(&self.states);
        self.checkpoint.clone_from(&self.states);
        self.work.resize_with(self.states.len(), Work::default);
        self.targets
            .resize(self.states.len().saturating_sub(1), None);
    }
    pub(crate) fn release_checkpoint_links(&mut self, empty: &EmptyLinks) {
        self.links.clone_from(&empty.0);
    }
    /// Creates a tree at rest. The base always has index zero.
    pub fn new(base: Base, world: Transform3) -> Checked<Self> {
        let mut root = Link::default();
        if let Base::Floating(body) = base {
            root.inertia = body.matrix()?;
            root.inertia.inverse(6)?;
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
        Ok(Self {
            links: Arc::new(vec![root]),
            states: vec![state],
            next: vec![state],
            work: vec![Work::default()],
            targets: Vec::new(),
            checkpoint: vec![state],
            max_mass: 0.,
            min_mass_moment: f64::MAX,
        })
    }
    /// Appends a child. Rest maps the joint's zero frame into parent coordinates.
    pub fn add_link(
        &mut self,
        parent: usize,
        rest: Transform3,
        body: LinkBody,
        mut joint: ArticulationJoint,
        mut initial: JointState,
    ) -> Checked<usize> {
        let parent_state = *self.get(parent)?;
        joint.validate(&mut initial)?;
        let mut link = Link {
            parent,
            rest: pose(rest)?,
            joint,
            inertia: body.matrix()?,
            com: vector(body.com)?,
            ..Link::default()
        };
        match joint {
            Fixed => (),
            Revolute { axis, .. } | Prismatic { axis, .. } => {
                link.n = 1;
                let angular = matches!(joint, Revolute { .. });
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
        let mut state = State {
            joint: initial,
            ..State::default()
        };
        state.refresh(&link, parent_state)?;
        let i = self.links.len();
        Arc::make_mut(&mut self.links).push(link);
        self.states.push(state);
        self.next.push(state);
        self.work.push(Work::default());
        self.targets.push(None);
        self.checkpoint.push(state);
        let m = body.mass as f64;
        let j = body.inertia;
        self.max_mass = max_f64(self.max_mass, m);
        self.min_mass_moment = min_f64(
            self.min_mass_moment,
            m * min_f32(j.x, min_f32(j.y, j.z)) as f64,
        );
        Ok(i)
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

    // Pass 1 uses the kinematics cached on insertion or the preceding commit.
    // Also collect the target momentum about the old root, including external loads.
    fn prepare(&mut self, h: f32, gravity: Vec3, project: bool) -> Checked<Six> {
        let mut momentum = ZERO;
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
            if project {
                w.tau = self.work[i].tau;
                w.gamma = self.work[i].gamma;
            } else {
                w.motor(link.joint, s.joint, h)?;
            }
            self.work[i] = w;
        }
        Ok(momentum)
    }
    // Grow the active set monotonically. A spherical motor has a single
    // magnitude cap, so all three lanes enter the active set together.
    fn project_drives(&mut self) -> bool {
        let mut changed = false;
        for (link, w) in self.links.iter().zip(&mut self.work) {
            let Some(d) = link.joint.drive() else {
                continue;
            };
            if w.gamma == 0. {
                continue;
            }
            let mut effort = w.tau;
            add_scaled(&mut effort, w.qdd, -w.gamma);
            let cap = d.max_force as f64;
            if dot(effort, effort) > cap * cap {
                // Scale before the portable square root, even for a one-newton cap.
                let peak = effort.iter().fold(0., |a, x| max_f64(a, abs_f64(*x)));
                let unit = effort.map(|x| x / peak);
                let norm = sqrt_f32(dot(unit, unit) as f32) as f64;
                w.tau = unit.map(|x| x * cap / norm);
                w.gamma = 0.;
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
        for _ in 0..count {
            if let Err(e) = self.advance(h / count as f32, gravity) {
                core::mem::swap(&mut self.states, &mut self.checkpoint);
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
    pub(crate) fn end_contacts(&mut self, h: f32, target: Six) -> Checked<()> {
        for w in &mut self.work {
            w.qdd = ZERO;
        }
        self.finish(h, target)
    }
    fn finish(&mut self, h: f32, target: Six) -> Checked<()> {
        self.integrate(h, true)?;
        self.resolve_limits()?;
        if self.links[0].n == 6 {
            self.translate_com(target, h)?;
            self.balance(target)?;
        }
        core::mem::swap(&mut self.states, &mut self.next);
        Ok(())
    }
    // Project a closing rate with the ABA response to a unit joint impulse.
    // Each subsequent projection preserves the stops already resolved. Use
    // the inertia at the clamped pose, without the implicit motor damping.
    fn resolve_limits(&mut self) -> Checked<()> {
        let mut changed = false;
        loop {
            let mut hit = None;
            for (i, link) in self.links.iter().enumerate().skip(1) {
                let (Revolute {
                    limits: Some((lo, hi)),
                    ..
                }
                | Prismatic {
                    limits: Some((lo, hi)),
                    ..
                }) = link.joint
                else {
                    continue;
                };
                let q = self.next[i].joint;
                if (q.position <= lo && q.velocity.x < 0.)
                    || (q.position >= hi && q.velocity.x > 0.)
                {
                    hit = Some((i, q.velocity.x));
                    break;
                }
            }
            let Some((index, speed)) = hit else { break };
            for (w, link) in self.work.iter_mut().zip(self.links.iter()) {
                let stops = if changed { w.stops } else { [Vec3::ZERO; 3] };
                *w = Work {
                    ia: link.inertia,
                    stops,
                    ..Default::default()
                };
            }
            self.work[index].tau[0] = 1.;
            Self::solve_at(&self.links, &self.next, &mut self.work)?;
            let k = self.work[index].qdd[0];
            if k <= 0. || !k.is_finite() {
                return Err(INVALID);
            }
            let impulse = -f64::from(speed) / k;
            let mut root = self.next[0].v.wide();
            add_scaled(&mut root, self.work[0].qdd, impulse);
            self.next[0].v = narrow(root)?;
            for (s, w) in self.next.iter_mut().zip(&self.work).skip(1) {
                let dv = narrow(w.qdd.map(|x| x * impulse))?.angular;
                s.joint.velocity = vector(s.joint.velocity + dv)?;
            }
            self.next[index].joint.velocity.x = 0.;
            self.work[index].stops[0] = Vec3::X;
            changed = true;
        }
        if changed {
            for (i, link) in self.links.iter().enumerate().skip(1) {
                let parent = self.next[link.parent].v;
                self.next[i].refresh_velocity(link, parent)?;
            }
        }
        Ok(())
    }
    fn integrate(&mut self, scale: f32, advance: bool) -> Checked<()> {
        self.next.copy_from_slice(&self.states);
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
                link.joint.advance(&mut s.joint, scale)?;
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
        for w in &mut self.work {
            w.stops = [Vec3::ZERO; 3];
        }
        loop {
            for (w, l) in self.work.iter_mut().zip(self.links.iter()) {
                *w = Work {
                    ia: l.inertia,
                    stops: w.stops,
                    ..Work::default()
                };
            }
            self.work[link].p = local.wide().map(|x| -x);
            self.solve()?;
            let mut changed = false;
            for ((l, s), w) in self.links.iter().zip(&self.states).zip(&mut self.work) {
                changed |= w.activate_stops(l.joint, s.joint)?;
            }
            if !changed {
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
        Self {
            links: self.links.clone(),
            states: self.states.clone(),
            next: vec![State::default(); self.states.len()],
            checkpoint: vec![State::default(); self.states.len()],
            work: vec![Work::default(); self.states.len()],
            targets: vec![None; self.states.len() - 1],
            max_mass: self.max_mass,
            min_mass_moment: self.min_mass_moment,
        }
    }
    fn clone_from(&mut self, src: &Self) {
        self.links.clone_from(&src.links);
        self.states.clone_from(&src.states);
        let n = self.states.len();
        self.next.resize(n, State::default());
        self.checkpoint.resize(n, State::default());
        self.work.resize(n, Work::default());
        self.targets.resize(n - 1, None);
        self.max_mass = src.max_mass;
        self.min_mass_moment = src.min_mass_moment;
    }
}
impl ArticulationTree {
    pub(crate) fn state_bytes(&self) -> usize {
        self.states.len() * size_of::<State>()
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

    pub(crate) fn configure(
        &mut self,
        i: usize,
        change: impl FnOnce(&mut ArticulationJoint) -> Checked<()>,
    ) -> Checked<()> {
        let mut state = self.joint_state(i)?;
        let mut joint = self.links[i].joint;
        change(&mut joint)?;
        joint.validate(&mut state)?;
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
            }
        }
        if exact {
            h.push_f64(self.max_mass)?;
            h.push_f64(self.min_mass_moment)?;
        }
        Ok(())
    }
}
