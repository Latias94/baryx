//! Scalar soft constraints. Joint-frame X is the hinge or slide axis.
use crate::{BodyId, PhysicsError, body::*};
use baryx_core::solver_sets::Softness;
use baryx_foundation::math::*;
use core::f32::consts::{PI, TAU};

/// Local joint frames measured from the two principal frames.
#[derive(Clone, Copy, Debug, Default)]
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
#[derive(Clone, Copy, Debug)]
pub struct JointDrive3d {
    /// Desired relative speed.
    pub speed: f32,
    /// Maximum force (linear) or torque (angular).
    pub max_effort: f32,
}
/// Rule for an individual joint coordinate.
#[derive(Clone, Copy, Debug)]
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
/// Joint equations in deterministic linear XYZ, angular XYZ order.
#[derive(Clone, Copy, Debug)]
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
}

/// Persistent warm-start impulses and tick-local Jacobians for one joint.
#[derive(Clone, Copy)]
pub(crate) struct Joint {
    frame: JointFrame3d,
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
    pub(crate) linear: Vec3,
    pub(crate) angular: Vec3,
    pub(crate) rows: [f32; 7],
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
            hertz: 30.0,
            zeta: 1.0,
            soft: Softness::RIGID,
            ra: Vec3::ZERO,
            rb: Vec3::ZERO,
            base: Vec3::ZERO,
            mass: SymMat3::ZERO,
            linear: Vec3::ZERO,
            angular: Vec3::ZERO,
            rows: [0.0; 7],
        }
    }
    pub(crate) fn prepare(&mut self, base: Vec3, a: &Rigid, b: &Rigid, h: f32) {
        self.ra = a.rotation.rotate(self.frame.local_anchor_a);
        self.rb = b.rotation.rotate(self.frame.local_anchor_b);
        self.base = base;
        self.mass = anchor_mass(a, b, self.ra, self.rb);
        self.soft = Softness::from_hertz_zeta(self.hertz, self.zeta, h);
    }
    #[inline]
    pub(crate) fn solve(&mut self, a: &mut Rigid, b: &mut Rigid, h: f32, phase: Phase) {
        let ra = self.ra;
        let rb = self.rb;
        if matches!(
            self.kind,
            JointKind3d::Spherical | JointKind3d::Fixed | JointKind3d::Revolute(..)
        ) {
            let p = if matches!(phase, Phase::Warm) {
                self.linear
            } else {
                let v = b.velocity_at(rb) - a.velocity_at(ra);
                let dp = if matches!(phase, Phase::Relax) {
                    self.mass.mul_vec3(-v)
                } else {
                    let s = self.soft;
                    let gap = self.base
                        + (b.state.delta_pos - a.state.delta_pos)
                        + (b.state.delta_rot.rotate(rb) - a.state.delta_rot.rotate(ra));
                    self.mass.mul_vec3(v + gap * s.bias_rate) * (-s.mass_scale)
                        - self.linear * s.impulse_scale
                };
                self.linear = (self.linear + dp).flush_subnormal();
                dp
            };
            apply(a, b, ra, rb, p);
            if matches!(self.kind, JointKind3d::Spherical) {
                return;
            }
        }
        self.solve_remaining(a, b, h, phase);
    }
    fn solve_remaining(&mut self, a: &mut Rigid, b: &mut Rigid, h: f32, phase: Phase) {
        use JointKind3d::*;
        let warm = matches!(phase, Phase::Warm);
        let relax = matches!(phase, Phase::Relax);
        let s = if relax { Softness::RIGID } else { self.soft };
        let ra = self.ra;
        let rb = self.rb;
        let gap = self.base
            + (b.state.delta_pos - a.state.delta_pos)
            + (b.state.delta_rot.rotate(rb) - a.state.delta_rot.rotate(ra));
        let qa = a.orientation() * self.frame.local_rot_a;
        let qb = b.orientation() * self.frame.local_rot_b;
        let err = angular_error(qa, qb);
        let angular_k = a.inv_i + b.inv_i;
        if matches!(self.kind, Fixed | Prismatic(..)) {
            let p = if warm {
                self.angular
            } else {
                let w = b.state.ang_vel - a.state.ang_vel;
                let dp = angular_k
                    .inverse_or_zero()
                    .mul_vec3(w + qa.rotate(err) * s.bias_rate)
                    * (-s.mass_scale)
                    - self.angular * s.impulse_scale;
                self.angular = (self.angular + dp).flush_subnormal();
                dp
            };
            torque(a, b, p);
        }
        if let Motor(v, w, f, t) = self.kind {
            if relax {
                return;
            }
            let mut p = self.linear;
            let mut l = self.angular;
            if !warm {
                self.linear = bounded(
                    p + self
                        .mass
                        .mul_vec3(qa.rotate(v) - (b.velocity_at(rb) - a.velocity_at(ra))),
                    f * h,
                );
                self.angular = bounded(
                    l + angular_k
                        .inverse_or_zero()
                        .mul_vec3(qa.rotate(w) - (b.state.ang_vel - a.state.ang_vel)),
                    t * h,
                );
                p = self.linear - p;
                l = self.angular - l;
            }
            apply(a, b, ra, rb, p);
            torque(a, b, l);
            return;
        }
        let basis = [Vec3::X, Vec3::Y, Vec3::Z];
        let mut row = |index: usize, n: Vec3, angular: bool, x: f32, axis: JointAxis3d| {
            let cache = &mut self.rows[index];
            let (error, lo, hi, target) = match axis {
                JointAxis3d::Free => return,
                JointAxis3d::Locked => (x, -f32::MAX, f32::MAX, 0.0),
                JointAxis3d::Motorized(d) => {
                    if relax {
                        return;
                    }
                    (0.0, -d.max_effort * h, d.max_effort * h, d.speed)
                }
                JointAxis3d::Limited(min, max) => {
                    if min == max {
                        (x - min, -f32::MAX, f32::MAX, 0.0)
                    } else {
                        let inside = if angular && min > max {
                            x > min || x < max
                        } else {
                            x > min && x < max
                        };
                        if inside {
                            if warm {
                                *cache = 0.0;
                            }
                            return;
                        }
                        let lower = if angular { wrap(x - min) } else { x - min };
                        let upper = if angular { wrap(x - max) } else { x - max };
                        if abs_f32(lower) <= abs_f32(upper) {
                            (lower, 0.0, f32::MAX, 0.0)
                        } else {
                            (upper, -f32::MAX, 0.0, 0.0)
                        }
                    }
                }
            };
            let mut p = *cache;
            if !warm {
                let (v, k) = if angular {
                    (b.state.ang_vel - a.state.ang_vel, angular_k.mul_vec3(n))
                } else {
                    (
                        b.velocity_at(rb) - a.velocity_at(ra),
                        response(a, b, ra, rb, n),
                    )
                };
                let den = n.dot(k);
                if den <= 0.0 {
                    return;
                }
                let c = if matches!(axis, JointAxis3d::Motorized(_)) {
                    Softness::RIGID
                } else {
                    s
                };
                let dp = -c.mass_scale * (n.dot(v) - target + c.bias_rate * error) / den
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
        let mut axes = [JointAxis3d::Free; 6];
        let mut drive = None;
        match self.kind {
            Distance(min, max) => {
                let len = gap.length();
                let n = if len > 1e-8 {
                    gap * (1.0 / len)
                } else {
                    qa.rotate(Vec3::X)
                };
                row(0, n, false, len, JointAxis3d::Limited(min, max));
                return;
            }
            Revolute(bounds, motor) => {
                axes[4..].fill(JointAxis3d::Locked);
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
            Generic6Dof(spec) => axes = spec,
            _ => return,
        }
        for (i, axis) in axes.into_iter().enumerate() {
            let e = basis[i % 3];
            let n = qa.rotate(e);
            let x = if i < 3 {
                gap.dot(n)
            } else if matches!(axis, JointAxis3d::Limited(..)) {
                qa.inv_mul(if qa.dot(qb) < 0.0 { -qb } else { qb })
                    .twist_angle(e)
            } else {
                err.dot(e)
            };
            row(i, n, i >= 3, x, axis);
        }
        if let Some((angular, d)) = drive {
            row(
                6,
                qa.rotate(Vec3::X),
                angular,
                0.0,
                JointAxis3d::Motorized(d),
            );
        }
    }
}
fn bounded(v: Vec3, cap: f32) -> Vec3 {
    let len = v.length();
    if len > cap { v * (cap / len) } else { v }
}

impl Default for Joint {
    fn default() -> Self {
        Self::new(Default::default(), JointKind3d::Spherical)
    }
}
/// Two-body constraint with body-local frames.
#[derive(Clone, Copy, Debug)]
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
    /// Natural frequency.
    pub hertz: f32,
    /// Damping ratio.
    pub zeta: f32,
    /// Additional component substeps.
    pub extra_substeps: u32,
    /// Extra sweeps per phase.
    pub extra_solver_iterations: u32,
}
impl JointDesc3d {
    /// Build a soft joint with collision suppression.
    pub fn new(body_a: BodyId, body_b: BodyId, frame: JointFrame3d, kind: JointKind3d) -> Self {
        Self {
            body_a,
            body_b,
            frame,
            kind,
            hertz: 30.0,
            zeta: 1.0,
            collide_connected: false,
            extra_substeps: 0,
            extra_solver_iterations: 0,
        }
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
    pub(crate) fn validate(&mut self) -> Result<(), PhysicsError> {
        if self.body_a == self.body_b {
            return Err(PhysicsError::InvalidHandle);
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
        use JointKind3d::*;
        check(match self.kind {
            Spherical | Fixed => true,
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
        })
    }
}
