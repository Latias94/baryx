//! Scalar soft constraints. Joint-frame X is the hinge or slide axis.
use crate::{Softness, body::*};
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
pub struct Drive {
    /// Desired relative speed.
    pub speed: f32,
    /// Maximum force (linear) or torque (angular).
    pub max_effort: f32,
}
/// Rule for an individual joint coordinate.
#[derive(Clone, Copy, Debug)]
pub enum Axis {
    /// No row.
    Free,
    /// Hold at zero.
    Locked,
    /// Lower and upper bounds. Angular bounds may straddle the branch cut.
    Limited(f32, f32),
    /// Drive relative speed.
    Motorized(Drive),
}
/// Joint equations in deterministic linear XYZ, angular XYZ order.
#[derive(Clone, Copy, Debug)]
pub enum JointKind {
    /// Coupled point-to-point constraint.
    Spherical,
    /// Radial bounds in metres. Equal bounds give a spring at that length.
    Distance(f32, f32),
    /// Hinge with optional angular interval and motor.
    Revolute(Option<(f32, f32)>, Option<Drive>),
    /// Slider with optional displacement interval and motor.
    Prismatic(Option<(f32, f32)>, Option<Drive>),
    /// Weld both frames.
    Fixed,
    /// Linear and angular target velocities in A, maximum force and torque.
    Motor(Vec3, Vec3, f32, f32),
    /// Independent rows, translation first.
    Generic6Dof([Axis; 6]),
}

/// Persistent warm-start impulses and tick-local Jacobians for one joint.
pub struct Joint {
    pub(crate) pair: [usize; 2],
    frame: JointFrame3d,
    kind: JointKind,
    /// Frequency in Hz, capped at one eighth of the substep rate.
    pub hertz: f32,
    /// Damping ratio.
    pub zeta: f32,
    soft: Softness,
    ra: Vec3,
    rb: Vec3,
    base: Vec3,
    mass: SymMat3,
    linear: Vec3,
    angular: Vec3,
    rows: [f32; 7],
    completed_peak: f32,
    last_force: f32,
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
fn angular_error(a: Quat, b: Quat) -> Vec3 {
    let q = a.inv_mul(if a.dot(b) < 0.0 { -b } else { b });
    let v = Vec3::new(q.x, q.y, q.z);
    let len = v.length();
    if len > 1e-8 {
        v * (2.0 * atan2(len, q.w) / len)
    } else {
        v * 2.0
    }
}
fn apply(a: &mut BodySim3d, b: &mut BodySim3d, ra: Vec3, rb: Vec3, p: Vec3) {
    a.impulse(ra, -p);
    b.impulse(rb, p);
}
fn torque(a: &mut BodySim3d, b: &mut BodySim3d, p: Vec3) {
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
    pub fn new(pair: [usize; 2], frame: JointFrame3d, kind: JointKind) -> Self {
        Self {
            pair,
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
            completed_peak: 0.,
            last_force: 0.,
        }
    }
    /// Largest final substep reaction of a spherical constraint, in newtons.
    pub fn peak_force(&self) -> f32 {
        max_f32(self.completed_peak, self.last_force)
    }
    /// World anchor gap at tick boundaries.
    pub fn gap(&self, bodies: &[BodySim3d]) -> Option<Vec3> {
        let [i, j] = self.pair;
        let a = bodies.get(i)?;
        let b = bodies.get(j)?;
        Some(
            (b.position - a.position)
                + (b.rotation.rotate(self.frame.local_anchor_b)
                    - a.rotation.rotate(self.frame.local_anchor_a)),
        )
    }
    pub(crate) fn prepare(&mut self, a: &BodySim3d, b: &BodySim3d, h: f32) {
        self.completed_peak = 0.;
        self.last_force = 0.;
        self.ra = a.rotation.rotate(self.frame.local_anchor_a);
        self.rb = b.rotation.rotate(self.frame.local_anchor_b);
        self.base = b.position - a.position;
        self.mass = anchor_mass(a, b, self.ra, self.rb);
        self.soft = if matches!(self.kind, JointKind::Spherical) && self.hertz == 0.0 {
            Softness::from_hertz_zeta_with_cap(60.0, 2.0, h, 0.25)
        } else {
            Softness::from_hertz_zeta(self.hertz, self.zeta, h)
        };
    }
    #[inline]
    pub(crate) fn solve(&mut self, a: &mut BodySim3d, b: &mut BodySim3d, h: f32, phase: Phase) {
        let ra = self.ra;
        let rb = self.rb;
        if matches!(
            self.kind,
            JointKind::Spherical | JointKind::Fixed | JointKind::Revolute(..)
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
            if matches!(self.kind, JointKind::Spherical) {
                // Each warm pass seals the preceding substep. Repeated
                // relaxation sweeps overwrite that substep's measurement.
                match phase {
                    Phase::Warm => self.completed_peak = self.peak_force(),
                    Phase::Relax => self.last_force = self.linear.length() / h,
                    Phase::Push => {}
                }
                return;
            }
        }
        self.solve_remaining(a, b, h, phase);
    }
    fn solve_remaining(&mut self, a: &mut BodySim3d, b: &mut BodySim3d, h: f32, phase: Phase) {
        use JointKind::*;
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
                let dp = crate::mass::solve_spd3(angular_k)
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
                    l + crate::mass::solve_spd3(angular_k)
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
        let mut row = |index: usize, n: Vec3, angular: bool, x: f32, axis: Axis| {
            let cache = &mut self.rows[index];
            let (error, lo, hi, target) = match axis {
                Axis::Free => return,
                Axis::Locked => (x, -f32::MAX, f32::MAX, 0.0),
                Axis::Motorized(d) => {
                    if relax {
                        return;
                    }
                    (0.0, -d.max_effort * h, d.max_effort * h, d.speed)
                }
                Axis::Limited(min, max) => {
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
                let c = if matches!(axis, Axis::Motorized(_)) {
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
        let mut axes = [Axis::Free; 6];
        let mut drive = None;
        match self.kind {
            Distance(min, max) => {
                let len = gap.length();
                let n = if len > 1e-8 {
                    gap * (1.0 / len)
                } else {
                    qa.rotate(Vec3::X)
                };
                row(0, n, false, len, Axis::Limited(min, max));
                return;
            }
            Revolute(bounds, motor) => {
                axes[4..].fill(Axis::Locked);
                if let Some((l, u)) = bounds {
                    axes[3] = Axis::Limited(l, u);
                }
                drive = motor.map(|d| (true, d));
            }
            Prismatic(bounds, motor) => {
                axes[1..3].fill(Axis::Locked);
                if let Some((l, u)) = bounds {
                    axes[0] = Axis::Limited(l, u);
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
            } else if matches!(axis, Axis::Limited(..)) {
                qa.inv_mul(if qa.dot(qb) < 0.0 { -qb } else { qb })
                    .twist_angle(e)
            } else {
                err.dot(e)
            };
            row(i, n, i >= 3, x, axis);
        }
        if let Some((angular, d)) = drive {
            row(6, qa.rotate(Vec3::X), angular, 0.0, Axis::Motorized(d));
        }
    }
}
fn bounded(v: Vec3, cap: f32) -> Vec3 {
    let len = v.length();
    if len > cap { v * (cap / len) } else { v }
}

/// Two independent shafts or rails, with diagonal inverse inertia or mass.
/// The row is (1, ratio) for gears and ropes, (1, -radius) for a rack.
#[cfg(test)]
pub(crate) fn project_mechanism(
    v: &mut [f32; 2],
    inv: [f32; 2],
    ratio: f32,
    slack: Option<f32>,
    h: f32,
) -> f32 {
    let speed = v[0] + ratio * v[1];
    let effective = inv[0] + ratio * ratio * inv[1];
    let impulse = match slack {
        Some(length) => min_f32(0., (length / h - speed) / effective),
        None => -speed / effective,
    };
    v[0] += inv[0] * impulse;
    v[1] += inv[1] * ratio * impulse;
    impulse
}
