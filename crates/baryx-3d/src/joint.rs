//! Scalar soft constraints. Joint-frame X is the hinge or slide axis.
use crate::{BodyId, PhysicsError, body::*};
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
            angular_mass: SymMat3::ZERO,
            linear: Vec3::ZERO,
            angular: Vec3::ZERO,
            rows: [0.0; 7],
            phase: 0.,
            previous: [Quat::IDENTITY; 2],
            spans: [Vec3::ZERO; 2],
        }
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
        self.soft = if matches!(self.kind, JointKind3d::Spherical) && self.hertz == 0. {
            Softness::from_hertz_zeta_with_cap(60., 2., h, 0.25)
        } else {
            Softness::from_hertz_zeta(self.hertz, self.zeta, h)
        };
    }
    #[inline]
    pub(crate) fn solve(&mut self, a: &mut Rigid, b: &mut Rigid, h: f32, phase: Phase) {
        let ra = a.state.delta_rot.rotate(self.ra);
        let rb = b.state.delta_rot.rotate(self.rb);
        if matches!(
            self.kind,
            JointKind3d::Gear(_) | JointKind3d::RackAndPinion(_) | JointKind3d::Pulley(_)
        ) {
            return self.solve_mechanism(a, b, ra, rb, h, phase);
        }
        if matches!(self.kind, JointKind3d::Fixed | JointKind3d::Revolute(..)) {
            let p = if matches!(phase, Phase::Warm) {
                self.linear
            } else {
                let v = b.velocity_at(rb) - a.velocity_at(ra);
                let mass = anchor_mass(a, b, ra, rb);
                let dp = if matches!(phase, Phase::Relax) {
                    mass.mul_vec3(-v)
                } else {
                    let s = self.soft;
                    let gap = self.base + (b.state.delta_pos - a.state.delta_pos) + (rb - ra);
                    mass.mul_vec3(v + gap * s.bias_rate) * (-s.mass_scale)
                        - self.linear * s.impulse_scale
                };
                self.linear = (self.linear + dp).flush_subnormal();
                dp
            };
            apply(a, b, ra, rb, p);
        }
        self.solve_remaining(a, b, ra, rb, h, phase);
    }
    // Called once after the final relaxation sweep. Each rotation increment
    // is bounded by the integrator, even when the total angle crosses pi.
    pub(crate) fn advance_phase(&mut self, a: &Rigid, b: &Rigid) {
        if !matches!(
            self.kind,
            JointKind3d::Gear(_) | JointKind3d::RackAndPinion(_)
        ) {
            return;
        }
        let [qa, qb] = self.previous;
        let travel = a.state.delta_pos - self.spans[0];
        let delta = self.kind.phase_delta(true, qa, a.orientation(), travel)
            + self
                .kind
                .phase_delta(false, qb, b.orientation(), Vec3::ZERO);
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
                let direction = |d: Vec3, speed: Vec3| {
                    if d.length_squared() > 1e-16 {
                        d.normalize_or_zero()
                    } else {
                        speed.normalize_or_zero()
                    }
                };
                let u = direction(da, a.velocity_at(ra));
                let v = direction(db, b.velocity_at(rb)) * p.ratio;
                (
                    u,
                    ra.cross(u),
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
        if k <= 0. {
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
            // Project a rigid velocity row. Only push corrects accumulated
            // drift. A slack span may consume its remaining travel in h.
            let bias = if slack && error < 0. {
                error / h
            } else if matches!(phase, Phase::Push) {
                self.soft.bias_rate * error
            } else {
                0.
            };
            let next = old - (speed + bias) / k;
            self.rows[0] = flush_subnormal_f32(if slack { min_f32(0., next) } else { next });
            self.rows[0] - old
        };
        a.state.lin_vel += du * impulse;
        a.state.ang_vel += dx * impulse;
        b.state.lin_vel += dv * impulse;
        b.state.ang_vel += dy * impulse;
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
            Prismatic(..) => (
                Vec3::new(r[0] + r[6], r[1], r[2]).length(),
                self.angular.length(),
            ),
            Revolute(..) | Generic6Dof(_) => {
                let qa = qa * self.frame.local_rot_a;
                let qb = qb * self.frame.local_rot_b;
                let err = angular_error(qa, qb);
                let relative = qa.inv_mul(if qa.dot(qb) < 0. { -qb } else { qb });
                let mut angular = Vec3::X * r[6];
                for (i, e) in [Vec3::X, Vec3::Y, Vec3::Z].into_iter().enumerate() {
                    let limited = match self.kind {
                        Revolute(..) => i == 0,
                        Generic6Dof(spec) => matches!(spec[i + 3], JointAxis3d::Limited(..)),
                        _ => false,
                    };
                    let grad = if limited {
                        twist_gradient(relative, e)
                    } else {
                        log_gradient(err, e)
                    };
                    angular += grad * r[i + 3];
                }
                let force = if matches!(self.kind, Generic6Dof(_)) {
                    Vec3::new(r[0], r[1], r[2])
                } else {
                    linear
                };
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
        let s = if relax { Softness::RIGID } else { self.soft };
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
            if relax {
                return;
            }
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
        // d(n.gap)/dt includes (omega_a x n).gap for axes attached to A.
        let ra = if matches!(self.kind, Prismatic(..) | Generic6Dof(_)) {
            ra + gap
        } else {
            ra
        };
        let basis = [Vec3::X, Vec3::Y, Vec3::Z];
        let generic = if let Generic6Dof(mut spec) = self.kind {
            // Locked coordinates form two PSD blocks. Zero columns remove free,
            // driven and limited coordinates without changing the rank policy.
            for offset in [0, 3] {
                let columns = from_locked_axes(&mut spec[offset..offset + 3], qa, err, offset == 3);
                if columns == [Vec3::ZERO; 3] {
                    continue;
                }
                let [x, y, z] = columns;
                let mut p = Vec3::new(
                    self.rows[offset],
                    self.rows[offset + 1],
                    self.rows[offset + 2],
                );
                if !warm {
                    let response_at = |n| {
                        if offset == 0 {
                            response(a, b, ra, rb, n)
                        } else {
                            angular_k.mul_vec3(n)
                        }
                    };
                    let [rx, ry, rz] = columns.map(response_at);
                    let mass = crate::mass::solve_spd3(SymMat3 {
                        xx: x.dot(rx),
                        xy: y.dot(rx),
                        xz: z.dot(rx),
                        yy: y.dot(ry),
                        yz: z.dot(ry),
                        zz: z.dot(rz),
                    });
                    let (speed, residual) = if offset == 0 {
                        (b.velocity_at(rb) - a.velocity_at(ra), gap)
                    } else {
                        (b.state.ang_vel - a.state.ang_vel, qa.rotate(err))
                    };
                    let v = speed + residual * s.bias_rate;
                    let rhs = Vec3::new(x.dot(v), y.dot(v), z.dot(v));
                    let dp = mass.mul_vec3(rhs) * (-s.mass_scale) - p * s.impulse_scale;
                    let next = (p + dp).flush_subnormal();
                    for (i, val) in [next.x, next.y, next.z].into_iter().enumerate() {
                        if columns[i] != Vec3::ZERO {
                            self.rows[offset + i] = val;
                        }
                    }
                    p = dp;
                }
                let impulse = x * p.x + y * p.y + z * p.z;
                if offset == 0 {
                    apply(a, b, ra, rb, impulse)
                } else {
                    torque(a, b, impulse)
                }
            }
            spec
        } else {
            [JointAxis3d::Free; 6]
        };
        let coincident = if matches!(self.kind, Distance(0., _)) && gap.length() <= 1e-8 {
            Some(b.velocity_at(rb) - a.velocity_at(ra))
        } else {
            None
        };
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
                JointAxis3d::Motorized(d) => {
                    if relax {
                        return;
                    }
                    (0.0, -d.max_effort * h, d.max_effort * h, d.speed)
                }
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
        let mut axes = [JointAxis3d::Free; 6];
        let mut drive = None;
        match self.kind {
            Distance(min, max) => {
                let len = gap.length();
                let n = if let Some(dv) = coincident {
                    if max <= 0. || dv.length() * h <= max {
                        self.rows[0] = 0.;
                        return;
                    }
                    dv.normalize_or_zero()
                } else if len > 1e-8 {
                    gap * (1.0 / len)
                } else {
                    qa.rotate(Vec3::X)
                };
                row(
                    0,
                    n,
                    false,
                    len,
                    JointAxis3d::Limited(if min == 0. { -f32::MAX } else { min }, max),
                );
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
            Generic6Dof(_) => axes = generic,
            _ => return,
        }
        for axis in &mut axes[3..] {
            if matches!(*axis, JointAxis3d::Limited(lo, hi) if hi - lo >= TAU - 1e-5) {
                *axis = JointAxis3d::Free;
            }
        }
        let relative = qa.inv_mul(if qa.dot(qb) < 0. { -qb } else { qb });
        // Project the servo first. The limit row gets the last word even when
        // a different row couples into this coordinate through the lever arm.
        if let Some((angular, mut d)) = drive {
            let n = qa.rotate(Vec3::X);
            if let JointAxis3d::Limited(l, u) = axes[if angular { 3 } else { 0 }] {
                let x = if angular {
                    relative.twist_angle(Vec3::X)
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
                    qa.rotate(twist_gradient(relative, e)),
                    relative.twist_angle(e),
                )
            } else {
                (qa.rotate(log_gradient(err, e)), err.dot(e))
            };
            row(i, n, i >= 3, x, axis);
        }
    }
}
fn from_locked_axes(axes: &mut [JointAxis3d], q: Quat, err: Vec3, angular: bool) -> [Vec3; 3] {
    let mut columns = [Vec3::ZERO; 3];
    for (i, e) in [Vec3::X, Vec3::Y, Vec3::Z].into_iter().enumerate() {
        if matches!(axes[i], JointAxis3d::Locked) {
            columns[i] = q.rotate(if angular { log_gradient(err, e) } else { e });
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
pub(crate) fn log_gradient(r: Vec3, e: Vec3) -> Vec3 {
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
    /// Positive frequencies use the soft joint cap of one eighth cycle per substep.
    /// Mechanical joints project a rigid velocity row and use this frequency
    /// and damping only for positional drift correction.
    /// Zero selects the rigid spherical preset (60 Hz, damping ratio 2, quarter-cycle
    /// cap) for ball joints and unbiased velocity projection for other kinds.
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
            hertz: if matches!(kind, JointKind3d::Spherical) {
                0.
            } else {
                30.
            },
            zeta: 1.0,
            collide_connected: false,
            break_force: None,
            break_torque: None,
            extra_substeps: 0,
            extra_solver_iterations: 0,
        }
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
        })?;
        check(match self.kind {
            Gear(g) => g.ratio != 0.,
            RackAndPinion(r) => r.pitch_radius > 0.,
            Pulley(p) => p.ratio > 0. && p.max_length >= 0.,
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

impl JointDesc3d {
    pub(crate) fn prevents_sleep<P: WorldPos3>(
        &self,
        body_a: &BodySim3d<P>,
        body_b: &BodySim3d<P>,
        phase: f32,
        tol: f32,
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
        let drive = |d: JointDrive3d| d.max_effort > 0. && d.speed != 0.;
        let outside = |v, l, u, angular| {
            let (lo, hi) = limit_gaps(v, l, u, angular);
            lo < -tol || hi > tol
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
                anchor
                    || d.is_some_and(drive)
                    || err.y * err.y + err.z * err.z > tol * tol
                    || bounds.is_some_and(|(l, u)| outside(q.twist_angle(Vec3::X), l, u, true))
            }
            Prismatic(bounds, d) => {
                x.y * x.y + x.z * x.z > tol * tol
                    || err.length_squared() > tol * tol
                    || d.is_some_and(drive)
                    || bounds.is_some_and(|(l, u)| outside(x.x, l, u, false))
            }
            Generic6Dof(axes) => axes.into_iter().enumerate().any(|(i, axis)| {
                let e = [Vec3::X, Vec3::Y, Vec3::Z][i % 3];
                match axis {
                    JointAxis3d::Free => false,
                    JointAxis3d::Motorized(d) => drive(d),
                    JointAxis3d::Locked => abs_f32(if i < 3 { x.dot(e) } else { err.dot(e) }) > tol,
                    JointAxis3d::Limited(l, u) => outside(
                        if i < 3 { x.dot(e) } else { q.twist_angle(e) },
                        l,
                        u,
                        i >= 3,
                    ),
                }
            }),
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
            j.solve(&mut a, &mut b, 0.01, Phase::Push);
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
            j.solve(&mut a, &mut b, 0.01, Phase::Warm);
            assert_eq!(j.rows[0], 0.);
            assert_eq!(b.state.lin_vel, Vec3::ZERO);
        }
    }
}
