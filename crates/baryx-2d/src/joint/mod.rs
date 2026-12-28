//! 2D TGS Soft impulse joints (`Revolute`, `Distance`, `Weld`, `Prismatic`, `Motor`, `Wheel`,
//! `Filter`, `Mover`, `Pogo`) and optional unified springs (ADR-0007).

mod desc;
mod prepare;
mod solve;
#[cfg(test)]
mod tests;

pub use desc::{
    BreakableJointDesc2d, JointDesc2d, JointKind2d, JointOptions2d, JointSpring2d, LimitSpring2d,
};

use baryx_core::solver_sets::Softness;
use baryx_foundation::id::BodyId;
use baryx_foundation::math::{
    Rot2, SUBNORMAL_FLUSH_THRESHOLD, SymMat2, Vec2, abs_f32, atan2, max_f32, max_f64, sqrt_f64,
};
use core::f32::consts::TAU;

/// Flat Tier-1 POD persistent joint state indexed by `JointId.index`.
#[derive(Copy, Clone, Debug, PartialEq)]
pub(crate) struct JointRecord2d {
    /// Substep duration that produced the cached impulses.
    pub last_h: f32,
    /// Whether this joint slot is alive.
    pub alive: bool,
    /// Joint definition.
    pub desc: JointOptions2d,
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
            last_h: 0.0,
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
    pub fn new(desc: &JointOptions2d) -> Self {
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
    pub inv_mass_a: Vec2,
    pub inv_mass_b: Vec2,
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
    pub limit_softness: Option<Softness>,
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
pub(crate) fn anchor_mass(m: Vec2, i_a: f32, i_b: f32, r_a: Vec2, r_b: Vec2) -> SymMat2 {
    fast_anchor_mass(m, i_a, i_b, r_a, r_b)
        .unwrap_or_else(|| anchor_mass_f64(m, i_a, i_b, r_a, r_b))
}

#[inline]
fn fast_anchor_mass(m: Vec2, i_a: f32, i_b: f32, r_a: Vec2, r_b: Vec2) -> Option<SymMat2> {
    let kxx = (m.x + ((r_a.y * r_a.y) * i_a)) + ((r_b.y * r_b.y) * i_b);
    let kxy = (-(r_a.x * r_a.y) * i_a) - ((r_b.x * r_b.y) * i_b);
    let kyy = (m.y + ((r_a.x * r_a.x) * i_a)) + ((r_b.x * r_b.x) * i_b);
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
pub(crate) fn anchor_mass_f64(inv_m: Vec2, ia: f32, ib: f32, ra: Vec2, rb: Vec2) -> SymMat2 {
    let [xx, xy, yy] = anchor_coefficients(inv_m, ia, ib, ra, rb);
    SymMat2 {
        xx: xx as f32,
        xy: xy as f32,
        yy: yy as f32,
    }
}

fn anchor_coefficients(inv_m: Vec2, ia: f32, ib: f32, ra: Vec2, rb: Vec2) -> [f64; 3] {
    let (ia, ib) = (ia as f64, ib as f64);
    let (ax, ay, bx, by) = (ra.x as f64, ra.y as f64, rb.x as f64, rb.y as f64);
    let xx = inv_m.x as f64 + ay * ay * ia + by * by * ib;
    let xy = -ax * ay * ia - bx * by * ib;
    let yy = inv_m.y as f64 + ax * ax * ia + bx * bx * ib;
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
    m: Vec2,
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

// A compliant stop acts only on its own side of the range. Hard stops
// retain speculative braking for motion that would cross the bound.
#[derive(Clone, Copy)]
struct LimitResponse {
    soft: Softness,
    spring: bool,
    biased: bool,
}
impl PreparedJoint2d {
    fn limit_response(&self, use_bias: bool) -> LimitResponse {
        LimitResponse {
            soft: self.limit_softness.unwrap_or(self.softness),
            spring: self.limit_softness.is_some(),
            biased: use_bias || self.is_soft || self.limit_softness.is_some(),
        }
    }
}
impl LimitResponse {
    fn unilateral(self, momentum: f32, mass: f32, gap: f32, h: f32) -> f32 {
        let impulse = if self.spring && gap > 0. {
            0.
        } else if !self.spring && gap >= 0. {
            momentum - mass * (gap / h)
        } else if self.biased {
            self.soft.mass_scale * (momentum - mass * (self.soft.bias_rate * gap))
        } else {
            momentum
        };
        max_f32(impulse, 0.)
    }
}

// Project both unilateral rows from the same free momentum. Only one can
// be positive, so their signed difference is a lossless warm-start cache.
fn solve_limit(
    cache: &mut f32,
    speed: f32,
    mass: f32,
    lower_gap: f32,
    upper_gap: Option<f32>,
    response: LimitResponse,
    h: f32,
) -> f32 {
    let old = *cache;
    let free = old - mass * speed;
    let soft = response.soft;
    *cache = if let Some(upper) = upper_gap {
        response.unilateral(free, mass, lower_gap, h) - response.unilateral(-free, mass, upper, h)
    } else if response.biased {
        old - mass * (soft.mass_scale * speed + soft.mass_scale * soft.bias_rate * lower_gap)
            - soft.impulse_scale * old
    } else {
        free
    };
    *cache - old
}

// A slack rope has no lower stop at zero length.
fn solve_upper_limit(
    cache: &mut f32,
    speed: f32,
    mass: f32,
    upper_gap: f32,
    response: LimitResponse,
    h: f32,
) -> f32 {
    let old = *cache;
    let free = old - mass * speed;
    *cache = -response.unilateral(-free, mass, upper_gap, h);
    *cache - old
}

pub(crate) fn rigid_softness(h: f32) -> Softness {
    // Box2D v3 constraint tuning, capped at a quarter of the substep frequency.
    Softness::from_hertz_zeta_with_cap(60.0, 2.0, h, 0.25)
}
