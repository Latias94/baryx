//! Suspension response, tire impulses and friction budgets.
use super::*;

#[derive(Clone, Copy, Default)]
pub(crate) struct Patch {
    tangents: TangentMass,
    static_inverse: TangentMass,
    rolling_inverse: TangentMass,
    brush_blend: f32,
    reference_speed: f32,
    pub normal_inverse: f32,
    pub spring: f32,
    pub stop: f32,
    pub tire: Vec2,
    pub travel: f32,
    pub normal_speed: f32,
    pub total: Vec3,
    pub total_stop: f32,
    pub speed: Vec2,
}
impl Patch {
    pub fn with_response(
        c: Corner,
        n: Vec3,
        radius: f32,
        inertia: f32,
        response: impl Fn(Vec3) -> Vec3,
    ) -> Self {
        let xx = f64::from(max_zero_f32(c.forward.dot(response(c.forward))));
        let xy = f64::from(c.right.dot(response(c.forward)));
        let yy = f64::from(max_zero_f32(c.right.dot(response(c.right))));
        let cross_error = (xx + yy) * 4. * f64::from(f32::EPSILON);
        let tangents = TangentMass { xx, xy, yy };
        let rolling = TangentMass {
            xx: xx + f64::from(radius) * f64::from(radius) / f64::from(inertia),
            xy,
            yy,
        };
        Self {
            normal_inverse: max_zero_f32(n.dot(response(n))),
            tangents,
            static_inverse: tangents.pseudoinverse(cross_error),
            rolling_inverse: rolling.pseudoinverse(cross_error),
            brush_blend: c.blend,
            reference_speed: c.reference_speed,
            ..Default::default()
        }
    }
    pub fn normal(&self) -> f32 {
        self.spring + self.stop
    }
    #[allow(clippy::too_many_arguments)]
    pub fn suspension(
        &mut self,
        c: Corner,
        speed: f32,
        transfer: f32,
        h: f32,
        push: bool,
        limit: f32,
        compliance: f32,
        damping_scale: f32,
        max_normal_impulse: f32,
    ) -> f32 {
        let old = self.normal();
        let k = self.normal_inverse;
        let free = speed - old * k;
        let damper = (if speed < 0. { c.bump } else { c.rebound }) * damping_scale;
        let d = (damper + c.stiffness * h) * h / c.alignment;
        let load = max_zero_f32(c.load - c.stiffness * self.travel) + transfer;
        let penetration = (c.stop - self.travel) * c.alignment;
        let spring_free = if penetration > 0. {
            free + self.stop * k
        } else {
            free
        };
        self.spring = max_zero_f32((load * h / c.alignment - d * spring_free) / (1. + d * k));
        if penetration <= 0. {
            // Speculate to the travel limit without resisting earlier motion.
            self.stop = if k > 0. {
                max_zero_f32((penetration / h - free) / k - self.spring)
            } else {
                0.
            };
        } else if push && k > 0. {
            // Predict depth without the stop's own reaction. Compliance is in
            // m/N, so k*h² has the same units. The resulting impulse is elastic
            // and must survive Relax, just like the main spring's momentum.
            let depth = penetration - h * (free + k * self.spring);
            let target = clamp_f32(depth * h * k / (k * h * h + compliance), 0., limit);
            self.stop = target / k;
        }
        if max_normal_impulse > 0.0 {
            let total = self.spring + self.stop;
            if total > max_normal_impulse {
                let excess = total - max_normal_impulse;
                let stop_cut = baryx_foundation::math::min_f32(self.stop, excess);
                self.stop -= stop_cut;
                let rem = excess - stop_cut;
                if rem > 0.0 {
                    self.spring = max_zero_f32(self.spring - rem);
                }
            }
        }
        self.normal_speed = free + k * self.normal();
        self.normal() - old
    }
    pub fn solve_tire(
        &mut self,
        velocity: Vec2,
        desc: WheelDesc3d,
        axis: &mut WheelSpin,
        radius: f32,
        budget: Vec2,
        surface: Option<Vec2>,
    ) -> Result<Vec2> {
        let old = self.tire;
        let mut target = Vec2::ZERO;
        if budget.x > 0. || budget.y > 0. {
            let stop = self.static_inverse.mul_vec2(-velocity);
            let stop_brake = axis.stop_impulse(stop.x * radius);
            let rolling_stop = if axis.can_hold(stop_brake) {
                stop
            } else {
                let spin = axis.spin_at_limit(stop_brake);
                // At the selected brake limit, the tire and wheel inertia both
                // contribute to the longitudinal row.
                let rhs = Vec2::new(spin * radius - velocity.x, -velocity.y);
                self.rolling_inverse.mul_vec2(rhs)
            };
            target = old + rolling_stop;
            if surface.is_none() && self.brush_blend > 0.0 {
                let radius = f64::from(radius);
                let long_speed = f64::from(velocity.x);
                let longitudinal = self.tangents.xx;
                let long = if budget.x > 0.0 {
                    brush_impulse(
                        f64::from(old.x) + axis.zero_slip_delta(radius, long_speed, longitudinal),
                        longitudinal + radius * radius / f64::from(axis.inertia),
                        self.reference_speed,
                        budget.x,
                        |j| {
                            let delta = j - f64::from(old.x);
                            let spin = axis.spin_after(delta * radius);
                            let slip = (spin * radius - (long_speed + longitudinal * delta))
                                / f64::from(self.reference_speed);
                            budget.x
                                * response(
                                    desc.tire.longitudinal,
                                    desc.tire.longitudinal_stiffness,
                                    slip as f32,
                                )
                        },
                    )
                } else {
                    0.0
                };
                let lat_speed = f64::from(velocity.y);
                let lateral = self.tangents.yy;
                let lat_stop = if lateral > 0.0 {
                    f64::from(old.y) - lat_speed / lateral
                } else if lat_speed > 0.0 {
                    f64::NEG_INFINITY
                } else {
                    f64::INFINITY
                };
                let lat = if budget.y > 0.0 {
                    brush_impulse(lat_stop, lateral, self.reference_speed, budget.y, |j| {
                        let speed = (lat_speed + lateral * (j - f64::from(old.y))) as f32;
                        if speed == 0.0 {
                            0.0
                        } else {
                            budget.y
                                * response(
                                    desc.tire.lateral,
                                    desc.tire.lateral_stiffness,
                                    -atan2(speed, self.reference_speed),
                                )
                        }
                    })
                } else {
                    0.0
                };
                target = ellipse(target, budget) * (1.0 - self.brush_blend)
                    + Vec2::new(long, lat) * self.brush_blend;
            }
        }
        finite(target.is_finite())?;
        let next = project_tire(target, budget, surface);
        let delta = next - old;
        axis.angular_velocity = (f64::from(axis.angular_velocity)
            - f64::from(delta.x) * f64::from(radius) / f64::from(axis.inertia))
            as f32;
        axis.solve_brake()?;
        self.tire = next;
        self.speed = velocity
            + Vec2::new(
                (self.tangents.xx * f64::from(delta.x) + self.tangents.xy * f64::from(delta.y))
                    as f32,
                (self.tangents.yy * f64::from(delta.y) + self.tangents.xy * f64::from(delta.x))
                    as f32,
            );
        Ok(delta)
    }
}

pub(crate) fn rolling_blend(speed: f32, static_speed: f32) -> f32 {
    let t = clamp_f32(speed / static_speed - 1., 0., 1.);
    t * t * (3. - 2. * t)
}

pub(crate) fn budget(grip: [f32; 2], load: f32) -> Vec2 {
    Vec2::new(grip[0] * load, grip[1] * load)
}
pub(crate) fn project_tire(j: Vec2, bounds: Vec2, surface: Option<Vec2>) -> Vec2 {
    if let Some(capacity) = surface {
        // Slip curves constrain each axis separately. Only the road capacity
        // couples them, so saturated lateral demand cannot erase drive grip.
        ellipse(
            Vec2::new(
                clamp_f32(j.x, -bounds.x, bounds.x),
                clamp_f32(j.y, -bounds.y, bounds.y),
            ),
            capacity,
        )
    } else {
        ellipse(j, bounds)
    }
}
fn ellipse(mut j: Vec2, limit: Vec2) -> Vec2 {
    if limit.x == limit.y {
        return circle(j, f64::from(limit.x));
    }
    if limit.x <= 0. {
        return Vec2::new(0., clamp_f32(j.y, -limit.y, limit.y));
    }
    if limit.y <= 0. {
        return Vec2::new(clamp_f32(j.x, -limit.x, limit.x), 0.);
    }
    let x = f64::from(j.x) / f64::from(limit.x);
    let y = f64::from(j.y) / f64::from(limit.y);
    if x * x + y * y > 1. {
        j = j * ((1. - 4. * f32::EPSILON) / baryx_foundation::math::sqrt_f64(x * x + y * y) as f32);
    }
    j
}
fn response(curve: crate::SlipCurve, stiffness: f32, slip: f32) -> f32 {
    let x = abs_f32(slip);
    let grip = if x < curve.peak_slip {
        let t = x / curve.peak_slip;
        let a = clamp_f32(stiffness * curve.peak_slip, 0., 3.);
        t * (a + t * (3. - 2. * a + t * (a - 2.)))
    } else {
        1. - (1. - curve.sliding)
            * clamp_f32(
                (x - curve.peak_slip) / (curve.slide_slip - curve.peak_slip),
                0.,
                1.,
            )
    };
    if slip < 0. { -grip } else { grip }
}

#[derive(Clone, Copy, Default)]
struct TangentMass {
    xx: f64,
    xy: f64,
    yy: f64,
}

impl TangentMass {
    fn mul_vec2(self, rhs: Vec2) -> Vec2 {
        let (x, y) = (f64::from(rhs.x), f64::from(rhs.y));
        Vec2::new(
            (self.xx * x + self.xy * y) as f32,
            (self.xy * x + self.yy * y) as f32,
        )
    }

    /// Tests PSD and conditioning after diagonal equilibration. The cross
    /// term has f32 reconstruction error proportional to the original trace,
    /// even when one diagonal is tiny. A rank-one block is inverted only
    /// on its movable direction, recovered from its dominant column.
    fn pseudoinverse(self, cross_error: f64) -> Self {
        let Self { xx, xy, yy } = self;
        let product = xx * yy;
        let cross_bound = abs_f64(xy) + cross_error;
        if product - cross_bound * cross_bound > product * (16.0 * f64::from(f32::EPSILON)) {
            let determinant = product - xy * xy;
            return Self {
                xx: yy / determinant,
                xy: -xy / determinant,
                yy: xx / determinant,
            };
        }
        let trace = xx + yy;
        if trace == 0.0 {
            return Self::default();
        }
        let (x, y) = if xx >= yy { (xx, xy) } else { (xy, yy) };
        let scale = 1.0 / (trace * (x * x + y * y));
        Self {
            xx: x * x * scale,
            xy: x * y * scale,
            yy: y * y * scale,
        }
    }
}

fn circle(impulse: Vec2, limit: f64) -> Vec2 {
    let x = f64::from(impulse.x);
    let y = f64::from(impulse.y);
    if x * x + y * y <= limit * limit {
        return impulse;
    }
    let scale = max_f32(abs_f32(impulse.x), abs_f32(impulse.y));
    let scaled = Vec2::new(impulse.x / scale, impulse.y / scale);
    // Leave enough room for rounding both projected components to f32.
    let radius = (limit / f64::from(scaled.length())) * (1.0 - 4.0 * f64::from(f32::EPSILON));
    Vec2::new(
        flush_subnormal_f32((f64::from(scaled.x) * radius) as f32),
        flush_subnormal_f32((f64::from(scaled.y) * radius) as f32),
    )
}

fn brush_impulse(
    zero_slip: f64,
    slope: f64,
    speed: f32,
    peak: f32,
    demand: impl Fn(f64) -> f32,
) -> f32 {
    // Bracket by peak grip and the zero-slip impulse. The descending branch
    // can exceed the initial demand, so only the sign comes from free slip.
    let free = f64::from(demand(0.0));
    let sign = if free < 0.0 { -1.0 } else { 1.0 };
    let mut low = 0.0;
    let mut high = max_f64(0.0, min_f64(f64::from(peak), sign * zero_slip));
    let tol_v = f64::from(speed) * 1.0e-7;
    if (high - low) * slope <= tol_v && high - low <= high * 1.0e-7 {
        return sign as f32 * narrow_down_f32(low);
    }
    let mut w_lo = -sign * free;
    let mut w_hi = high - sign * f64::from(demand(sign * high));
    let mut last_side: i8 = 0;
    // Safeguarded Illinois (Regula-Falsi) with periodic bisection converges in ~4-6
    // evaluations on smooth tire curves and falls back to pure bisection after 24 steps
    // to guarantee full 52-bit worst-case bracket convergence.
    for iter in 0..76 {
        let span = high - low;
        let tol_rel = high * 1.0e-7;
        if span * slope <= tol_v && span <= tol_rel {
            break;
        }
        let mut mid = 0.5 * (low + high);
        let mut used_secant = false;
        if iter < 24 && (iter & 3) != 3 && w_lo <= 0.0 && w_hi >= 0.0 {
            let denom = w_hi - w_lo;
            if denom > 0.0 && denom.is_finite() {
                let frac = -w_lo / denom;
                if frac.is_finite() {
                    let tol = if slope > 0.0 {
                        min_f64(tol_rel, tol_v / slope)
                    } else {
                        tol_rel
                    };
                    let min_step = min_f64(0.05 * span, max_f64(0.5 * tol, 1.0e-12 * span));
                    let candidate = low + span * frac;
                    let clamped = min_f64(max_f64(candidate, low + min_step), high - min_step);
                    if clamped > low && clamped < high {
                        mid = clamped;
                        used_secant = true;
                    }
                }
            }
        }
        if !(mid > low && mid < high) {
            break;
        }
        let rhs = sign * f64::from(demand(sign * mid));
        let g = mid - rhs;
        if g == 0.0 {
            low = mid;
            break;
        }
        if mid <= rhs {
            low = mid;
            w_lo = g;
            if used_secant && last_side == -1 {
                w_hi *= 0.5;
            }
            last_side = if used_secant { -1 } else { 0 };
        } else {
            high = mid;
            w_hi = g;
            if used_secant && last_side == 1 {
                w_lo *= 0.5;
            }
            last_side = if used_secant { 1 } else { 0 };
        }
    }
    // Keep the narrowed impulse on the zero side of the root as well.
    sign as f32 * narrow_down_f32(low)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::SlipCurve;
    use core::cell::Cell;

    fn reference_bisection(
        zero_slip: f64,
        slope: f64,
        speed: f32,
        peak: f32,
        demand: impl Fn(f64) -> f32,
    ) -> f32 {
        let free = f64::from(demand(0.0));
        let sign = if free < 0.0 { -1.0 } else { 1.0 };
        let mut low = 0.0;
        let mut high = max_f64(0.0, min_f64(f64::from(peak), sign * zero_slip));
        for _ in 0..52 {
            if (high - low) * slope <= f64::from(speed) * 1.0e-7 && high - low <= high * 1.0e-7 {
                break;
            }
            let mid = 0.5 * (low + high);
            if mid <= sign * f64::from(demand(sign * mid)) {
                low = mid;
            } else {
                high = mid;
            }
        }
        sign as f32 * narrow_down_f32(low)
    }

    #[test]
    fn illinois_brush_impulse_matches_bisection_with_fewer_evaluations() {
        let curves = [
            SlipCurve {
                peak: 1.0,
                peak_slip: 0.12,
                sliding: 0.72,
                slide_slip: 0.45,
            },
            SlipCurve {
                peak: 1.0,
                peak_slip: 0.10,
                sliding: 1.0,
                slide_slip: 0.50,
            },
        ];
        let mut illinois_evals = 0u32;
        let mut bisection_evals = 0u32;
        let mut cases = 0u32;
        for curve in curves {
            for &lat_speed in &[-18.0f64, -4.5, -0.4, 0.0, 0.35, 3.2, 14.0] {
                for &peak in &[0.0f32, 25.0, 220.0, 1800.0] {
                    let ref_speed = 8.0f32;
                    let lateral = 0.008f64;
                    let zero_slip = -lat_speed / lateral;
                    let eval = |j: f64| {
                        let speed = (lat_speed + lateral * j) as f32;
                        if speed == 0.0 {
                            0.0
                        } else {
                            peak * response(curve, 12.0, -atan2(speed, ref_speed))
                        }
                    };
                    let c_fast = Cell::new(0u32);
                    let fast = brush_impulse(zero_slip, lateral, ref_speed, peak, |j| {
                        c_fast.set(c_fast.get() + 1);
                        eval(j)
                    });
                    let c_ref = Cell::new(0u32);
                    let exact = reference_bisection(zero_slip, lateral, ref_speed, peak, |j| {
                        c_ref.set(c_ref.get() + 1);
                        eval(j)
                    });
                    let tol = max_f32(1.0e-5, abs_f32(exact) * 2.0e-6);
                    assert!(
                        abs_f32(fast - exact) <= tol,
                        "mismatch for speed={lat_speed} peak={peak} sliding={}: fast={fast} exact={exact}",
                        curve.sliding
                    );
                    if peak > 0.0 && lat_speed != 0.0 {
                        illinois_evals += c_fast.get();
                        bisection_evals += c_ref.get();
                        cases += 1;
                    }
                }
            }
        }
        // Illinois should cut evaluations by > 60% compared to pure bisection.
        assert!(
            illinois_evals * 3 < bisection_evals,
            "expected large reduction over {cases} cases: illinois={illinois_evals}, bisection={bisection_evals}"
        );
    }
}
