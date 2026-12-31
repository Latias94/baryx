//! Deterministic 2D velocity, rotation, position, and sweep integration kernels.

use super::*;

/// Deterministic trig-free 2D rotation integration (Box2D v3 `b2IntegrateRotation`),
/// normalized scale-invariantly so extreme finite `delta_angle` never overflows `c*c + s*s` to `NaN`.
#[inline(always)]
pub(crate) fn integrate_rotation_2d(q: Rot2, delta_angle: f32) -> Rot2 {
    if !delta_angle.is_finite() {
        return Rot2 {
            cos: f32::NAN,
            sin: f32::NAN,
        };
    }
    let c = q.cos - (delta_angle * q.sin);
    let s = q.sin + (delta_angle * q.cos);
    let m = max_f32(abs_f32(c), abs_f32(s));
    if !m.is_finite() {
        // Re-evaluate scaled by `1 / |delta_angle|` when `delta_angle` itself overflowed `q`.
        let inv = 1.0 / abs_f32(delta_angle);
        let cs = q.cos * inv - (delta_angle * inv) * q.sin;
        let ss = q.sin * inv + (delta_angle * inv) * q.cos;
        let len = sqrt_f32((cs * cs) + (ss * ss));
        return if len > 1.0e-20 {
            let k = 1.0 / len;
            Rot2 {
                cos: cs * k,
                sin: ss * k,
            }
        } else {
            Rot2::IDENTITY
        };
    }
    if m > 1.0e15 {
        let inv_m = 1.0 / m;
        let cs = c * inv_m;
        let ss = s * inv_m;
        let inv = 1.0 / sqrt_f32((cs * cs) + (ss * ss));
        return Rot2 {
            cos: cs * inv,
            sin: ss * inv,
        };
    }
    let len = sqrt_f32((c * c) + (s * s));
    if len > 1.0e-20 {
        let inv = 1.0 / len;
        Rot2 {
            cos: c * inv,
            sin: s * inv,
        }
    } else {
        Rot2::IDENTITY
    }
}

#[inline(always)]
fn clamp_linear_speed_2d(v: Vec2, max_speed: f32) -> Vec2 {
    if !v.is_finite() {
        return v;
    }
    let m = max_f32(abs_f32(v.x), abs_f32(v.y));
    // Leave near-FLT_MAX numeric-overflow bombs untouched so the quarantine firewall catches them,
    // while clamping all physical and extreme-squeeze velocities smoothly to `max_speed`.
    if m <= max_speed * 0.707_106_77 || m > 1.0e35 {
        return v;
    }
    let inv_m = 1.0 / m;
    let sx = v.x * inv_m;
    let sy = v.y * inv_m;
    let norm = sqrt_f32((sx * sx) + (sy * sy));
    if m * norm > max_speed {
        let scale = max_speed / norm;
        Vec2::new(sx * scale, sy * scale)
    } else {
        v
    }
}

#[inline(always)]
fn clamp_angular_speed_2d(w: f32, max_ang_speed: f32) -> f32 {
    if !w.is_finite() {
        return w;
    }
    clamp_f32(w, -max_ang_speed, max_ang_speed)
}

#[inline(always)]
pub(crate) fn integrate_velocity_2d(st: &mut BodyState2d, b: &BodyData2d, gravity: Vec2, h: f32) {
    VelocityStep::new(b, gravity, h).apply(st);
}

#[derive(Clone, Copy, Debug, Default)]
pub(super) struct VelocityStep {
    lin_damp: f32,
    ang_damp: f32,
    dv: Vec2,
    dw: f32,
    locks: crate::body::LockedAxes2d,
    pub limits: (f32, f32),
    pub sweep_threshold: f32,
    pub sweep_extent: f32,
}
impl VelocityStep {
    #[inline]
    pub(super) fn new(b: &BodyData2d, gravity: Vec2, h: f32) -> Self {
        let lin_damp = if b.linear_damping > 0.0 {
            1.0 / (1.0 + (h * b.linear_damping))
        } else {
            1.0
        };
        let ang_damp = if b.angular_damping > 0.0 {
            1.0 / (1.0 + (h * b.angular_damping))
        } else {
            1.0
        };
        let dv = if b.inv_mass > 0.0 {
            (b.force * (h * b.inv_mass)) + (gravity * (h * b.gravity_scale))
        } else {
            Vec2::ZERO
        };
        let dw = (h * b.inv_inertia) * b.torque;
        Self {
            lin_damp,
            ang_damp,
            dv,
            dw,
            locks: b.linear_locks,
            limits: b.velocity_limits,
            sweep_threshold: b.sweep_threshold,
            sweep_extent: b.sweep_extent,
        }
    }
    #[inline(always)]
    pub(super) fn apply(self, st: &mut BodyState2d) {
        st.lin_vel = self
            .locks
            .mask(((st.lin_vel * self.lin_damp) + self.dv).flush_subnormal());
        st.ang_vel = flush_subnormal_f32((st.ang_vel * self.ang_damp) + self.dw);
        limit_velocity(st, self.limits);
    }
}

#[inline]
pub(crate) fn apply_limits(st: &mut BodyState2d, b: &BodyData2d) {
    limit_velocity(st, b.velocity_limits);
}
#[inline(always)]
pub(super) fn limit_velocity(st: &mut BodyState2d, limits: (f32, f32)) {
    if limits != BodyData2d::UNLIMITED {
        st.lin_vel = clamp_linear_speed_2d(st.lin_vel, limits.0).flush_subnormal();
        st.ang_vel = flush_subnormal_f32(clamp_angular_speed_2d(st.ang_vel, limits.1));
    }
}

#[inline(always)]
pub(crate) fn integrate_position_2d(st: &mut BodyState2d, h: f32) -> f32 {
    st.delta_pos += st.lin_vel * h;
    let dw = h * st.ang_vel;
    st.delta_rot = integrate_rotation_2d(st.delta_rot, dw);
    dw
}

#[inline(always)]
pub(super) fn integrate_dynamic_position_2d(
    st: &mut BodyState2d,
    travel: &mut f32,
    h: f32,
    max_ang_speed: f32,
) {
    st.lin_vel = clamp_linear_speed_2d(st.lin_vel, MAX_LINEAR_SPEED_2D);
    st.ang_vel = clamp_angular_speed_2d(st.ang_vel, max_ang_speed);
    integrate_sweep_2d(st, travel, h);
}

#[inline(always)]
pub(super) fn integrate_sweep_2d(st: &mut BodyState2d, travel: &mut f32, h: f32) {
    let dw = integrate_position_2d(st, h);
    if dw != 0. {
        let arc = baryx_foundation::math::atan2(dw, 1.);
        *travel += abs_f32(arc);
        st.signed_angle += arc;
    }
}

/// Limits specific to a body have already been applied by the caller.
pub(super) struct PositionKernel<'a> {
    pub states: &'a mut [BodyState2d],
    pub travel: &'a mut [f32],
    pub fast: &'a [bool],
    pub sweep: Option<&'a [VelocityStep]>,
    pub h: f32,
    pub normal: f32,
    pub bullet: f32,
}
impl SimdDispatch for PositionKernel<'_> {
    type Output = bool;
    #[inline(always)]
    fn call<S: Simd>(self, s: S) -> bool {
        let mut fast_static = false;
        let h = s.splat_f32(self.h);
        let one = s.splat_f32(1.);
        for (k, states) in self.states.chunks_mut(S::LANES).enumerate() {
            let start = k * S::LANES;
            let travel = &mut self.travel[start..][..states.len()];
            let limit = |i: usize| {
                if self.fast[start + i] {
                    self.bullet
                } else {
                    self.normal
                }
            };
            let check = |i: usize, st: &BodyState2d, angle: f32| {
                self.sweep.is_some_and(|steps| {
                    let step = &steps[start + i];
                    st.delta_pos.length() + min_f32(2., angle) * step.sweep_extent
                        > step.sweep_threshold
                })
            };
            // Preserve the scalar scaling, clamp and quarantine paths. The
            // ordinary branch never changes either velocity.
            if states.len() == S::LANES
                && states.iter().enumerate().all(|(i, v)| {
                    let bound = MAX_LINEAR_SPEED_2D * 0.707_106_77;
                    abs_f32(v.lin_vel.x) <= bound
                        && abs_f32(v.lin_vel.y) <= bound
                        && abs_f32(v.ang_vel) <= limit(i)
                        && v.ang_vel.is_finite()
                })
            {
                macro_rules! gather { ($($field:ident).+) => {{
                    let mut a = [0.; WIDE];
                    for i in 0..S::LANES { a[i]=states[i].$($field).+; }
                    s.load_f32s(&a)
                }} }
                let dw = s.mul(h, gather!(ang_vel));
                let idle = s.cmp_eq(dw, s.splat_f32(0.));
                let c = gather!(delta_rot.cos);
                let sn = gather!(delta_rot.sin);
                let x = s.sub(c, s.mul(dw, sn));
                let y = s.add(sn, s.mul(dw, c));
                let len = s.sqrt(s.add(s.mul(x, x), s.mul(y, y)));
                let regular = s.mask_and(
                    s.cmp_gt(len, s.splat_f32(1e-20)),
                    s.cmp_le(len, s.splat_f32(1e15)),
                );
                if !s.any_true(s.mask_not(regular)) {
                    let inv = s.div(one, len);
                    macro_rules! scatter { ($v:expr,$($field:ident).+) => {{
                        let mut a = [0.; WIDE]; s.store_f32s($v,&mut a);
                        for i in 0..S::LANES { states[i].$($field).+ = a[i]; }
                    }} }
                    if s.any_true(s.mask_not(idle)) {
                        let arc = baryx_foundation::math::atan2_simd(s, dw, one);
                        let angle = gather!(signed_angle);
                        let path = s.load_f32s(travel);
                        s.store_f32s(s.select(idle, path, s.add(path, s.abs(arc))), travel);
                        scatter!(s.select(idle, angle, s.add(angle, arc)), signed_angle);
                    }
                    scatter!(s.mul(x, inv), delta_rot.cos);
                    scatter!(s.mul(y, inv), delta_rot.sin);
                    scatter!(
                        s.add(gather!(delta_pos.x), s.mul(gather!(lin_vel.x), h)),
                        delta_pos.x
                    );
                    let y = s.add(gather!(delta_pos.y), s.mul(gather!(lin_vel.y), h));
                    let mut ys = [0.; WIDE];
                    s.store_f32s(y, &mut ys);
                    for i in 0..S::LANES {
                        states[i].delta_pos.y = ys[i];
                        fast_static = fast_static || check(i, &states[i], travel[i]);
                    }
                    continue;
                }
            }
            for (i, st) in states.iter_mut().enumerate() {
                integrate_dynamic_position_2d(st, &mut travel[i], self.h, limit(i));
                fast_static = fast_static || check(i, st, travel[i]);
            }
        }
        fast_static
    }
}
