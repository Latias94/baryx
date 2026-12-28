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
    st.lin_vel = b
        .linear_locks
        .mask(((st.lin_vel * lin_damp) + dv).flush_subnormal());
    st.ang_vel = flush_subnormal_f32((st.ang_vel * ang_damp) + dw);
    apply_limits(st, b);
}

#[inline]
pub(crate) fn apply_limits(st: &mut BodyState2d, b: &BodyData2d) {
    if b.velocity_limits != BodyData2d::UNLIMITED {
        st.lin_vel = clamp_linear_speed_2d(st.lin_vel, b.velocity_limits.0).flush_subnormal();
        st.ang_vel = flush_subnormal_f32(clamp_angular_speed_2d(st.ang_vel, b.velocity_limits.1));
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
