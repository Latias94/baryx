use super::*;

pub(super) fn wrap(x: f32) -> f32 {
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
pub(super) fn clamp_disk_2d(x: f32, y: f32, cap: f32) -> (f32, f32) {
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
pub(super) fn hinge_frame_for_axis(q: Quat, free_axis: usize) -> Quat {
    match free_axis {
        0 => q,
        1 => q * Quat::from_axis_angle(Vec3::Z, core::f32::consts::FRAC_PI_2),
        _ => q * Quat::from_axis_angle(Vec3::Y, -core::f32::consts::FRAC_PI_2),
    }
}
pub(super) fn apply(a: &mut Rigid, b: &mut Rigid, ra: Vec3, rb: Vec3, p: Vec3) {
    a.impulse(ra, -p);
    b.impulse(rb, p);
}
pub(super) fn torque(a: &mut Rigid, b: &mut Rigid, p: Vec3) {
    a.state.ang_vel -= a.inv_i.mul_vec3(p);
    b.state.ang_vel += b.inv_i.mul_vec3(p);
}

pub(super) fn swing_cone_axis(
    qa: Quat,
    twist_to_world: Quat,
    q_swing: Quat,
    st: SwingTwistJoint3d,
) -> Vec3 {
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
pub(super) fn solve_angular_pair_2x2(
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
pub(super) fn locked_swing_error(component: f32, w: f32) -> f32 {
    let u = clamp_f32(component, -1.0, 1.0);
    let scale = sqrt_f32(max_f32(0.0, 1.0 - u * u));
    2.0 * asin(u) * if scale > w { w / scale } else { 1.0 }
}

#[allow(clippy::too_many_arguments)]
pub(super) fn solve_angular_bilateral(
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
pub(super) fn solve_angular_limit(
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
    compliant: bool,
) {
    let (lower, upper) = limit_gaps(angle, lo_angle, hi_angle, true);
    let speed = axis.dot(b.state.ang_vel - a.state.ang_vel);
    let mut speculative = false;
    let (error, lo, hi, target) = if lower >= 0.0 && upper <= 0.0 {
        if warm {
            *cache = 0.0;
            return;
        }
        if compliant {
            torque(a, b, axis * -core::mem::take(cache));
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
pub(super) fn from_locked_linear(axes: &mut [JointAxis3d], q: Quat) -> [Vec3; 3] {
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
pub(super) fn limit_gaps(x: f32, l: f32, u: f32, angular: bool) -> (f32, f32) {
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
pub(super) fn log_gradient(r: Vec3, e: Vec3) -> Vec3 {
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
// Unit gradients of the three atan2 coordinates under a left increment.
// For swing = (0,y,z,w), the twist gradient is (w,z,-y)/w. The Y and Z
// gradients are the swung basis vectors divided by w²+y² and w²+z².
// Scale the errors instead of the axes so cached impulses stay in N m s.
pub(super) fn coordinate_axis(qa: Quat, swing: Quat, e: Vec3) -> (Vec3, f32) {
    let d = swing.w * swing.w;
    let scale = if e == Vec3::X {
        swing.w
    } else if e == Vec3::Y {
        d + swing.y * swing.y
    } else {
        d + swing.z * swing.z
    };
    // At opposite poles the swing plane is undefined. Blend the frame (not
    // opposing basis vectors) to identity and fade out the ambiguous bias.
    let (frame, scale) = if d < 1e-6 {
        let t = d * 1e6;
        let weight = t * t * (3. - 2. * t);
        let frame = Quat::from_xyzw(
            0.,
            swing.y * weight,
            swing.z * weight,
            1. - weight + swing.w * weight,
        )
        .normalize();
        (frame, scale * weight)
    } else {
        (swing, scale)
    };
    let axis = if e == Vec3::X {
        Vec3::new(frame.w, frame.z, -frame.y)
    } else {
        frame.rotate(e)
    };
    (qa.rotate(axis), scale)
}
#[cfg(test)]
pub(super) fn twist_gradient(q: Quat, e: Vec3) -> Vec3 {
    let v = Vec3::new(q.x, q.y, q.z);
    let t = v.dot(e);
    let den = q.w * q.w + t * t;
    if den <= 1e-12 {
        return Vec3::ZERO;
    }
    (e * (q.w * q.w) + v.cross(e) * q.w + v * t) * (1. / den)
}
pub(super) fn bounded(v: Vec3, cap: f32) -> Vec3 {
    let a = v.abs();
    let scale = max_f32(a.x, max_f32(a.y, a.z));
    if scale == 0. {
        return Vec3::ZERO;
    }
    let unit = v * (1. / scale);
    let bound = cap / unit.length();
    if scale > bound { unit * bound } else { v }
}
pub(super) fn basis_quat_from_twist_plane(twist: Vec3, plane: Vec3) -> Quat {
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
