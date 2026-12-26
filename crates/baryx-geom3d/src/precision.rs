//! Double-precision intermediates for cancellation-sensitive geometric predicates.
use baryx_foundation::math::{
    Aabb3, DVec3, Quat, Vec3, clamp_f64, narrow_down_f32, narrow_up_f32, sqrt_f32,
};

pub(crate) fn wide(v: Vec3) -> DVec3 {
    DVec3::new(v.x as f64, v.y as f64, v.z as f64)
}

pub(crate) fn narrow(v: DVec3) -> Vec3 {
    v.sub_to_f32(DVec3::ZERO).flush_subnormal()
}

pub(crate) fn unit(v: DVec3) -> Vec3 {
    let len = sqrt(v.length_squared());
    if len > 0.0 {
        narrow(v * (1.0 / len))
    } else {
        Vec3::ZERO
    }
}

// Scale by an even power of two to keep the Route-A seed in [1, 4), even
// for squared areas outside the f32 range. Two Newton steps recover f64 precision.
pub(crate) fn sqrt(x: f64) -> f64 {
    if x == 0.0 || !x.is_finite() {
        return x;
    }
    let exp = ((x.to_bits() >> 52) as i32 - 1023) >> 1;
    let scale = f64::from_bits(((exp + 1023) as u64) << 52);
    let scaled = if exp >= -511 {
        let inv_scale2 = f64::from_bits(((-2 * exp + 1023) as u64) << 52);
        x * inv_scale2
    } else {
        let inv_scale = f64::from_bits(((-exp + 1023) as u64) << 52);
        (x * inv_scale) * inv_scale
    };
    let mut y = scale * sqrt_f32(scaled as f32) as f64;
    for _ in 0..2 {
        y = (y + x / y) * 0.5;
    }
    y
}

pub(crate) fn rotate(q: Quat, v: DVec3) -> DVec3 {
    let axis = wide(Vec3::new(q.x, q.y, q.z));
    let t = axis.cross(v) * 2.;
    v + t * (q.w as f64) + axis.cross(t)
}

pub(crate) fn outward(lo: DVec3, hi: DVec3) -> Aabb3 {
    Aabb3::new(
        Vec3::new(
            narrow_down_f32(lo.x),
            narrow_down_f32(lo.y),
            narrow_down_f32(lo.z),
        ),
        Vec3::new(
            narrow_up_f32(hi.x),
            narrow_up_f32(hi.y),
            narrow_up_f32(hi.z),
        ),
    )
}

pub(crate) fn closest_segment(a: DVec3, b: DVec3, p: DVec3) -> DVec3 {
    let ab = b - a;
    if ab.length_squared() == 0. {
        return a;
    }
    a + ab * clamp_f64((p - a).dot(ab) / ab.length_squared(), 0., 1.)
}

// atan(t) = t - t³ tail(t²). After octant reduction |t| <= sqrt(2)-1,
// so the first omitted term is below 2e-17. No platform trigonometry.
pub(crate) fn atan_tail(t2: f64) -> f64 {
    let mut sum = 0.;
    for i in (1..=20).rev() {
        sum = 1. / (2 * i + 1) as f64 - t2 * sum;
    }
    sum
}
