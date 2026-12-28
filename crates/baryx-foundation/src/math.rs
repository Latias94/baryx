//! Deterministic arithmetic and coordinates relative to a wide anchor.
pub use verim::math::*;

#[inline]
fn two_sum_f64(a: f64, b: f64) -> (f64, f64) {
    let sum = a + b;
    let b_hi = sum - a;
    (sum, (a - (sum - b_hi)) + (b - b_hi))
}

/// Add three finite terms, retaining the rounding errors of both additions.
/// As with TwoSum, the intermediate sums must not overflow.
#[inline]
pub fn compensated_sum3_f64(a: f64, b: f64, c: f64) -> f64 {
    let (ab, e1) = two_sum_f64(a, b);
    let (sum, e2) = two_sum_f64(ab, c);
    canonicalize_zero_f64(sum + (e1 + e2))
}

/// Add four finite terms, retaining the rounding errors across all pair cancellations.
/// As with TwoSum, the intermediate sums must not overflow.
#[inline]
pub fn compensated_sum4_f64(a: f64, b: f64, c: f64, d: f64) -> f64 {
    let (ab, e1) = two_sum_f64(a, b);
    let (cd, e2) = two_sum_f64(c, d);
    let (sum, e3) = two_sum_f64(ab, cd);
    let (e12, e4) = two_sum_f64(e1, e2);
    let (e, _) = two_sum_f64(e12, e3);
    canonicalize_zero_f64(sum + (e + e4))
}

/// Compute `body_pos + rotated_offset - anchor` without losing a small term to cancellation.
#[inline]
pub fn compensated_offset_2d(body_pos: DVec2, rotated_offset: Vec2, anchor: DVec2) -> DVec2 {
    DVec2::new(
        compensated_sum3_f64(body_pos.x, f64::from(rotated_offset.x), -anchor.x),
        compensated_sum3_f64(body_pos.y, f64::from(rotated_offset.y), -anchor.y),
    )
}

/// Compute `body_pos + rotated_offset - anchor` without losing a small term to cancellation.
#[inline]
pub fn compensated_offset_3d(body_pos: DVec3, rotated_offset: Vec3, anchor: DVec3) -> DVec3 {
    DVec3::new(
        compensated_sum3_f64(body_pos.x, f64::from(rotated_offset.x), -anchor.x),
        compensated_sum3_f64(body_pos.y, f64::from(rotated_offset.y), -anchor.y),
        compensated_sum3_f64(body_pos.z, f64::from(rotated_offset.z), -anchor.z),
    )
}

/// Compute `origin + offset_a + offset_b - anchor` without pre-rounding any cancelling pair.
#[inline]
pub fn compensated_offset2_3d(
    origin: DVec3,
    offset_a: Vec3,
    offset_b: Vec3,
    anchor: DVec3,
) -> DVec3 {
    DVec3::new(
        compensated_sum4_f64(
            origin.x,
            f64::from(offset_a.x),
            f64::from(offset_b.x),
            -anchor.x,
        ),
        compensated_sum4_f64(
            origin.y,
            f64::from(offset_a.y),
            f64::from(offset_b.y),
            -anchor.y,
        ),
        compensated_sum4_f64(
            origin.z,
            f64::from(offset_a.z),
            f64::from(offset_b.z),
            -anchor.z,
        ),
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    const LARGE: f64 = (1_u64 << 54) as f64;

    #[test]
    fn planar_offset_preserves_small_anchor_and_small_offset() {
        assert_eq!(
            compensated_offset_2d(
                DVec2::new(-LARGE, LARGE),
                Vec2::new(LARGE as f32, 1.),
                DVec2::new(1., LARGE),
            ),
            DVec2::new(-1., 1.)
        );
    }

    #[test]
    fn spatial_offset_preserves_each_small_term() {
        assert_eq!(
            compensated_offset_3d(
                DVec3::new(-LARGE, LARGE, 3.),
                Vec3::new(LARGE as f32, 1., LARGE as f32),
                DVec3::new(1., LARGE, LARGE),
            ),
            DVec3::new(-1., 1., 3.)
        );
        assert_eq!(
            compensated_offset2_3d(
                DVec3::new(LARGE, LARGE, LARGE),
                Vec3::new(-(LARGE as f32), 1., 0.),
                Vec3::new(1., 0., 1.),
                DVec3::new(1., LARGE, LARGE),
            ),
            DVec3::new(0., 1., 1.)
        );
    }
}
