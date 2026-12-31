//! Double-precision intermediates for cancellation-sensitive geometric predicates.
use baryx_foundation::math::{Aabb2, DVec2, Vec2, narrow_down_f32, narrow_up_f32};

pub(crate) fn outward(lo: DVec2, hi: DVec2, dx: f64, dy: f64) -> Aabb2 {
    // Adding positive zero clears the sign of zero without changing the bounds.
    Aabb2::new(
        Vec2::new(narrow_down_f32(lo.x - dx), narrow_down_f32(lo.y - dy)) + Vec2::ZERO,
        Vec2::new(narrow_up_f32(hi.x + dx), narrow_up_f32(hi.y + dy)) + Vec2::ZERO,
    )
}

pub(crate) fn wide(v: Vec2) -> DVec2 {
    DVec2::new(v.x as f64, v.y as f64)
}

#[inline(always)]
pub(crate) fn narrow(v: DVec2) -> Vec2 {
    v.sub_to_f32(DVec2::ZERO).flush_subnormal()
}
