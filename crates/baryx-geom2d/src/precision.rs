//! Double-precision intermediates for cancellation-sensitive geometric predicates.
use baryx_foundation::math::{Aabb2, DVec2, Vec2, narrow_down_f32, narrow_up_f32};

pub(crate) fn outward(lo: DVec2, hi: DVec2, dx: f64, dy: f64) -> Aabb2 {
    Aabb2::new(
        Vec2::new(narrow_down_f32(lo.x - dx), narrow_down_f32(lo.y - dy)),
        Vec2::new(narrow_up_f32(hi.x + dx), narrow_up_f32(hi.y + dy)),
    )
}

pub(crate) fn wide(v: Vec2) -> DVec2 {
    DVec2::new(v.x as f64, v.y as f64)
}

pub(crate) trait Vector64: Sized {
    fn sub(self, rhs: Self) -> Self;
    fn add(self, rhs: Self) -> Self;
    fn scale(self, k: f64) -> Self;
    fn dot(self, rhs: Self) -> f64;
    fn cross(self, rhs: Self) -> f64;
    fn norm2(self) -> f64;
    fn narrow(self) -> Vec2;
}
impl Vector64 for DVec2 {
    fn sub(self, v: Self) -> Self {
        Self::new(self.x - v.x, self.y - v.y)
    }
    fn add(self, v: Self) -> Self {
        Self::new(self.x + v.x, self.y + v.y)
    }
    fn scale(self, k: f64) -> Self {
        Self::new(self.x * k, self.y * k)
    }
    fn dot(self, v: Self) -> f64 {
        self.x * v.x + self.y * v.y
    }
    fn cross(self, v: Self) -> f64 {
        self.x * v.y - self.y * v.x
    }
    fn norm2(self) -> f64 {
        self.dot(self)
    }
    fn narrow(self) -> Vec2 {
        self.sub_to_f32(Self::ZERO).flush_subnormal()
    }
}
