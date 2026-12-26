//! Route-A `#[repr(C)]` deterministic POD math value types (ADR-0001, ADR-0002).

use core::ops::{Add, AddAssign, Mul, Neg, Sub, SubAssign};

use super::scalar::{
    SUBNORMAL_FLUSH_THRESHOLD, abs_f32, abs_f64, canonicalize_zero_f32, flush_subnormal_f32,
    lerp_f32, max_f32, min_f32, narrow_down_f32, narrow_up_f32, sqrt_f32, sqrt_f32_nonneg,
};
use super::trig::{acos, atan2, sin_cos, sin_cos_first_quadrant, slerp_sines};

#[cold]
fn scaled_length<const N: usize>(components: [f32; N]) -> f32 {
    let scale = components.map(abs_f32).into_iter().fold(0.0, max_f32);
    if scale == 0.0 {
        return 0.0;
    }
    let sq = components.into_iter().fold(0.0, |sum, x| {
        let y = x / scale;
        sum + y * y
    });
    scale * sqrt_f32_nonneg(sq)
}

/// 2D single-precision vector (`#[repr(C)]` layout matching `glam::Vec2`).
#[repr(C)]
#[derive(Copy, Clone, Debug, Default, PartialEq)]
#[cfg_attr(feature = "bytemuck", derive(bytemuck::Pod, bytemuck::Zeroable))]
pub struct Vec2 {
    /// X coordinate.
    pub x: f32,
    /// Y coordinate.
    pub y: f32,
}

impl Vec2 {
    /// Zero vector `(0.0, 0.0)`.
    pub const ZERO: Self = Self { x: 0.0, y: 0.0 };
    /// All-ones vector `(1.0, 1.0)`.
    pub const ONE: Self = Self { x: 1.0, y: 1.0 };
    /// Unit `+X` axis.
    pub const X: Self = Self { x: 1.0, y: 0.0 };
    /// Unit `+Y` axis.
    pub const Y: Self = Self { x: 0.0, y: 1.0 };

    /// Creates a new 2D vector.
    #[inline(always)]
    pub const fn new(x: f32, y: f32) -> Self {
        Self { x, y }
    }

    /// Broadcasts `v` across both lanes.
    #[inline(always)]
    pub const fn splat(v: f32) -> Self {
        Self { x: v, y: v }
    }

    /// Canonical dot product `(a.x * b.x) + (a.y * b.y)`.
    #[inline(always)]
    pub fn dot(self, rhs: Self) -> f32 {
        (self.x * rhs.x) + (self.y * rhs.y)
    }

    /// 2D scalar cross product `(a.x * b.y) - (a.y * b.x)`.
    #[inline(always)]
    pub fn perp_dot(self, rhs: Self) -> f32 {
        (self.x * rhs.y) - (self.y * rhs.x)
    }

    /// Squared Euclidean length.
    #[inline(always)]
    pub fn length_squared(self) -> f32 {
        self.dot(self)
    }

    /// Exact IEEE-754 Euclidean length.
    #[inline(always)]
    pub fn length(self) -> f32 {
        let sq = self.length_squared();
        if sq.is_normal() || !self.is_finite() {
            return sqrt_f32(sq);
        }
        scaled_length([self.x, self.y])
    }

    /// Returns a unit vector or [`Self::ZERO`] when length is at or below `1e-20`.
    #[inline(always)]
    pub fn normalize_or_zero(self) -> Self {
        let len_sq = self.length_squared();
        if len_sq > SUBNORMAL_FLUSH_THRESHOLD && len_sq < f32::INFINITY {
            return self * (1.0 / sqrt_f32_nonneg(len_sq));
        }
        let packed = Self::normalize_slow_factors(self.x, self.y);
        if packed == 0 {
            return Self::ZERO;
        }
        let scale = f32::from_bits(packed as u32);
        let inv_len = f32::from_bits((packed >> 32) as u32);
        Self::new(
            flush_subnormal_f32((self.x / scale) * inv_len),
            flush_subnormal_f32((self.y / scale) * inv_len),
        )
    }

    #[cold]
    #[inline(never)]
    fn normalize_slow_factors(x: f32, y: f32) -> u64 {
        let scale = max_f32(abs_f32(x), abs_f32(y));
        if !(x.is_finite() && y.is_finite()) || scale == 0.0 {
            return 0;
        }
        // Divide directly: the reciprocal of a near-MAX scale can be subnormal.
        let scaled = Self::new(x / scale, y / scale);
        let len = sqrt_f32_nonneg(scaled.length_squared());
        if scale <= SUBNORMAL_FLUSH_THRESHOLD / len {
            return 0;
        }
        let inv_len = 1.0 / len;
        u64::from(scale.to_bits()) | (u64::from(inv_len.to_bits()) << 32)
    }

    /// Component-wise deterministic minimum.
    #[inline(always)]
    pub fn min(self, rhs: Self) -> Self {
        Self::new(min_f32(self.x, rhs.x), min_f32(self.y, rhs.y))
    }

    /// Interpolates component-wise with [lerp_f32], preserving exact endpoints.
    #[inline]
    pub fn lerp(self, rhs: Self, t: f32) -> Self {
        Self::new(lerp_f32(self.x, rhs.x, t), lerp_f32(self.y, rhs.y, t))
    }

    /// Component-wise deterministic maximum.
    #[inline(always)]
    pub fn max(self, rhs: Self) -> Self {
        Self::new(max_f32(self.x, rhs.x), max_f32(self.y, rhs.y))
    }

    /// Component-wise sign-bit-clear absolute value.
    #[inline(always)]
    pub const fn abs(self) -> Self {
        Self::new(abs_f32(self.x), abs_f32(self.y))
    }

    /// Flushes subnormal components (`< 1e-20`) to `+0.0`.
    #[inline(always)]
    pub fn flush_subnormal(self) -> Self {
        Self::new(flush_subnormal_f32(self.x), flush_subnormal_f32(self.y))
    }

    /// Returns `true` if both components are finite.
    #[inline(always)]
    pub fn is_finite(self) -> bool {
        self.x.is_finite() && self.y.is_finite()
    }
}

impl Add for Vec2 {
    type Output = Self;
    #[inline(always)]
    fn add(self, rhs: Self) -> Self {
        Self::new(self.x + rhs.x, self.y + rhs.y)
    }
}

impl AddAssign for Vec2 {
    #[inline(always)]
    fn add_assign(&mut self, rhs: Self) {
        self.x += rhs.x;
        self.y += rhs.y;
    }
}

impl Sub for Vec2 {
    type Output = Self;
    #[inline(always)]
    fn sub(self, rhs: Self) -> Self {
        Self::new(self.x - rhs.x, self.y - rhs.y)
    }
}

impl SubAssign for Vec2 {
    #[inline(always)]
    fn sub_assign(&mut self, rhs: Self) {
        self.x -= rhs.x;
        self.y -= rhs.y;
    }
}

impl Mul<f32> for Vec2 {
    type Output = Self;
    #[inline(always)]
    fn mul(self, rhs: f32) -> Self {
        Self::new(self.x * rhs, self.y * rhs)
    }
}

impl Neg for Vec2 {
    type Output = Self;
    #[inline(always)]
    fn neg(self) -> Self {
        Self::new(-self.x, -self.y)
    }
}

/// 3D single-precision vector (`#[repr(C)]` layout matching `glam::Vec3`).
#[repr(C)]
#[derive(Copy, Clone, Debug, Default, PartialEq)]
#[cfg_attr(feature = "bytemuck", derive(bytemuck::Pod, bytemuck::Zeroable))]
pub struct Vec3 {
    /// X coordinate.
    pub x: f32,
    /// Y coordinate.
    pub y: f32,
    /// Z coordinate.
    pub z: f32,
}

impl Vec3 {
    /// Zero vector `(0.0, 0.0, 0.0)`.
    pub const ZERO: Self = Self {
        x: 0.0,
        y: 0.0,
        z: 0.0,
    };
    /// All-ones vector `(1.0, 1.0, 1.0)`.
    pub const ONE: Self = Self {
        x: 1.0,
        y: 1.0,
        z: 1.0,
    };
    /// Unit `+X` axis.
    pub const X: Self = Self {
        x: 1.0,
        y: 0.0,
        z: 0.0,
    };
    /// Unit `+Y` axis.
    pub const Y: Self = Self {
        x: 0.0,
        y: 1.0,
        z: 0.0,
    };
    /// Unit `+Z` axis.
    pub const Z: Self = Self {
        x: 0.0,
        y: 0.0,
        z: 1.0,
    };

    /// Creates a new 3D vector.
    #[inline(always)]
    pub const fn new(x: f32, y: f32, z: f32) -> Self {
        Self { x, y, z }
    }

    /// Broadcasts `v` across all three lanes.
    #[inline(always)]
    pub const fn splat(v: f32) -> Self {
        Self { x: v, y: v, z: v }
    }

    /// Canonical left-associated dot product `((a.x * b.x) + (a.y * b.y)) + (a.z * b.z)`.
    #[inline(always)]
    pub fn dot(self, rhs: Self) -> f32 {
        ((self.x * rhs.x) + (self.y * rhs.y)) + (self.z * rhs.z)
    }

    /// Right-handed 3D cross product without FMA.
    #[inline(always)]
    pub fn cross(self, rhs: Self) -> Self {
        Self::new(
            (self.y * rhs.z) - (self.z * rhs.y),
            (self.z * rhs.x) - (self.x * rhs.z),
            (self.x * rhs.y) - (self.y * rhs.x),
        )
    }

    /// Squared Euclidean length.
    #[inline(always)]
    pub fn length_squared(self) -> f32 {
        self.dot(self)
    }

    /// Exact IEEE-754 Euclidean length.
    #[inline(always)]
    pub fn length(self) -> f32 {
        let sq = self.length_squared();
        if sq.is_normal() || !self.is_finite() {
            return sqrt_f32(sq);
        }
        scaled_length([self.x, self.y, self.z])
    }

    /// Returns a unit vector or [`Self::ZERO`] when length is at or below `1e-20`.
    #[inline(always)]
    pub fn normalize_or_zero(self) -> Self {
        let len_sq = self.length_squared();
        if len_sq > SUBNORMAL_FLUSH_THRESHOLD && len_sq < f32::INFINITY {
            return self * (1.0 / sqrt_f32_nonneg(len_sq));
        }
        let packed = Self::normalize_slow_factors(self.x, self.y, self.z);
        if packed == 0 {
            return Self::ZERO;
        }
        let scale = f32::from_bits(packed as u32);
        let inv_len = f32::from_bits((packed >> 32) as u32);
        Self::new(
            flush_subnormal_f32((self.x / scale) * inv_len),
            flush_subnormal_f32((self.y / scale) * inv_len),
            flush_subnormal_f32((self.z / scale) * inv_len),
        )
    }

    #[cold]
    #[inline(never)]
    fn normalize_slow_factors(x: f32, y: f32, z: f32) -> u64 {
        let scale = max_f32(max_f32(abs_f32(x), abs_f32(y)), abs_f32(z));
        if !(x.is_finite() && y.is_finite() && z.is_finite()) || scale == 0.0 {
            return 0;
        }
        // Divide directly: the reciprocal of a near-MAX scale can be subnormal.
        let scaled = Self::new(x / scale, y / scale, z / scale);
        let len = sqrt_f32_nonneg(scaled.length_squared());
        if scale <= SUBNORMAL_FLUSH_THRESHOLD / len {
            return 0;
        }
        let inv_len = 1.0 / len;
        u64::from(scale.to_bits()) | (u64::from(inv_len.to_bits()) << 32)
    }

    /// Component-wise deterministic minimum.
    #[inline(always)]
    pub fn min(self, rhs: Self) -> Self {
        Self::new(
            min_f32(self.x, rhs.x),
            min_f32(self.y, rhs.y),
            min_f32(self.z, rhs.z),
        )
    }

    /// Interpolates component-wise with [lerp_f32], preserving exact endpoints.
    #[inline]
    pub fn lerp(self, rhs: Self, t: f32) -> Self {
        Self::new(
            lerp_f32(self.x, rhs.x, t),
            lerp_f32(self.y, rhs.y, t),
            lerp_f32(self.z, rhs.z, t),
        )
    }

    /// Component-wise deterministic maximum.
    #[inline(always)]
    pub fn max(self, rhs: Self) -> Self {
        Self::new(
            max_f32(self.x, rhs.x),
            max_f32(self.y, rhs.y),
            max_f32(self.z, rhs.z),
        )
    }

    /// Component-wise sign-bit-clear absolute value.
    #[inline(always)]
    pub const fn abs(self) -> Self {
        Self::new(abs_f32(self.x), abs_f32(self.y), abs_f32(self.z))
    }

    /// Flushes subnormal components (`< 1e-20`) to `+0.0`.
    #[inline(always)]
    pub fn flush_subnormal(self) -> Self {
        Self::new(
            flush_subnormal_f32(self.x),
            flush_subnormal_f32(self.y),
            flush_subnormal_f32(self.z),
        )
    }

    /// Returns `true` if all three components are finite.
    #[inline(always)]
    pub fn is_finite(self) -> bool {
        self.x.is_finite() && self.y.is_finite() && self.z.is_finite()
    }
}

impl Add for Vec3 {
    type Output = Self;
    #[inline(always)]
    fn add(self, rhs: Self) -> Self {
        Self::new(self.x + rhs.x, self.y + rhs.y, self.z + rhs.z)
    }
}

impl AddAssign for Vec3 {
    #[inline(always)]
    fn add_assign(&mut self, rhs: Self) {
        self.x += rhs.x;
        self.y += rhs.y;
        self.z += rhs.z;
    }
}

impl Sub for Vec3 {
    type Output = Self;
    #[inline(always)]
    fn sub(self, rhs: Self) -> Self {
        Self::new(self.x - rhs.x, self.y - rhs.y, self.z - rhs.z)
    }
}

impl SubAssign for Vec3 {
    #[inline(always)]
    fn sub_assign(&mut self, rhs: Self) {
        self.x -= rhs.x;
        self.y -= rhs.y;
        self.z -= rhs.z;
    }
}

impl Mul<f32> for Vec3 {
    type Output = Self;
    #[inline(always)]
    fn mul(self, rhs: f32) -> Self {
        Self::new(self.x * rhs, self.y * rhs, self.z * rhs)
    }
}

impl Neg for Vec3 {
    type Output = Self;
    #[inline(always)]
    fn neg(self) -> Self {
        Self::new(-self.x, -self.y, -self.z)
    }
}

/// Four single-precision components in `(x, y, z, w)` order.
#[repr(C)]
#[derive(Copy, Clone, Debug, Default, PartialEq)]
#[cfg_attr(feature = "bytemuck", derive(bytemuck::Pod, bytemuck::Zeroable))]
pub struct Vec4 {
    /// X component.
    pub x: f32,
    /// Y component.
    pub y: f32,
    /// Z component.
    pub z: f32,
    /// W component.
    pub w: f32,
}

impl Vec4 {
    /// All-zero vector.
    pub const ZERO: Self = Self::splat(0.0);
    /// All-one vector.
    pub const ONE: Self = Self::splat(1.0);
    /// Unit X axis.
    pub const X: Self = Self::new(1.0, 0.0, 0.0, 0.0);
    /// Unit Y axis.
    pub const Y: Self = Self::new(0.0, 1.0, 0.0, 0.0);
    /// Unit Z axis.
    pub const Z: Self = Self::new(0.0, 0.0, 1.0, 0.0);
    /// Unit W axis.
    pub const W: Self = Self::new(0.0, 0.0, 0.0, 1.0);

    /// Creates a vector from four components.
    #[inline]
    pub const fn new(x: f32, y: f32, z: f32, w: f32) -> Self {
        Self { x, y, z, w }
    }

    /// Repeats `value` in all four components.
    #[inline]
    pub const fn splat(value: f32) -> Self {
        Self::new(value, value, value, value)
    }

    /// Appends a homogeneous component to a three-dimensional vector.
    #[inline]
    pub const fn extend(v: Vec3, w: f32) -> Self {
        Self::new(v.x, v.y, v.z, w)
    }

    /// Returns the first three components.
    #[inline]
    pub const fn truncate(self) -> Vec3 {
        Vec3::new(self.x, self.y, self.z)
    }

    /// Dot product with additions evaluated from X through W in order.
    #[inline]
    pub fn dot(self, rhs: Self) -> f32 {
        (((self.x * rhs.x) + (self.y * rhs.y)) + (self.z * rhs.z)) + (self.w * rhs.w)
    }

    /// Squared Euclidean length.
    #[inline]
    pub fn length_squared(self) -> f32 {
        self.dot(self)
    }

    /// Euclidean length.
    #[inline]
    pub fn length(self) -> f32 {
        let sq = self.length_squared();
        if sq.is_normal() || !self.is_finite() {
            return sqrt_f32(sq);
        }
        scaled_length([self.x, self.y, self.z, self.w])
    }

    /// Returns a unit vector, or [Self::ZERO] on non-finite input or length at most `1e-20`.
    #[inline]
    pub fn normalize_or_zero(self) -> Self {
        let len_sq = self.length_squared();
        if len_sq > SUBNORMAL_FLUSH_THRESHOLD && len_sq < f32::INFINITY {
            return (self * (1.0 / sqrt_f32_nonneg(len_sq))).flush_subnormal();
        }
        let packed = Self::normalize_slow_factors(self.x, self.y, self.z, self.w);
        if packed == 0 {
            return Self::ZERO;
        }
        let scale = f32::from_bits(packed as u32);
        let inv_len = f32::from_bits((packed >> 32) as u32);
        Self::new(
            flush_subnormal_f32((self.x / scale) * inv_len),
            flush_subnormal_f32((self.y / scale) * inv_len),
            flush_subnormal_f32((self.z / scale) * inv_len),
            flush_subnormal_f32((self.w / scale) * inv_len),
        )
    }

    #[cold]
    #[inline(never)]
    fn normalize_slow_factors(x: f32, y: f32, z: f32, w: f32) -> u64 {
        let scale = max_f32(
            max_f32(abs_f32(x), abs_f32(y)),
            max_f32(abs_f32(z), abs_f32(w)),
        );
        if !(x.is_finite() && y.is_finite() && z.is_finite() && w.is_finite()) || scale == 0.0 {
            return 0;
        }
        let scaled = Self::new(x / scale, y / scale, z / scale, w / scale);
        let len = sqrt_f32_nonneg(scaled.length_squared());
        if scale <= SUBNORMAL_FLUSH_THRESHOLD / len {
            return 0;
        }
        let inv_len = 1.0 / len;
        u64::from(scale.to_bits()) | (u64::from(inv_len.to_bits()) << 32)
    }

    /// Interpolates component-wise with [lerp_f32], preserving exact endpoints.
    #[inline]
    pub fn lerp(self, rhs: Self, t: f32) -> Self {
        Self::new(
            lerp_f32(self.x, rhs.x, t),
            lerp_f32(self.y, rhs.y, t),
            lerp_f32(self.z, rhs.z, t),
            lerp_f32(self.w, rhs.w, t),
        )
    }

    /// Component-wise deterministic minimum with [min_f32] operand order.
    #[inline]
    pub fn min(self, rhs: Self) -> Self {
        Self::new(
            min_f32(self.x, rhs.x),
            min_f32(self.y, rhs.y),
            min_f32(self.z, rhs.z),
            min_f32(self.w, rhs.w),
        )
    }

    /// Component-wise deterministic maximum with [max_f32] operand order.
    #[inline]
    pub fn max(self, rhs: Self) -> Self {
        Self::new(
            max_f32(self.x, rhs.x),
            max_f32(self.y, rhs.y),
            max_f32(self.z, rhs.z),
            max_f32(self.w, rhs.w),
        )
    }

    /// Clears each component's sign bit.
    #[inline]
    pub const fn abs(self) -> Self {
        Self::new(
            abs_f32(self.x),
            abs_f32(self.y),
            abs_f32(self.z),
            abs_f32(self.w),
        )
    }

    /// Flushes component magnitudes below [SUBNORMAL_FLUSH_THRESHOLD] to `+0.0`.
    #[inline]
    pub fn flush_subnormal(self) -> Self {
        Self::new(
            flush_subnormal_f32(self.x),
            flush_subnormal_f32(self.y),
            flush_subnormal_f32(self.z),
            flush_subnormal_f32(self.w),
        )
    }

    /// Returns whether every component is finite.
    #[inline]
    pub fn is_finite(self) -> bool {
        self.x.is_finite() && self.y.is_finite() && self.z.is_finite() && self.w.is_finite()
    }
}

impl Add for Vec4 {
    type Output = Self;

    #[inline]
    fn add(self, rhs: Self) -> Self {
        Self::new(
            self.x + rhs.x,
            self.y + rhs.y,
            self.z + rhs.z,
            self.w + rhs.w,
        )
    }
}

impl AddAssign for Vec4 {
    #[inline]
    fn add_assign(&mut self, rhs: Self) {
        *self = *self + rhs;
    }
}

impl Sub for Vec4 {
    type Output = Self;

    #[inline]
    fn sub(self, rhs: Self) -> Self {
        Self::new(
            self.x - rhs.x,
            self.y - rhs.y,
            self.z - rhs.z,
            self.w - rhs.w,
        )
    }
}

impl SubAssign for Vec4 {
    #[inline]
    fn sub_assign(&mut self, rhs: Self) {
        *self = *self - rhs;
    }
}

impl Mul<f32> for Vec4 {
    type Output = Self;

    #[inline]
    fn mul(self, rhs: f32) -> Self {
        Self::new(self.x * rhs, self.y * rhs, self.z * rhs, self.w * rhs)
    }
}

impl Mul for Vec4 {
    type Output = Self;

    #[inline]
    fn mul(self, rhs: Self) -> Self {
        Self::new(
            self.x * rhs.x,
            self.y * rhs.y,
            self.z * rhs.z,
            self.w * rhs.w,
        )
    }
}

impl Neg for Vec4 {
    type Output = Self;

    #[inline]
    fn neg(self) -> Self {
        Self::new(-self.x, -self.y, -self.z, -self.w)
    }
}

/// 2D double-precision world position (`#[repr(C)]` matching `glam::DVec2`).
#[repr(C)]
#[derive(Copy, Clone, Debug, Default, PartialEq)]
#[cfg_attr(feature = "bytemuck", derive(bytemuck::Pod, bytemuck::Zeroable))]
pub struct DVec2 {
    /// X world coordinate.
    pub x: f64,
    /// Y world coordinate.
    pub y: f64,
}

impl DVec2 {
    /// Zero 2D world position.
    pub const ZERO: Self = Self { x: 0.0, y: 0.0 };
    /// All-ones 2D vector `(1.0, 1.0)`.
    pub const ONE: Self = Self { x: 1.0, y: 1.0 };

    /// Creates a new `DVec2`.
    #[inline(always)]
    pub const fn new(x: f64, y: f64) -> Self {
        Self { x, y }
    }

    /// Broadcasts `v` across both lanes.
    #[inline(always)]
    pub const fn splat(v: f64) -> Self {
        Self { x: v, y: v }
    }

    /// Subtracts `origin` in `f64` and demotes the local displacement to `Vec2`.
    #[inline(always)]
    pub fn sub_to_f32(self, origin: Self) -> Vec2 {
        Vec2::new((self.x - origin.x) as f32, (self.y - origin.y) as f32)
    }

    /// Offsets a world position by a local `f32` vector.
    #[inline(always)]
    pub fn offset(self, delta: Vec2) -> Self {
        Self::new(self.x + (delta.x as f64), self.y + (delta.y as f64))
    }

    /// Returns `true` if both coordinates are finite.
    #[inline(always)]
    pub fn is_finite(self) -> bool {
        self.x.is_finite() && self.y.is_finite()
    }
}

impl From<Vec2> for DVec2 {
    #[inline(always)]
    fn from(v: Vec2) -> Self {
        Self::new(v.x as f64, v.y as f64)
    }
}

impl Add for DVec2 {
    type Output = Self;
    #[inline(always)]
    fn add(self, rhs: Self) -> Self {
        Self::new(self.x + rhs.x, self.y + rhs.y)
    }
}

impl AddAssign for DVec2 {
    #[inline(always)]
    fn add_assign(&mut self, rhs: Self) {
        self.x += rhs.x;
        self.y += rhs.y;
    }
}

impl Sub for DVec2 {
    type Output = Self;
    #[inline(always)]
    fn sub(self, rhs: Self) -> Self {
        Self::new(self.x - rhs.x, self.y - rhs.y)
    }
}

impl SubAssign for DVec2 {
    #[inline(always)]
    fn sub_assign(&mut self, rhs: Self) {
        self.x -= rhs.x;
        self.y -= rhs.y;
    }
}

impl Neg for DVec2 {
    type Output = Self;
    #[inline(always)]
    fn neg(self) -> Self {
        Self::new(-self.x, -self.y)
    }
}

impl Mul<f64> for DVec2 {
    type Output = Self;
    #[inline(always)]
    fn mul(self, rhs: f64) -> Self {
        Self::new(self.x * rhs, self.y * rhs)
    }
}

/// 3D double-precision world position (`#[repr(C)]` matching `glam::DVec3`).
#[repr(C)]
#[derive(Copy, Clone, Debug, Default, PartialEq)]
#[cfg_attr(feature = "bytemuck", derive(bytemuck::Pod, bytemuck::Zeroable))]
pub struct DVec3 {
    /// X world coordinate.
    pub x: f64,
    /// Y world coordinate.
    pub y: f64,
    /// Z world coordinate.
    pub z: f64,
}

impl DVec3 {
    /// Zero 3D world position.
    pub const ZERO: Self = Self {
        x: 0.0,
        y: 0.0,
        z: 0.0,
    };
    /// All-ones 3D vector `(1.0, 1.0, 1.0)`.
    pub const ONE: Self = Self {
        x: 1.0,
        y: 1.0,
        z: 1.0,
    };

    /// Creates a new `DVec3`.
    #[inline(always)]
    pub const fn new(x: f64, y: f64, z: f64) -> Self {
        Self { x, y, z }
    }

    /// Broadcasts `v` across all three lanes.
    #[inline(always)]
    pub const fn splat(v: f64) -> Self {
        Self { x: v, y: v, z: v }
    }

    /// Subtracts `origin` in `f64` and demotes the local displacement to `Vec3`.
    #[inline(always)]
    pub fn sub_to_f32(self, origin: Self) -> Vec3 {
        Vec3::new(
            (self.x - origin.x) as f32,
            (self.y - origin.y) as f32,
            (self.z - origin.z) as f32,
        )
    }

    /// Offsets a world position by a local `f32` vector.
    #[inline(always)]
    pub fn offset(self, delta: Vec3) -> Self {
        Self::new(
            self.x + (delta.x as f64),
            self.y + (delta.y as f64),
            self.z + (delta.z as f64),
        )
    }

    /// Returns `true` if all three coordinates are finite.
    #[inline(always)]
    pub fn is_finite(self) -> bool {
        self.x.is_finite() && self.y.is_finite() && self.z.is_finite()
    }
}

impl From<Vec3> for DVec3 {
    #[inline(always)]
    fn from(v: Vec3) -> Self {
        Self::new(v.x as f64, v.y as f64, v.z as f64)
    }
}

/// 2D unit complex rotation `(cos, sin)`.
#[repr(C)]
#[derive(Copy, Clone, Debug, PartialEq)]
#[cfg_attr(feature = "bytemuck", derive(bytemuck::Pod, bytemuck::Zeroable))]
pub struct Rot2 {
    /// Cosine component.
    pub cos: f32,
    /// Sine component.
    pub sin: f32,
}

impl Default for Rot2 {
    #[inline(always)]
    fn default() -> Self {
        Self::IDENTITY
    }
}

impl Rot2 {
    /// Identity 2D rotation `(1.0, 0.0)`.
    pub const IDENTITY: Self = Self { cos: 1.0, sin: 0.0 };

    /// Constructs a deterministic 2D rotation from radians using Cephes `sin_cos`.
    #[inline]
    pub fn from_radians(angle: f32) -> Self {
        let (sin, cos) = sin_cos(angle);
        Self { cos, sin }
    }

    /// Inverse (conjugate) 2D rotation `(cos, -sin)`.
    #[inline(always)]
    pub const fn inverse(self) -> Self {
        Self {
            cos: self.cos,
            sin: -self.sin,
        }
    }

    /// Relative 2D rotation `self^{-1} * rhs`.
    #[inline(always)]
    pub fn inv_mul(self, rhs: Self) -> Self {
        Self {
            cos: (self.cos * rhs.cos) + (self.sin * rhs.sin),
            sin: (self.cos * rhs.sin) - (self.sin * rhs.cos),
        }
    }

    /// Rotates `v` by `self`.
    #[inline(always)]
    pub fn rotate(self, v: Vec2) -> Vec2 {
        Vec2::new(
            (self.cos * v.x) - (self.sin * v.y),
            (self.sin * v.x) + (self.cos * v.y),
        )
    }

    /// Rotates `v` by the inverse of `self`.
    #[inline(always)]
    pub fn inv_rotate(self, v: Vec2) -> Vec2 {
        Vec2::new(
            (self.cos * v.x) + (self.sin * v.y),
            (-self.sin * v.x) + (self.cos * v.y),
        )
    }

    /// Renormalizes `(cos, sin)` overflow-safely or returns [`Self::IDENTITY`].
    #[inline(always)]
    pub fn normalize(self) -> Self {
        let unit = Vec2::new(self.cos, self.sin).normalize_or_zero();
        if unit == Vec2::ZERO {
            return Self::IDENTITY;
        }
        Self {
            cos: canonicalize_zero_f32(unit.x),
            sin: canonicalize_zero_f32(unit.y),
        }
    }

    /// Returns `true` if both components are finite.
    #[inline(always)]
    pub fn is_finite(self) -> bool {
        self.cos.is_finite() && self.sin.is_finite()
    }
}

impl Mul for Rot2 {
    type Output = Self;

    /// Composes two 2D rotations (`self * rhs`).
    #[inline(always)]
    fn mul(self, rhs: Self) -> Self {
        Self {
            cos: (self.cos * rhs.cos) - (self.sin * rhs.sin),
            sin: (self.sin * rhs.cos) + (self.cos * rhs.sin),
        }
    }
}

/// 3D unit quaternion with `#[repr(C)]` `(x, y, z, w)` layout matching `glam::Quat`.
#[repr(C)]
#[derive(Copy, Clone, Debug, PartialEq)]
#[cfg_attr(feature = "bytemuck", derive(bytemuck::Pod, bytemuck::Zeroable))]
pub struct Quat {
    /// Imaginary `x` component.
    pub x: f32,
    /// Imaginary `y` component.
    pub y: f32,
    /// Imaginary `z` component.
    pub z: f32,
    /// Real `w` component.
    pub w: f32,
}

impl Default for Quat {
    #[inline(always)]
    fn default() -> Self {
        Self::IDENTITY
    }
}

impl Quat {
    /// Identity 3D rotation `(0, 0, 0, 1)`.
    pub const IDENTITY: Self = Self {
        x: 0.0,
        y: 0.0,
        z: 0.0,
        w: 1.0,
    };

    /// Creates a quaternion from raw `(x, y, z, w)` components.
    #[inline(always)]
    pub const fn from_xyzw(x: f32, y: f32, z: f32, w: f32) -> Self {
        Self { x, y, z, w }
    }

    /// Constructs a unit quaternion from a unit axis and angle in radians using Cephes `sin_cos`.
    #[inline]
    pub fn from_axis_angle(axis: Vec3, angle: f32) -> Self {
        let (s, c) = sin_cos(0.5 * angle);
        Self {
            x: axis.x * s,
            y: axis.y * s,
            z: axis.z * s,
            w: c,
        }
    }

    /// Returns the conjugate (inverse for unit quaternions).
    #[inline(always)]
    pub const fn conjugate(self) -> Self {
        Self {
            x: -self.x,
            y: -self.y,
            z: -self.z,
            w: self.w,
        }
    }

    /// Renormalizes `self` overflow-safely using exact IEEE `sqrt`, falling back to [`Self::IDENTITY`].
    #[inline(always)]
    pub fn normalize(self) -> Self {
        let unit = Vec4::new(self.x, self.y, self.z, self.w).normalize_or_zero();
        if unit == Vec4::ZERO {
            Self::IDENTITY
        } else {
            Self::from_xyzw(unit.x, unit.y, unit.z, unit.w)
        }
    }

    /// Four-component dot product `self · rhs`.
    #[inline(always)]
    pub fn dot(self, rhs: Self) -> f32 {
        (((self.x * rhs.x) + (self.y * rhs.y)) + (self.z * rhs.z)) + (self.w * rhs.w)
    }

    /// Relative rotation `self.conjugate() * rhs`.
    #[inline(always)]
    pub fn inv_mul(self, rhs: Self) -> Self {
        self.conjugate() * rhs
    }

    /// Shortest-arc normalized linear interpolation between unit quaternions.
    ///
    /// Returns `self` and `rhs` verbatim at `t == 0.0` and `t == 1.0`, respectively.
    #[inline]
    pub fn nlerp(self, rhs: Self, t: f32) -> Self {
        if t == 0.0 {
            return self;
        }
        if t == 1.0 {
            return rhs;
        }
        let (a, b) = self.shortest_arc(rhs, self.dot(rhs));
        a.normalized_blend(b, 1.0 - t, t)
    }

    /// Shortest-arc spherical interpolation between unit quaternions.
    ///
    /// Uses [Self::nlerp] when the aligned dot product is at least `0.9995`. Interior points
    /// in `[0.0, 1.0]` evaluate one `sin_cos` pair and normalize the resulting blend; endpoints
    /// are returned verbatim and signed zeros are cleared on interior results.
    #[inline(always)]
    pub fn slerp(self, rhs: Self, t: f32) -> Self {
        if !(0.0..=1.0).contains(&t) {
            return self.slerp_extrapolate(rhs, t);
        }
        if t == 0.0 {
            return self;
        }
        if t == 1.0 {
            return rhs;
        }
        let dot = self.dot(rhs);
        let (a, b) = self.shortest_arc(rhs, dot);
        let aligned_dot = abs_f32(dot);
        let (left, right) = if aligned_dot < 0.9995 {
            let theta = Self::interpolation_angle(aligned_dot);
            let (sin_t, cos_t) = sin_cos_first_quadrant(t * theta);
            let sin_theta = sqrt_f32_nonneg(1.0 - aligned_dot * aligned_dot);
            // The common positive divisor cancels in the final normalization.
            (sin_theta * cos_t - aligned_dot * sin_t, sin_t)
        } else if aligned_dot >= 0.9995 {
            (1.0 - t, t)
        } else {
            return Self::IDENTITY;
        };
        a.normalized_blend(b, left, right)
    }

    #[cold]
    fn slerp_extrapolate(self, rhs: Self, t: f32) -> Self {
        let dot = self.dot(rhs);
        let (a, b) = self.shortest_arc(rhs, dot);
        let aligned_dot = abs_f32(dot);
        let (left, right) = if aligned_dot > 0.9995 {
            (1.0 - t, t)
        } else {
            let theta = acos(aligned_dot);
            let [left, right, denom] = slerp_sines((1.0 - t) * theta, t * theta, theta);
            (left / denom, right / denom)
        };
        a.normalized_blend(b, left, right)
    }

    #[inline(always)]
    fn interpolation_angle(dot: f32) -> f32 {
        // acos(dot) = sqrt(z) * P(z), z = (1-dot)/2. Interpolate
        // 2*asin(sqrt(z))/sqrt(z) at the eight Chebyshev roots on [0, 1/2].
        // Pairing independent terms shortens the dependency chain.
        let z = 0.5 * (1.0 - dot);
        let z2 = z * z;
        let p0 = 2.0 + z * 0.333_339_1;
        let p1 = 0.149_762_29 + z * 0.092_961_7;
        let p2 = 0.033_462_778 + z * 0.151_079_5;
        let p3 = -0.180_172_43 + z * 0.219_347_97;
        sqrt_f32_nonneg(z) * ((p0 + z2 * p1) + (z2 * z2) * (p2 + z2 * p3))
    }

    #[inline]
    fn shortest_arc(self, rhs: Self, dot: f32) -> (Self, Self) {
        if abs_f32(dot) > 1.0e-5 {
            let sign = dot.to_bits() & 0x8000_0000;
            let align = |v: f32| f32::from_bits(v.to_bits() ^ sign);
            return (
                self,
                Self::from_xyzw(align(rhs.x), align(rhs.y), align(rhs.z), align(rhs.w)),
            );
        }
        self.resolve_arc_tie(rhs)
    }

    #[cold]
    fn resolve_arc_tie(self, rhs: Self) -> (Self, Self) {
        let product = |lhs, rhs| f64::from(lhs) * f64::from(rhs);
        let dot = ((product(self.x, rhs.x) + product(self.y, rhs.y)) + product(self.z, rhs.z))
            + product(self.w, rhs.w);
        if dot == 0.0 {
            (self.canonical_hemisphere(), rhs.canonical_hemisphere())
        } else if dot < 0.0 {
            (self, -rhs)
        } else {
            (self, rhs)
        }
    }

    #[inline(always)]
    fn normalized_blend(self, rhs: Self, a: f32, b: f32) -> Self {
        let q = Self {
            x: (self.x * a) + (rhs.x * b),
            y: (self.y * a) + (rhs.y * b),
            z: (self.z * a) + (rhs.z * b),
            w: (self.w * a) + (rhs.w * b),
        };
        let len_sq = q.dot(q);
        if len_sq > SUBNORMAL_FLUSH_THRESHOLD && len_sq < f32::INFINITY {
            let v =
                (Vec4::new(q.x, q.y, q.z, q.w) * (1.0 / sqrt_f32_nonneg(len_sq))).flush_subnormal();
            Self::from_xyzw(v.x, v.y, v.z, v.w)
        } else {
            q.normalize()
        }
    }

    /// Extracts the signed twist angle around unit `axis` from a relative rotation (`[-PI, PI]`).
    #[inline]
    pub fn twist_angle(self, axis: Vec3) -> f32 {
        let q = if self.w < 0.0 { -self } else { self };
        let proj = ((q.x * axis.x) + (q.y * axis.y)) + (q.z * axis.z);
        // Both signs represent the same half-turn. Keep zero for a pure swing.
        let twist = if q.w == 0.0 { abs_f32(proj) } else { proj };
        2.0 * atan2(twist, q.w)
    }

    /// Builds a unit quaternion from a right-handed orthonormal rotation matrix [`Mat3`].
    #[inline]
    pub fn from_mat3(m: Mat3) -> Self {
        let m00 = m.x_axis.x;
        let m11 = m.y_axis.y;
        let m22 = m.z_axis.z;
        let trace = (m00 + m11) + m22;
        let q = if trace > 0.0 {
            let s = sqrt_f32(trace + 1.0) * 2.0;
            let inv = 1.0 / s;
            Self::from_xyzw(
                (m.y_axis.z - m.z_axis.y) * inv,
                (m.z_axis.x - m.x_axis.z) * inv,
                (m.x_axis.y - m.y_axis.x) * inv,
                0.25 * s,
            )
        } else if m00 >= m11 && m00 >= m22 {
            let s = sqrt_f32(((1.0 + m00) - m11) - m22) * 2.0;
            let inv = 1.0 / s;
            Self::from_xyzw(
                0.25 * s,
                (m.x_axis.y + m.y_axis.x) * inv,
                (m.z_axis.x + m.x_axis.z) * inv,
                (m.y_axis.z - m.z_axis.y) * inv,
            )
        } else if m11 >= m22 {
            let s = sqrt_f32(((1.0 + m11) - m00) - m22) * 2.0;
            let inv = 1.0 / s;
            Self::from_xyzw(
                (m.x_axis.y + m.y_axis.x) * inv,
                0.25 * s,
                (m.y_axis.z + m.z_axis.y) * inv,
                (m.z_axis.x - m.x_axis.z) * inv,
            )
        } else {
            let s = sqrt_f32(((1.0 + m22) - m00) - m11) * 2.0;
            let inv = 1.0 / s;
            Self::from_xyzw(
                (m.z_axis.x + m.x_axis.z) * inv,
                (m.y_axis.z + m.z_axis.y) * inv,
                0.25 * s,
                (m.x_axis.y - m.y_axis.x) * inv,
            )
        };
        q.normalize()
    }

    /// Trig-free quaternion integration `normalize(q + 0.5 * h * (0, omega) * q)` (Box3D style).
    #[inline(always)]
    pub fn integrate_angular_velocity(self, omega: Vec3, dt: f32) -> Self {
        let half_dt = 0.5 * dt;
        let wx = omega.x * half_dt;
        let wy = omega.y * half_dt;
        let wz = omega.z * half_dt;
        let dq = Self {
            x: ((wx * self.w) + (wy * self.z)) - (wz * self.y),
            y: ((wy * self.w) + (wz * self.x)) - (wx * self.z),
            z: ((wz * self.w) + (wx * self.y)) - (wy * self.x),
            w: ((-wx * self.x) - (wy * self.y)) - (wz * self.z),
        };
        Self {
            x: self.x + dq.x,
            y: self.y + dq.y,
            z: self.z + dq.z,
            w: self.w + dq.w,
        }
        .normalize()
    }

    /// Rotates `v` by unit quaternion `self`.
    #[inline(always)]
    pub fn rotate(self, v: Vec3) -> Vec3 {
        let qv = Vec3::new(self.x, self.y, self.z);
        let t = qv.cross(v) * 2.0;
        v + (t * self.w) + qv.cross(t)
    }

    /// Rotates `v` by `self.conjugate()`.
    #[inline(always)]
    pub fn inv_rotate(self, v: Vec3) -> Vec3 {
        self.conjugate().rotate(v)
    }

    /// Canonical hemisphere representative (`w > 0`, breaking `w == 0` ties lexicographically)
    /// with `-0.0` canonicalized to `+0.0`.
    #[inline(always)]
    pub fn canonical_hemisphere(self) -> Self {
        let neg = if self.w < 0.0 {
            true
        } else if self.w > 0.0 {
            false
        } else if self.x < 0.0 {
            true
        } else if self.x > 0.0 {
            false
        } else if self.y < 0.0 {
            true
        } else if self.y > 0.0 {
            false
        } else {
            self.z < 0.0
        };
        let q = if neg {
            Self::from_xyzw(-self.x, -self.y, -self.z, -self.w)
        } else {
            self
        };
        Self::from_xyzw(
            canonicalize_zero_f32(q.x),
            canonicalize_zero_f32(q.y),
            canonicalize_zero_f32(q.z),
            canonicalize_zero_f32(q.w),
        )
    }

    /// Returns `true` if all four components are finite.
    #[inline(always)]
    pub fn is_finite(self) -> bool {
        self.x.is_finite() && self.y.is_finite() && self.z.is_finite() && self.w.is_finite()
    }
}

impl Neg for Quat {
    type Output = Self;

    #[inline(always)]
    fn neg(self) -> Self {
        Self::from_xyzw(-self.x, -self.y, -self.z, -self.w)
    }
}

impl Mul for Quat {
    type Output = Self;

    /// Hamilton product `self * rhs`.
    #[inline(always)]
    fn mul(self, rhs: Self) -> Self {
        Self {
            x: (((self.w * rhs.x) + (self.x * rhs.w)) + (self.y * rhs.z)) - (self.z * rhs.y),
            y: (((self.w * rhs.y) - (self.x * rhs.z)) + (self.y * rhs.w)) + (self.z * rhs.x),
            z: (((self.w * rhs.z) + (self.x * rhs.y)) - (self.y * rhs.x)) + (self.z * rhs.w),
            w: (((self.w * rhs.w) - (self.x * rhs.x)) - (self.y * rhs.y)) - (self.z * rhs.z),
        }
    }
}

/// Column-major 2×2 matrix (`#[repr(C)]` matching `glam::Mat2`).
#[repr(C)]
#[derive(Copy, Clone, Debug, PartialEq)]
#[cfg_attr(feature = "bytemuck", derive(bytemuck::Pod, bytemuck::Zeroable))]
pub struct Mat2 {
    /// First column.
    pub x_axis: Vec2,
    /// Second column.
    pub y_axis: Vec2,
}

impl Default for Mat2 {
    #[inline(always)]
    fn default() -> Self {
        Self::IDENTITY
    }
}

impl Mat2 {
    /// Identity 2×2 matrix.
    pub const IDENTITY: Self = Self {
        x_axis: Vec2::X,
        y_axis: Vec2::Y,
    };

    /// Multiplies `self * v`.
    #[inline(always)]
    pub fn mul_vec2(self, v: Vec2) -> Vec2 {
        Vec2::new(
            (self.x_axis.x * v.x) + (self.y_axis.x * v.y),
            (self.x_axis.y * v.x) + (self.y_axis.y * v.y),
        )
    }
}

/// Column-major 3×3 matrix (`#[repr(C)]` matching `glam::Mat3`).
#[repr(C)]
#[derive(Copy, Clone, Debug, PartialEq)]
#[cfg_attr(feature = "bytemuck", derive(bytemuck::Pod, bytemuck::Zeroable))]
pub struct Mat3 {
    /// First column.
    pub x_axis: Vec3,
    /// Second column.
    pub y_axis: Vec3,
    /// Third column.
    pub z_axis: Vec3,
}

impl Default for Mat3 {
    #[inline(always)]
    fn default() -> Self {
        Self::IDENTITY
    }
}

impl Mat3 {
    /// Identity 3×3 matrix.
    pub const IDENTITY: Self = Self {
        x_axis: Vec3::X,
        y_axis: Vec3::Y,
        z_axis: Vec3::Z,
    };

    /// Builds a rotation matrix from unit quaternion `q`.
    #[inline]
    pub fn from_quat(q: Quat) -> Self {
        let x2 = q.x + q.x;
        let y2 = q.y + q.y;
        let z2 = q.z + q.z;
        let xx = q.x * x2;
        let xy = q.x * y2;
        let xz = q.x * z2;
        let yy = q.y * y2;
        let yz = q.y * z2;
        let zz = q.z * z2;
        let wx = q.w * x2;
        let wy = q.w * y2;
        let wz = q.w * z2;
        Self {
            x_axis: Vec3::new(1.0 - (yy + zz), xy + wz, xz - wy),
            y_axis: Vec3::new(xy - wz, 1.0 - (xx + zz), yz + wx),
            z_axis: Vec3::new(xz + wy, yz - wx, 1.0 - (xx + yy)),
        }
    }

    /// Transposes `self`.
    #[inline(always)]
    pub const fn transpose(self) -> Self {
        Self {
            x_axis: Vec3::new(self.x_axis.x, self.y_axis.x, self.z_axis.x),
            y_axis: Vec3::new(self.x_axis.y, self.y_axis.y, self.z_axis.y),
            z_axis: Vec3::new(self.x_axis.z, self.y_axis.z, self.z_axis.z),
        }
    }

    /// Multiplies `self * v`.
    #[inline(always)]
    pub fn mul_vec3(self, v: Vec3) -> Vec3 {
        Vec3::new(
            ((self.x_axis.x * v.x) + (self.y_axis.x * v.y)) + (self.z_axis.x * v.z),
            ((self.x_axis.y * v.x) + (self.y_axis.y * v.y)) + (self.z_axis.y * v.z),
            ((self.x_axis.z * v.x) + (self.y_axis.z * v.y)) + (self.z_axis.z * v.z),
        )
    }

    /// Solves the general (possibly non-symmetric) linear system `self * x = rhs` with `max_abs`
    /// pre-scaling, returning [`Vec3::ZERO`] when singular (ADR-0014).
    #[inline]
    pub fn solve_or_zero(self, rhs: Vec3) -> Vec3 {
        let sx = max_f32(
            abs_f32(self.x_axis.x),
            max_f32(abs_f32(self.x_axis.y), abs_f32(self.x_axis.z)),
        );
        let sy = max_f32(
            abs_f32(self.y_axis.x),
            max_f32(abs_f32(self.y_axis.y), abs_f32(self.y_axis.z)),
        );
        let sz = max_f32(
            abs_f32(self.z_axis.x),
            max_f32(abs_f32(self.z_axis.y), abs_f32(self.z_axis.z)),
        );
        let scale = max_f32(sx, max_f32(sy, sz));
        if scale <= 0.0 || !scale.is_finite() || !rhs.is_finite() {
            return Vec3::ZERO;
        }
        let inv_s = 1.0 / f64::from(scale);
        let scaled =
            |v: Vec3| DVec3::new(v.x as f64 * inv_s, v.y as f64 * inv_s, v.z as f64 * inv_s);
        let determinant = |a: DVec3, b: DVec3, c: DVec3| {
            let x = b.y * c.z - b.z * c.y;
            let y = b.z * c.x - b.x * c.z;
            let z = b.x * c.y - b.y * c.x;
            (a.x * x + a.y * y) + a.z * z
        };
        let x = scaled(self.x_axis);
        let y = scaled(self.y_axis);
        let z = scaled(self.z_axis);
        let det = determinant(x, y, z);
        if abs_f64(det) <= RELATIVE_DET_TOLERANCE || !det.is_finite() {
            return Vec3::ZERO;
        }
        let b = scaled(rhs);
        let [x, y, z] = narrow_matrix_result(
            [
                determinant(b, y, z),
                determinant(x, b, z),
                determinant(x, y, b),
            ],
            1.0 / det,
        );
        Vec3::new(x, y, z)
    }
}

// Scaling in f32 can turn a zero determinant into an error of order f32::EPSILON.
// Keep the scaled system in f64 until the entire result is ready to narrow.
const RELATIVE_DET_TOLERANCE: f64 = 1.0e-12;

#[inline]
fn narrow_matrix_result<const N: usize>(values: [f64; N], factor: f64) -> [f32; N] {
    // Inverse units can be arbitrarily small even for well-conditioned systems.
    let result = values.map(|v| {
        let x = (v * factor) as f32;
        if abs_f32(x) < f32::MIN_POSITIVE {
            0.0
        } else {
            x
        }
    });
    if result.iter().all(|v| v.is_finite()) {
        result
    } else {
        [0.0; N]
    }
}

/// Branchless, `sqrt`-free Duff et al. (2017) orthonormal tangent basis `(t1, t2)` for unit `n`.
///
/// Uses an explicit `n.z >= 0.0` sign select (never `f32::copysign`, which flips sign on `-0.0`,
/// ADR-0014). Outputs form a right-handed basis (`t1 × t2 ≈ n`) with subnormals flushed.
#[inline(always)]
pub fn build_orthonormal_basis(n: Vec3) -> (Vec3, Vec3) {
    let sign = if n.z >= 0.0 { 1.0 } else { -1.0 };
    let a = -1.0 / (sign + n.z);
    let b = (n.x * n.y) * a;
    let t1 = Vec3::new(1.0 + ((sign * (n.x * n.x)) * a), sign * b, -sign * n.x).flush_subnormal();
    let t2 = Vec3::new(b, sign + ((n.y * n.y) * a), -n.y).flush_subnormal();
    (t1, t2)
}

/// Compact symmetric 2×2 matrix (`3` floats: `xx, xy, yy`) for coupled 2D tangent effective mass.
#[repr(C)]
#[derive(Copy, Clone, Debug, Default, PartialEq)]
#[cfg_attr(feature = "bytemuck", derive(bytemuck::Pod, bytemuck::Zeroable))]
pub struct SymMat2 {
    /// `(0, 0)` entry.
    pub xx: f32,
    /// Off-diagonal `(0, 1) == (1, 0)` entry.
    pub xy: f32,
    /// `(1, 1)` entry.
    pub yy: f32,
}

impl SymMat2 {
    /// Multiplies `self * v`.
    #[inline(always)]
    pub fn mul_vec2(self, v: Vec2) -> Vec2 {
        Vec2::new(
            (self.xx * v.x) + (self.xy * v.y),
            (self.xy * v.x) + (self.yy * v.y),
        )
    }

    /// Computes exact pre-scaled inverse or zero matrix when singular (ADR-0014).
    #[inline]
    pub fn inverse_or_zero(self) -> Self {
        let scale = max_f32(
            abs_f32(self.xx),
            max_f32(abs_f32(self.yy), abs_f32(self.xy)),
        );
        if scale <= 0.0 || !scale.is_finite() {
            return Self::default();
        }
        let inv_s = 1.0 / f64::from(scale);
        let xx = f64::from(self.xx) * inv_s;
        let xy = f64::from(self.xy) * inv_s;
        let yy = f64::from(self.yy) * inv_s;
        let det = (xx * yy) - (xy * xy);
        if abs_f64(det) <= RELATIVE_DET_TOLERANCE || !det.is_finite() {
            return Self::default();
        }
        let [xx, xy, yy] = narrow_matrix_result([yy, -xy, xx], inv_s / det);
        Self { xx, xy, yy }
    }
}

/// Compact symmetric 3×3 matrix (`6` floats) for 3D world-space inverse inertia and rolling mass.
#[repr(C)]
#[derive(Copy, Clone, Debug, Default, PartialEq)]
#[cfg_attr(feature = "bytemuck", derive(bytemuck::Pod, bytemuck::Zeroable))]
pub struct SymMat3 {
    /// `(0, 0)` entry.
    pub xx: f32,
    /// `(1, 1)` entry.
    pub yy: f32,
    /// `(2, 2)` entry.
    pub zz: f32,
    /// `(0, 1) == (1, 0)` entry.
    pub xy: f32,
    /// `(0, 2) == (2, 0)` entry.
    pub xz: f32,
    /// `(1, 2) == (2, 1)` entry.
    pub yz: f32,
}

impl SymMat3 {
    /// Zero symmetric 3×3 matrix.
    pub const ZERO: Self = Self {
        xx: 0.0,
        yy: 0.0,
        zz: 0.0,
        xy: 0.0,
        xz: 0.0,
        yz: 0.0,
    };

    /// Diagonal symmetric matrix `diag(xx, yy, zz)`.
    #[inline(always)]
    pub const fn from_diagonal(d: Vec3) -> Self {
        Self {
            xx: d.x,
            yy: d.y,
            zz: d.z,
            xy: 0.0,
            xz: 0.0,
            yz: 0.0,
        }
    }

    /// Multiplies `self * v`.
    #[inline(always)]
    pub fn mul_vec3(self, v: Vec3) -> Vec3 {
        Vec3::new(
            ((self.xx * v.x) + (self.xy * v.y)) + (self.xz * v.z),
            ((self.xy * v.x) + (self.yy * v.y)) + (self.yz * v.z),
            ((self.xz * v.x) + (self.yz * v.y)) + (self.zz * v.z),
        )
    }

    /// Computes exact pre-scaled symmetric inverse via cofactors, or [`Self::ZERO`] when singular
    /// (scale-invariant across `[1e-20, 1e20]`, ADR-0014).
    #[inline]
    pub fn inverse_or_zero(self) -> Self {
        let d_max = max_f32(
            abs_f32(self.xx),
            max_f32(abs_f32(self.yy), abs_f32(self.zz)),
        );
        let o_max = max_f32(
            abs_f32(self.xy),
            max_f32(abs_f32(self.xz), abs_f32(self.yz)),
        );
        let scale = max_f32(d_max, o_max);
        if scale <= 0.0 || !scale.is_finite() {
            return Self::ZERO;
        }
        let inv_s = 1.0 / f64::from(scale);
        let xx = f64::from(self.xx) * inv_s;
        let yy = f64::from(self.yy) * inv_s;
        let zz = f64::from(self.zz) * inv_s;
        let xy = f64::from(self.xy) * inv_s;
        let xz = f64::from(self.xz) * inv_s;
        let yz = f64::from(self.yz) * inv_s;

        let c00 = (yy * zz) - (yz * yz);
        let c01 = (xz * yz) - (xy * zz);
        let c02 = (xy * yz) - (xz * yy);
        let det = ((xx * c00) + (xy * c01)) + (xz * c02);
        if abs_f64(det) <= RELATIVE_DET_TOLERANCE || !det.is_finite() {
            return Self::ZERO;
        }
        let factor = inv_s / det;
        let c11 = (xx * zz) - (xz * xz);
        let c12 = (xy * xz) - (xx * yz);
        let c22 = (xx * yy) - (xy * xy);
        let [xx, yy, zz, xy, xz, yz] = narrow_matrix_result([c00, c11, c22, c01, c02, c12], factor);
        Self {
            xx,
            yy,
            zz,
            xy,
            xz,
            yz,
        }
    }

    /// Returns `true` if `self` is strictly symmetric positive definite (Sylvester's criterion
    /// evaluated in pre-scaled `f64`, scale-invariant across valid tiny inertia tensors down to
    /// `1e-20` and beyond without `f32` product underflow).
    #[inline]
    pub fn is_positive_definite_f64(self) -> bool {
        if !(self.xx.is_finite()
            && self.yy.is_finite()
            && self.zz.is_finite()
            && self.xy.is_finite()
            && self.xz.is_finite()
            && self.yz.is_finite())
        {
            return false;
        }
        if self.xx <= 0.0 || self.yy <= 0.0 || self.zz <= 0.0 {
            return false;
        }
        let d_max = max_f32(self.xx, max_f32(self.yy, self.zz));
        let o_max = max_f32(
            abs_f32(self.xy),
            max_f32(abs_f32(self.xz), abs_f32(self.yz)),
        );
        let scale = max_f32(d_max, o_max);
        if scale <= 0.0 || !scale.is_finite() {
            return false;
        }
        let inv_s = 1.0 / f64::from(scale);
        let xx = f64::from(self.xx) * inv_s;
        let yy = f64::from(self.yy) * inv_s;
        let zz = f64::from(self.zz) * inv_s;
        let xy = f64::from(self.xy) * inv_s;
        let xz = f64::from(self.xz) * inv_s;
        let yz = f64::from(self.yz) * inv_s;

        let minor2 = (xx * yy) - (xy * xy);
        if minor2 <= 0.0 || !minor2.is_finite() {
            return false;
        }
        let c00 = (yy * zz) - (yz * yz);
        let c01 = (xz * yz) - (xy * zz);
        let c02 = (xy * yz) - (xz * yy);
        let det = ((xx * c00) + (xy * c01)) + (xz * c02);
        det.is_finite() && det > RELATIVE_DET_TOLERANCE
    }

    /// Computes `R * diag(d) * R^T` for world-space inverse inertia tensor rotation.
    ///
    /// Uses `f64` rescaling for valid tiny inertia tensors (`0 < scale < 1e-12`) so inertias near
    /// `1e-20..1e-18` are preserved without being flushed to zero while still never emitting
    /// IEEE `f32` subnormals.
    #[inline]
    pub fn rotate_diagonal(rot: Mat3, d: Vec3) -> Self {
        let scale = max_f32(abs_f32(d.x), max_f32(abs_f32(d.y), abs_f32(d.z)));
        if scale > 0.0 && scale < 1.0e-12 && scale.is_finite() {
            return Self::rotate_sym(rot, Self::from_diagonal(d));
        }
        let rx = rot.x_axis;
        let ry = rot.y_axis;
        let rz = rot.z_axis;
        Self {
            xx: flush_subnormal_f32(
                ((rx.x * rx.x * d.x) + (ry.x * ry.x * d.y)) + (rz.x * rz.x * d.z),
            ),
            yy: flush_subnormal_f32(
                ((rx.y * rx.y * d.x) + (ry.y * ry.y * d.y)) + (rz.y * rz.y * d.z),
            ),
            zz: flush_subnormal_f32(
                ((rx.z * rx.z * d.x) + (ry.z * ry.z * d.y)) + (rz.z * rz.z * d.z),
            ),
            xy: flush_subnormal_f32(
                ((rx.x * rx.y * d.x) + (ry.x * ry.y * d.y)) + (rz.x * rz.y * d.z),
            ),
            xz: flush_subnormal_f32(
                ((rx.x * rx.z * d.x) + (ry.x * ry.z * d.y)) + (rz.x * rz.z * d.z),
            ),
            yz: flush_subnormal_f32(
                ((rx.y * rx.z * d.x) + (ry.y * ry.z * d.y)) + (rz.y * rz.z * d.z),
            ),
        }
    }

    /// Computes `R * local * R^T` for rotating an arbitrary symmetric 3×3 tensor into world space.
    ///
    /// Uses `f64` rescaling for valid tiny inertia tensors (`0 < scale < 1e-12`) so inertias near
    /// `1e-20..1e-18` are preserved without being wiped by the `1e-20` threshold while still
    /// flushing true IEEE `f32` subnormals (`< f32::MIN_POSITIVE`) to `+0.0`.
    #[inline]
    pub fn rotate_sym(rot: Mat3, local: Self) -> Self {
        let d_max = max_f32(
            abs_f32(local.xx),
            max_f32(abs_f32(local.yy), abs_f32(local.zz)),
        );
        let o_max = max_f32(
            abs_f32(local.xy),
            max_f32(abs_f32(local.xz), abs_f32(local.yz)),
        );
        let scale = max_f32(d_max, o_max);
        if scale > 0.0 && scale < 1.0e-12 && scale.is_finite() {
            let s = f64::from(scale);
            let inv_s = 1.0 / s;
            let xx = f64::from(local.xx) * inv_s;
            let yy = f64::from(local.yy) * inv_s;
            let zz = f64::from(local.zz) * inv_s;
            let xy = f64::from(local.xy) * inv_s;
            let xz = f64::from(local.xz) * inv_s;
            let yz = f64::from(local.yz) * inv_s;

            let r0 = [
                f64::from(rot.x_axis.x),
                f64::from(rot.y_axis.x),
                f64::from(rot.z_axis.x),
            ];
            let r1 = [
                f64::from(rot.x_axis.y),
                f64::from(rot.y_axis.y),
                f64::from(rot.z_axis.y),
            ];
            let r2 = [
                f64::from(rot.x_axis.z),
                f64::from(rot.y_axis.z),
                f64::from(rot.z_axis.z),
            ];
            let mul = |v: [f64; 3]| {
                [
                    ((xx * v[0]) + (xy * v[1])) + (xz * v[2]),
                    ((xy * v[0]) + (yy * v[1])) + (yz * v[2]),
                    ((xz * v[0]) + (yz * v[1])) + (zz * v[2]),
                ]
            };
            let dot = |a: [f64; 3], b: [f64; 3]| ((a[0] * b[0]) + (a[1] * b[1])) + (a[2] * b[2]);
            let mr0 = mul(r0);
            let mr1 = mul(r1);
            let mr2 = mul(r2);
            let narrow = |v: f64| -> f32 {
                if abs_f64(v) < 1.0e-14 {
                    return 0.0;
                }
                let out = (v * s) as f32;
                if abs_f32(out) < f32::MIN_POSITIVE {
                    0.0
                } else {
                    canonicalize_zero_f32(out)
                }
            };
            return Self {
                xx: narrow(dot(r0, mr0)),
                yy: narrow(dot(r1, mr1)),
                zz: narrow(dot(r2, mr2)),
                xy: narrow(dot(r0, mr1)),
                xz: narrow(dot(r0, mr2)),
                yz: narrow(dot(r1, mr2)),
            };
        }

        let r0 = Vec3::new(rot.x_axis.x, rot.y_axis.x, rot.z_axis.x);
        let r1 = Vec3::new(rot.x_axis.y, rot.y_axis.y, rot.z_axis.y);
        let r2 = Vec3::new(rot.x_axis.z, rot.y_axis.z, rot.z_axis.z);
        let mr0 = local.mul_vec3(r0);
        let mr1 = local.mul_vec3(r1);
        let mr2 = local.mul_vec3(r2);
        Self {
            xx: flush_subnormal_f32(r0.dot(mr0)),
            yy: flush_subnormal_f32(r1.dot(mr1)),
            zz: flush_subnormal_f32(r2.dot(mr2)),
            xy: flush_subnormal_f32(r0.dot(mr1)),
            xz: flush_subnormal_f32(r0.dot(mr2)),
            yz: flush_subnormal_f32(r1.dot(mr2)),
        }
    }
}

impl Add for SymMat3 {
    type Output = Self;

    #[inline(always)]
    fn add(self, rhs: Self) -> Self {
        Self {
            xx: self.xx + rhs.xx,
            yy: self.yy + rhs.yy,
            zz: self.zz + rhs.zz,
            xy: self.xy + rhs.xy,
            xz: self.xz + rhs.xz,
            yz: self.yz + rhs.yz,
        }
    }
}

/// 2D rigid transform (`f32` position + `Rot2`).
#[repr(C)]
#[derive(Copy, Clone, Debug, Default, PartialEq)]
#[cfg_attr(feature = "bytemuck", derive(bytemuck::Pod, bytemuck::Zeroable))]
pub struct Transform2 {
    /// Translation.
    pub p: Vec2,
    /// Orientation.
    pub q: Rot2,
}

impl Transform2 {
    /// Identity 2D rigid transform.
    pub const IDENTITY: Self = Self {
        p: Vec2::ZERO,
        q: Rot2::IDENTITY,
    };

    /// Transforms a local point into world space (`self.p + self.q.rotate(point)`).
    #[inline(always)]
    pub fn transform_point(self, point: Vec2) -> Vec2 {
        self.p + self.q.rotate(point)
    }

    /// Transforms a world point into local space (`self.q.inv_rotate(point - self.p)`).
    #[inline(always)]
    pub fn inv_transform_point(self, point: Vec2) -> Vec2 {
        self.q.inv_rotate(point - self.p)
    }

    /// Relative transform `self^{-1} * rhs`.
    #[inline(always)]
    pub fn inv_mul(self, rhs: Self) -> Self {
        Self {
            p: self.q.inv_rotate(rhs.p - self.p),
            q: self.q.inv_mul(rhs.q).normalize(),
        }
    }
}

impl Mul for Transform2 {
    type Output = Self;

    /// Composes `self * rhs`.
    #[inline(always)]
    fn mul(self, rhs: Self) -> Self {
        Self {
            p: self.p + self.q.rotate(rhs.p),
            q: (self.q * rhs.q).normalize(),
        }
    }
}

/// 3D rigid transform (`f32` position + `Quat`).
#[repr(C)]
#[derive(Copy, Clone, Debug, Default, PartialEq)]
#[cfg_attr(feature = "bytemuck", derive(bytemuck::Pod, bytemuck::Zeroable))]
pub struct Transform3 {
    /// Translation.
    pub p: Vec3,
    /// Orientation.
    pub q: Quat,
}

impl Transform3 {
    /// Identity 3D rigid transform.
    pub const IDENTITY: Self = Self {
        p: Vec3::ZERO,
        q: Quat::IDENTITY,
    };

    /// Transforms a local point into world space (`self.p + self.q.rotate(point)`).
    #[inline(always)]
    pub fn transform_point(self, point: Vec3) -> Vec3 {
        self.p + self.q.rotate(point)
    }

    /// Transforms a world point into local space (`self.q.inv_rotate(point - self.p)`).
    #[inline(always)]
    pub fn inv_transform_point(self, point: Vec3) -> Vec3 {
        self.q.inv_rotate(point - self.p)
    }

    /// Relative transform `self^{-1} * rhs`.
    #[inline(always)]
    pub fn inv_mul(self, rhs: Self) -> Self {
        Self {
            p: self.q.inv_rotate(rhs.p - self.p),
            q: self.q.inv_mul(rhs.q).normalize(),
        }
    }
}

impl Mul for Transform3 {
    type Output = Self;

    /// Composes `self * rhs`.
    #[inline(always)]
    fn mul(self, rhs: Self) -> Self {
        Self {
            p: self.p + self.q.rotate(rhs.p),
            q: (self.q * rhs.q).normalize(),
        }
    }
}

/// Hybrid double-precision 2D world transform (`f64` position + `f32` `Rot2`).
#[repr(C)]
#[derive(Copy, Clone, Debug, Default, PartialEq)]
#[cfg_attr(feature = "bytemuck", derive(bytemuck::Pod, bytemuck::Zeroable))]
pub struct WorldTransform2F64 {
    /// World translation in `f64`.
    pub p: DVec2,
    /// Orientation in `f32`.
    pub q: Rot2,
}

impl WorldTransform2F64 {
    /// Identity 2D double-precision world transform.
    pub const IDENTITY: Self = Self {
        p: DVec2::ZERO,
        q: Rot2::IDENTITY,
    };
}

/// Hybrid double-precision 3D world transform (`f64` position + `f32` `Quat`).
#[repr(C)]
#[derive(Copy, Clone, Debug, Default, PartialEq)]
#[cfg_attr(feature = "bytemuck", derive(bytemuck::Pod, bytemuck::Zeroable))]
pub struct WorldTransform3F64 {
    /// World translation in `f64`.
    pub p: DVec3,
    /// Orientation in `f32`.
    pub q: Quat,
}

impl WorldTransform3F64 {
    /// Identity 3D double-precision world transform.
    pub const IDENTITY: Self = Self {
        p: DVec3::ZERO,
        q: Quat::IDENTITY,
    };
}

const _: () = assert!(core::mem::size_of::<WorldTransform2F64>() == 24);
const _: () = assert!(core::mem::size_of::<WorldTransform3F64>() == 40);

/// 2D axis-aligned bounding box (`f32`).
#[repr(C)]
#[derive(Copy, Clone, Debug, PartialEq)]
#[cfg_attr(feature = "bytemuck", derive(bytemuck::Pod, bytemuck::Zeroable))]
pub struct Aabb2 {
    /// Lower corner.
    pub min: Vec2,
    /// Upper corner.
    pub max: Vec2,
}

impl Default for Aabb2 {
    #[inline(always)]
    fn default() -> Self {
        Self::EMPTY
    }
}

impl Aabb2 {
    /// Inverted empty bounding box (`[+INF, -INF]`).
    pub const EMPTY: Self = Self {
        min: Vec2::splat(f32::INFINITY),
        max: Vec2::splat(f32::NEG_INFINITY),
    };

    /// Constructs a bounding box from `min` and `max`.
    #[inline(always)]
    pub const fn new(min: Vec2, max: Vec2) -> Self {
        Self { min, max }
    }

    /// Union of two 2D AABBs.
    #[inline(always)]
    pub fn union(self, rhs: Self) -> Self {
        Self::new(self.min.min(rhs.min), self.max.max(rhs.max))
    }

    /// Returns `true` if `self` and `rhs` overlap (inclusive boundaries).
    #[inline(always)]
    pub fn intersects(self, rhs: Self) -> bool {
        self.min.x <= rhs.max.x
            && self.max.x >= rhs.min.x
            && self.min.y <= rhs.max.y
            && self.max.y >= rhs.min.y
    }

    /// Half-perimeter (`w + h`) used for 2D SAH costs.
    #[inline(always)]
    pub fn half_perimeter(self) -> f32 {
        let e = self.max - self.min;
        e.x + e.y
    }

    /// Conservative `f32` AABB enclosing `local` translated by `origin: DVec2`.
    #[inline(always)]
    pub fn from_f64_offset(local: Self, origin: DVec2) -> Self {
        Self::new(
            Vec2::new(
                narrow_down_f32(origin.x + (local.min.x as f64)),
                narrow_down_f32(origin.y + (local.min.y as f64)),
            ),
            Vec2::new(
                narrow_up_f32(origin.x + (local.max.x as f64)),
                narrow_up_f32(origin.y + (local.max.y as f64)),
            ),
        )
    }
}

/// 3D axis-aligned bounding box (`f32`).
#[repr(C)]
#[derive(Copy, Clone, Debug, PartialEq)]
#[cfg_attr(feature = "bytemuck", derive(bytemuck::Pod, bytemuck::Zeroable))]
pub struct Aabb3 {
    /// Lower corner.
    pub min: Vec3,
    /// Upper corner.
    pub max: Vec3,
}

impl Default for Aabb3 {
    #[inline(always)]
    fn default() -> Self {
        Self::EMPTY
    }
}

impl Aabb3 {
    /// Inverted empty bounding box (`[+INF, -INF]`).
    pub const EMPTY: Self = Self {
        min: Vec3::splat(f32::INFINITY),
        max: Vec3::splat(f32::NEG_INFINITY),
    };

    /// Constructs a bounding box from `min` and `max`.
    #[inline(always)]
    pub const fn new(min: Vec3, max: Vec3) -> Self {
        Self { min, max }
    }

    /// Union of two 3D AABBs.
    #[inline(always)]
    pub fn union(self, rhs: Self) -> Self {
        Self::new(self.min.min(rhs.min), self.max.max(rhs.max))
    }

    /// Returns `true` if `self` and `rhs` overlap (inclusive boundaries).
    #[inline(always)]
    pub fn intersects(self, rhs: Self) -> bool {
        self.min.x <= rhs.max.x
            && self.max.x >= rhs.min.x
            && self.min.y <= rhs.max.y
            && self.max.y >= rhs.min.y
            && self.min.z <= rhs.max.z
            && self.max.z >= rhs.min.z
    }

    /// Half surface area (`xy + yz + zx`) used for 3D SAH costs.
    #[inline(always)]
    pub fn half_area(self) -> f32 {
        let e = self.max - self.min;
        ((e.x * e.y) + (e.y * e.z)) + (e.z * e.x)
    }

    /// Center point `(min + max) * 0.5`.
    #[inline(always)]
    pub fn center(self) -> Vec3 {
        (self.min + self.max) * 0.5
    }

    /// Conservative `f32` AABB enclosing `local` translated by `origin: DVec3`.
    #[inline(always)]
    pub fn from_f64_offset(local: Self, origin: DVec3) -> Self {
        Self::new(
            Vec3::new(
                narrow_down_f32(origin.x + (local.min.x as f64)),
                narrow_down_f32(origin.y + (local.min.y as f64)),
                narrow_down_f32(origin.z + (local.min.z as f64)),
            ),
            Vec3::new(
                narrow_up_f32(origin.x + (local.max.x as f64)),
                narrow_up_f32(origin.y + (local.max.y as f64)),
                narrow_up_f32(origin.z + (local.max.z as f64)),
            ),
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn singular_before_scaling_stays_singular() {
        let block = SymMat2 {
            xx: 9.0,
            xy: 3.0,
            yy: 1.0,
        };
        assert_eq!(block.inverse_or_zero(), SymMat2::default());
        let sym = SymMat3 {
            xx: 9.0,
            xy: 3.0,
            yy: 1.0,
            zz: 9.0,
            ..SymMat3::ZERO
        };
        assert_eq!(sym.inverse_or_zero(), SymMat3::ZERO);
        let m = Mat3 {
            x_axis: Vec3::new(9.0, 3.0, 0.0),
            y_axis: Vec3::new(3.0, 1.0, 0.0),
            z_axis: Vec3::Z * 9.0,
        };
        assert_eq!(m.solve_or_zero(Vec3::X), Vec3::ZERO);
    }

    #[test]
    fn matrix_narrowing_checks_the_whole_result() {
        let tiny = f32::MIN_POSITIVE / 8.0;
        assert_eq!(
            SymMat2 {
                xx: tiny,
                xy: 0.0,
                yy: tiny
            }
            .inverse_or_zero(),
            SymMat2::default()
        );
        assert_eq!(
            SymMat3::from_diagonal(Vec3::splat(tiny)).inverse_or_zero(),
            SymMat3::ZERO
        );
        let m = Mat3 {
            x_axis: Vec3::X * 0.5,
            ..Mat3::IDENTITY
        };
        assert_eq!(m.solve_or_zero(Vec3::new(f32::MAX, 1.0, 0.0)), Vec3::ZERO);
    }

    #[test]
    fn normalization_rescales_extreme_finite_vectors() {
        for x in [1.0e20, f32::MAX, 1.0e-15, 1.1e-20] {
            assert_eq!(Vec2::new(x, 0.0).normalize_or_zero(), Vec2::X);
            assert_eq!(Vec3::new(x, 0.0, 0.0).normalize_or_zero(), Vec3::X);
            assert!(abs_f32(Vec2::splat(x).normalize_or_zero().length() - 1.0) < 1.0e-6);
            assert!(abs_f32(Vec3::splat(x).normalize_or_zero().length() - 1.0) < 1.0e-6);
        }
        for x in [0.0, 1.0e-30, f32::NAN, f32::INFINITY] {
            assert_eq!(Vec2::new(x, 0.0).normalize_or_zero(), Vec2::ZERO);
            assert_eq!(Vec3::new(x, 0.0, 0.0).normalize_or_zero(), Vec3::ZERO);
        }
    }

    #[test]
    fn half_turns_choose_the_same_twist_and_interpolation_arc() {
        let q = Quat::from_xyzw(1.0, 0.0, 0.0, 0.0);
        for axis in [Vec3::X, -Vec3::X] {
            assert_eq!(q.twist_angle(axis), core::f32::consts::PI);
            assert_eq!((-q).twist_angle(axis), core::f32::consts::PI);
        }
        assert_eq!(q.twist_angle(Vec3::Y).to_bits(), 0);
        for t in [0.25, 0.5, 0.75] {
            let expected = Quat::IDENTITY.nlerp(q, t);
            assert_eq!(Quat::IDENTITY.nlerp(-q, t), expected);
            assert_eq!((-Quat::IDENTITY).nlerp(q, t), expected);
        }
    }

    #[test]
    fn quat_rotation_and_hemisphere_canonicalization_work() {
        let q = Quat::from_axis_angle(Vec3::Z, core::f32::consts::FRAC_PI_2);
        let v = q.rotate(Vec3::X);
        assert!(abs_f32(v.x) < 1.0e-5);
        assert!(abs_f32(v.y - 1.0) < 1.0e-5);
        assert!(abs_f32(v.z) < 1.0e-5);

        let neg_q = Quat::from_xyzw(-q.x, -q.y, -q.z, -q.w);
        assert_eq!(q.canonical_hemisphere(), neg_q.canonical_hemisphere());
    }

    #[test]
    fn sym_mat3_diagonal_rotation_matches_mat3() {
        let q = Quat::from_axis_angle(Vec3::new(0.0, 1.0, 0.0), 0.7);
        let r = Mat3::from_quat(q);
        let diag = Vec3::new(2.0, 3.0, 5.0);
        let world_i = SymMat3::rotate_diagonal(r, diag);
        let v = Vec3::new(1.0, -2.0, 0.5);
        let a = world_i.mul_vec3(v);
        let local = q.inv_rotate(v);
        let b = q.rotate(Vec3::new(
            local.x * diag.x,
            local.y * diag.y,
            local.z * diag.z,
        ));
        assert!((a - b).length() < 1.0e-5);

        // Verify `rotate_sym` + `inverse_or_zero` round-trip.
        let full = SymMat3 {
            xx: 4.0,
            yy: 5.0,
            zz: 6.0,
            xy: 0.5,
            xz: -0.25,
            yz: 0.75,
        };
        let rot_full = SymMat3::rotate_sym(r, full);
        let inv_rot = rot_full.inverse_or_zero();
        let roundtrip = inv_rot.mul_vec3(rot_full.mul_vec3(v));
        assert!((roundtrip - v).length() < 1.0e-4);

        // Pre-scaled inversion works across 1 cm cubes (`1e-8`) and heavy ships (`2e-7` & `1e15`).
        for &scale in &[1.0e-8, 1.667e-8_f32, 2.0e-7_f32, 1.0e15_f32] {
            let m = SymMat3::from_diagonal(Vec3::splat(scale));
            let general = Mat3 {
                x_axis: Vec3::X * scale,
                y_axis: Vec3::Y * scale,
                z_axis: Vec3::Z * scale,
            };
            assert_eq!(general.solve_or_zero(Vec3::splat(scale)), Vec3::splat(1.0));
            let inv = m.inverse_or_zero();
            assert!(
                abs_f32(inv.xx * scale - 1.0) < 1.0e-5,
                "scale={scale} inv={inv:?}"
            );
            let m2 = SymMat2 {
                xx: scale,
                xy: 0.0,
                yy: scale,
            };
            let inv2 = m2.inverse_or_zero();
            assert!(
                abs_f32(inv2.xx * scale - 1.0) < 1.0e-5,
                "scale2={scale} inv2={inv2:?}"
            );
        }

        // Non-symmetric Mat3::solve_or_zero works on tiny scales too.
        let m3 = Mat3 {
            x_axis: Vec3::new(2.0e-8, 1.0e-8, 0.0),
            y_axis: Vec3::new(-1.0e-8, 3.0e-8, 0.5e-8),
            z_axis: Vec3::new(0.0, -0.5e-8, 4.0e-8),
        };
        let x_expected = Vec3::new(1.5, -2.0, 0.75);
        let rhs = m3.mul_vec3(x_expected);
        let x_solved = m3.solve_or_zero(rhs);
        assert!((x_solved - x_expected).length() < 1.0e-5);
    }

    #[test]
    fn duff_orthonormal_basis_is_right_handed_and_neg_zero_invariant() {
        let normals = [
            Vec3::X,
            -Vec3::X,
            Vec3::Y,
            -Vec3::Y,
            Vec3::Z,
            -Vec3::Z,
            Vec3::new(0.6, 0.8, 0.0),
            Vec3::new(0.6, 0.8, -0.0),
            Vec3::new(1.0, -2.0, 3.0).normalize_or_zero(),
        ];
        for n in normals {
            let (t1, t2) = build_orthonormal_basis(n);
            assert!(abs_f32(t1.length() - 1.0) < 1.0e-5);
            assert!(abs_f32(t2.length() - 1.0) < 1.0e-5);
            assert!(abs_f32(t1.dot(n)) < 1.0e-5);
            assert!(abs_f32(t2.dot(n)) < 1.0e-5);
            assert!(abs_f32(t1.dot(t2)) < 1.0e-5);
            assert!((t1.cross(t2) - n).length() < 1.0e-5);
        }
        let b_pos = build_orthonormal_basis(Vec3::new(0.6, 0.8, 0.0));
        let b_neg = build_orthonormal_basis(Vec3::new(0.6, 0.8, -0.0));
        assert_eq!(b_pos, b_neg);
    }

    #[test]
    fn sym_mat3_small_inertia_spd_and_rotation_preserve_accuracy() {
        let q = Quat::from_axis_angle(
            Vec3::new(1.0, 2.0, -1.5).normalize_or_zero(),
            core::f32::consts::FRAC_PI_4,
        );
        let r = Mat3::from_quat(q);

        // Valid small inertias near 1e-20..1e-18 must pass `is_positive_definite_f64`
        // (where f32 `xx * yy` underflows to 0.0) and survive `rotate_sym` + `inverse_or_zero`.
        for diag in [
            Vec3::splat(1.0e-20),
            Vec3::new(2.0e-20, 1.0e-20, 1.0e-20),
            Vec3::splat(5.0e-19),
            Vec3::new(1.0e-20, 1.0e-16, 1.0e-16),
            Vec3::new(5.2e-8, 5.0e-8, 5.2e-8),
            Vec3::new(2.0, 3.0, 5.0),
        ] {
            let local = SymMat3::from_diagonal(diag);
            assert!(local.is_positive_definite_f64(), "local={local:?}");

            let rot_sym = SymMat3::rotate_sym(r, local);
            let rot_diag = SymMat3::rotate_diagonal(r, diag);
            let scale = max_f32(diag.x, max_f32(diag.y, diag.z));
            if scale < 1.0e-12 {
                assert_eq!(rot_sym, rot_diag);
            } else {
                for (a, b) in [
                    (rot_sym.xx, rot_diag.xx),
                    (rot_sym.yy, rot_diag.yy),
                    (rot_sym.zz, rot_diag.zz),
                    (rot_sym.xy, rot_diag.xy),
                    (rot_sym.xz, rot_diag.xz),
                    (rot_sym.yz, rot_diag.yz),
                ] {
                    assert!(abs_f32(a - b) <= 1.0e-5 * scale);
                }
            }
            assert!(rot_sym.is_positive_definite_f64(), "rot={rot_sym:?}");

            // Every non-zero entry must be a normal f32 (never an IEEE subnormal).
            for entry in [
                rot_sym.xx, rot_sym.yy, rot_sym.zz, rot_sym.xy, rot_sym.xz, rot_sym.yz,
            ] {
                assert!(entry == 0.0 || abs_f32(entry) >= f32::MIN_POSITIVE);
            }

            let inv = rot_sym.inverse_or_zero();
            assert!(inv.is_positive_definite_f64(), "inv={inv:?}");
            let probe = Vec3::new(0.4, -0.7, 0.5);
            let rt = inv.mul_vec3(rot_sym.mul_vec3(probe));
            let cond =
                max_f32(diag.x, max_f32(diag.y, diag.z)) / min_f32(diag.x, min_f32(diag.y, diag.z));
            let tol = max_f32(1.0e-5, 8.0 * f32::EPSILON * cond);
            assert!(
                (rt - probe).length() < tol,
                "diag={diag:?} rot={rot_sym:?} inv={inv:?} rt={rt:?} tol={tol}"
            );
        }

        // Indefinite, negative, singular, zero, and non-finite tensors must be rejected.
        let bad_cases = [
            SymMat3::ZERO,
            SymMat3::from_diagonal(Vec3::new(-1.0, 1.0, 1.0)),
            SymMat3::from_diagonal(Vec3::new(1.0, -1.0, -1.0)),
            SymMat3::from_diagonal(Vec3::new(1.0, 0.0, 1.0)),
            SymMat3 {
                xx: 1.0,
                yy: 1.0,
                zz: 1.0,
                xy: 2.0,
                xz: 0.0,
                yz: 0.0,
            },
            SymMat3 {
                xx: 9.0,
                xy: 3.0,
                yy: 1.0,
                zz: 9.0,
                ..SymMat3::ZERO
            },
            SymMat3 {
                xx: 9.0e-20,
                xy: 3.0e-20,
                yy: 1.0e-20,
                zz: 9.0e-20,
                ..SymMat3::ZERO
            },
            SymMat3::from_diagonal(Vec3::new(f32::NAN, 1.0, 1.0)),
            SymMat3::from_diagonal(Vec3::new(f32::INFINITY, 1.0, 1.0)),
            SymMat3 {
                xx: 1.0,
                yy: 1.0,
                zz: 1.0,
                xy: f32::NAN,
                xz: 0.0,
                yz: 0.0,
            },
        ];
        for bad in bad_cases {
            assert!(
                !bad.is_positive_definite_f64(),
                "expected non-SPD rejection for {bad:?}"
            );
        }
    }
}
