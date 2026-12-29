//! Single-precision deterministic vectors (`Vec2`, `Vec3`, `Vec4`).

use core::ops::{Add, AddAssign, Mul, Neg, Sub, SubAssign};

use super::super::scalar::{
    SUBNORMAL_FLUSH_THRESHOLD, abs_f32, canonicalize_zero_f32, flush_subnormal_f32, lerp_f32,
    max_f32, min_f32, sqrt_f32, sqrt_f32_nonneg,
};

#[cold]
fn scaled_length<const N: usize>(components: [f32; N]) -> f32 {
    let scale = components.map(abs_f32).into_iter().fold(0.0, max_f32);
    if scale == 0.0 {
        return 0.0;
    }
    scale * scaled_norm(components, scale)
}

fn scaled_norm<const N: usize>(components: [f32; N], scale: f32) -> f32 {
    // Divide directly: the reciprocal of a near-MAX scale can be subnormal.
    let mut squares = components.map(|x| {
        let y = x / scale;
        y * y
    });
    // When squares underflow, combine small terms first in a canonical
    // order so moving a component to a different axis cannot change the clip.
    if scale < sqrt_f32_nonneg(f32::MIN_POSITIVE) {
        squares.sort_unstable_by(f32::total_cmp);
    }
    sqrt_f32_nonneg(squares.into_iter().sum())
}

#[cold]
#[inline(never)]
fn normalize_slow_factors<const N: usize>(components: [f32; N]) -> u64 {
    let mut scale = 0.0_f32;
    for &c in &components {
        if !c.is_finite() {
            return 0;
        }
        scale = max_f32(scale, abs_f32(c));
    }
    if scale == 0.0 {
        return 0;
    }
    let len = scaled_norm(components, scale);
    // Compare the same rounded magnitude that length() reports.
    if scale <= SUBNORMAL_FLUSH_THRESHOLD && scale * len <= SUBNORMAL_FLUSH_THRESHOLD {
        return 0;
    }
    let inv_len = 1.0 / len;
    u64::from(scale.to_bits()) | (u64::from(inv_len.to_bits()) << 32)
}

#[cold]
#[inline(never)]
fn normalize_eps_slow<const N: usize>(components: [f32; N], min_len_sq: f32) -> [f32; N] {
    let mut scale = 0.0_f32;
    for &c in &components {
        if !c.is_finite() {
            return [0.0; N];
        }
        scale = max_f32(scale, abs_f32(c));
    }
    if scale == 0.0 {
        return [0.0; N];
    }
    let scaled = components.map(|c| c / scale);
    let mut scaled_len_sq = 0.0_f32;
    for &s in &scaled {
        scaled_len_sq += s * s;
    }
    // Any finite nonzero binary32 magnitude squares cleanly inside normal binary64 range
    // (`[2^-298, 2^256]`), so this threshold test never overflows or underflows.
    let true_len_sq = (f64::from(scale) * f64::from(scale)) * f64::from(scaled_len_sq);
    if true_len_sq <= f64::from(min_len_sq) {
        return [0.0; N];
    }
    let inv_len = 1.0 / sqrt_f32_nonneg(scaled_len_sq);
    scaled.map(|s| canonicalize_zero_f32(s * inv_len))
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
    ///
    /// The fast and rescaled paths both flush output magnitudes strictly below
    /// [`SUBNORMAL_FLUSH_THRESHOLD`] to positive zero. To retain tiny components
    /// and only clear zero signs, use [`Self::normalize_or_zero_eps`].
    #[inline(always)]
    pub fn normalize_or_zero(self) -> Self {
        let len_sq = self.length_squared();
        if len_sq > SUBNORMAL_FLUSH_THRESHOLD && len_sq < f32::INFINITY {
            return (self * (1.0 / sqrt_f32_nonneg(len_sq))).flush_subnormal();
        }
        let packed = normalize_slow_factors([self.x, self.y]);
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

    /// Returns a unit vector when `self` is finite and `||self||^2 > min_len_sq`, or
    /// [`Self::ZERO`] otherwise (including negative or non-finite `min_len_sq`).
    ///
    /// Explicit-threshold alternative to [`Self::normalize_or_zero`] for micro-scale, normalized
    /// RL observation, and astronomical domains (`0.0` normalizes every finite nonzero vector).
    #[inline(always)]
    pub fn normalize_or_zero_eps(self, min_len_sq: f32) -> Self {
        if !min_len_sq.is_finite() || min_len_sq < 0.0 {
            return Self::ZERO;
        }
        let len_sq = self.length_squared();
        if len_sq > min_len_sq && (f32::MIN_POSITIVE..f32::INFINITY).contains(&len_sq) {
            let inv_len = 1.0 / sqrt_f32_nonneg(len_sq);
            return Self::new(
                canonicalize_zero_f32(self.x * inv_len),
                canonicalize_zero_f32(self.y * inv_len),
            );
        }
        let [x, y] = normalize_eps_slow([self.x, self.y], min_len_sq);
        Self::new(x, y)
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
    pub const ZERO: Self = Self::splat(0.0);
    /// All-ones vector `(1.0, 1.0, 1.0)`.
    pub const ONE: Self = Self::splat(1.0);
    /// Unit `+X` axis.
    pub const X: Self = Self::new(1.0, 0.0, 0.0);
    /// Unit `+Y` axis.
    pub const Y: Self = Self::new(0.0, 1.0, 0.0);
    /// Unit `+Z` axis.
    pub const Z: Self = Self::new(0.0, 0.0, 1.0);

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
    ///
    /// The fast and rescaled paths both flush output magnitudes strictly below
    /// [`SUBNORMAL_FLUSH_THRESHOLD`] to positive zero. To retain tiny components
    /// and only clear zero signs, use [`Self::normalize_or_zero_eps`].
    #[inline(always)]
    pub fn normalize_or_zero(self) -> Self {
        let len_sq = self.length_squared();
        if len_sq > SUBNORMAL_FLUSH_THRESHOLD && len_sq < f32::INFINITY {
            return (self * (1.0 / sqrt_f32_nonneg(len_sq))).flush_subnormal();
        }
        let packed = normalize_slow_factors([self.x, self.y, self.z]);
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

    /// Returns a unit vector when `self` is finite and `||self||^2 > min_len_sq`, or
    /// [`Self::ZERO`] otherwise (including negative or non-finite `min_len_sq`).
    ///
    /// Explicit-threshold alternative to [`Self::normalize_or_zero`] for micro-scale, normalized
    /// RL observation, and astronomical domains (`0.0` normalizes every finite nonzero vector).
    #[inline(always)]
    pub fn normalize_or_zero_eps(self, min_len_sq: f32) -> Self {
        if !min_len_sq.is_finite() || min_len_sq < 0.0 {
            return Self::ZERO;
        }
        let len_sq = self.length_squared();
        if len_sq > min_len_sq && (f32::MIN_POSITIVE..f32::INFINITY).contains(&len_sq) {
            let inv_len = 1.0 / sqrt_f32_nonneg(len_sq);
            return Self::new(
                canonicalize_zero_f32(self.x * inv_len),
                canonicalize_zero_f32(self.y * inv_len),
                canonicalize_zero_f32(self.z * inv_len),
            );
        }
        let [x, y, z] = normalize_eps_slow([self.x, self.y, self.z], min_len_sq);
        Self::new(x, y, z)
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
    ///
    /// The fast and rescaled paths both flush output magnitudes strictly below
    /// [`SUBNORMAL_FLUSH_THRESHOLD`] to positive zero. To retain tiny components
    /// and only clear zero signs, use [`Self::normalize_or_zero_eps`].
    #[inline]
    pub fn normalize_or_zero(self) -> Self {
        let len_sq = self.length_squared();
        if len_sq > SUBNORMAL_FLUSH_THRESHOLD && len_sq < f32::INFINITY {
            return (self * (1.0 / sqrt_f32_nonneg(len_sq))).flush_subnormal();
        }
        let packed = normalize_slow_factors([self.x, self.y, self.z, self.w]);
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

    /// Returns a unit vector when `self` is finite and `||self||^2 > min_len_sq`, or
    /// [`Self::ZERO`] otherwise (including negative or non-finite `min_len_sq`).
    ///
    /// Explicit-threshold alternative to [`Self::normalize_or_zero`] for micro-scale, normalized
    /// RL observation, and astronomical domains (`0.0` normalizes every finite nonzero vector).
    #[inline]
    pub fn normalize_or_zero_eps(self, min_len_sq: f32) -> Self {
        if !min_len_sq.is_finite() || min_len_sq < 0.0 {
            return Self::ZERO;
        }
        let len_sq = self.length_squared();
        if len_sq > min_len_sq && (f32::MIN_POSITIVE..f32::INFINITY).contains(&len_sq) {
            let inv_len = 1.0 / sqrt_f32_nonneg(len_sq);
            return Self::new(
                canonicalize_zero_f32(self.x * inv_len),
                canonicalize_zero_f32(self.y * inv_len),
                canonicalize_zero_f32(self.z * inv_len),
                canonicalize_zero_f32(self.w * inv_len),
            );
        }
        let [x, y, z, w] = normalize_eps_slow([self.x, self.y, self.z, self.w], min_len_sq);
        Self::new(x, y, z, w)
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

#[test]
fn tiny_vector_above_flush_threshold_normalizes() {
    let v = Vec2::new(f32::from_bits(0x1e3cd203), f32::from_bits(0x1ba98707));
    assert!(v.length() > SUBNORMAL_FLUSH_THRESHOLD);
    assert!((v.normalize_or_zero().length() - 1.).abs() <= f32::EPSILON);
    assert_eq!(
        Vec2::new(SUBNORMAL_FLUSH_THRESHOLD, 0.).normalize_or_zero(),
        Vec2::ZERO
    );
}

#[test]
fn normalization_uses_the_reported_length_independently_of_axis_order() {
    let t = SUBNORMAL_FLUSH_THRESHOLD;
    let t_down = f32::from_bits(t.to_bits() - 1);
    let t_up = f32::from_bits(t.to_bits() + 1);
    for large in [t_down, t, t_up] {
        // At 2.6e-4 each small scaled square is just over half an ULP
        // at 1. Adding them separately would round up twice.
        for a in [t * 1e-8, t * 1e-4, t * 2.6e-4, t * 3e-4, t * 5e-4] {
            let v = Vec3::new(large, a, a);
            let w = Vec3::new(a, a, large);
            assert_eq!(v.length().to_bits(), w.length().to_bits());
            let n = v.normalize_or_zero();
            assert_eq!(n == Vec3::ZERO, v.length() <= t);
            assert_eq!(w.normalize_or_zero(), Vec3::new(n.y, n.z, n.x));
            let pair = Vec2::new(large, a);
            assert_eq!(pair.normalize_or_zero() == Vec2::ZERO, pair.length() <= t);
            let quad = Vec4::new(large, a, a, a);
            assert_eq!(quad.normalize_or_zero() == Vec4::ZERO, quad.length() <= t);
        }
    }
}
