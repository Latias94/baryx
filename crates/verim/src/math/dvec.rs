//! Binary64 spatial and homogeneous vectors (`DVec2`, `DVec3`, `DVec4`).

use super::{
    Vec2, Vec3, abs_f64, canonicalize_zero_f64, clamp_f64, lerp_f64, max_f64, min_f64, sqrt_f64,
};
use core::ops::{Add, AddAssign, Div, DivAssign, Mul, MulAssign, Neg, Sub, SubAssign};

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

    /// Returns the dot product `self.x * rhs.x + self.y * rhs.y`.
    #[inline(always)]
    pub fn dot(self, rhs: Self) -> f64 {
        self.x * rhs.x + self.y * rhs.y
    }

    /// Returns the 2D scalar cross product (`self.x * rhs.y - self.y * rhs.x`).
    #[inline(always)]
    pub fn perp_dot(self, rhs: Self) -> f64 {
        self.x * rhs.y - self.y * rhs.x
    }

    /// Returns the squared Euclidean length `x^2 + y^2`.
    #[inline(always)]
    pub fn length_squared(self) -> f64 {
        self.dot(self)
    }

    /// Returns a unit vector when `self` is finite and `x^2 + y^2 > min_len_sq`, or
    /// [`Self::ZERO`] otherwise (including when `min_len_sq` is negative or non-finite).
    ///
    /// Rescales by `max(|x|, |y|)` before taking the square root so micro-scale vectors,
    /// normalized RL observations, and astronomical coordinates normalize without intermediate
    /// overflow or underflow. Passing `min_len_sq = 0.0` normalizes every finite nonzero vector.
    #[inline]
    pub fn normalize_or_zero_eps(self, min_len_sq: f64) -> Self {
        if !min_len_sq.is_finite() || min_len_sq < 0.0 {
            return Self::ZERO;
        }
        let scale = max_f64(abs_f64(self.x), abs_f64(self.y));
        if scale == 0.0 || !self.is_finite() {
            return Self::ZERO;
        }
        let sx = self.x / scale;
        let sy = self.y / scale;
        let scaled_len = sqrt_f64(sx * sx + sy * sy);
        if min_len_sq > 0.0 && scale <= sqrt_f64(min_len_sq) / scaled_len {
            return Self::ZERO;
        }
        Self::new(
            canonicalize_zero_f64(sx / scaled_len),
            canonicalize_zero_f64(sy / scaled_len),
        )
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
    /// Unit X vector.
    pub const X: Self = Self::new(1.0, 0.0, 0.0);
    /// Unit Y vector.
    pub const Y: Self = Self::new(0.0, 1.0, 0.0);
    /// Unit Z vector.
    pub const Z: Self = Self::new(0.0, 0.0, 1.0);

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

    /// Returns the dot product in X, Y, Z order.
    #[inline]
    pub fn dot(self, rhs: Self) -> f64 {
        (self.x * rhs.x + self.y * rhs.y) + self.z * rhs.z
    }

    /// Returns the right-handed cross product.
    #[inline]
    pub fn cross(self, rhs: Self) -> Self {
        Self::new(
            self.y * rhs.z - self.z * rhs.y,
            self.z * rhs.x - self.x * rhs.z,
            self.x * rhs.y - self.y * rhs.x,
        )
    }
}

impl From<Vec3> for DVec3 {
    #[inline(always)]
    fn from(v: Vec3) -> Self {
        Self::new(v.x as f64, v.y as f64, v.z as f64)
    }
}

/// Four contiguous binary64 components in X, Y, Z, W order.
#[repr(C)]
#[derive(Copy, Clone, Debug, Default, PartialEq)]
#[cfg_attr(feature = "bytemuck", derive(bytemuck::Pod, bytemuck::Zeroable))]
pub struct DVec4 {
    /// X component.
    pub x: f64,
    /// Y component.
    pub y: f64,
    /// Z component.
    pub z: f64,
    /// W component.
    pub w: f64,
}

impl DVec4 {
    /// All zeros.
    pub const ZERO: Self = Self::splat(0.0);
    /// All ones.
    pub const ONE: Self = Self::splat(1.0);
    /// Unit X vector.
    pub const X: Self = Self::new(1.0, 0.0, 0.0, 0.0);
    /// Unit Y vector.
    pub const Y: Self = Self::new(0.0, 1.0, 0.0, 0.0);
    /// Unit Z vector.
    pub const Z: Self = Self::new(0.0, 0.0, 1.0, 0.0);
    /// Unit W vector.
    pub const W: Self = Self::new(0.0, 0.0, 0.0, 1.0);

    /// Constructs a vector from its components.
    pub const fn new(x: f64, y: f64, z: f64, w: f64) -> Self {
        Self { x, y, z, w }
    }

    /// Broadcasts a scalar to all components.
    pub const fn splat(v: f64) -> Self {
        Self::new(v, v, v, v)
    }

    /// Appends a homogeneous coordinate to a spatial vector.
    pub const fn extend(v: DVec3, w: f64) -> Self {
        Self::new(v.x, v.y, v.z, w)
    }

    /// Drops W without dividing by it.
    pub const fn truncate(self) -> DVec3 {
        DVec3::new(self.x, self.y, self.z)
    }

    /// Returns the dot product in X, Y, Z, W order.
    #[inline]
    pub fn dot(self, rhs: Self) -> f64 {
        self.truncate().dot(rhs.truncate()) + self.w * rhs.w
    }

    /// Returns whether every component is finite.
    pub fn is_finite(self) -> bool {
        self.truncate().is_finite() && self.w.is_finite()
    }
}

// A finite segment can have an unrepresentable difference across the origin.
fn lerp_component(a: f64, b: f64, t: f64) -> f64 {
    if (b - a).is_infinite() && a.is_finite() && b.is_finite() && t > 0.0 && t < 1.0 {
        a * (1.0 - t) + b * t
    } else {
        lerp_f64(a, b, t)
    }
}

macro_rules! impl_vector {
    ($ty:ident, $n:literal, $($c:ident),+) => {
        impl $ty {
            /// Constructs a vector from components in storage order.
            pub const fn from_array([$($c),+]: [f64; $n]) -> Self {
                Self { $($c),+ }
            }

            /// Returns components in storage order.
            pub const fn to_array(self) -> [f64; $n] {
                [$(self.$c),+]
            }

            /// Returns the component-wise absolute value.
            pub fn abs(self) -> Self {
                Self::new($(abs_f64(self.$c)),+)
            }

            /// Component-wise minimum using [min_f64].
            pub fn min(self, rhs: Self) -> Self {
                Self::new($(min_f64(self.$c, rhs.$c)),+)
            }

            /// Component-wise maximum using [max_f64].
            pub fn max(self, rhs: Self) -> Self {
                Self::new($(max_f64(self.$c, rhs.$c)),+)
            }

            /// Clamps each component to its own inclusive bounds.
            pub fn clamp(self, lo: Self, hi: Self) -> Self {
                Self::new($(clamp_f64(self.$c, lo.$c, hi.$c)),+)
            }

            /// Interpolates or extrapolates linearly, preserving the exact endpoints.
            pub fn lerp(self, rhs: Self, t: f64) -> Self {
                Self::new($(lerp_component(self.$c, rhs.$c, t)),+)
            }

            /// Squared Euclidean norm. This can overflow even for a finite length.
            #[inline]
            pub fn length_squared(self) -> f64 {
                self.dot(self)
            }

            #[inline]
            pub(super) fn max_abs(self) -> f64 {
                self.to_array().map(abs_f64).into_iter().fold(0.0, max_f64)
            }

            /// Euclidean norm, rescaling if the sum of squares overflows or underflows.
            pub fn length(self) -> f64 {
                let squared = self.length_squared();
                if squared.is_normal() || !self.is_finite() {
                    return sqrt_f64(squared);
                }
                let scale = self.max_abs();
                if scale == 0.0 {
                    0.0
                } else {
                    scale * sqrt_f64((self / scale).length_squared())
                }
            }

            /// Returns a unit vector or zero for zero and non-finite inputs.
            /// Dividing by the largest magnitude first also handles subnormal inputs.
            pub fn normalize_or_zero(self) -> Self {
                let scale = self.max_abs();
                if scale == 0.0 || !self.is_finite() {
                    return Self::ZERO;
                }
                let scaled = self / scale;
                let unit = scaled / sqrt_f64(scaled.length_squared());
                Self::new($(canonicalize_zero_f64(unit.$c)),+)
            }

            /// Returns a unit vector when `self` is finite and `||self||^2 > min_len_sq`, or
            /// [`Self::ZERO`] otherwise (including when `min_len_sq` is negative or non-finite).
            ///
            /// Rescales by the largest component magnitude before taking the square root so
            /// micro-scale vectors, normalized RL observations, and astronomical coordinates
            /// normalize without intermediate overflow or underflow. Passing `min_len_sq = 0.0`
            /// matches [`Self::normalize_or_zero`] bit-for-bit.
            pub fn normalize_or_zero_eps(self, min_len_sq: f64) -> Self {
                if !min_len_sq.is_finite() || min_len_sq < 0.0 {
                    return Self::ZERO;
                }
                let scale = self.max_abs();
                if scale == 0.0 || !self.is_finite() {
                    return Self::ZERO;
                }
                let scaled = self / scale;
                let scaled_len = sqrt_f64(scaled.length_squared());
                if min_len_sq > 0.0 && scale <= sqrt_f64(min_len_sq) / scaled_len {
                    return Self::ZERO;
                }
                let unit = scaled / scaled_len;
                Self::new($(canonicalize_zero_f64(unit.$c)),+)
            }
        }

        impl Add for $ty {
            type Output = Self;
            #[inline]
            fn add(self, rhs: Self) -> Self { Self::new($(self.$c + rhs.$c),+) }
        }
        impl Sub for $ty {
            type Output = Self;
            #[inline]
            fn sub(self, rhs: Self) -> Self { Self::new($(self.$c - rhs.$c),+) }
        }
        impl Add<f64> for $ty {
            type Output = Self;
            #[inline]
            fn add(self, rhs: f64) -> Self { self + Self::splat(rhs) }
        }
        impl Sub<f64> for $ty {
            type Output = Self;
            #[inline]
            fn sub(self, rhs: f64) -> Self { self - Self::splat(rhs) }
        }
        impl Neg for $ty {
            type Output = Self;
            #[inline]
            fn neg(self) -> Self { Self::new($(-self.$c),+) }
        }
        impl Mul for $ty {
            type Output = Self;
            #[inline]
            fn mul(self, rhs: Self) -> Self { Self::new($(self.$c * rhs.$c),+) }
        }
        impl Mul<f64> for $ty {
            type Output = Self;
            #[inline]
            fn mul(self, rhs: f64) -> Self { Self::new($(self.$c * rhs),+) }
        }
        impl Mul<$ty> for f64 {
            type Output = $ty;
            #[inline]
            fn mul(self, rhs: $ty) -> $ty { rhs * self }
        }
        impl Div<f64> for $ty {
            type Output = Self;
            #[inline]
            fn div(self, rhs: f64) -> Self { Self::new($(self.$c / rhs),+) }
        }
        impl Div for $ty {
            type Output = Self;
            #[inline]
            fn div(self, rhs: Self) -> Self { Self::new($(self.$c / rhs.$c),+) }
        }
        impl AddAssign for $ty {
            fn add_assign(&mut self, rhs: Self) { *self = *self + rhs; }
        }
        impl SubAssign for $ty {
            fn sub_assign(&mut self, rhs: Self) { *self = *self - rhs; }
        }
        impl MulAssign<f64> for $ty {
            fn mul_assign(&mut self, rhs: f64) { *self = *self * rhs; }
        }
        impl DivAssign<f64> for $ty {
            fn div_assign(&mut self, rhs: f64) { *self = *self / rhs; }
        }
    };
}

impl_vector!(DVec3, 3, x, y, z);
impl_vector!(DVec4, 4, x, y, z, w);
