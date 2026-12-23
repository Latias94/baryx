//! Route-A deterministic POD math primitives and scalar IEEE-754 helpers (ADR-0001, ADR-0002).

/// Software subnormal flush threshold (`1e-20`), 18 orders of magnitude above `f32::MIN_POSITIVE`.
pub const SUBNORMAL_FLUSH_THRESHOLD: f32 = 1.0e-20;

/// Bitwise absolute value clearing the IEEE-754 sign bit (`abs_f32(-0.0) == +0.0`).
#[inline(always)]
pub const fn abs_f32(x: f32) -> f32 {
    f32::from_bits(x.to_bits() & 0x7FFF_FFFF)
}

/// Canonicalizes `-0.0` to `+0.0` while leaving every other finite value bit-identical.
#[inline(always)]
pub fn canonicalize_zero_f32(x: f32) -> f32 {
    x + 0.0
}

/// Flushes tiny magnitudes below [`SUBNORMAL_FLUSH_THRESHOLD`] to `+0.0` deterministically.
///
/// Prevents native x86/ARM subnormal microcode stalls while preserving `FTZ=0` parity with WASM.
///
/// ```
/// use baryx_foundation::math::flush_subnormal_f32;
///
/// assert_eq!(flush_subnormal_f32(-1.0e-30).to_bits(), 0.0_f32.to_bits());
/// assert_eq!(flush_subnormal_f32(1.5), 1.5);
/// ```
#[inline(always)]
pub fn flush_subnormal_f32(x: f32) -> f32 {
    if abs_f32(x) < SUBNORMAL_FLUSH_THRESHOLD {
        0.0
    } else {
        x
    }
}

/// Canonical deterministic minimum matching SSE2 `_mm_min_ps(a, b)` semantics (`a < b ? a : b`).
#[inline(always)]
pub fn min_f32(a: f32, b: f32) -> f32 {
    if a < b { a } else { b }
}

/// Canonical deterministic maximum matching SSE2 `_mm_max_ps(a, b)` semantics (`a > b ? a : b`).
#[inline(always)]
pub fn max_f32(a: f32, b: f32) -> f32 {
    if a > b { a } else { b }
}

/// Canonical clamp-to-non-negative returning `+0.0` for both `+0.0` and `-0.0`.
#[inline(always)]
pub fn max_zero_f32(a: f32) -> f32 {
    if a > 0.0 { a } else { 0.0 }
}

/// Canonical deterministic clamp onto `[lo, hi]`.
#[inline(always)]
pub fn clamp_f32(x: f32, lo: f32, hi: f32) -> f32 {
    min_f32(max_f32(x, lo), hi)
}

/// 2D single-precision vector with `#[repr(C)]` layout matching `glam::Vec2`.
#[repr(C)]
#[derive(Copy, Clone, Debug, Default, PartialEq)]
pub struct Vec2 {
    /// X coordinate.
    pub x: f32,
    /// Y coordinate.
    pub y: f32,
}

impl Vec2 {
    /// Zero vector `(0.0, 0.0)`.
    pub const ZERO: Self = Self { x: 0.0, y: 0.0 };

    /// Creates a new 2D vector.
    #[inline(always)]
    pub const fn new(x: f32, y: f32) -> Self {
        Self { x, y }
    }

    /// Canonical dot product `(a.x * b.x) + (a.y * b.y)` without FMA.
    #[inline(always)]
    pub fn dot(self, rhs: Self) -> f32 {
        (self.x * rhs.x) + (self.y * rhs.y)
    }

    /// Returns `true` if both components are finite.
    #[inline(always)]
    pub fn is_finite(self) -> bool {
        self.x.is_finite() && self.y.is_finite()
    }
}

/// 3D single-precision vector with `#[repr(C)]` layout matching `glam::Vec3`.
#[repr(C)]
#[derive(Copy, Clone, Debug, Default, PartialEq)]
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

    /// Creates a new 3D vector.
    #[inline(always)]
    pub const fn new(x: f32, y: f32, z: f32) -> Self {
        Self { x, y, z }
    }

    /// Canonical left-associated dot product `((a.x * b.x) + (a.y * b.y)) + (a.z * b.z)`.
    #[inline(always)]
    pub fn dot(self, rhs: Self) -> f32 {
        ((self.x * rhs.x) + (self.y * rhs.y)) + (self.z * rhs.z)
    }

    /// Returns `true` if all three components are finite.
    #[inline(always)]
    pub fn is_finite(self) -> bool {
        self.x.is_finite() && self.y.is_finite() && self.z.is_finite()
    }
}

/// 2D double-precision world position (`#[repr(C)]` matching `glam::DVec2`).
#[repr(C)]
#[derive(Copy, Clone, Debug, Default, PartialEq)]
pub struct DVec2 {
    /// X world coordinate.
    pub x: f64,
    /// Y world coordinate.
    pub y: f64,
}

/// 3D double-precision world position (`#[repr(C)]` matching `glam::DVec3`).
#[repr(C)]
#[derive(Copy, Clone, Debug, Default, PartialEq)]
pub struct DVec3 {
    /// X world coordinate.
    pub x: f64,
    /// Y world coordinate.
    pub y: f64,
    /// Z world coordinate.
    pub z: f64,
}

/// 2D unit complex rotation `(cos, sin)`.
#[repr(C)]
#[derive(Copy, Clone, Debug, PartialEq)]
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
}

/// 3D unit quaternion with `#[repr(C)]` `(x, y, z, w)` layout matching `glam::Quat`.
#[repr(C)]
#[derive(Copy, Clone, Debug, PartialEq)]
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
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn abs_and_zero_canonicalization_match_contract() {
        assert_eq!(abs_f32(-0.0).to_bits(), 0.0_f32.to_bits());
        assert_eq!(canonicalize_zero_f32(-0.0).to_bits(), 0.0_f32.to_bits());
        assert_eq!(max_zero_f32(-0.0).to_bits(), 0.0_f32.to_bits());
        assert_eq!(flush_subnormal_f32(-1.0e-39).to_bits(), 0.0_f32.to_bits());
        assert_eq!(flush_subnormal_f32(1.0e-19), 1.0e-19);
    }

    #[test]
    fn min_max_match_sse_operand_order() {
        assert_eq!(min_f32(-0.0, 0.0).to_bits(), 0.0_f32.to_bits());
        assert_eq!(min_f32(0.0, -0.0).to_bits(), (-0.0_f32).to_bits());
        assert_eq!(min_f32(f32::NAN, 2.0), 2.0);
        assert_eq!(max_f32(f32::NAN, 2.0), 2.0);
    }
}
