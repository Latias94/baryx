//! Single-precision deterministic rotations (`Rot2` and `Quat`).

use core::ops::{Mul, Neg};

use super::super::scalar::{
    SUBNORMAL_FLUSH_THRESHOLD, abs_f32, canonicalize_zero_f32, sqrt_f32, sqrt_f32_nonneg,
};
use super::super::trig::{acos, atan2, sin_cos, sin_cos_first_quadrant, slerp_sines};
use super::{Mat3, Vec2, Vec3, Vec4};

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
    /// Principal signed angle in radians.
    pub fn to_radians(self) -> f32 {
        atan2(self.sin, self.cos)
    }
    /// Dot product of the complex components.
    pub fn dot(self, rhs: Self) -> f32 {
        self.cos * rhs.cos + self.sin * rhs.sin
    }
    /// Normalizes above the squared length threshold, returning zero on invalid input.
    pub fn normalize_or_zero_eps(self, min_len_sq: f32) -> Self {
        let v = Vec2::new(self.cos, self.sin).normalize_or_zero_eps(min_len_sq);
        Self { cos: v.x, sin: v.y }
    }
    /// Normalizes above the squared length threshold, falling back to identity.
    pub fn normalize_or_identity_eps(self, min_len_sq: f32) -> Self {
        let q = self.normalize_or_zero_eps(min_len_sq);
        if q.cos == 0.0 && q.sin == 0.0 {
            Self::IDENTITY
        } else {
            q
        }
    }
    /// Normalized chord interpolation, using the angular midpoint for antipodes.
    pub fn nlerp(self, rhs: Self, t: f32) -> Self {
        if t == 0.0 {
            return self;
        }
        if t == 1.0 {
            return rhs;
        }
        let q = Self {
            cos: self.cos * (1.0 - t) + rhs.cos * t,
            sin: self.sin * (1.0 - t) + rhs.sin * t,
        };
        if q.cos == 0.0 && q.sin == 0.0 {
            self.slerp(rhs, t)
        } else {
            q.normalize()
        }
    }
    /// Constant-speed interpolation along the shortest signed arc.
    pub fn slerp(self, rhs: Self, t: f32) -> Self {
        if t == 0.0 {
            return self;
        }
        if t == 1.0 {
            return rhs;
        }
        self.integrate_angular_velocity(self.inv_mul(rhs).to_radians(), t)
    }
    /// Advances a rotation by constant angular velocity in radians per second.
    pub fn integrate_angular_velocity(self, omega: f32, dt: f32) -> Self {
        (self * Self::from_radians(omega * dt)).normalize()
    }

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

    /// Normalizes `self` when finite and `||self||^2 > min_len_sq`, returning the all-zero
    /// quaternion `(0, 0, 0, 0)` otherwise (including when `min_len_sq` is negative or non-finite).
    ///
    /// Unlike [`Self::normalize`], which hardcodes the MKS physics threshold `1e-20`, this
    /// explicit-threshold overload serves micro-scale, normalized RL observation, and
    /// astronomical domains. Use [`Self::normalize_or_identity_eps`] if a degenerate input
    /// should fall back to [`Self::IDENTITY`].
    #[inline(always)]
    pub fn normalize_or_zero_eps(self, min_len_sq: f32) -> Self {
        let unit = Vec4::new(self.x, self.y, self.z, self.w).normalize_or_zero_eps(min_len_sq);
        Self::from_xyzw(unit.x, unit.y, unit.z, unit.w)
    }

    /// Normalizes `self` when finite and `||self||^2 > min_len_sq`, returning [`Self::IDENTITY`]
    /// otherwise (including when `min_len_sq` is negative or non-finite).
    #[inline(always)]
    pub fn normalize_or_identity_eps(self, min_len_sq: f32) -> Self {
        let unit = Vec4::new(self.x, self.y, self.z, self.w).normalize_or_zero_eps(min_len_sq);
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
