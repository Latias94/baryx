//! Double-precision rotations without trigonometric dependencies.
use super::{DMat3, DMat4, DVec3, DVec4, Quat, canonicalize_zero_f64};
use core::ops::{Mul, Neg};

/// Binary64 quaternion in X, Y, Z, W order. Rotations use unit quaternions.
#[repr(C)]
#[derive(Copy, Clone, Debug, PartialEq)]
#[cfg_attr(feature = "bytemuck", derive(bytemuck::Pod, bytemuck::Zeroable))]
pub struct DQuat {
    /// Imaginary X component.
    pub x: f64,
    /// Imaginary Y component.
    pub y: f64,
    /// Imaginary Z component.
    pub z: f64,
    /// Real component.
    pub w: f64,
}

impl Default for DQuat {
    fn default() -> Self {
        Self::IDENTITY
    }
}

impl DQuat {
    /// Identity rotation.
    pub const IDENTITY: Self = Self::from_xyzw(0.0, 0.0, 0.0, 1.0);

    /// Constructs a quaternion without normalizing its components.
    pub const fn from_xyzw(x: f64, y: f64, z: f64, w: f64) -> Self {
        Self { x, y, z, w }
    }

    /// Widens each component without changing the rotation's sign or normalizing.
    pub const fn from_f32(q: Quat) -> Self {
        Self::from_xyzw(q.x as f64, q.y as f64, q.z as f64, q.w as f64)
    }

    /// Rounds each component to binary32 without normalizing.
    pub const fn to_f32(self) -> Quat {
        Quat::from_xyzw(self.x as f32, self.y as f32, self.z as f32, self.w as f32)
    }

    /// Extracts a unit quaternion in the canonical hemisphere from a right-handed
    /// orthonormal matrix. Non-finite input returns identity.
    pub fn from_rotation_matrix(m: DMat3) -> Self {
        if !m.is_finite() {
            return Self::IDENTITY;
        }
        let (x, y, z) = (m.x_axis, m.y_axis, m.z_axis);
        let trace = x.x + y.y + z.z;
        // Each branch constructs 4*q_i*q with |q_i| >= 1/2, including at half turns.
        let q = if trace > 0.0 {
            Self::from_xyzw(y.z - z.y, z.x - x.z, x.y - y.x, 1.0 + trace)
        } else if x.x >= y.y && x.x >= z.z {
            Self::from_xyzw(1.0 + x.x - y.y - z.z, x.y + y.x, z.x + x.z, y.z - z.y)
        } else if y.y >= z.z {
            Self::from_xyzw(x.y + y.x, 1.0 + y.y - x.x - z.z, y.z + z.y, z.x - x.z)
        } else {
            Self::from_xyzw(z.x + x.z, y.z + z.y, 1.0 + z.z - x.x - y.y, x.y - y.x)
        };
        q.normalize_or_identity().canonicalize_hemisphere()
    }

    fn components(self) -> DVec4 {
        DVec4::new(self.x, self.y, self.z, self.w)
    }

    fn from_components(v: DVec4) -> Self {
        Self::from_xyzw(v.x, v.y, v.z, v.w)
    }

    /// Four-component dot product.
    pub fn dot(self, rhs: Self) -> f64 {
        self.components().dot(rhs.components())
    }

    /// Squared quaternion norm.
    pub fn length_squared(self) -> f64 {
        self.dot(self)
    }

    /// Quaternion norm with rescaling at extreme magnitudes.
    pub fn length(self) -> f64 {
        self.components().length()
    }

    /// Normalizes finite nonzero inputs, returning identity otherwise.
    pub fn normalize_or_identity(self) -> Self {
        let v = self.components().normalize_or_zero();
        if v == DVec4::ZERO {
            Self::IDENTITY
        } else {
            Self::from_components(v)
        }
    }

    /// Normalizes `self` when finite and `||self||^2 > min_len_sq`, returning the all-zero
    /// quaternion `(0, 0, 0, 0)` otherwise (including when `min_len_sq` is negative or non-finite).
    ///
    /// Use [`Self::normalize_or_identity_eps`] if degenerate inputs should fall back to
    /// [`Self::IDENTITY`].
    pub fn normalize_or_zero_eps(self, min_len_sq: f64) -> Self {
        Self::from_components(self.components().normalize_or_zero_eps(min_len_sq))
    }

    /// Normalizes `self` when finite and `||self||^2 > min_len_sq`, returning [`Self::IDENTITY`]
    /// otherwise (including when `min_len_sq` is negative or non-finite).
    pub fn normalize_or_identity_eps(self, min_len_sq: f64) -> Self {
        let v = self.components().normalize_or_zero_eps(min_len_sq);
        if v == DVec4::ZERO {
            Self::IDENTITY
        } else {
            Self::from_components(v)
        }
    }

    /// Negates the imaginary part. For a unit quaternion this undoes the rotation.
    pub const fn conjugate(self) -> Self {
        Self::from_xyzw(-self.x, -self.y, -self.z, self.w)
    }

    /// Returns the conjugate divided by the squared norm, including for non-unit inputs.
    /// Returns identity for zero, non-finite inputs or a non-finite result.
    pub fn inverse(self) -> Self {
        let v = self.conjugate().components();
        let scale = v.max_abs();
        if scale == 0.0 || !v.is_finite() {
            return Self::IDENTITY;
        }
        let scaled = v / scale;
        let inv = (scaled / scaled.length_squared()) / scale;
        if inv.is_finite() {
            Self::from_components(inv)
        } else {
            Self::IDENTITY
        }
    }

    /// Selects the sign with positive first nonzero component in W, X, Y, Z order
    /// and clears all negative zeros.
    pub fn canonicalize_hemisphere(self) -> Self {
        let first = [self.w, self.x, self.y, self.z]
            .into_iter()
            .find(|&c| c != 0.0)
            .unwrap_or(0.0);
        let q = if first < 0.0 { -self } else { self };
        Self::from_components(DVec4::from_array(
            q.components().to_array().map(canonicalize_zero_f64),
        ))
    }

    /// Hamilton product. The right operand's rotation acts first.
    pub fn mul_quat(self, rhs: Self) -> Self {
        let a = self.components().truncate();
        let b = rhs.components().truncate();
        let v = b * self.w + a * rhs.w + a.cross(b);
        Self::from_xyzw(v.x, v.y, v.z, self.w * rhs.w - a.dot(b))
    }

    /// Rotates a vector by this unit quaternion.
    pub fn rotate_vec3(self, v: DVec3) -> DVec3 {
        let axis = self.components().truncate();
        let t = axis.cross(v) * 2.0;
        v + t * self.w + axis.cross(t)
    }

    /// Applies the inverse rotation of this unit quaternion.
    pub fn inv_rotate_vec3(self, v: DVec3) -> DVec3 {
        self.conjugate().rotate_vec3(v)
    }

    /// Converts a unit quaternion to a rotation matrix.
    pub fn to_mat3(self) -> DMat3 {
        DMat3::from_quat(self)
    }

    /// Converts a unit quaternion to an affine rotation with zero translation.
    pub fn to_mat4(self) -> DMat4 {
        DMat4::from_quat(self)
    }

    /// Returns whether every component is finite.
    pub fn is_finite(self) -> bool {
        self.components().is_finite()
    }

    /// Shortest-arc normalized linear interpolation between unit quaternions.
    /// Preserves endpoints verbatim and resolves half-turn ties in the canonical hemisphere.
    pub fn nlerp(self, rhs: Self, t: f64) -> Self {
        if t == 0.0 {
            return self;
        }
        if t == 1.0 {
            return rhs;
        }
        let dot = self.dot(rhs);
        let (a, b) = if dot == 0.0 {
            (
                self.canonicalize_hemisphere(),
                rhs.canonicalize_hemisphere(),
            )
        } else if dot < 0.0 {
            (self, -rhs)
        } else {
            (self, rhs)
        };
        Self::from_components(a.components() * (1.0 - t) + b.components() * t)
            .normalize_or_identity()
    }
}

impl Neg for DQuat {
    type Output = Self;
    fn neg(self) -> Self {
        Self::from_xyzw(-self.x, -self.y, -self.z, -self.w)
    }
}

impl Mul for DQuat {
    type Output = Self;
    fn mul(self, rhs: Self) -> Self {
        self.mul_quat(rhs)
    }
}

impl Mul<DVec3> for DQuat {
    type Output = DVec3;
    fn mul(self, rhs: DVec3) -> DVec3 {
        self.rotate_vec3(rhs)
    }
}
