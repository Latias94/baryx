//! Column-major binary64 matrices.
use super::{
    DQuat, DVec3, Mat3, Vec3, abs_f64,
    dmat::{Balanced, bound3},
};
use core::ops::Mul;

/// 3×3 binary64 matrix stored as contiguous columns. Multiplication acts on column vectors.
#[repr(C)]
#[derive(Copy, Clone, Debug, PartialEq)]
#[cfg_attr(feature = "bytemuck", derive(bytemuck::Pod, bytemuck::Zeroable))]
pub struct DMat3 {
    /// First column.
    pub x_axis: DVec3,
    /// Second column.
    pub y_axis: DVec3,
    /// Third column.
    pub z_axis: DVec3,
}

impl Default for DMat3 {
    fn default() -> Self {
        Self::IDENTITY
    }
}

impl DMat3 {
    /// Identity matrix.
    pub const IDENTITY: Self = Self::from_cols(DVec3::X, DVec3::Y, DVec3::Z);
    /// All-zero matrix.
    pub const ZERO: Self = Self::from_cols(DVec3::ZERO, DVec3::ZERO, DVec3::ZERO);

    /// Constructs a matrix from its columns.
    pub const fn from_cols(x_axis: DVec3, y_axis: DVec3, z_axis: DVec3) -> Self {
        Self {
            x_axis,
            y_axis,
            z_axis,
        }
    }

    /// Reads columns from a flat column-major array.
    pub const fn from_cols_array(a: &[f64; 9]) -> Self {
        Self::from_cols(
            DVec3::new(a[0], a[1], a[2]),
            DVec3::new(a[3], a[4], a[5]),
            DVec3::new(a[6], a[7], a[8]),
        )
    }

    /// Returns the components in column-major order.
    pub const fn to_cols_array(self) -> [f64; 9] {
        let Self {
            x_axis: x,
            y_axis: y,
            z_axis: z,
        } = self;
        [x.x, x.y, x.z, y.x, y.y, y.z, z.x, z.y, z.z]
    }

    /// Constructs a diagonal matrix.
    pub const fn from_diagonal(d: DVec3) -> Self {
        Self::from_cols(
            DVec3::new(d.x, 0.0, 0.0),
            DVec3::new(0.0, d.y, 0.0),
            DVec3::new(0.0, 0.0, d.z),
        )
    }

    /// Builds a rotation matrix from a unit quaternion.
    pub fn from_quat(q: DQuat) -> Self {
        let (x, y, z) = (q.x + q.x, q.y + q.y, q.z + q.z);
        let (xx, xy, xz) = (q.x * x, q.x * y, q.x * z);
        let (yy, yz, zz) = (q.y * y, q.y * z, q.z * z);
        let (wx, wy, wz) = (q.w * x, q.w * y, q.w * z);
        Self::from_cols(
            DVec3::new(1.0 - (yy + zz), xy + wz, xz - wy),
            DVec3::new(xy - wz, 1.0 - (xx + zz), yz + wx),
            DVec3::new(xz + wy, yz - wx, 1.0 - (xx + yy)),
        )
    }

    /// Widens a binary32 matrix component by component.
    pub fn from_f32(m: Mat3) -> Self {
        Self::from_cols(m.x_axis.into(), m.y_axis.into(), m.z_axis.into())
    }

    /// Rounds each component to binary32.
    pub fn to_f32(self) -> Mat3 {
        let narrow = |c: DVec3| Vec3::new(c.x as f32, c.y as f32, c.z as f32);
        Mat3 {
            x_axis: narrow(self.x_axis),
            y_axis: narrow(self.y_axis),
            z_axis: narrow(self.z_axis),
        }
    }

    /// Swaps rows and columns.
    pub const fn transpose(self) -> Self {
        let Self {
            x_axis: x,
            y_axis: y,
            z_axis: z,
        } = self;
        Self::from_cols(
            DVec3::new(x.x, y.x, z.x),
            DVec3::new(x.y, y.y, z.y),
            DVec3::new(x.z, y.z, z.z),
        )
    }

    /// Multiplies a column vector.
    #[inline]
    pub fn mul_vec3(self, v: DVec3) -> DVec3 {
        self.x_axis * v.x + self.y_axis * v.y + self.z_axis * v.z
    }

    /// Multiplies two matrices, applying the right operand first.
    #[inline]
    pub fn mul_mat3(self, rhs: Self) -> Self {
        Self::from_cols(
            self.mul_vec3(rhs.x_axis),
            self.mul_vec3(rhs.y_axis),
            self.mul_vec3(rhs.z_axis),
        )
    }

    /// Returns whether every component is finite.
    pub fn is_finite(self) -> bool {
        self.x_axis.is_finite() && self.y_axis.is_finite() && self.z_axis.is_finite()
    }

    fn balanced(self) -> Balanced<3> {
        Balanced::new([self.x_axis, self.y_axis, self.z_axis].map(DVec3::to_array))
    }

    /// Returns the determinant with power-of-two scaling of intermediate products.
    pub fn determinant(self) -> f64 {
        if !self.is_finite() {
            return f64::NAN;
        }
        let b = self.balanced();
        if b.wide {
            return b.wide_det();
        }
        let [x, y, z] = b.columns.map(DVec3::from_array);
        b.determinant(x.dot(y.cross(z)))
    }

    /// Returns the inverse or zero for non-finite input, numerical singularity
    /// or a non-finite result. The determinant itself need not fit in binary64.
    pub fn inverse_or_zero(self) -> Self {
        if !self.is_finite() {
            return Self::ZERO;
        }
        let b = self.balanced();
        if b.wide {
            let [x, y, z] = b.wide_inverse().map(DVec3::from_array);
            return Self::from_cols(x, y, z);
        }
        let [x, y, z] = b.columns.map(DVec3::from_array);
        let yz = y.cross(z);
        let det = x.dot(yz);
        if abs_f64(det) <= 8.0 * f64::EPSILON * bound3([x, y, z]) {
            return Self::ZERO;
        }
        let adj = Self::from_cols(yz, z.cross(x), x.cross(y)).transpose();
        let cols = [adj.x_axis, adj.y_axis, adj.z_axis].map(DVec3::to_array);
        let [x, y, z] = b.inverse(cols, det).map(DVec3::from_array);
        Self::from_cols(x, y, z)
    }
}

impl Mul for DMat3 {
    type Output = Self;
    fn mul(self, rhs: Self) -> Self {
        self.mul_mat3(rhs)
    }
}

impl Mul<DVec3> for DMat3 {
    type Output = DVec3;
    fn mul(self, rhs: DVec3) -> DVec3 {
        self.mul_vec3(rhs)
    }
}
