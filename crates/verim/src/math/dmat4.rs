//! Column-major binary64 matrices.
use super::{
    DMat3, DQuat, DVec3, DVec4, Mat4, abs_f64,
    dmat::{Balanced, bound3},
};
use core::ops::Mul;

/// 4×4 binary64 matrix stored as contiguous columns. Multiplication acts on column vectors.
#[repr(C)]
#[derive(Copy, Clone, Debug, PartialEq)]
#[cfg_attr(feature = "bytemuck", derive(bytemuck::Pod, bytemuck::Zeroable))]
pub struct DMat4 {
    /// First column.
    pub x_axis: DVec4,
    /// Second column.
    pub y_axis: DVec4,
    /// Third column.
    pub z_axis: DVec4,
    /// Fourth column.
    pub w_axis: DVec4,
}

impl Default for DMat4 {
    fn default() -> Self {
        Self::IDENTITY
    }
}

impl DMat4 {
    /// Identity matrix.
    pub const IDENTITY: Self = Self::from_cols(DVec4::X, DVec4::Y, DVec4::Z, DVec4::W);
    /// All-zero matrix.
    pub const ZERO: Self = Self::from_cols(DVec4::ZERO, DVec4::ZERO, DVec4::ZERO, DVec4::ZERO);

    /// Constructs a matrix from its columns.
    pub const fn from_cols(x_axis: DVec4, y_axis: DVec4, z_axis: DVec4, w_axis: DVec4) -> Self {
        Self {
            x_axis,
            y_axis,
            z_axis,
            w_axis,
        }
    }

    /// Reads columns from a flat column-major array.
    pub const fn from_cols_array(a: &[f64; 16]) -> Self {
        Self::from_cols(
            DVec4::new(a[0], a[1], a[2], a[3]),
            DVec4::new(a[4], a[5], a[6], a[7]),
            DVec4::new(a[8], a[9], a[10], a[11]),
            DVec4::new(a[12], a[13], a[14], a[15]),
        )
    }

    /// Returns the components in column-major order.
    pub const fn to_cols_array(self) -> [f64; 16] {
        let Self {
            x_axis: x,
            y_axis: y,
            z_axis: z,
            w_axis: w,
        } = self;
        [
            x.x, x.y, x.z, x.w, y.x, y.y, y.z, y.w, z.x, z.y, z.z, z.w, w.x, w.y, w.z, w.w,
        ]
    }

    /// Constructs an affine translation.
    pub const fn from_translation(t: DVec3) -> Self {
        Self::from_cols(DVec4::X, DVec4::Y, DVec4::Z, DVec4::extend(t, 1.0))
    }

    /// Constructs an affine scale along the coordinate axes.
    pub const fn from_scale(s: DVec3) -> Self {
        Self::from_cols(
            DVec4::new(s.x, 0.0, 0.0, 0.0),
            DVec4::new(0.0, s.y, 0.0, 0.0),
            DVec4::new(0.0, 0.0, s.z, 0.0),
            DVec4::W,
        )
    }

    /// Constructs an affine rotation from a unit quaternion.
    pub fn from_quat(q: DQuat) -> Self {
        Self::from_rotation_translation(q, DVec3::ZERO)
    }

    /// Rotates by a unit quaternion, then translates.
    pub fn from_rotation_translation(q: DQuat, t: DVec3) -> Self {
        Self::from_scale_rotation_translation(DVec3::ONE, q, t)
    }

    /// Scales, rotates by a unit quaternion, then translates.
    pub fn from_scale_rotation_translation(s: DVec3, q: DQuat, t: DVec3) -> Self {
        let r = DMat3::from_quat(q);
        Self::from_cols(
            DVec4::extend(r.x_axis * s.x, 0.0),
            DVec4::extend(r.y_axis * s.y, 0.0),
            DVec4::extend(r.z_axis * s.z, 0.0),
            DVec4::extend(t, 1.0),
        )
    }

    /// Widens each component of a binary32 matrix.
    pub fn from_f32(m: Mat4) -> Self {
        Self::from_cols_array(&m.to_cols_array().map(f64::from))
    }

    /// Rounds each component to binary32.
    pub fn to_f32(self) -> Mat4 {
        Mat4::from_cols_array(&self.to_cols_array().map(|x| x as f32))
    }

    /// Transforms a point with W = 1, without perspective division.
    pub fn transform_point3(self, p: DVec3) -> DVec3 {
        self.mul_vec4(DVec4::extend(p, 1.0)).truncate()
    }

    /// Transforms a direction with W = 0, ignoring translation.
    pub fn transform_vector3(self, v: DVec3) -> DVec3 {
        self.mul_vec4(DVec4::extend(v, 0.0)).truncate()
    }

    /// Right-handed view looking from the eye toward the target along camera −Z.
    /// Degenerate bases and non-finite inputs or outputs return zero.
    pub fn look_at_rh(eye: DVec3, target: DVec3, up: DVec3) -> Self {
        let delta = target - eye;
        let forward = if delta.is_finite() {
            delta
        } else {
            target * 0.5 - eye * 0.5
        }
        .normalize_or_zero();
        let right = forward.cross(up.normalize_or_zero());
        let epsilon = 8.0 * f64::EPSILON;
        if right.length_squared() <= epsilon * epsilon {
            return Self::ZERO;
        }
        let right = right.normalize_or_zero();
        let up = right.cross(forward);
        let view = Self::from_cols(
            DVec4::new(right.x, up.x, -forward.x, 0.0),
            DVec4::new(right.y, up.y, -forward.y, 0.0),
            DVec4::new(right.z, up.z, -forward.z, 0.0),
            DVec4::new(-right.dot(eye), -up.dot(eye), forward.dot(eye), 1.0),
        );
        if view.is_finite() { view } else { Self::ZERO }
    }

    /// Right-handed orthographic projection. X and Y map to [-1, 1],
    /// and camera depths −near and −far map to zero and one respectively.
    /// Degenerate spans and non-finite inputs or outputs return zero.
    pub fn orthographic_rh(
        left: f64,
        right: f64,
        bottom: f64,
        top: f64,
        z_near: f64,
        z_far: f64,
    ) -> Self {
        if ![left, right, bottom, top, z_near, z_far]
            .into_iter()
            .all(f64::is_finite)
            || left == right
            || bottom == top
            || z_near == z_far
        {
            return Self::ZERO;
        }
        // Halve both bounds when either their sum or their difference overflows.
        let axis = |a: f64, b: f64| {
            let k = if (a + b).is_finite() && (b - a).is_finite() {
                1.0
            } else {
                0.5
            };
            let (a, b) = (a * k, b * k);
            let span = b - a;
            (2.0 * k / span, -(a + b) / span)
        };
        let (x, tx) = axis(left, right);
        let (y, ty) = axis(bottom, top);
        let depth = z_near - z_far;
        let (z, tz) = if depth.is_finite() {
            (1.0 / depth, z_near / depth)
        } else {
            let half = z_near * 0.5 - z_far * 0.5;
            (0.5 / half, (z_near * 0.5) / half)
        };
        let m = Self::from_cols(
            DVec4::X * x,
            DVec4::Y * y,
            DVec4::Z * z,
            DVec4::new(tx, ty, tz, 1.0),
        );
        if m.is_finite() { m } else { Self::ZERO }
    }

    /// Swaps rows and columns.
    pub const fn transpose(self) -> Self {
        let Self {
            x_axis: x,
            y_axis: y,
            z_axis: z,
            w_axis: w,
        } = self;
        Self::from_cols(
            DVec4::new(x.x, y.x, z.x, w.x),
            DVec4::new(x.y, y.y, z.y, w.y),
            DVec4::new(x.z, y.z, z.z, w.z),
            DVec4::new(x.w, y.w, z.w, w.w),
        )
    }

    /// Multiplies a column vector.
    #[inline]
    pub fn mul_vec4(self, v: DVec4) -> DVec4 {
        (self.x_axis * v.x + self.y_axis * v.y) + (self.z_axis * v.z + self.w_axis * v.w)
    }

    /// Multiplies two matrices, applying the right operand first.
    #[inline]
    pub fn mul_mat4(self, rhs: Self) -> Self {
        Self::from_cols(
            self.mul_vec4(rhs.x_axis),
            self.mul_vec4(rhs.y_axis),
            self.mul_vec4(rhs.z_axis),
            self.mul_vec4(rhs.w_axis),
        )
    }

    /// Returns whether every component is finite.
    pub fn is_finite(self) -> bool {
        self.x_axis.is_finite()
            && self.y_axis.is_finite()
            && self.z_axis.is_finite()
            && self.w_axis.is_finite()
    }

    fn balanced(self) -> Balanced<4> {
        Balanced::new([self.x_axis, self.y_axis, self.z_axis, self.w_axis].map(DVec4::to_array))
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
        let [x, y, z, w] = b.columns.map(DVec4::from_array);
        b.determinant(x.dot(cofactors(y, z, w)))
    }

    /// Inverts a general matrix, returning zero for numerical singularity,
    /// non-finite input or a non-finite result. The determinant need not fit in binary64.
    pub fn inverse_or_zero(self) -> Self {
        if !self.is_finite() {
            return Self::ZERO;
        }
        let b = self.balanced();
        if b.wide {
            let [x, y, z, w] = b.wide_inverse().map(DVec4::from_array);
            return Self::from_cols(x, y, z, w);
        }
        let [x, y, z, w] = b.columns.map(DVec4::from_array);
        let c = cofactors(y, z, w);
        let det = x.dot(c);
        let rest = [y, z, w];
        let bound = DVec4::new(
            bound3(rest.map(|v| DVec3::new(v.y, v.z, v.w))),
            bound3(rest.map(|v| DVec3::new(v.x, v.z, v.w))),
            bound3(rest.map(|v| DVec3::new(v.x, v.y, v.w))),
            bound3(rest.map(DVec4::truncate)),
        );
        if abs_f64(det) <= 8.0 * f64::EPSILON * x.abs().dot(bound) {
            return Self::ZERO;
        }
        let adj = Self::from_cols(
            c,
            -cofactors(x, z, w),
            cofactors(x, y, w),
            -cofactors(x, y, z),
        )
        .transpose();
        let cols = [adj.x_axis, adj.y_axis, adj.z_axis, adj.w_axis].map(DVec4::to_array);
        let [x, y, z, w] = b.inverse(cols, det).map(DVec4::from_array);
        Self::from_cols(x, y, z, w)
    }
}

impl Mul for DMat4 {
    type Output = Self;
    fn mul(self, rhs: Self) -> Self {
        self.mul_mat4(rhs)
    }
}

impl Mul<DVec4> for DMat4 {
    type Output = DVec4;
    fn mul(self, rhs: DVec4) -> DVec4 {
        self.mul_vec4(rhs)
    }
}

// Signed three-row minors, with the six two-row minors of b and c shared.
fn cofactors(a: DVec4, b: DVec4, c: DVec4) -> DVec4 {
    let xy = b.x * c.y - b.y * c.x;
    let xz = b.x * c.z - b.z * c.x;
    let xw = b.x * c.w - b.w * c.x;
    let yz = b.y * c.z - b.z * c.y;
    let yw = b.y * c.w - b.w * c.y;
    let zw = b.z * c.w - b.w * c.z;
    DVec4::new(
        a.y * zw - a.z * yw + a.w * yz,
        -a.x * zw + a.z * xw - a.w * xz,
        a.x * yw - a.y * xw + a.w * xy,
        -a.x * yz + a.y * xz - a.z * xy,
    )
}
