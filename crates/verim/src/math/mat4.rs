//! Column-major transforms and right-handed camera projections.

use core::ops::Mul;

use super::{Mat3, Quat, Transform3, Vec3, Vec4, abs_f64, canonicalize_zero_f32, sqrt_f64, tan};

/// Four-by-four matrix stored as four contiguous columns of binary32 values.
///
/// Multiplication uses column vectors. Projection constructors use right-handed camera space
/// looking down negative Z and clip-space depth in `[0, 1]` (WebGPU, Vulkan, Direct3D).
#[repr(C)]
#[derive(Copy, Clone, Debug, PartialEq)]
#[cfg_attr(feature = "bytemuck", derive(bytemuck::Pod, bytemuck::Zeroable))]
pub struct Mat4 {
    /// First column.
    pub x_axis: Vec4,
    /// Second column.
    pub y_axis: Vec4,
    /// Third column.
    pub z_axis: Vec4,
    /// Fourth column.
    pub w_axis: Vec4,
}

impl Default for Mat4 {
    fn default() -> Self {
        Self::IDENTITY
    }
}

impl Mat4 {
    /// Identity matrix.
    pub const IDENTITY: Self = Self::from_cols(Vec4::X, Vec4::Y, Vec4::Z, Vec4::W);
    /// All-zero matrix.
    pub const ZERO: Self = Self::from_cols(Vec4::ZERO, Vec4::ZERO, Vec4::ZERO, Vec4::ZERO);

    /// Constructs a matrix from four columns.
    #[inline]
    pub const fn from_cols(x_axis: Vec4, y_axis: Vec4, z_axis: Vec4, w_axis: Vec4) -> Self {
        Self {
            x_axis,
            y_axis,
            z_axis,
            w_axis,
        }
    }

    /// Constructs a matrix from column-major components, with no arithmetic.
    #[inline]
    pub const fn from_cols_array(a: &[f32; 16]) -> Self {
        Self::from_cols(
            Vec4::new(a[0], a[1], a[2], a[3]),
            Vec4::new(a[4], a[5], a[6], a[7]),
            Vec4::new(a[8], a[9], a[10], a[11]),
            Vec4::new(a[12], a[13], a[14], a[15]),
        )
    }

    /// Returns column-major components, with no arithmetic.
    #[inline]
    pub const fn to_cols_array(self) -> [f32; 16] {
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
    #[inline]
    pub const fn from_translation(translation: Vec3) -> Self {
        Self::from_cols(Vec4::X, Vec4::Y, Vec4::Z, Vec4::extend(translation, 1.0))
    }

    /// Constructs a diagonal affine scale.
    #[inline]
    pub const fn from_scale(scale: Vec3) -> Self {
        Self::from_cols(
            Vec4::new(scale.x, 0.0, 0.0, 0.0),
            Vec4::new(0.0, scale.y, 0.0, 0.0),
            Vec4::new(0.0, 0.0, scale.z, 0.0),
            Vec4::W,
        )
    }

    /// Constructs an affine rotation from a unit quaternion.
    #[inline]
    pub fn from_quat(rotation: Quat) -> Self {
        Self::from_rotation_translation(rotation, Vec3::ZERO)
    }

    /// Constructs an affine transform that rotates, then translates.
    #[inline]
    pub fn from_rotation_translation(rotation: Quat, translation: Vec3) -> Self {
        let m = Mat3::from_quat(rotation);
        Self::from_cols(
            Vec4::extend(m.x_axis, 0.0),
            Vec4::extend(m.y_axis, 0.0),
            Vec4::extend(m.z_axis, 0.0),
            Vec4::extend(translation, 1.0),
        )
    }

    /// Constructs an affine transform that scales, rotates by a unit quaternion, then translates.
    #[inline]
    pub fn from_scale_rotation_translation(scale: Vec3, rotation: Quat, translation: Vec3) -> Self {
        let m = Mat3::from_quat(rotation);
        Self::from_cols(
            Vec4::extend(m.x_axis * scale.x, 0.0),
            Vec4::extend(m.y_axis * scale.y, 0.0),
            Vec4::extend(m.z_axis * scale.z, 0.0),
            Vec4::extend(translation, 1.0),
        )
    }

    /// Converts a rigid transform into an affine matrix.
    #[inline]
    pub fn from_transform3(transform: Transform3) -> Self {
        Self::from_rotation_translation(transform.q, transform.p)
    }

    /// Constructs a right-handed view matrix from a position, a target, and an up direction.
    ///
    /// The target maps onto negative camera Z. A degenerate view basis returns [Self::ZERO].
    pub fn look_at_rh(eye: Vec3, target: Vec3, up: Vec3) -> Self {
        let forward = [
            f64::from(target.x) - f64::from(eye.x),
            f64::from(target.y) - f64::from(eye.y),
            f64::from(target.z) - f64::from(eye.z),
        ];
        let [forward_x, forward_y, forward_z] = forward;
        let [up_x, up_y, up_z] = [up.x, up.y, up.z].map(f64::from);
        let right = [
            forward_y * up_z - forward_z * up_y,
            forward_z * up_x - forward_x * up_z,
            forward_x * up_y - forward_y * up_x,
        ];
        let length_squared = |v: [f64; 3]| {
            v.into_iter()
                .map(|component| component * component)
                .sum::<f64>()
        };
        let forward_squared = length_squared(forward);
        let right_squared = length_squared(right);
        let up_squared = length_squared([up_x, up_y, up_z]);
        const PARALLEL_EPSILON: f64 = 8.0 * f64::EPSILON;
        if !right_squared.is_finite()
            || right_squared <= PARALLEL_EPSILON * PARALLEL_EPSILON * forward_squared * up_squared
        {
            return Self::ZERO;
        }
        let normalize = |vector: [f64; 3], squared_length| {
            let inv_len = 1.0 / sqrt_f64(squared_length);
            let [x, y, z] = vector.map(|component| (component * inv_len) as f32);
            Vec3::new(x, y, z)
        };
        let forward = normalize(forward, forward_squared);
        let right = normalize(right, right_squared);
        let up = right.cross(forward);
        Self::from_cols(
            Vec4::new(right.x, up.x, -forward.x, 0.0),
            Vec4::new(right.y, up.y, -forward.y, 0.0),
            Vec4::new(right.z, up.z, -forward.z, 0.0),
            Vec4::new(-right.dot(eye), -up.dot(eye), forward.dot(eye), 1.0),
        )
    }

    /// Constructs a right-handed perspective projection with near depth zero and far depth one.
    ///
    /// Use a vertical field of view in `(0, π)` radians, positive width/height aspect ratio,
    /// and positive plane distances satisfying `z_near < z_far`.
    pub fn perspective_rh(fov_y_radians: f32, aspect_ratio: f32, z_near: f32, z_far: f32) -> Self {
        let focal = 1.0 / tan(0.5 * fov_y_radians);
        let depth = z_far / (z_near - z_far);
        Self::from_cols(
            Vec4::new(focal / aspect_ratio, 0.0, 0.0, 0.0),
            Vec4::new(0.0, focal, 0.0, 0.0),
            Vec4::new(0.0, 0.0, depth, -1.0),
            Vec4::new(0.0, 0.0, depth * z_near, 0.0),
        )
    }

    /// Constructs a right-handed reverse-depth perspective projection with an infinite far plane.
    ///
    /// Depth is one at `z_near` and tends to zero with distance. Use a vertical field of view in
    /// `(0, π)` radians, positive width/height aspect ratio, and a positive near-plane distance.
    pub fn perspective_infinite_reverse_rh(
        fov_y_radians: f32,
        aspect_ratio: f32,
        z_near: f32,
    ) -> Self {
        let focal = 1.0 / tan(0.5 * fov_y_radians);
        Self::from_cols(
            Vec4::new(focal / aspect_ratio, 0.0, 0.0, 0.0),
            Vec4::new(0.0, focal, 0.0, 0.0),
            Vec4::new(0.0, 0.0, 0.0, -1.0),
            Vec4::new(0.0, 0.0, z_near, 0.0),
        )
    }

    /// Constructs a right-handed orthographic projection with near depth zero and far depth one.
    ///
    /// X and Y bounds map to `[-1, 1]`. Camera-space Z bounds are `-z_near` and `-z_far`.
    /// Zero or non-finite spans, or a non-finite output, return [Self::ZERO].
    pub fn orthographic_rh(
        left: f32,
        right: f32,
        bottom: f32,
        top: f32,
        z_near: f32,
        z_far: f32,
    ) -> Self {
        let [left, right, bottom, top, z_near, z_far] =
            [left, right, bottom, top, z_near, z_far].map(f64::from);
        let width = right - left;
        let height = top - bottom;
        let depth = z_near - z_far;
        if [width, height, depth]
            .into_iter()
            .any(|span| span == 0.0 || !span.is_finite())
        {
            return Self::ZERO;
        }
        let projection = Self::from_cols(
            Vec4::new((2.0 / width) as f32, 0.0, 0.0, 0.0),
            Vec4::new(0.0, (2.0 / height) as f32, 0.0, 0.0),
            Vec4::new(0.0, 0.0, (1.0 / depth) as f32, 0.0),
            Vec4::new(
                (-(right + left) / width) as f32,
                (-(top + bottom) / height) as f32,
                (z_near / depth) as f32,
                1.0,
            ),
        );
        if projection.is_finite() {
            projection
        } else {
            Self::ZERO
        }
    }

    /// Multiplies a column vector, adding the scaled columns in storage order.
    #[inline]
    pub fn mul_vec4(self, v: Vec4) -> Vec4 {
        ((self.x_axis * v.x + self.y_axis * v.y) + self.z_axis * v.z) + self.w_axis * v.w
    }

    /// Transforms an affine point with a homogeneous input component of one.
    #[inline]
    pub fn transform_point3(self, p: Vec3) -> Vec3 {
        self.mul_vec4(Vec4::extend(p, 1.0)).truncate()
    }

    /// Transforms an affine direction with a homogeneous input component of zero.
    #[inline]
    pub fn transform_vector3(self, v: Vec3) -> Vec3 {
        self.mul_vec4(Vec4::extend(v, 0.0)).truncate()
    }

    /// Transforms a point and divides X, Y, and Z by the resulting homogeneous component.
    #[inline]
    pub fn project_point3(self, p: Vec3) -> Vec3 {
        let clip = self.mul_vec4(Vec4::extend(p, 1.0));
        Vec3::new(clip.x / clip.w, clip.y / clip.w, clip.z / clip.w)
    }

    /// Swaps rows and columns.
    #[inline]
    pub const fn transpose(self) -> Self {
        let Self {
            x_axis: x,
            y_axis: y,
            z_axis: z,
            w_axis: w,
        } = self;
        Self::from_cols(
            Vec4::new(x.x, y.x, z.x, w.x),
            Vec4::new(x.y, y.y, z.y, w.y),
            Vec4::new(x.z, y.z, z.z, w.z),
            Vec4::new(x.w, y.w, z.w, w.w),
        )
    }

    /// Returns the determinant using binary64 intermediate products and sums.
    pub fn determinant(self) -> f32 {
        let [x, y, z, w] = self.wide_columns();
        Minors::new(x, y)
            .det_terms(Minors::new(z, w))
            .into_iter()
            .sum::<f64>() as f32
    }

    /// Inverts the matrix using binary64 cofactors and determinant.
    ///
    /// Returns [Self::ZERO] if the input or inverse is non-finite, or if determinant cancellation
    /// makes the matrix numerically singular at binary64 precision.
    pub fn inverse_or_zero(self) -> Self {
        if !self.is_finite() {
            return Self::invalid_inverse();
        }
        let [x, y, z, w] = self.wide_columns();
        let xy = Minors::new(x, y);
        let zw = Minors::new(z, w);
        let terms = xy.det_terms(zw);
        // Only the products are independent. Both sums must stay left-associated.
        let determinant = terms.into_iter().sum::<f64>();
        let error_bound = (8.0 * f64::EPSILON) * terms.into_iter().map(abs_f64).sum::<f64>();
        if abs_f64(determinant) <= error_bound {
            return Self::invalid_inverse();
        }

        let scale = 1.0 / determinant;
        // Each column of the adjugate omits one input row. Expand that same
        // cofactor across Y, X, W, Z so adjacent lanes share the same minors.
        let column = |[a, b, c, d]: [f64; 4]| {
            Vec4::new(
                canonicalize_zero_f32((a * scale) as f32),
                canonicalize_zero_f32((b * -scale) as f32),
                canonicalize_zero_f32((c * scale) as f32),
                canonicalize_zero_f32((d * -scale) as f32),
            )
        };
        let lanes = [(y, zw), (x, zw), (w, xy), (z, xy)];
        let inverse = Self::from_cols(
            column(lanes.map(|([_, b, c, d], m)| (b * m.m23 - c * m.m13) + d * m.m12)),
            column(lanes.map(|([a, _, c, d], m)| (-a * m.m23 + c * m.m03) - d * m.m02)),
            column(lanes.map(|([a, b, _, d], m)| (a * m.m13 - b * m.m03) + d * m.m01)),
            column(lanes.map(|([a, b, c, _], m)| (-a * m.m12 + b * m.m02) - c * m.m01)),
        );
        if inverse.is_finite() {
            inverse
        } else {
            Self::invalid_inverse()
        }
    }

    #[cold]
    #[inline(never)]
    fn invalid_inverse() -> Self {
        Self::ZERO
    }

    /// Returns whether all components are finite.
    #[inline]
    pub fn is_finite(self) -> bool {
        self.x_axis.is_finite()
            && self.y_axis.is_finite()
            && self.z_axis.is_finite()
            && self.w_axis.is_finite()
    }

    fn wide_columns(self) -> [[f64; 4]; 4] {
        [self.x_axis, self.y_axis, self.z_axis, self.w_axis]
            .map(|v| [v.x, v.y, v.z, v.w].map(f64::from))
    }
}

impl Mul for Mat4 {
    type Output = Self;

    #[inline]
    fn mul(self, rhs: Self) -> Self {
        Self::from_cols(
            self.mul_vec4(rhs.x_axis),
            self.mul_vec4(rhs.y_axis),
            self.mul_vec4(rhs.z_axis),
            self.mul_vec4(rhs.w_axis),
        )
    }
}

impl Mul<Vec4> for Mat4 {
    type Output = Vec4;

    #[inline]
    fn mul(self, rhs: Vec4) -> Vec4 {
        self.mul_vec4(rhs)
    }
}

/// The six two-row determinants of a pair of columns.
#[derive(Copy, Clone)]
struct Minors {
    m01: f64,
    m02: f64,
    m03: f64,
    m12: f64,
    m13: f64,
    m23: f64,
}

impl Minors {
    #[inline]
    fn new(a: [f64; 4], b: [f64; 4]) -> Self {
        // Pair rows 2 and 3 against the same leading row (two binary64 lanes).
        let pair = |i: usize| [a[i] * b[2] - a[2] * b[i], a[i] * b[3] - a[3] * b[i]];
        let [m02, m03] = pair(0);
        let [m12, m13] = pair(1);
        Self {
            m01: a[0] * b[1] - a[1] * b[0],
            m02,
            m03,
            m12,
            m13,
            m23: a[2] * b[3] - a[3] * b[2],
        }
    }

    fn det_terms(self, rhs: Self) -> [f64; 6] {
        [
            self.m01 * rhs.m23,
            -self.m02 * rhs.m13,
            self.m03 * rhs.m12,
            self.m12 * rhs.m03,
            -self.m13 * rhs.m02,
            self.m23 * rhs.m01,
        ]
    }
}
