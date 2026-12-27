//! Small single-precision matrices (`Mat2`, `Mat3`, `SymMat2`, `SymMat3`) and orthonormal basis.

use core::ops::Add;

use super::super::scalar::{abs_f32, abs_f64, canonicalize_zero_f32, flush_subnormal_f32, max_f32};
use super::{DVec2, DVec3, Quat, Rot2, Vec2, Vec3};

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
    /// Builds a matrix from a unit complex rotation.
    pub const fn from_rot2(q: Rot2) -> Self {
        Self {
            x_axis: Vec2::new(q.cos, q.sin),
            y_axis: Vec2::new(-q.sin, q.cos),
        }
    }
    /// Transposes the matrix.
    pub const fn transpose(self) -> Self {
        Self {
            x_axis: Vec2::new(self.x_axis.x, self.y_axis.x),
            y_axis: Vec2::new(self.x_axis.y, self.y_axis.y),
        }
    }
    /// Solves a general system, returning zero for singular or non-finite inputs.
    pub fn solve_or_zero(self, rhs: Vec2) -> Vec2 {
        if !self.x_axis.is_finite() || !self.y_axis.is_finite() || !rhs.is_finite() {
            return Vec2::ZERO;
        }
        // Products of two finite f32 components always fit in f64.
        let x = DVec2::from(self.x_axis);
        let y = DVec2::from(self.y_axis);
        let b = DVec2::from(rhs);
        let scale = super::super::max_f64(x.max_abs(), y.max_abs());
        let det = x.perp_dot(y);
        if abs_f64(det) <= RELATIVE_DET_TOLERANCE * scale * scale {
            return Vec2::ZERO;
        }
        let [a, b] = narrow_matrix_result([b.perp_dot(y), x.perp_dot(b)], 1.0 / det);
        Vec2::new(a, b)
    }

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

impl Add for SymMat2 {
    type Output = Self;
    fn add(self, rhs: Self) -> Self {
        Self {
            xx: self.xx + rhs.xx,
            xy: self.xy + rhs.xy,
            yy: self.yy + rhs.yy,
        }
    }
}
impl SymMat2 {
    /// All-zero matrix.
    pub const ZERO: Self = Self::from_diagonal(Vec2::ZERO);
    /// Constructs a diagonal matrix.
    pub const fn from_diagonal(d: Vec2) -> Self {
        Self {
            xx: d.x,
            xy: 0.0,
            yy: d.y,
        }
    }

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
