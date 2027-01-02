use super::Link;
use baryx_foundation::{error::PhysicsError, math::*};

pub(super) type Checked<T> = Result<T, PhysicsError>;
pub(super) const INVALID: PhysicsError = PhysicsError::InvalidParameter;
pub(super) const AXES: [Vec3; 3] = [Vec3::X, Vec3::Y, Vec3::Z];

pub(super) fn finite(x: f32) -> Checked<f32> {
    if x.is_finite() {
        Ok(flush_subnormal_f32(x))
    } else {
        Err(PhysicsError::NonFinite)
    }
}
pub(super) fn vector(v: Vec3) -> Checked<Vec3> {
    if v.is_finite() {
        Ok(v.flush_subnormal())
    } else {
        Err(PhysicsError::NonFinite)
    }
}
pub(super) fn rotation(q: Quat) -> Checked<Quat> {
    if !q.is_finite() {
        return Err(PhysicsError::NonFinite);
    }
    if q.dot(q) < 1e-38 {
        return Err(INVALID);
    }
    Ok(q.normalize().canonical_hemisphere())
}
pub(super) fn pose(t: Transform3) -> Checked<Transform3> {
    Ok(Transform3 {
        p: vector(t.p)?,
        q: rotation(t.q)?,
    })
}

/// Twist (angular velocity, origin velocity) or wrench (moment, force).
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct SpatialVec6 {
    /// Angular part about the frame origin.
    pub angular: Vec3,
    /// Linear part at the frame origin.
    pub linear: Vec3,
}
impl SpatialVec6 {
    pub(super) fn checked(self) -> Checked<Self> {
        Ok(Self {
            angular: vector(self.angular)?,
            linear: vector(self.linear)?,
        })
    }
    pub(super) fn rotate(self, q: Quat) -> Self {
        Self {
            angular: q.rotate(self.angular),
            linear: q.rotate(self.linear),
        }
    }
    /// Motion cross product v × m.
    pub fn cross_motion(self, m: Self) -> Checked<Self> {
        Self {
            angular: self.angular.cross(m.angular),
            linear: self.angular.cross(m.linear) + self.linear.cross(m.angular),
        }
        .checked()
    }
    /// Force cross product v ×* f (negative transpose of motion cross).
    pub fn cross_force(self, f: Self) -> Checked<Self> {
        Self {
            angular: self.angular.cross(f.angular) + self.linear.cross(f.linear),
            linear: self.angular.cross(f.linear),
        }
        .checked()
    }
    pub(super) fn wide(self) -> Six {
        let a = self.angular;
        let b = self.linear;
        [a.x, a.y, a.z, b.x, b.y, b.z].map(f64::from)
    }
}

// Keep Schur subtraction, transformations and child sums in f64. Narrow
// and flush at the boundary to physical state.
pub(super) type Six = [f64; 6];
pub(super) const ZERO: Six = [0.; 6];
pub(super) fn narrow(x: Six) -> Checked<SpatialVec6> {
    let [a, b, c, d, e, f] = x.map(|v| v as f32);
    SpatialVec6 {
        angular: Vec3::new(a, b, c),
        linear: Vec3::new(d, e, f),
    }
    .checked()
}
#[inline(always)]
pub(super) fn dot(a: Six, b: Six) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2] + a[3] * b[3] + a[4] * b[4] + a[5] * b[5]
}
#[inline(always)]
pub(super) fn add_scaled(a: &mut Six, b: Six, scale: f64) {
    a[0] += scale * b[0];
    a[1] += scale * b[1];
    a[2] += scale * b[2];
    a[3] += scale * b[3];
    a[4] += scale * b[4];
    a[5] += scale * b[5];
}

/// Row-major spatial matrix. Inertias are symmetric, motion maps generally are not.
#[derive(Clone, Copy, Debug, Default)]
pub struct SpatialMat6(pub(crate) [Six; 6]);
impl SpatialMat6 {
    /// Plücker motion map X from parent to child, given the child's pose in the parent.
    pub fn motion_map(child: Transform3) -> Checked<Self> {
        Ok(Self::x(pose(child)?))
    }
    pub(crate) fn x(child: Transform3) -> Self {
        // Rows of [R^T 0; -R^T [p]x R^T].
        let mut x = Self::default();
        for (i, axis) in AXES.into_iter().enumerate() {
            let r = child.q.rotate(axis);
            x.0[i] = SpatialVec6 {
                angular: r,
                linear: Vec3::ZERO,
            }
            .wide();
            x.0[i + 3] = SpatialVec6 {
                angular: child.p.cross(r),
                linear: r,
            }
            .wide();
        }
        x
    }
    /// Transforms motion into the child frame.
    pub fn motion(&self, v: SpatialVec6) -> Checked<SpatialVec6> {
        narrow(self.mul(v.wide()))
    }
    /// Maps a child wrench back to the parent by Xᵀ.
    pub fn force_to_parent(&self, f: SpatialVec6) -> Checked<SpatialVec6> {
        narrow(self.transpose_mul(f.wide()))
    }
    #[inline(always)]
    pub(super) fn mul(&self, v: Six) -> Six {
        self.0.map(|row| dot(row, v))
    }
    /// Multiplies by a vector whose linear components `v[3..6]` are zero (e.g. revolute joint axis).
    #[inline(always)]
    pub(super) fn mul_angular(&self, ang: [f64; 3]) -> Six {
        [
            self.0[0][0] * ang[0] + self.0[0][1] * ang[1] + self.0[0][2] * ang[2],
            self.0[1][0] * ang[0] + self.0[1][1] * ang[1] + self.0[1][2] * ang[2],
            self.0[2][0] * ang[0] + self.0[2][1] * ang[1] + self.0[2][2] * ang[2],
            self.0[3][0] * ang[0] + self.0[3][1] * ang[1] + self.0[3][2] * ang[2],
            self.0[4][0] * ang[0] + self.0[4][1] * ang[1] + self.0[4][2] * ang[2],
            self.0[5][0] * ang[0] + self.0[5][1] * ang[1] + self.0[5][2] * ang[2],
        ]
    }
    /// Multiplies by a vector whose angular components `v[0..3]` are zero (e.g. gravity or prismatic axis).
    #[inline(always)]
    pub(super) fn mul_linear(&self, lin: [f64; 3]) -> Six {
        [
            self.0[0][3] * lin[0] + self.0[0][4] * lin[1] + self.0[0][5] * lin[2],
            self.0[1][3] * lin[0] + self.0[1][4] * lin[1] + self.0[1][5] * lin[2],
            self.0[2][3] * lin[0] + self.0[2][4] * lin[1] + self.0[2][5] * lin[2],
            self.0[3][3] * lin[0] + self.0[3][4] * lin[1] + self.0[3][5] * lin[2],
            self.0[4][3] * lin[0] + self.0[4][4] * lin[1] + self.0[4][5] * lin[2],
            self.0[5][3] * lin[0] + self.0[5][4] * lin[1] + self.0[5][5] * lin[2],
        ]
    }
    /// Multiplies a Plücker motion map `X = [E 0; F E]` by a motion vector `v`.
    #[inline(always)]
    pub(super) fn mul_plucker(&self, v: Six) -> Six {
        let m = &self.0;
        let a0 = m[0][0] * v[0] + m[0][1] * v[1] + m[0][2] * v[2];
        let a1 = m[1][0] * v[0] + m[1][1] * v[1] + m[1][2] * v[2];
        let a2 = m[2][0] * v[0] + m[2][1] * v[1] + m[2][2] * v[2];
        let l0 = m[3][0] * v[0]
            + m[3][1] * v[1]
            + m[3][2] * v[2]
            + m[0][0] * v[3]
            + m[0][1] * v[4]
            + m[0][2] * v[5];
        let l1 = m[4][0] * v[0]
            + m[4][1] * v[1]
            + m[4][2] * v[2]
            + m[1][0] * v[3]
            + m[1][1] * v[4]
            + m[1][2] * v[5];
        let l2 = m[5][0] * v[0]
            + m[5][1] * v[1]
            + m[5][2] * v[2]
            + m[2][0] * v[3]
            + m[2][1] * v[4]
            + m[2][2] * v[5];
        [a0, a1, a2, l0, l1, l2]
    }
    /// Multiplies the transpose of a Plücker motion map `Xᵀ = [Eᵀ Fᵀ; 0 Eᵀ]` by a wrench `f`.
    #[inline(always)]
    pub(super) fn transpose_mul_plucker(&self, f: Six) -> Six {
        let m = &self.0;
        let a0 = m[0][0] * f[0]
            + m[1][0] * f[1]
            + m[2][0] * f[2]
            + m[3][0] * f[3]
            + m[4][0] * f[4]
            + m[5][0] * f[5];
        let a1 = m[0][1] * f[0]
            + m[1][1] * f[1]
            + m[2][1] * f[2]
            + m[3][1] * f[3]
            + m[4][1] * f[4]
            + m[5][1] * f[5];
        let a2 = m[0][2] * f[0]
            + m[1][2] * f[1]
            + m[2][2] * f[2]
            + m[3][2] * f[3]
            + m[4][2] * f[4]
            + m[5][2] * f[5];
        let l0 = m[0][0] * f[3] + m[1][0] * f[4] + m[2][0] * f[5];
        let l1 = m[0][1] * f[3] + m[1][1] * f[4] + m[2][1] * f[5];
        let l2 = m[0][2] * f[3] + m[1][2] * f[4] + m[2][2] * f[5];
        [a0, a1, a2, l0, l1, l2]
    }
    pub(super) fn transpose_mul(&self, v: Six) -> Six {
        let mut y = ZERO;
        for (row, w) in self.0.iter().zip(v) {
            add_scaled(&mut y, *row, w);
        }
        y
    }
    // Accumulate Xᵀ I X exploiting block-lower-triangular Plücker X = [E 0; F E]
    // and symmetric 6x6 inertia I = [A B; Bᵀ C].
    // M_00 = A E + B F, M_10 = Bᵀ E + C F, M_11 = C E;
    // R_00 = Eᵀ M_00 + Fᵀ M_10 (sym), R_10 = Eᵀ M_10, R_01 = R_10ᵀ, R_11 = Eᵀ M_11 (sym).
    #[inline(always)]
    pub(super) fn accumulate(&mut self, x: &Self, inertia: &Self) {
        let xm = &x.0;
        let im = &inertia.0;
        let mut m00 = [[0.0f64; 3]; 3];
        let mut m10 = [[0.0f64; 3]; 3];
        let mut m11 = [[0.0f64; 3]; 3];
        for r in 0..3 {
            let ia = &im[r];
            let ic = &im[r + 3];
            for c in 0..3 {
                let e0 = xm[0][c];
                let e1 = xm[1][c];
                let e2 = xm[2][c];
                let f0 = xm[3][c];
                let f1 = xm[4][c];
                let f2 = xm[5][c];
                m00[r][c] =
                    ia[0] * e0 + ia[1] * e1 + ia[2] * e2 + ia[3] * f0 + ia[4] * f1 + ia[5] * f2;
                m10[r][c] =
                    ic[0] * e0 + ic[1] * e1 + ic[2] * e2 + ic[3] * f0 + ic[4] * f1 + ic[5] * f2;
                m11[r][c] = ic[3] * e0 + ic[4] * e1 + ic[5] * e2;
            }
        }
        for i in 0..3 {
            let e0 = xm[0][i];
            let e1 = xm[1][i];
            let e2 = xm[2][i];
            let f0 = xm[3][i];
            let f1 = xm[4][i];
            let f2 = xm[5][i];
            // Top-left symmetric block R_00 = Eᵀ M_00 + Fᵀ M_10
            for j in i..3 {
                let val = e0 * m00[0][j]
                    + e1 * m00[1][j]
                    + e2 * m00[2][j]
                    + f0 * m10[0][j]
                    + f1 * m10[1][j]
                    + f2 * m10[2][j];
                self.0[i][j] += val;
                if j != i {
                    self.0[j][i] += val;
                }
            }
            // Off-diagonal block R_10 = Eᵀ M_10, mirrored to R_01 = R_10ᵀ
            for j in 0..3 {
                let val = e0 * m10[0][j] + e1 * m10[1][j] + e2 * m10[2][j];
                self.0[i + 3][j] += val;
                self.0[j][i + 3] += val;
            }
            // Bottom-right symmetric block R_11 = Eᵀ M_11
            for j in i..3 {
                let val = e0 * m11[0][j] + e1 * m11[1][j] + e2 * m11[2][j];
                self.0[i + 3][j + 3] += val;
                if j != i {
                    self.0[j + 3][i + 3] += val;
                }
            }
        }
    }
    // Equilibrate the active SPD block with exact powers of two. A small
    // scaled pivot means the model has lost rank. Reject before division.
    pub(crate) fn inverse(&self, n: usize) -> Checked<Self> {
        let mut scale = ZERO;
        for (i, s) in scale.iter_mut().enumerate().take(n) {
            let d = self.0[i][i];
            if !d.is_finite() || d <= 0. {
                return Err(INVALID);
            }
            let exponent = (d.to_bits() >> 52) as i32 - 1023;
            *s = f64::from_bits(((1023 - exponent.div_euclid(2)) as u64) << 52);
        }
        let mut a = Self::default();
        let mut inv = Self::default();
        for i in 0..n {
            for j in 0..n {
                a.0[i][j] = self.0[i][j] * scale[i] * scale[j];
            }
            inv.0[i][i] = scale[i];
        }
        for k in 0..n {
            let pivot = a.0[k][k];
            if !pivot.is_finite() || pivot <= 64. * f64::EPSILON {
                return Err(INVALID);
            }
            a.0[k] = a.0[k].map(|x| x / pivot);
            inv.0[k] = inv.0[k].map(|x| x / pivot);
            let (row, rhs) = (a.0[k], inv.0[k]);
            for i in 0..n {
                if i != k {
                    let w = -a.0[i][k];
                    add_scaled(&mut a.0[i], row, w);
                    add_scaled(&mut inv.0[i], rhs, w);
                }
            }
        }
        for (row, s) in inv.0.iter_mut().zip(scale) {
            *row = row.map(|x| x * s);
        }
        Ok(inv)
    }
}

/// Mass properties in the inboard link frame (centered at [`Self::com`]).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct LinkBody {
    /// Positive mass in kg.
    pub mass: f32,
    /// Offset from joint to center of mass in meters.
    pub com: Vec3,
    /// Symmetric positive-definite rotational inertia tensor at the center of mass in kg m².
    pub inertia: SymMat3,
}
impl LinkBody {
    /// Construct a link body with a diagonal principal inertia tensor at [`Self::com`].
    pub const fn from_diagonal(mass: f32, com: Vec3, diagonal: Vec3) -> Self {
        Self {
            mass,
            com,
            inertia: SymMat3 {
                xx: diagonal.x,
                yy: diagonal.y,
                zz: diagonal.z,
                xy: 0.,
                xz: 0.,
                yz: 0.,
            },
        }
    }
    pub(super) fn matrix_and_min_inertia(self) -> Checked<(SpatialMat6, f64)> {
        let m = finite(self.mass)?;
        let com = vector(self.com)?;
        let xx = finite(self.inertia.xx)? as f64;
        let xy = finite(self.inertia.xy)? as f64;
        let xz = finite(self.inertia.xz)? as f64;
        let yy = finite(self.inertia.yy)? as f64;
        let yz = finite(self.inertia.yz)? as f64;
        let zz = finite(self.inertia.zz)? as f64;
        if m <= 0. || xx <= 0. || yy <= 0. || zz <= 0. {
            return Err(INVALID);
        }
        // Sylvester's criterion in f64 ensures strict positive-definiteness.
        let minor2 = xx * yy - xy * xy;
        let det3 = xx * (yy * zz - yz * yz) - xy * (xy * zz - yz * xz) + xz * (xy * yz - yy * xz);
        if !minor2.is_finite() || minor2 <= 0. || !det3.is_finite() || det3 <= 0. {
            return Err(INVALID);
        }
        let mut center = SpatialMat6::default();
        center.0[0][0] = xx;
        center.0[0][1] = xy;
        center.0[0][2] = xz;
        center.0[1][0] = xy;
        center.0[1][1] = yy;
        center.0[1][2] = yz;
        center.0[2][0] = xz;
        center.0[2][1] = yz;
        center.0[2][2] = zz;
        center.0[3][3] = m as f64;
        center.0[4][4] = m as f64;
        center.0[5][5] = m as f64;
        let min_i = min_eigenvalue_lower_bound(&center)?;
        let x = SpatialMat6::x(Transform3 {
            p: com,
            q: Quat::IDENTITY,
        });
        let mut result = SpatialMat6::default();
        result.accumulate(&x, &center);
        Ok((result, min_i))
    }
}

fn min_eigenvalue_lower_bound(center: &SpatialMat6) -> Checked<f64> {
    let inv3 = center.inverse(3)?;
    // Gershgorin bound on I^-1 is exact for diagonal tensors and a strict
    // upper bound on lambda_max(I^-1) = 1 / lambda_min(I) for any SPD tensor.
    let r0 = inv3.0[0][0] + abs_f64(inv3.0[0][1]) + abs_f64(inv3.0[0][2]);
    let r1 = abs_f64(inv3.0[1][0]) + inv3.0[1][1] + abs_f64(inv3.0[1][2]);
    let r2 = abs_f64(inv3.0[2][0]) + abs_f64(inv3.0[2][1]) + inv3.0[2][2];
    let max_inv = max_f64(r0, max_f64(r1, r2));
    if !max_inv.is_finite() || max_inv <= 0. {
        return Err(INVALID);
    }
    Ok(1. / max_inv)
}

impl Link {
    pub(crate) fn centered_inertia(&self) -> SpatialMat6 {
        // Shift link inertia from the inboard joint frame back to the center of mass.
        let x = SpatialMat6::x(Transform3 {
            p: -self.com,
            q: Quat::IDENTITY,
        });
        let mut center = SpatialMat6::default();
        center.accumulate(&x, &self.inertia);
        center
    }
}

pub(crate) fn link_min_inertia_at_com(link: &Link) -> Checked<f64> {
    min_eigenvalue_lower_bound(&link.centered_inertia())
}

pub(super) fn about(world: Transform3, origin: Vec3) -> SpatialMat6 {
    SpatialMat6::x(Transform3 {
        p: world.p - origin,
        q: world.q,
    })
}

#[inline(always)]
pub(super) fn cross_vec3_f64(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

#[inline(always)]
pub(super) fn cross_motion_6(v: Six, m: Six) -> Six {
    let va = [v[0], v[1], v[2]];
    let vl = [v[3], v[4], v[5]];
    let ma = [m[0], m[1], m[2]];
    let ml = [m[3], m[4], m[5]];
    let ang = cross_vec3_f64(va, ma);
    let lin1 = cross_vec3_f64(va, ml);
    let lin2 = cross_vec3_f64(vl, ma);
    [
        ang[0],
        ang[1],
        ang[2],
        lin1[0] + lin2[0],
        lin1[1] + lin2[1],
        lin1[2] + lin2[2],
    ]
}

#[inline(always)]
pub(super) fn cross_force_6(v: Six, f: Six) -> Six {
    let va = [v[0], v[1], v[2]];
    let vl = [v[3], v[4], v[5]];
    let fa = [f[0], f[1], f[2]];
    let fl = [f[3], f[4], f[5]];
    let a1 = cross_vec3_f64(va, fa);
    let a2 = cross_vec3_f64(vl, fl);
    let lin = cross_vec3_f64(va, fl);
    [
        a1[0] + a2[0],
        a1[1] + a2[1],
        a1[2] + a2[2],
        lin[0],
        lin[1],
        lin[2],
    ]
}
