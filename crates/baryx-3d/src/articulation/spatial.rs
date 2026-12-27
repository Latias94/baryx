use super::Link;
use baryx_foundation::{error::PhysicsError, math::*};
use core::array;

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
pub(super) fn dot(a: Six, b: Six) -> f64 {
    a.into_iter().zip(b).map(|(x, y)| x * y).sum()
}
pub(super) fn add_scaled(a: &mut Six, b: Six, scale: f64) {
    for (x, y) in a.iter_mut().zip(b) {
        *x += scale * y;
    }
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
    pub(super) fn mul(&self, v: Six) -> Six {
        self.0.map(|row| dot(row, v))
    }
    pub(super) fn transpose_mul(&self, v: Six) -> Six {
        let mut y = ZERO;
        for (row, w) in self.0.iter().zip(v) {
            add_scaled(&mut y, *row, w);
        }
        y
    }
    // Accumulate Xᵀ I X without forming another pair of full matrices.
    pub(super) fn accumulate(&mut self, x: &Self, inertia: &Self) {
        for i in 0..6 {
            let col = array::from_fn(|j| x.0[j][i]);
            let row = x.transpose_mul(inertia.mul(col));
            add_scaled(&mut self.0[i], row, 1.);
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

pub(super) fn cross_vec3_f64(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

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
