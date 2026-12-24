use crate::{Result, finite, require, solver::project};
use baryx_3d::Vec3;

/// Fixed-rest-stencil isometric bending residual.
///
/// For edge a-b, let h_c and h_d be the in-plane altitudes of c and d, and
/// H_c and H_d their positive rest heights. The residual vector is
/// r = -s (b-a) + p (c-a) + q (d-a), with p = H_d / (H_c + H_d),
/// q = H_c / (H_c + H_d), and s = p h_c + q h_d. The opposite vertices
/// remain coupled in-plane even for a flat hinge because these coefficients
/// are fixed from rest geometry.
pub(crate) fn coefficients([a, b, c, d]: [Vec3; 4]) -> Result<[f32; 4]> {
    let e = b - a;
    let len = e.length_squared();
    require(len > 1e-20)?;
    let height = |r: Vec3| {
        let t = r.dot(e) / len;
        (t, (r - e * t).length())
    };
    let (t, h) = height(c - a);
    let (u, k) = height(d - a);
    require(h > 1e-10 && k > 1e-10)?;
    let p = k / (h + k);
    let q = 1. - p;
    let s = t * p + u * q;
    finite(s.is_finite())?;
    Ok([s - 1., -s, p, q])
}

pub(crate) fn solve(
    x: &mut [Vec3],
    w: &[f32],
    row: crate::BendingConstraint3d,
    k: [f32; 4],
    hh: f32,
    lambda: &mut f32,
) {
    let [a, b, c, d] = row.vertices.map(|i| x[i]);
    let r = (b - a) * k[1] + (c - a) * k[2] + (d - a) * k[3];
    let len = r.length();
    if len <= 1e-20 {
        return;
    }
    let normal = r * (1. / len);
    project(
        x,
        w,
        row.vertices,
        k.map(|v| normal * v),
        len - row.rest_length,
        row.compliance,
        hh,
        lambda,
    );
}
