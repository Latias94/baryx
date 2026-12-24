use crate::{Result, finite, require, solver::project};
use baryx_3d::Vec3;

// A discrete isometric bending stencil. Weight the two altitudes by the
// opposite rest height, so their sum vanishes on any flat rest hinge.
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
        row.compliance / hh,
        lambda,
    );
}
