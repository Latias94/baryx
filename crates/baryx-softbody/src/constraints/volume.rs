use crate::{VolumeConstraint3d, solver::project};
use baryx_3d::Vec3;

pub(crate) fn signed([a, b, c, d]: [Vec3; 4]) -> f32 {
    (b - a).cross(c - a).dot(d - a) * (1. / 6.)
}

fn gradients([a, b, c, d]: [Vec3; 4]) -> [Vec3; 4] {
    let (u, v, w) = (b - a, c - a, d - a);
    let x = v.cross(w) * (1. / 6.);
    let y = w.cross(u) * (1. / 6.);
    let z = u.cross(v) * (1. / 6.);
    [-(x + y + z), x, y, z]
}

pub(crate) fn solve(
    x: &mut [Vec3],
    w: &[f32],
    rest: &[Vec3],
    row: VolumeConstraint3d,
    hh: f32,
    lambda: &mut f32,
) {
    let ids = row.vertices;
    let mut p = ids.map(|i| x[i]);
    let mut v = signed(p);
    let mut g = gradients(p);
    if v <= 0. && g.iter().all(|n| n.length_squared() < 1e-20) {
        // At rank < 2 the volume Jacobian vanishes. Re-seed movable points
        // around the mass center, or around the first fixed vertex. A tiny
        // perturbation here would cause an enormous next Newton correction.
        let offset = if let Some(&i) = ids.iter().find(|&&i| w[i] == 0.) {
            x[i] - rest[i]
        } else {
            let mut sum = Vec3::ZERO;
            let mut mass = 0.;
            for i in ids {
                mass += 1. / w[i];
                sum += (x[i] - rest[i]) * (1. / w[i]);
            }
            sum * (1. / mass)
        };
        for i in ids {
            if w[i] > 0. {
                x[i] = offset + rest[i];
            }
        }
        p = ids.map(|i| x[i]);
        v = signed(p);
        g = gradients(p);
    }
    if v <= 0. {
        // A bounded hard barrier pass makes recovery independent of material
        // compliance. Recompute the Jacobian after every correction.
        let mut barrier_lambda = 0.;
        for _ in 0..4 {
            project(
                x,
                w,
                ids,
                g,
                v - row.rest_volume * 0.1,
                0.,
                hh,
                &mut barrier_lambda,
            );
            p = ids.map(|i| x[i]);
            v = signed(p);
            g = gradients(p);
            if v > 0. {
                break;
            }
        }
        if v <= 0. {
            let offset = ids
                .iter()
                .find(|&&i| w[i] == 0.)
                .map_or(Vec3::ZERO, |&i| x[i] - rest[i]);
            for i in ids {
                if w[i] > 0. {
                    x[i] = rest[i] + offset;
                }
            }
            p = ids.map(|i| x[i]);
            v = signed(p);
            g = gradients(p);
        }
    }
    project(
        x,
        w,
        ids,
        g,
        v - row.rest_volume,
        row.compliance,
        hh,
        lambda,
    );
}
