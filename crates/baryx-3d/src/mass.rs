//! Minimum-norm effective masses for symmetric positive semidefinite constraints.
//! Use f64 minors as in the foundation inverses. Even the cubic determinant of
//! finite f32 inputs fits without rescaling. Rank masks are relative to trace,
//! so changing units does not change the selected polynomial.
use baryx_foundation::math::*;
use core::hint::select_unpredictable as select;

// Allow for roundoff when a rank-deficient K = J M^-1 J^T was formed in f32.
// Bound cancellation in a normalized minor by the rounding of its f32
// entries. Multiplying this again by the dimension drops real translation.
const TOL: f64 = f32::EPSILON as f64;

// Guard the zero-rank denominator.
fn reciprocal(x: f64, active: bool) -> f64 {
    1.0 / select(active, x, 1.0)
}
fn narrow(x: f64) -> f32 {
    flush_subnormal_f32(x as f32)
}

// Refine the foundation square root in f64 before evaluating the minors.
fn diagonal(x: f64) -> f64 {
    if x <= 0. {
        return 0.;
    }
    let mut d = 1. / f64::from(sqrt_f32(x as f32));
    for _ in 0..2 {
        d *= 1.5 - 0.5 * x * d * d;
    }
    d
}

/// Returns the Moore-Penrose inverse of a finite PSD tangent response.
pub(crate) fn solve_spd2(k: SymMat2) -> SymMat2 {
    let [a, b, d] = [k.xx, k.xy, k.yy].map(f64::from);
    // With independent rows equilibration gives a diagonal of ones and zeros.
    if b == 0. {
        let inverse = |x: f64| if x > 0. { narrow(1. / x) } else { 0. };
        return SymMat2 {
            xx: inverse(a),
            xy: 0.,
            yy: inverse(d),
        };
    }
    // For finite f32 entries, a*d and det = a*d - b*b never overflow or underflow in f64.
    // Equilibrated det = 1 - b^2/(a*d) > 4*TOL is algebraically identical to det > 4*TOL*a*d.
    let ad = a * d;
    let det = ad - b * b;
    let [xx, xy, yy] = if a > 0. && d > 0. && det > (4.0 * TOL) * ad {
        let inv = 1. / det;
        [d * inv, -b * inv, a * inv]
    } else {
        // Congruence changes the minimum-norm metric on an oblique nullspace.
        // Reproject in the original coordinates: K+ = K / tr(K)^2.
        let tr = a + d;
        let inv = reciprocal(tr * tr, tr > 0.);
        [a * inv, b * inv, d * inv]
    }
    .map(narrow);
    SymMat2 { xx, xy, yy }
}

fn adjugate([a, b, c, d, e, f]: [f64; 6]) -> [f64; 6] {
    [
        d * f - e * e,
        c * e - b * f,
        b * e - c * d,
        a * f - c * c,
        b * c - a * e,
        a * d - b * b,
    ]
}

/// Anchor rows with free translation have a strictly positive lower bound.
/// Form the rotational Gram terms in f64 before adding translation, then
/// factor K = L D L^T. Only locked rows can require a minimum-norm solve.
pub(crate) fn anchor_inverse(
    linear: Vec3,
    arms: [Vec3; 2],
    tensors: [SymMat3; 2],
) -> Option<SymMat3> {
    if linear.x <= 0. || linear.y <= 0. || linear.z <= 0. {
        return None;
    }
    let [mut a, mut d, mut f] = [linear.x, linear.y, linear.z].map(f64::from);
    let (mut b, mut c, mut e) = (0., 0., 0.);
    for (r, i) in arms.into_iter().zip(tensors) {
        let [xx, xy, xz, yy, yz, zz] = [i.xx, i.xy, i.xz, i.yy, i.yz, i.zz].map(f64::from);
        let mul = |v: DVec3| {
            DVec3::new(
                xx * v.x + xy * v.y + xz * v.z,
                xy * v.x + yy * v.y + yz * v.z,
                xz * v.x + yz * v.y + zz * v.z,
            )
        };
        let r = DVec3::ZERO.offset(r);
        let [x, y, z] = [DVec3::X, DVec3::Y, DVec3::Z].map(|axis| r.cross(axis));
        let [ix, iy, iz] = [x, y, z].map(mul);
        a += x.dot(ix);
        b += x.dot(iy);
        c += x.dot(iz);
        d += y.dot(iy);
        e += y.dot(iz);
        f += z.dot(iz);
    }
    let l10 = b / a;
    let l20 = c / a;
    let d1 = d - l10 * b;
    let e1 = e - l20 * b;
    let l21 = e1 / d1;
    let d2 = f - l20 * c - l21 * e1;
    if !(a > 0. && d1 > 0. && d2 > 0.) {
        return None;
    }
    let u = l10 * l21 - l20;
    Some(SymMat3 {
        xx: narrow(1. / a + l10 * l10 / d1 + u * u / d2),
        xy: narrow(-l10 / d1 - u * l21 / d2),
        xz: narrow(u / d2),
        yy: narrow(1. / d1 + l21 * l21 / d2),
        yz: narrow(-l21 / d2),
        zz: narrow(1. / d2),
    })
}

/// Returns the Moore-Penrose inverse of a finite PSD spatial response.
pub(crate) fn solve_spd3(k: SymMat3) -> SymMat3 {
    let raw = [k.xx, k.xy, k.xz, k.yy, k.yz, k.zz].map(f64::from);
    let [u, v, w] = [raw[0], raw[3], raw[5]].map(diagonal);
    let scale = [u * u, u * v, u * w, v * v, v * w, w * w];
    let eq = core::array::from_fn(|i| raw[i] * scale[i]);
    let adj = adjugate(eq);
    let t = eq[0] + eq[3] + eq[5];
    let s = adj[0] + adj[3] + adj[5];
    let det = eq[0] * adj[0] + eq[1] * adj[1] + eq[2] * adj[2];
    let result: [f64; 6] = if s <= TOL * t * t {
        let tr = raw[0] + raw[3] + raw[5];
        raw.map(|x| x * reciprocal(tr * tr, tr > 0.))
    } else if det > TOL * t * s {
        core::array::from_fn(|i| adj[i] * scale[i] / det)
    } else {
        // D K_eq+ D is a generalized inverse. Project both sides onto the
        // original range to retain the Euclidean minimum-norm solution.
        let null = adjugate(raw);
        let trace = null[0] + null[3] + null[5];
        let id = [1., 0., 0., 1., 0., 1.];
        let g: [f64; 6] =
            core::array::from_fn(|i| (t * (id[i] - adj[i] / s) - eq[i]) * scale[i] / s);
        let p: [f64; 6] = core::array::from_fn(|i| id[i] - null[i] / trace);
        let row = |i| match i {
            0 => [p[0], p[1], p[2]],
            1 => [p[1], p[3], p[4]],
            _ => [p[2], p[4], p[5]],
        };
        let entry = |i, j| {
            let [x, y, z] = row(i);
            let [a, b, c] = row(j);
            x * (g[0] * a + g[1] * b + g[2] * c)
                + y * (g[1] * a + g[3] * b + g[4] * c)
                + z * (g[2] * a + g[4] * b + g[5] * c)
        };
        [
            entry(0, 0),
            entry(0, 1),
            entry(0, 2),
            entry(1, 1),
            entry(1, 2),
            entry(2, 2),
        ]
    };
    let [xx, xy, xz, yy, yz, zz] = result.map(narrow);
    SymMat3 {
        xx,
        xy,
        xz,
        yy,
        yz,
        zz,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const SCALES: [f32; 5] = [1e-6, 1e-3, 1., 1e4, 1e8];

    #[test]
    fn high_condition_responses_preserve_independent_axes() {
        for b in [0., 1e8] {
            let k = SymMat2 {
                xx: 1e6,
                xy: b,
                yy: 5.40001e11,
            };
            let m = solve_spd2(k);
            assert!((m.xx * k.xx + m.xy * k.xy - 1.).abs() < 1e-6);
            assert!((m.yy * k.yy + m.xy * k.xy - 1.).abs() < 1e-6);
        }
        let k = SymMat3 {
            xx: 1e6,
            yy: 5.40001e11,
            zz: 5.40001e11,
            ..SymMat3::ZERO
        };
        let m = solve_spd3(k);
        for axis in [Vec3::X, Vec3::Y, Vec3::Z] {
            assert!((m.mul_vec3(k.mul_vec3(axis)) - axis).length() < 1e-6);
        }
    }
    #[test]
    fn oblique_translation_survives_equilibration() {
        for (a, b, d) in [(1048577., -1048576., 1048577.), (1., 0., 2097153.)] {
            let k = SymMat3 {
                xx: a,
                xy: b,
                yy: d,
                zz: 2097153.,
                ..SymMat3::ZERO
            };
            let m = solve_spd3(k);
            let t = solve_spd2(SymMat2 {
                xx: a,
                xy: b,
                yy: d,
            });
            let planar = SymMat3 {
                xx: t.xx,
                xy: t.xy,
                yy: t.yy,
                ..SymMat3::ZERO
            };
            for axis in [Vec3::X, Vec3::Y, Vec3::X + Vec3::Y] {
                let v = k.mul_vec3(axis);
                for inv in [m, planar] {
                    let x = inv.mul_vec3(v);
                    assert!((x - axis).length() < 1e-5);
                    assert!((k.mul_vec3(x) - v).length() < v.length() * 1e-5);
                }
            }
        }
    }

    #[test]
    fn tangent_ranks_and_null_loads() {
        assert_eq!(solve_spd2(SymMat2::default()), SymMat2::default());
        for s in SCALES {
            // Compare every column, including the response to the locked component.
            for ([a, b, d], expected) in [
                ([0., 0., 2.], [0., 0., 0.5]),
                ([1., -2., 4.], [0.04, -0.08, 0.16]),
                ([2., 1., 3.], [0.6, -0.2, 0.4]),
            ] {
                let m = solve_spd2(SymMat2 {
                    xx: a * s,
                    xy: b * s,
                    yy: d * s,
                });
                for (v, w) in [m.xx, m.xy, m.yy].into_iter().zip(expected) {
                    assert!(abs_f32(v * s - w) < 1e-6);
                }
            }
        }
    }

    #[test]
    fn spatial_ranks_and_null_loads() {
        assert_eq!(solve_spd3(SymMat3::ZERO), SymMat3::ZERO);
        for s in SCALES {
            // Orthogonal eigenvectors with distinct eigenvalues, including zero.
            for basis in [
                [Vec3::Y, Vec3::X, Vec3::Z],
                [
                    Vec3::new(1., -1., 0.),
                    Vec3::new(1., 1., -2.),
                    Vec3::splat(1.),
                ]
                .map(Vec3::normalize_or_zero),
            ] {
                for rank in 1..=3 {
                    let mut k = SymMat3::ZERO;
                    for (i, &u) in basis[..rank].iter().enumerate() {
                        let v = u * ((i + 1) as f32 * s);
                        k = k + SymMat3 {
                            xx: u.x * v.x,
                            xy: u.x * v.y,
                            xz: u.x * v.z,
                            yy: u.y * v.y,
                            yz: u.y * v.z,
                            zz: u.z * v.z,
                        };
                    }
                    let m = solve_spd3(k);
                    for (i, u) in basis.into_iter().enumerate() {
                        let expected = if i < rank {
                            u * (1. / (i + 1) as f32)
                        } else {
                            Vec3::ZERO
                        };
                        assert!(
                            (m.mul_vec3(u * s) - expected).length() < 2e-6,
                            "{s} {rank} {k:?} {m:?}"
                        );
                    }
                }
            }
            // Translation locked, unit inverse inertia, r=(1,1,1): K=3I-rr^T.
            let m = solve_spd3(SymMat3 {
                xx: 2. * s,
                yy: 2. * s,
                zz: 2. * s,
                xy: -s,
                xz: -s,
                yz: -s,
            });
            assert_eq!(m.mul_vec3(Vec3::splat(s)), Vec3::ZERO);
            let v = Vec3::new(1., -2., 1.);
            assert!((m.mul_vec3(v * (3. * s)) - v).length() < 1e-6);
        }
    }
}
