//! Minimum-norm effective masses for symmetric positive semidefinite constraints.
//! Use f64 minors as in the foundation inverses. Even the cubic determinant of
//! finite f32 inputs fits without rescaling. Rank masks are relative to trace,
//! so changing units does not change the selected polynomial.
use baryx_foundation::math::*;
use core::hint::select_unpredictable as select;

// Allow for roundoff when a rank-deficient K = J M^-1 J^T was formed in f32.
const TOL: f64 = 8.0 * f32::EPSILON as f64;

// Each conditional is a lane select. Guard divisions even on inactive lanes.
fn reciprocal(x: f64, active: bool) -> f64 {
    1.0 / select(active, x, 1.0)
}
fn narrow(x: f64) -> f32 {
    flush_subnormal_f32(x as f32)
}

/// Returns the Moore-Penrose inverse of a finite PSD tangent response.
pub fn solve_spd2(k: SymMat2) -> SymMat2 {
    let [a, b, d] = [k.xx, k.xy, k.yy].map(f64::from);
    let t = a + d;
    let det = a * d - b * b;
    let full = det > TOL * t * t;
    // Rank one: K = t u u^T, hence K+ = K / t². Zero maps to zero.
    let scale = reciprocal(select(full, det, t * t), t > 0.0);
    let entry = |x, adj| narrow(select(full, adj, x) * scale);
    SymMat2 {
        xx: entry(a, d),
        xy: entry(b, -b),
        yy: entry(d, a),
    }
}

/// Returns the Moore-Penrose inverse of a finite PSD spatial response.
pub fn solve_spd3(k: SymMat3) -> SymMat3 {
    let [a, b, c, d, e, f] = [k.xx, k.xy, k.xz, k.yy, k.yz, k.zz].map(f64::from);
    let adj = [
        d * f - e * e,
        c * e - b * f,
        b * e - c * d,
        a * f - c * c,
        b * c - a * e,
        a * d - b * b,
    ];
    let t = a + d + f;
    let s = adj[0] + adj[3] + adj[5];
    let det = a * adj[0] + b * adj[1] + c * adj[2];
    let plane = s > TOL * t * t;
    let full = plane & (det > TOL * t * s);
    // Rank two: adj(K)/s projects onto the null axis. On the range,
    // Cayley-Hamilton gives K+ = (t P_range - K)/s, even for oblique locks.
    let null_scale = reciprocal(s, plane);
    let scale = reciprocal(select(full, det, select(plane, s, t * t)), t > 0.0);
    let entry = |x: f64, cofactor: f64, identity: f64| {
        let rank2 = t * (identity - cofactor * null_scale) - x;
        narrow(select(full, cofactor, select(plane, rank2, x)) * scale)
    };
    SymMat3 {
        xx: entry(a, adj[0], 1.),
        xy: entry(b, adj[1], 0.),
        xz: entry(c, adj[2], 0.),
        yy: entry(d, adj[3], 1.),
        yz: entry(e, adj[4], 0.),
        zz: entry(f, adj[5], 1.),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const SCALES: [f32; 5] = [1e-6, 1e-3, 1., 1e4, 1e8];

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
    fn eccentric_anchor_with_translation_locked() {
        use crate::body::{BodySim3d, anchor_mass};
        let a = BodySim3d::new(Vec3::ZERO, 0., Vec3::ZERO);
        let mut b = BodySim3d::new(Vec3::ZERO, 1., Vec3::splat(1.));
        // Lock only translation after preparing the free rotational response.
        b.inv_mass = 0.;
        let r = Vec3::splat(1.);
        let m = anchor_mass(&a, &b, Vec3::ZERO, r);
        assert_eq!(m.mul_vec3(r), Vec3::ZERO);
        let impulse = m.mul_vec3(Vec3::X);
        b.impulse(r, impulse);
        assert_eq!(b.state.lin_vel, Vec3::ZERO);
        assert!((b.velocity_at(r) - Vec3::new(2., -1., -1.) * (1. / 3.)).length() < 1e-6);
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
