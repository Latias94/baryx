//! Deterministic 3×3 symmetric Jacobi eigendecomposition for PCA/OBB frames and split planes.
use crate::voxelize::Cell;
use baryx_foundation::math::{
    DMat3, DVec3, Vec3, abs_f64, canonicalize_zero_f64, max_f64, sqrt_f64,
};

/// Orthonormal right-handed principal axes ordered by descending eigenvalue.
#[derive(Clone, Copy, Debug)]
pub(crate) struct PrincipalAxes {
    pub axes: [DVec3; 3],
    pub values: [f64; 3],
}

impl PrincipalAxes {
    pub const IDENTITY: Self = Self {
        axes: [DVec3::X, DVec3::Y, DVec3::Z],
        values: [0.0; 3],
    };

    pub fn rotation(self) -> DMat3 {
        DMat3::from_cols(self.axes[0], self.axes[1], self.axes[2])
    }
}

fn canonical_sign(v: DVec3) -> DVec3 {
    let a = [abs_f64(v.x), abs_f64(v.y), abs_f64(v.z)];
    let lead = if a[0] >= a[1] && a[0] >= a[2] {
        v.x
    } else if a[1] >= a[2] {
        v.y
    } else {
        v.z
    };
    let signed = if lead < 0.0 { -v } else { v };
    DVec3::new(
        canonicalize_zero_f64(signed.x),
        canonicalize_zero_f64(signed.y),
        canonicalize_zero_f64(signed.z),
    )
}

fn compare_vec(a: DVec3, b: DVec3) -> core::cmp::Ordering {
    a.x.total_cmp(&b.x)
        .then(a.y.total_cmp(&b.y))
        .then(a.z.total_cmp(&b.z))
}

fn fallback_orthogonal(u: DVec3) -> DVec3 {
    let ax = abs_f64(u.x);
    let ay = abs_f64(u.y);
    let az = abs_f64(u.z);
    let seed = if ax <= ay && ax <= az {
        DVec3::X
    } else if ay <= az {
        DVec3::Y
    } else {
        DVec3::Z
    };
    canonical_sign((seed - u * seed.dot(u)).normalize_or_zero())
}

/// Computes the exact eigensystem of a 3×3 symmetric matrix without `libm` trig calls.
pub(crate) fn jacobi_eigen(mut a: [[f64; 3]; 3]) -> PrincipalAxes {
    // Enforce exact symmetry before sweeps.
    a[1][0] = a[0][1];
    a[2][0] = a[0][2];
    a[2][1] = a[1][2];

    let trace_scale = max_f64(
        abs_f64(a[0][0]) + abs_f64(a[1][1]) + abs_f64(a[2][2]),
        max_f64(
            abs_f64(a[0][1]),
            max_f64(abs_f64(a[0][2]), abs_f64(a[1][2])),
        ),
    );
    if trace_scale == 0.0 || !trace_scale.is_finite() {
        return PrincipalAxes::IDENTITY;
    }

    // Eigenvectors stored as columns of v (v[row][col]).
    let mut v = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
    let tol = 1.0e-15 * trace_scale;

    for _ in 0..16 {
        let mut max_off = 0.0;
        for (p, q) in [(0, 1), (0, 2), (1, 2)] {
            let apq = a[p][q];
            let abs_apq = abs_f64(apq);
            max_off = max_f64(max_off, abs_apq);
            if abs_apq <= tol {
                continue;
            }
            let app = a[p][p];
            let aqq = a[q][q];
            let tau = (aqq - app) / (2.0 * apq);
            let t = if tau >= 0.0 {
                1.0 / (tau + sqrt_f64(1.0 + tau * tau))
            } else {
                -1.0 / (-tau + sqrt_f64(1.0 + tau * tau))
            };
            let c = 1.0 / sqrt_f64(1.0 + t * t);
            let s = t * c;
            let r = 3 - p - q;

            let arp = a[r][p];
            let arq = a[r][q];
            a[p][p] = app - t * apq;
            a[q][q] = aqq + t * apq;
            a[p][q] = 0.0;
            a[q][p] = 0.0;
            a[r][p] = c * arp - s * arq;
            a[p][r] = a[r][p];
            a[r][q] = s * arp + c * arq;
            a[q][r] = a[r][q];

            for row in &mut v {
                let vp = row[p];
                let vq = row[q];
                row[p] = c * vp - s * vq;
                row[q] = s * vp + c * vq;
            }
        }
        if max_off <= tol {
            break;
        }
    }

    let mut pairs = [0usize, 1, 2].map(|k| {
        let vec = canonical_sign(DVec3::new(v[0][k], v[1][k], v[2][k]).normalize_or_zero());
        (a[k][k], vec)
    });
    let max_val = max_f64(
        abs_f64(pairs[0].0),
        max_f64(abs_f64(pairs[1].0), abs_f64(pairs[2].0)),
    );
    let tie_eps = 1.0e-9 * max_val;

    // Insertion-sort 3 elements by descending eigenvalue, breaking near-ties canonically.
    for i in 1..3 {
        let mut j = i;
        while j > 0 {
            let (va, ua) = pairs[j - 1];
            let (vb, ub) = pairs[j];
            let swap = if abs_f64(va - vb) <= tie_eps {
                compare_vec(ub, ua).is_gt()
            } else {
                vb > va
            };
            if swap {
                pairs.swap(j - 1, j);
                j -= 1;
            } else {
                break;
            }
        }
    }

    let mut e0 = pairs[0].1;
    if e0.length_squared() == 0.0 {
        e0 = DVec3::X;
    } else {
        e0 = canonical_sign(e0.normalize_or_zero());
    }
    let mut e1 = pairs[1].1 - e0 * pairs[1].1.dot(e0);
    if e1.length_squared() <= 1.0e-18 {
        e1 = fallback_orthogonal(e0);
    } else {
        e1 = canonical_sign(e1.normalize_or_zero());
    }
    let e2 = e0.cross(e1).normalize_or_zero();
    let e2 = DVec3::new(
        canonicalize_zero_f64(e2.x),
        canonicalize_zero_f64(e2.y),
        canonicalize_zero_f64(e2.z),
    );

    PrincipalAxes {
        axes: [e0, e1, e2],
        values: [pairs[0].0, pairs[1].0, pairs[2].0],
    }
}

fn add_outer(cov: &mut [[f64; 3]; 3], d: DVec3, w: f64) {
    let a = d.to_array();
    for r in 0..3 {
        for c in r..3 {
            cov[r][c] += w * a[r] * a[c];
        }
    }
}

/// Exact area-weighted surface covariance over canonically sorted triangles.
pub(crate) fn from_triangles(tris: &[[Vec3; 3]]) -> PrincipalAxes {
    let mut total_area = 0.0;
    let mut weighted_mean = DVec3::ZERO;
    for tri in tris {
        let [a, b, c] = tri.map(DVec3::from);
        let area = 0.5 * (b - a).cross(c - a).length();
        total_area += area;
        weighted_mean += (a + b + c) * (area / 3.0);
    }
    if total_area <= 0.0 || !total_area.is_finite() {
        return PrincipalAxes::IDENTITY;
    }
    let mean = weighted_mean / total_area;
    let mut cov = [[0.0; 3]; 3];
    for tri in tris {
        let [a, b, c] = tri.map(DVec3::from);
        let area = 0.5 * (b - a).cross(c - a).length();
        let w = area / 12.0;
        let da = a - mean;
        let db = b - mean;
        let dc = c - mean;
        let dm = (da + db + dc) / 3.0;
        add_outer(&mut cov, da, w);
        add_outer(&mut cov, db, w);
        add_outer(&mut cov, dc, w);
        add_outer(&mut cov, dm, 9.0 * w);
    }
    jacobi_eigen(cov)
}

/// Exact area-weighted surface covariance over canonically sorted `DVec3` triangles.
pub(crate) fn from_dvec3_triangles(tris: &[[DVec3; 3]]) -> PrincipalAxes {
    let mut total_area = 0.0;
    let mut weighted_mean = DVec3::ZERO;
    for &[a, b, c] in tris {
        let area = 0.5 * (b - a).cross(c - a).length();
        total_area += area;
        weighted_mean += (a + b + c) * (area / 3.0);
    }
    if total_area <= 0.0 || !total_area.is_finite() {
        return PrincipalAxes::IDENTITY;
    }
    let mean = weighted_mean / total_area;
    let mut cov = [[0.0; 3]; 3];
    for &[a, b, c] in tris {
        let area = 0.5 * (b - a).cross(c - a).length();
        let w = area / 12.0;
        let da = a - mean;
        let db = b - mean;
        let dc = c - mean;
        let dm = (da + db + dc) / 3.0;
        add_outer(&mut cov, da, w);
        add_outer(&mut cov, db, w);
        add_outer(&mut cov, dc, w);
        add_outer(&mut cov, dm, 9.0 * w);
    }
    jacobi_eigen(cov)
}

/// Physical-space covariance over lexicographically sorted voxel cells.
pub(crate) fn from_cells(cells: &[Cell], cell_size: DVec3) -> PrincipalAxes {
    if cells.is_empty() {
        return PrincipalAxes::IDENTITY;
    }
    let mut sum = DVec3::ZERO;
    for &p in cells {
        sum += DVec3::from_array(p.map(f64::from)) * cell_size;
    }
    let mean = sum / cells.len() as f64;
    let mut cov = [[0.0; 3]; 3];
    for &p in cells {
        let d = DVec3::from_array(p.map(f64::from)) * cell_size - mean;
        add_outer(&mut cov, d, 1.0);
    }
    jacobi_eigen(cov)
}

/// Covariance over canonically sorted `DVec3` points for tight OBB initialization.
pub(crate) fn from_points(points: &[DVec3]) -> PrincipalAxes {
    if points.is_empty() {
        return PrincipalAxes::IDENTITY;
    }
    let sum = points.iter().fold(DVec3::ZERO, |acc, &p| acc + p);
    let mean = sum / points.len() as f64;
    let mut cov = [[0.0; 3]; 3];
    for &p in points {
        add_outer(&mut cov, p - mean, 1.0);
    }
    jacobi_eigen(cov)
}
