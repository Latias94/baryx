//! Stable Neo-Hookean anti-inversion tetrahedral FEM constraints (Macklin & Muller 2021).
//!
//! Solves coupled hydrostatic (`C_H = J - (1 + mu/lambda)`) and deviatoric (`C_D = ||F||_F`)
//! XPBD constraints via an exact 2x2 symmetric Schur system with polar-rotation fallback on
//! collapsed/inverted elements so severely compressed meshes (e.g. 10% volume) rebound cleanly
//! to 100% rest volume with zero rest stress and `det(F) > 0`.

use crate::{Result, SoftBodyAsset3d, constraints::volume, finite, require};
use alloc::vec::Vec;
use baryx_3d::{DVec3, TaskScheduler, Vec3};
use baryx_core::scheduler::TaskKind;
use baryx_foundation::{
    fp_guard::DeterministicFpGuard,
    math::{Mat3, abs_f64, flush_subnormal_f32, max_f64, sqrt_f64},
};
use core::sync::atomic::{AtomicU32, Ordering::Relaxed};

/// Stable Neo-Hookean tetrahedral finite element (`[v0, v1, v2, v3]`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct NeoHookeanTet3d {
    /// Positively oriented vertex indices `[v0, v1, v2, v3]` in the rest array.
    pub vertices: [usize; 4],
    /// Positive rest volume `V_0` in cubic metres.
    pub rest_volume: f32,
    /// Precomputed inverse rest edge matrix `D_m^{-1}`.
    pub inv_rest_matrix: Mat3,
    /// Second Lame parameter (shear modulus `mu > 0`, Pascals).
    pub mu: f32,
    /// First Lame parameter (`lambda > 0`, Pascals).
    pub lambda: f32,
}

impl NeoHookeanTet3d {
    /// Builds a Stable Neo-Hookean tetrahedron from Lame parameters `(mu, lambda)`.
    pub fn from_lame(vertices: [usize; 4], rest: &[Vec3], mu: f32, lambda: f32) -> Result<Self> {
        let n = rest.len();
        require(
            vertices
                .iter()
                .enumerate()
                .all(|(j, &i)| i < n && !vertices[..j].contains(&i)),
        )?;
        finite(mu.is_finite() && lambda.is_finite())?;
        require(mu > 0.0 && lambda > 0.0)?;
        let pts = vertices.map(|i| rest[i]);
        let rest_volume = volume::signed(pts);
        finite(rest_volume.is_finite())?;
        require(rest_volume > 1e-12)?;
        let dm = Mat3 {
            x_axis: pts[1] - pts[0],
            y_axis: pts[2] - pts[0],
            z_axis: pts[3] - pts[0],
        };
        let inv_rest_matrix = invert_mat3_f64(dm)?;
        Ok(Self {
            vertices,
            rest_volume,
            inv_rest_matrix,
            mu,
            lambda,
        })
    }

    /// Builds a Stable Neo-Hookean tetrahedron from Young's modulus `E > 0` (Pa) and Poisson's
    /// ratio `nu in (0.0, 0.4995]`.
    pub fn from_youngs_poisson(
        vertices: [usize; 4],
        rest: &[Vec3],
        youngs_modulus: f32,
        poisson_ratio: f32,
    ) -> Result<Self> {
        finite(youngs_modulus.is_finite() && poisson_ratio.is_finite())?;
        require(youngs_modulus > 0.0 && poisson_ratio > 0.0 && poisson_ratio < 0.4999)?;
        let mu = youngs_modulus / (2.0 * (1.0 + poisson_ratio));
        let lambda = (youngs_modulus * poisson_ratio)
            / ((1.0 + poisson_ratio) * (1.0 - 2.0 * poisson_ratio));
        Self::from_lame(vertices, rest, mu, lambda)
    }

    /// Evaluates the 3x3 deformation gradient `F = D_s * D_m^{-1}` for particle slice `x`.
    ///
    /// Returns [`baryx_3d::PhysicsError::InvalidParameter`] if any vertex index is out of bounds,
    /// or [`baryx_3d::PhysicsError::NonFinite`] if any referenced particle position is non-finite.
    #[inline]
    pub fn deformation_gradient(&self, x: &[Vec3]) -> Result<Mat3> {
        let p0 = *x
            .get(self.vertices[0])
            .ok_or(baryx_3d::PhysicsError::InvalidParameter)?;
        let p1 = *x
            .get(self.vertices[1])
            .ok_or(baryx_3d::PhysicsError::InvalidParameter)?;
        let p2 = *x
            .get(self.vertices[2])
            .ok_or(baryx_3d::PhysicsError::InvalidParameter)?;
        let p3 = *x
            .get(self.vertices[3])
            .ok_or(baryx_3d::PhysicsError::InvalidParameter)?;
        finite(p0.is_finite() && p1.is_finite() && p2.is_finite() && p3.is_finite())?;
        let ds = Mat3 {
            x_axis: p1 - p0,
            y_axis: p2 - p0,
            z_axis: p3 - p0,
        };
        Ok(mul_mat3(ds, self.inv_rest_matrix))
    }

    /// Evaluates `det(F) = V_current / V_rest`. Positive means non-inverted.
    ///
    /// Returns an error if any vertex index is out of bounds or non-finite.
    #[inline]
    pub fn det_f(&self, x: &[Vec3]) -> Result<f32> {
        let f = self.deformation_gradient(x)?;
        Ok(f.x_axis.cross(f.y_axis).dot(f.z_axis))
    }
}

#[inline]
fn mul_mat3(a: Mat3, b: Mat3) -> Mat3 {
    Mat3 {
        x_axis: a.mul_vec3(b.x_axis),
        y_axis: a.mul_vec3(b.y_axis),
        z_axis: a.mul_vec3(b.z_axis),
    }
}

fn invert_mat3_f64(m: Mat3) -> Result<Mat3> {
    let c0 = DVec3::from(m.x_axis);
    let c1 = DVec3::from(m.y_axis);
    let c2 = DVec3::from(m.z_axis);
    let cross = |a: DVec3, b: DVec3| {
        DVec3::new(
            a.y * b.z - a.z * b.y,
            a.z * b.x - a.x * b.z,
            a.x * b.y - a.y * b.x,
        )
    };
    let dot = |a: DVec3, b: DVec3| (a.x * b.x + a.y * b.y) + a.z * b.z;
    let r0 = cross(c1, c2);
    let r1 = cross(c2, c0);
    let r2 = cross(c0, c1);
    let det = dot(c0, r0);
    finite(det.is_finite())?;
    require(abs_f64(det) > 1e-18)?;
    let inv = 1.0 / det;
    let out = Mat3 {
        x_axis: Vec3::new(
            flush_subnormal_f32((r0.x * inv) as f32),
            flush_subnormal_f32((r1.x * inv) as f32),
            flush_subnormal_f32((r2.x * inv) as f32),
        ),
        y_axis: Vec3::new(
            flush_subnormal_f32((r0.y * inv) as f32),
            flush_subnormal_f32((r1.y * inv) as f32),
            flush_subnormal_f32((r2.y * inv) as f32),
        ),
        z_axis: Vec3::new(
            flush_subnormal_f32((r0.z * inv) as f32),
            flush_subnormal_f32((r1.z * inv) as f32),
            flush_subnormal_f32((r2.z * inv) as f32),
        ),
    };
    finite(out.x_axis.is_finite() && out.y_axis.is_finite() && out.z_axis.is_finite())?;
    Ok(out)
}

#[inline]
fn ddot(a: DVec3, b: DVec3) -> f64 {
    (a.x * b.x + a.y * b.y) + a.z * b.z
}

#[inline]
fn dcross(a: DVec3, b: DVec3) -> DVec3 {
    DVec3::new(
        a.y * b.z - a.z * b.y,
        a.z * b.x - a.x * b.z,
        a.x * b.y - a.y * b.x,
    )
}

#[inline]
fn dmul_mat3_vec(cols: [DVec3; 3], v: DVec3) -> DVec3 {
    DVec3::new(
        (cols[0].x * v.x + cols[1].x * v.y) + cols[2].x * v.z,
        (cols[0].y * v.x + cols[1].y * v.y) + cols[2].y * v.z,
        (cols[0].z * v.x + cols[1].z * v.y) + cols[2].z * v.z,
    )
}

#[inline]
fn dmul_mat3(a: [DVec3; 3], b: [DVec3; 3]) -> [DVec3; 3] {
    [
        dmul_mat3_vec(a, b[0]),
        dmul_mat3_vec(a, b[1]),
        dmul_mat3_vec(a, b[2]),
    ]
}

/// Solves one Stable Neo-Hookean tetrahedron in-place with an `f64` exact-shear Woodbury +
/// Sherman-Morrison implicit step on `P(F) = mu*(F - cof(F)) + lambda*(J - 1)*cof(F)` and
/// bounded polar anti-inversion recovery when collapsed or inverted.
pub(crate) fn solve_neo_hookean_tet(
    p: &mut [Vec3; 4],
    rest: [Vec3; 4],
    w: [f32; 4],
    tet: NeoHookeanTet3d,
    hh_iter: f32,
) {
    if w[0] + w[1] + w[2] + w[3] <= 0.0 || hh_iter <= 1e-30 {
        return;
    }

    let inv_dm = [
        DVec3::from(tet.inv_rest_matrix.x_axis),
        DVec3::from(tet.inv_rest_matrix.y_axis),
        DVec3::from(tet.inv_rest_matrix.z_axis),
    ];
    let q_t = [
        DVec3::new(inv_dm[0].x, inv_dm[1].x, inv_dm[2].x),
        DVec3::new(inv_dm[0].y, inv_dm[1].y, inv_dm[2].y),
        DVec3::new(inv_dm[0].z, inv_dm[1].z, inv_dm[2].z),
    ];
    let g = [-(q_t[0] + q_t[1] + q_t[2]), q_t[0], q_t[1], q_t[2]];

    let build_f_cof = |pts: [Vec3; 4]| -> ([DVec3; 3], f64, [DVec3; 3]) {
        let p0 = DVec3::from(pts[0]);
        let ds = [
            DVec3::from(pts[1]) - p0,
            DVec3::from(pts[2]) - p0,
            DVec3::from(pts[3]) - p0,
        ];
        let f = dmul_mat3(ds, inv_dm);
        let cof = [dcross(f[1], f[2]), dcross(f[2], f[0]), dcross(f[0], f[1])];
        let j = ddot(f[0], cof[0]);
        (f, j, cof)
    };

    let (mut f, mut j, mut cof) = build_f_cof(*p);

    // Invertible polar anti-inversion guard: if collapsed near/below zero volume and cofactor
    // degenerates, pull smoothly along nearest proper rotation before implicit projection.
    let cof_norm_sq = ddot(cof[0], cof[0]) + ddot(cof[1], cof[1]) + ddot(cof[2], cof[2]);
    if j <= 0.0 && cof_norm_sq < 1e-12 {
        volume::corotated_recover_public(p, rest, w);
        (f, j, cof) = build_f_cof(*p);
    }

    let mu = f64::from(tet.mu);
    let lam = f64::from(tet.lambda);
    let v0_hh = f64::from(tet.rest_volume) * f64::from(hh_iter);
    let beta_mu = mu * v0_hh;
    let beta_lam = lam * v0_hh;
    if !(beta_mu.is_finite() && beta_lam.is_finite() && beta_mu > 0.0 && beta_lam > 0.0) {
        return;
    }

    // Exact rest-canceled Stable Neo-Hookean First Piola-Kirchhoff stress:
    //   P(F) = mu * (F - cof(F)) + lambda * (J - 1) * cof(F)
    // Identically zero at any proper rotation F = R (zero cancellation error even at 1e12 Pa).
    let jm1 = j - 1.0;
    let pk = [
        (f[0] - cof[0]) * mu + cof[0] * (lam * jm1),
        (f[1] - cof[1]) * mu + cof[1] * (lam * jm1),
        (f[2] - cof[2]) * mu + cof[2] * (lam * jm1),
    ];

    let r = [
        dmul_mat3_vec(pk, g[0]) * (-v0_hh),
        dmul_mat3_vec(pk, g[1]) * (-v0_hh),
        dmul_mat3_vec(pk, g[2]) * (-v0_hh),
        dmul_mat3_vec(pk, g[3]) * (-v0_hh),
    ];
    let gh = [
        dmul_mat3_vec(cof, g[0]),
        dmul_mat3_vec(cof, g[1]),
        dmul_mat3_vec(cof, g[2]),
        dmul_mat3_vec(cof, g[3]),
    ];

    // Exact implicit shear Hessian A_0 = W^{-1} + (shear_scale * mu * V_0 * hh) * (G ⊗ I_3)
    // inverted in closed form via the 3x3 SPD Woodbury matrix M_3 = alpha_s * I_3 + sum w_k g_k g_k^T.
    // Using shear_scale >= 2.0 captures both mu*F and -mu*cof(F) curvature at F=I so even ultra-stiff
    // moduli (1e10..1e12 Pa) never overshoot on tiny shear perturbations.
    let f_norm_sq = ddot(f[0], f[0]) + ddot(f[1], f[1]) + ddot(f[2], f[2]);
    let shear_scale = max_f64(2.0, 1.0 + sqrt_f64(max_f64(0.0, f_norm_sq) * (1.0 / 3.0)));
    let alpha_shear = 1.0 / (shear_scale * beta_mu);
    let alpha_h = 1.0 / beta_lam;

    let mut trace_gw = 0.0_f64;
    let mut m3 = [DVec3::ZERO; 3];
    for k in 0..4 {
        let wk = f64::from(w[k]);
        if wk > 0.0 {
            let gk = g[k];
            trace_gw += wk * ddot(gk, gk);
            m3[0] += gk * (wk * gk.x);
            m3[1] += gk * (wk * gk.y);
            m3[2] += gk * (wk * gk.z);
        }
    }
    let alpha_reg = max_f64(alpha_shear, 1e-12 * trace_gw);
    m3[0].x += alpha_reg;
    m3[1].y += alpha_reg;
    m3[2].z += alpha_reg;

    let r0 = dcross(m3[1], m3[2]);
    let r1 = dcross(m3[2], m3[0]);
    let r2 = dcross(m3[0], m3[1]);
    let det_m3 = ddot(m3[0], r0);
    if !(det_m3.is_finite() && det_m3 > 1e-300) {
        if j <= 0.0 {
            volume::corotated_recover_public(p, rest, w);
        }
        return;
    }
    let inv_det = 1.0 / det_m3;
    let m3_inv = [
        DVec3::new(r0.x * inv_det, r1.x * inv_det, r2.x * inv_det),
        DVec3::new(r0.y * inv_det, r1.y * inv_det, r2.y * inv_det),
        DVec3::new(r0.z * inv_det, r1.z * inv_det, r2.z * inv_det),
    ];

    let apply_a0_inv = |vecs: [DVec3; 4]| -> [DVec3; 4] {
        // Compute B * W * vecs for each world axis x, y, z independently.
        let mut bx = DVec3::ZERO;
        let mut by = DVec3::ZERO;
        let mut bz = DVec3::ZERO;
        for k in 0..4 {
            let wk = f64::from(w[k]);
            if wk > 0.0 {
                let gk = g[k];
                bx += gk * (wk * vecs[k].x);
                by += gk * (wk * vecs[k].y);
                bz += gk * (wk * vecs[k].z);
            }
        }
        let zx = dmul_mat3_vec(m3_inv, bx);
        let zy = dmul_mat3_vec(m3_inv, by);
        let zz = dmul_mat3_vec(m3_inv, bz);
        let mut out = [DVec3::ZERO; 4];
        for k in 0..4 {
            let wk = f64::from(w[k]);
            if wk > 0.0 {
                let gk = g[k];
                out[k] = DVec3::new(
                    wk * (vecs[k].x - ddot(gk, zx)),
                    wk * (vecs[k].y - ddot(gk, zy)),
                    wk * (vecs[k].z - ddot(gk, zz)),
                );
            }
        }
        out
    };

    let dp0 = apply_a0_inv(r);
    let q = apply_a0_inv(gh);

    // Exact rank-1 Sherman-Morrison update for the hydrostatic term (1/alpha_h) * gh * gh^T.
    let gh_dp0 =
        ddot(gh[0], dp0[0]) + ddot(gh[1], dp0[1]) + ddot(gh[2], dp0[2]) + ddot(gh[3], dp0[3]);
    let gh_q = ddot(gh[0], q[0]) + ddot(gh[1], q[1]) + ddot(gh[2], q[2]) + ddot(gh[3], q[3]);
    let denom = alpha_h + max_f64(0.0, gh_q);
    let coeff = if denom.is_finite() && denom > 1e-300 {
        gh_dp0 / denom
    } else {
        0.0
    };
    if !coeff.is_finite() {
        if j <= 0.0 {
            volume::corotated_recover_public(p, rest, w);
        }
        return;
    }

    // Compute bounded displacement in f64; guard against runaway steps on extreme inversion.
    let mut rest_diam_sq = 0.0_f64;
    for a in 0..4 {
        for b in (a + 1)..4 {
            let dr = DVec3::from(rest[b]) - DVec3::from(rest[a]);
            rest_diam_sq = max_f64(rest_diam_sq, ddot(dr, dr));
        }
    }
    let max_step_sq = if j <= 0.0 {
        16.0 * rest_diam_sq
    } else {
        f64::INFINITY
    };

    let mut dps = [DVec3::ZERO; 4];
    for k in 0..4 {
        if w[k] > 0.0 {
            let dp = dp0[k] - q[k] * coeff;
            if !dp.is_finite() || (j <= 0.0 && ddot(dp, dp) > max_step_sq) {
                volume::corotated_recover_public(p, rest, w);
                return;
            }
            dps[k] = dp;
        }
    }

    for k in 0..4 {
        if w[k] > 0.0 {
            let dp = Vec3::new(dps[k].x as f32, dps[k].y as f32, dps[k].z as f32);
            p[k] = (p[k] + dp).flush_subnormal();
        }
    }
}

#[derive(Default)]
pub(crate) struct Output {
    pos: [AtomicU32; 12],
}

pub(crate) fn scratch(a: &SoftBodyAsset3d) -> Vec<Output> {
    (0..a.neo_hookean_colors.iter().map(Vec::len).max().unwrap_or(0))
        .map(|_| Output::default())
        .collect()
}

pub(crate) struct Pass<'a> {
    pub asset: &'a SoftBodyAsset3d,
    pub x: &'a mut [Vec3],
    pub weights: &'a [f32],
    pub hh_iter: f32,
    pub out: &'a [Output],
    pub scheduler: &'a dyn TaskScheduler,
}

impl Pass<'_> {
    pub fn run(self) {
        for ids in &self.asset.neo_hookean_colors {
            if ids.is_empty() {
                continue;
            }
            let workers = self
                .scheduler
                .worker_count()
                .clamp(1, 16)
                .min(ids.len().div_ceil(16));
            let worker_fn = |worker: usize| {
                let _fp = DeterministicFpGuard::enter();
                for (slot, &id) in ids.iter().enumerate().skip(worker).step_by(workers) {
                    let tet = self.asset.neo_hookean_tets[id];
                    let mut p = tet.vertices.map(|i| self.x[i]);
                    let rest = tet.vertices.map(|i| self.asset.rest[i]);
                    let w = tet.vertices.map(|i| self.weights[i]);
                    solve_neo_hookean_tet(&mut p, rest, w, tet, self.hh_iter);
                    let out = &self.out[slot];
                    for (k, pt) in p.into_iter().enumerate() {
                        let base = k * 3;
                        out.pos[base].store(pt.x.to_bits(), Relaxed);
                        out.pos[base + 1].store(pt.y.to_bits(), Relaxed);
                        out.pos[base + 2].store(pt.z.to_bits(), Relaxed);
                    }
                }
            };
            if workers > 1 {
                self.scheduler
                    .scope_workers(TaskKind::SolverGang, workers, &worker_fn);
            } else {
                worker_fn(0);
            }
            for (&id, out) in ids.iter().zip(self.out) {
                let verts = self.asset.neo_hookean_tets[id].vertices;
                for (k, &vi) in verts.iter().enumerate() {
                    if self.weights[vi] > 0.0 {
                        let base = k * 3;
                        self.x[vi] = Vec3::new(
                            f32::from_bits(out.pos[base].load(Relaxed)),
                            f32::from_bits(out.pos[base + 1].load(Relaxed)),
                            f32::from_bits(out.pos[base + 2].load(Relaxed)),
                        );
                    }
                }
            }
        }
    }
}
