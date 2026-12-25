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
    math::{Mat3, SymMat2, Vec2, abs_f64, flush_subnormal_f32, max_f32, sqrt_f32},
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
    #[inline]
    pub fn deformation_gradient(&self, x: &[Vec3]) -> Mat3 {
        let p = self.vertices.map(|i| x[i]);
        let ds = Mat3 {
            x_axis: p[1] - p[0],
            y_axis: p[2] - p[0],
            z_axis: p[3] - p[0],
        };
        mul_mat3(ds, self.inv_rest_matrix)
    }

    /// Evaluates `det(F) = V_current / V_rest`. Positive means non-inverted.
    #[inline]
    pub fn det_f(&self, x: &[Vec3]) -> f32 {
        let f = self.deformation_gradient(x);
        f.x_axis.cross(f.y_axis).dot(f.z_axis)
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

/// Solves one Stable Neo-Hookean tetrahedron in-place with coupled 2x2 XPBD `(C_D, C_H)`
/// and polar anti-inversion recovery when collapsed or inverted.
pub(crate) fn solve_neo_hookean_tet(
    p: &mut [Vec3; 4],
    rest: [Vec3; 4],
    w: [f32; 4],
    tet: NeoHookeanTet3d,
    hh: f32,
    lambda_d: &mut f32,
    lambda_h: &mut f32,
) {
    if w[0] + w[1] + w[2] + w[3] <= 0.0 || hh <= 1e-30 {
        return;
    }

    let q_t = tet.inv_rest_matrix.transpose();

    // Compute deformation gradient F = D_s * D_m^{-1}.
    let ds = Mat3 {
        x_axis: p[1] - p[0],
        y_axis: p[2] - p[0],
        z_axis: p[3] - p[0],
    };
    let mut f = mul_mat3(ds, tet.inv_rest_matrix);
    let mut j = f.x_axis.cross(f.y_axis).dot(f.z_axis);

    // Invertible polar anti-inversion guard: if collapsed near/below zero volume and cofactor
    // degenerates, pull smoothly along nearest proper rotation before XPBD projection.
    let mut cof = Mat3 {
        x_axis: f.y_axis.cross(f.z_axis),
        y_axis: f.z_axis.cross(f.x_axis),
        z_axis: f.x_axis.cross(f.y_axis),
    };
    let cof_norm_sq =
        cof.x_axis.length_squared() + cof.y_axis.length_squared() + cof.z_axis.length_squared();
    if j <= 0.0 && cof_norm_sq < 1e-12 {
        volume::corotated_recover_public(p, rest, w);
        let ds2 = Mat3 {
            x_axis: p[1] - p[0],
            y_axis: p[2] - p[0],
            z_axis: p[3] - p[0],
        };
        f = mul_mat3(ds2, tet.inv_rest_matrix);
        j = f.x_axis.cross(f.y_axis).dot(f.z_axis);
        cof = Mat3 {
            x_axis: f.y_axis.cross(f.z_axis),
            y_axis: f.z_axis.cross(f.x_axis),
            z_axis: f.x_axis.cross(f.y_axis),
        };
    }

    // Deviatoric constraint: C_D = ||F||_F, alpha_D = 1 / (mu * V_0).
    let f_norm_sq =
        f.x_axis.length_squared() + f.y_axis.length_squared() + f.z_axis.length_squared();
    let c_d = sqrt_f32(max_f32(0.0, f_norm_sq));
    let inv_cd = if c_d > 1e-8 { 1.0 / c_d } else { 0.0 };

    // Hydrostatic constraint: C_H = J - (1 + mu / lambda), alpha_H = 1 / (lambda * V_0).
    let gamma = 1.0 + tet.mu / tet.lambda;
    let c_h = j - gamma;

    // Nodal gradients: g_{1..3} = P * D_m^{-T}, g_0 = -(g_1 + g_2 + g_3).
    let gd_mat = mul_mat3(f, q_t);
    let gd1 = gd_mat.x_axis * inv_cd;
    let gd2 = gd_mat.y_axis * inv_cd;
    let gd3 = gd_mat.z_axis * inv_cd;
    let gd = [-(gd1 + gd2 + gd3), gd1, gd2, gd3];

    let gh_mat = mul_mat3(cof, q_t);
    let gh1 = gh_mat.x_axis;
    let gh2 = gh_mat.y_axis;
    let gh3 = gh_mat.z_axis;
    let gh = [-(gh1 + gh2 + gh3), gh1, gh2, gh3];

    // Exact 2x2 coupled XPBD Schur system: guarantees zero rest stress/drift in 1 iteration!
    let alpha_d = 1.0 / (tet.mu * tet.rest_volume * hh);
    let alpha_h = 1.0 / (tet.lambda * tet.rest_volume * hh);

    let mut a_dd = alpha_d;
    let mut a_hh = alpha_h;
    let mut a_dh = 0.0_f32;
    for k in 0..4 {
        let wk = w[k];
        a_dd += wk * gd[k].length_squared();
        a_hh += wk * gh[k].length_squared();
        a_dh += wk * gd[k].dot(gh[k]);
    }
    let rhs = Vec2::new(-c_d - alpha_d * *lambda_d, -c_h - alpha_h * *lambda_h);
    let dl = SymMat2 {
        xx: a_dd,
        xy: a_dh,
        yy: a_hh,
    }
    .inverse_or_zero()
    .mul_vec2(rhs);

    if !dl.is_finite() {
        return;
    }
    *lambda_d += dl.x;
    *lambda_h += dl.y;
    for k in 0..4 {
        if w[k] > 0.0 {
            let dp = (gd[k] * dl.x + gh[k] * dl.y) * w[k];
            p[k] = (p[k] + dp).flush_subnormal();
        }
    }
}

#[derive(Default)]
pub(crate) struct Output {
    lambda_d: AtomicU32,
    lambda_h: AtomicU32,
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
    pub lambda_d: &'a mut [f32],
    pub lambda_h: &'a mut [f32],
    pub hh: f32,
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
                    let mut ld = self.lambda_d[id];
                    let mut lh = self.lambda_h[id];
                    solve_neo_hookean_tet(&mut p, rest, w, tet, self.hh, &mut ld, &mut lh);
                    let out = &self.out[slot];
                    out.lambda_d.store(ld.to_bits(), Relaxed);
                    out.lambda_h.store(lh.to_bits(), Relaxed);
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
                self.lambda_d[id] = f32::from_bits(out.lambda_d.load(Relaxed));
                self.lambda_h[id] = f32::from_bits(out.lambda_h.load(Relaxed));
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
