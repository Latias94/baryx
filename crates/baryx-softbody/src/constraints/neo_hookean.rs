//! Stable Neo-Hookean anti-inversion tetrahedral FEM constraints (Macklin & Muller 2021).
//!
//! Solves coupled hydrostatic (`C_H = J - (1 + mu/lambda_snh)`) and deviatoric (`C_D = ||F||_F`)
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
    simd::{Simd, SimdDispatch, SimdLevel, dispatch_simd},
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
    /// ratio `nu in (0.0, 0.4999)`.
    /// The solver shifts lambda by mu so the linearized bulk modulus is lambda + 2 mu / 3.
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

/// Coupled hydrostatic and deviatoric XPBD block. The two gradients are parallel at
/// rest, so retain compliance and perform the Schur solve in double precision.
/// Returns true for a split position recovery, which must not launch the tet.
pub(crate) fn solve_neo_hookean_tet(
    p: &mut [Vec3; 4],
    rest: [Vec3; 4],
    w: [f32; 4],
    tet: NeoHookeanTet3d,
    hh: f32,
    lambda: &mut [f64; 2],
) -> bool {
    if w[0] + w[1] + w[2] + w[3] <= 0.0 || hh <= 1e-30 {
        return false;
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

    let build_f_cof = |pts: [DVec3; 4]| -> ([DVec3; 3], f64, [DVec3; 3]) {
        let p0 = pts[0];
        let ds = [pts[1] - p0, pts[2] - p0, pts[3] - p0];
        let f = dmul_mat3(ds, inv_dm);
        let cof = [dcross(f[1], f[2]), dcross(f[2], f[0]), dcross(f[0], f[1])];
        let j = ddot(f[0], cof[0]);
        (f, j, cof)
    };

    let (mut f, mut j, mut cof) = build_f_cof(p.map(DVec3::from));

    let mu = f64::from(tet.mu);
    let lam = f64::from(tet.lambda);
    // Below this isotropic stretch the shrink term dominates pressure even
    // for positive J. Recover on the proper rotation branch without applying
    // the deviatoric contraction or retaining its multipliers.
    let critical = mu / (lam + 2.0 * mu);
    let collapsed = |f: [DVec3; 3], j: f64, cof: [DVec3; 3]| {
        let norm_sq = |v: [DVec3; 3]| ddot(v[0], v[0]) + ddot(v[1], v[1]) + ddot(v[2], v[2]);
        norm_sq(cof) < 1e-12
            || (j < critical * critical * critical && norm_sq(f) < 3.0 * critical * critical)
    };
    if collapsed(f, j, cof) {
        volume::corotated_recover_public(p, rest, w);
        *lambda = [0.0; 2];
        return true;
    }
    let v0_hh = f64::from(tet.rest_volume) * f64::from(hh);
    let beta_mu = mu * v0_hh;
    let lam_snh = lam + mu;
    let alpha = 1.0 + mu / lam_snh;
    let beta_lam = lam_snh * v0_hh;
    if !(beta_mu.is_finite() && beta_lam.is_finite() && beta_mu > 0.0 && beta_lam > 0.0) {
        return false;
    }

    // Positive shear curvature preconditions the local nonlinear solve. Without it
    // the rank-two linearization has no stiffness in trace-free directions at rest.
    // Re-evaluate the primal residual below so the preconditioner adds no compliance.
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
            *lambda = [0.0; 2];
            return true;
        }
        return false;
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

    let alpha_d = 1.0 / beta_mu;
    let start = p.map(DVec3::from);
    let mut x = start;
    let mut previous = [DVec3::ZERO; 4];
    let [mut lambda_h, mut lambda_d] = *lambda;
    // Local iterations refine the same XPBD block with the same predicted positions.
    // The outer colored sweep alone exchanges corrections with neighboring tets.
    for inner in 0..24 {
        let cd = sqrt_f64(ddot(f[0], f[0]) + ddot(f[1], f[1]) + ddot(f[2], f[2]));
        if cd <= 1e-20 || (inner > 0 && collapsed(f, j, cof)) {
            volume::corotated_recover_public(p, rest, w);
            *lambda = [0.0; 2];
            return true;
        }
        let gh = g.map(|v| dmul_mat3_vec(cof, v));
        let gd = g.map(|v| dmul_mat3_vec(f, v) * (1.0 / cd));
        let mut residual = [DVec3::ZERO; 4];
        for i in 0..4 {
            if w[i] > 0.0 {
                let force = gh[i] * lambda_h + gd[i] * lambda_d;
                if inner == 0 {
                    previous[i] = force;
                }
                residual[i] = force - previous[i] - (x[i] - start[i]) * (1.0 / f64::from(w[i]));
            }
        }
        let z = apply_a0_inv(residual);
        let qh = apply_a0_inv(gh);
        let qd = apply_a0_inv(gd);
        let dot = |a: [DVec3; 4], b: [DVec3; 4]| {
            ddot(a[0], b[0]) + ddot(a[1], b[1]) + ddot(a[2], b[2]) + ddot(a[3], b[3])
        };
        let ah = alpha_h + dot(gh, qh);
        let ad = alpha_d + dot(gd, qd);
        let b = dot(gh, qd);
        let rh = alpha - j - alpha_h * lambda_h - dot(gh, z);
        let rd = -cd - alpha_d * lambda_d - dot(gd, z);
        let det = ah * ad - b * b;
        if !det.is_finite() || det <= 0.0 {
            return false;
        }
        let dh = (ad * rh - b * rd) / det;
        let dd = (ah * rd - b * rh) / det;
        let dx: [DVec3; 4] = core::array::from_fn(|i| z[i] + qh[i] * dh + qd[i] * dd);
        let mut scale = 1.0;
        // Keep a positive element in the orientation-preserving component.
        let mut trial = core::array::from_fn(|i| x[i] + dx[i]);
        let mut state = build_f_cof(trial);
        while j > 0.0 && state.1 <= 0.0 && scale > 1e-6 {
            scale *= 0.5;
            trial = core::array::from_fn(|i| x[i] + dx[i] * scale);
            state = build_f_cof(trial);
        }
        if !state.1.is_finite() || (j > 0.0 && state.1 <= 0.0) {
            return false;
        }
        x = trial;
        (f, j, cof) = state;
        lambda_h += dh * scale;
        lambda_d += dd * scale;
        if dot(dx, dx) <= 1e-20 {
            break;
        }
    }
    *lambda = [lambda_h, lambda_d];
    for i in 0..4 {
        if w[i] > 0.0 {
            p[i] = Vec3::new(x[i].x as f32, x[i].y as f32, x[i].z as f32);
        }
    }
    false
}

#[derive(Default)]
pub(crate) struct Output {
    pos: [AtomicU32; 12],
    recovered: AtomicU32,
    // Keep f64 multipliers exact on targets without 64-bit atomics.
    dual: [[AtomicU32; 2]; 2],
}

pub(crate) fn scratch(a: &SoftBodyAsset3d) -> Vec<Output> {
    (0..a.neo_hookean_colors.iter().map(Vec::len).max().unwrap_or(0))
        .map(|_| Output::default())
        .collect()
}

pub(crate) struct Pass<'a> {
    pub level: SimdLevel,
    pub asset: &'a SoftBodyAsset3d,
    pub x: &'a mut [Vec3],
    pub recovery: &'a mut [Vec3],
    pub weights: &'a [f32],
    pub hh: f32,
    pub lambda: &'a mut [[f64; 2]],
    pub out: &'a [Output],
    pub scheduler: &'a dyn TaskScheduler,
}

#[inline(always)]
#[allow(clippy::too_many_arguments)]
fn run_serial_color<S: Simd>(
    s: S,
    ids: &[usize],
    asset: &SoftBodyAsset3d,
    x: &mut [Vec3],
    recovery: &mut [Vec3],
    weights: &[f32],
    hh: f32,
    lambda: &mut [[f64; 2]],
) {
    for group in ids.chunks(S::LANES) {
        let mut coords = [[0.0; 8]; 12];
        let mut recovered = [false; 8];
        for (lane, &id) in group.iter().enumerate() {
            let tet = asset.neo_hookean_tets[id];
            let mut p = tet.vertices.map(|i| x[i]);
            let rest = tet.vertices.map(|i| asset.rest[i]);
            let w = tet.vertices.map(|i| weights[i]);
            let mut dual = lambda[id];
            recovered[lane] = solve_neo_hookean_tet(&mut p, rest, w, tet, hh, &mut dual);
            lambda[id] = dual;
            for (k, pt) in p.into_iter().enumerate() {
                coords[k * 3][lane] = pt.x;
                coords[k * 3 + 1][lane] = pt.y;
                coords[k * 3 + 2][lane] = pt.z;
            }
        }
        for values in &mut coords {
            s.store_f32s(s.flush_subnormal(s.load_f32s(values)), values);
        }
        for (lane, &id) in group.iter().enumerate() {
            let verts = asset.neo_hookean_tets[id].vertices;
            for (k, &vi) in verts.iter().enumerate() {
                if weights[vi] > 0.0 {
                    let base = k * 3;
                    let next = Vec3::new(
                        coords[base][lane],
                        coords[base + 1][lane],
                        coords[base + 2][lane],
                    );
                    if recovered[lane] {
                        recovery[vi] += next - x[vi];
                    }
                    x[vi] = next;
                }
            }
        }
    }
}

struct SerialPass<'a> {
    asset: &'a SoftBodyAsset3d,
    x: &'a mut [Vec3],
    recovery: &'a mut [Vec3],
    weights: &'a [f32],
    hh: f32,
    lambda: &'a mut [[f64; 2]],
}

impl SimdDispatch for SerialPass<'_> {
    type Output = ();

    #[inline(always)]
    fn call<S: Simd>(self, s: S) {
        for ids in &self.asset.neo_hookean_colors {
            if ids.is_empty() {
                continue;
            }
            run_serial_color(
                s,
                ids,
                self.asset,
                self.x,
                self.recovery,
                self.weights,
                self.hh,
                self.lambda,
            );
        }
    }
}

struct SerialColor<'a> {
    ids: &'a [usize],
    asset: &'a SoftBodyAsset3d,
    x: &'a mut [Vec3],
    recovery: &'a mut [Vec3],
    weights: &'a [f32],
    hh: f32,
    lambda: &'a mut [[f64; 2]],
}

impl SimdDispatch for SerialColor<'_> {
    type Output = ();

    #[inline(always)]
    fn call<S: Simd>(self, s: S) {
        run_serial_color(
            s,
            self.ids,
            self.asset,
            self.x,
            self.recovery,
            self.weights,
            self.hh,
            self.lambda,
        );
    }
}

struct ParallelColor<'a> {
    ids: &'a [usize],
    worker: usize,
    workers: usize,
    asset: &'a SoftBodyAsset3d,
    x: &'a [Vec3],
    weights: &'a [f32],
    hh: f32,
    lambda: &'a [[f64; 2]],
    out: &'a [Output],
}

impl SimdDispatch for ParallelColor<'_> {
    type Output = ();

    #[inline(always)]
    fn call<S: Simd>(self, s: S) {
        // Each lane owns a whole tet. Keep the ill-conditioned Schur solve in
        // f64, then canonicalize all twelve f32 output streams in wide batches.
        for (batch, group) in self
            .ids
            .chunks(S::LANES)
            .enumerate()
            .skip(self.worker)
            .step_by(self.workers)
        {
            let base = batch * S::LANES;
            let mut coords = [[0.0; 8]; 12];
            for (lane, &id) in group.iter().enumerate() {
                let slot = base + lane;
                let tet = self.asset.neo_hookean_tets[id];
                let mut p = tet.vertices.map(|i| self.x[i]);
                let rest = tet.vertices.map(|i| self.asset.rest[i]);
                let w = tet.vertices.map(|i| self.weights[i]);
                let mut dual = self.lambda[id];
                let recovered = solve_neo_hookean_tet(&mut p, rest, w, tet, self.hh, &mut dual);
                self.out[slot].recovered.store(recovered as u32, Relaxed);
                for (dst, v) in self.out[slot].dual.iter().zip(dual) {
                    dst[0].store(v.to_bits() as u32, Relaxed);
                    dst[1].store((v.to_bits() >> 32) as u32, Relaxed);
                }
                for (k, pt) in p.into_iter().enumerate() {
                    coords[k * 3][lane] = pt.x;
                    coords[k * 3 + 1][lane] = pt.y;
                    coords[k * 3 + 2][lane] = pt.z;
                }
            }
            for (k, values) in coords.iter_mut().enumerate() {
                s.store_f32s(s.flush_subnormal(s.load_f32s(values)), values);
                for (lane, &value) in values[..group.len()].iter().enumerate() {
                    self.out[base + lane].pos[k].store(value.to_bits(), Relaxed);
                }
            }
        }
    }
}

impl Pass<'_> {
    pub(crate) fn run(self) {
        let max_workers = self.scheduler.worker_count().clamp(1, 16);
        if max_workers == 1 {
            dispatch_simd(
                self.level,
                SerialPass {
                    asset: self.asset,
                    x: self.x,
                    recovery: self.recovery,
                    weights: self.weights,
                    hh: self.hh,
                    lambda: self.lambda,
                },
            );
            return;
        }
        for ids in &self.asset.neo_hookean_colors {
            if ids.is_empty() {
                continue;
            }
            let workers = max_workers.min(ids.len().div_ceil(16));
            if workers == 1 {
                dispatch_simd(
                    self.level,
                    SerialColor {
                        ids,
                        asset: self.asset,
                        x: self.x,
                        recovery: self.recovery,
                        weights: self.weights,
                        hh: self.hh,
                        lambda: self.lambda,
                    },
                );
                continue;
            }
            let x: &[Vec3] = &*self.x;
            let lambda: &[[f64; 2]] = &*self.lambda;
            self.scheduler
                .scope_workers(TaskKind::SolverGang, workers, &|worker| {
                    let _fp = DeterministicFpGuard::enter();
                    dispatch_simd(
                        self.level,
                        ParallelColor {
                            ids,
                            worker,
                            workers,
                            asset: self.asset,
                            x,
                            weights: self.weights,
                            hh: self.hh,
                            lambda,
                            out: self.out,
                        },
                    );
                });
            for (&id, out) in ids.iter().zip(self.out) {
                for (v, src) in self.lambda[id].iter_mut().zip(out.dual.iter()) {
                    *v = f64::from_bits(
                        u64::from(src[0].load(Relaxed)) | (u64::from(src[1].load(Relaxed)) << 32),
                    );
                }
                let verts = self.asset.neo_hookean_tets[id].vertices;
                for (k, &vi) in verts.iter().enumerate() {
                    if self.weights[vi] > 0.0 {
                        let base = k * 3;
                        let next = Vec3::new(
                            f32::from_bits(out.pos[base].load(Relaxed)),
                            f32::from_bits(out.pos[base + 1].load(Relaxed)),
                            f32::from_bits(out.pos[base + 2].load(Relaxed)),
                        );
                        if out.recovered.load(Relaxed) != 0 {
                            self.recovery[vi] += next - self.x[vi];
                        }
                        self.x[vi] = next;
                    }
                }
            }
        }
    }
}
