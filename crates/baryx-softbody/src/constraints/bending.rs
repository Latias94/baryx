use crate::state::is_bit_set;
use crate::{Result, SoftBodyAsset3d, finite, require};
use alloc::vec::Vec;
use baryx_3d::{TaskScheduler, Vec3};
use baryx_core::scheduler::TaskKind;
use baryx_foundation::{
    fp_guard::DeterministicFpGuard,
    math::{atan2, atan2_simd, canonicalize_zero_f32},
    simd::{Simd, SimdDispatch, SimdLevel, dispatch_simd},
};
use core::f32::consts::{PI, TAU};
use core::sync::atomic::{AtomicU32, Ordering::Relaxed};

/// Computes the signed dihedral angle in `[-PI, PI]` for `[x0, x1, x2, x3]`
/// where `(x0, x1)` is the shared edge and `x2`, `x3` are the two opposite vertices.
///
/// Uses `atan2(((n2 x n1) . e) / |e|, n1 . n2)` so flat (`0`), `±PI/2`, and 180° folded (`+PI`)
/// configurations preserve full `f32` precision with zero `acos` cliff.
pub(crate) fn rest_angle([x0, x1, x2, x3]: [Vec3; 4]) -> Result<f32> {
    let e = x1 - x0;
    let e_len = e.length();
    require(e_len >= 1e-6)?;
    let n1 = (x2 - x0).cross(x2 - x1);
    let n2 = (x3 - x1).cross(x3 - x0);
    let n1_sq = n1.length_squared();
    let n2_sq = n2.length_squared();
    require(n1_sq >= 1e-20 && n2_sq >= 1e-20)?;
    let y = canonicalize_zero_f32(n2.cross(n1).dot(e) / e_len);
    let x = n1.dot(n2);
    let angle = atan2(y, x);
    finite(angle.is_finite())?;
    Ok(angle)
}

#[derive(Default)]
pub(crate) struct Output {
    dl: AtomicU32,
    dx: [AtomicU32; 12],
}

pub(crate) fn scratch(a: &SoftBodyAsset3d) -> Vec<Output> {
    (0..a.colors[1].iter().map(Vec::len).max().unwrap_or(0))
        .map(|_| Output::default())
        .collect()
}

pub(crate) struct Pass<'a> {
    pub level: SimdLevel,
    pub asset: &'a SoftBodyAsset3d,
    pub torn_bends: &'a [u32],
    pub dyn_bends: Option<&'a [[u32; 4]]>,
    pub plastic_rest: Option<&'a [f32]>,
    pub x: &'a mut [Vec3],
    pub weights: &'a [f32],
    pub lambda: &'a mut [f32],
    pub hh: f32,
    pub out: &'a [Output],
    pub scheduler: &'a dyn TaskScheduler,
}

#[inline(always)]
fn bend_vertices(asset: &SoftBodyAsset3d, dyn_bends: Option<&[[u32; 4]]>, id: usize) -> [usize; 4] {
    if let Some(db) = dyn_bends {
        db[id].map(|v| v as usize)
    } else {
        asset.bends[id].vertices
    }
}

#[inline(always)]
fn dot3<S: Simd>(
    s: S,
    ax: S::F32s,
    ay: S::F32s,
    az: S::F32s,
    bx: S::F32s,
    by: S::F32s,
    bz: S::F32s,
) -> S::F32s {
    s.add(s.add(s.mul(ax, bx), s.mul(ay, by)), s.mul(az, bz))
}

#[inline(always)]
fn cross3<S: Simd>(
    s: S,
    ax: S::F32s,
    ay: S::F32s,
    az: S::F32s,
    bx: S::F32s,
    by: S::F32s,
    bz: S::F32s,
) -> (S::F32s, S::F32s, S::F32s) {
    (
        s.sub(s.mul(ay, bz), s.mul(az, by)),
        s.sub(s.mul(az, bx), s.mul(ax, bz)),
        s.sub(s.mul(ax, by), s.mul(ay, bx)),
    )
}

#[allow(clippy::too_many_arguments)]
#[inline(always)]
fn eval_group<S: Simd>(
    s: S,
    zero: S::F32s,
    one: S::F32s,
    e_eps: S::F32s,
    n_eps: S::F32s,
    den_eps: S::F32s,
    pi_v: S::F32s,
    neg_pi_v: S::F32s,
    tau_v: S::F32s,
    hh_v: S::F32s,
    asset: &SoftBodyAsset3d,
    torn_bends: &[u32],
    dyn_bends: Option<&[[u32; 4]]>,
    plastic_rest: Option<&[f32]>,
    x_slice: &[Vec3],
    weights: &[f32],
    lambda_slice: &[f32],
    group: &[usize],
) -> ([f32; 8], [[f32; 8]; 12]) {
    let mut p = [[[0.0f32; 8]; 3]; 4];
    let mut w_arr = [[0.0f32; 8]; 4];
    let mut rest_a = [0.0f32; 8];
    let mut comp = [0.0f32; 8];
    let mut old_l = [0.0f32; 8];

    for (lane, &id) in group.iter().enumerate() {
        // Zero-filled lanes fail the existing weight and geometry masks.
        if is_bit_set(torn_bends, id) {
            continue;
        }
        let b = asset.bends[id];
        let verts = bend_vertices(asset, dyn_bends, id);
        for (k, &vi) in verts.iter().enumerate() {
            let pt = x_slice[vi];
            p[k][0][lane] = pt.x;
            p[k][1][lane] = pt.y;
            p[k][2][lane] = pt.z;
            w_arr[k][lane] = weights[vi];
        }
        rest_a[lane] = plastic_rest.map_or(b.rest_angle, |pr| pr[id]);
        comp[lane] = b.compliance;
        old_l[lane] = lambda_slice[id];
    }

    let x0x = s.load_f32s(&p[0][0]);
    let x0y = s.load_f32s(&p[0][1]);
    let x0z = s.load_f32s(&p[0][2]);
    let x1x = s.load_f32s(&p[1][0]);
    let x1y = s.load_f32s(&p[1][1]);
    let x1z = s.load_f32s(&p[1][2]);
    let x2x = s.load_f32s(&p[2][0]);
    let x2y = s.load_f32s(&p[2][1]);
    let x2z = s.load_f32s(&p[2][2]);
    let x3x = s.load_f32s(&p[3][0]);
    let x3y = s.load_f32s(&p[3][1]);
    let x3z = s.load_f32s(&p[3][2]);

    // Shared edge e = x1 - x0
    let ex = s.sub(x1x, x0x);
    let ey = s.sub(x1y, x0y);
    let ez = s.sub(x1z, x0z);
    let e_len = s.sqrt(dot3(s, ex, ey, ez, ex, ey, ez));

    let x20x = s.sub(x2x, x0x);
    let x20y = s.sub(x2y, x0y);
    let x20z = s.sub(x2z, x0z);
    let x12x = s.sub(x2x, x1x);
    let x12y = s.sub(x2y, x1y);
    let x12z = s.sub(x2z, x1z);

    let x30x = s.sub(x3x, x0x);
    let x30y = s.sub(x3y, x0y);
    let x30z = s.sub(x3z, x0z);
    let x13x = s.sub(x3x, x1x);
    let x13y = s.sub(x3y, x1y);
    let x13z = s.sub(x3z, x1z);

    // n1 = (x2 - x0) x (x2 - x1), n2 = (x3 - x1) x (x3 - x0)
    let (n1x, n1y, n1z) = cross3(s, x20x, x20y, x20z, x12x, x12y, x12z);
    let (n2x, n2y, n2z) = cross3(s, x13x, x13y, x13z, x30x, x30y, x30z);
    let n1_sq = dot3(s, n1x, n1y, n1z, n1x, n1y, n1z);
    let n2_sq = dot3(s, n2x, n2y, n2z, n2x, n2y, n2z);

    let geom_ok = s.mask_and(
        s.active_lanes_mask(group.len()),
        s.mask_and(
            s.cmp_ge(e_len, e_eps),
            s.mask_and(s.cmp_ge(n1_sq, n_eps), s.cmp_ge(n2_sq, n_eps)),
        ),
    );

    let safe_e = s.select(geom_ok, e_len, one);
    let safe_n1 = s.select(geom_ok, n1_sq, one);
    let safe_n2 = s.select(geom_ok, n2_sq, one);

    // Signed dihedral angle via atan2(((n2 x n1) . e) / |e|, n1 . n2)
    let (cx, cy, cz) = cross3(s, n2x, n2y, n2z, n1x, n1y, n1z);
    let sin_term = s.canonicalize_zero(s.div(dot3(s, cx, cy, cz, ex, ey, ez), safe_e));
    let cos_term = dot3(s, n1x, n1y, n1z, n2x, n2y, n2z);
    let angle = atan2_simd(s, sin_term, cos_term);

    // Wrap residual c = angle - rest_angle into [-PI, PI]
    let mut c = s.sub(angle, s.load_f32s(&rest_a));
    c = s.select(s.cmp_gt(c, pi_v), s.sub(c, tau_v), c);
    c = s.select(s.cmp_lt(c, neg_pi_v), s.add(c, tau_v), c);

    // Bridson/Muller orthogonal dihedral gradients:
    // n1 /= |n1|^2, n2 /= |n2|^2
    let inv_n1 = s.div(one, safe_n1);
    let inv_n2 = s.div(one, safe_n2);
    let u1x = s.mul(n1x, inv_n1);
    let u1y = s.mul(n1y, inv_n1);
    let u1z = s.mul(n1z, inv_n1);
    let u2x = s.mul(n2x, inv_n2);
    let u2y = s.mul(n2y, inv_n2);
    let u2z = s.mul(n2z, inv_n2);

    let inv_e = s.div(one, safe_e);
    let k1 = dot3(s, x12x, x12y, x12z, ex, ey, ez);
    let k2 = dot3(s, x13x, x13y, x13z, ex, ey, ez);

    let d0x = s.mul(s.add(s.mul(k1, u1x), s.mul(k2, u2x)), inv_e);
    let d0y = s.mul(s.add(s.mul(k1, u1y), s.mul(k2, u2y)), inv_e);
    let d0z = s.mul(s.add(s.mul(k1, u1z), s.mul(k2, u2z)), inv_e);

    let d2x = s.mul(safe_e, u1x);
    let d2y = s.mul(safe_e, u1y);
    let d2z = s.mul(safe_e, u1z);

    let d3x = s.mul(safe_e, u2x);
    let d3y = s.mul(safe_e, u2y);
    let d3z = s.mul(safe_e, u2z);

    // Sum of gradients is zero: d1 = -(d0 + d2 + d3)
    let d1x = s.neg(s.add(s.add(d0x, d2x), d3x));
    let d1y = s.neg(s.add(s.add(d0y, d2y), d3y));
    let d1z = s.neg(s.add(s.add(d0z, d2z), d3z));

    let w0 = s.load_f32s(&w_arr[0]);
    let w1 = s.load_f32s(&w_arr[1]);
    let w2 = s.load_f32s(&w_arr[2]);
    let w3 = s.load_f32s(&w_arr[3]);

    let g0 = dot3(s, d0x, d0y, d0z, d0x, d0y, d0z);
    let g1 = dot3(s, d1x, d1y, d1z, d1x, d1y, d1z);
    let g2 = dot3(s, d2x, d2y, d2z, d2x, d2y, d2z);
    let g3 = dot3(s, d3x, d3y, d3z, d3x, d3y, d3z);

    let sum = s.add(
        s.add(s.mul(w0, g0), s.mul(w1, g1)),
        s.add(s.mul(w2, g2), s.mul(w3, g3)),
    );
    let compliance = s.load_f32s(&comp);
    let old = s.load_f32s(&old_l);
    let den = s.add(s.mul(sum, hh_v), compliance);
    let valid = s.mask_and(
        geom_ok,
        s.mask_and(s.cmp_gt(sum, zero), s.cmp_gt(den, den_eps)),
    );

    let num = s.sub(s.mul(s.neg(c), hh_v), s.mul(compliance, old));
    let dl = s.select(valid, s.div(num, s.select(valid, den, one)), zero);

    let s0 = s.mul(dl, w0);
    let s1 = s.mul(dl, w1);
    let s2 = s.mul(dl, w2);
    let s3 = s.mul(dl, w3);

    let corr = [
        s.mul(d0x, s0),
        s.mul(d0y, s0),
        s.mul(d0z, s0),
        s.mul(d1x, s1),
        s.mul(d1y, s1),
        s.mul(d1z, s1),
        s.mul(d2x, s2),
        s.mul(d2y, s2),
        s.mul(d2z, s2),
        s.mul(d3x, s3),
        s.mul(d3y, s3),
        s.mul(d3z, s3),
    ];

    let mut dl_buf = [0.0f32; 8];
    let mut c_buf = [[0.0f32; 8]; 12];
    s.store_f32s(dl, &mut dl_buf);
    for (k, v) in corr.into_iter().enumerate() {
        s.store_f32s(v, &mut c_buf[k]);
    }
    (dl_buf, c_buf)
}

#[allow(clippy::too_many_arguments)]
#[inline(always)]
fn run_serial_color<S: Simd>(
    s: S,
    zero: S::F32s,
    one: S::F32s,
    e_eps: S::F32s,
    n_eps: S::F32s,
    den_eps: S::F32s,
    pi_v: S::F32s,
    neg_pi_v: S::F32s,
    tau_v: S::F32s,
    hh_v: S::F32s,
    ids: &[usize],
    asset: &SoftBodyAsset3d,
    torn_bends: &[u32],
    dyn_bends: Option<&[[u32; 4]]>,
    plastic_rest: Option<&[f32]>,
    x: &mut [Vec3],
    weights: &[f32],
    lambda: &mut [f32],
) {
    for group in ids.chunks(S::LANES) {
        let (dl_buf, c_buf) = eval_group(
            s,
            zero,
            one,
            e_eps,
            n_eps,
            den_eps,
            pi_v,
            neg_pi_v,
            tau_v,
            hh_v,
            asset,
            torn_bends,
            dyn_bends,
            plastic_rest,
            x,
            weights,
            lambda,
            group,
        );
        for (lane, &id) in group.iter().enumerate() {
            if is_bit_set(torn_bends, id) {
                continue;
            }
            let verts = bend_vertices(asset, dyn_bends, id);
            lambda[id] += dl_buf[lane];
            for (k, &vi) in verts.iter().enumerate() {
                let base = k * 3;
                x[vi] += Vec3::new(
                    c_buf[base][lane],
                    c_buf[base + 1][lane],
                    c_buf[base + 2][lane],
                );
            }
        }
    }
}

struct SerialPass<'a> {
    asset: &'a SoftBodyAsset3d,
    torn_bends: &'a [u32],
    dyn_bends: Option<&'a [[u32; 4]]>,
    plastic_rest: Option<&'a [f32]>,
    x: &'a mut [Vec3],
    weights: &'a [f32],
    lambda: &'a mut [f32],
    hh: f32,
}

impl SimdDispatch for SerialPass<'_> {
    type Output = ();

    #[inline(always)]
    fn call<S: Simd>(self, s: S) {
        let zero = s.splat_f32(0.0);
        let one = s.splat_f32(1.0);
        let e_eps = s.splat_f32(1e-6);
        let n_eps = s.splat_f32(1e-20);
        let den_eps = s.splat_f32(1e-30);
        let pi_v = s.splat_f32(PI);
        let neg_pi_v = s.splat_f32(-PI);
        let tau_v = s.splat_f32(TAU);
        let hh_v = s.splat_f32(self.hh);
        for ids in &self.asset.colors[1] {
            if ids.is_empty() {
                continue;
            }
            run_serial_color(
                s,
                zero,
                one,
                e_eps,
                n_eps,
                den_eps,
                pi_v,
                neg_pi_v,
                tau_v,
                hh_v,
                ids,
                self.asset,
                self.torn_bends,
                self.dyn_bends,
                self.plastic_rest,
                self.x,
                self.weights,
                self.lambda,
            );
        }
    }
}

struct SerialColor<'a> {
    ids: &'a [usize],
    asset: &'a SoftBodyAsset3d,
    torn_bends: &'a [u32],
    dyn_bends: Option<&'a [[u32; 4]]>,
    plastic_rest: Option<&'a [f32]>,
    x: &'a mut [Vec3],
    weights: &'a [f32],
    lambda: &'a mut [f32],
    hh: f32,
}

impl SimdDispatch for SerialColor<'_> {
    type Output = ();

    #[inline(always)]
    fn call<S: Simd>(self, s: S) {
        let zero = s.splat_f32(0.0);
        let one = s.splat_f32(1.0);
        let e_eps = s.splat_f32(1e-6);
        let n_eps = s.splat_f32(1e-20);
        let den_eps = s.splat_f32(1e-30);
        let pi_v = s.splat_f32(PI);
        let neg_pi_v = s.splat_f32(-PI);
        let tau_v = s.splat_f32(TAU);
        let hh_v = s.splat_f32(self.hh);
        run_serial_color(
            s,
            zero,
            one,
            e_eps,
            n_eps,
            den_eps,
            pi_v,
            neg_pi_v,
            tau_v,
            hh_v,
            self.ids,
            self.asset,
            self.torn_bends,
            self.dyn_bends,
            self.plastic_rest,
            self.x,
            self.weights,
            self.lambda,
        );
    }
}

struct ParallelColor<'a> {
    ids: &'a [usize],
    worker: usize,
    workers: usize,
    asset: &'a SoftBodyAsset3d,
    torn_bends: &'a [u32],
    dyn_bends: Option<&'a [[u32; 4]]>,
    plastic_rest: Option<&'a [f32]>,
    x: &'a [Vec3],
    weights: &'a [f32],
    lambda: &'a [f32],
    hh: f32,
    out: &'a [Output],
}

impl SimdDispatch for ParallelColor<'_> {
    type Output = ();

    #[inline(always)]
    fn call<S: Simd>(self, s: S) {
        let zero = s.splat_f32(0.0);
        let one = s.splat_f32(1.0);
        let e_eps = s.splat_f32(1e-6);
        let n_eps = s.splat_f32(1e-20);
        let den_eps = s.splat_f32(1e-30);
        let pi_v = s.splat_f32(PI);
        let neg_pi_v = s.splat_f32(-PI);
        let tau_v = s.splat_f32(TAU);
        let hh_v = s.splat_f32(self.hh);
        for (batch, group) in self
            .ids
            .chunks(S::LANES)
            .enumerate()
            .skip(self.worker)
            .step_by(self.workers)
        {
            let (dl_buf, c_buf) = eval_group(
                s,
                zero,
                one,
                e_eps,
                n_eps,
                den_eps,
                pi_v,
                neg_pi_v,
                tau_v,
                hh_v,
                self.asset,
                self.torn_bends,
                self.dyn_bends,
                self.plastic_rest,
                self.x,
                self.weights,
                self.lambda,
                group,
            );
            for lane in 0..group.len() {
                let out = &self.out[batch * S::LANES + lane];
                out.dl.store(dl_buf[lane].to_bits(), Relaxed);
                for k in 0..12 {
                    out.dx[k].store(c_buf[k][lane].to_bits(), Relaxed);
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
                    torn_bends: self.torn_bends,
                    dyn_bends: self.dyn_bends,
                    plastic_rest: self.plastic_rest,
                    x: self.x,
                    weights: self.weights,
                    lambda: self.lambda,
                    hh: self.hh,
                },
            );
            return;
        }
        for ids in &self.asset.colors[1] {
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
                        torn_bends: self.torn_bends,
                        dyn_bends: self.dyn_bends,
                        plastic_rest: self.plastic_rest,
                        x: self.x,
                        weights: self.weights,
                        lambda: self.lambda,
                        hh: self.hh,
                    },
                );
                continue;
            }
            let x: &[Vec3] = &*self.x;
            let lambda: &[f32] = &*self.lambda;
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
                            torn_bends: self.torn_bends,
                            dyn_bends: self.dyn_bends,
                            plastic_rest: self.plastic_rest,
                            x,
                            weights: self.weights,
                            lambda,
                            hh: self.hh,
                            out: self.out,
                        },
                    );
                });
            for (&id, out) in ids.iter().zip(self.out) {
                if is_bit_set(self.torn_bends, id) {
                    continue;
                }
                let verts = bend_vertices(self.asset, self.dyn_bends, id);
                self.lambda[id] += f32::from_bits(out.dl.load(Relaxed));
                for (k, &vi) in verts.iter().enumerate() {
                    let base = k * 3;
                    self.x[vi] += Vec3::new(
                        f32::from_bits(out.dx[base].load(Relaxed)),
                        f32::from_bits(out.dx[base + 1].load(Relaxed)),
                        f32::from_bits(out.dx[base + 2].load(Relaxed)),
                    );
                }
            }
        }
    }
}
