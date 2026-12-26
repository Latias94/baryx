use crate::SoftBodyAsset3d;
use crate::state::is_bit_set;
use alloc::vec::Vec;
use baryx_3d::{DVec3, Quat, TaskScheduler, Vec3};
use baryx_core::scheduler::TaskKind;
use baryx_foundation::{
    fp_guard::DeterministicFpGuard,
    simd::{Simd, SimdDispatch, SimdLevel, dispatch_simd},
};
use core::sync::atomic::{AtomicU32, Ordering::Relaxed};

// Precomputed SIMD correction vector (`direction * dl`) plus scalar `dl` per independent row.
// Relaxed accesses are ordered by the scheduler's fork/join boundary; workers write disjoint slots.
#[derive(Default)]
pub(crate) struct Output {
    dl: AtomicU32,
    cx: AtomicU32,
    cy: AtomicU32,
    cz: AtomicU32,
}

pub(crate) fn scratch(a: &SoftBodyAsset3d) -> Vec<Output> {
    (0..a.colors[0].iter().map(Vec::len).max().unwrap_or(0))
        .map(|_| Output::default())
        .collect()
}

pub(crate) struct Pass<'a> {
    pub level: SimdLevel,
    pub asset: &'a SoftBodyAsset3d,
    pub torn_edges: &'a [u32],
    pub dyn_edges: Option<&'a [[u32; 2]]>,
    pub plastic_rest: Option<&'a [f32]>,
    pub rest_rot: Quat,
    pub split_parent: &'a [u32],
    pub x: &'a mut [Vec3],
    pub weights: &'a [f32],
    pub lambda: &'a mut [f32],
    pub hh: f32,
    pub out: &'a [Output],
    pub scheduler: &'a dyn TaskScheduler,
}

#[inline(always)]
fn edge_vertices(asset: &SoftBodyAsset3d, dyn_edges: Option<&[[u32; 2]]>, id: usize) -> [usize; 2] {
    if let Some(de) = dyn_edges {
        [de[id][0] as usize, de[id][1] as usize]
    } else {
        asset.distances[id].vertices
    }
}

#[inline(always)]
fn base_v(v: usize, base_n: usize, split_parent: &[u32]) -> usize {
    if v < base_n {
        v
    } else {
        split_parent[v - base_n] as usize
    }
}

#[cold]
#[inline(never)]
fn repair_overflow_lengths(
    asset: &SoftBodyAsset3d,
    dyn_edges: Option<&[[u32; 2]]>,
    x_slice: &[Vec3],
    group: &[usize],
    lengths: &mut [f32; 8],
) {
    for (lane, &id) in group.iter().enumerate() {
        if lengths[lane].is_infinite() {
            let [i, j] = edge_vertices(asset, dyn_edges, id);
            let d = DVec3::from(x_slice[j]) - DVec3::from(x_slice[i]);
            lengths[lane] = d.length() as f32;
        }
    }
}

#[cold]
#[inline(never)]
fn compute_coincident_fallbacks(
    asset: &SoftBodyAsset3d,
    dyn_edges: Option<&[[u32; 2]]>,
    split_parent: &[u32],
    rest_rot: Quat,
    group: &[usize],
    tiny_bits: u32,
) -> ([f32; 8], [f32; 8], [f32; 8]) {
    let mut fx = [0.0f32; 8];
    let mut fy = [0.0f32; 8];
    let mut fz = [0.0f32; 8];
    let base_n = asset.rest.len();
    for (lane, &id) in group.iter().enumerate() {
        if (tiny_bits & (1u32 << lane)) == 0 {
            continue;
        }
        let [i, j] = edge_vertices(asset, dyn_edges, id);
        let bi = base_v(i, base_n, split_parent);
        let bj = base_v(j, base_n, split_parent);
        let rest_vec = rest_rot.rotate(asset.rest[bj] - asset.rest[bi]);
        let rest_len = rest_vec.length();
        let fb = if rest_len > 1e-20 {
            rest_vec * (1.0 / rest_len)
        } else if (i ^ j) & 1 == 0 {
            Vec3::X
        } else {
            Vec3::Y
        };
        fx[lane] = fb.x;
        fy[lane] = fb.y;
        fz[lane] = fb.z;
    }
    (fx, fy, fz)
}

#[allow(clippy::too_many_arguments)]
#[inline(always)]
fn eval_group<S: Simd>(
    s: S,
    zero: S::F32s,
    one: S::F32s,
    den_eps: S::F32s,
    len_eps: S::F32s,
    max_f32: S::F32s,
    hh_v: S::F32s,
    asset: &SoftBodyAsset3d,
    torn_edges: &[u32],
    dyn_edges: Option<&[[u32; 2]]>,
    plastic_rest: Option<&[f32]>,
    rest_rot: Quat,
    split_parent: &[u32],
    x_slice: &[Vec3],
    weights: &[f32],
    lambda_slice: &[f32],
    group: &[usize],
) -> ([f32; 8], [f32; 8], [f32; 8], [f32; 8]) {
    let mut rx = [0.0f32; 8];
    let mut ry = [0.0f32; 8];
    let mut rz = [0.0f32; 8];
    let mut rest = [0.0f32; 8];
    let mut wsum = [0.0f32; 8];
    let mut comp = [0.0f32; 8];
    let mut old_l = [0.0f32; 8];

    for (lane, &id) in group.iter().enumerate() {
        // Zero-filled lanes fail the existing weight and geometry masks.
        if is_bit_set(torn_edges, id) {
            continue;
        }
        let e = asset.distances[id];
        let [i, j] = edge_vertices(asset, dyn_edges, id);
        let r = x_slice[j] - x_slice[i];
        rx[lane] = r.x;
        ry[lane] = r.y;
        rz[lane] = r.z;
        rest[lane] = plastic_rest.map_or(e.rest_length, |pr| pr[id]);
        wsum[lane] = weights[i] + weights[j];
        comp[lane] = e.compliance;
        old_l[lane] = lambda_slice[id];
    }

    let x = s.load_f32s(&rx);
    let y = s.load_f32s(&ry);
    let z = s.load_f32s(&rz);
    let rest_v = s.load_f32s(&rest);
    let w = s.load_f32s(&wsum);
    let c = s.load_f32s(&comp);
    let old = s.load_f32s(&old_l);

    let mut len = s.sqrt(s.add(s.add(s.mul(x, x), s.mul(y, y)), s.mul(z, z)));
    // A finite length can overflow when squared. Repair only affected lanes
    // before XPBD can produce a NaN correction and prevent strain sampling.
    if s.any_true(s.cmp_gt(len, max_f32)) {
        let mut lengths = [0.; 8];
        s.store_f32s(len, &mut lengths);
        repair_overflow_lengths(asset, dyn_edges, x_slice, group, &mut lengths);
        len = s.load_f32s(&lengths);
    }
    let den = s.add(s.mul(w, hh_v), c);
    // Guard `den > 1e-30` directly so tiny `dt` / heavy particles never trigger `0/0 = NaN`.
    let mask = s.mask_and(
        s.active_lanes_mask(group.len()),
        s.mask_and(
            s.cmp_gt(w, zero),
            s.mask_and(s.cmp_gt(den, den_eps), s.cmp_ge(len, zero)),
        ),
    );
    let num = s.sub(s.mul(s.sub(rest_v, len), hh_v), s.mul(c, old));
    let dl = s.select(mask, s.div(num, s.select(mask, den, one)), zero);

    let has_dir = s.cmp_gt(len, len_eps);
    let inv_len = s.div(one, s.select(has_dir, len, one));
    let tiny_mask = s.mask_andnot(has_dir, mask);
    let (dx, dy, dz) = if s.any_true(tiny_mask) {
        let (fx, fy, fz) = compute_coincident_fallbacks(
            asset,
            dyn_edges,
            split_parent,
            rest_rot,
            group,
            s.bitmask(tiny_mask),
        );
        (
            s.select(has_dir, s.mul(x, inv_len), s.load_f32s(&fx)),
            s.select(has_dir, s.mul(y, inv_len), s.load_f32s(&fy)),
            s.select(has_dir, s.mul(z, inv_len), s.load_f32s(&fz)),
        )
    } else {
        (
            s.select(has_dir, s.mul(x, inv_len), zero),
            s.select(has_dir, s.mul(y, inv_len), zero),
            s.select(has_dir, s.mul(z, inv_len), zero),
        )
    };

    let cx = s.mul(dx, dl);
    let cy = s.mul(dy, dl);
    let cz = s.mul(dz, dl);

    let mut dl_buf = [0.0f32; 8];
    let mut cx_buf = [0.0f32; 8];
    let mut cy_buf = [0.0f32; 8];
    let mut cz_buf = [0.0f32; 8];
    s.store_f32s(dl, &mut dl_buf);
    s.store_f32s(cx, &mut cx_buf);
    s.store_f32s(cy, &mut cy_buf);
    s.store_f32s(cz, &mut cz_buf);
    (dl_buf, cx_buf, cy_buf, cz_buf)
}

#[allow(clippy::too_many_arguments)]
#[inline(always)]
fn run_serial_color<S: Simd>(
    s: S,
    zero: S::F32s,
    one: S::F32s,
    den_eps: S::F32s,
    len_eps: S::F32s,
    max_f32: S::F32s,
    hh_v: S::F32s,
    ids: &[usize],
    asset: &SoftBodyAsset3d,
    torn_edges: &[u32],
    dyn_edges: Option<&[[u32; 2]]>,
    plastic_rest: Option<&[f32]>,
    rest_rot: Quat,
    split_parent: &[u32],
    x: &mut [Vec3],
    weights: &[f32],
    lambda: &mut [f32],
) {
    for group in ids.chunks(S::LANES) {
        let (dl_buf, cx_buf, cy_buf, cz_buf) = eval_group(
            s,
            zero,
            one,
            den_eps,
            len_eps,
            max_f32,
            hh_v,
            asset,
            torn_edges,
            dyn_edges,
            plastic_rest,
            rest_rot,
            split_parent,
            x,
            weights,
            lambda,
            group,
        );
        for (lane, &id) in group.iter().enumerate() {
            if is_bit_set(torn_edges, id) {
                continue;
            }
            let [i, j] = edge_vertices(asset, dyn_edges, id);
            let corr = Vec3::new(cx_buf[lane], cy_buf[lane], cz_buf[lane]);
            lambda[id] += dl_buf[lane];
            x[i] -= corr * weights[i];
            x[j] += corr * weights[j];
        }
    }
}

struct SerialPass<'a> {
    asset: &'a SoftBodyAsset3d,
    torn_edges: &'a [u32],
    dyn_edges: Option<&'a [[u32; 2]]>,
    plastic_rest: Option<&'a [f32]>,
    rest_rot: Quat,
    split_parent: &'a [u32],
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
        let den_eps = s.splat_f32(1e-30);
        let len_eps = s.splat_f32(1e-20);
        let max_f32 = s.splat_f32(f32::MAX);
        let hh_v = s.splat_f32(self.hh);
        for ids in &self.asset.colors[0] {
            if ids.is_empty() {
                continue;
            }
            run_serial_color(
                s,
                zero,
                one,
                den_eps,
                len_eps,
                max_f32,
                hh_v,
                ids,
                self.asset,
                self.torn_edges,
                self.dyn_edges,
                self.plastic_rest,
                self.rest_rot,
                self.split_parent,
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
    torn_edges: &'a [u32],
    dyn_edges: Option<&'a [[u32; 2]]>,
    plastic_rest: Option<&'a [f32]>,
    rest_rot: Quat,
    split_parent: &'a [u32],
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
        let den_eps = s.splat_f32(1e-30);
        let len_eps = s.splat_f32(1e-20);
        let max_f32 = s.splat_f32(f32::MAX);
        let hh_v = s.splat_f32(self.hh);
        run_serial_color(
            s,
            zero,
            one,
            den_eps,
            len_eps,
            max_f32,
            hh_v,
            self.ids,
            self.asset,
            self.torn_edges,
            self.dyn_edges,
            self.plastic_rest,
            self.rest_rot,
            self.split_parent,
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
    torn_edges: &'a [u32],
    dyn_edges: Option<&'a [[u32; 2]]>,
    plastic_rest: Option<&'a [f32]>,
    rest_rot: Quat,
    split_parent: &'a [u32],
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
        let den_eps = s.splat_f32(1e-30);
        let len_eps = s.splat_f32(1e-20);
        let max_f32 = s.splat_f32(f32::MAX);
        let hh_v = s.splat_f32(self.hh);
        for (batch, group) in self
            .ids
            .chunks(S::LANES)
            .enumerate()
            .skip(self.worker)
            .step_by(self.workers)
        {
            let (dl_buf, cx_buf, cy_buf, cz_buf) = eval_group(
                s,
                zero,
                one,
                den_eps,
                len_eps,
                max_f32,
                hh_v,
                self.asset,
                self.torn_edges,
                self.dyn_edges,
                self.plastic_rest,
                self.rest_rot,
                self.split_parent,
                self.x,
                self.weights,
                self.lambda,
                group,
            );
            for lane in 0..group.len() {
                let out = &self.out[batch * S::LANES + lane];
                out.dl.store(dl_buf[lane].to_bits(), Relaxed);
                out.cx.store(cx_buf[lane].to_bits(), Relaxed);
                out.cy.store(cy_buf[lane].to_bits(), Relaxed);
                out.cz.store(cz_buf[lane].to_bits(), Relaxed);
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
                    torn_edges: self.torn_edges,
                    dyn_edges: self.dyn_edges,
                    plastic_rest: self.plastic_rest,
                    rest_rot: self.rest_rot,
                    split_parent: self.split_parent,
                    x: self.x,
                    weights: self.weights,
                    lambda: self.lambda,
                    hh: self.hh,
                },
            );
            return;
        }
        for ids in &self.asset.colors[0] {
            if ids.is_empty() {
                continue;
            }
            let workers = max_workers.min(ids.len().div_ceil(32));
            if workers == 1 {
                dispatch_simd(
                    self.level,
                    SerialColor {
                        ids,
                        asset: self.asset,
                        torn_edges: self.torn_edges,
                        dyn_edges: self.dyn_edges,
                        plastic_rest: self.plastic_rest,
                        rest_rot: self.rest_rot,
                        split_parent: self.split_parent,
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
                            torn_edges: self.torn_edges,
                            dyn_edges: self.dyn_edges,
                            plastic_rest: self.plastic_rest,
                            rest_rot: self.rest_rot,
                            split_parent: self.split_parent,
                            x,
                            weights: self.weights,
                            lambda,
                            hh: self.hh,
                            out: self.out,
                        },
                    );
                });
            for (&id, out) in ids.iter().zip(self.out) {
                if is_bit_set(self.torn_edges, id) {
                    continue;
                }
                let [i, j] = edge_vertices(self.asset, self.dyn_edges, id);
                let dl = f32::from_bits(out.dl.load(Relaxed));
                let corr = Vec3::new(
                    f32::from_bits(out.cx.load(Relaxed)),
                    f32::from_bits(out.cy.load(Relaxed)),
                    f32::from_bits(out.cz.load(Relaxed)),
                );
                self.lambda[id] += dl;
                self.x[i] -= corr * self.weights[i];
                self.x[j] += corr * self.weights[j];
            }
        }
    }
}

/// Deterministic serial XPBD pass for crack-seam duplicate edges created by `TearMode::VertexSplit`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn solve_extra_edges(
    rest: &[Vec3],
    rest_rot: Quat,
    split_parent: &[u32],
    base_edges: usize,
    active_edges: usize,
    dyn_edges: &[[u32; 2]],
    dyn_rest: &[f32],
    dyn_comp: &[f32],
    extra_torn: &[u32],
    x: &mut [Vec3],
    weights: &[f32],
    lambda: &mut [f32],
    hh: f32,
) {
    for id in base_edges..active_edges {
        if is_bit_set(extra_torn, id - base_edges) {
            continue;
        }
        let [i, j] = [dyn_edges[id][0] as usize, dyn_edges[id][1] as usize];
        let w = weights[i] + weights[j];
        if w <= 0.0 {
            continue;
        }
        let r = x[j] - x[i];
        let len = r.length();
        let c = dyn_comp[id];
        let den = w * hh + c;
        if den <= 1e-30 || !len.is_finite() {
            continue;
        }
        let num = (dyn_rest[id] - len) * hh - c * lambda[id];
        let dl = num / den;
        let dir = if len > 1e-20 {
            r * (1.0 / len)
        } else {
            let [bi, bj] = [i, j].map(|v| base_v(v, rest.len(), split_parent));
            let dir = rest_rot.rotate(rest[bj] - rest[bi]).normalize_or_zero();
            if dir == Vec3::ZERO {
                rest_rot.rotate(Vec3::X)
            } else {
                dir
            }
        };
        let corr = dir * dl;
        lambda[id] += dl;
        x[i] -= corr * weights[i];
        x[j] += corr * weights[j];
    }
}
