use crate::SoftBodyAsset3d;
use crate::state::is_bit_set;
use alloc::vec::Vec;
use baryx_3d::{DVec3, Quat, TaskScheduler, Vec3};
use baryx_core::scheduler::TaskKind;
use baryx_foundation::{
    fp_guard::DeterministicFpGuard,
    simd::{Simd, SimdDispatch},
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

#[inline]
fn edge_vertices(asset: &SoftBodyAsset3d, dyn_edges: Option<&[[u32; 2]]>, id: usize) -> [usize; 2] {
    if let Some(de) = dyn_edges {
        [de[id][0] as usize, de[id][1] as usize]
    } else {
        asset.distances[id].vertices
    }
}

#[inline]
fn base_v(v: usize, base_n: usize, split_parent: &[u32]) -> usize {
    if v < base_n {
        v
    } else {
        split_parent[v - base_n] as usize
    }
}

impl SimdDispatch for Pass<'_> {
    type Output = ();
    fn call<S: Simd>(self, s: S) {
        for ids in &self.asset.colors[0] {
            if ids.is_empty() {
                continue;
            }
            let workers = self
                .scheduler
                .worker_count()
                .clamp(1, 16)
                .min(ids.len().div_ceil(32));
            let run = |worker: usize| {
                let _fp = DeterministicFpGuard::enter();
                let zero = s.splat_f32(0.0);
                let one = s.splat_f32(1.0);
                let den_eps = s.splat_f32(1e-30);
                let len_eps = s.splat_f32(1e-20);
                let hh_v = s.splat_f32(self.hh);
                for (batch, group) in ids
                    .chunks(S::LANES)
                    .enumerate()
                    .skip(worker)
                    .step_by(workers)
                {
                    let mut rx = [0.0f32; 8];
                    let mut ry = [0.0f32; 8];
                    let mut rz = [0.0f32; 8];
                    let mut fx = [0.0f32; 8];
                    let mut fy = [0.0f32; 8];
                    let mut fz = [0.0f32; 8];
                    let mut rest = [0.0f32; 8];
                    let mut wsum = [0.0f32; 8];
                    let mut comp = [0.0f32; 8];
                    let mut old_l = [0.0f32; 8];

                    for (lane, &id) in group.iter().enumerate() {
                        // Zero-filled lanes fail the existing weight and geometry masks.
                        if is_bit_set(self.torn_edges, id) {
                            continue;
                        }
                        let e = self.asset.distances[id];
                        let [i, j] = edge_vertices(self.asset, self.dyn_edges, id);
                        let r = self.x[j] - self.x[i];
                        rx[lane] = r.x;
                        ry[lane] = r.y;
                        rz[lane] = r.z;
                        // Fallback direction for coincident particles, precomputed in rest space.
                        let base_n = self.asset.rest.len();
                        let bi = base_v(i, base_n, self.split_parent);
                        let bj = base_v(j, base_n, self.split_parent);
                        let rest_vec = self
                            .rest_rot
                            .rotate(self.asset.rest[bj] - self.asset.rest[bi]);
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
                        rest[lane] = self.plastic_rest.map_or(e.rest_length, |pr| pr[id]);
                        wsum[lane] = self.weights[i] + self.weights[j];
                        comp[lane] = e.compliance;
                        old_l[lane] = self.lambda[id];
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
                    if s.any_true(s.cmp_gt(len, s.splat_f32(f32::MAX))) {
                        let mut lengths = [0.; 8];
                        s.store_f32s(len, &mut lengths);
                        for (lane, &id) in group.iter().enumerate() {
                            if lengths[lane].is_infinite() {
                                let [i, j] = edge_vertices(self.asset, self.dyn_edges, id);
                                let d = DVec3::from(self.x[j]) - DVec3::from(self.x[i]);
                                lengths[lane] = d.length() as f32;
                            }
                        }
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
                    let dx = s.select(has_dir, s.mul(x, inv_len), s.load_f32s(&fx));
                    let dy = s.select(has_dir, s.mul(y, inv_len), s.load_f32s(&fy));
                    let dz = s.select(has_dir, s.mul(z, inv_len), s.load_f32s(&fz));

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

                    for lane in 0..group.len() {
                        let out = &self.out[batch * S::LANES + lane];
                        out.dl.store(dl_buf[lane].to_bits(), Relaxed);
                        out.cx.store(cx_buf[lane].to_bits(), Relaxed);
                        out.cy.store(cy_buf[lane].to_bits(), Relaxed);
                        out.cz.store(cz_buf[lane].to_bits(), Relaxed);
                    }
                }
            };
            if workers > 1 {
                self.scheduler
                    .scope_workers(TaskKind::SolverGang, workers, &run);
            } else {
                run(0);
            }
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
