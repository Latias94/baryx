use crate::SoftBodyAsset3d;
use alloc::vec::Vec;
use baryx_3d::{TaskScheduler, Vec3};
use baryx_core::scheduler::TaskKind;
use baryx_foundation::{
    fp_guard::DeterministicFpGuard,
    simd::{Simd, SimdDispatch},
};
use core::sync::atomic::{AtomicU32, Ordering::Relaxed};

// Two scratch scalars per independent row. Relaxed accesses are ordered by
// the scheduler's fork/join boundary. No aliased particle writes on workers.
#[derive(Default)]
pub(crate) struct Output {
    dl: AtomicU32,
    scale: AtomicU32,
}

pub(crate) fn scratch(a: &SoftBodyAsset3d) -> Vec<Output> {
    (0..a.colors[0].iter().map(Vec::len).max().unwrap_or(0))
        .map(|_| Output::default())
        .collect()
}

pub(crate) struct Pass<'a> {
    pub asset: &'a SoftBodyAsset3d,
    pub x: &'a mut [Vec3],
    pub weights: &'a [f32],
    pub lambda: &'a mut [f32],
    pub hh: f32,
    pub out: &'a [Output],
    pub scheduler: &'a dyn TaskScheduler,
}

impl SimdDispatch for Pass<'_> {
    type Output = ();
    fn call<S: Simd>(self, s: S) {
        for ids in &self.asset.colors[0] {
            let workers = self
                .scheduler
                .worker_count()
                .clamp(1, 16)
                .min(ids.len().div_ceil(32));
            let run = |worker: usize| {
                let _fp = DeterministicFpGuard::enter();
                for (batch, group) in ids
                    .chunks(S::LANES)
                    .enumerate()
                    .skip(worker)
                    .step_by(workers)
                {
                    let mut data = [[0.; 8]; 7];
                    for (lane, &id) in group.iter().enumerate() {
                        let e = self.asset.distances[id];
                        let [i, j] = e.vertices;
                        let r = self.x[j] - self.x[i];
                        for (col, v) in [
                            r.x,
                            r.y,
                            r.z,
                            e.rest_length,
                            self.weights[i] + self.weights[j],
                            e.compliance,
                            self.lambda[id],
                        ]
                        .into_iter()
                        .enumerate()
                        {
                            data[col][lane] = v;
                        }
                    }
                    let [x, y, z, rest, w, c, old] = data.map(|v| s.load_f32s(&v));
                    let len = s.sqrt(s.add(s.add(s.mul(x, x), s.mul(y, y)), s.mul(z, z)));
                    let den = s.add(s.mul(w, s.splat_f32(self.hh)), c);
                    let zero = s.splat_f32(0.);
                    let one = s.splat_f32(1.);
                    let mask = s.mask_and(
                        s.active_lanes_mask(group.len()),
                        s.mask_and(s.cmp_ge(len, zero), s.cmp_gt(w, zero)),
                    );
                    let dl = s.select(
                        mask,
                        s.div(
                            s.sub(s.mul(s.sub(rest, len), s.splat_f32(self.hh)), s.mul(c, old)),
                            s.select(mask, den, one),
                        ),
                        zero,
                    );
                    let mut delta = [0.; 8];
                    let mut scale = [0.; 8];
                    s.store_f32s(dl, &mut delta);
                    s.store_f32s(dl, &mut scale);
                    for lane in 0..group.len() {
                        let out = &self.out[batch * S::LANES + lane];
                        out.dl.store(delta[lane].to_bits(), Relaxed);
                        out.scale.store(scale[lane].to_bits(), Relaxed);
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
                let [i, j] = self.asset.distances[id].vertices;
                let r = self.x[j] - self.x[i];
                let len = r.length();
                let dl = f32::from_bits(out.scale.load(Relaxed));
                let direction = if len > 1e-20 {
                    r * (1. / len)
                } else {
                    let rest = self.asset.rest[j] - self.asset.rest[i];
                    let rest_len = rest.length();
                    if rest_len > 1e-20 {
                        rest * (1. / rest_len)
                    } else if (i ^ j) & 1 == 0 {
                        Vec3::X
                    } else {
                        Vec3::Y
                    }
                };
                let correction = direction * dl;
                self.lambda[id] += f32::from_bits(out.dl.load(Relaxed));
                self.x[i] -= correction * self.weights[i];
                self.x[j] += correction * self.weights[j];
            }
        }
    }
}
