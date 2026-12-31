use super::*;
use baryx_core::scheduler::{MAX_WORKERS, TaskKind};
use baryx_foundation::fp_guard::DeterministicFpGuard;
use core::sync::atomic::{AtomicU32, Ordering::Relaxed};

// Select the projection order by particle count alone, even on the inline scheduler.
const COLOR_CUTOFF: usize = 1024;
const PAIRS_PER_PARTICLE: usize = 4;
type Pair = [u32; 2];

#[derive(Default)]
pub(super) struct ContactScratch {
    max_pairs: usize,
    used: Vec<u64>,
    pairs: Vec<(Pair, u8)>,
    ordered: Vec<Pair>,
    out: Vec<[AtomicU32; 3]>,
}

impl ContactScratch {
    #[cfg(test)]
    pub(super) fn capacity_pairs(&self) -> usize {
        self.max_pairs
    }

    pub(super) fn try_new(n: usize) -> Result<Self> {
        if n < COLOR_CUTOFF {
            return Ok(Self::default());
        }
        // MAX_PARTICLES bounds the product. Never use allocator-dependent capacity
        // to decide when to switch to the serial projection order.
        let max_pairs = n * PAIRS_PER_PARTICLE;
        let mut scratch = Self {
            max_pairs,
            ..Self::default()
        };
        let err = |_| baryx_3d::PhysicsError::CapacityExceeded;
        scratch.pairs.try_reserve_exact(max_pairs).map_err(err)?;
        scratch.ordered.try_reserve_exact(max_pairs).map_err(err)?;
        scratch.used.try_reserve_exact(n).map_err(err)?;
        scratch.used.resize(n, 0);
        // A matching can never contain more than half the vertices.
        scratch.out.try_reserve_exact(n / 2).map_err(err)?;
        scratch.out.resize_with(n / 2, Default::default);
        Ok(scratch)
    }

    fn insert(&mut self, i: usize, j: usize) -> bool {
        let color = (self.used[i] | self.used[j]).trailing_ones();
        if color == u64::BITS || self.pairs.len() == self.max_pairs {
            return false;
        }
        self.used[i] |= 1 << color;
        self.used[j] |= 1 << color;
        self.pairs.push(([i as u32, j as u32], color as u8));
        true
    }

    fn solve(&mut self, x: &mut [Vec3], w: &[f32], radii: &[f32], scheduler: &dyn TaskScheduler) {
        if self.pairs.is_empty() {
            return;
        }
        // Stable counting sort preserves grid traversal order within each matching.
        let mut ends = [0usize; 64];
        for &(_, color) in &self.pairs {
            ends[color as usize] += 1;
        }
        let mut start = 0;
        for count in &mut ends {
            let next = start + *count;
            *count = start;
            start = next;
        }
        self.ordered.resize(self.pairs.len(), [0; 2]);
        for &(pair, color) in &self.pairs {
            let end = &mut ends[color as usize];
            self.ordered[*end] = pair;
            *end += 1;
        }
        // A later color can close an earlier gap in a fold. When contacts
        // share vertices, reuse the matchings for two extra relaxation sweeps.
        let colors = ends.partition_point(|&end| end < self.pairs.len()) + 1;
        let sweeps = if colors > 1 { 3 } else { 1 };
        for _ in 0..sweeps {
            let mut start = 0;
            for &end in &ends[..colors] {
                let rows = &self.ordered[start..end];
                start = end;
                self.solve_color(rows, x, w, radii, scheduler);
            }
        }
    }

    fn solve_color(
        &self,
        rows: &[Pair],
        x: &mut [Vec3],
        w: &[f32],
        radii: &[f32],
        scheduler: &dyn TaskScheduler,
    ) {
        let workers = scheduler
            .worker_count()
            .clamp(1, MAX_WORKERS)
            .min(rows.len().div_ceil(64));
        // Earlier colors can resolve a contact. Recheck separation before
        // projecting so the solver never pulls separated particles together.
        let evaluate = |[i, j]: Pair, x: &[Vec3]| {
            let (i, j) = (i as usize, j as usize);
            let r = x[j] - x[i];
            let d = radii[i] + radii[j];
            if r.length_squared() >= d * d {
                Vec3::ZERO
            } else {
                correction(r, d, w[i] + w[j])
            }
        };
        if workers == 1 {
            for &pair in rows {
                let corr = evaluate(pair, x);
                scatter(x, w, pair, corr);
            }
            return;
        }
        // Workers read a single position snapshot and write disjoint slots.
        // The fork/join orders relaxed stores before canonical serial scatter.
        let out = &self.out[..rows.len()];
        scheduler.scope_workers(TaskKind::SolverGang, workers, &|worker| {
            let _fp = DeterministicFpGuard::enter();
            let lo = rows.len() * worker / workers;
            let hi = rows.len() * (worker + 1) / workers;
            for k in lo..hi {
                let c = evaluate(rows[k], x);
                out[k][0].store(c.x.to_bits(), Relaxed);
                out[k][1].store(c.y.to_bits(), Relaxed);
                out[k][2].store(c.z.to_bits(), Relaxed);
            }
        });
        for (&pair, slot) in rows.iter().zip(out) {
            let [cx, cy, cz] = slot.each_ref().map(|v| f32::from_bits(v.load(Relaxed)));
            scatter(x, w, pair, Vec3::new(cx, cy, cz));
        }
    }
}

#[inline]
fn correction(r: Vec3, d: f32, sum: f32) -> Vec3 {
    let len = r.length();
    let direction = if len > 1e-20 {
        r * (1.0 / len)
    } else {
        Vec3::X
    };
    direction * ((d - len) / sum)
}

#[inline]
fn scatter(x: &mut [Vec3], w: &[f32], [i, j]: Pair, corr: Vec3) {
    let (i, j) = (i as usize, j as usize);
    x[i] -= corr * w[i];
    x[j] += corr * w[j];
}

pub(super) fn self_contacts_spatial_hash<P>(
    a: &SoftBodyAsset3d,
    f: &mut Frame<P>,
    w: &[f32],
    grid: &mut SpatialHashGrid,
    seams: &crate::asset::Csr,
    scratch: &mut ContactScratch,
    scheduler: &dyn TaskScheduler,
) {
    let n = f.active_particles;
    if n < 2 || a.max_radius <= 0.0 {
        return;
    }
    let torn = f
        .torn_edges
        .iter()
        .chain(&f.torn_faces)
        .any(|&word| word != 0);
    let inv_cell = 1.0 / max_f32(2.0 * a.max_radius, 1e-4);
    grid.build(&f.x[..n], inv_cell);
    let radii = if f.split_dirty {
        &f.dyn_radii
    } else {
        &a.radii
    };
    let excluded = |i, j| {
        are_self_collision_excluded(
            a,
            i,
            j,
            f.base_particles,
            f.split_dirty,
            &f.split_parent,
            &f.dyn_edges,
            seams,
            &f.torn_edges,
            &f.dyn_faces,
            &f.torn_faces,
            torn,
        )
    };
    let x = &mut f.x[..n];
    if n >= COLOR_CUTOFF {
        scratch.used[..n].fill(0);
        scratch.pairs.clear();
        let mut fits = true;
        for i in 0..n {
            grid.visit_neighbors(x[i], inv_cell, |j| {
                if j <= i || w[i] + w[j] <= 0.0 {
                    return;
                }
                let d = radii[i] + radii[j];
                if (x[j] - x[i]).length_squared() < d * d && !excluded(i, j) {
                    fits &= scratch.insert(i, j);
                }
            });
            if !fits {
                break;
            }
        }
        if fits {
            scratch.solve(x, w, radii, scheduler);
            return;
        }
        // No positions have been written. Replay the entire direct pass on the
        // same grid on either pair or color overflow, including the failed row.
    }
    for i in 0..n {
        grid.visit_neighbors(x[i], inv_cell, |j| {
            if j <= i {
                return;
            }
            let sum = w[i] + w[j];
            if sum <= 0.0 {
                return;
            }
            let r = x[j] - x[i];
            let d = radii[i] + radii[j];
            if r.length_squared() >= d * d || excluded(i, j) {
                return;
            }
            let corr = correction(r, d, sum);
            x[i] -= corr * w[i];
            x[j] += corr * w[j];
        });
    }
}
