use crate::{SoftBodyAsset3d, VolumeConstraint3d};
use alloc::vec::Vec;
use baryx_3d::{Quat, TaskScheduler, Vec3};
use baryx_core::scheduler::TaskKind;
use baryx_foundation::{
    fp_guard::DeterministicFpGuard,
    math::{Mat3, abs_f32, max_f32, sqrt_f32},
};
use core::sync::atomic::{AtomicU32, Ordering::Relaxed};

pub(crate) fn signed([a, b, c, d]: [Vec3; 4]) -> f32 {
    (b - a).cross(c - a).dot(d - a) * (1.0 / 6.0)
}

fn gradients([a, b, c, d]: [Vec3; 4]) -> [Vec3; 4] {
    let (u, v, w) = (b - a, c - a, d - a);
    let x = v.cross(w) * (1.0 / 6.0);
    let y = w.cross(u) * (1.0 / 6.0);
    let z = u.cross(v) * (1.0 / 6.0);
    [-(x + y + z), x, y, z]
}

fn project_local(
    p: &mut [Vec3; 4],
    w: [f32; 4],
    g: [Vec3; 4],
    c: f32,
    compliance: f32,
    hh: f32,
    lambda: &mut f32,
) {
    let mut sum = 0.0;
    for k in 0..4 {
        sum += w[k] * g[k].length_squared();
    }
    let den = sum * hh + compliance;
    if sum <= 1e-30 || den <= 1e-30 {
        return;
    }
    let dl = (-c * hh - compliance * *lambda) / den;
    *lambda += dl;
    for k in 0..4 {
        p[k] += g[k] * (dl * w[k]);
    }
}

/// Extracts the nearest proper 3D rotation (`det = +1`) for covariance matrix `a` via
/// 4-seed Muller quaternion polar decomposition. Seeding across identity + 180-degree axis
/// rotations eliminates the 180-degree unstable saddle point.
fn extract_polar_rotation(a: Mat3) -> Quat {
    let norm_sq = a.x_axis.length_squared() + a.y_axis.length_squared() + a.z_axis.length_squared();
    if norm_sq < 1e-20 || !norm_sq.is_finite() {
        return Quat::IDENTITY;
    }
    let seeds = [
        Quat::IDENTITY,
        Quat::from_xyzw(1.0, 0.0, 0.0, 0.0),
        Quat::from_xyzw(0.0, 1.0, 0.0, 0.0),
        Quat::from_xyzw(0.0, 0.0, 1.0, 0.0),
    ];
    let mut q = seeds[0];
    let mut best_tr = f32::NEG_INFINITY;
    for s in seeds {
        let r = Mat3::from_quat(s);
        let tr = r.x_axis.dot(a.x_axis) + r.y_axis.dot(a.y_axis) + r.z_axis.dot(a.z_axis);
        if tr > best_tr {
            best_tr = tr;
            q = s;
        }
    }
    for _ in 0..10 {
        let r = Mat3::from_quat(q);
        let omega_num =
            r.x_axis.cross(a.x_axis) + r.y_axis.cross(a.y_axis) + r.z_axis.cross(a.z_axis);
        let omega_den =
            abs_f32(r.x_axis.dot(a.x_axis) + r.y_axis.dot(a.y_axis) + r.z_axis.dot(a.z_axis))
                + 1e-9;
        let omega = omega_num * (1.0 / omega_den);
        let w = omega.length();
        if w < 1e-6 {
            break;
        }
        q = (Quat::from_axis_angle(omega * (1.0 / w), w) * q).normalize();
    }
    q.canonical_hemisphere()
}

/// Co-rotated rest recovery strictly around the current 4-vertex centroid (or pinned anchor).
/// Never teleports vertices back to world or asset origin.
pub(crate) fn corotated_recover_public(p: &mut [Vec3; 4], rest: [Vec3; 4], w: [f32; 4]) {
    corotated_recover(p, rest, w);
}

fn corotated_recover(p: &mut [Vec3; 4], rest: [Vec3; 4], w: [f32; 4]) {
    let (c_cur, c_rest) = if let Some(pin) = (0..4).find(|&k| w[k] == 0.0) {
        (p[pin], rest[pin])
    } else {
        let mut mass = 0.0;
        let mut sum_cur = Vec3::ZERO;
        let mut sum_rest = Vec3::ZERO;
        for k in 0..4 {
            let m = 1.0 / w[k];
            mass += m;
            sum_cur += p[k] * m;
            sum_rest += rest[k] * m;
        }
        let inv_m = 1.0 / mass;
        (sum_cur * inv_m, sum_rest * inv_m)
    };

    // Covariance A = sum_k (p[k] - c_cur) * (rest[k] - c_rest)^T
    let mut col0 = Vec3::ZERO;
    let mut col1 = Vec3::ZERO;
    let mut col2 = Vec3::ZERO;
    for k in 0..4 {
        let dp = p[k] - c_cur;
        let dq = rest[k] - c_rest;
        col0 += dp * dq.x;
        col1 += dp * dq.y;
        col2 += dp * dq.z;
    }
    let rot = extract_polar_rotation(Mat3 {
        x_axis: col0,
        y_axis: col1,
        z_axis: col2,
    });
    for k in 0..4 {
        if w[k] > 0.0 {
            p[k] = c_cur + rot.rotate(rest[k] - c_rest);
        }
    }
}

/// Largest-area opposite face reflection: moves the movable vertex opposite the largest-area face
/// (and counter-shifts movable face vertices to preserve the 4-vertex center of mass) to hit
/// `v_target = 0.1 * rest_volume` in one exact local step. Returns `true` if successful and bounded.
fn reflect_largest_face(
    p: &mut [Vec3; 4],
    rest: [Vec3; 4],
    w: [f32; 4],
    v: f32,
    g: [Vec3; 4],
    v_target: f32,
) -> bool {
    let mut best_k = None;
    let mut best_g2 = 1e-20_f32;
    for k in 0..4 {
        if w[k] > 0.0 {
            let g2 = g[k].length_squared();
            if g2 > best_g2 {
                best_g2 = g2;
                best_k = Some(k);
            }
        }
    }
    let Some(k) = best_k else {
        return false;
    };
    let g_len = sqrt_f32(best_g2);
    let dist = (v_target - v) / g_len;

    // Bound local reflection displacement by 2x the tetrahedron's own rest diameter.
    let mut rest_diam_sq = 0.0_f32;
    for a in 0..4 {
        for b in (a + 1)..4 {
            rest_diam_sq = max_f32(rest_diam_sq, (rest[b] - rest[a]).length_squared());
        }
    }
    let max_disp = 2.0 * sqrt_f32(rest_diam_sq);
    if !dist.is_finite() || dist <= 0.0 || dist > max_disp {
        return false;
    }

    let n = g[k] * (1.0 / g_len);
    let mut face_mass = 0.0_f32;
    let mut face_movable = true;
    for (j, &wj) in w.iter().enumerate() {
        if j != k {
            if wj <= 0.0 {
                face_movable = false;
                break;
            }
            face_mass += 1.0 / wj;
        }
    }
    let w_f = if face_movable && face_mass > 0.0 {
        1.0 / face_mass
    } else {
        0.0
    };
    let denom = w[k] + w_f;
    let move_k = dist * (w[k] / denom);
    let move_f = dist * (w_f / denom);
    p[k] += n * move_k;
    if move_f > 0.0 {
        for (j, pj) in p.iter_mut().enumerate() {
            if j != k {
                *pj -= n * move_f;
            }
        }
    }
    signed(*p) > 0.0
}

pub(crate) fn solve_tet(
    p: &mut [Vec3; 4],
    rest: [Vec3; 4],
    w: [f32; 4],
    row: VolumeConstraint3d,
    hh: f32,
    lambda: &mut f32,
) {
    let mut v = signed(*p);
    let mut g = gradients(*p);
    if v <= 0.0 && g.iter().all(|n| n.length_squared() < 1e-20) {
        corotated_recover(p, rest, w);
        v = signed(*p);
        g = gradients(*p);
    }
    if v <= 0.0 {
        // Bounded hard barrier recovery independent of material compliance.
        let v_target = row.rest_volume * 0.1;
        let mut barrier_lambda = 0.0;
        for _ in 0..4 {
            project_local(p, w, g, v - v_target, 0.0, hh, &mut barrier_lambda);
            v = signed(*p);
            g = gradients(*p);
            if v > 0.0 {
                break;
            }
        }
        if v <= 0.0 {
            if !reflect_largest_face(p, rest, w, v, g, v_target) {
                corotated_recover(p, rest, w);
            }
            v = signed(*p);
            g = gradients(*p);
        }
    }
    project_local(p, w, g, v - row.rest_volume, row.compliance, hh, lambda);
}

#[derive(Default)]
pub(crate) struct Output {
    lambda: AtomicU32,
    pos: [AtomicU32; 12],
}

pub(crate) fn scratch(a: &SoftBodyAsset3d) -> Vec<Output> {
    (0..a.colors[2].iter().map(Vec::len).max().unwrap_or(0))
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

impl Pass<'_> {
    pub fn run(self) {
        let max_workers = self.scheduler.worker_count().clamp(1, 16);
        for ids in &self.asset.colors[2] {
            if ids.is_empty() {
                continue;
            }
            let workers = max_workers.min(ids.len().div_ceil(16));
            if workers == 1 {
                for &id in ids {
                    let row = self.asset.volumes[id];
                    let mut p = row.vertices.map(|i| self.x[i]);
                    let rest = row.vertices.map(|i| self.asset.rest[i]);
                    let w = row.vertices.map(|i| self.weights[i]);
                    let mut lam = self.lambda[id];
                    solve_tet(&mut p, rest, w, row, self.hh, &mut lam);
                    self.lambda[id] = lam;
                    for (k, &vi) in row.vertices.iter().enumerate() {
                        if self.weights[vi] > 0.0 {
                            self.x[vi] = p[k];
                        }
                    }
                }
                continue;
            }
            let worker_fn = |worker: usize| {
                let _fp = DeterministicFpGuard::enter();
                for (slot, &id) in ids.iter().enumerate().skip(worker).step_by(workers) {
                    let row = self.asset.volumes[id];
                    let mut p = row.vertices.map(|i| self.x[i]);
                    let rest = row.vertices.map(|i| self.asset.rest[i]);
                    let w = row.vertices.map(|i| self.weights[i]);
                    let mut lam = self.lambda[id];
                    solve_tet(&mut p, rest, w, row, self.hh, &mut lam);
                    let out = &self.out[slot];
                    out.lambda.store(lam.to_bits(), Relaxed);
                    for (k, pt) in p.into_iter().enumerate() {
                        let base = k * 3;
                        out.pos[base].store(pt.x.to_bits(), Relaxed);
                        out.pos[base + 1].store(pt.y.to_bits(), Relaxed);
                        out.pos[base + 2].store(pt.z.to_bits(), Relaxed);
                    }
                }
            };
            self.scheduler
                .scope_workers(TaskKind::SolverGang, workers, &worker_fn);
            for (&id, out) in ids.iter().zip(self.out) {
                let verts = self.asset.volumes[id].vertices;
                self.lambda[id] = f32::from_bits(out.lambda.load(Relaxed));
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
