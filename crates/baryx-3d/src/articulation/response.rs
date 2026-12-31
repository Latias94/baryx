//! Pose-local point response. Only the generalized columns survive an ABA pass.
use super::*;

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum ResponseMode {
    Linear,
    StopAware,
}

// Three world axes suffice for all normal and sliding directions. Angular
// columns are only needed for contacts with rolling or spinning resistance.
#[derive(Clone, Copy)]
pub(crate) struct PreparedResponse {
    start: usize,
    k: [[f64; 3]; 3],
}
impl PreparedResponse {
    pub(crate) fn inverse(self, dir: Vec3) -> Checked<f32> {
        let d = [dir.x as f64, dir.y as f64, dir.z as f64];
        let mut k = 0.;
        for (i, row) in self.k.iter().enumerate() {
            for j in 0..3 {
                k += d[i] * row[j] * d[j];
            }
        }
        finite(max_f64(k, 0.) as f32)
    }
}
impl ArticulationTree {
    pub(crate) fn response_mode(&self, h: f32) -> ResponseMode {
        if self.at_unilateral_stop() {
            return ResponseMode::StopAware;
        }
        // Bound travel even for an arbitrarily large contact impulse. These
        // are the caps used by integrate before advancing joint coordinates.
        // Bilateral locks already participate in the cached factorization.
        for ((link, state), soft) in self.links.iter().zip(&self.states).zip(&self.soft_limits) {
            if soft.is_soft() {
                continue;
            }
            let reachable = match link.joint {
                Revolute {
                    limits: Some((lo, hi)),
                    ..
                }
                | Prismatic {
                    limits: Some((lo, hi)),
                    ..
                } if lo < hi => {
                    let travel = if matches!(link.joint, Prismatic { .. }) {
                        h * crate::body::MAX_LINEAR_SPEED_3D
                    } else {
                        core::f32::consts::FRAC_PI_2
                    };
                    let q = state.joint.position;
                    let bound = travel * 1.001 + 1e-6;
                    q - bound <= lo || q + bound >= hi
                }
                // Twist can change discontinuously at a singular swing.
                Spherical {
                    swing_limit,
                    twist_limit,
                    ..
                } => {
                    swing_limit.is_some_and(|x| x > 0.)
                        || twist_limit.is_some_and(|(lo, hi)| lo < hi)
                }
                _ => false,
            };
            if reachable {
                return ResponseMode::StopAware;
            }
        }
        ResponseMode::Linear
    }
    pub(crate) fn prepare_response(
        &mut self,
        first: (usize, Vec3),
        second: Option<(usize, Vec3)>,
        angular: bool,
        columns: &mut Vec<Six>,
    ) -> Checked<PreparedResponse> {
        self.prepare_axes(first, second, angular, columns, None)
    }
    // Stash both triplets in the same Gram basis so weld forces and torques
    // retain the off-diagonal point/angular mobility terms.
    pub(crate) fn prepare_loop_response(
        &mut self,
        first: (usize, Vec3),
        second: Option<(usize, Vec3)>,
        weld: bool,
        columns: &mut Vec<Six>,
        matrix: &mut [Six; 6],
    ) -> Checked<[Option<PreparedResponse>; 2]> {
        let linear = self.prepare_axes(first, second, false, columns, Some(matrix))?;
        let angular = if weld {
            Some(self.prepare_axes(first, second, true, columns, Some(matrix))?)
        } else {
            None
        };
        Ok([Some(linear), angular])
    }
    fn prepare_axes(
        &mut self,
        first: (usize, Vec3),
        second: Option<(usize, Vec3)>,
        angular: bool,
        columns: &mut Vec<Six>,
        mut matrix: Option<&mut [Six; 6]>,
    ) -> Checked<PreparedResponse> {
        debug_assert!(!self.at_unilateral_stop());
        self.ensure_ab_cache()?;
        let mut response = PreparedResponse {
            start: columns.len(),
            k: [[0.; 3]; 3],
        };
        for (col, n) in AXES.into_iter().enumerate() {
            let (j, k) = if angular {
                (Vec3::ZERO, n)
            } else {
                (n, Vec3::ZERO)
            };
            let loads = core::iter::once((first.0, first.1.into(), j, k))
                .chain(second.map(|(i, p)| (i, p.into(), -j, -k)));
            Self::project_loads(&self.links, &self.states, loads, &mut self.work)?;
            Self::solve_rhs_cached(&self.links, &self.states, &self.ab_cache, &mut self.work)?;
            for (w, cache) in self.work.iter_mut().zip(&self.ab_cache) {
                columns.push(w.qdd);
                // Same triangular Gram product and accumulation order as spatial_at_arms.
                let base = if angular && matrix.is_some() { 3 } else { 0 };
                w.ia.0[base + col] = w.u;
                let x = cache.inv.mul(w.u);
                for row in 0..=base + col {
                    let k = dot(w.ia.0[row], x);
                    if let Some(m) = matrix.as_deref_mut() {
                        m[base + col][row] += k;
                        m[row][base + col] = m[base + col][row];
                    }
                    if row >= base {
                        response.k[col][row - base] += k;
                        response.k[row - base][col] = response.k[col][row - base];
                    }
                }
            }
        }
        Ok(response)
    }
    pub(crate) fn stage_prepared(
        &mut self,
        responses: [Option<PreparedResponse>; 2],
        columns: &[Six],
        linear: Vec3,
        angular: Vec3,
    ) -> Checked<()> {
        let len = self.work.len();
        for w in &mut self.work {
            w.qdd = ZERO;
            w.stops = [Vec3::ZERO; 3];
        }
        for (response, load) in responses.into_iter().zip([linear, angular]) {
            if load == Vec3::ZERO {
                continue;
            }
            let start = response.ok_or(INVALID)?.start;
            let load = vector(load)?;
            for (axis, value) in [load.x, load.y, load.z].into_iter().enumerate() {
                if value == 0. {
                    continue;
                }
                let offset = start + axis * len;
                for (w, col) in self.work.iter_mut().zip(&columns[offset..offset + len]) {
                    add_scaled(&mut w.qdd, *col, value as f64);
                }
            }
        }
        self.integrate(1., false)
    }
    pub(crate) fn stage_contact_loads(
        &mut self,
        loads: impl Iterator<Item = (usize, Vec3, Vec3, Vec3)>,
    ) -> Checked<()> {
        self.solve_contact_loads(loads)?;
        self.integrate(1., false)
    }
}
