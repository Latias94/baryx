//! Local-frame geometry, live relative velocity and accumulated implicit impulses.
use super::*;
use crate::world::solver::Pass;
use coupling::Velocities;
type Matrix = [[f64; 6]; 6];
type Six = [f64; 6];

pub(super) struct Block {
    pub(super) joint: usize,
    pub(super) ends: [End; 2],
    pub(super) before: Warm,
    pub(super) warm: Warm,
    error: [Vec3; 2],
    delta_error: [Vec3; 2],
    shrank: [bool; 2],
    matrix: Matrix,
    caps: [f64; 2],
    gamma: [f64; 2],
    rate: [f64; 2],
}
struct EndpointFrame {
    end: End,
    origin: DVec3,
    local: DVec3,
    rot: Quat,
}
fn geometry<P: WorldPos3>(
    entries: &[Entry<P>],
    rigid: &RigidBodies<'_, P>,
    states: &[BodyState3d],
    endpoint: ArticulationLoopEndpoint3d,
    frame: Transform3,
) -> Res<EndpointFrame> {
    Ok(match endpoint {
        Link(id) => {
            let tree = entries
                .binary_search_by_key(&id.0, |e| e.id)
                .map_err(|_| BAD)?;
            let entry = &entries[tree];
            let pose = entry.tree.link_world_pose(id.1)?;
            let arm = pose.q.rotate(frame.p);
            EndpointFrame {
                end: End::Link {
                    tree,
                    link: id.1,
                    arm,
                    local_arm: frame.p,
                    pivot: pose.p,
                },
                origin: entry.origin.to_dvec3(),
                local: DVec3::from(pose.p) + DVec3::from(arm),
                rot: pose.q * frame.q,
            }
        }
        Body(id) => {
            let slot = rigid.slot(id)?;
            let index = (slot.set_index == SET_AWAKE).then_some(slot.local_index as usize);
            let state = index.map_or_else(BodyState3d::default, |i| states[i]);
            let mut sim = *rigid.sim(slot);
            let base_rot = sim.rotation;
            sim.rotation = state.delta_rot * base_rot;
            let local_arm = frame.p - sim.center;
            let arm = sim.rotation.rotate(local_arm);
            let r = sim.rigid(slot.locked_axes().0);
            EndpointFrame {
                end: End::Body {
                    id,
                    index,
                    arm,
                    local_arm,
                    prev_delta_pos: state.delta_pos,
                    base_rot,
                    mass: r.inv_mass,
                    inertia: r.inv_i,
                },
                origin: sim.position.to_dvec3(),
                local: DVec3::from(base_rot.rotate(sim.center))
                    + DVec3::from(arm)
                    + DVec3::from(state.delta_pos),
                rot: sim.rotation * frame.q,
            }
        }
    })
}
impl Block {
    pub(super) fn new<P: WorldPos3>(
        joint: usize,
        j: Joint,
        entries: &[Entry<P>],
        rigid: &RigidBodies<'_, P>,
        states: &[BodyState3d],
    ) -> Res<Self> {
        let desc = j.desc;
        let [a, b] = Self::frames(desc, entries, rigid, states)?;
        let End::Link { tree, .. } = a.end else {
            return Err(BAD);
        };
        let h = entries[tree].h;
        let caps = desc.limits(h);
        let mut gamma = [0.; 2];
        let mut rate = [0.; 2];
        for (i, g) in desc.gains().as_chunks::<3>().0.iter().enumerate() {
            if caps[i] > 0. {
                let k = g[0] as f64;
                let denom = g[1] as f64 + h as f64 * k;
                gamma[i] = 1. / (h as f64 * denom);
                rate[i] = k / denom;
            }
        }
        let mut block = Self {
            joint,
            ends: [a.end, b.end],
            error: [Vec3::ZERO; 2],
            delta_error: [Vec3::ZERO; 2],
            shrank: [false; 2],
            before: j.warm,
            warm: Warm {
                h,
                ..Default::default()
            },
            matrix: [[0.; 6]; 6],
            caps,
            gamma,
            rate,
        };
        block.set_error(&a, &b);
        Ok(block)
    }
    fn frames<P: WorldPos3>(
        d: ArticulationLoopDesc3d,
        entries: &[Entry<P>],
        rigid: &RigidBodies<'_, P>,
        states: &[BodyState3d],
    ) -> Res<[EndpointFrame; 2]> {
        let frame = |i: usize| geometry(entries, rigid, states, d.endpoints[i], d.frames[i]);
        Ok([frame(0)?, frame(1)?])
    }
    fn set_error(&mut self, a: &EndpointFrame, b: &EndpointFrame) {
        // Subtract high-precision world origins first so far-origin f64 worlds
        // preserve full local anchor error without catastrophic cancellation.
        let diff = (a.origin - b.origin) + (a.local - b.local);
        self.error[0] = Vec3::new(diff.x as f32, diff.y as f32, diff.z as f32);
        if self.weld() {
            let q = (a.rot * b.rot.conjugate()).canonical_hemisphere();
            let v = Vec3::new(q.x, q.y, q.z);
            let sine = v.length();
            self.error[1] = v * if sine > 1e-8 {
                2. * atan2(sine, q.w) / sine
            } else {
                2.
            };
        }
    }
    pub(super) fn refresh<P: WorldPos3>(
        &mut self,
        d: ArticulationLoopDesc3d,
        entries: &[Entry<P>],
        rigid: &RigidBodies<'_, P>,
        states: &[BodyState3d],
    ) -> Res {
        let prev = self.error;
        let [a, b] = Self::frames(d, entries, rigid, states)?;
        self.ends = [a.end, b.end];
        self.set_error(&a, &b);
        for i in 0..2 {
            self.delta_error[i] = self.error[i] - prev[i];
            let prev_sq = prev[i].length_squared();
            let cur_sq = self.error[i].length_squared();
            self.shrank[i] = self.rate[i] > 0.0 && prev_sq > 1e-8 && cur_sq + 1e-10 < prev_sq;
        }
        Ok(())
    }
    // Push bias can advance a force-capped loop while Relax strips the velocity
    // back to zero. Measure actual pose convergence across the substep so the
    // tree cannot sleep mid-correction, while static-equilibrium springs still sleep.
    pub(super) fn prevents_sleep(&self, lin_sq: f32, ang_sq: f32) -> bool {
        let h2 = self.warm.h * self.warm.h;
        if h2 <= 0.0 {
            return false;
        }
        let thresholds = [lin_sq, ang_sq];
        for i in 0..2 {
            if self.caps[i] <= 0.0 || self.rate[i] <= 0.0 {
                continue;
            }
            if self.delta_error[i].length_squared() > thresholds[i] * h2 {
                return true;
            }
            let lam_sq = DVec3::from(self.warm.lambda[i]).length_squared();
            let cap_sq = self.caps[i] * self.caps[i];
            if self.shrank[i] && lam_sq >= cap_sq * 0.98 {
                return true;
            }
        }
        false
    }
    pub(super) fn weld(&self) -> bool {
        self.caps[1] > 0.
    }
    pub(super) fn prepare<P: WorldPos3>(&mut self, v: &mut Velocities<'_, P>) -> Res {
        self.matrix = v.loop_matrix(self.ends, self.weld())?;
        Ok(())
    }
    pub(super) fn blocked<P>(
        &self,
        entries: &[Entry<P>],
        transaction: &supports::CouplingTransaction,
    ) -> bool {
        self.ends.iter().any(|end| match *end {
            End::Link { tree, .. } => entries[tree].quarantined || transaction.blocked(tree),
            End::Body { .. } => false,
        })
    }
    pub(super) fn solve<P: WorldPos3>(
        &mut self,
        v: &mut Velocities<'_, P>,
        pass: Pass,
        warm: bool,
    ) -> Res {
        let old = self.warm.lambda;
        let next = if pass == Pass::Warm {
            let scale = if warm && self.before.h > 0. {
                self.warm.h as f64 / self.before.h as f64
            } else {
                0.
            };
            clamp_load(wide(self.before.lambda).map(|x| x * scale), self.caps)?
        } else {
            let [a, b] = self.ends;
            let mut velocity = [Vec3::ZERO; 2];
            for (i, vel) in velocity.iter_mut().enumerate() {
                if self.caps[i] > 0. {
                    *vel = v.velocity(a, i == 1)? - v.velocity(b, i == 1)?;
                }
            }
            self.correction(velocity, pass == Pass::Push)?
        };
        v.apply_loads(self.ends, next[0] - old[0], next[1] - old[1], None)?;
        self.warm.lambda = next;
        Ok(())
    }
    fn correction(&self, velocity: [Vec3; 2], push: bool) -> Res<[Vec3; 2]> {
        let mut a = self.matrix;
        let old = wide(self.warm.lambda);
        let mut rhs = wide(velocity);
        let error = wide(self.error);
        for i in 0..6 {
            let group = i / 3;
            if self.caps[group] == 0. {
                for row in &mut a {
                    row[i] = 0.;
                }
                a[i] = [0.; 6];
                a[i][i] = 1.;
                rhs[i] = 0.;
                continue;
            }
            let bias = if push {
                self.rate[group] * error[i]
            } else {
                0.
            };
            rhs[i] = -(rhs[i] + bias + self.gamma[group] * old[i]);
            a[i][i] += self.gamma[group];
        }
        finite(rhs.iter().all(|x| x.is_finite()))?;
        let n = if self.weld() { 6 } else { 3 };
        let mut candidate = old;
        let coupled = solve(a, rhs, 0, n).is_some_and(|delta| {
            for i in 0..n {
                candidate[i] += delta[i];
            }
            (0..2).all(|i| length_sq(&candidate, i) <= self.caps[i] * self.caps[i])
        });
        if !coupled {
            // Solve the two balls sequentially. Include the cross response of
            // the actual clamped force before solving for the torque.
            candidate = old;
            for (g, limit) in self.caps.into_iter().enumerate() {
                if limit == 0. {
                    continue;
                }
                let start = g * 3;
                let mut adjusted = rhs;
                for i in start..start + 3 {
                    for j in 0..start {
                        adjusted[i] -= a[i][j] * (candidate[j] - old[j]);
                    }
                }
                let delta = solve(a, adjusted, start, start + 3).ok_or(PhysicsError::NonFinite)?;
                for i in start..start + 3 {
                    candidate[i] += delta[i];
                }
                cap(&mut candidate, g, limit);
            }
            // A warm impulse may oppose the new free velocity. Compare the
            // compliant quadratic against releasing the entire load, and
            // shorten the candidate along its ray if it would inject work.
            let mut drive = 0.;
            let mut cost = 0.;
            for i in 0..n {
                drive += candidate[i] * rhs[i];
                for j in 0..n {
                    let v = candidate[i] * a[i][j];
                    drive += v * old[j];
                    cost += v * candidate[j];
                }
            }
            if cost > 0. && cost > drive {
                let scale = max_f64(drive / cost, 0.);
                candidate = candidate.map(|x| x * scale);
            }
        }
        clamp_load(candidate, self.caps)
    }
}
fn wide([p, t]: [Vec3; 2]) -> Six {
    [p.x, p.y, p.z, t.x, t.y, t.z].map(f64::from)
}
fn length_sq(x: &Six, i: usize) -> f64 {
    x[3 * i..3 * i + 3].iter().map(|v| v * v).sum()
}
fn cap(x: &mut Six, i: usize, limit: f64) {
    let sq = length_sq(x, i);
    if sq > limit * limit {
        let scale = limit / sqrt_f64(sq);
        for v in &mut x[3 * i..3 * i + 3] {
            *v *= scale;
        }
    }
}
fn clamp_load(mut x: Six, caps: [f64; 2]) -> Res<[Vec3; 2]> {
    finite(x.iter().all(|v| v.is_finite()))?;
    for (i, limit) in caps.into_iter().enumerate() {
        cap(&mut x, i, limit);
    }
    let v = |i: usize| Vec3::new(x[i] as f32, x[i + 1] as f32, x[i + 2] as f32).flush_subnormal();
    Ok([v(0), v(3)])
}
// Cholesky on the active principal block. Compliance regularizes redundant axes.
fn solve(mut a: Matrix, mut b: Six, start: usize, end: usize) -> Option<Six> {
    for i in start..end {
        for j in start..=i {
            let mut x = a[i][j];
            for k in start..j {
                x -= a[i][k] * a[j][k];
            }
            if i == j {
                if x <= 0. || !x.is_finite() {
                    return None;
                }
                a[i][i] = sqrt_f64(x);
            } else {
                a[i][j] = x / a[j][j];
                b[i] -= a[i][j] * b[j];
            }
        }
        b[i] /= a[i][i];
    }
    for i in (start..end).rev() {
        for j in i + 1..end {
            b[i] -= a[j][i] * b[j];
        }
        b[i] /= a[i][i];
    }
    Some(b)
}
