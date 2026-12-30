//! Map connected solver rows to a common substep count and iteration count.
use super::*;

type Budget = (u32, u32);

#[derive(Clone, Debug, Default)]
pub(crate) struct SolveGroups2d {
    parents: Vec<usize>,
    pub(super) by_dense: Vec<Budget>,
    pub(super) budgets: Vec<Budget>,
    results: Vec<(BodyState2d, f32)>,
    warm: Vec<[u8; 32]>,
}

impl SolveGroups2d {
    fn root(&mut self, mut i: usize) -> usize {
        while self.parents[i] != i {
            self.parents[i] = self.parents[self.parents[i]];
            i = self.parents[i];
        }
        i
    }
    fn join(&mut self, a: usize, b: usize) {
        let a = self.root(a);
        let b = self.root(b);
        self.parents[a.max(b)] = a.min(b);
    }
}

impl<P: WorldPos2> World2dCore<P> {
    pub(super) fn plan_solve_groups(&mut self) {
        let base = (
            self.config.extra_substeps,
            self.config.extra_solver_iterations,
        );
        let g = &mut self.solver_scratch.groups;
        g.budgets.clear();
        g.warm.clear();
        let request = |i: usize| {
            let b = &self.bodies[i];
            (
                base.0.max(u32::from(b.extra_substeps)),
                base.1.max(u32::from(b.extra_solver_iterations)),
            )
        };
        if !self.active.iter().any(|&i| request(i) != base) {
            return;
        }
        let n = self.active.len();
        g.parents.clear();
        g.parents.extend(0..n);
        g.by_dense.clear();
        g.by_dense.resize(n, base);
        g.results.resize(n, Default::default());
        // Sleeping connectivity excludes speculative contacts and kinematics.
        // Both still synchronize solver clocks. Static anchors never join islands.
        for d in 0..n {
            let root = self.islands.island_root(d as u32);
            if root != u32::MAX {
                g.join(d, root as usize);
            }
        }
        let dense = |id: BodyId| {
            let i = id.index as usize;
            let d = *self.dense.get(i)? as usize;
            (self.active.get(d) == Some(&i) && !self.bodies[i].quarantined).then_some(d)
        };
        let mut join = |a, b| {
            if let (Some(a), Some(b)) = (dense(a), dense(b)) {
                g.join(a, b);
            }
        };
        for c in &self.contacts {
            if !c.is_sensor && c.has_manifold && c.manifold.point_count != 0 {
                join(c.body_a, c.body_b);
            }
        }
        for &ji in &self.active_joints {
            let j = &self.joints[ji].desc;
            if !matches!(j.kind, JointKind2d::Filter) {
                join(j.body_a, j.body_b);
            }
        }
        self.custom
            .visit_solve_edges(&self.body_ids, &self.bodies, &mut join, dense);
        for (d, &i) in self.active.iter().enumerate() {
            let r = g.root(d);
            let key = request(i);
            let old = &mut g.by_dense[r];
            *old = (old.0.max(key.0), old.1.max(key.1));
        }
        for d in 0..n {
            let root = g.root(d);
            let key = g.by_dense[root];
            g.by_dense[d] = key;
            if d == root && key != base {
                g.budgets.push(key);
            }
        }
        g.budgets.sort_unstable();
        g.budgets.dedup();
    }

    // Reuse the same SIMD packer and scratch for every distinct budget. Retain
    // only the integrated rows and their CCD travel until all groups finish.
    pub(super) fn save_group(&mut self, digest: [u8; 32]) {
        let s = &mut self.solver_scratch;
        if self.config.enable_determinism_log {
            s.groups.warm.push(digest);
        }
        for (d, &i) in self.active.iter().enumerate() {
            let enc = s.body_to_encoded[i];
            let j = decode_state_index(enc);
            if is_dynamic_state(enc) {
                s.groups.results[d] = (s.awake_states[j], s.awake_travel[j]);
            } else if enc != STATIC_DUMMY_ENCODED {
                s.groups.results[d] = (s.readonly_states[j], s.readonly_travel[j]);
            }
        }
    }

    pub(super) fn merge_solve_groups(
        &mut self,
        digest: [u8; 32],
        scheduler: &dyn TaskScheduler,
    ) -> Result<[u8; 32], PhysicsError> {
        let Some(&(extra, _)) = self.solver_scratch.groups.budgets.last() else {
            return Ok(digest);
        };
        self.profile.substeps = self.config.substeps + extra;
        self.save_group(digest);
        // Restore canonical active order for CCD, sleep, events and debug drawing.
        self.build_constraint_graph_and_states(false, scheduler, None)?;
        let s = &mut self.solver_scratch;
        self.profile.awake_bodies = s.dynamic_awake_bodies.len();
        s.awake_travel.resize(s.awake_states.len(), 0.);
        s.readonly_travel.resize(s.readonly_states.len(), 0.);
        for (d, &i) in self.active.iter().enumerate() {
            let enc = s.body_to_encoded[i];
            let j = decode_state_index(enc);
            if is_dynamic_state(enc) {
                (s.awake_states[j], s.awake_travel[j]) = s.groups.results[d];
            } else if enc != STATIC_DUMMY_ENCODED {
                (s.readonly_states[j], s.readonly_travel[j]) = s.groups.results[d];
            }
        }
        if self.config.enable_determinism_log {
            let mut hash = CanonicalHasher::new("baryx.stage2d.groups.v1");
            for bytes in &s.groups.warm {
                for &byte in bytes {
                    hash.push_u32(u32::from(byte));
                }
            }
            return Ok(hash.finalize());
        }
        Ok(digest)
    }
}
