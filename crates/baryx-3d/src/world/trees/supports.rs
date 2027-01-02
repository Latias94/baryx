//! Live ABA endpoints for ordered custom blocks.
use super::*;

impl TreeStep {
    pub(super) fn add_load(&mut self, link: Vec3, root: Vec3, arm: Vec3, p: Vec3, t: Vec3) -> Res {
        let Self::Coupled(target) = self else {
            return Err(BAD);
        };
        let arm = (DVec3::from(link) - DVec3::from(root)).offset(arm);
        let p = DVec3::from(p);
        let m = DVec3::from(t) + arm.cross(p);
        finite(m.is_finite())?;
        for (x, v) in target.iter_mut().zip([m.x, m.y, m.z, p.x, p.y, p.z]) {
            *x += v;
        }
        Ok(())
    }
}

// A block can fail after an earlier row has scattered. Save just the affected
// trees, independently of the pose integrator's whole-substep checkpoints.
#[derive(Default)]
pub(super) struct CouplingTransaction {
    pub(super) response: coupling::response::ResponseScratch,
    // One dense union-find covers tree indices followed by awake and late
    // rigid indices. The first write retains the incoming rigid state.
    parent: Vec<usize>,
    // Late wakes can migrate into a different dense order before CCD.
    published: Vec<usize>,
    pub(super) restored: Vec<usize>,
    failed: Vec<bool>,
    body_failed: Vec<bool>,
    any_body_failed: bool,
    tree_count: usize,
    pub(super) rigid: Vec<Option<BodyState3d>>,
    trees: Vec<(usize, TreeStep, usize)>,
    states: Vec<crate::articulation::State>,
    stops: Vec<[f64; 6]>,
}
impl CouplingTransaction {
    pub(super) fn clear(&mut self) {
        self.tree_count = 0;
        self.parent.clear();
        self.published.clear();
        self.restored.clear();
        self.failed.clear();
        self.body_failed.clear();
        self.any_body_failed = false;
        self.rigid.clear();
    }
    fn root(&mut self, mut i: usize) -> usize {
        while self.parent[i] != i {
            self.parent[i] = self.parent[self.parent[i]];
            i = self.parent[i];
        }
        i
    }
    pub(super) fn publish_late(&mut self, start: usize, index: usize) {
        if self.published.is_empty() {
            self.published.extend(0..start);
        }
        self.published.push(index);
    }
    fn join(&mut self, a: usize, b: usize) {
        let a = self.root(a);
        let b = self.root(b);
        self.parent[a.max(b)] = a.min(b);
    }
    pub(super) fn begin(
        &mut self,
        trees: usize,
        bodies: usize,
        rows: impl Iterator<Item = [End; 2]>,
        rigid_edges: impl Iterator<Item = (usize, usize)>,
        custom: &Custom,
        step: u32,
    ) {
        self.clear();
        self.tree_count = trees;
        self.parent.extend(0..trees + bodies);
        self.failed.resize(trees, false);
        self.body_failed.resize(bodies, false);
        self.rigid.resize(bodies, None);
        for ends in rows {
            let ids = ends.map(|end| match end {
                End::Link { tree, .. } => Some(tree),
                End::Body { index: Some(i), .. } if end.is_movable() => Some(trees + i),
                _ => None,
            });
            if let [Some(a), Some(b)] = ids {
                self.join(a, b);
            }
        }
        for (a, b) in rigid_edges {
            if a < bodies && b < bodies {
                self.join(trees + a, trees + b);
            }
        }
        for (tree, body) in custom.coupled_bodies(step) {
            if tree < trees && body < bodies {
                self.join(tree, trees + body);
            }
        }
        for i in 0..self.parent.len() {
            self.parent[i] = self.root(i);
        }
    }
    pub(super) fn snapshot_coupled_rigid(&mut self, states: &[BodyState3d]) {
        let trees = self.tree_count;
        for (i, &state) in states.iter().enumerate() {
            if i < self.rigid.len() && self.parent[trees + i] < trees {
                self.rigid[i].get_or_insert(state);
            }
        }
    }
    pub(super) fn any_body_failed(&self) -> bool {
        self.any_body_failed
    }
    pub(super) fn body_failed(&self, i: usize) -> bool {
        self.body_failed.get(i).copied().unwrap_or(false)
    }
    pub(super) fn restore_failed_bodies(&self, states: &mut [BodyState3d]) {
        if !self.any_body_failed {
            return;
        }
        for (i, saved) in self.rigid.iter().enumerate() {
            if self.body_failed.get(i).copied().unwrap_or(false)
                && let Some(v) = saved
            {
                let index = self.published.get(i).copied().unwrap_or(i);
                if index < states.len() {
                    states[index] = *v;
                }
            }
        }
    }
    pub(super) fn blocked(&self, tree: usize) -> bool {
        self.failed.get(tree).copied().unwrap_or(false)
    }
    pub(super) fn failed_slice(&self) -> &[bool] {
        &self.failed
    }
    pub(super) fn rollback<P: WorldPos3>(
        &mut self,
        tree: usize,
        entries: &mut [Entry<P>],
        states: &mut [BodyState3d],
        late: &mut [(BodyId, BodyState3d, u32)],
    ) {
        if tree >= self.tree_count {
            return;
        }
        let root = self.parent[tree];
        for (i, e) in entries.iter_mut().enumerate() {
            if self.parent[i] == root {
                self.failed[i] = true;
                if !e.quarantined {
                    e.tree.restore_step_checkpoint();
                    e.tree.rnea_f.fill([0.; 6]);
                }
            }
        }
        self.response.invalidate_and_refresh(entries);
        for (i, saved) in self.rigid.iter().enumerate() {
            if self.parent[self.tree_count + i] == root
                && let Some(v) = saved
            {
                self.body_failed[i] = true;
                self.any_body_failed = true;
                let index = self.published.get(i).copied().unwrap_or(i);
                if index < states.len() {
                    states[index] = *v;
                    self.restored.push(index);
                } else if let Some(x) = late.get_mut(i - states.len()) {
                    x.1 = *v;
                }
            }
        }
    }
}
impl<P: WorldPos3> Trees<P> {
    pub(in crate::world) fn support_blocked(&self, i: usize) -> bool {
        self.transaction.blocked(i)
    }
    pub(in crate::world) fn support_awake(&self, i: usize) -> bool {
        !self.entries[i].sleeping && !self.entries[i].quarantined
    }
    pub(in crate::world) fn support_live(&self, i: usize) -> bool {
        !self.entries[i].quarantined
    }
    pub(in crate::world) fn support_steps(&self, i: usize) -> u32 {
        self.entries[i].steps
    }
    pub(in crate::world) fn raise_support_steps(&mut self, i: usize, steps: u32) -> bool {
        let e = &mut self.entries[i];
        if e.steps >= steps {
            return false;
        }
        e.steps = steps;
        e.h = self.dt / steps as f32;
        self.steps = self.steps.max(steps);
        true
    }
    // A later ABA failure rolls the entire substep back for this tree. Share
    // the first rigid checkpoint with ordinary contacts on the same body.
    pub(in crate::world) fn checkpoint_support_body(&mut self, i: usize, states: &[BodyState3d]) {
        self.transaction.rigid[i].get_or_insert(states[i]);
    }
    pub(in crate::world) fn checkpoint_supports(&mut self, links: &[(usize, ArticulationLinkId)]) {
        let save = &mut self.transaction;
        save.trees.clear();
        save.states.clear();
        save.stops.clear();
        for &(i, _) in links {
            if save.trees.last().is_some_and(|x| x.0 == i) {
                continue;
            }
            let model = &self.entries[i].tree;
            save.trees.push((i, self.targets[i], save.states.len()));
            save.states.extend_from_slice(&model.states);
            save.stops.extend_from_slice(&model.rnea_f);
        }
    }
    pub(in crate::world) fn restore_supports(&mut self) {
        self.transaction.response.invalidate();
        let save = &self.transaction;
        for &(i, target, start) in &save.trees {
            let model = &mut self.entries[i].tree;
            let end = start + model.link_count();
            model.states.copy_from_slice(&save.states[start..end]);
            model.rnea_f.copy_from_slice(&save.stops[start..end]);
            self.targets[i] = target;
        }
    }
}
