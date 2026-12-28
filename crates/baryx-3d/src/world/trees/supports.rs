//! Live ABA endpoints for ordered custom blocks.
use super::*;

impl TreeStep {
    pub(super) fn add_load(&mut self, arm: Vec3, p: Vec3, t: Vec3) -> Res {
        let Self::Coupled(target) = self else {
            return Err(BAD);
        };
        let m = t + arm.cross(p);
        finite(m.is_finite())?;
        for (x, v) in target.iter_mut().zip([m.x, m.y, m.z, p.x, p.y, p.z]) {
            *x += v as f64;
        }
        Ok(())
    }
}

// A block can fail after an earlier row has scattered. Save just the affected
// trees, independently of the pose integrator's whole-substep checkpoints.
#[derive(Default)]
pub(super) struct SupportTrial {
    trees: Vec<(usize, TreeStep, usize)>,
    states: Vec<crate::articulation::State>,
    stops: Vec<[f64; 6]>,
}
impl<P: WorldPos3> Trees<P> {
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
    pub(in crate::world) fn checkpoint_support_body(
        &mut self,
        links: &[(usize, ArticulationLinkId)],
        i: usize,
        states: &[BodyState3d],
    ) {
        if self.rigid_checkpoints.is_empty() {
            self.rigid_checkpoints.resize(states.len(), None);
        }
        self.rigid_checkpoints[i].get_or_insert(states[i]);
        let mut prev = None;
        for &(tree, _) in links {
            if prev != Some(tree) {
                self.support_pairs.push((tree, i));
                prev = Some(tree);
            }
        }
    }
    pub(in crate::world) fn checkpoint_supports(&mut self, links: &[(usize, ArticulationLinkId)]) {
        let save = &mut self.support_trial;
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
        let save = &self.support_trial;
        for &(i, target, start) in &save.trees {
            let model = &mut self.entries[i].tree;
            let end = start + model.link_count();
            model.states.copy_from_slice(&save.states[start..end]);
            model.rnea_f.copy_from_slice(&save.stops[start..end]);
            self.targets[i] = target;
        }
    }
    pub(in crate::world) fn support_velocity(&self, i: usize, link: usize) -> Res<SpatialVec6> {
        let model = &self.entries[i].tree;
        let mut velocity = model.link_velocity(link)?;
        let arm = model.link_world_pose(link)?.q.rotate(model.links[link].com);
        velocity.linear += velocity.angular.cross(arm);
        Ok(velocity)
    }
    pub(in crate::world) fn scatter_support(
        &mut self,
        i: usize,
        link: usize,
        j: Vec3,
        k: Vec3,
    ) -> Res {
        finite(j.is_finite() && k.is_finite())?;
        if j == Vec3::ZERO && k == Vec3::ZERO {
            return Ok(());
        }
        let model = &mut self.entries[i].tree;
        let pose = model.link_world_pose(link)?;
        let arm = pose.q.rotate(model.links[link].com);
        model.apply_contact_impulse((link, pose.p), None, j, k + arm.cross(j))?;
        self.targets[i].add_load((pose.p - model.link_world_pose(0)?.p) + arm, j, k)
    }
}
