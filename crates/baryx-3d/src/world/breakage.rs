//! Solver workers only write lane-local peaks. Retirement is serial and ordered.
use super::*;

#[derive(Default, Clone, Copy)]
pub(super) struct Peak {
    pub enabled: bool,
    force: f32,
    torque: f32,
}
impl Peak {
    pub fn new(d: &JointDesc3d) -> Self {
        Self {
            enabled: d.breakable(),
            ..Self::default()
        }
    }
    pub fn record(&mut self, (linear, angular): (f32, f32), h: f32) {
        let force = flush_subnormal_f32(linear / h);
        let torque = flush_subnormal_f32(angular / h);
        if !force.is_finite() || !torque.is_finite() {
            self.force = f32::INFINITY;
            return;
        }
        self.force = max_f32(self.force, force);
        self.torque = max_f32(self.torque, torque);
    }
    pub fn is_finite(self) -> bool {
        self.force.is_finite() && self.torque.is_finite()
    }
    pub fn collect(self, link: &Link, events: &mut StepEvents) {
        if !self.enabled {
            return;
        }
        let d = link.desc;
        if d.break_force.is_some_and(|f| self.force > f)
            || d.break_torque.is_some_and(|t| self.torque > t)
        {
            events.broken_joints.push(JointBrokenEvent {
                joint_id: link.id,
                body_a: d.body_a,
                body_b: d.body_b,
                force: self.force,
                torque: self.torque,
            });
        }
    }
}

impl<P: WorldPos3> World3dCore<P> {
    pub(super) fn commit_breakage(&mut self) -> Res {
        let events = &mut self.events.broken_joints;
        if events.is_empty() {
            return Ok(());
        }
        events.sort_unstable_by_key(|e| e.joint_id);
        events.dedup_by_key(|e| e.joint_id);
        // A snapshot may still own the pre-break directory. Reuse the
        // previous detached pools, including their generation and heap storage.
        if Arc::strong_count(&self.s.ids) > 1 {
            let mut next = self.spare_ids.take().unwrap_or_default();
            let ids = Arc::make_mut(&mut next);
            // A recovered world can fracture before it has recycled a matching directory.
            ids.overrides.clone_from(&self.s.ids.overrides);
            ids.planes.clone_from(&self.s.ids.planes);
            self.s.ids.compounds.copy_into(&mut ids.compounds);
            self.s.ids.body.copy_into(&mut ids.body);
            self.s.ids.shape.copy_into(&mut ids.shape);
            self.s.ids.joint.copy_into(&mut ids.joint);
            self.s.ids = next;
        }
        for i in 0..self.events.broken_joints.len() {
            let e = self.events.broken_joints[i];
            for id in [e.body_a, e.body_b] {
                self.wake_body(id)?;
                // Finalization credits this entire tick toward sleep. Keep
                // newly unsupported components awake even for a one-tick timeout.
                if let Some(root) = self.islands.island_of(id.index)
                    && let Some((_, _, steps, iters)) = self.islands.state(root)
                {
                    self.islands.set_state(root, true, 0., steps, iters);
                }
            }
            self.unlink(e.body_a, e.body_b);
            Arc::make_mut(&mut self.s.ids)
                .joint
                .free(e.joint_id.index, e.joint_id.generation);
        }
        // Compact once. Keep the order of surviving constraints and preserve
        // suppression if another unbroken link still joins the same bodies.
        let ids = &self.s.ids.joint;
        self.s
            .links
            .retain(|l| ids.is_valid(l.id.index, l.id.generation));
        self.broad.suppressed.clear();
        for l in &self.s.links {
            if !l.desc.collide_connected {
                self.broad
                    .suppressed
                    .push(sorted(l.desc.body_a, l.desc.body_b));
            }
        }
        self.broad.suppressed.sort_unstable();
        self.broad.relink = true;
        self.solver.invalidate_plan();
        Ok(())
    }
}
