//! Solver workers only write lane-local peaks. Retirement is serial and ordered.
use super::*;

#[derive(Default, Clone, Copy)]
pub(super) struct Peak {
    pub enabled: bool,
    force: f64,
    torque: f64,
    force_impulse: f64,
    torque_impulse: f64,
    h: f32,
}
impl Peak {
    pub fn new(d: &JointDesc3d) -> Self {
        Self {
            enabled: d.breakable(),
            ..Self::default()
        }
    }
    pub fn record(&mut self, (linear, angular): (f64, f64), h: f32) {
        self.h = h;
        if !linear.is_finite() || !angular.is_finite() {
            self.force = f64::INFINITY;
            return;
        }
        let force = linear / f64::from(h);
        let torque = angular / f64::from(h);
        if force > self.force {
            self.force = force;
            self.force_impulse = linear;
        }
        if torque > self.torque {
            self.torque = torque;
            self.torque_impulse = angular;
        }
    }
    // A saturated actuator clamps in f32 impulse units. Its rounded ceiling
    // is admissible even if division by the lane step rounds upwards.
    fn exceeds(self, value: f64, impulse: f64, limit: f32) -> bool {
        let rounded = limit * self.h;
        let exact = f64::from(limit) * f64::from(self.h);
        value > f64::from(limit)
            && impulse
                > if rounded.is_finite() {
                    baryx_foundation::math::max_f64(exact, f64::from(rounded))
                } else {
                    exact
                }
    }
    fn exceeds_force(self, limit: f32) -> bool {
        self.exceeds(self.force, self.force_impulse, limit)
    }
    fn exceeds_torque(self, limit: f32) -> bool {
        self.exceeds(self.torque, self.torque_impulse, limit)
    }
    pub fn is_finite(self) -> bool {
        self.force.is_finite() && self.torque.is_finite()
    }
    pub fn collect(self, link: &Link, events: &mut StepEvents) {
        if !self.enabled {
            return;
        }
        let d = link.desc;
        if d.break_force.is_some_and(|f| self.exceeds_force(f))
            || d.break_torque.is_some_and(|t| self.exceeds_torque(t))
        {
            events.broken_joints.push(JointBrokenEvent {
                joint_id: link.id,
                body_a: d.body_a,
                body_b: d.body_b,
                force: min_f64(self.force, f64::from(f32::MAX)) as f32,
                torque: min_f64(self.torque, f64::from(f32::MAX)) as f32,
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
            let mut next = self.spare_ids[0]
                .take()
                .or_else(|| self.spare_ids[1].take())
                .unwrap_or_default();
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
