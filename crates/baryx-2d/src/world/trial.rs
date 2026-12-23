//! Reusable undo buffers for steps with user callbacks. Topology cannot change
//! during a step. Keep the previous publication until every callback succeeds.
use super::*;
#[derive(Clone, Debug, Default)]
pub(super) struct StepTrial {
    bodies: Vec<BodyData2d>,
    positions: Vec<DVec2>,
    contacts: Vec<ContactRecord2d>,
    joints: Vec<JointRecord2d>,
    passages: Vec<Passage>,
    latches: Vec<hooks::ContactLatch>,
    islands: IslandTracker,
    payloads: Vec<extension::Payload>,
    isolated: Vec<BodyId>,
    wake: Vec<BodyId>,
    events: StepEvents,
    pending: StepEvents,
    moved: Vec<BodyMoveRecord2d>,
    log: DeterminismLog,
}
impl StepTrial {
    fn swap_outputs(&mut self, w: &mut World2d) {
        core::mem::swap(&mut self.events, &mut w.events);
        core::mem::swap(&mut self.moved, &mut w.moved_bodies);
        core::mem::swap(&mut self.log, &mut w.last_log);
    }
}
impl World2d {
    pub(super) fn step_trial(
        &mut self,
        dt: f32,
        scheduler: &dyn TaskScheduler,
        filter: &dyn PureParallelContactFilter,
        hooks: Option<&dyn PhysicsHooks2d>,
        mut positions: Option<WorldPositions<'_>>,
    ) -> Result<(), PhysicsError> {
        let mut t = core::mem::take(&mut self.trial);
        let publication = (
            self.step_index,
            self.epoch,
            self.epoch_kind,
            self.static_bvh_dirty,
            self.dynamic_bvh_dirty,
        );
        t.bodies.clone_from(&self.bodies);
        t.contacts.clone_from(&self.contacts);
        t.joints.clone_from(&self.joints);
        t.passages.clone_from(&self.passages);
        t.latches.clone_from(&self.latches);
        self.islands.copy_into(&mut t.islands);
        copy_events(&self.pending_lifecycle_events, &mut t.pending);
        if let Some(p) = &positions {
            t.positions.clear();
            t.positions.extend_from_slice(p.positions)
        }
        if self.extensions.has_blocks() {
            self.extensions.capture(&mut t.payloads)
        }
        t.isolated.clear();
        t.wake.clear();
        t.swap_outputs(self);
        let result = loop {
            if let Err(e) = self.extensions.begin_trial(&t.payloads) {
                break Err(e);
            }
            for id in &t.wake {
                self.wake_body_internal(id.index as usize)
            }
            let result = self.advance(
                dt,
                scheduler,
                filter,
                hooks,
                positions.as_mut().map(|p| WorldPositions {
                    origin: p.origin,
                    positions: p.positions,
                }),
                &t.isolated,
            );
            if result.is_ok() {
                // An output quarantine can invalidate impulses from earlier passes.
                // A newly actuated sleeping block also needs a fresh awake set.
                // Each retry adds at least one ID to either bounded list.
                let prior = (t.isolated.len(), t.wake.len());
                for &id in &self.extensions.wake_requests {
                    if !t.wake.contains(&id) {
                        t.wake.push(id)
                    }
                }
                for event in &self.events.quarantined {
                    if self.extensions.affected(event.body_id)
                        && !t.isolated.contains(&event.body_id)
                    {
                        t.isolated.push(event.body_id)
                    }
                }
                if prior == (t.isolated.len(), t.wake.len()) {
                    break Ok(());
                }
            }
            self.extensions.abort_trial(&t.payloads);
            self.bodies.clone_from(&t.bodies);
            self.contacts.clone_from(&t.contacts);
            self.joints.clone_from(&t.joints);
            self.passages.clone_from(&t.passages);
            self.latches.clone_from(&t.latches);
            t.islands.copy_into(&mut self.islands);
            copy_events(&t.pending, &mut self.pending_lifecycle_events);
            if let Some(p) = &mut positions {
                p.positions.copy_from_slice(&t.positions)
            }
            self.static_bvh_dirty = true;
            self.rebuild_broadphase(true);
            (
                self.step_index,
                self.epoch,
                self.epoch_kind,
                self.static_bvh_dirty,
                self.dynamic_bvh_dirty,
            ) = publication;
            if result.is_err() {
                break result;
            }
        };
        if result.is_err() {
            t.swap_outputs(self)
        }
        self.trial = t;
        result
    }
}
