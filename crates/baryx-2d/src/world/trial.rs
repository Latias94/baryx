//! Reusable undo buffers for steps with user callbacks. Topology cannot change
//! during a step. Keep the previous publication until every callback succeeds.
use super::*;
#[derive(Clone, Debug, Default)]
pub(super) struct StepTrial {
    active: Vec<usize>,
    changed_statics: Vec<usize>,
    contacts: Vec<ContactRecord2d>,
    passages: Vec<Passage>,
    latches: Vec<hooks::ContactLatch>,
    islands: IslandTracker,
    payloads: Vec<extension::Payload>,
    custom: custom::Custom2d,
    isolated: Vec<BodyId>,
    wake: Vec<BodyId>,
    events: StepEvents,
    pending: PendingEndEvents,
    moved: Vec<BodyMoveRecord2d>,
    log: DeterminismLog,
}
// The active set can grow after a callback starts. Log newly woken bodies
// before cutting their sleep links and save cold contacts only on migration.
#[derive(Clone, Debug, Default)]
pub(super) struct Undo {
    pub recording: bool,
    pub bodies: Vec<(usize, BodyData2d)>,
    pub positions: Vec<(usize, DVec2)>,
    pub joints: Vec<(usize, JointRecord2d)>,
    parked: Vec<ContactRecord2d>,
    saved_parked: bool,
}
impl Undo {
    pub fn save_parked(&mut self, contacts: &[ContactRecord2d]) {
        if self.recording && !self.saved_parked {
            self.parked.clear();
            self.parked.extend_from_slice(contacts);
            self.saved_parked = true;
        }
    }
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
        filter: Option<&dyn PureParallelContactFilter>,
        hooks: Option<&dyn PhysicsHooks2d>,
        mut positions: Option<WorldPositions<'_>>,
    ) -> Result<(), PhysicsError> {
        let mut t = core::mem::take(&mut self.trial);
        let publication = (
            self.step_index,
            self.prev_substep_h,
            self.epoch,
            self.epoch_kind,
            self.static_bvh_dirty,
            self.awake_bvh_dirty,
            self.sleeping_bvh_dirty,
        );
        t.active.clone_from(&self.active);
        t.changed_statics.clone_from(&self.changed_statics);
        t.contacts.clone_from(&self.contacts);
        t.passages.clone_from(&self.passages);
        t.latches.clone_from(&self.latches);
        self.islands.copy_into(&mut t.islands);
        t.pending.copy_from(&self.pending_lifecycle_events);
        if self.extensions.has_blocks() {
            self.extensions.capture(&mut t.payloads)
        }
        if !self.custom.is_empty() {
            self.custom.copy_to(&mut t.custom);
        }
        t.isolated.clear();
        t.wake.clear();
        t.swap_outputs(self);
        let result = loop {
            if let Err(e) = self.extensions.begin_trial(&t.payloads) {
                break Err(e);
            }
            self.undo.recording = true;
            self.undo.saved_parked = false;
            self.undo.joints.clear();
            self.undo.positions.clear();
            self.undo.bodies.clear();
            for &i in self.active.iter().chain(&self.changed_statics) {
                self.undo.bodies.push((i, self.bodies[i]));
            }
            for id in &t.wake {
                self.wake_body_internal(id.index as usize)
            }
            let result = self.advance(
                dt,
                scheduler,
                filter,
                hooks,
                positions.as_mut().map(WorldPositions::borrow),
                &t.isolated,
            );
            self.undo.recording = false;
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
                    if (self.extensions.affected(event.body_id)
                        || self.custom.affected(event.body_id))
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
            if !t.custom.is_empty() || !self.custom.is_empty() {
                t.custom.copy_to(&mut self.custom);
            }
            self.active.clone_from(&t.active);
            self.changed_statics.clone_from(&t.changed_statics);
            self.dense.clear();
            self.solver_scratch.body_to_encoded.clear();
            self.wake_queue.clear();
            self.contacts.clone_from(&t.contacts);
            self.passages.clone_from(&t.passages);
            self.latches.clone_from(&t.latches);
            t.islands.copy_into(&mut self.islands);
            self.pending_lifecycle_events.copy_from(&t.pending);
            if let Some(p) = &mut positions {
                for &(i, v) in &self.undo.positions {
                    p.positions[i] = v;
                }
            }
            for &(i, v) in self.undo.bodies.iter().rev() {
                self.bodies[i] = v;
            }
            for &(i, v) in self.undo.joints.iter().rev() {
                self.joints[i] = v;
            }
            if self.undo.saved_parked {
                self.sleeping_contacts.clone_from(&self.undo.parked);
            }
            self.static_bvh_dirty = true;
            self.sleeping_bvh_dirty = true;
            self.joints_dirty = true;
            self.awake_bvh_dirty = true;
            self.rebuild_broadphase();
            (
                self.step_index,
                self.prev_substep_h,
                self.epoch,
                self.epoch_kind,
                self.static_bvh_dirty,
                self.awake_bvh_dirty,
                self.sleeping_bvh_dirty,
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
