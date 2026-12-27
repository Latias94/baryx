//! Reusable undo buffers for steps with user callbacks and transactional pull-stepping.
//! Topology cannot change during a step. Keep the previous publication until every stage succeeds.
use super::*;

#[derive(Clone, Copy, Debug)]
pub(super) struct TrialPublication {
    pub step_index: u64,
    pub prev_substep_h: f32,
    pub epoch: u64,
    pub epoch_kind: QueryEpoch2d,
    pub static_bvh_dirty: bool,
    pub awake_bvh_dirty: bool,
    pub sleeping_bvh_dirty: bool,
}

impl Default for TrialPublication {
    fn default() -> Self {
        Self {
            step_index: 0,
            prev_substep_h: 0.0,
            epoch: 0,
            epoch_kind: QueryEpoch2d::Committed,
            static_bvh_dirty: false,
            awake_bvh_dirty: false,
            sleeping_bvh_dirty: false,
        }
    }
}

#[derive(Clone, Debug, Default)]
pub(super) struct StepTrial {
    pub publication: TrialPublication,
    pub active: Vec<usize>,
    pub unstepped_start_asleep: Vec<u32>,
    pub changed_statics: Vec<usize>,
    pub contacts: Vec<ContactRecord2d>,
    pub passages: Vec<Passage>,
    pub latches: Vec<hooks::ContactLatch>,
    pub islands: IslandTracker,
    pub payloads: Vec<extension::Payload>,
    pub custom: custom::Custom2d,
    pub isolated: Vec<BodyId>,
    pub wake: Vec<BodyId>,
    pub events: StepEvents,
    pub pending: PendingEndEvents,
    pub moved: Vec<BodyMoveRecord2d>,
    pub previous: Vec<DVec2>,
    pub log: DeterminismLog,
}

// The active set can grow after a callback starts. Log newly woken bodies
// before cutting their sleep links and save cold contacts only on migration.
#[derive(Clone, Debug, Default)]
pub(super) struct Undo {
    pub recording: bool,
    pub bodies: Vec<(usize, BodyData2d)>,
    pub positions: Vec<(usize, DVec2)>,
    pub joints: Vec<(usize, JointRecord2d)>,
    pub parked: Vec<ContactRecord2d>,
    pub saved_parked: bool,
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
    pub(super) fn swap_outputs(&mut self, w: &mut World2d) {
        core::mem::swap(&mut self.events, &mut w.events);
        core::mem::swap(&mut self.moved, &mut w.moved_bodies);
        core::mem::swap(&mut self.log, &mut w.last_log);
    }
}

impl World2d {
    pub(super) fn begin_trial_capture(&mut self, previous: &[DVec2]) {
        let mut t = core::mem::take(&mut self.trial);
        t.publication = TrialPublication {
            step_index: self.step_index,
            prev_substep_h: self.prev_substep_h,
            epoch: self.epoch,
            epoch_kind: self.epoch_kind,
            static_bvh_dirty: self.static_bvh_dirty,
            awake_bvh_dirty: self.awake_bvh_dirty,
            sleeping_bvh_dirty: self.sleeping_bvh_dirty,
        };
        t.previous.clear();
        t.previous.extend_from_slice(previous);
        t.active.clone_from(&self.active);
        t.unstepped_start_asleep
            .clone_from(&self.unstepped_start_asleep);
        t.changed_statics.clone_from(&self.changed_statics);
        t.contacts.clone_from(&self.contacts);
        t.passages.clone_from(&self.passages);
        t.latches.clone_from(&self.latches);
        self.islands.copy_into(&mut t.islands);
        t.pending.copy_from(&self.pending_lifecycle_events);
        if self.extensions.has_blocks() {
            self.extensions.capture(&mut t.payloads);
        }
        if self.custom.needs_sync(&t.custom) {
            self.custom.copy_to(&mut t.custom);
        }
        t.isolated.clear();
        t.wake.clear();
        t.swap_outputs(self);
        self.trial = t;
    }

    pub(super) fn begin_trial_attempt(&mut self) -> Result<(), PhysicsError> {
        if self.extensions.has_blocks() {
            self.extensions.begin_trial(&self.trial.payloads)?;
        }
        self.undo.recording = true;
        self.undo.saved_parked = false;
        self.undo.joints.clear();
        self.undo.positions.clear();
        self.undo.bodies.clear();
        for &i in self.active.iter().chain(&self.changed_statics) {
            self.undo.bodies.push((i, self.bodies[i]));
        }
        let wake_len = self.trial.wake.len();
        for wi in 0..wake_len {
            let id = self.trial.wake[wi];
            self.wake_body_internal(id.index as usize);
        }
        Ok(())
    }

    pub(super) fn restore_trial_outputs(&mut self) {
        let mut t = core::mem::take(&mut self.trial);
        t.swap_outputs(self);
        self.trial = t;
    }

    pub(super) fn collect_trial_retries(&mut self) -> bool {
        // An output quarantine can invalidate impulses from earlier passes.
        // A newly actuated sleeping block also needs a fresh awake set.
        // Each retry adds at least one ID to either bounded list.
        let prior = (self.trial.isolated.len(), self.trial.wake.len());
        for &id in &self.extensions.wake_requests {
            if !self.trial.wake.contains(&id) {
                self.trial.wake.push(id);
            }
        }
        for event in &self.events.quarantined {
            if (self.extensions.affected(event.body_id) || self.custom.affected(event.body_id))
                && !self.trial.isolated.contains(&event.body_id)
            {
                self.trial.isolated.push(event.body_id);
            }
        }
        prior != (self.trial.isolated.len(), self.trial.wake.len())
    }

    pub(super) fn abort_trial_attempt(
        &mut self,
        positions: Option<WorldPositions<'_>>,
        restore_outputs: bool,
    ) -> Result<(), PhysicsError> {
        let was_recording = core::mem::replace(&mut self.undo.recording, false);
        let mut t = core::mem::take(&mut self.trial);
        let rollback = if was_recording && self.extensions.has_blocks() {
            self.extensions.abort_trial(&t.payloads)
        } else {
            Ok(())
        };
        if t.custom.needs_sync(&self.custom) {
            t.custom.copy_to(&mut self.custom);
        }
        self.active.clone_from(&t.active);
        self.unstepped_start_asleep
            .clone_from(&t.unstepped_start_asleep);
        self.changed_statics.clone_from(&t.changed_statics);
        self.dense.clear();
        self.solver_scratch.body_to_encoded.clear();
        self.wake_queue.clear();
        self.joint_topology_len = None;
        self.contacts.clone_from(&t.contacts);
        self.passages.clone_from(&t.passages);
        self.latches.clone_from(&t.latches);
        t.islands.copy_into(&mut self.islands);
        self.pending_lifecycle_events.copy_from(&t.pending);
        if let Some(world) = positions {
            world.previous.clone_from(&t.previous);
            for &(i, v) in self.undo.positions.iter().rev() {
                world.positions[i] = v;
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
        let pub_state = t.publication;
        self.step_index = pub_state.step_index;
        self.prev_substep_h = pub_state.prev_substep_h;
        self.epoch = pub_state.epoch;
        self.epoch_kind = pub_state.epoch_kind;
        self.static_bvh_dirty = pub_state.static_bvh_dirty;
        self.awake_bvh_dirty = pub_state.awake_bvh_dirty;
        self.sleeping_bvh_dirty = pub_state.sleeping_bvh_dirty;
        if restore_outputs {
            t.swap_outputs(self);
        }
        self.trial = t;
        rollback
    }

    pub(super) fn step_trial(
        &mut self,
        dt: f32,
        scheduler: &dyn TaskScheduler,
        filter: Option<&dyn PureParallelContactFilter>,
        hooks: Option<&dyn PhysicsHooks2d>,
        mut positions: Option<WorldPositions<'_>>,
    ) -> Result<(), PhysicsError> {
        self.begin_trial_capture(positions.as_ref().map_or(&[], |p| p.previous.as_slice()));
        loop {
            if let Err(e) = self.begin_trial_attempt() {
                self.restore_trial_outputs();
                break Err(e);
            }
            let isolated = core::mem::take(&mut self.trial.isolated);
            let result = self.advance(
                dt,
                scheduler,
                filter,
                hooks,
                positions.as_mut().map(WorldPositions::borrow),
                &isolated,
            );
            self.trial.isolated = isolated;
            if result.is_ok() && !self.collect_trial_retries() {
                self.undo.recording = false;
                break Ok(());
            }
            let is_err = result.is_err();
            if let Err(err) =
                self.abort_trial_attempt(positions.as_mut().map(WorldPositions::borrow), is_err)
            {
                if !is_err {
                    self.restore_trial_outputs();
                }
                break Err(err);
            }
            if is_err {
                break result;
            }
        }
    }
}
