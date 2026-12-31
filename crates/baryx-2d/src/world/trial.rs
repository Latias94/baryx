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
    pub pending_sleep: Vec<BodyId>,
    pub unstepped_start_asleep: Vec<u32>,
    pub changed_statics: Vec<usize>,
    pub contacts: Vec<ContactRecord2d>,
    pub candidate_pairs: Vec<(u32, u32)>,
    pub passages: Vec<Passage>,
    pub latches: Vec<hooks::ContactLatch>,
    pub islands: ActiveIslands,
    pub custom: custom::Custom2d,
    pub isolated: Vec<BodyId>,
    attempts: u8,
    pub events: StepEvents,
    pub pending: PendingEndEvents,
    pub moved: Vec<BodyMoveRecord2d>,
    pub profile: StepProfile2d,

    pub log: DeterminismLog,
}

// The active set can grow after a callback starts. Log newly woken bodies
// before cutting their sleep links and save cold contacts only on migration.
#[derive(Clone, Debug, Default)]
pub(super) struct Undo {
    pub recording: bool,
    pub bodies: Vec<(usize, BodyData2d)>,
    pub positions: Vec<(usize, precision::PoseHistory2d)>,
    pub joints: Vec<(usize, JointRecord2d)>,
    pub parked: Vec<ContactRecord2d>,
    pub saved_parked: bool,
    pending_contact_wake: bool,
}

impl Undo {
    pub fn try_reserve(
        &mut self,
        bodies: usize,
        pairs: usize,
        joints: usize,
    ) -> Result<(), PhysicsError> {
        let cap = PhysicsError::CapacityExceeded;
        self.bodies
            .try_reserve(bodies.saturating_sub(self.bodies.len()))
            .map_err(|_| cap)?;
        self.positions
            .try_reserve(bodies.saturating_sub(self.positions.len()))
            .map_err(|_| cap)?;
        self.joints
            .try_reserve(joints.saturating_sub(self.joints.len()))
            .map_err(|_| cap)?;
        self.parked
            .try_reserve(pairs.saturating_sub(self.parked.len()))
            .map_err(|_| cap)
    }

    pub fn save_parked(&mut self, contacts: &[ContactRecord2d]) {
        if self.recording && !self.saved_parked {
            self.parked.clear();
            self.parked.extend_from_slice(contacts);
            self.saved_parked = true;
        }
    }
}

impl StepTrial {
    pub(super) fn try_reserve(
        &mut self,
        bodies: usize,
        pairs: usize,
        joints: usize,
    ) -> Result<(), PhysicsError> {
        let cap = PhysicsError::CapacityExceeded;
        let res = |v: &mut Vec<usize>, n: usize| {
            v.try_reserve(n.saturating_sub(v.len())).map_err(|_| cap)
        };
        res(&mut self.active, bodies)?;
        res(&mut self.changed_statics, bodies)?;
        self.pending_sleep
            .try_reserve(bodies.saturating_sub(self.pending_sleep.len()))
            .map_err(|_| cap)?;
        self.unstepped_start_asleep
            .try_reserve(bodies.saturating_sub(self.unstepped_start_asleep.len()))
            .map_err(|_| cap)?;
        self.contacts
            .try_reserve(pairs.saturating_sub(self.contacts.len()))
            .map_err(|_| cap)?;
        self.candidate_pairs
            .try_reserve(pairs.saturating_sub(self.candidate_pairs.len()))
            .map_err(|_| cap)?;
        self.passages
            .try_reserve(pairs.saturating_sub(self.passages.len()))
            .map_err(|_| cap)?;
        self.latches
            .try_reserve(pairs.saturating_sub(self.latches.len()))
            .map_err(|_| cap)?;
        self.islands.try_reserve_snapshot_fields(bodies)?;
        self.isolated
            .try_reserve(bodies.saturating_sub(self.isolated.len()))
            .map_err(|_| cap)?;
        self.events
            .contacts
            .try_reserve(pairs.saturating_sub(self.events.contacts.len()))
            .map_err(|_| cap)?;
        self.events
            .sensors
            .try_reserve(pairs.saturating_sub(self.events.sensors.len()))
            .map_err(|_| cap)?;
        self.events
            .quarantined
            .try_reserve(bodies.saturating_sub(self.events.quarantined.len()))
            .map_err(|_| cap)?;
        self.events
            .broken_joints
            .try_reserve(joints.saturating_sub(self.events.broken_joints.len()))
            .map_err(|_| cap)?;
        self.pending.try_reserve(pairs)?;
        self.moved
            .try_reserve(bodies.saturating_sub(self.moved.len()))
            .map_err(|_| cap)
    }

    pub(super) fn swap_outputs(&mut self, w: &mut World2dCore<impl WorldPos2>) {
        core::mem::swap(&mut self.events, &mut w.events);
        core::mem::swap(&mut self.moved, &mut w.moved_bodies);
        core::mem::swap(&mut self.log, &mut w.last_log);
    }
}

impl<Pos: WorldPos2> storage::World2d<Pos> {
    pub(super) fn trial_mut(&mut self) -> &mut StepTrial {
        self.trial
            .get_or_insert_with(|| alloc::boxed::Box::new(StepTrial::default()))
    }

    fn take_trial(&mut self) -> alloc::boxed::Box<StepTrial> {
        self.trial
            .take()
            .unwrap_or_else(|| alloc::boxed::Box::new(StepTrial::default()))
    }

    pub(super) fn begin_trial_capture(&mut self) {
        let mut t = self.take_trial();
        t.publication = TrialPublication {
            step_index: self.step_index,
            prev_substep_h: self.prev_substep_h,
            epoch: self.epoch,
            epoch_kind: self.epoch_kind,
            static_bvh_dirty: self.static_bvh_dirty,
            awake_bvh_dirty: self.awake_bvh_dirty,
            sleeping_bvh_dirty: self.sleeping_bvh_dirty,
        };

        t.active.clone_from(&self.active);
        t.pending_sleep.clone_from(&self.pending_sleep);
        t.unstepped_start_asleep
            .clone_from(&self.unstepped_start_asleep);
        t.changed_statics.clone_from(&self.changed_statics);
        t.contacts.clone_from(&self.contacts);
        t.candidate_pairs.clone_from(&self.candidate_pairs);
        t.passages.clone_from(&self.passages);
        t.latches.clone_from(&self.latches);
        self.islands.copy_into(&mut t.islands);
        t.pending.copy_from(&self.pending_lifecycle_events);
        t.profile = self.profile.clone();
        if self.custom.needs_sync(&t.custom) {
            self.custom.copy_to(&mut t.custom);
        }
        t.isolated.clear();
        t.attempts = 0;
        t.swap_outputs(self);
        self.trial = Some(t);
    }

    const MAX_TRIAL_ATTEMPTS: u8 = 5;

    pub(super) fn begin_trial_attempt(&mut self) -> Result<(), PhysicsError> {
        // One initial attempt plus four cascading quarantine retries. Both push
        // and pull callers restore the captured publication on exhaustion.
        if self.trial_mut().attempts >= Self::MAX_TRIAL_ATTEMPTS {
            return Err(PhysicsError::NonFinite);
        }
        self.trial_mut().attempts += 1;
        self.undo.recording = true;
        self.undo.pending_contact_wake = self.pending_contact_wake;
        self.undo.saved_parked = false;
        self.undo.joints.clear();
        self.undo.positions.clear();
        self.undo.bodies.clear();
        for &i in self.active.iter().chain(&self.changed_statics) {
            self.undo.bodies.push((i, self.bodies[i]));
        }
        Ok(())
    }

    pub(super) fn restore_trial_outputs(&mut self) {
        let mut t = self.take_trial();
        t.swap_outputs(self);
        self.profile = t.profile.clone();
        self.trial = Some(t);
    }

    pub(super) fn collect_trial_retries(&mut self) -> bool {
        // An output quarantine can invalidate impulses from earlier passes.
        let mut t = self.take_trial();
        let prior = t.isolated.len();
        for event in &self.events.quarantined {
            if self.custom.affected(event.body_id) && !t.isolated.contains(&event.body_id) {
                t.isolated.push(event.body_id);
            }
        }
        let changed = prior != t.isolated.len();
        self.trial = Some(t);
        changed
    }

    pub(super) fn abort_trial_attempt(
        &mut self,
        restore_outputs: bool,
    ) -> Result<(), PhysicsError> {
        self.undo.recording = false;
        let mut t = self.take_trial();
        if t.custom.needs_sync(&self.custom) {
            t.custom.copy_to(&mut self.custom);
        }
        self.pending_contact_wake = self.undo.pending_contact_wake;
        self.reset_active_indices();
        self.active.clone_from(&t.active);
        self.pending_sleep.clone_from(&t.pending_sleep);
        self.unstepped_start_asleep
            .clone_from(&t.unstepped_start_asleep);
        self.changed_statics.clone_from(&t.changed_statics);

        self.wake_queue.clear();
        self.joint_topology_len = None;
        self.contacts.clone_from(&t.contacts);
        self.candidate_pairs.clone_from(&t.candidate_pairs);
        self.passages.clone_from(&t.passages);
        self.latches.clone_from(&t.latches);
        t.islands.copy_into(&mut self.islands);
        self.pending_lifecycle_events.copy_from(&t.pending);
        for &(i, v) in self.undo.positions.iter().rev() {
            *self.bodies.history_mut(i) = v;
        }
        for &(i, v) in self.undo.bodies.iter().rev() {
            if self.bodies[i].awake == v.awake && self.bodies[i].quarantined == v.quarantined {
                if v.awake && self.bodies[i].island_root != v.island_root {
                    self.bodies.set_awake_root(i, v.island_root);
                }
                self.bodies[i] = v;
            } else if let Some(slot) = self.body_slots.get(i) {
                self.bodies.assign(i, v, slot.body_type());
            }
        }
        for &(i, _) in &self.undo.bodies {
            if self.bodies[i].sleep_next != u32::MAX && self.bodies[i].island_root == i as u32 {
                self.bodies.park(i);
            }
        }
        for &(i, v) in self.undo.joints.iter().rev() {
            self.joints[i] = v;
        }
        if self.undo.saved_parked {
            self.sleeping_contacts.clear();
            self.sleeping_contacts.extend_from_slice(&self.undo.parked);
            self.count_parked();
        }
        self.static_bvh_dirty = true;
        self.sleeping_bvh_dirty = true;
        self.joints_dirty = true;
        self.awake_bvh_dirty = true;
        // Trial topology is fixed. Only bodies in the undo log could have moved.
        for i in 0..self.undo.bodies.len() {
            self.stage_body(self.undo.bodies[i].0);
        }
        self.publish_edits();
        self.commit_query_epoch();
        // Restore the pre-step active order so failed/aborted trials do not
        // canonicalize an unsynced active list as a side effect.
        self.active.clone_from(&t.active);
        self.removals.invalidate();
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
            self.profile = t.profile.clone();
        }
        self.trial = Some(t);
        Ok(())
    }

    pub(super) fn step_trial(
        &mut self,
        tick: u64,
        dt: f32,
        scheduler: &dyn TaskScheduler,
        filter: Option<&dyn PureParallelContactFilter>,
        hooks: Option<&dyn PhysicsHooks2d>,
    ) -> Result<(), PhysicsError> {
        self.begin_trial_capture();
        for _ in 0..Self::MAX_TRIAL_ATTEMPTS {
            if let Err(e) = self.begin_trial_attempt() {
                self.restore_trial_outputs();
                return Err(e);
            }
            let isolated = core::mem::take(&mut self.trial_mut().isolated);
            let result = self.advance(tick, dt, scheduler, filter, hooks, &isolated);
            self.trial_mut().isolated = isolated;
            if result.is_ok() && !self.collect_trial_retries() {
                self.undo.recording = false;
                return Ok(());
            }
            let is_err = result.is_err();
            if let Err(err) = self.abort_trial_attempt(is_err) {
                if !is_err {
                    self.restore_trial_outputs();
                }
                return Err(err);
            }
            if is_err {
                return result;
            }
        }
        self.restore_trial_outputs();
        Err(PhysicsError::NonFinite)
    }
}

#[test]
fn trial_budget_exhaustion_restores_publication_and_resets_next_tick() {
    let mut world = World2d::new();
    let body = world.create_body(BodyDesc2d::dynamic_at(Vec2::Y)).unwrap();
    world
        .step_with_scheduler(1. / 60., &baryx_core::scheduler::InlineScheduler)
        .unwrap();
    let before = world.state_digest(DigestMode::ExactInternal).unwrap();
    world.profile.broadphase_pairs = 17;
    world.begin_trial_capture();
    for _ in 0..World2d::MAX_TRIAL_ATTEMPTS {
        world.begin_trial_attempt().unwrap();
        world.profile.broadphase_pairs = 91;
        world.bodies[body.index as usize].lin_vel = Vec2::X;
        world.abort_trial_attempt(false).unwrap();
    }
    assert_eq!(world.begin_trial_attempt(), Err(PhysicsError::NonFinite));
    world.restore_trial_outputs();
    assert_eq!(world.profile.broadphase_pairs, 17);
    assert_eq!(
        world.state_digest(DigestMode::ExactInternal).unwrap(),
        before
    );
    world.begin_trial_capture();
    world.begin_trial_attempt().unwrap();
    world.abort_trial_attempt(true).unwrap();
}
