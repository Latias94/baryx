//! Two-Tier CoW zero-allocation rollback snapshots and transactional restore for `World2d`.

use super::*;

/// Two-Tier CoW zero-allocation rollback snapshot of [`World2d`] (ADR-0008).
#[derive(Clone, Debug, Default)]
pub struct World2dSnapshot {
    pub(super) valid: bool,
    pub(super) bvh_dirty: (bool, bool, bool),
    pub(super) extensions: Vec<extension::Payload>,
    pub(super) custom: custom::Custom2d,
    pub(super) step_index: u64,
    pub(super) prev_substep_h: f32,
    pub(super) gravity: Vec2,
    pub(super) config: SolverConfig,
    /// Tier-0 CoW structural body slots (`Arc` pages shared unless bodies are added/removed).
    pub(super) body_slots: PagedCowVec<BodySlot, 256>,
    pub(super) body_user_data: PagedCowVec<u64, 512>,
    /// Tier-1 flat POD pools and state buffers copied in-place without heap churn.
    pub(super) ignored: baryx_core::IgnoredPairs,
    pub(super) body_ids: IdPool,
    pub(super) shape_ids: IdPool,
    pub(super) joint_ids: IdPool,
    pub(super) bodies: Vec<BodyData2d>,
    pub(super) targets: Vec<KinematicTarget>,
    // Geometry and descriptors change only at topology boundaries. AABB caches
    // are rebuilt on restore and never participate in a snapshot digest.
    pub(super) shape_revision: Arc<()>,
    pub(super) compounds: Arc<compound::Bindings>,
    pub(super) shapes: Vec<ShapeRecord2d>,
    pub(super) joints: Vec<JointRecord2d>,
    pub(super) active: Vec<usize>,
    pub(super) unstepped_start_asleep: Vec<u32>,
    pub(super) sleeping_contacts: Vec<ContactRecord2d>,
    pub(super) changed_statics: Vec<usize>,
    pub(super) contacts: Vec<ContactRecord2d>,
    pub(super) passages: Vec<Passage>,
    pub(super) latches: Vec<hooks::ContactLatch>,
    pub(super) pending_lifecycle_events: PendingEndEvents,
    pub(super) islands: IslandTracker,
}

impl RollbackSnapshot for World2dSnapshot {
    #[inline(always)]
    fn step_index(&self) -> u64 {
        self.step_index
    }
}

pub(super) struct SyncPublication {
    pub(super) events: StepEvents,
    pub(super) moves: Vec<BodyMoveRecord2d>,
    pub(super) log: DeterminismLog,
    pub(super) profile: StepProfile2d,
    pub(super) epoch: u64,
    pub(super) kind: QueryEpoch2d,
    pub(super) friction: Option<Combiner2d>,
    pub(super) restitution: Option<Combiner2d>,
}

impl World2d {
    /// Captures a Two-Tier CoW rollback snapshot in-place into `dst` (**0 steady-state allocations**).
    /// While a pull-model step is in progress, captures the exact committed pre-step state.
    pub fn capture_snapshot(&self, dst: &mut World2dSnapshot) {
        if self.pull_step.is_active() {
            let t = &self.trial;
            dst.valid = true;
            dst.bvh_dirty = (
                t.publication.static_bvh_dirty,
                t.publication.sleeping_bvh_dirty,
                t.publication.awake_bvh_dirty,
            );
            if self.extensions.has_blocks() {
                dst.extensions.clone_from(&t.payloads);
            } else {
                self.extensions.capture(&mut dst.extensions);
            }
            t.custom.copy_to(&mut dst.custom);
            dst.ignored.clone_from(&self.ignored);
            dst.step_index = t.publication.step_index;
            dst.prev_substep_h = t.publication.prev_substep_h;
            dst.gravity = self.gravity;
            dst.config = self.config;
            dst.body_slots.restore_from(&self.body_slots);
            dst.body_user_data.restore_from(&self.body_user_data);
            self.body_ids.copy_into(&mut dst.body_ids);
            self.shape_ids.copy_into(&mut dst.shape_ids);
            self.joint_ids.copy_into(&mut dst.joint_ids);
            dst.compounds.clone_from(&self.compounds);

            dst.bodies.clear();
            dst.bodies.extend_from_slice(&self.bodies);
            for &(i, v) in self.undo.bodies.iter().rev() {
                dst.bodies[i] = v;
            }
            dst.targets.clone_from(&self.targets);
            if !Arc::ptr_eq(&dst.shape_revision, &self.shape_revision) {
                dst.shapes.clone_from(&self.shapes);
                dst.shape_revision.clone_from(&self.shape_revision);
            }
            dst.joints.clear();
            dst.joints.extend_from_slice(&self.joints);
            for &(i, v) in self.undo.joints.iter().rev() {
                dst.joints[i] = v;
            }
            dst.passages.clone_from(&t.passages);
            dst.latches.clone_from(&t.latches);
            dst.active.clone_from(&t.active);
            dst.unstepped_start_asleep
                .clone_from(&t.unstepped_start_asleep);
            let sleeping = if self.undo.saved_parked {
                &self.undo.parked
            } else {
                &self.sleeping_contacts
            };
            self.copy_live_contacts(&mut dst.sleeping_contacts, sleeping);
            dst.changed_statics.clone_from(&t.changed_statics);
            self.copy_live_contacts(&mut dst.contacts, &t.contacts);
            dst.pending_lifecycle_events.copy_from(&t.pending);
            dst.pending_lifecycle_events.sort_canonical();
            t.islands.copy_into(&mut dst.islands);
            return;
        }
        dst.valid = true;
        dst.bvh_dirty = (
            self.static_bvh_dirty,
            self.sleeping_bvh_dirty,
            self.awake_bvh_dirty,
        );
        self.extensions.capture(&mut dst.extensions);
        self.custom.copy_to(&mut dst.custom);
        dst.ignored.clone_from(&self.ignored);
        dst.step_index = self.step_index;
        dst.prev_substep_h = self.prev_substep_h;
        dst.gravity = self.gravity;
        dst.config = self.config;
        dst.body_slots.restore_from(&self.body_slots);
        dst.body_user_data.restore_from(&self.body_user_data);
        self.body_ids.copy_into(&mut dst.body_ids);
        self.shape_ids.copy_into(&mut dst.shape_ids);
        self.joint_ids.copy_into(&mut dst.joint_ids);
        dst.compounds.clone_from(&self.compounds);

        dst.bodies.clear();
        dst.bodies.extend_from_slice(&self.bodies);
        dst.targets.clone_from(&self.targets);
        if !Arc::ptr_eq(&dst.shape_revision, &self.shape_revision) {
            dst.shapes.clone_from(&self.shapes);
            dst.shape_revision.clone_from(&self.shape_revision);
        }
        dst.joints.clear();
        dst.joints.extend_from_slice(&self.joints);
        dst.passages.clone_from(&self.passages);
        dst.latches.clone_from(&self.latches);
        dst.active.clone_from(&self.active);
        dst.unstepped_start_asleep
            .clone_from(&self.unstepped_start_asleep);
        self.copy_live_contacts(&mut dst.sleeping_contacts, &self.sleeping_contacts);
        dst.changed_statics.clone_from(&self.changed_statics);
        self.copy_live_contacts(&mut dst.contacts, &self.contacts);
        dst.pending_lifecycle_events
            .copy_from(&self.pending_lifecycle_events);
        dst.pending_lifecycle_events.sort_canonical();

        self.islands.copy_into(&mut dst.islands);
    }

    /// Run a fallible synchronization batch, including steps or keyframe restores.
    /// On error restore the prior publication as well as the simulation and extensions.
    /// A failed rollback takes precedence over the original error.
    pub fn try_sync_transaction<T, E: From<PhysicsError>>(
        &mut self,
        run: impl FnOnce(&mut Self) -> Result<T, E>,
    ) -> Result<T, E> {
        self.reject_if_stepping()?;
        let mut before = World2dSnapshot::default();
        self.capture_snapshot(&mut before);
        let publication = self.sync_publication();
        let result = run(self);
        if result.is_err() {
            self.restore_snapshot(&before)?;
            self.restore_publication(publication, &before);
        }
        result
    }

    pub(super) fn sync_publication(&self) -> SyncPublication {
        SyncPublication {
            events: self.events.clone(),
            moves: self.moved_bodies.clone(),
            log: self.last_log.clone(),
            profile: self.profile.clone(),
            epoch: self.epoch,
            kind: self.epoch_kind,
            friction: self.friction_combiner.clone(),
            restitution: self.restitution_combiner.clone(),
        }
    }

    pub(super) fn restore_publication(&mut self, saved: SyncPublication, before: &World2dSnapshot) {
        self.events = saved.events;
        self.moved_bodies = saved.moves;
        self.last_log = saved.log;
        self.profile = saved.profile;
        self.epoch = saved.epoch;
        self.epoch_kind = saved.kind;
        self.friction_combiner = saved.friction;
        self.restitution_combiner = saved.restitution;
        (
            self.static_bvh_dirty,
            self.sleeping_bvh_dirty,
            self.awake_bvh_dirty,
        ) = before.bvh_dirty;
    }

    /// Restores the world state bit-for-bit from `snapshot` (**0 steady-state allocations**).
    /// Decode all extensions before committing any state. Registration schemas must match.
    pub fn restore_snapshot(&mut self, snapshot: &World2dSnapshot) -> Result<(), PhysicsError> {
        self.restore_state(snapshot)?;
        self.finish_snapshot_restore();
        Ok(())
    }

    pub(super) fn finish_snapshot_restore(&mut self) {
        self.events.clear_preserving_capacity();
        self.moved_bodies.clear();
        self.last_log.clear();

        // A public restore publishes a new query epoch with rebuilt caches.
        self.static_bvh_dirty = true;
        self.sleeping_bvh_dirty = true;
        self.awake_bvh_dirty = true;
        self.rebuild_broadphase();
    }

    // Command rollback restores simulation state within the same committed tick.
    pub(super) fn restore_state(&mut self, snapshot: &World2dSnapshot) -> Result<(), PhysicsError> {
        if !snapshot.valid {
            return Err(PhysicsError::InvalidHandle);
        }
        if let Err(e) = self.extensions.restore(&snapshot.extensions) {
            if self.pull_step.is_active() && self.extensions.has_blocks() {
                self.extensions.rehydrate_staging(&self.trial.payloads);
            }
            return Err(e);
        }
        snapshot.custom.copy_to(&mut self.custom);
        self.pull_step.reset();
        self.undo.recording = false;
        self.dense.clear();
        self.solver_scratch.body_to_encoded.clear();
        self.wake_queue.clear();
        self.joint_topology_len = None;
        self.ignored.clone_from(&snapshot.ignored);
        self.step_index = snapshot.step_index;
        self.prev_substep_h = snapshot.prev_substep_h;
        self.gravity = snapshot.gravity;
        self.config = snapshot.config;
        self.body_slots.restore_from(&snapshot.body_slots);
        self.body_user_data.restore_from(&snapshot.body_user_data);
        snapshot.body_ids.copy_into(&mut self.body_ids);
        snapshot.shape_ids.copy_into(&mut self.shape_ids);
        snapshot.joint_ids.copy_into(&mut self.joint_ids);
        self.compounds.clone_from(&snapshot.compounds);

        self.bodies.clear();
        self.bodies.extend_from_slice(&snapshot.bodies);
        self.targets.clone_from(&snapshot.targets);
        if !Arc::ptr_eq(&self.shape_revision, &snapshot.shape_revision) {
            self.shapes.clone_from(&snapshot.shapes);
            self.shape_revision.clone_from(&snapshot.shape_revision);
        }
        self.one_way_count = self
            .shapes
            .iter()
            .filter(|s| s.alive && s.one_way.is_some())
            .count();
        self.joints.clear();
        self.joints.extend_from_slice(&snapshot.joints);
        self.passages.clone_from(&snapshot.passages);
        self.latches.clone_from(&snapshot.latches);
        self.removals.invalidate();
        self.removals.retired = false;
        self.active.clone_from(&snapshot.active);
        self.unstepped_start_asleep
            .clone_from(&snapshot.unstepped_start_asleep);
        self.sleeping_contacts
            .clone_from(&snapshot.sleeping_contacts);
        self.changed_statics.clone_from(&snapshot.changed_statics);
        self.contacts.clear();
        self.joints_dirty = true;
        self.contacts.extend_from_slice(&snapshot.contacts);
        self.pending_lifecycle_events
            .copy_from(&snapshot.pending_lifecycle_events);
        self.graph.clear_preserving_capacity();
        snapshot.islands.copy_into(&mut self.islands);

        // Commands only mark trees dirty. The published trees and epoch remain intact.
        (
            self.static_bvh_dirty,
            self.sleeping_bvh_dirty,
            self.awake_bvh_dirty,
        ) = snapshot.bvh_dirty;
        Ok(())
    }
}
