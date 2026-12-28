//! Two-Tier CoW zero-allocation rollback snapshots and transactional restore for `World2d`.

use super::*;

/// Two-Tier CoW zero-allocation rollback snapshot of [`World2d`] (ADR-0008).
#[derive(Clone, Debug, Default)]
pub struct World2dSnapshot {
    pub(super) valid: bool,
    pub(super) bvh_dirty: (bool, bool, bool),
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
    pub(super) owner: Option<Arc<baryx_core::ConstraintOwner>>,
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
    pub fn capture_snapshot_read_only(
        &self,
        dst: &mut World2dSnapshot,
    ) -> Result<(), PhysicsError> {
        if dst.valid {
            return Err(PhysicsError::InvalidParameter);
        }
        self.capture_snapshot(dst);
        Ok(())
    }
    /// Release shared roots while retaining storage for subsequent captures.
    pub fn reclaim_snapshot(&mut self, dst: &mut World2dSnapshot) {
        self.recycle_snapshot(dst);
    }
    /// Capture into a reusable slot, replacing any previous contents.
    pub fn capture_snapshot(&self, dst: &mut World2dSnapshot) {
        self.capture_core(dst);
    }
    fn capture_core(&self, dst: &mut World2dSnapshot) {
        dst.valid = true;
        dst.bvh_dirty = (
            self.static_bvh_dirty,
            self.sleeping_bvh_dirty,
            self.awake_bvh_dirty,
        );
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
    /// On error restore the prior publication as well as the simulation.
    /// A failed rollback takes precedence over the original error.
    pub fn try_sync_transaction<T, E: From<PhysicsError>>(
        &mut self,
        run: impl FnOnce(&mut Self) -> Result<T, E>,
    ) -> Result<T, E> {
        let mut before = World2dSnapshot::default();
        self.capture_snapshot(&mut before);
        let mut publication = self.sync_publication();
        let result = run(self);
        if result.is_err() {
            // A whole-world decode may have replaced the binding identity.
            self.custom.owner = publication.owner.take();
            self.restore_snapshot(&before)?;
            self.restore_publication(publication, &before);
        }
        result
    }

    pub(super) fn sync_publication(&self) -> SyncPublication {
        SyncPublication {
            owner: self.custom.owner.clone(),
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
    /// Restore world state, including world-owned constraints.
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
        self.commit_query_epoch();
    }

    // Command rollback restores simulation state within the same committed tick.
    pub(super) fn restore_state(&mut self, snapshot: &World2dSnapshot) -> Result<(), PhysicsError> {
        if !snapshot.valid {
            return Err(PhysicsError::InvalidHandle);
        }
        self.restore_core(snapshot);
        Ok(())
    }
    fn restore_core(&mut self, snapshot: &World2dSnapshot) {
        self.disabled_pairs.clear();
        snapshot.custom.copy_to(&mut self.custom);
        self.custom.adopt_handles();
        self.undo.recording = false;
        self.dense.clear();
        self.solver_scratch.body_to_encoded.clear();
        self.wake_queue.clear();
        self.joint_topology_len = None;
        self.ignored.clone_from(&snapshot.ignored);
        self.step_index = snapshot.step_index;
        self.prev_substep_h = snapshot.prev_substep_h;
        self.gravity = snapshot.gravity;
        let same_shapes = Arc::ptr_eq(&self.shape_revision, &snapshot.shape_revision);
        let same_layout = same_shapes
            && self.bodies.len() == snapshot.bodies.len()
            && self.config.linear_slop == snapshot.config.linear_slop
            && self.config.speculative_distance == snapshot.config.speculative_distance;
        // The POD copy is already linear. Record changed poses and layer transitions
        // during that pass so unchanged statics never recompute bounds or touch a tree.
        if same_layout {
            for (i, (old, new)) in self.bodies.iter_mut().zip(&snapshot.bodies).enumerate() {
                if new.first_shape != u32::MAX
                    && (old.transform != new.transform
                        || old.awake != new.awake
                        || old.disabled != new.disabled
                        || old.quarantined != new.quarantined
                        || self.body_slots.get(i).map(|s| s.body_type())
                            != snapshot.body_slots.get(i).map(|s| s.body_type()))
                {
                    self.wake_queue.push(i);
                }
                *old = *new;
            }
        } else {
            self.bodies.clone_from(&snapshot.bodies);
        }
        self.config = snapshot.config;
        self.body_slots
            .restore_from_pooled(&snapshot.body_slots, &mut self.slot_pool);
        self.body_user_data.restore_from(&snapshot.body_user_data);
        snapshot.body_ids.copy_into(&mut self.body_ids);
        snapshot.shape_ids.copy_into(&mut self.shape_ids);
        snapshot.joint_ids.copy_into(&mut self.joint_ids);
        self.compounds.clone_from(&snapshot.compounds);

        self.targets.clone_from(&snapshot.targets);
        if !same_shapes {
            self.shapes.clone_from(&snapshot.shapes);
            self.shape_revision.clone_from(&snapshot.shape_revision);
            self.one_way_count = self
                .shapes
                .iter()
                .filter(|s| s.alive && s.one_way.is_some())
                .count();
        }
        if same_layout {
            while let Some(i) = self.wake_queue.pop() {
                self.stage_body(i);
            }
            self.publish_edits();
        } else {
            self.refresh_all_proxies();
        }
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

        (
            self.static_bvh_dirty,
            self.sleeping_bvh_dirty,
            self.awake_bvh_dirty,
        ) = snapshot.bvh_dirty;
    }
}

/// Reusable core-only checkpoint. Hot vectors retain capacity between transactions.
#[derive(Default)]
pub struct CoreCheckpoint2d {
    before: World2dSnapshot,
    publication: Option<SyncPublication>,
}
/// Scratch for [World2d::try_core_transaction].
pub type World2dCoreCheckpoint = CoreCheckpoint2d;
impl CoreCheckpoint2d {
    fn capture(&mut self, w: &World2d) {
        w.capture_core(&mut self.before);
        if let Some(p) = &mut self.publication {
            p.owner.clone_from(&w.custom.owner);
            p.events.contacts.clone_from(&w.events.contacts);
            p.events.sensors.clone_from(&w.events.sensors);
            p.events.quarantined.clone_from(&w.events.quarantined);
            p.events.broken_joints.clone_from(&w.events.broken_joints);
            p.moves.clone_from(&w.moved_bodies);
            p.log.clear();
            for e in w.last_log.entries() {
                p.log.record(e.step_index, e.stage, e.digest);
            }
            p.profile = w.profile.clone();
            p.epoch = w.epoch;
            p.kind = w.epoch_kind;
            p.friction = w.friction_combiner.clone();
            p.restitution = w.restitution_combiner.clone();
        } else {
            self.publication = Some(w.sync_publication());
        }
    }
    fn finish(&mut self, w: &mut World2d, rollback: bool) {
        if rollback && let Some(p) = &mut self.publication {
            w.custom.owner = p.owner.take();
            w.restore_core(&self.before);
            w.finish_snapshot_restore();
            core::mem::swap(&mut w.events, &mut p.events);
            core::mem::swap(&mut w.moved_bodies, &mut p.moves);
            core::mem::swap(&mut w.last_log, &mut p.log);
            w.profile = p.profile.clone();
            w.epoch = p.epoch;
            w.epoch_kind = p.kind;
            w.friction_combiner = p.friction.take();
            w.restitution_combiner = p.restitution.take();
            (w.static_bvh_dirty, w.sleeping_bvh_dirty, w.awake_bvh_dirty) = self.before.bvh_dirty;
        }
        w.recycle_snapshot(&mut self.before);
    }
}
impl World2d {
    /// Commit on success or restore core state, query epoch and published outputs on error.
    /// Host-owned state remains the caller’s responsibility.
    /// Reuse scratch for allocation-free steady-state edits after warmup.
    pub fn try_core_transaction<T>(
        &mut self,
        scratch: &mut CoreCheckpoint2d,
        f: impl FnOnce(&mut Self) -> Result<T, PhysicsError>,
    ) -> Result<T, PhysicsError> {
        scratch.capture(self);
        let result = f(self);
        scratch.finish(self, result.is_err());
        result
    }
}
#[cfg(feature = "f64-world")]
/// Reusable hybrid checkpoint including authoritative positions and move records.
#[derive(Default)]
pub struct CoreCheckpoint2dF64 {
    core: CoreCheckpoint2d,
    positions: Vec<DVec2>,
    previous: Vec<DVec2>,
    moves: Vec<BodyMoveRecord2d<WorldTransform2F64>>,
}
#[cfg(feature = "f64-world")]
/// Scratch for [World2dF64::try_core_transaction].
pub type World2dF64CoreCheckpoint = CoreCheckpoint2dF64;
#[cfg(feature = "f64-world")]
impl World2dF64 {
    /// As [World2d::try_core_transaction], including the floating origin and absolute poses.
    pub fn try_core_transaction<T>(
        &mut self,
        scratch: &mut CoreCheckpoint2dF64,
        f: impl FnOnce(&mut Self) -> Result<T, PhysicsError>,
    ) -> Result<T, PhysicsError> {
        scratch.core.capture(&self.inner);
        let origin = self.origin;
        scratch.positions.clone_from(&self.world_positions);
        scratch.previous.clone_from(&self.previous);
        scratch.moves.clone_from(&self.moves);
        let result = f(self);
        scratch.core.finish(&mut self.inner, result.is_err());
        if result.is_err() {
            self.origin = origin;
            self.world_positions.clone_from(&scratch.positions);
            self.previous.clone_from(&scratch.previous);
            self.moves.clone_from(&scratch.moves);
        }
        result
    }
}

fn reserve<T>(v: &mut Vec<T>, count: usize) -> Result<(), PhysicsError> {
    v.try_reserve(count.saturating_sub(v.len()))
        .map_err(|_| PhysicsError::CapacityExceeded)
}
impl World2d {
    /// Replace the caller's move buffer, retaining its capacity.
    pub fn copy_moved_bodies_into(&self, out: &mut Vec<BodyMoveRecord2d>) {
        out.clone_from(&self.moved_bodies);
    }

    /// Estimate occupied flat simulation and contact storage, excluding scratch and shared pages.
    pub fn estimated_tier1_bytes(&self) -> usize {
        use core::mem::size_of_val;
        size_of_val(self.bodies.as_slice())
            + size_of_val(self.targets.as_slice())
            + size_of_val(self.joints.as_slice())
            + size_of_val(self.active.as_slice())
            + size_of_val(self.contacts.as_slice())
            + size_of_val(self.sleeping_contacts.as_slice())
            + size_of_val(self.passages.as_slice())
            + size_of_val(self.latches.as_slice())
            + size_of_val(self.changed_statics.as_slice())
            + size_of_val(self.unstepped_start_asleep.as_slice())
    }
    /// Preallocate hot storage and spare body directory pages. Counts must cover the
    /// live world and fit the dense index space. Up to 8192 spare pages are supported.
    /// Warm caller-owned snapshots and scene-dependent scratch before measuring allocations.
    pub fn reserve_rollback_capacity(
        &mut self,
        bodies: usize,
        shapes: usize,
        pairs: usize,
        pages: usize,
    ) -> Result<(), PhysicsError> {
        if bodies < self.body_count()
            || shapes < self.shape_ids.live_count()
            || pairs < self.candidate_pairs.len()
            || [bodies, shapes, pairs]
                .into_iter()
                .any(|n| n > baryx_core::MAX_DENSE_SLOTS)
            || pages > 8192
        {
            return Err(PhysicsError::InvalidParameter);
        }
        let bodies = bodies.max(self.bodies.len());
        let shapes = shapes.max(self.shapes.len());
        reserve(&mut self.bodies, bodies)?;
        reserve(&mut self.targets, bodies)?;
        reserve(&mut self.moved_bodies, bodies)?;
        reserve(&mut self.active, bodies)?;
        reserve(&mut self.unstepped_start_asleep, bodies)?;
        reserve(&mut self.changed_statics, bodies)?;
        reserve(&mut self.sleep_flags, bodies)?;
        reserve(&mut self.dense, bodies)?;
        reserve(&mut self.wake_queue, bodies)?;
        reserve(&mut self.sweep_blocked, bodies)?;
        reserve(&mut self.final_solid_time, bodies)?;
        reserve(&mut self.events.quarantined, bodies)?;
        reserve(&mut self.solver_scratch.dynamic_awake_bodies, bodies)?;
        reserve(&mut self.solver_scratch.awake_states, bodies)?;
        reserve(&mut self.solver_scratch.readonly_states, bodies)?;
        reserve(&mut self.solver_scratch.awake_travel, bodies)?;
        reserve(&mut self.solver_scratch.readonly_travel, bodies)?;
        reserve(&mut self.solver_scratch.awake_allow_fast_rot, bodies)?;
        reserve(&mut self.solver_scratch.target_angles, bodies)?;
        reserve(&mut self.solver_scratch.body_to_encoded, bodies)?;
        reserve(&mut self.shapes, shapes)?;
        reserve(&mut self.shape_proxies, shapes)?;
        reserve(&mut self.changed_shapes, shapes)?;
        reserve(&mut self.moved_mask, shapes)?;
        reserve(&mut self.sweep_leaves, shapes)?;
        reserve(&mut self.pair_cache, pairs)?;
        reserve(&mut self.candidate_pairs, pairs)?;
        reserve(&mut self.contacts, pairs)?;
        reserve(&mut self.sleeping_contacts, pairs)?;
        reserve(&mut self.next_contacts, pairs)?;
        reserve(&mut self.previous_indices, pairs)?;
        reserve(&mut self.disabled_pairs, pairs)?;
        reserve(&mut self.hook_cache, pairs)?;
        reserve(&mut self.passages, pairs)?;
        reserve(&mut self.latches, pairs)?;
        reserve(&mut self.events.contacts, pairs)?;
        reserve(&mut self.events.sensors, pairs)?;
        self.pending_lifecycle_events.try_reserve(pairs)?;
        self.slot_pool.try_reserve_pages_only(pages)?;
        // Each dirty page may belong to a distinct live branch.
        self.slot_pool
            .try_reserve_directories(pages, bodies.div_ceil(256))
    }
}
#[cfg(feature = "f64-world")]
impl World2dF64 {
    /// Replace the caller's move buffer with absolute world transforms.
    pub fn copy_moved_bodies_into(&self, out: &mut Vec<BodyMoveRecord2d<WorldTransform2F64>>) {
        out.clone_from(&self.moves);
    }
    /// Estimate hot storage including both authoritative position tables.
    pub fn estimated_tier1_bytes(&self) -> usize {
        self.inner.estimated_tier1_bytes()
            + core::mem::size_of_val(self.world_positions.as_slice())
            + core::mem::size_of_val(self.previous.as_slice())
    }
    /// Reserve the local world and authoritative position and move buffers.
    pub fn reserve_rollback_capacity(
        &mut self,
        bodies: usize,
        shapes: usize,
        pairs: usize,
        pages: usize,
    ) -> Result<(), PhysicsError> {
        self.inner
            .reserve_rollback_capacity(bodies, shapes, pairs, pages)?;
        reserve(&mut self.world_positions, bodies)?;
        reserve(&mut self.previous, bodies)?;
        reserve(&mut self.moves, bodies)
    }
}
