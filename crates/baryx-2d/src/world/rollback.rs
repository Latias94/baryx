//! Two-Tier CoW zero-allocation rollback snapshots and transactional restore for `World2d`.

use super::*;
use crate::TransactionError;
use baryx_core::capacity::{CapacityUsage, RollbackCapacity};

/// Two-Tier CoW zero-allocation rollback snapshot of [`World2d`] (ADR-0008).
#[derive(Clone, Debug, Default)]
pub struct World2dCoreSnapshot<Pos: WorldPos2 = Vec2> {
    pub(super) origin: Pos,

    pub(super) valid: bool,
    pub(super) bvh_dirty: (bool, bool, bool),
    pub(super) custom: custom::Custom2d,
    pub(super) step_index: u64,
    pub(super) prev_substep_h: f32,
    pub(super) gravity: Vec2,
    pub(super) config: SolverConfig,
    pub(super) limits: Option<(usize, usize, usize)>,
    /// Tier-0 CoW structural body slots (`Arc` pages shared unless bodies are added/removed).
    pub(super) body_slots: PagedCowVec<BodySlot, 256>,
    pub(super) body_user_data: PagedCowVec<u64, 512>,
    /// Tier-1 flat POD pools and state buffers copied in-place without heap churn.
    pub(super) ignored: baryx_core::IgnoredPairs,
    pub(super) body_ids: IdPool,
    pub(super) shape_ids: IdPool,
    pub(super) joint_ids: IdPool,
    pub(super) bodies: BodyStore<Pos>,
    pub(super) targets: Vec<KinematicTarget>,
    // Geometry and descriptors change only at topology boundaries. AABB caches
    // are rebuilt on restore and never participate in a snapshot digest.
    pub(super) shape_revision: Arc<()>,
    pub(super) compounds: Arc<compound::Bindings>,
    pub(super) shapes: Vec<ShapeRecord2d>,
    pub(super) joints: Arc<Vec<JointRecord2d>>,
    pub(super) active: Vec<usize>,
    pub(super) pending_sleep: Vec<BodyId>,
    pub(super) unstepped_start_asleep: Vec<u32>,
    pub(super) sleeping_contacts: storage::SharedRows<ContactRecord2d>,
    sleeping_totals: (usize, usize),
    pending_contact_wake: bool,
    pub(super) changed_statics: Vec<usize>,
    pub(super) contacts: Vec<ContactRecord2d>,
    pub(super) passages: Vec<Passage>,
    pub(super) latches: Vec<hooks::ContactLatch>,
    pub(super) pending_lifecycle_events: PendingEndEvents,
    pub(super) islands: ActiveIslands,
}

impl<Pos: WorldPos2> RollbackSnapshot for World2dCoreSnapshot<Pos> {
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
    pub(super) friction: Option<MaterialCombiner2d>,
    pub(super) restitution: Option<MaterialCombiner2d>,
}

impl<Pos: WorldPos2> storage::World2d<Pos> {
    /// Captures a Two-Tier CoW rollback snapshot in-place into `dst` (**0 steady-state allocations**).
    pub fn capture_snapshot_read_only(
        &self,
        dst: &mut World2dCoreSnapshot<Pos>,
    ) -> Result<(), PhysicsError> {
        if dst.valid {
            return Err(PhysicsError::InvalidParameter);
        }
        self.capture_core(dst);
        Ok(())
    }
    /// Release shared roots while retaining storage for subsequent captures.
    pub fn reclaim_snapshot(&mut self, dst: &mut World2dCoreSnapshot<Pos>) {
        self.recycle_snapshot(dst);
    }
    /// Capture into a reusable slot, replacing any previous contents.
    pub fn capture_snapshot(&mut self, dst: &mut World2dCoreSnapshot<Pos>) {
        dst.body_user_data
            .restore_from_pooled(&self.body_user_data, &mut self.user_pool);
        dst.body_slots
            .restore_from_pooled(&self.body_slots, &mut self.slot_pool);
        self.capture_core(dst);
    }
    fn capture_core(&self, dst: &mut World2dCoreSnapshot<Pos>) {
        dst.valid = true;
        dst.origin = self.origin;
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
        dst.limits = self.limits;
        dst.body_slots.restore_from(&self.body_slots);
        dst.body_user_data.restore_from(&self.body_user_data);
        self.body_ids.copy_into(&mut dst.body_ids);
        self.shape_ids.copy_into(&mut dst.shape_ids);
        self.joint_ids.copy_into(&mut dst.joint_ids);
        dst.compounds.clone_from(&self.compounds);

        self.bodies.copy_into(&mut dst.bodies);
        dst.targets.clone_from(&self.targets);
        if !Arc::ptr_eq(&dst.shape_revision, &self.shape_revision) {
            dst.shapes.clone_from(&self.shapes);
            dst.shape_revision.clone_from(&self.shape_revision);
        }
        self.joints.capture_into(&mut dst.joints);
        dst.passages.clone_from(&self.passages);
        dst.latches.clone_from(&self.latches);
        dst.active.clone_from(&self.active);
        dst.pending_sleep.clone_from(&self.pending_sleep);
        self.unstepped_start_asleep
            .capture(&mut dst.unstepped_start_asleep);
        dst.pending_contact_wake = self.pending_contact_wake;
        dst.sleeping_totals = self.sleeping_totals;
        if self.sleeping_totals.0 != self.sleeping_contacts.len() {
            self.copy_live_contacts(dst.sleeping_contacts.overwrite(), &self.sleeping_contacts);
        } else {
            dst.sleeping_contacts.clone_from(&self.sleeping_contacts);
        }
        dst.changed_statics.clone_from(&self.changed_statics);
        self.copy_live_contacts(&mut dst.contacts, &self.contacts);
        dst.pending_lifecycle_events
            .copy_from(&self.pending_lifecycle_events);
        dst.pending_lifecycle_events.sort_canonical();

        self.islands.copy_into(&mut dst.islands);
    }

    /// Run a fallible synchronization batch, including steps or keyframe restores.
    /// On error restore the prior publication as well as the simulation.
    ///
    /// Distinguishes recoverable operation errors ([`TransactionError::Operation`]) from fatal
    /// snapshot rescue failures ([`TransactionError::RescueFailed`]). For zero-allocation
    /// high-frequency transactions, prefer [`Self::try_sync_transaction_with_scratch`].
    pub fn try_sync_transaction<T, E>(
        &mut self,
        run: impl FnOnce(&mut Self) -> Result<T, E>,
    ) -> Result<T, TransactionError<E>> {
        let mut scratch = SyncTransactionScratch2d::default();
        self.try_sync_transaction_with_scratch(&mut scratch, run)
    }

    /// Run a fallible synchronization batch reusing caller-owned snapshot and publication scratch.
    ///
    /// Recycles the snapshot before returning so shared pages are released immediately while hot
    /// buffer capacities stay warm across calls.
    pub fn try_sync_transaction_with_scratch<T, E>(
        &mut self,
        scratch: &mut SyncTransactionScratch2d<Pos>,
        run: impl FnOnce(&mut Self) -> Result<T, E>,
    ) -> Result<T, TransactionError<E>> {
        self.capture_snapshot(&mut scratch.before);
        let owner = self.custom.owner.clone();
        scratch.candidates.clone_from(&self.candidate_pairs);
        scratch.events.contacts.clone_from(&self.events.contacts);
        scratch.events.sensors.clone_from(&self.events.sensors);
        scratch
            .events
            .quarantined
            .clone_from(&self.events.quarantined);
        scratch
            .events
            .broken_joints
            .clone_from(&self.events.broken_joints);
        scratch.moved_bodies.clone_from(&self.moved_bodies);
        scratch.log.clone_from(&self.last_log);
        scratch.profile = self.profile.clone();
        scratch.moves.clone_from(&self.moves);
        scratch.move_errors.clone_from(&self.move_errors);
        let epoch = self.epoch;
        let epoch_kind = self.epoch_kind;
        let friction = self.friction_combiner;
        let restitution = self.restitution_combiner;

        let result = run(self);
        match result {
            Ok(value) => {
                self.recycle_snapshot(&mut scratch.before);
                Ok(value)
            }
            Err(cause) => {
                // A whole-world decode may have replaced the binding identity.
                self.custom.owner = owner;
                if let Err(rescue) = self.restore_snapshot(&scratch.before) {
                    self.recycle_snapshot(&mut scratch.before);
                    return Err(TransactionError::RescueFailed { cause, rescue });
                }
                self.candidate_pairs.clone_from(&scratch.candidates);
                self.events.contacts.clone_from(&scratch.events.contacts);
                self.events.sensors.clone_from(&scratch.events.sensors);
                self.events
                    .quarantined
                    .clone_from(&scratch.events.quarantined);
                self.events
                    .broken_joints
                    .clone_from(&scratch.events.broken_joints);
                self.moved_bodies.clone_from(&scratch.moved_bodies);
                self.last_log.clone_from(&scratch.log);
                self.profile = scratch.profile.clone();
                self.epoch = epoch;
                self.epoch_kind = epoch_kind;
                self.friction_combiner = friction;
                self.restitution_combiner = restitution;
                (
                    self.static_bvh_dirty,
                    self.sleeping_bvh_dirty,
                    self.awake_bvh_dirty,
                ) = scratch.before.bvh_dirty;
                self.moves.clone_from(&scratch.moves);
                self.move_errors.clone_from(&scratch.move_errors);
                self.recycle_snapshot(&mut scratch.before);
                Err(TransactionError::Operation(cause))
            }
        }
    }

    /// Counts unique next-step candidates, including inactive sensors and sleeping hook
    /// overlaps. Returns [`PhysicsError::CapacityExceeded`] as soon as the count exceeds `limit`.
    pub fn count_awake_candidate_pairs_up_to(&self, limit: usize) -> Result<usize, PhysicsError> {
        let mut seen = alloc::collections::BTreeSet::<baryx_core::pair_table::PairKey>::new();
        let mut push_pair = |a: u32, b: u32| -> Result<(), PhysicsError> {
            let key = baryx_core::pair_table::PairKey::new(a, b);
            if seen.insert(key) && seen.len() > limit {
                return Err(PhysicsError::CapacityExceeded);
            }
            Ok(())
        };
        let mut visit_shape = |id: u32,
                               layer_mask: u8,
                               require_sensor: bool|
         -> Result<(), PhysicsError> {
            let Some(s) = self.shapes.get(id as usize) else {
                return Ok(());
            };
            if !s.alive {
                return Ok(());
            }
            let bi = s.body_id.index as usize;
            let b = &self.bodies[bi];
            if b.disabled || b.quarantined {
                return Ok(());
            }
            let aabb = baryx_geom2d::compute_validated_aabb_2d(&s.shape, self.fixture_transform(s));
            if !aabb.min.is_finite() || !aabb.max.is_finite() {
                return Ok(());
            }
            let bounds = contacts::padded_bounds(aabb, &self.config);
            let mut err: Result<(), PhysicsError> = Ok(());
            self.visit_aabb_layers(layer_mask, bounds, s.filter, |other| {
                if err.is_err() || other == id {
                    return;
                }
                let Some(o) = self.shapes.get(other as usize) else {
                    return;
                };
                if !o.alive || o.body_id == s.body_id {
                    return;
                }
                let ob = &self.bodies[o.body_id.index as usize];
                if ob.disabled || ob.quarantined || !s.filter.matches(o.filter) {
                    return;
                }
                if require_sensor && !s.is_sensor && !o.is_sensor {
                    return;
                }
                let other_aabb =
                    baryx_geom2d::compute_validated_aabb_2d(&o.shape, self.fixture_transform(o));
                if !other_aabb.min.is_finite() || !other_aabb.max.is_finite() {
                    return;
                }
                let other_bounds = contacts::padded_bounds(other_aabb, &self.config);
                if !bounds.intersects(other_bounds) {
                    return;
                }
                err = push_pair(id, other);
            });
            err
        };
        for &bi in &self.active {
            if !self.bodies[bi].awake {
                continue;
            }
            let mut sid = self.bodies[bi].first_shape;
            while let Some(s) = self.shapes.get(sid as usize) {
                let next = s.next_body_shape;
                visit_shape(sid, contacts::LAYER_ALL, false)?;
                sid = next;
            }
        }
        for &sid in &self.inactive_sensors {
            let Some(s) = self.shapes.get(sid as usize) else {
                continue;
            };
            let is_static = self
                .body_slots
                .get(s.body_id.index as usize)
                .is_some_and(|slot| slot.body_type() == BodyType::Static);
            let mask = if is_static {
                contacts::LAYER_SLEEPING
            } else {
                contacts::LAYER_STATIC | contacts::LAYER_SLEEPING
            };
            visit_shape(sid, mask, true)?;
        }
        if self.bodies.sleeping_count() != 0 {
            for c in &self.contacts {
                if self.sleeping_hook_overlap(c) {
                    push_pair(c.key.shape_a, c.key.shape_b)?;
                }
            }
        }
        Ok(seen.len())
    }

    fn capacity_usage(&self) -> CapacityUsage {
        CapacityUsage {
            bodies: self.body_count(),
            shapes: self.shape_ids.live_count(),
            pairs: self.candidate_pairs.len(),
        }
    }

    /// Validates that live bodies, shapes, dense-slot ceilings, spare pages, and next-step awake
    /// broadphase candidate pairs all fit within the requested rollback capacity budget.
    pub fn validate_rollback_capacity(
        &self,
        bodies: usize,
        shapes: usize,
        pairs: usize,
        pages: usize,
    ) -> Result<(), PhysicsError> {
        RollbackCapacity {
            bodies,
            shapes,
            pairs,
            pages,
        }
        .validate_request(self.capacity_usage())?;
        self.count_awake_candidate_pairs_up_to(pairs)?;
        Ok(())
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
            friction: self.friction_combiner,
            restitution: self.restitution_combiner,
        }
    }

    /// Restores the world state bit-for-bit from `snapshot` (**0 steady-state allocations**).
    pub fn restore_snapshot(
        &mut self,
        snapshot: &World2dCoreSnapshot<Pos>,
    ) -> Result<(), PhysicsError> {
        self.restore_state(snapshot)?;
        self.finish_snapshot_restore();
        Ok(())
    }

    pub(super) fn finish_snapshot_restore(&mut self) {
        self.events.clear_preserving_capacity();
        self.moved_bodies.clear();
        self.moves.clear();
        self.move_errors.clear();
        self.last_log.clear();

        // A public restore publishes a new query epoch with rebuilt caches.
        self.static_bvh_dirty = true;
        self.sleeping_bvh_dirty = true;
        self.awake_bvh_dirty = true;
        self.commit_query_epoch();
    }

    // Command rollback restores simulation state within the same committed tick.
    pub(super) fn restore_state(
        &mut self,
        snapshot: &World2dCoreSnapshot<Pos>,
    ) -> Result<(), PhysicsError> {
        if !snapshot.valid {
            return Err(PhysicsError::InvalidParameter);
        }
        self.restore_core(snapshot);
        Ok(())
    }
    // An interrupted solve can leave only its active slots populated. Keep the
    // sentinel entries for sleeping and static slots across rollback and retry.
    pub(super) fn reset_active_indices(&mut self) {
        for &i in &self.active {
            if let Some(d) = self.dense.get_mut(i) {
                *d = u32::MAX;
            }
            if let Some(enc) = self.solver_scratch.body_to_encoded.get_mut(i) {
                *enc = STATIC_DUMMY_ENCODED;
            }
        }
    }
    fn restore_core(&mut self, snapshot: &World2dCoreSnapshot<Pos>) {
        self.disabled_pairs.clear();
        self.hook_cache.clear();
        self.recasts.extra.solved.clear();
        let same_origin = self.origin.to_dvec2() == snapshot.origin.to_dvec2();
        self.origin = snapshot.origin;
        snapshot.custom.copy_to(&mut self.custom);
        self.custom.adopt_handles();
        self.undo.recording = false;
        self.reset_active_indices();
        self.wake_queue.clear();
        self.joint_topology_len = None;
        self.ignored.clone_from(&snapshot.ignored);
        self.step_index = snapshot.step_index;
        self.prev_substep_h = snapshot.prev_substep_h;
        self.gravity = snapshot.gravity;
        let same_shapes = Arc::ptr_eq(&self.shape_revision, &snapshot.shape_revision);
        let same_layout = !self.has_unplaced_awake_proxies
            && same_shapes
            && same_origin
            && self.bodies.len() == snapshot.bodies.len()
            && self.config.linear_slop == snapshot.config.linear_slop
            && self.config.speculative_distance == snapshot.config.speculative_distance;
        let same_layout = same_layout && self.bodies.same_fixed_sets(&snapshot.bodies);
        if same_layout {
            let same_sleepers = self.bodies.same_sleepers(&snapshot.bodies);
            if !same_sleepers {
                snapshot
                    .bodies
                    .changed_sleeping_poses(&self.bodies, &mut self.wake_queue);
            }
            // Include both endpoints for sleep and wake transitions.
            for &id in self.bodies.awake().iter().chain(
                snapshot
                    .bodies
                    .awake()
                    .iter()
                    .filter(|&&id| !self.bodies.in_awake_set(id)),
            ) {
                let i = id as usize;
                let old = &self.bodies[i];
                let new = &snapshot.bodies[i];
                if new.first_shape != u32::MAX
                    && (old.transform != new.transform
                        || (Pos::DOUBLE
                            && self.bodies.history(i).current
                                != snapshot.bodies.history(i).current)
                        || old.awake != new.awake
                        || old.disabled != new.disabled
                        || old.quarantined != new.quarantined)
                {
                    self.wake_queue.push(i);
                }
            }
        }
        self.bodies.restore_from(&snapshot.bodies);
        self.config = snapshot.config;
        self.awake_bvh.set_margin(self.config.awake_bvh_margin());
        self.limits = snapshot.limits;
        self.body_slots
            .restore_from_pooled(&snapshot.body_slots, &mut self.slot_pool);
        self.body_user_data
            .restore_from_pooled(&snapshot.body_user_data, &mut self.user_pool);
        snapshot.body_ids.copy_into(&mut self.body_ids);
        snapshot.shape_ids.copy_into(&mut self.shape_ids);

        snapshot.joint_ids.copy_into(&mut self.joint_ids);
        self.compounds.clone_from(&snapshot.compounds);

        self.targets.clone_from(&snapshot.targets);
        if !same_shapes {
            self.shapes.clone_from(&snapshot.shapes);
            self.hooked_shape_count = self.count_hooked_shapes();
            self.rank_cache.0.epoch = None;
            self.shape_revision.clone_from(&snapshot.shape_revision);
            self.sensor_count = self
                .shapes
                .iter()
                .filter(|s| s.alive && s.is_sensor)
                .count();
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
        self.joints.restore_from(&snapshot.joints);
        self.passages.clone_from(&snapshot.passages);
        self.latches.clone_from(&snapshot.latches);
        self.removals.invalidate();
        self.removals.retired = false;
        self.active.clone_from(&snapshot.active);
        self.pending_sleep.clone_from(&snapshot.pending_sleep);
        self.unstepped_start_asleep
            .restore(&snapshot.unstepped_start_asleep);
        self.pending_contact_wake = snapshot.pending_contact_wake;
        self.sleeping_totals = snapshot.sleeping_totals;
        self.sleeping_contacts
            .clone_from(&snapshot.sleeping_contacts);
        self.changed_statics.clone_from(&snapshot.changed_statics);
        self.contacts.clear();
        self.candidate_pairs.clear();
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
pub struct CoreCheckpoint2d<Pos: WorldPos2 = Vec2> {
    moves: Vec<BodyMoveRecord2d<Pos::Transform>>,
    move_errors: Vec<[DVec2; 2]>,
    before: World2dCoreSnapshot<Pos>,
    publication: Option<SyncPublication>,
}
impl<Pos: WorldPos2> core::fmt::Debug for CoreCheckpoint2d<Pos> {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("CoreCheckpoint2d")
            .field("moves", &self.moves.len())
            .field("has_publication", &self.publication.is_some())
            .finish()
    }
}
/// Scratch for [World2d::try_core_transaction].
pub type World2dCoreCheckpoint = CoreCheckpoint2d;
impl<Pos: WorldPos2> CoreCheckpoint2d<Pos> {
    fn capture(&mut self, w: &World2dCore<Pos>) {
        w.capture_core(&mut self.before);
        self.moves.clone_from(&w.moves);
        self.move_errors.clone_from(&w.move_errors);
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
            p.friction = w.friction_combiner;
            p.restitution = w.restitution_combiner;
        } else {
            self.publication = Some(w.sync_publication());
        }
    }
    fn finish(&mut self, w: &mut World2dCore<Pos>, rollback: bool) {
        if rollback && let Some(p) = &mut self.publication {
            w.custom.owner = p.owner.take();
            w.restore_core(&self.before);
            w.finish_snapshot_restore();
            core::mem::swap(&mut w.moves, &mut self.moves);
            core::mem::swap(&mut w.move_errors, &mut self.move_errors);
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
impl<Pos: WorldPos2> storage::World2d<Pos> {
    /// Commit on success or restore core state, query epoch and published outputs on error.
    /// Host-owned state remains the caller’s responsibility.
    /// Reuse scratch for allocation-free steady-state edits after warmup.
    pub fn try_core_transaction<T>(
        &mut self,
        scratch: &mut CoreCheckpoint2d<Pos>,
        f: impl FnOnce(&mut Self) -> Result<T, PhysicsError>,
    ) -> Result<T, PhysicsError> {
        scratch.capture(self);
        let result = f(self);
        scratch.finish(self, result.is_err());
        result
    }
}

#[cfg(feature = "f64-world")]
/// Reusable checkpoint for a double-precision world.
pub type CoreCheckpoint2dF64 = CoreCheckpoint2d<DVec2>;
#[cfg(feature = "f64-world")]
/// Scratch for [World2dF64::try_core_transaction].
pub type World2dF64CoreCheckpoint = CoreCheckpoint2dF64;

// IdPool exposes in-place copy but no capacity constructor. Start with a
// fully vacant destination to provision both the generation table and free
// heap, then copy back the exact live state, including epoch and generations.
fn reserve_ids(pool: &mut IdPool, count: usize) -> Result<(), PhysicsError> {
    if count == 0 {
        return Ok(());
    }
    let mut vacant = Vec::new();
    reserve(&mut vacant, count)?;
    vacant.resize(count, 2);
    let mut reserved = IdPool::from_binary(0, &vacant)?;
    pool.copy_into(&mut reserved);
    *pool = reserved;
    Ok(())
}
fn reserve<T>(v: &mut Vec<T>, count: usize) -> Result<(), PhysicsError> {
    v.try_reserve(count.saturating_sub(v.len()))
        .map_err(|_| PhysicsError::CapacityExceeded)
}
impl<Pos: WorldPos2> storage::World2d<Pos> {
    /// Estimate occupied flat simulation and contact storage, excluding scratch and shared pages.
    pub fn estimated_tier1_bytes(&self) -> usize {
        use core::mem::size_of_val;
        self.bodies.awake().len() * core::mem::size_of::<(BodyData2d, Pos::History)>()
            + size_of_val(self.targets.as_slice())
            + size_of_val(self.joints.as_slice())
            + size_of_val(self.active.as_slice())
            + size_of_val(self.contacts.as_slice())
            + size_of_val(self.passages.as_slice())
            + size_of_val(self.latches.as_slice())
            + size_of_val(self.changed_statics.as_slice())
            + self.unstepped_start_asleep.bytes()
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
        RollbackCapacity {
            bodies,
            shapes,
            pairs,
            pages,
        }
        .validate_reservation(self.capacity_usage())?;
        let limit_bodies = bodies;
        let limit_shapes = shapes;
        let bodies = bodies.max(self.bodies.len());
        let shapes = shapes.max(self.shapes.len());
        if Pos::DOUBLE {
            reserve(&mut self.moves, bodies)?;
            reserve(&mut self.move_errors, bodies)?;
        }
        self.bodies
            .try_reserve(bodies.saturating_sub(self.bodies.len()))?;
        reserve(&mut self.targets, bodies)?;
        reserve(&mut self.moved_bodies, bodies)?;
        reserve(&mut self.active, bodies)?;
        reserve(&mut self.pending_sleep, bodies)?;
        self.unstepped_start_asleep.reserve(bodies, bodies)?;
        reserve(&mut self.changed_statics, bodies)?;
        reserve(&mut self.sleep_flags, bodies)?;
        reserve(&mut self.dense, bodies)?;
        reserve(&mut self.wake_queue, bodies)?;
        reserve(&mut self.sweep_segments, bodies)?;
        reserve(&mut self.sweep_hits, pairs)?;
        reserve(&mut self.ccd_contacts, pairs)?;
        reserve(&mut self.slides, bodies)?;
        reserve(&mut self.blocked_slots, bodies)?;
        reserve(&mut self.final_solid_time, bodies)?;
        self.recasts.try_reserve(bodies, shapes, pairs)?;
        reserve(&mut self.events.quarantined, bodies)?;
        reserve(&mut self.events.broken_joints, self.joints.len().max(pairs))?;
        reserve(&mut self.solver_scratch.motion_bounds, bodies)?;
        reserve(&mut self.solver_scratch.dynamic_awake_bodies, bodies)?;
        reserve(&mut self.solver_scratch.awake_states, bodies)?;
        reserve(&mut self.solver_scratch.readonly_states, bodies)?;
        reserve(&mut self.solver_scratch.awake_travel, bodies)?;
        reserve(&mut self.solver_scratch.readonly_travel, bodies)?;
        reserve(&mut self.solver_scratch.awake_allow_fast_rot, bodies)?;
        reserve(&mut self.solver_scratch.target_angles, bodies)?;
        reserve(&mut self.solver_scratch.body_to_encoded, bodies)?;
        self.joints.reserve_spares()?;
        self.sleeping_contacts.reserve_spares()?;
        self.rank_cache.0.try_reserve(shapes)?;
        reserve(&mut self.shapes, shapes)?;
        self.awake_bvh.reserve(shapes)?;
        self.sleeping_bvh.reserve(shapes)?;
        self.static_bvh.reserve(shapes)?;
        reserve(&mut self.static_leaves, shapes)?;
        reserve(&mut self.shape_proxies, shapes)?;
        reserve(&mut self.changed_shapes, shapes)?;
        reserve(&mut self.moved_mask, shapes)?;
        reserve(&mut self.sweep_leaves, shapes)?;

        reserve(&mut self.candidate_pairs, pairs)?;
        reserve(&mut self.contacts, pairs)?;
        reserve(&mut self.sleeping_contacts, pairs)?;
        reserve(&mut self.next_contacts, pairs)?;
        reserve(&mut self.islands.active_slots, bodies)?;
        reserve(&mut self.islands.contact_edges, pairs)?;
        self.islands.stream.reserve(pairs)?;
        self.islands.box_cache.axes.reserve(pairs)?;
        reserve(&mut self.islands.fixtures, shapes)?;
        reserve(&mut self.welded_indices, pairs)?;
        reserve(&mut self.disabled_pairs, pairs)?;
        reserve(&mut self.hook_cache, pairs)?;
        reserve(&mut self.passages, pairs)?;
        reserve(&mut self.latches, pairs)?;
        reserve(&mut self.events.contacts, pairs)?;
        reserve(&mut self.events.sensors, pairs.saturating_mul(2))?;
        reserve(&mut self.sweep_sensor_hits, pairs)?;
        self.pending_lifecycle_events.try_reserve(pairs)?;
        let joint_budget = self.joints.len().max(pairs);
        self.removals
            .reserve(bodies, joint_budget.saturating_add(pairs))?;
        reserve_ids(&mut self.body_ids, bodies)?;
        reserve_ids(&mut self.shape_ids, shapes)?;
        self.trial_mut().try_reserve(bodies, pairs, joint_budget)?;
        self.undo.try_reserve(bodies, pairs, joint_budget)?;
        self.user_pool.try_reserve_pages_only(pages)?;
        self.user_pool
            .try_reserve_directories(pages, bodies.div_ceil(512))?;
        self.slot_pool.try_reserve_pages_only(pages)?;
        // Each dirty page may belong to a distinct live branch.
        self.slot_pool
            .try_reserve_directories(pages, bodies.div_ceil(256))?;
        self.limits = Some((limit_bodies, limit_shapes, pairs));
        Ok(())
    }
}

/// Reusable transaction buffer for zero-allocation [`World2dCore::try_sync_transaction_with_scratch`].
pub struct SyncTransactionScratch2d<Pos: WorldPos2 = Vec2> {
    before: World2dCoreSnapshot<Pos>,
    candidates: Vec<(u32, u32)>,
    events: StepEvents,
    moved_bodies: Vec<BodyMoveRecord2d>,
    log: DeterminismLog,
    profile: StepProfile2d,
    moves: Vec<BodyMoveRecord2d<Pos::Transform>>,
    move_errors: Vec<[DVec2; 2]>,
}

/// Double-precision reusable transaction buffer for [`World2dF64`].
#[cfg(feature = "f64-world")]
pub type SyncTransactionScratch2dF64 = SyncTransactionScratch2d<DVec2>;

impl<Pos: WorldPos2> Default for SyncTransactionScratch2d<Pos> {
    fn default() -> Self {
        Self {
            before: World2dCoreSnapshot::default(),
            candidates: Vec::new(),
            events: StepEvents::default(),
            moved_bodies: Vec::new(),
            log: DeterminismLog::default(),
            profile: StepProfile2d::default(),
            moves: Vec::new(),
            move_errors: Vec::new(),
        }
    }
}
