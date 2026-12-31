//! Transactional synchronization batches and awake broadphase capacity validation for `World3dCore`.

use super::*;

/// Reusable transaction buffer for zero-allocation [`World3dCore::try_sync_transaction_with_scratch`].
pub struct SyncTransactionScratch3d<P: WorldPos3 = Vec3> {
    before: Snapshot<P>,
    events: StepEvents,
    moves: Vec<BodyMoveRecord3d<P>>,
    log: DeterminismLog,
    profile: StepProfile3d,
    candidates: Vec<PairKey>,
}

/// Double-precision reusable transaction buffer for [`World3dF64`].
#[cfg(feature = "f64-world")]
pub type SyncTransactionScratch3dF64 = SyncTransactionScratch3d<DVec3>;

impl<P: WorldPos3> Default for SyncTransactionScratch3d<P> {
    fn default() -> Self {
        Self {
            before: Snapshot::default(),
            events: StepEvents::default(),
            moves: Vec::new(),
            log: DeterminismLog::default(),
            profile: StepProfile3d::default(),
            candidates: Vec::new(),
        }
    }
}

impl<P: WorldPos3> World3dCore<P> {
    /// Counts unique awake broadphase candidate pairs (including static/sleeping/chunk overlaps,
    /// planes, parked sensors, and awake articulation pairs that emit contact rows) up to
    /// `limit`, returning [`PhysicsError::CapacityExceeded`] immediately if the budget is exceeded.
    pub fn count_awake_candidate_pairs_up_to(&self, limit: usize) -> Res<usize> {
        let mut seen = alloc::collections::BTreeSet::<PairKey>::new();
        let mode = self.s.config.simd_mode;
        let spec = self.s.config.speculative_distance;
        let mut push_pair = |a: u32, b: u32| -> Res {
            let key = PairKey::new(a, b);
            if seen.insert(key) && seen.len() > limit {
                return Err(PhysicsError::CapacityExceeded);
            }
            Ok(())
        };
        let ctx = self.query_context();
        // Hook-converted pairs lack permanent sensor proxies but detect rechecks
        // parked endpoints whenever hooks are present.
        if !self.s.sets.sleeping_directory().is_empty() {
            for e in &self.s.sensors.prev {
                if e.sensor_shape.generation & 1 != 0
                    && e.visitor_shape.generation & 1 != 0
                    && self.s.slot(e.sensor_body)?.set_index != SET_AWAKE
                    && self.s.slot(e.visitor_body)?.set_index != SET_AWAKE
                    && !self.s.shape(e.sensor_shape)?.data().is_sensor
                {
                    push_pair(e.sensor_shape.index, e.visitor_shape.index)?;
                }
            }
        }
        if !self.dirty {
            for &key in &self.broad.parked_sensors {
                let (a, b) = key.shapes();
                push_pair(a, b)?;
            }
        } else if !self.s.sensors.ids.is_empty()
            && self.s.sets.sleeping_directory().iter().any(Option::is_some)
        {
            for &sid in &self.s.sensors.ids {
                let Ok(sh) = self.s.shape(sid) else {
                    continue;
                };
                let Ok(slot) = self.s.slot(sh.owner) else {
                    continue;
                };
                if slot.set_index != SET_STATIC && slot.set_index < FIRST_SLEEPING_SET {
                    continue;
                }
                let da = sh.data();
                if !da.is_sensor || da.shape.is_empty() {
                    continue;
                }
                let is_plane = matches!(da.shape.baked(), Shape3d::HalfSpace(_));
                if is_plane {
                    let owner_sim = self.s.sim(slot);
                    for slab in self.s.sets.sleeping_directory().iter().flatten() {
                        for body in &slab.bodies {
                            let mut cur = body.head;
                            while let Some(oid) = cur {
                                let osh = self.s.shape(oid)?;
                                cur = osh.next;
                                let do_shape = osh.data();
                                if osh.owner != sh.owner
                                    && !do_shape.shape.is_empty()
                                    && da.filter.matches(do_shape.filter)
                                    && planes::intersects(owner_sim, da, self.s.bounds(osh), 0.)
                                {
                                    push_pair(sid.index, oid.index)?;
                                }
                            }
                        }
                    }
                    continue;
                }
                let bounds = self.s.bounds(sh);
                let mut err: Res = Ok(());
                let filter = QueryFilter3d {
                    collision: da.filter,
                    ..QueryFilter3d::ALL
                };
                ctx.visit(bounds, filter, false, |other, other_body| {
                    if err.is_err() || other.id.index == sid.index || other.owner == sh.owner {
                        return;
                    }
                    let Ok(oslot) = self.s.slot(other.owner) else {
                        return;
                    };
                    let parked_pair = (slot.set_index >= FIRST_SLEEPING_SET
                        && (oslot.set_index >= FIRST_SLEEPING_SET
                            || oslot.set_index == SET_STATIC))
                        || (slot.set_index == SET_STATIC && oslot.set_index >= FIRST_SLEEPING_SET);
                    if !parked_pair {
                        return;
                    }
                    let do_shape = other.data();
                    if do_shape.shape.is_empty() {
                        return;
                    }
                    let hit = if matches!(do_shape.shape.baked(), Shape3d::HalfSpace(_)) {
                        planes::intersects(other_body, do_shape, bounds, 0.)
                    } else {
                        bounds.intersects(self.s.bounds(other))
                    };
                    if hit {
                        err = push_pair(sid.index, other.id.index);
                    }
                });
                err?;
                if slot.set_index >= FIRST_SLEEPING_SET {
                    self.s
                        .chunks
                        .visit(chunk_search(bounds, spec), da.filter, mode, |i| {
                            let other = self.s.by_index(i);
                            if err.is_ok()
                                && other.owner != sh.owner
                                && !other.data().shape.is_empty()
                                && bounds.intersects(self.s.bounds(other))
                            {
                                err = push_pair(sid.index, i);
                            }
                        });
                    err?;
                }
            }
        }
        for body in &self.s.sets.awake_set.sims {
            let slot = self.s.slot(body.id)?;
            let dynamic = slot.body_type() == BodyType::Dynamic;
            let mut cursor = body.head;
            while let Some(id) = cursor {
                let sh = self.s.shape(id)?;
                cursor = sh.next;
                let da = sh.data();
                if da.shape.is_empty() {
                    continue;
                }
                let bounds = self.s.bounds(sh);
                let mut err: Res = Ok(());
                let filter = QueryFilter3d {
                    collision: da.filter,
                    ..QueryFilter3d::ALL
                };
                ctx.visit(bounds, filter, false, |other, other_body| {
                    if err.is_err() || other.id.index == id.index || other.owner == body.id {
                        return;
                    }
                    let Ok(oslot) = self.s.slot(other.owner) else {
                        return;
                    };
                    if oslot.set_index == SET_DISABLED {
                        return;
                    }
                    let do_shape = other.data();
                    if matches!(do_shape.shape.baked(), Shape3d::HalfSpace(_)) {
                        if (dynamic || da.is_sensor || do_shape.is_sensor)
                            && planes::intersects(other_body, do_shape, bounds, spec * 0.5)
                        {
                            err = push_pair(id.index, other.id.index);
                        }
                        return;
                    }
                    if !bounds.intersects(self.s.bounds(other)) {
                        return;
                    }
                    err = push_pair(id.index, other.id.index);
                });
                err?;
                if !self.s.chunks.entries.is_empty() {
                    self.s
                        .chunks
                        .visit(chunk_search(bounds, spec), da.filter, mode, |other_idx| {
                            if err.is_err() || other_idx == id.index {
                                return;
                            }
                            let other = self.s.by_index(other_idx);
                            if other.owner == body.id {
                                return;
                            }
                            let Ok(oslot) = self.s.slot(other.owner) else {
                                return;
                            };
                            if oslot.set_index == SET_DISABLED {
                                return;
                            }
                            if !bounds.intersects(self.s.bounds(other)) {
                                return;
                            }
                            err = push_pair(id.index, other_idx);
                        });
                    err?;
                }
            }
        }
        #[cfg(feature = "articulation")]
        if self.s.trees.any_awake() {
            return Ok(seen.len() + self.count_tree_pairs(limit - seen.len())?);
        }
        Ok(seen.len())
    }

    /// Validates that live bodies, shapes, dense-slot ceilings, CoW pages, and next-step awake
    /// broadphase candidate pairs all fit within the requested rollback capacity budget.
    pub fn validate_rollback_capacity(
        &self,
        bodies: usize,
        shapes: usize,
        pairs: usize,
        pages: usize,
    ) -> Res {
        use baryx_core::capacity::{CapacityUsage, RollbackCapacity};
        RollbackCapacity {
            bodies,
            shapes,
            pairs,
            pages,
        }
        .validate_request(CapacityUsage {
            bodies: self.body_count(),
            shapes: self.s.ids.shape.live_count(),
            pairs: self.broad.candidates.len(),
        })?;
        self.count_awake_candidate_pairs_up_to(pairs)?;
        Ok(())
    }

    /// Run a fallible synchronization batch that may step or replace the world.
    /// Includes world-owned constraints and the previous query and step publication.
    ///
    /// Distinguishes recoverable operation errors ([`TransactionError::Operation`]) from fatal
    /// snapshot rescue failures ([`TransactionError::RescueFailed`]). For zero-allocation
    /// high-frequency transactions, prefer [`Self::try_sync_transaction_with_scratch`].
    pub fn try_sync_transaction<T, E>(
        &mut self,
        run: impl FnOnce(&mut Self) -> Result<T, E>,
    ) -> Result<T, TransactionError<E>> {
        let mut scratch = SyncTransactionScratch3d::default();
        self.try_sync_transaction_with_scratch(&mut scratch, run)
    }

    /// Run a fallible synchronization batch reusing caller-owned snapshot and publication scratch.
    ///
    /// Recycles the snapshot before returning so CoW pages are released immediately while hot
    /// buffer capacities stay warm across calls.
    pub fn try_sync_transaction_with_scratch<T, E>(
        &mut self,
        scratch: &mut SyncTransactionScratch3d<P>,
        run: impl FnOnce(&mut Self) -> Result<T, E>,
    ) -> Result<T, TransactionError<E>> {
        self.capture_snapshot(&mut scratch.before);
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
        scratch.moves.clone_from(&self.moves);
        scratch.log.clone_from(&self.log);
        scratch.profile = self.profile.clone();
        scratch.candidates.clone_from(&self.broad.candidates);
        let epoch = self.epoch;
        let epoch_kind = self.epoch_kind;
        let dirty = self.dirty;
        let combiners = self.combiners;
        let owner = self.s.custom.owner.clone();

        let result = run(self);
        match result {
            Ok(value) => {
                self.recycle_snapshot(&mut scratch.before);
                Ok(value)
            }
            Err(cause) => {
                // Whole-world decode may have replaced the process-local binding identity.
                self.s.custom.owner = owner;
                if let Err(rescue) = self.restore_snapshot(&scratch.before) {
                    self.recycle_snapshot(&mut scratch.before);
                    return Err(TransactionError::RescueFailed { cause, rescue });
                }
                self.events.contacts.clone_from(&scratch.events.contacts);
                self.events.sensors.clone_from(&scratch.events.sensors);
                self.events
                    .quarantined
                    .clone_from(&scratch.events.quarantined);
                self.events
                    .broken_joints
                    .clone_from(&scratch.events.broken_joints);
                self.moves.clone_from(&scratch.moves);
                self.log.clone_from(&scratch.log);
                self.profile = scratch.profile.clone();
                self.epoch = epoch;
                self.epoch_kind = epoch_kind;
                self.dirty = dirty;
                self.broad.candidates.clone_from(&scratch.candidates);
                self.combiners = combiners;
                self.recycle_snapshot(&mut scratch.before);
                Err(TransactionError::Operation(cause))
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sphere() -> ShapeDesc3d {
        ShapeDesc3d::new(Shape3d::Sphere(Sphere3d::try_new(0.5).unwrap()))
    }
    #[test]
    fn exhausted_dense_shape_slot_does_not_wake_owner() {
        let mut w = World3d::new();
        let body = w.create_body(BodyDesc3d::dynamic_at(Vec3::ZERO)).unwrap();
        w.set_body_sleeping(body, true).unwrap();
        let time = w.body_sleep_time(body);
        assert!(time.unwrap() > 0.);
        // Retired slots exhaust the index space without hitting the live limit.
        Arc::make_mut(&mut w.s.ids).shape =
            IdPool::from_binary(0, &alloc::vec![0;baryx_core::MAX_DENSE_SLOTS]).unwrap();
        assert_eq!(
            w.attach_shape(body, sphere()),
            Err(PhysicsError::CapacityExceeded)
        );
        assert_eq!(w.is_body_awake(body), Some(false));
        assert_eq!(w.body_sleep_time(body), time);
    }
    fn check_budget(w: &World3d, count: usize) {
        assert_eq!(w.count_awake_candidate_pairs_up_to(count), Ok(count));
        assert_eq!(
            w.count_awake_candidate_pairs_up_to(count - 1),
            Err(PhysicsError::CapacityExceeded)
        );
        assert_eq!(
            w.validate_rollback_capacity(8, 8, count - 1, 2),
            Err(PhysicsError::CapacityExceeded)
        );
        assert_eq!(w.validate_rollback_capacity(8, 8, count, 2), Ok(()));
    }
    #[test]
    fn sleeping_hook_sensor_is_rechecked_against_the_budget() {
        struct Sensor;
        impl PhysicsHooks3d for Sensor {
            fn hook_scope(&self) -> ContactHookScope {
                ContactHookScope::All
            }
            fn modify_solver_contacts(&self, c: &mut SolverContact3d) {
                c.mode = ContactResponseMode::Sensor;
            }
        }
        let mut w = World3d::new();
        w.set_gravity(Vec3::ZERO).unwrap();
        let floor = w.create_body(BodyDesc3d::static_at(Vec3::ZERO)).unwrap();
        w.attach_shape(floor, sphere()).unwrap();
        let visitor = w
            .create_body(BodyDesc3d::dynamic_at(Vec3::Y * 0.9))
            .unwrap();
        w.attach_shape(visitor, sphere()).unwrap();
        w.step_with_hooks(1. / 60., &InlineScheduler, &Sensor)
            .unwrap();
        w.set_body_sleeping(visitor, true).unwrap();
        w.sync_queries().unwrap();
        assert_eq!(w.s.sensors.prev.len(), 1);
        assert!(w.s.sensors.ids.is_empty());
        check_budget(&w, 1);
    }

    #[test]
    fn parked_sensor_in_dirty_world_includes_chunk_speculative_margin() {
        let mut w = World3d::try_with_config(
            Vec3::ZERO,
            SolverConfig {
                speculative_distance: 0.02,
                ..Default::default()
            },
        )
        .unwrap();
        w.mount_static_chunk(StaticChunkBvh4_3d::prepare(
            DVec3::ZERO,
            alloc::vec![Bvh4Leaf3d {
                bounds: Aabb3::new(Vec3::splat(-0.5), Vec3::splat(0.5)),
                leaf_id: 7,
                tie_key: 0,
                filter: CollisionFilter::ALL,
            }],
        ))
        .unwrap();
        let mut d = BodyDesc3d::dynamic_at(Vec3::X * 1.015);
        d.start_asleep = true;
        let visitor = w.create_body(d).unwrap();
        let mut zone = sphere();
        zone.is_sensor = true;
        w.attach_shape(visitor, zone).unwrap();
        assert!(w.dirty);
        assert_eq!(w.is_body_awake(visitor), Some(false));
        check_budget(&w, 1);
        w.sync_queries().unwrap();
        check_budget(&w, 1);
    }

    #[test]
    fn one_spare_page_cannot_partially_commit_quarantine_across_two_pages() {
        let mut w = World3d::new();
        w.set_gravity(-Vec3::Y * 1e20).unwrap();
        for i in 0..257 {
            let id = w
                .create_body(BodyDesc3d::dynamic_at(Vec3::X * (i as f32 * 3.)))
                .unwrap();
            w.attach_shape(id, sphere()).unwrap();
            if i == 0 {
                w.set_body_gravity_scale(id, 1e20).unwrap();
            }
        }
        w.reserve_rollback_capacity(257, 257, 512, 1).unwrap();
        let mut snap = World3dSnapshot::default();
        w.capture_snapshot(&mut snap);
        let before = w.state_digest(DigestMode::ExactInternal).unwrap();
        assert_eq!(w.step(1. / 60.), Err(PhysicsError::CapacityExceeded));
        assert_eq!(w.state_digest(DigestMode::ExactInternal).unwrap(), before);
    }

    #[test]
    fn both_no_journal_event_buffers_cover_cross_generation_churn() {
        let mut w = World3d::new();
        w.reserve_rollback_capacity(64, 64, 32, 2).unwrap();
        assert!(!w.needs_step_journal(1. / 60., None));
        for _ in 0..2 {
            w.swap_outputs();
            assert!(w.events.contacts.capacity() >= 64);
            assert!(w.events.sensors.capacity() >= 64);
            assert!(w.events.quarantined.capacity() >= 64);
            assert!(w.events.broken_joints.capacity() >= 32);
        }
    }
}
