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
    /// `HalfSpace` planes via the engine's exact plane predicate, and parked sensors) up to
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
                ctx.visit(
                    bounds,
                    filter,
                    slot.set_index >= FIRST_SLEEPING_SET,
                    |other, other_body| {
                        if err.is_err() || other.id.index == sid.index || other.owner == sh.owner {
                            return;
                        }
                        let Ok(oslot) = self.s.slot(other.owner) else {
                            return;
                        };
                        let parked_pair = (slot.set_index >= FIRST_SLEEPING_SET
                            && (oslot.set_index >= FIRST_SLEEPING_SET
                                || oslot.set_index == SET_STATIC))
                            || (slot.set_index == SET_STATIC
                                && oslot.set_index >= FIRST_SLEEPING_SET);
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
                    },
                );
                err?;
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
        check(
            bodies >= self.body_count()
                && shapes >= self.s.ids.shape.live_count()
                && pairs >= self.broad.candidates.len()
                && [bodies, shapes, pairs]
                    .into_iter()
                    .all(|v| v <= baryx_core::MAX_DENSE_SLOTS)
                && pages <= 8192,
        )?;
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
