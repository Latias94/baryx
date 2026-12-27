use super::*;
/// Single precision rollback slot.
pub type World3dSnapshot = Snapshot<Vec3>;
/// Hybrid precision rollback slot.
#[cfg(feature = "f64-world")]
pub type World3dF64Snapshot = Snapshot<DVec3>;
#[derive(Default)]
struct ExtensionState {
    id: u32,
    version: u32,
    bytes: Vec<u8>,
}
/// Reusable two-tier checkpoint. Spatial acceleration scratch is reconstructed locally.
#[derive(Default)]
pub struct Snapshot<P: WorldPos3> {
    s: State<P>,
    extensions: Vec<ExtensionState>,
    valid: bool,
    cold_changed: bool,
    limits: Option<(usize, usize, usize)>,
    pages: usize,
}
impl<P: WorldPos3> RollbackSnapshot for Snapshot<P> {
    fn step_index(&self) -> u64 {
        self.s.tick
    }
}
impl<P: WorldPos3> Snapshot<P> {
    /// Whether both captures share every cold root, without walking individual pages.
    pub fn shares_cold_roots(&self, other: &Self) -> bool {
        let (a, b) = (&self.s, &other.s);
        self.valid
            && other.valid
            && a.ignored.shares_root(&b.ignored)
            && Arc::ptr_eq(&a.ids, &b.ids)
            && Arc::ptr_eq(&a.cold, &b.cold)
            && Arc::ptr_eq(&a.chunks, &b.chunks)
            && Arc::ptr_eq(&a.materials, &b.materials)
            && Arc::ptr_eq(&a.paths, &b.paths)
            && Arc::ptr_eq(a.sets.sleeping_directory(), b.sets.sleeping_directory())
            && a.slots.shares_directory_with(&b.slots)
            && a.shapes.shares_directory_with(&b.shapes)
            && a.users.shares_directory_with(&b.users)
    }
    /// Live Tier-1 payload, excluding shared directories and unused capacity.
    pub fn estimated_tier1_bytes(&self) -> usize {
        self.s.bytes() + self.extensions.iter().map(|e| e.bytes.len()).sum::<usize>()
    }
}
impl<P: WorldPos3> State<P> {
    fn bytes(&self) -> usize {
        let extra = self.custom.bytes() + self.passage.bytes();
        #[cfg(feature = "articulation")]
        let extra = extra + self.trees.bytes();
        size_of::<Self>()
            + self.pending_moves.len() * size_of::<BodyMoveRecord3d<P>>()
            + self.continuous.len() * size_of::<BodyId>()
            + self.sensors.ids.len() * size_of::<ShapeId>()
            + self.sensors.prev.len() * size_of::<SensorEvent>()
            + self.queue.len() * size_of::<query::streaming::Operation>()
            + extra
            + self.sets.awake_set.sims.len()
                * (size_of::<BodySim3d<P>>() + size_of::<BodyState3d>() + 4)
            + self.contacts.bytes()
            + self.links.len() * size_of::<Link>()
            + self.pending.bytes()
    }
    fn copy_to(&self, d: &mut Self, pools: &mut Pools<P>) {
        ::core::mem::replace(&mut d.slots, self.slots.clone()).recycle_into(&mut pools.cow.body);
        ::core::mem::replace(&mut d.users, self.users.clone()).recycle_into(&mut pools.cow.user);
        ::core::mem::replace(&mut d.shapes, self.shapes.clone()).recycle_into(&mut pools.cow.shape);
        self.sets
            .copy_sleeping_into_pooled(&mut d.sets, &mut pools.roots, &mut pools.sleep);
        self.copy_active_to(d);
    }
    fn copy_active_to(&self, d: &mut Self) {
        d.pending_moves.clone_from(&self.pending_moves);
        d.sensors.ids.clone_from(&self.sensors.ids);
        d.sensors.prev.clone_from(&self.sensors.prev);
        d.ignored.clone_from(&self.ignored);
        d.tick = self.tick;
        d.continuous.clone_from(&self.continuous);
        d.queue.clone_from(&self.queue);
        d.watermark = self.watermark;
        d.gravity = self.gravity;
        d.config = self.config;
        d.ids.clone_from(&self.ids);
        d.cold.clone_from(&self.cold);

        #[cfg(feature = "articulation")]
        self.trees.copy_to(&mut d.trees);
        self.custom.copy_to(&mut d.custom);
        self.passage.copy_to(&mut d.passage);
        d.chunks.clone_from(&self.chunks);
        d.paths.clone_from(&self.paths);
        d.materials.clone_from(&self.materials);
        let a = &self.sets.awake_set;
        let b = &mut d.sets.awake_set;
        b.sims.clone_from(&a.sims);
        b.body_indices.clone_from(&a.body_indices);
        b.states.clone_from(&a.states);
        self.contacts.copy_into(&mut d.contacts);
        d.links.clone_from(&self.links);
        d.pending.copy_from(&self.pending);
    }
}
const MIN_RESERVED_DIRECTORIES: usize = 17;

#[inline]
fn dir_budget(pages: usize) -> usize {
    // Reserve at least `pages + 2` directories (floored at 17) so a host holding up to
    // `pages` distinct snapshots retains headroom for the live world, transactional
    // `step()`/`try_core_transaction()` checkpoints, and `WritePlan` preflight probes.
    pages.saturating_add(2).max(MIN_RESERVED_DIRECTORIES)
}

impl CowPools {
    fn reserve(&mut self, bodies: usize, shapes: usize, pages: usize) -> Res {
        let dirs = dir_budget(pages);
        self.body.try_reserve_pages_only(pages)?;
        self.shape.try_reserve_pages_only(pages)?;
        self.user.try_reserve_pages_only(pages)?;
        self.body
            .try_reserve_directories(dirs, bodies.div_ceil(256))?;
        self.shape
            .try_reserve_directories(dirs, shapes.div_ceil(256))?;
        self.user
            .try_reserve_directories(dirs, bodies.div_ceil(512))?;
        self.budget = Some(pages);
        self.widths = (
            bodies.div_ceil(256),
            shapes.div_ceil(256),
            bodies.div_ceil(512),
        );
        Ok(())
    }
}
impl<P> Pools<P> {
    fn install_cow(&mut self, next: CowPools) {
        let original = ::core::mem::replace(&mut self.cow, next);
        if let Some(undo) = &mut self.cow_undo
            && undo.original.is_none()
        {
            undo.original = Some(original);
        } else {
            self.spare_cow = Some(original);
        }
    }
}
impl<P: WorldPos3> World3dCore<P> {
    /// Returns the number of currently registered world extensions.
    #[inline]
    pub fn extension_count(&self) -> usize {
        self.extensions.len()
    }
    /// Install a uniquely identified, versioned extension in canonical ID order.
    pub fn register_extension(&mut self, e: Box<dyn WorldExtension + Send + Sync>) -> Res {
        if self
            .extensions
            .iter()
            .any(|x| x.extension_id() == e.extension_id())
        {
            return Err(PhysicsError::DuplicateOrderKey);
        }
        let index = self
            .extensions
            .partition_point(|x| x.extension_id() < e.extension_id());
        self.extensions.insert(index, e);
        self.owner_checks.insert(index, None);
        Ok(())
    }
    /// Register an extension whose opaque bytes contain required body owners.
    /// The validator receives a live-handle lookup in the staged world. Only
    /// required owners should be checked. Historical contact IDs may be stale.
    /// Validation precedes all restore callbacks for snapshots and binary frames.
    pub fn register_extension_with_owner_check(
        &mut self,
        e: Box<dyn WorldExtension + Send + Sync>,
        validate: OwnerCheck,
    ) -> Res {
        let index = self
            .extensions
            .partition_point(|x| x.extension_id() < e.extension_id());
        self.register_extension(e)?;
        self.owner_checks[index] = Some(validate);
        Ok(())
    }
    /// Estimate current hot payload before extension serialization.
    pub fn estimated_tier1_bytes(&self) -> usize {
        self.s.bytes()
    }
    /// Reserve hot and CoW buffers and bound live bodies, shapes and broadphase pairs.
    ///
    /// Keeps subsequent `step()`, `capture_snapshot()`, `restore_snapshot()`, and `cast_ray()`
    /// calls allocation-free in steady state as long as live counts stay within `(bodies, shapes,
    /// pairs)` and CoW dirty page churn stays within `pages`.
    ///
    /// # Errors
    /// - [`PhysicsError::InvalidParameter`] if `bodies`, `shapes`, or `pairs` is smaller than the
    ///   current live count, if any exceeds [`baryx_core::MAX_DENSE_SLOTS`], or if `pages > 8192`.
    /// - [`PhysicsError::CapacityExceeded`] if backing storage reservation fails.
    pub fn reserve_rollback_capacity(
        &mut self,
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
        reserve(&mut self.moves, bodies)?;
        reserve(&mut self.staging, bodies)?;
        reserve(&mut self.finalized, bodies)?;
        reserve(&mut self.s.pending_moves, bodies)?;
        let a = &mut self.s.sets.awake_set;
        reserve(&mut a.sims, bodies)?;
        reserve(&mut a.states, bodies)?;
        reserve(&mut a.body_indices, bodies)?;
        reserve(&mut self.proxies_by_shape, shapes)?;
        let b = &mut self.broad;
        reserve(&mut b.found, pairs)?;
        reserve(&mut b.keys, pairs)?;
        reserve(&mut b.candidates, pairs)?;
        reserve(&mut b.moved, shapes)?;
        reserve(&mut b.members, bodies)?;
        reserve(&mut b.sleep, bodies)?;
        reserve(&mut b.sleep_nodes, bodies)?;
        if b.sleep_nodes.is_empty() && bodies > 0 {
            for i in 0..bodies as u32 {
                b.sleep_graph.try_add_body(i, true)?;
            }
            for i in 0..bodies as u32 {
                b.sleep_graph.remove_body(i);
            }
        }
        b.ccd.reserve(bodies, shapes)?;
        self.solver
            .reserve(bodies, pairs, self.s.config.simd_mode)?;
        self.solver
            .reserve_groups(bodies, pairs, self.s.config.simd_mode)?;
        reserve(&mut self.pools.freezing, bodies)?;
        reserve(&mut b.wake, bodies)?;
        reserve(&mut b.static_wakes, bodies)?;
        b.partition(pairs)?;
        b.next.reserve(pairs)?;
        self.s.contacts.reserve(pairs)?;
        self.s.pending.try_reserve(pairs)?;
        reserve(&mut self.events.contacts, pairs)?;
        reserve(&mut self.s.sensors.ids, shapes)?;
        reserve(&mut self.s.sensors.prev, pairs)?;
        reserve(&mut self.s.sensors.next, pairs)?;
        reserve(&mut self.s.sensors.passes, pairs)?;
        reserve(&mut self.events.sensors, pairs.saturating_mul(2))?;
        reserve(&mut self.events.quarantined, bodies)?;
        reserve(&mut self.events.broken_joints, pairs)?;
        let mut journal = self.journal.take().unwrap_or_default();
        let reserved = journal.reserve(bodies, shapes, pairs);
        self.journal = Some(journal);
        reserved?;
        self.s.sets.try_reserve_sleeping_vacancies(bodies)?;
        if let Some(dir) = Arc::get_mut(self.s.sets.sleeping_directory_mut()) {
            reserve(dir, bodies)?;
        }
        let dirs = dir_budget(pages);
        reserve(&mut self.pools.roots, dirs.saturating_add(2))?;
        reserve(&mut self.pools.sleep, pages.saturating_add(1))?;
        for root in &mut self.pools.roots {
            if let Some(entries) = Arc::get_mut(root) {
                reserve(entries, bodies)?;
            }
        }
        while self.pools.roots.len() < dirs {
            let mut root = Vec::new();
            reserve(&mut root, bodies)?;
            self.pools.roots.push(Arc::new(root));
        }
        while self.pools.sleep.len() < pages {
            self.pools.sleep.push(Arc::default());
        }
        // The foundation cache only grows. A new hard budget must not
        // inherit spare pages (or a recycling limit) from the old one.
        let widths = (
            bodies.max(self.s.slots.len()),
            shapes.max(self.s.shapes.len()),
        );
        if pages != self.pages || self.limits.is_none() {
            let mut next = if self
                .pools
                .spare_cow
                .as_ref()
                .is_some_and(|p| p.budget == Some(pages))
            {
                self.pools.spare_cow.take().ok_or(BAD)?
            } else {
                CowPools::default()
            };
            next.reserve(widths.0, widths.1, pages)?;
            self.pools.install_cow(next);
        } else {
            self.pools.cow.reserve(widths.0, widths.1, pages)?;
        }
        self.s.slots.try_resize_default(bodies)?;
        self.s.shapes.try_resize_default(shapes)?;
        self.s.users.try_resize_default(bodies)?;
        self.limits = Some((bodies, shapes, pairs));
        self.pages = pages;
        Ok(())
    }
    /// Reuse an existing ring slot, returning obsolete unique pages to the pools.
    pub fn capture_snapshot(&mut self, out: &mut Snapshot<P>) {
        self.s.copy_to(&mut out.s, &mut self.pools);
        self.finish_capture(out);
    }
    /// Capture into a vacant slot without borrowing the world's recycling pools.
    /// Return an occupied slot with [Self::reclaim_snapshot] before reusing it.
    pub fn capture_snapshot_read_only(&self, out: &mut Snapshot<P>) -> Res {
        if out.valid {
            return Err(PhysicsError::InvalidParameter);
        }
        out.s.slots.restore_from(&self.s.slots);
        out.s.users.restore_from(&self.s.users);
        out.s.shapes.restore_from(&self.s.shapes);
        self.s.sets.copy_sleeping_into(&mut out.s.sets);
        self.s.copy_active_to(&mut out.s);
        self.finish_capture(out);
        Ok(())
    }
    /// Return exclusive pages and sleeping roots while retaining hot capacity.
    pub fn reclaim_snapshot(&mut self, out: &mut Snapshot<P>) {
        self.recycle_snapshot(out);
    }
    fn finish_capture(&self, out: &mut Snapshot<P>) {
        out.valid = true;
        out.limits = self.limits;
        out.pages = self.pages;
        out.cold_changed = self.broad.cold_changed;
        self.capture_extensions(out);
    }
    fn capture_extensions(&self, out: &mut Snapshot<P>) {
        out.extensions
            .resize_with(self.extensions.len(), Default::default);
        for (e, x) in self.extensions.iter().zip(&mut out.extensions) {
            x.id = e.extension_id();
            x.version = e.schema_version();
            x.bytes.clear();
            e.capture_tier1(&mut x.bytes);
        }
    }
    /// Run a fallible synchronization batch that may step or replace the world.
    /// Includes registered extension state and the previous query and step publication.
    /// Registration schemas must remain fixed. A rollback error takes precedence.
    pub fn try_sync_transaction<T, E: From<PhysicsError>>(
        &mut self,
        run: impl FnOnce(&mut Self) -> Result<T, E>,
    ) -> Result<T, E> {
        let mut before = Snapshot::default();
        self.capture_snapshot(&mut before);
        let publication = (
            self.events.clone(),
            self.moves.clone(),
            self.log.clone(),
            self.profile.clone(),
        );
        let queries = (
            self.epoch,
            self.epoch_kind,
            self.dirty,
            self.broad.candidates.clone(),
        );
        let combiners = self.combiners;
        let result = run(self);
        if result.is_err() {
            self.restore_snapshot(&before)?;
            (self.events, self.moves, self.log, self.profile) = publication;
            (
                self.epoch,
                self.epoch_kind,
                self.dirty,
                self.broad.candidates,
            ) = queries;
            self.combiners = combiners;
        }
        result
    }

    /// Restore shared cold roots and active constraints. Refit unchanged proxy layouts in place.
    pub fn restore_snapshot(&mut self, snap: &Snapshot<P>) -> Res {
        if !snap.valid
            || snap.extensions.len() != self.extensions.len()
            || self
                .extensions
                .iter()
                .zip(&snap.extensions)
                .any(|(e, x)| e.extension_id() != x.id || e.schema_version() != x.version)
        {
            return Err(BAD);
        }
        for (check, record) in self.owner_checks.iter().zip(&snap.extensions) {
            if let Some(validate) = check {
                validate(&record.bytes, &|id| snap.s.slot(id).is_ok())?;
            }
        }
        let next = self.prepare_restore_pools(snap)?;
        self.restore_extensions(snap)?;
        // restore_extensions journaled the live payloads before changing any extension.
        if let Err(err) = self.restore_core(snap, next) {
            return Err(self.undo_extensions(self.extensions.len(), err));
        }
        self.epoch_kind = QueryEpoch3d::Committed;
        self.moves.clear();
        Ok(())
    }
    fn prepare_restore_pools(&mut self, snap: &Snapshot<P>) -> Res<Option<CowPools>> {
        let mut next = None;
        if snap.limits.is_some() && (self.limits.is_none() || self.pages != snap.pages) {
            // Retain one idle physical pool. Each pool owns its own hard
            // recycling limit, so a smaller logical budget never sees surplus pages.
            let mut pools = if self
                .pools
                .spare_cow
                .as_ref()
                .is_some_and(|p| p.budget == Some(snap.pages))
            {
                self.pools.spare_cow.take().ok_or(BAD)?
            } else {
                let mut p = CowPools::default();
                p.reserve(snap.s.slots.len(), snap.s.shapes.len(), snap.pages)?;
                p
            };
            let (b, s, u) = pools.widths;
            if snap.s.slots.page_count() > b
                || snap.s.shapes.page_count() > s
                || snap.s.users.page_count() > u
            {
                pools.reserve(snap.s.slots.len(), snap.s.shapes.len(), snap.pages)?;
            }
            let dirs = dir_budget(snap.pages);
            let body_cap = snap
                .limits
                .map_or(snap.s.slots.len(), |(bodies, _, _)| bodies);
            if self.pools.roots.capacity() < dirs.saturating_add(2) {
                reserve(&mut self.pools.roots, dirs.saturating_add(2))?;
                while self.pools.roots.len() < dirs {
                    let mut root = Vec::new();
                    reserve(&mut root, body_cap)?;
                    self.pools.roots.push(Arc::new(root));
                }
            }
            if self.pools.sleep.capacity() < snap.pages.saturating_add(1) {
                reserve(&mut self.pools.sleep, snap.pages.saturating_add(1))?;
                while self.pools.sleep.len() < snap.pages {
                    self.pools.sleep.push(Arc::default());
                }
            }
            next = Some(pools);
        } else if snap.limits.is_some() {
            let cow = &mut self.pools.cow;
            let (b, s, u) = cow.widths;
            let widths = (
                snap.s.slots.page_count(),
                snap.s.shapes.page_count(),
                snap.s.users.page_count(),
            );
            if widths.0 > b || widths.1 > s || widths.2 > u {
                let dirs = dir_budget(snap.pages);
                cow.body.try_reserve_directories(dirs, widths.0)?;
                cow.shape.try_reserve_directories(dirs, widths.1)?;
                cow.user.try_reserve_directories(dirs, widths.2)?;
                cow.widths = (b.max(widths.0), s.max(widths.1), u.max(widths.2));
            }
        }
        Ok(next)
    }
    pub(super) fn restore_extensions(&mut self, snap: &Snapshot<P>) -> Res {
        self.edit_extensions(|i, e| e.restore_tier1(&snap.extensions[i].bytes))
    }
    pub(super) fn edit_extensions(
        &mut self,
        mut edit: impl FnMut(usize, &mut dyn WorldExtension) -> Res,
    ) -> Res {
        // The extension interface accepts opaque bytes. Journal each original
        // payload, including the failing extension in case it partially wrote.
        let undo = &mut self.pools.extension_backup;
        undo.resize_with(self.extensions.len(), Vec::new);
        for (e, old) in self.extensions.iter().zip(undo.iter_mut()) {
            old.clear();
            e.capture_tier1(old);
        }
        for i in 0..self.extensions.len() {
            if let Err(err) = edit(i, self.extensions[i].as_mut()) {
                return Err(self.undo_extensions(i + 1, err));
            }
        }
        Ok(())
    }
    fn undo_extensions(&mut self, count: usize, mut err: PhysicsError) -> PhysicsError {
        let undo = &self.pools.extension_backup;
        for (e, old) in self.extensions[..count]
            .iter_mut()
            .zip(&undo[..count])
            .rev()
        {
            if let Err(restore_error) = e.restore_tier1(old) {
                err = restore_error;
            }
        }
        err
    }
    pub(super) fn restore_core(&mut self, snap: &Snapshot<P>, next: Option<CowPools>) -> Res {
        // Packed lane indices belong to the old dense directory, even on a
        // journal rollback that restores the same tick and handle generations.
        self.broad.link_order = Default::default();
        self.solver.invalidate_plan();
        self.dirty = true;
        let same = self.s.shapes.shares_directory_with(&snap.s.shapes)
            && Arc::ptr_eq(&self.s.chunks, &snap.s.chunks);
        for &i in &self.s.sets.awake_set.body_indices {
            self.islands.remove_body(i);
        }
        // BVHs are runtime caches. Only changed cold instance pages can own
        // different inactive proxies. Never pin published trees in ring slots.
        let mut cold_changed = self.broad.cold_changed || snap.cold_changed;
        self.broad.moved.clear();
        self.broad.candidates.clear();
        if !same {
            self.cold_scans += 1;
            let current = &self.s;
            let target = &snap.s;
            for page in 0..current.shapes.page_count().max(target.shapes.page_count()) {
                if current.shapes.shares_page_with(&target.shapes, page) {
                    continue;
                }
                for i in page * 256..(page + 1) * 256 {
                    let cold = |s: &State<P>| {
                        let sh = s.shapes.get(i)?;
                        if sh.proxy_owner != ProxyOwner::Inactive {
                            return None;
                        }
                        Some((sh.id, s.bounds(sh), sh.data().filter))
                    };
                    let from = cold(current);
                    let to = cold(target);
                    if from == to {
                        continue;
                    }
                    if from.is_some() {
                        self.inactive
                            .remove_proxy(self.proxies_by_shape[i].take().ok_or(BAD)?);
                        cold_changed = true;
                    }
                    if to.is_some() {
                        self.broad.moved.push(i as u32);
                        cold_changed = true;
                    }
                }
            }
            for k in self.broad.keys.drain(..) {
                self.broad.table.remove_pair(k);
            }
            while let Some(p) = self.awake.active_proxy(0) {
                if let Some(sh) = self.awake.proxy(p) {
                    self.proxies_by_shape[sh.leaf_id as usize] = None;
                }
                self.awake.remove_proxy(p);
            }
            self.broad.chunks_changed = true;
        }
        let reindex = !Arc::ptr_eq(
            self.s.sets.sleeping_directory(),
            snap.s.sets.sleeping_directory(),
        );
        if let Some(pools) = next {
            self.pools.install_cow(pools);
        }
        // Recycle a detached ID directory for repeated restore/break cycles.
        if Arc::strong_count(&self.s.ids) == 1 {
            stash_spare_ids(&mut self.spare_ids, self.s.ids.clone());
        }
        snap.s.copy_to(&mut self.s, &mut self.pools);
        self.s.custom.adopt_handles();
        self.awake_sleep_eligible_count = None;
        self.broad.contact_index.reset();
        if reindex {
            self.cold_scans += 1;
            for list in &mut self.broad.supports {
                list.clear();
            }
            for slab in snap.s.sets.sleeping_directory().iter().flatten() {
                self.index_slab(slab, true);
            }
        }
        self.broad.relink = true;
        self.proxies_by_shape.resize(self.s.shapes.len(), None);
        self.limits = snap.limits;
        self.pages = snap.pages;
        self.events.clear_preserving_capacity();
        self.log.clear();
        for k in 0..self.broad.moved.len() {
            let i = self.broad.moved[k];
            let sh = self.s.by_index(i);
            let id = sh.id;
            let proxy = self.inactive.insert_proxy(
                self.s.bounds(sh),
                Vec3::ZERO,
                sh.data().filter,
                i,
                id.raw(),
            )?;
            self.proxies_by_shape[i as usize] = Some(proxy);
        }
        self.broad.cold_changed = cold_changed;
        for i in 0..self.s.sets.awake_set.sims.len() {
            let b = self.s.sets.awake_set.sims[i];
            self.islands.try_add_body(b.id.index, true)?;
            let mut next = b.head;
            while let Some(id) = next {
                let sh = self.s.shape(id)?;
                next = sh.next;
                if sh.data().shape.is_empty() {
                    continue;
                }
                let bounds = self.s.bounds(sh);
                if same {
                    self.awake.try_update_proxy(
                        self.proxies_by_shape[id.index as usize].ok_or(BAD)?,
                        bounds,
                        Vec3::ZERO,
                    )?;
                } else {
                    let p = self.awake.insert_proxy(
                        bounds,
                        Vec3::ZERO,
                        sh.data().filter,
                        id.index,
                        id.raw(),
                    )?;
                    self.proxies_by_shape[id.index as usize] = Some(p);
                }
            }
        }
        self.publish()
    }
    // Include persistent host edits even when a changed body remains parked.
    pub(super) fn final_stage_digest(&self) -> Res<[u8; 32]> {
        let mut h = CanonicalHasher::new("baryx.post-sleep.v1");
        for byte in self
            .state_digest(DigestMode::ExactInternal)?
            .as_chunks::<4>()
            .0
        {
            h.push_u32(u32::from_le_bytes(*byte));
        }
        for e in &self.events.contacts {
            h.push_u64(e.shape_a.raw());
            h.push_u64(e.shape_b.raw());
            match e.kind {
                ContactEventKind::Begin => h.push_u32(0),
                ContactEventKind::End => h.push_u32(1),
                ContactEventKind::Hit {
                    normal_impulse,
                    approach_speed,
                } => {
                    h.push_u32(2);
                    h.push_f32(normal_impulse)?;
                    h.push_f32(approach_speed)?;
                }
            }
        }
        for e in &self.events.sensors {
            h.push_u64(e.sensor_shape.raw());
            h.push_u64(e.visitor_shape.raw());
            h.push_u32(e.entered as u32);
        }
        for e in &self.events.broken_joints {
            h.push_u64(e.joint_id.raw());
            h.push_u64(e.body_a.raw());
            h.push_u64(e.body_b.raw());
            h.push_f32(e.force)?;
            h.push_f32(e.torque)?;
        }
        for e in &self.events.quarantined {
            h.push_u64(e.body_id.raw());
            h.push_u32(e.reason.category_code());
        }
        Ok(h.finalize())
    }
    /// Compute a canonical, width-independent BLAKE3 state digest.
    pub fn state_digest(&self, mode: DigestMode) -> Res<[u8; 32]> {
        let exact = mode == DigestMode::ExactInternal;
        let mut h = CanonicalHasher::new("baryx.world3d.v1");
        let s = &self.s;
        s.ignored.encode_canonical(&mut h);
        if exact && !s.pending_moves.is_empty() {
            h.push_u64(s.pending_moves.len() as u64);
            for m in &s.pending_moves {
                h.push_u64(m.body_id.raw());
                m.prev_pose.p.encode_canonical(&mut h)?;
                h.push_quat(m.prev_pose.q)?;
                h.push_u32(
                    m.went_to_sleep as u32
                        | ((m.woke_up as u32) << 1)
                        | ((m.teleported as u32) << 2),
                );
            }
        }
        h.push_u64(s.sensors.prev.len() as u64);
        for e in &s.sensors.prev {
            h.push_u64(e.sensor_shape.raw());
            h.push_u64(e.visitor_shape.raw());
            h.push_u64(e.sensor_body.raw());
            h.push_u64(e.visitor_body.raw());
        }
        h.push_u64(s.tick);
        h.push_u32(exact as u32);
        if exact {
            if !s.materials.is_empty() {
                h.push_u32(u32::from_le_bytes(*b"MATL"));
                h.push_u64(s.materials.len() as u64);
                for &(id, material) in s.materials.iter() {
                    h.push_u32(u32::from(id));
                    for coefficient in material.coefficients() {
                        h.push_f32(coefficient)?;
                    }
                    h.push_u32(material.friction_rule as u32);
                    h.push_u32(material.restitution_rule as u32);
                    h.push_u64(material.user_data);
                }
            }
            let c = s.config;
            h.push_vec3(s.gravity)?;
            for v in [
                c.substeps,
                c.extra_substeps,
                c.extra_solver_iterations,
                0, // Reserved v1 word. Diagnostic tracing does not affect simulation state.
                c.enable_warm_starting as u32,
                c.enable_sleeping as u32,
            ] {
                h.push_u32(v);
            }
            h.push_u64(c.min_parallel_color_constraints as u64);
            for v in [
                c.contact_hertz,
                c.contact_damping_ratio,
                c.static_hertz_multiplier,
                c.max_contact_push_speed,
                c.restitution_threshold,
                c.speculative_distance,
                c.linear_slop,
                c.sleep_linear_threshold,
                c.sleep_angular_threshold,
                c.sleep_time_threshold,
            ] {
                h.push_f32(v)?;
            }
            h.push_f32(c.hit_event_speed_threshold)?;
            h.push_u32(u32::from(c.enable_restitution_propagation));
            h.push_u32(c.restitution_iterations);
            h.push_u32(u32::from(c.enable_dynamic_ccd));
            for pool in [&s.ids.body, &s.ids.shape, &s.ids.joint, &s.chunks.ids] {
                h.push_u64(pool.epoch());
                h.push_u64(pool.high_water_mark() as u64);
                for &g in pool.generations() {
                    h.push_u32(g);
                }
            }
            s.ids.compounds.hash(&mut h);
            for &(id, (p, inv, t)) in &s.ids.overrides {
                h.push_u64(id.raw());
                for v in [p.x, p.y, p.z, inv, t.xx, t.yy, t.zz, t.xy, t.xz, t.yz] {
                    h.push_f32(v)?;
                }
            }
            if let Some((a, b, c)) = self.limits {
                h.push_u32(1);
                for n in [a, b, c, self.pages] {
                    h.push_u64(n as u64)
                }
            } else {
                h.push_u32(0);
            }
        }
        for i in 0..s.ids.body.high_water_mark() {
            let slot = *s.slots.get(i).ok_or(BAD)?;
            if !slot.is_alive() {
                continue;
            }
            let b = s.sim(slot);
            let v = s.state(slot);
            h.push_u64(b.id.raw());
            b.position.encode_canonical(&mut h)?;
            h.push_quat(b.rotation)?;
            h.push_vec3(v.lin_vel)?;
            h.push_vec3(v.ang_vel)?;
            h.push_u32(slot.set_index.min(FIRST_SLEEPING_SET));
            if exact {
                h.push_u32(slot.type_and_flags);
                h.push_u32(slot.set_index);
                h.push_u32(slot.local_index);
                h.push_u32(slot.shape_count);
                h.push_u64(b.head.unwrap_or_default().raw());
                h.push_u64(*s.users.get(i).ok_or(BAD)?);
                h.push_vec3(b.force)?;
                h.push_vec3(b.torque)?;
                h.push_vec3(b.center)?;
                let m = b.inertia;
                for f in [
                    m.xx,
                    m.xy,
                    m.xz,
                    m.yy,
                    m.yz,
                    m.zz,
                    b.inv_mass,
                    b.linear_damping,
                    b.angular_damping,
                    b.gravity_scale,
                    b.sleep,
                ] {
                    h.push_f32(f)?;
                }
                h.push_u32(b.steps);
                h.push_u32(b.iters);
                h.push_u32(b.target.is_some() as u32);
                if let Some((p, q)) = b.target {
                    p.encode_canonical(&mut h)?;
                    h.push_quat(q)?;
                }
            }
        }
        #[cfg(feature = "articulation")]
        s.trees.hash(&mut h, exact)?;
        if !exact {
            return Ok(h.finalize());
        }
        for i in 0..s.ids.shape.high_water_mark() {
            let sh = s.by_index(i as u32);
            if sh.id.is_null() {
                continue;
            }
            h.push_u64(sh.id.raw());
            h.push_u64(sh.owner.raw());
            h.push_u64(sh.next.unwrap_or_default().raw());
            hash_descriptor(&mut h, sh.data())?;
        }
        s.custom.hash(&mut h)?;
        s.paths.hash_canonical(&mut h)?;
        s.passage.hash(&mut h)?;
        s.chunks.hash_stream(&mut h, &s.queue, s.watermark)?;
        h.push_u64(s.chunks.revision);
        h.push_u64(s.chunks.entries.len() as u64);
        for c in &s.chunks.entries {
            h.push_u32(c.id.0);
            h.push_u32(c.id.1);
            h.push_u64(c.body.raw());
            for l in c.blas.tree.leaves() {
                h.push_u32(l.leaf_id);
                h.push_u64(l.tie_key);
                h.push_vec3(l.bounds.min)?;
                h.push_vec3(l.bounds.max)?;
            }
            h.push_dvec3(c.blas.origin)?;
            h.push_u64(c.leaves.len() as u64);
            for &(k, id) in &c.leaves {
                h.push_u32(k);
                h.push_u64(id.raw());
            }
        }
        constraints(&mut h, &s.contacts, &s.links)?;
        h.push_u64(s.sets.sleeping_directory().len() as u64);
        for slab in s.sets.sleeping_directory().iter() {
            h.push_u32(slab.is_some() as u32);
            if let Some(b) = slab {
                constraints(&mut h, &b.contacts, &b.joints)?;
            }
        }
        h.push_u64(s.pending.contacts().len() as u64);
        for e in s.pending.contacts() {
            for i in [
                e.shape_a.raw(),
                e.shape_b.raw(),
                e.body_a.raw(),
                e.body_b.raw(),
            ] {
                h.push_u64(i);
            }
        }
        h.push_u64(s.pending.sensors().len() as u64);
        for e in s.pending.sensors() {
            for i in [
                e.sensor_shape.raw(),
                e.visitor_shape.raw(),
                e.sensor_body.raw(),
                e.visitor_body.raw(),
            ] {
                h.push_u64(i);
            }
        }
        h.push_u64(self.extensions.len() as u64);
        for e in &self.extensions {
            h.push_u32(e.extension_id());
            h.push_u32(e.schema_version());
            e.encode_deterministic(&mut h);
        }
        Ok(h.finalize())
    }
}
pub(super) fn reserve<T>(v: &mut Vec<T>, n: usize) -> Res {
    v.try_reserve(n.saturating_sub(v.len()))
        .map_err(|_| PhysicsError::CapacityExceeded)
}
mod joint;
fn stash_spare_ids(spare: &mut [Option<Arc<Ids>>; 2], ids: Arc<Ids>) {
    if spare[0].is_none() {
        spare[0] = Some(ids);
    } else if spare[1].is_none() {
        spare[1] = Some(ids);
    } else {
        spare[0] = Some(ids);
    }
}
fn recycle_ids(ids: &mut Arc<Ids>, empty: &Arc<Ids>, spare: &mut [Option<Arc<Ids>>; 2]) {
    let old = ::core::mem::replace(ids, empty.clone());
    if Arc::strong_count(&old) == 1 {
        stash_spare_ids(spare, old);
    }
}

#[path = "reconcile.rs"]
mod reconcile;
mod shape;

pub(super) use shape::{hash_descriptor, hash_shape};

fn constraints(h: &mut CanonicalHasher, contacts: &Contacts, links: &[Link]) -> Res {
    h.push_u64(contacts.len() as u64);
    for p in contacts.live_pairs() {
        h.push_u64(p.shapes[0].raw());
        h.push_u64(p.shapes[1].raw());
        h.push_u32(p.count as u32);
        h.push_u32(p.touching as u32);
        for w in contacts.warm(p) {
            h.push_vec3(w.normal)?;
            h.push_vec3(w.slide)?;
            h.push_vec3(w.roll)?;
            h.push_f32(w.spin)?;
            h.push_u32(w.count as u32);
            for [x, y] in w.anchors {
                h.push_vec3(x)?;
                h.push_vec3(y)?;
            }
            for v in w.ids {
                h.push_u32(v);
            }
            for v in w.lambda {
                h.push_f32(v)?;
            }
            h.push_f32(w.last_h)?;
        }
    }
    joint::hash_joint_links(h, links)
}

/// Single-precision scratch for [World3dCore::try_core_transaction].
pub type World3dCoreCheckpoint = CoreCheckpoint3d<Vec3>;
/// Hybrid-precision scratch for [World3dCore::try_core_transaction].
#[cfg(feature = "f64-world")]
pub type World3dF64CoreCheckpoint = CoreCheckpoint3d<DVec3>;

impl<P: WorldPos3> State<P> {
    fn release_cold_roots(&mut self, empty: &Self) {
        self.ignored.clone_from(&empty.ignored);
        self.chunks.clone_from(&empty.chunks);
        self.paths.clone_from(&empty.paths);
        self.materials.clone_from(&empty.materials);
    }
}

/// Reusable core-only undo buffer. After each transaction the checkpoint releases
/// shared page directories and cold roots while retaining hot buffer capacity.
#[derive(Default)]
pub struct CoreCheckpoint3d<P: WorldPos3> {
    pub(super) before: Snapshot<P>,
    empty: State<P>,
    spare_cold: Option<Arc<Sets<P>>>,
    #[cfg(feature = "articulation")]
    empty_topology: trees::EmptyTopology,
    pub(super) events: StepEvents,
    pub(super) log: DeterminismLog,
    pub(super) candidates: Vec<PairKey>,
    pub(super) moves: Vec<BodyMoveRecord3d<P>>,
}
impl<P: WorldPos3> CoreCheckpoint3d<P> {
    fn reserve(&mut self, bodies: usize, shapes: usize, pairs: usize) -> Res {
        let s = &mut self.before.s;
        let a = &mut s.sets.awake_set;
        reserve(&mut a.sims, bodies)?;
        reserve(&mut a.states, bodies)?;
        reserve(&mut a.body_indices, bodies)?;
        reserve(&mut s.pending_moves, bodies)?;
        reserve(&mut s.links, pairs)?;
        s.contacts.reserve(pairs)?;
        s.pending.try_reserve(pairs)?;
        reserve(&mut s.sensors.ids, shapes)?;
        reserve(&mut s.sensors.prev, pairs)?;
        reserve(&mut s.sensors.next, pairs)?;
        reserve(&mut s.sensors.passes, pairs)?;
        reserve(&mut self.events.contacts, pairs)?;
        reserve(&mut self.events.sensors, pairs)?;
        reserve(&mut self.events.quarantined, bodies)?;
        reserve(&mut self.events.broken_joints, pairs)?;
        reserve(&mut self.candidates, pairs)?;
        reserve(&mut self.moves, bodies)?;
        Ok(())
    }
}
impl<P: WorldPos3> World3dCore<P> {
    pub(super) fn transaction(&mut self, run: impl FnOnce(&mut Self) -> Res) -> Res {
        let mut j = self.journal.take().unwrap_or_default();
        let result = self.run_transaction(&mut j, run, false, false);
        self.journal = Some(j);
        result
    }

    pub(super) fn step_transaction(&mut self, run: impl FnOnce(&mut Self) -> Res) -> Res {
        let mut j = self.journal.take().unwrap_or_default();
        let result = self.run_transaction(&mut j, run, false, true);
        self.journal = Some(j);
        result
    }

    /// Commit the closure's value on success, or restore core state, event streams,
    /// determinism log and query publication on error. Reuse the checkpoint across calls.
    ///
    /// Registered [WorldExtension]s are neither captured nor restored. Any external
    /// effects of the closure, including changes to extensions, remain the caller's responsibility.
    /// If rollback itself fails, its error takes precedence and queries remain dirty.
    pub fn try_core_transaction<T>(
        &mut self,
        scratch: &mut CoreCheckpoint3d<P>,
        f: impl FnOnce(&mut Self) -> Res<T>,
    ) -> Res<T> {
        let result = self.run_transaction(scratch, f, true, false);
        // A host can repeatedly republish a moved pair without ever stepping.
        // Retire duplicate keys here instead of accumulating them until detection.
        if self.broad.keys.len() > self.broad.table.len() {
            self.broad.compact_keys();
        }
        result
    }

    pub(super) fn capture_step_checkpoint(&mut self, j: &mut CoreCheckpoint3d<P>) {
        let snap = &mut j.before;
        self.s.copy_to(&mut snap.s, &mut self.pools);
        snap.limits = self.limits;
        snap.pages = self.pages;
        snap.cold_changed = self.broad.cold_changed;
        self.capture_extensions(snap);
        j.moves.clone_from(&self.moves);
        j.candidates.clone_from(&self.broad.candidates);
        ::core::mem::swap(&mut j.events, &mut self.events);
        ::core::mem::swap(&mut j.log, &mut self.log);
    }

    pub(super) fn release_checkpoint(&mut self, j: &mut CoreCheckpoint3d<P>) {
        let d = &mut j.before.s;
        let empty = &j.empty;
        d.queue.clear();
        #[cfg(feature = "articulation")]
        d.trees.release_checkpoint_roots(&j.empty_topology);
        d.release_cold_roots(empty);
        recycle_ids(&mut d.ids, &empty.ids, &mut self.spare_ids);
        let old_cold = ::core::mem::replace(&mut d.cold, empty.cold.clone());
        if Arc::strong_count(&old_cold) == 1 && !Arc::ptr_eq(&old_cold, &empty.cold) {
            j.spare_cold = Some(old_cold);
        }
        ::core::mem::replace(&mut d.slots, empty.slots.clone())
            .recycle_into(&mut self.pools.cow.body);
        ::core::mem::replace(&mut d.users, empty.users.clone())
            .recycle_into(&mut self.pools.cow.user);
        ::core::mem::replace(&mut d.shapes, empty.shapes.clone())
            .recycle_into(&mut self.pools.cow.shape);
        empty.sets.copy_sleeping_into_pooled(
            &mut d.sets,
            &mut self.pools.roots,
            &mut self.pools.sleep,
        );
    }

    fn run_transaction<T>(
        &mut self,
        j: &mut CoreCheckpoint3d<P>,
        run: impl FnOnce(&mut Self) -> Res<T>,
        preserve_reads: bool,
        include_extensions: bool,
    ) -> Res<T> {
        let snap = &mut j.before;
        self.s.copy_to(&mut snap.s, &mut self.pools);
        if preserve_reads {
            let mut spare = j.spare_cold.take().unwrap_or_default();
            if let Some(cold) = Arc::get_mut(&mut spare) {
                cold.static_set
                    .sims
                    .clone_from(&self.s.cold.static_set.sims);
                cold.static_set
                    .body_indices
                    .clone_from(&self.s.cold.static_set.body_indices);
                cold.disabled_set
                    .sims
                    .clone_from(&self.s.cold.disabled_set.sims);
                cold.disabled_set
                    .body_indices
                    .clone_from(&self.s.cold.disabled_set.body_indices);
            }
            snap.s.cold = spare;
        }
        if include_extensions {
            self.capture_extensions(snap);
        }
        snap.limits = self.limits;
        snap.pages = self.pages;
        snap.cold_changed = self.broad.cold_changed;
        let (epoch, kind, dirty) = (self.epoch, self.epoch_kind, self.dirty);
        j.moves.clone_from(&self.moves);
        j.candidates.clone_from(&self.broad.candidates);
        if preserve_reads {
            // Public closures can inspect the previous publication. Internal steps
            // only need spare output buffers and can avoid copying it.
            j.events.contacts.clone_from(&self.events.contacts);
            j.events.sensors.clone_from(&self.events.sensors);
            j.events.quarantined.clone_from(&self.events.quarantined);
            j.events
                .broken_joints
                .clone_from(&self.events.broken_joints);

            j.log.clear();
            for entry in self.log.entries() {
                j.log.record(entry.step_index, entry.stage, entry.digest);
            }
        } else {
            ::core::mem::swap(&mut j.events, &mut self.events);
            ::core::mem::swap(&mut j.log, &mut self.log);
        }
        let mut outer = self.pools.cow_undo.replace(CowPoolUndo::default());
        let mut result = run(self);
        let undo = self.pools.cow_undo.take().unwrap_or_default();
        let mut restored = false;
        let mut reclaimed_cold = None;
        if result.is_err() {
            if preserve_reads
                && !Arc::ptr_eq(&self.s.cold, &snap.s.cold)
                && !Arc::ptr_eq(&self.s.cold, &j.empty.cold)
            {
                reclaimed_cold = Some(self.s.cold.clone());
            }
            let rollback = self.restore_core(snap, undo.original).and_then(|()| {
                if include_extensions {
                    self.restore_extensions(snap)
                } else {
                    Ok(())
                }
            });
            match rollback {
                Ok(()) => {
                    self.epoch = epoch;
                    self.epoch_kind = kind;
                    self.dirty = dirty;
                    restored = true;
                    self.moves.clone_from(&j.moves);
                    self.broad.candidates.clone_from(&j.candidates);
                }
                Err(error) => {
                    self.dirty = true;
                    result = Err(error);
                }
            }
        } else if let Some(parent) = &mut outer
            && parent.original.is_none()
        {
            parent.original = undo.original;
        }
        self.pools.cow_undo = outer;
        if restored || (result.is_ok() && !preserve_reads && self.s.tick == snap.s.tick) {
            ::core::mem::swap(&mut j.events, &mut self.events);
            ::core::mem::swap(&mut j.log, &mut self.log);
        }
        self.release_checkpoint(j);
        if let Some(cold) = reclaimed_cold
            && Arc::strong_count(&cold) == 1
        {
            j.spare_cold = Some(cold);
        }
        result
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn core_failure_undoes_all_restored_extension_payloads() {
        use ::core::sync::atomic::{AtomicU8, Ordering::Relaxed};
        struct Byte(u32, Arc<AtomicU8>);
        impl WorldExtension for Byte {
            fn extension_id(&self) -> u32 {
                self.0
            }
            fn capture_tier1(&self, out: &mut Vec<u8>) {
                out.push(self.1.load(Relaxed));
            }
            fn restore_tier1(&mut self, bytes: &[u8]) -> Res {
                self.1.store(bytes[0], Relaxed);
                Ok(())
            }
            fn encode_deterministic(&self, h: &mut CanonicalHasher) {
                h.push_u32(self.1.load(Relaxed) as u32);
            }
        }
        let mut w = World3d::new();
        let id = w.create_body(BodyDesc3d::dynamic_at(Vec3::ZERO)).unwrap();
        let shape = w
            .attach_shape(
                id,
                ShapeDesc3d::new(Shape3d::Sphere(Sphere3d::try_new(0.5).unwrap())),
            )
            .unwrap();
        let values = [Arc::new(AtomicU8::new(1)), Arc::new(AtomicU8::new(2))];
        for (i, value) in values.iter().enumerate() {
            w.register_extension(Box::new(Byte(i as u32 + 1, value.clone())))
                .unwrap();
        }
        let mut snap = World3dSnapshot::default();
        w.capture_snapshot(&mut snap);
        values[0].store(3, Relaxed);
        values[1].store(4, Relaxed);
        // Force the same-directory proxy refit to fail after both restores.
        w.proxies_by_shape[shape.index as usize] = None;
        assert_eq!(w.restore_snapshot(&snap), Err(PhysicsError::InvalidHandle));
        assert_eq!(values.map(|v| v.load(Relaxed)), [3, 4]);
    }

    #[test]
    fn core_only_command_batch_does_not_capture_extensions() {
        use ::core::sync::atomic::{AtomicUsize, Ordering::Relaxed};
        struct CountingExt(Arc<AtomicUsize>);
        impl WorldExtension for CountingExt {
            fn extension_id(&self) -> u32 {
                901
            }
            fn capture_tier1(&self, out: &mut Vec<u8>) {
                self.0.fetch_add(1, Relaxed);
                out.push(1);
            }
            fn restore_tier1(&mut self, _bytes: &[u8]) -> Res {
                Ok(())
            }
            fn encode_deterministic(&self, h: &mut CanonicalHasher) {
                h.push_u32(1);
            }
        }
        let captures = Arc::new(AtomicUsize::new(0));
        let mut w = World3d::new();
        let body = w.create_body(BodyDesc3d::kinematic_at(Vec3::ZERO)).unwrap();
        w.register_extension(Box::new(CountingExt(captures.clone())))
            .unwrap();
        let mut cmd = CommandBuffer3d::new(0, 0, 1);
        cmd.push(
            body,
            BodyWrite3d::Target(Vec3::new(1.0, 0.0, 0.0), Quat::IDENTITY),
        );
        w.apply_batch_ordered(::core::slice::from_mut(&mut cmd))
            .unwrap();
        assert_eq!(
            captures.load(Relaxed),
            0,
            "core-only command batch must not re-enter WorldExtension::capture_tier1"
        );
    }

    #[test]
    fn failed_core_restore_does_not_republish_the_old_epoch() {
        let mut w = World3d::new();
        let id = w.create_body(BodyDesc3d::dynamic_at(Vec3::ZERO)).unwrap();
        let ball = Shape3d::Sphere(Sphere3d::try_new(0.5).unwrap());
        let shape = w.attach_shape(id, ShapeDesc3d::new(ball)).unwrap();
        let epoch = w.sync_queries().unwrap().epoch;
        let mut scratch = World3dCoreCheckpoint::default();
        let result = w.try_core_transaction(&mut scratch, |world| {
            world.dirty = true;
            world.sync_queries()?;
            world.proxies_by_shape[shape.index as usize] = None;
            Err::<(), _>(PhysicsError::NonFinite)
        });

        assert_eq!(result, Err(PhysicsError::InvalidHandle));
        assert_ne!(w.epoch, epoch);
        assert!(w.query_view().is_err());
    }

    #[test]
    fn completed_checkpoints_leave_all_directories_writable_without_spares() {
        let mut w = World3d::new();
        w.reserve_rollback_capacity(8, 8, 8, 1).unwrap();
        let id = w.create_body(BodyDesc3d::dynamic_at(Vec3::ZERO)).unwrap();
        let mut scratch = World3dCoreCheckpoint::default();
        for result in [Ok(()), Err(BAD)] {
            assert_eq!(
                w.try_core_transaction(&mut scratch, |w| {
                    w.set_body_locked_axes(id, LockedAxes3d(if result.is_ok() { 1 } else { 2 }))?;
                    w.s.users.try_get_mut_pooled(0, &mut w.pools.cow.user)?;
                    w.s.shapes.try_get_mut_pooled(0, &mut w.pools.cow.shape)?;
                    result
                }),
                result
            );
            let s = &mut w.s;
            assert!(Arc::get_mut(&mut s.ids).is_some());
            assert!(Arc::get_mut(&mut s.cold).is_some());
            assert!(Arc::get_mut(&mut s.chunks).is_some());
            assert_eq!(Arc::strong_count(s.sets.sleeping_directory()), 1);
            assert!(
                s.slots
                    .try_get_mut_pooled(0, &mut CowPagePool::default())
                    .unwrap()
                    .is_some()
            );
            assert!(
                s.users
                    .try_get_mut_pooled(0, &mut CowPagePool::default())
                    .unwrap()
                    .is_some()
            );
            assert!(
                s.shapes
                    .try_get_mut_pooled(0, &mut CowPagePool::default())
                    .unwrap()
                    .is_some()
            );
        }
    }
}
