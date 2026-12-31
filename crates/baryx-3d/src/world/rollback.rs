use super::*;
/// Single precision rollback slot.
pub type World3dSnapshot = Snapshot<Vec3>;
/// Hybrid precision rollback slot.
#[cfg(feature = "f64-world")]
pub type World3dF64Snapshot = Snapshot<DVec3>;
/// Reusable two-tier checkpoint. Spatial acceleration scratch is reconstructed locally.
///
/// Backing state lives on the heap so rollback ring slots and extension controllers keep a
/// compact inline footprint while preserving zero-allocation first capture on warmed worlds.
pub struct Snapshot<P: WorldPos3> {
    s: Box<State<P>>,
    valid: bool,
    limits: Option<(usize, usize, usize)>,
    pages: usize,
}
impl<P: WorldPos3> Default for Snapshot<P> {
    fn default() -> Self {
        Self {
            s: State::new_default_boxed(),
            valid: false,
            limits: None,
            pages: 0,
        }
    }
}
impl<P: WorldPos3> RollbackSnapshot for Snapshot<P> {
    fn step_index(&self) -> u64 {
        self.s.tick
    }
}
impl<P: WorldPos3> Snapshot<P> {
    #[inline]
    pub(super) fn state(&self) -> &State<P> {
        &self.s
    }
    #[inline]
    pub(super) fn state_mut(&mut self) -> &mut State<P> {
        &mut self.s
    }
    /// Whether both captures share every cold root, without walking individual pages.
    pub fn shares_cold_roots(&self, other: &Self) -> bool {
        let (a, b) = (&*self.s, &*other.s);
        self.valid
            && other.valid
            && a.ignored.shares_root(&b.ignored)
            && Arc::ptr_eq(&a.ids, &b.ids)
            && a.cold.ptr_eq(&b.cold)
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
        self.s.bytes()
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
        self.copy_step_pages(d, pools);
        self.copy_user_pages(d, pools);
        self.copy_active_to(d);
    }
    fn copy_user_pages(&self, d: &mut Self, pools: &mut Pools<P>) {
        ::core::mem::replace(&mut d.users, self.users.clone()).recycle_into(&mut pools.cow.user);
    }
    // Sleep/wake migration and quarantine write proxy ownership in the shape
    // directory as well as body slots. Both must participate in CoW rollback.
    fn copy_step_pages(&self, d: &mut Self, pools: &mut Pools<P>) {
        ::core::mem::replace(&mut d.slots, self.slots.clone()).recycle_into(&mut pools.cow.body);
        ::core::mem::replace(&mut d.shapes, self.shapes.clone()).recycle_into(&mut pools.cow.shape);
        if !Arc::ptr_eq(&d.cold.disabled_set, &self.cold.disabled_set) {
            let old =
                ::core::mem::replace(&mut d.cold.disabled_set, self.cold.disabled_set.clone());
            pools.retire_disabled(old, d.cold.disabled_publisher.as_ref());
        }
        self.sets
            .copy_sleeping_into_pooled(&mut d.sets, &mut pools.roots, &mut pools.sleep);
    }
    fn copy_active_to(&self, d: &mut Self) {
        self.copy_step_values(d);
        self.copy_step_inputs(d);
        d.ids.clone_from(&self.ids);
    }
    // Immutable until the next host edit or streaming commit. On step failure
    // these can still be supplied by the live world to the full restore path.
    fn copy_step_inputs(&self, d: &mut Self) {
        d.sensors.attached_at.clone_from(&self.sensors.attached_at);
        d.sensors.ids.clone_from(&self.sensors.ids);
        d.ignored.clone_from(&self.ignored);
        d.hooked_shape_count = self.hooked_shape_count;
        d.queue.clone_from(&self.queue);
        d.gravity = self.gravity;
        d.config = self.config;
        d.cold.static_set.clone_from(&self.cold.static_set);
        d.chunks.clone_from(&self.chunks);
        d.paths.clone_from(&self.paths);
        d.materials.clone_from(&self.materials);
    }
    fn copy_step_values(&self, d: &mut Self) {
        d.cold
            .disabled_publisher
            .clone_from(&self.cold.disabled_publisher);
        d.cold.disabled_set.clone_from(&self.cold.disabled_set);
        d.pending_moves.clone_from(&self.pending_moves);
        d.sensors.rank_cache.epoch = None;
        d.sensors.decoded_output_tick = self.sensors.decoded_output_tick;
        d.sensors.prev.clone_from(&self.sensors.prev);
        d.tick = self.tick;
        d.continuous.clone_from(&self.continuous);
        d.watermark = self.watermark;
        #[cfg(feature = "articulation")]
        self.trees.copy_to(&mut d.trees);
        self.custom.copy_to(&mut d.custom);
        self.passage.copy_to(&mut d.passage);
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
    /// Estimate current hot payload.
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
        self.static_query.reserve(shapes.max(self.s.shapes.len()))?;
        let b = &mut self.broad;
        self.layers.awake.reserve(shapes)?;
        self.layers.sleeping.reserve(shapes)?;
        self.layers.static_tree.reserve(shapes)?;
        b.reserve_finalize(bodies, shapes)?;
        // A self-query can visit each pair from both endpoints.
        reserve(&mut b.found, pairs.saturating_mul(2))?;
        if shapes >= 128 {
            for chunk in &mut b.query_chunks {
                reserve(chunk, pairs.div_ceil(16))?;
            }
        }
        reserve(&mut b.parked_sensors, pairs.saturating_mul(3))?;
        reserve(&mut b.keys, pairs)?;
        reserve(&mut b.candidates, pairs)?;
        reserve(&mut b.moved, shapes)?;
        reserve(&mut b.members, bodies)?;
        reserve(&mut b.sleep, bodies)?;
        b.ccd.reserve(bodies, shapes)?;
        self.solver
            .reserve(bodies, pairs, self.s.config.simd_mode)?;
        self.solver
            .reserve_groups(bodies, pairs, self.s.config.simd_mode)?;
        reserve(&mut self.pools.freezing, bodies)?;
        reserve(&mut b.wakes.bodies, bodies)?;
        #[cfg(feature = "articulation")]
        reserve(&mut b.wakes.trees, self.s.trees.len())?;
        b.partition(pairs)?;
        b.warm_mesh_scratches();
        b.next.reserve(pairs)?;
        self.s.contacts.reserve(pairs)?;
        self.s.pending.try_reserve(pairs)?;

        self.s.sensors.rank_cache.try_reserve(shapes)?;
        reserve(&mut self.s.sensors.ids, shapes)?;
        reserve(&mut self.s.sensors.prev, pairs)?;
        reserve(&mut self.s.sensors.next, pairs)?;
        reserve(&mut self.s.sensors.passes, pairs)?;
        // Either buffer can receive exits from the previous generation and new contacts.
        for events in [&mut self.events, &mut self.spare_events] {
            reserve(&mut events.contacts, pairs.saturating_mul(2))?;
            reserve(&mut events.sensors, pairs.saturating_mul(2))?;
            reserve(&mut events.quarantined, bodies)?;
            reserve(&mut events.broken_joints, pairs)?;
        }
        let mut journal = self.journal.take().unwrap_or_default();
        let reserved = journal.reserve(bodies, shapes, pairs);
        self.journal = Some(journal);
        reserved?;
        self.s.sets.try_reserve_sleeping_vacancies(bodies)?;
        if let Some(dir) = Arc::get_mut(self.s.sets.sleeping_directory_mut()) {
            reserve(dir, bodies)?;
        }
        let dirs = dir_budget(pages);
        self.pools.publications.reserve(dirs)?;
        reserve(&mut self.pools.roots, dirs.saturating_add(2))?;
        reserve(&mut self.pools.sleep, bodies)?;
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
        for set in &mut self.pools.disabled {
            if let Some(dst) = Arc::get_mut(set) {
                reserve(&mut dst.sims, bodies)?;
                reserve(&mut dst.body_indices, bodies)?;
            }
        }
        while self.pools.disabled.len() < 2 {
            let mut set = DenseBodySet::default();
            reserve(&mut set.sims, bodies)?;
            reserve(&mut set.body_indices, bodies)?;
            self.pools.disabled.push(Arc::new(set));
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
        self.set_rollback_slots(pages);
        Ok(())
    }
    fn set_rollback_slots(&mut self, pages: usize) {
        self.pages = pages;
        self.pools.reserved_slots = pages;
        self.pools.disabled.truncate(recycle_limit(pages));
        #[cfg(feature = "articulation")]
        self.s.trees.set_reserved_slots(pages);
    }
    /// Reuse an existing ring slot, returning obsolete unique pages to the pools.
    pub fn capture_snapshot(&mut self, out: &mut Snapshot<P>) {
        self.s.copy_to(out.state_mut(), &mut self.pools);
        self.finish_capture(out);
    }
    /// Capture into a vacant slot without borrowing the world's recycling pools.
    /// Return an occupied slot with [Self::reclaim_snapshot] before reusing it.
    pub fn capture_snapshot_read_only(&self, out: &mut Snapshot<P>) -> Res {
        if out.valid {
            return Err(PhysicsError::InvalidParameter);
        }
        let dst = out.state_mut();
        dst.slots.restore_from(&self.s.slots);
        dst.users.restore_from(&self.s.users);
        dst.shapes.restore_from(&self.s.shapes);
        self.s.sets.copy_sleeping_into(&mut dst.sets);
        self.s.copy_active_to(dst);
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
    }

    /// Restore shared cold roots and active constraints. Refit unchanged proxy layouts in place.
    pub fn restore_snapshot(&mut self, snap: &Snapshot<P>) -> Res {
        if !snap.valid {
            return Err(BAD);
        }
        let next = self.prepare_restore_pools(snap)?;
        self.prepare_query_write();
        self.restore_core(snap, next)?;
        self.epoch_kind = QueryEpoch3d::Committed;
        self.moves.clear();
        Ok(())
    }
    fn prepare_restore_pools(&mut self, snap: &Snapshot<P>) -> Res<Option<CowPools>> {
        let snap_s = snap.state();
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
                p.reserve(snap_s.slots.len(), snap_s.shapes.len(), snap.pages)?;
                p
            };
            let (b, s, u) = pools.widths;
            if snap_s.slots.page_count() > b
                || snap_s.shapes.page_count() > s
                || snap_s.users.page_count() > u
            {
                pools.reserve(snap_s.slots.len(), snap_s.shapes.len(), snap.pages)?;
            }
            let dirs = dir_budget(snap.pages);
            self.pools.publications.reserve(dirs)?;
            let body_cap = snap
                .limits
                .map_or(snap_s.slots.len(), |(bodies, _, _)| bodies);
            if self.pools.roots.capacity() < dirs.saturating_add(2) {
                reserve(&mut self.pools.roots, dirs.saturating_add(2))?;
                while self.pools.roots.len() < dirs {
                    let mut root = Vec::new();
                    reserve(&mut root, body_cap)?;
                    self.pools.roots.push(Arc::new(root));
                }
            }
            if self.pools.sleep.capacity() < body_cap {
                reserve(&mut self.pools.sleep, body_cap)?;
                while self.pools.sleep.len() < snap.pages {
                    self.pools.sleep.push(Arc::default());
                }
            }
            next = Some(pools);
        } else if snap.limits.is_some() {
            let cow = &mut self.pools.cow;
            let (b, s, u) = cow.widths;
            let widths = (
                snap_s.slots.page_count(),
                snap_s.shapes.page_count(),
                snap_s.users.page_count(),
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
    pub(super) fn restore_core(&mut self, snap: &Snapshot<P>, next: Option<CowPools>) -> Res {
        let snap_s = snap.state();
        // Transactions can reuse the aborted publication's epoch on the next edit.
        self.static_query.invalidate();
        // Packed lane indices belong to the old dense directory, even on a
        // journal rollback that restores the same tick and handle generations.
        self.broad.link_order = Default::default();
        self.solver.invalidate_colors();
        self.dirty = true;
        let same = self.s.shapes.shares_directory_with(&snap_s.shapes)
            && Arc::ptr_eq(&self.s.chunks, &snap_s.chunks);
        for &i in &self.s.sets.awake_set.body_indices {
            self.islands.remove_body(i);
        }
        // BVHs are runtime caches. Only changed cold instance pages can own
        // different inactive proxies. Never pin published trees in ring slots.
        // Publication dirtiness belongs to the runtime trees. The snapshot's
        // pending writes may have been published long ago. Requeue only diffs.
        self.broad.planes_changed |= (!self.s.ids.planes.is_empty()
            || !snap_s.ids.planes.is_empty())
            && (!self.s.cold.ptr_eq(&snap_s.cold) || !same);
        self.broad.chunks_changed |= !Arc::ptr_eq(&self.s.chunks, &snap_s.chunks);
        self.broad.moved.clear();
        self.broad.candidates.clear();
        if !same {
            self.cold_scans += 1;
            let current = &*self.s;
            let target = snap_s;
            for page in 0..current.shapes.page_count().max(target.shapes.page_count()) {
                if current.shapes.shares_page_with(&target.shapes, page) {
                    continue;
                }
                for i in page * 256..(page + 1) * 256 {
                    let cold = |s: &State<P>| {
                        let sh = s.shapes.get(i)?;
                        if !sh.proxy_owner.cold() {
                            return None;
                        }
                        Some((
                            sh.proxy_owner,
                            sh.id,
                            s.bounds(sh),
                            sh.data().filter,
                            sh.data().is_sensor,
                        ))
                    };
                    let from = cold(current);
                    let to = cold(target);
                    if from == to {
                        continue;
                    }
                    if let Some((owner, ..)) = from {
                        self.layers
                            .edit(owner, &mut self.broad)
                            .remove_proxy(self.proxies_by_shape[i].take().ok_or(BAD)?);
                    }
                    if to.is_some() {
                        self.broad.moved.push(i as u32);
                    }
                }
            }
            for k in self.broad.keys.drain(..) {
                self.broad.table.remove_pair(k);
            }
            while let Some(p) = self.layers.awake.active_proxy(0) {
                if let Some(sh) = self.layers.awake.proxy(p) {
                    self.proxies_by_shape[sh.leaf_id as usize] = None;
                }
                self.layers.awake.remove_proxy(p);
            }
        }
        let reindex = !Arc::ptr_eq(
            self.s.sets.sleeping_directory(),
            snap_s.sets.sleeping_directory(),
        );
        if let Some(pools) = next {
            self.pools.install_cow(pools);
        }
        // Recycle detached directories for repeated restore/edit cycles while
        // preserving disjointness so a restored Arc never self-aliases a spare slot.
        for slot in &mut self.spare_ids {
            if slot.as_ref().is_some_and(|s| Arc::ptr_eq(s, &snap_s.ids)) {
                *slot = None;
            }
        }
        if Arc::strong_count(&self.s.ids) == 1 {
            stash_spare_ids(&mut self.spare_ids, self.s.ids.clone());
        }
        if self
            .s
            .sensors
            .spare_order
            .as_ref()
            .is_some_and(|s| Arc::ptr_eq(s, &snap_s.sensors.attached_at))
        {
            self.s.sensors.spare_order = None;
        }
        if Arc::strong_count(&self.s.sensors.attached_at) == 1 {
            self.s.sensors.spare_order = Some(self.s.sensors.attached_at.clone());
        }
        // A restored publication becomes live again and must leave its writer pool.
        self.pools
            .disabled
            .retain(|b| !Arc::ptr_eq(b, &snap_s.cold.disabled_set));
        snap_s.copy_to(&mut self.s, &mut self.pools);
        self.s.custom.adopt_handles();
        self.resolve_custom_supports();
        self.awake_sleep_eligible_count = None;
        self.broad.contact_index.reset();
        if reindex {
            self.cold_scans += 1;
            for list in &mut self.broad.supports {
                list.clear();
            }
            for slab in snap_s.sets.sleeping_directory().iter().flatten() {
                self.index_slab(slab, true);
            }
        }
        self.broad.relink = true;
        self.proxies_by_shape.resize(self.s.shapes.len(), None);
        self.limits = snap.limits;
        self.set_rollback_slots(snap.pages);
        self.layers
            .awake
            .set_margin(self.s.config.awake_bvh_margin());
        self.events.clear_preserving_capacity();
        self.log.clear();
        for k in 0..self.broad.moved.len() {
            let i = self.broad.moved[k];
            let sh = self.s.by_index(i);
            let id = sh.id;
            let proxy = self
                .layers
                .edit(sh.proxy_owner, &mut self.broad)
                .insert_proxy(self.s.bounds(sh), Vec3::ZERO, sh.data().filter, i, id.raw())?;
            self.proxies_by_shape[i as usize] = Some(proxy);
        }
        for i in 0..self.s.sets.awake_set.sims.len() {
            let b = self.s.sets.awake_set.sims[i];
            if self.s.slot(b.id)?.body_type() == BodyType::Dynamic {
                self.islands.try_add_body(b.id.index, true)?;
            }
            let mut next = b.head;
            while let Some(id) = next {
                let sh = self.s.shape(id)?;
                next = sh.next;
                if sh.data().shape.is_empty() {
                    continue;
                }
                let bounds = self.s.bounds(sh);
                if same {
                    self.layers.awake.try_update_proxy(
                        self.proxies_by_shape[id.index as usize].ok_or(BAD)?,
                        bounds,
                        Vec3::ZERO,
                    )?;
                } else {
                    let p = self.layers.awake.insert_proxy(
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
        self.refresh_islands()?;
        // Solver overlays belong to the abandoned timeline.
        self.broad.hook_cache.clear();
        self.broad.override_pool.clear();
        self.broad.modified_contacts = false;
        self.clear_triangle_cache();
        self.publish()?;
        self.broad.compact_keys();
        Ok(())
    }
    // Include persistent host edits even when a changed body remains parked.
    pub(super) fn final_stage_digest(&self, tick: u64) -> Res<[u8; 32]> {
        let mut h = CanonicalHasher::new("baryx.post-sleep.v1");
        // finish_moves drains the pending edits in the committed state.
        let state = self.state_digest_at(
            DigestMode::ExactInternal,
            tick,
            &[],
            &self.s.shape_order_ranks(),
        )?;
        for byte in state.as_chunks::<4>().0 {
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
        let ranks = (mode == DigestMode::ExactInternal).then(|| self.s.shape_order_ranks());
        self.state_digest_at(
            mode,
            self.s.tick,
            &self.s.pending_moves,
            ranks.as_deref().unwrap_or_default(),
        )
    }
    pub(super) fn state_digest_at(
        &self,
        mode: DigestMode,
        tick: u64,
        pending_moves: &[BodyMoveRecord3d<P>],
        ranks: &[u32],
    ) -> Res<[u8; 32]> {
        let exact = mode == DigestMode::ExactInternal;
        let mut h = CanonicalHasher::new("baryx.world3d.v1");
        let s = &self.s;
        if !exact {
            h.push_u64(tick);
            h.push_vec3(s.gravity)?;
            s.ignored.encode_semantic(&mut h);
            for i in 0..s.ids.body.high_water_mark() {
                let slot = *s.slots.get(i).ok_or(BAD)?;
                if !slot.is_alive() || slot.flags() & body_flags::QUARANTINED != 0 {
                    continue;
                }
                let b = s.sim(slot);
                let v = s.state(slot);
                h.push_u32(i as u32);
                h.push_u32(slot.body_type() as u32);
                h.push_u32(
                    u32::from(slot.set_index == SET_AWAKE)
                        | (u32::from(slot.set_index == SET_DISABLED) << 1),
                );
                b.position.encode_canonical(&mut h)?;
                h.push_quat(b.rotation)?;
                h.push_vec3(v.lin_vel)?;
                h.push_vec3(v.ang_vel)?;
            }
            return Ok(h.finalize());
        }
        s.ignored.encode_canonical(&mut h);
        if exact && !pending_moves.is_empty() {
            h.push_u64(pending_moves.len() as u64);
            for m in pending_moves {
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
        h.push_u64(tick);
        h.push_u32(exact as u32);
        if exact {
            for &rank in ranks {
                h.push_u32(rank);
            }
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
            h.push_u32(u32::from(c.enable_kinematic_containment));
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
                if b.sleep_drift != [Vec3::ZERO; 3] {
                    h.push_u32(u32::from_le_bytes(*b"SLP3"));
                    for point in b.sleep_drift {
                        h.push_vec3(point)?;
                    }
                }
                h.push_u32(b.steps);
                h.push_u32(b.iters);
                if b.motion != MotionLimits::default() {
                    h.push_u32(u32::MAX);
                    h.push_u32(
                        u32::from(b.motion.gyro) | (u32::from(b.motion.enhanced_edges) << 1),
                    );
                    h.push_f32(b.motion.linear)?;
                    h.push_f32(b.motion.angular)?;
                }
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
            if w.has_surface_ids() {
                h.push_u32(u32::from_le_bytes(*b"SUR3"));
                h.push_u32(u32::from(w.material_a) | (u32::from(w.material_b) << 16));
                for i in 0..w.count {
                    h.push_u32(w.subshape_a[i]);
                    h.push_u32(w.subshape_b[i]);
                }
            }
            if w.has_bounce_report() {
                h.push_u32(u32::MAX);
                for v in w.reported {
                    h.push_f32(v)?;
                }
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

// Minimal empty shared handles so released checkpoints detach cold roots without
// embedding a second full `State<P>` or allocating new `Arc`s during release.
#[derive(Default)]
pub(super) struct EmptyRoots3d<P: WorldPos3> {
    pub(super) ids: Arc<Ids>,
    pub(super) slots: PagedCowVec<BodySlot, 256>,
    pub(super) shapes: PagedCowVec<ShapeSlot3d, 256>,
    pub(super) users: PagedCowVec<u64, 512>,
    pub(super) sets: Sets<P>,
    pub(super) cold: ColdSets<P>,
    pub(super) ignored: baryx_core::IgnoredPairs,
    pub(super) attached_at: Arc<Vec<u64>>,
    pub(super) chunks: Arc<Chunks>,
    pub(super) paths: Arc<crate::path::PathRegistry>,
    pub(super) materials: Arc<Vec<(u16, PhysicsMaterial3d)>>,
    #[cfg(feature = "articulation")]
    pub(super) topology: trees::EmptyTopology,
}

impl<P: WorldPos3> State<P> {
    pub(super) fn release_cold_roots(&mut self, empty: &EmptyRoots3d<P>) {
        self.sensors.attached_at.clone_from(&empty.attached_at);
        self.ignored.clone_from(&empty.ignored);
        self.chunks.clone_from(&empty.chunks);
        self.paths.clone_from(&empty.paths);
        self.materials.clone_from(&empty.materials);
    }
}

#[derive(Clone, Copy, PartialEq)]
enum Transaction {
    Host,
    Edit,
    Step,
}

#[derive(Default, Clone, Copy)]
enum Capture {
    #[default]
    Full,
    Physics {
        saved_ids: bool,
    },
}

/// Reusable core-only undo buffer. After each transaction the checkpoint releases
/// shared page directories and cold roots while retaining hot buffer capacity.
#[derive(Default)]
pub struct CoreCheckpoint3d<P: WorldPos3> {
    capture: Capture,
    pub(super) before: Snapshot<P>,
    pub(super) empty: EmptyRoots3d<P>,
    pub(super) events: StepEvents,
    pub(super) log: DeterminismLog,
    pub(super) candidates: Vec<PairKey>,
    pub(super) moves: Vec<BodyMoveRecord3d<P>>,
}
impl<P: WorldPos3> CoreCheckpoint3d<P> {
    fn reserve(&mut self, bodies: usize, shapes: usize, pairs: usize) -> Res {
        let s = self.before.state_mut();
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
        let result = self.run_transaction(&mut j, run, Transaction::Edit);
        self.journal = Some(j);
        result
    }

    /// Commit the closure's value on success, or restore core state, event streams,
    /// determinism log and query publication on error. Reuse the checkpoint across calls.
    ///
    /// The caller is responsible for restoring external effects.
    /// If rollback itself fails, its error takes precedence and queries remain dirty.
    pub fn try_core_transaction<T>(
        &mut self,
        scratch: &mut CoreCheckpoint3d<P>,
        f: impl FnOnce(&mut Self) -> Res<T>,
    ) -> Res<T> {
        let result = self.run_transaction(scratch, f, Transaction::Host);
        // A host can repeatedly republish a moved pair without ever stepping.
        // Retire duplicate keys here instead of accumulating them until detection.
        if self.broad.keys.len() > self.broad.table.len() {
            self.broad.compact_keys();
        }
        result
    }

    pub(super) fn step_transaction(&mut self, run: impl FnOnce(&mut Self) -> Res) -> Res {
        let mut j = self.journal.take().unwrap_or_default();
        let result = self.run_transaction(&mut j, run, Transaction::Step);
        self.journal = Some(j);
        result
    }

    fn capture_transaction(&mut self, j: &mut CoreCheckpoint3d<P>, transaction: Transaction) {
        let snap = &mut j.before;
        snap.limits = self.limits;
        snap.pages = self.pages;
        let d = snap.state_mut();
        if transaction == Transaction::Step && !self.has_due_operations() {
            self.s.copy_step_pages(d, &mut self.pools);
            self.s.copy_step_values(d);
            // Joint breakage can free handles, including joints woken this tick.
            let saved_ids = self.s.ids.joint.live_count() != 0;
            if saved_ids {
                d.ids.clone_from(&self.s.ids);
            }
            j.capture = Capture::Physics { saved_ids };
        } else {
            self.s.copy_to(d, &mut self.pools);
            j.capture = Capture::Full;
        }
        if transaction == Transaction::Step {
            // Detection overwrites candidates. Published moves remain untouched
            // until finish_moves, after the last fallible commit operation.
            ::core::mem::swap(&mut j.candidates, &mut self.broad.candidates);
            self.broad.candidates.clear();
        } else {
            j.moves.clone_from(&self.moves);
            j.candidates.clone_from(&self.broad.candidates);
        }
    }

    pub(super) fn restore_checkpoint(
        &mut self,
        j: &mut CoreCheckpoint3d<P>,
        next: Option<CowPools>,
    ) -> Res {
        if let Capture::Physics { saved_ids } = j.capture {
            let d = j.before.state_mut();
            self.s.copy_user_pages(d, &mut self.pools);
            self.s.copy_step_inputs(d);
            if !saved_ids {
                d.ids.clone_from(&self.s.ids);
            }
            j.capture = Capture::Full;
        }
        self.restore_core(&j.before, next)?;
        self.broad.candidates.clone_from(&j.candidates);
        Ok(())
    }

    pub(super) fn capture_step_checkpoint(&mut self, j: &mut CoreCheckpoint3d<P>) {
        self.prepare_query_write();
        self.capture_transaction(j, Transaction::Step);
        ::core::mem::swap(&mut j.events, &mut self.events);
        ::core::mem::swap(&mut j.log, &mut self.log);
    }

    pub(super) fn release_checkpoint(&mut self, j: &mut CoreCheckpoint3d<P>) {
        let d = j.before.state_mut();
        let empty = &j.empty;
        #[cfg(feature = "articulation")]
        d.trees.release_checkpoint_roots(&empty.topology);
        if matches!(j.capture, Capture::Full) {
            d.queue.clear();
            d.release_cold_roots(empty);
            d.cold.static_set.clone_from(&empty.cold.static_set);
            ::core::mem::replace(&mut d.users, empty.users.clone())
                .recycle_into(&mut self.pools.cow.user);
        }
        if !matches!(j.capture, Capture::Physics { saved_ids: false }) {
            recycle_ids(&mut d.ids, &empty.ids, &mut self.spare_ids);
        }
        let old_disabled =
            ::core::mem::replace(&mut d.cold.disabled_set, empty.cold.disabled_set.clone());
        self.pools.recycle_disabled(old_disabled);
        ::core::mem::replace(&mut d.slots, empty.slots.clone())
            .recycle_into(&mut self.pools.cow.body);

        ::core::mem::replace(&mut d.shapes, empty.shapes.clone())
            .recycle_into(&mut self.pools.cow.shape);
        empty.sets.copy_sleeping_into_pooled(
            &mut d.sets,
            &mut self.pools.roots,
            &mut self.pools.sleep,
        );
    }

    pub(super) fn debris_transaction<T>(
        &mut self,
        run: impl FnOnce(&mut Self) -> Res<T>,
    ) -> Res<T> {
        let mut j = self.journal.take().unwrap_or_default();
        let result = self.run_transaction(&mut j, run, Transaction::Host);
        self.journal = Some(j);
        result
    }
    fn run_transaction<T>(
        &mut self,
        j: &mut CoreCheckpoint3d<P>,
        run: impl FnOnce(&mut Self) -> Res<T>,
        transaction: Transaction,
    ) -> Res<T> {
        let preserve_reads = transaction == Transaction::Host;
        self.capture_transaction(j, transaction);
        let (epoch, kind, dirty, profile) = (
            self.epoch,
            self.epoch_kind,
            self.dirty,
            self.profile.clone(),
        );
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
        let combiners = self.combiners;
        let mut result = run(self);
        let undo = self.pools.cow_undo.take().unwrap_or_default();
        let mut restored = false;
        if result.is_err() {
            self.combiners = combiners;
            self.profile = profile;
            let rollback = self.restore_checkpoint(j, undo.original);
            match rollback {
                Ok(()) => {
                    self.epoch = epoch;
                    self.epoch_kind = kind;
                    self.dirty = dirty;
                    restored = true;
                    if transaction != Transaction::Step {
                        self.moves.clone_from(&j.moves);
                    }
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
        if restored || (result.is_ok() && !preserve_reads && self.s.tick == j.before.step_index()) {
            ::core::mem::swap(&mut j.events, &mut self.events);
            ::core::mem::swap(&mut j.log, &mut self.log);
        }
        self.release_checkpoint(j);
        result
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn failed_core_transaction_restores_material_combiners() {
        let mut w = World3d::new();
        w.set_friction_combiner(Some(|a, _, b, _| a + b)).unwrap();
        let result = w.try_core_transaction(&mut World3dCoreCheckpoint::default(), |w| {
            w.set_friction_combiner(None)?;
            w.set_restitution_combiner(Some(|a, _, _, _| a))?;
            Err::<(), _>(BAD)
        });
        assert_eq!(result, Err(BAD));
        assert_eq!(w.friction_combiner().unwrap()(1., 0, 2., 0), 3.);
        assert!(w.restitution_combiner().is_none());
    }
    #[test]
    fn static_checkpoint_is_shared_and_atomic() {
        let mut w = World3d::new();
        for _ in 0..2048 {
            w.create_body(BodyDesc3d::static_at(Vec3::ZERO)).unwrap();
        }
        let before = w.state_digest(DigestMode::ExactInternal).unwrap();
        let mut scratch = World3dCoreCheckpoint::default();
        let mut shared = false;
        let result = w.try_core_transaction(&mut scratch, |w| {
            shared = Arc::strong_count(&w.s.cold.static_set) > 1;
            w.create_body(BodyDesc3d::static_at(Vec3::Y))?;
            Err::<(), _>(BAD)
        });
        assert_eq!(result, Err(BAD));
        assert_eq!(w.state_digest(DigestMode::ExactInternal).unwrap(), before);
        assert!(shared);
    }
    #[test]
    fn moved_static_drops_pair() {
        let mut w = World3d::new();
        let a = w.create_body(BodyDesc3d::static_at(Vec3::ZERO)).unwrap();
        let b = w.create_body(BodyDesc3d::dynamic_at(Vec3::Y)).unwrap();
        for id in [a, b] {
            w.attach_shape(
                id,
                ShapeDesc3d::new(Shape3d::Sphere(Sphere3d::try_new(0.5).unwrap())),
            )
            .unwrap();
        }
        w.sync_queries().unwrap();
        assert_eq!(w.broad.table.len(), 1);
        let mut near = World3dSnapshot::default();
        w.capture_snapshot(&mut near);
        w.sync_body_transform(a, Vec3::X * 100., Quat::IDENTITY, false)
            .unwrap();
        w.sync_queries().unwrap();
        assert_eq!(w.broad.table.len(), 0);
        let mut far = World3dSnapshot::default();
        w.capture_snapshot(&mut far);
        for _ in 0..32 {
            for (snapshot, n) in [(&near, 1), (&far, 0)] {
                w.restore_snapshot(snapshot).unwrap();
                assert_eq!(w.broad.table.len(), n);
                assert_eq!(w.broad.keys.len(), n);
            }
        }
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
            assert!(Arc::get_mut(&mut s.cold.static_set).is_some());
            assert!(Arc::get_mut(&mut s.cold.disabled_set).is_some());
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
