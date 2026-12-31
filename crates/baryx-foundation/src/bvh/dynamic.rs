// Shared implementation included by dynamic2d and dynamic3d. Each supplies the
// concrete tree, geometry and inline/cold filter accessors. Keep the publication
// protocol, topology and proxy bookkeeping identical across dimensions.
include!("dynamic_validate.rs");
include!("dynamic_publish.rs");
include!("dynamic_topology.rs");
include!("dynamic_quality.rs");
include!("dynamic_tests.rs");

/// Persistent fat bounds and user metadata for an active proxy.
#[derive(Clone, Copy, Debug)]
pub struct Proxy {
    /// Latest validated tight bounds.
    pub tight_aabb: Area,
    /// Conservative swept bounds at last insertion or escape.
    pub fat_aabb: Area,
    /// Bilateral layer mask.
    pub filter: CollisionFilter,
    /// Caller-owned shape slot, unique within the tree.
    pub leaf_id: u32,
    /// Stable ray tie key.
    pub tie_key: u64,
    /// Queued for the next publication.
    pub moved: bool,
    pending_slot: u32,
    active: usize,
    leaf: usize,
}

/// Persistent proxy manager. Mutations affect the next commit only. Readers hold an Arc
/// to the last publication, including its leaf metadata, independently of live slot reuse.
#[derive(Clone, Debug, Default)]
pub struct Manager {
    margin: f32,
    proxies: Vec<Option<Proxy>>,
    active: Vec<DynamicProxyId>,
    free: Vec<DynamicProxyId>,
    pending: Vec<DynamicProxyId>,
    moved: Vec<DynamicProxyId>,
    moved_leaves: Vec<usize>,
    topology_dirty: bool,
    removed: Vec<usize>,
    changes: Changes,
    rebuilds: u64,
    quality_cost: f64,
    quality_raw: f64,
    quality_peak: f64,
    quality_leaves: usize,
    dirty_paths: usize,
    links: Topology,
    build: Build,
    front: Arc<Tree>,
    back: Option<Arc<Tree>>,
    // One bit per internal node for batched bounds-only refits.
    dirty_nodes: Vec<u64>,
}
fn fatten(tight: Area, d: Vector, margin: f32) -> Area {
    let pad = Vector::splat(margin);
    let fat = Area::new(
        tight.min - pad + d.min(Vector::ZERO),
        tight.max + pad + d.max(Vector::ZERO),
    );
    if fat.min.is_finite() && fat.max.is_finite() {
        fat
    } else {
        tight
    }
}
impl Manager {
    /// Creates an empty manager. Negative or nonfinite margins are treated as zero.
    pub fn new(margin: f32) -> Self {
        Self {
            margin: if margin.is_finite() && margin > 0.0 {
                margin
            } else {
                0.0
            },
            ..Self::default()
        }
    }
    /// Current fat-AABB hysteresis margin.
    #[inline]
    pub fn margin(&self) -> f32 {
        self.margin
    }
    /// Updates the fat-AABB hysteresis margin and refattens active proxies if changed.
    pub fn set_margin(&mut self, margin: f32) {
        let next = if margin.is_finite() && margin > 0.0 {
            margin
        } else {
            0.0
        };
        if self.margin == next {
            return;
        }
        self.margin = next;
        for &id in &self.active {
            if let Some(p) = &mut self.proxies[id.0 as usize] {
                let fat = fatten(p.tight_aabb, Vector::ZERO, self.margin);
                if p.fat_aabb != fat {
                    p.fat_aabb = fat;
                    if !p.moved {
                        p.moved = true;
                        p.pending_slot = self.pending.len() as u32;
                        self.pending.push(id);
                    }
                }
            }
        }
    }
    /// Borrow the last publication without retaining an independent snapshot.
    pub fn committed(&self) -> &Tree {
        &self.front
    }
    /// Immutable Mode-A capture in O(1). One retained generation supports
    /// allocation-free publication with reserved buffers. Holding both generations
    /// across another write requires a private copy of the latest tree.
    pub fn snapshot(&self) -> Arc<Tree> {
        self.front.clone()
    }
    /// Returns the current live proxy, including uncommitted changes.
    pub fn proxy(&self, id: DynamicProxyId) -> Option<&Proxy> {
        self.proxies.get(id.0 as usize)?.as_ref()
    }
    /// Returns the proxy at a dense active index.
    pub fn active_proxy(&self, index: usize) -> Option<DynamicProxyId> {
        self.active.get(index).copied()
    }
    /// Dense index for a live proxy.
    pub fn active_index(&self, id: DynamicProxyId) -> Option<usize> {
        Some(self.proxy(id)?.active)
    }
    /// Proxy at a dense leaf in the last publication.
    pub fn proxy_for_leaf(&self, index: usize) -> Option<DynamicProxyId> {
        let id = *self.links.leaf_proxy.get(index)?;
        (self.leaf_for_proxy(id) == Some(index)).then_some(id)
    }
    /// Published dense leaf for a live proxy, if it was already committed.
    pub fn leaf_for_proxy(&self, id: DynamicProxyId) -> Option<usize> {
        let slot = self.proxy(id)?.leaf;
        (slot != usize::MAX).then_some(slot)
    }
    /// Inserts a new shape and queues it for pair discovery. Shape IDs must be unique.
    pub fn insert_proxy(
        &mut self,
        tight_aabb: Area,
        displacement: Vector,
        filter: CollisionFilter,
        leaf_id: u32,
        tie_key: u64,
    ) -> Result<DynamicProxyId, PhysicsError> {
        if self.active.len() >= (CHILD_INDEX_MASK / 2) as usize {
            return Err(PhysicsError::CapacityExceeded);
        }
        if !tight_aabb.min.is_finite() || !tight_aabb.max.is_finite() || !displacement.is_finite() {
            return Err(PhysicsError::NonFinite);
        }
        if !tight_aabb.intersects(tight_aabb) {
            return Err(PhysicsError::DegenerateShape);
        }
        let fat_aabb = fatten(tight_aabb, displacement, self.margin);
        let id = self.free.pop().unwrap_or_else(|| {
            let id = DynamicProxyId(self.proxies.len() as u32);
            self.proxies.push(None);
            id
        });
        self.proxies[id.0 as usize] = Some(Proxy {
            tight_aabb,
            fat_aabb,
            filter,
            leaf_id,
            tie_key,
            moved: true,
            pending_slot: self.pending.len() as u32,
            active: self.active.len(),
            leaf: usize::MAX,
        });
        self.active.push(id);
        self.pending.push(id);
        // A full set of movers must fit even on the first frame after construction.
        let need = self.active.len();
        if self.moved.capacity() < need {
            self.moved.reserve(need - self.moved.len());
        }
        if self.moved_leaves.capacity() < need {
            self.moved_leaves.reserve(need - self.moved_leaves.len());
        }
        self.topology_dirty = true;
        Ok(id)
    }
    /// Unlinks in O(1) and repairs the reverse active index after swap removal.
    pub fn remove_proxy(&mut self, id: DynamicProxyId) -> bool {
        let Some(p) = self.proxies.get_mut(id.0 as usize).and_then(Option::take) else {
            return false;
        };
        if p.leaf != usize::MAX {
            self.removed.push(p.leaf);
        }
        // Cancel the pending entry too. Repeated reuse of a single proxy slot
        // within a frame cannot grow the queue beyond the live proxy capacity.
        if p.moved {
            let k = p.pending_slot as usize;
            self.pending.swap_remove(k);
            if let Some(other) = self.pending.get(k)
                && let Some(proxy) = &mut self.proxies[other.0 as usize]
            {
                proxy.pending_slot = p.pending_slot;
            }
        }
        self.active.swap_remove(p.active);
        if let Some(moved) = self.active.get(p.active)
            && let Some(proxy) = &mut self.proxies[moved.0 as usize]
        {
            proxy.active = p.active;
        }
        self.free.push(id);
        self.topology_dirty = true;
        true
    }

    /// Reports whether `id` exists and its current fat bounds already enclose `tight`.
    #[inline]
    pub fn proxy_contains(&self, id: DynamicProxyId, tight: Area) -> bool {
        self.proxy(id)
            .is_some_and(|p| contains_aabb(p.fat_aabb, tight))
    }

    /// Updates `tight_aabb` in place when `id` is live and `fat_aabb` already encloses `tight`.
    /// Returns `true` if updated without escaping, or `false` if a full `try_update_proxy` is needed.
    #[inline]
    pub fn try_update_proxy_tight_contained(&mut self, id: DynamicProxyId, tight: Area) -> bool {
        let Some(p) = self.proxies.get_mut(id.0 as usize).and_then(Option::as_mut) else {
            return false;
        };
        if tight.min.is_finite()
            && tight.max.is_finite()
            && tight.intersects(tight)
            && contains_aabb(p.fat_aabb, tight)
        {
            p.tight_aabb = tight;
            true
        } else {
            false
        }
    }

    /// Reports escape (true) or containment (false). Errors leave the proxy and queue intact.
    pub fn try_update_proxy(
        &mut self,
        id: DynamicProxyId,
        tight: Area,
        displacement: Vector,
    ) -> Result<bool, PhysicsError> {
        let p = self
            .proxies
            .get_mut(id.0 as usize)
            .and_then(Option::as_mut)
            .ok_or(PhysicsError::InvalidHandle)?;
        if !tight.min.is_finite() || !tight.max.is_finite() || !displacement.is_finite() {
            return Err(PhysicsError::NonFinite);
        }
        if !tight.intersects(tight) {
            return Err(PhysicsError::DegenerateShape);
        }
        if contains_aabb(p.fat_aabb, tight) {
            p.tight_aabb = tight;
            return Ok(false);
        }
        let fat = fatten(tight, displacement, self.margin);
        p.tight_aabb = tight;
        p.fat_aabb = fat;
        if !p.moved {
            p.moved = true;
            p.pending_slot = self.pending.len() as u32;
            self.pending.push(id);
        }
        Ok(true)
    }
    /// Queue a contained edit for pair rediscovery without changing tree topology.
    pub fn mark_proxy_moved(&mut self, id: DynamicProxyId) -> Result<(), PhysicsError> {
        let p = self
            .proxies
            .get_mut(id.0 as usize)
            .and_then(Option::as_mut)
            .ok_or(PhysicsError::InvalidHandle)?;
        if !p.moved {
            p.moved = true;
            p.pending_slot = self.pending.len() as u32;
            self.pending.push(id);
        }
        Ok(())
    }
    /// Flush bounds for a cold query while retaining the moved set for publication.
    pub fn flush_sparse_bounds(&mut self) {
        if self.pending.is_empty() && !self.topology_dirty {
            return;
        }
        self.commit_sparse_updates();
        for &id in &self.moved {
            if let Some(p) = &mut self.proxies[id.0 as usize] {
                p.moved = true;
                p.pending_slot = self.pending.len() as u32;
                self.pending.push(id);
            }
        }
    }
    /// Number of full SAH builds, excluding sparse path updates.
    pub fn rebuild_count(&self) -> u64 {
        self.rebuilds
    }
    /// Number of active live proxies (including uncommitted insertions).
    pub fn active_count(&self) -> usize {
        self.active.len()
    }
    /// Whether any insertions, removals, or escaped bounds have not been committed yet.
    #[inline]
    pub fn has_pending(&self) -> bool {
        self.topology_dirty || !self.pending.is_empty()
    }

    /// Live proxies inserted or requeued since the last commit, without duplicates.
    pub fn pending_proxies(&self) -> impl Iterator<Item = &Proxy> + '_ {
        self.pending.iter().filter_map(|&id| self.proxy(id))
    }

    /// Queue a leaf with zero displacement. The returned proxy survives dense slot moves.
    pub fn insert_leaf(&mut self, leaf: Leaf) -> Result<DynamicProxyId, PhysicsError> {
        self.insert_proxy(
            leaf.bounds,
            Vector::ZERO,
            leaf.filter,
            leaf.leaf_id,
            leaf.tie_key,
        )
    }
    /// Queue removal. Publish with commit_sparse_updates.
    pub fn remove_leaf(&mut self, id: DynamicProxyId) -> bool {
        self.remove_proxy(id)
    }
    /// Queue a tight bounds edit. Returns whether it escaped the fat bounds.
    pub fn update_leaf(&mut self, id: DynamicProxyId, bounds: Area) -> Result<bool, PhysicsError> {
        self.try_update_proxy(id, bounds, Vector::ZERO)
    }

    /// Reserve an absolute live-leaf capacity for incremental edits and both publications.
    /// Call before retaining snapshots. Includes SAH build input and scratch.
    pub fn reserve(&mut self, count: usize) -> Result<(), PhysicsError> {
        if count > (CHILD_INDEX_MASK / 2) as usize {
            return Err(PhysicsError::CapacityExceeded);
        }
        // Include the same spare capacity as a cold rebuild, even at the live limit.
        let cap = growth_capacity(count);
        Tree::reserve_scratch(&mut self.build.scratch, count)?;
        reserve(&mut self.build.input, count)?;
        reserve(&mut self.proxies, cap)?;
        reserve(&mut self.active, cap)?;
        reserve(&mut self.free, count)?;
        reserve(&mut self.pending, cap)?;
        reserve(&mut self.moved, cap)?;
        reserve(&mut self.moved_leaves, cap)?;
        reserve(&mut self.removed, count)?;
        reserve(&mut self.links.leaf_proxy, cap)?;
        reserve(&mut self.links.leaf_parent, cap)?;
        reserve(&mut self.links.node_parent, cap)?;
        reserve(&mut self.links.room, cap)?;
        reserve(&mut self.dirty_nodes, count.div_ceil(64))?;
        reserve(&mut self.changes.nodes, count)?;
        reserve(&mut self.changes.leaves, cap)?;
        reserve(&mut self.changes.marks, cap)?;
        let back = self.back.get_or_insert_with(|| self.front.clone());
        for buf in [&mut self.front, back] {
            let t = Arc::make_mut(buf);
            reserve(&mut t.leaves, cap)?;
            t.reserve_nodes(count)?;
        }
        Ok(())
    }

    /// Publish arbitrary batches of edits. Only the first nonempty publication builds SAH.
    pub fn commit_sparse_updates(&mut self) {
        self.commit(1., true, None);
    }

    /// Publish edits, allowing a bulk build above the requested churn fraction or
    /// after extreme quality degradation, including mixed topology and bounds edits.
    pub fn commit_updates(&mut self, full_rebuild_fraction: f32) {
        self.commit_updates_with_optimization(full_rebuild_fraction, None);
    }

    /// Publish as in [Self::commit_updates], optionally regrouping internal siblings
    /// after sparse edits. Supply the same logical tick on replay. Actual bounds and
    /// topology changes set the work budget (at most 32 probes). Regrouping preserves
    /// dense leaf indices but can change traversal order. Full builds skip probes.
    pub fn commit_updates_with_optimization(
        &mut self,
        rebuild_ratio: f32,
        optimization_tick: Option<u64>,
    ) {
        self.commit(rebuild_ratio, false, optimization_tick);
    }

    fn commit(&mut self, full_rebuild_fraction: f32, sparse: bool, tick: Option<u64>) {
        self.pending.sort_unstable();
        let threshold =
            crate::math::clamp_f32(full_rebuild_fraction, 0.0, 1.0) * self.active.len() as f32;
        let edits = self.pending.len() + self.removed.len();
        if edits > 0 {
            let geometric_growth = !sparse
                && full_rebuild_fraction < 1.0
                && self.active.len() >= 32
                && (self.quality_leaves < 16
                    || self.active.len() >= self.quality_leaves.saturating_mul(2));
            if self.rebuilds == 0
                || geometric_growth
                || (!sparse && edits > 1 && edits as f32 > threshold)
            {
                self.rebuild();
                self.removed.clear();
            } else {
                // Pure growth already has its own geometric rebuild policy.
                let growth = self.active.len().saturating_sub(self.front.leaf_count());
                let edits = self.edit_sparse(tick);
                if !sparse && edits > growth && self.needs_quality_rebuild(edits) {
                    self.rebuild();
                }
            }
        }
        self.topology_dirty = false;
        self.moved_leaves.clear();
        self.moved.clear();
        for id in self.pending.drain(..) {
            if let Some(p) = &mut self.proxies[id.0 as usize] {
                p.moved = false;
                self.moved.push(id);
                self.moved_leaves.push(p.leaf);
            }
        }
    }

    /// Unique dirty proxy slots at the last commit, sorted by slot.
    pub fn moved_proxies(&self) -> &[DynamicProxyId] {
        &self.moved
    }
    /// Live leaves inserted or requeued since the last commit, without duplicates.
    pub fn pending_leaf_ids(&self) -> impl Iterator<Item = u32> + '_ {
        self.pending
            .iter()
            .filter_map(|&id| self.proxy(id).map(|p| p.leaf_id))
    }
    /// Replaces output with canonical sorted pairs involving at least one moved leaf.
    pub fn query_moved_self_pairs(&self, mode: SimdMode, out: &mut Vec<(u32, u32)>) {
        self.query(&self.front, mode, true, out);
    }
    /// Replaces output with sorted pairs (moved shape, other shape), preserving tree order.
    pub fn query_moved_vs_tree(&self, other: &Tree, mode: SimdMode, out: &mut Vec<(u32, u32)>) {
        self.query(other, mode, false, out);
    }
    fn query(&self, other: &Tree, mode: SimdMode, same: bool, out: &mut Vec<(u32, u32)>) {
        out.clear();
        if self.moved_leaves.is_empty() || !self.front.root_filter().matches(other.root_filter()) {
            return;
        }
        // Dense commits can traverse the two trees together. Sparse commits
        // only seed queries from changed leaves, independent of sleeper count.
        if self.moved_leaves.len() == self.front.leaf_count() {
            if same {
                self.front.query_self_pairs(out);
                out.retain(|(a, b)| a != b);
            } else {
                self.front.query_cross_pairs(other, out);
            }
        } else {
            for &slot in &self.moved_leaves {
                let leaf = &self.front.leaves()[slot];
                let a = leaf.leaf_id;
                other.query_aabb_with(leaf.bounds, leaf.filter, mode, |b| {
                    if !same {
                        out.push((a, b));
                    } else if a != b {
                        out.push((a.min(b), a.max(b)));
                    }
                });
            }
        }
        out.sort_unstable();
        out.dedup();
    }
    /// Shares the published tree and copies mutable metadata into prewarmed rollback buffers.
    pub fn copy_into(&self, dst: &mut Self) {
        dst.removed.clone_from(&self.removed);
        dst.links.room.clone_from(&self.links.room);
        dst.rebuilds = self.rebuilds;
        dst.margin = self.margin;
        dst.quality_cost = self.quality_cost;
        dst.quality_raw = self.quality_raw;
        dst.quality_peak = self.quality_peak;
        dst.quality_leaves = self.quality_leaves;
        dst.dirty_paths = self.dirty_paths;
        dst.topology_dirty = self.topology_dirty;
        dst.front.clone_from(&self.front);
        dst.back = None;
        dst.changes.clear();
        dst.changes.marks.resize(self.front.leaf_count(), 0);
        dst.dirty_nodes.clone_from(&self.dirty_nodes);
        dst.proxies.clone_from(&self.proxies);
        dst.free.clone_from(&self.free);
        dst.active.clone_from(&self.active);
        dst.pending.clone_from(&self.pending);
        dst.moved.clone_from(&self.moved);
        dst.moved_leaves.clone_from(&self.moved_leaves);
        dst.links.node_parent.clone_from(&self.links.node_parent);
        dst.links.leaf_parent.clone_from(&self.links.leaf_parent);
        dst.links.leaf_proxy.clone_from(&self.links.leaf_proxy);
    }
}
