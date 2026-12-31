// Shared implementation included by dynamic2d and dynamic3d. Each supplies the
// concrete tree, geometry and inline/cold filter accessors. Keep the publication
// protocol, topology and proxy bookkeeping identical across dimensions.
// Two spare levels for spatial locality beyond ceil(log4(N + 1)).
const fn insertion_levels(leaves: usize) -> u8 {
    (usize::BITS - leaves.leading_zeros()).div_ceil(2) as u8 + 2
}

// At most three pending siblings per level, plus the next node, must fit inline.
const _: () =
    assert!(3 * (insertion_levels((CHILD_INDEX_MASK / 2) as usize) as usize) < super::TRAVERSAL_STACK_CAP);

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
#[derive(Clone, Copy, Debug, Default)]
struct Parent {
    node: u32,
    slot: u8,
}
#[derive(Clone, Debug, Default)]
struct Topology {
    node_parent: Vec<Parent>,
    room: Vec<u8>,
    leaf_parent: Vec<Parent>,
    leaf_proxy: Vec<DynamicProxyId>,
}
#[derive(Clone, Debug, Default)]
struct Build {
    scratch: Scratch,
    input: Vec<Leaf>,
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

    /// Verifies proxy directory, pending/free queues, fat-bounds containment, and published BVH4
    /// topology consistency.
    pub fn validate_invariants(&self) -> Result<(), PhysicsError> {
        let t = self.committed();
        t.validate_invariants()?;
        let links = &self.links;
        if links.node_parent.len() != t.node_count()
            || links.room.len() != t.node_count()
            || links.leaf_parent.len() != t.leaf_count()
            || links.leaf_proxy.len() != t.leaf_count()
        {
            return Err(PhysicsError::BinaryMalformed);
        }
        let mut removed_leaves = alloc::vec![false; t.leaf_count()];
        for &slot in &self.removed {
            if slot >= t.leaf_count() || core::mem::replace(&mut removed_leaves[slot], true) {
                return Err(PhysicsError::BinaryMalformed);
            }
        }
        // Movers refer to the last publication, even across an uncommitted removal.
        if self.moved.len() != self.moved_leaves.len()
            || self.moved.iter().zip(&self.moved_leaves).any(|(id, &slot)| {
                links.leaf_proxy.get(slot) != Some(id)
            })
        {
            return Err(PhysicsError::BinaryMalformed);
        }
        let mut leaf_ids = Vec::with_capacity(self.active.len());
        let mut seen_active = alloc::vec![false; self.proxies.len()];
        let mut seen_free = alloc::vec![false; self.proxies.len()];
        let mut seen_pending = alloc::vec![false; self.proxies.len()];
        for (idx, &id) in self.active.iter().enumerate() {
            let slot = id.0 as usize;
            let Some(p) = self.proxies.get(slot).and_then(Option::as_ref) else {
                return Err(PhysicsError::InvalidHandle);
            };
            if core::mem::replace(&mut seen_active[slot], true)
                || p.active != idx
                || !p.tight_aabb.min.is_finite()
                || !p.tight_aabb.max.is_finite()
                || !p.tight_aabb.intersects(p.tight_aabb)
                || !p.fat_aabb.min.is_finite()
                || !p.fat_aabb.max.is_finite()
                || !p.fat_aabb.intersects(p.fat_aabb)
                || !contains_aabb(p.fat_aabb, p.tight_aabb)
            {
                return Err(PhysicsError::BinaryMalformed);
            }
            leaf_ids.push(p.leaf_id);
            if p.leaf != usize::MAX {
                if p.leaf >= t.leaf_count()
                    || removed_leaves[p.leaf]
                    || links.leaf_proxy[p.leaf] != id
                {
                    return Err(PhysicsError::BinaryMalformed);
                }
                let leaf = t.leaves()[p.leaf];
                if leaf.leaf_id != p.leaf_id
                    || leaf.tie_key != p.tie_key
                    || leaf.filter != p.filter
                    || (!p.moved && leaf.bounds != p.fat_aabb)
                {
                    return Err(PhysicsError::BinaryMalformed);
                }
            } else if !self.topology_dirty || !p.moved {
                return Err(PhysicsError::BinaryMalformed);
            }
        }
        leaf_ids.sort_unstable();
        if leaf_ids.windows(2).any(|ids| ids[0] == ids[1]) {
            return Err(PhysicsError::BinaryMalformed);
        }
        for &id in &self.free {
            let slot = id.0 as usize;
            if slot >= self.proxies.len()
                || self.proxies[slot].is_some()
                || core::mem::replace(&mut seen_free[slot], true)
            {
                return Err(PhysicsError::BinaryMalformed);
            }
        }
        for (slot, &id) in self.pending.iter().enumerate() {
            let idx = id.0 as usize;
            let Some(p) = self.proxies.get(idx).and_then(Option::as_ref) else {
                return Err(PhysicsError::InvalidHandle);
            };
            if core::mem::replace(&mut seen_pending[idx], true)
                || !p.moved
                || p.pending_slot as usize != slot
            {
                return Err(PhysicsError::BinaryMalformed);
            }
        }
        for (i, entry) in self.proxies.iter().enumerate() {
            match entry {
                Some(p) => {
                    if !seen_active[i] || seen_free[i] || p.moved != seen_pending[i] {
                        return Err(PhysicsError::BinaryMalformed);
                    }
                }
                None => {
                    if seen_active[i] || !seen_free[i] || seen_pending[i] {
                        return Err(PhysicsError::BinaryMalformed);
                    }
                }
            }
        }
        if !self.has_pending() && (!self.removed.is_empty() || t.leaf_count() != self.active.len())
        {
            return Err(PhysicsError::BinaryMalformed);
        }
        if t.node_count() > 0 {
            let mut seen_nodes = alloc::vec![false; t.node_count()];
            let mut seen_leaves = alloc::vec![false; t.leaf_count()];
            let mut stack = alloc::vec![0usize];
            while let Some(i) = stack.pop() {
                if i >= t.node_count() || core::mem::replace(&mut seen_nodes[i], true) {
                    return Err(PhysicsError::BinaryMalformed);
                }
                let n = &t.nodes()[i];
                let mut room = u8::MAX;
                for (k, &child) in n.child_id.iter().enumerate() {
                    if child == EMPTY_SLOT {
                        room = 1;
                        continue;
                    }
                    let j = (child & CHILD_INDEX_MASK) as usize;
                    let parent = if child & IS_LEAF_BIT == 0 {
                        if j >= t.node_count() {
                            return Err(PhysicsError::BinaryMalformed);
                        }
                        room = room.min(
                            links.room[j].checked_add(1).ok_or(PhysicsError::BinaryMalformed)?,
                        );
                        stack.push(j);
                        links.node_parent[j]
                    } else {
                        if j >= t.leaf_count() || core::mem::replace(&mut seen_leaves[j], true) {
                            return Err(PhysicsError::BinaryMalformed);
                        }
                        room = room.min(2);
                        if removed_leaves[j] {
                            if self.proxy_for_leaf(j).is_some() {
                                return Err(PhysicsError::BinaryMalformed);
                            }
                        } else {
                            let Some(pid) = self.proxy_for_leaf(j) else {
                                return Err(PhysicsError::BinaryMalformed);
                            };
                            let Some(p) = self.proxy(pid) else {
                                return Err(PhysicsError::BinaryMalformed);
                            };
                            if !p.moved && bounds(n, k) != p.fat_aabb {
                                return Err(PhysicsError::BinaryMalformed);
                            }
                        }
                        links.leaf_parent[j]
                    };
                    if parent.node as usize != i || parent.slot as usize != k {
                        return Err(PhysicsError::BinaryMalformed);
                    }
                }
                if room != links.room[i] {
                    return Err(PhysicsError::BinaryMalformed);
                }
            }
            if !seen_nodes.into_iter().all(|v| v) || !seen_leaves.into_iter().all(|v| v) {
                return Err(PhysicsError::BinaryMalformed);
            }
        }
        Ok(())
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
    /// Call before retaining snapshots. Cold SAH scratch is warmed by the initial build.
    pub fn reserve(&mut self, count: usize) -> Result<(), PhysicsError> {
        if count > (CHILD_INDEX_MASK / 2) as usize {
            return Err(PhysicsError::CapacityExceeded);
        }
        reserve(&mut self.proxies, count)?;
        reserve(&mut self.active, count)?;
        reserve(&mut self.free, count)?;
        reserve(&mut self.pending, count)?;
        reserve(&mut self.moved, count)?;
        reserve(&mut self.moved_leaves, count)?;
        reserve(&mut self.removed, count)?;
        reserve(&mut self.links.leaf_proxy, count)?;
        reserve(&mut self.links.leaf_parent, count)?;
        reserve(&mut self.links.node_parent, count)?;
        reserve(&mut self.links.room, count)?;
        reserve(&mut self.dirty_nodes, count.div_ceil(64))?;
        reserve(&mut self.changes.nodes, count)?;
        reserve(&mut self.changes.leaves, count)?;
        reserve(&mut self.changes.marks, count)?;
        let back = self.back.get_or_insert_with(|| self.front.clone());
        for buf in [&mut self.front, back] {
            let t = Arc::make_mut(buf);
            reserve(&mut t.leaves, count)?;
            t.reserve_nodes(count)?;
        }
        Ok(())
    }

    fn rebuild(&mut self) {
        self.rebuilds = self.rebuilds.wrapping_add(1);
        let b = &mut self.build;
        b.input.clear();
        for &id in &self.active {
            if let Some(p) = self.proxies[id.0 as usize] {
                // Carry the proxy through the SAH permutation without a reverse hash lookup.
                b.input.push(Leaf {
                    bounds: p.fat_aabb,
                    filter: p.filter,
                    tie_key: p.tie_key,
                    leaf_id: id.0,
                });
            }
        }
        // Reuse an unpinned publication. Never clone a pinned tree just to overwrite it.
        let back = self.back.get_or_insert_with(Arc::default);
        if Arc::get_mut(back).is_some() {
            core::mem::swap(&mut self.front, back);
        } else if Arc::get_mut(&mut self.front).is_none() {
            self.front = Arc::default();
        }
        let t = Arc::make_mut(&mut self.front);
        t.rebuild_sah_with_scratch(&b.input, &mut b.scratch);
        t.mark_dynamic();
        let n = t.node_count();
        let count = t.leaf_count();
        let links = &mut self.links;
        links.leaf_proxy.clear();
        links.leaf_parent.resize(count, Parent::default());
        links.node_parent.resize(n, Parent::default());
        links.room.resize(n, 0);
        self.dirty_nodes.resize(n.div_ceil(64), 0);
        self.changes.clear();
        // Leave growth space even when the cold count is a power of two.
        let cap = count + count.div_ceil(8);
        reserve_growth(&mut self.proxies, cap);
        reserve_growth(&mut self.active, cap);
        reserve_growth(&mut self.pending, cap);
        reserve_growth(&mut self.moved, cap);
        reserve_growth(&mut self.moved_leaves, cap);
        reserve_growth(&mut links.leaf_proxy, cap);
        reserve_growth(&mut links.leaf_parent, cap);
        reserve_growth(&mut links.node_parent, n + n.div_ceil(8));
        reserve_growth(&mut links.room, n + n.div_ceil(8));
        reserve_growth(&mut self.changes.marks, cap);
        reserve_growth(&mut self.changes.nodes, n);
        reserve_growth(&mut self.changes.leaves, cap);
        self.changes.marks.resize(count, 0);
        reserve_growth(&mut t.leaves, cap);
        for (i, leaf) in t.leaves.iter_mut().enumerate() {
            let id = DynamicProxyId(leaf.leaf_id);
            if let Some(p) = &mut self.proxies[id.0 as usize] {
                p.leaf = i;
                links.leaf_proxy.push(id);
                leaf.leaf_id = p.leaf_id;
            }
        }
        // SAH already populated bounds, masks and open tags. Children follow parents.
        for (i, node) in t.nodes.iter().enumerate().rev() {
            for (k, &child) in node.child_id.iter().enumerate() {
                if child != EMPTY_SLOT {
                    links.link(child, Parent::new(i, k));
                }
            }
            links.refresh_room(i, node);
        }
        self.changes.full = true;
        if let Some(other) = Arc::get_mut(back) {
            reserve_growth(&mut other.leaves, cap);
            self.changes.replay(t, other);
        }
        self.quality_cost = tree_cost(&self.front);
        self.quality_leaves = self.active.len();
        self.dirty_paths = 0;
    }

    // Prefer exclusive mutation. If a reader pins the front, bring the idle buffer
    // up to date and flip. Only two pinned generations (or rollback without an
    // idle buffer) require detaching a full copy of the current publication.
    fn prepare_edit(&mut self) {
        if Arc::get_mut(&mut self.front).is_some() {
            return;
        }
        if let Some(back) = &mut self.back
            && let Some(t) = Arc::get_mut(back)
        {
            self.changes.replay(&self.front, t);
            core::mem::swap(&mut self.front, back);
        } else {
            self.back = Some(self.front.clone());
            self.changes.clear();
        }
    }

    fn edit_sparse(&mut self) {
        self.prepare_edit();
        let t = Arc::make_mut(&mut self.front);
        let links = &mut self.links;
        let changes = &mut self.changes;
        // Descending order keeps every queued slot valid across swap removals.
        self.removed.sort_unstable();
        for slot in self.removed.drain(..).rev() {
            t.remove(links, slot, changes);
            links.leaf_proxy.swap_remove(slot);
            if let Some(id) = links.leaf_proxy.get(slot)
                && let Some(p) = &mut self.proxies[id.0 as usize]
            {
                p.leaf = slot;
            }
        }
        if self.topology_dirty {
            for &id in &self.pending {
                let Some(p) = &mut self.proxies[id.0 as usize] else {
                    continue;
                };
                if p.leaf != usize::MAX {
                    continue;
                }
                p.leaf = t.leaves.len();
                links.leaf_proxy.push(id);
                t.insert(
                    links,
                    Leaf {
                        leaf_id: p.leaf_id,
                        tie_key: p.tie_key,
                        filter: p.filter,
                        bounds: p.fat_aabb,
                    },
                    changes,
                );
            }
        }
        let dirty = &mut self.dirty_nodes;
        dirty.resize(t.nodes.len().div_ceil(64), 0);
        for &id in &self.pending {
            let Some(p) = self.proxies[id.0 as usize] else {
                continue;
            };
            if t.leaves[p.leaf].bounds == p.fat_aabb {
                continue;
            }
            t.leaves[p.leaf].bounds = p.fat_aabb;
            changes.leaf(p.leaf);
            let parent = links.leaf_parent[p.leaf];
            t.write_child(parent, IS_LEAF_BIT | p.leaf as u32, p.fat_aabb, p.filter);
            let mut i = parent.node as usize;
            loop {
                let bit = 1 << (i % 64);
                if dirty[i / 64] & bit != 0 {
                    break;
                }
                dirty[i / 64] |= bit;
                if i == 0 {
                    break;
                }
                i = links.node_parent[i].node as usize;
            }
        }
        if !t.nodes.is_empty() {
            t.refit_marked(links, dirty, 0, changes);
        }
        if let Some(back) = self.back.as_mut().and_then(Arc::get_mut) {
            changes.replay(&self.front, back);
        }
    }

    /// Publish arbitrary batches of edits. Only the first nonempty publication builds SAH.
    pub fn commit_sparse_updates(&mut self) {
        self.commit(1., true);
    }

    /// Publish edits, allowing a bulk build above the requested churn fraction or
    /// after extreme quality degradation, including mixed topology and bounds edits.
    pub fn commit_updates(&mut self, full_rebuild_fraction: f32) {
        self.commit(full_rebuild_fraction, false);
    }

    fn commit(&mut self, full_rebuild_fraction: f32, sparse: bool) {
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
                // Count existing leaves whose fat bounds moved before `edit_sparse`
                // assigns leaf slots to newly inserted proxies. Pure insertion streams
                // stay O(log N) incremental, while mixed topology + motion frames still
                // charge the quality watchdog instead of starving under continuous churn.
                let motion_edits = self
                    .pending
                    .iter()
                    .filter(|&&id| {
                        self.proxies[id.0 as usize].is_some_and(|p| p.leaf != usize::MAX)
                    })
                    .count();
                self.edit_sparse();
                if !sparse && motion_edits > 0 && self.active.len() >= 32 {
                    self.dirty_paths = self.dirty_paths.saturating_add(motion_edits);
                    if self.dirty_paths >= self.active.len().div_ceil(2) {
                        self.dirty_paths = 0;
                        let cost = tree_cost(&self.front);
                        let baseline = if self.quality_leaves < 32 {
                            0.
                        } else {
                            self.quality_cost
                                * (self.active.len() as f64 / self.quality_leaves as f64)
                        };
                        if cost > baseline * 4. {
                            self.rebuild();
                        }
                    }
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

fn tree_cost(tree: &Tree) -> f64 {
    let mut cost = 0.;
    for node in tree.nodes() {
        for (slot, &child) in node.child_id.iter().enumerate() {
            if child != EMPTY_SLOT && child & IS_LEAF_BIT == 0 {
                let b = bounds(node, slot);
                if b.intersects(b) {
                    cost += surface_cost(b);
                }
            }
        }
    }
    cost
}

fn reserve_growth<T>(v: &mut Vec<T>, count: usize) {
    if v.capacity() < count {
        v.reserve_exact(count - v.len());
    }
}
// A reader can hold the idle buffer for many frames. Record each slot once, even
// when a swap removal and a subsequent split reuse it in the same publication.
#[derive(Clone, Debug, Default)]
struct Changes {
    full: bool,
    marks: Vec<u8>,
    nodes: Vec<usize>,
    leaves: Vec<usize>,
}
impl Changes {
    fn mark(&mut self, i: usize, bit: u8) -> bool {
        if self.marks.len() <= i {
            self.marks.resize(i + 1, 0);
        }
        let fresh = self.marks[i] & bit == 0;
        self.marks[i] |= bit;
        fresh
    }
    fn node(&mut self, i: usize) {
        if self.mark(i, 1) {
            self.nodes.push(i);
        }
    }
    fn leaf(&mut self, i: usize) {
        if self.mark(i, 2) {
            self.leaves.push(i);
        }
    }
    fn clear(&mut self) {
        self.full = false;
        for i in self.nodes.drain(..).chain(self.leaves.drain(..)) {
            self.marks[i] = 0;
        }
    }
    fn replay(&mut self, src: &Tree, dst: &mut Tree) {
        dst.mark_dynamic();
        dst.resize_nodes(src.node_count());
        if self.full {
            for i in 0..src.node_count() {
                dst.copy_node(src, i);
            }
            dst.leaves.clone_from(&src.leaves);
        } else {
            for &i in &self.nodes {
                if i < dst.nodes.len() {
                    dst.copy_node(src, i);
                }
            }
            dst.leaves.truncate(src.leaf_count());
            dst.leaves
                .extend_from_slice(&src.leaves()[dst.leaves.len()..]);
            for &i in &self.leaves {
                if i < dst.leaves.len() {
                    dst.leaves[i] = src.leaves[i];
                }
            }
        }
        dst.set_root(src.root_bounds(), src.root_filter());
        self.clear();
    }
}

impl Parent {
    fn new(node: usize, slot: usize) -> Self {
        Self {
            node: node as u32,
            slot: slot as u8,
        }
    }
}

impl Topology {
    fn link(&mut self, child: u32, parent: Parent) {
        let i = (child & CHILD_INDEX_MASK) as usize;
        if child & IS_LEAF_BIT != 0 {
            self.leaf_parent[i] = parent;
        } else {
            self.node_parent[i] = parent;
        }
    }
    fn child_room(&self, child: u32) -> u8 {
        if child & IS_LEAF_BIT != 0 {
            1
        } else {
            self.room[(child & CHILD_INDEX_MASK) as usize]
        }
    }
    // Minimum number of internal levels (including this node) to accommodate one
    // more leaf. An occupied leaf lane can always split into a two-leaf node.
    fn refresh_room(&mut self, i: usize, node: &Node) {
        let mut below = u8::MAX;
        for &c in &node.child_id {
            if c == EMPTY_SLOT {
                below = 0;
                break;
            }
            below = below.min(self.child_room(c));
        }
        self.room[i] = 1 + below;
    }
}

impl Tree {
    #[inline(always)]
    fn write_child(&mut self, parent: Parent, child: u32, area: Area, filter: CollisionFilter) {
        self.write_slot(
            parent.node as usize,
            parent.slot as usize,
            child,
            area,
            filter,
        );
    }

    fn aggregate(&self, i: usize) -> (Area, CollisionFilter) {
        let n = &self.nodes[i];
        let mut area = Area::EMPTY;
        let mut filter = CollisionFilter::NONE;
        for (slot, &child) in n.child_id.iter().enumerate() {
            if child != EMPTY_SLOT {
                area = area.union(bounds(n, slot));
                filter.memberships |= n.memberships[slot];
                filter.filters |= self.mask(i, slot);
            }
        }
        (area, filter)
    }

    fn refresh(&mut self, links: &Topology, i: usize, changes: &mut Changes) {
        changes.node(i);
        let (area, filter) = self.aggregate(i);
        if i == 0 {
            self.set_root(area, filter);
        } else {
            self.write_child(links.node_parent[i], i as u32, area, filter);
        }
    }

    fn refit_path(&mut self, links: &mut Topology, mut i: usize, changes: &mut Changes) {
        loop {
            links.refresh_room(i, &self.nodes[i]);
            self.refresh(links, i, changes);
            if i == 0 {
                break;
            }
            i = links.node_parent[i].node as usize;
        }
    }

    // Dense indices cease to be topological after recycling. Visit only marked
    // branches in postorder, updating a shared ancestor once per batch.
    fn refit_marked(
        &mut self,
        links: &Topology,
        dirty: &mut [u64],
        i: usize,
        changes: &mut Changes,
    ) {
        let bit = 1 << (i % 64);
        if dirty[i / 64] & bit == 0 {
            return;
        }
        dirty[i / 64] &= !bit;
        for child in self.nodes[i].child_id {
            if child & IS_LEAF_BIT == 0 {
                self.refit_marked(links, dirty, (child & CHILD_INDEX_MASK) as usize, changes);
            }
        }
        self.refresh(links, i, changes);
    }

    fn push_node(&mut self, links: &mut Topology, parent: Parent) -> usize {
        let i = self.nodes.len();
        self.resize_nodes(i + 1);
        links.node_parent.push(parent);
        links.room.push(1);
        i
    }

    fn insert(&mut self, links: &mut Topology, leaf: Leaf, changes: &mut Changes) {
        if self.nodes.is_empty() {
            self.push_node(links, Parent::default());
        }
        // A full prefix of d levels requires >= 4^d leaves, so the root always
        // has an admissible path, even after skewed SAH builds or mass deletions.
        // At the 28-bit leaf limit this caps new paths at 16 levels (stack <= 49).
        let mut levels = insertion_levels(self.leaves.len());
        let mut i = 0;
        let parent = loop {
            debug_assert!(links.room[i] <= levels);
            let node = &self.nodes[i];
            if let Some(k) = node.child_id.iter().position(|&c| c == EMPTY_SLOT) {
                break Parent::new(i, k);
            }
            // f64 differences cover the full f32 domain. Strict improvement in
            // ascending lane order makes equal deltas independent of SIMD width.
            let mut best = f64::INFINITY;
            let mut slot = 0;
            for (k, &c) in node.child_id.iter().enumerate() {
                if links.child_room(c) >= levels {
                    continue;
                }
                let area = bounds(node, k);
                let delta = surface_cost(area.union(leaf.bounds)) - surface_cost(area);
                if delta < best {
                    best = delta;
                    slot = k;
                }
            }
            let child = node.child_id[slot];
            let index = (child & CHILD_INDEX_MASK) as usize;
            if child & IS_LEAF_BIT != 0 {
                let old = self.leaves[index];
                i = self.push_node(links, Parent::new(i, slot));
                let first = Parent::new(i, 0);
                self.write_child(first, child, old.bounds, old.filter);
                links.leaf_parent[index] = first;
                break Parent::new(i, 1);
            }
            levels -= 1;
            i = index;
        };
        let slot = self.leaves.len();
        self.leaves.push(leaf);
        links.leaf_parent.push(parent);
        changes.leaf(slot);
        self.write_child(parent, IS_LEAF_BIT | slot as u32, leaf.bounds, leaf.filter);
        self.refit_path(links, i, changes);
    }

    // Recycle a detached node immediately by moving the last node into its slot.
    // The moved node can itself be an ancestor of the deleted one.
    fn recycle(&mut self, links: &mut Topology, i: usize, changes: &mut Changes) {
        self.swap_remove_node(i);
        links.node_parent.swap_remove(i);
        links.room.swap_remove(i);
        if i == self.nodes.len() {
            return;
        }
        let parent = links.node_parent[i];
        let p = parent.node as usize;
        let tag = &mut self.nodes[p].child_id[parent.slot as usize];
        *tag = (*tag & !CHILD_INDEX_MASK) | i as u32;
        changes.node(p);
        changes.node(i);
        for (k, &child) in self.nodes[i].child_id.iter().enumerate() {
            if child != EMPTY_SLOT {
                links.link(child, Parent::new(i, k));
            }
        }
    }

    fn remove(&mut self, links: &mut Topology, slot: usize, changes: &mut Changes) {
        let parent = links.leaf_parent.swap_remove(slot);
        self.leaves.swap_remove(slot);
        if let Some(&moved) = links.leaf_parent.get(slot) {
            let leaf = self.leaves[slot];
            self.write_child(moved, IS_LEAF_BIT | slot as u32, leaf.bounds, leaf.filter);
            changes.node(moved.node as usize);
            changes.leaf(slot);
        }
        let i = parent.node as usize;
        self.write_child(parent, EMPTY_SLOT, Area::EMPTY, CollisionFilter::NONE);
        if self.leaves.is_empty() {
            self.recycle(links, 0, changes);
            self.set_root(Area::EMPTY, CollisionFilter::NONE);
            return;
        }
        let mut live = self.nodes[i]
            .child_id
            .iter()
            .enumerate()
            .filter(|&(_, &c)| c != EMPTY_SLOT);
        if let Some((k, &child)) = live.next()
            && live.next().is_none()
        {
            if i != 0 {
                let up = links.node_parent[i];
                let filter = CollisionFilter::new(self.nodes[i].memberships[k], self.mask(i, k));
                self.write_child(up, child, bounds(&self.nodes[i], k), filter);
                links.link(child, up);
                self.refit_path(links, up.node as usize, changes);
                self.recycle(links, i, changes);
                return;
            }
            if child & IS_LEAF_BIT == 0 {
                let j = (child & CHILD_INDEX_MASK) as usize;
                for k in 0..4 {
                    let node = &self.nodes[j];
                    let c = node.child_id[k];
                    let filter = CollisionFilter::new(node.memberships[k], self.mask(j, k));
                    let lane = Parent::new(0, k);
                    self.write_child(lane, c, bounds(node, k), filter);
                    if c != EMPTY_SLOT {
                        links.link(c, lane);
                    }
                }
                self.recycle(links, j, changes);
            }
        }
        self.refit_path(links, i, changes);
    }
}

#[cfg(test)]
mod incremental_tests {
    include!("dynamic_invariant_tests.rs");
    use super::*;

    #[test]
    fn incremental_depth_budget_keeps_every_coincident_leaf_queryable() {
        let mut manager = Manager::new(0.0);
        manager.reserve(513).unwrap();
        let bounds = Area::new(Vector::ZERO, Vector::ONE);
        for id in 0..513 {
            manager
                .insert_proxy(
                    bounds,
                    Vector::ZERO,
                    CollisionFilter::ALL,
                    id,
                    u64::from(id),
                )
                .unwrap();
            manager.commit_sparse_updates();
        }
        validate(&manager);
        let mut seen = [false; 513];
        manager.committed().query_aabb_with(
            bounds,
            CollisionFilter::ALL,
            SimdMode::Scalar4,
            |id| {
                assert!(!core::mem::replace(&mut seen[id as usize], true));
            },
        );
        assert!(seen.into_iter().all(|hit| hit));
    }

    #[test]
    fn rebuild_reuses_both_buffers_and_replays_after_a_pinned_generation() {
        let mut manager = Manager::new(0.0);
        manager.reserve(64).unwrap();
        for id in 0..64 {
            let point = Vector::splat(id as f32);
            manager
                .insert_proxy(
                    Area::new(point, point),
                    Vector::ZERO,
                    CollisionFilter::ALL,
                    id,
                    id as u64,
                )
                .unwrap();
        }
        manager.commit_updates(0.0);
        let buffers = |tree: &Tree| (tree.nodes.as_ptr(), tree.leaves.as_ptr());
        let front = buffers(manager.committed());
        let back = buffers(manager.back.as_ref().unwrap());
        let held = manager.snapshot();
        let id = manager.active_proxy(0).unwrap();
        let update = |m: &mut Manager, x| {
            let p = Vector::splat(x);
            assert!(
                m.try_update_proxy(id, Area::new(p, p), Vector::ZERO)
                    .unwrap()
            );
        };
        update(&mut manager, -10.0);
        manager.rebuild();
        assert_eq!(buffers(manager.committed()), back);
        assert_eq!(held.root_bounds().min, Vector::ZERO);
        drop(held);
        let newer = manager.snapshot();
        update(&mut manager, -20.0);
        manager.commit_sparse_updates();
        assert_eq!(buffers(manager.committed()), front);
        assert_eq!(newer.root_bounds().min, Vector::splat(-10.0));
        assert_eq!(manager.committed().root_bounds().min, Vector::splat(-20.0));
        validate(&manager);
        drop(newer);
        manager.rebuild();
        assert_eq!(buffers(manager.committed()), back);
        assert_eq!(
            manager.committed().nodes(),
            manager.back.as_ref().unwrap().nodes()
        );
    }

    fn validate(tree: &Manager) {
        tree.validate_invariants().unwrap();
        let t = tree.committed();
        if t.node_count() > 0 {
            let mut stack = alloc::vec![(0usize, 1usize)];
            while let Some((i, depth)) = stack.pop() {
                assert!(depth <= 8); // At most 4096 leaves grown from a single root.
                for &child in &t.nodes()[i].child_id {
                    if child != EMPTY_SLOT && child & IS_LEAF_BIT == 0 {
                        stack.push(((child & CHILD_INDEX_MASK) as usize, depth + 1));
                    }
                }
            }
        }
    }

    #[test]
    fn topology_edits_charge_quality_budget() {
        let mut tree = Manager::default();
        let mut ids = Vec::new();
        for i in 0..32 {
            let p = Vector::X * (i as f32 * 2.);
            ids.push(
                tree.insert_proxy(
                    Area::new(p, p + Vector::ONE),
                    Vector::ZERO,
                    CollisionFilter::ALL,
                    i,
                    i.into(),
                )
                .unwrap(),
            );
        }
        tree.commit_updates(1.);
        assert_eq!(tree.rebuild_count(), 1);
        assert_eq!(tree.dirty_paths, 0);

        // Mixed topology + motion frame: inserting a new proxy alongside a moving existing
        // proxy must still charge `dirty_paths` (never starved by `topology_dirty`).
        tree.insert_proxy(
            Area::new(Vector::ZERO, Vector::ONE),
            Vector::ZERO,
            CollisionFilter::ALL,
            32,
            32,
        )
        .unwrap();
        let far = Vector::X * 500.;
        assert!(
            tree.try_update_proxy(ids[0], Area::new(far, far + Vector::ONE), Vector::ZERO)
                .unwrap()
        );
        tree.commit_updates(1.);
        assert_eq!(tree.dirty_paths, 1);

        // Continuing to spawn/remove 1 proxy per tick while scrambling existing proxies
        // must still reach the quality threshold and trigger a full SAH rebalance.
        for step in 0..32u32 {
            let temp = tree
                .insert_proxy(
                    Area::new(Vector::ZERO, Vector::ONE),
                    Vector::ZERO,
                    CollisionFilter::ALL,
                    100 + step,
                    u64::from(100 + step),
                )
                .unwrap();
            let sign = if step % 2 == 0 { 1. } else { -1. };
            let target = Vector::X * (sign * (1000. + step as f32 * 50.));
            tree.try_update_proxy(
                ids[(step as usize) % ids.len()],
                Area::new(target, target + Vector::ONE),
                Vector::ZERO,
            )
            .unwrap();
            tree.commit_updates(1.);
            assert!(tree.remove_proxy(temp));
        }
        assert!(
            tree.rebuild_count() > 1,
            "mixed spawn/despawn + motion frames must still trigger SAH rebalance"
        );
    }
    #[test]
    fn contained_update_rejects_invalid_bounds_without_mutation() {
        let mut tree = Manager::default();
        let original = Area::new(Vector::ZERO, Vector::ONE);
        let id = tree
            .insert_proxy(original, Vector::ZERO, CollisionFilter::ALL, 0, 0)
            .unwrap();
        for bad in [
            Area::new(Vector::ONE, Vector::ZERO),
            Area::new(Vector::ZERO, Vector::splat(f32::NAN)),
            Area::new(Vector::splat(f32::INFINITY), Vector::ONE),
        ] {
            assert!(!tree.try_update_proxy_tight_contained(id, bad));
            assert_eq!(tree.proxy(id).unwrap().tight_aabb, original);
        }
    }

    #[test]
    fn ordered_insertions_touch_one_path_and_recycled_links_remain_reachable() {
        let mut tree = Manager::default();
        tree.reserve(4096).unwrap();
        for i in 0..4096 {
            let p = Vector::X * i as f32;
            let old = tree.snapshot();
            tree.insert_proxy(
                Area::new(p, p + Vector::ONE),
                Vector::ZERO,
                CollisionFilter::ALL,
                i,
                i.into(),
            )
            .unwrap();
            tree.commit_updates(1.);
            if i > 0 {
                assert_eq!(tree.changes.leaves, [i as usize]);
                assert!((1..=8).contains(&tree.changes.nodes.len()));
                assert_eq!(tree.rebuild_count(), 1);
            }
            drop(old);
        }
        validate(&tree);
        for remaining in (1..4096).rev() {
            let id = tree
                .active_proxy((remaining * 79) % (remaining + 1))
                .unwrap();
            assert!(tree.remove_leaf(id));
            tree.commit_sparse_updates();
            if remaining.is_power_of_two() {
                validate(&tree);
            }
        }
        assert_eq!(tree.rebuild_count(), 1);
    }

    #[test]
    fn interleaved_static_insertions_self_heal_via_geometric_sah_rebuilds() {
        let mut streamed = Manager::default();
        let mut bulk = Vec::with_capacity(1024);
        for i in 0..1024u32 {
            let x = (i % 32) as f32 * 4.0;
            let y = (i / 32) as f32 * 4.0;
            let p = Vector::X * x + Vector::Y * y;
            let bounds = Area::new(p, p + Vector::ONE);
            let leaf = Leaf {
                bounds,
                filter: CollisionFilter::ALL,
                leaf_id: i,
                tie_key: i.into(),
            };
            bulk.push(leaf);
            streamed.insert_leaf(leaf).unwrap();
            streamed.commit_updates(0.25);
        }
        validate(&streamed);
        let optimal = Tree::build_sah(bulk);
        let streamed_cost = tree_cost(streamed.committed());
        let optimal_cost = tree_cost(&optimal);
        assert!(
            streamed.rebuild_count() >= 4 && streamed.rebuild_count() <= 16,
            "expected O(log N) geometric SAH rebuilds, got {}",
            streamed.rebuild_count()
        );
        assert!(
            streamed_cost <= optimal_cost * 1.5,
            "streamed tree cost {streamed_cost:.2} degraded vs bulk SAH {optimal_cost:.2}"
        );
    }

    #[test]
    fn set_margin_refattens_active_proxies_on_change_only() {
        let mut tree = Manager::new(0.04);
        assert_eq!(tree.margin(), 0.04);
        let tight = Area::new(Vector::ZERO, Vector::ONE);
        let id = tree
            .insert_proxy(tight, Vector::ZERO, CollisionFilter::ALL, 0, 0)
            .unwrap();
        tree.commit_updates(1.0);
        assert!(!tree.has_pending());

        // Same value is a no-op.
        tree.set_margin(0.04);
        assert!(!tree.has_pending());

        // Growing margin refattens and queues update.
        tree.set_margin(0.2);
        assert_eq!(tree.margin(), 0.2);
        assert!(tree.has_pending());
        assert_eq!(tree.proxy(id).unwrap().fat_aabb, fatten(tight, Vector::ZERO, 0.2));
        tree.commit_updates(1.0);

        // Shrinking or invalid margin sanitizes and refattens cleanly.
        tree.set_margin(-1.0);
        assert_eq!(tree.margin(), 0.0);
        assert_eq!(tree.proxy(id).unwrap().fat_aabb, tight);
        tree.commit_updates(1.0);
        validate(&tree);
    }
}
