#[derive(Clone, Debug, Default)]
struct Build {
    scratch: Scratch,
    input: Vec<Leaf>,
}

impl Manager {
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
        let cap = growth_capacity(count);
        reserve_growth(&mut self.proxies, cap);
        reserve_growth(&mut self.active, cap);
        reserve_growth(&mut self.pending, cap);
        reserve_growth(&mut self.moved, cap);
        reserve_growth(&mut self.moved_leaves, cap);
        reserve_growth(&mut links.leaf_proxy, cap);
        reserve_growth(&mut links.leaf_parent, cap);
        reserve_growth(&mut links.node_parent, growth_capacity(n));
        reserve_growth(&mut links.room, growth_capacity(n));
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
        let (q1, raw, q3) = tree_metrics(&self.front);
        self.quality_cost = q1;
        self.quality_raw = raw;
        self.quality_peak = q3;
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

    fn edit_sparse(&mut self, tick: Option<u64>) -> usize {
        let mut edits = self.removed.len();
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
                edits += 1;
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
            edits += 1;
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
        if let Some(tick) = tick {
            t.optimize_siblings(links, changes, tick, optimize_budget(t.leaf_count(), edits));
        }
        if let Some(back) = self.back.as_mut().and_then(Arc::get_mut) {
            changes.replay(&self.front, back);
        }
        edits
    }
}

fn growth_capacity(count: usize) -> usize {
    count + count.div_ceil(8)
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
