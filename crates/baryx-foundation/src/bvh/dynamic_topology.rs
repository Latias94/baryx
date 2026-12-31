// Two spare levels for spatial locality beyond ceil(log4(N + 1)).
const fn insertion_levels(leaves: usize) -> u8 {
    (usize::BITS - leaves.leading_zeros()).div_ceil(2) as u8 + 2
}

// At most three pending siblings per level, plus the next node, must fit inline.
const _: () = assert!(
    3 * (insertion_levels((CHILD_INDEX_MASK / 2) as usize) as usize) < super::TRAVERSAL_STACK_CAP
);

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
    fn room_for(&self, node: &Node) -> u8 {
        let mut below = u8::MAX;
        for &c in &node.child_id {
            if c == EMPTY_SLOT {
                below = 0;
                break;
            }
            below = below.min(self.child_room(c));
        }
        1 + below
    }

    fn refresh_room(&mut self, i: usize, node: &Node) {
        self.room[i] = self.room_for(node);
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
