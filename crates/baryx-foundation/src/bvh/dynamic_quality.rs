// Every non-root internal node appears exactly once in a parent lane.
// A point (or a line in 3D) has zero cost at every level.
// Returns `(q1, raw, q3)`:
// - `q1 = sum(S_i / S_root)` catches global in-place scrambling while staying
//   invariant to uniform expansion.
// - `raw = sum(S_i)` paired with `q3 = sum((S_i / S_root)^3)` catches subset/outlier
//   scrambling that stretches internal ancestors to `~S_root` (both `raw` and `q3`
//   spike), while remaining completely invariant to uniform radial expansion
//   (where `q1` and `q3` stay unchanged) and avoiding false triggers on moderate
//   in-place churn (where `raw` stays below 4x).
fn tree_metrics(tree: &Tree) -> (f64, f64, f64) {
    if tree.node_count() < 2 {
        return (0.0, 0.0, 0.0);
    }
    let root = surface_cost(tree.root_bounds());
    if root <= 0.0 {
        return (0.0, 0.0, 0.0);
    }
    let mut sum = 0.0;
    let mut cube = 0.0;
    for node in tree.nodes() {
        for (slot, &child) in node.child_id.iter().enumerate() {
            if child & IS_LEAF_BIT == 0 {
                let s = surface_cost(bounds(node, slot));
                sum += s;
                let r = s / root;
                cube += r * r * r;
            }
        }
    }
    (sum / root, sum, cube)
}

#[cfg(test)]
fn tree_cost(tree: &Tree) -> f64 {
    tree_metrics(tree).0
}

impl Manager {
    fn needs_quality_rebuild(&mut self, edits: usize) -> bool {
        let count = self.active.len();
        if count < 32 {
            return false;
        }
        self.dirty_paths = self.dirty_paths.saturating_add(edits);
        if self.dirty_paths < count.div_ceil(2) {
            return false;
        }
        self.dirty_paths = 0;
        let (q1, raw, q3) = tree_metrics(&self.front);
        if self.quality_leaves < 32 {
            return q1 > 0.0;
        }
        let scale = count as f64 / self.quality_leaves as f64;
        let baseline = self.quality_cost * scale;
        let raw_baseline = self.quality_raw * scale;
        let peak_baseline = crate::math::max_f64(self.quality_peak, 1.0);
        q1 > baseline * 4.0 || (raw > raw_baseline * 4.0 && q3 > peak_baseline * 2.0)
    }
}

fn optimize_budget(count: usize, edits: usize) -> usize {
    if edits == 0 {
        0
    } else if edits < count.div_ceil(64) {
        2
    } else if edits < count.div_ceil(4) {
        8
    } else {
        32
    }
}

#[derive(Clone, Copy)]
struct Slot {
    parent: Parent,
    child: u32,
    area: Area,
    filter: CollisionFilter,
}

// The low m bits describe the original grouping. When the group sizes match,
// the upper half of masks are complements of earlier partitions.
fn best_partition(slots: &[Slot], m: usize, mut cost: f64) -> Option<usize> {
    if m == 0 || m >= slots.len() {
        return None;
    }
    let original = (1usize << m) - 1;
    let bits = slots.len() - usize::from(slots.len() == 2 * m);
    let mut best = None;
    for mask in original + 1..1usize << bits {
        if mask.count_ones() as usize != m {
            continue;
        }
        let mut groups = [Area::EMPTY; 2];
        for (i, slot) in slots.iter().enumerate() {
            let group = &mut groups[(mask >> i) & 1];
            *group = group.union(slot.area);
        }
        let candidate = surface_cost(groups[1]) + surface_cost(groups[0]);
        if candidate < cost {
            cost = candidate;
            best = Some(mask);
        }
    }
    best
}

impl Tree {
    fn optimize_siblings(
        &mut self,
        links: &mut Topology,
        changes: &mut Changes,
        tick: u64,
        budget: usize,
    ) {
        let count = self.node_count() as u64;
        if budget == 0 || count < 3 {
            return;
        }
        self.probe(links, changes, 0, tick);
        if budget <= 1 {
            return;
        }
        // Space probes across the node array. Each sweep advances the pair
        // phase without persisting a cursor in snapshots or rollback state.
        let stride = count.div_ceil((budget - 1) as u64);
        for j in 0..budget - 1 {
            let q = tick.wrapping_add(j as u64 * stride);
            self.probe(links, changes, (q % count) as usize, q / count);
        }
    }

    fn probe(&mut self, links: &mut Topology, changes: &mut Changes, p: usize, phase: u64) {
        let mut lanes = [0; 4];
        let mut len = 0;
        for (lane, child) in self.nodes[p].child_id.into_iter().enumerate() {
            if child & IS_LEAF_BIT == 0 {
                lanes[len] = lane;
                len += 1;
            }
        }
        if len < 2 {
            return;
        }
        // Lexicographic order over pairs of internal lanes, even with gaps.
        let pairs = len * (len - 1) / 2;
        let mut pair = (phase % pairs as u64) as usize;
        let mut i = 0;
        while pair >= len - i - 1 {
            pair -= len - i - 1;
            i += 1;
        }
        let lanes = [lanes[i], lanes[i + 1 + pair]];
        let parent = &self.nodes[p];
        let [a, b] = lanes.map(|k| (parent.child_id[k] & CHILD_INDEX_MASK) as usize);
        let cost = surface_cost(bounds(parent, lanes[0])) + surface_cost(bounds(parent, lanes[1]));
        let mut slots = [Slot {
            parent: Parent::default(),
            child: EMPTY_SLOT,
            area: Area::EMPTY,
            filter: CollisionFilter::NONE,
        }; 8];
        let mut total = 0;
        let mut m = 0;
        for node in [a, b] {
            let n = &self.nodes[node];
            for (k, &child) in n.child_id.iter().enumerate() {
                if child != EMPTY_SLOT {
                    slots[total] = Slot {
                        parent: Parent::new(node, k),
                        child,
                        area: bounds(n, k),
                        filter: CollisionFilter::new(n.memberships[k], self.mask(node, k)),
                    };
                    total += 1;
                }
            }
            if node == a {
                m = total;
            }
        }
        let slots = &slots[..total];
        let Some(mask) = best_partition(slots, m, cost) else {
            return;
        };
        #[cfg(debug_assertions)]
        let before = self.aggregate(p);
        // Reuse the occupied lanes in order, leaving all holes untouched.
        let mut next = [m, 0];
        for (i, slot) in slots.iter().enumerate() {
            let dest = &mut next[(mask >> i) & 1];
            if *dest != i {
                let parent = slots[*dest].parent;
                self.write_child(parent, slot.child, slot.area, slot.filter);
                links.link(slot.child, parent);
            }
            *dest += 1;
        }
        for node in [a, b] {
            links.refresh_room(node, &self.nodes[node]);
            self.refresh(links, node, changes);
        }
        changes.node(p);
        // Counts and the combined descendants are invariant. Nothing above P changes.
        debug_assert_eq!(links.room[p], links.room_for(&self.nodes[p]));
        #[cfg(debug_assertions)]
        debug_assert_eq!(self.aggregate(p), before);
    }
}
