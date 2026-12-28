//! Flat POD persistent `IslandGraph` for deterministic island sleeping/waking (ADR-0007).
//!
//! Uses flat records with zero nested heap pointers so Two-Tier CoW rollback snapshots copy
//! the entire island topology in-place with zero steady-state allocations.

use alloc::vec::Vec;
use baryx_foundation::error::PhysicsError;

use crate::solver_sets::NULL_INDEX;
use crate::{check_dense_len, dense_len, reserve_to};

/// Persistent island metadata record.
#[derive(Copy, Clone, Debug, Default, Eq, PartialEq)]
pub struct IslandRecord {
    /// Deterministic canonical island identifier (smallest member body slot index).
    pub root_body: u32,
    /// Number of dynamic bodies in this island.
    pub body_count: u32,
    /// Whether this island is currently awake.
    pub awake: bool,
    /// Minimum rest timer (seconds) accumulated across all member bodies (stored as `f32::to_bits`
    /// or directly updated by solver).
    pub min_sleep_time_bits: u32,
}

/// Reusable scratch & persistent workspace for deterministic connected-component island detection
/// and sleep/wake evaluation without steady-state allocations.
#[derive(Clone, Debug, Default)]
pub struct IslandTracker {
    /// Union-find parent array indexed by body slot.
    parent: Vec<u32>,
    /// Union-find membership flag per body slot (`true` for live dynamic bodies).
    is_dynamic: Vec<bool>,
    /// Per-body island root after canonical compression.
    body_island_root: Vec<u32>,
    /// Per-root island sleep status scratch (true if every body in island qualifies to sleep).
    root_can_sleep: Vec<bool>,
    /// Per-root wake propagation flag (true if any body in island is awake).
    root_has_awake: Vec<bool>,
    /// Per-root body count scratch.
    root_counts: Vec<u32>,
    /// Canonical list of active islands sorted by `root_body`.
    islands: Vec<IslandRecord>,
}

impl IslandTracker {
    /// Creates an empty island tracker.
    pub fn new() -> Self {
        Self::default()
    }

    /// Starts a frame, preserving the previous frame if the requested capacity is unavailable.
    pub fn try_begin_frame(&mut self, body_capacity: usize) -> Result<(), PhysicsError> {
        check_dense_len(body_capacity)?;
        reserve_to(&mut self.parent, body_capacity)?;
        reserve_to(&mut self.is_dynamic, body_capacity)?;
        reserve_to(&mut self.body_island_root, body_capacity)?;
        reserve_to(&mut self.root_can_sleep, body_capacity)?;
        reserve_to(&mut self.root_has_awake, body_capacity)?;
        reserve_to(&mut self.root_counts, body_capacity)?;
        self.parent.clear();
        for i in 0..body_capacity {
            self.parent.push(i as u32);
        }
        self.is_dynamic.clear();
        self.is_dynamic.resize(body_capacity, false);
        self.body_island_root.clear();
        self.body_island_root.resize(body_capacity, NULL_INDEX);
        self.root_can_sleep.clear();
        self.root_can_sleep.resize(body_capacity, true);
        self.root_has_awake.clear();
        self.root_has_awake.resize(body_capacity, false);
        self.root_counts.clear();
        self.root_counts.resize(body_capacity, 0);
        self.islands.clear();
        Ok(())
    }

    /// Registers a dynamic body or reports a slot outside the current frame.
    pub fn try_register_dynamic(
        &mut self,
        body_slot: u32,
        awake: bool,
        can_sleep_now: bool,
    ) -> Result<(), PhysicsError> {
        let idx = body_slot as usize;
        *self
            .is_dynamic
            .get_mut(idx)
            .ok_or(PhysicsError::InvalidHandle)? = true;
        self.root_has_awake[idx] = awake;
        self.root_can_sleep[idx] = can_sleep_now;
        Ok(())
    }

    /// Deterministically unions two live dynamic bodies, always choosing the smaller slot index
    /// as root. Safely ignores out-of-bounds or non-dynamic slots.
    #[inline]
    pub fn union_dynamic(&mut self, a: u32, b: u32) {
        let ia = a as usize;
        let ib = b as usize;
        if ia >= self.is_dynamic.len()
            || ib >= self.is_dynamic.len()
            || !self.is_dynamic[ia]
            || !self.is_dynamic[ib]
        {
            return;
        }
        let ra = self.find(a);
        let rb = self.find(b);
        if ra == rb {
            return;
        }
        let (root, child) = if ra < rb { (ra, rb) } else { (rb, ra) };
        self.parent[child as usize] = root;
    }

    #[inline]
    fn find(&mut self, mut x: u32) -> u32 {
        while self.parent[x as usize] != x {
            let p = self.parent[x as usize];
            let gp = self.parent[p as usize];
            self.parent[x as usize] = gp;
            x = gp;
        }
        x
    }

    /// Finalizes connected components, propagating wake signals across newly merged islands and
    /// determining which islands may sleep atomically.
    pub fn finalize(&mut self, enable_sleeping: bool) {
        let n = self.parent.len();
        self.islands.clear();
        self.root_counts.fill(0);
        // Reset aggregate flags on roots before folding every dynamic member.
        for i in 0..n {
            if self.is_dynamic[i] {
                let root = self.find(i as u32) as usize;
                self.body_island_root[i] = root as u32;
                if root != i {
                    self.root_has_awake[root] |= self.root_has_awake[i];
                    self.root_can_sleep[root] &= self.root_can_sleep[i];
                }
                self.root_counts[root] += 1;
            }
        }

        for root in 0..n {
            if self.is_dynamic[root] && self.parent[root] == (root as u32) {
                let will_sleep = enable_sleeping && self.root_can_sleep[root];
                let awake = if will_sleep {
                    false
                } else {
                    self.root_has_awake[root]
                };
                self.root_has_awake[root] = awake;
                self.islands.push(IslandRecord {
                    root_body: root as u32,
                    body_count: self.root_counts[root],
                    awake,
                    min_sleep_time_bits: 0,
                });
            }
        }
    }

    /// Returns the canonical island root (`NULL_INDEX` for non-dynamic bodies).
    #[inline(always)]
    pub fn island_root(&self, body_slot: u32) -> u32 {
        self.body_island_root
            .get(body_slot as usize)
            .copied()
            .unwrap_or(NULL_INDEX)
    }

    /// Returns `true` if `body_slot`'s island is awake after [`Self::finalize`].
    #[inline(always)]
    pub fn is_island_awake(&self, body_slot: u32) -> bool {
        let root = self.island_root(body_slot);
        root != NULL_INDEX && self.root_has_awake[root as usize]
    }

    /// Canonical sorted slice of finalized islands.
    #[inline(always)]
    pub fn islands(&self) -> &[IslandRecord] {
        &self.islands
    }

    /// Copies tracker buffers in-place into `dst` without steady-state heap allocations.
    pub fn copy_into(&self, dst: &mut Self) {
        dst.parent.clear();
        dst.parent.extend_from_slice(&self.parent);
        dst.is_dynamic.clear();
        dst.is_dynamic.extend_from_slice(&self.is_dynamic);
        dst.body_island_root.clear();
        dst.body_island_root
            .extend_from_slice(&self.body_island_root);
        dst.root_can_sleep.clear();
        dst.root_can_sleep.extend_from_slice(&self.root_can_sleep);
        dst.root_has_awake.clear();
        dst.root_has_awake.extend_from_slice(&self.root_has_awake);
        dst.root_counts.clear();
        dst.root_counts.extend_from_slice(&self.root_counts);
        dst.islands.clear();
        dst.islands.extend_from_slice(&self.islands);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn oversized_island_inputs_preserve_frame_and_free_list() {
        let mut tracker = IslandTracker::new();
        tracker.try_begin_frame(1).unwrap();
        tracker.try_register_dynamic(0, true, false).unwrap();
        assert_eq!(
            tracker.try_register_dynamic(1, true, true),
            Err(PhysicsError::InvalidHandle)
        );
        assert_eq!(
            tracker.try_begin_frame(usize::MAX),
            Err(PhysicsError::CapacityExceeded)
        );
        tracker.finalize(true);
        assert!(tracker.is_island_awake(0));
        let mut graph = PersistentIslandGraph::new();
        graph.try_add_body(0, true).unwrap();
        graph.remove_body(0);
        assert_eq!(
            graph.try_add_body(0x2000_0000, true),
            Err(PhysicsError::CapacityExceeded)
        );
        assert_eq!(
            graph.try_add_body(u32::MAX - 1, true),
            Err(PhysicsError::CapacityExceeded)
        );
        assert_eq!(graph.bodies.len(), 1);
        assert_eq!(graph.free_head, Some(0));
        assert_eq!(graph.try_add_body(1, true), Ok(0));
    }

    #[test]
    fn rollback_preserves_retired_chains_when_union_root_differs_from_canonical_id() {
        let mut graph = PersistentIslandGraph::new();
        for (id, body) in [9, 7, 4, 12, 3, 8, 1].into_iter().enumerate() {
            assert_eq!(graph.try_add_body(body, false), Ok(id as u32));
        }
        assert_eq!(graph.link_bodies(7, 9), Some(0));
        assert_eq!(graph.link_bodies(3, 4), Some(2));
        assert_eq!(graph.link_bodies(3, 12), Some(2));
        assert!(graph.remove_body(9));
        assert!(graph.remove_body(4));
        assert!(graph.remove_body(3));
        assert_eq!(graph.link_bodies(7, 12), Some(0));
        graph.mark_edge_removed(5);
        assert!(graph.remove_body(1));
        let mut snapshot = PersistentIslandGraph::new();
        graph.copy_into(&mut snapshot);
        for g in [&mut graph, &mut snapshot] {
            let mut order = Vec::new();
            g.visit_bodies(0, |b| order.push(b));
            assert_eq!(order, [7, 12]);
            assert_eq!(g.split_one_island([(7, 12), (8, 12)]), Some(0));
            assert_eq!(g.island_of(12), Some(1));
            assert_eq!(g.next_split(), Some(5));
            for (body, id) in [(9, 4), (4, 2), (3, 0), (1, 6)] {
                assert_eq!(g.try_add_body(body, true), Ok(id));
            }
            assert_eq!(g.island_count(), 6);
        }
    }

    #[test]
    fn tracker_ignores_unregistered_slots_outside_frame() {
        let mut tracker = IslandTracker::new();
        tracker.try_begin_frame(1).unwrap();
        tracker.try_register_dynamic(0, true, false).unwrap();
        for slot in [1, NULL_INDEX] {
            assert_eq!(
                tracker.try_register_dynamic(slot, true, false),
                Err(PhysicsError::InvalidHandle)
            );
            assert_eq!(tracker.island_root(slot), NULL_INDEX);
            assert!(!tracker.is_island_awake(slot));
        }
        tracker.finalize(true);
        assert!(tracker.is_island_awake(0));
        assert_eq!(tracker.islands().len(), 1);
    }

    #[test]
    fn split_retires_deleted_canonical_body_before_reuse() {
        let mut g = PersistentIslandGraph::new();
        g.try_add_body(0, true).unwrap();
        g.try_add_body(1, true).unwrap();
        assert_eq!(g.link_bodies(0, 1), Some(0));
        g.set_state(0, false, 1.0, 2, 3);
        assert!(g.remove_body(0));
        assert_eq!(g.split_one_island([]), Some(0));
        assert_eq!(g.body_count(0), 0);
        assert_eq!(g.state(0), None);
        g.visit_bodies(0, |_| panic!("retired island still has members"));
        assert_eq!(g.state(1), Some((false, 1.0, 2, 3)));
        assert_eq!(g.try_add_body(2, true).unwrap(), 0);
        assert_eq!(g.state(0), Some((true, 0.0, 0, 0)));
    }

    #[test]
    fn island_sleep_and_wake_propagation_is_atomic_and_order_independent() {
        let mut tracker = IslandTracker::new();
        tracker.try_begin_frame(4).unwrap();
        // Body 0 (awake, cannot sleep) touches Body 1 (sleeping, can sleep).
        // Bodies 2 & 3 (both awake, both ready to sleep) form a second island.
        tracker.try_register_dynamic(0, true, false).unwrap();
        tracker.try_register_dynamic(1, false, true).unwrap();
        tracker.try_register_dynamic(2, true, true).unwrap();
        tracker.try_register_dynamic(3, true, true).unwrap();

        tracker.union_dynamic(1, 0);
        tracker.union_dynamic(3, 2);
        tracker.finalize(true);

        assert_eq!(tracker.island_root(0), 0);
        assert_eq!(tracker.island_root(1), 0);
        assert!(tracker.is_island_awake(0));
        assert!(tracker.is_island_awake(1));

        assert_eq!(tracker.island_root(2), 2);
        assert_eq!(tracker.island_root(3), 2);
        assert!(!tracker.is_island_awake(2));
        assert!(!tracker.is_island_awake(3));
        assert_eq!(tracker.islands().len(), 2);
    }
}

// The union root owns weight and canonical. The canonical node owns the
// live component and dirty queue links, even when its body has retired.
#[repr(align(64))]
#[derive(Clone, Copy, Debug)]
struct IslandNode {
    parent: u32,
    weight: u32,
    canonical: u32,
    head: u32,
    tail: u32,
    body_count: u32,
    awake: bool,
    sleep_time: f32,
    extra_substeps: u32,
    extra_iterations: u32,
    constraint_remove_count: u32,
    dirty_prev: u32,
    dirty_next: u32,
    retired_head: u32,
    retired_tail: u32,
    next_free: u32,
}

impl IslandNode {
    fn singleton(
        id: u32,
        body: u32,
        awake: bool,
        sleep_time: f32,
        extra_substeps: u32,
        extra_iterations: u32,
    ) -> Self {
        Self {
            parent: id,
            weight: 1,
            canonical: id,
            head: body,
            tail: body,
            body_count: 1,
            awake,
            sleep_time,
            extra_substeps,
            extra_iterations,
            constraint_remove_count: 0,
            dirty_prev: NULL_INDEX,
            dirty_next: NULL_INDEX,
            retired_head: NULL_INDEX,
            retired_tail: NULL_INDEX,
            next_free: NULL_INDEX,
        }
    }
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
struct BodyIslandLink {
    node: u32,
    prev: u32,
    next: u32,
}

const _: () = assert!(core::mem::size_of::<IslandNode>() == 64);
const _: () = assert!(core::mem::size_of::<BodyIslandLink>() == 12);

impl BodyIslandLink {
    const EMPTY: Self = Self {
        node: NULL_INDEX,
        prev: NULL_INDEX,
        next: NULL_INDEX,
    };
}

/// Persistent intrusive components. Each body has a stable union node until removed.
/// List splicing is constant time. Union by size bounds lookup to at most 31 parent hops,
/// while the smaller canonical ID wins independently of tree shape.
#[derive(Clone, Debug, Default)]
pub struct PersistentIslandGraph {
    nodes: Vec<IslandNode>,
    bodies: Vec<BodyIslandLink>,
    split_edges: Vec<(u32, u32)>,
    free_head: Option<u32>,
    // Intrusive FIFO coalesces removals without starving an older dirty island.
    dirty_head: Option<u32>,
    dirty_tail: Option<u32>,
}

impl PersistentIslandGraph {
    /// Creates an empty graph.
    pub fn new() -> Self {
        Self::default()
    }

    /// Adds a singleton if both the body slot and union node fit the dense domain.
    pub fn try_add_body(&mut self, body: u32, awake: bool) -> Result<u32, PhysicsError> {
        if body == NULL_INDEX {
            return Err(PhysicsError::InvalidHandle);
        }
        if let Some(id) = self.island_of(body) {
            return Ok(id);
        }
        let len = dense_len(body)?;
        if self.free_head.is_none() {
            let nodes = self.nodes.len() + 1;
            check_dense_len(nodes)?;
            reserve_to(&mut self.nodes, nodes)?;
        }
        if len > self.bodies.len() {
            reserve_to(&mut self.bodies, len)?;
            self.bodies.resize(len, BodyIslandLink::EMPTY);
        }
        let id = self.free_head.unwrap_or(self.nodes.len() as u32);
        let singleton = IslandNode::singleton(id, body, awake, 0.0, 0, 0);
        if let Some(slot) = self.nodes.get_mut(id as usize) {
            let next = slot.next_free;
            self.free_head = (next != NULL_INDEX).then_some(next);
            *slot = singleton;
        } else {
            self.nodes.push(singleton);
        }
        self.bodies[body as usize] = BodyIslandLink {
            node: id,
            ..BodyIslandLink::EMPTY
        };
        Ok(id)
    }
    fn leader(&self, mut id: u32) -> u32 {
        while self.nodes[id as usize].parent != id {
            id = self.nodes[id as usize].parent;
        }
        id
    }
    fn root(&self, body: u32) -> Option<u32> {
        let id = self.bodies.get(body as usize)?.node;
        (id != NULL_INDEX).then(|| self.leader(id))
    }
    fn compress(&mut self, body: u32) -> Option<usize> {
        let root = self.root(body)?;
        let mut node = self.bodies[body as usize].node;
        while node != root {
            node = core::mem::replace(&mut self.nodes[node as usize].parent, root);
        }
        Some(root as usize)
    }
    /// Resolves a body to the canonical live island ID.
    pub fn island_of(&self, body: u32) -> Option<u32> {
        Some(self.nodes[self.root(body)? as usize].canonical)
    }
    /// Number of live bodies in a canonical island.
    pub fn body_count(&self, id: u32) -> u32 {
        self.nodes
            .get(id as usize)
            .map_or(0, |node| node.body_count)
    }
    /// Number of live canonical islands currently tracked.
    pub fn island_count(&self) -> usize {
        self.nodes.iter().filter(|node| node.body_count > 0).count()
    }
    /// Counts live canonical islands that contain at least one body matching `predicate`.
    pub fn count_islands_matching(&self, mut predicate: impl FnMut(u32) -> bool) -> usize {
        let mut count = 0usize;
        for node in &self.nodes {
            if node.body_count == 0 {
                continue;
            }
            let mut body = node.head;
            while body != NULL_INDEX {
                if predicate(body) {
                    count += 1;
                    break;
                }
                body = self.bodies[body as usize].next;
            }
        }
        count
    }
    /// Traverses just the component in intrusive list order.
    pub fn visit_bodies(&self, id: u32, mut visit: impl FnMut(u32)) {
        if self.body_count(id) == 0 {
            return;
        }
        let mut body = self.nodes[id as usize].head;
        while body != NULL_INDEX {
            visit(body);
            body = self.bodies[body as usize].next;
        }
    }
    /// Updates the island rest state and per-component solver budget.
    pub fn set_state(
        &mut self,
        id: u32,
        awake: bool,
        sleep: f32,
        steps: u32,
        iterations: u32,
    ) -> bool {
        if self.body_count(id) == 0 || !sleep.is_finite() || sleep < 0.0 {
            return false;
        }
        let node = &mut self.nodes[id as usize];
        node.awake = awake;
        node.sleep_time = sleep;
        node.extra_substeps = steps;
        node.extra_iterations = iterations;
        true
    }
    /// Returns awake state, rest time, extra substeps and extra iterations.
    pub fn state(&self, id: u32) -> Option<(bool, f32, u32, u32)> {
        let node = self.nodes.get(id as usize)?;
        (node.body_count > 0).then_some((
            node.awake,
            node.sleep_time,
            node.extra_substeps,
            node.extra_iterations,
        ))
    }
    /// Splices two lists without traversing either component.
    pub fn link_bodies(&mut self, a: u32, b: u32) -> Option<u32> {
        let mut x = self.compress(a)?;
        let mut y = self.compress(b)?;
        if x == y {
            return Some(self.nodes[x].canonical);
        }
        let i = self.nodes[x].canonical.min(self.nodes[y].canonical) as usize;
        let j = self.nodes[x].canonical.max(self.nodes[y].canonical) as usize;
        if self.nodes[x].weight < self.nodes[y].weight {
            core::mem::swap(&mut x, &mut y);
        }
        self.nodes[y].parent = x as u32;
        self.nodes[x].weight += self.nodes[y].weight;
        self.nodes[x].canonical = i as u32;
        // Distinct components have distinct canonical IDs, ordered i < j.
        let (lower, upper) = self.nodes.split_at_mut(j);
        let (keep, merged) = (&mut lower[i], &mut upper[0]);
        self.bodies[keep.tail as usize].next = merged.head;
        self.bodies[merged.head as usize].prev = keep.tail;
        keep.tail = merged.tail;
        keep.body_count += core::mem::take(&mut merged.body_count);
        keep.awake |= merged.awake;
        keep.sleep_time = baryx_foundation::math::min_f32(keep.sleep_time, merged.sleep_time);
        keep.extra_substeps = keep.extra_substeps.max(merged.extra_substeps);
        keep.extra_iterations = keep.extra_iterations.max(merged.extra_iterations);
        let removed = merged.constraint_remove_count;
        if merged.retired_head != NULL_INDEX {
            let tail = merged.retired_tail as usize;
            let next = keep.retired_head;
            if next == NULL_INDEX {
                keep.retired_tail = merged.retired_tail;
            }
            keep.retired_head = core::mem::replace(&mut merged.retired_head, NULL_INDEX);
            self.nodes[tail].next_free = next;
        }
        if removed != 0 {
            self.dequeue(j);
            if self.nodes[i].constraint_remove_count == 0 {
                self.enqueue(i);
            }
            self.nodes[i].constraint_remove_count = self.nodes[i]
                .constraint_remove_count
                .saturating_add(removed);
            self.nodes[j].constraint_remove_count = 0;
        }
        Some(i as u32)
    }
    /// Removes one body in place. Its union node remains valid until the affected island splits.
    pub fn remove_body(&mut self, body: u32) -> bool {
        let Some(root) = self.compress(body) else {
            return false;
        };
        let id = self.nodes[root].canonical;
        let i = id as usize;
        let BodyIslandLink {
            prev, next, node, ..
        } = core::mem::replace(&mut self.bodies[body as usize], BodyIslandLink::EMPTY);
        if prev == NULL_INDEX {
            self.nodes[i].head = next;
        } else {
            self.bodies[prev as usize].next = next;
        }
        if next == NULL_INDEX {
            self.nodes[i].tail = prev;
        } else {
            self.bodies[next as usize].prev = prev;
        }
        self.nodes[i].body_count -= 1;
        self.nodes[node as usize].next_free = self.nodes[i].retired_head;
        if self.nodes[i].retired_head == NULL_INDEX {
            self.nodes[i].retired_tail = node;
        }
        self.nodes[i].retired_head = node;
        if self.nodes[i].body_count == 0 {
            if self.nodes[i].constraint_remove_count != 0 {
                self.dequeue(i);
            }
            self.clear_component(i);
        } else {
            self.mark_edge_removed(id);
        }
        true
    }

    // The canonical node may itself be retired and never become a singleton again.
    fn clear_component(&mut self, i: usize) {
        let node = &mut self.nodes[i];
        node.body_count = 0;
        node.head = NULL_INDEX;
        node.tail = NULL_INDEX;
        node.awake = false;
        node.sleep_time = 0.0;
        node.extra_substeps = 0;
        node.extra_iterations = 0;
        node.constraint_remove_count = 0;
        if node.retired_head != NULL_INDEX {
            let tail = node.retired_tail as usize;
            let next = self.free_head.replace(node.retired_head);
            node.retired_head = NULL_INDEX;
            node.retired_tail = NULL_INDEX;
            self.nodes[tail].next_free = next.unwrap_or(NULL_INDEX);
        }
    }
    fn enqueue(&mut self, i: usize) {
        let id = i as u32;
        self.nodes[i].dirty_prev = self.dirty_tail.unwrap_or(NULL_INDEX);
        self.nodes[i].dirty_next = NULL_INDEX;
        if let Some(tail) = self.dirty_tail {
            self.nodes[tail as usize].dirty_next = id;
        } else {
            self.dirty_head = Some(id);
        }
        self.dirty_tail = Some(id);
    }
    fn dequeue(&mut self, i: usize) {
        let prev = self.nodes[i].dirty_prev;
        let next = self.nodes[i].dirty_next;
        if prev == NULL_INDEX {
            self.dirty_head = (next != NULL_INDEX).then_some(next);
        } else {
            self.nodes[prev as usize].dirty_next = next;
        }
        if next == NULL_INDEX {
            self.dirty_tail = (prev != NULL_INDEX).then_some(prev);
        } else {
            self.nodes[next as usize].dirty_prev = prev;
        }
    }
    /// Enqueues the first removal on an island. Further removals coalesce.
    pub fn mark_edge_removed(&mut self, id: u32) {
        if self.body_count(id) == 0 {
            return;
        }
        let i = id as usize;
        if self.nodes[i].constraint_remove_count == 0 {
            self.enqueue(i);
        }
        self.nodes[i].constraint_remove_count =
            self.nodes[i].constraint_remove_count.saturating_add(1);
    }
    /// Next component to split, so callers can collect only its remaining edges.
    pub fn next_split(&self) -> Option<u32> {
        self.dirty_head
    }
    /// Rebuilds at most one dirty component. Supply surviving edges in deterministic order.
    /// Edges outside this component are ignored. Children inherit conservative solver budgets.
    pub fn split_one_island(&mut self, edges: impl IntoIterator<Item = (u32, u32)>) -> Option<u32> {
        let id = self.dirty_head?;
        let (awake, time, steps, iters) = self.state(id)?;
        // Finish the caller iterator before changing any links or the dirty
        // queue. Even a retired canonical node stays valid until commit.
        self.split_edges.clear();
        for (a, b) in edges {
            if a != b && self.island_of(a) == Some(id) && self.island_of(b) == Some(id) {
                self.split_edges.push((a, b));
            }
        }
        self.dequeue(id as usize);
        let i = id as usize;
        let mut body = self.nodes[i].head;
        self.clear_component(i);
        while body != NULL_INDEX {
            let link = &mut self.bodies[body as usize];
            let node = link.node;
            self.nodes[node as usize] =
                IslandNode::singleton(node, body, awake, time, steps, iters);
            body = link.next;
            *link = BodyIslandLink {
                node,
                ..BodyIslandLink::EMPTY
            };
        }
        for index in 0..self.split_edges.len() {
            let (a, b) = self.split_edges[index];
            self.link_bodies(a, b);
        }
        self.split_edges.clear();
        Some(id)
    }
    /// Copies persistent topology into existing buffers. Scratch starts empty.
    pub fn copy_into(&self, dst: &mut Self) {
        dst.free_head = self.free_head;
        dst.dirty_head = self.dirty_head;
        dst.dirty_tail = self.dirty_tail;
        dst.nodes.clone_from(&self.nodes);
        dst.bodies.clone_from(&self.bodies);
        dst.split_edges.clear();
    }
}
#[cfg(test)]
#[test]
fn persistent_merge_split_and_slot_reuse() {
    let mut g = PersistentIslandGraph::new();
    for b in 0..7 {
        g.try_add_body(b, false).unwrap();
    }
    g.set_state(4, true, 0.1, 2, 4);
    g.link_bodies(4, 3);
    g.link_bodies(2, 3);
    g.link_bodies(1, 0);
    assert_eq!(g.link_bodies(1, 4), Some(0));
    assert_eq!(g.state(0), Some((true, 0.0, 2, 4)));
    g.link_bodies(6, 5);
    g.mark_edge_removed(0);
    g.mark_edge_removed(5);
    let mut snap = PersistentIslandGraph::new();
    g.copy_into(&mut snap);
    for graph in [&mut g, &mut snap] {
        assert_eq!(
            graph.split_one_island([(4, 3), (3, 2), (1, 0), (0, 5)]),
            Some(0)
        );
        assert_eq!(graph.body_count(2), 3);
        assert_eq!(graph.body_count(5), 2);
        assert_eq!(graph.split_one_island([]), Some(5));
        assert_eq!(graph.body_count(5), 1);
        assert!(graph.remove_body(2));
        graph.try_add_body(2, true).unwrap();
        assert_ne!(graph.island_of(2), graph.island_of(3));
        graph.split_one_island([(3, 4)]);
        assert_eq!(graph.island_of(4), Some(3));
        assert!(graph.remove_body(3));
        assert!(graph.remove_body(4));
        graph.try_add_body(3, true).unwrap();
        graph.try_add_body(4, true).unwrap();
        assert_ne!(graph.island_of(3), graph.island_of(4));
    }
}

#[cfg(test)]
#[test]
fn dirty_islands_coalesce_and_unlink_before_slot_reuse() {
    let mut g = PersistentIslandGraph::default();
    for i in 0..8 {
        g.try_add_body(i, true).unwrap();
        g.mark_edge_removed(i);
        g.mark_edge_removed(i);
    }
    g.link_bodies(0, 7);
    g.link_bodies(6, 1);
    g.remove_body(3);
    g.try_add_body(3, false).unwrap();
    for expected in [0, 1, 2, 4, 5] {
        assert_eq!(g.next_split(), Some(expected));
        assert_eq!(g.split_one_island([]), Some(expected));
    }
    assert_eq!(g.next_split(), None);
}

#[cfg(all(test, panic = "unwind"))]
#[test]
fn interrupted_split_preserves_topology_and_dirty_queue_for_retry() {
    extern crate std;
    let mut graph = PersistentIslandGraph::new();
    for i in 0..5 {
        graph.try_add_body(i, true).unwrap();
    }
    for b in 1..4 {
        graph.link_bodies(0, b);
    }
    graph.remove_body(0);
    graph.set_state(0, false, 0.5, 2, 3);
    graph.mark_edge_removed(4);
    let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        let edges =
            core::iter::once((1, 2)).chain(core::iter::from_fn(|| panic!("edge source stopped")));
        graph.split_one_island(edges);
    }));
    assert!(result.is_err());
    assert_eq!(graph.next_split(), Some(0));
    assert_eq!(graph.body_count(0), 3);
    for b in 1..4 {
        assert_eq!(graph.island_of(b), Some(0));
    }
    assert_eq!(graph.split_one_island([(2, 3), (3, 4)]), Some(0));
    assert_eq!(graph.next_split(), Some(4));
    assert_eq!(graph.body_count(1), 1);
    assert_eq!(graph.body_count(2), 2);
    assert_eq!(graph.state(2), Some((false, 0.5, 2, 3)));
    assert_eq!(graph.try_add_body(0, true), Ok(0));
}
