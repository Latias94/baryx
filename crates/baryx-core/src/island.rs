//! Flat POD persistent `IslandGraph` for deterministic island sleeping/waking (ADR-0007).
//!
//! Uses flat `u32` arrays with zero nested heap pointers so Two-Tier CoW rollback snapshots copy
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
        assert_eq!(graph.body_island.len(), 1);
        assert_eq!(graph.free_head, Some(0));
        assert_eq!(graph.try_add_body(1, true), Ok(0));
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

/// Persistent intrusive components. Each body has a stable union node until removed.
/// List splicing is constant time. Union by size bounds lookup to at most 31 parent hops,
/// while the smaller canonical ID wins independently of tree shape.
#[derive(Clone, Debug, Default)]
pub struct PersistentIslandGraph {
    island_head: Vec<u32>,
    island_tail: Vec<u32>,
    island_body_count: Vec<u32>,
    island_awake: Vec<bool>,
    island_sleep_time: Vec<f32>,
    island_constraint_remove_count: Vec<u32>,
    island_extra_substeps: Vec<u32>,
    island_extra_iterations: Vec<u32>,
    body_island: Vec<u32>,
    body_prev: Vec<u32>,
    body_next: Vec<u32>,
    parent: Vec<u32>,
    weight: Vec<u32>,
    canonical: Vec<u32>,
    free_head: Option<u32>,
    retired_head: Vec<u32>,
    retired_tail: Vec<u32>,
    next_free: Vec<u32>,
    splitting: Vec<bool>,
    members: Vec<u32>,
    // Intrusive FIFO coalesces removals without starving an older dirty island.
    dirty_head: Option<u32>,
    dirty_tail: Option<u32>,
    dirty_prev: Vec<u32>,
    dirty_next: Vec<u32>,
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
            let nodes = self.parent.len() + 1;
            check_dense_len(nodes)?;
            for slots in [
                &mut self.dirty_prev,
                &mut self.dirty_next,
                &mut self.retired_head,
                &mut self.retired_tail,
                &mut self.next_free,
                &mut self.parent,
                &mut self.weight,
                &mut self.canonical,
                &mut self.island_head,
                &mut self.island_tail,
                &mut self.island_body_count,
                &mut self.island_constraint_remove_count,
                &mut self.island_extra_substeps,
                &mut self.island_extra_iterations,
            ] {
                reserve_to(slots, nodes)?;
            }
            reserve_to(&mut self.island_awake, nodes)?;
            reserve_to(&mut self.island_sleep_time, nodes)?;
        }
        let b = body as usize;
        if b >= self.body_island.len() {
            reserve_to(&mut self.body_island, len)?;
            reserve_to(&mut self.body_prev, len)?;
            reserve_to(&mut self.body_next, len)?;
            reserve_to(&mut self.splitting, len)?;
            self.body_island.resize(len, NULL_INDEX);
            self.body_prev.resize(len, NULL_INDEX);
            self.body_next.resize(len, NULL_INDEX);
            self.splitting.resize(len, false);
        }
        let id = if let Some(id) = self.free_head {
            let next = self.next_free[id as usize];
            self.free_head = (next != NULL_INDEX).then_some(next);
            id
        } else {
            let id = self.parent.len() as u32;
            self.dirty_prev.push(NULL_INDEX);
            self.dirty_next.push(NULL_INDEX);
            self.retired_head.push(NULL_INDEX);
            self.retired_tail.push(NULL_INDEX);
            self.next_free.push(NULL_INDEX);
            self.parent.push(id);
            self.weight.push(1);
            self.canonical.push(id);
            self.island_head.push(NULL_INDEX);
            self.island_tail.push(NULL_INDEX);
            self.island_body_count.push(0);
            self.island_awake.push(false);
            self.island_sleep_time.push(0.0);
            self.island_constraint_remove_count.push(0);
            self.island_extra_substeps.push(0);
            self.island_extra_iterations.push(0);
            id
        };
        self.body_island[b] = id;
        self.singleton(body, awake, 0.0, 0, 0);
        Ok(id)
    }
    fn singleton(&mut self, body: u32, awake: bool, sleep: f32, steps: u32, iterations: u32) {
        let b = body as usize;
        let id = self.body_island[b];
        let i = id as usize;
        self.parent[i] = id;
        self.weight[i] = 1;
        self.canonical[i] = id;
        self.body_prev[b] = NULL_INDEX;
        self.body_next[b] = NULL_INDEX;
        self.island_head[i] = body;
        self.island_tail[i] = body;
        self.island_body_count[i] = 1;
        self.island_awake[i] = awake;
        self.island_sleep_time[i] = sleep;
        self.island_constraint_remove_count[i] = 0;
        self.island_extra_substeps[i] = steps;
        self.island_extra_iterations[i] = iterations;
    }
    fn leader(&self, mut id: u32) -> u32 {
        while self.parent[id as usize] != id {
            id = self.parent[id as usize];
        }
        id
    }
    fn root(&self, body: u32) -> Option<u32> {
        let &id = self.body_island.get(body as usize)?;
        (id != NULL_INDEX).then(|| self.leader(id))
    }
    fn compress(&mut self, body: u32) -> Option<usize> {
        let root = self.root(body)?;
        let mut node = self.body_island[body as usize];
        while node != root {
            node = core::mem::replace(&mut self.parent[node as usize], root);
        }
        Some(root as usize)
    }
    /// Resolves a body to the canonical live island ID.
    pub fn island_of(&self, body: u32) -> Option<u32> {
        Some(self.canonical[self.root(body)? as usize])
    }
    /// Number of live bodies in a canonical island.
    pub fn body_count(&self, id: u32) -> u32 {
        self.island_body_count
            .get(id as usize)
            .copied()
            .unwrap_or(0)
    }
    /// Number of live canonical islands currently tracked.
    pub fn island_count(&self) -> usize {
        self.island_body_count.iter().filter(|&&c| c > 0).count()
    }
    /// Counts live canonical islands that contain at least one body matching `predicate`.
    pub fn count_islands_matching(&self, mut predicate: impl FnMut(u32) -> bool) -> usize {
        let mut count = 0usize;
        for (id, &body_count) in self.island_body_count.iter().enumerate() {
            if body_count == 0 {
                continue;
            }
            let mut body = self.island_head[id];
            while body != NULL_INDEX {
                if predicate(body) {
                    count += 1;
                    break;
                }
                body = self.body_next[body as usize];
            }
        }
        count
    }
    /// Traverses just the component in intrusive list order.
    pub fn visit_bodies(&self, id: u32, mut visit: impl FnMut(u32)) {
        if self.body_count(id) == 0 {
            return;
        }
        let mut body = self.island_head[id as usize];
        while body != NULL_INDEX {
            visit(body);
            body = self.body_next[body as usize];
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
        let i = id as usize;
        self.island_awake[i] = awake;
        self.island_sleep_time[i] = sleep;
        self.island_extra_substeps[i] = steps;
        self.island_extra_iterations[i] = iterations;
        true
    }
    /// Returns awake state, rest time, extra substeps and extra iterations.
    pub fn state(&self, id: u32) -> Option<(bool, f32, u32, u32)> {
        let i = id as usize;
        (self.body_count(id) > 0).then(|| {
            (
                self.island_awake[i],
                self.island_sleep_time[i],
                self.island_extra_substeps[i],
                self.island_extra_iterations[i],
            )
        })
    }
    /// Splices two lists without traversing either component.
    pub fn link_bodies(&mut self, a: u32, b: u32) -> Option<u32> {
        let mut x = self.compress(a)?;
        let mut y = self.compress(b)?;
        if x == y {
            return Some(self.canonical[x]);
        }
        let i = self.canonical[x].min(self.canonical[y]) as usize;
        let j = self.canonical[x].max(self.canonical[y]) as usize;
        if self.weight[x] < self.weight[y] {
            core::mem::swap(&mut x, &mut y);
        }
        self.parent[y] = x as u32;
        self.weight[x] += self.weight[y];
        self.canonical[x] = i as u32;
        let tail = self.island_tail[i];
        let head = self.island_head[j];
        self.body_next[tail as usize] = head;
        self.body_prev[head as usize] = tail;
        self.island_tail[i] = self.island_tail[j];
        self.island_body_count[i] += self.island_body_count[j];
        self.island_body_count[j] = 0;
        self.island_awake[i] = self.island_awake[i] || self.island_awake[j];
        self.island_sleep_time[i] =
            baryx_foundation::math::min_f32(self.island_sleep_time[i], self.island_sleep_time[j]);
        self.island_extra_substeps[i] =
            self.island_extra_substeps[i].max(self.island_extra_substeps[j]);
        self.island_extra_iterations[i] =
            self.island_extra_iterations[i].max(self.island_extra_iterations[j]);
        if self.retired_head[j] != NULL_INDEX {
            if self.retired_head[i] == NULL_INDEX {
                self.retired_tail[i] = self.retired_tail[j];
            }
            self.next_free[self.retired_tail[j] as usize] = self.retired_head[i];
            self.retired_head[i] = self.retired_head[j];
            self.retired_head[j] = NULL_INDEX;
        }
        let removed = self.island_constraint_remove_count[j];
        if removed != 0 {
            self.dequeue(j);
            if self.island_constraint_remove_count[i] == 0 {
                self.enqueue(i);
            }
            self.island_constraint_remove_count[i] =
                self.island_constraint_remove_count[i].saturating_add(removed);
            self.island_constraint_remove_count[j] = 0;
        }
        Some(i as u32)
    }
    /// Removes one body in place. Its union node remains valid until the affected island splits.
    pub fn remove_body(&mut self, body: u32) -> bool {
        let Some(root) = self.compress(body) else {
            return false;
        };
        let id = self.canonical[root];
        let i = id as usize;
        let b = body as usize;
        let prev = self.body_prev[b];
        let next = self.body_next[b];
        if prev == NULL_INDEX {
            self.island_head[i] = next;
        } else {
            self.body_next[prev as usize] = next;
        }
        if next == NULL_INDEX {
            self.island_tail[i] = prev;
        } else {
            self.body_prev[next as usize] = prev;
        }
        self.island_body_count[i] -= 1;
        let node = core::mem::replace(&mut self.body_island[b], NULL_INDEX);
        self.next_free[node as usize] = self.retired_head[i];
        if self.retired_head[i] == NULL_INDEX {
            self.retired_tail[i] = node;
        }
        self.retired_head[i] = node;
        if self.island_body_count[i] == 0 {
            if self.island_constraint_remove_count[i] != 0 {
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
        self.island_body_count[i] = 0;
        self.island_head[i] = NULL_INDEX;
        self.island_tail[i] = NULL_INDEX;
        self.island_awake[i] = false;
        self.island_sleep_time[i] = 0.0;
        self.island_extra_substeps[i] = 0;
        self.island_extra_iterations[i] = 0;
        self.island_constraint_remove_count[i] = 0;
        if self.retired_head[i] != NULL_INDEX {
            self.next_free[self.retired_tail[i] as usize] = self.free_head.unwrap_or(NULL_INDEX);
            self.free_head = Some(self.retired_head[i]);
            self.retired_head[i] = NULL_INDEX;
            self.retired_tail[i] = NULL_INDEX;
        }
    }
    fn enqueue(&mut self, i: usize) {
        let id = i as u32;
        self.dirty_prev[i] = self.dirty_tail.unwrap_or(NULL_INDEX);
        self.dirty_next[i] = NULL_INDEX;
        if let Some(tail) = self.dirty_tail {
            self.dirty_next[tail as usize] = id;
        } else {
            self.dirty_head = Some(id);
        }
        self.dirty_tail = Some(id);
    }
    fn dequeue(&mut self, i: usize) {
        let prev = self.dirty_prev[i];
        let next = self.dirty_next[i];
        if prev == NULL_INDEX {
            self.dirty_head = (next != NULL_INDEX).then_some(next);
        } else {
            self.dirty_next[prev as usize] = next;
        }
        if next == NULL_INDEX {
            self.dirty_tail = (prev != NULL_INDEX).then_some(prev);
        } else {
            self.dirty_prev[next as usize] = prev;
        }
    }
    /// Enqueues the first removal on an island. Further removals coalesce.
    pub fn mark_edge_removed(&mut self, id: u32) {
        if self.body_count(id) == 0 {
            return;
        }
        let i = id as usize;
        if self.island_constraint_remove_count[i] == 0 {
            self.enqueue(i);
        }
        self.island_constraint_remove_count[i] =
            self.island_constraint_remove_count[i].saturating_add(1);
    }
    /// Next component to split, so callers can collect only its remaining edges.
    pub fn next_split(&self) -> Option<u32> {
        self.dirty_head
    }
    /// Rebuilds at most one dirty component. Supply surviving edges in deterministic order.
    /// Edges outside this component are ignored. Children inherit conservative solver budgets.
    pub fn split_one_island(&mut self, edges: impl IntoIterator<Item = (u32, u32)>) -> Option<u32> {
        let id = self.dirty_head?;
        self.dequeue(id as usize);
        let (awake, time, steps, iters) = self.state(id)?;
        let i = id as usize;
        let mut body = self.island_head[i];
        self.clear_component(i);
        self.members.clear();
        while body != NULL_INDEX {
            let next = self.body_next[body as usize];
            self.members.push(body);
            self.splitting[body as usize] = true;
            self.singleton(body, awake, time, steps, iters);
            body = next;
        }
        for (a, b) in edges {
            if self.splitting.get(a as usize) == Some(&true)
                && self.splitting.get(b as usize) == Some(&true)
            {
                self.link_bodies(a, b);
            }
        }
        for &b in &self.members {
            self.splitting[b as usize] = false;
        }
        Some(id)
    }
    /// Copies persistent topology into existing buffers. Scratch starts empty.
    pub fn copy_into(&self, dst: &mut Self) {
        dst.free_head = self.free_head;
        dst.island_head.clone_from(&self.island_head);
        dst.island_tail.clone_from(&self.island_tail);
        dst.island_body_count.clone_from(&self.island_body_count);
        dst.island_awake.clone_from(&self.island_awake);
        dst.island_sleep_time.clone_from(&self.island_sleep_time);
        dst.island_constraint_remove_count
            .clone_from(&self.island_constraint_remove_count);
        dst.island_extra_substeps
            .clone_from(&self.island_extra_substeps);
        dst.island_extra_iterations
            .clone_from(&self.island_extra_iterations);
        dst.body_island.clone_from(&self.body_island);
        dst.body_prev.clone_from(&self.body_prev);
        dst.body_next.clone_from(&self.body_next);
        dst.parent.clone_from(&self.parent);
        dst.weight.clone_from(&self.weight);
        dst.canonical.clone_from(&self.canonical);
        dst.retired_head.clone_from(&self.retired_head);
        dst.retired_tail.clone_from(&self.retired_tail);
        dst.next_free.clone_from(&self.next_free);
        dst.splitting.clone_from(&self.splitting);
        dst.dirty_head = self.dirty_head;
        dst.dirty_tail = self.dirty_tail;
        dst.dirty_prev.clone_from(&self.dirty_prev);
        dst.dirty_next.clone_from(&self.dirty_next);
        dst.members.clear();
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
