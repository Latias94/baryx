//! Flat POD persistent `IslandGraph` for deterministic island sleeping/waking (ADR-0007).
//!
//! Uses flat `u32` arrays with zero nested heap pointers so Two-Tier CoW rollback snapshots copy
//! the entire island topology in-place with zero steady-state allocations.

use alloc::vec::Vec;

use crate::solver_sets::NULL_INDEX;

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

    /// Resets scratch arrays for `body_capacity` slots without heap allocation once warmed.
    pub fn begin_frame(&mut self, body_capacity: usize) {
        self.parent.clear();
        self.parent.reserve(body_capacity);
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
    }

    /// Marks `body_slot` as a live dynamic body participating in island connectivity.
    #[inline(always)]
    pub fn register_dynamic(&mut self, body_slot: u32, awake: bool, can_sleep_now: bool) {
        let idx = body_slot as usize;
        self.is_dynamic[idx] = true;
        self.root_has_awake[idx] = awake;
        self.root_can_sleep[idx] = can_sleep_now;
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
        self.body_island_root[body_slot as usize]
    }

    /// Returns `true` if `body_slot`'s island is awake after [`Self::finalize`].
    #[inline(always)]
    pub fn is_island_awake(&self, body_slot: u32) -> bool {
        let root = self.body_island_root[body_slot as usize];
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
    fn island_sleep_and_wake_propagation_is_atomic_and_order_independent() {
        let mut tracker = IslandTracker::new();
        tracker.begin_frame(4);
        // Body 0 (awake, cannot sleep) touches Body 1 (sleeping, can sleep).
        // Bodies 2 & 3 (both awake, both ready to sleep) form a second island.
        tracker.register_dynamic(0, true, false);
        tracker.register_dynamic(1, false, true);
        tracker.register_dynamic(2, true, true);
        tracker.register_dynamic(3, true, true);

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
