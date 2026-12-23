//! Two-Tier CoW zero-allocation rollback ring buffer and canonical digest modes (ADR-0008).

use alloc::vec::Vec;

/// Granularity of [`baryx_foundation::hash::CanonicalHasher`] world state digests.
#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub enum DigestMode {
    /// Hashes externally observable rigid-body kinematics, transforms, and sleep status.
    Semantic,
    /// Hashes full internal rollback state (warm-start impulses, contact latches, color masks,
    /// island roots, ID pools, and sleeping flags) for strict GGPO verification.
    ExactInternal,
}

/// Trait implemented by concrete snapshots (`World2dSnapshot`, `World3dSnapshot`) supporting
/// pre-allocated in-place capture with zero steady-state heap allocations.
pub trait RollbackSnapshot: Default {
    /// Simulation tick represented by this snapshot.
    fn step_index(&self) -> u64;
}

/// Pre-allocated fixed-capacity ring buffer for 60 Hz GGPO rollback frames (ADR-0008).
#[derive(Clone, Debug)]
pub struct RollbackRing<S: RollbackSnapshot> {
    slots: Vec<S>,
    occupied: Vec<bool>,
    cursor: usize,
}

impl<S: RollbackSnapshot> RollbackRing<S> {
    /// Allocates a ring buffer holding up to `capacity` pre-allocated snapshots (`>= 1`).
    pub fn with_capacity(capacity: usize) -> Self {
        let cap = capacity.max(1);
        let mut slots = Vec::with_capacity(cap);
        for _ in 0..cap {
            slots.push(S::default());
        }
        let mut occupied = Vec::with_capacity(cap);
        occupied.resize(cap, false);
        Self {
            slots,
            occupied,
            cursor: 0,
        }
    }

    /// Ring capacity in snapshots.
    #[inline(always)]
    pub fn capacity(&self) -> usize {
        self.slots.len()
    }

    /// Acquires the next reusable snapshot slot in place without allocating.
    ///
    /// Prefer [`Self::capture_slot_for_step`] when re-simulating after a rollback so stale future
    /// predictions for the same tick are overwritten cleanly.
    #[inline]
    pub fn next_capture_slot(&mut self) -> &mut S {
        let idx = self.cursor;
        self.cursor = (idx + 1) % self.slots.len();
        self.occupied[idx] = true;
        &mut self.slots[idx]
    }

    /// Acquires a reusable slot for `step_index`, invalidating any stale entries with
    /// `slot.step_index() >= step_index` from a rolled-back predicted branch without allocating.
    #[inline]
    pub fn capture_slot_for_step(&mut self, step_index: u64) -> &mut S {
        self.truncate_after(step_index.saturating_sub(1));
        self.next_capture_slot()
    }

    /// Marks all snapshots strictly newer than `step_index` as unoccupied while preserving heap
    /// capacities (call right after rolling back to `step_index`).
    #[inline]
    pub fn truncate_after(&mut self, step_index: u64) {
        for (slot, used) in self.slots.iter().zip(self.occupied.iter_mut()) {
            if *used && slot.step_index() > step_index {
                *used = false;
            }
        }
    }

    /// Finds the most recently captured snapshot matching `step_index` (scans backwards from
    /// `cursor` so re-simulated ticks always win over obsolete predicted slots).
    pub fn find_step(&self, step_index: u64) -> Option<&S> {
        let len = self.slots.len();
        for offset in 1..=len {
            let idx = (self.cursor + len - offset) % len;
            if self.occupied[idx] && self.slots[idx].step_index() == step_index {
                return Some(&self.slots[idx]);
            }
        }
        None
    }

    /// Clears all occupancy markers while keeping all snapshot heap buffers warm.
    #[inline]
    pub fn clear(&mut self) {
        self.occupied.fill(false);
        self.cursor = 0;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[derive(Default)]
    struct DummySnap {
        step: u64,
        data: Vec<u32>,
    }

    impl RollbackSnapshot for DummySnap {
        fn step_index(&self) -> u64 {
            self.step
        }
    }

    #[test]
    fn rollback_ring_reuses_slots_and_evicts_oldest() {
        let mut ring = RollbackRing::<DummySnap>::with_capacity(3);
        for step in 1..=5u64 {
            let slot = ring.next_capture_slot();
            slot.step = step;
            slot.data.clear();
            slot.data.push(step as u32);
        }
        assert!(ring.find_step(1).is_none());
        assert!(ring.find_step(2).is_none());
        assert_eq!(ring.find_step(3).unwrap().data, [3]);
        assert_eq!(ring.find_step(4).unwrap().data, [4]);
        assert_eq!(ring.find_step(5).unwrap().data, [5]);

        // Rollback to step 3 and re-simulate step 4 with different data: newest must win!
        ring.truncate_after(3);
        assert!(ring.find_step(4).is_none());
        let slot = ring.capture_slot_for_step(4);
        slot.step = 4;
        slot.data.clear();
        slot.data.push(444);
        assert_eq!(ring.find_step(4).unwrap().data, [444]);
    }
}
