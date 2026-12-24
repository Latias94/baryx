//! Two-Tier CoW zero-allocation rollback ring buffer and canonical digest modes (ADR-0008).

use alloc::vec::Vec;
use baryx_foundation::error::PhysicsError;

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

/// A fixed window of reusable snapshots keyed by simulation tick.
///
/// Write each prediction into [Self::next_capture_slot]. When correcting a tick,
/// [Self::capture_slot_for_step] discards that tick and all later predictions.
/// Fill the returned slot immediately, including its [RollbackSnapshot::step_index].
///
/// ```rust
/// use baryx_core::rollback::{RollbackRing, RollbackSnapshot};
///
/// #[derive(Default)]
/// struct Frame(u64, i32);
/// impl RollbackSnapshot for Frame {
///     fn step_index(&self) -> u64 { self.0 }
/// }
///
/// let mut history = RollbackRing::try_with_capacity(3).unwrap();
/// *history.next_capture_slot() = Frame(7, 40);
/// *history.next_capture_slot() = Frame(8, 41);
/// *history.capture_slot_for_step(7) = Frame(7, 50);
/// assert_eq!(history.find_step(7).unwrap().1, 50);
/// assert!(history.find_step(8).is_none());
/// ```
///
/// # Errors
///
/// [Self::try_with_capacity] reports [PhysicsError::CapacityExceeded] if the
/// slots cannot be reserved. Zero requests one slot. The ring never grows after
/// construction. Warm each snapshot's own buffers to keep capture allocation-free.
#[derive(Clone, Debug)]
pub struct RollbackRing<S: RollbackSnapshot> {
    slots: Vec<S>,
    occupied: Vec<bool>,
    cursor: usize,
}

impl<S: RollbackSnapshot> RollbackRing<S> {
    /// Allocates a ring buffer holding up to `capacity` pre-allocated snapshots (`>= 1`).
    pub fn try_with_capacity(capacity: usize) -> Result<Self, PhysicsError> {
        let cap = capacity.max(1);
        core::alloc::Layout::array::<S>(cap).map_err(|_| PhysicsError::CapacityExceeded)?;
        core::alloc::Layout::array::<bool>(cap).map_err(|_| PhysicsError::CapacityExceeded)?;
        let mut slots = Vec::new();
        let mut occupied = Vec::new();
        slots
            .try_reserve_exact(cap)
            .map_err(|_| PhysicsError::CapacityExceeded)?;
        occupied
            .try_reserve_exact(cap)
            .map_err(|_| PhysicsError::CapacityExceeded)?;
        slots.resize_with(cap, S::default);
        occupied.resize(cap, false);
        Ok(Self {
            slots,
            occupied,
            cursor: 0,
        })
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
    /// `slot.step_index() >= step_index` from a rolled-back predicted branch without allocating
    /// and rewinding the write cursor so earlier valid history is preserved (ADR-0014).
    #[inline]
    pub fn capture_slot_for_step(&mut self, step_index: u64) -> &mut S {
        self.truncate_from(step_index);
        self.next_capture_slot()
    }

    /// Marks all snapshots strictly newer than `step_index` as unoccupied while preserving heap
    /// capacities and rewinding the write cursor immediately past the newest surviving snapshot
    /// (call right after rolling back to `step_index`, ADR-0014).
    #[inline]
    pub fn truncate_after(&mut self, step_index: u64) {
        for (slot, used) in self.slots.iter().zip(self.occupied.iter_mut()) {
            if *used && slot.step_index() > step_index {
                *used = false;
            }
        }
        self.rewind_cursor_to_newest();
    }

    #[inline]
    fn truncate_from(&mut self, step_index: u64) {
        for (slot, used) in self.slots.iter().zip(self.occupied.iter_mut()) {
            if *used && slot.step_index() >= step_index {
                *used = false;
            }
        }
        self.rewind_cursor_to_newest();
    }

    #[inline]
    fn rewind_cursor_to_newest(&mut self) {
        let len = self.slots.len();
        for offset in 1..=len {
            let idx = (self.cursor + len - offset) % len;
            if self.occupied[idx] {
                self.cursor = (idx + 1) % len;
                return;
            }
        }
        self.cursor = 0;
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
    fn impossible_capacity_is_fallible() {
        assert!(matches!(
            RollbackRing::<DummySnap>::try_with_capacity(usize::MAX),
            Err(PhysicsError::CapacityExceeded)
        ));
    }
    #[test]
    fn rollback_ring_reuses_slots_and_evicts_oldest() {
        let mut ring = RollbackRing::<DummySnap>::try_with_capacity(3).unwrap();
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
        assert_eq!(ring.find_step(3).unwrap().data, [3]);
        assert_eq!(ring.find_step(4).unwrap().data, [444]);
    }

    #[test]
    fn rollback_ring_rewind_twice_preserves_earlier_history() {
        let mut ring = RollbackRing::<DummySnap>::try_with_capacity(16).unwrap();
        for step in 0..16u64 {
            let slot = ring.capture_slot_for_step(step);
            slot.step = step;
            slot.data.clear();
            slot.data.push(step as u32);
        }
        // Rewind to tick 7 and replay ticks 8..15: ticks 0..=7 must NOT be evicted!
        ring.truncate_after(7);
        for step in 8..16u64 {
            let slot = ring.capture_slot_for_step(step);
            slot.step = step;
            slot.data.clear();
            slot.data.push(100 + step as u32);
        }
        for step in 0..=7u64 {
            assert_eq!(ring.find_step(step).unwrap().data, [step as u32]);
        }
        for step in 8..16u64 {
            assert_eq!(ring.find_step(step).unwrap().data, [100 + step as u32]);
        }
        // Second rewind back to tick 7 must still succeed!
        ring.truncate_after(7);
        assert_eq!(ring.find_step(7).unwrap().data, [7]);
        assert!(ring.find_step(8).is_none());

        // Step 0 recapture overwrites existing step 0 cleanly.
        let s0 = ring.capture_slot_for_step(0);
        s0.step = 0;
        s0.data.clear();
        s0.data.push(999);
        assert_eq!(ring.find_step(0).unwrap().data, [999]);
        assert!(ring.find_step(1).is_none());
    }
}
