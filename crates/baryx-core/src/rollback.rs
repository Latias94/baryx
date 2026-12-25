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
    /// Occupied slot indices in capture order (oldest at index 0, newest at the back).
    live: Vec<usize>,
    /// Unoccupied slot indices ready for immediate reuse without evicting live history.
    free: Vec<usize>,
}

impl<S: RollbackSnapshot> RollbackRing<S> {
    /// Allocates a ring buffer holding up to `capacity` pre-allocated snapshots (`>= 1`).
    pub fn try_with_capacity(capacity: usize) -> Result<Self, PhysicsError> {
        let cap = capacity.max(1);
        core::alloc::Layout::array::<S>(cap).map_err(|_| PhysicsError::CapacityExceeded)?;
        core::alloc::Layout::array::<usize>(cap).map_err(|_| PhysicsError::CapacityExceeded)?;
        let mut slots = Vec::new();
        let mut live = Vec::new();
        let mut free = Vec::new();
        slots
            .try_reserve_exact(cap)
            .map_err(|_| PhysicsError::CapacityExceeded)?;
        live.try_reserve_exact(cap)
            .map_err(|_| PhysicsError::CapacityExceeded)?;
        free.try_reserve_exact(cap)
            .map_err(|_| PhysicsError::CapacityExceeded)?;
        slots.resize_with(cap, S::default);
        free.extend((0..cap).rev());
        Ok(Self { slots, live, free })
    }

    /// Ring capacity in snapshots.
    #[inline(always)]
    pub fn capacity(&self) -> usize {
        self.slots.len()
    }

    /// Acquires the next reusable snapshot slot in place without allocating.
    ///
    /// Prefer [`Self::capture_slot_for_step`] (or [`Self::capture_slot_for_step_with`]) when
    /// re-simulating after a rollback so stale future predictions for the same tick are
    /// overwritten cleanly.
    #[inline]
    pub fn next_capture_slot(&mut self) -> &mut S {
        self.next_capture_slot_with(|_| {})
    }

    /// Acquires the next reusable snapshot slot in place without allocating, passing any
    /// evicted live slot to `recycle` before returning it so CoW pages can be released back
    /// to the owning world immediately.
    #[inline]
    pub fn next_capture_slot_with(&mut self, mut recycle: impl FnMut(&mut S)) -> &mut S {
        let idx = if let Some(idx) = self.free.pop() {
            idx
        } else {
            let evicted = self.live.remove(0);
            recycle(&mut self.slots[evicted]);
            evicted
        };
        self.live.push(idx);
        &mut self.slots[idx]
    }

    /// Acquires a reusable slot for `step_index`, invalidating any stale entries with
    /// `slot.step_index() >= step_index` from a rolled-back predicted branch without allocating
    /// while preserving all earlier valid history (ADR-0014).
    #[inline]
    pub fn capture_slot_for_step(&mut self, step_index: u64) -> &mut S {
        self.capture_slot_for_step_with(step_index, |_| {})
    }

    /// Acquires a reusable slot for `step_index`, passing every invalidated entry
    /// (`slot.step_index() >= step_index`) and any evicted oldest live slot to `recycle`
    /// without allocating.
    #[inline]
    pub fn capture_slot_for_step_with(
        &mut self,
        step_index: u64,
        mut recycle: impl FnMut(&mut S),
    ) -> &mut S {
        self.truncate_from_with(step_index, &mut recycle);
        self.next_capture_slot_with(recycle)
    }

    /// Marks all snapshots strictly newer than `step_index` as unoccupied while preserving heap
    /// capacities (call right after rolling back to `step_index`, ADR-0014).
    #[inline]
    pub fn truncate_after(&mut self, step_index: u64) {
        self.truncate_after_with(step_index, |_| {});
    }

    /// Marks all snapshots strictly newer than `step_index` as unoccupied and passes each
    /// invalidated slot to `recycle` so shared CoW pages are returned to the owning world
    /// immediately while keeping snapshot heap buffers warm.
    #[inline]
    pub fn truncate_after_with(&mut self, step_index: u64, mut recycle: impl FnMut(&mut S)) {
        let mut write = 0usize;
        for read in 0..self.live.len() {
            let idx = self.live[read];
            if self.slots[idx].step_index() > step_index {
                recycle(&mut self.slots[idx]);
                self.free.push(idx);
            } else {
                self.live[write] = idx;
                write += 1;
            }
        }
        self.live.truncate(write);
    }

    /// Marks all snapshots at or after `step_index` as unoccupied while preserving heap
    /// capacities.
    #[inline]
    pub fn truncate_from(&mut self, step_index: u64) {
        self.truncate_from_with(step_index, |_| {});
    }

    /// Marks all snapshots at or after `step_index` as unoccupied and passes each invalidated
    /// slot to `recycle` so shared CoW pages are returned immediately.
    #[inline]
    pub fn truncate_from_with(&mut self, step_index: u64, mut recycle: impl FnMut(&mut S)) {
        let mut write = 0usize;
        for read in 0..self.live.len() {
            let idx = self.live[read];
            if self.slots[idx].step_index() >= step_index {
                recycle(&mut self.slots[idx]);
                self.free.push(idx);
            } else {
                self.live[write] = idx;
                write += 1;
            }
        }
        self.live.truncate(write);
    }

    /// Finds the most recently captured snapshot matching `step_index` (scans backwards in
    /// capture order so re-simulated ticks always win over obsolete predicted slots).
    pub fn find_step(&self, step_index: u64) -> Option<&S> {
        for &idx in self.live.iter().rev() {
            if self.slots[idx].step_index() == step_index {
                return Some(&self.slots[idx]);
            }
        }
        None
    }

    /// Clears all occupancy markers while keeping all snapshot heap buffers warm.
    #[inline]
    pub fn clear(&mut self) {
        self.clear_with(|_| {});
    }

    /// Clears all occupancy markers and passes every previously live slot to `recycle` while
    /// keeping all snapshot heap buffers warm.
    #[inline]
    pub fn clear_with(&mut self, mut recycle: impl FnMut(&mut S)) {
        for idx in self.live.drain(..) {
            recycle(&mut self.slots[idx]);
        }
        self.free.clear();
        self.free.extend((0..self.slots.len()).rev());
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

    #[test]
    fn out_of_order_capture_and_truncate_uses_free_slot_and_preserves_newest_duplicate() {
        let mut ring = RollbackRing::<DummySnap>::try_with_capacity(3).unwrap();
        for (step, val) in [(1u64, 10u32), (3, 30), (2, 20)] {
            let slot = ring.next_capture_slot();
            slot.step = step;
            slot.data.clear();
            slot.data.push(val);
        }
        ring.truncate_after(2);
        assert_eq!(ring.find_step(1).unwrap().data, [10]);
        assert_eq!(ring.find_step(2).unwrap().data, [20]);
        assert!(ring.find_step(3).is_none());

        // Must reuse the freed slot 1 instead of overwriting live step 1.
        let slot = ring.capture_slot_for_step(3);
        slot.step = 3;
        slot.data.clear();
        slot.data.push(300);
        assert_eq!(ring.find_step(1).unwrap().data, [10]);
        assert_eq!(ring.find_step(2).unwrap().data, [20]);
        assert_eq!(ring.find_step(3).unwrap().data, [300]);

        // Duplicate step captured via `next_capture_slot` evicts oldest (step 1) and wins lookup.
        let dup = ring.next_capture_slot();
        dup.step = 2;
        dup.data.clear();
        dup.data.push(222);
        assert!(ring.find_step(1).is_none());
        assert_eq!(ring.find_step(2).unwrap().data, [222]);
        assert_eq!(ring.find_step(3).unwrap().data, [300]);
    }

    #[test]
    fn recycling_variants_release_cow_pages_on_truncate_clear_and_eviction() {
        use baryx_foundation::cow::{CowPagePool, PagedCowVec};

        #[derive(Default)]
        struct CowSnap {
            step: u64,
            cow: PagedCowVec<u32, 4>,
        }
        impl RollbackSnapshot for CowSnap {
            fn step_index(&self) -> u64 {
                self.step
            }
        }

        let mut live = PagedCowVec::<u32, 4>::new();
        live.try_resize_default(4).unwrap();
        let mut pool = CowPagePool::new();
        pool.try_reserve_pages(1).unwrap();
        pool.try_reserve_directories(2, live.page_count()).unwrap();

        let mut ring = RollbackRing::<CowSnap>::try_with_capacity(2).unwrap();
        // Capture tick 0.
        let s0 = ring.capture_slot_for_step(0);
        s0.step = 0;
        s0.cow.restore_from(&live);

        // Mutate using the single spare page and capture tick 1.
        *live.try_get_mut_pooled(0, &mut pool).unwrap().unwrap() = 7;
        let s1 = ring.capture_slot_for_step(1);
        s1.step = 1;
        s1.cow.restore_from(&live);

        // Roll back to tick 0 and recycle tick 1 immediately so the single spare page returns!
        live.restore_from_pooled(&ring.find_step(0).unwrap().cow, &mut pool);
        ring.truncate_after_with(0, |slot| {
            core::mem::take(&mut slot.cow).recycle_into(&mut pool);
        });
        assert!(ring.find_step(1).is_none());
        // Now mutating again under the 1-page hard budget MUST succeed (CA2-P1-1)!
        *live.try_get_mut_pooled(0, &mut pool).unwrap().unwrap() = 99;
        assert_eq!(live.get(0), Some(&99));

        // Capture tick 1 again, then clear_with releases everything cleanly.
        let s1b = ring.capture_slot_for_step_with(1, |slot| {
            core::mem::take(&mut slot.cow).recycle_into(&mut pool);
        });
        s1b.step = 1;
        s1b.cow.restore_from(&live);

        let mut recycled_steps = Vec::new();
        ring.clear_with(|slot| {
            recycled_steps.push(slot.step);
            core::mem::take(&mut slot.cow).recycle_into(&mut pool);
        });
        assert_eq!(recycled_steps, [0, 1]);
        assert!(ring.find_step(0).is_none());
        assert!(ring.find_step(1).is_none());

        // Evicting oldest live slot via `next_capture_slot_with` also invokes `recycle`,
        // and `truncate_from_with` recycles all slots >= threshold.
        for step in [10u64, 20] {
            let slot = ring.next_capture_slot();
            slot.step = step;
        }
        let mut evicted = Vec::new();
        let slot = ring.next_capture_slot_with(|s| evicted.push(s.step));
        slot.step = 30;
        assert_eq!(evicted, [10]);
        assert!(ring.find_step(10).is_none());

        let mut truncated = Vec::new();
        ring.truncate_from_with(20, |s| truncated.push(s.step));
        assert_eq!(truncated, [20, 30]);
        assert!(ring.find_step(20).is_none());
        assert!(ring.find_step(30).is_none());
    }
}
