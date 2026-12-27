//! Unified 64-bit generational handles and deterministic min-heap `IdPool` (ADR-0004).

#![warn(missing_docs)]
use crate::error::PhysicsError;
use core::sync::atomic::{AtomicU64, Ordering};

use alloc::collections::BinaryHeap;
use alloc::vec::Vec;
use core::cmp::Reverse;

// Execution-local cache identity only. Never serialize it or use it for simulation ordering.
static NEXT_VERSION: AtomicU64 = AtomicU64::new(1);

/// Stable child handle within a mutable compound shape.
///
/// Reusing a vacant slot advances its odd live generation so stale handles are rejected.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Ord, PartialOrd, Hash)]
#[repr(C)]
pub struct CompoundChildId {
    /// Local slot index.
    pub index: u32,
    /// Odd live generation.
    pub generation: u32,
}

const _: () = {
    use ::core::mem::{align_of, offset_of, size_of};
    assert!(size_of::<CompoundChildId>() == 8);
    assert!(align_of::<CompoundChildId>() == 4);
    assert!(offset_of!(CompoundChildId, index) == 0);
    assert!(offset_of!(CompoundChildId, generation) == 4);
};

/// Deterministic slot allocator reusing freed indices in strictly ascending order.
///
/// Never shrinks `next_index`, eliminating cross-peer LIFO freelist drift across rollback ticks.
#[derive(Clone, Debug, Default)]
pub struct IdPool {
    epoch: u64,
    version_id: u64,
    retired: usize,
    next_index: u32,
    free_heap: BinaryHeap<Reverse<u32>>,
    generations: Vec<u32>,
}

impl IdPool {
    /// Creates an empty deterministic ID pool.
    #[inline]
    pub fn new() -> Self {
        Self::default()
    }

    fn fresh_version() -> u64 {
        let mut cur = NEXT_VERSION.load(Ordering::Relaxed);
        loop {
            let Some(next) = cur.checked_add(1) else {
                return u64::MAX;
            };
            match NEXT_VERSION.compare_exchange_weak(
                cur,
                next,
                Ordering::Relaxed,
                Ordering::Relaxed,
            ) {
                Ok(prev) => return prev,
                Err(actual) => cur = actual,
            }
        }
    }

    /// Number of successful mutations on this branch.
    pub fn epoch(&self) -> u64 {
        self.epoch
    }
    fn changed(&mut self) {
        self.epoch = self.epoch.wrapping_add(1);
        // Saturation disables the shortcut permanently instead of reusing an identity.
        self.version_id = Self::fresh_version();
    }

    /// Reconstructs a pool from its persisted epoch and generation table.
    /// Runtime cache identity and the derived free heap are deliberately rebuilt locally.
    pub fn from_binary(epoch: u64, generations: &[u32]) -> Result<Self, PhysicsError> {
        if generations.len() > u32::MAX as usize {
            return Err(PhysicsError::CapacityExceeded);
        }
        let mut free_heap = BinaryHeap::new();
        let mut retired = 0usize;
        for (index, &generation) in generations.iter().enumerate() {
            if generation == 0 {
                retired = retired
                    .checked_add(1)
                    .ok_or(PhysicsError::CapacityExceeded)?;
            } else if generation & 1 == 0 {
                free_heap.push(Reverse(
                    u32::try_from(index).map_err(|_| PhysicsError::CapacityExceeded)?,
                ));
            }
        }
        Ok(Self {
            epoch,
            version_id: Self::fresh_version(),
            retired,
            next_index: u32::try_from(generations.len())
                .map_err(|_| PhysicsError::CapacityExceeded)?,
            free_heap,
            generations: generations.to_vec(),
        })
    }

    /// Next slot without consuming an ID, for dense storage preflight.
    pub fn next_slot(&self) -> usize {
        self.free_heap.peek().map_or(self.next_index, |x| x.0) as usize
    }
    /// Allocates the lowest available live slot or reports capacity exhaustion without mutation.
    pub fn try_alloc(&mut self) -> Result<(u32, u32), PhysicsError> {
        let pair = if let Some(Reverse(index)) = self.free_heap.pop() {
            let generation = &mut self.generations[index as usize];
            *generation += 1; // Every free generation is even.
            (index, *generation)
        } else {
            let index = self.next_index;
            let next = index.checked_add(1).ok_or(PhysicsError::CapacityExceeded)?;
            self.generations
                .try_reserve(1)
                .map_err(|_| PhysicsError::CapacityExceeded)?;
            self.generations.push(1);
            self.next_index = next;
            (index, 1)
        };
        self.changed();
        Ok(pair)
    }

    /// Frees a live `(index, generation)` slot, advancing its generation to the next even (dead)
    /// sentinel so double-free and fabricated freed-slot generations are both rejected.
    ///
    /// Returns `false` if the handle is stale, already freed, or out of bounds.
    pub fn free(&mut self, index: u32, generation: u32) -> bool {
        if (generation & 1) == 0 {
            return false;
        }
        let Some(slot_gen) = self.generations.get_mut(index as usize) else {
            return false;
        };
        if *slot_gen != generation {
            return false;
        }
        // Zero permanently retires an exhausted slot. Never reissue generation one.
        *slot_gen = slot_gen.checked_add(1).unwrap_or(0);
        if *slot_gen == 0 {
            self.retired += 1;
        } else {
            self.free_heap.push(Reverse(index));
        }
        self.changed();
        true
    }

    /// Returns `true` if `(index, generation)` currently names a live allocation.
    #[inline]
    pub fn is_valid(&self, index: u32, generation: u32) -> bool {
        (generation & 1) == 1
            && self
                .generations
                .get(index as usize)
                .is_some_and(|&slot_gen| slot_gen == generation)
    }

    /// Number of currently allocated slots.
    #[inline]
    pub fn live_count(&self) -> usize {
        self.next_index as usize - self.free_heap.len() - self.retired
    }

    /// High-water mark of ever-allocated slots (`generations.len()`).
    #[inline]
    pub fn high_water_mark(&self) -> usize {
        self.generations.len()
    }

    /// Returns the stored generation for `index`, if within the allocated range.
    #[inline]
    pub fn generation_of(&self, index: u32) -> Option<u32> {
        self.generations.get(index as usize).copied()
    }

    /// Returns the raw generations slice for canonical snapshot hashing.
    #[inline]
    pub fn generations(&self) -> &[u32] {
        &self.generations
    }

    /// Copies this pool in-place into `dst` without heap allocations when `dst` is already warmed.
    pub fn copy_into(&self, dst: &mut Self) {
        if self.version_id != u64::MAX
            && self.version_id == dst.version_id
            && self.epoch == dst.epoch
        {
            return;
        }
        dst.retired = self.retired;
        dst.epoch = self.epoch;
        dst.version_id = self.version_id;
        dst.next_index = self.next_index;
        dst.generations.clear();
        dst.generations.extend_from_slice(&self.generations);
        dst.free_heap.clear();
        dst.free_heap.extend(self.free_heap.iter().copied());
    }
}

macro_rules! define_handle {
    ($name:ident, $doc:expr) => {
        #[doc = $doc]
        #[repr(C)]
        #[derive(Copy, Clone, Debug, Default, Eq, PartialEq, Ord, PartialOrd, Hash)]
        pub struct $name {
            /// Dense slot index.
            pub index: u32,
            /// Monotonic 32-bit generation (`0` denotes a null handle).
            pub generation: u32,
        }

        const _: () = {
            use core::mem::{align_of, offset_of, size_of};
            assert!(size_of::<$name>() == 8);
            assert!(align_of::<$name>() == 4);
            assert!(offset_of!($name, index) == 0);
            assert!(offset_of!($name, generation) == 4);
        };
        impl $name {
            /// Null sentinel handle (`generation == 0`).
            pub const NULL: Self = Self {
                index: 0,
                generation: 0,
            };

            /// Constructs a handle from raw `(index, generation)`.
            #[inline(always)]
            pub const fn from_raw(index: u32, generation: u32) -> Self {
                Self { index, generation }
            }

            /// Returns `true` if this handle is the null sentinel.
            #[inline(always)]
            pub const fn is_null(self) -> bool {
                self.generation == 0
            }

            /// Packs `(index, generation)` into a canonically ordered `u64` key.
            #[inline(always)]
            pub const fn raw(self) -> u64 {
                ((self.index as u64) << 32) | (self.generation as u64)
            }
        }
    };
}

define_handle!(BodyId, "Unified opaque handle to a rigid body (ADR-0004).");
define_handle!(
    ShapeId,
    "Opaque handle to a shape attached to a body (ADR-0004)."
);
define_handle!(ContactId, "Opaque handle to a persistent contact entry.");
define_handle!(JointId, "Opaque handle to a constraint or joint.");

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn min_heap_reuse_is_independent_of_free_order() {
        let mut a = IdPool::new();
        let mut b = IdPool::new();
        let ids_a: Vec<_> = (0..4).map(|_| a.try_alloc().unwrap()).collect();
        let ids_b: Vec<_> = (0..4).map(|_| b.try_alloc().unwrap()).collect();

        // Free in opposite orders: {3, 1} vs {1, 3}.
        assert!(a.free(ids_a[3].0, ids_a[3].1));
        assert!(a.free(ids_a[1].0, ids_a[1].1));
        assert!(b.free(ids_b[1].0, ids_b[1].1));
        assert!(b.free(ids_b[3].0, ids_b[3].1));

        assert!(!a.is_valid(ids_a[1].0, ids_a[1].1));
        // Freed generation (`2`) must never validate as live or accept a second `free`.
        assert!(!a.is_valid(ids_a[1].0, 2));
        assert!(!a.free(ids_a[1].0, 2));
        assert!(!a.free(ids_a[1].0, ids_a[1].1));
        assert_eq!(a.try_alloc().unwrap(), (1, 3));
        assert_eq!(b.try_alloc().unwrap(), (1, 3));
        assert_eq!(a.try_alloc().unwrap(), (3, 3));
        assert_eq!(b.try_alloc().unwrap(), (3, 3));
        assert_eq!(a.live_count(), 4);
    }

    #[test]
    fn diverged_versions_and_generation_retirement() {
        let mut a = IdPool::new();
        a.try_alloc().unwrap();
        a.try_alloc().unwrap();
        let mut b = a.clone();
        a.free(0, 1);
        b.free(1, 1);
        assert_eq!(a.epoch(), b.epoch());
        a.copy_into(&mut b);
        assert_eq!(b.try_alloc().unwrap(), (0, 3));
        b.generations[0] = u32::MAX;
        assert!(b.free(0, u32::MAX));
        assert_eq!(b.live_count(), 1);
        assert_eq!(b.try_alloc().unwrap(), (2, 1));
        b.next_index = u32::MAX;
        assert_eq!(b.try_alloc(), Err(PhysicsError::CapacityExceeded));
    }
}
