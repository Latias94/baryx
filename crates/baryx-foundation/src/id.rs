//! Unified 64-bit generational handles and deterministic min-heap `IdPool` (ADR-0004).

use alloc::collections::BinaryHeap;
use alloc::vec::Vec;
use core::cmp::Reverse;

/// Deterministic slot allocator reusing freed indices in strictly ascending order.
///
/// Never shrinks `next_index`, eliminating cross-peer LIFO freelist drift across rollback ticks.
#[derive(Clone, Debug, Default)]
pub struct IdPool {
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

    /// Allocates the lowest available slot index paired with its non-zero 32-bit generation.
    pub fn alloc(&mut self) -> (u32, u32) {
        if let Some(Reverse(index)) = self.free_heap.pop() {
            let generation = self.generations[index as usize];
            (index, generation)
        } else {
            let index = self.next_index;
            self.next_index = self
                .next_index
                .checked_add(1)
                .expect("IdPool u32 index space exhausted");
            self.generations.push(1);
            (index, 1)
        }
    }

    /// Frees a live `(index, generation)` slot, advancing its generation monotonically.
    ///
    /// Returns `false` if the handle is stale or out of bounds.
    pub fn free(&mut self, index: u32, generation: u32) -> bool {
        let Some(slot_gen) = self.generations.get_mut(index as usize) else {
            return false;
        };
        if generation == 0 || *slot_gen != generation {
            return false;
        }
        *slot_gen = slot_gen
            .checked_add(1)
            .expect("IdPool u32 generation exhausted");
        self.free_heap.push(Reverse(index));
        true
    }

    /// Returns `true` if `(index, generation)` currently names a live allocation.
    #[inline]
    pub fn is_valid(&self, index: u32, generation: u32) -> bool {
        generation != 0
            && self
                .generations
                .get(index as usize)
                .is_some_and(|&slot_gen| slot_gen == generation)
    }

    /// Number of currently allocated slots.
    #[inline]
    pub fn live_count(&self) -> usize {
        self.next_index as usize - self.free_heap.len()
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
        let ids_a: Vec<_> = (0..4).map(|_| a.alloc()).collect();
        let ids_b: Vec<_> = (0..4).map(|_| b.alloc()).collect();

        // Free in opposite orders: {3, 1} vs {1, 3}.
        assert!(a.free(ids_a[3].0, ids_a[3].1));
        assert!(a.free(ids_a[1].0, ids_a[1].1));
        assert!(b.free(ids_b[1].0, ids_b[1].1));
        assert!(b.free(ids_b[3].0, ids_b[3].1));

        assert!(!a.is_valid(ids_a[1].0, ids_a[1].1));
        assert_eq!(a.alloc(), (1, 2));
        assert_eq!(b.alloc(), (1, 2));
        assert_eq!(a.alloc(), (3, 2));
        assert_eq!(b.alloc(), (3, 2));
        assert_eq!(a.live_count(), 4);
    }
}
