use alloc::vec::Vec;
use baryx_3d::{BodyId, PureParallelContactFilter, ShapeId};

/// A pure contact predicate keyed by full generational body IDs, not collision layers.
///
/// The filter includes all pool slots, even parked ones. Its lookups are allocation-free,
/// symmetric, and do not lock or consult the rollback state.
#[derive(Clone, Debug, Default)]
pub struct RagdollCollisionFilter {
    pairs: Vec<(BodyId, BodyId)>,
}

impl RagdollCollisionFilter {
    /// Creates an empty filter, allowing all contacts.
    pub fn new() -> Self {
        Self::default()
    }

    /// Adds another pool's precomputed pairs. Call during setup, not from a step callback.
    pub fn include(&mut self, other: &Self) {
        self.pairs.extend_from_slice(&other.pairs);
        self.pairs.sort_unstable();
        self.pairs.dedup();
    }

    /// Tests a pair of bodies without allocating or consulting world state.
    pub fn should_collide_bodies(&self, first: BodyId, second: BodyId) -> bool {
        self.pairs.binary_search(&ordered(first, second)).is_err()
    }

    pub(crate) fn from_pairs(pairs: impl Iterator<Item = (BodyId, BodyId)>) -> Self {
        let mut pairs: Vec<_> = pairs
            .map(|(first, second)| ordered(first, second))
            .collect();
        pairs.sort_unstable();
        Self { pairs }
    }
}

fn ordered(first: BodyId, second: BodyId) -> (BodyId, BodyId) {
    (first.min(second), first.max(second))
}

impl PureParallelContactFilter for RagdollCollisionFilter {
    fn should_collide(
        &self,
        _: ShapeId,
        first: BodyId,
        _: u64,
        _: ShapeId,
        second: BodyId,
        _: u64,
    ) -> bool {
        self.should_collide_bodies(first, second)
    }
}
