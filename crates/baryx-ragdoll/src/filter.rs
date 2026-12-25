use crate::{RagdollAsset3d, math::Res, state::SlotState};
use alloc::{sync::Arc, vec::Vec};
use baryx_3d::{BodyId, PhysicsError, PureParallelContactFilter, ShapeId};

/// A pure contact predicate keyed by full generational body IDs.
///
/// Includes parked slots. Clones share the immutable asset and the instance's existing
/// body handles. Queries neither allocate nor lock the rollback state, and automatically
/// re-enable collision across detached limb boundaries.
#[derive(Clone, Default)]
pub struct RagdollCollisionFilter {
    slots: Vec<Slot>,
}

impl core::fmt::Debug for RagdollCollisionFilter {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("RagdollCollisionFilter")
            .field("slot_count", &self.slots.len())
            .finish()
    }
}

#[derive(Clone)]
struct Slot {
    asset: RagdollAsset3d,
    bodies: Arc<[BodyId]>,
    state: Arc<SlotState>,
    low: u32,
    high: u32,
    prefix_high: u32,
}

impl Slot {
    fn bone(&self, body: BodyId) -> Option<usize> {
        // Fresh allocations are consecutive. Recycled handles can be in arbitrary order.
        let offset = (body.index - self.low) as usize;
        if self.bodies.get(offset) == Some(&body) {
            Some(offset)
        } else {
            self.bodies.iter().position(|&id| id == body)
        }
    }
}

impl RagdollCollisionFilter {
    /// Creates an empty filter, allowing all contacts.
    pub fn new() -> Self {
        Self::default()
    }

    /// Includes another pool's immutable slot records during setup.
    pub fn include(&mut self, other: &Self) {
        self.slots.extend_from_slice(&other.slots);
        self.index_slots();
    }

    /// Tests a pair of bodies without allocating or consulting world state.
    pub fn should_collide_bodies(&self, first: BodyId, second: BodyId) -> bool {
        let low = first.index.min(second.index);
        let high = first.index.max(second.index);
        let end = self.slots.partition_point(|slot| slot.low <= low);
        for slot in self.slots[..end].iter().rev() {
            // Overlapping ranges are possible after recycling. Stop once no earlier
            // range can contain both handles, even if this slot has a hole.
            if slot.prefix_high < high {
                break;
            }
            if slot.high >= high
                && let Some(a) = slot.bone(first)
                && let Some(b) = slot.bone(second)
                && slot
                    .asset
                    .disabled_pairs()
                    .binary_search(&(a.min(b), a.max(b)))
                    .is_ok()
            {
                return slot
                    .state
                    .is_separated_by_detachment(slot.asset.bones(), a, b);
            }
        }
        true
    }

    pub(crate) fn with_capacity(capacity: usize) -> Res<Self> {
        let mut slots = Vec::new();
        slots
            .try_reserve_exact(capacity)
            .map_err(|_| PhysicsError::CapacityExceeded)?;
        Ok(Self { slots })
    }

    pub(crate) fn add_slot(
        &mut self,
        asset: &RagdollAsset3d,
        bodies: &Arc<[BodyId]>,
        state: &Arc<SlotState>,
    ) {
        let mut low = u32::MAX;
        let mut high = 0;
        for body in bodies.iter() {
            low = low.min(body.index);
            high = high.max(body.index);
        }
        self.slots.push(Slot {
            asset: asset.clone(),
            bodies: bodies.clone(),
            state: state.clone(),
            low,
            high,
            prefix_high: high,
        });
    }

    pub(crate) fn index_slots(&mut self) {
        self.slots.sort_unstable_by_key(|slot| slot.low);
        let mut high = 0;
        for slot in &mut self.slots {
            high = high.max(slot.high);
            slot.prefix_high = high;
        }
    }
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
