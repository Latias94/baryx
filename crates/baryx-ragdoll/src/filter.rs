use crate::{RagdollAsset3d, RagdollInstance3d};
use baryx_3d::{BodyId, PureParallelContactFilter, ShapeId};

/// Read-only view of a pool's generational body index and live detachments.
#[derive(Clone, Copy)]
pub struct RagdollCollisionFilter<'a> {
    asset: &'a RagdollAsset3d,
    slots: &'a [RagdollInstance3d],
    index: &'a [(BodyId, usize, usize)],
}
impl<'a> RagdollCollisionFilter<'a> {
    pub(crate) fn new(
        asset: &'a RagdollAsset3d,
        slots: &'a [RagdollInstance3d],
        index: &'a [(BodyId, usize, usize)],
    ) -> Self {
        Self {
            asset,
            slots,
            index,
        }
    }
    fn find(&self, body: BodyId) -> Option<(usize, usize)> {
        let i = self
            .index
            .binary_search_by_key(&body.index, |e| e.0.index)
            .ok()?;
        let (id, slot, bone) = self.index[i];
        (id == body).then_some((slot, bone))
    }
    /// Foreign and recycled bodies pass through unchanged.
    pub fn should_collide_bodies(&self, first: BodyId, second: BodyId) -> bool {
        let (Some((s, a)), Some((t, b))) = (self.find(first), self.find(second)) else {
            return true;
        };
        s != t
            || self
                .asset
                .disabled_pairs()
                .binary_search(&(a.min(b), a.max(b)))
                .is_err()
            || self.slots[s]
                .state
                .is_separated_by_detachment(self.asset.bones(), a, b)
    }
}
impl PureParallelContactFilter for RagdollCollisionFilter<'_> {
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
