//! Borrowed query inputs and immutable publications share every traversal.
use super::*;

/// Immutable query inputs that may outlive the world or be read during a step.
/// Cloning shares all storage. A capture before sync uses the same pending-edit
/// fallback as a direct world query.
#[derive(Clone)]
pub struct ReadOnlyQuerySnapshot3d<P: WorldPos3 = Vec3> {
    /// Last published query epoch.
    pub epoch: u64,
    /// Publication point of that epoch.
    pub kind: QueryEpoch3d,
    dirty: bool,
    config: SolverConfig,
    awake: Arc<Bvh4Tree3d>,
    sleeping: Arc<Bvh4Tree3d>,
    static_tree: Arc<Bvh4Tree3d>,
    chunks: Arc<Chunks>,
    slots: PagedCowVec<BodySlot, 256>,
    shapes: PagedCowVec<ShapeSlot3d, 256>,
    ids: Arc<Ids>,
    cold: Arc<Sets<P>>,
    directory: Arc<SleepDirectory<P>>,
    awake_sims: Arc<Vec<BodySim3d<P>>>,
    #[cfg(feature = "articulation")]
    links: Arc<trees::LinkSnapshot<P>>,
}
pub(in crate::world) struct QueryContext3d<'a, P> {
    pub(in crate::world) s: QueryState<'a, P>,
    pub(super) dirty: bool,
    layers: [&'a Bvh4Tree3d; 3],
    #[cfg(feature = "articulation")]
    pub(in crate::world) links: trees::LinkView<'a, P>,
}
pub(in crate::world) struct QueryState<'a, P> {
    pub(in crate::world) config: SolverConfig,
    pub(super) chunks: &'a Chunks,
    pub(super) slots: &'a PagedCowVec<BodySlot, 256>,
    shapes: &'a PagedCowVec<ShapeSlot3d, 256>,
    pub(super) ids: &'a Ids,
    cold: &'a Sets<P>,
    directory: &'a SleepDirectory<P>,
    awake_sims: &'a [BodySim3d<P>],
}
impl<P: WorldPos3> QueryState<'_, P> {
    pub(super) fn slot(&self, id: BodyId) -> Res<BodySlot> {
        if !self.ids.body.is_valid(id.index, id.generation) {
            return Err(BAD);
        }
        self.slots.get(id.index as usize).copied().ok_or(BAD)
    }
    pub(super) fn shape(&self, id: ShapeId) -> Res<&ShapeSlot3d> {
        self.shapes
            .get(id.index as usize)
            .filter(|s| s.id == id && !id.is_null())
            .ok_or(BAD)
    }
    pub(super) fn by_index(&self, i: u32) -> &ShapeSlot3d {
        self.shapes.get(i as usize).expect("live proxy")
    }
    pub(super) fn sim(&self, slot: BodySlot) -> &BodySim3d<P> {
        let i = slot.local_index as usize;
        match slot.set_index {
            SET_AWAKE => &self.awake_sims[i],
            SET_DISABLED => &self.cold.disabled_set.sims[i],
            SET_STATIC => &self.cold.static_set.sims[i],
            k => {
                &self.directory[(k - FIRST_SLEEPING_SET) as usize]
                    .as_ref()
                    .expect("live island")
                    .bodies[i]
            }
        }
    }
    pub(super) fn bounds(&self, sh: &ShapeSlot3d) -> Aabb3 {
        proxy_bounds(
            self.sim(
                *self
                    .slots
                    .get(sh.owner.index as usize)
                    .expect("shape owner"),
            ),
            sh.data(),
            self.config.speculative_distance,
        )
    }
}
impl<P: WorldPos3> QueryContext3d<'_, P> {
    pub(super) fn trees(&self, f: QueryFilter3d) -> impl Iterator<Item = &Bvh4Tree3d> {
        self.layers
            .into_iter()
            .zip([6, 4, 1])
            .filter_map(move |(tree, mask)| (f.body_types & mask != 0).then_some(tree))
    }
    pub(super) fn planes(&self, f: QueryFilter3d) -> &[ShapeId] {
        if f.body_types & 1 == 0 {
            &[]
        } else {
            &self.s.ids.planes
        }
    }
    fn shape_owner(&self, id: ShapeId) -> Option<BodyId> {
        #[cfg(feature = "articulation")]
        if id.generation & 1 == 0 {
            return self.links.owner(id);
        }
        Some(self.s.shape(id).ok()?.owner)
    }
}
impl<P: WorldPos3> World3dCore<P> {
    pub(in crate::world) fn query_context(&self) -> QueryContext3d<'_, P> {
        let s = &self.s;
        QueryContext3d {
            dirty: self.dirty,
            layers: [
                self.layers.awake.committed(),
                self.layers.sleeping.committed(),
                self.layers.static_tree.committed(),
            ],
            s: QueryState {
                config: s.config,
                chunks: &s.chunks,
                slots: &s.slots,
                shapes: &s.shapes,
                ids: &s.ids,
                cold: &s.cold,
                directory: s.sets.sleeping_directory(),
                awake_sims: &s.sets.awake_set.sims,
            },
            #[cfg(feature = "articulation")]
            links: trees::LinkView::Live(&s.trees),
        }
    }
    /// Resolve a rigid owner or an articulation callback body by shape handle.
    pub fn shape_owner(&self, id: ShapeId) -> Option<BodyId> {
        self.query_context().shape_owner(id)
    }
    /// Share the published trees and cold pages, copying only awake simulations and link poses.
    pub fn capture_query_snapshot(&self) -> ReadOnlyQuerySnapshot3d<P> {
        let mut awake_sims: Arc<Vec<BodySim3d<P>>> = Arc::default();
        #[cfg(feature = "articulation")]
        let mut links: Arc<trees::LinkSnapshot<P>> = Arc::default();
        let s = &self.s;
        Arc::make_mut(&mut awake_sims).clone_from(&s.sets.awake_set.sims);
        #[cfg(feature = "articulation")]
        Arc::make_mut(&mut links).capture(&s.trees);
        ReadOnlyQuerySnapshot3d {
            epoch: self.epoch,
            kind: self.epoch_kind,
            dirty: self.dirty,
            config: s.config,
            awake: self.layers.awake.snapshot(),
            sleeping: self.layers.sleeping.snapshot(),
            static_tree: self.layers.static_tree.snapshot(),
            chunks: s.chunks.clone(),
            slots: s.slots.clone(),
            shapes: s.shapes.clone(),
            ids: s.ids.clone(),
            cold: s.cold.clone(),
            directory: s.sets.sleeping_directory().clone(),
            awake_sims,
            #[cfg(feature = "articulation")]
            links,
        }
    }
    /// Reuse the awake vector when no reader holds the previous publication.
    pub fn capture_query_snapshot_into(&self, out: &mut ReadOnlyQuerySnapshot3d<P>) {
        let s = &self.s;
        Arc::make_mut(&mut out.awake_sims).clone_from(&s.sets.awake_set.sims);
        #[cfg(feature = "articulation")]
        Arc::make_mut(&mut out.links).capture(&s.trees);
        out.epoch = self.epoch;
        out.kind = self.epoch_kind;
        out.dirty = self.dirty;
        out.config = s.config;
        out.awake = self.layers.awake.snapshot();
        out.sleeping = self.layers.sleeping.snapshot();
        out.static_tree = self.layers.static_tree.snapshot();
        out.chunks = s.chunks.clone();
        out.slots = s.slots.clone();
        out.shapes = s.shapes.clone();
        out.ids = s.ids.clone();
        out.cold = s.cold.clone();
        out.directory = s.sets.sleeping_directory().clone();
    }
}
impl<P: WorldPos3> ReadOnlyQuerySnapshot3d<P> {
    /// Resolve the captured owner, even after the live handle has been retired.
    pub fn shape_owner(&self, id: ShapeId) -> Option<BodyId> {
        self.query_context().shape_owner(id)
    }
    pub(super) fn query_context(&self) -> QueryContext3d<'_, P> {
        QueryContext3d {
            dirty: self.dirty,
            layers: [&self.awake, &self.sleeping, &self.static_tree],
            s: QueryState {
                config: self.config,
                chunks: &self.chunks,
                slots: &self.slots,
                shapes: &self.shapes,
                ids: &self.ids,
                cold: &self.cold,
                directory: &self.directory,
                awake_sims: &self.awake_sims,
            },
            #[cfg(feature = "articulation")]
            links: trees::LinkView::Frozen(&self.links),
        }
    }
}
