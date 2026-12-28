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
    pending: Arc<Vec<u32>>,
    config: SolverConfig,
    awake: Arc<Bvh4Tree3d>,
    sleeping: Arc<Bvh4Tree3d>,
    static_tree: Arc<Bvh4Tree3d>,
    chunks: Arc<Chunks>,
    slots: PagedCowVec<BodySlot, 256>,
    shapes: PagedCowVec<ShapeSlot3d, 256>,
    ids: Arc<Ids>,
    cold: ColdSets<P>,
    directory: Arc<SleepDirectory<P>>,
    // Drop after the directories so the next writer can reclaim the last reader's pages.
    publication: Option<Arc<()>>,
    awake_sims: Arc<Vec<BodySim3d<P>>>,
    #[cfg(feature = "articulation")]
    links: Arc<trees::LinkSnapshot<P>>,
}
pub(in crate::world) struct QueryContext3d<'a, P> {
    pub(in crate::world) s: QueryState<'a, P>,
    pub(super) dirty: bool,
    layers: [&'a Bvh4Tree3d; 3],
    pending: &'a [u32],
    live: Option<(&'a SpatialLayers3d, &'a [Option<DynamicProxyId>])>,
    #[cfg(feature = "articulation")]
    pub(in crate::world) links: trees::LinkView<'a, P>,
}
pub(in crate::world) struct QueryState<'a, P> {
    pub(in crate::world) config: SolverConfig,
    pub(super) chunks: &'a Chunks,
    pub(super) slots: &'a PagedCowVec<BodySlot, 256>,
    shapes: &'a PagedCowVec<ShapeSlot3d, 256>,
    pub(super) ids: &'a Ids,
    cold: &'a ColdSets<P>,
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
        #[cfg(test)]
        BOUNDS_READS.set(BOUNDS_READS.get() + 1);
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
    pub(super) fn pending_ids(&self) -> impl Iterator<Item = u32> + '_ {
        self.pending
            .iter()
            .copied()
            .chain(self.live.into_iter().flat_map(|(l, _)| {
                l.awake
                    .pending_leaf_ids()
                    .chain(l.sleeping.pending_leaf_ids())
                    .chain(l.static_tree.pending_leaf_ids())
            }))
    }
    pub(super) fn committed_shape(&self, i: u32) -> Option<&ShapeSlot3d> {
        let sh = self.s.shapes.get(i as usize)?;
        if self.dirty {
            if sh.proxy_owner == ProxyOwner::Disabled {
                return None;
            }
            if let Some((layers, proxies)) = self.live {
                if layers
                    .tree(sh.proxy_owner)
                    .proxy((*proxies.get(i as usize)?)?)?
                    .moved
                {
                    return None;
                }
            } else if self.pending.binary_search(&i).is_ok() {
                return None;
            }
        }
        Some(sh)
    }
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
            pending: &[],
            live: self.dirty.then_some((&self.layers, &self.proxies_by_shape)),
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
    fn capture_pending(&self, out: &mut Vec<u32>) {
        out.clear();
        if self.dirty {
            out.extend(self.query_context().pending_ids());
            out.sort_unstable();
        }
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
        let mut pending = Vec::new();
        self.capture_pending(&mut pending);
        ReadOnlyQuerySnapshot3d {
            pending: Arc::new(pending),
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
            publication: self.pools.publications.current().cloned(),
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
        self.capture_pending(Arc::make_mut(&mut out.pending));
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
        out.publication = self.pools.publications.current().cloned();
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
            pending: &self.pending,
            live: None,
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

// A read-only capture cannot return storage to the mutable rollback pools.
// Pin its directories on the first subsequent write, then reclaim them when
// the last publication of that generation has been dropped or overwritten.
#[derive(Default)]
pub(in crate::world) struct QueryPublications<P> {
    available: Vec<Arc<()>>,
    retired: Vec<QueryRoots<P>>,
}
struct QueryRoots<P> {
    readers: Arc<()>,
    slots: PagedCowVec<BodySlot, 256>,
    shapes: PagedCowVec<ShapeSlot3d, 256>,
    directory: Arc<SleepDirectory<P>>,
}
impl<P> QueryPublications<P> {
    fn current(&self) -> Option<&Arc<()>> {
        self.available.first()
    }
    pub(in crate::world) fn reserve(&mut self, count: usize) -> Res {
        reserve(&mut self.retired, count)?;
        reserve(&mut self.available, count)?;
        while self.available.len() + self.retired.len() < count {
            self.available.push(Arc::new(()));
        }
        Ok(())
    }
}
impl<P: WorldPos3> World3dCore<P> {
    pub(in crate::world) fn prepare_query_write(&mut self) {
        let pools = &mut self.pools;
        let publications = &mut pools.publications;
        for i in (0..publications.retired.len()).rev() {
            if Arc::strong_count(&publications.retired[i].readers) != 1 {
                continue;
            }
            let old = publications.retired.swap_remove(i);
            old.slots.recycle_into(&mut pools.cow.body);
            old.shapes.recycle_into(&mut pools.cow.shape);
            let mut directory = old.directory;
            if let Some(entries) = Arc::get_mut(&mut directory) {
                for slab in entries.drain(..).flatten() {
                    if pools.sleep.len() < pools.sleep.capacity() && Arc::strong_count(&slab) == 1 {
                        pools.sleep.push(slab);
                    }
                }
                if entries.capacity() > 0 && pools.roots.len() < pools.roots.capacity() {
                    pools.roots.push(directory);
                }
            }
            publications.available.push(old.readers);
        }
        if publications
            .current()
            .is_some_and(|r| Arc::strong_count(r) > 1)
        {
            let readers = publications.available.swap_remove(0);
            publications.retired.push(QueryRoots {
                readers,
                slots: self.s.slots.clone(),
                shapes: self.s.shapes.clone(),
                directory: self.s.sets.sleeping_directory().clone(),
            });
        }
    }
}

#[cfg(test)]
extern crate std;
#[cfg(test)]
std::thread_local! {static BOUNDS_READS: ::core::cell::Cell<usize>=const{::core::cell::Cell::new(0)};}
#[test]
fn dirty_query_only_visits_changed_proxies() {
    let mut w = World3d::new();
    let mut last = BodyId::NULL;
    for i in 1..=256 {
        last = w
            .create_body(BodyDesc3d::static_at(Vec3::X * (i as f32 * 4.)))
            .unwrap();
        w.attach_shape(
            last,
            ShapeDesc3d::new(Shape3d::Sphere(Sphere3d::try_new(0.5).unwrap())),
        )
        .unwrap();
    }
    w.sync_queries().unwrap();
    w.sync_body_transform(last, Vec3::ZERO, Quat::IDENTITY, false)
        .unwrap();
    let snapshot = w.capture_query_snapshot();
    let mut out = Vec::new();
    BOUNDS_READS.set(0);
    for q in [w.query_context(), snapshot.query_context()] {
        q.query_aabb(
            Aabb3::new(-Vec3::ONE, Vec3::ONE),
            QueryFilter3d::ALL,
            &mut out,
        )
        .unwrap();
        assert_eq!(out.len(), 1);
    }
    assert!(BOUNDS_READS.get() <= 2, "{}", BOUNDS_READS.get());
}
