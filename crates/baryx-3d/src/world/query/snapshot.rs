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
#[derive(Clone, Copy)]
pub(in crate::world) struct StaticQueryLeaf3d {
    pub(super) position: DVec3,
    pub(super) body: BodyId,
    pub(super) id: ShapeId,
    pub(super) half: Vec3,
    pub(super) radius: f32,
}
#[derive(Default)]
pub(in crate::world) struct StaticQueryCache3d {
    epoch: Option<u64>,
    leaves: Vec<Option<StaticQueryLeaf3d>>,
}
impl StaticQueryCache3d {
    pub(in crate::world) fn invalidate(&mut self) {
        self.epoch = None;
    }

    pub(in crate::world) fn reserve(&mut self, slots: usize) -> Res {
        rollback::reserve(&mut self.leaves, slots)
    }
}
impl<P: WorldPos3> World3dCore<P> {
    pub(in crate::world) fn publish_static_query(&mut self, next: u64) {
        if self.dirty {
            self.static_query.invalidate();
            return;
        }
        if self.static_query.epoch == Some(self.epoch) {
            self.static_query.epoch = Some(next);
            return;
        }
        let tree = self.layers.static_tree.committed();
        let leaves = &mut self.static_query.leaves;
        leaves.clear();
        let s = self.s.body_storage();
        for leaf in tree.leaves() {
            let i = leaf.leaf_id as usize;
            let Some(sh) = s.shapes.get(i) else {
                continue;
            };
            let Ok(slot) = s.slot(sh.owner) else {
                continue;
            };
            if slot.set_index != SET_STATIC || sh.data().local_transform != Transform3::IDENTITY {
                continue;
            }
            let b = s.sim(slot);
            let (half, radius) = match sh.data().shape.baked() {
                Shape3d::Box(bx) if b.rotation == Quat::IDENTITY => (bx.half_extents, 0.),
                Shape3d::Sphere(ball) if ball.center == Vec3::ZERO => (Vec3::ZERO, ball.radius),
                _ => continue,
            };
            if leaves.len() <= i {
                leaves.resize(i + 1, None);
            }
            leaves[i] = Some(StaticQueryLeaf3d {
                position: b.position.to_dvec3(),
                body: sh.owner,
                id: sh.id,
                half,
                radius,
            });
        }
        self.static_query.epoch = Some(next);
    }
}
pub(in crate::world) struct QueryContext3d<'a, P> {
    pub(super) static_leaves: &'a [Option<StaticQueryLeaf3d>],
    pub(in crate::world) s: BodyStorageView<'a, P>,
    pub(super) dirty: bool,
    layers: [&'a Bvh4Tree3d; 3],
    pending: &'a [u32],
    live: Option<(&'a SpatialLayers3d, &'a [Option<DynamicProxyId>])>,
    #[cfg(feature = "articulation")]
    pub(in crate::world) links: trees::LinkView<'a, P>,
}
impl<P: WorldPos3> BodyStorageView<'_, P> {
    pub(in crate::world) fn bounds(&self, sh: &ShapeSlot3d) -> Aabb3 {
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
    pub(super) fn static_only_tree(&self) -> Option<&Bvh4Tree3d> {
        (self.layers[0].node_count() == 0 && self.layers[1].node_count() == 0)
            .then_some(self.layers[2])
    }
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
    pub(super) fn trees(&self, f: QueryFilter3d<'_>) -> impl Iterator<Item = &Bvh4Tree3d> {
        self.layers
            .into_iter()
            .zip([6, 4, 1])
            .filter_map(move |(tree, mask)| {
                (f.body_types & mask != 0 && tree.node_count() != 0).then_some(tree)
            })
    }
    pub(super) fn planes(&self, f: QueryFilter3d<'_>) -> &[ShapeId] {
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
            static_leaves: if !self.dirty && self.static_query.epoch == Some(self.epoch) {
                &self.static_query.leaves
            } else {
                &[]
            },
            pending: &[],
            live: self.dirty.then_some((&self.layers, &self.proxies_by_shape)),
            layers: [
                self.layers.awake.committed(),
                self.layers.sleeping.committed(),
                self.layers.static_tree.committed(),
            ],
            s: s.body_storage(),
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
            static_leaves: &[],
            pending: &self.pending,
            live: None,
            layers: [&self.awake, &self.sleeping, &self.static_tree],
            s: BodyStorageView {
                config: self.config,
                chunks: &self.chunks,
                slots: &self.slots,
                shapes: &self.shapes,
                ids: &self.ids,
                cold: &self.cold,
                directory: &self.directory,
                sims: &self.awake_sims,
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

#[cfg(test)]
#[test]
fn static_overlap_rebinds_edits_reuse_and_restore() {
    let mut w = World3d::new();
    let rect = |r| Shape3d::Box(Box3d::try_new(Vec3::splat(r)).unwrap());
    let position = Vec3::X * 1.5;
    let b = w.create_body(BodyDesc3d::static_at(position)).unwrap();
    let id = w.attach_shape(b, ShapeDesc3d::new(rect(1.))).unwrap();
    let check = |w: &World3d, expected: &[ShapeId]| {
        let mut hits = Vec::new();
        w.overlap_shape(
            &rect(0.75),
            Transform3::IDENTITY,
            QueryFilter3d::ALL,
            &mut hits,
        )
        .unwrap();
        assert_eq!(hits, expected);
    };
    w.sync_queries().unwrap();
    check(&w, &[id]);
    let mut snapshot = World3dSnapshot::default();
    w.capture_snapshot(&mut snapshot);
    w.replace_shape(id, rect(0.25)).unwrap();
    check(&w, &[]);
    w.sync_queries().unwrap();
    check(&w, &[]);
    w.destroy_body(b).unwrap();
    w.sync_queries().unwrap();
    check(&w, &[]);
    let b = w.create_body(BodyDesc3d::static_at(position)).unwrap();
    let other = w.attach_shape(b, ShapeDesc3d::new(rect(1.))).unwrap();
    assert_eq!(id.index, other.index);
    assert_ne!(id, other);
    w.sync_queries().unwrap();
    check(&w, &[other]);
    w.restore_snapshot(&snapshot).unwrap();
    check(&w, &[id]);
    w.sync_queries().unwrap();
    check(&w, &[id]);
    w.set_shape_filter(id, CollisionFilter::NONE).unwrap();
    w.sync_queries().unwrap();
    check(&w, &[]);
}

#[test]
fn aborted_static_publication_cannot_alias_the_next_edit() {
    let mut w = World3d::new();
    let rect = |r| Shape3d::Box(Box3d::try_new(Vec3::splat(r)).unwrap());
    let b = w.create_body(BodyDesc3d::static_at(Vec3::X * 1.5)).unwrap();
    let id = w.attach_shape(b, ShapeDesc3d::new(rect(1.))).unwrap();
    let other = w.create_body(BodyDesc3d::dynamic_at(Vec3::X * 8.)).unwrap();
    w.attach_shape(other, ShapeDesc3d::new(rect(0.5))).unwrap();
    for sync in [false, true] {
        let epoch = w.sync_queries().unwrap().epoch;
        let abort = |w: &mut World3d| -> Res {
            w.replace_shape(id, rect(0.25))?;
            assert_eq!(w.sync_queries()?.epoch, epoch + 1);
            Err(PhysicsError::InvalidParameter)
        };
        let result = if sync {
            w.try_sync_transaction(abort)
        } else {
            w.try_core_transaction(&mut Default::default(), abort)
        };
        assert_eq!(result, Err(PhysicsError::InvalidParameter));
        assert_eq!(w.static_query.epoch, None);
        // An unrelated edit reuses the aborted epoch without touching static proxies.
        w.sync_body_transform(
            other,
            Vec3::X * if sync { 10. } else { 9. },
            Quat::IDENTITY,
            false,
        )
        .unwrap();
        assert_eq!(w.sync_queries().unwrap().epoch, epoch + 1);
        let snapshot = w.capture_query_snapshot();
        let mut live = Vec::new();
        let mut captured = Vec::new();
        w.overlap_shape(
            &rect(0.75),
            Transform3::IDENTITY,
            QueryFilter3d::ALL,
            &mut live,
        )
        .unwrap();
        snapshot
            .overlap_shape(
                &rect(0.75),
                Transform3::IDENTITY,
                QueryFilter3d::ALL,
                &mut captured,
            )
            .unwrap();
        assert_eq!(captured, [id]);
        assert_eq!(live, captured);
    }
    w.begin_step(1. / 60.).unwrap().abort_step().unwrap();
    assert_eq!(w.static_query.epoch, None);
}
