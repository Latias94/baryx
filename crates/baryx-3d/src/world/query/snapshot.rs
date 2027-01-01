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
    single_mesh: Option<ShapeId>,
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
pub(super) const LEAF_NONE: u8 = 0;
pub(super) const LEAF_BOX: u8 = 1;
pub(super) const LEAF_SPHERE: u8 = 2;

#[repr(C, align(64))]
#[derive(Clone, Copy)]
pub(in crate::world) struct StaticQueryLeaf3d<P = Vec3> {
    pub(super) position: P,
    pub(super) half: Vec3,
    pub(super) radius: f32,
    pub(super) material: u16,
    pub(super) kind: u8,
    pub(super) body: BodyId,
    pub(super) id: ShapeId,
    pub(super) user_data: u64,
}
const _: () = assert!(size_of::<StaticQueryLeaf3d<Vec3>>() == 64);

impl<P: WorldPos3> StaticQueryLeaf3d<P> {
    #[inline(always)]
    fn none() -> Self {
        Self {
            position: P::from_dvec3(DVec3::ZERO),
            half: Vec3::ZERO,
            radius: 0.0,
            material: 0,
            kind: LEAF_NONE,
            body: BodyId::NULL,
            id: ShapeId::NULL,
            user_data: 0,
        }
    }
}

pub(in crate::world) struct StaticQueryCache3d<P = Vec3> {
    epoch: Option<u64>,
    single_mesh: Option<ShapeId>,
    leaves: Vec<StaticQueryLeaf3d<P>>,
}
impl<P> Default for StaticQueryCache3d<P> {
    fn default() -> Self {
        Self {
            epoch: None,
            single_mesh: None,
            leaves: Vec::new(),
        }
    }
}
impl<P> StaticQueryCache3d<P> {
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
        self.static_query.single_mesh = None;
        let leaves = &mut self.static_query.leaves;
        leaves.clear();
        let count = tree.leaf_count();
        if count > 0 {
            let s = self.s.body_storage();
            let mut any_primitive = false;
            for (slot_idx, leaf) in tree.leaves().iter().enumerate() {
                let Some(sh) = s.shapes.get(leaf.leaf_id as usize) else {
                    continue;
                };
                let Ok(slot) = s.slot(sh.owner) else {
                    continue;
                };
                let d = sh.data();
                if slot.set_index != SET_STATIC {
                    continue;
                }
                if count == 1 && matches!(d.shape.baked(), Shape3d::TriMesh(_)) {
                    self.static_query.single_mesh = Some(sh.id);
                    break;
                }
                if d.local_transform != Transform3::IDENTITY {
                    continue;
                }
                let b = s.sim(slot);
                let (kind, half, radius) = match d.shape.baked() {
                    Shape3d::Box(bx) if b.rotation == Quat::IDENTITY => {
                        (LEAF_BOX, bx.half_extents, 0.0)
                    }
                    Shape3d::Sphere(ball) if ball.center == Vec3::ZERO => {
                        (LEAF_SPHERE, Vec3::ZERO, ball.radius)
                    }
                    _ => continue,
                };
                if !any_primitive {
                    leaves.resize(count, StaticQueryLeaf3d::none());
                    any_primitive = true;
                }
                leaves[slot_idx] = StaticQueryLeaf3d {
                    position: b.position,
                    half,
                    radius,
                    material: d.material_id,
                    kind,
                    body: sh.owner,
                    id: sh.id,
                    user_data: d.user_data,
                };
            }
        }
        self.static_query.epoch = Some(next);
    }
}
pub(in crate::world) struct QueryContext3d<'a, P> {
    pub(super) single_mesh: Option<ShapeId>,
    pub(super) static_leaves: &'a [StaticQueryLeaf3d<P>],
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
                    .flat_map(|root| SpatialLeaf::members(self.s.shapes, root))
            }))
    }
    pub(super) fn committed_members(&self, root: u32, visit: impl FnMut(&ShapeSlot3d)) {
        self.visit_committed(root, None, visit);
    }
    pub(super) fn visit_committed(
        &self,
        root: u32,
        area: Option<Aabb3>,
        mut visit: impl FnMut(&ShapeSlot3d),
    ) {
        let Some(sh) = self.committed_shape(root) else {
            return;
        };
        if sh.next.is_none() || sh.proxy_owner == ProxyOwner::Static {
            visit(sh);
            return;
        }
        for i in SpatialLeaf::members(self.s.shapes, root) {
            let child = self.s.by_index(i);
            // The unrestricted fast path trusts the BVH filter. Its OR mask
            // can pass even when this member cannot match any query.
            if CollisionFilter::ALL.matches(child.data().filter)
                && area.is_none_or(|a| self.s.bounds(child).intersects(a))
            {
                visit(child);
            }
        }
    }
    fn committed_shape(&self, i: u32) -> Option<&ShapeSlot3d> {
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
    fn published_mesh(&self) -> Option<ShapeId> {
        self.static_query
            .single_mesh
            .filter(|_| !self.dirty && self.static_query.epoch == Some(self.epoch))
    }
    pub(in crate::world) fn query_context(&self) -> QueryContext3d<'_, P> {
        let s = &self.s;
        let static_tree = self.layers.static_tree.committed();
        QueryContext3d {
            dirty: self.dirty,
            single_mesh: self.published_mesh(),
            static_leaves: if !self.dirty
                && self.static_query.epoch == Some(self.epoch)
                && self.static_query.leaves.len() == static_tree.leaf_count()
            {
                &self.static_query.leaves
            } else {
                &[]
            },
            pending: &[],
            live: self.dirty.then_some((&self.layers, &self.proxies_by_shape)),
            layers: [
                self.layers.awake.committed(),
                self.layers.sleeping.committed(),
                static_tree,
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
            single_mesh: self.published_mesh(),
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
        out.single_mesh = self.published_mesh();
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
            single_mesh: self.single_mesh,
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
                .map_err(|err| err.into_operation().expect("rescue must succeed"))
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

#[test]
fn pure_trimesh_world_leaves_static_query_cache_empty() {
    let mut w = World3d::new();
    let mesh = Shape3d::TriMesh(Arc::new(
        geom::TriMesh3d::try_new(
            alloc::vec![Vec3::ZERO, Vec3::Z, Vec3::X],
            alloc::vec![[0, 1, 2]],
        )
        .unwrap(),
    ));
    let b = w.create_body(BodyDesc3d::static_at(Vec3::ZERO)).unwrap();
    w.attach_shape(b, ShapeDesc3d::new(mesh)).unwrap();
    w.sync_queries().unwrap();
    assert!(w.static_query.leaves.is_empty());
    assert!(w.query_context().static_leaves.is_empty());
}

#[test]
fn static_raycast_fast_cache_tracks_edits_reuse_and_rollback() {
    let mut w = World3d::new();
    let rect = |r| Shape3d::Box(Box3d::try_new(Vec3::splat(r)).unwrap());
    let b = w.create_body(BodyDesc3d::static_at(Vec3::X * 3.0)).unwrap();
    let mut desc = ShapeDesc3d::new(rect(1.0));
    desc.material_id = 7;
    desc.user_data = 0xDEAD_BEEF;
    let id = w.attach_shape(b, desc).unwrap();
    w.sync_queries().unwrap();
    let ray = Ray3d {
        origin: Vec3::ZERO,
        dir: Vec3::X,
        max_t: 10.0,
    };
    let hit = w.cast_ray(ray, QueryFilter3d::ALL).unwrap().unwrap();
    assert_eq!(
        (hit.shape_id, hit.body_id, hit.material, hit.user_data),
        (id, b, 7, 0xDEAD_BEEF)
    );
    assert_eq!(hit.t, 2.0);
    let mut snapshot = World3dSnapshot::default();
    w.capture_snapshot(&mut snapshot);

    w.replace_shape(id, rect(0.5)).unwrap();
    w.sync_queries().unwrap();
    assert_eq!(w.cast_ray(ray, QueryFilter3d::ALL).unwrap().unwrap().t, 2.5);

    w.destroy_body(b).unwrap();
    w.sync_queries().unwrap();
    assert!(w.cast_ray(ray, QueryFilter3d::ALL).unwrap().is_none());

    let b2 = w.create_body(BodyDesc3d::static_at(Vec3::X * 3.0)).unwrap();
    let mut desc2 = ShapeDesc3d::new(Shape3d::Sphere(Sphere3d::try_new(1.0).unwrap()));
    desc2.material_id = 9;
    desc2.user_data = 42;
    let id2 = w.attach_shape(b2, desc2).unwrap();
    assert_eq!(id.index, id2.index);
    assert_ne!(id, id2);
    w.sync_queries().unwrap();
    let hit2 = w.cast_ray(ray, QueryFilter3d::ALL).unwrap().unwrap();
    assert_eq!(
        (hit2.shape_id, hit2.body_id, hit2.material, hit2.user_data),
        (id2, b2, 9, 42)
    );

    w.restore_snapshot(&snapshot).unwrap();
    w.sync_queries().unwrap();
    let restored = w.cast_ray(ray, QueryFilter3d::ALL).unwrap().unwrap();
    assert_eq!(
        (
            restored.shape_id,
            restored.body_id,
            restored.material,
            restored.user_data,
            restored.t
        ),
        (id, b, 7, 0xDEAD_BEEF, 2.0)
    );
}

#[cfg(test)]
mod static_fast_raycast_tests {
    use super::*;

    fn hit_bits<P: WorldPos3>(
        h: WorldRayHit3d<P>,
    ) -> (u64, [u32; 3], bool, bool, BodyId, ShapeId, u32, u16, u64) {
        (
            h.t.to_bits(),
            [
                h.normal.x.to_bits(),
                h.normal.y.to_bits(),
                h.normal.z.to_bits(),
            ],
            h.started_inside,
            h.back_face,
            h.body_id,
            h.shape_id,
            h.subshape_id,
            h.material,
            h.user_data,
        )
    }

    #[test]
    fn static_fast_raycast_matches_collector_on_mixed_world_and_simd_modes() {
        let build_world = |mode: SimdMode| {
            let mut w = World3d::try_with_config(
                Vec3::ZERO,
                SolverConfig {
                    simd_mode: mode,
                    ..Default::default()
                },
            )
            .unwrap();
            let bx = Shape3d::Box(Box3d::try_new(Vec3::new(0.6, 0.5, 0.7)).unwrap());
            let sp = Shape3d::Sphere(Sphere3d::try_new(0.55).unwrap());
            let cap = Shape3d::Capsule(Capsule3d::try_vertical(0.4, 0.3).unwrap());
            // Compacted TriMesh with a degenerate triangle at index 0.
            let mesh = Shape3d::TriMesh(Arc::new(
                geom::TriMesh3d::try_new(
                    alloc::vec![
                        Vec3::new(-1.0, 0.0, -1.0),
                        Vec3::new(-1.0, 0.0, 1.0),
                        Vec3::new(1.0, 0.0, -1.0),
                        Vec3::new(1.0, 0.0, 1.0),
                    ],
                    alloc::vec![[0, 0, 1], [0, 1, 2], [2, 1, 3]],
                )
                .unwrap()
                .with_triangle_materials(alloc::vec![0, 5, 6])
                .unwrap(),
            ));
            for idx in 0..48u32 {
                let x = (idx % 6) as f32 * 2.2 - 5.5;
                let y = ((idx / 6) % 2) as f32 * 2.5;
                let z = (idx / 12) as f32 * 2.2 - 3.3;
                let mut bd = BodyDesc3d::static_at(Vec3::new(x, y, z));
                let shape = match idx % 5 {
                    0 | 1 => bx.clone(),
                    2 => sp.clone(),
                    3 => {
                        bd.rotation = Quat::from_axis_angle(Vec3::Y, 0.5);
                        bx.clone()
                    }
                    _ => cap.clone(),
                };
                let b = w.create_body(bd).unwrap();
                let mut sd = ShapeDesc3d::new(shape);
                sd.material_id = (idx % 4) as u16;
                sd.user_data = u64::from(idx) * 17;
                sd.filter = CollisionFilter::new(1 << (idx % 3), 0b111);
                w.attach_shape(b, sd).unwrap();
            }
            let floor = w
                .create_body(BodyDesc3d::static_at(Vec3::new(0.0, -2.0, 0.0)))
                .unwrap();
            let mut mdesc = ShapeDesc3d::new(mesh);
            mdesc.material_id = 3;
            mdesc.user_data = 9999;
            w.attach_shape(floor, mdesc).unwrap();
            for k in 0..2u64 {
                let tb = w
                    .create_body(BodyDesc3d::static_at(Vec3::new(0.0, 5.0, 0.0)))
                    .unwrap();
                let mut td = ShapeDesc3d::new(bx.clone());
                td.user_data = 500 + k;
                w.attach_shape(tb, td).unwrap();
            }
            w.sync_queries().unwrap();
            w
        };

        let ws = build_world(SimdMode::Scalar4);
        let ww = build_world(SimdMode::Wide4);
        let wa = build_world(SimdMode::Auto);
        #[cfg(target_arch = "x86_64")]
        let wavx = build_world(SimdMode::Avx2);
        assert!(!ws.query_context().static_leaves.is_empty());

        let rays = [
            Ray3d {
                origin: Vec3::new(0.0, 10.0, 0.0),
                dir: -Vec3::Y,
                max_t: 20.0,
            },
            Ray3d {
                origin: Vec3::new(0.0, 5.0, 0.0),
                dir: -Vec3::Y,
                max_t: 20.0,
            },
            Ray3d {
                origin: Vec3::new(0.0, 5.5, 0.0),
                dir: -Vec3::Y,
                max_t: 20.0,
            },
            Ray3d {
                origin: Vec3::new(-10.0, 0.0, -3.3),
                dir: Vec3::X,
                max_t: 25.0,
            },
            Ray3d {
                origin: Vec3::new(10.0, 2.5, 1.1),
                dir: -Vec3::X,
                max_t: 25.0,
            },
            Ray3d {
                origin: Vec3::new(-1.1, 0.0, -10.0),
                dir: Vec3::Z,
                max_t: 25.0,
            },
            Ray3d {
                origin: Vec3::new(0.2, -5.0, 0.2),
                dir: Vec3::Y,
                max_t: 20.0,
            },
            Ray3d {
                origin: Vec3::new(-8.0, 6.0, -6.0),
                dir: Vec3::new(0.6, -0.5, 0.5),
                max_t: 30.0,
            },
            Ray3d {
                origin: Vec3::new(7.5, 4.0, 5.0),
                dir: Vec3::new(-0.5, -0.6, -0.4),
                max_t: 30.0,
            },
            Ray3d {
                origin: Vec3::new(-3.3, 0.0, -3.3),
                dir: Vec3::new(0.4, 0.2, 0.3),
                max_t: 20.0,
            },
            Ray3d {
                origin: Vec3::new(50.0, 50.0, 50.0),
                dir: Vec3::X,
                max_t: 10.0,
            },
        ];

        for &ray in &rays {
            for solid in [true, false] {
                for back in [
                    BackFaceMode::CollideWithBackFaces,
                    BackFaceMode::IgnoreBackFaces,
                ] {
                    for col in [CollisionFilter::ALL, CollisionFilter::new(0b111, 0b010)] {
                        let f = QueryFilter3d {
                            collision: col,
                            treat_convex_as_solid: solid,
                            back_face_mode: back,
                            ..QueryFilter3d::ALL
                        };
                        let fast = ws.cast_ray(ray, f).unwrap();
                        let oracle = ws.cast_ray_with_collector(ray, f, |_| true).unwrap();
                        assert_eq!(
                            fast.map(hit_bits),
                            oracle.map(hit_bits),
                            "fast vs oracle mismatch ray={ray:?} solid={solid} back={back:?} col={col:?}"
                        );
                        assert_eq!(
                            fast.map(hit_bits),
                            ww.cast_ray(ray, f).unwrap().map(hit_bits)
                        );
                        assert_eq!(
                            fast.map(hit_bits),
                            wa.cast_ray(ray, f).unwrap().map(hit_bits)
                        );
                        #[cfg(target_arch = "x86_64")]
                        assert_eq!(
                            fast.map(hit_bits),
                            wavx.cast_ray(ray, f).unwrap().map(hit_bits)
                        );
                    }
                }
            }
        }
    }

    #[cfg(feature = "f64-world")]
    #[test]
    fn single_mesh_matches_collector_with_offsets_filters_and_frozen_publications() {
        let mut w = World3dF64::new();
        let base = DVec3::new(100000.000123, 2., -200000.000456);
        let body = w.create_body(BodyDesc3d::static_at(base)).unwrap();
        let mesh = geom::TriMesh3d::try_new(
            alloc::vec![Vec3::ZERO, Vec3::Z, Vec3::X],
            alloc::vec![[0, 1, 2]],
        )
        .unwrap()
        .with_triangle_materials(alloc::vec![37])
        .unwrap();
        let mut d = ShapeDesc3d::new(Shape3d::TriMesh(Arc::new(mesh)));
        d.local_transform.p = Vec3::new(1., 0.001, -1.);
        d.user_data = 912;
        let id = w.attach_shape(body, d).unwrap();
        w.sync_queries().unwrap();
        let frozen = w.capture_query_snapshot();
        assert_eq!(frozen.query_context().single_mesh, Some(id));
        let o = base + DVec3::new(1.25, 2., -0.75);
        let all = QueryFilter3d::ALL;
        for f in [
            all,
            QueryFilter3d {
                exclude_shape: Some(id),
                ..all
            },
            QueryFilter3d {
                exclude_body: Some(body),
                ..all
            },
            QueryFilter3d {
                body_types: 6,
                ..all
            },
            QueryFilter3d {
                back_face_mode: geom::BackFaceMode::IgnoreBackFaces,
                ..all
            },
        ] {
            for (origin, dir) in [(o, -Vec3::Y), (o - DVec3::new(0., 4., 0.), Vec3::Y)] {
                let expected = w
                    .cast_ray_f64_with_collector(origin, dir, 5., f, |_| true)
                    .unwrap()
                    .map(hit_bits);
                assert_eq!(
                    w.cast_ray_f64(origin, dir, 5., f).unwrap().map(hit_bits),
                    expected
                );
                assert_eq!(
                    frozen
                        .cast_ray_f64(origin, dir, 5., f)
                        .unwrap()
                        .map(hit_bits),
                    expected
                );
            }
        }
        assert!(w.cast_ray_f64(o, Vec3::ZERO, 1., all).is_err());
        w.destroy_body(body).unwrap();
        w.sync_queries().unwrap();
        assert!(w.cast_ray_f64(o, -Vec3::Y, 5., all).unwrap().is_none());
        let hit = frozen.cast_ray_f64(o, -Vec3::Y, 5., all).unwrap().unwrap();
        assert_eq!((hit.material, hit.user_data), (37, 912));
    }

    #[cfg(feature = "f64-world")]
    #[test]
    fn static_fast_raycast_f64_world_100km_preserves_submillimeter_order() {
        let base = 100_000.123_456_7_f64;
        let mut w = World3dF64::new();
        let bx = Shape3d::Box(Box3d::try_new(Vec3::splat(0.5)).unwrap());
        let sp = Shape3d::Sphere(Sphere3d::try_new(0.5).unwrap());
        let mut ids = Vec::new();
        for (i, (dx, shape)) in [(0.002_f64, bx.clone()), (0.0_f64, bx), (3.0_f64, sp)]
            .into_iter()
            .enumerate()
        {
            let b = w
                .create_body(BodyDesc3d::static_at(DVec3::new(base + dx, 0.0, 0.0)))
                .unwrap();
            let mut sd = ShapeDesc3d::new(shape);
            sd.material_id = (i + 1) as u16;
            sd.user_data = 100 + i as u64;
            ids.push(w.attach_shape(b, sd).unwrap());
        }
        w.sync_queries().unwrap();
        assert!(!w.query_context().static_leaves.is_empty());

        let o = DVec3::new(base - 4.0, 0.0, 0.0);
        for dir in [Vec3::X, Vec3::new(1.0, 0.001, -0.001)] {
            let fast = w.cast_ray_f64(o, dir, 20.0, QueryFilter3d::ALL).unwrap();
            let oracle = w
                .cast_ray_f64_with_collector(o, dir, 20.0, QueryFilter3d::ALL, |_| true)
                .unwrap();
            assert_eq!(fast.map(hit_bits), oracle.map(hit_bits));
            let hit = fast.unwrap();
            assert_eq!(hit.shape_id, ids[1]);
            assert_eq!(hit.material, 2);
            assert_eq!(hit.user_data, 101);
        }
    }
}
