use super::*;
/// Generational handle to a mounted static BLAS.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Ord, PartialOrd)]
pub struct StaticChunkId(pub(in crate::world) u32, pub(in crate::world) u32);
#[derive(Clone)]
pub(in crate::world) struct Chunk {
    pub stream: Option<(u64, u64, Arc<StaticChunkBlob3d>)>,
    pub id: StaticChunkId,
    pub body: BodyId,
    pub blas: StaticChunkBvh4_3d,
    pub leaves: Vec<(u32, ShapeId)>,
}
impl Chunk {
    pub(super) fn shape(&self, i: u32) -> Option<ShapeId> {
        self.leaves
            .binary_search_by_key(&i, |x| x.0)
            .ok()
            .map(|k| self.leaves[k].1)
    }
}
#[derive(Clone, Default)]
pub(in crate::world) struct Chunks {
    pub revision: u64,
    pub ids: IdPool,
    pub entries: Vec<Chunk>,
    pub(in crate::world) tree: Bvh4Tree3d,
}
// The stored BLAS has no speculative padding. Account for the other
// half of the margin before either level of traversal can reject a leaf.
pub(in crate::world) fn chunk_search(area: Aabb3, distance: f32) -> Aabb3 {
    let pad = Vec3::splat(distance * 0.5);
    let lo = area.min - pad;
    let hi = area.max + pad;
    Aabb3::new(
        Vec3::new(lo.x.next_down(), lo.y.next_down(), lo.z.next_down()),
        Vec3::new(hi.x.next_up(), hi.y.next_up(), hi.z.next_up()),
    )
}
impl Chunks {
    pub(in crate::world) fn capacity_bytes(&self) -> usize {
        self.entries.capacity() * ::core::mem::size_of::<Chunk>()
            + self
                .entries
                .iter()
                .map(|c| c.leaves.capacity() * ::core::mem::size_of::<(u32, ShapeId)>())
                .sum::<usize>()
            + ::core::mem::size_of_val(self.tree.nodes())
            + ::core::mem::size_of_val(self.tree.leaves())
    }
    pub(in crate::world) fn rebuild(&mut self) {
        self.revision = self.revision.wrapping_add(1);
        self.rebuild_index();
    }
    pub(in crate::world) fn rebuild_index(&mut self) {
        self.tree = Bvh4Tree3d::build_sah(
            self.entries
                .iter()
                .enumerate()
                .filter(|(_, c)| c.blas.tree.leaf_count() > 0)
                .map(|(i, c)| Bvh4Leaf3d {
                    bounds: c.blas.world_bounds_f32(),
                    leaf_id: i as u32,
                    tie_key: c.id.0 as u64,
                    filter: CollisionFilter::ALL,
                })
                .collect(),
        );
    }
    pub fn visit(
        &self,
        area: Aabb3,
        f: CollisionFilter,
        mode: SimdMode,
        mut visit: impl FnMut(u32),
    ) {
        self.tree.query_aabb_with(area, f, mode, |i| {
            let c = &self.entries[i as usize];
            let o = c.blas.origin;
            let local = Aabb3::from_f64_offset(area, DVec3::new(-o.x, -o.y, -o.z));
            c.blas.tree.query_aabb_with(local, f, mode, |k| {
                if let Some(id) = c.shape(k) {
                    visit(id.index)
                }
            });
        });
    }
}
impl<P: WorldPos3> World3dCore<P> {
    /// Static scene revision of the current branch.
    pub fn static_revision(&self) -> u64 {
        self.s.chunks.revision
    }
    pub(super) fn normalize_chunk(blas: &mut StaticChunkBvh4_3d) -> Res<P> {
        let position = P::from_dvec3(blas.origin);
        finite(valid_pos(position))?;
        blas.origin = position.to_dvec3();
        Ok(position)
    }
    /// Mount solid axis-aligned slab leaves. Leaf IDs must be unique within the chunk.
    pub fn mount_static_chunk(&mut self, mut blas: StaticChunkBvh4_3d) -> Res<StaticChunkId> {
        let position = Self::normalize_chunk(&mut blas)?;
        check(blas.is_static_blas() && blas.tree.leaf_count() > 0)?;
        self.broad.wakes.clear();
        let mut leaves = Vec::new();
        for l in blas.tree.leaves() {
            Box3d::try_new((l.bounds.max - l.bounds.min) * 0.5)?;
            finite(l.bounds.center().is_finite())?;
            let area = Aabb3::from_f64_offset(l.bounds, blas.origin);
            finite(area.min.is_finite() && area.max.is_finite())?;
            self.collect_aabb(area, l.filter);
            leaves.push((l.leaf_id, ShapeId::NULL));
        }
        self.preflight_wakes()?;
        leaves.sort_unstable();
        if leaves.windows(2).any(|a| a[0].0 == a[1].0) {
            return Err(PhysicsError::DuplicateOrderKey);
        }
        if self
            .limits
            .is_some_and(|v| self.s.ids.shape.live_count() + leaves.len() > v.1)
        {
            return Err(PhysicsError::CapacityExceeded);
        }
        if self.limits.is_some() {
            self.prepare_query_write();
            for i in next_indices(&self.s.ids.shape).take(leaves.len()) {
                pooled(&mut self.s.shapes, i, &mut self.pools.cow.shape, true)?;
            }
        }
        let body = self.create_body(BodyDesc3d::static_at(position))?;
        for l in blas.tree.leaves() {
            let mut d = ShapeDesc3d::new(Shape3d::Box(Box3d {
                half_extents: (l.bounds.max - l.bounds.min) * 0.5,
            }));
            d.local_transform.p = l.bounds.center();
            d.filter = l.filter;
            d.user_data = l.tie_key;
            let id = self.attach_instance(body, d, false)?;
            let k = leaves
                .binary_search_by_key(&l.leaf_id, |v| v.0)
                .map_err(|_| BAD)?;
            leaves[k].1 = id;
        }
        self.commit_wakes()?;
        let slot = self.slot_mut(body.index)?;
        slot.set_flags(slot.flags() | MOUNTED);
        let c = Arc::make_mut(&mut self.s.chunks);
        let (i, g) = c.ids.try_alloc()?;
        let id = StaticChunkId(i, g);
        self.broad.chunk_dirty_bounds.push(blas.world_bounds_f32());
        c.entries.push(Chunk {
            stream: None,
            id,
            body,
            blas,
            leaves,
        });
        c.rebuild();
        self.dirty = true;
        Ok(id)
    }
    /// Remove a complete chunk at the next publication boundary.
    pub fn unmount_static_chunk(&mut self, id: StaticChunkId) -> Res {
        if self
            .s
            .chunks
            .entries
            .iter()
            .any(|c| c.id == id && c.stream.is_some())
        {
            self.shape_transaction(|w| {
                w.remove_chunk(id)?;
                Arc::make_mut(&mut w.s.chunks).rebuild();
                w.refresh_halos(w.broad.chunk_dirty_bounds.len() - 1, &[])
            })
        } else {
            self.remove_chunk(id)?;
            Arc::make_mut(&mut self.s.chunks).rebuild();
            Ok(())
        }
    }
    pub(super) fn remove_chunk(&mut self, id: StaticChunkId) -> Res {
        let k = self
            .s
            .chunks
            .entries
            .iter()
            .position(|v| v.id == id)
            .ok_or(BAD)?;
        let bounds = self.s.chunks.entries[k].blas.world_bounds_f32();
        let body = self.s.chunks.entries[k].body;
        self.teardown(body)?;
        self.broad.chunk_dirty_bounds.push(bounds);
        let c = Arc::make_mut(&mut self.s.chunks);
        c.entries.remove(k);
        c.ids.free(id.0, id.1);
        self.dirty = true;
        Ok(())
    }
}
