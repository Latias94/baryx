use super::*;
/// An immutable prepared surface. Cloning a handle shares its acceleration structures.
#[derive(Clone)]
pub struct StaticChunkBlob3d {
    blas: StaticChunkBvh4_3d,
    shape: Shape3d,
}
impl StaticChunkBlob3d {
    pub(in crate::world) fn binary_parts(&self) -> (DVec3, &Shape3d) {
        (self.blas.origin, &self.shape)
    }
    pub(in crate::world) fn set_origin(&mut self, origin: DVec3) {
        self.blas.origin = origin;
    }
    pub(in crate::world) fn binary_new(origin: DVec3, shape: Shape3d) -> Res<Arc<Self>> {
        check(matches!(
            shape,
            Shape3d::TriMesh(_) | Shape3d::Voxels(_) | Shape3d::HeightField(_)
        ))?;
        prepare(shape, origin)
    }
}
/// Validated mesh or versioned cooked asset accepted by the streaming pipeline.
pub trait StaticMeshSource3d {
    /// Verify the asset before publishing any world state.
    fn load_mesh(self) -> Res<Arc<TriMesh3d>>;
}
impl StaticMeshSource3d for TriMesh3d {
    fn load_mesh(self) -> Res<Arc<TriMesh3d>> {
        Ok(Arc::new(self))
    }
}
impl StaticMeshSource3d for Arc<TriMesh3d> {
    fn load_mesh(self) -> Res<Arc<TriMesh3d>> {
        Ok(self)
    }
}
impl StaticMeshSource3d for CookedMeshBlob {
    fn load_mesh(self) -> Res<Arc<TriMesh3d>> {
        self.verify_and_load()?.load_mesh()
    }
}
impl StaticMeshSource3d for &CookedMeshBlob {
    fn load_mesh(self) -> Res<Arc<TriMesh3d>> {
        self.verify_and_load()?.load_mesh()
    }
}
/// Prepare an immutable mesh on an I/O worker. Origin is in global meters.
pub fn prepare_static_chunk_mesh(
    mesh: impl StaticMeshSource3d,
    origin: DVec3,
) -> Res<Arc<StaticChunkBlob3d>> {
    prepare(Shape3d::TriMesh(mesh.load_mesh()?), origin)
}
/// Prepare an immutable grid on an I/O worker.
pub fn prepare_static_chunk_heightfield(
    grid: impl Into<Arc<HeightField3d>>,
    origin: DVec3,
) -> Res<Arc<StaticChunkBlob3d>> {
    prepare(Shape3d::HeightField(grid.into()), origin)
}
/// Prepare an immutable voxel chunk with an origin in global meters.
pub fn prepare_static_chunk_voxels(
    grid: impl Into<Arc<VoxelGrid3d>>,
    origin: DVec3,
) -> Res<Arc<StaticChunkBlob3d>> {
    prepare(Shape3d::Voxels(grid.into()), origin)
}
fn prepare(shape: Shape3d, origin: DVec3) -> Res<Arc<StaticChunkBlob3d>> {
    if shape.is_empty() {
        finite(origin.is_finite())?;
        let blas = StaticChunkBvh4_3d::prepare(origin, Vec::new());
        return Ok(Arc::new(StaticChunkBlob3d { blas, shape }));
    }
    let bounds = shape.compute_aabb(Transform3::default());
    let area = Aabb3::from_f64_offset(bounds, origin);
    finite(origin.is_finite() && area.min.is_finite() && area.max.is_finite())?;
    check(bounds.intersects(bounds))?;
    let blas = StaticChunkBvh4_3d::prepare(
        origin,
        alloc::vec![Bvh4Leaf3d {
            bounds,
            leaf_id: 0,
            tie_key: 0,
            filter: CollisionFilter::ALL
        }],
    );
    Ok(Arc::new(StaticChunkBlob3d { blas, shape }))
}
#[derive(Clone)]
pub(in crate::world) struct Operation {
    order: (u64, u64, u64),
    blob: Option<Arc<StaticChunkBlob3d>>,
}
impl Operation {
    pub(in crate::world) fn tick(&self) -> u64 {
        self.order.0
    }
    pub(in crate::world) fn binary_parts(
        &self,
    ) -> ((u64, u64, u64), Option<&Arc<StaticChunkBlob3d>>) {
        (self.order, self.blob.as_ref())
    }
    pub(in crate::world) fn binary_new(
        order: (u64, u64, u64),
        blob: Option<Arc<StaticChunkBlob3d>>,
    ) -> Self {
        Self { order, blob }
    }
}
impl Chunks {
    pub(in crate::world) fn hash_stream(
        &self,
        h: &mut CanonicalHasher,
        queue: &[Operation],
        watermark: Option<(u64, u64, u64)>,
    ) -> Res {
        h.push_u32(watermark.is_some() as u32);
        if let Some((t, k, r)) = watermark {
            h.push_u64(t);
            h.push_u64(k);
            h.push_u64(r);
        }
        h.push_u64(self.entries.len() as u64);
        for c in &self.entries {
            h.push_u32(c.stream.is_some() as u32);
            if let Some((key, revision, blob)) = &c.stream {
                h.push_u64(*key);
                h.push_u64(*revision);
                rollback::hash_shape(h, &blob.shape)?;
            }
        }
        h.push_u64(queue.len() as u64);
        for op in queue {
            let (t, k, r) = op.order;
            h.push_u64(t);
            h.push_u64(k);
            h.push_u64(r);
            h.push_u32(op.blob.is_some() as u32);
            if let Some(b) = &op.blob {
                h.push_dvec3(b.blas.origin)?;
                rollback::hash_shape(h, &b.shape)?;
            }
        }
        Ok(())
    }
}
impl<P: WorldPos3> World3dCore<P> {
    /// Look up the current mount and its revision by application chunk key.
    pub fn static_chunk(&self, key: u64) -> Option<(StaticChunkId, u64)> {
        self.s.chunks.entries.iter().find_map(|c| {
            let (k, r, _) = c.stream.as_ref()?;
            (*k == key).then_some((c.id, *r))
        })
    }
    /// Schedule an atomic mount or replacement before the named step (zero based).
    pub fn queue_static_chunk_mount(
        &mut self,
        tick: u64,
        key: u64,
        revision: u64,
        mut blob: Arc<StaticChunkBlob3d>,
    ) -> Res {
        if P::from_dvec3(blob.blas.origin).to_dvec3() != blob.blas.origin {
            Self::normalize_chunk(&mut Arc::make_mut(&mut blob).blas)?;
        }
        self.schedule_chunk((tick, key, revision), Some(blob))
    }
    /// Schedule removal. Missing keys are harmless.
    pub fn queue_static_chunk_unmount(&mut self, tick: u64, key: u64, revision: u64) -> Res {
        self.schedule_chunk((tick, key, revision), None)
    }
    fn schedule_chunk(
        &mut self,
        order: (u64, u64, u64),
        blob: Option<Arc<StaticChunkBlob3d>>,
    ) -> Res {
        check(order.0 >= self.s.tick && self.s.watermark.is_none_or(|last| order > last))?;
        let Err(i) = self.s.queue.binary_search_by_key(&order, |op| op.order) else {
            return Err(PhysicsError::DuplicateOrderKey);
        };
        self.s.queue.insert(i, Operation { order, blob });
        Ok(())
    }
    /// Commit all due operations as one transaction, retaining the queue on failure.
    pub fn commit_static_chunks(&mut self) -> Res {
        self.commit_due(false)
    }
    pub(in crate::world) fn commit_due(&mut self, journaled: bool) -> Res {
        self.commit_due_count(journaled, usize::MAX).map(|_| ())
    }
    pub(in crate::world) fn commit_due_count(
        &mut self,
        journaled: bool,
        limit: usize,
    ) -> Res<usize> {
        self.commit_with_patches(journaled, limit, &[])
    }
    /// Commit due mounts and use worker-prepared halos for the supplied targets.
    /// Uncovered dirty neighbors are refreshed synchronously in the same transaction.
    pub fn commit_static_chunks_with_halos(&mut self, patches: &[PreparedHaloPatch3d]) -> Res {
        self.commit_with_patches(false, usize::MAX, patches)
            .map(|_| ())
    }
    fn commit_with_patches(
        &mut self,
        journaled: bool,
        limit: usize,
        patches: &[PreparedHaloPatch3d],
    ) -> Res<usize> {
        let n = self
            .s
            .queue
            .partition_point(|op| op.tick() <= self.s.tick)
            .min(limit);
        if n == 0 {
            self.apply_prepared_halo_patches(patches)?;
            return Ok(0);
        }
        let last = self.s.queue[n - 1].order;
        if !patches.is_empty()
            || self.s.queue[..n]
                .iter()
                .any(|op| op.blob.is_some() || self.static_chunk(op.order.1).is_some())
        {
            let apply = |w: &mut Self| {
                let start = w.broad.chunk_dirty_bounds.len();
                for i in 0..n {
                    let op = w.s.queue[i].clone();
                    w.apply_chunk(&op)?;
                }
                // No traversal observes intermediate entry indices during the batch.
                Arc::make_mut(&mut w.s.chunks).rebuild();
                w.broad.tlas_rebuilds = w.broad.tlas_rebuilds.wrapping_add(1);
                w.refresh_halos(start, patches)
            };
            if journaled {
                apply(self)?;
            } else {
                // Standalone chunk edits never run extension callbacks. A due
                // operation inside a step already belongs to the step journal.
                self.shape_transaction(apply)?;
            }
        }
        self.s.watermark = Some(last);
        self.s.queue.drain(..n);
        Ok(n)
    }
    fn apply_chunk(&mut self, op: &Operation) -> Res {
        let (_, key, rev) = op.order;
        if let Some((old, _)) = self.static_chunk(key) {
            self.remove_chunk(old)?;
        }
        let Some(blob) = &op.blob else { return Ok(()) };
        let mut blas = blob.blas.clone();
        let p = Self::normalize_chunk(&mut blas)?;
        let body = self.create_body(BodyDesc3d::static_at(p))?;
        let d = ShapeDesc3d::new(blob.shape.clone());
        self.plan_static_shape(*self.s.sim(self.s.slot(body)?), &d)?;
        let shape = self.attach_instance(body, d, false)?;
        self.commit_wakes()?;
        let slot = self.slot_mut(body.index)?;
        slot.set_flags(slot.flags() | MOUNTED);
        let chunks = Arc::make_mut(&mut self.s.chunks);
        let (i, g) = chunks.ids.try_alloc()?;
        let id = StaticChunkId(i, g);
        let bounds = blas.world_bounds_f32();
        chunks.entries.push(Chunk {
            id,
            body,
            blas,
            leaves: alloc::vec![(0, shape)],
            stream: Some((key, rev, blob.clone())),
        });
        if bounds.intersects(bounds) {
            self.broad.chunk_dirty_bounds.push(bounds);
        }
        self.dirty = true;
        Ok(())
    }
}

/// An immutable replacement for a specific source mesh at its prepared origin.
#[derive(Clone)]
pub struct PreparedHaloPatch3d {
    origin: DVec3,
    source: Arc<TriMesh3d>,
    active: Arc<TriMesh3d>,
    neighbors: Vec<(DVec3, Arc<TriMesh3d>)>,
}
fn face_key(t: [DVec3; 3]) -> [[i128; 3]; 3] {
    // Cyclic rotations preserve winding. Reversed faces cannot weld.
    let [a, b, c] = t
        .map(|p| [p.x, p.y, p.z].map(|v| (v * 100_000. + if v < 0. { -0.5 } else { 0.5 }) as i128));
    [a, b, c].min([b, c, a]).min([c, a, b])
}
fn halo_area(mesh: &TriMesh3d, origin: DVec3) -> Aabb3 {
    let mut area = Aabb3::EMPTY;
    for &v in mesh.ghost_halo().iter().flatten() {
        area = area.union(Aabb3::new(v, v));
    }
    Aabb3::from_f64_offset(area, origin)
}
/// Cook a resident subset of a mesh's ghost faces without borrowing a world.
/// Supply the adjacent source blobs in any order, excluding the target itself.
pub fn prepare_static_chunk_halo(
    target: &StaticChunkBlob3d,
    neighbors: &[&StaticChunkBlob3d],
) -> Res<PreparedHaloPatch3d> {
    let Shape3d::TriMesh(mesh) = &target.shape else {
        return Err(PhysicsError::InvalidParameter);
    };
    let origin = target.blas.origin;
    let mut patch = PreparedHaloPatch3d {
        origin,
        source: mesh.clone(),
        active: mesh.clone(),
        neighbors: Vec::new(),
    };
    if mesh.ghost_halo().is_empty() {
        return Ok(patch);
    }
    let mut active = Vec::new();
    let mut contributors = alloc::vec![false;neighbors.len()];
    for &ghost in mesh.ghost_halo() {
        let key = face_key(ghost.map(|v| origin.offset(v)));
        let local = ghost
            .iter()
            .fold(Aabb3::EMPTY, |b, &v| b.union(Aabb3::new(v, v)));
        let pad = Vec3::splat(1.0e-5);
        let border = Aabb3::from_f64_offset(Aabb3::new(local.min - pad, local.max + pad), origin);
        for (k, &other) in neighbors.iter().enumerate() {
            let Shape3d::TriMesh(m) = &other.shape else {
                continue;
            };
            if ::core::ptr::eq(other, target) || !border.intersects(other.blas.world_bounds_f32()) {
                continue;
            }
            let o = other.blas.origin;
            let query = Aabb3::from_f64_offset(border, DVec3::new(-o.x, -o.y, -o.z));
            let mut found = false;
            m.query_aabb_triangles(query, SimdMode::Auto, |i| {
                if !found {
                    found = face_key(
                        m.indices()[i as usize].map(|j| o.offset(m.vertices()[j as usize])),
                    ) == key;
                }
            });
            if found {
                if !contributors[k] {
                    patch.neighbors.push((o, m.clone()));
                    contributors[k] = true;
                }
                active.push(ghost);
                break;
            }
        }
    }
    if active.len() != mesh.ghost_halo().len() {
        patch.active = Arc::new(mesh.with_active_halo(active)?);
    }
    Ok(patch)
}
impl<P: WorldPos3> World3dCore<P> {
    // Resolve by source identity and origin, so a stale job cannot overwrite a
    // replacement chunk reusing the same application key or shape slot.
    fn halo_target(&self, origin: DVec3, mesh: &Arc<TriMesh3d>) -> Res<ShapeId> {
        // Match the precision used by queue_static_chunk_mount for offline jobs.
        let origin = P::from_dvec3(origin).to_dvec3();
        let area = Aabb3::from_f64_offset(mesh.local_bounds(), origin);
        let mut found = None;
        self.s.chunks.tree.query_aabb_with(
            area,
            CollisionFilter::ALL,
            self.s.config.simd_mode,
            |i| {
                let c = &self.s.chunks.entries[i as usize];
                if let Some((_, _, blob)) = &c.stream
                    && c.blas.origin == origin
                    && let Shape3d::TriMesh(m) = &blob.shape
                    && Arc::ptr_eq(m, mesh)
                {
                    found = Some(c.leaves[0].1);
                }
            },
        );
        found.ok_or(BAD)
    }
    /// Apply prepared adjacency to mounted meshes after validating their source identities.
    /// Supply a complete neighbor set from the intended streaming revision.
    pub fn apply_prepared_halo_patches(&mut self, patches: &[PreparedHaloPatch3d]) -> Res {
        self.broad.halo_ids.clear();
        self.broad
            .halo_ids
            .try_reserve(patches.len())
            .map_err(|_| PhysicsError::CapacityExceeded)?;
        for patch in patches {
            let id = self.halo_target(patch.origin, &patch.source)?;
            for (o, m) in &patch.neighbors {
                self.halo_target(*o, m)?;
            }
            // Preflight every CoW page before replacing any instance.
            self.shape_mut(id)?.desc.as_ref().ok_or(BAD)?;
            self.broad.halo_ids.push(id);
        }
        for (i, patch) in patches.iter().enumerate() {
            let id = self.broad.halo_ids[i];
            self.shape_mut(id)?.desc.as_mut().ok_or(BAD)?.shape =
                Shape3d::TriMesh(patch.active.clone());
        }
        Ok(())
    }
    pub(super) fn refresh_halos(&mut self, start: usize, patches: &[PreparedHaloPatch3d]) -> Res {
        self.apply_prepared_halo_patches(patches)?;
        self.broad.halo_ids.sort_unstable();
        let mode = self.s.config.simd_mode;
        let mut dirty = Vec::new();
        for &area in &self.broad.chunk_dirty_bounds[start..] {
            self.s.chunks.tree.query_aabb_with(
                // BLAS bounds exclude ghosts. Pad each side by 1e-4 plus an ULP for welded seams.
                chunk_search(area, 2e-4),
                CollisionFilter::ALL,
                mode,
                |i| dirty.push(i),
            );
        }
        dirty.sort_unstable();
        dirty.dedup();
        for i in dirty {
            let chunks = &self.s.chunks;
            let c = &chunks.entries[i as usize];
            let Some((_, _, source)) = &c.stream else {
                continue;
            };
            let Shape3d::TriMesh(mesh) = &source.shape else {
                continue;
            };
            let id = c.leaves[0].1;
            if mesh.ghost_halo().is_empty() || self.broad.halo_ids.binary_search(&id).is_ok() {
                continue;
            }
            let mut neighbors = Vec::new();
            chunks.tree.query_aabb_with(
                halo_area(mesh, c.blas.origin),
                CollisionFilter::ALL,
                mode,
                |j| {
                    if i != j
                        && let Some((_, _, blob)) = &chunks.entries[j as usize].stream
                    {
                        neighbors.push(blob.as_ref());
                    }
                },
            );
            let patch = prepare_static_chunk_halo(source, &neighbors)?;
            if let Shape3d::TriMesh(current) = &self.s.shape(id)?.data().shape
                && current.ghost_halo() == patch.active.ghost_halo()
            {
                continue;
            }
            self.shape_mut(id)?.desc.as_mut().ok_or(BAD)?.shape = Shape3d::TriMesh(patch.active);
        }
        Ok(())
    }
}

impl Operation {
    pub(in crate::world) fn rebase<P: WorldPos3>(&mut self, delta: DVec3) -> Res {
        if let Some(blob) = &mut self.blob {
            let blas = &mut Arc::make_mut(blob).blas;
            blas.origin = P::from_dvec3(host::subtract(blas.origin, delta)).to_dvec3();
            if blas.tree.leaf_count() > 0 {
                let bounds = blas.world_bounds_f32();
                finite(
                    blas.origin.is_finite() && bounds.min.is_finite() && bounds.max.is_finite(),
                )?;
            } else {
                finite(blas.origin.is_finite())?;
            }
        }
        Ok(())
    }
}

#[test]
fn non_dyadic_halo_keys() {
    let a = DVec3::X * (10. + f64::from(0.3_f32));
    let b = DVec3::X * f64::from(10.3_f32);
    assert_eq!(
        face_key([a, a + DVec3::Y, a + DVec3::Z]),
        face_key([b, b + DVec3::Y, b + DVec3::Z])
    );
}
