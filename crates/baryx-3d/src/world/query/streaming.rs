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
        let n = self
            .s
            .queue
            .partition_point(|op| op.tick() <= self.s.tick)
            .min(limit);
        if n == 0 {
            return Ok(0);
        }
        let last = self.s.queue[n - 1].order;
        if self.s.queue[..n]
            .iter()
            .any(|op| op.blob.is_some() || self.static_chunk(op.order.1).is_some())
        {
            let apply = |w: &mut Self| {
                for i in 0..n {
                    let op = w.s.queue[i].clone();
                    w.apply_chunk(&op)?;
                }
                // No traversal observes intermediate entry indices during the batch.
                Arc::make_mut(&mut w.s.chunks).rebuild();
                w.broad.tlas_rebuilds = w.broad.tlas_rebuilds.wrapping_add(1);
                w.refresh_halos()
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
        self.broad.chunk_dirty_bounds.push(bounds);
        self.dirty = true;
        Ok(())
    }
}

impl<P: WorldPos3> World3dCore<P> {
    // The immutable source retains the complete halo. Snapshot instance pages
    // hold only the neighbors whose triangles are present on this timeline.
    pub(super) fn refresh_halos(&mut self) -> Res {
        fn key(t: [DVec3; 3]) -> [[u64; 3]; 3] {
            let [a, b, c] =
                t.map(|p| [p.x, p.y, p.z].map(|v| if v == 0. { 0 } else { v.to_bits() }));
            [a, b, c].min([b, c, a]).min([c, a, b])
        }
        // Only index faces requested by a boundary. Cyclic rotations preserve winding.
        let mut boundary = Vec::new();
        for c in &self.s.chunks.entries {
            if let Some((_, _, blob)) = &c.stream
                && let Shape3d::TriMesh(m) = &blob.shape
            {
                boundary.extend(
                    m.ghost_halo()
                        .iter()
                        .map(|t| (key(t.map(|v| c.blas.origin.offset(v))), c.id, false)),
                );
            }
        }
        if boundary.is_empty() {
            return Ok(());
        }
        boundary.sort_unstable_by_key(|r| r.0);
        for c in &self.s.chunks.entries {
            if let Some((_, _, blob)) = &c.stream
                && let Shape3d::TriMesh(m) = &blob.shape
            {
                for t in m.indices() {
                    let face = key(t.map(|i| c.blas.origin.offset(m.vertices()[i as usize])));
                    let i = boundary.partition_point(|r| r.0 < face);
                    for r in boundary[i..].iter_mut().take_while(|r| r.0 == face) {
                        r.2 |= r.1 != c.id;
                    }
                }
            }
        }
        for i in 0..self.s.chunks.entries.len() {
            let c = &self.s.chunks.entries[i];
            let Some((_, _, source)) = &c.stream else {
                continue;
            };
            let Shape3d::TriMesh(mesh) = &source.shape else {
                continue;
            };
            if mesh.ghost_halo().is_empty() {
                continue;
            }
            let id = c.leaves[0].1;
            let mut active = Vec::new();
            for &face in mesh.ghost_halo() {
                let vertices = face.map(|v| c.blas.origin.offset(v));
                let k = key(vertices);
                let start = boundary.partition_point(|r| r.0 < k);
                if boundary[start..]
                    .iter()
                    .take_while(|r| r.0 == k)
                    .any(|r| r.1 == c.id && r.2)
                {
                    active.push(face);
                }
            }
            if let Shape3d::TriMesh(current) = &self.s.shape(id)?.data().shape
                && current.ghost_halo() == active
            {
                continue;
            }
            let mesh = mesh.with_active_halo(active)?;
            self.shape_mut(id)?.desc.as_mut().ok_or(BAD)?.shape = Shape3d::TriMesh(Arc::new(mesh));
        }
        Ok(())
    }
}

impl Operation {
    pub(in crate::world) fn rebase<P: WorldPos3>(&mut self, delta: DVec3) -> Res {
        if let Some(blob) = &mut self.blob {
            let blas = &mut Arc::make_mut(blob).blas;
            blas.origin = P::from_dvec3(host::subtract(blas.origin, delta)).to_dvec3();
            let bounds = blas.world_bounds_f32();
            finite(blas.origin.is_finite() && bounds.min.is_finite() && bounds.max.is_finite())?;
        }
        Ok(())
    }
}
