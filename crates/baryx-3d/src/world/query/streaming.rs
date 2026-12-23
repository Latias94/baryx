use super::*;
/// An immutable prepared surface. Cloning a handle shares its acceleration structures.
#[derive(Clone)]
pub struct StaticChunkBlob3d {
    blas: StaticChunkBvh4_3d,
    shape: Shape3d,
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
}
impl Chunks {
    pub(in crate::world) fn hash_stream(&self, h: &mut CanonicalHasher) -> Res {
        h.push_u64(self.entries.len() as u64);
        for c in &self.entries {
            h.push_u32(c.stream.is_some() as u32);
            if let Some((key, revision, _)) = &c.stream {
                h.push_u64(*key);
                h.push_u64(*revision);
            }
        }
        h.push_u64(self.queue.len() as u64);
        for op in &self.queue {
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
        blob: Arc<StaticChunkBlob3d>,
    ) -> Res {
        finite(valid_pos(P::from_dvec3(blob.blas.origin)))?;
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
        check(order.0 >= self.s.tick)?;
        let Err(i) = self
            .s
            .chunks
            .queue
            .binary_search_by_key(&order, |op| op.order)
        else {
            return Err(PhysicsError::DuplicateOrderKey);
        };
        Arc::make_mut(&mut self.s.chunks)
            .queue
            .insert(i, Operation { order, blob });
        Ok(())
    }
    /// Commit all due operations as one transaction, retaining the queue on failure.
    pub fn commit_static_chunks(&mut self) -> Res {
        let n = self
            .s
            .chunks
            .queue
            .partition_point(|op| op.tick() <= self.s.tick);
        if n == 0 {
            return Ok(());
        }
        let mut before = Snapshot::default();
        self.capture_snapshot(&mut before);
        let pending = self.s.chunks.clone();
        for op in &pending.queue[..n] {
            if let Err(e) = self.apply_chunk(op) {
                self.restore_snapshot(&before)?;
                return Err(e);
            }
        }
        Arc::make_mut(&mut self.s.chunks).queue.drain(..n);
        Ok(())
    }
    fn apply_chunk(&mut self, op: &Operation) -> Res {
        let (_, key, rev) = op.order;
        if let Some((old, _)) = self.static_chunk(key) {
            self.unmount_static_chunk(old)?;
        }
        let Some(blob) = &op.blob else { return Ok(()) };
        let p = P::from_dvec3(blob.blas.origin);
        let mut blas = blob.blas.clone();
        blas.origin = p.to_dvec3();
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
        chunks.entries.push(Chunk {
            id,
            body,
            blas,
            leaves: alloc::vec![(0, shape)],
            stream: Some((key, rev, blob.clone())),
        });
        chunks.rebuild();
        self.broad.chunks_changed = true;
        self.dirty = true;
        Ok(())
    }
}
