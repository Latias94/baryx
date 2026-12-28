use super::*;

/// Index of a body inside a prepared cell.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub struct LocalBodyId(pub u32);
/// Index of a shape inside a prepared cell.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub struct LocalShapeId(pub u32);
/// Index of a joint inside a prepared cell.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub struct LocalJointId(pub u32);
/// Stable application key for a streamed cell.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct CellKey3d(pub u64);

/// Body and shapes prepared before they are published to a world.
#[derive(Clone, Debug)]
pub struct PreparedBody3d<P = Vec3> {
    /// Body creation descriptor.
    pub body: BodyDesc3d<P>,
    /// Shapes attached to this body in input order.
    pub shapes: Vec<ShapeDesc3d>,
}
/// Shape record associated with a local body.
#[derive(Clone, Debug)]
pub struct PreparedShape3d {
    /// Local owner body.
    pub body: LocalBodyId,
    /// Shape creation descriptor.
    pub shape: ShapeDesc3d,
}
/// Joint record with endpoints expressed as local body indices.
#[derive(Clone, Copy, Debug)]
pub struct PreparedJoint3d {
    /// Joint descriptor; endpoint handles are replaced during commit.
    pub joint: JointDesc3d,
    /// Local endpoint A.
    pub body_a: LocalBodyId,
    /// Local endpoint B.
    pub body_b: LocalBodyId,
}
/// Upper bounds used to reserve world storage before publication.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct CellCapacityRequirements3d {
    /// Number of bodies.
    pub bodies: usize,
    /// Number of shapes.
    pub shapes: usize,
    /// Number of joints.
    pub joints: usize,
}
/// Cell data suitable for validation on a worker thread before publication.
#[derive(Clone, Debug)]
pub struct PreparedPhysicsCell3d<P = Vec3> {
    /// Stable cell key.
    pub key: CellKey3d,
    /// Body records. Shape descriptors are owned by each body.
    pub bodies: Vec<PreparedBody3d<P>>,
    /// Joint records.
    pub joints: Vec<PreparedJoint3d>,
}
impl<P: WorldPos3> PreparedPhysicsCell3d<P> {
    /// Validate descriptors and local references without accessing a world.
    /// World limits, path handles and world-space bounds are checked at commit.
    pub fn validate(&self) -> Res<CellCapacityRequirements3d> {
        let mut shapes = 0usize;
        for body in &self.bodies {
            validate_body(&body.body)?;
            shapes = shapes
                .checked_add(body.shapes.len())
                .ok_or(PhysicsError::CapacityExceeded)?;
            for shape in &body.shapes {
                validate_shape(&mut shape.clone(), body.body.body_type)?;
            }
        }
        for record in &self.joints {
            check((record.body_a.0 as usize) < self.bodies.len())?;
            check((record.body_b.0 as usize) < self.bodies.len())?;
            // The descriptor's placeholder handles need not be distinct.
            let mut joint = record.joint;
            joint.body_a = BodyId::from_raw(record.body_a.0, 1);
            joint.body_b = BodyId::from_raw(record.body_b.0, 1);
            joint.validate()?;
        }
        Ok(CellCapacityRequirements3d {
            bodies: self.bodies.len(),
            shapes,
            joints: self.joints.len(),
        })
    }
}
/// Handles created by one atomic cell mount.
#[derive(Clone, Debug)]
pub struct MountedCellHandle3d {
    /// Mounted cell key.
    pub key: CellKey3d,
    /// Body handles in local body order.
    pub bodies: Vec<BodyId>,
    /// Shape handles in body-major order.
    pub shapes: Vec<ShapeId>,
    /// Joint handles in local joint order.
    pub joints: Vec<JointId>,
}
impl MountedCellHandle3d {
    /// Resolve a local body index in this mount.
    pub fn body(&self, id: LocalBodyId) -> Option<BodyId> {
        self.bodies.get(id.0 as usize).copied()
    }
    /// Resolve a body-major shape index in this mount.
    pub fn shape(&self, id: LocalShapeId) -> Option<ShapeId> {
        self.shapes.get(id.0 as usize).copied()
    }
    /// Resolve a local joint index in this mount.
    pub fn joint(&self, id: LocalJointId) -> Option<JointId> {
        self.joints.get(id.0 as usize).copied()
    }
}
/// Maximum chunk operations consumed by one budgeted commit.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct StreamingBudget3d {
    /// Deterministic count of due queue operations to commit.
    pub work_units: usize,
}
/// Approximate retained streaming memory, reported in bytes.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct StreamingMemoryStats3d {
    /// Mounted chunk count.
    pub mounted_chunks: usize,
    /// Queued chunk operation count.
    pub queued_operations: usize,
    /// Retained chunk records, leaf mappings, TLAS, dirty bounds and queue storage.
    /// Excludes shared source geometry and BLAS assets.
    pub capacity_bytes: usize,
}

impl<P: WorldPos3> World3dCore<P> {
    /// Cumulative TLAS rebuilds performed by queued streaming transactions.
    pub fn streaming_tlas_rebuilds(&self) -> u64 {
        self.broad.tlas_rebuilds
    }

    /// Cumulative awake proxy queries against the chunk TLAS during publication.
    pub fn streaming_awake_queries(&self) -> u64 {
        self.broad.chunk_awake_queries
    }

    /// Mount a prepared cell atomically. An error restores the original world.
    pub fn commit_prepared_cell(
        &mut self,
        cell: &PreparedPhysicsCell3d<P>,
    ) -> Res<MountedCellHandle3d> {
        let capacities = cell.validate()?;
        let mut mounted = MountedCellHandle3d {
            key: cell.key,
            bodies: Vec::with_capacity(capacities.bodies),
            shapes: Vec::with_capacity(capacities.shapes),
            joints: Vec::with_capacity(capacities.joints),
        };
        self.transaction(|world| {
            let items: Vec<_> = cell
                .bodies
                .iter()
                .map(|b| BodyBatchItem3d {
                    body: b.body,
                    shapes: &b.shapes,
                    enabled: true,
                })
                .collect();
            world.create_bodies_batch(&items, &mut mounted.bodies)?;
            for &id in &mounted.bodies {
                let start = mounted.shapes.len();
                let mut next = world.s.sim(world.s.slot(id)?).head;
                while let Some(shape) = next {
                    mounted.shapes.push(shape);
                    next = world.s.shape(shape)?.next;
                }
                mounted.shapes[start..].reverse();
            }
            for record in &cell.joints {
                let mut joint = record.joint;
                joint.body_a = mounted.body(record.body_a).ok_or(BAD)?;
                joint.body_b = mounted.body(record.body_b).ok_or(BAD)?;
                mounted.joints.push(world.create_joint(joint)?);
            }
            Ok(())
        })?;
        Ok(mounted)
    }

    /// Remove a mounted cell atomically, skipping retired generations.
    /// A null handle indicates a malformed mount record.
    pub fn unload_cell(&mut self, mounted: &MountedCellHandle3d) -> Res {
        fn live(pool: &IdPool, index: u32, generation: u32) -> Res<bool> {
            if generation == 0 {
                return Err(BAD);
            }
            Ok(pool.is_valid(index, generation))
        }
        self.transaction(|world| {
            for &joint in mounted.joints.iter().rev() {
                if live(&world.s.ids.joint, joint.index, joint.generation)? {
                    world.destroy_joint(joint)?;
                }
            }
            for &shape in mounted.shapes.iter().rev() {
                if live(&world.s.ids.shape, shape.index, shape.generation)? {
                    world.detach_shape(shape)?;
                }
            }
            for &body in mounted.bodies.iter().rev() {
                if live(&world.s.ids.body, body.index, body.generation)? {
                    world.destroy_body(body)?;
                }
            }
            Ok(())
        })
    }

    /// Commit at most the requested number of due streaming operations.
    pub fn commit_due_budgeted(&mut self, budget: StreamingBudget3d) -> Res<usize> {
        self.commit_due_count(false, budget.work_units)
    }

    /// Return approximate retained streaming storage.
    pub fn streaming_memory_stats(&self) -> StreamingMemoryStats3d {
        StreamingMemoryStats3d {
            mounted_chunks: self.s.chunks.entries.len(),
            queued_operations: self.s.queue.len(),
            capacity_bytes: self.s.chunks.capacity_bytes()
                + self.broad.chunk_dirty_bounds.capacity() * ::core::mem::size_of::<Aabb3>()
                + self.s.queue.capacity() * ::core::mem::size_of::<query::streaming::Operation>(),
        }
    }
}
