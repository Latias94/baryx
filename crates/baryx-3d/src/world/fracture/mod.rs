//! Deterministic structural support and debris lifecycle.
use super::*;
mod asset;
mod damage;
mod debris;
mod graph;
pub use asset::*;
pub use damage::*;
pub use debris::*;
pub use graph::FractureGraph3d;
use graph::{mark, marked};

/// One committed topology change. Chunks sharing a new body form one component.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FractureEvent3d {
    /// Index in the asset's canonical bond table.
    BondBroken(u32),
    /// A released chunk and its new owner.
    ChunkReleased {
        /// Asset chunk index.
        chunk: u32,
        /// New dynamic owner.
        body: BodyId,
    },
}

/// Reusable fracture rollback state. Pair it with a snapshot of the same world tick.
#[derive(Clone, Debug, Default)]
pub struct FractureState3d {
    asset_digest: [u8; 32],
    parent: BodyId,
    bond_health: Vec<f32>,
    broken_bonds: Vec<u64>,
    released_chunks: Vec<u64>,
    chunk_owner_body: Vec<BodyId>,
}

impl FractureState3d {
    fn copy_from(&mut self, source: &Self) {
        self.asset_digest = source.asset_digest;
        self.parent = source.parent;
        self.bond_health.clone_from(&source.bond_health);
        self.broken_bonds.clone_from(&source.broken_bonds);
        self.released_chunks.clone_from(&source.released_chunks);
        self.chunk_owner_body.clone_from(&source.chunk_owner_body);
    }

    /// Digest of asset identity, ownership, and all accumulated damage.
    pub fn digest(&self) -> [u8; 32] {
        let mut hash = CanonicalHasher::new("baryx.fracture.state.v1");
        for word in self.asset_digest.as_chunks::<4>().0 {
            hash.push_u32(u32::from_le_bytes(*word));
        }
        hash.push_u64(self.parent.raw());
        for &health in &self.bond_health {
            hash.push_u32(health.to_bits());
        }
        for &word in self.broken_bonds.iter().chain(&self.released_chunks) {
            hash.push_u64(word);
        }
        for &owner in &self.chunk_owner_body {
            hash.push_u64(owner.raw());
        }
        hash.finalize()
    }
}

/// Runtime fracture instance with preallocated graph and transaction storage.
pub struct FractureSystem3d {
    asset: Arc<FractureAsset3d>,
    shapes: Vec<ShapeId>,
    state: FractureState3d,
    undo: FractureState3d,
    events: Vec<FractureEvent3d>,
    queue: Vec<u32>,
    visited: Vec<u64>,
}

/// One runtime instance of a shared fracture asset.
pub type FractureInstance3d = FractureSystem3d;

impl FractureSystem3d {
    /// Draw bonds from green through yellow to red as their strength is depleted.
    pub fn debug_draw<P: WorldPos3>(
        &self,
        world: &World3dCore<P>,
        origin: DVec3,
        draw: &mut impl DebugDraw3d,
    ) {
        let endpoint = |index: u32| {
            let shape = world.s.shape(self.shapes[index as usize]).ok()?;
            let body = world.s.sim(world.s.slot(shape.owner).ok()?);
            Some(query::instance(body, shape.data()).sub_to_f32(origin))
        };
        for (bond, &health) in self.asset.bonds.iter().zip(&self.state.bond_health) {
            let (Some(start), Some(end)) = (endpoint(bond.a), endpoint(bond.b)) else {
                continue;
            };
            let damage = clamp_f32(1.0 - health / bond.strength, 0.0, 1.0);
            let red = (min_f32(damage * 2.0, 1.0) * 255.0) as u32;
            let green = (min_f32((1.0 - damage) * 2.0, 1.0) * 255.0) as u32;
            draw.line(start, end, (red << 24) | (green << 16) | 0xff);
        }
    }

    /// Atomically attaches the chunks to an enabled rigid body.
    pub fn attach<P: WorldPos3>(
        world: &mut World3dCore<P>,
        parent: BodyId,
        asset: Arc<FractureAsset3d>,
    ) -> Res<Self> {
        let source = world.s.editable(parent)?;
        check(source.set_index != SET_DISABLED && source.body_type() != BodyType::Kinematic)?;
        check(
            world
                .s
                .ids
                .overrides
                .binary_search_by_key(&parent, |entry| entry.0)
                .is_err(),
        )?;
        check(source.body_type() != BodyType::Dynamic || source.locked_axes().0 == 0)?;
        let count = asset.chunks.len();
        let mut shapes = Vec::with_capacity(count);
        world.transaction(|world| {
            world.prepare_shape_edit_ids();
            for chunk in &asset.chunks {
                shapes.push(world.attach_shape(parent, chunk.shape.clone())?);
            }
            Ok(())
        })?;
        let state = FractureState3d {
            asset_digest: asset.digest,
            parent,
            bond_health: asset.bonds.iter().map(|bond| bond.strength).collect(),
            broken_bonds: alloc::vec![0; asset.bonds.len().div_ceil(64)],
            released_chunks: alloc::vec![0; count.div_ceil(64)],
            chunk_owner_body: alloc::vec![parent; count],
        };
        Ok(Self {
            events: Vec::with_capacity(count + asset.bonds.len()),
            asset,
            shapes,
            undo: state.clone(),
            state,
            queue: Vec::with_capacity(count),
            visited: alloc::vec![0; count.div_ceil(64)],
        })
    }

    /// Current owner for an asset chunk.
    pub fn chunk_owner_body(&self, chunk: u32) -> Option<BodyId> {
        self.state.chunk_owner_body.get(chunk as usize).copied()
    }

    /// Converts a sample from a still-attached fixture into an asset-local event.
    pub fn blast_damage<P: WorldPos3>(
        &self,
        world: &World3dCore<P>,
        sample: ExplosionDamageSample3d<P>,
        radius: f32,
    ) -> Option<FractureDamageEvent3d> {
        if sample.body != self.state.parent {
            return None;
        }
        let chunk = self
            .shapes
            .iter()
            .position(|&shape| shape == sample.shape)?;
        if marked(&self.state.released_chunks, chunk) {
            return None;
        }
        if world.s.shape(sample.shape).ok()?.owner != sample.body {
            return None;
        }
        Some(FractureDamageEvent3d {
            chunk: chunk as u32,
            point: sample.local_point,
            impulse: sample.local_impulse,
            radius,
        })
    }

    /// Changes from the last damage call, in bond order then component and chunk order.
    pub fn events(&self) -> &[FractureEvent3d] {
        &self.events
    }

    /// Accumulates canonicalized damage and splits unsupported components in chunk order.
    pub fn apply_damage<P: WorldPos3>(
        &mut self,
        world: &mut World3dCore<P>,
        events: &mut [FractureDamageEvent3d],
    ) -> Res<usize> {
        self.events.clear();
        self.undo.copy_from(&self.state);
        if !self.accumulate(events)? {
            return Ok(0);
        }
        for index in 0..self.asset.bonds.len() {
            if marked(&self.state.broken_bonds, index) && !marked(&self.undo.broken_bonds, index) {
                self.events.push(FractureEvent3d::BondBroken(index as u32));
            }
        }
        self.visited.copy_from_slice(&self.state.released_chunks);
        let count = self.asset.chunks.len();
        for chunk in 0..count {
            if self.asset.chunks[chunk].anchored && !marked(&self.visited, chunk) {
                self.flood(chunk);
            }
        }
        if self.visited == self.state.released_chunks {
            // No anchor remains. Keep the largest attached component, with
            // the first (lowest-indexed) root winning ties.
            let mut primary = None;
            let mut largest = 0;
            for chunk in 0..count {
                if !marked(&self.visited, chunk) {
                    self.flood(chunk);
                    if self.queue.len() > largest {
                        largest = self.queue.len();
                        primary = Some(chunk);
                    }
                }
            }
            self.visited.copy_from_slice(&self.state.released_chunks);
            if let Some(root) = primary {
                self.flood(root);
            }
        }
        let mut detached = 0;
        let result = world.shape_transaction(|world| {
            for chunk in 0..count {
                if marked(&self.visited, chunk) {
                    continue;
                }
                self.flood(chunk);
                self.queue.sort_unstable();
                let owner = world.split_physical_shapes(
                    self.state.parent,
                    self.queue.len(),
                    |_, index| Ok(self.shapes[self.queue[index] as usize]),
                )?;
                for &released in &self.queue {
                    self.events.push(FractureEvent3d::ChunkReleased {
                        chunk: released,
                        body: owner,
                    });
                    mark(&mut self.state.released_chunks, released as usize);
                    self.state.chunk_owner_body[released as usize] = owner;
                }
                detached += 1;
            }
            Ok(())
        });
        if result.is_err() {
            self.events.clear();
            ::core::mem::swap(&mut self.state, &mut self.undo);
        }
        result.map(|()| detached)
    }

    /// Captures persistent damage and ownership alongside a world snapshot.
    pub fn capture_snapshot(&self, out: &mut FractureState3d) {
        self.capture_state(out);
    }

    /// Restores a matching snapshot and clears transient notifications.
    pub fn restore_snapshot(&mut self, state: &FractureState3d) -> Res {
        self.restore_state(state)
    }

    /// Copies fracture state into a reusable snapshot slot.
    pub fn capture_state(&self, out: &mut FractureState3d) {
        out.copy_from(&self.state);
    }

    /// Restores fracture state after restoring the corresponding world snapshot.
    pub fn restore_state(&mut self, state: &FractureState3d) -> Res {
        check(state.asset_digest == self.state.asset_digest && state.parent == self.state.parent)?;
        self.events.clear();
        self.state.copy_from(state);
        Ok(())
    }
}
