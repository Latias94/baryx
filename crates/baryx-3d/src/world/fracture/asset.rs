use super::super::*;

/// Collision and mass data for a chunk in asset-local coordinates.
#[derive(Clone, Debug)]
pub struct FractureChunkDesc3d {
    /// Physical convex fixture with its local transform, density and filter.
    pub shape: ShapeDesc3d,
    /// Whether this chunk provides structural support.
    pub anchored: bool,
}

/// Structural connection between two chunks in asset-local coordinates.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct FractureBondDesc3d {
    /// Lower endpoint index.
    pub a: u32,
    /// Higher endpoint index.
    pub b: u32,
    /// Center of the bonded surface.
    pub centroid: Vec3,
    /// Normal from the lower endpoint toward the higher endpoint.
    pub normal: Vec3,
    /// Bond area in square metres.
    pub area: f32,
    /// Initial damage capacity.
    pub strength: f32,
    /// Impulse dead zone applied to each damage event.
    pub impulse_threshold: f32,
}

/// Immutable chunk data and canonical compressed sparse row adjacency.
#[derive(Debug)]
pub struct FractureAsset3d {
    pub(super) chunks: Vec<FractureChunkDesc3d>,
    pub(super) bonds: Vec<FractureBondDesc3d>,
    pub(super) graph: super::FractureGraph3d,
    pub(super) digest: [u8; 32],
}

impl FractureAsset3d {
    /// Validates fixtures and bonds and builds adjacency in ascending bond order.
    pub fn new(
        mut chunks: Vec<FractureChunkDesc3d>,
        mut bonds: Vec<FractureBondDesc3d>,
    ) -> Res<Self> {
        check(
            !chunks.is_empty()
                && chunks.len() < u32::MAX as usize
                && bonds.len() <= u32::MAX as usize / 2,
        )?;
        let mut hash = CanonicalHasher::new("baryx.fracture.asset.v1");
        hash.push_u64(chunks.len() as u64);
        for chunk in &mut chunks {
            check(!chunk.shape.is_sensor && !chunk.shape.shape.is_empty())?;
            validate_shape(&mut chunk.shape, BodyType::Dynamic)?;
            hash.push_u32(u32::from(chunk.anchored));
            rollback::hash_descriptor(&mut hash, &chunk.shape)?;
        }
        for bond in &mut bonds {
            check(bond.a < bond.b && (bond.b as usize) < chunks.len())?;
            finite(
                bond.centroid.is_finite()
                    && bond.normal.is_finite()
                    && bond.area.is_finite()
                    && bond.strength.is_finite()
                    && bond.impulse_threshold.is_finite(),
            )?;
            check(bond.area > 0.0 && bond.strength > 0.0 && bond.impulse_threshold >= 0.0)?;
            bond.normal = bond.normal.normalize_or_zero();
            check(bond.normal != Vec3::ZERO)?;
        }
        bonds.sort_unstable_by_key(|bond| (bond.a, bond.b));
        check(
            !bonds
                .windows(2)
                .any(|pair| (pair[0].a, pair[0].b) == (pair[1].a, pair[1].b)),
        )?;
        let mut offsets = alloc::vec![0; chunks.len() + 1];
        hash.push_u64(bonds.len() as u64);
        for bond in &bonds {
            offsets[bond.a as usize + 1] += 1;
            offsets[bond.b as usize + 1] += 1;
            hash.push_u32(bond.a);
            hash.push_u32(bond.b);
            for value in [bond.centroid.x, bond.centroid.y, bond.centroid.z]
                .into_iter()
                .chain([bond.normal.x, bond.normal.y, bond.normal.z])
                .chain([bond.area, bond.strength, bond.impulse_threshold])
            {
                hash.push_f32(value)?;
            }
        }
        for index in 1..offsets.len() {
            offsets[index] += offsets[index - 1];
        }
        let mut cursor = offsets.clone();
        let mut adjacency = alloc::vec![0; bonds.len() * 2];
        for (index, bond) in bonds.iter().enumerate() {
            for chunk in [bond.a, bond.b] {
                let position = &mut cursor[chunk as usize];
                adjacency[*position as usize] = index as u32;
                *position += 1;
            }
        }
        Ok(Self {
            chunks,
            bonds,
            graph: super::FractureGraph3d { offsets, adjacency },
            digest: hash.finalize(),
        })
    }

    /// Chunks in asset index order.
    pub fn chunks(&self) -> &[FractureChunkDesc3d] {
        &self.chunks
    }

    /// Bonds in ascending endpoint order.
    pub fn bonds(&self) -> &[FractureBondDesc3d] {
        &self.bonds
    }

    /// The immutable support graph shared by all instances.
    pub fn graph(&self) -> &super::FractureGraph3d {
        &self.graph
    }

    /// CSR row offsets, including the terminal offset.
    pub fn adjacency_offsets(&self) -> &[u32] {
        &self.graph.offsets
    }

    /// CSR bond indices.
    pub fn adjacency_bonds(&self) -> &[u32] {
        &self.graph.adjacency
    }
}
