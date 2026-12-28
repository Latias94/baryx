//! Offline fracture archive built from cooked convex hulls.
use crate::{
    BinaryBudget, BinaryLimits, ConvexHull3d, VhacdOutput, decode_cooked_hulls_with_budget,
    encode_cooked_hulls,
};
use alloc::vec::Vec;
use baryx_foundation::{
    BinaryLimitKind,
    binary::{BinaryReader, BinaryWriter},
    error::PhysicsError::{
        self, BinaryChecksum, BinaryMalformed, BinarySchema, CapacityExceeded, InvalidParameter,
    },
    hash::CanonicalHasher,
    math::{DQuat, DVec3, Quat, Transform3, Vec3, canonicalize_zero_f32},
};

/// Fracture archive signature.
pub const COOKED_FRACTURE_MAGIC: &[u8; 8] = b"BARYXFRC";
/// Fracture archive schema version.
pub const COOKED_FRACTURE_VERSION: u32 = 1;

/// Per-hull placement and support metadata.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct CookedFractureChunk {
    /// Pose in asset coordinates.
    pub local_transform: Transform3,
    /// Whether the chunk supplies structural support.
    pub anchored: bool,
}

/// Bond between hulls in asset coordinates.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CookedFractureBond {
    /// Lower chunk index.
    pub a: u32,
    /// Higher chunk index.
    pub b: u32,
    /// Center of the estimated contact patch.
    pub centroid: Vec3,
    /// Direction from the lower chunk to the higher chunk.
    pub normal: Vec3,
    /// Estimated contact-patch area.
    pub area: f32,
    /// Initial damage capacity.
    pub strength: f32,
    /// Impulse dead zone.
    pub impulse_threshold: f32,
}

/// Validated cooked hulls, chunk metadata and CSR adjacency.
#[derive(Clone, Debug)]
pub struct CookedFractureBlob {
    geometry: VhacdOutput,
    chunks: Vec<CookedFractureChunk>,
    bonds: Vec<CookedFractureBond>,
    offsets: Vec<u32>,
    adjacency: Vec<u32>,
    digest: [u8; 32],
}

struct FractureDigest {
    hash: CanonicalHasher,
    len: u64,
    tail: [u8; 4],
}

impl FractureDigest {
    fn new() -> Self {
        Self {
            hash: CanonicalHasher::new("BARYXFRC.v1"),
            len: 0,
            tail: [0; 4],
        }
    }

    fn update(&mut self, mut bytes: &[u8]) {
        let pending = (self.len % 4) as usize;
        self.len += bytes.len() as u64;
        if pending != 0 {
            let consumed = bytes.len().min(4 - pending);
            self.tail[pending..pending + consumed].copy_from_slice(&bytes[..consumed]);
            if pending + consumed < 4 {
                return;
            }
            self.hash.push_u32(u32::from_le_bytes(self.tail));
            bytes = &bytes[consumed..];
        }
        let (words, end) = bytes.as_chunks::<4>();
        for word in words {
            self.hash.push_u32(u32::from_le_bytes(*word));
        }
        self.tail[..end.len()].copy_from_slice(end);
    }

    fn finalize(mut self) -> [u8; 32] {
        // The v1 format widens each trailing byte separately.
        for &byte in &self.tail[..(self.len % 4) as usize] {
            self.hash.push_u32(u32::from(byte));
        }
        self.hash.push_u64(self.len);
        self.hash.finalize()
    }
}

fn digest(bytes: &[u8]) -> [u8; 32] {
    let mut digest = FractureDigest::new();
    digest.update(bytes);
    digest.finalize()
}

fn finite_f32_bytes(value: f32) -> Result<[u8; 4], PhysicsError> {
    if !value.is_finite() {
        return Err(PhysicsError::NonFinite);
    }
    Ok(canonicalize_zero_f32(value).to_le_bytes())
}

fn adjacency(
    count: usize,
    bonds: &[CookedFractureBond],
) -> Result<(Vec<u32>, Vec<u32>), PhysicsError> {
    if count == 0 || bonds.len() > u32::MAX as usize / 2 {
        return Err(BinaryMalformed);
    }
    let mut offsets = alloc::vec![0; count + 1];
    let mut previous = None;
    for bond in bonds {
        let key = (bond.a, bond.b);
        if previous.is_some_and(|previous| previous >= key)
            || bond.a >= bond.b
            || bond.b as usize >= count
            || !bond.centroid.is_finite()
            || !bond.normal.is_finite()
            || (bond.normal.length_squared() - 1.0).abs() > 8.0 * f32::EPSILON
            || !bond.area.is_finite()
            || bond.area <= 0.0
            || !bond.strength.is_finite()
            || bond.strength <= 0.0
            || !bond.impulse_threshold.is_finite()
            || bond.impulse_threshold < 0.0
        {
            return Err(BinaryMalformed);
        }
        previous = Some(key);
        offsets[bond.a as usize + 1] += 1;
        offsets[bond.b as usize + 1] += 1;
    }
    for index in 1..offsets.len() {
        offsets[index] += offsets[index - 1];
    }
    let mut cursor = offsets.clone();
    let mut indices = alloc::vec![0; bonds.len() * 2];
    for (index, bond) in bonds.iter().enumerate() {
        for endpoint in [bond.a, bond.b] {
            let next = &mut cursor[endpoint as usize];
            indices[*next as usize] = index as u32;
            *next += 1;
        }
    }
    Ok((offsets, indices))
}

const MAX_CHUNKS: usize = 256;
const MAX_NESTED_BYTES: usize = 16 << 20;
// Each chunk has a flag, seven floats and a CSR offset. Each bond adds
// two endpoints, nine floats and two CSR entries. One terminal offset follows.
const CHUNK_BYTES: usize = 1 + 7 * 4 + 4;
const BOND_BYTES: usize = (2 + 9 + 2) * 4;

fn valid_pose(pose: Transform3) -> bool {
    let q = pose.q;
    let norm = q.x * q.x + q.y * q.y + q.z * q.z + q.w * q.w;
    pose.p.is_finite() && (0.999..=1.001).contains(&norm)
}

fn read_vec(reader: &mut BinaryReader<'_>) -> Result<Vec3, PhysicsError> {
    Ok(Vec3::new(
        reader.finite_f32()?,
        reader.finite_f32()?,
        reader.finite_f32()?,
    ))
}

impl CookedFractureBlob {
    /// Cooked hull geometry in chunk order.
    pub fn hulls(&self) -> &[ConvexHull3d] {
        &self.geometry.hulls
    }
    /// Placement and anchor metadata in chunk order.
    pub fn chunks(&self) -> &[CookedFractureChunk] {
        &self.chunks
    }
    /// Bonds in endpoint order.
    pub fn bonds(&self) -> &[CookedFractureBond] {
        &self.bonds
    }
    /// CSR row offsets including the terminal offset.
    pub fn adjacency_offsets(&self) -> &[u32] {
        &self.offsets
    }
    /// CSR bond indices.
    pub fn adjacency_bonds(&self) -> &[u32] {
        &self.adjacency
    }
    /// Canonical archive digest.
    pub fn digest(&self) -> [u8; 32] {
        self.digest
    }

    /// Encodes a versioned fracture archive with a trailing digest.
    pub fn encode_bytes(&self) -> Result<Vec<u8>, PhysicsError> {
        let nested = encode_cooked_hulls(&self.geometry)?;
        let mut bytes = Vec::new();
        let mut writer = BinaryWriter::new(&mut bytes);
        self.write_archive_body(&nested, |field| writer.bytes(field))?;
        let sum = digest(&bytes);
        BinaryWriter::new(&mut bytes).bytes(&sum)?;
        Ok(bytes)
    }

    fn write_archive_body(
        &self,
        nested: &[u8],
        mut write: impl FnMut(&[u8]) -> Result<(), PhysicsError>,
    ) -> Result<(), PhysicsError> {
        write(COOKED_FRACTURE_MAGIC)?;
        write(&COOKED_FRACTURE_VERSION.to_le_bytes())?;
        for count in [nested.len(), self.chunks.len(), self.bonds.len()] {
            write(
                &u32::try_from(count)
                    .map_err(|_| CapacityExceeded)?
                    .to_le_bytes(),
            )?;
        }
        write(nested)?;
        for chunk in &self.chunks {
            write(&[u8::from(chunk.anchored)])?;
            let pose = chunk.local_transform;
            for value in [pose.p.x, pose.p.y, pose.p.z]
                .into_iter()
                .chain([pose.q.x, pose.q.y, pose.q.z, pose.q.w])
            {
                write(&finite_f32_bytes(value)?)?;
            }
        }
        for bond in &self.bonds {
            write(&bond.a.to_le_bytes())?;
            write(&bond.b.to_le_bytes())?;
            for value in [bond.centroid.x, bond.centroid.y, bond.centroid.z]
                .into_iter()
                .chain([bond.normal.x, bond.normal.y, bond.normal.z])
                .chain([bond.area, bond.strength, bond.impulse_threshold])
            {
                write(&finite_f32_bytes(value)?)?;
            }
        }
        for &index in self.offsets.iter().chain(&self.adjacency) {
            write(&index.to_le_bytes())?;
        }
        Ok(())
    }

    /// Decodes an untrusted archive using default limits.
    pub fn decode_bytes(bytes: &[u8]) -> Result<Self, PhysicsError> {
        Self::decode_bytes_with_limits(bytes, BinaryLimits::default())
    }

    /// Decodes an archive with explicit limits. Chunks count toward the shape
    /// limit, bonds toward the joint limit, and nested hulls consume the same
    /// byte, vertex and triangle budgets as the enclosing archive.
    pub fn decode_bytes_with_limits(
        bytes: &[u8],
        limits: BinaryLimits,
    ) -> Result<Self, PhysicsError> {
        Self::decode_bytes_with_budget(bytes, &mut BinaryBudget::new(limits))
    }

    /// Decodes an archive using a shared cumulative budget.
    pub fn decode_bytes_with_budget(
        bytes: &[u8],
        budget: &mut BinaryBudget,
    ) -> Result<Self, PhysicsError> {
        baryx_foundation::binary::check_limit(
            BinaryLimitKind::TotalBytes,
            budget
                .used(BinaryLimitKind::TotalBytes)
                .checked_add(bytes.len())
                .ok_or(CapacityExceeded)?,
            budget.limits().max_total_bytes,
        )?;
        let end = bytes.len().checked_sub(32).ok_or(BinaryMalformed)?;
        let mut reader = BinaryReader::new(&bytes[..end]);
        if reader.bytes(8)? != COOKED_FRACTURE_MAGIC || reader.u32()? != COOKED_FRACTURE_VERSION {
            return Err(BinarySchema);
        }
        let nested_len = reader.u32()? as usize;
        let count = reader.u32()? as usize;
        let bond_count = reader.u32()? as usize;
        if !(1..=MAX_CHUNKS).contains(&count)
            || bond_count > count * (count - 1) / 2
            || nested_len > MAX_NESTED_BYTES
        {
            return Err(BinaryMalformed);
        }
        let nested = reader.bytes(nested_len)?;
        let tail = count
            .checked_mul(CHUNK_BYTES)
            .and_then(|size| size.checked_add(4))
            .and_then(|size| size.checked_add(bond_count.checked_mul(BOND_BYTES)?));
        if tail != Some(reader.remaining()) {
            return Err(BinaryMalformed);
        }
        let digest = digest(&bytes[..end]);
        if digest != bytes[end..] {
            return Err(BinaryChecksum);
        }
        budget.charge(BinaryLimitKind::TotalBytes, bytes.len() - nested_len)?;
        budget.charge(BinaryLimitKind::Joints, bond_count)?;
        // Bound the inner v1 hull count before the nested decoder reserves any
        // topology, even when the caller supplied an unbounded shared budget.
        if nested.get(16..20) != Some(&(count as u32).to_le_bytes()[..]) {
            return Err(BinaryMalformed);
        }
        let geometry = decode_cooked_hulls_with_budget(nested, budget)?;
        if geometry.hulls.len() != count {
            return Err(BinaryMalformed);
        }
        let mut chunks = Vec::with_capacity(count);
        for _ in 0..count {
            let anchored = match reader.u8()? {
                0 => false,
                1 => true,
                _ => return Err(BinaryMalformed),
            };
            let p = read_vec(&mut reader)?;
            let q = Quat {
                x: reader.finite_f32()?,
                y: reader.finite_f32()?,
                z: reader.finite_f32()?,
                w: reader.finite_f32()?,
            };
            if !valid_pose(Transform3 { p, q }) {
                return Err(BinaryMalformed);
            }
            chunks.push(CookedFractureChunk {
                local_transform: Transform3 { p, q },
                anchored,
            });
        }
        let mut bonds = Vec::with_capacity(bond_count);
        for _ in 0..bond_count {
            bonds.push(CookedFractureBond {
                a: reader.u32()?,
                b: reader.u32()?,
                centroid: read_vec(&mut reader)?,
                normal: read_vec(&mut reader)?,
                area: reader.finite_f32()?,
                strength: reader.finite_f32()?,
                impulse_threshold: reader.finite_f32()?,
            });
        }
        let (offsets, adjacency) = adjacency(count, &bonds)?;
        for &index in offsets.iter().chain(&adjacency) {
            if reader.u32()? != index {
                return Err(BinaryMalformed);
            }
        }
        Ok(Self {
            geometry,
            chunks,
            bonds,
            offsets,
            adjacency,
            digest,
        })
    }
}

/// Builds positive-area bonds between opposing convex faces within proximity.
pub fn build_fracture_blob_from_hulls(
    hulls: Vec<ConvexHull3d>,
    chunks: Vec<CookedFractureChunk>,
    proximity: f32,
    strength: f32,
    impulse_threshold: f32,
) -> Result<CookedFractureBlob, PhysicsError> {
    if hulls.len() != chunks.len()
        || hulls.is_empty()
        || hulls.len() > MAX_CHUNKS
        || chunks.iter().any(|c| !valid_pose(c.local_transform))
        || !proximity.is_finite()
        || proximity < 0.0
        || !strength.is_finite()
        || strength <= 0.0
        || !impulse_threshold.is_finite()
        || impulse_threshold < 0.0
    {
        return Err(InvalidParameter);
    }
    let bounds: Vec<_> = hulls
        .iter()
        .zip(&chunks)
        .map(|(hull, chunk)| {
            // Use the same rotation representative as the exact interface
            // test without changing the caller's serialized pose.
            let q = DQuat::from_f32(chunk.local_transform.q.canonical_hemisphere());
            hull.vertices()
                .iter()
                .map(|&point| q.rotate_vec3(DVec3::from(point)))
                .fold(
                    (DVec3::splat(f64::INFINITY), DVec3::splat(f64::NEG_INFINITY)),
                    |(lo, hi), point| (lo.min(point), hi.max(point)),
                )
        })
        .zip(&hulls)
        .map(|((lo, hi), h)| {
            let r = DVec3::splat(f64::from(h.radius()));
            (lo - r, hi + r)
        })
        .collect();
    if bounds
        .iter()
        .any(|(lo, hi)| !lo.is_finite() || !hi.is_finite())
    {
        return Err(InvalidParameter);
    }
    let mut bonds = Vec::new();
    for (left, &(lo, hi)) in bounds.iter().enumerate() {
        for (right, &(other_lo, other_hi)) in bounds.iter().enumerate().skip(left + 1) {
            // Rotate once per shard. Compare each pair in the left shard's
            // frame so adding a world translation cannot round away a gap.
            let delta = DVec3::from(chunks[right].local_transform.p)
                - DVec3::from(chunks[left].local_transform.p);
            let gap = lo.max(other_lo + delta) - hi.min(other_hi + delta);
            let scale = lo
                .abs()
                .max(hi.abs())
                .max(other_lo.abs())
                .max(other_hi.abs());
            // Keep a conservative allowance for rounding each pose on its own axis.
            let pose = DVec3::from(chunks[left].local_transform.p)
                .abs()
                .max(DVec3::from(chunks[right].local_transform.p).abs());
            let tol = (scale * 16.).max(pose * 0.5) * f64::from(f32::EPSILON);
            let limit = DVec3::splat(f64::from(proximity)) + tol;
            if gap.x > limit.x || gap.y > limit.y || gap.z > limit.z {
                continue;
            }
            let Some(interface) = baryx_geom3d::manifold::convex_interface_3d(
                &hulls[left],
                chunks[left].local_transform,
                &hulls[right],
                chunks[right].local_transform,
                proximity,
            ) else {
                continue;
            };
            bonds.push(CookedFractureBond {
                a: left as u32,
                b: right as u32,
                centroid: interface.centroid,
                normal: interface.normal,
                area: interface.area,
                strength,
                impulse_threshold,
            });
        }
    }
    let (offsets, adjacency) = adjacency(chunks.len(), &bonds)?;
    let mut blob = CookedFractureBlob {
        geometry: VhacdOutput {
            hulls,
            voxel_count: 0,
            grid_dims: [0; 3],
            voxel_size: 0.0,
            total_volume: 0.0,
            total_concavity: 0.0,
        },
        chunks,
        bonds,
        offsets,
        adjacency,
        digest: [0; 32],
    };
    let nested = encode_cooked_hulls(&blob.geometry)?;
    let mut hasher = FractureDigest::new();
    blob.write_archive_body(&nested, |field| {
        hasher.update(field);
        Ok(())
    })?;
    blob.digest = hasher.finalize();
    Ok(blob)
}
