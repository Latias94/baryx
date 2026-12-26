//! Versioned, BLAKE3-authenticated binary cache for cooked convex decompositions (`BARYXVHC` v1).

use crate::VhacdOutput;
use alloc::vec::Vec;
use baryx_foundation::{
    BinaryLimitKind,
    binary::{BinaryLimits, BinaryReader, BinaryWriter, check_limit},
    error::PhysicsError::{
        self, BinaryChecksum, BinaryMalformed, BinarySchema, CapacityExceeded, DegenerateShape,
        NonFinite,
    },
    hash::CanonicalHasher,
    math::Vec3,
};
use baryx_geom3d::ConvexHull3d;

/// Fixed 8-byte wire magic identifying a cooked VHACD compound archive.
pub const COOKED_COMPOUND_MAGIC: &[u8; 8] = b"BARYXVHC";
/// Current schema version for [`CookedCompoundBlob`].
pub const COOKED_COMPOUND_VERSION: u32 = 1;

const CHECKSUM_DOMAIN: &str = "BARYXVHC.v1";
const HEADER_LEN: usize = 64;
const CHECKSUM_LEN: usize = 32;

const MAX_COOKED_HULLS: usize = 256;
const MAX_HULL_VERTICES: usize = 4096;
const MAX_HULL_FACES: usize = 8192;
const MAX_HULL_FACE_INDICES: usize = 32_768;
const MAX_BLOB_BYTES: usize = 16 * 1024 * 1024;

fn compute_checksum(data: &[u8]) -> [u8; 32] {
    let mut hasher = CanonicalHasher::new(CHECKSUM_DOMAIN);
    let (chunks, rem) = data.as_chunks::<4>();
    for chunk in chunks {
        hasher.push_u32(u32::from_le_bytes(*chunk));
    }
    if !rem.is_empty() {
        let mut tail = [0u8; 4];
        tail[..rem.len()].copy_from_slice(rem);
        hasher.push_u32(u32::from_le_bytes(tail));
    }
    hasher.push_u64(data.len() as u64);
    hasher.finalize()
}

/// Authenticated little-endian binary cache storing a complete [`VhacdOutput`].
///
/// Layout (v1):
/// - 64-byte header: magic `b"BARYXVHC"`, `version: u32`, `flags: u32`, `hull_count: u32`,
///   `voxel_count: u64`, `grid_dims: [u32; 3]`, `voxel_size: f32`, `total_volume: f64`,
///   `total_concavity: f64`, `payload_len: u32`.
/// - Payload: `hull_count` records, each storing `convex_radius`, `vertex_count`, `face_count`,
///   `face_index_count`, canonical vertex coordinates, face edge counts (`u16`), and ordered CCW
///   face vertex indices (`u16`) reconstructed via [`ConvexHull3d::from_verified_topology`].
/// - 32-byte trailing BLAKE3 checksum covering the entire header + payload.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CookedCompoundBlob(Vec<u8>);

impl CookedCompoundBlob {
    /// Encodes a [`VhacdOutput`] into a canonical, BLAKE3-authenticated binary blob.
    ///
    /// # Errors
    /// - [`PhysicsError::DegenerateShape`] if `output.hulls` is empty.
    /// - [`PhysicsError::CapacityExceeded`] if hull or topology counts exceed wire limits.
    /// - [`PhysicsError::NonFinite`] if any metadata or vertex coordinate is non-finite.
    pub fn encode(output: &VhacdOutput) -> Result<Self, PhysicsError> {
        let bytes = encode_cooked_hulls(output)?;
        Ok(Self(bytes))
    }

    /// Validates and decodes this blob back into a bit-exact [`VhacdOutput`].
    pub fn decode(&self) -> Result<VhacdOutput, PhysicsError> {
        decode_cooked_hulls(&self.0)
    }

    /// Revalidates the archive with caller-provided ceilings.
    pub fn decode_with_limits(&self, limits: BinaryLimits) -> Result<VhacdOutput, PhysicsError> {
        decode_cooked_hulls_with_limits(&self.0, limits)
    }
    /// Revalidates a trusted archive without resource ceilings.
    pub fn decode_unchecked(&self) -> Result<VhacdOutput, PhysicsError> {
        decode_cooked_hulls_unchecked(&self.0)
    }

    /// Validates and decodes an arbitrary untrusted byte slice without panicking.
    pub fn decode_bytes(bytes: &[u8]) -> Result<VhacdOutput, PhysicsError> {
        decode_cooked_hulls(bytes)
    }

    /// Decodes a borrowed archive with explicit ceilings.
    pub fn decode_bytes_with_limits(
        bytes: &[u8],
        limits: BinaryLimits,
    ) -> Result<VhacdOutput, PhysicsError> {
        decode_cooked_hulls_with_limits(bytes, limits)
    }
    /// Decodes a trusted archive without resource ceilings, retaining wire checks.
    pub fn decode_bytes_unchecked(bytes: &[u8]) -> Result<VhacdOutput, PhysicsError> {
        decode_cooked_hulls_unchecked(bytes)
    }

    /// Validates an owned byte buffer and wraps it as an authenticated [`CookedCompoundBlob`].
    pub fn from_bytes(bytes: Vec<u8>) -> Result<Self, PhysicsError> {
        Self::from_bytes_with_limits(bytes, BinaryLimits::default())
    }
    /// Validates owned bytes from a trusted archive without resource ceilings.
    pub fn from_bytes_unchecked(bytes: Vec<u8>) -> Result<Self, PhysicsError> {
        Self::from_bytes_with_limits(bytes, BinaryLimits::unbounded())
    }
    /// Validates owned bytes with explicit ceilings.
    pub fn from_bytes_with_limits(
        bytes: Vec<u8>,
        limits: BinaryLimits,
    ) -> Result<Self, PhysicsError> {
        decode_cooked_hulls_with_limits(&bytes, limits)?;
        Ok(Self(bytes))
    }

    /// Borrows the canonical wire bytes.
    #[inline]
    pub fn as_bytes(&self) -> &[u8] {
        &self.0
    }

    /// Consumes the blob and returns its underlying wire buffer.
    #[inline]
    pub fn into_bytes(self) -> Vec<u8> {
        self.0
    }

    /// Returns the trailing 32-byte BLAKE3 integrity checksum of this validated blob.
    pub fn checksum(&self) -> [u8; 32] {
        let mut out = [0u8; 32];
        if self.0.len() >= CHECKSUM_LEN {
            out.copy_from_slice(&self.0[self.0.len() - CHECKSUM_LEN..]);
        }
        out
    }
}

/// Encodes a cooked [`VhacdOutput`] into canonical `BARYXVHC` v1 bytes.
///
/// # Errors
/// See [`CookedCompoundBlob::encode`].
pub fn encode_cooked_hulls(output: &VhacdOutput) -> Result<Vec<u8>, PhysicsError> {
    if output.hulls.is_empty() {
        return Err(DegenerateShape);
    }
    if output.hulls.len() > MAX_COOKED_HULLS {
        return Err(CapacityExceeded);
    }
    if !output.voxel_size.is_finite()
        || !output.total_volume.is_finite()
        || !output.total_concavity.is_finite()
    {
        return Err(NonFinite);
    }
    if output.voxel_size < 0.0 || output.total_volume < 0.0 || output.total_concavity < 0.0 {
        return Err(PhysicsError::InvalidParameter);
    }

    let mut payload = Vec::new();
    {
        let mut pw = BinaryWriter::new(&mut payload);
        for hull in &output.hulls {
            let radius = hull.radius();
            if !radius.is_finite() {
                return Err(NonFinite);
            }
            if radius < 0.0 {
                return Err(PhysicsError::InvalidParameter);
            }
            let verts = hull.vertices();
            let (face_indices, face_counts) = hull.face_loops_flat();
            if verts.len() < 4 || face_counts.len() < 4 {
                return Err(DegenerateShape);
            }
            if verts.len() > MAX_HULL_VERTICES
                || face_counts.len() > MAX_HULL_FACES
                || face_indices.len() > MAX_HULL_FACE_INDICES
            {
                return Err(CapacityExceeded);
            }
            pw.finite_f32(radius)?;
            pw.u32(verts.len() as u32)?;
            pw.u32(face_counts.len() as u32)?;
            pw.u32(face_indices.len() as u32)?;
            for &v in verts {
                pw.finite_f32(v.x)?;
                pw.finite_f32(v.y)?;
                pw.finite_f32(v.z)?;
            }
            for &count in &face_counts {
                pw.u16(count)?;
            }
            for &idx in &face_indices {
                pw.u16(idx)?;
            }
        }
    }

    let total_len = HEADER_LEN
        .checked_add(payload.len())
        .and_then(|n| n.checked_add(CHECKSUM_LEN))
        .ok_or(CapacityExceeded)?;
    if total_len > MAX_BLOB_BYTES || payload.len() > u32::MAX as usize {
        return Err(CapacityExceeded);
    }

    let mut out = Vec::new();
    out.try_reserve(total_len).map_err(|_| CapacityExceeded)?;
    {
        let mut w = BinaryWriter::new(&mut out);
        w.bytes(COOKED_COMPOUND_MAGIC)?;
        w.u32(COOKED_COMPOUND_VERSION)?;
        w.u32(0)?; // flags
        w.u32(output.hulls.len() as u32)?;
        w.u64(output.voxel_count as u64)?;
        w.u32(output.grid_dims[0])?;
        w.u32(output.grid_dims[1])?;
        w.u32(output.grid_dims[2])?;
        w.finite_f32(output.voxel_size)?;
        w.finite_f64(output.total_volume)?;
        w.finite_f64(output.total_concavity)?;
        w.u32(payload.len() as u32)?;
        debug_assert_eq!(w.len(), HEADER_LEN);
        w.bytes(&payload)?;
    }

    let checksum = compute_checksum(&out);
    out.extend_from_slice(&checksum);
    Ok(out)
}

/// Strictly validates and decodes `BARYXVHC` v1 bytes back into a [`VhacdOutput`].
///
/// Never panics on any arbitrary or adversarial input byte slice.
///
/// # Errors
/// - [`PhysicsError::BinarySchema`] for bad magic, unsupported version, or unknown flags.
/// - [`PhysicsError::BinaryMalformed`] for truncated frames, mismatched lengths, or trailing garbage.
/// - [`PhysicsError::BinaryChecksum`] if the trailing BLAKE3 checksum does not match.
/// - [`PhysicsError::BinaryLimitExceeded`] if a resource budget is exceeded.
/// - [`PhysicsError::CapacityExceeded`] if topology or allocation sizes cannot be represented.
/// - [`PhysicsError::NonFinite`] or [`PhysicsError::DegenerateShape`] for corrupted hull geometry.
pub fn decode_cooked_hulls(bytes: &[u8]) -> Result<VhacdOutput, PhysicsError> {
    decode_cooked_hulls_with_limits(bytes, BinaryLimits::default())
}

/// Decodes trusted archives without resource ceilings. Topology and wire checks still apply.
pub fn decode_cooked_hulls_unchecked(bytes: &[u8]) -> Result<VhacdOutput, PhysicsError> {
    decode_cooked_hulls_with_limits(bytes, BinaryLimits::unbounded())
}

/// Counts hulls as shapes and charges vertices and triangulated polygon faces
/// cumulatively across all records, including the last partial budget.
pub fn decode_cooked_hulls_with_limits(
    bytes: &[u8],
    limits: BinaryLimits,
) -> Result<VhacdOutput, PhysicsError> {
    check_limit(
        BinaryLimitKind::TotalBytes,
        bytes.len(),
        limits.max_total_bytes,
    )?;
    if bytes.len() < 8 {
        return Err(BinaryMalformed);
    }
    if &bytes[..8] != COOKED_COMPOUND_MAGIC {
        return Err(BinarySchema);
    }
    if bytes.len() < 12 {
        return Err(BinaryMalformed);
    }
    let version = u32::from_le_bytes([bytes[8], bytes[9], bytes[10], bytes[11]]);
    if version != COOKED_COMPOUND_VERSION {
        return Err(BinarySchema);
    }
    if bytes.len() < HEADER_LEN + CHECKSUM_LEN {
        return Err(BinaryMalformed);
    }

    let payload_len = u32::from_le_bytes([bytes[60], bytes[61], bytes[62], bytes[63]]) as usize;
    let actual_payload_len = bytes.len() - HEADER_LEN - CHECKSUM_LEN;
    if payload_len != actual_payload_len {
        return Err(BinaryMalformed);
    }

    let signed_end = bytes.len() - CHECKSUM_LEN;
    let expected_checksum = compute_checksum(&bytes[..signed_end]);
    if expected_checksum != bytes[signed_end..] {
        return Err(BinaryChecksum);
    }

    let mut r = BinaryReader::new(&bytes[..signed_end]);
    let _magic = r.bytes(8)?;
    let _ver = r.u32()?;
    let flags = r.u32()?;
    if flags != 0 {
        return Err(BinarySchema);
    }
    let hull_count = r.u32()? as usize;
    if hull_count == 0 {
        return Err(BinaryMalformed);
    }
    check_limit(BinaryLimitKind::Shapes, hull_count, limits.max_shapes)?;
    // A tetrahedron is the smallest legal record. Reject impossible counts
    // even for trusted callers before allocating the outer vector.
    const MIN_RECORD: usize = 16 + 4 * 12 + 4 * 2 + 12 * 2;
    if hull_count > payload_len / MIN_RECORD {
        return Err(BinaryMalformed);
    }
    let voxel_count_u64 = r.u64()?;
    let voxel_count = usize::try_from(voxel_count_u64).map_err(|_| CapacityExceeded)?;
    let grid_dims = [r.u32()?, r.u32()?, r.u32()?];
    let voxel_size = r.finite_f32()?;
    let total_volume = r.finite_f64()?;
    let total_concavity = r.finite_f64()?;
    let _payload_len = r.u32()?;
    if voxel_size < 0.0 || total_volume < 0.0 || total_concavity < 0.0 {
        return Err(BinaryMalformed);
    }

    let mut hulls = Vec::new();
    hulls
        .try_reserve(hull_count)
        .map_err(|_| CapacityExceeded)?;

    let mut vertices_used = 0usize;
    let mut triangles_used = 0usize;
    for _ in 0..hull_count {
        if r.remaining() < 16 {
            return Err(BinaryMalformed);
        }
        let convex_radius = r.finite_f32()?;
        if convex_radius < 0.0 {
            return Err(DegenerateShape);
        }
        let v_count = r.u32()? as usize;
        let f_count = r.u32()? as usize;
        let idx_count = r.u32()? as usize;

        vertices_used = vertices_used.checked_add(v_count).ok_or(CapacityExceeded)?;
        check_limit(
            BinaryLimitKind::Vertices,
            vertices_used,
            limits.max_vertices,
        )?;
        // Each polygon with k vertices triangulates to k-2 triangles.
        // The topology verifier independently checks each loop and the sum.
        let triangles = idx_count
            .checked_sub(f_count.checked_mul(2).ok_or(CapacityExceeded)?)
            .ok_or(BinaryMalformed)?;
        triangles_used = triangles_used
            .checked_add(triangles)
            .ok_or(CapacityExceeded)?;
        check_limit(
            BinaryLimitKind::Triangles,
            triangles_used,
            limits.max_triangles,
        )?;
        if [v_count, f_count, idx_count]
            .into_iter()
            .any(|n| n > u16::MAX as usize)
        {
            return Err(CapacityExceeded);
        }
        if v_count < 4 || f_count < 4 || idx_count < 3 * f_count {
            return Err(DegenerateShape);
        }

        // Verify byte availability BEFORE reserving memory to block OOM bombs.
        let v_bytes = v_count.checked_mul(12).ok_or(CapacityExceeded)?;
        let f_bytes = f_count.checked_mul(2).ok_or(CapacityExceeded)?;
        let i_bytes = idx_count.checked_mul(2).ok_or(CapacityExceeded)?;
        let record_bytes = v_bytes
            .checked_add(f_bytes)
            .and_then(|n| n.checked_add(i_bytes))
            .ok_or(CapacityExceeded)?;
        if record_bytes > r.remaining() {
            return Err(BinaryMalformed);
        }

        let mut vertices = Vec::new();
        vertices
            .try_reserve(v_count)
            .map_err(|_| CapacityExceeded)?;
        for _ in 0..v_count {
            let x = r.finite_f32()?;
            let y = r.finite_f32()?;
            let z = r.finite_f32()?;
            vertices.push(Vec3::new(x, y, z));
        }

        let mut face_counts = Vec::new();
        face_counts
            .try_reserve(f_count)
            .map_err(|_| CapacityExceeded)?;
        for _ in 0..f_count {
            face_counts.push(r.u16()?);
        }

        let mut face_indices = Vec::new();
        face_indices
            .try_reserve(idx_count)
            .map_err(|_| CapacityExceeded)?;
        for _ in 0..idx_count {
            face_indices.push(r.u16()?);
        }

        let hull = ConvexHull3d::from_verified_topology(
            &vertices,
            &face_indices,
            &face_counts,
            convex_radius,
        )?;
        hulls.push(hull);
    }

    if r.remaining() != 0 {
        return Err(BinaryMalformed);
    }

    Ok(VhacdOutput {
        hulls,
        voxel_count,
        grid_dims,
        voxel_size,
        total_volume,
        total_concavity,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use alloc::{string::ToString, vec};

    fn resign(buf: &mut [u8]) {
        let end = buf.len() - CHECKSUM_LEN;
        let sum = compute_checksum(&buf[..end]);
        buf[end..].copy_from_slice(&sum);
    }

    #[test]
    fn aggregate_cooked_limits_and_trusted_roundtrips() {
        use BinaryLimitKind::*;
        let output = VhacdOutput {
            hulls: vec![ConvexHull3d::from_box(Vec3::splat(0.375)).unwrap(); 2],
            voxel_count: 64,
            grid_dims: [4; 3],
            voxel_size: 0.25,
            total_volume: 0.84375,
            total_concavity: 0.,
        };
        let blob = CookedCompoundBlob::encode(&output).unwrap();
        let bytes = blob.as_bytes();
        let exact = BinaryLimits {
            max_total_bytes: bytes.len(),
            max_shapes: 2,
            max_vertices: 16,
            max_triangles: 24,
            ..BinaryLimits::default()
        };
        for (kind, requested, limits) in [
            (
                TotalBytes,
                bytes.len(),
                BinaryLimits {
                    max_total_bytes: bytes.len() - 1,
                    ..exact
                },
            ),
            (
                Shapes,
                2,
                BinaryLimits {
                    max_shapes: 1,
                    ..exact
                },
            ),
            (
                Vertices,
                16,
                BinaryLimits {
                    max_vertices: 15,
                    ..exact
                },
            ),
            (
                Triangles,
                24,
                BinaryLimits {
                    max_triangles: 23,
                    ..exact
                },
            ),
        ] {
            let err = PhysicsError::BinaryLimitExceeded {
                kind,
                requested,
                limit: requested - 1,
            };
            assert_eq!(blob.decode_with_limits(limits).unwrap_err(), err);
            assert_eq!(
                CookedCompoundBlob::from_bytes_with_limits(bytes.to_vec(), limits),
                Err(err)
            );
            assert_eq!(
                CookedCompoundBlob::decode_bytes_with_limits(bytes, limits).unwrap_err(),
                err
            );
        }
        let limit = BinaryLimits::default().max_total_bytes;
        assert_eq!(
            CookedCompoundBlob::decode_bytes(&vec![0; limit + 1]).unwrap_err(),
            PhysicsError::BinaryLimitExceeded {
                kind: TotalBytes,
                limit,
                requested: limit + 1
            }
        );
        assert_eq!(
            CookedCompoundBlob::from_bytes_with_limits(bytes.to_vec(), exact).unwrap(),
            blob
        );
        assert_eq!(
            CookedCompoundBlob::from_bytes_unchecked(bytes.to_vec()).unwrap(),
            blob
        );
        for result in [
            blob.decode_unchecked(),
            CookedCompoundBlob::decode_bytes_unchecked(bytes),
            decode_cooked_hulls_with_limits(bytes, exact),
            decode_cooked_hulls_unchecked(bytes),
        ] {
            assert_eq!(encode_cooked_hulls(&result.unwrap()).unwrap(), bytes);
        }
        let mut short = bytes.to_vec();
        short[HEADER_LEN + 4..HEADER_LEN + 8].copy_from_slice(&4095u32.to_le_bytes());
        resign(&mut short);
        assert_eq!(
            decode_cooked_hulls_unchecked(&short).unwrap_err(),
            BinaryMalformed
        );
    }
    #[test]
    fn signed_oom_bomb_and_corrupted_geometry_rejected_safely() {
        let hull = ConvexHull3d::from_box(Vec3::splat(0.5)).unwrap();
        let output = VhacdOutput {
            hulls: vec![hull],
            voxel_count: 64,
            grid_dims: [4, 4, 4],
            voxel_size: 0.25,
            total_volume: 1.0,
            total_concavity: 0.0,
        };
        let valid = encode_cooked_hulls(&output).unwrap();

        // 1. Valid-checksum hull_count OOM bomb exceeds the default resource budget.
        let mut oom_hulls = valid.clone();
        oom_hulls[16..20].copy_from_slice(&u32::MAX.to_le_bytes());
        resign(&mut oom_hulls);
        assert_eq!(
            decode_cooked_hulls(&oom_hulls).unwrap_err(),
            PhysicsError::BinaryLimitExceeded {
                kind: BinaryLimitKind::Shapes,
                limit: BinaryLimits::default().max_shapes,
                requested: u32::MAX as usize
            }
        );

        // 2. Valid-checksum vertex_count OOM bomb exceeds the default resource budget.
        let mut oom_verts = valid.clone();
        oom_verts[HEADER_LEN + 4..HEADER_LEN + 8].copy_from_slice(&u32::MAX.to_le_bytes());
        resign(&mut oom_verts);
        assert_eq!(
            decode_cooked_hulls(&oom_verts).unwrap_err(),
            PhysicsError::BinaryLimitExceeded {
                kind: BinaryLimitKind::Vertices,
                limit: BinaryLimits::default().max_vertices,
                requested: u32::MAX as usize
            }
        );

        assert_eq!(
            decode_cooked_hulls_unchecked(&oom_hulls).unwrap_err(),
            BinaryMalformed
        );
        assert_eq!(
            decode_cooked_hulls_unchecked(&oom_verts).unwrap_err(),
            CapacityExceeded
        );
        let error = decode_cooked_hulls(&oom_verts).unwrap_err().to_string();
        assert!(
            error.contains("max_vertices")
                && error.contains("_with_limits")
                && error.contains("_unchecked")
        );

        // 3. Valid-checksum NaN vertex -> NonFinite.
        let mut nan_vert = valid.clone();
        nan_vert[HEADER_LEN + 16..HEADER_LEN + 20]
            .copy_from_slice(&f32::NAN.to_bits().to_le_bytes());
        resign(&mut nan_vert);
        assert_eq!(decode_cooked_hulls(&nan_vert).unwrap_err(), NonFinite);

        // 4. Valid-checksum unknown flags -> BinarySchema.
        let mut bad_flags = valid.clone();
        bad_flags[12..16].copy_from_slice(&1u32.to_le_bytes());
        resign(&mut bad_flags);
        assert_eq!(decode_cooked_hulls(&bad_flags).unwrap_err(), BinarySchema);

        // 5. Valid-checksum degenerate collapsed vertices -> DegenerateShape.
        let mut deg = valid.clone();
        let v_off = HEADER_LEN + 16;
        for b in &mut deg[v_off..v_off + 8 * 12] {
            *b = 0;
        }
        resign(&mut deg);
        assert_eq!(decode_cooked_hulls(&deg).unwrap_err(), DegenerateShape);
    }
}
