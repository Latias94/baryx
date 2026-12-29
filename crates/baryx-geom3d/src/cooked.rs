//! Little-endian mesh interchange. Canonical v1 has a 52-byte header and a directory of
//! (tag, byte offset, byte length, alignment) u32 tuples. All offsets are absolute.
//! Payload starts with the literal BARYXMSH.v1 and a NUL, followed by 4-byte aligned
//! sections in tag order. BLAKE3 covers the entire payload including zero padding.
//! The required sections store a quantized postorder BVH4 and welded vertex fans.
//! HALO and MATI are independent optional trailing sections.
mod accel;
use crate::{BackFaceMode, TriMesh3d, trimesh::reserved};
use alloc::sync::Arc;
use alloc::{vec, vec::Vec};
use baryx_foundation::{
    BinaryLimitKind,
    binary::{BinaryBudget, BinaryLimits},
    bvh::CHILD_INDEX_MASK,
    error::PhysicsError::{self, *},
    hash::CanonicalHasher,
    math::Vec3,
};
const HEADER: usize = 52;
const DOMAIN: &str = "BARYXMSH.v1";
const MAGIC: &[u8; 8] = b"BARYXMSH";
// Schema 1, little endian, 4-byte alignment, cook revision 1.
const VERSION: [u8; 8] = [1, 0, 0, 0, 0, 4, 1, 0];
const TAGS: [[u8; 4]; 9] = [
    *b"VERT", *b"TRIS", *b"ORIG", *b"NORM", *b"EDGE", *b"NODE", *b"LEAF", *b"HALO", *b"MATI",
];
fn decode<T>(items: impl ExactSizeIterator<Item = T>) -> Result<Vec<T>, PhysicsError> {
    let mut v = reserved(items.len())?;
    v.extend(items);
    Ok(v)
}
fn word(b: &[u8]) -> u32 {
    u32::from_le_bytes([b[0], b[1], b[2], b[3]])
}
fn digest(payload: &[u8]) -> [u8; 32] {
    let mut hash = CanonicalHasher::new(DOMAIN);
    for w in payload[DOMAIN.len() + 1..].as_chunks::<4>().0.iter() {
        hash.push_u32(word(w))
    }
    hash.finalize()
}
fn push(b: &mut Vec<u8>, v: u32) {
    b.extend(v.to_le_bytes())
}
fn point(b: &mut Vec<u8>, v: Vec3) {
    for x in [v.x, v.y, v.z] {
        push(b, (x + 0.).to_bits())
    }
}
fn decode_vectors<T>(
    items: impl ExactSizeIterator<Item = Result<T, PhysicsError>>,
) -> Result<Vec<T>, PhysicsError> {
    let mut v = reserved(items.len())?;
    for item in items {
        v.push(item?);
    }
    Ok(v)
}
fn read_vec(b: &[u8]) -> Result<Vec3, PhysicsError> {
    // Check the wire bits before numerical comparisons can erase the sign of zero.
    let bits = [word(b), word(&b[4..]), word(&b[8..])];
    if bits.contains(&(-0.0f32).to_bits()) {
        return Err(BinaryMalformed);
    }
    let [x, y, z] = bits.map(f32::from_bits);
    Ok(Vec3::new(x, y, z))
}
/// Immutable validated mesh bytes with directly restorable acceleration data.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CookedMeshBlob(Vec<u8>);
/// Cooked triangle mesh in the BARYXMSH format.
pub use CookedMeshBlob as CookedTriMeshBlob;
impl CookedMeshBlob {
    /// Serializes the complete asset, omitting the halo entry when empty.
    pub fn cook(m: &TriMesh3d) -> Self {
        let has_halo = !m.ghosts.is_empty();
        let materials = m.triangle_materials();
        let count = 7 + usize::from(has_halo) + usize::from(!materials.is_empty());
        let start = HEADER + 16 * count;
        let mut b = vec![0; start];
        b[..8].copy_from_slice(MAGIC);
        b[8..16].copy_from_slice(&VERSION);
        b[48..52].copy_from_slice(&(count as u32).to_le_bytes());
        b.extend(DOMAIN.as_bytes());
        b.push(0);
        for (entry, (i, tag)) in TAGS
            .iter()
            .enumerate()
            .filter(|(i, _)| match i {
                7 => has_halo,
                8 => !materials.is_empty(),
                _ => true,
            })
            .enumerate()
        {
            let offset = b.len();
            match i {
                0 => {
                    for &v in m.vertices() {
                        point(&mut b, v)
                    }
                }
                1 => {
                    for &j in m.indices().iter().flatten() {
                        push(&mut b, j)
                    }
                }
                2 => {
                    for &j in &m.originals {
                        push(&mut b, j)
                    }
                }
                3 => {
                    for &v in m.normals() {
                        point(&mut b, v)
                    }
                }
                4 => {
                    for &c in m.edge_angles().iter().flatten() {
                        b.push(c as u8)
                    }
                }
                5 => accel::write_nodes(&mut b, &m.accel),
                6 => accel::write_leaves(&mut b, m),
                7 => {
                    for &p in m.ghosts.iter().flatten() {
                        point(&mut b, p)
                    }
                }
                _ => {
                    for material in materials {
                        b.extend(material.to_le_bytes());
                    }
                }
            }
            let len = b.len() - offset;
            let d = HEADER + entry * 16;
            b[d..d + 4].copy_from_slice(tag);
            for (dst, v) in b[d + 4..d + 16].as_chunks_mut::<4>().0.iter_mut().zip([
                offset as u32,
                len as u32,
                4,
            ]) {
                dst.copy_from_slice(&v.to_le_bytes())
            }
            while !b.len().is_multiple_of(4) {
                b.push(0)
            }
        }
        let sum = digest(&b[start..]);
        b[16..48].copy_from_slice(&sum);
        Self(b)
    }
    /// Borrows the canonical wire image.
    pub fn to_bytes(&self) -> &[u8] {
        &self.0
    }
    /// Validates even authenticated inputs for bad geometry and inconsistent caches.
    pub fn from_bytes(bytes: Vec<u8>) -> Result<Self, PhysicsError> {
        Self::from_bytes_with_limits(bytes, BinaryLimits::default())
    }
    /// Validates owned bytes with explicit resource ceilings.
    pub fn from_bytes_with_limits(
        bytes: Vec<u8>,
        limits: BinaryLimits,
    ) -> Result<Self, PhysicsError> {
        Self::load_bytes_with_limits(&bytes, limits)?;
        Ok(Self(bytes))
    }
    /// Validates a trusted archive without resource ceilings.
    pub fn from_bytes_unchecked(bytes: Vec<u8>) -> Result<Self, PhysicsError> {
        Self::from_bytes_with_limits(bytes, BinaryLimits::unbounded())
    }
    /// Checks header, lengths, directory, digest, geometry, adjacency and BLAS.
    pub fn verify_and_load(&self) -> Result<TriMesh3d, PhysicsError> {
        Self::load_bytes(&self.0)
    }
    /// Verifies a V1 or V2 mesh and applies a runtime policy that is not stored on disk.
    pub fn load_with_back_face_mode(&self, mode: BackFaceMode) -> Result<TriMesh3d, PhysicsError> {
        Ok(self.verify_and_load()?.with_back_face_mode(mode))
    }
    /// Reconstructs this mesh within explicit resource ceilings.
    pub fn verify_and_load_with_limits(
        &self,
        limits: BinaryLimits,
    ) -> Result<TriMesh3d, PhysicsError> {
        Self::load_bytes_with_limits(&self.0, limits)
    }
    /// Reconstructs a trusted mesh without resource ceilings.
    pub fn verify_and_load_unchecked(&self) -> Result<TriMesh3d, PhysicsError> {
        Self::load_bytes_unchecked(&self.0)
    }
    /// Verifies and reconstructs a borrowed mesh with default limits.
    pub fn load_bytes(b: &[u8]) -> Result<TriMesh3d, PhysicsError> {
        Self::load_bytes_with_limits(b, BinaryLimits::default())
    }
    /// Loads a trusted archive without resource ceilings. All wire checks remain active.
    pub fn load_bytes_unchecked(b: &[u8]) -> Result<TriMesh3d, PhysicsError> {
        Self::load_bytes_with_limits(b, BinaryLimits::unbounded())
    }
    /// Verifies and reconstructs one mesh. Halo records consume three vertices
    /// and one triangle each. Each original triangle covers up to one
    /// quantized node and one leaf packet. Counts are checked before allocation.
    ///
    /// # Errors
    /// - [`PhysicsError::BinaryLimitExceeded`] if byte, shape, section, vertex, or triangle limits
    ///   are exceeded.
    /// - [`PhysicsError::BinarySchema`] if the magic header (`BARYXMSH`) or schema version is
    ///   unsupported.
    /// - [`PhysicsError::BinaryChecksum`] if the BLAKE3 payload digest does not match.
    /// - [`PhysicsError::BinaryMalformed`] if the buffer is truncated, unaligned, has invalid
    ///   directory offsets/tags/lengths, or contains inconsistent derived data.
    /// - [`PhysicsError::NonFinite`] or [`PhysicsError::DegenerateShape`] for invalid geometry.
    pub fn load_bytes_with_limits(
        b: &[u8],
        limits: BinaryLimits,
    ) -> Result<TriMesh3d, PhysicsError> {
        let mut budget = BinaryBudget::new(limits);
        Self::load_bytes_with_budget(b, &mut budget)
    }
    /// Verifies and reconstructs one standalone mesh while charging `TotalBytes`, `Shapes(1)`,
    /// `Sections`, `Vertices`, and `Triangles` cumulatively against `budget`.
    ///
    /// # Errors
    /// See [`Self::load_bytes_with_limits`].
    pub fn load_bytes_with_budget(
        b: &[u8],
        budget: &mut BinaryBudget,
    ) -> Result<TriMesh3d, PhysicsError> {
        Self::load_bytes_inner(b, budget, false)
    }
    /// Verifies and reconstructs one mesh embedded inside an already-budgeted container frame
    /// (such as `BARYXWLD`), charging `Vertices` and `Triangles` cumulatively against `budget`
    /// without double-counting the outer frame's `TotalBytes`, `Sections`, or `Shapes`.
    ///
    /// # Errors
    /// See [`Self::load_bytes_with_limits`].
    pub fn load_embedded_bytes_with_budget(
        b: &[u8],
        budget: &mut BinaryBudget,
    ) -> Result<TriMesh3d, PhysicsError> {
        Self::load_bytes_inner(b, budget, true)
    }
    fn load_bytes_inner(
        b: &[u8],
        budget: &mut BinaryBudget,
        embedded: bool,
    ) -> Result<TriMesh3d, PhysicsError> {
        if !embedded {
            budget.charge(BinaryLimitKind::TotalBytes, b.len())?;
            budget.charge(BinaryLimitKind::Shapes, 1)?;
        }
        if b.len() < 8 {
            return Err(BinaryMalformed);
        }
        if &b[..8] != MAGIC {
            return Err(BinarySchema);
        }
        if b.len() < 16 {
            return Err(BinaryMalformed);
        }
        if b[8..16] != VERSION {
            return Err(BinarySchema);
        }
        if b.len() < HEADER || b.len() > u32::MAX as usize || !b.len().is_multiple_of(4) {
            return Err(BinaryMalformed);
        }
        let count = word(&b[48..]) as usize;
        if !(7..=9).contains(&count) {
            return Err(BinaryMalformed);
        }
        if !embedded {
            budget.charge(BinaryLimitKind::Sections, count)?;
        }
        let start = HEADER + 16 * count;
        let mut cursor = start + DOMAIN.len() + 1;
        if b.len() < cursor || &b[start..cursor] != b"BARYXMSH.v1\0" {
            return Err(BinaryMalformed);
        }
        let has_materials = &b[start - 16..start - 12] == b"MATI";
        if !(7..=8).contains(&(count - usize::from(has_materials))) {
            return Err(BinaryMalformed);
        }
        let mut sections: [&[u8]; 9] = [&[]; 9];
        for (entry, d) in b[HEADER..start].as_chunks::<16>().0.iter().enumerate() {
            let i = if has_materials && entry + 1 == count {
                8
            } else {
                entry
            };
            let offset = word(&d[4..]) as usize;
            let len = word(&d[8..]) as usize;
            if d[..4] != TAGS[i]
                || offset != cursor
                || word(&d[12..]) != 4
                || len == 0
                || !len.is_multiple_of([12, 12, 4, 12, 3, 4, 4, 36, 2][i])
            {
                return Err(BinaryMalformed);
            }
            let end = offset.checked_add(len).ok_or(BinaryMalformed)?;
            sections[i] = b.get(offset..end).ok_or(BinaryMalformed)?;
            cursor = end.checked_next_multiple_of(4).ok_or(BinaryMalformed)?;
            if b.get(end..cursor)
                .ok_or(BinaryMalformed)?
                .iter()
                .any(|&x| x != 0)
            {
                return Err(BinaryMalformed);
            }
        }
        let [
            verts,
            faces,
            ids,
            normals,
            edges,
            nodes,
            leaves,
            halo,
            materials,
        ] = sections;
        let n = faces.len() / 12;
        if cursor != b.len()
            || ids.len() / 4 != n
            || normals.len() / 12 != n
            || edges.len() / 3 != n
            || nodes.len() < 88
            || !(nodes.len() - 24).is_multiple_of(64)
            || (nodes.len() - 24) / 64 > n
        {
            return Err(BinaryMalformed);
        }
        if digest(&b[start..]) != b[16..48] {
            return Err(BinaryChecksum);
        }
        budget.charge(
            BinaryLimitKind::Vertices,
            verts.len() / 12 + halo.len() / 12,
        )?;
        let last_original = word(&ids[ids.len() - 4..]);
        if last_original >= CHILD_INDEX_MASK {
            return Err(BinaryMalformed);
        }
        let original_count = word(leaves) as usize;
        if original_count <= last_original as usize
            || original_count < n
            || original_count > CHILD_INDEX_MASK as usize
            || (has_materials && original_count != materials.len() / 2)
        {
            return Err(BinaryMalformed);
        }
        // Each charged real triangle covers at most one packet and one node.
        // Include discarded input faces so metadata cannot bypass the budget.
        budget.charge(BinaryLimitKind::Triangles, original_count + halo.len() / 36)?;
        let normals = decode_vectors(normals.as_chunks::<12>().0.iter().map(|b| read_vec(b)))?;
        if normals.iter().any(|p| !p.is_finite()) {
            return Err(NonFinite);
        }
        let originals = decode(ids.as_chunks::<4>().0.iter().map(|v| word(v)))?;
        if originals.windows(2).any(|p| p[0] >= p[1])
            || originals.iter().any(|&i| i as usize >= original_count)
        {
            return Err(BinaryMalformed);
        }
        let vertices = decode_vectors(verts.as_chunks::<12>().0.iter().map(|v| read_vec(v)))?;
        let indices = decode(
            faces
                .as_chunks::<12>()
                .0
                .iter()
                .map(|p| [word(p), word(&p[4..]), word(&p[8..])]),
        )?;
        let ghosts = decode_vectors(
            halo.as_chunks::<36>()
                .0
                .iter()
                .map(|p| Ok([read_vec(p)?, read_vec(&p[12..])?, read_vec(&p[24..])?])),
        )?;
        if vertices
            .iter()
            .chain(ghosts.iter().flatten())
            .any(|p| !p.is_finite())
            || vertices.iter().any(|p| !(p.abs() * 2.).is_finite())
        {
            return Err(NonFinite);
        }
        if vertices
            .iter()
            .chain(ghosts.iter().flatten())
            .any(|p| p.flush_subnormal() != *p)
        {
            return Err(BinaryMalformed);
        }
        if indices
            .iter()
            .flatten()
            .any(|&i| i as usize >= vertices.len())
        {
            return Err(DegenerateShape);
        }
        let edge_angles = decode(
            edges
                .as_chunks::<3>()
                .0
                .iter()
                .map(|e| [e[0] as i8, e[1] as i8, e[2] as i8]),
        )?;
        let accel = accel::restore(
            nodes,
            &leaves[4..],
            &crate::trimesh::qbvh::Geometry {
                vertices: &vertices,
                indices: &indices,
                normals: &normals,
                angles: &edge_angles,
            },
            &ghosts,
        )?;
        Ok(TriMesh3d {
            vertices,
            indices,
            normals,
            edge_angles,
            accel: Arc::new(accel),
            originals,
            original_count,
            ghosts,
            back_face_mode: BackFaceMode::CollideWithBackFaces,
            material_ids: alloc::sync::Arc::new(decode(
                materials
                    .as_chunks::<2>()
                    .0
                    .iter()
                    .copied()
                    .map(u16::from_le_bytes),
            )?),
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn mesh_limits_include_the_halo_and_precede_reconstruction() {
        use BinaryLimitKind::*;
        use alloc::string::ToString;
        let m = TriMesh3d::try_new_with_ghost_halo(
            vec![Vec3::ZERO, Vec3::X, Vec3::Z],
            vec![[0, 2, 1]],
            vec![[Vec3::X, Vec3::Z, Vec3::X + Vec3::Z]],
        )
        .unwrap();
        let blob = CookedTriMeshBlob::cook(&m);
        let b = blob.to_bytes();
        let exact = BinaryLimits {
            max_shapes: 1,
            max_sections: 8,
            max_vertices: 6,
            max_triangles: 2,
            max_total_bytes: b.len(),
            ..BinaryLimits::default()
        };
        for (kind, requested, limits) in [
            (
                Shapes,
                1,
                BinaryLimits {
                    max_shapes: 0,
                    ..exact
                },
            ),
            (
                Sections,
                8,
                BinaryLimits {
                    max_sections: 7,
                    ..exact
                },
            ),
            (
                Vertices,
                6,
                BinaryLimits {
                    max_vertices: 5,
                    ..exact
                },
            ),
            (
                Triangles,
                2,
                BinaryLimits {
                    max_triangles: 1,
                    ..exact
                },
            ),
            (
                TotalBytes,
                b.len(),
                BinaryLimits {
                    max_total_bytes: b.len() - 1,
                    ..exact
                },
            ),
        ] {
            let err = BinaryLimitExceeded {
                kind,
                limit: requested - 1,
                requested,
            };
            assert_eq!(
                CookedMeshBlob::from_bytes_with_limits(b.to_vec(), limits),
                Err(err)
            );
            assert_eq!(blob.verify_and_load_with_limits(limits).unwrap_err(), err);
        }
        let limit = BinaryLimits::default().max_total_bytes;
        let err = CookedMeshBlob::from_bytes(vec![0; limit + 1]).unwrap_err();
        assert_eq!(
            err,
            BinaryLimitExceeded {
                kind: TotalBytes,
                limit,
                requested: limit + 1
            }
        );
        assert!(err.to_string().contains("max_total_bytes"));
        assert!(err.to_string().contains("_with_limits"));
        assert_eq!(
            CookedMeshBlob::from_bytes_with_limits(b.to_vec(), exact).unwrap(),
            blob
        );
        assert_eq!(
            CookedMeshBlob::from_bytes_unchecked(b.to_vec()).unwrap(),
            blob
        );
        assert_eq!(
            CookedMeshBlob::cook(&blob.verify_and_load_unchecked().unwrap()),
            blob
        );
        assert!(CookedMeshBlob::load_bytes_unchecked(&b[..b.len() - 4]).is_err());
    }
    #[test]
    fn ghost_corner_prefers_the_reverse_edge_over_a_closer_isolated_vertex() {
        let mesh = TriMesh3d::try_new_with_ghost_halo(
            vec![
                Vec3::ZERO,
                Vec3::X,
                Vec3::Y,
                Vec3::X * 1.6e-5,
                Vec3::Z,
                -Vec3::X,
            ],
            vec![[0, 1, 2], [3, 4, 5]],
            vec![[Vec3::X, Vec3::X * 9e-6, -Vec3::Y]],
        )
        .unwrap();
        assert_eq!(mesh.accel.fans.adjacent[0][0], 2);
        let copy = CookedMeshBlob::cook(&mesh).verify_and_load().unwrap();
        assert_eq!(copy.accel.fans.adjacent[0][0], 2);
    }

    #[test]
    fn valid_digest_cannot_split_near_coincident_weld_roots() {
        let mut mesh = TriMesh3d::try_new(
            vec![Vec3::ZERO, Vec3::X, Vec3::Y, Vec3::X * 5e-6, -Vec3::Y],
            vec![[0, 1, 2], [1, 3, 4]],
        )
        .unwrap();
        let canonical = CookedMeshBlob::cook(&mesh).verify_and_load().unwrap();
        assert_eq!(canonical.accel.fans.canon[3], 0);
        assert_eq!(canonical.accel.fans.adjacent[0][0], 1);
        assert_eq!(canonical.edge_angles[0][0], -1);

        // Rebuild the entire CSR for separate roots and recook the open edges.
        Arc::get_mut(&mut mesh.accel).unwrap().fans = crate::trimesh::qbvh::VertexFans::build(
            &mesh.indices,
            vec![0, 1, 2, 3, 4],
            &[],
            vec![[u32::MAX; 3]; 2],
            Vec::new(),
        )
        .unwrap();
        mesh.edge_angles.fill([0; 3]);
        assert_eq!(
            CookedMeshBlob::cook(&mesh).verify_and_load().unwrap_err(),
            BinaryMalformed
        );
    }

    #[test]
    fn valid_digest_cannot_erase_a_flat_real_or_ghost_neighbor() {
        for ghost in [false, true] {
            let mut mesh = if ghost {
                TriMesh3d::try_new_with_ghost_halo(
                    vec![Vec3::ZERO, Vec3::X, Vec3::Y],
                    vec![[0, 1, 2]],
                    vec![[Vec3::X, Vec3::ZERO, -Vec3::Y]],
                )
            } else {
                TriMesh3d::try_new(
                    vec![Vec3::ZERO, Vec3::X, Vec3::Y, -Vec3::Y],
                    vec![[0, 1, 2], [1, 0, 3]],
                )
            }
            .unwrap();
            assert_eq!(mesh.accel.fans.adjacent[0][0], 1);
            Arc::get_mut(&mut mesh.accel).unwrap().fans.adjacent[0][0] = u32::MAX;
            mesh.edge_angles[0][0] = 0;
            assert_eq!(
                CookedMeshBlob::cook(&mesh).verify_and_load().unwrap_err(),
                BinaryMalformed
            );
        }
    }

    #[test]
    fn zero_angle_back_to_back_faces_still_require_reverse_edges() {
        let mut mesh = TriMesh3d::try_new(
            vec![Vec3::ZERO, Vec3::X, Vec3::Y],
            vec![[0, 1, 2], [1, 0, 2]],
        )
        .unwrap();
        assert_eq!(mesh.edge_angles[0], [0; 3]);
        assert_eq!(mesh.accel.fans.adjacent[0], [1; 3]);
        CookedMeshBlob::cook(&mesh).verify_and_load().unwrap();
        Arc::get_mut(&mut mesh.accel).unwrap().fans.adjacent[0][0] = u32::MAX;
        assert_eq!(
            CookedMeshBlob::cook(&mesh).verify_and_load().unwrap_err(),
            BinaryMalformed
        );
    }

    #[test]
    fn valid_digest_does_not_authorize_invalid_geometry_or_tree() {
        let mesh = TriMesh3d::try_new_with_ghost_halo(
            vec![Vec3::ZERO, Vec3::X, Vec3::Z],
            vec![[0, 2, 1]],
            vec![[Vec3::X, Vec3::Z, Vec3::X + Vec3::Z]],
        )
        .unwrap();
        let bytes = CookedMeshBlob::cook(&mesh).0;
        let start = HEADER + 16 * 8;
        for (section, bits, error) in [
            (0, (-0.0f32).to_bits(), BinaryMalformed),
            (3, (-0.0f32).to_bits(), BinaryMalformed),
            (7, (-0.0f32).to_bits(), BinaryMalformed),
            (0, f32::NAN.to_bits(), NonFinite),
            (1, u32::MAX, DegenerateShape),
            (2, u32::MAX, BinaryMalformed),
            (3, f32::INFINITY.to_bits(), NonFinite),
            (4, 0x12345678, BinaryMalformed),
            (5, u32::MAX, BinaryMalformed),
            (6, f32::NAN.to_bits(), BinaryMalformed),
            (7, f32::NEG_INFINITY.to_bits(), NonFinite),
        ] {
            let mut bad = bytes.clone();
            let mut i = word(&bad[HEADER + 16 * section + 4..]) as usize;
            if bits == (-0.0f32).to_bits() {
                // Flip only the sign of an existing zero, preserving geometry.
                if section == 7 {
                    i += 4;
                }
                assert_eq!(word(&bad[i..]), 0);
            }
            bad[i..i + 4].copy_from_slice(&bits.to_le_bytes());
            let sum = digest(&bad[start..]);
            bad[16..48].copy_from_slice(&sum);
            assert_eq!(
                CookedMeshBlob::from_bytes(bad),
                Err(error),
                "section {section}"
            );
        }
        for offset in [48, 56, 60, 64, 72, 76] {
            let mut bad = bytes.clone();
            bad[offset..offset + 4].copy_from_slice(&u32::MAX.to_le_bytes());
            assert_eq!(CookedMeshBlob::from_bytes(bad), Err(BinaryMalformed));
        }

        // Schema, checksum, and truncation error classification (P1-3).
        assert_eq!(
            CookedMeshBlob::load_bytes(&bytes[..4]).unwrap_err(),
            BinaryMalformed
        );
        let mut bad_magic = bytes.clone();
        bad_magic[0] = b'X';
        assert_eq!(
            CookedMeshBlob::load_bytes(&bad_magic).unwrap_err(),
            BinarySchema
        );

        let mut bad_version = bytes.clone();
        bad_version[8] = 99;
        assert_eq!(
            CookedMeshBlob::load_bytes(&bad_version).unwrap_err(),
            BinarySchema
        );

        let mut bad_checksum = bytes.clone();
        bad_checksum[20] ^= 0x01;
        assert_eq!(
            CookedMeshBlob::load_bytes(&bad_checksum).unwrap_err(),
            BinaryChecksum
        );
        assert_eq!(
            CookedMeshBlob::load_bytes(&bytes[..bytes.len() - 4]).unwrap_err(),
            BinaryMalformed
        );
    }

    #[test]
    fn cumulative_budget_enforces_multi_blob_limits_and_embedded_mode() {
        use BinaryLimitKind::*;
        let m = TriMesh3d::try_new_with_ghost_halo(
            vec![Vec3::ZERO, Vec3::X, Vec3::Z],
            vec![[0, 2, 1]],
            vec![[Vec3::X, Vec3::Z, Vec3::X + Vec3::Z]],
        )
        .unwrap();
        let blob = CookedMeshBlob::cook(&m);
        let b = blob.to_bytes();

        // Standalone cumulative budget charges TotalBytes, Shapes, Sections, Vertices, Triangles.
        let mut exact_two = BinaryBudget::new(BinaryLimits {
            max_total_bytes: b.len() * 2,
            max_shapes: 2,
            max_sections: 16,
            max_vertices: 12,
            max_triangles: 4,
            ..BinaryLimits::default()
        });
        CookedMeshBlob::load_bytes_with_budget(b, &mut exact_two).unwrap();
        CookedMeshBlob::load_bytes_with_budget(b, &mut exact_two).unwrap();
        assert_eq!(exact_two.used(TotalBytes), b.len() * 2);
        assert_eq!(exact_two.used(Shapes), 2);
        assert_eq!(exact_two.used(Sections), 16);
        assert_eq!(exact_two.used(Vertices), 12);
        assert_eq!(exact_two.used(Triangles), 4);

        // A third mesh is rejected by the cumulative budget on TotalBytes.
        assert_eq!(
            CookedMeshBlob::load_bytes_with_budget(b, &mut exact_two).unwrap_err(),
            BinaryLimitExceeded {
                kind: TotalBytes,
                limit: b.len() * 2,
                requested: b.len() * 3,
            }
        );

        // Embedded mode charges only Vertices & Triangles cumulatively without double-counting
        // outer frame TotalBytes / Shapes / Sections.
        let mut emb = BinaryBudget::new(BinaryLimits {
            max_total_bytes: 0,
            max_shapes: 0,
            max_sections: 0,
            max_vertices: 11,
            max_triangles: 10,
            ..BinaryLimits::default()
        });
        CookedMeshBlob::load_embedded_bytes_with_budget(b, &mut emb).unwrap();
        assert_eq!(emb.used(Vertices), 6);
        assert_eq!(emb.used(Triangles), 2);
        assert_eq!(
            CookedMeshBlob::load_embedded_bytes_with_budget(b, &mut emb).unwrap_err(),
            BinaryLimitExceeded {
                kind: Vertices,
                limit: 11,
                requested: 12,
            }
        );
    }
    #[test]
    fn cooked_mesh_load_with_back_face_mode() {
        let mesh = TriMesh3d::try_new(vec![Vec3::ZERO, Vec3::Z, Vec3::X], vec![[0, 1, 2]]).unwrap();
        for mesh in [
            mesh.clone(),
            mesh.with_triangle_materials(vec![42]).unwrap(),
        ] {
            let blob = CookedMeshBlob::cook(&mesh);
            assert_eq!(&blob.0[8..16], &[1, 0, 0, 0, 0, 4, 1, 0]);
            for byte in [8, 14] {
                let mut invalid = blob.0.clone();
                invalid[byte] = 2;
                assert_eq!(CookedMeshBlob::from_bytes(invalid), Err(BinarySchema));
            }
            let loaded = blob
                .load_with_back_face_mode(BackFaceMode::IgnoreBackFaces)
                .unwrap();
            assert_eq!(loaded.back_face_mode(), BackFaceMode::IgnoreBackFaces);
            assert_eq!(loaded.triangle_materials(), mesh.triangle_materials());
            let copy = loaded.clone();
            assert!(alloc::sync::Arc::ptr_eq(
                &loaded.material_ids,
                &copy.material_ids
            ));
            assert_eq!(CookedMeshBlob::cook(&loaded), blob);
            assert_eq!(
                blob.verify_and_load().unwrap().back_face_mode(),
                BackFaceMode::CollideWithBackFaces
            );
        }
    }
    #[test]
    fn ghost_edge_matches_the_real_split_endpoint_before_canonicalization() {
        let b = Vec3::X * 8e-6;
        let mesh = TriMesh3d::try_new_with_ghost_halo(
            vec![Vec3::ZERO, -Vec3::X, -Vec3::Y, b, Vec3::X, Vec3::Y],
            vec![[0, 1, 2], [3, 4, 5]],
            vec![[Vec3::X, b, b - Vec3::Y * 0.01]],
        )
        .unwrap();
        assert_eq!(mesh.accel.fans.canon[3], 0);
        assert!(!mesh.is_edge_active(1, 0));
        let blob = CookedMeshBlob::cook(&mesh);
        let restored = blob.verify_and_load().unwrap();
        assert!(!restored.is_edge_active(1, 0));
        assert_eq!(CookedMeshBlob::cook(&restored), blob);
    }

    #[test]
    fn signed_zero_in_acceleration_floats_is_noncanonical_even_with_valid_digest() {
        let mesh = TriMesh3d::try_new_with_ghost_halo(
            vec![Vec3::ZERO, Vec3::X, Vec3::Y],
            vec![[0, 1, 2]],
            vec![[Vec3::Y, Vec3::X, Vec3::X + Vec3::Y]],
        )
        .unwrap();
        let bytes = CookedMeshBlob::cook(&mesh).0;
        let section = |id: usize| word(&bytes[HEADER + 16 * id + 4..]) as usize;
        // Two counts, one four-lane packet, three vertex IDs, four offsets and three neighbors.
        let ghost_normal = section(6) + 4 * (2 + 4 + 3 + 4 + 3);
        for offset in [section(5), ghost_normal] {
            let mut bad = bytes.clone();
            assert_eq!(word(&bad[offset..]), 0);
            bad[offset..offset + 4].copy_from_slice(&(-0.0f32).to_le_bytes());
            let sum = digest(&bad[HEADER + 16 * 8..]);
            bad[16..48].copy_from_slice(&sum);
            assert_eq!(CookedMeshBlob::from_bytes(bad), Err(BinaryMalformed));
        }
    }

    #[test]
    fn forged_welds_and_displaced_ghosts_fail_with_valid_checksums() {
        let far = Vec3::X * 100.;
        let mut mesh = TriMesh3d::try_new(
            vec![
                Vec3::ZERO,
                Vec3::Z,
                Vec3::X,
                far,
                far + Vec3::Z,
                far + Vec3::X,
            ],
            vec![[0, 1, 2], [3, 4, 5]],
        )
        .unwrap();
        let fans = &mut Arc::get_mut(&mut mesh.accel).unwrap().fans;
        fans.canon.fill(0);
        fans.offsets[1..].fill(6);
        fans.corners = (0..6).collect();
        assert_eq!(
            CookedMeshBlob::cook(&mesh).verify_and_load().unwrap_err(),
            BinaryMalformed
        );

        let mut mesh = TriMesh3d::try_new_with_ghost_halo(
            vec![Vec3::ZERO, Vec3::Z, Vec3::X],
            vec![[0, 1, 2]],
            vec![[Vec3::X, Vec3::Z, Vec3::X + Vec3::Z]],
        )
        .unwrap()
        .with_triangle_materials(vec![42])
        .unwrap();
        let blob = CookedMeshBlob::cook(&mesh);
        assert_eq!(&blob.0[8..16], &VERSION);
        assert_eq!(CookedMeshBlob::cook(&blob.verify_and_load().unwrap()), blob);
        for p in &mut mesh.ghosts[0] {
            *p += far;
        }
        assert_eq!(
            CookedMeshBlob::cook(&mesh).verify_and_load().unwrap_err(),
            BinaryMalformed
        );
    }

    #[test]
    fn adjacent_edges_must_match_each_other_even_with_a_common_representative() {
        // Both split endpoints are within 10 microns of vertex zero, but
        // their separation is 16 microns. They cannot form a shared edge.
        let mut mesh = TriMesh3d::try_new(
            vec![
                Vec3::ZERO,
                -Vec3::X,
                Vec3::Y,
                Vec3::new(1e-6, 8e-6, 0.),
                Vec3::X,
                Vec3::Z,
                Vec3::new(1e-6, -8e-6, 0.),
                -Vec3::Z,
            ],
            vec![[0, 1, 2], [3, 4, 5], [4, 6, 7]],
        )
        .unwrap();
        let fans = &mesh.accel.fans;
        assert_eq!((fans.canon[3], fans.canon[6]), (0, 0));
        assert_eq!(fans.adjacent[1][0], u32::MAX);
        CookedMeshBlob::cook(&mesh).verify_and_load().unwrap();
        Arc::get_mut(&mut mesh.accel).unwrap().fans.adjacent[1][0] = 2;
        mesh.edge_angles[1][0] = crate::trimesh::dihedral(
            mesh.normals[1],
            mesh.normals[2],
            mesh.vertices[4] - mesh.vertices[3],
        );
        assert_eq!(
            CookedMeshBlob::cook(&mesh).verify_and_load().unwrap_err(),
            BinaryMalformed
        );
    }

    #[test]
    fn planar_wall_roundtrips_and_rejects_an_erased_diagonal() {
        const SIDE: u32 = 60;
        let mut vertices = Vec::new();
        let mut faces = Vec::new();
        for y in 0..SIDE {
            for z in 0..SIDE {
                vertices.push(Vec3::new(0., y as f32, z as f32));
                if y + 1 < SIDE && z + 1 < SIDE {
                    let i = y * SIDE + z;
                    faces.extend([[i, i + SIDE, i + 1], [i + 1, i + SIDE, i + SIDE + 1]]);
                }
            }
        }
        let mut mesh = TriMesh3d::try_new(vertices, faces).unwrap();
        let blob = CookedMeshBlob::cook(&mesh);
        let copy = blob.verify_and_load().unwrap();
        assert_eq!(copy.accel.fans.adjacent[0][1], 1);
        assert_eq!(CookedMeshBlob::cook(&copy), blob);
        Arc::get_mut(&mut mesh.accel).unwrap().fans.adjacent[0][1] = u32::MAX;
        mesh.edge_angles[0][1] = 0;
        assert_eq!(
            CookedMeshBlob::cook(&mesh).verify_and_load().unwrap_err(),
            BinaryMalformed
        );
    }

    #[test]
    fn multi_node_blas_and_absent_halo_roundtrip() {
        let mut v = Vec::new();
        let mut faces = Vec::new();
        for i in 0..64 {
            let a = Vec3::X * (i as f32 * 2.);
            v.extend([a, a + Vec3::Z, a + Vec3::X]);
            faces.push([3 * i, 3 * i + 1, 3 * i + 2]);
        }
        let mesh = TriMesh3d::try_new(v, faces).unwrap();
        let blob = CookedMeshBlob::cook(&mesh);
        let copy = blob.verify_and_load().unwrap();
        assert!(copy.accel.nodes.len() > 1);
        assert_eq!(copy.accel.nodes, mesh.accel.nodes);
        assert_eq!(copy.accel.fans.corners, mesh.accel.fans.corners);
    }

    #[test]
    fn load_keeps_packet_order_and_rejects_reframed_child_references() {
        // The two leaves have identical bounds. Permuting their IDs is valid
        // but cannot be reproduced by a fresh deterministic SAH build.
        let mesh =
            TriMesh3d::try_new(vec![Vec3::ZERO, Vec3::Z, Vec3::X], vec![[0, 1, 2]; 2]).unwrap();
        let mut b = CookedTriMeshBlob::cook(&mesh).0;
        let start = HEADER + 16 * 7;
        let node = word(&b[HEADER + 16 * 5 + 4..]) as usize + 24;
        let ids = word(&b[HEADER + 16 * 6 + 4..]) as usize + 8;
        b[ids..ids + 8].rotate_left(4);
        let seal = |b: &mut [u8]| {
            let sum = digest(&b[start..]);
            b[16..48].copy_from_slice(&sum);
        };
        assert_eq!(
            CookedTriMeshBlob::load_bytes(&b).unwrap_err(),
            BinaryChecksum
        );
        seal(&mut b);
        let loaded = CookedTriMeshBlob::load_bytes(&b).unwrap();
        assert_eq!(loaded.accel.packets[0].ids[..2], [1, 0]);
        assert_eq!(CookedMeshBlob::cook(&loaded).0, b);
        for (offset, bits) in [
            (node, 0),
            (node, 1),
            (node, 0x8000_0001),
            (node + 4, 0x8000_0000),
            (node + 16, u32::MAX),
            (ids, 0),
            (ids, u32::MAX),
        ] {
            let mut bad = b.clone();
            bad[offset..offset + 4].copy_from_slice(&u32::to_le_bytes(bits));
            seal(&mut bad);
            assert_eq!(
                CookedTriMeshBlob::load_bytes(&bad).unwrap_err(),
                BinaryMalformed
            );
            assert_eq!(
                CookedTriMeshBlob::load_bytes_unchecked(&bad).unwrap_err(),
                BinaryMalformed
            );
        }
    }
}
