use super::{Cell, capacity, mask_tail};
use alloc::{vec, vec::Vec};
use baryx_foundation::error::PhysicsError;

#[inline]
fn classify_axis(coord: u32, dim: u32) -> u8 {
    if coord < dim {
        0
    } else if coord == u32::MAX {
        1
    } else if coord == dim {
        2
    } else {
        3
    }
}

/// Read-only 1-cell neighbor occupancy shell around a [`crate::VoxelGrid3d`].
///
/// Faces follow [`crate::VoxelGrid3d`]'s `-X, +X, -Y, +Y, -Z, +Z` ordering (`0..6`). Each face bitmap
/// packs bits LSB-first in minor-to-major order of the two tangent axes:
/// - `-X` / `+X` (`0`, `1`): `z * ny + y` (`(ny * nz).div_ceil(8)` bytes)
/// - `-Y` / `+Y` (`2`, `3`): `z * nx + x` (`(nx * nz).div_ceil(8)` bytes)
/// - `-Z` / `+Z` (`4`, `5`): `y * nx + x` (`(nx * ny).div_ceil(8)` bytes)
///
/// Optional 12 diagonal chunk-edge strips supply the 1-cell diagonal neighbors needed for exact
/// concave dihedral angles when an adjacent chunk raises a wall along a shared seam. Edge `e` in
/// `0..12` is indexed as `axis * 4 + u_pos + 2 * v_pos`, where `axis` is the running axis
/// (`0 = X`, `1 = Y`, `2 = Z`) and `(u_pos, v_pos)` are the signs (`0 = -1`, `1 = +dim`) of the
/// two perpendicular axes in increasing axis order (`(Y, Z)`, `(X, Z)`, `(X, Y)`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct VoxelBoundaryHalo3d {
    dims: Cell,
    faces: [Vec<u8>; 6],
    edges: Option<[Vec<u8>; 12]>,
}

impl VoxelBoundaryHalo3d {
    /// Returns the bit dimensions `(u_len, v_len)` of `face` (`0..6`) for a grid of `dims`.
    pub fn face_dims(dims: [u32; 3], face: u8) -> Option<(u32, u32)> {
        if dims.contains(&0) {
            return None;
        }
        match face {
            0 | 1 => Some((dims[1], dims[2])),
            2 | 3 => Some((dims[0], dims[2])),
            4 | 5 => Some((dims[0], dims[1])),
            _ => None,
        }
    }

    /// Returns the exact packed byte length of `face` (`0..6`) for a grid of `dims`.
    pub fn face_byte_len(dims: [u32; 3], face: u8) -> Option<usize> {
        let (u, v) = Self::face_dims(dims, face)?;
        let bits = usize::try_from(u)
            .ok()?
            .checked_mul(usize::try_from(v).ok()?)?;
        Some(bits.div_ceil(8))
    }

    /// Returns the exact packed byte length of diagonal `edge` (`0..12`) for a grid of `dims`.
    pub fn edge_byte_len(dims: [u32; 3], edge: u8) -> Option<usize> {
        if dims.contains(&0) || edge >= 12 {
            return None;
        }
        let len = usize::try_from(dims[usize::from(edge / 4)]).ok()?;
        Some(len.div_ceil(8))
    }

    /// Allocates an all-air 6-face boundary halo (no diagonal edge strips).
    pub fn try_empty(dims: [u32; 3]) -> Result<Self, PhysicsError> {
        capacity(dims)?;
        let faces =
            core::array::from_fn(|f| vec![0u8; Self::face_byte_len(dims, f as u8).unwrap_or(0)]);
        Ok(Self {
            dims,
            faces,
            edges: None,
        })
    }

    /// Allocates an all-air 6-face boundary halo together with all 12 diagonal edge strips.
    pub fn try_empty_with_edges(dims: [u32; 3]) -> Result<Self, PhysicsError> {
        capacity(dims)?;
        let faces =
            core::array::from_fn(|f| vec![0u8; Self::face_byte_len(dims, f as u8).unwrap_or(0)]);
        let edges =
            core::array::from_fn(|e| vec![0u8; Self::edge_byte_len(dims, e as u8).unwrap_or(0)]);
        Ok(Self {
            dims,
            faces,
            edges: Some(edges),
        })
    }

    /// Constructs a validated 6-face boundary halo, clearing any unused trailing bits.
    pub fn try_from_faces(dims: [u32; 3], mut faces: [Vec<u8>; 6]) -> Result<Self, PhysicsError> {
        capacity(dims)?;
        for (f, bytes) in faces.iter_mut().enumerate() {
            let (u, v) = Self::face_dims(dims, f as u8).ok_or(PhysicsError::InvalidParameter)?;
            let bits = (u as usize)
                .checked_mul(v as usize)
                .ok_or(PhysicsError::CapacityExceeded)?;
            if bytes.len() != bits.div_ceil(8) {
                return Err(PhysicsError::InvalidParameter);
            }
            mask_tail(bytes, bits);
        }
        Ok(Self {
            dims,
            faces,
            edges: None,
        })
    }

    /// Constructs a validated 6-face + 12-edge boundary halo, clearing any unused trailing bits.
    pub fn try_from_faces_and_edges(
        dims: [u32; 3],
        faces: [Vec<u8>; 6],
        mut edges: [Vec<u8>; 12],
    ) -> Result<Self, PhysicsError> {
        let mut halo = Self::try_from_faces(dims, faces)?;
        for (e, bytes) in edges.iter_mut().enumerate() {
            let bits = dims[e / 4] as usize;
            if bytes.len() != bits.div_ceil(8) {
                return Err(PhysicsError::InvalidParameter);
            }
            mask_tail(bytes, bits);
        }
        halo.edges = Some(edges);
        Ok(halo)
    }

    /// Grid dimensions this halo matches.
    pub fn dims(&self) -> [u32; 3] {
        self.dims
    }

    /// Canonical 6 face bitmaps (`-X, +X, -Y, +Y, -Z, +Z`) with unused high bits cleared.
    pub fn faces(&self) -> &[Vec<u8>; 6] {
        &self.faces
    }

    /// Optional 12 diagonal edge bitmaps with unused high bits cleared.
    pub fn edges(&self) -> Option<&[Vec<u8>; 12]> {
        self.edges.as_ref()
    }

    /// Returns whether every face and edge neighbor cell in this halo is empty (air).
    pub fn is_all_empty(&self) -> bool {
        self.faces.iter().all(|f| f.iter().all(|&b| b == 0))
            && self
                .edges
                .as_ref()
                .is_none_or(|e| e.iter().all(|s| s.iter().all(|&b| b == 0)))
    }

    /// Returns whether any optional diagonal edge strip contains a solid neighbor bit.
    pub fn has_nonzero_edges(&self) -> bool {
        self.edges
            .as_ref()
            .is_some_and(|e| e.iter().any(|s| s.iter().any(|&b| b != 0)))
    }

    /// Reads whether a 1-cell face neighbor at tangent coordinates `(u, v)` is solid.
    /// Out-of-range faces or coordinates return `false`.
    pub fn face_solid(&self, face: u8, u: u32, v: u32) -> bool {
        let Some((u_len, v_len)) = Self::face_dims(self.dims, face) else {
            return false;
        };
        if u >= u_len || v >= v_len {
            return false;
        }
        let bit = v as usize * u_len as usize + u as usize;
        self.faces[face as usize][bit / 8] & (1 << (bit % 8)) != 0
    }

    /// Sets whether a 1-cell face neighbor at tangent coordinates `(u, v)` is solid.
    pub fn set_face_solid(
        &mut self,
        face: u8,
        u: u32,
        v: u32,
        solid: bool,
    ) -> Result<(), PhysicsError> {
        let Some((u_len, v_len)) = Self::face_dims(self.dims, face) else {
            return Err(PhysicsError::InvalidParameter);
        };
        if u >= u_len || v >= v_len {
            return Err(PhysicsError::InvalidParameter);
        }
        let bit = v as usize * u_len as usize + u as usize;
        let mask = 1u8 << (bit % 8);
        if solid {
            self.faces[face as usize][bit / 8] |= mask;
        } else {
            self.faces[face as usize][bit / 8] &= !mask;
        }
        Ok(())
    }

    /// Reads whether a 1-cell diagonal edge neighbor at `coord` along `edge` (`0..12`) is solid.
    pub fn edge_solid(&self, edge: u8, coord: u32) -> bool {
        let Some(edges) = &self.edges else {
            return false;
        };
        if edge >= 12 || coord >= self.dims[usize::from(edge / 4)] {
            return false;
        }
        let bit = coord as usize;
        edges[edge as usize][bit / 8] & (1 << (bit % 8)) != 0
    }

    /// Sets a 1-cell diagonal edge neighbor at `coord` along `edge` (`0..12`), lazily allocating
    /// the 12 edge strips if needed when `solid` is `true`.
    pub fn set_edge_solid(
        &mut self,
        edge: u8,
        coord: u32,
        solid: bool,
    ) -> Result<(), PhysicsError> {
        if edge >= 12 || coord >= self.dims[usize::from(edge / 4)] {
            return Err(PhysicsError::InvalidParameter);
        }
        if !solid && self.edges.is_none() {
            return Ok(());
        }
        let edges = self.edges.get_or_insert_with(|| {
            let dims = self.dims;
            core::array::from_fn(|e| vec![0u8; Self::edge_byte_len(dims, e as u8).unwrap_or(0)])
        });
        let bit = coord as usize;
        let mask = 1u8 << (bit % 8);
        if solid {
            edges[edge as usize][bit / 8] |= mask;
        } else {
            edges[edge as usize][bit / 8] &= !mask;
        }
        Ok(())
    }

    #[inline]
    pub(super) fn solid_at(&self, c: Cell) -> bool {
        let [nx, ny, nz] = self.dims;
        let cx = classify_axis(c[0], nx);
        let cy = classify_axis(c[1], ny);
        let cz = classify_axis(c[2], nz);
        if (cx | cy | cz) == 0 || cx == 3 || cy == 3 || cz == 3 {
            return false;
        }
        match u8::from(cx != 0) + u8::from(cy != 0) + u8::from(cz != 0) {
            1 => {
                if cx != 0 {
                    self.face_solid(u8::from(cx == 2), c[1], c[2])
                } else if cy != 0 {
                    self.face_solid(2 + u8::from(cy == 2), c[0], c[2])
                } else {
                    self.face_solid(4 + u8::from(cz == 2), c[0], c[1])
                }
            }
            2 => {
                if self.edges.is_none() {
                    return false;
                }
                if cx == 0 {
                    self.edge_solid(u8::from(cy == 2) + 2 * u8::from(cz == 2), c[0])
                } else if cy == 0 {
                    self.edge_solid(4 + u8::from(cx == 2) + 2 * u8::from(cz == 2), c[1])
                } else {
                    self.edge_solid(8 + u8::from(cx == 2) + 2 * u8::from(cy == 2), c[2])
                }
            }
            _ => false,
        }
    }
}

pub(super) fn visit_halo_diff(
    dims: Cell,
    old_halo: Option<&VoxelBoundaryHalo3d>,
    new_halo: Option<&VoxelBoundaryHalo3d>,
    mut emit: impl FnMut(Cell, bool),
) {
    let [nx, ny, nz] = dims;
    for f in 0..6u8 {
        let Some((u_len, v_len)) = VoxelBoundaryHalo3d::face_dims(dims, f) else {
            continue;
        };
        let old_bytes = old_halo.map(|h| h.faces[f as usize].as_slice());
        let new_bytes = new_halo.map(|h| h.faces[f as usize].as_slice());
        if old_bytes == new_bytes {
            continue;
        }
        let byte_len = ((u_len as usize) * (v_len as usize)).div_ceil(8);
        for byte_idx in 0..byte_len {
            let a = old_bytes.map_or(0, |b| b[byte_idx]);
            let b = new_bytes.map_or(0, |b| b[byte_idx]);
            let mut diff = a ^ b;
            while diff != 0 {
                let bit_in_byte = diff.trailing_zeros() as usize;
                diff &= diff - 1;
                let bit = byte_idx * 8 + bit_in_byte;
                let u = (bit % u_len as usize) as u32;
                let v = (bit / u_len as usize) as u32;
                if v >= v_len {
                    continue;
                }
                let cell = match f {
                    0 => [0, u, v],
                    1 => [nx - 1, u, v],
                    2 => [u, 0, v],
                    3 => [u, ny - 1, v],
                    4 => [u, v, 0],
                    _ => [u, v, nz - 1],
                };
                emit(cell, true);
            }
        }
    }
    let old_edges = old_halo.and_then(|h| h.edges.as_ref());
    let new_edges = new_halo.and_then(|h| h.edges.as_ref());
    if old_edges != new_edges {
        for e in 0..12u8 {
            let axis = usize::from(e / 4);
            let len = dims[axis] as usize;
            let ob = old_edges.map(|es| es[e as usize].as_slice());
            let nb = new_edges.map(|es| es[e as usize].as_slice());
            if ob == nb {
                continue;
            }
            let u_high = (e & 1) != 0;
            let v_high = (e & 2) != 0;
            for byte_idx in 0..len.div_ceil(8) {
                let a = ob.map_or(0, |b| b[byte_idx]);
                let b = nb.map_or(0, |b| b[byte_idx]);
                let mut diff = a ^ b;
                while diff != 0 {
                    let bit_in_byte = diff.trailing_zeros() as usize;
                    diff &= diff - 1;
                    let coord = (byte_idx * 8 + bit_in_byte) as u32;
                    if coord >= dims[axis] {
                        continue;
                    }
                    let cell = match axis {
                        0 => [
                            coord,
                            if u_high { ny - 1 } else { 0 },
                            if v_high { nz - 1 } else { 0 },
                        ],
                        1 => [
                            if u_high { nx - 1 } else { 0 },
                            coord,
                            if v_high { nz - 1 } else { 0 },
                        ],
                        _ => [
                            if u_high { nx - 1 } else { 0 },
                            if v_high { ny - 1 } else { 0 },
                            coord,
                        ],
                    };
                    emit(cell, false);
                }
            }
        }
    }
}
