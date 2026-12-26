//! Immutable voxel terrain with a BVH4 over exposed 4 by 4 by 4 cell blocks.
use crate::{
    BackFaceMode, MIN_SHAPE_THICKNESS_3D,
    heightfield::{
        TerrainBvh4, grid_world_aabb, project_triangle_into, visit_bvh4_nodes_closest_point,
    },
    trimesh::{SurfaceTriangle, dihedral},
};
use alloc::{vec, vec::Vec};
use baryx_foundation::{
    bvh::{Bvh4Leaf3d, CHILD_INDEX_MASK, CollisionFilter},
    error::PhysicsError,
    math::{Aabb3, DVec3, Transform3, Vec3},
    simd::SimdMode,
};

const BLOCK: u32 = 4;
type Cell = [u32; 3];

/// Two-sided terrain surface of a solid-cell bitset. A cell spans integer corners
/// (x, y, z) to (x+1, y+1, z+1), multiplied by the signed voxel size.
/// Faces are numbered -X, +X, -Y, +Y, -Z, +Z before scaling. Only exposed
/// faces collide. Like other terrain, the surface has no containment predicate.
#[derive(Clone, Debug)]
pub struct VoxelGrid3d {
    dims: [u32; 3],
    voxel_size: Vec3,
    occupied: Vec<u8>,
    materials: Option<Vec<u16>>,
    blocks: TerrainBvh4,
    bounds: Aabb3,
    mirrored: bool,
    filled: bool,
    back_face_mode: BackFaceMode,
}

fn capacity(dims: Cell) -> Result<u32, PhysicsError> {
    if dims.contains(&0) {
        return Err(PhysicsError::InvalidParameter);
    }
    let product = |d: Cell| {
        d.into_iter()
            .try_fold(1u32, u32::checked_mul)
            .ok_or(PhysicsError::CapacityExceeded)
    };
    let count = product(dims)?;
    let blocks = product(dims.map(|n| n.div_ceil(BLOCK)))?;
    if count > u32::MAX / 12
        || dims.iter().any(|&n| n > 1 << 24)
        || blocks > CHILD_INDEX_MASK / 2
        || blocks as usize > isize::MAX as usize / 128
    {
        return Err(PhysicsError::CapacityExceeded);
    }
    Ok(count)
}

fn index([nx, ny, _]: Cell, [x, y, z]: Cell) -> u32 {
    (z * ny + y) * nx + x
}

// Underflow is an out-of-grid coordinate, including at a concave edge.
fn neighbor(mut cell: Cell, face: u8) -> Cell {
    let i = (face / 2) as usize;
    cell[i] = if face & 1 == 0 {
        cell[i].wrapping_sub(1)
    } else {
        cell[i] + 1
    };
    cell
}

impl VoxelGrid3d {
    /// Builds a nonempty grid with positive cell dimensions. Occupancy is LSB first,
    /// one bit per (z * ny + y) * nx + x. Materials use the same order, including air.
    pub fn try_new(
        dims: [u32; 3],
        voxel_size: Vec3,
        occupied: Vec<u8>,
        materials: Option<Vec<u16>>,
    ) -> Result<Self, PhysicsError> {
        if !voxel_size.is_finite() {
            return Err(PhysicsError::NonFinite);
        }
        if voxel_size.x <= 0. || voxel_size.y <= 0. || voxel_size.z <= 0. {
            return Err(PhysicsError::InvalidParameter);
        }
        Self::bake(dims, voxel_size, occupied, materials)
    }

    /// Infers dimensions from the largest occupied coordinates. Duplicates are ignored.
    pub fn try_from_coords(voxel_size: Vec3, coords: &[[u32; 3]]) -> Result<Self, PhysicsError> {
        if coords.is_empty() {
            return Err(PhysicsError::DegenerateShape);
        }
        let mut dims = [0; 3];
        for c in coords {
            for i in 0..3 {
                dims[i] = dims[i].max(c[i].checked_add(1).ok_or(PhysicsError::CapacityExceeded)?);
            }
        }
        let mut bits = vec![0; capacity(dims)?.div_ceil(8) as usize];
        for &c in coords {
            let i = index(dims, c);
            bits[(i / 8) as usize] |= 1 << (i % 8);
        }
        Self::try_new(dims, voxel_size, bits, None)
    }

    /// Returns a shallow clone with a different back-face collision policy.
    pub fn with_back_face_mode(&self, mode: BackFaceMode) -> Self {
        let mut copy = self.clone();
        copy.back_face_mode = mode;
        copy
    }
    /// Default back-face collision policy for this voxel grid (`IgnoreBackFaces` by default).
    pub fn back_face_mode(&self) -> BackFaceMode {
        self.back_face_mode
    }

    /// Bakes a signed component-wise scale, preserving cell and triangle IDs.
    pub fn scaled(&self, s: Vec3) -> Result<Self, PhysicsError> {
        let v = self.voxel_size;
        let mut out = Self::bake(
            self.dims,
            Vec3::new(v.x * s.x, v.y * s.y, v.z * s.z),
            self.occupied.clone(),
            self.materials.clone(),
        )?;
        out.back_face_mode = self.back_face_mode;
        Ok(out)
    }

    fn bake(
        dims: Cell,
        voxel_size: Vec3,
        mut occupied: Vec<u8>,
        materials: Option<Vec<u16>>,
    ) -> Result<Self, PhysicsError> {
        use PhysicsError::*;
        let count = capacity(dims)? as usize;
        if occupied.len() != count.div_ceil(8)
            || materials.as_ref().is_some_and(|m| m.len() != count)
        {
            return Err(InvalidParameter);
        }
        if count & 7 != 0 {
            occupied[count / 8] &= (1 << (count % 8)) - 1;
        }
        if occupied.iter().all(|&b| b == 0) {
            return Err(DegenerateShape);
        }
        let s = voxel_size.abs();
        for (n, step) in dims.into_iter().zip([s.x, s.y, s.z]) {
            if !(n as f32 * step * 2.).is_finite() {
                return Err(NonFinite);
            }
            if step < MIN_SHAPE_THICKNESS_3D
                || (1..=n).any(|i| i as f32 * step == (i - 1) as f32 * step)
            {
                return Err(DegenerateShape);
            }
        }
        let filled = occupied
            .iter()
            .map(|b| b.count_ones() as usize)
            .sum::<usize>()
            == count;
        let mut grid = Self {
            filled,
            dims,
            voxel_size,
            occupied,
            materials,
            blocks: TerrainBvh4::default(),
            bounds: Aabb3::EMPTY,
            mirrored: (voxel_size.x < 0.) ^ (voxel_size.y < 0.) ^ (voxel_size.z < 0.),
            back_face_mode: BackFaceMode::IgnoreBackFaces,
        };
        let mut leaves = Vec::new();
        let [nx, ny, nz] = dims;
        for z in (0..nz).step_by(BLOCK as usize) {
            for y in (0..ny).step_by(BLOCK as usize) {
                for x in (0..nx).step_by(BLOCK as usize) {
                    let origin = [x, y, z];
                    let mut bounds = Aabb3::EMPTY;
                    grid.cells(origin, |c| {
                        if (0..6).any(|f| !grid.solid(neighbor(c, f))) {
                            bounds = bounds.union(grid.cell_bounds(c));
                        }
                    });
                    if bounds.min.is_finite() {
                        let id = index(dims, origin);
                        leaves.push(Bvh4Leaf3d {
                            bounds,
                            leaf_id: id,
                            tie_key: id.into(),
                            filter: CollisionFilter::ALL,
                        });
                        // Every occupied extremum necessarily has an exposed face.
                        grid.bounds = grid.bounds.union(bounds);
                    }
                }
            }
        }
        let b = grid.bounds;
        if !b.min.is_finite() || !b.max.is_finite() || !(b.max - b.min).length_squared().is_finite()
        {
            return Err(NonFinite);
        }
        grid.blocks = TerrainBvh4::try_build_sah(leaves)?;
        Ok(grid)
    }

    /// Whether the entire grid is one unperforated rectangular solid.
    pub fn is_filled(&self) -> bool {
        self.filled
    }
    /// Number of cells along X, Y and Z.
    pub fn dims(&self) -> [u32; 3] {
        self.dims
    }
    /// Signed local spacing after scaling.
    pub fn voxel_size(&self) -> Vec3 {
        self.voxel_size
    }
    /// Canonical occupancy bytes with unused high bits cleared.
    pub fn occupied(&self) -> &[u8] {
        &self.occupied
    }
    /// Tight bounds over occupied cells.
    pub fn local_aabb(&self) -> Aabb3 {
        self.bounds
    }
    fn solid_in(dims: Cell, occ: &[u8], c: Cell) -> bool {
        let [nx, ny, nz] = dims;
        if c[0] >= nx || c[1] >= ny || c[2] >= nz {
            return false;
        }
        let i = index(dims, c);
        occ[(i / 8) as usize] & (1 << (i % 8)) != 0
    }

    fn exposed_block_bounds_in(&self, occ: &[u8], block_origin: Cell) -> Aabb3 {
        let [nx, ny, nz] = self.dims;
        let [ox, oy, oz] = block_origin;
        let mut bounds = Aabb3::EMPTY;
        for k in oz..(oz + BLOCK).min(nz) {
            for j in oy..(oy + BLOCK).min(ny) {
                for i in ox..(ox + BLOCK).min(nx) {
                    let c = [i, j, k];
                    if Self::solid_in(self.dims, occ, c)
                        && (0..6).any(|f| !Self::solid_in(self.dims, occ, neighbor(c, f)))
                    {
                        bounds = bounds.union(self.cell_bounds(c));
                    }
                }
            }
        }
        bounds
    }

    /// Read-only preflight for [`Self::try_modify_cells`].
    ///
    /// Validates all coordinates, checks whether occupancy actually changes, verifies the grid
    /// remains non-empty with finite bounds, and returns per-4x4x4-block dirty local AABBs
    /// (preserving disjoint edit regions) plus the proposed total local AABB.
    ///
    /// Returns `Ok(None)` when `edits` is empty or leaves every cell's occupancy unchanged.
    pub fn preflight_modify_cells(
        &self,
        edits: &[([u32; 3], bool)],
    ) -> Result<Option<(Vec<Aabb3>, Aabb3)>, PhysicsError> {
        let Some((regions, new_bounds, _, _, _)) = self.plan_modify_cells(edits)? else {
            return Ok(None);
        };
        Ok(Some((regions, new_bounds)))
    }

    #[allow(clippy::type_complexity)]
    fn plan_modify_cells(
        &self,
        edits: &[([u32; 3], bool)],
    ) -> Result<Option<(Vec<Aabb3>, Aabb3, Vec<u8>, bool, Vec<(u32, Aabb3)>)>, PhysicsError> {
        use PhysicsError::*;
        if edits.is_empty() {
            return Ok(None);
        }
        let [nx, ny, nz] = self.dims;
        for &([x, y, z], _) in edits {
            if x >= nx || y >= ny || z >= nz {
                return Err(InvalidParameter);
            }
        }
        let mut next_occ = Vec::new();
        next_occ
            .try_reserve_exact(self.occupied.len())
            .map_err(|_| CapacityExceeded)?;
        next_occ.extend_from_slice(&self.occupied);
        for &(cell, solid) in edits {
            let bit = index(self.dims, cell) as usize;
            if solid {
                next_occ[bit / 8] |= 1u8 << (bit % 8);
            } else {
                next_occ[bit / 8] &= !(1u8 << (bit % 8));
            }
        }
        let count = (u64::from(nx) * u64::from(ny) * u64::from(nz)) as usize;
        if count & 7 != 0 {
            next_occ[count / 8] &= (1u8 << (count % 8)) - 1;
        }
        // Detect true no-op (including cancelling duplicate edits).
        if next_occ == self.occupied {
            return Ok(None);
        }
        let ones: usize = next_occ.iter().map(|b| b.count_ones() as usize).sum();
        if ones == 0 {
            return Err(DegenerateShape);
        }

        // Collect ONLY cells whose final occupancy changed, grouped by 4x4x4 cluster block so
        // disjoint edits (e.g. `[0,0,0]` and `[100,0,0]`) stay separate dirty AABBs.
        let mut cluster_cells: Vec<(u32, Cell)> = Vec::new();
        let mut dirty_blocks: Vec<u32> = Vec::new();
        for &(cell, _) in edits {
            let bit = index(self.dims, cell);
            let old_s = self.occupied[(bit / 8) as usize] & (1u8 << (bit % 8)) != 0;
            let new_s = next_occ[(bit / 8) as usize] & (1u8 << (bit % 8)) != 0;
            if old_s == new_s {
                continue;
            }
            let origin = [
                (cell[0] / BLOCK) * BLOCK,
                (cell[1] / BLOCK) * BLOCK,
                (cell[2] / BLOCK) * BLOCK,
            ];
            let block_id = index(self.dims, origin);
            cluster_cells.push((block_id, cell));
            dirty_blocks.push(block_id);
            for face in 0..6 {
                let nb = neighbor(cell, face);
                if nb[0] < nx && nb[1] < ny && nb[2] < nz {
                    let n_origin = [
                        (nb[0] / BLOCK) * BLOCK,
                        (nb[1] / BLOCK) * BLOCK,
                        (nb[2] / BLOCK) * BLOCK,
                    ];
                    dirty_blocks.push(index(self.dims, n_origin));
                }
            }
        }
        cluster_cells.sort_unstable_by_key(|&(bid, _)| bid);
        let mut dirty_regions: Vec<Aabb3> = Vec::new();
        let mut idx_c = 0;
        while idx_c < cluster_cells.len() {
            let bid = cluster_cells[idx_c].0;
            let mut region = Aabb3::EMPTY;
            while idx_c < cluster_cells.len() && cluster_cells[idx_c].0 == bid {
                region = region.union(self.cell_bounds(cluster_cells[idx_c].1));
                idx_c += 1;
            }
            dirty_regions.push(region);
        }

        dirty_blocks.sort_unstable();
        dirty_blocks.dedup();

        // Compute new bounds for each dirty block and proposed total bounds BEFORE mutating self.
        let mut block_updates: Vec<(u32, Aabb3)> = Vec::new();
        block_updates
            .try_reserve(dirty_blocks.len())
            .map_err(|_| CapacityExceeded)?;
        for &block_id in &dirty_blocks {
            let b = self.exposed_block_bounds_in(&next_occ, self.coords(block_id));
            block_updates.push((block_id, b));
        }

        let mut new_bounds = Aabb3::EMPTY;
        for l in self.blocks.leaves() {
            if dirty_blocks.binary_search(&l.leaf_id).is_err() {
                new_bounds = new_bounds.union(l.bounds);
            }
        }
        for &(_, b) in &block_updates {
            if b.min.is_finite() {
                new_bounds = new_bounds.union(b);
            }
        }
        if !new_bounds.min.is_finite()
            || !new_bounds.max.is_finite()
            || !(new_bounds.max - new_bounds.min)
                .length_squared()
                .is_finite()
        {
            return Err(NonFinite);
        }
        Ok(Some((
            dirty_regions,
            new_bounds,
            next_occ,
            ones == count,
            block_updates,
        )))
    }

    /// Locally updates voxel occupancy for `edits` atomically, locally refits affected 4x4x4
    /// BVH4 leaves+ancestors when block topology is unchanged (rebuilding SAH only when blocks
    /// appear or vanish), and returns the local-space AABB enclosing all modified cells (or
    /// [`Aabb3::EMPTY`] when `edits` is empty or leaves occupancy unchanged).
    ///
    /// Rejects out-of-bounds coordinates with [`PhysicsError::InvalidParameter`] and rejects
    /// clearing the last remaining solid cell with [`PhysicsError::DegenerateShape`] without
    /// mutating the grid.
    pub fn try_modify_cells(&mut self, edits: &[([u32; 3], bool)]) -> Result<Aabb3, PhysicsError> {
        let Some((dirty_regions, new_bounds, next_occ, filled, block_updates)) =
            self.plan_modify_cells(edits)?
        else {
            return Ok(Aabb3::EMPTY);
        };

        // Check whether the set of active exposed 4x4x4 blocks changed.
        let topology_unchanged = block_updates.iter().all(|&(block_id, b)| {
            let existed = self.blocks.has_leaf_id(block_id);
            let exists_now = b.min.is_finite();
            existed == exists_now
        });

        if topology_unchanged {
            // Prepare parent links before committing any state mutation.
            self.blocks.ensure_links()?;
            let mut active_updates = Vec::new();
            active_updates
                .try_reserve(block_updates.len())
                .map_err(|_| PhysicsError::CapacityExceeded)?;
            for &(block_id, b) in &block_updates {
                if b.min.is_finite() {
                    active_updates.push((block_id, b));
                }
            }
            self.blocks.refit_dirty_blocks(&active_updates)?;
            self.occupied = next_occ;
            self.filled = filled;
            self.bounds = new_bounds;
        } else {
            // Topology changed (a block became newly exposed or completely empty/buried).
            // Build the replacement BVH4 BEFORE mutating `self.occupied`.
            let mut leaves: Vec<Bvh4Leaf3d> = Vec::new();
            leaves
                .try_reserve(self.blocks.leaves().len() + block_updates.len())
                .map_err(|_| PhysicsError::CapacityExceeded)?;
            for &l in self.blocks.leaves() {
                if block_updates
                    .binary_search_by_key(&l.leaf_id, |&(bid, _)| bid)
                    .is_err()
                {
                    leaves.push(l);
                }
            }
            for &(block_id, b) in &block_updates {
                if b.min.is_finite() {
                    leaves.push(Bvh4Leaf3d {
                        bounds: b,
                        leaf_id: block_id,
                        tie_key: block_id.into(),
                        filter: CollisionFilter::ALL,
                    });
                }
            }
            leaves.sort_unstable_by_key(|l| l.tie_key);
            self.blocks.rebuild_from(leaves)?;
            self.occupied = next_occ;
            self.filled = filled;
            self.bounds = new_bounds;
        }

        let mut union_dirty = Aabb3::EMPTY;
        for r in dirty_regions {
            union_dirty = union_dirty.union(r);
        }
        Ok(union_dirty)
    }
    /// Conservative bounds of the transformed grid.
    pub fn world_aabb(&self, tf: Transform3) -> Aabb3 {
        grid_world_aabb(self.bounds, tf)
    }

    fn cell(&self, [x, y, z]: Cell) -> Option<u32> {
        let [nx, ny, nz] = self.dims;
        (x < nx && y < ny && z < nz).then(|| index(self.dims, [x, y, z]))
    }
    fn coords(&self, i: u32) -> Cell {
        let [nx, ny, _] = self.dims;
        [i % nx, i / nx % ny, i / nx / ny]
    }
    fn solid(&self, c: Cell) -> bool {
        self.cell(c)
            .is_some_and(|i| self.occupied[(i / 8) as usize] & (1 << (i % 8)) != 0)
    }
    /// Returns false outside the grid.
    pub fn is_solid(&self, x: u32, y: u32, z: u32) -> bool {
        self.solid([x, y, z])
    }
    /// Material ID, or zero for invalid coordinates or absent materials.
    pub fn cell_material(&self, x: u32, y: u32, z: u32) -> u16 {
        self.cell([x, y, z])
            .and_then(|i| self.materials.as_ref()?.get(i as usize))
            .copied()
            .unwrap_or(0)
    }
    /// Packs twelve times the cell ordinal plus twice the face and the triangle bit.
    /// Empty cells and culled faces reserve IDs.
    pub fn subshape_id(&self, x: u32, y: u32, z: u32, face: u8, tri: u8) -> Option<u32> {
        let i = self.cell([x, y, z])?;
        (face < 6 && tri < 2).then(|| 12 * i + u32::from(2 * face + tri))
    }
    /// Decodes a reserved ID into cell coordinates, face and triangle.
    pub fn decode_subshape_id(&self, id: u32) -> Option<(u32, u32, u32, u8, u8)> {
        let [x, y, z] = self.coords(id / 12);
        (z < self.dims[2]).then_some((x, y, z, (id / 2 % 6) as u8, (id % 2) as u8))
    }
    fn vertex(&self, [x, y, z]: Cell) -> Vec3 {
        let s = self.voxel_size;
        Vec3::new(x as f32 * s.x, y as f32 * s.y, z as f32 * s.z).flush_subnormal()
    }
    pub(crate) fn contains_cell_point(&self, p: Vec3) -> bool {
        let s = self.voxel_size;
        let indices = |v: f32, d: f32| {
            let i = (v / d) as u32;
            [i.saturating_sub(1), i, i.saturating_add(1)]
        };
        for x in indices(p.x, s.x) {
            for y in indices(p.y, s.y) {
                for z in indices(p.z, s.z) {
                    if self.is_solid(x, y, z)
                        && self.cell_bounds([x, y, z]).intersects(Aabb3::new(p, p))
                    {
                        return true;
                    }
                }
            }
        }
        false
    }
    pub(crate) fn visit_solid_bounds(&self, b: Aabb3, mut f: impl FnMut(Aabb3) -> bool) {
        if !self.bounds.intersects(b) {
            return;
        }
        if self.filled {
            f(self.bounds);
            return;
        }
        let s = self.voxel_size;
        for z in crate::export::grid_range(b.min.z, b.max.z, s.z, self.dims[2]) {
            for y in crate::export::grid_range(b.min.y, b.max.y, s.y, self.dims[1]) {
                for x in crate::export::grid_range(b.min.x, b.max.x, s.x, self.dims[0]) {
                    if self.is_solid(x, y, z) {
                        let cell = self.cell_bounds([x, y, z]);
                        if cell.intersects(b) && f(cell) {
                            return;
                        }
                    }
                }
            }
        }
    }
    fn cell_bounds(&self, c: Cell) -> Aabb3 {
        let a = self.vertex(c);
        let b = self.vertex(c.map(|i| i + 1));
        Aabb3::new(a.min(b), a.max(b))
    }
    fn normal(&self, face: u8) -> Vec3 {
        let s = self.voxel_size;
        let (axis, step) = match face / 2 {
            0 => (Vec3::X, s.x),
            1 => (Vec3::Y, s.y),
            _ => (Vec3::Z, s.z),
        };
        if (face & 1 == 0) ^ (step < 0.) {
            -axis
        } else {
            axis
        }
    }
    // Positive faces use cyclic tangent axes (u,v) so u cross v points out.
    // Each edge records its neighbor direction, with 6 marking the diagonal.
    fn triangle(&self, mut c: Cell, face: u8, tri: u8) -> ([Vec3; 3], [u8; 3]) {
        let axis = face / 2;
        let mut u = (axis + 1) % 3;
        let mut v = (axis + 2) % 3;
        if face & 1 == 0 {
            core::mem::swap(&mut u, &mut v);
        } else {
            c[axis as usize] += 1;
        }
        let along_u = neighbor(c, 2 * u + 1);
        let along_v = neighbor(c, 2 * v + 1);
        let diagonal = neighbor(along_u, 2 * v + 1);
        let (mut vertices, mut edges) = if tri == 0 {
            ([c, along_u, diagonal], [2 * v, 2 * u + 1, 6])
        } else {
            ([c, diagonal, along_v], [6, 2 * v + 1, 2 * u])
        };
        if self.mirrored {
            vertices.swap(1, 2);
            edges.reverse();
        }
        (vertices.map(|p| self.vertex(p)), edges)
    }
    fn exposed(&self, c: Cell, face: u8, tri: u8) -> bool {
        face < 6 && tri < 2 && self.solid(c) && !self.solid(neighbor(c, face))
    }
    /// Outward-wound vertices, or None for invalid, empty or internal faces.
    pub fn face_triangle(&self, x: u32, y: u32, z: u32, face: u8, tri: u8) -> Option<[Vec3; 3]> {
        let c = [x, y, z];
        self.exposed(c, face, tri)
            .then(|| self.triangle(c, face, tri).0)
    }
    fn angles(&self, c: Cell, face: u8, vertices: [Vec3; 3], edges: [u8; 3]) -> [i8; 3] {
        let n = self.normal(face);
        core::array::from_fn(|i| {
            let u = edges[i];
            if u == 6 {
                return 0;
            }
            let side = neighbor(c, u);
            let adjacent = if self.solid(neighbor(side, face)) {
                -self.normal(u)
            } else if self.solid(side) {
                return 0;
            } else {
                self.normal(u)
            };
            dihedral(n, adjacent, vertices[(i + 1) % 3] - vertices[i])
        })
    }
    /// Signed fold codes for edges 01, 12, 20. Flat edges are zero, convex
    /// folds positive and concave folds negative, including after reflection.
    pub fn edge_angles(&self, x: u32, y: u32, z: u32, face: u8, tri: u8) -> Option<[i8; 3]> {
        let c = [x, y, z];
        if !self.exposed(c, face, tri) {
            return None;
        }
        let (vertices, edges) = self.triangle(c, face, tri);
        Some(self.angles(c, face, vertices, edges))
    }
    fn cells(&self, [x, y, z]: Cell, mut visit: impl FnMut(Cell)) {
        let [nx, ny, nz] = self.dims;
        for k in z..(z + BLOCK).min(nz) {
            for j in y..(y + BLOCK).min(ny) {
                for i in x..(x + BLOCK).min(nx) {
                    if self.is_solid(i, j, k) {
                        visit([i, j, k]);
                    }
                }
            }
        }
    }
    pub(crate) fn blocks(&self) -> &TerrainBvh4 {
        &self.blocks
    }
    pub(crate) fn visit_block(
        &self,
        id: u32,
        bounds: Option<Aabb3>,
        mut visit: impl FnMut(SurfaceTriangle),
    ) {
        self.cells(self.coords(id), |c| {
            if bounds.is_some_and(|b| !b.intersects(self.cell_bounds(c))) {
                return;
            }
            for face in 0..6 {
                if self.solid(neighbor(c, face)) {
                    continue;
                }
                for tri in 0..2 {
                    let (vertices, edges) = self.triangle(c, face, tri);
                    let angles = if let Some(b) = bounds {
                        let [p, q, r] = vertices;
                        if !b.intersects(Aabb3::new(p.min(q).min(r), p.max(q).max(r))) {
                            continue;
                        }
                        // The mesh kernel reserves 0 for open boundaries and -1 for smooth seams.
                        self.angles(c, face, vertices, edges)
                            .map(|a| if a == 0 { -1 } else { a })
                    } else {
                        [0; 3]
                    };
                    let sub_id = 12 * index(self.dims, c) + u32::from(2 * face + tri);
                    visit(SurfaceTriangle {
                        vertices,
                        normal: self.normal(face),
                        angles,
                        id: sub_id,
                        tri_idx: sub_id,
                    });
                }
            }
        });
    }
    pub(crate) fn visit(&self, b: Aabb3, mode: SimdMode, mut visit: impl FnMut(SurfaceTriangle)) {
        self.blocks
            .query_aabb_with(b, mode, |id| self.visit_block(id, Some(b), &mut visit));
    }
    /// Best-first BVH4 point projection bounded by `max_dist_sq`, zero allocations.
    pub(crate) fn project_point_bounded(
        &self,
        p: DVec3,
        max_dist_sq: f64,
        mode: SimdMode,
    ) -> Option<(f64, DVec3, Vec3, u32)> {
        let mut best_d2 = max_dist_sq;
        let mut best = None;
        crate::heightfield::visit_nearest(
            self.blocks.nodes(),
            self.blocks.leaves(),
            [p, p],
            &mut best_d2,
            mode,
            |block_id, limit_d2| {
                self.visit_block(block_id, None, |f| {
                    project_triangle_into(p, f, limit_d2, &mut best);
                });
            },
        );
        best.map(|(q, n, id)| (best_d2, q, n, id))
    }
    /// Distance-pruned best-first BVH4 soft-body vertex collision with single-sided triangle
    /// thickness, zero allocations.
    pub(crate) fn collide_softbody_vertex_local(
        &self,
        p: DVec3,
        vertex_radius: f32,
        triangle_thickness: f32,
    ) -> Option<crate::SoftBodyVertexHit3d> {
        let mut acc = crate::softbody::SoftBodyTriAccumulator::new(
            vertex_radius,
            triangle_thickness,
            self.back_face_mode(),
        );
        let mut best_d2 = acc.best_d2;
        visit_bvh4_nodes_closest_point(
            self.blocks.nodes(),
            self.blocks.leaves(),
            p,
            &mut best_d2,
            |block_id, limit_d2| {
                acc.best_d2 = *limit_d2;
                let rad = crate::precision::sqrt(*limit_d2);
                let search = crate::precision::outward(
                    DVec3::new(p.x - rad, p.y - rad, p.z - rad),
                    DVec3::new(p.x + rad, p.y + rad, p.z + rad),
                );
                self.visit_block(block_id, Some(search), |f| {
                    acc.test_triangle(p, f);
                });
                *limit_d2 = acc.best_d2;
            },
        );
        acc.finish(p)
    }
    /// Visits every exposed triangle with its packed ID in block traversal order.
    pub fn visit_triangles(&self, mut visit: impl FnMut(u32, [Vec3; 3])) {
        for leaf in self.blocks.leaves() {
            self.visit_block(leaf.leaf_id, None, |f| visit(f.id, f.vertices));
        }
    }
    /// Resolves a local contact witness to its supporting face normal and material.
    /// At a rim, prefer the closest face aligned with the contact, then the lowest ID.
    pub fn surface_at(&self, p: Vec3, direction: Vec3) -> Option<(Vec3, u16)> {
        if !p.is_finite() || !direction.is_finite() {
            return None;
        }
        let pad = p.abs() * (4. * f32::EPSILON) + Vec3::splat(1e-4);
        let area = Aabb3::new(p - pad, p + pad);
        let mut best = None;
        self.blocks.query_aabb_with(area, SimdMode::Auto, |id| {
            self.cells(self.coords(id), |c| {
                let b = self.cell_bounds(c);
                if !area.intersects(b) {
                    return;
                }
                for face in 0..6 {
                    if self.solid(neighbor(c, face)) {
                        continue;
                    }
                    let n = self.normal(face);
                    let corner = if n.x + n.y + n.z > 0. { b.max } else { b.min };
                    let dist = (p - corner).dot(n).abs();
                    if dist > pad.dot(n).abs() {
                        continue;
                    }
                    let key = (-direction.dot(n).abs(), dist, index(self.dims, c), face);
                    if best.is_none_or(|(old, _)| key < old) {
                        best = Some((key, n));
                    }
                }
            });
        });
        let ((_, _, id, _), n) = best?;
        let [x, y, z] = self.coords(id);
        Some((n, self.cell_material(x, y, z)))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        ScaledShape3d, Shape3d, Sphere3d, TriMesh3d, cast_shape_voxels_3d, collide_shape_voxels_3d,
        point_in_shape_3d, project_point_3d, raycast_shape_3d, raycast_voxels_3d,
    };
    use baryx_foundation::{bvh::Ray3d, math::Quat};
    const I: Transform3 = Transform3::IDENTITY;
    const MODE: SimdMode = SimdMode::Auto;

    #[test]
    fn validation_precedes_allocation_and_rejects_collapsed_cells() {
        use PhysicsError::*;
        let s = Vec3::splat(1.);
        let new = VoxelGrid3d::try_new;
        for (size, e) in [
            (Vec3::ZERO, InvalidParameter),
            (-s, InvalidParameter),
            (s * 0.001, DegenerateShape),
            (s * f32::NAN, NonFinite),
            (s * f32::INFINITY, NonFinite),
            (s * f32::MAX, NonFinite),
            (s * 1.1e19, NonFinite),
        ] {
            assert_eq!(new([1; 3], size, vec![1], None).unwrap_err(), e);
        }
        assert_eq!(
            new([1, 0, 1], s, vec![], None).unwrap_err(),
            InvalidParameter
        );
        for dims in [[1 << 25, 1, 1], [1024, 1024, 342], [u32::MAX; 3]] {
            assert_eq!(new(dims, s, vec![], None).unwrap_err(), CapacityExceeded);
        }
        for (bits, mats, e) in [
            (vec![], None, InvalidParameter),
            (vec![1, 0], None, InvalidParameter),
            (vec![1], Some(vec![1]), InvalidParameter),
            (vec![0xfc], None, DegenerateShape),
        ] {
            assert_eq!(new([2, 1, 1], s, bits, mats).unwrap_err(), e);
        }
        assert_eq!(
            VoxelGrid3d::try_from_coords(s, &[]).unwrap_err(),
            DegenerateShape
        );
        assert_eq!(
            VoxelGrid3d::try_from_coords(s, &[[u32::MAX, 0, 0]]).unwrap_err(),
            CapacityExceeded
        );
        let v = VoxelGrid3d::try_from_coords(s, &[[0; 3]]).unwrap();
        assert_eq!(v.scaled(Vec3::ZERO).unwrap_err(), DegenerateShape);
        assert_eq!(v.scaled(Vec3::splat(f32::NAN)).unwrap_err(), NonFinite);
        // The first duplicate is near 2^24 / 1.5. The last two need not coincide.
        let n = 12_000_000;
        assert_eq!(
            new([1, n, 1], s * 1.5, vec![1; n as usize / 8], None).unwrap_err(),
            DegenerateShape
        );
    }

    #[test]
    fn sparse_grid_canonical_bits_bounds_and_reserved_ids() {
        let s = Vec3::new(2., 3., 4.);
        let g = VoxelGrid3d::try_from_coords(s, &[[1, 1, 1], [2, 1, 1], [1, 1, 1]]).unwrap();
        assert_eq!(g.dims(), [3, 2, 2]);
        assert_eq!(g.occupied(), [0, 12]);
        let v = VoxelGrid3d::try_new(g.dims(), s, vec![0, 252], Some((1..=12).collect())).unwrap();
        assert_eq!(v.occupied(), g.occupied());
        assert_eq!(v.cell_material(2, 1, 1), 12);
        assert_eq!(v.cell_material(u32::MAX, 0, 0), 0);
        assert!(!v.is_solid(3, 1, 1));
        assert_eq!(v.local_aabb().min, s);
        assert_eq!(v.local_aabb().max, Vec3::new(6., 6., 8.));
        assert_eq!(v.subshape_id(2, 1, 1, 5, 1), Some(143));
        for i in 0..144 {
            let (x, y, z, f, t) = v.decode_subshape_id(i).unwrap();
            assert_eq!(v.subshape_id(x, y, z, f, t), Some(i));
        }
        assert!(v.decode_subshape_id(144).is_none());
        assert!(v.subshape_id(2, 1, 1, 6, 0).is_none());
        assert!(v.face_triangle(0, 0, 0, 0, 0).is_none());
        assert!(v.edge_angles(2, 1, 1, 5, 2).is_none());
        let tf = Transform3 {
            p: Vec3::new(1e6, 17., -1e6),
            q: Quat::from_axis_angle(Vec3::Y, 0.7),
        };
        let b = v.world_aabb(tf);
        v.visit_triangles(|_, tri| {
            for p in tri {
                let p = tf.transform_point(p);
                assert!(b.intersects(Aabb3::new(p, p)));
            }
        });
    }

    #[test]
    fn culls_six_internal_directions_and_buried_blocks() {
        let g = VoxelGrid3d::try_new([2; 3], Vec3::splat(1.), vec![255], None).unwrap();
        let mut seen = [0; 6];
        g.visit(g.local_aabb(), MODE, |f| {
            let (x, y, z, face, t) = g.decode_subshape_id(f.id).unwrap();
            let axis = usize::from(face / 2);
            assert_eq!([x, y, z][axis], u32::from(face % 2));
            assert_eq!(g.face_triangle(x, y, z, face, t), Some(f.vertices));
            assert!(g.face_triangle(x, y, z, face ^ 1, t).is_none());
            assert!(g.edge_angles(x, y, z, face ^ 1, t).is_none());
            seen[face as usize] += 1;
        });
        assert_eq!(seen, [8; 6]);
        let g = VoxelGrid3d::try_new([12; 3], Vec3::splat(1.), vec![255; 216], None).unwrap();
        assert_eq!(g.blocks.leaves().len(), 26);
        let mut count = 0;
        g.visit_triangles(|_, _| count += 1);
        assert_eq!(count, 12 * 12 * 12);
    }

    #[test]
    fn every_fold_matches_indexed_mesh_under_all_reflections() {
        // Three mutually perpendicular arms expose convex, concave and flat edges.
        let base = VoxelGrid3d::try_from_coords(
            Vec3::splat(1.),
            &[[0; 3], [1, 0, 0], [0, 1, 0], [0, 0, 1]],
        )
        .unwrap();
        for mask in 0..8 {
            let sign = |bit| if mask & bit == 0 { 1. } else { -1. };
            let scale = Vec3::new(sign(1), 2. * sign(2), 3. * sign(4));
            let scaled =
                ScaledShape3d::try_new(Shape3d::Voxels(base.clone().into()), scale).unwrap();
            let Shape3d::Voxels(g) = scaled.shape() else {
                panic!()
            };
            assert_eq!(g.voxel_size(), scale);
            let mut vertices = Vec::new();
            let mut indices = Vec::new();
            let mut codes = Vec::new();
            g.visit(g.local_aabb(), MODE, |f| {
                let (x, y, z, face, t) = g.decode_subshape_id(f.id).unwrap();
                let [a, b, c] = f.vertices;
                let center = (g.vertex([x, y, z]) + g.vertex([x + 1, y + 1, z + 1])) * 0.5;
                assert!((b - a).cross(c - a).dot(a - center) > 0.);
                let angles = g.edge_angles(x, y, z, face, t).unwrap();
                assert!(angles.contains(&0));
                assert_eq!(angles.map(|a| if a == 0 { -1 } else { a }), f.angles);
                indices.push(f.vertices.map(|v| {
                    let i = vertices.iter().position(|&p| p == v).unwrap_or_else(|| {
                        vertices.push(v);
                        vertices.len() - 1
                    });
                    i as u32
                }));
                codes.push(f.angles);
            });
            let mesh = TriMesh3d::try_new(vertices, indices).unwrap();
            assert_eq!(codes, mesh.edge_angles());
            assert!(codes.iter().flatten().any(|&a| a < -1));
            assert!(codes.iter().flatten().any(|&a| a > 0));
            assert!(
                codes
                    .iter()
                    .any(|a| a.iter().filter(|&&x| x == -1).count() >= 2)
            );
        }
    }

    #[test]
    fn watertight_ray_ties_on_block_seams_and_corners() {
        let g = VoxelGrid3d::try_new([8, 1, 8], Vec3::splat(1.), vec![255; 8], None).unwrap();
        let shape = Shape3d::Voxels(g.clone().into());
        for (x, z, owner) in [
            (4., 4., [3, 3]),
            (4., 3.5, [3, 3]),
            (0., 0., [0, 0]),
            (8., 8., [7, 7]),
        ] {
            let p = Vec3::new(x, 1., z);
            for dir in [-Vec3::Y, Vec3::new(0.25, -1., -0.125)] {
                let ray = Ray3d {
                    origin: p - dir * 2.,
                    dir,
                    max_t: 2.,
                };
                let hit = raycast_voxels_3d(&g, I, ray, 2.).unwrap();
                // Oblique rays also intersect the side at an outer corner.
                // Both X faces precede +Y in the packed ID order.
                let (face, tri, normal) = if dir.x != 0. && x == 0. {
                    (0, 1, -Vec3::X)
                } else if dir.x != 0. && x == 8. {
                    (1, 0, -Vec3::X)
                } else {
                    (3, u8::from(x != z), Vec3::Y)
                };
                assert_eq!((hit.point, hit.normal, hit.t), (p, normal, 2.));
                assert_eq!(
                    g.decode_subshape_id(hit.subshape_id),
                    Some((owner[0], 0, owner[1], face, tri))
                );
                assert_eq!(raycast_shape_3d(&shape, I, ray, MODE), Some(hit));
                assert!(raycast_voxels_3d(&g, I, ray, 1.99).is_none());
            }
        }
        assert!(!point_in_shape_3d(&shape, I, Vec3::splat(0.5)));
        let ray = Ray3d {
            origin: Vec3::splat(0.5),
            dir: Vec3::X,
            max_t: 8.,
        };
        assert_eq!(raycast_voxels_3d(&g, I, ray, 8.).unwrap().t, 7.5);
    }

    #[test]
    fn projection_sweep_and_contacts_use_exposed_triangles() {
        let grid = VoxelGrid3d::try_from_coords(Vec3::splat(1.), &[[0; 3], [1, 0, 0]]).unwrap();
        let shape = Shape3d::Voxels(grid.clone().into());
        let at = |y| Transform3 {
            p: Vec3::new(1., y, 0.5),
            ..I
        };
        let p = project_point_3d(&shape, I, at(3.).p, MODE);
        assert_eq!(
            (p.point, p.normal, p.distance, p.inside),
            (at(1.).p, Vec3::Y, 2., false)
        );
        assert_eq!(grid.decode_subshape_id(p.subshape).unwrap().3, 3);
        assert_eq!(project_point_3d(&shape, I, at(0.5).p, MODE).distance, 0.5);
        let ball = Shape3d::Sphere(Sphere3d::try_new(0.25).unwrap());
        let cast = |end| cast_shape_voxels_3d(&ball, at(3.25), -Vec3::Y * 4., &grid, I, end, MODE);
        assert!(cast(0.4).is_none());
        let hit = cast(1.).unwrap();
        assert!((hit.fraction - 0.5).abs() < 1e-5);
        assert_eq!(hit.surface_normal, Vec3::Y);
        let mut out = Vec::new();
        collide_shape_voxels_3d(&ball, at(1.24), &grid, I, 0.01, MODE, &mut out);
        assert_eq!(out.len(), 2);
        assert!(out[0].0 < out[1].0);
        assert!(out.iter().all(|(_, m)| m.normal == -Vec3::Y));
        collide_shape_voxels_3d(&ball, at(1.24), &grid, I, f32::NAN, MODE, &mut out);
        assert!(out.is_empty());
    }

    #[test]
    fn voxel_hot_update_refits_locally_preserves_disjoint_clusters_and_is_atomic() {
        // Populate two solid blocks far apart plus cells inside block 0 so toggling one cell
        // preserves block topology and exercises local BVH4 refit.
        let mut coords = Vec::new();
        for x in 0..104u32 {
            coords.push([x, 0, 0]);
        }
        let mut grid = VoxelGrid3d::try_from_coords(Vec3::splat(1.0), &coords).unwrap();
        assert_eq!(grid.blocks.rebuild_count(), 1);
        assert_eq!(grid.blocks.refit_count(), 0);

        // Empty and unchanged / self-canceling edits are pure no-ops.
        assert!(grid.preflight_modify_cells(&[]).unwrap().is_none());
        let noop = grid
            .try_modify_cells(&[([0, 0, 0], false), ([0, 0, 0], true)])
            .unwrap();
        assert!(!noop.intersects(noop));
        assert_eq!(grid.blocks.rebuild_count(), 1);
        assert_eq!(grid.blocks.refit_count(), 0);

        // Disjoint edits at x=0 and x=100 stay separate dirty AABBs (never covering x=50).
        let (regions, _new_bounds) = grid
            .preflight_modify_cells(&[([0, 0, 0], false), ([100, 0, 0], false)])
            .unwrap()
            .expect("disjoint edits should produce dirty regions");
        assert_eq!(regions.len(), 2, "expected 2 disjoint dirty clusters");
        let mid_probe = Aabb3::new(Vec3::new(49.5, -1.0, -1.0), Vec3::new(50.5, 2.0, 2.0));
        assert!(
            regions.iter().all(|r| !r.intersects(mid_probe)),
            "disjoint dirty regions must not merge across x=50: {regions:?}"
        );

        // Mutating boundary cells inside populated 4x4x4 blocks shrinks their block AABBs and
        // refits locally up to the root without rebuilding SAH.
        let dirty = grid
            .try_modify_cells(&[([0, 0, 0], false), ([103, 0, 0], false)])
            .unwrap();
        assert!(dirty.intersects(dirty));
        assert_eq!(grid.blocks.rebuild_count(), 1);
        assert!(grid.blocks.refit_count() >= 1);
        assert!(!grid.is_solid(0, 0, 0));
        assert!(!grid.is_solid(103, 0, 0));

        // Clearing the final solid cell fails atomically without mutating occupied state.
        let mut tiny = VoxelGrid3d::try_from_coords(Vec3::splat(1.0), &[[0, 0, 0]]).unwrap();
        let before_occ = tiny.occupied.clone();
        let before_bounds = tiny.bounds;
        assert_eq!(
            tiny.try_modify_cells(&[([0, 0, 0], false)]),
            Err(PhysicsError::DegenerateShape)
        );
        assert_eq!(tiny.occupied, before_occ);
        assert_eq!(tiny.bounds, before_bounds);
    }
}
