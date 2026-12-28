//! Regular terrain with a BVH4 over 4 by 4 cell blocks.
use crate::{
    BackFaceMode, MIN_SHAPE_THICKNESS_3D, Manifold3d, RayCastOptions3d, Shape3d, ShapeRayHit3d,
    local,
    manifold::triangle_patch_with_options,
    precision::{closest_segment, narrow, outward, rotate, unit, wide},
    relative_pair,
    trimesh::{SurfaceTriangle, dihedral, triangle_normal},
    unit_or, valid_tf,
};
use alloc::{vec, vec::Vec};
use baryx_foundation::{
    bvh::{
        Bvh4Leaf3d, Bvh4Node3d, Bvh4Tree3d, CHILD_INDEX_MASK, CollisionFilter, EMPTY_SLOT,
        IS_LEAF_BIT, Ray3d,
    },
    error::PhysicsError,
    math::{
        Aabb3, DVec3, Transform3, Vec3, flush_subnormal_f32, max_f32, max_f64, min_f32, min_f64,
    },
    simd::{Simd4, Simd4Dispatch, SimdMode, dispatch_simd4},
};
const BLOCK: u32 = 4;

/// Lazily initialized parent/lookup tables for O(dirty * depth) incremental BVH4 refitting.
#[derive(Clone, Debug, Default)]
struct TerrainBvh4Links {
    /// `(parent_node_idx, child_slot)` for each leaf index.
    leaf_parent: Vec<(u32, u8)>,
    /// `(parent_node_idx, child_slot)` for each internal node (`u32::MAX` for root).
    node_parent: Vec<(u32, u8)>,
    /// Sorted `(leaf_id, leaf_idx)` mapping block IDs to dense leaf indices.
    leaf_order: Vec<(u32, u32)>,
}

/// 4-wide terrain BVH4 built via binned SAH with O(dirty * depth) local leaf+ancestor AABB refit
/// when block topology is unchanged.
#[derive(Clone, Debug, Default)]
pub(crate) struct TerrainBvh4 {
    nodes: Vec<Bvh4Node3d>,
    leaves: Vec<Bvh4Leaf3d>,
    root_bounds: Aabb3,
    links: Option<TerrainBvh4Links>,
    rebuild_count: u64,
    refit_count: u64,
}

impl TerrainBvh4 {
    pub(crate) fn try_build_sah(leaves: Vec<Bvh4Leaf3d>) -> Result<Self, PhysicsError> {
        let built = Bvh4Tree3d::try_build_sah(leaves)?;
        let mut nodes = Vec::new();
        nodes
            .try_reserve_exact(built.nodes().len())
            .map_err(|_| PhysicsError::CapacityExceeded)?;
        nodes.extend_from_slice(built.nodes());
        let mut stored_leaves = Vec::new();
        stored_leaves
            .try_reserve_exact(built.leaves().len())
            .map_err(|_| PhysicsError::CapacityExceeded)?;
        stored_leaves.extend_from_slice(built.leaves());
        Ok(Self {
            nodes,
            leaves: stored_leaves,
            root_bounds: built.root_bounds(),
            links: None,
            rebuild_count: 1,
            refit_count: 0,
        })
    }

    pub(crate) fn rebuild_from(&mut self, leaves: Vec<Bvh4Leaf3d>) -> Result<(), PhysicsError> {
        let mut next = Self::try_build_sah(leaves)?;
        next.rebuild_count = self.rebuild_count.saturating_add(1);
        next.refit_count = self.refit_count;
        *self = next;
        Ok(())
    }

    #[inline]
    pub(crate) fn nodes(&self) -> &[Bvh4Node3d] {
        &self.nodes
    }

    #[inline]
    pub(crate) fn leaves(&self) -> &[Bvh4Leaf3d] {
        &self.leaves
    }

    #[cfg(test)]
    pub(crate) fn rebuild_count(&self) -> u64 {
        self.rebuild_count
    }

    #[cfg(test)]
    pub(crate) fn refit_count(&self) -> u64 {
        self.refit_count
    }

    pub(crate) fn ensure_links(&mut self) -> Result<(), PhysicsError> {
        if self.links.is_some() {
            return Ok(());
        }
        let mut leaf_parent = Vec::new();
        leaf_parent
            .try_reserve_exact(self.leaves.len())
            .map_err(|_| PhysicsError::CapacityExceeded)?;
        leaf_parent.resize(self.leaves.len(), (u32::MAX, 0));

        let mut node_parent = Vec::new();
        node_parent
            .try_reserve_exact(self.nodes.len())
            .map_err(|_| PhysicsError::CapacityExceeded)?;
        node_parent.resize(self.nodes.len(), (u32::MAX, 0));

        let mut leaf_order = Vec::new();
        leaf_order
            .try_reserve_exact(self.leaves.len())
            .map_err(|_| PhysicsError::CapacityExceeded)?;
        for (i, leaf) in self.leaves.iter().enumerate() {
            leaf_order.push((leaf.leaf_id, i as u32));
        }
        leaf_order.sort_unstable_by_key(|&(id, _)| id);

        for (ni, node) in self.nodes.iter().enumerate() {
            for (slot, &cid) in node.child_id.iter().enumerate() {
                if cid == EMPTY_SLOT {
                    continue;
                }
                let idx = (cid & CHILD_INDEX_MASK) as usize;
                if cid & IS_LEAF_BIT != 0 {
                    leaf_parent[idx] = (ni as u32, slot as u8);
                } else {
                    node_parent[idx] = (ni as u32, slot as u8);
                }
            }
        }
        self.links = Some(TerrainBvh4Links {
            leaf_parent,
            node_parent,
            leaf_order,
        });
        Ok(())
    }

    pub(crate) fn has_leaf_id(&self, leaf_id: u32) -> bool {
        if let Some(links) = &self.links {
            links
                .leaf_order
                .binary_search_by_key(&leaf_id, |&(id, _)| id)
                .is_ok()
        } else {
            self.leaves.iter().any(|l| l.leaf_id == leaf_id)
        }
    }

    /// Refits only the specified `(leaf_id, new_bounds)` leaves and their ancestor paths to root
    /// in place, performing zero SAH rebuilds.
    pub(crate) fn refit_dirty_blocks(
        &mut self,
        updates: &[(u32, Aabb3)],
    ) -> Result<(), PhysicsError> {
        if updates.is_empty() || self.nodes.is_empty() {
            return Ok(());
        }
        self.ensure_links()?;
        let links = self.links.as_ref().expect("links initialized");
        let mut any_updated = false;
        for &(leaf_id, new_bounds) in updates {
            let Ok(pos) = links
                .leaf_order
                .binary_search_by_key(&leaf_id, |&(id, _)| id)
            else {
                continue;
            };
            let leaf_idx = links.leaf_order[pos].1 as usize;
            if self.leaves[leaf_idx].bounds == new_bounds {
                continue;
            }
            self.leaves[leaf_idx].bounds = new_bounds;
            any_updated = true;

            let (mut node_idx, mut slot) = links.leaf_parent[leaf_idx];
            let mut child_bounds = new_bounds;
            while node_idx != u32::MAX {
                let n = &mut self.nodes[node_idx as usize];
                let s = slot as usize;
                let unchanged = n.min_x[s] == child_bounds.min.x
                    && n.min_y[s] == child_bounds.min.y
                    && n.min_z[s] == child_bounds.min.z
                    && n.max_x[s] == child_bounds.max.x
                    && n.max_y[s] == child_bounds.max.y
                    && n.max_z[s] == child_bounds.max.z;
                if unchanged {
                    break;
                }
                n.min_x[s] = child_bounds.min.x;
                n.min_y[s] = child_bounds.min.y;
                n.min_z[s] = child_bounds.min.z;
                n.max_x[s] = child_bounds.max.x;
                n.max_y[s] = child_bounds.max.y;
                n.max_z[s] = child_bounds.max.z;

                let mut merged = Aabb3::EMPTY;
                for lane in 0..4 {
                    if n.child_id[lane] != EMPTY_SLOT {
                        merged = merged.union(Aabb3::new(
                            Vec3::new(n.min_x[lane], n.min_y[lane], n.min_z[lane]),
                            Vec3::new(n.max_x[lane], n.max_y[lane], n.max_z[lane]),
                        ));
                    }
                }
                let parent = links.node_parent[node_idx as usize];
                if parent.0 == u32::MAX {
                    self.root_bounds = merged;
                    break;
                }
                node_idx = parent.0;
                slot = parent.1;
                child_bounds = merged;
            }
        }
        if any_updated {
            self.refit_count = self.refit_count.saturating_add(1);
        }
        Ok(())
    }

    pub(crate) fn query_aabb_with<F>(&self, aabb: Aabb3, mode: SimdMode, mut visit: F)
    where
        F: FnMut(u32),
    {
        if self.nodes.is_empty()
            || !aabb.min.is_finite()
            || !aabb.max.is_finite()
            || !self.root_bounds.intersects(aabb)
        {
            return;
        }
        struct TerrainOverlap<'a, F> {
            nodes: &'a [Bvh4Node3d],
            leaves: &'a [Bvh4Leaf3d],
            aabb: Aabb3,
            visit: &'a mut F,
        }
        impl<F: FnMut(u32)> Simd4Dispatch for TerrainOverlap<'_, F> {
            type Output = ();
            #[inline(always)]
            fn call<S: Simd4>(self, s: S) {
                let q_min_x = s.splat_f32(self.aabb.min.x);
                let q_min_y = s.splat_f32(self.aabb.min.y);
                let q_min_z = s.splat_f32(self.aabb.min.z);
                let q_max_x = s.splat_f32(self.aabb.max.x);
                let q_max_y = s.splat_f32(self.aabb.max.y);
                let q_max_z = s.splat_f32(self.aabb.max.z);
                let mut stack = [0u32; 128];
                let mut sp = 1usize;
                while sp != 0 {
                    sp -= 1;
                    let node = &self.nodes[stack[sp] as usize];
                    let ox = s.mask_and(
                        s.cmp_le(s.load_f32s(&node.min_x), q_max_x),
                        s.cmp_ge(s.load_f32s(&node.max_x), q_min_x),
                    );
                    let oy = s.mask_and(
                        s.cmp_le(s.load_f32s(&node.min_y), q_max_y),
                        s.cmp_ge(s.load_f32s(&node.max_y), q_min_y),
                    );
                    let oz = s.mask_and(
                        s.cmp_le(s.load_f32s(&node.min_z), q_max_z),
                        s.cmp_ge(s.load_f32s(&node.max_z), q_min_z),
                    );
                    let mut mask = s.bitmask(s.mask_and(s.mask_and(ox, oy), oz));
                    while mask != 0 {
                        let lane = mask.trailing_zeros() as usize;
                        mask &= mask - 1;
                        let cid = node.child_id[lane];
                        if cid == EMPTY_SLOT {
                            continue;
                        }
                        let idx = (cid & CHILD_INDEX_MASK) as usize;
                        if cid & IS_LEAF_BIT != 0 {
                            (self.visit)(self.leaves[idx].leaf_id);
                        } else if sp < stack.len() {
                            stack[sp] = idx as u32;
                            sp += 1;
                        }
                    }
                }
            }
        }
        dispatch_simd4(
            mode,
            TerrainOverlap {
                nodes: &self.nodes,
                leaves: &self.leaves,
                aabb,
                visit: &mut visit,
            },
        );
    }
}
/// Samples advance in X within each Z row. The diagonal connects (x,z) to (x+1,z+1).
/// Triangle zero follows origin, +Z, diagonal and one follows origin, diagonal, +X.
/// Both face +Y before instance scaling. Holes reserve their IDs.
#[derive(Clone, Debug)]
pub struct HeightField3d {
    rows: u32,
    cols: u32,
    scale: Vec3,
    heights: Vec<f32>,
    holes: Option<Vec<u8>>,
    materials: Option<Vec<u16>>,
    angles: Vec<[i8; 3]>,
    pub(crate) blocks: TerrainBvh4,
    bounds: Aabb3,
    mirrored: bool,
    back_face_mode: BackFaceMode,
}
impl HeightField3d {
    /// Row-major local height samples before scaling.
    pub fn samples(&self) -> &[f32] {
        &self.heights
    }
    /// Builds an immutable grid. Hole bits are least significant first, one per row-major cell.
    /// Materials, when present, contain exactly one ID per cell.
    pub fn try_new(
        rows: u32,
        cols: u32,
        scale: Vec3,
        mut heights: Vec<f32>,
        holes: Option<Vec<u8>>,
        materials: Option<Vec<u16>>,
    ) -> Result<Self, PhysicsError> {
        use PhysicsError::*;
        if !scale.is_finite() || heights.iter().any(|x| !x.is_finite()) {
            return Err(NonFinite);
        }
        if rows < 2 || cols < 2 || scale.x <= 0. || scale.y <= 0. || scale.z <= 0. {
            return Err(InvalidParameter);
        }
        let cells = u64::from(rows - 1) * u64::from(cols - 1);
        let blocks = u64::from((rows - 1).div_ceil(BLOCK)) * u64::from((cols - 1).div_ceil(BLOCK));
        if blocks > u64::from(baryx_foundation::bvh::CHILD_INDEX_MASK / 2)
            || blocks > isize::MAX as u64 / 128
        {
            return Err(CapacityExceeded);
        }
        if cells > 1 << 31 || cells > isize::MAX as u64 / 6 || rows > 1 << 24 || cols > 1 << 24 {
            return Err(CapacityExceeded);
        }
        if heights.len() as u64 != u64::from(rows) * u64::from(cols)
            || holes
                .as_ref()
                .is_some_and(|v| v.len() != (cells as usize).div_ceil(8))
            || materials
                .as_ref()
                .is_some_and(|v| v.len() != cells as usize)
        {
            return Err(InvalidParameter);
        }
        // Normalize unused tail bits and an empty mask. Equivalent grids must
        // select identical support patches and contribute the same digest.
        let holes =
            holes.filter(|mask| (0..cells as usize).any(|i| mask[i / 8] & (1 << (i % 8)) != 0));
        for h in &mut heights {
            *h = flush_subnormal_f32(*h);
        }
        Self {
            rows,
            cols,
            scale,
            heights,
            holes,
            materials,
            angles: Vec::new(),
            blocks: TerrainBvh4::default(),
            bounds: Aabb3::EMPTY,
            mirrored: false,
            back_face_mode: BackFaceMode::IgnoreBackFaces,
        }
        .bake()
    }
    /// Returns a shallow clone with a different back-face collision policy.
    pub fn with_back_face_mode(&self, mode: BackFaceMode) -> Self {
        let mut copy = self.clone();
        copy.back_face_mode = mode;
        copy
    }
    /// Default back-face collision policy for this heightfield (`IgnoreBackFaces` by default).
    pub fn back_face_mode(&self) -> BackFaceMode {
        self.back_face_mode
    }
    /// Returns a scaled copy of this heightfield, supporting axis reflections.
    pub fn scaled(&self, s: Vec3) -> Result<Self, PhysicsError> {
        let mut grid = Self {
            rows: self.rows,
            cols: self.cols,
            scale: Vec3::new(self.scale.x * s.x, self.scale.y * s.y, self.scale.z * s.z),
            heights: self.heights.clone(),
            holes: self.holes.clone(),
            materials: self.materials.clone(),
            angles: Vec::new(),
            blocks: TerrainBvh4::default(),
            bounds: Aabb3::EMPTY,
            mirrored: false,
            back_face_mode: self.back_face_mode,
        };
        let d = grid.scale;
        grid.mirrored = (d.x < 0.) ^ (d.y < 0.) ^ (d.z < 0.);
        grid.bake()
    }
    fn bake(mut self) -> Result<Self, PhysicsError> {
        let s = self.scale.abs();
        if !s.is_finite() {
            return Err(PhysicsError::NonFinite);
        }
        if s.x < MIN_SHAPE_THICKNESS_3D || s.z < MIN_SHAPE_THICKNESS_3D || s.y == 0. {
            return Err(PhysicsError::DegenerateShape);
        }
        let w = self.cols - 1;
        let h = self.rows - 1;
        for (n, step) in [(w, s.x), (h, s.z)] {
            for i in 1..=n {
                if i as f32 * step == (i - 1) as f32 * step {
                    return Err(PhysicsError::DegenerateShape);
                }
            }
        }
        let mut bounds = Aabb3::EMPTY;
        for z in 0..=h {
            for x in 0..=w {
                let p = self.vertex(x, z);
                if !(p * 2.).is_finite() {
                    return Err(PhysicsError::NonFinite);
                }
                bounds = bounds.union(Aabb3::new(p, p));
            }
        }
        if !(bounds.max - bounds.min).length_squared().is_finite() {
            return Err(PhysicsError::NonFinite);
        }
        self.bounds = bounds;
        self.angles = vec![[0; 3]; w as usize * h as usize * 2];
        let mut leaves = Vec::new();
        for z in (0..h).step_by(BLOCK as usize) {
            for x in (0..w).step_by(BLOCK as usize) {
                let id = z * w + x;
                let mut b = Aabb3::EMPTY;
                self.visit_block(id, |face| {
                    for v in face.vertices {
                        b = b.union(Aabb3::new(v, v));
                    }
                });
                if b.min.is_finite() {
                    leaves.push(Bvh4Leaf3d {
                        bounds: b,
                        leaf_id: id,
                        tie_key: id as u64,
                        filter: CollisionFilter::ALL,
                    });
                }
            }
        }
        self.blocks = TerrainBvh4::try_build_sah(leaves)?;
        for z in 0..h {
            for x in 0..w {
                self.recompute_cell_angles(x, z);
            }
        }
        Ok(self)
    }

    fn recompute_cell_angles(&mut self, x: u32, z: u32) {
        for t in 0..2 {
            let Some(f) = self.face(x, z, t) else {
                continue;
            };
            let mut adj = if t == 0 {
                [(x.wrapping_sub(1), z, 1), (x, z + 1, 1), (x, z, 1)]
            } else {
                [(x, z, 0), (x + 1, z, 0), (x, z.wrapping_sub(1), 0)]
            };
            if self.mirrored {
                adj.reverse();
            }
            self.angles[f.id as usize] = [0; 3];
            for (e, (u, v, k)) in adj.into_iter().enumerate() {
                if let Some(g) = self.face(u, v, k) {
                    self.angles[f.id as usize][e] =
                        dihedral(f.normal, g.normal, f.vertices[(e + 1) % 3] - f.vertices[e]);
                }
            }
        }
    }

    /// Read-only preflight for [`Self::try_modify_samples`].
    ///
    /// Validates coordinates, finiteness, and resulting grid bounds without mutating `self`.
    /// Returns `Ok(None)` if all supplied samples match existing heights (no-op), or
    /// `Ok(Some((dirty_local_aabb, new_total_local_aabb)))` when at least one sample changes.
    pub fn preflight_modify_samples(
        &self,
        start_row: u32,
        start_col: u32,
        rows: u32,
        cols: u32,
        heights: &[f32],
    ) -> Result<Option<(Aabb3, Aabb3)>, PhysicsError> {
        use PhysicsError::*;
        if rows == 0 || cols == 0 {
            return Err(InvalidParameter);
        }
        let end_row = start_row.checked_add(rows).ok_or(InvalidParameter)?;
        let end_col = start_col.checked_add(cols).ok_or(InvalidParameter)?;
        if end_row > self.rows || end_col > self.cols {
            return Err(InvalidParameter);
        }
        let expected =
            usize::try_from(u64::from(rows) * u64::from(cols)).map_err(|_| CapacityExceeded)?;
        if heights.len() != expected {
            return Err(InvalidParameter);
        }
        let mut any_changed = false;
        for (rz, row_slice) in heights.chunks_exact(cols as usize).enumerate() {
            let z = start_row + rz as u32;
            let row_base = z as usize * self.cols as usize + start_col as usize;
            for (cx, &raw_h) in row_slice.iter().enumerate() {
                if !raw_h.is_finite() {
                    return Err(NonFinite);
                }
                let x = start_col + cx as u32;
                let h = flush_subnormal_f32(raw_h);
                let p = Vec3::new(
                    x as f32 * self.scale.x,
                    h * self.scale.y,
                    z as f32 * self.scale.z,
                )
                .flush_subnormal();
                if !(p * 2.0).is_finite() {
                    return Err(NonFinite);
                }
                if self.heights[row_base + cx] != h {
                    any_changed = true;
                }
            }
        }
        if !any_changed {
            return Ok(None);
        }

        // Compute proposed total bounds BEFORE any mutation so overflow fails atomically.
        let w = self.cols - 1;
        let h_cells = self.rows - 1;
        let proposed_height = |x: u32, z: u32| -> f32 {
            if z >= start_row && z < end_row && x >= start_col && x < end_col {
                let idx = (z - start_row) as usize * cols as usize + (x - start_col) as usize;
                flush_subnormal_f32(heights[idx])
            } else {
                self.heights[z as usize * self.cols as usize + x as usize]
            }
        };
        let mut min_y = f32::INFINITY;
        let mut max_y = f32::NEG_INFINITY;
        for z in 0..self.rows {
            for x in 0..self.cols {
                let y = flush_subnormal_f32(proposed_height(x, z) * self.scale.y);
                min_y = min_f32(min_y, y);
                max_y = max_f32(max_y, y);
            }
        }
        let p00 = self.vertex(0, 0);
        let p11 = self.vertex(w, h_cells);
        let min_x = min_f32(p00.x, p11.x);
        let max_x = max_f32(p00.x, p11.x);
        let min_z = min_f32(p00.z, p11.z);
        let max_z = max_f32(p00.z, p11.z);
        let new_bounds = Aabb3::new(
            Vec3::new(min_x, min_y, min_z),
            Vec3::new(max_x, max_y, max_z),
        );
        if !new_bounds.min.is_finite()
            || !new_bounds.max.is_finite()
            || !(new_bounds.max - new_bounds.min)
                .length_squared()
                .is_finite()
        {
            return Err(NonFinite);
        }

        // Compute tight pre-edit + post-edit local dirty AABB across vertices of affected cells.
        let vx_lo = start_col.saturating_sub(1);
        let vx_hi = end_col.min(self.cols - 1);
        let vz_lo = start_row.saturating_sub(1);
        let vz_hi = end_row.min(self.rows - 1);
        let mut dirty_bounds = Aabb3::EMPTY;
        for z in vz_lo..=vz_hi {
            for x in vx_lo..=vx_hi {
                let p_old = self.vertex(x, z);
                dirty_bounds = dirty_bounds.union(Aabb3::new(p_old, p_old));
                let p_new = Vec3::new(
                    x as f32 * self.scale.x,
                    proposed_height(x, z) * self.scale.y,
                    z as f32 * self.scale.z,
                )
                .flush_subnormal();
                dirty_bounds = dirty_bounds.union(Aabb3::new(p_new, p_new));
            }
        }
        Ok(Some((dirty_bounds, new_bounds)))
    }

    /// Locally updates a rectangular sub-grid of height samples atomically, incrementally refits
    /// affected dihedral edge angles and 4x4 BVH4 block leaves + ancestor AABBs without a full
    /// SAH rebuild, and returns the local-space AABB enclosing both pre-edit and post-edit
    /// affected terrain geometry (or [`Aabb3::EMPTY`] if all samples were unchanged).
    pub fn try_modify_samples(
        &mut self,
        start_row: u32,
        start_col: u32,
        rows: u32,
        cols: u32,
        heights: &[f32],
    ) -> Result<Aabb3, PhysicsError> {
        let Some((dirty_bounds, new_bounds)) =
            self.preflight_modify_samples(start_row, start_col, rows, cols, heights)?
        else {
            return Ok(Aabb3::EMPTY);
        };
        let end_row = start_row + rows;
        let end_col = start_col + cols;
        let w = self.cols - 1;
        let h_cells = self.rows - 1;

        // Reserve parent links and dirty block buffer BEFORE mutating heights so failures are atomic.
        self.blocks.ensure_links()?;
        let bx_lo = (start_col.saturating_sub(1) / BLOCK) * BLOCK;
        let bx_hi = end_col.min(w);
        let bz_lo = (start_row.saturating_sub(1) / BLOCK) * BLOCK;
        let bz_hi = end_row.min(h_cells);
        let dirty_block_cap = ((bx_hi.saturating_sub(bx_lo)).div_ceil(BLOCK) as usize)
            .saturating_mul((bz_hi.saturating_sub(bz_lo)).div_ceil(BLOCK) as usize);
        let mut block_updates = Vec::new();
        block_updates
            .try_reserve(dirty_block_cap)
            .map_err(|_| PhysicsError::CapacityExceeded)?;

        // Commit validated heights and overall bounds.
        for (rz, row_slice) in heights.chunks_exact(cols as usize).enumerate() {
            let z = (start_row + rz as u32) as usize;
            let base = z * self.cols as usize + start_col as usize;
            for (cx, &raw_h) in row_slice.iter().enumerate() {
                self.heights[base + cx] = flush_subnormal_f32(raw_h);
            }
        }
        self.bounds = new_bounds;

        // Recompute dihedral angles only for cells touching the edited vertices plus 1-cell border.
        let ax_lo = start_col.saturating_sub(2);
        let ax_hi = end_col.saturating_add(1).min(w);
        let az_lo = start_row.saturating_sub(2);
        let az_hi = end_row.saturating_add(1).min(h_cells);
        for z in az_lo..az_hi {
            for x in ax_lo..ax_hi {
                self.recompute_cell_angles(x, z);
            }
        }

        // Local leaf + ancestor AABB refit for only the affected 4x4 blocks (zero SAH rebuild).
        for bz in (bz_lo..bz_hi).step_by(BLOCK as usize) {
            for bx in (bx_lo..bx_hi).step_by(BLOCK as usize) {
                let block_id = bz * w + bx;
                if !self.blocks.has_leaf_id(block_id) {
                    continue;
                }
                let mut b = Aabb3::EMPTY;
                self.visit_block(block_id, |face| {
                    for v in face.vertices {
                        b = b.union(Aabb3::new(v, v));
                    }
                });
                if b.min.is_finite() {
                    block_updates.push((block_id, b));
                }
            }
        }
        self.blocks.refit_dirty_blocks(&block_updates)?;
        Ok(dirty_bounds)
    }
    /// Sample row count along Z.
    pub fn rows(&self) -> u32 {
        self.rows
    }
    /// Sample column count along X.
    pub fn cols(&self) -> u32 {
        self.cols
    }
    /// Sample spacing and height multiplier.
    pub fn scale(&self) -> Vec3 {
        self.scale
    }
    /// Whether the entire grid is a single, unperforated horizontal rectangle.
    pub fn is_planar_rectangle(&self) -> bool {
        self.holes.is_none() && self.bounds.min.y == self.bounds.max.y
    }
    /// Grid bounds including samples belonging to holes.
    pub fn local_aabb(&self) -> Aabb3 {
        self.bounds
    }
    /// Conservative transformed sample bounds.
    pub fn world_aabb(&self, tf: Transform3) -> Aabb3 {
        grid_world_aabb(self.bounds, tf)
    }
    fn cell(&self, x: u32, z: u32) -> Option<u32> {
        (x < self.cols - 1 && z < self.rows - 1).then(|| z * (self.cols - 1) + x)
    }
    /// Packs twice the row-major cell ordinal plus the triangle bit.
    pub fn subshape_id(&self, x: u32, z: u32, t: u8) -> Option<u32> {
        let i = self.cell(x, z)?;
        (t < 2).then(|| 2 * i + t as u32)
    }
    /// Decodes a reserved ID, including holes.
    pub fn decode_subshape_id(&self, id: u32) -> Option<(u32, u32, u8)> {
        let i = id / 2;
        let w = self.cols - 1;
        (i / w < self.rows - 1).then_some((i % w, i / w, (id & 1) as u8))
    }
    /// Returns zero for absent materials and invalid coordinates.
    pub fn cell_material(&self, x: u32, z: u32) -> u16 {
        self.cell(x, z)
            .and_then(|i| self.materials.as_ref()?.get(i as usize))
            .copied()
            .unwrap_or(0)
    }
    /// Out-of-grid cells count as holes.
    pub fn is_hole(&self, x: u32, z: u32) -> bool {
        self.cell(x, z).is_none_or(|i| {
            self.holes
                .as_ref()
                .is_some_and(|v| v[(i / 8) as usize] & (1 << (i % 8)) != 0)
        })
    }
    fn vertex(&self, x: u32, z: u32) -> Vec3 {
        Vec3::new(
            x as f32 * self.scale.x,
            self.heights[z as usize * self.cols as usize + x as usize] * self.scale.y,
            z as f32 * self.scale.z,
        )
        .flush_subnormal()
    }
    /// Wound local vertices of a collidable triangle.
    pub fn triangle(&self, x: u32, z: u32, t: u8) -> Option<[Vec3; 3]> {
        if t > 1 || self.is_hole(x, z) {
            return None;
        }
        let a = self.vertex(x, z);
        let b = self.vertex(x + 1, z + 1);
        let mut v = if t == 0 {
            [a, self.vertex(x, z + 1), b]
        } else {
            [a, b, self.vertex(x + 1, z)]
        };
        if self.mirrored {
            v.swap(1, 2)
        }
        Some(v)
    }
    /// Edge codes for 01, 12, 20 in the same convention as a triangle mesh.
    pub fn edge_angles(&self, x: u32, z: u32, t: u8) -> Option<[i8; 3]> {
        let i = self.subshape_id(x, z, t)?;
        (!self.is_hole(x, z)).then(|| self.angles[i as usize])
    }
    fn face(&self, x: u32, z: u32, t: u8) -> Option<SurfaceTriangle> {
        let vertices = self.triangle(x, z, t)?;
        let id = self.subshape_id(x, z, t)?;
        Some(SurfaceTriangle {
            vertices,
            id,
            normal: triangle_normal(vertices),
            angles: self.angles[id as usize],
            tri_idx: id,
        })
    }
    pub(crate) fn visit_block(&self, id: u32, mut visit: impl FnMut(SurfaceTriangle)) {
        let x = id % (self.cols - 1);
        let z = id / (self.cols - 1);
        for j in z..(z + BLOCK).min(self.rows - 1) {
            for i in x..(x + BLOCK).min(self.cols - 1) {
                for t in 0..2 {
                    if let Some(f) = self.face(i, j, t) {
                        visit(f)
                    }
                }
            }
        }
    }
    pub(crate) fn visit(&self, b: Aabb3, mode: SimdMode, mut visit: impl FnMut(SurfaceTriangle)) {
        self.blocks.query_aabb_with(b, mode, |id| {
            self.visit_block(id, |f| {
                let [p, q, r] = f.vertices;
                if b.intersects(Aabb3::new(p.min(q).min(r), p.max(q).max(r))) {
                    visit(f)
                }
            })
        });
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
        // Seed the bound with expanding cell windows around the horizontal projection.
        // The block tree handles large holes and rejects distant columns by full 3D distance.
        let x = ((p.x / self.scale.x as f64) as u32).min(self.cols - 2);
        let z = ((p.z / self.scale.z as f64) as u32).min(self.rows - 2);
        let mut window = 0;
        for r in 0..=BLOCK {
            window = r;
            for j in z.saturating_sub(r)..=(z + r).min(self.rows - 2) {
                for i in x.saturating_sub(r)..=(x + r).min(self.cols - 2) {
                    if i.abs_diff(x).max(j.abs_diff(z)) != r {
                        continue;
                    }
                    for t in 0..2 {
                        if let Some(f) = self.face(i, j, t) {
                            project_triangle_into(p, f, &mut best_d2, &mut best);
                        }
                    }
                }
            }
            if best.is_some() {
                break;
            }
        }
        visit_nearest(
            self.blocks.nodes(),
            self.blocks.leaves(),
            [p, p],
            &mut best_d2,
            mode,
            |block_id, limit_d2| {
                self.visit_block(block_id, |f| {
                    let cell = f.id / 2;
                    if (cell % (self.cols - 1)).abs_diff(x) > window
                        || (cell / (self.cols - 1)).abs_diff(z) > window
                    {
                        project_triangle_into(p, f, limit_d2, &mut best);
                    }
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
                self.visit_block(block_id, |f| {
                    acc.test_triangle(p, f);
                });
                *limit_d2 = acc.best_d2;
            },
        );
        acc.finish(p)
    }
}
/// Best-first squared-distance traversal over raw `Bvh4Node3d` / `Bvh4Leaf3d` slices.
pub(crate) fn visit_bvh4_nodes_closest_point(
    nodes: &[Bvh4Node3d],
    leaves: &[Bvh4Leaf3d],
    p: DVec3,
    best_d2: &mut f64,
    visit_leaf: impl FnMut(u32, &mut f64),
) {
    visit_nearest(nodes, leaves, [p, p], best_d2, SimdMode::Auto, visit_leaf);
}
/// A negative bound from the visitor terminates the search immediately.
pub(crate) fn visit_nearest(
    nodes: &[Bvh4Node3d],
    leaves: &[Bvh4Leaf3d],
    area: [DVec3; 2],
    best_d2: &mut f64,
    mode: SimdMode,
    visit_leaf: impl FnMut(u32, &mut f64),
) {
    struct Search<'a, F> {
        nodes: &'a [Bvh4Node3d],
        leaves: &'a [Bvh4Leaf3d],
        area: [DVec3; 2],
        best_d2: &'a mut f64,
        visit_leaf: F,
    }
    impl<F: FnMut(u32, &mut f64)> Simd4Dispatch for Search<'_, F> {
        type Output = ();
        fn call<S: Simd4>(self, simd: S) {
            let Search {
                nodes,
                leaves,
                area: [lo, hi],
                best_d2,
                mut visit_leaf,
            } = self;
            if nodes.is_empty() {
                return;
            }
            let mut stack = [(0.0_f64, 0u32); 128];
            stack[0] = (0.0, 0);
            let mut sp = 1usize;
            while sp != 0 {
                sp -= 1;
                let (node_d2, child) = stack[sp];
                if node_d2 > *best_d2 {
                    continue;
                }
                let idx = (child & CHILD_INDEX_MASK) as usize;
                if child & IS_LEAF_BIT != 0 {
                    visit_leaf(leaves[idx].leaf_id, best_d2);
                    if *best_d2 < 0. {
                        return;
                    }
                    continue;
                }
                let node = &nodes[idx];
                let base = sp;
                // Cull four lanes against a conservatively rounded search window, then
                // order survivors by the precise squared lower bound.
                let r = crate::precision::sqrt(*best_d2).next_up();
                let axis = |lo: &[f32; 4], hi: &[f32; 4], a: f64, b: f64| {
                    simd.mask_and(
                        simd.cmp_le(
                            simd.load_f32s(lo),
                            simd.splat_f32(((b + r).next_up() as f32).next_up()),
                        ),
                        simd.cmp_ge(
                            simd.load_f32s(hi),
                            simd.splat_f32(((a - r).next_down() as f32).next_down()),
                        ),
                    )
                };
                let active = simd.bitmask(simd.mask_and(
                    axis(&node.min_x, &node.max_x, lo.x, hi.x),
                    simd.mask_and(
                        axis(&node.min_y, &node.max_y, lo.y, hi.y),
                        axis(&node.min_z, &node.max_z, lo.z, hi.z),
                    ),
                ));
                for l in 0..4 {
                    let cid = node.child_id[l];
                    if cid == EMPTY_SLOT || active & (1 << l) == 0 {
                        continue;
                    }
                    let dx = max_f64(
                        0.0,
                        max_f64(node.min_x[l] as f64 - hi.x, lo.x - node.max_x[l] as f64),
                    );
                    let dy = max_f64(
                        0.0,
                        max_f64(node.min_y[l] as f64 - hi.y, lo.y - node.max_y[l] as f64),
                    );
                    let dz = max_f64(
                        0.0,
                        max_f64(node.min_z[l] as f64 - hi.z, lo.z - node.max_z[l] as f64),
                    );
                    let d2 = dx * dx + dy * dy + dz * dz;
                    if d2 <= *best_d2 && sp < stack.len() {
                        let mut pos = sp;
                        while pos > base && stack[pos - 1].0 < d2 {
                            stack[pos] = stack[pos - 1];
                            pos -= 1;
                        }
                        stack[pos] = (d2, cid);
                        sp += 1;
                    }
                }
            }
        }
    }
    dispatch_simd4(
        mode,
        Search {
            nodes,
            leaves,
            area,
            best_d2,
            visit_leaf,
        },
    )
}
pub(crate) fn project_triangle_into(
    p: DVec3,
    f: SurfaceTriangle,
    best_d2: &mut f64,
    best: &mut Option<(DVec3, Vec3, u32)>,
) {
    let [a, b, c] = f.vertices.map(wide);
    let dx = max_f64(
        0.0,
        max_f64(
            min_f64(a.x, min_f64(b.x, c.x)) - p.x,
            p.x - max_f64(a.x, max_f64(b.x, c.x)),
        ),
    );
    let dy = max_f64(
        0.0,
        max_f64(
            min_f64(a.y, min_f64(b.y, c.y)) - p.y,
            p.y - max_f64(a.y, max_f64(b.y, c.y)),
        ),
    );
    let dz = max_f64(
        0.0,
        max_f64(
            min_f64(a.z, min_f64(b.z, c.z)) - p.z,
            p.z - max_f64(a.z, max_f64(b.z, c.z)),
        ),
    );
    if dx * dx + dy * dy + dz * dz > *best_d2 {
        return;
    }
    let edges = [(a, b), (b, c), (c, a)];
    let n = crate::trimesh::area_vector(f.vertices);
    let mut test = |q: DVec3| {
        let delta = p - q;
        let d = delta.length_squared();
        if d <= *best_d2 && best.is_none_or(|(_, _, old_id)| (d, f.id) < (*best_d2, old_id)) {
            *best_d2 = d;
            *best = Some((q, if d == 0.0 { f.normal } else { unit(delta) }, f.id));
        }
    };
    if n.length_squared() > 0.0
        && edges
            .iter()
            .all(|&(u, v)| (v - u).cross(p - u).dot(n) >= 0.0)
    {
        test(p - (n * ((p - a).dot(n) / n.length_squared())));
    } else {
        for (u, v) in edges {
            test(closest_segment(u, v, p));
        }
    }
}
pub(crate) fn grid_world_aabb(b: Aabb3, tf: Transform3) -> Aabb3 {
    if !valid_tf(tf) {
        return Aabb3::EMPTY;
    }
    let mut out = Aabb3::EMPTY;
    // Rotate the corners explicitly to avoid cancellation on thin axes.
    for x in [b.min.x, b.max.x] {
        for y in [b.min.y, b.max.y] {
            for z in [b.min.z, b.max.z] {
                let v = rotate(tf.q, wide(Vec3::new(x, y, z)));
                out = out.union(crate::precision::outward(v, v));
            }
        }
    }
    if tf.q.x != 0. || tf.q.y != 0. || tf.q.z != 0. {
        let e = out.min.abs().max(out.max.abs());
        let pad = Vec3::splat(12. * f32::EPSILON * max_f32(e.x, max_f32(e.y, e.z)));
        out.min -= pad;
        out.max += pad;
    }
    Aabb3::from_f64_offset(out, wide(tf.p))
}

enum Grid<'a> {
    Heights(&'a HeightField3d),
    Voxels(&'a crate::VoxelGrid3d),
}

// Project along the dominant axis. Shared vertices use exactly the same shear,
// so reversing a shared edge only negates its determinant. Defer division to
// preserve zero edge functions for rays aimed directly at a vertex.
pub(crate) struct TerrainRay {
    origin: DVec3,
    dir: DVec3,
    axis: usize,
    limit: f64,
}
impl TerrainRay {
    pub(crate) fn new(origin: DVec3, dir: DVec3, limit: f64) -> Self {
        let d = [dir.x, dir.y, dir.z];
        let mut axis = 0;
        for k in 1..3 {
            if d[k].abs() > d[axis].abs() {
                axis = k;
            }
        }
        Self {
            origin,
            dir,
            axis,
            limit,
        }
    }
    // An axial segment is its own AABB. Round only the broadphase bounds
    // outwards, including the product before adding a possibly distant origin.
    // The shared-edge predicate still uses the original f64 ray and limit.
    fn axial_bounds(&self) -> Option<Aabb3> {
        let d = [self.dir.x, self.dir.y, self.dir.z];
        let k = self.axis;
        if d[(k + 1) % 3] != 0. || d[(k + 2) % 3] != 0. {
            return None;
        }
        let mut lo = [self.origin.x, self.origin.y, self.origin.z];
        let mut hi = lo;
        let delta = d[k] * self.limit;
        if d[k] < 0. {
            lo[k] = (lo[k] + delta.next_down()).next_down();
        } else {
            hi[k] = (hi[k] + delta.next_up()).next_up();
        }
        let bounds = outward(
            DVec3::new(lo[0], lo[1], lo[2]),
            DVec3::new(hi[0], hi[1], hi[2]),
        );
        (bounds.min.is_finite() && bounds.max.is_finite()).then_some(bounds)
    }

    pub(crate) fn triangle(&self, vertices: [Vec3; 3]) -> Option<f64> {
        let k = self.axis;
        let i = (k + 1) % 3;
        let j = (k + 2) % 3;
        let d = [self.dir.x, self.dir.y, self.dir.z];
        let [a, b, c] = vertices.map(|v| {
            let v = wide(v) - self.origin;
            let p = [v.x, v.y, v.z];
            [p[i] * d[k] - p[k] * d[i], p[j] * d[k] - p[k] * d[j], p[k]]
        });
        let edge = |a: [f64; 3], b: [f64; 3]| a[0] * b[1] - a[1] * b[0];
        let (u, v, w) = (edge(b, c), edge(c, a), edge(a, b));
        if (u < 0. || v < 0. || w < 0.) && (u > 0. || v > 0. || w > 0.) {
            return None;
        }
        let det = u + v + w;
        if det == 0. {
            return None;
        }
        // Cancel the opposite area at a vertex so all incident triangles
        // produce exactly the same time for the packed-ID tie break.
        let t = match (u == 0., v == 0., w == 0.) {
            _ if a[2] == b[2] && b[2] == c[2] => a[2] / d[k],
            (_, true, true) => a[2] / d[k],
            (true, _, true) => b[2] / d[k],
            (true, true, _) => c[2] / d[k],
            _ => (u * a[2] + v * b[2] + w * c[2]) / (det * d[k]),
        };
        (t >= 0. && t <= self.limit).then_some(t)
    }
    // Traverse the existing BVH in f64. The f32 slab kernel treats very small
    // components as parallel and cannot represent the rebased ray exactly.
    fn visit_nodes(
        &self,
        nodes: &[Bvh4Node3d],
        leaves: &[Bvh4Leaf3d],
        index: usize,
        visit: &mut impl FnMut(u32),
    ) {
        let Some(node) = nodes.get(index) else {
            return;
        };
        'lane: for (i, child) in node.child_id.into_iter().enumerate() {
            if child == EMPTY_SLOT {
                continue;
            }
            let (mut enter, mut exit) = (0., self.limit);
            for (o, d, lo, hi) in [
                (self.origin.x, self.dir.x, node.min_x[i], node.max_x[i]),
                (self.origin.y, self.dir.y, node.min_y[i], node.max_y[i]),
                (self.origin.z, self.dir.z, node.min_z[i], node.max_z[i]),
            ] {
                let a = (lo as f64 - o).next_down();
                let b = (hi as f64 - o).next_up();
                if d == 0. {
                    if a > 0. || b < 0. {
                        continue 'lane;
                    }
                } else {
                    enter = max_f64(enter, min_f64(a / d, b / d).next_down());
                    exit = min_f64(exit, max_f64(a / d, b / d).next_up());
                    if enter > exit {
                        continue 'lane;
                    }
                }
            }
            let index = (child & CHILD_INDEX_MASK) as usize;
            if child & IS_LEAF_BIT != 0 {
                visit(leaves[index].leaf_id);
            } else {
                self.visit_nodes(nodes, leaves, index, visit);
            }
        }
    }
}
/// Two-sided ray test bounded by both ray.max_t and max_t. Ties use the packed ID.
pub fn raycast_heightfield_3d(
    hf: &HeightField3d,
    tf: Transform3,
    ray: Ray3d,
    max_t: f32,
) -> Option<ShapeRayHit3d> {
    raycast_heightfield_3d_with_options(hf, tf, ray, max_t, RayCastOptions3d::default())
}
/// Raycast against a heightfield honoring `options.back_face_mode`.
pub fn raycast_heightfield_3d_with_options(
    hf: &HeightField3d,
    tf: Transform3,
    ray: Ray3d,
    max_t: f32,
    options: RayCastOptions3d,
) -> Option<ShapeRayHit3d> {
    raycast_grid_3d(Grid::Heights(hf), tf, ray, max_t, options.back_face_mode)
}
/// Two-sided raycast against exposed faces. Equal times prefer the lowest packed ID.
pub fn raycast_voxels_3d(
    grid: &crate::VoxelGrid3d,
    tf: Transform3,
    ray: Ray3d,
    max_t: f32,
) -> Option<ShapeRayHit3d> {
    raycast_voxels_3d_with_options(grid, tf, ray, max_t, RayCastOptions3d::default())
}
/// Raycast against exposed voxel faces honoring `options.back_face_mode`.
pub fn raycast_voxels_3d_with_options(
    grid: &crate::VoxelGrid3d,
    tf: Transform3,
    ray: Ray3d,
    max_t: f32,
    options: RayCastOptions3d,
) -> Option<ShapeRayHit3d> {
    raycast_grid_3d(Grid::Voxels(grid), tf, ray, max_t, options.back_face_mode)
}
fn raycast_grid_3d(
    grid: Grid<'_>,
    tf: Transform3,
    ray: Ray3d,
    max_t: f32,
    back_face_mode: BackFaceMode,
) -> Option<ShapeRayHit3d> {
    if !valid_tf(tf)
        || !ray.origin.is_finite()
        || !ray.dir.is_finite()
        || !ray.max_t.is_finite()
        || !max_t.is_finite()
    {
        return None;
    }
    let max_t = min_f32(ray.max_t, max_t);
    let limit = max_t as f64 + (max_t as f64 - max_t.next_down() as f64) * 0.5;
    let mut best: Option<(f64, u32, Vec3, bool)> = None;
    visit_ray(
        RaySurface::Grid(grid),
        tf,
        wide(ray.origin),
        ray.dir,
        limit,
        back_face_mode,
        |t, n, id, back| {
            if best.is_none_or(|(old, i, _, _)| (t, id) < (old, i)) {
                best = Some((t, id, n, back));
            }
        },
    );
    let (time, id, n, back_face) = best?;

    Some(ShapeRayHit3d {
        t: min_f32(time as f32, max_t) + 0.,
        normal: n,
        point: narrow(wide(ray.origin) + (wide(ray.dir) * time)),
        subshape_id: id,
        triangle_index: Some(id),
        back_face,
    })
}
/// Replaces output with per-triangle patches in packed ID order. Normals follow the
/// manifold convention from the convex query towards the terrain.
pub fn collide_shape_heightfield_3d(
    a: &Shape3d,
    ta: Transform3,
    hf: &HeightField3d,
    tb: Transform3,
    margin: f32,
    mode: SimdMode,
    out: &mut Vec<(u32, Manifold3d)>,
) {
    collide_shape_grid_3d(Grid::Heights(hf), a, ta, tb, margin, mode, out)
}
/// Replaces output with per-triangle convex contact patches in packed voxel ID order.
pub fn collide_shape_voxels_3d(
    a: &Shape3d,
    ta: Transform3,
    grid: &crate::VoxelGrid3d,
    tb: Transform3,
    margin: f32,
    mode: SimdMode,
    out: &mut Vec<(u32, Manifold3d)>,
) {
    collide_shape_grid_3d(Grid::Voxels(grid), a, ta, tb, margin, mode, out)
}
fn collide_shape_grid_3d(
    grid: Grid<'_>,
    a: &Shape3d,
    ta: Transform3,
    tb: Transform3,
    margin: f32,
    mode: SimdMode,
    out: &mut Vec<(u32, Manifold3d)>,
) {
    out.clear();
    if !valid_tf(ta)
        || !valid_tf(tb)
        || !margin.is_finite()
        || margin < 0.
        || a.validate().is_err()
        || a.is_concave()
    {
        return;
    }
    let origin = ta.p;
    let (ta, tb) = relative_pair(ta, tb);
    let b = a.compute_aabb(Transform3 {
        p: local(tb, ta.p),
        q: tb.q.conjugate() * ta.q,
    });
    let pad = Vec3::splat(margin);
    let bounds = Aabb3::new(b.min - pad, b.max + pad);
    let back_face_mode = match grid {
        Grid::Heights(h) => h.back_face_mode(),
        Grid::Voxels(v) => v.back_face_mode(),
    };
    let patch = |f: SurfaceTriangle| {
        let m = triangle_patch_with_options(
            a.baked(),
            ta,
            f,
            tb,
            margin,
            mode,
            back_face_mode,
            None,
            0.0,
            None,
        );
        if m.point_count > 0 {
            out.push((f.id, m.translated(origin)))
        }
    };
    match grid {
        Grid::Heights(h) => h.visit(bounds, mode, patch),
        Grid::Voxels(v) => v.visit(bounds, mode, patch),
    }
    out.sort_unstable_by_key(|p| p.0);
}

/// Visit each intersected mesh or grid primitive without narrowing the ray origin or time.
pub fn visit_surface_ray_3d(
    shape: &Shape3d,
    tf: Transform3,
    origin: DVec3,
    dir: Vec3,
    limit: f64,
    mut emit: impl FnMut(f64, Vec3, u32),
) {
    visit_surface_ray_3d_with_mode(
        shape,
        tf,
        origin,
        dir,
        limit,
        BackFaceMode::CollideWithBackFaces,
        |t, n, id, _| emit(t, n, id),
    );
}
/// Visit each intersected mesh or grid primitive honoring `back_face_mode` and reporting `back_face`.
pub fn visit_surface_ray_3d_with_mode(
    shape: &Shape3d,
    tf: Transform3,
    origin: DVec3,
    dir: Vec3,
    limit: f64,
    back_face_mode: BackFaceMode,
    emit: impl FnMut(f64, Vec3, u32, bool),
) {
    match shape.baked() {
        Shape3d::TriMesh(m) => visit_ray(
            RaySurface::Mesh(m),
            tf,
            origin,
            dir,
            limit,
            back_face_mode,
            emit,
        ),
        Shape3d::HeightField(h) => visit_ray(
            RaySurface::Grid(Grid::Heights(h)),
            tf,
            origin,
            dir,
            limit,
            back_face_mode,
            emit,
        ),
        Shape3d::Voxels(v) => visit_ray(
            RaySurface::Grid(Grid::Voxels(v)),
            tf,
            origin,
            dir,
            limit,
            back_face_mode,
            emit,
        ),
        _ => {}
    }
}
enum RaySurface<'a> {
    Mesh(&'a crate::TriMesh3d),
    Grid(Grid<'a>),
}
fn visit_ray(
    surface: RaySurface<'_>,
    tf: Transform3,
    o: DVec3,
    d: Vec3,
    limit: f64,
    back_face_mode: BackFaceMode,
    mut emit: impl FnMut(f64, Vec3, u32, bool),
) {
    if !valid_tf(tf) || !o.is_finite() || !d.is_finite() || !limit.is_finite() || limit < 0. {
        return;
    }
    let inv = tf.q.conjugate();
    let origin = rotate(inv, o - wide(tf.p));
    let dir = rotate(inv, wide(d));
    let mag = [dir.x.abs(), dir.y.abs(), dir.z.abs()];
    let axis = if mag[0] >= mag[1] && mag[0] >= mag[2] {
        0
    } else if mag[1] >= mag[2] {
        1
    } else {
        2
    };
    let scale = mag[axis];
    if scale == 0. {
        return;
    }
    let local = TerrainRay {
        origin,
        dir,
        axis,
        limit,
    };
    let mut report = |time, normal, id| {
        let back = wide(normal).dot(dir) > 0.;
        if back && back_face_mode == BackFaceMode::IgnoreBackFaces {
            return;
        }
        let n = if back { -normal } else { normal };
        emit(time, unit_or(tf.q.rotate(n), Vec3::Y), id, back);
    };
    let traversal = || TerrainRay {
        dir: (dir * (1. / scale)),
        limit: (limit * scale).next_up(),
        ..local
    };
    match surface {
        RaySurface::Mesh(m) => {
            let mut test = |id: u32| {
                let i = id as usize;
                if let Some(time) = local.triangle(m.triangle(i)) {
                    report(time, m.normals()[i], m.originals[i]);
                }
            };
            if let Some(bounds) = local.axial_bounds() {
                m.bvh()
                    .query_aabb_with(bounds, CollisionFilter::ALL, SimdMode::Auto, test);
            } else {
                traversal().visit_nodes(m.bvh().nodes(), m.bvh().leaves(), 0, &mut test);
            }
        }
        RaySurface::Grid(grid) => {
            let mut test = |vertices, normal, id| {
                if let Some(time) = local.triangle(vertices) {
                    report(time, normal, id);
                }
            };
            match grid {
                Grid::Heights(h) => {
                    traversal().visit_nodes(h.blocks.nodes(), h.blocks.leaves(), 0, &mut |id| {
                        h.visit_block(id, |f| test(f.vertices, f.normal, f.id))
                    })
                }
                Grid::Voxels(v) => {
                    traversal().visit_nodes(v.blocks().nodes(), v.blocks().leaves(), 0, &mut |id| {
                        v.visit_block(id, None, |f| test(f.vertices, f.normal, f.id))
                    })
                }
            }
        }
    }
}

#[cfg(test)]
mod hot_update_tests {
    use super::*;
    use crate::{Shape3d, project_point_3d, raycast_heightfield_3d};
    use alloc::vec;

    #[test]
    fn heightfield_hot_update_refits_locally_without_sah_rebuild() {
        let rows = 17u32;
        let cols = 17u32;
        let heights = vec![0.0_f32; (rows * cols) as usize];
        let mut hf =
            HeightField3d::try_new(rows, cols, Vec3::splat(1.0), heights.clone(), None, None)
                .unwrap();
        assert_eq!(hf.blocks.rebuild_count(), 1);
        assert_eq!(hf.blocks.refit_count(), 0);

        // Unchanged sample edit is a pure no-op (no refit, empty dirty AABB).
        let noop = hf.try_modify_samples(4, 4, 2, 2, &[0.0; 4]).unwrap();
        assert!(!noop.intersects(noop));
        assert_eq!(hf.blocks.rebuild_count(), 1);
        assert_eq!(hf.blocks.refit_count(), 0);

        // Mutate a 2x2 local window: must refit BVH4 locally without rebuilding SAH.
        let dirty = hf
            .try_modify_samples(6, 6, 2, 2, &[3.5, 4.0, 2.5, 3.0])
            .unwrap();
        assert!(dirty.intersects(dirty));
        assert_eq!(hf.blocks.rebuild_count(), 1);
        assert!(hf.blocks.refit_count() >= 1);

        // Compare raycast & point projection against a freshly constructed HeightField3d.
        let mut expected_heights = heights;
        let patch = [3.5_f32, 4.0, 2.5, 3.0];
        for rz in 0..2usize {
            for cx in 0..2usize {
                expected_heights[(6 + rz) * cols as usize + (6 + cx)] = patch[rz * 2 + cx];
            }
        }
        let fresh =
            HeightField3d::try_new(rows, cols, Vec3::splat(1.0), expected_heights, None, None)
                .unwrap();
        assert_eq!(hf.bounds, fresh.bounds);

        let ray = Ray3d {
            origin: Vec3::new(6.5, 10.0, 6.5),
            dir: -Vec3::Y,
            max_t: 20.0,
        };
        let hit_refit = raycast_heightfield_3d(&hf, Transform3::IDENTITY, ray, 20.0).unwrap();
        let hit_fresh = raycast_heightfield_3d(&fresh, Transform3::IDENTITY, ray, 20.0).unwrap();
        assert_eq!(hit_refit.t, hit_fresh.t);
        assert_eq!(hit_refit.normal, hit_fresh.normal);

        let shape_refit = Shape3d::HeightField(alloc::sync::Arc::new(hf));
        let shape_fresh = Shape3d::HeightField(alloc::sync::Arc::new(fresh));
        let p_refit = project_point_3d(
            &shape_refit,
            Transform3::IDENTITY,
            Vec3::new(6.5, 8.0, 6.5),
            SimdMode::Auto,
        );
        let p_fresh = project_point_3d(
            &shape_fresh,
            Transform3::IDENTITY,
            Vec3::new(6.5, 8.0, 6.5),
            SimdMode::Auto,
        );
        assert_eq!(p_refit.point, p_fresh.point);
        assert_eq!(p_refit.distance, p_fresh.distance);
    }

    #[test]
    fn heightfield_hot_update_atomic_on_non_finite() {
        let mut hf =
            HeightField3d::try_new(5, 5, Vec3::new(1.0, 10.0, 1.0), vec![1.0; 25], None, None)
                .unwrap();
        let before_heights = hf.heights.clone();
        let before_bounds = hf.bounds;
        assert_eq!(
            hf.try_modify_samples(1, 1, 2, 2, &[2.0, f32::NAN, 3.0, 4.0]),
            Err(PhysicsError::NonFinite)
        );
        assert_eq!(hf.heights, before_heights);
        assert_eq!(hf.bounds, before_bounds);
        // Overflow in scaled bounds must also fail atomically without mutating prior samples.
        assert_eq!(
            hf.try_modify_samples(1, 1, 2, 2, &[2.0, 3.0, 4.0, 1.0e38]),
            Err(PhysicsError::NonFinite)
        );
        assert_eq!(hf.heights, before_heights);
        assert_eq!(hf.bounds, before_bounds);
    }
}
