use super::*;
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
    /// Builds an editable grid. Hole bits are least significant first, one per row-major cell.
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
                // Partition on the grid axes only. Edits can change every height
                // without degrading the spatial order used by preflight.
                let mut a = self.vertex(x, z);
                let mut b = self.vertex((x + BLOCK).min(w), (z + BLOCK).min(h));
                a.y = 0.;
                b.y = 0.;
                leaves.push(Bvh4Leaf3d {
                    bounds: Aabb3::new(a.min(b), a.max(b)),
                    leaf_id: id,
                    tie_key: id as u64,
                    filter: CollisionFilter::ALL,
                });
            }
        }
        self.blocks = TerrainBvh4::try_build_sah(leaves)?;
        self.refit_tiles(0, w, 0, h);
        #[cfg(test)]
        self.blocks.reset_refits();
        for z in 0..h {
            for x in 0..w {
                self.recompute_cell_angles(x, z);
            }
        }
        Ok(self)
    }

    fn refit_tiles(&mut self, x0: u32, x1: u32, z0: u32, z1: u32) {
        let stride = (self.cols - 1).div_ceil(BLOCK);
        for z in (z0..z1).step_by(BLOCK as usize) {
            for x in (x0..x1).step_by(BLOCK as usize) {
                let mut b = Aabb3::EMPTY;
                for j in z..=(z + BLOCK).min(self.rows - 1) {
                    for i in x..=(x + BLOCK).min(self.cols - 1) {
                        let p = self.vertex(i, j);
                        b = b.union(Aabb3::new(p, p));
                    }
                }
                self.blocks
                    .refit(((z / BLOCK) * stride + x / BLOCK) as usize, b);
            }
        }
    }
    // Include samples belonging only to holes in the public grid bounds.
    // Reuse the exact subtree extrema outside the edited XZ rectangle.
    fn preview_heights(
        &self,
        node: usize,
        region: Aabb3,
        height: &impl Fn(u32, u32) -> f32,
    ) -> Aabb3 {
        let n = &self.blocks.nodes()[node];
        let mut bounds = Aabb3::EMPTY;
        for (l, child) in n.child_id.into_iter().enumerate() {
            if child == EMPTY_SLOT {
                continue;
            }
            let b = crate::picking::lane(n, l);
            let idx = (child & CHILD_INDEX_MASK) as usize;
            if !region.intersects(b) {
                bounds = bounds.union(b);
            } else if child & IS_LEAF_BIT == 0 {
                bounds = bounds.union(self.preview_heights(idx, region, height));
            } else {
                let id = self.blocks.leaves()[idx].leaf_id;
                let x = id % (self.cols - 1);
                let z = id / (self.cols - 1);
                for j in z..=(z + BLOCK).min(self.rows - 1) {
                    for i in x..=(x + BLOCK).min(self.cols - 1) {
                        let mut p = self.vertex(i, j);
                        p.y = flush_subnormal_f32(height(i, j) * self.scale.y);
                        bounds = bounds.union(Aabb3::new(p, p));
                    }
                }
            }
        }
        bounds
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

        let proposed_height = |x: u32, z: u32| -> f32 {
            if z >= start_row && z < end_row && x >= start_col && x < end_col {
                let idx = (z - start_row) as usize * cols as usize + (x - start_col) as usize;
                flush_subnormal_f32(heights[idx])
            } else {
                self.heights[z as usize * self.cols as usize + x as usize]
            }
        };
        let a = self.vertex(start_col, start_row);
        let b = self.vertex(end_col - 1, end_row - 1);
        let mut region = Aabb3::new(a.min(b), a.max(b));
        region.min.y = self.bounds.min.y;
        region.max.y = self.bounds.max.y;
        let new_bounds = self.preview_heights(0, region, &proposed_height);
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

        let bx_lo = (start_col.saturating_sub(1) / BLOCK) * BLOCK;
        let bx_hi = end_col.min(w);
        let bz_lo = (start_row.saturating_sub(1) / BLOCK) * BLOCK;
        let bz_hi = end_row.min(h_cells);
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

        self.refit_tiles(bx_lo, bx_hi, bz_lo, bz_hi);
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
    /// Returns `true` if any occupied terrain block overlaps the closed local query box.
    pub fn overlaps_local_aabb(&self, b: Aabb3, mode: SimdMode) -> bool {
        b.intersects(self.bounds) && !self.blocks.query_aabb_while(b, mode, |_| false)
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
        assert_eq!(hf.blocks.leaves().len(), 16);
        assert_eq!(hf.blocks.refit_count(), 0);

        // Unchanged sample edit is a pure no-op (no refit, empty dirty AABB).
        let noop = hf.try_modify_samples(4, 4, 2, 2, &[0.0; 4]).unwrap();
        assert!(!noop.intersects(noop));
        assert_eq!(hf.blocks.leaves().len(), 16);
        assert_eq!(hf.blocks.refit_count(), 0);

        // Mutate a 2x2 local window: must refit BVH4 locally without rebuilding SAH.
        let dirty = hf
            .try_modify_samples(6, 6, 2, 2, &[3.5, 4.0, 2.5, 3.0])
            .unwrap();
        assert!(dirty.intersects(dirty));
        assert_eq!(hf.blocks.leaves().len(), 16);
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

    #[test]
    fn seam_edits_shrink_extrema_and_preserve_hole_bounds() {
        let mut grid = HeightField3d::try_new(
            33,
            33,
            Vec3::splat(1.),
            vec![0.; 33 * 33],
            Some(vec![255; 128]),
            None,
        )
        .unwrap();
        let nodes = grid.blocks.nodes().as_ptr();
        for h in [7., -5., 0.] {
            let before = grid.blocks.refit_count();
            let (_, expected) = grid
                .preflight_modify_samples(16, 16, 1, 1, &[h])
                .unwrap()
                .unwrap();
            grid.try_modify_samples(16, 16, 1, 1, &[h]).unwrap();
            assert_eq!(grid.blocks.refit_count() - before, 4);
            assert_eq!(nodes, grid.blocks.nodes().as_ptr());
            assert_eq!(grid.local_aabb(), expected);
            assert_eq!(expected.min.y, min_f32(h, 0.));
            assert_eq!(expected.max.y, max_f32(h, 0.));
            assert!(grid.triangle(16, 16, 0).is_none());
        }
    }
}
