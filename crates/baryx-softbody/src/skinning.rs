//! Per-vertex weight maps, proxy-to-render cloth skinning, and multilayer priority self-collision.

use crate::{Result, SoftBodyAsset3d, SoftBodyController3d, finite, require, state::is_bit_set};
use alloc::{vec, vec::Vec};
use baryx_3d::{DVec3, Vec3, WorldPos3};
use baryx_foundation::{
    hash::CanonicalHasher,
    math::{clamp_f64, flush_subnormal_f32, max_f32, min_f32, sqrt_f32, sqrt_f64},
};

/// Optional per-vertex simulation attribute arrays attached to [`SoftBodyAsset3d`].
#[derive(Clone, Debug, PartialEq)]
pub struct VertexWeightMap3d {
    /// Per-vertex aerodynamic drag multiplier (`>= 0.0`, default `1.0`).
    pub drag: Vec<f32>,
    /// Per-vertex aerodynamic lift multiplier (`>= 0.0`, default `1.0`).
    pub lift: Vec<f32>,
    /// Per-vertex velocity damping multiplier (`>= 0.0`, default `1.0`).
    pub damping: Vec<f32>,
    /// Per-vertex gravity multiplier (default `1.0`).
    pub gravity_scale: Vec<f32>,
    /// Per-vertex soft attraction stiffness toward live skinned target pose (`0.0..=1.0`, default `0.0`).
    pub anim_drive_stiffness: Vec<f32>,
    /// Per-vertex velocity damping toward skinned target velocity (`0.0..=1.0`, default `0.0`).
    pub anim_drive_damping: Vec<f32>,
    /// Per-vertex local-space inertial influence (`0.0..=1.0`, default `1.0`, matching Jolt
    /// `HairSettings::mWorldTransformInfluence`).
    pub world_transform_influence: Vec<f32>,
    /// Per-vertex local proxy collider group mask (default `u32::MAX`).
    pub collider_mask: Vec<u32>,
    /// Per-vertex cloth layer index for multilayer priority self-collision (`0` = innermost,
    /// higher values = outer layers pushed strictly outward along inner surface normals).
    pub cloth_layer: Vec<u8>,
}

impl VertexWeightMap3d {
    /// Creates a weight map with neutral defaults for `particle_count` vertices.
    pub fn uniform(particle_count: usize) -> Self {
        Self {
            drag: vec![1.0; particle_count],
            lift: vec![1.0; particle_count],
            damping: vec![1.0; particle_count],
            gravity_scale: vec![1.0; particle_count],
            anim_drive_stiffness: vec![0.0; particle_count],
            anim_drive_damping: vec![0.0; particle_count],
            world_transform_influence: vec![1.0; particle_count],
            collider_mask: vec![u32::MAX; particle_count],
            cloth_layer: vec![0; particle_count],
        }
    }

    /// Returns true if more than one distinct cloth layer is present.
    pub(crate) fn has_multilayer(&self) -> bool {
        let Some(&first) = self.cloth_layer.first() else {
            return false;
        };
        self.cloth_layer.iter().any(|&l| l != first)
    }

    pub(crate) fn validate(&self, n: usize) -> Result {
        require(
            self.drag.len() == n
                && self.lift.len() == n
                && self.damping.len() == n
                && self.gravity_scale.len() == n
                && self.anim_drive_stiffness.len() == n
                && self.anim_drive_damping.len() == n
                && self.world_transform_influence.len() == n
                && self.collider_mask.len() == n
                && self.cloth_layer.len() == n,
        )?;
        for i in 0..n {
            finite(
                self.drag[i].is_finite()
                    && self.lift[i].is_finite()
                    && self.damping[i].is_finite()
                    && self.gravity_scale[i].is_finite()
                    && self.anim_drive_stiffness[i].is_finite()
                    && self.anim_drive_damping[i].is_finite()
                    && self.world_transform_influence[i].is_finite(),
            )?;
            require(
                self.drag[i] >= 0.0
                    && self.lift[i] >= 0.0
                    && self.damping[i] >= 0.0
                    && (0.0..=1.0).contains(&self.anim_drive_stiffness[i])
                    && (0.0..=1.0).contains(&self.anim_drive_damping[i])
                    && (0.0..=1.0).contains(&self.world_transform_influence[i]),
            )?;
        }
        Ok(())
    }

    pub(crate) fn hash(&self, h: &mut CanonicalHasher) -> Result {
        h.push_u64(self.drag.len() as u64);
        for i in 0..self.drag.len() {
            h.push_f32(self.drag[i])?;
            h.push_f32(self.lift[i])?;
            h.push_f32(self.damping[i])?;
            h.push_f32(self.gravity_scale[i])?;
            h.push_f32(self.anim_drive_stiffness[i])?;
            h.push_f32(self.anim_drive_damping[i])?;
            h.push_f32(self.world_transform_influence[i])?;
            h.push_u32(self.collider_mask[i]);
            h.push_u32(u32::from(self.cloth_layer[i]));
        }
        Ok(())
    }
}

/// Binding of a single high-resolution render mesh vertex onto a simulated cloth triangle.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ClothRenderBinding3d {
    /// Index into [`SoftBodyAsset3d::faces`].
    pub face_index: u32,
    /// Barycentric weights `[u, v, w]` corresponding to the triangle's three vertices.
    pub barycentric: [f32; 3],
    /// Signed offset along the triangle's unit outward normal in metres.
    pub normal_offset: f32,
}

/// Precomputed barycentric + normal-offset skinning mapping a high-resolution render mesh onto
/// a low-resolution simulated cloth proxy mesh with zero per-frame heap allocations.
#[derive(Clone, Debug, PartialEq)]
pub struct ClothProxySkinning3d {
    /// Per-render-vertex triangle bindings.
    pub bindings: Vec<ClothRenderBinding3d>,
}

impl ClothProxySkinning3d {
    /// Binds each vertex in `render_rest_positions` to the closest rest-pose triangle in
    /// `asset.faces()`, recording affine in-plane barycentric weights (preserving exact rest
    /// reconstruction for boundary overhang vertices) and signed normal offset.
    pub fn bind(asset: &SoftBodyAsset3d, render_rest_positions: &[Vec3]) -> Result<Self> {
        require(!asset.faces.is_empty())?;
        let mut bindings = Vec::with_capacity(render_rest_positions.len());
        for &rp in render_rest_positions {
            finite(rp.is_finite())?;
            let rp64 = DVec3::from(rp);
            let mut best_d2 = f64::INFINITY;
            let mut best_fi = 0usize;
            let mut best_clamped = [1.0_f32, 0.0, 0.0];
            for (fi, &[i0, i1, i2]) in asset.faces.iter().enumerate() {
                let a = asset.rest[i0];
                let b = asset.rest[i1];
                let c = asset.rest[i2];
                let (bary, closest) = closest_barycentric(rp, a, b, c);
                let delta = rp64 - DVec3::from(closest);
                let d2 = (delta.x * delta.x + delta.y * delta.y) + delta.z * delta.z;
                if d2 < best_d2 {
                    best_d2 = d2;
                    best_fi = fi;
                    best_clamped = bary;
                }
            }
            let [i0, i1, i2] = asset.faces[best_fi];
            let a = DVec3::from(asset.rest[i0]);
            let b = DVec3::from(asset.rest[i1]);
            let c = DVec3::from(asset.rest[i2]);
            let e1 = b - a;
            let e2 = c - a;
            let n_raw = DVec3::new(
                e1.y * e2.z - e1.z * e2.y,
                e1.z * e2.x - e1.x * e2.z,
                e1.x * e2.y - e1.y * e2.x,
            );
            let n_len_sq = (n_raw.x * n_raw.x + n_raw.y * n_raw.y) + n_raw.z * n_raw.z;
            let (barycentric, normal_offset) = if n_len_sq > 1e-24 {
                let inv_n = 1.0 / sqrt_f64(n_len_sq);
                let n = DVec3::new(n_raw.x * inv_n, n_raw.y * inv_n, n_raw.z * inv_n);
                let ap = rp64 - a;
                let offset = (ap.x * n.x + ap.y * n.y) + ap.z * n.z;
                let r = DVec3::new(
                    ap.x - n.x * offset,
                    ap.y - n.y * offset,
                    ap.z - n.z * offset,
                );
                let d00 = (e1.x * e1.x + e1.y * e1.y) + e1.z * e1.z;
                let d01 = (e1.x * e2.x + e1.y * e2.y) + e1.z * e2.z;
                let d11 = (e2.x * e2.x + e2.y * e2.y) + e2.z * e2.z;
                let d20 = (r.x * e1.x + r.y * e1.y) + r.z * e1.z;
                let d21 = (r.x * e2.x + r.y * e2.y) + r.z * e2.z;
                let denom = d00 * d11 - d01 * d01;
                if denom > 1e-24 {
                    let inv_den = 1.0 / denom;
                    let v = (d11 * d20 - d01 * d21) * inv_den;
                    let w = (d00 * d21 - d01 * d20) * inv_den;
                    let u = 1.0 - v - w;
                    let bu = flush_subnormal_f32(u as f32);
                    let bv = flush_subnormal_f32(v as f32);
                    let bw = flush_subnormal_f32(w as f32);
                    let off = flush_subnormal_f32(offset as f32);
                    if bu.is_finite() && bv.is_finite() && bw.is_finite() && off.is_finite() {
                        ([bu, bv, bw], off)
                    } else {
                        (best_clamped, 0.0)
                    }
                } else {
                    (best_clamped, flush_subnormal_f32(offset as f32))
                }
            } else {
                (best_clamped, 0.0)
            };
            bindings.push(ClothRenderBinding3d {
                face_index: best_fi as u32,
                barycentric,
                normal_offset,
            });
        }
        Ok(Self { bindings })
    }

    /// Number of bound render mesh vertices.
    pub fn render_vertex_count(&self) -> usize {
        self.bindings.len()
    }

    /// Evaluates deformed world-space render vertex positions into `out` with zero allocations.
    pub fn evaluate_render_positions<P: WorldPos3 + 'static>(
        &self,
        controller: &SoftBodyController3d<P>,
        out: &mut [P],
    ) -> Result<usize> {
        controller.evaluate_render_positions(self, out)
    }
}

/// Closest point and barycentric coordinates `[u, v, w]` on triangle `(a, b, c)`.
#[inline]
pub(crate) fn closest_barycentric(p: Vec3, a: Vec3, b: Vec3, c: Vec3) -> ([f32; 3], Vec3) {
    let ab = b - a;
    let ac = c - a;
    let ap = p - a;
    let d1 = ab.dot(ap);
    let d2 = ac.dot(ap);
    if d1 <= 0.0 && d2 <= 0.0 {
        return ([1.0, 0.0, 0.0], a);
    }
    let bp = p - b;
    let d3 = ab.dot(bp);
    let d4 = ac.dot(bp);
    if d3 >= 0.0 && d4 <= d3 {
        return ([0.0, 1.0, 0.0], b);
    }
    let vc = d1 * d4 - d3 * d2;
    if vc <= 0.0 && d1 >= 0.0 && d3 <= 0.0 {
        let v = d1 / (d1 - d3);
        return ([1.0 - v, v, 0.0], a + ab * v);
    }
    let cp = p - c;
    let d5 = ab.dot(cp);
    let d6 = ac.dot(cp);
    if d6 >= 0.0 && d5 <= d6 {
        return ([0.0, 0.0, 1.0], c);
    }
    let vb = d5 * d2 - d1 * d6;
    if vb <= 0.0 && d2 >= 0.0 && d6 <= 0.0 {
        let w = d2 / (d2 - d6);
        return ([1.0 - w, 0.0, w], a + ac * w);
    }
    let va = d3 * d6 - d5 * d4;
    if va <= 0.0 && (d4 - d3) >= 0.0 && (d5 - d6) >= 0.0 {
        let w = (d4 - d3) / ((d4 - d3) + (d5 - d6));
        return ([0.0, 1.0 - w, w], b + (c - b) * w);
    }
    let sum = va + vb + vc;
    if sum > 1e-20 {
        let inv = 1.0 / sum;
        let v = vb * inv;
        let w = vc * inv;
        let u = 1.0 - v - w;
        ([u, v, w], a * u + b * v + c * w)
    } else {
        ([1.0 / 3.0; 3], (a + b + c) * (1.0 / 3.0))
    }
}

const CELL_BIAS: i64 = 1 << 20;
const CELL_LO: i64 = -CELL_BIAS;
const CELL_HI: i64 = CELL_BIAS - 1;
const EMPTY_CELL_KEY: u64 = u64::MAX;

#[inline(always)]
fn hash_cell_key(k: u64) -> usize {
    let x = k ^ (k >> 33);
    let x = x.wrapping_mul(0xFF51_AFD7_ED55_8CCD);
    (x ^ (x >> 33)) as usize
}

/// Preallocated zero-allocation spatial cell index over sorted vertex IDs.
///
/// Uses a direct-indexed 3D counting-sort grid when the occupied cell bounding box fits inside
/// the preallocated table (O(N + V) build, single-load O(1) lookup, zero hashing), and falls
/// back transparently to an open-addressed hash table on sparse or extreme coordinate ranges.
/// Both paths guarantee bit-identical ascending vertex order per cell.
pub(crate) struct SpatialHashGrid {
    verts: Vec<u32>,
    cells: Vec<(u64, u32)>,
    table_keys: Vec<u64>,
    table_spans: Vec<(u32, u32)>,
    touched: Vec<u32>,
    pub min_cx: i64,
    pub max_cx: i64,
    pub min_cy: i64,
    pub max_cy: i64,
    pub min_cz: i64,
    pub max_cz: i64,
    dense: bool,
    dense_len: usize,
    dense_sy: usize,
    dense_sz: usize,
}

impl SpatialHashGrid {
    pub fn empty() -> Self {
        Self {
            verts: Vec::new(),
            cells: Vec::new(),
            table_keys: Vec::new(),
            table_spans: Vec::new(),
            touched: Vec::new(),
            min_cx: 0,
            max_cx: -1,
            min_cy: 0,
            max_cy: -1,
            min_cz: 0,
            max_cz: -1,
            dense: false,
            dense_len: 0,
            dense_sy: 0,
            dense_sz: 0,
        }
    }

    pub fn try_new(max_n: usize) -> Result<Self> {
        if max_n == 0 {
            return Ok(Self::empty());
        }
        let mut verts = Vec::new();
        verts
            .try_reserve_exact(max_n)
            .map_err(|_| baryx_3d::PhysicsError::CapacityExceeded)?;
        let mut cells = Vec::new();
        cells
            .try_reserve_exact(max_n)
            .map_err(|_| baryx_3d::PhysicsError::CapacityExceeded)?;
        let mut touched = Vec::new();
        touched
            .try_reserve_exact(max_n)
            .map_err(|_| baryx_3d::PhysicsError::CapacityExceeded)?;
        let table_len = max_n
            .checked_mul(4)
            .and_then(usize::checked_next_power_of_two)
            .ok_or(baryx_3d::PhysicsError::CapacityExceeded)?
            .max(64);
        let mut table_keys = Vec::new();
        table_keys
            .try_reserve_exact(table_len)
            .map_err(|_| baryx_3d::PhysicsError::CapacityExceeded)?;
        table_keys.resize(table_len, EMPTY_CELL_KEY);
        let mut table_spans = Vec::new();
        table_spans
            .try_reserve_exact(table_len)
            .map_err(|_| baryx_3d::PhysicsError::CapacityExceeded)?;
        table_spans.resize(table_len, (0, 0));
        Ok(Self {
            verts,
            cells,
            table_keys,
            table_spans,
            touched,
            min_cx: 0,
            max_cx: -1,
            min_cy: 0,
            max_cy: -1,
            min_cz: 0,
            max_cz: -1,
            dense: false,
            dense_len: 0,
            dense_sy: 0,
            dense_sz: 0,
        })
    }

    pub fn build(&mut self, positions: &[Vec3], inv_cell: f32) {
        if !self.dense {
            for &slot in &self.touched {
                self.table_keys[slot as usize] = EMPTY_CELL_KEY;
            }
            self.touched.clear();
        }
        self.cells.clear();
        self.verts.clear();
        if positions.is_empty() || self.table_keys.is_empty() {
            self.dense = false;
            self.dense_len = 0;
            self.min_cx = 0;
            self.max_cx = -1;
            self.min_cy = 0;
            self.max_cy = -1;
            self.min_cz = 0;
            self.max_cz = -1;
            return;
        }
        let mut min_cx = CELL_HI;
        let mut max_cx = CELL_LO;
        let mut min_cy = CELL_HI;
        let mut max_cy = CELL_LO;
        let mut min_cz = CELL_HI;
        let mut max_cz = CELL_LO;
        for (i, &p) in positions.iter().enumerate() {
            let cx = floor_cell_clamped(p.x * inv_cell);
            let cy = floor_cell_clamped(p.y * inv_cell);
            let cz = floor_cell_clamped(p.z * inv_cell);
            if cx < min_cx {
                min_cx = cx;
            }
            if cx > max_cx {
                max_cx = cx;
            }
            if cy < min_cy {
                min_cy = cy;
            }
            if cy > max_cy {
                max_cy = cy;
            }
            if cz < min_cz {
                min_cz = cz;
            }
            if cz > max_cz {
                max_cz = cz;
            }
            self.cells.push((cell_key_clamped(cx, cy, cz), i as u32));
        }
        self.min_cx = min_cx;
        self.max_cx = max_cx;
        self.min_cy = min_cy;
        self.max_cy = max_cy;
        self.min_cz = min_cz;
        self.max_cz = max_cz;

        let dx = (max_cx - min_cx + 1) as u128;
        let dy = (max_cy - min_cy + 1) as u128;
        let dz = (max_cz - min_cz + 1) as u128;
        let vol = dx.saturating_mul(dy).saturating_mul(dz);
        if vol <= self.table_spans.len() as u128 {
            let dense_len = vol as usize;
            let sz = dz as usize;
            let sy = (dy as usize) * sz;
            self.dense = true;
            self.dense_len = dense_len;
            self.dense_sy = sy;
            self.dense_sz = sz;
            self.table_spans[..dense_len].fill((0, 0));

            let min_ux = (min_cx + CELL_BIAS) as u64;
            let min_uy = (min_cy + CELL_BIAS) as u64;
            let min_uz = (min_cz + CELL_BIAS) as u64;
            for entry in &mut self.cells {
                let key = entry.0;
                let ox = ((key >> 42) - min_ux) as usize;
                let oy = (((key >> 21) & 0x1F_FFFF) - min_uy) as usize;
                let oz = ((key & 0x1F_FFFF) - min_uz) as usize;
                let flat = ox * sy + oy * sz + oz;
                entry.0 = flat as u64;
                self.table_spans[flat].1 += 1;
            }
            let mut running = 0u32;
            for span in &mut self.table_spans[..dense_len] {
                let count = span.1;
                span.0 = running;
                span.1 = running;
                running += count;
            }
            self.verts.resize(self.cells.len(), 0);
            for &(flat, v) in &self.cells {
                let span = &mut self.table_spans[flat as usize];
                self.verts[span.1 as usize] = v;
                span.1 += 1;
            }
            return;
        }

        self.dense = false;
        self.dense_len = 0;
        self.cells.sort_unstable();
        self.verts.extend(self.cells.iter().map(|&(_, v)| v));

        debug_assert!(self.cells.len() < self.table_keys.len());
        let mask = self.table_keys.len() - 1;
        let len = self.cells.len();
        let mut start = 0usize;
        while start < len {
            let key = self.cells[start].0;
            let mut end = start + 1;
            while end < len && self.cells[end].0 == key {
                end += 1;
            }
            let mut slot = hash_cell_key(key) & mask;
            while self.table_keys[slot] != EMPTY_CELL_KEY {
                slot = (slot + 1) & mask;
            }
            self.table_keys[slot] = key;
            self.table_spans[slot] = (start as u32, end as u32);
            self.touched.push(slot as u32);
            start = end;
        }
    }

    #[inline(always)]
    pub fn visit_box(&self, lo: [i64; 3], hi: [i64; 3], mut f: impl FnMut(usize)) {
        if self.dense {
            let x0 = (lo[0] - self.min_cx) as usize;
            let x1 = (hi[0] - self.min_cx) as usize;
            let y0 = (lo[1] - self.min_cy) as usize;
            let y1 = (hi[1] - self.min_cy) as usize;
            let z0 = (lo[2] - self.min_cz) as usize;
            let z1 = (hi[2] - self.min_cz) as usize;
            let sy = self.dense_sy;
            let sz = self.dense_sz;
            for ox in x0..=x1 {
                let bx = ox * sy;
                for oy in y0..=y1 {
                    let row = bx + oy * sz;
                    for &(start, end) in &self.table_spans[row + z0..=row + z1] {
                        if start < end {
                            for &v in &self.verts[start as usize..end as usize] {
                                f(v as usize);
                            }
                        }
                    }
                }
            }
        } else {
            self.visit_box_hashed(lo, hi, f);
        }
    }

    #[cold]
    #[inline(never)]
    fn visit_box_hashed(&self, lo: [i64; 3], hi: [i64; 3], mut f: impl FnMut(usize)) {
        let mask = self.table_keys.len() - 1;
        for cx in lo[0]..=hi[0] {
            for cy in lo[1]..=hi[1] {
                for cz in lo[2]..=hi[2] {
                    let key = cell_key_clamped(cx, cy, cz);
                    let mut slot = hash_cell_key(key) & mask;
                    loop {
                        let k = self.table_keys[slot];
                        if k == key {
                            let (start, end) = self.table_spans[slot];
                            for &v in &self.verts[start as usize..end as usize] {
                                f(v as usize);
                            }
                            break;
                        }
                        if k == EMPTY_CELL_KEY {
                            break;
                        }
                        slot = (slot + 1) & mask;
                    }
                }
            }
        }
    }
}

#[inline]
pub(crate) fn floor_cell_clamped(v: f32) -> i64 {
    let x = clamp_f64(f64::from(v), CELL_LO as f64, CELL_HI as f64);
    let i = x as i64;
    if x < i as f64 { i - 1 } else { i }
}

#[inline]
pub(crate) fn cell_key_clamped(cx: i64, cy: i64, cz: i64) -> u64 {
    let ux = ((cx.clamp(CELL_LO, CELL_HI) + CELL_BIAS) as u64) & 0x1F_FFFF;
    let uy = ((cy.clamp(CELL_LO, CELL_HI) + CELL_BIAS) as u64) & 0x1F_FFFF;
    let uz = ((cz.clamp(CELL_LO, CELL_HI) + CELL_BIAS) as u64) & 0x1F_FFFF;
    (ux << 42) | (uy << 21) | uz
}

/// Checks whether particles `i` and `j` should be excluded from self-collision because they are
/// currently topologically adjacent (static or dynamic edges/faces) or split siblings sharing the
/// same original base vertex.
#[allow(clippy::too_many_arguments)]
#[inline]
pub(crate) fn are_self_collision_excluded(
    asset: &SoftBodyAsset3d,
    i: usize,
    j: usize,
    base_n: usize,
    split_dirty: bool,
    split_parent: &[u32],
    dyn_edges: &[[u32; 2]],
    active_edges: usize,
    base_edges: usize,
    torn_edges: &[u32],
    dyn_extra_torn_edges: &[u32],
    dyn_faces: &[[u32; 3]],
    torn_faces: &[u32],
    torn: bool,
) -> bool {
    if !split_dirty {
        return i < base_n
            && j < base_n
            && asset.are_adjacent(i, j)
            && (!torn || asset.still_adjacent(i, j, torn_edges, torn_faces));
    }
    let bi = if i < base_n {
        i
    } else {
        split_parent[i - base_n] as usize
    };
    let bj = if j < base_n {
        j
    } else {
        split_parent[j - base_n] as usize
    };
    // Fresh and existing split siblings share the same original vertex and never blast apart.
    if bi == bj {
        return true;
    }
    // Dynamic splits never connect vertices whose original base vertices were non-adjacent.
    if !asset.are_adjacent(bi, bj) {
        return false;
    }
    let i32_v = i as u32;
    let j32_v = j as u32;
    for &ei in asset.vert_edges.row(bi) {
        let edge = ei as usize;
        if !is_bit_set(torn_edges, edge) {
            let [a, b] = dyn_edges[edge];
            if (a == i32_v && b == j32_v) || (a == j32_v && b == i32_v) {
                return true;
            }
        }
    }
    for (edge, &[a, b]) in dyn_edges
        .iter()
        .enumerate()
        .take(active_edges)
        .skip(base_edges)
    {
        if !is_bit_set(dyn_extra_torn_edges, edge - base_edges)
            && ((a == i32_v && b == j32_v) || (a == j32_v && b == i32_v))
        {
            return true;
        }
    }
    for &fi in asset.vert_faces.row(bi) {
        let face = fi as usize;
        if !is_bit_set(torn_faces, face) {
            let tri = dyn_faces[face];
            if tri.contains(&i32_v) && tri.contains(&j32_v) {
                return true;
            }
        }
    }
    false
}

#[allow(clippy::too_many_arguments)]
#[cold]
#[inline(never)]
fn resolve_vertex_tri_narrow(
    asset: &SoftBodyAsset3d,
    x: &mut [Vec3],
    w: &[f32],
    radii: &[f32],
    vertex_normals: &[Vec3],
    base_n: usize,
    split_dirty: bool,
    split_parent: &[u32],
    dyn_edges: &[[u32; 2]],
    active_edges: usize,
    base_edges: usize,
    torn_edges: &[u32],
    dyn_extra_torn_edges: &[u32],
    faces: &[[u32; 3]],
    torn_faces: &[u32],
    torn: bool,
    v: usize,
    lv: u8,
    a: usize,
    b: usize,
    c: usize,
    n_tri: Vec3,
    tri_min_l: u8,
    tri_max_l: u8,
) -> bool {
    if lv >= tri_min_l
        && lv <= tri_max_l
        && (are_self_collision_excluded(
            asset,
            v,
            a,
            base_n,
            split_dirty,
            split_parent,
            dyn_edges,
            active_edges,
            base_edges,
            torn_edges,
            dyn_extra_torn_edges,
            faces,
            torn_faces,
            torn,
        ) || are_self_collision_excluded(
            asset,
            v,
            b,
            base_n,
            split_dirty,
            split_parent,
            dyn_edges,
            active_edges,
            base_edges,
            torn_edges,
            dyn_extra_torn_edges,
            faces,
            torn_faces,
            torn,
        ) || are_self_collision_excluded(
            asset,
            v,
            c,
            base_n,
            split_dirty,
            split_parent,
            dyn_edges,
            active_edges,
            base_edges,
            torn_edges,
            dyn_extra_torn_edges,
            faces,
            torn_faces,
            torn,
        ))
    {
        return false;
    }

    let pv = x[v];
    let (bary, closest) = closest_barycentric(pv, x[a], x[b], x[c]);
    let thickness = radii[v] + (radii[a] * bary[0] + radii[b] * bary[1] + radii[c] * bary[2]);
    let delta = pv - closest;
    let mut tri_modified = false;

    if lv > tri_max_l {
        // Outer cloth vertex vs inner lining triangle: strictly enforce
        // positive outward normal clearance (+n_tri)!
        let sd = delta.dot(n_tri);
        let tan_sq = (delta - n_tri * sd).length_squared();
        let back_recovery = 4.0 * thickness;
        if tan_sq <= thickness * thickness
            && sd < thickness
            && sd > -back_recovery
            && (sd >= -thickness
                || vertex_normals[v] == Vec3::ZERO
                || vertex_normals[v].dot(n_tri) > 0.0)
        {
            let push = thickness - sd;
            let w_v = w[v];
            let w_t =
                (bary[0] * bary[0] * w[a] + bary[1] * bary[1] * w[b] + bary[2] * bary[2] * w[c])
                    * 0.25;
            let w_sum = w_v + w_t;
            if w_sum > 1e-20 {
                let scale = push / w_sum;
                if w_v > 0.0 {
                    x[v] = (x[v] + n_tri * (scale * w_v)).flush_subnormal();
                }
                if w_t > 0.0 {
                    let ts = scale * 0.25;
                    if w[a] > 0.0 {
                        x[a] = (x[a] - n_tri * (ts * bary[0] * w[a])).flush_subnormal();
                    }
                    if w[b] > 0.0 {
                        x[b] = (x[b] - n_tri * (ts * bary[1] * w[b])).flush_subnormal();
                    }
                    if w[c] > 0.0 {
                        x[c] = (x[c] - n_tri * (ts * bary[2] * w[c])).flush_subnormal();
                    }
                    tri_modified = true;
                }
            }
        }
    } else if lv < tri_min_l {
        // Symmetric inner lining vertex vs outer cloth triangle: enforce inner vertex
        // stays on the `-n_tri` side of the outer surface, preferring pushing the outer
        // triangle outward along `+n_tri`!
        let sd = delta.dot(n_tri);
        let tan_sq = (delta - n_tri * sd).length_squared();
        let back_recovery = 4.0 * thickness;
        if tan_sq <= thickness * thickness
            && sd > -thickness
            && sd < back_recovery
            && (sd <= thickness
                || vertex_normals[v] == Vec3::ZERO
                || vertex_normals[v].dot(n_tri) > 0.0)
        {
            let push = sd + thickness;
            let w_out =
                bary[0] * bary[0] * w[a] + bary[1] * bary[1] * w[b] + bary[2] * bary[2] * w[c];
            let w_in = w[v] * 0.25;
            let w_sum = w_out + w_in;
            if w_sum > 1e-20 {
                let scale = push / w_sum;
                if w_out > 0.0 {
                    if w[a] > 0.0 {
                        x[a] = (x[a] + n_tri * (scale * bary[0] * w[a])).flush_subnormal();
                    }
                    if w[b] > 0.0 {
                        x[b] = (x[b] + n_tri * (scale * bary[1] * w[b])).flush_subnormal();
                    }
                    if w[c] > 0.0 {
                        x[c] = (x[c] + n_tri * (scale * bary[2] * w[c])).flush_subnormal();
                    }
                    tri_modified = true;
                }
                if w_in > 0.0 {
                    x[v] = (x[v] - n_tri * (scale * 0.25 * w[v])).flush_subnormal();
                }
            }
        }
    } else {
        let d2 = delta.length_squared();
        if d2 < thickness * thickness {
            let dist = sqrt_f32(d2);
            let n_sep = if dist > 1e-12 {
                delta * (1.0 / dist)
            } else {
                n_tri
            };
            let push = thickness - dist;
            let w_v = w[v];
            let w_t =
                bary[0] * bary[0] * w[a] + bary[1] * bary[1] * w[b] + bary[2] * bary[2] * w[c];
            let w_sum = w_v + w_t;
            if w_sum > 1e-20 {
                let scale = push / w_sum;
                if w_v > 0.0 {
                    x[v] = (x[v] + n_sep * (scale * w_v)).flush_subnormal();
                }
                if w[a] > 0.0 {
                    x[a] = (x[a] - n_sep * (scale * bary[0] * w[a])).flush_subnormal();
                    tri_modified = true;
                }
                if w[b] > 0.0 {
                    x[b] = (x[b] - n_sep * (scale * bary[1] * w[b])).flush_subnormal();
                    tri_modified = true;
                }
                if w[c] > 0.0 {
                    x[c] = (x[c] - n_sep * (scale * bary[2] * w[c])).flush_subnormal();
                    tri_modified = true;
                }
            }
        }
    }
    tri_modified
}

/// Multilayer cloth priority self-collision (vertex-vertex + vertex-triangle surface separation).
///
/// When two colliding particles or a particle and a triangle belong to different `cloth_layer`
/// values, the higher (outer) layer is pushed strictly outward along the inner layer's surface
/// normal, preventing outer pleated skirts or capes from ever slipping behind inner linings.
#[allow(clippy::too_many_arguments)]
pub(crate) fn multilayer_self_collision(
    asset: &SoftBodyAsset3d,
    x: &mut [Vec3],
    w: &[f32],
    radii: &[f32],
    active_n: usize,
    split_dirty: bool,
    dyn_edges: &[[u32; 2]],
    active_edges: usize,
    base_edges: usize,
    faces: &[[u32; 3]],
    torn_edges: &[u32],
    dyn_extra_torn_edges: &[u32],
    torn_faces: &[u32],
    split_parent: &[u32],
    grid: &mut SpatialHashGrid,
    vertex_normals: &mut [Vec3],
    tree: &mut SurfaceTree,
) {
    if active_n < 2 || asset.max_radius <= 0.0 {
        return;
    }
    let base_n = asset.particle_count();
    let layers_slice = asset
        .weight_map
        .as_ref()
        .map(|wm| wm.cloth_layer.as_slice());
    let layer_of = |v: usize| -> u8 {
        match layers_slice {
            None => 0,
            Some(layers) => {
                if !split_dirty || v < base_n {
                    layers[v]
                } else {
                    layers[split_parent.get(v - base_n).copied().unwrap_or(0) as usize]
                }
            }
        }
    };
    let has_multilayer = asset
        .weight_map
        .as_ref()
        .is_some_and(VertexWeightMap3d::has_multilayer);

    // 1. Compute smoothed outward vertex normals from non-torn triangles (0 allocs).
    for n in &mut vertex_normals[..active_n] {
        *n = Vec3::ZERO;
    }
    for (fi, &tri) in faces.iter().enumerate() {
        if is_bit_set(torn_faces, fi) {
            continue;
        }
        let [a, b, c] = tri.map(|v| v as usize);
        let n_tri = (x[b] - x[a]).cross(x[c] - x[a]).normalize_or_zero();
        vertex_normals[a] += n_tri;
        vertex_normals[b] += n_tri;
        vertex_normals[c] += n_tri;
    }
    for n in &mut vertex_normals[..active_n] {
        *n = n.normalize_or_zero();
    }

    // 2. Spatial-hash vertex-vertex separation with layer priority (O(1) cell lookup).
    // Size the grid cell to cover the full cross-layer back_limit search radius when multilayer is active.
    let torn = torn_edges.iter().chain(torn_faces).any(|&word| word != 0);
    let max_d = 2.0 * asset.max_radius;
    let vv_cell_size = if has_multilayer {
        let max_back = max_f32(3.0 * max_d, 0.06);
        max_f32(sqrt_f32(max_d * max_d + max_back * max_back), 1e-4)
    } else {
        max_f32(max_d, 1e-4)
    };
    let inv_cell = 1.0 / vv_cell_size;
    grid.build(&x[..active_n], inv_cell);

    for i in 0..active_n {
        let pi = x[i];
        let wi = w[i];
        let ri = radii[i];
        let cx = floor_cell_clamped(pi.x * inv_cell);
        let cy = floor_cell_clamped(pi.y * inv_cell);
        let cz = floor_cell_clamped(pi.z * inv_cell);
        let li = layer_of(i);
        let x_lo = (cx - 1).max(grid.min_cx);
        let x_hi = (cx + 1).min(grid.max_cx);
        let y_lo = (cy - 1).max(grid.min_cy);
        let y_hi = (cy + 1).min(grid.max_cy);
        let z_lo = (cz - 1).max(grid.min_cz);
        let z_hi = (cz + 1).min(grid.max_cz);
        if x_lo > x_hi || y_lo > y_hi || z_lo > z_hi {
            continue;
        }
        grid.visit_box([x_lo, y_lo, z_lo], [x_hi, y_hi, z_hi], |j| {
            if j <= i {
                return;
            }
            let sum = wi + w[j];
            if sum <= 0.0 {
                return;
            }
            let lj = layer_of(j);
            let d = ri + radii[j];
            let r = x[j] - x[i];
            let dist_sq = r.length_squared();
            if li != lj {
                // Cross-layer: check proximity including slight inversion behind inner surface.
                // Necessary condition: tan_sq < d^2 && |sd| < 3d => dist_sq < 10 * d^2.
                if dist_sq >= 10.1 * d * d {
                    return;
                }
                let (inner, outer) = if li < lj { (i, j) } else { (j, i) };
                let n_in = vertex_normals[inner];
                if n_in != Vec3::ZERO {
                    let rel = x[outer] - x[inner];
                    let sd = rel.dot(n_in);
                    let tan_sq = (rel - n_in * sd).length_squared();
                    let back_limit = 3.0 * d;
                    if tan_sq < d * d
                        && sd < d
                        && sd > -back_limit
                        && (sd >= -d
                            || vertex_normals[outer] == Vec3::ZERO
                            || vertex_normals[outer].dot(n_in) > 0.0)
                    {
                        let push = d - sd;
                        // Prefer moving outer layer outward while respecting pins.
                        let w_out = w[outer];
                        let w_in = w[inner] * 0.25;
                        let w_sum = w_out + w_in;
                        if w_sum > 0.0 {
                            let corr = n_in * (push / w_sum);
                            x[outer] = (x[outer] + corr * w_out).flush_subnormal();
                            x[inner] = (x[inner] - corr * w_in).flush_subnormal();
                        }
                    }
                    return;
                }
                if dist_sq < d * d {
                    let len = sqrt_f32(dist_sq);
                    let n_dir = if len > 1e-20 {
                        r * (1.0 / len)
                    } else {
                        Vec3::X
                    };
                    let corr = n_dir * ((d - len) / sum);
                    x[i] = (x[i] - corr * wi).flush_subnormal();
                    x[j] = (x[j] + corr * w[j]).flush_subnormal();
                }
                return;
            }
            if dist_sq >= d * d {
                return;
            }
            if are_self_collision_excluded(
                asset,
                i,
                j,
                base_n,
                split_dirty,
                split_parent,
                dyn_edges,
                active_edges,
                base_edges,
                torn_edges,
                dyn_extra_torn_edges,
                faces,
                torn_faces,
                torn,
            ) {
                return;
            }
            let len = sqrt_f32(dist_sq);
            let n_dir = if len > 1e-20 {
                r * (1.0 / len)
            } else {
                Vec3::X
            };
            let corr = n_dir * ((d - len) / sum);
            x[i] = (x[i] - corr * wi).flush_subnormal();
            x[j] = (x[j] + corr * w[j]).flush_subnormal();
        });
    }

    // 3. Vertex-vs-Triangle surface separation with strict bidirectional layer-priority outward recovery.
    if faces.is_empty() {
        return;
    }
    let max_back_rec = max_f32(4.0 * max_d, 0.08);
    let tri_cell_size = max_f32(max_d + max_back_rec, 0.08);
    let inv_tri_cell = 1.0 / tri_cell_size;
    grid.build(&x[..active_n], inv_tri_cell);

    // Build lazily, only for meshes that overflow the fine grid.
    let mut built = false;

    for (fi, &tri) in faces.iter().enumerate() {
        if is_bit_set(torn_faces, fi) {
            continue;
        }
        let [a, b, c] = tri.map(|v| v as usize);
        let pa = x[a];
        let pb = x[b];
        let pc = x[c];
        let n_raw = (pb - pa).cross(pc - pa);
        let area2 = n_raw.length();
        if area2 < 1e-10 {
            continue;
        }
        let n_tri = n_raw * (1.0 / area2);
        let la = layer_of(a);
        let lb = layer_of(b);
        let lc = layer_of(c);
        let tri_min_l = la.min(lb).min(lc);
        let tri_max_l = la.max(lb).max(lc);
        let tri_r = max_f32(radii[a], max_f32(radii[b], radii[c]));
        let max_thick = tri_r + asset.max_radius;
        let max_reach = if has_multilayer {
            4.2 * max_thick + 1e-5
        } else {
            max_thick + 1e-5
        };
        let back_pad = max_f32(4.0 * max_thick, 0.08);
        let pad = Vec3::splat(max_thick + back_pad);
        let mut tri_min = pa.min(pb).min(pc);
        let mut tri_max = pa.max(pb).max(pc);
        let mut box_min = tri_min - Vec3::splat(max_reach);
        let mut box_max = tri_max + Vec3::splat(max_reach);
        let d_plane = pa.dot(n_tri);
        let mut plane_min = d_plane;
        let mut plane_max = d_plane;
        let lo = tri_min - pad;
        let hi = tri_max + pad;

        let cx0 = floor_cell_clamped(lo.x * inv_tri_cell);
        let cy0 = floor_cell_clamped(lo.y * inv_tri_cell);
        let cz0 = floor_cell_clamped(lo.z * inv_tri_cell);
        let cx1 = floor_cell_clamped(hi.x * inv_tri_cell);
        let cy1 = floor_cell_clamped(hi.y * inv_tri_cell);
        let cz1 = floor_cell_clamped(hi.z * inv_tri_cell);

        let sx = (cx1 - cx0 + 1).max(0);
        let sy_span = (cy1 - cy0 + 1).max(0);
        let sz_span = (cz1 - cz0 + 1).max(0);
        let use_grid = sx <= 8
            && sy_span <= 8
            && sz_span <= 8
            && sx.saturating_mul(sy_span).saturating_mul(sz_span) <= 216;

        macro_rules! check_vertex {
            ($v:expr) => {{
                let v = $v;
                if v != a && v != b && v != c {
                    let pv = x[v];
                    if pv.x >= box_min.x
                        && pv.x <= box_max.x
                        && pv.y >= box_min.y
                        && pv.y <= box_max.y
                        && pv.z >= box_min.z
                        && pv.z <= box_max.z
                    {
                        let lv = layer_of(v);
                        let max_thick_v = radii[v] + tri_r;
                        let pv_n = pv.dot(n_tri);
                        let pass = if lv > tri_max_l {
                            pv_n - plane_max <= max_thick_v + 1e-4
                                && pv_n - plane_min >= -4.0 * max_thick_v - 1e-4
                        } else if lv < tri_min_l {
                            pv_n - plane_min >= -max_thick_v - 1e-4
                                && pv_n - plane_max <= 4.0 * max_thick_v + 1e-4
                        } else {
                            let reach = max_thick_v + 1e-5;
                            pv.x >= tri_min.x - reach
                                && pv.x <= tri_max.x + reach
                                && pv.y >= tri_min.y - reach
                                && pv.y <= tri_max.y + reach
                                && pv.z >= tri_min.z - reach
                                && pv.z <= tri_max.z + reach
                                && pv_n - plane_max <= max_thick_v + 1e-4
                                && pv_n - plane_min >= -max_thick_v - 1e-4
                        };
                        if pass {
                            let tri_modified = resolve_vertex_tri_narrow(
                                asset,
                                x,
                                w,
                                radii,
                                vertex_normals,
                                base_n,
                                split_dirty,
                                split_parent,
                                dyn_edges,
                                active_edges,
                                base_edges,
                                torn_edges,
                                dyn_extra_torn_edges,
                                faces,
                                torn_faces,
                                torn,
                                v,
                                lv,
                                a,
                                b,
                                c,
                                n_tri,
                                tri_min_l,
                                tri_max_l,
                            );
                            if built && pv != x[v] {
                                tree.expand(v, x[v]);
                            }
                            if tri_modified {
                                if built {
                                    for i in [a, b, c] {
                                        tree.expand(i, x[i]);
                                    }
                                }
                                let pa = x[a];
                                let pb = x[b];
                                let pc = x[c];
                                tri_min = pa.min(pb).min(pc);
                                tri_max = pa.max(pb).max(pc);
                                box_min = tri_min - Vec3::splat(max_reach);
                                box_max = tri_max + Vec3::splat(max_reach);
                                let da = pa.dot(n_tri);
                                let db = pb.dot(n_tri);
                                let dc = pc.dot(n_tri);
                                plane_min = min_f32(min_f32(da, db), dc);
                                plane_max = max_f32(max_f32(da, db), dc);
                            }
                        }
                    }
                }
            }};
        }

        if use_grid {
            let qx0 = cx0.max(grid.min_cx);
            let qx1 = cx1.min(grid.max_cx);
            let qy0 = cy0.max(grid.min_cy);
            let qy1 = cy1.min(grid.max_cy);
            let qz0 = cz0.max(grid.min_cz);
            let qz1 = cz1.min(grid.max_cz);
            if qx0 > qx1 || qy0 > qy1 || qz0 > qz1 {
                continue;
            }
            grid.visit_box([qx0, qy0, qz0], [qx1, qy1, qz1], |v| {
                check_vertex!(v);
            });
        } else {
            if !built {
                tree.refit(&x[..active_n]);
                built = true;
            }
            // Re-test against the current triangle box after every leaf. Corrections
            // can move both the triangle and a vertex used by a later face.
            let mut node = Some(0);
            while let Some(i) = node {
                if tree.overlaps(i, box_min, box_max) {
                    if i < tree.first_leaf {
                        node = Some(4 * i + 1);
                        continue;
                    }
                    let start = (i - tree.first_leaf) * LEAF_SIZE;
                    for v in start..(start + LEAF_SIZE).min(active_n) {
                        check_vertex!(v);
                    }
                }
                node = SurfaceTree::next_sibling(i);
            }
        }
    }
}

// Complete BVH4 over consecutive vertex IDs. Left-to-right depth-first traversal
// is the canonical brute-force order, without sorting or a candidate limit.
const LEAF_SIZE: usize = 16;
pub(crate) struct SurfaceTree {
    bounds: Vec<(Vec3, Vec3)>,
    first_leaf: usize,
}
impl SurfaceTree {
    pub fn new(n: usize) -> Self {
        let mut leaves = usize::from(n > 0);
        while leaves * LEAF_SIZE < n {
            leaves *= 4;
        }
        let first_leaf = leaves.saturating_sub(1) / 3;
        Self {
            bounds: vec![(Vec3::ZERO, Vec3::ZERO); first_leaf + leaves],
            first_leaf,
        }
    }
    fn refit(&mut self, x: &[Vec3]) {
        self.bounds
            .fill((Vec3::splat(f32::MAX), Vec3::splat(f32::MIN)));
        for (b, chunk) in self.bounds[self.first_leaf..]
            .iter_mut()
            .zip(x.chunks(LEAF_SIZE))
        {
            for &p in chunk {
                b.0 = b.0.min(p);
                b.1 = b.1.max(p);
            }
        }
        for i in (0..self.first_leaf).rev() {
            for j in 4 * i + 1..=4 * i + 4 {
                self.bounds[i].0 = self.bounds[i].0.min(self.bounds[j].0);
                self.bounds[i].1 = self.bounds[i].1.max(self.bounds[j].1);
            }
        }
    }
    fn expand(&mut self, v: usize, p: Vec3) {
        let mut i = self.first_leaf + v / LEAF_SIZE;
        loop {
            let b = &mut self.bounds[i];
            b.0 = b.0.min(p);
            b.1 = b.1.max(p);
            if i == 0 {
                break;
            }
            i = (i - 1) / 4;
        }
    }
    fn overlaps(&self, i: usize, lo: Vec3, hi: Vec3) -> bool {
        let (a, b) = self.bounds[i];
        a.x <= hi.x && a.y <= hi.y && a.z <= hi.z && b.x >= lo.x && b.y >= lo.y && b.z >= lo.z
    }
    fn next_sibling(mut i: usize) -> Option<usize> {
        while i != 0 && i.is_multiple_of(4) {
            i = (i - 1) / 4;
        }
        (i != 0).then_some(i + 1)
    }
}
