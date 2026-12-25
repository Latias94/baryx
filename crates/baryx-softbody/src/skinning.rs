//! Per-vertex weight maps, proxy-to-render cloth skinning, and multilayer priority self-collision.

use crate::{Result, SoftBodyAsset3d, SoftBodyController3d, finite, require, state::is_bit_set};
use alloc::{vec, vec::Vec};
use baryx_3d::{Vec3, WorldPos3};
use baryx_foundation::{
    hash::CanonicalHasher,
    math::{clamp_f32, flush_subnormal_f32, max_f32, min_f32, sqrt_f32},
};

/// Optional per-vertex simulation attribute arrays attached to [`SoftBodyAsset3d`].
///
/// Leaving this unset preserves v0.3 asset fingerprints and behavior bit-identically.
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
    /// `asset.faces()`, recording exact barycentric weights and signed normal offset.
    pub fn bind(asset: &SoftBodyAsset3d, render_rest_positions: &[Vec3]) -> Result<Self> {
        require(!asset.faces.is_empty())?;
        let mut bindings = Vec::with_capacity(render_rest_positions.len());
        for &rp in render_rest_positions {
            finite(rp.is_finite())?;
            let mut best_d2 = f32::INFINITY;
            let mut best = ClothRenderBinding3d {
                face_index: 0,
                barycentric: [1.0, 0.0, 0.0],
                normal_offset: 0.0,
            };
            for (fi, &[i0, i1, i2]) in asset.faces.iter().enumerate() {
                let a = asset.rest[i0];
                let b = asset.rest[i1];
                let c = asset.rest[i2];
                let (bary, closest) = closest_barycentric(rp, a, b, c);
                let delta = rp - closest;
                let d2 = delta.length_squared();
                if d2 < best_d2 {
                    best_d2 = d2;
                    let n = (b - a).cross(c - a).normalize_or_zero();
                    let offset = if n != Vec3::ZERO { delta.dot(n) } else { 0.0 };
                    best = ClothRenderBinding3d {
                        face_index: fi as u32,
                        barycentric: bary,
                        normal_offset: flush_subnormal_f32(offset),
                    };
                }
            }
            bindings.push(best);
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

#[inline]
fn floor_cell(v: f32) -> i32 {
    let i = v as i32;
    if v < i as f32 { i - 1 } else { i }
}

#[inline]
fn cell_key(cx: i32, cy: i32, cz: i32) -> u64 {
    const BIAS: i32 = 1 << 20;
    const LO: i32 = -BIAS;
    const HI: i32 = BIAS - 1;
    let ux = ((cx.clamp(LO, HI) + BIAS) as u64) & 0x1F_FFFF;
    let uy = ((cy.clamp(LO, HI) + BIAS) as u64) & 0x1F_FFFF;
    let uz = ((cz.clamp(LO, HI) + BIAS) as u64) & 0x1F_FFFF;
    (ux << 42) | (uy << 21) | uz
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
    faces: &[[u32; 3]],
    torn_edges: &[u32],
    torn_faces: &[u32],
    split_parent: &[u32],
    cells: &mut Vec<(u64, u32)>,
    vertex_normals: &mut [Vec3],
) {
    if active_n < 2 || asset.max_radius <= 0.0 {
        return;
    }
    let base_n = asset.particle_count();
    let base_idx = |v: usize| -> usize {
        if v < base_n {
            v
        } else {
            split_parent.get(v - base_n).copied().unwrap_or(0) as usize
        }
    };
    let layer_of = |v: usize| -> u8 {
        asset
            .weight_map
            .as_ref()
            .map_or(0, |wm| wm.cloth_layer[base_idx(v)])
    };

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

    // 2. Spatial-hash vertex-vertex separation with layer priority.
    let torn = torn_edges.iter().chain(torn_faces).any(|&word| word != 0);
    let cell_size = max_f32(2.0 * asset.max_radius, 1e-4);
    let inv_cell = 1.0 / cell_size;

    cells.clear();
    for (i, &p) in x[..active_n].iter().enumerate() {
        cells.push((
            cell_key(
                floor_cell(p.x * inv_cell),
                floor_cell(p.y * inv_cell),
                floor_cell(p.z * inv_cell),
            ),
            i as u32,
        ));
    }
    cells.sort_unstable();

    for i in 0..active_n {
        let pi = x[i];
        let cx = floor_cell(pi.x * inv_cell);
        let cy = floor_cell(pi.y * inv_cell);
        let cz = floor_cell(pi.z * inv_cell);
        let li = layer_of(i);
        for dx in -1..=1 {
            for dy in -1..=1 {
                for dz in -1..=1 {
                    let key = cell_key(cx + dx, cy + dy, cz + dz);
                    let mut idx = cells.partition_point(|&(k, _)| k < key);
                    while idx < cells.len() && cells[idx].0 == key {
                        let j = cells[idx].1 as usize;
                        idx += 1;
                        if j <= i {
                            continue;
                        }
                        let lj = layer_of(j);
                        if li == lj
                            && i < base_n
                            && j < base_n
                            && asset.are_adjacent(i, j)
                            && (!torn || asset.still_adjacent(i, j, torn_edges, torn_faces))
                        {
                            continue;
                        }
                        let sum = w[i] + w[j];
                        if sum <= 0.0 {
                            continue;
                        }
                        let d = radii[i] + radii[j];
                        let r = x[j] - x[i];
                        let dist_sq = r.length_squared();
                        if li != lj {
                            // Cross-layer: check proximity including slight inversion behind inner surface.
                            let (inner, outer) = if li < lj { (i, j) } else { (j, i) };
                            let n_in = vertex_normals[inner];
                            if n_in != Vec3::ZERO {
                                let rel = x[outer] - x[inner];
                                let sd = rel.dot(n_in);
                                let tan_sq = (rel - n_in * sd).length_squared();
                                let back_limit = max_f32(3.0 * d, 0.06);
                                if tan_sq < d * d && sd < d && sd > -back_limit {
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
                                continue;
                            }
                        }
                        if dist_sq < d * d {
                            let len = sqrt_f32(dist_sq);
                            let n_dir = if len > 1e-20 {
                                r * (1.0 / len)
                            } else {
                                Vec3::X
                            };
                            let corr = n_dir * ((d - len) / sum);
                            x[i] = (x[i] - corr * w[i]).flush_subnormal();
                            x[j] = (x[j] + corr * w[j]).flush_subnormal();
                        }
                    }
                }
            }
        }
    }

    // 3. Vertex-vs-Triangle surface separation with strict layer-priority outward recovery.
    if faces.is_empty() {
        return;
    }
    let tri_cell_size = max_f32(4.0 * asset.max_radius, 0.04);
    let inv_tri_cell = 1.0 / tri_cell_size;
    cells.clear();
    for (i, &p) in x[..active_n].iter().enumerate() {
        cells.push((
            cell_key(
                floor_cell(p.x * inv_tri_cell),
                floor_cell(p.y * inv_tri_cell),
                floor_cell(p.z * inv_tri_cell),
            ),
            i as u32,
        ));
    }
    cells.sort_unstable();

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
        let tri_layer = layer_of(a).min(layer_of(b)).min(layer_of(c));
        let tri_r = max_f32(radii[a], max_f32(radii[b], radii[c]));
        let pad = Vec3::splat(max_f32(tri_r + asset.max_radius, 0.05));
        let lo = pa.min(pb).min(pc) - pad;
        let hi = pa.max(pb).max(pc) + pad;

        let cx0 = floor_cell(lo.x * inv_tri_cell);
        let cy0 = floor_cell(lo.y * inv_tri_cell);
        let cz0 = floor_cell(lo.z * inv_tri_cell);
        let cx1 = floor_cell(hi.x * inv_tri_cell);
        let cy1 = floor_cell(hi.y * inv_tri_cell);
        let cz1 = floor_cell(hi.z * inv_tri_cell);
        // Bound cell traversal per triangle so degenerate stretched faces stay O(1).
        if (cx1 - cx0) > 6 || (cy1 - cy0) > 6 || (cz1 - cz0) > 6 {
            continue;
        }

        for cx in cx0..=cx1 {
            for cy in cy0..=cy1 {
                for cz in cz0..=cz1 {
                    let key = cell_key(cx, cy, cz);
                    let mut idx = cells.partition_point(|&(k, _)| k < key);
                    while idx < cells.len() && cells[idx].0 == key {
                        let v = cells[idx].1 as usize;
                        idx += 1;
                        if v == a || v == b || v == c {
                            continue;
                        }
                        let lv = layer_of(v);
                        if lv == tri_layer
                            && v < base_n
                            && (a < base_n && asset.are_adjacent(v, a)
                                || b < base_n && asset.are_adjacent(v, b)
                                || c < base_n && asset.are_adjacent(v, c))
                        {
                            continue;
                        }
                        let pv = x[v];
                        let (bary, closest) = closest_barycentric(pv, x[a], x[b], x[c]);
                        let thickness = radii[v]
                            + (radii[a] * bary[0] + radii[b] * bary[1] + radii[c] * bary[2]);
                        let delta = pv - closest;

                        if lv > tri_layer {
                            // Outer cloth vertex vs inner lining triangle: strictly enforce
                            // positive outward normal clearance (+n_tri)!
                            let sd = delta.dot(n_tri);
                            let tan_sq = (delta - n_tri * sd).length_squared();
                            let back_recovery = max_f32(4.0 * thickness, 0.08);
                            if tan_sq <= thickness * thickness
                                && sd < thickness
                                && sd > -back_recovery
                            {
                                let push = thickness - sd;
                                let w_v = w[v];
                                let w_t = (bary[0] * bary[0] * w[a]
                                    + bary[1] * bary[1] * w[b]
                                    + bary[2] * bary[2] * w[c])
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
                                            x[a] = (x[a] - n_tri * (ts * bary[0] * w[a]))
                                                .flush_subnormal();
                                        }
                                        if w[b] > 0.0 {
                                            x[b] = (x[b] - n_tri * (ts * bary[1] * w[b]))
                                                .flush_subnormal();
                                        }
                                        if w[c] > 0.0 {
                                            x[c] = (x[c] - n_tri * (ts * bary[2] * w[c]))
                                                .flush_subnormal();
                                        }
                                    }
                                }
                            }
                        } else if lv == tri_layer {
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
                                let w_t = bary[0] * bary[0] * w[a]
                                    + bary[1] * bary[1] * w[b]
                                    + bary[2] * bary[2] * w[c];
                                let w_sum = w_v + w_t;
                                if w_sum > 1e-20 {
                                    let scale = push / w_sum;
                                    if w_v > 0.0 {
                                        x[v] = (x[v] + n_sep * (scale * w_v)).flush_subnormal();
                                    }
                                    if w[a] > 0.0 {
                                        x[a] = (x[a] - n_sep * (scale * bary[0] * w[a]))
                                            .flush_subnormal();
                                    }
                                    if w[b] > 0.0 {
                                        x[b] = (x[b] - n_sep * (scale * bary[1] * w[b]))
                                            .flush_subnormal();
                                    }
                                    if w[c] > 0.0 {
                                        x[c] = (x[c] - n_sep * (scale * bary[2] * w[c]))
                                            .flush_subnormal();
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
    }
}

/// Evaluates `min_f32` helper for cloth layer clearance clamping when needed.
#[allow(dead_code)]
#[inline]
pub(crate) fn clamp_unit(v: f32) -> f32 {
    min_f32(1.0, max_f32(0.0, clamp_f32(v, 0.0, 1.0)))
}
