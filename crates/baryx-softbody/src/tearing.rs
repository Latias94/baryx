//! True preallocated vertex-split tearing, edge/bend plasticity, and distance LOD blend.

use crate::{
    Result, SoftBodyAsset3d, finite, require,
    state::{Frame, Pin, is_bit_set, mark_edge_torn, set_bit},
};
use alloc::{vec, vec::Vec};
use baryx_3d::Vec3;
use baryx_foundation::{
    hash::CanonicalHasher,
    math::{abs_f32, clamp_f32, flush_subnormal_f32, max_f32, min_f32},
};
use core::f32::consts::{PI, TAU};

/// Strategy used when an edge exceeds `max_edge_strain` or is severed via `tear_edge`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum TearMode {
    /// Original v0.3 bitset tearing: removes the edge and its incident triangles/hinges via masks.
    #[default]
    Bitset,
    /// True vertex-split tearing: deterministically duplicates a strained vertex into a
    /// preallocated spare slot, splits incident triangles cleanly across the crack plane while
    /// preserving manifold topology and conserving total mass (`mass_a + mass_b == mass_orig`).
    VertexSplit,
}

/// Plastic deformation settings for permanent metal dents and cloth creases.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PlasticityConfig3d {
    /// Fractional edge strain threshold beyond which rest lengths flow permanently (`0.0` disables).
    pub yield_strain: f32,
    /// Dihedral bend angle deviation threshold in radians beyond which rest angles crease (`0.0` disables).
    pub yield_angle: f32,
    /// Plastic flow rate in inverse seconds (`>= 0.0`, per-substep blend `min(1.0, creep_rate * h)`).
    pub creep_rate: f32,
    /// Minimum allowed multiplier on each edge's initial rest length (`> 0.0 && <= 1.0`, default `0.5`).
    pub min_rest_scale: f32,
    /// Maximum allowed multiplier on each edge's initial rest length (`>= 1.0`, default `1.5`).
    pub max_rest_scale: f32,
    /// Maximum permanent dihedral bend angle deviation from initial rest angle in radians (`0.0..=PI`).
    pub max_bend_deviation: f32,
}

impl Default for PlasticityConfig3d {
    fn default() -> Self {
        Self {
            yield_strain: 0.0,
            yield_angle: 0.0,
            creep_rate: 0.0,
            min_rest_scale: 0.5,
            max_rest_scale: 1.5,
            max_bend_deviation: PI,
        }
    }
}

impl PlasticityConfig3d {
    pub(crate) fn is_default(self) -> bool {
        self == Self::default()
    }

    pub(crate) fn edge_active(self) -> bool {
        self.yield_strain > 0.0 && self.creep_rate > 0.0
    }

    pub(crate) fn bend_active(self) -> bool {
        self.yield_angle > 0.0 && self.creep_rate > 0.0
    }

    pub(crate) fn any_active(self) -> bool {
        self.edge_active() || self.bend_active()
    }

    pub(crate) fn validate(self) -> Result {
        finite(
            self.yield_strain.is_finite()
                && self.yield_angle.is_finite()
                && self.creep_rate.is_finite()
                && self.min_rest_scale.is_finite()
                && self.max_rest_scale.is_finite()
                && self.max_bend_deviation.is_finite(),
        )?;
        require(
            self.yield_strain >= 0.0
                && self.yield_angle >= 0.0
                && self.creep_rate >= 0.0
                && self.min_rest_scale > 0.0
                && self.min_rest_scale <= 1.0
                && self.max_rest_scale >= 1.0
                && self.max_bend_deviation >= 0.0
                && self.max_bend_deviation <= PI,
        )
    }

    pub(crate) fn hash(self, h: &mut CanonicalHasher) -> Result {
        h.push_f32(self.yield_strain)?;
        h.push_f32(self.yield_angle)?;
        h.push_f32(self.creep_rate)?;
        h.push_f32(self.min_rest_scale)?;
        h.push_f32(self.max_rest_scale)?;
        h.push_f32(self.max_bend_deviation)?;
        Ok(())
    }
}

/// Distance-based level-of-detail and smooth freeze-blend configuration.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SoftBodyLod3d {
    /// Blend weight in `0.0..=1.0` (`0.0` = frozen animation/rest pose, `1.0` = full simulation).
    pub blend: f32,
    /// Simulation cadence in host ticks (`>= 1`; `1` = every tick, `2` = every 2nd tick, etc.).
    pub step_interval: u32,
}

impl Default for SoftBodyLod3d {
    fn default() -> Self {
        Self {
            blend: 1.0,
            step_interval: 1,
        }
    }
}

impl SoftBodyLod3d {
    pub(crate) fn validate(self) -> Result {
        finite(self.blend.is_finite())?;
        require((0.0..=1.0).contains(&self.blend) && self.step_interval >= 1)
    }
}

/// Preallocated scratch buffers for zero-allocation vertex-split tearing during simulation steps.
pub(crate) struct VertexSplitScratch {
    /// For each vertex slot: bitmask of which sides (`1 << 0`, `1 << 1`) contain incident triangles
    /// referencing that neighbor during the current split.
    neighbor_sides: Vec<u8>,
    /// Side assignment (`0`, `1`, or `u8::MAX` if not incident) for each face during the current split.
    face_sides: Vec<u8>,
}

impl VertexSplitScratch {
    pub fn new(max_particles: usize, face_count: usize) -> Self {
        Self {
            neighbor_sides: vec![0; max_particles],
            face_sides: vec![u8::MAX; face_count],
        }
    }
}

/// Attempts a deterministic crack-plane vertex split for strained/cut edge `edge_index` using
/// preallocated spare slots (zero heap allocations).
///
/// Conserves exact total mass (`mass_a + mass_b == mass_orig`), keeps manifold triangle topology
/// cleanly separated across the crack plane, duplicates crack-seam boundary edges into preallocated
/// spare edge slots, and tears straddling dihedral hinges. Falls back to severing `edge_index`
/// cleanly if no spare vertex slot remains or neither endpoint has a splittable fan.
pub(crate) fn is_dyn_edge_torn<P>(f: &Frame<P>, edge_index: usize) -> bool {
    if edge_index < f.base_edges {
        is_bit_set(&f.torn_edges, edge_index)
    } else {
        is_bit_set(&f.dyn_extra_torn_edges, edge_index - f.base_edges)
    }
}

pub(crate) fn set_dyn_edge_torn<P>(f: &mut Frame<P>, edge_index: usize) {
    if edge_index < f.base_edges {
        set_bit(&mut f.torn_edges, edge_index);
    } else {
        set_bit(&mut f.dyn_extra_torn_edges, edge_index - f.base_edges);
    }
}

pub(crate) fn split_vertex_at_edge<P>(
    asset: &SoftBodyAsset3d,
    f: &mut Frame<P>,
    scratch: &mut VertexSplitScratch,
    edge_index: usize,
) -> bool {
    if edge_index >= f.active_edges || is_dyn_edge_torn(f, edge_index) {
        return false;
    }
    let [u, v] = f.dyn_edges[edge_index].map(|i| i as usize);
    let max_particles = f.x.len();
    if f.active_particles >= max_particles {
        if edge_index < asset.distances.len() {
            return mark_edge_torn(asset, f, edge_index);
        }
        set_dyn_edge_torn(f, edge_index);
        return true;
    }

    // Order candidate vertices deterministically: prefer movable vertices, higher face valence,
    // lower vertex index on tie.
    let candidates = order_split_candidates(f, u, v);
    for (s, other) in candidates {
        if s == usize::MAX || f.dyn_inv_mass[s] <= 0.0 || !matches!(f.pins[s], Pin::Free) {
            continue;
        }
        let n_crack = (f.x[other] - f.x[s]).normalize_or_zero();
        if n_crack == Vec3::ZERO {
            continue;
        }

        if !f.dyn_faces.is_empty() {
            if try_split_triangle_fan(asset, f, scratch, s, n_crack) {
                f.split_dirty = true;
                return true;
            }
        } else if try_split_edge_fan(f, s, other) {
            f.split_dirty = true;
            return true;
        }
    }

    // Fallback when neither endpoint can split (e.g. boundary tip or both pinned): sever edge.
    if edge_index < asset.distances.len() {
        mark_edge_torn(asset, f, edge_index)
    } else {
        set_dyn_edge_torn(f, edge_index);
        true
    }
}

fn order_split_candidates<P>(f: &Frame<P>, u: usize, v: usize) -> [(usize, usize); 2] {
    let mut cu = 0usize;
    let mut cv = 0usize;
    for (fi, &tri) in f.dyn_faces.iter().enumerate() {
        if is_bit_set(&f.torn_faces, fi) {
            continue;
        }
        if tri.contains(&(u as u32)) {
            cu += 1;
        }
        if tri.contains(&(v as u32)) {
            cv += 1;
        }
    }
    if cu > cv || (cu == cv && u <= v) {
        [(u, v), (v, u)]
    } else {
        [(v, u), (u, v)]
    }
}

fn try_split_triangle_fan<P>(
    asset: &SoftBodyAsset3d,
    f: &mut Frame<P>,
    scratch: &mut VertexSplitScratch,
    s: usize,
    n_crack: Vec3,
) -> bool {
    let s32 = s as u32;
    let base_n = asset.particle_count();
    let face_n = f.dyn_faces.len();
    scratch.face_sides[..face_n].fill(u8::MAX);
    scratch.neighbor_sides[..f.active_particles].fill(0);

    let mut count0 = 0usize;
    let mut count1 = 0usize;
    let mut area0 = 0.0_f32;
    let mut area1 = 0.0_f32;

    for fi in 0..face_n {
        if is_bit_set(&f.torn_faces, fi) {
            continue;
        }
        let tri = f.dyn_faces[fi];
        if !tri.contains(&s32) {
            continue;
        }
        let [a, b, c] = tri.map(|i| i as usize);
        let centroid = (f.x[a] + f.x[b] + f.x[c]) * (1.0 / 3.0);
        let side = u8::from((centroid - f.x[s]).dot(n_crack) > 0.0);
        scratch.face_sides[fi] = side;

        // Rest area for mass partitioning (falls back to current area if rest indices are split).
        let ra = asset.rest[base_vertex(a, base_n, &f.split_parent)];
        let rb = asset.rest[base_vertex(b, base_n, &f.split_parent)];
        let rc = asset.rest[base_vertex(c, base_n, &f.split_parent)];
        let area = 0.5 * (rb - ra).cross(rc - ra).length();
        if side == 0 {
            count0 += 1;
            area0 += area;
        } else {
            count1 += 1;
            area1 += area;
        }
        for &w in &tri {
            if w != s32 {
                scratch.neighbor_sides[w as usize] |= 1 << side;
            }
        }
    }

    if count0 == 0 || count1 == 0 {
        return false;
    }

    // Allocate spare vertex slot cleanly (zero heap allocation).
    let v_new = f.active_particles;
    let v_new32 = v_new as u32;
    f.active_particles += 1;

    // Exact mass conservation: mass_0 + mass_1 == mass_orig.
    let m_orig = 1.0 / f.dyn_inv_mass[s];
    let total_area = area0 + area1;
    let frac0 = if total_area > 1e-12 {
        clamp_f32(area0 / total_area, 0.1, 0.9)
    } else {
        clamp_f32(count0 as f32 / (count0 + count1) as f32, 0.1, 0.9)
    };
    let m0 = m_orig * frac0;
    let m1 = m_orig - m0;
    f.dyn_inv_mass[s] = flush_subnormal_f32(1.0 / m0);
    f.dyn_inv_mass[v_new] = flush_subnormal_f32(1.0 / m1);
    f.x[v_new] = f.x[s];
    f.velocity[v_new] = f.velocity[s];
    f.pins[v_new] = Pin::Free;
    f.dyn_radii[v_new] = f.dyn_radii[s];
    f.split_parent[v_new - base_n] = base_vertex(s, base_n, &f.split_parent) as u32;

    // 1. Rewrite side-1 incident triangles from `s` -> `v_new` (manifold intact, zero deleted tris).
    for fi in 0..face_n {
        if scratch.face_sides[fi] == 1 {
            for vert in &mut f.dyn_faces[fi] {
                if *vert == s32 {
                    *vert = v_new32;
                }
            }
        }
    }

    // 2. Rewrite edges touching `s` and duplicate crack-seam boundary edges into spare edge slots.
    let edge_count_before = f.active_edges;
    for ei in 0..edge_count_before {
        if is_dyn_edge_torn(f, ei) {
            continue;
        }
        let [a, b] = f.dyn_edges[ei];
        if a == s32 || b == s32 {
            let other = if a == s32 { b } else { a } as usize;
            let mask = scratch.neighbor_sides[other];
            match mask {
                // Only side 0: stays attached to `s`.
                0b01 => {}
                // Only side 1: re-attach to `v_new`.
                0b10 => {
                    for vert in &mut f.dyn_edges[ei] {
                        if *vert == s32 {
                            *vert = v_new32;
                        }
                    }
                }
                // Crack-seam edge shared by BOTH side 0 and side 1: keep `(s, other)` for side 0
                // and duplicate `(v_new, other)` for side 1 so both sides remain intact!
                0b11 => {
                    if f.active_edges < f.dyn_edges.len() {
                        let dup = f.active_edges;
                        f.active_edges += 1;
                        f.dyn_edges[dup] = if a == s32 { [v_new32, b] } else { [a, v_new32] };
                        f.dyn_edge_rest[dup] = f.dyn_edge_rest[ei];
                        f.dyn_edge_comp[dup] = f.dyn_edge_comp[ei];
                    }
                }
                // Non-face edge (e.g. shear diagonal touching `s`): classify by direction relative to crack plane.
                _ => {
                    if (f.x[other] - f.x[s]).dot(n_crack) > 0.0 {
                        for vert in &mut f.dyn_edges[ei] {
                            if *vert == s32 {
                                *vert = v_new32;
                            }
                        }
                    }
                }
            }
        } else {
            // Check if a non-incident edge (e.g. crossed quad shear diagonal) straddles strictly
            // between a side-0-only neighbor and a side-1-only neighbor without any shared face.
            let ma = scratch.neighbor_sides[a as usize];
            let mb = scratch.neighbor_sides[b as usize];
            if (ma == 0b01 && mb == 0b10) || (ma == 0b10 && mb == 0b01) {
                let shared_face = (0..face_n).any(|fi| {
                    !is_bit_set(&f.torn_faces, fi)
                        && f.dyn_faces[fi].contains(&a)
                        && f.dyn_faces[fi].contains(&b)
                });
                if !shared_face {
                    set_dyn_edge_torn(f, ei);
                }
            }
        }
    }

    // 3. Rewrite incident dihedral bend hinges and sever hinges that straddle across the crack.
    for bi in 0..f.dyn_bends.len() {
        if is_bit_set(&f.torn_bends, bi) {
            continue;
        }
        let bend = f.dyn_bends[bi];
        if !bend.contains(&s32) {
            continue;
        }
        let [e0, e1, opp0, opp1] = bend;
        let find_side = |t: [u32; 3]| -> Option<u8> {
            for fi in 0..face_n {
                if scratch.face_sides[fi] != u8::MAX
                    && f.dyn_faces[fi].iter().all(|&x| {
                        let mapped = if x == v_new32 { s32 } else { x };
                        t.contains(&mapped)
                    })
                {
                    return Some(scratch.face_sides[fi]);
                }
            }
            None
        };
        let s0 = find_side([e0, e1, opp0]);
        let s1 = find_side([e0, e1, opp1]);
        match (s0, s1) {
            (Some(a), Some(b)) if a != b => {
                set_bit(&mut f.torn_bends, bi);
            }
            (Some(1), _) | (_, Some(1)) => {
                for vert in &mut f.dyn_bends[bi] {
                    if *vert == s32 {
                        *vert = v_new32;
                    }
                }
            }
            _ => {}
        }
    }

    true
}

fn try_split_edge_fan<P>(f: &mut Frame<P>, s: usize, other: usize) -> bool {
    let s32 = s as u32;
    let other32 = other as u32;
    let base_n = f.x.len() - f.split_parent.len();
    let mut c0 = 0usize;
    let mut c1 = 0usize;
    for ei in 0..f.active_edges {
        if is_dyn_edge_torn(f, ei) {
            continue;
        }
        let [a, b] = f.dyn_edges[ei];
        if a == s32 || b == s32 {
            let w = if a == s32 { b } else { a };
            if w == other32 {
                c1 += 1;
            } else {
                c0 += 1;
            }
        }
    }
    if c0 == 0 || c1 == 0 {
        return false;
    }
    let v_new = f.active_particles;
    let v_new32 = v_new as u32;
    f.active_particles += 1;

    let m_orig = 1.0 / f.dyn_inv_mass[s];
    let m0 = m_orig * 0.5;
    let m1 = m_orig - m0;
    f.dyn_inv_mass[s] = flush_subnormal_f32(1.0 / m0);
    f.dyn_inv_mass[v_new] = flush_subnormal_f32(1.0 / m1);
    f.x[v_new] = f.x[s];
    f.velocity[v_new] = f.velocity[s];
    f.pins[v_new] = Pin::Free;
    f.dyn_radii[v_new] = f.dyn_radii[s];
    f.split_parent[v_new - base_n] = base_vertex(s, base_n, &f.split_parent) as u32;

    for ei in 0..f.active_edges {
        if is_dyn_edge_torn(f, ei) {
            continue;
        }
        let [a, b] = f.dyn_edges[ei];
        if (a == s32 && b == other32) || (b == s32 && a == other32) {
            for vert in &mut f.dyn_edges[ei] {
                if *vert == s32 {
                    *vert = v_new32;
                }
            }
        }
    }
    true
}

#[inline]
pub(crate) fn base_vertex(v: usize, base_n: usize, split_parent: &[u32]) -> usize {
    if v < base_n {
        v
    } else {
        split_parent[v - base_n] as usize
    }
}

/// Applies permanent edge length and dihedral bend angle plasticity after constraint projection.
pub(crate) fn apply_plasticity<P>(
    asset: &SoftBodyAsset3d,
    cfg: PlasticityConfig3d,
    f: &mut Frame<P>,
    h: f32,
) {
    if !cfg.any_active() {
        return;
    }
    let blend = min_f32(1.0, cfg.creep_rate * h);
    if blend <= 0.0 {
        return;
    }

    if cfg.edge_active() && !f.plastic_edge_rest.is_empty() {
        let base_edges = asset.distances.len();
        let has_dyn = !f.dyn_edges.is_empty();
        for i in 0..base_edges {
            if is_bit_set(&f.torn_edges, i) {
                continue;
            }
            let [u, v] = if has_dyn {
                f.dyn_edges[i].map(|k| k as usize)
            } else {
                asset.distances[i].vertices
            };
            let curr_rest = f.plastic_edge_rest[i];
            if curr_rest <= 1e-12 {
                continue;
            }
            let len = (f.x[v] - f.x[u]).length();
            let strain = len / curr_rest - 1.0;
            if abs_f32(strain) <= cfg.yield_strain {
                continue;
            }
            let signed_yield = if strain > 0.0 {
                cfg.yield_strain
            } else {
                -cfg.yield_strain
            };
            let target = len / (1.0 + signed_yield);
            let init_rest = asset.distances[i].rest_length;
            let lo = init_rest * cfg.min_rest_scale;
            let hi = init_rest * cfg.max_rest_scale;
            let next = clamp_f32(curr_rest + (target - curr_rest) * blend, lo, hi);
            f.plastic_edge_rest[i] = flush_subnormal_f32(next);
            if has_dyn {
                f.dyn_edge_rest[i] = f.plastic_edge_rest[i];
            }
        }
    }

    if cfg.bend_active() && !f.plastic_bend_rest.is_empty() {
        let has_dyn = !f.dyn_bends.is_empty();
        for i in 0..asset.bends.len() {
            if is_bit_set(&f.torn_bends, i) {
                continue;
            }
            let verts = if has_dyn {
                f.dyn_bends[i].map(|k| k as usize)
            } else {
                asset.bends[i].vertices
            };
            let Ok(angle) = crate::constraints::bending::rest_angle(verts.map(|k| f.x[k])) else {
                continue;
            };
            let curr_rest = f.plastic_bend_rest[i];
            let mut dev = angle - curr_rest;
            if dev > PI {
                dev -= TAU;
            } else if dev < -PI {
                dev += TAU;
            }
            if abs_f32(dev) <= cfg.yield_angle {
                continue;
            }
            let signed_yield = if dev > 0.0 {
                cfg.yield_angle
            } else {
                -cfg.yield_angle
            };
            let target = curr_rest + (dev - signed_yield);
            let init_rest = asset.bends[i].rest_angle;
            let lo = max_f32(-PI, init_rest - cfg.max_bend_deviation);
            let hi = min_f32(PI, init_rest + cfg.max_bend_deviation);
            let next = clamp_f32(curr_rest + (target - curr_rest) * blend, lo, hi);
            f.plastic_bend_rest[i] = flush_subnormal_f32(next);
        }
    }
}
