//! True preallocated vertex-split tearing, edge/bend plasticity, and distance LOD blend.

use crate::{
    Result, SoftBodyAsset3d, finite, require,
    state::{Frame, Pin, is_bit_set, mark_edge_torn, set_bit},
};
use alloc::{vec, vec::Vec};
use baryx_3d::Vec3;
use baryx_foundation::{
    hash::CanonicalHasher,
    math::{abs_f32, clamp_f32, flush_subnormal_f32, min_f32},
};
use core::f32::consts::{PI, TAU};

/// Strategy used when an edge exceeds `max_edge_strain` or is severed via `tear_edge`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum TearMode {
    /// Bitset tearing: removes the edge and its incident triangles/hinges via masks.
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
    /// Preallocated BFS queue of incident faces for topological fan connectivity checks.
    fan_queue: Vec<u32>,
    /// Preallocated visited flags per face for fan connectivity checks.
    fan_visited: Vec<u8>,
    /// Preallocated incident face list around candidate vertex `s`.
    incident_faces: Vec<u32>,
}

impl VertexSplitScratch {
    pub fn new(max_particles: usize, face_count: usize) -> Self {
        Self {
            neighbor_sides: vec![0; max_particles],
            face_sides: vec![u8::MAX; face_count],
            fan_queue: Vec::with_capacity(face_count),
            fan_visited: vec![0; face_count],
            incident_faces: Vec::with_capacity(face_count),
        }
    }
}

/// Attempts a deterministic crack-plane vertex split for strained/cut edge `edge_index` using
/// preallocated spare slots (zero heap allocations).
///
/// Conserves exact total mass (`mass_a + mass_b == mass_orig`), keeps manifold triangle topology
/// cleanly separated across the crack plane, duplicates crack-seam boundary edges into preallocated
/// spare edge slots, and tears straddling dihedral hinges. Falls back to severing `edge_index`
/// cleanly (marking dependent dynamic faces and bends) if no spare vertex/edge slot remains or
/// neither endpoint has a topologically connected splittable fan.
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

/// Severs `edge_index` and marks all dependent faces and dihedral bends cleanly.
/// When `f.split_dirty` is true, computes dependencies symmetrically from live `dyn_faces` /
/// `dyn_edges` / `dyn_bends` for both base edges and duplicated seam edges.
pub(crate) fn mark_dyn_edge_torn_with_dependents<P>(
    asset: &SoftBodyAsset3d,
    f: &mut Frame<P>,
    edge_index: usize,
) -> bool {
    if edge_index >= f.active_edges || is_dyn_edge_torn(f, edge_index) {
        return false;
    }
    if !f.split_dirty && edge_index < asset.distances.len() {
        return mark_edge_torn(asset, f, edge_index);
    }
    set_dyn_edge_torn(f, edge_index);
    let [u, v] = f.dyn_edges[edge_index];
    let face_n = f.dyn_faces.len();
    for fi in 0..face_n {
        if !is_bit_set(&f.torn_faces, fi) {
            let tri = f.dyn_faces[fi];
            if tri.contains(&u) && tri.contains(&v) {
                set_bit(&mut f.torn_faces, fi);
            }
        }
    }
    for bi in 0..f.dyn_bends.len() {
        if is_bit_set(&f.torn_bends, bi) {
            continue;
        }
        let [e0, e1, opp0, opp1] = f.dyn_bends[bi];
        let is_hinge = (e0 == u && e1 == v) || (e0 == v && e1 == u);
        if is_hinge {
            set_bit(&mut f.torn_bends, bi);
            continue;
        }
        let wing_matches = |w: u32| -> bool {
            let wing = [e0, e1, w];
            if !(wing.contains(&u) && wing.contains(&v)) {
                return false;
            }
            // Match TearAdjacency: break hinge when a side edge of an existing wing face tears.
            (0..face_n).any(|fi| {
                let tri = f.dyn_faces[fi];
                tri.contains(&e0) && tri.contains(&e1) && tri.contains(&w)
            })
        };
        if wing_matches(opp0) || wing_matches(opp1) {
            set_bit(&mut f.torn_bends, bi);
        }
    }
    true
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
    // The split mark records fan surgery, not edge removal. A later cut severs
    // that live segment without repeatedly subdividing the same crack.
    if f.active_particles >= max_particles || is_bit_set(&f.split_edge_marks, edge_index) {
        return mark_dyn_edge_torn_with_dependents(asset, f, edge_index);
    }

    // Order candidate vertices deterministically: prefer movable vertices, higher face valence,
    // lower vertex index on tie.
    let candidates = order_split_candidates(f, u, v);
    for (s, other) in candidates {
        if s == usize::MAX || !matches!(f.pins[s], Pin::Free) {
            continue;
        }
        let n_crack = (f.x[other] - f.x[s]).normalize_or_zero();
        if n_crack == Vec3::ZERO {
            continue;
        }

        if !f.dyn_faces.is_empty() {
            if try_split_triangle_fan(asset, f, scratch, s, n_crack, edge_index) {
                f.split_dirty = true;
                return true;
            }
        } else if try_split_edge_fan(asset, f, s, other, edge_index) {
            f.split_dirty = true;
            return true;
        }
    }

    // Fallback when neither endpoint can split (e.g. boundary tip, disconnected fan, capacity, or both pinned).
    mark_dyn_edge_torn_with_dependents(asset, f, edge_index)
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

/// Checks whether two triangles incident to `s32` share an edge `(s32, w)` with `w != s32`.
#[inline]
fn share_fan_edge(t0: [u32; 3], t1: [u32; 3], s32: u32) -> bool {
    for &v in &t0 {
        if v != s32 && t1.contains(&v) {
            return true;
        }
    }
    false
}

/// Computes `f64`-checked mass split `(inv_m0, inv_m1)` before any frame state mutation.
#[inline]
fn preflight_mass_split(inv_m_orig_f32: f32, frac0: f32) -> Option<(f32, f32)> {
    let inv_m_orig = f64::from(inv_m_orig_f32);
    if !inv_m_orig.is_finite() || inv_m_orig <= 0.0 {
        return None;
    }
    let m_orig = 1.0 / inv_m_orig;
    let m0 = m_orig * f64::from(frac0);
    let m1 = m_orig - m0;
    if !(m0 > 0.0 && m1 > 0.0 && m0.is_finite() && m1.is_finite()) {
        return None;
    }
    let inv_m0 = flush_subnormal_f32((1.0 / m0) as f32);
    let inv_m1 = flush_subnormal_f32((1.0 / m1) as f32);
    if inv_m0.is_finite() && inv_m0 > 0.0 && inv_m1.is_finite() && inv_m1 > 0.0 {
        Some((inv_m0, inv_m1))
    } else {
        None
    }
}

fn try_split_triangle_fan<P>(
    asset: &SoftBodyAsset3d,
    f: &mut Frame<P>,
    scratch: &mut VertexSplitScratch,
    s: usize,
    n_crack: Vec3,
    edge_index: usize,
) -> bool {
    if f.active_particles >= f.x.len() {
        return false;
    }
    let s32 = s as u32;
    let base_n = asset.particle_count();
    let face_n = f.dyn_faces.len();
    scratch.face_sides[..face_n].fill(u8::MAX);
    scratch.neighbor_sides[..f.active_particles].fill(0);
    scratch.incident_faces.clear();

    // 1. Gather incident faces and initial geometric half-plane classification.
    let mut best_side1_face: Option<(usize, f32)> = None;
    for fi in 0..face_n {
        if is_bit_set(&f.torn_faces, fi) {
            continue;
        }
        let tri = f.dyn_faces[fi];
        if !tri.contains(&s32) {
            continue;
        }
        scratch.incident_faces.push(fi as u32);
        let [a, b, c] = tri.map(|i| i as usize);
        let centroid = (f.x[a] + f.x[b] + f.x[c]) * (1.0 / 3.0);
        let proj = (centroid - f.x[s]).dot(n_crack);
        let side = u8::from(proj > 0.0);
        scratch.face_sides[fi] = side;
        if side == 1 && best_side1_face.is_none_or(|(bf, bp)| proj > bp || (proj == bp && fi < bf))
        {
            best_side1_face = Some((fi, proj));
        }
    }

    let Some((seed1, _)) = best_side1_face else {
        return false;
    };

    // 2. Enforce topological fan connectivity: extract one single edge-connected side-1 wedge
    //    starting from `seed1`; return any disconnected side-1 islands to side 0, then verify
    //    side 0 is non-empty and forms one single edge-connected component around `s`.
    for &fi_u32 in &scratch.incident_faces {
        scratch.fan_visited[fi_u32 as usize] = 0;
    }
    scratch.fan_queue.clear();
    scratch.fan_queue.push(seed1 as u32);
    scratch.fan_visited[seed1] = 1;
    let mut head = 0;
    while head < scratch.fan_queue.len() {
        let cur = scratch.fan_queue[head] as usize;
        head += 1;
        let t_cur = f.dyn_faces[cur];
        for &cand_u32 in &scratch.incident_faces {
            let cand = cand_u32 as usize;
            if scratch.face_sides[cand] == 1
                && scratch.fan_visited[cand] == 0
                && share_fan_edge(t_cur, f.dyn_faces[cand], s32)
            {
                scratch.fan_visited[cand] = 1;
                scratch.fan_queue.push(cand_u32);
            }
        }
    }
    for &fi_u32 in &scratch.incident_faces {
        let fi = fi_u32 as usize;
        if scratch.face_sides[fi] == 1 && scratch.fan_visited[fi] == 0 {
            scratch.face_sides[fi] = 0;
        }
    }

    // Verify side 0 is non-empty and edge-connected around `s` (no bow-tie non-manifold split).
    let mut seed0 = None;
    let mut total_side0 = 0usize;
    for &fi_u32 in &scratch.incident_faces {
        let fi = fi_u32 as usize;
        scratch.fan_visited[fi] = 0;
        if scratch.face_sides[fi] == 0 {
            total_side0 += 1;
            if seed0.is_none() {
                seed0 = Some(fi);
            }
        }
    }
    let Some(seed0) = seed0 else {
        return false;
    };
    scratch.fan_queue.clear();
    scratch.fan_queue.push(seed0 as u32);
    scratch.fan_visited[seed0] = 1;
    let mut head0 = 0;
    while head0 < scratch.fan_queue.len() {
        let cur = scratch.fan_queue[head0] as usize;
        head0 += 1;
        let t_cur = f.dyn_faces[cur];
        for &cand_u32 in &scratch.incident_faces {
            let cand = cand_u32 as usize;
            if scratch.face_sides[cand] == 0
                && scratch.fan_visited[cand] == 0
                && share_fan_edge(t_cur, f.dyn_faces[cand], s32)
            {
                scratch.fan_visited[cand] = 1;
                scratch.fan_queue.push(cand_u32);
            }
        }
    }
    if scratch.fan_queue.len() != total_side0 {
        return false;
    }

    // 3. Accumulate areas and neighbor side masks from the verified connected fan partition.
    let mut count0 = 0usize;
    let mut count1 = 0usize;
    let mut area0 = 0.0_f32;
    let mut area1 = 0.0_f32;
    for &fi_u32 in &scratch.incident_faces {
        let fi = fi_u32 as usize;
        let tri = f.dyn_faces[fi];
        let [a, b, c] = tri.map(|i| i as usize);
        let side = scratch.face_sides[fi];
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

    // 4. Atomic preflight: verify spare edge capacity AND finite f64 mass split BEFORE any mutation!
    let edge_count_before = f.active_edges;
    let mut needed_extra_edges = 0usize;
    for ei in 0..edge_count_before {
        if is_dyn_edge_torn(f, ei) {
            continue;
        }
        let [a, b] = f.dyn_edges[ei];
        if a == s32 || b == s32 {
            let other = if a == s32 { b } else { a } as usize;
            if scratch.neighbor_sides[other] == 0b11 {
                needed_extra_edges += 1;
            }
        }
    }
    if edge_count_before
        .checked_add(needed_extra_edges)
        .is_none_or(|total| total > f.dyn_edges.len())
    {
        return false;
    }

    let total_area = area0 + area1;
    let frac0 = if total_area > 1e-12 {
        clamp_f32(area0 / total_area, 0.1, 0.9)
    } else {
        clamp_f32(count0 as f32 / (count0 + count1) as f32, 0.1, 0.9)
    };
    let Some((inv_m0, inv_m1)) = preflight_mass_split(f.effective_inv_mass(asset, s), frac0) else {
        return false;
    };

    // 5. Commit spare vertex slot cleanly (zero heap allocation; all preflights succeeded).
    let v_new = f.active_particles;
    let v_new32 = v_new as u32;
    f.active_particles += 1;

    f.dyn_inv_mass[s] = inv_m0;
    f.dyn_inv_mass[v_new] = inv_m1;
    f.x[v_new] = f.x[s];
    f.velocity[v_new] = f.velocity[s];
    f.pins[v_new] = Pin::Free;
    f.dyn_radii[v_new] = f.dyn_radii[s];
    f.split_parent[v_new - base_n] = base_vertex(s, base_n, &f.split_parent) as u32;

    // Rewrite side-1 incident triangles from `s` -> `v_new` (manifold intact, zero deleted tris).
    for &fi_u32 in &scratch.incident_faces {
        let fi = fi_u32 as usize;
        if scratch.face_sides[fi] == 1 {
            for vert in &mut f.dyn_faces[fi] {
                if *vert == s32 {
                    *vert = v_new32;
                }
            }
        }
    }

    // Rewrite edges touching `s` and duplicate crack-seam boundary edges into spare edge slots.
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
                // and duplicate `(v_new, other)` for side 1 (preflight guaranteed capacity).
                0b11 => {
                    let dup = f.active_edges;
                    f.active_edges += 1;
                    f.dyn_edges[dup] = if a == s32 { [v_new32, b] } else { [a, v_new32] };
                    f.dyn_edge_rest[dup] = f.dyn_edge_rest[ei];
                    f.dyn_edge_comp[dup] = f.dyn_edge_comp[ei];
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

    // Rewrite incident dihedral bend hinges and sever hinges that straddle across the crack.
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
            for &fi_u32 in &scratch.incident_faces {
                let fi = fi_u32 as usize;
                if f.dyn_faces[fi].iter().all(|&x| {
                    let mapped = if x == v_new32 { s32 } else { x };
                    t.contains(&mapped)
                }) {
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

    if !f.split_edge_marks.is_empty() {
        set_bit(&mut f.split_edge_marks, edge_index);
    }
    true
}

fn try_split_edge_fan<P>(
    asset: &SoftBodyAsset3d,
    f: &mut Frame<P>,
    s: usize,
    other: usize,
    edge_index: usize,
) -> bool {
    if f.active_particles >= f.x.len() {
        return false;
    }
    let s32 = s as u32;
    let other32 = other as u32;
    let base_n = f.base_particles;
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
    let Some((inv_m0, inv_m1)) = preflight_mass_split(f.effective_inv_mass(asset, s), 0.5) else {
        return false;
    };

    let v_new = f.active_particles;
    let v_new32 = v_new as u32;
    f.active_particles += 1;

    f.dyn_inv_mass[s] = inv_m0;
    f.dyn_inv_mass[v_new] = inv_m1;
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
    if !f.split_edge_marks.is_empty() {
        set_bit(&mut f.split_edge_marks, edge_index);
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
pub(crate) fn apply_plasticity<P: baryx_3d::WorldPos3>(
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
        for i in 0..f.active_edges {
            if is_dyn_edge_torn(f, i) {
                continue;
            }
            let [u, v] = if has_dyn {
                f.dyn_edges[i].map(|k| k as usize)
            } else {
                asset.distances[i].vertices
            };
            let curr_rest = if has_dyn {
                f.dyn_edge_rest[i]
            } else {
                f.plastic_edge_rest[i]
            };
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
            let init_rest = f.initial_edge_rest(asset, i);
            let lo = init_rest * cfg.min_rest_scale;
            let hi = init_rest * cfg.max_rest_scale;
            let next = clamp_f32(curr_rest + (target - curr_rest) * blend, lo, hi);
            let next = flush_subnormal_f32(next);
            if i < base_edges {
                f.plastic_edge_rest[i] = next;
            }
            if has_dyn {
                f.dyn_edge_rest[i] = next;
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
            let dev = wrap_angle_pi(angle - curr_rest);
            if abs_f32(dev) <= cfg.yield_angle {
                continue;
            }
            let signed_yield = if dev > 0.0 {
                cfg.yield_angle
            } else {
                -cfg.yield_angle
            };
            let step = (dev - signed_yield) * blend;
            let init_rest = asset.bends[i].rest_angle;
            let cur_from_init = wrap_angle_pi(curr_rest - init_rest);
            let next_from_init = clamp_f32(
                cur_from_init + step,
                -cfg.max_bend_deviation,
                cfg.max_bend_deviation,
            );
            let next = wrap_angle_pi(init_rest + next_from_init);
            f.plastic_bend_rest[i] = flush_subnormal_f32(next);
        }
    }
}

/// Wraps an angle difference continuously onto `(-PI, PI]`.
#[inline]
fn wrap_angle_pi(mut a: f32) -> f32 {
    while a > PI {
        a -= TAU;
    }
    while a <= -PI {
        a += TAU;
    }
    a
}
