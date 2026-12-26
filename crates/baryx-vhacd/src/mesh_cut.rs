//! CoACD-style direct mesh-surface cutting with two-sided Hausdorff + volumetric concavity
//! scoring, hole-aware 2D ear-clipping boundary capping, and deterministic SplitMix64 MCTS lookahead.

use crate::{
    VhacdOutput, VhacdParams, VhacdStage,
    hull::{compare_dvec3, hull_volume, simplify_outer_hull},
    input::compare_vec3,
    observer::ProgressTracker,
    pca,
};
use alloc::{
    collections::{BTreeMap, BTreeSet},
    sync::Arc,
    vec,
    vec::Vec,
};
use baryx_foundation::{
    error::PhysicsError::{self, CapacityExceeded, DegenerateShape, InvalidParameter, NonFinite},
    math::{
        DVec3, Vec3, abs_f64, canonicalize_zero_f64, clamp_f64, flush_subnormal_f32, ln, max_f64,
        min_f64, sqrt_f64,
    },
};
use baryx_geom3d::ConvexHull3d;
use core::f64::consts::{FRAC_1_SQRT_2, PI};

const MAX_INPUT_VERTICES: usize = 1 << 20;
const MAX_INPUT_TRIANGLES: usize = 1 << 20;
const EXACT_SAMPLE_BUDGET: usize = 96;
const FAST_SAMPLE_BUDGET: usize = 24;
const NEIGHBOR_K: usize = 12;
const CUT_EPS: f64 = 1.0e-6;

#[derive(Clone, Copy)]
struct CutContext {
    global_diag: f64,
    extent: f64,
    cap_boundaries: bool,
}

// --- Deterministic SplitMix64 PRNG ---

#[derive(Clone, Copy)]
struct SplitMix64(u64);

impl SplitMix64 {
    #[inline]
    fn new(seed: u64) -> Self {
        Self(seed)
    }

    #[inline]
    fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    #[inline]
    fn next_usize(&mut self, bound: usize) -> usize {
        if bound <= 1 {
            return 0;
        }
        (self.next_u64() % (bound as u64)) as usize
    }
}

// --- Deterministic Math Helpers (`#![no_std]`, zero `libm`) ---

#[inline]
fn cbrt_f64(x: f64) -> f64 {
    if !x.is_finite() || x <= 0.0 {
        return 0.0;
    }
    let bits = x.to_bits();
    let exp = ((bits >> 52) as i64) - 1023;
    let guess_exp = (exp / 3 + 1023).clamp(1, 2046) as u64;
    let mut y = f64::from_bits(guess_exp << 52);
    for _ in 0..8 {
        let y2 = y * y;
        if y2 > 0.0 {
            y = (2.0 * y + x / y2) / 3.0;
        }
    }
    y
}

#[inline]
fn canonical_dvec3(v: DVec3) -> DVec3 {
    DVec3::new(
        canonicalize_zero_f64(v.x),
        canonicalize_zero_f64(v.y),
        canonicalize_zero_f64(v.z),
    )
}

#[inline]
fn sort_tri_ids(mut tri: [u32; 3]) -> [u32; 3] {
    if tri[0] > tri[1] {
        tri.swap(0, 1);
    }
    if tri[1] > tri[2] {
        tri.swap(1, 2);
    }
    if tri[0] > tri[1] {
        tri.swap(0, 1);
    }
    tri
}

#[inline]
fn tri_area_sq(a: DVec3, b: DVec3, c: DVec3) -> f64 {
    0.25 * (b - a).cross(c - a).length_squared()
}

fn aabb_dist_sq_dvec3(a: (DVec3, DVec3), b: (DVec3, DVec3)) -> f64 {
    let mut d2 = 0.0;
    let a0 = a.0.to_array();
    let a1 = a.1.to_array();
    let b0 = b.0.to_array();
    let b1 = b.1.to_array();
    for k in 0..3 {
        let gap = if a1[k] < b0[k] {
            b0[k] - a1[k]
        } else if b1[k] < a0[k] {
            a0[k] - b1[k]
        } else {
            0.0
        };
        d2 += gap * gap;
    }
    d2
}

// --- Exact Coordinate Deduplication (Input Indexing Only; Fuzzy Welding Lives in `sanitize_mesh`) ---

fn dedup_exact_dvec3_points(points: &[DVec3]) -> (Vec<DVec3>, Vec<u32>) {
    let n = points.len();
    if n == 0 {
        return (Vec::new(), Vec::new());
    }
    let mut order: Vec<(DVec3, usize)> = points
        .iter()
        .enumerate()
        .map(|(i, &p)| (canonical_dvec3(p), i))
        .collect();
    order.sort_unstable_by(|a, b| compare_dvec3(&a.0, &b.0).then(a.1.cmp(&b.1)));

    let mut reps: Vec<DVec3> = Vec::with_capacity(n);
    let mut remap = vec![0u32; n];
    for (p, idx) in order {
        if let Some(last) = reps.last()
            && compare_dvec3(last, &p).is_eq()
        {
            remap[idx] = (reps.len() - 1) as u32;
        } else {
            remap[idx] = reps.len() as u32;
            reps.push(p);
        }
    }
    (reps, remap)
}

// --- Indexed Mesh, Generation-Stamped Compactor & Disjoint Set Union ---

/// Compact, canonically ordered, winding-invariant indexed triangle mesh in centered `DVec3`.
///
/// `is_cap` runs in lockstep with `tris` (`is_cap.len() == tris.len()`) and marks synthetic
/// cross-section cap triangles created by plane cuts so re-merging two split children cancels
/// opposing internal cap walls and keeps closed solids watertight.
#[derive(Clone)]
struct IndexedMesh {
    verts: Vec<DVec3>,
    tris: Vec<[u32; 3]>,
    is_cap: Vec<bool>,
}

/// Reusable `O(sum |V_k|)` generation-stamped vertex compactor avoiding `O(K * V)` scans
/// across multi-island extractions.
struct CompactScratch {
    stamp: Vec<u32>,
    remap: Vec<u32>,
    generation: u32,
    kept: Vec<(DVec3, usize)>,
}

impl CompactScratch {
    fn new(vert_count: usize) -> Self {
        Self {
            stamp: vec![0u32; vert_count],
            remap: vec![0u32; vert_count],
            generation: 0,
            kept: Vec::new(),
        }
    }

    fn compact_tagged(&mut self, verts: &[DVec3], tris: &[([u32; 3], bool)]) -> IndexedMesh {
        if tris.is_empty() || verts.is_empty() {
            return IndexedMesh::empty();
        }
        if self.stamp.len() < verts.len() {
            self.stamp.resize(verts.len(), 0);
            self.remap.resize(verts.len(), 0);
        }
        self.generation = self.generation.wrapping_add(1);
        if self.generation == 0 {
            self.stamp.fill(0);
            self.generation = 1;
        }
        let g = self.generation;
        self.kept.clear();

        for &([a, b, c], _) in tris {
            for idx in [a as usize, b as usize, c as usize] {
                if self.stamp[idx] != g {
                    self.stamp[idx] = g;
                    self.kept.push((canonical_dvec3(verts[idx]), idx));
                }
            }
        }
        self.kept
            .sort_unstable_by(|x, y| compare_dvec3(&x.0, &y.0).then(x.1.cmp(&y.1)));

        let mut out_verts = Vec::with_capacity(self.kept.len());
        for (new_id, &(v, old_idx)) in self.kept.iter().enumerate() {
            self.remap[old_idx] = new_id as u32;
            out_verts.push(v);
        }

        let mut tagged: Vec<([u32; 3], bool)> = Vec::with_capacity(tris.len());
        for &([a, b, c], is_cap) in tris {
            let na = self.remap[a as usize];
            let nb = self.remap[b as usize];
            let nc = self.remap[c as usize];
            if na != nb && nb != nc && nc != na {
                tagged.push((sort_tri_ids([na, nb, nc]), is_cap));
            }
        }
        // Sort by triangle IDs then `is_cap` (`false < true`) so surface triangles win over caps.
        tagged.sort_unstable_by(|x, y| x.0.cmp(&y.0).then(x.1.cmp(&y.1)));

        let mut out_tris = Vec::with_capacity(tagged.len());
        let mut out_caps = Vec::with_capacity(tagged.len());
        for (tri, is_cap) in tagged {
            if out_tris.last() != Some(&tri) {
                out_tris.push(tri);
                out_caps.push(is_cap);
            }
        }
        IndexedMesh {
            verts: out_verts,
            tris: out_tris,
            is_cap: out_caps,
        }
    }
}

impl IndexedMesh {
    fn empty() -> Self {
        Self {
            verts: Vec::new(),
            tris: Vec::new(),
            is_cap: Vec::new(),
        }
    }

    /// Compacts `verts` to only referenced vertices, sorted canonically, with sorted unique `tris`.
    fn compact(verts: &[DVec3], tris: &[[u32; 3]]) -> Self {
        if tris.is_empty() || verts.is_empty() {
            return Self::empty();
        }
        let tagged: Vec<([u32; 3], bool)> = tris.iter().map(|&t| (t, false)).collect();
        let mut scratch = CompactScratch::new(verts.len());
        scratch.compact_tagged(verts, &tagged)
    }

    fn aabb(&self) -> (DVec3, DVec3) {
        let mut lo = DVec3::splat(f64::MAX);
        let mut hi = DVec3::splat(f64::MIN);
        for &v in &self.verts {
            lo = lo.min(v);
            hi = hi.max(v);
        }
        (lo, hi)
    }

    fn min_vertex(&self) -> DVec3 {
        self.verts.first().copied().unwrap_or(DVec3::ZERO)
    }
}

struct Dsu {
    parent: Vec<u32>,
}

impl Dsu {
    fn new(n: usize) -> Self {
        Self {
            parent: (0..n as u32).collect(),
        }
    }

    #[inline]
    fn find(&mut self, mut x: u32) -> u32 {
        while self.parent[x as usize] != x {
            let p = self.parent[x as usize];
            self.parent[x as usize] = self.parent[p as usize];
            x = p;
        }
        x
    }

    #[inline]
    fn union(&mut self, a: u32, b: u32) {
        let ra = self.find(a);
        let rb = self.find(b);
        if ra != rb {
            if ra < rb {
                self.parent[rb as usize] = ra;
            } else {
                self.parent[ra as usize] = rb;
            }
        }
    }
}

/// `O(V + T + sum(|V_k| log |V_k| + |T_k| log |T_k|))` connected-component extraction
/// directly on indexed vertices using a reusable generation-stamped compactor.
fn extract_indexed_components(verts: &[DVec3], tris: &[([u32; 3], bool)]) -> Vec<IndexedMesh> {
    if tris.is_empty() || verts.is_empty() {
        return Vec::new();
    }
    let mut dsu = Dsu::new(verts.len());
    for &([a, b, c], _) in tris {
        dsu.union(a, b);
        dsu.union(b, c);
    }

    let mut scratch = CompactScratch::new(verts.len());
    let first_root = dsu.find(tris[0].0[0]);
    if tris.iter().all(|&([a, _, _], _)| dsu.find(a) == first_root) {
        let single = scratch.compact_tagged(verts, tris);
        return if single.tris.is_empty() {
            Vec::new()
        } else {
            vec![single]
        };
    }

    let mut groups: BTreeMap<u32, Vec<([u32; 3], bool)>> = BTreeMap::new();
    for &entry in tris {
        let r = dsu.find(entry.0[0]);
        groups.entry(r).or_default().push(entry);
    }

    let mut comps: Vec<IndexedMesh> = groups
        .into_values()
        .map(|g| scratch.compact_tagged(verts, &g))
        .filter(|m| !m.tris.is_empty())
        .collect();
    comps.sort_unstable_by(|a, b| {
        compare_dvec3(&a.min_vertex(), &b.min_vertex()).then(a.tris.len().cmp(&b.tris.len()))
    });
    comps
}

fn expand_bits_8(v: u32) -> u32 {
    let mut x = v & 0xFF;
    x = (x | (x << 8)) & 0x0000_F00F;
    x = (x | (x << 4)) & 0x030C_30C3;
    x = (x | (x << 2)) & 0x0924_9249;
    x
}

fn morton3(cx: u32, cy: u32, cz: u32) -> u32 {
    expand_bits_8(cx) | (expand_bits_8(cy) << 1) | (expand_bits_8(cz) << 2)
}

/// Merges two `IndexedMesh` instances with exact coordinate deduplication and cancels
/// matching synthetic cap triangles shared across the two children so re-merged closed
/// solids stay watertight manifolds without internal faces.
fn merge_two_indexed(a: &IndexedMesh, b: &IndexedMesh) -> IndexedMesh {
    let total_v = a.verts.len() + b.verts.len();
    let offset = a.verts.len() as u32;
    let mut order: Vec<(DVec3, usize)> = Vec::with_capacity(total_v);
    for (i, &v) in a.verts.iter().enumerate() {
        order.push((canonical_dvec3(v), i));
    }
    for (i, &v) in b.verts.iter().enumerate() {
        order.push((canonical_dvec3(v), a.verts.len() + i));
    }
    order.sort_unstable_by(|x, y| compare_dvec3(&x.0, &y.0).then(x.1.cmp(&y.1)));

    let mut dedup_verts: Vec<DVec3> = Vec::with_capacity(total_v);
    let mut remap = vec![0u32; total_v];
    for (v, old_i) in order {
        if let Some(last) = dedup_verts.last()
            && compare_dvec3(last, &v).is_eq()
        {
            remap[old_i] = (dedup_verts.len() - 1) as u32;
        } else {
            remap[old_i] = dedup_verts.len() as u32;
            dedup_verts.push(v);
        }
    }

    // Tag each remapped triangle with `(tri, side, is_cap)` where `side` is `0` for `a`, `1` for `b`.
    let mut entries: Vec<([u32; 3], u8, bool)> = Vec::with_capacity(a.tris.len() + b.tris.len());
    for (&[i0, i1, i2], &cap) in a.tris.iter().zip(&a.is_cap) {
        let na = remap[i0 as usize];
        let nb = remap[i1 as usize];
        let nc = remap[i2 as usize];
        if na != nb && nb != nc && nc != na {
            entries.push((sort_tri_ids([na, nb, nc]), 0, cap));
        }
    }
    for (&[i0, i1, i2], &cap) in b.tris.iter().zip(&b.is_cap) {
        let na = remap[(i0 + offset) as usize];
        let nb = remap[(i1 + offset) as usize];
        let nc = remap[(i2 + offset) as usize];
        if na != nb && nb != nc && nc != na {
            entries.push((sort_tri_ids([na, nb, nc]), 1, cap));
        }
    }
    entries.sort_unstable();

    let mut out_tris: Vec<[u32; 3]> = Vec::with_capacity(entries.len());
    let mut out_caps: Vec<bool> = Vec::with_capacity(entries.len());
    let mut idx = 0usize;
    while idx < entries.len() {
        let tri = entries[idx].0;
        let mut a_surf = false;
        let mut a_cap = false;
        let mut b_surf = false;
        let mut b_cap = false;
        while idx < entries.len() && entries[idx].0 == tri {
            match (entries[idx].1, entries[idx].2) {
                (0, false) => a_surf = true,
                (0, true) => a_cap = true,
                (_, false) => b_surf = true,
                (_, true) => b_cap = true,
            }
            idx += 1;
        }
        if a_surf || b_surf {
            out_tris.push(tri);
            out_caps.push(false);
        } else if a_cap && b_cap {
            // Matching synthetic cap faces from both split children cancel out completely.
        } else {
            out_tris.push(tri);
            out_caps.push(true);
        }
    }

    // Drop any vertices orphaned by cap cancellation while preserving canonical vertex order.
    let mut used = vec![false; dedup_verts.len()];
    for &[i0, i1, i2] in &out_tris {
        used[i0 as usize] = true;
        used[i1 as usize] = true;
        used[i2 as usize] = true;
    }
    if used.iter().all(|&u| u) {
        return IndexedMesh {
            verts: dedup_verts,
            tris: out_tris,
            is_cap: out_caps,
        };
    }

    let mut v_remap = vec![0u32; dedup_verts.len()];
    let mut out_verts = Vec::with_capacity(dedup_verts.len());
    for (old_i, (v, is_used)) in dedup_verts.into_iter().zip(used).enumerate() {
        if is_used {
            v_remap[old_i] = out_verts.len() as u32;
            out_verts.push(v);
        }
    }
    for tri in &mut out_tris {
        *tri = sort_tri_ids([
            v_remap[tri[0] as usize],
            v_remap[tri[1] as usize],
            v_remap[tri[2] as usize],
        ]);
    }
    IndexedMesh {
        verts: out_verts,
        tris: out_tris,
        is_cap: out_caps,
    }
}

/// Deterministically clusters many disconnected mesh islands along a 3D Morton curve.
fn precluster_mesh_morton(
    comps: Vec<IndexedMesh>,
    global_lo: DVec3,
    global_span: DVec3,
    target: usize,
) -> Vec<IndexedMesh> {
    let n = comps.len();
    let target = target.clamp(1, n);
    let inv = DVec3::new(
        if global_span.x > 0.0 {
            255.0 / global_span.x
        } else {
            0.0
        },
        if global_span.y > 0.0 {
            255.0 / global_span.y
        } else {
            0.0
        },
        if global_span.z > 0.0 {
            255.0 / global_span.z
        } else {
            0.0
        },
    );

    let mut order: Vec<(u32, usize)> = comps
        .iter()
        .enumerate()
        .map(|(i, mesh)| {
            let (lo, hi) = mesh.aabb();
            let c = ((lo + hi) * 0.5 - global_lo) * inv;
            let code = morton3(
                clamp_f64(c.x, 0.0, 255.0) as u32,
                clamp_f64(c.y, 0.0, 255.0) as u32,
                clamp_f64(c.z, 0.0, 255.0) as u32,
            );
            (code, i)
        })
        .collect();
    order.sort_unstable();

    let mut opt: Vec<Option<IndexedMesh>> = comps.into_iter().map(Some).collect();
    let mut out = Vec::with_capacity(target);
    let mut scratch = CompactScratch::new(0);
    for g in 0..target {
        let start = g * n / target;
        let end = (g + 1) * n / target;
        let mut group_verts = Vec::new();
        let mut group_tris: Vec<([u32; 3], bool)> = Vec::new();
        for &(_, idx) in &order[start..end] {
            if let Some(m) = opt[idx].take() {
                let base = group_verts.len() as u32;
                group_verts.extend(m.verts);
                for ([a, b, c], cap) in m.tris.into_iter().zip(m.is_cap) {
                    group_tris.push(([a + base, b + base, c + base], cap));
                }
            }
        }
        let compact = scratch.compact_tagged(&group_verts, &group_tris);
        if !compact.tris.is_empty() {
            out.push(compact);
        }
    }
    out
}

// --- Fast Deterministic f64 Quickhull with Conflict Lists ---

struct F64Hull {
    verts: Vec<DVec3>,
    planes: Vec<(DVec3, f64)>,
    faces: Vec<[DVec3; 3]>,
    volume: f64,
}

struct QhFace {
    tri: [usize; 3],
    normal: DVec3,
    offset: f64,
    outside: Vec<usize>,
    eye: usize,
    score: f64,
}

impl QhFace {
    fn new(
        mut tri: [usize; 3],
        interior: DVec3,
        pts: &[DVec3],
        candidates: &[usize],
        eps: f64,
    ) -> Option<Self> {
        let mut normal = (pts[tri[1]] - pts[tri[0]]).cross(pts[tri[2]] - pts[tri[0]]);
        let len2 = normal.length_squared();
        if len2 <= 0.0 || !len2.is_finite() {
            return None;
        }
        if normal.dot(interior - pts[tri[0]]) > 0.0 {
            tri.swap(1, 2);
            normal = -normal;
        }
        let inv_len = 1.0 / sqrt_f64(len2);
        normal *= inv_len;
        let offset = normal.dot(pts[tri[0]]);

        let mut outside = Vec::new();
        let mut eye = tri[0];
        let mut best_d = eps;
        for &idx in candidates {
            if idx == tri[0] || idx == tri[1] || idx == tri[2] {
                continue;
            }
            let d = normal.dot(pts[idx]) - offset;
            if d > eps {
                outside.push(idx);
                if d > best_d || (d == best_d && idx > eye) {
                    best_d = d;
                    eye = idx;
                }
            }
        }
        let score = if outside.is_empty() { 0.0 } else { best_d };
        Some(Self {
            tri,
            normal,
            offset,
            outside,
            eye,
            score,
        })
    }
}

impl F64Hull {
    /// Builds a deterministic f64 convex hull from canonically sorted unique `pts`.
    fn from_unique_sorted(pts: &[DVec3], max_verts: usize) -> Option<Self> {
        if pts.len() < 4 {
            return None;
        }
        let mut lo = DVec3::splat(f64::MAX);
        let mut hi = DVec3::splat(f64::MIN);
        for &p in pts {
            lo = lo.min(p);
            hi = hi.max(p);
        }
        let span = hi - lo;
        let scale = max_f64(span.x, max_f64(span.y, span.z));
        if scale <= 0.0 || !scale.is_finite() {
            return None;
        }
        let eps = 1.0e-7 * scale;

        let a = 0usize;
        let b =
            (0..pts.len()).max_by_key(|&i| ((pts[i] - pts[a]).length_squared().to_bits(), i))?;
        let ab = pts[b] - pts[a];
        if ab.length_squared() <= eps * eps {
            return None;
        }
        let c = (0..pts.len())
            .max_by_key(|&i| (ab.cross(pts[i] - pts[a]).length_squared().to_bits(), i))?;
        let n_abc = ab.cross(pts[c] - pts[a]);
        let n_abc_len = n_abc.length();
        if n_abc_len <= eps * eps {
            return None;
        }
        let n_unit = n_abc / n_abc_len;
        let d =
            (0..pts.len()).max_by_key(|&i| (abs_f64(n_unit.dot(pts[i] - pts[a])).to_bits(), i))?;
        if abs_f64(n_unit.dot(pts[d] - pts[a])) <= eps {
            return None;
        }

        let interior = (pts[a] + pts[b] + pts[c] + pts[d]) * 0.25;
        let all_ids: Vec<usize> = (0..pts.len()).collect();
        let mut faces: Vec<QhFace> = Vec::with_capacity(64);
        for tri in [[a, b, c], [a, d, b], [a, c, d], [b, d, c]] {
            faces.push(QhFace::new(tri, interior, pts, &all_ids, eps)?);
        }

        let mut used = vec![false; pts.len()];
        for i in [a, b, c, d] {
            used[i] = true;
        }

        let iter_cap = max_verts.min(pts.len()).saturating_sub(4);
        let mut orphans = Vec::new();

        for _ in 0..iter_cap {
            let Some((best_idx, _)) = faces
                .iter()
                .enumerate()
                .filter(|(_, f)| f.score > 0.0 && !used[f.eye])
                .max_by_key(|(_, f)| (f.score.to_bits(), f.eye))
            else {
                break;
            };
            let eye = faces[best_idx].eye;
            let p_eye = pts[eye];
            used[eye] = true;

            let mut visible = vec![false; faces.len()];
            let mut horizon: BTreeMap<(usize, usize), ()> = BTreeMap::new();
            for (fi, face) in faces.iter().enumerate() {
                // Match `QhFace::new` subtraction order to avoid 1-ULP visibility mismatches.
                if face.normal.dot(p_eye) - face.offset > eps {
                    visible[fi] = true;
                    let [i, j, k] = face.tri;
                    for (u, v) in [(i, j), (j, k), (k, i)] {
                        if horizon.remove(&(v, u)).is_none() {
                            horizon.insert((u, v), ());
                        }
                    }
                }
            }

            if horizon.len() < 3 {
                // Preserve intact closed `faces` instead of dropping visible faces.
                continue;
            }
            orphans.clear();
            for (fi, face) in faces.iter().enumerate() {
                if visible[fi] {
                    orphans.extend(face.outside.iter().copied().filter(|&id| !used[id]));
                }
            }
            orphans.sort_unstable();
            orphans.dedup();

            let mut new_faces = Vec::with_capacity(horizon.len());
            let mut all_valid = true;
            for ((u, v), ()) in horizon {
                if let Some(nf) = QhFace::new([u, v, eye], interior, pts, &orphans, eps) {
                    new_faces.push(nf);
                } else {
                    all_valid = false;
                    break;
                }
            }
            if !all_valid {
                // Preserve intact closed `faces` if any horizon cap face is degenerate.
                continue;
            }

            let mut surviving = Vec::with_capacity(faces.len() + new_faces.len());
            for (fi, face) in faces.into_iter().enumerate() {
                if !visible[fi] {
                    surviving.push(face);
                }
            }
            surviving.extend(new_faces);
            faces = surviving;
        }

        if faces.len() < 4 {
            return None;
        }

        let mut vert_ids: Vec<usize> = faces.iter().flat_map(|f| f.tri).collect();
        vert_ids.sort_unstable();
        vert_ids.dedup();
        let verts: Vec<DVec3> = vert_ids.into_iter().map(|i| pts[i]).collect();

        let mut planes = Vec::with_capacity(faces.len());
        let mut hull_faces = Vec::with_capacity(faces.len());
        let mut vol6 = 0.0;
        for f in &faces {
            let pa = pts[f.tri[0]];
            let pb = pts[f.tri[1]];
            let pc = pts[f.tri[2]];
            hull_faces.push([pa, pb, pc]);
            planes.push((f.normal, f.offset));
            let va = pa - interior;
            let vb = pb - interior;
            let vc = pc - interior;
            vol6 += va.dot(vb.cross(vc));
        }
        let volume = abs_f64(vol6) / 6.0;
        if !volume.is_finite() || volume <= 1.0e-12 * scale * scale * scale {
            return None;
        }
        Some(Self {
            verts,
            planes,
            faces: hull_faces,
            volume,
        })
    }

    /// Conservative axis-aligned bounding-box hull used during forced budget merges when
    /// extreme aspect ratios exceed `F64Hull::from_unique_sorted`'s cubic volume ratio floor.
    fn from_aabb_fallback(lo: DVec3, hi: DVec3) -> Option<Self> {
        let span = hi - lo;
        if !span.is_finite() || span.x <= 0.0 || span.y <= 0.0 || span.z <= 0.0 {
            return None;
        }
        let volume = span.x * span.y * span.z;
        if !volume.is_finite() || volume <= 0.0 {
            return None;
        }
        let mut corners = [DVec3::ZERO; 8];
        for (i, c) in corners.iter_mut().enumerate() {
            *c = canonical_dvec3(DVec3::new(
                if i & 1 == 0 { lo.x } else { hi.x },
                if i & 2 == 0 { lo.y } else { hi.y },
                if i & 4 == 0 { lo.z } else { hi.z },
            ));
        }
        let planes = vec![
            (-DVec3::X, -lo.x),
            (DVec3::X, hi.x),
            (-DVec3::Y, -lo.y),
            (DVec3::Y, hi.y),
            (-DVec3::Z, -lo.z),
            (DVec3::Z, hi.z),
        ];
        let quads = [
            [0, 4, 6, 2],
            [1, 3, 7, 5],
            [0, 1, 5, 4],
            [2, 6, 7, 3],
            [0, 2, 3, 1],
            [4, 5, 7, 6],
        ];
        let mut faces = Vec::with_capacity(12);
        for [a, b, c, d] in quads {
            faces.push([corners[a], corners[b], corners[c]]);
            faces.push([corners[a], corners[c], corners[d]]);
        }
        let mut verts = corners.to_vec();
        verts.sort_unstable_by(compare_dvec3);
        Some(Self {
            verts,
            planes,
            faces,
            volume,
        })
    }
}

// --- Exact Triangle BVH for Reverse Hausdorff Distance ---

fn closest_point_on_triangle(p: DVec3, [a, b, c]: [DVec3; 3]) -> DVec3 {
    let ab = b - a;
    let ac = c - a;
    let ap = p - a;
    let d1 = ab.dot(ap);
    let d2 = ac.dot(ap);
    if d1 <= 0.0 && d2 <= 0.0 {
        return a;
    }

    let bp = p - b;
    let d3 = ab.dot(bp);
    let d4 = ac.dot(bp);
    if d3 >= 0.0 && d4 <= d3 {
        return b;
    }

    let vc = d1 * d4 - d3 * d2;
    if vc <= 0.0 && d1 >= 0.0 && d3 <= 0.0 {
        let v = d1 / (d1 - d3);
        return a + ab * v;
    }

    let cp = p - c;
    let d5 = ab.dot(cp);
    let d6 = ac.dot(cp);
    if d6 >= 0.0 && d5 <= d6 {
        return c;
    }

    let vb = d5 * d2 - d1 * d6;
    if vb <= 0.0 && d2 >= 0.0 && d6 <= 0.0 {
        let w = d2 / (d2 - d6);
        return a + ac * w;
    }

    let va = d3 * d6 - d5 * d4;
    if va <= 0.0 && (d4 - d3) >= 0.0 && (d5 - d6) >= 0.0 {
        let w = (d4 - d3) / ((d4 - d3) + (d5 - d6));
        return b + (c - b) * w;
    }

    let denom = 1.0 / (va + vb + vc);
    let v = vb * denom;
    let w = vc * denom;
    a + ab * v + ac * w
}

#[inline]
fn box_dist_sq(p: DVec3, lo: DVec3, hi: DVec3) -> f64 {
    let q = p.clamp(lo, hi);
    (p - q).length_squared()
}

struct TriBvhNode {
    lo: DVec3,
    hi: DVec3,
    left: u32,
    right: u32,
    start: u32,
    count: u32,
}

struct TriBvh {
    tris: Vec<[DVec3; 3]>,
    nodes: Vec<TriBvhNode>,
}

impl TriBvh {
    fn build(mesh: &IndexedMesh) -> Self {
        let tris: Vec<[DVec3; 3]> = mesh
            .tris
            .iter()
            .map(|&[a, b, c]| {
                [
                    mesh.verts[a as usize],
                    mesh.verts[b as usize],
                    mesh.verts[c as usize],
                ]
            })
            .collect();
        let mut bvh = Self {
            tris,
            nodes: Vec::new(),
        };
        if !bvh.tris.is_empty() {
            let count = bvh.tris.len();
            bvh.nodes.reserve(count * 2);
            bvh.build_node(0, count);
        }
        bvh
    }

    fn build_node(&mut self, start: usize, end: usize) -> u32 {
        let mut lo = DVec3::splat(f64::MAX);
        let mut hi = DVec3::splat(f64::MIN);
        let mut cent_lo = DVec3::splat(f64::MAX);
        let mut cent_hi = DVec3::splat(f64::MIN);
        for tri in &self.tris[start..end] {
            for &v in tri {
                lo = lo.min(v);
                hi = hi.max(v);
            }
            let c = (tri[0] + tri[1] + tri[2]) / 3.0;
            cent_lo = cent_lo.min(c);
            cent_hi = cent_hi.max(c);
        }
        let node_idx = self.nodes.len() as u32;
        let count = end - start;
        if count <= 8 {
            self.nodes.push(TriBvhNode {
                lo,
                hi,
                left: 0,
                right: 0,
                start: start as u32,
                count: count as u32,
            });
            return node_idx;
        }
        let span = (cent_hi - cent_lo).to_array();
        let axis = if span[0] >= span[1] && span[0] >= span[2] {
            0
        } else if span[1] >= span[2] {
            1
        } else {
            2
        };
        let mid = start + count / 2;
        self.tris[start..end].sort_unstable_by(|a, b| {
            let ca = (a[0].to_array()[axis] + a[1].to_array()[axis] + a[2].to_array()[axis]) / 3.0;
            let cb = (b[0].to_array()[axis] + b[1].to_array()[axis] + b[2].to_array()[axis]) / 3.0;
            ca.total_cmp(&cb)
                .then_with(|| compare_dvec3(&a[0], &b[0]))
                .then_with(|| compare_dvec3(&a[1], &b[1]))
                .then_with(|| compare_dvec3(&a[2], &b[2]))
        });
        self.nodes.push(TriBvhNode {
            lo,
            hi,
            left: 0,
            right: 0,
            start: start as u32,
            count: 0,
        });
        let left = self.build_node(start, mid);
        let right = self.build_node(mid, end);
        self.nodes[node_idx as usize].left = left;
        self.nodes[node_idx as usize].right = right;
        node_idx
    }

    fn dist_sq(&self, p: DVec3, stack: &mut Vec<u32>) -> f64 {
        if self.nodes.is_empty() {
            return 0.0;
        }
        let mut best_d2 = f64::MAX;
        stack.clear();
        stack.push(0u32);
        while let Some(idx) = stack.pop() {
            let node = &self.nodes[idx as usize];
            if box_dist_sq(p, node.lo, node.hi) >= best_d2 {
                continue;
            }
            if node.count > 0 {
                let s = node.start as usize;
                let e = s + node.count as usize;
                for &tri in &self.tris[s..e] {
                    let q = closest_point_on_triangle(p, tri);
                    let d2 = (q - p).length_squared();
                    if d2 < best_d2 {
                        best_d2 = d2;
                    }
                }
            } else {
                let l = &self.nodes[node.left as usize];
                let r = &self.nodes[node.right as usize];
                let dl = box_dist_sq(p, l.lo, l.hi);
                let dr = box_dist_sq(p, r.lo, r.hi);
                if dl <= dr {
                    if dr < best_d2 {
                        stack.push(node.right);
                    }
                    if dl < best_d2 {
                        stack.push(node.left);
                    }
                } else {
                    if dl < best_d2 {
                        stack.push(node.left);
                    }
                    if dr < best_d2 {
                        stack.push(node.right);
                    }
                }
            }
        }
        best_d2
    }
}

// --- Deterministic Stratified Sampling & Winding-Invariant Manifold Volume ---

#[derive(Default)]
struct ConcavityScratch {
    areas: Vec<f64>,
    samples: Vec<DVec3>,
    bvh_stack: Vec<u32>,
    combined_pts: Vec<DVec3>,
}

fn sample_tris_stratified_into(
    tris: &[[DVec3; 3]],
    budget: usize,
    areas: &mut Vec<f64>,
    samples: &mut Vec<DVec3>,
) {
    areas.clear();
    samples.clear();
    if tris.is_empty() || budget == 0 {
        return;
    }
    areas.reserve(tris.len());
    let mut total_area = 0.0;
    for &[a, b, c] in tris {
        let area = 0.5 * (b - a).cross(c - a).length();
        total_area += area;
        areas.push(total_area);
    }
    if total_area <= 0.0 || !total_area.is_finite() {
        return;
    }

    const BARY: [(f64, f64); 7] = [
        (1.0 / 3.0, 1.0 / 3.0),
        (0.6, 0.2),
        (0.2, 0.6),
        (0.2, 0.2),
        (0.45, 0.45),
        (0.45, 0.10),
        (0.10, 0.45),
    ];

    samples.reserve(budget);
    let step = total_area / budget as f64;
    let mut ti = 0usize;
    let mut face_hits = 0usize;
    let mut last_ti = usize::MAX;
    for k in 0..budget {
        let target = (k as f64 + 0.5) * step;
        while ti + 1 < areas.len() && areas[ti] < target {
            ti += 1;
        }
        if ti == last_ti {
            face_hits += 1;
        } else {
            face_hits = 0;
            last_ti = ti;
        }
        let (u, v) = BARY[face_hits % BARY.len()];
        let w = 1.0 - u - v;
        let [a, b, c] = tris[ti];
        samples.push(a * u + b * v + c * w);
    }
}

fn sample_tris_stratified(tris: &[[DVec3; 3]], budget: usize) -> Vec<DVec3> {
    let mut areas = Vec::new();
    let mut samples = Vec::new();
    sample_tris_stratified_into(tris, budget, &mut areas, &mut samples);
    samples
}

fn sample_indexed_stratified(mesh: &IndexedMesh, budget: usize) -> Vec<DVec3> {
    if mesh.tris.is_empty() || budget == 0 {
        return Vec::new();
    }
    let mut areas = Vec::with_capacity(mesh.tris.len());
    let mut total_area = 0.0;
    for &[ia, ib, ic] in &mesh.tris {
        let a = mesh.verts[ia as usize];
        let b = mesh.verts[ib as usize];
        let c = mesh.verts[ic as usize];
        let area = 0.5 * (b - a).cross(c - a).length();
        total_area += area;
        areas.push(total_area);
    }
    if total_area <= 0.0 || !total_area.is_finite() {
        return Vec::new();
    }
    let mut samples = Vec::with_capacity(budget);
    let step = total_area / budget as f64;
    let mut ti = 0usize;
    for k in 0..budget {
        let target = (k as f64 + 0.5) * step;
        while ti + 1 < areas.len() && areas[ti] < target {
            ti += 1;
        }
        let [ia, ib, ic] = mesh.tris[ti];
        samples.push(
            (mesh.verts[ia as usize] + mesh.verts[ib as usize] + mesh.verts[ic as usize]) / 3.0,
        );
    }
    samples
}

/// Fast `O(T log T)` winding-invariant enclosed volume of a closed orientable 2-manifold `IndexedMesh`.
fn closed_manifold_volume_indexed(mesh: &IndexedMesh) -> Option<f64> {
    let t_count = mesh.tris.len();
    if t_count < 4 {
        return None;
    }
    let mut edge_list: Vec<(u32, u32, u32, bool)> = Vec::with_capacity(t_count * 3);
    for (ti, &[a, b, c]) in mesh.tris.iter().enumerate() {
        let ti_u32 = ti as u32;
        for (u, v) in [(a, b), (b, c), (c, a)] {
            if u < v {
                edge_list.push((u, v, ti_u32, true));
            } else {
                edge_list.push((v, u, ti_u32, false));
            }
        }
    }
    edge_list.sort_unstable_by_key(|&(u, v, ti, _)| (u, v, ti));

    if !edge_list.len().is_multiple_of(2) {
        return None;
    }

    let mut adj: Vec<[(u32, bool); 3]> = vec![[(u32::MAX, false); 3]; t_count];
    let mut adj_len = vec![0u8; t_count];

    let mut idx = 0usize;
    while idx < edge_list.len() {
        let (u, v, t0, d0) = edge_list[idx];
        let (u1, v1, t1, d1) = edge_list[idx + 1];
        if u != u1 || v != v1 {
            return None; // Open boundary edge
        }
        if idx + 2 < edge_list.len() && edge_list[idx + 2].0 == u && edge_list[idx + 2].1 == v {
            return None; // Non-manifold edge (> 2 triangles)
        }
        let need_flip = d0 == d1;
        let l0 = adj_len[t0 as usize] as usize;
        let l1 = adj_len[t1 as usize] as usize;
        if l0 >= 3 || l1 >= 3 {
            return None;
        }
        adj[t0 as usize][l0] = (t1, need_flip);
        adj_len[t0 as usize] += 1;
        adj[t1 as usize][l1] = (t0, need_flip);
        adj_len[t1 as usize] += 1;
        idx += 2;
    }

    let mut orient = vec![0i8; t_count];
    let mut queue = Vec::with_capacity(t_count);
    let mut total_vol = 0.0;

    for start in 0..t_count {
        if orient[start] != 0 {
            continue;
        }
        orient[start] = 1;
        queue.clear();
        queue.push(start as u32);
        let mut head = 0;
        let origin = mesh.verts[mesh.tris[start][0] as usize];
        let mut comp_vol6 = 0.0;

        while head < queue.len() {
            let cur = queue[head] as usize;
            head += 1;
            let [ia, ib, ic] = mesh.tris[cur];
            let (va, vb, vc) = if orient[cur] > 0 {
                (
                    mesh.verts[ia as usize] - origin,
                    mesh.verts[ib as usize] - origin,
                    mesh.verts[ic as usize] - origin,
                )
            } else {
                (
                    mesh.verts[ia as usize] - origin,
                    mesh.verts[ic as usize] - origin,
                    mesh.verts[ib as usize] - origin,
                )
            };
            comp_vol6 += va.dot(vb.cross(vc));

            for &(nb, need_flip) in &adj[cur][..adj_len[cur] as usize] {
                let expected = if need_flip { -orient[cur] } else { orient[cur] };
                if orient[nb as usize] == 0 {
                    orient[nb as usize] = expected;
                    queue.push(nb);
                } else if orient[nb as usize] != expected {
                    return None;
                }
            }
        }
        total_vol += abs_f64(comp_vol6) / 6.0;
    }

    if total_vol.is_finite() && total_vol > 0.0 {
        Some(total_vol)
    } else {
        None
    }
}

/// Computes normalized boundary-preserving two-sided Hausdorff + `Rv` concavity in `[0, 1]`.
fn compute_part_concavity(
    mesh: &IndexedMesh,
    bvh: &TriBvh,
    hull: &F64Hull,
    global_diag: f64,
    sample_budget: usize,
    compute_rv: bool,
) -> f64 {
    if global_diag <= 0.0 || mesh.tris.is_empty() {
        return 0.0;
    }

    // 1. Forward Hausdorff: d(surface -> ∂CH) = max_{p in S} min_i (d_i - n_i · p).
    let mut max_fwd = 0.0;
    let stride = (mesh.verts.len() / sample_budget).max(1);
    for (idx, &p) in mesh.verts.iter().enumerate() {
        if idx % stride != 0 {
            continue;
        }
        let mut min_depth = f64::MAX;
        for &(n, d) in &hull.planes {
            let depth = d - n.dot(p);
            if depth < min_depth {
                min_depth = depth;
            }
        }
        if min_depth > max_fwd {
            max_fwd = min_depth;
        }
    }
    let surf_samples = sample_indexed_stratified(mesh, sample_budget);
    for &p in &surf_samples {
        let mut min_depth = f64::MAX;
        for &(n, d) in &hull.planes {
            let depth = d - n.dot(p);
            if depth < min_depth {
                min_depth = depth;
            }
        }
        if min_depth > max_fwd {
            max_fwd = min_depth;
        }
    }

    // 2. Reverse Hausdorff: d(∂CH -> surface) via cached TriBvh closest-point queries.
    let hull_samples = sample_tris_stratified(&hull.faces, sample_budget);
    let mut stack = Vec::with_capacity(32);
    let mut max_rev_sq = 0.0;
    for &q in &hull_samples {
        let d2 = bvh.dist_sq(q, &mut stack);
        if d2 > max_rev_sq && d2 < f64::MAX * 0.5 {
            max_rev_sq = d2;
        }
    }
    let max_rev = sqrt_f64(max_rev_sq);
    let d_h = max_f64(max_fwd, max_rev);
    let h_concavity = clamp_f64(d_h / global_diag, 0.0, 1.0);

    // 3. CoACD Rv volumetric concavity on closed orientable manifolds.
    let rv_concavity = if compute_rv && let Some(mesh_vol) = closed_manifold_volume_indexed(mesh) {
        let diff = max_f64(hull.volume - mesh_vol, 0.0);
        let rv = cbrt_f64(3.0 * diff / (4.0 * PI)) / global_diag;
        clamp_f64(rv, 0.0, 1.0)
    } else {
        0.0
    };

    max_f64(h_concavity, rv_concavity)
}

/// Zero-allocation pair concavity evaluation reusing cached BVHs and merge scratch buffers.
fn compute_pair_concavity(
    pa: &MeshPart,
    pb: &MeshPart,
    hull: &F64Hull,
    global_diag: f64,
    sample_budget: usize,
    scratch: &mut ConcavityScratch,
) -> f64 {
    if global_diag <= 0.0 {
        return 0.0;
    }
    let mut max_fwd = 0.0;
    let half_budget = (sample_budget / 2).max(1);
    for mesh in [&pa.mesh, &pb.mesh] {
        let stride = (mesh.verts.len() / half_budget).max(1);
        for (idx, &p) in mesh.verts.iter().enumerate() {
            if idx % stride != 0 {
                continue;
            }
            let mut min_depth = f64::MAX;
            for &(n, d) in &hull.planes {
                let depth = d - n.dot(p);
                if depth < min_depth {
                    min_depth = depth;
                }
            }
            if min_depth > max_fwd {
                max_fwd = min_depth;
            }
        }
    }

    sample_tris_stratified_into(
        &hull.faces,
        sample_budget,
        &mut scratch.areas,
        &mut scratch.samples,
    );
    let mut max_rev_sq = 0.0;
    for &q in &scratch.samples {
        let da = pa.bvh.dist_sq(q, &mut scratch.bvh_stack);
        let db = pb.bvh.dist_sq(q, &mut scratch.bvh_stack);
        let d2 = min_f64(da, db);
        if d2 > max_rev_sq && d2 < f64::MAX * 0.5 {
            max_rev_sq = d2;
        }
    }
    let d_h = max_f64(max_fwd, sqrt_f64(max_rev_sq));
    clamp_f64(d_h / global_diag, 0.0, 1.0)
}

// --- Hole-Aware 2D Boundary Loop Extraction & Ear-Clipping Capper (Indexed!) ---

fn plane_basis(normal: DVec3) -> (DVec3, DVec3) {
    let ax = abs_f64(normal.x);
    let ay = abs_f64(normal.y);
    let az = abs_f64(normal.z);
    let ref_axis = if ax <= ay && ax <= az {
        DVec3::X
    } else if ay <= az {
        DVec3::Y
    } else {
        DVec3::Z
    };
    let u = normal.cross(ref_axis).normalize_or_zero();
    let v = normal.cross(u).normalize_or_zero();
    (u, v)
}

#[inline]
fn cross2(a: [f64; 2], b: [f64; 2], c: [f64; 2]) -> f64 {
    (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])
}

fn poly_signed_area(ring: &[usize], pts: &[[f64; 2]]) -> f64 {
    let n = ring.len();
    if n < 3 {
        return 0.0;
    }
    let mut sum = 0.0;
    for i in 0..n {
        let a = pts[ring[i]];
        let b = pts[ring[(i + 1) % n]];
        sum += a[0] * b[1] - b[0] * a[1];
    }
    0.5 * sum
}

fn point_in_poly_2d(p: [f64; 2], ring: &[usize], pts: &[[f64; 2]]) -> bool {
    let mut inside = false;
    let n = ring.len();
    let mut j = n - 1;
    for i in 0..n {
        let pi = pts[ring[i]];
        let pj = pts[ring[j]];
        let cond = (pi[1] > p[1]) != (pj[1] > p[1]);
        if cond {
            let x_int = (pj[0] - pi[0]) * (p[1] - pi[1]) / (pj[1] - pi[1]) + pi[0];
            if p[0] < x_int {
                inside = !inside;
            }
        }
        j = i;
    }
    inside
}

fn point_in_tri_2d(p: [f64; 2], a: [f64; 2], b: [f64; 2], c: [f64; 2], eps: f64) -> bool {
    let c1 = cross2(a, b, p);
    let c2 = cross2(b, c, p);
    let c3 = cross2(c, a, p);
    c1 >= -eps && c2 >= -eps && c3 >= -eps
}

/// Bridges a CW hole ring into a CCW outer ring using Eberly's rightmost-vertex ray method.
fn bridge_hole(outer: &mut Vec<usize>, hole: &[usize], pts: &[[f64; 2]], scale: f64) -> bool {
    if outer.len() < 3 || hole.len() < 3 {
        return false;
    }
    let Some((h_idx, &m_vid)) = hole.iter().enumerate().max_by(|(_, a), (_, b)| {
        pts[**a][0]
            .total_cmp(&pts[**b][0])
            .then_with(|| pts[**a][1].total_cmp(&pts[**b][1]))
    }) else {
        return false;
    };
    let m = pts[m_vid];
    let eps = 1.0e-9 * scale;
    let area_eps = eps * eps;
    const T_EPS: f64 = 1.0e-9;

    let n = outer.len();
    let mut best_x = f64::MAX;
    let mut hit_edge: Option<(usize, usize)> = None;
    for i in 0..n {
        let j = (i + 1) % n;
        let a = pts[outer[i]];
        let b = pts[outer[j]];
        let min_y = min_f64(a[1], b[1]);
        let max_y = max_f64(a[1], b[1]);
        if m[1] < min_y - eps || m[1] > max_y + eps {
            continue;
        }
        let dy = b[1] - a[1];
        if abs_f64(dy) <= eps {
            let rx = max_f64(a[0], b[0]);
            let lx = min_f64(a[0], b[0]);
            if rx >= m[0] - eps {
                let x = max_f64(lx, m[0]);
                if x < best_x {
                    best_x = x;
                    hit_edge = Some((i, j));
                }
            }
            continue;
        }
        let t = (m[1] - a[1]) / dy;
        if !(-T_EPS..=1.0 + T_EPS).contains(&t) {
            continue;
        }
        let ix = a[0] + (b[0] - a[0]) * clamp_f64(t, 0.0, 1.0);
        if ix >= m[0] - eps && ix < best_x {
            best_x = ix;
            hit_edge = Some((i, j));
        }
    }

    let Some((ei, ej)) = hit_edge else {
        return false;
    };

    let i_pt = [best_x, m[1]];
    let mut p_pos = if pts[outer[ei]][0] >= pts[outer[ej]][0] {
        ei
    } else {
        ej
    };
    let p_pt = pts[outer[p_pos]];

    let mut best_cos = -2.0;
    let mut best_dist = f64::MAX;
    let mut override_pos: Option<usize> = None;

    let area_mip = cross2(m, i_pt, p_pt);
    if abs_f64(area_mip) > area_eps {
        let (ta, tb, tc) = if area_mip > 0.0 {
            (m, i_pt, p_pt)
        } else {
            (m, p_pt, i_pt)
        };
        for idx in 0..n {
            if idx == p_pos {
                continue;
            }
            let prev = pts[outer[(idx + n - 1) % n]];
            let curr = pts[outer[idx]];
            let next = pts[outer[(idx + 1) % n]];
            if cross2(prev, curr, next) >= area_eps {
                continue;
            }
            if !point_in_tri_2d(curr, ta, tb, tc, area_eps) {
                continue;
            }
            let dx = curr[0] - m[0];
            let dy = curr[1] - m[1];
            let d2 = dx * dx + dy * dy;
            if d2 <= area_eps {
                continue;
            }
            let cos_ang = dx / sqrt_f64(d2);
            if cos_ang > best_cos + 1.0e-12
                || (abs_f64(cos_ang - best_cos) <= 1.0e-12 && d2 < best_dist)
            {
                best_cos = cos_ang;
                best_dist = d2;
                override_pos = Some(idx);
            }
        }
    }
    if let Some(ov) = override_pos {
        p_pos = ov;
    }

    let mut merged = Vec::with_capacity(outer.len() + hole.len() + 2);
    merged.extend_from_slice(&outer[..=p_pos]);
    for k in 0..=hole.len() {
        merged.push(hole[(h_idx + k) % hole.len()]);
    }
    merged.extend_from_slice(&outer[p_pos..]);
    *outer = merged;
    true
}

/// Reflex-aware ear-clipping triangulator (`O(M)` on convex loops, `O(M * R)` on general loops).
fn ear_clip_indexed(
    ring: Vec<usize>,
    pts2: &[[f64; 2]],
    global_ids: &[u32],
    verts: &[DVec3],
    scale: f64,
    out_tris: &mut Vec<[u32; 3]>,
) {
    let n0 = ring.len();
    if n0 < 3 {
        return;
    }
    let area_eps = 1.0e-12 * scale * scale;
    let area_eps_sq = area_eps * area_eps;
    let dist_eps_sq = (1.0e-9 * scale) * (1.0e-9 * scale);
    let denom_floor = 1.0e-30 * scale * scale;

    // Doubly-linked circular list over `0..n0` for O(1) ear removal and reflex maintenance.
    let mut prev_of: Vec<usize> = (0..n0)
        .map(|i| if i == 0 { n0 - 1 } else { i - 1 })
        .collect();
    let mut next_of: Vec<usize> = (0..n0)
        .map(|i| if i + 1 == n0 { 0 } else { i + 1 })
        .collect();

    // Dense reflex-slot set (`cross2 <= area_eps`) with O(1) insert/remove.
    let mut reflex_slots: Vec<usize> = Vec::new();
    let mut reflex_pos: Vec<usize> = vec![usize::MAX; n0];

    let is_slot_reflex = |slot: usize, prev_of: &[usize], next_of: &[usize]| -> bool {
        let p = ring[prev_of[slot]];
        let c = ring[slot];
        let n = ring[next_of[slot]];
        p == c || c == n || p == n || cross2(pts2[p], pts2[c], pts2[n]) <= area_eps
    };

    let set_reflex =
        |slot: usize, now_reflex: bool, reflex_slots: &mut Vec<usize>, reflex_pos: &mut [usize]| {
            let cur_pos = reflex_pos[slot];
            if now_reflex {
                if cur_pos == usize::MAX {
                    reflex_pos[slot] = reflex_slots.len();
                    reflex_slots.push(slot);
                }
            } else if cur_pos != usize::MAX {
                if let Some(last_slot) = reflex_slots.pop()
                    && cur_pos < reflex_slots.len()
                {
                    reflex_slots[cur_pos] = last_slot;
                    reflex_pos[last_slot] = cur_pos;
                }
                reflex_pos[slot] = usize::MAX;
            }
        };

    for slot in 0..n0 {
        if is_slot_reflex(slot, &prev_of, &next_of) {
            set_reflex(slot, true, &mut reflex_slots, &mut reflex_pos);
        }
    }

    let remove_slot = |slot: usize,
                       prev_of: &mut [usize],
                       next_of: &mut [usize],
                       reflex_slots: &mut Vec<usize>,
                       reflex_pos: &mut [usize]|
     -> (usize, usize) {
        let p = prev_of[slot];
        let n = next_of[slot];
        next_of[p] = n;
        prev_of[n] = p;
        set_reflex(slot, false, reflex_slots, reflex_pos);
        let p_ref = is_slot_reflex(p, prev_of, next_of);
        set_reflex(p, p_ref, reflex_slots, reflex_pos);
        let n_ref = is_slot_reflex(n, prev_of, next_of);
        set_reflex(n, n_ref, reflex_slots, reflex_pos);
        (p, n)
    };

    let mut remaining = n0;
    let mut cursor = 0usize;
    let max_iters = n0.saturating_mul(2).saturating_add(16);
    let mut iters = 0usize;
    const HIGH_QUALITY_EAR: f64 = 0.05;
    const WINDOW_AFTER_FOUND: usize = 8;

    while remaining > 3 && iters < max_iters {
        iters += 1;

        let mut best_ear: Option<(f64, usize)> = None;
        let mut degenerated = false;
        let mut cur = cursor;
        let mut steps_after_found = 0usize;
        let scan_limit = remaining;

        for _ in 0..scan_limit {
            let p_slot = prev_of[cur];
            let n_slot = next_of[cur];
            let prev = ring[p_slot];
            let curr = ring[cur];
            let next = ring[n_slot];

            if prev == curr || curr == next || prev == next {
                let (_, next_after) = remove_slot(
                    cur,
                    &mut prev_of,
                    &mut next_of,
                    &mut reflex_slots,
                    &mut reflex_pos,
                );
                remaining -= 1;
                cursor = next_after;
                degenerated = true;
                break;
            }

            if reflex_pos[cur] == usize::MAX {
                let a = pts2[prev];
                let b = pts2[curr];
                let c = pts2[next];
                let area2 = cross2(a, b, c);
                if area2 > area_eps {
                    let mut contains_reflex = false;
                    for &r_slot in &reflex_slots {
                        if r_slot == p_slot || r_slot == cur || r_slot == n_slot {
                            continue;
                        }
                        let r_vid = ring[r_slot];
                        if r_vid == prev || r_vid == curr || r_vid == next {
                            continue;
                        }
                        let p = pts2[r_vid];
                        if (p[0] - a[0]) * (p[0] - a[0]) + (p[1] - a[1]) * (p[1] - a[1])
                            <= dist_eps_sq
                            || (p[0] - b[0]) * (p[0] - b[0]) + (p[1] - b[1]) * (p[1] - b[1])
                                <= dist_eps_sq
                            || (p[0] - c[0]) * (p[0] - c[0]) + (p[1] - c[1]) * (p[1] - c[1])
                                <= dist_eps_sq
                        {
                            continue;
                        }
                        if point_in_tri_2d(p, a, b, c, area_eps) {
                            contains_reflex = true;
                            break;
                        }
                    }

                    if !contains_reflex {
                        let ab2 = (b[0] - a[0]) * (b[0] - a[0]) + (b[1] - a[1]) * (b[1] - a[1]);
                        let bc2 = (c[0] - b[0]) * (c[0] - b[0]) + (c[1] - b[1]) * (c[1] - b[1]);
                        let ca2 = (a[0] - c[0]) * (a[0] - c[0]) + (a[1] - c[1]) * (a[1] - c[1]);
                        let quality = area2 / max_f64(ab2 + bc2 + ca2, denom_floor);
                        if best_ear.is_none_or(|(bq, _)| quality > bq) {
                            best_ear = Some((quality, cur));
                        }
                        if reflex_slots.is_empty() || quality >= HIGH_QUALITY_EAR {
                            break;
                        }
                    }
                }
            }

            if best_ear.is_some() {
                steps_after_found += 1;
                if steps_after_found >= WINDOW_AFTER_FOUND {
                    break;
                }
            }
            cur = n_slot;
        }

        if degenerated {
            continue;
        }

        if let Some((_, ear_slot)) = best_ear {
            let p_slot = prev_of[ear_slot];
            let n_slot = next_of[ear_slot];
            let g0 = global_ids[ring[p_slot]];
            let g1 = global_ids[ring[ear_slot]];
            let g2 = global_ids[ring[n_slot]];
            if g0 != g1
                && g1 != g2
                && g2 != g0
                && tri_area_sq(verts[g0 as usize], verts[g1 as usize], verts[g2 as usize])
                    > area_eps_sq
            {
                out_tris.push(sort_tri_ids([g0, g1, g2]));
            }
            let (_, next_after) = remove_slot(
                ear_slot,
                &mut prev_of,
                &mut next_of,
                &mut reflex_slots,
                &mut reflex_pos,
            );
            remaining -= 1;
            // Advance by two slots to clip alternating ears around smooth curves.
            cursor = next_of[next_after];
        } else {
            let mut drop_slot = cursor;
            let mut best_abs = f64::MAX;
            let mut s = cursor;
            for _ in 0..remaining {
                let p = pts2[ring[prev_of[s]]];
                let c = pts2[ring[s]];
                let n = pts2[ring[next_of[s]]];
                let a2 = abs_f64(cross2(p, c, n));
                if a2 < best_abs {
                    best_abs = a2;
                    drop_slot = s;
                }
                s = next_of[s];
            }
            let (_, next_after) = remove_slot(
                drop_slot,
                &mut prev_of,
                &mut next_of,
                &mut reflex_slots,
                &mut reflex_pos,
            );
            remaining -= 1;
            cursor = next_after;
        }
    }

    if remaining == 3 {
        let s0 = cursor;
        let s1 = next_of[s0];
        let s2 = next_of[s1];
        let g0 = global_ids[ring[s0]];
        let g1 = global_ids[ring[s1]];
        let g2 = global_ids[ring[s2]];
        if g0 != g1
            && g1 != g2
            && g2 != g0
            && tri_area_sq(verts[g0 as usize], verts[g1 as usize], verts[g2 as usize]) > area_eps_sq
        {
            out_tris.push(sort_tri_ids([g0, g1, g2]));
        }
    }
}

/// Fast indexed cross-section capper: scans ONLY edges with both endpoints on the cut plane!
fn cap_open_plane_boundary_indexed(
    side_tris: &[([u32; 3], bool)],
    verts: &[DVec3],
    on_plane: &[bool],
    normal: DVec3,
    extent: f64,
) -> Vec<[u32; 3]> {
    if side_tris.is_empty() {
        return Vec::new();
    }
    let mut plane_edge_counts: BTreeMap<(u32, u32), u32> = BTreeMap::new();
    for &([a, b, c], _) in side_tris {
        let pa = on_plane[a as usize];
        let pb = on_plane[b as usize];
        let pc = on_plane[c as usize];
        if pa && pb && a != b {
            let key = if a < b { (a, b) } else { (b, a) };
            *plane_edge_counts.entry(key).or_insert(0) += 1;
        }
        if pb && pc && b != c {
            let key = if b < c { (b, c) } else { (c, b) };
            *plane_edge_counts.entry(key).or_insert(0) += 1;
        }
        if pc && pa && c != a {
            let key = if c < a { (c, a) } else { (a, c) };
            *plane_edge_counts.entry(key).or_insert(0) += 1;
        }
    }

    let mut adj: BTreeMap<u32, Vec<u32>> = BTreeMap::new();
    for (&(u, v), &cnt) in &plane_edge_counts {
        if cnt == 1 {
            adj.entry(u).or_default().push(v);
            adj.entry(v).or_default().push(u);
        }
    }
    if adj.len() < 3 {
        return Vec::new();
    }

    let global_ids: Vec<u32> = adj.keys().copied().collect();
    let mut global_to_local: BTreeMap<u32, usize> = BTreeMap::new();
    for (li, &gid) in global_ids.iter().enumerate() {
        global_to_local.insert(gid, li);
    }

    let (u_axis, v_axis) = plane_basis(normal);
    let pts2: Vec<[f64; 2]> = global_ids
        .iter()
        .map(|&gid| {
            let p = verts[gid as usize];
            [p.dot(u_axis), p.dot(v_axis)]
        })
        .collect();

    let mut visited = vec![false; global_ids.len()];
    let mut loops: Vec<(Vec<usize>, f64)> = Vec::new();
    let min_area = 1.0e-10 * extent * extent;

    for (start_local, &start_gid) in global_ids.iter().enumerate() {
        if visited[start_local] {
            continue;
        }
        if adj.get(&start_gid).is_none_or(|nbs| nbs.len() != 2) {
            continue;
        }
        let mut ring = Vec::new();
        let mut prev_gid = u32::MAX;
        let mut cur_gid = start_gid;
        let mut closed = false;
        let max_steps = global_ids.len() + 2;
        for _ in 0..max_steps {
            let Some(nbs) = adj.get(&cur_gid) else {
                break;
            };
            if nbs.len() != 2 {
                break;
            }
            let cur_local = global_to_local[&cur_gid];
            ring.push(cur_local);
            visited[cur_local] = true;
            let next_gid = if nbs[0] == prev_gid { nbs[1] } else { nbs[0] };
            if next_gid == start_gid {
                closed = true;
                break;
            }
            let next_local = global_to_local[&next_gid];
            if visited[next_local] {
                break;
            }
            prev_gid = cur_gid;
            cur_gid = next_gid;
        }
        if !closed || ring.len() < 3 {
            continue;
        }
        let area = poly_signed_area(&ring, &pts2);
        if abs_f64(area) <= min_area {
            continue;
        }
        if area < 0.0 {
            ring.reverse();
        }
        loops.push((ring, abs_f64(area)));
    }

    if loops.is_empty() {
        return Vec::new();
    }

    let m = loops.len();
    let mut parents: Vec<Vec<usize>> = vec![Vec::new(); m];
    for i in 0..m {
        let probe = pts2[loops[i].0[0]];
        for j in 0..m {
            if i != j && loops[j].1 > loops[i].1 && point_in_poly_2d(probe, &loops[j].0, &pts2) {
                parents[i].push(j);
            }
        }
    }

    let mut outer_holes: BTreeMap<usize, Vec<usize>> = BTreeMap::new();
    for i in 0..m {
        let depth = parents[i].len();
        if depth.is_multiple_of(2) {
            outer_holes.entry(i).or_default();
        } else if let Some(&parent) = parents[i]
            .iter()
            .filter(|&&p| parents[p].len() + 1 == depth)
            .min_by(|&&a, &&b| loops[a].1.total_cmp(&loops[b].1).then(a.cmp(&b)))
        {
            outer_holes.entry(parent).or_default().push(i);
        }
    }

    let mut cap_tris = Vec::new();
    for (outer_idx, mut hole_indices) in outer_holes {
        let mut poly = loops[outer_idx].0.clone();
        hole_indices.sort_unstable_by(|&a, &b| {
            let max_u = |li: usize| {
                loops[li]
                    .0
                    .iter()
                    .map(|&v| pts2[v][0])
                    .fold(f64::NEG_INFINITY, max_f64)
            };
            max_u(b).total_cmp(&max_u(a)).then(a.cmp(&b))
        });

        let mut bridge_ok = true;
        for h_idx in hole_indices {
            let mut hole = loops[h_idx].0.clone();
            hole.reverse();
            if !bridge_hole(&mut poly, &hole, &pts2, extent) {
                bridge_ok = false;
                break;
            }
        }
        if bridge_ok {
            ear_clip_indexed(poly, &pts2, &global_ids, verts, extent, &mut cap_tris);
        }
    }

    cap_tris
}

// --- Exact Indexed 3D Triangle-Plane Clipping & Coplanar Patch Routing ---

fn route_coplanar_indexed(
    coplanar: &[([u32; 3], bool)],
    neg_tris: &mut Vec<([u32; 3], bool)>,
    pos_tris: &mut Vec<([u32; 3], bool)>,
    on_plane: &[bool],
) {
    if coplanar.is_empty() {
        return;
    }

    let collect_plane_edges = |tris: &[([u32; 3], bool)]| -> (BTreeSet<(u32, u32)>, BTreeSet<u32>) {
        let mut edges = BTreeSet::new();
        let mut vset = BTreeSet::new();
        for &([a, b, c], _) in tris {
            let pa = on_plane[a as usize];
            let pb = on_plane[b as usize];
            let pc = on_plane[c as usize];
            if pa {
                vset.insert(a);
            }
            if pb {
                vset.insert(b);
            }
            if pc {
                vset.insert(c);
            }
            if pa && pb && a != b {
                edges.insert(if a < b { (a, b) } else { (b, a) });
            }
            if pb && pc && b != c {
                edges.insert(if b < c { (b, c) } else { (c, b) });
            }
            if pc && pa && c != a {
                edges.insert(if c < a { (c, a) } else { (a, c) });
            }
        }
        (edges, vset)
    };

    let (neg_edges, neg_verts) = collect_plane_edges(neg_tris);
    let (pos_edges, pos_verts) = collect_plane_edges(pos_tris);

    let mut edge_to_cop: BTreeMap<(u32, u32), Vec<usize>> = BTreeMap::new();
    for (t, &([a, b, c], _)) in coplanar.iter().enumerate() {
        for (u, v) in [(a, b), (b, c), (c, a)] {
            if u != v {
                let key = if u < v { (u, v) } else { (v, u) };
                edge_to_cop.entry(key).or_default().push(t);
            }
        }
    }

    let mut dsu = Dsu::new(coplanar.len());
    for ts in edge_to_cop.values() {
        for w in ts.windows(2) {
            dsu.union(w[0] as u32, w[1] as u32);
        }
    }
    let mut patches: BTreeMap<u32, Vec<usize>> = BTreeMap::new();
    for t in 0..coplanar.len() {
        patches.entry(dsu.find(t as u32)).or_default().push(t);
    }

    for patch_tris in patches.into_values() {
        let mut edge_cnt: BTreeMap<(u32, u32), u32> = BTreeMap::new();
        let mut patch_verts = BTreeSet::new();
        for &t in &patch_tris {
            let [a, b, c] = coplanar[t].0;
            patch_verts.insert(a);
            patch_verts.insert(b);
            patch_verts.insert(c);
            for (u, v) in [(a, b), (b, c), (c, a)] {
                if u != v {
                    let key = if u < v { (u, v) } else { (v, u) };
                    *edge_cnt.entry(key).or_insert(0) += 1;
                }
            }
        }

        let mut neg_hits = 0usize;
        let mut pos_hits = 0usize;
        let mut neg_only = 0usize;
        let mut pos_only = 0usize;
        for (&e, &cnt) in &edge_cnt {
            if cnt != 1 {
                continue;
            }
            let in_n = neg_edges.contains(&e);
            let in_p = pos_edges.contains(&e);
            if in_n {
                neg_hits += 1;
                if !in_p {
                    neg_only += 1;
                }
            }
            if in_p {
                pos_hits += 1;
                if !in_n {
                    pos_only += 1;
                }
            }
        }

        let (to_neg, to_pos) = if neg_hits > 0 && pos_hits == 0 {
            (true, false)
        } else if pos_hits > 0 && neg_hits == 0 {
            (false, true)
        } else if neg_hits > 0 && pos_hits > 0 {
            if neg_only > 0 && pos_only == 0 {
                (true, false)
            } else if pos_only > 0 && neg_only == 0 {
                (false, true)
            } else if neg_hits > pos_hits {
                (true, false)
            } else if pos_hits > neg_hits {
                (false, true)
            } else {
                (true, true)
            }
        } else {
            let all_in_neg = patch_verts.iter().all(|v| neg_verts.contains(v));
            let all_in_pos = patch_verts.iter().all(|v| pos_verts.contains(v));
            (all_in_neg, all_in_pos)
        };

        for &t in &patch_tris {
            if to_neg {
                neg_tris.push(coplanar[t]);
            }
            if to_pos {
                pos_tris.push(coplanar[t]);
            }
        }
    }
}

/// Zero-welding indexed 3D triangle-plane clipper + coplanar router + hole-aware capper + component splitter.
fn clip_and_split_indexed(
    mesh: &IndexedMesh,
    normal: DVec3,
    offset: f64,
    extent: f64,
    cap_boundaries: bool,
) -> Option<(Vec<IndexedMesh>, Vec<IndexedMesh>)> {
    let eps = CUT_EPS * extent;
    let mut dists = Vec::with_capacity(mesh.verts.len());
    let mut any_neg = false;
    let mut any_pos = false;
    for &v in &mesh.verts {
        let d = normal.dot(v) - offset;
        if d < -eps {
            any_neg = true;
        } else if d > eps {
            any_pos = true;
        }
        dists.push(d);
    }
    if !any_neg || !any_pos {
        return None;
    }

    let mut cut_verts = mesh.verts.clone();
    let mut on_plane: Vec<bool> = dists.iter().map(|&d| abs_f64(d) <= eps).collect();
    let mut edge_cuts: BTreeMap<(u32, u32), u32> = BTreeMap::new();

    let mut neg_tris: Vec<([u32; 3], bool)> = Vec::with_capacity(mesh.tris.len() / 2 + 8);
    let mut pos_tris: Vec<([u32; 3], bool)> = Vec::with_capacity(mesh.tris.len() / 2 + 8);
    let mut coplanar: Vec<([u32; 3], bool)> = Vec::new();
    // `tri_area_sq` has dimension length^4 (area^2), so compare against `area_eps^2`.
    let area_eps = eps * eps;
    let area_eps_sq = area_eps * area_eps;

    let mut get_cut =
        |u: u32, v: u32, cut_verts: &mut Vec<DVec3>, on_plane: &mut Vec<bool>| -> u32 {
            let key = if u < v { (u, v) } else { (v, u) };
            let du = dists[key.0 as usize];
            let dv = dists[key.1 as usize];
            // Short-circuit endpoints already on the cut plane so indexed topology never cracks.
            if abs_f64(du) <= eps {
                return key.0;
            }
            if abs_f64(dv) <= eps {
                return key.1;
            }
            if let Some(&id) = edge_cuts.get(&key) {
                return id;
            }
            let t = clamp_f64(du / (du - dv), 0.0, 1.0);
            let p = canonical_dvec3(
                cut_verts[key.0 as usize]
                    + (cut_verts[key.1 as usize] - cut_verts[key.0 as usize]) * t,
            );
            let id = cut_verts.len() as u32;
            cut_verts.push(p);
            on_plane.push(true);
            edge_cuts.insert(key, id);
            id
        };

    for (&[i0, i1, i2], &tri_is_cap) in mesh.tris.iter().zip(&mesh.is_cap) {
        let d0 = dists[i0 as usize];
        let d1 = dists[i1 as usize];
        let d2 = dists[i2 as usize];
        let min_d = min_f64(d0, min_f64(d1, d2));
        let max_d = max_f64(d0, max_f64(d1, d2));

        if max_d <= eps && min_d >= -eps {
            coplanar.push(([i0, i1, i2], tri_is_cap));
        } else if max_d <= eps {
            neg_tris.push(([i0, i1, i2], tri_is_cap));
        } else if min_d >= -eps {
            pos_tris.push(([i0, i1, i2], tri_is_cap));
        } else {
            let tri = [i0, i1, i2];
            let td = [d0, d1, d2];
            for keep_neg in [true, false] {
                let mut poly = [0u32; 4];
                let mut len = 0usize;
                let mut push_id = |vid: u32| {
                    if len < 4 && (len == 0 || poly[len - 1] != vid) {
                        poly[len] = vid;
                        len += 1;
                    }
                };
                for k in 0..3 {
                    let nk = (k + 1) % 3;
                    let u = tri[k];
                    let v = tri[nk];
                    let du = if keep_neg { td[k] } else { -td[k] };
                    let dv = if keep_neg { td[nk] } else { -td[nk] };
                    let u_in = du <= eps;
                    let v_in = dv <= eps;
                    if u_in {
                        push_id(u);
                        if !v_in {
                            let mid = get_cut(u, v, &mut cut_verts, &mut on_plane);
                            push_id(mid);
                        }
                    } else if v_in {
                        let mid = get_cut(u, v, &mut cut_verts, &mut on_plane);
                        push_id(mid);
                    }
                }
                if len >= 2 && poly[0] == poly[len - 1] {
                    len -= 1;
                }
                let dst = if keep_neg {
                    &mut neg_tris
                } else {
                    &mut pos_tris
                };
                if len == 3 {
                    if poly[0] != poly[1]
                        && poly[1] != poly[2]
                        && poly[2] != poly[0]
                        && tri_area_sq(
                            cut_verts[poly[0] as usize],
                            cut_verts[poly[1] as usize],
                            cut_verts[poly[2] as usize],
                        ) > area_eps_sq
                    {
                        dst.push((sort_tri_ids([poly[0], poly[1], poly[2]]), tri_is_cap));
                    }
                } else if len == 4 {
                    let d02 = (cut_verts[poly[2] as usize] - cut_verts[poly[0] as usize])
                        .length_squared();
                    let d13 = (cut_verts[poly[3] as usize] - cut_verts[poly[1] as usize])
                        .length_squared();
                    let pair = if d02 <= d13 {
                        [[poly[0], poly[1], poly[2]], [poly[0], poly[2], poly[3]]]
                    } else {
                        [[poly[0], poly[1], poly[3]], [poly[1], poly[2], poly[3]]]
                    };
                    for [a, b, c] in pair {
                        if a != b
                            && b != c
                            && c != a
                            && tri_area_sq(
                                cut_verts[a as usize],
                                cut_verts[b as usize],
                                cut_verts[c as usize],
                            ) > area_eps_sq
                        {
                            dst.push((sort_tri_ids([a, b, c]), tri_is_cap));
                        }
                    }
                }
            }
        }
    }

    if neg_tris.is_empty() || pos_tris.is_empty() {
        return None;
    }

    route_coplanar_indexed(&coplanar, &mut neg_tris, &mut pos_tris, &on_plane);

    if cap_boundaries {
        let neg_caps =
            cap_open_plane_boundary_indexed(&neg_tris, &cut_verts, &on_plane, normal, extent);
        let pos_caps =
            cap_open_plane_boundary_indexed(&pos_tris, &cut_verts, &on_plane, normal, extent);
        neg_tris.extend(neg_caps.into_iter().map(|t| (t, true)));
        pos_tris.extend(pos_caps.into_iter().map(|t| (t, true)));
    }

    let neg_comps = extract_indexed_components(&cut_verts, &neg_tris);
    let pos_comps = extract_indexed_components(&cut_verts, &pos_tris);
    if neg_comps.is_empty() || pos_comps.is_empty() {
        return None;
    }
    Some((neg_comps, pos_comps))
}

// --- MeshPart & Candidate Split Planes ---

#[derive(Clone)]
struct MeshPart {
    mesh: IndexedMesh,
    bvh: Arc<TriBvh>,
    aabb: (DVec3, DVec3),
    hull_verts: Vec<DVec3>,
    hull_volume: f64,
    concavity: f64,
    depth: u32,
}

impl MeshPart {
    fn from_hull(
        mesh: IndexedMesh,
        aabb: (DVec3, DVec3),
        hull: F64Hull,
        depth: u32,
        global_diag: f64,
        sample_budget: usize,
        compute_rv: bool,
    ) -> Self {
        let bvh = Arc::new(TriBvh::build(&mesh));
        let concavity =
            compute_part_concavity(&mesh, &bvh, &hull, global_diag, sample_budget, compute_rv);
        Self {
            mesh,
            bvh,
            aabb,
            hull_verts: hull.verts,
            hull_volume: hull.volume,
            concavity,
            depth,
        }
    }

    fn try_build(
        mesh: IndexedMesh,
        depth: u32,
        global_diag: f64,
        sample_budget: usize,
        hull_vert_cap: usize,
        compute_rv: bool,
    ) -> Result<Self, IndexedMesh> {
        if mesh.tris.is_empty() || mesh.verts.len() < 4 {
            return Err(mesh);
        }
        let aabb = mesh.aabb();
        let Some(hull) = F64Hull::from_unique_sorted(&mesh.verts, hull_vert_cap) else {
            return Err(mesh);
        };
        Ok(Self::from_hull(
            mesh,
            aabb,
            hull,
            depth,
            global_diag,
            sample_budget,
            compute_rv,
        ))
    }

    fn build(
        mesh: IndexedMesh,
        depth: u32,
        global_diag: f64,
        sample_budget: usize,
        hull_vert_cap: usize,
        compute_rv: bool,
    ) -> Option<Self> {
        Self::try_build(
            mesh,
            depth,
            global_diag,
            sample_budget,
            hull_vert_cap,
            compute_rv,
        )
        .ok()
    }

    /// Builds a `MeshPart`, falling back to a conservative AABB `F64Hull` when extreme
    /// aspect ratios fail `F64Hull::from_unique_sorted`'s cubic volume ratio check.
    fn build_with_aabb_fallback(
        mesh: IndexedMesh,
        depth: u32,
        global_diag: f64,
        sample_budget: usize,
        hull_vert_cap: usize,
        compute_rv: bool,
    ) -> Option<Self> {
        match Self::try_build(
            mesh,
            depth,
            global_diag,
            sample_budget,
            hull_vert_cap,
            compute_rv,
        ) {
            Ok(part) => Some(part),
            Err(mesh) => {
                if mesh.tris.is_empty() || mesh.verts.len() < 4 {
                    return None;
                }
                let aabb = mesh.aabb();
                let hull = F64Hull::from_aabb_fallback(aabb.0, aabb.1)?;
                Some(Self::from_hull(
                    mesh,
                    aabb,
                    hull,
                    depth,
                    global_diag,
                    sample_budget,
                    compute_rv,
                ))
            }
        }
    }

    #[inline]
    fn canonical_key(&self) -> DVec3 {
        self.mesh.min_vertex()
    }
}

/// Builds `MeshPart`s from `comps` without ever silently dropping non-empty components.
///
/// Any unbuildable flat/thin component is absorbed into the nearest buildable sibling (or all
/// unbuildable components are combined together if none builds alone). Returns `None` if any
/// geometry still cannot be enclosed in a 3D hull.
fn build_parts_retaining_all(
    comps: Vec<IndexedMesh>,
    depth_at: impl Fn(usize) -> u32,
    global_diag: f64,
    sample_budget: usize,
    hull_vert_cap: usize,
    compute_rv: bool,
    allow_aabb_fallback: bool,
) -> Option<Vec<MeshPart>> {
    let mut buildable: Vec<MeshPart> = Vec::with_capacity(comps.len());
    let mut unbuildable: Vec<IndexedMesh> = Vec::new();

    for (i, comp) in comps.into_iter().enumerate() {
        if comp.tris.is_empty() {
            continue;
        }
        match MeshPart::try_build(
            comp,
            depth_at(i),
            global_diag,
            sample_budget,
            hull_vert_cap,
            compute_rv,
        ) {
            Ok(part) => buildable.push(part),
            Err(mesh) => unbuildable.push(mesh),
        }
    }

    let rebuild = |mesh: IndexedMesh, depth: u32| -> Option<MeshPart> {
        if allow_aabb_fallback {
            MeshPart::build_with_aabb_fallback(
                mesh,
                depth,
                global_diag,
                sample_budget,
                hull_vert_cap,
                compute_rv,
            )
        } else {
            MeshPart::build(
                mesh,
                depth,
                global_diag,
                sample_budget,
                hull_vert_cap,
                compute_rv,
            )
        }
    };

    if buildable.is_empty() {
        if unbuildable.is_empty() {
            return None;
        }
        let mut iter = unbuildable.into_iter();
        let mut combined = iter.next()?;
        for extra in iter {
            combined = merge_two_indexed(&combined, &extra);
        }
        return Some(vec![rebuild(combined, depth_at(0))?]);
    }

    for extra in unbuildable {
        let extra_aabb = extra.aabb();
        let mut order: Vec<(u64, usize)> = buildable
            .iter()
            .enumerate()
            .map(|(i, p)| (aabb_dist_sq_dvec3(p.aabb, extra_aabb).to_bits(), i))
            .collect();
        order.sort_unstable();

        let mut absorbed = false;
        for (_, idx) in order {
            let combined = merge_two_indexed(&buildable[idx].mesh, &extra);
            if let Some(rebuilt) = rebuild(combined, buildable[idx].depth) {
                buildable[idx] = rebuilt;
                absorbed = true;
                break;
            }
        }
        if !absorbed {
            return None;
        }
    }

    Some(buildable)
}

#[derive(Clone, Copy)]
struct CutPlane {
    normal: DVec3,
    offset: f64,
    priority: u8, // 0 = exact interior face plane, 1 = midplane, 2 = quantile
}

fn candidate_planes_for_part(mesh: &IndexedMesh, extent: f64) -> Vec<CutPlane> {
    let mut dirs: Vec<DVec3> = Vec::with_capacity(8);
    dirs.push(DVec3::X);
    dirs.push(DVec3::Y);
    dirs.push(DVec3::Z);

    let dtris: Vec<[DVec3; 3]> = mesh
        .tris
        .iter()
        .map(|&[a, b, c]| {
            [
                mesh.verts[a as usize],
                mesh.verts[b as usize],
                mesh.verts[c as usize],
            ]
        })
        .collect();
    let basis = pca::from_dvec3_triangles(&dtris);
    let mut push_dir = |dir: DVec3| {
        let n = dir.normalize_or_zero();
        if n.length_squared() <= 0.0 {
            return;
        }
        let a = [abs_f64(n.x), abs_f64(n.y), abs_f64(n.z)];
        let lead = if a[0] >= a[1] && a[0] >= a[2] {
            n.x
        } else if a[1] >= a[2] {
            n.y
        } else {
            n.z
        };
        let cn = if lead < 0.0 { -n } else { n };
        if dirs.iter().any(|&d| abs_f64(d.dot(cn)) > 1.0 - 1.0e-10) {
            return;
        }
        dirs.push(cn);
    };

    // Equal principal moments do not define a stable in-plane direction. Project
    // the coordinate axes onto that eigenspace instead of amplifying f32 noise.
    let mut axes = basis.axes;
    for (i, j, k) in [(0, 1, 2), (1, 2, 0)] {
        if abs_f64(basis.values[i] - basis.values[j]) <= 1.0e-6 * basis.values[0] {
            let n = axes[k];
            let seed = if abs_f64(n.x) < 0.9 {
                DVec3::X
            } else {
                DVec3::Y
            };
            axes[i] = (seed - n * seed.dot(n)).normalize_or_zero();
            axes[j] = n.cross(axes[i]);
            break;
        }
    }
    for dir in axes {
        push_dir(dir);
    }
    // Add 45° diagonal bisectors when eigenvalues tie (symmetric torus / bowl / X-cross).
    for (i, j) in [(0, 1), (0, 2), (1, 2)] {
        let va = basis.values[i];
        let vb = basis.values[j];
        let mx = max_f64(abs_f64(va), abs_f64(vb));
        if mx > 0.0 && abs_f64(va - vb) <= 0.15 * mx {
            push_dir((axes[i] + axes[j]) * FRAC_1_SQRT_2);
            push_dir((axes[i] - axes[j]) * FRAC_1_SQRT_2);
        }
    }

    let mut out: Vec<CutPlane> = Vec::with_capacity(28);
    let min_span = 1.0e-4 * extent;

    // Actual flat faces remain available after a rotation, even when the
    // principal axes of a partially cut component no longer follow its walls.
    let area_sum: f64 = dtris
        .iter()
        .map(|&[a, b, c]| (b - a).cross(c - a).length())
        .sum();
    for &[a, b, c] in &dtris {
        let cross = (b - a).cross(c - a);
        if cross.length() > 0.02 * area_sum {
            push_dir(cross);
        }
    }
    for n in dirs {
        let mut lo = f64::MAX;
        let mut hi = f64::MIN;
        for &v in &mesh.verts {
            let d = n.dot(v);
            lo = min_f64(lo, d);
            hi = max_f64(hi, d);
        }
        let span = hi - lo;
        if span <= min_span || !span.is_finite() {
            continue;
        }

        let margin = 0.02 * span;
        let plane_tol = 1.0e-4 * span;
        let mut face_buckets: Vec<(f64, f64)> = Vec::new();
        for &[a, b, c] in &dtris {
            let cross = (b - a).cross(c - a);
            let len = cross.length();
            if len <= 0.0 {
                continue;
            }
            let fn_unit = cross / len;
            if abs_f64(fn_unit.dot(n)) < 0.998 {
                continue;
            }
            let d = n.dot(a);
            if d <= lo + margin || d >= hi - margin {
                continue;
            }
            let area = 0.5 * len;
            if let Some(bkt) = face_buckets
                .iter_mut()
                .find(|(bd, _)| abs_f64(*bd - d) <= plane_tol)
            {
                bkt.1 += area;
            } else {
                face_buckets.push((d, area));
            }
        }
        face_buckets.sort_unstable_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.total_cmp(&b.0)));

        let mut offsets: Vec<(f64, u8)> = Vec::with_capacity(6);
        for &(d, _) in face_buckets.iter().take(2) {
            offsets.push((d, 0));
        }
        offsets.push((lo + 0.5 * span, 1));
        if face_buckets.is_empty() {
            offsets.push((lo + 0.33 * span, 2));
            offsets.push((lo + 0.67 * span, 2));
        }

        let dedup_eps = 1.0e-3 * span;
        let mut kept: Vec<(f64, u8)> = Vec::new();
        for (d, prio) in offsets {
            if !kept.iter().any(|&(kd, _)| abs_f64(kd - d) <= dedup_eps) {
                kept.push((d, prio));
            }
        }
        for (d, prio) in kept {
            out.push(CutPlane {
                normal: n,
                offset: d,
                priority: prio,
            });
        }
    }

    out.sort_unstable_by(|a, b| {
        a.priority
            .cmp(&b.priority)
            .then_with(|| compare_dvec3(&a.normal, &b.normal))
            .then_with(|| a.offset.total_cmp(&b.offset))
    });
    // Cap root candidates to 20 high-value planes so bounded MCTS budgets leave deep lookahead headroom.
    out.truncate(20);
    out
}

// --- Bounded Deterministic MCTS Lookahead Cut Search ---

struct MctsNode {
    parent: Option<usize>,
    root_plane_idx: usize,
    parts: Vec<MeshPart>,
    candidates: Vec<CutPlane>,
    next_untried: usize,
    children: Vec<usize>,
    visits: u32,
    best_reward: f64,
    depth: u32,
}

fn state_worst_concavity(parts: &[MeshPart]) -> f64 {
    parts.iter().fold(0.0, |acc, p| max_f64(acc, p.concavity))
}

fn state_total_volume(parts: &[MeshPart]) -> f64 {
    parts.iter().fold(0.0, |acc, p| acc + p.hull_volume)
}

#[inline]
fn state_reward(worst_concavity: f64, total_vol: f64, root_vol: f64) -> f64 {
    let vol_ratio = if root_vol > 0.0 {
        total_vol / root_vol
    } else {
        1.0
    };
    1.0 / (1.0 + 4.0 * worst_concavity + 0.12 * vol_ratio)
}

fn eval_split_parts(
    part: &MeshPart,
    plane: CutPlane,
    ctx: CutContext,
    sample_budget: usize,
    hull_vert_cap: usize,
    compute_rv: bool,
) -> Option<Vec<MeshPart>> {
    let (neg_comps, pos_comps) = clip_and_split_indexed(
        &part.mesh,
        plane.normal,
        plane.offset,
        ctx.extent,
        ctx.cap_boundaries,
    )?;
    let mut children = build_parts_retaining_all(
        neg_comps,
        |_| part.depth + 1,
        ctx.global_diag,
        sample_budget,
        hull_vert_cap,
        compute_rv,
        false,
    )?;
    let pos_children = build_parts_retaining_all(
        pos_comps,
        |_| part.depth + 1,
        ctx.global_diag,
        sample_budget,
        hull_vert_cap,
        compute_rv,
        false,
    )?;
    children.extend(pos_children);
    if children.len() < 2 {
        return None;
    }
    Some(children)
}

fn worst_part_index(parts: &[MeshPart]) -> usize {
    let mut best_i = 0usize;
    for i in 1..parts.len() {
        let cmp = parts[i]
            .concavity
            .total_cmp(&parts[best_i].concavity)
            .then_with(|| compare_dvec3(&parts[best_i].canonical_key(), &parts[i].canonical_key()));
        if cmp.is_gt() {
            best_i = i;
        }
    }
    best_i
}

/// Deterministic bounded MCTS search with SplitMix64 selecting the best cutting plane for `root_part`.
fn mcts_select_cut(
    root_part: &MeshPart,
    ctx: CutContext,
    params: &VhacdParams,
    split_step: usize,
    tracker: &mut ProgressTracker<'_>,
) -> Option<CutPlane> {
    let root_candidates = candidate_planes_for_part(&root_part.mesh, ctx.extent);
    if root_candidates.is_empty() {
        return None;
    }

    let root_vol = root_part.hull_volume;
    let volume_tol = 1.0e-6 * root_vol;
    let max_depth = params.mcts_max_depth.max(1);
    let iterations = params.mcts_iterations.max(1) as usize;
    let threshold = params.hausdorff_threshold;
    let mut rng = SplitMix64::new(
        0xB4A7_C0AC_D001_0001_u64 ^ ((split_step as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15)),
    );

    let mut nodes: Vec<MctsNode> = Vec::with_capacity(iterations + 2);
    nodes.push(MctsNode {
        parent: None,
        root_plane_idx: usize::MAX,
        parts: vec![root_part.clone()],
        candidates: root_candidates,
        next_untried: 0,
        children: Vec::new(),
        visits: 0,
        best_reward: state_reward(root_part.concavity, root_vol, root_vol),
        depth: 0,
    });

    let mut best_root: Option<(f64, f64, f64, usize)> = None;
    const UCT_C: f64 = 0.25;

    for iter in 0..iterations {
        if iter % 4 == 0 && tracker.check_cancel(VhacdStage::Split) {
            return None;
        }

        // 1. Selection
        let mut cur = 0usize;
        while nodes[cur].depth < max_depth
            && nodes[cur].next_untried >= nodes[cur].candidates.len()
            && !nodes[cur].children.is_empty()
        {
            let parent_visits = nodes[cur].visits.max(1) as f32;
            let log_n = max_f64(ln(parent_visits) as f64, 0.0);
            let mut best_child = nodes[cur].children[0];
            let mut best_uct = f64::NEG_INFINITY;
            for &ch in &nodes[cur].children {
                let cv = nodes[ch].visits.max(1) as f64;
                let uct = nodes[ch].best_reward + UCT_C * sqrt_f64(log_n / cv);
                if uct > best_uct {
                    best_uct = uct;
                    best_child = ch;
                }
            }
            cur = best_child;
        }

        // 2. Expansion
        let expanded = if nodes[cur].depth < max_depth
            && nodes[cur].next_untried < nodes[cur].candidates.len()
            && state_worst_concavity(&nodes[cur].parts) > threshold
        {
            let cand_idx = if cur == 0 {
                let idx = nodes[cur].next_untried;
                nodes[cur].next_untried += 1;
                idx
            } else {
                let rem = nodes[cur].candidates.len() - nodes[cur].next_untried;
                let pick = nodes[cur].next_untried + rng.next_usize(rem);
                let slot = nodes[cur].next_untried;
                nodes[cur].candidates.swap(slot, pick);
                nodes[cur].next_untried += 1;
                slot
            };

            let plane = nodes[cur].candidates[cand_idx];
            let target_idx = worst_part_index(&nodes[cur].parts);
            let target_part = nodes[cur].parts[target_idx].clone();

            if let Some(split_children) =
                eval_split_parts(&target_part, plane, ctx, FAST_SAMPLE_BUDGET, 48, false)
            {
                let mut next_parts =
                    Vec::with_capacity(nodes[cur].parts.len() + split_children.len());
                for (i, p) in nodes[cur].parts.iter().enumerate() {
                    if i != target_idx {
                        next_parts.push(p.clone());
                    }
                }
                next_parts.extend(split_children);

                let imm_worst = state_worst_concavity(&next_parts);
                let imm_vol = state_total_volume(&next_parts);
                let imm_reward = state_reward(imm_worst, imm_vol, root_vol);
                let root_plane_idx = if cur == 0 {
                    cand_idx
                } else {
                    nodes[cur].root_plane_idx
                };

                let next_depth = nodes[cur].depth + 1;
                let next_cands = if next_depth < max_depth && imm_worst > threshold {
                    let wi = worst_part_index(&next_parts);
                    candidate_planes_for_part(&next_parts[wi].mesh, ctx.extent)
                } else {
                    Vec::new()
                };

                let child_id = nodes.len();
                nodes.push(MctsNode {
                    parent: Some(cur),
                    root_plane_idx,
                    parts: next_parts,
                    candidates: next_cands,
                    next_untried: 0,
                    children: Vec::new(),
                    visits: 0,
                    best_reward: imm_reward,
                    depth: next_depth,
                });
                nodes[cur].children.push(child_id);
                Some(child_id)
            } else {
                None
            }
        } else {
            None
        };

        let eval_node = expanded.unwrap_or(cur);

        // 3. Fast Bounded Rollout Simulation up to `max_depth` (1 deterministic cut per depth step)
        let mut rollout_parts = nodes[eval_node].parts.clone();
        let mut d = nodes[eval_node].depth;
        while d < max_depth && state_worst_concavity(&rollout_parts) > threshold {
            let wi = worst_part_index(&rollout_parts);
            let cands = candidate_planes_for_part(&rollout_parts[wi].mesh, ctx.extent);
            if cands.is_empty() {
                break;
            }
            let mut stepped = false;
            // Try top-priority plane first on even steps, SplitMix64 pick on odd steps (max 2 tries).
            for attempt in 0..2 {
                let ci = if attempt == 0 && (d as usize + iter).is_multiple_of(2) {
                    0
                } else {
                    rng.next_usize(cands.len())
                };
                if let Some(ch) = eval_split_parts(
                    &rollout_parts[wi],
                    cands[ci],
                    ctx,
                    FAST_SAMPLE_BUDGET,
                    36,
                    false,
                ) {
                    rollout_parts.swap_remove(wi);
                    rollout_parts.extend(ch);
                    d += 1;
                    stepped = true;
                    break;
                }
            }
            if !stepped {
                break;
            }
        }

        let rollout_worst = state_worst_concavity(&rollout_parts);
        let rollout_vol = state_total_volume(&rollout_parts);
        let reward = state_reward(rollout_worst, rollout_vol, root_vol);

        // 4. Backpropagation
        let mut node_i = Some(eval_node);
        while let Some(ni) = node_i {
            nodes[ni].visits += 1;
            if reward > nodes[ni].best_reward {
                nodes[ni].best_reward = reward;
            }
            if nodes[ni].depth == 1 {
                let r_idx = nodes[ni].root_plane_idx;
                let imm_worst = state_worst_concavity(&nodes[ni].parts);
                let imm_vol = state_total_volume(&nodes[ni].parts);
                let cand_score = nodes[ni].best_reward;
                let replace = match best_root {
                    None => true,
                    Some((br, bw, bv, bi)) => {
                        cand_score > br + 1.0e-6
                            || (abs_f64(cand_score - br) <= 1.0e-6
                                && (imm_worst < bw - 1.0e-6
                                    || (abs_f64(imm_worst - bw) <= 1.0e-6
                                        && (imm_vol < bv - volume_tol
                                            || (abs_f64(imm_vol - bv) <= volume_tol
                                                && r_idx < bi)))))
                    }
                };
                if replace {
                    best_root = Some((cand_score, imm_worst, imm_vol, r_idx));
                }
            }
            node_i = nodes[ni].parent;
        }

        // Early exit if a root candidate achieves near-zero concavity after all interior face cuts were tried.
        let priority_zero_done = nodes[0]
            .candidates
            .get(nodes[0].next_untried)
            .is_none_or(|p| p.priority > 0);
        if priority_zero_done
            && let Some((_, imm_worst, _, _)) = best_root
            && imm_worst <= threshold * 0.25
        {
            break;
        }
    }

    best_root.map(|(_, _, _, idx)| nodes[0].candidates[idx])
}

// --- Post-Split Spatial Neighbor Merging ---

fn candidate_merge_pairs(parts: &[Option<MeshPart>], active: usize) -> Vec<(usize, usize)> {
    let mut pairs = Vec::new();
    if active <= 16 {
        for (i, a) in parts.iter().enumerate() {
            if a.is_none() {
                continue;
            }
            for (j, b) in parts.iter().enumerate().skip(i + 1) {
                if b.is_some() {
                    pairs.push((i, j));
                }
            }
        }
        return pairs;
    }

    let mut dists = Vec::with_capacity(active);
    for (i, a) in parts.iter().enumerate() {
        let Some(pa) = a else {
            continue;
        };
        dists.clear();
        for (j, b) in parts.iter().enumerate() {
            if i == j {
                continue;
            }
            let Some(pb) = b else {
                continue;
            };
            dists.push((aabb_dist_sq_dvec3(pa.aabb, pb.aabb).to_bits(), j));
        }
        dists.sort_unstable();
        for (rank, &(d2_bits, j)) in dists.iter().enumerate() {
            if rank >= NEIGHBOR_K && d2_bits > 0 {
                break;
            }
            let pair = if i < j { (i, j) } else { (j, i) };
            pairs.push(pair);
        }
    }
    pairs.sort_unstable();
    pairs.dedup();
    pairs
}

fn all_active_pairs(parts: &[Option<MeshPart>]) -> Vec<(usize, usize)> {
    let mut pairs = Vec::new();
    for (i, a) in parts.iter().enumerate() {
        if a.is_none() {
            continue;
        }
        for (j, b) in parts.iter().enumerate().skip(i + 1) {
            if b.is_some() {
                pairs.push((i, j));
            }
        }
    }
    pairs
}

fn merge_mesh_parts(
    parts: Vec<MeshPart>,
    global_diag: f64,
    params: &VhacdParams,
    tracker: &mut ProgressTracker<'_>,
) -> Option<Vec<MeshPart>> {
    let n = parts.len();
    if n <= 1 {
        return Some(parts);
    }
    let mut slots: Vec<Option<MeshPart>> = parts.into_iter().map(Some).collect();
    let mut active = n;
    let total_merges = n.saturating_sub(params.max_convex_hulls).max(1);
    let mut merges_done = 0usize;
    // Cache (approx_concavity, vol_overhead, exact_rejected) per active pair.
    let mut costs: BTreeMap<(usize, usize), (f64, f64, bool)> = BTreeMap::new();
    let mut scratch = ConcavityScratch::default();
    let vol_eps = 1.0e-7 * global_diag * global_diag * global_diag;

    let build_pair_hull = |pa: &MeshPart,
                           pb: &MeshPart,
                           allow_aabb_fallback: bool,
                           scratch: &mut ConcavityScratch|
     -> Option<F64Hull> {
        scratch.combined_pts.clear();
        scratch.combined_pts.extend_from_slice(&pa.hull_verts);
        scratch.combined_pts.extend_from_slice(&pb.hull_verts);
        scratch.combined_pts.sort_unstable_by(compare_dvec3);
        scratch.combined_pts.dedup();
        if let Some(hull) = F64Hull::from_unique_sorted(&scratch.combined_pts, 64) {
            Some(hull)
        } else if allow_aabb_fallback {
            let lo = pa.aabb.0.min(pb.aabb.0);
            let hi = pa.aabb.1.max(pb.aabb.1);
            F64Hull::from_aabb_fallback(lo, hi)
        } else {
            None
        }
    };

    while active > 1 {
        if !tracker.report_sub(0.75, 0.90, merges_done, total_merges, VhacdStage::Merge) {
            return None;
        }
        let mut pairs = candidate_merge_pairs(&slots, active);
        if pairs.is_empty() {
            break;
        }

        let forced = active > params.max_convex_hulls;
        let mut expanded_all = active <= 16;
        let best = loop {
            let mut best_cand: Option<(f64, f64, usize, usize)> = None;

            for &(i, j) in &pairs {
                let (Some(pa), Some(pb)) = (slots[i].as_ref(), slots[j].as_ref()) else {
                    continue;
                };
                let (mut conc, vol_over, rejected) = if let Some(&cached) = costs.get(&(i, j)) {
                    cached
                } else {
                    let entry = if let Some(hull) = build_pair_hull(pa, pb, forced, &mut scratch) {
                        let vol_over = max_f64(hull.volume - pa.hull_volume - pb.hull_volume, 0.0);
                        // Defer BVH Hausdorff scoring during forced budget reduction where minimum
                        // excess volume governs spatial compactness.
                        let c = if forced {
                            -1.0
                        } else {
                            compute_pair_concavity(pa, pb, &hull, global_diag, 48, &mut scratch)
                        };
                        (c, vol_over, false)
                    } else {
                        (1.0, f64::MAX, true)
                    };
                    costs.insert((i, j), entry);
                    entry
                };

                if rejected {
                    continue;
                }
                if !forced && conc < 0.0 {
                    // Transitioned from forced phase to quality-preserving phase: compute pair concavity now.
                    if let Some(hull) = build_pair_hull(pa, pb, false, &mut scratch) {
                        conc = compute_pair_concavity(pa, pb, &hull, global_diag, 48, &mut scratch);
                        costs.insert((i, j), (conc, vol_over, false));
                    } else {
                        costs.insert((i, j), (1.0, f64::MAX, true));
                        continue;
                    }
                }

                let replace = match best_cand {
                    None => true,
                    Some((bc, bv, bi, bj)) => {
                        if forced {
                            // Forced budget reduction: minimize excess bounding volume first so
                            // spatially compact neighbors merge cleanly without scene-wide overlap.
                            vol_over < bv - vol_eps
                                || (abs_f64(vol_over - bv) <= vol_eps
                                    && (conc < bc - 1.0e-7
                                        || (abs_f64(conc - bc) <= 1.0e-7 && (i, j) < (bi, bj))))
                        } else {
                            // Quality-preserving simplification: minimize concavity, then volume overhead.
                            conc < bc - 1.0e-7
                                || (abs_f64(conc - bc) <= 1.0e-7
                                    && (vol_over < bv - vol_eps
                                        || (abs_f64(vol_over - bv) <= vol_eps
                                            && (i, j) < (bi, bj))))
                        }
                    }
                };
                if replace {
                    best_cand = Some((conc, vol_over, i, j));
                }
            }

            if best_cand.is_some() || !forced || expanded_all {
                break best_cand;
            }
            pairs = all_active_pairs(&slots);
            expanded_all = true;
        };

        let Some((best_conc, best_vol, i, j)) = best else {
            break;
        };
        if !forced && best_conc > params.hausdorff_threshold {
            break;
        }

        let Some((combined_mesh, merged_depth)) =
            slots[i].as_ref().zip(slots[j].as_ref()).map(|(pa, pb)| {
                (
                    merge_two_indexed(&pa.mesh, &pb.mesh),
                    pa.depth.min(pb.depth),
                )
            })
        else {
            break;
        };

        let merged = if forced {
            MeshPart::build_with_aabb_fallback(
                combined_mesh,
                merged_depth,
                global_diag,
                EXACT_SAMPLE_BUDGET,
                192,
                true,
            )
        } else {
            MeshPart::build(
                combined_mesh,
                merged_depth,
                global_diag,
                EXACT_SAMPLE_BUDGET,
                192,
                true,
            )
        };
        if let Some(m) = merged {
            if !forced && m.concavity > params.hausdorff_threshold {
                // Exact Hausdorff + Rv verification rejected this optional merge; mark pair and continue.
                costs.insert((i, j), (m.concavity, best_vol, true));
                continue;
            }
            slots[i] = Some(m);
            slots[j] = None;
            costs.retain(|&(a, b), _| a != i && b != i && a != j && b != j);
            active -= 1;
            merges_done += 1;
        } else {
            // Mark unbuildable pair rejected and continue trying remaining pairs even in forced mode.
            costs.insert((i, j), (1.0, f64::MAX, true));
        }
    }

    let mut out: Vec<MeshPart> = slots.into_iter().flatten().collect();
    out.sort_unstable_by(|a, b| compare_dvec3(&a.canonical_key(), &b.canonical_key()));
    Some(out)
}

// --- Public Entry Point for `DecomposeMode::MeshCut` ---

fn cook_mesh_part(
    part: &MeshPart,
    restore: impl Fn(DVec3) -> DVec3,
    params: &VhacdParams,
) -> Result<ConvexHull3d, PhysicsError> {
    let radius = flush_subnormal_f32(params.convex_radius);
    let world_pts: Vec<DVec3> = part.mesh.verts.iter().map(|&v| restore(v)).collect();
    // The indexed f64 hull has already rejected collinear cut points. Try its
    // support set first, verifying it against the entire surface after rounding.
    if part.hull_verts.len() < world_pts.len() {
        let hull_world: Vec<DVec3> = part.hull_verts.iter().map(|&v| restore(v)).collect();
        let tol = (restore(part.aabb.1) - restore(part.aabb.0)).length() as f32 * 1.0e-5;
        if let Ok(hull) = simplify_outer_hull(
            &hull_world,
            params.max_vertices_per_hull,
            params.enforce_fast_sat_tier,
            radius,
        ) && world_pts.iter().all(|&p| {
            hull.planes()
                .iter()
                .all(|pl| pl.separation(p.sub_to_f32(DVec3::ZERO)) <= tol)
        }) {
            return Ok(hull);
        }
    }
    match simplify_outer_hull(
        &world_pts,
        params.max_vertices_per_hull,
        params.enforce_fast_sat_tier,
        radius,
    ) {
        Ok(hull) => Ok(hull),
        Err(DegenerateShape) => {
            let mut lo = DVec3::splat(f64::MAX);
            let mut hi = DVec3::splat(f64::MIN);
            for &p in &world_pts {
                lo = lo.min(p);
                hi = hi.max(p);
            }
            let aabb_corners: [DVec3; 8] = core::array::from_fn(|i| {
                DVec3::new(
                    if i & 1 == 0 { lo.x } else { hi.x },
                    if i & 2 == 0 { lo.y } else { hi.y },
                    if i & 4 == 0 { lo.z } else { hi.z },
                )
            });
            simplify_outer_hull(
                &aabb_corners,
                params.max_vertices_per_hull,
                params.enforce_fast_sat_tier,
                radius,
            )
        }
        Err(e) => Err(e),
    }
}

// A densely tessellated open shell can have very few rim edges relative to its
// interior. Require each connected boundary to be a simple, short loop.
fn can_cap_boundaries(mesh: &IndexedMesh, extent: f64) -> bool {
    let mut counts = BTreeMap::new();
    for &[a, b, c] in &mesh.tris {
        for (u, v) in [(a, b), (b, c), (c, a)] {
            *counts.entry((u.min(v), u.max(v))).or_insert(0u32) += 1;
        }
    }
    let mut neighbors: BTreeMap<u32, Vec<u32>> = BTreeMap::new();
    for ((u, v), count) in counts {
        if count == 1 {
            neighbors.entry(u).or_default().push(v);
            neighbors.entry(v).or_default().push(u);
        }
    }
    while let Some(&start) = neighbors.keys().next() {
        let mut prev = start;
        let mut cur = start;
        let mut perimeter = 0.0;
        loop {
            let Some(edges) = neighbors.remove(&cur) else {
                return false;
            };
            let &[a, b] = edges.as_slice() else {
                return false;
            };
            let next = if a == prev { b } else { a };
            perimeter += (mesh.verts[next as usize] - mesh.verts[cur as usize]).length();
            if perimeter >= 0.05 * extent {
                return false;
            }
            if next == start {
                break;
            }
            prev = cur;
            cur = next;
        }
    }
    true
}

// Evaluate cuts in units of mesh extent, rounding at the clipper's on-plane
// tolerance. Otherwise f32 rescaling noise can change the order of symmetric
// vertices and the entire MCTS rollout. Preserve the exact source points for
// cooking, and reject any rounding that welds vertices or flips a triangle.
fn normalize_for_cuts(
    mesh: IndexedMesh,
    extent: f64,
) -> (IndexedMesh, f64, BTreeMap<[u64; 3], DVec3>) {
    let mut original = BTreeMap::new();
    let mut normalized = Vec::with_capacity(mesh.verts.len());
    for &p in &mesh.verts {
        let q = DVec3::from_array(p.to_array().map(|x| {
            let t = x / extent * (1.0 / CUT_EPS);
            (t + if t < 0.0 { -0.5 } else { 0.5 }) as i64 as f64 / (1.0 / CUT_EPS)
        }));
        if original.insert(q.to_array().map(f64::to_bits), p).is_some() {
            return (mesh, 1.0, BTreeMap::new());
        }
        normalized.push(q);
    }
    for &tri in &mesh.tris {
        let [i, j, k] = tri.map(|id| mesh.verts[id as usize]);
        let [x, y, z] = tri.map(|id| normalized[id as usize]);
        if (j - i).cross(k - i).dot((y - x).cross(z - x)) <= 0.0 {
            return (mesh, 1.0, BTreeMap::new());
        }
    }
    (
        IndexedMesh::compact(&normalized, &mesh.tris),
        extent,
        original,
    )
}

/// Executes CoACD-style direct mesh cutting with cooperative observer cancellation.
pub(crate) fn decompose(
    vertices: &[Vec3],
    indices: &[[u32; 3]],
    params: &VhacdParams,
    tracker: &mut ProgressTracker<'_>,
) -> Result<Option<VhacdOutput>, PhysicsError> {
    params.validate()?;
    if !tracker.report(0.0, VhacdStage::Sanitize) {
        return Ok(None);
    }

    if vertices.is_empty() || indices.is_empty() {
        return Err(DegenerateShape);
    }
    if vertices.len() > MAX_INPUT_VERTICES || indices.len() > MAX_INPUT_TRIANGLES {
        return Err(CapacityExceeded);
    }
    if vertices.iter().any(|v| !v.is_finite()) {
        return Err(NonFinite);
    }
    let clean_verts: Vec<Vec3> = vertices.iter().map(|v| v.flush_subnormal()).collect();

    let mut raw_tris: Vec<[Vec3; 3]> = Vec::with_capacity(indices.len());
    for &ids in indices {
        for i in ids {
            if i as usize >= clean_verts.len() {
                return Err(InvalidParameter);
            }
        }
        let mut tri = ids.map(|i| clean_verts[i as usize]);
        tri.sort_unstable_by(compare_vec3);
        let [a, b, c] = tri.map(DVec3::from);
        if (b - a).cross(c - a).length_squared() > 0.0 {
            raw_tris.push(tri);
        }
    }
    if raw_tris.is_empty() {
        return Err(DegenerateShape);
    }
    raw_tris.sort_unstable_by(|a, b| {
        compare_vec3(&a[0], &b[0])
            .then_with(|| compare_vec3(&a[1], &b[1]))
            .then_with(|| compare_vec3(&a[2], &b[2]))
    });
    raw_tris.dedup_by(|a, b| {
        compare_vec3(&a[0], &b[0]).is_eq()
            && compare_vec3(&a[1], &b[1]).is_eq()
            && compare_vec3(&a[2], &b[2]).is_eq()
    });

    // Center coordinates around AABB midpoint for exact translation invariance.
    let mut world_lo = DVec3::splat(f64::MAX);
    let mut world_hi = DVec3::splat(f64::MIN);
    for tri in &raw_tris {
        for &v in tri {
            let d = DVec3::from(v);
            world_lo = world_lo.min(d);
            world_hi = world_hi.max(d);
        }
    }
    let span = world_hi - world_lo;
    let extent = max_f64(span.x, max_f64(span.y, span.z));
    let global_diag = span.length();
    if extent <= 0.0 || !extent.is_finite() || global_diag <= 0.0 || !global_diag.is_finite() {
        return Err(DegenerateShape);
    }
    let flat_eps = 1.0e-11 * extent;
    if span.to_array().iter().any(|&s| s <= flat_eps) {
        return Err(DegenerateShape);
    }

    let center = (world_lo + world_hi) * 0.5;

    // Exact coordinate deduplication into compact indexed mesh representation
    // (fuzzy tolerance welding belongs exclusively to explicit `sanitize_mesh`).
    let mut flat_pts = Vec::with_capacity(raw_tris.len() * 3);
    for tri in &raw_tris {
        for &v in tri {
            flat_pts.push(canonical_dvec3(DVec3::from(v) - center));
        }
    }
    let (dedup_verts, remap) = dedup_exact_dvec3_points(&flat_pts);
    let mut indexed_tris = Vec::with_capacity(raw_tris.len());
    for t in 0..raw_tris.len() {
        let a = remap[t * 3];
        let b = remap[t * 3 + 1];
        let c = remap[t * 3 + 2];
        if a != b && b != c && c != a {
            indexed_tris.push(sort_tri_ids([a, b, c]));
        }
    }
    let root_mesh = IndexedMesh::compact(&dedup_verts, &indexed_tris);
    if root_mesh.tris.is_empty() {
        return Err(DegenerateShape);
    }

    let cap_boundaries = can_cap_boundaries(&root_mesh, extent);

    if !tracker.report(0.08, VhacdStage::LabelIslands) {
        return Ok(None);
    }

    let (root_mesh, unit, original) =
        if params.max_convex_hulls > 1 && params.max_recursion_depth > 0 {
            normalize_for_cuts(root_mesh, extent)
        } else {
            (root_mesh, 1.0, BTreeMap::new())
        };
    let global_diag = global_diag / unit;
    let extent = extent / unit;
    let root_tagged: Vec<([u32; 3], bool)> = root_mesh
        .tris
        .iter()
        .zip(&root_mesh.is_cap)
        .map(|(&t, &c)| (t, c))
        .collect();
    let comps = extract_indexed_components(&root_mesh.verts, &root_tagged);
    if comps.is_empty() {
        return Err(DegenerateShape);
    }

    let (comps, individual) = crate::components::cluster_excess(
        comps,
        params.max_convex_hulls,
        |mesh| {
            let (lo, hi) = mesh.aabb();
            (hi - lo).length_squared()
        },
        |small, target| {
            precluster_mesh_morton(small, (world_lo - center) / unit, span / unit, target)
        },
    );
    let depth_at = |i| {
        if i < individual {
            0
        } else {
            params.max_recursion_depth
        }
    };
    let mut parts = build_parts_retaining_all(
        comps,
        depth_at,
        global_diag,
        EXACT_SAMPLE_BUDGET,
        192,
        true,
        true,
    )
    .ok_or(DegenerateShape)?;
    if parts.is_empty() {
        return Err(DegenerateShape);
    }

    let ctx = CutContext {
        global_diag,
        extent,
        cap_boundaries,
    };

    if !tracker.report(0.15, VhacdStage::Split) {
        return Ok(None);
    }

    // Recursive CoACD-style MCTS Mesh Cutting
    if params.max_convex_hulls > 1 && params.max_recursion_depth > 0 {
        let split_limit = if parts.len() > params.max_convex_hulls {
            (3 * parts.len())
                .min(96)
                .max(parts.len() + params.max_convex_hulls)
                .max(2 * params.max_convex_hulls)
                .min(256)
        } else {
            (2 * params.max_convex_hulls).min(256)
        };

        let mut split_step = 0usize;
        while parts.len() < split_limit {
            if !tracker.report_sub(0.15, 0.75, parts.len(), split_limit, VhacdStage::Split) {
                return Ok(None);
            }

            let pick = parts
                .iter()
                .enumerate()
                .filter(|(_, p)| {
                    p.depth < params.max_recursion_depth && p.concavity > params.hausdorff_threshold
                })
                .max_by(|(_, a), (_, b)| {
                    a.concavity
                        .total_cmp(&b.concavity)
                        .then_with(|| compare_dvec3(&b.canonical_key(), &a.canonical_key()))
                })
                .map(|(i, _)| i);

            let Some(i) = pick else {
                break;
            };

            let cut = mcts_select_cut(&parts[i], ctx, params, split_step, tracker);
            if tracker.is_cancelled() {
                return Ok(None);
            }
            split_step += 1;

            if let Some(plane) = cut
                && let Some(children) =
                    eval_split_parts(&parts[i], plane, ctx, EXACT_SAMPLE_BUDGET, 192, true)
            {
                let mut iter = children.into_iter();
                if let Some(first) = iter.next() {
                    parts[i] = first;
                    parts.extend(iter);
                }
            } else {
                parts[i].depth = params.max_recursion_depth;
            }
        }
    }

    if !tracker.report(0.75, VhacdStage::Merge) {
        return Ok(None);
    }

    let Some(parts) = merge_mesh_parts(parts, global_diag, params, tracker) else {
        return Ok(None);
    };

    if !tracker.report(0.90, VhacdStage::Cook) {
        return Ok(None);
    }

    let restore = |v: DVec3| {
        original
            .get(&v.to_array().map(f64::to_bits))
            .copied()
            .unwrap_or(v * unit)
            + center
    };
    let mut survived: Vec<(MeshPart, ConvexHull3d)> = Vec::with_capacity(parts.len());
    let mut failed: Vec<MeshPart> = Vec::new();
    let cook_total = parts.len();

    for (idx, part) in parts.into_iter().enumerate() {
        if !tracker.report_sub(0.90, 0.99, idx, cook_total, VhacdStage::Cook) {
            return Ok(None);
        }
        match cook_mesh_part(&part, restore, params) {
            Ok(hull) => survived.push((part, hull)),
            Err(DegenerateShape) => failed.push(part),
            Err(e) => return Err(e),
        }
    }

    // Recover thin sliver sub-parts by absorbing them into nearest surviving neighbor;
    // never silently discard valid geometry.
    if survived.is_empty() {
        if failed.len() <= 1 {
            return Err(DegenerateShape);
        }
        let mut iter = failed.into_iter();
        let mut combined_mesh = iter.next().ok_or(DegenerateShape)?.mesh;
        for f in iter {
            combined_mesh = merge_two_indexed(&combined_mesh, &f.mesh);
        }
        let combined = MeshPart::build_with_aabb_fallback(
            combined_mesh,
            0,
            global_diag,
            EXACT_SAMPLE_BUDGET,
            192,
            true,
        )
        .ok_or(DegenerateShape)?;
        let hull = cook_mesh_part(&combined, restore, params)?;
        survived.push((combined, hull));
    } else if !failed.is_empty() {
        let mut unabsorbed: Vec<MeshPart> = Vec::new();
        for sliver in failed {
            let mut order: Vec<(u64, usize)> = survived
                .iter()
                .enumerate()
                .map(|(idx, (part, _))| (aabb_dist_sq_dvec3(part.aabb, sliver.aabb).to_bits(), idx))
                .collect();
            order.sort_unstable();

            let mut absorbed = false;
            for (_, idx) in order {
                let combined_mesh = merge_two_indexed(&survived[idx].0.mesh, &sliver.mesh);
                if let Some(merged) = MeshPart::build_with_aabb_fallback(
                    combined_mesh,
                    survived[idx].0.depth,
                    global_diag,
                    EXACT_SAMPLE_BUDGET,
                    192,
                    true,
                ) && let Ok(hull) = cook_mesh_part(&merged, restore, params)
                {
                    survived[idx] = (merged, hull);
                    absorbed = true;
                    break;
                }
            }
            if !absorbed {
                unabsorbed.push(sliver);
            }
        }
        if !unabsorbed.is_empty() {
            // Last-resort whole-mesh union so no uncookable sliver is ever silently dropped.
            let mut all_meshes = survived.into_iter().map(|(p, _)| p.mesh);
            let mut combined_mesh = all_meshes.next().ok_or(DegenerateShape)?;
            for m in all_meshes {
                combined_mesh = merge_two_indexed(&combined_mesh, &m);
            }
            for sliver in unabsorbed {
                combined_mesh = merge_two_indexed(&combined_mesh, &sliver.mesh);
            }
            let combined = MeshPart::build_with_aabb_fallback(
                combined_mesh,
                0,
                global_diag,
                EXACT_SAMPLE_BUDGET,
                192,
                true,
            )
            .ok_or(DegenerateShape)?;
            let hull = cook_mesh_part(&combined, restore, params)?;
            survived = vec![(combined, hull)];
        }
    }

    // Hard budget invariant: never return `Ok` with more hulls than requested.
    if survived.len() > params.max_convex_hulls {
        return Err(DegenerateShape);
    }

    // Canonical local-space ordering: invariant to input permutation, winding, and translation!
    survived.sort_unstable_by(|(a, _), (b, _)| {
        compare_dvec3(&a.canonical_key(), &b.canonical_key())
            .then_with(|| compare_dvec3(&a.aabb.0, &b.aabb.0))
            .then_with(|| a.hull_volume.total_cmp(&b.hull_volume))
    });

    let mut hulls = Vec::with_capacity(survived.len());
    let mut total_volume = 0.0;
    let mut max_concavity = 0.0;
    for (part, hull) in survived {
        total_volume += hull_volume(&hull);
        max_concavity = max_f64(max_concavity, part.concavity);
        hulls.push(hull);
    }

    if !tracker.report(1.0, VhacdStage::Cook) {
        return Ok(None);
    }

    Ok(Some(VhacdOutput {
        hulls,
        voxel_count: 0,
        grid_dims: [0, 0, 0],
        voxel_size: 0.0,
        total_volume,
        total_concavity: max_concavity,
    }))
}

#[cfg(test)]
mod tests {
    use super::*;
    use baryx_foundation::math::sin_cos;

    fn unit_cube_indexed() -> IndexedMesh {
        let verts = vec![
            DVec3::new(0.0, 0.0, 0.0),
            DVec3::new(1.0, 0.0, 0.0),
            DVec3::new(0.0, 1.0, 0.0),
            DVec3::new(1.0, 1.0, 0.0),
            DVec3::new(0.0, 0.0, 1.0),
            DVec3::new(1.0, 0.0, 1.0),
            DVec3::new(0.0, 1.0, 1.0),
            DVec3::new(1.0, 1.0, 1.0),
        ];
        let mut tris = Vec::new();
        for [a, b, c, d] in [
            [0u32, 4, 6, 2],
            [1, 3, 7, 5],
            [0, 1, 5, 4],
            [2, 6, 7, 3],
            [0, 2, 3, 1],
            [4, 5, 7, 6],
        ] {
            tris.push([a, b, c]);
            tris.push([a, c, d]);
        }
        IndexedMesh::compact(&verts, &tris)
    }

    #[test]
    fn capping_requires_every_open_loop_to_be_a_pinhole() {
        let mut mesh = unit_cube_indexed();
        assert!(can_cap_boundaries(&mesh, 1.0));
        // Each removed tip leaves a triangular loop of perimeter ~0.034.
        // The combined perimeter exceeds the threshold, but each loop passes.
        for x in [0.25, 0.75] {
            let i = mesh.verts.len() as u32;
            let p = DVec3::new(x, 0.25, 0.25);
            mesh.verts.extend([
                p,
                p + DVec3::X * 0.01,
                p + DVec3::Y * 0.01,
                p + DVec3::Z * 0.01,
            ]);
            mesh.tris
                .extend([[i, i + 1, i + 3], [i, i + 2, i + 3], [i + 1, i + 2, i + 3]]);
            mesh.is_cap.extend([false; 3]);
        }
        assert!(can_cap_boundaries(&mesh, 1.0));
        mesh.tris.remove(0);
        mesh.is_cap.remove(0);
        assert!(!can_cap_boundaries(&mesh, 1.0));
    }

    fn assert_watertight_manifold(mesh: &IndexedMesh) {
        let mut edges: BTreeMap<(u32, u32), u32> = BTreeMap::new();
        for &[a, b, c] in &mesh.tris {
            assert!(a != b && b != c && c != a);
            for (u, v) in [(a, b), (b, c), (c, a)] {
                let key = if u < v { (u, v) } else { (v, u) };
                *edges.entry(key).or_insert(0) += 1;
            }
        }
        assert!(!edges.is_empty());
        for (&edge, &uses) in &edges {
            assert_eq!(uses, 2, "edge {edge:?} used {uses} times (expected 2)");
        }
        // Also verify no duplicate vertex coordinates exist in `mesh.verts`.
        for w in mesh.verts.windows(2) {
            assert!(
                compare_dvec3(&w[0], &w[1]).is_lt(),
                "duplicate or unsorted vertex: {:?} vs {:?}",
                w[0],
                w[1]
            );
        }
    }

    #[test]
    fn morton_expand_bits_8_is_exact_for_all_bits() {
        for bit in 0..8 {
            assert_eq!(expand_bits_8(1u32 << bit), 1u32 << (3 * bit));
        }
        assert_eq!(expand_bits_8(0xFF), 0x0024_9249);
    }

    #[test]
    fn cbrt_f64_matches_exact_cubes() {
        for &r in &[0.0_f64, 0.25, 1.0, 2.0, 3.5, 10.0, 123.456] {
            let y = cbrt_f64(r * r * r);
            assert!(abs_f64(y - r) <= 1.0e-12 * max_f64(r, 1.0));
        }
    }

    #[test]
    fn finding2_clip_preserves_1mm_bridge_triangles() {
        // Two 1 m boxes connected by a 1 mm x 1 mm x 20 mm bridge spanning x in [0.49, 0.51].
        let mut verts = Vec::new();
        let mut tris = Vec::new();
        let mut add_box = |lo: DVec3, hi: DVec3| {
            let base = verts.len() as u32;
            for i in 0..8 {
                verts.push(DVec3::new(
                    if i & 1 == 0 { lo.x } else { hi.x },
                    if i & 2 == 0 { lo.y } else { hi.y },
                    if i & 4 == 0 { lo.z } else { hi.z },
                ));
            }
            for [a, b, c, d] in [
                [0u32, 4, 6, 2],
                [1, 3, 7, 5],
                [0, 1, 5, 4],
                [2, 6, 7, 3],
                [0, 2, 3, 1],
                [4, 5, 7, 6],
            ] {
                tris.push([base + a, base + b, base + c]);
                tris.push([base + a, base + c, base + d]);
            }
        };
        add_box(DVec3::new(0.0, 0.0, 0.0), DVec3::new(0.49, 1.0, 1.0));
        add_box(DVec3::new(0.51, 0.0, 0.0), DVec3::new(1.0, 1.0, 1.0));
        // 1 mm x 1 mm cross-section bridge with 1 mm x 1 mm cap triangles on x = 0.4995..0.5005.
        add_box(DVec3::new(0.499, 0.5, 0.5), DVec3::new(0.501, 0.501, 0.501));

        let (dedup, remap) = dedup_exact_dvec3_points(&verts);
        let mapped: Vec<[u32; 3]> = tris
            .iter()
            .map(|&[a, b, c]| [remap[a as usize], remap[b as usize], remap[c as usize]])
            .collect();
        let mesh = IndexedMesh::compact(&dedup, &mapped);

        // Cut right across the 1 mm x 1 mm bridge at x = 0.500 (so clipped bridge triangles have
        // area 0.5 * 0.001 * 0.001 = 5e-7 m^2, tri_area_sq = 2.5e-13 << 1e-12!).
        let (neg, pos) = clip_and_split_indexed(&mesh, DVec3::X, 0.5, 1.0, true)
            .expect("cut through 1mm bridge must succeed");
        let neg_bridge = neg.iter().any(|m| {
            let (lo, hi) = m.aabb();
            lo.x >= 0.498 && hi.x <= 0.5001
        });
        let pos_bridge = pos.iter().any(|m| {
            let (lo, hi) = m.aabb();
            lo.x >= 0.4999 && hi.x <= 0.502
        });
        assert!(
            neg_bridge && pos_bridge,
            "1 mm x 1 mm bridge triangles must survive clipping on both sides"
        );
    }

    #[test]
    fn finding5_cut_through_existing_vertices_and_edges_stays_watertight() {
        let cube = unit_cube_indexed();
        assert_watertight_manifold(&cube);
        let orig_vol = closed_manifold_volume_indexed(&cube).expect("cube is closed");
        assert!(abs_f64(orig_vol - 1.0) <= 1.0e-12);

        // Diagonal plane `x - y = 0` passes directly through 4 existing cube corners and 2 edges!
        let normal = DVec3::new(FRAC_1_SQRT_2, -FRAC_1_SQRT_2, 0.0);
        let (neg, pos) = clip_and_split_indexed(&cube, normal, 0.0, 1.0, true)
            .expect("diagonal cut through existing edges must succeed");
        assert_eq!(neg.len(), 1);
        assert_eq!(pos.len(), 1);
        assert_watertight_manifold(&neg[0]);
        assert_watertight_manifold(&pos[0]);

        let vn = closed_manifold_volume_indexed(&neg[0]).expect("neg half closed");
        let vp = closed_manifold_volume_indexed(&pos[0]).expect("pos half closed");
        assert!(abs_f64(vn - 0.5) <= 1.0e-12, "neg vol={vn}");
        assert!(abs_f64(vp - 0.5) <= 1.0e-12, "pos vol={vp}");
    }

    #[test]
    fn finding6_ear_clip_high_tessellation_convex_and_annular_loops() {
        // 1. Smooth convex 360-gon (M = 360): O(M) clipping and exact area.
        let m_convex = 360usize;
        let mut pts2 = Vec::with_capacity(m_convex);
        let mut verts = Vec::with_capacity(m_convex);
        let mut gids = Vec::with_capacity(m_convex);
        for i in 0..m_convex {
            let ang = (core::f32::consts::TAU * i as f32) / m_convex as f32;
            let (s, c) = sin_cos(ang);
            let x = f64::from(c);
            let y = f64::from(s);
            pts2.push([x, y]);
            verts.push(DVec3::new(x, y, 0.0));
            gids.push(i as u32);
        }
        let ring: Vec<usize> = (0..m_convex).collect();
        let expected_area = poly_signed_area(&ring, &pts2);
        let mut out_tris = Vec::new();
        ear_clip_indexed(ring, &pts2, &gids, &verts, 2.0, &mut out_tris);
        assert_eq!(out_tris.len(), m_convex - 2);
        let tri_area: f64 = out_tris
            .iter()
            .map(|&[a, b, c]| {
                sqrt_f64(tri_area_sq(
                    verts[a as usize],
                    verts[b as usize],
                    verts[c as usize],
                ))
            })
            .sum();
        assert!(
            abs_f64(tri_area - expected_area) <= 1.0e-9,
            "convex 360-gon area mismatch: {tri_area} vs {expected_area}"
        );

        // 2. Smooth annular ring with hole (outer 320-gon + inner 120-gon -> 442 bridged verts).
        let m_out = 320usize;
        let m_in = 120usize;
        let mut a_pts2 = Vec::with_capacity(m_out + m_in);
        let mut a_verts = Vec::with_capacity(m_out + m_in);
        let mut a_gids = Vec::with_capacity(m_out + m_in);
        for i in 0..m_out {
            let ang = (core::f32::consts::TAU * i as f32) / m_out as f32;
            let (s, c) = sin_cos(ang);
            let (x, y) = (2.0 * f64::from(c), 2.0 * f64::from(s));
            a_pts2.push([x, y]);
            a_verts.push(DVec3::new(x, y, 0.0));
            a_gids.push(i as u32);
        }
        for i in 0..m_in {
            let ang = (core::f32::consts::TAU * i as f32) / m_in as f32;
            let (s, c) = sin_cos(ang);
            let (x, y) = (1.0 * f64::from(c), 1.0 * f64::from(s));
            a_pts2.push([x, y]);
            a_verts.push(DVec3::new(x, y, 0.0));
            a_gids.push((m_out + i) as u32);
        }
        let mut outer: Vec<usize> = (0..m_out).collect();
        let mut hole: Vec<usize> = (m_out..m_out + m_in).collect();
        let expected_annulus = poly_signed_area(&outer, &a_pts2) - poly_signed_area(&hole, &a_pts2);
        hole.reverse(); // CW hole for bridging
        assert!(bridge_hole(&mut outer, &hole, &a_pts2, 4.0));
        let mut ann_tris = Vec::new();
        ear_clip_indexed(outer, &a_pts2, &a_gids, &a_verts, 4.0, &mut ann_tris);
        assert_eq!(ann_tris.len(), m_out + m_in);
        let ann_area: f64 = ann_tris
            .iter()
            .map(|&[a, b, c]| {
                sqrt_f64(tri_area_sq(
                    a_verts[a as usize],
                    a_verts[b as usize],
                    a_verts[c as usize],
                ))
            })
            .sum();
        assert!(
            abs_f64(ann_area - expected_annulus) <= 1.0e-8,
            "annulus 440-gon area mismatch: {ann_area} vs {expected_annulus}"
        );
    }

    #[test]
    fn finding7_f64_hull_remains_closed_manifold_on_dense_sphere() {
        let mut pts = Vec::new();
        for i in 0..16 {
            let theta = (core::f32::consts::PI * (i as f32 + 0.5)) / 16.0;
            let (st, ct) = sin_cos(theta);
            for j in 0..24 {
                let phi = (core::f32::consts::TAU * j as f32) / 24.0;
                let (sp, cp) = sin_cos(phi);
                pts.push(canonical_dvec3(DVec3::new(
                    f64::from(st * cp),
                    f64::from(st * sp),
                    f64::from(ct),
                )));
            }
        }
        pts.sort_unstable_by(compare_dvec3);
        pts.dedup();
        let hull = F64Hull::from_unique_sorted(&pts, 128).expect("sphere hull must build");
        assert!(hull.volume > 3.5 && hull.volume < 4.3);

        // Verify closed manifold topology: every undirected edge belongs to exactly 2 faces.
        let mut edge_counts: BTreeMap<([u64; 3], [u64; 3]), u32> = BTreeMap::new();
        let key_pt = |p: DVec3| [p.x.to_bits(), p.y.to_bits(), p.z.to_bits()];
        for &[a, b, c] in &hull.faces {
            for (u, v) in [(a, b), (b, c), (c, a)] {
                let ku = key_pt(u);
                let kv = key_pt(v);
                let edge = if ku < kv { (ku, kv) } else { (kv, ku) };
                *edge_counts.entry(edge).or_insert(0) += 1;
            }
        }
        for &cnt in edge_counts.values() {
            assert_eq!(cnt, 2, "F64Hull must be a closed manifold");
        }
    }

    #[test]
    fn finding8_cut_then_merge_cancels_internal_caps_and_stays_watertight() {
        let cube = unit_cube_indexed();
        // Test both an axis-aligned cut and a diagonal cut through existing vertices.
        for (normal, offset) in [
            (DVec3::X, 0.5),
            (DVec3::new(FRAC_1_SQRT_2, -FRAC_1_SQRT_2, 0.0), 0.0),
        ] {
            let (neg, pos) =
                clip_and_split_indexed(&cube, normal, offset, 1.0, true).expect("cut must succeed");
            assert_eq!(neg.len(), 1);
            assert_eq!(pos.len(), 1);
            assert!(neg[0].is_cap.iter().any(|&c| c));
            assert!(pos[0].is_cap.iter().any(|&c| c));
            assert_watertight_manifold(&neg[0]);
            assert_watertight_manifold(&pos[0]);

            let remerged = merge_two_indexed(&neg[0], &pos[0]);
            assert!(
                remerged.is_cap.iter().all(|&c| !c),
                "re-merged children must not retain internal cap faces"
            );
            assert_watertight_manifold(&remerged);
            let vol = closed_manifold_volume_indexed(&remerged)
                .expect("re-merged cube must remain a closed orientable manifold");
            assert!(
                abs_f64(vol - 1.0) <= 1.0e-12,
                "re-merged cube volume {vol} != 1.0"
            );
        }
    }

    #[test]
    fn finding9_multi_island_compaction_scales_linearly() {
        // 1,500 disconnected tetrahedra (6,000 vertices) compacted via reusable CompactScratch.
        let k = 1500usize;
        let mut verts = Vec::with_capacity(k * 4);
        let mut tris = Vec::with_capacity(k * 4);
        for i in 0..k {
            let base = verts.len() as u32;
            let o = DVec3::new((i % 50) as f64 * 3.0, (i / 50) as f64 * 3.0, 0.0);
            verts.push(o);
            verts.push(o + DVec3::X);
            verts.push(o + DVec3::Y);
            verts.push(o + DVec3::Z);
            for t in [[0, 1, 2], [0, 2, 3], [0, 3, 1], [1, 2, 3]] {
                tris.push(([base + t[0], base + t[1], base + t[2]], false));
            }
        }
        let comps = extract_indexed_components(&verts, &tris);
        assert_eq!(comps.len(), k);
        assert!(
            comps
                .iter()
                .all(|c| c.verts.len() == 4 && c.tris.len() == 4)
        );
    }

    #[test]
    fn finding12_pair_concavity_reuses_scratch_buffers() {
        let cube_a = unit_cube_indexed();
        let cube_b = IndexedMesh {
            verts: cube_a
                .verts
                .iter()
                .map(|&v| v + DVec3::new(2.0, 0.0, 0.0))
                .collect(),
            tris: cube_a.tris.clone(),
            is_cap: cube_a.is_cap.clone(),
        };
        let pa = MeshPart::build(cube_a, 0, 4.0, 24, 64, false).expect("part a");
        let pb = MeshPart::build(cube_b, 0, 4.0, 24, 64, false).expect("part b");

        let mut scratch = ConcavityScratch::default();
        scratch.combined_pts.extend_from_slice(&pa.hull_verts);
        scratch.combined_pts.extend_from_slice(&pb.hull_verts);
        scratch.combined_pts.sort_unstable_by(compare_dvec3);
        scratch.combined_pts.dedup();
        let hull = F64Hull::from_unique_sorted(&scratch.combined_pts, 64).expect("pair hull");

        let c1 = compute_pair_concavity(&pa, &pb, &hull, 4.0, 48, &mut scratch);
        let cap_areas = scratch.areas.capacity();
        let cap_samples = scratch.samples.capacity();
        let cap_stack = scratch.bvh_stack.capacity();
        assert!(cap_areas > 0 && cap_samples >= 48 && cap_stack > 0);

        let c2 = compute_pair_concavity(&pa, &pb, &hull, 4.0, 48, &mut scratch);
        assert_eq!(c1.to_bits(), c2.to_bits());
        assert_eq!(scratch.areas.capacity(), cap_areas);
        assert_eq!(scratch.samples.capacity(), cap_samples);
        assert_eq!(scratch.bvh_stack.capacity(), cap_stack);
    }
}
