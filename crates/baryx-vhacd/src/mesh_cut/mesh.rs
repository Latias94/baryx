use crate::hull::compare_dvec3;
use alloc::{collections::BTreeMap, vec, vec::Vec};
use baryx_foundation::math::{DVec3, canonicalize_zero_f64, clamp_f64};

// --- Deterministic SplitMix64 PRNG ---

#[derive(Clone, Copy)]
pub(super) struct SplitMix64(u64);

impl SplitMix64 {
    #[inline]
    pub(super) fn new(seed: u64) -> Self {
        Self(seed)
    }

    #[inline]
    pub(super) fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    #[inline]
    pub(super) fn next_usize(&mut self, bound: usize) -> usize {
        if bound <= 1 {
            return 0;
        }
        (self.next_u64() % (bound as u64)) as usize
    }
}

// --- Deterministic Math Helpers (`#![no_std]`, zero `libm`) ---

#[inline]
pub(super) fn cbrt_f64(x: f64) -> f64 {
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
pub(super) fn canonical_dvec3(v: DVec3) -> DVec3 {
    DVec3::new(
        canonicalize_zero_f64(v.x),
        canonicalize_zero_f64(v.y),
        canonicalize_zero_f64(v.z),
    )
}

#[inline]
pub(super) fn sort_tri_ids(mut tri: [u32; 3]) -> [u32; 3] {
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
pub(super) fn tri_area_sq(a: DVec3, b: DVec3, c: DVec3) -> f64 {
    0.25 * (b - a).cross(c - a).length_squared()
}

pub(super) fn aabb_dist_sq_dvec3(a: (DVec3, DVec3), b: (DVec3, DVec3)) -> f64 {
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

pub(super) fn dedup_exact_dvec3_points(points: &[DVec3]) -> (Vec<DVec3>, Vec<u32>) {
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
pub(super) struct IndexedMesh {
    pub(super) verts: Vec<DVec3>,
    pub(super) tris: Vec<[u32; 3]>,
    pub(super) is_cap: Vec<bool>,
}

/// Reusable `O(sum |V_k|)` generation-stamped vertex compactor avoiding `O(K * V)` scans
/// across multi-island extractions.
pub(super) struct CompactScratch {
    stamp: Vec<u32>,
    remap: Vec<u32>,
    generation: u32,
    kept: Vec<(DVec3, usize)>,
}

impl CompactScratch {
    pub(super) fn new(vert_count: usize) -> Self {
        Self {
            stamp: vec![0u32; vert_count],
            remap: vec![0u32; vert_count],
            generation: 0,
            kept: Vec::new(),
        }
    }

    pub(super) fn compact_tagged(
        &mut self,
        verts: &[DVec3],
        tris: &[([u32; 3], bool)],
    ) -> IndexedMesh {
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
    pub(super) fn empty() -> Self {
        Self {
            verts: Vec::new(),
            tris: Vec::new(),
            is_cap: Vec::new(),
        }
    }

    /// Compacts `verts` to only referenced vertices, sorted canonically, with sorted unique `tris`.
    pub(super) fn compact(verts: &[DVec3], tris: &[[u32; 3]]) -> Self {
        if tris.is_empty() || verts.is_empty() {
            return Self::empty();
        }
        let tagged: Vec<([u32; 3], bool)> = tris.iter().map(|&t| (t, false)).collect();
        let mut scratch = CompactScratch::new(verts.len());
        scratch.compact_tagged(verts, &tagged)
    }

    pub(super) fn aabb(&self) -> (DVec3, DVec3) {
        let mut lo = DVec3::splat(f64::MAX);
        let mut hi = DVec3::splat(f64::MIN);
        for &v in &self.verts {
            lo = lo.min(v);
            hi = hi.max(v);
        }
        (lo, hi)
    }

    pub(super) fn min_vertex(&self) -> DVec3 {
        self.verts.first().copied().unwrap_or(DVec3::ZERO)
    }
}

pub(super) struct Dsu {
    parent: Vec<u32>,
}

impl Dsu {
    pub(super) fn new(n: usize) -> Self {
        Self {
            parent: (0..n as u32).collect(),
        }
    }

    #[inline]
    pub(super) fn find(&mut self, mut x: u32) -> u32 {
        while self.parent[x as usize] != x {
            let p = self.parent[x as usize];
            self.parent[x as usize] = self.parent[p as usize];
            x = p;
        }
        x
    }

    #[inline]
    pub(super) fn union(&mut self, a: u32, b: u32) {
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
pub(super) fn extract_indexed_components(
    verts: &[DVec3],
    tris: &[([u32; 3], bool)],
) -> Vec<IndexedMesh> {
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

pub(super) fn expand_bits_8(v: u32) -> u32 {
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
pub(super) fn merge_two_indexed(a: &IndexedMesh, b: &IndexedMesh) -> IndexedMesh {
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
pub(super) fn precluster_mesh_morton(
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
