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
fn floor_to_i64(x: f64) -> i64 {
    const LIMIT: f64 = 4.5e15;
    if !x.is_finite() {
        return 0;
    }
    let c = clamp_f64(x, -LIMIT, LIMIT);
    let i = c as i64;
    if (i as f64) > c { i - 1 } else { i }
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

// --- One-Shot Spatial Vertex Welding (Input Only, No HashMap) ---

fn weld_dvec3_points(points: &[DVec3], tol: f64) -> (Vec<DVec3>, Vec<u32>) {
    let n = points.len();
    if n == 0 {
        return (Vec::new(), Vec::new());
    }
    let mut order: Vec<usize> = (0..n).collect();
    order.sort_unstable_by(|&a, &b| compare_dvec3(&points[a], &points[b]).then(a.cmp(&b)));

    let cell_size = max_f64(tol, 1.0e-12);
    let inv_cell = 1.0 / cell_size;
    let tol_sq = tol * tol;

    let mut min_p = DVec3::splat(f64::MAX);
    for &p in points {
        min_p = min_p.min(p);
    }
    let cell_of = |p: DVec3| -> [i64; 3] {
        let d = (p - min_p) * inv_cell;
        [floor_to_i64(d.x), floor_to_i64(d.y), floor_to_i64(d.z)]
    };

    let mut grid: BTreeMap<[i64; 3], Vec<usize>> = BTreeMap::new();
    let mut reps: Vec<DVec3> = Vec::new();
    let mut remap = vec![0u32; n];

    for idx in order {
        let p = canonical_dvec3(points[idx]);
        let c = cell_of(p);
        let mut best: Option<(f64, usize)> = None;
        for dx in -1..=1 {
            for dy in -1..=1 {
                for dz in -1..=1 {
                    let key = [c[0] + dx, c[1] + dy, c[2] + dz];
                    if let Some(bucket) = grid.get(&key) {
                        for &rid in bucket {
                            let d2 = (p - reps[rid]).length_squared();
                            if d2 <= tol_sq {
                                let replace = match best {
                                    None => true,
                                    Some((bd2, bid)) => d2 < bd2 || (d2 == bd2 && rid < bid),
                                };
                                if replace {
                                    best = Some((d2, rid));
                                }
                            }
                        }
                    }
                }
            }
        }
        let cid = if let Some((_, rid)) = best {
            rid
        } else {
            let rid = reps.len();
            reps.push(p);
            grid.entry(c).or_default().push(rid);
            rid
        };
        remap[idx] = cid as u32;
    }

    (reps, remap)
}

// --- Indexed Mesh & Disjoint Set Union ---

/// Compact, canonically ordered, winding-invariant indexed triangle mesh in centered `DVec3`.
#[derive(Clone)]
struct IndexedMesh {
    verts: Vec<DVec3>,
    tris: Vec<[u32; 3]>,
}

impl IndexedMesh {
    /// Compacts `verts` to only referenced vertices, sorted canonically, with sorted unique `tris`.
    fn compact(verts: &[DVec3], tris: &[[u32; 3]]) -> Self {
        if tris.is_empty() || verts.is_empty() {
            return Self {
                verts: Vec::new(),
                tris: Vec::new(),
            };
        }
        let mut used = vec![false; verts.len()];
        for &[a, b, c] in tris {
            used[a as usize] = true;
            used[b as usize] = true;
            used[c as usize] = true;
        }
        let mut kept: Vec<(DVec3, usize)> = Vec::new();
        for (idx, &u) in used.iter().enumerate() {
            if u {
                kept.push((canonical_dvec3(verts[idx]), idx));
            }
        }
        kept.sort_unstable_by(|a, b| compare_dvec3(&a.0, &b.0).then(a.1.cmp(&b.1)));

        let mut remap = vec![u32::MAX; verts.len()];
        let mut out_verts = Vec::with_capacity(kept.len());
        for (new_id, (v, old_idx)) in kept.into_iter().enumerate() {
            remap[old_idx] = new_id as u32;
            out_verts.push(v);
        }

        let mut out_tris = Vec::with_capacity(tris.len());
        for &[a, b, c] in tris {
            let na = remap[a as usize];
            let nb = remap[b as usize];
            let nc = remap[c as usize];
            if na != nb && nb != nc && nc != na {
                out_tris.push(sort_tri_ids([na, nb, nc]));
            }
        }
        out_tris.sort_unstable();
        out_tris.dedup();
        Self {
            verts: out_verts,
            tris: out_tris,
        }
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

/// `O(V + T)` connected-component extraction directly on indexed vertices (zero welding!).
fn extract_indexed_components(verts: &[DVec3], tris: &[[u32; 3]]) -> Vec<IndexedMesh> {
    if tris.is_empty() {
        return Vec::new();
    }
    let mut dsu = Dsu::new(verts.len());
    for &[a, b, c] in tris {
        dsu.union(a, b);
        dsu.union(b, c);
    }

    let first_root = dsu.find(tris[0][0]);
    if tris.iter().all(|&[a, _, _]| dsu.find(a) == first_root) {
        let single = IndexedMesh::compact(verts, tris);
        return if single.tris.is_empty() {
            Vec::new()
        } else {
            vec![single]
        };
    }

    let mut groups: BTreeMap<u32, Vec<[u32; 3]>> = BTreeMap::new();
    for &tri in tris {
        let r = dsu.find(tri[0]);
        groups.entry(r).or_default().push(tri);
    }

    let mut comps: Vec<IndexedMesh> = groups
        .into_values()
        .map(|g| IndexedMesh::compact(verts, &g))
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

fn merge_two_indexed(a: &IndexedMesh, b: &IndexedMesh) -> IndexedMesh {
    let mut verts = Vec::with_capacity(a.verts.len() + b.verts.len());
    verts.extend_from_slice(&a.verts);
    let offset = a.verts.len() as u32;
    verts.extend_from_slice(&b.verts);
    let mut tris = Vec::with_capacity(a.tris.len() + b.tris.len());
    tris.extend_from_slice(&a.tris);
    for &[i0, i1, i2] in &b.tris {
        tris.push([i0 + offset, i1 + offset, i2 + offset]);
    }
    // Exact dedup of identical vertex coordinates (e.g. shared cut boundary vertices) via sort.
    let mut order: Vec<(DVec3, usize)> = verts
        .iter()
        .enumerate()
        .map(|(i, &v)| (canonical_dvec3(v), i))
        .collect();
    order.sort_unstable_by(|x, y| compare_dvec3(&x.0, &y.0).then(x.1.cmp(&y.1)));

    let mut out_verts: Vec<DVec3> = Vec::with_capacity(verts.len());
    let mut remap = vec![0u32; verts.len()];
    for (v, old_i) in order {
        if let Some(last) = out_verts.last()
            && compare_dvec3(last, &v).is_eq()
        {
            remap[old_i] = (out_verts.len() - 1) as u32;
        } else {
            remap[old_i] = out_verts.len() as u32;
            out_verts.push(v);
        }
    }
    let mut out_tris = Vec::with_capacity(tris.len());
    for [i0, i1, i2] in tris {
        let na = remap[i0 as usize];
        let nb = remap[i1 as usize];
        let nc = remap[i2 as usize];
        if na != nb && nb != nc && nc != na {
            out_tris.push(sort_tri_ids([na, nb, nc]));
        }
    }
    out_tris.sort_unstable();
    out_tris.dedup();
    IndexedMesh {
        verts: out_verts,
        tris: out_tris,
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
    for g in 0..target {
        let start = g * n / target;
        let end = (g + 1) * n / target;
        let mut group_verts = Vec::new();
        let mut group_tris = Vec::new();
        for &(_, idx) in &order[start..end] {
            if let Some(m) = opt[idx].take() {
                let base = group_verts.len() as u32;
                group_verts.extend(m.verts);
                for [a, b, c] in m.tris {
                    group_tris.push([a + base, b + base, c + base]);
                }
            }
        }
        let compact = IndexedMesh::compact(&group_verts, &group_tris);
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

            let mut horizon: BTreeMap<(usize, usize), ()> = BTreeMap::new();
            orphans.clear();

            let mut surviving = Vec::with_capacity(faces.len());
            for face in faces {
                if face.normal.dot(p_eye) > face.offset + eps {
                    orphans.extend(face.outside.into_iter().filter(|&id| !used[id]));
                    let [i, j, k] = face.tri;
                    for (u, v) in [(i, j), (j, k), (k, i)] {
                        if horizon.remove(&(v, u)).is_none() {
                            horizon.insert((u, v), ());
                        }
                    }
                } else {
                    surviving.push(face);
                }
            }

            if horizon.len() < 3 {
                faces = surviving;
                break;
            }
            orphans.sort_unstable();
            orphans.dedup();

            faces = surviving;
            for ((u, v), ()) in horizon {
                if let Some(nf) = QhFace::new([u, v, eye], interior, pts, &orphans, eps) {
                    faces.push(nf);
                }
            }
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

    fn from_points(raw_points: &[DVec3], max_verts: usize) -> Option<Self> {
        let mut pts = raw_points.to_vec();
        pts.sort_unstable_by(compare_dvec3);
        pts.dedup();
        Self::from_unique_sorted(&pts, max_verts)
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

fn sample_tris_stratified(tris: &[[DVec3; 3]], budget: usize) -> Vec<DVec3> {
    if tris.is_empty() || budget == 0 {
        return Vec::new();
    }
    let mut areas = Vec::with_capacity(tris.len());
    let mut total_area = 0.0;
    for &[a, b, c] in tris {
        let area = 0.5 * (b - a).cross(c - a).length();
        total_area += area;
        areas.push(total_area);
    }
    if total_area <= 0.0 || !total_area.is_finite() {
        return Vec::new();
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

    let mut samples = Vec::with_capacity(budget);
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

/// Zero-allocation pair concavity evaluation reusing cached BVHs of `pa` and `pb`.
fn compute_pair_concavity(
    pa: &MeshPart,
    pb: &MeshPart,
    hull: &F64Hull,
    global_diag: f64,
    sample_budget: usize,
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

    let hull_samples = sample_tris_stratified(&hull.faces, sample_budget);
    let mut stack = Vec::with_capacity(32);
    let mut max_rev_sq = 0.0;
    for &q in &hull_samples {
        let da = pa.bvh.dist_sq(q, &mut stack);
        let db = pb.bvh.dist_sq(q, &mut stack);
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
    let eps = 1.0e-9 * max_f64(scale, 1.0);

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
        if !(-eps..=1.0 + eps).contains(&t) {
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
    if abs_f64(area_mip) > eps * eps {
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
            if cross2(prev, curr, next) >= eps {
                continue;
            }
            if !point_in_tri_2d(curr, ta, tb, tc, eps) {
                continue;
            }
            let dx = curr[0] - m[0];
            let dy = curr[1] - m[1];
            let d2 = dx * dx + dy * dy;
            if d2 <= eps * eps {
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

fn ear_clip_indexed(
    mut ring: Vec<usize>,
    pts2: &[[f64; 2]],
    global_ids: &[u32],
    verts: &[DVec3],
    scale: f64,
    out_tris: &mut Vec<[u32; 3]>,
) {
    let eps = 1.0e-9 * max_f64(scale * scale, 1.0e-12);
    let max_iters = ring.len().saturating_mul(ring.len()).saturating_add(16);
    let mut iters = 0usize;

    while ring.len() > 3 && iters < max_iters {
        iters += 1;
        let m = ring.len();
        let mut best_ear: Option<(f64, usize)> = None;

        for i in 0..m {
            let prev = ring[(i + m - 1) % m];
            let curr = ring[i];
            let next = ring[(i + 1) % m];
            if prev == curr || curr == next || prev == next {
                ring.remove(i);
                best_ear = None;
                break;
            }
            let a = pts2[prev];
            let b = pts2[curr];
            let c = pts2[next];
            let area2 = cross2(a, b, c);
            if area2 <= eps {
                continue;
            }
            let mut contains_other = false;
            for &vid in &ring {
                if vid == prev || vid == curr || vid == next {
                    continue;
                }
                let p = pts2[vid];
                if (p[0] - a[0]) * (p[0] - a[0]) + (p[1] - a[1]) * (p[1] - a[1]) <= eps
                    || (p[0] - b[0]) * (p[0] - b[0]) + (p[1] - b[1]) * (p[1] - b[1]) <= eps
                    || (p[0] - c[0]) * (p[0] - c[0]) + (p[1] - c[1]) * (p[1] - c[1]) <= eps
                {
                    continue;
                }
                if point_in_tri_2d(p, a, b, c, eps) {
                    contains_other = true;
                    break;
                }
            }
            if contains_other {
                continue;
            }
            let ab2 = (b[0] - a[0]) * (b[0] - a[0]) + (b[1] - a[1]) * (b[1] - a[1]);
            let bc2 = (c[0] - b[0]) * (c[0] - b[0]) + (c[1] - b[1]) * (c[1] - b[1]);
            let ca2 = (a[0] - c[0]) * (a[0] - c[0]) + (a[1] - c[1]) * (a[1] - c[1]);
            let quality = area2 / max_f64(ab2 + bc2 + ca2, 1.0e-20);
            if best_ear.is_none_or(|(bq, _)| quality > bq) {
                best_ear = Some((quality, i));
            }
        }

        if let Some((_, ear_i)) = best_ear {
            let m = ring.len();
            let g0 = global_ids[ring[(ear_i + m - 1) % m]];
            let g1 = global_ids[ring[ear_i]];
            let g2 = global_ids[ring[(ear_i + 1) % m]];
            if g0 != g1
                && g1 != g2
                && g2 != g0
                && tri_area_sq(verts[g0 as usize], verts[g1 as usize], verts[g2 as usize])
                    > eps * eps
            {
                out_tris.push(sort_tri_ids([g0, g1, g2]));
            }
            ring.remove(ear_i);
        } else if ring.len() == m {
            let mut drop_i = None;
            let mut best_abs = f64::MAX;
            for i in 0..m {
                let prev = pts2[ring[(i + m - 1) % m]];
                let curr = pts2[ring[i]];
                let next = pts2[ring[(i + 1) % m]];
                let a2 = abs_f64(cross2(prev, curr, next));
                if a2 < best_abs {
                    best_abs = a2;
                    drop_i = Some(i);
                }
            }
            if let Some(di) = drop_i {
                ring.remove(di);
            } else {
                break;
            }
        }
    }

    if ring.len() == 3 {
        let g0 = global_ids[ring[0]];
        let g1 = global_ids[ring[1]];
        let g2 = global_ids[ring[2]];
        if g0 != g1
            && g1 != g2
            && g2 != g0
            && tri_area_sq(verts[g0 as usize], verts[g1 as usize], verts[g2 as usize]) > eps * eps
        {
            out_tris.push(sort_tri_ids([g0, g1, g2]));
        }
    }
}

/// Fast indexed cross-section capper: scans ONLY edges with both endpoints on the cut plane!
fn cap_open_plane_boundary_indexed(
    side_tris: &[[u32; 3]],
    verts: &[DVec3],
    on_plane: &[bool],
    normal: DVec3,
    extent: f64,
) -> Vec<[u32; 3]> {
    if side_tris.is_empty() {
        return Vec::new();
    }
    let mut plane_edge_counts: BTreeMap<(u32, u32), u32> = BTreeMap::new();
    for &[a, b, c] in side_tris {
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
    let min_area = 1.0e-10 * max_f64(extent * extent, 1.0e-8);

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
    coplanar: &[[u32; 3]],
    neg_tris: &mut Vec<[u32; 3]>,
    pos_tris: &mut Vec<[u32; 3]>,
    on_plane: &[bool],
) {
    if coplanar.is_empty() {
        return;
    }

    let collect_plane_edges = |tris: &[[u32; 3]]| -> (BTreeSet<(u32, u32)>, BTreeSet<u32>) {
        let mut edges = BTreeSet::new();
        let mut vset = BTreeSet::new();
        for &[a, b, c] in tris {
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
    for (t, &[a, b, c]) in coplanar.iter().enumerate() {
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
            let [a, b, c] = coplanar[t];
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
    let eps = 1.0e-6 * max_f64(extent, 1.0);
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

    let mut neg_tris: Vec<[u32; 3]> = Vec::with_capacity(mesh.tris.len() / 2 + 8);
    let mut pos_tris: Vec<[u32; 3]> = Vec::with_capacity(mesh.tris.len() / 2 + 8);
    let mut coplanar: Vec<[u32; 3]> = Vec::new();
    let area_eps = eps * eps;

    let mut get_cut =
        |u: u32, v: u32, cut_verts: &mut Vec<DVec3>, on_plane: &mut Vec<bool>| -> u32 {
            let key = if u < v { (u, v) } else { (v, u) };
            if let Some(&id) = edge_cuts.get(&key) {
                return id;
            }
            let du = dists[key.0 as usize];
            let dv = dists[key.1 as usize];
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

    for &[i0, i1, i2] in &mesh.tris {
        let d0 = dists[i0 as usize];
        let d1 = dists[i1 as usize];
        let d2 = dists[i2 as usize];
        let min_d = min_f64(d0, min_f64(d1, d2));
        let max_d = max_f64(d0, max_f64(d1, d2));

        if max_d <= eps && min_d >= -eps {
            coplanar.push([i0, i1, i2]);
        } else if max_d <= eps {
            neg_tris.push([i0, i1, i2]);
        } else if min_d >= -eps {
            pos_tris.push([i0, i1, i2]);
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
                        ) > area_eps
                    {
                        dst.push(sort_tri_ids([poly[0], poly[1], poly[2]]));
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
                            ) > area_eps
                        {
                            dst.push(sort_tri_ids([a, b, c]));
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
        neg_tris.extend(neg_caps);
        pos_tris.extend(pos_caps);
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
    fn build(
        mesh: IndexedMesh,
        depth: u32,
        global_diag: f64,
        sample_budget: usize,
        hull_vert_cap: usize,
        compute_rv: bool,
    ) -> Option<Self> {
        if mesh.tris.is_empty() || mesh.verts.len() < 4 {
            return None;
        }
        let aabb = mesh.aabb();
        let hull = F64Hull::from_unique_sorted(&mesh.verts, hull_vert_cap)?;
        let bvh = Arc::new(TriBvh::build(&mesh));
        let concavity =
            compute_part_concavity(&mesh, &bvh, &hull, global_diag, sample_budget, compute_rv);
        Some(Self {
            mesh,
            bvh,
            aabb,
            hull_verts: hull.verts,
            hull_volume: hull.volume,
            concavity,
            depth,
        })
    }

    #[inline]
    fn canonical_key(&self) -> DVec3 {
        self.mesh.min_vertex()
    }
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
        if dirs.iter().any(|&d| abs_f64(d.dot(cn)) > 0.999) {
            return;
        }
        dirs.push(cn);
    };

    for dir in basis.axes {
        push_dir(dir);
    }
    // Add 45° diagonal bisectors when eigenvalues tie (symmetric torus / bowl / X-cross).
    for (i, j) in [(0, 1), (0, 2), (1, 2)] {
        let va = basis.values[i];
        let vb = basis.values[j];
        let mx = max_f64(abs_f64(va), abs_f64(vb));
        if mx > 0.0 && abs_f64(va - vb) <= 0.15 * mx {
            push_dir((basis.axes[i] + basis.axes[j]) * FRAC_1_SQRT_2);
            push_dir((basis.axes[i] - basis.axes[j]) * FRAC_1_SQRT_2);
        }
    }

    let mut out: Vec<CutPlane> = Vec::with_capacity(28);
    let min_span = 1.0e-4 * max_f64(extent, 1.0);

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
    let mut children = Vec::with_capacity(neg_comps.len() + pos_comps.len());
    for comp in neg_comps.into_iter().chain(pos_comps) {
        if let Some(child) = MeshPart::build(
            comp,
            part.depth + 1,
            ctx.global_diag,
            sample_budget,
            hull_vert_cap,
            compute_rv,
        ) {
            children.push(child);
        }
    }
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

    let root_vol = max_f64(root_part.hull_volume, 1.0e-12);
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
        if iter % 4 == 0 && tracker.is_cancelled() {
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
                                        && (imm_vol < bv - 1.0e-6
                                            || (abs_f64(imm_vol - bv) <= 1.0e-6 && r_idx < bi)))))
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

    while active > 1 {
        if !tracker.report_sub(0.75, 0.90, merges_done, total_merges, VhacdStage::Merge) {
            return None;
        }
        let pairs = candidate_merge_pairs(&slots, active);
        if pairs.is_empty() {
            break;
        }

        let forced = active > params.max_convex_hulls;
        let mut best: Option<(f64, f64, usize, usize)> = None;

        for (i, j) in pairs {
            let (mut conc, vol_over, rejected) = *costs.entry((i, j)).or_insert_with(|| {
                let pa = slots[i].as_ref().expect("active slot");
                let pb = slots[j].as_ref().expect("active slot");
                let mut combined_pts =
                    Vec::with_capacity(pa.hull_verts.len() + pb.hull_verts.len());
                combined_pts.extend_from_slice(&pa.hull_verts);
                combined_pts.extend_from_slice(&pb.hull_verts);
                let Some(hull) = F64Hull::from_points(&combined_pts, 64) else {
                    return (1.0, f64::MAX, true);
                };
                let vol_over = max_f64(hull.volume - pa.hull_volume - pb.hull_volume, 0.0);
                // Defer BVH Hausdorff scoring during forced budget reduction where minimum
                // excess volume governs spatial compactness.
                let c = if forced {
                    -1.0
                } else {
                    compute_pair_concavity(pa, pb, &hull, global_diag, 48)
                };
                (c, vol_over, false)
            });

            if !forced && rejected {
                continue;
            }
            if !forced && conc < 0.0 {
                // Transitioned from forced phase to quality-preserving phase: compute pair concavity now.
                let pa = slots[i].as_ref().expect("active slot");
                let pb = slots[j].as_ref().expect("active slot");
                let mut combined_pts =
                    Vec::with_capacity(pa.hull_verts.len() + pb.hull_verts.len());
                combined_pts.extend_from_slice(&pa.hull_verts);
                combined_pts.extend_from_slice(&pb.hull_verts);
                conc = if let Some(hull) = F64Hull::from_points(&combined_pts, 64) {
                    compute_pair_concavity(pa, pb, &hull, global_diag, 48)
                } else {
                    1.0
                };
                costs.insert((i, j), (conc, vol_over, false));
            }

            let replace = match best {
                None => true,
                Some((bc, bv, bi, bj)) => {
                    if forced {
                        // Forced budget reduction: minimize excess bounding volume first so
                        // spatially compact neighbors merge cleanly without scene-wide overlap.
                        vol_over < bv - 1.0e-7
                            || (abs_f64(vol_over - bv) <= 1.0e-7
                                && (conc < bc - 1.0e-7
                                    || (abs_f64(conc - bc) <= 1.0e-7 && (i, j) < (bi, bj))))
                    } else {
                        // Quality-preserving simplification: minimize concavity, then volume overhead.
                        conc < bc - 1.0e-7
                            || (abs_f64(conc - bc) <= 1.0e-7
                                && (vol_over < bv - 1.0e-7
                                    || (abs_f64(vol_over - bv) <= 1.0e-7 && (i, j) < (bi, bj))))
                    }
                }
            };
            if replace {
                best = Some((conc, vol_over, i, j));
            }
        }

        let Some((best_conc, best_vol, i, j)) = best else {
            break;
        };
        if !forced && best_conc > params.hausdorff_threshold {
            break;
        }

        let (combined_mesh, merged_depth) = {
            let pa = slots[i].as_ref().expect("active slot");
            let pb = slots[j].as_ref().expect("active slot");
            (
                merge_two_indexed(&pa.mesh, &pb.mesh),
                pa.depth.min(pb.depth),
            )
        };

        let merged = MeshPart::build(
            combined_mesh,
            merged_depth,
            global_diag,
            EXACT_SAMPLE_BUDGET,
            192,
            true,
        );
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
            costs.insert((i, j), (1.0, f64::MAX, true));
            if forced {
                break;
            }
        }
    }

    let mut out: Vec<MeshPart> = slots.into_iter().flatten().collect();
    out.sort_unstable_by(|a, b| compare_dvec3(&a.canonical_key(), &b.canonical_key()));
    Some(out)
}

// --- Public Entry Point for `DecomposeMode::MeshCut` ---

fn cook_mesh_part(
    part: &MeshPart,
    center: DVec3,
    params: &VhacdParams,
) -> Result<ConvexHull3d, PhysicsError> {
    let radius = flush_subnormal_f32(params.convex_radius);
    let world_pts: Vec<DVec3> = part.mesh.verts.iter().map(|&v| v + center).collect();
    simplify_outer_hull(
        &world_pts,
        params.max_vertices_per_hull,
        params.enforce_fast_sat_tier,
        radius,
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
    let weld_eps = 1.0e-5 * max_f64(extent, 1.0);

    // One-shot spatial weld into compact indexed mesh representation!
    let mut flat_pts = Vec::with_capacity(raw_tris.len() * 3);
    for tri in &raw_tris {
        for &v in tri {
            flat_pts.push(canonical_dvec3(DVec3::from(v) - center));
        }
    }
    let (welded_verts, remap) = weld_dvec3_points(&flat_pts, weld_eps);
    let mut indexed_tris = Vec::with_capacity(raw_tris.len());
    for t in 0..raw_tris.len() {
        let a = remap[t * 3];
        let b = remap[t * 3 + 1];
        let c = remap[t * 3 + 2];
        if a != b && b != c && c != a {
            indexed_tris.push(sort_tri_ids([a, b, c]));
        }
    }
    let root_mesh = IndexedMesh::compact(&welded_verts, &indexed_tris);
    if root_mesh.tris.is_empty() {
        return Err(DegenerateShape);
    }

    // Check whether the input mesh is predominantly closed (enable cross-section capping).
    let cap_boundaries = {
        let mut e_cnt: BTreeMap<(u32, u32), u32> = BTreeMap::new();
        for &[a, b, c] in &root_mesh.tris {
            for (u, v) in [(a, b), (b, c), (c, a)] {
                let key = if u < v { (u, v) } else { (v, u) };
                *e_cnt.entry(key).or_insert(0) += 1;
            }
        }
        let open = e_cnt.values().filter(|&&c| c == 1).count();
        e_cnt.is_empty() || open * 4 <= e_cnt.len()
    };

    if !tracker.report(0.08, VhacdStage::LabelIslands) {
        return Ok(None);
    }

    let mut comps = extract_indexed_components(&root_mesh.verts, &root_mesh.tris);
    if comps.is_empty() {
        return Err(DegenerateShape);
    }

    let precluster_gate = params.max_convex_hulls.max(64);
    let precluster_target = if params.max_convex_hulls <= 1 {
        1
    } else {
        (2 * params.max_convex_hulls).min(128)
    };
    let was_preclustered = comps.len() > precluster_gate && comps.len() > precluster_target;
    if was_preclustered {
        let local_lo = world_lo - center;
        comps = precluster_mesh_morton(comps, local_lo, span, precluster_target);
    }

    let mut parts: Vec<MeshPart> = Vec::with_capacity(comps.len());
    for comp in comps {
        if let Some(p) = MeshPart::build(comp, 0, global_diag, EXACT_SAMPLE_BUDGET, 192, true) {
            parts.push(p);
        }
    }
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
    if !was_preclustered && params.max_convex_hulls > 1 && params.max_recursion_depth > 0 {
        let split_limit = if parts.len() > params.max_convex_hulls {
            (3 * parts.len())
                .min(96)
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

    let mut survived: Vec<(MeshPart, ConvexHull3d)> = Vec::with_capacity(parts.len());
    let mut failed: Vec<MeshPart> = Vec::new();
    let cook_total = parts.len();

    for (idx, part) in parts.into_iter().enumerate() {
        if !tracker.report_sub(0.90, 0.99, idx, cook_total, VhacdStage::Cook) {
            return Ok(None);
        }
        match cook_mesh_part(&part, center, params) {
            Ok(hull) => survived.push((part, hull)),
            Err(DegenerateShape) => failed.push(part),
            Err(e) => return Err(e),
        }
    }

    // Recover thin sliver sub-parts by absorbing them into nearest surviving neighbor.
    if survived.is_empty() {
        if failed.len() <= 1 {
            return Err(DegenerateShape);
        }
        let mut iter = failed.into_iter();
        let mut combined_mesh = iter.next().ok_or(DegenerateShape)?.mesh;
        for f in iter {
            combined_mesh = merge_two_indexed(&combined_mesh, &f.mesh);
        }
        let combined = MeshPart::build(
            combined_mesh,
            0,
            global_diag,
            EXACT_SAMPLE_BUDGET,
            192,
            true,
        )
        .ok_or(DegenerateShape)?;
        let hull = cook_mesh_part(&combined, center, params)?;
        survived.push((combined, hull));
    } else if !failed.is_empty() {
        for sliver in failed {
            let Some((best_idx, _)) =
                survived
                    .iter()
                    .enumerate()
                    .min_by(|&(ai, (ah, _)), &(bi, (bh, _))| {
                        aabb_dist_sq_dvec3(ah.aabb, sliver.aabb)
                            .total_cmp(&aabb_dist_sq_dvec3(bh.aabb, sliver.aabb))
                            .then(ai.cmp(&bi))
                    })
            else {
                continue;
            };
            let combined_mesh = merge_two_indexed(&survived[best_idx].0.mesh, &sliver.mesh);
            if let Some(merged) = MeshPart::build(
                combined_mesh,
                survived[best_idx].0.depth,
                global_diag,
                EXACT_SAMPLE_BUDGET,
                192,
                true,
            ) && let Ok(hull) = cook_mesh_part(&merged, center, params)
            {
                survived[best_idx] = (merged, hull);
            }
        }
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
}
