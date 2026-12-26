//! Deterministic mesh topology sanitizer and geometric diagnostics (`#![no_std]`).

use crate::input::compare_vec3;
use alloc::{
    collections::{BTreeMap, BTreeSet},
    vec,
    vec::Vec,
};
use baryx_foundation::{
    error::PhysicsError::{self, CapacityExceeded, InvalidParameter, NonFinite},
    math::{DVec3, Vec3, canonicalize_zero_f32, clamp_f64, max_f64, sqrt_f64},
};

const MAX_INPUT_VERTICES: usize = 1 << 20;
const MAX_INPUT_TRIANGLES: usize = 1 << 20;

/// Configuration for [`sanitize_mesh`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SanitizeParams {
    /// Maximum Euclidean distance for deterministic spatial-grid vertex welding (`>= 0.0`).
    /// Defaults to `1.0e-5`.
    pub weld_tolerance: f32,
    /// Minimum triangle area; triangles with area `<= min_triangle_area` are removed (`>= 0.0`).
    /// Defaults to `1.0e-10`.
    pub min_triangle_area: f32,
    /// Maximum point-to-segment distance for reporting T-junction candidates (`>= 0.0`).
    ///
    /// A surviving vertex `p` is reported against an edge `(a, b)` when `p` projects strictly
    /// into the open segment `0 < t < 1`, stays strictly farther than `t_junction_tolerance`
    /// from both endpoints `a` and `b` (edges of length `<= 2 * t_junction_tolerance` are
    /// therefore excluded), and lies within `t_junction_tolerance` of the segment.
    /// When set to `0.0`, exact collinear vertices strictly inside the open segment `(a, b)`
    /// are still detected. Defaults to `1.0e-4`.
    pub t_junction_tolerance: f32,
    /// Remove duplicate triangles sharing the same canonical vertex set. Defaults to `true`.
    pub remove_duplicate_faces: bool,
}

impl Default for SanitizeParams {
    fn default() -> Self {
        Self {
            weld_tolerance: 1.0e-5,
            min_triangle_area: 1.0e-10,
            t_junction_tolerance: 1.0e-4,
            remove_duplicate_faces: true,
        }
    }
}

impl SanitizeParams {
    /// Validates finiteness and non-negativity of all sanitizer tolerances.
    pub fn validate(&self) -> Result<(), PhysicsError> {
        if !self.weld_tolerance.is_finite()
            || !self.min_triangle_area.is_finite()
            || !self.t_junction_tolerance.is_finite()
        {
            return Err(NonFinite);
        }
        if self.weld_tolerance < 0.0
            || self.min_triangle_area < 0.0
            || self.t_junction_tolerance < 0.0
        {
            return Err(InvalidParameter);
        }
        Ok(())
    }
}

/// Topology and cleanup diagnostics produced by [`sanitize_mesh`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct MeshDiagnostics {
    /// Input vertex count before welding.
    pub input_vertices: usize,
    /// Output vertex count after welding and orphan compaction.
    pub output_vertices: usize,
    /// Number of input vertices merged into existing spatial clusters.
    pub welded_vertices: usize,
    /// Input triangle count before cleanup.
    pub input_triangles: usize,
    /// Surviving triangle count after removing degenerate and duplicate faces.
    pub output_triangles: usize,
    /// Number of zero-area, collapsed-index, or sliver triangles removed.
    pub degenerate_triangles_removed: usize,
    /// Number of duplicate triangles removed.
    pub duplicate_triangles_removed: usize,
    /// Number of undirected edges referenced by exactly 1 surviving triangle.
    pub boundary_edges: usize,
    /// Number of undirected edges referenced by more than 2 surviving triangles.
    pub non_manifold_edges: usize,
    /// Number of `(edge, vertex)` T-junction candidates where a surviving vertex projects
    /// strictly inside another surviving edge (`0 < t < 1`), stays strictly farther than
    /// `t_junction_tolerance` from both endpoints, and lies within `t_junction_tolerance` of
    /// the edge (including exact collinear interior vertices when `t_junction_tolerance == 0.0`).
    pub t_junction_count: usize,
}

#[inline]
fn canonical_vec3(v: Vec3) -> Vec3 {
    let f = v.flush_subnormal();
    Vec3::new(
        canonicalize_zero_f32(f.x),
        canonicalize_zero_f32(f.y),
        canonicalize_zero_f32(f.z),
    )
}

#[inline]
fn floor_to_i64(x: f64) -> i64 {
    const MAX_SAFE_INT_COORD: f64 = 4.5e15;
    if !x.is_finite() {
        return 0;
    }
    let clamped = clamp_f64(x, -MAX_SAFE_INT_COORD, MAX_SAFE_INT_COORD);
    let i = clamped as i64;
    if (i as f64) > clamped { i - 1 } else { i }
}

/// Deterministic `O(N log N)` spatial-grid vertex welding without `HashMap`.
///
/// Inside a cubic cell of side `h = tol`, sphere packing guarantees at most 8 mutually
/// separated (`dist > tol`) cluster representatives can coexist per cell, preventing
/// quadratic blowups even for large `weld_tolerance`.
fn weld_vertices(vertices: &[Vec3], tol: f32) -> (Vec<Vec3>, Vec<u32>, usize) {
    let n = vertices.len();
    if n == 0 {
        return (Vec::new(), Vec::new(), 0);
    }

    let clean: Vec<Vec3> = vertices.iter().copied().map(canonical_vec3).collect();
    let mut order: Vec<usize> = (0..n).collect();
    order.sort_unstable_by(|&a, &b| compare_vec3(&clean[a], &clean[b]).then(a.cmp(&b)));

    if tol == 0.0 {
        let mut out_verts: Vec<Vec3> = Vec::with_capacity(n);
        let mut remap = vec![0u32; n];
        for idx in order {
            let p = clean[idx];
            if let Some(last) = out_verts.last()
                && compare_vec3(last, &p).is_eq()
            {
                remap[idx] = (out_verts.len() - 1) as u32;
            } else {
                remap[idx] = out_verts.len() as u32;
                out_verts.push(p);
            }
        }
        let welded = n.saturating_sub(out_verts.len());
        return (out_verts, remap, welded);
    }

    let tol_f64 = tol as f64;
    let tol_sq = tol_f64 * tol_f64;

    let mut min_p = DVec3::splat(f64::MAX);
    let mut max_p = DVec3::splat(f64::MIN);
    for &p in &clean {
        let dp = DVec3::from(p);
        min_p = min_p.min(dp);
        max_p = max_p.max(dp);
    }
    let span = max_p - min_p;
    let max_span = max_f64(span.x, max_f64(span.y, span.z));
    const MAX_GRID_CELLS: f64 = 4.0e15;
    let mut cell_size = max_f64(tol_f64, 1.0e-12);
    if !max_span.is_finite() {
        cell_size = max_f64(cell_size, 1.0e30);
    } else if max_span / cell_size > MAX_GRID_CELLS {
        cell_size = max_span / MAX_GRID_CELLS;
    }
    let inv_cell = 1.0 / cell_size;

    let cell_of = |p: DVec3| -> [i64; 3] {
        let d = (p - min_p) * inv_cell;
        [floor_to_i64(d.x), floor_to_i64(d.y), floor_to_i64(d.z)]
    };

    let mut grid: BTreeMap<[i64; 3], Vec<usize>> = BTreeMap::new();
    let mut reps: Vec<DVec3> = Vec::new();
    let mut sums: Vec<DVec3> = Vec::new();
    let mut counts: Vec<u32> = Vec::new();
    let mut raw_cluster = vec![0usize; n];

    for idx in order {
        let p = DVec3::from(clean[idx]);
        let c = cell_of(p);
        let mut best_rep: Option<(f64, usize)> = None;
        for dx in -1..=1 {
            for dy in -1..=1 {
                for dz in -1..=1 {
                    let key = [c[0] + dx, c[1] + dy, c[2] + dz];
                    if let Some(bucket) = grid.get(&key) {
                        // `order` visits points in non-decreasing `x`, so every bucket's
                        // representatives are sorted by `x` ascending. Walking in reverse
                        // lets us stop as soon as `p.x - rep.x > tol`, preventing O(N^2)
                        // bucket scans even when extreme outliers enlarge `cell_size`.
                        for &rep_id in bucket.iter().rev() {
                            let dx_coord = p.x - reps[rep_id].x;
                            if dx_coord * dx_coord > tol_sq {
                                break;
                            }
                            let d2 = (p - reps[rep_id]).length_squared();
                            if d2 <= tol_sq {
                                let replace = match best_rep {
                                    None => true,
                                    Some((bd2, bid)) => d2 < bd2 || (d2 == bd2 && rep_id < bid),
                                };
                                if replace {
                                    best_rep = Some((d2, rep_id));
                                }
                            }
                        }
                    }
                }
            }
        }
        let cluster_id = if let Some((_, rep_id)) = best_rep {
            sums[rep_id] += p;
            counts[rep_id] += 1;
            rep_id
        } else {
            let rep_id = reps.len();
            reps.push(p);
            sums.push(p);
            counts.push(1);
            grid.entry(c).or_default().push(rep_id);
            rep_id
        };
        raw_cluster[idx] = cluster_id;
    }

    let cluster_count = reps.len();
    let mut cluster_pos: Vec<(Vec3, usize)> = (0..cluster_count)
        .map(|cid| {
            let avg = sums[cid] / f64::from(counts[cid]);
            let v = canonical_vec3(avg.sub_to_f32(DVec3::ZERO));
            (v, cid)
        })
        .collect();
    cluster_pos.sort_unstable_by(|a, b| compare_vec3(&a.0, &b.0).then(a.1.cmp(&b.1)));

    let mut cluster_to_out = vec![0u32; cluster_count];
    let mut out_verts = Vec::with_capacity(cluster_count);
    for (new_id, (v, old_cid)) in cluster_pos.into_iter().enumerate() {
        cluster_to_out[old_cid] = new_id as u32;
        out_verts.push(v);
    }

    let mut remap = vec![0u32; n];
    for i in 0..n {
        remap[i] = cluster_to_out[raw_cluster[i]];
    }
    let welded = n.saturating_sub(out_verts.len());
    (out_verts, remap, welded)
}

struct PointBvhNode {
    lo: DVec3,
    hi: DVec3,
    left: u32,
    right: u32,
    start: u32,
    count: u32,
}

struct PointBvh {
    items: Vec<(DVec3, u32)>,
    nodes: Vec<PointBvhNode>,
}

impl PointBvh {
    fn build(verts: &[Vec3]) -> Self {
        let items: Vec<(DVec3, u32)> = verts
            .iter()
            .enumerate()
            .map(|(i, &v)| (DVec3::from(v), i as u32))
            .collect();
        let mut bvh = Self {
            items,
            nodes: Vec::new(),
        };
        if !bvh.items.is_empty() {
            let count = bvh.items.len();
            bvh.nodes.reserve(count * 2);
            bvh.build_node(0, count);
        }
        bvh
    }

    fn build_node(&mut self, start: usize, end: usize) -> u32 {
        let mut lo = DVec3::splat(f64::MAX);
        let mut hi = DVec3::splat(f64::MIN);
        for &(p, _) in &self.items[start..end] {
            lo = lo.min(p);
            hi = hi.max(p);
        }
        let node_idx = self.nodes.len() as u32;
        let count = end - start;
        if count <= 8 {
            self.nodes.push(PointBvhNode {
                lo,
                hi,
                left: 0,
                right: 0,
                start: start as u32,
                count: count as u32,
            });
            return node_idx;
        }
        let span = (hi - lo).to_array();
        let axis = if span[0] >= span[1] && span[0] >= span[2] {
            0
        } else if span[1] >= span[2] {
            1
        } else {
            2
        };
        let mid = start + count / 2;
        self.items[start..end].sort_unstable_by(|a, b| {
            a.0.to_array()[axis]
                .total_cmp(&b.0.to_array()[axis])
                .then(a.1.cmp(&b.1))
        });
        self.nodes.push(PointBvhNode {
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

    fn count_t_junctions_on_edge(
        &self,
        u: u32,
        v: u32,
        a: DVec3,
        b: DVec3,
        tol: f64,
        stack: &mut Vec<u32>,
    ) -> usize {
        if self.nodes.is_empty() {
            return 0;
        }
        let ab = b - a;
        let len_sq = ab.length_squared();
        if len_sq <= 0.0 || !len_sq.is_finite() {
            return 0;
        }
        let len = sqrt_f64(len_sq);
        let tol_sq = tol * tol;
        // Require the vertex to stay strictly inside the open edge (more than tol away from endpoints).
        if len <= 2.0 * tol {
            return 0;
        }
        let pad = DVec3::splat(tol);
        let q_lo = a.min(b) - pad;
        let q_hi = a.max(b) + pad;

        stack.clear();
        stack.push(0u32);
        let mut found = 0usize;
        while let Some(idx) = stack.pop() {
            let node = &self.nodes[idx as usize];
            if node.hi.x < q_lo.x
                || node.lo.x > q_hi.x
                || node.hi.y < q_lo.y
                || node.lo.y > q_hi.y
                || node.hi.z < q_lo.z
                || node.lo.z > q_hi.z
            {
                continue;
            }
            if node.count > 0 {
                let s = node.start as usize;
                let e = s + node.count as usize;
                for &(p, wid) in &self.items[s..e] {
                    if wid == u || wid == v {
                        continue;
                    }
                    let ap = p - a;
                    let dot = ap.dot(ab);
                    if dot <= 0.0 || dot >= len_sq {
                        continue;
                    }
                    if ap.length_squared() <= tol_sq || (p - b).length_squared() <= tol_sq {
                        continue;
                    }
                    if tol == 0.0 {
                        if ap.cross(ab).length_squared() == 0.0 {
                            found += 1;
                        }
                    } else {
                        let t = dot / len_sq;
                        let proj = a + ab * t;
                        if (p - proj).length_squared() <= tol_sq {
                            found += 1;
                        }
                    }
                }
            } else {
                stack.push(node.right);
                stack.push(node.left);
            }
        }
        found
    }
}

/// Sanitized mesh vertices, compacted triangle indices, and topology diagnostics.
pub type SanitizedMesh = (Vec<Vec3>, Vec<[u32; 3]>, MeshDiagnostics);

/// Deterministically welds nearby vertices, drops degenerate/duplicate triangles, and
/// computes topological diagnostics (boundary edges, non-manifold edges, T-junctions).
///
/// # Errors
/// - [`PhysicsError::NonFinite`] if any vertex coordinate or parameter is NaN/infinite.
/// - [`PhysicsError::InvalidParameter`] if any parameter is negative or any triangle index is out of bounds.
/// - [`PhysicsError::CapacityExceeded`] if `vertices.len()` or `indices.len()` exceeds `1,048,576`.
pub fn sanitize_mesh(
    vertices: &[Vec3],
    indices: &[[u32; 3]],
    params: &SanitizeParams,
) -> Result<SanitizedMesh, PhysicsError> {
    params.validate()?;
    if vertices.len() > MAX_INPUT_VERTICES || indices.len() > MAX_INPUT_TRIANGLES {
        return Err(CapacityExceeded);
    }
    if vertices.iter().any(|v| !v.is_finite()) {
        return Err(NonFinite);
    }
    for &tri in indices {
        for idx in tri {
            if idx as usize >= vertices.len() {
                return Err(InvalidParameter);
            }
        }
    }

    let mut diag = MeshDiagnostics {
        input_vertices: vertices.len(),
        input_triangles: indices.len(),
        ..Default::default()
    };

    if vertices.is_empty() {
        return Ok((Vec::new(), Vec::new(), diag));
    }

    let (welded_verts, remap, welded_count) = weld_vertices(vertices, params.weld_tolerance);
    diag.welded_vertices = welded_count;

    if indices.is_empty() {
        diag.output_vertices = welded_verts.len();
        return Ok((welded_verts, Vec::new(), diag));
    }

    let min_area_f64 = params.min_triangle_area as f64;
    let mut seen_faces: BTreeSet<[u32; 3]> = BTreeSet::new();
    let mut surviving_tris: Vec<[u32; 3]> = Vec::with_capacity(indices.len());

    for &[i0, i1, i2] in indices {
        let a = remap[i0 as usize];
        let b = remap[i1 as usize];
        let c = remap[i2 as usize];
        if a == b || b == c || c == a {
            diag.degenerate_triangles_removed += 1;
            continue;
        }
        let va = DVec3::from(welded_verts[a as usize]);
        let vb = DVec3::from(welded_verts[b as usize]);
        let vc = DVec3::from(welded_verts[c as usize]);
        let area = 0.5 * (vb - va).cross(vc - va).length();
        if !area.is_finite() || area <= min_area_f64 {
            diag.degenerate_triangles_removed += 1;
            continue;
        }
        let mut canonical_key = [a, b, c];
        canonical_key.sort_unstable();
        if params.remove_duplicate_faces && !seen_faces.insert(canonical_key) {
            diag.duplicate_triangles_removed += 1;
            continue;
        }
        surviving_tris.push([a, b, c]);
    }

    // Compact vertices referenced by surviving triangles while preserving canonical order.
    let mut used = vec![false; welded_verts.len()];
    for &[a, b, c] in &surviving_tris {
        used[a as usize] = true;
        used[b as usize] = true;
        used[c as usize] = true;
    }
    let mut compact_remap = vec![u32::MAX; welded_verts.len()];
    let mut out_verts = Vec::with_capacity(welded_verts.len());
    for (old_idx, &is_used) in used.iter().enumerate() {
        if is_used {
            compact_remap[old_idx] = out_verts.len() as u32;
            out_verts.push(welded_verts[old_idx]);
        }
    }
    for tri in &mut surviving_tris {
        tri[0] = compact_remap[tri[0] as usize];
        tri[1] = compact_remap[tri[1] as usize];
        tri[2] = compact_remap[tri[2] as usize];
    }

    // Analyze undirected edges for boundary & non-manifold counts.
    let mut edge_uses: BTreeMap<(u32, u32), u32> = BTreeMap::new();
    for &[a, b, c] in &surviving_tris {
        for (u, v) in [(a, b), (b, c), (c, a)] {
            let key = if u < v { (u, v) } else { (v, u) };
            *edge_uses.entry(key).or_insert(0) += 1;
        }
    }
    for &uses in edge_uses.values() {
        if uses == 1 {
            diag.boundary_edges += 1;
        } else if uses > 2 {
            diag.non_manifold_edges += 1;
        }
    }

    // Detect T-junctions using a deterministic vertex BVH (including exact collinear
    // open-interval vertices when `t_junction_tolerance == 0.0`).
    if !edge_uses.is_empty() && out_verts.len() >= 3 {
        let bvh = PointBvh::build(&out_verts);
        let tol = params.t_junction_tolerance as f64;
        let mut stack = Vec::with_capacity(32);
        let mut t_count = 0usize;
        for &(u, v) in edge_uses.keys() {
            let a = DVec3::from(out_verts[u as usize]);
            let b = DVec3::from(out_verts[v as usize]);
            t_count += bvh.count_t_junctions_on_edge(u, v, a, b, tol, &mut stack);
        }
        diag.t_junction_count = t_count;
    }

    diag.output_vertices = out_verts.len();
    diag.output_triangles = surviving_tris.len();

    Ok((out_verts, surviving_tris, diag))
}
