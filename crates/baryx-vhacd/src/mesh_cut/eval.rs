use super::{
    mesh::{IndexedMesh, canonical_dvec3, cbrt_f64},
    planes::MeshPart,
};
use crate::hull::compare_dvec3;
use alloc::{collections::BTreeMap, vec, vec::Vec};
use baryx_foundation::math::{DVec3, abs_f64, clamp_f64, max_f64, min_f64, sqrt_f64};
use core::f64::consts::PI;

// --- Fast Deterministic f64 Quickhull with Conflict Lists ---

pub(super) struct F64Hull {
    pub(super) verts: Vec<DVec3>,
    pub(super) planes: Vec<(DVec3, f64)>,
    pub(super) faces: Vec<[DVec3; 3]>,
    pub(super) volume: f64,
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
    pub(super) fn from_unique_sorted(pts: &[DVec3], max_verts: usize) -> Option<Self> {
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
    pub(super) fn from_aabb_fallback(lo: DVec3, hi: DVec3) -> Option<Self> {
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

use crate::concavity::closest_point_on_triangle;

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

pub(super) struct TriBvh {
    tris: Vec<[DVec3; 3]>,
    nodes: Vec<TriBvhNode>,
}

impl TriBvh {
    pub(super) fn build(mesh: &IndexedMesh) -> Self {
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

    pub(super) fn dist_sq(&self, p: DVec3, stack: &mut Vec<u32>) -> f64 {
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
pub(super) struct ConcavityScratch {
    pub(super) areas: Vec<f64>,
    pub(super) samples: Vec<DVec3>,
    pub(super) bvh_stack: Vec<u32>,
    pub(super) combined_pts: Vec<DVec3>,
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

pub(super) fn sample_tris_stratified(tris: &[[DVec3; 3]], budget: usize) -> Vec<DVec3> {
    let mut areas = Vec::new();
    let mut samples = Vec::new();
    sample_tris_stratified_into(tris, budget, &mut areas, &mut samples);
    samples
}

pub(super) fn sample_indexed_stratified(mesh: &IndexedMesh, budget: usize) -> Vec<DVec3> {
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
pub(super) fn closed_manifold_volume_indexed(mesh: &IndexedMesh) -> Option<f64> {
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
pub(super) fn compute_part_concavity(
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
pub(super) fn compute_pair_concavity(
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
