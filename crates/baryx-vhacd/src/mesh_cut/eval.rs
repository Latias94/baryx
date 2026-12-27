use super::{
    mesh::{IndexedMesh, canonical_dvec3, cbrt_f64},
    planes::MeshPart,
};
use crate::{
    bvh::TriBvh,
    hull::compare_dvec3,
    quickhull::{self, HullPolicy},
};
use alloc::{vec, vec::Vec};
use baryx_foundation::math::{DVec3, abs_f64, clamp_f64, max_f64, min_f64, sqrt_f64};
use core::f64::consts::PI;

// --- Fast Deterministic f64 Quickhull with Conflict Lists ---

pub(super) struct F64Hull {
    pub(super) verts: Vec<DVec3>,
    pub(super) planes: Vec<(DVec3, f64)>,
    pub(super) faces: Vec<[DVec3; 3]>,
    pub(super) volume: f64,
}

impl F64Hull {
    /// Builds a deterministic f64 convex hull from canonically sorted unique `pts`.
    pub(super) fn from_unique_sorted(pts: &[DVec3], max_verts: usize) -> Option<Self> {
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
        let hull = quickhull::build(pts, max_verts, 1.0e-7 * scale, HullPolicy::MeshCut)?;
        let verts = hull.vertices(pts);
        let quickhull::Hull { faces, interior } = hull;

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

fn sample_indexed_stratified_into(
    mesh: &IndexedMesh,
    budget: usize,
    areas: &mut Vec<f64>,
    samples: &mut Vec<DVec3>,
) {
    areas.clear();
    samples.clear();
    if mesh.tris.is_empty() || budget == 0 {
        return;
    }
    areas.reserve(mesh.tris.len());
    let mut total_area = 0.0;
    for [a, b, c] in mesh.triangles() {
        total_area += 0.5 * (b - a).cross(c - a).length();
        areas.push(total_area);
    }
    if total_area <= 0.0 || !total_area.is_finite() {
        return;
    }
    samples.reserve(budget);
    let step = total_area / budget as f64;
    let mut ti = 0;
    for k in 0..budget {
        let target = (k as f64 + 0.5) * step;
        while ti + 1 < areas.len() && areas[ti] < target {
            ti += 1;
        }
        let [a, b, c] = mesh.triangle(mesh.tris[ti]);
        samples.push((a + b + c) / 3.0);
    }
}

/// Fast winding-invariant enclosed volume of a closed orientable 2-manifold.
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
    scratch: &mut ConcavityScratch,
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
    sample_indexed_stratified_into(
        mesh,
        sample_budget,
        &mut scratch.areas,
        &mut scratch.samples,
    );
    for &p in &scratch.samples {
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
    sample_tris_stratified_into(
        &hull.faces,
        sample_budget,
        &mut scratch.areas,
        &mut scratch.samples,
    );
    let mut max_rev_sq = 0.0;
    for &q in &scratch.samples {
        let d2 = bvh.dist_sq(q, &mut scratch.bvh_stack);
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
