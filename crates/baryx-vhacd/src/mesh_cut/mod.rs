//! CoACD-style direct mesh-surface cutting with two-sided Hausdorff + volumetric concavity
//! scoring, hole-aware 2D ear-clipping boundary capping, and deterministic SplitMix64 MCTS lookahead.

mod clip;
mod eval;
mod mesh;
mod planes;
mod search;

#[cfg(test)]
mod tests;

use eval::ConcavityScratch;
use mesh::{
    IndexedMesh, aabb_dist_sq_dvec3, canonical_dvec3, dedup_exact_dvec3_points,
    extract_indexed_components, merge_two_indexed, precluster_mesh_morton, sort_tri_ids,
};
use planes::{MeshPart, PartEvaluation, build_parts_retaining_all};
use search::{mcts_split, merge_mesh_parts};

use crate::{
    VhacdOutput, VhacdParams, VhacdStage,
    hull::{compare_dvec3, hull_volume, simplify_outer_hull},
    input::canonical_triangles,
    observer::ProgressTracker,
    split::split_limit,
};
use alloc::{collections::BTreeMap, vec, vec::Vec};
use baryx_foundation::{
    error::PhysicsError::{self, DegenerateShape},
    math::{DVec3, Vec3, flush_subnormal_f32, max_f64},
};
use baryx_geom3d::ConvexHull3d;

const CUT_EPS: f64 = 1.0e-6;

#[derive(Clone, Copy)]
struct CutContext {
    global_diag: f64,
    extent: f64,
    cap_boundaries: bool,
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

    let raw_tris = canonical_triangles(vertices, indices)?;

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
    let mut scratch = ConcavityScratch::default();
    let mut surfaces = planes::Surfaces::default();
    let mut parts = build_parts_retaining_all(
        &surfaces.prepare(comps),
        &mut surfaces,
        depth_at,
        global_diag,
        PartEvaluation::EXACT,
        &mut scratch,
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
        let split_limit = split_limit(parts.len(), params.max_convex_hulls);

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

            let cut = mcts_split(&parts[i], ctx, params, split_step, tracker, &mut scratch);
            if tracker.is_cancelled() {
                return Ok(None);
            }
            split_step += 1;

            if let Some(children) = cut {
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
        let first = iter.next().ok_or(DegenerateShape)?;
        let second = iter.next().ok_or(DegenerateShape)?;
        let mut combined_mesh = merge_two_indexed(&first.mesh, &second.mesh);
        for f in iter {
            combined_mesh = merge_two_indexed(&combined_mesh, &f.mesh);
        }
        let combined = MeshPart::build(
            combined_mesh,
            0,
            global_diag,
            PartEvaluation::EXACT,
            true,
            &mut scratch,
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
                if let Some(merged) = MeshPart::build(
                    combined_mesh,
                    survived[idx].0.depth,
                    global_diag,
                    PartEvaluation::EXACT,
                    true,
                    &mut scratch,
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
            let mut all_parts = survived.into_iter().map(|(p, _)| p).chain(unabsorbed);
            let first = all_parts.next().ok_or(DegenerateShape)?;
            let second = all_parts.next().ok_or(DegenerateShape)?;
            let mut combined_mesh = merge_two_indexed(&first.mesh, &second.mesh);
            for m in all_parts {
                combined_mesh = merge_two_indexed(&combined_mesh, &m.mesh);
            }
            let combined = MeshPart::build(
                combined_mesh,
                0,
                global_diag,
                PartEvaluation::EXACT,
                true,
                &mut scratch,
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
