use crate::{
    ConvexHull3d, PhysicsError, VhacdOutput, VhacdParams, VhacdStage,
    bvh::TriBvh,
    concavity::{Part, aabb_dist_sq, union_aabb},
    hull::{compare_dvec3, hull_volume, simplify_outer_hull},
    input::Mesh,
    observer::ProgressTracker,
};
use alloc::vec::Vec;
use baryx_foundation::math::{DVec3, flush_subnormal_f32};
use baryx_geom3d::HullDispatchTier;

fn inside_slabs(p_local: DVec3, slabs: &[(DVec3, f64)], tol: f64) -> bool {
    slabs.iter().all(|&(n, d)| n.dot(p_local) <= d + tol)
}

fn part_poly_world_points(part: &Part, mesh: &Mesh) -> Vec<DVec3> {
    let mut pts: Vec<DVec3> = part
        .polys
        .iter()
        .flatten()
        .map(|&p| mesh.frame_rot * p)
        .collect();
    pts.sort_unstable_by(compare_dvec3);
    pts.dedup();
    pts
}

fn part_voxel_world_points(part: &Part, mesh: &Mesh) -> Vec<DVec3> {
    part.hull
        .corners
        .iter()
        .map(|&c| mesh.frame_rot * mesh.grid_corner_to_local(c))
        .collect()
}

fn shrink_wrap_hull(
    base_hull: &ConvexHull3d,
    part: &Part,
    mesh: &Mesh,
    params: &VhacdParams,
) -> Option<ConvexHull3d> {
    if part.polys.is_empty() {
        return None;
    }
    let tris = part
        .polys
        .iter()
        .flat_map(|poly| (1..poly.len().saturating_sub(1)).map(|i| [poly[0], poly[i], poly[i + 1]]))
        .collect();
    let bvh = TriBvh::from_triangles(tris);
    let mut stack = Vec::with_capacity(32);
    let inv_rot = mesh.frame_rot.transpose();
    let max_dist_sq = mesh.cell_size.length_squared();
    let scale = mesh.max_cell_size();
    let slab_tol = 1.0e-4 * scale;

    let mut snapped_world = Vec::with_capacity(base_hull.vertices().len());
    let mut any_moved = false;
    for &v in base_hull.vertices() {
        let p_local = inv_rot * DVec3::from(v);
        if let Some(q_local) = bvh.closest_point(p_local, max_dist_sq, &mut stack)
            && inside_slabs(q_local, &part.slabs, slab_tol)
        {
            if (q_local - p_local).length_squared() > 0.0 {
                any_moved = true;
            }
            snapped_world.push(mesh.frame_rot * q_local);
        } else {
            snapped_world.push(DVec3::from(v));
        }
    }
    if !any_moved {
        return None;
    }
    let radius = flush_subnormal_f32(params.convex_radius);
    let candidate = simplify_outer_hull(
        &snapped_world,
        params.max_vertices_per_hull,
        params.enforce_fast_sat_tier,
        radius,
    )
    .ok()?;

    // Strict acceptance guards (V3): verify bounded volume ratio, tier/vertex limits,
    // and zero escape outside this part's clipped half-space slabs.
    let v_base = hull_volume(base_hull);
    let v_snap = hull_volume(&candidate);
    if v_snap > v_base * 1.05 || v_snap < v_base * 0.5 {
        return None;
    }
    if candidate.vertices().len() > params.max_vertices_per_hull {
        return None;
    }
    if params.enforce_fast_sat_tier && candidate.tier() != HullDispatchTier::FastSimdSat {
        return None;
    }
    let post_tol = 2.0e-4 * scale;
    if !candidate
        .vertices()
        .iter()
        .all(|&v| inside_slabs(inv_rot * DVec3::from(v), &part.slabs, post_tol))
    {
        return None;
    }
    Some(candidate)
}

fn cook_part(part: &Part, mesh: &Mesh, params: &VhacdParams) -> Result<ConvexHull3d, PhysicsError> {
    let radius = flush_subnormal_f32(params.convex_radius);
    let poly_pts = part_poly_world_points(part, mesh);
    // Use the same surface in every grid frame. Only flat or empty parts need
    // the thickness provided by voxel corners.
    let cook = |points: &[DVec3]| {
        simplify_outer_hull(
            points,
            params.max_vertices_per_hull,
            params.enforce_fast_sat_tier,
            radius,
        )
    };
    let base_hull = match cook(&poly_pts) {
        Err(PhysicsError::DegenerateShape) => cook(&part_voxel_world_points(part, mesh))?,
        result => result?,
    };

    if params.shrink_wrap
        && let Some(wrapped) = shrink_wrap_hull(&base_hull, part, mesh, params)
    {
        return Ok(wrapped);
    }
    Ok(base_hull)
}

fn absorb_sliver(host: &Part, sliver: &Part, mesh_scale: f64) -> Part {
    let mut cells = host.cells.clone();
    cells.extend_from_slice(&sliver.cells);
    cells.sort_unstable();
    cells.dedup();
    let mut polys = host.polys.clone();
    polys.extend(sliver.polys.iter().cloned());
    let mut slabs = Vec::new();
    for &(n, d) in &host.slabs {
        if sliver
            .polys
            .iter()
            .flatten()
            .all(|&v| n.dot(v) <= d + 1.0e-5 * mesh_scale)
        {
            slabs.push((n, d));
        }
    }
    let mut merged = Part::new(cells, host.depth.min(sliver.depth), polys, slabs);
    merged.aabb = union_aabb(host.aabb, sliver.aabb);
    merged
}

pub(crate) fn cook(
    parts: Vec<Part>,
    total: usize,
    mesh: &Mesh,
    params: &VhacdParams,
    tracker: &mut ProgressTracker<'_>,
) -> Result<Option<VhacdOutput>, PhysicsError> {
    let mut survived: Vec<(Part, ConvexHull3d)> = Vec::with_capacity(parts.len());
    let mut failed: Vec<Part> = Vec::new();
    let cook_total = parts.len();

    for (idx, part) in parts.into_iter().enumerate() {
        if !tracker.report_sub(0.90, 0.99, idx, cook_total, VhacdStage::Cook) {
            return Ok(None);
        }
        match cook_part(&part, mesh, params) {
            Ok(hull) => survived.push((part, hull)),
            Err(PhysicsError::DegenerateShape) => failed.push(part),
            Err(e) => return Err(e),
        }
    }

    // V7: Recover thin/sliver sub-parts that failed DegenerateShape by absorbing them
    // into their nearest surviving neighbor (or dropping tiny uncookable slivers).
    if survived.is_empty() {
        if failed.len() <= 1 {
            return Err(PhysicsError::DegenerateShape);
        }
        let mut iter = failed.into_iter();
        let mut combined = iter.next().ok_or(PhysicsError::DegenerateShape)?;
        for sliver in iter {
            combined = absorb_sliver(&combined, &sliver, mesh.scale);
        }
        let hull = cook_part(&combined, mesh, params)?;
        survived.push((combined, hull));
    } else if !failed.is_empty() {
        for sliver in failed {
            let Some((best_idx, _)) = survived
                .iter()
                .enumerate()
                .min_by_key(|&(idx, (host, _))| (aabb_dist_sq(host.aabb, sliver.aabb), idx))
            else {
                continue;
            };
            let merged = absorb_sliver(&survived[best_idx].0, &sliver, mesh.scale);
            if let Ok(hull) = cook_part(&merged, mesh, params) {
                survived[best_idx] = (merged, hull);
            }
            // If even absorption cannot cook cleanly (e.g. a detached sub-millimeter
            // speck), drop the uncookable sliver rather than aborting the whole mesh.
        }
    }

    survived.sort_unstable_by_key(|(part, _)| part.cells[0]);

    let mut hulls = Vec::with_capacity(survived.len());
    let mut voxel_count = 0;
    let mut error = 0;
    let mut total_volume = 0.0;
    for (part, hull) in survived {
        voxel_count += part.cells.len();
        error += part.error();
        total_volume += hull_volume(&hull);
        hulls.push(hull);
    }

    if !tracker.report(1.0, VhacdStage::Cook) {
        return Ok(None);
    }

    Ok(Some(VhacdOutput {
        hulls,
        voxel_count,
        grid_dims: mesh.dims,
        voxel_size: mesh.max_cell_size() as f32,
        total_volume,
        total_concavity: error as f64 / total as f64,
    }))
}
