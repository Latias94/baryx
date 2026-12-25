use crate::{
    ConvexHull3d, PhysicsError, Vec3, VhacdOutput, VhacdParams, VhacdStage,
    concavity::{Part, aabb_dist_sq, union_aabb},
    hull::{compare_dvec3, hull_volume, simplify_outer_hull},
    input::Mesh,
    observer::ProgressTracker,
};
use alloc::vec::Vec;
use baryx_foundation::math::{DVec3, clamp_f64, flush_subnormal_f32, max_f64};
use baryx_geom3d::HullDispatchTier;

// Exact Voronoi-region closest point on triangle (a, b, c) in f64 (Ericson, Real-Time Collision Detection).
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

fn box_dist_sq(p: DVec3, lo: DVec3, hi: DVec3) -> f64 {
    let q = p.clamp(lo, hi);
    (p - q).length_squared()
}

struct BvhNode {
    lo: DVec3,
    hi: DVec3,
    left: u32,
    right: u32,
    start: u32,
    count: u32,
}

struct TriBvh {
    tris: Vec<[DVec3; 3]>,
    nodes: Vec<BvhNode>,
}

impl TriBvh {
    fn build(polys: &[Vec<DVec3>]) -> Self {
        let mut tris = Vec::new();
        for poly in polys {
            for i in 1..poly.len().saturating_sub(1) {
                tris.push([poly[0], poly[i], poly[i + 1]]);
            }
        }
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
            self.nodes.push(BvhNode {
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
        self.nodes.push(BvhNode {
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

    fn closest_point(&self, p: DVec3, max_dist_sq: f64) -> Option<DVec3> {
        if self.nodes.is_empty() {
            return None;
        }
        let mut best_d2 = max_dist_sq;
        let mut best_pt: Option<DVec3> = None;
        let mut stack = Vec::with_capacity(32);
        stack.push(0u32);
        while let Some(idx) = stack.pop() {
            let node = &self.nodes[idx as usize];
            if box_dist_sq(p, node.lo, node.hi) > best_d2 {
                continue;
            }
            if node.count > 0 {
                let s = node.start as usize;
                let e = s + node.count as usize;
                for &tri in &self.tris[s..e] {
                    let q = closest_point_on_triangle(p, tri);
                    let d2 = (q - p).length_squared();
                    if d2 < best_d2
                        || (d2 == best_d2 && best_pt.is_some_and(|b| compare_dvec3(&q, &b).is_lt()))
                    {
                        best_d2 = d2;
                        best_pt = Some(q);
                    }
                }
            } else {
                let l = &self.nodes[node.left as usize];
                let r = &self.nodes[node.right as usize];
                let dl = box_dist_sq(p, l.lo, l.hi);
                let dr = box_dist_sq(p, r.lo, r.hi);
                if dl <= dr {
                    if dr <= best_d2 {
                        stack.push(node.right);
                    }
                    if dl <= best_d2 {
                        stack.push(node.left);
                    }
                } else {
                    if dl <= best_d2 {
                        stack.push(node.left);
                    }
                    if dr <= best_d2 {
                        stack.push(node.right);
                    }
                }
            }
        }
        best_pt
    }
}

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
    let bvh = TriBvh::build(&part.polys);
    if bvh.nodes.is_empty() {
        return None;
    }
    let inv_rot = mesh.frame_rot.transpose();
    let max_dist_sq = mesh.cell_size.length_squared();
    let scale = max_f64(mesh.max_cell_size(), 1.0);
    let slab_tol = 1.0e-4 * scale;

    let mut snapped_world = Vec::with_capacity(base_hull.vertices().len());
    let mut any_moved = false;
    for &v in base_hull.vertices() {
        let p_local = inv_rot * DVec3::from(v);
        if let Some(q_local) = bvh.closest_point(p_local, max_dist_sq)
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
    let post_tol = 2.0e-4 * clamp_f64(scale, 1.0, 1.0e6);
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
    let voxel_pts = part_voxel_world_points(part, mesh);

    // For anisotropic grids or PCA-rotated OBB frames (V2), prefer exact clipped mesh
    // polygons so thin beams and rotated doorways retain tight analytical volume.
    let base_hull = if (mesh.anisotropic || mesh.use_pca) && poly_pts.len() >= 4 {
        match simplify_outer_hull(
            &poly_pts,
            params.max_vertices_per_hull,
            params.enforce_fast_sat_tier,
            radius,
        ) {
            Ok(h) => h,
            Err(PhysicsError::DegenerateShape) => simplify_outer_hull(
                &voxel_pts,
                params.max_vertices_per_hull,
                params.enforce_fast_sat_tier,
                radius,
            )?,
            Err(e) => return Err(e),
        }
    } else {
        // Isotropic unrotated path: keep exact voxel hull directly when it already fits
        // the vertex and FastSimdSat budgets; when conservative outer thinning is required,
        // bound the exact clipped mesh vertices (falling back to voxel corners if flat/empty).
        let voxel_f32: Vec<Vec3> = voxel_pts
            .iter()
            .map(|&p| p.sub_to_f32(DVec3::ZERO).flush_subnormal())
            .collect();
        match ConvexHull3d::try_from_points(&voxel_f32, radius) {
            Ok(h)
                if h.vertices().len() <= params.max_vertices_per_hull
                    && (!params.enforce_fast_sat_tier
                        || h.tier() == HullDispatchTier::FastSimdSat) =>
            {
                h
            }
            _ => {
                if poly_pts.len() >= 4 {
                    match simplify_outer_hull(
                        &poly_pts,
                        params.max_vertices_per_hull,
                        params.enforce_fast_sat_tier,
                        radius,
                    ) {
                        Ok(h) => h,
                        Err(PhysicsError::DegenerateShape) => simplify_outer_hull(
                            &voxel_pts,
                            params.max_vertices_per_hull,
                            params.enforce_fast_sat_tier,
                            radius,
                        )?,
                        Err(e) => return Err(e),
                    }
                } else {
                    simplify_outer_hull(
                        &voxel_pts,
                        params.max_vertices_per_hull,
                        params.enforce_fast_sat_tier,
                        radius,
                    )?
                }
            }
        }
    };

    if params.shrink_wrap
        && let Some(wrapped) = shrink_wrap_hull(&base_hull, part, mesh, params)
    {
        return Ok(wrapped);
    }
    Ok(base_hull)
}

fn absorb_sliver(host: &Part, sliver: &Part) -> Part {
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
            .all(|&v| n.dot(v) <= d + 1.0e-5)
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
            combined = absorb_sliver(&combined, &sliver);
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
            let merged = absorb_sliver(&survived[best_idx].0, &sliver);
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
