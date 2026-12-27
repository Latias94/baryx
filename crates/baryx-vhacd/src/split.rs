use crate::{
    VhacdParams, VhacdStage, concavity::Part, input::Mesh, observer::ProgressTracker, pca,
    voxelize::Cell,
};
use alloc::vec::Vec;
use baryx_foundation::math::{DVec3, abs_f64, clamp_f64, max_f64, min_f64};
use core::cmp::Reverse;
use core::f64::consts::FRAC_1_SQRT_2;

fn cell_center_offset(p: Cell, cell_size: DVec3) -> DVec3 {
    DVec3::new(
        (p[0] as f64 + 0.5) * cell_size.x,
        (p[1] as f64 + 0.5) * cell_size.y,
        (p[2] as f64 + 0.5) * cell_size.z,
    )
}

// Keep regular samples and the sharpest cross-section changes. Sort by
// plane index after selection so ties have no dependence on discovery order.
fn planes(bins: &[usize], min: usize) -> Vec<usize> {
    if bins.len() < 2 * min {
        return Vec::new();
    }
    let range = min..=bins.len() - min;
    let mut changes: Vec<_> = range.clone().filter(|&i| bins[i] != bins[i - 1]).collect();
    changes.sort_unstable_by_key(|&i| (Reverse(bins[i].abs_diff(bins[i - 1])), i));
    changes.truncate(4);
    // Include boundary planes when a sharp cross-section drop occurs just inside `min`.
    if min > 1 && bins[..min].windows(2).any(|w| w[0] != w[1]) {
        changes.push(min);
    }
    if min > 1 && bins[bins.len() - min..].windows(2).any(|w| w[0] != w[1]) {
        changes.push(bins.len() - min);
    }
    for k in 1..4 {
        let i = bins.len() * k / 4;
        if range.contains(&i) {
            changes.push(i);
        }
    }
    changes.sort_unstable();
    changes.dedup();
    changes
}

fn clip_polygon_half_space(poly: &[DVec3], normal: DVec3, offset: f64, eps: f64) -> Vec<DVec3> {
    if poly.len() < 3 {
        return Vec::new();
    }
    let mut out = Vec::with_capacity(poly.len() + 1);
    let n = poly.len();
    for i in 0..n {
        let a = poly[i];
        let b = poly[(i + 1) % n];
        let da = normal.dot(a) - offset;
        let db = normal.dot(b) - offset;
        // An endpoint inside the epsilon band can be on the same side as
        // its rejected neighbor. Never extrapolate beyond the source edge.
        let a_in = da <= eps;
        let b_in = db <= eps;
        if a_in {
            if out
                .last()
                .is_none_or(|&prev: &DVec3| (prev - a).length_squared() > eps * eps)
            {
                out.push(a);
            }
            if !b_in {
                let denom = da - db;
                if abs_f64(denom) > 0.0 {
                    let t = clamp_f64(da / denom, 0.0, 1.0);
                    let inter = a + (b - a) * t;
                    if out
                        .last()
                        .is_none_or(|&prev: &DVec3| (prev - inter).length_squared() > eps * eps)
                    {
                        out.push(inter);
                    }
                }
            }
        } else if b_in {
            let denom = da - db;
            if abs_f64(denom) > 0.0 {
                let t = clamp_f64(da / denom, 0.0, 1.0);
                let inter = a + (b - a) * t;
                if out
                    .last()
                    .is_none_or(|&prev: &DVec3| (prev - inter).length_squared() > eps * eps)
                {
                    out.push(inter);
                }
            }
        }
    }
    if out.len() >= 2 && (out[0] - out[out.len() - 1]).length_squared() <= eps * eps {
        out.pop();
    }
    if out.len() < 3 {
        out.clear();
    }
    out
}

fn polygon_area_sq(poly: &[DVec3]) -> f64 {
    if poly.len() < 3 {
        return 0.0;
    }
    let mut cross_sum = DVec3::ZERO;
    let p0 = poly[0];
    for i in 1..poly.len() - 1 {
        cross_sum += (poly[i] - p0).cross(poly[i + 1] - p0);
    }
    0.25 * cross_sum.length_squared()
}

fn has_adjacent_cell(cells: &[Cell], p_local: DVec3, dir: DVec3, step: f64, mesh: &Mesh) -> bool {
    let dims = mesh.dims;
    for frac in [0.25, 0.75] {
        let q = p_local + dir * (frac * step);
        let g = mesh.to_grid(q).to_array();
        if g[0] < 0.0
            || g[1] < 0.0
            || g[2] < 0.0
            || g[0] >= dims[0] as f64
            || g[1] >= dims[1] as f64
            || g[2] >= dims[2] as f64
        {
            continue;
        }
        let cell = [g[0] as u8, g[1] as u8, g[2] as u8];
        if cells.binary_search(&cell).is_ok() {
            return true;
        }
    }
    false
}

fn split_polygons(
    polys: &[Vec<DVec3>],
    normal: DVec3,
    offset: f64,
    step: f64,
    left_cells: &[Cell],
    right_cells: &[Cell],
    mesh: &Mesh,
) -> (Vec<Vec<DVec3>>, Vec<Vec<DVec3>>) {
    let scale = mesh.scale;
    // Cover f32 rotation quantization jitter (~1e-6 * extent) so rotated faces on a
    // snapped cut plane classify cleanly as on-plane instead of leaking 1e-7 slivers.
    let plane_eps = 1.0e-5 * scale;
    let clip_eps = 1.0e-7 * mesh.max_cell_size();
    // polygon_area_sq has units of length to the fourth power.
    let area_tol = 1.0e-6 * scale * scale;
    let area_eps = area_tol * area_tol;

    let mut left_polys = Vec::with_capacity(polys.len() / 2 + 4);
    let mut right_polys = Vec::with_capacity(polys.len() / 2 + 4);

    for poly in polys {
        let mut min_d = f64::MAX;
        let mut max_d = f64::MIN;
        for &v in poly {
            let d = normal.dot(v) - offset;
            min_d = min_f64(min_d, d);
            max_d = max_f64(max_d, d);
        }
        if max_d <= -plane_eps {
            left_polys.push(poly.clone());
        } else if min_d >= plane_eps {
            right_polys.push(poly.clone());
        } else if min_d >= -plane_eps && max_d <= plane_eps {
            // Polygon lies on the split plane: assign it only to side(s) with occupied
            // cells directly adjacent to its centroid so concave cavity walls never leak
            // across open space into the opposing child.
            let cent = poly.iter().fold(DVec3::ZERO, |acc, &v| acc + v) / poly.len() as f64;
            let left = has_adjacent_cell(left_cells, cent, -normal, step, mesh);
            let right = has_adjacent_cell(right_cells, cent, normal, step, mesh);
            // A broad coplanar base may extend across a narrow slot. If both
            // sides touch its centroid, route it to the side supporting more
            // corners so the opposite wall cannot acquire a projecting wedge.
            let support = |cells: &[Cell], dir: DVec3| {
                poly.iter()
                    .filter(|&&p| {
                        has_adjacent_cell(cells, p + (cent - p) * 1.0e-5, dir, step, mesh)
                    })
                    .count()
            };
            let (l, r) = if left && right {
                (support(left_cells, -normal), support(right_cells, normal))
            } else {
                (0, 0)
            };
            if left && l >= r {
                left_polys.push(poly.clone());
            }
            if right && r >= l {
                right_polys.push(poly.clone());
            }
        } else {
            let lp = clip_polygon_half_space(poly, normal, offset, clip_eps);
            if polygon_area_sq(&lp) > area_eps {
                left_polys.push(lp);
            }
            let rp = clip_polygon_half_space(poly, -normal, -offset, clip_eps);
            if polygon_area_sq(&rp) > area_eps {
                right_polys.push(rp);
            }
        }
    }
    (left_polys, right_polys)
}

fn candidate_directions(cells: &[Cell], cell_size: DVec3) -> Vec<DVec3> {
    let mut dirs = Vec::with_capacity(9);
    dirs.push(DVec3::X);
    dirs.push(DVec3::Y);
    dirs.push(DVec3::Z);

    let basis = pca::from_cells(cells, cell_size);
    let mut push_unique = |dir: DVec3| {
        let n = dir.normalize_or_zero();
        if n.length_squared() == 0.0 {
            return;
        }
        // Skip directions already aligned with an earlier candidate (including X, Y, Z).
        if dirs.iter().any(|&d| abs_f64(d.dot(n)) > 0.9999) {
            return;
        }
        dirs.push(n);
    };

    for dir in basis.axes {
        push_unique(dir);
    }

    let is_axis_aligned =
        |v: DVec3| abs_f64(v.x) > 0.9999 || abs_f64(v.y) > 0.9999 || abs_f64(v.z) > 0.9999;

    // When two eigenvalues nearly tie along coordinate axes (e.g. a symmetric 45°-rotated
    // X-cross), add their 45° plane bisectors so diagonal symmetry planes are evaluated.
    for (i, j) in [(0, 1), (0, 2), (1, 2)] {
        let va = basis.values[i];
        let vb = basis.values[j];
        let mx = max_f64(abs_f64(va), abs_f64(vb));
        if mx > 0.0
            && abs_f64(va - vb) <= 0.05 * mx
            && is_axis_aligned(basis.axes[i])
            && is_axis_aligned(basis.axes[j])
        {
            push_unique((basis.axes[i] + basis.axes[j]) * FRAC_1_SQRT_2);
            push_unique((basis.axes[i] - basis.axes[j]) * FRAC_1_SQRT_2);
        }
    }
    dirs
}

// Snap a voxel-quantized split plane onto the largest strictly interior mesh face
// co-aligned with the normal inside the adjacent cell.
// This eliminates coarse-cell stub wedges on extreme-aspect beams and doorways.
fn snap_cut_to_interior_face(polys: &[Vec<DVec3>], normal: DVec3, offset: f64, step: f64) -> f64 {
    if polys.is_empty() || step <= 0.0 {
        return offset;
    }
    let mut part_min = f64::MAX;
    let mut part_max = f64::MIN;
    for poly in polys {
        for &v in poly {
            let d = normal.dot(v);
            part_min = min_f64(part_min, d);
            part_max = max_f64(part_max, d);
        }
    }
    let span = part_max - part_min;
    if span <= 0.0 {
        return offset;
    }
    let margin = 1.0e-5 * span;
    let band_lo = max_f64(offset - step, part_min + margin);
    let band_hi = min_f64(offset + step, part_max - margin);
    if band_lo >= band_hi {
        return offset;
    }

    // Accumulate total area per distinct co-aligned plane offset in the neighborhood band.
    let plane_tol = 1.0e-5 * step;
    let mut buckets: Vec<(f64, f64)> = Vec::new(); // (plane_d, area)
    for poly in polys {
        if poly.len() < 3 {
            continue;
        }
        let mut cross_sum = DVec3::ZERO;
        let p0 = poly[0];
        for i in 1..poly.len() - 1 {
            cross_sum += (poly[i] - p0).cross(poly[i + 1] - p0);
        }
        let area2 = cross_sum.length();
        if area2 <= 0.0 {
            continue;
        }
        let n = cross_sum / area2;
        if abs_f64(n.dot(normal)) < 0.999 {
            continue;
        }
        let d = normal.dot(p0);
        if d < band_lo || d > band_hi {
            continue;
        }
        let area = 0.5 * area2;
        if let Some(bucket) = buckets
            .iter_mut()
            .find(|(bd, _)| abs_f64(*bd - d) <= plane_tol)
        {
            bucket.1 += area;
        } else {
            buckets.push((d, area));
        }
    }

    buckets
        .into_iter()
        .max_by(|a, b| {
            a.1.total_cmp(&b.1)
                .then_with(|| abs_f64(b.0 - offset).total_cmp(&abs_f64(a.0 - offset)))
        })
        .map_or(offset, |(d, _)| d)
}

struct WinningCut {
    left_cells: Vec<Cell>,
    right_cells: Vec<Cell>,
    normal: DVec3,
    offset: f64,
    step: f64,
    outer_error: usize,
}

fn best_cut(
    part: &Part,
    total: usize,
    mesh: &Mesh,
    params: &VhacdParams,
    use_outer_metric: bool,
) -> Option<WinningCut> {
    let mut best: Option<WinningCut> = None;
    let dirs = candidate_directions(&part.cells, mesh.cell_size);
    let mut key = (u64::MAX, u64::MAX, u64::MAX, usize::MAX, usize::MAX);
    // On anisotropic grids, a single coarse cell can hold an entire structural flange;
    // permit 1-cell edge cuts when the user kept default min_edge_length <= 2.
    let base_min = params.min_edge_length as usize;
    let min = if mesh.anisotropic && base_min <= 2 {
        1
    } else {
        base_min
    };

    for (axis, dir) in dirs.into_iter().enumerate() {
        let mut bins = [0usize; 512];
        let (min_proj, step_proj) = if axis < 3 {
            for &p in &part.cells {
                bins[p[axis] as usize] += 1;
            }
            (0.0, 1.0)
        } else {
            let mut lo_p = f64::MAX;
            let mut hi_p = f64::MIN;
            for &p in &part.cells {
                let d = cell_center_offset(p, mesh.cell_size).dot(dir);
                lo_p = min_f64(lo_p, d);
                hi_p = max_f64(hi_p, d);
            }
            let raw_step = abs_f64(dir.x) * mesh.cell_size.x
                + abs_f64(dir.y) * mesh.cell_size.y
                + abs_f64(dir.z) * mesh.cell_size.z;
            if raw_step <= 0.0 {
                continue;
            }
            let span = hi_p - lo_p;
            let step = max_f64(raw_step, span / 510.0);
            for &p in &part.cells {
                let d = cell_center_offset(p, mesh.cell_size).dot(dir);
                let b = (((d - lo_p) / step) as usize).min(511);
                bins[b] += 1;
            }
            (lo_p, step)
        };

        let Some(lo) = bins.iter().position(|&n| n > 0) else {
            continue;
        };
        let Some(hi) = bins.iter().rposition(|&n| n > 0) else {
            continue;
        };

        for index in planes(&bins[lo..=hi], min) {
            let cut = lo + index;
            if !bins[lo + min - 1..cut].iter().any(|&n| n > 0)
                || !bins[cut..=hi + 1 - min].iter().any(|&n| n > 0)
            {
                continue;
            }
            let (left, right, plane_offset) = if axis < 3 {
                let (l, r): (Vec<_>, Vec<_>) = part
                    .cells
                    .iter()
                    .copied()
                    .partition(|&p| (p[axis] as usize) < cut);
                // When empty cells separate the two sides, place the polygon clip plane at
                // the midpoint of the empty gap so sub-voxel teeth are never sliced across.
                let max_l = bins[lo..cut].iter().rposition(|&n| n > 0).map(|i| lo + i);
                let min_r = bins[cut..=hi].iter().position(|&n| n > 0).map(|i| cut + i);
                let split_coord = match (max_l, min_r) {
                    (Some(ml), Some(mr)) if mr > ml + 1 => 0.5 * ((ml + 1 + mr) as f64),
                    _ => cut as f64,
                };
                let off =
                    mesh.origin.to_array()[axis] + split_coord * mesh.cell_size.to_array()[axis];
                (l, r, off)
            } else {
                let threshold = min_proj + cut as f64 * step_proj;
                let (l, r): (Vec<_>, Vec<_>) = part
                    .cells
                    .iter()
                    .copied()
                    .partition(|&p| cell_center_offset(p, mesh.cell_size).dot(dir) < threshold);
                let off = mesh.origin.dot(dir) + threshold;
                (l, r, off)
            };
            if left.is_empty() || right.is_empty() {
                continue;
            }
            let left_part = Part::new(left, part.depth + 1, Vec::new(), Vec::new());
            let right_part = Part::new(right, part.depth + 1, Vec::new(), Vec::new());
            let dig_err = left_part.error() + right_part.error();
            let out_err = left_part.outer_error() + right_part.outer_error();
            let primary = if use_outer_metric { out_err } else { dig_err } as f64 / total as f64;
            // For comparable residual errors prefer cutting along a long span.
            // Peeling thin layers leaves through-holes sealed in every layer.
            let primary = primary * (1.0 + 1.0 / (cut - lo) as f64 + 1.0 / (hi + 1 - cut) as f64);
            let secondary = if use_outer_metric { dig_err } else { out_err } as f64 / total as f64;
            // On anisotropic grids, break equal-error ties toward the physically finer axis
            // so thin beams/walls split along their tight dimension instead of a coarse cell.
            let axis_step = if mesh.anisotropic {
                if axis < 3 {
                    mesh.cell_size.to_array()[axis]
                } else {
                    step_proj
                }
            } else {
                0.0
            };
            let candidate = (
                primary.to_bits(),
                secondary.to_bits(),
                axis_step.to_bits(),
                axis,
                cut,
            );
            if candidate < key {
                key = candidate;
                let cut_step = if axis < 3 {
                    mesh.cell_size.to_array()[axis]
                } else {
                    step_proj
                };
                best = Some(WinningCut {
                    left_cells: left_part.cells,
                    right_cells: right_part.cells,
                    normal: dir,
                    offset: plane_offset,
                    step: cut_step,
                    outer_error: out_err,
                });
            }
        }
    }
    best
}

pub(crate) fn split_limit(part_count: usize, budget: usize) -> usize {
    // Allow over-splitting up to 2 * max_convex_hulls (and up to 3x initial islands capped
    // at 96 when initial disconnected islands exceed max_convex_hulls) before merge::reduce.
    if budget <= 1 {
        1
    } else if part_count > budget {
        (3 * part_count)
            .min(96)
            .max(part_count + budget)
            .max(2 * budget)
            .min(256)
    } else {
        (2 * budget).min(256)
    }
}

pub(crate) fn refine(
    parts: &mut Vec<Part>,
    total: usize,
    mesh: &Mesh,
    params: &VhacdParams,
    tracker: &mut ProgressTracker<'_>,
) -> bool {
    let split_limit = split_limit(parts.len(), params.max_convex_hulls);
    while parts.len() < split_limit {
        if !tracker.report_sub(0.35, 0.75, parts.len(), split_limit, VhacdStage::Split) {
            return false;
        }
        let dig_pick = parts
            .iter()
            .enumerate()
            .filter(|(_, p)| {
                p.depth < params.max_recursion_depth
                    && p.error() as f64 / total as f64 > params.concavity
            })
            .max_by_key(|(_, p)| (p.error(), Reverse(p.cells[0])))
            .map(|(i, _)| (i, false));

        // Secondary cliff pass: catch 1-cell-step concave cliffs (e.g. narrow U-channels)
        // created by a split and hidden by eroded center hulls, skipping smooth curved shapes.
        let pick = dig_pick.or_else(|| {
            parts
                .iter()
                .enumerate()
                .filter(|(_, p)| {
                    p.depth > 0
                        && p.depth < params.max_recursion_depth
                        && p.hull.corners.len() <= 32
                        && p.outer_error() as f64 / total as f64 > params.concavity
                })
                .max_by_key(|(_, p)| (p.outer_error(), Reverse(p.cells[0])))
                .map(|(i, _)| (i, true))
        });

        let Some((i, use_outer)) = pick else {
            break;
        };
        let parent_outer = parts[i].outer_error();
        let cut = best_cut(&parts[i], total, mesh, params, use_outer);
        let accept = match &cut {
            Some(c) if use_outer => {
                parent_outer.saturating_sub(c.outer_error) as f64 / total as f64 > params.concavity
            }
            Some(_) => true,
            None => false,
        };
        if accept && let Some(cut) = cut {
            let clip_offset =
                snap_cut_to_interior_face(&parts[i].polys, cut.normal, cut.offset, cut.step);
            let (left_polys, right_polys) = split_polygons(
                &parts[i].polys,
                cut.normal,
                clip_offset,
                cut.step,
                &cut.left_cells,
                &cut.right_cells,
                mesh,
            );
            let mut left_slabs = parts[i].slabs.clone();
            left_slabs.push((cut.normal, clip_offset));
            let mut right_slabs = parts[i].slabs.clone();
            right_slabs.push((-cut.normal, -clip_offset));
            let depth = parts[i].depth + 1;
            parts[i] = Part::new(cut.left_cells, depth, left_polys, left_slabs);
            parts.push(Part::new(cut.right_cells, depth, right_polys, right_slabs));
        } else {
            parts[i].depth = params.max_recursion_depth;
        }
    }
    parts.sort_unstable_by_key(|p| p.cells[0]);
    true
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn clipping_near_parallel_edges_never_extrapolates() {
        let eps = 1.0e-7;
        let mut triangle = [
            DVec3::new(0.99 * eps, 0.0, 0.0),
            DVec3::new(1.01 * eps, 1.0, 0.0),
            -DVec3::X,
        ];
        for _ in 0..2 {
            let clipped = clip_polygon_half_space(&triangle, DVec3::X, 0.0, eps);
            assert!(clipped.len() >= 3);
            assert!(clipped.iter().all(|p| (0.0..=1.0).contains(&p.y)));
            triangle.reverse();
        }
    }
}
