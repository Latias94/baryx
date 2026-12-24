use crate::{VhacdParams, concavity::Part, voxelize::Cell};
use alloc::vec::Vec;
use baryx_foundation::math::{DVec3, abs_f64, max_f64};
use core::cmp::Reverse;

fn vector(p: Cell) -> DVec3 {
    DVec3::from_array(p.map(f64::from))
}

// Fixed-count power iteration on an unnormalized covariance matrix. The
// longest covariance column supplies a canonical seed even for repeated roots.
fn principal_axis(cells: &[Cell]) -> DVec3 {
    let mean = cells.iter().fold(DVec3::ZERO, |v, &p| v + vector(p)) / cells.len() as f64;
    let mut columns = [DVec3::ZERO; 3];
    for &p in cells {
        let d = vector(p) - mean;
        columns[0] += d * d.x;
        columns[1] += d * d.y;
        columns[2] += d * d.z;
    }
    let [a, b, c] = columns;
    let mut v = columns
        .into_iter()
        .max_by_key(|p| p.length_squared().to_bits())
        .unwrap_or(DVec3::X);
    for _ in 0..16 {
        v = a * v.x + b * v.y + c * v.z;
        let scale = max_f64(abs_f64(v.x), max_f64(abs_f64(v.y), abs_f64(v.z)));
        if scale == 0.0 {
            return DVec3::X;
        }
        v /= scale;
    }
    v / v.length()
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

fn best_cut(part: &Part, total: usize, params: &VhacdParams) -> Option<[Part; 2]> {
    let mut best = None;
    let pca = principal_axis(&part.cells);
    let mut key = (u64::MAX, usize::MAX, usize::MAX);
    for (axis, dir) in [DVec3::X, DVec3::Y, DVec3::Z, pca].into_iter().enumerate() {
        if axis == 3 && dir.to_array().iter().any(|&x| abs_f64(x) > 0.99999) {
            continue;
        }
        let project = |p: Cell| {
            if axis < 3 {
                p[axis] as usize
            } else {
                (vector(p).dot(dir) + 256.0) as usize
            }
        };
        // A unit normal projects the 128^3 grid into (-222, 222).
        let mut bins = [0usize; 512];
        for &p in &part.cells {
            bins[project(p)] += 1;
        }
        let lo = bins.iter().position(|&n| n > 0)?;
        let hi = bins.iter().rposition(|&n| n > 0)?;
        for index in planes(&bins[lo..=hi], params.min_edge_length as usize) {
            let cut = lo + index;
            // Previous cuts can leave gaps in the projected support. Measure
            // each child's actual extent, excluding empty bins at the cut.
            let min = params.min_edge_length as usize;
            if !bins[lo + min - 1..cut].iter().any(|&n| n > 0)
                || !bins[cut..=hi + 1 - min].iter().any(|&n| n > 0)
            {
                continue;
            }
            let (left, right): (Vec<_>, Vec<_>) =
                part.cells.iter().copied().partition(|&p| project(p) < cut);
            let children = [
                Part::new(left, part.depth + 1),
                Part::new(right, part.depth + 1),
            ];
            let error = children[0].error() + children[1].error();
            let score = error as f64 / total as f64;
            let candidate = (score.to_bits(), axis, cut);
            if candidate < key {
                key = candidate;
                best = Some(children);
            }
        }
    }
    best
}

pub(crate) fn refine(parts: &mut Vec<Part>, total: usize, params: &VhacdParams) {
    while parts.len() < params.max_convex_hulls {
        let Some((i, part)) = parts
            .iter()
            .enumerate()
            .filter(|(_, p)| {
                p.depth < params.max_recursion_depth
                    && p.error() as f64 / total as f64 > params.concavity
            })
            .max_by_key(|(_, p)| (p.error(), Reverse(p.cells[0])))
        else {
            break;
        };
        // Permit equal-error cuts: opening a sealed frame may take two cuts.
        if let Some([left, right]) = best_cut(part, total, params) {
            parts[i] = left;
            parts.push(right);
        } else {
            parts[i].depth = params.max_recursion_depth;
        }
    }
    parts.sort_unstable_by_key(|p| p.cells[0]);
}
