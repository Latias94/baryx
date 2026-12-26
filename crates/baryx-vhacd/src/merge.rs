use crate::{
    VhacdParams, VhacdStage,
    concavity::{Part, aabb_dist_sq, union_aabb},
    observer::ProgressTracker,
};
use alloc::{collections::BTreeMap, vec::Vec};
use baryx_foundation::math::DVec3;

const NEIGHBOR_K: usize = 12;

fn merge_slabs(a: &Part, b: &Part, mesh_scale: f64) -> Vec<(DVec3, f64)> {
    let mut kept = Vec::new();
    let check_polys = |polys: &[Vec<DVec3>], n: DVec3, d: f64| -> bool {
        polys
            .iter()
            .flatten()
            .all(|&v| n.dot(v) <= d + 1.0e-5 * mesh_scale)
    };
    let mut push_if_valid = |n: DVec3, d: f64| {
        if kept.iter().any(|&(kn, kd): &(DVec3, f64)| {
            kn.dot(n) > 0.99999 && baryx_foundation::math::abs_f64(kd - d) <= 1.0e-5 * mesh_scale
        }) {
            return;
        }
        if check_polys(&a.polys, n, d) && check_polys(&b.polys, n, d) {
            kept.push((n, d));
        }
    };
    for &(n, d) in &a.slabs {
        push_if_valid(n, d);
    }
    for &(n, d) in &b.slabs {
        push_if_valid(n, d);
    }
    kept
}

fn candidate_pairs(parts: &[Part], active: usize) -> Vec<(usize, usize)> {
    let mut pairs = Vec::new();
    if active <= 16 {
        for (i, a) in parts.iter().enumerate() {
            if a.cells.is_empty() {
                continue;
            }
            for (j, b) in parts.iter().enumerate().skip(i + 1) {
                if !b.cells.is_empty() {
                    pairs.push((i, j));
                }
            }
        }
        return pairs;
    }

    // For larger part counts, bound merge candidates to spatially neighboring parts
    // (touching/overlapping AABBs plus the K closest AABBs per part) to avoid O(N^2) stalls.
    let mut dists = Vec::with_capacity(active);
    for (i, a) in parts.iter().enumerate() {
        if a.cells.is_empty() {
            continue;
        }
        dists.clear();
        for (j, b) in parts.iter().enumerate() {
            if i == j || b.cells.is_empty() {
                continue;
            }
            dists.push((aabb_dist_sq(a.aabb, b.aabb), j));
        }
        dists.sort_unstable();
        for (rank, &(d2, j)) in dists.iter().enumerate() {
            if rank >= NEIGHBOR_K && d2 > 0 {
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

fn merge_loop(
    parts: &mut Vec<Part>,
    target_hulls: usize,
    stop_threshold: Option<f64>,
    total: usize,
    tracker: &mut ProgressTracker<'_>,
    mesh_scale: f64,
) -> bool {
    let (stage, prog_range) = if stop_threshold.is_some() {
        (VhacdStage::Merge, (0.75, 0.90))
    } else {
        (VhacdStage::Split, (0.35, 0.40))
    };
    let n = parts.len();
    if n <= 1 {
        return true;
    }
    let mut costs: BTreeMap<(usize, usize), i64> = BTreeMap::new();
    let mut active = n;
    let expected = n.saturating_sub(target_hulls).max(1);
    let mut done = 0usize;

    while active > 1 {
        if !tracker.report_sub(prog_range.0, prog_range.1, done, expected, stage) {
            return false;
        }
        let pairs = candidate_pairs(parts, active);
        if pairs.is_empty() {
            break;
        }
        let mut best = (i64::MAX, 0, 0);
        for (i, j) in pairs {
            let cost = *costs.entry((i, j)).or_insert_with(|| {
                let u = parts[i].union(&parts[j]);
                let dig =
                    u.volume as i64 - parts[i].hull.volume as i64 - parts[j].hull.volume as i64;
                let out = u.outer_volume as i64
                    - parts[i].hull.outer_volume as i64
                    - parts[j].hull.outer_volume as i64;
                dig.max(out)
            });
            best = best.min((cost, i, j));
        }
        let (cost, i, j) = best;
        if active <= target_hulls {
            match stop_threshold {
                None => break,
                Some(thresh) if cost as f64 / total as f64 >= thresh => break,
                Some(_) => {}
            }
        }
        let hull = parts[i].union(&parts[j]);
        let aabb = union_aabb(parts[i].aabb, parts[j].aabb);
        let slabs = merge_slabs(&parts[i], &parts[j], mesh_scale);
        let cells = core::mem::take(&mut parts[j].cells);
        let polys = core::mem::take(&mut parts[j].polys);
        parts[j].slabs.clear();
        parts[i].cells.extend(cells);
        parts[i].cells.sort_unstable();
        parts[i].polys.extend(polys);
        parts[i].hull = hull;
        parts[i].aabb = aabb;
        parts[i].slabs = slabs;

        costs.retain(|&(a, b), _| a != i && b != i && a != j && b != j);
        active -= 1;
        done += 1;
    }
    parts.retain(|p| !p.cells.is_empty());
    parts.sort_unstable_by_key(|p| p.cells[0]);
    true
}

// Pre-merge excess disconnected islands down to `target_hulls` before splitting.
pub(crate) fn reduce_to(
    parts: &mut Vec<Part>,
    target_hulls: usize,
    mesh_scale: f64,
    tracker: &mut ProgressTracker<'_>,
) -> bool {
    if parts.len() <= target_hulls {
        return true;
    }
    merge_loop(parts, target_hulls, None, 1, tracker, mesh_scale)
}

// Stable slots preserve canonical pair indices. Only costs incident to the
// surviving part change after a merge. Signed costs allow for overlapping hulls.
pub(crate) fn reduce(
    parts: &mut Vec<Part>,
    total: usize,
    params: &VhacdParams,
    mesh_scale: f64,
    tracker: &mut ProgressTracker<'_>,
) -> bool {
    merge_loop(
        parts,
        params.max_convex_hulls,
        Some(params.concavity * 0.5),
        total,
        tracker,
        mesh_scale,
    )
}
