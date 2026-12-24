use crate::{VhacdParams, concavity::Part};
use alloc::{vec, vec::Vec};

// Stable slots preserve canonical pair indices. Only costs incident to the
// surviving part change after a merge. Signed costs allow for overlapping hulls.
pub(crate) fn reduce(parts: &mut Vec<Part>, total: usize, params: &VhacdParams) {
    let n = parts.len();
    if n <= 1 {
        return;
    }
    let mut costs = vec![None; n * n];
    let mut active = n;
    while active > 1 {
        let mut best = (i64::MAX, 0, 0);
        for (i, a) in parts.iter().enumerate() {
            if a.cells.is_empty() {
                continue;
            }
            for (j, b) in parts.iter().enumerate().skip(i + 1) {
                if b.cells.is_empty() {
                    continue;
                }
                let cost = costs[i * n + j].get_or_insert_with(|| {
                    a.union(b).volume as i64 - a.hull.volume as i64 - b.hull.volume as i64
                });
                best = best.min((*cost, i, j));
            }
        }
        let (cost, i, j) = best;
        if active <= params.max_convex_hulls && cost as f64 / total as f64 >= params.concavity * 0.5
        {
            break;
        }
        let hull = parts[i].union(&parts[j]);
        let cells = core::mem::take(&mut parts[j].cells);
        parts[i].cells.extend(cells);
        parts[i].hull = hull;
        for k in 0..n {
            costs[k * n + i] = None;
            costs[i * n + k] = None;
        }
        active -= 1;
    }
    parts.retain(|p| !p.cells.is_empty());
}
