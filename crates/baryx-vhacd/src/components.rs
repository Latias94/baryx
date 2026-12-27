use crate::voxelize::{Cell, coords, flood, index};
use alloc::{vec, vec::Vec};
use baryx_foundation::math::DVec3;

/// Labels connected components without a 512-island hard cliff and returns
/// both each component's sorted cells and a per-cell component index map.
pub(crate) fn label(
    mut grid: Vec<u8>,
    dims: [u32; 3],
    diagonal: bool,
) -> (Vec<Vec<Cell>>, Vec<u32>) {
    let mut islands = Vec::new();
    let mut cell_to_island = vec![u32::MAX; grid.len()];

    for i in 0..grid.len() {
        if grid[i] != 1 {
            continue;
        }
        let id = islands.len() as u32;
        grid[i] = 0;
        let mut queue = vec![coords(i, dims)];
        flood(&mut grid, dims, &mut queue, 1, 0, diagonal);
        for &c in &queue {
            cell_to_island[index(c, dims)] = id;
        }
        queue.sort_unstable();
        islands.push(queue);
    }
    (islands, cell_to_island)
}

fn expand_bits_8(v: u32) -> u32 {
    let mut x = v & 0xFF;
    x = (x | (x << 8)) & 0x0000_F00F;
    x = (x | (x << 4)) & 0x030C_30C3;
    x = (x | (x << 2)) & 0x0924_9249;
    x
}

pub(crate) fn morton3(cx: u32, cy: u32, cz: u32) -> u32 {
    expand_bits_8(cx) | (expand_bits_8(cy) << 1) | (expand_bits_8(cz) << 2)
}

fn island_morton(cells: &[Cell]) -> u32 {
    let mut lo = [u8::MAX; 3];
    let mut hi = [0u8; 3];
    for &c in cells {
        for k in 0..3 {
            lo[k] = lo[k].min(c[k]);
            hi[k] = hi[k].max(c[k]);
        }
    }
    // lo[k] + hi[k] is in 0..=254, using the full 8-bit precision per axis.
    morton3(
        lo[0] as u32 + hi[0] as u32,
        lo[1] as u32 + hi[1] as u32,
        lo[2] as u32 + hi[2] as u32,
    )
}

/// Keep larger islands individually splittable. Only the smaller tail competes
/// for Morton buckets. Splitting a bucket would simply rediscover its islands.
/// The returned prefix length counts the unclustered components.
pub(crate) fn cluster_excess<T>(
    mut items: Vec<T>,
    budget: usize,
    size: impl Fn(&T) -> f64,
    cluster: impl FnOnce(Vec<T>, usize) -> Vec<T>,
) -> (Vec<T>, usize) {
    let target = if budget == 1 {
        1
    } else {
        (2 * budget).min(128)
    };
    let n = items.len();
    if n <= budget.max(64).max(target) {
        return (items, n);
    }
    // Stable ties retain the canonical component order. Compare to the first
    // excess island, ignoring roundoff in otherwise identical mesh extents.
    items.sort_by(|a, b| size(b).total_cmp(&size(a)));
    let cutoff = size(&items[target]) * (1.0 + 1.0e-5);
    let keep = items
        .iter()
        .take(target - 1)
        .take_while(|item| size(item) > cutoff)
        .count();
    let small = items.split_off(keep);
    items.extend(cluster(small, target - keep));
    (items, keep)
}

/// Deterministically clusters many disconnected islands down to `target` spatially
/// coherent groups along a 3D Morton Z-order curve before building convex envelopes.
pub(crate) fn precluster_morton(
    islands: Vec<Vec<Cell>>,
    island_tris: Vec<Vec<[DVec3; 3]>>,
    target: usize,
) -> (Vec<Vec<Cell>>, Vec<Vec<[DVec3; 3]>>) {
    let n = islands.len();
    let target = target.clamp(1, n);
    let mut order: Vec<(u32, Cell, usize)> = islands
        .iter()
        .enumerate()
        .map(|(i, cells)| (island_morton(cells), cells[0], i))
        .collect();
    order.sort_unstable();

    let mut islands_opt: Vec<Option<Vec<Cell>>> = islands.into_iter().map(Some).collect();
    let mut tris_opt: Vec<Option<Vec<[DVec3; 3]>>> = island_tris.into_iter().map(Some).collect();

    let mut out_cells = Vec::with_capacity(target);
    let mut out_tris = Vec::with_capacity(target);
    for g in 0..target {
        let start = g * n / target;
        let end = (g + 1) * n / target;
        let mut group_cells = Vec::new();
        let mut group_tris = Vec::new();
        for &(_, _, idx) in &order[start..end] {
            if let Some(c) = islands_opt[idx].take() {
                group_cells.extend(c);
            }
            if let Some(t) = tris_opt[idx].take() {
                group_tris.extend(t);
            }
        }
        group_cells.sort_unstable();
        group_cells.dedup();
        out_cells.push(group_cells);
        out_tris.push(group_tris);
    }
    (out_cells, out_tris)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cluster_excess_sorts_signed_sizes_in_descending_total_order() {
        let mut sizes = vec![-2.0_f64, -0.0, -1.0, 0.0, 2.0];
        sizes.resize(65, -3.0);
        let (sorted, _) = cluster_excess(sizes, 2, |&size| size, |tail, _| tail);
        assert_eq!(
            sorted[..5]
                .iter()
                .map(|size| size.to_bits())
                .collect::<Vec<_>>(),
            [2.0_f64, 0.0, -0.0, -1.0, -2.0].map(f64::to_bits)
        );
        assert!(sorted[5..].iter().all(|&size| size == -3.0));
    }

    #[test]
    fn morton_expand_bits_8_is_exact_for_all_bits() {
        for bit in 0..8 {
            assert_eq!(expand_bits_8(1u32 << bit), 1u32 << (3 * bit));
        }
        assert_eq!(expand_bits_8(0xFF), 0x0024_9249);
    }
}
