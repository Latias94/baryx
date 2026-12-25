use alloc::{collections::VecDeque, vec, vec::Vec};

/// Computes shortest hop distance from any pinned vertex (`weights[i] == 0.0`) along the
/// distance-edge graph. Unreachable vertices (or graphs with no pinned roots) get `u32::MAX`.
pub(crate) fn anchor_hops(
    n: usize,
    weights: &[f32],
    adj_offsets: &[u32],
    adj_neighbors: &[u32],
) -> Vec<u32> {
    let mut hops = vec![u32::MAX; n];
    let mut queue = VecDeque::new();
    for (i, &w) in weights.iter().enumerate() {
        if w == 0.0 {
            hops[i] = 0;
            queue.push_back(i as u32);
        }
    }
    while let Some(u) = queue.pop_front() {
        let next_hop = hops[u as usize].saturating_add(1);
        let start = adj_offsets[u as usize] as usize;
        let end = adj_offsets[u as usize + 1] as usize;
        for &v in &adj_neighbors[start..end] {
            if hops[v as usize] == u32::MAX {
                hops[v as usize] = next_hop;
                queue.push_back(v);
            }
        }
    }
    hops
}

/// First-fit graph coloring ordered root-to-leaf by anchor BFS distance so tension
/// propagates outward from pinned roots in a single Gauss-Seidel pass while preserving
/// permanent caller row IDs. Spills into additional bitset words for high-valence meshes.
pub(crate) fn batches_ordered<const N: usize>(
    n: usize,
    hops: &[u32],
    rows: impl ExactSizeIterator<Item = [usize; N]>,
) -> Vec<Vec<usize>> {
    let mut order: Vec<(u32, u32, usize, [usize; N])> = Vec::with_capacity(rows.len());
    for (id, vertices) in rows.enumerate() {
        let mut min_hop = u32::MAX;
        let mut max_hop = 0u32;
        for &v in &vertices {
            let h = hops[v];
            if h < min_hop {
                min_hop = h;
            }
            if h > max_hop {
                max_hop = h;
            }
        }
        order.push((min_hop, max_hop, id, vertices));
    }
    order.sort_unstable_by_key(|&(min_h, max_h, id, _)| (min_h, max_h, id));

    let mut used = vec![Vec::<u64>::new(); n];
    let mut colors: Vec<Vec<usize>> = Vec::new();
    for (_, _, id, vertices) in order {
        let mut word = 0;
        let bit = loop {
            let mask = vertices
                .iter()
                .fold(0, |m, &i| m | used[i].get(word).copied().unwrap_or(0));
            if mask != u64::MAX {
                break mask.trailing_ones() as usize;
            }
            word += 1;
        };
        for i in vertices {
            if used[i].len() <= word {
                used[i].resize(word + 1, 0);
            }
            used[i][word] |= 1 << bit;
        }
        let color = word * 64 + bit;
        if color == colors.len() {
            colors.push(Vec::new());
        }
        colors[color].push(id);
    }
    colors
}
