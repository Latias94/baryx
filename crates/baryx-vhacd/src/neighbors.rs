//! Spatial candidate selection for convex part merging.
use alloc::vec::Vec;

const NEIGHBOR_K: usize = 12;

pub(crate) fn all_pairs<T>(parts: impl Iterator<Item = (usize, T)> + Clone) -> Vec<(usize, usize)> {
    let mut pairs = Vec::new();
    let mut tail = parts.clone();
    for (i, _) in parts {
        tail.next();
        pairs.extend(tail.clone().map(|(j, _)| (i, j)));
    }
    pairs
}

pub(crate) fn candidate_pairs<T: Copy, D: Ord + Default>(
    parts: impl Iterator<Item = (usize, T)> + Clone,
    active: usize,
    distance: impl Fn(T, T) -> D,
) -> Vec<(usize, usize)> {
    if active <= 16 {
        return all_pairs(parts);
    }
    let mut pairs = Vec::new();
    let mut dists = Vec::with_capacity(active);
    for (i, a) in parts.clone() {
        dists.clear();
        dists.extend(
            parts
                .clone()
                .filter(|&(j, _)| i != j)
                .map(|(j, b)| (distance(a, b), j)),
        );
        dists.sort_unstable();
        // Include every touching/overlapping part as well as the nearest K.
        for (rank, (d, j)) in dists.drain(..).enumerate() {
            if rank >= NEIGHBOR_K && d > D::default() {
                break;
            }
            pairs.push((i.min(j), i.max(j)));
        }
    }
    pairs.sort_unstable();
    pairs.dedup();
    pairs
}
