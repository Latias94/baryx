use alloc::{vec, vec::Vec};

// First-fit in input order. Spill into additional words for high valence meshes.
pub(crate) fn batches<const N: usize>(
    n: usize,
    rows: impl Iterator<Item = [usize; N]>,
) -> Vec<Vec<usize>> {
    let mut used = vec![Vec::<u64>::new(); n];
    let mut colors: Vec<Vec<usize>> = Vec::new();
    for (id, vertices) in rows.enumerate() {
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
