//! Conservative padded bounds in world precision, indexed by canonical peer rank.
use alloc::vec::Vec;

struct Entry<const D: usize> {
    index: usize,
    min: [f64; D],
    max: [f64; D],
}

#[derive(Default)]
pub(crate) struct PeerSweep<const D: usize> {
    bounds: Vec<Entry<D>>,
    pairs: Vec<(usize, usize)>,
}

impl<const D: usize> PeerSweep<D> {
    pub(crate) fn clear(&mut self) {
        self.bounds.clear();
        self.pairs.clear();
    }
    pub(crate) fn add(&mut self, p: [f64; D], min: [f32; D], max: [f32; D], padding: f32) {
        // Allow for rounding when the narrow phase converts relative offsets to f32.
        let pad = |i: usize| {
            f64::from(padding + 4. * f32::EPSILON * (min[i].abs() + max[i].abs() + padding))
        };
        self.bounds.push(Entry {
            index: self.bounds.len(),
            min: core::array::from_fn(|i| p[i] + (f64::from(min[i]) - pad(i))),
            max: core::array::from_fn(|i| p[i] + (f64::from(max[i]) + pad(i))),
        });
    }
    pub(crate) fn candidates(&mut self) -> &[(usize, usize)] {
        self.bounds
            .sort_unstable_by(|a, b| a.min[0].total_cmp(&b.min[0]).then(a.index.cmp(&b.index)));
        for (i, a) in self.bounds.iter().enumerate() {
            for b in &self.bounds[i + 1..] {
                if b.min[0] > a.max[0] {
                    break;
                }
                if (1..D).all(|axis| a.min[axis] <= b.max[axis] && b.min[axis] <= a.max[axis]) {
                    self.pairs
                        .push((a.index.min(b.index), a.index.max(b.index)));
                }
            }
        }
        self.pairs.sort_unstable();
        &self.pairs
    }
}
