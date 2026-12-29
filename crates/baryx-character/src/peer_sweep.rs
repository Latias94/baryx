//! Conservative padded bounds in world precision, indexed by canonical peer rank.
use crate::{
    motion::impulse::normal_impulse,
    state::{Result, Vector, check, finite},
};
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

pub(crate) struct Body<V> {
    pub id: u64,
    pub index: usize,
    inv_mass: f32,
    velocity: V,
    pub delta: V,
}

impl<V: Vector> Body<V> {
    pub fn new(id: u64, index: usize, mass: f32, locked: bool, velocity: V) -> Result<Self> {
        finite(mass.is_finite())?;
        check(mass > 0. && (1. / mass).is_finite())?;
        Ok(Self {
            id,
            index,
            inv_mass: if locked { 0. } else { 1. / mass },
            velocity,
            delta: V::ZERO,
        })
    }
}

/// Alternate projected passes in canonical ID order. Keep the dimension-specific
/// impulse records in place so the result needs no conversion or extra buffer.
pub(crate) fn solve<V: Vector, I>(
    bodies: &mut [Body<V>],
    indices: &[(usize, usize)],
    impulses: &mut [I],
    parts: impl Fn(&mut I) -> (V, &mut f32),
) -> Result {
    let count = indices.len();
    for pass in 0..8 {
        for step in 0..count {
            let k = if pass % 2 == 0 {
                step
            } else {
                count - 1 - step
            };
            let (i, j) = indices[k];
            let (normal, accumulated) = parts(&mut impulses[k]);
            let (left, right) = bodies.split_at_mut(j);
            let (a, b) = (&mut left[i], &mut right[0]);
            let next = normal_impulse(
                ((a.velocity + a.delta) - (b.velocity + b.delta)).clean(),
                normal,
                0.,
                [a.inv_mass, b.inv_mass],
                *accumulated,
            )?;
            let impulse = (normal * (next - *accumulated)).clean();
            a.delta = (a.delta - impulse * a.inv_mass).clean();
            b.delta = (b.delta + impulse * b.inv_mass).clean();
            *accumulated = next;
        }
    }
    Ok(())
}

#[cfg(test)]
pub(crate) fn assert_sparse_pairs<C, I: PartialEq + core::fmt::Debug>(
    player: impl Fn(u64, f32) -> C,
    resolve: impl Fn(&mut [C]) -> (Vec<I>, usize),
    pair: impl Fn(&I) -> (u64, u64, f32),
) {
    let run = |reverse: bool| {
        let mut players: Vec<_> = (0..64)
            .map(|id| {
                let x = match id {
                    0 => 1.,
                    1 => 0.,
                    2 => 0.5,
                    _ => id as f32 * 5.,
                };
                player(id, x)
            })
            .collect();
        if reverse {
            players.reverse();
        }
        let (hits, count) = resolve(&mut players);
        let ids = hits
            .iter()
            .map(&pair)
            .map(|(a, b, _)| (a, b))
            .collect::<Vec<_>>();
        assert_eq!(ids, [(0, 2), (1, 2)]);
        assert!(hits.iter().all(|p| pair(p).2 > 0.));
        assert_eq!(count, 2);
        hits
    };
    assert_eq!(run(false), run(true));
}
