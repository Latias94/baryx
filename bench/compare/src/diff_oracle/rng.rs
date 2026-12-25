//! Deterministic SplitMix64 PRNG for cross-engine differential oracle scenes.

use std::f32::consts::TAU;
use verim::math::{max_f32, sin_cos};

/// Deterministic 64-bit SplitMix64 generator.
#[derive(Clone, Copy, Debug)]
pub struct SplitMix64 {
    state: u64,
}

impl SplitMix64 {
    /// Create a generator from an arbitrary 64-bit seed.
    pub fn new(seed: u64) -> Self {
        Self { state: seed }
    }

    /// Derive an independent sub-stream seed from `(seed, stream_tag)`.
    pub fn derive(seed: u64, tag: u64) -> Self {
        let mut s = Self::new(seed ^ tag.wrapping_mul(0x9e37_79b9_7f4a_7c15));
        let mixed = s.next_u64();
        Self::new(mixed)
    }

    /// Next uniformly distributed 64-bit integer.
    pub fn next_u64(&mut self) -> u64 {
        self.state = self.state.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.state;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }

    /// Uniform `f32` in `[0.0, 1.0)`.
    pub fn f32_unit(&mut self) -> f32 {
        ((self.next_u64() >> 40) as f32) * (1.0 / ((1u32 << 24) as f32))
    }

    /// Uniform `f32` in `[lo, hi)`.
    pub fn range_f32(&mut self, lo: f32, hi: f32) -> f32 {
        lo + (hi - lo) * self.f32_unit()
    }

    /// Uniform `usize` in `0..upper` (requires `upper > 0`).
    pub fn range_usize(&mut self, upper: usize) -> usize {
        (self.next_u64() as usize) % upper
    }

    /// Random unit quaternion `[x, y, z, w]` via Shoemake uniform sampling.
    pub fn unit_quat(&mut self) -> [f32; 4] {
        let u1 = self.f32_unit();
        let u2 = self.f32_unit() * TAU;
        let u3 = self.f32_unit() * TAU;
        let s1 = (1.0 - u1).sqrt();
        let s2 = u1.sqrt();
        let (su2, cu2) = sin_cos(u2);
        let (su3, cu3) = sin_cos(u3);
        let x = s1 * su2;
        let y = s1 * cu2;
        let z = s2 * su3;
        let w = s2 * cu3;
        let inv = 1.0 / (x * x + y * y + z * z + w * w).sqrt();
        [x * inv, y * inv, z * inv, w * inv]
    }

    /// Random 2D rotation `(cos, sin)`.
    pub fn rot2(&mut self) -> [f32; 2] {
        let (s, c) = sin_cos(self.f32_unit() * TAU);
        [c, s]
    }

    /// Random unit 3D direction vector.
    pub fn unit_vec3(&mut self) -> [f32; 3] {
        let z = self.range_f32(-1.0, 1.0);
        let (sa, ca) = sin_cos(self.f32_unit() * TAU);
        let r = max_f32(1.0 - z * z, 0.0).sqrt();
        [r * ca, z, r * sa]
    }
}
