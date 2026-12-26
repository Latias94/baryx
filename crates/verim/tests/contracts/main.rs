//! Numerical and wire-format contracts for the public API.

mod double_precision;
mod exhaustive_f32;
mod graphics;
mod math_hot_path_parity;
mod quantization;
mod scalar;

use verim::parity_digest;
use verim::simd::{SimdLevel, SimdMode};

/// A reproducible generator seeded independently in each numerical sweep.
struct Samples(u64);

impl Samples {
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }

    fn unit(&mut self) -> f64 {
        (self.next() >> 11) as f64 / 9_007_199_254_740_992.0
    }
}

#[test]
fn parity_digest_matches_all_available_backends() {
    let baseline = parity_digest(SimdMode::Scalar4);
    for mode in [SimdMode::Scalar4, SimdMode::Wide4, SimdMode::Auto] {
        let digest = parity_digest(mode);
        let level = SimdLevel::resolve(mode);
        println!("{level:?} {digest:016x}");
        assert_eq!(digest, baseline, "digest for {level:?}");
    }
    #[cfg(target_arch = "x86_64")]
    assert_eq!(parity_digest(SimdMode::Avx2), baseline);
    assert_eq!(baseline, 0xca11_2fd6_544c_c6e8);
}

#[test]
fn binary64_digest_matches_all_available_backends() {
    let reference = verim::parity_digest_f64(SimdMode::Scalar4);
    assert_eq!(reference, 0x462c_30ad_3943_5842);
    for mode in [SimdMode::Wide4, SimdMode::Auto] {
        assert_eq!(verim::parity_digest_f64(mode), reference);
    }
}
