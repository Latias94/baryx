//! Numerical and wire-format contracts for the public API.

mod double_precision;
mod exhaustive_f32;
mod graphics;
mod math_hot_path_parity;
mod nan_and_slice;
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
    assert_eq!(baseline, 0x3c70_ddd0_9aec_fda7);
}

#[test]
fn binary64_digest_matches_all_available_backends() {
    let reference = verim::parity_digest_f64(SimdMode::Scalar4);
    assert_eq!(reference, 0xaa2e_6373_e160_5cbe);
    for mode in [SimdMode::Wide4, SimdMode::Auto] {
        assert_eq!(verim::parity_digest_f64(mode), reference);
    }
}

#[test]
fn scale_dependent_norms_and_linear_systems() {
    use verim::math::{Mat3, SymMat2, SymMat3, Vec2, Vec3, Vec4};
    for s in [1e20_f32, 1e-30, 1e-20] {
        assert_eq!(Vec2::new(s, 0.).length(), s);
        assert_eq!(Vec3::new(0., s, 0.).length(), s);
        assert_eq!(Vec4::new(0., 0., 0., s).length(), s);
    }
    let s = 1e20;
    let b = SymMat2 {
        xx: s,
        yy: s,
        xy: s * 0.5,
    };
    let v = Vec2::new(-2., 3.);
    assert!((b.mul_vec2(b.inverse_or_zero().mul_vec2(v)) - v).length() < 1e-5);
    for a in [
        SymMat3 {
            xy: s * 0.5,
            ..SymMat3::from_diagonal(Vec3::splat(s))
        },
        SymMat3::from_diagonal(Vec3::new(2e20, 2e20, 5e19)),
    ] {
        let m = Mat3 {
            x_axis: a.mul_vec3(Vec3::X),
            y_axis: a.mul_vec3(Vec3::Y),
            z_axis: a.mul_vec3(Vec3::Z),
        };
        for axis in [Vec3::X, Vec3::Y, Vec3::Z] {
            assert!((a.mul_vec3(a.inverse_or_zero().mul_vec3(axis)) - axis).length() < 1e-5);
            assert!((a.mul_vec3(m.solve_or_zero(axis)) - axis).length() < 1e-5);
        }
    }
}
#[test]
fn extreme_column_spread_keeps_the_only_nonzero_minor() {
    use verim::math::{DMat3, DMat4};
    let h = f64::from_bits(1623 << 52);
    let l = 1. / h;
    let a = DMat3::from_cols_array(&[h, 0., 0., h, 0., l, 0., 1., 1.]);
    let b = DMat4::from_cols_array(&[h, 0., 0., 0., h, 0., l, 0., 0., 1., 1., 0., 0., 0., 0., 1.]);
    assert_eq!(a.determinant(), -1.);
    assert_eq!(b.determinant(), -1.);
    assert_eq!(a.inverse_or_zero() * a, DMat3::IDENTITY);
    assert_eq!(b.inverse_or_zero() * b, DMat4::IDENTITY);
}
