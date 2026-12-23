//! Branchless Cephes SIMD & scalar transcendentals (ADR-0002).
//!
//! Uses 3-step Cody-Waite range reduction with 2-instruction IEEE-754 magic-constant RNE quadrant
//! rounding (avoiding WASM `i32x4_trunc_sat_f32x4`), pure `#![no_std]` `f64` huge-angle modular
//! reduction preserving sign, zero hardware FMA, `(0, 0) -> +0.0` guard in `atan2`, cancellation-
//! free `acos` near `1.0`, and strict `NaN` propagation. Bit-exact across all 5 SIMD backends.

use core::f32::consts::{FRAC_2_PI, FRAC_PI_2, FRAC_PI_4, PI};

use crate::simd::{MAX_SIMD_LANES, Scalar4Token, Simd};

// 3-step Cody-Waite split of PI/2 (identical to Jolt Cephes `Vec4::SinCos`).
const DP1: f32 = 1.570_312_5;
const DP2: f32 = 0.000_483_751_3;
const DP3: f32 = 7.549_79e-8;

// Maximum magnitude directly reduced without `f64` modular wrap (keeps `quadrant <= 2^16`).
const MAX_DIRECT_RAD: f32 = 100_000.0;

/// Pure `#![no_std]` exact IEEE-754 `f64` modular wrap of a non-negative `f32` into `[-PI, PI]`.
///
/// Cold path invoked only when any lane has `|angle| > 100_000.0`. Uses deterministic binary
/// power-of-two subtraction of `f64::consts::TAU` (zero `libm` dependency, bit-exact on every ISA).
#[inline]
fn reduce_huge_nonneg_to_signed_pi(x: f32) -> f32 {
    if !x.is_finite() {
        return f32::NAN;
    }
    let tau = core::f64::consts::TAU;
    let mut rem = x as f64;
    if rem >= tau {
        // Find largest `2^p * tau <= rem` via IEEE exponent difference (pure integer/f64 math).
        let mut step = tau;
        while step * 2.0 <= rem && (step * 2.0).is_finite() {
            step *= 2.0;
        }
        while rem >= tau {
            if rem >= step {
                rem -= step;
            }
            step *= 0.5;
        }
    }
    if rem > core::f64::consts::PI {
        rem -= tau;
    }
    rem as f32
}

/// Computes `(sin(x), cos(x))` across all lanes of `x` with ~1–2 ULP accuracy and bit-exact
/// parity across `Scalar4`, `Sse2`, `Avx2`, `Neon`, and `Wasm128`.
#[inline(always)]
pub fn sin_cos_simd<S: Simd>(s: S, angle: S::F32s) -> (S::F32s, S::F32s) {
    let sign_mask = s.splat_u32(0x8000_0000);
    let angle_bits = s.f32_to_bits(angle);
    let mut sin_sign_in = s.bit_and_u32(angle_bits, sign_mask);
    let mut x = s.abs(angle);

    // Cold path for huge or non-finite angles (`|x| > 100k rad` or `Inf`/`NaN`):
    // reduces in `f64` mod `TAU` while preserving the remainder's sign bit in `sin_sign_in`.
    let huge = s.mask_not(s.cmp_le(x, s.splat_f32(MAX_DIRECT_RAD)));
    if s.any_true(huge) {
        let mut buf = [0.0f32; MAX_SIMD_LANES];
        s.store_f32s(x, &mut buf[..S::LANES]);
        for lane in buf.iter_mut().take(S::LANES) {
            if *lane > MAX_DIRECT_RAD || !lane.is_finite() {
                *lane = reduce_huge_nonneg_to_signed_pi(*lane);
            }
        }
        let rem = s.load_f32s(&buf[..S::LANES]);
        let rem_sign = s.bit_and_u32(s.f32_to_bits(rem), sign_mask);
        let flip_sin = s.select_u32(huge, rem_sign, s.splat_u32(0));
        sin_sign_in = s.bit_xor_u32(sin_sign_in, flip_sin);
        x = s.select(huge, s.abs(rem), x);
    }

    // Nearest quadrant via magic-constant RNE (`x * (2/PI)` rounded to nearest integer).
    let (float_q, q_bits) = s.round_rne_magic(s.mul(x, s.splat_f32(FRAC_2_PI)));

    // 3-step Cody-Waite subtraction mapping `x` into `[-PI/4, PI/4]`.
    let mut r = s.sub(x, s.mul(float_q, s.splat_f32(DP1)));
    r = s.sub(r, s.mul(float_q, s.splat_f32(DP2)));
    r = s.sub(r, s.mul(float_q, s.splat_f32(DP3)));

    let r2 = s.mul(r, r);
    let r4 = s.mul(r2, r2);

    // Cephes cos(r) degree-8 polynomial on [-PI/4, PI/4].
    let mut taylor_cos = s.mul(s.splat_f32(2.443_315_7e-5), r2);
    taylor_cos = s.sub(taylor_cos, s.splat_f32(1.388_731_6e-3));
    taylor_cos = s.mul(taylor_cos, r2);
    taylor_cos = s.add(taylor_cos, s.splat_f32(4.166_664_6e-2));
    taylor_cos = s.mul(taylor_cos, r4);
    taylor_cos = s.sub(taylor_cos, s.mul(s.splat_f32(0.5), r2));
    taylor_cos = s.add(taylor_cos, s.splat_f32(1.0));

    // Cephes sin(r) degree-7 polynomial on [-PI/4, PI/4].
    let mut taylor_sin = s.mul(s.splat_f32(-1.951_529_6e-4), r2);
    taylor_sin = s.add(taylor_sin, s.splat_f32(8.332_161e-3));
    taylor_sin = s.mul(taylor_sin, r2);
    taylor_sin = s.sub(taylor_sin, s.splat_f32(1.666_665_5e-1));
    taylor_sin = s.mul(taylor_sin, r2);
    taylor_sin = s.mul(taylor_sin, r);
    taylor_sin = s.add(taylor_sin, r);

    // Quadrant selection bits:
    // bit0 == 1 swaps sin/cos; bit1 flips sin sign; (bit0 ^ bit1) flips cos sign.
    let one_u = s.splat_u32(1);
    let bit0 = s.bit_and_u32(q_bits, one_u);
    let bit1 = s.bit_and_u32(s.shr_u32::<1>(q_bits), one_u);
    let swap_mask = s.cmp_eq_u32(bit0, one_u);

    let sin_mag = s.select(swap_mask, taylor_cos, taylor_sin);
    let cos_mag = s.select(swap_mask, taylor_sin, taylor_cos);

    let sin_flip = s.shl_u32::<31>(bit1);
    let cos_flip = s.shl_u32::<31>(s.bit_xor_u32(bit0, bit1));

    let out_sin =
        s.bits_to_f32(s.bit_xor_u32(s.f32_to_bits(sin_mag), s.bit_xor_u32(sin_sign_in, sin_flip)));
    let out_cos = s.bits_to_f32(s.bit_xor_u32(s.f32_to_bits(cos_mag), cos_flip));

    // Propagate NaN on non-finite lanes (`x != x`).
    let finite_lane = s.cmp_eq(x, x);
    let nan = s.splat_f32(f32::NAN);
    let final_sin = s.select(finite_lane, s.canonicalize_zero(out_sin), nan);
    let final_cos = s.select(finite_lane, s.canonicalize_zero(out_cos), nan);
    (final_sin, final_cos)
}

/// Computes `asin(x)` clamped to `[-1, 1]` across all SIMD lanes (`[-PI/2, PI/2]`), propagating `NaN`.
#[inline(always)]
pub fn asin_simd<S: Simd>(s: S, input: S::F32s) -> S::F32s {
    let sign_mask = s.splat_u32(0x8000_0000);
    let in_sign = s.bit_and_u32(s.f32_to_bits(input), sign_mask);
    // Operand order `min(1.0, |x|)` clamps finite `|x| > 1` to `1.0` while preserving `NaN`!
    let a = s.min(s.splat_f32(1.0), s.abs(input));

    let z1 = s.mul(a, a);
    let z2 = s.mul(s.splat_f32(0.5), s.sub(s.splat_f32(1.0), a));
    let x2 = s.sqrt(z2);

    let greater = s.cmp_gt(a, s.splat_f32(0.5));
    let z = s.select(greater, z2, z1);
    let x = s.select(greater, x2, a);

    let mut p = s.mul(s.splat_f32(4.216_32e-2), z);
    p = s.add(p, s.splat_f32(2.418_131e-2));
    p = s.mul(p, z);
    p = s.add(p, s.splat_f32(4.547_002_5e-2));
    p = s.mul(p, z);
    p = s.add(p, s.splat_f32(7.495_3e-2));
    p = s.mul(p, z);
    p = s.add(p, s.splat_f32(1.666_675_2e-1));
    p = s.mul(p, z);
    p = s.mul(p, x);
    p = s.add(p, x);

    let high = s.sub(s.splat_f32(FRAC_PI_2), s.add(p, p));
    let mag = s.select(greater, high, p);
    let valid = s.cmp_eq(input, input);
    let signed = s.canonicalize_zero(s.bits_to_f32(s.bit_xor_u32(s.f32_to_bits(mag), in_sign)));
    s.select(valid, signed, s.splat_f32(f32::NAN))
}

/// Computes `acos(x)` clamped to `[-1, 1]` across all SIMD lanes (`[0, PI]`), preserving ~1–2 ULP
/// accuracy near `x -> +1.0` via `2 * asin(sqrt((1 - x) / 2))` and propagating `NaN`.
#[inline(always)]
pub fn acos_simd<S: Simd>(s: S, input: S::F32s) -> S::F32s {
    let one = s.splat_f32(1.0);
    let half = s.splat_f32(0.5);
    let high_mask = s.cmp_gt(input, half);
    // Near +1.0: `acos(x) = 2 * asin(sqrt(max(0, (1 - x) / 2)))` avoids `PI/2 - asin(x)` cancellation.
    let half_diff = s.max_zero(s.mul(half, s.sub(one, input)));
    let high_acos = s.mul(s.splat_f32(2.0), asin_simd(s, s.sqrt(half_diff)));
    let std_acos = s.sub(s.splat_f32(FRAC_PI_2), asin_simd(s, input));
    let valid = s.cmp_eq(input, input);
    let res = s.canonicalize_zero(s.select(high_mask, high_acos, std_acos));
    s.select(valid, res, s.splat_f32(f32::NAN))
}

/// Computes `atan(x)` across all SIMD lanes (`[-PI/2, PI/2]`), propagating `NaN`.
#[inline(always)]
pub fn atan_simd<S: Simd>(s: S, input: S::F32s) -> S::F32s {
    let sign_mask = s.splat_u32(0x8000_0000);
    let in_sign = s.bit_and_u32(s.f32_to_bits(input), sign_mask);
    let ax = s.abs(input);

    let greater1 = s.cmp_gt(ax, s.splat_f32(0.414_213_57));
    let greater2 = s.cmp_gt(ax, s.splat_f32(2.414_213_7));

    let one = s.splat_f32(1.0);
    let x1 = s.div(s.sub(ax, one), s.add(ax, one));
    // Guard division when `ax == 0.0` (only lanes with `greater2` use `x2`).
    let safe_ax = s.select(greater2, ax, one);
    let x2 = s.div(s.splat_f32(-1.0), safe_ax);

    let mut x = s.select(greater1, x1, ax);
    let mut y = s.select(greater1, s.splat_f32(FRAC_PI_4), s.splat_f32(0.0));
    x = s.select(greater2, x2, x);
    y = s.select(greater2, s.splat_f32(FRAC_PI_2), y);

    let z = s.mul(x, x);
    let mut p = s.mul(s.splat_f32(8.053_744_5e-2), z);
    p = s.sub(p, s.splat_f32(1.387_768_5e-1));
    p = s.mul(p, z);
    p = s.add(p, s.splat_f32(1.997_771_1e-1));
    p = s.mul(p, z);
    p = s.sub(p, s.splat_f32(3.333_295e-1));
    p = s.mul(p, z);
    p = s.mul(p, x);
    p = s.add(p, x);
    y = s.add(y, p);

    let valid = s.cmp_eq(input, input);
    let signed = s.canonicalize_zero(s.bits_to_f32(s.bit_xor_u32(s.f32_to_bits(y), in_sign)));
    s.select(valid, signed, s.splat_f32(f32::NAN))
}

/// Computes `atan2(y, x)` across all SIMD lanes (`[-PI, PI]`), returning `+0.0` for `(±0, ±0)`
/// and propagating `NaN` when either operand is `NaN`.
#[inline(always)]
pub fn atan2_simd<S: Simd>(s: S, y: S::F32s, x: S::F32s) -> S::F32s {
    let sign_mask = s.splat_u32(0x8000_0000);
    let y_sign = s.bit_and_u32(s.f32_to_bits(y), sign_mask);
    let ay = s.abs(y);
    let ax = s.abs(x);

    let zero = s.splat_f32(0.0);
    let x_zero = s.cmp_eq(ax, zero);
    let y_zero = s.cmp_eq(ay, zero);
    let both_zero = s.mask_and(x_zero, y_zero);
    let x_neg = s.cmp_lt(x, zero);

    // Avoid `0/0` or `y/0` on lanes where `ax == 0`.
    let safe_ax = s.select(x_zero, s.splat_f32(1.0), ax);
    let mut angle = atan_simd(s, s.div(ay, safe_ax));

    // When `x < 0`, reflect across PI/2 (`PI - atan(|y|/|x|)`).
    angle = s.select(x_neg, s.sub(s.splat_f32(PI), angle), angle);
    // When `x == 0 && y != 0`, angle is `PI / 2`.
    angle = s.select(x_zero, s.splat_f32(FRAC_PI_2), angle);
    // Apply sign of `y`.
    angle = s.bits_to_f32(s.bit_xor_u32(s.f32_to_bits(angle), y_sign));
    // Box3D `(0, 0) -> +0.0` guard prevents `0/0 = NaN` or `±PI/2` on origin input.
    let finite_res = s.canonicalize_zero(s.select(both_zero, zero, angle));
    let valid = s.mask_and(s.cmp_eq(y, y), s.cmp_eq(x, x));
    s.select(valid, finite_res, s.splat_f32(f32::NAN))
}

/// Deterministic scalar `(sin(x), cos(x))` using the exact same Cephes path as SIMD.
#[inline]
pub fn sin_cos(angle: f32) -> (f32, f32) {
    let (s, c) = sin_cos_simd(Scalar4Token, Scalar4Token.splat_f32(angle));
    (s.0[0], c.0[0])
}

/// Deterministic scalar `asin(x)` clamped to `[-1, 1]` (propagates `NaN`).
#[inline]
pub fn asin(x: f32) -> f32 {
    asin_simd(Scalar4Token, Scalar4Token.splat_f32(x)).0[0]
}

/// Deterministic scalar `acos(x)` clamped to `[-1, 1]` (propagates `NaN`).
#[inline]
pub fn acos(x: f32) -> f32 {
    acos_simd(Scalar4Token, Scalar4Token.splat_f32(x)).0[0]
}

/// Deterministic scalar `atan2(y, x)` returning `+0.0` on `(±0.0, ±0.0)` and propagating `NaN`.
#[inline]
pub fn atan2(y: f32, x: f32) -> f32 {
    atan2_simd(
        Scalar4Token,
        Scalar4Token.splat_f32(y),
        Scalar4Token.splat_f32(x),
    )
    .0[0]
}

#[cfg(test)]
mod tests {
    use alloc::vec::Vec;

    use super::*;
    use crate::fp_guard::DeterministicFpGuard;
    use crate::simd::{SimdDispatch, SimdLevel, dispatch_simd};

    struct TrigParityKernel {
        angles: [f32; 8],
        unit_vals: [f32; 8],
        ys: [f32; 8],
        xs: [f32; 8],
    }

    #[derive(Debug, PartialEq, Eq)]
    struct TrigTrace {
        sin_bits: [u32; 8],
        cos_bits: [u32; 8],
        asin_bits: [u32; 8],
        acos_bits: [u32; 8],
        atan2_bits: [u32; 8],
    }

    impl SimdDispatch for TrigParityKernel {
        type Output = TrigTrace;

        #[inline(always)]
        fn call<S: Simd>(self, s: S) -> Self::Output {
            let mut out = TrigTrace {
                sin_bits: [0; 8],
                cos_bits: [0; 8],
                asin_bits: [0; 8],
                acos_bits: [0; 8],
                atan2_bits: [0; 8],
            };
            let mut off = 0;
            while off < 8 {
                let (sv, cv) = sin_cos_simd(s, s.load_f32s(&self.angles[off..]));
                let av = asin_simd(s, s.load_f32s(&self.unit_vals[off..]));
                let acv = acos_simd(s, s.load_f32s(&self.unit_vals[off..]));
                let a2v = atan2_simd(
                    s,
                    s.load_f32s(&self.ys[off..]),
                    s.load_f32s(&self.xs[off..]),
                );
                s.store_u32s(s.f32_to_bits(sv), &mut out.sin_bits[off..]);
                s.store_u32s(s.f32_to_bits(cv), &mut out.cos_bits[off..]);
                s.store_u32s(s.f32_to_bits(av), &mut out.asin_bits[off..]);
                s.store_u32s(s.f32_to_bits(acv), &mut out.acos_bits[off..]);
                s.store_u32s(s.f32_to_bits(a2v), &mut out.atan2_bits[off..]);
                off += S::LANES;
            }
            out
        }
    }

    #[test]
    #[allow(clippy::disallowed_methods)] // Oracle comparison against host libm f64 reference only.
    fn trig_matches_f64_oracle_and_is_bit_exact_across_backends() {
        let _guard = DeterministicFpGuard::enter();
        let angles = [
            -100_001.0, -PI, -FRAC_PI_2, -0.0, 0.0, FRAC_PI_4, 100_002.0, 1.0e8,
        ];
        let unit_vals = [-1.05, -1.0, -0.75, -0.25, 0.0, 0.5, 0.999_999_94, 1.05];
        let ys = [0.0, 0.0, 1.0, -1.0, 3.0, -3.0, 0.0, -0.0];
        let xs = [0.0, -1.0, 0.0, 0.0, 4.0, -4.0, 1.0, -1.0];

        let baseline = dispatch_simd(
            SimdLevel::Scalar4,
            TrigParityKernel {
                angles,
                unit_vals,
                ys,
                xs,
            },
        );

        let mut other_levels = Vec::new();
        #[cfg(all(target_arch = "x86_64", not(miri)))]
        {
            other_levels.push(SimdLevel::Sse2);
            if crate::simd::Avx2Token::try_new().is_some() {
                other_levels.push(SimdLevel::Avx2);
            }
        }
        #[cfg(all(target_arch = "aarch64", not(miri)))]
        {
            other_levels.push(SimdLevel::Neon);
        }
        #[cfg(all(target_arch = "wasm32", target_feature = "simd128", not(miri)))]
        {
            other_levels.push(SimdLevel::Wasm128);
        }

        for level in other_levels {
            let got = dispatch_simd(
                level,
                TrigParityKernel {
                    angles,
                    unit_vals,
                    ys,
                    xs,
                },
            );
            assert_eq!(got, baseline, "{level:?} trig diverged from Scalar4");
        }
        assert_eq!(baseline.sin_bits[4], 0.0_f32.to_bits());

        // Verify accuracy against f64 reference across gameplay AND huge angles (`100_001..1e8`).
        for &x in &[
            -250_000.0_f32,
            -100_001.0,
            100_001.0,
            100_002.0,
            250_000.0,
            1.0e8,
        ] {
            let (s, c) = sin_cos(x);
            let rs = (x as f64).sin() as f32;
            let rc = (x as f64).cos() as f32;
            assert!(
                crate::math::abs_f32(s - rs) < 1.5e-5,
                "huge sin({x}): got {s}, ref {rs}"
            );
            assert!(
                crate::math::abs_f32(c - rc) < 1.5e-5,
                "huge cos({x}): got {c}, ref {rc}"
            );
        }

        for i in -200..=200 {
            let x = (i as f32) * 0.137;
            let (s, c) = sin_cos(x);
            let rs = (x as f64).sin() as f32;
            let rc = (x as f64).cos() as f32;
            assert!(crate::math::abs_f32(s - rs) < 1.5e-6);
            assert!(crate::math::abs_f32(c - rc) < 1.5e-6);
        }

        // Verify cancellation-free `acos` near +1.0 (`0x3f7fffff` audit regression guard).
        let near_one = f32::from_bits(0x3f7f_ffff);
        let ref_acos = (near_one as f64).acos() as f32;
        let got_acos = acos(near_one);
        let ulp_diff = got_acos.to_bits().abs_diff(ref_acos.to_bits());
        assert!(
            ulp_diff <= 4,
            "acos(0x3f7fffff) ULP drift too large: got {got_acos}, ref {ref_acos}, ulp={ulp_diff}"
        );

        // Verify NaN propagation and atan2(0, 0) guard.
        assert!(asin(f32::NAN).is_nan());
        assert!(acos(f32::NAN).is_nan());
        assert!(atan2(f32::NAN, 0.0).is_nan());
        assert!(atan2(0.0, f32::NAN).is_nan());
        assert!(sin_cos(f32::INFINITY).0.is_nan());
        assert_eq!(atan2(0.0, 0.0).to_bits(), 0.0_f32.to_bits());
        assert!(crate::math::abs_f32(atan2(1.0, 0.0) - FRAC_PI_2) < 1.0e-6);
        assert!(crate::math::abs_f32(atan2(-1.0, 0.0) + FRAC_PI_2) < 1.0e-6);
        assert!(crate::math::abs_f32(atan2(0.0, -1.0) - PI) < 1.0e-6);

        // Verify asin/acos finite clamp outside [-1, 1] without returning NaN.
        assert!(asin(1.05).is_finite());
        assert!(acos(-1.05).is_finite());
        for i in -100..=100 {
            let u = (i as f32) * 0.01;
            let ra = (u as f64).asin() as f32;
            let rc = (u as f64).acos() as f32;
            assert!(crate::math::abs_f32(asin(u) - ra) < 1.5e-6);
            assert!(crate::math::abs_f32(acos(u) - rc) < 1.5e-6);
        }
    }
}
