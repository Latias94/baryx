//! Cephes SIMD and scalar transcendentals (ADR-0002).
//!
//! Uses 3-step Cody-Waite range reduction with 2-instruction IEEE-754 magic-constant RNE quadrant
//! rounding (avoiding WASM `i32x4_trunc_sat_f32x4`), fixed-point Payne-Hanek reduction
//! for large angles, zero hardware FMA, `(0, 0) -> +0.0` guard in `atan2`, cancellation-
//! free `acos` near `1.0`, and strict `NaN` propagation. Bit-exact across all 5 SIMD backends.

use core::f32::consts::{FRAC_2_PI, FRAC_PI_2, FRAC_PI_4, PI};

use super::scalar::{canonicalize_zero_f32, max_zero_f32, sqrt_f32};
use crate::simd::{
    MAX_SIMD_LANES, Scalar4Token, Simd, Simd4, Simd4Dispatch, SimdMode, dispatch_simd4,
};

// Cody-Waite split of pi/2. Rounding the first term to 13 fraction bits
// makes the second small enough to keep a much more accurate final tail.
const DP1: f32 = 1.570_800_8;
const DP2: f32 = -4.454_516e-6;
const DP3: f32 = 6.077_100_6e-11;

// Below this limit the quadrant fits in ten bits and q * DP1 and q * DP2 are exact.
const MAX_DIRECT_RAD: f32 = 1024.0;

/// Payne-Hanek reduction of a positive binary32 angle above MAX_DIRECT_RAD.
/// Returns the signed residual in [-pi/4, pi/4] and the nearest quadrant mod 4.
fn reduce_large(x: f32) -> (f32, u32) {
    if !x.is_finite() {
        return (f32::NAN, 0);
    }
    // floor(2^192 * 2/pi), least significant word first. Even at f32::MAX,
    // truncation contributes less than 2^-64 of a quadrant.
    const TWO_OVER_PI: [u32; 6] = [
        0x3c43_9041,
        0xdb62_9599,
        0xf534_ddc0,
        0xfc27_57d1,
        0x4e44_1529,
        0xa2f9_836e,
    ];
    let bits = x.to_bits();
    let mantissa = u64::from((bits & 0x007f_ffff) | 0x0080_0000);
    let mut product = [0_u32; 7];
    let mut carry = 0;
    for (out, word) in product.iter_mut().zip(TWO_OVER_PI) {
        let v = mantissa * u64::from(word) + carry;
        *out = v as u32;
        carry = v >> 32;
    }
    product[6] = carry as u32;

    // x = mantissa * 2^(exponent - 23). The binary point is at bit 88..=205.
    let point = 192 + 23 + 127 - (bits >> 23);
    let window = |start: u32| {
        let i = (start / 32) as usize;
        let pair = u64::from(product[i]) | (u64::from(product[i + 1]) << 32);
        (pair >> (start % 32)) as u32
    };
    // Keep two integer bits and 62 fractional bits. Subtract the nearest
    // integer before converting to f64 to retain tiny negative residuals.
    let fixed = (u64::from(window(point - 30)) << 32) | u64::from(window(point - 62));
    const UNIT: u64 = 1 << 62;
    let fraction = fixed & (UNIT - 1);
    let round_up = fraction >= UNIT / 2;
    let quadrant = ((fixed >> 62) as u32 + u32::from(round_up)) & 3;
    let offset = if round_up {
        -((UNIT - fraction) as f64)
    } else {
        fraction as f64
    };
    (
        (offset * (core::f64::consts::FRAC_PI_2 / UNIT as f64)) as f32,
        quadrant,
    )
}

#[inline(always)]
fn reduce_small<S: Simd>(s: S, x: S::F32s) -> (S::F32s, S::U32s) {
    // Nearest quadrant via magic-constant RNE (`x * (2/PI)` rounded to nearest integer).
    let (float_q, q_bits) = s.round_rne_magic(s.mul(x, s.splat_f32(FRAC_2_PI)));

    // 3-step Cody-Waite subtraction mapping `x` into `[-PI/4, PI/4]`.
    let mut r = s.sub(x, s.mul(float_q, s.splat_f32(DP1)));
    r = s.sub(r, s.mul(float_q, s.splat_f32(DP2)));
    r = s.sub(r, s.mul(float_q, s.splat_f32(DP3)));

    (r, q_bits)
}

#[inline(always)]
fn reduce_mixed<S: Simd>(s: S, x: S::F32s, huge: S::Mask) -> (S::F32s, S::U32s) {
    let (r, q) = reduce_small(s, s.select(huge, s.splat_f32(0.0), x));
    let mut angles = [0.0; MAX_SIMD_LANES];
    let mut residuals = [0.0; MAX_SIMD_LANES];
    let mut quadrants = [0; MAX_SIMD_LANES];
    s.store_f32s(x, &mut angles);
    s.store_f32s(r, &mut residuals);
    s.store_u32s(q, &mut quadrants);
    reduce_large_lanes(&angles[..S::LANES], &mut residuals, &mut quadrants);
    (s.load_f32s(&residuals), s.load_u32s(&quadrants))
}

#[cold]
fn reduce_large_lanes(
    angles: &[f32],
    residuals: &mut [f32; MAX_SIMD_LANES],
    quadrants: &mut [u32; MAX_SIMD_LANES],
) {
    for ((&angle, residual), quadrant) in angles.iter().zip(residuals).zip(quadrants) {
        if angle > MAX_DIRECT_RAD || !angle.is_finite() {
            (*residual, *quadrant) = reduce_large(angle);
        }
    }
}

/// Computes `(sin(x), cos(x))` across all lanes of `x` with ~1–2 ULP accuracy and bit-exact
/// parity across `Scalar4`, `Sse2`, `Avx2`, `Neon`, and `Wasm128`.
#[inline(always)]
pub fn sin_cos_simd<S: Simd>(s: S, angle: S::F32s) -> (S::F32s, S::F32s) {
    let sign_mask = s.splat_u32(0x8000_0000);
    let angle_bits = s.f32_to_bits(angle);
    let sin_sign_in = s.bit_and_u32(angle_bits, sign_mask);
    let x = s.abs(angle);

    let huge = s.mask_not(s.cmp_le(x, s.splat_f32(MAX_DIRECT_RAD)));
    let (r, q_bits) = if s.any_true(huge) {
        reduce_mixed(s, x, huge)
    } else {
        reduce_small(s, x)
    };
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

    // Propagate NaN on non-finite lanes (`r != r`).
    let finite_lane = s.cmp_eq(r, r);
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
    let p = asin_polynomial(s, x, z);

    let high = s.sub(s.splat_f32(FRAC_PI_2), s.add(p, p));
    let mag = s.select(greater, high, p);
    let valid = s.cmp_eq(input, input);
    let signed = s.canonicalize_zero(s.bits_to_f32(s.bit_xor_u32(s.f32_to_bits(mag), in_sign)));
    s.select(valid, signed, s.splat_f32(f32::NAN))
}

#[inline(always)]
fn asin_polynomial<S: Simd>(s: S, x: S::F32s, z: S::F32s) -> S::F32s {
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
    s.add(p, x)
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
/// and propagating `NaN` when either operand is `NaN`. Infinite pairs return the quadrant diagonals.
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

    // Avoid division by zero and use a unit ratio in the infinite quadrants.
    let inf = s.splat_f32(f32::INFINITY);
    let both_inf = s.mask_and(s.cmp_eq(ay, inf), s.cmp_eq(ax, inf));
    let one = s.splat_f32(1.0);
    let ay = s.select(both_inf, one, ay);
    let safe_ax = s.select(s.mask_or(x_zero, both_inf), one, ax);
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

/// Deterministic scalar sine in radians, bit-identical to the sine from [sin_cos_simd].
#[inline]
pub fn sin(x: f32) -> f32 {
    sin_cos(x).0
}

/// Evaluate both numerators and the denominator in one fixed-width batch.
#[inline]
pub(super) fn slerp_sines(a: f32, b: f32, theta: f32) -> [f32; 3] {
    struct Sines([f32; 4]);

    impl Simd4Dispatch for Sines {
        type Output = [f32; 3];

        #[inline(always)]
        fn call<S: Simd4>(self, s: S) -> Self::Output {
            let (sines, _) = sin_cos_simd(s, s.load_f32s(&self.0));
            let mut lanes = [0.0; 4];
            s.store_f32s(sines, &mut lanes);
            let [a, b, theta, _] = lanes;
            [a, b, theta]
        }
    }

    dispatch_simd4(SimdMode::Wide4, Sines([a, b, theta, 0.0]))
}

/// Deterministic scalar cosine in radians, bit-identical to the cosine from [sin_cos_simd].
#[inline]
pub fn cos(x: f32) -> f32 {
    sin_cos(x).1
}

/// Computes tangent in radians as the sine divided by the cosine from [sin_cos_simd].
///
/// Non-finite angles return a canonical quiet NaN. Both zero signs return `+0.0`.
#[inline(always)]
pub fn tan_simd<S: Simd>(s: S, x: S::F32s) -> S::F32s {
    let (sin, cos) = sin_cos_simd(s, x);
    let finite = s.cmp_lt(s.abs(x), s.splat_f32(f32::INFINITY));
    let tan = s.canonicalize_zero(s.div(sin, cos));
    s.select(finite, tan, s.splat_f32(f32::NAN))
}

/// Deterministic scalar tangent in radians using the same path as [tan_simd].
#[inline]
pub fn tan(x: f32) -> f32 {
    tan_simd(Scalar4Token, Scalar4Token.splat_f32(x)).0[0]
}

/// Deterministic scalar `asin(x)` clamped to `[-1, 1]` (propagates `NaN`).
#[inline]
pub fn asin(x: f32) -> f32 {
    asin_simd(Scalar4Token, Scalar4Token.splat_f32(x)).0[0]
}

/// Deterministic scalar `acos(x)` clamped to `[-1, 1]` (propagates `NaN`).
#[inline]
pub fn acos(x: f32) -> f32 {
    // Keep the arithmetic of the selected acos_simd lane, including its final NaN mask.
    let result = if x > 0.5 {
        let half_diff = max_zero_f32(0.5 * (1.0 - x));
        // The root lies in [0, 0.5], so asin always uses its low polynomial.
        // Square the rounded root again, exactly as asin_simd does.
        let s = Scalar4Token;
        let root = s.splat_f32(sqrt_f32(half_diff));
        let p = asin_polynomial(s, root, s.mul(root, root)).0[0];
        2.0 * canonicalize_zero_f32(p)
    } else {
        FRAC_PI_2 - asin(x)
    };
    if x.is_nan() {
        f32::NAN
    } else {
        canonicalize_zero_f32(result)
    }
}

/// Deterministic scalar arctangent in radians using the same path as [atan_simd].
#[inline]
pub fn atan(x: f32) -> f32 {
    atan_simd(Scalar4Token, Scalar4Token.splat_f32(x)).0[0]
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
    use super::*;
    use crate::fp_guard::DeterministicFpGuard;
    use crate::simd::{SimdDispatch, SimdLevel, dispatch_simd, native_test_levels};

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
    fn sin_cos_full_range_regressions() {
        // Reference values rounded to binary32 for the exact binary32 inputs.
        for (x, sin_bits, cos_bits) in [
            (f32::from_bits(0x4096_cbe4), 0xbf80_0000, 0x324c_de2e),
            (f32::from_bits(0x437c_e5f1), 0x3f80_0000, 0xb18f_d1de),
            (1024.0_f32, 0xbe22_5693, 0x3f7c_c335),
            (
                crate::math::next_up_f32(1024.0_f32),
                0xbe22_36fb,
                0x3f7c_c479,
            ),
            (100_000.0, 0x3d12_6d55, 0xbf7f_d61c),
            (1.0e20, 0x3f28_1569, 0x3f41_1723),
            (f32::MAX, 0xbf05_99b3, 0x3f5a_5f96),
        ] {
            let (s, c) = sin_cos(x);
            assert!(s.to_bits().abs_diff(sin_bits) <= 2, "sin({x}) = {s}");
            assert!(c.to_bits().abs_diff(cos_bits) <= 2, "cos({x}) = {c}");
            assert_eq!(sin_cos(-x), (-s, c));
        }
    }

    #[test]
    #[allow(clippy::disallowed_methods)] // Oracle comparison against host libm f64 reference only.
    fn trig_matches_f64_oracle_and_is_bit_exact_across_backends() {
        let _guard = DeterministicFpGuard::enter();
        let angles = [
            -f32::MAX,
            -PI,
            -FRAC_PI_2,
            -0.0,
            0.0,
            FRAC_PI_4,
            100_000.0,
            1.0e20,
        ];
        let unit_vals = [-1.05, -1.0, -0.75, -0.25, 0.0, 0.5, 0.999_999_94, 1.05];
        let inf = f32::INFINITY;
        let ys = [0.0, 0.0, 1.0, -3.0, inf, -inf, inf, -inf];
        let xs = [0.0, -1.0, 0.0, -4.0, inf, inf, -inf, -inf];

        let baseline = dispatch_simd(
            SimdLevel::Scalar4,
            TrigParityKernel {
                angles,
                unit_vals,
                ys,
                xs,
            },
        );

        for level in native_test_levels() {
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
        let diagonal_angles = [FRAC_PI_4, -FRAC_PI_4, 3.0 * FRAC_PI_4, -3.0 * FRAC_PI_4];
        assert_eq!(baseline.atan2_bits[4..], diagonal_angles.map(f32::to_bits));
        for ((y, x), expected) in ys[4..].iter().zip(&xs[4..]).zip(diagonal_angles) {
            assert_eq!(atan2(*y, *x).to_bits(), expected.to_bits());
        }

        // Sample every finite exponent, including subnormals and mantissa boundaries.
        let samples = (0..255).flat_map(|exp| {
            [0, 1, 0x35_79bd, 0x7f_ffff].map(move |frac| f32::from_bits((exp << 23) | frac))
        });
        let gameplay = (-200..=200).map(|i| i as f32 * 0.137);
        let large = [
            -250_000.0, -100_001.0, 100_001.0, 100_002.0, 250_000.0, 1.0e8,
        ];
        for x in samples.chain(gameplay).chain(large) {
            let (s, c) = sin_cos(x);
            let rs = (x as f64).sin() as f32;
            let rc = (x as f64).cos() as f32;
            assert!(
                s.to_bits().abs_diff(rs.to_bits()) <= 2,
                "sin({x}): {s} vs {rs}"
            );
            assert!(
                c.to_bits().abs_diff(rc.to_bits()) <= 2,
                "cos({x}): {c} vs {rc}"
            );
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
