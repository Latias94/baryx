//! Cephes SIMD and scalar transcendentals (ADR-0002).
//!
//! Uses 3-step Cody-Waite range reduction with 2-instruction IEEE-754 magic-constant RNE quadrant
//! rounding (avoiding WASM `i32x4_trunc_sat_f32x4`), fixed-point Payne-Hanek reduction
//! for large angles, zero hardware FMA, `(0, 0) -> +0.0` guard in `atan2`, cancellation-
//! free `acos` near `1.0`, and strict `NaN` propagation. Bit-exact across all 5 SIMD backends.

use core::f32::consts::{FRAC_2_PI, FRAC_PI_2, FRAC_PI_4, PI};

use super::scalar::{abs_f32, canonicalize_zero_f32, max_zero_f32, sqrt_f32_nonneg};
use crate::simd::{MAX_SIMD_LANES, RNE_MAGIC_BITS, RNE_MAGIC_F32, Scalar4Token, Simd};

// Cody-Waite split of pi/2. Rounding the first term to 13 fraction bits
// makes the second small enough to keep a much more accurate final tail.
const DP1: f32 = 1.570_800_8;
const DP2: f32 = -4.454_516e-6;
const DP3: f32 = 6.077_100_6e-11;

// Below this limit the quadrant fits in ten bits and q * DP1 and q * DP2 are exact.
const MAX_DIRECT_RAD: f32 = 1024.0;

/// Payne-Hanek reduction of a positive binary32 angle above MAX_DIRECT_RAD.
/// Returns the signed residual in [-pi/4, pi/4] and the nearest quadrant mod 4.
#[cold]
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

// Degree-17 odd Remez minimax polynomial for `(atan(r) - r) / r^3` in `u = r^2` on `[0, 1]`.
// Evaluates `atan(1.0) == FRAC_PI_4` bit-exact (`0x3f49_0fdb`) and keeps `atan2` within <= 2 ULP
// across all octants with a single hardware division.
const ATAN_C0: f32 = f32::from_bits(0xbeaa_aa6e); // -3.3333153e-1
const ATAN_C1: f32 = f32::from_bits(0x3e4c_bc7a); //  1.9993773e-1
const ATAN_C2: f32 = f32::from_bits(0xbe11_856e); // -1.4211056e-1
const ATAN_C3: f32 = f32::from_bits(0x3dda_7097); //  1.0666006e-1
const ATAN_C4: f32 = f32::from_bits(0xbd9a_ab5f); // -7.5522177e-2
const ATAN_C5: f32 = f32::from_bits(0x3d30_fef8); //  4.3211907e-2
const ATAN_C6: f32 = f32::from_bits(0xbc86_1619); // -1.6367959e-2
const ATAN_C7: f32 = f32::from_bits(0x3b3f_6938); //  2.9207002e-3

#[inline(always)]
fn atan_octant_simd<S: Simd>(s: S, r: S::F32s) -> S::F32s {
    let u = s.mul(r, r);
    let u2 = s.mul(u, u);
    let u4 = s.mul(u2, u2);
    let p0 = s.add(s.splat_f32(ATAN_C0), s.mul(s.splat_f32(ATAN_C1), u));
    let p1 = s.add(s.splat_f32(ATAN_C2), s.mul(s.splat_f32(ATAN_C3), u));
    let p2 = s.add(s.splat_f32(ATAN_C4), s.mul(s.splat_f32(ATAN_C5), u));
    let p3 = s.add(s.splat_f32(ATAN_C6), s.mul(s.splat_f32(ATAN_C7), u));
    let lo = s.add(p0, s.mul(p1, u2));
    let hi = s.add(p2, s.mul(p3, u2));
    let p = s.add(lo, s.mul(hi, u4));
    s.add(r, s.mul(s.mul(r, u), p))
}

#[inline(always)]
fn atan_octant_scalar(r: f32) -> f32 {
    let u = r * r;
    let u2 = u * u;
    let u4 = u2 * u2;
    let p0 = ATAN_C0 + ATAN_C1 * u;
    let p1 = ATAN_C2 + ATAN_C3 * u;
    let p2 = ATAN_C4 + ATAN_C5 * u;
    let p3 = ATAN_C6 + ATAN_C7 * u;
    let lo = p0 + p1 * u2;
    let hi = p2 + p3 * u2;
    let p = lo + hi * u4;
    r + (r * u) * p
}

/// Computes `atan2(y, x)` across all SIMD lanes (`[-PI, PI]`) via a single-division first-octant
/// fold, returning `+0.0` for `(±0, ±0)` and propagating `NaN` when either operand is `NaN`.
/// Infinite pairs return the quadrant diagonals.
#[inline(always)]
pub fn atan2_simd<S: Simd>(s: S, y: S::F32s, x: S::F32s) -> S::F32s {
    let sign_mask = s.splat_u32(0x8000_0000);
    let y_sign = s.bit_and_u32(s.f32_to_bits(y), sign_mask);
    let ay = s.abs(y);
    let ax = s.abs(x);

    let zero = s.splat_f32(0.0);
    let one = s.splat_f32(1.0);
    let inf = s.splat_f32(f32::INFINITY);

    let swap = s.cmp_gt(ay, ax);
    let min_xy = s.select(swap, ax, ay);
    let max_xy = s.select(swap, ay, ax);

    // Guard `(0, 0)` and `(±inf, ±inf)` before the single hardware division.
    let both_zero = s.cmp_eq(max_xy, zero);
    let both_inf = s.cmp_eq(min_xy, inf);
    let num = s.select(both_inf, one, min_xy);
    let den = s.select(s.mask_or(both_zero, both_inf), one, max_xy);

    let r = s.div(num, den);
    let p = atan_octant_simd(s, r);

    // Direct four-octant reconstruction with a single addition avoids double rounding:
    //   (!swap, !x_neg): 0      + p
    //   ( swap, !x_neg): PI/2   - p
    //   ( swap,  x_neg): PI/2   + p
    //   (!swap,  x_neg): PI     - p
    let x_neg = s.cmp_lt(x, zero);
    let offset = s.select(
        swap,
        s.splat_f32(FRAC_PI_2),
        s.select(x_neg, s.splat_f32(PI), zero),
    );
    let signed_p = s.neg_if(swap, s.neg_if(x_neg, p));
    let angle = s.add(offset, signed_p);
    let signed = s.canonicalize_zero(s.bits_to_f32(s.bit_xor_u32(s.f32_to_bits(angle), y_sign)));
    let valid = s.mask_and(s.cmp_eq(y, y), s.cmp_eq(x, x));
    s.select(valid, signed, s.splat_f32(f32::NAN))
}

#[inline(always)]
fn sin_cos_poly_scalar(r: f32) -> (f32, f32) {
    let r2 = r * r;
    let r4 = r2 * r2;

    // Cephes cos(r) degree-8 polynomial on [-PI/4, PI/4] (separate mul/add, identical to SIMD).
    let mut taylor_cos = 2.443_315_7e-5 * r2;
    taylor_cos -= 1.388_731_6e-3;
    taylor_cos *= r2;
    taylor_cos += 4.166_664_6e-2;
    taylor_cos *= r4;
    taylor_cos -= 0.5 * r2;
    taylor_cos += 1.0;

    // Cephes sin(r) degree-7 polynomial on [-PI/4, PI/4] (separate mul/add, identical to SIMD).
    let mut taylor_sin = -1.951_529_6e-4 * r2;
    taylor_sin += 8.332_161e-3;
    taylor_sin *= r2;
    taylor_sin -= 1.666_665_5e-1;
    taylor_sin *= r2;
    taylor_sin *= r;
    taylor_sin += r;

    (taylor_sin, taylor_cos)
}

#[inline(always)]
fn sin_cos_reconstruct_scalar(r: f32, q_bits: u32, sin_sign_in: u32) -> (f32, f32) {
    let (taylor_sin, taylor_cos) = sin_cos_poly_scalar(r);
    let bit0 = q_bits & 1;
    let bit1 = (q_bits >> 1) & 1;
    let swap_mask = 0_u32.wrapping_sub(bit0);
    let ts_bits = taylor_sin.to_bits();
    let tc_bits = taylor_cos.to_bits();
    let sin_mag_bits = (tc_bits & swap_mask) | (ts_bits & !swap_mask);
    let cos_mag_bits = (ts_bits & swap_mask) | (tc_bits & !swap_mask);
    let sin_flip = bit1 << 31;
    let cos_flip = (bit0 ^ bit1) << 31;
    let out_sin = f32::from_bits(sin_mag_bits ^ sin_sign_in ^ sin_flip);
    let out_cos = f32::from_bits(cos_mag_bits ^ cos_flip);
    (
        canonicalize_zero_f32(out_sin),
        canonicalize_zero_f32(out_cos),
    )
}

#[cold]
fn sin_cos_large_scalar(x: f32, sin_sign_in: u32) -> (f32, f32) {
    if !x.is_finite() {
        return (f32::NAN, f32::NAN);
    }
    let (r, q_bits) = reduce_large(x);
    sin_cos_reconstruct_scalar(r, q_bits, sin_sign_in)
}

/// Fast branchless single-lane `(sin(x), cos(x))` specialized for `x` in `[0, PI/2]`.
///
/// Bit-identical to [`sin_cos`] on every `f32` in `[0.0, FRAC_PI_2]` without general quadrant
/// rounding or Payne-Hanek guards.
#[inline(always)]
pub(super) fn sin_cos_first_quadrant(x: f32) -> (f32, f32) {
    debug_assert!((0.0..=2.0).contains(&x));
    let q1 = u32::from(x * FRAC_2_PI > 0.5);
    let mask = 0_u32.wrapping_sub(q1);
    let r_q1 = ((x - DP1) - DP2) - DP3;
    let r = f32::from_bits((r_q1.to_bits() & mask) | (x.to_bits() & !mask));
    let (taylor_sin, taylor_cos) = sin_cos_poly_scalar(r);
    let ts_bits = taylor_sin.to_bits();
    let tc_bits = taylor_cos.to_bits();
    let out_sin = f32::from_bits((tc_bits & mask) | (ts_bits & !mask));
    let out_cos = f32::from_bits(((ts_bits ^ 0x8000_0000) & mask) | (tc_bits & !mask));
    (
        canonicalize_zero_f32(out_sin),
        canonicalize_zero_f32(out_cos),
    )
}

/// Deterministic scalar `(sin(x), cos(x))` using the exact same Cephes path as SIMD.
#[inline]
pub fn sin_cos(angle: f32) -> (f32, f32) {
    let angle_bits = angle.to_bits();
    let sin_sign_in = angle_bits & 0x8000_0000;
    let x = f32::from_bits(angle_bits & 0x7FFF_FFFF);
    if x <= MAX_DIRECT_RAD {
        let shifted = (x * FRAC_2_PI) + RNE_MAGIC_F32;
        let float_q = shifted - RNE_MAGIC_F32;
        let q_bits = shifted.to_bits().wrapping_sub(RNE_MAGIC_BITS);
        let mut r = x - float_q * DP1;
        r -= float_q * DP2;
        r -= float_q * DP3;
        return sin_cos_reconstruct_scalar(r, q_bits, sin_sign_in);
    }
    sin_cos_large_scalar(x, sin_sign_in)
}

/// Deterministic scalar sine in radians, bit-identical to the sine from [sin_cos_simd].
#[inline]
pub fn sin(x: f32) -> f32 {
    sin_cos(x).0
}

/// Sine weights and common denominator for quaternion extrapolation.
#[inline]
pub(super) fn slerp_sines(a: f32, b: f32, theta: f32) -> [f32; 3] {
    [sin(a), sin(b), sin(theta)]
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
    if !x.is_finite() {
        return crate::simd::canonical_nan_f32();
    }
    let (sin, cos) = sin_cos(x);
    canonicalize_zero_f32(sin / cos)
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
        let root = sqrt_f32_nonneg(half_diff);
        let z = root * root;
        let mut p = 4.216_32e-2 * z;
        p += 2.418_131e-2;
        p *= z;
        p += 4.547_002_5e-2;
        p *= z;
        p += 7.495_3e-2;
        p *= z;
        p += 1.666_675_2e-1;
        p *= z;
        p *= root;
        p += root;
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
///
/// Bit-identical to [`atan2_simd`] across all five SIMD backends.
#[inline]
pub fn atan2(y: f32, x: f32) -> f32 {
    if y.is_nan() || x.is_nan() {
        return f32::NAN;
    }
    let ay = abs_f32(y);
    let ax = abs_f32(x);
    let swap = ay > ax;
    let (min_xy, max_xy) = if swap { (ax, ay) } else { (ay, ax) };
    let both_zero = max_xy == 0.0;
    let both_inf = min_xy == f32::INFINITY;
    let num = if both_inf { 1.0 } else { min_xy };
    let den = if both_zero || both_inf { 1.0 } else { max_xy };
    let r = num / den;
    let p = atan_octant_scalar(r);
    let x_neg = x < 0.0;
    let offset = if swap {
        FRAC_PI_2
    } else if x_neg {
        PI
    } else {
        0.0
    };
    let signed_p = if swap != x_neg { -p } else { p };
    let angle = offset + signed_p;
    let signed = if y.is_sign_negative() { -angle } else { angle };
    canonicalize_zero_f32(signed)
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
    fn slerp_sines_and_tangent_match_each_simd_lane() {
        struct Angles([f32; 8]);
        impl SimdDispatch for Angles {
            type Output = ();

            #[inline(always)]
            fn call<S: Simd>(self, s: S) {
                for angles in self.0.chunks_exact(S::LANES) {
                    let v = s.load_f32s(angles);
                    let mut sines = [0; 8];
                    let mut tangents = [0; 8];
                    s.store_u32s(s.f32_to_bits(sin_cos_simd(s, v).0), &mut sines);
                    s.store_u32s(s.f32_to_bits(tan_simd(s, v)), &mut tangents);
                    for (i, triple) in angles.windows(3).enumerate() {
                        let got = slerp_sines(triple[0], triple[1], triple[2]);
                        assert_eq!(got.map(f32::to_bits), sines[i..i + 3], "{:?}", S::LEVEL);
                    }
                    for (&x, bits) in angles.iter().zip(tangents) {
                        assert_eq!(tan(x).to_bits(), bits, "{:?} x={x:?}", S::LEVEL);
                    }
                }
            }
        }
        for level in core::iter::once(SimdLevel::Scalar4).chain(native_test_levels()) {
            for angles in [
                [-0.0, 0.0, FRAC_PI_4, -FRAC_PI_2, PI, -PI, 0.125, -0.375],
                [
                    MAX_DIRECT_RAD,
                    f32::from_bits(MAX_DIRECT_RAD.to_bits() + 1),
                    -1e20,
                    f32::MAX,
                    f32::INFINITY,
                    f32::NEG_INFINITY,
                    f32::from_bits(0xff80_0001),
                    f32::from_bits(1),
                ],
            ] {
                dispatch_simd(level, Angles(angles));
            }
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

    #[test]
    fn sin_cos_first_quadrant_matches_sin_cos_across_boundary() {
        for x in [
            0.0_f32,
            f32::from_bits(1),
            1.0e-20,
            0.25,
            crate::math::next_down_f32(FRAC_PI_4),
            FRAC_PI_4,
            crate::math::next_up_f32(FRAC_PI_4),
            1.0,
            crate::math::next_down_f32(FRAC_PI_2),
            FRAC_PI_2,
            crate::math::next_up_f32(FRAC_PI_2),
            DP1,
        ] {
            let (s0, c0) = sin_cos_first_quadrant(x);
            let (s1, c1) = sin_cos(x);
            assert_eq!(s0.to_bits(), s1.to_bits(), "sin mismatch at x={x:?}");
            assert_eq!(c0.to_bits(), c1.to_bits(), "cos mismatch at x={x:?}");
        }
        let step = if cfg!(miri) { 64 } else { 1 };
        for i in (0..=4096).step_by(step) {
            let x = (i as f32) * (FRAC_PI_2 / 4096.0);
            let (s0, c0) = sin_cos_first_quadrant(x);
            let (s1, c1) = sin_cos(x);
            assert_eq!(s0.to_bits(), s1.to_bits(), "sin mismatch at i={i}, x={x:?}");
            assert_eq!(c0.to_bits(), c1.to_bits(), "cos mismatch at i={i}, x={x:?}");
        }
    }

    #[test]
    #[allow(clippy::disallowed_methods)] // Host f64 atan2 oracle for ULP accuracy checks only.
    fn atan2_single_division_is_within_two_ulps_and_bit_exact_across_backends() {
        let _guard = DeterministicFpGuard::enter();
        let specials = [
            0.0_f32,
            -0.0,
            f32::from_bits(1),
            -f32::from_bits(1),
            f32::MIN_POSITIVE,
            -f32::MIN_POSITIVE,
            1.0,
            -1.0,
            f32::MAX,
            -f32::MAX,
            f32::INFINITY,
            f32::NEG_INFINITY,
            f32::NAN,
            f32::from_bits(0xffc0_1234),
        ];

        // Verify exact special-case bit contract across all (y, x) pairs.
        for &y in &specials {
            for &x in &specials {
                let got = atan2(y, x);
                if y.is_nan() || x.is_nan() {
                    assert_eq!(got.to_bits(), f32::NAN.to_bits(), "atan2({y}, {x})");
                } else if y == 0.0 && x == 0.0 {
                    assert_eq!(got.to_bits(), 0.0_f32.to_bits(), "atan2({y:?}, {x:?})");
                } else if y.is_infinite() && x.is_infinite() {
                    let base = if x.is_sign_positive() {
                        FRAC_PI_4
                    } else {
                        3.0 * FRAC_PI_4
                    };
                    let expected = if y.is_sign_negative() { -base } else { base };
                    assert_eq!(got.to_bits(), expected.to_bits(), "atan2({y}, {x})");
                } else if x == 0.0 {
                    let expected = if y.is_sign_negative() {
                        -FRAC_PI_2
                    } else {
                        FRAC_PI_2
                    };
                    assert_eq!(got.to_bits(), expected.to_bits(), "atan2({y}, {x})");
                } else if y == 0.0 {
                    let expected = if x < 0.0 {
                        if y.is_sign_negative() { -PI } else { PI }
                    } else {
                        0.0
                    };
                    assert_eq!(got.to_bits(), expected.to_bits(), "atan2({y:?}, {x:?})");
                } else {
                    let expected = f64::from(y).atan2(f64::from(x)) as f32;
                    let expected = canonicalize_zero_f32(expected);
                    let ulp = got.to_bits().abs_diff(expected.to_bits());
                    assert!(
                        ulp <= 2,
                        "atan2({y}, {x}): got={got} ({:#010x}) expected={expected} ({:#010x}) ulp={ulp}",
                        got.to_bits(),
                        expected.to_bits(),
                    );
                }
            }
        }

        // Verify scalar == Scalar4 == Sse2 == Avx2 (and Neon/Wasm128) bit-exactness plus <= 2 ULP
        // over dense octant sweeps and multi-exponent pseudorandom pairs.
        #[derive(Copy, Clone)]
        struct Atan2Batch([f32; 8], [f32; 8]);
        impl SimdDispatch for Atan2Batch {
            type Output = [u32; 8];
            #[inline(always)]
            fn call<S: Simd>(self, s: S) -> [u32; 8] {
                let mut out = [0; 8];
                let mut off = 0;
                while off < 8 {
                    let v = atan2_simd(s, s.load_f32s(&self.0[off..]), s.load_f32s(&self.1[off..]));
                    s.store_u32s(s.f32_to_bits(v), &mut out[off..]);
                    off += S::LANES;
                }
                out
            }
        }

        let mut seed = 0x51a7_2c09_u32;
        let mut next = || {
            seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            seed
        };

        let check_batch = |ys: [f32; 8], xs: [f32; 8]| {
            let expected: [u32; 8] = core::array::from_fn(|i| atan2(ys[i], xs[i]).to_bits());
            let batch = Atan2Batch(ys, xs);
            assert_eq!(dispatch_simd(SimdLevel::Scalar4, batch), expected);
            for level in native_test_levels() {
                assert_eq!(
                    dispatch_simd(level, batch),
                    expected,
                    "{level:?} atan2 diverged on ys={ys:?} xs={xs:?}"
                );
            }
            for i in 0..8 {
                let (y, x) = (ys[i], xs[i]);
                if y.is_finite() && x.is_finite() && (y != 0.0 || x != 0.0) {
                    let got = f32::from_bits(expected[i]);
                    let ref_val = canonicalize_zero_f32(f64::from(y).atan2(f64::from(x)) as f32);
                    let ulp = got.to_bits().abs_diff(ref_val.to_bits());
                    assert!(
                        ulp <= 2,
                        "atan2({y}, {x}): got={got} ref={ref_val} ulp={ulp}"
                    );
                }
            }
        };

        // Special batch mixing zeros, infinities, NaNs, subnormals, and diagonals.
        check_batch(
            [
                0.0,
                -0.0,
                f32::INFINITY,
                -f32::INFINITY,
                1.0,
                -1.0,
                f32::NAN,
                f32::from_bits(1),
            ],
            [
                0.0,
                -0.0,
                -f32::INFINITY,
                f32::INFINITY,
                0.0,
                -0.0,
                1.0,
                f32::from_bits(1),
            ],
        );

        let rounds = if cfg!(miri) { 4 } else { 2048 };
        for _ in 0..rounds {
            let ys = core::array::from_fn(|_| {
                let bits = next();
                // Keep exponents within finite range while covering all signs and magnitudes.
                let exp = ((bits >> 23) % 253) + 1;
                f32::from_bits((bits & 0x807f_ffff) | (exp << 23))
            });
            let xs = core::array::from_fn(|i| {
                let bits = next();
                // Pair nearby exponents half the time to stress all octant ratios in [0, 1].
                let y_exp = (ys[i].to_bits() >> 23) & 0xff;
                let delta = ((bits >> 23) % 13) as i32 - 6;
                let exp = (y_exp as i32 + delta).clamp(1, 253) as u32;
                f32::from_bits((bits & 0x807f_ffff) | (exp << 23))
            });
            check_batch(ys, xs);
        }
    }
}
