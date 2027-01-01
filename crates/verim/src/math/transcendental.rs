//! Wide binary32 exponentials and logarithms, and binary64 range reduction for powers.

use core::f64::consts::{LOG2_E, SQRT_2};

use super::scalar::{abs_f32, trunc_f32};
use crate::simd::{RNE_MAGIC_BITS, RNE_MAGIC_F32, Scalar4Token, Simd};

// The high part has 15 significant bits, so k * LN2_HI is exact for |k| <= 150.
const LN2_HI: f32 = f32::from_bits(0x3f31_7200);
const LN2_LO: f32 = 1.428_606_8e-6;

// Last binary32 argument rounding to zero and first one rounding to infinity.
const EXP_ZERO: f32 = -103.972_084;
const EXP_INF: f32 = 88.722_84;

// The binary64 coefficients and kernels below are used by powf.
// Remez approximation of (2^f - 1) / f over [-0.5, 0.5]. Evaluating 1 + f * P(f)
// gives degree seven, exact powers at f = 0, and polynomial absolute error below 9e-11.
const EXP2_POLY: [f64; 7] = [
    1.531_008_303_447_025_8e-5,
    0.000_154_614_471_543_230_64,
    0.001_333_345_453_987_996,
    0.009_618_056_670_850_778,
    0.055_504_109_287_639_56,
    0.240_226_509_223_367_16,
    0.693_147_180_553_715_9,
];

// Remez approximation of atanh(u) / u in u² over [0, ((sqrt(2) - 1)/(sqrt(2) + 1))²].
const LOG_POLY: [f64; 7] = [
    0.084_195_483_025_371_08,
    0.090_609_037_976_639_69,
    0.111_117_193_732_411_81,
    0.142_857_079_785_216_33,
    0.200_000_000_310_916_86,
    0.333_333_333_332_759,
    1.000_000_000_000_000_2,
];

#[inline(always)]
fn estrin7(x: f64, [c6, c5, c4, c3, c2, c1, c0]: [f64; 7]) -> f64 {
    let x2 = x * x;
    let x4 = x2 * x2;
    let p0 = c0 + c1 * x;
    let p1 = c2 + c3 * x;
    let p2 = c4 + c5 * x;
    (p0 + p1 * x2) + (p2 + c6 * x2) * x4
}

#[inline]
fn exp2_wide(x: f64) -> f32 {
    if x.is_nan() {
        return f32::NAN;
    }
    if x >= 128.0 {
        return f32::INFINITY;
    }
    if x <= -150.0 {
        return 0.0;
    }

    // In this range adding 1.5 * 2^52 rounds to an integer with ties to even.
    const RNE_MAGIC: f64 = 6_755_399_441_055_744.0;
    let integer = (x + RNE_MAGIC) - RNE_MAGIC;
    let fraction = x - integer;
    let mantissa = 1.0 + fraction * estrin7(fraction, EXP2_POLY);
    // The scale is an exact, normal binary64 power of two even when the result is
    // subnormal in binary32. The final conversion performs the binary32 rounding.
    let scale = f64::from_bits(((integer as i32 + 1023) as u64) << 52);
    (mantissa * scale) as f32
}

#[inline]
fn log2_wide(x: f32) -> f64 {
    if x == 0.0 {
        return f64::NEG_INFINITY;
    }
    if x < 0.0 || x.is_nan() {
        return f64::NAN;
    }
    if x == f32::INFINITY {
        return f64::INFINITY;
    }

    let (normal, bias) = if x < f32::MIN_POSITIVE {
        (x * 16_777_216.0, 127 + 24)
    } else {
        (x, 127)
    };
    let bits = normal.to_bits();
    let mut exponent = (bits >> 23) as i32 - bias;
    let mut mantissa = f64::from(f32::from_bits((bits & 0x007f_ffff) | 0x3f80_0000));
    if mantissa > SQRT_2 {
        mantissa *= 0.5;
        exponent += 1;
    }
    let u = (mantissa - 1.0) / (mantissa + 1.0);
    f64::from(exponent) + (2.0 * LOG2_E) * (u * estrin7(u * u, LOG_POLY))
}

#[inline(always)]
fn exp_reconstruct<S: Simd>(s: S, r: S::F32s, k: S::F32s, k_bits: S::U32s) -> S::F32s {
    // Degree-four minimax of (exp(r) - 1 - r) / r² on |r| <= ln(2)/2 + 0.000011.
    // The constant and linear terms of exp(r) are kept exact.
    let r2 = s.mul(r, r);
    let p0 = s.add(s.splat_f32(0.5), s.mul(r, s.splat_f32(0.166_665_76)));
    let p1 = s.add(
        s.splat_f32(0.041_666_374),
        s.mul(r, s.splat_f32(0.008_363_177)),
    );
    let p1 = s.add(p1, s.mul(r2, s.splat_f32(0.001_394_111_7)));
    let tail = s.mul(r2, s.add(p0, s.mul(r2, p1)));
    let mantissa = s.add(s.splat_f32(1.0), s.add(r, tail));

    // Use 2^k directly for -126 <= k <= 127. Outside that range split k into two
    // halves so the first multiply is exact and the second can underflow or overflow.
    let normal = s.cmp_lt(s.abs(s.sub(k, s.splat_f32(0.5))), s.splat_f32(127.5));
    let biased = s.add_u32(k_bits, s.splat_u32(127));
    let split = s.add_u32(biased, s.splat_u32(127));
    let first = s.select_u32(normal, biased, s.shr_u32::<1>(split));
    let second = s.sub_u32(split, first);
    let scale = s.bits_to_f32(s.shl_u32::<23>(first));
    let last_scale = s.bits_to_f32(s.shl_u32::<23>(second));
    s.mul(s.mul(mantissa, scale), last_scale)
}

#[inline(always)]
fn exp_special<S: Simd>(s: S, x: S::F32s, value: S::F32s, low: S::F32s, high: S::F32s) -> S::F32s {
    let value = s.select(s.cmp_le(x, low), s.splat_f32(0.0), value);
    let value = s.select(s.cmp_ge(x, high), s.splat_f32(f32::INFINITY), value);
    s.select(s.cmp_eq(x, x), value, s.splat_f32(f32::NAN))
}

#[inline(always)]
fn log_reduce<S: Simd>(s: S, x: S::F32s) -> (S::F32s, S::F32s) {
    let subnormal = s.mask_and(
        s.cmp_gt(x, s.splat_f32(0.0)),
        s.cmp_lt(x, s.splat_f32(f32::MIN_POSITIVE)),
    );
    let normal = s.mul(
        x,
        s.select(subnormal, s.splat_f32(16_777_216.0), s.splat_f32(1.0)),
    );

    // Adding this bias carries into the exponent exactly when the significand is at
    // least sqrt(2) rounded to binary32. Rebiasing the fraction then halves those lanes.
    const MANTISSA_CUTOFF: u32 = 0x0035_04f3;
    let shifted = s.add_u32(
        s.f32_to_bits(normal),
        s.splat_u32(0x0080_0000 - MANTISSA_CUTOFF),
    );
    let biased = s.shr_u32::<23>(shifted);
    let fraction = s.bit_and_u32(shifted, s.splat_u32(0x007f_ffff));
    let mantissa = s.bits_to_f32(s.add_u32(fraction, s.splat_u32(0x3f00_0000 + MANTISSA_CUTOFF)));

    // The magic float has unit spacing, so its bit offset converts the exponent exactly.
    let offset = s.select_u32(
        subnormal,
        s.splat_u32(RNE_MAGIC_BITS - 127 - 24),
        s.splat_u32(RNE_MAGIC_BITS - 127),
    );
    let exponent = s.sub(
        s.bits_to_f32(s.add_u32(biased, offset)),
        s.splat_f32(RNE_MAGIC_F32),
    );
    (exponent, s.sub(mantissa, s.splat_f32(1.0)))
}

#[inline(always)]
fn log_tail<S: Simd>(s: S, r: S::F32s) -> S::F32s {
    // r = mantissa - 1 is exact by Sterbenz's lemma. Approximate (ln(1+r) - r) / r²
    // with a degree-eight minimax on [sqrt(0.5)-1, sqrt(2)-1], then restore the r² term.
    let r2 = s.mul(r, r);
    let r4 = s.mul(r2, r2);
    let p0 = s.add(
        s.splat_f32(-0.499_999_97),
        s.mul(r, s.splat_f32(0.333_333_13)),
    );
    let p1 = s.add(
        s.splat_f32(-0.250_007_5),
        s.mul(r, s.splat_f32(0.200_026_96)),
    );
    let p2 = s.add(
        s.splat_f32(-0.166_289_2),
        s.mul(r, s.splat_f32(0.141_734_54)),
    );
    let p3 = s.add(
        s.splat_f32(-0.130_725_52),
        s.mul(r, s.splat_f32(0.129_178_73)),
    );
    let lo = s.add(p0, s.mul(r2, p1));
    let hi = s.add(
        s.add(p2, s.mul(r2, p3)),
        s.mul(r4, s.splat_f32(-0.080_646_64)),
    );
    s.mul(r2, s.add(lo, s.mul(r4, hi)))
}

#[inline(always)]
fn log_special<S: Simd>(s: S, x: S::F32s, value: S::F32s) -> S::F32s {
    let zero = s.splat_f32(0.0);
    let infinity = s.splat_f32(f32::INFINITY);
    let value = s.select(s.cmp_eq(x, infinity), infinity, value);
    let value = s.select(s.cmp_eq(x, zero), s.splat_f32(f32::NEG_INFINITY), value);
    // At x == 1 the reduced exponent and remainder already give +0.0.
    s.select(s.cmp_ge(x, zero), value, s.splat_f32(f32::NAN))
}

/// Returns `2^x`, with gradual underflow, `+0.0` for `x <= -150`, and `+∞` for `x >= 128`.
///
/// A NaN input returns a canonical quiet NaN.
#[inline]
pub fn exp2(x: f32) -> f32 {
    exp2_simd(Scalar4Token, Scalar4Token.splat_f32(x)).0[0]
}

/// Applies [exp2] independently to each SIMD lane with identical bits.
#[inline(always)]
pub fn exp2_simd<S: Simd>(s: S, x: S::F32s) -> S::F32s {
    let low = s.splat_f32(-150.0);
    let high = s.splat_f32(128.0);
    let bounded = s.min(s.max(x, low), high);
    let (k, k_bits) = s.round_rne_magic(bounded);
    let r = s.mul(s.sub(bounded, k), s.splat_f32(core::f32::consts::LN_2));
    exp_special(s, x, exp_reconstruct(s, r, k, k_bits), low, high)
}

/// Returns `e^x`, with gradual underflow and a canonical quiet NaN on NaN input.
#[inline]
pub fn exp(x: f32) -> f32 {
    exp_simd(Scalar4Token, Scalar4Token.splat_f32(x)).0[0]
}

/// Applies [exp] independently to each SIMD lane with identical bits.
#[inline(always)]
pub fn exp_simd<S: Simd>(s: S, x: S::F32s) -> S::F32s {
    let low = s.splat_f32(EXP_ZERO);
    let high = s.splat_f32(EXP_INF);
    let bounded = s.min(s.max(x, low), high);
    let (k, k_bits) = s.round_rne_magic(s.mul(bounded, s.splat_f32(core::f32::consts::LOG2_E)));
    let r = s.sub(bounded, s.mul(k, s.splat_f32(LN2_HI)));
    let r = s.sub(r, s.mul(k, s.splat_f32(LN2_LO)));
    exp_special(s, x, exp_reconstruct(s, r, k, k_bits), low, high)
}

/// Returns the base-two logarithm of `x`, including for positive subnormal inputs.
///
/// Both zeros return `-∞`, `1.0` returns `+0.0`, and `+∞` returns `+∞`. Negative and NaN inputs
/// return a canonical quiet NaN.
#[inline]
pub fn log2(x: f32) -> f32 {
    log2_simd(Scalar4Token, Scalar4Token.splat_f32(x)).0[0]
}

/// Applies [log2] independently to each SIMD lane with identical bits.
#[inline(always)]
pub fn log2_simd<S: Simd>(s: S, x: S::F32s) -> S::F32s {
    let (exponent, r) = log_reduce(s, x);
    let log_mantissa = s.add(r, log_tail(s, r));
    let value = s.add(
        exponent,
        s.mul(log_mantissa, s.splat_f32(core::f32::consts::LOG2_E)),
    );
    log_special(s, x, value)
}

/// Returns the natural logarithm of `x` with the same domain and edge cases as [log2].
#[inline]
pub fn ln(x: f32) -> f32 {
    ln_simd(Scalar4Token, Scalar4Token.splat_f32(x)).0[0]
}

/// Applies [ln] independently to each SIMD lane with identical bits.
#[inline(always)]
pub fn ln_simd<S: Simd>(s: S, x: S::F32s) -> S::F32s {
    let (exponent, r) = log_reduce(s, x);
    let lo = s.add(s.mul(exponent, s.splat_f32(LN2_LO)), log_tail(s, r));
    let value = s.add(s.mul(exponent, s.splat_f32(LN2_HI)), s.add(r, lo));
    log_special(s, x, value)
}

/// Returns `x^y` with IEEE-754 `pow` special cases and binary64 range reduction.
///
/// A zero exponent or a base of one returns one, including with a NaN counterpart. Finite
/// negative nonzero bases require integer exponents. Odd integer exponents preserve the
/// negative sign of the base, even on underflow or overflow.
#[inline]
pub fn powf(x: f32, y: f32) -> f32 {
    if (f32::MIN_POSITIVE..f32::INFINITY).contains(&x) && abs_f32(y) < f32::INFINITY {
        return pow_normal_positive(x, y);
    }
    powf_slow(x, y)
}

#[inline(always)]
fn pow_normal_positive(x: f32, y: f32) -> f32 {
    // Carry into the exponent at the first binary32 significand *above*
    // sqrt(2), matching `powf_simd` bit-for-bit.
    const CUTOFF: u32 = 0x0035_04f4;
    let shifted = x.to_bits().wrapping_add(0x0080_0000 - CUTOFF);
    let biased = shifted >> 23;
    let fraction = shifted & 0x007f_ffff;
    let m = f32::from_bits(fraction.wrapping_add(0x3f00_0000 + CUTOFF));
    let e = (biased as i32 - 127) as f32;
    pow_reduced(m, e, y)
}

#[cold]
#[inline(never)]
fn powf_slow(x: f32, y: f32) -> f32 {
    if y == 0.0 || x == 1.0 {
        return 1.0;
    }
    if x.is_nan() || y.is_nan() {
        return f32::NAN;
    }

    let magnitude = abs_f32(x);
    if y.is_infinite() {
        if magnitude == 1.0 {
            return 1.0;
        }
        return if (magnitude > 1.0) == (y > 0.0) {
            f32::INFINITY
        } else {
            0.0
        };
    }

    let integer = trunc_f32(y) == y;
    let negative =
        x.is_sign_negative() && integer && abs_f32(y) < 16_777_216.0 && y as i32 & 1 != 0;
    let result = if magnitude == 0.0 || magnitude == f32::INFINITY {
        if (magnitude == 0.0) == (y < 0.0) {
            f32::INFINITY
        } else {
            0.0
        }
    } else if x < 0.0 && !integer {
        return f32::NAN;
    } else {
        exp2_wide(f64::from(y) * log2_wide(magnitude))
    };
    if negative { -result } else { result }
}

#[inline(always)]
fn pow_reduced(m: f32, exponent: f32, y: f32) -> f32 {
    let m = f64::from(m);
    let u = (m - 1.0) / (m + 1.0);
    let log = f64::from(exponent) + (2.0 * LOG2_E) * (u * estrin7(u * u, LOG_POLY));
    let z = f64::from(y) * log;
    // Saturation at these exact powers also handles gradual underflow. The
    // low bits of the biased RNE result supply the binary64 exponent directly.
    let z = if z < -150.0 { -150.0 } else { z };
    let z = if z > 128.0 { 128.0 } else { z };
    const BIAS: f64 = 6_755_399_441_055_744.0;
    let rounded = z + BIAS;
    let f = z - (rounded - BIAS);
    let scale = f64::from_bits(rounded.to_bits().wrapping_add(1023) << 52);
    ((1.0 + f * estrin7(f, EXP2_POLY)) * scale) as f32
}

#[inline(always)]
fn to_lanes<S: Simd>(s: S, v: S::F32s) -> [f32; crate::simd::MAX_SIMD_LANES] {
    let mut r = [0.0; crate::simd::MAX_SIMD_LANES];
    s.store_f32s(v, &mut r);
    r
}

/// Applies [powf] independently to each SIMD lane with identical bits, binary64 range reduction,
/// and IEEE-754 special cases. Dispatch the enclosing loop with [crate::simd::dispatch_simd].
#[inline(always)]
pub fn powf_simd<S: Simd>(s: S, x: S::F32s, y: S::F32s) -> S::F32s {
    let normal = s.mask_and(
        s.cmp_ge(x, s.splat_f32(f32::MIN_POSITIVE)),
        s.cmp_lt(x, s.splat_f32(f32::INFINITY)),
    );
    let valid = s.mask_and(normal, s.cmp_lt(s.abs(y), s.splat_f32(f32::INFINITY)));
    // Carry into the exponent at the first binary32 significand *above*
    // sqrt(2). The scalar comparison promotes its operand to binary64.
    const CUTOFF: u32 = 0x0035_04f4;
    let shifted = s.add_u32(s.f32_to_bits(x), s.splat_u32(0x0080_0000 - CUTOFF));
    let biased = s.shr_u32::<23>(shifted);
    let fraction = s.bit_and_u32(shifted, s.splat_u32(0x007f_ffff));
    let m = s.bits_to_f32(s.add_u32(fraction, s.splat_u32(0x3f00_0000 + CUTOFF)));
    let e = s.i32_to_f32(s.sub_u32(biased, s.splat_u32(127)));
    let (m, e, powers) = (to_lanes(s, m), to_lanes(s, e), to_lanes(s, y));
    // Simd has no f64 registers. Keep fixed-width arrays branch-free so LLVM
    // packs 4 lanes into two f64x2 vectors (SSE2/NEON/Wasm128) or 8 lanes into
    // two f64x4 vectors (AVX2) without evaluating unused padding lanes.
    let mut results = [0.0; crate::simd::MAX_SIMD_LANES];
    if S::LANES == 4 {
        let r4: [f32; 4] = core::array::from_fn(|i| pow_reduced(m[i], e[i], powers[i]));
        results[0] = r4[0];
        results[1] = r4[1];
        results[2] = r4[2];
        results[3] = r4[3];
    } else {
        results = core::array::from_fn(|i| pow_reduced(m[i], e[i], powers[i]));
    }
    let exceptions = s.bitmask(s.mask_not(valid));
    if exceptions != 0 {
        repair_powers(&mut results, to_lanes(s, x), powers, exceptions);
    }
    s.load_f32s(&results)
}

#[cold]
fn repair_powers(
    out: &mut [f32; crate::simd::MAX_SIMD_LANES],
    bases: [f32; crate::simd::MAX_SIMD_LANES],
    powers: [f32; crate::simd::MAX_SIMD_LANES],
    mut mask: u32,
) {
    // Only exceptional lanes need the full signed-zero, integer and NaN rules.
    while mask != 0 {
        let i = mask.trailing_zeros() as usize;
        out[i] = powf(bases[i], powers[i]);
        mask &= mask - 1;
    }
}
