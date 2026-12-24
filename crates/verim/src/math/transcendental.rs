//! Binary32 exponentials, logarithms, and powers evaluated with binary64 intermediates.

use core::f64::consts::{LN_2, LOG2_E, SQRT_2};

use super::scalar::{abs_f32, trunc_f32};
use crate::simd::{MAX_SIMD_LANES, Simd};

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

#[inline]
fn horner(x: f64, [leading, rest @ ..]: [f64; 7]) -> f64 {
    rest.into_iter().fold(leading, |sum, coeff| sum * x + coeff)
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
    let mantissa = 1.0 + fraction * horner(fraction, EXP2_POLY);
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
    f64::from(exponent) + (2.0 * LOG2_E) * (u * horner(u * u, LOG_POLY))
}

// Simd carries binary32 lanes. Each lane uses the same binary64 kernel to retain accuracy
// near one, at the underflow boundary, and after multiplying a logarithm by a large exponent.
#[inline(always)]
fn map_lanes<S: Simd>(s: S, x: S::F32s, f: impl Fn(f32) -> f32) -> S::F32s {
    let mut lanes = [0.0; MAX_SIMD_LANES];
    s.store_f32s(x, &mut lanes);
    for lane in &mut lanes[..S::LANES] {
        *lane = f(*lane);
    }
    s.load_f32s(&lanes)
}

/// Returns `2^x`, with gradual underflow, `+0.0` for `x <= -150`, and `+∞` for `x >= 128`.
///
/// A NaN input returns a canonical quiet NaN.
#[inline]
pub fn exp2(x: f32) -> f32 {
    exp2_wide(f64::from(x))
}

/// Applies [exp2] independently to each SIMD lane with identical bits.
#[inline]
pub fn exp2_simd<S: Simd>(s: S, x: S::F32s) -> S::F32s {
    map_lanes(s, x, exp2)
}

/// Returns `e^x`, with gradual underflow and a canonical quiet NaN on NaN input.
#[inline]
pub fn exp(x: f32) -> f32 {
    exp2_wide(f64::from(x) * LOG2_E)
}

/// Applies [exp] independently to each SIMD lane with identical bits.
#[inline]
pub fn exp_simd<S: Simd>(s: S, x: S::F32s) -> S::F32s {
    map_lanes(s, x, exp)
}

/// Returns the base-two logarithm of `x`, including for positive subnormal inputs.
///
/// Both zeros return `-∞`, `1.0` returns `+0.0`, and `+∞` returns `+∞`. Negative and NaN inputs
/// return a canonical quiet NaN.
#[inline]
pub fn log2(x: f32) -> f32 {
    if x < 0.0 || x.is_nan() {
        return f32::NAN;
    }
    log2_wide(x) as f32
}

/// Applies [log2] independently to each SIMD lane with identical bits.
#[inline]
pub fn log2_simd<S: Simd>(s: S, x: S::F32s) -> S::F32s {
    map_lanes(s, x, log2)
}

/// Returns the natural logarithm of `x` with the same domain and edge cases as [log2].
#[inline]
pub fn ln(x: f32) -> f32 {
    if x < 0.0 || x.is_nan() {
        return f32::NAN;
    }
    (log2_wide(x) * LN_2) as f32
}

/// Applies [ln] independently to each SIMD lane with identical bits.
#[inline]
pub fn ln_simd<S: Simd>(s: S, x: S::F32s) -> S::F32s {
    map_lanes(s, x, ln)
}

/// Returns `x^y` with IEEE-754 `pow` special cases and binary64 range reduction.
///
/// A zero exponent or a base of one returns one, including with a NaN counterpart. Finite
/// negative nonzero bases require integer exponents. Odd integer exponents preserve the
/// negative sign of the base, even on underflow or overflow.
pub fn powf(x: f32, y: f32) -> f32 {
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
