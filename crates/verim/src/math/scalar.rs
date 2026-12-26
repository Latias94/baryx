//! Scalar deterministic IEEE-754 helpers and conservative `f64 -> f32` rounding.

/// Software subnormal flush threshold (`1e-20`), 18 orders of magnitude above `f32::MIN_POSITIVE`.
pub const SUBNORMAL_FLUSH_THRESHOLD: f32 = 1.0e-20;

/// Bitwise absolute value clearing the IEEE-754 sign bit (`abs_f32(-0.0) == +0.0`).
#[inline(always)]
pub const fn abs_f32(x: f32) -> f32 {
    f32::from_bits(x.to_bits() & 0x7FFF_FFFF)
}

/// Bitwise absolute value clearing the IEEE-754 sign bit (`abs_f64(-0.0) == +0.0`).
#[inline(always)]
pub const fn abs_f64(x: f64) -> f64 {
    f64::from_bits(x.to_bits() & 0x7FFF_FFFF_FFFF_FFFF)
}

/// Canonical deterministic `f64` minimum matching `(a < b) ? a : b`.
#[inline(always)]
pub fn min_f64(a: f64, b: f64) -> f64 {
    if a < b { a } else { b }
}

/// Canonical deterministic `f64` maximum matching `(a > b) ? a : b`.
#[inline(always)]
pub fn max_f64(a: f64, b: f64) -> f64 {
    if a > b { a } else { b }
}

/// Canonical deterministic `f64` clamp onto `[lo, hi]`.
#[inline(always)]
pub fn clamp_f64(x: f64, lo: f64, hi: f64) -> f64 {
    min_f64(max_f64(x, lo), hi)
}

/// Canonicalizes `-0.0` to `+0.0` while leaving every other finite value bit-identical.
#[inline(always)]
pub fn canonicalize_zero_f32(x: f32) -> f32 {
    x + 0.0
}

/// Canonicalizes `-0.0` to `+0.0` for `f64`.
#[inline(always)]
pub fn canonicalize_zero_f64(x: f64) -> f64 {
    x + 0.0
}

/// Flushes tiny magnitudes below [`SUBNORMAL_FLUSH_THRESHOLD`] to `+0.0` deterministically.
///
/// Prevents native x86/ARM subnormal microcode stalls while preserving `FTZ=0` parity with WASM.
/// The default `1e-20` threshold targets MKS physics coordinates; for micro-scale geometry,
/// normalized RL observation spaces, or astronomical coordinates, use
/// [`flush_subnormal_f32_eps`].
///
/// ```
/// use verim::flush_subnormal_f32;
///
/// assert_eq!(flush_subnormal_f32(-1.0e-30).to_bits(), 0.0_f32.to_bits());
/// assert_eq!(flush_subnormal_f32(1.5), 1.5);
/// ```
#[inline(always)]
pub fn flush_subnormal_f32(x: f32) -> f32 {
    flush_subnormal_f32_eps(x, SUBNORMAL_FLUSH_THRESHOLD)
}

/// Flushes binary32 magnitudes strictly below `threshold` (`|x| < threshold`) to `+0.0`.
///
/// Unlike [`flush_subnormal_f32`], which hardcodes the MKS physics threshold `1e-20`, this
/// explicit-threshold entry point supports micro-scale domains, normalized RL observation spaces,
/// and astronomical coordinates (for example `threshold = f32::MIN_POSITIVE` to flush only true
/// IEEE-754 subnormals). When `threshold <= 0.0` or `threshold.is_nan()`, `x` is returned
/// unchanged. `NaN` inputs are never flushed to zero.
///
/// ```
/// use verim::flush_subnormal_f32_eps;
///
/// assert_eq!(flush_subnormal_f32_eps(1.0e-25, 1.0e-30), 1.0e-25);
/// assert_eq!(flush_subnormal_f32_eps(-1.0e-35, 1.0e-30).to_bits(), 0.0_f32.to_bits());
/// ```
#[inline(always)]
pub fn flush_subnormal_f32_eps(x: f32, threshold: f32) -> f32 {
    if abs_f32(x) < threshold { 0.0 } else { x }
}

/// Flushes binary64 magnitudes strictly below `threshold` (`|x| < threshold`) to `+0.0`.
///
/// Serves micro-scale, normalized RL observation, and astronomical coordinate domains where a
/// fixed MKS threshold (`1e-20`) is inappropriate. When `threshold <= 0.0` or
/// `threshold.is_nan()`, `x` is returned unchanged. `NaN` inputs are never flushed to zero.
///
/// ```
/// use verim::flush_subnormal_f64_eps;
///
/// assert_eq!(flush_subnormal_f64_eps(1.0e-25, 1.0e-30), 1.0e-25);
/// assert_eq!(flush_subnormal_f64_eps(-1.0e-35, 1.0e-30).to_bits(), 0.0_f64.to_bits());
/// ```
#[inline(always)]
pub fn flush_subnormal_f64_eps(x: f64, threshold: f64) -> f64 {
    if abs_f64(x) < threshold { 0.0 } else { x }
}

/// Canonical deterministic minimum matching SSE2 `_mm_min_ps(a, b)` semantics (`a < b ? a : b`).
#[inline(always)]
pub fn min_f32(a: f32, b: f32) -> f32 {
    if a < b { a } else { b }
}

/// Canonical deterministic maximum matching SSE2 `_mm_max_ps(a, b)` semantics (`a > b ? a : b`).
#[inline(always)]
pub fn max_f32(a: f32, b: f32) -> f32 {
    if a > b { a } else { b }
}

/// Canonical clamp-to-non-negative returning `+0.0` for both `+0.0` and `-0.0`.
#[inline(always)]
pub fn max_zero_f32(a: f32) -> f32 {
    if a > 0.0 { a } else { 0.0 }
}

/// Canonical deterministic clamp onto `[lo, hi]`.
#[inline(always)]
pub fn clamp_f32(x: f32, lo: f32, hi: f32) -> f32 {
    min_f32(max_f32(x, lo), hi)
}

/// IEEE-754 exact `f32` square root usable in `#![no_std]` without OS `libm` (ADR-0014).
///
/// Preserves both zero signs and positive infinity. Negative inputs and NaNs return a canonical
/// quiet NaN.
#[inline(always)]
pub fn sqrt_f32(x: f32) -> f32 {
    crate::simd::sqrt_f32_fast(x)
}

/// Internal IEEE-754 exact `f32` square root for values already proved `>= 0.0` (never negative
/// non-zero or `NaN`), avoiding redundant sign checks and XMM↔GPR NaN-masking on hot paths.
#[inline(always)]
pub(crate) fn sqrt_f32_nonneg(x: f32) -> f32 {
    crate::simd::sqrt_f32_nonneg(x)
}

/// Correctly rounded IEEE-754 binary64 square root using an integer significand.
///
/// Preserves both zero signs and positive infinity. Negative inputs and NaNs return a canonical
/// quiet NaN. The integer implementation always rounds to nearest, ties to even.
pub fn sqrt_f64(x: f64) -> f64 {
    const HIDDEN_BIT: u64 = 1 << 52;
    const FRACTION_MASK: u64 = HIDDEN_BIT - 1;

    let bits = x.to_bits();
    let magnitude = bits & (u64::MAX >> 1);
    if magnitude == 0 || bits == f64::INFINITY.to_bits() {
        return x;
    }
    if bits != magnitude || magnitude > f64::INFINITY.to_bits() {
        return f64::NAN;
    }

    let fraction = bits & FRACTION_MASK;
    let exponent = (bits >> 52) as i32;
    let (mut significand, mut exponent) = if exponent == 0 {
        let shift = fraction.leading_zeros() - 11;
        (fraction << shift, -1022 - shift as i32)
    } else {
        (fraction | HIDDEN_BIT, exponent - 1023)
    };
    // Make the exponent even and compute the root in units of the output significand.
    significand <<= exponent & 1;
    exponent &= !1;
    let radicand = u128::from(significand) << 52;
    let root = radicand.isqrt();
    // (root + 0.5)^2 = root^2 + root + 0.25, so the integer radicand cannot tie.
    let rounded = root as u64 + u64::from(radicand - root * root > root);
    let biased_exponent = (exponent / 2 + 1023) as u64;
    f64::from_bits((biased_exponent << 52) + (rounded - HIDDEN_BIT))
}

/// Linear interpolation or extrapolation computed as `a + (b - a) * t`.
///
/// At `t == 0.0` or `t == 1.0`, returns `a` or `b` bit-for-bit, respectively.
#[inline]
pub fn lerp_f32(a: f32, b: f32, t: f32) -> f32 {
    if t == 0.0 {
        a
    } else if t == 1.0 {
        b
    } else {
        a + (b - a) * t
    }
}

/// Binary64 interpolation or extrapolation computed as `a + (b - a) * t`.
///
/// At `t == 0.0` or `t == 1.0`, returns `a` or `b` bit-for-bit, respectively.
#[inline]
pub fn lerp_f64(a: f64, b: f64, t: f64) -> f64 {
    if t == 0.0 {
        a
    } else if t == 1.0 {
        b
    } else {
        a + (b - a) * t
    }
}

/// Rounds toward negative infinity, preserving signed zero and non-finite bit patterns.
#[inline]
pub const fn floor_f32(x: f32) -> f32 {
    round_integral(x, Rounding::Down)
}

/// Rounds toward positive infinity, preserving the input sign of zero and non-finite bits.
#[inline]
pub const fn ceil_f32(x: f32) -> f32 {
    round_integral(x, Rounding::Up)
}

/// Rounds toward zero, preserving the input sign of zero and non-finite bits.
#[inline]
pub const fn trunc_f32(x: f32) -> f32 {
    round_integral(x, Rounding::TowardZero)
}

/// Rounds to the nearest integer with ties to even, preserving signed zero and non-finite bits.
#[inline]
pub const fn round_rne_f32(x: f32) -> f32 {
    round_integral(x, Rounding::NearestEven)
}

#[derive(Copy, Clone)]
enum Rounding {
    Down,
    Up,
    TowardZero,
    NearestEven,
}

#[inline]
const fn round_integral(x: f32, rounding: Rounding) -> f32 {
    const HIDDEN_BIT: u32 = 1 << 23;
    let bits = x.to_bits();
    let sign = bits & (1 << 31);
    let magnitude = bits ^ sign;
    let exponent = (magnitude >> 23) as i32 - 127;
    if exponent >= 23 || magnitude == 0 {
        return x;
    }

    let away_from_zero = match rounding {
        Rounding::Down => sign != 0,
        Rounding::Up => sign == 0,
        _ => false,
    };
    if exponent < 0 {
        let round_up = away_from_zero
            || (matches!(rounding, Rounding::NearestEven) && magnitude > 0.5_f32.to_bits());
        let rounded = if round_up { 1.0_f32.to_bits() } else { 0 };
        return f32::from_bits(sign | rounded);
    }

    let step = HIDDEN_BIT >> exponent;
    let fraction = magnitude & (step - 1);
    let truncated = bits ^ fraction;
    if fraction == 0 {
        return x;
    }
    let half = step >> 1;
    let odd = (magnitude | HIDDEN_BIT) & step != 0;
    let nearest_up = fraction > half || (fraction == half && odd);
    if away_from_zero || (matches!(rounding, Rounding::NearestEven) && nearest_up) {
        f32::from_bits(truncated + step)
    } else {
        f32::from_bits(truncated)
    }
}

/// Returns the least `f32` strictly greater than `x` (IEEE-754 `nextUp`, MSRV 1.85 compatible).
#[inline(always)]
pub const fn next_up_f32(x: f32) -> f32 {
    const TINY_BITS: u32 = 0x1;
    const CLEAR_SIGN_MASK: u32 = 0x7fff_ffff;
    let bits = x.to_bits();
    if x.is_nan() || bits == f32::INFINITY.to_bits() {
        return x;
    }
    let abs = bits & CLEAR_SIGN_MASK;
    let next_bits = if abs == 0 {
        TINY_BITS
    } else if bits == abs {
        bits + 1
    } else {
        bits - 1
    };
    f32::from_bits(next_bits)
}

/// Returns the greatest `f32` strictly less than `x` (IEEE-754 `nextDown`, MSRV 1.85 compatible).
#[inline(always)]
pub const fn next_down_f32(x: f32) -> f32 {
    const NEG_TINY_BITS: u32 = 0x8000_0001;
    const CLEAR_SIGN_MASK: u32 = 0x7fff_ffff;
    let bits = x.to_bits();
    if x.is_nan() || bits == f32::NEG_INFINITY.to_bits() {
        return x;
    }
    let abs = bits & CLEAR_SIGN_MASK;
    let next_bits = if abs == 0 {
        NEG_TINY_BITS
    } else if bits == abs {
        bits - 1
    } else {
        bits + 1
    };
    f32::from_bits(next_bits)
}

/// Rounds `x: f64` down (`-∞`) to the greatest `f32` value `<= x` for conservative AABB mins.
#[inline(always)]
pub fn narrow_down_f32(x: f64) -> f32 {
    let f = x as f32;
    if (f as f64) > x { next_down_f32(f) } else { f }
}

/// Rounds `x: f64` up (`+∞`) to the smallest `f32` value `>= x` for conservative AABB maxs.
#[inline(always)]
pub fn narrow_up_f32(x: f64) -> f32 {
    let f = x as f32;
    if (f as f64) < x { next_up_f32(f) } else { f }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn abs_and_zero_canonicalization_match_contract() {
        assert_eq!(abs_f32(-0.0).to_bits(), 0.0_f32.to_bits());
        assert_eq!(canonicalize_zero_f32(-0.0).to_bits(), 0.0_f32.to_bits());
        assert_eq!(max_zero_f32(-0.0).to_bits(), 0.0_f32.to_bits());
        assert_eq!(flush_subnormal_f32(-1.0e-39).to_bits(), 0.0_f32.to_bits());
        assert_eq!(flush_subnormal_f32(1.0e-19), 1.0e-19);
    }

    #[test]
    fn min_max_match_sse_operand_order() {
        assert_eq!(min_f32(-0.0, 0.0).to_bits(), 0.0_f32.to_bits());
        assert_eq!(min_f32(0.0, -0.0).to_bits(), (-0.0_f32).to_bits());
        assert_eq!(min_f32(f32::NAN, 2.0), 2.0);
        assert_eq!(max_f32(f32::NAN, 2.0), 2.0);
    }

    #[test]
    fn conservative_f64_narrowing_encloses_exact_value() {
        for &x in &[
            1_000_000.123_456_7_f64,
            -1_000_000.123_456_7_f64,
            0.1_f64,
            -0.1_f64,
            1.0e7 + 0.25,
        ] {
            let lo = narrow_down_f32(x);
            let hi = narrow_up_f32(x);
            assert!((lo as f64) <= x, "narrow_down({x}) = {lo} > {x}");
            assert!((hi as f64) >= x, "narrow_up({x}) = {hi} < {x}");
        }
    }
}
