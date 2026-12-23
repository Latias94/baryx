//! Scalar deterministic IEEE-754 helpers and conservative `f64 -> f32` rounding (ADR-0001, ADR-0002).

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
///
/// ```
/// use baryx_foundation::math::flush_subnormal_f32;
///
/// assert_eq!(flush_subnormal_f32(-1.0e-30).to_bits(), 0.0_f32.to_bits());
/// assert_eq!(flush_subnormal_f32(1.5), 1.5);
/// ```
#[inline(always)]
pub fn flush_subnormal_f32(x: f32) -> f32 {
    if abs_f32(x) < SUBNORMAL_FLUSH_THRESHOLD {
        0.0
    } else {
        x
    }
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
#[inline(always)]
pub fn sqrt_f32(x: f32) -> f32 {
    crate::simd::sqrt_f32_fast(x)
}

/// Rounds `x: f64` down (`-∞`) to the greatest `f32` value `<= x` for conservative AABB mins.
#[inline(always)]
pub fn narrow_down_f32(x: f64) -> f32 {
    let f = x as f32;
    if (f as f64) > x { f.next_down() } else { f }
}

/// Rounds `x: f64` up (`+∞`) to the smallest `f32` value `>= x` for conservative AABB maxs.
#[inline(always)]
pub fn narrow_up_f32(x: f64) -> f32 {
    let f = x as f32;
    if (f as f64) < x { f.next_up() } else { f }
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
