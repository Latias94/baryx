//! Deterministic integer quantization for network snapshots and interpolation.
//!
//! The smallest-three formats store the largest-magnitude component index in bits `0..2`, using
//! the first component on ties. The remaining components follow in XYZW order as signed two's
//! complement fields. The encoder flips the quaternion when needed so the omitted component
//! is nonnegative. Use [u32::to_le_bytes] or [u64::to_le_bytes] for little-endian wire bytes.

use core::f64::consts::{FRAC_1_SQRT_2, SQRT_2};

use crate::math::{Quat, Vec3, abs_f64, clamp_f32, lerp_f64, round_rne_f32};

/// Packs a quaternion into a two-bit index and three ten-bit components.
///
/// Each retained value is rounded to the nearest grid point, ties to even, with codes
/// `-511..=511` spanning `[-1/√2, 1/√2]`. Finite nonzero inputs are normalized before packing.
/// Zero and non-finite inputs encode [Quat::IDENTITY].
#[inline]
pub fn pack_quat_smallest_three_u32(q: Quat) -> u32 {
    pack_quat::<10>(q) as u32
}

/// Unpacks a quaternion written by [pack_quat_smallest_three_u32].
///
/// The unused negative code `-512` clamps to `-511`. If the retained components alone have
/// squared length greater than one, they are normalized with the omitted component set to zero.
#[inline]
pub fn unpack_quat_smallest_three_u32(bits: u32) -> Quat {
    unpack_quat::<10>(u64::from(bits))
}

/// Packs a quaternion into a two-bit index and three twenty-bit components.
///
/// Uses the same layout and fallback as [pack_quat_smallest_three_u32], with codes
/// `-524287..=524287` and two zero bits at the most significant end of the word.
#[inline]
pub fn pack_quat_smallest_three_u64(q: Quat) -> u64 {
    pack_quat::<20>(q)
}

/// Unpacks a quaternion written by [pack_quat_smallest_three_u64].
///
/// The top two bits are ignored and `-524288` clamps to `-524287`. Out-of-range tuples
/// use the same normalization as [unpack_quat_smallest_three_u32].
#[inline]
pub fn unpack_quat_smallest_three_u64(bits: u64) -> Quat {
    unpack_quat::<20>(bits)
}

// Both paths round once to binary64. Inputs here are finite and nonnegative.
#[inline(always)]
fn quat_sqrt(value: f64) -> f64 {
    #[cfg(feature = "std")]
    {
        value.sqrt()
    }
    #[cfg(not(feature = "std"))]
    {
        crate::math::sqrt_f64(value)
    }
}

#[inline(always)]
fn pack_quat<const BITS: u32>(q: Quat) -> u64 {
    let x = f64::from(q.x);
    let y = f64::from(q.y);
    let z = f64::from(q.z);
    let w = f64::from(q.w);
    let length_squared = ((x * x + y * y) + z * z) + w * w;
    if !(length_squared > 0.0 && length_squared.is_finite()) {
        return 3; // Identity, omitting W.
    }
    // Unsigned magnitudes retain the first maximum even for subnormals.
    let bx = q.x.to_bits();
    let by = q.y.to_bits();
    let bz = q.z.to_bits();
    let bw = q.w.to_bits();
    let ax = bx & 0x7fff_ffff;
    let ay = by & 0x7fff_ffff;
    let az = bz & 0x7fff_ffff;
    let aw = bw & 0x7fff_ffff;
    let xy = usize::from(ax < ay);
    let zw = 2 + usize::from(az < aw);
    let use_zw = ax.max(ay) < az.max(aw);
    let largest = if use_zw { zw } else { xy };
    let xy_bits = if ax < ay { by } else { bx };
    let zw_bits = if az < aw { bw } else { bz };
    let omitted_bits = if use_zw { zw_bits } else { xy_bits };
    let a = if largest == 0 { y } else { x };
    let b = if largest <= 1 { z } else { y };
    let c = if largest <= 2 { w } else { z };
    let max_code = (1_u32 << (BITS - 1)) - 1;
    let scale = (f64::from(max_code) * SQRT_2) / quat_sqrt(length_squared);
    let sign = u64::from(omitted_bits & 0x8000_0000) << 32;
    let scale = f64::from_bits(scale.to_bits() | sign);
    let encode = |v: f64| {
        // Retained magnitudes are bounded by length / sqrt(2). At this bias
        // one ULP is one code, so the low bits give the signed RNE field directly.
        const BIAS: f64 = 6_755_399_441_055_744.0;
        (BIAS + v * scale).to_bits() & ((1_u64 << BITS) - 1)
    };
    largest as u64 | (encode(a) << 2) | (encode(b) << (2 + BITS)) | (encode(c) << (2 + 2 * BITS))
}

#[inline]
fn round_signed_code(value: f64) -> i32 {
    let code = round_rne_f32(value as f32) as i32;
    // Narrowing can land on a half-integer even when the binary64 value is on one side.
    // Correct the code if the tie-break picked the farther integer.
    let error = f64::from(code) - value;
    code + i32::from(error < -0.5) - i32::from(error > 0.5)
}

#[inline(always)]
fn unpack_quat<const BITS: u32>(bits: u64) -> Quat {
    let largest = bits & 3;
    let max_code = (1_i32 << (BITS - 1)) - 1;
    let step = FRAC_1_SQRT_2 / f64::from(max_code);
    let decode = |shift: u32| {
        let field = (bits >> shift) as i32;
        let code = (field << (32 - BITS)) >> (32 - BITS);
        f64::from(code.max(-max_code)) * step
    };
    let (a, b, c) = (decode(2), decode(2 + BITS), decode(2 + 2 * BITS));
    let sum = (a * a + b * b) + c * c;
    let [a, b, c, omitted] = if sum <= 1.0 {
        [a, b, c, quat_sqrt(1.0 - sum)]
    } else {
        let scale = 1.0 / quat_sqrt(sum);
        [a * scale, b * scale, c * scale, 0.0]
    }
    .map(|v| v as f32);
    let x = if largest == 0 { omitted } else { a };
    let y = if largest == 1 {
        omitted
    } else if largest == 0 {
        a
    } else {
        b
    };
    let z = if largest == 2 {
        omitted
    } else if largest == 3 {
        c
    } else {
        b
    };
    let w = if largest == 3 { omitted } else { c };
    Quat::from_xyzw(x, y, z, w)
}

/// Maps a value in `[min, max]` onto `0..=65535` using round-to-nearest-even.
///
/// Out-of-range values saturate. NaN or invalid bounds yield zero.
pub fn quantize_u16(value: f32, min: f32, max: f32) -> u16 {
    quantize_u32(value, min, max, 16) as u16
}

/// Maps a `u16` grid point back into `[min, max]`. Invalid bounds yield `+0.0`.
pub fn dequantize_u16(q: u16, min: f32, max: f32) -> f32 {
    dequantize_u32(u32::from(q), min, max, 16)
}

/// Maps a value onto a uniform unsigned grid using round-to-nearest-even.
///
/// `bits` is clamped to `1..=24`. `min` and `max` must be finite with `min < max`.
/// Out-of-range values, including infinities, saturate to the nearest endpoint. NaN or invalid
/// bounds yield zero. The grid contains both endpoints.
pub fn quantize_u32(value: f32, min: f32, max: f32, bits: u32) -> u32 {
    if !valid_range(min, max) || value.is_nan() || value <= min {
        return 0;
    }
    let last = max_grid_code(bits);
    if value >= max {
        return last;
    }

    let [value, min, max] = [value, min, max].map(f64::from);
    let grid_max = f64::from(last);
    let scaled = ((value - min) / (max - min)) * grid_max;
    let whole = scaled as u32;
    let midpoint = f64::from(whole) + 0.5;
    let error_bound = 4.0 * f64::EPSILON * grid_max;
    if abs_f64(scaled - midpoint) > error_bound {
        return whole + u32::from(scaled > midpoint);
    }

    whole + u32::from(round_up_at_midpoint(value, min, max, grid_max, whole))
}

/// Compares the scaled value to the exact weighted sum of the endpoints. All three products
/// need at most 49 significand bits, so only the addition can round. If it rounds to the scaled
/// value, recover the error with TwoSum to distinguish a true tie from a nearby value.
#[cold]
fn round_up_at_midpoint(value: f64, min: f64, max: f64, grid_max: f64, whole: u32) -> bool {
    let midpoint = f64::from(whole) + 0.5;
    let lower = (grid_max - midpoint) * min;
    let upper = midpoint * max;
    let sum = lower + upper;
    let point = grid_max * value;
    if point != sum {
        return point > sum;
    }

    let upper_rounded = sum - lower;
    let error = (lower - (sum - upper_rounded)) + (upper - upper_rounded);
    error < 0.0 || (error == 0.0 && whole & 1 != 0)
}

/// Maps a uniform unsigned grid point back into `[min, max]`.
///
/// `bits` is clamped to `1..=24` and oversized codes saturate to `max`. With valid bounds,
/// the endpoints are returned bit-for-bit. Invalid bounds yield `+0.0`.
pub fn dequantize_u32(q: u32, min: f32, max: f32, bits: u32) -> f32 {
    if !valid_range(min, max) {
        return 0.0;
    }
    let last = max_grid_code(bits);
    if q == 0 {
        return min;
    }
    if q >= last {
        return max;
    }
    let fraction = f64::from(q) / f64::from(last);
    lerp_f64(f64::from(min), f64::from(max), fraction) as f32
}

#[inline]
fn max_grid_code(bits: u32) -> u32 {
    (1 << bits.clamp(1, 24)) - 1
}

#[inline]
fn valid_range(min: f32, max: f32) -> bool {
    min.is_finite() && max.is_finite() && min < max
}

/// Quantizes `[-1, 1]` symmetrically to `-32767..=32767` with ties to even.
///
/// Out-of-range values saturate. NaN yields zero.
pub fn quantize_unit_i16(value: f32) -> i16 {
    if value.is_nan() {
        return 0;
    }
    round_signed_code(f64::from(clamp_f32(value, -1.0, 1.0)) * 32_767.0) as i16
}

/// Decodes a symmetric unit value, treating `i16::MIN` as another encoding of `-1.0`.
pub fn dequantize_unit_i16(q: i16) -> f32 {
    f32::from(q.max(-32_767)) / 32_767.0
}

/// Quantizes each component of `v` into an independent `u16` grid, in XYZ order.
pub fn pack_vec3_u16(v: Vec3, min: Vec3, max: Vec3) -> [u16; 3] {
    [
        quantize_u16(v.x, min.x, max.x),
        quantize_u16(v.y, min.y, max.y),
        quantize_u16(v.z, min.z, max.z),
    ]
}

/// Reconstructs each component of a packed XYZ vector from its `u16` grid.
pub fn unpack_vec3_u16(q: [u16; 3], min: Vec3, max: Vec3) -> Vec3 {
    Vec3::new(
        dequantize_u16(q[0], min.x, max.x),
        dequantize_u16(q[1], min.y, max.y),
        dequantize_u16(q[2], min.z, max.z),
    )
}

/// Maps a binary64 coordinate onto an unbounded signed dyadic lattice `q * 2^-frac_bits`
/// using round-to-nearest-even.
///
/// `frac_bits` is clamped to `0..=52`. Each unit cell `[k, k + 1)` contains exactly
/// `2^frac_bits` half-open lattice points (`cell = q >> frac_bits`,
/// `local = q & ((1 << frac_bits) - 1)`), avoiding closed-interval seam duplication across
/// large-world cell boundaries. Values outside the representable `i64` range (including
/// infinities) saturate to `i64::MIN` / `i64::MAX`. NaN yields zero.
#[inline]
pub fn quantize_dyadic_i64(value: f64, frac_bits: u32) -> i64 {
    if value.is_nan() {
        return 0;
    }
    const BIAS: f64 = 4_503_599_627_370_496.0; // 2^52
    const LIMIT: f64 = 9_223_372_036_854_775_808.0; // 2^63
    let fb = frac_bits.min(52);
    let scale = f64::from_bits(u64::from(1023 + fb) << 52);
    let scaled = value * scale;
    if scaled >= LIMIT {
        return i64::MAX;
    }
    if scaled <= -LIMIT {
        return i64::MIN;
    }
    if abs_f64(scaled) >= BIAS {
        return scaled as i64;
    }
    let rounded = if scaled >= 0.0 {
        (scaled + BIAS) - BIAS
    } else {
        (scaled - BIAS) + BIAS
    };
    rounded as i64
}

/// Reconstructs a binary64 coordinate from a dyadic lattice code `q * 2^-frac_bits`.
///
/// `frac_bits` is clamped to `0..=52`. Round-trips bit-identically with
/// [quantize_dyadic_i64] for every code `|q| <= 2^53`.
#[inline]
pub fn dequantize_dyadic_i64(q: i64, frac_bits: u32) -> f64 {
    let fb = frac_bits.min(52);
    let inv_scale = f64::from_bits(u64::from(1023 - fb) << 52);
    (q as f64) * inv_scale
}
