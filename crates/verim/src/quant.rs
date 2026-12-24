//! Deterministic integer quantization for network snapshots and interpolation.
//!
//! The smallest-three formats store the largest-magnitude component index in bits `0..2`, using
//! the first component on ties. The remaining components follow in XYZW order as signed two's
//! complement fields. The encoder flips the quaternion when needed so the omitted component
//! is nonnegative. Use [u32::to_le_bytes] or [u64::to_le_bytes] for little-endian wire bytes.

use core::f64::consts::{FRAC_1_SQRT_2, SQRT_2};

use crate::math::{Quat, Vec3, abs_f64, clamp_f32, lerp_f64, round_rne_f32, sqrt_f64};

/// Packs a quaternion into a two-bit index and three ten-bit components.
///
/// Each retained value is rounded to the nearest grid point, ties to even, with codes
/// `-511..=511` spanning `[-1/√2, 1/√2]`. Finite nonzero inputs are normalized before packing.
/// Zero and non-finite inputs encode [Quat::IDENTITY].
pub fn pack_quat_smallest_three_u32(q: Quat) -> u32 {
    pack_quat::<10>(q) as u32
}

/// Unpacks a quaternion written by [pack_quat_smallest_three_u32].
///
/// The unused negative code `-512` clamps to `-511`. If the retained components alone have
/// squared length greater than one, they are normalized with the omitted component set to zero.
pub fn unpack_quat_smallest_three_u32(bits: u32) -> Quat {
    unpack_quat::<10>(u64::from(bits))
}

/// Packs a quaternion into a two-bit index and three twenty-bit components.
///
/// Uses the same layout and fallback as [pack_quat_smallest_three_u32], with codes
/// `-524287..=524287` and two zero bits at the most significant end of the word.
pub fn pack_quat_smallest_three_u64(q: Quat) -> u64 {
    pack_quat::<20>(q)
}

/// Unpacks a quaternion written by [pack_quat_smallest_three_u64].
///
/// The top two bits are ignored and `-524288` clamps to `-524287`. Out-of-range tuples
/// use the same normalization as [unpack_quat_smallest_three_u32].
pub fn unpack_quat_smallest_three_u64(bits: u64) -> Quat {
    unpack_quat::<20>(bits)
}

fn pack_quat<const BITS: u32>(q: Quat) -> u64 {
    const IDENTITY_CODE: u64 = 3; // Omit W and store zero in the other fields.
    if !q.is_finite() {
        return IDENTITY_CODE;
    }
    let components = [q.x, q.y, q.z, q.w].map(f64::from);
    let mut largest = 0;
    for (i, value) in components.iter().enumerate().skip(1) {
        if abs_f64(*value) > abs_f64(components[largest]) {
            largest = i;
        }
    }
    let length_squared = components.into_iter().map(|v| v * v).sum::<f64>();
    if length_squared == 0.0 {
        return IDENTITY_CODE;
    }

    let max_code = (1_i32 << (BITS - 1)) - 1;
    let mask = (1_u64 << BITS) - 1;
    let scale = (f64::from(max_code) * SQRT_2) / sqrt_f64(length_squared);
    let signed_scale = if components[largest] < 0.0 {
        -scale
    } else {
        scale
    };
    let mut result = largest as u64;
    let mut shift = 2;
    for (i, value) in components.into_iter().enumerate() {
        if i != largest {
            let code = round_signed_code(value * signed_scale).clamp(-max_code, max_code);
            result |= ((code as u64) & mask) << shift;
            shift += BITS;
        }
    }
    result
}

#[inline]
fn round_signed_code(value: f64) -> i32 {
    let code = round_rne_f32(value as f32) as i32;
    // Narrowing can land on a half-integer even when the binary64 value is on one side.
    // Correct the code if the tie-break picked the farther integer.
    let error = f64::from(code) - value;
    code + i32::from(error < -0.5) - i32::from(error > 0.5)
}

fn unpack_quat<const BITS: u32>(bits: u64) -> Quat {
    let largest = (bits & 3) as usize;
    let max_code = (1_i32 << (BITS - 1)) - 1;
    let step = FRAC_1_SQRT_2 / f64::from(max_code);
    let mask = (1_u64 << BITS) - 1;
    let mut components = [0.0; 4];
    let mut sum = 0.0;
    let mut shift = 2;
    for (i, value) in components.iter_mut().enumerate() {
        if i != largest {
            let field = ((bits >> shift) & mask) as i32;
            let code = (field << (32 - BITS)) >> (32 - BITS);
            *value = f64::from(code.max(-max_code)) * step;
            sum += *value * *value;
            shift += BITS;
        }
    }
    if sum <= 1.0 {
        components[largest] = sqrt_f64(1.0 - sum);
    } else {
        let inverse_length = 1.0 / sqrt_f64(sum);
        components = components.map(|v| v * inverse_length);
    }
    let [x, y, z, w] = components.map(|v| v as f32);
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
