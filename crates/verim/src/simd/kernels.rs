//! Fixed-width matrix kernels and lane-wise powers.

use crate::math::{Mat4, Vec4};
use crate::simd::{Simd, Simd4};

// Use the existing four-lane tokens, including on AVX2 hosts. Their loads allow
// unaligned storage; Vec4 only guarantees f32 alignment.
#[cfg(all(target_arch = "aarch64", target_feature = "neon", not(miri)))]
pub(crate) use crate::simd::NeonToken as Native4;
#[cfg(not(any(
    all(target_arch = "x86_64", target_feature = "sse2", not(miri)),
    all(target_arch = "aarch64", target_feature = "neon", not(miri)),
    all(target_arch = "wasm32", target_feature = "simd128", not(miri)),
)))]
pub(crate) use crate::simd::Scalar4Token as Native4;
#[cfg(all(target_arch = "x86_64", target_feature = "sse2", not(miri)))]
pub(crate) use crate::simd::Sse2Token as Native4;
#[cfg(all(target_arch = "wasm32", target_feature = "simd128", not(miri)))]
pub(crate) use crate::simd::Wasm128Token as Native4;

#[inline(always)]
fn column<S: Simd4>(s: S, v: S::F32s) -> Vec4 {
    let mut lanes = [0.0; 4];
    s.store_f32s(v, &mut lanes);
    let [x, y, z, w] = lanes;
    Vec4::new(x, y, z, w)
}

#[inline(always)]
pub(crate) fn multiply<S: Simd4>(s: S, a: Mat4, b: Mat4) -> Mat4 {
    let load = |v: Vec4| s.load_f32s(&[v.x, v.y, v.z, v.w]);
    let [x, y, z, w] = [a.x_axis, a.y_axis, a.z_axis, a.w_axis].map(load);
    let product = |v: Vec4| {
        let xy = s.add(s.mul(x, s.splat_f32(v.x)), s.mul(y, s.splat_f32(v.y)));
        let zw = s.add(s.mul(z, s.splat_f32(v.z)), s.mul(w, s.splat_f32(v.w)));
        let sum = s.add(xy, zw);
        // Opposite infinities from overflowing products can produce different
        // NaN signs even when all input components are finite.
        column(s, s.select(s.cmp_eq(sum, sum), sum, s.splat_f32(f32::NAN)))
    };
    Mat4::from_cols(
        product(b.x_axis),
        product(b.y_axis),
        product(b.z_axis),
        product(b.w_axis),
    )
}

#[inline(always)]
pub(crate) fn inverse<S: Simd4>(s: S, m: Mat4) -> Mat4 {
    let load = |v: Vec4| s.load_f32s(&[v.x, v.y, v.z, v.w]);
    let (a, b, c, d) = s.transpose_4x4(
        load(m.x_axis),
        load(m.y_axis),
        load(m.z_axis),
        load(m.w_axis),
    );
    // For each omitted row, expand down Y, X, W, Z respectively. The first
    // two lanes need ZW minors, the last two XY minors.
    let [a, b, c, d] = [a, b, c, d].map(|v| column(s, v));
    let minor = |i: Vec4, j: Vec4| {
        let left = |v: Vec4| s.load_f32s(&[v.z, v.z, v.x, v.x]);
        let right = |v: Vec4| s.load_f32s(&[v.w, v.w, v.y, v.y]);
        s.sub(s.mul(left(i), right(j)), s.mul(left(j), right(i)))
    };
    let (ab, ac, ad) = (minor(a, b), minor(a, c), minor(a, d));
    let (bc, bd, cd) = (minor(b, c), minor(b, d), minor(c, d));
    let [p, q, r, t] = [a, b, c, d].map(|v| s.load_f32s(&[v.y, v.x, v.w, v.z]));
    let cofactor = |x, y, z| s.add(s.sub(x, y), z);
    let x = cofactor(s.mul(q, cd), s.mul(r, bd), s.mul(t, bc));
    let y = cofactor(s.mul(p, cd), s.mul(r, ad), s.mul(t, ac));
    let z = cofactor(s.mul(p, bd), s.mul(q, ad), s.mul(t, ab));
    let w = cofactor(s.mul(p, bc), s.mul(q, ac), s.mul(r, ab));
    let terms = column(s, s.mul(x, s.load_f32s(&[a.x, a.y, a.z, a.w])));
    let det = (terms.x - terms.y) + (terms.z - terms.w);

    // Keep the scale of each column in [2^-30, 2^30]. Even a product of
    // four column maxima is then normal. The determinant guard bounds each
    // inverse entry by 6 / (64 * EPSILON * its omitted column maximum).
    let maxima = s.max(s.max(s.abs(p), s.abs(q)), s.max(s.abs(r), s.abs(t)));
    let bounded = s.mask_and(
        s.cmp_ge(maxima, s.splat_f32(1.0 / 1_073_741_824.0)),
        s.cmp_le(maxima, s.splat_f32(1_073_741_824.0)),
    );
    let maxima = column(s, maxima);
    let bound = (maxima.x * maxima.y) * (maxima.z * maxima.w);
    if !(s.bitmask(bounded) == 0xf && det.abs() > (64.0 * f32::EPSILON) * bound && det.is_normal())
    {
        return m.inverse_or_zero();
    }
    let inv = 1.0 / det;
    let sign = s.load_f32s(&[inv, -inv, inv, -inv]);
    let scale = |v, f| s.canonicalize_zero(s.mul(v, f));
    let [x, y, z, w] = [
        scale(x, sign),
        scale(y, s.neg(sign)),
        scale(z, sign),
        scale(w, s.neg(sign)),
    ];
    Mat4::from_cols(column(s, x), column(s, y), column(s, z), column(s, w))
}

// Keep the binary64 Horner coefficients and evaluation order in sync with
// math/transcendental.rs. A rounded binary32 logarithm is insufficient for
// large powers and even for modest exponents near a rounding boundary.
#[inline(always)]
fn pow_reduced(m: f32, exponent: f32, y: f32) -> f32 {
    let m = f64::from(m);
    let u = (m - 1.0) / (m + 1.0);
    let v = u * u;
    let p = 0.084_195_483_025_371_08 * v + 0.090_609_037_976_639_69;
    let p = p * v + 0.111_117_193_732_411_81;
    let p = p * v + 0.142_857_079_785_216_33;
    let p = p * v + 0.200_000_000_310_916_86;
    let p = p * v + 0.333_333_333_332_759;
    let p = p * v + 1.000_000_000_000_000_2;
    let log = f64::from(exponent) + (2.0 * core::f64::consts::LOG2_E) * (u * p);
    let z = f64::from(y) * log;
    // Saturation at these exact powers also handles gradual underflow. The
    // low bits of the biased RNE result supply the binary64 exponent directly.
    let z = if z < -150.0 { -150.0 } else { z };
    let z = if z > 128.0 { 128.0 } else { z };
    const BIAS: f64 = 6_755_399_441_055_744.0;
    let rounded = z + BIAS;
    let f = z - (rounded - BIAS);
    let scale = f64::from_bits(rounded.to_bits().wrapping_add(1023) << 52);
    let p = 1.531_008_303_447_025_8e-5 * f + 0.000_154_614_471_543_230_64;
    let p = p * f + 0.001_333_345_453_987_996;
    let p = p * f + 0.009_618_056_670_850_778;
    let p = p * f + 0.055_504_109_287_639_56;
    let p = p * f + 0.240_226_509_223_367_16;
    let p = p * f + 0.693_147_180_553_715_9;
    ((1.0 + f * p) * scale) as f32
}

/// Computes lane-wise powers with the same binary64 reduction and IEEE special
/// cases as [crate::powf]. Dispatch the enclosing loop with [crate::simd::dispatch_simd].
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
    let lanes = |v| {
        let mut r = [0.0; 8];
        s.store_f32s(v, &mut r);
        r
    };
    let (m, e, powers) = (lanes(m), lanes(e), lanes(y));
    // Simd has no f64 registers. Keep this fixed-size map branch-free so
    // LLVM packs it into two groups of four doubles on AVX2 (pairs on SSE2).
    let mut results: [f32; 8] = core::array::from_fn(|i| pow_reduced(m[i], e[i], powers[i]));
    let exceptions = s.bitmask(s.mask_not(valid));
    if exceptions != 0 {
        repair_powers(&mut results, lanes(x), powers, exceptions);
    }
    s.load_f32s(&results)
}

#[cold]
fn repair_powers(out: &mut [f32; 8], bases: [f32; 8], powers: [f32; 8], mut mask: u32) {
    // Only exceptional lanes need the full signed-zero, integer and NaN rules.
    while mask != 0 {
        let i = mask.trailing_zeros() as usize;
        out[i] = crate::math::powf(bases[i], powers[i]);
        mask &= mask - 1;
    }
}
