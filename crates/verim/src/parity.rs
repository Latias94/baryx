//! A fixed corpus of math operations for comparing builds and SIMD backends.

use core::f32::consts::{FRAC_PI_2, PI};

use crate::fp_guard::DeterministicFpGuard;
use crate::math::*;
use crate::quant::*;
use crate::simd::{
    MAX_SIMD_LANES, Simd, SimdDispatch, SimdLevel, SimdMode, atan2_slice, dispatch_simd, dot_f32,
    exp_slice, ln_slice, powf_slice, sin_cos_slice, sqrt_slice, sum_f32, sum_sq_f32,
};

fn parity_lane_f32(x: f32) -> f32 {
    if x.is_nan() {
        crate::simd::canonical_nan_f32()
    } else {
        x
    }
}
fn parity_lane_f64(x: f64) -> f64 {
    if x.is_nan() {
        crate::simd::canonical_nan_f64()
    } else {
        x
    }
}
const INPUTS: [f32; 40] = [
    0.0,
    -0.0,
    f32::from_bits(1),
    -f32::MIN_POSITIVE,
    0.25,
    -0.75,
    1.0,
    next_down_f32(1.0),
    next_down_f32(FRAC_PI_2),
    FRAC_PI_2,
    next_up_f32(FRAC_PI_2),
    -PI,
    1000.0,
    next_up_f32(1024.0),
    100_000.0,
    1.0e20,
    -f32::MAX,
    f32::MAX,
    -150.0,
    next_up_f32(-150.0),
    -149.0,
    -126.0,
    127.5,
    128.0,
    0.5,
    -1.5,
    2.5,
    3.5,
    -1.0,
    f32::INFINITY,
    f32::NEG_INFINITY,
    f32::from_bits(0xff80_0123),
    f32::from_bits(0x7fc0_0000),
    f32::from_bits(0xffc0_0000),
    f32::from_bits(0x7f80_0123),
    -f32::from_bits(1),
    f32::MIN_POSITIVE,
    1.0e-20,
    -1.0e-20,
    next_down_f32(1.0e-20),
];

const SLICE_A: [f32; 31] = [
    0.0,
    -0.0,
    0.125,
    -0.25,
    0.5,
    -0.75,
    1.0,
    -1.5,
    2.25,
    -3.125,
    FRAC_PI_2,
    -PI,
    10.5,
    -20.25,
    1024.0,
    -2048.0,
    1.0e-5,
    -1.0e-5,
    1.0e-15,
    -1.0e-15,
    f32::MIN_POSITIVE,
    -f32::MIN_POSITIVE,
    0.375,
    -0.625,
    4.0,
    -4.0,
    1.0e5,
    -1.0e5,
    0.875,
    -0.125,
    7.5,
];

const SLICE_B: [f32; 31] = [
    -0.0, 0.0, 1.0, 0.5, -0.25, 0.75, 1.5, -2.0, 0.25, 3.0, -1.25, 2.5, 0.125, -0.5, 0.0625, 1.25,
    2.0, -1.5, 0.5, -0.5, 4.0, -4.0, 1.75, 0.25, -0.75, 0.75, 1.0e-3, -1.0e-3, 0.5, 2.25, -0.375,
];

/// Evaluates a fixed corpus and returns an FNV-1a digest of the little-endian result bits.
///
/// Includes trigonometry, exponentials, powers, square roots, rounding, dual-sign `±qNaN` probes,
/// Virtual 8-Lane slice reductions, batch slice maps, quaternion interpolation, matrices, and
/// quantization. The selected mode follows [SimdLevel::resolve] and the digest is independent of
/// lane width. Compare digests produced by the same version of this crate.
pub fn parity_digest(mode: SimdMode) -> u64 {
    let _guard = DeterministicFpGuard::enter();
    let mut digest = dispatch_simd(SimdLevel::resolve(mode), TrigAndExp);

    for x in INPUTS {
        digest.f32s([powf(x, -3.0), powf(x, 0.75), sqrt_f32(x)]);
        digest.f32s(
            [
                floor_f32(x),
                ceil_f32(x),
                trunc_f32(x),
                round_rne_f32(x),
                lerp_f32(-1.0, x, 0.375),
                flush_subnormal_f32_eps(x, 1.0e-30),
            ]
            .map(parity_lane_f32),
        );
    }
    for x in [
        -1.0,
        -0.0,
        0.0,
        f64::from_bits(1),
        f64::MIN_POSITIVE,
        2.0,
        f64::MAX,
        f64::INFINITY,
        f64::from_bits(0x7ff8_0000_0000_0000),
        f64::from_bits(0xfff8_0000_0000_0000),
    ] {
        digest.bytes(sqrt_f64(x).to_bits().to_le_bytes());
    }

    // Virtual 8-Lane Reducers and safe-domain slice maps across non-multiple-of-8 lengths.
    let mut out_sin = [0.0_f32; 31];
    let mut out_cos = [0.0_f32; 31];
    let mut out_tmp = [0.0_f32; 31];
    for len in [0_usize, 1, 3, 5, 7, 8, 9, 13, 17, 31] {
        let a = &SLICE_A[..len];
        let b = &SLICE_B[..len];
        digest.f32s([
            sum_f32(mode, a),
            sum_sq_f32(mode, a),
            dot_f32(mode, a, b).unwrap_or_else(|_| crate::simd::canonical_nan_f32()),
        ]);
        if sin_cos_slice(mode, a, &mut out_sin[..len], &mut out_cos[..len]).is_ok() {
            digest.f32s(out_sin[..len].iter().copied());
            digest.f32s(out_cos[..len].iter().copied());
        }
        if atan2_slice(mode, a, b, &mut out_tmp[..len]).is_ok() {
            digest.f32s(out_tmp[..len].iter().copied());
        }
        if exp_slice(mode, a, &mut out_tmp[..len]).is_ok() {
            digest.f32s(out_tmp[..len].iter().copied());
        }
        if ln_slice(mode, a, &mut out_tmp[..len]).is_ok() {
            digest.f32s(out_tmp[..len].iter().copied());
        }
        if powf_slice(mode, a, b, &mut out_tmp[..len]).is_ok() {
            digest.f32s(out_tmp[..len].iter().copied());
        }
        if sqrt_slice(mode, a, &mut out_tmp[..len]).is_ok() {
            digest.f32s(out_tmp[..len].iter().copied());
        }
    }
    // Canonical NaN and signed-zero reduction probes.
    let neg_zeros = [-0.0_f32; 9];
    let pos_zeros = [0.0_f32; 9];
    let pos_qnan = [1.0, f32::from_bits(0x7fc0_0000), -2.0];
    let neg_qnan = [1.0, f32::from_bits(0xffc0_0000), -2.0];
    let inf_cancel = [f32::INFINITY, 1.0, f32::NEG_INFINITY];
    digest.f32s([
        sum_f32(mode, &neg_zeros),
        dot_f32(mode, &pos_zeros, &neg_zeros).unwrap_or_else(|_| crate::simd::canonical_nan_f32()),
        sum_f32(mode, &pos_qnan),
        sum_f32(mode, &neg_qnan),
        sum_f32(mode, &inf_cancel),
    ]);

    let q = Quat::from_axis_angle(Vec3::X, 0.625);
    let r = Quat::from_axis_angle(Vec3::Z, 1.75);
    let min = Vec3::new(-7.0, -3.0, -0.5);
    let max = Vec3::new(8.0, 2.0, 1.0);
    for t in [0.0, 0.125, 0.5, 0.75, 1.0] {
        let rotation = q.slerp(r, t);
        digest.quat(rotation);
        let packed = pack_quat_smallest_three_u32(rotation);
        digest.bytes(packed.to_le_bytes());
        digest.quat(unpack_quat_smallest_three_u32(packed));
        let packed = pack_quat_smallest_three_u64(-rotation);
        digest.bytes(packed.to_le_bytes());
        digest.quat(unpack_quat_smallest_three_u64(packed));

        let v = Vec3::new(t * 16.0 - 8.0, 1.0 - t, t * 2.0);
        let packed = pack_vec3_u16(v, min, max);
        for code in packed {
            digest.bytes(code.to_le_bytes());
        }
        let unpacked = unpack_vec3_u16(packed, min, max);
        let unsigned = quantize_u32(v.x, min.x, max.x, 24);
        let signed = quantize_unit_i16(t * 2.0 - 1.0);
        digest.bytes(unsigned.to_le_bytes());
        digest.bytes(signed.to_le_bytes());
        digest.f32s([
            unpacked.x,
            unpacked.y,
            unpacked.z,
            dequantize_u32(unsigned, min.x, max.x, 24),
            dequantize_unit_i16(signed),
        ]);
    }

    let view = Mat4::look_at_rh(Vec3::new(3.0, 2.0, 5.0), Vec3::new(0.5, -0.5, 0.0), Vec3::Y);
    let projection = Mat4::perspective_rh(1.125, 1.75, 0.125, 1000.0);
    for m in [view, projection, (projection * view).inverse_or_zero()] {
        digest.f32s(m.to_cols_array());
    }
    digest.0
}

struct TrigAndExp;

impl SimdDispatch for TrigAndExp {
    type Output = Digest;

    #[inline(always)]
    fn call<S: Simd>(self, s: S) -> Digest {
        let mut digest = Digest(0xcbf2_9ce4_8422_2325);
        for chunk in INPUTS.chunks_exact(S::LANES) {
            let x = s.load_f32s(chunk);
            let (sin, cos) = sin_cos_simd(s, x);
            let other = s.select(
                s.cmp_eq(s.abs(x), s.splat_f32(f32::INFINITY)),
                x,
                s.select(
                    s.cmp_lt(x, s.splat_f32(0.75)),
                    s.splat_f32(-0.75),
                    s.splat_f32(1.5),
                ),
            );
            let results = [
                sin,
                cos,
                tan_simd(s, x),
                asin_simd(s, x),
                acos_simd(s, x),
                atan_simd(s, x),
                atan2_simd(s, x, other),
                exp2_simd(s, x),
                exp_simd(s, x),
                log2_simd(s, x),
                ln_simd(s, x),
                powf_simd(s, x, other),
                s.sqrt(x),
            ];
            let mut bits = [[0u32; MAX_SIMD_LANES]; 13];
            for (dst, v) in bits.iter_mut().zip(results) {
                s.store_u32s(s.f32_to_bits(v), dst);
            }
            for lane in 0..S::LANES {
                for result in &bits {
                    digest.bytes(result[lane].to_le_bytes());
                }
            }
        }
        digest
    }
}

struct Digest(u64);

impl Digest {
    fn bytes(&mut self, bytes: impl IntoIterator<Item = u8>) {
        for byte in bytes {
            self.0 = (self.0 ^ u64::from(byte)).wrapping_mul(0x0100_0000_01b3);
        }
    }

    fn f32s(&mut self, values: impl IntoIterator<Item = f32>) {
        for value in values {
            self.bytes(value.to_bits().to_le_bytes());
        }
    }

    fn quat(&mut self, q: Quat) {
        self.f32s([q.x, q.y, q.z, q.w]);
    }
}

/// Returns the FNV-1a digest of binary64 results in input order, independent of lane count.
/// Compare the same version across modes and targets under the deterministic FP guard.
pub fn parity_digest_f64(mode: SimdMode) -> u64 {
    let _guard = DeterministicFpGuard::enter();
    crate::simd::dispatch_simd64(SimdLevel::resolve(mode), Binary64).0
}

struct Binary64;
impl crate::simd::Simd64Kernel for Binary64 {
    type Output = Digest;
    #[inline(always)]
    fn call<S: crate::simd::Simd64>(self, s: S) -> Digest {
        let mut digest = Digest(0xcbf2_9ce4_8422_2325);
        let inputs = [
            0.,
            -0.,
            f64::from_bits(1),
            -f64::from_bits(1),
            f64::from_bits(f64::MIN_POSITIVE.to_bits() - 1),
            f64::MIN_POSITIVE,
            -1e-20,
            f64::from_bits(1e-20_f64.to_bits() - 1),
            1e7 + 0.000_000_01,
            -1e7 - 0.25,
            1. + f64::EPSILON,
            1. - f64::EPSILON,
            -f64::MAX,
            f64::MAX,
            2.,
            -0.375,
            f64::INFINITY,
            f64::NEG_INFINITY,
            f64::from_bits(0x7ff8_0000_0000_0000),
            f64::from_bits(0xfff8_0000_0000_0000),
        ];
        let y = s.splat(1. - f64::EPSILON);
        let eps = s.splat(1.0e-30);
        for chunk in inputs.chunks_exact(S::LANES) {
            let x = s.from_array(core::array::from_fn(|i| {
                chunk.get(i).copied().unwrap_or(0.)
            }));
            // Ops with canonical NaN contracts are hashed verbatim without extra normalization.
            let canonical_results = [
                s.to_array(s.div(x, s.splat(3.))),
                s.to_array(s.sqrt(s.abs(x))),
                s.to_array(s.sqrt(x)),
                s.to_array(crate::simd::dot3_f64(s, [x, y, x], [y, y, s.splat(-0.5)])),
            ];
            // Raw IEEE ops have unspecified NaN payload/sign across ISAs (e.g. Wasm128); normalize
            // NaN lanes before hashing while preserving all finite, signed-zero, and infinity bits.
            let raw_results = [
                s.to_array(s.add(x, y)),
                s.to_array(s.sub(x, y)),
                s.to_array(s.mul(x, y)),
                s.to_array(s.min(x, s.splat(0.))),
                s.to_array(s.max(s.splat(0.), x)),
                s.to_array(s.neg_if(s.lt(x, y), x)),
                s.to_array(s.flush_subnormal(x)),
                s.to_array(s.flush_subnormal_eps(x, eps)),
                s.to_array(s.mul_add_separate(x, y, s.splat(-1.))),
            ];
            for lane in 0..S::LANES {
                for result in &canonical_results {
                    digest.bytes(result[lane].to_le_bytes());
                }
                for result in &raw_results {
                    let value = parity_lane_f64(result[lane]);
                    digest.bytes(value.to_le_bytes());
                }
            }
        }
        digest
    }
}

#[test]
fn raw_parity_lanes_clear_nan_sign_and_payload() {
    for bits in [0xff80_0123, 0xffc0_0000, 0x7fc0_0123] {
        assert_eq!(parity_lane_f32(f32::from_bits(bits)).to_bits(), 0x7fc0_0000);
    }
    for bits in [0xfff0_0000_0000_0123, 0xfff8_0000_0000_0000] {
        assert_eq!(
            parity_lane_f64(f64::from_bits(bits)).to_bits(),
            0x7ff8_0000_0000_0000
        );
    }
}
