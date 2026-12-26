//! A fixed corpus of math operations for comparing builds and SIMD backends.

use core::f32::consts::{FRAC_PI_2, PI};

use crate::fp_guard::DeterministicFpGuard;
use crate::math::*;
use crate::quant::*;
use crate::simd::{MAX_SIMD_LANES, Simd, SimdDispatch, SimdLevel, SimdMode, dispatch_simd};

const INPUTS: [f32; 32] = [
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
];

/// Evaluates a fixed corpus and returns an FNV-1a digest of the little-endian result bits.
///
/// Includes trigonometry, exponentials, powers, square roots, rounding, quaternion interpolation,
/// matrices, and quantization. The selected mode follows [SimdLevel::resolve] and the digest is
/// independent of lane width. Compare digests produced by the same version of this crate.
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
            ]
            .map(|v| if v.is_nan() { f32::NAN } else { v }),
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
        f64::NAN,
    ] {
        digest.bytes(sqrt_f64(x).to_bits().to_le_bytes());
    }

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
            ];
            let bits = results.map(|v| {
                let mut bits = [0; MAX_SIMD_LANES];
                s.store_u32s(s.f32_to_bits(v), &mut bits);
                bits
            });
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
        ];
        let y = s.splat(1. - f64::EPSILON);
        for chunk in inputs.chunks_exact(S::LANES) {
            let x = s.from_array(core::array::from_fn(|i| {
                chunk.get(i).copied().unwrap_or(0.)
            }));
            let results = [
                s.add(x, y),
                s.sub(x, y),
                s.mul(x, y),
                s.div(x, s.splat(3.)),
                s.sqrt(s.abs(x)),
                s.sqrt(x),
                s.min(x, s.splat(0.)),
                s.max(s.splat(0.), x),
                s.neg_if(s.lt(x, y), x),
                s.flush_subnormal(x),
                s.mul_add_separate(x, y, s.splat(-1.)),
                crate::simd::dot3_f64(s, [x, y, x], [y, y, s.splat(-0.5)]),
            ]
            .map(|v| s.to_array(v));
            for lane in 0..S::LANES {
                for result in &results {
                    digest.bytes(result[lane].to_le_bytes());
                }
            }
        }
        digest
    }
}
