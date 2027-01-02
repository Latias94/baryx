//! `aarch64` NEON (`W4`) deterministic SIMD backend (zero FMA, canonical `min`/`max`).

use core::arch::aarch64::*;

use super::{Simd, Simd4, Simd4Ext, SimdLevel, sealed};

/// Zero-sized capability token for baseline `aarch64` NEON (`W4`).
#[derive(Copy, Clone, Debug, Default)]
pub struct NeonToken;

impl sealed::Sealed for NeonToken {}

impl Simd for NeonToken {
    const LANES: usize = 4;
    const LEVEL: SimdLevel = SimdLevel::Neon;

    type F32s = float32x4_t;
    type U32s = uint32x4_t;
    type Mask = uint32x4_t;

    #[inline(always)]
    fn splat_f32(self, value: f32) -> Self::F32s {
        // SAFETY: The module is compiled only when the target guarantees NEON.
        unsafe { vdupq_n_f32(value) }
    }

    #[inline(always)]
    fn load_f32s(self, slice: &[f32]) -> Self::F32s {
        assert!(
            slice.len() >= 4,
            "NEON load requires at least 4 f32 elements"
        );
        // SAFETY: Bounds asserted above; NEON `vld1q_f32` supports unaligned pointers.
        unsafe { vld1q_f32(slice.as_ptr()) }
    }

    #[inline(always)]
    fn store_f32s(self, v: Self::F32s, slice: &mut [f32]) {
        assert!(
            slice.len() >= 4,
            "NEON store requires at least 4 f32 elements"
        );
        // SAFETY: Bounds asserted above; NEON `vst1q_f32` supports unaligned pointers.
        unsafe { vst1q_f32(slice.as_mut_ptr(), v) }
    }

    #[inline(always)]
    fn splat_u32(self, value: u32) -> Self::U32s {
        // SAFETY: The module is compiled only when the target guarantees NEON.
        unsafe { vdupq_n_u32(value) }
    }

    #[inline(always)]
    fn load_u32s(self, slice: &[u32]) -> Self::U32s {
        assert!(
            slice.len() >= 4,
            "NEON load requires at least 4 u32 elements"
        );
        // SAFETY: Bounds asserted above; NEON `vld1q_u32` supports unaligned pointers.
        unsafe { vld1q_u32(slice.as_ptr()) }
    }

    #[inline(always)]
    fn store_u32s(self, v: Self::U32s, slice: &mut [u32]) {
        assert!(
            slice.len() >= 4,
            "NEON store requires at least 4 u32 elements"
        );
        // SAFETY: Bounds asserted above; NEON `vst1q_u32` supports unaligned pointers.
        unsafe { vst1q_u32(slice.as_mut_ptr(), v) }
    }

    #[inline(always)]
    fn f32_to_bits(self, v: Self::F32s) -> Self::U32s {
        // SAFETY: The module is compiled only when the target guarantees NEON.
        unsafe { vreinterpretq_u32_f32(v) }
    }

    #[inline(always)]
    fn bits_to_f32(self, v: Self::U32s) -> Self::F32s {
        // SAFETY: The module is compiled only when the target guarantees NEON.
        unsafe { vreinterpretq_f32_u32(v) }
    }

    #[inline(always)]
    fn add(self, a: Self::F32s, b: Self::F32s) -> Self::F32s {
        // SAFETY: The module is compiled only when the target guarantees NEON.
        unsafe { vaddq_f32(a, b) }
    }

    #[inline(always)]
    fn sub(self, a: Self::F32s, b: Self::F32s) -> Self::F32s {
        // SAFETY: The module is compiled only when the target guarantees NEON.
        unsafe { vsubq_f32(a, b) }
    }

    #[inline(always)]
    fn mul(self, a: Self::F32s, b: Self::F32s) -> Self::F32s {
        // SAFETY: The module is compiled only when the target guarantees NEON.
        unsafe { vmulq_f32(a, b) }
    }

    #[inline(always)]
    fn div(self, a: Self::F32s, b: Self::F32s) -> Self::F32s {
        // SAFETY: AArch64 NEON `vdivq_f32` is IEEE-754 exact.
        unsafe { vdivq_f32(a, b) }
    }

    #[inline(always)]
    fn sqrt(self, a: Self::F32s) -> Self::F32s {
        // SAFETY: AArch64 NEON `vsqrtq_f32` is IEEE-754 exact.
        let result = unsafe { vsqrtq_f32(a) };
        super::canonical_sqrt(self, a, result)
    }

    #[inline(always)]
    fn neg(self, a: Self::F32s) -> Self::F32s {
        // SAFETY: NEON `vnegq_f32` flips the sign bit identically to SSE XOR -0.0.
        unsafe { vnegq_f32(a) }
    }

    #[inline(always)]
    fn neg_if(self, m: Self::Mask, a: Self::F32s) -> Self::F32s {
        // SAFETY: The module is compiled only when the target guarantees NEON.
        unsafe {
            vreinterpretq_f32_u32(veorq_u32(
                vreinterpretq_u32_f32(a),
                vandq_u32(m, vdupq_n_u32(0x8000_0000)),
            ))
        }
    }

    #[inline(always)]
    fn abs(self, a: Self::F32s) -> Self::F32s {
        // SAFETY: NEON `vabsq_f32` clears the sign bit (`abs(-0.0) == +0.0`).
        unsafe { vabsq_f32(a) }
    }

    #[inline(always)]
    fn min(self, a: Self::F32s, b: Self::F32s) -> Self::F32s {
        // SAFETY: Uses `vcltq + vbslq` to match exact `(a < b) ? a : b` on `-0.0` and NaN.
        unsafe { vbslq_f32(vcltq_f32(a, b), a, b) }
    }

    #[inline(always)]
    fn max(self, a: Self::F32s, b: Self::F32s) -> Self::F32s {
        // SAFETY: Uses `vcgtq + vbslq` to match exact `(a > b) ? a : b` on `-0.0` and NaN.
        unsafe { vbslq_f32(vcgtq_f32(a, b), a, b) }
    }

    #[inline(always)]
    fn max_zero(self, a: Self::F32s) -> Self::F32s {
        // SAFETY: Uses `vcgtq + vbslq` to match exact `(a > +0.0) ? a : +0.0` on `-0.0` and NaN.
        unsafe {
            let zero = vdupq_n_f32(0.0);
            vbslq_f32(vcgtq_f32(a, zero), a, zero)
        }
    }

    #[inline(always)]
    fn min_distinct(self, a: Self::F32s, b: Self::F32s) -> Self::F32s {
        // SAFETY: Precondition guarantees distinct finite non-negative lanes; 1 instruction.
        unsafe { vminq_f32(a, b) }
    }

    #[inline(always)]
    fn cmp_lt(self, a: Self::F32s, b: Self::F32s) -> Self::Mask {
        // SAFETY: The module is compiled only when the target guarantees NEON.
        unsafe { vcltq_f32(a, b) }
    }

    #[inline(always)]
    fn cmp_le(self, a: Self::F32s, b: Self::F32s) -> Self::Mask {
        // SAFETY: The module is compiled only when the target guarantees NEON.
        unsafe { vcleq_f32(a, b) }
    }

    #[inline(always)]
    fn cmp_gt(self, a: Self::F32s, b: Self::F32s) -> Self::Mask {
        // SAFETY: The module is compiled only when the target guarantees NEON.
        unsafe { vcgtq_f32(a, b) }
    }

    #[inline(always)]
    fn cmp_ge(self, a: Self::F32s, b: Self::F32s) -> Self::Mask {
        // SAFETY: The module is compiled only when the target guarantees NEON.
        unsafe { vcgeq_f32(a, b) }
    }

    #[inline(always)]
    fn cmp_eq(self, a: Self::F32s, b: Self::F32s) -> Self::Mask {
        // SAFETY: The module is compiled only when the target guarantees NEON.
        unsafe { vceqq_f32(a, b) }
    }

    #[inline(always)]
    fn mask_and(self, a: Self::Mask, b: Self::Mask) -> Self::Mask {
        // SAFETY: The module is compiled only when the target guarantees NEON.
        unsafe { vandq_u32(a, b) }
    }

    #[inline(always)]
    fn mask_or(self, a: Self::Mask, b: Self::Mask) -> Self::Mask {
        // SAFETY: The module is compiled only when the target guarantees NEON.
        unsafe { vorrq_u32(a, b) }
    }

    #[inline(always)]
    fn mask_andnot(self, a: Self::Mask, b: Self::Mask) -> Self::Mask {
        // SAFETY: NEON `vbicq_u32(b, a)` computes `b & !a`.
        unsafe { vbicq_u32(b, a) }
    }

    #[inline(always)]
    fn mask_not(self, a: Self::Mask) -> Self::Mask {
        // SAFETY: The module is compiled only when the target guarantees NEON.
        unsafe { vmvnq_u32(a) }
    }

    #[inline(always)]
    fn bitmask(self, m: Self::Mask) -> u32 {
        // SAFETY: NEON horizontal weighted sum extracts 4-bit lane mask in 2 instructions.
        unsafe {
            let weights = vld1q_u32([1u32, 2, 4, 8].as_ptr());
            vaddvq_u32(vandq_u32(m, weights))
        }
    }

    #[inline(always)]
    fn select(self, m: Self::Mask, if_true: Self::F32s, if_false: Self::F32s) -> Self::F32s {
        // SAFETY: The module is compiled only when the target guarantees NEON.
        unsafe { vbslq_f32(m, if_true, if_false) }
    }

    #[inline(always)]
    fn select_u32(self, m: Self::Mask, if_true: Self::U32s, if_false: Self::U32s) -> Self::U32s {
        // SAFETY: The module is compiled only when the target guarantees NEON.
        unsafe { vbslq_u32(m, if_true, if_false) }
    }

    #[inline(always)]
    fn bit_and_u32(self, a: Self::U32s, b: Self::U32s) -> Self::U32s {
        // SAFETY: The module is compiled only when the target guarantees NEON.
        unsafe { vandq_u32(a, b) }
    }

    #[inline(always)]
    fn bit_or_u32(self, a: Self::U32s, b: Self::U32s) -> Self::U32s {
        // SAFETY: The module is compiled only when the target guarantees NEON.
        unsafe { vorrq_u32(a, b) }
    }

    #[inline(always)]
    fn bit_xor_u32(self, a: Self::U32s, b: Self::U32s) -> Self::U32s {
        // SAFETY: The module is compiled only when the target guarantees NEON.
        unsafe { veorq_u32(a, b) }
    }

    #[inline(always)]
    fn add_u32(self, a: Self::U32s, b: Self::U32s) -> Self::U32s {
        // SAFETY: The module is compiled only when the target guarantees NEON.
        unsafe { vaddq_u32(a, b) }
    }

    #[inline(always)]
    fn sub_u32(self, a: Self::U32s, b: Self::U32s) -> Self::U32s {
        // SAFETY: The module is compiled only when the target guarantees NEON.
        unsafe { vsubq_u32(a, b) }
    }

    #[inline(always)]
    fn shl_u32<const N: i32>(self, a: Self::U32s) -> Self::U32s {
        const { assert!(N >= 0 && N < 32, "shl_u32 shift amount must be in 0..32") };
        // SAFETY: NEON variable shift by validated constant `N` in `0..32`.
        unsafe { vshlq_u32(a, vdupq_n_s32(N)) }
    }

    #[inline(always)]
    fn shr_u32<const N: i32>(self, a: Self::U32s) -> Self::U32s {
        const { assert!(N >= 0 && N < 32, "shr_u32 shift amount must be in 0..32") };
        // SAFETY: NEON variable shift by validated negative constant `-N`.
        unsafe { vshlq_u32(a, vdupq_n_s32(-N)) }
    }

    #[inline(always)]
    fn sar_i32<const N: i32>(self, a: Self::U32s) -> Self::U32s {
        const { assert!(N >= 0 && N < 32, "sar_i32 shift amount must be in 0..32") };
        // SAFETY: NEON signed variable shift by validated negative constant `-N`.
        unsafe { vreinterpretq_u32_s32(vshlq_s32(vreinterpretq_s32_u32(a), vdupq_n_s32(-N))) }
    }

    #[inline(always)]
    fn i32_to_f32(self, a: Self::U32s) -> Self::F32s {
        // SAFETY: The module is compiled only when the target guarantees NEON.
        unsafe { vcvtq_f32_s32(vreinterpretq_s32_u32(a)) }
    }

    #[inline(always)]
    fn cmp_eq_u32(self, a: Self::U32s, b: Self::U32s) -> Self::Mask {
        // SAFETY: The module is compiled only when the target guarantees NEON.
        unsafe { vceqq_u32(a, b) }
    }

    #[inline(always)]
    fn embed_index(self, positive_val: Self::F32s, base_index: u32) -> Self::F32s {
        // SAFETY: NEON is baseline; clears sign bit (`-0.0`) and low 7 mantissa bits.
        unsafe {
            let bits = vreinterpretq_u32_f32(positive_val);
            let cleared = vandq_u32(bits, vdupq_n_u32(!0x8000_007F));
            let lanes = vld1q_u32(
                [
                    base_index & 0x7F,
                    base_index.wrapping_add(1) & 0x7F,
                    base_index.wrapping_add(2) & 0x7F,
                    base_index.wrapping_add(3) & 0x7F,
                ]
                .as_ptr(),
            );
            vreinterpretq_f32_u32(vorrq_u32(cleared, lanes))
        }
    }

    #[inline(always)]
    fn min_index(self, embedded: Self::F32s) -> u32 {
        // SAFETY: NEON `vminvq_f32` across distinct positive lanes extracts the minimum value.
        unsafe { vminvq_f32(embedded).to_bits() & 0x7F }
    }

    #[inline(always)]
    fn horizontal_max_f32(self, v: Self::F32s) -> f32 {
        // SAFETY: NEON is baseline; uses canonical `self.max` (`vcgtq + vbslq`) in `(0,2)/(1,3)` order.
        unsafe {
            let shuf1 = vextq_f32::<2>(v, v);
            let m1 = self.max(v, shuf1);
            let shuf2 = vrev64q_f32(m1);
            let m2 = self.max(m1, shuf2);
            vgetq_lane_f32::<0>(m2) + 0.0
        }
    }
}

impl Simd4 for NeonToken {
    #[inline(always)]
    fn transpose_4x4(
        self,
        r0: Self::F32s,
        r1: Self::F32s,
        r2: Self::F32s,
        r3: Self::F32s,
    ) -> (Self::F32s, Self::F32s, Self::F32s, Self::F32s) {
        // SAFETY: The module is compiled only when the target guarantees NEON.
        unsafe {
            let t0 = vzip1q_f32(r0, r2);
            let t1 = vzip2q_f32(r0, r2);
            let t2 = vzip1q_f32(r1, r3);
            let t3 = vzip2q_f32(r1, r3);
            (
                vzip1q_f32(t0, t2),
                vzip2q_f32(t0, t2),
                vzip1q_f32(t1, t3),
                vzip2q_f32(t1, t3),
            )
        }
    }

    #[inline(always)]
    fn aabb_overlap_u16x4(
        &self,
        lo: &[[u16; 4]; 3],
        hi: &[[u16; 4]; 3],
        min: [u16; 3],
        max: [u16; 3],
    ) -> u32 {
        // SAFETY: The module is compiled only when the target guarantees NEON.
        // `lo` and `hi` each point to 12 contiguous `u16`s: `vld1q_u16` reads the first 8
        // (axes 0 and 1) and `vld1_u16` reads the final 4 (axis 2).
        unsafe {
            let lo01 = vld1q_u16(lo.as_ptr().cast::<u16>());
            let hi01 = vld1q_u16(hi.as_ptr().cast::<u16>());
            let lo2 = vld1_u16(lo[2].as_ptr());
            let hi2 = vld1_u16(hi[2].as_ptr());

            let max01 = vcombine_u16(vdup_n_u16(max[0]), vdup_n_u16(max[1]));
            let min01 = vcombine_u16(vdup_n_u16(min[0]), vdup_n_u16(min[1]));
            let d01 = vorrq_u16(vqsubq_u16(lo01, max01), vqsubq_u16(min01, hi01));

            let a2 = vcombine_u16(lo2, vdup_n_u16(min[2]));
            let b2 = vcombine_u16(vdup_n_u16(max[2]), hi2);
            let d2 = vqsubq_u16(a2, b2);

            let combined = vorrq_u16(d01, d2);
            let total = vorr_u16(vget_low_u16(combined), vget_high_u16(combined));
            let eq = vceq_u16(total, vdup_n_u16(0));
            let weights = vld1_u16([1u16, 2, 4, 8].as_ptr());
            u32::from(vaddv_u16(vand_u16(eq, weights)))
        }
    }

    #[inline(always)]
    fn load_u16x4_f32(&self, v: &[u16; 4]) -> Self::F32s {
        // SAFETY: The module is compiled only when the target guarantees NEON.
        // `v` points to 4 `u16` elements, matching `vld1_u16`.
        unsafe { vcvtq_f32_u32(vmovl_u16(vld1_u16(v.as_ptr()))) }
    }
}

impl Simd4Ext for NeonToken {
    #[inline(always)]
    fn splat_lane<const LANE: usize>(self, a: Self::F32s) -> Self::F32s {
        const { assert!(LANE < 4, "splat_lane index must be in 0..4") };
        // SAFETY: The module is compiled only when the target guarantees NEON.
        unsafe {
            match LANE {
                0 => vdupq_laneq_f32::<0>(a),
                1 => vdupq_laneq_f32::<1>(a),
                2 => vdupq_laneq_f32::<2>(a),
                _ => vdupq_laneq_f32::<3>(a),
            }
        }
    }

    #[inline(always)]
    fn swizzle_zzxx(self, a: Self::F32s) -> Self::F32s {
        // SAFETY: The module is compiled only when the target guarantees NEON.
        unsafe {
            let zwxy = vextq_f32::<2>(a, a);
            vtrn1q_f32(zwxy, zwxy)
        }
    }

    #[inline(always)]
    fn swizzle_wwyy(self, a: Self::F32s) -> Self::F32s {
        // SAFETY: The module is compiled only when the target guarantees NEON.
        unsafe {
            let zwxy = vextq_f32::<2>(a, a);
            vtrn2q_f32(zwxy, zwxy)
        }
    }

    #[inline(always)]
    fn swizzle_yxwz(self, a: Self::F32s) -> Self::F32s {
        // SAFETY: The module is compiled only when the target guarantees NEON.
        unsafe { vrev64q_f32(a) }
    }

    #[inline(always)]
    fn swizzle_zwxy(self, a: Self::F32s) -> Self::F32s {
        // SAFETY: The module is compiled only when the target guarantees NEON.
        unsafe { vextq_f32::<2>(a, a) }
    }

    #[inline(always)]
    fn lane0(self, a: Self::F32s) -> f32 {
        // SAFETY: The module is compiled only when the target guarantees NEON.
        unsafe { vgetq_lane_f32::<0>(a) }
    }
}
