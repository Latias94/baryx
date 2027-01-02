//! `wasm32` SIMD128 (`W4`) deterministic backend (uses swapped-arg `pmin`/`pmax`, zero `trunc_sat`).

use core::arch::wasm32::*;

use super::{Simd, Simd4, Simd4Ext, SimdLevel, sealed};

/// Zero-sized capability token for compile-time `wasm32` `simd128` (`W4`).
#[derive(Copy, Clone, Debug, Default)]
pub struct Wasm128Token;

impl sealed::Sealed for Wasm128Token {}

impl Simd for Wasm128Token {
    const LANES: usize = 4;
    const LEVEL: SimdLevel = SimdLevel::Wasm128;

    type F32s = v128;
    type U32s = v128;
    type Mask = v128;

    #[inline(always)]
    fn splat_f32(self, value: f32) -> Self::F32s {
        f32x4_splat(value)
    }

    #[inline(always)]
    fn load_f32s(self, slice: &[f32]) -> Self::F32s {
        assert!(
            slice.len() >= 4,
            "WASM128 load requires at least 4 f32 elements"
        );
        // SAFETY: Bounds asserted above; `v128_load` supports unaligned pointers in WebAssembly.
        unsafe { v128_load(slice.as_ptr().cast::<v128>()) }
    }

    #[inline(always)]
    fn store_f32s(self, v: Self::F32s, slice: &mut [f32]) {
        assert!(
            slice.len() >= 4,
            "WASM128 store requires at least 4 f32 elements"
        );
        // SAFETY: Bounds asserted above; `v128_store` supports unaligned pointers in WebAssembly.
        unsafe { v128_store(slice.as_mut_ptr().cast::<v128>(), v) }
    }

    #[inline(always)]
    fn splat_u32(self, value: u32) -> Self::U32s {
        u32x4_splat(value)
    }

    #[inline(always)]
    fn load_u32s(self, slice: &[u32]) -> Self::U32s {
        assert!(
            slice.len() >= 4,
            "WASM128 load requires at least 4 u32 elements"
        );
        // SAFETY: Bounds asserted above; `v128_load` supports unaligned pointers.
        unsafe { v128_load(slice.as_ptr().cast::<v128>()) }
    }

    #[inline(always)]
    fn store_u32s(self, v: Self::U32s, slice: &mut [u32]) {
        assert!(
            slice.len() >= 4,
            "WASM128 store requires at least 4 u32 elements"
        );
        // SAFETY: Bounds asserted above; `v128_store` supports unaligned pointers.
        unsafe { v128_store(slice.as_mut_ptr().cast::<v128>(), v) }
    }

    #[inline(always)]
    fn f32_to_bits(self, v: Self::F32s) -> Self::U32s {
        v
    }

    #[inline(always)]
    fn bits_to_f32(self, v: Self::U32s) -> Self::F32s {
        v
    }

    #[inline(always)]
    fn add(self, a: Self::F32s, b: Self::F32s) -> Self::F32s {
        f32x4_add(a, b)
    }

    #[inline(always)]
    fn sub(self, a: Self::F32s, b: Self::F32s) -> Self::F32s {
        f32x4_sub(a, b)
    }

    #[inline(always)]
    fn mul(self, a: Self::F32s, b: Self::F32s) -> Self::F32s {
        f32x4_mul(a, b)
    }

    #[inline(always)]
    fn div(self, a: Self::F32s, b: Self::F32s) -> Self::F32s {
        f32x4_div(a, b)
    }

    #[inline(always)]
    fn sqrt(self, a: Self::F32s) -> Self::F32s {
        let result = f32x4_sqrt(a);
        super::canonical_sqrt(self, a, result)
    }

    #[inline(always)]
    fn neg(self, a: Self::F32s) -> Self::F32s {
        f32x4_neg(a)
    }

    #[inline(always)]
    fn neg_if(self, m: Self::Mask, a: Self::F32s) -> Self::F32s {
        v128_xor(a, v128_and(m, u32x4_splat(0x8000_0000)))
    }

    #[inline(always)]
    fn abs(self, a: Self::F32s) -> Self::F32s {
        f32x4_abs(a)
    }

    #[inline(always)]
    fn min(self, a: Self::F32s, b: Self::F32s) -> Self::F32s {
        // Swapped args: `f32x4_pmin(b, a)` evaluates `(a < b) ? a : b`, matching SSE2 `_mm_min_ps`.
        f32x4_pmin(b, a)
    }

    #[inline(always)]
    fn max(self, a: Self::F32s, b: Self::F32s) -> Self::F32s {
        // Swapped args: `f32x4_pmax(b, a)` evaluates `(a > b) ? a : b`, matching SSE2 `_mm_max_ps`.
        f32x4_pmax(b, a)
    }

    #[inline(always)]
    fn max_zero(self, a: Self::F32s) -> Self::F32s {
        // `(a > +0.0) ? a : +0.0` in 1 instruction without `f32x4.max` 7-10 inst emulation.
        f32x4_pmax(f32x4_splat(0.0), a)
    }

    #[inline(always)]
    fn min_distinct(self, a: Self::F32s, b: Self::F32s) -> Self::F32s {
        f32x4_pmin(b, a)
    }

    #[inline(always)]
    fn cmp_lt(self, a: Self::F32s, b: Self::F32s) -> Self::Mask {
        f32x4_lt(a, b)
    }

    #[inline(always)]
    fn cmp_le(self, a: Self::F32s, b: Self::F32s) -> Self::Mask {
        f32x4_le(a, b)
    }

    #[inline(always)]
    fn cmp_gt(self, a: Self::F32s, b: Self::F32s) -> Self::Mask {
        f32x4_gt(a, b)
    }

    #[inline(always)]
    fn cmp_ge(self, a: Self::F32s, b: Self::F32s) -> Self::Mask {
        f32x4_ge(a, b)
    }

    #[inline(always)]
    fn cmp_eq(self, a: Self::F32s, b: Self::F32s) -> Self::Mask {
        f32x4_eq(a, b)
    }

    #[inline(always)]
    fn mask_and(self, a: Self::Mask, b: Self::Mask) -> Self::Mask {
        v128_and(a, b)
    }

    #[inline(always)]
    fn mask_or(self, a: Self::Mask, b: Self::Mask) -> Self::Mask {
        v128_or(a, b)
    }

    #[inline(always)]
    fn mask_andnot(self, a: Self::Mask, b: Self::Mask) -> Self::Mask {
        // `v128_andnot(b, a)` computes `b & !a`.
        v128_andnot(b, a)
    }

    #[inline(always)]
    fn mask_not(self, a: Self::Mask) -> Self::Mask {
        v128_not(a)
    }

    #[inline(always)]
    fn bitmask(self, m: Self::Mask) -> u32 {
        i32x4_bitmask(m) as u32
    }

    #[inline(always)]
    fn select(self, m: Self::Mask, if_true: Self::F32s, if_false: Self::F32s) -> Self::F32s {
        v128_bitselect(if_true, if_false, m)
    }

    #[inline(always)]
    fn select_u32(self, m: Self::Mask, if_true: Self::U32s, if_false: Self::U32s) -> Self::U32s {
        v128_bitselect(if_true, if_false, m)
    }

    #[inline(always)]
    fn bit_and_u32(self, a: Self::U32s, b: Self::U32s) -> Self::U32s {
        v128_and(a, b)
    }

    #[inline(always)]
    fn bit_or_u32(self, a: Self::U32s, b: Self::U32s) -> Self::U32s {
        v128_or(a, b)
    }

    #[inline(always)]
    fn bit_xor_u32(self, a: Self::U32s, b: Self::U32s) -> Self::U32s {
        v128_xor(a, b)
    }

    #[inline(always)]
    fn add_u32(self, a: Self::U32s, b: Self::U32s) -> Self::U32s {
        u32x4_add(a, b)
    }

    #[inline(always)]
    fn sub_u32(self, a: Self::U32s, b: Self::U32s) -> Self::U32s {
        u32x4_sub(a, b)
    }

    #[inline(always)]
    fn shl_u32<const N: i32>(self, a: Self::U32s) -> Self::U32s {
        const { assert!(N >= 0 && N < 32, "shl_u32 shift amount must be in 0..32") };
        u32x4_shl(a, N as u32)
    }

    #[inline(always)]
    fn shr_u32<const N: i32>(self, a: Self::U32s) -> Self::U32s {
        const { assert!(N >= 0 && N < 32, "shr_u32 shift amount must be in 0..32") };
        u32x4_shr(a, N as u32)
    }

    #[inline(always)]
    fn sar_i32<const N: i32>(self, a: Self::U32s) -> Self::U32s {
        const { assert!(N >= 0 && N < 32, "sar_i32 shift amount must be in 0..32") };
        i32x4_shr(a, N as u32)
    }

    #[inline(always)]
    fn i32_to_f32(self, a: Self::U32s) -> Self::F32s {
        f32x4_convert_i32x4(a)
    }

    #[inline(always)]
    fn cmp_eq_u32(self, a: Self::U32s, b: Self::U32s) -> Self::Mask {
        u32x4_eq(a, b)
    }

    #[inline(always)]
    fn embed_index(self, positive_val: Self::F32s, base_index: u32) -> Self::F32s {
        let cleared = v128_and(positive_val, u32x4_splat(!0x8000_007F));
        let lanes = u32x4(
            base_index & 0x7F,
            base_index.wrapping_add(1) & 0x7F,
            base_index.wrapping_add(2) & 0x7F,
            base_index.wrapping_add(3) & 0x7F,
        );
        v128_or(cleared, lanes)
    }

    #[inline(always)]
    fn min_index(self, embedded: Self::F32s) -> u32 {
        let shuf1 = u32x4_shuffle::<2, 3, 0, 1>(embedded, embedded);
        let m1 = f32x4_pmin(shuf1, embedded);
        let shuf2 = u32x4_shuffle::<1, 0, 3, 2>(m1, m1);
        let m2 = f32x4_pmin(shuf2, m1);
        u32x4_extract_lane::<0>(m2) & 0x7F
    }

    #[inline(always)]
    fn horizontal_max_f32(self, v: Self::F32s) -> f32 {
        let shuf1 = u32x4_shuffle::<2, 3, 0, 1>(v, v);
        let m1 = f32x4_pmax(shuf1, v);
        let shuf2 = u32x4_shuffle::<1, 0, 3, 2>(m1, m1);
        let m2 = f32x4_pmax(shuf2, m1);
        f32x4_extract_lane::<0>(m2) + 0.0
    }
}

impl Simd4 for Wasm128Token {
    #[inline(always)]
    fn transpose_4x4(
        self,
        r0: Self::F32s,
        r1: Self::F32s,
        r2: Self::F32s,
        r3: Self::F32s,
    ) -> (Self::F32s, Self::F32s, Self::F32s, Self::F32s) {
        let t0 = u32x4_shuffle::<0, 4, 1, 5>(r0, r1);
        let t1 = u32x4_shuffle::<0, 4, 1, 5>(r2, r3);
        let t2 = u32x4_shuffle::<2, 6, 3, 7>(r0, r1);
        let t3 = u32x4_shuffle::<2, 6, 3, 7>(r2, r3);
        (
            u32x4_shuffle::<0, 1, 4, 5>(t0, t1),
            u32x4_shuffle::<2, 3, 6, 7>(t0, t1),
            u32x4_shuffle::<0, 1, 4, 5>(t2, t3),
            u32x4_shuffle::<2, 3, 6, 7>(t2, t3),
        )
    }

    #[inline(always)]
    fn aabb_overlap_u16x4(
        &self,
        lo: &[[u16; 4]; 3],
        hi: &[[u16; 4]; 3],
        min: [u16; 3],
        max: [u16; 3],
    ) -> u32 {
        // SAFETY: `lo` and `hi` each point to 12 contiguous `u16`s (24 bytes):
        // `v128_load` reads bytes `0..16` (axes 0 and 1, unaligned allowed),
        // and `v128_load64_zero` reads bytes `16..24` (axis 2, 8 bytes, unaligned allowed).
        let (lo01, hi01, lo2, hi2) = unsafe {
            (
                v128_load(lo.as_ptr().cast::<v128>()),
                v128_load(hi.as_ptr().cast::<v128>()),
                v128_load64_zero(lo[2].as_ptr().cast::<u64>()),
                v128_load64_zero(hi[2].as_ptr().cast::<u64>()),
            )
        };
        let max01 = u16x8(
            max[0], max[0], max[0], max[0], max[1], max[1], max[1], max[1],
        );
        let min01 = u16x8(
            min[0], min[0], min[0], min[0], min[1], min[1], min[1], min[1],
        );
        let d01 = v128_or(u16x8_sub_sat(lo01, max01), u16x8_sub_sat(min01, hi01));
        let a2 = u64x2_shuffle::<0, 2>(lo2, u16x8_splat(min[2]));
        let b2 = u64x2_shuffle::<0, 2>(u16x8_splat(max[2]), hi2);
        let d2 = u16x8_sub_sat(a2, b2);
        let combined = v128_or(d01, d2);
        let total = v128_or(combined, u64x2_shuffle::<1, 0>(combined, combined));
        let eq = u16x8_eq(total, u16x8_splat(0));
        u32::from(i16x8_bitmask(eq)) & 0xF
    }

    #[inline(always)]
    fn load_u16x4_f32(&self, v: &[u16; 4]) -> Self::F32s {
        // SAFETY: `v` points to 4 `u16` elements (8 bytes), matching `v128_load64_zero`.
        let raw = unsafe { v128_load64_zero(v.as_ptr().cast::<u64>()) };
        f32x4_convert_u32x4(u32x4_extend_low_u16x8(raw))
    }
}

impl Simd4Ext for Wasm128Token {
    #[inline(always)]
    fn splat_lane<const LANE: usize>(self, a: Self::F32s) -> Self::F32s {
        const { assert!(LANE < 4, "splat_lane index must be in 0..4") };
        match LANE {
            0 => u32x4_shuffle::<0, 0, 0, 0>(a, a),
            1 => u32x4_shuffle::<1, 1, 1, 1>(a, a),
            2 => u32x4_shuffle::<2, 2, 2, 2>(a, a),
            _ => u32x4_shuffle::<3, 3, 3, 3>(a, a),
        }
    }

    #[inline(always)]
    fn swizzle_zzxx(self, a: Self::F32s) -> Self::F32s {
        u32x4_shuffle::<2, 2, 0, 0>(a, a)
    }

    #[inline(always)]
    fn swizzle_wwyy(self, a: Self::F32s) -> Self::F32s {
        u32x4_shuffle::<3, 3, 1, 1>(a, a)
    }

    #[inline(always)]
    fn swizzle_yxwz(self, a: Self::F32s) -> Self::F32s {
        u32x4_shuffle::<1, 0, 3, 2>(a, a)
    }

    #[inline(always)]
    fn swizzle_zwxy(self, a: Self::F32s) -> Self::F32s {
        u32x4_shuffle::<2, 3, 0, 1>(a, a)
    }

    #[inline(always)]
    fn lane0(self, a: Self::F32s) -> f32 {
        f32x4_extract_lane::<0>(a)
    }
}
