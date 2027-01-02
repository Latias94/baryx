//! `x86_64` SSE2 (`W4`) and runtime-dispatched AVX2 (`W8`, strictly zero `+fma`) backends.

use core::arch::x86_64::*;

use super::{Simd, Simd4, Simd4Ext, SimdDispatch, SimdLevel, sealed};

/// Zero-sized capability token for baseline `x86_64` SSE2 (`W4`).
#[derive(Copy, Clone, Debug, Default)]
pub struct Sse2Token;

impl sealed::Sealed for Sse2Token {}

impl Simd for Sse2Token {
    const LANES: usize = 4;
    const LEVEL: SimdLevel = SimdLevel::Sse2;

    type F32s = __m128;
    type U32s = __m128i;
    type Mask = __m128;

    #[inline(always)]
    fn splat_f32(self, value: f32) -> Self::F32s {
        // SAFETY: The module is compiled only when the target guarantees SSE2.
        unsafe { _mm_set1_ps(value) }
    }

    #[inline(always)]
    fn load_f32s(self, slice: &[f32]) -> Self::F32s {
        assert!(
            slice.len() >= 4,
            "SSE2 load requires at least 4 f32 elements"
        );
        // SAFETY: Bounds asserted above; `_mm_loadu_ps` allows unaligned pointers.
        unsafe { _mm_loadu_ps(slice.as_ptr()) }
    }

    #[inline(always)]
    fn store_f32s(self, v: Self::F32s, slice: &mut [f32]) {
        assert!(
            slice.len() >= 4,
            "SSE2 store requires at least 4 f32 elements"
        );
        // SAFETY: Bounds asserted above; `_mm_storeu_ps` allows unaligned pointers.
        unsafe { _mm_storeu_ps(slice.as_mut_ptr(), v) }
    }

    #[inline(always)]
    fn splat_u32(self, value: u32) -> Self::U32s {
        // SAFETY: The module is compiled only when the target guarantees SSE2.
        unsafe { _mm_set1_epi32(value as i32) }
    }

    #[inline(always)]
    fn load_u32s(self, slice: &[u32]) -> Self::U32s {
        assert!(
            slice.len() >= 4,
            "SSE2 load requires at least 4 u32 elements"
        );
        // SAFETY: Bounds asserted above; `_mm_loadu_si128` allows unaligned pointers.
        unsafe { _mm_loadu_si128(slice.as_ptr().cast::<__m128i>()) }
    }

    #[inline(always)]
    fn store_u32s(self, v: Self::U32s, slice: &mut [u32]) {
        assert!(
            slice.len() >= 4,
            "SSE2 store requires at least 4 u32 elements"
        );
        // SAFETY: Bounds asserted above; `_mm_storeu_si128` allows unaligned pointers.
        unsafe { _mm_storeu_si128(slice.as_mut_ptr().cast::<__m128i>(), v) }
    }

    #[inline(always)]
    fn f32_to_bits(self, v: Self::F32s) -> Self::U32s {
        // SAFETY: The module is compiled only when the target guarantees SSE2.
        unsafe { _mm_castps_si128(v) }
    }

    #[inline(always)]
    fn bits_to_f32(self, v: Self::U32s) -> Self::F32s {
        // SAFETY: The module is compiled only when the target guarantees SSE2.
        unsafe { _mm_castsi128_ps(v) }
    }

    #[inline(always)]
    fn add(self, a: Self::F32s, b: Self::F32s) -> Self::F32s {
        // SAFETY: The module is compiled only when the target guarantees SSE2.
        unsafe { _mm_add_ps(a, b) }
    }

    #[inline(always)]
    fn sub(self, a: Self::F32s, b: Self::F32s) -> Self::F32s {
        // SAFETY: The module is compiled only when the target guarantees SSE2.
        unsafe { _mm_sub_ps(a, b) }
    }

    #[inline(always)]
    fn mul(self, a: Self::F32s, b: Self::F32s) -> Self::F32s {
        // SAFETY: The module is compiled only when the target guarantees SSE2.
        unsafe { _mm_mul_ps(a, b) }
    }

    #[inline(always)]
    fn div(self, a: Self::F32s, b: Self::F32s) -> Self::F32s {
        // SAFETY: The module is compiled only when the target guarantees SSE2.
        unsafe { _mm_div_ps(a, b) }
    }

    #[inline(always)]
    fn sqrt(self, a: Self::F32s) -> Self::F32s {
        // SAFETY: The module is compiled only when the target guarantees SSE2.
        let result = unsafe { _mm_sqrt_ps(a) };
        super::canonical_sqrt(self, a, result)
    }

    #[inline(always)]
    fn neg(self, a: Self::F32s) -> Self::F32s {
        // SAFETY: SSE2 is baseline; XOR with -0.0 flips sign bit identically to Rust `-x`.
        unsafe { _mm_xor_ps(a, _mm_set1_ps(-0.0)) }
    }

    #[inline(always)]
    fn abs(self, a: Self::F32s) -> Self::F32s {
        // SAFETY: SSE2 is baseline; clears sign bit (`abs(-0.0) == +0.0`).
        unsafe { _mm_andnot_ps(_mm_set1_ps(-0.0), a) }
    }

    #[inline(always)]
    fn neg_if(self, m: Self::Mask, a: Self::F32s) -> Self::F32s {
        // SAFETY: The module is compiled only when the target guarantees SSE2.
        unsafe { _mm_xor_ps(a, _mm_and_ps(m, _mm_set1_ps(-0.0))) }
    }

    #[inline(always)]
    fn min(self, a: Self::F32s, b: Self::F32s) -> Self::F32s {
        // SAFETY: SSE2 `_mm_min_ps(a, b)` defines exact `(a < b) ? a : b` canonical contract.
        unsafe { _mm_min_ps(a, b) }
    }

    #[inline(always)]
    fn max(self, a: Self::F32s, b: Self::F32s) -> Self::F32s {
        // SAFETY: SSE2 `_mm_max_ps(a, b)` defines exact `(a > b) ? a : b` canonical contract.
        unsafe { _mm_max_ps(a, b) }
    }

    #[inline(always)]
    fn max_zero(self, a: Self::F32s) -> Self::F32s {
        // SAFETY: SSE2 is baseline; `(a > +0.0) ? a : +0.0` always returns `+0.0` on `±0.0`.
        unsafe { _mm_max_ps(a, _mm_setzero_ps()) }
    }

    #[inline(always)]
    fn min_distinct(self, a: Self::F32s, b: Self::F32s) -> Self::F32s {
        // SAFETY: The module is compiled only when the target guarantees SSE2.
        unsafe { _mm_min_ps(a, b) }
    }

    #[inline(always)]
    fn cmp_lt(self, a: Self::F32s, b: Self::F32s) -> Self::Mask {
        // SAFETY: The module is compiled only when the target guarantees SSE2.
        unsafe { _mm_cmplt_ps(a, b) }
    }

    #[inline(always)]
    fn cmp_le(self, a: Self::F32s, b: Self::F32s) -> Self::Mask {
        // SAFETY: The module is compiled only when the target guarantees SSE2.
        unsafe { _mm_cmple_ps(a, b) }
    }

    #[inline(always)]
    fn cmp_gt(self, a: Self::F32s, b: Self::F32s) -> Self::Mask {
        // SAFETY: The module is compiled only when the target guarantees SSE2.
        unsafe { _mm_cmpgt_ps(a, b) }
    }

    #[inline(always)]
    fn cmp_ge(self, a: Self::F32s, b: Self::F32s) -> Self::Mask {
        // SAFETY: The module is compiled only when the target guarantees SSE2.
        unsafe { _mm_cmpge_ps(a, b) }
    }

    #[inline(always)]
    fn cmp_eq(self, a: Self::F32s, b: Self::F32s) -> Self::Mask {
        // SAFETY: The module is compiled only when the target guarantees SSE2.
        unsafe { _mm_cmpeq_ps(a, b) }
    }

    #[inline(always)]
    fn mask_and(self, a: Self::Mask, b: Self::Mask) -> Self::Mask {
        // SAFETY: The module is compiled only when the target guarantees SSE2.
        unsafe { _mm_and_ps(a, b) }
    }

    #[inline(always)]
    fn mask_or(self, a: Self::Mask, b: Self::Mask) -> Self::Mask {
        // SAFETY: The module is compiled only when the target guarantees SSE2.
        unsafe { _mm_or_ps(a, b) }
    }

    #[inline(always)]
    fn mask_andnot(self, a: Self::Mask, b: Self::Mask) -> Self::Mask {
        // SAFETY: The module is compiled only when the target guarantees SSE2.
        unsafe { _mm_andnot_ps(a, b) }
    }

    #[inline(always)]
    fn mask_not(self, a: Self::Mask) -> Self::Mask {
        // SAFETY: The module is compiled only when the target guarantees SSE2.
        unsafe { _mm_xor_ps(a, _mm_castsi128_ps(_mm_set1_epi32(-1))) }
    }

    #[inline(always)]
    fn bitmask(self, m: Self::Mask) -> u32 {
        // SAFETY: The module is compiled only when the target guarantees SSE2.
        unsafe { _mm_movemask_ps(m) as u32 }
    }

    #[inline(always)]
    fn select(self, m: Self::Mask, if_true: Self::F32s, if_false: Self::F32s) -> Self::F32s {
        // SAFETY: Pure SSE2 bitwise select (avoids SSE4.1 `blendv`).
        unsafe { _mm_or_ps(_mm_and_ps(m, if_true), _mm_andnot_ps(m, if_false)) }
    }

    #[inline(always)]
    fn select_u32(self, m: Self::Mask, if_true: Self::U32s, if_false: Self::U32s) -> Self::U32s {
        // SAFETY: Pure SSE2 bitwise select on canonical all-0/all-1 mask.
        unsafe {
            let mi = _mm_castps_si128(m);
            _mm_or_si128(_mm_and_si128(mi, if_true), _mm_andnot_si128(mi, if_false))
        }
    }

    #[inline(always)]
    fn bit_and_u32(self, a: Self::U32s, b: Self::U32s) -> Self::U32s {
        // SAFETY: The module is compiled only when the target guarantees SSE2.
        unsafe { _mm_and_si128(a, b) }
    }

    #[inline(always)]
    fn bit_or_u32(self, a: Self::U32s, b: Self::U32s) -> Self::U32s {
        // SAFETY: The module is compiled only when the target guarantees SSE2.
        unsafe { _mm_or_si128(a, b) }
    }

    #[inline(always)]
    fn bit_xor_u32(self, a: Self::U32s, b: Self::U32s) -> Self::U32s {
        // SAFETY: The module is compiled only when the target guarantees SSE2.
        unsafe { _mm_xor_si128(a, b) }
    }

    #[inline(always)]
    fn add_u32(self, a: Self::U32s, b: Self::U32s) -> Self::U32s {
        // SAFETY: The module is compiled only when the target guarantees SSE2.
        unsafe { _mm_add_epi32(a, b) }
    }

    #[inline(always)]
    fn sub_u32(self, a: Self::U32s, b: Self::U32s) -> Self::U32s {
        // SAFETY: The module is compiled only when the target guarantees SSE2.
        unsafe { _mm_sub_epi32(a, b) }
    }

    #[inline(always)]
    fn shl_u32<const N: i32>(self, a: Self::U32s) -> Self::U32s {
        const { assert!(N >= 0 && N < 32, "shl_u32 shift amount must be in 0..32") };
        // SAFETY: SSE2 is baseline; immediate shift is compile-time validated in `0..32`.
        unsafe { _mm_slli_epi32::<N>(a) }
    }

    #[inline(always)]
    fn shr_u32<const N: i32>(self, a: Self::U32s) -> Self::U32s {
        const { assert!(N >= 0 && N < 32, "shr_u32 shift amount must be in 0..32") };
        // SAFETY: SSE2 is baseline; immediate shift is compile-time validated in `0..32`.
        unsafe { _mm_srli_epi32::<N>(a) }
    }

    #[inline(always)]
    fn sar_i32<const N: i32>(self, a: Self::U32s) -> Self::U32s {
        const { assert!(N >= 0 && N < 32, "sar_i32 shift amount must be in 0..32") };
        // SAFETY: SSE2 is baseline; immediate shift is compile-time validated in `0..32`.
        unsafe { _mm_srai_epi32::<N>(a) }
    }

    #[inline(always)]
    fn i32_to_f32(self, a: Self::U32s) -> Self::F32s {
        // SAFETY: The module is compiled only when the target guarantees SSE2.
        unsafe { _mm_cvtepi32_ps(a) }
    }

    #[inline(always)]
    fn cmp_eq_u32(self, a: Self::U32s, b: Self::U32s) -> Self::Mask {
        // SAFETY: The module is compiled only when the target guarantees SSE2.
        unsafe { _mm_castsi128_ps(_mm_cmpeq_epi32(a, b)) }
    }

    #[inline(always)]
    fn embed_index(self, positive_val: Self::F32s, base_index: u32) -> Self::F32s {
        // SAFETY: SSE2 is baseline; clears sign bit (`-0.0`) and low 7 mantissa bits.
        unsafe {
            let bits = _mm_castps_si128(positive_val);
            let cleared = _mm_and_si128(bits, _mm_set1_epi32((!0x8000_007F_u32) as i32));
            let lanes = _mm_set_epi32(
                (base_index.wrapping_add(3) & 0x7F) as i32,
                (base_index.wrapping_add(2) & 0x7F) as i32,
                (base_index.wrapping_add(1) & 0x7F) as i32,
                (base_index & 0x7F) as i32,
            );
            _mm_castsi128_ps(_mm_or_si128(cleared, lanes))
        }
    }

    #[inline(always)]
    fn min_index(self, embedded: Self::F32s) -> u32 {
        // SAFETY: SSE2 is baseline; associative min reduction over distinct positive lanes.
        unsafe {
            let shuf1 = _mm_shuffle_ps::<0b01_00_11_10>(embedded, embedded);
            let m1 = _mm_min_ps(embedded, shuf1);
            let shuf2 = _mm_shuffle_ps::<0b00_00_00_01>(m1, m1);
            let m2 = _mm_min_ps(m1, shuf2);
            (_mm_cvtsi128_si32(_mm_castps_si128(m2)) as u32) & 0x7F
        }
    }

    #[inline(always)]
    fn horizontal_max_f32(self, v: Self::F32s) -> f32 {
        // SAFETY: SSE2 is baseline; `_mm_max_ps(a, b)` matches `(a > b) ? a : b` in `(0,2)/(1,3)` order.
        unsafe {
            let shuf1 = _mm_shuffle_ps::<0b01_00_11_10>(v, v);
            let m1 = _mm_max_ps(v, shuf1);
            let shuf2 = _mm_shuffle_ps::<0b00_00_00_01>(m1, m1);
            let m2 = _mm_max_ps(m1, shuf2);
            _mm_cvtss_f32(m2) + 0.0
        }
    }
}

impl Simd4 for Sse2Token {
    #[inline(always)]
    fn transpose_4x4(
        self,
        r0: Self::F32s,
        r1: Self::F32s,
        r2: Self::F32s,
        r3: Self::F32s,
    ) -> (Self::F32s, Self::F32s, Self::F32s, Self::F32s) {
        // SAFETY: The module is compiled only when the target guarantees SSE2.
        unsafe {
            let t0 = _mm_unpacklo_ps(r0, r1);
            let t1 = _mm_unpacklo_ps(r2, r3);
            let t2 = _mm_unpackhi_ps(r0, r1);
            let t3 = _mm_unpackhi_ps(r2, r3);
            (
                _mm_movelh_ps(t0, t1),
                _mm_movehl_ps(t1, t0),
                _mm_movelh_ps(t2, t3),
                _mm_movehl_ps(t3, t2),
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
        // SAFETY: The module is compiled only when the target guarantees SSE2.
        // `lo` and `hi` each point to 12 contiguous `u16`s (24 bytes):
        // `_mm_loadu_si128` reads bytes `0..16` (axes 0 and 1, unaligned allowed),
        // and `_mm_loadl_epi64` reads bytes `16..24` (axis 2, 8 bytes, unaligned allowed).
        unsafe {
            let lo01 = _mm_loadu_si128(lo.as_ptr().cast::<__m128i>());
            let hi01 = _mm_loadu_si128(hi.as_ptr().cast::<__m128i>());
            let lo2 = _mm_loadl_epi64(lo[2].as_ptr().cast::<__m128i>());
            let hi2 = _mm_loadl_epi64(hi[2].as_ptr().cast::<__m128i>());

            let max01 =
                _mm_unpacklo_epi64(_mm_set1_epi16(max[0] as i16), _mm_set1_epi16(max[1] as i16));
            let min01 =
                _mm_unpacklo_epi64(_mm_set1_epi16(min[0] as i16), _mm_set1_epi16(min[1] as i16));
            let d01 = _mm_or_si128(_mm_subs_epu16(lo01, max01), _mm_subs_epu16(min01, hi01));

            let a2 = _mm_unpacklo_epi64(lo2, _mm_set1_epi16(min[2] as i16));
            let b2 = _mm_unpacklo_epi64(_mm_set1_epi16(max[2] as i16), hi2);
            let d2 = _mm_subs_epu16(a2, b2);

            let combined = _mm_or_si128(d01, d2);
            let total = _mm_or_si128(combined, _mm_srli_si128::<8>(combined));
            let zero = _mm_setzero_si128();
            let eq = _mm_cmpeq_epi16(total, zero);
            let packed = _mm_packs_epi16(eq, zero);
            (_mm_movemask_epi8(packed) as u32) & 0xF
        }
    }

    #[inline(always)]
    fn load_u16x4_f32(&self, v: &[u16; 4]) -> Self::F32s {
        // SAFETY: The module is compiled only when the target guarantees SSE2.
        // `v` points to 4 `u16` elements (8 bytes), matching `_mm_loadl_epi64`.
        unsafe {
            let raw = _mm_loadl_epi64(v.as_ptr().cast::<__m128i>());
            let wide = _mm_unpacklo_epi16(raw, _mm_setzero_si128());
            _mm_cvtepi32_ps(wide)
        }
    }
}

impl Simd4Ext for Sse2Token {
    #[inline(always)]
    fn splat_lane<const LANE: usize>(self, a: Self::F32s) -> Self::F32s {
        const { assert!(LANE < 4, "splat_lane index must be in 0..4") };
        // SAFETY: The module is compiled only when the target guarantees SSE2.
        unsafe {
            match LANE {
                0 => _mm_shuffle_ps::<0x00>(a, a),
                1 => _mm_shuffle_ps::<0x55>(a, a),
                2 => _mm_shuffle_ps::<0xAA>(a, a),
                _ => _mm_shuffle_ps::<0xFF>(a, a),
            }
        }
    }

    #[inline(always)]
    fn swizzle_zzxx(self, a: Self::F32s) -> Self::F32s {
        // SAFETY: The module is compiled only when the target guarantees SSE2.
        unsafe { _mm_shuffle_ps::<0b00_00_10_10>(a, a) }
    }

    #[inline(always)]
    fn swizzle_wwyy(self, a: Self::F32s) -> Self::F32s {
        // SAFETY: The module is compiled only when the target guarantees SSE2.
        unsafe { _mm_shuffle_ps::<0b01_01_11_11>(a, a) }
    }

    #[inline(always)]
    fn swizzle_yxwz(self, a: Self::F32s) -> Self::F32s {
        // SAFETY: The module is compiled only when the target guarantees SSE2.
        unsafe { _mm_shuffle_ps::<0b10_11_00_01>(a, a) }
    }

    #[inline(always)]
    fn swizzle_zwxy(self, a: Self::F32s) -> Self::F32s {
        // SAFETY: The module is compiled only when the target guarantees SSE2.
        unsafe { _mm_shuffle_ps::<0b01_00_11_10>(a, a) }
    }

    #[inline(always)]
    fn lane0(self, a: Self::F32s) -> f32 {
        // SAFETY: The module is compiled only when the target guarantees SSE2.
        unsafe { _mm_cvtss_f32(a) }
    }
}

/// Zero-sized capability token proving `avx2` support at runtime (strictly without `+fma`).
///
/// Constructible only through [`Avx2Token::try_new`] after CPU feature detection.
#[derive(Copy, Clone, Debug)]
pub struct Avx2Token {
    _private: (),
}

impl sealed::Sealed for Avx2Token {}

impl Avx2Token {
    /// Checks runtime CPU support for AVX2 (cached on `std`, compile-time `target_feature` on `no_std`).
    #[inline]
    pub fn try_new() -> Option<Self> {
        #[cfg(miri)]
        {
            None
        }
        #[cfg(all(not(miri), target_feature = "avx2"))]
        {
            Some(Self { _private: () })
        }
        #[cfg(all(not(miri), not(target_feature = "avx2"), feature = "std"))]
        {
            use core::sync::atomic::{AtomicU8, Ordering};
            static CACHE: AtomicU8 = AtomicU8::new(0);
            let cached = CACHE.load(Ordering::Relaxed);
            if cached != 0 {
                return (cached == 2).then_some(Self { _private: () });
            }
            let has = std::arch::is_x86_feature_detected!("avx2");
            CACHE.store(if has { 2 } else { 1 }, Ordering::Relaxed);
            has.then_some(Self { _private: () })
        }
        #[cfg(all(not(miri), not(target_feature = "avx2"), not(feature = "std")))]
        {
            None
        }
    }
}

/// Enters a single `#[target_feature(enable = "avx2")]` stage boundary with witness `token`.
#[inline]
pub(super) fn dispatch_avx2<F: SimdDispatch>(token: Avx2Token, f: F) -> F::Output {
    #[target_feature(enable = "avx2")]
    unsafe fn run_avx2<F: SimdDispatch>(token: Avx2Token, f: F) -> F::Output {
        f.call(token)
    }

    // SAFETY: `token: Avx2Token` is unforgeable and guarantees runtime `avx2` support.
    unsafe { run_avx2(token, f) }
}

impl Simd for Avx2Token {
    const LANES: usize = 8;
    const LEVEL: SimdLevel = SimdLevel::Avx2;

    type F32s = __m256;
    type U32s = __m256i;
    type Mask = __m256;

    #[inline(always)]
    fn splat_f32(self, value: f32) -> Self::F32s {
        // SAFETY: `Avx2Token` witness guarantees runtime `avx2` support.
        unsafe { _mm256_set1_ps(value) }
    }

    #[inline(always)]
    fn load_f32s(self, slice: &[f32]) -> Self::F32s {
        assert!(
            slice.len() >= 8,
            "AVX2 load requires at least 8 f32 elements"
        );
        // SAFETY: `Avx2Token` witness guarantees `avx2`; bounds asserted above.
        unsafe { _mm256_loadu_ps(slice.as_ptr()) }
    }

    #[inline(always)]
    fn store_f32s(self, v: Self::F32s, slice: &mut [f32]) {
        assert!(
            slice.len() >= 8,
            "AVX2 store requires at least 8 f32 elements"
        );
        // SAFETY: `Avx2Token` witness guarantees `avx2`; bounds asserted above.
        unsafe { _mm256_storeu_ps(slice.as_mut_ptr(), v) }
    }

    #[inline(always)]
    fn splat_u32(self, value: u32) -> Self::U32s {
        // SAFETY: `Avx2Token` witness guarantees `avx2`.
        unsafe { _mm256_set1_epi32(value as i32) }
    }

    #[inline(always)]
    fn load_u32s(self, slice: &[u32]) -> Self::U32s {
        assert!(
            slice.len() >= 8,
            "AVX2 load requires at least 8 u32 elements"
        );
        // SAFETY: `Avx2Token` witness guarantees `avx2`; bounds asserted above.
        unsafe { _mm256_loadu_si256(slice.as_ptr().cast::<__m256i>()) }
    }

    #[inline(always)]
    fn store_u32s(self, v: Self::U32s, slice: &mut [u32]) {
        assert!(
            slice.len() >= 8,
            "AVX2 store requires at least 8 u32 elements"
        );
        // SAFETY: `Avx2Token` witness guarantees `avx2`; bounds asserted above.
        unsafe { _mm256_storeu_si256(slice.as_mut_ptr().cast::<__m256i>(), v) }
    }

    #[inline(always)]
    fn f32_to_bits(self, v: Self::F32s) -> Self::U32s {
        // SAFETY: `Avx2Token` witness guarantees `avx2`.
        unsafe { _mm256_castps_si256(v) }
    }

    #[inline(always)]
    fn bits_to_f32(self, v: Self::U32s) -> Self::F32s {
        // SAFETY: `Avx2Token` witness guarantees `avx2`.
        unsafe { _mm256_castsi256_ps(v) }
    }

    #[inline(always)]
    fn add(self, a: Self::F32s, b: Self::F32s) -> Self::F32s {
        // SAFETY: `Avx2Token` witness guarantees `avx2`.
        unsafe { _mm256_add_ps(a, b) }
    }

    #[inline(always)]
    fn sub(self, a: Self::F32s, b: Self::F32s) -> Self::F32s {
        // SAFETY: `Avx2Token` witness guarantees `avx2`.
        unsafe { _mm256_sub_ps(a, b) }
    }

    #[inline(always)]
    fn mul(self, a: Self::F32s, b: Self::F32s) -> Self::F32s {
        // SAFETY: `Avx2Token` witness guarantees `avx2`.
        unsafe { _mm256_mul_ps(a, b) }
    }

    #[inline(always)]
    fn div(self, a: Self::F32s, b: Self::F32s) -> Self::F32s {
        // SAFETY: `Avx2Token` witness guarantees `avx2`.
        unsafe { _mm256_div_ps(a, b) }
    }

    #[inline(always)]
    fn sqrt(self, a: Self::F32s) -> Self::F32s {
        // SAFETY: `Avx2Token` witness guarantees `avx2`.
        let result = unsafe { _mm256_sqrt_ps(a) };
        super::canonical_sqrt(self, a, result)
    }

    #[inline(always)]
    fn neg(self, a: Self::F32s) -> Self::F32s {
        // SAFETY: `Avx2Token` witness guarantees `avx2`; flips sign bit.
        unsafe { _mm256_xor_ps(a, _mm256_set1_ps(-0.0)) }
    }

    #[inline(always)]
    fn neg_if(self, m: Self::Mask, a: Self::F32s) -> Self::F32s {
        // SAFETY: `Avx2Token` witness guarantees `avx2`.
        unsafe { _mm256_xor_ps(a, _mm256_and_ps(m, _mm256_set1_ps(-0.0))) }
    }

    #[inline(always)]
    fn abs(self, a: Self::F32s) -> Self::F32s {
        // SAFETY: `Avx2Token` witness guarantees `avx2`; clears sign bit.
        unsafe { _mm256_andnot_ps(_mm256_set1_ps(-0.0), a) }
    }

    #[inline(always)]
    fn min(self, a: Self::F32s, b: Self::F32s) -> Self::F32s {
        // SAFETY: `Avx2Token` witness guarantees `avx2`; matches `(a < b) ? a : b`.
        unsafe { _mm256_min_ps(a, b) }
    }

    #[inline(always)]
    fn max(self, a: Self::F32s, b: Self::F32s) -> Self::F32s {
        // SAFETY: `Avx2Token` witness guarantees `avx2`; matches `(a > b) ? a : b`.
        unsafe { _mm256_max_ps(a, b) }
    }

    #[inline(always)]
    fn max_zero(self, a: Self::F32s) -> Self::F32s {
        // SAFETY: `Avx2Token` witness guarantees `avx2`.
        unsafe { _mm256_max_ps(a, _mm256_setzero_ps()) }
    }

    #[inline(always)]
    fn min_distinct(self, a: Self::F32s, b: Self::F32s) -> Self::F32s {
        // SAFETY: `Avx2Token` witness guarantees `avx2`.
        unsafe { _mm256_min_ps(a, b) }
    }

    #[inline(always)]
    fn cmp_lt(self, a: Self::F32s, b: Self::F32s) -> Self::Mask {
        // SAFETY: `Avx2Token` witness guarantees `avx2`.
        unsafe { _mm256_cmp_ps::<_CMP_LT_OQ>(a, b) }
    }

    #[inline(always)]
    fn cmp_le(self, a: Self::F32s, b: Self::F32s) -> Self::Mask {
        // SAFETY: `Avx2Token` witness guarantees `avx2`.
        unsafe { _mm256_cmp_ps::<_CMP_LE_OQ>(a, b) }
    }

    #[inline(always)]
    fn cmp_gt(self, a: Self::F32s, b: Self::F32s) -> Self::Mask {
        // SAFETY: `Avx2Token` witness guarantees `avx2`.
        unsafe { _mm256_cmp_ps::<_CMP_GT_OQ>(a, b) }
    }

    #[inline(always)]
    fn cmp_ge(self, a: Self::F32s, b: Self::F32s) -> Self::Mask {
        // SAFETY: `Avx2Token` witness guarantees `avx2`.
        unsafe { _mm256_cmp_ps::<_CMP_GE_OQ>(a, b) }
    }

    #[inline(always)]
    fn cmp_eq(self, a: Self::F32s, b: Self::F32s) -> Self::Mask {
        // SAFETY: `Avx2Token` witness guarantees `avx2`.
        unsafe { _mm256_cmp_ps::<_CMP_EQ_OQ>(a, b) }
    }

    #[inline(always)]
    fn mask_and(self, a: Self::Mask, b: Self::Mask) -> Self::Mask {
        // SAFETY: `Avx2Token` witness guarantees `avx2`.
        unsafe { _mm256_and_ps(a, b) }
    }

    #[inline(always)]
    fn mask_or(self, a: Self::Mask, b: Self::Mask) -> Self::Mask {
        // SAFETY: `Avx2Token` witness guarantees `avx2`.
        unsafe { _mm256_or_ps(a, b) }
    }

    #[inline(always)]
    fn mask_andnot(self, a: Self::Mask, b: Self::Mask) -> Self::Mask {
        // SAFETY: `Avx2Token` witness guarantees `avx2`.
        unsafe { _mm256_andnot_ps(a, b) }
    }

    #[inline(always)]
    fn mask_not(self, a: Self::Mask) -> Self::Mask {
        // SAFETY: `Avx2Token` witness guarantees `avx2`.
        unsafe { _mm256_xor_ps(a, _mm256_castsi256_ps(_mm256_set1_epi32(-1))) }
    }

    #[inline(always)]
    fn bitmask(self, m: Self::Mask) -> u32 {
        // SAFETY: `Avx2Token` witness guarantees `avx2`.
        unsafe { _mm256_movemask_ps(m) as u32 }
    }

    #[inline(always)]
    fn select(self, m: Self::Mask, if_true: Self::F32s, if_false: Self::F32s) -> Self::F32s {
        // SAFETY: `Avx2Token` witness guarantees `avx2`.
        unsafe { _mm256_blendv_ps(if_false, if_true, m) }
    }

    #[inline(always)]
    fn select_u32(self, m: Self::Mask, if_true: Self::U32s, if_false: Self::U32s) -> Self::U32s {
        // SAFETY: `Avx2Token` witness guarantees `avx2`.
        unsafe {
            _mm256_castps_si256(_mm256_blendv_ps(
                _mm256_castsi256_ps(if_false),
                _mm256_castsi256_ps(if_true),
                m,
            ))
        }
    }

    #[inline(always)]
    fn bit_and_u32(self, a: Self::U32s, b: Self::U32s) -> Self::U32s {
        // SAFETY: `Avx2Token` witness guarantees `avx2`.
        unsafe { _mm256_and_si256(a, b) }
    }

    #[inline(always)]
    fn bit_or_u32(self, a: Self::U32s, b: Self::U32s) -> Self::U32s {
        // SAFETY: `Avx2Token` witness guarantees `avx2`.
        unsafe { _mm256_or_si256(a, b) }
    }

    #[inline(always)]
    fn bit_xor_u32(self, a: Self::U32s, b: Self::U32s) -> Self::U32s {
        // SAFETY: `Avx2Token` witness guarantees `avx2`.
        unsafe { _mm256_xor_si256(a, b) }
    }

    #[inline(always)]
    fn add_u32(self, a: Self::U32s, b: Self::U32s) -> Self::U32s {
        // SAFETY: `Avx2Token` witness guarantees `avx2`.
        unsafe { _mm256_add_epi32(a, b) }
    }

    #[inline(always)]
    fn sub_u32(self, a: Self::U32s, b: Self::U32s) -> Self::U32s {
        // SAFETY: `Avx2Token` witness guarantees `avx2`.
        unsafe { _mm256_sub_epi32(a, b) }
    }

    #[inline(always)]
    fn shl_u32<const N: i32>(self, a: Self::U32s) -> Self::U32s {
        const { assert!(N >= 0 && N < 32, "shl_u32 shift amount must be in 0..32") };
        // SAFETY: `Avx2Token` witness guarantees `avx2`; `N` validated in `0..32`.
        unsafe { _mm256_slli_epi32::<N>(a) }
    }

    #[inline(always)]
    fn shr_u32<const N: i32>(self, a: Self::U32s) -> Self::U32s {
        const { assert!(N >= 0 && N < 32, "shr_u32 shift amount must be in 0..32") };
        // SAFETY: `Avx2Token` witness guarantees `avx2`; `N` validated in `0..32`.
        unsafe { _mm256_srli_epi32::<N>(a) }
    }

    #[inline(always)]
    fn sar_i32<const N: i32>(self, a: Self::U32s) -> Self::U32s {
        const { assert!(N >= 0 && N < 32, "sar_i32 shift amount must be in 0..32") };
        // SAFETY: `Avx2Token` witness guarantees `avx2`; `N` validated in `0..32`.
        unsafe { _mm256_srai_epi32::<N>(a) }
    }

    #[inline(always)]
    fn i32_to_f32(self, a: Self::U32s) -> Self::F32s {
        // SAFETY: `Avx2Token` witness guarantees `avx2`.
        unsafe { _mm256_cvtepi32_ps(a) }
    }

    #[inline(always)]
    fn cmp_eq_u32(self, a: Self::U32s, b: Self::U32s) -> Self::Mask {
        // SAFETY: `Avx2Token` witness guarantees `avx2`.
        unsafe { _mm256_castsi256_ps(_mm256_cmpeq_epi32(a, b)) }
    }

    #[inline(always)]
    fn embed_index(self, positive_val: Self::F32s, base_index: u32) -> Self::F32s {
        // SAFETY: `Avx2Token` witness guarantees `avx2`; clears sign bit (`-0.0`) and low 7 bits.
        unsafe {
            let bits = _mm256_castps_si256(positive_val);
            let cleared = _mm256_and_si256(bits, _mm256_set1_epi32((!0x8000_007F_u32) as i32));
            let lanes = _mm256_set_epi32(
                (base_index.wrapping_add(7) & 0x7F) as i32,
                (base_index.wrapping_add(6) & 0x7F) as i32,
                (base_index.wrapping_add(5) & 0x7F) as i32,
                (base_index.wrapping_add(4) & 0x7F) as i32,
                (base_index.wrapping_add(3) & 0x7F) as i32,
                (base_index.wrapping_add(2) & 0x7F) as i32,
                (base_index.wrapping_add(1) & 0x7F) as i32,
                (base_index & 0x7F) as i32,
            );
            _mm256_castsi256_ps(_mm256_or_si256(cleared, lanes))
        }
    }

    #[inline(always)]
    fn min_index(self, embedded: Self::F32s) -> u32 {
        // SAFETY: `Avx2Token` witness guarantees `avx2`; folds high/low 128-bit halves then 4->1.
        unsafe {
            let lo = _mm256_castps256_ps128(embedded);
            let hi = _mm256_extractf128_ps::<1>(embedded);
            let m4 = _mm_min_ps(lo, hi);
            let shuf1 = _mm_shuffle_ps::<0b01_00_11_10>(m4, m4);
            let m2 = _mm_min_ps(m4, shuf1);
            let shuf2 = _mm_shuffle_ps::<0b00_00_00_01>(m2, m2);
            let m1 = _mm_min_ps(m2, shuf2);
            (_mm_cvtsi128_si32(_mm_castps_si128(m1)) as u32) & 0x7F
        }
    }

    #[inline(always)]
    fn horizontal_max_f32(self, v: Self::F32s) -> f32 {
        // SAFETY: `Avx2Token` witness guarantees `avx2`; folds `(lo, hi)` then `(0,2)/(1,3)` to match W4.
        unsafe {
            let lo = _mm256_castps256_ps128(v);
            let hi = _mm256_extractf128_ps::<1>(v);
            let m4 = _mm_max_ps(lo, hi);
            let shuf1 = _mm_shuffle_ps::<0b01_00_11_10>(m4, m4);
            let m2 = _mm_max_ps(m4, shuf1);
            let shuf2 = _mm_shuffle_ps::<0b00_00_00_01>(m2, m2);
            let m1 = _mm_max_ps(m2, shuf2);
            _mm_cvtss_f32(m1) + 0.0
        }
    }
}
