use super::{MAX_SIMD64_LANES, Simd64, SimdLevel, canonical};
use crate::simd::{Avx2Token, Sse2Token};
use core::arch::x86_64::*;

impl Simd64 for Sse2Token {
    const LANES: usize = 2;
    const LEVEL: SimdLevel = SimdLevel::Sse2;
    type F64s = __m128d;
    type Mask64 = __m128d;

    #[inline(always)]
    fn splat(self, value: f64) -> Self::F64s {
        // SAFETY: The module requires baseline SSE2.
        unsafe { _mm_set1_pd(value) }
    }

    #[inline(always)]
    fn from_array(self, values: [f64; MAX_SIMD64_LANES]) -> Self::F64s {
        // SAFETY: The module requires baseline SSE2. The unaligned access fits the four-element array.
        unsafe { _mm_loadu_pd(values.as_ptr()) }
    }

    #[inline(always)]
    fn to_array(self, a: Self::F64s) -> [f64; MAX_SIMD64_LANES] {
        // SAFETY: The module requires baseline SSE2. The unaligned access fits the four-element array.
        unsafe {
            let mut out = [0.; 4];
            _mm_storeu_pd(out.as_mut_ptr(), a);
            out
        }
    }

    #[inline(always)]
    fn add(self, a: Self::F64s, b: Self::F64s) -> Self::F64s {
        // SAFETY: The module requires baseline SSE2.
        unsafe { _mm_add_pd(a, b) }
    }

    #[inline(always)]
    fn sub(self, a: Self::F64s, b: Self::F64s) -> Self::F64s {
        // SAFETY: The module requires baseline SSE2.
        unsafe { _mm_sub_pd(a, b) }
    }

    #[inline(always)]
    fn mul(self, a: Self::F64s, b: Self::F64s) -> Self::F64s {
        // SAFETY: The module requires baseline SSE2.
        unsafe { _mm_mul_pd(a, b) }
    }

    #[inline(always)]
    fn div(self, a: Self::F64s, b: Self::F64s) -> Self::F64s {
        // SAFETY: The module requires baseline SSE2.
        let result = unsafe { _mm_div_pd(a, b) };
        canonical(self, result)
    }

    #[inline(always)]
    fn sqrt(self, a: Self::F64s) -> Self::F64s {
        // SAFETY: The module requires baseline SSE2.
        let result = unsafe { _mm_sqrt_pd(a) };
        canonical(self, result)
    }

    #[inline(always)]
    fn abs(self, a: Self::F64s) -> Self::F64s {
        // SAFETY: The module requires baseline SSE2.
        unsafe { _mm_andnot_pd(_mm_set1_pd(-0.0), a) }
    }

    #[inline(always)]
    fn neg(self, a: Self::F64s) -> Self::F64s {
        // SAFETY: The module requires baseline SSE2.
        unsafe { _mm_xor_pd(_mm_set1_pd(-0.0), a) }
    }

    #[inline(always)]
    fn min(self, a: Self::F64s, b: Self::F64s) -> Self::F64s {
        // SAFETY: The module requires baseline SSE2.
        unsafe { _mm_min_pd(a, b) }
    }

    #[inline(always)]
    fn max(self, a: Self::F64s, b: Self::F64s) -> Self::F64s {
        // SAFETY: The module requires baseline SSE2.
        unsafe { _mm_max_pd(a, b) }
    }

    #[inline(always)]
    fn lt(self, a: Self::F64s, b: Self::F64s) -> Self::Mask64 {
        // SAFETY: The module requires baseline SSE2.
        unsafe { _mm_cmplt_pd(a, b) }
    }

    #[inline(always)]
    fn le(self, a: Self::F64s, b: Self::F64s) -> Self::Mask64 {
        // SAFETY: The module requires baseline SSE2.
        unsafe { _mm_cmple_pd(a, b) }
    }

    #[inline(always)]
    fn eq(self, a: Self::F64s, b: Self::F64s) -> Self::Mask64 {
        // SAFETY: The module requires baseline SSE2.
        unsafe { _mm_cmpeq_pd(a, b) }
    }

    #[inline(always)]
    fn select(self, m: Self::Mask64, a: Self::F64s, b: Self::F64s) -> Self::F64s {
        // SAFETY: The module requires baseline SSE2.
        unsafe { _mm_or_pd(_mm_and_pd(m, a), _mm_andnot_pd(m, b)) }
    }

    #[inline(always)]
    fn bitmask(self, m: Self::Mask64) -> u32 {
        // SAFETY: The module requires baseline SSE2.
        unsafe { _mm_movemask_pd(m) as u32 }
    }
}

impl Simd64 for Avx2Token {
    const LANES: usize = 4;
    const LEVEL: SimdLevel = SimdLevel::Avx2;
    type F64s = __m256d;
    type Mask64 = __m256d;

    #[inline(always)]
    fn splat(self, value: f64) -> Self::F64s {
        // SAFETY: The private Avx2Token proves AVX2 support.
        unsafe { _mm256_set1_pd(value) }
    }

    #[inline(always)]
    fn from_array(self, values: [f64; MAX_SIMD64_LANES]) -> Self::F64s {
        // SAFETY: The private Avx2Token proves AVX2 support. The unaligned access fits the four-element array.
        unsafe { _mm256_loadu_pd(values.as_ptr()) }
    }

    #[inline(always)]
    fn to_array(self, a: Self::F64s) -> [f64; MAX_SIMD64_LANES] {
        // SAFETY: The private Avx2Token proves AVX2 support. The unaligned access fits the four-element array.
        unsafe {
            let mut out = [0.; 4];
            _mm256_storeu_pd(out.as_mut_ptr(), a);
            out
        }
    }

    #[inline(always)]
    fn add(self, a: Self::F64s, b: Self::F64s) -> Self::F64s {
        // SAFETY: The private Avx2Token proves AVX2 support.
        unsafe { _mm256_add_pd(a, b) }
    }

    #[inline(always)]
    fn sub(self, a: Self::F64s, b: Self::F64s) -> Self::F64s {
        // SAFETY: The private Avx2Token proves AVX2 support.
        unsafe { _mm256_sub_pd(a, b) }
    }

    #[inline(always)]
    fn mul(self, a: Self::F64s, b: Self::F64s) -> Self::F64s {
        // SAFETY: The private Avx2Token proves AVX2 support.
        unsafe { _mm256_mul_pd(a, b) }
    }

    #[inline(always)]
    fn div(self, a: Self::F64s, b: Self::F64s) -> Self::F64s {
        // SAFETY: The private Avx2Token proves AVX2 support.
        let result = unsafe { _mm256_div_pd(a, b) };
        canonical(self, result)
    }

    #[inline(always)]
    fn sqrt(self, a: Self::F64s) -> Self::F64s {
        // SAFETY: The private Avx2Token proves AVX2 support.
        let result = unsafe { _mm256_sqrt_pd(a) };
        canonical(self, result)
    }

    #[inline(always)]
    fn abs(self, a: Self::F64s) -> Self::F64s {
        // SAFETY: The private Avx2Token proves AVX2 support.
        unsafe { _mm256_andnot_pd(_mm256_set1_pd(-0.0), a) }
    }

    #[inline(always)]
    fn neg(self, a: Self::F64s) -> Self::F64s {
        // SAFETY: The private Avx2Token proves AVX2 support.
        unsafe { _mm256_xor_pd(_mm256_set1_pd(-0.0), a) }
    }

    #[inline(always)]
    fn min(self, a: Self::F64s, b: Self::F64s) -> Self::F64s {
        // SAFETY: The private Avx2Token proves AVX2 support.
        unsafe { _mm256_min_pd(a, b) }
    }

    #[inline(always)]
    fn max(self, a: Self::F64s, b: Self::F64s) -> Self::F64s {
        // SAFETY: The private Avx2Token proves AVX2 support.
        unsafe { _mm256_max_pd(a, b) }
    }

    #[inline(always)]
    fn lt(self, a: Self::F64s, b: Self::F64s) -> Self::Mask64 {
        // SAFETY: The private Avx2Token proves AVX2 support.
        unsafe { _mm256_cmp_pd::<_CMP_LT_OQ>(a, b) }
    }

    #[inline(always)]
    fn le(self, a: Self::F64s, b: Self::F64s) -> Self::Mask64 {
        // SAFETY: The private Avx2Token proves AVX2 support.
        unsafe { _mm256_cmp_pd::<_CMP_LE_OQ>(a, b) }
    }

    #[inline(always)]
    fn eq(self, a: Self::F64s, b: Self::F64s) -> Self::Mask64 {
        // SAFETY: The private Avx2Token proves AVX2 support.
        unsafe { _mm256_cmp_pd::<_CMP_EQ_OQ>(a, b) }
    }

    #[inline(always)]
    fn select(self, m: Self::Mask64, a: Self::F64s, b: Self::F64s) -> Self::F64s {
        // SAFETY: The private Avx2Token proves AVX2 support.
        unsafe { _mm256_or_pd(_mm256_and_pd(m, a), _mm256_andnot_pd(m, b)) }
    }

    #[inline(always)]
    fn bitmask(self, m: Self::Mask64) -> u32 {
        // SAFETY: The private Avx2Token proves AVX2 support.
        unsafe { _mm256_movemask_pd(m) as u32 }
    }
}
