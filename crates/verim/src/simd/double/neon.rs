use super::{MAX_SIMD64_LANES, Simd64, SimdLevel, canonical};
use crate::simd::NeonToken;
use core::arch::aarch64::*;

impl Simd64 for NeonToken {
    const LANES: usize = 2;
    const LEVEL: SimdLevel = SimdLevel::Neon;
    type F64s = float64x2_t;
    type Mask64 = uint64x2_t;

    #[inline(always)]
    fn splat(self, value: f64) -> Self::F64s {
        // SAFETY: The module requires NEON.
        unsafe { vdupq_n_f64(value) }
    }

    #[inline(always)]
    fn from_array(self, values: [f64; MAX_SIMD64_LANES]) -> Self::F64s {
        // SAFETY: The module requires NEON. The unaligned access fits the four-element array.
        unsafe { vld1q_f64(values.as_ptr()) }
    }

    #[inline(always)]
    fn to_array(self, a: Self::F64s) -> [f64; MAX_SIMD64_LANES] {
        // SAFETY: The module requires NEON. The unaligned access fits the four-element array.
        unsafe {
            let mut out = [0.; 4];
            vst1q_f64(out.as_mut_ptr(), a);
            out
        }
    }

    #[inline(always)]
    fn add(self, a: Self::F64s, b: Self::F64s) -> Self::F64s {
        // SAFETY: The module requires NEON.
        unsafe { vaddq_f64(a, b) }
    }

    #[inline(always)]
    fn sub(self, a: Self::F64s, b: Self::F64s) -> Self::F64s {
        // SAFETY: The module requires NEON.
        unsafe { vsubq_f64(a, b) }
    }

    #[inline(always)]
    fn mul(self, a: Self::F64s, b: Self::F64s) -> Self::F64s {
        // SAFETY: The module requires NEON.
        unsafe { vmulq_f64(a, b) }
    }

    #[inline(always)]
    fn div(self, a: Self::F64s, b: Self::F64s) -> Self::F64s {
        // SAFETY: The module requires NEON.
        let result = unsafe { vdivq_f64(a, b) };
        canonical(self, result)
    }

    #[inline(always)]
    fn sqrt(self, a: Self::F64s) -> Self::F64s {
        // SAFETY: The module requires NEON.
        let result = unsafe { vsqrtq_f64(a) };
        canonical(self, result)
    }

    #[inline(always)]
    fn abs(self, a: Self::F64s) -> Self::F64s {
        // SAFETY: The module requires NEON.
        unsafe { vabsq_f64(a) }
    }

    #[inline(always)]
    fn neg(self, a: Self::F64s) -> Self::F64s {
        // SAFETY: The module requires NEON.
        unsafe { vnegq_f64(a) }
    }

    #[inline(always)]
    fn lt(self, a: Self::F64s, b: Self::F64s) -> Self::Mask64 {
        // SAFETY: The module requires NEON.
        unsafe { vcltq_f64(a, b) }
    }

    #[inline(always)]
    fn le(self, a: Self::F64s, b: Self::F64s) -> Self::Mask64 {
        // SAFETY: The module requires NEON.
        unsafe { vcleq_f64(a, b) }
    }

    #[inline(always)]
    fn eq(self, a: Self::F64s, b: Self::F64s) -> Self::Mask64 {
        // SAFETY: The module requires NEON.
        unsafe { vceqq_f64(a, b) }
    }

    #[inline(always)]
    fn select(self, m: Self::Mask64, a: Self::F64s, b: Self::F64s) -> Self::F64s {
        // SAFETY: The module requires NEON.
        unsafe { vbslq_f64(m, a, b) }
    }

    #[inline(always)]
    fn bitmask(self, m: Self::Mask64) -> u32 {
        // SAFETY: The module requires NEON.
        unsafe {
            (vgetq_lane_u64::<0>(m) >> 63) as u32 | (((vgetq_lane_u64::<1>(m) >> 63) as u32) << 1)
        }
    }
}
