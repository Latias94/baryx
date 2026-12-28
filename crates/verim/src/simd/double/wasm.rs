use super::{MAX_SIMD64_LANES, Simd64, SimdLevel, canonical};
use crate::simd::Wasm128Token;
use core::arch::wasm32::*;

impl Simd64 for Wasm128Token {
    const LANES: usize = 2;
    const LEVEL: SimdLevel = SimdLevel::Wasm128;
    type F64s = v128;
    type Mask64 = v128;

    #[inline(always)]
    fn splat(self, value: f64) -> Self::F64s {
        f64x2_splat(value)
    }

    #[inline(always)]
    fn from_array(self, values: [f64; MAX_SIMD64_LANES]) -> Self::F64s {
        // SAFETY: The module requires SIMD128. The unaligned access fits the four-element array.
        unsafe { v128_load(values.as_ptr().cast()) }
    }

    #[inline(always)]
    fn to_array(self, a: Self::F64s) -> [f64; MAX_SIMD64_LANES] {
        // SAFETY: The module requires SIMD128. The unaligned access fits the four-element array.
        unsafe {
            let mut out = [0.; 4];
            v128_store(out.as_mut_ptr().cast(), a);
            out
        }
    }

    #[inline(always)]
    fn add(self, a: Self::F64s, b: Self::F64s) -> Self::F64s {
        f64x2_add(a, b)
    }

    #[inline(always)]
    fn sub(self, a: Self::F64s, b: Self::F64s) -> Self::F64s {
        f64x2_sub(a, b)
    }

    #[inline(always)]
    fn mul(self, a: Self::F64s, b: Self::F64s) -> Self::F64s {
        f64x2_mul(a, b)
    }

    #[inline(always)]
    fn div(self, a: Self::F64s, b: Self::F64s) -> Self::F64s {
        let result = f64x2_div(a, b);
        canonical(self, result)
    }

    #[inline(always)]
    fn sqrt(self, a: Self::F64s) -> Self::F64s {
        let result = f64x2_sqrt(a);
        canonical(self, result)
    }

    #[inline(always)]
    fn abs(self, a: Self::F64s) -> Self::F64s {
        f64x2_abs(a)
    }

    #[inline(always)]
    fn neg(self, a: Self::F64s) -> Self::F64s {
        f64x2_neg(a)
    }

    // Wasm pseudo-min/max keep the first operand on ties and unordered comparisons.
    // Reverse the operands to preserve b's exact zero sign or NaN payload in both cases.
    #[inline(always)]
    fn min(self, a: Self::F64s, b: Self::F64s) -> Self::F64s {
        f64x2_pmin(b, a)
    }

    #[inline(always)]
    fn max(self, a: Self::F64s, b: Self::F64s) -> Self::F64s {
        f64x2_pmax(b, a)
    }

    #[inline(always)]
    fn lt(self, a: Self::F64s, b: Self::F64s) -> Self::Mask64 {
        f64x2_lt(a, b)
    }

    #[inline(always)]
    fn le(self, a: Self::F64s, b: Self::F64s) -> Self::Mask64 {
        f64x2_le(a, b)
    }

    #[inline(always)]
    fn eq(self, a: Self::F64s, b: Self::F64s) -> Self::Mask64 {
        f64x2_eq(a, b)
    }

    #[inline(always)]
    fn select(self, m: Self::Mask64, a: Self::F64s, b: Self::F64s) -> Self::F64s {
        v128_bitselect(a, b, m)
    }

    #[inline(always)]
    fn bitmask(self, m: Self::Mask64) -> u32 {
        i64x2_bitmask(m) as u32
    }
}
