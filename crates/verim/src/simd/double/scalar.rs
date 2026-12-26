use super::{MAX_SIMD64_LANES, Simd64, SimdLevel, canonical, sealed};
/// Portable two-lane binary64 reference and Miri fallback.
#[derive(Clone, Copy, Debug, Default)]
pub struct Scalar2Token;
impl sealed::Sealed for Scalar2Token {}

impl Simd64 for Scalar2Token {
    const LANES: usize = 2;
    const LEVEL: SimdLevel = SimdLevel::Scalar4;
    type F64s = [f64; 2];
    type Mask64 = [bool; 2];

    #[inline(always)]
    fn splat(self, value: f64) -> Self::F64s {
        [value; 2]
    }

    #[inline(always)]
    fn from_array(self, values: [f64; MAX_SIMD64_LANES]) -> Self::F64s {
        [values[0], values[1]]
    }

    #[inline(always)]
    fn to_array(self, a: Self::F64s) -> [f64; MAX_SIMD64_LANES] {
        [a[0], a[1], 0., 0.]
    }

    #[inline(always)]
    fn add(self, a: Self::F64s, b: Self::F64s) -> Self::F64s {
        [a[0] + b[0], a[1] + b[1]]
    }

    #[inline(always)]
    fn sub(self, a: Self::F64s, b: Self::F64s) -> Self::F64s {
        [a[0] - b[0], a[1] - b[1]]
    }

    #[inline(always)]
    fn mul(self, a: Self::F64s, b: Self::F64s) -> Self::F64s {
        [a[0] * b[0], a[1] * b[1]]
    }

    #[inline(always)]
    fn div(self, a: Self::F64s, b: Self::F64s) -> Self::F64s {
        let result = [a[0] / b[0], a[1] / b[1]];
        canonical(self, result)
    }

    #[inline(always)]
    fn sqrt(self, a: Self::F64s) -> Self::F64s {
        a.map(|x| {
            if x >= 0.0 {
                #[cfg(feature = "std")]
                {
                    x.sqrt()
                }
                #[cfg(not(feature = "std"))]
                {
                    crate::sqrt_f64(x)
                }
            } else {
                super::canonical_nan_f64()
            }
        })
    }

    #[inline(always)]
    fn abs(self, a: Self::F64s) -> Self::F64s {
        a.map(crate::abs_f64)
    }

    #[inline(always)]
    fn neg(self, a: Self::F64s) -> Self::F64s {
        a.map(|x| -x)
    }

    #[inline(always)]
    fn lt(self, a: Self::F64s, b: Self::F64s) -> Self::Mask64 {
        [a[0] < b[0], a[1] < b[1]]
    }

    #[inline(always)]
    fn le(self, a: Self::F64s, b: Self::F64s) -> Self::Mask64 {
        [a[0] <= b[0], a[1] <= b[1]]
    }

    #[inline(always)]
    fn eq(self, a: Self::F64s, b: Self::F64s) -> Self::Mask64 {
        [a[0] == b[0], a[1] == b[1]]
    }

    #[inline(always)]
    fn select(self, m: Self::Mask64, a: Self::F64s, b: Self::F64s) -> Self::F64s {
        core::array::from_fn(|i| if m[i] { a[i] } else { b[i] })
    }

    #[inline(always)]
    fn bitmask(self, m: Self::Mask64) -> u32 {
        u32::from(m[0]) | (u32::from(m[1]) << 1)
    }
}
