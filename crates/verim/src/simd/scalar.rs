//! Portable 4-lane scalar SIMD backend (`Scalar4Token`, 100% safe, Miri & oracle baseline).

use super::{Simd, Simd4, Simd4Ext, SimdLevel, sealed};
use crate::math::{abs_f32, max_f32, max_zero_f32, min_f32};

/// Zero-sized capability token for the portable 4-lane scalar backend.
#[derive(Copy, Clone, Debug, Default)]
pub struct Scalar4Token;

impl sealed::Sealed for Scalar4Token {}

/// 16-byte-aligned 4-lane `f32` scalar register.
#[repr(C, align(16))]
#[derive(Copy, Clone, Debug, Default, PartialEq)]
pub struct F32x4Scalar(pub [f32; 4]);

/// 16-byte-aligned 4-lane `u32` scalar register.
#[repr(C, align(16))]
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq)]
pub struct U32x4Scalar(pub [u32; 4]);

/// 16-byte-aligned 4-lane canonical mask (`0` or `u32::MAX` per lane).
#[repr(C, align(16))]
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq)]
pub struct Mask4Scalar(pub [u32; 4]);

#[inline(always)]
pub(crate) fn sqrt_f32_portable(x: f32) -> f32 {
    if x >= 0.0 {
        #[cfg(feature = "std")]
        {
            x.sqrt()
        }
        #[cfg(not(feature = "std"))]
        {
            // IEEE-754 exact single-precision square root in pure `#![no_std]` Rust using
            // bit-exact integer digit-by-digit extraction over the 24-bit significand + rounding bit.
            let bits = x.to_bits();
            if bits == 0 || bits == 0x8000_0000 {
                return x;
            }
            let exp = (bits >> 23) & 0xFF;
            if exp == 0xFF {
                return x; // Positive infinity.
            }
            let (mut m, mut e): (u64, i32) = if exp == 0 {
                // Subnormal: normalize leading 1 to bit 23.
                let frac = bits & 0x007F_FFFF;
                let shift = frac.leading_zeros() - 8;
                ((frac << shift) as u64, 1 - 127 - (shift as i32))
            } else {
                (
                    ((bits & 0x007F_FFFF) | 0x0080_0000) as u64,
                    (exp as i32) - 127,
                )
            };
            if (e & 1) != 0 {
                m <<= 1;
                e -= 1;
            }
            // Shift radicand so integer sqrt produces 26 bits (1 implicit + 23 mantissa + 1 round + 1 guard).
            let rad = m << 27;
            let mut q: u64 = 0;
            let mut rem: u64 = 0;
            let mut bit: i32 = 25;
            while bit >= 0 {
                let pair = (rad >> (2 * bit)) & 3;
                rem = (rem << 2) | pair;
                let cand = (q << 2) | 1;
                q <<= 1;
                if rem >= cand {
                    rem -= cand;
                    q |= 1;
                }
                bit -= 1;
            }
            // Sticky bit in LSB for exact round-to-nearest-even.
            let sticky = u64::from(rem != 0);
            let round_bit = (q >> 1) & 1;
            let guard_or_sticky = (q & 1) | sticky;
            let mut sig = (q >> 2) as u32;
            if round_bit != 0 && (guard_or_sticky != 0 || (sig & 1) != 0) {
                sig += 1;
            }
            let out_exp = ((e >> 1) + 127) as u32;
            if sig >= 0x0100_0000 {
                f32::from_bits(((out_exp + 1) << 23) | ((sig >> 1) & 0x007F_FFFF))
            } else {
                f32::from_bits((out_exp << 23) | (sig & 0x007F_FFFF))
            }
        }
    } else {
        super::canonical_nan_f32()
    }
}

impl Simd for Scalar4Token {
    const LANES: usize = 4;
    const LEVEL: SimdLevel = SimdLevel::Scalar4;

    type F32s = F32x4Scalar;
    type U32s = U32x4Scalar;
    type Mask = Mask4Scalar;

    #[inline(always)]
    fn splat_f32(self, value: f32) -> Self::F32s {
        F32x4Scalar([value; 4])
    }

    #[inline(always)]
    fn load_f32s(self, slice: &[f32]) -> Self::F32s {
        F32x4Scalar([slice[0], slice[1], slice[2], slice[3]])
    }

    #[inline(always)]
    fn store_f32s(self, v: Self::F32s, slice: &mut [f32]) {
        slice[..4].copy_from_slice(&v.0);
    }

    #[inline(always)]
    fn splat_u32(self, value: u32) -> Self::U32s {
        U32x4Scalar([value; 4])
    }

    #[inline(always)]
    fn load_u32s(self, slice: &[u32]) -> Self::U32s {
        U32x4Scalar([slice[0], slice[1], slice[2], slice[3]])
    }

    #[inline(always)]
    fn store_u32s(self, v: Self::U32s, slice: &mut [u32]) {
        slice[..4].copy_from_slice(&v.0);
    }

    #[inline(always)]
    fn f32_to_bits(self, v: Self::F32s) -> Self::U32s {
        U32x4Scalar([
            v.0[0].to_bits(),
            v.0[1].to_bits(),
            v.0[2].to_bits(),
            v.0[3].to_bits(),
        ])
    }

    #[inline(always)]
    fn bits_to_f32(self, v: Self::U32s) -> Self::F32s {
        F32x4Scalar([
            f32::from_bits(v.0[0]),
            f32::from_bits(v.0[1]),
            f32::from_bits(v.0[2]),
            f32::from_bits(v.0[3]),
        ])
    }

    #[inline(always)]
    fn add(self, a: Self::F32s, b: Self::F32s) -> Self::F32s {
        F32x4Scalar([
            a.0[0] + b.0[0],
            a.0[1] + b.0[1],
            a.0[2] + b.0[2],
            a.0[3] + b.0[3],
        ])
    }

    #[inline(always)]
    fn sub(self, a: Self::F32s, b: Self::F32s) -> Self::F32s {
        F32x4Scalar([
            a.0[0] - b.0[0],
            a.0[1] - b.0[1],
            a.0[2] - b.0[2],
            a.0[3] - b.0[3],
        ])
    }

    #[inline(always)]
    fn mul(self, a: Self::F32s, b: Self::F32s) -> Self::F32s {
        F32x4Scalar([
            a.0[0] * b.0[0],
            a.0[1] * b.0[1],
            a.0[2] * b.0[2],
            a.0[3] * b.0[3],
        ])
    }

    #[inline(always)]
    fn div(self, a: Self::F32s, b: Self::F32s) -> Self::F32s {
        F32x4Scalar([
            a.0[0] / b.0[0],
            a.0[1] / b.0[1],
            a.0[2] / b.0[2],
            a.0[3] / b.0[3],
        ])
    }

    #[inline(always)]
    fn sqrt(self, a: Self::F32s) -> Self::F32s {
        F32x4Scalar([
            sqrt_f32_portable(a.0[0]),
            sqrt_f32_portable(a.0[1]),
            sqrt_f32_portable(a.0[2]),
            sqrt_f32_portable(a.0[3]),
        ])
    }

    #[inline(always)]
    fn neg(self, a: Self::F32s) -> Self::F32s {
        F32x4Scalar([-a.0[0], -a.0[1], -a.0[2], -a.0[3]])
    }

    #[inline(always)]
    fn neg_if(self, m: Self::Mask, a: Self::F32s) -> Self::F32s {
        F32x4Scalar([
            f32::from_bits(a.0[0].to_bits() ^ (m.0[0] & 0x8000_0000)),
            f32::from_bits(a.0[1].to_bits() ^ (m.0[1] & 0x8000_0000)),
            f32::from_bits(a.0[2].to_bits() ^ (m.0[2] & 0x8000_0000)),
            f32::from_bits(a.0[3].to_bits() ^ (m.0[3] & 0x8000_0000)),
        ])
    }

    #[inline(always)]
    fn abs(self, a: Self::F32s) -> Self::F32s {
        F32x4Scalar([
            abs_f32(a.0[0]),
            abs_f32(a.0[1]),
            abs_f32(a.0[2]),
            abs_f32(a.0[3]),
        ])
    }

    #[inline(always)]
    fn min(self, a: Self::F32s, b: Self::F32s) -> Self::F32s {
        F32x4Scalar([
            min_f32(a.0[0], b.0[0]),
            min_f32(a.0[1], b.0[1]),
            min_f32(a.0[2], b.0[2]),
            min_f32(a.0[3], b.0[3]),
        ])
    }

    #[inline(always)]
    fn max(self, a: Self::F32s, b: Self::F32s) -> Self::F32s {
        F32x4Scalar([
            max_f32(a.0[0], b.0[0]),
            max_f32(a.0[1], b.0[1]),
            max_f32(a.0[2], b.0[2]),
            max_f32(a.0[3], b.0[3]),
        ])
    }

    #[inline(always)]
    fn max_zero(self, a: Self::F32s) -> Self::F32s {
        F32x4Scalar([
            max_zero_f32(a.0[0]),
            max_zero_f32(a.0[1]),
            max_zero_f32(a.0[2]),
            max_zero_f32(a.0[3]),
        ])
    }

    #[inline(always)]
    fn min_distinct(self, a: Self::F32s, b: Self::F32s) -> Self::F32s {
        self.min(a, b)
    }

    #[inline(always)]
    fn cmp_lt(self, a: Self::F32s, b: Self::F32s) -> Self::Mask {
        Mask4Scalar([
            if a.0[0] < b.0[0] { u32::MAX } else { 0 },
            if a.0[1] < b.0[1] { u32::MAX } else { 0 },
            if a.0[2] < b.0[2] { u32::MAX } else { 0 },
            if a.0[3] < b.0[3] { u32::MAX } else { 0 },
        ])
    }

    #[inline(always)]
    fn cmp_le(self, a: Self::F32s, b: Self::F32s) -> Self::Mask {
        Mask4Scalar([
            if a.0[0] <= b.0[0] { u32::MAX } else { 0 },
            if a.0[1] <= b.0[1] { u32::MAX } else { 0 },
            if a.0[2] <= b.0[2] { u32::MAX } else { 0 },
            if a.0[3] <= b.0[3] { u32::MAX } else { 0 },
        ])
    }

    #[inline(always)]
    fn cmp_gt(self, a: Self::F32s, b: Self::F32s) -> Self::Mask {
        Mask4Scalar([
            if a.0[0] > b.0[0] { u32::MAX } else { 0 },
            if a.0[1] > b.0[1] { u32::MAX } else { 0 },
            if a.0[2] > b.0[2] { u32::MAX } else { 0 },
            if a.0[3] > b.0[3] { u32::MAX } else { 0 },
        ])
    }

    #[inline(always)]
    fn cmp_ge(self, a: Self::F32s, b: Self::F32s) -> Self::Mask {
        Mask4Scalar([
            if a.0[0] >= b.0[0] { u32::MAX } else { 0 },
            if a.0[1] >= b.0[1] { u32::MAX } else { 0 },
            if a.0[2] >= b.0[2] { u32::MAX } else { 0 },
            if a.0[3] >= b.0[3] { u32::MAX } else { 0 },
        ])
    }

    #[inline(always)]
    fn cmp_eq(self, a: Self::F32s, b: Self::F32s) -> Self::Mask {
        Mask4Scalar([
            if a.0[0] == b.0[0] { u32::MAX } else { 0 },
            if a.0[1] == b.0[1] { u32::MAX } else { 0 },
            if a.0[2] == b.0[2] { u32::MAX } else { 0 },
            if a.0[3] == b.0[3] { u32::MAX } else { 0 },
        ])
    }

    #[inline(always)]
    fn mask_and(self, a: Self::Mask, b: Self::Mask) -> Self::Mask {
        Mask4Scalar([
            a.0[0] & b.0[0],
            a.0[1] & b.0[1],
            a.0[2] & b.0[2],
            a.0[3] & b.0[3],
        ])
    }

    #[inline(always)]
    fn mask_or(self, a: Self::Mask, b: Self::Mask) -> Self::Mask {
        Mask4Scalar([
            a.0[0] | b.0[0],
            a.0[1] | b.0[1],
            a.0[2] | b.0[2],
            a.0[3] | b.0[3],
        ])
    }

    #[inline(always)]
    fn mask_andnot(self, a: Self::Mask, b: Self::Mask) -> Self::Mask {
        Mask4Scalar([
            (!a.0[0]) & b.0[0],
            (!a.0[1]) & b.0[1],
            (!a.0[2]) & b.0[2],
            (!a.0[3]) & b.0[3],
        ])
    }

    #[inline(always)]
    fn mask_not(self, a: Self::Mask) -> Self::Mask {
        Mask4Scalar([!a.0[0], !a.0[1], !a.0[2], !a.0[3]])
    }

    #[inline(always)]
    fn bitmask(self, m: Self::Mask) -> u32 {
        (m.0[0] & 1) | ((m.0[1] & 1) << 1) | ((m.0[2] & 1) << 2) | ((m.0[3] & 1) << 3)
    }

    #[inline(always)]
    fn select(self, m: Self::Mask, if_true: Self::F32s, if_false: Self::F32s) -> Self::F32s {
        F32x4Scalar([
            if m.0[0] != 0 {
                if_true.0[0]
            } else {
                if_false.0[0]
            },
            if m.0[1] != 0 {
                if_true.0[1]
            } else {
                if_false.0[1]
            },
            if m.0[2] != 0 {
                if_true.0[2]
            } else {
                if_false.0[2]
            },
            if m.0[3] != 0 {
                if_true.0[3]
            } else {
                if_false.0[3]
            },
        ])
    }

    #[inline(always)]
    fn select_u32(self, m: Self::Mask, if_true: Self::U32s, if_false: Self::U32s) -> Self::U32s {
        U32x4Scalar([
            if m.0[0] != 0 {
                if_true.0[0]
            } else {
                if_false.0[0]
            },
            if m.0[1] != 0 {
                if_true.0[1]
            } else {
                if_false.0[1]
            },
            if m.0[2] != 0 {
                if_true.0[2]
            } else {
                if_false.0[2]
            },
            if m.0[3] != 0 {
                if_true.0[3]
            } else {
                if_false.0[3]
            },
        ])
    }

    #[inline(always)]
    fn bit_and_u32(self, a: Self::U32s, b: Self::U32s) -> Self::U32s {
        U32x4Scalar([
            a.0[0] & b.0[0],
            a.0[1] & b.0[1],
            a.0[2] & b.0[2],
            a.0[3] & b.0[3],
        ])
    }

    #[inline(always)]
    fn bit_or_u32(self, a: Self::U32s, b: Self::U32s) -> Self::U32s {
        U32x4Scalar([
            a.0[0] | b.0[0],
            a.0[1] | b.0[1],
            a.0[2] | b.0[2],
            a.0[3] | b.0[3],
        ])
    }

    #[inline(always)]
    fn bit_xor_u32(self, a: Self::U32s, b: Self::U32s) -> Self::U32s {
        U32x4Scalar([
            a.0[0] ^ b.0[0],
            a.0[1] ^ b.0[1],
            a.0[2] ^ b.0[2],
            a.0[3] ^ b.0[3],
        ])
    }

    #[inline(always)]
    fn add_u32(self, a: Self::U32s, b: Self::U32s) -> Self::U32s {
        U32x4Scalar([
            a.0[0].wrapping_add(b.0[0]),
            a.0[1].wrapping_add(b.0[1]),
            a.0[2].wrapping_add(b.0[2]),
            a.0[3].wrapping_add(b.0[3]),
        ])
    }

    #[inline(always)]
    fn sub_u32(self, a: Self::U32s, b: Self::U32s) -> Self::U32s {
        U32x4Scalar([
            a.0[0].wrapping_sub(b.0[0]),
            a.0[1].wrapping_sub(b.0[1]),
            a.0[2].wrapping_sub(b.0[2]),
            a.0[3].wrapping_sub(b.0[3]),
        ])
    }

    #[inline(always)]
    fn shl_u32<const N: i32>(self, a: Self::U32s) -> Self::U32s {
        const { assert!(N >= 0 && N < 32, "shl_u32 shift amount must be in 0..32") };
        let s = N as u32;
        U32x4Scalar([a.0[0] << s, a.0[1] << s, a.0[2] << s, a.0[3] << s])
    }

    #[inline(always)]
    fn shr_u32<const N: i32>(self, a: Self::U32s) -> Self::U32s {
        const { assert!(N >= 0 && N < 32, "shr_u32 shift amount must be in 0..32") };
        let s = N as u32;
        U32x4Scalar([a.0[0] >> s, a.0[1] >> s, a.0[2] >> s, a.0[3] >> s])
    }

    #[inline(always)]
    fn sar_i32<const N: i32>(self, a: Self::U32s) -> Self::U32s {
        const { assert!(N >= 0 && N < 32, "sar_i32 shift amount must be in 0..32") };
        let s = N as u32;
        U32x4Scalar([
            ((a.0[0] as i32) >> s) as u32,
            ((a.0[1] as i32) >> s) as u32,
            ((a.0[2] as i32) >> s) as u32,
            ((a.0[3] as i32) >> s) as u32,
        ])
    }

    #[inline(always)]
    fn i32_to_f32(self, a: Self::U32s) -> Self::F32s {
        F32x4Scalar([
            (a.0[0] as i32) as f32,
            (a.0[1] as i32) as f32,
            (a.0[2] as i32) as f32,
            (a.0[3] as i32) as f32,
        ])
    }

    #[inline(always)]
    fn cmp_eq_u32(self, a: Self::U32s, b: Self::U32s) -> Self::Mask {
        Mask4Scalar([
            if a.0[0] == b.0[0] { u32::MAX } else { 0 },
            if a.0[1] == b.0[1] { u32::MAX } else { 0 },
            if a.0[2] == b.0[2] { u32::MAX } else { 0 },
            if a.0[3] == b.0[3] { u32::MAX } else { 0 },
        ])
    }

    #[inline(always)]
    fn embed_index(self, positive_val: Self::F32s, base_index: u32) -> Self::F32s {
        let bits = self.f32_to_bits(positive_val);
        // Clear both sign bit (`-0.0 -> +0.0`) and low 7 mantissa bits.
        let cleared = self.bit_and_u32(bits, self.splat_u32(!0x8000_007F));
        let lanes = U32x4Scalar([
            base_index & 0x7F,
            base_index.wrapping_add(1) & 0x7F,
            base_index.wrapping_add(2) & 0x7F,
            base_index.wrapping_add(3) & 0x7F,
        ]);
        self.bits_to_f32(self.bit_or_u32(cleared, lanes))
    }

    #[inline(always)]
    fn min_index(self, embedded: Self::F32s) -> u32 {
        let m01 = min_f32(embedded.0[0], embedded.0[1]);
        let m23 = min_f32(embedded.0[2], embedded.0[3]);
        min_f32(m01, m23).to_bits() & 0x7F
    }

    #[inline(always)]
    fn horizontal_max_f32(self, v: Self::F32s) -> f32 {
        let m0 = max_f32(v.0[0], v.0[2]);
        let m1 = max_f32(v.0[1], v.0[3]);
        max_f32(m0, m1) + 0.0
    }
}

impl Simd4 for Scalar4Token {
    #[inline(always)]
    fn transpose_4x4(
        self,
        r0: Self::F32s,
        r1: Self::F32s,
        r2: Self::F32s,
        r3: Self::F32s,
    ) -> (Self::F32s, Self::F32s, Self::F32s, Self::F32s) {
        (
            F32x4Scalar([r0.0[0], r1.0[0], r2.0[0], r3.0[0]]),
            F32x4Scalar([r0.0[1], r1.0[1], r2.0[1], r3.0[1]]),
            F32x4Scalar([r0.0[2], r1.0[2], r2.0[2], r3.0[2]]),
            F32x4Scalar([r0.0[3], r1.0[3], r2.0[3], r3.0[3]]),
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
        let mut mask = 0u32;
        for l in 0..4 {
            if lo[0][l] <= max[0]
                && hi[0][l] >= min[0]
                && lo[1][l] <= max[1]
                && hi[1][l] >= min[1]
                && lo[2][l] <= max[2]
                && hi[2][l] >= min[2]
            {
                mask |= 1 << l;
            }
        }
        mask
    }

    #[inline(always)]
    fn load_u16x4_f32(&self, v: &[u16; 4]) -> Self::F32s {
        F32x4Scalar([
            f32::from(v[0]),
            f32::from(v[1]),
            f32::from(v[2]),
            f32::from(v[3]),
        ])
    }
}

impl Simd4Ext for Scalar4Token {
    #[inline(always)]
    fn splat_lane<const LANE: usize>(self, a: Self::F32s) -> Self::F32s {
        const { assert!(LANE < 4, "splat_lane index must be in 0..4") };
        F32x4Scalar([a.0[LANE]; 4])
    }

    #[inline(always)]
    fn swizzle_zzxx(self, a: Self::F32s) -> Self::F32s {
        F32x4Scalar([a.0[2], a.0[2], a.0[0], a.0[0]])
    }

    #[inline(always)]
    fn swizzle_wwyy(self, a: Self::F32s) -> Self::F32s {
        F32x4Scalar([a.0[3], a.0[3], a.0[1], a.0[1]])
    }

    #[inline(always)]
    fn swizzle_yxwz(self, a: Self::F32s) -> Self::F32s {
        F32x4Scalar([a.0[1], a.0[0], a.0[3], a.0[2]])
    }

    #[inline(always)]
    fn swizzle_zwxy(self, a: Self::F32s) -> Self::F32s {
        F32x4Scalar([a.0[2], a.0[3], a.0[0], a.0[1]])
    }

    #[inline(always)]
    fn lane0(self, a: Self::F32s) -> f32 {
        a.0[0]
    }
}
