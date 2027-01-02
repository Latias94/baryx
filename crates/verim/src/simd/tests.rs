//! In-process bit-exact differential verification across all compiled SIMD backends.

use super::{
    MAX_SIMD_LANES, Simd, Simd4, Simd4Dispatch, SimdDispatch, SimdLevel, SimdMode, SliceTooShort,
    dispatch_simd, dispatch_simd4, native_test_levels,
};
use crate::fp_guard::DeterministicFpGuard;

struct FullOpKernel<'a> {
    a: &'a [f32; 8],
    b: &'a [f32; 8],
    c: &'a [f32; 8],
}

#[derive(Debug, PartialEq, Eq)]
struct KernelTrace {
    add_bits: [u32; 8],
    sub_bits: [u32; 8],
    mul_bits: [u32; 8],
    div_bits: [u32; 8],
    sqrt_bits: [u32; 8],
    mul_add_bits: [u32; 8],
    neg_bits: [u32; 8],
    abs_bits: [u32; 8],
    canon_bits: [u32; 8],
    flush_bits: [u32; 8],
    min_bits: [u32; 8],
    max_bits: [u32; 8],
    max_zero_bits: [u32; 8],
    select_bits: [u32; 8],
    rne_f_bits: [u32; 8],
    rne_i_bits: [u32; 8],
    bitmask_lt: u32,
    winning_sat_index: u32,
}

impl SimdDispatch for FullOpKernel<'_> {
    type Output = KernelTrace;

    #[inline(always)]
    fn call<S: Simd>(self, s: S) -> Self::Output {
        let mut out = KernelTrace {
            add_bits: [0; 8],
            sub_bits: [0; 8],
            mul_bits: [0; 8],
            div_bits: [0; 8],
            sqrt_bits: [0; 8],
            mul_add_bits: [0; 8],
            neg_bits: [0; 8],
            abs_bits: [0; 8],
            canon_bits: [0; 8],
            flush_bits: [0; 8],
            min_bits: [0; 8],
            max_bits: [0; 8],
            max_zero_bits: [0; 8],
            select_bits: [0; 8],
            rne_f_bits: [0; 8],
            rne_i_bits: [0; 8],
            bitmask_lt: 0,
            winning_sat_index: 0,
        };

        let mut best_sat = f32::INFINITY;
        let mut offset = 0usize;
        while offset < 8 {
            let va = s.load_f32s(&self.a[offset..]);
            let vb = s.load_f32s(&self.b[offset..]);
            let vc = s.load_f32s(&self.c[offset..]);

            s.store_u32s(s.f32_to_bits(s.add(va, vb)), &mut out.add_bits[offset..]);
            s.store_u32s(s.f32_to_bits(s.sub(va, vb)), &mut out.sub_bits[offset..]);
            s.store_u32s(s.f32_to_bits(s.mul(va, vb)), &mut out.mul_bits[offset..]);
            s.store_u32s(s.f32_to_bits(s.div(va, vc)), &mut out.div_bits[offset..]);
            s.store_u32s(
                s.f32_to_bits(s.sqrt(s.abs(va))),
                &mut out.sqrt_bits[offset..],
            );
            s.store_u32s(
                s.f32_to_bits(s.mul_add(va, vb, vc)),
                &mut out.mul_add_bits[offset..],
            );
            s.store_u32s(s.f32_to_bits(s.neg(va)), &mut out.neg_bits[offset..]);
            s.store_u32s(s.f32_to_bits(s.abs(va)), &mut out.abs_bits[offset..]);
            s.store_u32s(
                s.f32_to_bits(s.canonicalize_zero(va)),
                &mut out.canon_bits[offset..],
            );
            s.store_u32s(
                s.f32_to_bits(s.flush_subnormal(va)),
                &mut out.flush_bits[offset..],
            );
            s.store_u32s(s.f32_to_bits(s.min(va, vb)), &mut out.min_bits[offset..]);
            s.store_u32s(s.f32_to_bits(s.max(va, vb)), &mut out.max_bits[offset..]);
            s.store_u32s(
                s.f32_to_bits(s.max_zero(va)),
                &mut out.max_zero_bits[offset..],
            );

            let lt = s.cmp_lt(va, vb);
            out.bitmask_lt |= s.bitmask(lt) << (offset as u32);
            s.store_u32s(
                s.f32_to_bits(s.select(lt, va, vc)),
                &mut out.select_bits[offset..],
            );

            let (rf, ri) = s.round_rne_magic(vc);
            s.store_u32s(s.f32_to_bits(rf), &mut out.rne_f_bits[offset..]);
            s.store_u32s(ri, &mut out.rne_i_bits[offset..]);

            // Width-invariant 7-bit embedded index SAT support reduction across chunks of `S::LANES`.
            let pos = s.add(s.abs(vc), s.splat_f32(1.0));
            let embedded = s.embed_index(pos, offset as u32);
            let chunk_winner = s.min_index(embedded);
            let mut tmp = [0.0f32; 8];
            s.store_f32s(embedded, &mut tmp[..S::LANES]);
            let winner_val = tmp[(chunk_winner as usize) - offset];
            if winner_val < best_sat {
                best_sat = winner_val;
                out.winning_sat_index = chunk_winner;
            }

            offset += S::LANES;
        }
        out
    }
}

#[test]
fn all_compiled_simd_backends_are_bit_exact() {
    let _guard = DeterministicFpGuard::enter();

    let a = [
        -0.0_f32,
        0.0_f32,
        -1.0e-30_f32,
        1.5_f32,
        -3.75_f32,
        f32::NAN,
        1024.125_f32,
        -0.0_f32,
    ];
    let b = [
        0.0_f32,
        -0.0_f32,
        2.0_f32,
        1.5_f32,
        -2.25_f32,
        4.0_f32,
        -1024.125_f32,
        -0.0_f32,
    ];
    let c = [
        2.5_f32, -2.5_f32, 3.5_f32, -3.5_f32, 0.125_f32, -7.25_f32, 0.0625_f32, 9.75_f32,
    ];

    let baseline = dispatch_simd(
        SimdLevel::Scalar4,
        FullOpKernel {
            a: &a,
            b: &b,
            c: &c,
        },
    );
    assert_eq!(baseline.winning_sat_index, 6);
    // Ties-to-even verification: +2.5 -> 2, -2.5 -> -2, +3.5 -> 4, -3.5 -> -4.
    assert_eq!(baseline.rne_i_bits[0] as i32, 2);
    assert_eq!(baseline.rne_i_bits[1] as i32, -2);
    assert_eq!(baseline.rne_i_bits[2] as i32, 4);
    assert_eq!(baseline.rne_i_bits[3] as i32, -4);

    for level in native_test_levels() {
        let got = dispatch_simd(
            level,
            FullOpKernel {
                a: &a,
                b: &b,
                c: &c,
            },
        );
        assert_eq!(
            got, baseline,
            "SIMD backend {level:?} diverged from Scalar4"
        );
    }
}

struct TransposeKernel([[f32; 4]; 4]);

impl Simd4Dispatch for TransposeKernel {
    type Output = [[u32; 4]; 4];

    #[inline(always)]
    fn call<S: Simd4>(self, s: S) -> Self::Output {
        let (c0, c1, c2, c3) = s.transpose_4x4(
            s.load_f32s(&self.0[0]),
            s.load_f32s(&self.0[1]),
            s.load_f32s(&self.0[2]),
            s.load_f32s(&self.0[3]),
        );
        let mut out = [[0u32; 4]; 4];
        s.store_u32s(s.f32_to_bits(c0), &mut out[0]);
        s.store_u32s(s.f32_to_bits(c1), &mut out[1]);
        s.store_u32s(s.f32_to_bits(c2), &mut out[2]);
        s.store_u32s(s.f32_to_bits(c3), &mut out[3]);
        out
    }
}

#[test]
fn transpose_4x4_matches_between_scalar_and_wide4() {
    let rows = [
        [1.0, 2.0, 3.0, 4.0],
        [5.0, 6.0, 7.0, 8.0],
        [9.0, 10.0, 11.0, 12.0],
        [13.0, 14.0, 15.0, -0.0],
    ];
    let scalar = dispatch_simd4(SimdMode::Scalar4, TransposeKernel(rows));
    let wide4 = dispatch_simd4(SimdMode::Wide4, TransposeKernel(rows));
    assert_eq!(scalar, wide4);
    assert_eq!(f32::from_bits(wide4[0][2]), 9.0);
    assert_eq!(wide4[3][3], (-0.0_f32).to_bits());
}

#[test]
fn simd4_ext_swizzles_match_scalar_bit_for_bit() {
    use super::{Scalar4Token, Simd4Ext};
    fn eval<S: Simd4Ext>(s: S, input: [f32; 4]) -> ([[u32; 4]; 8], u32) {
        let v = s.load_f32s(&input);
        let ops = [
            s.splat_lane::<0>(v),
            s.splat_lane::<1>(v),
            s.splat_lane::<2>(v),
            s.splat_lane::<3>(v),
            s.swizzle_zzxx(v),
            s.swizzle_wwyy(v),
            s.swizzle_yxwz(v),
            s.swizzle_zwxy(v),
        ];
        let mut out = [[0u32; 4]; 8];
        for (dst, reg) in out.iter_mut().zip(ops) {
            s.store_u32s(s.f32_to_bits(reg), dst);
        }
        (out, s.lane0(v).to_bits())
    }

    let sample = [-0.0_f32, 1.5, -2.25, f32::from_bits(1)];
    let expected = eval(Scalar4Token, sample);
    assert_eq!(
        expected.0[4],
        [sample[2], sample[2], sample[0], sample[0]].map(f32::to_bits)
    );
    assert_eq!(
        expected.0[5],
        [sample[3], sample[3], sample[1], sample[1]].map(f32::to_bits)
    );
    assert_eq!(
        expected.0[6],
        [sample[1], sample[0], sample[3], sample[2]].map(f32::to_bits)
    );
    assert_eq!(
        expected.0[7],
        [sample[2], sample[3], sample[0], sample[1]].map(f32::to_bits)
    );
    assert_eq!(expected.1, (-0.0_f32).to_bits());

    #[cfg(all(target_arch = "x86_64", target_feature = "sse2", not(miri)))]
    assert_eq!(eval(super::Sse2Token, sample), expected);
    #[cfg(all(target_arch = "aarch64", target_feature = "neon", not(miri)))]
    assert_eq!(eval(super::NeonToken, sample), expected);
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128", not(miri)))]
    assert_eq!(eval(super::Wasm128Token, sample), expected);
}

#[test]
fn sqrt_f32_nonneg_matches_sqrt_f32_on_all_nonneg_boundaries() {
    for x in [
        0.0_f32,
        -0.0,
        f32::from_bits(1),
        f32::from_bits(0x007f_ffff),
        f32::MIN_POSITIVE,
        crate::SUBNORMAL_FLUSH_THRESHOLD,
        0.25,
        0.5,
        1.0,
        2.0,
        1024.0,
        f32::MAX,
        f32::INFINITY,
    ] {
        assert_eq!(
            super::sqrt_f32_nonneg(x).to_bits(),
            crate::sqrt_f32(x).to_bits(),
            "x={x:?}"
        );
    }
}

#[test]
fn binary64_square_root_matches_integer_rounding_and_canonical_bits() {
    let _guard = DeterministicFpGuard::enter();
    let check = |x: f64| {
        let x = core::hint::black_box(x);
        let expected = super::double::sqrt_f64_portable(x).to_bits();
        if x >= 0.0 {
            assert_eq!(super::sqrt_f64_nonneg(x).to_bits(), expected, "{x:e}");
        } else {
            assert_eq!(expected, 0x7ff8_0000_0000_0000);
        }
        assert_eq!(super::sqrt_f64_fast(x).to_bits(), expected, "{x:e}");
        assert_eq!(crate::sqrt_f64(x).to_bits(), expected, "{x:e}");
    };
    for x in [
        0.0,
        -0.0,
        f64::from_bits(1),
        f64::from_bits(f64::MIN_POSITIVE.to_bits() - 1),
        f64::MIN_POSITIVE,
        1.0,
        2.0,
        f64::MAX,
        f64::INFINITY,
        f64::NEG_INFINITY,
        -1.0,
        -0.0001,
        -f64::from_bits(1),
        f64::from_bits(0x7ff8_0000_0000_1234),
        f64::from_bits(0xfff8_0000_0000_1234),
        f64::from_bits(0x7ff0_0000_0000_0001),
        f64::from_bits(0xfff0_0000_0000_0001),
    ] {
        check(x);
    }
    for exponent in 1..0x7ff_u64 {
        let bits = exponent << 52;
        for edge in [bits - 1, bits, bits + 1] {
            check(f64::from_bits(edge));
        }
    }
    let mut bits = 0xd3c7_45d9_5a82_152d_u64;
    for _ in 0..65_536 {
        bits ^= bits << 13;
        bits ^= bits >> 7;
        bits ^= bits << 17;
        check(f64::from_bits(bits));
    }
}

#[test]
fn mat4_vector_product_canonicalizes_only_nan_lanes() {
    use crate::{Mat4, Vec4};
    let bits = |v: Vec4| [v.x, v.y, v.z, v.w].map(f32::to_bits);
    let check = |m: Mat4, v: Vec4, expected: Vec4| {
        let v = core::hint::black_box(v);
        assert_eq!(bits(m * v), bits(expected));
        assert_eq!(
            bits(Mat4::mul_vec4_with(super::Scalar4Token, m, v)),
            bits(expected)
        );
    };
    let v = Vec4::new(2.0, -2.0, 1.0, 1.0);
    check(Mat4::IDENTITY, v, v);
    let m = Mat4::from_cols(
        Vec4::new(f32::MAX, f32::MAX, -0.0, 1.0),
        Vec4::new(f32::MAX, 0.0, 0.0, 3.0),
        Vec4::new(0.0, 0.0, -0.0, 4.0),
        Vec4::new(0.0, 0.0, -0.0, 5.0),
    );
    check(m, v, Vec4::new(f32::NAN, f32::INFINITY, -0.0, 5.0));
    for nan in [f32::from_bits(0xffc0_1234), f32::from_bits(0x7f80_0001)] {
        let mut m = Mat4::IDENTITY;
        m.z_axis.y = nan;
        check(m, v, Vec4::new(v.x, f32::NAN, v.z, v.w));
        check(Mat4::IDENTITY, Vec4::splat(nan), Vec4::splat(f32::NAN));
    }
}

#[test]
fn mat4_mul_single_nan_and_opposite_inf_canonicalization_matches_scalar() {
    use super::Scalar4Token;
    use crate::math::{Mat4, Vec4};
    let bits = |m: Mat4| m.to_cols_array().map(f32::to_bits);
    let base = Mat4::IDENTITY;
    for lane in 0..16 {
        let mut arr = Mat4::IDENTITY.to_cols_array();
        arr[lane] = f32::from_bits(0xffc0_1234);
        let with_nan = Mat4::from_cols_array(&arr);
        let prod = with_nan * base;
        assert_eq!(
            bits(prod),
            bits(Mat4::mul_mat4_with(Scalar4Token, with_nan, base))
        );
        assert_eq!(prod.to_cols_array()[lane].to_bits(), f32::NAN.to_bits());
    }
    // Opposite infinities produced by finite overflow across different columns trigger the cold
    // NaN check via `(+inf) + (-inf)` and must preserve `+/-inf` and `-0.0` unchanged.
    let a = Mat4::from_cols(
        Vec4::new(f32::MAX, -0.0, 1.0, 2.0),
        Vec4::new(f32::MAX, 0.0, 3.0, 4.0),
        Vec4::Z,
        Vec4::W,
    );
    let b = Mat4::from_cols(
        Vec4::new(2.0, -0.0, -0.0, -0.0),
        Vec4::new(0.0, -2.0, 0.0, 0.0),
        Vec4::Z,
        Vec4::W,
    );
    let prod = a * b;
    assert_eq!(bits(prod), bits(Mat4::mul_mat4_with(Scalar4Token, a, b)));
    assert_eq!(prod.x_axis.x, f32::INFINITY);
    assert_eq!(prod.y_axis.x, f32::NEG_INFINITY);
    assert_eq!(prod.x_axis.y.to_bits(), (-0.0_f32).to_bits());
}

struct CheckedSqrt;

impl SimdDispatch for CheckedSqrt {
    type Output = ();

    #[inline(always)]
    fn call<S: Simd>(self, s: S) {
        let input = [
            0.0,
            -0.0,
            4.0,
            f32::from_bits(1),
            f32::INFINITY,
            -1.0,
            f32::NAN,
            f32::from_bits(0xff80_0123),
        ];
        let expected = [
            0.0,
            -0.0,
            2.0,
            f32::from_bits(0x1a35_04f3),
            f32::INFINITY,
            f32::NAN,
            f32::NAN,
            f32::NAN,
        ];
        let mut dst = [42.0; 9];
        for n in 0..S::LANES {
            let mut words = [42u32; 9];
            assert!(matches!(s.try_load_u32s(&words[..n]), Err(SliceTooShort)));
            assert_eq!(
                s.try_store_u32s(s.splat_u32(0), &mut words[..n]),
                Err(SliceTooShort)
            );
            assert_eq!(words, [42; 9]);
            let bits = [u32::MAX, 0, 1, 1 << 31, 2, 3, 4, 5];
            s.try_store_u32s(s.try_load_u32s(&bits).unwrap(), &mut words[1..])
                .unwrap();
            assert_eq!(&words[1..=S::LANES], &bits[..S::LANES]);
            assert!(matches!(s.try_load_f32s(&input[..n]), Err(SliceTooShort)));
            assert_eq!(
                s.try_store_f32s(s.splat_f32(0.0), &mut dst[..n]),
                Err(SliceTooShort)
            );
            assert_eq!(dst, [42.0; 9]);
        }
        for off in (0..8).step_by(S::LANES) {
            let v = s.try_load_f32s(&input[off..]).unwrap();
            s.try_store_f32s(s.sqrt(v), &mut dst[off..]).unwrap();
        }
        assert_eq!(dst[8], 42.0);
        for i in 0..8 {
            assert_eq!(
                dst[i].to_bits(),
                expected[i].to_bits(),
                "{:?} lane {i}",
                S::LEVEL
            );
        }
    }
}

#[test]
fn checked_slice_access_and_sqrt_edge_cases() {
    let _guard = DeterministicFpGuard::enter();
    for mode in [SimdMode::Scalar4, SimdMode::Wide4, SimdMode::Auto] {
        dispatch_simd(SimdLevel::resolve(mode), CheckedSqrt);
    }
}

struct AnimationPrimitives;

impl SimdDispatch for AnimationPrimitives {
    type Output = ([u32; 8], [u32; 8], [u32; 8], [u32; 8], [u32; 8]);

    #[inline(always)]
    fn call<S: Simd>(self, s: S) -> Self::Output {
        let raw_i32: [u32; 8] = [
            0,
            1,
            (-1_i32) as u32,
            (-511_i32) as u32,
            511,
            (1_i32 << 24) as u32,
            i32::MIN as u32,
            i32::MAX as u32,
        ];
        // Pack 10-bit signed codes in low bits to exercise `(x << 22) >> 22` sign extension.
        let packed_10bit: [u32; 8] = [0, 1, 511, 512, 1023, 768, 255, 1000];
        let floats: [f32; 8] = [
            0.0,
            -0.0,
            1.5,
            -2.5,
            f32::INFINITY,
            f32::NEG_INFINITY,
            42.0,
            -0.25,
        ];
        let cond_lhs: [f32; 8] = [-1.0, 1.0, -0.5, 0.5, -2.0, 2.0, -0.1, 0.1];

        let mut f_out = [0u32; 8];
        let mut sar0_out = [0u32; 8];
        let mut sar22_out = [0u32; 8];
        let mut sar31_out = [0u32; 8];
        let mut neg_if_out = [0u32; 8];

        let mut off = 0;
        while off < 8 {
            let vi = s.load_u32s(&raw_i32[off..]);
            s.store_u32s(s.f32_to_bits(s.i32_to_f32(vi)), &mut f_out[off..]);
            s.store_u32s(s.sar_i32::<0>(vi), &mut sar0_out[off..]);
            s.store_u32s(s.sar_i32::<31>(vi), &mut sar31_out[off..]);

            let vp = s.load_u32s(&packed_10bit[off..]);
            let ext = s.sar_i32::<22>(s.shl_u32::<22>(vp));
            s.store_u32s(ext, &mut sar22_out[off..]);

            let vf = s.load_f32s(&floats[off..]);
            let mask = s.cmp_lt(s.load_f32s(&cond_lhs[off..]), s.splat_f32(0.0));
            s.store_u32s(s.f32_to_bits(s.neg_if(mask, vf)), &mut neg_if_out[off..]);
            off += S::LANES;
        }

        (f_out, sar0_out, sar22_out, sar31_out, neg_if_out)
    }
}

#[test]
fn i32_to_f32_sar_i32_and_neg_if_match_scalar_bit_for_bit() {
    let _guard = DeterministicFpGuard::enter();
    let expected = dispatch_simd(SimdLevel::Scalar4, AnimationPrimitives);
    // Sanity-check sign extension of 10-bit 512 -> -512 and 1023 -> -1.
    assert_eq!(expected.2[3] as i32, -512);
    assert_eq!(expected.2[4] as i32, -1);
    // Sanity-check neg_if flips +0.0 -> -0.0 when mask is true and leaves -0.0 unchanged when false.
    assert_eq!(expected.4[0], (-0.0_f32).to_bits());
    assert_eq!(expected.4[1], (-0.0_f32).to_bits());

    for level in native_test_levels() {
        let actual = dispatch_simd(level, AnimationPrimitives);
        assert_eq!(actual, expected, "{level:?} diverged from Scalar4");
    }
}

struct FiniteAndTailMasks;

impl SimdDispatch for FiniteAndTailMasks {
    type Output = ([u32; 8], [u32; 11]);

    #[inline(always)]
    fn call<S: Simd>(self, s: S) -> Self::Output {
        let vals: [f32; 8] = [
            0.0,
            -0.0,
            f32::from_bits(1),
            -f32::MAX,
            f32::INFINITY,
            f32::NEG_INFINITY,
            f32::NAN,
            f32::from_bits(0xff80_0123),
        ];
        let mut finite_lanes = [0u32; 8];
        let mut off = 0;
        while off < 8 {
            let v = s.load_f32s(&vals[off..]);
            let m = s.is_finite(v);
            let flags = s.select_u32(m, s.splat_u32(1), s.splat_u32(0));
            s.store_u32s(flags, &mut finite_lanes[off..]);
            off += S::LANES;
        }
        let mut tail_masks = [0u32; 11];
        for (idx, count) in [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, usize::MAX]
            .into_iter()
            .enumerate()
        {
            let expected_bits = if count >= S::LANES {
                (1u32 << S::LANES) - 1
            } else {
                (1u32 << count) - 1
            };
            let actual = s.bitmask(s.active_lanes_mask(count));
            assert_eq!(actual, expected_bits, "{:?} count={count}", S::LEVEL);
            tail_masks[idx] = actual;
        }
        (finite_lanes, tail_masks)
    }
}

#[test]
fn is_finite_and_active_lanes_mask_match_contract() {
    let _guard = DeterministicFpGuard::enter();
    let (expected_finite, _) = dispatch_simd(SimdLevel::Scalar4, FiniteAndTailMasks);
    assert_eq!(expected_finite, [1, 1, 1, 1, 0, 0, 0, 0]);
    for level in native_test_levels() {
        let (actual_finite, _) = dispatch_simd(level, FiniteAndTailMasks);
        assert_eq!(actual_finite, expected_finite, "{level:?}");
    }
}

#[test]
fn mat4_pairwise_products_and_cofactors_match_scalar_bits() {
    use super::Scalar4Token;
    use crate::math::{Mat4, Vec3, Vec4};
    let _guard = DeterministicFpGuard::enter();
    let bits = |m: Mat4| m.to_cols_array().map(f32::to_bits);
    let mut seed = 0xab57_0081_u32;
    let mut matrix = || {
        Mat4::from_cols_array(&core::array::from_fn(|i| {
            seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            let value = (seed as i32 as f32) * (1.0 / 2_147_483_648.0);
            if i % 5 == 0 { value + 5.0 } else { value }
        }))
    };
    for _ in 0..if cfg!(miri) { 4 } else { 1024 } {
        let (a, b) = (matrix(), matrix());
        let product = a * b;
        assert_eq!(bits(product), bits(a.mul_mat4(b)));
        assert_eq!(bits(product), bits(Mat4::mul_mat4_with(Scalar4Token, a, b)));
        assert_eq!(
            [
                (a * b.x_axis).x,
                (a * b.x_axis).y,
                (a * b.x_axis).z,
                (a * b.x_axis).w,
            ]
            .map(f32::to_bits),
            [
                product.x_axis.x,
                product.x_axis.y,
                product.x_axis.z,
                product.x_axis.w,
            ]
            .map(f32::to_bits)
        );
        let (lhs, rhs) = (a.to_cols_array(), b.to_cols_array());
        for (i, got) in product.to_cols_array().into_iter().enumerate() {
            let term = |k: usize| lhs[4 * k + i % 4] * rhs[i / 4 * 4 + k];
            let expected = (term(0) + term(1)) + (term(2) + term(3));
            assert_eq!(got.to_bits(), expected.to_bits());
        }
        let inv = a.inverse_or_zero();
        assert_eq!(bits(inv), bits(Mat4::inverse_with(Scalar4Token, a)));
        for product in [a * inv, inv * a] {
            for (v, e) in product
                .to_cols_array()
                .into_iter()
                .zip(Mat4::IDENTITY.to_cols_array())
            {
                assert!(crate::abs_f32(v - e) < 1.0e-6);
            }
        }
    }
    let huge = Mat4::from_cols_array(&[f32::MAX; 16]);
    let mixed = Mat4::from_cols_array(&[
        2.0, -2.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
    ]);
    assert_eq!((huge * mixed).x_axis.x.to_bits(), f32::NAN.to_bits());
    assert_eq!(
        bits(huge * mixed),
        bits(Mat4::mul_mat4_with(Scalar4Token, huge, mixed))
    );
    for m in [
        Mat4::ZERO,
        Mat4::IDENTITY,
        Mat4::from_cols(Vec4::X, Vec4::X, Vec4::Z, Vec4::W),
        Mat4::from_scale(Vec3::splat(1.0e-32)),
        Mat4::from_scale(Vec3::splat(1.0e32)),
        Mat4::from_scale(Vec3::new(1.0e-25, 1.0e-25, 1.0e30)),
        Mat4::from_scale(Vec3::splat(f32::INFINITY)),
        Mat4::from_scale(Vec3::splat(f32::NAN)),
    ] {
        assert_eq!(bits(m.inverse_or_zero()), bits(m.inverse_or_zero_f64()));
    }
}

#[derive(Clone, Copy)]
struct Powers([f32; 8], [f32; 8]);

impl SimdDispatch for Powers {
    type Output = [u32; 8];
    #[inline(always)]
    fn call<S: Simd>(self, s: S) -> Self::Output {
        let mut out = [0; 8];
        for i in (0..8).step_by(S::LANES) {
            let r = crate::powf_simd(s, s.load_f32s(&self.0[i..]), s.load_f32s(&self.1[i..]));
            s.store_u32s(s.f32_to_bits(r), &mut out[i..]);
        }
        out
    }
}

#[test]
fn powf_simd_matches_scalar_in_mixed_lanes() {
    let _guard = DeterministicFpGuard::enter();
    let check = |p: Powers| {
        let expected = core::array::from_fn(|i| crate::powf(p.0[i], p.1[i]).to_bits());
        for level in core::iter::once(SimdLevel::Scalar4).chain(native_test_levels()) {
            assert_eq!(
                dispatch_simd(level, p),
                expected,
                "{level:?} {:?} {:?}",
                p.0,
                p.1
            );
        }
    };
    let bases = [
        -0.0,
        0.0,
        -2.0,
        -1.0,
        1.0,
        f32::NEG_INFINITY,
        f32::INFINITY,
        f32::NAN,
    ];
    for y in [
        -0.0,
        0.0,
        -3.0,
        0.5,
        2.0,
        3.0,
        16_777_215.0,
        16_777_216.0,
        f32::INFINITY,
        f32::NEG_INFINITY,
        f32::NAN,
    ] {
        check(Powers(bases, [y; 8]));
    }
    let bases = [
        f32::from_bits(1),
        f32::MIN_POSITIVE,
        crate::next_down_f32(1.0),
        crate::next_up_f32(1.0),
        f32::from_bits(0x3fb5_04f3),
        f32::from_bits(0x3fb5_04f4),
        2.0,
        f32::MAX,
    ];
    for y in [
        -f32::MAX,
        -150.0,
        -149.0,
        -126.0,
        0.0,
        0.5,
        1.0,
        127.0,
        128.0,
        1.0e8,
        f32::MAX,
    ] {
        check(Powers(bases, [y; 8]));
    }
    let mut seed = 0x4aad_70f5_u32;
    let mut next = || {
        seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
        seed
    };
    for _ in 0..if cfg!(miri) { 2 } else { 2048 } {
        let x = core::array::from_fn(|i| {
            if i % 2 == 0 {
                f32::from_bits(next() & 0x7fff_ffff)
            } else {
                0.125 + (next() >> 8) as f32 * (7.875 / 16_777_216.0)
            }
        });
        let y = core::array::from_fn(|_| next() as i32 as f32 / 268_435_456.0);
        check(Powers(x, y));
        #[cfg(all(feature = "std", not(miri)))]
        #[allow(clippy::disallowed_methods)] // Independent binary64 oracle.
        for (x, y) in x.into_iter().zip(y) {
            if x.is_finite() && x > 0.0 {
                let reference = f64::from(x).powf(f64::from(y)) as f32;
                assert!(
                    crate::powf(x, y).to_bits().abs_diff(reference.to_bits()) <= 2,
                    "{x}^{y}"
                );
            }
        }
    }
}

#[test]
#[cfg(all(feature = "std", not(miri)))]
#[allow(clippy::disallowed_methods)] // Independent binary64 unit-circle oracle.
fn slerp_follows_the_short_arc_and_preserves_endpoints() {
    use crate::Quat;
    let bits = |q: Quat| [q.x, q.y, q.z, q.w].map(f32::to_bits);
    let a = Quat::from_xyzw(-0.0, 0.0, 0.0, 1.0);
    for i in 0..=2048 {
        let theta = core::f64::consts::FRAC_PI_2 * f64::from(i) / 2048.0;
        let b = Quat::from_xyzw(theta.sin() as f32, -0.0, 0.0, theta.cos() as f32);
        assert_eq!(bits(a.slerp(-b, 0.0)), bits(a));
        assert_eq!(bits(a.slerp(-b, 1.0)), bits(-b));
        for t in [0.001, 0.125, 0.25, 0.5, 0.875, 0.999] {
            let q = a.slerp(b, t);
            assert_eq!(bits(q), bits(a.slerp(-b, t)));
            assert_eq!([q.y.to_bits(), q.z.to_bits()], [0, 0]);
            assert!((q.dot(q) - 1.0).abs() < 4.0e-7);
            let angle = f64::from(t) * theta;
            assert!((f64::from(q.x) - angle.sin()).abs() < 2.0e-6);
            assert!((f64::from(q.w) - angle.cos()).abs() < 2.0e-6);
        }
    }
    let w = 0.9995_f32;
    let b = Quat::from_xyzw((1.0 - w * w).sqrt(), 0.0, 0.0, w);
    assert_eq!(bits(a.slerp(b, 0.25)), bits(a.nlerp(b, 0.25)));
}

#[test]
fn smallest_three_preserves_wire_codes_and_round_trip() {
    use crate::{Quat, quant::*};
    // Independent reference: omit the first maximum, normalize in binary64,
    // then emit each signed field in component order.
    #[cfg(feature = "std")]
    fn reference(q: Quat, width: u32) -> u64 {
        let a = [q.x, q.y, q.z, q.w].map(f64::from);
        let mut index = 0;
        for i in 1..4 {
            if a[i].abs() > a[index].abs() {
                index = i;
            }
        }
        let len = crate::sqrt_f64(a.iter().map(|v| v * v).sum());
        let limit = (1_i32 << (width - 1)) - 1;
        let scale = (f64::from(limit) * core::f64::consts::SQRT_2 / len).copysign(a[index]);
        let mut bits = index as u64;
        let mut shift = 2;
        for (i, v) in a.into_iter().enumerate() {
            if i != index {
                let code = (v * scale).round_ties_even() as i32;
                bits |= (code as u64 & ((1 << width) - 1)) << shift;
                shift += width;
            }
        }
        bits
    }
    let mut seed = 0x9407_3ca1_u32;
    let mut sample = || {
        seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
        seed as i32 as f32 / 2_147_483_648.0
    };
    let random = (0..if cfg!(miri) { 4 } else { 4096 })
        .map(|_| Quat::from_xyzw(sample(), sample(), sample(), sample()));
    for q in [
        Quat::from_xyzw(-0.5, 0.5, -0.5, 0.5),
        Quat::from_xyzw(f32::MAX, -f32::MAX, 1.0, -0.0),
        Quat::from_xyzw(0.0, f32::from_bits(1), -f32::from_bits(1), 0.0),
    ]
    .into_iter()
    .chain(random)
    {
        let a = pack_quat_smallest_three_u32(q);
        let b = pack_quat_smallest_three_u64(q);
        assert_eq!(a, pack_quat_smallest_three_u32(-q));
        assert_eq!(b, pack_quat_smallest_three_u64(-q));
        #[cfg(feature = "std")]
        {
            assert_eq!(u64::from(a), reference(q, 10));
            assert_eq!(b, reference(q, 20));
        }
        if q.dot(q) > 1.0e-20 {
            let unit = q.normalize();
            assert!(crate::abs_f32(unit.dot(unpack_quat_smallest_three_u32(a))) > 0.99999);
            assert!(crate::abs_f32(unit.dot(unpack_quat_smallest_three_u64(b))) > 0.99999);
        }
    }
}

#[test]
#[cfg(all(feature = "std", not(miri)))]
#[allow(clippy::disallowed_methods)] // Independent binary64 spherical weights.
fn slerp_matches_random_binary64_rotations() {
    use crate::Quat;
    let mut seed = 0x3b26_9991_u32;
    let mut next = || {
        seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
        seed as i32 as f32 / 2_147_483_648.0
    };
    let components = |q: Quat| [q.x, q.y, q.z, q.w].map(f64::from);
    let unit = |q| {
        let v = components(q);
        let norm = v.iter().map(|x| x * x).sum::<f64>().sqrt();
        v.map(|x| x / norm)
    };
    for _ in 0..4096 {
        let mut quat = || Quat::from_xyzw(next(), next(), next(), next()).normalize();
        let (a, b) = (quat(), quat());
        let t = next().abs();
        let result = components(a.slerp(b, t));
        let (a, b, t) = (unit(a), unit(b), f64::from(t));
        let dot = a.iter().zip(b).map(|(x, y)| x * y).sum::<f64>();
        let theta = dot.abs().acos();
        let left = ((1.0 - t) * theta).sin() / theta.sin();
        let right = (t * theta).sin().copysign(dot) / theta.sin();
        for i in 0..4 {
            let expected = a[i] * left + b[i] * right;
            assert!((result[i] - expected).abs() < 2.0e-6);
        }
    }
}

struct CheckBinary64;
impl super::Simd64Kernel for CheckBinary64 {
    type Output = SimdLevel;
    #[inline(always)]
    fn call<S: super::Simd64>(self, s: S) -> SimdLevel {
        use crate::{abs_f64, max_f64, min_f64, sqrt_f64};
        assert_eq!(S::LANES, S::LEVEL.lanes() / 2);
        let mut short = [7.];
        assert!(s.load(&short).is_err());
        assert_eq!(s.store(s.splat(2.), &mut short), Err(SliceTooShort));
        assert_eq!(short, [7.]);
        for n in 0..=5 {
            let mask = s.active_lanes_mask(n);
            assert_eq!(s.bitmask(mask), (1 << n.min(S::LANES)) - 1);
            assert_eq!(s.all(mask), n >= S::LANES);
            assert_eq!(s.any(mask), n != 0);
        }
        let a = s.splat(1. + f64::EPSILON);
        let b = s.splat(1. - f64::EPSILON);
        let separate = s.mul_add_separate(a, b, s.splat(-1.));
        assert_eq!(s.to_array(separate).map(f64::to_bits), [0; 4]);
        let values = [
            0.,
            -0.,
            1.,
            -1.,
            1e7 + 0.125,
            -1e7,
            1e-20,
            -1e-20,
            f64::from_bits(1),
            -f64::MIN_POSITIVE,
            f64::MAX,
            -f64::MAX,
            f64::INFINITY,
            f64::NEG_INFINITY,
            f64::from_bits(0x7ff8_0000_0000_abcd),
            f64::from_bits(0xfff0_0000_0000_0042),
        ];
        for row in values.chunks_exact(S::LANES) {
            let x = s.load(row).unwrap();
            let mut out = [9.; 5];
            s.store(x, &mut out[1..]).unwrap();
            assert_eq!(out[0], 9.);
            assert!(s.to_array(x)[S::LANES..].iter().all(|v| v.to_bits() == 0));
            for &v in &values {
                let y = s.splat(v);
                for (i, &u) in row.iter().enumerate() {
                    let check = |r, expected: f64| {
                        assert_eq!(
                            s.to_array(r)[i].to_bits(),
                            expected.to_bits(),
                            "{:?} lane {i} ({u:?}, {v:?})",
                            S::LEVEL
                        )
                    };
                    let bit = |m| s.bitmask(m) & (1 << i) != 0;
                    assert_eq!(out[i + 1].to_bits(), u.to_bits());
                    assert_eq!(bit(s.lt(x, y)), u < v);
                    assert_eq!(bit(s.le(x, y)), u <= v);
                    assert_eq!(bit(s.gt(x, y)), u > v);
                    assert_eq!(bit(s.ge(x, y)), u >= v);
                    assert_eq!(bit(s.eq(x, y)), u == v);
                    assert_eq!(bit(s.is_finite(x)), u.is_finite());
                    check(s.min(x, y), min_f64(u, v));
                    check(s.max(x, y), max_f64(u, v));
                    check(s.neg_if(s.lt(x, y), x), if u < v { -u } else { u });
                    check(s.abs(x), abs_f64(u));
                    check(s.neg(x), -u);
                    check(s.sqrt(x), sqrt_f64(u));
                    check(
                        s.flush_subnormal(x),
                        if abs_f64(u) < 1e-20 { 0. } else { u },
                    );
                    if u.is_finite() && v.is_finite() {
                        check(s.add(x, y), u + v);
                        check(s.sub(x, y), u - v);
                        check(s.mul(x, y), u * v);
                        check(
                            s.div(x, y),
                            if u == 0. && v == 0. { f64::NAN } else { u / v },
                        );
                        check(s.mul_add_separate(x, y, x), u * v + u);
                    }
                }
            }
        }
        S::LEVEL
    }
}

#[test]
fn binary64_lanes_match_scalar_bits() {
    let _guard = DeterministicFpGuard::enter();
    for level in core::iter::once(SimdLevel::Scalar4).chain(native_test_levels()) {
        assert_eq!(super::dispatch_simd64(level, CheckBinary64), level);
    }
}

#[test]
fn dispatch_simd_w4_and_w8_match_dispatch_simd() {
    struct Probe([f32; 8]);
    impl SimdDispatch for Probe {
        type Output = (usize, SimdLevel, [u32; 4]);
        #[inline(always)]
        fn call<S: Simd>(self, s: S) -> Self::Output {
            let v = s.load_f32s(&self.0);
            let res = s.flush_subnormal(s.sqrt(s.abs(s.mul_add(v, v, s.splat_f32(1.25)))));
            let mut lanes = [0u32; MAX_SIMD_LANES];
            s.store_u32s(s.f32_to_bits(res), &mut lanes[..S::LANES]);
            (S::LANES, S::LEVEL, [lanes[0], lanes[1], lanes[2], lanes[3]])
        }
    }

    let _guard = DeterministicFpGuard::enter();
    let sample = [-0.0, 1.5, -2.25, 1e-25, 3.0, -4.5, 0.25, 7.0];
    let (_, _, expected) = dispatch_simd(SimdLevel::Scalar4, Probe(sample));

    for level in core::iter::once(SimdLevel::Scalar4).chain(native_test_levels()) {
        let (lanes, got_level, bits) = super::dispatch_simd_w4(level, Probe(sample));
        assert_eq!(lanes, 4);
        assert_eq!(bits, expected);
        if level == SimdLevel::Scalar4 {
            assert_eq!(got_level, SimdLevel::Scalar4);
        } else {
            assert_eq!(got_level, SimdLevel::resolve(SimdMode::Wide4));
        }
    }

    #[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
    match super::dispatch_simd_w8(Probe(sample)) {
        Some((lanes, got_level, bits)) => {
            assert_eq!(lanes, 8);
            assert_eq!(bits, expected);
            assert_eq!(got_level, SimdLevel::detect());
        }
        None => assert!(super::Avx2Token::try_new().is_none()),
    }
    #[cfg(not(all(target_arch = "x86_64", target_feature = "sse2")))]
    assert!(super::dispatch_simd_w8(Probe(sample)).is_none());
}

#[test]
fn horizontal_max_f32_matches_across_all_backends() {
    struct Reduce<'a>(&'a [f32]);
    impl SimdDispatch for Reduce<'_> {
        type Output = u32;
        #[inline(always)]
        fn call<S: Simd>(self, s: S) -> Self::Output {
            let mut best = s.splat_f32(f32::NEG_INFINITY);
            let mut offset = 0usize;
            while offset < self.0.len() {
                best = s.max(best, s.load_f32s(&self.0[offset..]));
                offset += S::LANES;
            }
            s.horizontal_max_f32(best).to_bits()
        }
    }

    let _guard = DeterministicFpGuard::enter();
    let cases: [&[f32]; 9] = [
        &[-0.0, -0.0, -0.0, -0.0, -0.0, -0.0, -0.0, -0.0],
        &[-1.0, 0.0, -0.0, -2.0, -3.0, -0.0, 0.0, -4.0],
        &[1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0],
        &[8.0, 7.0, 6.0, 5.0, 4.0, 3.0, 2.0, 1.0],
        &[
            -10.0,
            f32::NEG_INFINITY,
            -1e-30,
            -0.0,
            -5.0,
            -2.0,
            -1.0,
            -0.5,
        ],
        &[1.0, f32::NAN, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0],
        &[1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, f32::NAN],
        &[
            f32::NEG_INFINITY,
            f32::INFINITY,
            1.0,
            2.0,
            3.0,
            4.0,
            5.0,
            6.0,
        ],
        &[
            -5.0, 1.5, -0.0, 2.25, 0.0, -3.0, 9.75, 4.0, 3.0, -1.0, 9.75, -0.0, 2.0, 6.0, 1.0, -8.0,
        ],
    ];
    for case in cases {
        let baseline = dispatch_simd(SimdLevel::Scalar4, Reduce(case));
        for level in native_test_levels() {
            let got = dispatch_simd(level, Reduce(case));
            assert_eq!(
                got, baseline,
                "horizontal_max_f32 mismatch on {level:?} for {case:?}"
            );
        }
    }
    // Canonical `-0.0 -> +0.0` verification on all-negative-zero vector.
    assert_eq!(
        dispatch_simd(SimdLevel::Scalar4, Reduce(cases[0])),
        0.0_f32.to_bits()
    );
}
