//! In-process bit-exact differential verification across all compiled SIMD backends.

use super::{
    Simd, Simd4, Simd4Dispatch, SimdDispatch, SimdLevel, SimdMode, SliceTooShort, dispatch_simd,
    dispatch_simd4, native_test_levels,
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
