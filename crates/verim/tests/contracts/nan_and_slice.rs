//! NaN sign-escape guards, domain-agnostic `_eps` threshold overloads, and slice-reducer contracts.

use verim::fp_guard::DeterministicFpGuard;
use verim::quant::*;
use verim::simd::{
    Simd, Simd64, Simd64Kernel, SimdDispatch, SimdLevel, SimdMode, SliceLengthMismatch,
    atan2_slice, dispatch_simd, dispatch_simd64, dot_f32, dot3_f64, exp_slice, ln_slice,
    powf_slice, sin_cos_slice, sqrt_slice, sum_f32, sum_sq_f32,
};
use verim::*;

const F32_NANS: [f32; 4] = [
    f32::from_bits(0x7fc0_0000), // +qNaN
    f32::from_bits(0xffc0_0000), // -qNaN
    f32::from_bits(0x7f80_0123), // +payload NaN
    f32::from_bits(0xff80_0123), // -payload NaN
];

const F64_NANS: [f64; 2] = [
    f64::from_bits(0x7ff8_0000_0000_0000), // +qNaN
    f64::from_bits(0xfff8_0000_0000_0000), // -qNaN
];

fn all_modes() -> &'static [SimdMode] {
    #[cfg(target_arch = "x86_64")]
    {
        &[
            SimdMode::Scalar4,
            SimdMode::Wide4,
            SimdMode::Auto,
            SimdMode::Avx2,
        ]
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        &[SimdMode::Scalar4, SimdMode::Wide4, SimdMode::Auto]
    }
}

#[test]
fn nan_sign_does_not_escape_into_finite_values() {
    let _guard = DeterministicFpGuard::enter();
    let canon32 = f32::NAN.to_bits();
    let canon64 = f64::NAN.to_bits();

    // 1. Scalar unary transcendentals and sqrt must collapse every ±qNaN / ±payload NaN to canonical NaN.
    for nan in F32_NANS {
        assert_eq!(sin(nan).to_bits(), canon32);
        assert_eq!(cos(nan).to_bits(), canon32);
        let (s, c) = sin_cos(nan);
        assert_eq!(s.to_bits(), canon32);
        assert_eq!(c.to_bits(), canon32);
        assert_eq!(tan(nan).to_bits(), canon32);
        assert_eq!(asin(nan).to_bits(), canon32);
        assert_eq!(acos(nan).to_bits(), canon32);
        assert_eq!(atan(nan).to_bits(), canon32);
        assert_eq!(exp(nan).to_bits(), canon32);
        assert_eq!(exp2(nan).to_bits(), canon32);
        assert_eq!(ln(nan).to_bits(), canon32);
        assert_eq!(log2(nan).to_bits(), canon32);
        assert_eq!(sqrt_f32(nan).to_bits(), canon32);

        // Flush-subnormal and clamping/min/max primitives must never flip finite branch on NaN sign.
        assert!(flush_subnormal_f32(nan).is_nan());
        assert!(flush_subnormal_f32_eps(nan, 1.0e-12).is_nan());
        assert_eq!(flush_subnormal_f32_eps(1.0e-25, nan), 1.0e-25);
        assert_eq!(max_zero_f32(nan).to_bits(), 0.0_f32.to_bits());
        assert_eq!(min_f32(nan, 1.5), 1.5);
        assert_eq!(max_f32(nan, -1.5), -1.5);
    }

    // 2. Scalar binary transcendentals (`atan2`, `powf`) across all interesting partners.
    let partners = [
        -f32::INFINITY,
        -2.0,
        -1.0,
        -0.5,
        -0.0,
        0.0,
        0.5,
        1.0,
        2.0,
        f32::INFINITY,
    ];
    for nan in F32_NANS {
        for other in partners {
            assert_eq!(atan2(nan, other).to_bits(), canon32);
            assert_eq!(atan2(other, nan).to_bits(), canon32);

            // IEEE powf special rules: pow(1, NaN) == +1.0 and pow(NaN, ±0.0) == +1.0 (sign-independent).
            let expected_nan_y = if other == 0.0 {
                1.0_f32.to_bits()
            } else {
                canon32
            };
            let expected_x_nan = if other == 1.0 {
                1.0_f32.to_bits()
            } else {
                canon32
            };
            assert_eq!(
                powf(nan, other).to_bits(),
                expected_nan_y,
                "powf({:#010x}, {other})",
                nan.to_bits()
            );
            assert_eq!(
                powf(other, nan).to_bits(),
                expected_x_nan,
                "powf({other}, {:#010x})",
                nan.to_bits()
            );
        }
        for nan2 in F32_NANS {
            assert_eq!(atan2(nan, nan2).to_bits(), canon32);
            assert_eq!(powf(nan, nan2).to_bits(), canon32);
        }
    }

    // 3. SIMD unary & binary transcendentals + sqrt + slice helpers across all available backends.
    struct SimdNanKernel;
    impl SimdDispatch for SimdNanKernel {
        type Output = ();

        #[inline(always)]
        fn call<S: Simd>(self, s: S) {
            let input = [
                F32_NANS[0],
                F32_NANS[1],
                F32_NANS[2],
                F32_NANS[3],
                F32_NANS[1],
                F32_NANS[0],
                F32_NANS[3],
                F32_NANS[2],
            ];
            let partner = [2.0_f32, -2.0, 0.5, -0.5, -1.0, 3.0, 0.25, -0.25];
            let canon = f32::NAN.to_bits();
            for (chunk, pchunk) in input
                .chunks_exact(S::LANES)
                .zip(partner.chunks_exact(S::LANES))
            {
                let x = s.load_f32s(chunk);
                let y = s.load_f32s(pchunk);
                let (sv, cv) = sin_cos_simd(s, x);
                let ops = [
                    sv,
                    cv,
                    tan_simd(s, x),
                    asin_simd(s, x),
                    acos_simd(s, x),
                    atan_simd(s, x),
                    atan2_simd(s, x, y),
                    atan2_simd(s, y, x),
                    exp_simd(s, x),
                    exp2_simd(s, x),
                    ln_simd(s, x),
                    log2_simd(s, x),
                    powf_simd(s, x, y),
                    powf_simd(s, y, x),
                    s.sqrt(x),
                ];
                for v in ops {
                    let mut bits = [0_u32; 8];
                    s.store_u32s(s.f32_to_bits(v), &mut bits);
                    for &lane_bits in &bits[..S::LANES] {
                        assert_eq!(lane_bits, canon, "backend={:?}", S::LEVEL);
                    }
                }
                // `flush_subnormal_eps` with NaN inputs must stay NaN (never flushed to 0.0).
                let mut flushed = [0.0_f32; 8];
                s.store_f32s(s.flush_subnormal_eps(x, s.splat_f32(1.0e-12)), &mut flushed);
                for &lane in &flushed[..S::LANES] {
                    assert!(lane.is_nan(), "flush_subnormal_eps flushed NaN to {lane}");
                }
            }
        }
    }

    for &mode in all_modes() {
        dispatch_simd(SimdLevel::resolve(mode), SimdNanKernel);

        // Slice reducers and slice maps with dual-sign NaNs.
        let mut out_s = [0.0_f32; 4];
        let mut out_c = [0.0_f32; 4];
        let mut out = [0.0_f32; 4];
        let p = [2.0_f32, -2.0, 0.5, -0.5];
        sin_cos_slice(mode, &F32_NANS, &mut out_s, &mut out_c).unwrap();
        assert_eq!(out_s.map(f32::to_bits), [canon32; 4]);
        assert_eq!(out_c.map(f32::to_bits), [canon32; 4]);
        atan2_slice(mode, &F32_NANS, &p, &mut out).unwrap();
        assert_eq!(out.map(f32::to_bits), [canon32; 4]);
        exp_slice(mode, &F32_NANS, &mut out).unwrap();
        assert_eq!(out.map(f32::to_bits), [canon32; 4]);
        ln_slice(mode, &F32_NANS, &mut out).unwrap();
        assert_eq!(out.map(f32::to_bits), [canon32; 4]);
        powf_slice(mode, &F32_NANS, &p, &mut out).unwrap();
        assert_eq!(out.map(f32::to_bits), [canon32; 4]);
        sqrt_slice(mode, &F32_NANS, &mut out).unwrap();
        assert_eq!(out.map(f32::to_bits), [canon32; 4]);

        for nan in F32_NANS {
            assert_eq!(sum_f32(mode, &[1.0, nan, -2.0]).to_bits(), canon32);
            assert_eq!(sum_sq_f32(mode, &[1.0, nan, -2.0]).to_bits(), canon32);
            assert_eq!(
                dot_f32(mode, &[1.0, nan, -2.0], &[1.0, 1.0, 1.0])
                    .unwrap()
                    .to_bits(),
                canon32
            );
        }
    }

    // 4. Binary64 scalar & SIMD NaN probes.
    for nan in F64_NANS {
        assert_eq!(sqrt_f64(nan).to_bits(), canon64);
        assert!(flush_subnormal_f64_eps(nan, 1.0e-12).is_nan());
        assert_eq!(flush_subnormal_f64_eps(1.0e-25, nan), 1.0e-25);
        assert_eq!(quantize_dyadic_i64(nan, 16), 0);
    }

    struct Simd64NanKernel;
    impl Simd64Kernel for Simd64NanKernel {
        type Output = ();

        #[inline(always)]
        fn call<S: Simd64>(self, s: S) {
            let input = [F64_NANS[0], F64_NANS[1], F64_NANS[1], F64_NANS[0]];
            let x = s.from_array(input);
            let one = s.splat(1.0);
            for out in [
                s.sqrt(x),
                s.div(x, one),
                s.div(one, x),
                dot3_f64(s, [x, one, one], [one, one, one]),
            ] {
                let arr = s.to_array(out);
                for &lane in &arr[..S::LANES] {
                    assert_eq!(lane.to_bits(), f64::NAN.to_bits(), "f64 {:?}", S::LEVEL);
                }
            }
            let flushed = s.to_array(s.flush_subnormal_eps(x, s.splat(1.0e-12)));
            for &lane in &flushed[..S::LANES] {
                assert!(lane.is_nan());
            }
        }
    }
    for &mode in all_modes() {
        dispatch_simd64(SimdLevel::resolve(mode), Simd64NanKernel);
    }

    // 5. Quantization functions must map every ±qNaN / ±payload NaN to identical fallback codes.
    let min_v = Vec3::new(-10.0, -5.0, -1.0);
    let max_v = Vec3::new(10.0, 5.0, 1.0);
    for nan in F32_NANS {
        for q in [
            Quat::from_xyzw(nan, 0.0, 0.0, 1.0),
            Quat::from_xyzw(0.0, nan, 0.0, 1.0),
            Quat::from_xyzw(0.0, 0.0, nan, 1.0),
            Quat::from_xyzw(0.0, 0.0, 0.0, nan),
            Quat::from_xyzw(nan, nan, nan, nan),
        ] {
            assert_eq!(pack_quat_smallest_three_u32(q), 3);
            assert_eq!(pack_quat_smallest_three_u64(q), 3);
        }
        assert_eq!(pack_vec3_u16(Vec3::new(nan, 0.0, 0.0), min_v, max_v)[0], 0);
        assert_eq!(pack_vec3_u16(Vec3::new(0.0, nan, 0.0), min_v, max_v)[1], 0);
        assert_eq!(pack_vec3_u16(Vec3::new(0.0, 0.0, nan), min_v, max_v)[2], 0);
        assert_eq!(quantize_u32(nan, -10.0, 10.0, 16), 0);
        assert_eq!(quantize_u32(0.0, nan, 10.0, 16), 0);
        assert_eq!(quantize_u32(0.0, -10.0, nan, 16), 0);
        assert_eq!(dequantize_u32(100, nan, 10.0, 16).to_bits(), 0);
        assert_eq!(dequantize_u32(100, -10.0, nan, 16).to_bits(), 0);
        assert_eq!(quantize_unit_i16(nan), 0);
    }

    // 6. Vector, quaternion, and matrix constructors/normalizers/solvers.
    let valid_q = Quat::from_axis_angle(Vec3::Y, 0.75);
    let basis_ref = build_orthonormal_basis(Vec3::new(0.6, 0.8, F32_NANS[0]));
    for nan in F32_NANS {
        assert_eq!(Vec2::new(nan, 1.0).normalize_or_zero(), Vec2::ZERO);
        assert_eq!(Vec2::new(1.0, nan).normalize_or_zero_eps(0.0), Vec2::ZERO);
        assert_eq!(Vec2::X.normalize_or_zero_eps(nan), Vec2::ZERO);
        assert_eq!(Vec2::new(nan, 1.0).length().to_bits(), canon32);

        assert_eq!(Vec3::new(nan, 1.0, 0.0).normalize_or_zero(), Vec3::ZERO);
        assert_eq!(
            Vec3::new(0.0, nan, 1.0).normalize_or_zero_eps(0.0),
            Vec3::ZERO
        );
        assert_eq!(Vec3::X.normalize_or_zero_eps(nan), Vec3::ZERO);
        assert_eq!(Vec3::new(0.0, 0.0, nan).length().to_bits(), canon32);

        assert_eq!(
            Vec4::new(nan, 1.0, 0.0, 0.0).normalize_or_zero(),
            Vec4::ZERO
        );
        assert_eq!(
            Vec4::new(0.0, 0.0, 0.0, nan).normalize_or_zero_eps(0.0),
            Vec4::ZERO
        );
        assert_eq!(Vec4::X.normalize_or_zero_eps(nan), Vec4::ZERO);
        assert_eq!(Vec4::new(0.0, nan, 0.0, 0.0).length().to_bits(), canon32);

        let r_nan = Rot2::from_radians(nan);
        assert_eq!(r_nan.cos.to_bits(), canon32);
        assert_eq!(r_nan.sin.to_bits(), canon32);
        assert_eq!(r_nan.normalize(), Rot2::IDENTITY);

        let q_axis = Quat::from_axis_angle(Vec3::X, nan);
        assert!(q_axis.x.is_nan() && q_axis.y.is_nan() && q_axis.z.is_nan() && q_axis.w.is_nan());
        let q_bad = Quat::from_xyzw(nan, 0.0, 0.0, 1.0);
        assert_eq!(q_bad.normalize(), Quat::IDENTITY);
        assert_eq!(
            q_bad.normalize_or_zero_eps(0.0),
            Quat::from_xyzw(0.0, 0.0, 0.0, 0.0)
        );
        assert_eq!(q_bad.normalize_or_identity_eps(0.0), Quat::IDENTITY);
        assert_eq!(
            valid_q.normalize_or_zero_eps(nan),
            Quat::from_xyzw(0.0, 0.0, 0.0, 0.0)
        );
        assert_eq!(valid_q.slerp(q_bad, 0.5), Quat::IDENTITY);
        assert_eq!(q_bad.slerp(valid_q, 0.5), Quat::IDENTITY);
        assert_eq!(valid_q.slerp(Quat::IDENTITY, nan), Quat::IDENTITY);
        assert_eq!(valid_q.nlerp(q_bad, 0.5), Quat::IDENTITY);
        assert_eq!(valid_q.nlerp(Quat::IDENTITY, nan), Quat::IDENTITY);
        assert_eq!(q_bad.twist_angle(Vec3::X).to_bits(), canon32);
        assert_eq!(
            Quat::from_xyzw(0.0, 0.0, 0.0, nan)
                .twist_angle(Vec3::X)
                .to_bits(),
            canon32
        );

        let m_bad = Mat3 {
            x_axis: Vec3::new(nan, 0.0, 0.0),
            y_axis: Vec3::Y,
            z_axis: Vec3::Z,
        };
        assert_eq!(Quat::from_mat3(m_bad), Quat::IDENTITY);
        assert_eq!(m_bad.solve_or_zero(Vec3::X), Vec3::ZERO);
        assert_eq!(
            SymMat2 {
                xx: nan,
                xy: 0.0,
                yy: 1.0
            }
            .inverse_or_zero(),
            SymMat2::default()
        );
        let s3_bad = SymMat3::from_diagonal(Vec3::new(nan, 1.0, 1.0));
        assert_eq!(s3_bad.inverse_or_zero(), SymMat3::ZERO);
        assert!(!s3_bad.is_positive_definite_f64());

        assert_eq!(
            Mat4::look_at_rh(Vec3::new(nan, 0.0, 1.0), Vec3::ZERO, Vec3::Y),
            Mat4::ZERO
        );
        assert_eq!(
            Mat4::orthographic_rh(nan, 1.0, -1.0, 1.0, 0.1, 10.0),
            Mat4::ZERO
        );
        let m4_bad = Mat4::from_scale(Vec3::new(nan, 1.0, 1.0));
        assert_eq!(m4_bad.inverse_or_zero(), Mat4::ZERO);
        let mul_v = m4_bad * Vec4::ONE;
        assert_eq!(mul_v.x.to_bits(), canon32);
        let mul_m = m4_bad * Mat4::IDENTITY;
        assert_eq!(mul_m.x_axis.x.to_bits(), canon32);

        // Duff orthonormal basis must not flip sign between +qNaN and -qNaN in n.z.
        let basis = build_orthonormal_basis(Vec3::new(0.6, 0.8, nan));
        assert!(basis.0.x.is_nan() && basis.0.y.is_nan());
        assert!(basis.1.x.is_nan() && basis.1.y.is_nan());
        assert_eq!(basis.0.z.to_bits(), basis_ref.0.z.to_bits());
        assert_eq!(basis.1.z.to_bits(), basis_ref.1.z.to_bits());
    }

    let valid_dq = DQuat::from_f32(valid_q).normalize_or_identity();
    for nan in F64_NANS {
        assert_eq!(DVec2::new(nan, 1.0).normalize_or_zero_eps(0.0), DVec2::ZERO);
        assert_eq!(DVec2::ONE.normalize_or_zero_eps(nan), DVec2::ZERO);
        assert_eq!(
            DVec3::new(nan, 1.0, 0.0).normalize_or_zero_eps(0.0),
            DVec3::ZERO
        );
        assert_eq!(DVec3::X.normalize_or_zero_eps(nan), DVec3::ZERO);
        assert_eq!(DVec3::new(nan, 1.0, 0.0).length().to_bits(), canon64);
        assert_eq!(
            DVec4::new(nan, 1.0, 0.0, 0.0).normalize_or_zero_eps(0.0),
            DVec4::ZERO
        );
        assert_eq!(DVec4::X.normalize_or_zero_eps(nan), DVec4::ZERO);

        let dq_bad = DQuat::from_xyzw(nan, 0.0, 0.0, 1.0);
        assert_eq!(dq_bad.normalize_or_identity(), DQuat::IDENTITY);
        assert_eq!(
            dq_bad.normalize_or_zero_eps(0.0),
            DQuat::from_xyzw(0.0, 0.0, 0.0, 0.0)
        );
        assert_eq!(dq_bad.normalize_or_identity_eps(0.0), DQuat::IDENTITY);
        assert_eq!(dq_bad.inverse(), DQuat::IDENTITY);
        assert_eq!(valid_dq.nlerp(dq_bad, 0.5), DQuat::IDENTITY);
        assert_eq!(valid_dq.nlerp(DQuat::IDENTITY, nan), DQuat::IDENTITY);

        let dm3_bad = DMat3::from_diagonal(DVec3::new(nan, 1.0, 1.0));
        assert_eq!(DQuat::from_rotation_matrix(dm3_bad), DQuat::IDENTITY);
        assert_eq!(dm3_bad.inverse_or_zero(), DMat3::ZERO);
        assert_eq!(dm3_bad.determinant().to_bits(), canon64);
        assert_eq!(
            DMat4::look_at_rh(DVec3::new(nan, 0.0, 1.0), DVec3::ZERO, DVec3::Y),
            DMat4::ZERO
        );
        assert_eq!(
            DMat4::orthographic_rh(nan, 1.0, -1.0, 1.0, 0.1, 10.0),
            DMat4::ZERO
        );
    }
}

#[test]
fn eps_threshold_overloads_preserve_micro_scale_and_reject_invalid_eps() {
    let _guard = DeterministicFpGuard::enter();

    // Micro-scale values below MKS 1e-20 survive explicit smaller thresholds.
    assert_eq!(flush_subnormal_f32(1.0e-25).to_bits(), 0);
    assert_eq!(flush_subnormal_f32_eps(1.0e-25, 1.0e-30), 1.0e-25);
    assert_eq!(flush_subnormal_f32_eps(-1.0e-35, 1.0e-30).to_bits(), 0);
    assert_eq!(flush_subnormal_f32_eps(-1.0e-35, 0.0), -1.0e-35);
    assert_eq!(flush_subnormal_f32_eps(-1.0e-35, -1.0), -1.0e-35);
    assert_eq!(
        flush_subnormal_f32_eps(-0.0, 1.0e-30).to_bits(),
        0.0_f32.to_bits()
    );

    assert_eq!(flush_subnormal_f64_eps(1.0e-25, 1.0e-30), 1.0e-25);
    assert_eq!(flush_subnormal_f64_eps(-1.0e-35, 1.0e-30).to_bits(), 0);
    assert_eq!(flush_subnormal_f64_eps(-1.0e-300, 0.0), -1.0e-300);
    assert_eq!(flush_subnormal_f64_eps(-1.0e-300, -1.0), -1.0e-300);

    // Micro-scale vectors that default MKS `1e-20` length floor kills (e.g. 1e-25, subnormal)
    // plus micro-scale 1e-15 vectors whose squared length 1e-30 < 1e-20.
    for scale in [
        f32::from_bits(1),
        1.0e-25_f32,
        1.0e-15_f32,
        1.0e20,
        f32::MAX,
    ] {
        assert_eq!(Vec2::new(scale, -0.0).normalize_or_zero_eps(0.0), Vec2::X);
        assert_eq!(
            Vec2::new(scale, -0.0)
                .normalize_or_zero_eps(0.0)
                .y
                .to_bits(),
            0
        );
        assert_eq!(
            Vec3::new(0.0, scale, -0.0).normalize_or_zero_eps(0.0),
            Vec3::Y
        );
        assert_eq!(
            Vec4::new(0.0, 0.0, 0.0, scale).normalize_or_zero_eps(0.0),
            Vec4::W
        );
        assert_eq!(
            Quat::from_xyzw(0.0, 0.0, 0.0, scale).normalize_or_zero_eps(0.0),
            Quat::IDENTITY
        );
    }

    // Explicit squared-length thresholds `1e-36` and `1e-12`.
    // 1e-15 has len_sq = 1e-30: survives 1e-36, rejected by 1e-12.
    assert_eq!(
        Vec3::new(1.0e-15, 0.0, 0.0).normalize_or_zero_eps(1.0e-36),
        Vec3::X
    );
    assert_eq!(
        Vec3::new(1.0e-15, 0.0, 0.0).normalize_or_zero_eps(1.0e-12),
        Vec3::ZERO
    );
    // 1e-20 has len_sq = 1e-40: rejected by 1e-36, survives 0.0.
    assert_eq!(
        Vec2::new(1.0e-20, 0.0).normalize_or_zero_eps(1.0e-36),
        Vec2::ZERO
    );
    assert_eq!(Vec2::new(1.0e-20, 0.0).normalize_or_zero_eps(0.0), Vec2::X);
    assert_eq!(
        Vec4::new(1.0e-15, 0.0, 0.0, 0.0).normalize_or_zero_eps(1.0e-36),
        Vec4::X
    );
    assert_eq!(
        Quat::from_xyzw(1.0e-15, 0.0, 0.0, 0.0).normalize_or_zero_eps(1.0e-36),
        Quat::from_xyzw(1.0, 0.0, 0.0, 0.0)
    );
    assert_eq!(
        Quat::from_xyzw(1.0e-20, 0.0, 0.0, 0.0).normalize_or_zero_eps(1.0e-36),
        Quat::from_xyzw(0.0, 0.0, 0.0, 0.0)
    );
    assert_eq!(
        Quat::from_xyzw(1.0e-20, 0.0, 0.0, 0.0).normalize_or_identity_eps(1.0e-36),
        Quat::IDENTITY
    );

    // Negative and non-finite `min_len_sq` safely return ZERO; `-0.0` behaves identically to `+0.0`.
    assert_eq!(Vec3::X.normalize_or_zero_eps(-0.0), Vec3::X);
    for bad_eps in [
        -1.0e-30_f32,
        -1.0,
        f32::INFINITY,
        f32::NEG_INFINITY,
        f32::NAN,
    ] {
        assert_eq!(Vec2::X.normalize_or_zero_eps(bad_eps), Vec2::ZERO);
        assert_eq!(Vec3::X.normalize_or_zero_eps(bad_eps), Vec3::ZERO);
        assert_eq!(Vec4::X.normalize_or_zero_eps(bad_eps), Vec4::ZERO);
        assert_eq!(
            Quat::IDENTITY.normalize_or_zero_eps(bad_eps),
            Quat::from_xyzw(0.0, 0.0, 0.0, 0.0)
        );
        assert_eq!(
            Quat::IDENTITY.normalize_or_identity_eps(bad_eps),
            Quat::IDENTITY
        );
    }

    // Binary64 micro-scale and astronomical scales.
    for scale in [f64::from_bits(1), 1.0e-200, 1.0e-15, 1.0e200, f64::MAX] {
        assert_eq!(
            DVec2::new(scale, -0.0).normalize_or_zero_eps(0.0),
            DVec2::new(1.0, 0.0)
        );
        assert_eq!(
            DVec3::new(0.0, scale, -0.0).normalize_or_zero_eps(0.0),
            DVec3::Y
        );
        assert_eq!(
            DVec4::new(0.0, 0.0, 0.0, scale).normalize_or_zero_eps(0.0),
            DVec4::W
        );
        assert_eq!(
            DQuat::from_xyzw(0.0, 0.0, 0.0, scale).normalize_or_zero_eps(0.0),
            DQuat::IDENTITY
        );
    }
    assert_eq!(
        DVec2::new(1.0e-15, 0.0).normalize_or_zero_eps(1.0e-36),
        DVec2::new(1.0, 0.0)
    );
    assert_eq!(
        DVec2::new(1.0e-15, 0.0).normalize_or_zero_eps(1.0e-12),
        DVec2::ZERO
    );
    assert_eq!(
        DVec3::new(1.0e-200, 0.0, 0.0).normalize_or_zero_eps(1.0e-300),
        DVec3::ZERO
    );
    assert_eq!(
        DVec4::new(1.0e-15, 0.0, 0.0, 0.0).normalize_or_zero_eps(1.0e-36),
        DVec4::X
    );
    assert_eq!(
        DQuat::from_xyzw(1.0e-20, 0.0, 0.0, 0.0).normalize_or_zero_eps(1.0e-36),
        DQuat::from_xyzw(0.0, 0.0, 0.0, 0.0)
    );
    assert_eq!(
        DQuat::from_xyzw(1.0e-20, 0.0, 0.0, 0.0).normalize_or_identity_eps(1.0e-36),
        DQuat::IDENTITY
    );
    for bad_eps in [-1.0_f64, f64::INFINITY, f64::NEG_INFINITY, f64::NAN] {
        assert_eq!(DVec2::ONE.normalize_or_zero_eps(bad_eps), DVec2::ZERO);
        assert_eq!(DVec3::X.normalize_or_zero_eps(bad_eps), DVec3::ZERO);
        assert_eq!(DVec4::X.normalize_or_zero_eps(bad_eps), DVec4::ZERO);
        assert_eq!(
            DQuat::IDENTITY.normalize_or_zero_eps(bad_eps),
            DQuat::from_xyzw(0.0, 0.0, 0.0, 0.0)
        );
    }

    // SIMD `flush_subnormal_eps` parity across all available backends.
    struct FlushEpsKernel;
    impl SimdDispatch for FlushEpsKernel {
        type Output = [u32; 8];

        #[inline(always)]
        fn call<S: Simd>(self, s: S) -> [u32; 8] {
            let values = [
                -0.0_f32,
                1.0e-35,
                -1.0e-31,
                1.0e-30,
                -1.0e-25,
                1.0e-20,
                f32::from_bits(1),
                1.0,
            ];
            let mut out = [0_u32; 8];
            let thr = s.splat_f32(1.0e-30);
            let mut off = 0;
            while off < 8 {
                let v = s.flush_subnormal_eps(s.load_f32s(&values[off..]), thr);
                s.store_u32s(s.f32_to_bits(v), &mut out[off..]);
                off += S::LANES;
            }
            out
        }
    }
    let ref_bits = dispatch_simd(SimdLevel::Scalar4, FlushEpsKernel);
    assert_eq!(ref_bits[0], 0);
    assert_eq!(ref_bits[1], 0);
    assert_eq!(ref_bits[2], 0);
    assert_eq!(ref_bits[3], 1.0e-30_f32.to_bits());
    assert_eq!(ref_bits[4], (-1.0e-25_f32).to_bits());
    assert_eq!(ref_bits[6], 0);
    for &mode in all_modes() {
        assert_eq!(
            dispatch_simd(SimdLevel::resolve(mode), FlushEpsKernel),
            ref_bits
        );
    }
}

#[test]
fn slice_reducers_and_maps_error_contract() {
    let mut dst = [0.0_f32; 3];
    assert_eq!(
        dot_f32(SimdMode::Auto, &[1.0, 2.0], &[1.0]),
        Err(SliceLengthMismatch)
    );
    assert_eq!(
        exp_slice(SimdMode::Auto, &[1.0, 2.0], &mut dst),
        Err(SliceLengthMismatch)
    );
    assert_eq!(
        ln_slice(SimdMode::Auto, &[1.0, 2.0], &mut dst),
        Err(SliceLengthMismatch)
    );
    assert_eq!(
        sqrt_slice(SimdMode::Auto, &[1.0, 2.0], &mut dst),
        Err(SliceLengthMismatch)
    );
    assert_eq!(
        powf_slice(SimdMode::Auto, &[1.0, 2.0, 3.0], &[1.0, 2.0], &mut dst),
        Err(SliceLengthMismatch)
    );
    assert_eq!(
        format!("{SliceLengthMismatch}"),
        "slice lengths do not match"
    );
}
