use super::Samples;
use verim::{DMat3, DMat4, DQuat, DVec3, DVec4, Mat3, Mat4, Quat, Vec3, abs_f64};

fn close(a: f64, b: f64) {
    assert!(
        abs_f64(a - b) <= 5.0e-14 * (1.0 + abs_f64(b)),
        "{a:?} vs {b:?}"
    );
}

fn close_array<const N: usize>(a: [f64; N], b: [f64; N]) {
    for (x, y) in a.into_iter().zip(b) {
        close(x, y);
    }
}

fn close3(a: DVec3, b: DVec3) {
    close_array(a.to_array(), b.to_array());
}

fn identity3(m: DMat3) {
    close_array(m.to_cols_array(), DMat3::IDENTITY.to_cols_array());
}

fn identity4(m: DMat4) {
    close_array(m.to_cols_array(), DMat4::IDENTITY.to_cols_array());
}

#[test]
fn vector_algebra_and_exact_endpoints() {
    let a = DVec3::from_array([3.0, -4.0, 0.0]);
    assert_eq!(a.to_array(), [3.0, -4.0, 0.0]);
    assert_eq!(a.length(), 5.0);
    assert_eq!(a.dot(DVec3::ONE), -1.0);
    assert_eq!(DVec3::X.cross(DVec3::Y), DVec3::Z);
    assert_eq!(a.cross(DVec3::Z), DVec3::new(-4.0, -3.0, 0.0));
    assert_eq!(a.min(DVec3::ZERO), -4.0 * DVec3::Y);
    assert_eq!(a.max(DVec3::ZERO), 3.0 * DVec3::X);
    assert_eq!(a.abs(), DVec3::new(3.0, 4.0, 0.0));
    assert_eq!(a.clamp(-DVec3::ONE, DVec3::ONE), DVec3::X - DVec3::Y);
    assert_eq!(a.lerp(-a, 0.25), a / 2.0);
    assert_eq!((a + 2.0) - 2.0, a);
    let v = DVec4::extend(a, 12.0);
    assert_eq!(v.truncate(), a);
    assert_eq!(v.length_squared(), 169.0);
    assert_eq!(v.length(), 13.0);
    assert_eq!(v.dot(DVec4::W), 12.0);
    assert_eq!(v * v, DVec4::new(9.0, 16.0, 0.0, 144.0));
    let mut w = DVec4::default();
    w += v;
    w *= 4.0;
    w /= 2.0;
    w -= v;
    assert_eq!(w, v);
    let u = DVec4::from_array([-0.0, f64::MAX, 1.0, f64::from_bits(1)]);
    let bits = |v: DVec4| v.to_array().map(f64::to_bits);
    assert_eq!(bits(u.lerp(-u, -0.0)), bits(u));
    assert_eq!(bits(u.lerp(-u, 1.0)), bits(-u));
    assert_eq!(u.lerp(-u, 0.5).y, 0.0);
    assert_eq!(v / DVec4::splat(2.0), v / 2.0);
    assert_eq!(v.lerp(-v, 0.5), DVec4::ZERO);
}

#[test]
fn products_round_before_addition_and_preserve_binary64_precision() {
    // (1 + 2^-27)(1 - 2^-27) rounds to one. Fusing the subtraction would
    // instead expose a residual of -2^-54.
    let d = 1.0 / 134_217_728.0;
    let a = DVec3::new(-1.0, 1.0 + d, 0.0);
    let b = DVec3::new(1.0, 1.0 - d, 0.0);
    assert_eq!(a.dot(b).to_bits(), 0);
    assert_eq!(a.dot(DVec3::Y) - 1.0, d);
    let m = DMat4::from_cols(
        DVec4::splat(-1.0),
        DVec4::splat(1.0 + d),
        DVec4::Z,
        DVec4::W,
    );
    assert_eq!(
        (m * DVec4::extend(b, 0.0)).to_array().map(f64::to_bits),
        [0; 4]
    );
    let q = DQuat::from_xyzw(d, 0.0, 0.0, 1.0).normalize_or_identity();
    assert_eq!(q.to_mat3().y_axis.z, 2.0 * d);
}

#[test]
fn norms_rescale_across_the_binary64_range() {
    for x in [
        f64::from_bits(1),
        f64::MIN_POSITIVE,
        1.0e-200,
        1.0,
        1.0e200,
        f64::MAX,
    ] {
        assert_eq!((DVec3::X * x).length(), x);
        assert_eq!((DVec4::W * x).length(), x);
        assert_eq!((DVec3::Y * x).normalize_or_zero(), DVec3::Y);
        close(DVec3::splat(x).normalize_or_zero().length(), 1.0);
        assert_eq!(DVec4::splat(x).normalize_or_zero(), DVec4::splat(0.5));
        let q = DQuat::from_xyzw(x, -x, -x, x).normalize_or_identity();
        assert_eq!(q, DQuat::from_xyzw(0.5, -0.5, -0.5, 0.5));
    }
    for x in [0.0, -0.0, f64::NAN, f64::NEG_INFINITY] {
        assert_eq!(DVec3::new(x, 0.0, 0.0).normalize_or_zero(), DVec3::ZERO);
        assert_eq!(DVec4::splat(x).normalize_or_zero(), DVec4::ZERO);
        let q = DQuat::from_xyzw(x, 0.0, 0.0, 0.0);
        assert_eq!(q.normalize_or_identity(), DQuat::IDENTITY);
        assert_eq!(q.inverse(), DQuat::IDENTITY);
    }
}

#[test]
fn quaternion_sign_ties_and_nonunit_inverses() {
    let id = DQuat::default();
    let half = DQuat::from_xyzw(-0.0, -0.0, -1.0, -0.0);
    let canonical = half.canonicalize_hemisphere();
    assert_eq!(
        [canonical.x, canonical.y, canonical.z, canonical.w].map(f64::to_bits),
        [0, 0, 1.0f64.to_bits(), 0]
    );
    assert_eq!(canonical, (-half).canonicalize_hemisphere());
    let quarter = id.nlerp(half, 0.5);
    close3(quarter * DVec3::X, DVec3::Y);
    assert_eq!(quarter, (-id).nlerp(-half, 0.5));
    assert_eq!(id.nlerp(half, 1.0).w.to_bits(), (-0.0f64).to_bits());
    assert_eq!(half.nlerp(id, 0.0).x.to_bits(), (-0.0f64).to_bits());
    assert_eq!(id.nlerp(-id, 0.5), id);
    for axis in [DVec3::X, DVec3::Y, DVec3::Z] {
        let q = DQuat::from_xyzw(axis.x, axis.y, axis.z, 0.0);
        assert_eq!(DQuat::from_rotation_matrix(q.to_mat3()), q);
    }
    for x in [1.0e-300, 2.0, 1.0e300] {
        let q = DQuat::from_xyzw(x, -x, x, x);
        let product = q * q.inverse();
        close(product.w, 1.0);
        close3(DVec3::new(product.x, product.y, product.z), DVec3::ZERO);
    }
}

#[test]
fn matrix_storage_and_explicit_precision_conversions() {
    let a = core::array::from_fn(|i| i as f64 + 0.25);
    let m = DMat3::from_cols_array(&a);
    assert_eq!(m.to_cols_array(), a);
    assert_eq!(m * DVec3::Y, DVec3::new(3.25, 4.25, 5.25));
    assert_eq!(m.transpose().transpose(), m);
    let narrow = Mat3 {
        x_axis: Vec3::new(0.25, 1.25, 2.25),
        y_axis: Vec3::new(3.25, 4.25, 5.25),
        z_axis: Vec3::new(6.25, 7.25, 8.25),
    };
    assert_eq!(m.to_f32(), narrow);
    assert_eq!(DMat3::from_f32(narrow), m);
    let a = core::array::from_fn(|i| i as f64 - 1.5);
    let m = DMat4::from_cols_array(&a);
    assert_eq!(m.to_cols_array(), a);
    assert_eq!(m * DVec4::Z, DVec4::new(6.5, 7.5, 8.5, 9.5));
    assert_eq!(m.transpose().transpose(), m);
    let narrow = Mat4::from_cols_array(&a.map(|x| x as f32));
    assert_eq!(m.to_f32(), narrow);
    assert_eq!(DMat4::from_f32(narrow), m);
    let q = Quat::from_xyzw(-0.0, 0.375, -0.25, 0.5);
    assert_eq!(DQuat::from_f32(q).to_f32(), q);
    assert_eq!(DQuat::from_f32(q).to_f32().x.to_bits(), q.x.to_bits());
}

#[test]
fn singular_and_unrepresentable_inverses_return_zero() {
    assert_eq!(
        DMat3::default()
            .inverse_or_zero()
            .to_cols_array()
            .map(f64::to_bits),
        DMat3::IDENTITY.to_cols_array().map(f64::to_bits)
    );
    assert_eq!(
        DMat4::default()
            .inverse_or_zero()
            .to_cols_array()
            .map(f64::to_bits),
        DMat4::IDENTITY.to_cols_array().map(f64::to_bits)
    );
    for x in [0.0, f64::from_bits(1), f64::NAN, f64::INFINITY] {
        let scale = DVec3::new(1.0, x, 1.0);
        assert_eq!(DMat3::from_diagonal(scale).inverse_or_zero(), DMat3::ZERO);
        assert_eq!(DMat4::from_scale(scale).inverse_or_zero(), DMat4::ZERO);
    }
    let a = DVec3::new(2.0, 3.0, 5.0);
    let b = DVec3::new(7.0, 11.0, 13.0);
    let m = DMat3::from_cols(a, b, a + b);
    assert_eq!(m.determinant(), 0.0);
    assert_eq!(m.inverse_or_zero(), DMat3::ZERO);
    let c = DVec4::extend(a, 7.0);
    let d = DVec4::extend(b, 2.0);
    let m = DMat4::from_cols(c, d, DVec4::Y, c + d);
    assert_eq!(m.determinant(), 0.0);
    assert_eq!(m.inverse_or_zero(), DMat4::ZERO);
    assert_eq!(m.transpose().inverse_or_zero(), DMat4::ZERO);
}

#[test]
fn inverse_does_not_depend_on_representability_of_the_determinant() {
    for x in [1.0e-300, 1.0e300, f64::MAX] {
        let m = DMat3::from_diagonal(DVec3::splat(x));
        let n = DMat4::from_cols(DVec4::X * x, DVec4::Y * x, DVec4::Z * x, DVec4::W * x);
        let expected = if x < 1.0 { 0.0 } else { f64::INFINITY };
        assert_eq!(m.determinant(), expected);
        assert_eq!(n.determinant(), expected);
        identity3(m * m.inverse_or_zero());
        identity4(n * n.inverse_or_zero());
    }
    let s = DVec3::new(1.0e300, 1.0e-300, -2.0);
    let r = DQuat::from_xyzw(1.0, 2.0, 3.0, 4.0).normalize_or_identity();
    let m = r.to_mat3() * DMat3::from_diagonal(s);
    let n = DMat4::from_scale_rotation_translation(s, r, DVec3::new(2.0, 3.0, 5.0));
    for det in [
        m.determinant(),
        m.transpose().determinant(),
        n.determinant(),
        n.transpose().determinant(),
    ] {
        close(det, -2.0);
    }
    identity3(m * m.inverse_or_zero());
    identity3(m.transpose().inverse_or_zero() * m.transpose());
    identity4(n * n.inverse_or_zero());
    identity4(n.transpose().inverse_or_zero() * n.transpose());
    let d = DMat4::from_cols(
        DVec4::X * 1.0e300,
        DVec4::Y * 1.0e300,
        DVec4::Z * 1.0e-300,
        DVec4::W * 1.0e-300,
    );
    close(d.determinant(), 1.0);
    identity4(d * d.inverse_or_zero());
}

#[test]
fn seeded_rotations_and_affine_transforms_roundtrip() {
    let mut rng = Samples(0x2026_002a);
    let mut sample = || 2.0 * rng.unit() - 1.0;
    for _ in 0..512 {
        let q = DQuat::from_xyzw(sample(), sample(), sample(), sample()).normalize_or_identity();
        let r = DQuat::from_xyzw(sample(), sample(), sample(), sample()).normalize_or_identity();
        let v = DVec3::new(sample(), sample(), sample());
        let t = DVec3::new(sample(), sample(), sample());
        let s = DVec3::new(1.5 + sample(), -1.5 + sample(), 1.5 + sample());
        close(q.length(), 1.0);
        close(q.length_squared(), 1.0);
        close3(q.inv_rotate_vec3(q.rotate_vec3(v)), v);
        close3((q * r) * v, q * (r * v));
        close3((q.to_mat3() * r.to_mat3()) * v, (q * r) * v);
        close3(q.to_mat4().transform_vector3(v), q * v);
        close(
            abs_f64(DQuat::from_rotation_matrix(q.to_mat3()).dot(q)),
            1.0,
        );
        close(q.to_mat3().determinant(), 1.0);
        identity3(q.to_mat3() * q.to_mat3().transpose());
        let linear = q.to_mat3() * DMat3::from_diagonal(s);
        identity3(linear.inverse_or_zero() * linear);
        identity3(linear * linear.inverse_or_zero());
        let model = DMat4::from_scale_rotation_translation(s, q, t);
        assert_eq!(
            model,
            DMat4::from_translation(t) * q.to_mat4() * DMat4::from_scale(s)
        );
        let inv = model.inverse_or_zero();
        close(model.determinant(), s.x * s.y * s.z);
        close3(model.transform_point3(v), q * (v * s) + t);
        close3(model.transform_vector3(v), linear * v);
        close3(inv.transform_point3(model.transform_point3(v)), v);
        identity4(model * inv);
        identity4(inv * model);
    }
}

#[test]
fn general_matrices_have_two_sided_inverses() {
    let mut rng = Samples(0x4464);
    for _ in 0..256 {
        let m = DMat4::from_cols_array(&core::array::from_fn(|i| {
            let d = if i % 5 == 0 { 4.0 } else { 0.0 };
            d + 2.0 * rng.unit() - 1.0
        }));
        let inv = m.inverse_or_zero();
        identity4(m * inv);
        identity4(inv * m);
        close(m.determinant() * inv.determinant(), 1.0);
        close(m.transpose().determinant(), m.determinant());
        let swapped = DMat4::from_cols(m.y_axis, m.x_axis, m.z_axis, m.w_axis);
        close(swapped.determinant(), -m.determinant());
    }
}

#[test]
fn right_handed_camera_maps_bounds_and_rejects_degenerate_bases() {
    let eye = DVec3::new(3.0, 4.0, 5.0);
    let view = DMat4::look_at_rh(eye, DVec3::ZERO, DVec3::Y);
    close3(view.transform_point3(eye), DVec3::ZERO);
    close3(view.transform_point3(DVec3::ZERO), -DVec3::Z * eye.length());
    close(view.determinant(), 1.0);
    assert_eq!(DMat4::look_at_rh(eye, eye, DVec3::Y), DMat4::ZERO);
    assert_eq!(DMat4::look_at_rh(eye, DVec3::ZERO, eye), DMat4::ZERO);
    assert_eq!(
        DMat4::look_at_rh(DVec3::ZERO, -DVec3::Z * f64::MAX, DVec3::Y * f64::MAX),
        DMat4::IDENTITY
    );
    let m = DMat4::orthographic_rh(-2.0, 6.0, -1.0, 3.0, 0.5, 100.0);
    close3(
        m.transform_point3(DVec3::new(-2.0, -1.0, -0.5)),
        DVec3::new(-1.0, -1.0, 0.0),
    );
    close3(m.transform_point3(DVec3::new(6.0, 3.0, -100.0)), DVec3::ONE);
    let max = f64::MAX;
    let m = DMat4::orthographic_rh(-max, max, max * 0.5, max, -max, max);
    close3(m.transform_point3(DVec3::new(max, max, -max)), DVec3::ONE);
    for far in [0.5, f64::NAN, f64::INFINITY] {
        assert_eq!(
            DMat4::orthographic_rh(0.0, 1.0, 0.0, 1.0, 0.5, far),
            DMat4::ZERO
        );
    }
}

#[cfg(feature = "bytemuck")]
#[test]
fn pod_layout_matches_column_major_binary64_arrays() {
    fn layout<T: bytemuck::Pod + bytemuck::Zeroable>(lanes: usize) {
        assert_eq!(size_of::<T>(), lanes * size_of::<f64>());
        assert_eq!(align_of::<T>(), align_of::<f64>());
        assert!(bytemuck::bytes_of(&T::zeroed()).iter().all(|&x| x == 0));
    }
    layout::<DVec3>(3);
    layout::<DVec4>(4);
    layout::<DQuat>(4);
    layout::<DMat3>(9);
    layout::<DMat4>(16);
    let q = DQuat::from_xyzw(2.0, 3.0, 5.0, 7.0);
    assert_eq!(bytemuck::cast::<_, [f64; 4]>(q), [2.0, 3.0, 5.0, 7.0]);
    let m = DMat3::from_cols_array(&core::array::from_fn(|i| i as f64));
    assert_eq!(bytemuck::cast::<_, [f64; 9]>(m), m.to_cols_array());
    let n = DMat4::from_cols_array(&core::array::from_fn(|i| i as f64));
    assert_eq!(bytemuck::cast::<_, [f64; 16]>(n), n.to_cols_array());
}

#[cfg(feature = "glam")]
#[test]
fn glam_roundtrips_preserve_bits_and_column_order() {
    let a = [
        -0.0,
        f64::from_bits(1),
        f64::from_bits(0x7ff8_0000_0000_1234),
        1.0 + f64::EPSILON,
    ];
    let v = glam::DVec4::from(DVec4::from_array(a));
    assert_eq!(v.to_array().map(f64::to_bits), a.map(f64::to_bits));
    assert_eq!(
        DVec4::from(v).to_array().map(f64::to_bits),
        a.map(f64::to_bits)
    );
    let q = DQuat::from(glam::DQuat::from_array(a));
    assert_eq!([q.x, q.y, q.z, q.w].map(f64::to_bits), a.map(f64::to_bits));
    assert_eq!(
        glam::DQuat::from(q).to_array().map(f64::to_bits),
        a.map(f64::to_bits)
    );
    let m = DMat3::from_cols_array(&core::array::from_fn(|i| i as f64 + 1.0e-12));
    let g = glam::DMat3::from(m);
    assert_eq!(g.to_cols_array(), m.to_cols_array());
    assert_eq!(DMat3::from(g), m);
    let n = DMat4::from_cols_array(&core::array::from_fn(|i| i as f64 + 1.0e-12));
    let g = glam::DMat4::from(n);
    assert_eq!(g.to_cols_array(), n.to_cols_array());
    assert_eq!(DMat4::from(g), n);
}

#[test]
fn binary64_mixed_lanes_match_independent_scalar_expressions() {
    use verim::simd::{Simd64, Simd64Kernel, SimdLevel, SimdMode, dispatch_simd64, dot3_f64};

    struct Sweep;
    impl Simd64Kernel for Sweep {
        type Output = ();

        #[inline(always)]
        fn call<S: Simd64>(self, s: S) {
            let mut samples = Samples(0x3908_5c7d_b126_9af3);
            for _ in 0..4096 {
                // Keep all products finite, including subnormal and underflowing ones.
                let mut generate = || {
                    core::array::from_fn(|_| {
                        let bits = samples.next();
                        f64::from_bits(
                            (bits & 0x800f_ffff_ffff_ffff) | (((bits >> 52) % 1533) << 52),
                        )
                    })
                };
                let a = generate();
                let b = generate();
                let c = generate();
                let x = s.from_array(a);
                let y = s.from_array(b);
                let z = s.from_array(c);
                let dot = s.to_array(dot3_f64(s, [x, y, z], [y, z, x]));
                let root = s.to_array(s.sqrt(s.abs(x)));
                let mac = s.to_array(s.mul_add_separate(x, y, z));
                let quotient = s.to_array(s.div(x, y));
                for i in 0..S::LANES {
                    let (u, v, w) = (a[i], b[i], c[i]);
                    assert_eq!(dot[i].to_bits(), ((u * v + v * w) + w * u).to_bits());
                    assert_eq!(root[i].to_bits(), verim::sqrt_f64(abs_f64(u)).to_bits());
                    assert_eq!(mac[i].to_bits(), (u * v + w).to_bits());
                    assert_eq!(quotient[i].to_bits(), (u / v).to_bits());
                }
            }
        }
    }
    let _guard = verim::fp_guard::DeterministicFpGuard::enter();
    for mode in [SimdMode::Scalar4, SimdMode::Wide4, SimdMode::Auto] {
        dispatch_simd64(SimdLevel::resolve(mode), Sweep);
    }
}

#[test]
fn dot3_f64_overflow_opposite_sign_canonicalizes_nan_across_backends() {
    use verim::simd::{Simd64, Simd64Kernel, SimdLevel, SimdMode, dispatch_simd64, dot3_f64};

    struct Overflow;
    impl Simd64Kernel for Overflow {
        type Output = [u64; 4];

        #[inline(always)]
        fn call<S: Simd64>(self, s: S) -> [u64; 4] {
            let a = [s.splat(f64::MAX), s.splat(-f64::MAX), s.splat(0.0)];
            let b = [s.splat(2.0), s.splat(2.0), s.splat(1.0)];
            let out = s.to_array(dot3_f64(s, a, b));
            for lane in out.iter().take(S::LANES) {
                assert!(lane.is_nan());
                assert_eq!(lane.to_bits(), f64::NAN.to_bits());
            }
            out.map(f64::to_bits)
        }
    }

    let _guard = verim::fp_guard::DeterministicFpGuard::enter();
    let reference = dispatch_simd64(SimdLevel::resolve(SimdMode::Scalar4), Overflow);
    for mode in [SimdMode::Wide4, SimdMode::Auto] {
        let got = dispatch_simd64(SimdLevel::resolve(mode), Overflow);
        assert_eq!(got[..2], reference[..2]);
    }
}
