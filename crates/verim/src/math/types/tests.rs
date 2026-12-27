//! Unit tests for Route-A math types.

use super::super::scalar::{abs_f32, max_f32, min_f32};
use super::*;

#[test]
fn large_finite_aabb3_center_does_not_overflow() {
    let big = f32::MAX;
    let bounds = Aabb3::new(Vec3::new(big, -big, -big), Vec3::new(big, -big, big));
    assert_eq!(bounds.center(), Vec3::new(big, -big, 0.));
}

#[test]
fn singular_before_scaling_stays_singular() {
    let block = SymMat2 {
        xx: 9.0,
        xy: 3.0,
        yy: 1.0,
    };
    assert_eq!(block.inverse_or_zero(), SymMat2::default());
    let sym = SymMat3 {
        xx: 9.0,
        xy: 3.0,
        yy: 1.0,
        zz: 9.0,
        ..SymMat3::ZERO
    };
    assert_eq!(sym.inverse_or_zero(), SymMat3::ZERO);
    let m = Mat3 {
        x_axis: Vec3::new(9.0, 3.0, 0.0),
        y_axis: Vec3::new(3.0, 1.0, 0.0),
        z_axis: Vec3::Z * 9.0,
    };
    assert_eq!(m.solve_or_zero(Vec3::X), Vec3::ZERO);
}

#[test]
fn matrix_narrowing_checks_the_whole_result() {
    let tiny = f32::MIN_POSITIVE / 8.0;
    assert_eq!(
        SymMat2 {
            xx: tiny,
            xy: 0.0,
            yy: tiny
        }
        .inverse_or_zero(),
        SymMat2::default()
    );
    assert_eq!(
        SymMat3::from_diagonal(Vec3::splat(tiny)).inverse_or_zero(),
        SymMat3::ZERO
    );
    let m = Mat3 {
        x_axis: Vec3::X * 0.5,
        ..Mat3::IDENTITY
    };
    assert_eq!(m.solve_or_zero(Vec3::new(f32::MAX, 1.0, 0.0)), Vec3::ZERO);
}

#[test]
fn normalization_rescales_extreme_finite_vectors() {
    for x in [1.0e20, f32::MAX, 1.0e-15, 1.1e-20] {
        assert_eq!(Vec2::new(x, 0.0).normalize_or_zero(), Vec2::X);
        assert_eq!(Vec3::new(x, 0.0, 0.0).normalize_or_zero(), Vec3::X);
        assert!(abs_f32(Vec2::splat(x).normalize_or_zero().length() - 1.0) < 1.0e-6);
        assert!(abs_f32(Vec3::splat(x).normalize_or_zero().length() - 1.0) < 1.0e-6);
    }
    for x in [0.0, 1.0e-30, f32::NAN, f32::INFINITY] {
        assert_eq!(Vec2::new(x, 0.0).normalize_or_zero(), Vec2::ZERO);
        assert_eq!(Vec3::new(x, 0.0, 0.0).normalize_or_zero(), Vec3::ZERO);
    }
}

#[test]
fn half_turns_choose_the_same_twist_and_interpolation_arc() {
    let q = Quat::from_xyzw(1.0, 0.0, 0.0, 0.0);
    for axis in [Vec3::X, -Vec3::X] {
        assert_eq!(q.twist_angle(axis), core::f32::consts::PI);
        assert_eq!((-q).twist_angle(axis), core::f32::consts::PI);
    }
    assert_eq!(q.twist_angle(Vec3::Y).to_bits(), 0);
    for t in [0.25, 0.5, 0.75] {
        let expected = Quat::IDENTITY.nlerp(q, t);
        assert_eq!(Quat::IDENTITY.nlerp(-q, t), expected);
        assert_eq!((-Quat::IDENTITY).nlerp(q, t), expected);
    }
}

#[test]
fn quat_rotation_and_hemisphere_canonicalization_work() {
    let q = Quat::from_axis_angle(Vec3::Z, core::f32::consts::FRAC_PI_2);
    let v = q.rotate(Vec3::X);
    assert!(abs_f32(v.x) < 1.0e-5);
    assert!(abs_f32(v.y - 1.0) < 1.0e-5);
    assert!(abs_f32(v.z) < 1.0e-5);

    let neg_q = Quat::from_xyzw(-q.x, -q.y, -q.z, -q.w);
    assert_eq!(q.canonical_hemisphere(), neg_q.canonical_hemisphere());
}

#[test]
fn sym_mat3_diagonal_rotation_matches_mat3() {
    let q = Quat::from_axis_angle(Vec3::new(0.0, 1.0, 0.0), 0.7);
    let r = Mat3::from_quat(q);
    let diag = Vec3::new(2.0, 3.0, 5.0);
    let world_i = SymMat3::rotate_diagonal(r, diag);
    let v = Vec3::new(1.0, -2.0, 0.5);
    let a = world_i.mul_vec3(v);
    let local = q.inv_rotate(v);
    let b = q.rotate(Vec3::new(
        local.x * diag.x,
        local.y * diag.y,
        local.z * diag.z,
    ));
    assert!((a - b).length() < 1.0e-5);

    // Verify `rotate_sym` + `inverse_or_zero` round-trip.
    let full = SymMat3 {
        xx: 4.0,
        yy: 5.0,
        zz: 6.0,
        xy: 0.5,
        xz: -0.25,
        yz: 0.75,
    };
    let rot_full = SymMat3::rotate_sym(r, full);
    let inv_rot = rot_full.inverse_or_zero();
    let roundtrip = inv_rot.mul_vec3(rot_full.mul_vec3(v));
    assert!((roundtrip - v).length() < 1.0e-4);

    // Pre-scaled inversion works across 1 cm cubes (`1e-8`) and heavy ships (`2e-7` & `1e15`).
    for &scale in &[1.0e-8, 1.667e-8_f32, 2.0e-7_f32, 1.0e15_f32] {
        let m = SymMat3::from_diagonal(Vec3::splat(scale));
        let general = Mat3 {
            x_axis: Vec3::X * scale,
            y_axis: Vec3::Y * scale,
            z_axis: Vec3::Z * scale,
        };
        assert_eq!(general.solve_or_zero(Vec3::splat(scale)), Vec3::splat(1.0));
        let inv = m.inverse_or_zero();
        assert!(
            abs_f32(inv.xx * scale - 1.0) < 1.0e-5,
            "scale={scale} inv={inv:?}"
        );
        let m2 = SymMat2 {
            xx: scale,
            xy: 0.0,
            yy: scale,
        };
        let inv2 = m2.inverse_or_zero();
        assert!(
            abs_f32(inv2.xx * scale - 1.0) < 1.0e-5,
            "scale2={scale} inv2={inv2:?}"
        );
    }

    // Non-symmetric Mat3::solve_or_zero works on tiny scales too.
    let m3 = Mat3 {
        x_axis: Vec3::new(2.0e-8, 1.0e-8, 0.0),
        y_axis: Vec3::new(-1.0e-8, 3.0e-8, 0.5e-8),
        z_axis: Vec3::new(0.0, -0.5e-8, 4.0e-8),
    };
    let x_expected = Vec3::new(1.5, -2.0, 0.75);
    let rhs = m3.mul_vec3(x_expected);
    let x_solved = m3.solve_or_zero(rhs);
    assert!((x_solved - x_expected).length() < 1.0e-5);
}

#[test]
fn duff_orthonormal_basis_is_right_handed_and_neg_zero_invariant() {
    let normals = [
        Vec3::X,
        -Vec3::X,
        Vec3::Y,
        -Vec3::Y,
        Vec3::Z,
        -Vec3::Z,
        Vec3::new(0.6, 0.8, 0.0),
        Vec3::new(0.6, 0.8, -0.0),
        Vec3::new(1.0, -2.0, 3.0).normalize_or_zero(),
    ];
    for n in normals {
        let (t1, t2) = build_orthonormal_basis(n);
        assert!(abs_f32(t1.length() - 1.0) < 1.0e-5);
        assert!(abs_f32(t2.length() - 1.0) < 1.0e-5);
        assert!(abs_f32(t1.dot(n)) < 1.0e-5);
        assert!(abs_f32(t2.dot(n)) < 1.0e-5);
        assert!(abs_f32(t1.dot(t2)) < 1.0e-5);
        assert!((t1.cross(t2) - n).length() < 1.0e-5);
    }
    let b_pos = build_orthonormal_basis(Vec3::new(0.6, 0.8, 0.0));
    let b_neg = build_orthonormal_basis(Vec3::new(0.6, 0.8, -0.0));
    assert_eq!(b_pos, b_neg);
}

#[test]
fn sym_mat3_small_inertia_spd_and_rotation_preserve_accuracy() {
    let q = Quat::from_axis_angle(
        Vec3::new(1.0, 2.0, -1.5).normalize_or_zero(),
        core::f32::consts::FRAC_PI_4,
    );
    let r = Mat3::from_quat(q);

    // Valid small inertias near 1e-20..1e-18 must pass `is_positive_definite_f64`
    // (where f32 `xx * yy` underflows to 0.0) and survive `rotate_sym` + `inverse_or_zero`.
    for diag in [
        Vec3::splat(1.0e-20),
        Vec3::new(2.0e-20, 1.0e-20, 1.0e-20),
        Vec3::splat(5.0e-19),
        Vec3::new(1.0e-20, 1.0e-16, 1.0e-16),
        Vec3::new(5.2e-8, 5.0e-8, 5.2e-8),
        Vec3::new(2.0, 3.0, 5.0),
    ] {
        let local = SymMat3::from_diagonal(diag);
        assert!(local.is_positive_definite_f64(), "local={local:?}");

        let rot_sym = SymMat3::rotate_sym(r, local);
        let rot_diag = SymMat3::rotate_diagonal(r, diag);
        let scale = max_f32(diag.x, max_f32(diag.y, diag.z));
        if scale < 1.0e-12 {
            assert_eq!(rot_sym, rot_diag);
        } else {
            for (a, b) in [
                (rot_sym.xx, rot_diag.xx),
                (rot_sym.yy, rot_diag.yy),
                (rot_sym.zz, rot_diag.zz),
                (rot_sym.xy, rot_diag.xy),
                (rot_sym.xz, rot_diag.xz),
                (rot_sym.yz, rot_diag.yz),
            ] {
                assert!(abs_f32(a - b) <= 1.0e-5 * scale);
            }
        }
        assert!(rot_sym.is_positive_definite_f64(), "rot={rot_sym:?}");

        // Every non-zero entry must be a normal f32 (never an IEEE subnormal).
        for entry in [
            rot_sym.xx, rot_sym.yy, rot_sym.zz, rot_sym.xy, rot_sym.xz, rot_sym.yz,
        ] {
            assert!(entry == 0.0 || abs_f32(entry) >= f32::MIN_POSITIVE);
        }

        let inv = rot_sym.inverse_or_zero();
        assert!(inv.is_positive_definite_f64(), "inv={inv:?}");
        let probe = Vec3::new(0.4, -0.7, 0.5);
        let rt = inv.mul_vec3(rot_sym.mul_vec3(probe));
        let cond =
            max_f32(diag.x, max_f32(diag.y, diag.z)) / min_f32(diag.x, min_f32(diag.y, diag.z));
        let tol = max_f32(1.0e-5, 8.0 * f32::EPSILON * cond);
        assert!(
            (rt - probe).length() < tol,
            "diag={diag:?} rot={rot_sym:?} inv={inv:?} rt={rt:?} tol={tol}"
        );
    }

    // Indefinite, negative, singular, zero, and non-finite tensors must be rejected.
    let bad_cases = [
        SymMat3::ZERO,
        SymMat3::from_diagonal(Vec3::new(-1.0, 1.0, 1.0)),
        SymMat3::from_diagonal(Vec3::new(1.0, -1.0, -1.0)),
        SymMat3::from_diagonal(Vec3::new(1.0, 0.0, 1.0)),
        SymMat3 {
            xx: 1.0,
            yy: 1.0,
            zz: 1.0,
            xy: 2.0,
            xz: 0.0,
            yz: 0.0,
        },
        SymMat3 {
            xx: 9.0,
            xy: 3.0,
            yy: 1.0,
            zz: 9.0,
            ..SymMat3::ZERO
        },
        SymMat3 {
            xx: 9.0e-20,
            xy: 3.0e-20,
            yy: 1.0e-20,
            zz: 9.0e-20,
            ..SymMat3::ZERO
        },
        SymMat3::from_diagonal(Vec3::new(f32::NAN, 1.0, 1.0)),
        SymMat3::from_diagonal(Vec3::new(f32::INFINITY, 1.0, 1.0)),
        SymMat3 {
            xx: 1.0,
            yy: 1.0,
            zz: 1.0,
            xy: f32::NAN,
            xz: 0.0,
            yz: 0.0,
        },
    ];
    for bad in bad_cases {
        assert!(
            !bad.is_positive_definite_f64(),
            "expected non-SPD rejection for {bad:?}"
        );
    }
}

#[test]
fn planar_vectors_matrices_and_rotations() {
    let mut d = DVec2::from_array([-3., 4.]);
    assert_eq!(d.length(), 5.);
    assert_eq!(d.abs().to_array(), [3., 4.]);
    assert_eq!(d.min(DVec2::ZERO).max(-DVec2::ONE), -DVec2::X);
    assert_eq!(d.clamp(DVec2::ZERO, DVec2::ONE), DVec2::Y);
    assert_eq!(DVec2::X.lerp(DVec2::Y, 0.5), 0.5 * DVec2::ONE);
    d *= 2.;
    d /= 2.;
    d += DVec2::X;
    d -= DVec2::X;
    assert_eq!(d.normalize_or_zero(), d / 5.);
    assert_eq!(Aabb2::new(Vec2::X, Vec2::Y).center(), Vec2::splat(0.5));
    let q = Rot2 { cos: 0., sin: 1. };
    assert_eq!(q.dot(Rot2::IDENTITY), 0.);
    assert!((q.to_radians() - core::f32::consts::FRAC_PI_2).abs() < 1e-5);
    let mid = Rot2::IDENTITY.nlerp(q, 0.5);
    assert!(mid.dot(Rot2::IDENTITY.slerp(q, 0.5)) > 0.99999);
    assert!(mid.dot(Rot2::IDENTITY.integrate_angular_velocity(q.to_radians(), 0.5)) > 0.99999);
    assert_eq!(q.normalize_or_identity_eps(1.), Rot2::IDENTITY);
    assert_eq!(q.normalize_or_zero_eps(0.), q);
    let m = Mat2::from_rot2(q);
    assert_eq!(m.transpose().mul_vec2(Vec2::Y), Vec2::X);
    assert_eq!(m.solve_or_zero(Vec2::Y), Vec2::X);
    assert_eq!(
        Mat2 {
            x_axis: Vec2::X,
            y_axis: Vec2::X
        }
        .solve_or_zero(Vec2::Y),
        Vec2::ZERO
    );
    let a = SymMat2::from_diagonal(Vec2::X) + SymMat2::from_diagonal(Vec2::Y) + SymMat2::ZERO;
    assert_eq!(a.mul_vec2(Vec2::ONE), Vec2::ONE);
}

#[test]
fn planar_release_nan_and_backend_parity() {
    use crate::simd::{Simd, SimdDispatch, SimdLevel, SimdMode, dispatch_simd};
    struct Probe(f32);
    impl SimdDispatch for Probe {
        type Output = [u32; 4];
        #[inline(always)]
        fn call<S: Simd>(self, s: S) -> Self::Output {
            let mut lanes = [0.; 8];
            s.store_f32s(s.splat_f32(self.0), &mut lanes);
            let x = lanes[0];
            let q = Rot2 { cos: x, sin: 0.5 };
            let u = q.normalize_or_identity_eps(0.);
            let a = u.slerp(Rot2::IDENTITY, 0.35);
            let v = Mat2::from_rot2(q).solve_or_zero(Vec2::X);
            [a.cos, a.sin, v.x, v.y].map(f32::to_bits)
        }
    }
    for x in [0.125, -0.8, f32::MAX, f32::NAN, f32::INFINITY] {
        let bits = dispatch_simd(SimdLevel::Scalar4, Probe(x));
        for mode in [SimdMode::Wide4, SimdMode::Auto] {
            assert_eq!(dispatch_simd(SimdLevel::resolve(mode), Probe(x)), bits);
        }
        assert!(bits.into_iter().all(|b| f32::from_bits(b).is_finite()));
        if !x.is_finite() {
            assert_eq!(&bits[2..], &[0, 0]);
            assert_eq!(DVec2::splat(x as f64).normalize_or_zero(), DVec2::ZERO);
        }
    }
}
