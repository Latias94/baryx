//! Differential contract tests for `verim` math hot paths and cross-ISA parity.

use verim::math::*;
use verim::parity_digest;
use verim::simd::{Scalar4Token, Simd, SimdMode};

// Local traits keep the original method bodies intact. Use fully qualified calls
// at the comparison sites so the inherent methods cannot shadow the oracles.
mod baseline {
    use super::*;

    pub fn acos(x: f32) -> f32 {
        acos_simd(Scalar4Token, Scalar4Token.splat_f32(x)).0[0]
    }

    pub trait Slerp: Sized {
        fn slerp(self, rhs: Self, t: f32) -> Self;
        fn shortest_arc(self, rhs: Self, dot: f32) -> (Self, Self);
        fn normalized_blend(self, rhs: Self, a: f32, b: f32) -> Self;
    }

    impl Slerp for Quat {
        fn slerp(self, rhs: Self, t: f32) -> Self {
            if t == 0.0 {
                return self;
            }
            if t == 1.0 {
                return rhs;
            }
            let dot = self.dot(rhs);
            let (a, b) = self.shortest_arc(rhs, dot);
            let aligned_dot = abs_f32(dot);
            if aligned_dot > 0.9995 {
                return a.normalized_blend(b, 1.0 - t, t);
            }
            let theta = acos(aligned_dot);
            let denominator = sin(theta);
            a.normalized_blend(
                b,
                sin((1.0 - t) * theta) / denominator,
                sin(t * theta) / denominator,
            )
        }

        fn shortest_arc(self, rhs: Self, dot: f32) -> (Self, Self) {
            let dot = if abs_f32(dot) <= 1.0e-5 {
                let product = |lhs, rhs| f64::from(lhs) * f64::from(rhs);
                ((product(self.x, rhs.x) + product(self.y, rhs.y)) + product(self.z, rhs.z))
                    + product(self.w, rhs.w)
            } else {
                f64::from(dot)
            };
            if dot == 0.0 {
                (self.canonical_hemisphere(), rhs.canonical_hemisphere())
            } else if dot < 0.0 {
                (self, -rhs)
            } else {
                (self, rhs)
            }
        }

        fn normalized_blend(self, rhs: Self, a: f32, b: f32) -> Self {
            Self {
                x: (self.x * a) + (rhs.x * b),
                y: (self.y * a) + (rhs.y * b),
                z: (self.z * a) + (rhs.z * b),
                w: (self.w * a) + (rhs.w * b),
            }
            .normalize()
        }
    }

    pub trait Normalize {
        fn normalize_or_zero(self) -> Self;
    }

    impl Normalize for Vec3 {
        fn normalize_or_zero(self) -> Self {
            let len_sq = self.length_squared();
            if len_sq.is_finite() && len_sq > SUBNORMAL_FLUSH_THRESHOLD {
                return self * (1.0 / sqrt_f32(len_sq));
            }
            let scale = max_f32(max_f32(abs_f32(self.x), abs_f32(self.y)), abs_f32(self.z));
            if !self.is_finite() || scale == 0.0 {
                return Self::ZERO;
            }
            // Divide directly: the reciprocal of a near-MAX scale can be subnormal.
            let scaled = Self::new(self.x / scale, self.y / scale, self.z / scale);
            let len = scaled.length();
            if scale <= SUBNORMAL_FLUSH_THRESHOLD / len {
                return Self::ZERO;
            }
            (scaled * (1.0 / len)).flush_subnormal()
        }
    }

    pub trait Inverse {
        fn inverse_or_zero(self) -> Self;
        fn wide_columns(self) -> [[f64; 4]; 4];
    }

    impl Inverse for Mat4 {
        fn inverse_or_zero(self) -> Self {
            if !self.is_finite() {
                return Self::ZERO;
            }
            let [x, y, z, w] = self.wide_columns();
            let xy = Minors::new(x, y);
            let zw = Minors::new(z, w);
            let terms = xy.det_terms(zw);
            let determinant = terms.into_iter().sum::<f64>();
            let error_bound = (8.0 * f64::EPSILON) * terms.into_iter().map(abs_f64).sum::<f64>();
            if abs_f64(determinant) <= error_bound {
                return Self::ZERO;
            }

            let scale = 1.0 / determinant;
            // Transpose the cofactor matrix to obtain the adjugate.
            let inverse = Self::from_cols(
                zw.cofactor_column(y, scale),
                zw.cofactor_column(x, -scale),
                xy.cofactor_column(w, scale),
                xy.cofactor_column(z, -scale),
            )
            .transpose();
            if inverse.is_finite() {
                inverse
            } else {
                Self::ZERO
            }
        }

        fn wide_columns(self) -> [[f64; 4]; 4] {
            [self.x_axis, self.y_axis, self.z_axis, self.w_axis]
                .map(|v| [v.x, v.y, v.z, v.w].map(f64::from))
        }
    }

    /// The six two-row determinants of a pair of columns.
    #[derive(Copy, Clone)]
    struct Minors {
        m01: f64,
        m02: f64,
        m03: f64,
        m12: f64,
        m13: f64,
        m23: f64,
    }

    impl Minors {
        fn new(a: [f64; 4], b: [f64; 4]) -> Self {
            Self {
                m01: a[0] * b[1] - a[1] * b[0],
                m02: a[0] * b[2] - a[2] * b[0],
                m03: a[0] * b[3] - a[3] * b[0],
                m12: a[1] * b[2] - a[2] * b[1],
                m13: a[1] * b[3] - a[3] * b[1],
                m23: a[2] * b[3] - a[3] * b[2],
            }
        }

        fn det_terms(self, rhs: Self) -> [f64; 6] {
            [
                self.m01 * rhs.m23,
                -self.m02 * rhs.m13,
                self.m03 * rhs.m12,
                self.m12 * rhs.m03,
                -self.m13 * rhs.m02,
                self.m23 * rhs.m01,
            ]
        }

        fn cofactor_column(self, [a, b, c, d]: [f64; 4], scale: f64) -> Vec4 {
            Vec4::new(
                canonicalize_zero_f32(
                    (((b * self.m23 - c * self.m13) + d * self.m12) * scale) as f32,
                ),
                canonicalize_zero_f32(
                    (((-a * self.m23 + c * self.m03) - d * self.m02) * scale) as f32,
                ),
                canonicalize_zero_f32(
                    (((a * self.m13 - b * self.m03) + d * self.m01) * scale) as f32,
                ),
                canonicalize_zero_f32(
                    (((-a * self.m12 + b * self.m02) - c * self.m01) * scale) as f32,
                ),
            )
        }
    }
}

#[test]
fn digest_is_identical_across_all_simd_modes() {
    let reference = parity_digest(SimdMode::Scalar4);
    for mode in [SimdMode::Wide4, SimdMode::Auto] {
        assert_eq!(parity_digest(mode), reference, "{mode:?}");
    }
}

fn edges() -> impl Iterator<Item = f32> {
    [
        0.0,
        f32::MIN_POSITIVE,
        SUBNORMAL_FLUSH_THRESHOLD,
        sqrt_f32(SUBNORMAL_FLUSH_THRESHOLD),
        sqrt_f32(f32::MAX),
        1.0e-5,
        0.5,
        0.9995,
        1.0,
        1024.0,
        f32::MAX,
    ]
    .into_iter()
    .flat_map(|x| [next_down_f32(x), x, next_up_f32(x)])
    .chain([
        f32::NAN,
        f32::from_bits(0x7f80_0123),
        f32::from_bits(0x7fc0_abcd),
    ])
    .flat_map(|x| [x, -x])
}

struct Samples(u32);

impl Samples {
    fn bits(&mut self) -> u32 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 17;
        self.0 ^= self.0 << 5;
        self.0
    }

    fn signed(&mut self) -> f32 {
        (self.bits() as i32) as f32 / 2_147_483_648.0
    }
}

#[test]
fn acos_matches_both_sides_of_every_branch() {
    let check = |x: f32| {
        assert_eq!(
            acos(x).to_bits(),
            baseline::acos(x).to_bits(),
            "{:08x}",
            x.to_bits()
        )
    };
    edges().for_each(check);
    for exp in 0..=255 {
        for frac in [0, 1, 0x3f_ffff, 0x40_0000, 0x7f_fffe, 0x7f_ffff] {
            let x = f32::from_bits((exp << 23) | frac);
            check(x);
            check(-x);
        }
    }
    for center in [0.5_f32, 1.0] {
        for bits in center.to_bits() - 4096..=center.to_bits() + 4096 {
            check(f32::from_bits(bits));
            check(-f32::from_bits(bits));
        }
    }
    let mut samples = Samples(0xf132_39bc);
    for _ in 0..16384 {
        check(f32::from_bits(samples.bits()));
        check(samples.signed());
    }
}

fn check_slerp(a: Quat, b: Quat, t: f32) {
    let bits = |q: Quat| [q.x, q.y, q.z, q.w].map(f32::to_bits);
    let actual = a.slerp(b, t);
    let expected = baseline::Slerp::slerp(a, b, t);
    let aligned_dot = abs_f32(a.dot(b));
    if !(0.0..=1.0).contains(&t) || t == 0.0 || t == 1.0 || aligned_dot > 0.9995 {
        assert_eq!(bits(actual), bits(expected), "{a:?} {b:?} t={t:?}");
    } else if aligned_dot == 0.9995 {
        assert_eq!(bits(actual), bits(a.nlerp(b, t)), "{a:?} {b:?} t={t:?}");
    } else {
        assert_eq!(
            bits(actual),
            bits(a.slerp(-b, t)),
            "sign invariance {a:?} {b:?} t={t:?}"
        );
        for (got, want) in [actual.x, actual.y, actual.z, actual.w]
            .into_iter()
            .zip([expected.x, expected.y, expected.z, expected.w])
        {
            if want.is_finite() {
                assert!(
                    abs_f32(got - want) < 2.0e-6,
                    "{a:?} {b:?} t={t:?}: got={actual:?} expected={expected:?}"
                );
            } else {
                assert_eq!(got.to_bits(), want.to_bits(), "{a:?} {b:?} t={t:?}");
            }
        }
    }
}

#[test]
fn slerp_matches_endpoints_arc_ties_cutoffs_and_extrapolation() {
    let q = Quat::from_xyzw(0.5, -0.5, 0.5, -0.5);
    let orthogonal = Quat::from_xyzw(0.5, 0.5, -0.5, -0.5);
    // The binary32 dot rounds to zero, but the binary64 tie-breaker is negative.
    let start = Quat::from_xyzw(0.5, 0.5, 0.5, 0.5);
    let end = Quat::from_xyzw(-0.5, -0.5, next_down_f32(0.5), 0.5);
    for t in edges().chain([-2.5, 0.125, 0.75, 1.25, 651.5, 652.5]) {
        check_slerp(q, q, t);
        check_slerp(q, -q, t);
        check_slerp(q, orthogonal, t);
        check_slerp(-q, -orthogonal, t);
        check_slerp(start, end, t);
        check_slerp(start, -end, t);
        for w in edges() {
            // The identity makes the aligned dot exactly |w| for finite w.
            let x = sqrt_f32(max_zero_f32(1.0 - w * w));
            let rhs = Quat::from_xyzw(x, -0.0, 0.0, w);
            check_slerp(Quat::IDENTITY, rhs, t);
            check_slerp(rhs, Quat::IDENTITY, t);
        }
    }
    let mut samples = Samples(0x8675_3109);
    for _ in 0..4096 {
        let mut unit = || {
            Quat::from_xyzw(
                samples.signed(),
                samples.signed(),
                samples.signed(),
                samples.signed(),
            )
            .normalize()
        };
        let (a, b) = (unit(), unit());
        check_slerp(a, b, samples.signed() * 3.0);
        check_slerp(a, b, f32::from_bits(samples.bits()));
    }
}

#[test]
fn symmetric_inverse_accepts_indefinite_matrices_with_positive_determinant() {
    // Eigenvalues 5, -1, -1 give a positive determinant but a negative leading 2x2 minor.
    let m = SymMat3 {
        xx: 1.0,
        yy: 1.0,
        zz: 1.0,
        xy: 2.0,
        xz: 2.0,
        yz: 2.0,
    };
    assert!(!m.is_positive_definite_f64());
    assert_eq!(
        m.inverse_or_zero(),
        SymMat3 {
            xx: -0.6,
            yy: -0.6,
            zz: -0.6,
            xy: 0.4,
            xz: 0.4,
            yz: 0.4,
        }
    );
}

#[test]
fn normalization_flushes_only_default_binary32_outputs_below_threshold() {
    let limit = SUBNORMAL_FLUSH_THRESHOLD;
    for y in [
        -0.0,
        f32::from_bits(1),
        -next_down_f32(limit),
        limit,
        -limit,
        next_up_f32(limit),
    ] {
        let expected = if abs_f32(y) < limit { 0 } else { y.to_bits() };
        // Exact powers of two exercise the fast path, rescaling, and squared-length overflow.
        for scale in [
            1.0,
            f32::from_bits((127 - 40) << 23),
            f32::from_bits((127 + 80) << 23),
        ] {
            let v2 = Vec2::new(scale, scale * y);
            let v3 = Vec3::new(scale, scale * y, -0.0);
            let v4 = Vec4::new(scale, scale * y, -0.0, 0.0);
            // The smallest component can round away when scaling down.
            let exact = canonicalize_zero_f32((scale * y) / scale).to_bits();
            for value in [
                v2.normalize_or_zero().y,
                v3.normalize_or_zero().y,
                v4.normalize_or_zero().y,
            ] {
                assert_eq!(value.to_bits(), expected, "scale={scale:e} y={y:e}");
            }
            for value in [
                v2.normalize_or_zero_eps(0.0).y,
                v3.normalize_or_zero_eps(0.0).y,
                v4.normalize_or_zero_eps(0.0).y,
            ] {
                assert_eq!(value.to_bits(), exact, "scale={scale:e} y={y:e}");
            }
        }
    }
    let tiny = -f64::from_bits(1);
    let v = DVec3::new(1.0, tiny, -0.0).normalize_or_zero();
    assert_eq!(v.y.to_bits(), tiny.to_bits());
    assert_eq!(v.z.to_bits(), 0);
    assert_eq!(
        DVec2::new(1.0, tiny).normalize_or_zero().y.to_bits(),
        tiny.to_bits()
    );
}

#[test]
fn normalize_matches_overflow_underflow_and_flush_boundaries() {
    let check = |v: Vec3| {
        let bits = |u: Vec3| [u.x, u.y, u.z].map(f32::to_bits);
        assert_eq!(
            bits(v.normalize_or_zero()),
            // The original fast path left tiny components and negative zeros intact.
            bits(baseline::Normalize::normalize_or_zero(v).flush_subnormal()),
            "{v:?}"
        );
    };
    for x in edges() {
        for y in edges() {
            for z in edges() {
                check(Vec3::new(x, y, z));
            }
        }
    }
    let mut samples = Samples(0x66ae_72e3);
    for _ in 0..16384 {
        let mut raw = || f32::from_bits(samples.bits());
        check(Vec3::new(raw(), raw(), raw()));
        check(Vec3::new(
            samples.signed(),
            samples.signed(),
            samples.signed(),
        ));
    }
}

fn check_inverse_exact(m: Mat4) {
    let bits = |v: Mat4| v.to_cols_array().map(f32::to_bits);
    assert_eq!(
        bits(m.inverse_or_zero()),
        bits(baseline::Inverse::inverse_or_zero(m)),
        "{m:?}"
    );
}

fn check_inverse_accurate(m: Mat4) {
    let actual = m.inverse_or_zero();
    let expected = baseline::Inverse::inverse_or_zero(m);
    if expected == Mat4::ZERO {
        assert_eq!(actual, Mat4::ZERO, "{m:?}");
        return;
    }
    assert!(actual.is_finite(), "{m:?}");
    for (got, want) in actual
        .to_cols_array()
        .into_iter()
        .zip(expected.to_cols_array())
    {
        let scale = max_f32(1.0, abs_f32(want));
        assert!(
            abs_f32(got - want) <= 2.5e-4 * scale,
            "{m:?}: got={got} want={want}"
        );
    }
}

#[test]
fn inverse_matches_cancellation_on_both_sides_of_error_bound() {
    // The two nonzero terms are 1 - k * 2^-53 and -1. The relative
    // error bound is just below 32 * 2^-53 for positive k.
    for k in 0..=64 {
        let m = Mat4::from_cols(
            Vec4::new(1.0, 0.0, 1.0, 0.0),
            Vec4::Y,
            Vec4::new(1.0, 0.0, 1.0, 1.0 / 16_777_216.0),
            Vec4::new(0.0, 0.0, k as f32 / 536_870_912.0, 1.0),
        );
        assert_eq!(baseline::Inverse::inverse_or_zero(m) == Mat4::ZERO, k < 32);
        check_inverse_exact(m);
        check_inverse_exact(Mat4::from_cols(m.y_axis, m.x_axis, m.z_axis, m.w_axis));
    }
}

#[test]
fn inverse_matches_singular_extreme_and_dense_matrices() {
    check_inverse_exact(Mat4::ZERO);
    check_inverse_exact(Mat4::IDENTITY);
    for x in edges().chain([1.0e-35, 1.0e35]) {
        check_inverse_accurate(Mat4::from_scale(Vec3::splat(x)));
        check_inverse_exact(Mat4::from_scale(Vec3::new(x, f32::MAX, f32::MIN_POSITIVE)));
        for i in 0..16 {
            let mut values = Mat4::IDENTITY.to_cols_array();
            values[i] = x;
            check_inverse_accurate(Mat4::from_cols_array(&values));
        }
    }
    let mut samples = Samples(0xc4ab_5987);
    for _ in 0..8192 {
        let m = Mat4::from_cols_array(&core::array::from_fn(|_| samples.signed()));
        check_inverse_accurate(m);
        check_inverse_exact(Mat4::from_cols(m.x_axis, m.y_axis, m.x_axis, m.w_axis));
        check_inverse_accurate(Mat4::from_cols_array(&core::array::from_fn(|_| {
            f32::from_bits(samples.bits())
        })));
    }
}
