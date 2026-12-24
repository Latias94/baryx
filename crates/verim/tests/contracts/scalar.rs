use super::Samples;
use verim::simd::{Simd, SimdDispatch, SimdLevel, SimdMode, dispatch_simd};
use verim::*;

fn within_ulp(actual: f32, expected: f32, limit: u32, input: f32) {
    if expected.is_nan() {
        assert!(actual.is_nan(), "x={input}: {actual} should be NaN");
    } else if expected.is_infinite() || actual.is_infinite() {
        assert_eq!(actual, expected, "x={input}");
    } else {
        assert!(
            actual.to_bits().abs_diff(expected.to_bits()) <= limit,
            "x={input} ({:#010x}): {actual:e} vs {expected:e}",
            input.to_bits(),
        );
    }
}

#[test]
fn sqrt_binary32_has_canonical_nan_and_preserves_signed_zero() {
    for input in [-1.0, f32::NEG_INFINITY, f32::from_bits(0xff80_0123)] {
        assert_eq!(sqrt_f32(input).to_bits(), f32::NAN.to_bits());
    }
    for input in [0.0_f32, -0.0, f32::INFINITY] {
        assert_eq!(sqrt_f32(input).to_bits(), input.to_bits());
    }
}

#[test]
fn sqrt_binary64_matches_hardware_at_exponent_boundaries_and_random_inputs() {
    let mut random = Samples(41);
    let edges = (0..0x7ff).flat_map(|exponent| {
        [0, 1, (1 << 51) - 1, 1 << 51, (1 << 52) - 1]
            .map(move |mantissa| f64::from_bits((exponent << 52) | mantissa))
    });
    let subnormal_boundaries = (0..52).flat_map(|bit| {
        let value = 1_u64 << bit;
        [value - 1, value, value + 1].map(f64::from_bits)
    });
    let specials = [
        0.0,
        -0.0,
        f64::INFINITY,
        f64::NEG_INFINITY,
        -1.0,
        f64::NAN,
        f64::from_bits(0xfff0_0000_0000_0001),
    ];
    let distributed = (0..65_536).map(|_| f64::from_bits(random.next()));
    for x in edges
        .chain(subnormal_boundaries)
        .chain(specials)
        .chain(distributed)
    {
        let expected = x.sqrt();
        let got = sqrt_f64(x);
        if expected.is_nan() {
            assert_eq!(got.to_bits(), f64::NAN.to_bits());
        } else {
            assert_eq!(got.to_bits(), expected.to_bits(), "sqrt({x:e})");
        }
    }
}

#[test]
fn rounding_matches_binary32_oracles_with_zero_sign_and_nan_payload() {
    let mut random = Samples(84);
    let edges = (0..=254).flat_map(|exponent| {
        // Fraction masks change at every unbiased exponent through 23.
        let midpoint = if (127..150).contains(&exponent) {
            0x0040_0000 >> (exponent - 127)
        } else {
            0x0040_0000
        };
        [0, 1, midpoint - 1, midpoint, midpoint + 1, 0x007f_ffff]
            .map(move |mantissa| f32::from_bits((exponent << 23) | mantissa))
    });
    let ties = (-4096..=4096).flat_map(|i| {
        let half = i as f32 + 0.5;
        [next_down_f32(half), half, next_up_f32(half)]
    });
    let distributed = (0..65_536).map(|_| f32::from_bits(random.next() as u32));
    let specials = [
        0.0,
        -0.0,
        f32::INFINITY,
        f32::NEG_INFINITY,
        f32::NAN,
        f32::from_bits(0xff80_0001),
    ];
    for x in edges
        .flat_map(|v| [v, -v])
        .chain(ties)
        .chain(distributed)
        .chain(specials)
    {
        let expected = if x.is_nan() {
            [x; 4]
        } else {
            [x.floor(), x.ceil(), x.trunc(), x.round_ties_even()]
        };
        let actual = [floor_f32(x), ceil_f32(x), trunc_f32(x), round_rne_f32(x)];
        assert_eq!(
            actual.map(f32::to_bits),
            expected.map(f32::to_bits),
            "x={x}"
        );
    }
    assert_eq!(lerp_f32(-0.0, f32::INFINITY, -0.0).to_bits(), 0x8000_0000);
    assert_eq!(lerp_f32(f32::NAN, -0.0, 1.0).to_bits(), 0x8000_0000);
    assert_eq!(lerp_f32(-4.0, 8.0, 1.25), 11.0);
    assert_eq!(lerp_f64(-4.0, 8.0, 1.25), 11.0);
    assert_eq!(lerp_f64(f64::NAN, -0.0, 1.0).to_bits(), 1 << 63);
}

#[test]
#[allow(clippy::disallowed_methods)] // External oracle uses std's binary64 math.
fn exp_and_log_are_within_two_ulps_across_range_and_exponent_boundaries() {
    let edges = (0..=255).flat_map(|exponent| {
        // The mantissa-range split is at sqrt(2) (fraction 0x3504f3).
        [0, 1, 0x3504f2, 0x3504f3, 0x3504f4, 0x7f_fffe, 0x7f_ffff]
            .map(move |mantissa| f32::from_bits((exponent << 23) | mantissa))
    });
    let transitions = (-151..=129)
        .flat_map(|integer| [f64::from(integer), f64::from(integer) + 0.5])
        .flat_map(|k| [k as f32, (k * core::f64::consts::LN_2) as f32])
        .flat_map(|x| [next_down_f32(x), x, next_up_f32(x)]);
    let mut random = Samples(1234);
    let bits = (0..65_536).map(|_| f32::from_bits(random.next() as u32));
    let exp_range = (-38_912..=33_280).map(|n| n as f32 / 256.0);
    for x in edges
        .flat_map(|v| [v, -v])
        .chain(transitions)
        .chain(exp_range)
        .chain(bits)
    {
        let wide = f64::from(x);
        within_ulp(exp2(x), wide.exp2() as f32, 2, x);
        within_ulp(exp(x), wide.exp() as f32, 2, x);
        within_ulp(log2(x), wide.log2() as f32, 2, x);
        within_ulp(ln(x), wide.ln() as f32, 2, x);
    }

    for exponent in -149..=127 {
        let power = exp2(exponent as f32);
        let bits = if exponent >= -126 {
            ((exponent + 127) as u32) << 23
        } else {
            1 << (exponent + 149)
        };
        assert_eq!(power.to_bits(), bits, "2^{exponent}");
        assert_eq!(log2(power).to_bits(), (exponent as f32).to_bits());
    }
    assert_eq!(exp2(-150.0).to_bits(), 0);
    assert_eq!(exp2(next_up_f32(-150.0)).to_bits(), 1);
    assert_eq!(exp2(128.0), f32::INFINITY);

    let first_nonzero = (-150.0 * core::f64::consts::LN_2) as f32;
    let first_infinite = (128.0 * core::f64::consts::LN_2) as f32;
    assert_eq!(exp(next_down_f32(first_nonzero)).to_bits(), 0);
    assert_eq!(exp(first_nonzero).to_bits(), 1);
    assert!(exp(next_down_f32(first_infinite)).is_finite());
    assert_eq!(exp(first_infinite), f32::INFINITY);
}

#[test]
fn exp_and_log_have_exact_special_value_bits() {
    let nan = f32::NAN.to_bits();
    for f in [exp2, exp] {
        for input in [0.0, -0.0] {
            assert_eq!(f(input).to_bits(), 1.0_f32.to_bits());
        }
        assert_eq!(f(f32::NEG_INFINITY).to_bits(), 0);
        assert_eq!(f(f32::INFINITY), f32::INFINITY);
        for input in [f32::from_bits(0x7fc0_0001), f32::from_bits(0xff80_0123)] {
            assert_eq!(f(input).to_bits(), nan);
        }
    }
    for f in [log2, ln] {
        assert_eq!(f(1.0).to_bits(), 0);
        for input in [0.0, -0.0] {
            assert_eq!(f(input), f32::NEG_INFINITY);
        }
        assert_eq!(f(f32::INFINITY), f32::INFINITY);
        for input in [
            -f32::from_bits(1),
            -1.0,
            f32::NEG_INFINITY,
            f32::from_bits(0x7fc0_0001),
            f32::from_bits(0xff80_0123),
        ] {
            assert_eq!(f(input).to_bits(), nan);
        }
    }
}

#[test]
#[allow(clippy::disallowed_methods)] // Compare against the host's binary64 pow.
fn pow_matches_ieee_special_cases_and_is_within_three_ulps() {
    let special = [
        f32::NEG_INFINITY,
        -f32::MAX,
        -2.0,
        -1.0,
        -0.5,
        -0.0,
        0.0,
        f32::from_bits(1),
        0.5,
        1.0_f32.next_down(),
        1.0,
        1.0_f32.next_up(),
        2.0,
        f32::MAX,
        f32::INFINITY,
        -16_777_215.0,
        16_777_216.0,
        3.0,
        -3.0,
        f32::NAN,
    ];
    for x in special {
        for y in special {
            let reference = f64::from(x).powf(f64::from(y)) as f32;
            let actual = powf(x, y);
            if reference == 0.0 || !reference.is_finite() || reference == 1.0 {
                if reference.is_nan() {
                    assert_eq!(actual.to_bits(), f32::NAN.to_bits());
                } else {
                    assert_eq!(actual.to_bits(), reference.to_bits(), "{x}^{y}");
                }
            } else {
                within_ulp(actual, reference, 3, x);
            }
        }
    }
    let mut random = Samples(5678);
    for _ in 0..32_768 {
        let bits = random.next() as u32 & 0x7fff_ffff;
        let near_one = f32::from_bits(0x3f80_0000 + (bits % 2048) - 1024);
        let base = f32::from_bits(bits);
        let exponent = (random.unit() * 128.0 - 64.0) as f32;
        for (x, y) in [
            (base, exponent),
            (near_one, exponent * 524_288.0),
            (base, exponent * 0.03125),
        ] {
            within_ulp(powf(x, y), f64::from(x).powf(f64::from(y)) as f32, 3, x);
        }
    }
}

struct SimdSweep;

impl SimdDispatch for SimdSweep {
    type Output = ();

    #[inline(always)]
    fn call<S: Simd>(self, s: S) {
        let mut random = Samples(99);
        let check = |input: [f32; 8]| {
            for chunk in input.chunks_exact(S::LANES) {
                let x = s.load_f32s(chunk);
                let (sin_lanes, cos_lanes) = sin_cos_simd(s, x);
                let results = [
                    sin_lanes,
                    cos_lanes,
                    tan_simd(s, x),
                    atan_simd(s, x),
                    exp2_simd(s, x),
                    exp_simd(s, x),
                    log2_simd(s, x),
                    ln_simd(s, x),
                ];
                let oracles: [fn(f32) -> f32; 8] = [sin, cos, tan, atan, exp2, exp, log2, ln];
                for (result, expected) in results.into_iter().zip(oracles) {
                    let mut lane_bits = [0; 8];
                    s.store_u32s(s.f32_to_bits(result), &mut lane_bits);
                    for (&x, &bits) in chunk.iter().zip(&lane_bits) {
                        assert_eq!(bits, expected(x).to_bits(), "{:?}, x={x}", S::LEVEL);
                    }
                }
            }
        };
        check([
            -0.0,
            -150.0,
            -149.0,
            127.75,
            f32::from_bits(1),
            f32::NAN,
            f32::INFINITY,
            f32::NEG_INFINITY,
        ]);
        check([
            f32::from_bits(0xff80_0123),
            next_down_f32(f32::MIN_POSITIVE),
            f32::MIN_POSITIVE,
            next_down_f32(1.0),
            next_up_f32(1.0),
            next_up_f32(-150.0),
            (-150.0 * core::f64::consts::LN_2) as f32,
            (128.0 * core::f64::consts::LN_2) as f32,
        ]);
        for n in -1000..=1000 {
            let x = n as f32;
            let pole = (x + 0.5) * core::f32::consts::PI;
            let mixed = f32::from_bits(random.next() as u32);
            check([
                x,
                x * 0.03125,
                next_down_f32(pole),
                pole,
                next_up_f32(pole),
                mixed,
                -f32::MAX,
                1.0e20,
            ]);
        }
    }
}

#[test]
#[allow(clippy::disallowed_methods)] // Compare tangent with the host's binary64 oracle.
fn trig_and_exp_lanes_match_scalar_and_tangent_matches_oracle_near_poles() {
    for mode in [SimdMode::Scalar4, SimdMode::Wide4, SimdMode::Auto] {
        dispatch_simd(SimdLevel::resolve(mode), SimdSweep);
    }
    for n in -8192..=8192 {
        let x = n as f32 * (1000.0 / 8192.0);
        within_ulp(tan(x), f64::from(x).tan() as f32, 4, x);
    }
    for n in -318..=318 {
        let pole = ((f64::from(n) + 0.5) * core::f64::consts::PI) as f32;
        for x in [next_down_f32(pole), pole, next_up_f32(pole)] {
            within_ulp(tan(x), f64::from(x).tan() as f32, 4, x);
        }
    }
    for x in [1.0e6, 1.0e20, f32::MAX, -f32::MAX] {
        within_ulp(tan(x), f64::from(x).tan() as f32, 4, x);
    }
}
