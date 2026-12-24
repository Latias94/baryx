use super::Samples;
use verim::{Quat, Vec3, quant::*};

fn unit_components(q: Quat) -> [f64; 4] {
    let components = [q.x, q.y, q.z, q.w].map(f64::from);
    let length = components.into_iter().map(|v| v * v).sum::<f64>().sqrt();
    components.map(|v| v / length)
}

#[allow(clippy::disallowed_methods)] // Binary64 oracle for the physical rotation angle.
fn angular_error(a: Quat, b: Quat) -> f64 {
    let a = unit_components(a);
    let b = unit_components(b);
    let dot = a.into_iter().zip(b).map(|(x, y)| x * y).sum::<f64>();
    let sign = if dot < 0.0 { -1.0 } else { 1.0 };
    let distance = a
        .into_iter()
        .zip(b)
        .map(|(x, y)| {
            let difference = x - sign * y;
            difference * difference
        })
        .sum::<f64>()
        .sqrt();
    // The chord on the unit 4D sphere resolves small differences without acos near one.
    4.0 * (0.5 * distance).asin()
}

#[test]
fn smallest_three_wire_layout_and_double_cover() {
    let axes = [
        Quat::from_xyzw(1.0, 0.0, 0.0, 0.0),
        Quat::from_xyzw(0.0, 1.0, 0.0, 0.0),
        Quat::from_xyzw(0.0, 0.0, 1.0, 0.0),
        Quat::IDENTITY,
    ];
    for (index, q) in axes.into_iter().enumerate() {
        assert_eq!(pack_quat_smallest_three_u32(q), index as u32);
        assert_eq!(pack_quat_smallest_three_u32(-q), index as u32);
        assert_eq!(pack_quat_smallest_three_u64(q), index as u64);
        assert_eq!(pack_quat_smallest_three_u64(-q), index as u64);
        assert_eq!(unpack_quat_smallest_three_u32(index as u32), q);
        assert_eq!(unpack_quat_smallest_three_u64(index as u64), q);
        assert_eq!(unpack_quat_smallest_three_u64((3 << 62) | index as u64), q);
    }
    assert_eq!(
        pack_quat_smallest_three_u32(Quat::from_xyzw(1.0, 1.0, 0.0, 0.0)),
        511 << 2
    );
    assert_eq!(
        pack_quat_smallest_three_u32(Quat::from_xyzw(1.0, -1.0, 0.0, 0.0)),
        513 << 2
    );
    assert_eq!(
        pack_quat_smallest_three_u64(Quat::from_xyzw(1.0, 1.0, 0.0, 0.0)),
        524_287 << 2
    );
    for q in [
        Quat::from_xyzw(0.0, -0.0, 0.0, 0.0),
        Quat::from_xyzw(f32::NAN, 1.0, 0.0, 0.0),
        Quat::from_xyzw(0.0, 0.0, f32::NEG_INFINITY, 0.5),
    ] {
        assert_eq!(pack_quat_smallest_three_u32(q), 3);
        assert_eq!(pack_quat_smallest_three_u64(q), 3);
    }
    let saturated_u32 = 3 | (512 << 2) | (512 << 12) | (512 << 22);
    let saturated_u64 = 3 | (524_288 << 2) | (524_288 << 22) | (524_288 << 42);
    for q in [
        unpack_quat_smallest_three_u32(saturated_u32),
        unpack_quat_smallest_three_u64(saturated_u64),
    ] {
        assert!(q.is_finite());
        assert!(verim::abs_f32(q.dot(q) - 1.0) < 2.0e-7);
        assert_eq!(q.w.to_bits(), 0);
    }
}

#[test]
fn smallest_three_accuracy_across_uniform_orientations() {
    let mut random = Samples(0x6241);
    let mut worst_32 = 0.0_f64;
    let mut worst_64 = 0.0_f64;
    for _ in 0..16_384 {
        // Rejection sampling in a 4D ball gives uniformly distributed unit directions.
        let q = loop {
            let [x, y, z, w] = [(); 4].map(|()| (random.unit() * 2.0 - 1.0) as f32);
            let q = Quat::from_xyzw(x, y, z, w);
            let length_squared = q.dot(q);
            if length_squared > 0.0 && length_squared <= 1.0 {
                break q;
            }
        };
        let bits_32 = pack_quat_smallest_three_u32(q);
        let bits_64 = pack_quat_smallest_three_u64(q);
        assert_eq!(bits_32, pack_quat_smallest_three_u32(-q));
        assert_eq!(bits_64, pack_quat_smallest_three_u64(-q));
        let error_32 = angular_error(q, unpack_quat_smallest_three_u32(bits_32));
        let error_64 = angular_error(q, unpack_quat_smallest_three_u64(bits_64));
        if error_32 > worst_32 {
            worst_32 = error_32;
        }
        if error_64 > worst_64 {
            worst_64 = error_64;
        }
    }
    println!("max physical rotation error (rad) u32={worst_32:.9e} u64={worst_64:.9e}");
    // Reconstruction of the largest component magnifies the retained grid error by up to
    // about 2x, and the physical rotation angle is twice the angle on the unit sphere.
    assert!(worst_32 < 0.005);
    assert!(worst_64 < 5.0e-6);
}

#[test]
fn identity_cells_have_three_independent_half_step_errors() {
    // A point just inside each of the three half steps rounds to the exact identity code.
    // Its physical angle from the identity exceeds 0.002 radians (10-bit) or 2e-6 (20-bit).
    let point_in_cell = |max_code| {
        let component = 0.49 * core::f32::consts::FRAC_1_SQRT_2 / max_code;
        Quat::from_xyzw(component, component, component, 1.0)
    };
    let q = point_in_cell(511.0);
    assert_eq!(pack_quat_smallest_three_u32(q), 3);
    assert!(angular_error(q, Quat::IDENTITY) > 0.002);
    let q = point_in_cell(524_287.0);
    assert_eq!(pack_quat_smallest_three_u64(q), 3);
    assert!(angular_error(q, Quat::IDENTITY) > 2.0e-6);
}

#[test]
fn wide_ranges_resolve_values_on_both_sides_of_a_rounded_midpoint() {
    assert_eq!(quantize_u32(-1.0, -1.0e20, 1.0e20, 16), 32767);
    assert_eq!(quantize_u16(-1.0e-20, -1.0, 1.0), 32767);
    assert_eq!(quantize_u16(1.0e-20, -1.0, 1.0), 32768);
    assert_eq!(quantize_u32(1.0, -f32::from_bits(1), 2.0, 1), 1);
    assert_eq!(quantize_u16(0.5, f32::from_bits(1), 1.0), 32767);
    for value in [-f32::from_bits(1), 0.0, f32::from_bits(1)] {
        assert_eq!(
            quantize_u32(value, -f32::MAX, f32::MAX, 1),
            u32::from(value > 0.0)
        );
    }
}

#[test]
fn quantization_is_bounded_with_exact_endpoints_and_even_ties() {
    for bits in [0, 1, 8, 16, 23, 24, 32, u32::MAX] {
        let last = (1_u32 << bits.clamp(1, 24)) - 1;
        assert_eq!(quantize_u32(f32::NEG_INFINITY, -0.0, 10.0, bits), 0);
        assert_eq!(quantize_u32(f32::INFINITY, -0.0, 10.0, bits), last);
        assert_eq!(quantize_u32(f32::NAN, -0.0, 10.0, bits), 0);
        assert_eq!(dequantize_u32(0, -0.0, 10.0, bits).to_bits(), 0x8000_0000);
        assert_eq!(dequantize_u32(last, -0.0, 10.0, bits), 10.0);
        assert_eq!(dequantize_u32(u32::MAX, -0.0, 10.0, bits), 10.0);
        let midpoint = if last == 1 { 0 } else { last.div_ceil(2) };
        assert_eq!(quantize_u32(0.0, -f32::MAX, f32::MAX, bits), midpoint);
        assert!(dequantize_u32(last.div_ceil(2), -f32::MAX, f32::MAX, bits).is_finite());
        assert_eq!(quantize_u32(0.5, 0.0, 1.0, bits), midpoint);
    }
    for (min, max) in [
        (1.0, 0.0),
        (1.0, 1.0),
        (f32::NEG_INFINITY, 9.0),
        (0.0, f32::INFINITY),
        (f32::NAN, 1.0),
    ] {
        assert_eq!(quantize_u16(0.1, min, max), 0);
        assert_eq!(dequantize_u16(65_535, min, max).to_bits(), 0);
    }
    assert_eq!(quantize_u32(0.5, 0.0, 3.0, 2), 0);
    assert_eq!(quantize_u32(1.5, 0.0, 3.0, 2), 2);
    assert_eq!(quantize_u32(2.5, 0.0, 3.0, 2), 2);
    for (value, code) in [(-1.0, -32_767), (0.0, 0), (1.0, 32_767)] {
        assert_eq!(quantize_unit_i16(value), code);
        assert_eq!(dequantize_unit_i16(code), value);
    }
    assert_eq!(dequantize_unit_i16(i16::MIN), -1.0);
    assert_eq!(quantize_unit_i16(f32::NAN), 0);
    assert_eq!(quantize_unit_i16(0.5), 16_384);
    let just_below_a_half_step = f32::from_bits(0x3840_0180);
    assert_eq!(quantize_unit_i16(just_below_a_half_step), 1);
    assert_eq!(quantize_unit_i16(-just_below_a_half_step), -1);

    let min = Vec3::new(-2.0, -1.0, -0.5);
    let max = Vec3::new(2.0, 1.0, 0.5);
    assert_eq!(
        pack_vec3_u16(Vec3::new(-2.0, 0.0, 0.5), min, max),
        [0, 32768, 65535]
    );
    assert_eq!(unpack_vec3_u16([0; 3], min, max), min);
    assert_eq!(unpack_vec3_u16([u16::MAX; 3], min, max), max);
}

#[test]
fn dyadic_i64_quantization_preserves_rne_ties_semi_open_cells_and_bounds() {
    // Ties to even at integer and fractional half-steps.
    for (v, q) in [
        (-2.5, -2),
        (-1.5, -2),
        (-0.5, 0),
        (-0.0, 0),
        (0.0, 0),
        (0.5, 0),
        (1.5, 2),
        (2.5, 2),
    ] {
        assert_eq!(quantize_dyadic_i64(v, 0), q);
    }
    assert_eq!(dequantize_dyadic_i64(0, 16).to_bits(), 0);

    // Half-open cell boundary consistency at 100 km with 16 fractional bits (15.26 um step).
    let fb = 16_u32;
    let step = dequantize_dyadic_i64(1, fb);
    let half = 0.5 * step;
    for cell in [-100_000_i64, -1, 0, 1, 100_000] {
        let base_q = cell << fb;
        let base_x = cell as f64;
        assert_eq!(quantize_dyadic_i64(base_x, fb), base_q);
        assert_eq!(dequantize_dyadic_i64(base_q, fb), base_x);
        // Halfway between (base_q - 1) [odd] and base_q [even] rounds to even base_q.
        assert_eq!(quantize_dyadic_i64(base_x - half, fb), base_q);
        // Halfway between base_q [even] and (base_q + 1) [odd] rounds to even base_q.
        assert_eq!(quantize_dyadic_i64(base_x + half, fb), base_q);
        // One step below stays in cell - 1 with local code (2^fb - 1).
        let prev_q = base_q - 1;
        assert_eq!(prev_q >> fb, cell - 1);
        assert_eq!(prev_q & ((1_i64 << fb) - 1), (1_i64 << fb) - 1);
        assert_eq!(
            quantize_dyadic_i64(dequantize_dyadic_i64(prev_q, fb), fb),
            prev_q
        );
    }

    // Exact roundtrip up to the 53-bit binary64 integer limit and saturation beyond i64 bounds.
    for fb in [0_u32, 10, 16, 24, 52, 99] {
        for q in [
            -(1_i64 << 52),
            -1_000_000_001,
            -1,
            0,
            1,
            1_000_000_001,
            1_i64 << 52,
        ] {
            assert_eq!(quantize_dyadic_i64(dequantize_dyadic_i64(q, fb), fb), q);
        }
        assert_eq!(quantize_dyadic_i64(f64::NAN, fb), 0);
        assert_eq!(quantize_dyadic_i64(f64::INFINITY, fb), i64::MAX);
        assert_eq!(quantize_dyadic_i64(f64::NEG_INFINITY, fb), i64::MIN);
        assert_eq!(quantize_dyadic_i64(1.0e300, fb), i64::MAX);
        assert_eq!(quantize_dyadic_i64(-1.0e300, fb), i64::MIN);
    }
    // Exact large integer boundary above 2^52 stays exact without bias rounding.
    let big = (1_i64 << 55) + 8;
    assert_eq!(quantize_dyadic_i64(big as f64, 0), big);
    assert_eq!(quantize_dyadic_i64((-big) as f64, 0), -big);
}
