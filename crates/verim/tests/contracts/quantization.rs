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
