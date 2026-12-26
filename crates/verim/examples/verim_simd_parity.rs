//! Check cross-backend f32/f64 dispatch parity, Virtual 8-Lane slice reductions, and wire coding.

use verim::{
    Quat, Vec3, dot_f32, exp, ln, parity_digest, parity_digest_f64, quant, simd::SimdMode, sin_cos,
    sin_cos_slice, sum_f32, sum_sq_f32,
};

fn main() {
    let oracle_f32 = parity_digest(SimdMode::Scalar4);
    let oracle_f64 = parity_digest_f64(SimdMode::Scalar4);
    for mode in [SimdMode::Scalar4, SimdMode::Wide4, SimdMode::Auto] {
        let d32 = parity_digest(mode);
        let d64 = parity_digest_f64(mode);
        assert_eq!(d32, oracle_f32, "f32 parity mismatch for {mode:?}");
        assert_eq!(d64, oracle_f64, "f64 parity mismatch for {mode:?}");
        println!("mode={mode:?} parity_f32={d32:#018x} parity_f64={d64:#018x}");
    }
    println!("parity_f32={oracle_f32:#018x}");
    println!("parity_f64={oracle_f64:#018x}");

    // Verify Virtual 8-Lane Reducer and batch sin_cos_slice across non-multiple-of-8 slice length.
    let xs = [
        -1.5_f32, -0.75, -0.0, 0.0, 0.25, 0.625, 1.0, 2.5, -3.25, 4.125, 0.125, -0.5, 1.75,
    ];
    let ys = [
        0.5_f32, -1.25, 0.0, -0.0, 2.0, -0.5, 1.5, -0.25, 0.75, 0.125, -2.0, 3.0, -0.75,
    ];
    let ref_sum = sum_f32(SimdMode::Scalar4, &xs).to_bits();
    let ref_sq = sum_sq_f32(SimdMode::Scalar4, &xs).to_bits();
    let ref_dot = dot_f32(SimdMode::Scalar4, &xs, &ys).unwrap().to_bits();
    let mut ref_sin = [0.0_f32; 13];
    let mut ref_cos = [0.0_f32; 13];
    sin_cos_slice(SimdMode::Scalar4, &xs, &mut ref_sin, &mut ref_cos).unwrap();
    for mode in [SimdMode::Wide4, SimdMode::Auto] {
        assert_eq!(sum_f32(mode, &xs).to_bits(), ref_sum);
        assert_eq!(sum_sq_f32(mode, &xs).to_bits(), ref_sq);
        assert_eq!(dot_f32(mode, &xs, &ys).unwrap().to_bits(), ref_dot);
        let mut s_out = [0.0_f32; 13];
        let mut c_out = [0.0_f32; 13];
        sin_cos_slice(mode, &xs, &mut s_out, &mut c_out).unwrap();
        assert_eq!(s_out.map(f32::to_bits), ref_sin.map(f32::to_bits));
        assert_eq!(c_out.map(f32::to_bits), ref_cos.map(f32::to_bits));
    }
    println!(
        "slice_len={} sum={:#010x} sum_sq={:#010x} dot={:#010x}",
        xs.len(),
        ref_sum,
        ref_sq,
        ref_dot
    );

    let angle = 0.625;
    let (sin, cos) = sin_cos(angle);
    println!(
        "angle={angle} sin={sin:.6} cos={cos:.6} exp={:.6} ln_exp={:.6}",
        exp(angle),
        ln(exp(angle))
    );
    // Both signs of a unit quaternion describe the same orientation.
    let q = Quat::from_axis_angle(Vec3::Y, angle);
    let bytes = quant::pack_quat_smallest_three_u32(q).to_le_bytes();
    let decoded = quant::unpack_quat_smallest_three_u32(u32::from_le_bytes(bytes));
    let alignment = q.dot(decoded).abs();
    assert!(alignment > 0.99999);
    println!("wire_bytes={} alignment={alignment:.8}", bytes.len());
}
