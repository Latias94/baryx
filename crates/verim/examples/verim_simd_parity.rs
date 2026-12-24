//! Check dispatch parity and send one orientation without a physics world.

use verim::{Quat, Vec3, exp, ln, parity_digest, quant, simd::SimdMode, sin_cos};

fn main() {
    let oracle = parity_digest(SimdMode::Scalar4);
    for mode in [SimdMode::Scalar4, SimdMode::Wide4, SimdMode::Auto] {
        let digest = parity_digest(mode);
        assert_eq!(digest, oracle);
        println!("mode={mode:?} parity={digest:#018x}");
    }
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
