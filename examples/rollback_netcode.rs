//! Predict, correct a late input and verify exact replay independently of wire quantization.

use baryx::{d3::prelude::*, foundation::quant};

const DT: f32 = 1.0 / 60.0;

fn main() -> Result<(), PhysicsError> {
    let mut world = World3d::new();
    let ball = world.create_body(BodyDesc3d::dynamic_at(Vec3::Y * 3.0))?;
    world.attach_shape(
        ball,
        ShapeDesc3d::new(Shape3d::Sphere(Sphere3d::try_new(0.5)?)),
    )?;
    let floor = world.create_body(BodyDesc3d::static_at(-Vec3::Y))?;
    world.attach_shape(
        floor,
        ShapeDesc3d::new(Shape3d::Box(Box3d::try_new(Vec3::new(8.0, 1.0, 4.0))?)),
    )?;

    let mut checkpoint = World3dSnapshot::default();
    for _ in 0..24 {
        world.step(DT)?;
    }
    world.capture_snapshot(&mut checkpoint);
    // In a game the authoritative digest comes from another peer.
    let simulate = |world: &mut World3d, input: f32| {
        world.apply_impulse(ball, Vec3::X * input)?;
        for _ in 24..90 {
            world.step(DT)?;
        }
        world.state_digest(DigestMode::ExactInternal)
    };
    let authoritative = simulate(&mut world, 1.0)?;
    world.restore_snapshot(&checkpoint)?;
    let predicted = simulate(&mut world, -1.0)?;
    world.restore_snapshot(&checkpoint)?;
    let replay = simulate(&mut world, 1.0)?;
    assert_ne!(predicted, authoritative);
    assert_eq!(replay, authoritative);

    // Keep lossy packets out of exact rollback state.
    let q = world.body_transform(ball).unwrap().q;
    let bytes = quant::pack_quat_smallest_three_u32(q).to_le_bytes();
    let received = quant::unpack_quat_smallest_three_u32(u32::from_le_bytes(bytes));
    println!(
        "snapshot=24 tick=90 predicted={:02x?} blake3={:02x?} exact_match=true wire_bytes={} alignment={:.7}",
        &predicted[..4],
        &replay[..4],
        bytes.len(),
        q.dot(received).abs()
    );
    Ok(())
}
