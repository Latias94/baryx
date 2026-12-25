//! Record two 3D peers into `BARYXREC` v1 archives and pinpoint a 1-ULP desync offline.

use baryx::d3::prelude::*;
use baryx::recording::{
    RecordingDivergence, WorldRecorder3d, diff_recordings_3d, ulp_distance_f32,
};

fn build_scene() -> Result<(World3d, BodyId), PhysicsError> {
    let mut world = World3d::new();
    let floor = world.create_body(BodyDesc3d::static_at(Vec3::new(0.0, -0.5, 0.0)))?;
    world.attach_shape(
        floor,
        ShapeDesc3d::new(Shape3d::Box(Box3d::try_new(Vec3::new(12.0, 0.5, 12.0))?)),
    )?;

    let mut top = floor;
    for i in 0..5 {
        let b = world.create_body(BodyDesc3d::dynamic_at(Vec3::new(
            0.0,
            0.55 + i as f32 * 1.02,
            0.0,
        )))?;
        world.attach_shape(
            b,
            ShapeDesc3d::new(Shape3d::Box(Box3d::try_new(Vec3::splat(0.45))?)),
        )?;
        top = b;
    }
    Ok((world, top))
}

fn main() -> Result<(), PhysicsError> {
    let dt = 1.0 / 60.0;
    let (mut peer_a, body_a) = build_scene()?;
    let (mut peer_b, body_b) = build_scene()?;

    let mut rec_a = WorldRecorder3d::try_new(dt, "peer-a-reference")?;
    let mut rec_b = WorldRecorder3d::try_new(dt, "peer-b-suspect")?;
    rec_a.record_frame(&peer_a, Some("initial stack"))?;
    rec_b.record_frame(&peer_b, Some("initial stack"))?;

    for tick in 1..=60u64 {
        peer_a.step(dt)?;
        peer_b.step(dt)?;
        let note = if tick == 24 {
            let (va, wa) = peer_a.body_velocity(body_a).unwrap();
            let base = 1.5_f32;
            peer_a.set_body_velocity(body_a, Vec3::new(base, va.y, va.z), wa)?;
            peer_b.set_body_velocity(
                body_b,
                Vec3::new(f32::from_bits(base.to_bits() + 1), va.y, va.z),
                wa,
            )?;
            Some("+1 ULP velocity.x nudge")
        } else {
            None
        };
        rec_a.record_frame(&peer_a, None)?;
        rec_b.record_frame(&peer_b, note)?;
    }

    let bytes_a = rec_a.to_bytes()?;
    let bytes_b = rec_b.to_bytes()?;
    println!(
        "Recorded {} ticks: peer A = {} B, peer B = {} B",
        rec_a.frame_count(),
        bytes_a.len(),
        bytes_b.len()
    );

    if let Some(report) = diff_recordings_3d(&bytes_a, &bytes_b)? {
        if let RecordingDivergence::DigestMismatch { tick, .. } = report.divergence {
            println!("First diverging tick: {tick} (note B: {:?})", report.note_b);
        }
        if let Some(WorldStateDiff3d::BodyField {
            id,
            field,
            a_bits,
            b_bits,
        }) = report.state_diff
        {
            println!(
                "Root-cause diff: {id:?}.{field} A=0x{a_bits:08x} B=0x{b_bits:08x} ({:?} ULP)",
                ulp_distance_f32(a_bits as u32, b_bits as u32)
            );
        }
    }
    Ok(())
}
