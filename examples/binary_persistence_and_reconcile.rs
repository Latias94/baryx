//! Demonstrate `BARYXWLD` v1 binary persistence (`encode_binary_state` / `decode_binary_state`),
//! non-destructive client reconciliation (`reconcile_body_state` + `BodyChangeFlags`), and
//! zero-allocation `RollbackRing` rewind/replay with 0-bit identical BLAKE3 digests.

use baryx::core::rollback::RollbackRing;
use baryx::core::{BodyChangeFlags, ReconcileOutcome, ReconcilePolicy};
use baryx::d3::prelude::*;

const DT: f32 = 1.0 / 60.0;

fn main() -> Result<(), PhysicsError> {
    let mut server = World3d::new();
    let floor = server.create_body(BodyDesc3d::static_at(Vec3::new(0.0, -0.5, 0.0)))?;
    server.attach_shape(
        floor,
        ShapeDesc3d::new(Shape3d::Box(Box3d::try_new(Vec3::new(12.0, 0.5, 12.0))?)),
    )?;

    let mut ball_desc = BodyDesc3d::dynamic_at(Vec3::new(0.0, 2.2, 0.0));
    ball_desc.linear_velocity = Vec3::new(1.4, 0.0, 0.35);
    let ball = server.create_body(ball_desc)?;
    server.attach_shape(
        ball,
        ShapeDesc3d::new(Shape3d::Sphere(Sphere3d::try_new(0.45)?)),
    )?;

    let crate_id = server.create_body(BodyDesc3d::dynamic_at(Vec3::new(1.6, 0.5, 0.2)))?;
    server.attach_shape(
        crate_id,
        ShapeDesc3d::new(Shape3d::Box(Box3d::try_new(Vec3::splat(0.45))?)),
    )?;

    // Advance the authoritative server to tick 30.
    for _ in 0..30 {
        server.step(DT)?;
    }

    // 1. Late-join binary sync via canonical BARYXWLD v1 framing.
    let mut wire = Vec::new();
    server.encode_binary_state(&mut wire)?;
    assert_eq!(&wire[..8], b"BARYXWLD");

    let mut client = World3d::new();
    client.decode_binary_state(&wire)?;
    assert_eq!(
        client.state_digest(DigestMode::ExactInternal)?,
        server.state_digest(DigestMode::ExactInternal)?
    );

    // 2. Maintain a reusable RollbackRing on the client, recycling evicted CoW snapshots.
    let mut ring = RollbackRing::<World3dSnapshot>::try_with_capacity(16)?;
    let slot0 = ring.capture_slot_for_step_with(client.step_index(), |old| {
        client.recycle_snapshot(old);
    });
    client.capture_snapshot(slot0);

    // Authoritative server steps 30..45 with a deterministic impulse at tick 34.
    for tick in 30..45u64 {
        if tick == 34 {
            server.apply_impulse(ball, Vec3::new(0.0, 0.0, 1.8))?;
        }
        server.step(DT)?;
    }
    let authoritative_digest = server.state_digest(DigestMode::ExactInternal)?;

    // Client predicts 30..45 WITHOUT the late impulse, capturing every tick into the ring.
    for _ in 30..45u64 {
        client.step(DT)?;
        let slot = ring.capture_slot_for_step_with(client.step_index(), |old| {
            client.recycle_snapshot(old);
        });
        client.capture_snapshot(slot);
    }
    let snap_30 = ring.find_step(30).expect("tick 30 retained in ring");
    let flags = snap_30.body_change_flags(&client, ball);
    assert!(flags.contains(BodyChangeFlags::POSE | BodyChangeFlags::VELOCITY));

    // 3. Demonstrate soft vs teleport reconciliation on the predicted client before rewinding.
    let cur_pose = client.body_transform(ball).unwrap();
    let (cur_v, cur_w) = client.body_velocity(ball).unwrap();
    let policy = ReconcilePolicy::default();
    let soft = client.reconcile_body_state(
        ball,
        BodyPose3d::new(cur_pose.p + Vec3::new(0.02, 0.0, 0.0), cur_pose.q),
        cur_v,
        cur_w,
        policy,
    )?;
    assert_eq!(soft, ReconcileOutcome::SoftReconciled);

    let hard = client.reconcile_body_state(
        ball,
        BodyPose3d::new(cur_pose.p + Vec3::new(0.75, 0.0, 0.0), cur_pose.q),
        cur_v,
        cur_w,
        policy,
    )?;
    assert_eq!(hard, ReconcileOutcome::Teleported);

    // 4. Rewind to tick 30, recycle discarded future snapshots, and replay with the late input.
    client.restore_snapshot(ring.find_step(30).unwrap())?;
    ring.truncate_after_with(30, |old| client.recycle_snapshot(old));
    for tick in 30..45u64 {
        if tick == 34 {
            client.apply_impulse(ball, Vec3::new(0.0, 0.0, 1.8))?;
        }
        client.step(DT)?;
        let slot = ring.capture_slot_for_step_with(client.step_index(), |old| {
            client.recycle_snapshot(old);
        });
        client.capture_snapshot(slot);
    }
    let replayed_digest = client.state_digest(DigestMode::ExactInternal)?;
    assert_eq!(replayed_digest, authoritative_digest);

    println!(
        "baryxwld_bytes={} flags=0x{:02x} soft={soft:?} hard={hard:?} blake3={:02x?} exact_match=true",
        wire.len(),
        flags.bits(),
        &replayed_digest[..4]
    );
    Ok(())
}
