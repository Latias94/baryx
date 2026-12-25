//! Regression tests for Reelback upstream CoW pool bugs (#1 hardcoded 17 directories in
//! `baryx-3d` rollback pools, #2 `CowPagePool::try_reserve_pages` inflating `root_width`).
//!
//! Uses a single test entry point owning the global counting allocator so allocation assertions
//! hold cleanly under both `cargo nextest run` and `cargo test`.
#![cfg(feature = "std")]
#![forbid(unsafe_code)]

use baryx_3d::core::disjoint::CountingSystem;
use baryx_3d::*;

#[global_allocator]
static COUNTER: CountingSystem = CountingSystem::new();

const DT: f32 = 1.0 / 60.0;

#[test]
fn reelback_cow_regression_and_zero_alloc_steady_state() {
    reelback_36_snapshot_ring_sleep_wake_zero_alloc();
    full_64_distinct_snapshots_under_pages_64_budget();
    v04_solver_config_binary_and_digest_roundtrip();
}

fn build_reelback_world() -> (World3d, [BodyId; 4]) {
    let mut world = World3d::try_with_config(
        Vec3::new(0.0, -9.81, 0.0),
        SolverConfig {
            sleep_time_threshold: DT * 2.0,
            ..Default::default()
        },
    )
    .unwrap();
    // Small world (`bodies.div_ceil(256) == 1`) with large `pages == 64` rollback budget:
    // previously triggered both Bug #1 (hardcoded 17 dirs) and Bug #2 (`root_width == 64`).
    world.reserve_rollback_capacity(16, 16, 64, 64).unwrap();

    let floor = world
        .create_body(BodyDesc3d::static_at(Vec3::new(0.0, -0.5, 0.0)))
        .unwrap();
    world
        .attach_shape(
            floor,
            ShapeDesc3d::new(Shape3d::Box(
                Box3d::try_new(Vec3::new(20.0, 0.5, 20.0)).unwrap(),
            )),
        )
        .unwrap();

    let unit_box = ShapeDesc3d::new(Shape3d::Box(Box3d::try_new(Vec3::splat(0.5)).unwrap()));
    let mut bodies = [BodyId::NULL; 4];
    for (i, slot) in bodies.iter_mut().enumerate() {
        let b = world
            .create_body(BodyDesc3d::dynamic_at(Vec3::new(
                (i as f32 - 1.5) * 2.5,
                0.5,
                0.0,
            )))
            .unwrap();
        world.attach_shape(b, unit_box.clone()).unwrap();
        *slot = b;
    }
    (world, bodies)
}

fn drive_frame(world: &mut World3d, bodies: [BodyId; 4], frame: u64) {
    // Force CoW writes on body slots, shape proxy owners, and sleeping directories every frame.
    let target = bodies[(frame as usize) % bodies.len()];
    let locks = if frame.is_multiple_of(2) {
        LockedAxes3d::LOCK_ANG_Y
    } else {
        LockedAxes3d::NONE
    };
    world.set_body_locked_axes(target, locks).unwrap();
    if frame.is_multiple_of(4) {
        world.wake_body(target).unwrap();
        world
            .apply_impulse(target, Vec3::new(0.0, 0.02, 0.0))
            .unwrap();
    } else if frame % 4 == 2 {
        world.set_body_sleeping(target, true).unwrap();
    }
    world.step(DT).unwrap();
}

fn reelback_36_snapshot_ring_sleep_wake_zero_alloc() {
    let (mut world, bodies) = build_reelback_world();

    // Reelback topology: 32-slot rollback ring + 2 rescue slots + 2 replay scratch = 36 live snapshots.
    let mut ring = RollbackRing::<World3dSnapshot>::try_with_capacity(32).unwrap();
    let mut rescue_a = World3dSnapshot::default();
    let mut rescue_b = World3dSnapshot::default();
    let mut replay_scratch_a = World3dSnapshot::default();
    let mut replay_scratch_b = World3dSnapshot::default();

    // Warm up all 36 snapshot slots, sleeping slabs, and ring rotations.
    let mut frame = 0u64;
    for _ in 0..96 {
        drive_frame(&mut world, bodies, frame);
        frame += 1;
        let slot = ring.next_capture_slot();
        world.capture_snapshot(slot);
        match frame % 4 {
            0 => world.capture_snapshot(&mut rescue_a),
            1 => world.capture_snapshot(&mut rescue_b),
            2 => world.capture_snapshot(&mut replay_scratch_a),
            _ => world.capture_snapshot(&mut replay_scratch_b),
        }
    }
    // Verify bodies actually undergo sleeping transitions during this workload.
    let mut saw_sleep = false;
    let mut saw_wake = false;
    for _ in 0..48 {
        drive_frame(&mut world, bodies, frame);
        frame += 1;
        for m in world.moved_bodies() {
            saw_sleep |= m.went_to_sleep;
            saw_wake |= m.woke_up;
        }
        let slot = ring.next_capture_slot();
        world.capture_snapshot(slot);
    }
    assert!(saw_sleep, "workload must exercise sleep transitions");
    assert!(saw_wake, "workload must exercise wake transitions");

    // Warm the rollback + replay code path once so every transient scratch buffer is sized.
    world.capture_snapshot(&mut rescue_a);
    let anchor_frame = frame;
    for f in anchor_frame..anchor_frame + 12 {
        drive_frame(&mut world, bodies, f);
        let slot = ring.next_capture_slot();
        world.capture_snapshot(slot);
    }
    let expected_after_12 = world.state_digest(DigestMode::ExactInternal).unwrap();
    world.restore_snapshot(&rescue_a).unwrap();
    for f in anchor_frame..anchor_frame + 12 {
        drive_frame(&mut world, bodies, f);
        world.capture_snapshot(&mut replay_scratch_a);
    }
    assert_eq!(
        world.state_digest(DigestMode::ExactInternal).unwrap(),
        expected_after_12,
        "rollback + replay across 36 live snapshots must remain 0-bit identical"
    );
    frame = anchor_frame + 12;

    // Warm up the full 40-frame rollback + replay window (including sleeping island slabs)
    // before asserting strict 0-allocation steady state.
    let mut run_rollback_cycle = |world: &mut World3d, frame: &mut u64| {
        world.capture_snapshot(&mut rescue_b);
        let start_frame = *frame;
        for step in 0..40u64 {
            let f = start_frame + step;
            drive_frame(world, bodies, f);
            let slot = ring.next_capture_slot();
            world.capture_snapshot(slot);
            if step == 19 {
                world.capture_snapshot(&mut replay_scratch_b);
            }
        }
        let target_digest = world.state_digest(DigestMode::ExactInternal).unwrap();

        // Roll back 40 frames to `rescue_b` while keeping all 32 ring slots + other 3 slots alive,
        // and deterministically replay the exact same 40 frames.
        world.restore_snapshot(&rescue_b).unwrap();
        for step in 0..40u64 {
            let f = start_frame + step;
            drive_frame(world, bodies, f);
            let slot = ring.next_capture_slot();
            world.capture_snapshot(slot);
        }
        assert_eq!(
            world.state_digest(DigestMode::ExactInternal).unwrap(),
            target_digest,
            "steady-state replay digest must match bit-for-bit"
        );
        *frame = start_frame + 40;
    };

    for _ in 0..2 {
        run_rollback_cycle(&mut world, &mut frame);
    }

    // Steady-state zero-allocation gate across 4 full cycles (320 steps, 4 rollbacks, 4 replays)
    // while holding all 36 simultaneous live snapshots.
    let before = COUNTER.counts();
    for _ in 0..4 {
        run_rollback_cycle(&mut world, &mut frame);
    }
    let after = COUNTER.counts();
    assert_eq!(
        before, after,
        "steady-state 36-snapshot sleep/wake + rollback + replay must perform 0 heap allocations"
    );
}

fn full_64_distinct_snapshots_under_pages_64_budget() {
    let (mut world, bodies) = build_reelback_world();

    // Hold all 64 simultaneous distinct snapshots under a `pages = 64` budget and step again.
    let mut snapshots: Vec<World3dSnapshot> = (0..64).map(|_| World3dSnapshot::default()).collect();
    for (i, snap) in snapshots.iter_mut().enumerate() {
        world.capture_snapshot(snap);
        drive_frame(&mut world, bodies, i as u64);
    }
    // Step 65 with all 64 distinct snapshots still alive must NOT return `CapacityExceeded`.
    drive_frame(&mut world, bodies, 64);

    // Recycle all 64 snapshots back to the world and verify a second full 64-snapshot wave works.
    for snap in &mut snapshots {
        world.recycle_snapshot(snap);
    }
    for (i, snap) in snapshots.iter_mut().enumerate() {
        world.capture_snapshot(snap);
        drive_frame(&mut world, bodies, 65 + i as u64);
    }
}

fn v04_solver_config_binary_and_digest_roundtrip() {
    let default_world = World3d::new();
    let cfg = SolverConfig {
        hit_event_speed_threshold: 1.75,
        enable_restitution_propagation: true,
        restitution_iterations: 4,
        enable_dynamic_ccd: false,
        ..SolverConfig::default()
    };
    let custom = World3d::try_with_config(Vec3::new(0.0, -9.81, 0.0), cfg).unwrap();
    assert_ne!(
        default_world
            .state_digest(DigestMode::ExactInternal)
            .unwrap(),
        custom.state_digest(DigestMode::ExactInternal).unwrap()
    );

    let mut bytes = Vec::new();
    custom.encode_binary_state(&mut bytes).unwrap();
    let mut restored = World3d::new();
    restored.decode_binary_state(&bytes).unwrap();
    assert_eq!(*restored.config(), cfg);
    assert_eq!(
        custom.state_digest(DigestMode::ExactInternal).unwrap(),
        restored.state_digest(DigestMode::ExactInternal).unwrap()
    );
}
