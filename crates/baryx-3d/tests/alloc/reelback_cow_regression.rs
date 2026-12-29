//! Regression tests for Reelback upstream CoW pool bugs (#1 hardcoded 17 directories in
//! `baryx-3d` rollback pools, #2 `CowPagePool::try_reserve_pages` inflating `root_width`).

use baryx_3d::*;

const DT: f32 = 1.0 / 60.0;

#[test]
fn reelback_cow_regression_and_zero_alloc_steady_state() {
    crate::measure();
    reelback_36_snapshot_ring_sleep_wake_zero_alloc();
    full_64_distinct_snapshots_under_pages_64_budget();
    zero_page_budget_never_inherits_parked_unbounded_pool();
    fresh_default_snapshots_never_pollute_sleeping_root_pool();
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
    // Flip body locks with `(frame / 4) % 2` so EVERY single frame genuinely mutates a distinct
    // `BodySlot` (never short-circuiting on an unchanged lock bitmask), and alternate wake/sleep
    // across all four bodies so CoW directories and sleeping slabs churn continuously.
    let target = bodies[(frame as usize) % bodies.len()];
    let locks = if (frame / 4).is_multiple_of(2) {
        LockedAxes3d::LOCK_ANG_Y
    } else {
        LockedAxes3d::NONE
    };
    world.set_body_locked_axes(target, locks).unwrap();
    if ((frame / 4) + frame).is_multiple_of(2) {
        world.wake_body(target).unwrap();
        world
            .apply_impulse(target, Vec3::new(0.0, 0.05, 0.0))
            .unwrap();
    } else {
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
    let before = crate::ALLOC.counts();
    for _ in 0..4 {
        run_rollback_cycle(&mut world, &mut frame);
    }
    let after = crate::ALLOC.counts();
    assert_eq!(
        before, after,
        "steady-state 36-snapshot sleep/wake + rollback + replay must perform 0 heap allocations"
    );
}

fn full_64_distinct_snapshots_under_pages_64_budget() {
    let (mut world, bodies) = build_reelback_world();

    // Warm up sleeping slabs and all 64 snapshot slots across two full capture/step/recycle waves
    // so every slot's Tier-1 buffers (`contacts`, `pending_moves`, `awake_set`) reach steady state,
    // then run the third full 64-snapshot wave under a strict 0-allocation assertion.
    let mut snapshots: Vec<World3dSnapshot> = (0..64).map(|_| World3dSnapshot::default()).collect();
    let mut digests = [[0u8; 32]; 64];
    let mut frame = 0u64;
    for wave in 0..3 {
        let before = (wave == 2).then(|| crate::ALLOC.counts());
        for i in 0..64 {
            world.capture_snapshot(&mut snapshots[i]);
            digests[i] = world.state_digest(DigestMode::ExactInternal).unwrap();
            if i > 0 {
                assert!(
                    !snapshots[i].shares_cold_roots(&snapshots[i - 1]),
                    "adjacent snapshots {i} and {} must have distinct CoW directories",
                    i - 1
                );
                assert_ne!(
                    digests[i],
                    digests[i - 1],
                    "adjacent snapshots {i} and {} must have distinct ExactInternal digests",
                    i - 1
                );
            }
            // Hold 64 distinct snapshots (P0..P63) under a `pages = 64` budget, mutating `slots`
            // uniquely on every frame without exceeding the 64-page ceiling.
            let target = bodies[(frame as usize) % bodies.len()];
            let locks = if (frame / 4).is_multiple_of(2) {
                LockedAxes3d::LOCK_ANG_Y
            } else {
                LockedAxes3d::NONE
            };
            world.set_body_locked_axes(target, locks).unwrap();
            if ((frame / 4) + frame).is_multiple_of(2) {
                world.wake_body(target).unwrap();
                world
                    .apply_impulse(target, Vec3::new(0.0, 0.35, 0.0))
                    .unwrap();
            } else {
                world.set_body_sleeping(target, true).unwrap();
            }
            // Only invoke `step()` while at least 1 spare page remains for its internal
            // transactional undo checkpoint; on slot 63 (`i == 63`), all 64 spare pages are
            // pinned by `snapshots[0..64]` plus the unique live page, so an in-place lock flip
            // on frame 64 must still succeed with 0 spare pages left.
            if i < 63 {
                world.step(DT).unwrap();
            }
            frame += 1;
        }
        // With all 64 distinct snapshots simultaneously alive, a live-page mutation must NOT
        // return `CapacityExceeded`.
        let extra_target = bodies[(frame as usize) % bodies.len()];
        let extra_locks = if (frame / 4).is_multiple_of(2) {
            LockedAxes3d::LOCK_ANG_Y
        } else {
            LockedAxes3d::NONE
        };
        world
            .set_body_locked_axes(extra_target, extra_locks)
            .unwrap();
        frame += 1;

        for snap in &mut snapshots {
            world.recycle_snapshot(snap);
        }
        if let Some(before) = before {
            let after = crate::ALLOC.counts();
            assert_eq!(
                before, after,
                "full 64-distinct-snapshot wave under pages=64 budget must perform 0 heap allocations"
            );
        }
    }
}

fn zero_page_budget_never_inherits_parked_unbounded_pool() {
    // Reproduces the 4-step `0` vs unbounded collision:
    // 1. Unbounded mutate + restore populates recycled pages in the default (`budget: None`) pool.
    // 2. `reserve_rollback_capacity(..., 16)` parks the unbounded pool in `spare_cow`.
    // 3. `reserve_rollback_capacity(..., 0)` must enter strict `Some(0)` mode, NEVER pulling back
    //    the parked unbounded pool or its recycled pages.
    // 4. Capturing a snapshot and attempting a strict CoW write must fail with `CapacityExceeded`.
    let mut world = World3d::new();
    let body = world
        .create_body(BodyDesc3d::dynamic_at(Vec3::new(0.0, 1.0, 0.0)))
        .unwrap();
    let mut snap = World3dSnapshot::default();
    world.capture_snapshot(&mut snap);
    world
        .set_body_locked_axes(body, LockedAxes3d::LOCK_ANG_Y)
        .unwrap();
    world.restore_snapshot(&snap).unwrap();

    world.reserve_rollback_capacity(8, 8, 16, 16).unwrap();
    world.reserve_rollback_capacity(8, 8, 16, 0).unwrap();

    let mut strict_snap = World3dSnapshot::default();
    world.capture_snapshot(&mut strict_snap);
    assert_eq!(
        world.set_body_locked_axes(body, LockedAxes3d::LOCK_ANG_Y),
        Err(PhysicsError::CapacityExceeded),
        "strict pages=0 budget must never inherit recycled pages from a parked unbounded pool"
    );
}

fn fresh_default_snapshots_never_pollute_sleeping_root_pool() {
    let (mut world, bodies) = build_reelback_world();

    // Warm up enough sleeping slabs in `pools.sleep` so inner slab `Vec`s have capacity before
    // capturing into brand-new `World3dSnapshot::default()` slots.
    let mut warmup_slots: Vec<World3dSnapshot> =
        (0..16).map(|_| World3dSnapshot::default()).collect();
    for (i, slot) in warmup_slots.iter_mut().enumerate() {
        drive_frame(&mut world, bodies, i as u64);
        world.capture_snapshot(slot);
    }
    for slot in &mut warmup_slots {
        world.recycle_snapshot(slot);
    }
    // Put all bodies to sleep and advance one quiet step so `sleeping_sets` is non-empty while
    // `awake_set`, `contacts`, and `pending_moves` are empty.
    for &b in &bodies {
        world.set_body_sleeping(b, true).unwrap();
    }
    world.step(DT).unwrap();

    // Capture into 8 brand-new `World3dSnapshot::default()` slots (each carrying a 0-capacity
    // default sleeping directory) after `reserve_rollback_capacity`. Previously this pushed 8
    // 0-capacity roots LIFO onto `pools.roots` (overflowing its capacity) AND caused heap
    // allocations during the very next `step()` / wake / sleep cycle.
    let mut fresh: Vec<World3dSnapshot> = (0..8).map(|_| World3dSnapshot::default()).collect();
    let before = crate::ALLOC.counts();
    for slot in &mut fresh {
        world.capture_snapshot(slot);
    }
    for frame in 16..24u64 {
        drive_frame(&mut world, bodies, frame);
    }
    let after = crate::ALLOC.counts();
    assert_eq!(
        before, after,
        "capturing into 8 fresh default snapshots + subsequent sleep/wake steps must perform 0 heap allocations"
    );

    for slot in &mut fresh {
        world.recycle_snapshot(slot);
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

#[test]
fn reclaimed_read_only_snapshot_reuses_disabled_storage() {
    crate::measure();
    let mut w = World3d::new();
    w.reserve_rollback_capacity(8, 8, 8, 8).unwrap();
    let body = w.create_body(BodyDesc3d::dynamic_at(Vec3::ZERO)).unwrap();
    w.set_body_enabled(body, false).unwrap();
    let mut snap = World3dSnapshot::default();
    let mut cycle = |x: f32| {
        w.capture_snapshot_read_only(&mut snap).unwrap();
        w.sync_body_transform(body, Vec3::X * x, Quat::IDENTITY, true)
            .unwrap();
        w.reclaim_snapshot(&mut snap);
    };
    for i in 1..=4 {
        cycle(i as f32);
    }
    let before = crate::ALLOC.counts();
    for i in 5..=36 {
        cycle(i as f32);
    }
    assert_eq!(crate::ALLOC.counts(), before);
}

#[test]
fn read_only_diff_after_shape_slot_reuse_allocates_nothing() {
    crate::measure();
    let mut w = World3d::new();
    let body = w.create_body(BodyDesc3d::dynamic_at(Vec3::ZERO)).unwrap();
    let shape = ShapeDesc3d::new(Shape3d::Sphere(Sphere3d::try_new(0.5).unwrap()));
    let old = w.attach_shape(body, shape.clone()).unwrap();
    let other = w.attach_shape(body, shape.clone()).unwrap();
    w.detach_shape(old).unwrap();
    let new = w.attach_shape(body, shape).unwrap();
    assert!(new.index < other.index);
    let before = crate::ALLOC.counts();
    assert!(diff_world_state_3d(&w, &w).is_none());
    assert_eq!(crate::ALLOC.counts(), before);
}

#[test]
fn mirrored_disabled_edits_recycle_after_replica_releases_snapshot() {
    crate::measure();
    let mut a = World3d::new();
    let mut b = World3d::new();
    a.reserve_rollback_capacity(8, 8, 8, 8).unwrap();
    let id = a.create_body(BodyDesc3d::dynamic_at(Vec3::ZERO)).unwrap();
    a.set_body_enabled(id, false).unwrap();
    let mut snap = World3dSnapshot::default();
    let mut cycle = |x| {
        a.capture_snapshot(&mut snap);
        b.restore_snapshot(&snap).unwrap();
        a.sync_body_transform(id, Vec3::X * x, Quat::IDENTITY, true)
            .unwrap();
        assert_ne!(
            a.body_transform(id).unwrap().p,
            b.body_transform(id).unwrap().p
        );
    };
    for i in 1..=8 {
        cycle(i as f32);
    }
    let before = crate::ALLOC.counts();
    for i in 9..=40 {
        cycle(i as f32);
    }
    assert_eq!(crate::ALLOC.counts(), before);
}

#[cfg(feature = "articulation")]
#[test]
fn reserved_link_bvh_rings_reuse_every_overwritten_slot() {
    crate::measure();
    for slots in [64, 65, 72] {
        let mut w = World3d::try_with_config(Vec3::ZERO, SolverConfig::default()).unwrap();
        let base = Base::Floating(LinkBody::from_diagonal(1., Vec3::ZERO, Vec3::ONE));
        let id = w
            .create_articulation(ArticulationTree::new(base, Transform3::IDENTITY).unwrap())
            .unwrap();
        let link = w.articulation_link(id, 0).unwrap();
        w.attach_articulation_shape(
            link,
            ShapeDesc3d::new(Shape3d::Sphere(Sphere3d::try_new(0.5).unwrap())),
        )
        .unwrap();
        w.apply_articulation_link_impulse(link, Vec3::ZERO, Vec3::X, Vec3::ZERO)
            .unwrap();
        w.reserve_rollback_capacity(8, 8, 8, slots).unwrap();
        let mut ring: Vec<_> = (0..slots).map(|_| World3dSnapshot::default()).collect();
        let mut cycle = || {
            for slot in &mut ring {
                w.capture_snapshot(slot);
                w.step(0.01).unwrap();
            }
        };
        cycle();
        cycle();
        let before = crate::ALLOC.counts();
        cycle();
        cycle();
        assert_eq!(crate::ALLOC.counts(), before, "slots={slots}");
    }
}

#[test]
fn restoring_same_anchor_reuses_disabled_writer_across_reserved_rings() {
    crate::measure();
    for slots in [9, 65] {
        let mut w = World3d::new();
        w.reserve_rollback_capacity(8, 8, 8, slots).unwrap();
        let id = w.create_body(BodyDesc3d::dynamic_at(Vec3::ZERO)).unwrap();
        w.set_body_enabled(id, false).unwrap();
        let mut ring: Vec<_> = (0..slots).map(|_| World3dSnapshot::default()).collect();
        for (i, slot) in ring.iter_mut().enumerate() {
            w.capture_snapshot(slot);
            w.sync_body_transform(id, Vec3::X * (i + 1) as f32, Quat::IDENTITY, true)
                .unwrap();
        }
        let mut edit = |x| {
            w.restore_snapshot(&ring[0]).unwrap();
            assert_eq!(w.body_transform(id).unwrap().p, Vec3::ZERO);
            w.sync_body_transform(id, Vec3::X * x, Quat::IDENTITY, true)
                .unwrap();
            assert_eq!(w.body_transform(id).unwrap().p.x, x);
        };
        edit(1.);
        edit(2.);
        let before = crate::ALLOC.counts();
        for i in 3..=2 * slots + 3 {
            edit(i as f32);
        }
        assert_eq!(crate::ALLOC.counts(), before, "{slots} slots");
        for (i, slot) in ring.iter().enumerate() {
            w.restore_snapshot(slot).unwrap();
            assert_eq!(w.body_transform(id).unwrap().p.x, i as f32);
        }
    }
}

#[test]
fn alternating_anchor_and_mirror_reuse_disabled_publications() {
    crate::measure();
    let mut a = World3d::new();
    let mut b = World3d::new();
    a.reserve_rollback_capacity(8, 8, 8, 8).unwrap();
    b.reserve_rollback_capacity(8, 8, 8, 8).unwrap();
    let id = a.create_body(BodyDesc3d::dynamic_at(Vec3::ZERO)).unwrap();
    a.set_body_enabled(id, false).unwrap();
    let mut anchor = World3dSnapshot::default();
    let mut mirror = World3dSnapshot::default();
    a.capture_snapshot(&mut anchor);
    let mut cycle = |x| {
        a.sync_body_transform(id, Vec3::X * x, Quat::IDENTITY, true)
            .unwrap();
        a.capture_snapshot(&mut mirror);
        b.restore_snapshot(&mirror).unwrap();
        a.restore_snapshot(&anchor).unwrap();
        assert_eq!(b.body_transform(id).unwrap().p, Vec3::X * x);
        assert_eq!(a.body_transform(id).unwrap().p, Vec3::ZERO);
    };
    for i in 1..9 {
        cycle(i as f32);
    }
    let before = crate::ALLOC.counts();
    for i in 9..81 {
        cycle(i as f32);
    }
    assert_eq!(before, crate::ALLOC.counts());
}
#[cfg(feature = "articulation")]
#[test]
fn repeated_link_trials_and_fk_predictions_reuse_scratch() {
    crate::measure();
    let mut w = World3d::new();
    let base = Base::Floating(LinkBody::from_diagonal(1., Vec3::X * 0.5, Vec3::ONE));
    let id = w
        .create_articulation(ArticulationTree::new(base, Transform3::IDENTITY).unwrap())
        .unwrap();
    let link = w.articulation_link(id, 0).unwrap();
    assert_eq!(w.articulation_link_com_offset(link).unwrap(), Vec3::X * 0.5);
    let digest = w.state_digest(DigestMode::ExactInternal).unwrap();
    let mut scratch = ArticulationPredictScratch::default();
    let mut poses = [Transform3::IDENTITY];
    let mut velocities = [(Vec3::ZERO, Vec3::ZERO)];
    let mut run = || {
        w.predict_articulation_substep_poses(id, DT, -Vec3::Y, &mut scratch, &mut poses)
            .unwrap();
        assert!(poses[0].p.y < 0.);
        assert!(
            w.trial_articulation_impulses(
                id,
                &[(0, Vec3::Y, Vec3::ZERO)],
                &mut scratch,
                &mut velocities
            )
            .unwrap()
        );
        assert_eq!(velocities[0], (Vec3::Y, Vec3::ZERO));
    };
    run();
    let before = crate::ALLOC.counts();
    for _ in 0..32 {
        run();
    }
    assert_eq!(before, crate::ALLOC.counts());
    assert_eq!(digest, w.state_digest(DigestMode::ExactInternal).unwrap());
}
