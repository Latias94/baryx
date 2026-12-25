//! Module D: Client vs Server Rollback, Reconcile, Late-Join & Zero-Alloc Chaos.

use baryx::core::rollback::RollbackRing;
use baryx::core::solver_sets::SolverConfig;
use baryx::d2::{
    BodyDesc2d, BodyId as BodyId2d, Box2d, Circle2d, DigestMode as DigestMode2d, JointDesc2d,
    ReconcilePolicy as ReconcilePolicy2d, Rot2, Shape2d, ShapeDesc2d, Transform2, Vec2, World2d,
    World2dSnapshot,
};
use baryx::d3::{
    BodyDesc3d, BodyId, Box3d, DigestMode, JointDesc3d, JointFrame3d, Quat, ReconcileOutcome,
    ReconcilePolicy, Shape3d, ShapeDesc3d, Sphere3d, Vec3, World3d, World3dSnapshot,
};
use baryx::math::sin_cos;

use crate::{ALLOC_GATE, COUNTER, DT, GRAVITY_2D, GRAVITY_3D, SplitMix64};

fn build_arena_3d() -> (World3d, BodyId, BodyId, Vec<BodyId>) {
    let mut w = World3d::try_with_config(GRAVITY_3D, SolverConfig::default()).unwrap();
    // Tight rollback reservation verifying zero CapacityExceeded during repeated rewinds.
    w.reserve_rollback_capacity(64, 64, 128, 32).unwrap();

    let floor = w
        .create_body(BodyDesc3d::static_at(Vec3::new(0.0, -0.5, 0.0)))
        .unwrap();
    w.attach_shape(
        floor,
        ShapeDesc3d::new(Shape3d::Box(
            Box3d::try_new(Vec3::new(25.0, 0.5, 25.0)).unwrap(),
        )),
    )
    .unwrap();

    let plat = w
        .create_body(BodyDesc3d::kinematic_at(Vec3::new(3.0, 0.5, 0.0)))
        .unwrap();
    w.attach_shape(
        plat,
        ShapeDesc3d::new(Shape3d::Box(
            Box3d::try_new(Vec3::new(1.5, 0.2, 1.5)).unwrap(),
        )),
    )
    .unwrap();

    let player = w
        .create_body(BodyDesc3d::dynamic_at(Vec3::new(0.0, 0.5, 0.0)))
        .unwrap();
    w.attach_shape(
        player,
        ShapeDesc3d::new(Shape3d::Sphere(Sphere3d::try_new(0.45).unwrap())),
    )
    .unwrap();

    let mut props = Vec::new();
    for i in 0..8usize {
        let x = -2.0 + (i % 4) as f32 * 1.1;
        let y = 0.5 + (i / 4) as f32 * 1.05;
        let b = w
            .create_body(BodyDesc3d::dynamic_at(Vec3::new(x, y, 2.0)))
            .unwrap();
        w.attach_shape(
            b,
            ShapeDesc3d::new(Shape3d::Box(Box3d::try_new(Vec3::splat(0.45)).unwrap())),
        )
        .unwrap();
        props.push(b);
    }

    // Jointed pendulum bob coupled to static anchor.
    let anchor = w
        .create_body(BodyDesc3d::static_at(Vec3::new(-4.0, 4.0, 0.0)))
        .unwrap();
    let bob = w
        .create_body(BodyDesc3d::dynamic_at(Vec3::new(-2.8, 4.0, 0.0)))
        .unwrap();
    w.attach_shape(
        bob,
        ShapeDesc3d::new(Shape3d::Sphere(Sphere3d::try_new(0.35).unwrap())),
    )
    .unwrap();
    w.create_joint(JointDesc3d::spherical(
        anchor,
        bob,
        JointFrame3d {
            local_anchor_a: Vec3::ZERO,
            local_anchor_b: Vec3::new(-1.2, 0.0, 0.0),
            local_rot_a: Quat::IDENTITY,
            local_rot_b: Quat::IDENTITY,
        },
    ))
    .unwrap();
    props.push(bob);

    (w, player, plat, props)
}

fn step_arena_3d(w: &mut World3d, player: BodyId, plat: BodyId, tick: u64, input: Vec3) {
    let (s, _) = sin_cos((tick as f32) * 0.08);
    w.set_kinematic_target(plat, Vec3::new(3.0, 0.5 + 0.6 * s, 0.0), Quat::IDENTITY)
        .unwrap();
    if input != Vec3::ZERO {
        w.apply_impulse(player, input).unwrap();
    }
    w.step(DT).unwrap();
}

// ----------------------------------------------------------------------------
// 1. 240-Tick Authoritative Server vs High-Latency Client + Reconcile + Late-Join (3D)
// ----------------------------------------------------------------------------

#[test]
fn client_server_240_tick_rollback_reconcile_and_late_join_3d() {
    let _gate = ALLOC_GATE.read().unwrap();
    const TICKS: usize = 240;

    // Pre-generate deterministic authoritative player inputs & mispredicted client guesses.
    let mut rng = SplitMix64(0xCAFE_4E7C_0DE3);
    let mut auth_inputs = vec![Vec3::ZERO; TICKS];
    let mut pred_inputs = vec![Vec3::ZERO; TICKS];
    for t in 0..TICKS {
        if t % 5 == 0 {
            let imp = Vec3::new(
                rng.f32_range(-3.0, 3.0),
                if t % 25 == 0 { 4.0 } else { 0.0 },
                rng.f32_range(-3.0, 3.0),
            );
            auth_inputs[t] = imp;
            // Mispredict 50% of input ticks!
            pred_inputs[t] = if rng.range(2) == 0 {
                imp
            } else {
                Vec3::new(rng.f32_range(-1.5, 1.5), 0.0, rng.f32_range(-1.5, 1.5))
            };
        }
    }

    let (mut server, s_player, s_plat, _) = build_arena_3d();
    let (mut client, c_player, c_plat, _) = build_arena_3d();
    let (mut observer, o_player, o_plat, _) = build_arena_3d();
    let mut ring = RollbackRing::<World3dSnapshot>::try_with_capacity(16).unwrap();

    // Capture tick-0 baseline.
    {
        let slot = ring.capture_slot_for_step_with(0, |s| client.recycle_snapshot(s));
        client.capture_snapshot(slot);
    }

    let mut known_inputs = pred_inputs.clone();
    let mut late_join: Option<World3d> = None;
    let mut rewinds = 0usize;

    for tick in 0..TICKS {
        // Server advances with authoritative input.
        step_arena_3d(
            &mut server,
            s_player,
            s_plat,
            tick as u64,
            auth_inputs[tick],
        );

        // Client advances with currently known (possibly mispredicted) input and saves snapshot.
        step_arena_3d(
            &mut client,
            c_player,
            c_plat,
            tick as u64,
            known_inputs[tick],
        );
        let next_step = client.step_index();
        let slot = ring.capture_slot_for_step_with(next_step, |s| client.recycle_snapshot(s));
        client.capture_snapshot(slot);

        // Observer advances with predicted input and runs reconcile_body_state every 10 ticks.
        step_arena_3d(
            &mut observer,
            o_player,
            o_plat,
            tick as u64,
            pred_inputs[tick],
        );
        if tick % 10 == 5 {
            let sp = server.body_transform(s_player).unwrap();
            let (sv, sw) = server.body_velocity(s_player).unwrap();
            let outcome = observer
                .reconcile_body_state(o_player, sp, sv, sw, ReconcilePolicy::default())
                .unwrap();
            assert!(matches!(
                outcome,
                ReconcileOutcome::Skipped
                    | ReconcileOutcome::SoftReconciled
                    | ReconcileOutcome::Teleported
            ));
        }

        // Simulate high-latency / reordered packets arriving 3..=7 ticks late:
        // deliver bursts at tick 7, 15, 23, ... and at the final tick.
        if (tick >= 7 && tick % 8 == 7) || tick == TICKS - 1 {
            let confirm_upto = if tick == TICKS - 1 { tick } else { tick - 3 };
            let earliest_mismatch = (0..=confirm_upto).find(|&t| known_inputs[t] != auth_inputs[t]);
            if let Some(rewind_tick) = earliest_mismatch {
                known_inputs[rewind_tick..=confirm_upto]
                    .copy_from_slice(&auth_inputs[rewind_tick..=confirm_upto]);
                let snap = ring
                    .find_step(rewind_tick as u64)
                    .unwrap_or_else(|| panic!("missing rollback snapshot for tick {rewind_tick}"));
                client.restore_snapshot(snap).unwrap();
                ring.truncate_after_with(rewind_tick as u64, |s| client.recycle_snapshot(s));
                rewinds += 1;

                // Replay forward from rewind_tick through current tick!
                for (t, &inp) in known_inputs
                    .iter()
                    .enumerate()
                    .take(tick + 1)
                    .skip(rewind_tick)
                {
                    step_arena_3d(&mut client, c_player, c_plat, t as u64, inp);
                    let sidx = client.step_index();
                    let slot =
                        ring.capture_slot_for_step_with(sidx, |s| client.recycle_snapshot(s));
                    client.capture_snapshot(slot);
                }
            }
            if tick == TICKS - 1 {
                assert_eq!(
                    client.state_digest(DigestMode::ExactInternal).unwrap(),
                    server.state_digest(DigestMode::ExactInternal).unwrap(),
                    "3D client diverged from authoritative server after final rollback sync!"
                );
            }
        }

        // Mid-match late-join at tick 120 via BARYXWLD encode/decode.
        if tick == 120 {
            let mut wire = Vec::new();
            server.encode_binary_state(&mut wire).unwrap();
            let mut joined = World3d::new();
            joined.decode_binary_state(&wire).unwrap();
            assert_eq!(
                joined.state_digest(DigestMode::ExactInternal).unwrap(),
                server.state_digest(DigestMode::ExactInternal).unwrap(),
                "3D mid-match late-join BARYXWLD digest mismatch at tick 120"
            );
            late_join = Some(joined);
        } else if let Some(ref mut joined) = late_join {
            step_arena_3d(joined, s_player, s_plat, tick as u64, auth_inputs[tick]);
        }
    }

    assert!(
        rewinds >= 10,
        "expected >= 10 rollback rewinds, got {rewinds}"
    );
    let joined = late_join.expect("late-join world must exist");
    assert_eq!(
        joined.state_digest(DigestMode::ExactInternal).unwrap(),
        server.state_digest(DigestMode::ExactInternal).unwrap(),
        "3D late-join client diverged from server by tick 240"
    );
}

// ----------------------------------------------------------------------------
// 2. 240-Tick Authoritative Server vs High-Latency Client + Reconcile + Late-Join (2D)
// ----------------------------------------------------------------------------

fn build_arena_2d() -> (World2d, BodyId2d, BodyId2d) {
    let mut w = World2d::try_with_config(GRAVITY_2D, SolverConfig::default()).unwrap();
    let floor = w
        .create_body(BodyDesc2d::static_at(Vec2::new(0.0, -0.5)))
        .unwrap();
    w.attach_shape(
        floor,
        ShapeDesc2d::new(Shape2d::Box(Box2d::try_new(Vec2::new(25.0, 0.5)).unwrap())),
    )
    .unwrap();

    let plat = w
        .create_body(BodyDesc2d::kinematic_at(Vec2::new(3.0, 0.5)))
        .unwrap();
    w.attach_shape(
        plat,
        ShapeDesc2d::new(Shape2d::Box(Box2d::try_new(Vec2::new(1.5, 0.2)).unwrap())),
    )
    .unwrap();

    let player = w
        .create_body(BodyDesc2d::dynamic_at(Vec2::new(0.0, 0.5)))
        .unwrap();
    w.attach_shape(
        player,
        ShapeDesc2d::new(Shape2d::Circle(Circle2d::try_new(0.45).unwrap())),
    )
    .unwrap();

    for i in 0..6usize {
        let b = w
            .create_body(BodyDesc2d::dynamic_at(Vec2::new(
                -2.5 + (i % 3) as f32 * 1.1,
                0.5 + (i / 3) as f32 * 1.0,
            )))
            .unwrap();
        w.attach_shape(
            b,
            ShapeDesc2d::new(Shape2d::Box(Box2d::try_new(Vec2::splat(0.45)).unwrap())),
        )
        .unwrap();
    }

    let anc = w
        .create_body(BodyDesc2d::static_at(Vec2::new(-4.0, 4.0)))
        .unwrap();
    let bob = w
        .create_body(BodyDesc2d::dynamic_at(Vec2::new(-2.8, 4.0)))
        .unwrap();
    w.attach_shape(
        bob,
        ShapeDesc2d::new(Shape2d::Circle(Circle2d::try_new(0.35).unwrap())),
    )
    .unwrap();
    w.create_joint(JointDesc2d::revolute(
        anc,
        bob,
        Vec2::ZERO,
        Vec2::new(-1.2, 0.0),
    ))
    .unwrap();

    (w, player, plat)
}

fn step_arena_2d(w: &mut World2d, player: BodyId2d, plat: BodyId2d, tick: u64, input: Vec2) {
    let (s, _) = sin_cos((tick as f32) * 0.08);
    w.set_kinematic_target(plat, Vec2::new(3.0, 0.5 + 0.6 * s), Rot2::IDENTITY)
        .unwrap();
    if input != Vec2::ZERO {
        w.apply_impulse(player, input).unwrap();
    }
    w.step_default(DT).unwrap();
}

#[test]
fn client_server_240_tick_rollback_and_late_join_2d() {
    let _gate = ALLOC_GATE.read().unwrap();
    const TICKS: usize = 240;

    let mut rng = SplitMix64(0xCAFE_4E7C_0DE2);
    let mut auth_inputs = vec![Vec2::ZERO; TICKS];
    let mut pred_inputs = vec![Vec2::ZERO; TICKS];
    for t in 0..TICKS {
        if t % 5 == 0 {
            let imp = Vec2::new(
                rng.f32_range(-3.0, 3.0),
                if t % 20 == 0 { 4.0 } else { 0.0 },
            );
            auth_inputs[t] = imp;
            pred_inputs[t] = if rng.range(2) == 0 {
                imp
            } else {
                Vec2::new(rng.f32_range(-1.5, 1.5), 0.0)
            };
        }
    }

    let (mut server, s_player, s_plat) = build_arena_2d();
    let (mut client, c_player, c_plat) = build_arena_2d();
    let (mut observer, o_player, o_plat) = build_arena_2d();
    let mut ring = RollbackRing::<World2dSnapshot>::try_with_capacity(16).unwrap();

    {
        let slot = ring.capture_slot_for_step_with(0, |s| client.recycle_snapshot(s));
        client.capture_snapshot(slot);
    }

    let mut known_inputs = pred_inputs.clone();
    let mut late_join: Option<World2d> = None;

    for tick in 0..TICKS {
        step_arena_2d(
            &mut server,
            s_player,
            s_plat,
            tick as u64,
            auth_inputs[tick],
        );
        step_arena_2d(
            &mut client,
            c_player,
            c_plat,
            tick as u64,
            known_inputs[tick],
        );
        let sidx = client.step_index();
        let slot = ring.capture_slot_for_step_with(sidx, |s| client.recycle_snapshot(s));
        client.capture_snapshot(slot);

        step_arena_2d(
            &mut observer,
            o_player,
            o_plat,
            tick as u64,
            pred_inputs[tick],
        );
        if tick % 12 == 6 {
            let tf = server.body_transform(s_player).unwrap();
            let (sv, sw) = server.body_velocity(s_player).unwrap();
            observer
                .reconcile_body_state(
                    o_player,
                    Transform2 { p: tf.p, q: tf.q },
                    sv,
                    sw,
                    ReconcilePolicy2d::default(),
                )
                .unwrap();
        }

        if (tick >= 7 && tick % 8 == 7) || tick == TICKS - 1 {
            let confirm_upto = if tick == TICKS - 1 { tick } else { tick - 3 };
            if let Some(rewind_tick) =
                (0..=confirm_upto).find(|&t| known_inputs[t] != auth_inputs[t])
            {
                known_inputs[rewind_tick..=confirm_upto]
                    .copy_from_slice(&auth_inputs[rewind_tick..=confirm_upto]);
                let snap = ring.find_step(rewind_tick as u64).unwrap();
                client.restore_snapshot(snap).unwrap();
                ring.truncate_after_with(rewind_tick as u64, |s| client.recycle_snapshot(s));

                for (t, &inp) in known_inputs
                    .iter()
                    .enumerate()
                    .take(tick + 1)
                    .skip(rewind_tick)
                {
                    step_arena_2d(&mut client, c_player, c_plat, t as u64, inp);
                    let next_i = client.step_index();
                    let slot =
                        ring.capture_slot_for_step_with(next_i, |s| client.recycle_snapshot(s));
                    client.capture_snapshot(slot);
                }
            }
        }

        if tick == 120 {
            let mut wire = Vec::new();
            server.encode_binary_state(&mut wire).unwrap();
            let mut joined = World2d::new();
            joined.decode_binary_state(&wire).unwrap();
            assert_eq!(
                joined
                    .canonical_digest(DigestMode2d::ExactInternal)
                    .unwrap(),
                server
                    .canonical_digest(DigestMode2d::ExactInternal)
                    .unwrap()
            );
            late_join = Some(joined);
        } else if let Some(ref mut joined) = late_join {
            step_arena_2d(joined, s_player, s_plat, tick as u64, auth_inputs[tick]);
        }
    }

    assert_eq!(
        client
            .canonical_digest(DigestMode2d::ExactInternal)
            .unwrap(),
        server
            .canonical_digest(DigestMode2d::ExactInternal)
            .unwrap(),
        "2D rollback client diverged from authoritative server"
    );
    assert_eq!(
        late_join
            .unwrap()
            .canonical_digest(DigestMode2d::ExactInternal)
            .unwrap(),
        server
            .canonical_digest(DigestMode2d::ExactInternal)
            .unwrap(),
        "2D late-join client diverged from authoritative server"
    );
}

// ----------------------------------------------------------------------------
// 3. Steady-State Zero Allocations Across RollbackRing Rewind/Recycle/Replay
// ----------------------------------------------------------------------------

#[test]
fn rollback_ring_steady_state_zero_allocations_3d() {
    let (mut world, player, plat, _) = build_arena_3d();
    let mut ring = RollbackRing::<World3dSnapshot>::try_with_capacity(8).unwrap();

    // Warm up every snapshot slot, solver scratch buffer, and CoW page pool.
    for tick in 0..32u64 {
        let slot = ring.capture_slot_for_step_with(tick, |s| world.recycle_snapshot(s));
        world.capture_snapshot(slot);
        step_arena_3d(&mut world, player, plat, tick, Vec3::ZERO);
    }
    let anchor_tick = world.step_index();
    {
        let slot = ring.capture_slot_for_step_with(anchor_tick, |s| world.recycle_snapshot(s));
        world.capture_snapshot(slot);
    }
    // Warm both +/- impulse rewind/truncate/replay branches before measuring.
    for imp_x in [0.3_f32, -0.3] {
        for t in 0..3u64 {
            step_arena_3d(
                &mut world,
                player,
                plat,
                anchor_tick + t,
                Vec3::new(imp_x, 0.0, 0.0),
            );
            let sidx = world.step_index();
            let slot = ring.capture_slot_for_step_with(sidx, |s| world.recycle_snapshot(s));
            world.capture_snapshot(slot);
        }
        world
            .restore_snapshot(ring.find_step(anchor_tick).unwrap())
            .unwrap();
        ring.truncate_after_with(anchor_tick, |s| world.recycle_snapshot(s));
    }

    // Acquire exclusive gate so concurrent tests in single-process `cargo test` cannot allocate.
    let _exclusive = ALLOC_GATE.write().unwrap();
    let before = COUNTER.counts();
    for cycle in 0..24u64 {
        let imp = Vec3::new(if cycle % 2 == 0 { 0.3 } else { -0.3 }, 0.0, 0.0);
        for t in 0..3u64 {
            step_arena_3d(&mut world, player, plat, anchor_tick + t, imp);
            let sidx = world.step_index();
            let slot = ring.capture_slot_for_step_with(sidx, |s| world.recycle_snapshot(s));
            world.capture_snapshot(slot);
        }
        world
            .restore_snapshot(ring.find_step(anchor_tick).unwrap())
            .unwrap();
        ring.truncate_after_with(anchor_tick, |s| world.recycle_snapshot(s));
    }
    let after = COUNTER.counts();
    assert_eq!(
        after, before,
        "steady-state RollbackRing rewind/recycle/replay allocated! before={before:?} after={after:?}"
    );
}
