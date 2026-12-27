//! Delta-only peer synchronization regressions.
use baryx::delta::*;
use baryx::foundation::error::PhysicsError;

// Captured before the facade's independent packet writer was removed.
#[cfg(all(feature = "std", not(target_arch = "wasm32")))]
fn assert_original_packet(kind: baryx::foundation::binary::WorldKind, packet: &[u8]) {
    use baryx::foundation::binary::WorldKind::*;
    let (digest, payload) = match kind {
        World2d => (
            "87813cabc315b32c6d0f3a27942f85841f0f3dde949a8fa6fda12b31916e7a09",
            "1d801000000080400000",
        ),
        World2dF64 => (
            "f38f4f9706b8be34c1f628d242c81d6a44eca190404fb7ec4c329780119e4966",
            "1d801000000080400000",
        ),
        World3d => (
            "15443699082becc645679175457c86014e62c64da498fc2066c79b56b7dc9583",
            "1d801000000300000080400000000000",
        ),
        World3dF64 => (
            "44f96928c77f8e36ddaaeef1a0f034197404a0d3d52bb408c6eabd23279fc852",
            "1d801000000300000080400000000000",
        ),
    };
    let mut expected = b"BARYXDLT".to_vec();
    expected.extend([1, 0, 0, 0, kind as u8, 16, 12, 0, 0, 0, 0, 0]);
    for field in [1u64, 1, 1, 0, 8 + payload.len() as u64 / 2] {
        expected.extend(field.to_le_bytes());
    }
    let hex = format!("{digest}0100000000000000{payload}");
    expected.extend(
        (0..hex.len())
            .step_by(2)
            .map(|i| u8::from_str_radix(&hex[i..i + 2], 16).unwrap()),
    );
    assert_eq!(packet, expected);
}

#[cfg(all(feature = "std", not(target_arch = "wasm32")))]
use crate::COUNTER;

#[cfg(all(feature = "std", not(target_arch = "wasm32")))]
fn isolated_allocator_test() -> bool {
    if std::env::var_os("NEXTEST").is_some()
        || std::env::var_os("BARYX_DELTA_ALLOC_CHILD").is_some()
    {
        return true;
    }
    let status = std::process::Command::new(std::env::current_exe().unwrap())
        .args(["--exact", std::thread::current().name().unwrap()])
        .env("BARYX_DELTA_ALLOC_CHILD", "1")
        .status()
        .unwrap();
    assert!(status.success());
    false
}

#[cfg(all(feature = "std", not(target_arch = "wasm32")))]
macro_rules! check_roundtrip_allocations {
    ($src:ident,$dst:ident,$id:ident,$enc:ty,$dec:ty,$velocity:expr,$angular:expr) => {{
        if !isolated_allocator_test() {
            return;
        }
        let mut encoder = <$enc>::new();
        let decoder = <$dec>::new();
        let mut checkpoint = Default::default();
        let mut wire = Vec::new();
        let mut decoded = Default::default();
        let mut owned = Default::default();
        $src.set_body_velocity($id, $velocity, $angular).unwrap();
        for sleeping in [false, true] {
            if sleeping {
                $src.set_body_sleeping($id, true).unwrap();
            }
            for tick in 0..24 {
                $src.step_with_scheduler(1. / 64., &baryx::core::scheduler::InlineScheduler)
                    .unwrap();
                assert_eq!($src.is_body_awake($id), Some(!sleeping));
                let before = COUNTER.counts();
                let sent = if tick % 2 == 0 {
                    encoder.encode_delta(&$src, &mut wire).unwrap()
                } else {
                    encoder
                        .encode_delta_into(&$src, &mut wire, &mut owned)
                        .unwrap();
                    &owned
                };
                decoder
                    .apply_delta_with_checkpoint_into(
                        &mut $dst,
                        &wire,
                        &mut checkpoint,
                        &mut decoded,
                    )
                    .unwrap();
                let after = COUNTER.counts();
                assert_eq!(sent, &decoded);
                if tick == 0 && !sleeping {
                    assert_original_packet(sent.world_kind, &wire);
                }
                if tick >= 4 {
                    assert_eq!(sent.bodies.is_empty(), sleeping);
                    assert_eq!(
                        after, before,
                        "allocation or reallocation on tick {tick}, sleeping={sleeping}"
                    );
                }
            }
        }
    }};
}

#[cfg(feature = "2d")]
mod two {
    use super::*;
    use baryx::d2::*;

    macro_rules! check_deltas {
        ($world:ty, $encoder:ty, $decoder:ty, $checkpoint:ty) => {
            fn pair() -> ($world, $world, BodyId) {
                let mut src = <$world>::try_with_config(Vec2::ZERO, Default::default()).unwrap();
                let mut dst = <$world>::try_with_config(Vec2::ZERO, Default::default()).unwrap();
                let desc = BodyDesc2d::dynamic_at(Vec2::ZERO);
                let id = src.create_body(desc).unwrap();
                assert_eq!(dst.create_body(desc).unwrap(), id);
                (src, dst, id)
            }

            #[cfg(all(feature = "std", not(target_arch = "wasm32")))]
            #[test]
            fn active_and_sleeping_2d_encode_apply_zero_alloc() {
                let _guard = crate::MEASURE.lock().unwrap();
                let (mut src, mut dst, id) = pair();
                check_roundtrip_allocations!(src, dst, id, $encoder, $decoder, Vec2::X, 0.);
            }

            #[test]
            fn delta_2d_propagates_mid_window_woke_up_transition() {
                let _guard = crate::MEASURE.lock().unwrap();
                let (mut src, mut dst, id) = pair();
                let mut enc = <$encoder>::new();
                enc.sync_baseline(&src);
                src.set_body_sleeping(id, true).unwrap();
                src.step_default(1. / 60.).unwrap();
                dst.set_body_sleeping(id, true).unwrap();
                src.wake_body(id).unwrap();
                src.step_default(1. / 60.).unwrap();
                let mut bytes = Vec::new();
                for encoder in [&mut <$encoder>::new(), &mut enc] {
                    let frame = encoder.encode_delta(&src, &mut bytes).unwrap();
                    assert_eq!(frame.bodies.len(), 1);
                    assert!(frame.bodies[0].flags.woke_up);
                    assert!(!frame.bodies[0].flags.went_to_sleep);
                }
                <$decoder>::new().apply_delta(&mut dst, &bytes).unwrap();
                assert_eq!(dst.is_body_awake(id), Some(true));
                assert!(
                    enc.encode_delta(&src, &mut bytes)
                        .unwrap()
                        .bodies
                        .is_empty()
                );
            }

            #[test]
            fn delta_2d_pose_only_disabled_receiver_and_reenable_velocity_resync() {
                let _guard = crate::MEASURE.lock().unwrap();
                let (mut src, mut dst, id) = pair();
                let mut enc = <$encoder>::new();
                let dec = <$decoder>::new();
                let mut bytes = Vec::new();
                dst.set_body_enabled(id, false).unwrap();
                src.set_body_velocity(id, Vec2::Y, 2.).unwrap();
                let mut pose = src.body_transform(id).unwrap();
                pose.p.x = 3.;
                src.set_body_transform(id, pose).unwrap();
                enc.encode_delta(&src, &mut bytes).unwrap();
                dec.apply_delta(&mut dst, &bytes).unwrap();
                assert_eq!(dst.body_transform(id).unwrap().p, pose.p);
                assert_eq!(dst.body_velocity(id), Some((Vec2::ZERO, 0.)));
                assert_eq!(dst.is_body_enabled(id), Some(false));

                src.set_body_enabled(id, false).unwrap();
                assert!(
                    enc.encode_delta(&src, &mut bytes)
                        .unwrap()
                        .bodies
                        .is_empty()
                );
                let mut fresh = <$encoder>::new();
                let frame = fresh.encode_delta(&src, &mut bytes).unwrap();
                assert_eq!(frame.bodies[0].linear_velocity, None);
                assert_eq!(frame.bodies[0].angular_velocity, None);
                let mut synced = <$encoder>::new();
                synced.sync_baseline(&src);
                src.set_body_enabled(id, true).unwrap();
                dst.set_body_enabled(id, true).unwrap();
                for encoder in [&mut fresh, &mut synced, &mut enc] {
                    let frame = encoder.encode_delta(&src, &mut bytes).unwrap();
                    assert_eq!(frame.bodies[0].linear_velocity, Some(Vec2::Y));
                    assert_eq!(frame.bodies[0].angular_velocity, Some(2.));
                }
                dec.apply_delta(&mut dst, &bytes).unwrap();
                assert_eq!(dst.body_velocity(id), src.body_velocity(id));
                assert!(
                    enc.encode_delta(&src, &mut bytes)
                        .unwrap()
                        .bodies
                        .is_empty()
                );
            }

            #[test]
            fn reusable_delta_frame_matches_wire_decoder_and_rejects_corruption() {
                let _guard = crate::MEASURE.lock().unwrap();
                let (mut src, mut dst, id) = pair();
                let desc = BodyDesc2d::dynamic_at(Vec2::X);
                let removed = src.create_body(desc).unwrap();
                assert_eq!(dst.create_body(desc).unwrap(), removed);
                let mut enc = <$encoder>::new();
                let dec = <$decoder>::new();
                let mut checkpoint = <$checkpoint>::default();
                let mut bytes = Vec::new();
                enc.encode_delta(&src, &mut bytes).unwrap();
                let mut frame = dec
                    .apply_delta_with_checkpoint(&mut dst, &bytes, &mut checkpoint)
                    .unwrap();

                src.destroy_body(removed).unwrap();
                let mut pose = src.body_transform(id).unwrap();
                pose.p.x = -123.125;
                src.set_body_transform(id, pose).unwrap();
                src.set_body_velocity(id, -Vec2::X, -0.25).unwrap();
                enc.encode_delta(&src, &mut bytes).unwrap();
                let expected = decode_delta_2d(&bytes, DeltaLimits::default()).unwrap();
                assert_eq!(expected.removed_bodies, [removed]);
                assert!(matches!(
                    expected.bodies[0].position,
                    Some(DeltaPosition2d::Relative(_))
                ));

                let mode = baryx::core::rollback::DigestMode::ExactInternal;
                let prior = dst.canonical_digest(mode).unwrap();
                bytes[DELTA_HEADER_LEN] ^= 1;
                assert_eq!(
                    dec.apply_delta_with_checkpoint_into(
                        &mut dst,
                        &bytes,
                        &mut checkpoint,
                        &mut frame
                    ),
                    Err(PhysicsError::BinaryChecksum)
                );
                assert_eq!(dst.canonical_digest(mode).unwrap(), prior);
                bytes[DELTA_HEADER_LEN] ^= 1;
                dec.apply_delta_with_checkpoint_into(&mut dst, &bytes, &mut checkpoint, &mut frame)
                    .unwrap();
                assert_eq!(frame, expected);
                assert_eq!(dst.body_transform(id).unwrap().p, pose.p);
                assert_eq!(dst.body_velocity(id), src.body_velocity(id));
                assert!(dst.body_transform(removed).is_none());
            }

            #[cfg(all(feature = "std", not(target_arch = "wasm32")))]
            #[test]
            fn delta_2d_apply_delta_with_checkpoint_reuses_checkpoint_zero_alloc() {
                let _guard = crate::MEASURE.lock().unwrap();
                // CountingSystem is process-wide. Nextest already isolates each test.
                if !isolated_allocator_test() {
                    return;
                }
                let (mut src, mut dst, id) = pair();
                let mut enc = <$encoder>::new();
                let dec = <$decoder>::new();
                let mut checkpoint = <$checkpoint>::default();
                let mut bytes = Vec::new();
                src.set_body_velocity(id, Vec2::X, 1.).unwrap();
                enc.encode_delta(&src, &mut bytes).unwrap();
                let mut empty = Vec::new();
                enc.encode_delta(&src, &mut empty).unwrap();
                let mut frame = dec
                    .apply_delta_with_checkpoint(&mut dst, &bytes, &mut checkpoint)
                    .unwrap();
                assert_eq!(dst.body_velocity(id), Some((Vec2::X, 1.)));
                for _ in 0..4 {
                    dec.apply_delta_with_checkpoint(&mut dst, &bytes, &mut checkpoint)
                        .unwrap();
                }
                let before = COUNTER.counts();
                for _ in 0..16 {
                    dec.apply_delta_with_checkpoint(&mut dst, &empty, &mut checkpoint)
                        .unwrap();
                    dec.apply_delta_with_checkpoint_into(
                        &mut dst,
                        &bytes,
                        &mut checkpoint,
                        &mut frame,
                    )
                    .unwrap();
                }
                assert_eq!(COUNTER.counts(), before);
                // A nonempty byte packet also owns the decoded body vector. Verify that
                // the checkpoint path adds no allocations beyond standalone decoding.
                let before = COUNTER.counts();
                let decoded = decode_delta_2d(&bytes, DeltaLimits::default()).unwrap();
                let mid = COUNTER.counts();
                let applied = dec
                    .apply_delta_with_checkpoint(&mut dst, &bytes, &mut checkpoint)
                    .unwrap();
                let after = COUNTER.counts();
                assert_eq!(mid.0 - before.0, after.0 - mid.0);
                assert_eq!(after.1, before.1);
                assert_eq!(decoded, applied);
                assert_eq!(decoded, frame);

                src.set_body_velocity(id, Vec2::Y, 2.).unwrap();
                src.create_body(BodyDesc2d::default()).unwrap();
                enc.encode_delta(&src, &mut bytes).unwrap();
                let mode = baryx::core::rollback::DigestMode::ExactInternal;
                let prior = dst.canonical_digest(mode).unwrap();
                assert_eq!(
                    dec.apply_delta_with_checkpoint(&mut dst, &bytes, &mut checkpoint),
                    Err(PhysicsError::InvalidHandle)
                );
                assert_eq!(dst.canonical_digest(mode).unwrap(), prior);
                assert_eq!(
                    dec.apply_delta_with_checkpoint_into(
                        &mut dst,
                        &bytes,
                        &mut checkpoint,
                        &mut frame
                    ),
                    Err(PhysicsError::InvalidHandle)
                );
                assert_eq!(dst.canonical_digest(mode).unwrap(), prior);
            }
        };
    }

    mod single {
        use super::*;
        check_deltas!(World2d, DeltaEncoder2d, DeltaDecoder2d, CoreCheckpoint2d);
    }

    #[cfg(feature = "f64-world")]
    mod hybrid {
        use super::*;
        check_deltas!(
            World2dF64,
            DeltaEncoder2dF64,
            DeltaDecoder2dF64,
            CoreCheckpoint2dF64
        );
    }

    #[test]
    fn origin_shift_does_not_replay_on_receiver_and_teleports_expire() {
        let _guard = crate::MEASURE.lock().unwrap();
        let make = || {
            let mut w = World2d::try_with_config(Vec2::ZERO, Default::default()).unwrap();
            let b = w.create_body(BodyDesc2d::dynamic_at(Vec2::X)).unwrap();
            w.create_body(BodyDesc2d::static_at(Vec2::Y)).unwrap();
            (w, b)
        };
        let (mut src, b) = make();
        let (mut dst, _) = make();
        let mut enc = DeltaEncoder2d::new();
        enc.sync_baseline(&src);
        let delta = Vec2::new(128., -32.);
        assert_eq!(
            enc.shift_origin(Vec2::splat(f32::NAN)),
            Err(PhysicsError::NonFinite)
        );
        src.shift_origin(delta).unwrap();
        dst.shift_origin(delta).unwrap();
        enc.shift_origin(delta).unwrap();
        let mut packet = Vec::new();
        assert!(
            enc.encode_delta(&src, &mut packet)
                .unwrap()
                .bodies
                .is_empty()
        );
        src.set_body_transform(
            b,
            Transform2 {
                p: Vec2::Y - delta,
                q: Rot2::IDENTITY,
            },
        )
        .unwrap();
        src.step_default(1. / 60.).unwrap();
        let frame = enc.encode_delta(&src, &mut packet).unwrap();
        assert!(frame.bodies[0].flags.teleported);
        DeltaDecoder2d::new()
            .apply_delta(&mut dst, &packet)
            .unwrap();
        assert_eq!(dst.body_transform(b).unwrap().p, Vec2::Y - delta);
        enc.encode_delta(&src, &mut packet).unwrap();
        assert_eq!(packet.len(), DELTA_HEADER_LEN);
    }

    // The sender has independent bodies. The receiver has a joint between the first two
    // and has already disabled the third, so applying flags by ID would lose the wake.
    macro_rules! exercise_island {
        ($src:ident,$dst:ident,$ids:expr,$encoder:expr,$decoder:expr) => {{
            let [a, b, c] = $ids;
            $dst.create_joint(JointDesc2d::weld(a, b, Vec2::ZERO, Vec2::ZERO))
                .unwrap();
            $dst.set_body_enabled(c, false).unwrap();
            $src.set_body_sleeping(a, true).unwrap();
            let mut enc = $encoder;
            enc.sync_baseline(&$src);
            $src.wake_body(a).unwrap();
            $src.set_body_sleeping(b, true).unwrap();
            $src.set_body_sleeping(c, true).unwrap();
            let mut packet = Vec::new();
            let frame = enc.encode_delta(&$src, &mut packet).unwrap();
            assert!(frame.bodies[0].flags.woke_up);
            assert!(frame.bodies[1].flags.went_to_sleep && frame.bodies[2].flags.went_to_sleep);
            $decoder.apply_delta(&mut $dst, &packet).unwrap();
            assert_eq!($dst.is_body_awake(a), Some(true));
            assert_eq!($dst.is_body_awake(b), Some(true));
            assert_eq!($dst.is_body_enabled(c), Some(false));
        }};
    }
    #[test]
    fn wake_wins_over_island_sleep_and_disabled_receiver_skips_sleep() {
        let _guard = crate::MEASURE.lock().unwrap();
        let mut src = World2d::new();
        let mut dst = World2d::new();
        let ids = [0., 2., 4.].map(|x| {
            let desc = BodyDesc2d::dynamic_at(Vec2::X * x);
            let id = src.create_body(desc).unwrap();
            assert_eq!(dst.create_body(desc).unwrap(), id);
            id
        });
        exercise_island!(src, dst, ids, DeltaEncoder2d::new(), DeltaDecoder2d::new());
    }
    #[cfg(feature = "f64-world")]
    #[test]
    fn hybrid_island_transitions_and_same_tick_teleport() {
        let _guard = crate::MEASURE.lock().unwrap();
        let mut src = World2dF64::new();
        let mut dst = World2dF64::new();
        let ids = [0., 2., 4.].map(|x| {
            let p = DVec2::new(x, 0.);
            let id = src.create_body_f64(p, BodyDesc2d::default()).unwrap();
            assert_eq!(dst.create_body_f64(p, BodyDesc2d::default()).unwrap(), id);
            id
        });
        exercise_island!(
            src,
            dst,
            ids,
            DeltaEncoder2dF64::new(),
            DeltaDecoder2dF64::new()
        );
        let mut enc = DeltaEncoder2dF64::new();
        enc.sync_baseline(&src);
        src.set_body_transform_f64(
            ids[0],
            WorldTransform2F64 {
                p: DVec2::new(12., 0.),
                q: Rot2::IDENTITY,
            },
        )
        .unwrap();
        src.step_default(1. / 60.).unwrap();
        let mut packet = Vec::new();
        let first = enc.encode_delta(&src, &mut packet).unwrap();
        assert!(first.bodies[0].flags.teleported);
        enc.encode_delta(&src, &mut packet).unwrap();
        assert_eq!(packet.len(), DELTA_HEADER_LEN);
    }
}

#[cfg(feature = "3d")]
mod three {
    use super::*;
    use baryx::d3::*;

    #[cfg(all(feature = "std", not(target_arch = "wasm32")))]
    fn roundtrip<P: WorldPos3>() {
        let mut src = World3dCore::<P>::try_with_config(Vec3::ZERO, Default::default()).unwrap();
        let mut dst = World3dCore::<P>::try_with_config(Vec3::ZERO, Default::default()).unwrap();
        let desc = BodyDesc3d::dynamic_at(P::default());
        let id = src.create_body(desc).unwrap();
        assert_eq!(dst.create_body(desc).unwrap(), id);
        check_roundtrip_allocations!(
            src,
            dst,
            id,
            DeltaEncoder3dCore<P>,
            DeltaDecoder3dCore<P>,
            Vec3::X,
            Vec3::ZERO
        );
    }
    #[cfg(all(feature = "std", not(target_arch = "wasm32")))]
    #[test]
    fn active_and_sleeping_3d_encode_apply_zero_alloc() {
        let _guard = crate::MEASURE.lock().unwrap();
        roundtrip::<Vec3>();
        #[cfg(feature = "f64-world")]
        roundtrip::<DVec3>();
    }

    #[test]
    fn multi_chunk_packets_match_foundation_and_failed_encode_preserves_baseline() {
        let _guard = crate::MEASURE.lock().unwrap();
        let mut world = World3d::new();
        let mut ids = Vec::new();
        for i in 0..350 {
            ids.push(
                world
                    .create_body(BodyDesc3d::dynamic_at(Vec3::new(i as f32, -0.75, 1.25)))
                    .unwrap(),
            );
        }
        for precision in [QuatPrecision::Bits32, QuatPrecision::Bits64] {
            let mut enc = DeltaEncoder3d::try_new(DeltaQuantConfig {
                quat_precision: precision,
                ..Default::default()
            })
            .unwrap();
            let mut wire = Vec::new();
            let mut reference = Vec::new();
            let frame = enc.encode_delta(&world, &mut wire).unwrap();
            encode_delta_3d(frame, &mut reference).unwrap();
            assert!(wire.len() > 4096);
            assert_eq!(wire, reference);
            let id = ids[0];
            world.set_body_velocity(id, Vec3::Y, Vec3::X).unwrap();
            let last = ids.pop().unwrap();
            world
                .set_body_transform(last, Vec3::X * 1e16, Quat::IDENTITY)
                .unwrap();
            assert_eq!(
                enc.encode_delta(&world, &mut wire),
                Err(PhysicsError::CapacityExceeded)
            );
            assert_eq!(wire, reference);
            world.destroy_body(last).unwrap();
            let frame = enc.encode_delta(&world, &mut wire).unwrap();
            assert_eq!(frame.removed_bodies, [last]);
            assert_eq!(frame.bodies[0].linear_velocity, Some(Vec3::Y));
            encode_delta_3d(frame, &mut reference).unwrap();
            assert_eq!(wire, reference);
            world.set_body_velocity(id, Vec3::ZERO, Vec3::ZERO).unwrap();
        }
    }

    fn rebase<P: WorldPos3>(delta: P) {
        let mut src = World3dCore::<P>::try_with_config(Vec3::ZERO, Default::default()).unwrap();
        let mut dst = World3dCore::<P>::try_with_config(Vec3::ZERO, Default::default()).unwrap();
        let b = src
            .create_body(BodyDesc3d::dynamic_at(P::default()))
            .unwrap();
        assert_eq!(
            dst.create_body(BodyDesc3d::dynamic_at(P::default()))
                .unwrap(),
            b
        );
        let mut enc = DeltaEncoder3dCore::<P>::new();
        enc.sync_baseline(&src);
        assert_eq!(
            enc.shift_origin(P::from_dvec3(DVec3::new(0., f64::INFINITY, 0.))),
            Err(PhysicsError::NonFinite)
        );
        src.shift_origin(delta).unwrap();
        dst.shift_origin(delta).unwrap();
        enc.shift_origin(delta).unwrap();
        let mut packet = Vec::new();
        assert!(
            enc.encode_delta(&src, &mut packet)
                .unwrap()
                .bodies
                .is_empty()
        );
        let p = src.body_transform(b).unwrap().p.add_f32(Vec3::Y);
        src.set_body_transform(b, p, Quat::IDENTITY).unwrap();
        src.step(1. / 60.).unwrap();
        let first = enc.encode_delta(&src, &mut packet).unwrap();
        assert!(first.bodies[0].flags.teleported);
        DeltaDecoder3dCore::<P>::new()
            .apply_delta(&mut dst, &packet)
            .unwrap();
        assert_eq!(dst.body_transform(b).unwrap().p, p);
        enc.encode_delta(&src, &mut packet).unwrap();
        assert_eq!(packet.len(), DELTA_HEADER_LEN);
    }
    #[test]
    fn origin_shift_and_same_tick_teleport() {
        let _guard = crate::MEASURE.lock().unwrap();
        rebase(Vec3::new(128., -32., 1.));
    }
    #[cfg(feature = "f64-world")]
    #[test]
    fn double_precision_shift_and_same_tick_teleport() {
        let _guard = crate::MEASURE.lock().unwrap();
        rebase(DVec3::new(100_000_000.25, -32., 1.));
    }

    #[test]
    fn island_wakes_last_and_disabled_receiver_skips_velocity_and_sleep() {
        let _guard = crate::MEASURE.lock().unwrap();
        let mut src = World3d::new();
        let mut dst = World3d::new();
        let [a, b, c] = [0., 2., 4.].map(|x| {
            let p = Vec3::X * x;
            let id = src.create_body(BodyDesc3d::dynamic_at(p)).unwrap();
            assert_eq!(dst.create_body(BodyDesc3d::dynamic_at(p)).unwrap(), id);
            id
        });
        dst.create_joint(JointDesc3d::fixed(a, b, Default::default()))
            .unwrap();
        dst.set_body_enabled(c, false).unwrap();
        src.set_body_sleeping(a, true).unwrap();
        src.set_body_velocity(c, Vec3::Y, Vec3::ZERO).unwrap();
        let mut enc = DeltaEncoder3d::new();
        enc.sync_baseline(&src);
        src.wake_body(a).unwrap();
        src.set_body_sleeping(b, true).unwrap();
        src.set_body_sleeping(c, true).unwrap();
        let mut packet = Vec::new();
        let frame = enc.encode_delta(&src, &mut packet).unwrap();
        assert!(frame.bodies[0].flags.woke_up);
        assert!(frame.bodies[1].flags.went_to_sleep && frame.bodies[2].flags.went_to_sleep);
        assert!(frame.bodies[2].linear_velocity.is_some());
        DeltaDecoder3d::new()
            .apply_delta(&mut dst, &packet)
            .unwrap();
        assert_eq!(dst.is_body_awake(a), Some(true));
        assert_eq!(dst.is_body_awake(b), Some(true));
        assert_eq!(dst.is_body_enabled(c), Some(false));
    }

    #[cfg(all(feature = "std", not(target_arch = "wasm32")))]
    #[test]
    fn delta_3d_apply_delta_with_checkpoint_into_reuses_buffers_zero_alloc() {
        let _guard = crate::MEASURE.lock().unwrap();
        if !isolated_allocator_test() {
            return;
        }
        let mut src = World3d::new();
        let mut dst = World3d::new();
        let id = src.create_body(BodyDesc3d::dynamic_at(Vec3::Y)).unwrap();
        assert_eq!(
            dst.create_body(BodyDesc3d::dynamic_at(Vec3::Y)).unwrap(),
            id
        );
        for w in [&mut src, &mut dst] {
            w.attach_shape(
                id,
                ShapeDesc3d::new(Shape3d::Sphere(Sphere3d::try_new(0.5).unwrap())),
            )
            .unwrap();
        }
        let mut enc = DeltaEncoder3d::new();
        let dec = DeltaDecoder3d::new();
        let mut cp = CoreCheckpoint3d::<Vec3>::default();
        let mut bytes = Vec::new();
        src.set_body_velocity(id, Vec3::X, Vec3::Y).unwrap();
        enc.encode_delta(&src, &mut bytes).unwrap();
        let mut empty = Vec::new();
        enc.encode_delta(&src, &mut empty).unwrap();
        let mut frame = dec
            .apply_delta_with_checkpoint(&mut dst, &bytes, &mut cp)
            .unwrap();
        for _ in 0..4 {
            dec.apply_delta_with_checkpoint_into(&mut dst, &bytes, &mut cp, &mut frame)
                .unwrap();
        }
        // Corrupt checksum once, verify retry recovers without leaking or reallocating.
        bytes[DELTA_HEADER_LEN] ^= 1;
        assert_eq!(
            dec.apply_delta_with_checkpoint_into(&mut dst, &bytes, &mut cp, &mut frame),
            Err(PhysicsError::BinaryChecksum)
        );
        bytes[DELTA_HEADER_LEN] ^= 1;

        let before = COUNTER.counts();
        for _ in 0..16 {
            dec.apply_delta_with_checkpoint_into(&mut dst, &empty, &mut cp, &mut frame)
                .unwrap();
            dec.apply_delta_with_checkpoint_into(&mut dst, &bytes, &mut cp, &mut frame)
                .unwrap();
        }
        assert_eq!(COUNTER.counts(), before);
    }
}

#[cfg(all(feature = "std", not(target_arch = "wasm32")))]
mod live_inspector_alloc;
