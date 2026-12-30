//! Integration tests for `BARYXREC` v1 offline recording, playback, and 1-ULP dual-peer diffing.

use baryx::foundation::error::PhysicsError;
use baryx::recording::{
    RECORDING_MAGIC, RecordingArchive, RecordingLimits, decode_recording, encode_recording,
    ulp_distance_f32, ulp_distance_f64,
};

#[test]
fn ulp_distance_and_dt_bounds_contract() {
    assert_eq!(
        ulp_distance_f32(
            1.0_f32.to_bits(),
            f32::from_bits(1.0_f32.to_bits() + 3).to_bits()
        ),
        Some(3)
    );
    assert_eq!(
        ulp_distance_f32((-0.0_f32).to_bits(), 0.0_f32.to_bits()),
        Some(0)
    );
    assert_eq!(
        ulp_distance_f32(f32::NAN.to_bits(), 0.0_f32.to_bits()),
        None
    );
    assert_eq!(
        ulp_distance_f64(
            1.0_f64.to_bits(),
            f64::from_bits(1.0_f64.to_bits() + 5).to_bits()
        ),
        Some(5)
    );
    assert_eq!(
        ulp_distance_f64(f64::INFINITY.to_bits(), 1.0_f64.to_bits()),
        None
    );

    // Reject timesteps outside the World2d/World3d supported range (1e-8..=1e3).
    let mut buf = Vec::new();
    for bad_dt in [0.0_f32, -1.0 / 60.0, 1.0e-9, 1.0e4] {
        let archive = RecordingArchive {
            world_kind: baryx::foundation::binary::WorldKind::World3d,
            fixed_dt: bad_dt,
            label: "bad-dt".to_string(),
            frames: Vec::new(),
        };
        assert_eq!(
            encode_recording(&archive, &mut buf),
            Err(PhysicsError::InvalidParameter)
        );
    }
    assert_eq!(
        decode_recording(b"SHORT", RecordingLimits::default()),
        Err(PhysicsError::BinaryMalformed)
    );
}

#[cfg(feature = "3d")]
mod d3_tests {
    use super::*;
    use baryx::core::rollback::DigestMode;
    use baryx::d3::prelude as d3;
    use baryx::recording::{
        RecordingDivergence, WorldRecorder3d, WorldReplayer3d, diff_recordings_3d,
    };

    fn build_3d_stack() -> (d3::World3d, d3::BodyId) {
        let mut world = d3::World3d::new();
        let ground = world
            .create_body(d3::BodyDesc3d::static_at(d3::Vec3::new(0.0, -0.5, 0.0)))
            .unwrap();
        world
            .attach_shape(
                ground,
                d3::ShapeDesc3d::new(d3::Shape3d::Box(
                    d3::Box3d::try_new(d3::Vec3::new(10.0, 0.5, 10.0)).unwrap(),
                )),
            )
            .unwrap();

        let mut top = ground;
        for i in 0..4 {
            let b = world
                .create_body(d3::BodyDesc3d::dynamic_at(d3::Vec3::new(
                    0.0,
                    0.55 + i as f32 * 1.05,
                    0.0,
                )))
                .unwrap();
            world
                .attach_shape(
                    b,
                    d3::ShapeDesc3d::new(d3::Shape3d::Box(
                        d3::Box3d::try_new(d3::Vec3::splat(0.45)).unwrap(),
                    )),
                )
                .unwrap();
            top = b;
        }
        (world, top)
    }

    #[test]
    fn record_and_diff_3d_pinpoints_exact_1_ulp_tick_and_field() {
        let dt = 1.0 / 60.0;
        let (mut world_a, target_a) = build_3d_stack();
        let (mut world_b, target_b) = build_3d_stack();
        assert_eq!(target_a, target_b);

        assert_eq!(
            WorldRecorder3d::try_new(1.0e-9, "too-small").unwrap_err(),
            PhysicsError::InvalidParameter
        );

        let mut rec_a = WorldRecorder3d::try_new(dt, "peer-a-ref").unwrap();
        let mut rec_b = WorldRecorder3d::try_new(dt, "peer-b-perturbed").unwrap();

        rec_a.record_frame(&world_a, Some("initial")).unwrap();
        rec_b.record_frame(&world_b, Some("initial")).unwrap();

        let inject_tick = 15u64;
        for tick in 1..=30u64 {
            world_a.step(dt).unwrap();
            world_b.step(dt).unwrap();
            let note_b = if tick == inject_tick {
                let (mut v, w) = world_b.body_velocity(target_b).unwrap();
                let base = if v.x == 0.0 { 1.0_f32 } else { v.x };
                let (va, wa) = world_a.body_velocity(target_a).unwrap();
                world_a
                    .set_body_velocity(target_a, d3::Vec3::new(base, va.y, va.z), wa)
                    .unwrap();
                v.x = f32::from_bits(base.to_bits() + 1);
                world_b.set_body_velocity(target_b, v, w).unwrap();
                Some("injected +1 ULP velocity.x")
            } else {
                None
            };
            rec_a.record_frame(&world_a, None).unwrap();
            rec_b.record_frame(&world_b, note_b).unwrap();
        }

        let bytes_a = rec_a.to_bytes().unwrap();
        let bytes_b = rec_b.to_bytes().unwrap();
        assert_eq!(&bytes_a[..8], RECORDING_MAGIC);
        assert_eq!(&bytes_b[..8], RECORDING_MAGIC);
        assert_eq!(&bytes_a[..8], RECORDING_MAGIC);
        assert_eq!(&bytes_b[..8], RECORDING_MAGIC);

        assert_eq!(diff_recordings_3d(&bytes_a, &bytes_a).unwrap(), None);

        let report = diff_recordings_3d(&bytes_a, &bytes_b)
            .unwrap()
            .expect("expected desync report");
        assert_eq!(report.diff_error, None);
        match report.divergence {
            RecordingDivergence::DigestMismatch {
                frame_index, tick, ..
            } => {
                assert_eq!(frame_index, inject_tick as usize);
                assert_eq!(tick, inject_tick);
            }
            other => panic!("unexpected divergence kind: {other:?}"),
        }
        assert_eq!(report.note_b.as_deref(), Some("injected +1 ULP velocity.x"));
        match report.state_diff {
            Some(d3::WorldStateDiff3d::BodyField {
                id,
                field,
                a_bits,
                b_bits,
            }) => {
                assert_eq!(id, target_a);
                assert_eq!(field, "linear_velocity.x");
                assert_eq!(ulp_distance_f32(a_bits as u32, b_bits as u32), Some(1));
            }
            other => panic!("expected BodyField linear_velocity.x, got {other:?}"),
        }

        let replayer = WorldReplayer3d::from_bytes(&bytes_a).unwrap();
        assert_eq!(replayer.label(), "peer-a-ref");
        assert_eq!(replayer.frame_count(), 31);
        let mut restored = d3::World3d::new();
        for idx in [30usize, 0, 15, 22] {
            let tick = replayer.restore_frame(idx, &mut restored).unwrap();
            assert_eq!(tick, idx as u64);
            assert_eq!(
                restored.state_digest(DigestMode::ExactInternal).unwrap(),
                replayer.frame(idx).unwrap().digest
            );
        }
    }

    #[test]
    fn sparse_non_keyframe_external_input_fails_atomically_and_supports_stepper() {
        let dt = 1.0 / 60.0;
        let (mut w, target) = build_3d_stack();
        let mut rec = WorldRecorder3d::try_new(dt, "sparse-input")
            .unwrap()
            .with_keyframe_interval(10);
        rec.record_frame(&w, Some("kf0")).unwrap();
        w.step(dt).unwrap();
        w.set_body_velocity(target, d3::Vec3::new(3.5, 0.0, 0.0), d3::Vec3::ZERO)
            .unwrap();
        rec.record_frame(&w, Some("external-input-tick-1")).unwrap();
        let bytes = rec.to_bytes().unwrap();

        // Pre-populate a caller world and verify failed restore leaves it completely untouched.
        let (mut caller_world, _) = build_3d_stack();
        for _ in 0..5 {
            caller_world.step(dt).unwrap();
        }
        let caller_digest_before = caller_world
            .state_digest(DigestMode::ExactInternal)
            .unwrap();
        let caller_tick_before = caller_world.step_index();

        let replayer = WorldReplayer3d::from_bytes(&bytes).unwrap();
        assert_eq!(
            replayer.restore_frame(1, &mut caller_world),
            Err(PhysicsError::BinaryChecksum)
        );
        assert_eq!(caller_world.step_index(), caller_tick_before);
        assert_eq!(
            caller_world
                .state_digest(DigestMode::ExactInternal)
                .unwrap(),
            caller_digest_before
        );

        // Replaying with the external input stepper restores exact tick 1 and matching digest.
        let registry = d3::CustomConstraintRegistry3d::new();
        let restored_tick = replayer
            .restore_frame_with_registry_and_stepper(
                1,
                &mut caller_world,
                &registry,
                |w, tick, step_dt| {
                    w.step(step_dt)?;
                    if tick == 1 {
                        w.set_body_velocity(target, d3::Vec3::new(3.5, 0.0, 0.0), d3::Vec3::ZERO)?;
                    }
                    Ok(())
                },
            )
            .unwrap();
        assert_eq!(restored_tick, 1);
        assert_eq!(
            caller_world
                .state_digest(DigestMode::ExactInternal)
                .unwrap(),
            replayer.frame(1).unwrap().digest
        );
    }

    #[test]
    fn recording_decoder_rejects_corrupt_truncated_and_wrong_kind_streams() {
        let dt = 1.0 / 60.0;
        let (world, _) = build_3d_stack();
        let mut rec = WorldRecorder3d::try_new(dt, "validator").unwrap();
        rec.record_frame(&world, None).unwrap();
        let bytes = rec.to_bytes().unwrap();

        let mut corrupted = bytes.clone();
        corrupted[45] ^= 0x01;
        assert_eq!(
            decode_recording(&corrupted, RecordingLimits::default()),
            Err(PhysicsError::BinaryChecksum)
        );
        assert_eq!(
            decode_recording(&bytes[..bytes.len() - 4], RecordingLimits::default()),
            Err(PhysicsError::BinaryMalformed)
        );
        #[cfg(feature = "2d")]
        assert_eq!(
            baryx::recording::WorldReplayer2d::from_bytes(&bytes).unwrap_err(),
            PhysicsError::BinarySchema
        );
    }
}

#[cfg(feature = "2d")]
mod d2_tests {
    use super::*;
    use baryx::core::rollback::DigestMode;
    use baryx::d2::prelude as d2;
    use baryx::recording::{
        RecordingDivergence, WorldRecorder2d, WorldReplayer2d, diff_recordings_2d,
    };

    fn build_2d_stack() -> (d2::World2d, d2::BodyId) {
        let mut world = d2::World2d::new();
        let ground = world
            .create_body(d2::BodyDesc2d::static_at(d2::Vec2::new(0.0, -0.5)))
            .unwrap();
        world
            .attach_shape(
                ground,
                d2::ShapeDesc2d::new(d2::Shape2d::Box(
                    d2::Box2d::try_new(d2::Vec2::new(10.0, 0.5)).unwrap(),
                )),
            )
            .unwrap();

        let mut top = ground;
        for i in 0..4 {
            let b = world
                .create_body(d2::BodyDesc2d::dynamic_at(d2::Vec2::new(
                    0.0,
                    0.55 + i as f32 * 1.05,
                )))
                .unwrap();
            world
                .attach_shape(
                    b,
                    d2::ShapeDesc2d::new(d2::Shape2d::Box(
                        d2::Box2d::try_new(d2::Vec2::splat(0.45)).unwrap(),
                    )),
                )
                .unwrap();
            top = b;
        }
        (world, top)
    }

    #[test]
    fn record_and_diff_2d_with_sparse_keyframes_and_1_ulp_detection() {
        let dt = 1.0 / 60.0;
        let (mut world_sparse, _) = build_2d_stack();
        let (mut world_a, target_a) = build_2d_stack();
        let (mut world_b, target_b) = build_2d_stack();

        assert_eq!(
            WorldRecorder2d::try_new(1.0e-9, "too-small").unwrap_err(),
            PhysicsError::InvalidParameter
        );

        let mut sparse = WorldRecorder2d::try_new(dt, "peer-2d-sparse")
            .unwrap()
            .with_keyframe_interval(10);
        sparse.record_frame(&world_sparse, Some("start")).unwrap();

        let mut rec_a = WorldRecorder2d::try_new(dt, "peer-2d-a").unwrap();
        let mut rec_b = WorldRecorder2d::try_new(dt, "peer-2d-b").unwrap();
        rec_a.record_frame(&world_a, None).unwrap();
        rec_b.record_frame(&world_b, None).unwrap();

        let inject_tick = 12u64;
        for tick in 1..=25u64 {
            world_sparse.step(dt).unwrap();
            sparse.record_frame(&world_sparse, None).unwrap();

            world_a.step(dt).unwrap();
            world_b.step(dt).unwrap();
            if tick == inject_tick {
                let mut tf = world_b.body_transform(target_b).unwrap();
                let base = 1.0_f32;
                let mut tf_a = world_a.body_transform(target_a).unwrap();
                tf_a.p.x = base;
                world_a.set_body_transform(target_a, tf_a).unwrap();
                tf.p.x = f32::from_bits(base.to_bits() + 1);
                world_b.set_body_transform(target_b, tf).unwrap();
            }
            rec_a.record_frame(&world_a, None).unwrap();
            rec_b.record_frame(&world_b, None).unwrap();
        }

        let sparse_bytes = sparse.to_bytes().unwrap();
        let sparse_replayer = WorldReplayer2d::from_bytes(&sparse_bytes).unwrap();
        assert!(sparse_replayer.frame(10).unwrap().world_state.is_some());
        assert!(sparse_replayer.frame(17).unwrap().world_state.is_none());
        let mut probe = d2::World2d::new();
        assert_eq!(sparse_replayer.restore_frame(17, &mut probe).unwrap(), 17);
        assert_eq!(
            probe.state_digest(DigestMode::ExactInternal).unwrap(),
            sparse_replayer.frame(17).unwrap().digest
        );

        let bytes_a = rec_a.to_bytes().unwrap();
        let bytes_b = rec_b.to_bytes().unwrap();
        assert_eq!(&bytes_a[..8], RECORDING_MAGIC);
        assert_eq!(&bytes_b[..8], RECORDING_MAGIC);
        let report = diff_recordings_2d(&bytes_a, &bytes_b)
            .unwrap()
            .expect("expected 2D desync report");
        assert_eq!(report.diff_error, None);
        assert!(matches!(
            report.divergence,
            RecordingDivergence::DigestMismatch {
                frame_index: 12,
                tick: 12,
                ..
            }
        ));
        match report.state_diff {
            Some(d2::WorldStateDiff2d::BodyPosition {
                id,
                field,
                a_bits,
                b_bits,
                ..
            }) => {
                assert_eq!(id, target_a);
                assert_eq!(field, "position.x");
                assert_eq!(ulp_distance_f32(a_bits as u32, b_bits as u32), Some(1));
            }
            other => panic!("expected 2D BodyPosition position.x, got {other:?}"),
        }
    }

    #[test]
    fn sparse_2d_external_input_fails_atomically_and_diff_preserves_divergence() {
        let dt = 1.0 / 60.0;
        let (mut wa, target_a) = build_2d_stack();
        let (mut wb, target_b) = build_2d_stack();
        let mut rec_a = WorldRecorder2d::try_new(dt, "a")
            .unwrap()
            .with_keyframe_interval(10);
        let mut rec_b = WorldRecorder2d::try_new(dt, "b")
            .unwrap()
            .with_keyframe_interval(10);
        rec_a.record_frame(&wa, Some("init-a")).unwrap();
        rec_b.record_frame(&wb, Some("init-b")).unwrap();
        wa.step(dt).unwrap();
        wb.step(dt).unwrap();
        wb.set_body_velocity(target_b, d2::Vec2::new(2.0, 0.0), 0.0)
            .unwrap();
        rec_a.record_frame(&wa, Some("tick1-a")).unwrap();
        rec_b.record_frame(&wb, Some("tick1-b-impulse")).unwrap();

        let bytes_a = rec_a.to_bytes().unwrap();
        let bytes_b = rec_b.to_bytes().unwrap();
        assert_eq!(&bytes_a[..8], RECORDING_MAGIC);
        assert_eq!(&bytes_b[..8], RECORDING_MAGIC);

        // Caller world remains untouched on failed sparse restore.
        let before_digest = wa.state_digest(DigestMode::ExactInternal).unwrap();
        let rep_b = WorldReplayer2d::from_bytes(&bytes_b).unwrap();
        assert_eq!(
            rep_b.restore_frame(1, &mut wa),
            Err(PhysicsError::BinaryChecksum)
        );
        assert_eq!(
            wa.state_digest(DigestMode::ExactInternal).unwrap(),
            before_digest
        );
        let _ = target_a;

        // Dual-peer diff still preserves divergence and notes while reporting diff_error.
        let report = diff_recordings_2d(&bytes_a, &bytes_b)
            .unwrap()
            .expect("expected sparse divergence report");
        assert!(matches!(
            report.divergence,
            RecordingDivergence::DigestMismatch {
                frame_index: 1,
                tick: 1,
                ..
            }
        ));
        assert_eq!(report.state_diff, None);
        assert_eq!(report.diff_error, Some(PhysicsError::BinaryChecksum));
        assert_eq!(report.note_a.as_deref(), Some("tick1-a"));
        assert_eq!(report.note_b.as_deref(), Some("tick1-b-impulse"));
    }
}

#[cfg(all(feature = "3d", feature = "softbody"))]
mod softbody_recording_tests {
    use super::*;
    use baryx::d3::prelude as d3;
    use baryx::recording::{
        RecordingDivergence, WorldRecorder3d, diff_recordings_3d,
        diff_recordings_3d_with_worlds_and_registry,
    };
    use baryx::softbody::{SoftBodyAsset3d, SoftBodyConfig3d, SoftBodyController3d};

    #[test]
    fn host_tears_are_restored_alongside_recorded_world_divergence() {
        use baryx::RollbackParticipant;
        let dt = 1.0 / 60.0;
        let asset = SoftBodyAsset3d::cloth_grid(4, 4, 0.2, 0.05, 1e-5, 0.05).unwrap();
        let pose = d3::BodyPose3d::new(d3::Vec3::ZERO, d3::Quat::IDENTITY);
        let cfg = SoftBodyConfig3d::default();

        let mut wa = d3::World3d::new();
        let mut sa = SoftBodyController3d::new(asset.clone(), pose, cfg).unwrap();
        let mut wb = d3::World3d::new();
        let mut sb = SoftBodyController3d::new(asset.clone(), pose, cfg).unwrap();

        let mut rec_a = WorldRecorder3d::try_new(dt, "soft-a").unwrap();
        let mut rec_b = WorldRecorder3d::try_new(dt, "soft-b").unwrap();
        rec_a.record_frame(&wa, Some("intact")).unwrap();
        rec_b.record_frame(&wb, Some("intact")).unwrap();

        assert!(sb.tear_edge(0).unwrap());
        sa.step(&mut wa, dt).unwrap();
        sb.step(&mut wb, dt).unwrap();
        let mut a = Vec::new();
        let mut b = Vec::new();
        sa.capture_state(&mut a);
        sb.capture_state(&mut b);
        assert_ne!(a, b);
        // Record a corresponding rigid mutation to make the divergence visible to the world recorder.
        wb.create_body(d3::BodyDesc3d::default()).unwrap();
        rec_a.record_frame(&wa, Some("tick1-intact")).unwrap();
        rec_b.record_frame(&wb, Some("tick1-torn")).unwrap();

        let bytes_a = rec_a.to_bytes().unwrap();
        let bytes_b = rec_b.to_bytes().unwrap();
        assert_eq!(&bytes_a[..8], RECORDING_MAGIC);
        assert_eq!(&bytes_b[..8], RECORDING_MAGIC);

        let report_no_ext = diff_recordings_3d(&bytes_a, &bytes_b)
            .unwrap()
            .expect("expected softbody desync report");
        assert!(matches!(
            report_no_ext.divergence,
            RecordingDivergence::DigestMismatch {
                frame_index: 1,
                tick: 1,
                ..
            }
        ));
        assert!(report_no_ext.state_diff.is_some());
        assert_eq!(report_no_ext.diff_error, None);
        assert_eq!(report_no_ext.note_a.as_deref(), Some("tick1-intact"));
        assert_eq!(report_no_ext.note_b.as_deref(), Some("tick1-torn"));

        let mut ra_world = d3::World3d::new();
        let mut ra_sb = SoftBodyController3d::new(asset.clone(), pose, cfg).unwrap();
        let mut rb_world = d3::World3d::new();
        let mut rb_sb = SoftBodyController3d::new(asset, pose, cfg).unwrap();
        let registry = d3::CustomConstraintRegistry3d::new();
        let report_ext = diff_recordings_3d_with_worlds_and_registry(
            &bytes_a,
            &bytes_b,
            &mut ra_world,
            &mut rb_world,
            &registry,
            RecordingLimits::default(),
        )
        .unwrap()
        .expect("expected extension desync report");
        assert_eq!(report_ext.diff_error, None);
        ra_sb.restore_state(&a).unwrap();
        rb_sb.restore_state(&b).unwrap();
        assert_eq!(sa.state_digest(), ra_sb.state_digest());
        assert_eq!(sb.state_digest(), rb_sb.state_digest());
        assert_eq!(ra_sb.torn_edge_count(), 0);
        assert_eq!(rb_sb.torn_edge_count(), 1);
    }
}

// ============================================================================
// BARYXREC v1 & BARYXSTR v1: Command-Stream Recording, Embedded StepProfile,
// Compression, Streaming Chunked I/O, and Chaos/Atomicity Integration Tests
// ============================================================================

#[cfg(feature = "2d")]
mod command_stream_recording_2d_tests {
    use super::*;
    use baryx::core::rollback::DigestMode;
    use baryx::d2::prelude as d2;
    use baryx::recording::{
        RECORDING_FLAG_COMPRESSED, RECORDING_FLAG_HAS_COMMANDS, RECORDING_FLAG_HAS_PROFILES,
        RECORDING_SCHEMA_MAJOR, RECORDING_SCHEMA_MINOR, RecordedCommand2d, RecordingEncodeOptions,
        StreamChunkConfig, WorldRecorder2d, WorldReplayer2d, compress_block,
        decode_recording_owned, decompress_block, diff_recordings_2d,
    };
    use std::sync::atomic::{AtomicU64, Ordering};

    static CLOCK_2D: AtomicU64 = AtomicU64::new(1_000_000);
    fn test_clock_2d() -> u64 {
        CLOCK_2D.fetch_add(15_000, Ordering::Relaxed)
    }

    fn build_2d_arena() -> (d2::World2d, d2::BodyId, d2::BodyId, d2::BodyId, d2::JointId) {
        let mut world = d2::World2d::new();
        world.set_profile_clock(Some(test_clock_2d));

        let ground = world
            .create_body(d2::BodyDesc2d::static_at(d2::Vec2::new(0.0, -0.5)))
            .unwrap();
        world
            .attach_shape(
                ground,
                d2::ShapeDesc2d::new(d2::Shape2d::Box(
                    d2::Box2d::try_new(d2::Vec2::new(20.0, 0.5)).unwrap(),
                )),
            )
            .unwrap();

        let anchor = world
            .create_body(d2::BodyDesc2d::dynamic_at(d2::Vec2::new(-2.0, 1.0)))
            .unwrap();
        world
            .attach_shape(
                anchor,
                d2::ShapeDesc2d::new(d2::Shape2d::Box(
                    d2::Box2d::try_new(d2::Vec2::splat(0.45)).unwrap(),
                )),
            )
            .unwrap();

        let linked = world
            .create_body(d2::BodyDesc2d::dynamic_at(d2::Vec2::new(-0.8, 1.0)))
            .unwrap();
        world
            .attach_shape(
                linked,
                d2::ShapeDesc2d::new(d2::Shape2d::Circle(d2::Circle2d::try_new(0.4).unwrap())),
            )
            .unwrap();

        let joint = world
            .create_joint(
                d2::JointDesc2d::revolute(
                    anchor,
                    linked,
                    d2::Vec2::new(0.6, 0.0),
                    d2::Vec2::new(-0.6, 0.0),
                )
                .with_break_force(180.0),
            )
            .unwrap();

        let runner = world
            .create_body(d2::BodyDesc2d::dynamic_at(d2::Vec2::new(2.5, 0.6)))
            .unwrap();
        world
            .attach_shape(
                runner,
                d2::ShapeDesc2d::new(d2::Shape2d::Capsule(
                    d2::Capsule2d::try_vertical(0.3, 0.25).unwrap(),
                )),
            )
            .unwrap();

        (world, ground, anchor, runner, joint)
    }

    #[test]
    fn sparse_1000_frame_2d_command_stream_random_seek_0_bit_parity_and_compression() {
        let dt = 1.0 / 60.0;
        let (mut world, _ground, anchor, runner, initial_joint) = build_2d_arena();
        let mut recorder = WorldRecorder2d::try_new(dt, "v1-2d-1000")
            .unwrap()
            .with_keyframe_interval(100)
            .with_profile_capture(true);

        recorder.record_frame(&world, Some("t0")).unwrap();

        let mut expected_digests = Vec::with_capacity(1000);
        expected_digests.push(world.state_digest(DigestMode::ExactInternal).unwrap());

        let mut spawned: Vec<d2::BodyId> = Vec::new();
        let mut custom_count = 0usize;

        for tick in 1..1000u64 {
            let mut cmds = Vec::new();

            if tick % 40 == 5 {
                let x = -4.0 + ((tick % 11) as f32) * 0.7;
                cmds.push(RecordedCommand2d::CreateBody {
                    desc: d2::BodyDesc2d::dynamic_at(d2::Vec2::new(x, 3.5)),
                    shapes: vec![d2::ShapeDesc2d::new(d2::Shape2d::Box(
                        d2::Box2d::try_new(d2::Vec2::new(0.35, 0.35)).unwrap(),
                    ))],
                });
            }
            if tick % 80 == 45 && !spawned.is_empty() {
                let victim = spawned.remove(0);
                cmds.push(RecordedCommand2d::DestroyBody { body_id: victim });
            }
            if tick % 25 == 0 {
                cmds.push(RecordedCommand2d::ApplyForce {
                    body_id: runner,
                    force: d2::Vec2::new(if tick % 50 == 0 { 12.0 } else { -12.0 }, 2.0),
                });
                cmds.push(RecordedCommand2d::ApplyTorque {
                    body_id: runner,
                    torque: 1.5,
                });
            }
            if tick == 80 {
                cmds.push(RecordedCommand2d::SetJointBreakLimits {
                    joint_id: initial_joint,
                    force: Some(120.0),
                    torque: None,
                });
            }
            if tick == 130 {
                cmds.push(RecordedCommand2d::ApplyImpulseAtPoint {
                    body_id: anchor,
                    impulse: d2::Vec2::new(-35.0, 20.0),
                    point: d2::Vec2::new(-1.8, 1.2),
                });
            }
            if tick == 310 {
                cmds.push(RecordedCommand2d::SetTransform {
                    body_id: runner,
                    transform: d2::Transform2 {
                        p: d2::Vec2::new(3.0, 2.2),
                        q: d2::Rot2::from_radians(0.25),
                    },
                });
                cmds.push(RecordedCommand2d::SetVelocity {
                    body_id: runner,
                    linear: d2::Vec2::new(-1.5, 0.5),
                    angular: 0.75,
                });
            }
            if tick == 450 {
                cmds.push(RecordedCommand2d::ApplyAngularImpulse {
                    body_id: anchor,
                    impulse: 2.5,
                });
            }
            if tick == 600 && spawned.len() >= 2 {
                let a = spawned[0];
                let b = spawned[1];
                cmds.push(RecordedCommand2d::CreateJoint {
                    desc: d2::JointDesc2d::distance(a, b, d2::Vec2::ZERO, d2::Vec2::ZERO, 1.2)
                        .with_break_force(150.0),
                });
            }
            if tick % 111 == 0 {
                cmds.push(RecordedCommand2d::Custom {
                    tag: 0xC0DE,
                    payload: tick.to_le_bytes().to_vec(),
                });
            }

            let created_before = world.body_count();
            recorder
                .step_and_record_with_custom(&mut world, &cmds, None, |w, tag, payload| {
                    assert_eq!(tag, 0xC0DE);
                    assert_eq!(payload.len(), 8);
                    custom_count += 1;
                    w.apply_impulse(runner, d2::Vec2::new(0.25, 0.5))
                })
                .unwrap();

            // Track newly created bodies deterministically for later DestroyBody/CreateJoint.
            if world.body_count() > created_before {
                let mut newest: Option<d2::BodyId> = None;
                world.visit_bodies(|id, _| {
                    if id != _ground
                        && id != anchor
                        && id != runner
                        && !spawned.contains(&id)
                        && id.index >= 4
                    {
                        newest = Some(id);
                    }
                });
                if let Some(id) = newest {
                    spawned.push(id);
                }
            }
            expected_digests.push(world.state_digest(DigestMode::ExactInternal).unwrap());
        }

        assert_eq!(recorder.frame_count(), 1000);
        assert!(custom_count >= 9);

        let raw_bytes = recorder.to_bytes().unwrap();
        let mut comp_bytes = Vec::new();
        recorder
            .encode_with_options(RecordingEncodeOptions { compress: true }, &mut comp_bytes)
            .unwrap();
        let chunked_bytes = recorder
            .to_chunked_bytes(StreamChunkConfig {
                frames_per_chunk: 50,
                max_chunk_bytes: 2 << 20,
                compress: true,
            })
            .unwrap();

        assert!(
            comp_bytes.len() < raw_bytes.len(),
            "expected compressed v1 ({}) < uncompressed v1 ({})",
            comp_bytes.len(),
            raw_bytes.len()
        );

        let rep_raw = WorldReplayer2d::from_bytes(&raw_bytes).unwrap();
        assert_eq!(rep_raw.header().schema_major, RECORDING_SCHEMA_MAJOR);
        assert_eq!(rep_raw.header().schema_minor, RECORDING_SCHEMA_MINOR);
        assert_eq!(
            rep_raw.header().flags,
            RECORDING_FLAG_HAS_COMMANDS | RECORDING_FLAG_HAS_PROFILES
        );
        let rep_comp = WorldReplayer2d::from_bytes(&comp_bytes).unwrap();
        assert_eq!(rep_comp.header().schema_major, RECORDING_SCHEMA_MAJOR);
        assert_eq!(rep_comp.header().schema_minor, RECORDING_SCHEMA_MINOR);
        assert_eq!(
            rep_comp.header().flags,
            RECORDING_FLAG_COMPRESSED | RECORDING_FLAG_HAS_COMMANDS | RECORDING_FLAG_HAS_PROFILES
        );
        let rep_chunked = WorldReplayer2d::from_bytes(&chunked_bytes).unwrap();
        assert_eq!(rep_chunked.header().schema_major, RECORDING_SCHEMA_MAJOR);
        assert_eq!(rep_chunked.header().schema_minor, RECORDING_SCHEMA_MINOR);

        // Confirm keyframes are truly sparse (only every 100th frame: 10 keyframes total).
        let kf_count = (0..1000)
            .filter(|&i| rep_raw.frame(i).unwrap().world_state.is_some())
            .count();
        assert_eq!(kf_count, 10);

        // Confirm embedded RecordingStepProfile telemetry roundtrips cleanly.
        let prof_500 = rep_comp
            .frame(500)
            .unwrap()
            .profile
            .expect("expected embedded profile on tick 500");
        assert!(prof_500.body_count >= 4);
        assert!(prof_500.total_us > 0);

        // Random + boundary seeks across [0, 999] on uncompressed, compressed, and chunked replayers.
        let seek_targets = [
            0usize, 1, 17, 57, 99, 100, 101, 130, 189, 250, 310, 333, 450, 499, 500, 600, 666, 777,
            888, 950, 999, 42, 512,
        ];
        let mut probe = d2::World2d::new();
        for (rep_idx, replayer) in [&rep_raw, &rep_comp, &rep_chunked].iter().enumerate() {
            for &idx in &seek_targets {
                let tick = replayer
                    .restore_frame_with_custom_handler(idx, &mut probe, |w, tag, _payload| {
                        assert_eq!(tag, 0xC0DE);
                        w.apply_impulse(runner, d2::Vec2::new(0.25, 0.5))
                    })
                    .unwrap();
                assert_eq!(tick, idx as u64, "replayer {rep_idx} tick mismatch");
                let actual = probe.state_digest(DigestMode::ExactInternal).unwrap();
                assert_eq!(
                    actual, expected_digests[idx],
                    "0-bit ExactInternal parity mismatch at frame {idx} (replayer {rep_idx})"
                );
            }
        }
    }

    #[test]
    fn sparse_2d_diff_compression_streaming_and_chaos_atomicity() {
        let dt = 1.0 / 60.0;
        let (mut wa, _, _, runner_a, _) = build_2d_arena();
        let (mut wb, _, _, runner_b, _) = build_2d_arena();

        let mut rec_a = WorldRecorder2d::try_new(dt, "sparse-v1-a")
            .unwrap()
            .with_keyframe_interval(20)
            .with_compression(true);
        let mut rec_b = WorldRecorder2d::try_new(dt, "sparse-v1-b")
            .unwrap()
            .with_keyframe_interval(20)
            .with_compression(true);

        rec_a.record_frame(&wa, None).unwrap();
        rec_b.record_frame(&wb, None).unwrap();

        for tick in 1..=15u64 {
            let cmd_a = if tick == 9 {
                vec![RecordedCommand2d::SetVelocity {
                    body_id: runner_a,
                    linear: d2::Vec2::new(1.0_f32, 0.0),
                    angular: 0.0,
                }]
            } else {
                vec![RecordedCommand2d::ApplyImpulse {
                    body_id: runner_a,
                    impulse: d2::Vec2::new(0.5, 0.0),
                }]
            };
            let cmd_b = if tick == 9 {
                vec![RecordedCommand2d::SetVelocity {
                    body_id: runner_b,
                    linear: d2::Vec2::new(f32::from_bits(1.0_f32.to_bits() + 1), 0.0),
                    angular: 0.0,
                }]
            } else {
                cmd_a.clone()
            };
            rec_a.step_and_record(&mut wa, &cmd_a, None).unwrap();
            rec_b
                .step_and_record(&mut wb, &cmd_b, (tick == 9).then_some("perturbed"))
                .unwrap();
        }

        let bytes_a = rec_a.to_bytes().unwrap();
        let bytes_b = rec_b.to_bytes().unwrap();

        // Dual-peer diff works directly on compressed sparse v1 command streams!
        let report = diff_recordings_2d(&bytes_a, &bytes_b)
            .unwrap()
            .expect("expected sparse v1 diff report");
        assert_eq!(report.diff_error, None);
        assert!(report.state_diff.is_some());
        assert_eq!(report.note_b.as_deref(), Some("perturbed"));
        assert!(matches!(
            report.divergence,
            baryx::recording::RecordingDivergence::DigestMismatch {
                frame_index: 9,
                tick: 9,
                ..
            }
        ));

        // Chaos & atomicity: hostile inputs must fail cleanly and leave target world 0-bit unchanged.
        let mut target = wa.clone();
        let before_digest = target.state_digest(DigestMode::ExactInternal).unwrap();

        // Bad magic
        let mut bad_magic = bytes_a.clone();
        bad_magic[0] ^= 0xFF;
        assert_eq!(
            WorldReplayer2d::from_bytes(&bad_magic).unwrap_err(),
            PhysicsError::BinaryMalformed
        );

        // Unsupported schema versions (including retired major version 2)
        for bad_major in [2u16, 99u16] {
            let mut bad_ver = bytes_a.clone();
            bad_ver[8..10].copy_from_slice(&bad_major.to_le_bytes());
            assert_eq!(
                WorldReplayer2d::from_bytes(&bad_ver).unwrap_err(),
                PhysicsError::BinarySchema
            );
            assert_eq!(
                decode_recording_owned(&bad_ver, RecordingLimits::default()),
                Err(PhysicsError::BinarySchema)
            );
        }

        // Unknown header flags
        let mut bad_flags = bytes_a.clone();
        bad_flags[13..17].copy_from_slice(&(1u32 << 31).to_le_bytes());
        assert_eq!(
            WorldReplayer2d::from_bytes(&bad_flags).unwrap_err(),
            PhysicsError::BinarySchema
        );

        // Trailing garbage byte
        let mut trailing = bytes_a.clone();
        trailing.push(0x42);
        assert_eq!(
            WorldReplayer2d::from_bytes(&trailing).unwrap_err(),
            PhysicsError::BinaryMalformed
        );

        // Missing keyframe: archive with zero keyframes fails atomically on restore_frame
        let no_kf_archive = RecordingArchive {
            world_kind: baryx::foundation::binary::WorldKind::World2d,
            fixed_dt: dt,
            label: "no-kf".to_string(),
            frames: vec![baryx::recording::RecordingFrame::new(0, [0x11; 32])],
        };
        let mut no_kf_bytes = Vec::new();
        encode_recording(&no_kf_archive, &mut no_kf_bytes).unwrap();
        let rep_no_kf = WorldReplayer2d::from_bytes(&no_kf_bytes).unwrap();
        assert_eq!(
            rep_no_kf.restore_frame(0, &mut target),
            Err(PhysicsError::BinaryMalformed)
        );
        assert_eq!(
            target.state_digest(DigestMode::ExactInternal).unwrap(),
            before_digest
        );

        // Compressor bomb rejection
        let mut compressed = Vec::new();
        compress_block(&vec![0x33u8; 4096], &mut compressed).unwrap();
        let mut out = vec![9, 9];
        assert_eq!(
            decompress_block(&compressed, 512, &mut out),
            Err(PhysicsError::CapacityExceeded)
        );
        assert_eq!(out, vec![9, 9]);
        let _ = decode_recording_owned(&bytes_a, RecordingLimits::default()).unwrap();
    }
}

#[cfg(feature = "3d")]
mod command_stream_recording_3d_tests {
    #[cfg(feature = "std")]
    use super::*;
    use baryx::core::rollback::DigestMode;
    use baryx::d3::prelude as d3;
    use baryx::recording::{
        RECORDING_SCHEMA_MAJOR, RECORDING_SCHEMA_MINOR, RecordedCommand3d, RecordingEncodeOptions,
        WorldRecorder3d, WorldReplayer3d,
    };
    use std::sync::atomic::{AtomicU64, Ordering};

    static CLOCK_3D: AtomicU64 = AtomicU64::new(2_000_000);
    fn test_clock_3d() -> u64 {
        CLOCK_3D.fetch_add(20_000, Ordering::Relaxed)
    }

    fn build_3d_arena() -> (d3::World3d, d3::BodyId, d3::BodyId, d3::BodyId) {
        let mut world = d3::World3d::new();
        world.set_profile_clock(Some(test_clock_3d));

        let ground = world
            .create_body(d3::BodyDesc3d::static_at(d3::Vec3::new(0.0, -0.5, 0.0)))
            .unwrap();
        world
            .attach_shape(
                ground,
                d3::ShapeDesc3d::new(d3::Shape3d::Box(
                    d3::Box3d::try_new(d3::Vec3::new(20.0, 0.5, 20.0)).unwrap(),
                )),
            )
            .unwrap();

        let anchor = world
            .create_body(d3::BodyDesc3d::dynamic_at(d3::Vec3::new(-2.0, 1.0, 0.0)))
            .unwrap();
        world
            .attach_shape(
                anchor,
                d3::ShapeDesc3d::new(d3::Shape3d::Box(
                    d3::Box3d::try_new(d3::Vec3::splat(0.45)).unwrap(),
                )),
            )
            .unwrap();

        let linked = world
            .create_body(d3::BodyDesc3d::dynamic_at(d3::Vec3::new(-0.8, 1.0, 0.0)))
            .unwrap();
        world
            .attach_shape(
                linked,
                d3::ShapeDesc3d::new(d3::Shape3d::Sphere(d3::Sphere3d::try_new(0.4).unwrap())),
            )
            .unwrap();

        let mut j = d3::JointDesc3d::new(
            anchor,
            linked,
            d3::JointFrame3d {
                local_anchor_a: d3::Vec3::new(0.6, 0.0, 0.0),
                local_anchor_b: d3::Vec3::new(-0.6, 0.0, 0.0),
                local_rot_a: d3::Quat::IDENTITY,
                local_rot_b: d3::Quat::IDENTITY,
            },
            d3::JointKind3d::Spherical,
        );
        j.break_force = Some(200.0);
        world.create_joint(j).unwrap();

        let runner = world
            .create_body(d3::BodyDesc3d::dynamic_at(d3::Vec3::new(2.0, 0.6, 0.0)))
            .unwrap();
        world
            .attach_shape(
                runner,
                d3::ShapeDesc3d::new(d3::Shape3d::Capsule(
                    d3::Capsule3d::try_vertical(0.3, 0.25).unwrap(),
                )),
            )
            .unwrap();

        (world, ground, anchor, runner)
    }

    #[test]
    fn sparse_1000_frame_3d_command_stream_random_seek_0_bit_parity_and_streaming() {
        let dt = 1.0 / 60.0;
        let (mut world, ground, anchor, runner) = build_3d_arena();
        let mut recorder = WorldRecorder3d::try_new(dt, "v1-3d-1000")
            .unwrap()
            .with_keyframe_interval(100)
            .with_profile_capture(true);

        recorder.record_frame(&world, Some("t0")).unwrap();

        let mut expected_digests = Vec::with_capacity(1000);
        expected_digests.push(world.state_digest(DigestMode::ExactInternal).unwrap());

        let mut spawned: Vec<d3::BodyId> = Vec::new();
        for tick in 1..1000u64 {
            let mut cmds = Vec::new();
            if tick % 50 == 10 {
                let x = -3.0 + ((tick % 7) as f32) * 0.9;
                cmds.push(RecordedCommand3d::CreateBody {
                    desc: d3::BodyDesc3d::dynamic_at(d3::Vec3::new(x, 3.0, 0.5)),
                    shapes: vec![d3::ShapeDesc3d::new(d3::Shape3d::Box(
                        d3::Box3d::try_new(d3::Vec3::splat(0.35)).unwrap(),
                    ))],
                });
            }
            if tick % 100 == 70 && !spawned.is_empty() {
                let victim = spawned.remove(0);
                cmds.push(RecordedCommand3d::DestroyBody { body_id: victim });
            }
            if tick % 20 == 0 {
                cmds.push(RecordedCommand3d::ApplyForce {
                    body_id: runner,
                    force: d3::Vec3::new(if tick % 40 == 0 { 15.0 } else { -15.0 }, 0.0, 4.0),
                });
                cmds.push(RecordedCommand3d::ApplyTorque {
                    body_id: runner,
                    torque: d3::Vec3::new(0.0, 2.0, 0.0),
                });
            }
            if tick == 140 {
                cmds.push(RecordedCommand3d::ApplyImpulseAtPoint {
                    body_id: anchor,
                    impulse: d3::Vec3::new(-45.0, 20.0, 5.0),
                    point: d3::Vec3::new(-1.8, 1.2, 0.1),
                });
            }
            if tick == 320 {
                cmds.push(RecordedCommand3d::SetTransform {
                    body_id: runner,
                    position: d3::Vec3::new(2.5, 2.0, -1.0),
                    rotation: d3::Quat::from_axis_angle(d3::Vec3::Y, 0.5),
                });
                cmds.push(RecordedCommand3d::SetVelocity {
                    body_id: runner,
                    linear: d3::Vec3::new(-1.0, 0.25, 0.5),
                    angular: d3::Vec3::new(0.2, -0.3, 0.1),
                });
            }
            if tick == 520 {
                cmds.push(RecordedCommand3d::ApplyAngularImpulse {
                    body_id: anchor,
                    impulse: d3::Vec3::new(0.5, 1.2, -0.4),
                });
            }
            if tick == 640 && spawned.len() >= 2 {
                let mut jd = d3::JointDesc3d::new(
                    spawned[0],
                    spawned[1],
                    d3::JointFrame3d::default(),
                    d3::JointKind3d::Distance(0.5, 1.5),
                );
                jd.break_force = Some(250.0);
                cmds.push(RecordedCommand3d::CreateJoint { desc: jd });
            }
            if tick % 125 == 0 {
                cmds.push(RecordedCommand3d::Custom {
                    tag: 0x3D01,
                    payload: tick.to_le_bytes().to_vec(),
                });
            }

            let created_before = world.body_count();
            recorder
                .step_and_record_with_custom(&mut world, &cmds, None, |w, tag, _| {
                    assert_eq!(tag, 0x3D01);
                    w.apply_impulse(runner, d3::Vec3::new(0.0, 1.0, 0.0))
                })
                .unwrap();

            if world.body_count() > created_before {
                let mut newest: Option<d3::BodyId> = None;
                world.visit_bodies(|id, _| {
                    if id != ground
                        && id != anchor
                        && id != runner
                        && !spawned.contains(&id)
                        && id.index >= 4
                    {
                        newest = Some(id);
                    }
                });
                if let Some(id) = newest {
                    spawned.push(id);
                }
            }
            expected_digests.push(world.state_digest(DigestMode::ExactInternal).unwrap());
        }

        assert_eq!(recorder.frame_count(), 1000);
        let raw_bytes = recorder.to_bytes().unwrap();
        let mut comp_bytes = Vec::new();
        recorder
            .encode_with_options(RecordingEncodeOptions { compress: true }, &mut comp_bytes)
            .unwrap();
        assert!(comp_bytes.len() < raw_bytes.len());

        let rep_comp = WorldReplayer3d::from_bytes(&comp_bytes).unwrap();
        assert_eq!(rep_comp.header().schema_major, RECORDING_SCHEMA_MAJOR);
        assert_eq!(rep_comp.header().schema_minor, RECORDING_SCHEMA_MINOR);
        let kf_count = (0..1000)
            .filter(|&i| rep_comp.frame(i).unwrap().world_state.is_some())
            .count();
        assert_eq!(kf_count, 10);

        let prof = rep_comp.frame(750).unwrap().profile.unwrap();
        assert!(prof.body_count >= 4);
        assert!(prof.total_us > 0);

        let seek_targets = [
            0usize, 1, 33, 99, 100, 101, 140, 222, 320, 499, 500, 520, 640, 750, 899, 999, 77,
        ];
        let mut probe = d3::World3d::new();
        for &idx in &seek_targets {
            let tick = rep_comp
                .restore_frame_with_custom_handler(idx, &mut probe, |w, tag, _| {
                    assert_eq!(tag, 0x3D01);
                    w.apply_impulse(runner, d3::Vec3::new(0.0, 1.0, 0.0))
                })
                .unwrap();
            assert_eq!(tick, idx as u64);
            assert_eq!(
                probe.state_digest(DigestMode::ExactInternal).unwrap(),
                expected_digests[idx],
                "3D 0-bit parity mismatch at frame {idx}"
            );
        }
    }

    #[cfg(feature = "std")]
    #[test]
    fn streaming_chunked_3d_roundtrip_and_corrupted_chunk_rejection() {
        use baryx::recording::{
            StreamChunkConfig, StreamingRecordingReader, StreamingWorldRecorder3d,
            decode_recording_owned,
        };
        use std::io::Cursor;
        let dt = 1.0 / 60.0;
        let (mut w, _, _, runner) = build_3d_arena();
        let mut stream_buf = Vec::new();
        let mut writer = StreamingWorldRecorder3d::try_new(
            &mut stream_buf,
            dt,
            "stream-3d",
            StreamChunkConfig {
                frames_per_chunk: 5,
                max_chunk_bytes: 1 << 20,
                compress: true,
            },
        )
        .unwrap()
        .with_keyframe_interval(10)
        .with_profile_capture(true);

        writer.record_frame(&w, &[], Some("start")).unwrap();
        let mut digests = vec![w.state_digest(DigestMode::ExactInternal).unwrap()];
        for tick in 1..25u64 {
            let cmds = if tick % 4 == 0 {
                vec![RecordedCommand3d::ApplyImpulse {
                    body_id: runner,
                    impulse: d3::Vec3::new(0.5, 0.25, 0.0),
                }]
            } else {
                Vec::new()
            };
            writer.step_and_record(&mut w, &cmds, None).unwrap();
            digests.push(w.state_digest(DigestMode::ExactInternal).unwrap());
        }
        writer.finish().unwrap();

        // Stream read incrementally via std::io::Read
        let reader =
            StreamingRecordingReader::new(Cursor::new(&stream_buf), RecordingLimits::default())
                .unwrap();
        let decoded = reader.read_all().unwrap();
        assert_eq!(decoded.header.schema_major, RECORDING_SCHEMA_MAJOR);
        assert_eq!(decoded.header.schema_minor, RECORDING_SCHEMA_MINOR);
        assert_eq!(decoded.archive.frames.len(), 25);
        assert_eq!(decoded.archive.label, "stream-3d");

        // Retired schema major 2 must be rejected for BARYXSTR streams too.
        let mut bad_stream_ver = stream_buf.clone();
        bad_stream_ver[8..10].copy_from_slice(&2u16.to_le_bytes());
        assert_eq!(
            decode_recording_owned(&bad_stream_ver, RecordingLimits::default()),
            Err(PhysicsError::BinarySchema)
        );
        assert_eq!(
            WorldReplayer3d::from_bytes(&bad_stream_ver).unwrap_err(),
            PhysicsError::BinarySchema
        );

        let replayer = WorldReplayer3d::from_decoded(decoded, RecordingLimits::default()).unwrap();
        let mut probe = d3::World3d::new();
        for idx in [0usize, 7, 10, 19, 24] {
            assert_eq!(replayer.restore_frame(idx, &mut probe).unwrap(), idx as u64);
            assert_eq!(
                probe.state_digest(DigestMode::ExactInternal).unwrap(),
                digests[idx]
            );
        }

        // Corrupted byte inside a chunk must fail verification.
        let mut corrupted = stream_buf.clone();
        let mid = corrupted.len() / 2;
        corrupted[mid] ^= 0x10;
        assert!(decode_recording_owned(&corrupted, RecordingLimits::default()).is_err());

        // Truncating EOS footer must fail with BinaryMalformed.
        assert_eq!(
            decode_recording_owned(
                &stream_buf[..stream_buf.len() - 10],
                RecordingLimits::default()
            ),
            Err(PhysicsError::BinaryMalformed)
        );

        // Trailing garbage after EOS footer must fail.
        let mut with_trailer = stream_buf.clone();
        with_trailer.push(0x99);
        assert_eq!(
            decode_recording_owned(&with_trailer, RecordingLimits::default()),
            Err(PhysicsError::BinaryMalformed)
        );
    }
}

// ============================================================================
// Wave 4 Audit Regression Tests: Tick-Gap DoS, Scaled/OffsetCOM Command Parity,
// and Atomic apply_commands / step_and_record Rollback
// ============================================================================

#[cfg(feature = "2d")]
mod audit_regression_2d_tests {
    use super::*;
    use baryx::core::rollback::DigestMode;
    use baryx::d2::prelude as d2;
    use baryx::recording::{
        RecordedCommand2d, RecordingFrame, WorldRecorder2d, WorldReplayer2d, apply_commands_2d,
    };
    use std::sync::Arc;

    #[test]
    fn huge_tick_gap_u64_max_is_rejected_without_looping_2d() {
        let dt = 1.0 / 60.0;
        let mut w = d2::World2d::new();
        let mut kf_blob = Vec::new();
        w.encode_binary_state(&mut kf_blob).unwrap();
        let d0 = w.state_digest(DigestMode::ExactInternal).unwrap();

        let archive = RecordingArchive {
            world_kind: baryx::foundation::binary::WorldKind::World2d,
            fixed_dt: dt,
            label: "gap-2d".to_string(),
            frames: vec![
                RecordingFrame {
                    tick: 0,
                    digest: d0,
                    world_state: Some(kf_blob),
                    note: None,
                    commands: None,
                    profile: None,
                },
                RecordingFrame::new(u64::MAX, [0x77; 32]),
            ],
        };
        let mut bytes = Vec::new();
        encode_recording(&archive, &mut bytes).unwrap();
        let replayer = WorldReplayer2d::from_bytes(&bytes).unwrap();
        let before = w.state_digest(DigestMode::ExactInternal).unwrap();
        assert_eq!(
            replayer.restore_frame(1, &mut w),
            Err(PhysicsError::BinaryLimitExceeded {
                kind: baryx::foundation::BinaryLimitKind::Frames,
                limit: RecordingLimits::default().max_frames,
                requested: usize::MAX
            })
        );
        assert_eq!(w.state_digest(DigestMode::ExactInternal).unwrap(), before);
    }

    #[test]
    fn scaled_shape_2d_command_stream_replay_preserves_0_bit_parity() {
        let dt = 1.0 / 60.0;
        let mut world = d2::World2d::new();
        let ground = world
            .create_body(d2::BodyDesc2d::static_at(d2::Vec2::new(0.0, -0.5)))
            .unwrap();
        world
            .attach_shape(
                ground,
                d2::ShapeDesc2d::new(d2::Shape2d::Box(
                    d2::Box2d::try_new(d2::Vec2::new(15.0, 0.5)).unwrap(),
                )),
            )
            .unwrap();

        let mut rec = WorldRecorder2d::try_new(dt, "scaled-2d")
            .unwrap()
            .with_keyframe_interval(100);
        rec.record_frame(&world, Some("kf0")).unwrap();

        let pentagon = d2::ConvexPolygon2d::try_from_points(
            &[
                d2::Vec2::new(-0.5, -0.4),
                d2::Vec2::new(0.5, -0.35),
                d2::Vec2::new(0.6, 0.25),
                d2::Vec2::new(0.0, 0.55),
                d2::Vec2::new(-0.55, 0.2),
            ],
            0.0,
        )
        .unwrap();
        let scaled_poly = d2::Shape2d::Scaled(Arc::new(
            d2::ScaledShape2d::try_new(d2::Shape2d::Polygon(pentagon), d2::Vec2::new(-1.3, 1.15))
                .unwrap(),
        ));
        let scaled_box = d2::Shape2d::Scaled(Arc::new(
            d2::ScaledShape2d::try_new(
                d2::Shape2d::Box(d2::Box2d::try_new(d2::Vec2::new(0.3, 0.2)).unwrap()),
                d2::Vec2::new(1.5, 2.0),
            )
            .unwrap(),
        ));

        let mut digests = vec![world.state_digest(DigestMode::ExactInternal).unwrap()];
        for tick in 1..=20u64 {
            let cmds = match tick {
                2 => vec![RecordedCommand2d::CreateBody {
                    desc: d2::BodyDesc2d::dynamic_at(d2::Vec2::new(-0.5, 1.8)),
                    shapes: vec![d2::ShapeDesc2d::new(scaled_poly.clone())],
                }],
                5 => vec![RecordedCommand2d::CreateBody {
                    desc: d2::BodyDesc2d::dynamic_at(d2::Vec2::new(0.8, 2.0)),
                    shapes: vec![d2::ShapeDesc2d::new(scaled_box.clone())],
                }],
                _ => vec![],
            };
            rec.step_and_record(&mut world, &cmds, None).unwrap();
            digests.push(world.state_digest(DigestMode::ExactInternal).unwrap());
        }

        let bytes = rec.to_bytes().unwrap();
        let rep = WorldReplayer2d::from_bytes(&bytes).unwrap();
        assert!(rep.frame(20).unwrap().world_state.is_none());

        let mut probe = d2::World2d::new();
        assert_eq!(rep.restore_frame(20, &mut probe).unwrap(), 20);
        assert_eq!(
            probe.state_digest(DigestMode::ExactInternal).unwrap(),
            digests[20]
        );
        // Verify Shape2d::Scaled survived command encode/decode intact.
        let mut scaled_count = 0usize;
        probe.visit_shapes(|_, _, desc| {
            if matches!(desc.shape, d2::Shape2d::Scaled(_)) {
                scaled_count += 1;
            }
        });
        assert_eq!(scaled_count, 2);
    }

    #[test]
    fn apply_commands_and_step_and_record_2d_are_atomic_on_error() {
        let dt = 1.0 / 60.0;
        let mut world = d2::World2d::new();
        let b0 = world
            .create_body(d2::BodyDesc2d::dynamic_at(d2::Vec2::new(0.0, 2.0)))
            .unwrap();
        world
            .attach_shape(
                b0,
                d2::ShapeDesc2d::new(d2::Shape2d::Circle(d2::Circle2d::try_new(0.5).unwrap())),
            )
            .unwrap();
        let snap_digest = world.state_digest(DigestMode::ExactInternal).unwrap();

        // 1. apply_commands_2d rolls back partial CreateBody + second failing command.
        let bad_cmds = vec![
            RecordedCommand2d::CreateBody {
                desc: d2::BodyDesc2d::dynamic_at(d2::Vec2::new(5.0, 5.0)),
                shapes: vec![d2::ShapeDesc2d::new(d2::Shape2d::Circle(
                    d2::Circle2d::try_new(0.3).unwrap(),
                ))],
            },
            RecordedCommand2d::DestroyBody {
                body_id: d2::BodyId::from_raw(999, 1),
            },
        ];
        assert_eq!(
            apply_commands_2d(&mut world, &bad_cmds),
            Err(PhysicsError::InvalidHandle)
        );
        assert_eq!(world.body_count(), 1);
        assert_eq!(
            world.state_digest(DigestMode::ExactInternal).unwrap(),
            snap_digest
        );

        // 2. WorldRecorder2d::step_and_record rolls back on oversized note / invalid command.
        let mut rec = WorldRecorder2d::try_new(dt, "atomic-2d").unwrap();
        let huge_note = "x".repeat(2048);
        assert_eq!(
            rec.step_and_record(&mut world, &[], Some(&huge_note)),
            Err(PhysicsError::InvalidParameter)
        );
        assert_eq!(world.step_index(), 0);
        assert_eq!(rec.frame_count(), 0);
        assert_eq!(
            world.state_digest(DigestMode::ExactInternal).unwrap(),
            snap_digest
        );

        assert_eq!(
            rec.step_and_record(&mut world, &bad_cmds, None),
            Err(PhysicsError::InvalidHandle)
        );
        assert_eq!(world.step_index(), 0);
        assert_eq!(rec.frame_count(), 0);
        assert_eq!(
            world.state_digest(DigestMode::ExactInternal).unwrap(),
            snap_digest
        );

        // 3. StreamingWorldRecorder2d::step_and_record rolls back when sink write fails!
        #[cfg(feature = "std")]
        {
            use baryx::recording::{StreamChunkConfig, StreamingWorldRecorder2d};
            struct FailingWriter {
                allow_writes: usize,
            }
            impl std::io::Write for FailingWriter {
                fn write(&mut self, buf: &[u8]) -> std::io::Result<usize> {
                    if self.allow_writes == 0 {
                        return Err(std::io::Error::new(
                            std::io::ErrorKind::BrokenPipe,
                            "disk full",
                        ));
                    }
                    self.allow_writes -= 1;
                    Ok(buf.len())
                }
                fn flush(&mut self) -> std::io::Result<()> {
                    Ok(())
                }
            }
            // Allow header write (1 write), then fail on first flushed chunk.
            let mut sw = StreamingWorldRecorder2d::try_new(
                FailingWriter { allow_writes: 1 },
                dt,
                "atomic-stream-2d",
                StreamChunkConfig {
                    frames_per_chunk: 1,
                    max_chunk_bytes: 1 << 16,
                    compress: false,
                },
            )
            .unwrap();
            assert!(sw.step_and_record(&mut world, &[], None).is_err());
            assert_eq!(world.step_index(), 0);
            assert_eq!(
                world.state_digest(DigestMode::ExactInternal).unwrap(),
                snap_digest
            );
        }
    }
}

#[cfg(feature = "3d")]
mod audit_regression_3d_tests {
    use super::*;
    use baryx::core::rollback::DigestMode;
    use baryx::d3::prelude as d3;
    use baryx::recording::{
        RecordedCommand3d, RecordingFrame, WorldRecorder3d, WorldReplayer3d, apply_commands_3d,
    };
    use std::sync::Arc;

    #[test]
    fn huge_tick_gap_u64_max_is_rejected_without_looping_3d() {
        let dt = 1.0 / 60.0;
        let mut w = d3::World3d::new();
        let mut kf_blob = Vec::new();
        w.encode_binary_state(&mut kf_blob).unwrap();
        let d0 = w.state_digest(DigestMode::ExactInternal).unwrap();

        let archive = RecordingArchive {
            world_kind: baryx::foundation::binary::WorldKind::World3d,
            fixed_dt: dt,
            label: "gap-3d".to_string(),
            frames: vec![
                RecordingFrame {
                    tick: 0,
                    digest: d0,
                    world_state: Some(kf_blob),
                    note: None,
                    commands: None,
                    profile: None,
                },
                RecordingFrame::new(u64::MAX, [0x88; 32]),
            ],
        };
        let mut bytes = Vec::new();
        encode_recording(&archive, &mut bytes).unwrap();
        let replayer = WorldReplayer3d::from_bytes(&bytes).unwrap();
        let before = w.state_digest(DigestMode::ExactInternal).unwrap();
        assert_eq!(
            replayer.restore_frame(1, &mut w),
            Err(PhysicsError::BinaryLimitExceeded {
                kind: baryx::foundation::BinaryLimitKind::Frames,
                limit: RecordingLimits::default().max_frames,
                requested: usize::MAX
            })
        );
        assert_eq!(w.state_digest(DigestMode::ExactInternal).unwrap(), before);
    }

    #[test]
    fn scaled_and_offset_com_shapes_3d_command_replay_0_bit_parity() {
        let dt = 1.0 / 60.0;
        let mut world = d3::World3d::new();
        let ground = world
            .create_body(d3::BodyDesc3d::static_at(d3::Vec3::new(0.0, -0.5, 0.0)))
            .unwrap();
        world
            .attach_shape(
                ground,
                d3::ShapeDesc3d::new(d3::Shape3d::Box(
                    d3::Box3d::try_new(d3::Vec3::new(15.0, 0.5, 15.0)).unwrap(),
                )),
            )
            .unwrap();

        let mut rec = WorldRecorder3d::try_new(dt, "scaled-com-3d")
            .unwrap()
            .with_keyframe_interval(100);
        rec.record_frame(&world, Some("kf0")).unwrap();

        let hull = Arc::new(
            d3::ConvexHull3d::try_from_points(
                &[
                    d3::Vec3::new(-0.4, -0.3, -0.3),
                    d3::Vec3::new(0.5, -0.3, -0.2),
                    d3::Vec3::new(0.1, -0.3, 0.5),
                    d3::Vec3::new(0.0, 0.6, 0.0),
                ],
                0.0,
            )
            .unwrap(),
        );
        let scaled_hull = d3::Shape3d::Scaled(Arc::new(
            d3::ScaledShape3d::try_new(
                d3::Shape3d::ConvexHull(hull),
                d3::Vec3::new(-1.1, 1.25, 0.9),
            )
            .unwrap(),
        ));
        let offset_com_box = d3::Shape3d::OffsetCenterOfMass(Arc::new(
            d3::OffsetCenterOfMassShape3d::try_new(
                Arc::new(d3::Shape3d::Scaled(Arc::new(
                    d3::ScaledShape3d::try_new(
                        d3::Shape3d::Box(d3::Box3d::try_new(d3::Vec3::splat(0.3)).unwrap()),
                        d3::Vec3::new(1.5, 1.0, 2.0),
                    )
                    .unwrap(),
                ))),
                d3::Vec3::new(0.0, -0.25, 0.1),
            )
            .unwrap(),
        ));

        let mut digests = vec![world.state_digest(DigestMode::ExactInternal).unwrap()];
        for tick in 1..=20u64 {
            let cmds = match tick {
                2 => vec![RecordedCommand3d::CreateBody {
                    desc: d3::BodyDesc3d::dynamic_at(d3::Vec3::new(-1.0, 2.0, 0.0)),
                    shapes: vec![d3::ShapeDesc3d::new(scaled_hull.clone())],
                }],
                5 => vec![RecordedCommand3d::CreateBody {
                    desc: d3::BodyDesc3d::dynamic_at(d3::Vec3::new(1.0, 2.2, 0.0)),
                    shapes: vec![d3::ShapeDesc3d::new(offset_com_box.clone())],
                }],
                _ => vec![],
            };
            rec.step_and_record(&mut world, &cmds, None).unwrap();
            digests.push(world.state_digest(DigestMode::ExactInternal).unwrap());
        }

        let bytes = rec.to_bytes().unwrap();
        let rep = WorldReplayer3d::from_bytes(&bytes).unwrap();
        assert!(rep.frame(20).unwrap().world_state.is_none());

        let mut probe = d3::World3d::new();
        assert_eq!(rep.restore_frame(20, &mut probe).unwrap(), 20);
        assert_eq!(
            probe.state_digest(DigestMode::ExactInternal).unwrap(),
            digests[20]
        );

        let mut has_scaled = false;
        let mut has_offset_com = false;
        probe.visit_shapes(|_, _, desc| match &desc.shape {
            d3::Shape3d::Scaled(_) => has_scaled = true,
            d3::Shape3d::OffsetCenterOfMass(oc) => {
                has_offset_com = matches!(oc.inner().as_ref(), d3::Shape3d::Scaled(_));
            }
            _ => {}
        });
        assert!(has_scaled, "Shape3d::Scaled must survive replay");
        assert!(
            has_offset_com,
            "Shape3d::OffsetCenterOfMass(Scaled) must survive replay"
        );
    }

    #[test]
    fn apply_commands_and_step_and_record_3d_are_atomic_on_error() {
        let dt = 1.0 / 60.0;
        let mut world = d3::World3d::new();
        let b0 = world
            .create_body(d3::BodyDesc3d::dynamic_at(d3::Vec3::new(0.0, 2.0, 0.0)))
            .unwrap();
        world
            .attach_shape(
                b0,
                d3::ShapeDesc3d::new(d3::Shape3d::Sphere(d3::Sphere3d::try_new(0.5).unwrap())),
            )
            .unwrap();
        let snap_digest = world.state_digest(DigestMode::ExactInternal).unwrap();

        let bad_cmds = vec![
            RecordedCommand3d::CreateBody {
                desc: d3::BodyDesc3d::dynamic_at(d3::Vec3::new(5.0, 5.0, 0.0)),
                shapes: vec![d3::ShapeDesc3d::new(d3::Shape3d::Sphere(
                    d3::Sphere3d::try_new(0.3).unwrap(),
                ))],
            },
            RecordedCommand3d::DestroyBody {
                body_id: d3::BodyId::from_raw(999, 1),
            },
        ];
        assert_eq!(
            apply_commands_3d(&mut world, &bad_cmds),
            Err(PhysicsError::InvalidHandle)
        );
        assert_eq!(world.body_count(), 1);
        assert_eq!(
            world.state_digest(DigestMode::ExactInternal).unwrap(),
            snap_digest
        );

        let mut rec = WorldRecorder3d::try_new(dt, "atomic-3d").unwrap();
        let huge_note = "y".repeat(2048);
        assert_eq!(
            rec.step_and_record(&mut world, &[], Some(&huge_note)),
            Err(PhysicsError::InvalidParameter)
        );
        assert_eq!(world.step_index(), 0);
        assert_eq!(rec.frame_count(), 0);
        assert_eq!(
            world.state_digest(DigestMode::ExactInternal).unwrap(),
            snap_digest
        );

        assert_eq!(
            rec.step_and_record(&mut world, &bad_cmds, None),
            Err(PhysicsError::InvalidHandle)
        );
        assert_eq!(world.step_index(), 0);
        assert_eq!(rec.frame_count(), 0);
        assert_eq!(
            world.state_digest(DigestMode::ExactInternal).unwrap(),
            snap_digest
        );

        #[cfg(feature = "std")]
        {
            use baryx::recording::{StreamChunkConfig, StreamingWorldRecorder3d};
            struct FailingWriter {
                allow_writes: usize,
            }
            impl std::io::Write for FailingWriter {
                fn write(&mut self, buf: &[u8]) -> std::io::Result<usize> {
                    if self.allow_writes == 0 {
                        return Err(std::io::Error::new(
                            std::io::ErrorKind::BrokenPipe,
                            "disk full",
                        ));
                    }
                    self.allow_writes -= 1;
                    Ok(buf.len())
                }
                fn flush(&mut self) -> std::io::Result<()> {
                    Ok(())
                }
            }
            let mut sw = StreamingWorldRecorder3d::try_new(
                FailingWriter { allow_writes: 1 },
                dt,
                "atomic-stream-3d",
                StreamChunkConfig {
                    frames_per_chunk: 1,
                    max_chunk_bytes: 1 << 16,
                    compress: false,
                },
            )
            .unwrap();
            assert!(sw.step_and_record(&mut world, &[], None).is_err());
            assert_eq!(world.step_index(), 0);
            assert_eq!(
                world.state_digest(DigestMode::ExactInternal).unwrap(),
                snap_digest
            );
        }
    }
}

// ============================================================================
// Track I4B Integration Closure Tests:
// - ShapeDesc2d combine rules + RecordedCommand2d wire round-trip
// - Standalone MAX_COMMAND_BYTES_PER_FRAME upfront enforcement
// - Real custom_constraint_count in capture_step_profile_2d / capture_step_profile_3d
// - CustomConstraintRegistry2d recording, restore, stepper & diff
// - f64-world 2D & 3D offline/streaming recording, commands, seek & 1-ULP diff
// ============================================================================

#[cfg(any(feature = "2d", feature = "3d"))]
mod i4b_closure_tests {
    use super::*;
    use baryx::core::rollback::DigestMode;
    use baryx::foundation::BinaryLimitKind;
    use baryx::recording::MAX_COMMAND_BYTES_PER_FRAME;

    #[derive(Clone)]
    struct Counter([baryx::foundation::id::BodyId; 1]);
    impl baryx::core::extension::UserConstraint for Counter {
        fn bodies(&self) -> &[baryx::foundation::id::BodyId] {
            &self.0
        }
    }
    #[cfg(feature = "2d")]
    impl baryx::d2::UserConstraint2d for Counter {
        fn jacobian(&self, _: usize, _: baryx::d2::BodyId) -> (baryx::d2::Vec2, f32) {
            (baryx::d2::Vec2::X, 0.)
        }
        fn encode_deterministic(
            &self,
            _: &mut baryx::foundation::hash::CanonicalHasher,
        ) -> Result<(), PhysicsError> {
            Ok(())
        }
    }
    #[cfg(feature = "3d")]
    impl baryx::d3::UserConstraint3d for Counter {
        fn jacobian(&self, _: usize, _: baryx::d3::BodyId) -> (baryx::d3::Vec3, baryx::d3::Vec3) {
            (baryx::d3::Vec3::X, baryx::d3::Vec3::ZERO)
        }
        fn encode_deterministic(
            &self,
            _: &mut baryx::foundation::hash::CanonicalHasher,
        ) -> Result<(), PhysicsError> {
            Ok(())
        }
    }

    #[test]
    fn standalone_command_decoders_enforce_max_command_bytes_upfront() {
        let oversized = vec![0u8; MAX_COMMAND_BYTES_PER_FRAME + 1];
        let expected = PhysicsError::BinaryLimitExceeded {
            kind: BinaryLimitKind::CommandBytes,
            limit: MAX_COMMAND_BYTES_PER_FRAME,
            requested: MAX_COMMAND_BYTES_PER_FRAME + 1,
        };
        #[cfg(feature = "2d")]
        assert_eq!(
            baryx::recording::decode_commands_2d(&oversized).unwrap_err(),
            expected
        );
        #[cfg(feature = "3d")]
        assert_eq!(
            baryx::recording::decode_commands_3d(&oversized).unwrap_err(),
            expected
        );
        #[cfg(all(feature = "3d", feature = "f64-world"))]
        assert_eq!(
            baryx::recording::decode_commands_3d_f64(&oversized).unwrap_err(),
            expected
        );
    }

    #[cfg(feature = "2d")]
    #[test]
    fn shape_desc_2d_combine_rules_wire_and_custom_constraint_count_in_profile() {
        use baryx::core::CoefficientCombineRule;
        use baryx::d2::prelude as d2;
        use baryx::recording::{
            RecordedCommand2d, apply_commands_2d, capture_step_profile_2d, decode_commands_2d,
            encode_commands_2d,
        };

        let mut world = d2::World2d::new();
        assert_eq!(world.user_constraint_count(), 0);
        assert_eq!(capture_step_profile_2d(&world).custom_constraint_count, 0);

        let body = world.create_body(d2::BodyDesc2d::default()).unwrap();
        let key = world.register_user_constraint(Counter([body])).unwrap();
        assert_eq!(world.user_constraint_count(), 1);
        assert_eq!(capture_step_profile_2d(&world).custom_constraint_count, 1);

        // Attach & replace shape with explicit combine rules.
        let mut sdesc =
            d2::ShapeDesc2d::new(d2::Shape2d::Circle(d2::Circle2d::try_new(0.5).unwrap()));
        assert_eq!(
            sdesc.friction_combine_rule,
            CoefficientCombineRule::DEFAULT_FRICTION
        );
        assert_eq!(
            sdesc.restitution_combine_rule,
            CoefficientCombineRule::DEFAULT_RESTITUTION
        );
        sdesc.friction_combine_rule = CoefficientCombineRule::Min;
        sdesc.restitution_combine_rule = CoefficientCombineRule::Multiply;
        sdesc.material_id = 17;

        let cmd = RecordedCommand2d::CreateBody {
            desc: d2::BodyDesc2d {
                max_linear_velocity: 4.,
                max_angular_velocity: 2.,
                extra_substeps: 3,
                extra_solver_iterations: 1,
                ..d2::BodyDesc2d::dynamic_at(d2::Vec2::new(1.0, 2.0))
            },
            shapes: vec![sdesc.clone()],
        };
        let mut wire = Vec::new();
        encode_commands_2d(core::slice::from_ref(&cmd), &mut wire).unwrap();
        let decoded = decode_commands_2d(&wire).unwrap();
        assert_eq!(decoded, vec![cmd]);

        apply_commands_2d(&mut world, &decoded).unwrap();
        let mut sid = None;
        world.visit_shapes(|id, _, desc| {
            assert_eq!(desc.friction_combine_rule, CoefficientCombineRule::Min);
            assert_eq!(
                desc.restitution_combine_rule,
                CoefficientCombineRule::Multiply
            );
            sid = Some(id);
        });
        let sid = sid.unwrap();
        assert_eq!(
            world.shape_combine_rules(sid),
            Some((
                CoefficientCombineRule::Min,
                CoefficientCombineRule::Multiply
            ))
        );

        let mut replacement = d2::ShapeDesc2d::new(d2::Shape2d::Box(
            d2::Box2d::try_new(d2::Vec2::splat(0.4)).unwrap(),
        ));
        replacement.friction_combine_rule = CoefficientCombineRule::Max;
        replacement.restitution_combine_rule = CoefficientCombineRule::Average;
        world.replace_shape(sid, replacement.shape).unwrap();
        world
            .set_shape_combine_rules(
                sid,
                replacement.friction_combine_rule,
                replacement.restitution_combine_rule,
            )
            .unwrap();
        assert_eq!(
            world.shape_combine_rules(sid),
            Some((CoefficientCombineRule::Max, CoefficientCombineRule::Average))
        );

        world.remove_user_constraint(key).unwrap();
        assert_eq!(world.user_constraint_count(), 0);
        assert_eq!(capture_step_profile_2d(&world).custom_constraint_count, 0);
    }

    #[cfg(feature = "3d")]
    #[test]
    fn capture_step_profile_3d_reports_real_custom_constraint_count() {
        use baryx::d3::prelude as d3;
        use baryx::recording::capture_step_profile_3d;

        let mut world = d3::World3d::new();
        assert_eq!(world.user_constraint_count(), 0);
        assert_eq!(capture_step_profile_3d(&world).custom_constraint_count, 0);

        let body = world.create_body(d3::BodyDesc3d::default()).unwrap();
        world.register_user_constraint(Counter([body])).unwrap();
        assert_eq!(world.user_constraint_count(), 1);
        assert_eq!(capture_step_profile_3d(&world).custom_constraint_count, 1);
    }

    #[cfg(feature = "2d")]
    #[test]
    fn custom_constraint_registry_2d_record_restore_stepper_and_diff() {
        use baryx::core::extension::{ConstraintRow, ConstraintStageContext, UserConstraint};
        use baryx::d2::prelude as d2;
        use baryx::d2::{
            CustomConstraintRegistry2d, DecodedConstraint2d, UserConstraint2d,
            UserConstraintCodec2d, solve_tgs_row,
        };
        use baryx::foundation::hash::CanonicalHasher;
        use baryx::recording::{
            RecordingDivergence, WorldRecorder2d, WorldReplayer2d, diff_recordings_2d_with_registry,
        };
        use core::any::Any;

        #[derive(Clone, Debug)]
        struct DragConstraint2d {
            bodies: [d2::BodyId; 1],
            max_impulse: f32,
        }

        impl UserConstraint for DragConstraint2d {
            fn bodies(&self) -> &[d2::BodyId] {
                &self.bodies
            }
            fn prepare_substep(&mut self, ctx: &mut ConstraintStageContext<'_>) {
                let impulse = ctx.rows()[0].impulse;
                ctx.rows_mut()[0] = ConstraintRow {
                    effective_mass: 1.0,
                    bias: 0.0,
                    softness: Default::default(),
                    min_impulse: -self.max_impulse,
                    max_impulse: self.max_impulse,
                    impulse,
                };
            }
            fn solve_rows(&mut self, _ctx: &mut ConstraintStageContext<'_>) {}
        }

        impl UserConstraint2d for DragConstraint2d {
            fn sequential_rows(&self) -> bool {
                true
            }
            fn solve_row(
                &mut self,
                row: usize,
                velocity: f32,
                ctx: &mut ConstraintStageContext<'_>,
            ) {
                let use_bias = ctx.use_bias;
                let _ = solve_tgs_row(&mut ctx.rows_mut()[row], velocity, use_bias);
            }
            fn jacobian(&self, _row: usize, _body: d2::BodyId) -> (d2::Vec2, f32) {
                (d2::Vec2::X, 0.0)
            }
            fn encode_deterministic(&self, h: &mut CanonicalHasher) -> Result<(), PhysicsError> {
                h.push_f32(self.max_impulse)
            }
        }

        struct DragCodec2d;
        impl UserConstraintCodec2d for DragCodec2d {
            fn codec_id(&self) -> u32 {
                0x4452_4147
            }
            fn schema_version(&self) -> u32 {
                1
            }
            fn validate_payload(&self, bytes: &[u8]) -> Result<(), PhysicsError> {
                if bytes.len() != 4 {
                    return Err(PhysicsError::BinaryMalformed);
                }
                let v = f32::from_le_bytes(bytes.try_into().unwrap());
                if !v.is_finite() || v < 0.0 {
                    return Err(PhysicsError::InvalidParameter);
                }
                Ok(())
            }
            fn encode_payload(
                &self,
                object: &dyn Any,
                out: &mut Vec<u8>,
            ) -> Result<bool, PhysicsError> {
                let Some(c) = object.downcast_ref::<DragConstraint2d>() else {
                    return Ok(false);
                };
                out.extend_from_slice(&c.max_impulse.to_le_bytes());
                Ok(true)
            }
            fn decode_payload(
                &self,
                bodies: &[d2::BodyId],
                bytes: &[u8],
            ) -> Result<DecodedConstraint2d, PhysicsError> {
                self.validate_payload(bytes)?;
                if bodies.len() != 1 {
                    return Err(PhysicsError::BinaryMalformed);
                }
                let max_impulse = f32::from_le_bytes(bytes.try_into().unwrap());
                Ok(DecodedConstraint2d::new(DragConstraint2d {
                    bodies: [bodies[0]],
                    max_impulse,
                }))
            }
        }

        let dt = 1.0 / 60.0;
        let mut reg = CustomConstraintRegistry2d::new();
        reg.register(DragCodec2d).unwrap();

        let make_world = |drag: f32| {
            let mut w =
                d2::World2d::try_with_config(d2::Vec2::ZERO, d2::SolverConfig::default()).unwrap();
            let b = w
                .create_body(d2::BodyDesc2d::dynamic_at(d2::Vec2::ZERO))
                .unwrap();
            w.attach_shape(
                b,
                d2::ShapeDesc2d::new(d2::Shape2d::Circle(d2::Circle2d::try_new(0.5).unwrap())),
            )
            .unwrap();
            w.set_body_velocity(b, d2::Vec2::new(4.0, 0.0), 0.0)
                .unwrap();
            w.register_user_constraint(DragConstraint2d {
                bodies: [b],
                max_impulse: drag,
            })
            .unwrap();
            (w, b)
        };

        let (mut wa, ba) = make_world(0.25);
        let (mut wb, bb) = make_world(0.25);
        let mut rec_a = WorldRecorder2d::try_new(dt, "cust-2d-a")
            .unwrap()
            .with_keyframe_interval(5);
        let mut rec_b = WorldRecorder2d::try_new(dt, "cust-2d-b")
            .unwrap()
            .with_keyframe_interval(5);
        rec_a
            .record_frame_with_registry(&wa, &reg, Some("t0"))
            .unwrap();
        rec_b
            .record_frame_with_registry(&wb, &reg, Some("t0"))
            .unwrap();

        for tick in 1..=6u64 {
            rec_a
                .step_and_record_with_registry(&mut wa, &reg, &[], None)
                .unwrap();
            wb.step(dt).unwrap();
            if tick == 5 {
                let mut v = wb.body_velocity(bb).unwrap().0;
                v.x = f32::from_bits(v.x.to_bits() + 1);
                wb.set_body_velocity(bb, v, 0.0).unwrap();
            }
            rec_b
                .record_frame_with_registry(&wb, &reg, (tick == 5).then_some("perturbed"))
                .unwrap();
        }

        let bytes_a = rec_a.to_bytes().unwrap();
        let bytes_b = rec_b.to_bytes().unwrap();

        let replayer = WorldReplayer2d::from_bytes(&bytes_a).unwrap();
        let mut dst = d2::World2d::new();
        // Empty registry must reject the custom-constraint keyframe cleanly.
        assert_eq!(
            replayer.restore_frame(6, &mut dst),
            Err(PhysicsError::BinaryCapabilityMissing)
        );
        // With registry, sparse restore to non-keyframe 6 succeeds bit-for-bit.
        assert_eq!(
            replayer
                .restore_frame_with_registry(6, &mut dst, &reg)
                .unwrap(),
            6
        );
        assert_eq!(
            dst.state_digest(DigestMode::ExactInternal).unwrap(),
            replayer.frame(6).unwrap().digest
        );

        let mut forced = WorldRecorder2d::try_new(dt, "cust-2d-forced")
            .unwrap()
            .with_keyframe_interval(100);
        assert_eq!(
            forced.record_keyframe(&wa, Some("missing-reg")),
            Err(PhysicsError::BinaryCapabilityMissing)
        );
        forced
            .record_keyframe_with_registry(&wa, &reg, Some("forced-kf"))
            .unwrap();
        let forced_bytes = forced.to_bytes().unwrap();
        let forced_rep = WorldReplayer2d::from_bytes(&forced_bytes).unwrap();
        let mut forced_dst = d2::World2d::new();
        assert_eq!(
            forced_rep
                .restore_frame_with_registry(0, &mut forced_dst, &reg)
                .unwrap(),
            wa.step_index()
        );
        assert_eq!(
            forced_dst.state_digest(DigestMode::ExactInternal).unwrap(),
            wa.state_digest(DigestMode::ExactInternal).unwrap()
        );
        // With registry + custom stepper, seeking to non-keyframe 4 also succeeds.
        let mut stepped = 0u32;
        assert_eq!(
            replayer
                .restore_frame_with_registry_and_stepper(4, &mut dst, &reg, |w, _tick, step_dt| {
                    stepped += 1;
                    w.step(step_dt)
                })
                .unwrap(),
            4
        );
        assert_eq!(stepped, 4);

        // Dual-peer diff with registry decodes keyframe 5 and pinpoints the exact 1-ULP velocity diff.
        let report =
            diff_recordings_2d_with_registry(&bytes_a, &bytes_b, &reg, RecordingLimits::default())
                .unwrap()
                .expect("expected 2D custom-constraint divergence");
        assert_eq!(report.diff_error, None);
        assert!(matches!(
            report.divergence,
            RecordingDivergence::DigestMismatch {
                frame_index: 5,
                tick: 5,
                ..
            }
        ));
        assert_eq!(report.note_b.as_deref(), Some("perturbed"));
        match report.state_diff {
            Some(d2::WorldStateDiff2d::BodyField {
                id,
                field,
                a_bits,
                b_bits,
            }) => {
                assert_eq!(id, ba);
                assert_eq!(field, "linear_velocity.x");
                assert_eq!(ulp_distance_f32(a_bits as u32, b_bits as u32), Some(1));
            }
            other => panic!("expected linear_velocity.x BodyField, got {other:?}"),
        }
    }

    #[cfg(all(feature = "2d", feature = "f64-world"))]
    #[cfg(feature = "std")]
    #[test]
    fn f64_world_2d_offline_streaming_seek_and_1_ulp_diff() {
        use baryx::d2::prelude as d2;
        use baryx::recording::{
            RecordingDivergence, StreamChunkConfig, StreamingWorldRecorder2dF64,
            WorldRecorder2dF64, WorldReplayer2dF64, diff_recordings_2d_f64,
        };

        let dt = 1.0 / 60.0;
        let origin = d2::DVec2::new(10_000_000.0, -5_000_000.0);
        let build = || {
            let mut w = d2::World2dF64::try_with_origin(
                origin,
                d2::Vec2::new(0.0, -9.81),
                d2::SolverConfig::default(),
            )
            .unwrap();
            let b = w
                .create_body_f64(origin + d2::DVec2::new(1.5, 4.0), d2::BodyDesc2d::default())
                .unwrap();
            w.attach_shape(
                b,
                d2::ShapeDesc2d::new(d2::Shape2d::Circle(d2::Circle2d::try_new(0.5).unwrap())),
            )
            .unwrap();
            (w, b)
        };

        let (mut wa, ba) = build();
        let (mut wb, bb) = build();

        let mut rec_a = WorldRecorder2dF64::try_new(dt, "f64-2d-a")
            .unwrap()
            .with_keyframe_interval(5)
            .with_profile_capture(true);
        let mut rec_b = WorldRecorder2dF64::try_new(dt, "f64-2d-b").unwrap();
        let mut stream_a = StreamingWorldRecorder2dF64::try_new(
            Vec::new(),
            dt,
            "f64-2d-stream",
            StreamChunkConfig {
                frames_per_chunk: 4,
                max_chunk_bytes: 1 << 20,
                compress: true,
            },
        )
        .unwrap()
        .with_keyframe_interval(5);

        rec_a.record_frame(&wa, Some("t0")).unwrap();
        rec_b.record_frame(&wb, Some("t0")).unwrap();
        stream_a.record_frame(&wa, &[], Some("t0")).unwrap();

        for tick in 1..=8u64 {
            rec_a.step_and_record(&mut wa, &[], None).unwrap();
            stream_a.record_frame(&wa, &[], None).unwrap();

            wb.step(dt).unwrap();
            if tick == 6 {
                let mut tf = wb.body_transform_f64(bb).unwrap();
                tf.p.x = f64::from_bits(tf.p.x.to_bits() + 1);
                wb.set_body_transform_f64(bb, tf).unwrap();
            }
            rec_b
                .record_frame(&wb, (tick == 6).then_some("+1 ULP f64 x"))
                .unwrap();
        }

        let bytes_a = rec_a.to_bytes().unwrap();
        let bytes_b = rec_b.to_bytes().unwrap();
        let stream_bytes = stream_a.finish().unwrap();

        // Cross-kind safety: f32 2D replayer rejects World2dF64 stream.
        assert_eq!(
            baryx::recording::WorldReplayer2d::from_bytes(&bytes_a).unwrap_err(),
            PhysicsError::BinarySchema
        );

        // Both archive and BARYXSTR streaming recordings seek bit-for-bit.
        for blob in [&bytes_a, &stream_bytes] {
            let rep = WorldReplayer2dF64::from_bytes(blob).unwrap();
            let mut dst = d2::World2dF64::new();
            assert_eq!(rep.restore_frame(8, &mut dst).unwrap(), 8);
            assert_eq!(
                dst.state_digest(DigestMode::ExactInternal).unwrap(),
                rep.frame(8).unwrap().digest
            );
            assert_eq!(dst.origin(), origin);
        }

        // Identical streams match cleanly.
        assert_eq!(diff_recordings_2d_f64(&bytes_a, &bytes_a).unwrap(), None);

        // Perturbed stream pinpoints exact tick 6 + 1-ULP f64 position.x diff.
        let report = diff_recordings_2d_f64(&bytes_a, &bytes_b)
            .unwrap()
            .expect("expected f64 2D divergence");
        assert_eq!(report.diff_error, None);
        assert!(matches!(
            report.divergence,
            RecordingDivergence::DigestMismatch {
                frame_index: 6,
                tick: 6,
                ..
            }
        ));
        assert_eq!(report.note_b.as_deref(), Some("+1 ULP f64 x"));
        match report.state_diff {
            Some(d2::WorldStateDiff2d::BodyPosition {
                id,
                field,
                a_bits,
                b_bits,
                ..
            }) => {
                assert_eq!(id, ba);
                assert_eq!(field, "position.x");
                assert_eq!(ulp_distance_f64(a_bits, b_bits), Some(1));
            }
            other => panic!("expected f64 position.x BodyPosition, got {other:?}"),
        }
    }

    #[cfg(all(feature = "3d", feature = "f64-world"))]
    #[cfg(feature = "std")]
    #[test]
    fn f64_world_3d_commands_streaming_seek_and_1_ulp_diff() {
        use baryx::d3::prelude as d3;
        use baryx::recording::{
            RecordedCommand3dF64, RecordingDivergence, StreamChunkConfig,
            StreamingWorldRecorder3dF64, WorldRecorder3dF64, WorldReplayer3dF64,
            decode_commands_3d_f64, diff_recordings_3d_f64, encode_commands_3d_f64,
        };

        let dt = 1.0 / 60.0;
        let origin = d3::DVec3::new(20_000_000.0, 5_000.0, -15_000_000.0);
        let build = || {
            let mut w = d3::World3dF64::new();
            let b = w
                .create_body(d3::BodyDesc3d::dynamic_at(
                    origin + d3::DVec3::new(0.0, 3.0, 0.0),
                ))
                .unwrap();
            w.attach_shape(
                b,
                d3::ShapeDesc3d::new(d3::Shape3d::Sphere(d3::Sphere3d::try_new(0.5).unwrap())),
            )
            .unwrap();
            (w, b)
        };

        let (mut wa, ba) = build();
        let (mut wb, bb) = build();

        let mut rec_a = WorldRecorder3dF64::try_new(dt, "f64-3d-a")
            .unwrap()
            .with_keyframe_interval(10)
            .with_profile_capture(true);
        let mut rec_b = WorldRecorder3dF64::try_new(dt, "f64-3d-b").unwrap();
        let mut stream_a = StreamingWorldRecorder3dF64::try_new(
            Vec::new(),
            dt,
            "f64-3d-stream",
            StreamChunkConfig {
                frames_per_chunk: 4,
                max_chunk_bytes: 1 << 20,
                compress: true,
            },
        )
        .unwrap()
        .with_keyframe_interval(10);

        rec_a.record_frame(&wa, Some("t0")).unwrap();
        rec_b.record_frame(&wb, Some("t0")).unwrap();
        stream_a.record_frame(&wa, &[], Some("t0")).unwrap();

        let impulse_cmd = RecordedCommand3dF64::ApplyImpulseAtPoint {
            body_id: ba,
            impulse: d3::Vec3::new(1.5, 0.25, -0.5),
            point: origin + d3::DVec3::new(0.1, 3.1, -0.1),
        };
        let mut cmd_wire = Vec::new();
        encode_commands_3d_f64(core::slice::from_ref(&impulse_cmd), &mut cmd_wire).unwrap();
        assert_eq!(
            decode_commands_3d_f64(&cmd_wire).unwrap(),
            core::slice::from_ref(&impulse_cmd)
        );
        // Cross-precision command wire must not decode as f32 BC3D.
        assert_eq!(
            baryx::recording::decode_commands_3d(&cmd_wire).unwrap_err(),
            PhysicsError::BinaryMalformed
        );

        for tick in 1..=7u64 {
            let cmds: &[RecordedCommand3dF64] = if tick == 2 {
                core::slice::from_ref(&impulse_cmd)
            } else {
                &[]
            };
            rec_a.step_and_record(&mut wa, cmds, None).unwrap();
            stream_a.record_frame(&wa, cmds, None).unwrap();

            if tick == 2 {
                baryx::recording::apply_commands_3d_f64(&mut wb, cmds).unwrap();
            }
            wb.step(dt).unwrap();
            if tick == 5 {
                let pose = wb.body_transform(bb).unwrap();
                let perturbed_p =
                    d3::DVec3::new(f64::from_bits(pose.p.x.to_bits() + 1), pose.p.y, pose.p.z);
                wb.set_body_transform(bb, perturbed_p, pose.q).unwrap();
            }
            rec_b
                .record_frame(&wb, (tick == 5).then_some("+1 ULP f64 3d x"))
                .unwrap();
        }

        let bytes_a = rec_a.to_bytes().unwrap();
        let bytes_b = rec_b.to_bytes().unwrap();
        let stream_bytes = stream_a.finish().unwrap();

        // Cross-kind safety: f32 3D replayer rejects World3dF64 stream.
        assert_eq!(
            baryx::recording::WorldReplayer3d::from_bytes(&bytes_a).unwrap_err(),
            PhysicsError::BinarySchema
        );

        for blob in [&bytes_a, &stream_bytes] {
            let rep = WorldReplayer3dF64::from_bytes(blob).unwrap();
            let mut dst = d3::World3dF64::new();
            // Sparse seek replays tick-2 ApplyImpulseAtPoint f64 command bit-for-bit!
            assert_eq!(rep.restore_frame(7, &mut dst).unwrap(), 7);
            assert_eq!(
                dst.state_digest(DigestMode::ExactInternal).unwrap(),
                rep.frame(7).unwrap().digest
            );
        }

        assert_eq!(diff_recordings_3d_f64(&bytes_a, &bytes_a).unwrap(), None);

        let report = diff_recordings_3d_f64(&bytes_a, &bytes_b)
            .unwrap()
            .expect("expected f64 3D divergence");
        assert_eq!(report.diff_error, None);
        assert!(matches!(
            report.divergence,
            RecordingDivergence::DigestMismatch {
                frame_index: 5,
                tick: 5,
                ..
            }
        ));
        assert_eq!(report.note_b.as_deref(), Some("+1 ULP f64 3d x"));
        match report.state_diff {
            Some(d3::WorldStateDiff3d::BodyPosition {
                id,
                field,
                a_bits,
                b_bits,
                ..
            }) => {
                assert_eq!(id, ba);
                assert_eq!(field, "position.x");
                assert_eq!(ulp_distance_f64(a_bits, b_bits), Some(1));
            }
            other => panic!("expected f64 3D position.x BodyPosition, got {other:?}"),
        }
    }
}
