//! Integration tests for `BARYXREC` v1 offline recording, playback, and 1-ULP dual-peer diffing.

#![forbid(unsafe_code)]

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
            world_sparse.step_default(dt).unwrap();
            sparse.record_frame(&world_sparse, None).unwrap();

            world_a.step_default(dt).unwrap();
            world_b.step_default(dt).unwrap();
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
            probe.canonical_digest(DigestMode::ExactInternal).unwrap(),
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
            Some(d2::WorldStateDiff2d::BodyField {
                id,
                field,
                a_bits,
                b_bits,
            }) => {
                assert_eq!(id, target_a);
                assert_eq!(field, "position.x");
                assert_eq!(ulp_distance_f32(a_bits as u32, b_bits as u32), Some(1));
            }
            other => panic!("expected 2D BodyField position.x, got {other:?}"),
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
        wa.step_default(dt).unwrap();
        wb.step_default(dt).unwrap();
        wb.set_body_velocity(target_b, d2::Vec2::new(2.0, 0.0), 0.0)
            .unwrap();
        rec_a.record_frame(&wa, Some("tick1-a")).unwrap();
        rec_b.record_frame(&wb, Some("tick1-b-impulse")).unwrap();

        let bytes_a = rec_a.to_bytes().unwrap();
        let bytes_b = rec_b.to_bytes().unwrap();
        assert_eq!(&bytes_a[..8], RECORDING_MAGIC);
        assert_eq!(&bytes_b[..8], RECORDING_MAGIC);

        // Caller world remains untouched on failed sparse restore.
        let before_digest = wa.canonical_digest(DigestMode::ExactInternal).unwrap();
        let rep_b = WorldReplayer2d::from_bytes(&bytes_b).unwrap();
        assert_eq!(
            rep_b.restore_frame(1, &mut wa),
            Err(PhysicsError::BinaryChecksum)
        );
        assert_eq!(
            wa.canonical_digest(DigestMode::ExactInternal).unwrap(),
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
        RecordingDivergence, WorldRecorder3d, diff_recordings_3d, diff_recordings_3d_with_worlds,
    };
    use baryx::softbody::{SoftBodyAsset3d, SoftBodyConfig3d, SoftBodyController3d};

    #[test]
    fn extension_world_diff_preserves_divergence_without_ext_and_restores_with_registered_worlds() {
        let dt = 1.0 / 60.0;
        let asset = SoftBodyAsset3d::cloth_grid(4, 4, 0.2, 0.05, 1e-5, 0.05).unwrap();
        let pose = d3::BodyPose3d::new(d3::Vec3::ZERO, d3::Quat::IDENTITY);
        let cfg = SoftBodyConfig3d::default();

        let mut wa = d3::World3d::new();
        let mut sa = SoftBodyController3d::register(&mut wa, 1, asset.clone(), pose, cfg).unwrap();
        let mut wb = d3::World3d::new();
        let mut sb = SoftBodyController3d::register(&mut wb, 1, asset.clone(), pose, cfg).unwrap();

        let mut rec_a = WorldRecorder3d::try_new(dt, "soft-a").unwrap();
        let mut rec_b = WorldRecorder3d::try_new(dt, "soft-b").unwrap();
        rec_a.record_frame(&wa, Some("intact")).unwrap();
        rec_b.record_frame(&wb, Some("intact")).unwrap();

        assert!(sb.tear_edge(0).unwrap());
        sa.step(&mut wa, dt).unwrap();
        sb.step(&mut wb, dt).unwrap();
        rec_a.record_frame(&wa, Some("tick1-intact")).unwrap();
        rec_b.record_frame(&wb, Some("tick1-torn")).unwrap();

        let bytes_a = rec_a.to_bytes().unwrap();
        let bytes_b = rec_b.to_bytes().unwrap();
        assert_eq!(&bytes_a[..8], RECORDING_MAGIC);
        assert_eq!(&bytes_b[..8], RECORDING_MAGIC);

        // Default diff_recordings_3d without registered extensions preserves divergence + notes.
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
        assert_eq!(report_no_ext.state_diff, None);
        assert_eq!(
            report_no_ext.diff_error,
            Some(PhysicsError::BinaryCapabilityMissing)
        );
        assert_eq!(report_no_ext.note_a.as_deref(), Some("tick1-intact"));
        assert_eq!(report_no_ext.note_b.as_deref(), Some("tick1-torn"));

        // With preconfigured extension worlds, restoration succeeds cleanly without error.
        let mut ra_world = d3::World3d::new();
        let ra_sb =
            SoftBodyController3d::register(&mut ra_world, 1, asset.clone(), pose, cfg).unwrap();
        let mut rb_world = d3::World3d::new();
        let rb_sb = SoftBodyController3d::register(&mut rb_world, 1, asset, pose, cfg).unwrap();
        let registry = d3::CustomConstraintRegistry3d::new();
        let report_ext = diff_recordings_3d_with_worlds(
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
        assert_eq!(ra_sb.torn_edge_count(), 0);
        assert_eq!(rb_sb.torn_edge_count(), 1);
    }
}
