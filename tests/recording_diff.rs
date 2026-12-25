//! Integration tests for `BARYXREC` v1 offline recording, playback, and 1-ULP dual-peer diffing.

#![forbid(unsafe_code)]

use baryx::d2::prelude as d2;
use baryx::d3::prelude as d3;
use baryx::foundation::binary::WorldKind;
use baryx::foundation::error::PhysicsError;
use baryx::recording::{
    RECORDING_MAGIC, RecordingDivergence, RecordingLimits, WorldRecorder2d, WorldRecorder3d,
    WorldReplayer2d, WorldReplayer3d, decode_recording, diff_recordings_2d, diff_recordings_3d,
    ulp_distance_f32, ulp_distance_f64,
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
fn record_and_diff_3d_pinpoints_exact_1_ulp_tick_and_field() {
    let dt = 1.0 / 60.0;
    let (mut world_a, target_a) = build_3d_stack();
    let (mut world_b, target_b) = build_3d_stack();
    assert_eq!(target_a, target_b);

    let mut rec_a = WorldRecorder3d::try_new(dt, "peer-a-avx2").unwrap();
    let mut rec_b = WorldRecorder3d::try_new(dt, "peer-b-wasm").unwrap();

    rec_a.record_frame(&world_a, Some("initial")).unwrap();
    rec_b.record_frame(&world_b, Some("initial")).unwrap();

    let inject_tick = 15u64;
    for tick in 1..=30u64 {
        world_a.step(dt).unwrap();
        world_b.step(dt).unwrap();
        let note_b = if tick == inject_tick {
            let (mut v, w) = world_b.body_velocity(target_b).unwrap();
            let base = if v.x == 0.0 { 1.0_f32 } else { v.x };
            // Inject an exact +1 ULP velocity nudge on X.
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

    // Identical stream reports zero divergence.
    assert_eq!(diff_recordings_3d(&bytes_a, &bytes_a).unwrap(), None);

    // Dual-peer diff pinpoints exact tick 15, exact body handle, exact field, and 1 ULP delta.
    let report = diff_recordings_3d(&bytes_a, &bytes_b)
        .unwrap()
        .expect("expected desync report");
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

    // Seeking backwards and forwards via WorldReplayer3d reproduces exact BLAKE3 digests.
    let replayer = WorldReplayer3d::from_bytes(&bytes_a).unwrap();
    assert_eq!(replayer.label(), "peer-a-avx2");
    assert_eq!(replayer.frame_count(), 31);
    let mut restored = d3::World3d::new();
    for idx in [30usize, 0, 15, 22] {
        let tick = replayer.restore_frame(idx, &mut restored).unwrap();
        assert_eq!(tick, idx as u64);
        assert_eq!(
            restored
                .state_digest(baryx::core::rollback::DigestMode::ExactInternal)
                .unwrap(),
            replayer.frame(idx).unwrap().digest
        );
    }
}

#[test]
fn record_and_diff_2d_with_sparse_keyframes_and_1_ulp_detection() {
    let dt = 1.0 / 60.0;
    let (mut world_sparse, _) = build_2d_stack();
    let (mut world_a, target_a) = build_2d_stack();
    let (mut world_b, target_b) = build_2d_stack();

    // Sparse recording on an autonomous run: keyframe every 10 frames replays bit-exact on seek.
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

    // Verify sparse replayer steps forward from keyframe 10 to frame 17 with exact digest parity.
    let sparse_bytes = sparse.to_bytes().unwrap();
    let sparse_replayer = WorldReplayer2d::from_bytes(&sparse_bytes).unwrap();
    assert!(sparse_replayer.frame(10).unwrap().world_state.is_some());
    assert!(sparse_replayer.frame(17).unwrap().world_state.is_none());
    let mut probe = d2::World2d::new();
    assert_eq!(sparse_replayer.restore_frame(17, &mut probe).unwrap(), 17);
    assert_eq!(
        probe
            .canonical_digest(baryx::core::rollback::DigestMode::ExactInternal)
            .unwrap(),
        sparse_replayer.frame(17).unwrap().digest
    );

    // Verify 2D dual-peer diff pinpoints tick 12, target body, position.x, 1 ULP.
    let bytes_a = rec_a.to_bytes().unwrap();
    let bytes_b = rec_b.to_bytes().unwrap();
    let report = diff_recordings_2d(&bytes_a, &bytes_b)
        .unwrap()
        .expect("expected 2D desync report");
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
fn recording_decoder_rejects_corrupt_truncated_and_wrong_kind_streams() {
    let dt = 1.0 / 60.0;
    let (world, _) = build_3d_stack();
    let mut rec = WorldRecorder3d::try_new(dt, "validator").unwrap();
    rec.record_frame(&world, None).unwrap();
    let bytes = rec.to_bytes().unwrap();

    // Truncated header / payload.
    assert_eq!(
        decode_recording(&bytes[..32], RecordingLimits::default()),
        Err(PhysicsError::BinaryMalformed)
    );
    assert_eq!(
        decode_recording(&bytes[..bytes.len() - 3], RecordingLimits::default()),
        Err(PhysicsError::BinaryMalformed)
    );

    // Tampered byte trips BLAKE3 checksum.
    let mut bad = bytes.clone();
    bad[bytes.len() - 1] ^= 0x01;
    assert_eq!(
        decode_recording(&bad, RecordingLimits::default()),
        Err(PhysicsError::BinaryChecksum)
    );

    // Opening a 3D archive in a 2D replayer returns BinarySchema.
    assert_eq!(
        WorldReplayer2d::from_bytes(&bytes).unwrap_err(),
        PhysicsError::BinarySchema
    );

    // Decoded header carries World3d kind.
    let parsed = decode_recording(&bytes, RecordingLimits::default()).unwrap();
    assert_eq!(parsed.header.world_kind, WorldKind::World3d);

    // ULP distance checks across zero sign boundary and NaN.
    assert_eq!(
        ulp_distance_f32((-0.0_f32).to_bits(), 0.0_f32.to_bits()),
        Some(0)
    );
    assert_eq!(
        ulp_distance_f32(f32::NAN.to_bits(), 1.0_f32.to_bits()),
        None
    );
    assert_eq!(
        ulp_distance_f64(1.0_f64.to_bits(), (1.0_f64).to_bits() + 3),
        Some(3)
    );
}
