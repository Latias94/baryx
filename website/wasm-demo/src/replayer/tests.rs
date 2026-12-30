use super::demo::build_demo_3d;
use super::diff::compare_bodies_2d;
use super::track::LoadedTrack;
use super::*;
use baryx::core::rollback::DigestMode;
use baryx::recording::{RecordingLimits, WorldRecorder2d};
use baryx_2d::{BodyDesc2d, Vec2, World2d};
use baryx_3d::World3d;

fn summary_str() -> String {
    with_replayer(|r| String::from_utf8(r.summary_json.clone()).unwrap())
}

#[test]
fn butterfly_1_ulp_presets_diverge_visibly_and_preserve_tiny_delta() {
    for preset in [0u32, 2u32] {
        assert_eq!(replayer_load_demo(preset), 1);
        assert_eq!(replayer_first_diff_index(), 16);
        let s16 = summary_str();
        assert!(
            !s16.contains("\"maxPosDelta\":0,"),
            "preset {preset} tick 16 truncated 1-ULP delta to zero: {s16}"
        );
        assert!(s16.contains("\"compareState\":\"mismatch\""), "{s16}");
        assert!(s16.contains("\"diffKind\":\"BodyPosition\""), "{s16}");
        assert!(s16.contains("\"diffField\":\"position.x\""), "{s16}");
        assert!(s16.contains("\"ulp\":1"), "{s16}");
        assert!(s16.contains("\"joints\":0"), "{s16}");
        assert!(s16.contains("\"profile\":{\"broadphase_us\":"), "{s16}");

        assert_eq!(replayer_seek(115), 1);
        let s115 = summary_str();
        assert!(
            !s115.contains("\"maxPosDelta\":0,"),
            "preset {preset} did not visibly diverge by tick 115: {s115}"
        );
    }
    assert_eq!(replayer_load_demo(1), 1);
    assert_eq!(replayer_first_diff_index(), -1);
    let s1 = summary_str();
    assert!(s1.contains("\"compareState\":\"match\""), "{s1}");
}

#[test]
fn unequal_length_tracks_report_missing_peer_and_empty_b_only_view() {
    let (a_long, _) = build_demo_3d(true).unwrap(); // 121 frames
    let (b_short, _) = build_demo_3d(false).unwrap(); // 91 frames

    // A longer (121), B shorter (91).
    with_replayer(|r| r.staging = a_long.clone());
    assert_eq!(replayer_commit_a(), 1);
    with_replayer(|r| r.staging = b_short.clone());
    assert_eq!(replayer_commit_b(), 1);
    assert_eq!(replayer_frame_count(), 121);
    assert_eq!(replayer_seek(95), 1);
    let s = summary_str();
    assert!(s.contains("\"digestMatch\":false"), "{s}");
    assert!(s.contains("\"compareState\":\"missing_peer_b\""), "{s}");
    assert!(s.contains("\"hasBFrame\":false"), "{s}");
    // Peer B only mode MUST emit zero geometry instead of drawing Peer A.
    replayer_render(1 << 11, 2);
    assert_eq!(replayer_tri_count(), 0);
    assert_eq!(replayer_line_count(), 0);

    // Reversed: A shorter (91), B longer (121) — timeline MUST reach index 112.
    with_replayer(|r| r.staging = b_short);
    assert_eq!(replayer_commit_a(), 1);
    with_replayer(|r| r.staging = a_long);
    assert_eq!(replayer_commit_b(), 1);
    assert_eq!(replayer_frame_count(), 121);
    assert_eq!(replayer_seek(112), 1);
    let s2 = summary_str();
    assert!(s2.contains("\"index\":112"), "{s2}");
    assert!(s2.contains("\"compareState\":\"missing_peer_a\""), "{s2}");
    assert!(s2.contains("\"hasAFrame\":false"), "{s2}");
    replayer_render(1 << 11, 1);
    assert_eq!(replayer_tri_count(), 0);
}

#[test]
fn u64_user_data_is_not_truncated_and_b_only_bodies_are_counted() {
    let dt = 1.0 / 60.0;
    let mut wa = World2d::new();
    let mut wb = World2d::new();
    let mut desc_a = BodyDesc2d::dynamic_at(Vec2::ZERO);
    desc_a.user_data = 0;
    let mut desc_b = BodyDesc2d::dynamic_at(Vec2::ZERO);
    desc_b.user_data = 1u64 << 32;
    wa.create_body(desc_a).unwrap();
    wb.create_body(desc_b).unwrap();

    let mut ra = WorldRecorder2d::try_new(dt, "a").unwrap();
    let mut rb = WorldRecorder2d::try_new(dt, "b").unwrap();
    ra.record_frame(&wa, None).unwrap();
    rb.record_frame(&wb, None).unwrap();

    with_replayer(|r| r.staging = ra.to_bytes().unwrap());
    assert_eq!(replayer_commit_a(), 1);
    with_replayer(|r| r.staging = rb.to_bytes().unwrap());
    assert_eq!(replayer_commit_b(), 1);
    let s = summary_str();
    assert!(s.contains("\"aBits\":\"0x0000000000000000\""), "{s}");
    assert!(s.contains("\"bBits\":\"0x0000000100000000\""), "{s}");
    assert!(s.contains("\"ulp\":null"), "{s}");

    // B has an extra body not in A -> divergentBodies >= 1.
    let mut wc = World2d::new();
    let mut wd = World2d::new();
    wc.create_body(BodyDesc2d::static_at(Vec2::ZERO)).unwrap();
    wd.create_body(BodyDesc2d::static_at(Vec2::ZERO)).unwrap();
    wd.create_body(BodyDesc2d::dynamic_at(Vec2::new(2.0, 0.0)))
        .unwrap();
    let count = compare_bodies_2d(&wc, &wd).count;
    assert_eq!(count, 1);

    // Invalid upload must preserve prior active session atomically.
    with_replayer(|r| r.staging = b"NOT_A_VALID_BARYXREC".to_vec());
    assert_eq!(replayer_commit_a(), 0);
    assert_eq!(replayer_frame_count(), 1);
}

#[test]
fn compressed_command_stream_and_embedded_profile_seek_exactly() {
    use baryx::recording::{RecordedCommand2d, RecordingStepProfile};
    let dt = 1.0 / 60.0;
    let mut world = World2d::new();
    let body = world
        .create_body(BodyDesc2d::dynamic_at(Vec2::ZERO))
        .unwrap();
    let mut rec = WorldRecorder2d::try_new(dt, "v1-stream")
        .unwrap()
        .with_keyframe_interval(100)
        .with_compression(true)
        .with_profile_capture(true);
    rec.record_keyframe(&world, Some("start")).unwrap();
    for t in 1..=10u64 {
        let cmds = if t == 5 {
            vec![RecordedCommand2d::ApplyImpulse {
                body_id: body,
                impulse: Vec2::new(4.0, 2.0),
            }]
        } else {
            Vec::new()
        };
        rec.step_and_record(&mut world, &cmds, None).unwrap();
    }
    // Inject a deterministic embedded profile on the final frame to confirm UI readout.
    let mut archive = rec.archive().clone();
    archive.frames[10].profile = Some(RecordingStepProfile {
        broadphase_us: 11,
        narrowphase_us: 22,
        solver_us: 33,
        total_us: 77,
        body_count: 1,
        awake_count: 1,
        sleeping_count: 0,
        contact_count: 0,
        joint_count: 0,
        custom_constraint_count: 0,
        max_penetration_m: 0.0,
        max_contact_impulse: 0.0,
    });
    let mut bytes = Vec::new();
    baryx::recording::encode_recording_with_options(
        &archive,
        baryx::recording::RecordingEncodeOptions { compress: true },
        &mut bytes,
    )
    .unwrap();

    with_replayer(|r| r.staging = bytes);
    assert_eq!(replayer_commit_a(), 1);
    assert_eq!(replayer_frame_count(), 11);
    assert_eq!(replayer_seek(10), 1);
    let s = summary_str();
    assert!(
        s.contains("\"profile\":{\"broadphase_us\":11,\"narrowphase_us\":22,\"solver_us\":33,\"total_us\":77}"),
        "expected embedded profile in summary: {s}"
    );
}

#[test]
fn sparse_replay_step_gap_exceeding_limit_is_rejected_for_2d_and_3d() {
    use baryx::recording::{RecordingArchive, RecordingEncodeOptions, RecordingFrame};
    let dt = 1.0 / 60.0;
    let bad_tick = RecordingLimits::default().max_frames as u64 + 5;

    // 2D sparse archive with huge tick gap.
    let w2 = World2d::new();
    let mut blob2 = Vec::new();
    w2.encode_binary_state(&mut blob2).unwrap();
    let d2 = w2.state_digest(DigestMode::ExactInternal).unwrap();
    let archive2 = RecordingArchive {
        world_kind: WorldKind::World2d,
        fixed_dt: dt,
        label: "dos-2d".to_string(),
        frames: vec![
            RecordingFrame {
                tick: 0,
                digest: d2,
                world_state: Some(blob2),
                note: None,
                commands: None,
                profile: None,
            },
            RecordingFrame::new(bad_tick, d2),
        ],
    };
    let mut bytes2 = Vec::new();
    baryx::recording::encode_recording_with_options(
        &archive2,
        RecordingEncodeOptions::default(),
        &mut bytes2,
    )
    .unwrap();
    let mut track2 = LoadedTrack::from_bytes(bytes2).unwrap();
    assert_eq!(
        track2.seek(1),
        Err("Sparse replay step gap exceeds safe limit")
    );

    // 3D sparse archive with huge tick gap.
    let w3 = World3d::new();
    let mut blob3 = Vec::new();
    w3.encode_binary_state(&mut blob3).unwrap();
    let d3 = w3.state_digest(DigestMode::ExactInternal).unwrap();
    let archive3 = RecordingArchive {
        world_kind: WorldKind::World3d,
        fixed_dt: dt,
        label: "dos-3d".to_string(),
        frames: vec![
            RecordingFrame {
                tick: 0,
                digest: d3,
                world_state: Some(blob3),
                note: None,
                commands: None,
                profile: None,
            },
            RecordingFrame::new(bad_tick, d3),
        ],
    };
    let mut bytes3 = Vec::new();
    baryx::recording::encode_recording_with_options(
        &archive3,
        RecordingEncodeOptions::default(),
        &mut bytes3,
    )
    .unwrap();
    let mut track3 = LoadedTrack::from_bytes(bytes3).unwrap();
    assert_eq!(
        track3.seek(1),
        Err("Sparse replay step gap exceeds safe limit")
    );
}

#[test]
fn zero_copy_uncompressed_and_same_peer_stats_profile_consistency() {
    use baryx::recording::{
        RecordingArchive, RecordingEncodeOptions, RecordingFrame, RecordingStepProfile,
        StreamChunkConfig,
    };
    let dt = 1.0 / 60.0;

    // 1. Uncompressed single-archive BARYXREC v1 keeps Slice zero-copy storage;
    //    compressed BARYXREC v1 and BARYXSTR v1 fall back to Owned storage.
    let mut w = World2d::new();
    w.create_body(BodyDesc2d::dynamic_at(Vec2::ZERO)).unwrap();
    let mut rec = WorldRecorder2d::try_new(dt, "zc").unwrap();
    rec.record_frame(&w, Some("hello")).unwrap();
    fn borrows_upload(track: &LoadedTrack, payload: &[u8]) -> bool {
        let upload = track.recording.bytes();
        let range = upload.as_ptr_range();
        let payload = payload.as_ptr_range();
        range.start <= payload.start && payload.end <= range.end
    }
    let uncompressed = rec.to_bytes().unwrap();
    let track_zc = LoadedTrack::from_bytes(uncompressed).unwrap();
    assert!(borrows_upload(
        &track_zc,
        track_zc.frame(0).unwrap().world_state.unwrap()
    ));
    assert!(borrows_upload(
        &track_zc,
        track_zc.frame(0).unwrap().note.unwrap().as_bytes()
    ));

    let mut compressed = Vec::new();
    rec.encode_with_options(RecordingEncodeOptions { compress: true }, &mut compressed)
        .unwrap();
    let track_comp = LoadedTrack::from_bytes(compressed).unwrap();
    assert!(!borrows_upload(
        &track_comp,
        track_comp.frame(0).unwrap().world_state.unwrap()
    ));

    let chunked = rec.to_chunked_bytes(StreamChunkConfig::default()).unwrap();
    let track_stream = LoadedTrack::from_bytes(chunked).unwrap();
    assert!(!borrows_upload(
        &track_stream,
        track_stream.frame(0).unwrap().world_state.unwrap()
    ));

    // 2. Metadata-only track with embedded RecordingStepProfile populates entity counts + profile.
    let meta_profile = RecordingStepProfile {
        broadphase_us: 15,
        narrowphase_us: 25,
        solver_us: 40,
        total_us: 90,
        body_count: 12,
        awake_count: 9,
        sleeping_count: 3,
        contact_count: 18,
        joint_count: 4,
        custom_constraint_count: 0,
        max_penetration_m: 0.0,
        max_contact_impulse: 0.0,
    };
    let meta_archive = RecordingArchive {
        world_kind: WorldKind::World2d,
        fixed_dt: dt,
        label: "meta-prof".to_string(),
        frames: vec![RecordingFrame {
            tick: 0,
            digest: [7u8; 32],
            world_state: None,
            note: Some("digest-only".to_string()),
            commands: None,
            profile: Some(meta_profile),
        }],
    };
    let mut meta_bytes = Vec::new();
    baryx::recording::encode_recording_with_options(
        &meta_archive,
        RecordingEncodeOptions::default(),
        &mut meta_bytes,
    )
    .unwrap();
    let _ = replayer_clear_b();
    with_replayer(|r| r.staging = meta_bytes);
    assert_eq!(replayer_commit_a(), 1);
    let sm = summary_str();
    assert!(sm.contains("\"bodies\":12"), "{sm}");
    assert!(sm.contains("\"awake\":9"), "{sm}");
    assert!(sm.contains("\"sleeping\":3"), "{sm}");
    assert!(sm.contains("\"contacts\":18"), "{sm}");
    assert!(sm.contains("\"joints\":4"), "{sm}");
    assert!(
        sm.contains("\"profile\":{\"broadphase_us\":15,\"narrowphase_us\":25,\"solver_us\":40,\"total_us\":90}"),
        "{sm}"
    );

    // 3. Peer A (without embedded profile) + Peer B (with embedded profile): Peer A's frame
    //    must NOT borrow Peer B's embedded profile.
    let mut ra = WorldRecorder2d::try_new(dt, "peer-a-noprof").unwrap();
    ra.record_frame(&w, None).unwrap();
    let mut rb_archive = ra.archive().clone();
    rb_archive.label = "peer-b-prof".to_string();
    rb_archive.frames[0].profile = Some(RecordingStepProfile {
        broadphase_us: 777,
        narrowphase_us: 888,
        solver_us: 999,
        total_us: 2777,
        body_count: 1,
        awake_count: 1,
        sleeping_count: 0,
        contact_count: 0,
        joint_count: 0,
        custom_constraint_count: 0,
        max_penetration_m: 0.0,
        max_contact_impulse: 0.0,
    });
    let mut bytes_b = Vec::new();
    baryx::recording::encode_recording_with_options(
        &rb_archive,
        RecordingEncodeOptions::default(),
        &mut bytes_b,
    )
    .unwrap();
    with_replayer(|r| r.staging = ra.to_bytes().unwrap());
    assert_eq!(replayer_commit_a(), 1);
    with_replayer(|r| r.staging = bytes_b);
    assert_eq!(replayer_commit_b(), 1);
    let s_same = summary_str();
    assert!(
        !s_same.contains("\"broadphase_us\":777"),
        "Peer A summary leaked Peer B's embedded profile: {s_same}"
    );
}
