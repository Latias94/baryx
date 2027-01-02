//! End-to-end networking & diagnostics pipeline:
//! 1. `BARYXREC` v1 sparse-keyframe command-stream recording with `BXLZ` compression and
//!    embedded `RecordingStepProfile` telemetry + 0-bit random-seek verification.
//! 2. `BARYXSTR` v1 bounded-RAM streaming chunked writer & lazy chunked reader.
//! 3. `DeltaEncoder3d` / `DeltaDecoder3d` (`BARYXDLT` v1) quantized network sync showing
//!    compact motion deltas AND exact 92-byte sleeping packets (`DELTA_HEADER_LEN`).
//! 4. `capture_live_frame_3d` `BARYXLI1` v1 binary + JSON v1 round-trip & non-blocking
//!    `LiveInspectorServer` WebSocket summary.

use baryx::d3::prelude::*;
use baryx::delta::{
    DELTA_HEADER_LEN, DELTA_MAGIC, DeltaDecoder3d, DeltaEncoder3d, DeltaQuantConfig,
};
use baryx::live_inspector::{
    LIVE_INSPECTOR_BINARY_MAGIC, LIVE_INSPECTOR_PROTOCOL_VERSION, LiveInspectorServer,
    LiveInspectorSession, capture_live_frame_3d,
};
use baryx::recording::{
    RECORDING_MAGIC, RecordedCommand3d, RecordingLimits, STREAM_RECORDING_MAGIC, StreamChunkConfig,
    StreamingRecordingReader, StreamingWorldRecorder3d, WorldRecorder3d, WorldReplayer3d,
};
use std::io::Cursor;

const DT: f32 = 1.0 / 60.0;

fn build_scene() -> Result<(World3d, BodyId), PhysicsError> {
    let mut world = World3d::new();
    let floor = world.create_body(BodyDesc3d::static_at(Vec3::new(0.0, -0.5, 0.0)))?;
    world.attach_shape(
        floor,
        ShapeDesc3d::new(Shape3d::Box(Box3d::try_new(Vec3::new(12.0, 0.5, 12.0))?)),
    )?;
    let crate_id = world.create_body(BodyDesc3d::dynamic_at(Vec3::new(0.0, 1.2, 0.0)))?;
    world.attach_shape(
        crate_id,
        ShapeDesc3d::new(Shape3d::Box(Box3d::try_new(Vec3::splat(0.45))?)),
    )?;
    Ok((world, crate_id))
}

fn main() -> Result<(), PhysicsError> {
    // 1. Sparse-keyframe `BARYXREC` v1 archive with commands, `BXLZ` compression & step profiles.
    let (mut world, crate_id) = build_scene()?;
    let mut recorder = WorldRecorder3d::try_new(DT, "netcode-demo")?
        .with_keyframe_interval(15)
        .with_profile_capture(true)
        .with_compression(true);
    recorder.record_keyframe(&world, Some("initial state"))?;

    // 2. Parallel `BARYXSTR` v1 chunked streaming writer on an in-memory cursor.
    let (mut stream_world, stream_crate) = build_scene()?;
    let mut stream_rec = StreamingWorldRecorder3d::try_new(
        Vec::new(),
        DT,
        "stream-demo",
        StreamChunkConfig {
            frames_per_chunk: 16,
            compress: true,
            ..Default::default()
        },
    )
    .map_err(|_| PhysicsError::BinaryMalformed)?
    .with_keyframe_interval(15)
    .with_profile_capture(true);
    stream_rec
        .record_frame(&stream_world, &[], Some("initial state"))
        .map_err(|_| PhysicsError::BinaryMalformed)?;

    // 3. `DeltaEncoder3d` / `DeltaDecoder3d` (`BARYXDLT` v1) live peer sync.
    let mut encoder = DeltaEncoder3d::try_new(DeltaQuantConfig::default())?;
    let decoder = DeltaDecoder3d::new();
    let mut client = World3d::new();
    let mut bootstrap = Vec::new();
    world.encode_binary_state(&mut bootstrap)?;
    client.decode_binary_state(&bootstrap)?;
    encoder.sync_baseline(&world);

    let mut motion_packet_bytes = 0usize;
    let mut target_digest_tick_37 = [0u8; 32];

    for tick in 1..=45u64 {
        let cmds = if tick == 20 {
            vec![RecordedCommand3d::ApplyImpulse {
                body_id: crate_id,
                impulse: Vec3::new(3.5, 1.5, -1.0),
            }]
        } else {
            Vec::new()
        };
        let note = (tick == 20).then_some("lateral kick");
        recorder.step_and_record(&mut world, &cmds, note)?;

        let stream_cmds = if tick == 20 {
            vec![RecordedCommand3d::ApplyImpulse {
                body_id: stream_crate,
                impulse: Vec3::new(3.5, 1.5, -1.0),
            }]
        } else {
            Vec::new()
        };
        stream_rec
            .step_and_record(&mut stream_world, &stream_cmds, note)
            .map_err(|_| PhysicsError::BinaryMalformed)?;

        // Encode quantized motion delta and apply to client peer.
        let mut wire = Vec::new();
        let dframe = encoder.encode_delta(&world, &mut wire)?;
        assert_eq!(&wire[..8], DELTA_MAGIC);
        if tick == 20 {
            motion_packet_bytes = wire.len();
            assert!(!dframe.bodies.is_empty());
        }
        decoder.apply_delta(&mut client, &wire)?;

        if tick == 37 {
            target_digest_tick_37 = world.state_digest(DigestMode::ExactInternal)?;
        }
    }

    // Verify client stayed tightly synced to the quantized server pose.
    let srv_p = world.body_transform(crate_id).unwrap().p;
    let cli_p = client.body_transform(crate_id).unwrap().p;
    assert!(
        (srv_p - cli_p).length() < 1.0e-3,
        "client delta sync should track server pose within 1 mm"
    );

    // Put the dynamic body to sleep, replicate the sleep transition, and confirm the next
    // sleeping tick drops to an exact 92-byte header-only `BARYXDLT` packet!
    world.set_body_sleeping(crate_id, true)?;
    world.step(DT)?;
    let mut sleep_transition = Vec::new();
    encoder.encode_delta(&world, &mut sleep_transition)?;
    decoder.apply_delta(&mut client, &sleep_transition)?;

    world.step(DT)?;
    let mut idle_wire = Vec::new();
    let idle_frame = encoder.encode_delta(&world, &mut idle_wire)?;
    assert!(idle_frame.bodies.is_empty() && idle_frame.removed_bodies.is_empty());
    assert_eq!(idle_wire.len(), DELTA_HEADER_LEN);
    assert_eq!(DELTA_HEADER_LEN, 92);

    // Random-seek into the `BXLZ`-compressed `BARYXREC` v1 archive and prove 0-bit parity at tick 37.
    let rec_compressed = recorder.to_bytes()?;
    let rec_uncompressed = recorder.clone().with_compression(false).to_bytes()?;
    assert_eq!(&rec_compressed[..8], RECORDING_MAGIC);
    assert!(
        rec_compressed.len() < rec_uncompressed.len(),
        "BXLZ compression should shrink sparse recording archive"
    );
    let replayer = WorldReplayer3d::from_bytes(&rec_compressed)?;
    let idx_37 = replayer.find_tick(37).expect("tick 37 present");
    assert!(replayer.frame(idx_37).unwrap().profile.is_some());
    let mut seek_world = World3d::new();
    let restored_tick = replayer.restore_frame(idx_37, &mut seek_world)?;
    assert_eq!(restored_tick, 37);
    assert_eq!(
        seek_world.state_digest(DigestMode::ExactInternal)?,
        target_digest_tick_37
    );

    // Finish & stream-read the `BARYXSTR` v1 chunked recording lazily.
    let stream_bytes = stream_rec
        .finish()
        .map_err(|_| PhysicsError::BinaryMalformed)?;
    assert_eq!(&stream_bytes[..8], STREAM_RECORDING_MAGIC);
    let mut stream_reader =
        StreamingRecordingReader::new(Cursor::new(&stream_bytes), RecordingLimits::default())
            .map_err(|_| PhysicsError::BinaryMalformed)?;
    let mut streamed_frames = 0usize;
    while let Some(_frame) = stream_reader
        .next_frame()
        .map_err(|_| PhysicsError::BinaryMalformed)?
    {
        streamed_frames += 1;
    }
    assert_eq!(streamed_frames, 46);

    // 4. Capture a deterministic `LiveInspectorFrame`, verify `BARYXLI1` binary + JSON v1
    //    round-trips, and test the non-blocking WebSocket broadcaster.
    let live_frame = capture_live_frame_3d(&world, "live-inspector", DT)?;
    assert_eq!(live_frame.v, LIVE_INSPECTOR_PROTOCOL_VERSION);
    assert_eq!(live_frame.dim, 3);
    let json = live_frame.to_json();
    assert!(json.contains("\"v\":1") && json.contains("\"bodies\":["));

    let mut live_bin = Vec::new();
    live_frame.write_binary(None, &mut live_bin)?;
    assert_eq!(&live_bin[..8], LIVE_INSPECTOR_BINARY_MAGIC);
    let mut session = LiveInspectorSession::new();
    let decoded = session.ingest_binary(&live_bin)?;
    assert_eq!(decoded.tick, live_frame.tick);
    assert_eq!(decoded.bodies.len(), live_frame.bodies.len());
    assert_eq!(decoded.digest, live_frame.digest);

    let mut server =
        LiveInspectorServer::bind("127.0.0.1:0").map_err(|_| PhysicsError::InvalidParameter)?;
    let bound_port = server
        .local_addr()
        .map_err(|_| PhysicsError::InvalidParameter)?
        .port();
    let _ = server.accept_pending();
    let sent_clients = server.broadcast_frame(&live_frame);

    println!(
        "baryxrec_raw={}B baryxrec_bxlz={}B seek_tick={restored_tick} (0-bit exact) | baryxstr={}B ({streamed_frames} frames) | baryxdlt_motion={motion_packet_bytes}B baryxdlt_sleep={}B | live_bin={}B live_json={}B ws_port={bound_port} clients={sent_clients}",
        rec_uncompressed.len(),
        rec_compressed.len(),
        stream_bytes.len(),
        idle_wire.len(),
        live_bin.len(),
        json.len(),
    );
    Ok(())
}
