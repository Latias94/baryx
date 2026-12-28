use super::archive::encode_frame_into;
use super::stream::{
    build_stream_chunk_bytes, build_stream_footer_bytes, build_stream_header_bytes,
};
use super::*;
use crate::binary::{BinaryWriter, WorldKind};
use crate::error::{BinaryLimitKind, PhysicsError};
use alloc::{string::ToString, vec, vec::Vec};

#[test]
fn custom_count_flag_matches_nonzero_profile_field() {
    let mut frame = [0u8; 105];
    frame[40] = 0x08;

    let decode = |bytes: &[u8]| {
        archive::decode_frame_ref(
            &mut crate::binary::BinaryReader::new(bytes),
            RecordingLimits::default(),
            &mut None,
        )
        .map(|f| f.profile.unwrap().custom_constraint_count)
    };
    assert_eq!(decode(&frame), Ok(0));
    frame[93] = 7;
    assert_eq!(decode(&frame), Err(PhysicsError::BinaryMalformed));
    frame[40] = 0x18;
    assert_eq!(decode(&frame), Ok(7));
    frame[93] = 0;
    assert_eq!(decode(&frame), Err(PhysicsError::BinaryMalformed));
    frame[40] = 0x10;
    assert_eq!(decode(&frame), Err(PhysicsError::BinaryMalformed));
}

#[test]
fn roundtrip_v1_and_divergence_scan() {
    let rec_a = RecordingArchive {
        world_kind: WorldKind::World3d,
        fixed_dt: 1.0 / 60.0,
        label: "peer-a".to_string(),
        frames: vec![
            RecordingFrame {
                tick: 0,
                digest: [0x11; 32],
                world_state: Some(vec![1, 2, 3, 4]),
                note: Some("init".to_string()),
                commands: None,
                profile: None,
            },
            RecordingFrame {
                tick: 1,
                digest: [0x22; 32],
                world_state: None,
                note: None,
                commands: None,
                profile: None,
            },
        ],
    };
    let mut bytes_a = Vec::new();
    encode_recording(&rec_a, &mut bytes_a).unwrap();

    let dec_a = decode_recording(&bytes_a, RecordingLimits::default()).unwrap();
    assert_eq!(dec_a.header.schema_major, RECORDING_SCHEMA_MAJOR);
    assert_eq!(dec_a.header.flags, 0);
    assert_eq!(dec_a.label, "peer-a");
    assert_eq!(dec_a.header.world_kind, WorldKind::World3d);
    assert_eq!(dec_a.frames.len(), 2);
    assert_eq!(dec_a.frames[0].world_state, Some(&[1, 2, 3, 4][..]));
    assert_eq!(dec_a.frames[0].note, Some("init"));
    assert_eq!(dec_a.frames[0].commands, None);
    assert_eq!(dec_a.frames[0].profile, None);
    assert_eq!(dec_a.nearest_keyframe_at_or_before(1), Some(0));
    assert_eq!(find_first_divergence(&dec_a, &dec_a), None);

    let mut rec_b = rec_a.clone();
    rec_b.label = "peer-b".to_string();
    rec_b.frames[1].digest[31] ^= 1;
    let mut bytes_b = Vec::new();
    encode_recording(&rec_b, &mut bytes_b).unwrap();
    let dec_b = decode_recording(&bytes_b, RecordingLimits::default()).unwrap();
    assert_eq!(
        find_first_divergence(&dec_a, &dec_b),
        Some(RecordingDivergence::DigestMismatch {
            frame_index: 1,
            tick: 1,
            digest_a: [0x22; 32],
            digest_b: rec_b.frames[1].digest,
        })
    );

    // Corrupting any payload byte trips BLAKE3 checksum.
    let mut tampered = bytes_a.clone();
    let last = tampered.len() - 1;
    tampered[last] ^= 0x80;
    assert_eq!(
        decode_recording(&tampered, RecordingLimits::default()),
        Err(PhysicsError::BinaryChecksum)
    );
}

#[test]
fn roundtrip_v1_with_commands_profile_and_compression() {
    let profile = RecordingStepProfile {
        broadphase_us: 120,
        narrowphase_us: 240,
        solver_us: 510,
        total_us: 900,
        body_count: 64,
        awake_count: 40,
        sleeping_count: 20,
        contact_count: 96,
        joint_count: 12,
        custom_constraint_count: 1,
        max_penetration_m: 0.0025,
        max_contact_impulse: 14.75,
    };
    let mut frames = Vec::new();
    for tick in 0..32u64 {
        frames.push(RecordingFrame {
            tick,
            digest: [tick as u8; 32],
            world_state: (tick % 16 == 0).then(|| vec![0xAA; 512]),
            note: Some("tick".to_string()),
            commands: Some(vec![1, 2, 3, tick as u8]),
            profile: Some(profile),
        });
    }
    let archive = RecordingArchive {
        world_kind: WorldKind::World2d,
        fixed_dt: 1.0 / 60.0,
        label: "v1-full-peer".to_string(),
        frames,
    };

    let mut raw_bytes = Vec::new();
    encode_recording(&archive, &mut raw_bytes).unwrap();
    let dec_raw = decode_recording(&raw_bytes, RecordingLimits::default()).unwrap();
    assert_eq!(dec_raw.header.schema_major, RECORDING_SCHEMA_MAJOR);
    assert_eq!(dec_raw.header.schema_minor, RECORDING_SCHEMA_MINOR);
    assert_eq!(
        dec_raw.header.flags,
        RECORDING_FLAG_HAS_COMMANDS | RECORDING_FLAG_HAS_PROFILES
    );
    assert_eq!(dec_raw.frames[5].commands, Some(&[1, 2, 3, 5][..]));
    assert_eq!(dec_raw.frames[5].profile, Some(profile));

    let mut comp_bytes = Vec::new();
    encode_recording_with_options(
        &archive,
        RecordingEncodeOptions { compress: true },
        &mut comp_bytes,
    )
    .unwrap();
    assert!(comp_bytes.len() < raw_bytes.len());
    assert_eq!(
        decode_recording(&comp_bytes, RecordingLimits::default()),
        Err(PhysicsError::BinaryCapabilityMissing)
    );
    let dec_comp = decode_recording_owned(&comp_bytes, RecordingLimits::default()).unwrap();
    assert_eq!(dec_comp.header.schema_major, RECORDING_SCHEMA_MAJOR);
    assert_eq!(dec_comp.header.schema_minor, RECORDING_SCHEMA_MINOR);
    assert_eq!(
        dec_comp.header.flags,
        RECORDING_FLAG_COMPRESSED | RECORDING_FLAG_HAS_COMMANDS | RECORDING_FLAG_HAS_PROFILES
    );
    assert_eq!(dec_comp.archive, archive);

    // Schema major 2 (and any non-1.0 version) must be rejected with BinarySchema.
    let mut bad_major = raw_bytes.clone();
    bad_major[8..10].copy_from_slice(&2u16.to_le_bytes());
    assert_eq!(
        decode_recording(&bad_major, RecordingLimits::default()),
        Err(PhysicsError::BinarySchema)
    );
    assert_eq!(
        decode_recording_owned(&bad_major, RecordingLimits::default()),
        Err(PhysicsError::BinarySchema)
    );

    // Unknown header flag bits must be rejected with BinarySchema.
    let mut bad_flags = raw_bytes.clone();
    bad_flags[13..17].copy_from_slice(&(1u32 << 31).to_le_bytes());
    assert_eq!(
        decode_recording(&bad_flags, RecordingLimits::default()),
        Err(PhysicsError::BinarySchema)
    );

    // Mismatched HAS_COMMANDS/HAS_PROFILES flag vs frame contents must be rejected.
    let plain = RecordingArchive {
        world_kind: WorldKind::World2d,
        fixed_dt: 1.0 / 60.0,
        label: "plain".to_string(),
        frames: vec![RecordingFrame::new(0, [0x42; 32])],
    };
    let mut mismatched = Vec::new();
    encode_recording(&plain, &mut mismatched).unwrap();
    mismatched[13..17].copy_from_slice(&RECORDING_FLAG_HAS_COMMANDS.to_le_bytes());
    let mut h = blake3::Hasher::new();
    h.update(&mismatched[..37]);
    h.update(&mismatched[HEADER_LEN..]);
    mismatched[37..HEADER_LEN].copy_from_slice(h.finalize().as_bytes());
    assert_eq!(
        decode_recording(&mismatched, RecordingLimits::default()),
        Err(PhysicsError::BinaryMalformed)
    );
}

#[test]
fn chunked_no_std_stream_roundtrip_and_tamper_rejection() {
    let mut writer = ChunkedRecordingWriter::try_new(
        WorldKind::World3d,
        1.0 / 60.0,
        "chunk-stream",
        StreamChunkConfig {
            frames_per_chunk: 4,
            max_chunk_bytes: 1 << 20,
            compress: true,
        },
    )
    .unwrap();
    for tick in 0..10u64 {
        writer
            .push_frame(RecordingFrame {
                tick,
                digest: [tick as u8; 32],
                world_state: (tick % 5 == 0).then(|| vec![0x55; 256]),
                note: Some("stream".to_string()),
                commands: Some(vec![7, 8, tick as u8]),
                profile: Some(RecordingStepProfile::default()),
            })
            .unwrap();
    }
    let bytes = writer.finish().unwrap();
    let decoded = decode_recording_owned(&bytes, RecordingLimits::default()).unwrap();
    assert_eq!(decoded.header.schema_major, RECORDING_SCHEMA_MAJOR);
    assert_eq!(decoded.header.schema_minor, RECORDING_SCHEMA_MINOR);
    assert_eq!(decoded.archive.frames.len(), 10);
    assert_eq!(decoded.archive.label, "chunk-stream");

    // Schema major 2 must be rejected for BARYXSTR streams.
    let mut bad_major = bytes.clone();
    bad_major[8..10].copy_from_slice(&2u16.to_le_bytes());
    assert_eq!(
        ChunkedRecordingDecoder::new(&bad_major, RecordingLimits::default()).unwrap_err(),
        PhysicsError::BinarySchema
    );
    assert_eq!(
        decode_recording_owned(&bad_major, RecordingLimits::default()),
        Err(PhysicsError::BinarySchema)
    );

    // Flip a byte inside chunk payload -> checksum failure.
    let mut tampered = bytes.clone();
    let mid = tampered.len() / 2;
    tampered[mid] ^= 0x01;
    assert!(decode_recording_owned(&tampered, RecordingLimits::default()).is_err());

    // Truncate EOS footer -> malformed.
    assert_eq!(
        decode_recording_owned(&bytes[..bytes.len() - 5], RecordingLimits::default()),
        Err(PhysicsError::BinaryMalformed)
    );
}

#[cfg(feature = "std")]
#[test]
fn std_streaming_reader_writer_roundtrip() {
    let mut sink = Vec::new();
    let mut w = StreamingRecordingWriter::try_new(
        &mut sink,
        WorldKind::World2d,
        1.0 / 60.0,
        "std-stream",
        StreamChunkConfig {
            frames_per_chunk: 3,
            max_chunk_bytes: 1 << 20,
            compress: true,
        },
    )
    .unwrap();
    for tick in 0..8u64 {
        w.write_frame(RecordingFrame {
            tick,
            digest: [tick as u8; 32],
            world_state: None,
            note: None,
            commands: Some(vec![tick as u8; 8]),
            profile: None,
        })
        .unwrap();
    }
    w.finish().unwrap();

    let mut reader =
        StreamingRecordingReader::new(std::io::Cursor::new(&sink), RecordingLimits::default())
            .unwrap();
    assert_eq!(reader.header().schema_major, RECORDING_SCHEMA_MAJOR);
    assert_eq!(reader.header().schema_minor, RECORDING_SCHEMA_MINOR);
    let mut count = 0u64;
    while let Some(frame) = reader.next_frame().unwrap() {
        assert_eq!(frame.tick, count);
        assert_eq!(frame.commands.as_deref(), Some(&[count as u8; 8][..]));
        count += 1;
    }
    assert_eq!(count, 8);

    // Schema major 2 must be rejected with BinarySchema.
    let mut bad_major = sink.clone();
    bad_major[8..10].copy_from_slice(&2u16.to_le_bytes());
    assert!(matches!(
        StreamingRecordingReader::new(std::io::Cursor::new(&bad_major), RecordingLimits::default()),
        Err(StreamingRecordingError::Physics(PhysicsError::BinarySchema))
    ));
}

#[test]
fn baryxstr_cumulative_decompressed_budget_rejects_multi_chunk_bomb() {
    // Construct 4 highly-compressible chunks (~4 KiB logical each = ~16 KiB total)
    // whose compressed wire size is tiny (< 1 KiB total), then decode with a 10 KiB
    // max_total_bytes budget: each individual chunk fits, but cumulative bytes exceed it.
    let mut writer = ChunkedRecordingWriter::try_new(
        WorldKind::World2d,
        1.0 / 60.0,
        "bomb",
        StreamChunkConfig {
            frames_per_chunk: 1,
            max_chunk_bytes: 1 << 20,
            compress: true,
        },
    )
    .unwrap();
    for tick in 0..4u64 {
        writer
            .push_frame(RecordingFrame {
                tick,
                digest: [tick as u8; 32],
                world_state: Some(vec![0xAB; 4096]),
                note: None,
                commands: None,
                profile: None,
            })
            .unwrap();
    }
    let wire = writer.finish().unwrap();
    assert!(
        wire.len() < 1024,
        "wire size {} should be small",
        wire.len()
    );

    let tight = RecordingLimits {
        max_frames: 64,
        max_total_bytes: 10_000,
        ..RecordingLimits::default()
    };
    assert_eq!(
        ChunkedRecordingDecoder::decode_all(&wire, tight),
        Err(PhysicsError::BinaryLimitExceeded {
            kind: BinaryLimitKind::TotalBytes,
            limit: 10_000,
            requested: 3 * (41 + 8 + 4096)
        })
    );

    #[cfg(feature = "std")]
    {
        let res = StreamingRecordingReader::new(std::io::Cursor::new(&wire), tight)
            .and_then(|r| r.read_all());
        assert!(matches!(
            res,
            Err(StreamingRecordingError::Physics(
                PhysicsError::BinaryLimitExceeded {
                    kind: BinaryLimitKind::TotalBytes,
                    limit: 10_000,
                    requested: 12_435
                }
            ))
        ));
    }
}

#[test]
fn baryxstr_chunk_flags_mismatch_and_mid_chunk_error_never_leak_frames() {
    // 1. Header declares uncompressed (flags = 0), but chunk declares compressed flag.
    let (header_bytes, header_csum) =
        build_stream_header_bytes(WorldKind::World2d, 1.0 / 60.0, "flag-mismatch", false).unwrap();
    let f0 = RecordingFrame::new(0, [0x11; 32]);
    let (chunk_bytes, chunk_csum) = build_stream_chunk_bytes(0, &[f0], true).unwrap();
    let mut chain = blake3::Hasher::new();
    chain.update(&header_csum);
    chain.update(&chunk_csum);
    let footer = build_stream_footer_bytes(1, 1, chain);
    let mut mismatch_stream = Vec::new();
    mismatch_stream.extend_from_slice(&header_bytes);
    mismatch_stream.extend_from_slice(&chunk_bytes);
    mismatch_stream.extend_from_slice(&footer);

    assert_eq!(
        ChunkedRecordingDecoder::decode_all(&mismatch_stream, RecordingLimits::default()),
        Err(PhysicsError::BinaryMalformed)
    );
    #[cfg(feature = "std")]
    {
        let res = StreamingRecordingReader::new(
            std::io::Cursor::new(&mismatch_stream),
            RecordingLimits::default(),
        )
        .and_then(|r| r.read_all());
        assert!(matches!(
            res,
            Err(StreamingRecordingError::Physics(
                PhysicsError::BinaryMalformed
            ))
        ));
    }

    // 2. Mid-chunk error: frame 0 valid (tick=5), frame 1 invalid (non-monotonic tick=5)
    // in the same authenticated chunk -> next_frame() fails AND subsequent next_frame()
    // NEVER leaks frame 0!
    let (hdr2, hdr2_csum) =
        build_stream_header_bytes(WorldKind::World2d, 1.0 / 60.0, "mid-chunk", false).unwrap();
    let mut raw_chunk = Vec::new();
    {
        let mut w = BinaryWriter::new(&mut raw_chunk);
        encode_frame_into(&mut w, &RecordingFrame::new(5, [0xAA; 32])).unwrap();
        encode_frame_into(&mut w, &RecordingFrame::new(5, [0xBB; 32])).unwrap();
    }
    let mut prefix = [0u8; STREAM_CHUNK_PREFIX_LEN];
    prefix[0] = STREAM_TAG_CHUNK;
    prefix[1..5].copy_from_slice(&0u32.to_le_bytes());
    prefix[5..9].copy_from_slice(&0u32.to_le_bytes());
    prefix[9..13].copy_from_slice(&2u32.to_le_bytes());
    prefix[13..21].copy_from_slice(&(raw_chunk.len() as u64).to_le_bytes());
    let mut ch = blake3::Hasher::new();
    ch.update(STREAM_CHUNK_DOMAIN);
    ch.update(&prefix);
    ch.update(&raw_chunk);
    let ch_csum = *ch.finalize().as_bytes();
    let mut bad_chunk_stream = Vec::new();
    bad_chunk_stream.extend_from_slice(&hdr2);
    bad_chunk_stream.extend_from_slice(&prefix);
    bad_chunk_stream.extend_from_slice(&ch_csum);
    bad_chunk_stream.extend_from_slice(&raw_chunk);
    let mut chain2 = blake3::Hasher::new();
    chain2.update(&hdr2_csum);
    chain2.update(&ch_csum);
    bad_chunk_stream.extend_from_slice(&build_stream_footer_bytes(1, 2, chain2));

    let mut dec =
        ChunkedRecordingDecoder::new(&bad_chunk_stream, RecordingLimits::default()).unwrap();
    assert_eq!(dec.next_frame(), Err(PhysicsError::BinaryMalformed));
    // Subsequent call must stay poisoned and NEVER yield frame 0!
    assert_eq!(dec.next_frame(), Err(PhysicsError::BinaryMalformed));

    #[cfg(feature = "std")]
    {
        let mut sr = StreamingRecordingReader::new(
            std::io::Cursor::new(&bad_chunk_stream),
            RecordingLimits::default(),
        )
        .unwrap();
        assert!(matches!(
            sr.next_frame(),
            Err(StreamingRecordingError::Physics(
                PhysicsError::BinaryMalformed
            ))
        ));
        assert!(matches!(
            sr.next_frame(),
            Err(StreamingRecordingError::Physics(
                PhysicsError::BinaryMalformed
            ))
        ));
    }
}

#[cfg(feature = "std")]
#[test]
fn streaming_reader_truncated_250mib_wire_len_fails_without_oom_and_retries_eintr() {
    // 1. Forge a valid header followed by a chunk claiming wire_len = 250 MiB, then EOF.
    //    Default limits allow 256 MiB, so upfront resize(250 MiB) would allocate 250 MiB;
    //    bounded chunked reads allocate <= 64 KiB and fail cleanly with BinaryMalformed.
    let (hdr, _) =
        build_stream_header_bytes(WorldKind::World3d, 1.0 / 60.0, "huge-trunc", false).unwrap();
    let mut prefix = [0u8; STREAM_CHUNK_PREFIX_LEN];
    prefix[0] = STREAM_TAG_CHUNK;
    prefix[1..5].copy_from_slice(&0u32.to_le_bytes());
    prefix[5..9].copy_from_slice(&0u32.to_le_bytes());
    prefix[9..13].copy_from_slice(&1u32.to_le_bytes());
    let claimed: u64 = 250 << 20;
    prefix[13..21].copy_from_slice(&claimed.to_le_bytes());
    let mut forged = Vec::new();
    forged.extend_from_slice(&hdr);
    forged.extend_from_slice(&prefix);
    forged.extend_from_slice(&[0u8; 32]); // checksum placeholder, then immediate EOF

    let mut reader =
        StreamingRecordingReader::new(std::io::Cursor::new(&forged), RecordingLimits::default())
            .unwrap();
    assert!(matches!(
        reader.next_frame(),
        Err(StreamingRecordingError::Physics(
            PhysicsError::BinaryMalformed
        ))
    ));

    // 2. Reader that injects EINTR right before EOF probe after EOS footer succeeds!
    struct EintrAtEofReader {
        data: Vec<u8>,
        pos: usize,
        eintr_injected: bool,
    }
    impl std::io::Read for EintrAtEofReader {
        fn read(&mut self, buf: &mut [u8]) -> std::io::Result<usize> {
            if self.pos >= self.data.len() {
                if !self.eintr_injected {
                    self.eintr_injected = true;
                    return Err(std::io::Error::new(
                        std::io::ErrorKind::Interrupted,
                        "simulated EINTR",
                    ));
                }
                return Ok(0);
            }
            let n = buf.len().min(self.data.len() - self.pos);
            buf[..n].copy_from_slice(&self.data[self.pos..self.pos + n]);
            self.pos += n;
            Ok(n)
        }
    }

    let mut sink = Vec::new();
    let mut w = StreamingRecordingWriter::try_new(
        &mut sink,
        WorldKind::World2d,
        1.0 / 60.0,
        "eintr",
        StreamChunkConfig::default(),
    )
    .unwrap();
    w.write_frame(RecordingFrame::new(0, [0x44; 32])).unwrap();
    w.finish().unwrap();

    let r = EintrAtEofReader {
        data: sink,
        pos: 0,
        eintr_injected: false,
    };
    let dec = StreamingRecordingReader::new(r, RecordingLimits::default())
        .unwrap()
        .read_all()
        .unwrap();
    assert_eq!(dec.archive.frames.len(), 1);
}

#[test]
fn encoding_reuses_reserved_output_and_rejects_invalid_frames_atomically() {
    let mut frame = RecordingFrame::new(5, [9; 32]);
    frame.world_state = Some(vec![1; 4096]);
    frame.commands = Some(vec![2; 128]);
    frame.note = Some("example".to_string());
    frame.profile = Some(RecordingStepProfile::default());
    let mut archive = RecordingArchive {
        world_kind: WorldKind::World2d,
        fixed_dt: 0.01,
        label: "test".to_string(),
        frames: vec![frame],
    };
    let mut out = Vec::with_capacity(16384);
    let ptr = out.as_ptr();
    for compress in [false, true] {
        let options = RecordingEncodeOptions { compress };
        encode_recording_with_options(&archive, options, &mut out).unwrap();
        assert_eq!(out.as_ptr(), ptr);
        let before = out.clone();
        archive.frames.push(RecordingFrame::new(4, [0; 32]));
        assert_eq!(
            encode_recording_with_options(&archive, options, &mut out),
            Err(PhysicsError::InvalidParameter)
        );
        assert_eq!(out, before);
        archive.frames.pop();
        assert_eq!(
            decode_recording_owned(&out, RecordingLimits::default())
                .unwrap()
                .archive,
            archive
        );
    }
    crate::binary::compress::compress_block(&[7; 1024], &mut out).unwrap();
    assert_eq!(out.as_ptr(), ptr);
    assert_eq!(
        out,
        b"BXLZ\x00\x04\x00\x00\x00\x00\x00\x00\x00\x07\xbf\xbc\x03\x00"
    );
}

#[cfg(feature = "std")]
#[test]
fn stream_adapters_agree_on_bytes_and_truncated_records() {
    for compress in [false, true] {
        let config = StreamChunkConfig {
            compress,
            frames_per_chunk: 3,
            max_chunk_bytes: 150,
        };
        let mut memory =
            ChunkedRecordingWriter::try_new(WorldKind::World3d, 0.01, "peer", config).unwrap();
        let mut io =
            StreamingRecordingWriter::try_new(Vec::new(), WorldKind::World3d, 0.01, "peer", config)
                .unwrap();
        for tick in 0..7 {
            let mut frame = RecordingFrame::new(tick, [tick as u8; 32]);
            frame.note = Some("note".to_string());
            memory.push_frame(frame.clone()).unwrap();
            io.write_frame(frame).unwrap();
        }
        let wire = memory.finish().unwrap();
        assert_eq!(wire, io.finish().unwrap());
        let limits = RecordingLimits::default();
        for end in 0..wire.len() {
            let partial = &wire[..end];
            let slice_error = ChunkedRecordingDecoder::decode_all(partial, limits).unwrap_err();
            let err = StreamingRecordingReader::new(partial, limits)
                .and_then(|r| r.read_all())
                .unwrap_err();
            assert!(matches!(err, StreamingRecordingError::Physics(e) if e == slice_error));
        }
    }
}
