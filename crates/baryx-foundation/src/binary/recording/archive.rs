use super::{
    ChunkedRecordingDecoder, DecodedRecording, FRAME_FLAG_COMMANDS, FRAME_FLAG_CUSTOM_COUNT,
    FRAME_FLAG_NOTE, FRAME_FLAG_PROFILE, FRAME_FLAG_WORLD_STATE, HEADER_LEN, KNOWN_FLAGS,
    KNOWN_FRAME_FLAGS, MAX_COMMAND_BYTES_PER_FRAME, MAX_LABEL_BYTES, MAX_NOTE_BYTES,
    MAX_RECORDING_DT, MIN_RECORDING_DT, RECORDING_FLAG_COMPRESSED, RECORDING_FLAG_HAS_COMMANDS,
    RECORDING_FLAG_HAS_PROFILES, RECORDING_MAGIC, RECORDING_SCHEMA_MAJOR, RECORDING_SCHEMA_MINOR,
    RecordingArchive, RecordingArchiveRef, RecordingEncodeOptions, RecordingFrame,
    RecordingFrameRef, RecordingHeader, RecordingLimits, RecordingStepProfile,
    STREAM_RECORDING_MAGIC, canonical_f32_bits,
};
use crate::{
    binary::{
        BinaryReader, BinaryWriter, WorldKind, check_limit,
        compress::{decoded_len, decompress_block, encode_block, encoded_bound},
    },
    error::{BinaryLimitKind, PhysicsError},
};
use alloc::vec::Vec;

pub(super) fn validate_frame_for_encode(
    frame: &RecordingFrame,
    prev_tick: &mut Option<u64>,
) -> Result<(), PhysicsError> {
    if prev_tick.is_some_and(|prev| frame.tick <= prev) {
        return Err(PhysicsError::InvalidParameter);
    }
    *prev_tick = Some(frame.tick);
    if frame
        .note
        .as_ref()
        .is_some_and(|n| n.len() > MAX_NOTE_BYTES)
    {
        return Err(PhysicsError::InvalidParameter);
    }
    if frame
        .commands
        .as_ref()
        .is_some_and(|c| c.len() > MAX_COMMAND_BYTES_PER_FRAME)
    {
        return Err(PhysicsError::CapacityExceeded);
    }
    if let Some(profile) = &frame.profile {
        profile.validate()?;
    }
    Ok(())
}

pub(super) fn encode_frame_into(
    w: &mut BinaryWriter<'_>,
    frame: &RecordingFrame,
) -> Result<(), PhysicsError> {
    w.u64(frame.tick)?;
    w.bytes(&frame.digest)?;
    let mut flags = 0u8;
    if frame.world_state.is_some() {
        flags |= FRAME_FLAG_WORLD_STATE;
    }
    if frame.note.is_some() {
        flags |= FRAME_FLAG_NOTE;
    }
    if frame.commands.is_some() {
        flags |= FRAME_FLAG_COMMANDS;
    }
    if let Some(profile) = &frame.profile {
        flags |= FRAME_FLAG_PROFILE;
        if profile.custom_constraint_count != 0 {
            flags |= FRAME_FLAG_CUSTOM_COUNT;
        }
    }
    w.u8(flags)?;
    if let Some(state) = &frame.world_state {
        w.u64(state.len() as u64)?;
        w.bytes(state)?;
    }
    if let Some(note) = &frame.note {
        w.u32(note.len() as u32)?;
        w.bytes(note.as_bytes())?;
    }
    if let Some(cmds) = &frame.commands {
        w.u32(cmds.len() as u32)?;
        w.bytes(cmds)?;
    }
    if let Some(profile) = &frame.profile {
        profile.encode(w)?;
    }
    Ok(())
}

pub(super) fn decode_frame_ref<'a>(
    p: &mut BinaryReader<'a>,
    limits: RecordingLimits,
    prev_tick: &mut Option<u64>,
) -> Result<RecordingFrameRef<'a>, PhysicsError> {
    let tick = p.u64()?;
    if prev_tick.is_some_and(|prev| tick <= prev) {
        return Err(PhysicsError::BinaryMalformed);
    }
    *prev_tick = Some(tick);

    let digest: [u8; 32] = p
        .bytes(32)?
        .try_into()
        .map_err(|_| PhysicsError::BinaryMalformed)?;
    let fflags = p.u8()?;
    let custom_count = fflags & FRAME_FLAG_CUSTOM_COUNT != 0;
    if fflags & !KNOWN_FRAME_FLAGS != 0 || (custom_count && fflags & FRAME_FLAG_PROFILE == 0) {
        return Err(PhysicsError::BinaryMalformed);
    }
    let world_state = if fflags & FRAME_FLAG_WORLD_STATE != 0 {
        let state_len = usize::try_from(p.u64()?).map_err(|_| PhysicsError::CapacityExceeded)?;
        check_limit(
            BinaryLimitKind::TotalBytes,
            state_len,
            limits.binary_limits.max_total_bytes,
        )?;
        Some(p.bytes(state_len)?)
    } else {
        None
    };
    let note = if fflags & FRAME_FLAG_NOTE != 0 {
        let note_len = p.u32()? as usize;
        if note_len > MAX_NOTE_BYTES {
            return Err(PhysicsError::BinaryMalformed);
        }
        Some(core::str::from_utf8(p.bytes(note_len)?).map_err(|_| PhysicsError::BinaryMalformed)?)
    } else {
        None
    };
    let commands = if fflags & FRAME_FLAG_COMMANDS != 0 {
        let cmd_len = p.u32()? as usize;
        check_limit(
            BinaryLimitKind::CommandBytes,
            cmd_len,
            limits.max_command_bytes,
        )?;
        check_limit(BinaryLimitKind::TotalBytes, cmd_len, limits.max_total_bytes)?;
        Some(p.bytes(cmd_len)?)
    } else {
        None
    };
    let profile = if fflags & FRAME_FLAG_PROFILE != 0 {
        Some(RecordingStepProfile::decode(p, custom_count)?)
    } else {
        None
    };

    Ok(RecordingFrameRef {
        tick,
        digest,
        world_state,
        note,
        commands,
        profile,
    })
}

/// Encodes a [`RecordingArchive`] into a BLAKE3-authenticated `BARYXREC` v1.0 byte stream.
///
/// The destination buffer `out` is replaced atomically only after full validation succeeds.
pub fn encode_recording(archive: &RecordingArchive, out: &mut Vec<u8>) -> Result<(), PhysicsError> {
    encode_recording_with_options(archive, RecordingEncodeOptions::default(), out)
}

/// Encodes a [`RecordingArchive`] into a BLAKE3-authenticated `BARYXREC` v1.0 byte stream with
/// explicit options (such as deterministic `BXLZ` compression).
///
/// The destination buffer `out` is replaced atomically only after full validation succeeds.
pub fn encode_recording_with_options(
    archive: &RecordingArchive,
    options: RecordingEncodeOptions,
    out: &mut Vec<u8>,
) -> Result<(), PhysicsError> {
    if !archive.fixed_dt.is_finite() {
        return Err(PhysicsError::NonFinite);
    }
    if !(MIN_RECORDING_DT..=MAX_RECORDING_DT).contains(&archive.fixed_dt)
        || archive.label.len() > MAX_LABEL_BYTES
    {
        return Err(PhysicsError::InvalidParameter);
    }

    let mut has_commands = false;
    let mut has_profiles = false;
    let mut prev_tick: Option<u64> = None;
    for frame in &archive.frames {
        validate_frame_for_encode(frame, &mut prev_tick)?;
        has_commands |= frame.commands.is_some();
        has_profiles |= frame.profile.is_some();
    }

    let mut flags = 0u32;
    if options.compress {
        flags |= RECORDING_FLAG_COMPRESSED;
    }
    if has_commands {
        flags |= RECORDING_FLAG_HAS_COMMANDS;
    }
    if has_profiles {
        flags |= RECORDING_FLAG_HAS_PROFILES;
    }

    encode_payload(
        out,
        HEADER_LEN,
        Some(&archive.label),
        &archive.frames,
        options.compress,
    )?;
    let (header, payload) = out.split_at_mut(HEADER_LEN);
    let (bytes, checksum) = header.split_at_mut(37);
    bytes[..8].copy_from_slice(RECORDING_MAGIC);
    bytes[8..10].copy_from_slice(&RECORDING_SCHEMA_MAJOR.to_le_bytes());
    bytes[10..12].copy_from_slice(&RECORDING_SCHEMA_MINOR.to_le_bytes());
    bytes[12] = archive.world_kind as u8;
    bytes[13..17].copy_from_slice(&flags.to_le_bytes());
    bytes[17..21].copy_from_slice(&canonical_f32_bits(archive.fixed_dt).to_le_bytes());
    bytes[21..29].copy_from_slice(&(archive.frames.len() as u64).to_le_bytes());
    bytes[29..37].copy_from_slice(&(payload.len() as u64).to_le_bytes());
    let mut hasher = blake3::Hasher::new();
    hasher.update(bytes);
    hasher.update(payload);
    checksum.copy_from_slice(hasher.finalize().as_bytes());
    Ok(())
}

// The stream flush threshold historically excludes optional length prefixes.
pub(super) fn frame_estimate(frame: &RecordingFrame) -> usize {
    41usize
        .saturating_add(frame.world_state.as_ref().map_or(0, Vec::len))
        .saturating_add(frame.note.as_ref().map_or(0, |n| n.len()))
        .saturating_add(frame.commands.as_ref().map_or(0, Vec::len))
        .saturating_add(if frame.profile.is_some() {
            super::RECORDING_STEP_PROFILE_BYTES
        } else {
            0
        })
}

// All frames are validated before entry. Preflight every byte (including length
// prefixes) so BinaryWriter cannot grow the vector or reject a profile after
// replacing the old output. Only archives include a label in their payload.
pub(super) fn encode_payload(
    out: &mut Vec<u8>,
    header: usize,
    label: Option<&str>,
    frames: &[RecordingFrame],
    compress: bool,
) -> Result<(), PhysicsError> {
    let mut raw_len = label.map_or(0, |s| 4 + s.len());
    for frame in frames {
        let lengths = 8 * usize::from(frame.world_state.is_some())
            + 4 * usize::from(frame.note.is_some())
            + 4 * usize::from(frame.commands.is_some());
        raw_len = raw_len
            .checked_add(frame_estimate(frame))
            .and_then(|n| n.checked_add(lengths))
            .ok_or(PhysicsError::CapacityExceeded)?;
    }
    // BXLZ needs random access to the uncompressed bytes. Stage them in the
    // same allocation beyond the largest possible encoded block.
    let start = if compress {
        header
            .checked_add(encoded_bound(raw_len))
            .ok_or(PhysicsError::CapacityExceeded)?
    } else {
        header
    };
    let total = start
        .checked_add(raw_len)
        .ok_or(PhysicsError::CapacityExceeded)?;
    out.try_reserve(total.saturating_sub(out.len()))
        .map_err(|_| PhysicsError::CapacityExceeded)?;
    out.resize(start, 0);
    let mut w = BinaryWriter::new(out);
    if let Some(label) = label {
        w.u32(label.len() as u32)?;
        w.bytes(label.as_bytes())?;
    }
    for frame in frames {
        encode_frame_into(&mut w, frame)?;
    }
    debug_assert_eq!(out.len(), total);
    if compress {
        let (wire, raw) = out.split_at_mut(start);
        let mut cursor = header;
        encode_block(raw, |part| {
            wire[cursor..cursor + part.len()].copy_from_slice(part);
            cursor += part.len();
        });
        out.truncate(cursor);
    }
    Ok(())
}

fn validate_recording_header(
    bytes: &[u8],
    limits: RecordingLimits,
) -> Result<(RecordingHeader, &[u8]), PhysicsError> {
    check_limit(
        BinaryLimitKind::TotalBytes,
        bytes.len(),
        limits.max_total_bytes,
    )?;
    if bytes.len() < HEADER_LEN || &bytes[..8] != RECORDING_MAGIC {
        return Err(PhysicsError::BinaryMalformed);
    }

    let mut r = BinaryReader::new(bytes);
    if r.bytes(8)? != RECORDING_MAGIC {
        return Err(PhysicsError::BinaryMalformed);
    }
    let schema_major = r.u16()?;
    let schema_minor = r.u16()?;
    if schema_major != RECORDING_SCHEMA_MAJOR || schema_minor != RECORDING_SCHEMA_MINOR {
        return Err(PhysicsError::BinarySchema);
    }
    let world_kind = WorldKind::from_u8(r.u8()?)?;
    let flags = r.u32()?;
    if (flags & !KNOWN_FLAGS) != 0 {
        return Err(PhysicsError::BinarySchema);
    }
    let fixed_dt = r.finite_f32()?;
    if !(MIN_RECORDING_DT..=MAX_RECORDING_DT).contains(&fixed_dt) {
        return Err(PhysicsError::BinaryMalformed);
    }
    let frame_count_u64 = r.u64()?;
    let frame_count =
        usize::try_from(frame_count_u64).map_err(|_| PhysicsError::CapacityExceeded)?;
    check_limit(BinaryLimitKind::Frames, frame_count, limits.max_frames)?;
    let payload_len = usize::try_from(r.u64()?).map_err(|_| PhysicsError::CapacityExceeded)?;
    let checksum = r.bytes(32)?;
    if payload_len != bytes.len().saturating_sub(HEADER_LEN) {
        return Err(PhysicsError::BinaryMalformed);
    }

    let payload = &bytes[HEADER_LEN..];
    let mut hasher = blake3::Hasher::new();
    hasher.update(&bytes[..37]);
    hasher.update(payload);
    if hasher.finalize().as_bytes() != checksum {
        return Err(PhysicsError::BinaryChecksum);
    }

    Ok((
        RecordingHeader {
            schema_major,
            schema_minor,
            world_kind,
            flags,
            fixed_dt,
            frame_count: frame_count_u64,
        },
        payload,
    ))
}

fn parse_uncompressed_payload<'a>(
    header: RecordingHeader,
    payload: &'a [u8],
    limits: RecordingLimits,
) -> Result<RecordingArchiveRef<'a>, PhysicsError> {
    let frame_count =
        usize::try_from(header.frame_count).map_err(|_| PhysicsError::CapacityExceeded)?;

    let mut p = BinaryReader::new(payload);
    let label_len = p.u32()? as usize;
    if label_len > MAX_LABEL_BYTES {
        return Err(PhysicsError::BinaryMalformed);
    }
    let label =
        core::str::from_utf8(p.bytes(label_len)?).map_err(|_| PhysicsError::BinaryMalformed)?;

    // Every frame occupies at least 41 bytes (u64 tick + 32B digest + u8 flags).
    if frame_count > p.remaining() / 41 {
        return Err(PhysicsError::BinaryMalformed);
    }
    let mut frames = Vec::new();
    frames
        .try_reserve(frame_count)
        .map_err(|_| PhysicsError::CapacityExceeded)?;

    let mut prev_tick: Option<u64> = None;
    let mut any_commands = false;
    let mut any_profiles = false;
    for _ in 0..frame_count {
        let frame = decode_frame_ref(&mut p, limits, &mut prev_tick)?;
        any_commands |= frame.commands.is_some();
        any_profiles |= frame.profile.is_some();
        frames.push(frame);
    }
    if p.remaining() != 0 {
        return Err(PhysicsError::BinaryMalformed);
    }
    let header_has_cmds = (header.flags & RECORDING_FLAG_HAS_COMMANDS) != 0;
    let header_has_profs = (header.flags & RECORDING_FLAG_HAS_PROFILES) != 0;
    if header_has_cmds != any_commands || header_has_profs != any_profiles {
        return Err(PhysicsError::BinaryMalformed);
    }

    Ok(RecordingArchiveRef {
        header,
        label,
        frames,
    })
}

/// Validates and decodes an uncompressed `BARYXREC` v1 byte stream into zero-copy frame views.
///
/// For compressed `BARYXREC` v1 archives (`RECORDING_FLAG_COMPRESSED`) or `BARYXSTR` v1 streaming
/// archives, use [`decode_recording_owned`] (this zero-copy decoder returns
/// [`PhysicsError::BinaryCapabilityMissing`] for compressed blobs).
pub fn decode_recording<'a>(
    bytes: &'a [u8],
    limits: RecordingLimits,
) -> Result<RecordingArchiveRef<'a>, PhysicsError> {
    let (header, payload) = validate_recording_header(bytes, limits)?;
    if (header.flags & RECORDING_FLAG_COMPRESSED) != 0 {
        return Err(PhysicsError::BinaryCapabilityMissing);
    }
    parse_uncompressed_payload(header, payload, limits)
}

// Charge the full logical stream, including previous chunks, before allocation.
pub(super) fn decompress_recording(
    input: &[u8],
    used: usize,
    limit: usize,
    out: &mut Vec<u8>,
) -> Result<(), PhysicsError> {
    let requested = used
        .checked_add(decoded_len(input)?)
        .ok_or(PhysicsError::CapacityExceeded)?;
    check_limit(BinaryLimitKind::TotalBytes, requested, limit)?;
    decompress_block(input, limit.saturating_sub(used), out)
}

/// Validates and decodes any `BARYXREC` v1 (uncompressed or `BXLZ`-compressed) or
/// `BARYXSTR` v1 chunked streaming archive into an owned [`DecodedRecording`].
pub fn decode_recording_owned(
    bytes: &[u8],
    limits: RecordingLimits,
) -> Result<DecodedRecording, PhysicsError> {
    if bytes.len() >= 8 && &bytes[..8] == STREAM_RECORDING_MAGIC {
        return ChunkedRecordingDecoder::decode_all(bytes, limits);
    }
    let (header, payload) = validate_recording_header(bytes, limits)?;
    if (header.flags & RECORDING_FLAG_COMPRESSED) != 0 {
        let mut decompressed = Vec::new();
        decompress_recording(payload, 0, limits.max_total_bytes, &mut decompressed)?;
        let borrowed = parse_uncompressed_payload(header, &decompressed, limits)?;
        Ok(borrowed.to_owned())
    } else {
        let borrowed = parse_uncompressed_payload(header, payload, limits)?;
        Ok(borrowed.to_owned())
    }
}
