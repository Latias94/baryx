use super::archive::{
    decode_frame_ref, decompress_recording, encode_frame_into, validate_frame_for_encode,
};
use super::{
    DecodedRecording, MAX_LABEL_BYTES, MAX_RECORDING_DT, MIN_RECORDING_DT,
    RECORDING_FLAG_COMPRESSED, RECORDING_FLAG_HAS_COMMANDS, RECORDING_FLAG_HAS_PROFILES,
    RECORDING_SCHEMA_MAJOR, RECORDING_SCHEMA_MINOR, RECORDING_STEP_PROFILE_BYTES, RecordingArchive,
    RecordingFrame, RecordingHeader, RecordingLimits, STREAM_CHUNK_DOMAIN, STREAM_CHUNK_PREFIX_LEN,
    STREAM_FOOTER_DOMAIN, STREAM_FOOTER_LEN, STREAM_HEADER_PREFIX_LEN, STREAM_RECORDING_MAGIC,
    STREAM_TAG_CHUNK, STREAM_TAG_FOOTER, canonical_f32_bits,
};
use crate::{
    binary::{BinaryReader, BinaryWriter, WorldKind, check_limit, compress::compress_block},
    error::{BinaryLimitKind, PhysicsError},
};
use alloc::{string::String, vec::Vec};

/// Configuration for chunked streaming recording writers.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct StreamChunkConfig {
    /// Maximum number of frames buffered per chunk before flushing (`>= 1`, default `64`).
    pub frames_per_chunk: usize,
    /// Soft uncompressed byte threshold triggering an early chunk flush (default `4 MiB`).
    pub max_chunk_bytes: usize,
    /// Enable deterministic `BXLZ` compression on each emitted chunk.
    pub compress: bool,
}

impl Default for StreamChunkConfig {
    fn default() -> Self {
        Self {
            frames_per_chunk: 64,
            max_chunk_bytes: 4 << 20,
            compress: false,
        }
    }
}

impl StreamChunkConfig {
    /// Validates chunk flushing thresholds.
    pub fn validate(self) -> Result<Self, PhysicsError> {
        if self.frames_per_chunk == 0 || self.max_chunk_bytes < 64 {
            return Err(PhysicsError::InvalidParameter);
        }
        Ok(self)
    }
}

pub(super) fn build_stream_header_bytes(
    world_kind: WorldKind,
    fixed_dt: f32,
    label: &str,
    compress: bool,
) -> Result<(Vec<u8>, [u8; 32]), PhysicsError> {
    if !fixed_dt.is_finite() {
        return Err(PhysicsError::NonFinite);
    }
    if !(MIN_RECORDING_DT..=MAX_RECORDING_DT).contains(&fixed_dt) || label.len() > MAX_LABEL_BYTES {
        return Err(PhysicsError::InvalidParameter);
    }
    let flags = if compress {
        RECORDING_FLAG_COMPRESSED
    } else {
        0u32
    };
    let total = STREAM_HEADER_PREFIX_LEN + label.len() + 32;
    let mut out = Vec::new();
    out.try_reserve(total)
        .map_err(|_| PhysicsError::CapacityExceeded)?;
    out.extend_from_slice(STREAM_RECORDING_MAGIC);
    out.extend_from_slice(&RECORDING_SCHEMA_MAJOR.to_le_bytes());
    out.extend_from_slice(&RECORDING_SCHEMA_MINOR.to_le_bytes());
    out.push(world_kind as u8);
    out.extend_from_slice(&flags.to_le_bytes());
    out.extend_from_slice(&canonical_f32_bits(fixed_dt).to_le_bytes());
    out.extend_from_slice(&(label.len() as u32).to_le_bytes());
    out.extend_from_slice(label.as_bytes());
    let checksum = *blake3::hash(&out).as_bytes();
    out.extend_from_slice(&checksum);
    Ok((out, checksum))
}

pub(super) fn build_stream_chunk_bytes(
    chunk_index: u32,
    frames: &[RecordingFrame],
    compress: bool,
) -> Result<(Vec<u8>, [u8; 32]), PhysicsError> {
    if frames.is_empty() {
        return Err(PhysicsError::InvalidParameter);
    }
    let mut raw = Vec::new();
    {
        let mut w = BinaryWriter::new(&mut raw);
        for frame in frames {
            encode_frame_into(&mut w, frame)?;
        }
    }
    let wire_payload = if compress {
        let mut c = Vec::new();
        compress_block(&raw, &mut c)?;
        c
    } else {
        raw
    };
    let chunk_flags = if compress {
        RECORDING_FLAG_COMPRESSED
    } else {
        0u32
    };
    let mut prefix = [0u8; STREAM_CHUNK_PREFIX_LEN];
    prefix[0] = STREAM_TAG_CHUNK;
    prefix[1..5].copy_from_slice(&chunk_index.to_le_bytes());
    prefix[5..9].copy_from_slice(&chunk_flags.to_le_bytes());
    prefix[9..13].copy_from_slice(&(frames.len() as u32).to_le_bytes());
    prefix[13..21].copy_from_slice(&(wire_payload.len() as u64).to_le_bytes());

    let mut hasher = blake3::Hasher::new();
    hasher.update(STREAM_CHUNK_DOMAIN);
    hasher.update(&prefix);
    hasher.update(&wire_payload);
    let chunk_checksum = *hasher.finalize().as_bytes();

    let total = STREAM_CHUNK_PREFIX_LEN
        .checked_add(32)
        .and_then(|n| n.checked_add(wire_payload.len()))
        .ok_or(PhysicsError::CapacityExceeded)?;
    let mut out = Vec::new();
    out.try_reserve(total)
        .map_err(|_| PhysicsError::CapacityExceeded)?;
    out.extend_from_slice(&prefix);
    out.extend_from_slice(&chunk_checksum);
    out.extend_from_slice(&wire_payload);
    Ok((out, chunk_checksum))
}

pub(super) fn build_stream_footer_bytes(
    total_chunks: u32,
    total_frames: u64,
    mut chain_hasher: blake3::Hasher,
) -> [u8; STREAM_FOOTER_LEN] {
    chain_hasher.update(STREAM_FOOTER_DOMAIN);
    chain_hasher.update(&total_chunks.to_le_bytes());
    chain_hasher.update(&total_frames.to_le_bytes());
    let digest = *chain_hasher.finalize().as_bytes();
    let mut out = [0u8; STREAM_FOOTER_LEN];
    out[0] = STREAM_TAG_FOOTER;
    out[1..5].copy_from_slice(&total_chunks.to_le_bytes());
    out[5..13].copy_from_slice(&total_frames.to_le_bytes());
    out[13..45].copy_from_slice(&digest);
    out
}

/// `#![no_std]` incremental chunked writer producing BLAKE3-authenticated `BARYXSTR` v1 bytes.
#[derive(Clone, Debug)]
pub struct ChunkedRecordingWriter {
    config: StreamChunkConfig,
    pending: Vec<RecordingFrame>,
    pending_est_bytes: usize,
    prev_tick: Option<u64>,
    chunk_index: u32,
    total_frames: u64,
    chain_hasher: blake3::Hasher,
    buffer: Vec<u8>,
    finished: bool,
}

impl ChunkedRecordingWriter {
    /// Starts a new in-memory chunked stream writer with the given header and chunk config.
    pub fn try_new(
        world_kind: WorldKind,
        fixed_dt: f32,
        label: &str,
        config: StreamChunkConfig,
    ) -> Result<Self, PhysicsError> {
        let config = config.validate()?;
        let (header_bytes, header_checksum) =
            build_stream_header_bytes(world_kind, fixed_dt, label, config.compress)?;
        let mut chain_hasher = blake3::Hasher::new();
        chain_hasher.update(&header_checksum);
        Ok(Self {
            config,
            pending: Vec::new(),
            pending_est_bytes: 0,
            prev_tick: None,
            chunk_index: 0,
            total_frames: 0,
            chain_hasher,
            buffer: header_bytes,
            finished: false,
        })
    }

    /// Appends one frame, flushing a BLAKE3-authenticated chunk whenever the chunk budget is reached.
    pub fn push_frame(&mut self, frame: RecordingFrame) -> Result<(), PhysicsError> {
        if self.finished {
            return Err(PhysicsError::InvalidParameter);
        }
        let mut check_prev = self.prev_tick;
        validate_frame_for_encode(&frame, &mut check_prev)?;
        let est = 41
            + frame.world_state.as_ref().map_or(0, Vec::len)
            + frame.note.as_ref().map_or(0, String::len)
            + frame.commands.as_ref().map_or(0, Vec::len)
            + if frame.profile.is_some() {
                RECORDING_STEP_PROFILE_BYTES
            } else {
                0
            };
        let prev_bytes = self.pending_est_bytes;
        self.pending.push(frame);
        self.pending_est_bytes = prev_bytes.saturating_add(est);
        if (self.pending.len() >= self.config.frames_per_chunk
            || self.pending_est_bytes >= self.config.max_chunk_bytes)
            && let Err(err) = self.flush_chunk()
        {
            let _ = self.pending.pop();
            self.pending_est_bytes = prev_bytes;
            return Err(err);
        }
        self.prev_tick = check_prev;
        Ok(())
    }

    /// Forces any buffered frames to be sealed into a chunk immediately.
    pub fn flush_chunk(&mut self) -> Result<(), PhysicsError> {
        if self.finished {
            return Err(PhysicsError::InvalidParameter);
        }
        if self.pending.is_empty() {
            return Ok(());
        }
        let (chunk_bytes, chunk_checksum) =
            build_stream_chunk_bytes(self.chunk_index, &self.pending, self.config.compress)?;
        self.buffer
            .try_reserve(chunk_bytes.len())
            .map_err(|_| PhysicsError::CapacityExceeded)?;
        self.buffer.extend_from_slice(&chunk_bytes);
        self.chain_hasher.update(&chunk_checksum);
        self.chunk_index = self
            .chunk_index
            .checked_add(1)
            .ok_or(PhysicsError::CapacityExceeded)?;
        self.total_frames = self
            .total_frames
            .checked_add(self.pending.len() as u64)
            .ok_or(PhysicsError::CapacityExceeded)?;
        self.pending.clear();
        self.pending_est_bytes = 0;
        Ok(())
    }

    /// Flushes remaining frames, appends the authenticated end-of-stream footer, and returns the
    /// complete `BARYXSTR` byte vector.
    pub fn finish(mut self) -> Result<Vec<u8>, PhysicsError> {
        self.flush_chunk()?;
        let footer =
            build_stream_footer_bytes(self.chunk_index, self.total_frames, self.chain_hasher);
        self.buffer
            .try_reserve(footer.len())
            .map_err(|_| PhysicsError::CapacityExceeded)?;
        self.buffer.extend_from_slice(&footer);
        self.finished = true;
        Ok(self.buffer)
    }

    /// Number of sealed chunks emitted so far.
    pub fn chunk_count(&self) -> u32 {
        self.chunk_index
    }
}

/// `#![no_std]` incremental slice decoder for `BARYXSTR` v1 chunked recordings.
#[derive(Clone, Debug)]
pub struct ChunkedRecordingDecoder<'a> {
    header: RecordingHeader,
    label: String,
    limits: RecordingLimits,
    bytes: &'a [u8],
    pos: usize,
    logical_bytes_read: usize,
    expected_chunk_index: u32,
    frames_read: usize,
    prev_tick: Option<u64>,
    chain_hasher: blake3::Hasher,
    current_chunk: Vec<RecordingFrame>,
    current_chunk_cursor: usize,
    finished: bool,
    poisoned: bool,
}

impl<'a> ChunkedRecordingDecoder<'a> {
    /// Validates the stream header and initializes a lazy chunk-by-chunk decoder over `bytes`.
    pub fn new(bytes: &'a [u8], limits: RecordingLimits) -> Result<Self, PhysicsError> {
        check_limit(
            BinaryLimitKind::TotalBytes,
            bytes.len(),
            limits.max_total_bytes,
        )?;
        let mut r = BinaryReader::new(bytes);
        if r.bytes(8)? != STREAM_RECORDING_MAGIC {
            return Err(PhysicsError::BinaryMalformed);
        }
        let schema_major = r.u16()?;
        let schema_minor = r.u16()?;
        if schema_major != RECORDING_SCHEMA_MAJOR || schema_minor != RECORDING_SCHEMA_MINOR {
            return Err(PhysicsError::BinarySchema);
        }
        let world_kind = WorldKind::from_u8(r.u8()?)?;
        let flags = r.u32()?;
        if flags & !RECORDING_FLAG_COMPRESSED != 0 {
            return Err(PhysicsError::BinarySchema);
        }
        let fixed_dt = r.finite_f32()?;
        if !(MIN_RECORDING_DT..=MAX_RECORDING_DT).contains(&fixed_dt) {
            return Err(PhysicsError::BinaryMalformed);
        }
        let label_len = r.u32()? as usize;
        if label_len > MAX_LABEL_BYTES {
            return Err(PhysicsError::BinaryMalformed);
        }
        let label_bytes = r.bytes(label_len)?;
        let signed_end = r.position();
        let checksum = r.bytes(32)?;
        let actual = *blake3::hash(&bytes[..signed_end]).as_bytes();
        if actual.as_slice() != checksum {
            return Err(PhysicsError::BinaryChecksum);
        }
        let label = core::str::from_utf8(label_bytes).map_err(|_| PhysicsError::BinaryMalformed)?;
        let mut chain_hasher = blake3::Hasher::new();
        chain_hasher.update(&actual);

        Ok(Self {
            header: RecordingHeader {
                schema_major,
                schema_minor,
                world_kind,
                flags,
                fixed_dt,
                frame_count: 0,
            },
            label: String::from(label),
            limits,
            bytes,
            pos: r.position(),
            logical_bytes_read: 0,
            expected_chunk_index: 0,
            frames_read: 0,
            prev_tick: None,
            chain_hasher,
            current_chunk: Vec::new(),
            current_chunk_cursor: 0,
            finished: false,
            poisoned: false,
        })
    }

    /// Validated stream header.
    pub fn header(&self) -> RecordingHeader {
        self.header
    }

    /// Validated peer or session label.
    pub fn label(&self) -> &str {
        &self.label
    }

    /// Reads and validates the next frame incrementally, returning `Ok(None)` only after verifying
    /// the authenticated end-of-stream footer and zero trailing bytes.
    pub fn next_frame(&mut self) -> Result<Option<RecordingFrame>, PhysicsError> {
        if self.poisoned {
            return Err(PhysicsError::BinaryMalformed);
        }
        loop {
            if self.current_chunk_cursor < self.current_chunk.len() {
                let idx = self.current_chunk_cursor;
                self.current_chunk_cursor += 1;
                let frame = core::mem::replace(
                    &mut self.current_chunk[idx],
                    RecordingFrame::new(0, [0; 32]),
                );
                return Ok(Some(frame));
            }
            if self.finished {
                return Ok(None);
            }
            if let Err(err) = self.load_next_record() {
                self.current_chunk.clear();
                self.current_chunk_cursor = 0;
                self.poisoned = true;
                return Err(err);
            }
        }
    }

    fn load_next_record(&mut self) -> Result<(), PhysicsError> {
        self.current_chunk.clear();
        self.current_chunk_cursor = 0;

        let slice = self
            .bytes
            .get(self.pos..)
            .ok_or(PhysicsError::BinaryMalformed)?;
        let tag = *slice.first().ok_or(PhysicsError::BinaryMalformed)?;
        match tag {
            STREAM_TAG_FOOTER => {
                if slice.len() < STREAM_FOOTER_LEN {
                    return Err(PhysicsError::BinaryMalformed);
                }
                let mut r = BinaryReader::new(slice);
                let _ = r.u8()?;
                let total_chunks = r.u32()?;
                let total_frames = r.u64()?;
                let digest = r.bytes(32)?;
                if r.remaining() != 0 {
                    return Err(PhysicsError::BinaryMalformed);
                }
                if total_chunks != self.expected_chunk_index
                    || total_frames != self.frames_read as u64
                {
                    return Err(PhysicsError::BinaryMalformed);
                }
                let expected = build_stream_footer_bytes(
                    total_chunks,
                    total_frames,
                    self.chain_hasher.clone(),
                );
                if &expected[13..45] != digest {
                    return Err(PhysicsError::BinaryChecksum);
                }
                self.pos = self.bytes.len();
                self.header.frame_count = total_frames;
                self.finished = true;
                Ok(())
            }
            STREAM_TAG_CHUNK => {
                if slice.len() < STREAM_CHUNK_PREFIX_LEN + 32 {
                    return Err(PhysicsError::BinaryMalformed);
                }
                let prefix = &slice[..STREAM_CHUNK_PREFIX_LEN];
                let mut r = BinaryReader::new(slice);
                let _ = r.u8()?;
                let chunk_index = r.u32()?;
                if chunk_index != self.expected_chunk_index {
                    return Err(PhysicsError::BinaryMalformed);
                }
                let chunk_flags = r.u32()?;
                if chunk_flags & !RECORDING_FLAG_COMPRESSED != 0 {
                    return Err(PhysicsError::BinarySchema);
                }
                if chunk_flags != (self.header.flags & RECORDING_FLAG_COMPRESSED) {
                    return Err(PhysicsError::BinaryMalformed);
                }
                let frame_count = r.u32()? as usize;
                if frame_count == 0 {
                    return Err(PhysicsError::BinaryMalformed);
                }
                let new_total = self
                    .frames_read
                    .checked_add(frame_count)
                    .ok_or(PhysicsError::CapacityExceeded)?;
                check_limit(BinaryLimitKind::Frames, new_total, self.limits.max_frames)?;
                let wire_len =
                    usize::try_from(r.u64()?).map_err(|_| PhysicsError::CapacityExceeded)?;
                check_limit(
                    BinaryLimitKind::TotalBytes,
                    wire_len,
                    self.limits.max_total_bytes,
                )?;
                let checksum = r.bytes(32)?;
                let wire_payload = r.bytes(wire_len)?;

                let mut hasher = blake3::Hasher::new();
                hasher.update(STREAM_CHUNK_DOMAIN);
                hasher.update(prefix);
                hasher.update(wire_payload);
                let actual = *hasher.finalize().as_bytes();
                if actual.as_slice() != checksum {
                    return Err(PhysicsError::BinaryChecksum);
                }

                let mut decompressed = Vec::new();
                let raw_slice: &[u8] = if (chunk_flags & RECORDING_FLAG_COMPRESSED) != 0 {
                    decompress_recording(
                        wire_payload,
                        self.logical_bytes_read,
                        self.limits.max_total_bytes,
                        &mut decompressed,
                    )?;
                    &decompressed
                } else {
                    wire_payload
                };
                let next_logical = self
                    .logical_bytes_read
                    .checked_add(raw_slice.len())
                    .ok_or(PhysicsError::CapacityExceeded)?;
                check_limit(
                    BinaryLimitKind::TotalBytes,
                    next_logical,
                    self.limits.max_total_bytes,
                )?;

                if frame_count > raw_slice.len() / 41 {
                    return Err(PhysicsError::BinaryMalformed);
                }
                let mut chunk_frames = Vec::new();
                chunk_frames
                    .try_reserve(frame_count)
                    .map_err(|_| PhysicsError::CapacityExceeded)?;
                let mut next_prev_tick = self.prev_tick;
                let mut pr = BinaryReader::new(raw_slice);
                for _ in 0..frame_count {
                    let f = decode_frame_ref(&mut pr, self.limits, &mut next_prev_tick)?;
                    chunk_frames.push(f.to_owned());
                }
                if pr.remaining() != 0 {
                    return Err(PhysicsError::BinaryMalformed);
                }

                let next_chunk_index = self
                    .expected_chunk_index
                    .checked_add(1)
                    .ok_or(PhysicsError::CapacityExceeded)?;
                self.current_chunk = chunk_frames;
                self.current_chunk_cursor = 0;
                self.prev_tick = next_prev_tick;
                self.logical_bytes_read = next_logical;
                self.chain_hasher.update(&actual);
                self.expected_chunk_index = next_chunk_index;
                self.frames_read = new_total;
                self.pos += r.position();
                Ok(())
            }
            _ => Err(PhysicsError::BinaryMalformed),
        }
    }

    /// Consumes a complete `BARYXSTR` byte slice into an owned [`DecodedRecording`].
    pub fn decode_all(
        bytes: &'a [u8],
        limits: RecordingLimits,
    ) -> Result<DecodedRecording, PhysicsError> {
        let mut decoder = Self::new(bytes, limits)?;
        let mut frames = Vec::new();
        while let Some(frame) = decoder.next_frame()? {
            frames.push(frame);
        }
        let mut header = decoder.header;
        header.frame_count = frames.len() as u64;
        if frames.iter().any(|f| f.commands.is_some()) {
            header.flags |= RECORDING_FLAG_HAS_COMMANDS;
        }
        if frames.iter().any(|f| f.profile.is_some()) {
            header.flags |= RECORDING_FLAG_HAS_PROFILES;
        }
        Ok(DecodedRecording {
            header,
            archive: RecordingArchive {
                world_kind: header.world_kind,
                fixed_dt: header.fixed_dt,
                label: decoder.label,
                frames,
            },
        })
    }
}
