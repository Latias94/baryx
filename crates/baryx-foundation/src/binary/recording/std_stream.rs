//! `std::io::{Read, Write}` streaming chunked recording reader and writer (`BARYXSTR` v1).

use super::archive::{decode_frame_ref, decompress_recording, validate_frame_for_encode};
use super::stream::{
    build_stream_chunk_bytes, build_stream_footer_bytes, build_stream_header_bytes,
};
use super::*;
use crate::{
    binary::{BinaryReader, WorldKind, check_limit},
    error::{BinaryLimitKind, PhysicsError},
};
use alloc::{string::String, vec::Vec};
use std::io::{self, Read, Write};

/// Error returned by [`StreamingRecordingWriter`] and [`StreamingRecordingReader`].
#[derive(Debug)]
pub enum StreamingRecordingError {
    /// Underlying `std::io` read/write error.
    Io(io::Error),
    /// Physics binary validation, limit, schema, or BLAKE3 integrity error.
    Physics(PhysicsError),
}

impl core::fmt::Display for StreamingRecordingError {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        match self {
            Self::Io(err) => write!(f, "streaming recording I/O error: {err}"),
            Self::Physics(err) => write!(f, "streaming recording format error: {err}"),
        }
    }
}

impl std::error::Error for StreamingRecordingError {}

impl From<io::Error> for StreamingRecordingError {
    fn from(err: io::Error) -> Self {
        Self::Io(err)
    }
}

impl From<PhysicsError> for StreamingRecordingError {
    fn from(err: PhysicsError) -> Self {
        Self::Physics(err)
    }
}

/// Bounded-RAM streaming writer emitting BLAKE3-authenticated `BARYXSTR` v1 chunks into any [`Write`].
/// A failed chunk write may have emitted a prefix. Discard the stream after an I/O error.
/// Subsequent writes, flushes and finish will fail without touching the sink.
pub struct StreamingRecordingWriter<W: Write> {
    writer: W,
    config: StreamChunkConfig,
    pending: Vec<RecordingFrame>,
    pending_est_bytes: usize,
    prev_tick: Option<u64>,
    chunk_index: u32,
    total_frames: u64,
    chain_hasher: blake3::Hasher,
    poisoned: bool,
}

impl<W: Write> StreamingRecordingWriter<W> {
    /// Writes the authenticated stream header to `writer` and initializes chunk buffering.
    pub fn try_new(
        mut writer: W,
        world_kind: WorldKind,
        fixed_dt: f32,
        label: &str,
        config: StreamChunkConfig,
    ) -> Result<Self, StreamingRecordingError> {
        let config = config.validate()?;
        let (header_bytes, header_checksum) =
            build_stream_header_bytes(world_kind, fixed_dt, label, config.compress)?;
        writer.write_all(&header_bytes)?;
        let mut chain_hasher = blake3::Hasher::new();
        chain_hasher.update(&header_checksum);
        Ok(Self {
            writer,
            config,
            pending: Vec::new(),
            pending_est_bytes: 0,
            prev_tick: None,
            chunk_index: 0,
            total_frames: 0,
            chain_hasher,
            poisoned: false,
        })
    }

    /// Reject further work after a possibly partial chunk write.
    pub fn ensure_writable(&self) -> Result<(), StreamingRecordingError> {
        if self.poisoned {
            return Err(
                io::Error::other("discard the recording after a failed chunk write").into(),
            );
        }
        Ok(())
    }

    /// Appends one frame, sealing and writing a chunk whenever the chunk budget is reached.
    pub fn write_frame(&mut self, frame: RecordingFrame) -> Result<(), StreamingRecordingError> {
        self.ensure_writable()?;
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
        let previous_estimate = self.pending_est_bytes;
        self.pending.push(frame);
        self.pending_est_bytes = self.pending_est_bytes.saturating_add(est);
        let full = self.pending.len() >= self.config.frames_per_chunk
            || self.pending_est_bytes >= self.config.max_chunk_bytes;
        if full && let Err(error) = self.flush_chunk() {
            self.pending.pop();
            self.pending_est_bytes = previous_estimate;
            return Err(error);
        }
        self.prev_tick = check_prev;
        Ok(())
    }

    /// Seals and writes any buffered frames as an authenticated chunk immediately.
    pub fn flush_chunk(&mut self) -> Result<(), StreamingRecordingError> {
        self.ensure_writable()?;
        if self.pending.is_empty() {
            return Ok(());
        }
        let (chunk_bytes, chunk_checksum) =
            build_stream_chunk_bytes(self.chunk_index, &self.pending, self.config.compress)?;
        let next_index = self
            .chunk_index
            .checked_add(1)
            .ok_or(PhysicsError::CapacityExceeded)?;
        let next_total = self
            .total_frames
            .checked_add(self.pending.len() as u64)
            .ok_or(PhysicsError::CapacityExceeded)?;
        if let Err(error) = self.writer.write_all(&chunk_bytes) {
            self.poisoned = true;
            return Err(error.into());
        }
        self.chain_hasher.update(&chunk_checksum);
        self.chunk_index = next_index;
        self.total_frames = next_total;
        self.pending.clear();
        self.pending_est_bytes = 0;
        Ok(())
    }

    /// Flushes any pending frames, writes the authenticated end-of-stream footer, flushes the
    /// underlying writer, and returns it.
    pub fn finish(mut self) -> Result<W, StreamingRecordingError> {
        self.flush_chunk()?;
        let footer =
            build_stream_footer_bytes(self.chunk_index, self.total_frames, self.chain_hasher);
        self.writer.write_all(&footer)?;
        self.writer.flush()?;
        Ok(self.writer)
    }

    /// Number of chunks flushed so far.
    pub fn chunk_count(&self) -> u32 {
        self.chunk_index
    }
}

fn read_exact_checked<R: Read>(
    reader: &mut R,
    buf: &mut [u8],
    bytes_read: &mut usize,
    max_total_bytes: usize,
) -> Result<(), StreamingRecordingError> {
    let next = bytes_read
        .checked_add(buf.len())
        .ok_or(PhysicsError::CapacityExceeded)?;
    check_limit(BinaryLimitKind::TotalBytes, next, max_total_bytes)?;
    match reader.read_exact(buf) {
        Ok(()) => {
            *bytes_read = next;
            Ok(())
        }
        Err(e) if e.kind() == io::ErrorKind::UnexpectedEof => {
            Err(PhysicsError::BinaryMalformed.into())
        }
        Err(e) => Err(StreamingRecordingError::Io(e)),
    }
}

fn read_wire_payload_bounded<R: Read>(
    reader: &mut R,
    wire_len: usize,
    bytes_read: &mut usize,
    max_total_bytes: usize,
) -> Result<Vec<u8>, StreamingRecordingError> {
    let final_total = bytes_read
        .checked_add(wire_len)
        .ok_or(PhysicsError::CapacityExceeded)?;
    check_limit(BinaryLimitKind::TotalBytes, final_total, max_total_bytes)?;
    let mut out = Vec::new();
    if wire_len == 0 {
        return Ok(out);
    }
    let scratch_len = wire_len.min(STREAM_READ_CHUNK_BYTES);
    let mut scratch = Vec::new();
    scratch
        .try_reserve_exact(scratch_len)
        .map_err(|_| PhysicsError::CapacityExceeded)?;
    scratch.resize(scratch_len, 0);

    let mut remaining = wire_len;
    while remaining > 0 {
        let want = remaining.min(scratch.len());
        match reader.read(&mut scratch[..want]) {
            Ok(0) => return Err(PhysicsError::BinaryMalformed.into()),
            Ok(n) => {
                out.try_reserve(n)
                    .map_err(|_| PhysicsError::CapacityExceeded)?;
                out.extend_from_slice(&scratch[..n]);
                *bytes_read += n;
                remaining -= n;
            }
            Err(e) if e.kind() == io::ErrorKind::Interrupted => continue,
            Err(e) => return Err(StreamingRecordingError::Io(e)),
        }
    }
    Ok(out)
}

/// Bounded-RAM streaming reader decoding `BARYXSTR` v1 chunks incrementally from any [`Read`].
pub struct StreamingRecordingReader<R: Read> {
    reader: R,
    header: RecordingHeader,
    label: String,
    limits: RecordingLimits,
    bytes_read: usize,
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

impl<R: Read> StreamingRecordingReader<R> {
    /// Reads and authenticates the `BARYXSTR` v1 stream header under defensive `limits`.
    pub fn new(mut reader: R, limits: RecordingLimits) -> Result<Self, StreamingRecordingError> {
        let mut bytes_read = 0usize;
        let mut prefix = [0u8; STREAM_HEADER_PREFIX_LEN];
        read_exact_checked(
            &mut reader,
            &mut prefix,
            &mut bytes_read,
            limits.max_total_bytes,
        )?;

        let mut r = BinaryReader::new(&prefix);
        if r.bytes(8)? != STREAM_RECORDING_MAGIC {
            return Err(PhysicsError::BinaryMalformed.into());
        }
        let schema_major = r.u16()?;
        let schema_minor = r.u16()?;
        if schema_major != RECORDING_SCHEMA_MAJOR || schema_minor != RECORDING_SCHEMA_MINOR {
            return Err(PhysicsError::BinarySchema.into());
        }
        let world_kind = WorldKind::from_u8(r.u8()?)?;
        let flags = r.u32()?;
        if flags & !RECORDING_FLAG_COMPRESSED != 0 {
            return Err(PhysicsError::BinarySchema.into());
        }
        let fixed_dt = r.finite_f32()?;
        if !(MIN_RECORDING_DT..=MAX_RECORDING_DT).contains(&fixed_dt) {
            return Err(PhysicsError::BinaryMalformed.into());
        }
        let label_len = r.u32()? as usize;
        if label_len > MAX_LABEL_BYTES {
            return Err(PhysicsError::BinaryMalformed.into());
        }

        check_limit(
            BinaryLimitKind::TotalBytes,
            bytes_read.saturating_add(label_len),
            limits.max_total_bytes,
        )?;
        let mut label_bytes = Vec::new();
        label_bytes
            .try_reserve_exact(label_len)
            .map_err(|_| PhysicsError::CapacityExceeded)?;
        label_bytes.resize(label_len, 0);
        read_exact_checked(
            &mut reader,
            &mut label_bytes,
            &mut bytes_read,
            limits.max_total_bytes,
        )?;

        let mut checksum = [0u8; 32];
        read_exact_checked(
            &mut reader,
            &mut checksum,
            &mut bytes_read,
            limits.max_total_bytes,
        )?;

        let mut hasher = blake3::Hasher::new();
        hasher.update(&prefix);
        hasher.update(&label_bytes);
        let actual = *hasher.finalize().as_bytes();
        if actual != checksum {
            return Err(PhysicsError::BinaryChecksum.into());
        }

        let label = String::from_utf8(label_bytes).map_err(|_| PhysicsError::BinaryMalformed)?;
        let mut chain_hasher = blake3::Hasher::new();
        chain_hasher.update(&actual);

        Ok(Self {
            reader,
            header: RecordingHeader {
                schema_major,
                schema_minor,
                world_kind,
                flags,
                fixed_dt,
                frame_count: 0,
            },
            label,
            limits,
            bytes_read,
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

    /// Reads and yields the next frame lazily, authenticating each chunk on demand and
    /// verifying the end-of-stream footer + zero trailing bytes before returning `Ok(None)`.
    pub fn next_frame(&mut self) -> Result<Option<RecordingFrame>, StreamingRecordingError> {
        if self.poisoned {
            return Err(PhysicsError::BinaryMalformed.into());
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

    /// Drains all remaining authenticated frames into a [`DecodedRecording`].
    pub fn read_all(mut self) -> Result<DecodedRecording, StreamingRecordingError> {
        let mut frames = Vec::new();
        while let Some(frame) = self.next_frame()? {
            frames.push(frame);
        }
        let mut header = self.header;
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
                label: self.label,
                frames,
            },
        })
    }

    fn load_next_record(&mut self) -> Result<(), StreamingRecordingError> {
        self.current_chunk.clear();
        self.current_chunk_cursor = 0;

        let mut tag = [0u8; 1];
        read_exact_checked(
            &mut self.reader,
            &mut tag,
            &mut self.bytes_read,
            self.limits.max_total_bytes,
        )?;

        match tag[0] {
            STREAM_TAG_FOOTER => {
                let mut rest = [0u8; STREAM_FOOTER_LEN - 1];
                read_exact_checked(
                    &mut self.reader,
                    &mut rest,
                    &mut self.bytes_read,
                    self.limits.max_total_bytes,
                )?;
                let total_chunks = u32::from_le_bytes([rest[0], rest[1], rest[2], rest[3]]);
                let total_frames = u64::from_le_bytes([
                    rest[4], rest[5], rest[6], rest[7], rest[8], rest[9], rest[10], rest[11],
                ]);
                let digest = &rest[12..44];
                if total_chunks != self.expected_chunk_index
                    || total_frames != self.frames_read as u64
                {
                    return Err(PhysicsError::BinaryMalformed.into());
                }
                let expected = build_stream_footer_bytes(
                    total_chunks,
                    total_frames,
                    self.chain_hasher.clone(),
                );
                if &expected[13..45] != digest {
                    return Err(PhysicsError::BinaryChecksum.into());
                }
                // Reject any trailing garbage after the authenticated footer (retrying EINTR).
                let mut trailing = [0u8; 1];
                loop {
                    match self.reader.read(&mut trailing) {
                        Ok(0) => break,
                        Ok(_) => return Err(PhysicsError::BinaryMalformed.into()),
                        Err(e) if e.kind() == io::ErrorKind::Interrupted => continue,
                        Err(e) => return Err(StreamingRecordingError::Io(e)),
                    }
                }
                self.header.frame_count = total_frames;
                self.finished = true;
                Ok(())
            }
            STREAM_TAG_CHUNK => {
                let mut prefix = [0u8; STREAM_CHUNK_PREFIX_LEN];
                prefix[0] = STREAM_TAG_CHUNK;
                read_exact_checked(
                    &mut self.reader,
                    &mut prefix[1..],
                    &mut self.bytes_read,
                    self.limits.max_total_bytes,
                )?;
                let mut r = BinaryReader::new(&prefix[1..]);
                let chunk_index = r.u32()?;
                if chunk_index != self.expected_chunk_index {
                    return Err(PhysicsError::BinaryMalformed.into());
                }
                let chunk_flags = r.u32()?;
                if chunk_flags & !RECORDING_FLAG_COMPRESSED != 0 {
                    return Err(PhysicsError::BinarySchema.into());
                }
                if chunk_flags != (self.header.flags & RECORDING_FLAG_COMPRESSED) {
                    return Err(PhysicsError::BinaryMalformed.into());
                }
                let frame_count = r.u32()? as usize;
                if frame_count == 0 {
                    return Err(PhysicsError::BinaryMalformed.into());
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

                let mut checksum = [0u8; 32];
                read_exact_checked(
                    &mut self.reader,
                    &mut checksum,
                    &mut self.bytes_read,
                    self.limits.max_total_bytes,
                )?;

                // Read wire_len incrementally in bounded 64 KiB chunks so a truncated
                // header claiming a massive wire_len cannot OOM upfront.
                let wire_payload = read_wire_payload_bounded(
                    &mut self.reader,
                    wire_len,
                    &mut self.bytes_read,
                    self.limits.max_total_bytes,
                )?;

                let mut hasher = blake3::Hasher::new();
                hasher.update(STREAM_CHUNK_DOMAIN);
                hasher.update(&prefix);
                hasher.update(&wire_payload);
                let actual = *hasher.finalize().as_bytes();
                if actual != checksum {
                    return Err(PhysicsError::BinaryChecksum.into());
                }

                let mut decompressed = Vec::new();
                let raw_slice: &[u8] = if (chunk_flags & RECORDING_FLAG_COMPRESSED) != 0 {
                    decompress_recording(
                        &wire_payload,
                        self.logical_bytes_read,
                        self.limits.max_total_bytes,
                        &mut decompressed,
                    )?;
                    &decompressed
                } else {
                    &wire_payload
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
                    return Err(PhysicsError::BinaryMalformed.into());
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
                    return Err(PhysicsError::BinaryMalformed.into());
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
                Ok(())
            }
            _ => Err(PhysicsError::BinaryMalformed.into()),
        }
    }
}
