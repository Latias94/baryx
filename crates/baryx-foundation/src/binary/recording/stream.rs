use super::archive::{
    decode_frame_ref, decompress_recording, encode_payload, frame_estimate,
    validate_frame_for_encode,
};
use super::{
    DecodedRecording, MAX_LABEL_BYTES, MAX_RECORDING_DT, MIN_RECORDING_DT,
    RECORDING_FLAG_COMPRESSED, RECORDING_FLAG_HAS_COMMANDS, RECORDING_FLAG_HAS_PROFILES,
    RECORDING_SCHEMA_MAJOR, RECORDING_SCHEMA_MINOR, RecordingArchive, RecordingFrame,
    RecordingHeader, RecordingLimits, STREAM_CHUNK_DOMAIN, STREAM_CHUNK_PREFIX_LEN,
    STREAM_FOOTER_DOMAIN, STREAM_FOOTER_LEN, STREAM_HEADER_PREFIX_LEN, STREAM_RECORDING_MAGIC,
    STREAM_TAG_CHUNK, STREAM_TAG_FOOTER, canonical_f32_bits,
};
use crate::{
    binary::{BinaryReader, WorldKind, check_limit},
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

#[cfg(test)]
pub(super) fn build_stream_chunk_bytes(
    chunk_index: u32,
    frames: &[RecordingFrame],
    compress: bool,
) -> Result<(Vec<u8>, [u8; 32]), PhysicsError> {
    let mut out = Vec::new();
    let checksum = encode_chunk(&mut out, chunk_index, frames, compress)?;
    Ok((out, checksum))
}

fn encode_chunk(
    out: &mut Vec<u8>,
    chunk_index: u32,
    frames: &[RecordingFrame],
    compress: bool,
) -> Result<[u8; 32], PhysicsError> {
    if frames.is_empty() {
        return Err(PhysicsError::InvalidParameter);
    }
    let count = u32::try_from(frames.len()).map_err(|_| PhysicsError::CapacityExceeded)?;
    encode_payload(out, STREAM_CHUNK_PREFIX_LEN + 32, None, frames, compress)?;
    let (header, wire_payload) = out.split_at_mut(STREAM_CHUNK_PREFIX_LEN + 32);
    let (prefix, checksum) = header.split_at_mut(STREAM_CHUNK_PREFIX_LEN);
    let chunk_flags = if compress {
        RECORDING_FLAG_COMPRESSED
    } else {
        0u32
    };
    prefix[0] = STREAM_TAG_CHUNK;
    prefix[1..5].copy_from_slice(&chunk_index.to_le_bytes());
    prefix[5..9].copy_from_slice(&chunk_flags.to_le_bytes());
    prefix[9..13].copy_from_slice(&count.to_le_bytes());
    prefix[13..21].copy_from_slice(&(wire_payload.len() as u64).to_le_bytes());

    let mut hasher = blake3::Hasher::new();
    hasher.update(STREAM_CHUNK_DOMAIN);
    hasher.update(prefix);
    hasher.update(wire_payload);
    let chunk_checksum = *hasher.finalize().as_bytes();

    checksum.copy_from_slice(&chunk_checksum);
    Ok(chunk_checksum)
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

pub(super) trait ChunkSink {
    type Error: From<PhysicsError>;
    fn ensure_writable(&self) -> Result<(), Self::Error> {
        Ok(())
    }
    fn write(&mut self, bytes: &[u8]) -> Result<(), Self::Error>;
}
impl ChunkSink for Vec<u8> {
    type Error = PhysicsError;
    fn write(&mut self, bytes: &[u8]) -> Result<(), PhysicsError> {
        self.try_reserve(bytes.len())
            .map_err(|_| PhysicsError::CapacityExceeded)?;
        self.extend_from_slice(bytes);
        Ok(())
    }
}

#[derive(Clone, Debug)]
pub(super) struct ChunkedWriterCore<S> {
    sink: S,
    config: StreamChunkConfig,
    pending: Vec<RecordingFrame>,
    chunk: Vec<u8>,
    pending_est_bytes: usize,
    prev_tick: Option<u64>,
    chunk_index: u32,
    total_frames: u64,
    chain_hasher: blake3::Hasher,
}
impl<S: ChunkSink> ChunkedWriterCore<S> {
    pub fn try_new(
        mut sink: S,
        world_kind: WorldKind,
        fixed_dt: f32,
        label: &str,
        config: StreamChunkConfig,
    ) -> Result<Self, S::Error> {
        let config = config.validate()?;
        let (header_bytes, header_checksum) =
            build_stream_header_bytes(world_kind, fixed_dt, label, config.compress)?;
        sink.write(&header_bytes)?;
        let mut chain_hasher = blake3::Hasher::new();
        chain_hasher.update(&header_checksum);
        Ok(Self {
            sink,
            config,
            pending: Vec::new(),
            chunk: header_bytes,
            pending_est_bytes: 0,
            prev_tick: None,
            chunk_index: 0,
            total_frames: 0,
            chain_hasher,
        })
    }

    pub(super) fn ensure_writable(&self) -> Result<(), S::Error> {
        self.sink.ensure_writable()
    }
    /// Appends one frame, sealing and writing a chunk whenever the chunk budget is reached.
    pub fn write_frame(&mut self, frame: RecordingFrame) -> Result<(), S::Error> {
        self.ensure_writable()?;
        let mut check_prev = self.prev_tick;
        validate_frame_for_encode(&frame, &mut check_prev)?;
        let est = frame_estimate(&frame);
        let previous_estimate = self.pending_est_bytes;
        self.pending
            .try_reserve(1)
            .map_err(|_| PhysicsError::CapacityExceeded)?;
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
    pub fn flush_chunk(&mut self) -> Result<(), S::Error> {
        self.ensure_writable()?;
        if self.pending.is_empty() {
            return Ok(());
        }
        let chunk_checksum = encode_chunk(
            &mut self.chunk,
            self.chunk_index,
            &self.pending,
            self.config.compress,
        )?;
        let next_index = self
            .chunk_index
            .checked_add(1)
            .ok_or(PhysicsError::CapacityExceeded)?;
        let next_total = self
            .total_frames
            .checked_add(self.pending.len() as u64)
            .ok_or(PhysicsError::CapacityExceeded)?;
        self.sink.write(&self.chunk)?;
        self.chain_hasher.update(&chunk_checksum);
        self.chunk_index = next_index;
        self.total_frames = next_total;
        self.pending.clear();
        self.pending_est_bytes = 0;
        Ok(())
    }

    /// Flushes any pending frames, writes the authenticated end-of-stream footer, flushes the
    /// underlying writer, and returns it.
    pub fn finish(mut self) -> Result<S, S::Error> {
        self.flush_chunk()?;
        let footer =
            build_stream_footer_bytes(self.chunk_index, self.total_frames, self.chain_hasher);
        self.sink.write(&footer)?;
        Ok(self.sink)
    }

    /// Number of chunks flushed so far.
    pub fn chunk_count(&self) -> u32 {
        self.chunk_index
    }
}
/// `#![no_std]` incremental chunked writer producing BLAKE3-authenticated `BARYXSTR` v1 bytes.
#[derive(Clone, Debug)]
pub struct ChunkedRecordingWriter(ChunkedWriterCore<Vec<u8>>);
impl ChunkedRecordingWriter {
    /// Starts a new in-memory chunked stream writer with the given header and chunk config.
    pub fn try_new(
        world_kind: WorldKind,
        fixed_dt: f32,
        label: &str,
        config: StreamChunkConfig,
    ) -> Result<Self, PhysicsError> {
        ChunkedWriterCore::try_new(Vec::new(), world_kind, fixed_dt, label, config).map(Self)
    }
    /// Appends one frame, flushing a BLAKE3-authenticated chunk whenever the chunk budget is reached.
    pub fn push_frame(&mut self, frame: RecordingFrame) -> Result<(), PhysicsError> {
        self.0.write_frame(frame)
    }
    /// Forces any buffered frames to be sealed into a chunk immediately.
    pub fn flush_chunk(&mut self) -> Result<(), PhysicsError> {
        self.0.flush_chunk()
    }
    /// Flushes remaining frames, appends the authenticated end-of-stream footer, and returns the
    /// complete `BARYXSTR` byte vector.
    pub fn finish(self) -> Result<Vec<u8>, PhysicsError> {
        self.0.finish()
    }
    /// Number of sealed chunks emitted so far.
    pub fn chunk_count(&self) -> u32 {
        self.0.chunk_count()
    }
}

pub(super) trait ChunkSource {
    type Error: From<PhysicsError>;
    fn take_bytes(&mut self, len: usize) -> Result<&[u8], Self::Error>;
    fn check_end(&mut self) -> Result<(), Self::Error>;
}
impl ChunkSource for &[u8] {
    type Error = PhysicsError;
    fn take_bytes(&mut self, len: usize) -> Result<&[u8], PhysicsError> {
        self.split_off(..len).ok_or(PhysicsError::BinaryMalformed)
    }
    fn check_end(&mut self) -> Result<(), PhysicsError> {
        if self.is_empty() {
            Ok(())
        } else {
            Err(PhysicsError::BinaryMalformed)
        }
    }
}

#[derive(Clone, Debug)]
struct Input<S> {
    source: S,
    read: usize,
    limit: usize,
}
impl<S: ChunkSource> Input<S> {
    fn take(&mut self, len: usize) -> Result<&[u8], S::Error> {
        self.read = self
            .read
            .checked_add(len)
            .ok_or(PhysicsError::CapacityExceeded)?;
        check_limit(BinaryLimitKind::TotalBytes, self.read, self.limit)?;
        self.source.take_bytes(len)
    }
    fn fixed<const N: usize>(&mut self) -> Result<[u8; N], S::Error> {
        let mut bytes = [0; N];
        bytes.copy_from_slice(self.take(N)?);
        Ok(bytes)
    }
}

#[derive(Clone, Debug)]
pub(super) struct ChunkedDecoderCore<S> {
    input: Input<S>,
    header: RecordingHeader,
    label: String,
    limits: RecordingLimits,
    logical_bytes_read: usize,
    expected_chunk_index: u32,
    frames_read: usize,
    prev_tick: Option<u64>,
    chain_hasher: blake3::Hasher,
    decompressed: Vec<u8>,
    current_chunk: Vec<RecordingFrame>,
    current_chunk_cursor: usize,
    finished: bool,
    poisoned: bool,
}

impl<S: ChunkSource> ChunkedDecoderCore<S> {
    pub(super) fn new(source: S, limits: RecordingLimits) -> Result<Self, S::Error> {
        let mut input = Input {
            source,
            read: 0,
            limit: limits.max_total_bytes,
        };
        let prefix = input.fixed::<STREAM_HEADER_PREFIX_LEN>()?;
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

        let mut label_bytes = Vec::new();
        label_bytes
            .try_reserve_exact(label_len)
            .map_err(|_| PhysicsError::CapacityExceeded)?;
        label_bytes.extend_from_slice(input.take(label_len)?);
        let checksum = input.fixed::<32>()?;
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
            input,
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
            logical_bytes_read: 0,
            expected_chunk_index: 0,
            frames_read: 0,
            prev_tick: None,
            chain_hasher,
            decompressed: Vec::new(),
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
    pub fn next_frame(&mut self) -> Result<Option<RecordingFrame>, S::Error> {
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
    pub fn read_all(mut self) -> Result<DecodedRecording, S::Error> {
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

    fn load_next_record(&mut self) -> Result<(), S::Error> {
        self.current_chunk.clear();
        self.current_chunk_cursor = 0;

        let tag = self.input.fixed::<1>()?;
        match tag[0] {
            STREAM_TAG_FOOTER => {
                let rest = self.input.fixed::<{ STREAM_FOOTER_LEN - 1 }>()?;
                let mut r = BinaryReader::new(&rest);
                let total_chunks = r.u32()?;
                let total_frames = r.u64()?;
                let digest = r.bytes(32)?;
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
                self.input.source.check_end()?;
                self.header.frame_count = total_frames;
                self.finished = true;
                Ok(())
            }
            STREAM_TAG_CHUNK => {
                let mut prefix = [0u8; STREAM_CHUNK_PREFIX_LEN];
                prefix[0] = STREAM_TAG_CHUNK;
                prefix[1..].copy_from_slice(self.input.take(STREAM_CHUNK_PREFIX_LEN - 1)?);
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

                let checksum = self.input.fixed::<32>()?;
                let wire_payload = self.input.take(wire_len)?;
                let mut hasher = blake3::Hasher::new();
                hasher.update(STREAM_CHUNK_DOMAIN);
                hasher.update(&prefix);
                hasher.update(wire_payload);
                let actual = *hasher.finalize().as_bytes();
                if actual != checksum {
                    return Err(PhysicsError::BinaryChecksum.into());
                }

                let raw_slice: &[u8] = if (chunk_flags & RECORDING_FLAG_COMPRESSED) != 0 {
                    decompress_recording(
                        wire_payload,
                        self.logical_bytes_read,
                        self.limits.max_total_bytes,
                        &mut self.decompressed,
                    )?;
                    &self.decompressed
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
                    return Err(PhysicsError::BinaryMalformed.into());
                }
                self.current_chunk
                    .try_reserve(frame_count)
                    .map_err(|_| PhysicsError::CapacityExceeded)?;
                let mut next_prev_tick = self.prev_tick;
                let mut pr = BinaryReader::new(raw_slice);
                for _ in 0..frame_count {
                    let f = decode_frame_ref(&mut pr, self.limits, &mut next_prev_tick)?;
                    self.current_chunk.push(f.to_owned());
                }
                if pr.remaining() != 0 {
                    return Err(PhysicsError::BinaryMalformed.into());
                }

                let next_chunk_index = self
                    .expected_chunk_index
                    .checked_add(1)
                    .ok_or(PhysicsError::CapacityExceeded)?;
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
/// `#![no_std]` incremental slice decoder for `BARYXSTR` v1 chunked recordings.
#[derive(Clone, Debug)]
pub struct ChunkedRecordingDecoder<'a>(ChunkedDecoderCore<&'a [u8]>);
impl<'a> ChunkedRecordingDecoder<'a> {
    /// Validates the stream header and initializes a lazy chunk-by-chunk decoder over `bytes`.
    pub fn new(bytes: &'a [u8], limits: RecordingLimits) -> Result<Self, PhysicsError> {
        check_limit(
            BinaryLimitKind::TotalBytes,
            bytes.len(),
            limits.max_total_bytes,
        )?;
        ChunkedDecoderCore::new(bytes, limits).map(Self)
    }
    /// Validated stream header.
    pub fn header(&self) -> RecordingHeader {
        self.0.header()
    }

    /// Validated peer or session label.
    pub fn label(&self) -> &str {
        self.0.label()
    }

    /// Reads and validates the next frame incrementally, returning `Ok(None)` only after verifying
    /// the authenticated end-of-stream footer and zero trailing bytes.
    pub fn next_frame(&mut self) -> Result<Option<RecordingFrame>, PhysicsError> {
        self.0.next_frame()
    }
    /// Consumes a complete `BARYXSTR` byte slice into an owned [`DecodedRecording`].
    pub fn decode_all(
        bytes: &'a [u8],
        limits: RecordingLimits,
    ) -> Result<DecodedRecording, PhysicsError> {
        Self::new(bytes, limits)?.0.read_all()
    }
}
