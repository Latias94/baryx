//! `std::io::{Read, Write}` streaming chunked recording reader and writer (`BARYXSTR` v1).

use super::stream::{ChunkSink, ChunkSource, ChunkedDecoderCore, ChunkedWriterCore};
use super::*;
use crate::{binary::WorldKind, error::PhysicsError};
use alloc::vec::Vec;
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

struct IoSink<W> {
    writer: W,
    poisoned: bool,
}
impl<W: Write> ChunkSink for IoSink<W> {
    type Error = StreamingRecordingError;
    fn ensure_writable(&self) -> Result<(), StreamingRecordingError> {
        if self.poisoned {
            return Err(
                io::Error::other("discard the recording after a failed chunk write").into(),
            );
        }
        Ok(())
    }
    fn write(&mut self, bytes: &[u8]) -> Result<(), Self::Error> {
        self.writer.write_all(bytes).map_err(|err| {
            self.poisoned = true;
            err.into()
        })
    }
}
/// Bounded-RAM streaming writer emitting BLAKE3-authenticated `BARYXSTR` v1 chunks into any [`Write`].
/// A failed chunk write may have emitted a prefix. Discard the stream after an I/O error.
/// Subsequent writes, flushes and finish will fail without touching the sink.
pub struct StreamingRecordingWriter<W: Write>(ChunkedWriterCore<IoSink<W>>);
impl<W: Write> StreamingRecordingWriter<W> {
    /// Writes the authenticated stream header to `writer` and initializes chunk buffering.
    pub fn try_new(
        writer: W,
        world_kind: WorldKind,
        fixed_dt: f32,
        label: &str,
        config: StreamChunkConfig,
    ) -> Result<Self, StreamingRecordingError> {
        ChunkedWriterCore::try_new(
            IoSink {
                writer,
                poisoned: false,
            },
            world_kind,
            fixed_dt,
            label,
            config,
        )
        .map(Self)
    }
    /// Reject further work after a possibly partial chunk write.
    pub fn ensure_writable(&self) -> Result<(), StreamingRecordingError> {
        self.0.ensure_writable()
    }
    /// Appends one frame, sealing and writing a chunk whenever the chunk budget is reached.
    pub fn write_frame(&mut self, frame: RecordingFrame) -> Result<(), StreamingRecordingError> {
        self.0.write_frame(frame)
    }
    /// Seals and writes any buffered frames as an authenticated chunk immediately.
    pub fn flush_chunk(&mut self) -> Result<(), StreamingRecordingError> {
        self.0.flush_chunk()
    }
    /// Flushes any pending frames, writes the authenticated end-of-stream footer, flushes the
    /// underlying writer, and returns it.
    pub fn finish(self) -> Result<W, StreamingRecordingError> {
        let mut writer = self.0.finish()?.writer;
        writer.flush()?;
        Ok(writer)
    }
    /// Number of chunks flushed so far.
    pub fn chunk_count(&self) -> u32 {
        self.0.chunk_count()
    }
}

struct IoSource<R> {
    reader: R,
    buffer: Vec<u8>,
}
impl<R: Read> ChunkSource for IoSource<R> {
    type Error = StreamingRecordingError;
    fn take_bytes(&mut self, len: usize) -> Result<&[u8], Self::Error> {
        // A forged length must not cause a full allocation before receiving data.
        self.buffer.clear();
        while self.buffer.len() < len {
            let start = self.buffer.len();
            let count = (len - start).min(STREAM_READ_CHUNK_BYTES);
            self.buffer
                .try_reserve(count)
                .map_err(|_| PhysicsError::CapacityExceeded)?;
            self.buffer.resize(start + count, 0);
            match self.reader.read_exact(&mut self.buffer[start..]) {
                Ok(()) => (),
                Err(e) if e.kind() == io::ErrorKind::UnexpectedEof => {
                    return Err(PhysicsError::BinaryMalformed.into());
                }
                Err(e) => return Err(e.into()),
            }
        }
        Ok(&self.buffer)
    }
    fn check_end(&mut self) -> Result<(), Self::Error> {
        loop {
            match self.reader.read(&mut [0]) {
                Ok(0) => return Ok(()),
                Ok(_) => return Err(PhysicsError::BinaryMalformed.into()),
                Err(e) if e.kind() == io::ErrorKind::Interrupted => continue,
                Err(e) => return Err(e.into()),
            }
        }
    }
}
/// Bounded-RAM streaming reader decoding `BARYXSTR` v1 chunks incrementally from any [`Read`].
pub struct StreamingRecordingReader<R: Read>(ChunkedDecoderCore<IoSource<R>>);
impl<R: Read> StreamingRecordingReader<R> {
    /// Reads and authenticates the `BARYXSTR` v1 stream header under defensive `limits`.
    pub fn new(reader: R, limits: RecordingLimits) -> Result<Self, StreamingRecordingError> {
        ChunkedDecoderCore::new(
            IoSource {
                reader,
                buffer: Vec::new(),
            },
            limits,
        )
        .map(Self)
    }
    /// Validated stream header.
    pub fn header(&self) -> RecordingHeader {
        self.0.header()
    }

    /// Validated peer or session label.
    pub fn label(&self) -> &str {
        self.0.label()
    }

    /// Reads and yields the next frame lazily, authenticating each chunk on demand and
    /// verifying the end-of-stream footer + zero trailing bytes before returning `Ok(None)`.
    pub fn next_frame(&mut self) -> Result<Option<RecordingFrame>, StreamingRecordingError> {
        self.0.next_frame()
    }
    /// Drains all remaining authenticated frames into a [`DecodedRecording`].
    pub fn read_all(self) -> Result<DecodedRecording, StreamingRecordingError> {
        self.0.read_all()
    }
}
