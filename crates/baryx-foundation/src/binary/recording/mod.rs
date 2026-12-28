//! Deterministic, BLAKE3-authenticated offline recording container (`BARYXREC` v1)
//! and bounded-RAM streaming chunked container (`BARYXSTR` v1).
//!
//! Each archive captures a monotonically increasing sequence of simulation ticks for one
//! [`WorldKind`](crate::binary::WorldKind), storing the canonical 256-bit `ExactInternal` BLAKE3 state digest on every
//! recorded frame alongside optional embedded `BARYXWLD` keyframes, short UTF-8 annotations,
//! optional per-frame deterministic host command payloads, embedded [`RecordingStepProfile`]
//! diagnostics, and optional deterministic `BXLZ` block compression.
//!
//! Two recordings from independent peers can be scanned in $O(N)$ time without decoding world
//! payloads to pinpoint the exact first diverging tick, then decoded at that tick for 1-ULP
//! field-level diagnosis.

mod archive;
#[cfg(feature = "std")]
mod std_stream;
mod stream;
#[cfg(test)]
mod tests;
mod types;

pub use archive::{
    decode_recording, decode_recording_owned, encode_recording, encode_recording_with_options,
};
#[cfg(feature = "std")]
pub use std_stream::{StreamingRecordingError, StreamingRecordingReader, StreamingRecordingWriter};
pub use stream::{ChunkedRecordingDecoder, ChunkedRecordingWriter, StreamChunkConfig};
pub use types::{
    DecodedRecording, RecordingArchive, RecordingArchiveRef, RecordingDivergence,
    RecordingEncodeOptions, RecordingFrame, RecordingFrameRef, RecordingHeader, RecordingLimits,
    RecordingStepProfile, find_first_divergence,
};

/// Fixed 8-byte wire magic for Baryx single-archive offline recordings (`v1`).
pub const RECORDING_MAGIC: &[u8; 8] = b"BARYXREC";
/// Fixed 8-byte wire magic for Baryx streaming chunked recordings (`v1`).
pub const STREAM_RECORDING_MAGIC: &[u8; 8] = b"BARYXSTR";

/// Major recording container schema version for `BARYXREC` v1.0 and `BARYXSTR` v1.0.
pub const RECORDING_SCHEMA_MAJOR: u16 = 1;
/// Minor recording container schema version for `BARYXREC` v1.0 and `BARYXSTR` v1.0.
pub const RECORDING_SCHEMA_MINOR: u16 = 0;

/// Container flag: payload is compressed with deterministic `BXLZ` block coding.
pub const RECORDING_FLAG_COMPRESSED: u32 = 1 << 0;
/// Container flag: at least one frame carries a deterministic command-stream payload.
pub const RECORDING_FLAG_HAS_COMMANDS: u32 = 1 << 1;
/// Container flag: at least one frame carries an embedded [`RecordingStepProfile`].
pub const RECORDING_FLAG_HAS_PROFILES: u32 = 1 << 2;

const KNOWN_FLAGS: u32 =
    RECORDING_FLAG_COMPRESSED | RECORDING_FLAG_HAS_COMMANDS | RECORDING_FLAG_HAS_PROFILES;

const HEADER_LEN: usize = 69;
const STREAM_HEADER_PREFIX_LEN: usize = 25; // 8 magic + 2 maj + 2 min + 1 kind + 4 flags + 4 dt + 4 label_len
const STREAM_CHUNK_PREFIX_LEN: usize = 21; // 1 tag + 4 idx + 4 flags + 4 frame_count + 8 payload_len
const STREAM_FOOTER_LEN: usize = 45; // 1 tag + 4 total_chunks + 8 total_frames + 32 stream_digest
const STREAM_TAG_FOOTER: u8 = 0x00;
const STREAM_TAG_CHUNK: u8 = 0x01;
const STREAM_CHUNK_DOMAIN: &[u8] = b"BARYXSTR.chunk.v1";
const STREAM_FOOTER_DOMAIN: &[u8] = b"BARYXSTR.footer.v1";
#[cfg(feature = "std")]
const STREAM_READ_CHUNK_BYTES: usize = 64 << 10;

const MAX_LABEL_BYTES: usize = 256;
const MAX_NOTE_BYTES: usize = 1024;
/// Maximum encoded command stream size per frame, including command headers.
pub const MAX_COMMAND_BYTES_PER_FRAME: usize = 4 << 20;
/// Fixed wire byte length of an embedded [`RecordingStepProfile`] record.
pub const RECORDING_STEP_PROFILE_BYTES: usize = 64;

/// Minimum allowed fixed simulation timestep in seconds (matches `World2d` / `World3d`).
pub const MIN_RECORDING_DT: f32 = 1.0e-8;
/// Maximum allowed fixed simulation timestep in seconds (matches `World2d` / `World3d`).
pub const MAX_RECORDING_DT: f32 = 1.0e3;

const FRAME_FLAG_WORLD_STATE: u8 = 1 << 0;
const FRAME_FLAG_NOTE: u8 = 1 << 1;
const FRAME_FLAG_COMMANDS: u8 = 1 << 2;
const FRAME_FLAG_PROFILE: u8 = 1 << 3;
// V1 profiles used the same word for the retired extension count.
const FRAME_FLAG_CUSTOM_COUNT: u8 = 1 << 4;
const KNOWN_FRAME_FLAGS: u8 = FRAME_FLAG_WORLD_STATE
    | FRAME_FLAG_NOTE
    | FRAME_FLAG_COMMANDS
    | FRAME_FLAG_PROFILE
    | FRAME_FLAG_CUSTOM_COUNT;

#[inline]
fn canonical_f32_bits(v: f32) -> u32 {
    (if v == 0.0 { 0.0 } else { v }).to_bits()
}
