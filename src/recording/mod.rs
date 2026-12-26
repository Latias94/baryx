//! Offline deterministic recording (`BARYXREC` v1 & streaming `BARYXSTR` v1), command-stream
//! replay, embedded step profiling, keyframe seeking, and dual-peer 1-ULP diffing.
//!
//! Records monotonically increasing simulation ticks alongside canonical 256-bit `ExactInternal`
//! BLAKE3 digests, embedded `BARYXWLD` keyframes, optional deterministic host command streams
//! (`RecordedCommand2d` / `RecordedCommand3d`), and optional
//! [`RecordingStepProfile`](baryx_foundation::binary::recording::RecordingStepProfile)
//! diagnostics. Two recordings from independent peers can be compared offline to pinpoint the
//! exact first diverging tick and first bit-level `WorldStateDiff2d` / `WorldStateDiff3d` field.

#[cfg(any(feature = "2d", feature = "3d"))]
use alloc::{
    string::{String, ToString},
    vec::Vec,
};
#[cfg(any(feature = "2d", feature = "3d"))]
use baryx_core::rollback::DigestMode;
#[cfg(any(feature = "2d", feature = "3d"))]
use baryx_foundation::binary::{BinaryReader, BinaryWriter, WorldKind};
#[cfg(any(feature = "2d", feature = "3d"))]
use baryx_foundation::error::PhysicsError;

pub use baryx_foundation::binary::compress::{COMPRESS_MAGIC, compress_block, decompress_block};
pub use baryx_foundation::binary::recording::{
    ChunkedRecordingDecoder, ChunkedRecordingWriter, DecodedRecording, MAX_COMMAND_BYTES_PER_FRAME,
    MAX_RECORDING_DT, MIN_RECORDING_DT, RECORDING_FLAG_COMPRESSED, RECORDING_FLAG_HAS_COMMANDS,
    RECORDING_FLAG_HAS_PROFILES, RECORDING_MAGIC, RECORDING_SCHEMA_MAJOR, RECORDING_SCHEMA_MINOR,
    RECORDING_STEP_PROFILE_BYTES, RecordingArchive, RecordingArchiveRef, RecordingDivergence,
    RecordingEncodeOptions, RecordingFrame, RecordingFrameRef, RecordingHeader, RecordingLimits,
    RecordingStepProfile, STREAM_RECORDING_MAGIC, StreamChunkConfig, decode_recording,
    decode_recording_owned, encode_recording, encode_recording_with_options, find_first_divergence,
};
#[cfg(feature = "std")]
pub use baryx_foundation::binary::recording::{
    StreamingRecordingError, StreamingRecordingReader, StreamingRecordingWriter,
};

#[cfg(any(feature = "2d", feature = "3d"))]
const MAX_COMMANDS_PER_FRAME: usize = 65_536;
#[cfg(any(feature = "2d", feature = "3d"))]
const MAX_CUSTOM_COMMAND_BYTES: usize = 1 << 20;
#[cfg(any(feature = "2d", feature = "3d"))]
const MAX_SHAPES_PER_CREATE: usize = 256;

/// Computes the exact IEEE-754 ULP distance between two canonical `f32` bit patterns,
/// returning `None` if either operand is `NaN` or infinite.
pub fn ulp_distance_f32(a_bits: u32, b_bits: u32) -> Option<u32> {
    let a = f32::from_bits(a_bits);
    let b = f32::from_bits(b_bits);
    if !a.is_finite() || !b.is_finite() {
        return None;
    }
    let ord = |bits: u32| -> i64 {
        let canon = if bits == 0x8000_0000 { 0 } else { bits };
        if (canon & 0x8000_0000) != 0 {
            -((canon & 0x7FFF_FFFF) as i64)
        } else {
            canon as i64
        }
    };
    Some(ord(a_bits).abs_diff(ord(b_bits)) as u32)
}

/// Computes the exact IEEE-754 ULP distance between two canonical `f64` bit patterns,
/// returning `None` if either operand is `NaN` or infinite.
pub fn ulp_distance_f64(a_bits: u64, b_bits: u64) -> Option<u64> {
    let a = f64::from_bits(a_bits);
    let b = f64::from_bits(b_bits);
    if !a.is_finite() || !b.is_finite() {
        return None;
    }
    let ord = |bits: u64| -> i128 {
        let canon = if bits == 0x8000_0000_0000_0000 {
            0
        } else {
            bits
        };
        if (canon & 0x8000_0000_0000_0000) != 0 {
            -((canon & 0x7FFF_FFFF_FFFF_FFFF) as i128)
        } else {
            canon as i128
        }
    };
    Some(ord(a_bits).abs_diff(ord(b_bits)) as u64)
}

#[cfg(any(feature = "2d", feature = "3d"))]
fn validate_recorder_params(fixed_dt: f32, label: &str) -> Result<(), PhysicsError> {
    if !fixed_dt.is_finite() {
        return Err(PhysicsError::NonFinite);
    }
    if !(MIN_RECORDING_DT..=MAX_RECORDING_DT).contains(&fixed_dt) || label.len() > 256 {
        return Err(PhysicsError::InvalidParameter);
    }
    Ok(())
}

#[cfg(any(feature = "2d", feature = "3d"))]
fn validate_note(note: Option<&str>) -> Result<Option<String>, PhysicsError> {
    match note {
        Some(text) if text.len() > 1024 => Err(PhysicsError::InvalidParameter),
        Some(text) => Ok(Some(text.to_string())),
        None => Ok(None),
    }
}

#[cfg(any(feature = "2d", feature = "3d"))]
fn body_type_to_u8(ty: baryx_core::solver_sets::BodyType) -> u8 {
    ty as u8
}

#[cfg(any(feature = "2d", feature = "3d"))]
fn body_type_from_u8(v: u8) -> Result<baryx_core::solver_sets::BodyType, PhysicsError> {
    use baryx_core::solver_sets::BodyType;
    match v {
        0 => Ok(BodyType::Static),
        1 => Ok(BodyType::Kinematic),
        2 => Ok(BodyType::Dynamic),
        _ => Err(PhysicsError::BinaryMalformed),
    }
}

#[cfg(any(feature = "2d", feature = "3d"))]
fn write_bool(w: &mut BinaryWriter<'_>, b: bool) -> Result<(), PhysicsError> {
    w.u8(u8::from(b))
}

#[cfg(any(feature = "2d", feature = "3d"))]
fn read_bool(r: &mut BinaryReader<'_>) -> Result<bool, PhysicsError> {
    match r.u8()? {
        0 => Ok(false),
        1 => Ok(true),
        _ => Err(PhysicsError::BinaryMalformed),
    }
}

#[cfg(any(feature = "2d", feature = "3d"))]
fn write_opt_f32(w: &mut BinaryWriter<'_>, val: Option<f32>) -> Result<(), PhysicsError> {
    match val {
        None => w.u8(0),
        Some(v) => {
            w.u8(1)?;
            w.finite_f32(v)
        }
    }
}

#[cfg(any(feature = "2d", feature = "3d"))]
fn read_opt_f32(r: &mut BinaryReader<'_>) -> Result<Option<f32>, PhysicsError> {
    match r.u8()? {
        0 => Ok(None),
        1 => Ok(Some(r.finite_f32()?)),
        _ => Err(PhysicsError::BinaryMalformed),
    }
}

#[cfg(any(feature = "2d", feature = "3d"))]
fn write_body_id(
    w: &mut BinaryWriter<'_>,
    id: baryx_foundation::id::BodyId,
) -> Result<(), PhysicsError> {
    w.u32(id.index)?;
    w.u32(id.generation)
}

#[cfg(any(feature = "2d", feature = "3d"))]
fn read_body_id(r: &mut BinaryReader<'_>) -> Result<baryx_foundation::id::BodyId, PhysicsError> {
    let index = r.u32()?;
    let generation = r.u32()?;
    Ok(baryx_foundation::id::BodyId::from_raw(index, generation))
}

#[cfg(any(feature = "2d", feature = "3d"))]
fn write_joint_id(
    w: &mut BinaryWriter<'_>,
    id: baryx_foundation::id::JointId,
) -> Result<(), PhysicsError> {
    w.u32(id.index)?;
    w.u32(id.generation)
}

#[cfg(any(feature = "2d", feature = "3d"))]
fn read_joint_id(r: &mut BinaryReader<'_>) -> Result<baryx_foundation::id::JointId, PhysicsError> {
    let index = r.u32()?;
    let generation = r.u32()?;
    Ok(baryx_foundation::id::JointId::from_raw(index, generation))
}

#[cfg(any(feature = "2d", feature = "3d"))]
#[derive(Clone, Debug)]
enum ReplayerStorage<'a> {
    Borrowed(RecordingArchiveRef<'a>),
    Owned(DecodedRecording),
}

#[cfg(any(feature = "2d", feature = "3d"))]
impl<'a> ReplayerStorage<'a> {
    fn decode(bytes: &'a [u8], limits: RecordingLimits) -> Result<Self, PhysicsError> {
        if bytes.len() >= 8 && &bytes[..8] == STREAM_RECORDING_MAGIC {
            return Ok(Self::Owned(decode_recording_owned(bytes, limits)?));
        }
        match decode_recording(bytes, limits) {
            Ok(borrowed) => Ok(Self::Borrowed(borrowed)),
            Err(PhysicsError::BinaryCapabilityMissing) => {
                Ok(Self::Owned(decode_recording_owned(bytes, limits)?))
            }
            Err(e) => Err(e),
        }
    }

    fn header(&self) -> RecordingHeader {
        match self {
            Self::Borrowed(a) => a.header,
            Self::Owned(o) => o.header,
        }
    }

    fn label(&self) -> &str {
        match self {
            Self::Borrowed(a) => a.label,
            Self::Owned(o) => &o.archive.label,
        }
    }

    fn frame_count(&self) -> usize {
        match self {
            Self::Borrowed(a) => a.frames.len(),
            Self::Owned(o) => o.archive.frames.len(),
        }
    }

    fn frame(&self, index: usize) -> Option<RecordingFrameRef<'_>> {
        match self {
            Self::Borrowed(a) => a.frames.get(index).copied(),
            Self::Owned(o) => o.archive.frames.get(index).map(RecordingFrame::as_ref),
        }
    }

    fn find_tick(&self, tick: u64) -> Option<usize> {
        match self {
            Self::Borrowed(a) => a.find_tick(tick),
            Self::Owned(o) => o.find_tick(tick),
        }
    }

    fn nearest_keyframe_at_or_before(&self, index: usize) -> Option<usize> {
        match self {
            Self::Borrowed(a) => a.nearest_keyframe_at_or_before(index),
            Self::Owned(o) => o.nearest_keyframe_at_or_before(index),
        }
    }

    fn archive_ref(&self) -> RecordingArchiveRef<'_> {
        match self {
            Self::Borrowed(a) => a.clone(),
            Self::Owned(o) => o.as_ref(),
        }
    }
}

/// 2D offline recording, command-stream replay, and dual-peer diffing helpers.
#[cfg(feature = "2d")]
mod d2;
#[cfg(all(feature = "2d", feature = "std"))]
pub use d2::StreamingWorldRecorder2d;
#[cfg(feature = "2d")]
pub use d2::{
    RecordedCommand2d, RecordingDiffReport2d, WorldRecorder2d, WorldReplayer2d, apply_commands_2d,
    apply_commands_2d_with_custom, capture_step_profile_2d, decode_commands_2d, diff_recordings_2d,
    diff_recordings_2d_with_limits, diff_recordings_2d_with_worlds, encode_commands_2d,
};

/// 3D offline recording, command-stream replay, and dual-peer diffing helpers.
#[cfg(feature = "3d")]
mod d3;
#[cfg(all(feature = "3d", feature = "std"))]
pub use d3::StreamingWorldRecorder3d;
#[cfg(feature = "3d")]
pub use d3::{
    RecordedCommand3d, RecordingDiffReport3d, WorldRecorder3d, WorldReplayer3d, apply_commands_3d,
    apply_commands_3d_with_custom, capture_step_profile_3d, decode_commands_3d, diff_recordings_3d,
    diff_recordings_3d_with_limits, diff_recordings_3d_with_worlds, encode_commands_3d,
};
