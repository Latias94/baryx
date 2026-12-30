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
use baryx_core::CoefficientCombineRule;
#[cfg(any(feature = "2d", feature = "3d"))]
use baryx_foundation::binary::{BinaryLimits, BinaryReader, BinaryWriter, WorldKind, check_limit};
#[cfg(any(feature = "2d", feature = "3d"))]
use baryx_foundation::error::{BinaryLimitKind, PhysicsError};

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

#[cfg(feature = "3d")]
fn combine_rule_to_u8(r: CoefficientCombineRule) -> u8 {
    r as u8
}

#[cfg(feature = "3d")]
fn combine_rule_from_u8(v: u8) -> Result<CoefficientCombineRule, PhysicsError> {
    CoefficientCombineRule::from_u8(v).ok_or(PhysicsError::BinaryMalformed)
}

#[cfg(feature = "2d")]
fn write_opt_combine_rule(
    w: &mut BinaryWriter<'_>,
    rule: Option<CoefficientCombineRule>,
) -> Result<(), PhysicsError> {
    match rule {
        None => w.u8(0),
        Some(r) => w.u8((r as u8) + 1),
    }
}

#[cfg(feature = "2d")]
fn read_opt_combine_rule(
    r: &mut BinaryReader<'_>,
) -> Result<Option<CoefficientCombineRule>, PhysicsError> {
    match r.u8()? {
        0 => Ok(None),
        tag => CoefficientCombineRule::from_u8(tag - 1)
            .map(Some)
            .ok_or(PhysicsError::BinaryMalformed),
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
mod wire;

#[cfg(any(feature = "2d", feature = "3d"))]
#[derive(Clone, Debug)]
struct RecorderCore {
    archive: RecordingArchive,
    keyframe_interval: u64,
    capture_profiles: bool,
    compress: bool,
}

#[cfg(any(feature = "2d", feature = "3d"))]
impl RecorderCore {
    fn try_new(world_kind: WorldKind, fixed_dt: f32, label: &str) -> Result<Self, PhysicsError> {
        validate_recorder_params(fixed_dt, label)?;
        Ok(Self {
            archive: RecordingArchive {
                world_kind,
                fixed_dt,
                label: label.to_string(),
                frames: Vec::new(),
            },
            keyframe_interval: 1,
            capture_profiles: false,
            compress: false,
        })
    }

    fn set_keyframe_interval(&mut self, interval: u64) {
        self.keyframe_interval = interval.max(1);
    }

    fn set_profile_capture(&mut self, enabled: bool) {
        self.capture_profiles = enabled;
    }

    fn set_compression(&mut self, enabled: bool) {
        self.compress = enabled;
    }

    fn fixed_dt(&self) -> f32 {
        self.archive.fixed_dt
    }

    fn should_embed_keyframe(&self) -> bool {
        self.archive.frames.is_empty()
            || (self.archive.frames.len() as u64).is_multiple_of(self.keyframe_interval)
    }

    fn check_next_tick(&self, tick: u64) -> Result<(), PhysicsError> {
        if self
            .archive
            .frames
            .last()
            .is_some_and(|prev| tick <= prev.tick)
        {
            return Err(PhysicsError::InvalidParameter);
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn record_frame_prevalidated(
        &mut self,
        tick: u64,
        commands: Option<Vec<u8>>,
        note: Option<String>,
        embed_keyframe: bool,
        digest_fn: impl FnOnce() -> Result<[u8; 32], PhysicsError>,
        encode_state_fn: impl FnOnce(&mut Vec<u8>) -> Result<(), PhysicsError>,
        profile_fn: impl FnOnce() -> RecordingStepProfile,
    ) -> Result<(), PhysicsError> {
        self.check_next_tick(tick)?;
        let digest = digest_fn()?;
        let world_state = if embed_keyframe {
            let mut bytes = Vec::new();
            encode_state_fn(&mut bytes)?;
            Some(bytes)
        } else {
            None
        };
        let profile = self.capture_profiles.then(profile_fn);
        self.archive.frames.push(RecordingFrame {
            tick,
            digest,
            world_state,
            note,
            commands,
            profile,
        });
        Ok(())
    }

    fn encode(&self, out: &mut Vec<u8>) -> Result<(), PhysicsError> {
        encode_recording_with_options(
            &self.archive,
            RecordingEncodeOptions {
                compress: self.compress,
            },
            out,
        )
    }

    fn encode_with_options(
        &self,
        options: RecordingEncodeOptions,
        out: &mut Vec<u8>,
    ) -> Result<(), PhysicsError> {
        encode_recording_with_options(&self.archive, options, out)
    }

    fn to_bytes(&self) -> Result<Vec<u8>, PhysicsError> {
        let mut out = Vec::new();
        self.encode(&mut out)?;
        Ok(out)
    }

    fn to_chunked_bytes(&self, config: StreamChunkConfig) -> Result<Vec<u8>, PhysicsError> {
        let mut w = ChunkedRecordingWriter::try_new(
            self.archive.world_kind,
            self.archive.fixed_dt,
            &self.archive.label,
            config,
        )?;
        for f in &self.archive.frames {
            w.push_frame(f.clone())?;
        }
        w.finish()
    }

    fn archive(&self) -> &RecordingArchive {
        &self.archive
    }

    fn frame_count(&self) -> usize {
        self.archive.frames.len()
    }

    fn clear(&mut self) {
        self.archive.frames.clear();
    }
}

#[cfg(all(feature = "std", any(feature = "2d", feature = "3d")))]
struct StreamingRecorderCore<W: std::io::Write> {
    writer: StreamingRecordingWriter<W>,
    fixed_dt: f32,
    keyframe_interval: u64,
    capture_profiles: bool,
    frames_written: u64,
    last_tick: Option<u64>,
}

#[cfg(all(feature = "std", any(feature = "2d", feature = "3d")))]
impl<W: std::io::Write> StreamingRecorderCore<W> {
    fn try_new(
        writer: W,
        world_kind: WorldKind,
        fixed_dt: f32,
        label: &str,
        config: StreamChunkConfig,
    ) -> Result<Self, StreamingRecordingError> {
        let writer =
            StreamingRecordingWriter::try_new(writer, world_kind, fixed_dt, label, config)?;
        Ok(Self {
            writer,
            fixed_dt,
            keyframe_interval: 1,
            capture_profiles: false,
            frames_written: 0,
            last_tick: None,
        })
    }

    fn set_keyframe_interval(&mut self, interval: u64) {
        self.keyframe_interval = interval.max(1);
    }

    fn set_profile_capture(&mut self, enabled: bool) {
        self.capture_profiles = enabled;
    }

    fn fixed_dt(&self) -> f32 {
        self.fixed_dt
    }

    fn ensure_writable(&self) -> Result<(), StreamingRecordingError> {
        self.writer.ensure_writable()
    }

    fn check_next_tick(&self, tick: u64) -> Result<(), StreamingRecordingError> {
        if self.last_tick.is_some_and(|prev| tick <= prev) {
            return Err(PhysicsError::InvalidParameter.into());
        }
        Ok(())
    }

    fn write_frame_prevalidated(
        &mut self,
        tick: u64,
        commands: Option<Vec<u8>>,
        note: Option<String>,
        digest_fn: impl FnOnce() -> Result<[u8; 32], PhysicsError>,
        encode_state_fn: impl FnOnce(&mut Vec<u8>) -> Result<(), PhysicsError>,
        profile_fn: impl FnOnce() -> RecordingStepProfile,
    ) -> Result<(), StreamingRecordingError> {
        self.check_next_tick(tick)?;
        let embed_kf =
            self.frames_written == 0 || self.frames_written.is_multiple_of(self.keyframe_interval);
        let digest = digest_fn()?;
        let world_state = if embed_kf {
            let mut bytes = Vec::new();
            encode_state_fn(&mut bytes)?;
            Some(bytes)
        } else {
            None
        };
        let profile = self.capture_profiles.then(profile_fn);
        self.writer.write_frame(RecordingFrame {
            tick,
            digest,
            world_state,
            note,
            commands,
            profile,
        })?;
        self.frames_written += 1;
        self.last_tick = Some(tick);
        Ok(())
    }

    fn finish(self) -> Result<W, StreamingRecordingError> {
        self.writer.finish()
    }
}

#[cfg(any(feature = "2d", feature = "3d"))]
#[derive(Clone, Debug)]
enum ReplayerStorage<'a> {
    Borrowed(RecordingArchiveRef<'a>),
    Owned(DecodedRecording),
    Source(&'a OwnedRecording),
}

#[cfg(any(feature = "2d", feature = "3d"))]
impl<'a> ReplayerStorage<'a> {
    fn from_decoded(
        decoded: DecodedRecording,
        limits: RecordingLimits,
    ) -> Result<Self, PhysicsError> {
        let limits = limits.validate()?;
        if decoded.header.schema_major != RECORDING_SCHEMA_MAJOR
            || decoded.header.schema_minor != RECORDING_SCHEMA_MINOR
        {
            return Err(PhysicsError::BinarySchema);
        }
        let known_flags =
            RECORDING_FLAG_COMPRESSED | RECORDING_FLAG_HAS_COMMANDS | RECORDING_FLAG_HAS_PROFILES;
        if (decoded.header.flags & !known_flags) != 0 {
            return Err(PhysicsError::BinarySchema);
        }
        let dt = decoded.header.fixed_dt;
        if !dt.is_finite()
            || !(MIN_RECORDING_DT..=MAX_RECORDING_DT).contains(&dt)
            || decoded.archive.world_kind != decoded.header.world_kind
            || decoded.archive.fixed_dt.to_bits() != dt.to_bits()
            || decoded.archive.label.len() > 256
        {
            return Err(PhysicsError::BinaryMalformed);
        }
        let frame_count = decoded.archive.frames.len();
        if decoded.header.frame_count != frame_count as u64 {
            return Err(PhysicsError::BinaryMalformed);
        }
        if frame_count > limits.max_frames {
            return Err(PhysicsError::BinaryLimitExceeded {
                kind: BinaryLimitKind::Frames,
                limit: limits.max_frames,
                requested: frame_count,
            });
        }
        let has_commands_flag = (decoded.header.flags & RECORDING_FLAG_HAS_COMMANDS) != 0;
        let has_profiles_flag = (decoded.header.flags & RECORDING_FLAG_HAS_PROFILES) != 0;
        let mut any_commands = false;
        let mut any_profiles = false;
        let mut prev_tick: Option<u64> = None;
        for f in &decoded.archive.frames {
            if prev_tick.is_some_and(|p| f.tick <= p) {
                return Err(PhysicsError::BinaryMalformed);
            }
            prev_tick = Some(f.tick);
            if f.note.as_deref().is_some_and(|n| n.len() > 1024) {
                return Err(PhysicsError::BinaryMalformed);
            }
            if let Some(cmds) = &f.commands {
                any_commands = true;
                if cmds.len() > limits.max_command_bytes {
                    return Err(PhysicsError::BinaryLimitExceeded {
                        kind: BinaryLimitKind::CommandBytes,
                        limit: limits.max_command_bytes,
                        requested: cmds.len(),
                    });
                }
            }
            if let Some(profile) = &f.profile {
                any_profiles = true;
                profile.validate()?;
            }
        }
        if any_commands != has_commands_flag || any_profiles != has_profiles_flag {
            return Err(PhysicsError::BinaryMalformed);
        }
        Ok(Self::Owned(decoded))
    }

    fn header(&self) -> RecordingHeader {
        match self {
            Self::Borrowed(a) => a.header,
            Self::Owned(o) => o.header,
            Self::Source(source) => source.header(),
        }
    }

    fn label(&self) -> &str {
        match self {
            Self::Borrowed(a) => a.label,
            Self::Owned(o) => &o.archive.label,
            Self::Source(source) => source.label(),
        }
    }

    fn frame_count(&self) -> usize {
        match self {
            Self::Borrowed(a) => a.frames.len(),
            Self::Owned(o) => o.archive.frames.len(),
            Self::Source(source) => source.frame_count(),
        }
    }

    fn frame(&self, index: usize) -> Option<RecordingFrameRef<'_>> {
        match self {
            Self::Borrowed(a) => a.frames.get(index).copied(),
            Self::Owned(o) => o.archive.frames.get(index).map(RecordingFrame::as_ref),
            Self::Source(source) => source.frame(index),
        }
    }

    fn find_tick(&self, tick: u64) -> Option<usize> {
        match self {
            Self::Borrowed(a) => a.find_tick(tick),
            Self::Owned(o) => o.find_tick(tick),
            Self::Source(source) => source.find_tick(tick),
        }
    }

    fn nearest_keyframe_at_or_before(&self, index: usize) -> Option<usize> {
        match self {
            Self::Borrowed(a) => a.nearest_keyframe_at_or_before(index),
            Self::Owned(o) => o.nearest_keyframe_at_or_before(index),
            Self::Source(source) => source.nearest_keyframe_at_or_before(index),
        }
    }

    fn archive_ref(&self) -> RecordingArchiveRef<'_> {
        match self {
            Self::Borrowed(a) => a.clone(),
            Self::Owned(o) => o.as_ref(),
            Self::Source(source) => source.archive_ref(),
        }
    }
}

#[cfg(any(feature = "2d", feature = "3d"))]
#[allow(clippy::type_complexity)]
fn diff_archives_with_restore<D>(
    view_a: &RecordingArchiveRef<'_>,
    view_b: &RecordingArchiveRef<'_>,
    mut restore_and_diff: impl FnMut(usize) -> Result<Option<D>, PhysicsError>,
) -> Option<(
    RecordingDivergence,
    Option<D>,
    Option<PhysicsError>,
    Option<String>,
    Option<String>,
)> {
    let divergence = find_first_divergence(view_a, view_b)?;
    let (state_diff, diff_error, note_a, note_b) = match divergence {
        RecordingDivergence::DigestMismatch { frame_index, .. }
        | RecordingDivergence::TickMismatch { frame_index, .. } => {
            let fa = view_a.frames.get(frame_index).copied();
            let fb = view_b.frames.get(frame_index).copied();
            let (diff, err) = if view_a.nearest_keyframe_at_or_before(frame_index).is_some()
                && view_b.nearest_keyframe_at_or_before(frame_index).is_some()
            {
                match restore_and_diff(frame_index) {
                    Ok(diff) => (diff, None),
                    Err(e) => (None, Some(e)),
                }
            } else {
                (None, None)
            };
            (
                diff,
                err,
                fa.and_then(|f| f.note.map(str::to_string)),
                fb.and_then(|f| f.note.map(str::to_string)),
            )
        }
        _ => (None, None, None, None),
    };
    Some((divergence, state_diff, diff_error, note_a, note_b))
}

#[cfg(any(feature = "2d", feature = "3d"))]
mod archive;
#[cfg(any(feature = "2d", feature = "3d"))]
#[macro_use]
mod ops;
#[cfg(any(feature = "2d", feature = "3d"))]
mod session;
#[cfg(any(feature = "2d", feature = "3d"))]
pub use archive::OwnedRecording;
#[cfg(any(feature = "2d", feature = "3d"))]
pub use session::ReplayOptions;

// Bind the dimension-specific command codecs and binary state API once. The
// recorder, streaming writer and replayer all use the same transaction contract.
#[cfg(any(feature = "2d", feature = "3d"))]
macro_rules! world_io {
    ($command:ty, $registry:ty, $encode:path, $decode:path, $run:path,
     $digest:expr, $keyframe:path, $restore:path) => {
        type Command = $command;
        type Registry = $registry;
        fn tick(&self) -> u64 {
            self.step_index()
        }
        fn digest(&self) -> Result<[u8; 32], PhysicsError> {
            ($digest)(self)
        }
        fn step(&mut self, dt: f32) -> Result<(), PhysicsError> {
            self.step_with_scheduler(dt, &InlineScheduler)
        }
        fn keyframe(
            &self,
            out: &mut Vec<u8>,
            registry: &Self::Registry,
        ) -> Result<(), PhysicsError> {
            $keyframe(self, out, registry)
        }
        fn restore(
            &mut self,
            bytes: &[u8],
            registry: &Self::Registry,
            limits: BinaryLimits,
        ) -> Result<(), PhysicsError> {
            $restore(self, bytes, registry, limits)
        }
        fn transaction<T, E: From<PhysicsError>>(
            &mut self,
            run: impl FnOnce(&mut Self) -> Result<T, E>,
        ) -> Result<T, E> {
            self.try_sync_transaction(run)
                .map_err(crate::TransactionError::into_error)
        }
        fn encode(commands: &[Self::Command], out: &mut Vec<u8>) -> Result<(), PhysicsError> {
            $encode(commands, out)
        }
        fn decode(bytes: &[u8], max_bytes: usize) -> Result<Vec<Self::Command>, PhysicsError> {
            $decode(bytes, max_bytes)
        }
        fn apply(
            &mut self,
            commands: &[Self::Command],
            handler: impl FnMut(&mut Self, u32, &[u8]) -> Result<(), PhysicsError>,
        ) -> Result<(), PhysicsError> {
            $run(self, commands, handler)
        }
    };
}

#[cfg(any(feature = "2d", feature = "3d"))]
macro_rules! diff_api {
    ($world:ty,$report:ty,$registry:ty,$core:ident,$compare:ident,$limits:ident,$registered:ident,$worlds:ident,$both:ident) => {
        /// Finds the first divergence under default defensive limits.
        pub fn $compare(a: &[u8], b: &[u8]) -> Result<Option<$report>, PhysicsError> {
            $limits(a, b, RecordingLimits::default())
        }
        /// Compares recordings under explicit limits.
        pub fn $limits(
            a: &[u8],
            b: &[u8],
            limits: RecordingLimits,
        ) -> Result<Option<$report>, PhysicsError> {
            $registered(a, b, &Default::default(), limits)
        }
        /// Uses registered codecs when restoring divergent frames.
        pub fn $registered(
            a: &[u8],
            b: &[u8],
            registry: &$registry,
            limits: RecordingLimits,
        ) -> Result<Option<$report>, PhysicsError> {
            $both(
                a,
                b,
                &mut <$world>::new(),
                &mut <$world>::new(),
                registry,
                limits,
            )
        }
        /// Restores divergent frames into caller-provided worlds.
        pub fn $worlds(
            a: &[u8],
            b: &[u8],
            wa: &mut $world,
            wb: &mut $world,
            limits: RecordingLimits,
        ) -> Result<Option<$report>, PhysicsError> {
            $both(a, b, wa, wb, &Default::default(), limits)
        }
        /// Uses caller-provided worlds, codecs and defensive limits.
        pub fn $both(
            a: &[u8],
            b: &[u8],
            wa: &mut $world,
            wb: &mut $world,
            registry: &$registry,
            limits: RecordingLimits,
        ) -> Result<Option<$report>, PhysicsError> {
            $core(a, b, wa, wb, registry, limits)
        }
    };
}

/// 2D offline recording, command-stream replay, and dual-peer diffing helpers.
#[cfg(feature = "2d")]
mod d2;
#[cfg(all(feature = "2d", feature = "std", feature = "f64-world"))]
pub use d2::StreamingWorldRecorder2dF64;
#[cfg(feature = "2d")]
pub use d2::{
    RecordedCommand2d, RecordingDiffReport2d, ReplayOptions2d, WorldRecorder2d,
    WorldRecorder2dCore, WorldReplayer2d, WorldReplayer2dCore, apply_commands_2d,
    apply_commands_2d_with_custom, capture_step_profile_2d, decode_commands_2d, diff_recordings_2d,
    diff_recordings_2d_with_limits, diff_recordings_2d_with_registry,
    diff_recordings_2d_with_worlds, diff_recordings_2d_with_worlds_and_registry,
    encode_commands_2d,
};
#[cfg(all(feature = "2d", feature = "f64-world"))]
pub use d2::{
    RecordedCommand2dF64, RecordingDiffReport2dF64, ReplayOptions2dF64, WorldRecorder2dF64,
    WorldReplayer2dF64, apply_commands_2d_f64, apply_commands_2d_f64_with_custom,
    decode_commands_2d_f64, diff_recordings_2d_f64, diff_recordings_2d_f64_with_limits,
    diff_recordings_2d_f64_with_registry, diff_recordings_2d_f64_with_worlds,
    diff_recordings_2d_f64_with_worlds_and_registry, encode_commands_2d_f64,
};
#[cfg(all(feature = "2d", feature = "std"))]
pub use d2::{StreamingWorldRecorder2d, StreamingWorldRecorder2dCore};

/// 3D offline recording, command-stream replay, and dual-peer diffing helpers.
#[cfg(feature = "3d")]
mod d3;
#[cfg(all(feature = "3d", feature = "std", feature = "f64-world"))]
pub use d3::StreamingWorldRecorder3dF64;
#[cfg(feature = "3d")]
pub use d3::{
    RecordedCommand3d, RecordingDiffReport3d, ReplayOptions3d, WorldRecorder3d,
    WorldRecorder3dCore, WorldReplayer3d, WorldReplayer3dCore, apply_commands_3d,
    apply_commands_3d_with_custom, capture_step_profile_3d, decode_commands_3d, diff_recordings_3d,
    diff_recordings_3d_with_limits, diff_recordings_3d_with_registry,
    diff_recordings_3d_with_worlds, diff_recordings_3d_with_worlds_and_registry,
    encode_commands_3d,
};
#[cfg(all(feature = "3d", feature = "f64-world"))]
pub use d3::{
    RecordedCommand3dF64, RecordingDiffReport3dF64, ReplayOptions3dF64, WorldRecorder3dF64,
    WorldReplayer3dF64, apply_commands_3d_f64, apply_commands_3d_f64_with_custom,
    decode_commands_3d_f64, diff_recordings_3d_f64, diff_recordings_3d_f64_with_limits,
    diff_recordings_3d_f64_with_registry, diff_recordings_3d_f64_with_worlds,
    diff_recordings_3d_f64_with_worlds_and_registry, encode_commands_3d_f64,
};
#[cfg(all(feature = "3d", feature = "std"))]
pub use d3::{StreamingWorldRecorder3d, StreamingWorldRecorder3dCore};

#[cfg(all(test, any(feature = "2d", feature = "3d")))]
mod replayer_storage_tests {
    use super::*;

    fn valid_decoded() -> DecodedRecording {
        let frame = RecordingFrame {
            tick: 1,
            digest: [0u8; 32],
            world_state: None,
            commands: None,
            profile: None,
            note: None,
        };
        DecodedRecording {
            header: RecordingHeader {
                schema_major: RECORDING_SCHEMA_MAJOR,
                schema_minor: RECORDING_SCHEMA_MINOR,
                world_kind: WorldKind::World3d,
                flags: 0,
                fixed_dt: 1.0 / 60.0,
                frame_count: 1,
            },
            archive: RecordingArchive {
                world_kind: WorldKind::World3d,
                fixed_dt: 1.0 / 60.0,
                label: "ok".into(),
                frames: alloc::vec![frame],
            },
        }
    }

    #[test]
    fn from_decoded_rejects_header_truncation_schema_flags_notes_and_profiles() {
        assert!(ReplayerStorage::from_decoded(valid_decoded(), RecordingLimits::default()).is_ok());

        // High bits in u64 frame_count must never truncate to match 1 on 32-bit/WASM32.
        let mut high_count = valid_decoded();
        high_count.header.frame_count = (1u64 << 32) + 1;
        assert_eq!(
            ReplayerStorage::from_decoded(high_count, RecordingLimits::default()).err(),
            Some(PhysicsError::BinaryMalformed)
        );

        let mut bad_schema = valid_decoded();
        bad_schema.header.schema_major = RECORDING_SCHEMA_MAJOR + 1;
        assert_eq!(
            ReplayerStorage::from_decoded(bad_schema, RecordingLimits::default()).err(),
            Some(PhysicsError::BinarySchema)
        );

        let mut unknown_flag = valid_decoded();
        unknown_flag.header.flags = 1 << 15;
        assert_eq!(
            ReplayerStorage::from_decoded(unknown_flag, RecordingLimits::default()).err(),
            Some(PhysicsError::BinarySchema)
        );

        let mut flag_mismatch = valid_decoded();
        flag_mismatch.header.flags = RECORDING_FLAG_HAS_COMMANDS;
        assert_eq!(
            ReplayerStorage::from_decoded(flag_mismatch, RecordingLimits::default()).err(),
            Some(PhysicsError::BinaryMalformed)
        );

        let mut long_note = valid_decoded();
        long_note.archive.frames[0].note = Some("x".repeat(1025));
        assert_eq!(
            ReplayerStorage::from_decoded(long_note, RecordingLimits::default()).err(),
            Some(PhysicsError::BinaryMalformed)
        );

        let mut bad_profile = valid_decoded();
        bad_profile.header.flags = RECORDING_FLAG_HAS_PROFILES;
        bad_profile.archive.frames[0].profile = Some(RecordingStepProfile {
            max_penetration_m: f32::NAN,
            ..Default::default()
        });
        assert!(ReplayerStorage::from_decoded(bad_profile, RecordingLimits::default()).is_err());
    }
}
