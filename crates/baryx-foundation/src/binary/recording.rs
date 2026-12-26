//! Deterministic, BLAKE3-authenticated offline recording container (`BARYXREC` v1)
//! and bounded-RAM streaming chunked container (`BARYXSTR` v1).
//!
//! Each archive captures a monotonically increasing sequence of simulation ticks for one
//! [`WorldKind`], storing the canonical 256-bit `ExactInternal` BLAKE3 state digest on every
//! recorded frame alongside optional embedded `BARYXWLD` keyframes, short UTF-8 annotations,
//! optional per-frame deterministic host command payloads, embedded [`RecordingStepProfile`]
//! diagnostics, and optional deterministic `BXLZ` block compression.
//!
//! Two recordings from independent peers can be scanned in $O(N)$ time without decoding world
//! payloads to pinpoint the exact first diverging tick, then decoded at that tick for 1-ULP
//! field-level diagnosis.

use crate::{
    binary::check_limit,
    binary::{
        BinaryLimits, BinaryReader, BinaryWriter, WorldKind,
        compress::{compress_block, decoded_len, decompress_block},
    },
    error::{BinaryLimitKind, PhysicsError},
};
use alloc::{string::String, vec::Vec};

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
const KNOWN_FRAME_FLAGS: u8 =
    FRAME_FLAG_WORLD_STATE | FRAME_FLAG_NOTE | FRAME_FLAG_COMMANDS | FRAME_FLAG_PROFILE;

/// Per-frame timing and solver diagnostic snapshot embedded in `BARYXREC` / `BARYXSTR` v1 frames.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct RecordingStepProfile {
    /// Broadphase / tree maintenance time in microseconds.
    pub broadphase_us: u64,
    /// Narrowphase contact generation time in microseconds.
    pub narrowphase_us: u64,
    /// Constraint solver time in microseconds.
    pub solver_us: u64,
    /// Total measured step time in microseconds.
    pub total_us: u64,
    /// Total live bodies in the world.
    pub body_count: u32,
    /// Live awake dynamic bodies.
    pub awake_count: u32,
    /// Live sleeping dynamic bodies.
    pub sleeping_count: u32,
    /// Live contact points across active and sleeping manifolds.
    pub contact_count: u32,
    /// Live joints across active and sleeping sets.
    pub joint_count: u32,
    /// Registered world extensions count.
    pub extension_count: u32,
    /// Deepest detected contact penetration in metres (`>= 0.0`, finite).
    pub max_penetration_m: f32,
    /// Peak normal contact impulse magnitude in N·s (`>= 0.0`, finite).
    pub max_contact_impulse: f32,
}

impl RecordingStepProfile {
    /// Validates finite non-negative floating-point diagnostics.
    pub fn validate(&self) -> Result<(), PhysicsError> {
        if !self.max_penetration_m.is_finite() || !self.max_contact_impulse.is_finite() {
            return Err(PhysicsError::NonFinite);
        }
        if self.max_penetration_m < 0.0 || self.max_contact_impulse < 0.0 {
            return Err(PhysicsError::InvalidParameter);
        }
        Ok(())
    }

    fn encode(&self, w: &mut BinaryWriter<'_>) -> Result<(), PhysicsError> {
        self.validate()?;
        w.u64(self.broadphase_us)?;
        w.u64(self.narrowphase_us)?;
        w.u64(self.solver_us)?;
        w.u64(self.total_us)?;
        w.u32(self.body_count)?;
        w.u32(self.awake_count)?;
        w.u32(self.sleeping_count)?;
        w.u32(self.contact_count)?;
        w.u32(self.joint_count)?;
        w.u32(self.extension_count)?;
        w.finite_f32(self.max_penetration_m)?;
        w.finite_f32(self.max_contact_impulse)?;
        Ok(())
    }

    fn decode(r: &mut BinaryReader<'_>) -> Result<Self, PhysicsError> {
        let broadphase_us = r.u64()?;
        let narrowphase_us = r.u64()?;
        let solver_us = r.u64()?;
        let total_us = r.u64()?;
        let body_count = r.u32()?;
        let awake_count = r.u32()?;
        let sleeping_count = r.u32()?;
        let contact_count = r.u32()?;
        let joint_count = r.u32()?;
        let extension_count = r.u32()?;
        let max_penetration_m = r.finite_f32()?;
        let max_contact_impulse = r.finite_f32()?;
        if max_penetration_m < 0.0 || max_contact_impulse < 0.0 {
            return Err(PhysicsError::BinaryMalformed);
        }
        Ok(Self {
            broadphase_us,
            narrowphase_us,
            solver_us,
            total_us,
            body_count,
            awake_count,
            sleeping_count,
            contact_count,
            joint_count,
            extension_count,
            max_penetration_m,
            max_contact_impulse,
        })
    }
}

/// Encoding options for [`encode_recording_with_options`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct RecordingEncodeOptions {
    /// Compress the archive payload using deterministic `BXLZ` block compression.
    pub compress: bool,
}

/// Defensive bounds enforced before allocating or iterating over untrusted `BARYXREC`/`BARYXSTR` bytes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RecordingLimits {
    /// Maximum number of recorded frames accepted in one archive or stream.
    pub max_frames: usize,
    /// Maximum total byte length of the archive (and of the decompressed payload).
    pub max_total_bytes: usize,
    /// Nested limits passed to `BARYXWLD` keyframe decoding.
    pub binary_limits: BinaryLimits,
}

impl Default for RecordingLimits {
    fn default() -> Self {
        Self {
            max_frames: 1 << 18,
            max_total_bytes: 256 << 20,
            binary_limits: BinaryLimits::default(),
        }
    }
}

impl RecordingLimits {
    /// Removes resource ceilings for trusted recordings and their keyframes.
    pub const fn unbounded() -> Self {
        Self {
            max_frames: usize::MAX,
            max_total_bytes: usize::MAX,
            binary_limits: BinaryLimits::unbounded(),
        }
    }
    /// Checks that the byte budget can accommodate an archive header.
    pub fn validate(self) -> Result<Self, PhysicsError> {
        check_limit(
            BinaryLimitKind::TotalBytes,
            HEADER_LEN,
            self.max_total_bytes,
        )?;
        Ok(self)
    }
}

/// Validated metadata header of a `BARYXREC` v1 or `BARYXSTR` v1 recording.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct RecordingHeader {
    /// Major schema version (`1`).
    pub schema_major: u16,
    /// Minor schema version (`0`).
    pub schema_minor: u16,
    /// World dimension and position precision recorded in this stream.
    pub world_kind: WorldKind,
    /// Container feature flags (`RECORDING_FLAG_*` bitmask).
    pub flags: u32,
    /// Fixed simulation timestep in seconds (`> 0.0`, finite).
    pub fixed_dt: f32,
    /// Number of sequential recorded frames in this archive (`0` for streaming headers before EOS).
    pub frame_count: u64,
}

/// Owned single-tick record stored inside a [`RecordingArchive`].
#[derive(Clone, Debug, PartialEq)]
pub struct RecordingFrame {
    /// Monotonically increasing simulation tick index.
    pub tick: u64,
    /// Canonical 256-bit `ExactInternal` BLAKE3 digest at `tick`.
    pub digest: [u8; 32],
    /// Optional embedded `BARYXWLD` v1 state frame for exact seeking and 1-ULP diffing.
    pub world_state: Option<Vec<u8>>,
    /// Optional short UTF-8 annotation (e.g. input/event marker, `<= 1024` bytes).
    pub note: Option<String>,
    /// Optional canonical binary command stream applied to produce `tick`.
    pub commands: Option<Vec<u8>>,
    /// Optional embedded step profile and world diagnostics captured at `tick`.
    pub profile: Option<RecordingStepProfile>,
}

impl RecordingFrame {
    /// Constructs a minimal frame without optional world state, note, commands, or profile.
    pub const fn new(tick: u64, digest: [u8; 32]) -> Self {
        Self {
            tick,
            digest,
            world_state: None,
            note: None,
            commands: None,
            profile: None,
        }
    }

    /// Borrows this owned frame as a [`RecordingFrameRef`].
    pub fn as_ref(&self) -> RecordingFrameRef<'_> {
        RecordingFrameRef {
            tick: self.tick,
            digest: self.digest,
            world_state: self.world_state.as_deref(),
            note: self.note.as_deref(),
            commands: self.commands.as_deref(),
            profile: self.profile,
        }
    }
}

/// Borrowed view of one recorded frame decoded directly from a `BARYXREC` byte slice.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct RecordingFrameRef<'a> {
    /// Monotonically increasing simulation tick index.
    pub tick: u64,
    /// Canonical 256-bit `ExactInternal` BLAKE3 digest at `tick`.
    pub digest: [u8; 32],
    /// Optional borrowed `BARYXWLD` v1 state frame slice.
    pub world_state: Option<&'a [u8]>,
    /// Optional borrowed UTF-8 note slice.
    pub note: Option<&'a str>,
    /// Optional borrowed deterministic command-stream payload.
    pub commands: Option<&'a [u8]>,
    /// Optional embedded step profile diagnostics.
    pub profile: Option<RecordingStepProfile>,
}

impl RecordingFrameRef<'_> {
    /// Converts this borrowed frame view into an owned [`RecordingFrame`].
    pub fn to_owned(&self) -> RecordingFrame {
        RecordingFrame {
            tick: self.tick,
            digest: self.digest,
            world_state: self.world_state.map(|s| s.to_vec()),
            note: self.note.map(String::from),
            commands: self.commands.map(|c| c.to_vec()),
            profile: self.profile,
        }
    }
}

/// Owned in-memory recording archive ready to encode or inspect.
#[derive(Clone, Debug, PartialEq)]
pub struct RecordingArchive {
    /// Dimension and precision marker of every embedded world frame.
    pub world_kind: WorldKind,
    /// Fixed simulation timestep in seconds (`> 0.0`, finite).
    pub fixed_dt: f32,
    /// Peer or session label (`<= 256` UTF-8 bytes).
    pub label: String,
    /// Strictly ascending tick frames.
    pub frames: Vec<RecordingFrame>,
}

/// Owned validated recording decoded from `BARYXREC` v1 (including compressed) or `BARYXSTR` v1.
#[derive(Clone, Debug, PartialEq)]
pub struct DecodedRecording {
    /// Validated wire header.
    pub header: RecordingHeader,
    /// Owned archive payload.
    pub archive: RecordingArchive,
}

impl DecodedRecording {
    /// Produces a borrowed [`RecordingArchiveRef`] view tied to `&self`.
    pub fn as_ref(&self) -> RecordingArchiveRef<'_> {
        RecordingArchiveRef {
            header: self.header,
            label: &self.archive.label,
            frames: self
                .archive
                .frames
                .iter()
                .map(RecordingFrame::as_ref)
                .collect(),
        }
    }

    /// Finds the frame index matching `tick` via binary search.
    pub fn find_tick(&self, tick: u64) -> Option<usize> {
        self.archive
            .frames
            .binary_search_by_key(&tick, |f| f.tick)
            .ok()
    }

    /// Finds the nearest keyframe index at or before `frame_index` that carries a `BARYXWLD` blob.
    pub fn nearest_keyframe_at_or_before(&self, frame_index: usize) -> Option<usize> {
        if self.archive.frames.is_empty() {
            return None;
        }
        let limit = frame_index.min(self.archive.frames.len() - 1);
        (0..=limit)
            .rev()
            .find(|&i| self.archive.frames[i].world_state.is_some())
    }
}

/// Borrowed validated `BARYXREC` archive with zero-copy access to embedded `BARYXWLD` blobs.
#[derive(Clone, Debug, PartialEq)]
pub struct RecordingArchiveRef<'a> {
    /// Validated fixed header.
    pub header: RecordingHeader,
    /// Peer or session label.
    pub label: &'a str,
    /// Validated strictly ascending frame views.
    pub frames: Vec<RecordingFrameRef<'a>>,
}

/// First frame-level divergence found when comparing two recordings.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RecordingDivergence {
    /// The two recordings target different world dimensions or precisions.
    WorldKindMismatch {
        /// World kind of recording A.
        a: WorldKind,
        /// World kind of recording B.
        b: WorldKind,
    },
    /// The two recordings used different fixed timesteps (compared by canonical `f32` bits).
    TimestepMismatch {
        /// Canonical `f32::to_bits()` timestep of recording A.
        a_bits: u32,
        /// Canonical `f32::to_bits()` timestep of recording B.
        b_bits: u32,
    },
    /// Frame indices aligned up to `frame_index`, where tick numbers diverged.
    TickMismatch {
        /// Zero-based frame index in both archives.
        frame_index: usize,
        /// Tick in recording A.
        tick_a: u64,
        /// Tick in recording B.
        tick_b: u64,
    },
    /// Same tick index, but the canonical 256-bit `ExactInternal` BLAKE3 state digests diverged.
    DigestMismatch {
        /// Zero-based frame index in both archives.
        frame_index: usize,
        /// Exact simulation tick where divergence first appeared.
        tick: u64,
        /// 256-bit BLAKE3 digest in recording A.
        digest_a: [u8; 32],
        /// 256-bit BLAKE3 digest in recording B.
        digest_b: [u8; 32],
    },
    /// All overlapping frames matched bit-for-bit, but one archive ended early.
    LengthMismatch {
        /// Frame count in recording A.
        frames_a: usize,
        /// Frame count in recording B.
        frames_b: usize,
    },
}

impl RecordingArchiveRef<'_> {
    /// Finds the frame index matching `tick` via binary search.
    pub fn find_tick(&self, tick: u64) -> Option<usize> {
        self.frames.binary_search_by_key(&tick, |f| f.tick).ok()
    }

    /// Finds the nearest keyframe index at or before `frame_index` that carries a `BARYXWLD` blob.
    pub fn nearest_keyframe_at_or_before(&self, frame_index: usize) -> Option<usize> {
        let limit = frame_index.min(self.frames.len().saturating_sub(1));
        if self.frames.is_empty() {
            return None;
        }
        (0..=limit)
            .rev()
            .find(|&i| self.frames[i].world_state.is_some())
    }

    /// Converts this borrowed archive view into an owned [`DecodedRecording`].
    pub fn to_owned(&self) -> DecodedRecording {
        DecodedRecording {
            header: self.header,
            archive: RecordingArchive {
                world_kind: self.header.world_kind,
                fixed_dt: self.header.fixed_dt,
                label: String::from(self.label),
                frames: self
                    .frames
                    .iter()
                    .map(RecordingFrameRef::to_owned)
                    .collect(),
            },
        }
    }
}

/// Compares two validated recording archives without decoding world payloads and returns the first
/// divergence, or `None` if headers, ticks, and all 256-bit BLAKE3 digests match bit-for-bit.
pub fn find_first_divergence(
    a: &RecordingArchiveRef<'_>,
    b: &RecordingArchiveRef<'_>,
) -> Option<RecordingDivergence> {
    if a.header.world_kind != b.header.world_kind {
        return Some(RecordingDivergence::WorldKindMismatch {
            a: a.header.world_kind,
            b: b.header.world_kind,
        });
    }
    let dt_a = canonical_f32_bits(a.header.fixed_dt);
    let dt_b = canonical_f32_bits(b.header.fixed_dt);
    if dt_a != dt_b {
        return Some(RecordingDivergence::TimestepMismatch {
            a_bits: dt_a,
            b_bits: dt_b,
        });
    }
    let shared = a.frames.len().min(b.frames.len());
    for frame_index in 0..shared {
        let fa = a.frames[frame_index];
        let fb = b.frames[frame_index];
        if fa.tick != fb.tick {
            return Some(RecordingDivergence::TickMismatch {
                frame_index,
                tick_a: fa.tick,
                tick_b: fb.tick,
            });
        }
        if fa.digest != fb.digest {
            return Some(RecordingDivergence::DigestMismatch {
                frame_index,
                tick: fa.tick,
                digest_a: fa.digest,
                digest_b: fb.digest,
            });
        }
    }
    if a.frames.len() != b.frames.len() {
        return Some(RecordingDivergence::LengthMismatch {
            frames_a: a.frames.len(),
            frames_b: b.frames.len(),
        });
    }
    None
}

fn validate_frame_for_encode(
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

fn encode_frame_into(w: &mut BinaryWriter<'_>, frame: &RecordingFrame) -> Result<(), PhysicsError> {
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
    if frame.profile.is_some() {
        flags |= FRAME_FLAG_PROFILE;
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

fn decode_frame_ref<'a>(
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
    if fflags & !KNOWN_FRAME_FLAGS != 0 {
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
            BinaryLimitKind::Commands,
            cmd_len,
            MAX_COMMAND_BYTES_PER_FRAME,
        )?;
        check_limit(BinaryLimitKind::TotalBytes, cmd_len, limits.max_total_bytes)?;
        Some(p.bytes(cmd_len)?)
    } else {
        None
    };
    let profile = if fflags & FRAME_FLAG_PROFILE != 0 {
        Some(RecordingStepProfile::decode(p)?)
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

    let mut raw_payload = Vec::new();
    {
        let mut w = BinaryWriter::new(&mut raw_payload);
        w.u32(archive.label.len() as u32)?;
        w.bytes(archive.label.as_bytes())?;
        for frame in &archive.frames {
            encode_frame_into(&mut w, frame)?;
        }
    }

    let wire_payload = if options.compress {
        let mut compressed = Vec::new();
        compress_block(&raw_payload, &mut compressed)?;
        compressed
    } else {
        raw_payload
    };

    let total = HEADER_LEN
        .checked_add(wire_payload.len())
        .ok_or(PhysicsError::CapacityExceeded)?;
    let mut bytes = Vec::new();
    bytes
        .try_reserve(total)
        .map_err(|_| PhysicsError::CapacityExceeded)?;
    bytes.extend_from_slice(RECORDING_MAGIC);
    bytes.extend_from_slice(&RECORDING_SCHEMA_MAJOR.to_le_bytes());
    bytes.extend_from_slice(&RECORDING_SCHEMA_MINOR.to_le_bytes());
    bytes.push(archive.world_kind as u8);
    bytes.extend_from_slice(&flags.to_le_bytes());
    bytes.extend_from_slice(&canonical_f32_bits(archive.fixed_dt).to_le_bytes());
    bytes.extend_from_slice(&(archive.frames.len() as u64).to_le_bytes());
    bytes.extend_from_slice(&(wire_payload.len() as u64).to_le_bytes());
    bytes.extend_from_slice(&[0u8; 32]);
    bytes.extend_from_slice(&wire_payload);

    let mut hasher = blake3::Hasher::new();
    hasher.update(&bytes[..37]);
    hasher.update(&wire_payload);
    bytes[37..HEADER_LEN].copy_from_slice(hasher.finalize().as_bytes());

    out.try_reserve(bytes.len().saturating_sub(out.len()))
        .map_err(|_| PhysicsError::CapacityExceeded)?;
    out.clear();
    out.extend_from_slice(&bytes);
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
fn decompress_recording(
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

fn build_stream_header_bytes(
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

fn build_stream_chunk_bytes(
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

fn build_stream_footer_bytes(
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
        self.prev_tick = check_prev;
        self.pending.push(frame);
        self.pending_est_bytes = self.pending_est_bytes.saturating_add(est);
        if self.pending.len() >= self.config.frames_per_chunk
            || self.pending_est_bytes >= self.config.max_chunk_bytes
        {
            self.flush_chunk()?;
        }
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

/// `std::io::{Read, Write}` streaming chunked recording reader and writer (`BARYXSTR` v1).
#[cfg(feature = "std")]
mod std_streaming {
    use super::*;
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
        pub fn write_frame(
            &mut self,
            frame: RecordingFrame,
        ) -> Result<(), StreamingRecordingError> {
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
        pub fn new(
            mut reader: R,
            limits: RecordingLimits,
        ) -> Result<Self, StreamingRecordingError> {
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

            let label =
                String::from_utf8(label_bytes).map_err(|_| PhysicsError::BinaryMalformed)?;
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
}

#[cfg(feature = "std")]
pub use std_streaming::{
    StreamingRecordingError, StreamingRecordingReader, StreamingRecordingWriter,
};

#[inline]
fn canonical_f32_bits(v: f32) -> u32 {
    (if v == 0.0 { 0.0 } else { v }).to_bits()
}

#[cfg(test)]
mod tests {
    use super::*;
    use alloc::{string::ToString, vec};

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
            extension_count: 1,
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
            StreamingRecordingReader::new(
                std::io::Cursor::new(&bad_major),
                RecordingLimits::default()
            ),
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
            binary_limits: BinaryLimits::default(),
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
            build_stream_header_bytes(WorldKind::World2d, 1.0 / 60.0, "flag-mismatch", false)
                .unwrap();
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

        let mut reader = StreamingRecordingReader::new(
            std::io::Cursor::new(&forged),
            RecordingLimits::default(),
        )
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
}
