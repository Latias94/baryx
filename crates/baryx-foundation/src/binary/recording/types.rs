use super::{HEADER_LEN, canonical_f32_bits};
use crate::{
    binary::{BinaryLimits, BinaryReader, BinaryWriter, WorldKind, check_limit},
    error::{BinaryLimitKind, PhysicsError},
};
use alloc::{string::String, vec::Vec};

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
    /// World-owned custom constraint count.
    pub custom_constraint_count: u32,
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

    pub(super) fn encode(&self, w: &mut BinaryWriter<'_>) -> Result<(), PhysicsError> {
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
        w.u32(self.custom_constraint_count)?;
        w.finite_f32(self.max_penetration_m)?;
        w.finite_f32(self.max_contact_impulse)?;
        Ok(())
    }

    pub(super) fn decode(
        r: &mut BinaryReader<'_>,
        custom_count: bool,
    ) -> Result<Self, PhysicsError> {
        let broadphase_us = r.u64()?;
        let narrowphase_us = r.u64()?;
        let solver_us = r.u64()?;
        let total_us = r.u64()?;
        let body_count = r.u32()?;
        let awake_count = r.u32()?;
        let sleeping_count = r.u32()?;
        let contact_count = r.u32()?;
        let joint_count = r.u32()?;
        let custom_constraint_count = r.u32()?;
        if custom_count != (custom_constraint_count != 0) {
            return Err(PhysicsError::BinaryMalformed);
        }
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
            custom_constraint_count,
            max_penetration_m,
            max_contact_impulse,
        })
    }
}

/// Encoding options for [`encode_recording_with_options`](super::encode_recording_with_options).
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
    /// Maximum encoded command-stream bytes accepted per recorded frame.
    pub max_command_bytes: usize,
    /// Nested limits passed to `BARYXWLD` keyframe decoding.
    pub binary_limits: BinaryLimits,
}

impl Default for RecordingLimits {
    fn default() -> Self {
        Self {
            max_frames: 1 << 18,
            max_total_bytes: 256 << 20,
            max_command_bytes: super::MAX_COMMAND_BYTES_PER_FRAME,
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
            max_command_bytes: usize::MAX,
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
