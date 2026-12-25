//! Deterministic, BLAKE3-authenticated offline recording container (`BARYXREC` v1).
//!
//! Each archive captures a monotonically increasing sequence of simulation ticks for one
//! [`WorldKind`], storing the canonical 256-bit `ExactInternal` BLAKE3 state digest on every
//! recorded frame alongside optional embedded `BARYXWLD` keyframes and short UTF-8 annotations.
//! Two recordings from independent peers can be scanned in $O(N)$ time without decoding world
//! payloads to pinpoint the exact first diverging tick, then decoded at that tick for 1-ULP
//! field-level diagnosis.

use crate::{
    binary::{BinaryLimits, BinaryReader, BinaryWriter, WorldKind},
    error::PhysicsError,
};
use alloc::{string::String, vec::Vec};

/// Fixed 8-byte wire magic for Baryx offline recordings.
pub const RECORDING_MAGIC: &[u8; 8] = b"BARYXREC";
/// Major recording container schema version.
pub const RECORDING_SCHEMA_MAJOR: u16 = 1;
/// Minor recording container schema version.
pub const RECORDING_SCHEMA_MINOR: u16 = 0;

const HEADER_LEN: usize = 69;
const MAX_LABEL_BYTES: usize = 256;
const MAX_NOTE_BYTES: usize = 1024;
/// Minimum allowed fixed simulation timestep in seconds (matches `World2d` / `World3d`).
pub const MIN_RECORDING_DT: f32 = 1.0e-8;
/// Maximum allowed fixed simulation timestep in seconds (matches `World2d` / `World3d`).
pub const MAX_RECORDING_DT: f32 = 1.0e3;
const FRAME_FLAG_WORLD_STATE: u8 = 1 << 0;
const FRAME_FLAG_NOTE: u8 = 1 << 1;

/// Defensive bounds enforced before allocating or iterating over untrusted `BARYXREC` bytes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RecordingLimits {
    /// Maximum number of recorded frames accepted in one archive.
    pub max_frames: usize,
    /// Maximum total byte length of the entire `BARYXREC` archive.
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
    /// Validates the limits themselves prior to decoding.
    pub fn validate(self) -> Result<Self, PhysicsError> {
        let binary_limits = self.binary_limits.validate()?;
        if self.max_frames == 0 || self.max_total_bytes < HEADER_LEN {
            return Err(PhysicsError::InvalidParameter);
        }
        Ok(Self {
            binary_limits,
            ..self
        })
    }
}

/// Validated metadata header of a `BARYXREC` v1 archive.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct RecordingHeader {
    /// Major schema version (`1`).
    pub schema_major: u16,
    /// Minor schema version (`0`).
    pub schema_minor: u16,
    /// World dimension and position precision recorded in this stream.
    pub world_kind: WorldKind,
    /// Reserved container flags (`0` in v1).
    pub flags: u32,
    /// Fixed simulation timestep in seconds (`> 0.0`, finite).
    pub fixed_dt: f32,
    /// Number of sequential recorded frames in this archive.
    pub frame_count: u64,
}

/// Owned single-tick record stored inside a [`RecordingArchive`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RecordingFrame {
    /// Monotonically increasing simulation tick index.
    pub tick: u64,
    /// Canonical 256-bit `ExactInternal` BLAKE3 digest at `tick`.
    pub digest: [u8; 32],
    /// Optional embedded `BARYXWLD` v1 state frame for exact seeking and 1-ULP diffing.
    pub world_state: Option<Vec<u8>>,
    /// Optional short UTF-8 annotation (e.g. input/event marker, `<= 1024` bytes).
    pub note: Option<String>,
}

/// Borrowed view of one recorded frame decoded directly from a `BARYXREC` byte slice.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RecordingFrameRef<'a> {
    /// Monotonically increasing simulation tick index.
    pub tick: u64,
    /// Canonical 256-bit `ExactInternal` BLAKE3 digest at `tick`.
    pub digest: [u8; 32],
    /// Optional borrowed `BARYXWLD` v1 state frame slice.
    pub world_state: Option<&'a [u8]>,
    /// Optional borrowed UTF-8 note slice.
    pub note: Option<&'a str>,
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

/// Borrowed validated `BARYXREC` v1 archive with zero-copy access to embedded `BARYXWLD` blobs.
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

/// Encodes a [`RecordingArchive`] into a BLAKE3-authenticated `BARYXREC` v1 byte stream.
///
/// The destination buffer `out` is replaced atomically only after full validation succeeds.
pub fn encode_recording(archive: &RecordingArchive, out: &mut Vec<u8>) -> Result<(), PhysicsError> {
    if !archive.fixed_dt.is_finite() {
        return Err(PhysicsError::NonFinite);
    }
    if !(MIN_RECORDING_DT..=MAX_RECORDING_DT).contains(&archive.fixed_dt)
        || archive.label.len() > MAX_LABEL_BYTES
    {
        return Err(PhysicsError::InvalidParameter);
    }
    let mut prev_tick: Option<u64> = None;
    for frame in &archive.frames {
        if prev_tick.is_some_and(|prev| frame.tick <= prev) {
            return Err(PhysicsError::InvalidParameter);
        }
        prev_tick = Some(frame.tick);
        if frame
            .note
            .as_ref()
            .is_some_and(|n| n.len() > MAX_NOTE_BYTES)
        {
            return Err(PhysicsError::InvalidParameter);
        }
    }

    let mut payload = Vec::new();
    {
        let mut w = BinaryWriter::new(&mut payload);
        w.u32(archive.label.len() as u32)?;
        w.bytes(archive.label.as_bytes())?;
        for frame in &archive.frames {
            w.u64(frame.tick)?;
            w.bytes(&frame.digest)?;
            let mut flags = 0u8;
            if frame.world_state.is_some() {
                flags |= FRAME_FLAG_WORLD_STATE;
            }
            if frame.note.is_some() {
                flags |= FRAME_FLAG_NOTE;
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
        }
    }

    let total = HEADER_LEN
        .checked_add(payload.len())
        .ok_or(PhysicsError::CapacityExceeded)?;
    let mut bytes = Vec::new();
    bytes
        .try_reserve(total)
        .map_err(|_| PhysicsError::CapacityExceeded)?;
    bytes.extend_from_slice(RECORDING_MAGIC);
    bytes.extend_from_slice(&RECORDING_SCHEMA_MAJOR.to_le_bytes());
    bytes.extend_from_slice(&RECORDING_SCHEMA_MINOR.to_le_bytes());
    bytes.push(archive.world_kind as u8);
    bytes.extend_from_slice(&0u32.to_le_bytes());
    bytes.extend_from_slice(&canonical_f32_bits(archive.fixed_dt).to_le_bytes());
    bytes.extend_from_slice(&(archive.frames.len() as u64).to_le_bytes());
    bytes.extend_from_slice(&(payload.len() as u64).to_le_bytes());
    bytes.extend_from_slice(&[0u8; 32]);
    bytes.extend_from_slice(&payload);

    let mut hasher = blake3::Hasher::new();
    hasher.update(&bytes[..37]);
    hasher.update(&payload);
    bytes[37..HEADER_LEN].copy_from_slice(hasher.finalize().as_bytes());

    out.try_reserve(bytes.len().saturating_sub(out.len()))
        .map_err(|_| PhysicsError::CapacityExceeded)?;
    out.clear();
    out.extend_from_slice(&bytes);
    Ok(())
}

/// Validates and decodes an untrusted `BARYXREC` v1 byte stream into zero-copy frame views.
pub fn decode_recording<'a>(
    bytes: &'a [u8],
    limits: RecordingLimits,
) -> Result<RecordingArchiveRef<'a>, PhysicsError> {
    let limits = limits.validate()?;
    if bytes.len() > limits.max_total_bytes {
        return Err(PhysicsError::CapacityExceeded);
    }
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
    if flags != 0 {
        return Err(PhysicsError::BinarySchema);
    }
    let fixed_dt = r.finite_f32()?;
    if !(MIN_RECORDING_DT..=MAX_RECORDING_DT).contains(&fixed_dt) {
        return Err(PhysicsError::BinaryMalformed);
    }
    let frame_count_u64 = r.u64()?;
    let frame_count =
        usize::try_from(frame_count_u64).map_err(|_| PhysicsError::CapacityExceeded)?;
    if frame_count > limits.max_frames {
        return Err(PhysicsError::CapacityExceeded);
    }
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
    for _ in 0..frame_count {
        let tick = p.u64()?;
        if prev_tick.is_some_and(|prev| tick <= prev) {
            return Err(PhysicsError::BinaryMalformed);
        }
        prev_tick = Some(tick);

        let digest: [u8; 32] = p
            .bytes(32)?
            .try_into()
            .map_err(|_| PhysicsError::BinaryMalformed)?;
        let fflags = p.u8()?;
        if fflags & !(FRAME_FLAG_WORLD_STATE | FRAME_FLAG_NOTE) != 0 {
            return Err(PhysicsError::BinaryMalformed);
        }
        let world_state = if fflags & FRAME_FLAG_WORLD_STATE != 0 {
            let state_len =
                usize::try_from(p.u64()?).map_err(|_| PhysicsError::CapacityExceeded)?;
            if state_len > limits.binary_limits.max_total_bytes {
                return Err(PhysicsError::CapacityExceeded);
            }
            Some(p.bytes(state_len)?)
        } else {
            None
        };
        let note = if fflags & FRAME_FLAG_NOTE != 0 {
            let note_len = p.u32()? as usize;
            if note_len > MAX_NOTE_BYTES {
                return Err(PhysicsError::BinaryMalformed);
            }
            Some(
                core::str::from_utf8(p.bytes(note_len)?)
                    .map_err(|_| PhysicsError::BinaryMalformed)?,
            )
        } else {
            None
        };
        frames.push(RecordingFrameRef {
            tick,
            digest,
            world_state,
            note,
        });
    }
    if p.remaining() != 0 {
        return Err(PhysicsError::BinaryMalformed);
    }

    Ok(RecordingArchiveRef {
        header: RecordingHeader {
            schema_major,
            schema_minor,
            world_kind,
            flags,
            fixed_dt,
            frame_count: frame_count_u64,
        },
        label,
        frames,
    })
}

#[inline]
fn canonical_f32_bits(v: f32) -> u32 {
    (if v == 0.0 { 0.0 } else { v }).to_bits()
}

#[cfg(test)]
mod tests {
    use super::*;
    use alloc::{string::ToString, vec};

    #[test]
    fn roundtrip_and_divergence_scan() {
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
                },
                RecordingFrame {
                    tick: 1,
                    digest: [0x22; 32],
                    world_state: None,
                    note: None,
                },
            ],
        };
        let mut bytes_a = Vec::new();
        encode_recording(&rec_a, &mut bytes_a).unwrap();

        let dec_a = decode_recording(&bytes_a, RecordingLimits::default()).unwrap();
        assert_eq!(dec_a.label, "peer-a");
        assert_eq!(dec_a.header.world_kind, WorldKind::World3d);
        assert_eq!(dec_a.frames.len(), 2);
        assert_eq!(dec_a.frames[0].world_state, Some(&[1, 2, 3, 4][..]));
        assert_eq!(dec_a.frames[0].note, Some("init"));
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
}
