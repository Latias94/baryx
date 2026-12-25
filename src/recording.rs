//! Offline deterministic recording (`BARYXREC` v1), seeking playback, and dual-peer 1-ULP diffing.
//!
//! Records monotonically increasing simulation ticks alongside canonical 256-bit `ExactInternal`
//! BLAKE3 digests and embedded `BARYXWLD` keyframes. Two recordings from independent peers can be
//! compared offline to pinpoint the exact first diverging tick and first bit-level
//! `WorldStateDiff2d` / `WorldStateDiff3d` field.

extern crate alloc;

use alloc::{
    string::{String, ToString},
    vec::Vec,
};
use baryx_core::rollback::DigestMode;
use baryx_foundation::binary::WorldKind;
use baryx_foundation::error::PhysicsError;

pub use baryx_foundation::binary::recording::{
    MAX_RECORDING_DT, MIN_RECORDING_DT, RECORDING_MAGIC, RECORDING_SCHEMA_MAJOR,
    RECORDING_SCHEMA_MINOR, RecordingArchive, RecordingArchiveRef, RecordingDivergence,
    RecordingFrame, RecordingFrameRef, RecordingHeader, RecordingLimits, decode_recording,
    encode_recording, find_first_divergence,
};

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

fn validate_recorder_params(fixed_dt: f32, label: &str) -> Result<(), PhysicsError> {
    if !fixed_dt.is_finite() {
        return Err(PhysicsError::NonFinite);
    }
    if !(MIN_RECORDING_DT..=MAX_RECORDING_DT).contains(&fixed_dt) || label.len() > 256 {
        return Err(PhysicsError::InvalidParameter);
    }
    Ok(())
}

fn validate_note(note: Option<&str>) -> Result<Option<String>, PhysicsError> {
    match note {
        Some(text) if text.len() > 1024 => Err(PhysicsError::InvalidParameter),
        Some(text) => Ok(Some(text.to_string())),
        None => Ok(None),
    }
}

/// 2D offline recording, playback, and dual-peer diffing helpers.
#[cfg(feature = "2d")]
mod d2_rec {
    use super::*;
    use baryx_2d::{World2d, World2dSnapshot, WorldStateDiff2d, diff_world_state_2d};
    use baryx_core::scheduler::InlineScheduler;

    /// Records `World2d` ticks into a BLAKE3-authenticated `BARYXREC` v1 stream.
    #[derive(Clone, Debug)]
    pub struct WorldRecorder2d {
        archive: RecordingArchive,
        keyframe_interval: u64,
    }

    impl WorldRecorder2d {
        /// Creates a new 2D recorder with keyframe capture enabled on every recorded frame.
        pub fn try_new(fixed_dt: f32, label: &str) -> Result<Self, PhysicsError> {
            validate_recorder_params(fixed_dt, label)?;
            Ok(Self {
                archive: RecordingArchive {
                    world_kind: WorldKind::World2d,
                    fixed_dt,
                    label: label.to_string(),
                    frames: Vec::new(),
                },
                keyframe_interval: 1,
            })
        }

        /// Sets how often embedded `BARYXWLD` keyframes are written (`1` = every recorded frame).
        ///
        /// The first recorded frame always carries a keyframe regardless of `interval`.
        /// When recording worlds that receive external host inputs between keyframes, call
        /// [`Self::record_keyframe`] on input ticks or replay via
        /// [`WorldReplayer2d::restore_frame_with_stepper`].
        pub fn with_keyframe_interval(mut self, interval: u64) -> Self {
            self.keyframe_interval = interval.max(1);
            self
        }

        /// Appends the current `World2d` tick, embedding a `BARYXWLD` keyframe per the configured
        /// interval.
        pub fn record_frame(
            &mut self,
            world: &World2d,
            note: Option<&str>,
        ) -> Result<(), PhysicsError> {
            let embed_keyframe = self.archive.frames.is_empty()
                || (self.archive.frames.len() as u64).is_multiple_of(self.keyframe_interval);
            self.record_inner(world, note, embed_keyframe)
        }

        /// Appends the current `World2d` tick and unconditionally embeds a `BARYXWLD` keyframe.
        pub fn record_keyframe(
            &mut self,
            world: &World2d,
            note: Option<&str>,
        ) -> Result<(), PhysicsError> {
            self.record_inner(world, note, true)
        }

        fn record_inner(
            &mut self,
            world: &World2d,
            note: Option<&str>,
            embed_keyframe: bool,
        ) -> Result<(), PhysicsError> {
            let note = validate_note(note)?;
            let tick = world.step_index();
            if self
                .archive
                .frames
                .last()
                .is_some_and(|prev| tick <= prev.tick)
            {
                return Err(PhysicsError::InvalidParameter);
            }
            let digest = world.canonical_digest(DigestMode::ExactInternal)?;
            let world_state = if embed_keyframe {
                let mut bytes = Vec::new();
                world.encode_binary_state(&mut bytes)?;
                Some(bytes)
            } else {
                None
            };
            self.archive.frames.push(RecordingFrame {
                tick,
                digest,
                world_state,
                note,
            });
            Ok(())
        }

        /// Encodes the accumulated recording into `out` atomically.
        pub fn encode(&self, out: &mut Vec<u8>) -> Result<(), PhysicsError> {
            encode_recording(&self.archive, out)
        }

        /// Encodes the accumulated recording into a newly allocated byte vector.
        pub fn to_bytes(&self) -> Result<Vec<u8>, PhysicsError> {
            let mut out = Vec::new();
            self.encode(&mut out)?;
            Ok(out)
        }

        /// Read-only access to the underlying recording archive.
        pub fn archive(&self) -> &RecordingArchive {
            &self.archive
        }

        /// Number of frames recorded so far.
        pub fn frame_count(&self) -> usize {
            self.archive.frames.len()
        }

        /// Clears recorded frames while preserving the header configuration.
        pub fn clear(&mut self) {
            self.archive.frames.clear();
        }
    }

    /// Zero-copy `BARYXREC` v1 replayer for `World2d` streams.
    #[derive(Clone, Debug)]
    pub struct WorldReplayer2d<'a> {
        archive: RecordingArchiveRef<'a>,
        limits: RecordingLimits,
    }

    impl<'a> WorldReplayer2d<'a> {
        /// Validates and opens a `BARYXREC` v1 2D recording under default limits.
        pub fn from_bytes(bytes: &'a [u8]) -> Result<Self, PhysicsError> {
            Self::from_bytes_with_limits(bytes, RecordingLimits::default())
        }

        /// Validates and opens a `BARYXREC` v1 2D recording under explicit defensive limits.
        pub fn from_bytes_with_limits(
            bytes: &'a [u8],
            limits: RecordingLimits,
        ) -> Result<Self, PhysicsError> {
            let archive = decode_recording(bytes, limits)?;
            if archive.header.world_kind != WorldKind::World2d {
                return Err(PhysicsError::BinarySchema);
            }
            Ok(Self { archive, limits })
        }

        /// Validated recording header.
        pub fn header(&self) -> RecordingHeader {
            self.archive.header
        }

        /// Peer or session label.
        pub fn label(&self) -> &'a str {
            self.archive.label
        }

        /// Borrowed validated archive.
        pub fn archive(&self) -> &RecordingArchiveRef<'a> {
            &self.archive
        }

        /// Number of frames in this recording.
        pub fn frame_count(&self) -> usize {
            self.archive.frames.len()
        }

        /// Returns frame metadata at `index`.
        pub fn frame(&self, index: usize) -> Option<RecordingFrameRef<'a>> {
            self.archive.frames.get(index).copied()
        }

        /// Binary-searches for the frame index recorded at `tick`.
        pub fn find_tick(&self, tick: u64) -> Option<usize> {
            self.archive.find_tick(tick)
        }

        /// Atomically restores `world` to recorded frame `index`, decoding the nearest preceding
        /// `BARYXWLD` keyframe, stepping deterministically with `fixed_dt`, and verifying both
        /// `step_index()` and the 256-bit `ExactInternal` digest against the recorded frame.
        ///
        /// If decoding, stepping, or digest verification fails (for example, because external host
        /// inputs occurred between sparse keyframes), `world` is rolled back to its prior state
        /// and an error (`BinaryChecksum` on replay divergence) is returned.
        pub fn restore_frame(
            &self,
            index: usize,
            world: &mut World2d,
        ) -> Result<u64, PhysicsError> {
            self.restore_frame_with_stepper(index, world, |w, _next_tick, dt| {
                w.step(dt, &InlineScheduler)
            })
        }

        /// Like [`Self::restore_frame`], but delegates each intermediate tick between the nearest
        /// preceding keyframe and `index` to `stepper(world, target_step_tick, fixed_dt)` so
        /// callers can replay deterministic external inputs or extension controllers.
        pub fn restore_frame_with_stepper<F>(
            &self,
            index: usize,
            world: &mut World2d,
            mut stepper: F,
        ) -> Result<u64, PhysicsError>
        where
            F: FnMut(&mut World2d, u64, f32) -> Result<(), PhysicsError>,
        {
            let target = self
                .archive
                .frames
                .get(index)
                .ok_or(PhysicsError::InvalidParameter)?;
            let kf_idx = self
                .archive
                .nearest_keyframe_at_or_before(index)
                .ok_or(PhysicsError::BinaryMalformed)?;
            let kf = self.archive.frames[kf_idx];
            let blob = kf.world_state.ok_or(PhysicsError::BinaryMalformed)?;

            let mut backup = World2dSnapshot::default();
            world.capture_snapshot(&mut backup);

            let outcome = (|| -> Result<u64, PhysicsError> {
                world.decode_binary_state_with_limits(blob, self.limits.binary_limits)?;
                if world.step_index() != kf.tick {
                    return Err(PhysicsError::BinaryMalformed);
                }
                if world.canonical_digest(DigestMode::ExactInternal)? != kf.digest {
                    return Err(PhysicsError::BinaryChecksum);
                }
                let delta_ticks = target.tick.saturating_sub(kf.tick);
                for offset in 1..=delta_ticks {
                    stepper(world, kf.tick + offset, self.archive.header.fixed_dt)?;
                }
                if world.step_index() != target.tick {
                    return Err(PhysicsError::BinaryMalformed);
                }
                if world.canonical_digest(DigestMode::ExactInternal)? != target.digest {
                    return Err(PhysicsError::BinaryChecksum);
                }
                Ok(target.tick)
            })();

            if outcome.is_err() {
                let _ = world.restore_snapshot(&backup);
            }
            outcome
        }
    }

    /// Dual-peer 2D desync report combining frame-level divergence with exact 1-ULP state diff.
    #[derive(Clone, Debug, PartialEq)]
    pub struct RecordingDiffReport2d {
        /// First frame-level divergence between peer A and peer B.
        pub divergence: RecordingDivergence,
        /// Exact bit-level world state difference at the first diverging frame, when decodable.
        pub state_diff: Option<WorldStateDiff2d>,
        /// Reason field-level restoration did not produce a state diff (for example,
        /// [`PhysicsError::BinaryCapabilityMissing`] for unregistered extensions or
        /// [`PhysicsError::BinaryChecksum`] when sparse frames require external host inputs).
        pub diff_error: Option<PhysicsError>,
        /// Optional annotation on peer A at the diverging frame.
        pub note_a: Option<String>,
        /// Optional annotation on peer B at the diverging frame.
        pub note_b: Option<String>,
    }

    /// Compares two 2D `BARYXREC` v1 recordings under default limits and pinpoints the first
    /// diverging tick plus its first bit-level [`WorldStateDiff2d`] difference.
    pub fn diff_recordings_2d(
        a_bytes: &[u8],
        b_bytes: &[u8],
    ) -> Result<Option<RecordingDiffReport2d>, PhysicsError> {
        diff_recordings_2d_with_limits(a_bytes, b_bytes, RecordingLimits::default())
    }

    /// Compares two 2D `BARYXREC` v1 recordings under explicit defensive limits.
    pub fn diff_recordings_2d_with_limits(
        a_bytes: &[u8],
        b_bytes: &[u8],
        limits: RecordingLimits,
    ) -> Result<Option<RecordingDiffReport2d>, PhysicsError> {
        let mut wa = World2d::new();
        let mut wb = World2d::new();
        diff_recordings_2d_with_worlds(a_bytes, b_bytes, &mut wa, &mut wb, limits)
    }

    /// Compares two 2D `BARYXREC` v1 recordings using caller-provided preconfigured worlds (for
    /// example, worlds with registered rollback extensions).
    ///
    /// Frame-level `divergence`, `note_a`, and `note_b` are preserved even if restoring either
    /// world fails (for example, due to missing extension capability or sparse non-keyframe
    /// inputs); the failure reason is surfaced in [`RecordingDiffReport2d::diff_error`].
    pub fn diff_recordings_2d_with_worlds(
        a_bytes: &[u8],
        b_bytes: &[u8],
        world_a: &mut World2d,
        world_b: &mut World2d,
        limits: RecordingLimits,
    ) -> Result<Option<RecordingDiffReport2d>, PhysicsError> {
        let ra = WorldReplayer2d::from_bytes_with_limits(a_bytes, limits)?;
        let rb = WorldReplayer2d::from_bytes_with_limits(b_bytes, limits)?;
        let Some(divergence) = find_first_divergence(ra.archive(), rb.archive()) else {
            return Ok(None);
        };
        let (state_diff, diff_error, note_a, note_b) = match divergence {
            RecordingDivergence::DigestMismatch { frame_index, .. }
            | RecordingDivergence::TickMismatch { frame_index, .. } => {
                let fa = ra.frame(frame_index);
                let fb = rb.frame(frame_index);
                let (diff, err) = if ra
                    .archive()
                    .nearest_keyframe_at_or_before(frame_index)
                    .is_some()
                    && rb
                        .archive()
                        .nearest_keyframe_at_or_before(frame_index)
                        .is_some()
                {
                    match ra
                        .restore_frame(frame_index, world_a)
                        .and_then(|_| rb.restore_frame(frame_index, world_b))
                    {
                        Ok(_) => (diff_world_state_2d(world_a, world_b), None),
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
        Ok(Some(RecordingDiffReport2d {
            divergence,
            state_diff,
            diff_error,
            note_a,
            note_b,
        }))
    }
}

#[cfg(feature = "2d")]
pub use d2_rec::{
    RecordingDiffReport2d, WorldRecorder2d, WorldReplayer2d, diff_recordings_2d,
    diff_recordings_2d_with_limits, diff_recordings_2d_with_worlds,
};

/// 3D offline recording, playback, and dual-peer diffing helpers.
#[cfg(feature = "3d")]
mod d3_rec {
    use super::*;
    use baryx_3d::{
        CustomConstraintRegistry3d, World3d, World3dSnapshot, WorldStateDiff3d, diff_world_state_3d,
    };
    use baryx_core::scheduler::InlineScheduler;

    /// Records `World3d` ticks into a BLAKE3-authenticated `BARYXREC` v1 stream.
    #[derive(Clone, Debug)]
    pub struct WorldRecorder3d {
        archive: RecordingArchive,
        keyframe_interval: u64,
    }

    impl WorldRecorder3d {
        /// Creates a new 3D recorder with keyframe capture enabled on every recorded frame.
        pub fn try_new(fixed_dt: f32, label: &str) -> Result<Self, PhysicsError> {
            validate_recorder_params(fixed_dt, label)?;
            Ok(Self {
                archive: RecordingArchive {
                    world_kind: WorldKind::World3d,
                    fixed_dt,
                    label: label.to_string(),
                    frames: Vec::new(),
                },
                keyframe_interval: 1,
            })
        }

        /// Sets how often embedded `BARYXWLD` keyframes are written (`1` = every recorded frame).
        ///
        /// The first recorded frame always carries a keyframe regardless of `interval`.
        /// When recording worlds that receive external host inputs or extension controller steps
        /// between keyframes, call [`Self::record_keyframe`] on input ticks or replay via
        /// [`WorldReplayer3d::restore_frame_with_registry_and_stepper`].
        pub fn with_keyframe_interval(mut self, interval: u64) -> Self {
            self.keyframe_interval = interval.max(1);
            self
        }

        /// Appends the current `World3d` tick, embedding a `BARYXWLD` keyframe per the configured
        /// interval.
        pub fn record_frame(
            &mut self,
            world: &World3d,
            note: Option<&str>,
        ) -> Result<(), PhysicsError> {
            self.record_frame_with_registry(world, &CustomConstraintRegistry3d::new(), note)
        }

        /// Appends the current `World3d` tick using an explicit custom-constraint registry.
        pub fn record_frame_with_registry(
            &mut self,
            world: &World3d,
            registry: &CustomConstraintRegistry3d,
            note: Option<&str>,
        ) -> Result<(), PhysicsError> {
            let embed_keyframe = self.archive.frames.is_empty()
                || (self.archive.frames.len() as u64).is_multiple_of(self.keyframe_interval);
            self.record_inner(world, registry, note, embed_keyframe)
        }

        /// Appends the current `World3d` tick and unconditionally embeds a `BARYXWLD` keyframe.
        pub fn record_keyframe(
            &mut self,
            world: &World3d,
            note: Option<&str>,
        ) -> Result<(), PhysicsError> {
            self.record_inner(world, &CustomConstraintRegistry3d::new(), note, true)
        }

        fn record_inner(
            &mut self,
            world: &World3d,
            registry: &CustomConstraintRegistry3d,
            note: Option<&str>,
            embed_keyframe: bool,
        ) -> Result<(), PhysicsError> {
            let note = validate_note(note)?;
            let tick = world.step_index();
            if self
                .archive
                .frames
                .last()
                .is_some_and(|prev| tick <= prev.tick)
            {
                return Err(PhysicsError::InvalidParameter);
            }
            let digest = world.state_digest(DigestMode::ExactInternal)?;
            let world_state = if embed_keyframe {
                let mut bytes = Vec::new();
                world.encode_binary_state_with_registry(&mut bytes, registry)?;
                Some(bytes)
            } else {
                None
            };
            self.archive.frames.push(RecordingFrame {
                tick,
                digest,
                world_state,
                note,
            });
            Ok(())
        }

        /// Encodes the accumulated recording into `out` atomically.
        pub fn encode(&self, out: &mut Vec<u8>) -> Result<(), PhysicsError> {
            encode_recording(&self.archive, out)
        }

        /// Encodes the accumulated recording into a newly allocated byte vector.
        pub fn to_bytes(&self) -> Result<Vec<u8>, PhysicsError> {
            let mut out = Vec::new();
            self.encode(&mut out)?;
            Ok(out)
        }

        /// Read-only access to the underlying recording archive.
        pub fn archive(&self) -> &RecordingArchive {
            &self.archive
        }

        /// Number of frames recorded so far.
        pub fn frame_count(&self) -> usize {
            self.archive.frames.len()
        }

        /// Clears recorded frames while preserving the header configuration.
        pub fn clear(&mut self) {
            self.archive.frames.clear();
        }
    }

    /// Zero-copy `BARYXREC` v1 replayer for `World3d` streams.
    #[derive(Clone, Debug)]
    pub struct WorldReplayer3d<'a> {
        archive: RecordingArchiveRef<'a>,
        limits: RecordingLimits,
    }

    impl<'a> WorldReplayer3d<'a> {
        /// Validates and opens a `BARYXREC` v1 3D recording under default limits.
        pub fn from_bytes(bytes: &'a [u8]) -> Result<Self, PhysicsError> {
            Self::from_bytes_with_limits(bytes, RecordingLimits::default())
        }

        /// Validates and opens a `BARYXREC` v1 3D recording under explicit defensive limits.
        pub fn from_bytes_with_limits(
            bytes: &'a [u8],
            limits: RecordingLimits,
        ) -> Result<Self, PhysicsError> {
            let archive = decode_recording(bytes, limits)?;
            if archive.header.world_kind != WorldKind::World3d {
                return Err(PhysicsError::BinarySchema);
            }
            Ok(Self { archive, limits })
        }

        /// Validated recording header.
        pub fn header(&self) -> RecordingHeader {
            self.archive.header
        }

        /// Peer or session label.
        pub fn label(&self) -> &'a str {
            self.archive.label
        }

        /// Borrowed validated archive.
        pub fn archive(&self) -> &RecordingArchiveRef<'a> {
            &self.archive
        }

        /// Number of frames in this recording.
        pub fn frame_count(&self) -> usize {
            self.archive.frames.len()
        }

        /// Returns frame metadata at `index`.
        pub fn frame(&self, index: usize) -> Option<RecordingFrameRef<'a>> {
            self.archive.frames.get(index).copied()
        }

        /// Binary-searches for the frame index recorded at `tick`.
        pub fn find_tick(&self, tick: u64) -> Option<usize> {
            self.archive.find_tick(tick)
        }

        /// Atomically restores `world` to recorded frame `index`, decoding the nearest preceding
        /// `BARYXWLD` keyframe, stepping deterministically with `fixed_dt`, and verifying both
        /// `step_index()` and the 256-bit `ExactInternal` digest against the recorded frame.
        pub fn restore_frame(
            &self,
            index: usize,
            world: &mut World3d,
        ) -> Result<u64, PhysicsError> {
            self.restore_frame_with_registry(index, world, &CustomConstraintRegistry3d::new())
        }

        /// Atomically restores `world` to recorded frame `index` using an explicit custom-constraint
        /// registry.
        pub fn restore_frame_with_registry(
            &self,
            index: usize,
            world: &mut World3d,
            registry: &CustomConstraintRegistry3d,
        ) -> Result<u64, PhysicsError> {
            self.restore_frame_with_registry_and_stepper(
                index,
                world,
                registry,
                |w, _next_tick, dt| w.step_with_scheduler(dt, &InlineScheduler),
            )
        }

        /// Like [`Self::restore_frame_with_registry`], but delegates each intermediate tick
        /// between the nearest preceding keyframe and `index` to `stepper(world, target_step_tick, fixed_dt)`.
        pub fn restore_frame_with_registry_and_stepper<F>(
            &self,
            index: usize,
            world: &mut World3d,
            registry: &CustomConstraintRegistry3d,
            mut stepper: F,
        ) -> Result<u64, PhysicsError>
        where
            F: FnMut(&mut World3d, u64, f32) -> Result<(), PhysicsError>,
        {
            let target = self
                .archive
                .frames
                .get(index)
                .ok_or(PhysicsError::InvalidParameter)?;
            let kf_idx = self
                .archive
                .nearest_keyframe_at_or_before(index)
                .ok_or(PhysicsError::BinaryMalformed)?;
            let kf = self.archive.frames[kf_idx];
            let blob = kf.world_state.ok_or(PhysicsError::BinaryMalformed)?;

            let mut backup = World3dSnapshot::default();
            world.capture_snapshot(&mut backup);

            let outcome = (|| -> Result<u64, PhysicsError> {
                world.decode_binary_state_with_registry_and_limits(
                    blob,
                    registry,
                    self.limits.binary_limits,
                )?;
                if world.step_index() != kf.tick {
                    return Err(PhysicsError::BinaryMalformed);
                }
                if world.state_digest(DigestMode::ExactInternal)? != kf.digest {
                    return Err(PhysicsError::BinaryChecksum);
                }
                let delta_ticks = target.tick.saturating_sub(kf.tick);
                for offset in 1..=delta_ticks {
                    stepper(world, kf.tick + offset, self.archive.header.fixed_dt)?;
                }
                if world.step_index() != target.tick {
                    return Err(PhysicsError::BinaryMalformed);
                }
                if world.state_digest(DigestMode::ExactInternal)? != target.digest {
                    return Err(PhysicsError::BinaryChecksum);
                }
                Ok(target.tick)
            })();

            if outcome.is_err() {
                let _ = world.restore_snapshot(&backup);
            }
            outcome
        }
    }

    /// Dual-peer 3D desync report combining frame-level divergence with exact 1-ULP state diff.
    #[derive(Clone, Debug, PartialEq)]
    pub struct RecordingDiffReport3d {
        /// First frame-level divergence between peer A and peer B.
        pub divergence: RecordingDivergence,
        /// Exact bit-level world state difference at the first diverging frame, when decodable.
        pub state_diff: Option<WorldStateDiff3d>,
        /// Reason field-level restoration did not produce a state diff (for example,
        /// [`PhysicsError::BinaryCapabilityMissing`] for unregistered extensions or
        /// [`PhysicsError::BinaryChecksum`] when sparse frames require external host inputs).
        pub diff_error: Option<PhysicsError>,
        /// Optional annotation on peer A at the diverging frame.
        pub note_a: Option<String>,
        /// Optional annotation on peer B at the diverging frame.
        pub note_b: Option<String>,
    }

    /// Compares two 3D `BARYXREC` v1 recordings under default limits and pinpoints the first
    /// diverging tick plus its first bit-level [`WorldStateDiff3d`] difference.
    pub fn diff_recordings_3d(
        a_bytes: &[u8],
        b_bytes: &[u8],
    ) -> Result<Option<RecordingDiffReport3d>, PhysicsError> {
        diff_recordings_3d_with_limits(
            a_bytes,
            b_bytes,
            &CustomConstraintRegistry3d::new(),
            RecordingLimits::default(),
        )
    }

    /// Compares two 3D `BARYXREC` v1 recordings under explicit custom-constraint registry and
    /// defensive limits.
    pub fn diff_recordings_3d_with_limits(
        a_bytes: &[u8],
        b_bytes: &[u8],
        registry: &CustomConstraintRegistry3d,
        limits: RecordingLimits,
    ) -> Result<Option<RecordingDiffReport3d>, PhysicsError> {
        let mut wa = World3d::new();
        let mut wb = World3d::new();
        diff_recordings_3d_with_worlds(a_bytes, b_bytes, &mut wa, &mut wb, registry, limits)
    }

    /// Compares two 3D `BARYXREC` v1 recordings using caller-provided preconfigured worlds (for
    /// example, worlds with registered `SoftBodyController3d`, `VehicleController3d`, or other
    /// rollback extensions).
    ///
    /// Frame-level `divergence`, `note_a`, and `note_b` are preserved even if restoring either
    /// world fails; the failure reason is surfaced in [`RecordingDiffReport3d::diff_error`].
    pub fn diff_recordings_3d_with_worlds(
        a_bytes: &[u8],
        b_bytes: &[u8],
        world_a: &mut World3d,
        world_b: &mut World3d,
        registry: &CustomConstraintRegistry3d,
        limits: RecordingLimits,
    ) -> Result<Option<RecordingDiffReport3d>, PhysicsError> {
        let ra = WorldReplayer3d::from_bytes_with_limits(a_bytes, limits)?;
        let rb = WorldReplayer3d::from_bytes_with_limits(b_bytes, limits)?;
        let Some(divergence) = find_first_divergence(ra.archive(), rb.archive()) else {
            return Ok(None);
        };
        let (state_diff, diff_error, note_a, note_b) = match divergence {
            RecordingDivergence::DigestMismatch { frame_index, .. }
            | RecordingDivergence::TickMismatch { frame_index, .. } => {
                let fa = ra.frame(frame_index);
                let fb = rb.frame(frame_index);
                let (diff, err) = if ra
                    .archive()
                    .nearest_keyframe_at_or_before(frame_index)
                    .is_some()
                    && rb
                        .archive()
                        .nearest_keyframe_at_or_before(frame_index)
                        .is_some()
                {
                    match ra
                        .restore_frame_with_registry(frame_index, world_a, registry)
                        .and_then(|_| {
                            rb.restore_frame_with_registry(frame_index, world_b, registry)
                        }) {
                        Ok(_) => (diff_world_state_3d(world_a, world_b), None),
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
        Ok(Some(RecordingDiffReport3d {
            divergence,
            state_diff,
            diff_error,
            note_a,
            note_b,
        }))
    }
}

#[cfg(feature = "3d")]
pub use d3_rec::{
    RecordingDiffReport3d, WorldRecorder3d, WorldReplayer3d, diff_recordings_3d,
    diff_recordings_3d_with_limits, diff_recordings_3d_with_worlds,
};
