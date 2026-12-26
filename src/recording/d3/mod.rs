mod commands;
mod wire;

pub use commands::{
    RecordedCommand3d, apply_commands_3d, apply_commands_3d_with_custom, decode_commands_3d,
    encode_commands_3d,
};

use super::*;
use baryx_3d::{CustomConstraintRegistry3d, World3d, WorldStateDiff3d, diff_world_state_3d};
use baryx_core::scheduler::InlineScheduler;
use baryx_foundation::math::{abs_f32, max_f32};
use commands::run_commands_3d;

/// Captures a [`RecordingStepProfile`] from `world.step_profile()`, `world.stats()`, and
/// active/sleeping contact manifolds.
pub fn capture_step_profile_3d(world: &World3d) -> RecordingStepProfile {
    let prof = world.step_profile();
    let stats = world.stats();
    let total_ns = prof.nanos.iter().copied().fold(0u64, u64::saturating_add);
    let broadphase_ns = prof.nanos[0].saturating_add(prof.nanos[8]);
    let narrowphase_ns = prof.nanos[1];
    let solver_ns = prof.nanos[5];
    let mut max_impulse = 0.0_f32;
    world.visit_contact_manifolds(|_, _, m| {
        for pt in m.points() {
            if pt.normal_impulse.is_finite() {
                max_impulse = max_f32(max_impulse, abs_f32(pt.normal_impulse));
            }
        }
    });
    let max_penetration_m = if prof.penetration.is_finite() && prof.penetration >= 0.0 {
        prof.penetration
    } else {
        0.0
    };
    RecordingStepProfile {
        broadphase_us: broadphase_ns / 1_000,
        narrowphase_us: narrowphase_ns / 1_000,
        solver_us: solver_ns / 1_000,
        total_us: total_ns / 1_000,
        body_count: stats.body_count.min(u32::MAX as usize) as u32,
        awake_count: stats.awake_dynamic_body_count.min(u32::MAX as usize) as u32,
        sleeping_count: stats.sleeping_dynamic_body_count.min(u32::MAX as usize) as u32,
        contact_count: stats.contact_point_count.min(u32::MAX as usize) as u32,
        joint_count: stats.joint_count.min(u32::MAX as usize) as u32,
        extension_count: 0,
        max_penetration_m,
        max_contact_impulse: max_impulse,
    }
}

/// Records `World3d` ticks into a BLAKE3-authenticated `BARYXREC` v1 stream.
#[derive(Clone, Debug)]
pub struct WorldRecorder3d {
    archive: RecordingArchive,
    keyframe_interval: u64,
    capture_profiles: bool,
    compress: bool,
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
            capture_profiles: false,
            compress: false,
        })
    }

    /// Sets how often embedded `BARYXWLD` keyframes are written (`1` = every recorded frame).
    pub fn with_keyframe_interval(mut self, interval: u64) -> Self {
        self.keyframe_interval = interval.max(1);
        self
    }

    /// Enables automatic per-frame [`RecordingStepProfile`] capture.
    pub fn with_profile_capture(mut self, enabled: bool) -> Self {
        self.capture_profiles = enabled;
        self
    }

    /// Enables deterministic `BXLZ` compression when encoding.
    pub fn with_compression(mut self, enabled: bool) -> Self {
        self.compress = enabled;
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

    /// Appends the current `World3d` tick together with deterministic pre-step commands.
    pub fn record_frame_with_commands(
        &mut self,
        world: &World3d,
        commands: &[RecordedCommand3d],
        note: Option<&str>,
    ) -> Result<(), PhysicsError> {
        let embed_keyframe = self.archive.frames.is_empty()
            || (self.archive.frames.len() as u64).is_multiple_of(self.keyframe_interval);
        let encoded_cmds = if commands.is_empty() {
            None
        } else {
            let mut buf = Vec::new();
            encode_commands_3d(commands, &mut buf)?;
            Some(buf)
        };
        self.record_inner(
            world,
            &CustomConstraintRegistry3d::new(),
            encoded_cmds,
            note,
            embed_keyframe,
        )
    }

    /// Applies `commands`, advances `world` by `fixed_dt`, and records the resulting frame
    /// together with the commands and optional step profile.
    pub fn step_and_record(
        &mut self,
        world: &mut World3d,
        commands: &[RecordedCommand3d],
        note: Option<&str>,
    ) -> Result<(), PhysicsError> {
        self.step_and_record_with_custom(world, commands, note, |_, _, _| Ok(()))
    }

    /// Like [`Self::step_and_record`], forwarding [`RecordedCommand3d::Custom`] commands to
    /// `custom_handler`.
    ///
    /// Atomic: pre-validates `note`, command encoding, and tick monotonicity before mutating
    /// `world`, and rolls `world` back to its prior snapshot if any apply, step, or record
    /// operation fails.
    pub fn step_and_record_with_custom<F>(
        &mut self,
        world: &mut World3d,
        commands: &[RecordedCommand3d],
        note: Option<&str>,
        custom_handler: F,
    ) -> Result<(), PhysicsError>
    where
        F: FnMut(&mut World3d, u32, &[u8]) -> Result<(), PhysicsError>,
    {
        let note_owned = validate_note(note)?;
        let encoded_cmds = if commands.is_empty() {
            None
        } else {
            let mut buf = Vec::new();
            encode_commands_3d(commands, &mut buf)?;
            Some(buf)
        };
        let expected_tick = world
            .step_index()
            .checked_add(1)
            .ok_or(PhysicsError::CapacityExceeded)?;
        if self
            .archive
            .frames
            .last()
            .is_some_and(|prev| expected_tick <= prev.tick)
        {
            return Err(PhysicsError::InvalidParameter);
        }

        world.try_sync_transaction(|world| {
            run_commands_3d(world, commands, custom_handler)?;
            world.step_with_scheduler(self.archive.fixed_dt, &InlineScheduler)?;
            let embed_keyframe = self.archive.frames.is_empty()
                || (self.archive.frames.len() as u64).is_multiple_of(self.keyframe_interval);
            self.record_inner_prevalidated(
                world,
                &CustomConstraintRegistry3d::new(),
                encoded_cmds,
                note_owned,
                embed_keyframe,
            )
        })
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
        self.record_inner(world, registry, None, note, embed_keyframe)
    }

    /// Appends the current `World3d` tick and unconditionally embeds a `BARYXWLD` keyframe.
    pub fn record_keyframe(
        &mut self,
        world: &World3d,
        note: Option<&str>,
    ) -> Result<(), PhysicsError> {
        self.record_inner(world, &CustomConstraintRegistry3d::new(), None, note, true)
    }

    fn record_inner(
        &mut self,
        world: &World3d,
        registry: &CustomConstraintRegistry3d,
        commands: Option<Vec<u8>>,
        note: Option<&str>,
        embed_keyframe: bool,
    ) -> Result<(), PhysicsError> {
        let note = validate_note(note)?;
        self.record_inner_prevalidated(world, registry, commands, note, embed_keyframe)
    }

    fn record_inner_prevalidated(
        &mut self,
        world: &World3d,
        registry: &CustomConstraintRegistry3d,
        commands: Option<Vec<u8>>,
        note: Option<String>,
        embed_keyframe: bool,
    ) -> Result<(), PhysicsError> {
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
        let profile = self
            .capture_profiles
            .then(|| capture_step_profile_3d(world));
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

    /// Encodes the accumulated recording into `out` atomically.
    pub fn encode(&self, out: &mut Vec<u8>) -> Result<(), PhysicsError> {
        encode_recording_with_options(
            &self.archive,
            RecordingEncodeOptions {
                compress: self.compress,
            },
            out,
        )
    }

    /// Encodes the accumulated recording with explicit options into `out` atomically.
    pub fn encode_with_options(
        &self,
        options: RecordingEncodeOptions,
        out: &mut Vec<u8>,
    ) -> Result<(), PhysicsError> {
        encode_recording_with_options(&self.archive, options, out)
    }

    /// Encodes the accumulated recording into a newly allocated byte vector.
    pub fn to_bytes(&self) -> Result<Vec<u8>, PhysicsError> {
        let mut out = Vec::new();
        self.encode(&mut out)?;
        Ok(out)
    }

    /// Encodes the accumulated recording into a `BARYXSTR` v1 streaming chunked byte vector.
    pub fn to_chunked_bytes(&self, config: StreamChunkConfig) -> Result<Vec<u8>, PhysicsError> {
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

/// Bounded-RAM `std::io::Write` streaming 3D recorder emitting `BARYXSTR` v1 chunks.
/// Discard this recorder and the partial stream after an I/O error.
#[cfg(feature = "std")]
pub struct StreamingWorldRecorder3d<W: std::io::Write> {
    writer: StreamingRecordingWriter<W>,
    fixed_dt: f32,
    keyframe_interval: u64,
    capture_profiles: bool,
    frames_written: u64,
    last_tick: Option<u64>,
}

#[cfg(feature = "std")]
impl<W: std::io::Write> StreamingWorldRecorder3d<W> {
    /// Opens a streaming 3D recorder writing authenticated `BARYXSTR` v1 chunks to `writer`.
    pub fn try_new(
        writer: W,
        fixed_dt: f32,
        label: &str,
        config: StreamChunkConfig,
    ) -> Result<Self, StreamingRecordingError> {
        let writer =
            StreamingRecordingWriter::try_new(writer, WorldKind::World3d, fixed_dt, label, config)?;
        Ok(Self {
            writer,
            fixed_dt,
            keyframe_interval: 1,
            capture_profiles: false,
            frames_written: 0,
            last_tick: None,
        })
    }

    /// Configures sparse keyframe cadence (`1` = every frame).
    pub fn with_keyframe_interval(mut self, interval: u64) -> Self {
        self.keyframe_interval = interval.max(1);
        self
    }

    /// Enables automatic per-frame [`RecordingStepProfile`] capture.
    pub fn with_profile_capture(mut self, enabled: bool) -> Self {
        self.capture_profiles = enabled;
        self
    }

    /// Records the current `World3d` state and optional pre-step commands into the stream.
    pub fn record_frame(
        &mut self,
        world: &World3d,
        commands: &[RecordedCommand3d],
        note: Option<&str>,
    ) -> Result<(), StreamingRecordingError> {
        self.writer.ensure_writable()?;
        let note = validate_note(note)?;
        let encoded_cmds = if commands.is_empty() {
            None
        } else {
            let mut buf = Vec::new();
            encode_commands_3d(commands, &mut buf)?;
            Some(buf)
        };
        self.record_frame_prevalidated(world, encoded_cmds, note)
    }

    fn record_frame_prevalidated(
        &mut self,
        world: &World3d,
        encoded_cmds: Option<Vec<u8>>,
        note: Option<String>,
    ) -> Result<(), StreamingRecordingError> {
        let tick = world.step_index();
        if self.last_tick.is_some_and(|prev| tick <= prev) {
            return Err(PhysicsError::InvalidParameter.into());
        }
        let embed_kf =
            self.frames_written == 0 || self.frames_written.is_multiple_of(self.keyframe_interval);
        let digest = world.state_digest(DigestMode::ExactInternal)?;
        let world_state = if embed_kf {
            let mut bytes = Vec::new();
            world.encode_binary_state(&mut bytes)?;
            Some(bytes)
        } else {
            None
        };
        let profile = self
            .capture_profiles
            .then(|| capture_step_profile_3d(world));
        self.writer.write_frame(RecordingFrame {
            tick,
            digest,
            world_state,
            note,
            commands: encoded_cmds,
            profile,
        })?;
        self.frames_written += 1;
        self.last_tick = Some(tick);
        Ok(())
    }

    /// Applies `commands`, steps `world` by `fixed_dt`, and streams the resulting frame.
    ///
    /// Atomic with respect to `world`: pre-validates `note`, command encoding, and tick
    /// monotonicity before mutating `world`, and restores `world` from a snapshot if any
    /// apply, step, or stream write error occurs.
    pub fn step_and_record(
        &mut self,
        world: &mut World3d,
        commands: &[RecordedCommand3d],
        note: Option<&str>,
    ) -> Result<(), StreamingRecordingError> {
        self.writer.ensure_writable()?;
        let note_owned = validate_note(note)?;
        let encoded_cmds = if commands.is_empty() {
            None
        } else {
            let mut buf = Vec::new();
            encode_commands_3d(commands, &mut buf)?;
            Some(buf)
        };
        let expected_tick = world
            .step_index()
            .checked_add(1)
            .ok_or(PhysicsError::CapacityExceeded)?;
        if self.last_tick.is_some_and(|prev| expected_tick <= prev) {
            return Err(PhysicsError::InvalidParameter.into());
        }

        world.try_sync_transaction(|world| {
            run_commands_3d(world, commands, |_, _, _| Ok(()))?;
            world.step_with_scheduler(self.fixed_dt, &InlineScheduler)?;
            self.record_frame_prevalidated(world, encoded_cmds, note_owned)
        })
    }

    /// Finishes the stream, writes the authenticated EOS footer, and returns the writer.
    pub fn finish(self) -> Result<W, StreamingRecordingError> {
        self.writer.finish()
    }
}

/// `BARYXREC` v1 (including compressed) and `BARYXSTR` v1 replayer for `World3d` streams.
#[derive(Clone, Debug)]
pub struct WorldReplayer3d<'a> {
    storage: ReplayerStorage<'a>,
    limits: RecordingLimits,
}

impl<'a> WorldReplayer3d<'a> {
    /// Validates and opens a 3D recording (`BARYXREC` v1 or `BARYXSTR` v1) under default limits.
    pub fn from_bytes(bytes: &'a [u8]) -> Result<Self, PhysicsError> {
        Self::from_bytes_with_limits(bytes, RecordingLimits::default())
    }

    /// Opens a trusted recording without resource ceilings. Wire validation still applies.
    pub fn from_bytes_unchecked(bytes: &'a [u8]) -> Result<Self, PhysicsError> {
        Self::from_bytes_with_limits(bytes, RecordingLimits::unbounded())
    }

    /// Validates and opens a 3D recording under explicit defensive limits.
    pub fn from_bytes_with_limits(
        bytes: &'a [u8],
        limits: RecordingLimits,
    ) -> Result<Self, PhysicsError> {
        let storage = ReplayerStorage::decode(bytes, limits)?;
        if storage.header().world_kind != WorldKind::World3d {
            return Err(PhysicsError::BinarySchema);
        }
        Ok(Self { storage, limits })
    }

    /// Constructs a replayer directly from a previously decoded [`DecodedRecording`].
    pub fn from_decoded(
        decoded: DecodedRecording,
        limits: RecordingLimits,
    ) -> Result<Self, PhysicsError> {
        let limits = limits.validate()?;
        if decoded.header.world_kind != WorldKind::World3d {
            return Err(PhysicsError::BinarySchema);
        }
        Ok(Self {
            storage: ReplayerStorage::Owned(decoded),
            limits,
        })
    }

    /// Validated recording header.
    pub fn header(&self) -> RecordingHeader {
        self.storage.header()
    }

    /// Peer or session label.
    pub fn label(&self) -> &str {
        self.storage.label()
    }

    /// Borrowed validated archive view.
    pub fn archive_ref(&self) -> RecordingArchiveRef<'_> {
        self.storage.archive_ref()
    }

    /// Number of frames in this recording.
    pub fn frame_count(&self) -> usize {
        self.storage.frame_count()
    }

    /// Returns frame metadata at `index`.
    pub fn frame(&self, index: usize) -> Option<RecordingFrameRef<'_>> {
        self.storage.frame(index)
    }

    /// Binary-searches for the frame index recorded at `tick`.
    pub fn find_tick(&self, tick: u64) -> Option<usize> {
        self.storage.find_tick(tick)
    }

    /// Atomically restores `world` to recorded frame `index`, decoding the nearest preceding
    /// `BARYXWLD` keyframe, replaying any recorded command streams, stepping
    /// deterministically with `fixed_dt`, and verifying both `step_index()` and the 256-bit
    /// `ExactInternal` digest against the recorded frame.
    pub fn restore_frame(&self, index: usize, world: &mut World3d) -> Result<u64, PhysicsError> {
        self.restore_frame_with_registry(index, world, &CustomConstraintRegistry3d::new())
    }

    /// Like [`Self::restore_frame`], forwarding [`RecordedCommand3d::Custom`] payloads to
    /// `custom_handler`.
    pub fn restore_frame_with_custom_handler<H>(
        &self,
        index: usize,
        world: &mut World3d,
        mut custom_handler: H,
    ) -> Result<u64, PhysicsError>
    where
        H: FnMut(&mut World3d, u32, &[u8]) -> Result<(), PhysicsError>,
    {
        self.restore_inner(
            index,
            world,
            &CustomConstraintRegistry3d::new(),
            &mut custom_handler,
            |w, _next_tick, dt| w.step_with_scheduler(dt, &InlineScheduler),
        )
    }

    /// Atomically restores `world` to recorded frame `index` using an explicit custom-constraint
    /// registry.
    pub fn restore_frame_with_registry(
        &self,
        index: usize,
        world: &mut World3d,
        registry: &CustomConstraintRegistry3d,
    ) -> Result<u64, PhysicsError> {
        self.restore_inner(
            index,
            world,
            registry,
            &mut |_, _, _| Ok(()),
            |w, _next_tick, dt| w.step_with_scheduler(dt, &InlineScheduler),
        )
    }

    /// Like [`Self::restore_frame_with_registry`], delegating each intermediate tick between
    /// the nearest preceding keyframe and `index` to `stepper(world, target_step_tick, fixed_dt)`.
    /// Standard commands run before the callback. Custom payloads are ignored.
    pub fn restore_frame_with_registry_and_stepper<F>(
        &self,
        index: usize,
        world: &mut World3d,
        registry: &CustomConstraintRegistry3d,
        stepper: F,
    ) -> Result<u64, PhysicsError>
    where
        F: FnMut(&mut World3d, u64, f32) -> Result<(), PhysicsError>,
    {
        self.restore_inner(index, world, registry, &mut |_, _, _| Ok(()), stepper)
    }

    fn restore_inner<H, F>(
        &self,
        index: usize,
        world: &mut World3d,
        registry: &CustomConstraintRegistry3d,
        custom_handler: &mut H,
        mut stepper: F,
    ) -> Result<u64, PhysicsError>
    where
        H: FnMut(&mut World3d, u32, &[u8]) -> Result<(), PhysicsError>,
        F: FnMut(&mut World3d, u64, f32) -> Result<(), PhysicsError>,
    {
        let target = self.frame(index).ok_or(PhysicsError::InvalidParameter)?;
        let kf_idx = self
            .storage
            .nearest_keyframe_at_or_before(index)
            .ok_or(PhysicsError::BinaryMalformed)?;
        let kf = self.frame(kf_idx).ok_or(PhysicsError::BinaryMalformed)?;
        let total_steps = target
            .tick
            .checked_sub(kf.tick)
            .ok_or(PhysicsError::BinaryMalformed)?;
        if total_steps > self.limits.max_frames as u64 {
            return Err(PhysicsError::BinaryLimitExceeded {
                kind: baryx_foundation::BinaryLimitKind::Frames,
                limit: self.limits.max_frames,
                requested: usize::try_from(total_steps).unwrap_or(usize::MAX),
            });
        }
        let blob = kf.world_state.ok_or(PhysicsError::BinaryMalformed)?;
        let dt = self.header().fixed_dt;

        world.try_sync_transaction(|world| {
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
            let mut cur_tick = kf.tick;
            for fi in (kf_idx + 1)..=index {
                let frame = self.frame(fi).ok_or(PhysicsError::BinaryMalformed)?;
                if frame.tick <= cur_tick || frame.tick > target.tick {
                    return Err(PhysicsError::BinaryMalformed);
                }
                for gap_tick in (cur_tick + 1)..frame.tick {
                    stepper(world, gap_tick, dt)?;
                }
                if let Some(cmd_bytes) = frame.commands {
                    let cmds = decode_commands_3d(cmd_bytes)?;
                    run_commands_3d(world, &cmds, &mut *custom_handler)?;
                }
                stepper(world, frame.tick, dt)?;
                cur_tick = frame.tick;
            }
            if world.step_index() != target.tick {
                return Err(PhysicsError::BinaryMalformed);
            }
            if world.state_digest(DigestMode::ExactInternal)? != target.digest {
                return Err(PhysicsError::BinaryChecksum);
            }
            Ok(target.tick)
        })
    }
}

/// Dual-peer 3D desync report combining frame-level divergence with exact 1-ULP state diff.
#[derive(Clone, Debug, PartialEq)]
pub struct RecordingDiffReport3d {
    /// First frame-level divergence between peer A and peer B.
    pub divergence: RecordingDivergence,
    /// Exact bit-level world state difference at the first diverging frame, when decodable.
    pub state_diff: Option<WorldStateDiff3d>,
    /// Reason field-level restoration did not produce a state diff.
    pub diff_error: Option<PhysicsError>,
    /// Optional annotation on peer A at the diverging frame.
    pub note_a: Option<String>,
    /// Optional annotation on peer B at the diverging frame.
    pub note_b: Option<String>,
}

/// Compares two 3D recordings under default limits and pinpoints the first diverging tick
/// plus its first bit-level [`WorldStateDiff3d`] difference.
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

/// Compares two 3D recordings under explicit custom-constraint registry and defensive limits.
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

/// Compares two 3D recordings using caller-provided preconfigured worlds.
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
    let view_a = ra.archive_ref();
    let view_b = rb.archive_ref();
    let Some(divergence) = find_first_divergence(&view_a, &view_b) else {
        return Ok(None);
    };
    let (state_diff, diff_error, note_a, note_b) = match divergence {
        RecordingDivergence::DigestMismatch { frame_index, .. }
        | RecordingDivergence::TickMismatch { frame_index, .. } => {
            let fa = ra.frame(frame_index);
            let fb = rb.frame(frame_index);
            let (diff, err) = if view_a.nearest_keyframe_at_or_before(frame_index).is_some()
                && view_b.nearest_keyframe_at_or_before(frame_index).is_some()
            {
                match ra
                    .restore_frame_with_registry(frame_index, world_a, registry)
                    .and_then(|_| rb.restore_frame_with_registry(frame_index, world_b, registry))
                {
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
