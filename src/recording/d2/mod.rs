mod wire;

// Keep two concrete enums so existing variant imports and unconstrained constructors
// still work. Only absolute positions and the command magic depend on precision.
mod commands {
    use super::wire::{read_vec2 as read_point, write_vec2 as write_point};
    use baryx_2d::{Transform2 as WorldTransform, Vec2 as WorldPoint, World2d as World};
    const CMD2D_MAGIC: &[u8; 4] = b"BC2D";
    include!("commands.rs");
}

#[cfg(feature = "f64-world")]
mod commands_f64 {
    use super::wire::{read_dvec2 as read_point, write_dvec2 as write_point};
    use baryx_2d::{
        DVec2 as WorldPoint, World2dF64 as World, WorldTransform2F64 as WorldTransform,
    };
    const CMD2D_MAGIC: &[u8; 4] = b"BD2D";
    include!("commands.rs");
}

#[cfg(feature = "f64-world")]
use commands_f64::run_commands_2d as run_commands_2d_f64;
#[cfg(feature = "f64-world")]
pub use commands_f64::{
    RecordedCommand2d as RecordedCommand2dF64, apply_commands_2d as apply_commands_2d_f64,
    apply_commands_2d_with_custom as apply_commands_2d_f64_with_custom,
    decode_commands_2d as decode_commands_2d_f64, encode_commands_2d as encode_commands_2d_f64,
};

pub use commands::{
    RecordedCommand2d, apply_commands_2d, apply_commands_2d_with_custom, decode_commands_2d,
    encode_commands_2d,
};

use super::*;
use baryx_2d::{CustomConstraintRegistry2d, World2d, WorldStateDiff2d, diff_world_state_2d};
#[cfg(feature = "f64-world")]
use baryx_2d::{World2dF64, diff_world_state_2d_f64};
use baryx_core::scheduler::InlineScheduler;
use baryx_foundation::math::{abs_f32, max_f32};
use commands::run_commands_2d;

/// Captures a [`RecordingStepProfile`] from `world.step_profile()`, `world.stats()`,
/// `world.custom_constraint_count()`, and active/sleeping contact manifolds.
pub fn capture_step_profile_2d(world: &World2d) -> RecordingStepProfile {
    let prof = world.step_profile();
    let stats = world.stats();
    let total_ns = prof.nanos.iter().copied().fold(0u64, u64::saturating_add);
    let broadphase_ns = prof.nanos[0].saturating_add(prof.nanos[6]);
    let narrowphase_ns = prof.nanos[1];
    let solver_ns = prof.nanos[4];
    let mut max_impulse = 0.0_f32;
    world.visit_contact_manifolds(|_, _, m| {
        for pt in m.points() {
            if pt.normal_impulse.is_finite() {
                max_impulse = max_f32(max_impulse, abs_f32(pt.normal_impulse));
            }
        }
    });
    let max_penetration_m = if prof.max_penetration.is_finite() && prof.max_penetration >= 0.0 {
        prof.max_penetration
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
        custom_constraint_count: world.custom_constraint_count().min(u32::MAX as usize) as u32,
        max_penetration_m,
        max_contact_impulse: max_impulse,
    }
}

/// Records `World2d` ticks into a BLAKE3-authenticated `BARYXREC` v1 stream.
#[derive(Clone, Debug)]
pub struct WorldRecorder2d {
    core: RecorderCore,
}

impl WorldRecorder2d {
    /// Creates a new 2D recorder with keyframe capture enabled on every recorded frame.
    ///
    /// # Errors
    ///
    /// Returns [`PhysicsError::NonFinite`] if `fixed_dt` is non-finite, or
    /// [`PhysicsError::InvalidParameter`] if `fixed_dt` is outside
    /// `[MIN_RECORDING_DT, MAX_RECORDING_DT]` or `label` exceeds 256 bytes.
    pub fn try_new(fixed_dt: f32, label: &str) -> Result<Self, PhysicsError> {
        Ok(Self {
            core: RecorderCore::try_new(WorldKind::World2d, fixed_dt, label)?,
        })
    }

    /// Sets how often embedded `BARYXWLD` keyframes are written (`1` = every recorded frame).
    ///
    /// The first recorded frame always carries a keyframe regardless of `interval`.
    pub fn with_keyframe_interval(mut self, interval: u64) -> Self {
        self.core.set_keyframe_interval(interval);
        self
    }

    /// Enables automatic per-frame [`RecordingStepProfile`] capture.
    pub fn with_profile_capture(mut self, enabled: bool) -> Self {
        self.core.set_profile_capture(enabled);
        self
    }

    /// Enables deterministic `BXLZ` compression when encoding.
    pub fn with_compression(mut self, enabled: bool) -> Self {
        self.core.set_compression(enabled);
        self
    }

    /// Appends the current `World2d` tick, embedding a `BARYXWLD` keyframe per the configured
    /// interval.
    ///
    /// # Errors
    ///
    /// Returns [`PhysicsError::InvalidParameter`] if `note` exceeds 1024 bytes or `world.step_index()`
    /// is not strictly greater than the previous recorded tick, or propagates world digest /
    /// keyframe encoding errors.
    pub fn record_frame(
        &mut self,
        world: &World2d,
        note: Option<&str>,
    ) -> Result<(), PhysicsError> {
        self.record_frame_with_registry(world, &CustomConstraintRegistry2d::new(), note)
    }

    /// Appends the current `World2d` tick using an explicit [`CustomConstraintRegistry2d`] when
    /// embedding keyframes.
    ///
    /// # Errors
    ///
    /// Returns [`PhysicsError::InvalidParameter`] on invalid `note` or non-monotonic tick, or
    /// propagates world digest / custom-constraint keyframe encoding errors.
    pub fn record_frame_with_registry(
        &mut self,
        world: &World2d,
        registry: &CustomConstraintRegistry2d,
        note: Option<&str>,
    ) -> Result<(), PhysicsError> {
        let embed_keyframe = self.core.should_embed_keyframe();
        self.record_inner(world, registry, None, note, embed_keyframe)
    }

    /// Appends the current `World2d` tick together with the deterministic pre-step command
    /// stream applied to reach this tick.
    ///
    /// # Errors
    ///
    /// Returns command-encoding, `note`, tick-monotonicity, digest, or keyframe-encoding errors.
    pub fn record_frame_with_commands(
        &mut self,
        world: &World2d,
        commands: &[RecordedCommand2d],
        note: Option<&str>,
    ) -> Result<(), PhysicsError> {
        let embed_keyframe = self.core.should_embed_keyframe();
        let encoded_cmds = if commands.is_empty() {
            None
        } else {
            let mut buf = Vec::new();
            encode_commands_2d(commands, &mut buf)?;
            Some(buf)
        };
        self.record_inner(
            world,
            &CustomConstraintRegistry2d::new(),
            encoded_cmds,
            note,
            embed_keyframe,
        )
    }

    /// Applies `commands`, advances `world` by `fixed_dt`, and records the resulting frame
    /// together with the commands and optional step profile.
    ///
    /// # Errors
    ///
    /// Pre-validates `note`, command encoding, and tick monotonicity before mutating `world`,
    /// rolling `world` back atomically if command execution, stepping, or recording fails.
    pub fn step_and_record(
        &mut self,
        world: &mut World2d,
        commands: &[RecordedCommand2d],
        note: Option<&str>,
    ) -> Result<(), PhysicsError> {
        self.step_and_record_with_custom(world, commands, note, |_, _, _| Ok(()))
    }

    /// Like [`Self::step_and_record`], forwarding [`RecordedCommand2d::Custom`] commands to
    /// `custom_handler`.
    ///
    /// Atomic: pre-validates `note`, command encoding, and tick monotonicity before mutating
    /// `world`, and rolls `world` back to its prior snapshot if any apply, step, or record
    /// operation fails.
    ///
    /// # Errors
    ///
    /// Returns any validation, command-apply, `custom_handler`, stepping, or recording error
    /// while leaving `world` restored to its pre-step snapshot.
    pub fn step_and_record_with_custom<F>(
        &mut self,
        world: &mut World2d,
        commands: &[RecordedCommand2d],
        note: Option<&str>,
        custom_handler: F,
    ) -> Result<(), PhysicsError>
    where
        F: FnMut(&mut World2d, u32, &[u8]) -> Result<(), PhysicsError>,
    {
        let note_owned = validate_note(note)?;
        let encoded_cmds = if commands.is_empty() {
            None
        } else {
            let mut buf = Vec::new();
            encode_commands_2d(commands, &mut buf)?;
            Some(buf)
        };
        let expected_tick = world
            .step_index()
            .checked_add(1)
            .ok_or(PhysicsError::CapacityExceeded)?;
        self.core.check_next_tick(expected_tick)?;
        let dt = self.core.fixed_dt();
        let registry = CustomConstraintRegistry2d::new();

        world.try_sync_transaction(|world| {
            run_commands_2d(world, commands, custom_handler)?;
            world.step_with_scheduler(dt, &InlineScheduler)?;
            let embed_keyframe = self.core.should_embed_keyframe();
            self.record_inner_prevalidated(
                world,
                &registry,
                encoded_cmds,
                note_owned,
                embed_keyframe,
            )
        })
    }

    /// Appends the current `World2d` tick and unconditionally embeds a `BARYXWLD` keyframe.
    ///
    /// # Errors
    ///
    /// Returns `note`, tick-monotonicity, digest, or keyframe-encoding errors.
    pub fn record_keyframe(
        &mut self,
        world: &World2d,
        note: Option<&str>,
    ) -> Result<(), PhysicsError> {
        self.record_inner(world, &CustomConstraintRegistry2d::new(), None, note, true)
    }

    fn record_inner(
        &mut self,
        world: &World2d,
        registry: &CustomConstraintRegistry2d,
        commands: Option<Vec<u8>>,
        note: Option<&str>,
        embed_keyframe: bool,
    ) -> Result<(), PhysicsError> {
        let note = validate_note(note)?;
        self.record_inner_prevalidated(world, registry, commands, note, embed_keyframe)
    }

    fn record_inner_prevalidated(
        &mut self,
        world: &World2d,
        registry: &CustomConstraintRegistry2d,
        commands: Option<Vec<u8>>,
        note: Option<String>,
        embed_keyframe: bool,
    ) -> Result<(), PhysicsError> {
        self.core.record_frame_prevalidated(
            world.step_index(),
            commands,
            note,
            embed_keyframe,
            || world.canonical_digest(DigestMode::ExactInternal),
            |bytes| world.encode_binary_state_with_registry(bytes, registry),
            || capture_step_profile_2d(world),
        )
    }

    /// Encodes the accumulated recording into `out` atomically.
    ///
    /// # Errors
    ///
    /// Propagates [`encode_recording_with_options`] errors if the archive violates wire bounds.
    pub fn encode(&self, out: &mut Vec<u8>) -> Result<(), PhysicsError> {
        self.core.encode(out)
    }

    /// Encodes the accumulated recording with explicit options into `out` atomically.
    ///
    /// # Errors
    ///
    /// Propagates [`encode_recording_with_options`] errors if the archive violates wire bounds.
    pub fn encode_with_options(
        &self,
        options: RecordingEncodeOptions,
        out: &mut Vec<u8>,
    ) -> Result<(), PhysicsError> {
        self.core.encode_with_options(options, out)
    }

    /// Encodes the accumulated recording into a newly allocated byte vector.
    ///
    /// # Errors
    ///
    /// Propagates [`Self::encode`] errors.
    pub fn to_bytes(&self) -> Result<Vec<u8>, PhysicsError> {
        self.core.to_bytes()
    }

    /// Encodes the accumulated recording into a `BARYXSTR` v1 streaming chunked byte vector.
    ///
    /// # Errors
    ///
    /// Returns [`PhysicsError::InvalidParameter`] or [`PhysicsError::CapacityExceeded`] if
    /// `config` or any chunk violates `BARYXSTR` limits.
    pub fn to_chunked_bytes(&self, config: StreamChunkConfig) -> Result<Vec<u8>, PhysicsError> {
        self.core.to_chunked_bytes(config)
    }

    /// Read-only access to the underlying recording archive.
    pub fn archive(&self) -> &RecordingArchive {
        self.core.archive()
    }

    /// Number of frames recorded so far.
    pub fn frame_count(&self) -> usize {
        self.core.frame_count()
    }

    /// Clears recorded frames while preserving the header configuration.
    pub fn clear(&mut self) {
        self.core.clear();
    }
}

/// Bounded-RAM `std::io::Write` streaming 2D recorder emitting `BARYXSTR` v1 chunks.
/// Discard this recorder and the partial stream after an I/O error.
#[cfg(feature = "std")]
pub struct StreamingWorldRecorder2d<W: std::io::Write> {
    core: StreamingRecorderCore<W>,
}

#[cfg(feature = "std")]
impl<W: std::io::Write> StreamingWorldRecorder2d<W> {
    /// Opens a streaming 2D recorder writing authenticated `BARYXSTR` v1 chunks to `writer`.
    ///
    /// # Errors
    ///
    /// Returns [`StreamingRecordingError`] if `fixed_dt`, `label`, or `config` is invalid or if
    /// writing the stream header fails.
    pub fn try_new(
        writer: W,
        fixed_dt: f32,
        label: &str,
        config: StreamChunkConfig,
    ) -> Result<Self, StreamingRecordingError> {
        Ok(Self {
            core: StreamingRecorderCore::try_new(
                writer,
                WorldKind::World2d,
                fixed_dt,
                label,
                config,
            )?,
        })
    }

    /// Configures sparse keyframe cadence (`1` = every frame).
    pub fn with_keyframe_interval(mut self, interval: u64) -> Self {
        self.core.set_keyframe_interval(interval);
        self
    }

    /// Enables automatic per-frame [`RecordingStepProfile`] capture.
    pub fn with_profile_capture(mut self, enabled: bool) -> Self {
        self.core.set_profile_capture(enabled);
        self
    }

    /// Records the current `World2d` state and optional pre-step commands into the stream.
    ///
    /// # Errors
    ///
    /// Returns [`StreamingRecordingError`] on non-monotonic tick, invalid `note`, command
    /// encoding failure, keyframe encoding failure, or underlying I/O failure.
    pub fn record_frame(
        &mut self,
        world: &World2d,
        commands: &[RecordedCommand2d],
        note: Option<&str>,
    ) -> Result<(), StreamingRecordingError> {
        self.record_frame_with_registry(world, &CustomConstraintRegistry2d::new(), commands, note)
    }

    /// Records the current `World2d` state using an explicit [`CustomConstraintRegistry2d`] and
    /// optional pre-step commands into the stream.
    ///
    /// # Errors
    ///
    /// Returns [`StreamingRecordingError`] on validation, encoding, or underlying I/O failure.
    pub fn record_frame_with_registry(
        &mut self,
        world: &World2d,
        registry: &CustomConstraintRegistry2d,
        commands: &[RecordedCommand2d],
        note: Option<&str>,
    ) -> Result<(), StreamingRecordingError> {
        self.core.ensure_writable()?;
        let note = validate_note(note)?;
        let encoded_cmds = if commands.is_empty() {
            None
        } else {
            let mut buf = Vec::new();
            encode_commands_2d(commands, &mut buf)?;
            Some(buf)
        };
        self.record_frame_prevalidated(world, registry, encoded_cmds, note)
    }

    fn record_frame_prevalidated(
        &mut self,
        world: &World2d,
        registry: &CustomConstraintRegistry2d,
        encoded_cmds: Option<Vec<u8>>,
        note: Option<String>,
    ) -> Result<(), StreamingRecordingError> {
        self.core.write_frame_prevalidated(
            world.step_index(),
            encoded_cmds,
            note,
            || world.canonical_digest(DigestMode::ExactInternal),
            |bytes| world.encode_binary_state_with_registry(bytes, registry),
            || capture_step_profile_2d(world),
        )
    }

    /// Applies `commands`, steps `world` by `fixed_dt`, and streams the resulting frame.
    ///
    /// Atomic with respect to `world`: pre-validates `note`, command encoding, and tick
    /// monotonicity before mutating `world`, and restores `world` from a snapshot if any
    /// apply, step, or stream write error occurs.
    ///
    /// # Errors
    ///
    /// Returns [`StreamingRecordingError`] on validation, command, stepping, encoding, or I/O
    /// errors while rolling `world` back atomically.
    pub fn step_and_record(
        &mut self,
        world: &mut World2d,
        commands: &[RecordedCommand2d],
        note: Option<&str>,
    ) -> Result<(), StreamingRecordingError> {
        self.core.ensure_writable()?;
        let note_owned = validate_note(note)?;
        let encoded_cmds = if commands.is_empty() {
            None
        } else {
            let mut buf = Vec::new();
            encode_commands_2d(commands, &mut buf)?;
            Some(buf)
        };
        let expected_tick = world
            .step_index()
            .checked_add(1)
            .ok_or(PhysicsError::CapacityExceeded)?;
        self.core.check_next_tick(expected_tick)?;
        let dt = self.core.fixed_dt();
        let registry = CustomConstraintRegistry2d::new();

        world.try_sync_transaction(|world| {
            run_commands_2d(world, commands, |_, _, _| Ok(()))?;
            world.step_with_scheduler(dt, &InlineScheduler)?;
            self.record_frame_prevalidated(world, &registry, encoded_cmds, note_owned)
        })
    }

    /// Finishes the stream, writes the authenticated EOS footer, and returns the writer.
    ///
    /// # Errors
    ///
    /// Returns [`StreamingRecordingError`] if flushing the final chunk or EOS footer fails.
    pub fn finish(self) -> Result<W, StreamingRecordingError> {
        self.core.finish()
    }
}

/// `BARYXREC` v1 (including compressed) and `BARYXSTR` v1 replayer for `World2d` streams.
#[derive(Clone, Debug)]
pub struct WorldReplayer2d<'a> {
    storage: ReplayerStorage<'a>,
    limits: RecordingLimits,
}

impl<'a> WorldReplayer2d<'a> {
    /// Validates and opens a 2D recording (`BARYXREC` v1 or `BARYXSTR` v1) under default limits.
    ///
    /// # Errors
    ///
    /// Returns [`PhysicsError::BinarySchema`] if the recording is not a `World2d` archive, or
    /// propagates recording decode, checksum, and limit errors.
    pub fn from_bytes(bytes: &'a [u8]) -> Result<Self, PhysicsError> {
        Self::from_bytes_with_limits(bytes, RecordingLimits::default())
    }

    /// Opens a trusted recording without resource ceilings. Wire validation still applies.
    ///
    /// # Errors
    ///
    /// Returns [`PhysicsError::BinarySchema`] on mismatched world kind, or wire/checksum errors.
    pub fn from_bytes_unchecked(bytes: &'a [u8]) -> Result<Self, PhysicsError> {
        Self::from_bytes_with_limits(bytes, RecordingLimits::unbounded())
    }

    /// Validates and opens a 2D recording under explicit defensive limits.
    ///
    /// # Errors
    ///
    /// Returns [`PhysicsError::BinarySchema`] if `world_kind != WorldKind::World2d`, or
    /// propagates decode, checksum, and [`PhysicsError::BinaryLimitExceeded`] errors.
    pub fn from_bytes_with_limits(
        bytes: &'a [u8],
        limits: RecordingLimits,
    ) -> Result<Self, PhysicsError> {
        let storage = ReplayerStorage::decode(bytes, limits)?;
        if storage.header().world_kind != WorldKind::World2d {
            return Err(PhysicsError::BinarySchema);
        }
        Ok(Self { storage, limits })
    }

    /// Constructs a replayer directly from a previously decoded [`DecodedRecording`].
    ///
    /// # Errors
    ///
    /// Returns [`PhysicsError::BinaryLimitExceeded`] if `limits` is invalid, or
    /// [`PhysicsError::BinarySchema`] if `decoded` is not a `World2d` recording.
    pub fn from_decoded(
        decoded: DecodedRecording,
        limits: RecordingLimits,
    ) -> Result<Self, PhysicsError> {
        let limits = limits.validate()?;
        if decoded.header.world_kind != WorldKind::World2d {
            return Err(PhysicsError::BinarySchema);
        }
        Ok(Self {
            storage: ReplayerStorage::from_decoded(decoded, limits)?,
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
    ///
    /// # Errors
    ///
    /// Returns [`PhysicsError::InvalidParameter`] if `index` is out of bounds,
    /// [`PhysicsError::BinaryMalformed`] if no preceding keyframe exists or ticks are non-monotonic,
    /// [`PhysicsError::BinaryLimitExceeded`] if the seek span exceeds `max_frames`,
    /// [`PhysicsError::BinaryChecksum`] if the replayed digest diverges, or propagates keyframe
    /// decoding / command / step errors. On any error `world` is rolled back atomically.
    pub fn restore_frame(&self, index: usize, world: &mut World2d) -> Result<u64, PhysicsError> {
        self.restore_frame_with_registry(index, world, &CustomConstraintRegistry2d::new())
    }

    /// Like [`Self::restore_frame`], forwarding [`RecordedCommand2d::Custom`] payloads to
    /// `custom_handler`.
    ///
    /// # Errors
    ///
    /// Same as [`Self::restore_frame`], plus any error returned by `custom_handler`.
    pub fn restore_frame_with_custom_handler<H>(
        &self,
        index: usize,
        world: &mut World2d,
        mut custom_handler: H,
    ) -> Result<u64, PhysicsError>
    where
        H: FnMut(&mut World2d, u32, &[u8]) -> Result<(), PhysicsError>,
    {
        self.restore_inner(
            index,
            world,
            &CustomConstraintRegistry2d::new(),
            &mut custom_handler,
            |w, _next_tick, dt| w.step_with_scheduler(dt, &InlineScheduler),
        )
    }

    /// Atomically restores `world` to recorded frame `index` using an explicit
    /// [`CustomConstraintRegistry2d`].
    ///
    /// # Errors
    ///
    /// Same as [`Self::restore_frame`], including [`PhysicsError::BinaryCapabilityMissing`] if a
    /// keyframe carries a custom constraint codec absent from `registry`.
    pub fn restore_frame_with_registry(
        &self,
        index: usize,
        world: &mut World2d,
        registry: &CustomConstraintRegistry2d,
    ) -> Result<u64, PhysicsError> {
        self.restore_inner(
            index,
            world,
            registry,
            &mut |_, _, _| Ok(()),
            |w, _next_tick, dt| w.step_with_scheduler(dt, &InlineScheduler),
        )
    }

    /// Like [`Self::restore_frame`], delegating each intermediate tick between the nearest
    /// preceding keyframe and `index` to `stepper(world, target_step_tick, fixed_dt)` so
    /// callers can replay custom external inputs or extension controllers.
    /// Standard commands run before the callback. Custom payloads are ignored.
    ///
    /// # Errors
    ///
    /// Same as [`Self::restore_frame`], plus any error returned by `stepper`.
    pub fn restore_frame_with_stepper<F>(
        &self,
        index: usize,
        world: &mut World2d,
        stepper: F,
    ) -> Result<u64, PhysicsError>
    where
        F: FnMut(&mut World2d, u64, f32) -> Result<(), PhysicsError>,
    {
        self.restore_inner(
            index,
            world,
            &CustomConstraintRegistry2d::new(),
            &mut |_, _, _| Ok(()),
            stepper,
        )
    }

    /// Like [`Self::restore_frame_with_registry`], delegating each intermediate tick between the
    /// nearest preceding keyframe and `index` to `stepper(world, target_step_tick, fixed_dt)`.
    /// Standard commands run before the callback. Custom payloads are ignored.
    ///
    /// # Errors
    ///
    /// Same as [`Self::restore_frame_with_registry`], plus any error returned by `stepper`.
    pub fn restore_frame_with_registry_and_stepper<F>(
        &self,
        index: usize,
        world: &mut World2d,
        registry: &CustomConstraintRegistry2d,
        stepper: F,
    ) -> Result<u64, PhysicsError>
    where
        F: FnMut(&mut World2d, u64, f32) -> Result<(), PhysicsError>,
    {
        self.restore_inner(index, world, registry, &mut |_, _, _| Ok(()), stepper)
    }

    fn restore_inner<H, F>(
        &self,
        index: usize,
        world: &mut World2d,
        registry: &CustomConstraintRegistry2d,
        custom_handler: &mut H,
        stepper: F,
    ) -> Result<u64, PhysicsError>
    where
        H: FnMut(&mut World2d, u32, &[u8]) -> Result<(), PhysicsError>,
        F: FnMut(&mut World2d, u64, f32) -> Result<(), PhysicsError>,
    {
        replay_to_frame(
            &self.storage,
            self.limits,
            index,
            world,
            |w, run| w.try_sync_transaction(|w| run(w)),
            |w, blob, binary_limits| {
                w.decode_binary_state_with_registry_and_limits(blob, registry, binary_limits)
            },
            World2d::step_index,
            |w| w.canonical_digest(DigestMode::ExactInternal),
            |w, cmd_bytes| {
                let cmds = decode_commands_2d(cmd_bytes)?;
                run_commands_2d(w, &cmds, &mut *custom_handler)
            },
            stepper,
        )
    }
}

/// Dual-peer 2D desync report combining frame-level divergence with exact 1-ULP state diff.
#[derive(Clone, Debug, PartialEq)]
pub struct RecordingDiffReport2d {
    /// First frame-level divergence between peer A and peer B.
    pub divergence: RecordingDivergence,
    /// Exact bit-level world state difference at the first diverging frame, when decodable.
    pub state_diff: Option<WorldStateDiff2d>,
    /// Reason field-level restoration did not produce a state diff.
    pub diff_error: Option<PhysicsError>,
    /// Optional annotation on peer A at the diverging frame.
    pub note_a: Option<String>,
    /// Optional annotation on peer B at the diverging frame.
    pub note_b: Option<String>,
}

/// Compares two 2D recordings under default limits and pinpoints the first diverging tick
/// plus its first bit-level [`WorldStateDiff2d`] difference.
///
/// # Errors
///
/// Returns recording decode, schema, checksum, or limit errors if either stream cannot be opened.
pub fn diff_recordings_2d(
    a_bytes: &[u8],
    b_bytes: &[u8],
) -> Result<Option<RecordingDiffReport2d>, PhysicsError> {
    diff_recordings_2d_with_limits(a_bytes, b_bytes, RecordingLimits::default())
}

/// Compares two 2D recordings under explicit defensive limits.
///
/// # Errors
///
/// Returns recording decode, schema, checksum, or limit errors if either stream cannot be opened.
pub fn diff_recordings_2d_with_limits(
    a_bytes: &[u8],
    b_bytes: &[u8],
    limits: RecordingLimits,
) -> Result<Option<RecordingDiffReport2d>, PhysicsError> {
    let mut wa = World2d::new();
    let mut wb = World2d::new();
    diff_recordings_2d_with_worlds(a_bytes, b_bytes, &mut wa, &mut wb, limits)
}

/// Compares two 2D recordings using an explicit [`CustomConstraintRegistry2d`] and defensive
/// limits.
///
/// # Errors
///
/// Returns recording decode, schema, checksum, or limit errors if either stream cannot be opened.
pub fn diff_recordings_2d_with_registry(
    a_bytes: &[u8],
    b_bytes: &[u8],
    registry: &CustomConstraintRegistry2d,
    limits: RecordingLimits,
) -> Result<Option<RecordingDiffReport2d>, PhysicsError> {
    let mut wa = World2d::new();
    let mut wb = World2d::new();
    diff_recordings_2d_with_worlds_and_registry(
        a_bytes, b_bytes, &mut wa, &mut wb, registry, limits,
    )
}

/// Compares two 2D recordings using caller-provided preconfigured worlds.
///
/// # Errors
///
/// Returns recording decode, schema, checksum, or limit errors if either stream cannot be opened.
pub fn diff_recordings_2d_with_worlds(
    a_bytes: &[u8],
    b_bytes: &[u8],
    world_a: &mut World2d,
    world_b: &mut World2d,
    limits: RecordingLimits,
) -> Result<Option<RecordingDiffReport2d>, PhysicsError> {
    diff_recordings_2d_with_worlds_and_registry(
        a_bytes,
        b_bytes,
        world_a,
        world_b,
        &CustomConstraintRegistry2d::new(),
        limits,
    )
}

/// Compares two 2D recordings using caller-provided preconfigured worlds and an explicit
/// [`CustomConstraintRegistry2d`].
///
/// # Errors
///
/// Returns recording decode, schema, checksum, or limit errors if either stream cannot be opened.
pub fn diff_recordings_2d_with_worlds_and_registry(
    a_bytes: &[u8],
    b_bytes: &[u8],
    world_a: &mut World2d,
    world_b: &mut World2d,
    registry: &CustomConstraintRegistry2d,
    limits: RecordingLimits,
) -> Result<Option<RecordingDiffReport2d>, PhysicsError> {
    let ra = WorldReplayer2d::from_bytes_with_limits(a_bytes, limits)?;
    let rb = WorldReplayer2d::from_bytes_with_limits(b_bytes, limits)?;
    let view_a = ra.archive_ref();
    let view_b = rb.archive_ref();
    let Some((divergence, state_diff, diff_error, note_a, note_b)) =
        diff_archives_with_restore(&view_a, &view_b, |frame_index| {
            ra.restore_frame_with_registry(frame_index, world_a, registry)?;
            rb.restore_frame_with_registry(frame_index, world_b, registry)?;
            Ok(diff_world_state_2d(world_a, world_b))
        })
    else {
        return Ok(None);
    };
    Ok(Some(RecordingDiffReport2d {
        divergence,
        state_diff,
        diff_error,
        note_a,
        note_b,
    }))
}

// ============================================================================
// Hybrid f64 2D Recording (`World2dF64`)
// ============================================================================

/// Dual-peer `World2dF64` desync report combining frame-level divergence with exact 1-ULP
/// `f64`-aware [`WorldStateDiff2d`].
#[cfg(feature = "f64-world")]
pub type RecordingDiffReport2dF64 = RecordingDiffReport2d;

/// Records [`World2dF64`] ticks into a BLAKE3-authenticated `BARYXREC` v1 stream.
#[cfg(feature = "f64-world")]
#[derive(Clone, Debug)]
pub struct WorldRecorder2dF64 {
    core: RecorderCore,
}

#[cfg(feature = "f64-world")]
impl WorldRecorder2dF64 {
    /// Creates a new `f64` 2D recorder with keyframe capture enabled on every recorded frame.
    ///
    /// # Errors
    ///
    /// Returns [`PhysicsError::NonFinite`] if `fixed_dt` is non-finite, or
    /// [`PhysicsError::InvalidParameter`] if `fixed_dt` is outside
    /// `[MIN_RECORDING_DT, MAX_RECORDING_DT]` or `label` exceeds 256 bytes.
    pub fn try_new(fixed_dt: f32, label: &str) -> Result<Self, PhysicsError> {
        Ok(Self {
            core: RecorderCore::try_new(WorldKind::World2dF64, fixed_dt, label)?,
        })
    }

    /// Sets how often embedded `BARYXWLD` keyframes are written (`1` = every recorded frame).
    pub fn with_keyframe_interval(mut self, interval: u64) -> Self {
        self.core.set_keyframe_interval(interval);
        self
    }

    /// Enables automatic per-frame [`RecordingStepProfile`] capture.
    pub fn with_profile_capture(mut self, enabled: bool) -> Self {
        self.core.set_profile_capture(enabled);
        self
    }

    /// Enables deterministic `BXLZ` compression when encoding.
    pub fn with_compression(mut self, enabled: bool) -> Self {
        self.core.set_compression(enabled);
        self
    }

    /// Appends the current [`World2dF64`] tick, embedding a `BARYXWLD` keyframe per the
    /// configured interval.
    ///
    /// # Errors
    ///
    /// Returns [`PhysicsError::InvalidParameter`] on invalid `note` or non-monotonic tick, or
    /// propagates digest / keyframe encoding errors.
    pub fn record_frame(
        &mut self,
        world: &World2dF64,
        note: Option<&str>,
    ) -> Result<(), PhysicsError> {
        self.record_frame_with_registry(world, &CustomConstraintRegistry2d::new(), note)
    }

    /// Appends the current [`World2dF64`] tick using an explicit [`CustomConstraintRegistry2d`].
    ///
    /// # Errors
    ///
    /// Returns validation, digest, or custom-constraint keyframe encoding errors.
    pub fn record_frame_with_registry(
        &mut self,
        world: &World2dF64,
        registry: &CustomConstraintRegistry2d,
        note: Option<&str>,
    ) -> Result<(), PhysicsError> {
        let embed_keyframe = self.core.should_embed_keyframe();
        self.record_inner(world, registry, None, note, embed_keyframe)
    }

    /// Appends the current `World2dF64` tick together with the deterministic pre-step command
    /// stream applied to reach this tick.
    ///
    /// # Errors
    ///
    /// Returns command-encoding, `note`, tick-monotonicity, digest, or keyframe-encoding errors.
    pub fn record_frame_with_commands(
        &mut self,
        world: &World2dF64,
        commands: &[RecordedCommand2dF64],
        note: Option<&str>,
    ) -> Result<(), PhysicsError> {
        let embed_keyframe = self.core.should_embed_keyframe();
        let encoded_cmds = if commands.is_empty() {
            None
        } else {
            let mut buf = Vec::new();
            encode_commands_2d_f64(commands, &mut buf)?;
            Some(buf)
        };
        self.record_inner(
            world,
            &CustomConstraintRegistry2d::new(),
            encoded_cmds,
            note,
            embed_keyframe,
        )
    }

    /// Applies `commands`, steps `world` by `fixed_dt`, and records the resulting frame atomically.
    ///
    /// # Errors
    ///
    /// Returns validation, command-apply, step or recording errors and rolls back on failure.
    pub fn step_and_record(
        &mut self,
        world: &mut World2dF64,
        commands: &[RecordedCommand2dF64],
        note: Option<&str>,
    ) -> Result<(), PhysicsError> {
        self.step_and_record_with_custom(world, commands, note, |_, _, _| Ok(()))
    }

    /// Applies the pre-step commands, steps and records, forwarding [`RecordedCommand2dF64::Custom`] commands to
    /// `custom_handler`.
    ///
    /// Atomic: pre-validates `note`, command encoding, and tick monotonicity before mutating
    /// `world`, and rolls `world` back to its prior snapshot if any apply, step, or record
    /// operation fails.
    ///
    /// # Errors
    ///
    /// Returns any validation, command-apply, `custom_handler`, stepping, or recording error
    /// while leaving `world` restored to its pre-step snapshot.
    pub fn step_and_record_with_custom<F>(
        &mut self,
        world: &mut World2dF64,
        commands: &[RecordedCommand2dF64],
        note: Option<&str>,
        custom_handler: F,
    ) -> Result<(), PhysicsError>
    where
        F: FnMut(&mut World2dF64, u32, &[u8]) -> Result<(), PhysicsError>,
    {
        let note_owned = validate_note(note)?;
        let encoded_cmds = if commands.is_empty() {
            None
        } else {
            let mut buf = Vec::new();
            encode_commands_2d_f64(commands, &mut buf)?;
            Some(buf)
        };
        let expected_tick = world
            .step_index()
            .checked_add(1)
            .ok_or(PhysicsError::CapacityExceeded)?;
        self.core.check_next_tick(expected_tick)?;
        let dt = self.core.fixed_dt();
        let registry = CustomConstraintRegistry2d::new();

        world.try_sync_transaction(|world| {
            run_commands_2d_f64(world, commands, custom_handler)?;
            world.step_with_scheduler(dt, &InlineScheduler)?;
            let embed_keyframe = self.core.should_embed_keyframe();
            self.record_inner_prevalidated(
                world,
                &registry,
                encoded_cmds,
                note_owned,
                embed_keyframe,
            )
        })
    }

    /// Appends the current `World2dF64` tick and unconditionally embeds a `BARYXWLD` keyframe.
    ///
    /// # Errors
    ///
    /// Returns `note`, tick-monotonicity, digest, or keyframe-encoding errors.
    pub fn record_keyframe(
        &mut self,
        world: &World2dF64,
        note: Option<&str>,
    ) -> Result<(), PhysicsError> {
        self.record_inner(world, &CustomConstraintRegistry2d::new(), None, note, true)
    }

    fn record_inner(
        &mut self,
        world: &World2dF64,
        registry: &CustomConstraintRegistry2d,
        commands: Option<Vec<u8>>,
        note: Option<&str>,
        embed_keyframe: bool,
    ) -> Result<(), PhysicsError> {
        let note = validate_note(note)?;
        self.record_inner_prevalidated(world, registry, commands, note, embed_keyframe)
    }

    fn record_inner_prevalidated(
        &mut self,
        world: &World2dF64,
        registry: &CustomConstraintRegistry2d,
        commands: Option<Vec<u8>>,
        note: Option<String>,
        embed_keyframe: bool,
    ) -> Result<(), PhysicsError> {
        self.core.record_frame_prevalidated(
            world.step_index(),
            commands,
            note,
            embed_keyframe,
            || world.canonical_digest(DigestMode::ExactInternal),
            |bytes| world.encode_binary_state_with_registry(bytes, registry),
            || capture_step_profile_2d(world.inner()),
        )
    }

    /// Encodes the accumulated recording into `out` atomically.
    ///
    /// # Errors
    ///
    /// Propagates [`encode_recording_with_options`] errors.
    pub fn encode(&self, out: &mut Vec<u8>) -> Result<(), PhysicsError> {
        self.core.encode(out)
    }

    /// Encodes the accumulated recording with explicit options into `out` atomically.
    ///
    /// # Errors
    ///
    /// Propagates [`encode_recording_with_options`] errors.
    pub fn encode_with_options(
        &self,
        options: RecordingEncodeOptions,
        out: &mut Vec<u8>,
    ) -> Result<(), PhysicsError> {
        self.core.encode_with_options(options, out)
    }

    /// Encodes the accumulated recording into a newly allocated byte vector.
    ///
    /// # Errors
    ///
    /// Propagates [`Self::encode`] errors.
    pub fn to_bytes(&self) -> Result<Vec<u8>, PhysicsError> {
        self.core.to_bytes()
    }

    /// Encodes the accumulated recording into a `BARYXSTR` v1 streaming chunked byte vector.
    ///
    /// # Errors
    ///
    /// Propagates `BARYXSTR` configuration and limit errors.
    pub fn to_chunked_bytes(&self, config: StreamChunkConfig) -> Result<Vec<u8>, PhysicsError> {
        self.core.to_chunked_bytes(config)
    }

    /// Read-only access to the underlying recording archive.
    pub fn archive(&self) -> &RecordingArchive {
        self.core.archive()
    }

    /// Number of frames recorded so far.
    pub fn frame_count(&self) -> usize {
        self.core.frame_count()
    }

    /// Clears recorded frames while preserving the header configuration.
    pub fn clear(&mut self) {
        self.core.clear();
    }
}

/// Bounded-RAM `std::io::Write` streaming `World2dF64` recorder emitting `BARYXSTR` v1 chunks.
/// Discard this recorder and the partial stream after an I/O error.
#[cfg(all(feature = "std", feature = "f64-world"))]
pub struct StreamingWorldRecorder2dF64<W: std::io::Write> {
    core: StreamingRecorderCore<W>,
}

#[cfg(all(feature = "std", feature = "f64-world"))]
impl<W: std::io::Write> StreamingWorldRecorder2dF64<W> {
    /// Opens a streaming `f64` 2D recorder writing authenticated `BARYXSTR` v1 chunks to `writer`.
    ///
    /// # Errors
    ///
    /// Returns [`StreamingRecordingError`] if `fixed_dt`, `label`, or `config` is invalid or if
    /// writing the stream header fails.
    pub fn try_new(
        writer: W,
        fixed_dt: f32,
        label: &str,
        config: StreamChunkConfig,
    ) -> Result<Self, StreamingRecordingError> {
        Ok(Self {
            core: StreamingRecorderCore::try_new(
                writer,
                WorldKind::World2dF64,
                fixed_dt,
                label,
                config,
            )?,
        })
    }

    /// Configures sparse keyframe cadence (`1` = every frame).
    pub fn with_keyframe_interval(mut self, interval: u64) -> Self {
        self.core.set_keyframe_interval(interval);
        self
    }

    /// Enables automatic per-frame [`RecordingStepProfile`] capture.
    pub fn with_profile_capture(mut self, enabled: bool) -> Self {
        self.core.set_profile_capture(enabled);
        self
    }

    /// Records the current [`World2dF64`] state and optional pre-step commands into the stream.
    ///
    /// # Errors
    ///
    /// Returns [`StreamingRecordingError`] on validation, command encoding, keyframe encoding, or
    /// underlying I/O failure.
    pub fn record_frame(
        &mut self,
        world: &World2dF64,
        commands: &[RecordedCommand2dF64],
        note: Option<&str>,
    ) -> Result<(), StreamingRecordingError> {
        self.record_frame_with_registry(world, &CustomConstraintRegistry2d::new(), commands, note)
    }

    /// Records the current [`World2dF64`] state using an explicit [`CustomConstraintRegistry2d`]
    /// and optional pre-step commands into the stream.
    ///
    /// # Errors
    ///
    /// Returns [`StreamingRecordingError`] on validation, command encoding, keyframe encoding, or
    /// underlying I/O failure.
    pub fn record_frame_with_registry(
        &mut self,
        world: &World2dF64,
        registry: &CustomConstraintRegistry2d,
        commands: &[RecordedCommand2dF64],
        note: Option<&str>,
    ) -> Result<(), StreamingRecordingError> {
        self.core.ensure_writable()?;
        let note = validate_note(note)?;
        let encoded_cmds = if commands.is_empty() {
            None
        } else {
            let mut buf = Vec::new();
            encode_commands_2d_f64(commands, &mut buf)?;
            Some(buf)
        };
        self.record_frame_prevalidated(world, registry, encoded_cmds, note)
    }

    fn record_frame_prevalidated(
        &mut self,
        world: &World2dF64,
        registry: &CustomConstraintRegistry2d,
        encoded_cmds: Option<Vec<u8>>,
        note: Option<String>,
    ) -> Result<(), StreamingRecordingError> {
        self.core.write_frame_prevalidated(
            world.step_index(),
            encoded_cmds,
            note,
            || world.canonical_digest(DigestMode::ExactInternal),
            |bytes| world.encode_binary_state_with_registry(bytes, registry),
            || capture_step_profile_2d(world.inner()),
        )
    }

    /// Applies `commands`, steps `world` by `fixed_dt`, and streams the resulting frame atomically.
    ///
    /// # Errors
    ///
    /// Returns [`StreamingRecordingError`] on validation, command, stepping, encoding, or I/O
    /// errors while rolling `world` back atomically.
    pub fn step_and_record(
        &mut self,
        world: &mut World2dF64,
        commands: &[RecordedCommand2dF64],
        note: Option<&str>,
    ) -> Result<(), StreamingRecordingError> {
        self.core.ensure_writable()?;
        let note_owned = validate_note(note)?;
        let encoded_cmds = if commands.is_empty() {
            None
        } else {
            let mut buf = Vec::new();
            encode_commands_2d_f64(commands, &mut buf)?;
            Some(buf)
        };
        let expected_tick = world
            .step_index()
            .checked_add(1)
            .ok_or(PhysicsError::CapacityExceeded)?;
        self.core.check_next_tick(expected_tick)?;
        let dt = self.core.fixed_dt();
        let registry = CustomConstraintRegistry2d::new();

        world.try_sync_transaction(|world| {
            run_commands_2d_f64(world, commands, |_, _, _| Ok(()))?;
            world.step_with_scheduler(dt, &InlineScheduler)?;
            self.record_frame_prevalidated(world, &registry, encoded_cmds, note_owned)
        })
    }

    /// Finishes the stream, writes the authenticated EOS footer, and returns the writer.
    ///
    /// # Errors
    ///
    /// Returns [`StreamingRecordingError`] if flushing the final chunk or EOS footer fails.
    pub fn finish(self) -> Result<W, StreamingRecordingError> {
        self.core.finish()
    }
}

/// `BARYXREC` v1 (including compressed) and `BARYXSTR` v1 replayer for [`World2dF64`] streams.
#[cfg(feature = "f64-world")]
#[derive(Clone, Debug)]
pub struct WorldReplayer2dF64<'a> {
    storage: ReplayerStorage<'a>,
    limits: RecordingLimits,
}

#[cfg(feature = "f64-world")]
impl<'a> WorldReplayer2dF64<'a> {
    /// Validates and opens a `World2dF64` recording under default limits.
    ///
    /// # Errors
    ///
    /// Returns [`PhysicsError::BinarySchema`] if `world_kind != WorldKind::World2dF64`, or
    /// propagates decode, checksum, and limit errors.
    pub fn from_bytes(bytes: &'a [u8]) -> Result<Self, PhysicsError> {
        Self::from_bytes_with_limits(bytes, RecordingLimits::default())
    }

    /// Opens a trusted `World2dF64` recording without resource ceilings.
    ///
    /// # Errors
    ///
    /// Returns [`PhysicsError::BinarySchema`] on mismatched world kind, or wire/checksum errors.
    pub fn from_bytes_unchecked(bytes: &'a [u8]) -> Result<Self, PhysicsError> {
        Self::from_bytes_with_limits(bytes, RecordingLimits::unbounded())
    }

    /// Validates and opens a `World2dF64` recording under explicit defensive limits.
    ///
    /// # Errors
    ///
    /// Returns [`PhysicsError::BinarySchema`] if `world_kind != WorldKind::World2dF64`, or
    /// propagates decode, checksum, and limit errors.
    pub fn from_bytes_with_limits(
        bytes: &'a [u8],
        limits: RecordingLimits,
    ) -> Result<Self, PhysicsError> {
        let storage = ReplayerStorage::decode(bytes, limits)?;
        if storage.header().world_kind != WorldKind::World2dF64 {
            return Err(PhysicsError::BinarySchema);
        }
        Ok(Self { storage, limits })
    }

    /// Constructs a `World2dF64` replayer directly from a previously decoded [`DecodedRecording`].
    ///
    /// # Errors
    ///
    /// Returns [`PhysicsError::BinaryLimitExceeded`] if `limits` is invalid, or
    /// [`PhysicsError::BinarySchema`] if `decoded` is not a `World2dF64` archive.
    pub fn from_decoded(
        decoded: DecodedRecording,
        limits: RecordingLimits,
    ) -> Result<Self, PhysicsError> {
        let limits = limits.validate()?;
        if decoded.header.world_kind != WorldKind::World2dF64 {
            return Err(PhysicsError::BinarySchema);
        }
        Ok(Self {
            storage: ReplayerStorage::from_decoded(decoded, limits)?,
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

    /// Atomically restores `world` to recorded frame `index` and verifies both `step_index()`
    /// and the 256-bit `ExactInternal` digest against the recorded frame.
    ///
    /// # Errors
    ///
    /// Returns validation, keyframe decode, seek-limit, stepping, or digest mismatch errors while
    /// leaving `world` restored to its prior snapshot on failure.
    pub fn restore_frame(&self, index: usize, world: &mut World2dF64) -> Result<u64, PhysicsError> {
        self.restore_frame_with_registry(index, world, &CustomConstraintRegistry2d::new())
    }

    /// Like [`Self::restore_frame`], forwarding [`RecordedCommand2dF64::Custom`] payloads to
    /// `custom_handler`.
    ///
    /// # Errors
    ///
    /// Same as [`Self::restore_frame`], plus any error returned by `custom_handler`.
    pub fn restore_frame_with_custom_handler<H>(
        &self,
        index: usize,
        world: &mut World2dF64,
        mut custom_handler: H,
    ) -> Result<u64, PhysicsError>
    where
        H: FnMut(&mut World2dF64, u32, &[u8]) -> Result<(), PhysicsError>,
    {
        self.restore_inner(
            index,
            world,
            &CustomConstraintRegistry2d::new(),
            &mut custom_handler,
            |w, _next_tick, dt| w.step_with_scheduler(dt, &InlineScheduler),
        )
    }

    /// Atomically restores `world` to recorded frame `index` using an explicit
    /// [`CustomConstraintRegistry2d`].
    ///
    /// # Errors
    ///
    /// Same as [`Self::restore_frame`], plus custom-constraint codec decode errors.
    pub fn restore_frame_with_registry(
        &self,
        index: usize,
        world: &mut World2dF64,
        registry: &CustomConstraintRegistry2d,
    ) -> Result<u64, PhysicsError> {
        self.restore_frame_with_registry_and_stepper(index, world, registry, |w, _tick, dt| {
            w.step_with_scheduler(dt, &InlineScheduler)
        })
    }

    /// Like [`Self::restore_frame`], delegating each intermediate tick between the nearest
    /// preceding keyframe and `index` to `stepper(world, target_step_tick, fixed_dt)`.
    ///
    /// # Errors
    ///
    /// Same as [`Self::restore_frame`], plus any error returned by `stepper`.
    pub fn restore_frame_with_stepper<F>(
        &self,
        index: usize,
        world: &mut World2dF64,
        stepper: F,
    ) -> Result<u64, PhysicsError>
    where
        F: FnMut(&mut World2dF64, u64, f32) -> Result<(), PhysicsError>,
    {
        self.restore_frame_with_registry_and_stepper(
            index,
            world,
            &CustomConstraintRegistry2d::new(),
            stepper,
        )
    }

    /// Like [`Self::restore_frame_with_registry`], delegating each intermediate tick between the
    /// nearest preceding keyframe and `index` to `stepper(world, target_step_tick, fixed_dt)`.
    ///
    /// # Errors
    ///
    /// Same as [`Self::restore_frame_with_registry`], plus any error returned by `stepper`.
    pub fn restore_frame_with_registry_and_stepper<F>(
        &self,
        index: usize,
        world: &mut World2dF64,
        registry: &CustomConstraintRegistry2d,
        stepper: F,
    ) -> Result<u64, PhysicsError>
    where
        F: FnMut(&mut World2dF64, u64, f32) -> Result<(), PhysicsError>,
    {
        self.restore_inner(index, world, registry, &mut |_, _, _| Ok(()), stepper)
    }

    fn restore_inner<H, F>(
        &self,
        index: usize,
        world: &mut World2dF64,
        registry: &CustomConstraintRegistry2d,
        custom_handler: &mut H,
        stepper: F,
    ) -> Result<u64, PhysicsError>
    where
        H: FnMut(&mut World2dF64, u32, &[u8]) -> Result<(), PhysicsError>,
        F: FnMut(&mut World2dF64, u64, f32) -> Result<(), PhysicsError>,
    {
        replay_to_frame(
            &self.storage,
            self.limits,
            index,
            world,
            |w, run| w.try_sync_transaction(|w| run(w)),
            |w, blob, binary_limits| {
                w.decode_binary_state_with_registry_and_limits(blob, registry, binary_limits)
            },
            World2dF64::step_index,
            |w| w.canonical_digest(DigestMode::ExactInternal),
            |w, cmd_bytes| {
                let cmds = decode_commands_2d_f64(cmd_bytes)?;
                run_commands_2d_f64(w, &cmds, &mut *custom_handler)
            },
            stepper,
        )
    }
}

/// Compares two `World2dF64` recordings under default limits and pinpoints the first diverging
/// tick plus its first bit-level [`WorldStateDiff2d`] difference (including `f64` origins and
/// positions).
///
/// # Errors
///
/// Returns recording decode, schema, checksum, or limit errors if either stream cannot be opened.
#[cfg(feature = "f64-world")]
pub fn diff_recordings_2d_f64(
    a_bytes: &[u8],
    b_bytes: &[u8],
) -> Result<Option<RecordingDiffReport2dF64>, PhysicsError> {
    diff_recordings_2d_f64_with_limits(a_bytes, b_bytes, RecordingLimits::default())
}

/// Compares two `World2dF64` recordings under explicit defensive limits.
///
/// # Errors
///
/// Returns recording decode, schema, checksum, or limit errors if either stream cannot be opened.
#[cfg(feature = "f64-world")]
pub fn diff_recordings_2d_f64_with_limits(
    a_bytes: &[u8],
    b_bytes: &[u8],
    limits: RecordingLimits,
) -> Result<Option<RecordingDiffReport2dF64>, PhysicsError> {
    let mut wa = World2dF64::new();
    let mut wb = World2dF64::new();
    diff_recordings_2d_f64_with_worlds(a_bytes, b_bytes, &mut wa, &mut wb, limits)
}

/// Compares two `World2dF64` recordings under an explicit [`CustomConstraintRegistry2d`] and
/// defensive limits.
///
/// # Errors
///
/// Returns recording decode, schema, checksum, or limit errors if either stream cannot be opened.
#[cfg(feature = "f64-world")]
pub fn diff_recordings_2d_f64_with_registry(
    a_bytes: &[u8],
    b_bytes: &[u8],
    registry: &CustomConstraintRegistry2d,
    limits: RecordingLimits,
) -> Result<Option<RecordingDiffReport2dF64>, PhysicsError> {
    let mut wa = World2dF64::new();
    let mut wb = World2dF64::new();
    diff_recordings_2d_f64_with_worlds_and_registry(
        a_bytes, b_bytes, &mut wa, &mut wb, registry, limits,
    )
}

/// Compares two `World2dF64` recordings using caller-provided preconfigured worlds.
///
/// # Errors
///
/// Returns recording decode, schema, checksum, or limit errors if either stream cannot be opened.
#[cfg(feature = "f64-world")]
pub fn diff_recordings_2d_f64_with_worlds(
    a_bytes: &[u8],
    b_bytes: &[u8],
    world_a: &mut World2dF64,
    world_b: &mut World2dF64,
    limits: RecordingLimits,
) -> Result<Option<RecordingDiffReport2dF64>, PhysicsError> {
    diff_recordings_2d_f64_with_worlds_and_registry(
        a_bytes,
        b_bytes,
        world_a,
        world_b,
        &CustomConstraintRegistry2d::new(),
        limits,
    )
}

/// Compares two `World2dF64` recordings using caller-provided preconfigured worlds and an
/// explicit [`CustomConstraintRegistry2d`].
///
/// # Errors
///
/// Returns recording decode, schema, checksum, or limit errors if either stream cannot be opened.
#[cfg(feature = "f64-world")]
pub fn diff_recordings_2d_f64_with_worlds_and_registry(
    a_bytes: &[u8],
    b_bytes: &[u8],
    world_a: &mut World2dF64,
    world_b: &mut World2dF64,
    registry: &CustomConstraintRegistry2d,
    limits: RecordingLimits,
) -> Result<Option<RecordingDiffReport2dF64>, PhysicsError> {
    let ra = WorldReplayer2dF64::from_bytes_with_limits(a_bytes, limits)?;
    let rb = WorldReplayer2dF64::from_bytes_with_limits(b_bytes, limits)?;
    let view_a = ra.archive_ref();
    let view_b = rb.archive_ref();
    let Some((divergence, state_diff, diff_error, note_a, note_b)) =
        diff_archives_with_restore(&view_a, &view_b, |frame_index| {
            ra.restore_frame_with_registry(frame_index, world_a, registry)?;
            rb.restore_frame_with_registry(frame_index, world_b, registry)?;
            Ok(diff_world_state_2d_f64(world_a, world_b))
        })
    else {
        return Ok(None);
    };
    Ok(Some(RecordingDiffReport2d {
        divergence,
        state_diff,
        diff_error,
        note_a,
        note_b,
    }))
}

#[cfg(all(test, feature = "f64-world"))]
mod tests {
    use super::*;
    use RecordedCommand2dF64 as Command;
    use baryx_2d::{BodyDesc2d, DVec2, Rot2, Vec2, WorldTransform2F64};

    #[test]
    fn recorder_and_replayer_2d_f64_command_stream_and_custom_handler_roundtrip() {
        let dt = 1. / 60.;
        let origin = DVec2::new(100_000_000., -100_000_000.);
        let mut world =
            World2dF64::try_with_origin(origin, Vec2::ZERO, Default::default()).unwrap();
        let body_id = world
            .create_body_f64(origin, BodyDesc2d::default())
            .unwrap();
        let mut recorder = WorldRecorder2dF64::try_new(dt, "commands")
            .unwrap()
            .with_keyframe_interval(8);
        recorder.record_keyframe(&world, None).unwrap();

        let transform = WorldTransform2F64 {
            p: origin + DVec2::new(0.125, -0.25),
            q: Rot2::IDENTITY,
        };
        let first = [
            Command::SetTransform { body_id, transform },
            Command::ApplyImpulseAtPoint {
                body_id,
                impulse: Vec2::Y,
                point: origin + DVec2::new(0.625, -0.25),
            },
        ];
        let mut encoded = Vec::new();
        encode_commands_2d_f64(&first, &mut encoded).unwrap();
        assert_eq!(decode_commands_2d_f64(&encoded).unwrap(), first);
        assert_eq!(
            decode_commands_2d(&encoded),
            Err(PhysicsError::BinaryMalformed)
        );
        apply_commands_2d_f64(&mut world, &first).unwrap();
        assert_eq!(world.body_transform_f64(body_id).unwrap().p, transform.p);
        world.step_default(dt).unwrap();
        recorder
            .record_frame_with_commands(&world, &first, None)
            .unwrap();
        let digest = |w: &World2dF64| w.canonical_digest(DigestMode::ExactInternal).unwrap();
        let after_first = digest(&world);

        let second = [
            Command::SetVelocity {
                body_id,
                linear: Vec2::X,
                angular: 0.,
            },
            Command::Custom {
                tag: 7,
                payload: alloc::vec![3, 5],
            },
        ];
        let handler = |w: &mut World2dF64, tag: u32, payload: &[u8]| {
            assert_eq!(tag, 7);
            assert_eq!(payload, &[3, 5]);
            w.apply_impulse(body_id, Vec2::Y * f32::from(payload[0]))
        };
        assert_eq!(
            recorder.step_and_record_with_custom(&mut world, &second, None, |_, _, _| Err(
                PhysicsError::InvalidParameter
            )),
            Err(PhysicsError::InvalidParameter)
        );
        assert_eq!(digest(&world), after_first);
        assert_eq!(recorder.frame_count(), 2);
        recorder
            .step_and_record_with_custom(&mut world, &second, Some("impulse"), handler)
            .unwrap();
        recorder.step_and_record(&mut world, &[], None).unwrap();
        let bytes = recorder.to_bytes().unwrap();
        let replay = WorldReplayer2dF64::from_bytes(&bytes).unwrap();
        assert!(replay.frame(3).unwrap().world_state.is_none());
        assert_eq!(
            decode_commands_2d_f64(replay.frame(2).unwrap().commands.unwrap()).unwrap(),
            second
        );
        let mut dst = World2dF64::new();
        assert_eq!(replay.restore_frame(1, &mut dst).unwrap(), 1);
        assert_eq!(digest(&dst), after_first);
        assert_eq!(
            replay.restore_frame(3, &mut dst),
            Err(PhysicsError::BinaryChecksum)
        );
        assert_eq!(digest(&dst), after_first);
        assert_eq!(
            replay
                .restore_frame_with_custom_handler(3, &mut dst, handler)
                .unwrap(),
            3
        );
        assert_eq!(digest(&dst), digest(&world));
    }
}
