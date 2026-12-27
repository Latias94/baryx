mod commands;
mod wire;

pub use commands::{
    RecordedCommand3d, apply_commands_3d, apply_commands_3d_with_custom, decode_commands_3d,
    encode_commands_3d,
};
#[cfg(feature = "f64-world")]
pub use commands::{
    RecordedCommand3dF64, apply_commands_3d_f64, apply_commands_3d_f64_with_custom,
    decode_commands_3d_f64, encode_commands_3d_f64,
};

use super::*;
use baryx_3d::{
    CustomConstraintRegistry3d, Vec3, World3d, World3dCore, WorldPos3, WorldStateDiff3d,
    diff_world_state_3d,
};
#[cfg(feature = "f64-world")]
use baryx_3d::{DVec3, World3dF64};
use baryx_core::scheduler::InlineScheduler;
use baryx_foundation::math::{abs_f32, max_f32};
use commands::{decode_commands_3d_core, encode_commands_3d_core, run_commands_3d_core};
use core::marker::PhantomData;
use wire::is_f64_pos3;

#[inline]
const fn world_kind_3d<P: WorldPos3>() -> WorldKind {
    if is_f64_pos3::<P>() {
        WorldKind::World3dF64
    } else {
        WorldKind::World3d
    }
}

/// Captures a [`RecordingStepProfile`] from `world.step_profile()`, `world.stats()`,
/// `world.custom_constraint_count()`, and active/sleeping contact manifolds.
pub fn capture_step_profile_3d<P: WorldPos3>(world: &World3dCore<P>) -> RecordingStepProfile {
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
        custom_constraint_count: world.custom_constraint_count().min(u32::MAX as usize) as u32,
        max_penetration_m,
        max_contact_impulse: max_impulse,
    }
}

/// Records [`World3dCore<P>`] ticks into a BLAKE3-authenticated `BARYXREC` v1 stream.
#[derive(Clone, Debug)]
pub struct WorldRecorder3dCore<P: WorldPos3> {
    core: RecorderCore,
    _pos: PhantomData<P>,
}

/// Single-precision (`Vec3`) 3D offline recorder.
pub type WorldRecorder3d = WorldRecorder3dCore<Vec3>;

/// Hybrid double-precision (`DVec3`) 3D offline recorder.
#[cfg(feature = "f64-world")]
pub type WorldRecorder3dF64 = WorldRecorder3dCore<DVec3>;

impl<P: WorldPos3> WorldRecorder3dCore<P> {
    /// Creates a new 3D recorder with keyframe capture enabled on every recorded frame.
    ///
    /// # Errors
    ///
    /// Returns [`PhysicsError::NonFinite`] if `fixed_dt` is non-finite, or
    /// [`PhysicsError::InvalidParameter`] if `fixed_dt` is outside
    /// `[MIN_RECORDING_DT, MAX_RECORDING_DT]` or `label` exceeds 256 bytes.
    pub fn try_new(fixed_dt: f32, label: &str) -> Result<Self, PhysicsError> {
        Ok(Self {
            core: RecorderCore::try_new(world_kind_3d::<P>(), fixed_dt, label)?,
            _pos: PhantomData,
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

    /// Appends the current [`World3dCore<P>`] tick, embedding a `BARYXWLD` keyframe per the
    /// configured interval.
    ///
    /// # Errors
    ///
    /// Returns [`PhysicsError::InvalidParameter`] if `note` exceeds 1024 bytes or
    /// `world.step_index()` is not strictly greater than the previous recorded tick, or propagates
    /// world digest / keyframe encoding errors.
    pub fn record_frame(
        &mut self,
        world: &World3dCore<P>,
        note: Option<&str>,
    ) -> Result<(), PhysicsError> {
        self.record_frame_with_registry(world, &CustomConstraintRegistry3d::new(), note)
    }

    /// Appends the current [`World3dCore<P>`] tick together with deterministic pre-step commands.
    ///
    /// # Errors
    ///
    /// Returns command-encoding, `note`, tick-monotonicity, digest, or keyframe-encoding errors.
    pub fn record_frame_with_commands(
        &mut self,
        world: &World3dCore<P>,
        commands: &[RecordedCommand3d<P>],
        note: Option<&str>,
    ) -> Result<(), PhysicsError> {
        let embed_keyframe = self.core.should_embed_keyframe();
        let encoded_cmds = if commands.is_empty() {
            None
        } else {
            let mut buf = Vec::new();
            encode_commands_3d_core(commands, &mut buf)?;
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
    ///
    /// # Errors
    ///
    /// Pre-validates `note`, command encoding, and tick monotonicity before mutating `world`,
    /// rolling `world` back atomically if command execution, stepping, or recording fails.
    pub fn step_and_record(
        &mut self,
        world: &mut World3dCore<P>,
        commands: &[RecordedCommand3d<P>],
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
    ///
    /// # Errors
    ///
    /// Returns any validation, command-apply, `custom_handler`, stepping, or recording error
    /// while leaving `world` restored to its pre-step snapshot.
    pub fn step_and_record_with_custom<F>(
        &mut self,
        world: &mut World3dCore<P>,
        commands: &[RecordedCommand3d<P>],
        note: Option<&str>,
        custom_handler: F,
    ) -> Result<(), PhysicsError>
    where
        F: FnMut(&mut World3dCore<P>, u32, &[u8]) -> Result<(), PhysicsError>,
    {
        let note_owned = validate_note(note)?;
        let encoded_cmds = if commands.is_empty() {
            None
        } else {
            let mut buf = Vec::new();
            encode_commands_3d_core(commands, &mut buf)?;
            Some(buf)
        };
        let expected_tick = world
            .step_index()
            .checked_add(1)
            .ok_or(PhysicsError::CapacityExceeded)?;
        self.core.check_next_tick(expected_tick)?;
        let dt = self.core.fixed_dt();
        let registry = CustomConstraintRegistry3d::new();

        world.try_sync_transaction(|world| {
            run_commands_3d_core(world, commands, custom_handler)?;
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

    /// Appends the current [`World3dCore<P>`] tick using an explicit custom-constraint registry.
    ///
    /// # Errors
    ///
    /// Returns validation, digest, or custom-constraint keyframe encoding errors.
    pub fn record_frame_with_registry(
        &mut self,
        world: &World3dCore<P>,
        registry: &CustomConstraintRegistry3d,
        note: Option<&str>,
    ) -> Result<(), PhysicsError> {
        let embed_keyframe = self.core.should_embed_keyframe();
        self.record_inner(world, registry, None, note, embed_keyframe)
    }

    /// Appends the current [`World3dCore<P>`] tick and unconditionally embeds a `BARYXWLD`
    /// keyframe.
    ///
    /// # Errors
    ///
    /// Returns validation, digest, or keyframe encoding errors.
    pub fn record_keyframe(
        &mut self,
        world: &World3dCore<P>,
        note: Option<&str>,
    ) -> Result<(), PhysicsError> {
        self.record_inner(world, &CustomConstraintRegistry3d::new(), None, note, true)
    }

    fn record_inner(
        &mut self,
        world: &World3dCore<P>,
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
        world: &World3dCore<P>,
        registry: &CustomConstraintRegistry3d,
        commands: Option<Vec<u8>>,
        note: Option<String>,
        embed_keyframe: bool,
    ) -> Result<(), PhysicsError> {
        self.core.record_frame_prevalidated(
            world.step_index(),
            commands,
            note,
            embed_keyframe,
            || world.state_digest(DigestMode::ExactInternal),
            |bytes| world.encode_binary_state_with_registry(bytes, registry),
            || capture_step_profile_3d(world),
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

/// Bounded-RAM `std::io::Write` streaming 3D recorder emitting `BARYXSTR` v1 chunks.
/// Discard this recorder and the partial stream after an I/O error.
#[cfg(feature = "std")]
pub struct StreamingWorldRecorder3dCore<W: std::io::Write, P: WorldPos3> {
    core: StreamingRecorderCore<W>,
    _pos: PhantomData<P>,
}

/// Single-precision (`Vec3`) streaming 3D recorder.
#[cfg(feature = "std")]
pub type StreamingWorldRecorder3d<W> = StreamingWorldRecorder3dCore<W, Vec3>;

/// Hybrid double-precision (`DVec3`) streaming 3D recorder.
#[cfg(all(feature = "std", feature = "f64-world"))]
pub type StreamingWorldRecorder3dF64<W> = StreamingWorldRecorder3dCore<W, DVec3>;

#[cfg(feature = "std")]
impl<W: std::io::Write, P: WorldPos3> StreamingWorldRecorder3dCore<W, P> {
    /// Opens a streaming 3D recorder writing authenticated `BARYXSTR` v1 chunks to `writer`.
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
                world_kind_3d::<P>(),
                fixed_dt,
                label,
                config,
            )?,
            _pos: PhantomData,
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

    /// Records the current [`World3dCore<P>`] state and optional pre-step commands into the
    /// stream.
    ///
    /// # Errors
    ///
    /// Returns [`StreamingRecordingError`] on validation, command/keyframe encoding, or I/O
    /// failures.
    pub fn record_frame(
        &mut self,
        world: &World3dCore<P>,
        commands: &[RecordedCommand3d<P>],
        note: Option<&str>,
    ) -> Result<(), StreamingRecordingError> {
        self.record_frame_with_registry(world, &CustomConstraintRegistry3d::new(), commands, note)
    }

    /// Records the current [`World3dCore<P>`] state using an explicit
    /// [`CustomConstraintRegistry3d`] and optional pre-step commands into the stream.
    ///
    /// # Errors
    ///
    /// Returns [`StreamingRecordingError`] on validation, encoding, or I/O failures.
    pub fn record_frame_with_registry(
        &mut self,
        world: &World3dCore<P>,
        registry: &CustomConstraintRegistry3d,
        commands: &[RecordedCommand3d<P>],
        note: Option<&str>,
    ) -> Result<(), StreamingRecordingError> {
        self.core.ensure_writable()?;
        let note = validate_note(note)?;
        let encoded_cmds = if commands.is_empty() {
            None
        } else {
            let mut buf = Vec::new();
            encode_commands_3d_core(commands, &mut buf)?;
            Some(buf)
        };
        self.record_frame_prevalidated(world, registry, encoded_cmds, note)
    }

    fn record_frame_prevalidated(
        &mut self,
        world: &World3dCore<P>,
        registry: &CustomConstraintRegistry3d,
        encoded_cmds: Option<Vec<u8>>,
        note: Option<String>,
    ) -> Result<(), StreamingRecordingError> {
        self.core.write_frame_prevalidated(
            world.step_index(),
            encoded_cmds,
            note,
            || world.state_digest(DigestMode::ExactInternal),
            |bytes| world.encode_binary_state_with_registry(bytes, registry),
            || capture_step_profile_3d(world),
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
    /// failures while rolling `world` back atomically.
    pub fn step_and_record(
        &mut self,
        world: &mut World3dCore<P>,
        commands: &[RecordedCommand3d<P>],
        note: Option<&str>,
    ) -> Result<(), StreamingRecordingError> {
        self.core.ensure_writable()?;
        let note_owned = validate_note(note)?;
        let encoded_cmds = if commands.is_empty() {
            None
        } else {
            let mut buf = Vec::new();
            encode_commands_3d_core(commands, &mut buf)?;
            Some(buf)
        };
        let expected_tick = world
            .step_index()
            .checked_add(1)
            .ok_or(PhysicsError::CapacityExceeded)?;
        self.core.check_next_tick(expected_tick)?;
        let dt = self.core.fixed_dt();
        let registry = CustomConstraintRegistry3d::new();

        world.try_sync_transaction(|world| {
            run_commands_3d_core(world, commands, |_, _, _| Ok(()))?;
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

/// `BARYXREC` v1 (including compressed) and `BARYXSTR` v1 replayer for [`World3dCore<P>`] streams.
#[derive(Clone, Debug)]
pub struct WorldReplayer3dCore<'a, P: WorldPos3> {
    storage: ReplayerStorage<'a>,
    limits: RecordingLimits,
    _pos: PhantomData<P>,
}

/// Single-precision (`Vec3`) 3D recording replayer.
pub type WorldReplayer3d<'a> = WorldReplayer3dCore<'a, Vec3>;

/// Hybrid double-precision (`DVec3`) 3D recording replayer.
#[cfg(feature = "f64-world")]
pub type WorldReplayer3dF64<'a> = WorldReplayer3dCore<'a, DVec3>;

impl<'a, P: WorldPos3> WorldReplayer3dCore<'a, P> {
    /// Validates and opens a 3D recording (`BARYXREC` v1 or `BARYXSTR` v1) under default limits.
    ///
    /// # Errors
    ///
    /// Returns [`PhysicsError::BinarySchema`] if the archive world kind does not match `P`, or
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

    /// Validates and opens a 3D recording under explicit defensive limits.
    ///
    /// # Errors
    ///
    /// Returns [`PhysicsError::BinarySchema`] on mismatched world kind, or propagates decode,
    /// checksum, and [`PhysicsError::BinaryLimitExceeded`] errors.
    pub fn from_bytes_with_limits(
        bytes: &'a [u8],
        limits: RecordingLimits,
    ) -> Result<Self, PhysicsError> {
        let storage = ReplayerStorage::decode(bytes, limits)?;
        if storage.header().world_kind != world_kind_3d::<P>() {
            return Err(PhysicsError::BinarySchema);
        }
        Ok(Self {
            storage,
            limits,
            _pos: PhantomData,
        })
    }

    /// Constructs a replayer directly from a previously decoded [`DecodedRecording`].
    ///
    /// # Errors
    ///
    /// Returns [`PhysicsError::BinaryLimitExceeded`] if `limits` is invalid, or
    /// [`PhysicsError::BinarySchema`] if `decoded` has a mismatched world kind.
    pub fn from_decoded(
        decoded: DecodedRecording,
        limits: RecordingLimits,
    ) -> Result<Self, PhysicsError> {
        let limits = limits.validate()?;
        if decoded.header.world_kind != world_kind_3d::<P>() {
            return Err(PhysicsError::BinarySchema);
        }
        Ok(Self {
            storage: ReplayerStorage::from_decoded(decoded, limits)?,
            limits,
            _pos: PhantomData,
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
    /// [`PhysicsError::BinaryChecksum`] on digest mismatch, or propagates keyframe decode /
    /// command / stepping errors while leaving `world` rolled back atomically.
    pub fn restore_frame(
        &self,
        index: usize,
        world: &mut World3dCore<P>,
    ) -> Result<u64, PhysicsError> {
        self.restore_frame_with_registry(index, world, &CustomConstraintRegistry3d::new())
    }

    /// Like [`Self::restore_frame`], forwarding [`RecordedCommand3d::Custom`] payloads to
    /// `custom_handler`.
    ///
    /// # Errors
    ///
    /// Same as [`Self::restore_frame`], plus any error returned by `custom_handler`.
    pub fn restore_frame_with_custom_handler<H>(
        &self,
        index: usize,
        world: &mut World3dCore<P>,
        mut custom_handler: H,
    ) -> Result<u64, PhysicsError>
    where
        H: FnMut(&mut World3dCore<P>, u32, &[u8]) -> Result<(), PhysicsError>,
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
    ///
    /// # Errors
    ///
    /// Same as [`Self::restore_frame`], including [`PhysicsError::BinaryCapabilityMissing`] if a
    /// keyframe carries a custom constraint codec absent from `registry`.
    pub fn restore_frame_with_registry(
        &self,
        index: usize,
        world: &mut World3dCore<P>,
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

    /// Like [`Self::restore_frame`], delegating each intermediate tick between the nearest
    /// preceding keyframe and `index` to `stepper(world, target_step_tick, fixed_dt)`.
    /// Standard commands run before the callback. Custom payloads are ignored.
    ///
    /// # Errors
    ///
    /// Same as [`Self::restore_frame`], plus any error returned by `stepper`.
    pub fn restore_frame_with_stepper<F>(
        &self,
        index: usize,
        world: &mut World3dCore<P>,
        stepper: F,
    ) -> Result<u64, PhysicsError>
    where
        F: FnMut(&mut World3dCore<P>, u64, f32) -> Result<(), PhysicsError>,
    {
        self.restore_frame_with_registry_and_stepper(
            index,
            world,
            &CustomConstraintRegistry3d::new(),
            stepper,
        )
    }

    /// Like [`Self::restore_frame_with_registry`], delegating each intermediate tick between
    /// the nearest preceding keyframe and `index` to `stepper(world, target_step_tick, fixed_dt)`.
    /// Standard commands run before the callback. Custom payloads are ignored.
    ///
    /// # Errors
    ///
    /// Same as [`Self::restore_frame_with_registry`], plus any error returned by `stepper`.
    pub fn restore_frame_with_registry_and_stepper<F>(
        &self,
        index: usize,
        world: &mut World3dCore<P>,
        registry: &CustomConstraintRegistry3d,
        stepper: F,
    ) -> Result<u64, PhysicsError>
    where
        F: FnMut(&mut World3dCore<P>, u64, f32) -> Result<(), PhysicsError>,
    {
        self.restore_inner(index, world, registry, &mut |_, _, _| Ok(()), stepper)
    }

    fn restore_inner<H, F>(
        &self,
        index: usize,
        world: &mut World3dCore<P>,
        registry: &CustomConstraintRegistry3d,
        custom_handler: &mut H,
        stepper: F,
    ) -> Result<u64, PhysicsError>
    where
        H: FnMut(&mut World3dCore<P>, u32, &[u8]) -> Result<(), PhysicsError>,
        F: FnMut(&mut World3dCore<P>, u64, f32) -> Result<(), PhysicsError>,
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
            World3dCore::step_index,
            |w| w.state_digest(DigestMode::ExactInternal),
            |w, cmd_bytes| {
                let cmds = decode_commands_3d_core::<P>(cmd_bytes)?;
                run_commands_3d_core(w, &cmds, &mut *custom_handler)
            },
            stepper,
        )
    }
}

/// Dual-peer 3D desync report combining frame-level divergence with exact 1-ULP state diff.
#[derive(Clone, Debug, PartialEq)]
pub struct RecordingDiffReport3d<P: WorldPos3 = Vec3> {
    /// First frame-level divergence between peer A and peer B.
    pub divergence: RecordingDivergence,
    /// Exact bit-level world state difference at the first diverging frame, when decodable.
    pub state_diff: Option<WorldStateDiff3d<P>>,
    /// Reason field-level restoration did not produce a state diff.
    pub diff_error: Option<PhysicsError>,
    /// Optional annotation on peer A at the diverging frame.
    pub note_a: Option<String>,
    /// Optional annotation on peer B at the diverging frame.
    pub note_b: Option<String>,
}

/// Hybrid double-precision (`DVec3`) 3D desync report alias.
#[cfg(feature = "f64-world")]
pub type RecordingDiffReport3dF64 = RecordingDiffReport3d<DVec3>;

fn diff_recordings_3d_core<P: WorldPos3>(
    a_bytes: &[u8],
    b_bytes: &[u8],
    world_a: &mut World3dCore<P>,
    world_b: &mut World3dCore<P>,
    registry: &CustomConstraintRegistry3d,
    limits: RecordingLimits,
) -> Result<Option<RecordingDiffReport3d<P>>, PhysicsError> {
    let ra = WorldReplayer3dCore::<P>::from_bytes_with_limits(a_bytes, limits)?;
    let rb = WorldReplayer3dCore::<P>::from_bytes_with_limits(b_bytes, limits)?;
    let view_a = ra.archive_ref();
    let view_b = rb.archive_ref();
    let Some((divergence, state_diff, diff_error, note_a, note_b)) =
        diff_archives_with_restore(&view_a, &view_b, |frame_index| {
            ra.restore_frame_with_registry(frame_index, world_a, registry)?;
            rb.restore_frame_with_registry(frame_index, world_b, registry)?;
            Ok(diff_world_state_3d(world_a, world_b))
        })
    else {
        return Ok(None);
    };
    Ok(Some(RecordingDiffReport3d {
        divergence,
        state_diff,
        diff_error,
        note_a,
        note_b,
    }))
}

/// Compares two `f32` 3D recordings under default limits and pinpoints the first diverging tick
/// plus its first bit-level [`WorldStateDiff3d`] difference.
///
/// # Errors
///
/// Returns recording decode, schema, checksum, or limit errors if either stream cannot be opened.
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

/// Compares two `f32` 3D recordings under explicit custom-constraint registry and defensive
/// limits.
///
/// # Errors
///
/// Returns recording decode, schema, checksum, or limit errors if either stream cannot be opened.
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

/// Compares two `f32` 3D recordings using caller-provided preconfigured worlds.
///
/// # Errors
///
/// Returns recording decode, schema, checksum, or limit errors if either stream cannot be opened.
pub fn diff_recordings_3d_with_worlds(
    a_bytes: &[u8],
    b_bytes: &[u8],
    world_a: &mut World3d,
    world_b: &mut World3d,
    registry: &CustomConstraintRegistry3d,
    limits: RecordingLimits,
) -> Result<Option<RecordingDiffReport3d>, PhysicsError> {
    diff_recordings_3d_core(a_bytes, b_bytes, world_a, world_b, registry, limits)
}

/// Compares two hybrid `f64` 3D recordings under default limits and pinpoints the first
/// diverging tick plus its first bit-level [`WorldStateDiff3d<DVec3>`] difference.
///
/// # Errors
///
/// Returns recording decode, schema, checksum, or limit errors if either stream cannot be opened.
#[cfg(feature = "f64-world")]
pub fn diff_recordings_3d_f64(
    a_bytes: &[u8],
    b_bytes: &[u8],
) -> Result<Option<RecordingDiffReport3dF64>, PhysicsError> {
    diff_recordings_3d_f64_with_limits(
        a_bytes,
        b_bytes,
        &CustomConstraintRegistry3d::new(),
        RecordingLimits::default(),
    )
}

/// Compares two hybrid `f64` 3D recordings under explicit custom-constraint registry and
/// defensive limits.
///
/// # Errors
///
/// Returns recording decode, schema, checksum, or limit errors if either stream cannot be opened.
#[cfg(feature = "f64-world")]
pub fn diff_recordings_3d_f64_with_limits(
    a_bytes: &[u8],
    b_bytes: &[u8],
    registry: &CustomConstraintRegistry3d,
    limits: RecordingLimits,
) -> Result<Option<RecordingDiffReport3dF64>, PhysicsError> {
    let mut wa = World3dF64::new();
    let mut wb = World3dF64::new();
    diff_recordings_3d_f64_with_worlds(a_bytes, b_bytes, &mut wa, &mut wb, registry, limits)
}

/// Compares two hybrid `f64` 3D recordings using caller-provided preconfigured worlds.
///
/// # Errors
///
/// Returns recording decode, schema, checksum, or limit errors if either stream cannot be opened.
#[cfg(feature = "f64-world")]
pub fn diff_recordings_3d_f64_with_worlds(
    a_bytes: &[u8],
    b_bytes: &[u8],
    world_a: &mut World3dF64,
    world_b: &mut World3dF64,
    registry: &CustomConstraintRegistry3d,
    limits: RecordingLimits,
) -> Result<Option<RecordingDiffReport3dF64>, PhysicsError> {
    diff_recordings_3d_core(a_bytes, b_bytes, world_a, world_b, registry, limits)
}

// Both original 3D entry points already accept the registry in the same argument
// position as the explicitly named 2D helpers.
#[cfg(feature = "f64-world")]
pub use diff_recordings_3d_f64_with_limits as diff_recordings_3d_f64_with_registry;
#[cfg(feature = "f64-world")]
pub use diff_recordings_3d_f64_with_worlds as diff_recordings_3d_f64_with_worlds_and_registry;
pub use diff_recordings_3d_with_limits as diff_recordings_3d_with_registry;
pub use diff_recordings_3d_with_worlds as diff_recordings_3d_with_worlds_and_registry;
