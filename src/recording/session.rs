//! Shared recording and seek logic for all dimensions and precisions.
use super::*;
use core::marker::PhantomData;

type Res<T = ()> = Result<T, PhysicsError>;
type Handler<'a, W> = dyn FnMut(&mut W, u32, &[u8]) -> Res + 'a;
type Stepper<'a, W> = dyn FnMut(&mut W, u64, f32) -> Res + 'a;

/// Optional hooks used while seeking from the nearest keyframe. Handlers run before
/// the stepper. External callback side effects are outside the world transaction.
pub struct ReplayOptions<'a, W, R> {
    /// Codecs for restoring user constraints from a keyframe.
    pub registry: Option<&'a R>,
    /// Processes host-defined commands, ignored by default.
    pub custom_handler: Option<&'a mut Handler<'a, W>>,
    /// Advances one tick instead of using the inline scheduler.
    pub stepper: Option<&'a mut Stepper<'a, W>>,
}
impl<W, R> Default for ReplayOptions<'_, W, R> {
    fn default() -> Self {
        Self {
            registry: None,
            custom_handler: None,
            stepper: None,
        }
    }
}

// Opening an archive only needs its world tag. The two 2D command formats
// have distinct enums and are selected when recording or replaying commands.
pub trait RecordingKind {
    const KIND: WorldKind;
}

pub trait RecordableWorld: RecordingKind + Sized {
    type Command;
    type Registry: Default;
    fn tick(&self) -> u64;
    fn digest(&self) -> Res<[u8; 32]>;
    fn profile(&self) -> RecordingStepProfile;
    fn keyframe(&self, out: &mut Vec<u8>, registry: &Self::Registry) -> Res;
    fn restore(&mut self, bytes: &[u8], registry: &Self::Registry, limits: BinaryLimits) -> Res;
    fn transaction<T, E: From<PhysicsError>>(
        &mut self,
        run: impl FnOnce(&mut Self) -> Result<T, E>,
    ) -> Result<T, E>;
    fn step(&mut self, dt: f32) -> Res;
    fn encode(commands: &[Self::Command], out: &mut Vec<u8>) -> Res;
    fn decode(bytes: &[u8], max_bytes: usize) -> Res<Vec<Self::Command>>;
    fn apply(
        &mut self,
        commands: &[Self::Command],
        handler: impl FnMut(&mut Self, u32, &[u8]) -> Res,
    ) -> Res;
    fn encoded(commands: &[Self::Command]) -> Res<Option<Vec<u8>>> {
        if commands.is_empty() {
            return Ok(None);
        }
        let mut bytes = Vec::new();
        Self::encode(commands, &mut bytes)?;
        Ok(Some(bytes))
    }
    fn next_tick(&self) -> Res<u64> {
        self.tick()
            .checked_add(1)
            .ok_or(PhysicsError::CapacityExceeded)
    }
}

// Both destinations preflight command bytes, notes and tick order before mutation.
macro_rules! step_methods {
    ($error:ty, $write:ident $(, $preflight:ident)?) => {
        /// Applies commands, steps once and records the result atomically with respect to the world.
        pub fn step_and_record(
            &mut self,
            world: &mut T,
            commands: &[T::Command],
            note: Option<&str>,
        ) -> Result<(), $error> {
            self.step_and_record_with_registry(world, &Default::default(), commands, note)
        }
        /// Uses the given codecs when this step embeds a keyframe.
        pub fn step_and_record_with_registry(
            &mut self,
            world: &mut T,
            registry: &T::Registry,
            commands: &[T::Command],
            note: Option<&str>,
        ) -> Result<(), $error> {
            self.step_and_record_with_registry_and_custom(world, registry, commands, note, |_, _, _| Ok(()))
        }
        /// Dispatches custom commands before stepping.
        pub fn step_and_record_with_custom<F: FnMut(&mut T, u32, &[u8]) -> Res>(
            &mut self,
            world: &mut T,
            commands: &[T::Command],
            note: Option<&str>,
            handler: F,
        ) -> Result<(), $error> {
            self.step_and_record_with_registry_and_custom(
                world,
                &Default::default(),
                commands,
                note,
                handler,
            )
        }
        /// Combines command dispatch and constraint codecs. Failures restore the world snapshot.
        pub fn step_and_record_with_registry_and_custom<F: FnMut(&mut T, u32, &[u8]) -> Res>(
            &mut self,
            world: &mut T,
            registry: &T::Registry,
            commands: &[T::Command],
            note: Option<&str>,
            handler: F,
        ) -> Result<(), $error> {
            $(self.core.$preflight()?;)?
            let note = validate_note(note)?;
            let bytes = T::encoded(commands)?;
            self.core.check_next_tick(world.next_tick()?)?;
            let dt = self.core.fixed_dt();
            world.transaction(|w| {
                w.apply(commands, handler)?;
                w.step(dt)?;
                self.$write(w, registry, bytes, note)
            })
        }
    };
}

/// In-memory recording with periodic binary keyframes and optional step profiles.
pub struct Recorder<T> {
    core: RecorderCore,
    marker: PhantomData<fn() -> T>,
}
impl<T> Clone for Recorder<T> {
    fn clone(&self) -> Self {
        Self {
            core: self.core.clone(),
            marker: PhantomData,
        }
    }
}
impl<T> core::fmt::Debug for Recorder<T> {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        self.core.fmt(f)
    }
}
impl<T: RecordingKind> Recorder<T> {
    pub(super) fn open(fixed_dt: f32, label: &str) -> Res<Self> {
        Ok(Self {
            core: RecorderCore::try_new(T::KIND, fixed_dt, label)?,
            marker: PhantomData,
        })
    }
    /// Sets the keyframe interval in recorded frames (default one).
    pub fn with_keyframe_interval(mut self, interval: u64) -> Self {
        self.core.set_keyframe_interval(interval);
        self
    }
    /// Enables automatic step profile capture.
    pub fn with_profile_capture(mut self, enabled: bool) -> Self {
        self.core.set_profile_capture(enabled);
        self
    }
    /// Enables deterministic BXLZ compression.
    pub fn with_compression(mut self, enabled: bool) -> Self {
        self.core.set_compression(enabled);
        self
    }
}
impl<T: RecordableWorld> Recorder<T> {
    /// Records the current tick.
    pub fn record_frame(&mut self, world: &T, note: Option<&str>) -> Res {
        self.record_frame_with_registry(world, &Default::default(), note)
    }
    /// Records the current tick using registered constraint codecs.
    pub fn record_frame_with_registry(
        &mut self,
        world: &T,
        registry: &T::Registry,
        note: Option<&str>,
    ) -> Res {
        self.record_frame_with_commands_and_registry(world, registry, &[], note)
    }
    /// Records the current tick and its pre-step commands.
    pub fn record_frame_with_commands(
        &mut self,
        world: &T,
        commands: &[T::Command],
        note: Option<&str>,
    ) -> Res {
        self.record_frame_with_commands_and_registry(world, &Default::default(), commands, note)
    }
    /// Records pre-step commands and uses the registry for any embedded keyframe.
    pub fn record_frame_with_commands_and_registry(
        &mut self,
        world: &T,
        registry: &T::Registry,
        commands: &[T::Command],
        note: Option<&str>,
    ) -> Res {
        self.append(
            world,
            registry,
            T::encoded(commands)?,
            validate_note(note)?,
            self.core.should_embed_keyframe(),
        )
    }
    /// Forces a keyframe regardless of the configured interval.
    pub fn record_keyframe(&mut self, world: &T, note: Option<&str>) -> Res {
        self.record_keyframe_with_registry(world, &Default::default(), note)
    }
    /// Forces a keyframe regardless of the configured interval using registered constraint codecs.
    pub fn record_keyframe_with_registry(
        &mut self,
        world: &T,
        registry: &T::Registry,
        note: Option<&str>,
    ) -> Res {
        self.append(world, registry, None, validate_note(note)?, true)
    }
    fn append(
        &mut self,
        world: &T,
        registry: &T::Registry,
        commands: Option<Vec<u8>>,
        note: Option<String>,
        embed: bool,
    ) -> Res {
        self.core.record_frame_prevalidated(
            world.tick(),
            commands,
            note,
            embed,
            || world.digest(),
            |out| world.keyframe(out, registry),
            || world.profile(),
        )
    }
    fn append_step(
        &mut self,
        world: &T,
        registry: &T::Registry,
        commands: Option<Vec<u8>>,
        note: Option<String>,
    ) -> Res {
        self.append(
            world,
            registry,
            commands,
            note,
            self.core.should_embed_keyframe(),
        )
    }
    step_methods!(PhysicsError, append_step);
}
impl<T> Recorder<T> {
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

/// Streaming recorder that writes authenticated chunks to a host writer.
#[cfg(feature = "std")]
pub struct Stream<W: std::io::Write, T> {
    core: StreamingRecorderCore<W>,
    marker: PhantomData<fn() -> T>,
}
#[cfg(feature = "std")]
impl<W: std::io::Write, T: RecordingKind> Stream<W, T> {
    pub(super) fn open(
        writer: W,
        fixed_dt: f32,
        label: &str,
        config: StreamChunkConfig,
    ) -> Result<Self, StreamingRecordingError> {
        Ok(Self {
            core: StreamingRecorderCore::try_new(writer, T::KIND, fixed_dt, label, config)?,
            marker: PhantomData,
        })
    }
    /// Sets the keyframe interval in recorded frames.
    pub fn with_keyframe_interval(mut self, interval: u64) -> Self {
        self.core.set_keyframe_interval(interval);
        self
    }
    /// Enables automatic step profile capture.
    pub fn with_profile_capture(mut self, enabled: bool) -> Self {
        self.core.set_profile_capture(enabled);
        self
    }
}
#[cfg(feature = "std")]
impl<W: std::io::Write, T: RecordableWorld> Stream<W, T> {
    /// Streams the current tick with its optional pre-step commands.
    pub fn record_frame(
        &mut self,
        world: &T,
        commands: &[T::Command],
        note: Option<&str>,
    ) -> Result<(), StreamingRecordingError> {
        self.record_frame_with_registry(world, &Default::default(), commands, note)
    }
    /// Streams a tick using registered constraint codecs for keyframes.
    pub fn record_frame_with_registry(
        &mut self,
        world: &T,
        registry: &T::Registry,
        commands: &[T::Command],
        note: Option<&str>,
    ) -> Result<(), StreamingRecordingError> {
        self.core.ensure_writable()?;
        let note = validate_note(note)?;
        self.append(world, registry, T::encoded(commands)?, note)
    }
    fn append(
        &mut self,
        world: &T,
        registry: &T::Registry,
        commands: Option<Vec<u8>>,
        note: Option<String>,
    ) -> Result<(), StreamingRecordingError> {
        self.core.write_frame_prevalidated(
            world.tick(),
            commands,
            note,
            || world.digest(),
            |out| world.keyframe(out, registry),
            || world.profile(),
        )
    }
    step_methods!(StreamingRecordingError, append, ensure_writable);
}
#[cfg(feature = "std")]
impl<W: std::io::Write, T> Stream<W, T> {
    /// Writes the authenticated footer and returns the writer.
    pub fn finish(self) -> Result<W, StreamingRecordingError> {
        self.core.finish()
    }
}

/// Validated seekable view over an offline or streaming recording.
pub struct Replayer<'a, T> {
    storage: ReplayerStorage<'a>,
    limits: RecordingLimits,
    marker: PhantomData<fn() -> T>,
}
impl<T> Clone for Replayer<'_, T> {
    fn clone(&self) -> Self {
        Self {
            storage: self.storage.clone(),
            limits: self.limits,
            marker: PhantomData,
        }
    }
}
impl<T> core::fmt::Debug for Replayer<'_, T> {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("Replayer")
            .field("storage", &self.storage)
            .field("limits", &self.limits)
            .finish()
    }
}
impl<'a, T: RecordingKind> Replayer<'a, T> {
    /// Opens a trusted recording without resource ceilings. Wire validation still applies.
    ///
    /// # Errors
    ///
    /// Returns [`PhysicsError::BinarySchema`] on mismatched world kind, or wire/checksum errors.
    pub fn from_bytes_unchecked(bytes: &'a [u8]) -> Result<Self, PhysicsError> {
        Self::from_bytes_with_limits(bytes, RecordingLimits::unbounded())
    }

    /// Validates and opens a recording under explicit defensive limits.
    ///
    /// # Errors
    ///
    /// Returns [`PhysicsError::BinarySchema`] on mismatched world kind, or propagates decode,
    /// checksum, and [`PhysicsError::BinaryLimitExceeded`] errors.
    pub fn from_bytes_with_limits(
        bytes: &'a [u8],
        limits: RecordingLimits,
    ) -> Result<Self, PhysicsError> {
        let storage = match super::archive::ParsedArchive::decode(bytes, limits)? {
            super::archive::ParsedArchive::Borrowed(archive) => ReplayerStorage::Borrowed(archive),
            super::archive::ParsedArchive::Decoded(archive) => ReplayerStorage::Owned(archive),
        };
        if storage.header().world_kind != T::KIND {
            return Err(PhysicsError::BinarySchema);
        }
        Ok(Self {
            storage,
            limits,
            marker: PhantomData,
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
        if decoded.header.world_kind != T::KIND {
            return Err(PhysicsError::BinarySchema);
        }
        Ok(Self {
            storage: ReplayerStorage::from_decoded(decoded, limits)?,
            limits,
            marker: PhantomData,
        })
    }

    /// Borrows an owned, validated archive without copying frame payloads.
    pub fn from_recording(recording: &'a OwnedRecording) -> Res<Self> {
        if recording.header().world_kind != T::KIND {
            return Err(PhysicsError::BinarySchema);
        }
        Ok(Self {
            storage: ReplayerStorage::Source(recording),
            limits: recording.limits(),
            marker: PhantomData,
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
}
impl<'a, T: RecordableWorld> Replayer<'a, T> {
    /// Restores and verifies a frame atomically with default options.
    pub fn restore_frame(&self, index: usize, world: &mut T) -> Res<u64> {
        self.restore_frame_with_options(index, world, Default::default())
    }
    /// Decodes the nearest keyframe and replays commands and ticks in order. Any
    /// codec, callback, step or digest error rolls back the destination world.
    pub fn restore_frame_with_options(
        &self,
        index: usize,
        world: &mut T,
        options: ReplayOptions<'_, T, T::Registry>,
    ) -> Res<u64> {
        if index >= self.frame_count() {
            return Err(PhysicsError::InvalidParameter);
        }
        let start = self
            .storage
            .nearest_keyframe_at_or_before(index)
            .ok_or(PhysicsError::BinaryMalformed)?;
        self.replay_from(start, index, world, true, options)
    }

    /// Advances from the immediately preceding frame without decoding a keyframe.
    ///
    /// The destination world must match the preceding frame's tick and digest.
    /// If the requested frame has a keyframe, it is restored directly instead.
    /// Any validation, command, step or digest error leaves the world unchanged.
    pub fn restore_next_frame(&self, index: usize, world: &mut T) -> Res<u64> {
        let target = self.frame(index).ok_or(PhysicsError::InvalidParameter)?;
        if target.world_state.is_some() {
            return self.restore_frame(index, world);
        }
        let start = index.checked_sub(1).ok_or(PhysicsError::InvalidParameter)?;
        self.replay_from(start, index, world, false, Default::default())
    }

    fn replay_from(
        &self,
        start: usize,
        index: usize,
        world: &mut T,
        restore_keyframe: bool,
        options: ReplayOptions<'_, T, T::Registry>,
    ) -> Res<u64> {
        let ReplayOptions {
            registry,
            mut custom_handler,
            mut stepper,
        } = options;
        let storage = &self.storage;
        let limits = self.limits;
        let target = storage.frame(index).ok_or(PhysicsError::InvalidParameter)?;
        let initial = storage.frame(start).ok_or(PhysicsError::BinaryMalformed)?;
        let total_steps = target
            .tick
            .checked_sub(initial.tick)
            .ok_or(PhysicsError::BinaryMalformed)?;
        if total_steps > limits.max_frames as u64 {
            return Err(PhysicsError::BinaryLimitExceeded {
                kind: BinaryLimitKind::Frames,
                limit: limits.max_frames,
                requested: usize::try_from(total_steps).unwrap_or(usize::MAX),
            });
        }
        let dt = storage.header().fixed_dt;
        let mut advance = |world: &mut T, tick, dt| match &mut stepper {
            Some(step) => step(world, tick, dt),
            None => world.step(dt),
        };

        world.transaction(|world| {
            if restore_keyframe {
                let blob = initial.world_state.ok_or(PhysicsError::BinaryMalformed)?;
                match registry {
                    Some(registry) => world.restore(blob, registry, limits.binary_limits)?,
                    None => world.restore(blob, &Default::default(), limits.binary_limits)?,
                }
            }
            if world.tick() != initial.tick {
                return Err(PhysicsError::BinaryMalformed);
            }
            if world.digest()? != initial.digest {
                return Err(PhysicsError::BinaryChecksum);
            }
            let mut cur_tick = initial.tick;
            for fi in (start + 1)..=index {
                let frame = storage.frame(fi).ok_or(PhysicsError::BinaryMalformed)?;
                if frame.tick <= cur_tick || frame.tick > target.tick {
                    return Err(PhysicsError::BinaryMalformed);
                }
                for gap_tick in (cur_tick + 1)..frame.tick {
                    advance(world, gap_tick, dt)?;
                }
                if let Some(cmd_bytes) = frame.commands {
                    world.apply(
                        &T::decode(cmd_bytes, limits.max_command_bytes)?,
                        |w, tag, payload| match &mut custom_handler {
                            Some(handler) => handler(w, tag, payload),
                            None => Ok(()),
                        },
                    )?;
                }
                advance(world, frame.tick, dt)?;
                cur_tick = frame.tick;
            }
            if world.tick() != target.tick {
                return Err(PhysicsError::BinaryMalformed);
            }
            if world.digest()? != target.digest {
                return Err(PhysicsError::BinaryChecksum);
            }
            Ok(target.tick)
        })
    }
    /// Restores a frame using registered constraint codecs.
    pub fn restore_frame_with_registry(
        &self,
        index: usize,
        world: &mut T,
        registry: &T::Registry,
    ) -> Res<u64> {
        self.restore_frame_with_options(
            index,
            world,
            ReplayOptions {
                registry: Some(registry),
                ..Default::default()
            },
        )
    }
    /// Dispatches custom commands during replay.
    pub fn restore_frame_with_custom_handler<H: FnMut(&mut T, u32, &[u8]) -> Res>(
        &self,
        index: usize,
        world: &mut T,
        mut handler: H,
    ) -> Res<u64> {
        self.restore_frame_with_options(
            index,
            world,
            ReplayOptions {
                custom_handler: Some(&mut handler),
                ..Default::default()
            },
        )
    }
    /// Replays standard commands before each host step.
    pub fn restore_frame_with_stepper<F: FnMut(&mut T, u64, f32) -> Res>(
        &self,
        index: usize,
        world: &mut T,
        mut stepper: F,
    ) -> Res<u64> {
        self.restore_frame_with_options(
            index,
            world,
            ReplayOptions {
                stepper: Some(&mut stepper),
                ..Default::default()
            },
        )
    }
    /// Uses a registry and delegates stepping to the host.
    pub fn restore_frame_with_registry_and_stepper<F: FnMut(&mut T, u64, f32) -> Res>(
        &self,
        index: usize,
        world: &mut T,
        registry: &T::Registry,
        mut stepper: F,
    ) -> Res<u64> {
        self.restore_frame_with_options(
            index,
            world,
            ReplayOptions {
                registry: Some(registry),
                stepper: Some(&mut stepper),
                ..Default::default()
            },
        )
    }
}
