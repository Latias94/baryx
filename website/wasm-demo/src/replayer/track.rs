use baryx::core::rollback::DigestMode;
use baryx::core::scheduler::InlineScheduler;
use baryx::foundation::binary::{BinaryLimits, WorldKind};
use baryx::foundation::error::PhysicsError;
use baryx::recording::{
    RecordingLimits, RecordingStepProfile, STREAM_RECORDING_MAGIC, apply_commands_2d,
    apply_commands_3d, decode_commands_2d, decode_commands_3d, decode_recording,
    decode_recording_owned,
};
use baryx_2d::{World2d, World2dSnapshot};
use baryx_3d::{CustomConstraintRegistry3d, World3d, World3dSnapshot};

pub(super) enum WorldSlot {
    D2(Box<World2d>),
    D3(Box<World3d>),
}

impl WorldSlot {
    fn new(kind: WorldKind) -> Option<Self> {
        match kind {
            WorldKind::World2d => Some(Self::D2(Box::new(World2d::new()))),
            WorldKind::World3d => Some(Self::D3(Box::new(World3d::new()))),
            _ => None,
        }
    }
}

pub(super) enum FrameStorage {
    Slice(usize, usize),
    Owned(Vec<u8>),
}

impl FrameStorage {
    fn from_borrowed(backing: &[u8], sub: &[u8]) -> Self {
        if sub.is_empty() {
            return Self::Slice(0, 0);
        }
        let base = backing.as_ptr() as usize;
        let ptr = sub.as_ptr() as usize;
        if let Some(off) = ptr.checked_sub(base)
            && off
                .checked_add(sub.len())
                .is_some_and(|end| end <= backing.len())
        {
            Self::Slice(off, sub.len())
        } else {
            Self::Owned(sub.to_vec())
        }
    }

    pub(super) fn as_bytes<'a>(&'a self, backing: &'a [u8]) -> &'a [u8] {
        match self {
            Self::Slice(off, len) => &backing[*off..*off + *len],
            Self::Owned(vec) => vec.as_slice(),
        }
    }

    pub(super) fn as_str<'a>(&'a self, backing: &'a [u8]) -> &'a str {
        core::str::from_utf8(self.as_bytes(backing)).unwrap_or("")
    }
}

pub(super) struct StoredFrame {
    pub(super) tick: u64,
    pub(super) digest: [u8; 32],
    pub(super) world_state: Option<FrameStorage>,
    pub(super) note: Option<FrameStorage>,
    pub(super) commands: Option<FrameStorage>,
    pub(super) profile: Option<RecordingStepProfile>,
}

pub(super) struct LoadedTrack {
    pub(super) bytes: Vec<u8>,
    pub(super) kind: WorldKind,
    pub(super) fixed_dt: f32,
    pub(super) label: String,
    pub(super) frames: Vec<StoredFrame>,
    pub(super) metadata_only: bool,
    pub(super) world: WorldSlot,
    pub(super) loaded_index: Option<usize>,
}

fn map_recording_err(e: PhysicsError) -> &'static str {
    match e {
        PhysicsError::BinaryChecksum => "BARYXREC checksum mismatch",
        PhysicsError::BinarySchema => "Unsupported BARYXREC schema or world kind",
        PhysicsError::CapacityExceeded | PhysicsError::BinaryLimitExceeded { .. } => {
            "BARYXREC archive exceeds defensive limits"
        }
        _ => "Malformed BARYXREC archive",
    }
}

fn map_keyframe_err(e: PhysicsError) -> &'static str {
    match e {
        PhysicsError::BinaryCapabilityMissing => {
            "Keyframe requires registered extension unavailable in Web Replayer"
        }
        PhysicsError::BinaryChecksum => {
            "Sparse replay digest diverged from recorded frame (missing host input)"
        }
        PhysicsError::BinarySchema => "Unsupported BARYXWLD schema in keyframe",
        PhysicsError::CapacityExceeded | PhysicsError::BinaryLimitExceeded { .. } => {
            "Keyframe exceeds Web Replayer memory limits"
        }
        _ => "Failed to decode BARYXWLD keyframe",
    }
}

impl LoadedTrack {
    pub(super) fn from_bytes(bytes: Vec<u8>) -> Result<Self, &'static str> {
        let map_err = map_recording_err;
        let limits = RecordingLimits::default();
        let owned_frames = |src: Vec<baryx::recording::RecordingFrame>| -> Vec<StoredFrame> {
            src.into_iter()
                .map(|f| StoredFrame {
                    tick: f.tick,
                    digest: f.digest,
                    world_state: f.world_state.map(FrameStorage::Owned),
                    note: f.note.map(|s| FrameStorage::Owned(s.into_bytes())),
                    commands: f.commands.map(FrameStorage::Owned),
                    profile: f.profile,
                })
                .collect()
        };
        let (kind, fixed_dt, label, frames): (WorldKind, f32, String, Vec<StoredFrame>) =
            if bytes.len() >= 8 && &bytes[..8] == STREAM_RECORDING_MAGIC {
                let parsed = decode_recording_owned(&bytes, limits).map_err(map_err)?;
                (
                    parsed.header.world_kind,
                    parsed.header.fixed_dt,
                    parsed.archive.label,
                    owned_frames(parsed.archive.frames),
                )
            } else {
                match decode_recording(&bytes, limits) {
                    Ok(borrowed) => {
                        let frames = borrowed
                            .frames
                            .into_iter()
                            .map(|f| StoredFrame {
                                tick: f.tick,
                                digest: f.digest,
                                world_state: f
                                    .world_state
                                    .map(|s| FrameStorage::from_borrowed(&bytes, s)),
                                note: f
                                    .note
                                    .map(|s| FrameStorage::from_borrowed(&bytes, s.as_bytes())),
                                commands: f
                                    .commands
                                    .map(|s| FrameStorage::from_borrowed(&bytes, s)),
                                profile: f.profile,
                            })
                            .collect();
                        (
                            borrowed.header.world_kind,
                            borrowed.header.fixed_dt,
                            borrowed.label.to_string(),
                            frames,
                        )
                    }
                    Err(PhysicsError::BinaryCapabilityMissing) => {
                        let parsed = decode_recording_owned(&bytes, limits).map_err(map_err)?;
                        (
                            parsed.header.world_kind,
                            parsed.header.fixed_dt,
                            parsed.archive.label,
                            owned_frames(parsed.archive.frames),
                        )
                    }
                    Err(e) => return Err(map_err(e)),
                }
            };
        if frames.is_empty() {
            return Err("BARYXREC archive contains zero frames");
        }
        let world = WorldSlot::new(kind)
            .ok_or("Web Replayer currently supports World2d and World3d f32 recordings")?;

        let has_any_keyframe = frames.iter().any(|f| f.world_state.is_some());

        let mut track = Self {
            bytes,
            kind,
            fixed_dt,
            label,
            frames,
            metadata_only: !has_any_keyframe,
            world,
            loaded_index: None,
        };
        // Eagerly validate that frame 0 restores cleanly when keyframes are present, so tracks
        // requiring unregistered extensions are rejected atomically before replacing active state.
        if !track.metadata_only {
            track.seek(0)?;
        }
        Ok(track)
    }

    pub(super) fn frame_count(&self) -> usize {
        self.frames.len()
    }

    fn nearest_keyframe_at_or_before(&self, index: usize) -> Option<usize> {
        let limit = index.min(self.frames.len().saturating_sub(1));
        (0..=limit)
            .rev()
            .find(|&i| self.frames[i].world_state.is_some())
    }

    fn restore_verified(&mut self, index: usize) -> Result<u64, &'static str> {
        if index >= self.frames.len() {
            return Err("Frame index out of range");
        }
        if self.metadata_only {
            self.loaded_index = Some(index);
            return Ok(self.frames[index].tick);
        }
        if self.loaded_index == Some(index) {
            return Ok(self.frames[index].tick);
        }

        let target_tick = self.frames[index].tick;
        let target_digest = self.frames[index].digest;
        let fixed_dt = self.fixed_dt;

        // Fast path: sequential forward playback from an already-verified preceding frame without
        // a keyframe on the target tick (avoids re-decoding the earlier keyframe).
        if self.frames[index].world_state.is_none()
            && self.loaded_index.is_some_and(|prev| prev + 1 == index)
        {
            let prev_tick = self.frames[index - 1].tick;
            if let Some(delta) = target_tick.checked_sub(prev_tick)
                && delta > 0
                && delta <= 64
            {
                let cmd_bytes = self.frames[index]
                    .commands
                    .as_ref()
                    .map(|c| c.as_bytes(&self.bytes));
                let fast_ok = match &mut self.world {
                    WorldSlot::D2(w) => {
                        let mut backup = World2dSnapshot::default();
                        w.capture_snapshot(&mut backup);
                        let res = (|| -> Result<(), PhysicsError> {
                            for _ in 0..(delta - 1) {
                                w.step_with_scheduler(fixed_dt, &InlineScheduler)?;
                            }
                            if let Some(raw) = cmd_bytes {
                                let cmds = decode_commands_2d(raw)?;
                                apply_commands_2d(w, &cmds)?;
                            }
                            w.step_with_scheduler(fixed_dt, &InlineScheduler)?;
                            if w.step_index() != target_tick
                                || w.canonical_digest(DigestMode::ExactInternal)? != target_digest
                            {
                                return Err(PhysicsError::BinaryChecksum);
                            }
                            Ok(())
                        })();
                        if res.is_err() {
                            let _ = w.restore_snapshot(&backup);
                        }
                        res.is_ok()
                    }
                    WorldSlot::D3(w) => {
                        let mut backup = World3dSnapshot::default();
                        w.capture_snapshot(&mut backup);
                        let res = (|| -> Result<(), PhysicsError> {
                            for _ in 0..(delta - 1) {
                                w.step_with_scheduler(fixed_dt, &InlineScheduler)?;
                            }
                            if let Some(raw) = cmd_bytes {
                                let cmds = decode_commands_3d(raw)?;
                                apply_commands_3d(w, &cmds)?;
                            }
                            w.step_with_scheduler(fixed_dt, &InlineScheduler)?;
                            if w.step_index() != target_tick
                                || w.state_digest(DigestMode::ExactInternal)? != target_digest
                            {
                                return Err(PhysicsError::BinaryChecksum);
                            }
                            Ok(())
                        })();
                        if res.is_err() {
                            let _ = w.restore_snapshot(&backup);
                        }
                        res.is_ok()
                    }
                };
                if fast_ok {
                    self.loaded_index = Some(index);
                    return Ok(target_tick);
                }
            }
        }

        let kf_idx = self
            .nearest_keyframe_at_or_before(index)
            .ok_or("No preceding BARYXWLD keyframe for requested frame")?;
        let kf_tick = self.frames[kf_idx].tick;
        let kf_digest = self.frames[kf_idx].digest;
        let total_steps = target_tick
            .checked_sub(kf_tick)
            .ok_or("Non-monotonic frame tick")?;
        if total_steps > RecordingLimits::default().max_frames as u64 {
            return Err("Sparse replay step gap exceeds safe limit");
        }
        let blob = self.frames[kf_idx]
            .world_state
            .as_ref()
            .map(|b| b.as_bytes(&self.bytes))
            .ok_or("Missing BARYXWLD keyframe blob")?;
        let limits = BinaryLimits::default();

        let err_label = map_keyframe_err;

        match &mut self.world {
            WorldSlot::D2(w) => {
                let mut backup = World2dSnapshot::default();
                w.capture_snapshot(&mut backup);
                let outcome = (|| -> Result<(), PhysicsError> {
                    w.decode_binary_state_with_limits(blob, limits)?;
                    if w.step_index() != kf_tick {
                        return Err(PhysicsError::BinaryMalformed);
                    }
                    if w.canonical_digest(DigestMode::ExactInternal)? != kf_digest {
                        return Err(PhysicsError::BinaryChecksum);
                    }
                    let mut cur_tick = kf_tick;
                    for fi in (kf_idx + 1)..=index {
                        let frame = &self.frames[fi];
                        if frame.tick <= cur_tick || frame.tick > target_tick {
                            return Err(PhysicsError::BinaryMalformed);
                        }
                        for _ in (cur_tick + 1)..frame.tick {
                            w.step_with_scheduler(fixed_dt, &InlineScheduler)?;
                        }
                        if let Some(raw) = frame.commands.as_ref().map(|c| c.as_bytes(&self.bytes))
                        {
                            let cmds = decode_commands_2d(raw)?;
                            apply_commands_2d(w, &cmds)?;
                        }
                        w.step_with_scheduler(fixed_dt, &InlineScheduler)?;
                        cur_tick = frame.tick;
                    }
                    if w.step_index() != target_tick {
                        return Err(PhysicsError::BinaryMalformed);
                    }
                    if w.canonical_digest(DigestMode::ExactInternal)? != target_digest {
                        return Err(PhysicsError::BinaryChecksum);
                    }
                    Ok(())
                })();
                if let Err(e) = outcome {
                    let _ = w.restore_snapshot(&backup);
                    return Err(err_label(e));
                }
            }
            WorldSlot::D3(w) => {
                let mut backup = World3dSnapshot::default();
                w.capture_snapshot(&mut backup);
                let registry = CustomConstraintRegistry3d::new();
                let outcome = (|| -> Result<(), PhysicsError> {
                    w.decode_binary_state_with_registry_and_limits(blob, &registry, limits)?;
                    if w.step_index() != kf_tick {
                        return Err(PhysicsError::BinaryMalformed);
                    }
                    if w.state_digest(DigestMode::ExactInternal)? != kf_digest {
                        return Err(PhysicsError::BinaryChecksum);
                    }
                    let mut cur_tick = kf_tick;
                    for fi in (kf_idx + 1)..=index {
                        let frame = &self.frames[fi];
                        if frame.tick <= cur_tick || frame.tick > target_tick {
                            return Err(PhysicsError::BinaryMalformed);
                        }
                        for _ in (cur_tick + 1)..frame.tick {
                            w.step_with_scheduler(fixed_dt, &InlineScheduler)?;
                        }
                        if let Some(raw) = frame.commands.as_ref().map(|c| c.as_bytes(&self.bytes))
                        {
                            let cmds = decode_commands_3d(raw)?;
                            apply_commands_3d(w, &cmds)?;
                        }
                        w.step_with_scheduler(fixed_dt, &InlineScheduler)?;
                        cur_tick = frame.tick;
                    }
                    if w.step_index() != target_tick {
                        return Err(PhysicsError::BinaryMalformed);
                    }
                    if w.state_digest(DigestMode::ExactInternal)? != target_digest {
                        return Err(PhysicsError::BinaryChecksum);
                    }
                    Ok(())
                })();
                if let Err(e) = outcome {
                    let _ = w.restore_snapshot(&backup);
                    return Err(err_label(e));
                }
            }
        }
        self.loaded_index = Some(index);
        Ok(target_tick)
    }

    pub(super) fn seek(&mut self, index: usize) -> Result<u64, &'static str> {
        self.restore_verified(index)
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum DivergenceKind {
    None,
    Digest,
    Tick,
    Length,
    Timestep,
    WorldKind,
}

impl DivergenceKind {
    pub(super) fn as_str(self) -> &'static str {
        match self {
            Self::None => "none",
            Self::Digest => "digest",
            Self::Tick => "tick",
            Self::Length => "length",
            Self::Timestep => "timestep",
            Self::WorldKind => "world_kind",
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use baryx::foundation::error::BinaryLimitKind;

    #[test]
    fn replayer_classifies_binary_limit_exceeded_as_limit_error() {
        let err = PhysicsError::BinaryLimitExceeded {
            kind: BinaryLimitKind::TotalBytes,
            limit: 1024,
            requested: 2048,
        };
        assert_eq!(
            map_recording_err(err),
            "BARYXREC archive exceeds defensive limits"
        );
        assert_eq!(
            map_keyframe_err(err),
            "Keyframe exceeds Web Replayer memory limits"
        );
    }
}
