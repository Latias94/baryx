use baryx::foundation::binary::WorldKind;
use baryx::foundation::error::{BinaryLimitKind, PhysicsError};
use baryx::recording::{
    OwnedRecording, RecordingFrameRef, RecordingLimits, WorldReplayer2d, WorldReplayer3d,
};
use baryx_2d::World2d;
use baryx_3d::World3d;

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

pub(super) struct LoadedTrack {
    pub(super) recording: OwnedRecording,
    pub(super) kind: WorldKind,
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
        PhysicsError::BinaryLimitExceeded {
            kind: BinaryLimitKind::Frames,
            ..
        } => "Sparse replay step gap exceeds safe limit",
        PhysicsError::CapacityExceeded | PhysicsError::BinaryLimitExceeded { .. } => {
            "Keyframe exceeds Web Replayer memory limits"
        }
        _ => "Failed to decode BARYXWLD keyframe",
    }
}

impl LoadedTrack {
    pub(super) fn from_bytes(bytes: Vec<u8>) -> Result<Self, &'static str> {
        let recording = OwnedRecording::from_bytes(bytes, RecordingLimits::default())
            .map_err(map_recording_err)?;
        if recording.frame_count() == 0 {
            return Err("BARYXREC archive contains zero frames");
        }
        let kind = recording.header().world_kind;
        let world = WorldSlot::new(kind)
            .ok_or("Web Replayer currently supports World2d and World3d f32 recordings")?;
        let metadata_only = (0..recording.frame_count()).all(|index| {
            recording
                .frame(index)
                .is_none_or(|frame| frame.world_state.is_none())
        });
        let mut track = Self {
            recording,
            kind,
            metadata_only,
            world,
            loaded_index: None,
        };
        // Validate the first keyframe before replacing an active track.
        if !track.metadata_only {
            track.seek(0)?;
        }
        Ok(track)
    }

    pub(super) fn frame_count(&self) -> usize {
        self.recording.frame_count()
    }

    pub(super) fn frame(&self, index: usize) -> Option<RecordingFrameRef<'_>> {
        self.recording.frame(index)
    }

    pub(super) fn seek(&mut self, index: usize) -> Result<u64, &'static str> {
        let frame = self.frame(index).ok_or("Frame index out of range")?;
        let tick = frame.tick;
        if !self.metadata_only && self.loaded_index != Some(index) {
            let sequential = frame.world_state.is_none()
                && self.loaded_index.is_some_and(|prev| {
                    prev.checked_add(1) == Some(index)
                        && self
                            .frame(prev)
                            .is_some_and(|f| tick.saturating_sub(f.tick) <= 64)
                });
            match &mut self.world {
                WorldSlot::D2(world) => {
                    WorldReplayer2d::from_recording(&self.recording).and_then(|replay| {
                        if sequential && let Ok(tick) = replay.restore_next_frame(index, world) {
                            Ok(tick)
                        } else {
                            replay.restore_frame(index, world)
                        }
                    })
                }
                WorldSlot::D3(world) => {
                    WorldReplayer3d::from_recording(&self.recording).and_then(|replay| {
                        if sequential && let Ok(tick) = replay.restore_next_frame(index, world) {
                            Ok(tick)
                        } else {
                            replay.restore_frame(index, world)
                        }
                    })
                }
            }
            .map_err(map_keyframe_err)?;
        }
        self.loaded_index = Some(index);
        Ok(tick)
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
