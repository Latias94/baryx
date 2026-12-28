use super::*;
use core::ops::Range;

pub(super) enum ParsedArchive<'a> {
    Borrowed(RecordingArchiveRef<'a>),
    Decoded(DecodedRecording),
}

impl<'a> ParsedArchive<'a> {
    pub(super) fn decode(bytes: &'a [u8], limits: RecordingLimits) -> Result<Self, PhysicsError> {
        if bytes.starts_with(STREAM_RECORDING_MAGIC) {
            return decode_recording_owned(bytes, limits).map(Self::Decoded);
        }
        match decode_recording(bytes, limits) {
            Ok(archive) => Ok(Self::Borrowed(archive)),
            Err(PhysicsError::BinaryCapabilityMissing) => {
                decode_recording_owned(bytes, limits).map(Self::Decoded)
            }
            Err(error) => Err(error),
        }
    }
}

/// Validated recording with ownership of its original bytes.
///
/// Uncompressed payloads borrow from the original bytes on access. Compressed and
/// streaming archives retain their decoded payloads alongside the original bytes.
#[derive(Clone, Debug)]
pub struct OwnedRecording {
    bytes: Vec<u8>,
    contents: Contents,
    limits: RecordingLimits,
}

#[derive(Clone, Debug)]
enum Contents {
    Indexed {
        header: RecordingHeader,
        label: Range<usize>,
        frames: Vec<IndexedFrame>,
    },
    Decoded(DecodedRecording),
}

#[derive(Clone, Debug)]
struct IndexedFrame {
    tick: u64,
    digest: [u8; 32],
    world_state: Option<Range<usize>>,
    note: Option<Range<usize>>,
    commands: Option<Range<usize>>,
    profile: Option<RecordingStepProfile>,
}

impl OwnedRecording {
    /// Takes ownership of an archive and validates it under the supplied resource ceilings.
    pub fn from_bytes(bytes: Vec<u8>, limits: RecordingLimits) -> Result<Self, PhysicsError> {
        let contents = match ParsedArchive::decode(&bytes, limits)? {
            ParsedArchive::Decoded(decoded) => Contents::Decoded(decoded),
            ParsedArchive::Borrowed(archive) => {
                let range = |payload: &[u8]| -> Result<Range<usize>, PhysicsError> {
                    if payload.is_empty() {
                        return Ok(0..0);
                    }
                    let start = (payload.as_ptr() as usize)
                        .checked_sub(bytes.as_ptr() as usize)
                        .ok_or(PhysicsError::BinaryMalformed)?;
                    let end = start
                        .checked_add(payload.len())
                        .filter(|end| *end <= bytes.len())
                        .ok_or(PhysicsError::BinaryMalformed)?;
                    Ok(start..end)
                };
                let mut frames = Vec::new();
                frames
                    .try_reserve_exact(archive.frames.len())
                    .map_err(|_| PhysicsError::CapacityExceeded)?;
                for frame in archive.frames {
                    frames.push(IndexedFrame {
                        tick: frame.tick,
                        digest: frame.digest,
                        world_state: frame.world_state.map(range).transpose()?,
                        note: frame.note.map(|note| range(note.as_bytes())).transpose()?,
                        commands: frame.commands.map(range).transpose()?,
                        profile: frame.profile,
                    });
                }
                Contents::Indexed {
                    header: archive.header,
                    label: range(archive.label.as_bytes())?,
                    frames,
                }
            }
        };
        Ok(Self {
            bytes,
            contents,
            limits,
        })
    }

    /// Returns the exact uploaded or recorded bytes.
    pub fn bytes(&self) -> &[u8] {
        &self.bytes
    }

    /// Validated recording metadata.
    pub fn header(&self) -> RecordingHeader {
        match &self.contents {
            Contents::Indexed { header, .. } => *header,
            Contents::Decoded(recording) => recording.header,
        }
    }

    /// Peer or session label.
    pub fn label(&self) -> &str {
        match &self.contents {
            Contents::Indexed { label, .. } => {
                core::str::from_utf8(&self.bytes[label.clone()]).unwrap_or_default()
            }
            Contents::Decoded(recording) => &recording.archive.label,
        }
    }

    /// Number of frames in the recording.
    pub fn frame_count(&self) -> usize {
        match &self.contents {
            Contents::Indexed { frames, .. } => frames.len(),
            Contents::Decoded(recording) => recording.archive.frames.len(),
        }
    }

    /// Borrows frame metadata and payloads by index.
    pub fn frame(&self, index: usize) -> Option<RecordingFrameRef<'_>> {
        match &self.contents {
            Contents::Indexed { frames, .. } => {
                let frame = frames.get(index)?;
                let bytes = |range: &Range<usize>| &self.bytes[range.clone()];
                Some(RecordingFrameRef {
                    tick: frame.tick,
                    digest: frame.digest,
                    world_state: frame.world_state.as_ref().map(bytes),
                    note: frame
                        .note
                        .as_ref()
                        .and_then(|range| core::str::from_utf8(bytes(range)).ok()),
                    commands: frame.commands.as_ref().map(bytes),
                    profile: frame.profile,
                })
            }
            Contents::Decoded(recording) => recording
                .archive
                .frames
                .get(index)
                .map(RecordingFrame::as_ref),
        }
    }

    /// Builds an archive view with borrowed payloads for comparison.
    pub fn archive_ref(&self) -> RecordingArchiveRef<'_> {
        RecordingArchiveRef {
            header: self.header(),
            label: self.label(),
            frames: (0..self.frame_count())
                .filter_map(|index| self.frame(index))
                .collect(),
        }
    }

    pub(super) fn limits(&self) -> RecordingLimits {
        self.limits
    }

    pub(super) fn find_tick(&self, tick: u64) -> Option<usize> {
        match &self.contents {
            Contents::Indexed { frames, .. } => {
                frames.binary_search_by_key(&tick, |frame| frame.tick).ok()
            }
            Contents::Decoded(recording) => recording.find_tick(tick),
        }
    }

    pub(super) fn nearest_keyframe_at_or_before(&self, index: usize) -> Option<usize> {
        match &self.contents {
            Contents::Indexed { frames, .. } => {
                if frames.is_empty() {
                    return None;
                }
                let limit = index.min(frames.len() - 1);
                frames[..=limit]
                    .iter()
                    .rposition(|frame| frame.world_state.is_some())
            }
            Contents::Decoded(recording) => recording.nearest_keyframe_at_or_before(index),
        }
    }
}
