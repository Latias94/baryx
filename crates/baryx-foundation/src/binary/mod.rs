//! Deterministic, versioned little-endian framing for world state archives.
#![warn(missing_docs)]
mod frame;
mod limits;
mod reader;
pub mod recording;
mod writer;
pub use frame::{
    Frame, MAGIC, SCHEMA_MAJOR, SCHEMA_MINOR, append_section, decode_frame, encode_frame,
};
pub use limits::BinaryLimits;
pub use reader::BinaryReader;
pub use recording::{
    RECORDING_MAGIC, RECORDING_SCHEMA_MAJOR, RECORDING_SCHEMA_MINOR, RecordingArchive,
    RecordingArchiveRef, RecordingDivergence, RecordingFrame, RecordingFrameRef, RecordingHeader,
    RecordingLimits, decode_recording, encode_recording, find_first_divergence,
};
pub use writer::BinaryWriter;
/// World precision and dimension marker carried by a state frame.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
#[repr(u8)]
pub enum WorldKind {
    /// Two-dimensional single precision world.
    World2d = 0,
    /// Two-dimensional hybrid double precision world.
    World2dF64 = 1,
    /// Three-dimensional single precision world.
    World3d = 2,
    /// Three-dimensional hybrid double precision world.
    World3dF64 = 3,
}
impl WorldKind {
    /// Converts the wire marker to a checked enum.
    pub fn from_u8(value: u8) -> Result<Self, crate::error::PhysicsError> {
        match value {
            0 => Ok(Self::World2d),
            1 => Ok(Self::World2dF64),
            2 => Ok(Self::World3d),
            3 => Ok(Self::World3dF64),
            _ => Err(crate::error::PhysicsError::BinarySchema),
        }
    }
}
/// Optional features required by a frame payload.
pub mod capability {
    /// The frame contains articulation state.
    pub const ARTICULATION: u32 = 1 << 0;
    /// The frame contains registered world extensions.
    pub const EXTENSIONS: u32 = 1 << 1;
    /// The frame contains user-defined constraints.
    pub const CUSTOM_CONSTRAINTS: u32 = 1 << 2;
    /// The frame contains static streaming chunks.
    pub const STREAMING_CHUNKS: u32 = 1 << 3;
}
