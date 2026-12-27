//! Typed error definitions for Baryx public APIs.

use core::fmt;
use verim::simd::SliceTooShort;

/// Resource constrained by a binary decode budget.
#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub enum BinaryLimitKind {
    /// The max_total_bytes ceiling.
    TotalBytes,
    /// The max_sections ceiling.
    Sections,
    /// The max_bodies ceiling.
    Bodies,
    /// The max_shapes ceiling.
    Shapes,
    /// The max_joints ceiling.
    Joints,
    /// The max_vertices ceiling.
    Vertices,
    /// The max_triangles ceiling.
    Triangles,
    /// The max_frames ceiling.
    Frames,
    /// The max_commands ceiling.
    Commands,
    /// The max_command_bytes ceiling.
    CommandBytes,
    /// The max_removed ceiling.
    RemovedBodies,
    /// The max_extensions ceiling.
    Extensions,
}
impl BinaryLimitKind {
    /// The name of the corresponding limit in diagnostic messages.
    pub const fn field_name(self) -> &'static str {
        match self {
            Self::TotalBytes => "max_total_bytes",
            Self::Sections => "max_sections",
            Self::Bodies => "max_bodies",
            Self::Shapes => "max_shapes",
            Self::Joints => "max_joints",
            Self::Vertices => "max_vertices",
            Self::Triangles => "max_triangles",
            Self::Frames => "max_frames",
            Self::Commands => "max_commands",
            Self::CommandBytes => "max_command_bytes",
            Self::RemovedBodies => "max_removed",
            Self::Extensions => "max_extensions",
        }
    }
}

/// Typed errors returned by Baryx validation, mutation, and deterministic digest APIs.
#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub enum PhysicsError {
    /// A floating-point input contained `NaN` or infinity.
    NonFinite,
    /// A generational handle is stale, null, or out of bounds.
    InvalidHandle,
    /// A finite parameter is outside its allowed range.
    InvalidParameter,
    /// A shape failed absolute-thickness or geometric validity checks.
    DegenerateShape,
    /// A concave shape (e.g. `TriMesh` or `HeightField`) was attached to a dynamic body.
    ConcaveDynamicBody,
    /// A configured hard capacity ceiling was reached.
    CapacityExceeded,
    /// Two entities supplied identical caller-defined canonical digest order keys.
    DuplicateOrderKey,
    /// An input exceeds a defensive decoding budget.
    BinaryLimitExceeded {
        /// Resource that exceeded its limit.
        kind: BinaryLimitKind,
        /// Effective maximum accepted by the decoder.
        limit: usize,
        /// Amount requested by the input.
        requested: usize,
    },
    /// A binary state frame is truncated, malformed, or contains an invalid tag.
    BinaryMalformed,
    /// A binary state frame failed its authenticated BLAKE3 checksum.
    BinaryChecksum,
    /// A binary state frame uses an unsupported schema or world kind.
    BinarySchema,
    /// A required binary capability or registered extension is unavailable.
    BinaryCapabilityMissing,
}

impl PhysicsError {
    /// Stable numeric FFI category for event ordering and deterministic state digests.
    pub const fn category_code(&self) -> u32 {
        match self {
            Self::NonFinite => 0,
            Self::InvalidHandle => 1,
            Self::InvalidParameter => 2,
            Self::DegenerateShape => 3,
            Self::ConcaveDynamicBody => 4,
            Self::CapacityExceeded => 5,
            Self::DuplicateOrderKey => 6,
            Self::BinaryMalformed => 7,
            Self::BinaryChecksum => 8,
            Self::BinarySchema => 9,
            Self::BinaryCapabilityMissing => 10,
            Self::BinaryLimitExceeded { .. } => 11,
        }
    }
}

impl fmt::Display for PhysicsError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::NonFinite => f.write_str("non-finite floating-point input"),
            Self::InvalidHandle => f.write_str("invalid or stale physics handle"),
            Self::InvalidParameter => f.write_str("invalid physics parameter"),
            Self::DegenerateShape => f.write_str("degenerate shape geometry"),
            Self::ConcaveDynamicBody => {
                f.write_str("concave shape cannot be attached to a dynamic body")
            }
            Self::CapacityExceeded => f.write_str("configured world capacity exceeded"),
            Self::DuplicateOrderKey => {
                f.write_str("duplicate entity order key in canonical digest")
            }
            Self::BinaryLimitExceeded {
                kind,
                limit,
                requested,
            } => write!(
                f,
                "binary decode limit exceeded ({}: requested {} > limit {}); pass a larger limit via *_with_limits(...) or use *_unchecked(...) for trusted inputs",
                kind.field_name(),
                requested,
                limit
            ),
            Self::BinaryMalformed => f.write_str("malformed binary world state"),
            Self::BinaryChecksum => f.write_str("binary world state checksum mismatch"),
            Self::BinarySchema => f.write_str("unsupported binary world state schema"),
            Self::BinaryCapabilityMissing => {
                f.write_str("required binary world state capability is unavailable")
            }
        }
    }
}

impl core::error::Error for PhysicsError {}

impl From<SliceTooShort> for PhysicsError {
    fn from(_: SliceTooShort) -> Self {
        Self::CapacityExceeded
    }
}
