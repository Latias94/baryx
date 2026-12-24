//! Typed error definitions for Baryx public APIs.

use core::fmt;
use verim::simd::SliceTooShort;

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
    /// A binary state frame is truncated, malformed, or contains an invalid tag.
    BinaryMalformed,
    /// A binary state frame failed its authenticated BLAKE3 checksum.
    BinaryChecksum,
    /// A binary state frame uses an unsupported schema or world kind.
    BinarySchema,
    /// A required binary capability or registered extension is unavailable.
    BinaryCapabilityMissing,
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
