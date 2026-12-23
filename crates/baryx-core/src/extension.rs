//! Zero-cost modular extension seams (`WorldExtension` & `UserConstraint`, ADR-0008).

use baryx_foundation::error::PhysicsError;
use baryx_foundation::id::BodyId;

/// Lifecycle contract allowing external gameplay modules (`character`, `vehicle`, `ragdoll`,
/// `one-way`, `areas`, or custom host physics) to participate automatically in Two-Tier CoW
/// rollback snapshots, floating-origin shifts, and canonical digests.
pub trait WorldExtension {
    /// Unique stable identifier for snapshot framing.
    fn extension_id(&self) -> u32;

    /// Captures Tier-1 POD extension state into a reusable byte buffer without heap churn.
    fn capture_tier1(&self, out: &mut alloc::vec::Vec<u8>);

    /// Restores Tier-1 POD extension state from a previously captured byte slice.
    fn restore_tier1(&mut self, bytes: &[u8]) -> Result<(), PhysicsError>;
}

/// Marker trait for custom solver constraints registered across `1..=K` bodies (ADR-0008).
pub trait UserConstraint {
    /// Returns the slice of bodies coupled by this constraint for graph coloring and islands.
    fn bodies(&self) -> &[BodyId];
}
