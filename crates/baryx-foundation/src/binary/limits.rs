//! Defensive limits for untrusted binary world state.
use crate::error::PhysicsError;
/// Explicit bounds applied before any length-prefixed allocation or iteration.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BinaryLimits {
    /// Maximum body slots.
    pub max_bodies: usize,
    /// Maximum shape slots.
    pub max_shapes: usize,
    /// Maximum joint slots.
    pub max_joints: usize,
    /// Maximum mesh vertices.
    pub max_vertices: usize,
    /// Maximum mesh triangles.
    pub max_triangles: usize,
    /// Maximum sections.
    pub max_sections: usize,
    /// Maximum complete frame bytes.
    pub max_total_bytes: usize,
}
impl Default for BinaryLimits {
    fn default() -> Self {
        Self {
            max_bodies: 1 << 20,
            max_shapes: 1 << 20,
            max_joints: 1 << 20,
            max_vertices: 1 << 24,
            max_triangles: 1 << 24,
            max_sections: 256,
            max_total_bytes: 256 << 20,
        }
    }
}
impl BinaryLimits {
    /// Validates the limits themselves before parsing.
    pub fn validate(self) -> Result<Self, PhysicsError> {
        if self.max_sections == 0 || self.max_total_bytes < 57 {
            Err(PhysicsError::InvalidParameter)
        } else {
            Ok(self)
        }
    }
}
