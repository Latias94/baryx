//! Stateless 3D collision geometry, Zero-EPA SIMD SAT bounds, and `StaticScene3d` (ADR-0003, ADR-0006).

#![no_std]
#![forbid(unsafe_code)]

extern crate alloc;

use baryx_foundation::error::PhysicsError;
use baryx_foundation::math::Vec3;

/// Maximum vertex count for fast 8-bit Zero-EPA SIMD SAT hulls (`V/F/E <= 128`, ADR-0006).
pub const MAX_FAST_HULL_VERTICES: usize = 128;

/// Maximum face count for fast 8-bit Zero-EPA SIMD SAT hulls (`V/F/E <= 128`, ADR-0006).
pub const MAX_FAST_HULL_FACES: usize = 128;

/// Maximum edge count for fast 8-bit Zero-EPA SIMD SAT hulls (`V/F/E <= 128`, ADR-0006).
pub const MAX_FAST_HULL_EDGES: usize = 128;

/// Absolute minimum thickness (`2 * linear_slop`, 0.005 m) used for thin-shape validation (ADR-0006).
pub const MIN_SHAPE_THICKNESS_3D: f32 = 0.005;

/// Dispatch tier for convex polyhedra based on Euler triple limits `(V, F, E) <= 128`.
#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub enum HullDispatchTier {
    /// Eligible for Zero-EPA SIMD SAT with 7-bit mantissa support tags and 8-bit edge indices.
    FastSimdSat,
    /// Exceeds any of `(V, F, E) <= 128`; routes to Shrunken-Core GJK + bounded EPA.
    LargeGjkEpa,
}

/// Classifies a convex hull's dispatch tier using all three Euler caps (`V`, `F`, `E`).
#[inline(always)]
pub const fn classify_hull_tier(vertices: usize, faces: usize, edges: usize) -> HullDispatchTier {
    if vertices <= MAX_FAST_HULL_VERTICES
        && faces <= MAX_FAST_HULL_FACES
        && edges <= MAX_FAST_HULL_EDGES
    {
        HullDispatchTier::FastSimdSat
    } else {
        HullDispatchTier::LargeGjkEpa
    }
}

/// Validated 3D box half-extents checked by absolute thickness rather than aspect ratio.
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct Box3d {
    /// Half-extents along local `+X`, `+Y`, and `+Z`.
    pub half_extents: Vec3,
}

impl Box3d {
    /// Constructs a validated 3D box checking finite coordinates and [`MIN_SHAPE_THICKNESS_3D`].
    pub fn try_new(half_extents: Vec3) -> Result<Self, PhysicsError> {
        if !half_extents.is_finite() {
            return Err(PhysicsError::NonFinite);
        }
        let min_half = MIN_SHAPE_THICKNESS_3D * 0.5;
        if half_extents.x < min_half || half_extents.y < min_half || half_extents.z < min_half {
            return Err(PhysicsError::DegenerateShape);
        }
        Ok(Self { half_extents })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn hull_tier_enforces_edge_cap_before_vertex_cap() {
        // 64-vertex triangulated hull has 186 edges -> must NOT enter 8-bit SIMD SAT!
        assert_eq!(
            classify_hull_tier(64, 124, 186),
            HullDispatchTier::LargeGjkEpa
        );
        assert_eq!(
            classify_hull_tier(32, 60, 89),
            HullDispatchTier::FastSimdSat
        );
    }

    #[test]
    fn box3d_accepts_thin_plate_and_rejects_degenerate() {
        assert!(Box3d::try_new(Vec3::new(15.0, 0.005, 5.0)).is_ok());
        assert_eq!(
            Box3d::try_new(Vec3::new(1.0, 0.001, 1.0)),
            Err(PhysicsError::DegenerateShape)
        );
    }
}
