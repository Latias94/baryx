//! Stateless 2D collision geometry, ghost-free `ChainSegment`s, and `StaticScene2d` (ADR-0003, ADR-0006).

#![no_std]
#![forbid(unsafe_code)]

extern crate alloc;

use baryx_foundation::error::PhysicsError;
use baryx_foundation::math::Vec2;

/// Absolute minimum thickness (`2 * linear_slop`, 0.005 m) used for thin-shape validation (ADR-0006).
pub const MIN_SHAPE_THICKNESS_2D: f32 = 0.005;

/// Validated 2D box half-extents checked by absolute thickness rather than aspect ratio.
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct Box2d {
    /// Half-extents along local `+X` and `+Y`.
    pub half_extents: Vec2,
}

impl Box2d {
    /// Constructs a validated 2D box, accepting high-aspect thin walls (`>= 250:1`) as long as
    /// both dimensions meet [`MIN_SHAPE_THICKNESS_2D`].
    pub fn try_new(half_extents: Vec2) -> Result<Self, PhysicsError> {
        if !half_extents.is_finite() {
            return Err(PhysicsError::NonFinite);
        }
        let min_half = MIN_SHAPE_THICKNESS_2D * 0.5;
        if half_extents.x < min_half || half_extents.y < min_half {
            return Err(PhysicsError::DegenerateShape);
        }
        Ok(Self { half_extents })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn accepts_thin_wall_and_rejects_sub_slop_box() {
        // 30m x 0.01m (3000:1) thin wall must be accepted (maul2d#382 regression guard).
        assert!(Box2d::try_new(Vec2::new(15.0, 0.005)).is_ok());
        assert_eq!(
            Box2d::try_new(Vec2::new(1.0, 0.001)),
            Err(PhysicsError::DegenerateShape)
        );
        assert_eq!(
            Box2d::try_new(Vec2::new(f32::NAN, 1.0)),
            Err(PhysicsError::NonFinite)
        );
    }
}
