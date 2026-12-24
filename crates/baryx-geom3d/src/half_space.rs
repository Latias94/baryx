//! Infinite geometry excluded from finite bounds trees.
use crate::precision::{Vector64, wide};
use baryx_foundation::{
    error::PhysicsError,
    math::{Vec3, abs_f32, flush_subnormal_f32},
};
/// Solid points satisfy normal.dot(point) <= offset in local space.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct HalfSpace3d {
    /// Outward unit normal.
    pub normal: Vec3,
    /// Signed distance from the local origin along the unit normal.
    pub offset: f32,
}
impl HalfSpace3d {
    /// Normalizes the direction, keeping the signed distance in metres.
    pub fn try_new(normal: Vec3, offset: f32) -> Result<Self, PhysicsError> {
        if !normal.is_finite() || !offset.is_finite() {
            return Err(PhysicsError::NonFinite);
        }
        let plane = Self {
            normal: wide(normal).unit(),
            offset: flush_subnormal_f32(offset),
        };
        plane.validate()?;
        Ok(plane)
    }
    /// Revalidates public fields before use.
    pub fn validate(&self) -> Result<(), PhysicsError> {
        if !self.normal.is_finite() || !self.offset.is_finite() {
            return Err(PhysicsError::NonFinite);
        }
        if abs_f32(self.normal.length_squared() - 1.) > 1e-6 {
            return Err(PhysicsError::InvalidParameter);
        }
        Ok(())
    }
}
