//! Decorator shape that shifts a solid's center of mass without moving its collision geometry.
use crate::{MassProperties3d, Shape3d};
use alloc::sync::Arc;
use baryx_foundation::{
    error::PhysicsError,
    math::{SymMat3, Vec3},
};

/// Shifts the computed center of mass of an inner [`Shape3d`] by `offset` (applying the
/// parallel-axis theorem to the inertia tensor) without moving the collision geometry in body
/// space.
///
/// Ideal for lowering the center of gravity of roly-poly toys, race cars, or boats.
#[derive(Clone, Debug)]
pub struct OffsetCenterOfMassShape3d {
    inner: Arc<Shape3d>,
    offset: Vec3,
}

impl OffsetCenterOfMassShape3d {
    /// Constructs a validated center-of-mass decorator around `inner`.
    ///
    /// Nested [`Shape3d::OffsetCenterOfMass`] wrappers are flattened by summing their offsets.
    /// Rejects non-finite offsets and unbounded [`Shape3d::HalfSpace`] inner shapes.
    pub fn try_new(inner: Arc<Shape3d>, offset: Vec3) -> Result<Self, PhysicsError> {
        if !offset.is_finite() {
            return Err(PhysicsError::NonFinite);
        }
        inner.validate()?;
        if matches!(inner.baked(), Shape3d::HalfSpace(_)) {
            return Err(PhysicsError::InvalidParameter);
        }
        if let Shape3d::OffsetCenterOfMass(existing) = inner.as_ref() {
            let combined = (existing.offset + offset).flush_subnormal();
            if !combined.is_finite() {
                return Err(PhysicsError::NonFinite);
            }
            return Ok(Self {
                inner: existing.inner.clone(),
                offset: combined,
            });
        }
        Ok(Self {
            inner,
            offset: offset.flush_subnormal(),
        })
    }

    /// The underlying collision geometry (unchanged in body space).
    #[inline]
    pub fn inner(&self) -> &Arc<Shape3d> {
        &self.inner
    }

    /// The local-space center-of-mass offset added to the inner shape's center of mass.
    #[inline]
    pub fn offset(&self) -> Vec3 {
        self.offset
    }

    /// Revalidates the offset and inner shape.
    pub fn validate(&self) -> Result<(), PhysicsError> {
        if !self.offset.is_finite() {
            return Err(PhysicsError::NonFinite);
        }
        if matches!(self.inner.baked(), Shape3d::HalfSpace(_)) {
            return Err(PhysicsError::InvalidParameter);
        }
        self.inner.validate()
    }

    /// Computes mass properties with `center = inner.center + offset` and inertia shifted by
    /// the parallel-axis theorem `I' = I + m * (|offset|^2 * E - offset * offset^T)`.
    pub fn mass_properties(&self, density: f32) -> MassProperties3d {
        let base = self.inner.compute_mass_properties(density);
        if base.mass <= 0.0 || !base.mass.is_finite() {
            return MassProperties3d::default();
        }
        let m = f64::from(base.mass);
        let ox = f64::from(self.offset.x);
        let oy = f64::from(self.offset.y);
        let oz = f64::from(self.offset.z);
        let inertia = SymMat3 {
            xx: (f64::from(base.inertia.xx) + m * (oy * oy + oz * oz)) as f32,
            yy: (f64::from(base.inertia.yy) + m * (ox * ox + oz * oz)) as f32,
            zz: (f64::from(base.inertia.zz) + m * (ox * ox + oy * oy)) as f32,
            xy: (f64::from(base.inertia.xy) - m * ox * oy) as f32,
            xz: (f64::from(base.inertia.xz) - m * ox * oz) as f32,
            yz: (f64::from(base.inertia.yz) - m * oy * oz) as f32,
        };
        let center = (base.center + self.offset).flush_subnormal();
        MassProperties3d::new(base.mass, center, inertia)
    }
}
