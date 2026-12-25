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
        match inner.as_ref() {
            Shape3d::OffsetCenterOfMass(existing) => {
                let combined = (existing.offset + offset).flush_subnormal();
                if !combined.is_finite() {
                    return Err(PhysicsError::NonFinite);
                }
                return Ok(Self {
                    inner: existing.inner.clone(),
                    offset: combined,
                });
            }
            Shape3d::Scaled(scaled) => {
                if let Shape3d::OffsetCenterOfMass(existing) = scaled.shape() {
                    // `scaled.shape()` already carries the scaled offset `s * o2`, so flattening
                    // produces one `OffsetCOM(o1 + s * o2, Scaled(s, inner))` with a single
                    // parallel-axis shift from base COM and canonical BARYXWLD encoding.
                    let combined = (existing.offset + offset).flush_subnormal();
                    if !combined.is_finite() {
                        return Err(PhysicsError::NonFinite);
                    }
                    let stripped = crate::ScaledShape3d::from_baked(
                        existing.inner.as_ref().clone(),
                        scaled.scale(),
                    )?;
                    return Ok(Self {
                        inner: Arc::new(Shape3d::Scaled(Arc::new(stripped))),
                        offset: combined,
                    });
                }
            }
            _ => {}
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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{ScaledShape3d, Sphere3d};

    #[test]
    fn offset_com_flattens_through_scaled_and_cancels_parallel_axis() {
        let sphere = Shape3d::Sphere(Sphere3d::try_new(1.0).unwrap());
        let inner_com = Shape3d::OffsetCenterOfMass(Arc::new(
            OffsetCenterOfMassShape3d::try_new(Arc::new(sphere), Vec3::new(0.0, 2.0, 0.0)).unwrap(),
        ));
        let scaled = Shape3d::Scaled(Arc::new(
            ScaledShape3d::try_new(inner_com, Vec3::splat(2.0)).unwrap(),
        ));
        // Outer offset (0, -4, 0) exactly cancels scaled inner offset 2 * (0, 2, 0).
        let flattened =
            OffsetCenterOfMassShape3d::try_new(Arc::new(scaled), Vec3::new(0.0, -4.0, 0.0))
                .unwrap();
        assert_eq!(flattened.offset(), Vec3::ZERO);
        let mp = flattened.mass_properties(1.0);
        // Scaled sphere has radius R = 2.0, so I_xx = I_yy = I_zz = 0.4 * m * R^2.
        let expected_i = 0.4 * mp.mass * 4.0;
        assert!(mp.center.length() < 1e-6);
        assert!(
            (mp.inertia.xx - expected_i).abs() / expected_i < 1e-5,
            "got Ixx={} expected {expected_i}",
            mp.inertia.xx
        );
        assert!(
            (mp.inertia.zz - expected_i).abs() / expected_i < 1e-5,
            "got Izz={} expected {expected_i}",
            mp.inertia.zz
        );

        // Non-canceling offsets: o2 = (0, 1, 0), s = 2, o1 = (0, 1, 0) => single shift of +3.
        let sphere2 = Shape3d::Sphere(Sphere3d::try_new(1.0).unwrap());
        let inner2 = Shape3d::OffsetCenterOfMass(Arc::new(
            OffsetCenterOfMassShape3d::try_new(Arc::new(sphere2), Vec3::new(0.0, 1.0, 0.0))
                .unwrap(),
        ));
        let scaled2 = Shape3d::Scaled(Arc::new(
            ScaledShape3d::try_new(inner2, Vec3::splat(2.0)).unwrap(),
        ));
        let net3 = OffsetCenterOfMassShape3d::try_new(Arc::new(scaled2), Vec3::new(0.0, 1.0, 0.0))
            .unwrap();
        assert_eq!(net3.offset(), Vec3::new(0.0, 3.0, 0.0));
        let mp3 = net3.mass_properties(1.0);
        let expected_i3 = 0.4 * mp3.mass * 4.0 + mp3.mass * 9.0;
        assert!(
            (mp3.inertia.xx - expected_i3).abs() / expected_i3 < 1e-5,
            "got Ixx={} expected {expected_i3}",
            mp3.inertia.xx
        );
    }
}
