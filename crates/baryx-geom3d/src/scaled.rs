//! Immutable local diagonal scaling. Baryx owns reflection and winding reversal.
use crate::precision::{narrow, sqrt};
use crate::{
    Box3d, Capsule3d, Cylinder3d, HalfSpace3d, HeightField3d, Manifold3d, MassProperties3d,
    Shape3d, ShapeCastHit3d, ShapeRayHit3d, Sphere3d, TriMesh3d, cast_shape_3d,
    cast_shape_heightfield_3d, collide_shape_3d, collide_shape_heightfield_3d,
    raycast_heightfield_3d, raycast_shape_3d,
};
use alloc::{sync::Arc, vec::Vec};
use baryx_foundation::{
    bvh::Ray3d,
    error::PhysicsError::{self, *},
    math::{Aabb3, DVec3, Mat3, Quat, Transform3, Vec3, max_f32},
    simd::SimdMode,
};
/// Tests whether a signed parent scale stays diagonal in the rotated child frame.
/// Like Jolt, this tests shear only (absolute tolerance 1e-6), not minimum size.
pub fn can_scale_be_rotated(rotation: Quat, scale: Vec3) -> bool {
    if !scale.is_finite()
        || !crate::valid_tf(Transform3 {
            p: Vec3::ZERO,
            q: rotation,
        })
    {
        return false;
    }
    // The off-diagonal terms of R^T S R are unchanged by subtracting a
    // multiple of I. Remove the uniform part before doing any products.
    let r = Mat3::from_quat(rotation);
    let dx = f64::from(scale.x) - f64::from(scale.z);
    let dy = f64::from(scale.y) - f64::from(scale.z);
    let orthogonal = |a: Vec3, b: Vec3| {
        let xy = dx * f64::from(a.x) * f64::from(b.x) + dy * f64::from(a.y) * f64::from(b.y);
        xy.abs() < 1e-6
    };
    orthogonal(r.x_axis, r.y_axis)
        && orthogonal(r.x_axis, r.z_axis)
        && orthogonal(r.y_axis, r.z_axis)
}

/// Repairs a compound parent scale for one child rotation. Clamp magnitudes to
/// Jolt's 1e-6 minimum, then try uniform magnitudes before using X's sign for
/// every axis. Non-finite scales yield identity. Shape-specific limits still apply.
pub fn make_scale_valid(rotation: Quat, scale: Vec3) -> Vec3 {
    if !scale.is_finite() {
        return Vec3::ONE;
    }
    let sign = Vec3::new(scale.x.signum(), scale.y.signum(), scale.z.signum());
    let mag = scale.abs().max(Vec3::splat(1e-6));
    let clamped = Vec3::new(sign.x * mag.x, sign.y * mag.y, sign.z * mag.z);
    if can_scale_be_rotated(rotation, clamped) {
        return clamped;
    }
    let uniform = sign * uniform_radius_scale(mag);
    if can_scale_be_rotated(rotation, uniform) {
        uniform
    } else {
        Vec3::splat(uniform.x)
    }
}

fn check(s: Vec3) -> Result<(), PhysicsError> {
    let v = s.abs();
    if !v.is_finite() {
        Err(NonFinite)
    } else if v.x < 1e-4 || v.y < 1e-4 || v.z < 1e-4 {
        Err(InvalidParameter)
    } else {
        Ok(())
    }
}
fn odd(s: Vec3) -> bool {
    (s.x < 0.) ^ (s.y < 0.) ^ (s.z < 0.)
}
/// Matches Jolt's `cScaleToleranceSq = 1e-8` relative axis agreement.
fn near_equal_scale(a: f32, b: f32) -> bool {
    let d = f64::from(a) - f64::from(b);
    let m = f64::from(max_f32(a, b));
    d * d <= 1.0e-8 * m * m
}
fn uniform(s: Vec3) -> bool {
    let a = s.abs();
    near_equal_scale(a.x, a.y) && near_equal_scale(a.y, a.z) && near_equal_scale(a.x, a.z)
}
fn uniform_xz(s: Vec3) -> bool {
    let a = s.abs();
    near_equal_scale(a.x, a.z)
}
fn valid_frustum_scale(scale: Vec3, radius: f32) -> bool {
    let s = scale.abs();
    uniform_xz(scale) && (radius == 0.0 || (s.x == s.y && s.y == s.z))
}
fn uniform_radius_scale(s: Vec3) -> f32 {
    if s.x == s.y && s.y == s.z {
        s.x
    } else {
        ((f64::from(s.x) + f64::from(s.y) + f64::from(s.z)) / 3.) as f32
    }
}
fn xz_radius_scale(s: Vec3) -> f32 {
    if s.x == s.z {
        s.x
    } else {
        ((f64::from(s.x) + f64::from(s.z)) * 0.5) as f32
    }
}
/// Bakes an exact transformed solid or surface once. Face construction from scaled
/// vertices implements the normalized inverse-transpose normal transform. Spheres,
/// capsules and rounded hulls require uniform absolute scale (within `1e-8` squared
/// relative tolerance). Rounded frusta require exactly equal magnitudes.
/// Sharp cylinders and frusta require matching X and Z magnitudes. Nested scaled
/// shapes and half-spaces compose cleanly. No ellipsoid approximation is used.
#[derive(Clone, Debug)]
pub struct ScaledShape3d {
    shape: Shape3d,
    scale: Vec3,
}
impl ScaledShape3d {
    /// Validates dimensions and rebuilds all affected topology and mass data.
    pub fn try_new(shape: Shape3d, scale: Vec3) -> Result<Self, PhysicsError> {
        check(scale)?;
        shape.validate()?;
        if let Shape3d::Scaled(inner) = shape {
            let combined = Vec3::new(
                inner.scale.x * scale.x,
                inner.scale.y * scale.y,
                inner.scale.z * scale.z,
            )
            .flush_subnormal();
            check(combined)?;
            let baked = Self::try_new(inner.shape.clone(), scale)?;
            return Self::from_baked(baked.shape, combined);
        }
        let s = scale.abs();
        let mul =
            |p: Vec3| Vec3::new(p.x * scale.x, p.y * scale.y, p.z * scale.z).flush_subnormal();
        let shape = match shape {
            Shape3d::HalfSpace(h) => {
                // x' = S x => n · (S^-1 x') <= offset => (S^-1 n) · x' <= offset.
                let inv_t = DVec3::new(
                    h.normal.x as f64 / scale.x as f64,
                    h.normal.y as f64 / scale.y as f64,
                    h.normal.z as f64 / scale.z as f64,
                );
                let len = sqrt(inv_t.length_squared());
                if !len.is_finite() || len <= 0.0 {
                    return Err(DegenerateShape);
                }
                let offset = (h.offset as f64 / len) as f32;
                let normal = narrow(inv_t * (1.0 / len));
                Shape3d::HalfSpace(HalfSpace3d::try_new(normal, offset)?)
            }
            Shape3d::TaperedCapsule(c) if uniform(scale) => {
                let rs = uniform_radius_scale(s);
                Shape3d::TaperedCapsule(crate::TaperedCapsule3d::try_new(
                    mul(c.a),
                    mul(c.b),
                    c.radius_a * rs,
                    c.radius_b * rs,
                )?)
            }
            Shape3d::Sphere(c) if uniform(scale) => {
                let rs = uniform_radius_scale(s);
                Shape3d::Sphere(Sphere3d::try_new_at(mul(c.center), c.radius * rs)?)
            }
            Shape3d::Box(b) => Shape3d::Box(Box3d::try_new(mul(b.half_extents).abs())?),
            Shape3d::Capsule(c) if uniform(scale) => {
                let rs = uniform_radius_scale(s);
                Shape3d::Capsule(Capsule3d::try_from_segment(
                    mul(c.a),
                    mul(c.b),
                    c.radius * rs,
                )?)
            }
            Shape3d::Cylinder(c) if uniform_xz(scale) => {
                let r_xz = xz_radius_scale(s);
                Shape3d::Cylinder(Cylinder3d::try_new(c.half_height * s.y, c.radius * r_xz)?)
            }
            Shape3d::TaperedCylinder(c) if valid_frustum_scale(scale, c.convex_radius) => {
                let r_xz = xz_radius_scale(s);
                let (top_r, bot_r) = if scale.y < 0.0 {
                    (c.bottom_radius * r_xz, c.top_radius * r_xz)
                } else {
                    (c.top_radius * r_xz, c.bottom_radius * r_xz)
                };
                Shape3d::TaperedCylinder(crate::TaperedCylinder3d::try_new(
                    c.half_height * s.y,
                    top_r,
                    bot_r,
                    c.convex_radius * s.y,
                )?)
            }
            Shape3d::OffsetCenterOfMass(o) => {
                let inner_baked = Self::try_new(o.inner().as_ref().clone(), scale)?;
                Shape3d::OffsetCenterOfMass(Arc::new(crate::OffsetCenterOfMassShape3d::try_new(
                    Arc::new(inner_baked.shape),
                    mul(o.offset()),
                )?))
            }
            Shape3d::Empty(e) => {
                Shape3d::Empty(crate::EmptyShape3d::try_new(mul(e.center_of_mass))?)
            }
            Shape3d::ConvexHull(h) if h.radius() == 0. || uniform(scale) => {
                let rs = uniform_radius_scale(s);
                let v: Vec<_> = h.vertices().iter().copied().map(mul).collect();
                Shape3d::ConvexHull(Arc::new(h.scaled(v, h.radius() * rs, odd(scale))?))
            }
            Shape3d::HeightField(h) => Shape3d::HeightField(Arc::new(h.scaled(scale)?)),
            Shape3d::Voxels(v) => Shape3d::Voxels(Arc::new(v.scaled(scale)?)),
            Shape3d::TriMesh(m) => {
                let v: Vec<_> = m.vertices().iter().copied().map(mul).collect();
                let mut ids = m.indices().to_vec();
                let mut ghosts: Vec<_> = m.ghosts.iter().map(|t| t.map(mul)).collect();
                if odd(scale) {
                    for t in &mut ids {
                        t.swap(1, 2)
                    }
                    for g in &mut ghosts {
                        g.swap(1, 2)
                    }
                }
                let mut baked = TriMesh3d::try_new_with_ghost_halo(v, ids, ghosts)?;
                if baked.indices().len() != m.indices().len() {
                    return Err(DegenerateShape);
                }
                baked.copy_face_metadata(&m);
                baked = baked.with_back_face_mode(m.back_face_mode());
                Shape3d::TriMesh(Arc::new(baked))
            }
            _ => return Err(InvalidParameter),
        };
        Self::finish_baked(shape, scale)
    }
    /// Constructs a scaled shape directly from already-baked local geometry and
    /// signed scale without unscaling and re-cooking.
    pub fn from_baked(shape: Shape3d, scale: Vec3) -> Result<Self, PhysicsError> {
        check(scale)?;
        shape.validate()?;
        match &shape {
            Shape3d::Sphere(_) | Shape3d::Capsule(_) | Shape3d::TaperedCapsule(_)
                if uniform(scale) => {}
            Shape3d::HalfSpace(_)
            | Shape3d::Empty(_)
            | Shape3d::Box(_)
            | Shape3d::HeightField(_)
            | Shape3d::Voxels(_)
            | Shape3d::TriMesh(_) => {}
            Shape3d::Cylinder(_) if uniform_xz(scale) => {}
            Shape3d::TaperedCylinder(c) if valid_frustum_scale(scale, c.convex_radius) => {}
            Shape3d::OffsetCenterOfMass(o) => {
                // Validate that the inner shape accepts this scale.
                let _ = Self::from_baked(o.inner().as_ref().clone(), scale)?;
            }
            Shape3d::ConvexHull(h) if h.radius() == 0. || uniform(scale) => {}
            _ => return Err(InvalidParameter),
        }
        Self::finish_baked(shape, scale)
    }
    fn finish_baked(shape: Shape3d, scale: Vec3) -> Result<Self, PhysicsError> {
        if matches!(shape.baked(), Shape3d::HalfSpace(_) | Shape3d::Empty(_)) {
            shape.validate()?;
            return Ok(Self { shape, scale });
        }
        let b = shape.compute_aabb(Transform3::default());
        if !b.min.is_finite() || !b.max.is_finite() || !(b.max - b.min).length_squared().is_finite()
        {
            return Err(NonFinite);
        }
        // Solid mass and both tensors must be representable at unit density.
        if !shape.is_concave() {
            let m = shape.compute_mass_properties(1.);
            for t in [m.inertia, m.inv_inertia] {
                if !m.center.is_finite()
                    || ![m.mass, m.inv_mass, t.xx, t.yy, t.zz]
                        .iter()
                        .all(|&v| v.is_finite() && v > 0.)
                    || ![t.xy, t.xz, t.yz].iter().all(|v| v.is_finite())
                {
                    return Err(NonFinite);
                }
            }
        }
        Ok(Self { shape, scale })
    }
    /// Signed scale in the asset frame.
    pub fn scale(&self) -> Vec3 {
        self.scale
    }
    /// Whether the transform reverses handedness.
    pub fn is_mirrored(&self) -> bool {
        odd(self.scale)
    }
    /// Whether all axis magnitudes agree within the relative scale tolerance.
    pub fn is_uniform(&self) -> bool {
        uniform(self.scale)
    }
    /// Geometry ready for any narrowphase operation, including moving casts.
    pub fn shape(&self) -> &Shape3d {
        &self.shape
    }
    /// Locally modifies height samples on a scaled [`HeightField3d`] in place (copy-on-write on
    /// shared `Arc` handles), returning the scaled local-space dirty AABB.
    pub fn try_modify_heightfield_samples(
        &mut self,
        start_row: u32,
        start_col: u32,
        rows: u32,
        cols: u32,
        heights: &[f32],
    ) -> Result<Aabb3, PhysicsError> {
        let Shape3d::HeightField(hf_arc) = &mut self.shape else {
            return Err(InvalidParameter);
        };
        Arc::make_mut(hf_arc).try_modify_samples(start_row, start_col, rows, cols, heights)
    }
    /// Locally modifies voxel occupancy on a scaled [`crate::VoxelGrid3d`] in place (copy-on-write
    /// on shared `Arc` handles), returning the scaled local-space dirty AABB.
    pub fn try_modify_voxel_cells(
        &mut self,
        edits: &[([u32; 3], bool)],
    ) -> Result<Aabb3, PhysicsError> {
        let Shape3d::Voxels(vg_arc) = &mut self.shape else {
            return Err(InvalidParameter);
        };
        Arc::make_mut(vg_arc).try_modify_cells(edits)
    }
    /// World bounds of the baked asset.
    pub fn world_aabb(&self, tf: Transform3) -> Aabb3 {
        self.shape.compute_aabb(tf)
    }
    /// Uniform-density properties in the scaled local frame.
    pub fn try_mass_properties(&self, density: f32) -> Result<MassProperties3d, PhysicsError> {
        self.shape.try_mass_properties(density)
    }
    /// Returns zero when the scaled solid cannot be represented.
    pub fn mass_properties(&self, density: f32) -> MassProperties3d {
        self.shape.compute_mass_properties(density)
    }
    /// Cast a convex query against this instance.
    pub fn cast(
        &self,
        a: &Shape3d,
        ta: Transform3,
        d: Vec3,
        tb: Transform3,
        end: f32,
        mode: SimdMode,
    ) -> Option<ShapeCastHit3d> {
        cast_against_scaled_3d(a, ta, d, self, tb, end, mode)
    }
    /// Predictive contact from the query towards this instance.
    pub fn collide(
        &self,
        a: &Shape3d,
        ta: Transform3,
        tb: Transform3,
        margin: f32,
        mode: SimdMode,
    ) -> Manifold3d {
        collide_scaled_3d(a, ta, self, tb, margin, mode)
    }
    /// Raycast in original world parameter units.
    pub fn raycast(&self, tf: Transform3, ray: Ray3d, mode: SimdMode) -> Option<ShapeRayHit3d> {
        raycast_shape_3d(self.shape(), tf, ray, mode)
    }
}
/// Predictive contacts against a scaled target.
pub fn collide_scaled_3d(
    a: &Shape3d,
    ta: Transform3,
    b: &ScaledShape3d,
    tb: Transform3,
    margin: f32,
    mode: SimdMode,
) -> Manifold3d {
    collide_shape_3d(a, ta, b.shape(), tb, margin, mode)
}
/// Linear sweep against a scaled target.
pub fn cast_against_scaled_3d(
    a: &Shape3d,
    ta: Transform3,
    d: Vec3,
    b: &ScaledShape3d,
    tb: Transform3,
    end: f32,
    mode: SimdMode,
) -> Option<ShapeCastHit3d> {
    cast_shape_3d(a, ta, d, b.shape(), tb, end, mode)
}
/// Instance with signed grid spacing, rebaked adjacency and unchanged cell IDs.
#[derive(Clone, Debug)]
pub struct ScaledHeightField3d {
    grid: Arc<HeightField3d>,
    scale: Vec3,
}
impl ScaledHeightField3d {
    /// Bakes a possibly mirrored terrain instance.
    pub fn try_new(grid: Arc<HeightField3d>, scale: Vec3) -> Result<Self, PhysicsError> {
        check(scale)?;
        Ok(Self {
            grid: Arc::new(grid.scaled(scale)?),
            scale,
        })
    }
    /// Instance scale.
    pub fn scale(&self) -> Vec3 {
        self.scale
    }
    /// True for an odd number of reflections.
    pub fn is_mirrored(&self) -> bool {
        odd(self.scale)
    }
    /// True for equal absolute axis scales.
    pub fn is_uniform(&self) -> bool {
        uniform(self.scale)
    }
    /// Transformed terrain in instance-local space.
    pub fn grid(&self) -> &HeightField3d {
        &self.grid
    }
    /// Conservative world bounds.
    pub fn world_aabb(&self, tf: Transform3) -> Aabb3 {
        self.grid.world_aabb(tf)
    }
    /// Terrain has no solid mass.
    pub fn mass_properties(&self, _density: f32) -> MassProperties3d {
        MassProperties3d::default()
    }
    /// Intersect the transformed terrain.
    pub fn raycast(&self, tf: Transform3, ray: Ray3d) -> Option<ShapeRayHit3d> {
        raycast_heightfield_3d(&self.grid, tf, ray, ray.max_t)
    }
    /// Sweep a convex shape against the transformed terrain.
    pub fn cast(
        &self,
        a: &Shape3d,
        ta: Transform3,
        d: Vec3,
        tb: Transform3,
        end: f32,
        mode: SimdMode,
    ) -> Option<ShapeCastHit3d> {
        cast_shape_heightfield_3d(a, ta, d, &self.grid, tb, end, mode)
    }
    /// Gather transformed terrain contacts.
    pub fn collide(
        &self,
        a: &Shape3d,
        ta: Transform3,
        tb: Transform3,
        margin: f32,
        mode: SimdMode,
        out: &mut Vec<(u32, Manifold3d)>,
    ) {
        collide_shape_heightfield_3d(a, ta, &self.grid, tb, margin, mode, out)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn signed_compound_scale_in_child_frame() {
        let yaw = Quat::from_axis_angle(Vec3::Y, core::f32::consts::FRAC_PI_4);
        let swap = Quat::from_axis_angle(Vec3::Y, core::f32::consts::FRAC_PI_2);
        let s = Vec3::new(-2., 3., 4.);
        assert!(can_scale_be_rotated(Quat::IDENTITY, s));
        assert!(can_scale_be_rotated(swap, s));
        assert!(!can_scale_be_rotated(yaw, s));
        assert_eq!(make_scale_valid(yaw, s), Vec3::splat(-3.));
        let mirror = Vec3::new(2., -3., 4.);
        assert_eq!(make_scale_valid(yaw, mirror), Vec3::new(3., -3., 3.));
        assert_eq!(make_scale_valid(yaw, Vec3::ZERO), Vec3::splat(1e-6));
        assert!(!can_scale_be_rotated(yaw, Vec3::splat(f32::INFINITY)));
        assert_eq!(make_scale_valid(yaw, Vec3::splat(f32::NAN)), Vec3::ONE);
        assert!(can_scale_be_rotated(yaw, Vec3::new(1., 2., 1.000001)));
        assert!(!can_scale_be_rotated(yaw, Vec3::new(1., 2., 1.000004)));
        for scale in [s, mirror, Vec3::new(1., 4., 1.), Vec3::splat(f32::MAX)] {
            let fixed = make_scale_valid(yaw, scale);
            assert!(can_scale_be_rotated(yaw, fixed));
            assert_eq!(make_scale_valid(yaw, fixed), fixed);
        }
    }

    #[test]
    fn uniformity_survives_extreme_and_composed_scales() {
        let sphere = Shape3d::Sphere(Sphere3d::try_new(0.5).unwrap());
        let baked = |s| ScaledShape3d::from_baked(sphere.clone(), s);
        assert!(baked(Vec3::splat(2e19)).is_ok());
        assert!(baked(Vec3::new(2e19, 1., 2e19)).is_err());
        let s = Vec3::new(1.000075, 1., 1.);
        let inner = ScaledShape3d::try_new(sphere, s).unwrap();
        assert!(ScaledShape3d::try_new(Shape3d::Scaled(Arc::new(inner)), s).is_err());
        for r in [0., 0.125] {
            let c = Shape3d::TaperedCylinder(
                crate::TaperedCylinder3d::try_new(1., 0.5, 0.8, r).unwrap(),
            );
            for scale in [Vec3::new(1., 2., 1.), Vec3::new(1., 1.00001, 1.)] {
                assert_eq!(ScaledShape3d::from_baked(c.clone(), scale).is_ok(), r == 0.);
            }
        }
    }
}
