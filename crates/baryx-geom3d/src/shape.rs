//! Validated shape descriptors, world bounds and center-of-mass inertia tensors.
use crate::{
    ConvexHull3d, TriMesh3d,
    precision::{outward, rotate, wide},
    valid_tf,
};
use alloc::sync::Arc;
use baryx_foundation::error::PhysicsError;
use baryx_foundation::math::Vec3;
use baryx_foundation::math::{Aabb3, SymMat3, Transform3, max_f32, sqrt_f32};
use core::f32::consts::PI;

/// Maximum vertex count for fast 8-bit Zero-EPA SIMD SAT hulls (`V/F/E <= 128`, ADR-0006).
pub const MAX_FAST_HULL_VERTICES: usize = 128;

/// Maximum face count for fast 8-bit Zero-EPA SIMD SAT hulls (`V/F/E <= 128`, ADR-0006).
pub const MAX_FAST_HULL_FACES: usize = 128;

/// Maximum edge count for fast 8-bit Zero-EPA SIMD SAT hulls (`V/F/E <= 128`, ADR-0006).
pub const MAX_FAST_HULL_EDGES: usize = 128;

/// Absolute minimum shape thickness (`0.005 m`) used for thin-shape validation (ADR-0006, ADR-0011).
pub const MIN_SHAPE_THICKNESS_3D: f32 = 0.005;

/// Controls how one-sided triangle surfaces handle contacts, sweeps, and raycasts from behind.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq, Hash)]
pub enum BackFaceMode {
    /// Ignore reverse-side hits and keep straddling bodies pushing outward from the front side.
    IgnoreBackFaces,
    /// Treat triangle surfaces as two-sided, flipping normals on reverse-side hits.
    #[default]
    CollideWithBackFaces,
}

/// Options controlling 3D raycast back-face culling and solid-interior behavior.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
pub struct RayCastOptions3d {
    /// Whether reverse-side triangle hits are ignored or reported.
    pub back_face_mode: BackFaceMode,
    /// When `true`, rays starting inside a convex solid hit at `t = 0`.
    /// When `false`, rays starting inside a convex solid continue to the exit surface (`t > 0`).
    pub treat_convex_as_solid: bool,
}

impl Default for RayCastOptions3d {
    fn default() -> Self {
        Self {
            back_face_mode: BackFaceMode::CollideWithBackFaces,
            treat_convex_as_solid: true,
        }
    }
}

/// Options controlling 3D shape-cast and collide-shape queries.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ShapeQueryOptions3d {
    /// Optional override for reverse-side triangle surface handling (`None` uses the surface default).
    pub back_face_mode: Option<BackFaceMode>,
    /// Non-negative convex inflation added to the query shape during casts or contacts.
    pub extra_convex_radius: f32,
    /// Optional world-space movement hint for active-edge normal fixup when grazing concave seams.
    pub active_edge_movement_direction: Option<Vec3>,
}

impl Default for ShapeQueryOptions3d {
    fn default() -> Self {
        Self {
            back_face_mode: None,
            extra_convex_radius: 0.0,
            active_edge_movement_direction: None,
        }
    }
}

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

/// Mass and inertia about the center of mass, in shape-local coordinates.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct MassProperties3d {
    /// Total mass in kilograms.
    pub mass: f32,
    /// Reciprocal mass, zero for static geometry.
    pub inv_mass: f32,
    /// Central inertia tensor in kg m².
    pub inertia: SymMat3,
    /// Inverse central tensor, zero for static geometry.
    pub inv_inertia: SymMat3,
    /// Local center of mass.
    pub center: Vec3,
}
fn scaled(t: SymMat3, s: f32) -> SymMat3 {
    SymMat3 {
        xx: t.xx * s,
        yy: t.yy * s,
        zz: t.zz * s,
        xy: t.xy * s,
        xz: t.xz * s,
        yz: t.yz * s,
    }
}
impl MassProperties3d {
    pub(crate) fn new(mass: f32, center: Vec3, inertia: SymMat3) -> Self {
        // Evaluate cofactors and the determinant in f64 before narrowing each inverse entry.
        let scale = max_f32(inertia.xx, max_f32(inertia.yy, inertia.zz));
        if mass <= 0.0
            || !mass.is_finite()
            || scale <= 0.0
            || !scale.is_finite()
            || !center.is_finite()
        {
            return Self::default();
        }
        let [a, b, c, d, e, f] = [
            inertia.xx, inertia.yy, inertia.zz, inertia.xy, inertia.xz, inertia.yz,
        ]
        .map(f64::from);
        let cof = [
            b * c - f * f,
            a * c - e * e,
            a * b - d * d,
            e * f - d * c,
            d * f - b * e,
            d * e - a * f,
        ];
        let det = a * cof[0] + d * cof[3] + e * cof[4];
        let inv = cof.map(|x| (x / det) as f32);
        if det <= 0.
            || a <= 0.
            || cof[2] <= 0.
            || !(1. / mass).is_finite()
            || !inv.iter().all(|v| v.is_finite())
            || inv[..3].iter().any(|&x| x <= 0.)
        {
            return Self::default();
        }
        let [xx, yy, zz, xy, xz, yz] = inv;
        let inv_inertia = SymMat3 {
            xx,
            yy,
            zz,
            xy,
            xz,
            yz,
        };
        Self {
            mass,
            inv_mass: 1.0 / mass,
            center,
            inertia,
            inv_inertia,
        }
    }
}
fn half_size(x: f32) -> Result<(), PhysicsError> {
    if !x.is_finite() {
        Err(PhysicsError::NonFinite)
    } else if x < MIN_SHAPE_THICKNESS_3D * 0.5 {
        Err(PhysicsError::DegenerateShape)
    } else {
        Ok(())
    }
}
/// Sphere with an optional local offset.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Sphere3d {
    /// Local center.
    pub center: Vec3,
    /// Outer radius.
    pub radius: f32,
}
impl Sphere3d {
    /// Constructs a centered sphere.
    pub fn try_new(radius: f32) -> Result<Self, PhysicsError> {
        Self::try_new_at(Vec3::ZERO, radius)
    }
    /// Constructs a sphere at a finite local center.
    pub fn try_new_at(center: Vec3, radius: f32) -> Result<Self, PhysicsError> {
        let s = Self { center, radius };
        s.validate()?;
        Ok(s)
    }
    /// Checks the current center and diameter.
    pub fn validate(&self) -> Result<(), PhysicsError> {
        if !self.center.is_finite() {
            return Err(PhysicsError::NonFinite);
        }
        half_size(self.radius)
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
        let b = Self { half_extents };
        b.validate()?;
        Ok(b)
    }
    /// Rechecks all three full widths, independent of aspect ratio.
    pub fn validate(&self) -> Result<(), PhysicsError> {
        let h = self.half_extents;
        if !h.is_finite() {
            return Err(PhysicsError::NonFinite);
        }
        half_size(h.x)?;
        half_size(h.y)?;
        half_size(h.z)
    }
}
/// Minkowski sum of a line segment and a ball.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Capsule3d {
    /// First cap center.
    pub a: Vec3,
    /// Second cap center.
    pub b: Vec3,
    /// Radius of both caps and the barrel.
    pub radius: f32,
}
impl Capsule3d {
    /// Builds a capsule along local Y. A zero half-height gives a sphere.
    pub fn try_vertical(half_height: f32, radius: f32) -> Result<Self, PhysicsError> {
        if !half_height.is_finite() || !radius.is_finite() {
            return Err(PhysicsError::NonFinite);
        }
        if half_height < 0.0 {
            return Err(PhysicsError::DegenerateShape);
        }
        Self::try_from_segment(-Vec3::Y * half_height, Vec3::Y * half_height, radius)
    }
    /// Builds a capsule between local endpoints.
    pub fn try_from_segment(a: Vec3, b: Vec3, radius: f32) -> Result<Self, PhysicsError> {
        let c = Self { a, b, radius };
        c.validate()?;
        Ok(c)
    }
    /// Rechecks both endpoints and diameter.
    pub fn validate(&self) -> Result<(), PhysicsError> {
        if !(self.b - self.a).is_finite() {
            return Err(PhysicsError::NonFinite);
        }
        half_size(self.radius)
    }
}
/// Centered right circular cylinder along local Y.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Cylinder3d {
    /// Distance from the center to either planar cap.
    pub half_height: f32,
    /// Barrel radius.
    pub radius: f32,
}
impl Cylinder3d {
    /// Checks the full height and diameter against the absolute minimum.
    pub fn try_new(half_height: f32, radius: f32) -> Result<Self, PhysicsError> {
        let c = Self {
            half_height,
            radius,
        };
        c.validate()?;
        Ok(c)
    }
    /// Rechecks both dimensions.
    pub fn validate(&self) -> Result<(), PhysicsError> {
        if !self.radius.is_finite() {
            return Err(PhysicsError::NonFinite);
        }
        half_size(self.half_height)?;
        half_size(self.radius)
    }
}
/// Zero-contact, zero-query-hit placeholder shape providing an explicit local center of mass.
///
/// Useful as a virtual pivot/anchor on bodies attached to joints without participating in
/// broadphase, narrowphase, or spatial queries.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct EmptyShape3d {
    /// Local center of mass for this placeholder shape.
    pub center_of_mass: Vec3,
}
impl EmptyShape3d {
    /// Constructs a validated empty shape with an explicit local center of mass.
    pub fn try_new(center_of_mass: Vec3) -> Result<Self, PhysicsError> {
        let s = Self { center_of_mass };
        s.validate()?;
        Ok(s)
    }
    /// Revalidates that `center_of_mass` is finite.
    pub fn validate(&self) -> Result<(), PhysicsError> {
        if !self.center_of_mass.is_finite() {
            return Err(PhysicsError::NonFinite);
        }
        Ok(())
    }
}
/// User-defined convex core for support-mapped queries.
pub trait CustomConvexShape3d: Send + Sync {
    /// Extreme point on the local core in the given direction.
    fn support(&self, dir: Vec3) -> Vec3;
    /// Nonnegative spherical margin around the core.
    fn radius(&self) -> f32;
    /// World bounds including the spherical margin.
    fn compute_aabb(&self, tf: Transform3) -> Aabb3;
}
/// Built-in 3D geometry. Cooked geometry is immutable and shared.
#[derive(Clone, Debug)]
pub enum Shape3d {
    /// Unbounded static solid. Finite bounds are empty by convention.
    HalfSpace(crate::HalfSpace3d),
    /// Convex hull of two balls of potentially different radii.
    TaperedCapsule(crate::TaperedCapsule3d),
    /// Ball.
    Sphere(Sphere3d),
    /// Oriented box.
    Box(Box3d),
    /// Swept ball.
    Capsule(Capsule3d),
    /// Right circular cylinder.
    Cylinder(Cylinder3d),
    /// Closed convex polyhedron.
    ConvexHull(Arc<ConvexHull3d>),
    /// Static triangle surface.
    TriMesh(Arc<TriMesh3d>),
    /// Immutable, possibly perforated terrain.
    HeightField(Arc<crate::HeightField3d>),
    /// Exposed faces of an immutable occupancy grid.
    Voxels(Arc<crate::VoxelGrid3d>),
    /// Signed scale baked once into a non-scaled asset.
    Scaled(Arc<crate::ScaledShape3d>),
    /// Right circular frustum or cone along local Y.
    TaperedCylinder(crate::TaperedCylinder3d),
    /// Decorator shifting the computed center of mass without moving collision geometry.
    OffsetCenterOfMass(Arc<crate::OffsetCenterOfMassShape3d>),
    /// Zero-contact, zero-query-hit placeholder shape with an explicit local center of mass.
    Empty(EmptyShape3d),
}
impl Shape3d {
    /// Resolves an instance to the geometry used by collision kernels.
    #[inline]
    pub fn baked(&self) -> &Self {
        match self {
            Self::Scaled(s) => s.shape().baked(),
            Self::OffsetCenterOfMass(o) => o.inner().baked(),
            _ => self,
        }
    }
    /// Whether this shape is an [`EmptyShape3d`] placeholder (generates no contacts or query hits).
    #[inline]
    pub fn is_empty(&self) -> bool {
        matches!(self.baked(), Self::Empty(_))
    }
    /// World-space bounds after applying the instance transform.
    pub fn world_aabb(&self, tf: Transform3) -> Aabb3 {
        self.compute_aabb(tf)
    }
    /// Mass properties of the baked geometry.
    pub fn mass_properties(&self, density: f32) -> MassProperties3d {
        self.compute_mass_properties(density)
    }
    /// Revalidates mutable descriptors. Cooked shapes are valid by construction.
    pub fn validate(&self) -> Result<(), PhysicsError> {
        match self {
            Self::HalfSpace(s) => s.validate(),
            Self::TaperedCapsule(s) => s.validate(),
            Self::Sphere(s) => s.validate(),
            Self::Box(s) => s.validate(),
            Self::Cylinder(s) => s.validate(),
            Self::Capsule(s) => s.validate(),
            Self::TaperedCylinder(s) => s.validate(),
            Self::OffsetCenterOfMass(s) => s.validate(),
            Self::Empty(s) => s.validate(),
            Self::Scaled(_)
            | Self::HeightField(_)
            | Self::Voxels(_)
            | Self::ConvexHull(_)
            | Self::TriMesh(_) => Ok(()),
        }
    }
    /// Whether the geometry requires static mesh traversal.
    #[inline]
    pub fn is_concave(&self) -> bool {
        matches!(
            self.baked(),
            Self::TriMesh(_) | Self::HeightField(_) | Self::Voxels(_)
        )
    }
    /// Conservative finite bounds including the collision margin. Invalid input and
    /// infinite half-spaces yield empty bounds. Test planes separately from the BVH.
    pub fn compute_aabb(&self, tf: Transform3) -> Aabb3 {
        if self.validate().is_err() || !valid_tf(tf) {
            return Aabb3::EMPTY;
        }
        let around = |p: Vec3, e: Vec3| Aabb3::new(p - e, p + e);
        let ext = |h: Vec3| {
            tf.q.rotate(Vec3::X).abs() * h.x
                + tf.q.rotate(Vec3::Y).abs() * h.y
                + tf.q.rotate(Vec3::Z).abs() * h.z
        };
        let q = tf.q;
        let mut bounds = match self {
            Self::HalfSpace(_) | Self::Empty(_) => return Aabb3::EMPTY,
            Self::OffsetCenterOfMass(o) => return o.inner().compute_aabb(tf),
            Self::TaperedCylinder(c) => c.rotated_bounds(q),
            Self::TaperedCapsule(c) => around(q.rotate(c.a), Vec3::splat(c.radius_a))
                .union(around(q.rotate(c.b), Vec3::splat(c.radius_b))),
            Self::Sphere(s) => around(q.rotate(s.center), Vec3::splat(s.radius)),
            Self::Box(b) => around(Vec3::ZERO, ext(b.half_extents)),
            Self::Capsule(c) => {
                let a = q.rotate(c.a);
                let b = q.rotate(c.b);
                let r = Vec3::splat(c.radius);
                Aabb3::new(a.min(b) - r, a.max(b) + r)
            }
            Self::Cylinder(c) => {
                let [x, y, z] = [Vec3::X, Vec3::Y, Vec3::Z].map(|v| q.rotate(v).abs());
                let e =
                    |a: f32, b: f32, d: f32| c.half_height * b + c.radius * sqrt_f32(a * a + d * d);
                around(
                    Vec3::ZERO,
                    Vec3::new(e(x.x, y.x, z.x), e(x.y, y.y, z.y), e(x.z, y.z, z.z)),
                )
            }
            Self::ConvexHull(h) => {
                let mut bounds = Aabb3::EMPTY;
                for &v in h.vertices() {
                    bounds = bounds.union(around(q.rotate(v), Vec3::splat(h.radius())))
                }
                bounds
            }
            Self::HeightField(h) => return h.world_aabb(tf),
            Self::Voxels(v) => return v.world_aabb(tf),
            Self::Scaled(s) => return s.world_aabb(tf),
            Self::TriMesh(m) => {
                let b = m.bvh().root_bounds();
                if q.x == 0. && q.y == 0. && q.z == 0. {
                    b
                } else {
                    // Avoid reconstructing endpoints via a rounded center and half extent.
                    let mut bounds = Aabb3::EMPTY;
                    for x in [b.min.x, b.max.x] {
                        for y in [b.min.y, b.max.y] {
                            for z in [b.min.z, b.max.z] {
                                let p = rotate(q, wide(Vec3::new(x, y, z)));
                                bounds = bounds.union(outward(p, p));
                            }
                        }
                    }
                    bounds
                }
            }
        };
        // Rotating an individual vertex rounds differently from summing rotated
        // basis vectors. Budget the two cross products and extent accumulation
        // at the shape's scale, including axes with near-total cancellation.
        if q.x != 0.0 || q.y != 0.0 || q.z != 0.0 {
            let e = bounds.min.abs().max(bounds.max.abs());
            let pad = Vec3::splat(12.0 * f32::EPSILON * max_f32(e.x, max_f32(e.y, e.z)));
            bounds.min -= pad;
            bounds.max += pad;
        }
        Aabb3::from_f64_offset(bounds, wide(tf.p))
    }
    /// Checked solid mass and inverse tensor. Rejects unrepresentable results.
    pub fn try_mass_properties(&self, density: f32) -> Result<MassProperties3d, PhysicsError> {
        self.validate()?;
        if density <= 0. || self.is_concave() || matches!(self.baked(), Self::HalfSpace(_)) {
            return Err(PhysicsError::InvalidParameter);
        }
        let m = self.compute_mass_properties(density);
        if m.mass == 0. {
            Err(PhysicsError::NonFinite)
        } else {
            Ok(m)
        }
    }
    /// Integrates uniform density over the solid core. Meshes and invalid densities return zero.
    pub fn compute_mass_properties(&self, density: f32) -> MassProperties3d {
        if density <= 0.0 || !density.is_finite() || self.validate().is_err() {
            return MassProperties3d::default();
        }
        match self {
            Self::HalfSpace(_) => MassProperties3d::default(),
            Self::TaperedCapsule(c) => c.mass(density),
            Self::TaperedCylinder(c) => c.mass(density),
            Self::OffsetCenterOfMass(o) => o.mass_properties(density),
            Self::Empty(e) => MassProperties3d::new(
                density,
                e.center_of_mass,
                SymMat3::from_diagonal(Vec3::splat(density)),
            ),
            Self::Sphere(s) => {
                let r = s.radius;
                let m = density * (4.0 / 3.0) * PI * r * r * r;
                MassProperties3d::new(
                    m,
                    s.center,
                    SymMat3::from_diagonal(Vec3::splat(0.4 * m * r * r)),
                )
            }
            Self::Box(b) => {
                let h = b.half_extents;
                let m = 8.0 * density * h.x * h.y * h.z;
                let (x, y, z) = (h.x * h.x, h.y * h.y, h.z * h.z);
                MassProperties3d::new(
                    m,
                    Vec3::ZERO,
                    SymMat3::from_diagonal(Vec3::new(y + z, x + z, x + y) * (m / 3.0)),
                )
            }
            Self::Cylinder(c) => axial_mass(
                Vec3::ZERO,
                Vec3::Y,
                2.0 * c.half_height,
                c.radius,
                density,
                false,
            ),
            Self::Capsule(c) => axial_mass(
                c.a + (c.b - c.a) * 0.5,
                (c.b - c.a).normalize_or_zero(),
                (c.b - c.a).length(),
                c.radius,
                density,
                true,
            ),
            Self::ConvexHull(h) => {
                let u = h.unit_mass();
                MassProperties3d::new(u.mass * density, u.center, scaled(u.inertia, density))
            }
            Self::Scaled(s) => s.mass_properties(density),
            Self::HeightField(_) | Self::Voxels(_) | Self::TriMesh(_) => {
                MassProperties3d::default()
            }
        }
    }
}
fn axial_mass(
    center: Vec3,
    u: Vec3,
    h: f32,
    r: f32,
    density: f32,
    rounded: bool,
) -> MassProperties3d {
    let area = PI * r * r * density;
    let barrel = area * h;
    let caps = if rounded { area * (4.0 / 3.0) * r } else { 0.0 };
    let axial = (barrel * 0.5 + caps * 0.4) * r * r;
    // Each hemisphere's center lies 3r/8 beyond the end of the barrel.
    let transverse = barrel * (r * r * 0.25 + h * h / 12.0)
        + caps * (0.4 * r * r + 0.25 * h * h + 0.375 * h * r);
    // Avoid subtracting two large transverse moments on a long, thin rod.
    let diag = |t: f32| {
        let w = t * t;
        transverse * (1.0 - w) + axial * w
    };
    let d = axial - transverse;
    MassProperties3d::new(
        barrel + caps,
        center,
        SymMat3 {
            xx: diag(u.x),
            yy: diag(u.y),
            zz: diag(u.z),
            xy: d * u.x * u.y,
            xz: d * u.x * u.z,
            yz: d * u.y * u.z,
        },
    )
}
#[cfg(test)]
mod tests {
    use super::*;
    use baryx_foundation::math::{Quat, abs_f32};
    #[test]
    fn mutation_is_revalidated_at_public_boundaries() {
        let mut s = Sphere3d::try_new(1.0).unwrap();
        s.center.y = f32::NAN;
        let mut c = Capsule3d::try_vertical(1.0, 0.25).unwrap();
        c.b.x = f32::INFINITY;
        let mut y = Cylinder3d::try_new(0.4, 1.0).unwrap();
        y.half_height = 0.001;
        let mut b = Box3d::try_new(Vec3::splat(1.0)).unwrap();
        b.half_extents.z = -1.0;
        for shape in [
            Shape3d::Sphere(s),
            Shape3d::Capsule(c),
            Shape3d::Cylinder(y),
            Shape3d::Box(b),
        ] {
            assert!(shape.validate().is_err());
            assert_eq!(
                shape.compute_mass_properties(1.0),
                MassProperties3d::default()
            );
            assert_eq!(shape.compute_aabb(Transform3::default()), Aabb3::EMPTY);
            assert_eq!(
                crate::collide_shapes_3d(
                    &shape,
                    Transform3::default(),
                    &shape,
                    Transform3::default(),
                    0.01,
                    baryx_foundation::simd::SimdMode::Auto
                )
                .point_count,
                0
            )
        }
        assert!(Capsule3d::try_vertical(-0.1, 1.0).is_err());
        assert!(Sphere3d::try_new(0.001).is_err());
        assert!(Cylinder3d::try_new(1.0, f32::NAN).is_err());
    }
    #[test]
    fn oblique_capsule_tensor_and_zero_length_limit() {
        let u = Vec3::new(0.6, 0.8, 0.0);
        let v = Vec3::new(-0.8, 0.6, 0.0);
        let c = Shape3d::Capsule(Capsule3d::try_from_segment(-u, u, 1.0).unwrap());
        let p = c.compute_mass_properties(1.0);
        let axial = PI * (1.0 + 8.0 / 15.0);
        let transverse = PI * (7.0 / 6.0 + 4.0 / 3.0 * (0.4 + 1.0 + 0.75));
        assert!((p.inertia.mul_vec3(u) - u * axial).length() < 1.0e-5);
        assert!((p.inertia.mul_vec3(v) - v * transverse).length() < 1.0e-5);
        assert!((p.inv_inertia.mul_vec3(p.inertia.mul_vec3(u)) - u).length() < 1.0e-5);
        let ball = Shape3d::Sphere(Sphere3d::try_new(0.0025).unwrap()).compute_mass_properties(1.0);
        let short = Shape3d::Capsule(Capsule3d::try_vertical(0.0, 0.0025).unwrap())
            .compute_mass_properties(1.0);
        assert!(abs_f32(short.mass / ball.mass - 1.0) < 1.0e-6);
        assert!(abs_f32(ball.inv_inertia.xx * short.inertia.xx - 1.0) < 1.0e-6);
    }
    #[test]
    fn cylinder_bounds_and_inertia() {
        let s = Shape3d::Cylinder(Cylinder3d::try_new(2.0, 1.0).unwrap());
        let p = s.compute_mass_properties(2.0);
        assert_eq!(p.mass, 8.0 * PI);
        assert_eq!(p.inertia.yy, p.mass * 0.5);
        assert!(abs_f32(p.inertia.xx / p.mass - 19.0 / 12.0) < 1.0e-6);
        let tf = Transform3 {
            p: Vec3::Z,
            q: Quat::from_axis_angle(Vec3::Z, core::f32::consts::FRAC_PI_2),
        };
        let a = s.compute_aabb(tf);
        assert!((a.max - Vec3::new(2.0, 1.0, 2.0)).length() < 1.0e-5);
        assert!((a.min - Vec3::new(-2.0, -1.0, 0.0)).length() < 1.0e-5)
    }
}
