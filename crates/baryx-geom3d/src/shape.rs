//! Validated shape descriptors, world bounds and center-of-mass inertia tensors.
use crate::{
    ConvexHull3d, TriMesh3d,
    precision::{outward, rotate, wide},
    valid_tf,
};
use alloc::sync::Arc;
use baryx_foundation::error::PhysicsError;
use baryx_foundation::math::Vec3;
use baryx_foundation::math::{Aabb3, DVec3, SymMat3, Transform3, max_f32, max_f64};
use core::f32::consts::PI;

/// Maximum vertex count for fast 8-bit Zero-EPA SIMD SAT hulls (`V/F/E <= 128`, ADR-0006).
pub const MAX_FAST_HULL_VERTICES: usize = 128;

/// Maximum face count for fast 8-bit Zero-EPA SIMD SAT hulls (`V/F/E <= 128`, ADR-0006).
pub const MAX_FAST_HULL_FACES: usize = 128;

/// Maximum edge count for fast 8-bit Zero-EPA SIMD SAT hulls (`V/F/E <= 128`, ADR-0006).
pub const MAX_FAST_HULL_EDGES: usize = 128;

/// Absolute minimum shape thickness (`0.005 m`) used for thin-shape validation (ADR-0006, ADR-0011).
pub const MIN_SHAPE_THICKNESS_3D: f32 = 0.005;

pub use baryx_foundation::BackFaceMode;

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
    /// Rounds both rims inward while preserving the outer radius and height.
    /// The shoulder must lie in the closed interval from zero to the smaller
    /// of the radius and half-height. Convert the result to [Shape3d] for casts.
    pub fn rounded_support(self, shoulder: f32) -> Result<RoundedCylinder3d, PhysicsError> {
        self.validate()?;
        if shoulder < 0.0 {
            return Err(PhysicsError::InvalidParameter);
        }
        crate::TaperedCylinder3d::try_new(self.half_height, self.radius, self.radius, shoulder)
            .map(RoundedCylinder3d)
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
/// A local Y cylinder with a spherical shoulder, created by [Cylinder3d::rounded_support].
/// For a unit direction n, the support distance is
/// `(R - b) * length(n.xz) + (h - b) * abs(n.y) + b`.
/// [crate::ConvexSupport3d] returns the inset core point and margin separately.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct RoundedCylinder3d(crate::TaperedCylinder3d);

impl crate::ConvexSupport3d for RoundedCylinder3d {
    fn support(&self, dir: Vec3) -> Vec3 {
        if self.0.convex_radius == 0.0 {
            return Cylinder3d {
                half_height: self.0.half_height,
                radius: self.0.top_radius,
            }
            .support(dir);
        }
        self.0.support(dir)
    }

    fn radius(&self) -> f32 {
        self.0.convex_radius
    }
}

impl From<RoundedCylinder3d> for Shape3d {
    fn from(value: RoundedCylinder3d) -> Self {
        value.0.simple().unwrap_or(Self::TaperedCylinder(value.0))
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
    /// Whether this shape currently has no colliding surface (either an [`EmptyShape3d`]
    /// placeholder or a [`VoxelGrid3d`](crate::VoxelGrid3d) with zero exposed faces).
    #[inline]
    pub fn is_empty(&self) -> bool {
        match self.baked() {
            Self::Empty(_) => true,
            Self::Voxels(v) => !v.has_exposed_surface(),
            _ => false,
        }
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
        let q = tf.q;
        let around = |center: DVec3, mut e: DVec3| {
            // Also cover vertices evaluated with f32 quaternion products.
            if q.x != 0. || q.y != 0. || q.z != 0. {
                let scale = center.abs() + e;
                e += DVec3::splat(
                    12. * f32::EPSILON as f64 * max_f64(scale.x, max_f64(scale.y, scale.z)),
                );
            }
            let p = center + wide(tf.p);
            outward(p - e, p + e)
        };
        let ball = |p, r: f32| around(rotate(q, wide(p)), DVec3::splat(r as f64));
        let basis = || [DVec3::X, DVec3::Y, DVec3::Z].map(|v| rotate(q, v));
        let disk = |y: f64, r: f64, margin: f64| {
            let [x, axis, z] = basis();
            let extent = |a: f64, b: f64| crate::precision::sqrt(a * a + b * b) * r + margin;
            around(
                axis * y,
                DVec3::new(extent(x.x, z.x), extent(x.y, z.y), extent(x.z, z.z)),
            )
        };
        match self {
            Self::HalfSpace(_) | Self::Empty(_) => Aabb3::EMPTY,
            Self::OffsetCenterOfMass(o) => o.inner().compute_aabb(tf),
            Self::TaperedCylinder(c) => {
                let f = c.core_frustum();
                disk(f.y_bot, f.r_bot, f.margin).union(disk(f.y_top, f.r_top, f.margin))
            }
            Self::TaperedCapsule(c) => ball(c.a, c.radius_a).union(ball(c.b, c.radius_b)),
            Self::Sphere(s) => ball(s.center, s.radius),
            Self::Box(b) => {
                let [x, y, z] = basis().map(DVec3::abs);
                let h = wide(b.half_extents);
                around(DVec3::ZERO, x * h.x + y * h.y + z * h.z)
            }
            Self::Capsule(c) => ball(c.a, c.radius).union(ball(c.b, c.radius)),
            Self::Cylinder(c) => {
                let h = c.half_height as f64;
                let r = c.radius as f64;
                disk(-h, r, 0.).union(disk(h, r, 0.))
            }
            Self::ConvexHull(h) => h.compute_aabb(tf),
            Self::HeightField(h) => h.world_aabb(tf),
            Self::Voxels(v) => v.world_aabb(tf),
            Self::Scaled(s) => s.world_aabb(tf),
            Self::TriMesh(m) => crate::heightfield::grid_world_aabb(m.local_bounds(), tf),
        }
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
impl ConvexHull3d {
    fn compute_aabb(&self, tf: Transform3) -> Aabb3 {
        self.finish_aabb(tf, self.rotated_bounds(tf.q))
    }

    /// Finish padded rotation-only bounds in the current pair's translation frame.
    /// The bounds must come from this hull and the same rotation.
    #[doc(hidden)]
    #[inline]
    pub fn finish_aabb(&self, tf: Transform3, [lo, hi]: [DVec3; 2]) -> Aabb3 {
        if !valid_tf(tf) {
            return Aabb3::EMPTY;
        }
        let p = wide(tf.p);
        let r = DVec3::splat(f64::from(self.radius()));
        // Enclose both orders of rounding the translated center and adding the margin.
        let lo = p + lo;
        let hi = p + hi;
        let rounded = |v: DVec3| wide(v.sub_to_f32(DVec3::ZERO));
        outward(lo.min(rounded(lo)) - r, hi.max(rounded(hi)) + r)
    }

    /// Rotation-only extrema including local error padding, before translation or rounding.
    #[doc(hidden)]
    pub fn rotated_bounds(&self, q: baryx_foundation::math::Quat) -> [DVec3; 2] {
        use baryx_foundation::math::Mat3;
        use baryx_foundation::simd::{Simd, SimdDispatch, SimdLevel, dispatch_simd};
        struct Scan<'a> {
            hull: &'a ConvexHull3d,
            r: Mat3,
        }
        impl SimdDispatch for Scan<'_> {
            type Output = (Vec3, Vec3);
            #[inline(always)]
            fn call<S: Simd>(self, s: S) -> (Vec3, Vec3) {
                let r = self.r;
                let r0x = s.splat_f32(r.x_axis.x);
                let r0y = s.splat_f32(r.y_axis.x);
                let r0z = s.splat_f32(r.z_axis.x);
                let r1x = s.splat_f32(r.x_axis.y);
                let r1y = s.splat_f32(r.y_axis.y);
                let r1z = s.splat_f32(r.z_axis.y);
                let r2x = s.splat_f32(r.x_axis.z);
                let r2y = s.splat_f32(r.y_axis.z);
                let r2z = s.splat_f32(r.z_axis.z);
                let neg_inf = s.splat_f32(f32::NEG_INFINITY);
                let mut neg_lo_x = neg_inf;
                let mut neg_lo_y = neg_inf;
                let mut neg_lo_z = neg_inf;
                let mut hi_x = neg_inf;
                let mut hi_y = neg_inf;
                let mut hi_z = neg_inf;
                for i in (0..self.hull.soa_x.len()).step_by(S::LANES) {
                    let vx = s.load_f32s(&self.hull.soa_x[i..]);
                    let vy = s.load_f32s(&self.hull.soa_y[i..]);
                    let vz = s.load_f32s(&self.hull.soa_z[i..]);
                    let wx = s.add(s.add(s.mul(r0x, vx), s.mul(r0y, vy)), s.mul(r0z, vz));
                    let wy = s.add(s.add(s.mul(r1x, vx), s.mul(r1y, vy)), s.mul(r1z, vz));
                    let wz = s.add(s.add(s.mul(r2x, vx), s.mul(r2y, vy)), s.mul(r2z, vz));
                    neg_lo_x = s.max(neg_lo_x, s.neg(wx));
                    neg_lo_y = s.max(neg_lo_y, s.neg(wy));
                    neg_lo_z = s.max(neg_lo_z, s.neg(wz));
                    hi_x = s.max(hi_x, wx);
                    hi_y = s.max(hi_y, wy);
                    hi_z = s.max(hi_z, wz);
                }
                (
                    Vec3::new(
                        -s.horizontal_max_f32(neg_lo_x),
                        -s.horizontal_max_f32(neg_lo_y),
                        -s.horizontal_max_f32(neg_lo_z),
                    ),
                    Vec3::new(
                        s.horizontal_max_f32(hi_x),
                        s.horizontal_max_f32(hi_y),
                        s.horizontal_max_f32(hi_z),
                    ),
                )
            }
        }
        let local = self.aabb;
        let r = f64::from(self.radius());
        if q.x == 0. && q.y == 0. && q.z == 0. {
            return [wide(local.min), wide(local.max)];
        }
        let s = wide(local.min.abs().max(local.max.abs()));
        let pad = 32. * f64::from(f32::EPSILON) * (s.x + s.y + s.z + r);
        let extent = DVec3::splat(pad);
        let (lo_f32, hi_f32) = dispatch_simd(
            SimdLevel::detect(),
            Scan {
                hull: self,
                r: Mat3::from_quat(q),
            },
        );
        if lo_f32.is_finite() && hi_f32.is_finite() && pad.is_finite() {
            return [wide(lo_f32) - extent, wide(hi_f32) + extent];
        }
        let [rx, ry, rz] = [DVec3::X, DVec3::Y, DVec3::Z].map(|axis| rotate(q, axis));
        let mut lo = DVec3::splat(f64::INFINITY);
        let mut hi = -lo;
        for &v in self.vertices() {
            let w = rx * f64::from(v.x) + ry * f64::from(v.y) + rz * f64::from(v.z);
            lo = lo.min(w);
            hi = hi.max(w);
        }
        [lo - extent, hi + extent]
    }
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
