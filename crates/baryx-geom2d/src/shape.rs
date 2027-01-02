//! Validated 2D collision shapes, AABB bounds, and exact mass properties (ADR-0006).

use crate::precision::wide;
use baryx_foundation::error::PhysicsError;
use baryx_foundation::math::{Aabb2, Transform2, Vec2, max_f32, max_f64, min_f64, sqrt_f64};

/// Absolute minimum thickness (`2 * linear_slop`, 0.005 m) used for thin-shape validation (ADR-0006).
pub const MIN_SHAPE_THICKNESS_2D: f32 = 0.005;

/// Maximum vertex count for [`ConvexPolygon2d`] (matches Box2D v3 `B2_MAX_POLYGON_VERTICES`).
pub const MAX_POLYGON_VERTICES_2D: usize = 8;

/// Rigid-body mass properties derived from a 2D shape and material density.
#[derive(Copy, Clone, Debug, Default, PartialEq)]
pub struct MassProperties2d {
    /// Total mass (kg). `0.0` for zero-area shapes (`Segment2d`, `ChainSegment2d`).
    pub mass: f32,
    /// Inverse mass (`1 / mass`, or `0.0` if zero mass).
    pub inv_mass: f32,
    /// Rotational inertia about [`Self::center`] (`kg * m^2`).
    pub inertia: f32,
    /// Inverse rotational inertia about [`Self::center`].
    pub inv_inertia: f32,
    /// Center of mass in shape-local coordinates.
    pub center: Vec2,
}

/// Validated 2D circle shape.
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct Circle2d {
    /// Local center offset.
    pub center: Vec2,
    /// Circle radius (`>= MIN_SHAPE_THICKNESS_2D * 0.5`).
    pub radius: f32,
}

impl Circle2d {
    /// Creates a centered 2D circle with validated positive radius.
    pub fn try_new(radius: f32) -> Result<Self, PhysicsError> {
        Self::try_new_at(Vec2::ZERO, radius)
    }

    /// Creates an offset 2D circle with validated finite center and radius.
    pub fn try_new_at(center: Vec2, radius: f32) -> Result<Self, PhysicsError> {
        let s = Self { center, radius };
        s.validate()?;
        Ok(s)
    }

    /// Re-validates this circle's fields (guards against post-construction mutation).
    pub fn validate(&self) -> Result<(), PhysicsError> {
        if !self.center.is_finite() || !self.radius.is_finite() {
            return Err(PhysicsError::NonFinite);
        }
        if self.radius < MIN_SHAPE_THICKNESS_2D * 0.5 {
            return Err(PhysicsError::DegenerateShape);
        }
        Ok(())
    }
}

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
        let b = Self { half_extents };
        b.validate()?;
        Ok(b)
    }

    /// Re-validates this box's half-extents.
    pub fn validate(&self) -> Result<(), PhysicsError> {
        if !self.half_extents.is_finite() {
            return Err(PhysicsError::NonFinite);
        }
        let min_half = MIN_SHAPE_THICKNESS_2D * 0.5;
        if self.half_extents.x < min_half || self.half_extents.y < min_half {
            return Err(PhysicsError::DegenerateShape);
        }
        Ok(())
    }

    /// Converts this box into its exact 4-vertex CCW [`ConvexPolygon2d`] representation.
    #[inline]
    pub fn to_polygon(self) -> ConvexPolygon2d {
        let hx = self.half_extents.x;
        let hy = self.half_extents.y;
        ConvexPolygon2d {
            count: 4,
            vertices: [
                Vec2::new(-hx, -hy),
                Vec2::new(hx, -hy),
                Vec2::new(hx, hy),
                Vec2::new(-hx, hy),
                Vec2::ZERO,
                Vec2::ZERO,
                Vec2::ZERO,
                Vec2::ZERO,
            ],
            normals: [
                Vec2::new(0.0, -1.0),
                Vec2::new(1.0, 0.0),
                Vec2::new(0.0, 1.0),
                Vec2::new(-1.0, 0.0),
                Vec2::ZERO,
                Vec2::ZERO,
                Vec2::ZERO,
                Vec2::ZERO,
            ],
            radius: 0.0,
        }
    }
}

/// Validated 2D capsule aligned along local `Y` (`(0, -half_height) .. (0, +half_height)`).
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct Capsule2d {
    /// Local endpoints `a` and `b` of the inner line segment.
    pub a: Vec2,
    /// Second endpoint of the inner line segment.
    pub b: Vec2,
    /// Capsule radius (`>= MIN_SHAPE_THICKNESS_2D * 0.5`).
    pub radius: f32,
}

impl Capsule2d {
    /// Creates a vertical capsule centered at the origin with half-segment length `half_height`.
    pub fn try_vertical(half_height: f32, radius: f32) -> Result<Self, PhysicsError> {
        if !half_height.is_finite() || !radius.is_finite() {
            return Err(PhysicsError::NonFinite);
        }
        if half_height < 0.0 || radius < MIN_SHAPE_THICKNESS_2D * 0.5 {
            return Err(PhysicsError::DegenerateShape);
        }
        Self::try_from_segment(
            Vec2::new(0., -half_height),
            Vec2::new(0., half_height),
            radius,
        )
    }

    /// Creates a capsule between arbitrary finite local endpoints `a` and `b`.
    pub fn try_from_segment(a: Vec2, b: Vec2, radius: f32) -> Result<Self, PhysicsError> {
        let cap = Self { a, b, radius };
        cap.validate()?;
        Ok(cap)
    }

    /// Re-validates this capsule's endpoints and radius.
    pub fn validate(&self) -> Result<(), PhysicsError> {
        if !self.a.is_finite()
            || !self.b.is_finite()
            || !(self.b - self.a).is_finite()
            || !self.radius.is_finite()
        {
            return Err(PhysicsError::NonFinite);
        }
        if self.radius < MIN_SHAPE_THICKNESS_2D * 0.5 {
            return Err(PhysicsError::DegenerateShape);
        }
        Ok(())
    }
}

/// Two-sided 2D line segment (static geometry).
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct Segment2d {
    /// Start point.
    pub a: Vec2,
    /// End point.
    pub b: Vec2,
}

impl Segment2d {
    /// Creates a validated non-degenerate 2D segment.
    pub fn try_new(a: Vec2, b: Vec2) -> Result<Self, PhysicsError> {
        let s = Self { a, b };
        s.validate()?;
        Ok(s)
    }

    /// Re-validates this segment's endpoints.
    pub fn validate(&self) -> Result<(), PhysicsError> {
        if !self.a.is_finite() || !self.b.is_finite() {
            return Err(PhysicsError::NonFinite);
        }
        if (self.b - self.a).length_squared() < 1.0e-8 {
            return Err(PhysicsError::DegenerateShape);
        }
        Ok(())
    }
}

/// One-sided ghost-vertex 2D chain segment preventing internal-vertex ghost snags (ADR-0006).
///
/// The active solid surface faces the left-hand normal of `b - a` (`(-dy, dx)` normalized), so a
/// floor running left-to-right (`(0, 0) -> (10, 0)`) has outward normal `(0, +1)`.
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct ChainSegment2d {
    /// Preceding neighbor vertex before `a`.
    pub ghost1: Vec2,
    /// Active segment start vertex.
    pub a: Vec2,
    /// Active segment end vertex.
    pub b: Vec2,
    /// Succeeding neighbor vertex after `b`.
    pub ghost2: Vec2,
}

impl ChainSegment2d {
    /// Creates a validated ghost-vertex chain segment, sanitizing degenerate end ghosts
    /// (`ghost1 == a` / `ghost2 == b`) into perpendicular convex end caps.
    pub fn try_new(ghost1: Vec2, a: Vec2, b: Vec2, ghost2: Vec2) -> Result<Self, PhysicsError> {
        let c = Self {
            ghost1,
            a,
            b,
            ghost2,
        };
        c.validate()?;
        Ok(c.sanitized())
    }

    /// Re-validates all four vertices and active segment length.
    pub fn validate(&self) -> Result<(), PhysicsError> {
        if !self.ghost1.is_finite()
            || !self.a.is_finite()
            || !self.b.is_finite()
            || !self.ghost2.is_finite()
        {
            return Err(PhysicsError::NonFinite);
        }
        if (self.b - self.a).length_squared() < 1.0e-8 {
            return Err(PhysicsError::DegenerateShape);
        }
        Ok(())
    }

    /// Returns a copy whose degenerate ghost vertices (`|a - ghost1|^2 <= 1e-10` or
    /// `|ghost2 - b|^2 <= 1e-10`) are replaced with perpendicular convex end caps
    /// (`a - outward_normal`, `b - outward_normal`, matching Box2D v3 `b2FixGhostVertices`).
    #[inline]
    pub fn sanitized(mut self) -> Self {
        const DEGENERATE_GHOST_TOL_SQ: f32 = 1.0e-10;
        let out_n = self.outward_normal();
        if out_n != Vec2::ZERO {
            if (self.a - self.ghost1).length_squared() <= DEGENERATE_GHOST_TOL_SQ {
                self.ghost1 = self.a - out_n;
            }
            if (self.ghost2 - self.b).length_squared() <= DEGENERATE_GHOST_TOL_SQ {
                self.ghost2 = self.b - out_n;
            }
        }
        self
    }

    /// Outward surface normal (left-hand perpendicular of `b - a`).
    #[inline]
    pub fn outward_normal(&self) -> Vec2 {
        let e = self.b - self.a;
        Vec2::new(-e.y, e.x).normalize_or_zero()
    }
}

/// Validated CCW convex 2D polygon (`3..=8` vertices) with precomputed outward edge normals.
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct ConvexPolygon2d {
    /// Number of active vertices (`3..=8`).
    pub count: u8,
    /// CCW-ordered vertices (`0..count`).
    pub vertices: [Vec2; MAX_POLYGON_VERTICES_2D],
    /// Outward unit normals for edge `i -> (i + 1) % count`.
    pub normals: [Vec2; MAX_POLYGON_VERTICES_2D],
    /// Optional rounded skin radius (`>= 0.0`).
    pub radius: f32,
}

// BARYXWLD v1 scaled assets use this exact f32 construction. Its last
// bit can differ from the wide hull normal even for the same endpoints.
pub(crate) fn baked_edge_normal(a: Vec2, b: Vec2) -> Vec2 {
    let e = b - a;
    Vec2::new(e.y, -e.x).normalize_or_zero().flush_subnormal()
}
fn edge_normal(a: Vec2, b: Vec2) -> Vec2 {
    let e = wide(b) - wide(a);
    let len = sqrt_f64(e.length_squared());
    if len == 0. {
        Vec2::ZERO
    } else {
        Vec2::new((e.y / len) as f32, (-e.x / len) as f32)
    }
}
impl ConvexPolygon2d {
    /// Computes the CCW 2D convex hull of `points` (any slice length, up to 8 hull vertices,
    /// zero heap allocation) with optional skin `radius >= 0.0`.
    pub fn try_from_points(points: &[Vec2], radius: f32) -> Result<Self, PhysicsError> {
        if !radius.is_finite() {
            return Err(PhysicsError::NonFinite);
        }
        if radius < 0.0 {
            return Err(PhysicsError::DegenerateShape);
        }
        if points.len() < 3 {
            return Err(PhysicsError::DegenerateShape);
        }
        for p in points {
            if !p.is_finite() {
                return Err(PhysicsError::NonFinite);
            }
        }

        // Allocation-free Jarvis march over the entire input slice (no 64-point truncation).
        // Start from the lexicographically smallest `(min x, min y)` vertex, guaranteed extreme.
        let mut start_idx = 0usize;
        for (i, &p) in points.iter().enumerate().skip(1) {
            let best = points[start_idx];
            if p.x < best.x || (p.x == best.x && p.y < best.y) {
                start_idx = i;
            }
        }

        let mut hull = [Vec2::ZERO; MAX_POLYGON_VERTICES_2D];
        let mut k = 0usize;
        let mut cur_idx = start_idx;
        let start_pt = points[start_idx];
        let span2 = points
            .iter()
            .map(|&p| (wide(p) - wide(start_pt)).length_squared())
            .fold(0., max_f64);
        let weld2 = span2 * f64::from(f32::EPSILON) * f64::from(f32::EPSILON);

        loop {
            if k >= MAX_POLYGON_VERTICES_2D {
                // Hull has more than MAX_POLYGON_VERTICES_2D extreme vertices.
                return Err(PhysicsError::DegenerateShape);
            }
            let cur = points[cur_idx];
            hull[k] = cur;
            k += 1;

            // Pass 1: strictly transitive zero-tolerance f64 extremality finds a
            // point-order-independent clockwise ray direction.
            let mut dir_idx: Option<usize> = None;
            for (i, &cand) in points.iter().enumerate() {
                let e_cand = wide(cand) - wide(cur);
                let cand_len_sq = e_cand.length_squared();
                if cand_len_sq <= weld2 {
                    continue;
                }
                match dir_idx {
                    None => dir_idx = Some(i),
                    Some(best_i) => {
                        let e_best = wide(points[best_i]) - wide(cur);
                        let best_len_sq = e_best.length_squared();
                        let cross = e_best.perp_dot(e_cand);
                        if cross < 0.
                            || (cross == 0. && e_best.dot(e_cand) > 0. && cand_len_sq > best_len_sq)
                        {
                            dir_idx = Some(i);
                        }
                    }
                }
            }

            // Pass 2: within the collinear angle band of that fixed ray, advance
            // to the farthest point so near-collinear chains never escape the hull.
            let Some(di) = dir_idx else {
                return Err(PhysicsError::DegenerateShape);
            };
            let e_ref = wide(points[di]) - wide(cur);
            let ref_len_sq = e_ref.length_squared();
            let mut ni = di;
            let mut best_len_sq = ref_len_sq;
            for (i, &cand) in points.iter().enumerate() {
                let e_cand = wide(cand) - wide(cur);
                let cand_len_sq = e_cand.length_squared();
                if cand_len_sq <= best_len_sq {
                    continue;
                }
                if e_ref.dot(e_cand) > 0. {
                    let tol = 8. * f64::from(f32::EPSILON) * sqrt_f64(ref_len_sq * cand_len_sq);
                    if e_ref.perp_dot(e_cand).abs() <= tol {
                        ni = i;
                        best_len_sq = cand_len_sq;
                    }
                }
            }
            if ni == start_idx || (wide(points[ni]) - wide(start_pt)).length_squared() <= weld2 {
                break;
            }
            cur_idx = ni;
        }

        if !(3..=MAX_POLYGON_VERTICES_2D).contains(&k) {
            return Err(PhysicsError::DegenerateShape);
        }

        let mut vertices = [Vec2::ZERO; MAX_POLYGON_VERTICES_2D];
        let mut normals = [Vec2::ZERO; MAX_POLYGON_VERTICES_2D];
        for i in 0..k {
            vertices[i] = hull[i];
            let next = hull[(i + 1) % k];
            let nrm = edge_normal(hull[i], next);
            if nrm.length_squared() < 0.5 {
                return Err(PhysicsError::DegenerateShape);
            }
            normals[i] = nrm;
        }

        let poly = Self {
            count: k as u8,
            vertices,
            normals,
            radius,
        };
        poly.validate()?;
        Ok(poly)
    }

    /// Re-validates vertex count, convexity, finite coordinates, normals, area, and thickness.
    pub fn validate(&self) -> Result<(), PhysicsError> {
        if !self.radius.is_finite() {
            return Err(PhysicsError::NonFinite);
        }
        if self.radius < 0.0 {
            return Err(PhysicsError::DegenerateShape);
        }
        let k = self.count as usize;
        if !(3..=MAX_POLYGON_VERTICES_2D).contains(&k) {
            return Err(PhysicsError::DegenerateShape);
        }
        for i in 0..k {
            if !self.vertices[i].is_finite() || !self.normals[i].is_finite() {
                return Err(PhysicsError::NonFinite);
            }
        }
        // A simple closed boundary with positive area turns once CCW.
        // Keep topology independent of the shallow-notch tolerance.
        for i in 0..k {
            let a = wide(self.vertices[i]);
            let b = wide(self.vertices[(i + 1) % k]);
            let prev = wide(self.vertices[(i + k - 1) % k]);
            if (prev - a).perp_dot(b - a) == 0. && (prev - a).dot(b - a) > 0. {
                return Err(PhysicsError::DegenerateShape);
            }
            for j in i + 1..k {
                let c = wide(self.vertices[j]);
                if a == c {
                    return Err(PhysicsError::DegenerateShape);
                }
                if j == i + 1 || (j + 1) % k == i {
                    continue;
                }
                let d = wide(self.vertices[(j + 1) % k]);
                let spans = |a: f64, b: f64, c: f64, d: f64| {
                    min_f64(a, b) <= max_f64(c, d) && min_f64(c, d) <= max_f64(a, b)
                };
                if spans(a.x, b.x, c.x, d.x)
                    && spans(a.y, b.y, c.y, d.y)
                    && (b - a).perp_dot(c - a) * (b - a).perp_dot(d - a) <= 0.
                    && (d - c).perp_dot(a - c) * (d - c).perp_dot(b - c) <= 0.
                {
                    return Err(PhysicsError::DegenerateShape);
                }
            }
        }
        // Translation-invariant signed area relative to `vertices[0]`.
        let ref_p = wide(self.vertices[0]);
        let mut area2 = 0.;
        let mut span2 = 0.;
        for i in 1..k {
            let e = wide(self.vertices[i]) - ref_p;
            span2 = max_f64(span2, e.length_squared());
            area2 += e.perp_dot(wide(self.vertices[(i + 1) % k]) - ref_p);
        }
        let rel = 8. * f64::from(f32::EPSILON);
        if area2 <= rel * span2 {
            return Err(PhysicsError::DegenerateShape);
        }
        // Preserve the shallow-notch allowance for hand-authored polygons,
        // scaling it down with small cores.
        let face_tol = 1e-4 * min_f64(sqrt_f64(span2), 1.);
        for i in 0..k {
            let v0 = self.vertices[i];
            let v1 = self.vertices[(i + 1) % k];
            let expected_n = edge_normal(v0, v1);
            let n = self.normals[i];
            let n_len_sq = n.length_squared();
            if (n_len_sq - 1.).abs() > 8. * f32::EPSILON
                || (n - expected_n).length_squared() > 1e-10
            {
                return Err(PhysicsError::DegenerateShape);
            }
            let mut max_depth = 0.;
            for &v in self.vertices() {
                let delta = wide(v) - wide(v0);
                let depth = wide(expected_n).dot(delta);
                if depth > max_f64(face_tol, rel * sqrt_f64(delta.length_squared())) {
                    return Err(PhysicsError::DegenerateShape);
                }
                max_depth = max_f64(max_depth, -depth);
            }
            // The physical minimum applies to the rounded shape, including skin.
            if max_depth <= 0.
                || max_depth + 2. * f64::from(self.radius) < f64::from(MIN_SHAPE_THICKNESS_2D)
            {
                return Err(PhysicsError::DegenerateShape);
            }
        }
        Ok(())
    }

    /// Active vertex slice (clamped to [`MAX_POLYGON_VERTICES_2D`] so it never panics).
    #[inline(always)]
    pub fn vertices(&self) -> &[Vec2] {
        let k = (self.count as usize).min(MAX_POLYGON_VERTICES_2D);
        &self.vertices[..k]
    }

    /// Active outward edge normal slice (clamped to [`MAX_POLYGON_VERTICES_2D`]).
    #[inline(always)]
    pub fn normals(&self) -> &[Vec2] {
        let k = (self.count as usize).min(MAX_POLYGON_VERTICES_2D);
        &self.normals[..k]
    }
}

/// Closed 2D core collision shape enum (ADR-0006).
#[derive(Clone, Debug, PartialEq)]
pub enum Shape2d {
    /// Shared immutable, pre-scaled local geometry.
    Scaled(alloc::sync::Arc<crate::ScaledShape2d>),
    /// Circle shape.
    Circle(Circle2d),
    /// Oriented box shape.
    Box(Box2d),
    /// Capsule shape.
    Capsule(Capsule2d),
    /// Two-sided static segment.
    Segment(Segment2d),
    /// One-sided ghost-vertex static chain segment.
    ChainSegment(ChainSegment2d),
    /// Convex polygon (`3..=8` vertices).
    Polygon(ConvexPolygon2d),
}

/// Immutable collision geometry checked and canonicalized at ingestion.
#[doc(hidden)]
#[derive(Clone, Debug, PartialEq)]
pub struct ValidatedShape2d(Shape2d);

#[cfg(doctest)]
#[allow(dead_code)]
mod validated_shape_doctests {
    /// Unchecked input cannot enter a prepared or validated path.
    /// ~~~compile_fail
    /// use baryx_geom2d::{Shape2d, prepare_polygon_2d};
    /// fn prepare(raw: &Shape2d) { let _ = prepare_polygon_2d(raw, Default::default()); }
    /// ~~~
    /// ~~~compile_fail
    /// use baryx_geom2d::PreparedPolygon2d;
    /// let forged = PreparedPolygon2d::default();
    /// ~~~
    /// ~~~compile_fail
    /// use baryx_geom2d::{PreparedPolygon2d, collide_prepared_shapes_2d};
    /// use baryx_foundation::math::Transform2;
    /// fn change_rotation(cache: &PreparedPolygon2d, pose: Transform2) {
    ///     collide_prepared_shapes_2d(cache, pose, cache, pose, 0.);
    /// }
    /// ~~~
    /// ~~~compile_fail
    /// use baryx_geom2d::{Shape2d, ValidatedShape2d};
    /// fn corrupt(shape: &mut ValidatedShape2d) {
    ///     if let Shape2d::Polygon(p) = shape.shape() { p.count = 9; }
    /// }
    /// ~~~
    pub struct Seal;
}

impl ValidatedShape2d {
    /// Checks all active geometry. Scaled assets are already canonical at bake time.
    pub fn try_new(mut shape: Shape2d) -> Result<Self, PhysicsError> {
        shape.validate()?;
        if let Shape2d::Polygon(p) = &mut shape {
            let k = usize::from(p.count);
            for i in 0..k {
                let (a, b) = (p.vertices[i], p.vertices[(i + 1) % k]);
                let n = edge_normal(a, b);
                // Preserve both deterministic unit-normal encodings from v1.
                if p.normals[i] != n && p.normals[i] != baked_edge_normal(a, b) {
                    p.normals[i] = n;
                }
            }
            p.vertices[k..].fill(Vec2::ZERO);
            p.normals[k..].fill(Vec2::ZERO);
        }
        Ok(Self(shape))
    }
    /// Computes mass without rechecking immutable vertices during compound rebuilds.
    pub fn try_mass_properties(&self, density: f32) -> Result<MassProperties2d, PhysicsError> {
        self.0.checked_mass(density)
    }
    /// Borrows the canonical shape without exposing mutable access.
    pub fn shape(&self) -> &Shape2d {
        &self.0
    }
}
impl core::ops::Deref for ValidatedShape2d {
    type Target = Shape2d;
    fn deref(&self) -> &Shape2d {
        self.shape()
    }
}

impl Shape2d {
    /// Whether this primitive is an open, zero-area collision surface.
    pub fn is_surface(&self) -> bool {
        matches!(self.primitive(), Self::Segment(_) | Self::ChainSegment(_))
    }

    /// Returns the baked primitive. Scaled assets cannot contain other scaled assets.
    pub fn primitive(&self) -> &Self {
        if let Self::Scaled(s) = self {
            s.shape()
        } else {
            self
        }
    }
    /// Returns the primitive with any instance scale already applied.
    pub fn baked(&self) -> &Self {
        self.primitive()
    }
    /// Tight bounds at a world transform.
    pub fn world_aabb(&self, tf: Transform2) -> Aabb2 {
        self.compute_aabb(tf)
    }
    /// Mass and local inertia for the supplied area density.
    pub fn mass_properties(&self, density: f32) -> MassProperties2d {
        self.compute_mass_properties(density)
    }
    /// Validates geometry invariants (catches mutated public fields before world attachment).
    pub fn validate(&self) -> Result<(), PhysicsError> {
        match self {
            Self::Scaled(s) => s.shape().validate(),
            Self::Circle(c) => c.validate(),
            Self::Box(b) => b.validate(),
            Self::Capsule(c) => c.validate(),
            Self::Segment(s) => s.validate(),
            Self::ChainSegment(c) => c.validate(),
            Self::Polygon(p) => p.validate(),
        }
    }

    /// Computes a tight world-space [`Aabb2`] under `tf`.
    pub fn compute_aabb(&self, tf: Transform2) -> Aabb2 {
        if self.validate().is_err() || !crate::valid_tf(tf) {
            return Aabb2::EMPTY;
        }
        crate::distance::query_bounds(self.primitive(), tf)
    }

    /// Checked mass and inverse inertia for a solid at positive area density.
    pub fn try_mass_properties(&self, density: f32) -> Result<MassProperties2d, PhysicsError> {
        self.validate()?;
        self.checked_mass(density)
    }
    fn checked_mass(&self, density: f32) -> Result<MassProperties2d, PhysicsError> {
        if self.is_surface() || density <= 0. {
            return Err(PhysicsError::InvalidParameter);
        }
        let m = self.mass_for_density(density);
        if m.mass == 0. {
            Err(PhysicsError::NonFinite)
        } else {
            Ok(m)
        }
    }

    /// Computes exact 2D mass, center of mass, and rotational inertia for `density` (`kg / m^2`).
    pub fn compute_mass_properties(&self, density: f32) -> MassProperties2d {
        if self.validate().is_err() {
            return MassProperties2d::default();
        }
        self.mass_for_density(density)
    }
    pub(crate) fn mass_for_density(&self, density: f32) -> MassProperties2d {
        if density <= 0.0 || !density.is_finite() {
            return MassProperties2d::default();
        }
        let m = match *self {
            Self::Scaled(ref s) => s.mass_properties(density),
            Self::Circle(c) => {
                let area = core::f32::consts::PI * c.radius * c.radius;
                let mass = density * area;
                let inertia = 0.5 * mass * c.radius * c.radius;
                MassProperties2d {
                    mass,
                    inv_mass: if mass > 0.0 { 1.0 / mass } else { 0.0 },
                    inertia,
                    inv_inertia: if inertia > 0.0 { 1.0 / inertia } else { 0.0 },
                    center: c.center,
                }
            }
            Self::Box(b) => {
                let w = 2.0 * b.half_extents.x;
                let h = 2.0 * b.half_extents.y;
                let mass = density * (w * h);
                let inertia = mass * ((w * w) + (h * h)) * (1.0 / 12.0);
                MassProperties2d {
                    mass,
                    inv_mass: if mass > 0.0 { 1.0 / mass } else { 0.0 },
                    inertia,
                    inv_inertia: if inertia > 0.0 { 1.0 / inertia } else { 0.0 },
                    center: Vec2::ZERO,
                }
            }
            Self::Capsule(c) => {
                let d = c.b - c.a;
                let length = d.length();
                let r = c.radius;
                let circle_area = core::f32::consts::PI * r * r;
                let box_area = 2.0 * r * length;
                let circle_mass = density * circle_area;
                let box_mass = density * box_area;
                let mass = circle_mass + box_mass;
                let center = (c.a + c.b) * 0.5;
                // Inertia about center: rectangle + two half-disks shifted by `length / 2`.
                let half_len = 0.5 * length;
                let box_i = box_mass * ((length * length) + (4.0 * r * r)) * (1.0 / 12.0);
                let cap_dist = half_len + (4.0 * r / (3.0 * core::f32::consts::PI));
                let circle_i = circle_mass
                    * ((0.5 * r * r) + (cap_dist * cap_dist)
                        - (16.0 * r * r / (9.0 * core::f32::consts::PI * core::f32::consts::PI)));
                let inertia = max_f32(box_i + circle_i, 1.0e-6 * mass);
                MassProperties2d {
                    mass,
                    inv_mass: if mass > 0.0 { 1.0 / mass } else { 0.0 },
                    inertia,
                    inv_inertia: if inertia > 0.0 { 1.0 / inertia } else { 0.0 },
                    center,
                }
            }
            Self::Segment(_) | Self::ChainSegment(_) => MassProperties2d::default(),
            Self::Polygon(poly) => {
                let verts = poly.vertices();
                if verts.len() < 3 {
                    return MassProperties2d::default();
                }
                // Pass 1: accumulate area and centroid relative to `verts[0]` in `f64`.
                let mut area = 0.0f64;
                let mut cx = 0.0f64;
                let mut cy = 0.0f64;
                let ref_x = f64::from(verts[0].x);
                let ref_y = f64::from(verts[0].y);
                for i in 0..verts.len() {
                    let e1x = f64::from(verts[i].x) - ref_x;
                    let e1y = f64::from(verts[i].y) - ref_y;
                    let next = verts[(i + 1) % verts.len()];
                    let e2x = f64::from(next.x) - ref_x;
                    let e2y = f64::from(next.y) - ref_y;
                    let cross = (e1x * e2y) - (e1y * e2x);
                    let tri_area = 0.5 * cross;
                    area += tri_area;
                    let w = tri_area * (1.0 / 3.0);
                    cx += (e1x + e2x) * w;
                    cy += (e1y + e2y) * w;
                }
                if area <= 1.0e-8 {
                    return MassProperties2d::default();
                }
                let local_cx = cx / area;
                let local_cy = cy / area;
                // Pass 2: integrate central second moment directly about the centroid in `f64`
                // so every convex-fan term is strictly positive with zero parallel-axis cancellation.
                let mut i_com = 0.0f64;
                for i in 0..verts.len() {
                    let p1x = (f64::from(verts[i].x) - ref_x) - local_cx;
                    let p1y = (f64::from(verts[i].y) - ref_y) - local_cy;
                    let next = verts[(i + 1) % verts.len()];
                    let p2x = (f64::from(next.x) - ref_x) - local_cx;
                    let p2y = (f64::from(next.y) - ref_y) - local_cy;
                    let cross = (p1x * p2y) - (p1y * p2x);
                    let ix = (p1x * p1x) + (p1x * p2x) + (p2x * p2x);
                    let iy = (p1y * p1y) + (p1y * p2y) + (p2y * p2y);
                    i_com += (cross * (1.0 / 12.0)) * (ix + iy);
                }
                let dens = f64::from(density);
                let mass = (dens * area) as f32;
                let inertia = max_f32((dens * i_com) as f32, 1.0e-6 * mass);
                let world_c = Vec2::new((ref_x + local_cx) as f32, (ref_y + local_cy) as f32);
                MassProperties2d {
                    mass,
                    inv_mass: 1.0 / mass,
                    inertia,
                    inv_inertia: 1.0 / inertia,
                    center: world_c,
                }
            }
        };
        if m.center.is_finite()
            && [m.mass, m.inv_mass, m.inertia, m.inv_inertia]
                .iter()
                .all(|&x| x.is_finite() && x > 0.)
        {
            m
        } else {
            MassProperties2d::default()
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn capsule_rejects_overflowing_axis_with_finite_endpoints() {
        let cap = Capsule2d {
            a: Vec2::X * -f32::MAX,
            b: Vec2::X * f32::MAX,
            radius: 1.,
        };
        assert_eq!(cap.validate(), Err(PhysicsError::NonFinite));
        assert_eq!(
            Capsule2d::try_vertical(f32::MAX, 1.),
            Err(PhysicsError::NonFinite)
        );
    }

    #[test]
    fn checked_queries_reject_invalid_geometry_poses_and_overflow() {
        use baryx_foundation::{bvh::Ray2d, math::Rot2};
        let shape = Shape2d::Circle(Circle2d::try_new(1.).unwrap());
        let bad = Shape2d::Circle(Circle2d {
            radius: -1.,
            center: Vec2::ZERO,
        });
        let id = Transform2::IDENTITY;
        let invalid = Transform2 {
            q: Rot2 { cos: 0., sin: 0. },
            ..id
        };
        let ray = Ray2d {
            origin: Vec2::new(-2., -1e-25),
            dir: Vec2::X,
            max_t: 4.,
        };
        for (s, t) in [(&shape, invalid), (&bad, id)] {
            assert_eq!(s.compute_aabb(t), Aabb2::EMPTY);
            assert!(!crate::point_in_shape_2d(s, t, Vec2::ZERO));
            assert!(crate::raycast_shape_2d(s, t, ray).is_none());
            assert_eq!(
                crate::collide_shapes_2d(s, t, &shape, id, 0.).point_count,
                0
            );
        }
        for d in [f32::INFINITY, f32::NAN, -0.1] {
            assert_eq!(
                crate::collide_shapes_2d(&shape, id, &shape, id, d).point_count,
                0
            );
        }
        let hit = crate::raycast_shape_2d(&shape, id, ray).unwrap();
        assert_eq!(hit.normal.y.to_bits(), 0);
        assert_eq!(hit.point.y.to_bits(), 0);
        let far = Transform2 {
            p: Vec2::X * 33554432.,
            ..id
        };
        let bounds = shape.world_aabb(far);
        assert!(bounds.min.x < far.p.x && bounds.max.x > far.p.x);
        for (s, d) in [
            (&bad, 1.),
            (&shape, 0.),
            (&shape, f32::MAX),
            (&shape, f32::NAN),
        ] {
            assert!(s.try_mass_properties(d).is_err());
            assert_eq!(s.mass_properties(d), MassProperties2d::default());
        }
    }

    #[test]
    fn scaled_mass_compound_displacement_and_oriented_bounds() {
        use crate::{CompoundShape2d, ScaledShape2d, oriented_bounding_box_2d};
        use baryx_foundation::math::DVec2;
        let circle = Shape2d::Circle(Circle2d::try_new(0.25).unwrap());
        let scaled = ScaledShape2d::try_new(circle.clone(), Vec2::new(-2., 2.0001)).unwrap();
        assert!(scaled.is_uniform());
        assert_eq!(
            scaled.try_mass_properties(2.).unwrap(),
            scaled.mass_properties(2.)
        );
        assert!(ScaledShape2d::try_new(circle, Vec2::new(2., 2.001)).is_err());
        let poly = Box2d::try_new(Vec2::new(1., 0.5)).unwrap().to_polygon();
        let shape = Shape2d::Polygon(poly);
        assert!(CompoundShape2d::from_polygons(&[]).is_err());
        let compound = CompoundShape2d::from_polygons_with_density(&[poly], 2.).unwrap();
        assert_eq!(
            compound.compute_mass_properties(1.).mass,
            shape.try_mass_properties(2.).unwrap().mass
        );
        let id = Transform2::IDENTITY;
        let area = shape.submerged_area(id, Vec2::Y, Vec2::Y).unwrap();
        assert_eq!(
            area,
            shape
                .submerged_area_relative(DVec2::ZERO, id, DVec2::new(0., 1.), Vec2::Y)
                .unwrap()
        );
        let moved = Transform2 {
            p: Vec2::new(-1e-25, -0.),
            ..id
        };
        let actual = compound.submerged_area(moved, Vec2::Y, Vec2::Y).unwrap();
        assert_eq!(actual.center_of_buoyancy.x.to_bits(), 0);
        let obb = oriented_bounding_box_2d(poly.vertices()).unwrap();
        assert_eq!(obb.rotation().rotate(Vec2::X), obb.axis_x);
        assert!(poly.vertices().iter().all(|&p| obb.contains(p)));
        assert!(!obb.contains(Vec2::X * 3.));
    }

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

    #[test]
    fn polygon_hull_mass_matches_box_mass_properties() {
        let b = Box2d::try_new(Vec2::new(2.0, 1.0)).unwrap();
        let poly = ConvexPolygon2d::try_from_points(
            &[
                Vec2::new(2.0, 1.0),
                Vec2::new(-2.0, -1.0),
                Vec2::new(0.0, 0.0), // interior point discarded
                Vec2::new(-2.0, 1.0),
                Vec2::new(2.0, -1.0),
            ],
            0.0,
        )
        .unwrap();
        assert_eq!(poly.count, 4);
        let mb = Shape2d::Box(b).compute_mass_properties(2.0);
        let mp = Shape2d::Polygon(poly).compute_mass_properties(2.0);
        assert!((mb.mass - mp.mass).abs() < 1.0e-4);
        assert!((mb.inertia - mp.inertia).abs() < 1.0e-4);
    }

    #[test]
    fn polygon_hull_handles_over_64_points_large_translation_and_thickness_validation() {
        // 80 strictly interior points followed by the 4 actual corners at indices 80..84.
        let mut pts = [Vec2::ZERO; 84];
        for (i, slot) in pts.iter_mut().take(80).enumerate() {
            let t = (i as f32) * 0.0008;
            *slot = Vec2::new(1024.02 + t, 1024.02 + t * 0.5);
        }
        pts[80] = Vec2::new(1024.0, 1024.0);
        pts[81] = Vec2::new(1024.125, 1024.0);
        pts[82] = Vec2::new(1024.125, 1024.125);
        pts[83] = Vec2::new(1024.0, 1024.125);

        let poly =
            ConvexPolygon2d::try_from_points(&pts, 0.0).expect("translated hull must succeed");
        assert_eq!(poly.count, 4);

        // Negative skin radius must return DegenerateShape, not NonFinite.
        assert_eq!(
            ConvexPolygon2d::try_from_points(&pts[80..84], -0.01),
            Err(PhysicsError::DegenerateShape)
        );
        // Sub-slop paper-thin sliver without skin radius must be rejected.
        assert_eq!(
            ConvexPolygon2d::try_from_points(
                &[
                    Vec2::new(0.0, 0.0),
                    Vec2::new(1.0, 0.0),
                    Vec2::new(0.5, 0.001),
                ],
                0.0,
            ),
            Err(PhysicsError::DegenerateShape)
        );
        // Mutated out-of-range count must be rejected by validate() and never panic on vertices().
        let mut corrupted = poly;
        corrupted.count = 200;
        assert_eq!(
            Shape2d::Polygon(corrupted).validate(),
            Err(PhysicsError::DegenerateShape)
        );
        assert_eq!(corrupted.vertices().len(), MAX_POLYGON_VERTICES_2D);
    }

    #[test]
    fn tiny_rounded_rings_keep_corners_and_reject_collinear_cores() {
        for size in [1e-12, 1e-7, 1.] {
            let mut ring = [
                Vec2::ZERO,
                Vec2::new(0.5, -1e-8),
                Vec2::X,
                Vec2::X + Vec2::Y,
                Vec2::Y,
            ]
            .map(|v| v * size);
            let a = ConvexPolygon2d::try_from_points(&ring, 0.01).unwrap();
            assert_eq!(a.count, 4);
            ring.reverse();
            assert_eq!(ConvexPolygon2d::try_from_points(&ring, 0.01), Ok(a));
            assert_eq!(
                ConvexPolygon2d::try_from_points(&ring[2..], 0.01),
                Err(PhysicsError::DegenerateShape)
            );
        }
    }

    #[test]
    fn polygon_hull_is_order_independent_and_prevents_micro_tilt_escape() {
        // Exact P1-7 6-point non-transitivity repro: forward & reversed must match identically.
        let mut pts6 = [
            Vec2::new(0.0, 0.0),
            Vec2::new(0.5, -4e-7),
            Vec2::new(0.25, -3.5e-7),
            Vec2::new(1.0, 0.0),
            Vec2::new(1.0, 1.0),
            Vec2::new(0.0, 1.0),
        ];
        let fwd = ConvexPolygon2d::try_from_points(&pts6, 0.0).unwrap();
        pts6.reverse();
        let rev = ConvexPolygon2d::try_from_points(&pts6, 0.0).unwrap();
        assert_eq!(fwd, rev);
        // Every input point must lie inside or within 1e-6 of the hull.
        for &p in &pts6 {
            for i in 0..fwd.count as usize {
                let d = fwd.normals[i].dot(p - fwd.vertices[i]);
                assert!(d <= 1e-6, "vertex {p:?} escaped edge {i} by {d}");
            }
        }

        // Progressive 1,500-point micro-tilt chain must keep every point enclosed (no drift).
        let mut chain = alloc::vec![
            Vec2::new(0.0, 0.0),
            Vec2::new(1.0, 0.0),
            Vec2::new(1.0, 1.0),
            Vec2::new(0.0, 1.0),
        ];
        for i in 1..=1500 {
            let x = (i as f32) / 1501.0;
            let y = -(i as f32) * 3.5e-7;
            chain.push(Vec2::new(x, y));
        }
        let hull = ConvexPolygon2d::try_from_points(&chain, 0.0).unwrap();
        for &p in &chain {
            for i in 0..hull.count as usize {
                let d = hull.normals[i].dot(p - hull.vertices[i]);
                assert!(d <= 1e-5, "chain point {p:?} escaped hull edge {i} by {d}");
            }
        }
    }
}
