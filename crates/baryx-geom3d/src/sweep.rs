//! Bounded conservative advancement, geometric projections and moving-query contacts.
use crate::precision::{Vector64, wide};
use crate::{
    FeatureId3d, HeightField3d, Manifold3d, Shape3d, collide_shapes_3d,
    gjk::{ConvexSupport3d, cast_core, convex},
    local,
    manifold::{segment_point, triangle_patch},
    point_in_shape_3d,
    trimesh::SurfaceTriangle,
    unit_or, valid_tf, world,
};
use alloc::vec::Vec;
use baryx_foundation::{
    math::{
        Aabb3, DVec3, Quat, Transform3, Vec3, abs_f32, clamp_f32, flush_subnormal_f32, max_f64,
        min_f32, min_f64, narrow_down_f32, narrow_up_f32,
    },
    simd::SimdMode,
};
use core::cmp::Ordering;
/// Outcome at the returned fraction. Separated misses return None.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum ShapeCastStatus {
    /// First contact during motion or approaching at time zero.
    Hit,
    /// Already penetrating at the start.
    InitialOverlap,
    /// Starting in contact and moving away.
    Separating,
    /// Stationary touching pair.
    ZeroMotion,
    /// Last conservative sample, not a confirmed impact.
    IterationCap,
}
/// World-space witnesses for a cast. A positive separation indicates a gap.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ShapeCastHit3d {
    /// Fraction of the full motion, rounded down from the sampled time.
    pub fraction: f32,
    /// Advancement time before narrowing the public fraction.
    pub precise_fraction: f64,
    /// Query and target witnesses before narrowing relative to the cast origin.
    pub precise_witnesses: [DVec3; 2],
    /// Moving shape surface point.
    pub witness_query: Vec3,
    /// Target surface point.
    pub witness_target: Vec3,
    /// Unit direction from target toward query.
    pub contact_normal: Vec3,
    /// Oriented geometric normal after seam filtering.
    pub surface_normal: Vec3,
    /// Signed distance along the contact normal.
    pub separation: f32,
    // Only linear casts can extrapolate a supporting witness to a later fraction.
    translation: Option<Vec3>,
    /// Caller-assigned stable target identity for cross-body collection. Defaults to zero.
    /// Set this to a unique ID per target before calling the collector's add methods.
    pub target_id: u64,
    /// Stable target primitive ID.
    pub subshape: u32,
    /// Persistent narrowphase feature key.
    pub feature: FeatureId3d,
    /// Impact or termination reason.
    pub status: ShapeCastStatus,
    /// True for a reverse-side surface hit.
    pub back_face: bool,
}
impl ShapeCastHit3d {
    /// Converts a predictive or penetrating manifold point to a stationary sample
    /// for the moving-body seam collector. A is the query and B is the target.
    pub fn from_manifold(
        m: &Manifold3d,
        index: usize,
        query: Transform3,
        target: Transform3,
        subshape: u32,
    ) -> Option<Self> {
        let p = m.points().get(index)?;
        let n = (-m.normal).normalize_or_zero().flush_subnormal();
        let x = world(query, p.local_anchor_a);
        let y = world(target, p.local_anchor_b);
        if !valid_tf(query)
            || !valid_tf(target)
            || !x.is_finite()
            || !y.is_finite()
            || !p.separation.is_finite()
            || n == Vec3::ZERO
            || !n.is_finite()
        {
            return None;
        }
        Some(Self {
            fraction: 0.,
            precise_fraction: 0.,
            precise_witnesses: [wide(x), wide(y)],
            witness_query: x.flush_subnormal(),
            witness_target: y.flush_subnormal(),
            contact_normal: n,
            surface_normal: n,
            separation: flush_subnormal_f32(p.separation),
            translation: None,
            target_id: 0,
            subshape,
            feature: p.feature_id,
            status: if p.separation < 0. {
                ShapeCastStatus::InitialOverlap
            } else {
                ShapeCastStatus::ZeroMotion
            },
            back_face: false,
        })
    }
}
/// Earlier fractions then deeper contacts then stable target, primitive and feature IDs.
pub fn cmp_cast_hit_3d(a: &ShapeCastHit3d, b: &ShapeCastHit3d) -> Ordering {
    (a.fraction + 0.)
        .total_cmp(&(b.fraction + 0.))
        .then((a.separation + 0.).total_cmp(&(b.separation + 0.)))
        .then(a.target_id.cmp(&b.target_id))
        .then(
            (b.surface_normal.dot(b.contact_normal) + 0.)
                .total_cmp(&(a.surface_normal.dot(a.contact_normal) + 0.)),
        )
        .then(a.subshape.cmp(&b.subshape))
        .then(a.feature.cmp(&b.feature))
}
/// Closest boundary point, including when the input lies inside a solid.
/// Invalid inputs yield infinite distance and a zero normal.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PointProjection3d {
    /// World surface point.
    pub point: Vec3,
    /// Unsigned Euclidean distance.
    pub distance: f32,
    /// Solid containment including the boundary.
    pub inside: bool,
    /// World outward normal.
    pub normal: Vec3,
    /// Original primitive ID.
    pub subshape: u32,
}
impl PointProjection3d {
    fn invalid() -> Self {
        Self {
            point: Vec3::ZERO,
            distance: f32::INFINITY,
            inside: false,
            normal: Vec3::ZERO,
            subshape: 0,
        }
    }
}
/// Velocity half-space: dot(normal, velocity) >= offset.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ConstraintPlane3d {
    /// Outward direction. Need not have unit length.
    pub normal: Vec3,
    /// Minimum normal speed times normal length, zero for a fixed wall.
    pub offset: f32,
}
impl ConstraintPlane3d {
    /// Stationary plane.
    pub fn fixed(normal: Vec3) -> Self {
        Self { normal, offset: 0. }
    }
}
/// Euclidean projection onto the feasible velocity region with absolute per-axis
/// speed caps. Enumerates independent active sets, including the cap planes, so
/// a later slide cannot reintroduce motion into an earlier wall. Infeasible
/// systems and invalid inputs stop the body. Use finite caps.
pub fn solve_planes_3d(planes: &[ConstraintPlane3d], velocity: Vec3, max_velocity: Vec3) -> Vec3 {
    if !velocity.is_finite()
        || !max_velocity.is_finite()
        || planes.iter().any(|p| {
            !p.normal.is_finite()
                || !p.offset.is_finite()
                || (p.normal == Vec3::ZERO && p.offset > 0.)
        })
    {
        return Vec3::ZERO;
    }
    let cap = max_velocity.abs();
    let limits = [(Vec3::X, cap.x), (Vec3::Y, cap.y), (Vec3::Z, cap.z)];
    let constraints = || {
        planes
            .iter()
            .copied()
            .chain(limits.into_iter().flat_map(|(n, c)| {
                [
                    ConstraintPlane3d {
                        normal: n,
                        offset: -c,
                    },
                    ConstraintPlane3d {
                        normal: -n,
                        offset: -c,
                    },
                ]
            }))
            .filter_map(|p| {
                let n = wide(p.normal);
                let scale = max_f64(n.x.abs(), max_f64(n.y.abs(), n.z.abs()));
                (scale > 0.).then(|| (n.scale(1. / scale), p.offset as f64 / scale))
            })
    };
    let input = wide(velocity);
    if constraints().all(|(n, o)| n.dot(input) >= o) {
        return velocity.flush_subnormal();
    }
    let mut best = DVec3::ZERO;
    let mut cost = f64::INFINITY;
    let mut consider = |mut v: DVec3| {
        if !v.is_finite() {
            return;
        }
        // Allow only dot-product roundoff, then repair the residual in wide precision.
        for (n, o) in constraints() {
            let deficit = o - n.dot(v);
            if deficit > 0. {
                let magnitude = o.abs() + (n.x * v.x).abs() + (n.y * v.y).abs() + (n.z * v.z).abs();
                if deficit > 32. * f64::EPSILON * magnitude {
                    return;
                }
                v = v.add(n.scale(deficit / n.norm2()));
            }
        }
        let d = v.sub(input).norm2();
        if d < cost {
            best = v;
            cost = d;
        }
    };
    for (i, (n, h)) in constraints().enumerate() {
        // Build the tangent component directly to avoid cancellation near rest.
        let tangent = n.cross(input.cross(n));
        consider(tangent.add(n.scale(h)).scale(1. / n.norm2()));
        for (j, (m, k)) in constraints().take(i).enumerate() {
            let line = n.cross(m);
            let denom = line.norm2();
            if denom == 0. {
                continue;
            }
            // The intersection line's point nearest zero, plus the free velocity along it.
            let rhs = m.cross(line).scale(h).add(line.cross(n).scale(k));
            consider(rhs.add(line.scale(line.dot(input))).scale(1. / denom));
            for (l, r) in constraints().take(j) {
                let det = line.dot(l);
                if det != 0. {
                    consider(
                        m.cross(l)
                            .scale(h)
                            .add(l.cross(n).scale(k))
                            .add(line.scale(r))
                            .scale(1. / det),
                    );
                }
            }
        }
    }
    // Nearest rounding can put a boundary solution just outside a wall.
    // Prefer a feasible corner of its f32 rounding cell when one exists.
    let mut rounded = best.narrow().min(cap).max(-cap).flush_subnormal();
    let feasible = |v| constraints().all(|(n, o)| n.dot(wide(v)) >= o);
    if !feasible(rounded) {
        let ends = |x| [narrow_down_f32(x), narrow_up_f32(x)];
        let mut error = f64::INFINITY;
        for x in ends(best.x) {
            for y in ends(best.y) {
                for z in ends(best.z) {
                    let v = Vec3::new(x, y, z).flush_subnormal();
                    let diff = wide(v).sub(best).norm2();
                    if diff < error && feasible(v) {
                        rounded = v;
                        error = diff;
                    }
                }
            }
        }
    }
    rounded
}
/// Moving-query scratch. Retain across all target bodies and flush once. The caller
/// identifies supporting face hits and candidate edge/vertex hits explicitly.
/// Assign each hit its stable target_id before collecting across bodies.
/// Welding requires equal material and layer, a nearby coplanar witness and an
/// oblique normal in the face's outward hemisphere. Vertical steps survive.
#[derive(Default, Debug)]
pub struct InternalEdgeRemovingCollector3d {
    faces: Vec<(ShapeCastHit3d, u16, u32)>,
    edges: Vec<(ShapeCastHit3d, u16, u32)>,
}
impl InternalEdgeRemovingCollector3d {
    /// Test an edge against a supporting face with compatible material and layer.
    pub fn hides(
        face: ShapeCastHit3d,
        edge: ShapeCastHit3d,
        radius: f32,
        compatible: bool,
    ) -> bool {
        let delta = edge.witness_target - face.witness_target;
        let n = face.surface_normal;
        let cos = n.dot(edge.contact_normal);
        // A buried edge leans back into the supporting patch. A normal
        // pointing away from it can be a genuine outside corner.
        let tangent = edge.contact_normal - n * cos;
        let dt = edge.fraction - face.fraction;
        // A linear slide into a coplanar seam may reach the edge later.
        // Extrapolate the same support and require it to remain on this patch.
        let supported = dt == 0.
            || (dt > 0.
                && face.translation == edge.translation
                && face.translation.is_some_and(|d| {
                    let shift = d * dt;
                    let centers = edge.witness_query - face.witness_query
                        + (edge.contact_normal - face.contact_normal) * radius;
                    shift.dot(n) <= 0.
                        && shift.length_squared() <= radius * radius
                        && (centers - shift).length_squared() <= 1.0e-8
                }));
        compatible
            && radius.is_finite()
            && radius >= 0.
            && supported
            && abs_f32(delta.dot(n)) <= 1.0e-4
            && delta.length_squared() <= radius * radius
            && cos > 1.0e-5
            && tangent.length_squared() > 1.0e-12
            && tangent.dot(delta) <= 1.0e-6
            && !matches!(
                face.status,
                ShapeCastStatus::IterationCap | ShapeCastStatus::Separating
            )
            && edge.status != ShapeCastStatus::IterationCap
    }
    /// Empty moving-body collector.
    pub fn new() -> Self {
        Self::default()
    }
    /// Record a supporting face, regardless of which body provided it.
    pub fn add_face(&mut self, hit: ShapeCastHit3d, material: u16, layer: u32) {
        self.faces.push((hit, material, layer))
    }
    /// Defer an edge or vertex until all adjacent faces have been visited.
    pub fn add_edge(&mut self, hit: ShapeCastHit3d, material: u16, layer: u32) {
        self.edges.push((hit, material, layer))
    }
    /// Replace output with surviving hits. Radius bounds the tangential extent of
    /// a supporting patch. The normal tolerance is 0.1 mm. Reuses all scratch.
    pub fn flush(&mut self, radius: f32, out: &mut Vec<ShapeCastHit3d>) {
        out.clear();
        for (edge, mat, layer) in self.edges.drain(..) {
            let hidden = self
                .faces
                .iter()
                .any(|&(face, m, l)| Self::hides(face, edge, radius, mat == m && layer == l));
            if !hidden {
                out.push(edge)
            }
        }
        out.extend(self.faces.drain(..).map(|x| x.0));
        out.sort_unstable_by(cmp_cast_hit_3d);
    }
}

/// Deepest predictive patch with the standard manifold orientation (A to B).
pub fn collide_shape_3d(
    a: &Shape3d,
    ta: Transform3,
    b: &Shape3d,
    tb: Transform3,
    margin: f32,
    mode: SimdMode,
) -> Manifold3d {
    collide_shapes_3d(a, ta, b, tb, margin, mode)
}
/// Tests for penetrating or touching surfaces, including convex versus mesh.
pub fn overlap_shape_3d(
    a: &Shape3d,
    ta: Transform3,
    b: &Shape3d,
    tb: Transform3,
    mode: SimdMode,
) -> bool {
    collide_shapes_3d(a, ta, b, tb, 0., mode).point_count != 0
}
/// Linear convex cast against a solid or a two-sided mesh. Time is a fraction,
/// independent of displacement length. Static meshes cannot be moving queries.
pub fn cast_shape_3d(
    a: &Shape3d,
    ta: Transform3,
    d: Vec3,
    b: &Shape3d,
    tb: Transform3,
    max_fraction: f32,
    mode: SimdMode,
) -> Option<ShapeCastHit3d> {
    cast_shape_nonlinear_3d(a, ta, d, Vec3::ZERO, b, tb, max_fraction, 64, mode)
}
/// Cast with a world-space rotation vector in radians about the moving local origin.
/// Each step uses a support-plane lower bound and the maximum angular point speed.
#[allow(clippy::too_many_arguments)]
pub fn cast_shape_nonlinear_3d(
    a: &Shape3d,
    ta: Transform3,
    d: Vec3,
    angular: Vec3,
    b: &Shape3d,
    tb: Transform3,
    max_fraction: f32,
    max_iterations: u32,
    mode: SimdMode,
) -> Option<ShapeCastHit3d> {
    let mut best = None;
    visit_cast_hits_3d(
        a,
        ta,
        d,
        angular,
        b,
        tb,
        max_fraction,
        max_iterations,
        mode,
        |hit| {
            if best
                .as_ref()
                .is_none_or(|old| cmp_cast_hit_3d(&hit, old).is_lt())
            {
                best = Some(hit);
            }
        },
    );
    best
}
/// Visit every candidate primitive so rejecting one triangle cannot hide its neighbors.
#[allow(clippy::too_many_arguments)]
pub fn visit_cast_hits_3d(
    a: &Shape3d,
    ta: Transform3,
    d: Vec3,
    angular: Vec3,
    b: &Shape3d,
    tb: Transform3,
    max_fraction: f32,
    max_iterations: u32,
    mode: SimdMode,
    emit: impl FnMut(ShapeCastHit3d),
) {
    let b = b.baked();
    if b.validate().is_err() {
        return;
    }
    let Some(motion) = Motion::new(a, ta, d, angular, tb, max_fraction, max_iterations, mode)
    else {
        return;
    };
    motion.visit(b, emit)
}
/// Sweep a compound child about a moving center of mass. The arm runs from the
/// pivot to the child's initial origin, expressed in world axes.
#[allow(clippy::too_many_arguments)]
pub fn cast_shape_about_pivot_3d(
    a: &Shape3d,
    ta: Transform3,
    d: Vec3,
    angular: Vec3,
    arm: Vec3,
    b: &Shape3d,
    tb: Transform3,
    end: f32,
    mode: SimdMode,
) -> Option<ShapeCastHit3d> {
    if angular == Vec3::ZERO {
        return cast_shape_3d(a, ta, d, b, tb, end, mode);
    }
    let mut best = None;
    visit_pivot_hits_3d(
        a,
        ta,
        d,
        angular,
        arm,
        b,
        tb,
        Vec3::ZERO,
        Vec3::ZERO,
        end,
        mode,
        |hit| {
            if hit.status == ShapeCastStatus::Hit
                && best
                    .as_ref()
                    .is_none_or(|old| cmp_cast_hit_3d(&hit, old).is_lt())
            {
                best = Some(hit)
            }
        },
    );
    best
}
impl Motion<'_> {
    fn visit(&self, b: &Shape3d, mut emit: impl FnMut(ShapeCastHit3d)) {
        let mode = self.mode;
        let face = |f: SurfaceTriangle| {
            if let Some(hit) = self.advance(&f.vertices, None, Some(f)) {
                emit(hit)
            }
        };
        match b {
            Shape3d::HalfSpace(h) => {
                if let Some(hit) = self.plane(*h) {
                    emit(hit)
                }
            }
            Shape3d::HeightField(h) => h.visit(self.bounds(), mode, face),
            Shape3d::Voxels(v) => v.visit(self.bounds(), mode, face),
            Shape3d::TriMesh(m) => m.visit_packets(self.bounds(), mode, false, None, face),
            _ => {
                if let Some(target) = convex(b, mode)
                    && let Some(hit) = self.advance(&target, Some(b), None)
                {
                    emit(hit)
                }
            }
        }
    }
}
/// Linear convex cast against non-hole terrain triangles.
pub fn cast_shape_heightfield_3d(
    a: &Shape3d,
    ta: Transform3,
    d: Vec3,
    hf: &HeightField3d,
    tb: Transform3,
    max_fraction: f32,
    mode: SimdMode,
) -> Option<ShapeCastHit3d> {
    let motion = Motion::new(a, ta, d, Vec3::ZERO, tb, max_fraction, 64, mode)?;
    let mut best = None;
    hf.visit(motion.bounds(), mode, |f| motion.test_face(f, &mut best));
    best
}
/// Linear convex cast against exposed voxel faces.
pub fn cast_shape_voxels_3d(
    a: &Shape3d,
    ta: Transform3,
    d: Vec3,
    grid: &crate::VoxelGrid3d,
    tb: Transform3,
    max_fraction: f32,
    mode: SimdMode,
) -> Option<ShapeCastHit3d> {
    let motion = Motion::new(a, ta, d, Vec3::ZERO, tb, max_fraction, 64, mode)?;
    let mut best = None;
    grid.visit(motion.bounds(), mode, |f| motion.test_face(f, &mut best));
    best
}
const EPS: f32 = 2.0e-6;
struct Motion<'a> {
    shape: &'a Shape3d,
    start: Transform3,
    d: Vec3,
    angular: Vec3,
    target: Transform3,
    target_position: DVec3,
    target_arm: Vec3,
    target_angular: Vec3,
    target_radius: f32,
    end: f32,
    iterations: u32,
    mode: SimdMode,
    radius: f32,
    arm: Vec3,
}
impl<'a> Motion<'a> {
    #[allow(clippy::too_many_arguments)]
    fn new(
        shape: &'a Shape3d,
        start: Transform3,
        d: Vec3,
        angular: Vec3,
        target: Transform3,
        end: f32,
        iterations: u32,
        mode: SimdMode,
    ) -> Option<Self> {
        let shape = shape.baked();
        if matches!(shape, Shape3d::HalfSpace(_))
            || shape.is_concave()
            || shape.validate().is_err()
            || !valid_tf(start)
            || !valid_tf(target)
            || !d.is_finite()
            || !angular.is_finite()
            || !(0.0..=1.).contains(&end)
            || iterations == 0
        {
            return None;
        }
        let b = shape.compute_aabb(Transform3::default());
        let radius = b.min.abs().max(b.max.abs()).length();
        if !(angular.length() * radius).is_finite() {
            return None;
        }
        Some(Self {
            shape,
            start,
            d,
            angular,
            target,
            target_position: wide(target.p),
            target_arm: Vec3::ZERO,
            target_angular: Vec3::ZERO,
            target_radius: 0.,
            end,
            iterations: iterations.min(4096),
            mode,
            radius,
            arm: Vec3::ZERO,
        })
    }
    fn bounds(&self) -> Aabb3 {
        if self.target_angular != Vec3::ZERO {
            // A rotating target can expose any of its faces to this path.
            let r = Vec3::splat(self.target_radius + self.target_arm.length());
            return Aabb3::new(-r, r);
        }
        let q = self.target.q.conjugate();
        let start = wide(self.start.p)
            .sub(self.target_position)
            .sub(wide(self.arm));
        let end = start.add(wide(self.d).scale(self.end as f64));
        let bounds = if self.angular == Vec3::ZERO {
            self.shape.compute_aabb(Transform3 {
                p: Vec3::ZERO,
                q: q * self.start.q,
            })
        } else {
            let e = Vec3::splat(self.radius);
            Aabb3::new(-e, e)
        };
        let mut swept = Aabb3::EMPTY;
        for v in [start, end] {
            let center = crate::precision::rotate(q, v);
            let scale = v.x.abs() + v.y.abs() + v.z.abs() + self.radius as f64;
            let pad = EPS as f64 + 16. * f32::EPSILON as f64 * scale;
            let e = DVec3::new(pad, pad, pad);
            swept = swept.union(crate::precision::outward(
                center.add(wide(bounds.min)).sub(e),
                center.add(wide(bounds.max)).add(e),
            ));
        }
        swept
    }
    fn test_face(&self, f: SurfaceTriangle, best: &mut Option<ShapeCastHit3d>) {
        if let Some(h) = self.advance(&f.vertices, None, Some(f))
            && best
                .as_ref()
                .is_none_or(|old| cmp_cast_hit_3d(&h, old).is_lt())
        {
            *best = Some(h)
        }
    }
    fn plane(&self, h: crate::HalfSpace3d) -> Option<ShapeCastHit3d> {
        let shape = convex(self.shape, self.mode)?;
        let n = unit_or(self.target.q.rotate(h.normal), Vec3::Y);
        let angle = self.angular.length();
        let motion = wide(self.d);
        // Only spin transverse to the normal can change support height.
        let radius = if matches!(self.shape,Shape3d::Sphere(s) if s.center==Vec3::ZERO) {
            self.arm.length()
        } else {
            self.radius
        };
        let spin = self.angular.cross(n).length() as f64 * radius as f64;
        let speed = spin - motion.dot(wide(n));
        let mut t = 0.;
        let mut last = None;
        for _ in 0..self.iterations {
            let dq = if angle == 0. {
                Quat::IDENTITY
            } else {
                Quat::from_axis_angle(self.angular.normalize_or_zero(), (angle as f64 * t) as f32)
            };
            let q = dq * self.start.q;
            let arm = dq.rotate(self.arm);
            let v = q.rotate(shape.support(q.inv_rotate(-n))) - n * shape.radius();
            let mut x = wide(self.start.p) + motion * t + wide(arm - self.arm) + wide(v);
            let mut gap = (x - self.target_position).dot(wide(n)) - h.offset as f64;
            if spin == 0. && gap > 0. {
                if speed <= 0. || gap > speed * self.end as f64 {
                    return None;
                }
                // Match the conservative one-ulp rounding used by convex and axial casts.
                let time = gap / speed;
                t = max_f64(time.next_down(), 0.);
                if angle > 0. {
                    // Parallel-axis spin preserves height but moves the witness.
                    let rotation = Quat::from_axis_angle(
                        self.angular.normalize_or_zero(),
                        (angle as f64 * time) as f32,
                    );
                    x += wide(rotation.rotate(arm + v) - (arm + v));
                }
                x += motion * time;
                gap = 0.;
            }
            let y = x - wide(n) * gap;
            if !x.narrow().is_finite() || !y.narrow().is_finite() {
                return None;
            }
            let status = if gap > 0. && (t == 0. || gap > EPS as f64) {
                ShapeCastStatus::IterationCap
            } else if t == 0. && gap < 0. {
                ShapeCastStatus::InitialOverlap
            } else if angle == 0. && self.d == Vec3::ZERO {
                ShapeCastStatus::ZeroMotion
            // A rotating support can switch to another point on a tied face
            // before the selected witness moves away. Keep the cast
            // conservative whenever angular motion is present. The plane
            // advancement above supplies the finite closing bound.
            } else if t == 0. && angle == 0. && n.dot(self.d) > 0. {
                ShapeCastStatus::Separating
            } else {
                ShapeCastStatus::Hit
            };
            last = Some(ShapeCastHit3d {
                fraction: flush_subnormal_f32(narrow_down_f32(t)),
                precise_fraction: t,
                precise_witnesses: [x, y],
                witness_query: x.narrow(),
                witness_target: y.narrow(),
                contact_normal: n,
                surface_normal: n,
                separation: flush_subnormal_f32(gap as f32),
                translation: (angle == 0.).then_some(self.d),
                target_id: 0,
                subshape: 0,
                feature: FeatureId3d::new(11, 0, 0, false),
                status,
                back_face: false,
            });
            if status != ShapeCastStatus::IterationCap {
                return last;
            }
            if speed <= 0. || gap > speed * (self.end as f64 - t) {
                return None;
            }
            t += gap / speed;
        }
        last
    }
    fn advance(
        &self,
        b: &dyn ConvexSupport3d,
        solid: Option<&Shape3d>,
        face: Option<SurfaceTriangle>,
    ) -> Option<ShapeCastHit3d> {
        let a = convex(self.shape, self.mode)?;
        let angle = self.angular.length();
        let target_angle = self.target_angular.length();
        // A centered sphere only sweeps its pivot arm. Keep the full spatial
        // radius for the mesh query bounds, including the sphere itself.
        let angular_radius = |shape: &Shape3d, radius: f32, arm: Vec3| {
            if matches!(shape.baked(), Shape3d::Sphere(s) if s.center == Vec3::ZERO) {
                arm.length()
            } else {
                radius
            }
        };
        let radius = angular_radius(self.shape, self.radius, self.arm);
        let target_radius = solid.map_or(self.target_radius, |shape| {
            angular_radius(shape, self.target_radius, self.target_arm)
        });
        let spin = angle as f64 * radius as f64 + target_angle as f64 * target_radius as f64;
        let motion = wide(self.d);
        let start = wide(self.start.p);
        let offset = self.target_position.sub(start);
        let end = self.end as f64;
        let mut time = 0.0_f64;
        let mut last = None;
        for _ in 0..self.iterations {
            let mut shift = motion.scale(time);
            let mut arm = self.arm;
            let mut qa = Transform3 {
                p: Vec3::ZERO,
                ..self.start
            };
            if angle > 0. && time > 0. {
                let dq = Quat::from_axis_angle(
                    self.angular.normalize_or_zero(),
                    (angle as f64 * time) as f32,
                );
                qa.q = (dq * qa.q).normalize();
                arm = dq.rotate(self.arm);
                shift = shift.add(wide(arm).sub(wide(self.arm)));
            }
            let mut relative = offset.sub(shift);
            let mut target_q = self.target.q;
            if target_angle > 0. && time > 0. {
                let dq = Quat::from_axis_angle(
                    self.target_angular.normalize_or_zero(),
                    (target_angle as f64 * time) as f32,
                );
                relative =
                    relative.add(wide(dq.rotate(self.target_arm)).sub(wide(self.target_arm)));
                target_q = (dq * target_q).normalize();
            }
            let origin = start.add(shift);
            let tb = Transform3 {
                p: relative.narrow(),
                q: target_q,
            };
            // Keep the moving origins separate from the rotated support points.
            let plane = |n: Vec3| {
                let axis = wide(n);
                let near = wide(qa.q.rotate(a.support(qa.q.inv_rotate(-n))));
                let far = wide(tb.q.rotate(b.support(tb.q.inv_rotate(n))));
                let len = (1. + axis.norm2()) * 0.5;
                let lower = near.sub(far).sub(relative).dot(axis)
                    - (a.radius() as f64 + b.radius() as f64) * len;
                (lower, near.narrow(), far.add(relative).narrow())
            };
            let (delta, core_a, core_b) = cast_core(&a, qa, b, tb)?;
            let mut gap = delta.length() - a.radius() - b.radius();
            if !gap.is_finite() {
                return None;
            }
            let mut n = unit_or(delta, unit_or(-self.d, Vec3::Y));
            let mut x = core_a - n * a.radius();
            let mut y = core_b + n * b.radius();
            let mut feature = FeatureId3d::new(8, 0, 0, false);
            let mut unresolved = false;
            if gap <= EPS * 4. {
                let m = if let Some(f) = face {
                    triangle_patch(self.shape, qa, f, tb, EPS * 4., self.mode)
                } else {
                    collide_shapes_3d(self.shape, qa, solid?, tb, EPS * 4., self.mode)
                };
                let speed =
                    |anchor| (-m.normal).dot(self.d + self.angular.cross(arm + world(qa, anchor)));
                // Prefer a short lever arm among equally deep box witnesses.
                // Breaking ties by feature alone can turn a centered impact on
                // a shared vertex into a tipping impulse.
                let centered = face.is_some()
                    && angle == 0.
                    && target_angle == 0.
                    && matches!(self.shape, Shape3d::Box(_));
                let lever = |anchor| (arm + world(qa, anchor)).length_squared();
                if let Some(p) = m.points().iter().min_by(|p, q| {
                    let initial = if time == 0. {
                        (p.separation >= 0.)
                            .cmp(&(q.separation >= 0.))
                            .then_with(|| {
                                speed(p.local_anchor_a).total_cmp(&speed(q.local_anchor_a))
                            })
                    } else {
                        Ordering::Equal
                    };
                    initial
                        .then(p.separation.total_cmp(&q.separation))
                        .then_with(|| {
                            if centered {
                                lever(p.local_anchor_a).total_cmp(&lever(q.local_anchor_a))
                            } else {
                                Ordering::Equal
                            }
                        })
                        .then(p.feature_id.cmp(&q.feature_id))
                }) {
                    x = world(qa, p.local_anchor_a);
                    y = world(tb, p.local_anchor_b);
                    n = -m.normal;
                    feature = p.feature_id;
                    gap = p.separation;
                    // Keep the feature for ordering, but center equal-depth solid
                    // patches with uniform normal velocity. A single terrain triangle
                    // may cover only part of a patch at a shared vertex.
                    if face.is_none()
                        && m.points().len() > 1
                        && self.angular.cross(n) == Vec3::ZERO
                        && self.target_angular.cross(n) == Vec3::ZERO
                    {
                        let mut count = 0.;
                        let mut sum_a = Vec3::ZERO;
                        let mut sum_b = Vec3::ZERO;
                        for point in m.points() {
                            if abs_f32(point.separation - gap) <= 8. * f32::EPSILON {
                                sum_a += point.local_anchor_a;
                                sum_b += point.local_anchor_b;
                                count += 1.;
                            }
                        }
                        if count > 1. {
                            x = world(qa, sum_a * (1. / count));
                            y = world(tb, sum_b * (1. / count));
                        }
                    }
                } else if face.is_some() {
                    return None;
                } else {
                    // A scale-dependent GJK zero is not proof of penetration.
                    // Recover a separating support plane on either body's axes.
                    unresolved = true;
                    for axis in [Vec3::X, Vec3::Y, Vec3::Z] {
                        for dir in [qa.q.rotate(axis), tb.q.rotate(axis)] {
                            for axis in [dir, -dir] {
                                let (lower, near, far) = plane(axis);
                                if lower > max_f64(gap as f64, 4. * EPS as f64) {
                                    n = axis;
                                    gap = lower as f32;
                                    x = near - n * a.radius();
                                    y = far + n * b.radius();
                                    unresolved = false;
                                }
                            }
                        }
                    }
                }
            }
            let back = face.is_some_and(|f| tb.q.rotate(f.normal).dot(n) < 0.);
            let surface = face.map_or(n, |f| {
                let r = tb.q.rotate(f.normal);
                if back { -r } else { r }
            });
            let status = if unresolved
                || gap > EPS * 4.
                || (time == 0.
                    && gap > 8. * f32::EPSILON
                    && angle == 0.
                    && self.d != Vec3::ZERO
                    && plane(n).0 > 0.)
            {
                ShapeCastStatus::IterationCap
            } else if time == 0. && gap < 0. {
                ShapeCastStatus::InitialOverlap
            } else if angle == 0. && target_angle == 0. && self.d == Vec3::ZERO {
                ShapeCastStatus::ZeroMotion
            } else if time == 0.
                && n.dot(
                    self.d + self.angular.cross(arm + x)
                        - self.target_angular.cross(y - tb.p + self.target_arm),
                ) > 0.
            {
                ShapeCastStatus::Separating
            } else {
                ShapeCastStatus::Hit
            };
            let hit = ShapeCastHit3d {
                target_id: 0,
                translation: (angle == 0.).then_some(self.d),
                fraction: flush_subnormal_f32(narrow_down_f32(time)),
                precise_fraction: time,
                precise_witnesses: [origin.add(wide(x)), origin.add(wide(y))],
                witness_query: origin.add(wide(x)).narrow(),
                witness_target: origin.add(wide(y)).narrow(),
                contact_normal: n.flush_subnormal(),
                surface_normal: surface.flush_subnormal(),
                separation: flush_subnormal_f32(gap),
                subshape: face.map_or(0, |f| f.id),
                feature,
                status,
                back_face: back,
            };
            if !hit.witness_query.is_finite()
                || !hit.witness_target.is_finite()
                || !gap.is_finite()
                || !n.is_finite()
            {
                return None;
            }
            if status != ShapeCastStatus::IterationCap {
                return Some(hit);
            }
            last = Some(hit);
            let lower = plane(n).0;
            if unresolved || lower <= 0. {
                break;
            }
            let speed = spin * (1. + wide(n).norm2()) * 0.5 - motion.dot(wide(n));
            if speed <= 0. || time >= end || lower > (end - time) * speed + EPS as f64 {
                return None;
            }
            let next = min_f64((time + lower / speed).next_down(), end);
            if next <= time {
                break;
            }
            time = next;
        }
        last
    }
}

/// Projects onto the nearest boundary. Triangle soups are two-sided with no interior.
pub fn project_point_3d(
    shape: &Shape3d,
    tf: Transform3,
    point: Vec3,
    _mode: SimdMode,
) -> PointProjection3d {
    if !valid_tf(tf) || !point.is_finite() || shape.validate().is_err() {
        return PointProjection3d::invalid();
    }
    let p = local(tf, point);
    let inside = point_in_shape_3d(shape, tf, point);
    let rounded = |q: Vec3, r: f32, fallback: Vec3| {
        let n = unit_or(p - q, fallback);
        (q + n * r, n)
    };
    let (q, n) = match shape {
        Shape3d::HalfSpace(h) => (p - h.normal * (p.dot(h.normal) - h.offset), h.normal),
        Shape3d::TaperedCapsule(c) => {
            let (x, n, _) = c.project(p);
            (x, n)
        }
        Shape3d::Sphere(s) => rounded(s.center, s.radius, Vec3::Y),
        Shape3d::Capsule(c) => rounded(
            segment_point(c.a, c.b, p),
            c.radius,
            crate::perpendicular(c.b - c.a),
        ),
        Shape3d::Box(b) => {
            let h = b.half_extents;
            let q = p.min(h).max(-h);
            let v = h - p.abs();
            let axis = if v.x <= v.y && v.x <= v.z {
                Vec3::X
            } else if v.y <= v.z {
                Vec3::Y
            } else {
                Vec3::Z
            };
            let n = if axis.dot(p) < 0. { -axis } else { axis };
            if inside {
                (p + n * axis.dot(v), n)
            } else {
                (q, unit_or(p - q, n))
            }
        }
        Shape3d::Cylinder(c) => {
            let radial = Vec3::new(p.x, 0., p.z);
            let axis = unit_or(radial, Vec3::X);
            let side = c.radius - radial.length();
            let cap = c.half_height - abs_f32(p.y);
            let up = if p.y < 0. { -Vec3::Y } else { Vec3::Y };
            if inside {
                if cap <= side {
                    (p + up * cap, up)
                } else {
                    (p + axis * side, axis)
                }
            } else {
                let q = axis * min_f32(radial.length(), c.radius)
                    + Vec3::Y * clamp_f32(p.y, -c.half_height, c.half_height);
                (q, unit_or(p - q, axis))
            }
        }
        Shape3d::ConvexHull(h) => {
            let mut best = (f32::NEG_INFINITY, 0, Vec3::Y);
            for (i, plane) in h.planes().iter().enumerate() {
                let d = plane.separation(p);
                if d > best.0 {
                    best = (d, i, plane.normal)
                }
            }
            let (d, i, n) = best;
            if d <= 0. || crate::query::in_face(h, i, p) {
                (p + n * (h.radius() - d), n)
            } else {
                let mut closest = p;
                let mut dist = f32::INFINITY;
                for (a, b) in crate::query::hull_edges(h) {
                    let q = segment_point(a, b, p);
                    let d = (q - p).length_squared();
                    if d < dist {
                        dist = d;
                        closest = q
                    }
                }
                rounded(closest, h.radius(), n)
            }
        }
        Shape3d::Scaled(s) => return project_point_3d(s.shape(), tf, point, _mode),
        Shape3d::TriMesh(_) | Shape3d::HeightField(_) | Shape3d::Voxels(_) => {
            let p = crate::precision::rotate(tf.q.conjugate(), wide(point).sub(wide(tf.p)));
            let mut best = (f64::INFINITY, p, Vec3::Y);
            let mut subshape = 0;
            let mut project = |f: SurfaceTriangle| {
                let [a, b, c] = f.vertices.map(wide);
                let edges = [(a, b), (b, c), (c, a)];
                let n = crate::trimesh::area_vector(f.vertices);
                let mut test = |q: DVec3| {
                    let delta = p.sub(q);
                    let d = delta.norm2();
                    if (d, f.id) < (best.0, subshape) {
                        best = (d, q, if d == 0. { f.normal } else { delta.unit() });
                        subshape = f.id;
                    }
                };
                // The face Voronoi region is the intersection of the three inward
                // half-spaces. Outside it, minimize over the closed boundary.
                if n.norm2() > 0.
                    && edges
                        .iter()
                        .all(|&(u, v)| v.sub(u).cross(p.sub(u)).dot(n) >= 0.)
                {
                    test(p.sub(n.scale(p.sub(a).dot(n) / n.norm2())));
                } else {
                    for (u, v) in edges {
                        test(crate::precision::closest_segment(u, v, p));
                    }
                }
            };
            match shape {
                Shape3d::TriMesh(m) => {
                    for i in 0..m.indices().len() {
                        project(m.face(i))
                    }
                }
                Shape3d::HeightField(h) => h.visit(h.local_aabb(), _mode, project),
                Shape3d::Voxels(v) => v.visit(v.local_aabb(), _mode, project),
                _ => (),
            }
            let distance = crate::precision::sqrt(best.0) as f32;
            let point = crate::precision::rotate(tf.q, best.1)
                .add(wide(tf.p))
                .narrow();
            if !point.is_finite() || !distance.is_finite() {
                return PointProjection3d::invalid();
            }
            return PointProjection3d {
                point,
                normal: unit_or(tf.q.rotate(best.2), Vec3::Y),
                distance: flush_subnormal_f32(distance),
                inside: false,
                subshape,
            };
        }
    };
    let distance = (q - p).length();
    let q = world(tf, q);
    if !q.is_finite() || !distance.is_finite() {
        return PointProjection3d::invalid();
    }
    PointProjection3d {
        point: q.flush_subnormal(),
        normal: unit_or(tf.q.rotate(n), Vec3::Y),
        distance: flush_subnormal_f32(distance),
        inside,
        subshape: 0,
    }
}

/// Visit each primitive in a relative compound sweep. Translation is the
/// difference of COM displacements. Both arms run from COM to shape origin.
#[allow(clippy::too_many_arguments)]
pub fn visit_pivot_hits_3d(
    a: &Shape3d,
    ta: Transform3,
    d: Vec3,
    angular: Vec3,
    arm: Vec3,
    b: &Shape3d,
    tb: Transform3,
    target_angular: Vec3,
    target_arm: Vec3,
    end: f32,
    mode: SimdMode,
    emit: impl FnMut(ShapeCastHit3d),
) {
    let b = b.baked();
    if b.validate().is_err() {
        return;
    }
    let Some(mut motion) = Motion::new(a, ta, d, angular, tb, end, 128, mode) else {
        return;
    };
    if angular != Vec3::ZERO {
        motion.arm = arm;
        motion.radius += arm.length();
    }
    if target_angular != Vec3::ZERO {
        motion.target_arm = target_arm;
        motion.target_angular = target_angular;
        if matches!(b, Shape3d::HalfSpace(_)) {
            if target_angular.length().is_finite() && motion.radius.is_finite() {
                motion.visit(b, emit);
            }
            return;
        }
        let bounds = b.compute_aabb(Transform3::default());
        motion.target_radius =
            bounds.min.abs().max(bounds.max.abs()).length() + target_arm.length();
        if !(target_angular.length() * motion.target_radius).is_finite() {
            return;
        }
    }
    if motion.radius.is_finite() {
        motion.visit(b, emit);
    }
}

/// Sweep with an exact target translation in query-relative coordinates. Each
/// advancement sample subtracts the motion in double precision before GJK.
#[allow(clippy::too_many_arguments)]
pub fn visit_wide_cast_hits_3d(
    a: &Shape3d,
    ta: Transform3,
    d: Vec3,
    angular: Vec3,
    b: &Shape3d,
    target: DVec3,
    q: Quat,
    mode: SimdMode,
    emit: impl FnMut(ShapeCastHit3d),
) {
    let b = b.baked();
    if b.validate().is_err() {
        return;
    }
    let Some(mut motion) = Motion::new(
        a,
        ta,
        d,
        angular,
        Transform3 {
            p: target.narrow(),
            q,
        },
        1.,
        64,
        mode,
    ) else {
        return;
    };
    motion.target_position = target;
    motion.visit(b, emit);
}
