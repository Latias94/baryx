//! Bounded conservative advancement, geometric projections and moving-query contacts.
use crate::precision::{Vector64, rotate, sqrt, wide};
use crate::{
    BackFaceMode, Box3d, FeatureId3d, HeightField3d, Manifold3d, Shape3d, ShapeQueryOptions3d,
    gjk::{ConvexSupport3d, InflatedSupport, cast_core, convex},
    manifold::{collide_shapes_3d, collide_shapes_3d_with_options, triangle_patch_with_options},
    precision::closest_segment,
    trimesh::SurfaceTriangle,
    unit_or, valid_tf, world,
};
use alloc::vec::Vec;
use baryx_foundation::{
    math::{
        Aabb3, DVec3, Quat, Transform3, Vec3, abs_f32, abs_f64, clamp_f64, flush_subnormal_f32,
        max_f64, min_f64, narrow_down_f32, narrow_up_f32,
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
    /// Solid containment including occupied voxel cells.
    pub is_inside: bool,
    /// Hull face index, or 0x10000 + half-edge index, or 0x20000 + vertex index.
    /// Triangle surfaces use the original ordinal.
    pub feature_id: FeatureId3d,
    /// Compacted mesh index or packed terrain triangle ordinal.
    pub triangle_index: Option<u32>,
    /// Original triangle ordinal, terrain ID or compound child slot.
    pub subshape_id: u32,
}
impl PointProjection3d {
    /// Signed boundary distance, negative in the solid interior.
    pub fn signed_distance(&self) -> f32 {
        if self.is_inside && self.distance != 0.0 {
            -self.distance
        } else {
            self.distance
        }
    }
    fn invalid() -> Self {
        Self {
            point: Vec3::ZERO,
            distance: f32::INFINITY,
            inside: false,
            normal: Vec3::ZERO,
            subshape: 0,
            is_inside: false,
            feature_id: FeatureId3d(0),
            triangle_index: None,
            subshape_id: 0,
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
    // Skip dummy `+-f32::MAX` cap planes so uncapped solves avoid 6.5x wasted O(N^3) work.
    const UNBOUNDED_CAP: f32 = f32::MAX * 0.5;
    let mut stack_buf = [(DVec3::ZERO, 0.0_f64); 64];
    let mut heap_buf: Vec<(DVec3, f64)> = Vec::new();
    let mut stack_len = 0usize;
    let mut push_plane = |normal: Vec3, offset: f32| {
        let n = wide(normal);
        let scale = max_f64(n.x.abs(), max_f64(n.y.abs(), n.z.abs()));
        if scale <= 0.0 {
            return;
        }
        let item = (n.scale(1.0 / scale), offset as f64 / scale);
        if heap_buf.is_empty() && stack_len < stack_buf.len() {
            stack_buf[stack_len] = item;
            stack_len += 1;
        } else {
            if heap_buf.is_empty() {
                heap_buf.extend_from_slice(&stack_buf[..stack_len]);
            }
            heap_buf.push(item);
        }
    };
    for &p in planes {
        push_plane(p.normal, p.offset);
    }
    for (n, c) in [(Vec3::X, cap.x), (Vec3::Y, cap.y), (Vec3::Z, cap.z)] {
        if c < UNBOUNDED_CAP {
            push_plane(n, -c);
            push_plane(-n, -c);
        }
    }
    let all: &[(DVec3, f64)] = if heap_buf.is_empty() {
        &stack_buf[..stack_len]
    } else {
        &heap_buf
    };
    let input = wide(velocity);
    if all.iter().all(|&(n, o)| n.dot(input) >= o) {
        return velocity.min(cap).max(-cap).flush_subnormal();
    }
    let mut best = DVec3::ZERO;
    let mut cost = f64::INFINITY;
    let mut consider = |mut v: DVec3| {
        if !v.is_finite() {
            return;
        }
        // Allow only dot-product roundoff, repair in wide precision (up to 2 passes),
        // then strictly re-verify every earlier constraint so nudging cannot violate one.
        for _pass in 0..2 {
            let mut repaired = false;
            for &(n, o) in all {
                let deficit = o - n.dot(v);
                if deficit > 0.0 {
                    let magnitude =
                        o.abs() + (n.x * v.x).abs() + (n.y * v.y).abs() + (n.z * v.z).abs();
                    if deficit > 32.0 * f64::EPSILON * magnitude {
                        return;
                    }
                    v = v.add(n.scale(deficit / n.norm2()));
                    repaired = true;
                }
            }
            if !repaired {
                break;
            }
        }
        for &(n, o) in all {
            let deficit = o - n.dot(v);
            let magnitude = o.abs() + (n.x * v.x).abs() + (n.y * v.y).abs() + (n.z * v.z).abs();
            if deficit > 32.0 * f64::EPSILON * magnitude {
                return;
            }
        }
        let d = v.sub(input).norm2();
        if d < cost {
            best = v;
            cost = d;
        }
    };
    for (i, &(n, h)) in all.iter().enumerate() {
        // Build the tangent component directly to avoid cancellation near rest.
        let tangent = n.cross(input.cross(n));
        consider(tangent.add(n.scale(h)).scale(1.0 / n.norm2()));
        for (j, &(m, k)) in all[..i].iter().enumerate() {
            let line = n.cross(m);
            let denom = line.norm2();
            if denom == 0.0 {
                continue;
            }
            // The intersection line's point nearest zero, plus the free velocity along it.
            let rhs = m.cross(line).scale(h).add(line.cross(n).scale(k));
            consider(rhs.add(line.scale(line.dot(input))).scale(1.0 / denom));
            for &(l, r) in &all[..j] {
                let det = line.dot(l);
                if det != 0.0 {
                    consider(
                        m.cross(l)
                            .scale(h)
                            .add(l.cross(n).scale(k))
                            .add(line.scale(r))
                            .scale(1.0 / det),
                    );
                }
            }
        }
    }
    if !cost.is_finite() {
        return Vec3::ZERO;
    }
    // Nearest rounding can put a boundary solution just outside a wall.
    // Search the immediate f32 rounding cell, then small inward ULP nudges if needed.
    let feasible = |v: Vec3| {
        v.x.abs() <= cap.x
            && v.y.abs() <= cap.y
            && v.z.abs() <= cap.z
            && all.iter().all(|&(n, o)| n.dot(wide(v)) >= o)
    };
    let rounded = best.narrow().min(cap).max(-cap).flush_subnormal();
    if feasible(rounded) {
        return rounded;
    }
    let search_cell = |center: DVec3| -> Option<Vec3> {
        let ends = |x| [narrow_down_f32(x), narrow_up_f32(x)];
        let mut best_v = None;
        let mut error = f64::INFINITY;
        for x in ends(center.x) {
            for y in ends(center.y) {
                for z in ends(center.z) {
                    let v = Vec3::new(x, y, z).flush_subnormal();
                    let diff = wide(v).sub(best).norm2();
                    if diff < error && feasible(v) {
                        best_v = Some(v);
                        error = diff;
                    }
                }
            }
        }
        best_v
    };
    if let Some(v) = search_cell(best) {
        return v;
    }
    // Nudge slightly inward along violated constraint normals in increasing f32 ULP steps.
    let ulp = max_f64(
        1.0e-7,
        max_f64(best.x.abs(), max_f64(best.y.abs(), best.z.abs())) * f32::EPSILON as f64,
    );
    let mut probe = best;
    for step in [1.0, 2.0, 4.0, 8.0] {
        let mut push = DVec3::ZERO;
        for &(n, o) in all {
            if n.dot(probe) < o + step * ulp {
                push = push.add(n.scale(1.0 / sqrt(n.norm2())));
            }
        }
        let plen = sqrt(push.norm2());
        if plen > 0.0 {
            probe = best.add(push.scale(step * ulp / plen));
            if let Some(v) = search_cell(probe) {
                return v;
            }
        }
    }
    if feasible(Vec3::ZERO) {
        Vec3::ZERO
    } else {
        rounded
    }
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
/// Linear convex cast against a solid or a triangle surface honoring `options`.
#[allow(clippy::too_many_arguments)]
pub fn cast_shape_3d_with_options(
    a: &Shape3d,
    ta: Transform3,
    d: Vec3,
    b: &Shape3d,
    tb: Transform3,
    max_fraction: f32,
    options: ShapeQueryOptions3d,
    mode: SimdMode,
) -> Option<ShapeCastHit3d> {
    let mut best = None;
    visit_cast_hits_3d_with_options(
        a,
        ta,
        d,
        Vec3::ZERO,
        b,
        tb,
        max_fraction,
        64,
        options,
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
    visit_cast_hits_3d_with_options(
        a,
        ta,
        d,
        angular,
        b,
        tb,
        max_fraction,
        max_iterations,
        ShapeQueryOptions3d::default(),
        mode,
        emit,
    )
}
/// Visit every candidate primitive honoring `options` (`back_face_mode`, `extra_convex_radius`,
/// and `active_edge_movement_direction`).
#[allow(clippy::too_many_arguments)]
pub fn visit_cast_hits_3d_with_options(
    a: &Shape3d,
    ta: Transform3,
    d: Vec3,
    angular: Vec3,
    b: &Shape3d,
    tb: Transform3,
    max_fraction: f32,
    max_iterations: u32,
    options: ShapeQueryOptions3d,
    mode: SimdMode,
    emit: impl FnMut(ShapeCastHit3d),
) {
    let b = b.baked();
    if b.validate().is_err() {
        return;
    }
    let Some(motion) = Motion::new_with_options(
        a,
        ta,
        d,
        angular,
        tb,
        max_fraction,
        max_iterations,
        options,
        mode,
    ) else {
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
            if best
                .as_ref()
                .is_none_or(|old| cmp_cast_hit_3d(&hit, old).is_lt())
            {
                best = Some(hit)
            }
        },
    );
    best
}
// A sphere sweeps only its center. The cross product includes the exact
// perpendicular lever arm without dividing by a possibly tiny angular speed.
fn angular_speed(shape: &Shape3d, pose: Transform3, omega: Vec3, arm: Vec3, radius: f32) -> f64 {
    if let Shape3d::Sphere(s) = shape.baked() {
        wide(omega)
            .cross(wide(arm) + rotate(pose.q, wide(s.center)))
            .length()
    } else {
        wide(omega).length() * f64::from(radius)
    }
}
impl Motion<'_> {
    fn visit(&self, b: &Shape3d, mut emit: impl FnMut(ShapeCastHit3d)) {
        let mode = self.mode;
        let default_bf = match b {
            Shape3d::HeightField(h) => h.back_face_mode(),
            Shape3d::Voxels(v) => v.back_face_mode(),
            Shape3d::TriMesh(m) => m.back_face_mode(),
            _ => BackFaceMode::CollideWithBackFaces,
        };
        let bf_mode = self.options.back_face_mode.unwrap_or(default_bf);
        let face = |f: SurfaceTriangle| {
            if let Some(hit) = self.advance(&f.vertices, None, Some(f), bf_mode) {
                emit(hit)
            }
        };
        match b {
            Shape3d::Empty(_) => {}
            Shape3d::HalfSpace(h) => {
                if let Some(hit) = self.plane(*h) {
                    emit(hit)
                }
            }
            Shape3d::HeightField(h) => h.visit(self.bounds(), mode, face),
            Shape3d::Voxels(v) => v.visit(self.bounds(), mode, face),
            Shape3d::TriMesh(m) => m.visit_packets(self.bounds(), mode, false, None, face),
            Shape3d::Box(cube)
                if self.angular == Vec3::ZERO && self.target_angular == Vec3::ZERO =>
            {
                if let Some(sweep) = LinearRoundedBoxSweep3d::new_with_extra(
                    self.shape,
                    self.start,
                    self.d,
                    self.options.extra_convex_radius,
                ) && let Some(hit) =
                    sweep.cast_box(*cube, self.target_position, self.target.q, self.end as f64)
                {
                    if let Some(hit) = hit {
                        emit(hit);
                    }
                    return;
                }
                if let Some(target) = convex(b, mode)
                    && let Some(hit) = self.advance(&target, Some(b), None, bf_mode)
                {
                    emit(hit);
                }
            }
            _ => {
                if let Some(target) = convex(b, mode)
                    && let Some(hit) = self.advance(&target, Some(b), None, bf_mode)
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
    let bf = hf.back_face_mode();
    hf.visit(motion.bounds(), mode, |f| {
        motion.test_face(f, bf, &mut best)
    });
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
    let bf = grid.back_face_mode();
    grid.visit(motion.bounds(), mode, |f| {
        motion.test_face(f, bf, &mut best)
    });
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
    options: ShapeQueryOptions3d,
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
        Self::new_with_options(
            shape,
            start,
            d,
            angular,
            target,
            end,
            iterations,
            ShapeQueryOptions3d::default(),
            mode,
        )
    }
    #[allow(clippy::too_many_arguments)]
    fn new_with_options(
        shape: &'a Shape3d,
        start: Transform3,
        d: Vec3,
        angular: Vec3,
        target: Transform3,
        end: f32,
        iterations: u32,
        options: ShapeQueryOptions3d,
        mode: SimdMode,
    ) -> Option<Self> {
        let shape = shape.baked();
        let extra = options.extra_convex_radius;
        if matches!(shape, Shape3d::HalfSpace(_) | Shape3d::Empty(_))
            || shape.is_concave()
            || shape.validate().is_err()
            || !valid_tf(start)
            || !valid_tf(target)
            || !d.is_finite()
            || !angular.is_finite()
            || !extra.is_finite()
            || extra < 0.0
            || !(0.0..=1.).contains(&end)
            || iterations == 0
        {
            return None;
        }
        let b = shape.compute_aabb(Transform3::default());
        let radius = b.min.abs().max(b.max.abs()).length() + extra;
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
            options,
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
        let extra = Vec3::splat(self.options.extra_convex_radius);
        let bounds = if self.angular == Vec3::ZERO {
            let b = self.shape.compute_aabb(Transform3 {
                p: Vec3::ZERO,
                q: q * self.start.q,
            });
            Aabb3::new(b.min - extra, b.max + extra)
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
    fn test_face(
        &self,
        f: SurfaceTriangle,
        back_face_mode: BackFaceMode,
        best: &mut Option<ShapeCastHit3d>,
    ) {
        if let Some(h) = self.advance(&f.vertices, None, Some(f), back_face_mode)
            && best
                .as_ref()
                .is_none_or(|old| cmp_cast_hit_3d(&h, old).is_lt())
        {
            *best = Some(h)
        }
    }
    fn plane(&self, h: crate::HalfSpace3d) -> Option<ShapeCastHit3d> {
        let shape = InflatedSupport {
            inner: convex(self.shape, self.mode)?,
            extra: self.options.extra_convex_radius,
        };
        let initial_n = unit_or(self.target.q.rotate(h.normal), Vec3::Y);
        let angle = self.angular.length();
        let target_angle = self.target_angular.length();
        let motion = wide(self.d);
        // In the target pivot frame the arm and plane normal co-rotate, so
        // their dot product is invariant even when the plane origin moves.
        let pivot = self.target_position - wide(self.target_arm);
        let offset = f64::from(h.offset) + wide(self.target_arm).dot(wide(initial_n));
        let spin = angular_speed(self.shape, self.start, self.angular, self.arm, self.radius);
        let speed = if target_angle == 0.0 {
            let transverse = wide(self.angular).cross(wide(initial_n)).length();
            let projected = if angle > 0.0 {
                spin * transverse / wide(self.angular).length()
            } else {
                0.0
            };
            projected - motion.dot(wide(initial_n))
        } else {
            // Bound the normal derivative against every possible query point.
            let start = wide(self.start.p) - wide(self.arm) - pivot;
            let reach = max_f64(
                start.length(),
                (start + motion * f64::from(self.end)).length(),
            ) + f64::from(self.radius);
            spin + motion.length()
                + wide(self.target_angular).cross(wide(initial_n)).length() * reach
        };
        let mut t = 0.;
        let mut last = None;
        for _ in 0..self.iterations {
            let dq = if angle == 0. {
                Quat::IDENTITY
            } else {
                Quat::from_axis_angle(self.angular.normalize_or_zero(), (angle as f64 * t) as f32)
            };
            let n = if target_angle > 0.0 && t > 0.0 {
                let rot = Quat::from_axis_angle(
                    self.target_angular.normalize_or_zero(),
                    (f64::from(target_angle) * t) as f32,
                );
                unit_or(rot.rotate(initial_n), initial_n)
            } else {
                initial_n
            };
            let q = dq * self.start.q;
            let arm = dq.rotate(self.arm);
            let v = q.rotate(shape.support(q.inv_rotate(-n))) - n * shape.radius();
            let mut x = wide(self.start.p) + motion * t + wide(arm - self.arm) + wide(v);
            let mut gap = (x - pivot).dot(wide(n)) - offset;
            if target_angle == 0. && (spin == 0. || self.angular.cross(n) == Vec3::ZERO) && gap > 0.
            {
                if speed <= 0. || gap > speed * self.end as f64 {
                    return None;
                }
                // Match the conservative one-ulp rounding used by convex and axial casts.
                let time = gap / speed;
                t = max_f64(time.next_down(), 0.);
                if spin > 0. {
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
            } else if angle == 0. && target_angle == 0. && self.d == Vec3::ZERO {
                ShapeCastStatus::ZeroMotion
            // A rotating support can switch to another point on a tied face
            // before the selected witness moves away. Keep the cast
            // conservative whenever angular motion is present. The plane
            // advancement above supplies the finite closing bound.
            } else if t == 0. && angle == 0. && target_angle == 0. && n.dot(self.d) > 0. {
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
                translation: (angle == 0. && target_angle == 0.).then_some(self.d),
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
        back_face_mode: BackFaceMode,
    ) -> Option<ShapeCastHit3d> {
        if let Some(f) = face {
            if !f.normal.is_finite() || f.normal == Vec3::ZERO {
                return None;
            }
            // Use the same geometric validity criterion for both windings.
            // Back-face culling is a directional test, independent of area.
            let area2 = crate::trimesh::area_vector(f.vertices).norm2();
            if !area2.is_finite() || area2 == 0. {
                return None;
            }
        }
        let a = InflatedSupport {
            inner: convex(self.shape, self.mode)?,
            extra: self.options.extra_convex_radius,
        };
        let angle = self.angular.length();
        let target_angle = self.target_angular.length();
        let spin = angular_speed(self.shape, self.start, self.angular, self.arm, self.radius)
            + solid.map_or(
                f64::from(target_angle) * f64::from(self.target_radius),
                |shape| {
                    angular_speed(
                        shape,
                        self.target,
                        self.target_angular,
                        self.target_arm,
                        self.target_radius,
                    )
                },
            );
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
            let mut n = unit_or(delta, unit_or(qa.p - tb.p, Vec3::Y));
            let mut x = core_a - n * a.radius();
            let mut y = core_b + n * b.radius();
            let mut feature = FeatureId3d::new(8, 0, 0, false);
            let mut unresolved = false;
            if gap <= EPS * 4. {
                let m = if let Some(f) = face {
                    triangle_patch_with_options(
                        self.shape,
                        qa,
                        f,
                        tb,
                        EPS * 4.,
                        self.mode,
                        back_face_mode,
                        self.options.active_edge_movement_direction,
                        self.options.extra_convex_radius,
                    )
                } else {
                    collide_shapes_3d_with_options(
                        self.shape,
                        qa,
                        solid?,
                        tb,
                        EPS * 4.,
                        self.options,
                        self.mode,
                    )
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
                    // Recover a separating support plane on either body's axes; if still
                    // overlapping, resolve the true geometric MTD normal (never `-self.d`).
                    unresolved = true;
                    let mut best_overlap_lower = f64::NEG_INFINITY;
                    let mut best_overlap_axis = n;
                    let mut best_overlap_near = core_a;
                    let mut best_overlap_far = core_b;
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
                                } else if lower > best_overlap_lower {
                                    best_overlap_lower = lower;
                                    best_overlap_axis = axis;
                                    best_overlap_near = near;
                                    best_overlap_far = far;
                                }
                            }
                        }
                    }
                    if unresolved {
                        let epa_m = crate::gjk::collide_convex_gjk_epa(&a, qa, b, tb, f32::MAX);
                        if let Some(p) = epa_m.points().first()
                            && epa_m.normal != Vec3::ZERO
                            && epa_m.normal.is_finite()
                        {
                            n = -epa_m.normal;
                            gap = p.separation;
                            x = world(qa, p.local_anchor_a);
                            y = world(tb, p.local_anchor_b);
                            unresolved = false;
                        } else if best_overlap_lower.is_finite() {
                            n = best_overlap_axis;
                            gap = best_overlap_lower as f32;
                            x = best_overlap_near - n * a.radius();
                            y = best_overlap_far + n * b.radius();
                        }
                    }
                }
            }
            let back = face.is_some_and(|f| tb.q.rotate(f.normal).dot(n) < -1.0e-5);
            if back && back_face_mode == BackFaceMode::IgnoreBackFaces {
                return None;
            }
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
                translation: (angle == 0. && target_angle == 0.).then_some(self.d),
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

/// Fallible boundary projection. Empty shapes and invalid queries have no result.
pub fn try_project_point_3d(
    shape: &Shape3d,
    tf: Transform3,
    point: Vec3,
    mode: SimdMode,
) -> Option<PointProjection3d> {
    let hit = project_point_3d(shape, tf, point, mode);
    hit.distance.is_finite().then_some(hit)
}
/// Unsigned distance to the closest boundary, including from inside a solid.
pub fn distance_to_point_3d(
    shape: &Shape3d,
    tf: Transform3,
    point: Vec3,
    mode: SimdMode,
) -> Option<f32> {
    Some(try_project_point_3d(shape, tf, point, mode)?.distance)
}
/// Projects onto the nearest boundary. Triangle soups are two-sided with no interior.
pub fn project_point_3d(
    shape: &Shape3d,
    tf: Transform3,
    point: Vec3,
    mode: SimdMode,
) -> PointProjection3d {
    project_point_bounded_3d(shape, tf, point, f32::INFINITY, mode)
}
/// Projects onto the nearest boundary within `max_distance` using best-first QBVH/BVH pruning
/// on concave meshes, heightfields, and voxel grids (steady-state zero allocations).
/// Returns an invalid projection (`distance == f32::INFINITY`) if nothing lies within `max_distance`.
pub fn project_point_bounded_3d(
    shape: &Shape3d,
    tf: Transform3,
    point: Vec3,
    max_distance: f32,
    mode: SimdMode,
) -> PointProjection3d {
    if max_distance.is_nan() || max_distance < 0. {
        return PointProjection3d::invalid();
    }
    let limit = (max_distance as f64 * max_distance as f64).next_up();
    project_precise(shape, tf, point, limit, mode)
        .map_or_else(PointProjection3d::invalid, |(h, _)| h)
}

// Keep the squared distance through both levels of scene traversal.
pub(crate) fn project_precise(
    shape: &Shape3d,
    tf: Transform3,
    point: Vec3,
    max_d2: f64,
    mode: SimdMode,
) -> Option<(PointProjection3d, f64)> {
    if !valid_tf(tf) || !point.is_finite() || shape.validate().is_err() {
        return None;
    }
    let p = rotate(tf.q.conjugate(), wide(point) - wide(tf.p));
    let rounded = |q: DVec3, r: f32, fallback: Vec3| {
        let delta = p - q;
        let n = if delta.norm2() > 0. {
            delta.normalize_or_zero()
        } else {
            wide(fallback)
        };
        (
            q + n * r as f64,
            n.narrow(),
            delta.norm2() <= r as f64 * r as f64,
        )
    };
    let mut feature_id = FeatureId3d(0);
    let (q, n, inside) = match shape {
        Shape3d::Empty(_) => return None,
        Shape3d::HalfSpace(h) => {
            let n = wide(h.normal);
            let gap = p.dot(n) - h.offset as f64;
            (p - n * (gap / n.norm2()), h.normal, gap <= 0.)
        }
        Shape3d::TaperedCapsule(c) => c.project_wide(p),
        Shape3d::TaperedCylinder(c) => c.project_wide(p),
        Shape3d::Sphere(s) => rounded(wide(s.center), s.radius, Vec3::Y),
        Shape3d::Capsule(c) => rounded(
            closest_segment(wide(c.a), wide(c.b), p),
            c.radius,
            crate::perpendicular(c.b - c.a),
        ),
        Shape3d::Box(b) => {
            let h = wide(b.half_extents);
            let q = p.min(h).max(-h);
            let v = h - p.abs();
            let inside = q == p;
            let axis = if v.x <= v.y && v.x <= v.z {
                DVec3::X
            } else if v.y <= v.z {
                DVec3::Y
            } else {
                DVec3::Z
            };
            let n = if axis.dot(p) < 0. { -axis } else { axis };
            let mut mask = 0;
            for (idx, a) in [DVec3::X, DVec3::Y, DVec3::Z].into_iter().enumerate() {
                if (inside && axis == a) || (!inside && v.dot(a) <= 0.) {
                    mask |= 1 << (2 * idx + usize::from(a.dot(p) > 0.));
                }
            }
            feature_id = FeatureId3d(mask);
            if inside {
                (p + n * axis.dot(v), n.narrow(), true)
            } else {
                (q, (p - q).unit(), false)
            }
        }
        Shape3d::Cylinder(c) => {
            let radial = DVec3::new(p.x, 0., p.z);
            let axis = if radial.norm2() > 0. {
                radial.normalize_or_zero()
            } else {
                DVec3::X
            };
            let side = c.radius as f64 - radial.length();
            let cap = c.half_height as f64 - abs_f64(p.y);
            let inside = side >= 0. && cap >= 0.;
            let up = if p.y < 0. { -DVec3::Y } else { DVec3::Y };
            if inside {
                if cap <= side {
                    (p + up * cap, up.narrow(), true)
                } else {
                    (p + axis * side, axis.narrow(), true)
                }
            } else {
                let q = axis * min_f64(radial.length(), c.radius as f64)
                    + DVec3::Y * clamp_f64(p.y, -c.half_height as f64, c.half_height as f64);
                (q, (p - q).unit(), false)
            }
        }
        Shape3d::ConvexHull(h) => {
            let mut best = (f64::NEG_INFINITY, 0, Vec3::Y);
            for (i, plane) in h.planes().iter().enumerate() {
                let d = wide(plane.normal).dot(p) - plane.offset as f64;
                if d > best.0 {
                    best = (d, i, plane.normal)
                }
            }
            let (d, i, n) = best;
            feature_id = FeatureId3d(i as u32);
            if d <= 0. || crate::query::in_face(h, i, p.narrow()) {
                (
                    p + wide(n) * (h.radius() as f64 - d),
                    n,
                    d <= h.radius() as f64,
                )
            } else {
                let mut closest = p;
                let mut dist = f64::INFINITY;
                for (k, e) in h.half_edges().iter().enumerate() {
                    if k > e.twin as usize {
                        continue;
                    }
                    let end = h.half_edges()[e.twin as usize].origin;
                    let a = h.vertices()[e.origin as usize];
                    let b = h.vertices()[end as usize];
                    let (a, b) = (wide(a), wide(b));
                    let q = closest_segment(a, b, p);
                    let d = (q - p).length_squared();
                    if d < dist {
                        dist = d;
                        feature_id = FeatureId3d(if q == a {
                            0x20000 + e.origin as u32
                        } else if q == b {
                            0x20000 + end as u32
                        } else {
                            0x10000 + k as u32
                        });
                        closest = q
                    }
                }
                rounded(closest, h.radius(), n)
            }
        }
        Shape3d::Scaled(s) => {
            return project_precise(s.shape(), tf, point, max_d2, mode);
        }
        Shape3d::OffsetCenterOfMass(o) => {
            return project_precise(o.inner(), tf, point, max_d2, mode);
        }
        Shape3d::TriMesh(_) | Shape3d::HeightField(_) | Shape3d::Voxels(_) => {
            let (best_d2, best_q, best_n, subshape) = match shape {
                Shape3d::TriMesh(m) => m.project_point_bounded(p, max_d2, mode),
                Shape3d::HeightField(h) => h.project_point_bounded(p, max_d2, mode),
                Shape3d::Voxels(v) => v.project_point_bounded(p, max_d2, mode),
                _ => None,
            }?;
            let distance = crate::precision::sqrt(best_d2) as f32;
            let point = crate::precision::rotate(tf.q, best_q)
                .add(wide(tf.p))
                .narrow();
            if !point.is_finite() || !distance.is_finite() || best_d2 > max_d2 {
                return None;
            }
            let triangle_index = match shape {
                Shape3d::TriMesh(m) => m.originals.binary_search(&subshape).ok().map(|i| i as u32),
                _ => Some(subshape),
            };
            let is_inside = matches!(shape,Shape3d::Voxels(v) if v.contains_cell_point(p.narrow()));
            let best_n = if is_inside && distance > 0. {
                -best_n
            } else {
                best_n
            };
            return Some((
                PointProjection3d {
                    point,
                    is_inside,
                    feature_id: FeatureId3d(subshape),
                    triangle_index,
                    subshape_id: subshape,
                    normal: unit_or(tf.q.rotate(best_n), Vec3::Y),
                    distance: flush_subnormal_f32(distance),
                    inside: is_inside,
                    subshape,
                },
                best_d2,
            ));
        }
    };
    let d2 = (q - p).norm2();
    let distance = sqrt(d2) as f32;
    let q = (wide(tf.p) + rotate(tf.q, q)).narrow();
    if !q.is_finite() || !distance.is_finite() || d2 > max_d2 {
        return None;
    }
    Some((
        PointProjection3d {
            point: q.flush_subnormal(),
            normal: unit_or(tf.q.rotate(n), Vec3::Y),
            distance: flush_subnormal_f32(distance),
            inside,
            is_inside: inside,
            feature_id,
            triangle_index: None,
            subshape_id: 0,
            subshape: 0,
        },
        d2,
    ))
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
        if matches!(b, Shape3d::Empty(_)) {
            return;
        }
        if matches!(b, Shape3d::HalfSpace(_)) {
            if target_arm.is_finite()
                && target_angular.length().is_finite()
                && motion.radius.is_finite()
            {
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
    visit_wide_cast_hits_3d_with_options(
        a,
        ta,
        d,
        angular,
        b,
        target,
        q,
        ShapeQueryOptions3d::default(),
        mode,
        emit,
    );
}
/// Like [visit_wide_cast_hits_3d], honoring `options` (`back_face_mode`, `extra_convex_radius`,
/// and `active_edge_movement_direction`).
#[allow(clippy::too_many_arguments)]
pub fn visit_wide_cast_hits_3d_with_options(
    a: &Shape3d,
    ta: Transform3,
    d: Vec3,
    angular: Vec3,
    b: &Shape3d,
    target: DVec3,
    q: Quat,
    options: ShapeQueryOptions3d,
    mode: SimdMode,
    emit: impl FnMut(ShapeCastHit3d),
) {
    let b = b.baked();
    if b.validate().is_err() {
        return;
    }
    let Some(mut motion) = Motion::new_with_options(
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
        options,
        mode,
    ) else {
        return;
    };
    motion.target_position = target;
    motion.visit(b, emit);
}

/// Prevalidated linear sphere or capsule sweep against arbitrary `Box3d` targets.
///
/// Uses the exact Minkowski identity `Box(h) + Sphere(r) = RoundedBox(h, r)` and
/// `Box(h) + Segment(+-hh * e_k) + Sphere(r) = RoundedBox(h + hh * e_k, r)` whenever
/// a capsule's segment aligns with one of the target box's local axes.
#[derive(Clone, Copy, Debug)]
pub struct LinearRoundedBoxSweep3d {
    start_center: DVec3,
    start_q: Quat,
    local_half_segment: DVec3,
    is_capsule: bool,
    d: Vec3,
    v: DVec3,
    radius: f64,
    radius2: f64,
    world_axial: Option<usize>,
    local_capsule_axis: Option<(usize, f64, bool, f64)>,
    world_capsule_axis: Option<(usize, f64, bool, f64)>,
}

impl LinearRoundedBoxSweep3d {
    /// Prepares a validated linear sweep for a sphere or capsule query shape.
    ///
    /// Returns `None` for other shape families or invalid transforms/displacements.
    #[inline]
    pub fn new(shape: &Shape3d, start: Transform3, d: Vec3) -> Option<Self> {
        Self::new_with_extra(shape, start, d, 0.0)
    }

    /// Prepares a validated linear sweep with an extra convex inflation radius.
    #[inline]
    pub fn new_with_extra(
        shape: &Shape3d,
        start: Transform3,
        d: Vec3,
        extra_convex_radius: f32,
    ) -> Option<Self> {
        let shape = shape.baked();
        if shape.validate().is_err()
            || !valid_tf(start)
            || !d.is_finite()
            || !extra_convex_radius.is_finite()
            || extra_convex_radius < 0.0
        {
            return None;
        }
        Self::new_unchecked(shape, start, d, extra_convex_radius)
    }

    #[inline]
    fn new_unchecked(
        shape: &Shape3d,
        start: Transform3,
        d: Vec3,
        extra_convex_radius: f32,
    ) -> Option<Self> {
        let start_p = wide(start.p);
        let identity_q = start.q == Quat::IDENTITY;
        let extra = f64::from(extra_convex_radius);
        let (
            start_center,
            local_half_segment,
            is_capsule,
            radius,
            local_capsule_axis,
            world_capsule_axis,
        ) = match shape.baked() {
            Shape3d::Sphere(s) => {
                let offset = if s.center == Vec3::ZERO {
                    DVec3::ZERO
                } else if identity_q {
                    wide(s.center)
                } else {
                    rotate(start.q, wide(s.center))
                };
                (
                    start_p.add(offset),
                    DVec3::ZERO,
                    false,
                    f64::from(s.radius) + extra,
                    None,
                    None,
                )
            }
            Shape3d::Capsule(c) => {
                let mid = wide(c.a).add(wide(c.b)).scale(0.5);
                let half = wide(c.b).sub(wide(c.a)).scale(0.5);
                let offset = if mid == DVec3::ZERO {
                    DVec3::ZERO
                } else if identity_q {
                    mid
                } else {
                    rotate(start.q, mid)
                };
                let r = f64::from(c.radius) + extra;
                if half == DVec3::ZERO {
                    (start_p.add(offset), DVec3::ZERO, false, r, None, None)
                } else {
                    let local_ax = aligned_axis(half);
                    let world_ax = if identity_q {
                        local_ax
                    } else {
                        aligned_axis(rotate(start.q, half))
                    };
                    (start_p.add(offset), half, true, r, local_ax, world_ax)
                }
            }
            _ => return None,
        };
        let v = wide(d);
        Some(Self {
            start_center,
            start_q: start.q,
            local_half_segment,
            is_capsule,
            d,
            v,
            radius,
            radius2: radius * radius,
            world_axial: single_nonzero_axis(v),
            local_capsule_axis,
            world_capsule_axis,
        })
    }

    /// Analytically sweeps the prepared shape against `cube` at `(target_position, target_q)`
    /// over `t in [0.0, max_fraction]`.
    ///
    /// Returns `Some(Some(hit))` on contact/overlap, `Some(None)` on an exact miss, or
    /// `None` when a capsule is oblique to `cube`'s local axes (caller falls back to GJK).
    #[inline]
    pub fn cast_box(
        &self,
        cube: Box3d,
        target_position: DVec3,
        target_q: Quat,
        max_fraction: f64,
    ) -> Option<Option<ShapeCastHit3d>> {
        if !max_fraction.is_finite() || !(0.0..=1.0).contains(&max_fraction) {
            return Some(None);
        }
        let identity_q = target_q == Quat::IDENTITY;
        let rel = self.start_center.sub(target_position);
        let (p0, v, capsule_axis, axial) = if identity_q {
            let cap_ax = if self.is_capsule {
                Some(self.world_capsule_axis?)
            } else {
                None
            };
            (rel, self.v, cap_ax, self.world_axial)
        } else {
            let inv_q = target_q.conjugate();
            let cap_ax = if self.is_capsule {
                let ax = if target_q == self.start_q {
                    self.local_capsule_axis
                } else {
                    let rel_q = inv_q * self.start_q;
                    aligned_axis(rotate(rel_q, self.local_half_segment))
                };
                Some(ax?)
            } else {
                None
            };
            let lv = rotate(inv_q, self.v);
            (rotate(inv_q, rel), lv, cap_ax, single_nonzero_axis(lv))
        };

        let h = [
            f64::from(cube.half_extents.x),
            f64::from(cube.half_extents.y),
            f64::from(cube.half_extents.z),
        ];
        // Every point on the segment lies within residual of its axial
        // projection. Only reject outside that expanded swept envelope.
        if let Some((k, hh, _, residual)) = capsule_axis
            && residual > 0.0
        {
            let end = p0 + v * max_fraction;
            let extent = self.radius + residual;
            for (i, (a, b)) in [(p0.x, end.x), (p0.y, end.y), (p0.z, end.z)]
                .into_iter()
                .enumerate()
            {
                let half = h[i] + extent + if i == k { hh } else { 0.0 };
                if (a > half && b > half) || (a < -half && b < -half) {
                    return Some(None);
                }
            }
            return None;
        }
        let capsule_axis = capsule_axis.map(|(k, hh, pos, _)| (k, hh, pos));
        let mut he = h;
        if let Some((k, hh, _)) = capsule_axis {
            he[k] += hh;
        }
        let p_arr = [p0.x, p0.y, p0.z];
        let v_arr = [v.x, v.y, v.z];

        // Fast exact sub-path when displacement aligns with a local axis of the box.
        if let Some(m) = axial {
            let j1 = (m + 1) % 3;
            let j2 = (m + 2) % 3;
            let d1 = max_f64(abs_f64(p_arr[j1]) - he[j1], 0.0);
            let d2 = max_f64(abs_f64(p_arr[j2]) - he[j2], 0.0);
            let trans2 = d1 * d1 + d2 * d2;
            if trans2 > self.radius2 {
                return Some(None);
            }
            let reach = if trans2 == 0.0 {
                self.radius
            } else {
                sqrt(max_f64(self.radius2 - trans2, 0.0))
            };
            let lead_sign = if v_arr[m] < 0.0 { 1.0 } else { -1.0 };
            let speed = abs_f64(v_arr[m]);
            let signed_p = lead_sign * p_arr[m];
            let surf = he[m] + reach;
            if signed_p < -surf {
                return Some(None);
            }
            if signed_p > surf {
                let gap = signed_p - surf;
                if gap > speed * max_fraction {
                    return Some(None);
                }
                let t_hit = gap / speed;
                if t_hit > max_fraction {
                    return Some(None);
                }
                let mut p_hit = p_arr;
                p_hit[m] = lead_sign * surf;
                let mut n_arr = [0.0; 3];
                if trans2 == 0.0 {
                    n_arr[m] = lead_sign;
                } else {
                    let inv_r = 1.0 / self.radius;
                    n_arr[m] = lead_sign * (reach * inv_r);
                    if d1 > 0.0 {
                        n_arr[j1] = (if p_arr[j1] < 0.0 { -d1 } else { d1 }) * inv_r;
                    }
                    if d2 > 0.0 {
                        n_arr[j2] = (if p_arr[j2] < 0.0 { -d2 } else { d2 }) * inv_r;
                    }
                }
                return Some(build_rounded_box_hit(
                    t_hit,
                    0.0,
                    ShapeCastStatus::Hit,
                    p_hit,
                    n_arr,
                    None,
                    h,
                    he,
                    capsule_axis,
                    self.d,
                    target_position,
                    target_q,
                    identity_q,
                    trans2 == 0.0,
                    m,
                    lead_sign > 0.0,
                ));
            }
        }

        Some(self.cast_box_general(
            p_arr,
            v_arr,
            h,
            he,
            capsule_axis,
            target_position,
            target_q,
            identity_q,
            max_fraction,
        ))
    }

    #[allow(clippy::too_many_arguments)]
    fn cast_box_general(
        &self,
        p_arr: [f64; 3],
        v_arr: [f64; 3],
        h: [f64; 3],
        he: [f64; 3],
        capsule_axis: Option<(usize, f64, bool)>,
        target_position: DVec3,
        target_q: Quat,
        identity_q: bool,
        max_fraction: f64,
    ) -> Option<ShapeCastHit3d> {
        // Check initial contact or overlap at t = 0.
        let q0 = [
            clamp_f64(p_arr[0], -he[0], he[0]),
            clamp_f64(p_arr[1], -he[1], he[1]),
            clamp_f64(p_arr[2], -he[2], he[2]),
        ];
        let d0 = [p_arr[0] - q0[0], p_arr[1] - q0[1], p_arr[2] - q0[2]];
        let dist2_0 = d0[0] * d0[0] + d0[1] * d0[1] + d0[2] * d0[2];
        if dist2_0 <= self.radius2 {
            if dist2_0 == 0.0 {
                let gx = he[0] - abs_f64(p_arr[0]);
                let gy = he[1] - abs_f64(p_arr[1]);
                let gz = he[2] - abs_f64(p_arr[2]);
                let (axis, face_gap) = if gx <= gy && gx <= gz {
                    (0, gx)
                } else if gy <= gz {
                    (1, gy)
                } else {
                    (2, gz)
                };
                let sign = if p_arr[axis] < 0.0 { -1.0 } else { 1.0 };
                let mut n_arr = [0.0; 3];
                n_arr[axis] = sign;
                let gap = -(face_gap + self.radius);
                return build_rounded_box_hit(
                    0.0,
                    gap,
                    ShapeCastStatus::InitialOverlap,
                    p_arr,
                    n_arr,
                    Some((axis, sign)),
                    h,
                    he,
                    capsule_axis,
                    self.d,
                    target_position,
                    target_q,
                    identity_q,
                    true,
                    axis,
                    sign > 0.0,
                );
            }
            let (gap, inv_d) = if dist2_0 == self.radius2 {
                (0.0, 1.0 / self.radius)
            } else {
                let dist = sqrt(dist2_0);
                (dist - self.radius, 1.0 / dist)
            };
            let n_arr = [d0[0] * inv_d, d0[1] * inv_d, d0[2] * inv_d];
            let status = if gap < 0.0 {
                ShapeCastStatus::InitialOverlap
            } else if self.d == Vec3::ZERO {
                ShapeCastStatus::ZeroMotion
            } else if n_arr[0] * v_arr[0] + n_arr[1] * v_arr[1] + n_arr[2] * v_arr[2] > 0.0 {
                ShapeCastStatus::Separating
            } else {
                ShapeCastStatus::Hit
            };
            let (flat, f_axis, f_pos) = classify_normal_face(d0);
            return build_rounded_box_hit(
                0.0,
                gap,
                status,
                p_arr,
                n_arr,
                None,
                h,
                he,
                capsule_axis,
                self.d,
                target_position,
                target_q,
                identity_q,
                flat,
                f_axis,
                f_pos,
            );
        }

        if self.d == Vec3::ZERO {
            return None;
        }

        // Outer bounding slab test against Box(he + r).
        let mut t_enter = 0.0_f64;
        let mut t_exit = max_fraction;
        let mut enter_axis = 0usize;
        let mut enter_pos = true;
        for i in 0..3 {
            let outer = he[i] + self.radius;
            if v_arr[i] == 0.0 {
                if abs_f64(p_arr[i]) > outer {
                    return None;
                }
            } else {
                let inv = 1.0 / v_arr[i];
                let t0 = (-outer - p_arr[i]) * inv;
                let t1 = (outer - p_arr[i]) * inv;
                let (lo, hi) = if t0 <= t1 { (t0, t1) } else { (t1, t0) };
                if lo > t_enter {
                    t_enter = lo;
                    enter_axis = i;
                    enter_pos = v_arr[i] < 0.0;
                }
                t_exit = min_f64(t_exit, hi);
                if t_enter > t_exit {
                    return None;
                }
            }
        }

        // Flat face shortcut at slab entry.
        let p_enter = [
            p_arr[0] + v_arr[0] * t_enter,
            p_arr[1] + v_arr[1] * t_enter,
            p_arr[2] + v_arr[2] * t_enter,
        ];
        let de = [
            p_enter[0] - clamp_f64(p_enter[0], -he[0], he[0]),
            p_enter[1] - clamp_f64(p_enter[1], -he[1], he[1]),
            p_enter[2] - clamp_f64(p_enter[2], -he[2], he[2]),
        ];
        let de2 = de[0] * de[0] + de[1] * de[1] + de[2] * de[2];
        if de2 <= self.radius2 {
            let (n_arr, flat, f_axis, f_pos) = normal_from_diff(de, de2, enter_axis, enter_pos);
            return build_rounded_box_hit(
                t_enter,
                0.0,
                ShapeCastStatus::Hit,
                p_enter,
                n_arr,
                None,
                h,
                he,
                capsule_axis,
                self.d,
                target_position,
                target_q,
                identity_q,
                flat,
                f_axis,
                f_pos,
            );
        }

        // Exact Voronoi-region breakpoint walk across p_i(t) = +-he_i inside (t_enter, t_exit).
        let mut ts = [0.0_f64; 8];
        ts[0] = t_enter;
        let mut count = 1usize;
        for i in 0..3 {
            if v_arr[i] != 0.0 {
                let inv = 1.0 / v_arr[i];
                for bound in [-he[i], he[i]] {
                    let tb = (bound - p_arr[i]) * inv;
                    if tb > t_enter && tb < t_exit {
                        ts[count] = tb;
                        count += 1;
                    }
                }
            }
        }
        // Insertion-sort interior breakpoints (at most 6 values).
        for i in 2..count {
            let key = ts[i];
            let mut j = i;
            while j > 1 && ts[j - 1] > key {
                ts[j] = ts[j - 1];
                j -= 1;
            }
            ts[j] = key;
        }
        ts[count] = t_exit;
        count += 1;

        let mut hit_time = None;
        for idx in 0..(count - 1) {
            let t_a = ts[idx];
            let t_b = ts[idx + 1];
            if t_b <= t_a {
                continue;
            }
            let span = t_b - t_a;
            let t_mid = t_a + 0.5 * span;
            let mut w = [0.0; 3];
            let mut dv = [0.0; 3];
            for i in 0..3 {
                let p_mid = p_arr[i] + v_arr[i] * t_mid;
                if p_mid > he[i] {
                    w[i] = (p_arr[i] + v_arr[i] * t_a) - he[i];
                    dv[i] = v_arr[i];
                } else if p_mid < -he[i] {
                    w[i] = (p_arr[i] + v_arr[i] * t_a) + he[i];
                    dv[i] = v_arr[i];
                }
            }
            let c = w[0] * w[0] + w[1] * w[1] + w[2] * w[2] - self.radius2;
            if c <= 0.0 {
                hit_time = Some(t_a);
                break;
            }
            let b = w[0] * dv[0] + w[1] * dv[1] + w[2] * dv[2];
            if b >= 0.0 {
                return None;
            }
            let a = dv[0] * dv[0] + dv[1] * dv[1] + dv[2] * dv[2];
            let disc = b * b - a * c;
            if disc >= 0.0 {
                let dt = c / (-b + sqrt(disc));
                if dt <= span {
                    hit_time = Some(min_f64(t_a + dt, t_b));
                    break;
                }
            } else if -b <= a * span {
                return None;
            }
        }

        let t_hit = match hit_time {
            Some(t) => t,
            None => {
                let p_exit = [
                    p_arr[0] + v_arr[0] * t_exit,
                    p_arr[1] + v_arr[1] * t_exit,
                    p_arr[2] + v_arr[2] * t_exit,
                ];
                let dx = p_exit[0] - clamp_f64(p_exit[0], -he[0], he[0]);
                let dy = p_exit[1] - clamp_f64(p_exit[1], -he[1], he[1]);
                let dz = p_exit[2] - clamp_f64(p_exit[2], -he[2], he[2]);
                if dx * dx + dy * dy + dz * dz <= self.radius2 {
                    t_exit
                } else {
                    return None;
                }
            }
        };

        let p_hit = [
            p_arr[0] + v_arr[0] * t_hit,
            p_arr[1] + v_arr[1] * t_hit,
            p_arr[2] + v_arr[2] * t_hit,
        ];
        let diff = [
            p_hit[0] - clamp_f64(p_hit[0], -he[0], he[0]),
            p_hit[1] - clamp_f64(p_hit[1], -he[1], he[1]),
            p_hit[2] - clamp_f64(p_hit[2], -he[2], he[2]),
        ];
        let diff2 = diff[0] * diff[0] + diff[1] * diff[1] + diff[2] * diff[2];
        let (n_arr, flat, f_axis, f_pos) = normal_from_diff(diff, diff2, enter_axis, enter_pos);
        build_rounded_box_hit(
            t_hit,
            0.0,
            ShapeCastStatus::Hit,
            p_hit,
            n_arr,
            None,
            h,
            he,
            capsule_axis,
            self.d,
            target_position,
            target_q,
            identity_q,
            flat,
            f_axis,
            f_pos,
        )
    }
}

#[inline(always)]
fn single_nonzero_axis(v: DVec3) -> Option<usize> {
    match (v.x == 0.0, v.y == 0.0, v.z == 0.0) {
        (false, true, true) => Some(0),
        (true, false, true) => Some(1),
        (true, true, false) => Some(2),
        _ => None,
    }
}

#[inline(always)]
fn aligned_axis(u: DVec3) -> Option<(usize, f64, bool, f64)> {
    let ax = abs_f64(u.x);
    let ay = abs_f64(u.y);
    let az = abs_f64(u.z);
    if ay == 0.0 && az == 0.0 {
        (ax > 0.0).then_some((0, ax, u.x >= 0.0, 0.0))
    } else if ax == 0.0 && az == 0.0 {
        (ay > 0.0).then_some((1, ay, u.y >= 0.0, 0.0))
    } else if ax == 0.0 && ay == 0.0 {
        (az > 0.0).then_some((2, az, u.z >= 0.0, 0.0))
    } else {
        let (k, main, off2) = if ax >= ay && ax >= az {
            (0, ax, ay * ay + az * az)
        } else if ay >= az {
            (1, ay, ax * ax + az * az)
        } else {
            (2, az, ax * ax + ay * ay)
        };
        let sign = [u.x, u.y, u.z][k] >= 0.0;
        let tol = 4.0 * f64::from(f32::EPSILON);
        (main > 0.0 && off2 <= tol * tol * main * main).then_some((k, main, sign, sqrt(off2)))
    }
}

#[inline(always)]
fn classify_normal_face(diff: [f64; 3]) -> (bool, usize, bool) {
    let nz = (diff[0] != 0.0) as u8 + (diff[1] != 0.0) as u8 + (diff[2] != 0.0) as u8;
    if nz == 1 {
        let ax = if diff[0] != 0.0 {
            0
        } else if diff[1] != 0.0 {
            1
        } else {
            2
        };
        (true, ax, diff[ax] > 0.0)
    } else {
        (false, 0, true)
    }
}

#[inline(always)]
fn normal_from_diff(
    diff: [f64; 3],
    diff2: f64,
    fallback_axis: usize,
    fallback_pos: bool,
) -> ([f64; 3], bool, usize, bool) {
    let (flat, f_axis, f_pos) = classify_normal_face(diff);
    if flat {
        let mut n = [0.0; 3];
        n[f_axis] = if f_pos { 1.0 } else { -1.0 };
        (n, true, f_axis, f_pos)
    } else if diff2 > 0.0 {
        let inv = 1.0 / sqrt(diff2);
        (
            [diff[0] * inv, diff[1] * inv, diff[2] * inv],
            false,
            fallback_axis,
            fallback_pos,
        )
    } else {
        let mut n = [0.0; 3];
        n[fallback_axis] = if fallback_pos { 1.0 } else { -1.0 };
        (n, true, fallback_axis, fallback_pos)
    }
}

#[allow(clippy::too_many_arguments)]
#[inline(always)]
fn build_rounded_box_hit(
    t_hit: f64,
    gap: f64,
    status: ShapeCastStatus,
    p_hit: [f64; 3],
    n_local: [f64; 3],
    deep_face: Option<(usize, f64)>,
    h: [f64; 3],
    he: [f64; 3],
    capsule_axis: Option<(usize, f64, bool)>,
    d: Vec3,
    target_position: DVec3,
    target_q: Quat,
    identity_q: bool,
    flat: bool,
    face_axis: usize,
    face_pos: bool,
) -> Option<ShapeCastHit3d> {
    let mut w_target = [
        clamp_f64(p_hit[0], -he[0], he[0]),
        clamp_f64(p_hit[1], -he[1], he[1]),
        clamp_f64(p_hit[2], -he[2], he[2]),
    ];
    if let Some((axis, sign)) = deep_face {
        w_target[axis] = sign * h[axis];
    }
    let feature = if let Some((k, hh, b_is_pos)) = capsule_axis {
        if let Some((axis, sign)) = deep_face
            && axis == k
        {
            w_target[k] = sign * h[k];
        } else {
            let lo = clamp_f64(p_hit[k] - hh, -h[k], h[k]);
            let hi = clamp_f64(p_hit[k] + hh, -h[k], h[k]);
            w_target[k] = 0.5 * (lo + hi);
        }
        let cap = u8::from((p_hit[k] < 0.0) == b_is_pos);
        if flat {
            FeatureId3d::new(4, 2 * face_axis as u8 + u8::from(face_pos), cap, true)
        } else {
            let code = |v: f64, e: f64| {
                if v <= -e {
                    1u8
                } else if v >= e {
                    2u8
                } else {
                    0u8
                }
            };
            let f =
                code(w_target[0], h[0]) + 3 * code(w_target[1], h[1]) + 9 * code(w_target[2], h[2]);
            FeatureId3d::new(5, f, cap, true)
        }
    } else {
        let code = |v: f64, e: f64| {
            if v <= -e {
                1u8
            } else if v >= e {
                2u8
            } else {
                0u8
            }
        };
        let f = code(w_target[0], h[0]) + 3 * code(w_target[1], h[1]) + 9 * code(w_target[2], h[2]);
        FeatureId3d::new(6, f, 0, true)
    };

    let w_target_local = DVec3::new(w_target[0], w_target[1], w_target[2]);
    let n_local_vec = DVec3::new(n_local[0], n_local[1], n_local[2]);
    let w_query_local = if gap == 0.0 {
        w_target_local
    } else {
        w_target_local.add(n_local_vec.scale(gap))
    };

    let (n_world, precise_target, precise_query) = if identity_q {
        (
            n_local_vec.narrow(),
            target_position.add(w_target_local),
            if gap == 0.0 {
                target_position.add(w_target_local)
            } else {
                target_position.add(w_query_local)
            },
        )
    } else {
        let wt = target_position.add(rotate(target_q, w_target_local));
        let wq = if gap == 0.0 {
            wt
        } else {
            target_position.add(rotate(target_q, w_query_local))
        };
        (rotate(target_q, n_local_vec).unit(), wt, wq)
    };

    let witness_query = precise_query.narrow();
    let witness_target = precise_target.narrow();
    let sep = flush_subnormal_f32(gap as f32);
    if !witness_query.is_finite()
        || !witness_target.is_finite()
        || !sep.is_finite()
        || !n_world.is_finite()
        || n_world == Vec3::ZERO
    {
        return None;
    }
    let time = if t_hit > 0.0 {
        max_f64(t_hit.next_down(), 0.0)
    } else {
        0.0
    };
    Some(ShapeCastHit3d {
        fraction: flush_subnormal_f32(narrow_down_f32(time)),
        precise_fraction: time,
        precise_witnesses: [precise_query, precise_target],
        witness_query,
        witness_target,
        contact_normal: n_world,
        surface_normal: n_world,
        separation: sep,
        translation: Some(d),
        target_id: 0,
        subshape: 0,
        feature,
        status,
        back_face: false,
    })
}

pub(crate) fn cast_index(
    a: &Shape3d,
    ta: Transform3,
    d: Vec3,
    index: &crate::TriangleBvh3d,
    tb: Transform3,
    end: f32,
    mode: SimdMode,
) -> Option<ShapeCastHit3d> {
    let motion = Motion::new(a, ta, d, Vec3::ZERO, tb, end, 64, mode)?;
    let mut best = None;
    index.bvh().query_aabb_with(
        motion.bounds(),
        baryx_foundation::bvh::CollisionFilter::ALL,
        mode,
        |id| {
            motion.test_face(index.face(id), BackFaceMode::DoubleSided, &mut best);
        },
    );
    best
}
#[cfg(test)]
mod tests {
    use super::*;
    use crate::{Capsule3d, Sphere3d};

    fn splitmix64(state: &mut u64) -> u64 {
        *state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = *state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    fn rf(state: &mut u64, lo: f32, hi: f32) -> f32 {
        let u = ((splitmix64(state) >> 40) as f32) / ((1u32 << 24) as f32);
        lo + u * (hi - lo)
    }

    fn rand_quat(state: &mut u64) -> Quat {
        let axis = Vec3::new(
            rf(state, -1.0, 1.0),
            rf(state, -1.0, 1.0),
            rf(state, -1.0, 1.0),
        )
        .normalize_or_zero();
        let axis = if axis == Vec3::ZERO { Vec3::Y } else { axis };
        Quat::from_axis_angle(
            axis,
            rf(state, -core::f32::consts::PI, core::f32::consts::PI),
        )
    }

    fn gjk_oracle(
        a: &Shape3d,
        ta: Transform3,
        d: Vec3,
        cube: Box3d,
        tb: Transform3,
        end: f32,
    ) -> Option<ShapeCastHit3d> {
        let b = Shape3d::Box(cube);
        let motion = Motion::new(a, ta, d, Vec3::ZERO, tb, end, 128, SimdMode::Scalar4)?;
        let target = convex(&b, SimdMode::Scalar4)?;
        motion.advance(&target, Some(&b), None, BackFaceMode::CollideWithBackFaces)
    }

    fn check_against_oracle(
        label: &str,
        a: &Shape3d,
        ta: Transform3,
        d: Vec3,
        cube: Box3d,
        tb: Transform3,
        end: f32,
    ) {
        let sweep = LinearRoundedBoxSweep3d::new(a, ta, d).expect("supported rounded-box sweep");
        let analytic = sweep
            .cast_box(cube, wide(tb.p), tb.q, f64::from(end))
            .expect("expected analytic handling");
        let oracle = gjk_oracle(a, ta, d, cube, tb, end);

        // Verify bit-exact SIMD parity through the public cast_shape_3d entry point.
        let via_pub_s = cast_shape_3d(a, ta, d, &Shape3d::Box(cube), tb, end, SimdMode::Scalar4);
        let via_pub_w = cast_shape_3d(a, ta, d, &Shape3d::Box(cube), tb, end, SimdMode::Wide4);
        let via_pub_a = cast_shape_3d(a, ta, d, &Shape3d::Box(cube), tb, end, SimdMode::Auto);
        assert_eq!(via_pub_s, analytic, "{label}: public Scalar4 != analytic");
        assert_eq!(via_pub_s, via_pub_w, "{label}: Scalar4 != Wide4");
        assert_eq!(via_pub_s, via_pub_a, "{label}: Scalar4 != Auto");
        #[cfg(target_arch = "x86_64")]
        {
            let via_pub_avx = cast_shape_3d(a, ta, d, &Shape3d::Box(cube), tb, end, SimdMode::Avx2);
            assert_eq!(via_pub_s, via_pub_avx, "{label}: Scalar4 != Avx2");
        }

        match (analytic, oracle) {
            (None, None) => {}
            (Some(ah), Some(oh)) => {
                // Skip exact status comparison when GJK hit its iteration cap on a grazing ray.
                if oh.status == ShapeCastStatus::IterationCap {
                    return;
                }
                assert_eq!(
                    ah.status, oh.status,
                    "{label}: status mismatch analytic={ah:?} oracle={oh:?}"
                );
                assert!(
                    abs_f32(ah.fraction - oh.fraction) <= 2.5e-4,
                    "{label}: fraction mismatch {} vs {} (analytic={ah:?} oracle={oh:?})",
                    ah.fraction,
                    oh.fraction
                );
                assert!(
                    abs_f32(ah.separation - oh.separation) <= 2.5e-4,
                    "{label}: separation mismatch {} vs {}",
                    ah.separation,
                    oh.separation
                );
                // When deeply inside near an equal-depth tie between two box faces, normal axis
                // tie-breaking can differ by 90 deg while separation agrees.
                if ah.status != ShapeCastStatus::InitialOverlap || ah.separation > -0.2 {
                    assert!(
                        ah.contact_normal.dot(oh.contact_normal) > 0.995,
                        "{label}: normal mismatch {:?} vs {:?} (analytic={ah:?} oracle={oh:?})",
                        ah.contact_normal,
                        oh.contact_normal
                    );
                }
                if ah.status == ShapeCastStatus::Hit {
                    assert!(
                        (ah.witness_query - ah.witness_target).length() <= 1.0e-4,
                        "{label}: witnesses diverged {:?} vs {:?}",
                        ah.witness_query,
                        ah.witness_target
                    );
                }
            }
            (Some(ah), None) => {
                // Analytic exact solver can catch ultra-grazing tangencies that GJK CA misses
                // due to finite conservative margin. Verify such hits are truly grazing.
                assert!(
                    ah.status == ShapeCastStatus::Hit
                        && abs_f32(ah.contact_normal.dot(d.normalize_or_zero())) < 0.05,
                    "{label}: unexpected analytic hit without oracle hit: {ah:?}"
                );
            }
            (None, Some(oh)) => {
                assert!(
                    oh.status == ShapeCastStatus::IterationCap || oh.separation > 0.0,
                    "{label}: analytic missed confirmed oracle hit: {oh:?}"
                );
            }
        }
    }

    #[test]
    fn analytic_rounded_box_matches_gjk_oracle_across_random_sphere_and_capsule_configs() {
        let mut rng = 0xC495_0B80_2026_u64;

        // 1. 200 random spheres (centered & eccentric) vs randomly oriented OBBs (face/edge/corner/miss/overlap).
        for i in 0..200 {
            let center = if i % 3 == 0 {
                Vec3::new(
                    rf(&mut rng, -0.3, 0.3),
                    rf(&mut rng, -0.3, 0.3),
                    rf(&mut rng, -0.3, 0.3),
                )
            } else {
                Vec3::ZERO
            };
            let radius = rf(&mut rng, 0.08, 0.75);
            let sphere = Shape3d::Sphere(Sphere3d::try_new_at(center, radius).unwrap());
            let cube = Box3d::try_new(Vec3::new(
                rf(&mut rng, 0.05, 1.5),
                rf(&mut rng, 0.05, 1.5),
                rf(&mut rng, 0.05, 1.5),
            ))
            .unwrap();
            let tb = Transform3 {
                p: Vec3::new(
                    rf(&mut rng, -2.0, 2.0),
                    rf(&mut rng, -2.0, 2.0),
                    rf(&mut rng, -2.0, 2.0),
                ),
                q: if i % 4 == 0 {
                    Quat::IDENTITY
                } else {
                    rand_quat(&mut rng)
                },
            };
            let ta = Transform3 {
                p: tb.p
                    + Vec3::new(
                        rf(&mut rng, -3.5, 3.5),
                        rf(&mut rng, -3.5, 3.5),
                        rf(&mut rng, -3.5, 3.5),
                    ),
                q: if i % 3 == 0 {
                    rand_quat(&mut rng)
                } else {
                    Quat::IDENTITY
                },
            };
            let d = if i % 15 == 0 {
                Vec3::ZERO
            } else if i % 5 == 0 {
                // Aim near an edge or corner of the OBB.
                let corner = tb.p
                    + tb.q.rotate(Vec3::new(
                        cube.half_extents.x,
                        cube.half_extents.y,
                        cube.half_extents.z * 0.8,
                    ));
                (corner - ta.p) * rf(&mut rng, 0.8, 1.6)
            } else {
                (tb.p - ta.p) * rf(&mut rng, -0.5, 2.0)
                    + Vec3::new(
                        rf(&mut rng, -1.5, 1.5),
                        rf(&mut rng, -1.5, 1.5),
                        rf(&mut rng, -1.5, 1.5),
                    )
            };
            let end = if i % 7 == 0 {
                rf(&mut rng, 0.2, 0.9)
            } else {
                1.0
            };
            check_against_oracle(&alloc::format!("sphere-{i}"), &sphere, ta, d, cube, tb, end);
        }

        // 2. 200 random axis-aligned capsules (vertical & horizontal, face/rim/corner/diagonal/OBB-90deg).
        for i in 0..200 {
            let radius = rf(&mut rng, 0.08, 0.5);
            let hh = rf(&mut rng, 0.1, 0.8);
            let axis = i % 3;
            let e = match axis {
                0 => Vec3::X,
                1 => Vec3::Y,
                _ => Vec3::Z,
            };
            let offset = if i % 4 == 0 {
                Vec3::new(
                    rf(&mut rng, -0.2, 0.2),
                    rf(&mut rng, -0.2, 0.2),
                    rf(&mut rng, -0.2, 0.2),
                )
            } else {
                Vec3::ZERO
            };
            let cap = Shape3d::Capsule(
                Capsule3d::try_from_segment(offset - e * hh, offset + e * hh, radius).unwrap(),
            );
            let cube = Box3d::try_new(Vec3::new(
                rf(&mut rng, 0.1, 1.2),
                rf(&mut rng, 0.1, 1.2),
                rf(&mut rng, 0.1, 1.2),
            ))
            .unwrap();
            let q = if i % 5 == 0 {
                // Rotated OBB with matching capsule orientation (box-local aligned!).
                rand_quat(&mut rng)
            } else {
                Quat::IDENTITY
            };
            let tb = Transform3 {
                p: Vec3::new(
                    rf(&mut rng, -2.0, 2.0),
                    rf(&mut rng, -2.0, 2.0),
                    rf(&mut rng, -2.0, 2.0),
                ),
                q,
            };
            let ta = Transform3 {
                p: tb.p
                    + if i % 2 == 0 {
                        // Rim/edge stress: place near the transverse edge of the box.
                        let edge_x = cube.half_extents.x + rf(&mut rng, -0.2, radius * 1.15);
                        let edge_z = rf(
                            &mut rng,
                            -cube.half_extents.z - radius,
                            cube.half_extents.z + radius,
                        );
                        q.rotate(Vec3::new(
                            edge_x,
                            cube.half_extents.y + hh + radius + rf(&mut rng, -0.3, 2.5),
                            edge_z,
                        ))
                    } else {
                        Vec3::new(
                            rf(&mut rng, -3.0, 3.0),
                            rf(&mut rng, -3.0, 3.0),
                            rf(&mut rng, -3.0, 3.0),
                        )
                    },
                q,
            };
            let d = if i % 2 == 0 {
                q.rotate(-Vec3::Y * rf(&mut rng, 1.5, 6.0))
            } else if i % 13 == 0 {
                Vec3::ZERO
            } else {
                (tb.p - ta.p) * rf(&mut rng, -0.3, 1.8)
                    + Vec3::new(
                        rf(&mut rng, -1.2, 1.2),
                        rf(&mut rng, -1.2, 1.2),
                        rf(&mut rng, -1.2, 1.2),
                    )
            };
            let end = if i % 9 == 0 {
                rf(&mut rng, 0.3, 0.95)
            } else {
                1.0
            };
            check_against_oracle(&alloc::format!("capsule-{i}"), &cap, ta, d, cube, tb, end);
        }

        // 3. Explicit edge cases: exact boundary touch (ZeroMotion, Separating, Hit) & deep overlap.
        // Uses exact binary floats (3/16, 4/16, 5/16 Pythagorean triple) so f32 and f64 agree at t=0.
        let cap = Shape3d::Capsule(Capsule3d::try_vertical(0.25, 0.3125).unwrap());
        let cube = Box3d::try_new(Vec3::splat(0.5)).unwrap();
        for (name, p, d) in [
            ("touch-zero", Vec3::new(0.0, 1.0625, 0.0), Vec3::ZERO),
            ("touch-sep", Vec3::new(0.0, 1.0625, 0.0), Vec3::Y * 2.0),
            ("touch-hit", Vec3::new(0.0, 1.0625, 0.0), -Vec3::Y * 2.0),
            ("rim-touch-sep", Vec3::new(0.6875, 1.0, 0.0), Vec3::Y * 2.0),
            ("deep-inside", Vec3::new(0.1, 0.2, 0.05), -Vec3::Y * 2.0),
            ("side-rim", Vec3::new(0.6875, 2.0, 0.0), -Vec3::Y * 3.0),
            ("corner-rim", Vec3::new(0.625, 2.0, 0.625), -Vec3::Y * 3.0),
            ("side-slide-miss", Vec3::new(0.85, 2.0, 0.0), -Vec3::Y * 3.0),
        ] {
            check_against_oracle(
                name,
                &cap,
                Transform3 {
                    p,
                    q: Quat::IDENTITY,
                },
                d,
                cube,
                Transform3::IDENTITY,
                1.0,
            );
        }
    }

    #[test]
    fn oblique_capsule_defers_to_general_sweep() {
        let cap = Shape3d::Capsule(Capsule3d::try_vertical(0.4, 0.2).unwrap());
        let cube = Box3d::try_new(Vec3::splat(0.5)).unwrap();
        let ta = Transform3 {
            p: Vec3::new(0.2, 2.5, 0.0),
            q: Quat::from_axis_angle(Vec3::Z, 0.65),
        };
        let sweep = LinearRoundedBoxSweep3d::new(&cap, ta, -Vec3::Y * 4.0).unwrap();
        assert!(
            sweep
                .cast_box(cube, DVec3::ZERO, Quat::IDENTITY, 1.0)
                .is_none(),
            "oblique capsule must return None so caller uses general GJK sweep"
        );
        let hit = cast_shape_3d(
            &cap,
            ta,
            -Vec3::Y * 4.0,
            &Shape3d::Box(cube),
            Transform3::IDENTITY,
            1.0,
            SimdMode::Auto,
        )
        .expect("oblique capsule must still hit via general fallback");
        assert_eq!(hit.status, ShapeCastStatus::Hit);
    }
}
