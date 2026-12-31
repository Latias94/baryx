//! Continuous convex queries and moving-body seam filtering.
use crate::precision::{narrow, wide};
use crate::valid_tf;
use crate::{FeatureId, Manifold2d, Shape2d, collide_shapes_2d};
use alloc::vec::Vec;
use baryx_foundation::{
    math::{
        DVec2, Rot2, Transform2, Vec2, abs_f32, flush_subnormal_f32, max_f64, min_f32, min_f64,
        narrow_down_f32, narrow_up_f32,
    },
    simd::SimdMode,
};
use core::cmp::Ordering;
mod rounded_box;
pub use rounded_box::LinearRoundedBoxSweep2d;

/// Outcome at the returned fraction. Separated misses return None.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum ShapeCastStatus2d {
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
pub struct ShapeCastHit2d {
    /// Fraction of the full motion, rounded down from the sampled time.
    pub fraction: f32,
    /// Moving shape surface point.
    pub witness_query: Vec2,
    /// Target surface point.
    pub witness_target: Vec2,
    /// Unit direction from target toward query.
    pub contact_normal: Vec2,
    /// Oriented geometric normal after seam filtering.
    pub surface_normal: Vec2,
    /// Signed distance along the contact normal.
    pub separation: f32,
    // Only linear casts can extrapolate a supporting witness to a later fraction.
    translation: Option<Vec2>,
    /// Caller-assigned stable target identity for cross-body collection. Defaults to zero.
    /// Set this to a unique ID per target before calling the collector's add methods.
    pub target_id: u64,
    /// Stable target primitive ID.
    pub subshape: u32,
    /// Persistent narrowphase feature key.
    pub feature: FeatureId,
    /// Impact or termination reason.
    pub status: ShapeCastStatus2d,
    /// True for a reverse-side surface hit.
    pub back_face: bool,
}
impl ShapeCastHit2d {
    /// Converts a predictive or penetrating manifold point to a stationary sample
    /// for the moving-body seam collector. A is the query and B is the target.
    pub fn from_manifold(
        m: &Manifold2d,
        index: usize,
        query: Transform2,
        target: Transform2,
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
            || n == Vec2::ZERO
            || !n.is_finite()
        {
            return None;
        }
        Some(Self {
            fraction: 0.,
            witness_query: x.flush_subnormal(),
            witness_target: y.flush_subnormal(),
            contact_normal: n,
            surface_normal: n,
            separation: flush_subnormal_f32(p.separation),
            translation: None,
            target_id: 0,
            subshape,
            feature: p.feature_id,
            status: if p.separation < 0.0 {
                ShapeCastStatus2d::InitialOverlap
            } else {
                ShapeCastStatus2d::ZeroMotion
            },
            back_face: false,
        })
    }
}
/// Order by time, depth, target ID, face alignment, primitive and feature ID.
pub fn cmp_cast_hit_2d(a: &ShapeCastHit2d, b: &ShapeCastHit2d) -> Ordering {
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
pub struct PointProjection2d {
    /// World surface point.
    pub point: Vec2,
    /// Unsigned Euclidean distance.
    pub distance: f32,
    /// Solid containment including the boundary.
    pub inside: bool,
    /// World outward normal.
    pub normal: Vec2,
    /// Original primitive ID.
    pub subshape: u32,
    /// Solid containment including the boundary, identical to the inside field.
    pub is_inside: bool,
    /// Closest vertex (low byte zero) or edge (low byte one).
    pub feature_id: FeatureId,
    /// Original part ordinal, also available as the legacy field subshape.
    pub subshape_id: u32,
}
impl PointProjection2d {
    /// Negative inside a solid, positive outside, zero on the surface.
    pub fn signed_distance(&self) -> f32 {
        if self.is_inside && self.distance != 0. {
            -self.distance
        } else {
            self.distance
        }
    }
    pub(crate) fn invalid() -> Self {
        Self {
            point: Vec2::ZERO,
            distance: f32::INFINITY,
            is_inside: false,
            feature_id: FeatureId::CONSTANT,
            subshape_id: 0,
            inside: false,
            normal: Vec2::ZERO,
            subshape: 0,
        }
    }
}

/// Velocity half-space: dot(normal, velocity) >= offset.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ConstraintPlane2d {
    /// Outward direction. Need not have unit length.
    pub normal: Vec2,
    /// Minimum normal speed times normal length, zero for a fixed wall.
    pub offset: f32,
}
impl ConstraintPlane2d {
    /// Stationary plane.
    pub fn fixed(normal: Vec2) -> Self {
        Self { normal, offset: 0. }
    }
}
const UNBOUNDED_CAP: f32 = f32::MAX * 0.5;
const MIN_NONFLUSHED: f32 = 1.0e-20;

// Randomized Seidel projection in 2D using a zero-alloc deterministic bijection.
// A violated wall fixes a 1D line; earlier walls bound an explicit [t_lo, t_hi]
// interval so infeasible systems abort immediately in O(N) expected time.
fn project(input: DVec2, total: usize, row_at: impl Fn(usize) -> (DVec2, f64)) -> Option<DVec2> {
    use baryx_foundation::math::{DeterministicPermutation, clamp_f64, max_f64, min_f64};
    let mut v = input;
    let perm = DeterministicPermutation::new(total);
    for (step_i, idx_i) in perm.clone().enumerate() {
        let (n, h) = row_at(idx_i);
        let n2 = n.length_squared();
        if n2 == 0. {
            if h > 0. {
                return None;
            }
            continue;
        }
        let tol_i = 32. * f64::EPSILON * (n.abs().dot(v.abs()) + h.abs());
        if n.dot(v) >= h - tol_i {
            continue;
        }
        let p0 = n * (h / n2);
        let dir = DVec2::new(-n.y, n.x);
        let t_opt = dir.dot(input - p0) / n2;
        let mut t_lo = f64::NEG_INFINITY;
        let mut t_hi = f64::INFINITY;
        for idx_j in perm.clone().take(step_i) {
            #[cfg(test)]
            tests::PLANE_STEPS_2D.with(|c| c.set(c.get() + 1));
            let (m, k) = row_at(idx_j);
            let rate = m.dot(dir);
            let rhs = k - m.dot(p0);
            if rate.abs() <= 32. * f64::EPSILON * m.abs().dot(dir.abs()) {
                let ptol = 32. * f64::EPSILON * (m.abs().dot(p0.abs()) + k.abs());
                if rhs > ptol {
                    return None;
                }
                continue;
            }
            let bound = rhs / rate;
            if rate > 0. {
                t_lo = max_f64(t_lo, bound);
            } else {
                t_hi = min_f64(t_hi, bound);
            }
            if t_lo > t_hi
                && (!t_lo.is_finite()
                    || !t_hi.is_finite()
                    || t_lo - t_hi > 32. * f64::EPSILON * (t_lo.abs() + t_hi.abs() + 1.))
            {
                return None;
            }
        }
        let t = if t_lo <= t_hi {
            clamp_f64(t_opt, t_lo, t_hi)
        } else {
            0.5 * (t_lo + t_hi)
        };
        v = p0 + dir * t;
        if !v.is_finite() {
            return None;
        }
    }
    v.is_finite().then_some(v)
}
/// Closest velocity satisfying all walls and absolute per-axis speed caps.
/// Invalid inputs or absence of a feasible rounded solution stop the body.
pub fn solve_planes_2d(planes: &[ConstraintPlane2d], velocity: Vec2, max_velocity: Vec2) -> Vec2 {
    if !velocity.is_finite()
        || !max_velocity.is_finite()
        || planes.iter().any(|p| {
            !p.normal.is_finite()
                || !p.offset.is_finite()
                || (p.normal == Vec2::ZERO && p.offset > 0.)
        })
    {
        return Vec2::ZERO;
    }
    let bound = |v: f32| {
        if v.abs() < UNBOUNDED_CAP {
            v.abs()
        } else {
            f32::MAX
        }
    };
    let cap = Vec2::new(bound(max_velocity.x), bound(max_velocity.y));
    let mut cap_planes = [ConstraintPlane2d::fixed(Vec2::ZERO); 4];
    let mut cap_count = 0usize;
    for (n, c) in [(Vec2::X, cap.x), (Vec2::Y, cap.y)] {
        if c < UNBOUNDED_CAP {
            cap_planes[cap_count] = ConstraintPlane2d {
                normal: n,
                offset: -c,
            };
            cap_planes[cap_count + 1] = ConstraintPlane2d {
                normal: -n,
                offset: -c,
            };
            cap_count += 2;
        }
    }

    let feasible = |v: Vec2| {
        v.is_finite()
            && (cap.x >= UNBOUNDED_CAP || abs_f32(v.x) <= cap.x)
            && (cap.y >= UNBOUNDED_CAP || abs_f32(v.y) <= cap.y)
            && planes.iter().all(|p| {
                wide(p.normal).dot(wide(v)) >= f64::from(p.offset) && p.normal.dot(v) >= p.offset
            })
    };
    let input = wide(velocity);
    if feasible(velocity.flush_subnormal()) {
        return velocity.flush_subnormal();
    }
    let total = planes.len() + cap_count;
    let solve = |margin: DVec2| {
        project(input, total, |idx| {
            if idx < planes.len() {
                let p = planes[idx];
                let n = wide(p.normal);
                (
                    n,
                    f64::from(p.offset) + n.x.abs() * margin.x + n.y.abs() * margin.y,
                )
            } else {
                let p = cap_planes[idx - planes.len()];
                (wide(p.normal), f64::from(p.offset))
            }
        })
    };
    let Some(best) = solve(DVec2::ZERO) else {
        return Vec2::ZERO;
    };
    let rounded = narrow(best).min(cap).max(-cap).flush_subnormal();
    if feasible(rounded) {
        return rounded;
    }
    for step in [0., 0.25, 0.5, 1., 2., 4., 8.] {
        let Some(center) = (if step == 0. {
            Some(best)
        } else {
            solve(DVec2::new(best.x.abs(), best.y.abs()) * (step * f64::from(f32::EPSILON)))
        }) else {
            continue;
        };
        let scale = baryx_foundation::math::max_f64(center.x.abs(), center.y.abs());
        let zero_noise = 64. * f64::EPSILON * (scale + 1.);
        let ends = |x: f64| {
            let lo = narrow_down_f32(x);
            let hi = narrow_up_f32(x);
            let nonflushed = if x > 0. && hi < MIN_NONFLUSHED {
                MIN_NONFLUSHED
            } else if x < 0. && lo > -MIN_NONFLUSHED {
                -MIN_NONFLUSHED
            } else {
                hi
            };
            let snap_zero = if x.abs() <= zero_noise { 0. } else { lo };
            [lo.next_down(), lo, hi, hi.next_up(), nonflushed, snap_zero]
        };
        let mut closest = None;
        let mut error = f64::INFINITY;
        for x in ends(center.x) {
            for y in ends(center.y) {
                let v = Vec2::new(x, y).min(cap).max(-cap).flush_subnormal();
                let d = (wide(v) - best).length_squared();
                if d < error && feasible(v) {
                    closest = Some(v);
                    error = d;
                }
            }
        }
        if let Some(v) = closest {
            return v;
        }
    }
    Vec2::ZERO
}
/// Moving-query scratch. Retain across all target bodies and flush once. The caller
/// identifies supporting face hits and candidate edge/vertex hits explicitly.
/// Assign each hit its stable target_id before collecting across bodies.
/// Welding requires equal material and layer, a nearby coplanar witness and an
/// oblique normal in the face's outward hemisphere. Vertical steps survive.
#[derive(Default, Debug)]
pub struct InternalEdgeRemovingCollector2d {
    faces: Vec<(ShapeCastHit2d, u16, u32)>,
    edges: Vec<(ShapeCastHit2d, u16, u32)>,
}
impl InternalEdgeRemovingCollector2d {
    /// Test an edge against a supporting face with compatible material and layer.
    pub fn hides(
        face: ShapeCastHit2d,
        edge: ShapeCastHit2d,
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
                ShapeCastStatus2d::IterationCap | ShapeCastStatus2d::Separating
            )
            && edge.status != ShapeCastStatus2d::IterationCap
    }
    /// Empty moving-body collector.
    pub fn new() -> Self {
        Self::default()
    }
    /// Record a supporting face, regardless of which body provided it.
    pub fn add_face(&mut self, hit: ShapeCastHit2d, material: u16, layer: u32) {
        self.faces.push((hit, material, layer))
    }
    /// Defer an edge or vertex until all adjacent faces have been visited.
    pub fn add_edge(&mut self, hit: ShapeCastHit2d, material: u16, layer: u32) {
        self.edges.push((hit, material, layer))
    }
    /// Replace output with surviving hits. Radius bounds the tangential extent of
    /// a supporting patch. The normal tolerance is 0.1 mm. Reuses all scratch.
    pub fn flush(&mut self, radius: f32, out: &mut Vec<ShapeCastHit2d>) {
        out.clear();
        self.drain_with(radius, |hit| out.push(hit));
        out.sort_unstable_by(cmp_cast_hit_2d);
    }
    /// Discard an unfinished batch while retaining capacity.
    pub fn clear(&mut self) {
        self.faces.clear();
        self.edges.clear();
    }
    /// Visit surviving samples before sorting, allowing a world to lift their coordinates.
    pub fn drain_with(&mut self, radius: f32, mut emit: impl FnMut(ShapeCastHit2d)) {
        for (edge, mat, layer) in self.edges.drain(..) {
            let hidden = self
                .faces
                .iter()
                .any(|&(face, m, l)| Self::hides(face, edge, radius, mat == m && layer == l));
            if !hidden {
                emit(edge)
            }
        }
        for (hit, _, _) in self.faces.drain(..) {
            emit(hit)
        }
    }
}

fn perp(v: Vec2) -> Vec2 {
    Vec2::new(-v.y, v.x)
}

fn world(t: Transform2, p: Vec2) -> Vec2 {
    t.p + t.q.rotate(p)
}
/// Validated predictive contacts, with the same witnesses and speculative
/// distance semantics as [collide_shapes_2d].
pub fn collide_shape_2d(
    a: &Shape2d,
    ta: Transform2,
    b: &Shape2d,
    tb: Transform2,
    margin: f32,
    _mode: SimdMode,
) -> Manifold2d {
    collide_shapes_2d(a, ta, b, tb, margin)
}
/// Tests touching or penetration, respecting chain sidedness.
pub fn overlap_shape_2d(
    a: &Shape2d,
    ta: Transform2,
    b: &Shape2d,
    tb: Transform2,
    mode: SimdMode,
) -> bool {
    collide_shape_2d(a, ta, b, tb, 0., mode).point_count != 0
}
// Each solid is a convex core dilated by a disk. The separating direction lies
// on an edge normal or joins two vertices of the cores, including endpoints.
pub(crate) struct Core {
    v: [Vec2; 8],
    len: usize,
    pub(crate) r: f32,
}
impl Core {
    pub(crate) fn new(s: &Shape2d, t: Transform2) -> Self {
        let mut v = [Vec2::ZERO; 8];
        let (len, r) = match s {
            Shape2d::Scaled(scaled) => return Self::new(scaled.shape(), t),
            Shape2d::Circle(c) => {
                v[0] = c.center;
                (1, c.radius)
            }
            Shape2d::Capsule(c) => {
                v[0] = c.a;
                v[1] = c.b;
                (2, c.radius)
            }
            Shape2d::Segment(c) => {
                v[0] = c.a;
                v[1] = c.b;
                (2, 0.)
            }
            Shape2d::ChainSegment(c) => {
                v[0] = c.a;
                v[1] = c.b;
                (2, 0.)
            }
            Shape2d::Box(b) => {
                v = b.to_polygon().vertices;
                (4, 0.)
            }
            Shape2d::Polygon(p) => {
                v = p.vertices;
                (p.count as usize, p.radius)
            }
        };
        for p in &mut v[..len] {
            *p = world(t, *p)
        }
        Self { v, len, r }
    }
    pub(crate) fn points(&self) -> &[Vec2] {
        &self.v[..self.len]
    }
    fn edges(&self) -> impl Iterator<Item = (Vec2, Vec2)> + '_ {
        self.points()
            .iter()
            .enumerate()
            .map(|(i, &p)| (p, self.v[(i + 1) % self.len]))
    }
    fn support(&self, n: Vec2) -> Vec2 {
        let mut best = self.v[0];
        for &v in self.points() {
            if v.dot(n) > best.dot(n) {
                best = v
            }
        }
        best + n * self.r
    }
    fn separate(&self, b: &Self) -> (f32, Vec2, Vec2, Vec2) {
        let mut best = (f32::NEG_INFINITY, Vec2::ZERO, Vec2::ZERO, Vec2::ZERO);
        let mut test = |axis: Vec2| {
            let n = axis.normalize_or_zero();
            if n == Vec2::ZERO {
                return;
            }
            let x = self.support(-n);
            let y = b.support(n);
            let gap = (x - y).dot(n);
            if gap > best.0 {
                best = (gap, n, x, y)
            }
        };
        for (x, y) in self.edges().chain(b.edges()) {
            let n = perp(y - x);
            test(n);
            test(-n)
        }
        for &x in self.points() {
            for &y in b.points() {
                test(x - y)
            }
        }
        test(Vec2::Y);
        best
    }
}
/// Oriented target surface and reverse-side flag for a target-to-query normal.
pub fn target_surface_2d(shape: &Shape2d, tb: Transform2, n: Vec2) -> (Vec2, bool) {
    match shape.primitive() {
        Shape2d::ChainSegment(c) => (tb.q.rotate(c.outward_normal()), false),
        Shape2d::Segment(s) => {
            let out = tb.q.rotate(perp(s.b - s.a).normalize_or_zero());
            let back = out.dot(n) < 0.;
            (if back { -out } else { out }, back)
        }
        _ => (n, false),
    }
}
/// Cast a convex solid against a solid, two-sided segment or one-sided chain.
pub fn cast_shape_2d(
    a: &Shape2d,
    ta: Transform2,
    d: Vec2,
    b: &Shape2d,
    tb: Transform2,
    end: f32,
    mode: SimdMode,
) -> Option<ShapeCastHit2d> {
    // Use the same rounded-box solution as the world collector. The
    // iterative angular/CCD API keeps its explicit iteration budget.
    if let Shape2d::Box(rect) = b.primitive()
        && tb.q == Rot2::IDENTITY
        && ta.p.is_finite()
        && tb.p.is_finite()
        && (0.0..=1.).contains(&end)
        && rect.validate().is_ok()
        && let Some(sweep) = LinearRoundedBoxSweep2d::new(a, ta.q, d)
        && let Some(hit) = sweep.cast_relative(*rect, wide(tb.p) - wide(ta.p), ta.p, end)
    {
        return hit;
    }
    cast_shape_nonlinear_2d(a, ta, d, 0., b, tb, end, 64, mode)
}
/// Conservative advancement with signed counterclockwise rotation in radians
/// about the query transform origin. Each iteration bounds angular point speed.
#[allow(clippy::too_many_arguments)]
pub fn cast_shape_nonlinear_2d(
    a: &Shape2d,
    start: Transform2,
    d: Vec2,
    angle: f32,
    b: &Shape2d,
    target: Transform2,
    end: f32,
    iterations: u32,
    mode: SimdMode,
) -> Option<ShapeCastHit2d> {
    cast_shape_about_2d(
        a,
        start,
        Vec2::ZERO,
        d,
        angle,
        b,
        target,
        end,
        iterations,
        mode,
    )
}
/// Like the nonlinear cast, with a query-local offset from a translating
/// rotation pivot to the shape origin. Used for compound bullet fixtures.
#[allow(clippy::too_many_arguments)]
pub fn cast_shape_about_2d(
    a: &Shape2d,
    start: Transform2,
    arm: Vec2,
    d: Vec2,
    angle: f32,
    b: &Shape2d,
    target: Transform2,
    end: f32,
    iterations: u32,
    _mode: SimdMode,
) -> Option<ShapeCastHit2d> {
    cast_relative_2d(
        a,
        start,
        arm,
        d,
        angle,
        b,
        wide(target.p) - wide(start.p),
        target.q,
        Vec2::ZERO,
        0.,
        end,
        iterations,
    )
}
/// Sweep two rotating fixtures in the query pivot's translating frame. The target
/// pivot offset is relative to the initial query pivot, in double precision.
/// Arms are in fixture axes. Witnesses exclude the target's linear translation.
#[allow(clippy::too_many_arguments)]
pub fn cast_relative_2d(
    a: &Shape2d,
    start: Transform2,
    arm: Vec2,
    d: Vec2,
    angle: f32,
    b: &Shape2d,
    offset: DVec2,
    target_q: Rot2,
    target_arm: Vec2,
    target_angle: f32,
    end: f32,
    iterations: u32,
) -> Option<ShapeCastHit2d> {
    let a = &crate::ValidatedShape2d::try_new(a.clone()).ok()?;
    let b = &crate::ValidatedShape2d::try_new(b.clone()).ok()?;
    cast_validated_relative_2d(
        a,
        start,
        arm,
        d,
        angle,
        b,
        offset,
        target_q,
        target_arm,
        target_angle,
        end,
        iterations,
    )
}

/// Relative sweep of two validated world fixtures.
#[doc(hidden)]
#[allow(clippy::too_many_arguments)]
pub fn cast_validated_relative_2d(
    validated_a: &crate::ValidatedShape2d,
    start: Transform2,
    arm: Vec2,
    d: Vec2,
    angle: f32,
    validated_b: &crate::ValidatedShape2d,
    offset: DVec2,
    target_q: Rot2,
    target_arm: Vec2,
    target_angle: f32,
    end: f32,
    iterations: u32,
) -> Option<ShapeCastHit2d> {
    let target = Transform2 {
        q: target_q,
        p: Vec2::ZERO,
    };
    if !arm.is_finite()
        || !offset.is_finite()
        || !target_arm.is_finite()
        || !target_angle.is_finite()
    {
        return None;
    }
    let (a, b) = (validated_a.primitive(), validated_b.primitive());
    if !valid_tf(start)
        || !valid_tf(target)
        || !d.is_finite()
        || !angle.is_finite()
        || !(0.0..=1.).contains(&end)
        || matches!(a, Shape2d::Segment(_) | Shape2d::ChainSegment(_))
    {
        return None;
    }
    if iterations >= 2
        && angle == 0.
        && target_angle == 0.
        && arm == Vec2::ZERO
        && target_arm == Vec2::ZERO
        && target_q == Rot2::IDENTITY
        && let (Shape2d::Circle(circle), Shape2d::Box(rect)) = (a, b)
        && circle.center == Vec2::ZERO
        && let Some(hit) =
            circle_box_face(start.p, d, offset, circle.radius, rect.half_extents, end)
    {
        return Some(hit);
    }
    // The round skin is rotation invariant. Only the core contributes angular speed.
    let spin_bound = |shape, arm: Vec2, angle: f32| {
        Core::new(shape, Transform2::default())
            .points()
            .iter()
            .map(|v| (*v + arm).length() as f64)
            .fold(0., max_f64)
            * angle.abs() as f64
    };
    let spin = spin_bound(a, arm, angle) + spin_bound(b, target_arm, target_angle);
    let end = end as f64;
    let motion = wide(d);
    let mut separating = None;
    let mut rejected = false;
    if !spin.is_finite() {
        return None;
    }
    let mut time = 0.0_f64;
    let mut last = None;
    const EPS: f32 = 4.0e-6;
    for _ in 0..iterations.min(4096) {
        let shift = motion * time;
        let origin = wide(start.p) + shift;
        let relative = offset - shift;
        let mut ta = Transform2 {
            p: Vec2::ZERO,
            q: if angle == 0. || time == 0. {
                start.q
            } else {
                (Rot2::from_radians((angle as f64 * time) as f32) * start.q).normalize()
            },
        };
        ta.p = ta.q.rotate(arm);
        let q = if target_angle == 0. || time == 0. {
            target.q
        } else {
            (Rot2::from_radians((target_angle as f64 * time) as f32) * target.q).normalize()
        };
        let target_local = Transform2 {
            q,
            p: q.rotate(target_arm),
        };
        let target_core = Core::new(b, target_local);
        let tb = Transform2 {
            q,
            p: narrow(relative + wide(target_local.p)),
        };
        let ca = Core::new(a, ta);
        let (mut gap, mut n, mut x, mut y) = ca.separate(&Core::new(b, tb));
        if !gap.is_finite() {
            return None;
        }
        let mut feature = FeatureId::default();
        let mut status = ShapeCastStatus2d::IterationCap;
        if gap > EPS {
            rejected = false;
        }
        if gap <= EPS && !rejected {
            let m = crate::collide_validated_shapes_2d(validated_a, ta, validated_b, tb, EPS * 2.);
            let relative_speed =
                |x: Vec2| d + perp(x) * angle - perp(x - narrow(relative)) * target_angle;
            let speed = |anchor| (-m.normal).dot(relative_speed(world(ta, anchor)));
            if let Some(p) = m.points().iter().min_by(|p, q| {
                let initial = if time == 0. {
                    (p.separation >= 0.)
                        .cmp(&(q.separation >= 0.))
                        .then_with(|| speed(p.local_anchor_a).total_cmp(&speed(q.local_anchor_a)))
                } else {
                    Ordering::Equal
                };
                initial
                    .then(p.separation.total_cmp(&q.separation))
                    .then(p.feature_id.cmp(&q.feature_id))
            }) {
                x = world(ta, p.local_anchor_a);
                y = world(tb, p.local_anchor_b);
                gap = p.separation;
                n = -m.normal;
                feature = p.feature_id;
            } else if let Shape2d::ChainSegment(chain) = b {
                last = None;
                let chain = chain.sanitized();
                let a = world(tb, chain.a);
                let b = world(tb, chain.b);
                let query =
                    ca.points().iter().fold(Vec2::ZERO, |sum, &p| sum + p) * (1. / ca.len as f32);
                let speed = spin + d.length() as f64;
                if speed == 0. || time >= end {
                    return separating;
                }
                if q.rotate(chain.outward_normal()).dot(query - a) > 0. {
                    // The ghost owns the endpoint. Re-clip at the first possible
                    // Voronoi crossing, even if we never exit the rounded skin.
                    let edge = (b - a).normalize_or_zero();
                    let (endpoint, inward, adjacent) = if (query - a).dot(edge) <= 0. {
                        (a, edge, q.rotate(chain.a - chain.ghost1))
                    } else {
                        (b, -edge, q.rotate(chain.b - chain.ghost2))
                    };
                    let crossing = |axis: Vec2| {
                        let gap = ca
                            .points()
                            .iter()
                            .map(|&p| (endpoint - p).dot(axis))
                            .fold(f32::INFINITY, min_f32);
                        if gap < 0. {
                            return f64::INFINITY;
                        }
                        let rate = if spin == 0. {
                            d.dot(axis) as f64
                        } else {
                            speed + (target_angle.abs() * (query - endpoint).length()) as f64
                        };
                        if rate <= 0. {
                            f64::INFINITY
                        } else {
                            max_f64(gap as f64, EPS as f64) / rate
                        }
                    };
                    let step = min_f64(crossing(inward), crossing(adjacent.normalize_or_zero()));
                    if step.is_finite() {
                        if time + step > end {
                            return separating;
                        }
                        time += step;
                        continue;
                    }
                }
                if spin == 0. {
                    return separating;
                }
                rejected = true;
            }
            status = if rejected {
                ShapeCastStatus2d::IterationCap
            } else if time == 0. && gap < 0. {
                ShapeCastStatus2d::InitialOverlap
            } else if angle == 0. && target_angle == 0. && d == Vec2::ZERO {
                ShapeCastStatus2d::ZeroMotion
            } else if time == 0. && n.dot(relative_speed(x)) > 0. {
                ShapeCastStatus2d::Separating
            } else {
                ShapeCastStatus2d::Hit
            };
        }
        let (surface, back_face) = target_surface_2d(b, tb, n);
        let hit = ShapeCastHit2d {
            target_id: 0,
            translation: (angle == 0.).then_some(d),
            fraction: flush_subnormal_f32(narrow_down_f32(time)),
            witness_query: narrow(origin + wide(x)),
            witness_target: narrow(origin + wide(y)),
            contact_normal: n.flush_subnormal(),
            surface_normal: surface.flush_subnormal(),
            separation: flush_subnormal_f32(gap),
            feature,
            subshape: 0,
            status,
            back_face,
        };
        if !hit.witness_query.is_finite() || !hit.witness_target.is_finite() || !gap.is_finite() {
            return None;
        }
        if status == ShapeCastStatus2d::Separating && spin > 0. {
            separating = Some(hit);
            rejected = true;
        } else if status != ShapeCastStatus2d::IterationCap {
            return Some(hit);
        }
        // A rejected interval also invalidates the preceding approach sample.
        if rejected {
            last = None;
        } else {
            last = Some(hit);
        }
        let step = if rejected {
            if time >= end {
                return separating;
            }
            // Skip only this connected contact interval. Penetration divided by
            // the maximum point speed bounds time to exit. Cross the tolerance
            // band in bounded increments, then resume ordinary advancement.
            let speed = spin + d.length() as f64;
            let mut skip = max_f64(-gap as f64, 2. * EPS as f64) / speed;
            // A circle crossing a fixed edge cannot reenter from the front
            // while its normal speed stays positive and its center projects
            // onto the segment. Bound the first reversal by |omega| * spin.
            if let (Shape2d::Circle(_), Shape2d::ChainSegment(chain)) = (a, b)
                && target_angle == 0.
                && spin > 0.
            {
                let center = ca.points()[0];
                let normal = q.rotate(chain.outward_normal());
                let tangent = -perp(normal);
                let room = min_f32(
                    (center - world(tb, chain.a)).dot(tangent),
                    (world(tb, chain.b) - center).dot(tangent),
                );
                let rate = (d + perp(center) * angle).dot(normal);
                skip = max_f64(
                    skip,
                    min_f64(
                        f64::from(room) / speed,
                        f64::from(rate) / (f64::from(angle.abs()) * spin),
                    ),
                );
            }
            skip
        } else {
            // Evaluate the support plane before adding the relative translation
            // or rounding either skin. (1+|n|^2)/2 bounds |n| from above.
            let axis = wide(n);
            let len = (1. + axis.length_squared()) * 0.5;
            let near = ca
                .points()
                .iter()
                .map(|&p| wide(p).dot(axis))
                .fold(f64::INFINITY, min_f64);
            let far = target_core
                .points()
                .iter()
                .map(|&p| wide(p).dot(axis))
                .fold(f64::NEG_INFINITY, max_f64);
            let lower =
                near - far - relative.dot(axis) - (ca.r as f64 + target_core.r as f64) * len;
            let speed = spin * len - motion.dot(axis);
            if lower <= 0. {
                break;
            }
            if speed <= 0. || time >= end || lower > (end - time) * speed + EPS as f64 {
                return separating;
            }
            lower / speed
        };
        let next = min_f64((time + step).next_down(), end);
        if next <= time {
            break;
        }
        time = next;
    }
    last.or(separating)
}
// With both transverse endpoints strictly inside the open face, convexity
// keeps the entire translation in that span. The supporting plane is then
// the exact first feature. Leave tolerance-band and grazing cases to SAT.
fn circle_box_face(
    origin: Vec2,
    d: Vec2,
    offset: DVec2,
    radius: f32,
    half: Vec2,
    end: f32,
) -> Option<ShapeCastHit2d> {
    const EPS: f64 = 4.0e-6;
    let scale = offset.x.abs()
        + offset.y.abs()
        + f64::from(d.x.abs())
        + f64::from(d.y.abs())
        + f64::from(radius)
        + f64::from(half.x)
        + f64::from(half.y);
    let tol = max_f64(EPS, 64.0 * f64::EPSILON * scale);
    // Fall back to general advancement whenever huge coordinates or displacements
    // risk f64 cancellation around the supporting face.
    if !tol.is_finite() || tol >= 1.0e-3 {
        return None;
    }
    let inside = |p: f64, delta: f32, extent: f32| {
        let limit = f64::from(extent) - tol;
        limit > 0.0 && p.abs() < limit && (p - f64::from(delta) * f64::from(end)).abs() < limit
    };
    let (axis, distance, speed, extent, face) = if d.x != 0. && inside(offset.y, d.y, half.y) {
        (Vec2::X, offset.x, d.x, half.x, if d.x > 0. { 3 } else { 1 })
    } else if d.y != 0. && inside(offset.x, d.x, half.x) {
        (Vec2::Y, offset.y, d.y, half.y, if d.y > 0. { 0 } else { 2 })
    } else {
        return None;
    };
    let sign = if speed > 0. { 1. } else { -1. };
    let sum = f64::from(extent) + f64::from(radius);
    let dist_s = distance * sign;
    let travel = f64::from(speed.abs()) * f64::from(end);
    let gap = dist_s - sum;
    if !gap.is_finite() || gap <= tol || gap + tol > travel {
        return None;
    }
    let time = gap / f64::from(speed.abs());
    if !time.is_finite() || time < 0.0 || time > f64::from(end) {
        return None;
    }
    let normal = axis * -(sign as f32);
    let witness_query = narrow(wide(origin) + wide(d) * time - wide(normal) * f64::from(radius));
    let target_center = wide(origin) + offset;
    let witness_target = if axis == Vec2::X {
        narrow(DVec2::new(
            target_center.x - sign * f64::from(extent),
            f64::from(origin.y) + f64::from(d.y) * time,
        ))
    } else {
        narrow(DVec2::new(
            f64::from(origin.x) + f64::from(d.x) * time,
            target_center.y - sign * f64::from(extent),
        ))
    };
    (witness_query.is_finite() && witness_target.is_finite()).then_some(ShapeCastHit2d {
        fraction: flush_subnormal_f32(narrow_down_f32(time.next_down())),
        witness_query,
        witness_target,
        contact_normal: normal.flush_subnormal(),
        surface_normal: normal.flush_subnormal(),
        translation: Some(d),
        separation: 0.,
        target_id: 0,
        subshape: 0,
        feature: FeatureId::new(face, 0, true),
        status: ShapeCastStatus2d::Hit,
        back_face: false,
    })
}
pub use crate::distance::project_point_2d;

#[cfg(test)]
mod tests {
    extern crate std;
    use super::*;
    use crate::{ChainSegment2d, Circle2d};
    std::thread_local! {
        pub(super) static PLANE_STEPS_2D: core::cell::Cell<usize> = const { core::cell::Cell::new(0) };
    }

    #[test]
    fn support_alignment_breaks_ties_before_primitive_id() {
        let ball = Shape2d::Circle(Circle2d::try_new(0.5).unwrap());
        let id = Transform2::IDENTITY;
        let other = Transform2 { p: -Vec2::Y, ..id };
        let patch = collide_shapes_2d(&ball, id, &ball, other, 0.);
        let face = ShapeCastHit2d::from_manifold(&patch, 0, id, other, 8).unwrap();
        let mut edge = face;
        edge.subshape = 1;
        edge.contact_normal = Vec2::new(0.6, 0.8);
        assert!(cmp_cast_hit_2d(&face, &edge).is_lt());
        assert!(InternalEdgeRemovingCollector2d::hides(
            face, edge, 0.5, true
        ));
        assert!(!InternalEdgeRemovingCollector2d::hides(
            face, edge, 0.5, false
        ));
    }

    #[test]
    fn rotating_chain_back_face_never_blocks_at_iteration_cap() {
        let chain = Shape2d::ChainSegment(
            ChainSegment2d::try_new(-Vec2::X * 4., -Vec2::X * 2., Vec2::X * 2., Vec2::X * 4.)
                .unwrap(),
        );
        let circle = Shape2d::Circle(Circle2d::try_new(0.5).unwrap());
        for y in [0.25, 0.75] {
            let hit = cast_relative_2d(
                &circle,
                Transform2::IDENTITY,
                Vec2::ZERO,
                Vec2::Y,
                0.,
                &chain,
                DVec2::new(0., y),
                Rot2::IDENTITY,
                Vec2::ZERO,
                0.05,
                1.,
                8,
            );
            assert_eq!(hit, None, "initial offset {y}");
        }
    }

    #[test]
    fn rotating_graze_retains_initial_separating_witness() {
        let circle = Shape2d::Circle(Circle2d::try_new(0.5).unwrap());
        // The pivot sends the circle nearly tangent to the target at t=0.
        for budget in [1, 2, 8] {
            let hit = cast_relative_2d(
                &circle,
                Transform2::IDENTITY,
                Vec2::X,
                Vec2::X * 0.001,
                1.,
                &circle,
                DVec2::ZERO,
                Rot2::IDENTITY,
                Vec2::ZERO,
                0.,
                1.,
                budget,
            )
            .unwrap();
            assert_eq!(hit.status, ShapeCastStatus2d::Separating);
            assert_eq!(hit.fraction, 0.);
        }
    }

    #[test]
    fn acute_offset_intersection_survives_redundant_and_inactive_walls() {
        let slope = 1. / 4096.;
        let mut walls = [ConstraintPlane2d {
            normal: Vec2::X,
            offset: 1.,
        }; 130];
        for (i, p) in walls.iter_mut().enumerate().skip(65) {
            *p = ConstraintPlane2d {
                normal: Vec2::Y + Vec2::X * (i as f32),
                offset: -100.,
            };
        }
        walls[129] = ConstraintPlane2d {
            normal: Vec2::new(-1., slope),
            offset: -1. + slope,
        };
        for _ in 0..2 {
            assert_eq!(
                solve_planes_2d(&walls, -Vec2::Y, Vec2::splat(5.)),
                Vec2::splat(1.)
            );
            assert_eq!(
                solve_planes_2d(&walls, -Vec2::Y, Vec2::new(10., 0.5)),
                Vec2::ZERO
            );
            walls.reverse();
        }
    }

    #[test]
    fn spiral_planes_and_infeasible_early_exit_stay_linear_in_2d() {
        const N: usize = 600;
        let mut planes = alloc::vec::Vec::with_capacity(N + 1);
        for i in 0..N {
            let a = (i as f32) * 0.01;
            let (s, c) = baryx_foundation::math::sin_cos(a);
            planes.push(ConstraintPlane2d {
                normal: Vec2::new(c, s),
                offset: -1.0,
            });
        }
        PLANE_STEPS_2D.set(0);
        let v = solve_planes_2d(&planes, Vec2::new(10.0, 0.0), Vec2::splat(100.0));
        let steps_feasible = PLANE_STEPS_2D.get();
        assert!(v.is_finite());
        assert!(
            steps_feasible < N * 40,
            "2D Seidel degraded on {N} ordered planes: {steps_feasible} inner steps"
        );

        // Add contradicting wall -> infeasible must early-exit on first solve without 6 retries.
        planes.push(ConstraintPlane2d {
            normal: Vec2::X,
            offset: 2.0,
        });
        planes.push(ConstraintPlane2d {
            normal: -Vec2::X,
            offset: 2.0,
        });
        PLANE_STEPS_2D.set(0);
        assert_eq!(
            solve_planes_2d(&planes, Vec2::new(10.0, 0.0), Vec2::splat(100.0)),
            Vec2::ZERO
        );
        assert!(
            PLANE_STEPS_2D.get() < N * 40,
            "infeasible 2D planes caused excessive steps: {}",
            PLANE_STEPS_2D.get()
        );

        // Subnormal positive offset must not lock to zero under flush_subnormal.
        let sub_plane = [ConstraintPlane2d {
            normal: Vec2::Y,
            offset: 5e-21,
        }];
        let out = solve_planes_2d(&sub_plane, Vec2::ZERO, Vec2::splat(10.0));
        assert!(
            out.y >= 1e-20,
            "expected non-flushed positive y, got {out:?}"
        );
    }

    #[test]
    fn analytical_circle_box_face_rejects_large_offset_cancellation_false_positive() {
        let huge = (1u64 << 53) as f64;
        let query = Shape2d::Circle(Circle2d::try_new(0.5).unwrap());
        let target = Shape2d::Box(crate::Box2d::try_new(Vec2::splat(0.5)).unwrap());
        // Exact gap at t=1 is (huge + 2.0) - huge - (0.5 + 0.5) = 1.0 m, yet naive f64
        // `(huge + 2.0) - 1.0` rounds to even `huge == travel` and falsely reports a hit.
        assert!(
            circle_box_face(
                Vec2::ZERO,
                Vec2::new(huge as f32, 0.),
                DVec2::new(huge + 2.0, 0.0),
                0.5,
                Vec2::splat(0.5),
                1.0,
            )
            .is_none(),
            "analytical fast path must fall back when scale risks f64 cancellation"
        );
        let hit = cast_relative_2d(
            &query,
            Transform2::IDENTITY,
            Vec2::ZERO,
            Vec2::new(huge as f32, 0.),
            0.,
            &target,
            DVec2::new(huge + 2.0, 0.0),
            Rot2::IDENTITY,
            Vec2::ZERO,
            0.,
            1.0,
            128,
        );
        assert!(
            hit.is_none(),
            "circle ending 1.0 m short of box face must not report a hit: {hit:?}"
        );
        // Normal-scale head-on impact still hits with target witness strictly on the box face.
        let hit = circle_box_face(
            Vec2::new(-5.0, 0.0),
            Vec2::new(10.0, 0.0),
            DVec2::new(5.0, 0.0),
            0.5,
            Vec2::new(1.0, 1.0),
            1.0,
        )
        .expect("normal-scale analytical hit");
        assert!((hit.fraction - 0.35).abs() < 1e-5);
        assert!((hit.witness_target.x - (-1.0)).abs() < 1e-5);
        assert_eq!(hit.contact_normal, -Vec2::X);
    }
}
