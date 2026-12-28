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
#[derive(Clone, Copy, Default)]
struct PlaneRow {
    normal: DVec2,
    offset: f64,
    inv_norm_sq: f64,
    push: f64,
}
impl PlaneRow {
    fn new(p: ConstraintPlane2d) -> Self {
        let normal = wide(p.normal);
        // Fold normalization into the diagonal once. The original coefficients
        // remain exact in f64 even for very short or nearly parallel normals.
        let inv_norm_sq = if normal == DVec2::ZERO {
            0.
        } else {
            1. / normal.length_squared()
        };
        Self {
            normal,
            offset: p.offset.into(),
            inv_norm_sq,
            push: 0.,
        }
    }
    fn project(&mut self, v: &mut DVec2) -> f64 {
        let residual = self.offset - self.normal.dot(*v);
        let next = max_f64(0., self.push + residual * self.inv_norm_sq);
        let delta = next - self.push;
        self.push = next;
        *v += self.normal * delta;
        delta
    }
}

// A narrow wedge can take arbitrarily many alternating projections. Clip the
// last pushing wall's tangent against all rows in one pass. Accept the result
// only if the displacement lies in the cone of the active inward normals.
fn polish_wall(
    wall: ConstraintPlane2d,
    input: DVec2,
    rows: impl Iterator<Item = ConstraintPlane2d>,
) -> Option<DVec2> {
    let n = wide(wall.normal);
    let h = f64::from(wall.offset);
    let tangent = DVec2::new(-n.y, n.x);
    let target = tangent.dot(input);
    let mut lo = f64::NEG_INFINITY;
    let mut hi = f64::INFINITY;
    let mut point = (tangent * target + n * h) * (1. / n.length_squared());
    let mut blocker = None;
    for row in rows {
        let m = wide(row.normal);
        let k = f64::from(row.offset);
        let det = n.perp_dot(m);
        if det == 0. {
            let (a, b) = if n.x.abs() >= n.y.abs() {
                (n.x, m.x)
            } else {
                (n.y, m.y)
            };
            if (b * h - k * a) * a < 0. {
                return None;
            }
            continue;
        }
        // Compare absolute tangent coordinates. Subtracting a distant foot
        // first can invert the interval at a shared vertex.
        let crossing = DVec2::new((h * m.y - k * n.y) / det, (k * n.x - h * m.x) / det);
        let t = tangent.dot(crossing);
        if det > 0. {
            if t <= lo {
                continue;
            }
            lo = t;
        } else {
            if t >= hi {
                continue;
            }
            hi = t;
        }
        if lo > hi {
            return None;
        }
        if (det > 0. && t >= target) || (det < 0. && t <= target) {
            point = crossing;
            blocker = Some((m, det));
        }
    }
    let displacement = point - input;
    let optimal = match blocker {
        Some((m, det)) => {
            displacement.perp_dot(m) / det >= 0. && n.perp_dot(displacement) / det >= 0.
        }
        None => n.dot(displacement) >= 0.,
    };
    optimal.then_some(point)
}

/// Project onto velocity half-spaces and absolute per-axis speed caps. Bounded
/// dual projected Gauss-Seidel retains up to 64 wall impulses on the stack.
/// Larger sets stream primal projections. Invalid inputs, conflicting constraints
/// or failure to find a feasible rounded velocity stop the body. Use finite caps.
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
    let cap = max_velocity.abs();
    let mut cap_planes = [ConstraintPlane2d::fixed(Vec2::ZERO); 4];
    let mut cap_count = 0usize;
    for (n, c) in [(Vec2::X, cap.x), (Vec2::Y, cap.y)] {
        if c < f32::MAX {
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
    let constraints = || planes.iter().chain(&cap_planes[..cap_count]).copied();
    let feasible = |v: Vec2| {
        v.is_finite()
            && abs_f32(v.x) <= cap.x
            && abs_f32(v.y) <= cap.y
            && planes.iter().all(|p| {
                wide(p.normal).dot(wide(v)) >= f64::from(p.offset) && p.normal.dot(v) >= p.offset
            })
    };
    let input = wide(velocity);
    if feasible(velocity.flush_subnormal()) {
        return velocity.flush_subnormal();
    }
    const MAX_WALLS: usize = 64;
    let mut cache = [PlaneRow::default(); MAX_WALLS + 4];
    let dual = planes.len() <= MAX_WALLS;
    if dual {
        for (row, p) in cache.iter_mut().zip(constraints()) {
            *row = PlaneRow::new(p);
        }
    }
    let mut best = input;
    let mut solved = false;
    for iteration in 0..32 {
        let mut active = None;
        let mut changed = false;
        for (i, p) in constraints().enumerate() {
            let delta = if dual {
                cache[i].project(&mut best)
            } else {
                PlaneRow::new(p).project(&mut best)
            };
            changed |= delta != 0.;
            if delta > 0. {
                active = Some(p);
            }
        }
        if !changed {
            solved = feasible(narrow(best));
            break;
        }
        if matches!(iteration, 0 | 3 | 15 | 31)
            && let Some(wall) = active
            && let Some(v) = polish_wall(wall, input, constraints())
        {
            best = v;
            solved = true;
            break;
        }
    }
    // Several redundant rows can keep exchanging impulses for the entire
    // iteration budget. Certify the minimum on one supporting wall at a time.
    // There are at most 68 cached rows, independent of the input length.
    if dual && !solved {
        // A temporarily slack row can still support the optimum once a
        // redundant impulse is retracted, so include zero-impulse rows too.
        if let Some(v) = constraints()
            .filter(|p| p.normal != Vec2::ZERO)
            .find_map(|wall| polish_wall(wall, input, constraints()))
        {
            best = v;
        }
    }
    if !best.is_finite() {
        return Vec2::ZERO;
    }
    // Nearest rounding can put a boundary solution just outside a wall.
    // Prefer a feasible corner of its f32 rounding cell (or 1-ULP ring) when one exists.
    let mut rounded = narrow(best).min(cap).max(-cap).flush_subnormal();
    if !feasible(rounded) {
        let mut found = false;
        let mut error = f64::INFINITY;
        let lo_x = narrow_down_f32(best.x);
        let hi_x = narrow_up_f32(best.x);
        let lo_y = narrow_down_f32(best.y);
        let hi_y = narrow_up_f32(best.y);
        for x in [lo_x, hi_x] {
            for y in [lo_y, hi_y] {
                let v = Vec2::new(x, y).flush_subnormal();
                let diff = (wide(v) - best).length_squared();
                if diff < error && feasible(v) {
                    rounded = v;
                    error = diff;
                    found = true;
                }
            }
        }
        if !found {
            let xs = [lo_x.next_down(), lo_x, hi_x, hi_x.next_up()];
            let ys = [lo_y.next_down(), lo_y, hi_y, hi_y.next_up()];
            for x in xs {
                for y in ys {
                    let v = Vec2::new(x, y).flush_subnormal();
                    let diff = (wide(v) - best).length_squared();
                    if diff < error && feasible(v) {
                        rounded = v;
                        error = diff;
                        found = true;
                    }
                }
            }
            if !found {
                rounded = Vec2::ZERO;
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
/// Validated predictive contacts, with normals from A to B. Two segments
/// report a zero-depth witness at their intersection (the first shared point
/// along A for collinear overlap). Their margin is ignored.
pub fn collide_shape_2d(
    a: &Shape2d,
    ta: Transform2,
    b: &Shape2d,
    tb: Transform2,
    margin: f32,
    _mode: SimdMode,
) -> Manifold2d {
    if !valid_tf(ta)
        || !valid_tf(tb)
        || a.validate().is_err()
        || b.validate().is_err()
        || !margin.is_finite()
        || margin < 0.
    {
        return Manifold2d::default();
    }
    if let (Shape2d::Segment(sa), Shape2d::Segment(sb)) = (a.primitive(), b.primitive()) {
        return segment_intersection(*sa, ta, *sb, tb);
    }
    let mut m = collide_shapes_2d(
        a,
        Transform2 {
            p: Vec2::ZERO,
            ..ta
        },
        b,
        Transform2 {
            p: tb.p - ta.p,
            ..tb
        },
        margin,
    );
    for p in m.points_mut() {
        p.point = (p.point + ta.p).flush_subnormal();
    }
    m
}
// Zero-thickness query pairs have an intersection witness but no penetration depth.
fn segment_intersection(
    a: crate::Segment2d,
    ta: Transform2,
    b: crate::Segment2d,
    tb: Transform2,
) -> Manifold2d {
    let x = wide(ta.q.rotate(a.a));
    let offset = wide(tb.p) - wide(ta.p);
    let y = wide(tb.q.rotate(b.a));
    let z = wide(tb.q.rotate(b.b));
    let pair = crate::distance::closest_points_segments_2d(
        x,
        wide(ta.q.rotate(a.b)),
        offset + y,
        offset + z,
    );
    if pair.a != pair.b {
        return Manifold2d::default();
    }
    let p = pair.a;
    let v = z - y;
    let mut m = Manifold2d {
        normal: -perp(narrow(v)).normalize_or_zero(),
        point_count: 1,
        ..Default::default()
    };
    m.points[0].local_anchor_a = ta.q.inv_rotate(narrow(p));
    m.points[0].local_anchor_b = tb.q.inv_rotate(narrow(p - (wide(tb.p) - wide(ta.p))));
    m.points[0].point = narrow(wide(ta.p) + p);
    m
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
        let (len, r) = match *s {
            Shape2d::Scaled(ref scaled) => return Self::new(scaled.shape(), t),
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
    let (a, b) = (a.primitive(), b.primitive());
    if !valid_tf(start)
        || !valid_tf(target)
        || !d.is_finite()
        || !angle.is_finite()
        || !(0.0..=1.).contains(&end)
        || matches!(a, Shape2d::Segment(_) | Shape2d::ChainSegment(_))
    {
        return None;
    }
    a.validate().ok()?;
    b.validate().ok()?;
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
            let m = collide_shapes_2d(a, ta, b, tb, EPS * 2.);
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
pub use crate::distance::project_point_2d;

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{ChainSegment2d, Circle2d};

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
}
