//! Continuous convex queries and moving-body seam filtering.
use crate::precision::{Vector64, wide};
use crate::{FeatureId, Manifold2d, Shape2d, collide_shapes_2d, point_in_shape_2d};
use alloc::vec::Vec;
use baryx_foundation::{
    math::{
        DVec2, Rot2, Transform2, Vec2, abs_f32, clamp_f32, clamp_f64, flush_subnormal_f32, max_f64,
        min_f64, narrow_down_f32, narrow_up_f32,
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
        if !valid(query)
            || !valid(target)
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
/// Earlier fractions then deeper contacts then stable target, primitive and feature IDs.
pub fn cmp_cast_hit_2d(a: &ShapeCastHit2d, b: &ShapeCastHit2d) -> Ordering {
    (a.fraction + 0.)
        .total_cmp(&(b.fraction + 0.))
        .then((a.separation + 0.).total_cmp(&(b.separation + 0.)))
        .then(a.target_id.cmp(&b.target_id))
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
}
impl PointProjection2d {
    fn invalid() -> Self {
        Self {
            point: Vec2::ZERO,
            distance: f32::INFINITY,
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
/// Euclidean projection onto the feasible velocity region with absolute per-axis
/// speed caps. Enumerates independent active sets, including the cap planes, so
/// a later slide cannot reintroduce motion into an earlier wall. Infeasible
/// systems and invalid inputs stop the body. Use finite caps.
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
    let constraints = || {
        planes
            .iter()
            .copied()
            .chain(cap_planes[..cap_count].iter().copied())
            .filter_map(|p| {
                let n = wide(p.normal);
                let scale = max_f64(n.x.abs(), n.y.abs());
                (scale > 0.).then(|| (n.scale(1. / scale), p.offset as f64 / scale))
            })
    };
    let input = wide(velocity);
    if constraints().all(|(n, o)| n.dot(input) >= o) {
        return velocity.flush_subnormal();
    }
    let mut best = DVec2::ZERO;
    let mut cost = f64::INFINITY;
    let mut consider = |mut v: DVec2| {
        if !v.is_finite() {
            return;
        }
        // Allow only dot-product roundoff, repair in wide precision, then re-verify
        // that repairing a later constraint did not push `v` outside an earlier one.
        let mut nudged = false;
        for _ in 0..2 {
            let mut repaired = false;
            for (n, o) in constraints() {
                let deficit = o - n.dot(v);
                if deficit > 0. {
                    let magnitude = o.abs() + (n.x * v.x).abs() + (n.y * v.y).abs();
                    if deficit > 32. * f64::EPSILON * magnitude {
                        return;
                    }
                    v = v.add(n.scale(deficit / n.norm2()));
                    repaired = true;
                    nudged = true;
                }
            }
            if !repaired {
                break;
            }
        }
        if nudged {
            for (n, o) in constraints() {
                let deficit = o - n.dot(v);
                if deficit > 0. {
                    let magnitude = o.abs() + (n.x * v.x).abs() + (n.y * v.y).abs();
                    if deficit > 32. * f64::EPSILON * magnitude {
                        return;
                    }
                }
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
        let tangent = DVec2::new(-n.y, n.x).scale(n.cross(input));
        consider(tangent.add(n.scale(h)).scale(1. / n.norm2()));
        for (m, k) in constraints().take(i) {
            let det = n.cross(m);
            if det != 0. {
                consider(DVec2::new(
                    (h * m.y - k * n.y) / det,
                    (k * n.x - h * m.x) / det,
                ));
            }
        }
    }
    if !cost.is_finite() {
        return Vec2::ZERO;
    }
    // Nearest rounding can put a boundary solution just outside a wall.
    // Prefer a feasible corner of its f32 rounding cell (or 1-ULP ring) when one exists.
    let mut rounded = best.narrow().min(cap).max(-cap).flush_subnormal();
    let feasible = |v: Vec2| {
        v.is_finite()
            && abs_f32(v.x) <= cap.x
            && abs_f32(v.y) <= cap.y
            && constraints().all(|(n, o)| n.dot(wide(v)) >= o)
    };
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
                let diff = wide(v).sub(best).norm2();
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
                    let diff = wide(v).sub(best).norm2();
                    if diff < error && feasible(v) {
                        rounded = v;
                        error = diff;
                        found = true;
                    }
                }
            }
            if !found && feasible(Vec2::ZERO) {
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
            let hidden = self.faces.iter().any(|&(face, m, l)| {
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
                mat == m
                    && layer == l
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
            });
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
pub(crate) fn valid(t: Transform2) -> bool {
    t.p.is_finite()
        && t.q.is_finite()
        && abs_f32(t.q.cos * t.q.cos + t.q.sin * t.q.sin - 1.) < 0.001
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
    if !valid(ta)
        || !valid(tb)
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
    let y = wide(tb.p).sub(wide(ta.p)).add(wide(tb.q.rotate(b.a)));
    let u = wide(ta.q.rotate(a.b)).sub(x);
    let v = wide(tb.q.rotate(b.b)).sub(wide(tb.q.rotate(b.a)));
    let d = y.sub(x);
    let det = u.cross(v);
    let unit = 0.0..=1.0;
    let t = if det != 0. {
        if !unit.contains(&(d.cross(u) / det)) {
            return Manifold2d::default();
        }
        d.cross(v) / det
    } else {
        if d.cross(u) != 0. {
            return Manifold2d::default();
        }
        let t0 = d.dot(u) / u.norm2();
        let t1 = d.add(v).dot(u) / u.norm2();
        if max_f64(t0, t1) < 0. {
            return Manifold2d::default();
        }
        max_f64(0., min_f64(t0, t1))
    };
    if !unit.contains(&t) {
        return Manifold2d::default();
    }
    let p = x.add(u.scale(t));
    let mut m = Manifold2d {
        normal: -perp(v.narrow()).normalize_or_zero(),
        point_count: 1,
        ..Default::default()
    };
    m.points[0].local_anchor_a = ta.q.inv_rotate(p.narrow());
    m.points[0].local_anchor_b = tb.q.inv_rotate(p.sub(wide(tb.p).sub(wide(ta.p))).narrow());
    m.points[0].point = wide(ta.p).add(p).narrow();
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
struct Core {
    v: [Vec2; 8],
    len: usize,
    r: f32,
}
impl Core {
    fn new(s: &Shape2d, t: Transform2) -> Self {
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
    fn points(&self) -> &[Vec2] {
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
        wide(target.p).sub(wide(start.p)),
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
    if !valid(start)
        || !valid(target)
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
        let shift = motion.scale(time);
        let origin = wide(start.p).add(shift);
        let relative = offset.sub(shift);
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
            p: relative.add(wide(target_local.p)).narrow(),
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
                |x: Vec2| d + perp(x) * angle - perp(x - relative.narrow()) * target_angle;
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
            } else if matches!(b, Shape2d::ChainSegment(_)) {
                if spin == 0. {
                    return None;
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
            witness_query: origin.add(wide(x)).narrow(),
            witness_target: origin.add(wide(y)).narrow(),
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
        last = Some(hit);
        let step = if rejected {
            if time >= end {
                return separating;
            }
            // Skip only this connected contact interval. Penetration divided by
            // the maximum point speed bounds time to exit. Cross the tolerance
            // band in bounded increments, then resume ordinary advancement.
            max_f64(-gap as f64, 2. * EPS as f64) / (spin + d.length() as f64)
        } else {
            // Evaluate the support plane before adding the relative translation
            // or rounding either skin. (1+|n|^2)/2 bounds |n| from above.
            let axis = wide(n);
            let len = (1. + axis.norm2()) * 0.5;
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
/// Nearest world boundary point. Segments have no interior.
pub fn project_point_2d(
    shape: &Shape2d,
    tf: Transform2,
    point: Vec2,
    _mode: SimdMode,
) -> PointProjection2d {
    if !point.is_finite() || !valid(tf) || shape.validate().is_err() {
        return PointProjection2d::invalid();
    }
    let shape = shape.primitive();
    let p = tf.q.inv_rotate(point - tf.p);
    if let Shape2d::Capsule(c) = shape {
        let ab = wide(c.b).sub(wide(c.a));
        let ap = wide(p).sub(wide(c.a));
        let t = if ab.norm2() > 0. {
            clamp_f64(ap.dot(ab) / ab.norm2(), 0., 1.)
        } else {
            0.
        };
        let axis = wide(c.a).add(ab.scale(t));
        let delta = wide(p).sub(axis);
        let mut n = if t > 0. && t < 1. {
            // Projected residuals along a long axis can swamp a zero radial
            // vector. Use the oriented area directly, with a stable medial tie.
            let side = ab.cross(ap);
            let tol = 8. * f64::EPSILON * ((ab.x * ap.y).abs() + (ab.y * ap.x).abs());
            let left = perp(ab.narrow()).normalize_or_zero();
            if side < -tol { -left } else { left }
        } else {
            delta.narrow().normalize_or_zero()
        };
        if n == Vec2::ZERO {
            n = perp(ab.narrow()).normalize_or_zero();
        }
        if n == Vec2::ZERO {
            n = Vec2::Y;
        }
        let q = axis.add(wide(n).scale(c.radius as f64));
        let point = world(tf, q.narrow());
        let distance = wide(p).sub(q).narrow().length();
        if !point.is_finite() || !distance.is_finite() {
            return PointProjection2d::invalid();
        }
        return PointProjection2d {
            point: point.flush_subnormal(),
            distance: flush_subnormal_f32(distance),
            inside: delta.norm2() <= (c.radius as f64) * (c.radius as f64),
            normal: tf.q.rotate(n).flush_subnormal(),
            subshape: 0,
        };
    }
    let c = Core::new(shape, Transform2::default());
    let inside = point_in_shape_2d(shape, tf, point);
    let mut core_inside = c.len >= 3;
    let mut best = (f32::INFINITY, Vec2::ZERO, Vec2::Y);
    for (a, b) in c.edges() {
        let e = b - a;
        let n = perp(e).normalize_or_zero();
        if n.dot(p - a) < 0. {
            core_inside = false
        }
        let t = if e.length_squared() > 0. {
            clamp_f32((p - a).dot(e) / e.length_squared(), 0., 1.)
        } else {
            0.
        };
        let q = a + e * t;
        let d = (p - q).length_squared();
        if d < best.0 {
            best = (
                d,
                q,
                if n == Vec2::ZERO {
                    Vec2::Y
                } else if c.len >= 3 {
                    -n
                } else {
                    n
                },
            )
        }
    }
    let (_, q, fallback) = best;
    let mut n = if core_inside {
        fallback
    } else {
        (p - q).normalize_or_zero()
    };
    if n == Vec2::ZERO {
        n = fallback
    }
    let boundary = q + n * c.r;
    let distance = (p - boundary).length();
    let point = world(tf, boundary);
    if !point.is_finite() || !distance.is_finite() {
        return PointProjection2d::invalid();
    }
    PointProjection2d {
        point: point.flush_subnormal(),
        distance: flush_subnormal_f32(distance),
        inside,
        normal: tf.q.rotate(n).flush_subnormal(),
        subshape: 0,
    }
}
