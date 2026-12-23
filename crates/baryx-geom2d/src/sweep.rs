//! Continuous convex queries and moving-body seam filtering.
use crate::{FeatureId, Manifold2d, Shape2d, collide_shapes_2d, point_in_shape_2d};
use alloc::vec::Vec;
use baryx_foundation::{
    math::{Rot2, Transform2, Vec2, abs_f32, clamp_f32, flush_subnormal_f32, min_f32},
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
    /// Stationary touching or overlapping pair.
    ZeroMotion,
    /// Last conservative sample, not a confirmed impact.
    IterationCap,
}
/// World-space witnesses for a cast. A positive separation indicates a gap.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ShapeCastHit2d {
    /// Fraction of the full motion.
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
            subshape,
            feature: p.feature_id,
            status: ShapeCastStatus2d::ZeroMotion,
            back_face: false,
        })
    }
}
/// Earlier fractions then deeper contacts then stable primitive and feature IDs.
pub fn cmp_cast_hit_2d(a: &ShapeCastHit2d, b: &ShapeCastHit2d) -> Ordering {
    (a.fraction + 0.)
        .total_cmp(&(b.fraction + 0.))
        .then((a.separation + 0.).total_cmp(&(b.separation + 0.)))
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
        || planes
            .iter()
            .any(|p| !p.normal.is_finite() || !p.offset.is_finite())
    {
        return Vec2::ZERO;
    }
    let cap = max_velocity.abs();
    let limits = [(Vec2::X, cap.x), (Vec2::Y, cap.y)];
    let constraints = || {
        planes
            .iter()
            .copied()
            .chain(limits.into_iter().flat_map(|(n, c)| {
                [
                    ConstraintPlane2d {
                        normal: n,
                        offset: -c,
                    },
                    ConstraintPlane2d {
                        normal: -n,
                        offset: -c,
                    },
                ]
            }))
    };
    let mut best = Vec2::ZERO;
    let mut cost = f32::INFINITY;
    let feasible =
        |v: Vec2| constraints().all(|p| v.dot(p.normal) >= p.offset - 1.0e-6 * p.normal.length());
    if feasible(velocity) {
        return velocity.min(cap).max(-cap).flush_subnormal();
    }
    let mut consider = |v: Vec2| {
        let d = (v - velocity).length_squared();
        if d < cost && v.is_finite() && feasible(v) {
            best = v;
            cost = d;
        }
    };
    for (i, a) in constraints().enumerate() {
        let n = a.normal;
        let nn = n.length_squared();
        if nn == 0. {
            continue;
        }
        let u = velocity + n * ((a.offset - velocity.dot(n)) / nn);
        consider(u);
        for b in constraints().take(i) {
            let m = b.normal;
            let det = n.perp_dot(m);
            if abs_f32(det) > 1.0e-6 * n.length() * m.length() {
                consider(
                    Vec2::new(
                        a.offset * m.y - b.offset * n.y,
                        b.offset * n.x - a.offset * m.x,
                    ) * (1. / det),
                )
            }
        }
    }
    best.min(cap).max(-cap).flush_subnormal()
}
/// Moving-query scratch. Retain across all target bodies and flush once. The caller
/// identifies supporting face hits and candidate edge/vertex hits explicitly.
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
        for (edge, mat, layer) in self.edges.drain(..) {
            let hidden = self.faces.iter().any(|&(face, m, l)| {
                let delta = edge.witness_target - face.witness_target;
                let n = face.surface_normal;
                let cos = n.dot(edge.contact_normal);
                // A buried edge leans back into the supporting patch. A normal
                // pointing away from it can be a genuine outside corner.
                let tangent = edge.contact_normal - n * cos;
                mat == m
                    && layer == l
                    && radius.is_finite()
                    && radius >= 0.
                    && face.fraction <= edge.fraction + 1.0e-5
                    && abs_f32(delta.dot(n)) <= 1.0e-4
                    && delta.length_squared() <= radius * radius
                    && cos > 1.0e-5
                    && tangent.length_squared() > 1.0e-12
                    && tangent.dot(delta) <= 1.0e-6
                    && face.status != ShapeCastStatus2d::IterationCap
                    && edge.status != ShapeCastStatus2d::IterationCap
            });
            if !hidden {
                out.push(edge)
            }
        }
        out.extend(self.faces.drain(..).map(|x| x.0));
        out.sort_unstable_by(cmp_cast_hit_2d);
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
/// Validated predictive contacts, with normals from A to B.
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
struct Core {
    v: [Vec2; 8],
    len: usize,
    r: f32,
}
impl Core {
    fn new(s: &Shape2d, t: Transform2) -> Self {
        let mut v = [Vec2::ZERO; 8];
        let (len, r) = match *s {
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
    _mode: SimdMode,
) -> Option<ShapeCastHit2d> {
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
    let bounds = a.compute_aabb(Transform2::default());
    let spin = abs_f32(angle) * bounds.min.abs().max(bounds.max.abs()).length();
    if !spin.is_finite() {
        return None;
    }
    let mut time = 0.;
    let mut last = None;
    const EPS: f32 = 4.0e-6;
    for _ in 0..iterations.min(4096) {
        let origin = start.p + d * time;
        let ta = Transform2 {
            p: Vec2::ZERO,
            q: if angle == 0. || time == 0. {
                start.q
            } else {
                (Rot2::from_radians(angle * time) * start.q).normalize()
            },
        };
        let tb = Transform2 {
            p: (target.p - start.p) - d * time,
            ..target
        };
        let (mut gap, mut n, mut x, mut y) = Core::new(a, ta).separate(&Core::new(b, tb));
        if !gap.is_finite() {
            return None;
        }
        let mut feature = FeatureId::default();
        let mut status = ShapeCastStatus2d::IterationCap;
        if gap <= EPS {
            let m = collide_shapes_2d(a, ta, b, tb, EPS * 2.);
            if let Some(p) = m.points().iter().min_by(|p, q| {
                p.separation
                    .total_cmp(&q.separation)
                    .then(p.feature_id.cmp(&q.feature_id))
            }) {
                x = world(ta, p.local_anchor_a);
                y = world(tb, p.local_anchor_b);
                gap = p.separation;
                n = -m.normal;
                feature = p.feature_id;
            } else if matches!(b, Shape2d::ChainSegment(_)) {
                return None;
            }
            status = if angle == 0. && d == Vec2::ZERO {
                ShapeCastStatus2d::ZeroMotion
            } else if time == 0. && gap < -EPS {
                ShapeCastStatus2d::InitialOverlap
            } else if time == 0. && n.dot(d + perp(x) * angle) > 0. {
                ShapeCastStatus2d::Separating
            } else {
                ShapeCastStatus2d::Hit
            };
        }
        let (surface, back_face) = match b {
            Shape2d::ChainSegment(c) => (tb.q.rotate(c.outward_normal()), false),
            Shape2d::Segment(s) => {
                let out = tb.q.rotate(perp(s.b - s.a).normalize_or_zero());
                let back = out.dot(n) < 0.;
                (if back { -out } else { out }, back)
            }
            _ => (n, false),
        };
        let hit = ShapeCastHit2d {
            fraction: flush_subnormal_f32(time),
            witness_query: (origin + x).flush_subnormal(),
            witness_target: (origin + y).flush_subnormal(),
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
        if status != ShapeCastStatus2d::IterationCap {
            return Some(hit);
        }
        let speed = spin - d.dot(n);
        if speed <= 0. || time >= end || gap > (end - time) * speed + EPS {
            return None;
        }
        last = Some(hit);
        let next = min_f32(time + gap / speed, end);
        if next <= time {
            break;
        }
        time = next;
    }
    last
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
    let p = tf.q.inv_rotate(point - tf.p);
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
