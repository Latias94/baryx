//! Euclidean queries on convex cores dilated by disks.
use crate::{
    FeatureId, MutableCompoundShape2d, PointProjection2d, Shape2d,
    precision::{narrow, outward, wide},
    sweep::Core,
    valid_tf,
};
use baryx_foundation::{
    math::{Aabb2, DVec2, Transform2, Vec2, clamp_f64, flush_subnormal_f32, sqrt_f64},
    simd::SimdMode,
};

/// Independent shaped parts. Compounds include each child's own boundary.
pub trait ShapeParts2d {
    /// Optional conservative world bounds for rejecting whole subtrees.
    fn parts_bounds(&self, _tf: Transform2) -> Option<Aabb2> {
        None
    }
    /// Visits parts whose bounds may overlap a world region. Custom geometries
    /// can implement hierarchical culling here.
    fn visit_region(
        &self,
        tf: Transform2,
        _region: Aabb2,
        visit: impl FnMut(u32, &Shape2d, Transform2) -> bool,
    ) -> bool {
        self.visit_parts(tf, visit)
    }
    /// Visits candidates near a world box. Return the current best distance
    /// from the callback to prune farther parts. Equal distances remain eligible.
    fn visit_near(
        &self,
        tf: Transform2,
        _bounds: Aabb2,
        _mode: SimdMode,
        mut visit: impl FnMut(u32, &Shape2d, Transform2) -> f32,
    ) {
        self.visit_parts(tf, |id, s, t| {
            visit(id, s, t);
            false
        });
    }
    /// Visits parts in slot order until the callback returns true.
    fn visit_parts(
        &self,
        tf: Transform2,
        visit: impl FnMut(u32, &Shape2d, Transform2) -> bool,
    ) -> bool;
}
impl ShapeParts2d for Shape2d {
    fn parts_bounds(&self, t: Transform2) -> Option<Aabb2> {
        (valid_tf(t) && self.validate().is_ok()).then(|| query_bounds(self, t))
    }
    fn visit_parts(
        &self,
        t: Transform2,
        mut f: impl FnMut(u32, &Shape2d, Transform2) -> bool,
    ) -> bool {
        f(0, self, t)
    }
}
impl ShapeParts2d for MutableCompoundShape2d {
    fn parts_bounds(&self, t: Transform2) -> Option<Aabb2> {
        if !valid_tf(t) || self.child_count() == 0 {
            return Some(Aabb2::EMPTY);
        }
        let b = self.root_bounds();
        if t == Transform2::IDENTITY {
            return Some(b);
        }
        let (c, s) = (f64::from(t.q.cos), f64::from(t.q.sin));
        let pad = self.pose_padding(t);
        let corner = |x, y| {
            let (x, y) = (f64::from(x), f64::from(y));
            wide(t.p) + DVec2::new(c * x - s * y, s * x + c * y)
        };
        let mut bounds = Aabb2::EMPTY;
        for x in [b.min.x, b.max.x] {
            for y in [b.min.y, b.max.y] {
                let p = corner(x, y);
                bounds = bounds.union(outward(p, p, pad, pad));
            }
        }
        Some(bounds)
    }
    fn visit_region(
        &self,
        t: Transform2,
        region: Aabb2,
        mut visit: impl FnMut(u32, &Shape2d, Transform2) -> bool,
    ) -> bool {
        let local = self.local_region(t, region, self.pose_padding(t));
        self.visit_bounds(local, None, SimdMode::Auto, |i, c, _| {
            visit(i, &c.shape, c.placed(t))
        })
    }
    fn visit_near(
        &self,
        t: Transform2,
        bounds: Aabb2,
        mode: SimdMode,
        mut visit: impl FnMut(u32, &Shape2d, Transform2) -> f32,
    ) {
        let pad = self.pose_padding(t);
        let near = t.q.inv_rotate(bounds.center() - t.p);
        let mut limit = f32::INFINITY;
        self.visit_bounds(self.root_bounds(), Some(near), mode, |i, c, region| {
            let d = visit(i, &c.shape, c.placed(t));
            if d < limit {
                limit = d;
                let radius = f64::from(d.next_up());
                *region = self.local_region(
                    t,
                    outward(wide(bounds.min), wide(bounds.max), radius, radius),
                    pad,
                );
            }
            false
        });
    }
    fn visit_parts(
        &self,
        t: Transform2,
        mut f: impl FnMut(u32, &Shape2d, Transform2) -> bool,
    ) -> bool {
        self.children()
            .any(|(id, c)| f(id.index, &c.shape, c.placed(t)))
    }
}
impl MutableCompoundShape2d {
    pub(crate) fn local_region(&self, t: Transform2, region: Aabb2, pad: f64) -> Aabb2 {
        let region = outward(wide(region.min), wide(region.max), pad, pad);
        if !region.min.is_finite() || !region.max.is_finite() {
            self.root_bounds()
        } else if t == Transform2::IDENTITY {
            region
        } else {
            crate::outline::local_box(t, region)
        }
    }
}
impl PointProjection2d {
    pub(crate) fn transformed(mut self, t: Transform2) -> Option<Self> {
        self.point = t.transform_point(self.point).flush_subnormal();
        self.normal = t.q.rotate(self.normal).flush_subnormal();
        (self.point.is_finite() && self.normal.is_finite() && self.distance.is_finite())
            .then_some(self)
    }
}
/// A projectable geometry in a local frame.
pub trait ProjectPoint2d {
    /// Returns the nearest boundary, or None for invalid or empty geometry.
    fn project_at(&self, t: Transform2, p: Vec2, mode: SimdMode) -> Option<PointProjection2d>;
}
impl<S: ShapeParts2d> ProjectPoint2d for S {
    fn project_at(&self, t: Transform2, p: Vec2, mode: SimdMode) -> Option<PointProjection2d> {
        if !valid_tf(t) || !p.is_finite() {
            return None;
        }
        let mut best: Option<PointProjection2d> = None;
        self.visit_near(t, Aabb2::new(p, p), mode, |id, s, tf| {
            if valid_tf(tf) && s.validate().is_ok() {
                let origin = wide(tf.p);
                let c = PlacedCore::new(s, tf, origin);
                if let Some(h) = project_relative(
                    c.points(),
                    c.r,
                    wide(p) - origin,
                    id,
                    origin,
                    wide(tf.q.rotate(Vec2::Y)),
                ) && best.is_none_or(|b| (h.distance, id) < (b.distance, b.subshape_id))
                {
                    best = Some(h)
                }
            }
            best.map_or(f32::INFINITY, |h| h.distance)
        });
        best
    }
}
/// Checked projection. Invalid transforms and non-finite inputs return None.
pub fn try_project_point_2d(
    s: &impl ProjectPoint2d,
    t: Transform2,
    p: Vec2,
    mode: SimdMode,
) -> Option<PointProjection2d> {
    if !valid_tf(t) || !p.is_finite() {
        return None;
    }
    s.project_at(t, p, mode)
}
/// Unsigned closest boundary projection, even from inside. Returns infinite
/// distance on invalid input for engine compatibility. See [try_project_point_2d].
pub fn project_point_2d(
    s: &impl ProjectPoint2d,
    t: Transform2,
    p: Vec2,
    mode: SimdMode,
) -> PointProjection2d {
    project_point_bounded_2d(s, t, p, f32::INFINITY, mode)
}
/// Nearest boundary within the inclusive distance limit. Invalid limits and
/// misses return infinite distance. Positive infinity disables the limit.
pub fn project_point_bounded_2d(
    s: &impl ProjectPoint2d,
    t: Transform2,
    p: Vec2,
    max_distance: f32,
    mode: SimdMode,
) -> PointProjection2d {
    if max_distance.is_nan() || max_distance < 0. {
        return PointProjection2d::invalid();
    }
    try_project_point_2d(s, t, p, mode)
        .filter(|h| h.distance <= max_distance)
        .unwrap_or_else(PointProjection2d::invalid)
}
/// Unsigned distance to the boundary, also for points inside solids.
pub fn distance_to_point_2d(s: &impl ProjectPoint2d, t: Transform2, p: Vec2) -> Option<f32> {
    try_project_point_2d(s, t, p, SimdMode::Auto).map(|h| h.distance)
}

// Match PlacedCore's f64 rotation and subtraction order. At extremes or
// ambiguous boundaries let projection decide, including medial-axis ties.
pub(crate) fn primitive_contains(shape: &Shape2d, t: Transform2, point: Vec2) -> Option<bool> {
    const SAFE: f32 = f32::MAX / 16.;
    let safe = |v: Vec2| v.x.abs() < SAFE && v.y.abs() < SAFE;
    if !safe(t.p) || !safe(point) {
        return None;
    }
    let p = wide(point) - wide(t.p);
    let (c, s) = (f64::from(t.q.cos), f64::from(t.q.sin));
    let rotate = |v: Vec2| {
        let v = wide(v);
        DVec2::new(c * v.x - s * v.y, s * v.x + c * v.y)
    };
    let radial = |d2: f64, r: f32| {
        let r2 = f64::from(r) * f64::from(r);
        ((d2 - r2).abs() > 8. * f64::EPSILON * r2).then_some(d2 < r2)
    };
    match shape {
        Shape2d::Box(b) if safe(b.half_extents) => {
            let h = wide(b.half_extents);
            if t.q == baryx_foundation::math::Rot2::IDENTITY {
                return Some(p.x.abs() <= h.x && p.y.abs() <= h.y);
            }
            // A validated rotation need not have exactly unit length.
            let a = rotate(b.half_extents);
            let b = rotate(Vec2::new(-b.half_extents.x, b.half_extents.y));
            Some(contains(&[-a, -b, a, b], p))
        }
        Shape2d::Circle(v) if safe(v.center) && v.radius < SAFE => {
            radial((p - rotate(v.center)).length_squared(), v.radius)
        }
        Shape2d::Capsule(v) if safe(v.a) && safe(v.b) && v.radius < SAFE => {
            let (a, b) = (rotate(v.a), rotate(v.b));
            let (q, t) = foot(p, a, b);
            if t <= 0. || t >= 1. {
                return radial((p - q).length_squared(), v.radius);
            }
            let e = b - a;
            let ap = p - a;
            let side = e.perp_dot(ap);
            if side.abs() <= 8. * f64::EPSILON * ((e.x * ap.y).abs() + (e.y * ap.x).abs()) {
                return None;
            }
            radial(side * side / e.length_squared(), v.radius)
        }
        _ => None,
    }
}

fn foot(p: DVec2, a: DVec2, b: DVec2) -> (DVec2, f64) {
    let e = b - a;
    let t = if e.length_squared() == 0. {
        0.
    } else {
        clamp_f64((p - a).dot(e) / e.length_squared(), 0., 1.)
    };
    (a + e * t, t)
}
fn edges<V: Copy + Into<DVec2>>(v: &[V]) -> impl Iterator<Item = (DVec2, DVec2)> + '_ {
    v.iter()
        .enumerate()
        .take(if v.len() == 2 { 1 } else { v.len() })
        .map(|(i, &a)| (a.into(), v[(i + 1) % v.len()].into()))
}
pub(crate) fn project_core(v: &[Vec2], r: f32, p: Vec2, id: u32) -> Option<PointProjection2d> {
    project_relative(v, r.into(), wide(p), id, DVec2::ZERO, wide(Vec2::Y))
}
fn project_relative<V: Copy + Into<DVec2>>(
    v: &[V],
    r: f64,
    p: DVec2,
    id: u32,
    origin: DVec2,
    mut fallback: DVec2,
) -> Option<PointProjection2d> {
    if !p.is_finite() {
        return None;
    }
    let mut interior = v.len() >= 3;
    let mut best = f64::INFINITY;
    let mut q = DVec2::ZERO;
    let mut feature = FeatureId::CONSTANT;
    let mut face_normal = false;
    for (i, (a, b)) in edges(v).enumerate() {
        let e = b - a;
        let side = e.perp_dot(p - a);
        interior &= side >= 0.;
        let (f, t) = foot(p, a, b);
        let on_face = t > 0. && t < 1.;
        // Use the area rather than subtracting two nearly equal coordinates.
        let d = if on_face {
            side * side / e.length_squared()
        } else {
            (p - f).length_squared()
        };
        if d < best {
            q = f;
            face_normal = on_face;
            best = d;
            if e.length_squared() > 0. {
                fallback = DVec2::new(-e.y, e.x)
                    * ((if v.len() > 2 { -1. } else { 1. }) / sqrt_f64(e.length_squared()));
                feature = if t == 0. || t == 1. {
                    FeatureId::new(((i + t as usize) % v.len()) as u8, 0, false)
                } else {
                    FeatureId::new(i as u8, 1, false)
                };
                if v.len() == 2 && t > 0. && t < 1. {
                    // Use area for medial ties on long capsule axes.
                    let ap = p - a;
                    let tol = 8. * f64::EPSILON * ((e.x * ap.y).abs() + (e.y * ap.x).abs());
                    if side < -tol {
                        fallback *= -1.
                    }
                    if side.abs() <= tol {
                        best = 0.
                    }
                }
            }
        }
    }
    let d = sqrt_f64(best);
    let n = if face_normal || interior || d == 0. {
        fallback
    } else {
        (p - q) * (1. / d)
    };
    let signed = if interior { -d - r } else { d - r };
    let inside = interior || (r > 0. && signed <= 0.);
    let point = narrow(origin + q + n * r);
    let distance = flush_subnormal_f32(signed.abs() as f32);
    (point.is_finite() && distance.is_finite()).then_some(PointProjection2d {
        point,
        normal: narrow(n),
        distance,
        inside,
        is_inside: inside,
        feature_id: feature,
        subshape_id: id,
        subshape: id,
    })
}

/// Parametric closest witnesses on two closed segments.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SegmentDistance2d {
    /// Point on A.
    pub point_a: Vec2,
    /// Point on B.
    pub point_b: Vec2,
    /// Fraction along A.
    pub s: f32,
    /// Fraction along B.
    pub t: f32,
    /// Squared separation.
    pub distance_sq: f32,
}
pub(crate) struct Pair {
    pub(crate) a: DVec2,
    pub(crate) b: DVec2,
    s: f64,
    t: f64,
}
impl Pair {
    fn sq(&self) -> f64 {
        (self.a - self.b).length_squared()
    }
}
pub(crate) fn closest_points_segments_2d(a: DVec2, b: DVec2, c: DVec2, d: DVec2) -> Pair {
    let u = b - a;
    let v = d - c;
    let w = c - a;
    let det = u.perp_dot(v);
    if det != 0. {
        let s = w.perp_dot(v) / det;
        let t = w.perp_dot(u) / det;
        if (0. ..=1.).contains(&s) && (0. ..=1.).contains(&t) {
            let x = a + u * s;
            return Pair { a: x, b: x, s, t };
        }
    } else {
        // A shared endpoint is exact even when reconstructing a projection
        // from its fraction would leave a tiny residual (e.g. 49 * (1/49)).
        let axis = if u == DVec2::ZERO { v } else { u };
        if axis != DVec2::ZERO && w.perp_dot(axis) == 0. {
            let coord = |p: DVec2| {
                if axis.x.abs() >= axis.y.abs() {
                    p.x
                } else {
                    p.y
                }
            };
            let fraction = |p: DVec2, x: DVec2, y: DVec2| {
                let (p, x, y) = (coord(p), coord(x), coord(y));
                if p == x {
                    Some(0.)
                } else if (x..=y).contains(&p) || (y..=x).contains(&p) {
                    Some(clamp_f64((p - x) / (y - x), 0., 1.))
                } else {
                    None
                }
            };
            for p in [a, b, c, d] {
                if let (Some(s), Some(t)) = (fraction(p, a, b), fraction(p, c, d)) {
                    return Pair { a: p, b: p, s, t };
                }
            }
        }
    }
    let (y, t) = foot(a, c, d);
    let mut best = Pair { a, b: y, s: 0., t };
    let (y, t) = foot(b, c, d);
    let other = Pair {
        a: b,
        b: y,
        s: 1.,
        t,
    };
    if other.sq() < best.sq() {
        best = other
    }
    for (y, t) in [(c, 0.), (d, 1.)] {
        let (x, s) = foot(y, a, b);
        let h = Pair { a: x, b: y, s, t };
        if h.sq() < best.sq() {
            best = h
        }
    }
    best
}
/// Segment distance including crossings and degenerate endpoints. Non-finite
/// input yields infinite distance and zero witnesses.
pub fn segment_distance_2d(a0: Vec2, a1: Vec2, b0: Vec2, b1: Vec2) -> SegmentDistance2d {
    if ![a0, a1, b0, b1].iter().all(|p| p.is_finite()) {
        return SegmentDistance2d {
            point_a: Vec2::ZERO,
            point_b: Vec2::ZERO,
            s: 0.,
            t: 0.,
            distance_sq: f32::INFINITY,
        };
    }
    let h = closest_points_segments_2d(wide(a0), wide(a1), wide(b0), wide(b1));
    SegmentDistance2d {
        point_a: narrow(h.a),
        point_b: narrow(h.b),
        s: h.s as f32,
        t: h.t as f32,
        distance_sq: h.sq() as f32,
    }
}
/// Closest points on two closed sets. Overlap yields a common witness.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ClosestPoints2d {
    /// World point in A.
    pub point_a: Vec2,
    /// World point in B.
    pub point_b: Vec2,
    /// Unsigned Euclidean separation.
    pub distance: f32,
}
// Keep both cores relative to the same origin. Do not round the translated
// vertices to f32: that can erase a small gap when swapping query and target.
struct PlacedCore {
    v: [DVec2; crate::shape::MAX_POLYGON_VERTICES_2D],
    count: usize,
    r: f64,
    min: DVec2,
    max: DVec2,
}
impl PlacedCore {
    fn new(shape: &Shape2d, t: Transform2, origin: DVec2) -> Self {
        use baryx_foundation::math::{max_f64, min_f64};
        let core = Core::new(shape, Transform2::IDENTITY);
        let mut v = [DVec2::ZERO; crate::shape::MAX_POLYGON_VERTICES_2D];
        let offset = wide(t.p) - origin;
        let (c, s) = (f64::from(t.q.cos), f64::from(t.q.sin));
        let r = f64::from(core.r);
        let mut min = DVec2::new(f64::INFINITY, f64::INFINITY);
        let mut max = DVec2::new(f64::NEG_INFINITY, f64::NEG_INFINITY);
        for (dst, &p) in v.iter_mut().zip(core.points()) {
            let p = wide(p);
            *dst = offset + DVec2::new(c * p.x - s * p.y, s * p.x + c * p.y);
            min = DVec2::new(min_f64(min.x, dst.x - r), min_f64(min.y, dst.y - r));
            max = DVec2::new(max_f64(max.x, dst.x + r), max_f64(max.y, dst.y + r));
        }
        Self {
            v,
            count: core.points().len(),
            r,
            min,
            max,
        }
    }
    fn points(&self) -> &[DVec2] {
        &self.v[..self.count]
    }
    fn bounds(&self, origin: DVec2) -> Aabb2 {
        outward(origin + self.min, origin + self.max, 0., 0.)
    }
}
/// World fixtures have passed shape validation at insertion. Poses can still overflow.
#[doc(hidden)]
pub fn compute_validated_aabb_2d(shape: &crate::ValidatedShape2d, t: Transform2) -> Aabb2 {
    use baryx_foundation::math::{max_f64, min_f64};
    if !valid_tf(t) {
        return Aabb2::EMPTY;
    }
    let shape = shape.primitive();
    let Shape2d::Polygon(poly) = shape else {
        return query_bounds(shape, t);
    };
    // Preserve PlacedCore's f64 rotation, translation and skin order, but keep
    // only the extrema. The same skin applies to every vertex.
    let (c, s) = (f64::from(t.q.cos), f64::from(t.q.sin));
    let mut lo = DVec2::new(f64::INFINITY, f64::INFINITY);
    let mut hi = -lo;
    for &p in poly.vertices() {
        let p = wide(p);
        let x = c * p.x - s * p.y;
        let y = s * p.x + c * p.y;
        lo = DVec2::new(min_f64(lo.x, x), min_f64(lo.y, y));
        hi = DVec2::new(max_f64(hi.x, x), max_f64(hi.y, y));
    }
    let center = wide(t.p);
    let r = f64::from(poly.radius);
    let skin = DVec2::new(r, r);
    outward(center + lo - skin, center + hi + skin, 0., 0.)
}
/// Bounds for validated query geometry. Round only after placing the core and skin.
pub(crate) fn query_bounds(shape: &Shape2d, t: Transform2) -> Aabb2 {
    if let Shape2d::Box(b) = shape {
        // The maximizing corner chooses each sign independently. Sum the
        // products before translation, just as in PlacedCore::new.
        let h = wide(b.half_extents);
        let c = f64::from(t.q.cos).abs();
        let s = f64::from(t.q.sin).abs();
        let extent = DVec2::new(c * h.x + s * h.y, s * h.x + c * h.y);
        let center = wide(t.p);
        return outward(center - extent, center + extent, 0., 0.);
    }
    PlacedCore::new(shape, t, DVec2::ZERO).bounds(DVec2::ZERO)
}
fn contains(v: &[DVec2], p: DVec2) -> bool {
    v.len() >= 3 && edges(v).all(|(a, b)| (b - a).perp_dot(p - a) >= 0.)
}
fn pair(a: &PlacedCore, b: &PlacedCore, origin: DVec2, boolean: bool) -> Option<ClosestPoints2d> {
    if boolean && (a.min.x > b.max.x || b.min.x > a.max.x || a.min.y > b.max.y || b.min.y > a.max.y)
    {
        return None;
    }
    let av = a.points();
    let bv = b.points();
    let r = a.r + b.r;
    let common = |p: DVec2| {
        let x = narrow(origin + p);
        x.is_finite().then_some(ClosestPoints2d {
            point_a: x,
            point_b: x,
            distance: 0.,
        })
    };
    if contains(av, bv[0]) {
        return common(bv[0]);
    }
    if contains(bv, av[0]) {
        return common(av[0]);
    }
    let mut best = None;
    let mut sq = f64::INFINITY;
    for (x, y) in edges(av) {
        for (z, w) in edges(bv) {
            let h = closest_points_segments_2d(x, y, z, w);
            let d = h.sq();
            if d <= r * r {
                return common(if r == 0. || boolean {
                    h.a
                } else {
                    h.a + (h.b - h.a) * (a.r / r)
                });
            }
            if d < sq {
                sq = d;
                best = Some(h)
            }
        }
    }
    if boolean {
        return None;
    }
    let h = best?;
    let d = sqrt_f64(sq);
    let n = (h.b - h.a) * (1. / d);
    let point_a = narrow(origin + h.a + n * a.r);
    let point_b = narrow(origin + h.b - n * b.r);
    let distance = (d - r) as f32;
    (point_a.is_finite() && point_b.is_finite() && distance.is_finite()).then_some(
        ClosestPoints2d {
            point_a,
            point_b,
            distance,
        },
    )
}
// A known gap on one axis consumes part of the distance budget on the
// other. This keeps two far-apart rows from degenerating into a full scan.
fn candidate_region(a: Aabb2, root: Option<Aabb2>, limit: f32) -> Option<Aabb2> {
    use baryx_foundation::math::{max_f64, next_up_f32};
    if limit == 0. {
        return Some(a);
    }
    let gap = |lo: f32, hi: f32, l: f32, h: f32| {
        max_f64(
            0.,
            max_f64(f64::from(lo) - f64::from(h), f64::from(l) - f64::from(hi)),
        )
    };
    let (x, y) = root.map_or((0., 0.), |b| {
        (
            gap(a.min.x, a.max.x, b.min.x, b.max.x),
            gap(a.min.y, a.max.y, b.min.y, b.max.y),
        )
    });
    let d = f64::from(next_up_f32(limit));
    if x * x + y * y > d * d {
        return None;
    }
    let remaining = |gap: f64| {
        if gap == 0. {
            d
        } else {
            sqrt_f64(max_f64(0., d * d - gap * gap))
        }
    };
    Some(outward(
        wide(a.min),
        wide(a.max),
        remaining(y),
        remaining(x),
    ))
}
fn search(
    a: &impl ShapeParts2d,
    ta: Transform2,
    b: &impl ShapeParts2d,
    tb: Transform2,
    boolean: bool,
) -> Option<ClosestPoints2d> {
    if !valid_tf(ta) || !valid_tf(tb) {
        return None;
    }
    let root = b.parts_bounds(tb);
    if let Some(r) = root
        && (!r.intersects(r) || (boolean && a.parts_bounds(ta).is_some_and(|l| !l.intersects(r))))
    {
        return None;
    }
    let mut best: Option<(ClosestPoints2d, u32, u32)> = None;
    let mut visit_a = |ia: u32, a: &Shape2d, ta: Transform2| {
        if valid_tf(ta) && a.validate().is_ok() {
            let origin = wide(ta.p);
            let ca = PlacedCore::new(a, ta, origin);
            let bounds = ca.bounds(origin);
            let limit = if boolean {
                Some(0.)
            } else {
                best.map(|(h, _, _)| h.distance)
            };
            let mut visit_b = |ib: u32, b: &Shape2d, tb: Transform2| {
                if valid_tf(tb)
                    && b.validate().is_ok()
                    && let Some(h) = pair(&ca, &PlacedCore::new(b, tb, origin), origin, boolean)
                    && best.is_none_or(|(v, i, j)| (h.distance, ia, ib) < (v.distance, i, j))
                {
                    best = Some((h, ia, ib));
                }
                best.map_or(f32::INFINITY, |(h, _, _)| h.distance)
            };
            if let Some(d) = limit {
                if let Some(region) = candidate_region(bounds, root, d) {
                    b.visit_region(tb, region, |i, s, t| visit_b(i, s, t) == 0. && boolean);
                }
            } else {
                b.visit_near(tb, bounds, SimdMode::Auto, visit_b);
            }
        }
        best.map_or(f32::INFINITY, |(h, _, _)| h.distance)
    };
    match root {
        Some(r) if boolean => {
            a.visit_region(ta, r, |i, s, t| visit_a(i, s, t) == 0.);
        }
        Some(r) => a.visit_near(ta, r, SimdMode::Auto, visit_a),
        None => {
            a.visit_parts(ta, |i, s, t| visit_a(i, s, t) == 0.);
        }
    }
    best.map(|(h, _, _)| h)
}
/// Closest witnesses, treating chains as geometric edges independent of contact sidedness.
pub fn closest_points_2d(
    a: &impl ShapeParts2d,
    ta: Transform2,
    b: &impl ShapeParts2d,
    tb: Transform2,
) -> Option<ClosestPoints2d> {
    search(a, ta, b, tb, false)
}
/// Euclidean separation, zero for intersecting or touching shapes.
pub fn shape_distance_2d(
    a: &impl ShapeParts2d,
    ta: Transform2,
    b: &impl ShapeParts2d,
    tb: Transform2,
) -> Option<f32> {
    closest_points_2d(a, ta, b, tb).map(|h| h.distance)
}
/// Early-out closed-set overlap without manifold generation or contact clipping.
pub fn intersection_test_2d(
    a: &impl ShapeParts2d,
    ta: Transform2,
    b: &impl ShapeParts2d,
    tb: Transform2,
) -> bool {
    search(a, ta, b, tb, true).is_some()
}

#[test]
fn analytic_box_matches_placed_corners_bitwise() {
    let bits = |b: Aabb2| [b.min.x, b.min.y, b.max.x, b.max.y].map(f32::to_bits);
    for half_extents in [
        Vec2::new(0.0125, 432.),
        Vec2::splat(0.5),
        Vec2::new(1.25, 2.5),
    ] {
        let shape = Shape2d::Box(crate::Box2d { half_extents });
        for i in -256..=256 {
            for p in [
                Vec2::ZERO,
                half_extents,
                Vec2::new(100_000., -100_000.),
                Vec2::new(-0., 0.001),
            ] {
                let t = Transform2 {
                    p,
                    q: baryx_foundation::math::Rot2::from_radians(i as f32 * 0.025),
                };
                let expected = PlacedCore::new(&shape, t, DVec2::ZERO).bounds(DVec2::ZERO);
                assert_eq!(bits(shape.compute_aabb(t)), bits(expected));
            }
        }
    }
}

#[test]
fn bounded_projection_includes_the_limit_and_rejects_invalid_bounds() {
    let ball = Shape2d::Circle(crate::Circle2d::try_new(1.).unwrap());
    let t = Transform2::IDENTITY;
    let mode = SimdMode::Scalar4;
    for p in [Vec2::ZERO, Vec2::X, Vec2::X * 3.] {
        let expected = try_project_point_2d(&ball, t, p, mode).unwrap();
        let project = |limit| crate::project_point_bounded_2d(&ball, t, p, limit, mode);
        assert_eq!(project(expected.distance), expected);
        assert_eq!(project(f32::INFINITY), expected);
        for limit in [
            f32::NAN,
            -1.,
            f32::NEG_INFINITY,
            expected.distance.next_down(),
        ] {
            assert_eq!(project(limit).distance, f32::INFINITY);
        }
    }
}
