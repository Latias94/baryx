//! Euclidean queries on convex cores dilated by disks.
use crate::{
    FeatureId, MutableCompoundShape2d, PointProjection2d, Shape2d,
    precision::{Vector64, wide},
    sweep::{Core, valid},
};
use baryx_foundation::{
    math::{DVec2, Transform2, Vec2, clamp_f64, flush_subnormal_f32, sqrt_f64},
    simd::SimdMode,
};

/// Independent shaped parts. Compounds include each child's own boundary.
pub trait ShapeParts2d {
    /// Visits parts whose bounds may overlap a world region. Custom geometries
    /// can implement hierarchical culling here.
    fn visit_region(
        &self,
        tf: Transform2,
        _region: baryx_foundation::math::Aabb2,
        visit: impl FnMut(u32, &Shape2d, Transform2) -> bool,
    ) -> bool {
        self.visit_parts(tf, visit)
    }
    /// Visits parts in slot order until the callback returns true.
    fn visit_parts(
        &self,
        tf: Transform2,
        visit: impl FnMut(u32, &Shape2d, Transform2) -> bool,
    ) -> bool;
}
impl ShapeParts2d for Shape2d {
    fn visit_parts(
        &self,
        t: Transform2,
        mut f: impl FnMut(u32, &Shape2d, Transform2) -> bool,
    ) -> bool {
        f(0, self, t)
    }
}
impl ShapeParts2d for MutableCompoundShape2d {
    fn visit_region(
        &self,
        t: Transform2,
        region: baryx_foundation::math::Aabb2,
        mut visit: impl FnMut(u32, &Shape2d, Transform2) -> bool,
    ) -> bool {
        self.visit_bounds(crate::outline::local_box(t, region), |i, c| {
            visit(
                i,
                &c.shape,
                Transform2 {
                    p: t.transform_point(c.local_transform.p),
                    q: t.q * c.local_transform.q,
                },
            )
        })
    }
    fn visit_parts(
        &self,
        t: Transform2,
        mut f: impl FnMut(u32, &Shape2d, Transform2) -> bool,
    ) -> bool {
        self.children().any(|(id, c)| {
            f(
                id.index,
                &c.shape,
                Transform2 {
                    p: t.transform_point(c.local_transform.p),
                    q: t.q * c.local_transform.q,
                },
            )
        })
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
    fn project_at(&self, t: Transform2, p: Vec2, _: SimdMode) -> Option<PointProjection2d> {
        if !valid(t) || !p.is_finite() {
            return None;
        }
        let mut best: Option<PointProjection2d> = None;
        self.visit_parts(t, |id, s, tf| {
            if valid(tf) && s.validate().is_ok() {
                let c = Core::new(s, Transform2::IDENTITY);
                let q = tf.q.inv_rotate(p - tf.p);
                if let Some(h) =
                    project_core(c.points(), c.r, q, id).and_then(|h| h.transformed(tf))
                    && best.is_none_or(|b| h.distance < b.distance)
                {
                    best = Some(h)
                }
            }
            false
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
    if !valid(t) || !p.is_finite() {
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
    try_project_point_2d(s, t, p, mode).unwrap_or_else(PointProjection2d::invalid)
}
/// Unsigned distance to the boundary, also for points inside solids.
pub fn distance_to_point_2d(s: &impl ProjectPoint2d, t: Transform2, p: Vec2) -> Option<f32> {
    try_project_point_2d(s, t, p, SimdMode::Auto).map(|h| h.distance)
}

fn foot(p: DVec2, a: DVec2, b: DVec2) -> (DVec2, f64) {
    let e = b.sub(a);
    let t = if e.norm2() == 0. {
        0.
    } else {
        clamp_f64(p.sub(a).dot(e) / e.norm2(), 0., 1.)
    };
    (a.add(e.scale(t)), t)
}
fn edges<V: Copy + Into<DVec2>>(v: &[V]) -> impl Iterator<Item = (DVec2, DVec2)> + '_ {
    v.iter()
        .enumerate()
        .take(if v.len() == 2 { 1 } else { v.len() })
        .map(|(i, &a)| (a.into(), v[(i + 1) % v.len()].into()))
}
pub(crate) fn project_core(v: &[Vec2], r: f32, p: Vec2, id: u32) -> Option<PointProjection2d> {
    if !p.is_finite() {
        return None;
    }
    let p = wide(p);
    let r = f64::from(r);
    let mut interior = v.len() >= 3;
    let mut best = f64::INFINITY;
    let mut q = DVec2::ZERO;
    let mut fallback = wide(Vec2::Y);
    let mut feature = FeatureId::CONSTANT;
    let mut face_normal = false;
    for (i, (a, b)) in edges(v).enumerate() {
        let e = b.sub(a);
        let side = e.cross(p.sub(a));
        interior &= side >= 0.;
        let (f, t) = foot(p, a, b);
        let on_face = t > 0. && t < 1.;
        // Use the area rather than subtracting two nearly equal coordinates.
        let d = if on_face {
            side * side / e.norm2()
        } else {
            p.sub(f).norm2()
        };
        if d < best {
            q = f;
            face_normal = on_face;
            best = d;
            if e.norm2() > 0. {
                fallback = DVec2::new(-e.y, e.x)
                    .scale((if v.len() > 2 { -1. } else { 1. }) / sqrt_f64(e.norm2()));
                feature = if t == 0. || t == 1. {
                    FeatureId::new(((i + t as usize) % v.len()) as u8, 0, false)
                } else {
                    FeatureId::new(i as u8, 1, false)
                };
                if v.len() == 2 && t > 0. && t < 1. {
                    // Use area for medial ties on long capsule axes.
                    let ap = p.sub(a);
                    let tol = 8. * f64::EPSILON * ((e.x * ap.y).abs() + (e.y * ap.x).abs());
                    if side < -tol {
                        fallback = fallback.scale(-1.)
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
        p.sub(q).scale(1. / d)
    };
    let signed = if interior { -d - r } else { d - r };
    let point = q.add(n.scale(r)).narrow();
    let distance = flush_subnormal_f32(signed.abs() as f32);
    (point.is_finite() && distance.is_finite()).then_some(PointProjection2d {
        point,
        normal: n.narrow(),
        distance,
        inside: interior || (r > 0. && signed <= 0.),
        is_inside: signed < 0.,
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
struct Pair {
    a: DVec2,
    b: DVec2,
    s: f64,
    t: f64,
}
impl Pair {
    fn sq(&self) -> f64 {
        self.a.sub(self.b).norm2()
    }
}
fn segments(a: DVec2, b: DVec2, c: DVec2, d: DVec2) -> Pair {
    let u = b.sub(a);
    let v = d.sub(c);
    let w = c.sub(a);
    let det = u.cross(v);
    if det != 0. {
        let s = w.cross(v) / det;
        let t = w.cross(u) / det;
        if (0. ..=1.).contains(&s) && (0. ..=1.).contains(&t) {
            let x = a.add(u.scale(s));
            return Pair { a: x, b: x, s, t };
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
    let h = segments(wide(a0), wide(a1), wide(b0), wide(b1));
    SegmentDistance2d {
        point_a: h.a.narrow(),
        point_b: h.b.narrow(),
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
        let offset = wide(t.p).sub(origin);
        let (c, s) = (f64::from(t.q.cos), f64::from(t.q.sin));
        let r = f64::from(core.r);
        let mut min = DVec2::new(f64::INFINITY, f64::INFINITY);
        let mut max = DVec2::new(f64::NEG_INFINITY, f64::NEG_INFINITY);
        for (dst, &p) in v.iter_mut().zip(core.points()) {
            let p = wide(p);
            *dst = offset.add(DVec2::new(c * p.x - s * p.y, s * p.x + c * p.y));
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
}
fn contains(v: &[DVec2], p: DVec2) -> bool {
    v.len() >= 3 && edges(v).all(|(a, b)| b.sub(a).cross(p.sub(a)) >= 0.)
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
        let x = origin.add(p).narrow();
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
            let h = segments(x, y, z, w);
            let d = h.sq();
            if d <= r * r {
                return common(if r == 0. || boolean {
                    h.a
                } else {
                    h.a.add(h.b.sub(h.a).scale(a.r / r))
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
    let n = h.b.sub(h.a).scale(1. / d);
    let point_a = origin.add(h.a).add(n.scale(a.r)).narrow();
    let point_b = origin.add(h.b).sub(n.scale(b.r)).narrow();
    let distance = (d - r) as f32;
    (point_a.is_finite() && point_b.is_finite() && distance.is_finite()).then_some(
        ClosestPoints2d {
            point_a,
            point_b,
            distance,
        },
    )
}
fn search(
    a: &impl ShapeParts2d,
    ta: Transform2,
    b: &impl ShapeParts2d,
    tb: Transform2,
    boolean: bool,
) -> Option<ClosestPoints2d> {
    if !valid(ta) || !valid(tb) {
        return None;
    }
    let mut best: Option<ClosestPoints2d> = None;
    a.visit_parts(ta, |_, a, ta| {
        if !valid(ta) || a.validate().is_err() {
            return false;
        }
        let origin = wide(ta.p);
        let ca = PlacedCore::new(a, ta, origin);
        b.visit_parts(tb, |_, b, tb| {
            if !valid(tb) || b.validate().is_err() {
                return false;
            }
            let cb = PlacedCore::new(b, tb, origin);
            if let Some(h) = pair(&ca, &cb, origin, boolean)
                && best.is_none_or(|v| h.distance < v.distance)
            {
                best = Some(h);
                return h.distance == 0.;
            }
            false
        })
    });
    best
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
