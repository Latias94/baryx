//! Analytic 2D shape raycasts and point-containment queries (ADR-0005, ADR-0006).

use baryx_foundation::bvh::Ray2d;
use baryx_foundation::math::{
    DVec2, Rot2, Transform2, Vec2, abs_f32, canonicalize_zero_f32, clamp_f32, clamp_f64,
    flush_subnormal_f32, max_f32, min_f32, min_f64, sqrt_f32, sqrt_f64,
};

use crate::precision::{narrow, wide};
use crate::shape::{Capsule2d, Circle2d, ConvexPolygon2d, Segment2d, Shape2d};

/// Exact surface hit returned by [`raycast_shape_2d`].
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct ShapeRayHit2d {
    /// Ray hit parameter `t` in `[0.0, ray.max_t]`.
    pub t: f32,
    /// Outward world normal. Inside a solid it opposes the ray direction,
    /// with positive Y for a stationary ray.
    pub normal: Vec2,
    /// Hit point in world space (`ray.origin + ray.dir * t`).
    pub point: Vec2,
}

/// Performs an exact analytic raycast against `shape` positioned at `tf`.
pub fn raycast_shape_2d(shape: &Shape2d, tf: Transform2, ray: Ray2d) -> Option<ShapeRayHit2d> {
    RayDirection2d::new(ray.dir).cast(shape, tf, ray.origin, ray.max_t)
}

/// Direction data shared by all shape tests along one world ray.
#[derive(Clone, Copy, Debug)]
pub struct RayDirection2d {
    dir: Vec2,
    length: f64,
    unit: Vec2,
}
impl RayDirection2d {
    /// Normalize once in a scale-invariant manner while retaining the caller's parameterization.
    #[inline]
    pub fn new(dir: Vec2) -> Self {
        let scale = max_f32(abs_f32(dir.x), abs_f32(dir.y));
        if !scale.is_finite() || scale == 0.0 {
            return Self {
                dir,
                length: 0.0,
                unit: Vec2::ZERO,
            };
        }
        let inv_scale = 1.0 / scale;
        let (sx, sy) = if inv_scale.is_finite() {
            (dir.x * inv_scale, dir.y * inv_scale)
        } else {
            (dir.x / scale, dir.y / scale)
        };
        if (sx.abs() == 1. && sy == 0.) || (sy.abs() == 1. && sx == 0.) {
            return Self {
                dir,
                length: f64::from(scale),
                unit: Vec2::new(sx, sy),
            };
        }
        let norm = sqrt_f32((sx * sx) + (sy * sy));
        let unit = Vec2::new(sx / norm, sy / norm);
        let length = (scale as f64) * (norm as f64);
        Self { dir, length, unit }
    }
    /// Test a fixture with a per-candidate origin and distance limit.
    #[inline]
    pub fn cast(
        &self,
        shape: &Shape2d,
        tf: Transform2,
        origin: Vec2,
        max_t: f32,
    ) -> Option<ShapeRayHit2d> {
        self.candidate(shape, tf, origin, max_t)?.finish()
    }

    /// Intersect in fixture-relative coordinates without rounding either the ray
    /// origin or the caller's parameter to f32. Returns (t, normal, started_inside).
    #[doc(hidden)]
    pub fn cast_relative_f64(
        &self,
        shape: &Shape2d,
        q: Rot2,
        origin: DVec2,
        solid: bool,
    ) -> Option<(f64, Vec2, bool)> {
        if !origin.is_finite()
            || self.length == 0.
            || !self.dir.is_finite()
            || !crate::valid_tf(Transform2 { p: Vec2::ZERO, q })
            || shape.validate().is_err()
        {
            return None;
        }
        let inv = |v: DVec2| {
            let (c, s) = (f64::from(q.cos), f64::from(q.sin));
            DVec2::new(c * v.x + s * v.y, c * v.y - s * v.x)
        };
        let ray = LocalLine {
            o: inv(origin),
            d: inv(wide(self.dir)),
        };
        if !ray.o.is_finite() {
            return None;
        }
        let shape = shape.primitive();
        let span = match shape {
            Shape2d::Circle(c) => ray.disk(c.center, c.radius),
            Shape2d::Box(b) => ray.polygon(&b.to_polygon()),
            Shape2d::Polygon(p) => ray.polygon(p),
            Shape2d::Capsule(c) => ray.capsule(c.a, c.b, c.radius),
            Shape2d::Segment(s) => ray.segment(s.a, s.b, false),
            Shape2d::ChainSegment(s) => ray.segment(s.a, s.b, true),
            Shape2d::Scaled(_) => None,
        }?;
        if span.last.0 < 0. {
            return None;
        }
        let inside = span.first.0 <= 0.;
        let (t, normal) =
            if inside && !matches!(shape, Shape2d::Segment(_) | Shape2d::ChainSegment(_)) {
                if solid {
                    return Some((0., -self.unit, true));
                }
                span.last
            } else {
                span.first
            };
        let normal = q.rotate(normal).normalize_or_zero().flush_subnormal();
        (t.is_finite() && normal.is_finite()).then_some((
            if t == 0. { 0. } else { t },
            normal,
            inside,
        ))
    }

    /// Intersect a validated fixture, deferring world-space reconstruction.
    #[doc(hidden)]
    #[inline]
    pub fn candidate(
        &self,
        shape: &Shape2d,
        tf: Transform2,
        origin: Vec2,
        max_t: f32,
    ) -> Option<RayCandidate2d> {
        if !crate::valid_tf(tf) || shape.validate().is_err() {
            return None;
        }
        let shape = shape.primitive();
        if !origin.is_finite() || !self.dir.is_finite() || !max_t.is_finite() || max_t < 0.0 {
            return None;
        }
        if self.length == 0.0 {
            return point_in_shape_2d(shape, tf, origin).then_some(RayCandidate2d {
                t: 0.,
                exact: 0.,
                normal: Vec2::Y,
                origin,
                dir: self.dir,
                q: None,
            });
        }
        let scaled_max_t = min_f64((max_t as f64) * self.length, f32::MAX as f64) as f32;

        let delta = narrow(wide(origin) - wide(tf.p));
        let (local_origin, local_dir) =
            if tf.q == baryx_foundation::math::Rot2::IDENTITY && delta.is_finite() {
                (delta, self.unit)
            } else {
                (tf.q.inv_rotate(delta), tf.q.inv_rotate(self.unit))
            };

        let local_hit = match *shape {
            Shape2d::Scaled(_) => return None,
            Shape2d::Circle(c) => raycast_circle(c, local_origin, local_dir, scaled_max_t),
            Shape2d::Box(b) => {
                // If a corner displacement overflows, the polygon's zero
                // coefficients can multiply infinity. Preserve that rare case.
                if !(local_origin.abs() + b.half_extents).is_finite() {
                    raycast_polygon(&b.to_polygon(), local_origin, local_dir, scaled_max_t)
                } else {
                    raycast_box(b.half_extents, local_origin, local_dir, scaled_max_t)
                }
            }
            Shape2d::Polygon(p) => raycast_polygon(&p, local_origin, local_dir, scaled_max_t),
            Shape2d::Capsule(c) => raycast_capsule(c, local_origin, local_dir, scaled_max_t),
            Shape2d::Segment(s) => raycast_segment(s, local_origin, local_dir, scaled_max_t, false),
            Shape2d::ChainSegment(c) => raycast_segment(
                Segment2d { a: c.a, b: c.b },
                local_origin,
                local_dir,
                scaled_max_t,
                true,
            ),
        }?;

        let t_f64 = clamp_f64((local_hit.t as f64) / self.length, 0.0, max_t as f64);
        let candidate = RayCandidate2d {
            t: canonicalize_zero_f32(flush_subnormal_f32(t_f64 as f32)),
            exact: t_f64,
            normal: local_hit.normal.unwrap_or(-self.unit),
            origin,
            dir: self.dir,
            q: local_hit.normal.map(|_| tf.q),
        };
        // An overflowing point must never displace another valid candidate.
        if !candidate.t.is_finite() || !candidate.normal.is_finite() {
            return None;
        }
        if origin.x.abs() > f32::MAX * 0.5
            || origin.y.abs() > f32::MAX * 0.5
            || t_f64 * f64::from(max_f32(self.dir.x.abs(), self.dir.y.abs()))
                > f64::from(f32::MAX) * 0.5
        {
            candidate.finish()?;
        }
        Some(candidate)
    }
}

#[doc(hidden)]
#[derive(Clone, Copy)]
pub struct RayCandidate2d {
    pub t: f32,
    pub(crate) exact: f64,
    normal: Vec2,
    origin: Vec2,
    dir: Vec2,
    // Interior normals already use the original world direction.
    q: Option<baryx_foundation::math::Rot2>,
}
impl RayCandidate2d {
    #[inline]
    pub fn finish(self) -> Option<ShapeRayHit2d> {
        let point = narrow(wide(self.origin) + wide(self.dir) * self.exact).flush_subnormal();
        let normal = self
            .q
            .map_or(self.normal, |q| q.rotate(self.normal).normalize_or_zero())
            .flush_subnormal();
        (point.is_finite() && normal.is_finite()).then_some(ShapeRayHit2d {
            t: self.t,
            point,
            normal,
        })
    }
}

/// Returns `true` if world `point` lies inside or on the boundary of `shape` at `tf`.
pub fn point_in_shape_2d(shape: &Shape2d, tf: Transform2, point: Vec2) -> bool {
    if !point.is_finite() || !crate::valid_tf(tf) || shape.validate().is_err() {
        return false;
    }
    if let Some(inside) = crate::distance::primitive_contains(shape.primitive(), tf, point) {
        return inside;
    }
    crate::try_project_point_2d(shape, tf, point, baryx_foundation::simd::SimdMode::Auto)
        .is_some_and(|hit| hit.is_inside)
}

fn point_in_polygon_local(poly: &ConvexPolygon2d, p: Vec2) -> bool {
    let verts = poly.vertices();
    let norms = poly.normals();
    if verts.is_empty() {
        return false;
    }
    let mut inside_core = true;
    for i in 0..verts.len() {
        if norms[i].dot(p - verts[i]) > 0.0 {
            inside_core = false;
            break;
        }
    }
    if inside_core {
        return true;
    }
    if poly.radius <= 0.0 {
        return false;
    }
    // Exact Minkowski rounded-polygon containment via minimum distance to core edges.
    let mut min_dist_sq = f32::INFINITY;
    for i in 0..verts.len() {
        let a = verts[i];
        let b = verts[(i + 1) % verts.len()];
        let ab = b - a;
        let len_sq = ab.length_squared();
        let t = if len_sq > 1.0e-20 {
            clamp_f32((p - a).dot(ab) / len_sq, 0.0, 1.0)
        } else {
            0.0
        };
        let closest = a + ab * t;
        min_dist_sq = min_f32(min_dist_sq, (p - closest).length_squared());
    }
    min_dist_sq <= poly.radius * poly.radius
}

// Keep the line parameter in the original direction, including for exit hits.
// The intersection with a convex solid is a single closed interval. Rounded
// solids are unions of their core, edge strips and disks, so only the two
// extreme intersections are needed.
struct LineSpan {
    first: (f64, Vec2),
    last: (f64, Vec2),
}
impl LineSpan {
    fn include(span: &mut Option<Self>, other: Option<Self>) {
        let Some(other) = other else { return };
        if let Some(s) = span {
            if other.first.0 < s.first.0 {
                s.first = other.first;
            }
            if other.last.0 > s.last.0 {
                s.last = other.last;
            }
        } else {
            *span = Some(other);
        }
    }
}
struct LocalLine {
    o: DVec2,
    d: DVec2,
}
impl LocalLine {
    fn disk(&self, center: Vec2, radius: f32) -> Option<LineSpan> {
        let s = self.o - wide(center);
        let len2 = self.d.dot(self.d);
        let proj = -s.dot(self.d);
        let cross = self.d.perp_dot(s);
        let r = f64::from(radius);
        let disc = r * r * len2 - cross * cross;
        if !disc.is_finite() || disc < 0. {
            return None;
        }
        let root = sqrt_f64(disc);
        // Form the normal from perpendicular and longitudinal components to
        // avoid subtracting two distant points at the surface.
        let hit = |along| {
            let n = (DVec2::new(-self.d.y, self.d.x) * cross + self.d * along) / len2;
            ((proj + along) / len2, narrow(n / r))
        };
        Some(LineSpan {
            first: hit(-root),
            last: hit(root),
        })
    }

    fn planes(&self, planes: impl IntoIterator<Item = (DVec2, DVec2)>) -> Option<LineSpan> {
        let mut first = (f64::NEG_INFINITY, Vec2::ZERO);
        let mut last = (f64::INFINITY, Vec2::ZERO);
        for (point, n) in planes {
            let num = n.dot(point - self.o);
            let den = n.dot(self.d);
            if den == 0. {
                if num < 0. {
                    return None;
                }
                continue;
            }
            let t = num / den;
            if den < 0. && t > first.0 {
                first = (t, narrow(n));
            }
            if den > 0. && t < last.0 {
                last = (t, narrow(n));
            }
            if first.0 > last.0 {
                return None;
            }
        }
        Some(LineSpan { first, last })
    }

    fn polygon(&self, p: &ConvexPolygon2d) -> Option<LineSpan> {
        let v = p.vertices();
        let mut span = self.planes(v.iter().zip(p.normals()).map(|(&a, &n)| (wide(a), wide(n))));
        if p.radius > 0. {
            for i in 0..v.len() {
                LineSpan::include(&mut span, self.disk(v[i], p.radius));
                LineSpan::include(&mut span, self.strip(v[i], v[(i + 1) % v.len()], p.radius));
            }
        }
        span
    }

    fn capsule(&self, a: Vec2, b: Vec2, radius: f32) -> Option<LineSpan> {
        let mut span = self.disk(a, radius);
        LineSpan::include(&mut span, self.disk(b, radius));
        LineSpan::include(&mut span, self.strip(a, b, radius));
        span
    }

    fn strip(&self, a: Vec2, b: Vec2, radius: f32) -> Option<LineSpan> {
        let e = wide(b) - wide(a);
        if e == DVec2::ZERO {
            return None;
        }
        let u = e / sqrt_f64(e.dot(e));
        let n = DVec2::new(-u.y, u.x);
        let r = n * f64::from(radius);
        self.planes([
            (wide(a), -u),
            (wide(b), u),
            (wide(a) + r, n),
            (wide(a) - r, -n),
        ])
    }

    fn segment(&self, a: Vec2, b: Vec2, one_sided: bool) -> Option<LineSpan> {
        let e = wide(b) - wide(a);
        let den = e.perp_dot(self.d);
        if den == 0. || (one_sided && den > 0.) {
            return None;
        }
        let delta = wide(a) - self.o;
        let u = self.d.perp_dot(delta) / den;
        if !(0.0..=1.0).contains(&u) {
            return None;
        }
        let n = narrow(DVec2::new(-e.y, e.x) / sqrt_f64(e.dot(e)));
        let hit = (e.perp_dot(delta) / den, if den < 0. { n } else { -n });
        Some(LineSpan {
            first: hit,
            last: hit,
        })
    }
}

struct LocalRayHit {
    t: f32,
    // No surface normal exists when the ray starts in a solid.
    normal: Option<Vec2>,
}
impl LocalRayHit {
    const INSIDE: Self = Self {
        t: 0.,
        normal: None,
    };
}

/// Cancellation-free analytic circle raycast for unit-length `dir`.
fn raycast_circle(c: Circle2d, origin: Vec2, unit_dir: Vec2, max_t: f32) -> Option<LocalRayHit> {
    let s = origin - c.center;
    let r_sq = c.radius * c.radius;
    if s.dot(s) <= r_sq {
        return Some(LocalRayHit::INSIDE);
    }
    let proj = -s.dot(unit_dir);
    if proj < 0.0 {
        return None;
    }
    // Perpendicular offset from circle center to closest point on ray line: eliminates `s.s - r^2`
    // catastrophic cancellation for distant small circles.
    let perp = s + unit_dir * proj;
    let disc = r_sq - perp.dot(perp);
    if disc < 0.0 {
        return None;
    }
    let t = proj - sqrt_f32(disc);
    if t < 0.0 || t > max_t {
        return None;
    }
    let hit = origin + unit_dir * t;
    Some(LocalRayHit {
        t,
        normal: Some((hit - c.center).normalize_or_zero()),
    })
}

// Box2d stores only half extents. Rounded polygons still use the offset
// segments and corner arcs below. Match the polygon's strict pre-division
// comparisons, including the bottom/right/top/left priority at corners.
#[inline]
fn raycast_box(h: Vec2, o: Vec2, d: Vec2, max_t: f32) -> Option<LocalRayHit> {
    // With one moving axis the other two faces only test membership.
    // Keep the original f32 numerator and f64 division at closed endpoints.
    if (d.x == 0.) != (d.y == 0.) {
        let (speed, x, hx, y, hy, axis) = if d.x == 0. {
            (d.y, o.y, h.y, o.x, h.x, Vec2::Y)
        } else {
            (d.x, o.x, h.x, o.y, h.y, Vec2::X)
        };
        if y.abs() > hy {
            return None;
        }
        if x.abs() <= hx {
            return Some(LocalRayHit::INSIDE);
        }
        if (x > 0.) == (speed > 0.) {
            return None;
        }
        let time = f64::from(x.abs() - hx) / f64::from(speed.abs());
        return (time <= f64::from(max_t)).then_some(LocalRayHit {
            t: time as f32,
            normal: Some(if speed < 0. { axis } else { -axis }),
        });
    }
    let mut lower = 0.0_f64;
    let mut upper = max_t as f64;
    let mut normal = None;
    let mut face = |num: f32, den: f32, n: Vec2| {
        if den == 0.0 {
            return num >= 0.0;
        }
        let num64 = num as f64;
        let den64 = den as f64;
        if den < 0.0 && num64 < lower * den64 {
            lower = num64 / den64;
            normal = Some(n);
        } else if den > 0.0 && num64 < upper * den64 {
            upper = num64 / den64;
        }
        upper >= lower
    };
    if face(h.y + o.y, -d.y, Vec2::new(0., -1.))
        && face(h.x - o.x, d.x, Vec2::X)
        && face(h.y - o.y, d.y, Vec2::Y)
        && face(h.x + o.x, -d.x, Vec2::new(-1., 0.))
    {
        Some(LocalRayHit {
            t: lower as f32,
            normal,
        })
    } else {
        None
    }
}

fn raycast_polygon(
    poly: &ConvexPolygon2d,
    origin: Vec2,
    unit_dir: Vec2,
    max_t: f32,
) -> Option<LocalRayHit> {
    let verts = poly.vertices();
    let norms = poly.normals();
    if verts.is_empty() {
        return None;
    }

    if poly.radius > 0.0 {
        // Exact Minkowski rounded-polygon raycast: interior check + offset face segments + corner arcs.
        if point_in_polygon_local(poly, origin) {
            return Some(LocalRayHit::INSIDE);
        }
        let mut best: Option<LocalRayHit> = None;
        let mut best_t = max_t;
        for i in 0..verts.len() {
            let v0 = verts[i];
            let v1 = verts[(i + 1) % verts.len()];
            let n = norms[i];
            let seg = Segment2d {
                a: v0 + n * poly.radius,
                b: v1 + n * poly.radius,
            };
            if let Some(h) = raycast_segment(seg, origin, unit_dir, best_t, false)
                && h.normal.is_some_and(|normal| normal.dot(n) > 0.)
            {
                best_t = h.t;
                best = Some(LocalRayHit {
                    t: h.t,
                    normal: Some(n),
                });
            }
            if let Some(h) = raycast_circle(
                Circle2d {
                    center: v0,
                    radius: poly.radius,
                },
                origin,
                unit_dir,
                best_t,
            ) {
                best_t = h.t;
                best = Some(h);
            }
        }
        return best;
    }

    let mut lower = 0.0f64;
    let mut upper = max_t as f64;
    let mut hit_index: Option<usize> = None;

    for i in 0..verts.len() {
        let num = norms[i].dot(verts[i] - origin);
        let den = norms[i].dot(unit_dir);
        if den == 0.0 {
            if num < 0.0 {
                return None;
            }
        } else {
            let num64 = num as f64;
            let den64 = den as f64;
            if den < 0.0 && num64 < lower * den64 {
                lower = num64 / den64;
                hit_index = Some(i);
            } else if den > 0.0 && num64 < upper * den64 {
                upper = num64 / den64;
            }
        }
        if upper < lower {
            return None;
        }
    }
    let normal = hit_index.map(|idx| norms[idx]);
    Some(LocalRayHit {
        t: lower as f32,
        normal,
    })
}

fn raycast_segment(
    seg: Segment2d,
    origin: Vec2,
    unit_dir: Vec2,
    max_t: f32,
    one_sided: bool,
) -> Option<LocalRayHit> {
    let e = seg.b - seg.a;
    let e_len_sq = e.length_squared();
    if e_len_sq <= 1.0e-20 {
        return None;
    }
    let normal = Vec2::new(-e.y, e.x).normalize_or_zero();
    let denom = normal.dot(unit_dir);
    if one_sided && denom >= 0.0 {
        return None;
    }
    if denom == 0.0 {
        return None;
    }
    let t64 = (normal.dot(seg.a - origin) as f64) / (denom as f64);
    if !(0.0..=(max_t as f64)).contains(&t64) {
        return None;
    }
    let hit = Vec2::new(
        ((origin.x as f64) + (unit_dir.x as f64) * t64) as f32,
        ((origin.y as f64) + (unit_dir.y as f64) * t64) as f32,
    );
    let u = (hit - seg.a).dot(e) / e_len_sq;
    if !(0.0..=1.0).contains(&u) {
        return None;
    }
    let out_n = if denom < 0.0 { normal } else { -normal };
    Some(LocalRayHit {
        t: t64 as f32,
        normal: Some(out_n),
    })
}

fn raycast_capsule(c: Capsule2d, origin: Vec2, unit_dir: Vec2, max_t: f32) -> Option<LocalRayHit> {
    // Interior containment check consistent with circle and polygon raycasts.
    let axis = c.b - c.a;
    let axis_len_sq = axis.length_squared();
    let t_seg = if axis_len_sq > 1.0e-20 {
        clamp_f32((origin - c.a).dot(axis) / axis_len_sq, 0.0, 1.0)
    } else {
        0.0
    };
    let closest = c.a + axis * t_seg;
    let diff = origin - closest;
    if diff.length_squared() <= c.radius * c.radius {
        return Some(LocalRayHit::INSIDE);
    }

    // Test both end caps and the cylindrical side strips, taking the earliest positive hit.
    let mut best: Option<LocalRayHit> = None;
    let mut best_t = max_t;

    for center in [c.a, c.b] {
        if let Some(h) = raycast_circle(
            Circle2d {
                center,
                radius: c.radius,
            },
            origin,
            unit_dir,
            best_t,
        ) {
            best_t = h.t;
            best = Some(h);
        }
    }

    let axis_len = sqrt_f32(axis_len_sq);
    if axis_len > 1.0e-7 {
        let u = axis * (1.0 / axis_len);
        let n = Vec2::new(-u.y, u.x);
        for sign in [1.0f32, -1.0f32] {
            let side_n = n * sign;
            let s_a = c.a + side_n * c.radius;
            let s_b = c.b + side_n * c.radius;
            if let Some(h) = raycast_segment(
                Segment2d { a: s_a, b: s_b },
                origin,
                unit_dir,
                best_t,
                false,
            ) {
                best_t = h.t;
                best = Some(LocalRayHit {
                    t: h.t,
                    normal: Some(side_n),
                });
            }
        }
    }
    best
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::shape::{Box2d, Circle2d};
    use baryx_foundation::math::Rot2;

    #[test]
    fn relative_ray_preserves_entry_and_exit_for_curved_and_flat_surfaces() {
        let ray = RayDirection2d::new(Vec2::X * 3.);
        let square = Box2d::try_new(Vec2::splat(0.5)).unwrap().to_polygon();
        for shape in [
            Shape2d::Circle(Circle2d::try_new(1.).unwrap()),
            Shape2d::Capsule(Capsule2d::try_vertical(1., 1.).unwrap()),
            Shape2d::Polygon(ConvexPolygon2d::try_from_points(square.vertices(), 0.5).unwrap()),
            Shape2d::Box(Box2d::try_new(Vec2::ONE).unwrap()),
        ] {
            let cast = |o| {
                ray.cast_relative_f64(&shape, Rot2::IDENTITY, o, false)
                    .unwrap()
            };
            assert_eq!(cast(-DVec2::X * 2.), (1. / 3., -Vec2::X, false));
            assert_eq!(cast(DVec2::ZERO), (1. / 3., Vec2::X, true));
            let x = 2.000_000_001;
            let (t, _, _) = cast(-DVec2::X * x);
            assert!((t - (x - 1.) / 3.).abs() <= f64::EPSILON);
        }
        let seg = Shape2d::Segment(Segment2d::try_new(-Vec2::Y, Vec2::Y).unwrap());
        let cast = |o| ray.cast_relative_f64(&seg, Rot2::IDENTITY, o, true);
        assert_eq!(cast(-DVec2::X), Some((1. / 3., -Vec2::X, false)));
        assert!(cast(DVec2::new(-1., 1.1)).is_none());
    }

    #[test]
    fn interior_normals_oppose_the_world_ray_for_all_solids() {
        let rect = Box2d::try_new(Vec2::ONE).unwrap();
        let poly = rect.to_polygon();
        assert_eq!(poly.vertices.len(), crate::MAX_POLYGON_VERTICES_2D);
        for shape in [
            Shape2d::Circle(Circle2d::try_new(1.).unwrap()),
            Shape2d::Capsule(Capsule2d::try_vertical(1., 0.5).unwrap()),
            Shape2d::Box(rect),
            Shape2d::Polygon(poly),
            Shape2d::Polygon(ConvexPolygon2d {
                radius: 0.25,
                ..poly
            }),
        ] {
            for q in [Rot2::IDENTITY, Rot2::from_radians(0.73)] {
                let tf = Transform2 { p: Vec2::Y, q };
                for (dir, expected) in [
                    (Vec2::ZERO, Vec2::Y),
                    (Vec2::X, -Vec2::X),
                    (Vec2::new(3., -4.), Vec2::new(-0.6, 0.8)),
                    (Vec2::new(f32::from_bits(1), 0.), -Vec2::X),
                ] {
                    let ray = Ray2d {
                        origin: tf.p + Vec2::X * 0.1,
                        dir,
                        max_t: 0.,
                    };
                    let h = raycast_shape_2d(&shape, tf, ray).unwrap();
                    assert_eq!(h.t, 0.);
                    assert_eq!(h.normal, expected);
                }
            }
        }
    }

    #[test]
    fn analytic_raycasts_hit_circle_and_rotated_box() {
        let circle = Shape2d::Circle(Circle2d::try_new(1.0).unwrap());
        let ray = Ray2d {
            origin: Vec2::new(-5.0, 0.0),
            dir: Vec2::X,
            max_t: 10.0,
        };
        let hit = raycast_shape_2d(&circle, Transform2::default(), ray).unwrap();
        assert!(abs_f32(hit.t - 4.0) < 1.0e-5);
        assert!(abs_f32(hit.normal.x + 1.0) < 1.0e-5);

        let b = Shape2d::Box(Box2d::try_new(Vec2::new(1.0, 1.0)).unwrap());
        let tf = Transform2 {
            p: Vec2::ZERO,
            q: Rot2::from_radians(core::f32::consts::FRAC_PI_4),
        };
        let hit_b = raycast_shape_2d(&b, tf, ray).unwrap();
        assert!(abs_f32(hit_b.t - (5.0 - sqrt_f32(2.0))) < 1.0e-4);
        assert!(point_in_shape_2d(&b, tf, Vec2::new(0.0, 0.0)));
        assert!(!point_in_shape_2d(&b, tf, Vec2::new(2.0, 0.0)));
    }

    #[test]
    fn raycast_handles_distant_small_circle_capsule_interior_rounded_polygon_and_nan() {
        // Distant small circle: `(-128, 0)` -> `(0, 0)`, `r = 1/64` (cancellation test).
        let tiny = Shape2d::Circle(Circle2d::try_new(1.0 / 64.0).unwrap());
        let ray = Ray2d {
            origin: Vec2::new(-128.0, 0.0),
            dir: Vec2::X,
            max_t: 200.0,
        };
        let hit = raycast_shape_2d(&tiny, Transform2::default(), ray)
            .expect("distant small circle must not miss due to s.s - r^2 cancellation");
        assert!(abs_f32(hit.t - (128.0 - 1.0 / 64.0)) < 1.0e-3);

        // Capsule interior ray starts at t = 0.0.
        let cap = Shape2d::Capsule(Capsule2d::try_vertical(1.0, 0.5).unwrap());
        let inside_hit = raycast_shape_2d(
            &cap,
            Transform2::default(),
            Ray2d {
                origin: Vec2::new(0.1, 0.0),
                dir: Vec2::X,
                max_t: 5.0,
            },
        )
        .expect("interior capsule ray must hit at t = 0");
        assert_eq!(inside_hit.t, 0.0);

        // Rounded polygon corner: point at `(1.0 + 0.45, 1.0 + 0.45)` is outside radius 0.5 circle
        // centered at `(1, 1)` (`sqrt(0.45^2 + 0.45^2) = 0.636 > 0.5`), even though mitered halfspace
        // would falsely accept it!
        let rpoly = Shape2d::Polygon(
            ConvexPolygon2d::try_from_points(
                &[
                    Vec2::new(-1.0, -1.0),
                    Vec2::new(1.0, -1.0),
                    Vec2::new(1.0, 1.0),
                    Vec2::new(-1.0, 1.0),
                ],
                0.5,
            )
            .unwrap(),
        );
        assert!(!point_in_shape_2d(
            &rpoly,
            Transform2::default(),
            Vec2::new(1.45, 1.45)
        ));
        assert!(point_in_shape_2d(
            &rpoly,
            Transform2::default(),
            Vec2::new(1.3, 1.3)
        ));

        // NaN max_t must be rejected safely.
        assert!(
            raycast_shape_2d(
                &tiny,
                Transform2::default(),
                Ray2d {
                    origin: Vec2::ZERO,
                    dir: Vec2::X,
                    max_t: f32::NAN,
                },
            )
            .is_none()
        );
    }
}
