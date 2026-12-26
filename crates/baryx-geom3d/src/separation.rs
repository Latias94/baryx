//! Unsigned separation without contact clipping.
use crate::{
    precision::{narrow, rotate, sqrt, wide},
    *,
};
use baryx_foundation::{
    math::{Aabb3, DVec3, Transform3, Vec3, clamp_f64, max_f64, min_f64},
    simd::SimdMode,
};
/// Closest points of two closed segments.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SegmentDistance3d {
    /// Witness on the first segment.
    pub point_a: Vec3,
    /// Witness on the second segment.
    pub point_b: Vec3,
    /// First segment fraction.
    pub s: f32,
    /// Second segment fraction.
    pub t: f32,
    /// Squared separation, infinite on invalid input.
    pub distance_sq: f32,
}
/// Minimizes the quadratic on the unit square, including parallel and point segments.
pub fn segment_distance_3d(a0: Vec3, a1: Vec3, b0: Vec3, b1: Vec3) -> SegmentDistance3d {
    let a = wide(a0);
    let b = wide(b0);
    let u = wide(a1) - a;
    let v = wide(b1) - b;
    let w = b - a;
    let mut result = SegmentDistance3d {
        point_a: Vec3::ZERO,
        point_b: Vec3::ZERO,
        s: 0.,
        t: 0.,
        distance_sq: f32::INFINITY,
    };
    if ![a0, a1, b0, b1].iter().all(|v| v.is_finite()) {
        return result;
    }
    let mut best = f64::INFINITY;
    let mut test = |s: f64, t: f64| {
        let p = a + (u * s);
        let q = b + (v * t);
        let d = (p - q).length_squared();
        if d < best {
            best = d;
            result = SegmentDistance3d {
                point_a: narrow(p),
                point_b: narrow(q),
                s: s as f32,
                t: t as f32,
                distance_sq: d as f32,
            };
        }
    };
    let fraction = |x: f64, y: f64| {
        if y == 0. {
            0.
        } else {
            clamp_f64(x / y, 0., 1.)
        }
    };
    for k in [0., 1.] {
        test(k, fraction(((u * k) - w).dot(v), v.length_squared()));
        test(fraction((w + (v * k)).dot(u), u.length_squared()), k);
    }
    let n = u.cross(v);
    let d = n.length_squared();
    if d > 0. {
        let s = w.cross(v).dot(n) / d;
        let t = w.cross(u).dot(n) / d;
        if (0.0..=1.).contains(&s) && (0.0..=1.).contains(&t) {
            test(s, t)
        }
    }
    result
}
/// World witnesses for the minimum unsigned distance. Overlap gives coincident witnesses.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ClosestPoints3d {
    /// First witness.
    pub point_a: Vec3,
    /// Second witness.
    pub point_b: Vec3,
    /// Unsigned separation computed before adding the world origin.
    pub distance: f32,
}
impl ClosestPoints3d {
    fn checked(a: DVec3, b: DVec3, d: f64) -> Option<Self> {
        let (point_a, point_b, distance) = (narrow(a), narrow(b), d as f32);
        (point_a.is_finite() && point_b.is_finite() && distance.is_finite()).then_some(Self {
            point_a,
            point_b,
            distance,
        })
    }
    fn flip(self) -> Self {
        Self {
            point_a: self.point_b,
            point_b: self.point_a,
            ..self
        }
    }
}
struct Cell(Aabb3);
impl ConvexSupport3d for Cell {
    fn support(&self, d: Vec3) -> Vec3 {
        let a = self.0.min;
        let b = self.0.max;
        Vec3::new(
            if d.x > 0. { b.x } else { a.x },
            if d.y > 0. { b.y } else { a.y },
            if d.z > 0. { b.z } else { a.z },
        )
    }
}
// A primitive callback returns the new maximum separation. Negative means stop.
fn parts(
    s: &Shape3d,
    area: Aabb3,
    limit: f32,
    m: SimdMode,
    mut f: impl FnMut(&dyn ConvexSupport3d) -> f32,
) {
    if let Some(v) = gjk::convex(s, m) {
        f(&v);
        return;
    }
    let mut bound = (limit as f64) * (limit as f64);
    let shrink = |d: f32| {
        if d < 0. {
            -1.
        } else {
            let d = d.next_up() as f64;
            d * d
        }
    };
    let area64 = [wide(area.min), wide(area.max)];
    match s {
        Shape3d::TriMesh(mesh) => heightfield::visit_nearest(
            mesh.bvh().nodes(),
            mesh.bvh().leaves(),
            area64,
            &mut bound,
            m,
            |id, l| {
                *l = shrink(f(&mesh.triangle(id as usize)));
            },
        ),
        Shape3d::HeightField(h) => heightfield::visit_nearest(
            h.blocks.nodes(),
            h.blocks.leaves(),
            area64,
            &mut bound,
            m,
            |id, l| {
                h.visit_block(id, |face| {
                    if *l >= 0. {
                        *l = shrink(f(&face.vertices));
                    }
                });
            },
        ),
        Shape3d::Voxels(v) => {
            let pad = Vec3::splat(limit);
            let b = if limit.is_finite() {
                Aabb3::new(area.min - pad, area.max + pad)
            } else {
                v.local_aabb()
            };
            v.visit_solid_bounds(b, |cell| {
                let gap = (area.min - cell.max)
                    .max(cell.min - area.max)
                    .max(Vec3::ZERO);
                if wide(gap).length_squared() <= bound {
                    bound = shrink(f(&Cell(cell)));
                }
                bound < 0.
            });
        }
        _ => {}
    }
}
fn support_bounds(a: &dyn ConvexSupport3d, t: Transform3) -> Aabb3 {
    let extent = |n: Vec3| n.dot(t.transform_point(a.support(t.q.inv_rotate(n)))) + a.radius();
    let hi = Vec3::new(extent(Vec3::X), extent(Vec3::Y), extent(Vec3::Z));
    let lo = -Vec3::new(extent(-Vec3::X), extent(-Vec3::Y), extent(-Vec3::Z));
    let pad = lo.abs().max(hi.abs()) * (16. * f32::EPSILON);
    Aabb3::new(lo - pad, hi + pad)
}
fn pair(
    a: &dyn ConvexSupport3d,
    ta: Transform3,
    b: &dyn ConvexSupport3d,
    tb: Transform3,
) -> Option<ClosestPoints3d> {
    let (v, x, y) = gjk::cast_core(a, ta, b, tb)?;
    let norm2 = wide(v).length_squared();
    let len = sqrt(norm2);
    let (ra, rb) = (a.radius() as f64, b.radius() as f64);
    let sum = ra + rb;
    let n = if len > 0. { -wide(v) / len } else { DVec3::X };
    let point_a = wide(ta.p) + (wide(x) + n * min_f64(len, ra));
    if norm2 <= sum * sum {
        ClosestPoints3d::checked(point_a, point_a, 0.)
    } else {
        ClosestPoints3d::checked(
            point_a,
            wide(ta.p) + (wide(y) - n * rb),
            max_f64(0., len - sum),
        )
    }
}
// Keep the distance usable for overlap even if the common boundary is
// beyond the representable range of a Vec3 witness.
fn two_planes(
    h: &HalfSpace3d,
    ta: Transform3,
    g: &HalfSpace3d,
    tb: Transform3,
) -> (DVec3, DVec3, f64) {
    let origin = wide(ta.p);
    let n = rotate(ta.q, wide(h.normal));
    let r = rotate(tb.q, wide(g.normal));
    let p = n * (h.offset as f64 / n.length_squared());
    let gap = r.dot(p - (wide(tb.p) - origin)) - g.offset as f64;
    let dir = n.cross(r);
    let q = if gap <= 0. {
        p
    } else if dir.length_squared() > 0. {
        // Move along the first plane until we reach the second.
        p - dir.cross(n) * (gap / dir.length_squared())
    } else if n.dot(r) > 0. {
        p - r * (gap / r.length_squared())
    } else {
        return (
            origin + p,
            origin + (p - r * (gap / r.length_squared())),
            gap / sqrt(r.length_squared()),
        );
    };
    (origin + q, origin + q, 0.)
}
fn plane_pair(
    h: &HalfSpace3d,
    ta: Transform3,
    b: &Shape3d,
    tb: Transform3,
    m: SimdMode,
) -> Option<ClosestPoints3d> {
    if let Shape3d::HalfSpace(g) = b {
        let (a, b, d) = two_planes(h, ta, g, tb);
        return ClosestPoints3d::checked(a, b, d);
    }
    let n = rotate(ta.q, wide(h.normal));
    let origin = wide(ta.p);
    let delta = wide(tb.p) - origin;
    let mut best = None;
    let mut limit = f64::INFINITY;
    let length = sqrt(n.length_squared());
    let unit = n / length;
    let direction = narrow(rotate(tb.q.conjugate(), -unit));
    parts(
        b,
        b.compute_aabb(Transform3::IDENTITY),
        f32::INFINITY,
        m,
        |part| {
            let p =
                delta + rotate(tb.q, wide(part.support(direction))) - unit * part.radius() as f64;
            let distance = max_f64(0., (n.dot(p) - h.offset as f64) / length);
            if distance < limit
                && let Some(hit) =
                    ClosestPoints3d::checked(origin + (p - unit * distance), origin + p, distance)
            {
                best = Some(hit);
                limit = distance;
            }
            if limit == 0. { -1. } else { f32::INFINITY }
        },
    );
    best
}
fn solve(
    a: &Shape3d,
    ta: Transform3,
    b: &Shape3d,
    tb: Transform3,
    m: SimdMode,
    overlap: bool,
) -> Option<ClosestPoints3d> {
    if !valid_tf(ta)
        || !valid_tf(tb)
        || a.validate().is_err()
        || b.validate().is_err()
        || a.is_empty()
        || b.is_empty()
    {
        return None;
    }
    let (a, b) = (a.baked(), b.baked());
    if let Shape3d::HalfSpace(h) = a {
        return plane_pair(h, ta, b, tb, m);
    }
    if let Shape3d::HalfSpace(h) = b {
        return plane_pair(h, tb, a, ta, m).map(ClosestPoints3d::flip);
    }
    let aa = a.compute_aabb(ta);
    let bb = b.compute_aabb(tb);
    if overlap && !aa.intersects(bb) {
        return None;
    }
    let mut best: Option<ClosestPoints3d> = None;
    let mut limit = if overlap { 0. } else { f32::INFINITY };
    parts(a, export::local_box(ta, bb), limit, m, |pa| {
        let area = if a.is_concave() && b.is_concave() {
            export::local_box(tb, support_bounds(pa, ta))
        } else {
            export::local_box(tb, aa)
        };
        parts(b, area, limit, m, |pb| {
            if let Some(hit) = pair(pa, ta, pb, tb)
                && hit.distance <= limit
                && best.is_none_or(|v| hit.distance < v.distance)
            {
                limit = if hit.distance == 0. {
                    -1.
                } else {
                    hit.distance.next_up()
                };
                best = Some(hit);
            }
            limit
        });
        limit
    });
    best
}
/// Tests for touching or overlap, stopping on the first confirmed primitive pair.
pub fn intersection_test_3d(
    a: &Shape3d,
    ta: Transform3,
    b: &Shape3d,
    tb: Transform3,
    mode: SimdMode,
) -> bool {
    // Nonparallel half-spaces always intersect, even when their common
    // boundary lies beyond the representable range of a Vec3 witness.
    if let (Shape3d::HalfSpace(h), Shape3d::HalfSpace(g)) = (a.baked(), b.baked()) {
        if !valid_tf(ta) || !valid_tf(tb) || a.validate().is_err() || b.validate().is_err() {
            return false;
        }
        return two_planes(h, ta, g, tb).2 == 0.;
    }
    solve(a, ta, b, tb, mode, true).is_some_and(|v| v.distance == 0.)
}
/// Finds minimum separation for solids, open triangle surfaces and occupied voxel cells.
/// Returns `None` if no finite public witnesses can represent the result.
pub fn shape_distance_3d(
    a: &Shape3d,
    ta: Transform3,
    b: &Shape3d,
    tb: Transform3,
    mode: SimdMode,
) -> Option<ClosestPoints3d> {
    solve(a, ta, b, tb, mode, false)
}
pub(crate) fn overlaps_triangle(
    a: &Shape3d,
    ta: Transform3,
    t: [Vec3; 3],
    tb: Transform3,
    m: SimdMode,
) -> bool {
    if let Shape3d::HalfSpace(h) = a.baked() {
        let n = rotate(ta.q, wide(h.normal));
        let delta = wide(tb.p) - wide(ta.p);
        return t
            .iter()
            .any(|&x| n.dot(rotate(tb.q, wide(x)) + delta) <= h.offset as f64);
    }
    let mut hit = false;
    parts(
        a.baked(),
        export::local_box(ta, export::bounds(t.map(|p| world(tb, p)))),
        0.,
        m,
        |part| {
            hit = pair(part, ta, &t, tb).is_some_and(|p| p.distance == 0.);
            if hit { -1. } else { 0. }
        },
    );
    hit
}
