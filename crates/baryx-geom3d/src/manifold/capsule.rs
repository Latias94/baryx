use super::{
    poly::{Core, Poly},
    sat::{FaceAxis, on_arc},
    types::{FeatureId3d, Manifold3d},
};
use crate::{
    Shape3d, local, perpendicular,
    precision::{Vector64, wide},
    unit_or, world,
};
use baryx_foundation::math::{DVec3, Transform3, Vec3, abs_f32, clamp_f64, max_f32, min_f32};

pub(crate) fn segment_point(a: Vec3, b: Vec3, p: Vec3) -> Vec3 {
    project(wide(p), wide(a), wide(b).sub(wide(a))).narrow()
}
fn project(x: DVec3, origin: DVec3, dir: DVec3) -> DVec3 {
    let d = dir.norm2();
    if d == 0.0 {
        origin
    } else {
        origin.add(dir.scale(clamp_f64(x.sub(origin).dot(dir) / d, 0.0, 1.0)))
    }
}
pub(super) fn closest_segments(a: [Vec3; 2], b: [Vec3; 2]) -> (Vec3, Vec3) {
    let [p, q] = a.map(wide);
    let [r, s] = b.map(wide);
    let u = q.sub(p);
    let v = s.sub(r);
    let n = u.cross(v);
    let det = n.norm2();
    // Tiny crossing angles can still produce a well-defined interior minimum.
    if det > 0.0 {
        let delta = r.sub(p);
        let x = delta.cross(v).dot(n) / det;
        let y = delta.cross(u).dot(n) / det;
        if (0.0..=1.0).contains(&x) && (0.0..=1.0).contains(&y) {
            return (p.add(u.scale(x)).narrow(), r.add(v.scale(y)).narrow());
        }
    }
    let mut best = (p, project(p, r, v));
    for (x, y) in [
        (q, project(q, r, v)),
        (project(r, p, u), r),
        (project(s, p, u), s),
    ] {
        if x.sub(y).norm2() < best.0.sub(best.1).norm2() {
            best = (x, y);
        }
    }
    (best.0.narrow(), best.1.narrow())
}
#[derive(Clone, Copy)]
pub(super) struct Sweep {
    line: [Vec3; 2],
    r: f32,
    tf: Transform3,
}
impl Sweep {
    pub(super) fn new(s: &Shape3d, tf: Transform3) -> Option<Self> {
        Self::new_with_extra(s, tf, 0.0)
    }
    pub(super) fn new_with_extra(s: &Shape3d, tf: Transform3, extra: f32) -> Option<Self> {
        let (line, r) = match s {
            Shape3d::Sphere(x) => ([x.center; 2], x.radius + extra),
            Shape3d::Capsule(x) => ([x.a, x.b], x.radius + extra),
            _ => return None,
        };
        Some(Self {
            line: line.map(|v| world(tf, v)),
            r,
            tf,
        })
    }
}
pub(super) fn sweeps(a: Sweep, b: Sweep, limit: f32) -> Manifold3d {
    let (x, y) = closest_segments(a.line, b.line);
    let [p, q] = a.line;
    let [r, s] = b.line;
    let u = q - p;
    let v = s - r;
    let n = unit_or(
        y - x,
        unit_or(
            u.cross(v),
            perpendicular(if u != Vec3::ZERO { u } else { v }),
        ),
    );
    let mut m = Manifold3d::with_normal(n);
    if u.length_squared() > 0.0
        && v.length_squared() > 0.0
        && u.cross(v).length_squared() <= 1.0e-8 * u.length_squared() * v.length_squared()
    {
        let axis = u.normalize_or_zero();
        let t = axis.dot(r - p);
        let w = axis.dot(s - p);
        let lo = max_f32(0.0, min_f32(t, w));
        let hi = min_f32(u.length(), max_f32(t, w));
        // Bound the transverse drift over the actual shared interval.
        let drift = (hi - lo) * axis.cross(v).length();
        if hi > lo + 1.0e-6 && drift <= 0.01 * (a.r + b.r) * abs_f32(axis.dot(v)) {
            for (i, h) in [lo, hi].into_iter().enumerate() {
                let z = p + axis * h;
                m.add(
                    a.tf,
                    b.tf,
                    z + n * a.r,
                    segment_point(r, s, z) - n * b.r,
                    FeatureId3d::new(1, i as u8, 0, false),
                    limit,
                )
            }
            return m;
        }
    }
    m.add(
        a.tf,
        b.tf,
        x + n * a.r,
        y - n * b.r,
        FeatureId3d::new(1, 0, 0, false),
        limit,
    );
    m
}

pub(super) fn clip_line(a: Poly<'_>, face: FaceAxis, [p, q]: [Vec3; 2]) -> Option<[Vec3; 2]> {
    let mut lo = 0.0_f64;
    let mut hi = 1.0_f64;
    let f = face.index;
    let count = a.sides(f);
    let pw = wide(p);
    let qw = wide(q);
    let nw = wide(face.n);
    for i in 0..count {
        let v = wide(a.vertex(f, i));
        let v_next = wide(a.vertex(f, (i + 1) % count));
        let side = v_next.sub(v).cross(nw);
        let x = side.dot(pw.sub(v));
        let y = side.dot(qw.sub(v));
        if x > 0.0 && y > 0.0 {
            return None;
        }
        if x > 0.0 {
            lo = baryx_foundation::math::max_f64(lo, x / (x - y));
        } else if y > 0.0 {
            hi = baryx_foundation::math::min_f64(hi, x / (x - y));
        }
        if lo > hi {
            return None;
        }
    }
    let d = qw.sub(pw);
    Some([pw.add(d.scale(lo)).narrow(), pw.add(d.scale(hi)).narrow()])
}
fn box_sphere(a: Poly<'_>, h: Vec3, b: Sweep, limit: f32) -> Manifold3d {
    let p = local(a.tf, b.line[0]);
    let mut x = p.max(-h).min(h);
    let d = p - x;
    let n = if d == Vec3::ZERO {
        // Inside the box, push toward the nearest face. Ties use X, Y, Z order.
        let gap = h - p.abs();
        let (axis, depth) = if gap.x <= gap.y && gap.x <= gap.z {
            (Vec3::X, gap.x)
        } else if gap.y <= gap.z {
            (Vec3::Y, gap.y)
        } else {
            (Vec3::Z, gap.z)
        };
        let n = if p.dot(axis) < 0.0 { -axis } else { axis };
        x += n * depth;
        n
    } else {
        unit_or(d, Vec3::X)
    };
    let n = a.tf.q.rotate(n);
    let mut m = Manifold3d::with_normal(n);
    let code = |v: f32, e: f32| {
        if v <= -e {
            1
        } else if v >= e {
            2
        } else {
            0
        }
    };
    let feature = code(x.x, h.x) + 3 * code(x.y, h.y) + 9 * code(x.z, h.z);
    m.add(
        a.tf,
        b.tf,
        world(a.tf, x),
        b.line[0] - n * b.r,
        FeatureId3d::new(6, feature, 0, false),
        limit,
    );
    m
}
pub(super) fn poly_sweep(a: Poly<'_>, b: Sweep, limit: f32) -> Manifold3d {
    let [p, q] = b.line;
    if let Core::Box(bx) = a.core
        && p == q
    {
        return box_sphere(a, bx.half_extents, b, limit);
    }
    let u = q - p;
    let max_gap = limit + a.margin() + b.r;
    let mut face = FaceAxis {
        gap: f32::NEG_INFINITY,
        n: Vec3::ZERO,
        index: 0,
    };
    for i in 0..a.face_count() {
        let n = a.normal(i);
        let v = a.vertex(i, 0);
        let gap = min_f32((p - v).dot(n), (q - v).dot(n));
        if gap > max_gap {
            return Manifold3d::default();
        }
        if gap > face.gap {
            face = FaceAxis { gap, n, index: i }
        }
    }
    let mut best_gap = face.gap;
    let mut edge_axis = None;
    if u != Vec3::ZERO {
        for edge in a.edges() {
            let [x, y] = edge.normals;
            let s = x.dot(u);
            let t = y.dot(u);
            if s * t >= 0.0 {
                continue;
            }
            // Intersect the hull's Gauss arc with the segment's great circle.
            let n = if x == -y {
                let axis = wide(edge.line[1])
                    .sub(wide(edge.line[0]))
                    .cross(wide(u))
                    .unit();
                if on_arc(edge, axis) { axis } else { -axis }
            } else {
                (x + (y - x) * (s / (s - t))).normalize_or_zero()
            };
            if n == Vec3::ZERO {
                continue;
            }
            let gap = wide(p).sub(wide(edge.line[0])).dot(wide(n)) as f32;
            if gap > max_gap {
                return Manifold3d::default();
            }
            if gap > best_gap + 1.0e-6 {
                best_gap = gap;
                edge_axis = Some((edge, n))
            }
        }
    }
    let clipped = clip_line(a, face, b.line);
    if edge_axis.is_none()
        && let Some(points) = clipped
    {
        let n = face.n;
        let mut m = Manifold3d::with_normal(n);
        let v = a.vertex(face.index, 0);
        for (j, z) in points.into_iter().enumerate() {
            let gap = wide(n).dot(wide(z).sub(wide(v))) as f32;
            m.add(
                a.tf,
                b.tf,
                z + n * (a.margin() - gap),
                z - n * b.r,
                FeatureId3d::new(4, face.index as u8, j as u8, false),
                limit,
            )
        }
        if m.point_count > 0 && (p == q || best_gap <= 0.0 || abs_f32(n.dot(u)) < 1.0e-6) {
            return m;
        }
        if m.point_count > 0
            && ((points[0] == p && n.dot(u) > 0.0) || (points[1] == q && n.dot(u) < 0.0))
        {
            return m;
        }
    }
    if best_gap <= 0.0
        && let Some((edge, n)) = edge_axis
    {
        let (x, y) = closest_segments(edge.line, b.line);
        let mut m = Manifold3d::with_normal(n);
        m.add(
            a.tf,
            b.tf,
            x + n * a.margin(),
            y - n * b.r,
            FeatureId3d::new(5, edge.id as u8, 0, false),
            limit,
        );
        return m;
    }
    // Outside a face Voronoi region, the true closest feature can be a vertex.
    let mut dist = f32::INFINITY;
    let mut closest = None;
    for edge in a.edges() {
        let (x, y) = closest_segments(edge.line, b.line);
        let d = (x - y).length_squared();
        if d < dist {
            dist = d;
            closest = Some((x, y, edge.id))
        }
    }
    let mut m = Manifold3d::default();
    if let Some((x, y, i)) = closest {
        let n = unit_or(y - x, face.n);
        m.normal = n;
        m.add(
            a.tf,
            b.tf,
            x + n * a.margin(),
            y - n * b.r,
            FeatureId3d::new(5, i as u8, 0, false),
            limit,
        )
    }
    m
}
