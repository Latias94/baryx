use super::{
    poly::{Core, Poly},
    sat::{FaceAxis, on_arc},
    types::{FeatureId3d, Manifold3d},
};
use crate::{
    Shape3d, local, perpendicular,
    precision::{narrow, unit, wide},
    unit_or, world,
};
use baryx_foundation::math::{Transform3, Vec3, abs_f32, max_f32, min_f32};

pub(crate) fn segment_point(a: Vec3, b: Vec3, p: Vec3) -> Vec3 {
    narrow(crate::precision::closest_segment(wide(a), wide(b), wide(p)))
}
pub(super) fn closest_segments(a: [Vec3; 2], b: [Vec3; 2]) -> (Vec3, Vec3) {
    let d = crate::segment_distance_3d(a[0], a[1], b[0], b[1]);
    (d.point_a, d.point_b)
}
#[derive(Clone, Copy)]
pub(super) struct Sweep {
    pub(super) line: [Vec3; 2],
    pub(super) r: f32,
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
    let [p, q] = a.line;
    let [r, s] = b.line;
    let u = q - p;
    let v = s - r;
    let max_dist = limit + a.r + b.r;
    let bound = max_dist + 4.0 * f32::EPSILON * max_dist;
    let bound_sq = bound * bound;
    if u == Vec3::ZERO && v == Vec3::ZERO {
        // Direct Sphere-Sphere: point-point distance, zero segment_distance_3d.
        let delta = r - p;
        let d2 = delta.length_squared();
        if d2 > bound_sq {
            return Manifold3d::default();
        }
        let n = unit_or(delta, Vec3::X);
        let mut m = Manifold3d::with_normal(n);
        m.add(
            a.tf,
            b.tf,
            p + n * a.r,
            r - n * b.r,
            FeatureId3d::new(1, 0, 0, false),
            limit,
        );
        return m;
    }
    if u == Vec3::ZERO || v == Vec3::ZERO {
        // Direct Sphere-Capsule: point-segment closest point + squared-distance early-out.
        let (x, y) = if u == Vec3::ZERO {
            (p, segment_point(r, s, p))
        } else {
            (segment_point(p, q, r), r)
        };
        let delta = y - x;
        let d2 = delta.length_squared();
        if d2 > bound_sq {
            return Manifold3d::default();
        }
        let n = unit_or(delta, perpendicular(if u != Vec3::ZERO { u } else { v }));
        let mut m = Manifold3d::with_normal(n);
        m.add(
            a.tf,
            b.tf,
            x + n * a.r,
            y - n * b.r,
            FeatureId3d::new(1, 0, 0, false),
            limit,
        );
        return m;
    }
    let (x, y) = closest_segments(a.line, b.line);
    if (y - x).length_squared() > bound_sq {
        return Manifold3d::default();
    }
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

pub(super) fn clip_line_local(a: Poly<'_>, face: FaceAxis, [p, q]: [Vec3; 2]) -> Option<[Vec3; 2]> {
    super::clip::clip_segment(
        [p, q],
        a.sides(face.index),
        |i| a.local_vertex(face.index, i),
        face.n,
    )
    .map(|s| s.map(|(v, _)| v))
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
        world(a.tf, x) + n * a.margin(),
        b.line[0] - n * b.r,
        FeatureId3d::new(6, feature, 0, false),
        limit,
    );
    m
}
#[derive(Clone, Copy)]
pub(super) struct LocalSweep {
    pub(super) sweep: Sweep,
    pub(super) line: [Vec3; 2],
    axis: Vec3,
    pub(super) rot_err: f32,
}
impl Sweep {
    pub(super) fn in_frame(self, tf: Transform3, margin: f32) -> LocalSweep {
        let [pw, qw] = self.line;
        let p = local(tf, pw);
        let q = if pw == qw { p } else { local(tf, qw) };
        let rel_scale = (pw - tf.p).abs().max((qw - tf.p).abs()).length();
        let rot_err = 32.0 * f32::EPSILON * (1.0 + rel_scale + max_f32(margin, self.r));
        LocalSweep {
            sweep: self,
            line: [p, q],
            axis: q - p,
            rot_err,
        }
    }
}
pub(super) fn poly_sweep(a: Poly<'_>, b: Sweep, limit: f32) -> Manifold3d {
    if let Core::Box(bx) = a.core
        && b.line[0] == b.line[1]
    {
        return box_sphere(a, bx.half_extents, b, limit);
    }
    local_poly_sweep(a, b.in_frame(a.tf, a.margin()), limit)
}
pub(super) fn local_poly_sweep(a: Poly<'_>, prepared: LocalSweep, limit: f32) -> Manifold3d {
    let LocalSweep {
        sweep: b,
        line: [mut p, mut q],
        axis,
        rot_err,
    } = prepared;
    let [pw, qw] = b.line;
    let is_sphere = pw == qw;
    let max_gap = limit + a.margin() + b.r;
    // Inverse rotation and subtraction of a distant plane vertex have
    // independent error budgets. Preserve both endpoints through the dot.
    let mut precise = None;
    let mut face = FaceAxis {
        gap: f32::NEG_INFINITY,
        n: Vec3::ZERO,
        index: 0,
    };
    for i in 0..a.face_count() {
        let n = a.local_normal(i);
        let v = a.local_vertex(i, 0);
        let mut gap = if is_sphere {
            (p - v).dot(n)
        } else {
            min_f32((p - v).dot(n), (q - v).dot(n))
        };
        let scale = (p.abs().max(q.abs()) + v.abs()).dot(n.abs());
        let err = rot_err + 8. * f32::EPSILON * scale;
        if abs_f32(gap - max_gap) <= err {
            let [x, y] = *precise.get_or_insert_with(|| {
                [pw, qw].map(|point| {
                    crate::precision::rotate(a.tf.q.conjugate(), wide(point) - wide(a.tf.p))
                })
            });
            let plane = |point: baryx_foundation::math::DVec3| (point - wide(v)).dot(wide(n));
            gap = baryx_foundation::math::min_f64(plane(x), plane(y)) as f32;
        }
        if gap > max_gap {
            return Manifold3d::default();
        }
        if gap > face.gap {
            face = FaceAxis { gap, n, index: i }
        }
    }
    let u = if let Some(line) = precise {
        [p, q] = line.map(crate::precision::narrow);
        q - p
    } else {
        axis
    };
    let local_line = [p, q];
    let mut best_gap = face.gap;
    let mut edge_axis = None;
    if !is_sphere {
        for edge in a.local_edges() {
            let [x, y] = edge.normals;
            let s = x.dot(u);
            let t = y.dot(u);
            if s * t >= 0.0 {
                continue;
            }
            // Intersect the hull's Gauss arc with the segment's great circle.
            let n = if x == -y {
                let axis = unit((wide(edge.line[1]) - wide(edge.line[0])).cross(wide(u)));
                if on_arc(edge, axis) { axis } else { -axis }
            } else {
                (x + (y - x) * (s / (s - t))).normalize_or_zero()
            };
            if n == Vec3::ZERO {
                continue;
            }
            let gap = (wide(p) - wide(edge.line[0])).dot(wide(n)) as f32;
            if gap > max_gap {
                return Manifold3d::default();
            }
            if gap > best_gap + 1.0e-6 {
                best_gap = gap;
                edge_axis = Some((edge, n))
            }
        }
    }
    let clipped = clip_line_local(a, face, local_line);
    if edge_axis.is_none()
        && let Some(points) = clipped
    {
        let n_loc = face.n;
        let n = a.tf.q.rotate(n_loc).flush_subnormal();
        let mut m = Manifold3d::with_normal(n);
        let v = a.local_vertex(face.index, 0);
        for (j, z) in points.into_iter().enumerate() {
            let gap = wide(n_loc).dot(wide(z) - wide(v)) as f32;
            let zw = if z == p {
                pw
            } else if z == q {
                qw
            } else {
                world(a.tf, z)
            };
            m.add(
                a.tf,
                b.tf,
                zw + n * (a.margin() - gap),
                zw - n * b.r,
                FeatureId3d::new(4, face.index as u8, j as u8, false),
                limit,
            )
        }
        if m.point_count > 0 && (is_sphere || best_gap <= 0.0 || abs_f32(n_loc.dot(u)) < 1.0e-6) {
            return m;
        }
        if m.point_count > 0
            && ((points[0] == p && n_loc.dot(u) > 0.0) || (points[1] == q && n_loc.dot(u) < 0.0))
        {
            return m;
        }
    }
    if best_gap <= 0.0
        && let Some((edge, n_loc)) = edge_axis
    {
        let (x, y) = closest_segments(edge.line, local_line);
        let yw = if y == p {
            pw
        } else if y == q {
            qw
        } else {
            world(a.tf, y)
        };
        let n = a.tf.q.rotate(n_loc).flush_subnormal();
        let mut m = Manifold3d::with_normal(n);
        m.add(
            a.tf,
            b.tf,
            world(a.tf, x) + n * a.margin(),
            yw - n * b.r,
            FeatureId3d::new(5, edge.id as u8, 0, false),
            limit,
        );
        return m;
    }
    // Outside a face Voronoi region, the true closest feature can be a vertex.
    let bound = max_gap + 4.0 * f32::EPSILON * max_gap;
    let mut dist = if best_gap > 0.0 {
        bound * bound
    } else {
        f32::INFINITY
    };
    let seg_lo = p.min(q);
    let seg_hi = p.max(q);
    let mut closest = None;
    for edge in a.local_edges() {
        if best_gap > 0.0 {
            let [n0, n1] = edge.normals;
            let e0 = edge.line[0];
            let front = if is_sphere {
                let d = p - e0;
                d.dot(n0) > -1.0e-6 || d.dot(n1) > -1.0e-6
            } else {
                max_f32((p - e0).dot(n0), (q - e0).dot(n0)) > -1.0e-6
                    || max_f32((p - e0).dot(n1), (q - e0).dot(n1)) > -1.0e-6
            };
            if !front {
                continue;
            }
        }
        let e_lo = edge.line[0].min(edge.line[1]);
        let e_hi = edge.line[0].max(edge.line[1]);
        let aabb_d2 = (e_lo - seg_hi)
            .max(seg_lo - e_hi)
            .max(Vec3::ZERO)
            .length_squared();
        if aabb_d2 > dist || (aabb_d2 == dist && closest.is_some()) {
            continue;
        }
        let (x, y) = if is_sphere {
            (segment_point(edge.line[0], edge.line[1], p), p)
        } else {
            closest_segments(edge.line, local_line)
        };
        let d = (x - y).length_squared();
        if d < dist || (d == dist && closest.is_none()) {
            dist = d;
            closest = Some((x, y, edge.id))
        }
    }
    let mut m = Manifold3d::default();
    if let Some((x, y, i)) = closest {
        let n_loc = unit_or(y - x, face.n);
        let n = a.tf.q.rotate(n_loc).flush_subnormal();
        let yw = if y == p {
            pw
        } else if y == q {
            qw
        } else {
            world(a.tf, y)
        };
        m.normal = n;
        m.add(
            a.tf,
            b.tf,
            world(a.tf, x) + n * a.margin(),
            yw - n * b.r,
            FeatureId3d::new(5, i as u8, 0, false),
            limit,
        )
    }
    m
}

impl crate::trimesh::qbvh::PacketFilter<'_> {
    // With a strictly positive face gap the edge search is distance-bounded.
    // A disjoint AABB rules out every edge, but the projected face clip still
    // needs a certificate, even on needles and one-sided recovery surfaces.
    pub(crate) fn outside_clip(line: [Vec3; 2], vertices: [Vec3; 3], normal: Vec3) -> bool {
        super::clip::clip_segment(line, 3, |i| vertices[i], normal).is_none()
    }
}
