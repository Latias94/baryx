use super::{
    capsule::clip_line,
    poly::Poly,
    sat::FaceAxis,
    types::{CYLINDER_TILT_ALIGN_TAN_SQ, FeatureId3d, Manifold3d},
};
use crate::{
    Cylinder3d, perpendicular,
    precision::{Vector64, wide},
    unit_or, world,
};
use baryx_foundation::math::{Transform3, Vec3, abs_f32};

#[derive(Default, Clone, Copy)]
struct RimPoint {
    q: Vec3,
    tag: u8,
    gap: f32,
}
fn reduce_quad_points(pts: &mut [RimPoint], n: Vec3) -> usize {
    let count = pts.len();
    if count <= 4 {
        return count;
    }
    let mut deepest = 0usize;
    let mut min_gap = f32::MAX;
    for (i, &p) in pts.iter().enumerate() {
        let gap = p.gap;
        if gap < min_gap {
            min_gap = gap;
            deepest = i;
        }
    }
    pts.rotate_left(deepest);
    let mut best = -1.0_f32;
    let mut quad = [RimPoint::default(); 4];
    for k in 2..count - 1 {
        let side = n.cross(pts[k].q - pts[0].q);
        let farthest = |arc: &[RimPoint]| {
            let mut pick = arc[0];
            let mut height = -1.0_f32;
            for &c in arc {
                let h = abs_f32(side.dot(c.q - pts[0].q));
                if h > height {
                    height = h;
                    pick = c;
                }
            }
            (pick, height)
        };
        let (x, hx) = farthest(&pts[1..k]);
        let (y, hy) = farthest(&pts[k + 1..]);
        if hx + hy > best {
            best = hx + hy;
            quad = [pts[0], x, pts[k], y];
        }
    }
    pts[..4].copy_from_slice(&quad);
    4
}

// Disjoint domains for barrel, top/bottom cap and the two sampling frames.
pub(super) fn cap_id(dir: Vec3, aligned: bool, sample: usize) -> usize {
    16 + 32 * usize::from(dir.y >= 0.) + 16 * usize::from(aligned) + sample
}
const SQRT_HALF: f32 = core::f32::consts::FRAC_1_SQRT_2;
pub(super) const OCT: [(f32, f32); 8] = [
    (1.0, 0.0),
    (SQRT_HALF, SQRT_HALF),
    (0.0, 1.0),
    (-SQRT_HALF, SQRT_HALF),
    (-1.0, 0.0),
    (-SQRT_HALF, -SQRT_HALF),
    (0.0, -1.0),
    (SQRT_HALF, -SQRT_HALF),
];
struct CapClip {
    tf: Transform3,
    origin: Vec3,
    normal: Vec3,
    margin: f32,
    feature: u8,
    tangent: Vec3,
}

fn cylinder_cap_clip(
    face: CapClip,
    vertices: impl Iterator<Item = (Vec3, Vec3)>,
    cyl: Cylinder3d,
    tb: Transform3,
    base: Manifold3d,
    limit: f32,
) -> Manifold3d {
    let n = base.normal;
    let denom = face.normal.dot(n);
    if denom < 0.5 {
        return base;
    }
    let axis = tb.q.rotate(Vec3::Y);
    let sign = if axis.dot(n) > 0. { -1. } else { 1. };
    let center = tb.p + axis * (sign * cyl.half_height);
    // Equivalent to -n - axis * dot(-n, axis) for a unit axis. Avoid
    // magnifying axial roundoff when normalizing a very small tilt.
    let tilt = axis.cross((-n).cross(axis));
    let mut buffers = [[RimPoint::default(); 33]; 2];
    let mut src = 0;
    let mut count = 8;
    // Include the support direction on tilted caps (> 5 deg). For a flat cap
    // use the reference edge so spin alone never reindexes the rim.
    let tangent = face.tangent - axis * face.tangent.dot(axis);
    let align_y = axis.dot(n);
    let aligned = tilt.length_squared() > CYLINDER_TILT_ALIGN_TAN_SQ * align_y * align_y;
    let u = if aligned {
        tilt.normalize_or_zero()
    } else if tangent.length_squared() > 1e-12 {
        tangent.normalize_or_zero()
    } else {
        perpendicular(axis)
    };
    let v = axis.cross(u);
    for (k, &(cx, sy)) in OCT.iter().enumerate() {
        buffers[0][k] = RimPoint {
            q: center + (u * cx + v * sy) * cyl.radius,
            tag: k as u8,
            gap: 0.,
        };
    }
    for (i, (p, edge)) in vertices.enumerate() {
        if count == 0 {
            break;
        }
        // Extrude the reference polygon along the projection direction.
        let side = edge.cross(n).normalize_or_zero();
        let mut prev = buffers[src][count - 1];
        let mut x = side.dot(prev.q - p);
        let mut len = 0;
        for j in 0..count {
            let cur = buffers[src][j];
            let y = side.dot(cur.q - p);
            if ((x < 0. && y > 0.) || (x > 0. && y < 0.)) && len < 32 {
                buffers[1 - src][len] = RimPoint {
                    q: prev.q + (cur.q - prev.q) * (x / (x - y)),
                    tag: (8 + 2 * i + usize::from(y > 0.)) as u8,
                    gap: 0.,
                };
                len += 1;
            }
            if y <= 0. && len < 32 {
                buffers[1 - src][len] = cur;
                len += 1;
            }
            prev = cur;
            x = y;
        }
        src = 1 - src;
        count = len;
    }
    let pts = &mut buffers[src];
    let mut valid = 0;
    for i in 0..count {
        let mut point = pts[i];
        point.gap = (face.normal.dot(point.q - face.origin) - face.margin) / denom;
        if point.gap <= limit {
            pts[valid] = point;
            valid += 1;
        }
    }
    // Keep the actual support witness if the inscribed polygon missed it.
    // Its original A anchor may be on a rounded edge, off the face plane.
    let witness = base
        .points()
        .iter()
        .min_by(|a, b| a.separation.total_cmp(&b.separation));
    if let Some(p) = witness
        && pts[..valid].iter().all(|r| r.gap > p.separation)
    {
        pts[valid] = RimPoint {
            q: world(tb, p.local_anchor_b),
            tag: u8::MAX,
            gap: p.separation,
        };
        valid += 1;
    }
    let kept = reduce_quad_points(&mut pts[..valid], n);
    let mut out = Manifold3d::with_normal(n);
    for &RimPoint { q, tag, gap } in &pts[..kept] {
        if tag == u8::MAX {
            if let Some(p) = witness {
                out.insert(*p);
            }
        } else {
            out.add(
                face.tf,
                tb,
                q - n * gap,
                q,
                FeatureId3d::new(if aligned { 12 } else { 8 }, face.feature, tag, false),
                limit,
            );
        }
    }
    if let Some(p) = witness
        && out.points().iter().all(|r| r.separation > p.separation)
    {
        out.insert(*p);
    }
    out
}

pub(super) fn enrich_poly_cylinder_face(
    a: Poly<'_>,
    ref_idx: usize,
    face_n: Vec3,
    base: Manifold3d,
    cyl: Cylinder3d,
    tb: Transform3,
    limit: f32,
) -> Manifold3d {
    let cyl_axis = tb.q.rotate(Vec3::Y);
    let n = base.normal;
    let denom = face_n.dot(n);
    if denom < 0.5 {
        return base;
    }
    let align = abs_f32(cyl_axis.dot(n));
    if align > 0.99 {
        let sides = a.sides(ref_idx);
        let edges = (0..sides).map(|i| {
            let p = a.vertex(ref_idx, i);
            (p, a.vertex(ref_idx, (i + 1) % sides) - p)
        });
        let face = CapClip {
            tf: a.tf,
            origin: a.vertex(ref_idx, 0),
            normal: face_n,
            margin: a.margin(),
            feature: ref_idx as u8,
            tangent: a.vertex(ref_idx, 1) - a.vertex(ref_idx, 0),
        };
        return cylinder_cap_clip(face, edges, cyl, tb, base, limit);
    }
    if align < 0.087 {
        let rad = (-n - cyl_axis * (-n).dot(cyl_axis)).normalize_or_zero();
        if rad != Vec3::ZERO {
            let p0 = tb.p + rad * cyl.radius - cyl_axis * cyl.half_height;
            let p1 = tb.p + rad * cyl.radius + cyl_axis * cyl.half_height;
            if let Some(seg) = clip_line(
                a,
                FaceAxis {
                    index: ref_idx,
                    n,
                    gap: 0.0,
                },
                [p0, p1],
            ) {
                let face_origin = a.vertex(ref_idx, 0);
                let margin = a.margin();
                let mut out = Manifold3d::with_normal(n);
                for (j, q) in seg.into_iter().enumerate() {
                    let dist = ((wide(face_n).dot(wide(q).sub(wide(face_origin)))
                        - f64::from(margin))
                        / f64::from(denom)) as f32;
                    if dist <= limit {
                        let point_a = q - n * dist;
                        out.add(
                            a.tf,
                            tb,
                            point_a,
                            q,
                            FeatureId3d::new(8, ref_idx as u8, (16 + j) as u8, false),
                            limit,
                        );
                    }
                }
                return out;
            }
        }
    }
    Manifold3d::default()
}

pub(super) fn enrich_poly_cylinder(
    a: Poly<'_>,
    cyl: Cylinder3d,
    tb: Transform3,
    base: Manifold3d,
    limit: f32,
) -> Manifold3d {
    if base.point_count == 0 {
        return base;
    }
    let n = base.normal;
    let mut ref_idx = 0usize;
    let mut best_dot = f32::NEG_INFINITY;
    for i in 0..a.face_count() {
        let d = a.normal(i).dot(n);
        if d > best_dot {
            best_dot = d;
            ref_idx = i;
        }
    }
    if best_dot < 0.99 {
        return base;
    }
    let mut patch = enrich_poly_cylinder_face(a, ref_idx, a.normal(ref_idx), base, cyl, tb, limit);
    if patch.point_count == 0 {
        return base;
    }
    for p in base.points() {
        if patch.points().iter().all(|q| q.separation > p.separation) {
            patch.insert(*p);
        }
    }
    patch
}

pub(super) fn enrich_cylinder_pair(
    ca: Cylinder3d,
    ta: Transform3,
    cb: Cylinder3d,
    tb: Transform3,
    base: Manifold3d,
    limit: f32,
) -> Manifold3d {
    if base.point_count == 0 {
        return base;
    }
    let n = base.normal;
    let axis_a = ta.q.rotate(Vec3::Y);
    let axis_b = tb.q.rotate(Vec3::Y);
    let align_a = axis_a.dot(n);
    let align_b = axis_b.dot(n);
    if abs_f32(align_a) <= 0.99 || abs_f32(align_b) <= 0.99 {
        return base;
    }
    let cap_a = ta.p
        + axis_a
            * (if align_a > 0.0 {
                ca.half_height
            } else {
                -ca.half_height
            });
    let cap_a_n = if align_a > 0. { axis_a } else { -axis_a };
    // Anchor u to body A's local X axis so world orientation never causes discontinuous reindexing.
    let local_x = ta.q.rotate(Vec3::X);
    let u = unit_or(
        local_x - cap_a_n * local_x.dot(cap_a_n),
        perpendicular(cap_a_n),
    );
    let v = cap_a_n.cross(u);
    let vertex = |i: usize| {
        let (x, y) = OCT[i];
        cap_a + (u * x + v * y) * ca.radius
    };
    let edges = (0..8).map(|i| (vertex(i), vertex((i + 1) % 8) - vertex(i)));
    let face = CapClip {
        tf: ta,
        origin: cap_a,
        normal: cap_a_n,
        margin: 0.,
        feature: 250,
        tangent: u,
    };
    cylinder_cap_clip(face, edges, cb, tb, base, limit)
}
