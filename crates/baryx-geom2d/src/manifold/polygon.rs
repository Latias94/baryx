//! Convex polygon SAT, Sutherland-Hodgman clipping, and polygon-vs-primitive manifolds.

use baryx_foundation::math::{Rot2, Transform2, Vec2, clamp_f32, max_f32, min_f32, sqrt_f32};

use crate::shape::{Capsule2d, Circle2d, ConvexPolygon2d, Segment2d};

use super::primitives::{closest_points_segments_2d, closest_points_segments_2d_params};
use super::{FeatureId, Manifold2d, local_to_world, make_point, world_to_local};

pub(super) fn collide_polygon_circle(
    poly: &ConvexPolygon2d,
    tf_a: Transform2,
    circle: Circle2d,
    tf_b: Transform2,
    speculative: f32,
) -> Manifold2d {
    let c_world = local_to_world(tf_b, circle.center);
    let c_local = world_to_local(tf_a, c_world);
    let radius = poly.radius + circle.radius;
    let max_sep = radius + speculative;

    let verts = poly.vertices();
    let norms = poly.normals();
    let mut best_face = 0usize;
    let mut best_sep = f32::NEG_INFINITY;
    for i in 0..verts.len() {
        let s = norms[i].dot(c_local - verts[i]);
        if s > max_sep {
            return Manifold2d::default();
        }
        if s > best_sep {
            best_sep = s;
            best_face = i;
        }
    }

    let v1 = verts[best_face];
    let v2 = verts[(best_face + 1) % verts.len()];

    if best_sep < 1.0e-7 {
        // Circle center is strictly inside the polygon: push out along shallowest face normal.
        let normal_w = tf_a.q.rotate(norms[best_face]);
        let pa = local_to_world(tf_a, c_local - norms[best_face] * (best_sep - poly.radius));
        let pb = c_world - normal_w * circle.radius;
        let mut m = Manifold2d {
            normal: normal_w,
            point_count: 1,
            ..Manifold2d::default()
        };
        m.points[0] = make_point(
            tf_a,
            tf_b,
            pa,
            pb,
            best_sep - radius,
            FeatureId::new(best_face as u8, 0, false),
        );
        return m;
    }

    // Outside the best face: classify against edge Voronoi region [v1, v2].
    let edge = v2 - v1;
    let u1 = (c_local - v1).dot(edge);
    let u2 = (v2 - c_local).dot(edge);

    let (closest_local, feature_id) = if u1 <= 0.0 {
        (v1, FeatureId::new(best_face as u8, 1, false))
    } else if u2 <= 0.0 {
        (
            v2,
            FeatureId::new(((best_face + 1) % verts.len()) as u8, 1, false),
        )
    } else {
        let t = clamp_f32(u1 / max_f32(edge.length_squared(), 1.0e-20), 0.0, 1.0);
        (v1 + edge * t, FeatureId::new(best_face as u8, 0, false))
    };

    let diff_local = c_local - closest_local;
    let dist_sq = diff_local.length_squared();
    if dist_sq > max_sep * max_sep {
        return Manifold2d::default();
    }
    let dist = sqrt_f32(dist_sq);
    let normal_local = if dist > 1.0e-7 {
        diff_local * (1.0 / dist)
    } else {
        norms[best_face]
    };
    let normal_w = tf_a.q.rotate(normal_local);
    let pa = local_to_world(tf_a, closest_local + normal_local * poly.radius);
    let pb = c_world - normal_w * circle.radius;
    let mut m = Manifold2d {
        normal: normal_w,
        point_count: 1,
        ..Manifold2d::default()
    };
    m.points[0] = make_point(tf_a, tf_b, pa, pb, dist - radius, feature_id);
    m
}

/// Translation-free so a fixture can appear on either side of any rebased pair.
#[doc(hidden)]
#[derive(Clone, Debug)]
pub struct PreparedPolygon2d {
    poly: ConvexPolygon2d,
    q: Rot2,
    vertices: [Vec2; crate::MAX_POLYGON_VERTICES_2D],
    normals: [Vec2; crate::MAX_POLYGON_VERTICES_2D],
}
impl PreparedPolygon2d {
    fn new(poly: &ConvexPolygon2d, q: Rot2) -> Self {
        let mut result = Self {
            poly: *poly,
            q,
            vertices: [Vec2::ZERO; crate::MAX_POLYGON_VERTICES_2D],
            normals: [Vec2::ZERO; crate::MAX_POLYGON_VERTICES_2D],
        };
        for (i, (&v, &n)) in poly.vertices().iter().zip(poly.normals()).enumerate() {
            result.vertices[i] = q.rotate(v);
            result.normals[i] = q.rotate(n);
        }
        result
    }
    fn place(&self, p: Vec2) -> Placed<'_> {
        Placed {
            poly: &self.poly,
            tf: Transform2 { p, q: self.q },
            rotated: self,
        }
    }
}
/// Prepare the rotated core of a validated fixture for this narrowphase pass.
#[doc(hidden)]
pub fn prepare_polygon_2d(shape: &crate::ValidatedShape2d, q: Rot2) -> Option<PreparedPolygon2d> {
    if !crate::valid_tf(Transform2 { p: Vec2::ZERO, q }) {
        return None;
    }
    match shape.primitive() {
        crate::Shape2d::Box(b) => Some(PreparedPolygon2d::new(&b.to_polygon(), q)),
        crate::Shape2d::Polygon(p) => Some(PreparedPolygon2d::new(p, q)),
        _ => None,
    }
}

/// Both rotations and cores are bound at preparation.
#[doc(hidden)]
pub fn collide_prepared_shapes_2d(
    a: &PreparedPolygon2d,
    pa: Vec2,
    b: &PreparedPolygon2d,
    pb: Vec2,
    margin: f32,
) -> Manifold2d {
    let (x, y) = if pa == Vec2::ZERO {
        (pa, pb)
    } else {
        (Vec2::ZERO, pb - pa)
    };
    if !pa.is_finite() || !y.is_finite() || !margin.is_finite() || margin < 0. {
        return Manifold2d::default();
    }
    let mut m = collide_placed(a.place(x), b.place(y), margin);
    for pt in m.points_mut() {
        pt.point = (pt.point + pa).flush_subnormal();
    }
    m
}

struct Placed<'a> {
    poly: &'a ConvexPolygon2d,
    tf: Transform2,
    rotated: &'a PreparedPolygon2d,
}
impl Placed<'_> {
    #[inline]
    fn vertex(&self, i: usize) -> Vec2 {
        self.tf.p + self.rotated.vertices[i]
    }
}

fn find_max_separation_2d(a: &Placed<'_>, b: &Placed<'_>, limit: f32) -> (usize, f32) {
    let mut best_idx = 0;
    let mut best_sep = f32::NEG_INFINITY;
    for i in 0..a.poly.vertices().len() {
        let n = a.rotated.normals[i];
        // Project in B's local frame to preserve first-vertex ties and rounding.
        let axis = b.tf.q.inv_rotate(n);
        let mut min_proj = f32::INFINITY;
        let mut support = 0;
        for (j, &v) in b.poly.vertices().iter().enumerate() {
            let proj = v.dot(axis);
            if proj < min_proj {
                min_proj = proj;
                support = j;
            }
        }
        let sep = n.dot(b.vertex(support) - a.vertex(i));
        if sep > limit {
            return (i, sep);
        }
        if sep > best_sep {
            best_sep = sep;
            best_idx = i;
        }
    }
    (best_idx, best_sep)
}

#[derive(Copy, Clone)]
pub(super) struct ClipVertex2d {
    pub(super) v: Vec2,
    pub(super) id: u8,
}

pub(super) const SIDE_CLIP_TOL: f32 = 1.0e-5;

pub(super) fn clip_segment_to_line(
    input: [ClipVertex2d; 2],
    normal: Vec2,
    offset: f32,
) -> ([ClipVertex2d; 2], usize) {
    let mut out = input;
    let mut count = 0usize;
    let d0 = normal.dot(input[0].v) - offset;
    let d1 = normal.dot(input[1].v) - offset;

    if d0 <= SIDE_CLIP_TOL {
        out[count] = input[0];
        count += 1;
    }
    if d1 <= SIDE_CLIP_TOL {
        out[count] = input[1];
        count += 1;
    }
    if (d0 < 0.0 && d1 > SIDE_CLIP_TOL) || (d1 < 0.0 && d0 > SIDE_CLIP_TOL) {
        let t = d0 / (d0 - d1);
        let v = input[0].v + (input[1].v - input[0].v) * t;
        let id = if d0 > SIDE_CLIP_TOL {
            input[0].id
        } else {
            input[1].id
        };
        out[count] = ClipVertex2d { v, id };
        count += 1;
    }
    (out, count)
}

// Rounded intersections may still land exactly on the retained endpoint.
fn add_clipped(m: &mut Manifold2d, point: super::ManifoldPoint2d) {
    if m.point_count == 1 && m.points[0].point == point.point {
        let old = m.points[0];
        if point.separation < old.separation
            || (point.separation == old.separation && point.feature_id < old.feature_id)
        {
            m.points[0] = point;
        }
    } else {
        m.points[m.point_count as usize] = point;
        m.point_count += 1;
    }
}

pub(super) fn collide_polygons(
    poly_a: &ConvexPolygon2d,
    tf_a: Transform2,
    poly_b: &ConvexPolygon2d,
    tf_b: Transform2,
    speculative: f32,
) -> Manifold2d {
    collide_placed(
        PreparedPolygon2d::new(poly_a, tf_a.q).place(tf_a.p),
        PreparedPolygon2d::new(poly_b, tf_b.q).place(tf_b.p),
        speculative,
    )
}
fn collide_placed(a: Placed<'_>, b: Placed<'_>, speculative: f32) -> Manifold2d {
    let (poly_a, poly_b, tf_a, tf_b) = (a.poly, b.poly, a.tf, b.tf);
    let total_radius = poly_a.radius + poly_b.radius;
    let max_sep = total_radius + speculative;

    let (face_a, sep_a) = find_max_separation_2d(&a, &b, max_sep);
    if sep_a > max_sep {
        return Manifold2d::default();
    }
    let (face_b, sep_b) = find_max_separation_2d(&b, &a, max_sep);
    if sep_b > max_sep {
        return Manifold2d::default();
    }

    // Hysteresis bias prevents reference-face flicker on parallel box stacks (Box2D standard).
    let flip = sep_b > (0.98 * sep_a + 0.001);
    let (reference, incident, ref_face) = if flip {
        (&b, &a, face_b)
    } else {
        (&a, &b, face_a)
    };
    let (ref_poly, ref_tf, inc_poly, inc_tf) =
        (reference.poly, reference.tf, incident.poly, incident.tf);
    let ref_verts = ref_poly.vertices();
    let ref_n = reference.rotated.normals[ref_face];
    let v1 = reference.vertex(ref_face);
    let v2 = reference.vertex((ref_face + 1) % ref_verts.len());

    // Find most anti-parallel incident edge on `inc_poly`.
    let inc_norms = &incident.rotated.normals[..inc_poly.vertices().len()];
    let inc_verts = inc_poly.vertices();
    let mut inc_face = 0usize;
    let mut min_dot = f32::INFINITY;
    for (i, &n_loc) in inc_norms.iter().enumerate() {
        let d = ref_n.dot(n_loc);
        if d < min_dot {
            min_dot = d;
            inc_face = i;
        }
    }
    let i0 = inc_face;
    let i1 = (inc_face + 1) % inc_verts.len();
    let inc_seg = [
        ClipVertex2d {
            v: incident.vertex(i0),
            id: i0 as u8,
        },
        ClipVertex2d {
            v: incident.vertex(i1),
            id: i1 as u8,
        },
    ];

    // Clip incident edge against reference side planes FIRST (tangent points from v1 to v2).
    // Supports both 2-point face contacts and 1-point vertex-touching contacts, with `SIDE_CLIP_TOL`
    // keeping aligned 1-ULP-shifted boxes at 2 stable contact points (Box2D #868).
    let tangent = (v2 - v1).normalize_or_zero();
    let neg_side = -tangent.dot(v1);
    let pos_side = tangent.dot(v2);

    let (clip1, n1) = clip_segment_to_line(inc_seg, -tangent, neg_side);
    let (clip2, n2) = if n1 == 2 {
        clip_segment_to_line(clip1, tangent, pos_side)
    } else if n1 == 1 {
        if tangent.dot(clip1[0].v) - pos_side <= SIDE_CLIP_TOL {
            (clip1, 1)
        } else {
            (clip1, 0)
        }
    } else {
        (clip1, 0)
    };

    let ref_offset = ref_n.dot(v1);
    let mut m = Manifold2d {
        normal: ref_n,
        point_count: 0,
        ..Manifold2d::default()
    };
    for cv in &clip2[..n2] {
        let sep = ref_n.dot(cv.v) - ref_offset - total_radius;
        if sep <= speculative {
            let p_inc = cv.v - ref_n * inc_poly.radius;
            let p_ref = cv.v - ref_n * (sep + inc_poly.radius);
            let fid = FeatureId::new(ref_face as u8, cv.id, false);
            add_clipped(&mut m, make_point(ref_tf, inc_tf, p_ref, p_inc, sep, fid));
        }
    }

    // Box2D v3 speculative vertex-vertex normal override: run AFTER edge clipping so flush or
    // 1-ULP-shifted aligned boxes keep their 2-point face manifold, overriding ONLY when true
    // disjoint corner distance beats clipped face separation (or clipping produced 0 points).
    const SPECULATIVE_VV_SLOP: f32 = 0.0005;
    if max_f32(sep_a, sep_b) > SPECULATIVE_VV_SLOP {
        let (pa, pb, t1, t2) =
            closest_points_segments_2d_params(v1, v2, inc_seg[0].v, inc_seg[1].v);
        let dist_sq = (pb - pa).length_squared();
        if dist_sq > max_sep * max_sep {
            return Manifold2d::default();
        }
        let dist = sqrt_f32(dist_sq);
        let vv_sep = dist - total_radius;
        let mut min_clip_sep = f32::INFINITY;
        for pt in m.points() {
            min_clip_sep = min_f32(min_clip_sep, pt.separation);
        }
        if vv_sep + SPECULATIVE_VV_SLOP < min_clip_sep
            && (t1 == 0.0 || t1 == 1.0)
            && (t2 == 0.0 || t2 == 1.0)
        {
            let normal = if dist > 1.0e-7 {
                (pb - pa) * (1.0 / dist)
            } else {
                ref_n
            };
            let ref_vid = if t1 == 0.0 {
                ref_face as u8
            } else {
                ((ref_face + 1) % ref_verts.len()) as u8
            };
            let inc_vid = if t2 == 0.0 {
                inc_seg[0].id
            } else {
                inc_seg[1].id
            };
            let mut rm = Manifold2d {
                normal,
                point_count: 1,
                ..Manifold2d::default()
            };
            rm.points[0] = make_point(
                ref_tf,
                inc_tf,
                pa + normal * ref_poly.radius,
                pb - normal * inc_poly.radius,
                vv_sep,
                FeatureId::new(ref_vid, inc_vid, false),
            );
            return if flip { rm.flip() } else { rm };
        }
    }

    if m.point_count > 0 {
        return if flip { m.flip() } else { m };
    }

    // Side clipping can miss diagonally separated sharp corners as well.
    if total_radius > 0.0 || (speculative > 0.0 && max_f32(sep_a, sep_b) > 0.0) {
        let verts_a = poly_a.vertices();
        let verts_b = poly_b.vertices();
        let mut best_dist_sq = f32::INFINITY;
        let mut best_pa = Vec2::ZERO;
        let mut best_pb = Vec2::ZERO;
        let mut best_ea = 0u8;
        let mut best_eb = 0u8;
        for ia in 0..verts_a.len() {
            let ea0 = a.vertex(ia);
            let ea1 = a.vertex((ia + 1) % verts_a.len());
            for ib in 0..verts_b.len() {
                let eb0 = b.vertex(ib);
                let eb1 = b.vertex((ib + 1) % verts_b.len());
                let (pa, pb) = closest_points_segments_2d(ea0, ea1, eb0, eb1);
                let dsq = (pb - pa).length_squared();
                if dsq < best_dist_sq {
                    best_dist_sq = dsq;
                    best_pa = pa;
                    best_pb = pb;
                    best_ea = ia as u8;
                    best_eb = ib as u8;
                }
            }
        }
        if best_dist_sq <= max_sep * max_sep {
            let dist = sqrt_f32(best_dist_sq);
            let normal = if dist > 1.0e-7 {
                (best_pb - best_pa) * (1.0 / dist)
            } else if flip {
                -ref_n
            } else {
                ref_n
            };
            let mut rm = Manifold2d {
                normal,
                point_count: 1,
                ..Manifold2d::default()
            };
            rm.points[0] = make_point(
                tf_a,
                tf_b,
                best_pa + normal * poly_a.radius,
                best_pb - normal * poly_b.radius,
                dist - total_radius,
                FeatureId::new(best_ea, best_eb, false),
            );
            return rm;
        }
    }
    Manifold2d::default()
}

/// Collides a convex polygon against a capsule/segment via full 2D SAT (competing both polygon
/// faces and the segment axis normal) and clipping for up to 2 symmetric contact points.
pub(super) fn collide_polygon_capsule(
    poly: &ConvexPolygon2d,
    tf_a: Transform2,
    cap: Capsule2d,
    tf_b: Transform2,
    speculative: f32,
) -> Manifold2d {
    let w0 = local_to_world(tf_b, cap.a);
    let w1 = local_to_world(tf_b, cap.b);
    let l0 = world_to_local(tf_a, w0);
    let l1 = world_to_local(tf_a, w1);

    // A valid local segment can collapse when translated to large coordinates.
    let seg_e = l1 - l0;
    if (cap.b - cap.a).length_squared() <= 1.0e-10 || seg_e.length_squared() <= 1.0e-10 {
        return collide_polygon_circle(
            poly,
            tf_a,
            Circle2d {
                center: (cap.a + cap.b) * 0.5,
                radius: cap.radius,
            },
            tf_b,
            speculative,
        );
    }

    let sum_r = poly.radius + cap.radius;
    let max_sep = sum_r + speculative;
    let verts = poly.vertices();
    let norms = poly.normals();

    // 1. SAT across polygon A's outward face normals (pointing A -> B).
    let mut best_poly_face = 0usize;
    let mut best_poly_sep = f32::NEG_INFINITY;
    for i in 0..verts.len() {
        let s0 = norms[i].dot(l0 - verts[i]);
        let s1 = norms[i].dot(l1 - verts[i]);
        let s = min_f32(s0, s1);
        if s > max_sep {
            return Manifold2d::default();
        }
        if s > best_poly_sep {
            best_poly_sep = s;
            best_poly_face = i;
        }
    }

    // 2. SAT across segment B's two perpendicular normals (pointing B -> A).
    let seg_n_unit = Vec2::new(-seg_e.y, seg_e.x).normalize_or_zero();
    let mut best_seg_sep = f32::NEG_INFINITY;
    let mut best_seg_n_local = seg_n_unit;
    for sign in [1.0f32, -1.0f32] {
        let n = seg_n_unit * sign;
        let mut min_p = f32::INFINITY;
        for &v in verts {
            min_p = min_f32(min_p, n.dot(v - l0));
        }
        if min_p > max_sep {
            return Manifold2d::default();
        }
        if min_p > best_seg_sep {
            best_seg_sep = min_p;
            best_seg_n_local = n;
        }
    }

    // 3. Choose the winning reference axis with tiny hysteresis favoring flat polygon faces on ties.
    if best_seg_sep > best_poly_sep + 1.0e-4 {
        // Segment B is the reference surface (`ref_n_b` points B -> A, manifold normal A -> B is `-ref_n_b`).
        let ref_n_b = tf_a.q.rotate(best_seg_n_local);
        let normal_ab = -ref_n_b;

        // Pick most anti-parallel edge on polygon A.
        let mut inc_face = 0usize;
        let mut min_dot = f32::INFINITY;
        for (i, &n_loc) in norms.iter().enumerate() {
            let d = ref_n_b.dot(tf_a.q.rotate(n_loc));
            if d < min_dot {
                min_dot = d;
                inc_face = i;
            }
        }
        let i0 = inc_face;
        let i1 = (inc_face + 1) % verts.len();
        let inc_seg = [
            ClipVertex2d {
                v: local_to_world(tf_a, verts[i0]),
                id: i0 as u8,
            },
            ClipVertex2d {
                v: local_to_world(tf_a, verts[i1]),
                id: i1 as u8,
            },
        ];

        let tangent = (w1 - w0).normalize_or_zero();
        let (c1, n1) = clip_segment_to_line(inc_seg, -tangent, -tangent.dot(w0));
        let (c2, n2) = if n1 == 2 {
            clip_segment_to_line(c1, tangent, tangent.dot(w1))
        } else if n1 == 1 {
            if tangent.dot(c1[0].v) - tangent.dot(w1) <= 0.0 {
                (c1, 1)
            } else {
                (c1, 0)
            }
        } else {
            (c1, 0)
        };

        if n2 > 0 {
            let ref_offset = ref_n_b.dot(w0);
            let mut m = Manifold2d {
                normal: normal_ab,
                point_count: 0,
                ..Manifold2d::default()
            };
            for cv in &c2[..n2] {
                let sep = ref_n_b.dot(cv.v) - ref_offset - sum_r;
                if sep <= speculative {
                    let pa = cv.v + normal_ab * poly.radius;
                    let pb = cv.v - ref_n_b * (sep + poly.radius);
                    add_clipped(
                        &mut m,
                        make_point(tf_a, tf_b, pa, pb, sep, FeatureId::new(cv.id, 3, false)),
                    );
                }
            }
            if m.point_count > 0 {
                return m;
            }
        }
    } else {
        // Polygon A is the reference face: clip capsule segment against face side planes.
        let v1 = local_to_world(tf_a, verts[best_poly_face]);
        let v2 = local_to_world(tf_a, verts[(best_poly_face + 1) % verts.len()]);
        let ref_n = tf_a.q.rotate(norms[best_poly_face]);
        let tangent = (v2 - v1).normalize_or_zero();

        let seg_clip = [ClipVertex2d { v: w0, id: 0 }, ClipVertex2d { v: w1, id: 1 }];
        let (c1, n1) = clip_segment_to_line(seg_clip, -tangent, -tangent.dot(v1));
        let (c2, n2) = if n1 == 2 {
            clip_segment_to_line(c1, tangent, tangent.dot(v2))
        } else if n1 == 1 {
            if tangent.dot(c1[0].v) - tangent.dot(v2) <= 0.0 {
                (c1, 1)
            } else {
                (c1, 0)
            }
        } else {
            (c1, 0)
        };

        if n2 > 0 {
            let ref_offset = ref_n.dot(v1);
            let mut m = Manifold2d {
                normal: ref_n,
                point_count: 0,
                ..Manifold2d::default()
            };
            for cv in &c2[..n2] {
                let sep = ref_n.dot(cv.v) - ref_offset - sum_r;
                if sep <= speculative {
                    let pb = cv.v - ref_n * cap.radius;
                    let pa = cv.v - ref_n * (sep + cap.radius);
                    add_clipped(
                        &mut m,
                        make_point(
                            tf_a,
                            tf_b,
                            pa,
                            pb,
                            sep,
                            FeatureId::new(best_poly_face as u8, cv.id, false),
                        ),
                    );
                }
            }
            if m.point_count > 0 {
                return m;
            }
        }
    }

    // 4. Deep containment fallback: never use unsigned edge distance when core shapes overlap.
    if max_f32(best_poly_sep, best_seg_sep) <= 0.0 {
        if best_seg_sep > best_poly_sep {
            let ref_n_b = tf_a.q.rotate(best_seg_n_local);
            let normal_ab = -ref_n_b;
            let mut min_p = f32::INFINITY;
            let mut deep_v = verts[0];
            let mut deep_idx = 0u8;
            for (i, &v) in verts.iter().enumerate() {
                let p = best_seg_n_local.dot(v - l0);
                if p < min_p {
                    min_p = p;
                    deep_v = v;
                    deep_idx = i as u8;
                }
            }
            let sep = best_seg_sep - sum_r;
            let pa = local_to_world(tf_a, deep_v) + normal_ab * poly.radius;
            let pb = pa + normal_ab * sep;
            let mut m = Manifold2d {
                normal: normal_ab,
                point_count: 1,
                ..Manifold2d::default()
            };
            m.points[0] = make_point(tf_a, tf_b, pa, pb, sep, FeatureId::new(deep_idx, 4, false));
            return m;
        }
        let ref_n = tf_a.q.rotate(norms[best_poly_face]);
        let s0 = norms[best_poly_face].dot(l0 - verts[best_poly_face]);
        let s1 = norms[best_poly_face].dot(l1 - verts[best_poly_face]);
        let (deep_w, cap_tag) = if s0 <= s1 { (w0, 0u8) } else { (w1, 1u8) };
        let sep = best_poly_sep - sum_r;
        let pb = deep_w - ref_n * cap.radius;
        let pa = pb - ref_n * sep;
        let mut m = Manifold2d {
            normal: ref_n,
            point_count: 1,
            ..Manifold2d::default()
        };
        m.points[0] = make_point(
            tf_a,
            tf_b,
            pa,
            pb,
            sep,
            FeatureId::new(best_poly_face as u8, cap_tag, false),
        );
        return m;
    }

    // 5. Rounded Voronoi fallback (positive core separation): closest pair between edges and segment.
    let mut best_dist_sq = f32::INFINITY;
    let mut best_pa = Vec2::ZERO;
    let mut best_pb = Vec2::ZERO;
    let mut best_edge = 0u8;
    for i in 0..verts.len() {
        let ea = local_to_world(tf_a, verts[i]);
        let eb = local_to_world(tf_a, verts[(i + 1) % verts.len()]);
        let (pa, pb) = closest_points_segments_2d(ea, eb, w0, w1);
        let dsq = (pb - pa).length_squared();
        if dsq < best_dist_sq {
            best_dist_sq = dsq;
            best_pa = pa;
            best_pb = pb;
            best_edge = i as u8;
        }
    }
    if best_dist_sq > max_sep * max_sep {
        return Manifold2d::default();
    }
    let dist = sqrt_f32(best_dist_sq);
    let ref_n = tf_a.q.rotate(norms[best_poly_face]);
    let normal = if dist > 1.0e-7 {
        (best_pb - best_pa) * (1.0 / dist)
    } else {
        ref_n
    };
    let mut m = Manifold2d {
        normal,
        point_count: 1,
        ..Manifold2d::default()
    };
    m.points[0] = make_point(
        tf_a,
        tf_b,
        best_pa + normal * poly.radius,
        best_pb - normal * cap.radius,
        dist - sum_r,
        FeatureId::new(best_edge, 2, false),
    );
    m
}

pub(super) fn collide_segment_polygon(
    seg: Segment2d,
    tf_a: Transform2,
    poly: &ConvexPolygon2d,
    tf_b: Transform2,
    speculative: f32,
) -> Manifold2d {
    let seg_cap = Capsule2d {
        a: seg.a,
        b: seg.b,
        radius: 0.0,
    };
    collide_polygon_capsule(poly, tf_b, seg_cap, tf_a, speculative).flip()
}
