//! Deterministic 2D narrowphase contact manifolds, Sutherland-Hodgman clipping, persistent
//! `FeatureId` matching, and ghost-vertex `ChainSegment2d` filtering (ADR-0006).

use baryx_foundation::math::{
    Transform2, Vec2, abs_f32, clamp_f32, clamp_f64, max_f32, min_f32, sqrt_f32,
};

use crate::shape::{Capsule2d, ChainSegment2d, Circle2d, ConvexPolygon2d, Segment2d, Shape2d};

/// Persistent topological feature key matching contact points across frames for warm starting.
#[repr(transparent)]
#[derive(Copy, Clone, Debug, Default, Eq, PartialEq, Ord, PartialOrd, Hash)]
pub struct FeatureId(pub u16);

impl FeatureId {
    /// Non-topological constant feature key used by rotationally symmetric primitives
    /// (such as circle-circle contacts) that require anchor-proximity validation on warm start.
    pub const CONSTANT: Self = Self::new(0x7F, 0xFF, false);

    /// Encodes `(idx_a, idx_b, flip)` into a canonical 16-bit feature key.
    #[inline(always)]
    pub const fn new(idx_a: u8, idx_b: u8, flip: bool) -> Self {
        let f = if flip { 0x8000u16 } else { 0u16 };
        Self(f | (((idx_a & 0x7F) as u16) << 8) | (idx_b as u16))
    }

    /// Returns `true` for non-topological constant feature IDs (regardless of flip bit).
    #[inline(always)]
    pub const fn is_constant(self) -> bool {
        (self.0 & 0x7FFF) == (Self::CONSTANT.0 & 0x7FFF)
    }
}

/// Single 2D contact point inside a [`Manifold2d`].
#[derive(Copy, Clone, Debug, Default, PartialEq)]
pub struct ManifoldPoint2d {
    /// Contact point in body A's local frame (relative to `tf_a.p`).
    pub local_anchor_a: Vec2,
    /// Contact point in body B's local frame (relative to `tf_b.p`).
    pub local_anchor_b: Vec2,
    /// Contact point in world coordinates (midpoint of surface anchors).
    pub point: Vec2,
    /// Signed separation along [`Manifold2d::normal`] (`< 0` penetration, `> 0` speculative gap).
    pub separation: f32,
    /// Cached normal impulse for warm starting.
    pub normal_impulse: f32,
    /// Cached tangent impulse for warm starting.
    pub tangent_impulse: f32,
    /// Persistent topological feature ID.
    pub feature_id: FeatureId,
}

/// 2D contact manifold containing `0..=2` points with unit normal pointing from shape A toward B.
#[derive(Copy, Clone, Debug, Default, PartialEq)]
pub struct Manifold2d {
    /// Unit contact normal pointing from shape A toward shape B.
    pub normal: Vec2,
    /// Number of valid points (`0`, `1`, or `2`).
    pub point_count: u8,
    /// Contact point slots.
    pub points: [ManifoldPoint2d; 2],
    /// Cached rolling resistance impulse.
    pub rolling_impulse: f32,
}

impl Manifold2d {
    /// Active contact point slice (clamped to `2` so mutated counts never panic).
    #[inline(always)]
    pub fn points(&self) -> &[ManifoldPoint2d] {
        let n = (self.point_count as usize).min(2);
        &self.points[..n]
    }

    /// Mutable active contact point slice (clamped to `2` so mutated counts never panic).
    #[inline(always)]
    pub fn points_mut(&mut self) -> &mut [ManifoldPoint2d] {
        let n = (self.point_count as usize).min(2);
        &mut self.points[..n]
    }

    /// Transfers cached warm-start impulses from `prev` onto matching [`FeatureId`] points.
    ///
    /// Rejects stale caches when the contact normal rotated past `~25°` (`dot < 0.9`), and
    /// enforces a `20 mm` local-anchor proximity guard for non-topological constant feature IDs.
    pub fn match_warm_start(&mut self, prev: &Self) {
        const CONSTANT_MAX_ANCHOR_DIST_SQ: f32 = 0.02 * 0.02;
        if self.point_count == 0 || prev.point_count == 0 || self.normal.dot(prev.normal) < 0.9 {
            self.rolling_impulse = 0.0;
            for pt in self.points_mut() {
                pt.normal_impulse = 0.0;
                pt.tangent_impulse = 0.0;
            }
            return;
        }
        self.rolling_impulse = prev.rolling_impulse;
        for pt in self.points_mut() {
            pt.normal_impulse = 0.0;
            pt.tangent_impulse = 0.0;
            let constant = pt.feature_id.is_constant();
            for old in prev.points() {
                if pt.feature_id == old.feature_id {
                    if constant
                        && ((pt.local_anchor_a - old.local_anchor_a).length_squared()
                            > CONSTANT_MAX_ANCHOR_DIST_SQ
                            || (pt.local_anchor_b - old.local_anchor_b).length_squared()
                                > CONSTANT_MAX_ANCHOR_DIST_SQ)
                    {
                        continue;
                    }
                    pt.normal_impulse = old.normal_impulse;
                    pt.tangent_impulse = old.tangent_impulse;
                    break;
                }
            }
        }
    }

    /// Swaps shape A and shape B conventions on a generated manifold.
    #[inline]
    pub fn flip(mut self) -> Self {
        self.normal = -self.normal;
        self.rolling_impulse = -self.rolling_impulse;
        for pt in self.points_mut() {
            core::mem::swap(&mut pt.local_anchor_a, &mut pt.local_anchor_b);
            pt.feature_id = FeatureId(pt.feature_id.0 ^ 0x8000);
        }
        self
    }
}

/// Computes a deterministic 2D contact manifold between `shape_a` and `shape_b`, retaining points
/// within `separation <= speculative_distance`.
///
/// Rebases coordinates relative to `tf_a.p` before narrowphase SAT and clipping so large-coordinate
/// worlds preserve full `f32` precision.
pub fn collide_shapes_2d(
    shape_a: &Shape2d,
    tf_a: Transform2,
    shape_b: &Shape2d,
    tf_b: Transform2,
    speculative_distance: f32,
) -> Manifold2d {
    for shape in [shape_a, shape_b] {
        if let Shape2d::Polygon(p) = shape.primitive()
            && !(3..=p.vertices.len()).contains(&(p.count as usize))
        {
            return Manifold2d::default();
        }
    }
    let origin = tf_a.p;
    let rebased = origin != Vec2::ZERO;
    let (tf_a, tf_b) = if rebased {
        (
            Transform2 {
                p: Vec2::ZERO,
                q: tf_a.q,
            },
            Transform2 {
                p: tf_b.p - origin,
                q: tf_b.q,
            },
        )
    } else {
        (tf_a, tf_b)
    };
    let mut m = match (shape_a.primitive().clone(), shape_b.primitive().clone()) {
        (Shape2d::Circle(a), Shape2d::Circle(b)) => {
            collide_circles(a, tf_a, b, tf_b, speculative_distance)
        }
        (Shape2d::Circle(a), Shape2d::Box(b)) => {
            collide_polygon_circle(&b.to_polygon(), tf_b, a, tf_a, speculative_distance).flip()
        }
        (Shape2d::Box(a), Shape2d::Circle(b)) => {
            collide_polygon_circle(&a.to_polygon(), tf_a, b, tf_b, speculative_distance)
        }
        (Shape2d::Circle(a), Shape2d::Polygon(b)) => {
            collide_polygon_circle(&b, tf_b, a, tf_a, speculative_distance).flip()
        }
        (Shape2d::Polygon(a), Shape2d::Circle(b)) => {
            collide_polygon_circle(&a, tf_a, b, tf_b, speculative_distance)
        }
        (Shape2d::Box(a), Shape2d::Box(b)) => collide_polygons(
            &a.to_polygon(),
            tf_a,
            &b.to_polygon(),
            tf_b,
            speculative_distance,
        ),
        (Shape2d::Box(a), Shape2d::Polygon(b)) => {
            collide_polygons(&a.to_polygon(), tf_a, &b, tf_b, speculative_distance)
        }
        (Shape2d::Polygon(a), Shape2d::Box(b)) => {
            collide_polygons(&a, tf_a, &b.to_polygon(), tf_b, speculative_distance)
        }
        (Shape2d::Polygon(a), Shape2d::Polygon(b)) => {
            collide_polygons(&a, tf_a, &b, tf_b, speculative_distance)
        }
        (Shape2d::Capsule(a), Shape2d::Circle(b)) => {
            collide_capsule_circle(a, tf_a, b, tf_b, speculative_distance)
        }
        (Shape2d::Circle(a), Shape2d::Capsule(b)) => {
            collide_capsule_circle(b, tf_b, a, tf_a, speculative_distance).flip()
        }
        (Shape2d::Capsule(a), Shape2d::Capsule(b)) => {
            collide_capsules(a, tf_a, b, tf_b, speculative_distance)
        }
        (Shape2d::Polygon(a), Shape2d::Capsule(b)) => {
            collide_polygon_capsule(&a, tf_a, b, tf_b, speculative_distance)
        }
        (Shape2d::Capsule(a), Shape2d::Polygon(b)) => {
            collide_polygon_capsule(&b, tf_b, a, tf_a, speculative_distance).flip()
        }
        (Shape2d::Box(a), Shape2d::Capsule(b)) => {
            collide_polygon_capsule(&a.to_polygon(), tf_a, b, tf_b, speculative_distance)
        }
        (Shape2d::Capsule(a), Shape2d::Box(b)) => {
            collide_polygon_capsule(&b.to_polygon(), tf_b, a, tf_a, speculative_distance).flip()
        }
        (Shape2d::Segment(a), Shape2d::Circle(b)) => {
            collide_segment_circle(a, tf_a, b, tf_b, speculative_distance)
        }
        (Shape2d::Circle(a), Shape2d::Segment(b)) => {
            collide_segment_circle(b, tf_b, a, tf_a, speculative_distance).flip()
        }
        (Shape2d::Segment(a), Shape2d::Capsule(b)) => {
            collide_segment_capsule(a, tf_a, b, tf_b, speculative_distance)
        }
        (Shape2d::Capsule(a), Shape2d::Segment(b)) => {
            collide_segment_capsule(b, tf_b, a, tf_a, speculative_distance).flip()
        }
        (Shape2d::Segment(a), Shape2d::Box(b)) => {
            collide_segment_polygon(a, tf_a, &b.to_polygon(), tf_b, speculative_distance)
        }
        (Shape2d::Box(a), Shape2d::Segment(b)) => {
            collide_segment_polygon(b, tf_b, &a.to_polygon(), tf_a, speculative_distance).flip()
        }
        (Shape2d::Segment(a), Shape2d::Polygon(b)) => {
            collide_segment_polygon(a, tf_a, &b, tf_b, speculative_distance)
        }
        (Shape2d::Polygon(a), Shape2d::Segment(b)) => {
            collide_segment_polygon(b, tf_b, &a, tf_a, speculative_distance).flip()
        }
        (Shape2d::ChainSegment(a), Shape2d::Circle(b)) => {
            collide_chain_circle(a, tf_a, b, tf_b, speculative_distance)
        }
        (Shape2d::Circle(a), Shape2d::ChainSegment(b)) => {
            collide_chain_circle(b, tf_b, a, tf_a, speculative_distance).flip()
        }
        (Shape2d::ChainSegment(a), Shape2d::Capsule(b)) => {
            collide_chain_capsule(a, tf_a, b, tf_b, speculative_distance)
        }
        (Shape2d::Capsule(a), Shape2d::ChainSegment(b)) => {
            collide_chain_capsule(b, tf_b, a, tf_a, speculative_distance).flip()
        }
        (Shape2d::ChainSegment(a), Shape2d::Box(b)) => {
            collide_chain_polygon(a, tf_a, &b.to_polygon(), tf_b, speculative_distance)
        }
        (Shape2d::Box(a), Shape2d::ChainSegment(b)) => {
            collide_chain_polygon(b, tf_b, &a.to_polygon(), tf_a, speculative_distance).flip()
        }
        (Shape2d::ChainSegment(a), Shape2d::Polygon(b)) => {
            collide_chain_polygon(a, tf_a, &b, tf_b, speculative_distance)
        }
        (Shape2d::Polygon(a), Shape2d::ChainSegment(b)) => {
            collide_chain_polygon(b, tf_b, &a, tf_a, speculative_distance).flip()
        }
        // Static-static segment pairs produce no dynamic collision manifold.
        _ => Manifold2d::default(),
    };
    if rebased {
        for pt in m.points_mut() {
            pt.point += origin;
        }
    }
    m
}

#[inline]
fn world_to_local(tf: Transform2, world_pt: Vec2) -> Vec2 {
    tf.q.inv_rotate(world_pt - tf.p)
}

#[inline]
fn local_to_world(tf: Transform2, local_pt: Vec2) -> Vec2 {
    tf.p + tf.q.rotate(local_pt)
}

#[inline]
fn make_point(
    tf_a: Transform2,
    tf_b: Transform2,
    world_a: Vec2,
    world_b: Vec2,
    separation: f32,
    feature_id: FeatureId,
) -> ManifoldPoint2d {
    ManifoldPoint2d {
        local_anchor_a: world_to_local(tf_a, world_a),
        local_anchor_b: world_to_local(tf_b, world_b),
        point: (world_a + world_b) * 0.5,
        separation,
        normal_impulse: 0.0,
        tangent_impulse: 0.0,
        feature_id,
    }
}

fn collide_circles(
    a: Circle2d,
    tf_a: Transform2,
    b: Circle2d,
    tf_b: Transform2,
    speculative: f32,
) -> Manifold2d {
    let ca = local_to_world(tf_a, a.center);
    let cb = local_to_world(tf_b, b.center);
    let d = cb - ca;
    let dist_sq = d.length_squared();
    let sum_r = a.radius + b.radius;
    let max_dist = sum_r + speculative;
    if dist_sq > max_dist * max_dist {
        return Manifold2d::default();
    }
    let dist = sqrt_f32(dist_sq);
    let normal = if dist > 1.0e-7 {
        d * (1.0 / dist)
    } else {
        Vec2::Y
    };
    let sep = dist - sum_r;
    let pa = ca + normal * a.radius;
    let pb = cb - normal * b.radius;
    let mut m = Manifold2d {
        normal,
        point_count: 1,
        ..Manifold2d::default()
    };
    m.points[0] = make_point(tf_a, tf_b, pa, pb, sep, FeatureId::CONSTANT);
    m
}

fn collide_polygon_circle(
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

/// Finds the maximum separating face on `poly_a` against `poly_b` in world space.
fn find_max_separation_2d(
    poly_a: &ConvexPolygon2d,
    tf_a: Transform2,
    poly_b: &ConvexPolygon2d,
    tf_b: Transform2,
) -> (usize, f32) {
    let verts_a = poly_a.vertices();
    let norms_a = poly_a.normals();
    let verts_b = poly_b.vertices();

    let mut best_idx = 0usize;
    let mut best_sep = f32::NEG_INFINITY;

    for i in 0..verts_a.len() {
        let n_w = tf_a.q.rotate(norms_a[i]);
        let v_a_w = local_to_world(tf_a, verts_a[i]);
        // Support vertex on B in direction `-n_w`.
        let n_in_b = tf_b.q.inv_rotate(n_w);
        let mut min_proj = f32::INFINITY;
        let mut best_b = verts_b[0];
        for &vb in verts_b {
            let proj = vb.dot(n_in_b);
            if proj < min_proj {
                min_proj = proj;
                best_b = vb;
            }
        }
        let v_b_w = local_to_world(tf_b, best_b);
        let sep = n_w.dot(v_b_w - v_a_w);
        if sep > best_sep {
            best_sep = sep;
            best_idx = i;
        }
    }
    (best_idx, best_sep)
}

#[derive(Copy, Clone)]
struct ClipVertex2d {
    v: Vec2,
    id: u8,
}

const SIDE_CLIP_TOL: f32 = 1.0e-5;

fn clip_segment_to_line(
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
    if (d0 > SIDE_CLIP_TOL) != (d1 > SIDE_CLIP_TOL) && count < 2 {
        let denom = d0 - d1;
        let t = if abs_f32(denom) > 1.0e-20 {
            clamp_f32(d0 / denom, 0.0, 1.0)
        } else {
            0.5
        };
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

fn collide_polygons(
    poly_a: &ConvexPolygon2d,
    tf_a: Transform2,
    poly_b: &ConvexPolygon2d,
    tf_b: Transform2,
    speculative: f32,
) -> Manifold2d {
    let total_radius = poly_a.radius + poly_b.radius;
    let max_sep = total_radius + speculative;

    let (face_a, sep_a) = find_max_separation_2d(poly_a, tf_a, poly_b, tf_b);
    if sep_a > max_sep {
        return Manifold2d::default();
    }
    let (face_b, sep_b) = find_max_separation_2d(poly_b, tf_b, poly_a, tf_a);
    if sep_b > max_sep {
        return Manifold2d::default();
    }

    // Hysteresis bias prevents reference-face flicker on parallel box stacks (Box2D standard).
    let flip = sep_b > (0.98 * sep_a + 0.001);
    let (ref_poly, ref_tf, inc_poly, inc_tf, ref_face) = if flip {
        (poly_b, tf_b, poly_a, tf_a, face_b)
    } else {
        (poly_a, tf_a, poly_b, tf_b, face_a)
    };

    let ref_verts = ref_poly.vertices();
    let ref_n = ref_tf.q.rotate(ref_poly.normals()[ref_face]);
    let v1 = local_to_world(ref_tf, ref_verts[ref_face]);
    let v2 = local_to_world(ref_tf, ref_verts[(ref_face + 1) % ref_verts.len()]);

    // Find most anti-parallel incident edge on `inc_poly`.
    let inc_norms = inc_poly.normals();
    let inc_verts = inc_poly.vertices();
    let mut inc_face = 0usize;
    let mut min_dot = f32::INFINITY;
    for (i, &n_loc) in inc_norms.iter().enumerate() {
        let d = ref_n.dot(inc_tf.q.rotate(n_loc));
        if d < min_dot {
            min_dot = d;
            inc_face = i;
        }
    }
    let i0 = inc_face;
    let i1 = (inc_face + 1) % inc_verts.len();
    let inc_seg = [
        ClipVertex2d {
            v: local_to_world(inc_tf, inc_verts[i0]),
            id: i0 as u8,
        },
        ClipVertex2d {
            v: local_to_world(inc_tf, inc_verts[i1]),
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
            m.points[m.point_count as usize] = make_point(ref_tf, inc_tf, p_ref, p_inc, sep, fid);
            m.point_count += 1;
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
            let ea0 = local_to_world(tf_a, verts_a[ia]);
            let ea1 = local_to_world(tf_a, verts_a[(ia + 1) % verts_a.len()]);
            for ib in 0..verts_b.len() {
                let eb0 = local_to_world(tf_b, verts_b[ib]);
                let eb1 = local_to_world(tf_b, verts_b[(ib + 1) % verts_b.len()]);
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

/// Closest point on segment `[a, b]` to `p` and its parameter `t in [0, 1]`.
#[inline]
fn closest_point_on_segment(a: Vec2, b: Vec2, p: Vec2) -> (Vec2, f32) {
    let ab = b - a;
    let len_sq = ab.length_squared();
    if len_sq <= 1.0e-20 {
        return (a, 0.0);
    }
    let t = clamp_f32((p - a).dot(ab) / len_sq, 0.0, 1.0);
    (a + ab * t, t)
}

#[inline]
fn closest_point_on_segment_f64(
    ax: f64,
    ay: f64,
    dx: f64,
    dy: f64,
    len_sq: f64,
    px: f64,
    py: f64,
) -> (f64, f64, f64) {
    if len_sq <= 1.0e-20 {
        return (ax, ay, 0.0);
    }
    let t = clamp_f64(((px - ax) * dx + (py - ay) * dy) / len_sq, 0.0, 1.0);
    (ax + dx * t, ay + dy * t, t)
}

/// Exact cancellation-free closest points `(pa, pb)` and segment parameters `(s, t)` in `[0, 1]`
/// between two 2D segments `[a0, a1]` and `[b0, b1]`.
///
/// Tests exact `f64` non-zero cross-product intersection before falling back to endpoint
/// candidates so arbitrarily shallow crossing segments are never dismissed as parallel.
fn closest_points_segments_2d_params(
    a0: Vec2,
    a1: Vec2,
    b0: Vec2,
    b1: Vec2,
) -> (Vec2, Vec2, f32, f32) {
    let (a0x, a0y) = (f64::from(a0.x), f64::from(a0.y));
    let (a1x, a1y) = (f64::from(a1.x), f64::from(a1.y));
    let (b0x, b0y) = (f64::from(b0.x), f64::from(b0.y));
    let (b1x, b1y) = (f64::from(b1.x), f64::from(b1.y));
    let (d1x, d1y) = (a1x - a0x, a1y - a0y);
    let (d2x, d2y) = (b1x - b0x, b1y - b0y);
    let a = d1x * d1x + d1y * d1y;
    let e = d2x * d2x + d2y * d2y;

    if a <= 1.0e-20 && e <= 1.0e-20 {
        return (a0, b0, 0.0, 0.0);
    }
    if a <= 1.0e-20 {
        let (pbx, pby, t) = closest_point_on_segment_f64(b0x, b0y, d2x, d2y, e, a0x, a0y);
        return (a0, Vec2::new(pbx as f32, pby as f32), 0.0, t as f32);
    }
    if e <= 1.0e-20 {
        let (pax, pay, s) = closest_point_on_segment_f64(a0x, a0y, d1x, d1y, a, b0x, b0y);
        return (Vec2::new(pax as f32, pay as f32), b0, s as f32, 0.0);
    }

    // Exact f64 cross-product intersection test (mirrors 3D `closest_segments`):
    // any non-zero cross product with interior `(s, t) in [0, 1]^2` is a true crossing.
    let cross = d1x * d2y - d1y * d2x;
    if cross != 0.0 {
        let rx = b0x - a0x;
        let ry = b0y - a0y;
        let s = (rx * d2y - ry * d2x) / cross;
        let t = (rx * d1y - ry * d1x) / cross;
        if (0.0..=1.0).contains(&s) && (0.0..=1.0).contains(&t) {
            let p = Vec2::new((a0x + d1x * s) as f32, (a0y + d1y * s) as f32);
            return (p, p, s as f32, t as f32);
        }
    }

    // Non-intersecting or parallel 2D segments attain minimum distance at one of the 4 endpoints.
    let (pb0x, pb0y, tb0) = closest_point_on_segment_f64(b0x, b0y, d2x, d2y, e, a0x, a0y);
    let mut best_pa = (a0x, a0y);
    let mut best_pb = (pb0x, pb0y);
    let mut best_s = 0.0f64;
    let mut best_t = tb0;
    let mut best_dsq = (pb0x - a0x) * (pb0x - a0x) + (pb0y - a0y) * (pb0y - a0y);

    let (pb1x, pb1y, tb1) = closest_point_on_segment_f64(b0x, b0y, d2x, d2y, e, a1x, a1y);
    let d1_sq = (pb1x - a1x) * (pb1x - a1x) + (pb1y - a1y) * (pb1y - a1y);
    if d1_sq < best_dsq {
        best_dsq = d1_sq;
        best_pa = (a1x, a1y);
        best_pb = (pb1x, pb1y);
        best_s = 1.0;
        best_t = tb1;
    }

    let (pa0x, pa0y, sa0) = closest_point_on_segment_f64(a0x, a0y, d1x, d1y, a, b0x, b0y);
    let d2_sq = (b0x - pa0x) * (b0x - pa0x) + (b0y - pa0y) * (b0y - pa0y);
    if d2_sq < best_dsq {
        best_dsq = d2_sq;
        best_pa = (pa0x, pa0y);
        best_pb = (b0x, b0y);
        best_s = sa0;
        best_t = 0.0;
    }

    let (pa1x, pa1y, sa1) = closest_point_on_segment_f64(a0x, a0y, d1x, d1y, a, b1x, b1y);
    let d3_sq = (b1x - pa1x) * (b1x - pa1x) + (b1y - pa1y) * (b1y - pa1y);
    if d3_sq < best_dsq {
        best_pa = (pa1x, pa1y);
        best_pb = (b1x, b1y);
        best_s = sa1;
        best_t = 1.0;
    }

    (
        Vec2::new(best_pa.0 as f32, best_pa.1 as f32),
        Vec2::new(best_pb.0 as f32, best_pb.1 as f32),
        best_s as f32,
        best_t as f32,
    )
}

/// Exact cancellation-free closest points `(pa, pb)` between two 2D segments `[a0, a1]` and `[b0, b1]`.
///
/// Tests exact 2D cross-product intersection first (eliminating `a*e - b*b` Gram cancellation on
/// long shallowly crossing segments), then evaluates the 4 endpoint-to-segment candidates.
fn closest_points_segments_2d(a0: Vec2, a1: Vec2, b0: Vec2, b1: Vec2) -> (Vec2, Vec2) {
    let (pa, pb, _, _) = closest_points_segments_2d_params(a0, a1, b0, b1);
    (pa, pb)
}

#[inline(always)]
fn segment_feature_tag(t: f32) -> u8 {
    if t <= 1.0e-4 {
        0
    } else if t >= 1.0 - 1.0e-4 {
        2
    } else {
        1
    }
}

fn collide_capsule_circle(
    cap: Capsule2d,
    tf_a: Transform2,
    circle: Circle2d,
    tf_b: Transform2,
    speculative: f32,
) -> Manifold2d {
    let wa = local_to_world(tf_a, cap.a);
    let wb = local_to_world(tf_a, cap.b);
    let wc = local_to_world(tf_b, circle.center);
    let (closest, t_param) = closest_point_on_segment(wa, wb, wc);
    let d = wc - closest;
    let sum_r = cap.radius + circle.radius;
    let max_d = sum_r + speculative;
    let dist_sq = d.length_squared();
    if dist_sq > max_d * max_d {
        return Manifold2d::default();
    }
    let dist = sqrt_f32(dist_sq);
    let normal = if dist > 1.0e-7 {
        d * (1.0 / dist)
    } else {
        let e = wb - wa;
        let perp = Vec2::new(-e.y, e.x).normalize_or_zero();
        if perp.length_squared() > 0.5 {
            perp
        } else {
            Vec2::Y
        }
    };
    let pa = closest + normal * cap.radius;
    let pb = wc - normal * circle.radius;
    let mut m = Manifold2d {
        normal,
        point_count: 1,
        ..Manifold2d::default()
    };
    m.points[0] = make_point(
        tf_a,
        tf_b,
        pa,
        pb,
        dist - sum_r,
        FeatureId::new(segment_feature_tag(t_param), 0, false),
    );
    m
}

fn collide_capsules(
    a: Capsule2d,
    tf_a: Transform2,
    b: Capsule2d,
    tf_b: Transform2,
    speculative: f32,
) -> Manifold2d {
    let a0 = local_to_world(tf_a, a.a);
    let a1 = local_to_world(tf_a, a.b);
    let b0 = local_to_world(tf_b, b.a);
    let b1 = local_to_world(tf_b, b.b);
    let sum_r = a.radius + b.radius;
    let max_d = sum_r + speculative;

    let (mut pa_c, mut pb_c) = closest_points_segments_2d(a0, a1, b0, b1);
    let d = pb_c - pa_c;
    let dist_sq = d.length_squared();
    if dist_sq > max_d * max_d {
        return Manifold2d::default();
    }
    let dist = sqrt_f32(dist_sq);

    // Parallel overlapping capsules emit 2 symmetric points for stable flat resting.
    let d1 = a1 - a0;
    let d2 = b1 - b0;
    let len1_sq = d1.length_squared();
    let len2_sq = d2.length_squared();
    if len1_sq > 1.0e-10 && len2_sq > 1.0e-10 {
        let cross = f64::from(d1.x) * f64::from(d2.y) - f64::from(d1.y) * f64::from(d2.x);
        if (dist > 1.0e-7 || cross == 0.0)
            && (cross * cross) <= (1.0e-4 * f64::from(len1_sq) * f64::from(len2_sq))
        {
            let len1 = sqrt_f32(len1_sq);
            let u_a = d1 * (1.0 / len1);
            let u0 = (b0 - a0).dot(u_a);
            let u1 = (b1 - a0).dot(u_a);
            let lo = max_f32(0.0, min_f32(u0, u1));
            let hi = min_f32(len1, max_f32(u0, u1));
            if (hi - lo) > 1.0e-4 {
                let mut n_perp = Vec2::new(-u_a.y, u_a.x);
                let mid = (lo + hi) * 0.5;
                let mid_diff = b0 + d2 * ((mid - u0) / (u1 - u0)) - (a0 + u_a * mid);
                let side = mid_diff.dot(n_perp);
                if side < 0.0
                    || (side == 0.0 && (n_perp.y < 0.0 || (n_perp.y == 0.0 && n_perp.x < 0.0)))
                {
                    n_perp = -n_perp;
                }
                let mut m = Manifold2d {
                    normal: n_perp,
                    point_count: 0,
                    ..Manifold2d::default()
                };
                for (k, u_val) in [lo, hi].iter().copied().enumerate() {
                    let pa_c = a0 + u_a * u_val;
                    let (pb_c, _) = closest_point_on_segment(b0, b1, pa_c);
                    let sep = (pb_c - pa_c).dot(n_perp) - sum_r;
                    if sep <= speculative {
                        let pa = pa_c + n_perp * a.radius;
                        let pb = pb_c - n_perp * b.radius;
                        m.points[m.point_count as usize] = make_point(
                            tf_a,
                            tf_b,
                            pa,
                            pb,
                            sep,
                            FeatureId::new(10 + k as u8, 10 + k as u8, false),
                        );
                        m.point_count += 1;
                    }
                }
                if m.point_count > 0 {
                    return m;
                }
            }
        }
    }

    let (normal, gap) = if dist > 1.0e-7 {
        (d * (1.0 / dist), dist)
    } else {
        // Test both escape directions on both core normals. Canonicalize
        // ties so reversing either endpoint order preserves the result.
        let mut best = f32::NEG_INFINITY;
        let mut normal = Vec2::Y;
        for (edge, on_a) in [(d1, true), (d2, false)] {
            let mut axis = Vec2::new(-edge.y, edge.x).normalize_or_zero();
            if axis == Vec2::ZERO {
                continue;
            }
            if axis.y < 0.0 || (axis.y == 0.0 && axis.x < 0.0) {
                axis = -axis;
            }
            for n in [axis, -axis] {
                let gap = min_f32((b0 - a0).dot(n), (b1 - a0).dot(n)) - max_f32(0., d1.dot(n));
                if gap > best {
                    best = gap;
                    normal = n;
                    if on_a {
                        pb_c = if d2.dot(n) > 0.0 { b0 } else { b1 };
                        pa_c = closest_point_on_segment(a0, a1, pb_c).0;
                    } else {
                        pa_c = if d1.dot(n) > 0.0 { a1 } else { a0 };
                        pb_c = closest_point_on_segment(b0, b1, pa_c).0;
                    }
                }
            }
        }
        (normal, if best.is_finite() { best } else { 0.0 })
    };
    let (_, ta) = closest_point_on_segment(a0, a1, pa_c);
    let (_, tb) = closest_point_on_segment(b0, b1, pb_c);
    let pa = pa_c + normal * a.radius;
    let pb = pb_c - normal * b.radius;
    let mut m = Manifold2d {
        normal,
        point_count: 1,
        ..Manifold2d::default()
    };
    m.points[0] = make_point(
        tf_a,
        tf_b,
        pa,
        pb,
        gap - sum_r,
        FeatureId::new(segment_feature_tag(ta), segment_feature_tag(tb), false),
    );
    m
}

/// Collides a convex polygon against a capsule/segment via full 2D SAT (competing both polygon
/// faces and the segment axis normal) and clipping for up to 2 symmetric contact points.
fn collide_polygon_capsule(
    poly: &ConvexPolygon2d,
    tf_a: Transform2,
    cap: Capsule2d,
    tf_b: Transform2,
    speculative: f32,
) -> Manifold2d {
    let seg_local_raw = cap.b - cap.a;
    if seg_local_raw.length_squared() <= 1.0e-10 {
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

    let w0 = local_to_world(tf_b, cap.a);
    let w1 = local_to_world(tf_b, cap.b);
    let l0 = world_to_local(tf_a, w0);
    let l1 = world_to_local(tf_a, w1);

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
    let seg_e = l1 - l0;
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
                    m.points[m.point_count as usize] =
                        make_point(tf_a, tf_b, pa, pb, sep, FeatureId::new(cv.id, 3, false));
                    m.point_count += 1;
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
                    m.points[m.point_count as usize] = make_point(
                        tf_a,
                        tf_b,
                        pa,
                        pb,
                        sep,
                        FeatureId::new(best_poly_face as u8, cv.id, false),
                    );
                    m.point_count += 1;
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

fn collide_segment_circle(
    seg: Segment2d,
    tf_a: Transform2,
    circle: Circle2d,
    tf_b: Transform2,
    speculative: f32,
) -> Manifold2d {
    let cap = Capsule2d {
        a: seg.a,
        b: seg.b,
        radius: 0.0,
    };
    collide_capsule_circle(cap, tf_a, circle, tf_b, speculative)
}

fn collide_segment_capsule(
    seg: Segment2d,
    tf_a: Transform2,
    cap: Capsule2d,
    tf_b: Transform2,
    speculative: f32,
) -> Manifold2d {
    let seg_cap = Capsule2d {
        a: seg.a,
        b: seg.b,
        radius: 0.0,
    };
    collide_capsules(seg_cap, tf_a, cap, tf_b, speculative)
}

fn collide_segment_polygon(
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

const CHAIN_CONVEX_TOL: f32 = 0.01;
const CHAIN_SIN_TOL: f32 = 0.01;

#[derive(Copy, Clone, Eq, PartialEq)]
enum ChainNormalType {
    Skip,
    Admit,
    Snap,
}

#[derive(Copy, Clone)]
struct ChainParams {
    edge1: Vec2,
    normal1: Vec2,
    normal0: Vec2,
    normal2: Vec2,
    convex1: bool,
    convex2: bool,
}

impl ChainParams {
    fn new(ghost1: Vec2, p1: Vec2, p2: Vec2, ghost2: Vec2) -> Option<Self> {
        let e1 = p2 - p1;
        let len1_sq = e1.length_squared();
        if len1_sq <= 1.0e-10 {
            return None;
        }
        let edge1 = e1 * (1.0 / sqrt_f32(len1_sq));
        // Baryx ChainSegment2d faces the left-hand normal `(-dy, dx)`.
        let normal1 = Vec2::new(-edge1.y, edge1.x);

        let e0 = p1 - ghost1;
        let (normal0, convex1) = if e0.length_squared() > 1.0e-10 {
            let edge0 = e0.normalize_or_zero();
            (
                Vec2::new(-edge0.y, edge0.x),
                edge0.perp_dot(edge1) <= -CHAIN_CONVEX_TOL,
            )
        } else {
            // Degenerate `ghost1 == a` behaves as a perpendicular convex end cap (`ghost1 = a - normal1`).
            (-edge1, true)
        };

        let e2 = ghost2 - p2;
        let (normal2, convex2) = if e2.length_squared() > 1.0e-10 {
            let edge2 = e2.normalize_or_zero();
            (
                Vec2::new(-edge2.y, edge2.x),
                edge1.perp_dot(edge2) <= -CHAIN_CONVEX_TOL,
            )
        } else {
            // Degenerate `ghost2 == b` behaves as a perpendicular convex end cap (`ghost2 = b - normal1`).
            (edge1, true)
        };

        Some(Self {
            edge1,
            normal1,
            normal0,
            normal2,
            convex1,
            convex2,
        })
    }

    /// Classifies a chain-to-shape unit normal in chain A's local frame (Box2D v3 `b2ClassifyNormal`
    /// adapted to Baryx's left-hand outward normal convention).
    #[inline]
    fn classify(self, normal: Vec2) -> ChainNormalType {
        if normal.dot(self.edge1) <= 0.0 {
            if self.convex1 {
                if normal.perp_dot(self.normal0) < -CHAIN_SIN_TOL {
                    ChainNormalType::Skip
                } else {
                    ChainNormalType::Admit
                }
            } else {
                ChainNormalType::Snap
            }
        } else if self.convex2 {
            if self.normal2.perp_dot(normal) < -CHAIN_SIN_TOL {
                ChainNormalType::Skip
            } else {
                ChainNormalType::Admit
            }
        } else {
            ChainNormalType::Snap
        }
    }
}

/// Box2D v3 / ADR-0006 ghost-vertex Voronoi cone filter for circle-vs-chain contacts using
/// scale-invariant normalized edge directions.
fn apply_chain_circle_ghost_filter(
    chain: ChainSegment2d,
    tf_a: Transform2,
    tf_b: Transform2,
    speculative: f32,
    mut m: Manifold2d,
    circle: Circle2d,
) -> Manifold2d {
    if m.point_count == 0 {
        return m;
    }
    let Some(params) = ChainParams::new(chain.ghost1, chain.a, chain.b, chain.ghost2) else {
        return Manifold2d::default();
    };
    let wa = local_to_world(tf_a, chain.a);
    let wb = local_to_world(tf_a, chain.b);
    let edge = wb - wa;
    let edge_len_sq = edge.length_squared();
    let out_n = tf_a.q.rotate(params.normal1);
    if m.normal.dot(out_n) <= 0.0 {
        return Manifold2d::default();
    }

    let normal_local = tf_a.q.inv_rotate(m.normal);
    let has_prev = (chain.a - chain.ghost1).length_squared() > 1.0e-10;
    let has_next = (chain.ghost2 - chain.b).length_squared() > 1.0e-10;

    let pt = m.points[0];
    let world_a = local_to_world(tf_a, pt.local_anchor_a);
    let t_along = (world_a - wa).dot(edge) / edge_len_sq;
    let mut need_snap = false;

    if t_along <= 1.0e-3 && has_prev {
        if params.convex1 {
            if normal_local.perp_dot(params.normal0) < -CHAIN_SIN_TOL {
                return Manifold2d::default();
            }
        } else if normal_local.dot(params.edge1) < -1.0e-5 {
            if normal_local.dot(params.normal0) < 0.0 {
                return Manifold2d::default();
            }
            need_snap = true;
        }
    } else if t_along >= 1.0 - 1.0e-3 && has_next {
        if params.convex2 {
            if params.normal2.perp_dot(normal_local) < -CHAIN_SIN_TOL {
                return Manifold2d::default();
            }
        } else if normal_local.dot(params.edge1) > 1.0e-5 {
            if normal_local.dot(params.normal2) < 0.0 {
                return Manifold2d::default();
            }
            need_snap = true;
        }
    }

    if need_snap {
        m.normal = out_n;
        let world_b = local_to_world(tf_b, circle.center) - out_n * circle.radius;
        let snapped_sep = (world_b - world_a).dot(out_n);
        if pt.separation > 0.0 && snapped_sep < pt.separation - 1.0e-4 {
            return Manifold2d::default();
        }
        if snapped_sep <= speculative {
            m.points[0] = ManifoldPoint2d {
                local_anchor_a: pt.local_anchor_a,
                local_anchor_b: world_to_local(tf_b, world_b),
                point: (world_a + world_b) * 0.5,
                separation: snapped_sep,
                normal_impulse: pt.normal_impulse,
                tangent_impulse: pt.tangent_impulse,
                feature_id: pt.feature_id,
            };
            m.point_count = 1;
        } else {
            m.point_count = 0;
        }
    }
    m
}

fn collide_chain_circle(
    chain: ChainSegment2d,
    tf_a: Transform2,
    circle: Circle2d,
    tf_b: Transform2,
    speculative: f32,
) -> Manifold2d {
    let chain = chain.sanitized();
    let center = world_to_local(tf_a, local_to_world(tf_b, circle.center));
    let edge = chain.b - chain.a;
    let prev = chain.a - chain.ghost1;
    let next = chain.ghost2 - chain.b;
    // Assign the exact crease Voronoi boundary exclusively to the preceding segment (`<= 0.0`,
    // matching Box2D v3 `b2CollideChainSegmentAndCircle`) so convex creases never double-emit.
    if ((center - chain.a).dot(edge) <= 0.0
        && prev != Vec2::ZERO
        && ((center - chain.a).dot(prev) <= 0.0
            || (prev.perp_dot(edge) == 0.0 && prev.dot(edge) > 0.0)))
        || ((center - chain.b).dot(edge) >= 0.0 && (center - chain.b).dot(next) > 0.0)
    {
        return Manifold2d::default();
    }
    let m = collide_segment_circle(
        Segment2d {
            a: chain.a,
            b: chain.b,
        },
        tf_a,
        circle,
        tf_b,
        speculative,
    );
    apply_chain_circle_ghost_filter(chain, tf_a, tf_b, speculative, m, circle)
}

/// Clips `inc_seg` against reference segment `[ref_a, ref_b]` along outward unit `ref_n` (all in
/// chain A's local frame) and lifts surviving points into world space with `tf_a` / `tf_b`.
#[allow(clippy::too_many_arguments)]
fn clip_chain_pair(
    tf_a: Transform2,
    tf_b: Transform2,
    ref_a: Vec2,
    ref_b: Vec2,
    inc_a: ClipVertex2d,
    inc_b: ClipVertex2d,
    ref_n: Vec2,
    r_ref: f32,
    r_inc: f32,
    speculative: f32,
    ref_is_chain: bool,
    ref_face_id: u8,
) -> Manifold2d {
    let tangent = (ref_b - ref_a).normalize_or_zero();
    if tangent == Vec2::ZERO {
        return Manifold2d::default();
    }
    let inc_seg = [inc_a, inc_b];
    let neg_side = -tangent.dot(ref_a);
    let pos_side = tangent.dot(ref_b);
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
    if n2 == 0 {
        return Manifold2d::default();
    }
    let ref_offset = ref_n.dot(ref_a);
    let total_r = r_ref + r_inc;
    let normal_local = if ref_is_chain { ref_n } else { -ref_n };
    let normal_w = tf_a.q.rotate(normal_local);
    let mut m = Manifold2d {
        normal: normal_w,
        point_count: 0,
        ..Manifold2d::default()
    };
    for cv in &clip2[..n2] {
        let sep = ref_n.dot(cv.v) - ref_offset - total_r;
        if sep <= speculative {
            let p_inc_local = cv.v - ref_n * r_inc;
            let p_ref_local = cv.v - ref_n * (sep + r_inc);
            let (local_a, local_b, fid) = if ref_is_chain {
                (
                    p_ref_local,
                    p_inc_local,
                    FeatureId::new(ref_face_id, cv.id, false),
                )
            } else {
                (
                    p_inc_local,
                    p_ref_local,
                    FeatureId::new(cv.id, ref_face_id, true),
                )
            };
            let wa = local_to_world(tf_a, local_a);
            let wb = local_to_world(tf_a, local_b);
            m.points[m.point_count as usize] = make_point(tf_a, tf_b, wa, wb, sep, fid);
            m.point_count += 1;
        }
    }
    m
}

/// Closest core features between chain segment `[p1, p2]` and convex core `(verts, normals)` in
/// chain A's local frame. Returns `None` if cores overlap (`distance == 0`).
struct ChainCoreDistance {
    dist: f32,
    pa: Vec2,
    pb: Vec2,
    /// `Some(0)` if `pa == p1`, `Some(1)` if `pa == p2`, `None` if interior of `[p1, p2]`.
    a_vertex: Option<u8>,
    /// `Some(v)` if `pb == verts[v]`.
    b_vertex: Option<usize>,
    /// Edge index `ib` of the closest edge on B.
    b_edge: usize,
}

fn chain_core_distance(
    p1: Vec2,
    p2: Vec2,
    verts: &[Vec2],
    normals: &[Vec2],
) -> Option<ChainCoreDistance> {
    let count = verts.len();
    // If `count >= 3` and either endpoint lies inside the convex core, distance is zero.
    if count >= 3 {
        for ep in [p1, p2] {
            let mut inside = true;
            for i in 0..count {
                if normals[i].dot(ep - verts[i]) > 0.0 {
                    inside = false;
                    break;
                }
            }
            if inside {
                return None;
            }
        }
    }
    let edge_count = if count == 2 { 1 } else { count };
    let mut best_dsq = f32::INFINITY;
    let mut best_pa = p1;
    let mut best_pb = verts[0];
    let mut best_s = 0.0f32;
    let mut best_t = 0.0f32;
    let mut best_edge = 0usize;
    for i in 0..edge_count {
        let b0 = verts[i];
        let b1 = verts[(i + 1) % count];
        let (pa, pb, s, t) = closest_points_segments_2d_params(p1, p2, b0, b1);
        let dsq = (pb - pa).length_squared();
        if dsq == 0.0 {
            return None;
        }
        if dsq < best_dsq {
            best_dsq = dsq;
            best_pa = pa;
            best_pb = pb;
            best_s = s;
            best_t = t;
            best_edge = i;
        }
    }
    let a_vertex = if best_s == 0.0 {
        Some(0)
    } else if best_s == 1.0 {
        Some(1)
    } else {
        None
    };
    let b_vertex = if best_t == 0.0 {
        Some(best_edge)
    } else if best_t == 1.0 {
        Some((best_edge + 1) % count)
    } else {
        None
    };
    Some(ChainCoreDistance {
        dist: sqrt_f32(best_dsq),
        pa: best_pa,
        pb: best_pb,
        a_vertex,
        b_vertex,
        b_edge: best_edge,
    })
}

/// Integrated Box2D v3 `b2CollideChainSegmentAndPolygon` supporting both convex polygons (`3..=8`
/// vertices) and capsules (`2` vertices + radius), evaluated in chain A's local frame.
#[allow(clippy::too_many_arguments)]
fn collide_chain_convex(
    chain: ChainSegment2d,
    tf_a: Transform2,
    tf_b: Transform2,
    verts: &[Vec2],
    normals: &[Vec2],
    centroid_b: Vec2,
    radius_b: f32,
    speculative: f32,
) -> Manifold2d {
    let chain = chain.sanitized();
    let Some(params) = ChainParams::new(chain.ghost1, chain.a, chain.b, chain.ghost2) else {
        return Manifold2d::default();
    };
    let p1 = chain.a;
    let p2 = chain.b;
    let normal1 = params.normal1;

    let behind1 = normal1.dot(centroid_b - p1) < 0.0;
    let behind0 = if params.convex1 {
        params.normal0.dot(centroid_b - p1) < 0.0
    } else {
        true
    };
    let behind2 = if params.convex2 {
        params.normal2.dot(centroid_b - p2) < 0.0
    } else {
        true
    };
    if behind1 && behind0 && behind2 {
        return Manifold2d::default();
    }

    let core = chain_core_distance(p1, p2, verts, normals);
    let max_sep = radius_b + speculative;
    if let Some(c) = &core
        && c.dist > max_sep
    {
        return Manifold2d::default();
    }

    let n0 = if params.convex1 {
        params.normal0
    } else {
        normal1
    };
    let n2 = if params.convex2 {
        params.normal2
    } else {
        normal1
    };

    let count = verts.len();
    let mut incident_vertex: Option<usize> = None;
    let mut incident_face: Option<usize> = None;

    const SEPARATION_SLOP: f32 = 0.0005;
    if !behind1
        && let Some(c) = &core
        && c.dist > SEPARATION_SLOP
    {
        match (c.a_vertex, c.b_vertex) {
            (Some(ia), Some(ib)) => {
                // Vertex-vertex collision.
                let normal = (c.pb - c.pa) * (1.0 / c.dist);
                match params.classify(normal) {
                    ChainNormalType::Skip => return Manifold2d::default(),
                    ChainNormalType::Admit => {
                        let face_sep = normal1.dot(c.pb - p1);
                        if face_sep > c.dist - SEPARATION_SLOP {
                            let (ib1, ib2) = incident_edge_for_vertex(verts, normals, normal1, ib);
                            let face_m = clip_chain_pair(
                                tf_a,
                                tf_b,
                                p1,
                                p2,
                                ClipVertex2d {
                                    v: verts[ib1],
                                    id: ib1 as u8,
                                },
                                ClipVertex2d {
                                    v: verts[ib2],
                                    id: ib2 as u8,
                                },
                                normal1,
                                0.0,
                                radius_b,
                                speculative,
                                true,
                                0,
                            );
                            if face_m.point_count == 2 {
                                return face_m;
                            }
                        }
                        let normal_w = tf_a.q.rotate(normal);
                        let wa = local_to_world(tf_a, c.pa);
                        let wb = local_to_world(tf_a, c.pb - normal * radius_b);
                        let mut m = Manifold2d {
                            normal: normal_w,
                            point_count: 1,
                            ..Manifold2d::default()
                        };
                        m.points[0] = make_point(
                            tf_a,
                            tf_b,
                            wa,
                            wb,
                            c.dist - radius_b,
                            FeatureId::new(ia, ib as u8, false),
                        );
                        return m;
                    }
                    ChainNormalType::Snap => {
                        incident_vertex = Some(ib);
                    }
                }
            }
            (Some(_), None) => {
                // Chain vertex vs convex edge: select the edge normal aligned with `pa - pb`.
                let to_a = c.pa - c.pb;
                let ib = if count == 2 {
                    if normals[0].dot(to_a) >= normals[1].dot(to_a) {
                        0
                    } else {
                        1
                    }
                } else {
                    c.b_edge
                };
                let normal_b = normals[ib];
                match params.classify(-normal_b) {
                    ChainNormalType::Skip => return Manifold2d::default(),
                    ChainNormalType::Admit => {
                        let (ib1, ib2) = edge_endpoints(count, ib);
                        let b1 = verts[ib1];
                        let b2 = verts[ib2];
                        let dot1 = normal_b.dot(p1 - b1);
                        let dot2 = normal_b.dot(p2 - b1);
                        if dot1 < dot2 {
                            if n0.dot(normal_b) < normal1.dot(normal_b) {
                                return Manifold2d::default();
                            }
                        } else if n2.dot(normal_b) < normal1.dot(normal_b) {
                            return Manifold2d::default();
                        }
                        return clip_chain_pair(
                            tf_a,
                            tf_b,
                            b1,
                            b2,
                            ClipVertex2d { v: p1, id: 0 },
                            ClipVertex2d { v: p2, id: 1 },
                            normal_b,
                            radius_b,
                            0.0,
                            speculative,
                            false,
                            ib as u8,
                        );
                    }
                    ChainNormalType::Snap => {
                        incident_face = Some(ib);
                    }
                }
            }
            (None, Some(ib)) => {
                incident_vertex = Some(ib);
            }
            (None, None) => {
                // Parallel segment-edge separation: pick deepest vertex on B along `normal1`.
                let mut best_s = f32::INFINITY;
                for (i, &v) in verts.iter().enumerate() {
                    let s = normal1.dot(v - p1);
                    if s < best_s {
                        best_s = s;
                        incident_vertex = Some(i);
                    }
                }
            }
        }
    } else {
        // Integrated SAT: compete segment normal, convex neighbor normals, and admitted B normals.
        let mut edge_sep = f32::INFINITY;
        for (i, &v) in verts.iter().enumerate() {
            let s = normal1.dot(v - p1);
            if s < edge_sep {
                edge_sep = s;
                incident_vertex = Some(i);
            }
        }
        if params.convex1 {
            let mut s0 = f32::INFINITY;
            for &v in verts {
                s0 = min_f32(s0, params.normal0.dot(v - p1));
            }
            if s0 > edge_sep {
                edge_sep = s0;
                incident_vertex = None;
            }
        }
        if params.convex2 {
            let mut s2 = f32::INFINITY;
            for &v in verts {
                s2 = min_f32(s2, params.normal2.dot(v - p2));
            }
            if s2 > edge_sep {
                edge_sep = s2;
                incident_vertex = None;
            }
        }

        let mut poly_sep = f32::NEG_INFINITY;
        let mut ref_face: Option<usize> = None;
        for (i, &n) in normals.iter().enumerate() {
            if params.classify(-n) != ChainNormalType::Admit {
                continue;
            }
            let p = verts[i % count];
            let s = min_f32(n.dot(p1 - p), n.dot(p2 - p));
            if s > poly_sep {
                poly_sep = s;
                ref_face = Some(i);
            }
        }

        if let Some(ia) = ref_face
            && poly_sep > edge_sep
        {
            if poly_sep > max_sep {
                return Manifold2d::default();
            }
            let (ia1, ia2) = edge_endpoints(count, ia);
            let a1 = verts[ia1];
            let a2 = verts[ia2];
            let n = normals[ia];
            let dot1 = n.dot(p1 - a1);
            let dot2 = n.dot(p2 - a1);
            if dot1 < dot2 {
                if n0.dot(n) < normal1.dot(n) {
                    return Manifold2d::default();
                }
            } else if n2.dot(n) < normal1.dot(n) {
                return Manifold2d::default();
            }
            return clip_chain_pair(
                tf_a,
                tf_b,
                a1,
                a2,
                ClipVertex2d { v: p1, id: 0 },
                ClipVertex2d { v: p2, id: 1 },
                n,
                radius_b,
                0.0,
                speculative,
                false,
                ia as u8,
            );
        }

        if incident_vertex.is_none() || edge_sep > max_sep {
            return Manifold2d::default();
        }
    }

    // Segment normal axis: clip incident edge of B against chain segment `[p1, p2]`.
    let (ib1, ib2) = if let Some(face) = incident_face {
        edge_endpoints(count, face)
    } else if let Some(v_idx) = incident_vertex {
        incident_edge_for_vertex(verts, normals, normal1, v_idx)
    } else {
        return Manifold2d::default();
    };
    clip_chain_pair(
        tf_a,
        tf_b,
        p1,
        p2,
        ClipVertex2d {
            v: verts[ib1],
            id: ib1 as u8,
        },
        ClipVertex2d {
            v: verts[ib2],
            id: ib2 as u8,
        },
        normal1,
        0.0,
        radius_b,
        speculative,
        true,
        0,
    )
}

#[inline]
fn edge_endpoints(count: usize, face: usize) -> (usize, usize) {
    if count == 2 {
        if face == 0 { (0, 1) } else { (1, 0) }
    } else {
        (face, (face + 1) % count)
    }
}

#[inline]
fn incident_edge_for_vertex(
    verts: &[Vec2],
    normals: &[Vec2],
    normal1: Vec2,
    v_idx: usize,
) -> (usize, usize) {
    let count = verts.len();
    if count == 2 {
        return (0, 1);
    }
    let i1 = if v_idx > 0 { v_idx - 1 } else { count - 1 };
    let i2 = v_idx;
    if normal1.dot(normals[i1]) < normal1.dot(normals[i2]) {
        (i1, i2)
    } else {
        (i2, (i2 + 1) % count)
    }
}

fn collide_chain_capsule(
    chain: ChainSegment2d,
    tf_a: Transform2,
    cap: Capsule2d,
    tf_b: Transform2,
    speculative: f32,
) -> Manifold2d {
    if (cap.b - cap.a).length_squared() <= 1.0e-10 {
        return collide_chain_circle(
            chain,
            tf_a,
            Circle2d {
                center: (cap.a + cap.b) * 0.5,
                radius: cap.radius,
            },
            tf_b,
            speculative,
        );
    }
    let v0 = world_to_local(tf_a, local_to_world(tf_b, cap.a));
    let v1 = world_to_local(tf_a, local_to_world(tf_b, cap.b));
    let e = v1 - v0;
    let n0 = Vec2::new(e.y, -e.x).normalize_or_zero();
    let verts = [v0, v1];
    let normals = [n0, -n0];
    let centroid = (v0 + v1) * 0.5;
    collide_chain_convex(
        chain,
        tf_a,
        tf_b,
        &verts,
        &normals,
        centroid,
        cap.radius,
        speculative,
    )
}

fn collide_chain_polygon(
    chain: ChainSegment2d,
    tf_a: Transform2,
    poly: &ConvexPolygon2d,
    tf_b: Transform2,
    speculative: f32,
) -> Manifold2d {
    let src_verts = poly.vertices();
    let src_norms = poly.normals();
    let count = src_verts.len();
    if count < 3 {
        return Manifold2d::default();
    }
    let mut verts = [Vec2::ZERO; 8];
    let mut normals = [Vec2::ZERO; 8];
    let mut centroid = Vec2::ZERO;
    for i in 0..count {
        verts[i] = world_to_local(tf_a, local_to_world(tf_b, src_verts[i]));
        normals[i] = tf_a.q.inv_rotate(tf_b.q.rotate(src_norms[i]));
        centroid += verts[i];
    }
    centroid = centroid * (1.0 / (count as f32));
    collide_chain_convex(
        chain,
        tf_a,
        tf_b,
        &verts[..count],
        &normals[..count],
        centroid,
        poly.radius,
        speculative,
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::shape::Box2d;
    use baryx_foundation::math::Rot2;

    #[test]
    fn stacked_boxes_produce_two_point_manifold_with_upward_normal() {
        let floor = Shape2d::Box(Box2d::try_new(Vec2::new(10.0, 0.5)).unwrap());
        let cube = Shape2d::Box(Box2d::try_new(Vec2::new(0.5, 0.5)).unwrap());
        let tf_a = Transform2 {
            p: Vec2::new(0.0, -0.5),
            q: Rot2::IDENTITY,
        };
        let tf_b = Transform2 {
            p: Vec2::new(0.0, 0.49),
            q: Rot2::IDENTITY,
        };
        let m = collide_shapes_2d(&floor, tf_a, &cube, tf_b, 0.02);
        assert_eq!(m.point_count, 2);
        assert!(abs_f32(m.normal.x) < 1.0e-5);
        assert!(abs_f32(m.normal.y - 1.0) < 1.0e-5);
        for pt in m.points() {
            assert!(abs_f32(pt.separation - (-0.01)) < 1.0e-4);
        }
    }

    #[test]
    fn chain_segment_eliminates_internal_vertex_ghost_normal() {
        // Two flat floor segments: (-10,0)->(0,0) and (0,0)->(10,0).
        // Test the second segment with ghost1 = (-10, 0) as a circle approaches vertex (0, 0) from left.
        let seg = Shape2d::ChainSegment(
            ChainSegment2d::try_new(
                Vec2::new(-10.0, 0.0),
                Vec2::new(0.0, 0.0),
                Vec2::new(10.0, 0.0),
                Vec2::new(20.0, 0.0),
            )
            .unwrap(),
        );
        let circle = Shape2d::Circle(Circle2d::try_new(0.5).unwrap());
        let tf_seg = Transform2::default();
        let tf_cir = Transform2 {
            p: Vec2::new(-0.02, 0.495),
            q: Rot2::IDENTITY,
        };
        let m = collide_shapes_2d(&seg, tf_seg, &circle, tf_cir, 0.02);
        assert_eq!(m.point_count, 0, "the preceding edge owns this contact");
        let left = Shape2d::ChainSegment(
            ChainSegment2d::try_new(Vec2::X * -20., Vec2::X * -10., Vec2::ZERO, Vec2::X * 10.)
                .unwrap(),
        );
        let m = collide_shapes_2d(&left, tf_seg, &circle, tf_cir, 0.02);
        assert_eq!(m.point_count, 1);
        assert!(abs_f32(m.points[0].local_anchor_b.perp_dot(m.normal)) < 1e-6);
        // Normal must be clamped strictly upward (0, 1) — zero horizontal snag impulse!
        assert!(abs_f32(m.normal.x) < 1.0e-5);
        assert!(abs_f32(m.normal.y - 1.0) < 1.0e-5);
    }

    #[test]
    fn rotated_box_on_segment_and_long_crossing_capsules_and_convex_chain_corner() {
        // 1. 45-degree rotated box resting on horizontal Segment2d must get vertical upward normal.
        let floor = Shape2d::Segment(
            Segment2d::try_new(Vec2::new(-10.0, 0.0), Vec2::new(10.0, 0.0)).unwrap(),
        );
        let box_s = Shape2d::Box(Box2d::try_new(Vec2::new(0.5, 0.5)).unwrap());
        let tf_box = Transform2 {
            p: Vec2::new(0.0, sqrt_f32(0.5) - 0.01),
            q: Rot2::from_radians(core::f32::consts::FRAC_PI_4),
        };
        let m = collide_shapes_2d(&floor, Transform2::default(), &box_s, tf_box, 0.02);
        assert_eq!(m.point_count, 1);
        assert!(
            abs_f32(m.normal.x) < 1.0e-4,
            "expected vertical normal, got {:?}",
            m.normal
        );
        assert!(abs_f32(m.normal.y - 1.0) < 1.0e-4);

        // 2. Long shallowly crossing segments `(-64,0)-(64,0)` vs `(-64,-1/64)-(64,1/64)` must find
        // exact intersection `(0, 0)` without `a*e - b*b` cancellation.
        let (pa, pb) = closest_points_segments_2d(
            Vec2::new(-64.0, 0.0),
            Vec2::new(64.0, 0.0),
            Vec2::new(-64.0, -1.0 / 64.0),
            Vec2::new(64.0, 1.0 / 64.0),
        );
        assert!((pa - Vec2::ZERO).length() < 1.0e-4);
        assert!((pb - Vec2::ZERO).length() < 1.0e-4);

        // 3. Parallel horizontal capsules emit 2 symmetric contact points.
        let cap_a = Shape2d::Capsule(
            Capsule2d::try_from_segment(Vec2::new(-1.0, 0.0), Vec2::new(1.0, 0.0), 0.25).unwrap(),
        );
        let cap_b = Shape2d::Capsule(
            Capsule2d::try_from_segment(Vec2::new(-1.0, 0.0), Vec2::new(1.0, 0.0), 0.25).unwrap(),
        );
        let mc = collide_shapes_2d(
            &cap_a,
            Transform2::default(),
            &cap_b,
            Transform2 {
                p: Vec2::new(0.0, 0.49),
                q: Rot2::IDENTITY,
            },
            0.02,
        );
        assert_eq!(mc.point_count, 2);

        // 4. Convex chain corner skips normals belonging to the neighboring slope.
        let roof_right = Shape2d::ChainSegment(
            ChainSegment2d::try_new(
                Vec2::new(-10.0, -10.0),
                Vec2::new(0.0, 0.0),
                Vec2::new(10.0, 0.0),
                Vec2::new(20.0, 0.0),
            )
            .unwrap(),
        );
        let circle = Shape2d::Circle(Circle2d::try_new(0.5).unwrap());
        let on_left_slope = Transform2 {
            p: Vec2::new(-0.4, 0.25),
            q: Rot2::IDENTITY,
        };
        let skipped = collide_shapes_2d(
            &roof_right,
            Transform2::default(),
            &circle,
            on_left_slope,
            0.02,
        );
        assert_eq!(
            skipped.point_count, 0,
            "contact outside convex Voronoi cone must be skipped"
        );
    }

    #[test]
    fn snapped_circle_support_has_no_tangential_offset() {
        // The short adjacent edge lies inside the flat-turn tolerance.
        let chain = ChainSegment2d::try_new(
            Vec2::new(-0.001, -0.000008),
            Vec2::ZERO,
            Vec2::X,
            Vec2::X * 2.,
        )
        .unwrap();
        let tf = Transform2 {
            p: Vec2::new(-0.002, 0.495),
            ..Default::default()
        };
        let m = collide_chain_circle(
            chain,
            Transform2::default(),
            Circle2d::try_new(0.5).unwrap(),
            tf,
            0.,
        );
        assert_eq!(m.point_count, 1);
        assert_eq!(m.normal, Vec2::Y);
        assert_eq!(m.points[0].local_anchor_b, -Vec2::Y * 0.5);
        assert!((m.points[0].separation + 0.005).abs() < 1e-6);
    }

    #[test]
    fn skew_capsules_use_only_the_shared_interval() {
        let tf = Transform2::default();
        let flat = Capsule2d::try_from_segment(Vec2::ZERO, Vec2::X, 0.1).unwrap();
        let segment = Segment2d::try_new(flat.a, flat.b).unwrap();
        for y in [0.3, 0.19] {
            let long = Capsule2d::try_from_segment(Vec2::new(0., y), Vec2::new(100., y - 0.8), 0.1)
                .unwrap();
            assert_eq!(
                collide_segment_capsule(segment, tf, long, tf, 0.).point_count,
                0
            );
            let m = collide_capsules(flat, tf, long, tf, 0.);
            if y > 0.2 {
                assert_eq!(m.point_count, 0);
            } else {
                assert_eq!(m.point_count, 2);
                assert_eq!(m.normal, Vec2::Y);
                assert!(m.points().iter().all(|p| p.separation > -0.02));
            }
        }
    }

    #[test]
    fn crossing_capsules_choose_shortest_escape_independent_of_endpoint_order() {
        let tf = Transform2::default();
        let cap = |a, b| Capsule2d::try_from_segment(a, b, 0.1).unwrap();
        for sign in [-1., 1.] {
            let a = cap(Vec2::X * sign * 3., Vec2::X * -sign * 3.);
            for (lo, hi) in [(-0.25, 2.), (2., -0.25)] {
                let b = cap(Vec2::Y * lo, Vec2::Y * hi);
                for (x, y, n) in [(a, b, Vec2::Y), (b, a, -Vec2::Y)] {
                    let m = collide_capsules(x, tf, y, tf, 0.);
                    assert_eq!(m.normal, n);
                    assert!((m.points[0].separation + 0.45).abs() < 1e-6);
                }
            }
        }
    }

    #[test]
    fn sharp_diagonal_corners_use_euclidean_gap() {
        let b = Box2d::try_new(Vec2::splat(0.5)).unwrap();
        let tf = Transform2 {
            p: Vec2::new(1.03, 1.04),
            ..Default::default()
        };
        for shape in [Shape2d::Box(b), Shape2d::Polygon(b.to_polygon())] {
            let contacts =
                |margin| collide_shapes_2d(&shape, Transform2::default(), &shape, tf, margin);
            assert_eq!(contacts(0.049).point_count, 0);
            let m = contacts(0.051);
            assert_eq!(m.point_count, 1);
            assert!((m.normal - Vec2::new(0.6, 0.8)).length() < 1e-5);
            assert!((m.points[0].separation - 0.05).abs() < 1e-6);
        }
    }
}
