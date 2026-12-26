//! One-sided `ChainSegment2d` ghost-vertex filtering and convex-vs-chain manifold builders.

use baryx_foundation::math::{Transform2, Vec2, min_f32, sqrt_f32};

use crate::shape::{Capsule2d, ChainSegment2d, Circle2d, ConvexPolygon2d, Segment2d};

use super::polygon::{ClipVertex2d, SIDE_CLIP_TOL, clip_segment_to_line};
use super::primitives::{closest_points_segments_2d_params, collide_segment_circle};
use super::{FeatureId, Manifold2d, ManifoldPoint2d, local_to_world, make_point, world_to_local};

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

pub(super) fn collide_chain_circle(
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

pub(super) fn collide_chain_capsule(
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

pub(super) fn collide_chain_polygon(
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
