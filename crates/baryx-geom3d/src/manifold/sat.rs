use super::{
    capsule::closest_segments,
    poly::{AXES, Core, Edge, Poly},
    types::{FeatureId3d, Manifold3d, ManifoldPoint3d, PARALLEL_EDGE_SIN_SQ, edge_axis_bias},
};
use crate::{
    Box3d,
    hull::{BOX_FACES, box_vertex},
    precision::{sqrt, unit, wide},
    unit_or, world,
};
use baryx_foundation::{
    math::{Mat3, Quat, Transform3, Vec3, abs_f32, max_f32, min_f32},
    simd::{Simd, SimdDispatch, SimdLevel, SimdMode, dispatch_simd},
};

#[derive(Clone, Copy)]
pub(super) struct FaceAxis {
    pub(super) index: usize,
    pub(super) n: Vec3,
    pub(super) gap: f32,
}
pub(super) fn face_axis(a: Poly<'_>, b: Poly<'_>, limit: f32) -> Option<FaceAxis> {
    let mut best = FaceAxis {
        index: 0,
        n: Vec3::ZERO,
        gap: f32::NEG_INFINITY,
    };
    let (center, r) = b.ball();
    for i in 0..a.face_count() {
        let n = a.normal(i);
        let p = a.vertex(i, 0);
        // Scale ball-prune slack with geometry extent so large hulls never false-prune.
        let slack = 1.0e-6 + 1.0e-4 * ((center - p).length() + r);
        if (center - p).dot(n) - r < best.gap - slack {
            continue;
        }
        let gap = (b.support(-n) - p).dot(n);
        if gap > limit {
            return None;
        }
        if gap > best.gap {
            best = FaceAxis { index: i, n, gap }
        }
    }
    Some(best)
}
#[derive(Clone, Copy, Default)]
struct Clip {
    p: Vec3,
    in_edge: u8,
    out_edge: u8,
}
pub(super) fn clip_faces<const N: usize>(
    a: Poly<'_>,
    b: Poly<'_>,
    face: FaceAxis,
    limit: f32,
) -> Manifold3d {
    let FaceAxis { index, n, .. } = face;
    let incident = b.find_incident_face(n);
    // Convex polygon intersection has at most the sum of the two vertex counts.
    let mut buffers = [[Clip::default(); N]; 2];
    let mut count = b.sides(incident);
    for (j, c) in buffers[0][..count].iter_mut().enumerate() {
        let prev_e = b.face_edge_id(incident, (j + count - 1) % count);
        let cur_e = b.face_edge_id(incident, j);
        *c = Clip {
            p: b.vertex(incident, j),
            in_edge: 0x80 | prev_e,
            out_edge: 0x80 | cur_e,
        }
    }
    let mut src = 0;
    let sides = a.sides(index);
    for i in 0..sides {
        if count == 0 {
            break;
        }
        let p = a.vertex(index, i);
        let side = (a.vertex(index, (i + 1) % sides) - p)
            .cross(n)
            .normalize_or_zero();
        let ref_tag = a.face_edge_id(index, i);
        let mut prev = buffers[src][count - 1];
        let mut x = side.dot(prev.p - p);
        let mut len = 0;
        for j in 0..count {
            let cur = buffers[src][j];
            let y = side.dot(cur.p - p);
            let crossing = (x < 0.0 && y > 0.0) || (x > 0.0 && y < 0.0);
            // The exact intersection fits seven vertices. Keep the larger
            // scratch fallback for a numerically degenerate clipped polygon.
            if N == 8 && len + usize::from(crossing) + usize::from(y <= 0.) > N {
                return clip_faces::<64>(a, b, face, limit);
            }
            if crossing && len < N {
                let poly_edge = prev.out_edge;
                let (in_edge, out_edge) = if x < 0.0 {
                    (poly_edge, ref_tag)
                } else {
                    (ref_tag, poly_edge)
                };
                buffers[1 - src][len] = Clip {
                    p: prev.p + (cur.p - prev.p) * (x / (x - y)),
                    in_edge,
                    out_edge,
                };
                len += 1
            }
            if y <= 0.0 && len < N {
                let mut kept = cur;
                if x > 0.0 && y == 0.0 {
                    kept.in_edge = ref_tag;
                }
                buffers[1 - src][len] = kept;
                len += 1
            }
            prev = cur;
            x = y;
        }
        src = 1 - src;
        count = len
    }
    let mut m = Manifold3d::with_normal(n);
    let origin = a.vertex(index, 0);
    let mut valid = 0;
    let mut deepest = 0;
    let mut min_gap = f32::MAX;
    for i in 0..count {
        let c = buffers[src][i];
        let gap = n.dot(c.p - origin);
        if gap <= limit + a.margin() + b.margin() {
            buffers[src][valid] = c;
            if gap < min_gap {
                deepest = valid;
                min_gap = gap
            }
            valid += 1;
        }
    }
    let polygon = &mut buffers[src][..valid];
    if valid > 4 {
        polygon.rotate_left(deepest);
        // For a fixed diagonal, the two maximum-area triangles are independent.
        // Polygon order partitions the candidates into its two open half-planes.
        let mut best = -1.0;
        let mut quad = [Clip::default(); 4];
        for k in 2..valid - 1 {
            let side = n.cross(polygon[k].p - polygon[0].p);
            let farthest = |arc: &[Clip]| {
                let mut pick = arc[0];
                let mut height = -1.0;
                for &c in arc {
                    let h = abs_f32(side.dot(c.p - polygon[0].p));
                    if h > height {
                        height = h;
                        pick = c
                    }
                }
                (pick, height)
            };
            let (x, hx) = farthest(&polygon[1..k]);
            let (y, hy) = farthest(&polygon[k + 1..]);
            if hx + hy > best {
                best = hx + hy;
                quad = [polygon[0], x, polygon[k], y]
            }
        }
        polygon[..4].copy_from_slice(&quad);
    }
    for c in &polygon[..valid.min(4)] {
        let gap = n.dot(c.p - origin);
        let (lo, hi) = if c.in_edge <= c.out_edge {
            (c.in_edge, c.out_edge)
        } else {
            (c.out_edge, c.in_edge)
        };
        let id = FeatureId3d::new(2, lo, hi, false);
        m.add(
            a.tf,
            b.tf,
            c.p + n * (a.margin() - gap),
            c.p - n * b.margin(),
            id,
            limit,
        )
    }
    m
}
// A direction belongs to an edge's Gauss arc exactly when it lies between its
// two outward normals in the plane perpendicular to the edge.
pub(super) fn on_arc(e: Edge, n: Vec3) -> bool {
    let [u, v] = e.normals;
    if u == -v {
        return (e.line[1] - e.line[0]).cross(u).dot(n) > 0.0;
    }
    let axis = u.cross(v);
    u.cross(n).dot(axis) > 0.0 && n.cross(v).dot(axis) > 0.0
}
#[derive(Clone, Copy)]
pub(super) struct EdgeAxis {
    pub(super) gap: f32,
    pub(super) n: Vec3,
    pub(super) a: Edge,
    pub(super) b: Edge,
}
// For box SAT the first endpoint alone decides a cross-axis gap. Materialize
// both complete edges only for the winning axis. Keep the exact endpoint,
// transform, cross product and tie order used by the general projection.
#[inline]
pub(super) fn box_witness(t: Transform3, h: Vec3, axis: usize, n: Vec3) -> (Vec3, usize) {
    let d = t.q.inv_rotate(n);
    let c = [d.x, d.y, d.z];
    let j = (axis + 1) % 3;
    let k = (axis + 2) % 3;
    let u = usize::from(c[j] > 0.);
    let v = usize::from(c[k] > 0.);
    let p = world(t, box_vertex(h, (u << j) | (v << k)));
    (p, 4 * axis + u + 2 * v)
}
pub(super) fn box_axes(a: Poly<'_>, b: Poly<'_>, mut highest: f32) -> Option<EdgeAxis> {
    let (Core::Box(x), Core::Box(y)) = (a.core, b.core) else {
        return None;
    };
    let axes = AXES.map(|v| b.tf.q.rotate(v));
    let mut winner = None;
    for (i, v) in AXES.into_iter().enumerate() {
        let u = a.tf.q.rotate(v);
        for (j, w) in axes.into_iter().enumerate() {
            let cross = u.cross(w);
            let mut n = if cross.length_squared() < 1.0e-3 {
                unit(wide(u).cross(wide(w)))
            } else {
                cross.normalize_or_zero()
            };
            if n == Vec3::ZERO {
                continue;
            }
            if (b.tf.p - a.tf.p).dot(n) < 0. {
                n = -n;
            }
            let (p, ea) = box_witness(a.tf, x.half_extents, i, n);
            let (q, eb) = box_witness(b.tf, y.half_extents, j, -n);
            let gap = if cross.length_squared() <= PARALLEL_EDGE_SIN_SQ {
                let axis = wide(u).cross(wide(w)).normalize_or_zero();
                a.gap(b, if wide(n).dot(axis) < 0. { -axis } else { axis }) as f32
            } else {
                (q - p).dot(n)
            };
            if gap > highest {
                highest = gap;
                winner = Some((n, ea, eb));
            }
        }
    }
    let (n, i, j) = winner?;
    Some(EdgeAxis {
        gap: highest,
        n,
        a: a.edge(i)?,
        b: b.edge(j)?,
    })
}
// Pack B once per pair. Both great-circle straddles are tested in parallel, then
// surviving arcs are examined in increasing edge order regardless of SIMD width.
struct EdgeQuery<'a, const CAP: usize> {
    a: Poly<'a>,
    b: Poly<'a>,
    threshold: f32,
}
struct Directions<const CAP: usize>([[f32; CAP]; 3]);
impl<const CAP: usize> Directions<CAP> {
    fn set(&mut self, i: usize, d: Vec3) {
        self.0[0][i] = d.x;
        self.0[1][i] = d.y;
        self.0[2][i] = d.z
    }
    #[inline(always)]
    fn dot<S: Simd>(&self, s: S, i: usize, d: Vec3) -> S::F32s {
        let x = s.mul(s.load_f32s(&self.0[0][i..]), s.splat_f32(d.x));
        let y = s.mul(s.load_f32s(&self.0[1][i..]), s.splat_f32(d.y));
        let z = s.mul(s.load_f32s(&self.0[2][i..]), s.splat_f32(d.z));
        s.add(s.add(x, y), z)
    }
}
impl<const CAP: usize> SimdDispatch for EdgeQuery<'_, CAP> {
    type Output = Option<EdgeAxis>;
    #[inline(always)]
    fn call<S: Simd>(self, s: S) -> Self::Output {
        let mut edges = [Edge::default(); CAP];
        let mut count = 0;
        let [mut dirs, mut left, mut right] = core::array::from_fn(|_| Directions([[0.0; CAP]; 3]));
        for edge in self.b.edges() {
            if count >= CAP {
                break;
            }
            edges[count] = edge;
            dirs.set(count, edge.line[1] - edge.line[0]);
            left.set(count, edge.normals[0]);
            right.set(count, edge.normals[1]);
            count += 1;
        }
        let mut best = None;
        let mut highest = self.threshold;
        let zero = s.splat_f32(0.0);
        for ea in self.a.edges() {
            let u = ea.line[1] - ea.line[0];
            for i in (0..count).step_by(S::LANES) {
                let x = s.mul(dirs.dot(s, i, ea.normals[0]), dirs.dot(s, i, ea.normals[1]));
                let y = s.mul(left.dot(s, i, u), right.dot(s, i, u));
                let mut hits = s.bitmask(s.mask_and(s.cmp_lt(x, zero), s.cmp_lt(y, zero)));
                while hits != 0 {
                    let eb = edges[i + hits.trailing_zeros() as usize];
                    hits &= hits - 1;
                    let v = eb.line[1] - eb.line[0];
                    let cross = u.cross(v);
                    let uv2 = u.length_squared() * v.length_squared();
                    let mut n = if cross.length_squared() < 1.0e-3 * uv2 {
                        unit(wide(u).cross(wide(v)))
                    } else {
                        cross.normalize_or_zero()
                    };
                    if n == Vec3::ZERO {
                        continue;
                    }
                    if !on_arc(ea, n) {
                        n = -n
                    }
                    if on_arc(ea, n) && on_arc(eb, -n) {
                        let gap = if cross.length_squared() <= PARALLEL_EDGE_SIN_SQ * uv2 {
                            let axis = wide(u).cross(wide(v)).normalize_or_zero();
                            self.a
                                .gap(self.b, if wide(n).dot(axis) < 0. { -axis } else { axis })
                                as f32
                        } else {
                            (eb.line[0] - ea.line[0]).dot(n)
                        };
                        if gap > highest {
                            highest = gap;
                            best = Some(EdgeAxis {
                                gap,
                                n,
                                a: ea,
                                b: eb,
                            })
                        }
                    }
                }
            }
        }
        best
    }
}
// Local coordinates on the reference face, with signed normal distance.
// Each point carries its two supporting clipping planes for warm starting.
#[derive(Clone, Copy, Default)]
struct Clip2d {
    uv: [f32; 2],
    depth: f32,
    planes: u8,
}
pub(super) fn coords(v: Vec3) -> [f32; 3] {
    [v.x, v.y, v.z]
}

fn box_face(
    a: Box3d,
    ta: Transform3,
    b: Box3d,
    face: usize,
    limit: f32,
    t_ab: Vec3,
    r_ab: Mat3,
) -> Option<(Manifold3d, usize)> {
    let k = face / 2;
    let i = (k + 1) % 3;
    let j = (k + 2) % 3;
    let sign = if face & 1 == 0 { -1. } else { 1. };
    let h = coords(a.half_extents);
    let ta_mat = if ta.q == Quat::IDENTITY {
        Mat3::IDENTITY
    } else {
        Mat3::from_quat(ta.q)
    };
    let ta_cols = [ta_mat.x_axis, ta_mat.y_axis, ta_mat.z_axis];
    let n = ta_cols[k] * sign;
    let r_cols = [
        coords(r_ab.x_axis),
        coords(r_ab.y_axis),
        coords(r_ab.z_axis),
    ];
    let d = [
        sign * r_cols[0][k],
        sign * r_cols[1][k],
        sign * r_cols[2][k],
    ];
    let mut l = 0;
    for m in 1..3 {
        if abs_f32(d[m]) > abs_f32(d[l]) {
            l = m;
        }
    }
    let incident = 2 * l + usize::from(d[l] < 0.);
    let mut bufs = [[Clip2d::default(); 8]; 2];
    let mut src = 0usize;
    for (m, &id) in BOX_FACES[incident].iter().enumerate() {
        let p = coords(t_ab + r_ab.mul_vec3(box_vertex(b.half_extents, id)));
        bufs[0][m] = Clip2d {
            uv: [p[i], p[j]],
            depth: p[k] * sign - h[k],
            planes: (1 << m) | (1 << ((m + 3) % 4)),
        };
    }
    let mut count = 4;
    for (side, (axis, slope, bound)) in
        [(0, -1., h[i]), (0, 1., h[i]), (1, -1., h[j]), (1, 1., h[j])]
            .into_iter()
            .enumerate()
    {
        if count == 0 {
            return None;
        }
        let dst = src ^ 1;
        let mut prev = bufs[src][count - 1];
        let mut x = slope * prev.uv[axis] - bound;
        let mut len = 0;
        for m in 0..count {
            let cur = bufs[src][m];
            let y = slope * cur.uv[axis] - bound;
            if (x < 0. && y > 0.) || (x > 0. && y < 0.) {
                let t = x / (x - y);
                let mix = |u: f32, v: f32| u + (v - u) * t;
                let mut uv = [mix(prev.uv[0], cur.uv[0]), mix(prev.uv[1], cur.uv[1])];
                uv[axis] = slope * bound;
                *bufs[dst].get_mut(len)? = Clip2d {
                    uv,
                    depth: mix(prev.depth, cur.depth),
                    planes: (prev.planes & cur.planes) | (16 << side),
                };
                len += 1;
            }
            if y <= 0. {
                *bufs[dst].get_mut(len)? = cur;
                len += 1;
            }
            prev = cur;
            x = y;
        }
        src = dst;
        count = len;
    }
    let r_ab_t = r_ab.transpose();
    let mut out = Manifold3d::with_normal(n);
    for p in &bufs[src][..count] {
        if p.depth > limit {
            continue;
        }
        let mut r = [0.; 3];
        r[i] = p.uv[0];
        r[j] = p.uv[1];
        r[k] = sign * h[k];
        let local_a = Vec3::new(r[0], r[1], r[2]);
        let mut b_in_a = r;
        b_in_a[k] = sign * (h[k] + p.depth);
        let local_b = r_ab_t.mul_vec3(Vec3::new(b_in_a[0], b_in_a[1], b_in_a[2]) - t_ab);
        let offset = ta_mat.mul_vec3(local_a);
        let point = ta.p + (offset + n * (p.depth * 0.5));
        if !local_b.is_finite() || !point.is_finite() || !p.depth.is_finite() {
            return None;
        }
        out.insert(ManifoldPoint3d {
            subshape_a: 0,
            subshape_b: 0,
            local_anchor_a: local_a,
            local_anchor_b: local_b,
            point,
            separation: p.depth + 0.,
            normal_impulse: 0.,
            feature_id: FeatureId3d::new(1, (face * 8 + incident) as u8, p.planes, false),
        });
    }
    (out.point_count != 0).then_some((out, incident))
}

// Coincident edges can exchange clipping planes under arbitrarily small rotations.
// Assign IDs only after reduction and reference swapping, without reordering witnesses.
fn box_corners(patch: &mut Manifold3d, face_a: usize, face_b: usize) {
    if patch.point_count != 4 {
        return;
    }
    // If the entire A face lies inside B, the four surviving vertices
    // belong to A. Keep their own domain when callers reverse the pair.
    let from_a = patch.points.iter().all(|p| {
        let planes = p.feature_id.0 as u8;
        if p.feature_id.0 >> 31 == 0 {
            planes & 0x0f == 0
        } else {
            planes & 0xf0 == 0
        }
    });
    // The face fixes one vertex bit. The two remaining signs identify the
    // incident vertex independently of yaw and SAT reference selection.
    let face = if from_a { face_a } else { face_b };
    let i = (face / 2 + 1) % 3;
    let j = (i + 1) % 3;
    let uv = patch.points.map(|p| {
        let v = coords(if from_a {
            p.local_anchor_a
        } else {
            p.local_anchor_b
        });
        [v[i], v[j]]
    });
    let mut corners = uv.map(|[u, v]| u8::from(u > 0.) | (u8::from(v > 0.) << 1));
    if corners.iter().fold(0u8, |mask, c| mask | (1 << c)) != 0xf {
        // Clipping may leave multiple witnesses nearest the same B vertex.
        // Match the whole quad to the four normalized face corners by least
        // squared distance. Opposite corners have opposite scores, so only
        // the six choices of the first diagonal need to be considered.
        let mut best = f32::NEG_INFINITY;
        for (a, b, c, d) in [
            (0, 1, 2, 3),
            (0, 2, 1, 3),
            (0, 3, 1, 2),
            (2, 3, 0, 1),
            (1, 3, 0, 2),
            (1, 2, 0, 3),
        ] {
            let plus = (uv[a][0] - uv[b][0]) + (uv[a][1] - uv[b][1]);
            let minus = (uv[c][0] - uv[d][0]) - (uv[c][1] - uv[d][1]);
            let score = abs_f32(plus) + abs_f32(minus);
            if score > best {
                best = score;
                corners[a] = if plus > 0. { 3 } else { 0 };
                corners[b] = corners[a] ^ 3;
                corners[c] = if minus > 0. { 1 } else { 2 };
                corners[d] = corners[c] ^ 3;
            }
        }
    }
    let domain = if from_a { 0xe0 } else { 0xf0 };
    for (p, c) in patch.points.iter_mut().zip(corners) {
        p.feature_id = FeatureId3d::new(1, (8 * face_a + face_b) as u8, domain | c, false);
    }
}

// Relative-frame OBB SAT. Expanded radii only permit conservative early
// rejection. Rank axes by their unpadded, normalized physical separation.
pub(super) fn collide_boxes_3d(
    a: Box3d,
    ta: Transform3,
    b: Box3d,
    tb: Transform3,
    limit: f32,
) -> Manifold3d {
    let ha = coords(a.half_extents);
    let hb = coords(b.half_extents);
    let delta = tb.p - ta.p;
    let t_vec = if ta.q == Quat::IDENTITY {
        delta
    } else {
        ta.q.inv_rotate(delta)
    };
    let t = coords(t_vec);
    let r_mat = if ta.q == tb.q {
        Mat3::IDENTITY
    } else {
        Mat3::from_quat(ta.q.conjugate() * tb.q)
    };
    let r = [
        coords(r_mat.x_axis),
        coords(r_mat.y_axis),
        coords(r_mat.z_axis),
    ];
    let ar = r.map(|col| col.map(abs_f32));
    let mut best = f32::NEG_INFINITY;
    let mut face = 0;
    for i in 0..3 {
        let gap = abs_f32(t[i]) - ha[i] - (hb[0] * ar[0][i] + hb[1] * ar[1][i] + hb[2] * ar[2][i]);
        if gap > limit {
            return Manifold3d::default();
        }
        if gap > best {
            best = gap;
            face = 2 * i + usize::from(t[i] > 0.);
        }
    }
    let mut d_b = [0.0_f32; 3];
    for j in 0..3 {
        let d = t[0] * r[j][0] + t[1] * r[j][1] + t[2] * r[j][2];
        d_b[j] = d;
        let gap = abs_f32(d) - hb[j] - (ha[0] * ar[j][0] + ha[1] * ar[j][1] + ha[2] * ar[j][2]);
        if gap > limit {
            return Manifold3d::default();
        }
        if gap > best + 1e-6 {
            best = gap;
            face = 6 + 2 * j + usize::from(d < 0.);
        }
    }
    let pa = Poly {
        core: Core::Box(a),
        tf: ta,
        mode: SimdMode::Scalar4,
        extra_margin: 0.0,
    };
    let pb = Poly {
        core: Core::Box(b),
        tf: tb,
        mode: SimdMode::Scalar4,
        extra_margin: 0.0,
    };
    let mut edge = None;
    let edge_bias = edge_axis_bias(a.half_extents.length(), b.half_extents.length());
    let strong_edge_threshold = min_f32(best + edge_bias, limit);
    let mut highest = min_f32(best + 1e-5, limit);
    let q_norm_sq = |q: Quat| q.x * q.x + q.y * q.y + q.z * q.z + q.w * q.w;
    let unit_quats =
        abs_f32(q_norm_sq(ta.q) - 1.0) <= 1e-5 && abs_f32(q_norm_sq(tb.q) - 1.0) <= 1e-5;
    let t_abs = [abs_f32(t[0]), abs_f32(t[1]), abs_f32(t[2])];
    let t_hb_base = t_abs[0] + t_abs[1] + t_abs[2] + hb[0] + hb[1] + hb[2] + 1.0;
    let limit_sq = limit * limit;
    for i in 0..3 {
        let u = (i + 1) % 3;
        let v = (i + 2) % 3;
        let slack = 2.0e-5 * (t_hb_base + ha[u] + ha[v]);
        let ha_min_uv = min_f32(ha[u], ha[v]);
        let t_uv_sq = t[u] * t[u] + t[v] * t[v];
        for j in 0..3 {
            let s = (j + 1) % 3;
            let l = (j + 2) % 3;
            let len2 = r[j][u] * r[j][u] + r[j][v] * r[j][v];
            // Near parallel edges amplify basis roundoff. Reproject those
            // candidate axes in f64 before rejecting or ranking.
            let gap = if len2 < 1e-3 {
                // When len2 <= PARALLEL_EDGE_SIN_SQ, the f64 path can only return
                // Empty if gap > limit (otherwise it always skips contact ranking).
                // For PARALLEL_EDGE_SIN_SQ < len2 < 1e-3, it only affects the result
                // if gap > highest (since highest <= limit).
                // Prove gap(n) <= cap for all unit n perpendicular to A's axis i
                // via two complementary lower bounds on support_B(n):
                //  1. Inscribed-circle bound (handles arbitrary rotations around axis i),
                //  2. Axis-dominant reverse-triangle bound (handles high-aspect slabs/floors).
                if unit_quats {
                    let cap = if len2 <= PARALLEL_EDGE_SIN_SQ {
                        limit
                    } else {
                        highest
                    };
                    let rad = ha_min_uv + min_f32(hb[s], hb[l]) * 0.9994 + cap - slack;
                    if rad >= 0.0 && t_uv_sq <= rad * rad {
                        continue;
                    }
                    let mut bu = 0.0_f32;
                    let mut bv = 0.0_f32;
                    for m in [s, l] {
                        let a_m = ar[m][u];
                        let b_m = ar[m][v];
                        if a_m > b_m {
                            bu += hb[m] * a_m;
                            bv -= hb[m] * b_m;
                        } else if b_m > a_m {
                            bu -= hb[m] * a_m;
                            bv += hb[m] * b_m;
                        }
                    }
                    let gu_raw = t_abs[u] - ha[u] - bu + slack;
                    let gv_raw = t_abs[v] - ha[v] - bv + slack;
                    let proven = if cap >= 0.0 {
                        let gu = max_f32(0.0, gu_raw);
                        let gv = max_f32(0.0, gv_raw);
                        gu * gu + gv * gv <= cap * cap
                    } else {
                        gu_raw <= cap && gv_raw <= cap
                    };
                    if proven {
                        continue;
                    }
                }
                let axis = crate::precision::rotate(ta.q, wide(AXES[i]))
                    .cross(crate::precision::rotate(tb.q, wide(AXES[j])));
                let norm = sqrt(axis.length_squared());
                if norm == 0.0 {
                    continue;
                }
                let n = axis * (1.0 / norm);
                let gap = wide(delta).dot(n).abs() - pa.support_height(n) - pb.support_height(n);
                if gap > f64::from(limit) {
                    return Manifold3d::default();
                }
                // Keep noisy directions out of contact ranking only after testing separation.
                if len2 <= PARALLEL_EDGE_SIN_SQ {
                    continue;
                }
                gap as f32
            } else {
                let dist = abs_f32(t[v] * r[j][u] - t[u] * r[j][v]);
                let raw_ar = dist
                    - (ha[u] * ar[j][v] + ha[v] * ar[j][u] + hb[s] * ar[l][i] + hb[l] * ar[s][i]);
                // Defer sqrt_f32 and division unless raw_ar can exceed limit * len or beat highest.
                if raw_ar <= 0.0 {
                    if highest >= 0.0 || raw_ar * raw_ar > highest * highest * len2 * (1.0 + 1.0e-5)
                    {
                        continue;
                    }
                } else {
                    let raw_sq = raw_ar * raw_ar;
                    if raw_sq > limit_sq * len2 * (1.0 + 1.0e-5) {
                        return Manifold3d::default();
                    }
                    if highest > 0.0 && raw_sq < highest * highest * len2 * (1.0 - 1.0e-5) {
                        continue;
                    }
                }
                let len = baryx_foundation::math::sqrt_f32(len2);
                raw_ar / len
            };
            if gap > limit {
                return Manifold3d::default();
            }
            if gap > highest {
                highest = gap;
                edge = Some((i, j, gap));
            }
        }
    }
    let emit_edge = |i: usize, j: usize| -> Option<Manifold3d> {
        let mut n = unit(wide(ta.q.rotate(AXES[i])).cross(wide(tb.q.rotate(AXES[j]))));
        if n == Vec3::ZERO {
            return Some(Manifold3d::default());
        }
        if n.dot(delta) < 0. {
            n = -n;
        }
        let (_, ea) = box_witness(ta, a.half_extents, i, n);
        let (_, eb) = box_witness(tb, b.half_extents, j, -n);
        if let (Some(x), Some(y)) = (pa.edge(ea), pb.edge(eb)) {
            let (x, y) = closest_segments(x.line, y.line);
            let mut patch = Manifold3d::with_normal(n);
            patch.add(
                ta,
                tb,
                x,
                y,
                FeatureId3d::new(3, ea as u8, eb as u8, false),
                limit,
            );
            return Some(patch);
        }
        None
    };
    if let Some((i, j, edge_gap)) = edge
        && edge_gap > strong_edge_threshold
        && let Some(patch) = emit_edge(i, j)
    {
        return patch;
    }
    let patch = if face < 6 {
        box_face(a, ta, b, face, limit, t_vec, r_mat)
    } else {
        box_face(
            b,
            tb,
            a,
            face - 6,
            limit,
            Vec3::new(-d_b[0], -d_b[1], -d_b[2]),
            r_mat.transpose(),
        )
    };
    // Degenerate clips and speculative corner distances retain the edge witness
    // (when an edge axis beat the face axis) or the full segment oracle instead
    // of manufacturing a bogus face contact.
    let Some((mut patch, incident)) = patch else {
        if let Some((i, j, _)) = edge
            && let Some(patch) = emit_edge(i, j)
            && patch.point_count != 0
        {
            return patch;
        }
        return polys(pa, pb, limit);
    };
    if face < 6 {
        box_corners(&mut patch, face, incident);
    } else {
        patch = patch.flip();
        box_corners(&mut patch, incident, face - 6);
    }
    patch
}
pub(super) fn polys(a: Poly<'_>, b: Poly<'_>, limit: f32) -> Manifold3d {
    if matches!((a.core, b.core), (Core::Box(_), Core::Box(_))) {
        // Four initial vertices, at most two outputs per input for each of
        // four planes. This bound also covers roundoff at degenerate corners.
        poly_sat::<64>(a, b, limit, box_axes)
    } else if matches!(b.core, Core::Triangle(..)) {
        // Three triangle edges fit in one padded SIMD packet. Avoid clearing
        // a full hull's scratch buffers for every candidate triangle.
        let edges = |a: Poly<'_>, b, threshold| {
            dispatch_simd(
                SimdLevel::resolve(a.mode),
                EdgeQuery::<8> { a, b, threshold },
            )
        };
        if matches!(a.core, Core::Box(_)) {
            poly_sat::<64>(a, b, limit, edges)
        } else {
            poly_sat::<256>(a, b, limit, edges)
        }
    } else {
        poly_sat::<256>(a, b, limit, |a, b, threshold| {
            dispatch_simd(
                SimdLevel::resolve(a.mode),
                EdgeQuery::<{ crate::MAX_FAST_HULL_EDGES }> { a, b, threshold },
            )
        })
    }
}
pub(super) fn poly_sat<'a, const N: usize>(
    a: Poly<'a>,
    b: Poly<'a>,
    limit: f32,
    edge_axis: impl FnOnce(Poly<'a>, Poly<'a>, f32) -> Option<EdgeAxis>,
) -> Manifold3d {
    let max_gap = limit + a.margin() + b.margin();
    let Some(fa) = face_axis(a, b, max_gap) else {
        return Manifold3d::default();
    };
    let Some(fb) = face_axis(b, a, max_gap) else {
        return Manifold3d::default();
    };
    let one_sided_tri = match b.core {
        Core::Triangle(_, _, true) => Some(b.normal(0)),
        _ => None,
    };
    let pushing_down = one_sided_tri.is_some_and(|tri_n| fa.n.dot(tri_n) > 0.25);
    let use_fb = pushing_down || fb.gap > fa.gap + 1.0e-6;
    let gap = if pushing_down {
        fb.gap
    } else {
        max_f32(fa.gap, fb.gap)
    };
    let edge_bias = edge_axis_bias(a.ball().1, b.ball().1);
    let strong_edge_threshold = min_f32(gap + edge_bias, max_gap);
    let edge_cand = edge_axis(a, b, min_f32(gap + 1.0e-5, max_gap));
    if let Some(edge) = edge_cand
        && edge.gap > max_gap
    {
        return Manifold3d::default();
    }
    let emit_edge = |edge: EdgeAxis| -> Manifold3d {
        let (x, y) = closest_segments(edge.a.line, edge.b.line);
        let n = edge.n;
        let mut m = Manifold3d::with_normal(n);
        m.add(
            a.tf,
            b.tf,
            x + n * a.margin(),
            y - n * b.margin(),
            FeatureId3d::new(3, edge.a.id as u8, edge.b.id as u8, false),
            limit,
        );
        m
    };
    if let Some(edge) = edge_cand
        && edge.gap > strong_edge_threshold
        && !one_sided_tri.is_some_and(|tri_n| edge.n.dot(tri_n) > 0.25)
    {
        return emit_edge(edge);
    }
    let mut patch = if use_fb {
        clip_faces::<N>(b, a, fb, limit).flip()
    } else {
        clip_faces::<N>(a, b, fa, limit)
    };
    if patch.point_count == 0
        && let Some(edge) = edge_cand
        && !one_sided_tri.is_some_and(|tri_n| edge.n.dot(tri_n) > 0.25)
    {
        let m = emit_edge(edge);
        if m.point_count != 0 {
            return m;
        }
    }
    if patch.point_count == 0 && gap <= 0.0 {
        // Arc straddles can round to zero. A failed clip needs an independent
        // separating-axis check before projecting a witness onto a face.
        for ea in a.edges() {
            let u = wide(ea.line[1]) - wide(ea.line[0]);
            for eb in b.edges() {
                let axis = u.cross(wide(eb.line[1]) - wide(eb.line[0]));
                let bound = f64::from(max_gap) * sqrt(axis.length_squared());
                if a.gap(b, axis) > bound || a.gap(b, -axis) > bound {
                    return Manifold3d::default();
                }
            }
        }
        let (ref_p, inc_p, ref_axis, flip) = if use_fb {
            (b, a, fb, true)
        } else {
            (a, b, fa, false)
        };
        let n = ref_axis.n;
        let wb = inc_p.support(-n);
        let plane_gap = (wb - ref_p.vertex(ref_axis.index, 0)).dot(n);
        let mut fallback = Manifold3d::with_normal(n);
        fallback.add(
            ref_p.tf,
            inc_p.tf,
            wb + n * (ref_p.margin() - plane_gap),
            wb - n * inc_p.margin(),
            FeatureId3d::new(1, ref_axis.index as u8, 255, false),
            limit,
        );
        patch = if flip { fallback.flip() } else { fallback };
    }
    if patch.point_count != 0 || max_gap == 0.0 || gap <= 0.0 {
        return patch;
    }
    // An offset corner can touch without any overlap of the planar face projections.
    // For separated cores the remaining candidates are pairs of boundary segments.
    let mut best = max_gap * max_gap;
    let mut result = Manifold3d::default();
    // A speculative corner can reach the segment fallback many times per
    // step. Cache the twelve box edges, keeping the original traversal order.
    let mut box_edges = [Edge::default(); 12];
    let is_box = matches!((a.core, b.core), (Core::Box(_), Core::Box(_)));
    if is_box {
        for (dst, e) in box_edges.iter_mut().zip(b.edges()) {
            *dst = e;
        }
    }
    for ea in a.edges() {
        let min = ea.line[0].min(ea.line[1]);
        let max = ea.line[0].max(ea.line[1]);
        let cached = if is_box { &box_edges[..] } else { &[] };
        for eb in cached
            .iter()
            .copied()
            .chain(b.edges().take(if is_box { 0 } else { usize::MAX }))
        {
            if is_box {
                let lower = eb.line[0].min(eb.line[1]) - max;
                let upper = min - eb.line[0].max(eb.line[1]);
                if lower.max(upper).max(Vec3::ZERO).length_squared() > best {
                    continue;
                }
            }
            let (x, y) = closest_segments(ea.line, eb.line);
            let d = (y - x).length_squared();
            if d < best || (d == best && result.point_count == 0) {
                best = d;
                let n = unit_or(y - x, fa.n);
                result = Manifold3d::with_normal(n);
                result.add(
                    a.tf,
                    b.tf,
                    x + n * a.margin(),
                    y - n * b.margin(),
                    FeatureId3d::new(7, ea.id as u8, eb.id as u8, false),
                    limit,
                )
            }
        }
    }
    result
}
