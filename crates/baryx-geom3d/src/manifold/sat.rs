use super::{
    AxisHint,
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
    // Support ties are resolved by the original local vertex order. Only
    // transform the triangle once, without changing how its support is chosen.
    let triangle = if let (Core::Hull(_, Some(_)), Core::Triangle(v, ..)) = (a.core, b.core) {
        Some((v, v.map(|x| world(b.tf, x))))
    } else {
        None
    };
    for i in 0..a.face_count() {
        let n = a.normal(i);
        let p = a.vertex(i, 0);
        // Scale ball-prune slack with geometry extent so large hulls never false-prune.
        let slack = 1.0e-6 + 1.0e-4 * ((center - p).length() + r);
        if (center - p).dot(n) - r < best.gap - slack {
            continue;
        }
        let support = if let Some((v, points)) = &triangle {
            let d = b.tf.q.inv_rotate(-n);
            let [x, y, z] = v.map(|u| u.dot(d));
            let j = usize::from(y > x);
            points[if z > [x, y][j] { 2 } else { j }]
        } else {
            b.support(-n)
        };
        let mut gap = (support - p).dot(n);
        if (matches!(a.core, Core::Triangle(..)) || matches!(b.core, Core::Triangle(..)))
            && abs_f32(gap - limit)
                <= super::triangle::FACE_EPS * ((support.abs() + p.abs()).dot(n.abs()) + limit)
        {
            // Recover the original local plane, not the rounded world corner.
            let local_n = wide(a.local_normal(i));
            let axis = crate::precision::rotate(a.tf.q, local_n);
            gap = ((wide(b.tf.p) - wide(a.tf.p)).dot(axis)
                - b.support_height(-axis)
                - wide(a.local_vertex(i, 0)).dot(local_n)) as f32;
        }
        if gap > limit {
            return None;
        }
        if gap > best.gap {
            best = FaceAxis { index: i, n, gap }
        }
    }
    Some(best)
}
pub(super) fn clip_faces<const N: usize>(
    a: Poly<'_>,
    b: Poly<'_>,
    face: FaceAxis,
    limit: f32,
) -> Manifold3d {
    clip_prepared::<N>(a, b, face, limit, None, false)
}

pub(super) fn clip_prepared<const N: usize>(
    a: Poly<'_>,
    b: Poly<'_>,
    face: FaceAxis,
    limit: f32,
    corners: Option<&[Vec3; 8]>,
    defer_reduce: bool,
) -> Manifold3d {
    clip_incident::<N>(
        a,
        b,
        face,
        limit,
        corners,
        defer_reduce,
        b.find_incident_face(face.n),
    )
}

#[cold]
#[inline(never)]
fn clip_prepared_large(
    a: Poly<'_>,
    b: Poly<'_>,
    face: FaceAxis,
    limit: f32,
    corners: Option<&[Vec3; 8]>,
    defer_reduce: bool,
    incident: usize,
) -> Manifold3d {
    clip_incident::<256>(a, b, face, limit, corners, defer_reduce, incident)
}

pub(super) fn clip_incident<const N: usize>(
    a: Poly<'_>,
    b: Poly<'_>,
    face: FaceAxis,
    limit: f32,
    corners: Option<&[Vec3; 8]>,
    defer_reduce: bool,
    incident: usize,
) -> Manifold3d {
    let vertex = |poly: Poly<'_>, face: usize, i: usize| {
        if let Some(corners) = corners
            && matches!(poly.core, Core::Box(_))
        {
            return corners[BOX_FACES[face][i]];
        }
        poly.vertex(face, i)
    };
    // Only FastSimdSat hulls enter Poly. One owner bit and seven edge
    // bits are sufficient here. Larger hulls use the support-map path.
    const {
        assert!(crate::MAX_FAST_HULL_EDGES <= 128);
    }
    let FaceAxis { index, n, .. } = face;
    let ref_sides = a.sides(index);
    let sub_sides = b.sides(incident);
    if N < 256 && (ref_sides > N || sub_sides > N) {
        return clip_prepared_large(a, b, face, limit, corners, defer_reduce, incident);
    }
    use super::clip::{ClipVertex, SupportingFace, clip_polygon};
    use super::types::reduce_cluster_points;
    let mut reference = SupportingFace::<N>::EMPTY;
    let mut subject = SupportingFace::<N>::EMPTY;
    for i in 0..ref_sides {
        reference.push(vertex(a, index, i));
    }
    for i in 0..sub_sides {
        subject.push(vertex(b, incident, i));
    }
    let mut src = [ClipVertex::default(); N];
    let mut dst = src;
    let Some(polygon) = clip_polygon(
        subject.slice(),
        reference.slice(),
        n,
        &mut src,
        &mut dst,
        |r, i| {
            if r {
                a.face_edge_id(index, i) as u8
            } else {
                0x80 | b.face_edge_id(incident, i) as u8
            }
        },
    ) else {
        if N == 8 && ref_sides == 3 && sub_sides == 3 {
            return clip_incident::<16>(a, b, face, limit, corners, defer_reduce, incident);
        }
        if N < 256 {
            return clip_prepared_large(a, b, face, limit, corners, defer_reduce, incident);
        }
        return Manifold3d::default();
    };
    let mut points = [ManifoldPoint3d::default(); N];
    let mut count = 0;
    let origin = reference.slice()[0];
    let mut m = Manifold3d::with_normal(n);
    for (i, c) in polygon.iter().enumerate() {
        let p = crate::precision::narrow(c.p);
        let gap = n.dot(p - origin);
        let (x, y) = (c.incoming, polygon[(i + 1) % polygon.len()].incoming);
        let id = FeatureId3d::new(2, x.min(y), x.max(y), false);
        // A shallow contact can be smaller than one ulp of the world
        // witness. Carry its signed separation independently of both anchors.
        let max_gap = a.margin() + b.margin() + limit;
        if (matches!(a.core, Core::Triangle(..)) || matches!(b.core, Core::Triangle(..)))
            && abs_f32(gap - max_gap)
                <= super::triangle::FACE_EPS * ((p.abs() + origin.abs()).dot(n.abs()) + max_gap)
        {
            let local_n = wide(a.local_normal(index));
            let axis = crate::precision::rotate(a.tf.q, local_n);
            let dist = (c.p - wide(a.tf.p)).dot(axis) - wide(a.local_vertex(index, 0)).dot(local_n);
            let separation = (dist - f64::from(a.margin()) - f64::from(b.margin())) as f32;
            if separation <= limit && separation.is_finite() && p.is_finite() {
                let wa = p + n * (a.margin() - dist as f32);
                let wb = p - n * b.margin();
                points[count] = ManifoldPoint3d {
                    local_anchor_a: crate::local(a.tf, wa),
                    local_anchor_b: crate::local(b.tf, wb),
                    separation: separation + 0.,
                    point: wa + (wb - wa) * 0.5,
                    feature_id: id,
                    ..Default::default()
                };
                count += 1;
            }
            continue;
        }
        m.point_count = 0;
        m.add(
            a.tf,
            b.tf,
            p + n * (a.margin() - gap),
            p - n * b.margin(),
            id,
            limit,
        );
        if m.point_count != 0 {
            points[count] = m.points[0];
            count += 1;
        }
    }
    // A non-degenerate triangle already fits. If all three altitudes
    // exceed the merge band, no projected pair can merge and no choice
    // of deepest point can yield a collinear reduction.
    let kept = if defer_reduce && count <= 4 {
        count
    } else if count == 3 && {
        use crate::precision::wide;
        let a = wide(points[1].point) - wide(points[0].point);
        let b = wide(points[2].point) - wide(points[0].point);
        let normal = wide(n);
        let area = a.cross(b).dot(normal);
        let sum = a.length_squared() + b.length_squared();
        area * area > 4. * f64::from(super::types::CONTACT_DEDUP_SQ) * sum * normal.length_squared()
    } {
        3
    } else {
        reduce_cluster_points(&mut points, count, n)
    };
    m.points = Default::default();
    m.points[..kept].copy_from_slice(&points[..kept]);
    m.point_count = kept as u8;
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
pub(super) struct DirPacket<S: Simd> {
    pub(super) x: S::F32s,
    pub(super) y: S::F32s,
    pub(super) z: S::F32s,
}
impl<S: Simd> DirPacket<S> {
    #[inline(always)]
    pub(super) fn dot(&self, s: S, d: Vec3) -> S::F32s {
        let xy = s.add(
            s.mul(self.x, s.splat_f32(d.x)),
            s.mul(self.y, s.splat_f32(d.y)),
        );
        s.add(xy, s.mul(self.z, s.splat_f32(d.z)))
    }
}
pub(super) struct Directions<const CAP: usize>(pub(super) [[f32; CAP]; 3]);
impl<const CAP: usize> Directions<CAP> {
    pub(super) fn set(&mut self, i: usize, d: Vec3) {
        self.0[0][i] = d.x;
        self.0[1][i] = d.y;
        self.0[2][i] = d.z
    }
    #[inline(always)]
    pub(super) fn get(&self, i: usize) -> Vec3 {
        Vec3::new(self.0[0][i], self.0[1][i], self.0[2][i])
    }
    #[inline(always)]
    pub(super) fn packet<S: Simd>(&self, s: S, i: usize) -> DirPacket<S> {
        DirPacket {
            x: s.load_f32s(&self.0[0][i..]),
            y: s.load_f32s(&self.0[1][i..]),
            z: s.load_f32s(&self.0[2][i..]),
        }
    }
    #[inline(always)]
    pub(super) fn dot<S: Simd>(&self, s: S, i: usize, d: Vec3) -> S::F32s {
        self.packet(s, i).dot(s, d)
    }
}
impl<const CAP: usize> SimdDispatch for EdgeQuery<'_, CAP> {
    type Output = Option<EdgeAxis>;
    #[inline(always)]
    fn call<S: Simd>(self, s: S) -> Self::Output {
        let mut edges = [Edge::default(); CAP];
        let mut count = 0;
        let [mut dirs, mut left, mut right] = core::array::from_fn(|_| Directions([[0.0; CAP]; 3]));
        if let Some(triangle) = self.b.triangle_edges() {
            edges[..3].copy_from_slice(&triangle);
            count = 3;
        } else {
            for edge in self.b.edges().take(CAP) {
                edges[count] = edge;
                count += 1;
            }
        }
        for (i, edge) in edges[..count].iter().enumerate() {
            dirs.set(i, edge.line[1] - edge.line[0]);
            left.set(i, edge.normals[0]);
            right.set(i, edge.normals[1]);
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
pub(super) fn coords(v: Vec3) -> [f32; 3] {
    [v.x, v.y, v.z]
}

#[allow(clippy::too_many_arguments)]
fn box_face(
    a: Box3d,
    ta: Transform3,
    b: Box3d,
    face: usize,
    limit: f32,
    t_ab: Vec3,
    r_ab: Mat3,
    ta_mat: Option<Mat3>,
) -> Option<(Manifold3d, usize)> {
    let k = face / 2;
    let i = (k + 1) % 3;
    let j = (k + 2) % 3;
    let sign = if face & 1 == 0 { -1. } else { 1. };
    let h = coords(a.half_extents);
    let ta_mat = ta_mat.unwrap_or_else(|| {
        if ta.q == Quat::IDENTITY {
            Mat3::IDENTITY
        } else {
            Mat3::from_quat(ta.q)
        }
    });
    let n = [ta_mat.x_axis, ta_mat.y_axis, ta_mat.z_axis][k] * sign;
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
    use super::clip::{ClipVertex, clip_plane};
    // Project into face coordinates. The third coordinate is signed depth,
    // interpolated along with the two tangents by the shared clipper.
    // Swap slice pointers between planes, not two complete vertex buffers.
    let mut buffers = [[ClipVertex::default(); 8]; 2];
    let [mut src, mut dst] = buffers.each_mut();
    for (m, &id) in BOX_FACES[incident].iter().enumerate() {
        let p = coords(t_ab + r_ab.mul_vec3(box_vertex(b.half_extents, id)));
        let incoming = 1 << ((m + 3) % 4);
        src[m] = ClipVertex {
            p: wide(Vec3::new(p[i], p[j], p[k] * sign - h[k])),
            incoming,
            tag: [incoming, 1 << m],
        };
    }
    let mut count = 4;
    for (side, (axis, slope, bound)) in
        [(0, -1., h[i]), (0, 1., h[i]), (1, -1., h[j]), (1, 1., h[j])]
            .into_iter()
            .enumerate()
    {
        let bound = f64::from(bound);
        // An entirely inside polygon is copied verbatim, including edge tags.
        let distance =
            |p: baryx_foundation::math::DVec3| bound - slope * if axis == 0 { p.x } else { p.y };
        if src[..count].iter().all(|v| distance(v.p) >= 0.) {
            continue;
        }
        count = clip_plane(&src[..count], dst, 16 << side, distance, |mut p| {
            if axis == 0 {
                p.x = slope * bound
            } else {
                p.y = slope * bound
            }
            p
        })?;
        if count == 0 {
            return None;
        }
        core::mem::swap(&mut src, &mut dst);
    }
    let r_ab_t = r_ab.transpose();
    let mut out = Manifold3d::with_normal(n);
    let mut points = [ManifoldPoint3d::default(); 8];
    let mut valid = 0;
    for c in &src[..count] {
        let p = crate::precision::narrow(c.p);
        let depth = p.z;
        if depth > limit {
            continue;
        }
        let mut r = [0.; 3];
        r[i] = p.x;
        r[j] = p.y;
        r[k] = sign * h[k];
        let local_a = Vec3::new(r[0], r[1], r[2]);
        let mut b_in_a = r;
        b_in_a[k] = sign * (h[k] + depth);
        let local_b = r_ab_t.mul_vec3(Vec3::new(b_in_a[0], b_in_a[1], b_in_a[2]) - t_ab);
        let offset = ta_mat.mul_vec3(local_a);
        let point = ta.p + (offset + n * (depth * 0.5));
        if !local_b.is_finite() || !point.is_finite() || !depth.is_finite() {
            return None;
        }
        points[valid] = ManifoldPoint3d {
            subshape_a: 0,
            subshape_b: 0,
            local_anchor_a: local_a,
            local_anchor_b: local_b,
            point,
            separation: depth + 0.,
            normal_impulse: 0.,
            feature_id: FeatureId3d::new(
                1,
                (face * 8 + incident) as u8,
                c.tag[0] | c.tag[1],
                false,
            ),
        };
        valid += 1;
    }
    let kept = super::types::reduce_cluster_points(&mut points, valid, n);
    out.points[..kept].copy_from_slice(&points[..kept]);
    out.point_count = kept as u8;
    (out.point_count != 0).then_some((out, incident))
}

// Coincident edges can exchange clipping planes under arbitrarily small rotations.
// Assign IDs only after reduction and reference swapping, without reordering witnesses.
fn box_corners(patch: &mut Manifold3d, face_a: usize, face_b: usize, ha: [f32; 3], hb: [f32; 3]) {
    if patch.point_count != 4 {
        return;
    }
    let from_a = super::box_corner_from_a(ha, face_a, hb, face_b);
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
    for (p, c) in patch.points.iter_mut().zip(corners) {
        p.feature_id = FeatureId3d::box_corner((8 * face_a + face_b) as u8, from_a, c);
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
    boxes_with_hint(a, ta, b, tb, limit, &mut AxisHint::None)
}

#[inline(always)]
fn edge_projection(
    (i, j): (usize, usize),
    (t, ha, hb): (&[f32; 3], &[f32; 3], &[f32; 3]),
    r: &[[f32; 3]; 3],
    ar: Option<&[[f32; 3]; 3]>,
) -> (f32, f32) {
    let (u, v, s, l) = ((i + 1) % 3, (i + 2) % 3, (j + 1) % 3, (j + 2) % 3);
    let len2 = r[j][u] * r[j][u] + r[j][v] * r[j][v];
    let dist = abs_f32(t[v] * r[j][u] - t[u] * r[j][v]);
    let abs_r = |c: usize, row: usize| ar.map_or_else(|| abs_f32(r[c][row]), |m| m[c][row]);
    let raw = dist
        - (ha[u] * abs_r(j, v) + ha[v] * abs_r(j, u) + hb[s] * abs_r(l, i) + hb[l] * abs_r(s, i));
    (len2, raw)
}

#[inline(always)]
fn rejects_edge(raw: f32, len2: f32, limit_sq: f32) -> bool {
    raw * raw > limit_sq * len2 * (1.0 + 1.0e-5)
}

pub(super) fn boxes_with_hint(
    a: Box3d,
    ta: Transform3,
    b: Box3d,
    tb: Transform3,
    limit: f32,
    hint: &mut AxisHint,
) -> Manifold3d {
    boxes_cached(a, ta, b, tb, limit, hint, &mut BoxRotation::default())
}

/// Last pair of box orientations and their relative SAT basis.
#[derive(Default)]
pub struct BoxRotation {
    cached: Option<([u32; 8], Mat3)>,
    precomputed: Option<(Mat3, Mat3)>,
}

impl BoxRotation {
    /// Supply precomputed world rotation matrices for the next `collide_boxes_cached` call.
    #[inline(always)]
    pub fn set_matrices(&mut self, rot_a: Mat3, rot_b: Mat3) {
        self.precomputed = Some((rot_a, rot_b));
    }

    fn relative(&mut self, left: Quat, right: Quat) -> (Mat3, Option<(Mat3, Mat3)>) {
        if let Some((ra, rb)) = self.precomputed.take() {
            if left == right {
                return (Mat3::IDENTITY, Some((ra, rb)));
            }
            let rt = ra.transpose();
            let m = Mat3 {
                x_axis: rt.mul_vec3(rb.x_axis),
                y_axis: rt.mul_vec3(rb.y_axis),
                z_axis: rt.mul_vec3(rb.z_axis),
            };
            return (m, Some((ra, rb)));
        }
        if left == right {
            return (Mat3::IDENTITY, None);
        }
        let key = [
            left.x, left.y, left.z, left.w, right.x, right.y, right.z, right.w,
        ]
        .map(f32::to_bits);
        if let Some((saved, m)) = self.cached
            && key == saved
        {
            return (m, None);
        }
        let m = Mat3::from_quat(left.conjugate() * right);
        self.cached = Some((key, m));
        (m, None)
    }
}

pub(super) fn boxes_cached(
    a: Box3d,
    ta: Transform3,
    b: Box3d,
    tb: Transform3,
    limit: f32,
    hint: &mut AxisHint,
    rotation: &mut BoxRotation,
) -> Manifold3d {
    let (ha, hb, delta) = (coords(a.half_extents), coords(b.half_extents), tb.p - ta.p);
    let (r_mat, precomputed_mats) = rotation.relative(ta.q, tb.q);
    let t_vec = if ta.q == Quat::IDENTITY {
        delta
    } else if let Some((ra, _)) = precomputed_mats {
        ra.transpose().mul_vec3(delta)
    } else {
        ta.q.inv_rotate(delta)
    };
    let t = coords(t_vec);
    let r = [
        coords(r_mat.x_axis),
        coords(r_mat.y_axis),
        coords(r_mat.z_axis),
    ];
    // Project just the requested row or column before materializing |R|.
    // A miss never seeds the asymmetric ranking or near-parallel pruning.
    let cached = match *hint {
        AxisHint::FaceA(i @ 0..=2) => {
            let i = i as usize;
            abs_f32(t[i])
                - ha[i]
                - (hb[0] * abs_f32(r[0][i]) + hb[1] * abs_f32(r[1][i]) + hb[2] * abs_f32(r[2][i]))
        }
        AxisHint::FaceB(j @ 0..=2) => {
            let j = j as usize;
            let d = t[0] * r[j][0] + t[1] * r[j][1] + t[2] * r[j][2];
            abs_f32(d)
                - hb[j]
                - (ha[0] * abs_f32(r[j][0]) + ha[1] * abs_f32(r[j][1]) + ha[2] * abs_f32(r[j][2]))
        }
        AxisHint::FaceA(k @ 3..=11) => {
            let k = usize::from(k - 3);
            let (len2, raw) = edge_projection((k / 3, k % 3), (&t, &ha, &hb), &r, None);
            // Only the positive, unconditional squared rejection precedes all
            // ranking-dependent skips. Leave near-parallel f64 axes to the full loop.
            if len2 >= 1e-3
                && len2.is_finite()
                && raw > 0.
                && raw.is_finite()
                && rejects_edge(raw, len2, limit * limit)
            {
                raw / baryx_foundation::math::sqrt_f32(len2)
            } else {
                f32::NEG_INFINITY
            }
        }
        _ => f32::NEG_INFINITY,
    };
    if cached.is_finite() && limit.is_finite() && cached > limit {
        return Manifold3d::default();
    }
    *hint = AxisHint::None;
    // Materialize |R| once and reuse across all face and edge SAT projections.
    let ar = r.map(|col| col.map(abs_f32));
    let (mut best, mut face) = (f32::NEG_INFINITY, 0);
    for (i, &distance) in t.iter().enumerate() {
        let gap =
            abs_f32(distance) - ha[i] - (hb[0] * ar[0][i] + hb[1] * ar[1][i] + hb[2] * ar[2][i]);
        if gap > limit {
            if gap.is_finite() {
                *hint = AxisHint::FaceA(i as u8);
            }
            return Manifold3d::default();
        }
        if gap > best {
            (best, face) = (gap, 2 * i + usize::from(distance > 0.));
        }
    }
    let mut d_b = [0.0_f32; 3];
    for (j, distance) in d_b.iter_mut().enumerate() {
        let d = t[0] * r[j][0] + t[1] * r[j][1] + t[2] * r[j][2];
        let gap = abs_f32(d) - hb[j] - (ha[0] * ar[j][0] + ha[1] * ar[j][1] + ha[2] * ar[j][2]);
        *distance = d;
        if gap > limit {
            if gap.is_finite() {
                *hint = AxisHint::FaceB(j as u8);
            }
            return Manifold3d::default();
        }
        if gap > best + 1e-6 {
            (best, face) = (gap, 6 + 2 * j + usize::from(d < 0.));
        }
    }
    let mk_poly = |core, tf| Poly {
        core,
        tf,
        mode: SimdMode::Scalar4,
        extra_margin: 0.0,
    };
    let (pa, pb) = (mk_poly(Core::Box(a), ta), mk_poly(Core::Box(b), tb));
    let mut edge = None;
    let strong_edge_threshold = min_f32(
        best + edge_axis_bias(a.half_extents.length(), b.half_extents.length()),
        limit,
    );
    let mut highest = min_f32(best + 1e-5, limit);
    let q_norm_sq = |q: Quat| q.x * q.x + q.y * q.y + q.z * q.z + q.w * q.w;
    let unit_quats =
        abs_f32(q_norm_sq(ta.q) - 1.0) <= 1e-5 && abs_f32(q_norm_sq(tb.q) - 1.0) <= 1e-5;
    let t_abs = t.map(abs_f32);
    let t_hb_base = t_abs[0] + t_abs[1] + t_abs[2] + hb[0] + hb[1] + hb[2] + 1.0;
    let limit_sq = limit * limit;
    for (i, &axis_a) in AXES.iter().enumerate() {
        let (u, v) = ((i + 1) % 3, (i + 2) % 3);
        let slack = 2.0e-5 * (t_hb_base + ha[u] + ha[v]);
        let (ha_min_uv, t_uv_sq) = (min_f32(ha[u], ha[v]), t[u] * t[u] + t[v] * t[v]);
        for (j, &axis_b) in AXES.iter().enumerate() {
            let (s, l) = ((j + 1) % 3, (j + 2) % 3);
            let (len2, raw_ar) = edge_projection((i, j), (&t, &ha, &hb), &r, Some(&ar));
            // Near parallel edges amplify basis roundoff. Reproject those
            // candidate axes in f64 before rejecting or ranking.
            let gap = if len2 < 1e-3 {
                // Prove gap(n) <= cap for all unit n perpendicular to A's axis i
                // via inscribed-circle and axis-dominant reverse-triangle lower bounds.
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
                    let (mut bu, mut bv) = (0.0_f32, 0.0_f32);
                    for m in [s, l] {
                        let (a_m, b_m) = (ar[m][u], ar[m][v]);
                        if a_m > b_m {
                            (bu, bv) = (bu + hb[m] * a_m, bv - hb[m] * b_m);
                        } else if b_m > a_m {
                            (bu, bv) = (bu - hb[m] * a_m, bv + hb[m] * b_m);
                        }
                    }
                    let (gu_raw, gv_raw) =
                        (t_abs[u] - ha[u] - bu + slack, t_abs[v] - ha[v] - bv + slack);
                    let proven = if cap >= 0.0 {
                        let (gu, gv) = (max_f32(0.0, gu_raw), max_f32(0.0, gv_raw));
                        gu * gu + gv * gv <= cap * cap
                    } else {
                        gu_raw <= cap && gv_raw <= cap
                    };
                    if proven {
                        continue;
                    }
                }
                let axis = crate::precision::rotate(ta.q, wide(axis_a))
                    .cross(crate::precision::rotate(tb.q, wide(axis_b)));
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
                // Defer sqrt_f32 and division unless raw_ar can exceed limit * len or beat highest.
                if raw_ar <= 0.0 {
                    if highest >= 0.0 || raw_ar * raw_ar > highest * highest * len2 * (1.0 + 1.0e-5)
                    {
                        continue;
                    }
                } else {
                    let raw_sq = raw_ar * raw_ar;
                    if rejects_edge(raw_ar, len2, limit_sq) {
                        if raw_ar.is_finite() && len2.is_finite() && limit.is_finite() {
                            *hint = AxisHint::box_edge(i, j);
                        }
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
        box_face(
            a,
            ta,
            b,
            face,
            limit,
            t_vec,
            r_mat,
            precomputed_mats.map(|m| m.0),
        )
    } else {
        let tb_t = Vec3::new(-d_b[0], -d_b[1], -d_b[2]);
        box_face(
            b,
            tb,
            a,
            face - 6,
            limit,
            tb_t,
            r_mat.transpose(),
            precomputed_mats.map(|m| m.1),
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
        box_corners(&mut patch, face, incident, ha, hb);
    } else {
        patch = patch.flip();
        box_corners(&mut patch, incident, face - 6, ha, hb);
    }
    patch
}
#[inline(never)]
fn edge_query_32(a: Poly<'_>, b: Poly<'_>, threshold: f32) -> Option<EdgeAxis> {
    dispatch_simd(
        SimdLevel::resolve(a.mode),
        EdgeQuery::<32> { a, b, threshold },
    )
}

#[cold]
#[inline(never)]
fn edge_query_128(a: Poly<'_>, b: Poly<'_>, threshold: f32) -> Option<EdgeAxis> {
    dispatch_simd(
        SimdLevel::resolve(a.mode),
        EdgeQuery::<{ crate::MAX_FAST_HULL_EDGES }> { a, b, threshold },
    )
}

fn edge_query_dispatch(a: Poly<'_>, b: Poly<'_>, threshold: f32) -> Option<EdgeAxis> {
    let b_edges = b.undirected_edge_count();
    if b_edges <= 16 {
        dispatch_simd(
            SimdLevel::resolve(a.mode),
            EdgeQuery::<16> { a, b, threshold },
        )
    } else if b_edges <= 32 {
        edge_query_32(a, b, threshold)
    } else {
        edge_query_128(a, b, threshold)
    }
}

pub(super) fn polys(a: Poly<'_>, b: Poly<'_>, limit: f32) -> Manifold3d {
    if matches!((a.core, b.core), (Core::Box(_), Core::Box(_))) {
        // Four initial vertices, at most two outputs per input for each of
        // four planes. clip_prepared retries at full capacity on overflow.
        poly_sat::<16>(a, b, limit, box_axes)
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
            // A clipped quad against a triangle has at most seven vertices.
            // clip_prepared retries at full capacity on numerical overflow.
            poly_sat::<8>(a, b, limit, edges)
        } else {
            poly_sat::<16>(a, b, limit, edges)
        }
    } else if matches!(a.core, Core::Triangle(..)) {
        poly_sat::<16>(a, b, limit, edge_query_dispatch)
    } else {
        super::hull_sat::collide(a, b, limit)
    }
}
pub(super) fn poly_sat<'a, const N: usize>(
    a: Poly<'a>,
    b: Poly<'a>,
    limit: f32,
    edge_axis: impl FnOnce(Poly<'a>, Poly<'a>, f32) -> Option<EdgeAxis>,
) -> Manifold3d {
    let max_gap = limit + a.margin() + b.margin();
    // A triangle has at most two faces. Reject on its plane before
    // walking the hull, preserving the independent face winners and ties.
    let axes = || {
        if matches!((a.core, b.core), (Core::Hull(..), Core::Triangle(..))) {
            let fb = face_axis(b, a, max_gap)?;
            Some((face_axis(a, b, max_gap)?, fb))
        } else {
            Some((face_axis(a, b, max_gap)?, face_axis(b, a, max_gap)?))
        }
    };
    let Some((fa, fb)) = axes() else {
        return Manifold3d::default();
    };
    let choice = FaceChoice::new(b, fa, fb);
    if let Some(patch) = finish_sat::<N>(
        a,
        b,
        limit,
        choice,
        edge_axis(a, b, choice.edge_threshold(max_gap)),
        || {
            let lines = a.edges().map(|e| e.line);
            if let Some(edges) = b.triangle_edges() {
                separated_on_edges(a, b, max_gap, lines, || edges.iter().map(|e| e.line))
            } else {
                separated_on_edges(a, b, max_gap, lines, || b.edges().map(|e| e.line))
            }
        },
        |_| None,
    ) {
        return patch;
    }
    let b_edges = b.undirected_edge_count();
    if b_edges <= 16 {
        speculative_edges::<16>(a, b, fa, fb, limit, max_gap)
    } else if b_edges <= 32 {
        speculative_edges_32(a, b, fa, fb, limit, max_gap)
    } else {
        speculative_edges_128(a, b, fa, fb, limit, max_gap)
    }
}

pub(super) fn separated_on_edges<B: Iterator<Item = [Vec3; 2]>>(
    a: Poly<'_>,
    b: Poly<'_>,
    max_gap: f32,
    lines_a: impl Iterator<Item = [Vec3; 2]>,
    lines_b: impl Fn() -> B,
) -> bool {
    for [x, y] in lines_a {
        let u = wide(y) - wide(x);
        for [p, q] in lines_b() {
            let axis = u.cross(wide(q) - wide(p));
            let bound = f64::from(max_gap) * sqrt(axis.length_squared());
            if a.gap(b, axis) > bound || a.gap(b, -axis) > bound {
                return true;
            }
        }
    }
    false
}

#[derive(Clone, Copy)]
pub(super) struct IncidentVertex {
    pub(super) index: usize,
    pub(super) face: usize,
}

#[derive(Clone, Copy)]
pub(super) struct FaceChoice {
    faces: [FaceAxis; 2],
    pub(super) use_fb: bool,
    pub(super) gap: f32,
    one_sided_tri: Option<Vec3>,
}

impl FaceChoice {
    #[inline]
    pub(super) fn edge_threshold(self, max_gap: f32) -> f32 {
        min_f32(self.gap + 1.0e-5, max_gap)
    }

    #[inline]
    pub(super) fn new(b: Poly<'_>, fa: FaceAxis, fb: FaceAxis) -> Self {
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
        Self {
            faces: [fa, fb],
            use_fb,
            gap,
            one_sided_tri,
        }
    }
}

// None requests the segment search for disjoint planar projections.
pub(super) fn finish_sat<const N: usize>(
    a: Poly<'_>,
    b: Poly<'_>,
    limit: f32,
    choice: FaceChoice,
    edge_cand: Option<EdgeAxis>,
    separated: impl FnOnce() -> bool,
    incident_vertex: impl FnOnce(bool) -> Option<IncidentVertex>,
) -> Option<Manifold3d> {
    let max_gap = limit + a.margin() + b.margin();
    let FaceChoice {
        faces: [fa, fb],
        use_fb,
        gap,
        one_sided_tri,
    } = choice;
    let edge_bias = edge_axis_bias(a.ball().1, b.ball().1);
    let strong_edge_threshold = min_f32(gap + edge_bias, max_gap);
    if let Some(edge) = edge_cand
        && edge.gap > max_gap
    {
        return Some(Manifold3d::default());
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
        return Some(emit_edge(edge));
    }
    let (ref_p, inc_p, ref_axis) = if use_fb { (b, a, fb) } else { (a, b, fa) };
    let (incident, support) = match (inc_p.core, incident_vertex(use_fb)) {
        (Core::Hull(h, _), Some(v)) => (v.face, Some(h.vertices()[v.index])),
        _ => (inc_p.find_incident_face(ref_axis.n), None),
    };
    // A triangle gains at most one vertex per side plane. Retry at the
    // original capacity if floating-point clipping ever exceeds eight.
    let mut patch = if N == 16 && ref_p.sides(ref_axis.index) == 3 && inc_p.sides(incident) == 3 {
        clip_incident::<8>(ref_p, inc_p, ref_axis, limit, None, false, incident)
    } else {
        clip_incident::<N>(ref_p, inc_p, ref_axis, limit, None, false, incident)
    };
    if use_fb {
        patch = patch.flip();
    }
    if patch.point_count == 0
        && let Some(edge) = edge_cand
        && !one_sided_tri.is_some_and(|tri_n| edge.n.dot(tri_n) > 0.25)
    {
        let m = emit_edge(edge);
        if m.point_count != 0 {
            return Some(m);
        }
    }
    if patch.point_count == 0 && gap <= 0.0 {
        // Arc straddles can round to zero. A failed clip needs an independent
        // separating-axis check before projecting a witness onto a face.
        if separated() {
            return Some(Manifold3d::default());
        }
        let n = ref_axis.n;
        let wb = support.map_or_else(|| inc_p.support(-n), |v| world(inc_p.tf, v));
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
        patch = if use_fb { fallback.flip() } else { fallback };
    }
    if patch.point_count != 0 || max_gap == 0.0 || gap <= 0.0 {
        return Some(patch);
    }
    None
}

#[inline(never)]
fn speculative_edges_32(
    a: Poly<'_>,
    b: Poly<'_>,
    fa: FaceAxis,
    fb: FaceAxis,
    limit: f32,
    max_gap: f32,
) -> Manifold3d {
    speculative_edges::<32>(a, b, fa, fb, limit, max_gap)
}

#[cold]
#[inline(never)]
fn speculative_edges_128(
    a: Poly<'_>,
    b: Poly<'_>,
    fa: FaceAxis,
    fb: FaceAxis,
    limit: f32,
    max_gap: f32,
) -> Manifold3d {
    speculative_edges::<{ crate::MAX_FAST_HULL_EDGES }>(a, b, fa, fb, limit, max_gap)
}

fn speculative_edges<const CAP: usize>(
    a: Poly<'_>,
    b: Poly<'_>,
    fa: FaceAxis,
    fb: FaceAxis,
    limit: f32,
    max_gap: f32,
) -> Manifold3d {
    let mut best = max_gap * max_gap;
    let mut result = Manifold3d::default();
    let (a_lo, a_hi) = a.core_world_bounds();
    let a_plane_limit = if fa.gap > 0.0 {
        let p = a.vertex(fa.index, 0);
        let d = p.dot(fa.n);
        let pad = 16.0 * f32::EPSILON * (1.0 + max_gap + p.abs().dot(fa.n.abs()));
        d + max_gap + pad
    } else {
        f32::INFINITY
    };
    let b_plane_limit = if fb.gap > 0.0 {
        let p = b.vertex(fb.index, 0);
        let d = p.dot(fb.n);
        let pad = 16.0 * f32::EPSILON * (1.0 + max_gap + p.abs().dot(fb.n.abs()));
        d + max_gap + pad
    } else {
        f32::INFINITY
    };
    let mut cached = [(Edge::default(), Vec3::ZERO, Vec3::ZERO); CAP];
    let mut count = 0usize;
    let mut b_lo = Vec3::splat(f32::INFINITY);
    let mut b_hi = Vec3::splat(f32::NEG_INFINITY);
    for eb in b.edges() {
        if eb.line[0].dot(fa.n) > a_plane_limit && eb.line[1].dot(fa.n) > a_plane_limit {
            continue;
        }
        let lo = eb.line[0].min(eb.line[1]);
        let hi = eb.line[0].max(eb.line[1]);
        if (lo - a_hi).max(a_lo - hi).max(Vec3::ZERO).length_squared() > best {
            continue;
        }
        if count >= CAP {
            break;
        }
        cached[count] = (eb, lo, hi);
        count += 1;
        b_lo = b_lo.min(lo);
        b_hi = b_hi.max(hi);
    }
    if count == 0 {
        return result;
    }
    for ea in a.edges() {
        if ea.line[0].dot(fb.n) > b_plane_limit && ea.line[1].dot(fb.n) > b_plane_limit {
            continue;
        }
        let min = ea.line[0].min(ea.line[1]);
        let max = ea.line[0].max(ea.line[1]);
        if (b_lo - max)
            .max(min - b_hi)
            .max(Vec3::ZERO)
            .length_squared()
            > best
        {
            continue;
        }
        for &(eb, eb_lo, eb_hi) in &cached[..count] {
            let lower = eb_lo - max;
            let upper = min - eb_hi;
            if lower.max(upper).max(Vec3::ZERO).length_squared() > best {
                continue;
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

#[test]
fn coincident_box_corners_survive_reference_reversal() {
    let cube = Box3d::try_new(Vec3::splat(0.5)).unwrap();
    let mut keys = [[0u32; 4]; 2];
    for (i, face) in [3, 2].into_iter().enumerate() {
        let delta = if i == 0 { Vec3::Y } else { -Vec3::Y };
        let (mut patch, _) = box_face(
            cube,
            Transform3::default(),
            cube,
            face,
            0.,
            delta,
            Mat3::IDENTITY,
            None,
        )
        .unwrap();
        if i == 1 {
            patch = patch.flip();
        }
        box_corners(&mut patch, 3, 2, [0.5; 3], [0.5; 3]);
        assert_eq!(patch.point_count, 4);
        for p in patch.points() {
            keys[i]
                [usize::from(p.local_anchor_b.z > 0.) + 2 * usize::from(p.local_anchor_b.x > 0.)] =
                p.feature_id.0;
        }
    }
    assert_eq!(keys[0], keys[1]);
}

#[test]
fn flush_plank_edge_keeps_the_smaller_box_corner_ids_under_jitter() {
    let cube = Box3d::try_new(Vec3::splat(0.5)).unwrap();
    let plank = Box3d::try_new(Vec3::new(2., 0.5, 0.5)).unwrap();
    for shift in [-1e-6, 0., 1e-6] {
        let top = Transform3 {
            p: Vec3::new(1.5 + shift, 1., shift),
            q: Quat::IDENTITY,
        };
        for reverse in [false, true] {
            let patch = if reverse {
                collide_boxes_3d(plank, Transform3::default(), cube, top, 0.002)
            } else {
                collide_boxes_3d(cube, top, plank, Transform3::default(), 0.002)
            };
            assert_eq!(patch.point_count, 4);
            for point in patch.points() {
                let anchor = if reverse {
                    point.local_anchor_b
                } else {
                    point.local_anchor_a
                };
                let corner = u8::from(anchor.z > 0.) | (u8::from(anchor.x > 0.) << 1);
                let pair = if reverse { 26 } else { 19 };
                assert_eq!(
                    point.feature_id,
                    FeatureId3d::box_corner(pair, !reverse, corner)
                );
            }
        }
    }
}

#[test]
fn cached_cross_axes_reject_only_like_cold_sat() {
    let a = Box3d::try_new(Vec3::new(0.7, 0.23, 0.36)).unwrap();
    let b = Box3d::try_new(Vec3::new(0.2, 0.65, 0.32)).unwrap();
    let ta = Transform3::IDENTITY;
    let mut seen = 0u16;
    let mut seed = 721u32;
    let mut random = || {
        seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
        (seed >> 8) as f32 / 8388608. - 1.
    };
    for sample in 0..2048 {
        let axis = Vec3::new(random(), random(), random()).normalize_or_zero();
        let angle = match sample {
            0 => 0.,
            1 => 1e-6,
            2 => 0.03162,
            _ => random() * 3.,
        };
        let tb = Transform3 {
            p: Vec3::new(random(), random(), random()) * 1.1,
            q: Quat::from_axis_angle(axis, angle),
        };
        let mut hint = AxisHint::None;
        let cold = boxes_with_hint(a, ta, b, tb, 0.02, &mut hint);
        if let AxisHint::FaceA(k @ 3..=11) = hint {
            seen |= 1 << (k - 3);
            assert_eq!(cold.point_count, 0);
        }
        for k in 0..9 {
            let mut forced = AxisHint::box_edge(k / 3, k % 3);
            let warm = boxes_with_hint(a, ta, b, tb, 0.02, &mut forced);
            assert_eq!(cold, warm);
            let bits = |v: Vec3| [v.x.to_bits(), v.y.to_bits(), v.z.to_bits()];
            assert_eq!(bits(cold.normal), bits(warm.normal));
            for (x, y) in cold.points().iter().zip(warm.points()) {
                assert_eq!(bits(x.point), bits(y.point));
                assert_eq!(bits(x.local_anchor_a), bits(y.local_anchor_a));
                assert_eq!(bits(x.local_anchor_b), bits(y.local_anchor_b));
                assert_eq!(x.separation.to_bits(), y.separation.to_bits());
            }
        }
    }
    assert_ne!(seen, 0);
    for x in [0., 1e30, f32::MAX, f32::NAN] {
        let tb = Transform3 {
            p: Vec3::X * x,
            q: Quat::from_axis_angle(Vec3::Z, 0.0001),
        };
        for limit in [0., 0.02, f32::INFINITY, f32::NAN] {
            let cold = collide_boxes_3d(a, ta, b, tb, limit);
            for k in 0..9 {
                let warm =
                    boxes_with_hint(a, ta, b, tb, limit, &mut AxisHint::box_edge(k / 3, k % 3));
                assert_eq!(cold.point_count, warm.point_count);
                if cold.point_count != 0 {
                    assert_eq!(cold, warm);
                }
            }
        }
    }
}
