//! Hull SAT in A's coordinates. Only the final patch leaves this frame.
#[cfg(test)]
mod tests;
use super::{
    poly::{Core, Edge, Poly},
    sat::{Directions, EdgeAxis, FaceAxis, finish_sat, on_arc},
    types::{LINEAR_SLOP, Manifold3d, PARALLEL_EDGE_SIN_SQ},
};
use crate::{
    MAX_FAST_HULL_EDGES as NE, MAX_FAST_HULL_FACES as NF, MAX_FAST_HULL_VERTICES as NV,
    hull::{HullEdge, box_vertex},
    precision::{unit, wide},
    world,
};
use baryx_foundation::{
    math::{Aabb3, Mat3, Transform3, Vec3, max_f32, min_f32},
    simd::{Simd, SimdDispatch, SimdLevel, dispatch_simd},
};

// Match Poly::local_edge's axis and corner bits, including its feature IDs.
const BOX_EDGES: [HullEdge; 12] = {
    let mut edges = [HullEdge {
        origin: 0,
        twin_origin: 0,
        face0: 0,
        face1: 0,
        half_edge_id: 0,
        cos_dihedral: 0.,
    }; 12];
    let mut i = 0;
    while i < 12 {
        let axis = i / 4;
        let j = (axis + 1) % 3;
        let k = (axis + 2) % 3;
        let u = i & 1;
        let v = (i >> 1) & 1;
        let origin = (u << j) | (v << k);
        edges[i as usize] = HullEdge {
            origin,
            twin_origin: origin | (1 << axis),
            face0: 2 * j + u,
            face1: 2 * k + v,
            half_edge_id: i,
            cos_dihedral: 0.,
        };
        i += 1;
    }
    edges
};

#[derive(Clone, Copy)]
struct Solid<'a> {
    poly: Poly<'a>,
    vertices: &'a [Vec3],
    edges: &'a [HullEdge],
    bounds: Aabb3,
    center: Vec3,
    radius: f32,
}

impl<'a> Solid<'a> {
    fn new(poly: Poly<'a>, corners: &'a mut [Vec3; 8]) -> Option<Self> {
        Some(match poly.core {
            Core::Hull(h, _) => Self {
                poly,
                vertices: h.vertices(),
                edges: &h.edges,
                bounds: h.aabb,
                center: h.centroid(),
                radius: h.inscribed_radius(),
            },
            Core::Box(b) => {
                let h = b.half_extents;
                *corners = core::array::from_fn(|i| box_vertex(h, i));
                Self {
                    poly,
                    vertices: corners,
                    edges: &BOX_EDGES,
                    bounds: Aabb3::new(-h, h),
                    center: Vec3::ZERO,
                    radius: min_f32(h.x, min_f32(h.y, h.z)),
                }
            }
            Core::Triangle(..) => return None,
        })
    }

    fn dots<const PLANES: bool>(self, d: Vec3, out: &mut [f32; NF]) {
        if let Core::Hull(h, _) = self.poly.core {
            h.face_dots::<PLANES>(d, self.poly.mode, out);
        } else {
            let h = self.bounds.max;
            for (i, (v, extent)) in [(d.x, h.x), (d.y, h.y), (d.z, h.z)].into_iter().enumerate() {
                let offset = if PLANES { extent } else { 0. };
                out[2 * i] = -v - offset;
                out[2 * i + 1] = v - offset;
            }
        }
    }

    fn support(self, d: Vec3) -> usize {
        if let Core::Hull(h, _) = self.poly.core {
            h.support_vertex_simd(d, self.poly.mode).0
        } else {
            usize::from(d.x >= 0.) | (usize::from(d.y >= 0.) << 1) | (usize::from(d.z >= 0.) << 2)
        }
    }

    fn edge(self, e: HullEdge) -> Edge {
        Edge {
            line: line(self.vertices, e),
            normals: [
                self.poly.local_normal(e.face0 as usize),
                self.poly.local_normal(e.face1 as usize),
            ],
            id: e.half_edge_id as usize,
        }
    }
}

fn line(vertices: &[Vec3], e: HullEdge) -> [Vec3; 2] {
    [
        vertices[e.origin as usize],
        vertices[e.twin_origin as usize],
    ]
}

#[derive(Clone, Copy)]
struct Frame {
    r: Mat3,
    p: Vec3,
}
impl Frame {
    fn point(self, v: Vec3) -> Vec3 {
        self.p + self.r.mul_vec3(v)
    }
}

#[derive(Clone, Copy)]
struct FaceHit {
    axis: FaceAxis,
    support: usize,
}

// At an exact vertex touch the defining face corner or edge endpoint can
// project a few ulps behind another vertex. Confirm borderline rejections
// against both full support intervals in the common frame.
fn verified_gap(a: Poly<'_>, b: Poly<'_>, n: Vec3, gap: f32, limit: f32, error: f32) -> f32 {
    if gap > limit && gap <= limit + error {
        a.gap(b, wide(n).normalize_or_zero()) as f32
    } else {
        gap
    }
}

fn faces(
    a: Solid<'_>,
    b: Solid<'_>,
    ab: Frame,
    delta: Vec3,
    radius_bound: f32,
    max_gap: f32,
    error: f32,
) -> Option<FaceHit> {
    let mut dots = [0.; NF];
    a.dots::<false>(delta, &mut dots);
    let dots = &dots[..a.poly.face_count()];
    let mut seed = 0;
    for i in 1..dots.len() {
        if dots[i] > dots[seed] {
            seed = i;
        }
    }
    let inv = ab.r.transpose();
    let test = |index| {
        let n = a.poly.local_normal(index);
        let support = b.support(-inv.mul_vec3(n));
        // Subtract a point on the plane before projecting to retain precision
        // for hulls cooked far from their local origin.
        let gap = (ab.point(b.vertices[support]) - a.poly.local_vertex(index, 0)).dot(n);
        let gap = if gap > max_gap {
            verified_gap(a.poly, b.poly, a.poly.tf.q.rotate(n), gap, max_gap, error)
        } else {
            gap
        };
        FaceHit {
            axis: FaceAxis { index, n, gap },
            support,
        }
    };
    let mut best = test(seed);
    if best.axis.gap > max_gap {
        return None;
    }
    let floor = min_f32(best.axis.gap, max_gap);
    for (i, &dot) in dots.iter().enumerate() {
        if i == seed || dot - radius_bound < max_f32(floor, best.axis.gap) {
            continue;
        }
        let hit = test(i);
        if hit.axis.gap > max_gap {
            return None;
        }
        if hit.axis.gap > best.axis.gap || (hit.axis.gap == best.axis.gap && i < best.axis.index) {
            best = hit;
        }
    }
    Some(best)
}

// Maximize projection over the normalized arc between the adjacent planes.
// After sorting, the interior extremum exists iff u >= 0. Compare squared
// heights without dividing by the squared sine of the dihedral angle.
#[inline]
fn test_edge_candidate_sorted(a1: f32, a2: f32, c: f32, bound: f32) -> bool {
    let hi = max_f32(a1, a2);
    let lo = min_f32(a1, a2);
    let u = lo - c * hi;
    let s = 1. - c * c;
    (hi >= bound) | ((u >= 0.) & ((u * u >= (bound - hi) * (bound + hi) * s) | (s < 1e-4)))
}

struct Candidates {
    indices: [u8; NE],
    len: usize,
}
impl Candidates {
    fn collect(a: Solid<'_>, center: Vec3, bound: f32) -> Self {
        let mut list = Self {
            indices: [0; NE],
            len: 0,
        };
        list.filter::<true>(a, center, bound);
        list
    }
    fn filter<const FIRST: bool>(&mut self, a: Solid<'_>, point: Vec3, bound: f32) {
        let mut planes = [0.; NF];
        a.dots::<true>(point, &mut planes);
        let mut count = 0;
        for i in 0..if FIRST { a.edges.len() } else { self.len } {
            let id = if FIRST { i } else { self.indices[i] as usize };
            let e = a.edges[id];
            self.indices[count] = id as u8;
            count += usize::from(test_edge_candidate_sorted(
                planes[e.face0 as usize],
                planes[e.face1 as usize],
                e.cos_dihedral,
                bound,
            ));
        }
        self.len = count;
    }
    fn slice(&self) -> &[u8] {
        &self.indices[..self.len]
    }
}

struct EdgeQuery<'a> {
    a: Solid<'a>,
    b: Solid<'a>,
    ca: &'a [u8],
    cb: &'a [u8],
    vertices: &'a [Vec3],
    r: Mat3,
    threshold: f32,
    max_gap: f32,
    error: f32,
}
impl SimdDispatch for EdgeQuery<'_> {
    type Output = Option<EdgeAxis>;
    #[inline(always)]
    fn call<S: Simd>(self, s: S) -> Self::Output {
        // Zero tails cannot strictly straddle an arc. Both backends reduce
        // hits in (B half-edge, A half-edge) order, including partial packets.
        let [mut dirs, mut left, mut right] =
            core::array::from_fn(|_| Directions([[0.; NE + 8]; 3]));
        for (i, &id) in self.ca.iter().enumerate() {
            let e = self.a.edge(self.a.edges[id as usize]);
            dirs.set(i, e.line[1] - e.line[0]);
            left.set(i, e.normals[0]);
            right.set(i, e.normals[1]);
        }
        let mut normals = [Vec3::ZERO; NF];
        for (i, n) in normals[..self.b.poly.face_count()].iter_mut().enumerate() {
            *n = self.r.mul_vec3(self.b.poly.local_normal(i));
        }
        let mut highest = self.threshold;
        let mut best = None;
        let zero = s.splat_f32(0.);
        for &id in self.cb {
            let e = self.b.edges[id as usize];
            let eb = Edge {
                line: line(self.vertices, e),
                normals: [normals[e.face0 as usize], normals[e.face1 as usize]],
                id: e.half_edge_id as usize,
            };
            let v = eb.line[1] - eb.line[0];
            for i in (0..self.ca.len()).step_by(S::LANES) {
                let x = s.mul(dirs.dot(s, i, eb.normals[0]), dirs.dot(s, i, eb.normals[1]));
                let y = s.mul(left.dot(s, i, v), right.dot(s, i, v));
                let mut hits = s.bitmask(s.mask_and(s.cmp_lt(x, zero), s.cmp_lt(y, zero)));
                while hits != 0 {
                    let id = self.ca[i + hits.trailing_zeros() as usize];
                    hits &= hits - 1;
                    let ea = self.a.edge(self.a.edges[id as usize]);
                    let u = ea.line[1] - ea.line[0];
                    let cross = u.cross(v);
                    let cross_sq = cross.length_squared();
                    let uv2 = u.length_squared() * v.length_squared();
                    let mut n = if cross_sq <= 1e-3 * uv2 {
                        unit(wide(u).cross(wide(v)))
                    } else {
                        cross.normalize_or_zero()
                    };
                    if n == Vec3::ZERO {
                        continue;
                    }
                    if !on_arc(ea, n) {
                        n = -n;
                    }
                    if !on_arc(ea, n) || !on_arc(eb, -n) {
                        continue;
                    }
                    let gap = if cross_sq <= PARALLEL_EDGE_SIN_SQ * uv2 {
                        let axis = wide(u).cross(wide(v)).normalize_or_zero();
                        self.a.poly.gap(
                            self.b.poly,
                            if wide(n).dot(axis) < 0. { -axis } else { axis },
                        ) as f32
                    } else {
                        (eb.line[0] - ea.line[0]).dot(n)
                    };
                    let gap =
                        verified_gap(self.a.poly, self.b.poly, n, gap, self.max_gap, self.error);
                    if gap > highest {
                        highest = gap;
                        best = Some(EdgeAxis {
                            gap,
                            n,
                            a: ea,
                            b: eb,
                        });
                        if gap > self.max_gap {
                            return best;
                        }
                    }
                }
            }
        }
        best
    }
}

pub(super) fn collide(a: Poly<'_>, b: Poly<'_>, limit: f32) -> Manifold3d {
    let ta = a.tf;
    let relative = Transform3 {
        p: ta.q.inv_rotate(b.tf.p - ta.p),
        q: ta.q.conjugate() * b.tf.q,
    };
    let a = Poly {
        tf: Transform3::IDENTITY,
        ..a
    };
    let b = Poly { tf: relative, ..b };
    let mut corners_a = [Vec3::ZERO; 8];
    let mut corners_b = [Vec3::ZERO; 8];
    let (Some(a), Some(b)) = (Solid::new(a, &mut corners_a), Solid::new(b, &mut corners_b)) else {
        return Manifold3d::default();
    };
    let mut patch = local_sat(a, b, limit);
    if patch.point_count != 0 {
        patch.normal = ta.q.rotate(patch.normal).flush_subnormal();
        for p in patch.points_mut() {
            p.point = world(ta, p.point);
        }
    }
    patch
}

fn local_sat(a: Solid<'_>, b: Solid<'_>, limit: f32) -> Manifold3d {
    let max_gap = limit + a.poly.margin() + b.poly.margin();
    let ab = Frame {
        r: Mat3::from_quat(b.poly.tf.q),
        p: b.poly.tf.p,
    };
    let inv = ab.r.transpose();
    let ba = Frame {
        r: inv,
        p: inv.mul_vec3(-ab.p),
    };
    let center_b = ab.point(b.center);
    let center_a = ba.point(a.center);
    let delta = center_b - a.center;
    let radius = a.radius + b.radius;
    // Include local coordinate scale for translated hulls and thin floors,
    // where centroid distance alone can underestimate cancellation error.
    let magnitude = |bounds: Aabb3| {
        let v = bounds.min.abs().max(bounds.max.abs());
        max_f32(v.x, max_f32(v.y, v.z))
    };
    let distance = delta.length();
    let error = 64. * f32::EPSILON * (magnitude(a.bounds) + magnitude(b.bounds) + distance);
    let slack = 0.001 * (distance + radius) + error;
    let radius_bound = radius - (LINEAR_SLOP + slack);
    let Some(fa) = faces(a, b, ab, delta, radius_bound, max_gap, error) else {
        return Manifold3d::default();
    };
    let Some(fb) = faces(b, a, ba, center_a - b.center, radius_bound, max_gap, error) else {
        return Manifold3d::default();
    };
    let gap = max_f32(fa.axis.gap, fb.axis.gap);
    let fb_axis = FaceAxis {
        n: ab.r.mul_vec3(fb.axis.n),
        ..fb.axis
    };
    let mut vertices = [Vec3::ZERO; NV];
    let transform = |dst: &mut [Vec3]| {
        for (v, &p) in dst.iter_mut().zip(b.vertices) {
            *v = ab.point(p);
        }
    };
    let bound = gap - (LINEAR_SLOP + slack);
    let mut ca = Candidates::collect(a, center_b, bound + b.radius);
    let mut cb = Candidates::collect(b, center_a, bound + a.radius);
    if ca.len * cb.len >= 40 {
        let probe_bound = gap - (0.1 * LINEAR_SLOP + slack);
        ca.filter::<false>(a, ab.point(b.vertices[fa.support]), probe_bound);
        cb.filter::<false>(b, ba.point(a.vertices[fb.support]), probe_bound);
    }
    let ready = ca.len != 0 && cb.len != 0;
    if ready {
        transform(&mut vertices);
    }
    let edge_axis = |threshold| {
        if !ready {
            return None;
        }
        dispatch_simd(
            SimdLevel::resolve(a.poly.mode),
            EdgeQuery {
                a,
                b,
                ca: ca.slice(),
                cb: cb.slice(),
                vertices: &vertices,
                r: ab.r,
                threshold,
                max_gap,
                error,
            },
        )
    };
    // A degenerate clip may need an independent projection check. The same
    // arc bounds apply without relying on any SIMD straddle decisions.
    let separated = || {
        ready
            && super::sat::separated_on_edges(
                a.poly,
                b.poly,
                max_gap,
                ca.slice()
                    .iter()
                    .map(|&i| line(a.vertices, a.edges[i as usize])),
                || {
                    cb.slice()
                        .iter()
                        .map(|&i| line(&vertices, b.edges[i as usize]))
                },
            )
    };
    if let Some(patch) = finish_sat::<16>(
        a.poly, b.poly, limit, fa.axis, fb_axis, edge_axis, separated,
    ) {
        return patch;
    }
    if !ready {
        transform(&mut vertices);
    }
    speculative_edges(a, b, &vertices, fa.axis, fb_axis, limit, max_gap)
}

// Every witness must be in both face slabs, even if only one face has
// positive separation. For A the upper limit comes from B's face and
// the lower limit from B's minimum projection on A's face (and vice versa).
#[derive(Clone, Copy, Default)]
struct Segment {
    line: [Vec3; 2],
    bounds: Aabb3,
    id: u8,
}
impl Segment {
    fn new(vertices: &[Vec3], e: HullEdge) -> Self {
        let [p, q] = line(vertices, e);
        Self {
            line: [p, q],
            bounds: Aabb3::new(p.min(q), p.max(q)),
            id: e.half_edge_id as u8,
        }
    }
    fn outside(self, n: Vec3, limit: f32) -> bool {
        self.line[0].dot(n) > limit && self.line[1].dot(n) > limit
    }
    fn distance_sq(self, b: Aabb3) -> f32 {
        (self.bounds.min - b.max)
            .max(b.min - self.bounds.max)
            .max(Vec3::ZERO)
            .length_squared()
    }
}

#[inline(never)]
fn speculative_edges(
    a: Solid<'_>,
    b: Solid<'_>,
    vertices: &[Vec3],
    fa: FaceAxis,
    fb: FaceAxis,
    limit: f32,
    max_gap: f32,
) -> Manifold3d {
    use super::{capsule::closest_segments, types::FeatureId3d};
    let plane = |p: Vec3, n: Vec3| {
        let pad = 32. * f32::EPSILON * (1. + max_gap + p.abs().dot(n.abs()));
        (p.dot(n), max_gap + pad)
    };
    let (da, ra) = plane(a.poly.local_vertex(fa.index, 0), fa.n);
    let (db, rb) = plane(b.poly.vertex(fb.index, 0), fb.n);
    let mut best = max_gap * max_gap;
    let mut result = Manifold3d::default();
    let mut cached = [Segment::default(); NE];
    let mut bounds = Aabb3::EMPTY;
    let mut count = 0;
    for &e in b.edges {
        let seg = Segment::new(vertices, e);
        if seg.outside(fa.n, da + ra)
            || seg.outside(-fb.n, rb - db - fb.gap)
            || seg.distance_sq(a.bounds) > best
        {
            continue;
        }
        bounds = bounds.union(seg.bounds);
        cached[count] = seg;
        count += 1;
    }
    if count == 0 {
        return result;
    }
    for &e in a.edges {
        let ea = Segment::new(a.vertices, e);
        if ea.outside(fb.n, db + rb)
            || ea.outside(-fa.n, ra - da - fa.gap)
            || ea.distance_sq(bounds) > best
        {
            continue;
        }
        for &eb in &cached[..count] {
            if ea.distance_sq(eb.bounds) > best {
                continue;
            }
            let (x, y) = closest_segments(ea.line, eb.line);
            let d = (y - x).length_squared();
            if d < best || (d == best && result.point_count == 0) {
                best = d;
                let n = crate::unit_or(y - x, fa.n);
                result = Manifold3d::with_normal(n);
                result.add(
                    a.poly.tf,
                    b.poly.tf,
                    x + n * a.poly.margin(),
                    y - n * b.poly.margin(),
                    FeatureId3d::new(7, ea.id, eb.id, false),
                    limit,
                );
            }
        }
    }
    result
}
