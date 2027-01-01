//! Hull SAT in A's coordinates. Only the final patch leaves this frame.
#[cfg(test)]
mod tests;
use super::{
    AxisHint, HullFeature,
    poly::{Core, Edge, Poly},
    sat::{Directions, EdgeAxis, FaceAxis, FaceChoice, finish_sat, on_arc},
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

    #[inline(always)]
    fn dots<S: Simd, const PLANES: bool>(self, s: S, d: Vec3, out: &mut [f32]) {
        if let Core::Hull(h, _) = self.poly.core {
            h.face_dots::<S, PLANES>(s, d, out);
        } else {
            let h = self.bounds.max;
            for (i, (v, extent)) in [(d.x, h.x), (d.y, h.y), (d.z, h.z)].into_iter().enumerate() {
                let offset = if PLANES { extent } else { 0. };
                out[2 * i] = -v - offset;
                out[2 * i + 1] = v - offset;
            }
        }
    }

    #[inline(always)]
    fn support_max_dot<S: Simd>(self, s: S, d: Vec3) -> f32 {
        if let Core::Hull(h, _) = self.poly.core {
            h.support_max_dot(s, d)
        } else {
            self.bounds.max.dot(d.abs())
        }
    }

    #[inline(always)]
    fn support<S: Simd>(self, s: S, d: Vec3) -> usize {
        if let Core::Hull(h, _) = self.poly.core {
            h.support_index_with_simd(s, d)
        } else {
            usize::from(d.x >= 0.) | (usize::from(d.y >= 0.) << 1) | (usize::from(d.z >= 0.) << 2)
        }
    }

    fn edge_index(self, id: usize) -> u8 {
        match self.poly.core {
            Core::Hull(h, _) => h.undirected_edge_id(id) as u8,
            _ => id as u8,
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
    // Reference normal in the incident solid's frame. Reuse the exact
    // projection direction when resolving ties for probing and clipping.
    local_n: Vec3,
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

#[derive(Clone, Copy)]
struct FaceBounds {
    radius_bound: f32,
    max_gap: f32,
    error: f32,
}

impl FaceBounds {
    #[inline(always)]
    fn test<S: Simd, const INDEX: bool>(
        self,
        s: S,
        a: Solid<'_>,
        b: Solid<'_>,
        ab: Frame,
        inv: Mat3,
        index: usize,
    ) -> FaceHit {
        let Self { max_gap, error, .. } = self;
        let n = a.poly.local_normal(index);
        let local_n = inv.mul_vec3(n);
        // Subtract the reference corner before projecting. The cooked
        // offset was rounded separately and can lose a translated gap.
        let plane_sep = (ab.p - a.poly.local_vertex(index, 0)).dot(n);
        let (projection, support) = if !INDEX {
            (b.support_max_dot(s, -local_n), 0)
        } else if let Core::Hull(h, _) = b.poly.core {
            h.support_projection::<S, true>(s, -local_n)
        } else {
            (b.support_max_dot(s, -local_n), b.support(s, -local_n))
        };
        let gap = plane_sep - projection;
        let gap = if gap > max_gap {
            verified_gap(a.poly, b.poly, a.poly.tf.q.rotate(n), gap, max_gap, error)
        } else {
            gap
        };
        FaceHit {
            axis: FaceAxis { index, n, gap },
            local_n,
            support,
        }
    }

    #[inline(always)]
    fn rejects<S: Simd>(self, s: S, a: Solid<'_>, b: Solid<'_>, ab: Frame, index: u8) -> bool {
        let i = index as usize;
        if i >= a.poly.face_count() || !self.max_gap.is_finite() || !self.error.is_finite() {
            return false;
        }
        // The seed is unconditional. Every other face is skipped only below
        // max(floor,best), which cannot exceed max_gap before a rejection.
        // Match face_dots' (x + y) + z, including the B-in-A inverse frame.
        let dot = a.poly.local_normal(i).dot(ab.point(b.center) - a.center);
        let bound = dot - self.radius_bound;
        if !bound.is_finite() || bound < self.max_gap {
            return false;
        }
        let gap = self
            .test::<S, false>(s, a, b, ab, ab.r.transpose(), i)
            .axis
            .gap;
        gap.is_finite() && gap > self.max_gap
    }
}

#[derive(Clone, Copy)]
struct FaceProbe {
    hit: FaceHit,
    support: u8,
    incident: u8,
}

// Every visited vertex supplies a lower bound on max(dot), hence an upper
// bound on separation. Never accept a local maximum as the exact support:
// rounding can change both the maximum and the first vertex on a plateau.
// Only strict losers bypass SIMD. All ties and winners use the cold reduction.
#[inline]
fn loses_to_support(
    h: &crate::ConvexHull3d,
    d: Vec3,
    plane: f32,
    best: FaceHit,
    probe: Option<FaceProbe>,
) -> bool {
    let vertices = h.vertices();
    let floor = best.axis.gap;
    if plane - vertices[best.support].dot(d) < floor {
        return true;
    }
    let Some(probe) = probe else { return false };
    if let Some(v) = vertices.get(probe.support as usize)
        && plane - v.dot(d) < floor
    {
        return true;
    }
    // Small hulls are cheaper to scan in one or two packets. On larger
    // ones start at the last incident polygon and climb the vertex fan.
    let Some(face) = h.faces().get(probe.incident as usize) else {
        return false;
    };
    let edges = h.half_edges();
    let mut start = face.first_edge;
    let mut high = vertices[edges[start as usize].origin as usize].dot(d);
    if plane - high < floor {
        return true;
    }
    for _ in 0..8 {
        let e = edges[start as usize];
        let twin = edges[e.twin as usize];
        let dot = vertices[twin.origin as usize].dot(d);
        if plane - dot < floor {
            return true;
        }
        if dot > high {
            start = e.twin;
            high = dot;
        }
        start = edges[edges[start as usize].twin as usize].next;
    }
    false
}

#[inline(always)]
fn seed_face<S: Simd>(simd: S, dots: &[f32], count: usize, probe: Option<FaceProbe>) -> usize {
    let mut seed = 0;
    if let Some(probe) = probe
        && dots[0].is_finite()
        && dots[probe.hit.axis.index].is_finite()
    {
        seed = probe.hit.axis.index;
    }
    for base in (0..count).step_by(S::LANES) {
        let packet = simd.load_f32s(&dots[base..]);
        let threshold = simd.splat_f32(dots[seed]);
        let mut mask = if base < seed {
            simd.bitmask(simd.cmp_ge(packet, threshold))
        } else {
            simd.bitmask(simd.cmp_gt(packet, threshold))
        };
        while mask != 0 {
            let index = base + mask.trailing_zeros() as usize;
            if index >= count {
                break;
            }
            if dots[index] > dots[seed] || (dots[index] == dots[seed] && index < seed) {
                seed = index;
            }
            mask &= mask - 1;
        }
    }
    seed
}

#[allow(clippy::too_many_arguments)]
#[inline(always)]
fn faces<S: Simd>(
    s: S,
    a: Solid<'_>,
    b: Solid<'_>,
    ab: Frame,
    bounds: FaceBounds,
    initial_floor: f32,
    dots: &mut [f32],
    probe: Option<FaceProbe>,
) -> Result<FaceHit, FaceAxis> {
    let FaceBounds {
        radius_bound,
        max_gap,
        ..
    } = bounds;
    a.dots::<S, false>(s, ab.point(b.center) - a.center, dots);
    let count = a.poly.face_count();
    let seed = seed_face(s, dots, count, probe);
    let inv = ab.r.transpose();
    // Consume a precomputed active face only in its original position. In
    // particular the losing B face can still affect speculative edge slabs.
    let mut best = match probe {
        Some(p) if p.hit.axis.index == seed => p.hit,
        _ => bounds.test::<S, true>(s, a, b, ab, inv, seed),
    };
    if best.axis.gap > max_gap {
        return Err(best.axis);
    }
    // B only needs to beat A or reject the pair. Keep a real B face
    // even when the seed is below A, for the probe and speculative slabs.
    let floor = min_f32(max_f32(initial_floor, best.axis.gap), max_gap);
    let radius = s.splat_f32(radius_bound);
    for base in (0..count).step_by(S::LANES) {
        let upper = s.sub(s.load_f32s(&dots[base..]), radius);
        let threshold = s.splat_f32(max_f32(floor, best.axis.gap));
        let mut mask = !s.bitmask(s.cmp_lt(upper, threshold)) & ((1 << S::LANES) - 1);
        while mask != 0 {
            let i = base + mask.trailing_zeros() as usize;
            if i >= count {
                break;
            }
            mask &= mask - 1;
            if i == seed || dots[i] - radius_bound < max_f32(floor, best.axis.gap) {
                continue;
            }
            let hit = if let Some(p) = probe
                && p.hit.axis.index == i
            {
                p.hit
            } else {
                if let Core::Hull(h, _) = b.poly.core
                    && b.vertices.len() >= 24
                {
                    let n = a.poly.local_normal(i);
                    let plane = (ab.p - a.poly.local_vertex(i, 0)).dot(n);
                    if loses_to_support(h, -inv.mul_vec3(n), plane, best, probe) {
                        continue;
                    }
                }
                bounds.test::<S, true>(s, a, b, ab, inv, i)
            };
            if hit.axis.gap > max_gap {
                return Err(hit.axis);
            }
            if hit.axis.gap > best.axis.gap
                || (hit.axis.gap == best.axis.gap && i < best.axis.index)
            {
                best = hit;
            }
        }
    }
    Ok(best)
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

#[inline(always)]
fn project_plane<S: Simd>(s: S, plane: &[[f32; 8]; 4], i: usize, p: Vec3) -> S::F32s {
    let x = s.mul(s.load_f32s(&plane[0][i..]), s.splat_f32(p.x));
    let y = s.mul(s.load_f32s(&plane[1][i..]), s.splat_f32(p.y));
    let z = s.mul(s.load_f32s(&plane[2][i..]), s.splat_f32(p.z));
    s.sub(s.add(s.add(x, y), z), s.load_f32s(&plane[3][i..]))
}

// Same predicate and arithmetic order as test_edge_candidate_sorted.
#[inline(always)]
fn arc_mask<S: Simd>(s: S, a: S::F32s, b: S::F32s, c: S::F32s, bound: S::F32s) -> u32 {
    let hi = s.max(a, b);
    let lo = s.min(a, b);
    let u = s.sub(lo, s.mul(c, hi));
    let sin_sq = s.sub(s.splat_f32(1.), s.mul(c, c));
    let rhs = s.mul(s.mul(s.sub(bound, hi), s.add(bound, hi)), sin_sq);
    let interior = s.mask_or(
        s.cmp_ge(s.mul(u, u), rhs),
        s.cmp_lt(sin_sq, s.splat_f32(1e-4)),
    );
    s.bitmask(s.mask_or(
        s.cmp_ge(hi, bound),
        s.mask_and(s.cmp_ge(u, s.splat_f32(0.)), interior),
    ))
}

struct Candidates {
    indices: [u8; NE],
    len: usize,
}
impl Candidates {
    #[inline(always)]
    fn collect<S: Simd>(s: S, a: Solid<'_>, center: Vec3, bound: f32, planes: &mut [f32]) -> Self {
        let mut list = Self {
            indices: [0; NE],
            len: 0,
        };
        if let Core::Hull(h, _) = a.poly.core {
            let threshold = s.splat_f32(bound);
            for (packet, data) in h.edge_planes.iter().enumerate() {
                for i in (0..8).step_by(S::LANES) {
                    let base = packet * 8 + i;
                    let x = project_plane(s, &data.planes[0], i, center);
                    let y = project_plane(s, &data.planes[1], i, center);
                    let c = s.load_f32s(&data.cosine[i..]);
                    let mut hits = arc_mask(s, x, y, c, threshold);
                    while hits != 0 {
                        let id = base + hits.trailing_zeros() as usize;
                        if id >= a.edges.len() {
                            break;
                        }
                        list.indices[list.len] = id as u8;
                        list.len += 1;
                        hits &= hits - 1;
                    }
                }
            }
        } else {
            list.filter::<S, true>(s, a, center, bound, planes);
        }
        list
    }
    #[inline(always)]
    fn filter<S: Simd, const FIRST: bool>(
        &mut self,
        s: S,
        a: Solid<'_>,
        point: Vec3,
        bound: f32,
        planes: &mut [f32],
    ) {
        a.dots::<S, true>(s, point, planes);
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
    vertices: Option<&'a [Vec3]>,
    ab: Frame,
    threshold: f32,
    max_gap: f32,
    error: f32,
}
impl EdgeQuery<'_> {
    fn probe(&self, active: HullFeature) -> Option<EdgeAxis> {
        let HullFeature::Edge { a, b } = active else {
            return None;
        };
        if !self.ca.contains(&a) || !self.cb.contains(&b) {
            return None;
        }
        let ea = self.a.edge(self.a.edges[a as usize]);
        let local = self.b.edge(self.b.edges[b as usize]);
        let eb = Edge {
            line: local.line.map(|point| self.ab.point(point)),
            normals: local.normals.map(|normal| self.ab.r.mul_vec3(normal)),
            id: local.id,
        };
        let dir_a = ea.line[1] - ea.line[0];
        let dir_b = eb.line[1] - eb.line[0];
        if dir_a.dot(eb.normals[0]) * dir_a.dot(eb.normals[1]) < 0.
            && dir_b.dot(ea.normals[0]) * dir_b.dot(ea.normals[1]) < 0.
        {
            self.refine(ea, dir_a, eb, dir_b)
        } else {
            None
        }
    }

    #[inline(always)]
    fn run<S: Simd>(&self, s: S, active: HullFeature) -> Option<EdgeAxis> {
        let probe = self.probe(active);
        if let Some(axis) = probe
            && axis.gap > self.max_gap
        {
            return probe;
        }
        match self.ca.len() {
            0..=8 => self.edge_query_cap::<S, 8>(s, probe),
            9..=16 => self.edge_query_cap::<S, 16>(s, probe),
            17..=32 => self.edge_query_cap::<S, 32>(s, probe),
            _ => self.edge_query_cap::<S, NE>(s, probe),
        }
    }

    #[inline(always)]
    fn edge_query_cap<S: Simd, const CAP: usize>(
        &self,
        s: S,
        probe: Option<EdgeAxis>,
    ) -> Option<EdgeAxis> {
        debug_assert!(self.ca.len() <= CAP && CAP.is_multiple_of(S::LANES));
        // Zero tails cannot strictly straddle an arc. Both backends reduce
        // hits in (B half-edge, A half-edge) order, including partial packets.
        let [mut dirs, mut left, mut right] = core::array::from_fn(|_| Directions([[0.; CAP]; 3]));
        for (i, &id) in self.ca.iter().enumerate() {
            let e = self.a.edges[id as usize];
            let [p, q] = line(self.a.vertices, e);
            dirs.set(i, q - p);
            left.set(i, self.a.poly.local_normal(e.face0 as usize));
            right.set(i, self.a.poly.local_normal(e.face1 as usize));
        }
        let mut normals;
        let prepared = if let Some(vertices) = self.vertices {
            normals = [Vec3::ZERO; NF];
            for (i, n) in normals[..self.b.poly.face_count()].iter_mut().enumerate() {
                *n = self.ab.r.mul_vec3(self.b.poly.local_normal(i));
            }
            Some((vertices, &normals))
        } else {
            None
        };
        let mut highest = self.threshold;
        let mut best = None;
        let zero = s.splat_f32(0.);
        for &id in self.cb {
            let e = self.b.edges[id as usize];
            let eb = if let Some((vertices, normals)) = prepared {
                Edge {
                    line: line(vertices, e),
                    normals: [normals[e.face0 as usize], normals[e.face1 as usize]],
                    id: e.half_edge_id as usize,
                }
            } else {
                let local = self.b.edge(e);
                Edge {
                    line: local.line.map(|p| self.ab.point(p)),
                    normals: local.normals.map(|n| self.ab.r.mul_vec3(n)),
                    id: local.id,
                }
            };
            let v = eb.line[1] - eb.line[0];
            for i in (0..self.ca.len()).step_by(S::LANES) {
                let packet = dirs.packet(s, i);
                let x = s.mul(packet.dot(s, eb.normals[0]), packet.dot(s, eb.normals[1]));
                let y = s.mul(left.dot(s, i, v), right.dot(s, i, v));
                let mut hits = s.bitmask(s.mask_and(s.cmp_lt(x, zero), s.cmp_lt(y, zero)));
                while hits != 0 {
                    let lane = i + hits.trailing_zeros() as usize;
                    hits &= hits - 1;
                    // Reuse the exact packed direction and normals. Only witnesses
                    // and the feature ID need the original topology.
                    let e = self.a.edges[self.ca[lane] as usize];
                    let ea = Edge {
                        line: line(self.a.vertices, e),
                        normals: [left.get(lane), right.get(lane)],
                        id: e.half_edge_id as usize,
                    };
                    let axis = if let Some(hit) = probe
                        && hit.a.id == ea.id
                        && hit.b.id == eb.id
                    {
                        hit
                    } else if let Some(hit) = self.refine(ea, dirs.get(lane), eb, v) {
                        hit
                    } else {
                        continue;
                    };
                    let gap = axis.gap;
                    if gap > highest {
                        highest = gap;
                        best = Some(axis);
                        if gap > self.max_gap {
                            return best;
                        }
                    }
                }
            }
        }
        best
    }

    fn refine(&self, ea: Edge, u: Vec3, eb: Edge, v: Vec3) -> Option<EdgeAxis> {
        let cross = u.cross(v);
        let cross_sq = cross.length_squared();
        let uv2 = u.length_squared() * v.length_squared();
        let mut n = if cross_sq <= 1e-3 * uv2 {
            unit(wide(u).cross(wide(v)))
        } else {
            cross.normalize_or_zero()
        };
        if n == Vec3::ZERO {
            return None;
        }
        if !on_arc(ea, n) {
            n = -n;
            if !on_arc(ea, n) {
                return None;
            }
        }
        if !on_arc(eb, -n) {
            return None;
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
        let gap = verified_gap(self.a.poly, self.b.poly, n, gap, self.max_gap, self.error);
        Some(EdgeAxis {
            gap,
            n,
            a: ea,
            b: eb,
        })
    }
}

pub(super) fn collide(a: Poly<'_>, b: Poly<'_>, limit: f32) -> Manifold3d {
    collide_with_hint(a, b, limit, &mut AxisHint::None, &mut HullFeature::None)
}

pub(super) fn collide_with_hint(
    a: Poly<'_>,
    b: Poly<'_>,
    limit: f32,
    hint: &mut AxisHint,
    feature: &mut HullFeature,
) -> Manifold3d {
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
    let mut patch = dispatch_simd(
        SimdLevel::resolve(a.poly.mode),
        LocalSat {
            a,
            b,
            limit,
            hint,
            feature,
        },
    );
    if patch.point_count != 0 {
        patch.normal = ta.q.rotate(patch.normal).flush_subnormal();
        for p in patch.points_mut() {
            p.point = world(ta, p.point);
        }
    }
    patch
}

struct LocalSat<'a> {
    a: Solid<'a>,
    b: Solid<'a>,
    limit: f32,
    hint: &'a mut AxisHint,
    feature: &'a mut HullFeature,
}
impl SimdDispatch for LocalSat<'_> {
    type Output = Manifold3d;
    #[inline(always)]
    fn call<S: Simd>(self, s: S) -> Self::Output {
        local_sat(s, self.a, self.b, self.limit, self.hint, self.feature)
    }
}

#[inline(always)]
fn local_sat<S: Simd>(
    s: S,
    a: Solid<'_>,
    b: Solid<'_>,
    limit: f32,
    hint: &mut AxisHint,
    feature: &mut HullFeature,
) -> Manifold3d {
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
    let bounds = FaceBounds {
        radius_bound,
        max_gap,
        error,
    };
    let active = core::mem::take(feature);
    let separated = match *hint {
        AxisHint::FaceA(i) => bounds.rejects(s, a, b, ab, i),
        AxisHint::FaceB(i) => bounds.rejects(s, b, a, ba, i),
        AxisHint::None => false,
    };
    if separated {
        return Manifold3d::default();
    }
    // A miss has no influence on seeding, pruning, or tie-breaking.
    *hint = AxisHint::None;
    let mut probes = [None; 2];
    if let HullFeature::Face {
        on_b,
        index,
        support,
        incident,
    } = active
    {
        let (reference, other, frame) = if on_b { (b, a, ba) } else { (a, b, ab) };
        let i = index as usize;
        if i < reference.poly.face_count() {
            let hit = bounds.test::<S, true>(s, reference, other, frame, frame.r.transpose(), i);
            // A cold search cannot skip this face before a rejection if its
            // center bound reaches max_gap (same certificate as rejects).
            if hit.axis.gap > max_gap
                && hit.axis.gap.is_finite()
                && error.is_finite()
                && hit.axis.n.dot(frame.point(other.center) - reference.center) - radius_bound
                    >= max_gap
            {
                *hint = if on_b {
                    AxisHint::FaceB(index)
                } else {
                    AxisHint::FaceA(index)
                };
                return Manifold3d::default();
            }
            probes[usize::from(on_b)] = Some(FaceProbe {
                hit,
                support,
                incident,
            });
        }
    }
    // Face projections and both candidate passes consume the same scratch
    // sequentially. Every call overwrites all active lanes before reading.
    let mut small;
    let mut large;
    let scratch: &mut [f32] = if a.poly.face_count().max(b.poly.face_count()) <= 64 {
        small = [0.; 64];
        &mut small
    } else {
        large = [0.; NF];
        &mut large
    };
    let fa = match faces(s, a, b, ab, bounds, f32::NEG_INFINITY, scratch, probes[0]) {
        Ok(hit) => hit,
        Err(axis) => {
            if axis.gap.is_finite() {
                *hint = AxisHint::FaceA(axis.index as u8);
            }
            return Manifold3d::default();
        }
    };
    let fb = match faces(s, b, a, ba, bounds, fa.axis.gap, scratch, probes[1]) {
        Ok(hit) => hit,
        Err(axis) => {
            if axis.gap.is_finite() {
                *hint = AxisHint::FaceB(axis.index as u8);
            }
            return Manifold3d::default();
        }
    };
    let fb_axis = FaceAxis {
        n: fb.local_n,
        ..fb.axis
    };
    let choice = FaceChoice::new(b.poly, fa.axis, fb_axis);
    let gap = choice.gap;
    let bound = gap - (LINEAR_SLOP + slack);
    let mut ca = Candidates::collect(s, a, center_b, bound + b.radius, scratch);
    let mut cb = Candidates::collect(s, b, center_a, bound + a.radius, scratch);
    if ca.len * cb.len >= 40 {
        let probe_bound = gap - (0.1 * LINEAR_SLOP + slack);
        ca.filter::<S, false>(s, a, ab.point(b.vertices[fa.support]), probe_bound, scratch);
        cb.filter::<S, false>(s, b, ba.point(a.vertices[fb.support]), probe_bound, scratch);
    }
    let incident = |use_fb: bool| {
        let hit = if use_fb { fb } else { fa };
        let other = if use_fb { a } else { b };
        let face = match other.poly.core {
            Core::Hull(h, _) => h.find_incident_face_from_vertex(hit.support, hit.local_n),
            _ => 0,
        };
        *feature = HullFeature::Face {
            on_b: use_fb,
            index: hit.axis.index as u8,
            support: hit.support as u8,
            incident: face as u8,
        };
        Some(super::sat::IncidentVertex {
            index: hit.support,
            face,
        })
    };
    let ready = ca.len != 0 && cb.len != 0;
    let transform = || {
        let mut vertices = [Vec3::ZERO; NV];
        for (v, &p) in vertices.iter_mut().zip(b.vertices) {
            *v = ab.point(p);
        }
        vertices
    };
    let storage;
    let vertices = if ready && cb.len > 8 {
        storage = transform();
        Some(storage.as_slice())
    } else {
        None
    };
    // Run the packet loop directly inside the dispatched kernel. An
    // out-of-line closure can lose the AVX2 target feature on x86_64.
    let edge_axis = if ready {
        let threshold = choice.edge_threshold(max_gap);
        EdgeQuery {
            a,
            b,
            ca: ca.slice(),
            cb: cb.slice(),
            vertices,
            ab,
            threshold,
            max_gap,
            error,
        }
        .run(s, active)
    } else {
        None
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
                    cb.slice().iter().map(|&i| {
                        let e = b.edges[i as usize];
                        match vertices {
                            Some(v) => line(v, e),
                            None => line(b.vertices, e).map(|p| ab.point(p)),
                        }
                    })
                },
            )
    };
    if let Some(patch) = finish_sat::<16>(
        a.poly, b.poly, limit, choice, edge_axis, separated, incident,
    ) {
        if let Some(edge) = edge_axis
            && (edge.gap > max_gap
                || (patch.point_count != 0 && patch.points[0].feature_id.0 >> 16 == 3))
        {
            *feature = HullFeature::Edge {
                a: a.edge_index(edge.a.id),
                b: b.edge_index(edge.b.id),
            };
        } else if patch.point_count == 0 {
            *feature = HullFeature::None;
        }
        return patch;
    }
    *feature = HullFeature::None;
    let fallback;
    let vertices = match vertices {
        Some(v) => v,
        None => {
            fallback = transform();
            &fallback
        }
    };
    speculative_edges(a, b, vertices, fa.axis, fb_axis, limit, max_gap)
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
