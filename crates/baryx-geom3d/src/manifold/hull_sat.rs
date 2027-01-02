//! Hull SAT in A's coordinates. Only the final patch leaves this frame.
#[cfg(test)]
mod tests;
use super::{
    AxisHint, HullFeature,
    poly::{Core, Edge, Poly},
    sat::{Directions, EdgeAxis, FaceAxis, FaceChoice, finish_sat, on_arc},
    types::{FeatureId3d, LINEAR_SLOP, Manifold3d, PARALLEL_EDGE_SIN_SQ},
};
use crate::{
    ConvexHull3d, MAX_FAST_HULL_EDGES as NE, MAX_FAST_HULL_FACES as NF,
    MAX_FAST_HULL_VERTICES as NV, Plane3,
    hull::{HullEdge, box_vertex},
    precision::{unit, wide},
    unit_or, world,
};
use baryx_foundation::{
    math::{Aabb3, Mat3, Transform3, Vec3, max_f32, min_f32, sqrt_f32},
    simd::{MAX_SIMD_LANES, Simd, SimdDispatch, SimdLevel, SimdMode, dispatch_simd},
};

// Match Poly::local_edge's axis and corner bits, including its feature IDs,
// while orienting `(face0, face1)` so `(n0 × n1) · (twin_origin - origin) > 0`
// (matching CCW half-edge orientation in `ConvexHull3d`).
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
        let (face0, face1) = if u != v {
            (2 * k + v, 2 * j + u)
        } else {
            (2 * j + u, 2 * k + v)
        };
        edges[i as usize] = HullEdge {
            origin,
            twin_origin: origin | (1 << axis),
            face0,
            face1,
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
    #[inline(always)]
    fn from_hull(h: &'a ConvexHull3d, tf: Transform3, mode: SimdMode, extra_margin: f32) -> Self {
        Self {
            poly: Poly {
                core: Core::Hull(h, None),
                tf,
                mode,
                extra_margin,
            },
            vertices: h.vertices(),
            edges: &h.edges,
            bounds: h.aabb,
            center: h.centroid(),
            radius: h.inscribed_radius(),
        }
    }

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
    fn plane(self, index: usize) -> Plane3 {
        if let Core::Hull(h, _) = self.poly.core {
            h.planes()[index]
        } else {
            let h = self.bounds.max;
            Plane3 {
                normal: self.poly.local_normal(index),
                offset: [h.x, h.y, h.z][index / 2],
            }
        }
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
}

#[inline(always)]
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
    #[inline(always)]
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
}

// At an exact vertex touch or on a translated hull, `ab.p.dot(n) - plane.offset`
// or an edge endpoint can round by a few ulps across `limit`. Confirm borderline
// gaps on both sides of `limit` against both full support intervals in f64.
#[inline]
fn verified_gap(a: Poly<'_>, b: Poly<'_>, n: Vec3, gap: f32, limit: f32, error: f32) -> f32 {
    if gap > limit - error && gap <= limit + error {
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
    fn test<S: Simd>(
        self,
        s: S,
        a: Solid<'_>,
        b: Solid<'_>,
        ab: Frame,
        inv: Mat3,
        index: usize,
    ) -> FaceHit {
        let Self { max_gap, error, .. } = self;
        let plane = a.plane(index);
        let n = plane.normal;
        let local_n = inv.mul_vec3(n);
        let plane_sep = ab.p.dot(n) - plane.offset;
        let projection = b.support_max_dot(s, -local_n);
        let gap = plane_sep - projection;
        let gap = if gap > max_gap - error && gap <= max_gap + error {
            verified_gap(a.poly, b.poly, a.poly.tf.q.rotate(n), gap, max_gap, error)
        } else {
            gap
        };
        FaceHit {
            axis: FaceAxis { index, n, gap },
            local_n,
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
        let dot = a.plane(i).normal.dot(ab.point(b.center) - a.center);
        let bound = dot - self.radius_bound;
        if !bound.is_finite() || bound < self.max_gap {
            return false;
        }
        let gap = self.test(s, a, b, ab, ab.r.transpose(), i).axis.gap;
        gap.is_finite() && gap > self.max_gap
    }

    #[inline]
    fn rejects_edge(self, a: Solid<'_>, b: Solid<'_>, ab: Frame, ea_idx: u8, eb_idx: u8) -> bool {
        let (i, j) = (ea_idx as usize, eb_idx as usize);
        if i >= a.edges.len()
            || j >= b.edges.len()
            || !self.max_gap.is_finite()
            || !self.error.is_finite()
        {
            return false;
        }
        let ea = a.edges[i];
        let eb = b.edges[j];
        let av0 = a.vertices[ea.origin as usize];
        let av1 = a.vertices[ea.twin_origin as usize];
        let d = av1 - av0;
        let n0 = a.plane(ea.face0 as usize).normal;
        let n1 = a.plane(ea.face1 as usize).normal;
        let n_c = -ab.r.mul_vec3(b.plane(eb.face0 as usize).normal);
        let n_d = -ab.r.mul_vec3(b.plane(eb.face1 as usize).normal);
        let bv0 = -ab.point(b.vertices[eb.origin as usize]);
        let bv1 = -ab.point(b.vertices[eb.twin_origin as usize]);
        let dc = bv1 - bv0;

        let cba = n_c.dot(d);
        let dba = n_d.dot(d);
        let adc = n0.dot(dc);
        let bdc = n1.dot(dc);
        if !(cba * dba < 0.0 && adc * bdc < 0.0 && cba * bdc < 0.0) {
            return false;
        }
        let max_cd = max_f32(cba * cba, dba * dba);
        let tol = PARALLEL_EDGE_SIN_SQ * d.length_squared();
        if !max_cd.is_finite() || !tol.is_finite() || max_cd <= tol {
            return false;
        }
        let t = -cba / (dba - cba);
        let n_raw = n_c + (n_d - n_c) * t;
        let len2 = n_raw.length_squared();
        if !len2.is_finite() || len2 <= 1.0e-12 {
            return false;
        }
        let n = n_raw * (1.0 / sqrt_f32(len2));
        let sep = -(av0 + bv0).dot(n);
        if !(sep.is_finite() && sep > self.max_gap) {
            return false;
        }
        let gap = if sep <= self.max_gap + self.error {
            verified_gap(a.poly, b.poly, n, sep, self.max_gap, self.error)
        } else {
            sep
        };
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
fn loses_to_support(h: &ConvexHull3d, d: Vec3, plane: f32, floor: f32, probe: FaceProbe) -> bool {
    let vertices = h.vertices();
    if let Some(v) = vertices.get(probe.support as usize)
        && plane - v.dot(d) < floor
    {
        return true;
    }
    // Small and medium hulls (< 64 vertices) are faster to scan in SIMD packets
    // than to chase serial half-edge pointers.
    if vertices.len() < 64 {
        return false;
    }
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
        _ => bounds.test(s, a, b, ab, inv, seed),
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
                if let (Some(p), Core::Hull(h, _)) = (probe, b.poly.core) {
                    let pl = a.plane(i);
                    let plane_sep = ab.p.dot(pl.normal) - pl.offset;
                    if loses_to_support(h, -inv.mul_vec3(pl.normal), plane_sep, best.axis.gap, p) {
                        continue;
                    }
                }
                bounds.test(s, a, b, ab, inv, i)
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
    /// Converts `dots[i] = n[i]·(other_center - self.center)` from `faces()` into
    /// `plane_sep[i] = dots[i] + (n[i]·self.center - offset[i])` in SIMD adds and
    /// collects candidate edges without separate `EdgePlanes` dot packets.
    #[inline(always)]
    fn collect_from_dots<S: Simd>(s: S, a: Solid<'_>, dots: &mut [f32], bound: f32) -> Self {
        let mut list = Self {
            indices: [0; NE],
            len: 0,
        };
        if let Core::Hull(h, _) = a.poly.core {
            for i in (0..h.face_nx.len()).step_by(S::LANES) {
                let d = s.load_f32s(&dots[i..]);
                let c = s.load_f32s(&h.face_centroid_sep[i..]);
                s.store_f32s(s.add(d, c), &mut dots[i..]);
            }
            let threshold = s.splat_f32(bound);
            let edge_count = a.edges.len();
            let mut f0_vals = [0.0f32; MAX_SIMD_LANES];
            let mut f1_vals = [0.0f32; MAX_SIMD_LANES];
            for base in (0..edge_count).step_by(S::LANES) {
                let lane_count = (edge_count - base).min(S::LANES);
                for k in 0..lane_count {
                    let e = a.edges[base + k];
                    f0_vals[k] = dots[e.face0 as usize];
                    f1_vals[k] = dots[e.face1 as usize];
                }
                let x = s.load_f32s(&f0_vals);
                let y = s.load_f32s(&f1_vals);
                let c = s.load_f32s(&h.edge_cos[base..]);
                let mut hits = arc_mask(s, x, y, c, threshold);
                while hits != 0 {
                    let id = base + hits.trailing_zeros() as usize;
                    if id >= edge_count {
                        break;
                    }
                    list.indices[list.len] = id as u8;
                    list.len += 1;
                    hits &= hits - 1;
                }
            }
        } else {
            let h = a.bounds.max;
            for (k, extent) in [h.x, h.y, h.z].into_iter().enumerate() {
                dots[2 * k] -= extent;
                dots[2 * k + 1] -= extent;
            }
            let mut count = 0;
            for (id, e) in a.edges.iter().enumerate() {
                list.indices[count] = id as u8;
                count += usize::from(test_edge_candidate_sorted(
                    dots[e.face0 as usize],
                    dots[e.face1 as usize],
                    e.cos_dihedral,
                    bound,
                ));
            }
            list.len = count;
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

#[derive(Clone, Copy)]
struct NegatedB<'a> {
    wx: &'a [f32],
    wy: &'a [f32],
    wz: &'a [f32],
    fnx: &'a [f32],
    fny: &'a [f32],
    fnz: &'a [f32],
}

impl NegatedB<'_> {
    #[inline(always)]
    fn vertex(self, idx: usize) -> Vec3 {
        Vec3::new(self.wx[idx], self.wy[idx], self.wz[idx])
    }

    #[inline(always)]
    fn normal(self, idx: usize) -> Vec3 {
        Vec3::new(self.fnx[idx], self.fny[idx], self.fnz[idx])
    }
}

struct EdgeQuery<'a> {
    a: Solid<'a>,
    b: Solid<'a>,
    ca: &'a [u8],
    cb: &'a [u8],
    ab: Frame,
    threshold: f32,
    max_gap: f32,
    error: f32,
}

impl EdgeQuery<'_> {
    #[inline(always)]
    fn run<S: Simd>(&self, s: S) -> Option<EdgeAxis> {
        let mut w32;
        let mut w64;
        let mut w128;
        let mut n64;
        let mut n128;
        let neg_b = if self.cb.len() > 4
            && let Core::Hull(hb, _) = self.b.poly.core
        {
            let v_len = hb.soa_x.len();
            let (wx, wy, wz): (&mut [f32], &mut [f32], &mut [f32]) = if v_len <= 32 {
                w32 = [[0.0f32; 32]; 3];
                let [x, y, z] = &mut w32;
                (x, y, z)
            } else if v_len <= 64 {
                w64 = [[0.0f32; 64]; 3];
                let [x, y, z] = &mut w64;
                (x, y, z)
            } else {
                w128 = [[0.0f32; NV]; 3];
                let [x, y, z] = &mut w128;
                (x, y, z)
            };
            ConvexHull3d::negative_transform_soa::<S, true>(
                s,
                self.ab.r,
                self.ab.p,
                [&hb.soa_x, &hb.soa_y, &hb.soa_z],
                [wx, wy, wz],
            );
            let f_len = hb.face_nx.len();
            let (fnx, fny, fnz): (&mut [f32], &mut [f32], &mut [f32]) = if f_len <= 64 {
                n64 = [[0.0f32; 64]; 3];
                let [x, y, z] = &mut n64;
                (x, y, z)
            } else {
                n128 = [[0.0f32; NF]; 3];
                let [x, y, z] = &mut n128;
                (x, y, z)
            };
            ConvexHull3d::negative_transform_soa::<S, false>(
                s,
                self.ab.r,
                Vec3::ZERO,
                [&hb.face_nx, &hb.face_ny, &hb.face_nz],
                [fnx, fny, fnz],
            );
            Some(NegatedB {
                wx,
                wy,
                wz,
                fnx,
                fny,
                fnz,
            })
        } else {
            None
        };
        match self.ca.len() {
            0..=8 => self.edge_query_cap::<S, 8>(s, neg_b),
            9..=16 => self.edge_query_cap::<S, 16>(s, neg_b),
            17..=32 => self.edge_query_cap::<S, 32>(s, neg_b),
            33..=64 => self.edge_query_cap::<S, 64>(s, neg_b),
            _ => self.edge_query_cap::<S, NE>(s, neg_b),
        }
    }

    #[inline(always)]
    fn edge_query_cap<S: Simd, const CAP: usize>(
        &self,
        s: S,
        neg_b: Option<NegatedB<'_>>,
    ) -> Option<EdgeAxis> {
        debug_assert!(self.ca.len() <= CAP && CAP.is_multiple_of(S::LANES));
        // Zero tails cannot strictly straddle an arc. Both W4 and W8 reduce
        // hits in strict (B candidate, A candidate) order, including partial packets.
        let [mut a_d, mut a_n0, mut a_n1, mut a_v0] =
            core::array::from_fn(|_| Directions([[0.; CAP]; 3]));
        let mut a_tol = [0.0f32; CAP];
        for (i, &id) in self.ca.iter().enumerate() {
            let e = self.a.edges[id as usize];
            let [p, q] = line(self.a.vertices, e);
            let dir = q - p;
            a_d.set(i, dir);
            a_n0.set(i, self.a.plane(e.face0 as usize).normal);
            a_n1.set(i, self.a.plane(e.face1 as usize).normal);
            a_v0.set(i, p);
            a_tol[i] = PARALLEL_EDGE_SIN_SQ * dir.length_squared();
        }

        let mut highest = self.threshold;
        let mut best = None;
        let zero = s.splat_f32(0.0);
        let one = s.splat_f32(1.0);
        let min_len2 = s.splat_f32(1.0e-12);
        let neg_inf = s.splat_f32(f32::NEG_INFINITY);

        for &id in self.cb {
            let eb_meta = self.b.edges[id as usize];
            let (bv0, bv1, n_c, n_d) = if let Some(nb) = neg_b {
                (
                    nb.vertex(eb_meta.origin as usize),
                    nb.vertex(eb_meta.twin_origin as usize),
                    nb.normal(eb_meta.face0 as usize),
                    nb.normal(eb_meta.face1 as usize),
                )
            } else {
                let p0 = self.ab.point(self.b.vertices[eb_meta.origin as usize]);
                let p1 = self.ab.point(self.b.vertices[eb_meta.twin_origin as usize]);
                let f0 = self
                    .ab
                    .r
                    .mul_vec3(self.b.plane(eb_meta.face0 as usize).normal);
                let f1 = self
                    .ab
                    .r
                    .mul_vec3(self.b.plane(eb_meta.face1 as usize).normal);
                (-p0, -p1, -f0, -f1)
            };
            let dc = bv1 - bv0;
            let cx = s.splat_f32(n_c.x);
            let cy = s.splat_f32(n_c.y);
            let cz = s.splat_f32(n_c.z);
            let dmx = s.splat_f32(n_d.x - n_c.x);
            let dmy = s.splat_f32(n_d.y - n_c.y);
            let dmz = s.splat_f32(n_d.z - n_c.z);
            let bv0x = s.splat_f32(bv0.x);
            let bv0y = s.splat_f32(bv0.y);
            let bv0z = s.splat_f32(bv0.z);

            for i in (0..self.ca.len()).step_by(S::LANES) {
                let d_p = a_d.packet(s, i);
                let n0_p = a_n0.packet(s, i);
                let n1_p = a_n1.packet(s, i);

                let cba = d_p.dot(s, n_c);
                let dba = d_p.dot(s, n_d);
                let adc = n0_p.dot(s, dc);
                let bdc = n1_p.dot(s, dc);

                let m1 = s.cmp_lt(s.mul(cba, dba), zero);
                let m2 = s.cmp_lt(s.mul(adc, bdc), zero);
                let m3 = s.cmp_lt(s.mul(cba, bdc), zero);
                let cross_mask = s.mask_and(s.mask_and(m1, m2), m3);
                if !s.any_true(cross_mask) {
                    continue;
                }

                let tol = s.load_f32s(&a_tol[i..]);
                let max_cd = s.max(s.mul(cba, cba), s.mul(dba, dba));
                let not_parallel = s.cmp_gt(max_cd, tol);
                let mut ill_mask = s.mask_andnot(not_parallel, cross_mask);
                let mut good = s.mask_and(cross_mask, not_parallel);

                let mut sep_buf = [0.0f32; MAX_SIMD_LANES];
                let mut nx_buf = [0.0f32; MAX_SIMD_LANES];
                let mut ny_buf = [0.0f32; MAX_SIMD_LANES];
                let mut nz_buf = [0.0f32; MAX_SIMD_LANES];
                let mut improves_bits = 0u32;

                if s.any_true(good) {
                    let t = s.div(s.neg(cba), s.sub(dba, cba));
                    let nx_raw = s.add(cx, s.mul(t, dmx));
                    let ny_raw = s.add(cy, s.mul(t, dmy));
                    let nz_raw = s.add(cz, s.mul(t, dmz));
                    let len2 = s.add(
                        s.add(s.mul(nx_raw, nx_raw), s.mul(ny_raw, ny_raw)),
                        s.mul(nz_raw, nz_raw),
                    );
                    let ok_len = s.cmp_gt(len2, min_len2);
                    ill_mask = s.mask_or(ill_mask, s.mask_andnot(ok_len, good));
                    good = s.mask_and(good, ok_len);
                    if s.any_true(good) {
                        let safe_len2 = s.select(good, len2, one);
                        let inv = s.div(one, s.sqrt(safe_len2));
                        let nx = s.mul(nx_raw, inv);
                        let ny = s.mul(ny_raw, inv);
                        let nz = s.mul(nz_raw, inv);
                        let av0_p = a_v0.packet(s, i);
                        let sx = s.add(av0_p.x, bv0x);
                        let sy = s.add(av0_p.y, bv0y);
                        let sz = s.add(av0_p.z, bv0z);
                        let support = s.add(s.add(s.mul(sx, nx), s.mul(sy, ny)), s.mul(sz, nz));
                        let sep = s.select(good, s.neg(support), neg_inf);
                        let gate = min_f32(highest, self.max_gap - self.error);
                        let improves = s.cmp_gt(sep, s.splat_f32(gate));
                        improves_bits = s.bitmask(improves);
                        if improves_bits != 0 {
                            s.store_f32s(sep, &mut sep_buf);
                            s.store_f32s(nx, &mut nx_buf);
                            s.store_f32s(ny, &mut ny_buf);
                            s.store_f32s(nz, &mut nz_buf);
                        }
                    }
                }

                let ill_bits = s.bitmask(ill_mask);
                let mut active = improves_bits | ill_bits;
                if active == 0 {
                    continue;
                }
                let eb = Edge {
                    line: [-bv0, -bv1],
                    normals: [-n_c, -n_d],
                    id: eb_meta.half_edge_id as usize,
                };
                while active != 0 {
                    let l = active.trailing_zeros() as usize;
                    active &= active - 1;
                    let lane = i + l;
                    let ea_meta = self.a.edges[self.ca[lane] as usize];
                    let ea = Edge {
                        line: line(self.a.vertices, ea_meta),
                        normals: [a_n0.get(lane), a_n1.get(lane)],
                        id: ea_meta.half_edge_id as usize,
                    };
                    let axis = if (ill_bits & (1 << l)) != 0 {
                        let Some(hit) = self.refine(ea, a_d.get(lane), eb, -dc) else {
                            continue;
                        };
                        hit
                    } else {
                        let n = Vec3::new(nx_buf[l], ny_buf[l], nz_buf[l]);
                        let raw_gap = sep_buf[l];
                        let gap = if raw_gap > self.max_gap - self.error
                            && raw_gap <= self.max_gap + self.error
                        {
                            verified_gap(
                                self.a.poly,
                                self.b.poly,
                                n,
                                raw_gap,
                                self.max_gap,
                                self.error,
                            )
                        } else {
                            raw_gap
                        };
                        EdgeAxis {
                            gap,
                            n,
                            a: ea,
                            b: eb,
                        }
                    };
                    if axis.gap > highest {
                        highest = axis.gap;
                        best = Some(axis);
                        if axis.gap > self.max_gap {
                            return best;
                        }
                    }
                }
            }
        }
        best
    }

    #[cold]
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

#[allow(clippy::too_many_arguments)]
pub(super) fn collide_hulls_direct(
    a: &ConvexHull3d,
    ta: Transform3,
    b: &ConvexHull3d,
    tb: Transform3,
    limit: f32,
    mode: SimdMode,
    hint: &mut AxisHint,
    feature: &mut HullFeature,
) -> Manifold3d {
    let origin = ta.p;
    let relative = Transform3 {
        p: ta.q.inv_rotate(tb.p - origin),
        q: ta.q.conjugate() * tb.q,
    };
    let solid_a = Solid::from_hull(a, Transform3::IDENTITY, mode, 0.0);
    let solid_b = Solid::from_hull(b, relative, mode, 0.0);
    let mut patch = dispatch_simd(
        SimdLevel::resolve(mode),
        LocalSat {
            a: solid_a,
            b: solid_b,
            limit,
            hint,
            feature,
        },
    );
    if patch.point_count != 0 {
        patch.normal = ta.q.rotate(patch.normal).flush_subnormal();
        for p in patch.points_mut() {
            p.point = origin + ta.q.rotate(p.point);
        }
    }
    patch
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
        AxisHint::Edge { a: ea, b: eb } => bounds.rejects_edge(a, b, ab, ea, eb),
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
            let hit = bounds.test(s, reference, other, frame, frame.r.transpose(), i);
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
    // Retain both `dot_a` and `dot_b` from `faces()` so candidate edge collection
    // reuses them via SIMD adds instead of recomputing per-edge plane dot packets.
    let (mut small_a, mut large_a);
    let dot_a: &mut [f32] = if a.poly.face_count() <= 64 {
        small_a = [0.; 64];
        &mut small_a
    } else {
        large_a = [0.; NF];
        &mut large_a
    };
    let fa = match faces(s, a, b, ab, bounds, f32::NEG_INFINITY, dot_a, probes[0]) {
        Ok(hit) => hit,
        Err(axis) => {
            if axis.gap.is_finite() {
                *hint = AxisHint::FaceA(axis.index as u8);
            }
            return Manifold3d::default();
        }
    };
    let (mut small_b, mut large_b);
    let dot_b: &mut [f32] = if b.poly.face_count() <= 64 {
        small_b = [0.; 64];
        &mut small_b
    } else {
        large_b = [0.; NF];
        &mut large_b
    };
    let fb = match faces(s, b, a, ba, bounds, fa.axis.gap, dot_b, probes[1]) {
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
    let mut ca = Candidates::collect_from_dots(s, a, dot_a, bound + b.radius);
    let mut cb = Candidates::collect_from_dots(s, b, dot_b, bound + a.radius);
    let mut fa_support: Option<usize> = None;
    let mut fb_support: Option<usize> = None;
    if ca.len * cb.len >= 40 {
        let probe_bound = gap - (0.1 * LINEAR_SLOP + slack);
        let sup_b = b.support(s, -fa.local_n);
        let sup_a = a.support(s, -fb.local_n);
        fa_support = Some(sup_b);
        fb_support = Some(sup_a);
        ca.filter::<S, false>(s, a, ab.point(b.vertices[sup_b]), probe_bound, dot_a);
        cb.filter::<S, false>(s, b, ba.point(a.vertices[sup_a]), probe_bound, dot_b);
    }
    let ready = ca.len != 0 && cb.len != 0;
    // Run the packet loop directly inside the dispatched kernel. An
    // out-of-line closure can lose the AVX2 target feature on x86_64.
    let edge_axis = if ready {
        let threshold = choice.edge_threshold(max_gap);
        EdgeQuery {
            a,
            b,
            ca: ca.slice(),
            cb: cb.slice(),
            ab,
            threshold,
            max_gap,
            error,
        }
        .run(s)
    } else {
        None
    };
    if let Some(edge) = edge_axis
        && edge.gap > max_gap
    {
        if edge.gap.is_finite() {
            *hint = AxisHint::Edge {
                a: a.edge_index(edge.a.id),
                b: b.edge_index(edge.b.id),
            };
        }
        *feature = HullFeature::None;
        return Manifold3d::default();
    }
    // Two-phase support index lookup: compute the winning face's support vertex
    // directly inside the dispatched SIMD kernel (no closure capturing `s`),
    // skipping it completely when an edge axis already wins.
    let edge_bias = super::types::edge_axis_bias(a.poly.ball().1, b.poly.ball().1);
    let strong_edge_threshold = min_f32(gap + edge_bias, max_gap);
    let edge_wins = edge_axis.is_some_and(|e| e.gap > strong_edge_threshold);
    if !edge_wins {
        if choice.use_fb {
            if fb_support.is_none() {
                fb_support = Some(a.support(s, -fb.local_n));
            }
        } else if fa_support.is_none() {
            fa_support = Some(b.support(s, -fa.local_n));
        }
    }
    let incident = |use_fb: bool| {
        let (hit, other, sup) = if use_fb {
            (fb, a, fb_support?)
        } else {
            (fa, b, fa_support?)
        };
        let face = match other.poly.core {
            Core::Hull(h, _) => h.find_incident_face_from_vertex(sup, hit.local_n),
            _ => 0,
        };
        *feature = HullFeature::Face {
            on_b: use_fb,
            index: hit.axis.index as u8,
            support: sup as u8,
            incident: face as u8,
        };
        Some(super::sat::IncidentVertex { index: sup, face })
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
                        .map(|&i| line(b.vertices, b.edges[i as usize]).map(|p| ab.point(p)))
                },
            )
    };
    if let Some(patch) = finish_sat::<16>(
        a.poly, b.poly, limit, choice, edge_axis, separated, incident,
    ) {
        if let Some(edge) = edge_axis
            && patch.point_count != 0
            && patch.points[0].feature_id.0 >> 16 == 3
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
    let sup_b = match fa_support {
        Some(v) => v,
        None => b.support(s, -fa.local_n),
    };
    let sup_a = match fb_support {
        Some(v) => v,
        None => a.support(s, -fb.local_n),
    };
    speculative_gjk(s, a, b, ab, inv, fa.axis.n, sup_a, sup_b, limit, max_gap)
}

struct HullPairSampler<'a, S: Simd> {
    s: S,
    a: Solid<'a>,
    b: Solid<'a>,
    ab: Frame,
    inv: Mat3,
}

impl<S: Simd> crate::gjk::SupportSampler for HullPairSampler<'_, S> {
    #[inline(always)]
    fn sample(&mut self, dir: Vec3) -> Option<(Vec3, Vec3)> {
        let sa = self.a.vertices[self.a.support(self.s, dir)];
        let sb = self
            .ab
            .point(self.b.vertices[self.b.support(self.s, self.inv.mul_vec3(-dir))]);
        Some((sa, sb))
    }
}

#[allow(clippy::too_many_arguments)]
#[inline(always)]
fn speculative_gjk<S: Simd>(
    s: S,
    a: Solid<'_>,
    b: Solid<'_>,
    ab: Frame,
    inv: Mat3,
    fallback_n: Vec3,
    seed_a_idx: usize,
    seed_b_idx: usize,
    limit: f32,
    max_gap: f32,
) -> Manifold3d {
    let seed = (a.vertices[seed_a_idx], ab.point(b.vertices[seed_b_idx]));
    let Some((x, y)) =
        crate::gjk::distance_seeded(seed, max_gap, HullPairSampler { s, a, b, ab, inv })
    else {
        return Manifold3d::default();
    };
    let delta = y - x;
    let dist_sq = delta.length_squared();
    if !dist_sq.is_finite() || dist_sq > max_gap * max_gap {
        return Manifold3d::default();
    }
    let n = unit_or(delta, fallback_n);
    let mut result = Manifold3d::with_normal(n);
    result.add(
        a.poly.tf,
        b.poly.tf,
        x + n * a.poly.margin(),
        y - n * b.poly.margin(),
        FeatureId3d::new(7, 0, 0, false),
        limit,
    );
    result
}
