//! Analytic primitive contacts, polyhedral SAT, clipping and active-edge mesh traversal.
use crate::trimesh::{EdgeFilterResult, MeshCandidateCache3d, SurfaceTriangle};
use crate::{
    BackFaceMode, Box3d, ConvexHull3d, ConvexSupport3d, Cylinder3d, HullDispatchTier,
    MIN_SHAPE_THICKNESS_3D, Shape3d, ShapeQueryOptions3d, TriMesh3d,
    gjk::{InflatedSupport, collide_convex_gjk_epa, convex},
    hull::{BOX_FACES, box_vertex},
    local, perpendicular,
    precision::{Vector64, sqrt, wide},
    unit_or, valid_tf, world,
};
use alloc::vec::Vec;
use baryx_foundation::{
    math::{Aabb3, DVec3, Transform3, Vec3, abs_f32, clamp_f64, max_f32, min_f32, sqrt_f32},
    simd::{Simd, SimdDispatch, SimdLevel, SimdMode, dispatch_simd},
};

/// Minimum squared distance between distinct manifold points (`1.0 mm` squared).
const CONTACT_DEDUP_SQ: f32 = 1.0e-6;
/// Penetration tolerance for deepest-point override during 4-point quad reduction (`5.0 mm`).
const LINEAR_SLOP: f32 = MIN_SHAPE_THICKNESS_3D;
/// Squared sine tolerance for parallel edges (`0.005^2`, Box3D `B3_PARALLEL_EDGE_TOL`).
const PARALLEL_EDGE_SIN_SQ: f32 = 2.5e-5;
/// Tilt threshold (`tan^2(5 deg)`) for aligning cylinder cap octagons toward tilt (Jolt).
const CYLINDER_TILT_ALIGN_TAN_SQ: f32 = 0.007_654_27;

/// Persistent key identifying the features responsible for a contact.
///
/// For a four-corner box patch in [collide_shapes_3d], use
/// `new(1, 8 * face_a + face_b, 0xf0 | corner, false)` in input order.
/// Faces are -X, +X, -Y, +Y, -Z, +Z. For A's face axis k, corner bits 0 and 1
/// select the high side of the patch along A's local (k+1)%3 and (k+2)%3.
/// Other face clips retain reference/incident order, supporting plane mask
/// and reference flip. Call [collide_shapes_3d] directly for the analytic OBB path.
#[repr(transparent)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct FeatureId3d(pub u32);
impl FeatureId3d {
    /// Packs a contact class, two feature indices and the reference-shape flip bit.
    pub const fn new(kind: u8, a: u8, b: u8, flip: bool) -> Self {
        Self(((flip as u32) << 31) | ((kind as u32) << 16) | ((a as u32) << 8) | b as u32)
    }
}
/// One contact with a surface witness on each body.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct ManifoldPoint3d {
    /// Surface witness in A's frame.
    pub local_anchor_a: Vec3,
    /// Surface witness in B's frame.
    pub local_anchor_b: Vec3,
    /// World midpoint of the witnesses.
    pub point: Vec3,
    /// Signed gap along the manifold normal. Penetration is negative.
    pub separation: f32,
    /// Accumulated normal impulse.
    pub normal_impulse: f32,
    /// Stable topological key.
    pub feature_id: FeatureId3d,
}
/// A contact patch with up to four surface pairs.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Manifold3d {
    /// World unit normal from A toward B.
    pub normal: Vec3,
    /// Active prefix length.
    pub point_count: u8,
    /// Fixed-capacity contact storage.
    pub points: [ManifoldPoint3d; 4],
    /// World-space tangential impulse.
    pub friction_impulse: Vec3,
    /// Accumulated twist impulse.
    pub twist_impulse: f32,
    /// World-space rolling resistance impulse.
    pub rolling_impulse: Vec3,
}
impl Manifold3d {
    /// Active points, clamped even if the count was externally modified.
    pub fn points(&self) -> &[ManifoldPoint3d] {
        &self.points[..usize::from(self.point_count).min(4)]
    }
    /// Mutable active points with the same defensive bound.
    pub fn points_mut(&mut self) -> &mut [ManifoldPoint3d] {
        &mut self.points[..usize::from(self.point_count).min(4)]
    }
    /// Restores patch impulses and transfers normal impulses by feature, independent of order.
    pub fn match_warm_start(&mut self, prev: &Self) {
        let active = self.point_count != 0 && prev.point_count != 0;
        self.friction_impulse = if active {
            prev.friction_impulse
        } else {
            Vec3::ZERO
        };
        self.twist_impulse = if active { prev.twist_impulse } else { 0.0 };
        self.rolling_impulse = if active {
            prev.rolling_impulse
        } else {
            Vec3::ZERO
        };
        for p in self.points_mut() {
            p.normal_impulse = prev
                .points()
                .iter()
                .find(|old| old.feature_id == p.feature_id)
                .map_or(0.0, |old| old.normal_impulse)
        }
    }
    /// Exchanges shape order and reverses all oriented patch quantities.
    pub fn flip(mut self) -> Self {
        self.normal = (-self.normal).flush_subnormal();
        self.friction_impulse = -self.friction_impulse;
        self.twist_impulse = -self.twist_impulse;
        self.rolling_impulse = -self.rolling_impulse;
        for p in self.points_mut() {
            core::mem::swap(&mut p.local_anchor_a, &mut p.local_anchor_b);
            if ((p.feature_id.0 >> 16) & 0xff) == 2 {
                // Symmetric canonical edge-pair key: swap owner bits and re-sort.
                let a = ((p.feature_id.0 >> 8) & 0xff) ^ 0x80;
                let b = (p.feature_id.0 & 0xff) ^ 0x80;
                let (lo, hi) = if a <= b { (a, b) } else { (b, a) };
                p.feature_id.0 = (2 << 16) | (lo << 8) | hi;
            } else {
                p.feature_id.0 ^= 1 << 31
            }
        }
        self
    }
    pub(crate) fn translated(mut self, origin: Vec3) -> Self {
        for point in self.points_mut() {
            point.point += origin;
        }
        self
    }
    fn with_normal(n: Vec3) -> Self {
        Self {
            normal: n.flush_subnormal(),
            ..Self::default()
        }
    }
    pub(crate) fn add(
        &mut self,
        ta: Transform3,
        tb: Transform3,
        a: Vec3,
        b: Vec3,
        id: FeatureId3d,
        limit: f32,
    ) {
        let separation = (b - a).dot(self.normal);
        if separation > limit || !separation.is_finite() || !a.is_finite() || !b.is_finite() {
            return;
        }
        self.insert(ManifoldPoint3d {
            local_anchor_a: local(ta, a),
            local_anchor_b: local(tb, b),
            point: a + (b - a) * 0.5,
            separation: separation + 0.0,
            normal_impulse: 0.0,
            feature_id: id,
        })
    }
    fn insert(&mut self, p: ManifoldPoint3d) {
        for old in self.points_mut() {
            if (p.point - old.point).length_squared() < CONTACT_DEDUP_SQ {
                if p.separation < old.separation
                    || (p.separation == old.separation && p.feature_id < old.feature_id)
                {
                    *old = p
                }
                return;
            }
        }
        if self.point_count < 4 {
            self.points[self.point_count as usize] = p;
            self.point_count += 1;
            return;
        }
        // Only hard-pin a deepest point when it is genuinely deeper by more than LINEAR_SLOP.
        // Avoid letting 1-ULP interior depth jitter evict an outer support corner.
        let deepest = self
            .points
            .iter()
            .fold(f32::MAX, |d, q| min_f32(d, q.separation));
        let force_incoming = p.separation < deepest - LINEAR_SLOP;
        let current_area = area(&self.points, self.normal);
        let mut score = if force_incoming {
            -1.0
        } else {
            current_area * 1.01
        };
        let mut choice = None;
        for i in 0..4 {
            let other_min = self
                .points
                .iter()
                .enumerate()
                .filter(|&(j, _)| j != i)
                .fold(f32::MAX, |d, (_, q)| min_f32(d, q.separation));
            if !force_incoming && self.points[i].separation < other_min - LINEAR_SLOP {
                continue;
            }
            let mut quad = self.points;
            quad[i] = p;
            let a = area(&quad, self.normal);
            if a > score {
                score = a;
                choice = Some(i)
            }
        }
        if let Some(i) = choice {
            self.points[i] = p
        }
    }
    fn depth(&self) -> f32 {
        self.points()
            .iter()
            .fold(f32::MAX, |d, p| min_f32(d, p.separation))
    }
}
fn area(q: &[ManifoldPoint3d; 4], n: Vec3) -> f32 {
    let [a, b, c, d] = q.map(|p| p.point);
    let score = |x: Vec3, y: Vec3| abs_f32(x.cross(y).dot(n));
    max_f32(
        score(a - b, c - d),
        max_f32(score(a - c, b - d), score(a - d, b - c)),
    )
}

/// Global buffered 2D quad reduction modeled after Box3D `b3ReduceCluster` + `b3KeepDeepestPoint`:
/// deduplicates points within `1 mm`, selects the maximum-span outer pair, third vertex for
/// maximum triangle area, fourth vertex for maximum outward extension (dropping collinear/interior
/// duplicates), and overrides with the overall deepest point only if deeper by `> LINEAR_SLOP`.
fn reduce_cluster_points(pts: &mut [ManifoldPoint3d], count: usize, n: Vec3) -> usize {
    if count == 0 {
        return 0;
    }
    // Deduplicate near-coincident points (< 1 mm), keeping the deeper sample (tie by feature ID).
    let mut unique = 0usize;
    for i in 0..count {
        let cand = pts[i];
        let mut merged = false;
        for existing in &mut pts[..unique] {
            if (cand.point - existing.point).length_squared() < CONTACT_DEDUP_SQ {
                if cand.separation < existing.separation
                    || (cand.separation == existing.separation
                        && cand.feature_id < existing.feature_id)
                {
                    *existing = cand;
                }
                merged = true;
                break;
            }
        }
        if !merged {
            pts[unique] = cand;
            unique += 1;
        }
    }
    if unique <= 1 {
        return unique;
    }
    let u = perpendicular(n);
    let v = n.cross(u);
    let origin = pts[0].point;
    let proj = |p: Vec3| -> [f32; 2] {
        let d = p - origin;
        [d.dot(u), d.dot(v)]
    };
    let cross2 = |a: [f32; 2], b: [f32; 2]| a[0] * b[1] - a[1] * b[0];
    let sub2 = |a: [f32; 2], b: [f32; 2]| [a[0] - b[0], a[1] - b[1]];
    let dist2 = |a: [f32; 2], b: [f32; 2]| {
        let dx = a[0] - b[0];
        let dy = a[1] - b[1];
        dx * dx + dy * dy
    };
    let better = |score: f32, sep: f32, best_score: f32, best_sep: f32, tol: f32| -> bool {
        if score > best_score + tol {
            true
        } else if score + tol < best_score {
            false
        } else if sep < best_sep - LINEAR_SLOP {
            true
        } else if sep > best_sep + LINEAR_SLOP {
            false
        } else {
            score > best_score
        }
    };

    // Step 1: farthest pair in 2D contact plane.
    let mut best_score = 0.0_f32;
    let mut best_sep = f32::MAX;
    let mut i1 = 0usize;
    let mut i2 = 0usize;
    for i in 0..unique {
        let pi = proj(pts[i].point);
        for j in (i + 1)..unique {
            let d2 = dist2(pi, proj(pts[j].point));
            let sep = pts[i].separation + pts[j].separation;
            if better(d2, sep, best_score, best_sep, CONTACT_DEDUP_SQ) {
                best_score = d2;
                best_sep = sep;
                i1 = i;
                i2 = j;
            }
        }
    }
    if best_score < CONTACT_DEDUP_SQ {
        let mut deepest = 0usize;
        for i in 1..unique {
            if pts[i].separation < pts[deepest].separation {
                deepest = i;
            }
        }
        pts[0] = pts[deepest];
        return 1;
    }

    let mut kept = [i1, i2, 0, 0];
    let mut kept_count = 2usize;

    if unique >= 3 {
        let a = proj(pts[i1].point);
        let b = proj(pts[i2].point);
        let ba = sub2(b, a);
        let mut best_area = 0.0_f32;
        let mut best_signed = 0.0_f32;
        let mut best_s3 = f32::MAX;
        let mut i3 = usize::MAX;
        for (i, pt) in pts.iter().enumerate().take(unique) {
            if i == i1 || i == i2 {
                continue;
            }
            let signed = cross2(ba, sub2(proj(pt.point), a));
            let a_abs = abs_f32(signed);
            if a_abs > CONTACT_DEDUP_SQ
                && better(a_abs, pt.separation, best_area, best_s3, CONTACT_DEDUP_SQ)
            {
                best_area = a_abs;
                best_signed = signed;
                best_s3 = pt.separation;
                i3 = i;
            }
        }
        if i3 != usize::MAX {
            kept[2] = i3;
            kept_count = 3;
            if unique >= 4 {
                let (pa, mut pb, mut pc) = (a, b, proj(pts[i3].point));
                if best_signed < 0.0 {
                    core::mem::swap(&mut pb, &mut pc);
                }
                let e_ab = sub2(pb, pa);
                let e_bc = sub2(pc, pb);
                let e_ca = sub2(pa, pc);
                let mut best_ext = 0.0_f32;
                let mut best_s4 = f32::MAX;
                let mut i4 = usize::MAX;
                for (i, pt) in pts.iter().enumerate().take(unique) {
                    if i == i1 || i == i2 || i == i3 {
                        continue;
                    }
                    let p = proj(pt.point);
                    let u1 = cross2(sub2(p, pa), e_ab);
                    let u2 = cross2(sub2(p, pb), e_bc);
                    let u3 = cross2(sub2(p, pc), e_ca);
                    let ext = max_f32(u1, max_f32(u2, u3));
                    if ext > CONTACT_DEDUP_SQ
                        && better(ext, pt.separation, best_ext, best_s4, CONTACT_DEDUP_SQ)
                    {
                        best_ext = ext;
                        best_s4 = pt.separation;
                        i4 = i;
                    }
                }
                if i4 != usize::MAX {
                    kept[3] = i4;
                    kept_count = 4;
                }
            }
        }
    }

    // Override only if the global deepest sample is strictly deeper by > LINEAR_SLOP.
    let mut deepest = 0usize;
    for i in 1..unique {
        if pts[i].separation < pts[deepest].separation {
            deepest = i;
        }
    }
    if !kept[..kept_count].contains(&deepest) {
        let min_kept = kept[..kept_count]
            .iter()
            .fold(f32::MAX, |d, &k| min_f32(d, pts[k].separation));
        if pts[deepest].separation < min_kept - LINEAR_SLOP {
            if kept_count < 4 {
                kept[kept_count] = deepest;
                kept_count += 1;
            } else {
                let mut replace = 0usize;
                let mut best_quad_area = -1.0_f32;
                for slot in 0..4 {
                    let mut cand_quad = [pts[kept[0]], pts[kept[1]], pts[kept[2]], pts[kept[3]]];
                    cand_quad[slot] = pts[deepest];
                    let a_val = area(&cand_quad, n);
                    if a_val > best_quad_area {
                        best_quad_area = a_val;
                        replace = slot;
                    }
                }
                kept[replace] = deepest;
            }
        }
    }

    let mut out = [ManifoldPoint3d::default(); 4];
    for i in 0..kept_count {
        out[i] = pts[kept[i]];
    }
    pts[..kept_count].copy_from_slice(&out[..kept_count]);
    kept_count
}

pub(crate) fn segment_point(a: Vec3, b: Vec3, p: Vec3) -> Vec3 {
    project(wide(p), wide(a), wide(b).sub(wide(a))).narrow()
}
fn project(x: DVec3, origin: DVec3, dir: DVec3) -> DVec3 {
    let d = dir.norm2();
    if d == 0.0 {
        origin
    } else {
        origin.add(dir.scale(clamp_f64(x.sub(origin).dot(dir) / d, 0.0, 1.0)))
    }
}
fn closest_segments(a: [Vec3; 2], b: [Vec3; 2]) -> (Vec3, Vec3) {
    let [p, q] = a.map(wide);
    let [r, s] = b.map(wide);
    let u = q.sub(p);
    let v = s.sub(r);
    let n = u.cross(v);
    let det = n.norm2();
    // Tiny crossing angles can still produce a well-defined interior minimum.
    if det > 0.0 {
        let delta = r.sub(p);
        let x = delta.cross(v).dot(n) / det;
        let y = delta.cross(u).dot(n) / det;
        if (0.0..=1.0).contains(&x) && (0.0..=1.0).contains(&y) {
            return (p.add(u.scale(x)).narrow(), r.add(v.scale(y)).narrow());
        }
    }
    let mut best = (p, project(p, r, v));
    for (x, y) in [
        (q, project(q, r, v)),
        (project(r, p, u), r),
        (project(s, p, u), s),
    ] {
        if x.sub(y).norm2() < best.0.sub(best.1).norm2() {
            best = (x, y);
        }
    }
    (best.0.narrow(), best.1.narrow())
}
#[derive(Clone, Copy)]
struct Sweep {
    line: [Vec3; 2],
    r: f32,
    tf: Transform3,
}
impl Sweep {
    fn new(s: &Shape3d, tf: Transform3) -> Option<Self> {
        Self::new_with_extra(s, tf, 0.0)
    }
    fn new_with_extra(s: &Shape3d, tf: Transform3, extra: f32) -> Option<Self> {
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
fn sweeps(a: Sweep, b: Sweep, limit: f32) -> Manifold3d {
    let (x, y) = closest_segments(a.line, b.line);
    let [p, q] = a.line;
    let [r, s] = b.line;
    let u = q - p;
    let v = s - r;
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

#[derive(Clone, Copy)]
enum Core<'a> {
    Box(Box3d),
    Hull(&'a ConvexHull3d),
    Triangle([Vec3; 3], Vec3, bool),
}
#[derive(Clone, Copy)]
struct Poly<'a> {
    core: Core<'a>,
    tf: Transform3,
    mode: SimdMode,
    extra_margin: f32,
}
const AXES: [Vec3; 3] = [Vec3::X, Vec3::Y, Vec3::Z];
#[derive(Clone, Copy, Default)]
struct Edge {
    line: [Vec3; 2],
    normals: [Vec3; 2],
    id: usize,
}
fn box_edge_id(u: usize, v: usize) -> u8 {
    let diff = u ^ v;
    let axis = diff.trailing_zeros() as usize;
    let j = (axis + 1) % 3;
    let k = (axis + 2) % 3;
    let lo = u & v;
    (4 * axis + ((lo >> j) & 1) + 2 * ((lo >> k) & 1)) as u8
}
impl<'a> Poly<'a> {
    fn new(s: &'a Shape3d, tf: Transform3, mode: SimdMode) -> Option<Self> {
        Self::new_with_extra(s, tf, mode, 0.0)
    }
    fn new_with_extra(
        s: &'a Shape3d,
        tf: Transform3,
        mode: SimdMode,
        extra_margin: f32,
    ) -> Option<Self> {
        let core = match s {
            Shape3d::Box(b) => Core::Box(*b),
            Shape3d::ConvexHull(h) if h.tier() == HullDispatchTier::FastSimdSat => Core::Hull(h),
            _ => return None,
        };
        Some(Self {
            core,
            tf,
            mode,
            extra_margin,
        })
    }
    fn margin(self) -> f32 {
        let base = if let Core::Hull(h) = self.core {
            h.radius()
        } else {
            0.0
        };
        base + self.extra_margin
    }
    fn ball(self) -> (Vec3, f32) {
        match self.core {
            Core::Box(b) => {
                let h = b.half_extents;
                (self.tf.p, min_f32(h.x, min_f32(h.y, h.z)))
            }
            Core::Hull(h) => (world(self.tf, h.centroid()), h.inscribed_radius()),
            Core::Triangle(v, _, _) => (world(self.tf, v[0]), 0.0),
        }
    }
    fn support(self, n: Vec3) -> Vec3 {
        let d = self.tf.q.inv_rotate(n);
        world(
            self.tf,
            match self.core {
                Core::Box(b) => b.support(d),
                Core::Hull(h) => h.support_vertex_simd(d, self.mode).1,
                Core::Triangle(v, _, _) => v.support(d),
            },
        )
    }
    // Full projection for poorly conditioned cross products. Rotate the
    // direction in binary64 so a long axis cannot amplify f32 rounding.
    fn support_height(self, n: DVec3) -> f64 {
        let d = crate::precision::rotate(self.tf.q.conjugate(), n);
        let vertices: &[Vec3] = match self.core {
            Core::Box(b) => return wide(b.half_extents).dot(d.abs()),
            Core::Hull(h) => h.vertices(),
            Core::Triangle(ref v, _, _) => v,
        };
        vertices
            .iter()
            .map(|&p| wide(p).dot(d))
            .fold(f64::NEG_INFINITY, baryx_foundation::math::max_f64)
    }
    fn gap(self, other: Self, n: DVec3) -> f64 {
        (wide(other.tf.p) - wide(self.tf.p)).dot(n)
            - self.support_height(n)
            - other.support_height(-n)
    }
    fn face_count(self) -> usize {
        match self.core {
            Core::Box(_) => 6,
            Core::Hull(h) => h.faces().len(),
            Core::Triangle(_, _, one_sided) => {
                if one_sided {
                    1
                } else {
                    2
                }
            }
        }
    }
    fn normal(self, i: usize) -> Vec3 {
        self.tf.q.rotate(match self.core {
            Core::Box(_) => AXES[i / 2] * if i.is_multiple_of(2) { -1.0 } else { 1.0 },
            Core::Hull(h) => h.planes()[i].normal,
            Core::Triangle(_, n, _) => {
                if i == 0 {
                    n
                } else {
                    -n
                }
            }
        })
    }
    fn sides(self, i: usize) -> usize {
        match self.core {
            Core::Box(_) => 4,
            Core::Hull(h) => h.faces()[i].edge_count as usize,
            Core::Triangle(..) => 3,
        }
    }
    fn vertex(self, i: usize, j: usize) -> Vec3 {
        world(
            self.tf,
            match self.core {
                Core::Box(b) => box_vertex(b.half_extents, BOX_FACES[i][j]),
                Core::Hull(h) => {
                    let e = h.half_edges()[h.faces()[i].first_edge as usize + j];
                    h.vertices()[e.origin as usize]
                }
                Core::Triangle(v, _, _) => v[if i == 0 { j } else { 2 - j }],
            },
        )
    }
    fn face_edge_id(self, face: usize, j: usize) -> u8 {
        match self.core {
            Core::Box(_) => {
                let u = BOX_FACES[face][j];
                let v = BOX_FACES[face][(j + 1) % 4];
                box_edge_id(u, v)
            }
            Core::Hull(h) => h.undirected_edge_id(h.faces()[face].first_edge as usize + j) & 0x7f,
            Core::Triangle(..) => {
                if face == 0 {
                    j as u8
                } else {
                    [1, 0, 2][j]
                }
            }
        }
    }
    fn find_incident_face(self, ref_normal: Vec3) -> usize {
        if let Core::Hull(h) = self.core {
            let local_n = self.tf.q.inv_rotate(ref_normal);
            return h.find_incident_face(local_n, self.mode);
        }
        let mut incident = 0;
        let mut best_dot = self.normal(0).dot(ref_normal);
        for j in 1..self.face_count() {
            let d = self.normal(j).dot(ref_normal);
            if d < best_dot {
                best_dot = d;
                incident = j;
            }
        }
        incident
    }
    fn edge_count(self) -> usize {
        match self.core {
            Core::Box(_) => 12,
            Core::Hull(h) => h.half_edges().len(),
            Core::Triangle(..) => 3,
        }
    }
    fn edge(self, i: usize) -> Option<Edge> {
        let (line, normals) = match self.core {
            Core::Box(b) => {
                let axis = i / 4;
                let j = (axis + 1) % 3;
                let k = (axis + 2) % 3;
                let bits = ((i & 1) << j) | (((i >> 1) & 1) << k);
                (
                    [
                        box_vertex(b.half_extents, bits),
                        box_vertex(b.half_extents, bits | (1 << axis)),
                    ],
                    [
                        self.normal(2 * j + (i & 1)),
                        self.normal(2 * k + ((i >> 1) & 1)),
                    ],
                )
            }
            Core::Hull(h) => {
                let e = h.half_edges()[i];
                if i > e.twin as usize {
                    return None;
                }
                let twin = h.half_edges()[e.twin as usize];
                (
                    [
                        h.vertices()[e.origin as usize],
                        h.vertices()[twin.origin as usize],
                    ],
                    [
                        self.normal(e.face as usize),
                        self.normal(twin.face as usize),
                    ],
                )
            }
            Core::Triangle(v, _, _) => {
                let n = self.normal(0);
                ([v[i], v[(i + 1) % 3]], [n, -n])
            }
        };
        Some(Edge {
            line: line.map(|p| world(self.tf, p)),
            normals,
            id: i,
        })
    }
    fn edges(self) -> impl Iterator<Item = Edge> + 'a {
        (0..self.edge_count()).filter_map(move |i| self.edge(i))
    }
}
impl ConvexSupport3d for [Vec3; 3] {
    fn support(&self, d: Vec3) -> Vec3 {
        let mut p = self[0];
        for &q in &self[1..] {
            if q.dot(d) > p.dot(d) {
                p = q
            }
        }
        p
    }
}
#[derive(Clone, Copy)]
struct FaceAxis {
    index: usize,
    n: Vec3,
    gap: f32,
}
fn face_axis(a: Poly<'_>, b: Poly<'_>, limit: f32) -> Option<FaceAxis> {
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
fn clip_faces<const N: usize>(a: Poly<'_>, b: Poly<'_>, face: FaceAxis, limit: f32) -> Manifold3d {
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
fn on_arc(e: Edge, n: Vec3) -> bool {
    let [u, v] = e.normals;
    if u == -v {
        return (e.line[1] - e.line[0]).cross(u).dot(n) > 0.0;
    }
    let axis = u.cross(v);
    u.cross(n).dot(axis) > 0.0 && n.cross(v).dot(axis) > 0.0
}
#[derive(Clone, Copy)]
struct EdgeAxis {
    gap: f32,
    n: Vec3,
    a: Edge,
    b: Edge,
}
// For box SAT the first endpoint alone decides a cross-axis gap. Materialize
// both complete edges only for the winning axis. Keep the exact endpoint,
// transform, cross product and tie order used by the general projection.
#[inline]
fn box_witness(t: Transform3, h: Vec3, axis: usize, n: Vec3) -> (Vec3, usize) {
    let d = t.q.inv_rotate(n);
    let c = [d.x, d.y, d.z];
    let j = (axis + 1) % 3;
    let k = (axis + 2) % 3;
    let u = usize::from(c[j] > 0.);
    let v = usize::from(c[k] > 0.);
    let p = world(t, box_vertex(h, (u << j) | (v << k)));
    (p, 4 * axis + u + 2 * v)
}
fn box_axes(a: Poly<'_>, b: Poly<'_>, mut highest: f32) -> Option<EdgeAxis> {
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
                wide(u).cross(wide(w)).unit()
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
                        wide(u).cross(wide(v)).unit()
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
fn coords(v: Vec3) -> [f32; 3] {
    [v.x, v.y, v.z]
}

fn box_face(
    a: Box3d,
    ta: Transform3,
    b: Box3d,
    tb: Transform3,
    face: usize,
    limit: f32,
) -> Option<(Manifold3d, usize)> {
    let k = face / 2;
    let i = (k + 1) % 3;
    let j = (k + 2) % 3;
    let sign = if face & 1 == 0 { -1. } else { 1. };
    let h = coords(a.half_extents);
    let n = ta.q.rotate(AXES[k] * sign);
    let d = coords(tb.q.inv_rotate(n));
    let mut l = 0;
    for m in 1..3 {
        if abs_f32(d[m]) > abs_f32(d[l]) {
            l = m;
        }
    }
    let incident = 2 * l + usize::from(d[l] < 0.);
    let mut src = [Clip2d::default(); 8];
    let mut dst = src;
    let delta = tb.p - ta.p;
    for (m, &id) in BOX_FACES[incident].iter().enumerate() {
        let p = coords(ta.q.inv_rotate(delta + tb.q.rotate(box_vertex(b.half_extents, id))));
        src[m] = Clip2d {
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
        let mut prev = src[count - 1];
        let mut x = slope * prev.uv[axis] - bound;
        let mut len = 0;
        for &cur in &src[..count] {
            let y = slope * cur.uv[axis] - bound;
            if (x < 0. && y > 0.) || (x > 0. && y < 0.) {
                let t = x / (x - y);
                let mix = |u: f32, v: f32| u + (v - u) * t;
                let mut uv = [mix(prev.uv[0], cur.uv[0]), mix(prev.uv[1], cur.uv[1])];
                uv[axis] = slope * bound;
                *dst.get_mut(len)? = Clip2d {
                    uv,
                    depth: mix(prev.depth, cur.depth),
                    planes: (prev.planes & cur.planes) | (16 << side),
                };
                len += 1;
            }
            if y <= 0. {
                *dst.get_mut(len)? = cur;
                len += 1;
            }
            prev = cur;
            x = y;
        }
        core::mem::swap(&mut src, &mut dst);
        count = len;
    }
    let mut out = Manifold3d::with_normal(n);
    for p in &src[..count] {
        if p.depth > limit {
            continue;
        }
        let mut r = [0.; 3];
        r[i] = p.uv[0];
        r[j] = p.uv[1];
        r[k] = sign * h[k];
        let local_a = Vec3::new(r[0], r[1], r[2]);
        let offset = ta.q.rotate(local_a);
        let local_b = tb.q.inv_rotate((offset - delta) + n * p.depth);
        let point = ta.p + (offset + n * (p.depth * 0.5));
        if !local_b.is_finite() || !point.is_finite() || !p.depth.is_finite() {
            return None;
        }
        out.insert(ManifoldPoint3d {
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
    let i = (face_a / 2 + 1) % 3;
    let j = (i + 1) % 3;
    let mut lo = patch.points[0].local_anchor_a;
    let mut hi = lo;
    for p in &patch.points[1..] {
        lo = lo.min(p.local_anchor_a);
        hi = hi.max(p.local_anchor_a);
    }
    let mid = coords(lo * 0.5 + hi * 0.5);
    let corners = patch.points.map(|p| {
        let a = coords(p.local_anchor_a);
        u8::from(a[i] > mid[i]) | (u8::from(a[j] > mid[j]) << 1)
    });
    if corners.iter().fold(0u8, |mask, c| mask | (1 << c)) == 0xf {
        for (p, c) in patch.points.iter_mut().zip(corners) {
            p.feature_id = FeatureId3d::new(1, (8 * face_a + face_b) as u8, 0xf0 | c, false);
        }
    }
}

// Relative-frame OBB SAT. Expanded radii only permit conservative early
// rejection. Rank axes by their unpadded, normalized physical separation.
fn collide_boxes_3d(a: Box3d, ta: Transform3, b: Box3d, tb: Transform3, limit: f32) -> Manifold3d {
    let ha = coords(a.half_extents);
    let hb = coords(b.half_extents);
    let delta = tb.p - ta.p;
    let t = coords(ta.q.inv_rotate(delta));
    let r = AXES.map(|v| coords(ta.q.inv_rotate(tb.q.rotate(v))));
    let ar = r.map(|col| col.map(abs_f32));
    let padded = ar.map(|col| col.map(|x| x + 1e-6));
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
    for j in 0..3 {
        let d = t[0] * r[j][0] + t[1] * r[j][1] + t[2] * r[j][2];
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
    let mut highest = min_f32(best + 1e-5, limit);
    for i in 0..3 {
        let u = (i + 1) % 3;
        let v = (i + 2) % 3;
        for j in 0..3 {
            let s = (j + 1) % 3;
            let l = (j + 2) % 3;
            let len2 = r[j][u] * r[j][u] + r[j][v] * r[j][v];
            let len = baryx_foundation::math::sqrt_f32(len2);
            let dist = abs_f32(t[v] * r[j][u] - t[u] * r[j][v]);
            let radius = |m: &[[f32; 3]; 3]| {
                ha[u] * m[j][v] + ha[v] * m[j][u] + hb[s] * m[l][i] + hb[l] * m[s][i]
            };
            // Near parallel edges amplify basis roundoff. Reproject those
            // candidate axes in f64 before rejecting or ranking.
            let gap = if len2 < 1e-3 {
                let axis = crate::precision::rotate(ta.q, wide(AXES[i]))
                    .cross(crate::precision::rotate(tb.q, wide(AXES[j])));
                let norm = sqrt(axis.norm2());
                if norm == 0.0 {
                    continue;
                }
                let n = axis.scale(1.0 / norm);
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
                if dist - radius(&padded) > limit * len {
                    return Manifold3d::default();
                }
                (dist - radius(&ar)) / len
            };
            if gap > limit {
                return Manifold3d::default();
            }
            if gap > highest {
                highest = gap;
                edge = Some((i, j));
            }
        }
    }
    if let Some((i, j)) = edge {
        let mut n = wide(ta.q.rotate(AXES[i]))
            .cross(wide(tb.q.rotate(AXES[j])))
            .unit();
        if n == Vec3::ZERO {
            return Manifold3d::default();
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
            return patch;
        }
    }
    let patch = if face < 6 {
        box_face(a, ta, b, tb, face, limit)
    } else {
        box_face(b, tb, a, ta, face - 6, limit)
    };
    // Degenerate clips and speculative corner distances retain the full
    // segment oracle instead of manufacturing a face contact.
    let Some((mut patch, incident)) = patch else {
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
fn polys(a: Poly<'_>, b: Poly<'_>, limit: f32) -> Manifold3d {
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
fn poly_sat<'a, const N: usize>(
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
    if let Some(edge) = edge_axis(a, b, min_f32(gap + 1.0e-5, max_gap)) {
        if edge.gap > max_gap {
            return Manifold3d::default();
        }
        if !one_sided_tri.is_some_and(|tri_n| edge.n.dot(tri_n) > 0.25) {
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
            return m;
        }
    }
    let mut patch = if use_fb {
        clip_faces::<N>(b, a, fb, limit).flip()
    } else {
        clip_faces::<N>(a, b, fa, limit)
    };
    if patch.point_count == 0 && gap <= 0.0 {
        // Arc straddles can round to zero. A failed clip needs an independent
        // separating-axis check before projecting a witness onto a face.
        for ea in a.edges() {
            let u = wide(ea.line[1]) - wide(ea.line[0]);
            for eb in b.edges() {
                let axis = u.cross(wide(eb.line[1]) - wide(eb.line[0]));
                let bound = f64::from(max_gap) * sqrt(axis.norm2());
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

fn clip_line(a: Poly<'_>, face: FaceAxis, [p, q]: [Vec3; 2]) -> Option<[Vec3; 2]> {
    let mut lo = 0.0_f64;
    let mut hi = 1.0_f64;
    let f = face.index;
    let count = a.sides(f);
    let pw = wide(p);
    let qw = wide(q);
    let nw = wide(face.n);
    for i in 0..count {
        let v = wide(a.vertex(f, i));
        let v_next = wide(a.vertex(f, (i + 1) % count));
        let side = v_next.sub(v).cross(nw);
        let x = side.dot(pw.sub(v));
        let y = side.dot(qw.sub(v));
        if x > 0.0 && y > 0.0 {
            return None;
        }
        if x > 0.0 {
            lo = baryx_foundation::math::max_f64(lo, x / (x - y));
        } else if y > 0.0 {
            hi = baryx_foundation::math::min_f64(hi, x / (x - y));
        }
        if lo > hi {
            return None;
        }
    }
    let d = qw.sub(pw);
    Some([pw.add(d.scale(lo)).narrow(), pw.add(d.scale(hi)).narrow()])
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
        world(a.tf, x),
        b.line[0] - n * b.r,
        FeatureId3d::new(6, feature, 0, false),
        limit,
    );
    m
}
fn poly_sweep(a: Poly<'_>, b: Sweep, limit: f32) -> Manifold3d {
    let [p, q] = b.line;
    if let Core::Box(bx) = a.core
        && p == q
    {
        return box_sphere(a, bx.half_extents, b, limit);
    }
    let u = q - p;
    let max_gap = limit + a.margin() + b.r;
    let mut face = FaceAxis {
        gap: f32::NEG_INFINITY,
        n: Vec3::ZERO,
        index: 0,
    };
    for i in 0..a.face_count() {
        let n = a.normal(i);
        let v = a.vertex(i, 0);
        let gap = min_f32((p - v).dot(n), (q - v).dot(n));
        if gap > max_gap {
            return Manifold3d::default();
        }
        if gap > face.gap {
            face = FaceAxis { gap, n, index: i }
        }
    }
    let mut best_gap = face.gap;
    let mut edge_axis = None;
    if u != Vec3::ZERO {
        for edge in a.edges() {
            let [x, y] = edge.normals;
            let s = x.dot(u);
            let t = y.dot(u);
            if s * t >= 0.0 {
                continue;
            }
            // Intersect the hull's Gauss arc with the segment's great circle.
            let n = if x == -y {
                let axis = wide(edge.line[1])
                    .sub(wide(edge.line[0]))
                    .cross(wide(u))
                    .unit();
                if on_arc(edge, axis) { axis } else { -axis }
            } else {
                (x + (y - x) * (s / (s - t))).normalize_or_zero()
            };
            if n == Vec3::ZERO {
                continue;
            }
            let gap = wide(p).sub(wide(edge.line[0])).dot(wide(n)) as f32;
            if gap > max_gap {
                return Manifold3d::default();
            }
            if gap > best_gap + 1.0e-6 {
                best_gap = gap;
                edge_axis = Some((edge, n))
            }
        }
    }
    let clipped = clip_line(a, face, b.line);
    if edge_axis.is_none()
        && let Some(points) = clipped
    {
        let n = face.n;
        let mut m = Manifold3d::with_normal(n);
        let v = a.vertex(face.index, 0);
        for (j, z) in points.into_iter().enumerate() {
            let gap = wide(n).dot(wide(z).sub(wide(v))) as f32;
            m.add(
                a.tf,
                b.tf,
                z + n * (a.margin() - gap),
                z - n * b.r,
                FeatureId3d::new(4, face.index as u8, j as u8, false),
                limit,
            )
        }
        if m.point_count > 0 && (p == q || best_gap <= 0.0 || abs_f32(n.dot(u)) < 1.0e-6) {
            return m;
        }
        if m.point_count > 0
            && ((points[0] == p && n.dot(u) > 0.0) || (points[1] == q && n.dot(u) < 0.0))
        {
            return m;
        }
    }
    if best_gap <= 0.0
        && let Some((edge, n)) = edge_axis
    {
        let (x, y) = closest_segments(edge.line, b.line);
        let mut m = Manifold3d::with_normal(n);
        m.add(
            a.tf,
            b.tf,
            x + n * a.margin(),
            y - n * b.r,
            FeatureId3d::new(5, edge.id as u8, 0, false),
            limit,
        );
        return m;
    }
    // Outside a face Voronoi region, the true closest feature can be a vertex.
    let mut dist = f32::INFINITY;
    let mut closest = None;
    for edge in a.edges() {
        let (x, y) = closest_segments(edge.line, b.line);
        let d = (x - y).length_squared();
        if d < dist {
            dist = d;
            closest = Some((x, y, edge.id))
        }
    }
    let mut m = Manifold3d::default();
    if let Some((x, y, i)) = closest {
        let n = unit_or(y - x, face.n);
        m.normal = n;
        m.add(
            a.tf,
            b.tf,
            x + n * a.margin(),
            y - n * b.r,
            FeatureId3d::new(5, i as u8, 0, false),
            limit,
        )
    }
    m
}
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
fn cap_id(dir: Vec3, aligned: bool, sample: usize) -> usize {
    16 + 32 * usize::from(dir.y >= 0.) + 16 * usize::from(aligned) + sample
}
const SQRT_HALF: f32 = core::f32::consts::FRAC_1_SQRT_2;
const OCT: [(f32, f32); 8] = [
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

fn enrich_poly_cylinder_face(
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

fn enrich_poly_cylinder(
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

fn enrich_cylinder_pair(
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

/// Stack-allocated world-space supporting face (up to 32 vertices: polygon >= 3, segment == 2, point == 0).
#[derive(Clone, Copy)]
struct SupportingFace {
    vertices: [Vec3; 32],
    count: usize,
    // Sampling domain survives polygon clipping, independent of vertex order.
    cap_domain: u8,
}
impl SupportingFace {
    const EMPTY: Self = Self {
        vertices: [Vec3::ZERO; 32],
        count: 0,
        cap_domain: 0,
    };
    fn push(&mut self, v: Vec3) {
        if self.count < 32 {
            self.vertices[self.count] = v;
            self.count += 1;
        }
    }
    fn slice(&self) -> &[Vec3] {
        &self.vertices[..self.count]
    }
}

/// Extracts the world-space supporting polygon or segment facing `+outward_dir`.
fn supporting_face_along(
    shape: &Shape3d,
    tf: Transform3,
    outward_dir: Vec3,
    extra_radius: f32,
    mode: SimdMode,
) -> SupportingFace {
    let mut out = SupportingFace::EMPTY;
    let d = tf.q.inv_rotate(outward_dir).normalize_or_zero();
    if d == Vec3::ZERO {
        return out;
    }
    let inflate = outward_dir * extra_radius;
    match shape.baked() {
        Shape3d::Sphere(_) | Shape3d::HalfSpace(_) | Shape3d::Empty(_) => {}
        Shape3d::Capsule(c) => {
            let axis = c.b - c.a;
            let len = axis.length();
            if len > 1.0e-6 && abs_f32(d.dot(axis)) <= 0.087 * len {
                let r = c.radius + extra_radius;
                out.push(world(tf, c.a + d * r));
                out.push(world(tf, c.b + d * r));
            }
        }
        Shape3d::TaperedCapsule(c) => {
            // Jolt TaperedCapsuleShape::GetSupportingFace: emit 2-point conical generator
            // whenever both end spheres tie within `cCapsuleProjectionSlop` (0.02 m).
            let sa = c.a + d * (c.radius_a + extra_radius);
            let sb = c.b + d * (c.radius_b + extra_radius);
            if abs_f32(sa.dot(d) - sb.dot(d)) <= 0.02 {
                out.push(world(tf, sa));
                out.push(world(tf, sb));
            }
        }
        Shape3d::Cylinder(c) => {
            // Jolt CylinderShape::GetSupportingFace: 8-point cap up to 45 deg, 2-point barrel beyond.
            let xz_sq = d.x * d.x + d.z * d.z;
            let y_sq = d.y * d.y;
            if xz_sq > y_sq {
                let f = c.radius / sqrt_f32(xz_sq);
                let vx = d.x * f;
                let vz = d.z * f;
                out.push(world(tf, Vec3::new(vx, -c.half_height, vz)) + inflate);
                out.push(world(tf, Vec3::new(vx, c.half_height, vz)) + inflate);
            } else {
                let cap_y = if d.y >= 0.0 {
                    c.half_height
                } else {
                    -c.half_height
                };
                let aligned = xz_sq > CYLINDER_TILT_ALIGN_TAN_SQ * y_sq;
                out.cap_domain = 1 + u8::from(aligned) + 2 * u8::from(d.y >= 0.);
                let u = if aligned {
                    Vec3::new(d.x, 0.0, d.z) * (1.0 / sqrt_f32(xz_sq))
                } else {
                    Vec3::X
                };
                // CCW winding when viewed from outside (+outward_dir).
                let v = if d.y >= 0.0 {
                    Vec3::new(u.z, 0.0, -u.x)
                } else {
                    Vec3::new(-u.z, 0.0, u.x)
                };
                for &(cx, sy) in &OCT {
                    let local_p = Vec3::Y * cap_y + (u * cx + v * sy) * c.radius;
                    out.push(world(tf, local_p) + inflate);
                }
            }
        }
        Shape3d::TaperedCylinder(c) => {
            // Jolt TaperedCylinderShape::GetSupportingFace: 2-point generator when side is
            // more aligned than caps, else 8-point cap polygon (aligned to tilt beyond 5 deg),
            // evaluated on the shrunken core and inflated by `c.convex_radius + extra_radius`.
            let core = c.core_frustum();
            let shift = outward_dir * (c.convex_radius + extra_radius);
            let xz_sq = d.x * d.x + d.z * d.z;
            let y_sq = d.y * d.y;
            let normal_xz = if xz_sq > 0.0 {
                Vec3::new(d.x, 0.0, d.z) * (1.0 / sqrt_f32(xz_sq))
            } else {
                Vec3::X
            };
            let side_n = c.side_normal_from_xz(normal_xz);
            let y_top = core.y_top as f32;
            let y_bot = core.y_bot as f32;
            let r_top = core.r_top as f32;
            let r_bot = core.r_bot as f32;
            if abs_f32(side_n.dot(d)) > abs_f32(d.y) {
                // Offset the entire generator along its actual flank normal.
                let shift = tf.q.rotate(side_n) * (c.convex_radius + extra_radius);
                out.push(world(tf, normal_xz * r_top + Vec3::Y * y_top) + shift);
                out.push(world(tf, normal_xz * r_bot + Vec3::Y * y_bot) + shift);
            } else {
                let aligned = xz_sq > CYLINDER_TILT_ALIGN_TAN_SQ * y_sq;
                out.cap_domain = 1 + u8::from(aligned) + 2 * u8::from(d.y >= 0.);
                let u = if aligned { normal_xz } else { Vec3::X };
                if d.y >= 0.0 {
                    if r_top > 1.0e-3 {
                        let v = Vec3::new(u.z, 0.0, -u.x);
                        let cap = Vec3::Y * y_top;
                        for &(cx, sy) in &OCT {
                            out.push(world(tf, cap + (u * cx + v * sy) * r_top) + shift);
                        }
                    }
                } else if r_bot > 1.0e-3 {
                    let v = Vec3::new(-u.z, 0.0, u.x);
                    let cap = Vec3::Y * y_bot;
                    for &(cx, sy) in &OCT {
                        out.push(world(tf, cap + (u * cx + v * sy) * r_bot) + shift);
                    }
                }
            }
        }
        Shape3d::Box(b) => {
            let ad = d.abs();
            let face = if ad.x >= ad.y && ad.x >= ad.z {
                usize::from(d.x > 0.0)
            } else if ad.y >= ad.z {
                2 + usize::from(d.y > 0.0)
            } else {
                4 + usize::from(d.z > 0.0)
            };
            for &vid in &BOX_FACES[face] {
                out.push(world(tf, box_vertex(b.half_extents, vid)) + inflate);
            }
        }
        Shape3d::ConvexHull(h) => {
            // Vertex-rooted face most aligned with +d (most anti-parallel to -d).
            let face_idx = h.find_incident_face(-d, mode);
            let f = h.faces()[face_idx];
            let margin = h.radius() + extra_radius;
            let shift = outward_dir * margin;
            let count = (f.edge_count as usize).min(32);
            let mut e_idx = f.first_edge;
            for _ in 0..count {
                let e = h.half_edges()[e_idx as usize];
                out.push(world(tf, h.vertices()[e.origin as usize]) + shift);
                e_idx = e.next;
            }
        }
        _ => {}
    }
    out
}

fn supporting_face_triangle(
    v: [Vec3; 3],
    tri_normal: Vec3,
    tf: Transform3,
    outward_dir: Vec3,
) -> SupportingFace {
    let mut out = SupportingFace::EMPTY;
    let wn = tf.q.rotate(tri_normal);
    if wn.dot(outward_dir) >= 0.0 {
        for p in v {
            out.push(world(tf, p));
        }
    } else {
        for p in [v[0], v[2], v[1]] {
            out.push(world(tf, p));
        }
    }
    out
}

fn clip_poly_vs_poly(poly_to_clip: &[Vec3], clip_poly: &[Vec3], proj_dir: Vec3) -> SupportingFace {
    let mut bufs = [SupportingFace::EMPTY; 2];
    for &v in poly_to_clip {
        bufs[0].push(v);
    }
    let mut src = 0usize;
    let m = clip_poly.len();
    for i in 0..m {
        if bufs[src].count < 2 {
            return SupportingFace::EMPTY;
        }
        let e1 = clip_poly[i];
        let e2 = clip_poly[(i + 1) % m];
        // Inward plane normal when clip_poly is CCW viewed from -proj_dir or +proj_dir:
        // verify orientation against clip_poly's third vertex so winding never inverts clipping!
        let mut clip_n = (e2 - e1).cross(proj_dir);
        let probe = clip_poly[(i + 2) % m] - e1;
        if clip_n.dot(probe) < 0.0 {
            clip_n = -clip_n;
        }
        if clip_n.length_squared() <= 1.0e-12 {
            continue;
        }
        let dst = 1 - src;
        bufs[dst].count = 0;
        let n_in = bufs[src].count;
        let mut prev = bufs[src].vertices[n_in - 1];
        let mut prev_d = (prev - e1).dot(clip_n);
        let mut prev_in = prev_d >= 0.0;
        for j in 0..n_in {
            let cur = bufs[src].vertices[j];
            let cur_d = (cur - e1).dot(clip_n);
            let cur_in = cur_d >= 0.0;
            if cur_in != prev_in {
                let denom = prev_d - cur_d;
                if abs_f32(denom) > 1.0e-20 {
                    bufs[dst].push(prev + (cur - prev) * (prev_d / denom));
                }
            }
            if cur_in {
                bufs[dst].push(cur);
            }
            prev = cur;
            prev_d = cur_d;
            prev_in = cur_in;
        }
        src = dst;
    }
    if bufs[src].count < 2 {
        SupportingFace::EMPTY
    } else {
        bufs[src]
    }
}

fn clip_segment_vs_poly(seg: [Vec3; 2], clip_poly: &[Vec3], proj_dir: Vec3) -> Option<[Vec3; 2]> {
    let mut lo = 0.0_f32;
    let mut hi = 1.0_f32;
    let [p, q] = seg;
    let d = q - p;
    let m = clip_poly.len();
    for i in 0..m {
        let e1 = clip_poly[i];
        let e2 = clip_poly[(i + 1) % m];
        let mut outward = (e2 - e1).cross(proj_dir);
        let probe = clip_poly[(i + 2) % m] - e1;
        if outward.dot(probe) > 0.0 {
            outward = -outward;
        }
        let x = outward.dot(p - e1);
        let y = outward.dot(q - e1);
        if x > 0.0 && y > 0.0 {
            return None;
        }
        if x > 0.0 {
            lo = max_f32(lo, x / (x - y));
        } else if y > 0.0 {
            hi = min_f32(hi, x / (x - y));
        }
        if lo > hi {
            return None;
        }
    }
    Some([p + d * lo, p + d * hi])
}

/// Unified multi-point manifold enrichment from two supporting faces (Jolt `ManifoldBetweenTwoFaces`
/// + parallel segment-vs-segment support for stacked horizontal cylinders & tapered capsules).
fn clip_supporting_faces(
    ta: Transform3,
    tb: Transform3,
    face_a: SupportingFace,
    face_b: SupportingFace,
    base: Manifold3d,
    limit: f32,
) -> Manifold3d {
    if base.point_count == 0 || face_a.count < 2 || face_b.count < 2 {
        return base;
    }
    let n = base.normal;
    let mut cands = [ManifoldPoint3d::default(); 36];
    let mut cand_count = 0usize;
    let mut push_pair = |wa: Vec3, wb: Vec3, tag: u8| {
        let sep = (wb - wa).dot(n);
        if sep <= limit && sep.is_finite() && wa.is_finite() && wb.is_finite() && cand_count < 36 {
            cands[cand_count] = ManifoldPoint3d {
                local_anchor_a: local(ta, wa),
                local_anchor_b: local(tb, wb),
                point: wa + (wb - wa) * 0.5,
                separation: sep + 0.0,
                normal_impulse: 0.0,
                feature_id: FeatureId3d::new(
                    9,
                    tag,
                    face_a.cap_domain | (face_b.cap_domain << 4),
                    false,
                ),
            };
            cand_count += 1;
        }
    };

    if face_a.count == 2 && face_b.count == 2 {
        // Segment vs segment (e.g. horizontal side-vs-side cylinders or tapered capsules).
        let [a0, a1] = [face_a.vertices[0], face_a.vertices[1]];
        let [b0, b1] = [face_b.vertices[0], face_b.vertices[1]];
        let ua = a1 - a0;
        let ub = b1 - b0;
        let la2 = ua.length_squared();
        let lb2 = ub.length_squared();
        if la2 > 1.0e-10 && lb2 > 1.0e-10 && ua.cross(ub).length_squared() <= 1.0e-8 * la2 * lb2 {
            let axis = ua * (1.0 / sqrt_f32(la2));
            let len_a = sqrt_f32(la2);
            let t0 = axis.dot(b0 - a0);
            let t1 = axis.dot(b1 - a0);
            let lo = max_f32(0.0, min_f32(t0, t1));
            let hi = min_f32(len_a, max_f32(t0, t1));
            let drift = (hi - lo) * axis.cross(ub).length();
            if hi > lo + 1.0e-4 && drift <= sqrt_f32(CONTACT_DEDUP_SQ) * abs_f32(axis.dot(ub)) {
                for (k, h) in [lo, hi].into_iter().enumerate() {
                    let pa = a0 + axis * h;
                    let pb = segment_point(b0, b1, pa);
                    // A projected endpoint must still lie on both generators
                    // after removing normal separation. Otherwise keep GJK.
                    let delta = pb - pa;
                    if (delta - n * delta.dot(n)).length_squared() > LINEAR_SLOP * LINEAR_SLOP {
                        return base;
                    }
                    push_pair(pa, pb, k as u8);
                }
            }
        }
    } else if face_a.count >= 3 && face_b.count >= 3 {
        // Polygon vs polygon: clip B onto A along `n`, project back onto A's plane.
        let clipped = clip_poly_vs_poly(face_b.slice(), face_a.slice(), n);
        let origin = face_a.vertices[0];
        let plane_n = (face_a.vertices[1] - origin).cross(face_a.vertices[2] - origin);
        let denom = n.dot(plane_n);
        if abs_f32(denom) > 1.0e-3 * plane_n.length() {
            for (k, &pb) in clipped.slice().iter().enumerate() {
                let dist = (pb - origin).dot(plane_n) / denom;
                let pa = pb - n * dist;
                push_pair(pa, pb, k as u8);
            }
        }
    } else if face_a.count >= 3 && face_b.count == 2 {
        // Polygon A vs segment B.
        if let Some(seg) =
            clip_segment_vs_poly([face_b.vertices[0], face_b.vertices[1]], face_a.slice(), n)
        {
            let origin = face_a.vertices[0];
            let plane_n = (face_a.vertices[1] - origin).cross(face_a.vertices[2] - origin);
            let denom = n.dot(plane_n);
            if abs_f32(denom) > 1.0e-3 * plane_n.length() {
                for (k, pb) in seg.into_iter().enumerate() {
                    let dist = (pb - origin).dot(plane_n) / denom;
                    let pa = pb - n * dist;
                    push_pair(pa, pb, k as u8);
                }
            }
        }
    } else if face_a.count == 2 && face_b.count >= 3 {
        // Segment A vs polygon B.
        if let Some(seg) =
            clip_segment_vs_poly([face_a.vertices[0], face_a.vertices[1]], face_b.slice(), n)
        {
            let origin = face_b.vertices[0];
            let plane_n = (face_b.vertices[1] - origin).cross(face_b.vertices[2] - origin);
            let denom = n.dot(plane_n);
            if abs_f32(denom) > 1.0e-3 * plane_n.length() {
                for (k, pa) in seg.into_iter().enumerate() {
                    let dist = (origin - pa).dot(plane_n) / denom;
                    let pb = pa + n * dist;
                    push_pair(pa, pb, k as u8);
                }
            }
        }
    }

    if cand_count == 0 {
        return base;
    }
    // Retain the original EPA witness if strictly deeper than all clipped points.
    for &p in base.points() {
        if cands[..cand_count]
            .iter()
            .all(|q| q.separation > p.separation + 1.0e-5)
            && cand_count < 36
        {
            cands[cand_count] = p;
            cand_count += 1;
        }
    }
    let kept = reduce_cluster_points(&mut cands, cand_count, n);
    let mut out = Manifold3d::with_normal(n);
    out.point_count = kept as u8;
    out.points[..kept].copy_from_slice(&cands[..kept]);
    out
}

/// Returns the contact patch from A toward B, retaining speculative gaps up to the limit.
/// For a mesh pair this returns the deepest patch. Use [collide_shape_trimesh_3d] for all patches.
pub fn collide_shapes_3d(
    shape_a: &Shape3d,
    tf_a: Transform3,
    shape_b: &Shape3d,
    tf_b: Transform3,
    speculative_distance: f32,
    simd_mode: SimdMode,
) -> Manifold3d {
    collide_shapes_3d_with_options(
        shape_a,
        tf_a,
        shape_b,
        tf_b,
        speculative_distance,
        ShapeQueryOptions3d::default(),
        simd_mode,
    )
}
/// Contact patch from A toward B honoring `options` (`back_face_mode`, `extra_convex_radius`,
/// and `active_edge_movement_direction`).
pub fn collide_shapes_3d_with_options(
    shape_a: &Shape3d,
    tf_a: Transform3,
    shape_b: &Shape3d,
    tf_b: Transform3,
    speculative_distance: f32,
    options: ShapeQueryOptions3d,
    simd_mode: SimdMode,
) -> Manifold3d {
    let (a, b, ta, tb, limit, mode) = (
        shape_a.baked(),
        shape_b.baked(),
        tf_a,
        tf_b,
        speculative_distance,
        simd_mode,
    );
    let extra = options.extra_convex_radius;
    if !valid_tf(ta)
        || !valid_tf(tb)
        || !limit.is_finite()
        || limit < 0.0
        || !extra.is_finite()
        || extra < 0.0
        || a.validate().is_err()
        || b.validate().is_err()
    {
        return Manifold3d::default();
    }
    if matches!(a, Shape3d::Empty(_)) || matches!(b, Shape3d::Empty(_)) {
        return Manifold3d::default();
    }
    if let Shape3d::TaperedCapsule(c) = a
        && let Some(s) = c.simple()
    {
        return collide_shapes_3d_with_options(&s, ta, b, tb, limit, options, mode);
    }
    if let Shape3d::TaperedCapsule(c) = b
        && let Some(s) = c.simple()
    {
        return collide_shapes_3d_with_options(a, ta, &s, tb, limit, options, mode);
    }
    if let Shape3d::TaperedCylinder(c) = a
        && let Some(s) = c.simple()
    {
        return collide_shapes_3d_with_options(&s, ta, b, tb, limit, options, mode);
    }
    if let Shape3d::TaperedCylinder(c) = b
        && let Some(s) = c.simple()
    {
        return collide_shapes_3d_with_options(a, ta, &s, tb, limit, options, mode);
    }
    if let Shape3d::HalfSpace(h) = b {
        return plane_patch(a, ta, *h, tb, limit, extra, mode);
    }
    if let Shape3d::HalfSpace(h) = a {
        return plane_patch(b, tb, *h, ta, limit, extra, mode).flip();
    }
    if b.is_concave() {
        let mut result = Manifold3d::default();
        visit_clustered_with_options(a, ta, b, tb, limit, mode, options, None, |m| {
            if m.depth() < result.depth() {
                result = m
            }
        });
        return result;
    }
    if a.is_concave() {
        return collide_shapes_3d_with_options(b, tb, a, ta, limit, options, mode).flip();
    }
    // Keep all witness arithmetic and patch reduction relative to A.
    let origin = ta.p;
    let (ta, tb) = crate::relative_pair(ta, tb);
    if extra == 0.0
        && let (Shape3d::Box(x), Shape3d::Box(y)) = (a, b)
    {
        return collide_boxes_3d(*x, ta, *y, tb, limit).translated(origin);
    }
    let m = match (
        Sweep::new_with_extra(a, ta, extra),
        Sweep::new(b, tb),
        Poly::new_with_extra(a, ta, mode, extra),
        Poly::new(b, tb, mode),
    ) {
        (Some(x), Some(y), _, _) => sweeps(x, y, limit),
        (_, Some(y), Some(x), _) => poly_sweep(x, y, limit),
        (Some(x), _, _, Some(y)) => poly_sweep(y, x, limit).flip(),
        (_, _, Some(x), Some(y)) => polys(x, y, limit),
        (_, _, Some(x), None) => {
            let base = if let (Some(sa), Some(sb)) = (convex(a, mode), convex(b, mode)) {
                let ia = InflatedSupport { inner: sa, extra };
                collide_convex_gjk_epa(&ia, ta, &sb, tb, limit)
            } else {
                Manifold3d::default()
            };
            if let Shape3d::Cylinder(cyl) = b
                && extra == 0.0
            {
                let enriched = enrich_poly_cylinder(x, *cyl, tb, base, limit);
                if enriched.point_count > 1 {
                    enriched
                } else {
                    let fa = supporting_face_along(a, ta, base.normal, extra, mode);
                    let fb = supporting_face_along(b, tb, -base.normal, 0.0, mode);
                    clip_supporting_faces(ta, tb, fa, fb, base, limit)
                }
            } else if base.point_count > 0 {
                let fa = supporting_face_along(a, ta, base.normal, extra, mode);
                let fb = supporting_face_along(b, tb, -base.normal, 0.0, mode);
                clip_supporting_faces(ta, tb, fa, fb, base, limit)
            } else {
                base
            }
        }
        (_, _, None, Some(y)) => {
            let base = if let (Some(sa), Some(sb)) = (convex(a, mode), convex(b, mode)) {
                let ia = InflatedSupport { inner: sa, extra };
                collide_convex_gjk_epa(&ia, ta, &sb, tb, limit)
            } else {
                Manifold3d::default()
            };
            if let Shape3d::Cylinder(cyl) = a
                && extra == 0.0
            {
                let enriched = enrich_poly_cylinder(y, *cyl, ta, base.flip(), limit).flip();
                if enriched.point_count > 1 {
                    enriched
                } else {
                    let fa = supporting_face_along(a, ta, base.normal, extra, mode);
                    let fb = supporting_face_along(b, tb, -base.normal, 0.0, mode);
                    clip_supporting_faces(ta, tb, fa, fb, base, limit)
                }
            } else if base.point_count > 0 {
                let fa = supporting_face_along(a, ta, base.normal, extra, mode);
                let fb = supporting_face_along(b, tb, -base.normal, 0.0, mode);
                clip_supporting_faces(ta, tb, fa, fb, base, limit)
            } else {
                base
            }
        }
        _ => {
            if let (Some(x), Some(y)) = (convex(a, mode), convex(b, mode)) {
                let ix = InflatedSupport { inner: x, extra };
                let base = collide_convex_gjk_epa(&ix, ta, &y, tb, limit);
                if base.point_count == 0 {
                    base
                } else if let (Shape3d::Cylinder(ca), Shape3d::Cylinder(cb)) = (a, b)
                    && extra == 0.0
                {
                    let cap_pair = enrich_cylinder_pair(*ca, ta, *cb, tb, base, limit);
                    if cap_pair.point_count > 1 {
                        cap_pair
                    } else {
                        let fa = supporting_face_along(a, ta, base.normal, 0.0, mode);
                        let fb = supporting_face_along(b, tb, -base.normal, 0.0, mode);
                        clip_supporting_faces(ta, tb, fa, fb, base, limit)
                    }
                } else {
                    let fa = supporting_face_along(a, ta, base.normal, extra, mode);
                    let fb = supporting_face_along(b, tb, -base.normal, 0.0, mode);
                    clip_supporting_faces(ta, tb, fa, fb, base, limit)
                }
            } else {
                Manifold3d::default()
            }
        }
    };
    if m.point_count == 0 {
        Manifold3d::default()
    } else {
        m.translated(origin)
    }
}
/// Replaces the output with up to eight clustered patches, oriented from shape A toward mesh B.
/// Reuse an output vector of capacity eight to keep traversal allocation-free.
pub fn collide_shape_trimesh_3d(
    shape_a: &Shape3d,
    tf_a: Transform3,
    mesh_b: &TriMesh3d,
    tf_b: Transform3,
    speculative_distance: f32,
    simd_mode: SimdMode,
    out: &mut Vec<Manifold3d>,
) {
    out.clear();
    visit_clustered_with_options(
        shape_a.baked(),
        tf_a,
        mesh_b,
        tf_b,
        speculative_distance,
        simd_mode,
        ShapeQueryOptions3d::default(),
        None,
        |m| out.push(m),
    )
}
// Use the finite shape as origin even when the plane was supplied first.
fn plane_patch(
    a: &Shape3d,
    ta: Transform3,
    h: crate::HalfSpace3d,
    tb: Transform3,
    limit: f32,
    extra: f32,
    mode: SimdMode,
) -> Manifold3d {
    let Some(core) = convex(a, mode) else {
        return Manifold3d::default();
    };
    let origin = ta.p;
    let world_n = unit_or(tb.q.rotate(h.normal), Vec3::Y);
    let world_plane_gap = (wide(origin) - wide(tb.p)).dot(wide(world_n)) - h.offset as f64;
    let (ta, tb) = crate::relative_pair(ta, tb);
    let n = world_n;
    let d = ta.q.inv_rotate(-n);
    let deepest = core.support(d) + d * (core.radius() + extra);

    let mut cands = [ManifoldPoint3d::default(); 64];
    let mut cand_count = 0usize;
    let mut add = |i: usize, v: Vec3| {
        let x = ta.q.rotate(v);
        let gap = (world_plane_gap + wide(n).dot(wide(x))) as f32;
        if gap <= limit && gap.is_finite() && x.is_finite() {
            let b_pt = x - n * gap;
            if b_pt.is_finite() {
                let pt = ManifoldPoint3d {
                    local_anchor_a: local(ta, x),
                    local_anchor_b: local(tb, b_pt),
                    point: x + (b_pt - x) * 0.5,
                    separation: gap + 0.0,
                    normal_impulse: 0.0,
                    feature_id: FeatureId3d::new(11, (i >> 8) as u8, i as u8, false),
                };
                if cand_count == cands.len() {
                    cand_count = reduce_cluster_points(&mut cands, cand_count, -n);
                }
                cands[cand_count] = pt;
                cand_count += 1;
            }
        }
    };
    let inflate = d * extra;
    match a {
        Shape3d::Box(b) => {
            for i in 0..8 {
                add(i, box_vertex(b.half_extents, i) + inflate);
            }
        }
        Shape3d::ConvexHull(h) => {
            let r_shift = d * (h.radius() + extra);
            for (i, &v) in h.vertices().iter().enumerate() {
                add(i, v + r_shift);
            }
        }
        Shape3d::Capsule(c) => {
            let r_shift = d * (c.radius + extra);
            add(0, c.a + r_shift);
            add(1, c.b + r_shift);
        }
        Shape3d::TaperedCapsule(c) => {
            if let Some(Shape3d::Sphere(s)) = c.simple() {
                add(0, s.center + d * (s.radius + extra));
            } else {
                add(0, c.a + d * (c.radius_a + extra));
                add(1, c.b + d * (c.radius_b + extra));
            }
        }
        Shape3d::Cylinder(c) => {
            // Match Jolt CylinderShape::GetSupportingFace: 8-vertex cap up to 45 deg,
            // aligned to tilt only beyond 5 deg; 2-vertex barrel line beyond 45 deg.
            let xz_sq = d.x * d.x + d.z * d.z;
            let y_sq = d.y * d.y;
            if y_sq >= xz_sq {
                let end = Vec3::Y
                    * if d.y >= 0.0 {
                        c.half_height
                    } else {
                        -c.half_height
                    };
                let aligned = xz_sq > CYLINDER_TILT_ALIGN_TAN_SQ * y_sq;
                let u = if aligned {
                    Vec3::new(d.x, 0.0, d.z) * (1.0 / sqrt_f32(xz_sq))
                } else {
                    Vec3::X
                };
                let v = Vec3::new(-u.z, 0.0, u.x);
                for (i, &(cx, sy)) in OCT.iter().enumerate() {
                    add(
                        cap_id(d, aligned, i),
                        end + (u * cx + v * sy) * c.radius + inflate,
                    );
                }
                // The octagon can miss the entire shallow circular contact.
                if xz_sq > 0.0 {
                    add(cap_id(d, aligned, OCT.len()), deepest);
                }
            } else {
                let v = Vec3::new(d.x, 0.0, d.z) * (c.radius / sqrt_f32(xz_sq));
                let cap = Vec3::Y * c.half_height;
                add(0, v - cap + inflate);
                add(1, v + cap + inflate);
            }
        }
        Shape3d::TaperedCylinder(c) => {
            let core = c.core_frustum();
            let r_shift = d * (c.convex_radius + extra);
            let xz_sq = d.x * d.x + d.z * d.z;
            let y_sq = d.y * d.y;
            let normal_xz = if xz_sq > 0.0 {
                Vec3::new(d.x, 0.0, d.z) * (1.0 / sqrt_f32(xz_sq))
            } else {
                Vec3::X
            };
            let side_n = c.side_normal_from_xz(normal_xz);
            let y_top = core.y_top as f32;
            let y_bot = core.y_bot as f32;
            let r_top = core.r_top as f32;
            let r_bot = core.r_bot as f32;
            if abs_f32(side_n.dot(d)) > abs_f32(d.y) {
                add(0, normal_xz * r_bot + Vec3::Y * y_bot + r_shift);
                add(1, normal_xz * r_top + Vec3::Y * y_top + r_shift);
                add(2, deepest);
            } else {
                let (cap_y, cap_r) = if d.y >= 0.0 {
                    (y_top, r_top)
                } else {
                    (y_bot, r_bot)
                };
                if cap_r <= 1.0e-3 {
                    add(0, deepest);
                } else {
                    let aligned = xz_sq > CYLINDER_TILT_ALIGN_TAN_SQ * y_sq;
                    let u = if aligned { normal_xz } else { Vec3::X };
                    let v = Vec3::new(-u.z, 0.0, u.x);
                    let end = Vec3::Y * cap_y;
                    for (i, &(cx, sy)) in OCT.iter().enumerate() {
                        add(
                            cap_id(d, aligned, i),
                            end + (u * cx + v * sy) * cap_r + r_shift,
                        );
                    }
                    // Always include the exact deepest support witness so small tilts below the
                    // octagon alignment threshold never miss real circular-rim penetration.
                    add(cap_id(d, aligned, OCT.len()), deepest);
                }
            }
        }
        _ => add(0, deepest),
    }
    if cand_count == 0 {
        return Manifold3d::default();
    }
    let kept = reduce_cluster_points(&mut cands, cand_count, -n);
    let mut m = Manifold3d::with_normal(-n);
    m.point_count = kept as u8;
    m.points[..kept].copy_from_slice(&cands[..kept]);
    m.translated(origin)
}
fn octant(n: Vec3) -> u8 {
    u8::from(n.x < 0.0) | u8::from(n.y < 0.0) << 1 | u8::from(n.z < 0.0) << 2
}
// The box axes and corners live in mesh coordinates rebased at the box center.
// Only a winning edge needs a segment witness. The axes are shared by all faces.
struct MeshBox {
    axes: [Vec3; 3],
    half: Vec3,
    corners: [Vec3; 8],
}
impl MeshBox {
    fn new(b: Box3d, t: Transform3) -> Self {
        Self {
            axes: AXES.map(|axis| t.q.rotate(axis)),
            half: b.half_extents,
            corners: core::array::from_fn(|i| t.q.rotate(box_vertex(b.half_extents, i))),
        }
    }
    // A shared plane can support the entire incident quad. Use its four
    // corners only when every projected witness has a real owning triangle.
    // Folds, exposed edges, partial coverage and deep contacts stay on SAT.
    fn welded_face(
        &self,
        faces: &[SurfaceTriangle],
        bounds: Aabb3,
        ta: Transform3,
        tb: Transform3,
        limit: f32,
        one_sided: bool,
    ) -> Option<Manifold3d> {
        let first = faces.first()?;
        let origin = first.vertices[0];
        let normal = first.normal;
        let plane = origin + tb.p;
        let offset = plane.dot(normal);
        if one_sided && offset > coords(self.half).iter().copied().fold(0.0, max_f32) {
            return None;
        }
        let n = if !one_sided && offset > 0. {
            normal
        } else {
            -normal
        };
        let mut incident = 0;
        let mut alignment = 0.;
        for (i, axis) in self.axes.iter().enumerate() {
            let d = axis.dot(n);
            if abs_f32(d) > alignment {
                alignment = abs_f32(d);
                incident = 2 * i + usize::from(d > 0.);
            }
        }
        if alignment < 0.9999 {
            return None;
        }
        let verts = BOX_FACES[incident].map(|i| self.corners[i]);
        // Restrict welding to narrow footprints. When both dimensions span
        // multiple half-edges, retain the per-triangle clipping features.
        let width2 = min_f32(
            (verts[0] - verts[1]).length_squared(),
            (verts[0] - verts[3]).length_squared(),
        );
        let gaps = verts.map(|p| (plane - p).dot(n));
        let depth = min_f32(limit, coords(self.half)[incident / 2] * 0.01);
        if gaps.iter().any(|&g| g > limit || g < -depth) {
            return None;
        }
        for f in faces {
            if f.normal.dot(normal) < 0.99999 {
                return None;
            }
            for (i, &v) in f.vertices.iter().enumerate() {
                let w = f.vertices[(i + 1) % 3];
                if (w - v).length_squared() <= 4. * width2
                    || wide(v).sub(wide(origin)).dot(wide(normal)).abs() > 1.0e-5
                {
                    return None;
                }
                if f.angles[i] != -1 && bounds.intersects(Aabb3::new(v.min(w), v.max(w))) {
                    return None;
                }
            }
        }
        let mut patch = Manifold3d::with_normal(n);
        for (j, (&a, &gap)) in verts.iter().zip(&gaps).enumerate() {
            let b = a + n * gap;
            let projected = b - tb.p;
            let _owner = faces.iter().find(|f| {
                let [u, v, w] = f.vertices;
                (v - u).cross(projected - u).dot(normal) >= -1.0e-5
                    && (w - v).cross(projected - v).dot(normal) >= -1.0e-5
                    && (u - w).cross(projected - w).dot(normal) >= -1.0e-5
            })?;
            // Do not XOR owning triangle ID: welded flat-plane slides keep persistent corner IDs.
            let mut key = FeatureId3d::new(1, 255, j as u8, true);
            key.0 |= (incident as u32) << 17;
            patch.add(ta, tb, a, b, key, limit);
        }
        (patch.point_count == 4).then_some(patch)
    }
    fn collide(
        &self,
        a: Poly<'_>,
        b: Poly<'_>,
        v: [Vec3; 3],
        normal: Vec3,
        limit: f32,
        one_sided: bool,
    ) -> Manifold3d {
        let empty = Manifold3d::default();
        let p = v.map(|x| x + b.tf.p);
        let side = p[0].dot(normal);
        let n = if !one_sided && side > 0. {
            -normal
        } else {
            normal
        };
        let fb = FaceAxis {
            index: usize::from(!one_sided && side > 0.),
            n,
            gap: (a.support(-n) - p[0]).dot(n),
        };
        if fb.gap > limit + a.margin() {
            return empty;
        }
        let h = coords(self.half);
        let mut fa = FaceAxis {
            index: 0,
            n: Vec3::ZERO,
            gap: f32::NEG_INFINITY,
        };
        for (i, &axis) in self.axes.iter().enumerate() {
            let [x, y, z] = p.map(|v| v.dot(axis));
            let low = min_f32(x, min_f32(y, z)) - h[i];
            let high = -max_f32(x, max_f32(y, z)) - h[i];
            if low > limit + a.margin() || high > limit + a.margin() {
                return empty;
            }
            if high > fa.gap {
                fa = FaceAxis {
                    index: 2 * i,
                    n: -axis,
                    gap: high,
                };
            }
            if low > fa.gap {
                fa = FaceAxis {
                    index: 2 * i + 1,
                    n: axis,
                    gap: low,
                };
            }
        }
        let pushing_down = one_sided && fa.n.dot(normal) > 0.25;
        let use_fb = pushing_down || fb.gap > fa.gap + 1e-6;
        let gap = if pushing_down {
            fb.gap
        } else {
            max_f32(fa.gap, fb.gap)
        };
        let mut highest = min_f32(gap + 1e-5, limit + a.margin());
        let mut winner = None;
        for (j, &start) in p.iter().enumerate() {
            let edge = p[(j + 1) % 3] - start;
            let length = edge.length_squared();
            if length == 0. || !length.is_finite() {
                return polys(a, b, limit);
            }
            let outward = edge.cross(normal);
            for (i, &axis) in self.axes.iter().enumerate() {
                let mut n = axis.cross(edge);
                let len2 = n.length_squared();
                if len2 <= 1e-12 * length {
                    let cross = wide(axis).cross(wide(p[(j + 1) % 3]) - wide(start));
                    let bound = f64::from(limit + a.margin()) * sqrt(cross.norm2());
                    if a.gap(b, cross) > bound || a.gap(b, -cross) > bound {
                        return empty;
                    }
                    continue;
                }
                // Choose the sign for which this edge supports the triangle.
                // The opposite sign supports a vertex and is redundant with
                // the face/edge axes of the Minkowski difference.
                if n.dot(outward) > 0. {
                    n = -n;
                }
                let u = n.dot(self.axes[(i + 1) % 3]);
                let v = n.dot(self.axes[(i + 2) % 3]);
                let start_dot = start.dot(n);
                let raw = start_dot - abs_f32(u) * h[(i + 1) % 3] - abs_f32(v) * h[(i + 2) % 3];
                let scale = abs_f32(start.x * n.x)
                    + abs_f32(start.y * n.y)
                    + abs_f32(start.z * n.z)
                    + abs_f32(u) * h[(i + 1) % 3]
                    + abs_f32(v) * h[(i + 2) % 3];
                let (separation, unit_n) =
                    if abs_f32(raw) <= scale * 64. * f32::EPSILON || !raw.is_finite() {
                        // Recompute cancellation-sensitive edge axes in f64 with
                        // identical outward orientation and single normalization.
                        let edge64 = wide(p[(j + 1) % 3]) - wide(start);
                        let mut axis64 = wide(axis).cross(edge64);
                        if axis64.dot(wide(outward)) > 0. {
                            axis64 = -axis64;
                        }
                        let len64 = crate::precision::sqrt(axis64.norm2());
                        if len64.is_finite() && len64 > 0. {
                            let inv64 = 1. / len64;
                            let u64 = axis64.dot(wide(self.axes[(i + 1) % 3]));
                            let v64 = axis64.dot(wide(self.axes[(i + 2) % 3]));
                            let raw64 = wide(start).dot(axis64)
                                - u64.abs() * h[(i + 1) % 3] as f64
                                - v64.abs() * h[(i + 2) % 3] as f64;
                            let unit = Vec3::new(
                                (axis64.x * inv64) as f32,
                                (axis64.y * inv64) as f32,
                                (axis64.z * inv64) as f32,
                            );
                            ((raw64 * inv64) as f32, unit)
                        } else {
                            let inv = 1. / baryx_foundation::math::sqrt_f32(len2);
                            (raw * inv, n * inv)
                        }
                    } else {
                        if raw <= 0. && (highest >= 0. || raw * raw >= highest * highest * len2) {
                            continue;
                        }
                        let inv = 1. / baryx_foundation::math::sqrt_f32(len2);
                        (raw * inv, n * inv)
                    };
                if separation > limit + a.margin() {
                    return empty;
                }
                if separation > highest && u != 0. && v != 0. {
                    highest = separation;
                    winner = Some((i, j, unit_n));
                }
            }
        }
        if let Some((i, j, n)) = winner
            && !(one_sided && n.dot(normal) > 0.25)
        {
            let (_, id) = box_witness(a.tf, self.half, i, n);
            let (x, y) = closest_segments(self.edge(id), [p[j], p[(j + 1) % 3]]);
            let mut patch = Manifold3d::with_normal(n);
            patch.add(
                a.tf,
                b.tf,
                x + n * a.margin(),
                y,
                FeatureId3d::new(3, id as u8, j as u8, false),
                limit,
            );
            return patch;
        }
        let patch = if use_fb {
            clip_faces::<8>(b, a, fb, limit).flip()
        } else {
            clip_faces::<8>(a, b, fa, limit)
        };
        if patch.point_count == 0 && gap <= 0.0 {
            return polys(a, b, limit);
        }
        if patch.point_count != 0 || gap <= 0. || (limit + a.margin()) == 0. {
            return patch;
        }
        // Speculative corner contacts have no overlapping face projections.
        let max_g = limit + a.margin();
        let mut best = max_g * max_g;
        let mut result = empty;
        for i in 0..12 {
            let e = self.edge(i);
            let lo = e[0].min(e[1]);
            let hi = e[0].max(e[1]);
            for j in 0..3 {
                let (x, y) = (p[j], p[(j + 1) % 3]);
                if (x.min(y) - hi)
                    .max(lo - x.max(y))
                    .max(Vec3::ZERO)
                    .length_squared()
                    > best
                {
                    continue;
                }
                let (x, y) = closest_segments(e, [x, y]);
                let d = (y - x).length_squared();
                if d < best || (d == best && result.point_count == 0) {
                    best = d;
                    let n = unit_or(y - x, fa.n);
                    result = Manifold3d::with_normal(n);
                    result.add(
                        a.tf,
                        b.tf,
                        x + n * a.margin(),
                        y,
                        FeatureId3d::new(7, i as u8, j as u8, false),
                        limit,
                    );
                }
            }
        }
        result
    }
    fn edge(&self, id: usize) -> [Vec3; 2] {
        let axis = id / 4;
        let bits = ((id & 1) << ((axis + 1) % 3)) | (((id >> 1) & 1) << ((axis + 2) % 3));
        [self.corners[bits], self.corners[bits | (1 << axis)]]
    }
}
/// Interior reference point for every convex shape, used to determine triangle front/back
/// side independently of oblique GJK/SAT witness normals.
fn convex_interior_point(a: &Shape3d, ta: Transform3) -> Vec3 {
    match a.baked() {
        Shape3d::Sphere(s) => world(ta, s.center),
        Shape3d::Capsule(c) => world(ta, (c.a + c.b) * 0.5),
        Shape3d::TaperedCapsule(c) => world(ta, (c.a + c.b) * 0.5),
        Shape3d::TaperedCylinder(c) => world(ta, Vec3::Y * (c.center_of_mass_y() as f32)),
        Shape3d::Box(_) | Shape3d::Cylinder(_) => ta.p,
        Shape3d::ConvexHull(h) => world(ta, h.centroid()),
        _ => ta.p,
    }
}
#[allow(clippy::too_many_arguments)]
pub(crate) fn triangle_patch_with_options(
    a: &Shape3d,
    ta: Transform3,
    face: crate::trimesh::SurfaceTriangle,
    tb: Transform3,
    limit: f32,
    mode: SimdMode,
    back_face_mode: BackFaceMode,
    movement_dir: Option<Vec3>,
    extra: f32,
) -> Manifold3d {
    prepared_triangle_patch(
        a,
        ta,
        face,
        tb,
        limit,
        mode,
        back_face_mode,
        movement_dir,
        extra,
        None,
        None,
    )
}
/// Stack-only polygon support produced by clipping a huge/needle triangle in `f64`
/// against the query shape's local neighborhood box `[-half, +half]^3`.
#[derive(Clone, Copy)]
struct ClippedTriangleSupport {
    verts: [Vec3; 10],
    count: usize,
}

impl ConvexSupport3d for ClippedTriangleSupport {
    fn support(&self, d: Vec3) -> Vec3 {
        let mut best = self.verts[0];
        let mut best_dot = best.dot(d);
        for &q in &self.verts[1..self.count] {
            let dot = q.dot(d);
            if dot > best_dot {
                best_dot = dot;
                best = q;
            }
        }
        best
    }
}

/// Clips a triangle in `f64` against the axis-aligned box `[-half, +half]^3` without allocations.
fn clip_triangle_to_box_f64(tri: [DVec3; 3], half: f64) -> ([Vec3; 10], usize) {
    let mut bufs = [[DVec3::ZERO; 10]; 2];
    bufs[0][..3].copy_from_slice(&tri);
    let mut src = 0usize;
    let mut count = 3usize;
    for axis in 0..3 {
        for sign in [-1.0_f64, 1.0_f64] {
            if count == 0 {
                return ([Vec3::ZERO; 10], 0);
            }
            let dst = 1 - src;
            let mut out_len = 0usize;
            let coord = |p: DVec3| match axis {
                0 => p.x,
                1 => p.y,
                _ => p.z,
            };
            let set_coord = |mut p: DVec3, val: f64| {
                match axis {
                    0 => p.x = val,
                    1 => p.y = val,
                    _ => p.z = val,
                }
                p
            };
            let mut prev = bufs[src][count - 1];
            let mut prev_d = half - sign * coord(prev);
            for i in 0..count {
                let cur = bufs[src][i];
                let cur_d = half - sign * coord(cur);
                let prev_in = prev_d >= 0.0;
                let cur_in = cur_d >= 0.0;
                if prev_in != cur_in {
                    let denom = prev_d - cur_d;
                    if denom != 0.0 && out_len < 10 {
                        let t = clamp_f64(prev_d / denom, 0.0, 1.0);
                        let inter = set_coord(prev.add(cur.sub(prev).scale(t)), sign * half);
                        bufs[dst][out_len] = inter;
                        out_len += 1;
                    }
                }
                if cur_in && out_len < 10 {
                    bufs[dst][out_len] = cur;
                    out_len += 1;
                }
                prev = cur;
                prev_d = cur_d;
            }
            src = dst;
            count = out_len;
        }
    }
    let mut out = [Vec3::ZERO; 10];
    for i in 0..count {
        out[i] = bufs[src][i].narrow();
    }
    (out, count)
}

#[allow(clippy::too_many_arguments)]
fn prepared_triangle_patch(
    a: &Shape3d,
    ta: Transform3,
    face: crate::trimesh::SurfaceTriangle,
    tb: Transform3,
    limit: f32,
    mode: SimdMode,
    back_face_mode: BackFaceMode,
    movement_dir: Option<Vec3>,
    extra: f32,
    prepared: Option<&MeshBox>,
    mesh: Option<&TriMesh3d>,
) -> Manifold3d {
    let Some(raw_support) = convex(a, mode) else {
        return Manifold3d::default();
    };
    let support = InflatedSupport {
        inner: raw_support,
        extra,
    };
    let v = face.vertices;
    let normal = face.normal;
    let world_tri_n = tb.q.rotate(normal);
    let plane_point = world(tb, v[0]);
    let one_sided = back_face_mode == BackFaceMode::IgnoreBackFaces;

    // For one-sided surfaces (IgnoreBackFaces), cull bodies completely behind the triangle plane
    // while keeping straddling bodies (e.g. a thin box sunk past its center) recovering upward.
    if one_sided {
        let highest = world(ta, support.support(ta.q.inv_rotate(world_tri_n)))
            + world_tri_n * support.radius();
        if (highest - plane_point).dot(world_tri_n) <= 0.0 {
            return Manifold3d::default();
        }
    }

    let tri = Poly {
        core: Core::Triangle(v, normal, one_sided),
        tf: tb,
        mode,
        extra_margin: 0.0,
    };
    let poly = Poly::new_with_extra(a, ta, mode, extra);
    let mut clipped_tri: Option<ClippedTriangleSupport> = None;
    let mut m = if let Some(s) = Sweep::new_with_extra(a, ta, extra) {
        poly_sweep(tri, s, limit).flip()
    } else if let Some(poly) = poly {
        if let Some(b) = prepared {
            b.collide(poly, tri, v, normal, limit, one_sided)
        } else {
            polys(poly, tri, limit)
        }
    } else {
        // Clip huge/needle triangles in `f64` around `ta.p` before GJK/EPA so 200 m sliver
        // coordinates cannot cause `f32` cancellation or ill-conditioned EPA polytopes (N1).
        let local_bounds = a.compute_aabb(Transform3::IDENTITY);
        let r_a = local_bounds.min.abs().max(local_bounds.max.abs()).length() + extra;
        let half = 4.0 * f64::from(r_a) + f64::from(limit) + 0.05;
        let clip_trigger = baryx_foundation::math::max_f64(half * 2.0, 8.0 + f64::from(limit));
        let v_rel = v.map(|p| {
            crate::precision::rotate(tb.q, wide(p))
                .add(wide(tb.p))
                .sub(wide(ta.p))
        });
        let needs_clip = v_rel.iter().any(|p| {
            p.x.abs() > clip_trigger || p.y.abs() > clip_trigger || p.z.abs() > clip_trigger
        });
        if needs_clip {
            let (mut verts, count) = clip_triangle_to_box_f64(v_rel, half);
            if count < 3 {
                return Manifold3d::default();
            }
            clipped_tri = Some(ClippedTriangleSupport { verts, count });
            let mut center = DVec3::ZERO;
            for &p in &verts[..count] {
                center = center.add(wide(p));
            }
            let center_v = center.scale(1.0 / count as f64).narrow();
            for p in &mut verts[..count] {
                *p -= center_v;
            }
            let support_b = ClippedTriangleSupport { verts, count };
            let ta_zero = Transform3 {
                p: Vec3::ZERO,
                q: ta.q,
            };
            let tb_clipped = Transform3 {
                p: center_v,
                q: baryx_foundation::math::Quat::IDENTITY,
            };
            let mut cm = collide_convex_gjk_epa(&support, ta_zero, &support_b, tb_clipped, limit);
            let inv_tb_q = tb.q.conjugate();
            let ta_p = wide(ta.p);
            let tb_p = wide(tb.p);
            let cv = wide(center_v);
            for pt in cm.points_mut() {
                let wb_rel = cv.add(wide(pt.local_anchor_b));
                pt.local_anchor_b =
                    crate::precision::rotate(inv_tb_q, ta_p.add(wb_rel).sub(tb_p)).narrow();
                pt.point += ta.p;
            }
            cm
        } else {
            collide_convex_gjk_epa(&support, ta, &v, tb, limit)
        }
    };
    if m.point_count == 0 {
        return Manifold3d::default();
    }

    // Determine side using every convex shape's interior centroid/center (never falling back
    // to witness normal on oblique valley edges). One-sided mode always treats hits as front-side.
    let mut n = world_tri_n;
    let side = if one_sided {
        1.0
    } else {
        let interior = convex_interior_point(a, ta);
        let d = (interior - plane_point).dot(n);
        if d != 0.0 { d } else { n.dot(-m.normal) }
    };
    let backside = !one_sided && side < 0.0;
    if side > 0.0 {
        n = -n;
    }

    // One-sided recovery guard for non-poly GJK/EPA shapes (Cylinder, TaperedCapsule, LargeHull)
    // straddling the triangle plane: never allow EPA to eject downward through the surface.
    if one_sided && m.normal.dot(world_tri_n) > 0.25 {
        let extreme = world(ta, support.support(ta.q.inv_rotate(n))) + n * support.radius();
        let projected = extreme - n * (extreme - plane_point).dot(n);
        if face.contains_projection(local(tb, projected)) {
            let mut rec = Manifold3d::with_normal(n);
            rec.add(ta, tb, extreme, projected, m.points[0].feature_id, limit);
            m = rec;
        } else {
            return Manifold3d::default();
        }
    }

    if n != m.normal {
        let local_outward = tb.q.inv_rotate(-m.normal);
        let mut action = EdgeFilterResult::Keep;
        for p in m.points() {
            let res = face.classify_contact_normal(p.local_anchor_b, local_outward, backside);
            match res {
                EdgeFilterResult::SnapToFace => {
                    action = EdgeFilterResult::SnapToFace;
                    break;
                }
                EdgeFilterResult::Skip => {
                    action = EdgeFilterResult::Skip;
                }
                EdgeFilterResult::Keep => {
                    // Check full multi-triangle vertex fan Voronoi cone on TriMesh3d.
                    if let Some(tm) = mesh
                        && let Some(corner) = face.vertex_corner(p.local_anchor_b)
                        && !tm.is_in_vertex_cone(face.tri_idx, corner, local_outward, backside)
                    {
                        action = EdgeFilterResult::SnapToFace;
                        break;
                    }
                }
            }
        }
        // Jolt ActiveEdges::FixNormal movement hint: if keeping `m.normal` opposes motion less
        // than snapping to the triangle face normal `n`, keep `m.normal` to avoid grazing bounce.
        if action == EdgeFilterResult::SnapToFace
            && let Some(mv) = movement_dir
            && mv != Vec3::ZERO
            && mv.dot(m.normal) < mv.dot(n)
        {
            action = EdgeFilterResult::Keep;
        }
        if action == EdgeFilterResult::Skip {
            return Manifold3d::default();
        }
        if action == EdgeFilterResult::SnapToFace {
            // On an internal seam the face, not the diagonal, supplies the separating
            // direction. Recompute the gap as well as the normal for rounded contacts.
            let extreme = world(ta, support.support(ta.q.inv_rotate(n))) + n * support.radius();
            let projected = extreme - n * (extreme - plane_point).dot(n);
            let projected_inside = face.contains_projection(local(tb, projected));
            // Only fall back to face reclipping when overhanging a narrow strip with a
            // face-aligned contact; never turn a lateral outer-edge SAT hit into a deep face push.
            let is_cylinder = matches!(a, Shape3d::Cylinder(_));
            let is_taper = matches!(a, Shape3d::TaperedCapsule(_) | Shape3d::TaperedCylinder(_));
            if !projected_inside
                && ((poly.is_none() && !is_cylinder && !is_taper && m.normal.dot(n) < 0.995)
                    || m.normal.dot(n) <= 0.5)
            {
                return Manifold3d::default();
            }
            // Reclip on the owning triangle so snapping a seam normal does not
            // collapse a supporting polygon to one vertex. On a general hull the
            // most aligned face need not contain the extreme vertex.
            let mut fixed = Manifold3d::with_normal(n);
            if let Some(poly) = poly {
                let axis = FaceAxis {
                    index: usize::from(backside),
                    n: -n,
                    gap: 0.,
                };
                fixed = if prepared.is_some() {
                    clip_faces::<8>(tri, poly, axis, limit)
                } else {
                    clip_faces::<256>(tri, poly, axis, limit)
                }
                .flip();
            } else if let Shape3d::Cylinder(cyl) = a
                && extra == 0.0
            {
                let ref_idx = usize::from(backside);
                let clipped = enrich_poly_cylinder_face(
                    tri,
                    ref_idx,
                    tri.normal(ref_idx),
                    Manifold3d::with_normal(-n),
                    *cyl,
                    ta,
                    limit,
                );
                if clipped.point_count > 0 {
                    fixed = clipped.flip();
                }
            }
            if projected_inside {
                fixed.add(ta, tb, extreme, projected, m.points[0].feature_id, limit);
            } else if fixed.point_count == 0 {
                if m.normal.dot(n) >= 0.995 {
                    for p in m.points() {
                        fixed.add(
                            ta,
                            tb,
                            world(ta, p.local_anchor_a),
                            world(tb, p.local_anchor_b),
                            p.feature_id,
                            limit,
                        );
                    }
                }
                if fixed.point_count == 0 {
                    return Manifold3d::default();
                }
            }
            m = fixed;
        }
    }
    // Enrich non-poly convex shapes (Cylinder, TaperedCapsule, LargeGjkEpa) with multi-point
    // supporting-face clipping against the triangle.
    if poly.is_none() && m.point_count > 0 {
        let supporting_tri_face = |outward_dir: Vec3| -> SupportingFace {
            if let Some(ct) = clipped_tri {
                let mut out = SupportingFace::EMPTY;
                if world_tri_n.dot(outward_dir) >= 0.0 {
                    for &p in &ct.verts[..ct.count] {
                        out.push(ta.p + p);
                    }
                } else {
                    for &p in ct.verts[..ct.count].iter().rev() {
                        out.push(ta.p + p);
                    }
                }
                out
            } else {
                supporting_face_triangle(v, normal, tb, outward_dir)
            }
        };
        if let Shape3d::Cylinder(cyl) = a
            && extra == 0.0
        {
            let enriched = enrich_poly_cylinder(tri, *cyl, ta, m.flip(), limit).flip();
            if enriched.point_count > 1 {
                m = enriched;
            } else {
                let fa = supporting_face_along(a, ta, m.normal, extra, mode);
                let fb = supporting_tri_face(-m.normal);
                m = clip_supporting_faces(ta, tb, fa, fb, m, limit);
            }
        } else if matches!(
            a.baked(),
            Shape3d::TaperedCapsule(_)
                | Shape3d::TaperedCylinder(_)
                | Shape3d::ConvexHull(_)
                | Shape3d::Cylinder(_)
        ) {
            let fa = supporting_face_along(a, ta, m.normal, extra, mode);
            let fb = supporting_tri_face(-m.normal);
            m = clip_supporting_faces(ta, tb, fa, fb, m, limit);
        }
    }
    m
}
/// Collect up to eight patches for either kind of static triangle surface.
pub fn collide_surface_3d(
    a: &Shape3d,
    ta: Transform3,
    b: &Shape3d,
    tb: Transform3,
    limit: f32,
    mode: SimdMode,
    out: &mut Vec<Manifold3d>,
) {
    collide_surface_3d_with_options(
        a,
        ta,
        b,
        tb,
        limit,
        ShapeQueryOptions3d::default(),
        mode,
        out,
    );
}
/// Collect up to eight clustered surface patches honoring `options`.
#[allow(clippy::too_many_arguments)]
pub fn collide_surface_3d_with_options(
    a: &Shape3d,
    ta: Transform3,
    b: &Shape3d,
    tb: Transform3,
    limit: f32,
    options: ShapeQueryOptions3d,
    mode: SimdMode,
    out: &mut Vec<Manifold3d>,
) {
    out.clear();
    visit_clustered_with_options(
        a.baked(),
        ta,
        b.baked(),
        tb,
        limit,
        mode,
        options,
        None,
        |m| out.push(m),
    );
}
/// Visit clustered contacts with optional cross-frame packet reuse. The
/// callback sees the same order and witnesses as collide_shape_trimesh_3d.
#[allow(clippy::too_many_arguments)]
pub fn visit_cached_trimesh_3d(
    a: &Shape3d,
    ta: Transform3,
    mesh: &TriMesh3d,
    tb: Transform3,
    limit: f32,
    mode: SimdMode,
    cache: &mut MeshCandidateCache3d,
    emit: impl FnMut(Manifold3d),
) {
    visit_clustered_with_options(
        a.baked(),
        ta,
        mesh,
        tb,
        limit,
        mode,
        ShapeQueryOptions3d::default(),
        Some(cache),
        emit,
    );
}
trait Surface {
    fn mesh(&self) -> Option<&TriMesh3d>;
    fn default_back_face_mode(&self) -> BackFaceMode;
    fn visit_faces(
        &self,
        b: Aabb3,
        mode: SimdMode,
        visit: impl FnMut(crate::trimesh::SurfaceTriangle),
    );
}
impl Surface for TriMesh3d {
    fn mesh(&self) -> Option<&TriMesh3d> {
        Some(self)
    }
    fn default_back_face_mode(&self) -> BackFaceMode {
        self.back_face_mode()
    }
    fn visit_faces(
        &self,
        b: Aabb3,
        mode: SimdMode,
        visit: impl FnMut(crate::trimesh::SurfaceTriangle),
    ) {
        self.visit_packets(b, mode, false, None, visit)
    }
}
impl Surface for Shape3d {
    fn mesh(&self) -> Option<&TriMesh3d> {
        if let Shape3d::TriMesh(m) = self {
            Some(m)
        } else {
            None
        }
    }
    fn default_back_face_mode(&self) -> BackFaceMode {
        match self {
            Shape3d::HeightField(h) => h.back_face_mode(),
            Shape3d::Voxels(v) => v.back_face_mode(),
            Shape3d::TriMesh(m) => m.back_face_mode(),
            _ => BackFaceMode::CollideWithBackFaces,
        }
    }
    fn visit_faces(
        &self,
        b: Aabb3,
        mode: SimdMode,
        visit: impl FnMut(crate::trimesh::SurfaceTriangle),
    ) {
        match self {
            Shape3d::HeightField(h) => h.visit(b, mode, visit),
            Shape3d::Voxels(v) => v.visit(b, mode, visit),
            Shape3d::TriMesh(m) => m.visit_faces(b, mode, visit),
            _ => (),
        }
    }
}
/// Visit unclustered contact patches with stable primitive IDs and supporting face normals.
pub fn visit_contact_patches_3d(
    a: &Shape3d,
    ta: Transform3,
    b: &Shape3d,
    tb: Transform3,
    limit: f32,
    mode: SimdMode,
    mut emit: impl FnMut(u32, Manifold3d, Vec3),
) {
    visit_oriented_patches_3d(a, ta, b, tb, limit, mode, |id, m, n, _| emit(id, m, n));
}
/// Like visit_contact_patches_3d, retaining the side before normal reorientation.
pub fn visit_oriented_patches_3d(
    a: &Shape3d,
    ta: Transform3,
    b: &Shape3d,
    tb: Transform3,
    limit: f32,
    mode: SimdMode,
    emit: impl FnMut(u32, Manifold3d, Vec3, bool),
) {
    visit_oriented_patches_3d_with_options(
        a,
        ta,
        b,
        tb,
        limit,
        ShapeQueryOptions3d::default(),
        mode,
        emit,
    );
}
/// Like [visit_oriented_patches_3d], honoring `options` (`back_face_mode`, `extra_convex_radius`,
/// and `active_edge_movement_direction`).
#[allow(clippy::too_many_arguments)]
pub fn visit_oriented_patches_3d_with_options(
    a: &Shape3d,
    ta: Transform3,
    b: &Shape3d,
    tb: Transform3,
    limit: f32,
    options: ShapeQueryOptions3d,
    mode: SimdMode,
    mut emit: impl FnMut(u32, Manifold3d, Vec3, bool),
) {
    let (a, b) = (a.baked(), b.baked());
    if !b.is_concave() {
        let m = collide_shapes_3d_with_options(a, ta, b, tb, limit, options, mode);
        if m.point_count > 0 {
            // A radial contact at a box or hull rim may be buried by the neighboring tile.
            // Preserve the actual separating normal and supply the closest face axis
            // separately so the moving-body collector can defer that rim.
            let face = match b {
                Shape3d::Box(_) => {
                    let local = tb.q.inv_rotate(m.normal);
                    let v = local.abs();
                    let axis = if v.x >= v.y && v.x >= v.z {
                        Vec3::X
                    } else if v.y >= v.z {
                        Vec3::Y
                    } else {
                        Vec3::Z
                    };
                    let n = tb.q.rotate(axis);
                    if n.dot(m.normal) < 0. { -n } else { n }
                }
                Shape3d::ConvexHull(h) => {
                    // Find closest face normal on B opposing m.normal (which points A -> B).
                    let local_n = tb.q.inv_rotate(-m.normal);
                    let mut best = h.planes()[0].normal;
                    let mut best_dot = best.dot(local_n);
                    for p in &h.planes()[1..] {
                        let d = p.normal.dot(local_n);
                        if d > best_dot {
                            best_dot = d;
                            best = p.normal;
                        }
                    }
                    -tb.q.rotate(best)
                }
                _ => m.normal,
            };
            emit(0, m, face, false)
        }
        return;
    }
    let extra = options.extra_convex_radius;
    if a.is_concave()
        || a.validate().is_err()
        || !valid_tf(ta)
        || !valid_tf(tb)
        || !limit.is_finite()
        || limit < 0.
        || !extra.is_finite()
        || extra < 0.
    {
        return;
    }
    let origin = ta.p;
    let (ta, tb) = crate::relative_pair(ta, tb);
    let bounds = a.compute_aabb(Transform3 {
        p: local(tb, ta.p),
        q: tb.q.conjugate() * ta.q,
    });
    let pad = Vec3::splat(limit + extra);
    let bf_mode = options
        .back_face_mode
        .unwrap_or_else(|| b.default_back_face_mode());
    let mesh_ref = b.mesh();
    b.visit_faces(Aabb3::new(bounds.min - pad, bounds.max + pad), mode, |f| {
        let m = prepared_triangle_patch(
            a,
            ta,
            f,
            tb,
            limit,
            mode,
            bf_mode,
            options.active_edge_movement_direction,
            extra,
            None,
            mesh_ref,
        );
        if m.point_count > 0 {
            let n = tb.q.rotate(f.normal);
            emit(
                f.id,
                m.translated(origin),
                if n.dot(m.normal) < 0. { -n } else { n },
                n.dot(m.normal) > 0.,
            )
        }
    });
}

/// Fixed-capacity buffered contact cluster for global 4-point quad reduction (zero allocs).
#[derive(Clone, Copy)]
struct ContactCluster {
    normal: Vec3,
    min_sep: f32,
    points: [ManifoldPoint3d; 32],
    count: u8,
}
impl Default for ContactCluster {
    fn default() -> Self {
        Self {
            normal: Vec3::ZERO,
            min_sep: f32::MAX,
            points: [ManifoldPoint3d::default(); 32],
            count: 0,
        }
    }
}
impl ContactCluster {
    fn from_manifold(m: Manifold3d) -> Self {
        let mut c = Self {
            normal: m.normal,
            min_sep: m.depth(),
            points: [ManifoldPoint3d::default(); 32],
            count: 0,
        };
        for &p in m.points() {
            c.push_point(p);
        }
        c
    }
    fn push_point(&mut self, p: ManifoldPoint3d) {
        self.min_sep = min_f32(self.min_sep, p.separation);
        let c = self.count as usize;
        if c == self.points.len() {
            let kept = reduce_cluster_points(&mut self.points, c, self.normal);
            self.count = kept as u8;
        }
        self.points[self.count as usize] = p;
        self.count += 1;
    }
    fn finalize(&mut self, single_point: bool) -> Manifold3d {
        let c = self.count as usize;
        if c == 0 {
            return Manifold3d::default();
        }
        let mut m = Manifold3d::with_normal(self.normal);
        if single_point {
            let mut best = 0usize;
            for i in 1..c {
                let a = self.points[i];
                let b = self.points[best];
                if a.separation < b.separation
                    || (a.separation == b.separation && a.feature_id.0 < b.feature_id.0)
                {
                    best = i;
                }
            }
            m.point_count = 1;
            m.points[0] = self.points[best];
            return m;
        }
        let kept = reduce_cluster_points(&mut self.points, c, self.normal);
        m.point_count = kept as u8;
        m.points[..kept].copy_from_slice(&self.points[..kept]);
        m
    }
}

#[allow(clippy::too_many_arguments)]
fn visit_clustered_with_options(
    a: &Shape3d,
    ta: Transform3,
    mesh: &impl Surface,
    tb: Transform3,
    limit: f32,
    mode: SimdMode,
    options: ShapeQueryOptions3d,
    cache: Option<&mut MeshCandidateCache3d>,
    mut visit: impl FnMut(Manifold3d),
) {
    let extra = options.extra_convex_radius;
    if !valid_tf(ta)
        || !valid_tf(tb)
        || !limit.is_finite()
        || limit < 0.0
        || !extra.is_finite()
        || extra < 0.0
        || a.validate().is_err()
    {
        return;
    }
    if a.is_concave() {
        return;
    }
    let origin = ta.p;
    let (ta, tb) = crate::relative_pair(ta, tb);
    let relative = Transform3 {
        p: local(tb, ta.p),
        q: tb.q.conjugate() * ta.q,
    };
    let bounds = a.compute_aabb(relative);
    let pad = Vec3::splat(limit + extra);
    let mut clusters = [ContactCluster::default(); 8];
    let mut len = 0usize;
    let query = Aabb3::new(bounds.min - pad, bounds.max + pad);
    let triangles = mesh.mesh();
    let bf_mode = options
        .back_face_mode
        .unwrap_or_else(|| mesh.default_back_face_mode());
    let one_sided = bf_mode == BackFaceMode::IgnoreBackFaces;
    // Center the mesh-local frame on A to retain small contact offsets.
    // The original vertex coordinates remain the B anchors used by welding.
    let (at, bt) = if triangles.is_some() {
        (
            Transform3 {
                p: Vec3::ZERO,
                q: relative.q,
            },
            Transform3 {
                p: -relative.p,
                ..Transform3::IDENTITY
            },
        )
    } else {
        (ta, tb)
    };
    let local_move = options.active_edge_movement_direction.map(|v| {
        if triangles.is_some() {
            tb.q.inv_rotate(v)
        } else {
            v
        }
    });
    let prepared = match (a, triangles) {
        (Shape3d::Box(b), Some(_)) if extra == 0.0 => Some(MeshBox::new(*b, at)),
        _ => None,
    };
    let mut collect = |face: crate::trimesh::SurfaceTriangle| {
        let id = face.id;
        let mut m = prepared_triangle_patch(
            a,
            at,
            face,
            bt,
            limit,
            mode,
            bf_mode,
            local_move,
            extra,
            prepared.as_ref(),
            triangles,
        );
        if m.point_count == 0 {
            return;
        }
        for p in m.points_mut() {
            p.feature_id.0 ^= id.wrapping_mul(0x9e37_79b9) & 0x7fff_ffff
        }
        if let Some(old) = clusters[..len]
            .iter_mut()
            .find(|c| c.normal.dot(m.normal) > 0.996)
        {
            for &point in m.points() {
                old.push_point(point);
            }
        } else if len < 8 {
            clusters[len] = ContactCluster::from_manifold(m);
            len += 1;
        } else {
            let sector = octant(m.normal);
            let mut counts = [0; 8];
            for c in &clusters {
                counts[octant(c.normal) as usize] += 1;
            }
            let mut replace = None;
            let mut shallow = f32::NEG_INFINITY;
            for (j, c) in clusters.iter().enumerate() {
                let o = octant(c.normal);
                if (o == sector || counts[o as usize] > 1) && c.min_sep > shallow {
                    shallow = c.min_sep;
                    replace = Some(j);
                }
            }
            if let Some(j) = replace
                && (counts[sector as usize] == 0 || m.depth() < shallow)
            {
                clusters[j] = ContactCluster::from_manifold(m);
            }
        }
    };
    if let (Some(mesh), Some(b)) = (triangles, &prepared) {
        // Buffer a small neighborhood for welding. Overflow streams the
        // entire original sequence through SAT, including the saved prefix.
        let mut faces = [SurfaceTriangle::default(); 12];
        let mut count = 0;
        mesh.visit_packets(query, mode, true, cache, |face| {
            if count < faces.len() {
                faces[count] = face;
            } else {
                if count == faces.len() {
                    for &f in &faces {
                        collect(f);
                    }
                }
                collect(face);
            }
            count += 1;
        });
        if let Some(group) = faces.get(..count) {
            if let Some(patch) = b.welded_face(group, query, at, bt, limit, one_sided) {
                clusters[0] = ContactCluster::from_manifold(patch);
                len = 1;
            } else {
                for &f in group {
                    collect(f);
                }
            }
        }
    } else if let Some(t) = triangles {
        t.visit_packets(query, mode, false, cache, &mut collect);
    } else {
        mesh.visit_faces(query, mode, collect);
    }
    let single_point = matches!(a, Shape3d::Sphere(_));
    for cluster in &mut clusters[..len] {
        let mut m = cluster.finalize(single_point);
        if m.point_count == 0 {
            continue;
        }
        if triangles.is_some() && tb.q != Transform3::IDENTITY.q {
            m.normal = tb.q.rotate(m.normal).flush_subnormal();
            for point in m.points_mut() {
                point.point = tb.q.rotate(point.point);
            }
        }
        visit(m.translated(origin))
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    use crate::{Capsule3d, Sphere3d};
    use alloc::{sync::Arc, vec};
    use baryx_foundation::math::Quat;
    const I: Transform3 = Transform3 {
        p: Vec3::ZERO,
        q: Quat::IDENTITY,
    };
    const AUTO: SimdMode = SimdMode::Auto;
    fn at(p: Vec3) -> Transform3 {
        Transform3 { p, ..I }
    }
    fn cube() -> Shape3d {
        Shape3d::Box(Box3d::try_new(Vec3::splat(1.0)).unwrap())
    }
    fn hull(h: Vec3) -> Shape3d {
        Shape3d::ConvexHull(Arc::new(ConvexHull3d::from_box(h).unwrap()))
    }
    fn assert_patch(m: Manifold3d, n: Vec3, gap: f32, count: u8) {
        assert_eq!(m.point_count, count, "{m:?}");
        assert!((m.normal - n).length() < 1.0e-4, "{m:?}");
        for (i, p) in m.points().iter().enumerate() {
            assert!(abs_f32(p.separation - gap) < 1.0e-5, "{m:?}");
            assert!(
                m.points()[..i].iter().all(|q| q.feature_id != p.feature_id),
                "{m:?}"
            )
        }
    }
    #[test]
    fn cylinder_oblique_projection_and_tilted_support() {
        let shape = cube();
        let poly = Poly::new(&shape, I, AUTO).unwrap();
        let cyl = Cylinder3d::try_new(0.5, 0.5).unwrap();
        let n = Vec3::new(0.05, 1., 0.02).normalize_or_zero();
        for angle in [0., core::f32::consts::FRAC_PI_2] {
            let tb = Transform3 {
                p: Vec3::Y * 1.49,
                q: Quat::from_axis_angle(Vec3::Z, angle),
            };
            let m = enrich_poly_cylinder_face(
                poly,
                3,
                Vec3::Y,
                Manifold3d::with_normal(n),
                cyl,
                tb,
                0.1,
            );
            assert!(m.point_count >= 2, "{m:?}");
            for p in m.points() {
                let q = world(tb, p.local_anchor_b);
                assert!((p.local_anchor_a.y - 1.).abs() < 1e-5);
                assert!((p.separation - (q.y - 1.) / n.y).abs() < 1e-5);
            }
        }
        let axis = Vec3::new(0.38, 0., 0.92).normalize_or_zero();
        let tb = Transform3 {
            p: Vec3::Y * 1.54,
            q: Quat::from_axis_angle(axis, 0.1),
        };
        let m = enrich_poly_cylinder_face(
            poly,
            3,
            Vec3::Y,
            Manifold3d::with_normal(Vec3::Y),
            cyl,
            tb,
            0.1,
        );
        let a = tb.q.rotate(Vec3::Y);
        let lowest = tb.p.y - 0.5 * a.y - 0.5 * Vec3::new(a.x, 0., a.z).length() - 1.;
        assert!(
            m.points()
                .iter()
                .any(|p| (p.separation - lowest).abs() < 1e-5),
            "{m:?} {lowest}"
        );
    }
    #[test]
    fn cylinder_pair_projects_to_true_cap_and_protects_witness() {
        let ca = Cylinder3d::try_new(0.5, 1.).unwrap();
        let cb = Cylinder3d::try_new(0.5, 0.5).unwrap();
        let tb = at(Vec3::Y * 0.99);
        let n = Vec3::new(0.06, 1., 0.).normalize_or_zero();
        let mut base = Manifold3d::with_normal(n);
        let q = tb.p - Vec3::Y * 0.5;
        base.add(I, tb, q + n * 0.03, q, FeatureId3d(99), 0.1);
        let m = enrich_cylinder_pair(ca, I, cb, tb, base, 0.1);
        assert_eq!(m.point_count, 4);
        assert!(m.points().contains(&base.points[0]));
        for p in m
            .points()
            .iter()
            .filter(|p| p.feature_id != FeatureId3d(99))
        {
            assert!((p.local_anchor_a.y - 0.5).abs() < 1e-5);
            assert!((p.separation + 0.01 / n.y).abs() < 1e-5);
        }
    }
    #[test]
    fn cylinder_rim_ids_follow_sources_when_deepest_changes() {
        let shape = cube();
        let poly = Poly::new(&shape, I, AUTO).unwrap();
        let cyl = Cylinder3d::try_new(0.5, 0.5).unwrap();
        let tb = at(Vec3::Y * 1.5);
        let patch = |sign: f32| {
            let face = Vec3::new(sign * 0.02, 1., 0.).normalize_or_zero();
            enrich_poly_cylinder_face(
                poly,
                3,
                face,
                Manifold3d::with_normal(Vec3::Y),
                cyl,
                tb,
                0.1,
            )
        };
        let (a, b) = (patch(1.), patch(-1.));
        assert_eq!((a.point_count, b.point_count), (4, 4));
        for p in a.points() {
            let q = b
                .points()
                .iter()
                .find(|q| q.feature_id == p.feature_id)
                .unwrap();
            assert_eq!(p.local_anchor_b, q.local_anchor_b);
        }
    }
    #[test]
    fn cylinder_exterior_edge_keeps_witness_normal_next_to_seam() {
        let face = crate::trimesh::SurfaceTriangle {
            vertices: [-Vec3::Z, -Vec3::X, Vec3::Z],
            normal: Vec3::Y,
            angles: [-1, -1, 0],
            id: 0,
            tri_idx: 0,
        };
        let shape = Shape3d::Cylinder(Cylinder3d::try_new(0.5, 0.5).unwrap());
        let ta = Transform3 {
            p: Vec3::new(-0.3, 0.51, 0.),
            q: Quat::from_axis_angle(Vec3::Z, -0.08),
        };
        let raw =
            collide_convex_gjk_epa(&convex(&shape, AUTO).unwrap(), ta, &face.vertices, I, 0.1);
        assert!(raw.point_count > 0 && raw.normal.x.abs() > 0.01, "{raw:?}");
        assert!(raw.points().iter().all(|p| {
            face.classify_contact_normal(p.local_anchor_b, -raw.normal, false)
                == crate::trimesh::EdgeFilterResult::Keep
        }));
        let m = triangle_patch_with_options(
            &shape,
            ta,
            face,
            I,
            0.1,
            AUTO,
            BackFaceMode::CollideWithBackFaces,
            None,
            0.0,
        );
        assert_eq!(m.normal, raw.normal);
        assert!(
            m.points().iter().any(|p| {
                face.classify_contact_normal(p.local_anchor_b, -m.normal, false)
                    != crate::trimesh::EdgeFilterResult::Keep
            }),
            "{m:?}"
        );
    }
    #[test]
    fn face_clipping_rotated_stacks_and_warm_start() {
        for angle in [0.0, 0.2, core::f32::consts::FRAC_PI_4] {
            let tb = Transform3 {
                p: Vec3::Y * 1.875,
                q: Quat::from_axis_angle(Vec3::Y, angle),
            };
            let mut m = collide_shapes_3d(&cube(), I, &cube(), tb, 0.0, AUTO);
            assert_patch(m, Vec3::Y, -0.125, 4);
            assert!(area(&m.points, m.normal) > 4.0, "{angle} {m:?}");
            for (i, p) in m.points_mut().iter_mut().enumerate() {
                p.normal_impulse = i as f32 + 1.0;
                assert!(abs_f32(p.local_anchor_a.y - 1.0) < 1.0e-5);
                assert!(abs_f32(p.local_anchor_b.y + 1.0) < 1.0e-5)
            }
            m.friction_impulse = Vec3::X;
            m.rolling_impulse = Vec3::Z;
            m.twist_impulse = 3.0;
            let mut next = m;
            next.points.reverse();
            for p in next.points_mut() {
                p.normal_impulse = 0.0
            }
            next.match_warm_start(&m);
            assert_eq!(next.points[0].normal_impulse, 4.0);
            assert_eq!(next.flip().friction_impulse, -Vec3::X);
            assert_eq!(next.flip().twist_impulse, -3.0);
            assert_eq!(next.flip().rolling_impulse, -Vec3::Z);
            assert_eq!(next.flip().flip(), next);
            next.point_count = 255;
            assert_eq!(next.points().len(), 4);
            assert_eq!(next.points_mut().len(), 4);
        }
    }
    #[test]
    fn skew_rods_select_the_common_perpendicular_and_edge_witnesses() {
        let h = Vec3::new(2.0, 0.15, 0.15);
        let rod = Shape3d::Box(Box3d::try_new(h).unwrap());
        let poly = hull(h);
        let rot = Quat::from_axis_angle(Vec3::new(1.0, 2.0, 3.0).normalize_or_zero(), 1.1);
        let n = Vec3::X.cross(rot.rotate(Vec3::X)).normalize_or_zero();
        let gap = n.abs().dot(h) + rot.inv_rotate(n).abs().dot(h);
        for a in [&rod, &poly] {
            for b in [&rod, &poly] {
                let mut tb = Transform3 {
                    p: n * (gap - 0.02),
                    q: rot,
                };
                let m = collide_shapes_3d(a, I, b, tb, 0.0, AUTO);
                assert_patch(m, n, -0.02, 1);
                let pt = m.points[0];
                assert!(
                    (world(tb, pt.local_anchor_b) - pt.local_anchor_a + n * 0.02).length() < 1.0e-5
                );
                tb.p = n * (gap + 0.02);
                assert_eq!(collide_shapes_3d(a, I, b, tb, 0.0, AUTO).point_count, 0)
            }
        }
    }
    #[test]
    fn hull_sat_is_bit_exact_across_widths() {
        let h = hull(Vec3::splat(1.0));
        let bits = |v: Vec3| [v.x.to_bits(), v.y.to_bits(), v.z.to_bits()];
        for i in 0..40 {
            let tb = Transform3 {
                p: Vec3::new(0.3, 1.92, -0.13),
                q: Quat::from_axis_angle(
                    Vec3::new(0.1, 1.0, 0.2).normalize_or_zero(),
                    i as f32 * 0.15,
                ),
            };
            let scalar = collide_shapes_3d(&h, I, &h, tb, 0.01, SimdMode::Scalar4);
            assert!(scalar.point_count > 0);
            for mode in [SimdMode::Wide4, AUTO] {
                let m = collide_shapes_3d(&h, I, &h, tb, 0.01, mode);
                assert_eq!(scalar, m);
                assert_eq!(bits(scalar.normal), bits(m.normal));
                for (p, q) in m.points().iter().zip(scalar.points()) {
                    assert_eq!(bits(p.point), bits(q.point));
                    assert_eq!(bits(p.local_anchor_a), bits(q.local_anchor_a));
                    assert_eq!(bits(p.local_anchor_b), bits(q.local_anchor_b));
                    assert_eq!(p.separation.to_bits(), q.separation.to_bits())
                }
            }
        }
    }
    #[test]
    fn parallel_capsules_skew_crossings_and_polyhedron_features() {
        let cap = Shape3d::Capsule(Capsule3d::try_vertical(1.0, 0.5).unwrap());
        let side = at(Vec3::new(0.875, 0.25, 0.0));
        assert_patch(
            collide_shapes_3d(&cap, I, &cap, side, 0.0, AUTO),
            Vec3::X,
            -0.125,
            2,
        );
        let skew = Shape3d::Capsule(Capsule3d::try_from_segment(-Vec3::X, Vec3::X, 0.5).unwrap());
        assert_patch(
            collide_shapes_3d(&cap, I, &skew, at(Vec3::Z * 0.75), 0.0, AUTO),
            Vec3::Z,
            -0.25,
            1,
        );
        let sphere = Shape3d::Sphere(Sphere3d::try_new(0.5).unwrap());
        for (is_cap, s) in [(false, &sphere), (true, &cap)] {
            assert_patch(
                collide_shapes_3d(&sphere, I, s, side, 0.1, AUTO),
                if is_cap {
                    Vec3::X
                } else {
                    side.p.normalize_or_zero()
                },
                if is_cap {
                    -0.125
                } else {
                    side.p.length() - 1.0
                },
                1,
            )
        }
        for p in [cube(), hull(Vec3::splat(1.0))] {
            assert_patch(
                collide_shapes_3d(&p, I, &cap, at(Vec3::X * 1.375), 0.0, AUTO),
                Vec3::X,
                -0.125,
                2,
            );
            let n = Vec3::new(1.0, 1.0, 1.0).normalize_or_zero();
            assert_patch(
                collide_shapes_3d(&p, I, &sphere, at(Vec3::splat(1.0) + n * 0.375), 0.0, AUTO),
                n,
                -0.125,
                1,
            );
            let n = (Vec3::Y + Vec3::Z).normalize_or_zero();
            let c = Shape3d::Capsule(
                Capsule3d::try_from_segment(
                    Vec3::new(-1.0, 0.4, -0.4),
                    Vec3::new(1.0, -0.4, 0.4),
                    0.5,
                )
                .unwrap(),
            );
            assert_patch(
                collide_shapes_3d(&p, I, &c, at(Vec3::Y + Vec3::Z + n * 0.375), 0.0, AUTO),
                n,
                -0.125,
                1,
            )
        }
    }
    #[test]
    fn rounded_hull_corners_and_contained_ball() {
        let core = ConvexHull3d::from_box(Vec3::splat(1.0)).unwrap();
        let rounded = Shape3d::ConvexHull(Arc::new(
            ConvexHull3d::try_from_points(core.vertices(), 0.25).unwrap(),
        ));
        let n = Vec3::splat(1.0).normalize_or_zero();
        for gap in [0.375, 0.625] {
            let t = at(Vec3::splat(2.0) + n * gap);
            let m = collide_shapes_3d(&rounded, I, &rounded, t, 0.0, AUTO);
            if gap < 0.5 {
                assert_patch(m, n, gap - 0.5, 1)
            } else {
                assert_eq!(m.point_count, 0)
            }
        }
        let sphere = Shape3d::Sphere(Sphere3d::try_new(0.25).unwrap());
        assert_patch(
            collide_shapes_3d(&cube(), I, &sphere, at(Vec3::Z * 0.75), 0.0, AUTO),
            Vec3::Z,
            -0.5,
            1,
        );
    }
    #[test]
    fn sliding_over_a_diagonal_has_no_horizontal_impulse() {
        let v = vec![
            Vec3::new(-5.0, 0.0, -5.0),
            Vec3::new(-5.0, 0.0, 5.0),
            Vec3::new(5.0, 0.0, 5.0),
            Vec3::new(5.0, 0.0, -5.0),
        ];
        let mesh = Arc::new(TriMesh3d::try_new(v, vec![[0, 1, 2], [0, 2, 3]]).unwrap());
        assert!(!mesh.is_edge_active(0, 2));
        assert!(!mesh.is_edge_active(1, 0));
        assert!(mesh.is_edge_active(1, 1));
        let floor = Shape3d::TriMesh(mesh.clone());
        let mut out = Vec::with_capacity(8);
        let ptr = out.as_ptr();
        for s in [
            Shape3d::Sphere(Sphere3d::try_new(1.0).unwrap()),
            cube(),
            hull(Vec3::splat(1.0)),
            Shape3d::Capsule(Capsule3d::try_from_segment(-Vec3::X, Vec3::X, 1.0).unwrap()),
        ] {
            for i in -25..=25 {
                let t = at(Vec3::new(i as f32 * 0.05, 0.95, 0.0));
                collide_shape_trimesh_3d(&s, t, &mesh, I, 0.01, AUTO, &mut out);
                assert_eq!(out.len(), 1, "{i} {s:?} {out:?}");
                assert_eq!(out[0].normal, -Vec3::Y);
                assert!(abs_f32(out[0].depth() + 0.05) < 1.0e-5);
                assert_eq!(out.as_ptr(), ptr);
                if matches!(s, Shape3d::Sphere(_)) {
                    assert_eq!(out[0].point_count, 1);
                    assert_eq!(out[0].points[0].local_anchor_a, -Vec3::Y)
                }
                let m = collide_shapes_3d(&floor, I, &s, t, 0.01, AUTO);
                assert_eq!(m.normal, Vec3::Y);
                assert_eq!(m, out[0].flip());
                if matches!(s, Shape3d::Box(_) | Shape3d::ConvexHull(_)) {
                    assert_eq!(m.point_count, 4);
                    assert!(area(&m.points, m.normal) > 7.99, "{i} {m:?}")
                }
            }
        }
        // Active outer corner shared with an inactive diagonal must keep its outward side normal.
        let corner_sphere = Shape3d::Sphere(Sphere3d::try_new(0.5).unwrap());
        let side_hit = collide_shapes_3d(
            &floor,
            I,
            &corner_sphere,
            at(Vec3::new(-5.3, 0.0, -5.0)),
            0.0,
            AUTO,
        );
        assert_eq!(side_hit.point_count, 1);
        assert!(side_hit.normal.x < -0.99, "{side_hit:?}");
    }
}
#[cfg(test)]
mod oracle_tests {
    use super::*;
    use alloc::sync::Arc;
    use baryx_foundation::math::{Quat, sin_cos};
    // Reference path constructs every edge before comparing projections.
    fn reference_edges(a: Poly<'_>, b: Poly<'_>, mut threshold: f32) -> Option<EdgeAxis> {
        let mut best = None;
        let edge = |p: Poly<'_>, i: usize, n: Vec3| {
            let v = p.tf.q.inv_rotate(n);
            let c = [v.x, v.y, v.z];
            p.edge(4 * i + usize::from(c[(i + 1) % 3] > 0.) + 2 * usize::from(c[(i + 2) % 3] > 0.))
        };
        for (i, x) in AXES.into_iter().enumerate() {
            for (j, y) in AXES.into_iter().enumerate() {
                let u = a.tf.q.rotate(x);
                let v = b.tf.q.rotate(y);
                let cross = u.cross(v);
                let mut n = if cross.length_squared() < 1.0e-3 {
                    wide(u).cross(wide(v)).unit()
                } else {
                    cross.normalize_or_zero()
                };
                if n == Vec3::ZERO {
                    continue;
                }
                if (b.tf.p - a.tf.p).dot(n) < 0. {
                    n = -n;
                }
                let ea = edge(a, i, n)?;
                let eb = edge(b, j, -n)?;
                let gap = (eb.line[0] - ea.line[0]).dot(n);
                if gap > threshold {
                    threshold = gap;
                    best = Some(EdgeAxis {
                        gap,
                        n,
                        a: ea,
                        b: eb,
                    });
                }
            }
        }
        best
    }
    #[test]
    fn box_fast_path_preserves_sat_witness_bits() {
        let bits = |v: Vec3| [v.x.to_bits(), v.y.to_bits(), v.z.to_bits()];
        for i in 0..2048 {
            let f = i as f32;
            let (s, c) = sin_cos(f * 0.41);
            let h = if i % 7 == 0 {
                Vec3::new(256., 0.5, 256.)
            } else {
                Vec3::splat(0.5)
            };
            let angle = if i % 3 == 0 { f * 1e-8 } else { f * 0.337 };
            let a = Poly {
                core: Core::Box(Box3d { half_extents: h }),
                mode: SimdMode::Auto,
                extra_margin: 0.0,
                tf: Transform3 {
                    p: Vec3::ZERO,
                    q: Quat::from_axis_angle(Vec3::Z, angle),
                },
            };
            let b = Poly {
                core: Core::Box(Box3d {
                    half_extents: Vec3::splat(0.5),
                }),
                tf: Transform3 {
                    p: Vec3::new(s, 0.999 + c * 0.1, c),
                    q: Quat::from_axis_angle(Vec3::X, angle),
                },
                ..a
            };
            let x = polys(a, b, 0.02);
            let y = poly_sat::<256>(a, b, 0.02, reference_edges);
            assert_eq!(x, y);
            assert_eq!(bits(x.normal), bits(y.normal));
            for (p, q) in x.points().iter().zip(y.points()) {
                assert_eq!(bits(p.local_anchor_a), bits(q.local_anchor_a));
                assert_eq!(bits(p.local_anchor_b), bits(q.local_anchor_b));
                assert_eq!(bits(p.point), bits(q.point));
                assert_eq!(p.separation.to_bits(), q.separation.to_bits());
            }
        }
    }
    #[test]
    fn local_box_clipping_preserves_witnesses_and_width_parity() {
        let a = Shape3d::Box(Box3d::try_new(Vec3::splat(1.)).unwrap());
        let b = Shape3d::Box(Box3d::try_new(Vec3::new(0.8, 0.5, 1.1)).unwrap());
        for i in 0..512 {
            let f = i as f32;
            let (s, c) = sin_cos(f * 0.73);
            let ta = Transform3 {
                p: Vec3::new(-2., 3., 7.),
                q: Quat::from_axis_angle(Vec3::X, f * 0.13),
            };
            let tb = Transform3 {
                p: ta.p + ta.q.rotate(Vec3::new(c, 1.5 + 0.12 * s, s)),
                q: ta.q
                    * Quat::from_axis_angle(Vec3::Z, if i % 3 == 0 { 1e-6 * f } else { f * 0.21 }),
            };
            let oracle = collide_shapes_3d(&a, ta, &b, tb, 0.02, SimdMode::Scalar4);
            for mode in [SimdMode::Wide4, SimdMode::Auto] {
                let result = collide_shapes_3d(&a, ta, &b, tb, 0.02, mode);
                assert_eq!(result, oracle);
                for (k, p) in result.points().iter().enumerate() {
                    let delta = world(tb, p.local_anchor_b) - world(ta, p.local_anchor_a);
                    assert!(abs_f32(delta.dot(result.normal) - p.separation) < 1e-5);
                    assert!(p.separation <= 0.02);
                    assert!(
                        result.points()[..k]
                            .iter()
                            .all(|q| q.feature_id != p.feature_id)
                    );
                }
            }
        }
    }
    #[test]
    fn box_and_hull_dispatch_agree_with_full_projection_sat() {
        let h = Vec3::new(1.25, 0.4, 0.7);
        let box_shape = Shape3d::Box(Box3d::try_new(h).unwrap());
        let hull = Shape3d::ConvexHull(Arc::new(ConvexHull3d::from_box(h).unwrap()));
        let ta = Transform3::default();
        for i in 1..=300 {
            let f = i as f32;
            let (s, c) = sin_cos(f * 1.715);
            let (u, v) = sin_cos(f * 0.41);
            let tb = Transform3 {
                p: Vec3::new(s, u, c) * (1.3 + 0.65 * v),
                q: Quat::from_axis_angle(Vec3::new(c, v, s).normalize_or_zero(), f * 0.337),
            };
            let axes = AXES.map(|a| tb.q.rotate(a));
            let mut sep = f32::NEG_INFINITY;
            for axis in AXES
                .into_iter()
                .chain(axes)
                .chain(AXES.into_iter().flat_map(|a| axes.map(move |b| a.cross(b))))
            {
                if axis.length_squared() < 1.0e-12 {
                    continue;
                }
                let n = axis.normalize_or_zero();
                let gap = abs_f32(n.dot(tb.p)) - h.dot(n.abs()) - h.dot(tb.q.inv_rotate(n).abs());
                sep = max_f32(sep, gap);
            }
            for (a, b) in [
                (&box_shape, &box_shape),
                (&box_shape, &hull),
                (&hull, &hull),
            ] {
                let m = collide_shapes_3d(a, ta, b, tb, 0.0, SimdMode::Auto);
                assert_eq!(m.point_count > 0, sep <= 0.0, "{i} {sep} {m:?}");
                if sep < 0.0 {
                    assert!(abs_f32(m.depth() - sep) < 2.0e-4, "{i} {sep} {m:?}");
                    assert!(m.normal.dot(tb.p) > 0.0)
                }
            }
        }
    }
}
