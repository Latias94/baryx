//! Analytic primitive contacts, polyhedral SAT, clipping and active-edge mesh traversal.
use crate::trimesh::{MeshCandidateCache3d, SurfaceTriangle};
use crate::{
    Box3d, ConvexHull3d, ConvexSupport3d, Cylinder3d, HullDispatchTier, Shape3d, TriMesh3d,
    gjk::{collide_convex_gjk_epa, convex},
    hull::{BOX_FACES, box_vertex},
    local, perpendicular,
    precision::{Vector64, wide},
    unit_or, valid_tf, world,
};
use alloc::vec::Vec;
use baryx_foundation::{
    math::{Aabb3, DVec3, Transform3, Vec3, abs_f32, clamp_f64, max_f32, min_f32},
    simd::{Simd, SimdDispatch, SimdLevel, SimdMode, dispatch_simd},
};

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
            p.feature_id.0 ^= 1 << 31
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
            if (p.point - old.point).length_squared() < 1.0e-12 {
                if p.separation < old.separation {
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
        // For each possible omission score the largest projected diagonal cross product.
        // The deepest sample is mandatory even when it lies inside the other four.
        let deepest = self
            .points
            .iter()
            .fold(f32::MAX, |d, q| min_f32(d, q.separation));
        let mut score = if p.separation >= deepest {
            area(&self.points, self.normal)
        } else {
            -1.0
        };
        let mut choice = None;
        for i in 0..4 {
            if self.points[i].separation == deepest
                && p.separation > deepest
                && self
                    .points
                    .iter()
                    .filter(|v| v.separation == deepest)
                    .count()
                    == 1
            {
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
        let (line, r) = match s {
            Shape3d::Sphere(x) => ([x.center; 2], x.radius),
            Shape3d::Capsule(x) => ([x.a, x.b], x.radius),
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
    Triangle([Vec3; 3], Vec3),
}
#[derive(Clone, Copy)]
struct Poly<'a> {
    core: Core<'a>,
    tf: Transform3,
    mode: SimdMode,
}
const AXES: [Vec3; 3] = [Vec3::X, Vec3::Y, Vec3::Z];
#[derive(Clone, Copy, Default)]
struct Edge {
    line: [Vec3; 2],
    normals: [Vec3; 2],
    id: usize,
}
impl<'a> Poly<'a> {
    fn new(s: &'a Shape3d, tf: Transform3, mode: SimdMode) -> Option<Self> {
        let core = match s {
            Shape3d::Box(b) => Core::Box(*b),
            Shape3d::ConvexHull(h) if h.tier() == HullDispatchTier::FastSimdSat => Core::Hull(h),
            _ => return None,
        };
        Some(Self { core, tf, mode })
    }
    fn margin(self) -> f32 {
        if let Core::Hull(h) = self.core {
            h.radius()
        } else {
            0.0
        }
    }
    fn ball(self) -> (Vec3, f32) {
        match self.core {
            Core::Box(b) => {
                let h = b.half_extents;
                (self.tf.p, min_f32(h.x, min_f32(h.y, h.z)))
            }
            Core::Hull(h) => (world(self.tf, h.centroid()), h.inscribed_radius()),
            Core::Triangle(v, _) => (world(self.tf, v[0]), 0.0),
        }
    }
    fn support(self, n: Vec3) -> Vec3 {
        let d = self.tf.q.inv_rotate(n);
        world(
            self.tf,
            match self.core {
                Core::Box(b) => b.support(d),
                Core::Hull(h) => h.support_vertex_simd(d, self.mode).1,
                Core::Triangle(v, _) => v.support(d),
            },
        )
    }
    fn face_count(self) -> usize {
        match self.core {
            Core::Box(_) => 6,
            Core::Hull(h) => h.faces().len(),
            Core::Triangle(..) => 2,
        }
    }
    fn normal(self, i: usize) -> Vec3 {
        self.tf.q.rotate(match self.core {
            Core::Box(_) => AXES[i / 2] * if i.is_multiple_of(2) { -1.0 } else { 1.0 },
            Core::Hull(h) => h.planes()[i].normal,
            Core::Triangle(_, n) => {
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
                Core::Triangle(v, _) => v[if i == 0 { j } else { 2 - j }],
            },
        )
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
            Core::Triangle(v, _) => {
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
        if (center - p).dot(n) - r < best.gap - 1.0e-6 {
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
    key: u8,
    side: u8,
}
fn clip_faces<const N: usize>(a: Poly<'_>, b: Poly<'_>, face: FaceAxis, limit: f32) -> Manifold3d {
    let FaceAxis { index, n, .. } = face;
    let mut incident = 0;
    for j in 1..b.face_count() {
        if b.normal(j).dot(n) < b.normal(incident).dot(n) {
            incident = j
        }
    }
    // Convex polygon intersection has at most the sum of the two vertex counts.
    let mut buffers = [[Clip::default(); N]; 2];
    let mut count = b.sides(incident);
    for (j, c) in buffers[0][..count].iter_mut().enumerate() {
        *c = Clip {
            p: b.vertex(incident, j),
            key: j as u8,
            side: 255,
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
        let mut prev = buffers[src][count - 1];
        let mut x = side.dot(prev.p - p);
        let mut len = 0;
        for j in 0..count {
            let cur = buffers[src][j];
            let y = side.dot(cur.p - p);
            let crossing = x < 0.0 && y > 0.0 || x > 0.0 && y < 0.0;
            // The exact intersection fits seven vertices. Keep the larger
            // scratch fallback for a numerically degenerate clipped polygon.
            if N == 8 && len + usize::from(crossing) + usize::from(y <= 0.) > N {
                return clip_faces::<64>(a, b, face, limit);
            }
            if crossing && len < N {
                buffers[1 - src][len] = Clip {
                    p: prev.p + (cur.p - prev.p) * (x / (x - y)),
                    key: cur.key,
                    side: i as u8,
                };
                len += 1
            }
            if y <= 0.0 && len < N {
                buffers[1 - src][len] = cur;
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
        let mut id = FeatureId3d::new(1, c.side, c.key, false);
        id.0 |= (index as u32) << 24;
        id.0 |= (incident as u32) << 17;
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
            if cross.length_squared() < 1.0e-12 {
                continue;
            }
            let mut n = cross.normalize_or_zero();
            if (b.tf.p - a.tf.p).dot(n) < 0. {
                n = -n;
            }
            let (p, ea) = box_witness(a.tf, x.half_extents, i, n);
            let (q, eb) = box_witness(b.tf, y.half_extents, j, -n);
            let gap = (q - p).dot(n);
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
                    if cross.length_squared() <= 1.0e-12 * u.length_squared() * v.length_squared() {
                        continue;
                    }
                    let mut n = cross.normalize_or_zero();
                    if !on_arc(ea, n) {
                        n = -n
                    }
                    if on_arc(ea, n) && on_arc(eb, -n) {
                        let gap = (eb.line[0] - ea.line[0]).dot(n);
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
    let mut edge = None;
    let mut highest = min_f32(best + 1e-5, limit);
    for i in 0..3 {
        let u = (i + 1) % 3;
        let v = (i + 2) % 3;
        for j in 0..3 {
            let s = (j + 1) % 3;
            let l = (j + 2) % 3;
            let len2 = r[j][u] * r[j][u] + r[j][v] * r[j][v];
            if len2 < 1e-12 {
                continue;
            }
            let len = baryx_foundation::math::sqrt_f32(len2);
            let dist = abs_f32(t[v] * r[j][u] - t[u] * r[j][v]);
            let radius = |m: &[[f32; 3]; 3]| {
                ha[u] * m[j][v] + ha[v] * m[j][u] + hb[s] * m[l][i] + hb[l] * m[s][i]
            };
            // Near parallel edges amplify basis roundoff. Reproject those
            // candidate axes in world space before rejecting or ranking.
            let gap = if len2 < 1e-5 {
                let n =
                    ta.q.rotate(AXES[i])
                        .cross(tb.q.rotate(AXES[j]))
                        .normalize_or_zero();
                if n == Vec3::ZERO {
                    continue;
                }
                abs_f32(delta.dot(n))
                    - a.half_extents.dot(ta.q.inv_rotate(n).abs())
                    - b.half_extents.dot(tb.q.inv_rotate(n).abs())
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
    let pa = Poly {
        core: Core::Box(a),
        tf: ta,
        mode: SimdMode::Scalar4,
    };
    let pb = Poly {
        core: Core::Box(b),
        tf: tb,
        mode: SimdMode::Scalar4,
    };
    if let Some((i, j)) = edge {
        let mut n =
            ta.q.rotate(AXES[i])
                .cross(tb.q.rotate(AXES[j]))
                .normalize_or_zero();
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
    let gap = max_f32(fa.gap, fb.gap);
    if let Some(edge) = edge_axis(a, b, min_f32(gap + 1.0e-5, max_gap)) {
        if edge.gap > max_gap {
            return Manifold3d::default();
        }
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
    let patch = if fb.gap > fa.gap + 1.0e-6 {
        clip_faces::<N>(b, a, fb, limit).flip()
    } else {
        clip_faces::<N>(a, b, fa, limit)
    };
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
    let mut lo = 0.0;
    let mut hi = 1.0;
    let f = face.index;
    let count = a.sides(f);
    for i in 0..count {
        let v = a.vertex(f, i);
        let side = (a.vertex(f, (i + 1) % count) - v).cross(face.n);
        let x = side.dot(p - v);
        let y = side.dot(q - v);
        if x > 0.0 && y > 0.0 {
            return None;
        }
        if x > 0.0 {
            lo = max_f32(lo, x / (x - y))
        } else if y > 0.0 {
            hi = min_f32(hi, x / (x - y))
        }
        if lo > hi {
            return None;
        }
    }
    Some([p + (q - p) * lo, p + (q - p) * hi])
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
                let axis = (edge.line[1] - edge.line[0]).cross(u).normalize_or_zero();
                if on_arc(edge, axis) { axis } else { -axis }
            } else {
                (x + (y - x) * (s / (s - t))).normalize_or_zero()
            };
            if n == Vec3::ZERO {
                continue;
            }
            let gap = (p - edge.line[0]).dot(n);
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
            let gap = n.dot(z - v);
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
    // Include the support direction on tilted caps. For a flat cap
    // use the reference edge so spin alone never reindexes the rim.
    let tangent = face.tangent - axis * face.tangent.dot(axis);
    let u = if tilt.length_squared() > 1e-8 {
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
                FeatureId3d::new(8, face.feature, tag, false),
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
                    let dist = (face_n.dot(q - face_origin) - margin) / denom;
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
    let u = perpendicular(cap_a_n);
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
    let (a, b, ta, tb, limit, mode) = (
        shape_a.baked(),
        shape_b.baked(),
        tf_a,
        tf_b,
        speculative_distance,
        simd_mode,
    );
    if !valid_tf(ta)
        || !valid_tf(tb)
        || !limit.is_finite()
        || limit < 0.0
        || a.validate().is_err()
        || b.validate().is_err()
    {
        return Manifold3d::default();
    }
    if let Shape3d::TaperedCapsule(c) = a
        && let Some(s) = c.simple()
    {
        return collide_shapes_3d(&s, ta, b, tb, limit, mode);
    }
    if let Shape3d::TaperedCapsule(c) = b
        && let Some(s) = c.simple()
    {
        return collide_shapes_3d(a, ta, &s, tb, limit, mode);
    }
    if let Shape3d::HalfSpace(h) = b {
        return plane_patch(a, ta, *h, tb, limit, mode);
    }
    if let Shape3d::HalfSpace(h) = a {
        return plane_patch(b, tb, *h, ta, limit, mode).flip();
    }
    if b.is_concave() {
        let mut result = Manifold3d::default();
        visit_clustered(a, ta, b, tb, limit, mode, None, |m| {
            if m.depth() < result.depth() {
                result = m
            }
        });
        return result;
    }
    if a.is_concave() {
        return collide_shapes_3d(b, tb, a, ta, limit, mode).flip();
    }
    // Keep all witness arithmetic and patch reduction relative to A.
    let origin = ta.p;
    let (ta, tb) = crate::relative_pair(ta, tb);
    if let (Shape3d::Box(x), Shape3d::Box(y)) = (a, b) {
        return collide_boxes_3d(*x, ta, *y, tb, limit).translated(origin);
    }
    let m = match (
        Sweep::new(a, ta),
        Sweep::new(b, tb),
        Poly::new(a, ta, mode),
        Poly::new(b, tb, mode),
    ) {
        (Some(x), Some(y), _, _) => sweeps(x, y, limit),
        (_, Some(y), Some(x), _) => poly_sweep(x, y, limit),
        (Some(x), _, _, Some(y)) => poly_sweep(y, x, limit).flip(),
        (_, _, Some(x), Some(y)) => polys(x, y, limit),
        (_, _, Some(x), None) => {
            let base = if let (Some(sa), Some(sb)) = (convex(a, mode), convex(b, mode)) {
                collide_convex_gjk_epa(&sa, ta, &sb, tb, limit)
            } else {
                Manifold3d::default()
            };
            if let Shape3d::Cylinder(cyl) = b {
                enrich_poly_cylinder(x, *cyl, tb, base, limit)
            } else {
                base
            }
        }
        (_, _, None, Some(y)) => {
            let base = if let (Some(sa), Some(sb)) = (convex(a, mode), convex(b, mode)) {
                collide_convex_gjk_epa(&sa, ta, &sb, tb, limit)
            } else {
                Manifold3d::default()
            };
            if let Shape3d::Cylinder(cyl) = a {
                enrich_poly_cylinder(y, *cyl, ta, base.flip(), limit).flip()
            } else {
                base
            }
        }
        _ => {
            if let (Some(x), Some(y)) = (convex(a, mode), convex(b, mode)) {
                let base = collide_convex_gjk_epa(&x, ta, &y, tb, limit);
                if let (Shape3d::Cylinder(ca), Shape3d::Cylinder(cb)) = (a, b) {
                    enrich_cylinder_pair(*ca, ta, *cb, tb, base, limit)
                } else {
                    base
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
    visit_clustered(
        shape_a.baked(),
        tf_a,
        mesh_b,
        tf_b,
        speculative_distance,
        simd_mode,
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
    let mut m = Manifold3d::with_normal(-n);
    let deepest = core.support(d) + d * core.radius();
    let mut add = |i: usize, v: Vec3| {
        let x = ta.q.rotate(v);
        let gap = (world_plane_gap + wide(n).dot(wide(x))) as f32;
        if (deepest - v).dot(d) <= limit + 1e-5 {
            m.add(
                ta,
                tb,
                x,
                x - n * gap,
                FeatureId3d::new(11, (i >> 8) as u8, i as u8, false),
                limit,
            );
        }
    };
    match a {
        Shape3d::Box(b) => {
            for i in 0..8 {
                add(i, box_vertex(b.half_extents, i))
            }
        }
        Shape3d::ConvexHull(h) => {
            for (i, &v) in h.vertices().iter().enumerate() {
                add(i, v + d * h.radius())
            }
        }
        Shape3d::Capsule(c) => {
            add(0, c.a + d * c.radius);
            add(1, c.b + d * c.radius)
        }
        Shape3d::TaperedCapsule(c) => {
            if let Some(Shape3d::Sphere(s)) = c.simple() {
                add(0, s.center + d * s.radius)
            } else {
                add(0, c.a + d * c.radius_a);
                add(1, c.b + d * c.radius_b)
            }
        }
        Shape3d::Cylinder(c) => {
            let r = Vec3::new(d.x, 0., d.z);
            let cap = Vec3::Y * c.half_height;
            if r.length_squared() < 1e-10 {
                let end = if d.y > 0. { cap } else { -cap };
                for (i, v) in [Vec3::X, -Vec3::X, Vec3::Z, -Vec3::Z]
                    .into_iter()
                    .enumerate()
                {
                    add(i, end + v * c.radius)
                }
            } else {
                let v = r.normalize_or_zero() * c.radius;
                add(0, v - cap);
                add(1, v + cap)
            }
        }
        _ => add(0, deepest),
    }
    if m.point_count == 0 {
        Manifold3d::default()
    } else {
        m.translated(origin)
    }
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
    ) -> Option<Manifold3d> {
        let first = faces.first()?;
        let origin = first.vertices[0];
        let normal = first.normal;
        let plane = origin + tb.p;
        let offset = plane.dot(normal);
        let n = if offset > 0. { normal } else { -normal };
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
            if f.normal != normal {
                return None;
            }
            for (i, &v) in f.vertices.iter().enumerate() {
                let w = f.vertices[(i + 1) % 3];
                if (w - v).length_squared() <= 4. * width2
                    || wide(v).sub(wide(origin)).dot(wide(normal)) != 0.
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
            let owner = faces.iter().find(|f| {
                let [u, v, w] = f.vertices;
                (v - u).cross(projected - u).dot(normal) >= 0.
                    && (w - v).cross(projected - v).dot(normal) >= 0.
                    && (u - w).cross(projected - w).dot(normal) >= 0.
            })?;
            let mut key = FeatureId3d::new(1, 255, j as u8, true);
            key.0 |= (incident as u32) << 17;
            key.0 ^= owner.id.wrapping_mul(0x9e37_79b9) & 0x7fff_ffff;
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
    ) -> Manifold3d {
        let empty = Manifold3d::default();
        let p = v.map(|x| x + b.tf.p);
        let side = p[0].dot(normal);
        let n = if side > 0. { -normal } else { normal };
        let fb = FaceAxis {
            index: usize::from(side > 0.),
            n,
            gap: (a.support(-n) - p[0]).dot(n),
        };
        if fb.gap > limit {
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
            if low > limit || high > limit {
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
        let gap = max_f32(fa.gap, fb.gap);
        let mut highest = min_f32(gap + 1e-5, limit);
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
                if separation > limit {
                    return empty;
                }
                if separation > highest && u != 0. && v != 0. {
                    highest = separation;
                    winner = Some((i, j, unit_n));
                }
            }
        }
        if let Some((i, j, n)) = winner {
            let (_, id) = box_witness(a.tf, self.half, i, n);
            let (x, y) = closest_segments(self.edge(id), [p[j], p[(j + 1) % 3]]);
            let mut patch = Manifold3d::with_normal(n);
            patch.add(
                a.tf,
                b.tf,
                x,
                y,
                FeatureId3d::new(3, id as u8, j as u8, false),
                limit,
            );
            return patch;
        }
        let patch = if fb.gap > fa.gap + 1e-6 {
            clip_faces::<8>(b, a, fb, limit).flip()
        } else {
            clip_faces::<8>(a, b, fa, limit)
        };
        if patch.point_count != 0 || gap <= 0. || limit == 0. {
            return patch;
        }
        // Speculative corner contacts have no overlapping face projections.
        let mut best = limit * limit;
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
                    result = Manifold3d::with_normal(unit_or(y - x, fa.n));
                    result.add(
                        a.tf,
                        b.tf,
                        x,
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
pub(crate) fn triangle_patch(
    a: &Shape3d,
    ta: Transform3,
    face: crate::trimesh::SurfaceTriangle,
    tb: Transform3,
    limit: f32,
    mode: SimdMode,
) -> Manifold3d {
    prepared_triangle_patch(a, ta, face, tb, limit, mode, None)
}
fn prepared_triangle_patch(
    a: &Shape3d,
    ta: Transform3,
    face: crate::trimesh::SurfaceTriangle,
    tb: Transform3,
    limit: f32,
    mode: SimdMode,
    prepared: Option<&MeshBox>,
) -> Manifold3d {
    let Some(support) = convex(a, mode) else {
        return Manifold3d::default();
    };
    let v = face.vertices;
    let normal = face.normal;
    let tri = Poly {
        core: Core::Triangle(v, normal),
        tf: tb,
        mode,
    };
    let poly = Poly::new(a, ta, mode);
    let mut m = if let Some(s) = Sweep::new(a, ta) {
        poly_sweep(tri, s, limit).flip()
    } else if let Some(poly) = poly {
        if let Some(b) = prepared {
            b.collide(poly, tri, v, normal, limit)
        } else {
            polys(poly, tri, limit)
        }
    } else {
        collide_convex_gjk_epa(&support, ta, &v, tb, limit)
    };
    if m.point_count == 0 {
        return Manifold3d::default();
    }
    let mut n = tb.q.rotate(normal);
    // An edge SAT axis can point across the seam, or even slightly through
    // the back of the neighboring face. Use the polyhedron's interior point
    // to choose the supporting side before classifying inactive edges.
    let side = poly
        .map(|p| (p.ball().0 - world(tb, v[0])).dot(n))
        .filter(|&d| d != 0.)
        .unwrap_or_else(|| n.dot(-m.normal));
    let backside = side < 0.0;
    if side > 0.0 {
        n = -n
    }
    if n != m.normal
        && m.points()
            .iter()
            .any(|p| face.on_inactive_edge(p.local_anchor_b, backside))
    {
        // On an internal seam the face, not the diagonal, supplies the separating
        // direction. Recompute the gap as well as the normal for rounded contacts.
        let extreme = world(ta, support.support(ta.q.inv_rotate(n))) + n * support.radius();
        let plane_point = world(tb, v[0]);
        let projected = extreme - n * (extreme - plane_point).dot(n);
        let projected_inside = face.contains_projection(local(tb, projected));
        // Only fall back to face reclipping when overhanging a narrow strip with a
        // face-aligned contact; never turn a lateral outer-edge SAT hit into a deep face push.
        let is_cylinder = matches!(a, Shape3d::Cylinder(_));
        if !projected_inside && ((poly.is_none() && !is_cylinder) || m.normal.dot(n) <= 0.5) {
            return Manifold3d::default();
        }
        // Reclip on the owning triangle so snapping a seam normal does not
        // collapse a supporting polygon to one vertex. On a general hull the
        // most aligned face need not contain the extreme vertex.
        let mut fixed = Manifold3d::with_normal(n);
        if let Some(poly) = poly {
            let axis = FaceAxis {
                index: usize::from(side <= 0.0),
                n: -n,
                gap: 0.,
            };
            fixed = if prepared.is_some() {
                clip_faces::<8>(tri, poly, axis, limit)
            } else {
                clip_faces::<256>(tri, poly, axis, limit)
            }
            .flip();
        } else if let Shape3d::Cylinder(cyl) = a {
            let ref_idx = usize::from(side <= 0.0);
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
            return Manifold3d::default();
        }
        m = fixed;
    } else if let Shape3d::Cylinder(cyl) = a {
        // Classify only the original witness. Auxiliary rim points can touch
        // an internal seam even when the collision is on an exterior edge.
        m = enrich_poly_cylinder(tri, *cyl, ta, m.flip(), limit).flip();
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
    out.clear();
    visit_clustered(a.baked(), ta, b.baked(), tb, limit, mode, None, |m| {
        out.push(m)
    });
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
    visit_clustered(a.baked(), ta, mesh, tb, limit, mode, Some(cache), emit);
}
trait Surface {
    fn mesh(&self) -> Option<&TriMesh3d>;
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
    mut emit: impl FnMut(u32, Manifold3d, Vec3, bool),
) {
    let (a, b) = (a.baked(), b.baked());
    if !b.is_concave() {
        let m = collide_shapes_3d(a, ta, b, tb, limit, mode);
        if m.point_count > 0 {
            // A radial contact at a box rim may be buried by the neighboring tile.
            // Preserve the actual separating normal and supply the closest face axis
            // separately so the moving-body collector can defer that rim.
            let face = if matches!(b, Shape3d::Box(_)) {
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
            } else {
                m.normal
            };
            emit(0, m, face, false)
        }
        return;
    }
    if a.is_concave()
        || a.validate().is_err()
        || !valid_tf(ta)
        || !valid_tf(tb)
        || !limit.is_finite()
        || limit < 0.
    {
        return;
    }
    let origin = ta.p;
    let (ta, tb) = crate::relative_pair(ta, tb);
    let bounds = a.compute_aabb(Transform3 {
        p: local(tb, ta.p),
        q: tb.q.conjugate() * ta.q,
    });
    let pad = Vec3::splat(limit);
    b.visit_faces(Aabb3::new(bounds.min - pad, bounds.max + pad), mode, |f| {
        let m = triangle_patch(a, ta, f, tb, limit, mode);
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
#[allow(clippy::too_many_arguments)]
fn visit_clustered(
    a: &Shape3d,
    ta: Transform3,
    mesh: &impl Surface,
    tb: Transform3,
    limit: f32,
    mode: SimdMode,
    cache: Option<&mut MeshCandidateCache3d>,
    mut visit: impl FnMut(Manifold3d),
) {
    if !valid_tf(ta) || !valid_tf(tb) || !limit.is_finite() || limit < 0.0 || a.validate().is_err()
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
    let pad = Vec3::splat(limit);
    let mut patches = [Manifold3d::default(); 8];
    let mut len = 0;
    let query = Aabb3::new(bounds.min - pad, bounds.max + pad);
    let triangles = mesh.mesh();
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
    let prepared = match (a, triangles) {
        (Shape3d::Box(b), Some(_)) => Some(MeshBox::new(*b, at)),
        _ => None,
    };
    let mut collect = |face: crate::trimesh::SurfaceTriangle| {
        let id = face.id;
        let mut m = prepared_triangle_patch(a, at, face, bt, limit, mode, prepared.as_ref());
        if m.point_count == 0 {
            return;
        }
        for p in m.points_mut() {
            p.feature_id.0 ^= id.wrapping_mul(0x9e37_79b9) & 0x7fff_ffff
        }
        if let Some(old) = patches[..len]
            .iter_mut()
            .find(|p| p.normal.dot(m.normal) > 0.996)
        {
            for &point in m.points() {
                old.insert(point)
            }
        } else if len < 8 {
            patches[len] = m;
            len += 1
        } else {
            let sector = octant(m.normal);
            let mut counts = [0; 8];
            for p in patches {
                counts[octant(p.normal) as usize] += 1
            }
            let mut replace = None;
            let mut shallow = f32::NEG_INFINITY;
            for (j, p) in patches.iter().enumerate() {
                let o = octant(p.normal);
                if (o == sector || counts[o as usize] > 1) && p.depth() > shallow {
                    shallow = p.depth();
                    replace = Some(j)
                }
            }
            if let Some(j) = replace
                && (counts[sector as usize] == 0 || m.depth() < shallow)
            {
                patches[j] = m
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
            if let Some(patch) = b.welded_face(group, query, at, bt, limit) {
                patches[0] = patch;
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
    for mut m in patches[..len].iter().copied() {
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
        };
        let shape = Shape3d::Cylinder(Cylinder3d::try_new(0.5, 0.5).unwrap());
        let ta = Transform3 {
            p: Vec3::new(-0.3, 0.51, 0.),
            q: Quat::from_axis_angle(Vec3::Z, -0.08),
        };
        let raw =
            collide_convex_gjk_epa(&convex(&shape, AUTO).unwrap(), ta, &face.vertices, I, 0.1);
        assert!(raw.point_count > 0 && raw.normal.x.abs() > 0.01, "{raw:?}");
        assert!(
            raw.points()
                .iter()
                .all(|p| !face.on_inactive_edge(p.local_anchor_b, false))
        );
        let m = triangle_patch(&shape, ta, face, I, 0.1, AUTO);
        assert_eq!(m.normal, raw.normal);
        assert!(
            m.points()
                .iter()
                .any(|p| face.on_inactive_edge(p.local_anchor_b, false)),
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
                let cross = a.tf.q.rotate(x).cross(b.tf.q.rotate(y));
                if cross.length_squared() < 1.0e-12 {
                    continue;
                }
                let mut n = cross.normalize_or_zero();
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
