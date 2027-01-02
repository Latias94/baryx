//! Support-mapped core distance and bounded expanding polytope contacts.
use crate::{
    Box3d, Capsule3d, ConvexHull3d, CustomConvexShape3d, Cylinder3d, FeatureId3d, Manifold3d,
    Shape3d, Sphere3d, perpendicular,
    precision::{narrow, unit, wide},
    unit_or, valid_tf,
};
use baryx_foundation::{
    math::{DVec3, Transform3, Vec3, max_f32, max_f64, min_f32, min_f64},
    simd::SimdMode,
};

/// A convex core dilated by a spherical margin. Support is evaluated in local coordinates.
pub trait ConvexSupport3d {
    /// Extreme core point along a local direction.
    fn support(&self, dir: Vec3) -> Vec3;
    /// Spherical dilation applied after computing core witnesses.
    fn radius(&self) -> f32 {
        0.0
    }
    /// Rejects invalid mutable descriptors before iteration.
    fn is_valid(&self) -> bool {
        self.radius().is_finite() && self.radius() >= 0.0
    }
}
impl ConvexSupport3d for Sphere3d {
    fn support(&self, _: Vec3) -> Vec3 {
        self.center
    }
    fn radius(&self) -> f32 {
        self.radius
    }
    fn is_valid(&self) -> bool {
        self.validate().is_ok()
    }
}
impl ConvexSupport3d for Capsule3d {
    fn support(&self, d: Vec3) -> Vec3 {
        if (self.b - self.a).dot(d) > 0.0 {
            self.b
        } else {
            self.a
        }
    }
    fn radius(&self) -> f32 {
        self.radius
    }
    fn is_valid(&self) -> bool {
        self.validate().is_ok()
    }
}
impl ConvexSupport3d for Box3d {
    fn support(&self, d: Vec3) -> Vec3 {
        let h = self.half_extents;
        Vec3::new(
            if d.x < 0. { -h.x } else { h.x },
            if d.y < 0. { -h.y } else { h.y },
            if d.z < 0. { -h.z } else { h.z },
        )
    }
    fn is_valid(&self) -> bool {
        self.validate().is_ok()
    }
}
fn signed(v: f32, d: f32) -> f32 {
    if d < 0.0 {
        -v
    } else if d > 0.0 {
        v
    } else {
        0.0
    }
}
impl ConvexSupport3d for Cylinder3d {
    fn support(&self, d: Vec3) -> Vec3 {
        Vec3::new(d.x, 0.0, d.z).normalize_or_zero() * self.radius
            + Vec3::Y * signed(self.half_height, d.y)
    }
    fn is_valid(&self) -> bool {
        self.validate().is_ok()
    }
}
impl ConvexSupport3d for ConvexHull3d {
    fn support(&self, d: Vec3) -> Vec3 {
        // Standalone queries have no backend argument. Shape dispatch binds one below.
        ShapeSupport::Hull(self, SimdMode::Auto).support(d)
    }
    fn radius(&self) -> f32 {
        self.radius()
    }
}
impl ConvexSupport3d for &dyn CustomConvexShape3d {
    fn support(&self, d: Vec3) -> Vec3 {
        CustomConvexShape3d::support(*self, d)
    }
    fn radius(&self) -> f32 {
        CustomConvexShape3d::radius(*self)
    }
}
// Bind the caller's backend once, including all EPA and mesh support calls.
#[derive(Clone, Copy)]
pub(crate) enum ShapeSupport<'a> {
    Triangle(&'a [Vec3; 3]),
    Polygon(&'a [Vec3]),
    Cell(baryx_foundation::math::Aabb3),
    Custom(&'a dyn ConvexSupport3d),
    UserShape(&'a dyn CustomConvexShape3d),
    Sphere(&'a crate::Sphere3d),
    Capsule(&'a crate::Capsule3d),
    Box(&'a crate::Box3d),
    Cylinder(&'a crate::Cylinder3d),
    TaperedCylinder(&'a crate::TaperedCylinder3d),
    // Strip the common ball before iteration. Equal radii reduce to the
    // ordinary segment core, retaining an analytic gap near tangency.
    Taper(&'a crate::TaperedCapsule3d, f32),
    Hull(&'a ConvexHull3d, SimdMode),
}
impl ConvexSupport3d for ShapeSupport<'_> {
    fn is_valid(&self) -> bool {
        match self {
            Self::Custom(p) => p.is_valid(),
            _ => self.radius().is_finite() && self.radius() >= 0.,
        }
    }
    fn support(&self, d: Vec3) -> Vec3 {
        match self {
            Self::Sphere(p) => p.support(d),
            Self::Capsule(p) => p.support(d),
            Self::Box(p) => p.support(d),
            Self::Cylinder(p) => p.support(d),
            Self::TaperedCylinder(p) => p.support(d),
            Self::Custom(p) => p.support(d),
            Self::UserShape(p) => CustomConvexShape3d::support(*p, d),
            Self::Triangle(p) => p.support(d),
            Self::Polygon(v) => v[1..]
                .iter()
                .copied()
                .fold(v[0], |p, q| if q.dot(d) > p.dot(d) { q } else { p }),
            Self::Cell(c) => Vec3::new(
                if d.x > 0. { c.max.x } else { c.min.x },
                if d.y > 0. { c.max.y } else { c.min.y },
                if d.z > 0. { c.max.z } else { c.min.z },
            ),
            Self::Taper(c, r) => c.support_core(d, *r),
            Self::Hull(h, mode) => h.support_vertex_simd(d, *mode).1,
        }
    }
    fn radius(&self) -> f32 {
        match self {
            Self::Sphere(p) => p.radius(),
            Self::Capsule(p) => p.radius(),
            Self::TaperedCylinder(p) => p.radius(),
            Self::Custom(p) => p.radius(),
            Self::UserShape(p) => CustomConvexShape3d::radius(*p),
            Self::Triangle(_)
            | Self::Polygon(_)
            | Self::Cell(_)
            | Self::Cylinder(_)
            | Self::Box(_) => 0.,
            Self::Taper(_, r) => *r,
            Self::Hull(h, _) => h.radius(),
        }
    }
}
/// Stack-only convex support dilated by an extra spherical radius (e.g. character padding).
pub(crate) struct InflatedSupport<'a> {
    pub(crate) inner: ShapeSupport<'a>,
    pub(crate) extra: f32,
}
impl ConvexSupport3d for InflatedSupport<'_> {
    fn support(&self, d: Vec3) -> Vec3 {
        self.inner.support(d)
    }
    fn radius(&self) -> f32 {
        self.inner.radius() + self.extra
    }
    fn is_valid(&self) -> bool {
        self.inner.is_valid() && self.extra.is_finite() && self.extra >= 0.0
    }
}
pub(crate) fn convex(s: &Shape3d, mode: SimdMode) -> Option<ShapeSupport<'_>> {
    // Scales are baked, offsets only affect mass, and cones use a zero-radius frustum end.
    Some(match s {
        Shape3d::HalfSpace(_) | Shape3d::Empty(_) => return None,
        Shape3d::TaperedCapsule(x) => {
            return Some(ShapeSupport::Taper(x, min_f32(x.radius_a, x.radius_b)));
        }
        Shape3d::TaperedCylinder(x) => ShapeSupport::TaperedCylinder(x),
        Shape3d::Sphere(x) => ShapeSupport::Sphere(x),
        Shape3d::Capsule(x) => ShapeSupport::Capsule(x),
        Shape3d::Box(x) => ShapeSupport::Box(x),
        Shape3d::Cylinder(x) => ShapeSupport::Cylinder(x),
        Shape3d::ConvexHull(x) => return Some(ShapeSupport::Hull(x, mode)),
        Shape3d::Scaled(s) => return convex(s.shape(), mode),
        Shape3d::OffsetCenterOfMass(o) => return convex(o.inner(), mode),
        Shape3d::HeightField(_) | Shape3d::Voxels(_) | Shape3d::TriMesh(_) => return None,
    })
}

// The Minkowski difference and both witnesses share A's translated world frame.
#[derive(Clone, Copy, Default)]
struct Vertex {
    local: [Vec3; 2],
    p: Vec3,
    a: Vec3,
    b: Vec3,
}
struct Pair<'a> {
    a: ShapeSupport<'a>,
    ta: Transform3,
    b: ShapeSupport<'a>,
    tb: Transform3,
}
impl Pair<'_> {
    fn sample(&self, n: Vec3) -> Option<Vertex> {
        let local = [
            self.a.support(self.ta.q.inv_rotate(n)),
            self.b.support(self.tb.q.inv_rotate(-n)),
        ];
        self.transform(local)
    }
    fn transform(&self, local: [Vec3; 2]) -> Option<Vertex> {
        let a = self.ta.q.rotate(local[0]);
        let b = (self.tb.p - self.ta.p) + self.tb.q.rotate(local[1]);
        let p = a - b;
        p.is_finite().then_some(Vertex { local, p, a, b })
    }
    fn gjk(&self) -> Option<(Simplex, Vertex)> {
        self.solve(Simplex::default())
    }
    fn solve(&self, mut simplex: Simplex) -> Option<(Simplex, Vertex)> {
        if !valid_tf(self.ta) || !valid_tf(self.tb) || !self.a.is_valid() || !self.b.is_valid() {
            return None;
        }
        let mut closest = if simplex.n == 0 {
            let start = self.sample(unit_or(self.tb.p - self.ta.p, Vec3::X))?;
            simplex.v[0] = start;
            simplex.n = 1;
            start
        } else {
            // Reproject local witnesses at the new pose. This also handles rotation
            // without accumulating translation roundoff or repeating support queries.
            for v in &mut simplex.v[..simplex.n] {
                *v = self.transform(v.local)?;
            }
            simplex.reduce()
        };
        let mut last_lower = f64::INFINITY;
        let mut exhausted = true;
        for _ in 0..40 {
            let v = wide(closest.p);
            let d2 = v.length_squared();
            let scale2 = simplex.v[..simplex.n]
                .iter()
                .map(|s| wide(s.p).length_squared())
                .fold(0.0, max_f64);
            let tol2 = (32.0 * f64::EPSILON) * (32.0 * f64::EPSILON) * scale2;
            if d2 <= tol2 || simplex.n == 4 {
                closest.p = Vec3::ZERO;
                exhausted = false;
                break;
            }
            let next = self.sample(-closest.p)?;
            // A repeated support only proves separation when the supporting
            // plane has a positive minimum projection along the closest vector.
            let lower = v.dot(wide(next.p));
            last_lower = lower;
            if lower > tol2 && d2 - lower <= 1.0e-6 * d2 {
                exhausted = false;
                break;
            }
            if simplex.v[..simplex.n].iter().any(|s| s.p == next.p) {
                if lower <= tol2 {
                    closest.p = Vec3::ZERO;
                }
                exhausted = false;
                break;
            }
            // Monotone progress guard with backup simplex (Box3D / Jolt).
            let backup_simplex = simplex;
            let backup_closest = closest;
            simplex.v[simplex.n] = next;
            simplex.n += 1;
            let next_closest = simplex.reduce();
            let next_d2 = wide(next_closest.p).length_squared();
            if next_closest.p == Vec3::ZERO || simplex.n == 4 {
                closest = next_closest;
                closest.p = Vec3::ZERO;
                exhausted = false;
                break;
            }
            if next_d2 >= d2 * (1.0 - 4.0 * f64::EPSILON) {
                simplex = backup_simplex;
                closest = backup_closest;
                if lower <= tol2 {
                    closest.p = Vec3::ZERO;
                }
                exhausted = false;
                break;
            }
            closest = next_closest;
        }
        if exhausted {
            let d2 = wide(closest.p).length_squared();
            let scale2 = simplex.v[..simplex.n]
                .iter()
                .map(|s| wide(s.p).length_squared())
                .fold(0.0, max_f64);
            let tol2 = (32.0 * f64::EPSILON) * (32.0 * f64::EPSILON) * scale2;
            if d2 <= tol2 || last_lower <= tol2 {
                closest.p = Vec3::ZERO;
            }
        }
        Some((simplex, closest))
    }
}
#[derive(Clone, Copy, Default)]
struct Simplex {
    v: [Vertex; 4],
    n: usize,
}
fn tetra_weights(p: [Vec3; 4]) -> Option<[f64; 4]> {
    let [a, b, c, d] = p.map(wide);
    let (u, v, w) = ((b - a), (c - a), (d - a));
    let det = u.dot(v.cross(w));
    // Normalize by the individual edge lengths. A long axis alone says
    // nothing about coplanarity. Compute each signed sub-volume directly.
    let eps = 32.0 * f64::EPSILON;
    if det * det <= eps * eps * u.length_squared() * v.length_squared() * w.length_squared() {
        return None;
    }
    let cd = c.cross(d);
    let ab = a.cross(b);
    Some([
        b.dot(cd) / det,
        -a.dot(cd) / det,
        d.dot(ab) / det,
        -c.dot(ab) / det,
    ])
}
impl Simplex {
    fn basis(&self) -> [Vec3; 3] {
        let axis = if self.n > 1 {
            unit_or(self.v[1].p - self.v[0].p, Vec3::X)
        } else {
            Vec3::X
        };
        let u = if self.n >= 3 {
            unit_or(axis.cross(self.v[2].p - self.v[0].p), perpendicular(axis))
        } else {
            perpendicular(axis)
        };
        let w = unit_or(axis.cross(u), perpendicular(axis));
        [axis, u, w]
    }
    // Project onto each affine subspace. Nonnegative barycentrics select the Voronoi
    // region and give the same interpolation weights for both surface witnesses.
    fn reduce(&mut self) -> Vertex {
        let mut best = self.v[0];
        let mut best_d2 = wide(best.p).length_squared();
        let mut kept = *self;
        kept.n = 1;
        // A strictly interior tetrahedron needs no boundary projections.
        if self.n == 4
            && let Some(w) = tetra_weights(self.v.map(|v| v.p))
            && w.iter().all(|&x| x > 0.)
        {
            let blend = |f: fn(Vertex) -> Vec3| {
                narrow(
                    self.v
                        .into_iter()
                        .zip(w)
                        .fold(DVec3::ZERO, |p, (v, x)| p + wide(f(v)) * x),
                )
            };
            return Vertex {
                a: blend(|v| v.a),
                b: blend(|v| v.b),
                ..Vertex::default()
            };
        }
        // Visit each boundary feature once. Endpoints own closed edge ends,
        // and edges own the boundary of a triangular Voronoi region.
        const FEATURES: &[&[usize]] = &[
            &[1],
            &[0, 1],
            &[2],
            &[0, 2],
            &[1, 2],
            &[0, 1, 2],
            &[3],
            &[0, 3],
            &[1, 3],
            &[0, 1, 3],
            &[2, 3],
            &[0, 2, 3],
            &[1, 2, 3],
        ];
        for &ids in FEATURES {
            if ids[ids.len() - 1] >= self.n {
                break;
            }
            let mut sub = Self {
                n: ids.len(),
                ..Self::default()
            };
            for (slot, &i) in sub.v.iter_mut().zip(ids) {
                *slot = self.v[i];
            }
            let p = sub.v.map(|v| v.p);
            let [a, b, c, _] = p.map(wide);
            let u = b - a;
            let v = c - a;
            let (p, weights) = match sub.n {
                1 => (a, [1.0, 0.0, 0.0, 0.0]),
                2 => {
                    let t = -a.dot(u) / u.length_squared();
                    // Project perpendicular to the line directly: summing nearly
                    // cancelling endpoints can leave a spurious axial component.
                    (
                        (u.cross(a.cross(u)) * (1.0 / u.length_squared())),
                        [1.0 - t, t, 0.0, 0.0],
                    )
                }
                _ => {
                    let n = u.cross(v);
                    let d = n.length_squared();
                    let x = v.cross(a).dot(n) / d;
                    let y = a.cross(u).dot(n) / d;
                    ((n * (n.dot(a) / d)), [1.0 - x - y, x, y, 0.0])
                }
            };
            if weights[..sub.n].iter().any(|&w| w <= 0.0 || !w.is_finite()) {
                continue;
            }
            let interpolate = |field: fn(&Vertex) -> Vec3| {
                sub.v
                    .iter()
                    .zip(weights)
                    .take(sub.n)
                    .fold(DVec3::ZERO, |sum, (s, w)| sum + (wide(field(s)) * w))
            };
            if p.length_squared() < best_d2 {
                best_d2 = p.length_squared();
                best = Vertex {
                    local: Default::default(),
                    p: narrow(p),
                    a: narrow(interpolate(|s| s.a)),
                    b: narrow(interpolate(|s| s.b)),
                };
                kept = sub
            }
        }
        *self = kept;
        best
    }
}
/// Caller-supplied Minkowski-difference support sampler in A's local coordinates.
pub(crate) trait SupportSampler {
    /// Returns `(support_a(dir), support_b(-dir))` in A's local frame.
    fn sample(&mut self, dir: Vec3) -> Option<(Vec3, Vec3)>;
}

/// Bounded warm-started GJK distance query for separated cores in A's local frame.
///
/// Seeds vertex 0 from `(seed_a, seed_b)` and queries `sampler.sample(dir)` returning
/// `(support_a(dir), support_b(-dir))` in A's local coordinates. Early-outs as
/// soon as the supporting-plane lower bound strictly exceeds `max_gap`.
#[inline(always)]
pub(crate) fn distance_seeded<F: SupportSampler>(
    seed: (Vec3, Vec3),
    max_gap: f32,
    mut sampler: F,
) -> Option<(Vec3, Vec3)> {
    let p0 = seed.0 - seed.1;
    if !p0.is_finite() || !max_gap.is_finite() || max_gap < 0.0 {
        return None;
    }
    let mut simplex = Simplex::default();
    simplex.v[0] = Vertex {
        local: Default::default(),
        p: p0,
        a: seed.0,
        b: seed.1,
    };
    simplex.n = 1;
    let mut closest = simplex.v[0];
    let max_gap_sq = f64::from(max_gap) * f64::from(max_gap);
    for _ in 0..24 {
        let v = wide(closest.p);
        let d2 = v.length_squared();
        let scale2 = simplex.v[..simplex.n]
            .iter()
            .map(|s| wide(s.p).length_squared())
            .fold(0.0, max_f64);
        let tol2 = (32.0 * f64::EPSILON) * (32.0 * f64::EPSILON) * scale2;
        if d2 <= tol2 || simplex.n == 4 {
            return Some((closest.a, closest.b));
        }
        let (a, b) = sampler.sample(-closest.p)?;
        let p = a - b;
        if !p.is_finite() {
            return None;
        }
        let next = Vertex {
            local: Default::default(),
            p,
            a,
            b,
        };
        let lower = v.dot(wide(next.p));
        // Supporting plane certifies `dist(A, B) >= lower / sqrt(d2)`.
        if lower > 0.0 && lower * lower > max_gap_sq * d2 * (1.0 + 1.0e-5) {
            return None;
        }
        if lower > tol2 && d2 - lower <= 1.0e-6 * d2 {
            return Some((closest.a, closest.b));
        }
        if simplex.v[..simplex.n].iter().any(|s| s.p == next.p) {
            return Some((closest.a, closest.b));
        }
        let backup_closest = closest;
        simplex.v[simplex.n] = next;
        simplex.n += 1;
        let next_closest = simplex.reduce();
        let next_d2 = wide(next_closest.p).length_squared();
        if next_closest.p == Vec3::ZERO || simplex.n == 4 {
            return Some((next_closest.a, next_closest.b));
        }
        if next_d2 >= d2 * (1.0 - 4.0 * f64::EPSILON) {
            return Some((backup_closest.a, backup_closest.b));
        }
        closest = next_closest;
    }
    Some((closest.a, closest.b))
}

/// Simplex retained for one moving pair across conservative ray advances.
#[derive(Default)]
pub(crate) struct CastCache(Simplex);
impl CastCache {
    pub(crate) fn project(
        &mut self,
        a: ShapeSupport<'_>,
        ta: Transform3,
        b: ShapeSupport<'_>,
        tb: Transform3,
    ) -> Option<(Vec3, Vec3, Vec3)> {
        let (s, v) = Pair { a, ta, b, tb }.solve(self.0)?;
        self.0 = s;
        Some((v.p, v.a, v.b))
    }
}
/// Returns closest world witnesses, coincident on overlap. Invalid support data yields no pair.
pub fn closest_points(
    a: &dyn ConvexSupport3d,
    ta: Transform3,
    b: &dyn ConvexSupport3d,
    tb: Transform3,
) -> Option<(Vec3, Vec3)> {
    let (_, v) = Pair {
        a: ShapeSupport::Custom(a),
        ta,
        b: ShapeSupport::Custom(b),
        tb,
    }
    .gjk()?;
    let len = v.p.length();
    let n = unit_or(-v.p, Vec3::X);
    if len <= a.radius() + b.radius() {
        let p = ta.p + (v.a + n * min_f32(len, a.radius()));
        Some((p, p))
    } else {
        Some((ta.p + (v.a + n * a.radius()), ta.p + (v.b - n * b.radius())))
    }
}
/// Unsigned surface distance. Invalid support data yields infinity.
pub fn distance(
    a: &dyn ConvexSupport3d,
    ta: Transform3,
    b: &dyn ConvexSupport3d,
    tb: Transform3,
) -> f32 {
    Pair {
        a: ShapeSupport::Custom(a),
        ta,
        b: ShapeSupport::Custom(b),
        tb,
    }
    .gjk()
    .map_or(f32::INFINITY, |(_, v)| {
        max_f32(0.0, v.p.length() - a.radius() - b.radius())
    })
}

const MAX_POINTS: usize = 64;
const MAX_FACES: usize = 512;
const MAX_HORIZON: usize = 128;
#[derive(Clone, Copy, Default)]
struct Face {
    ids: [u8; 3],
    adj: [u16; 3],
    adj_edge: [u8; 3],
    n: Vec3,
    d: f32,
    removed: bool,
    closest_point_interior: bool,
}
impl Face {
    fn build(v: &[Vertex], mut ids: [usize; 3], inside: Vec3) -> Option<Self> {
        let [a, b, c] = ids.map(|i| v[i].p);
        let [x, y, z] = [a, b, c].map(wide);
        let area = (y - x).cross(z - x);
        // Projecting the origin along the normal leaves these three edge
        // tests unchanged. Equality allows the nearest point on a shared edge.
        let closest_point_interior = [x.cross(y), y.cross(z), z.cross(x)]
            .iter()
            .all(|edge| edge.dot(area) >= 0.);
        let mut n = unit(area);
        if n == Vec3::ZERO {
            return None;
        }
        let mut signed_area = area;
        if area.dot(wide(inside) - x) > 0. {
            signed_area = -area;
            n = -n;
            ids.swap(0, 1);
        }
        // Test enclosure before narrowing the normal to f32.
        let d = (signed_area.dot(x) / crate::precision::sqrt(area.length_squared())) as f32;
        if !d.is_finite() {
            return None;
        }
        Some(Self {
            ids: [ids[0] as u8, ids[1] as u8, ids[2] as u8],
            adj: [u16::MAX; 3],
            adj_edge: [0; 3],
            n,
            d,
            removed: false,
            closest_point_interior,
        })
    }
    fn witness(self, v: &[Vertex]) -> Vertex {
        let [a, b, c] = self.ids.map(|i| v[i as usize]);
        Simplex {
            v: [a, b, c, a],
            n: 3,
        }
        .reduce()
    }
}
fn link_faces(faces: &mut [Face], f1: usize, e1: usize, f2: usize, e2: usize) {
    faces[f1].adj[e1] = f2 as u16;
    faces[f1].adj_edge[e1] = e2 as u8;
    faces[f2].adj[e2] = f1 as u16;
    faces[f2].adj_edge[e2] = e1 as u8;
}
// Complete a line/triangle simplex with orthogonal supports. Prefer an interior tetrahedron
// over one with the origin exactly on a face, as in coaxial cylinder contacts.
fn seed(pair: &Pair<'_>, s: Simplex) -> Option<[Vertex; 4]> {
    if s.n == 4 {
        return Some(s.v);
    }
    let [axis, u, w] = s.basis();
    let mut boundary = None;
    let mut accept = |tet: [Vertex; 4]| {
        let Some(weights) = tetra_weights(tet.map(|x| x.p)) else {
            return false;
        };
        let m = weights.into_iter().fold(1., min_f64);
        if m >= 0. && boundary.is_none() {
            boundary = Some(tet);
        }
        m > 0.
    };
    // Lift a triangle along its normal. For a line, pair one endpoint
    // with a triangular ring on the far side of the origin. The two
    // skew chords handle long coaxial shapes with flat end faces.
    if s.n == 3 {
        for n in [u, -u] {
            let tet = [s.v[0], s.v[1], s.v[2], pair.sample(n)?];
            if accept(tet) {
                return Some(tet);
            }
        }
    }
    for n in [axis, -axis] {
        let tet = [
            pair.sample(n)?,
            pair.sample(u + w - n)?,
            pair.sample(-u + w - n)?,
            pair.sample(-w - n)?,
        ];
        if accept(tet) {
            return Some(tet);
        }
    }
    let skew = [
        pair.sample(axis + u)?,
        pair.sample(axis - u)?,
        pair.sample(w - axis)?,
        pair.sample(-w - axis)?,
    ];
    if accept(skew) {
        return Some(skew);
    }
    if s.n >= 2 {
        for side in [w, -w] {
            let tet = [s.v[0], s.v[1], pair.sample(u)?, pair.sample(side)?];
            if accept(tet) {
                return Some(tet);
            }
        }
    }
    boundary
}
// A line simplex through the origin need not span the core. Recover the
// affine hull from independent support chords, including directions normal
// to the longest chord. A planar core has zero width along the resulting
// normal. A segment has zero width along any perpendicular.
fn affine_normal(pair: &Pair<'_>) -> Option<Vec3> {
    let chord =
        |n: Vec3| -> Option<DVec3> { Some(wide(pair.sample(n)?.p) - wide(pair.sample(-n)?.p)) };
    let mut line = DVec3::ZERO;
    for axis in [Vec3::X, Vec3::Y, Vec3::Z] {
        let d = chord(axis)?;
        if d.length_squared() > line.length_squared() {
            line = d;
        }
    }
    if line == DVec3::ZERO {
        return Some(Vec3::X);
    }
    let u = perpendicular(unit(line));
    let v = unit(line.cross(wide(u)));
    let a = line.cross(chord(u)?);
    let b = line.cross(chord(v)?);
    let normal = if a.length_squared() > b.length_squared() {
        a
    } else {
        b
    };
    Some(if normal == DVec3::ZERO {
        u
    } else {
        unit(normal)
    })
}
// For lower-dimensional cores or an ill-conditioned seed, bound penetration
// by the shallowest sampled support plane. Reject separated cores (`d < 0`)
// and construct collinear midpoint witnesses on the overlap slab.
fn support_depth(pair: &Pair<'_>, mut s: Simplex) -> Option<(Vec3, Vertex)> {
    let [line, normal, side] = s.basis();
    // A rounded direction may select either endpoint on a tied plane. Test
    // both sides against the projection roundoff before interpreting signs.
    let plane = affine_normal(pair)?;
    let coplanar = |v: Vertex| {
        let n = wide(plane);
        let p = wide(v.p);
        n.dot(p).abs() <= 8.0 * f64::from(f32::EPSILON) * n.abs().dot(p.abs())
    };
    if coplanar(pair.sample(plane)?) && coplanar(pair.sample(-plane)?) {
        let contact = s.reduce();
        let mid = narrow((wide(contact.a) + wide(contact.b)) * 0.5);
        return Some((
            plane,
            Vertex {
                local: Default::default(),
                p: Vec3::ZERO,
                a: mid,
                b: mid,
            },
        ));
    }
    let mut best = None;
    let mut depth = f32::INFINITY;
    for axis in [
        plane,
        unit_or(pair.tb.p - pair.ta.p, Vec3::X),
        normal,
        side,
        line,
        Vec3::X,
        Vec3::Y,
        Vec3::Z,
    ] {
        for n in [axis, -axis] {
            let v = pair.sample(n)?;
            let d = wide(n).dot(wide(v.p)) as f32;
            if d < 0.0 {
                // Mathematical separating axis: cores do not overlap.
                return None;
            }
            if d < depth {
                depth = d;
                best = Some((n, v));
            }
        }
    }
    let (n, raw) = best?;
    // Project an interior overlap point from the GJK simplex onto both support planes
    // so the returned witnesses are collinear along `n` (zero phantom transverse torque).
    let overlap = s.reduce();
    let mid = (wide(overlap.a) + wide(overlap.b)) * 0.5;
    let wn = wide(n);
    let perp = mid - (wn * mid.dot(wn));
    let ha = wn.dot(wide(raw.a));
    let hb = wn.dot(wide(raw.b));
    let wa = narrow(perp + (wn * ha));
    let wb = narrow(perp + (wn * hb));
    Some((
        n,
        Vertex {
            local: Default::default(),
            p: wa - wb,
            a: wa,
            b: wb,
        },
    ))
}
// Smooth, symmetric cores can exhaust the budget approximating a circle by
// chords. Use a tighter support plane only if moving B to it actually brings
// the witnesses into coincidence. The shifted query never recurses into EPA.
fn refine_depth(pair: &Pair<'_>, s: Simplex, lower: f32, upper: f32) -> Option<(Vec3, Vertex)> {
    let (n, sample) = support_depth(pair, s)?;
    let depth = n.dot(sample.p);
    // Normalization can round the support height down by a few ulps.
    if !(lower..=upper + 4. * f32::EPSILON * upper.abs()).contains(&depth) {
        return None;
    }
    let shift = n * depth;
    let (ta, mut tb) = crate::relative_pair(pair.ta, pair.tb);
    tb.p += shift;
    let (_, mut contact) = Pair { ta, tb, ..*pair }.gjk()?;
    if contact.p != Vec3::ZERO {
        return None;
    }
    contact.b -= shift;
    contact.p = shift;
    Some((n, contact))
}
#[derive(Clone, Copy)]
enum EpaOutcome {
    Hit(Vec3, Vertex),
    Separated,
    Failed,
}
// Faces have stable indices. Each enters once and obsolete entries are
// discarded lazily, so the face budget also bounds heap storage.
struct FaceHeap {
    ids: [u16; MAX_FACES],
    len: usize,
}
impl FaceHeap {
    fn before(f: &[Face], a: u16, b: u16) -> bool {
        (f[a as usize].d, a) < (f[b as usize].d, b)
    }
    fn push(&mut self, f: &[Face], id: usize) {
        if !f[id].closest_point_interior || f[id].removed || f[id].d <= 0. {
            return;
        }
        let mut i = self.len;
        self.len += 1;
        while i > 0 {
            let parent = (i - 1) / 2;
            if !Self::before(f, id as u16, self.ids[parent]) {
                break;
            }
            self.ids[i] = self.ids[parent];
            i = parent;
        }
        self.ids[i] = id as u16;
    }
    fn pop(&mut self, f: &[Face]) -> Option<usize> {
        while self.len > 0 {
            let id = self.ids[0] as usize;
            self.len -= 1;
            let last = self.ids[self.len];
            let mut i = 0;
            while 2 * i + 1 < self.len {
                let mut j = 2 * i + 1;
                if j + 1 < self.len && Self::before(f, self.ids[j + 1], self.ids[j]) {
                    j += 1;
                }
                if !Self::before(f, self.ids[j], last) {
                    break;
                }
                self.ids[i] = self.ids[j];
                i = j;
            }
            self.ids[i] = last;
            if !f[id].removed {
                return Some(id);
            }
        }
        None
    }
}
type RimEdge = (u8, u8, u16, u8);

// Consuming each successor once rejects islands, repeated origins and
// pinches. The final edge must close the same directed loop.
fn order_horizon(raw: &[RimEdge], ordered: &mut [RimEdge]) -> bool {
    if raw.len() < 3 || raw.len() > ordered.len() {
        return false;
    }
    let mut outgoing = [None; MAX_POINTS];
    for &edge in raw {
        if outgoing[edge.0 as usize].replace(edge).is_some() {
            return false;
        }
    }
    let mut at = raw[0].0;
    for slot in &mut ordered[..raw.len()] {
        let Some(edge) = outgoing[at as usize].take() else {
            return false;
        };
        *slot = edge;
        at = edge.1;
    }
    at == raw[0].0
}
fn epa(pair: &Pair<'_>, s: Simplex) -> EpaOutcome {
    let Some(initial) = seed(pair, s) else {
        return EpaOutcome::Failed;
    };
    let mut v = [Vertex::default(); MAX_POINTS];
    v[..4].copy_from_slice(&initial);
    let inside = initial.iter().fold(Vec3::ZERO, |p, x| p + x.p) * 0.25;
    let mut faces = [Face::default(); MAX_FACES];
    let mut heap = FaceHeap {
        ids: [0; MAX_FACES],
        len: 0,
    };
    let mut count = 4usize;
    for (i, ids) in [[0, 1, 2], [0, 2, 3], [0, 3, 1], [1, 3, 2]]
        .into_iter()
        .enumerate()
    {
        let Some(f) = Face::build(&v, ids, inside) else {
            return EpaOutcome::Failed;
        };
        if f.d < -1.0e-5 {
            return EpaOutcome::Failed;
        }
        faces[i] = f;
    }
    // Wire the 6 twin-edge pairs of the initial tetrahedron by matching directed edges.
    for f1 in 0..4 {
        for e1 in 0..3 {
            let u1 = faces[f1].ids[e1];
            let v1 = faces[f1].ids[(e1 + 1) % 3];
            for f2 in (f1 + 1)..4 {
                for e2 in 0..3 {
                    let u2 = faces[f2].ids[e2];
                    let v2 = faces[f2].ids[(e2 + 1) % 3];
                    if u1 == v2 && v1 == u2 {
                        link_faces(&mut faces, f1, e1, f2, e2);
                    }
                }
            }
        }
    }
    let mut upper = f32::INFINITY;
    let mut last_good: Option<(Vec3, Vertex)> = None;
    let mut enclosed = false;
    for i in 4..=MAX_POINTS {
        // A boundary seed may require several support queries before all
        // faces enclose the origin. Charge them against the same vertex cap.
        let boundary = if enclosed {
            None
        } else {
            (0..count)
                .filter(|&j| !faces[j].removed && faces[j].d <= 0.)
                .min_by(|&a, &b| faces[a].d.total_cmp(&faces[b].d))
        };
        if !enclosed && boundary.is_none() {
            enclosed = true;
            for id in 0..count {
                heap.push(&faces, id);
            }
        }
        let Some(face_idx) = boundary.or_else(|| heap.pop(&faces)) else {
            return last_good.map_or(EpaOutcome::Failed, |(n, w)| EpaOutcome::Hit(n, w));
        };
        let face = faces[face_idx];
        let current = (face.n, face.witness(&v));
        if enclosed {
            last_good = Some(current);
        }
        let finish_or_fail = |good: Option<(Vec3, Vertex)>| {
            good.map_or(EpaOutcome::Failed, |(n, w)| EpaOutcome::Hit(n, w))
        };
        let Some(next) = pair.sample(face.n) else {
            return finish_or_fail(last_good);
        };
        let height = wide(face.n).dot(wide(next.p)) as f32;
        // Jolt separating-axis exit: if support along outward normal is negative, cores don't overlap.
        if height < -1.0e-6 {
            return EpaOutcome::Separated;
        }
        upper = min_f32(upper, height);
        if i == MAX_POINTS {
            if let Some((n, w)) = refine_depth(pair, s, max_f32(0.0, face.d), upper) {
                return EpaOutcome::Hit(n, w);
            }
            return finish_or_fail(last_good);
        }
        let face_d = max_f32(0.0, face.d);
        if height - face_d <= 1.0e-6 * max_f32(1.0, face_d) {
            return EpaOutcome::Hit(current.0, current.1);
        }
        if v[..i].iter().any(|x| x.p == next.p) {
            return finish_or_fail(last_good);
        }

        // Classify every live face before extracting the boundary. The
        // wide local determinant avoids cancellation in rounded offsets.
        let mut visible = [false; MAX_FACES];
        for (j, f) in faces[..count].iter().enumerate() {
            if f.removed {
                continue;
            }
            let [a, b, c] = f.ids.map(|idx| wide(v[idx as usize].p));
            visible[j] = j == face_idx || (b - a).cross(c - a).dot(wide(next.p) - a) > 0.;
        }
        let mut raw = [(0, 0, 0, 0); MAX_HORIZON];
        let mut raw_len = 0;
        for (j, f) in faces[..count].iter().enumerate() {
            if !visible[j] {
                continue;
            }
            for e in 0..3 {
                let nb = f.adj[e] as usize;
                let side = f.adj_edge[e] as usize;
                let (a, b) = (f.ids[e], f.ids[(e + 1) % 3]);
                if nb >= count
                    || faces[nb].removed
                    || faces[nb].adj[side] as usize != j
                    || faces[nb].ids[side] != b
                    || faces[nb].ids[(side + 1) % 3] != a
                {
                    return EpaOutcome::Failed;
                }
                if visible[nb] {
                    continue;
                }
                if raw_len == MAX_HORIZON {
                    return EpaOutcome::Failed;
                }
                raw[raw_len] = (a, b, nb as u16, side as u8);
                raw_len += 1;
            }
        }
        let mut ordered = [(0, 0, 0, 0); MAX_HORIZON];
        if count + raw_len > MAX_FACES || !order_horizon(&raw[..raw_len], &mut ordered) {
            return last_good.map_or(EpaOutcome::Failed, |(n, w)| EpaOutcome::Hit(n, w));
        }

        // Stage all new faces before mutating the polytope; abort cleanly on degeneracy or defect.
        v[i] = next;
        let mut staged = [Face::default(); MAX_HORIZON];
        let mut has_defect = false;
        let mut all_built = true;
        for k in 0..raw_len {
            let (a, b, _, _) = ordered[k];
            let Some(f) = Face::build(&v, [a as usize, b as usize, i], inside) else {
                all_built = false;
                break;
            };
            // Verify orientation matches horizon `(a -> b -> i)` and origin is not in front.
            if f.ids[0] != a || f.ids[1] != b || (enclosed && f.d <= 0.) || f.d < -1.0e-5 {
                has_defect = true;
                break;
            }
            staged[k] = f;
        }
        if !all_built {
            return finish_or_fail(last_good);
        }
        if has_defect {
            // Jolt defect verification: confirm normal is not 180-deg inverted.
            if let Some(opp) = pair.sample(-face.n) {
                let opp_dot = wide(-face.n).dot(wide(opp.p)) as f32;
                if opp_dot < height && opp_dot >= 0.0 {
                    // Use the shallower opposite-side plane via collinear witnesses.
                    if let Some((sn, sw)) = support_depth(pair, s) {
                        return EpaOutcome::Hit(sn, sw);
                    }
                }
            }
            return finish_or_fail(last_good);
        }

        // Commit: mark removed faces, append new faces, and stitch all base + radial twin edges.
        for (f, &remove) in faces[..count].iter_mut().zip(&visible) {
            f.removed |= remove;
        }
        let base_idx = count;
        faces[base_idx..(base_idx + raw_len)].copy_from_slice(&staged[..raw_len]);
        count += raw_len;
        for (k, &(_, _, out_face, out_edge)) in ordered.iter().enumerate().take(raw_len) {
            let cur_f = base_idx + k;
            if enclosed {
                heap.push(&faces, cur_f);
            }
            let next_f = base_idx + (k + 1) % raw_len;
            // Edge 0 of cur_f is (a -> b), opposite out_edge of out_face.
            link_faces(&mut faces, cur_f, 0, out_face as usize, out_edge as usize);
            // Edge 1 of cur_f is (b -> i), opposite edge 2 (i -> b) of next_f.
            link_faces(&mut faces, cur_f, 1, next_f, 2);
        }
    }
    last_good.map_or(EpaOutcome::Failed, |(n, w)| EpaOutcome::Hit(n, w))
}
/// Generates a single A-to-B contact. Separated cores use GJK witnesses and margins directly.
/// Intersecting cores expand a closed polytope with at most 64 support vertices.
pub fn collide_convex_gjk_epa(
    a: &dyn ConvexSupport3d,
    ta: Transform3,
    b: &dyn ConvexSupport3d,
    tb: Transform3,
    speculative_distance: f32,
) -> Manifold3d {
    collide_supports(
        &InflatedSupport {
            inner: ShapeSupport::Custom(a),
            extra: 0.,
        },
        ta,
        &ShapeSupport::Custom(b),
        tb,
        speculative_distance,
    )
}
pub(crate) fn collide_supports(
    a: &InflatedSupport<'_>,
    ta: Transform3,
    b: &ShapeSupport<'_>,
    tb: Transform3,
    speculative_distance: f32,
) -> Manifold3d {
    let pair = Pair {
        a: a.inner,
        ta,
        b: *b,
        tb,
    };
    let mut m = Manifold3d::default();
    if !speculative_distance.is_finite() || speculative_distance < 0.0 {
        return m;
    }
    let Some((simplex, closest)) = pair.gjk() else {
        return m;
    };
    let (n, v) = if closest.p != Vec3::ZERO {
        (unit_or(-closest.p, Vec3::X), closest)
    } else {
        match epa(&pair, simplex) {
            EpaOutcome::Hit(n, v) => (n, v),
            EpaOutcome::Separated => return m,
            EpaOutcome::Failed => {
                let Some(hit) = support_depth(&pair, simplex) else {
                    return m;
                };
                hit
            }
        }
    };
    m.normal = n.flush_subnormal();
    let (a_tf, b_tf) = crate::relative_pair(ta, tb);
    m.add(
        a_tf,
        b_tf,
        v.a + n * a.radius(),
        v.b - n * b.radius(),
        FeatureId3d::new(8, 0, 0, false),
        speculative_distance,
    );
    m.translated(ta.p)
}
#[cfg(test)]
mod tests {
    use super::*;
    use baryx_foundation::math::{Aabb3, abs_f32};
    #[test]
    fn box_support_selects_corners_including_zero_components() {
        let b = Box3d::try_new(Vec3::new(1., 2., 3.)).unwrap();
        for x in [-1., 0., 1.] {
            for y in [-1., 0., 1.] {
                for z in [-1., 0., 1.] {
                    let d = Vec3::new(x, y, z);
                    let v = b.support(d);
                    assert_eq!(v.abs(), b.half_extents);
                    assert_eq!(v.dot(d), b.half_extents.dot(d.abs()));
                }
            }
        }
    }
    #[test]
    fn hull_adapter_keeps_requested_backend() {
        let hull = alloc::sync::Arc::new(ConvexHull3d::from_box(Vec3::splat(1.0)).unwrap());
        let shape = Shape3d::ConvexHull(hull.clone());
        for mode in [SimdMode::Scalar4, SimdMode::Wide4, SimdMode::Auto] {
            let adapter = convex(&shape, mode).unwrap();
            assert!(matches!(adapter,ShapeSupport::Hull(_,selected) if selected==mode));
            for d in [Vec3::Y, Vec3::new(-0.1, 0.7, 0.4)] {
                assert_eq!(adapter.support(d), hull.support_vertex_simd(d, mode).1);
            }
        }
    }
    #[test]
    fn slender_core_seeds_epa_with_an_interior_tetrahedron() {
        let c = Cylinder3d::try_new(1000.0, 0.1).unwrap();
        let t = Transform3::default();
        let pair = Pair {
            a: ShapeSupport::Cylinder(&c),
            b: ShapeSupport::Cylinder(&c),
            ta: t,
            tb: t,
        };
        let (simplex, _) = pair.gjk().unwrap();
        let tet = seed(&pair, simplex).unwrap();
        assert!(
            tetra_weights(tet.map(|v| v.p))
                .unwrap()
                .iter()
                .all(|&w| w > 0.0)
        );
        let (n, v) = support_depth(&pair, simplex).unwrap();
        assert!((v.p.dot(n) - 0.2).abs() < 1.0e-6);
    }
    #[test]
    fn cylinder_face_barrel_and_separated_witnesses() {
        let c = Cylinder3d::try_new(1.0, 1.0).unwrap();
        let a = Transform3::default();
        for axis in [Vec3::Y, Vec3::X, Vec3::Z, Vec3::new(0.6, 0.0, 0.8)] {
            let mut b = Transform3 { p: axis * 3.0, ..a };
            assert!(abs_f32(distance(&c, a, &c, b) - 1.0) < 1.0e-5);
            let (x, y) = closest_points(&c, a, &c, b).unwrap();
            assert!((x - axis).length() < 1.0e-5 && (y - axis * 2.0).length() < 1.0e-5);
            assert_eq!(collide_convex_gjk_epa(&c, a, &c, b, 0.0).point_count, 0);
            b.p = axis * 1.75;
            let m = collide_convex_gjk_epa(&c, a, &c, b, 0.0);
            assert_eq!(m.point_count, 1, "{axis:?} {m:?}");
            assert!(m.normal.dot(axis) > 0.9999, "{m:?}");
            assert!(abs_f32(m.points[0].separation + 0.25) < 1.0e-4, "{m:?}");
            let ball = Sphere3d::try_new(1.0).unwrap();
            let m = collide_convex_gjk_epa(&c, a, &ball, b, 0.0);
            assert_eq!(m.point_count, 1);
            assert!(m.normal.dot(axis) > 0.9999);
            assert!(abs_f32(m.points[0].separation + 0.25) < 1.0e-5)
        }
    }
    struct Ball;
    impl CustomConvexShape3d for Ball {
        fn support(&self, _: Vec3) -> Vec3 {
            Vec3::ZERO
        }
        fn radius(&self) -> f32 {
            0.5
        }
        fn compute_aabb(&self, tf: Transform3) -> Aabb3 {
            Aabb3::new(tf.p - Vec3::splat(0.5), tf.p + Vec3::splat(0.5))
        }
    }
    #[test]
    fn custom_margin_contacts_and_speculative_cutoff() {
        let s: &dyn CustomConvexShape3d = &Ball;
        let a = Transform3::default();
        let b = Transform3 {
            p: Vec3::Y * 1.125,
            ..a
        };
        assert_eq!(distance(&s, a, &s, b), 0.125);
        assert_eq!(collide_convex_gjk_epa(&s, a, &s, b, 0.124).point_count, 0);
        let m = collide_convex_gjk_epa(&s, a, &s, b, 0.125);
        assert_eq!(m.normal, Vec3::Y);
        assert_eq!(m.points()[0].separation, 0.125)
    }
}
#[cfg(test)]
mod depth_tests {
    use super::*;
    use baryx_foundation::math::{abs_f32, sin_cos, sqrt_f32};
    #[test]
    fn cylinder_against_offset_cylinder_and_box_matches_analytic_depth() {
        let c = Cylinder3d::try_new(0.8, 0.6).unwrap();
        let t = Transform3::default();
        let cube = Box3d::try_new(Vec3::splat(0.5)).unwrap();
        for i in 0..512 {
            let (s, u) = sin_cos(i as f32 * 1.421);
            let (x, y) = sin_cos(i as f32 * 0.783);
            let p = Vec3::new(s * (1.0 + 0.38 * x), y * 1.4, u * (1.0 + 0.38 * x));
            let tb = Transform3 { p, ..t };
            let dx = abs_f32(p.x) - 0.5;
            let dz = abs_f32(p.z) - 0.5;
            let planar = if dx > 0.0 && dz > 0.0 {
                sqrt_f32(dx * dx + dz * dz)
            } else {
                max_f32(dx, dz)
            };
            let radial = sqrt_f32(p.x * p.x + p.z * p.z);
            let cases: [(&dyn ConvexSupport3d, f32); 2] = [
                (&c, max_f32(radial - 1.2, abs_f32(p.y) - 1.6)),
                (&cube, max_f32(planar - 0.6, abs_f32(p.y) - 1.3)),
            ];
            for (b, expected) in cases {
                let m = collide_convex_gjk_epa(&c, t, b, tb, 0.0);
                assert_eq!(
                    m.point_count > 0,
                    expected <= 0.0,
                    "{i} {p:?} {expected} {m:?}"
                );
                if expected < 0.0 {
                    assert!(
                        abs_f32(m.points[0].separation - expected) < 0.0003,
                        "{i} {p:?} {expected} {m:?}"
                    );
                }
            }
        }
    }

    #[test]
    fn heap_excludes_faces_with_an_exterior_origin_projection() {
        let v = [
            Vec3::new(-1., -1., 1.),
            Vec3::new(1., -1., 1.),
            Vec3::new(0., 2., 1.),
            Vec3::new(2., 2., 1.),
        ]
        .map(|p| Vertex {
            p,
            ..Default::default()
        });
        let f = [[0, 1, 2], [1, 3, 2]].map(|ids| Face::build(&v, ids, Vec3::ZERO).unwrap());
        let mut heap = FaceHeap {
            ids: [0; MAX_FACES],
            len: 0,
        };
        heap.push(&f, 1);
        heap.push(&f, 0);
        assert_eq!(heap.pop(&f), Some(0));
        assert_eq!(heap.pop(&f), None);
    }
    #[test]
    fn coplanar_horizon_rejects_islands_and_pinched_cycles() {
        let mut out = [(0, 0, 0, 0); 6];
        let mut edges = [
            (0, 1, 0, 0),
            (2, 0, 0, 0),
            (1, 2, 0, 0),
            (3, 4, 0, 0),
            (4, 5, 0, 0),
            (5, 3, 0, 0),
        ];
        assert!(order_horizon(&edges[..3], &mut out));
        assert!(!order_horizon(&edges, &mut out));
        edges[3].0 = 1;
        edges[5].1 = 1;
        assert!(!order_horizon(&edges, &mut out));
    }

    #[test]
    fn boundary_seed_expands_to_enclose_the_origin_before_depth_search() {
        let b = Box3d::try_new(Vec3::splat(1.)).unwrap();
        let pair = Pair {
            a: ShapeSupport::Box(&b),
            b: ShapeSupport::Box(&b),
            ta: Transform3::IDENTITY,
            tb: Transform3::IDENTITY,
        };
        let v = [Vec3::X, -Vec3::X, Vec3::Y, Vec3::Z].map(|n| pair.sample(n).unwrap());
        let simplex = Simplex { v, n: 4 };
        let EpaOutcome::Hit(n, w) = epa(&pair, simplex) else {
            panic!("missing penetration");
        };
        assert!((n.dot(w.p) - 2.).abs() < 1e-5);
    }

    struct StallOnBoundaryFace;
    impl ConvexSupport3d for StallOnBoundaryFace {
        fn support(&self, d: Vec3) -> Vec3 {
            // Return NaN along the unenclosed boundary normal (-Y) so EPA exits early
            // before any face encloses the origin, proving it returns Failed rather than
            // a bogus zero-depth Hit from the boundary face.
            if d.y < -0.5 {
                return Vec3::splat(f32::NAN);
            }
            Vec3::new(
                if d.x >= 0.0 { 1.0 } else { -1.0 },
                if d.y >= 0.0 { 1.0 } else { -1.0 },
                if d.z >= 0.0 { 1.0 } else { -1.0 },
            )
        }
        fn radius(&self) -> f32 {
            0.0
        }
    }

    #[test]
    fn unenclosed_epa_early_exit_returns_failed_instead_of_zero_depth_hit() {
        let s: &dyn ConvexSupport3d = &StallOnBoundaryFace;
        let b = Box3d::try_new(Vec3::ONE).unwrap();
        let pair = Pair {
            a: ShapeSupport::Custom(s),
            b: ShapeSupport::Box(&b),
            ta: Transform3::IDENTITY,
            tb: Transform3::IDENTITY,
        };
        // Seed a boundary tetrahedron whose bottom face contains the origin (y = 0, outward normal -Y).
        let v = [
            Vec3::new(2.0, 0.0, 0.0),
            Vec3::new(-2.0, 0.0, 2.0),
            Vec3::new(-2.0, 0.0, -2.0),
            Vec3::new(0.0, 2.0, 0.0),
        ]
        .map(|p| Vertex {
            p,
            ..Default::default()
        });
        let simplex = Simplex { v, n: 4 };
        assert!(matches!(epa(&pair, simplex), EpaOutcome::Failed));
    }
}
