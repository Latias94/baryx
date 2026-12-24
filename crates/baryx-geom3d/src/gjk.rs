//! Support-mapped core distance and bounded expanding polytope contacts.
use crate::{
    Box3d, Capsule3d, ConvexHull3d, CustomConvexShape3d, Cylinder3d, FeatureId3d, Manifold3d,
    Shape3d, Sphere3d, perpendicular,
    precision::{Vector64, wide},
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
        Vec3::new(signed(h.x, d.x), signed(h.y, d.y), signed(h.z, d.z))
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
pub(crate) enum ShapeSupport<'a> {
    Primitive(&'a dyn ConvexSupport3d),
    // Strip the common ball before iteration. Equal radii reduce to the
    // ordinary segment core, retaining an analytic gap near tangency.
    Taper(&'a crate::TaperedCapsule3d, f32),
    Hull(&'a ConvexHull3d, SimdMode),
}
impl ConvexSupport3d for ShapeSupport<'_> {
    fn support(&self, d: Vec3) -> Vec3 {
        match self {
            Self::Primitive(p) => p.support(d),
            Self::Taper(c, r) => c.support_core(d, *r),
            Self::Hull(h, mode) => h.support_vertex_simd(d, *mode).1,
        }
    }
    fn radius(&self) -> f32 {
        match self {
            Self::Primitive(p) => p.radius(),
            Self::Taper(_, r) => *r,
            Self::Hull(h, _) => h.radius(),
        }
    }
}
pub(crate) fn convex(s: &Shape3d, mode: SimdMode) -> Option<ShapeSupport<'_>> {
    Some(ShapeSupport::Primitive(match s {
        Shape3d::HalfSpace(_) => return None,
        Shape3d::TaperedCapsule(x) => {
            return Some(ShapeSupport::Taper(x, min_f32(x.radius_a, x.radius_b)));
        }
        Shape3d::Sphere(x) => x,
        Shape3d::Capsule(x) => x,
        Shape3d::Box(x) => x,
        Shape3d::Cylinder(x) => x,
        Shape3d::ConvexHull(x) => return Some(ShapeSupport::Hull(x, mode)),
        Shape3d::Scaled(s) => return convex(s.shape(), mode),
        Shape3d::HeightField(_) | Shape3d::Voxels(_) | Shape3d::TriMesh(_) => return None,
    }))
}

// The Minkowski difference and both witnesses share A's translated world frame.
#[derive(Clone, Copy, Default)]
struct Vertex {
    p: Vec3,
    a: Vec3,
    b: Vec3,
}
struct Pair<'a> {
    a: &'a dyn ConvexSupport3d,
    ta: Transform3,
    b: &'a dyn ConvexSupport3d,
    tb: Transform3,
}
impl Pair<'_> {
    fn sample(&self, n: Vec3) -> Option<Vertex> {
        let a = self.ta.q.rotate(self.a.support(self.ta.q.inv_rotate(n)));
        let b =
            (self.tb.p - self.ta.p) + self.tb.q.rotate(self.b.support(self.tb.q.inv_rotate(-n)));
        let p = a - b;
        p.is_finite().then_some(Vertex { p, a, b })
    }
    fn gjk(&self) -> Option<(Simplex, Vertex)> {
        if !valid_tf(self.ta) || !valid_tf(self.tb) || !self.a.is_valid() || !self.b.is_valid() {
            return None;
        }
        let start = self.sample(unit_or(self.tb.p - self.ta.p, Vec3::X))?;
        let mut simplex = Simplex {
            v: [start; 4],
            n: 1,
        };
        let mut closest = start;
        for _ in 0..40 {
            let v = wide(closest.p);
            let d2 = v.norm2();
            let scale2 = simplex.v[..simplex.n]
                .iter()
                .map(|s| wide(s.p).norm2())
                .fold(0.0, max_f64);
            let tol2 = (32.0 * f64::EPSILON) * (32.0 * f64::EPSILON) * scale2;
            if d2 <= tol2 || simplex.n == 4 {
                closest.p = Vec3::ZERO;
                break;
            }
            let next = self.sample(-closest.p)?;
            // A repeated support only proves separation when the supporting
            // plane has a positive minimum projection along the closest vector.
            let lower = v.dot(wide(next.p));
            if lower > tol2 && d2 - lower <= 1.0e-6 * d2 {
                break;
            }
            if simplex.v[..simplex.n].iter().any(|s| s.p == next.p) {
                if lower <= tol2 {
                    closest.p = Vec3::ZERO;
                }
                break;
            }
            simplex.v[simplex.n] = next;
            simplex.n += 1;
            closest = simplex.reduce();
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
    let (u, v, w) = (b.sub(a), c.sub(a), d.sub(a));
    let det = u.dot(v.cross(w));
    // Normalize by the individual edge lengths. A long axis alone says
    // nothing about coplanarity. Compute each signed sub-volume directly.
    let eps = 32.0 * f64::EPSILON;
    if det * det <= eps * eps * u.norm2() * v.norm2() * w.norm2() {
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
        let mut best_d2 = wide(best.p).norm2();
        let mut kept = *self;
        kept.n = 1;
        for mask in 1..(1 << self.n) {
            let mut sub = Self::default();
            for (i, &vertex) in self.v[..self.n].iter().enumerate() {
                if mask & (1 << i) != 0 {
                    sub.v[sub.n] = vertex;
                    sub.n += 1
                }
            }
            let p = sub.v.map(|v| v.p);
            let [a, b, c, _] = p.map(wide);
            let u = b.sub(a);
            let v = c.sub(a);
            let (p, weights) = match sub.n {
                1 => (a, [1.0, 0.0, 0.0, 0.0]),
                2 => {
                    let t = -a.dot(u) / u.norm2();
                    // Project perpendicular to the line directly: summing nearly
                    // cancelling endpoints can leave a spurious axial component.
                    (
                        u.cross(a.cross(u)).scale(1.0 / u.norm2()),
                        [1.0 - t, t, 0.0, 0.0],
                    )
                }
                3 => {
                    let n = u.cross(v);
                    let d = n.norm2();
                    let x = v.cross(a).dot(n) / d;
                    let y = a.cross(u).dot(n) / d;
                    (n.scale(n.dot(a) / d), [1.0 - x - y, x, y, 0.0])
                }
                _ => {
                    let Some(w) = tetra_weights(p) else { continue };
                    (DVec3::ZERO, w)
                }
            };
            if weights.iter().any(|&w| w < 0.0 || !w.is_finite()) {
                continue;
            }
            let interpolate = |field: fn(&Vertex) -> Vec3| {
                sub.v
                    .iter()
                    .zip(weights)
                    .take(sub.n)
                    .fold(DVec3::ZERO, |sum, (s, w)| sum.add(wide(field(s)).scale(w)))
            };
            if p.norm2() < best_d2 {
                best_d2 = p.norm2();
                best = Vertex {
                    p: p.narrow(),
                    a: interpolate(|s| s.a).narrow(),
                    b: interpolate(|s| s.b).narrow(),
                };
                kept = sub
            }
        }
        *self = kept;
        best
    }
}
// Preserve the simplex separation vector before subtracting rounded witnesses.
// All three vectors use A's translated frame. Margins are handled by the cast.
pub(crate) fn cast_core(
    a: &dyn ConvexSupport3d,
    ta: Transform3,
    b: &dyn ConvexSupport3d,
    tb: Transform3,
) -> Option<(Vec3, Vec3, Vec3)> {
    let (_, v) = Pair { a, ta, b, tb }.gjk()?;
    Some((v.p, v.a, v.b))
}
/// Returns closest world witnesses, coincident on overlap. Invalid support data yields no pair.
pub fn closest_points(
    a: &dyn ConvexSupport3d,
    ta: Transform3,
    b: &dyn ConvexSupport3d,
    tb: Transform3,
) -> Option<(Vec3, Vec3)> {
    let (_, v) = Pair { a, ta, b, tb }.gjk()?;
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
    Pair { a, ta, b, tb }.gjk().map_or(f32::INFINITY, |(_, v)| {
        max_f32(0.0, v.p.length() - a.radius() - b.radius())
    })
}

const MAX_POINTS: usize = 64;
#[derive(Clone, Copy, Default)]
struct Face {
    ids: [usize; 3],
    n: Vec3,
    d: f32,
}
impl Face {
    fn build(v: &[Vertex], mut ids: [usize; 3], inside: Vec3) -> Option<Self> {
        let [a, b, c] = ids.map(|i| v[i].p);
        let mut n = wide(b).sub(wide(a)).cross(wide(c).sub(wide(a))).unit();
        if n == Vec3::ZERO {
            return None;
        }
        if wide(n).dot(wide(inside).sub(wide(a))) > 0.0 {
            n = -n;
            ids.swap(0, 1)
        }
        Some(Self {
            ids,
            n,
            d: wide(n).dot(wide(a)) as f32,
        })
    }
    fn witness(self, v: &[Vertex]) -> Vertex {
        let [a, b, c] = self.ids.map(|i| v[i]);
        Simplex {
            v: [a, b, c, a],
            n: 3,
        }
        .reduce()
    }
}
// Complete a line/triangle simplex with orthogonal supports. Prefer an interior tetrahedron
// over one with the origin exactly on a face, as in coaxial cylinder contacts.
fn seed(pair: &Pair<'_>, s: Simplex) -> Option<[Vertex; 4]> {
    if s.n == 4 {
        return Some(s.v);
    }
    let mut candidates = [Vertex::default(); 16];
    candidates[..s.n].copy_from_slice(&s.v[..s.n]);
    let mut count = s.n;
    let [axis, u, w] = s.basis();
    for dir in [
        u,
        -u,
        w,
        -w,
        axis,
        -axis,
        u + w - axis,
        -u + w - axis,
        -w - axis,
    ] {
        let p = pair.sample(dir)?;
        if candidates[..count].iter().any(|x| x.p == p.p) {
            continue;
        }
        candidates[count] = p;
        count += 1;
    }
    let mut best = None;
    let mut score = 0.0;
    for i in 0..count {
        for j in 0..i {
            for k in 0..j {
                for l in 0..k {
                    let tet = [i, j, k, l].map(|x| candidates[x]);
                    if let Some(weights) = tetra_weights(tet.map(|x| x.p)) {
                        let min = weights.into_iter().fold(1.0, min_f64);
                        if min > score || (best.is_none() && min == 0.0) {
                            score = min;
                            best = Some(tet);
                            if min > 0.01 {
                                return best;
                            }
                        }
                    }
                }
            }
        }
    }
    best
}
// For lower-dimensional cores or an ill-conditioned seed, bound penetration
// by the shallowest sampled support plane. A simplex normal also covers
// oblique planar cores, where the core depth should be exactly zero.
fn support_depth(pair: &Pair<'_>, s: Simplex) -> Option<(Vec3, Vertex)> {
    let [line, normal, side] = s.basis();
    let mut best = None;
    let mut depth = f32::INFINITY;
    for axis in [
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
            let d = n.dot(v.p);
            if d < depth {
                depth = d;
                best = Some((n, v));
            }
        }
    }
    best
}
// Smooth, symmetric cores can exhaust the budget approximating a circle by
// chords. Use a tighter support plane only if moving B to it actually brings
// the witnesses into coincidence. The shifted query never recurses into EPA.
fn refine_depth(pair: &Pair<'_>, s: Simplex, lower: f32, upper: f32) -> Option<(Vec3, Vertex)> {
    let (n, sample) = support_depth(pair, s)?;
    let depth = n.dot(sample.p);
    if !(lower..=upper).contains(&depth) {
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
fn epa(pair: &Pair<'_>, s: Simplex) -> Option<(Vec3, Vertex)> {
    let initial = seed(pair, s)?;
    let mut v = [Vertex::default(); MAX_POINTS];
    v[..4].copy_from_slice(&initial);
    let inside = initial.iter().fold(Vec3::ZERO, |p, x| p + x.p) * 0.25;
    let mut faces = [Face::default(); 2 * MAX_POINTS];
    let mut count = 4;
    for (i, ids) in [[0, 1, 2], [0, 2, 3], [0, 3, 1], [1, 3, 2]]
        .into_iter()
        .enumerate()
    {
        faces[i] = Face::build(&v, ids, inside)?
    }
    let mut upper = f32::INFINITY;
    for i in 4..=MAX_POINTS {
        let mut face = *faces[..count].first()?;
        for &f in &faces[..count] {
            if f.d < face.d {
                face = f
            }
        }
        let next = pair.sample(face.n)?;
        let result = || Some((face.n, face.witness(&v)));
        let height = next.p.dot(face.n);
        upper = min_f32(upper, height);
        if i == MAX_POINTS {
            return refine_depth(pair, s, face.d, upper).or_else(result);
        }
        if height - face.d <= 1.0e-6 * max_f32(1.0, face.d) || v[..i].iter().any(|x| x.p == next.p)
        {
            return result();
        }
        let mut horizon = [(0, 0); MAX_POINTS * 3];
        let mut len = 0;
        let mut kept = 0;
        for j in 0..count {
            let f = faces[j];
            if f.n.dot(next.p) <= f.d {
                faces[kept] = f;
                kept += 1;
                continue;
            }
            let [a, b, c] = f.ids;
            for (x, y) in [(a, b), (b, c), (c, a)] {
                if let Some(k) = horizon[..len].iter().position(|&e| e == (y, x)) {
                    len -= 1;
                    horizon[k] = horizon[len]
                } else {
                    if len == horizon.len() {
                        return result();
                    }
                    horizon[len] = (x, y);
                    len += 1
                }
            }
        }
        if len == 0 || kept + len > faces.len() {
            return result();
        }
        v[i] = next;
        count = kept;
        for &(a, b) in &horizon[..len] {
            if let Some(f) = Face::build(&v, [a, b, i], inside) {
                faces[count] = f;
                count += 1
            }
        }
    }
    None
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
    let pair = Pair { a, ta, b, tb };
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
        let Some(hit) = epa(&pair, simplex).or_else(|| support_depth(&pair, simplex)) else {
            return m;
        };
        hit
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
            a: &c,
            b: &c,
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
}
