//! Support-mapped core distance and bounded expanding polytope contacts.
use crate::{
    Box3d, Capsule3d, ConvexHull3d, CustomConvexShape3d, Cylinder3d, FeatureId3d, Manifold3d,
    Shape3d, Sphere3d, perpendicular, unit_or, valid_tf,
};
use baryx_foundation::{
    math::{Transform3, Vec3, max_f32, min_f32},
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
        self.support_vertex_simd(d, SimdMode::Auto).1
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
pub(crate) fn convex(s: &Shape3d) -> Option<&dyn ConvexSupport3d> {
    Some(match s {
        Shape3d::Sphere(x) => x,
        Shape3d::Capsule(x) => x,
        Shape3d::Box(x) => x,
        Shape3d::Cylinder(x) => x,
        Shape3d::ConvexHull(x) => x.as_ref(),
        Shape3d::TriMesh(_) => return None,
    })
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
            let d2 = closest.p.length_squared();
            if d2 <= 1.0e-12 || simplex.n == 4 {
                break;
            }
            let next = self.sample(-closest.p)?;
            if d2 - next.p.dot(closest.p) <= 1.0e-6 * d2
                || simplex.v[..simplex.n].iter().any(|v| v.p == next.p)
            {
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
fn tetra_weights([a, b, c, d]: [Vec3; 4]) -> Option<[f32; 4]> {
    let (u, v, w) = (b - a, c - a, d - a);
    let det = u.dot(v.cross(w));
    // Near-coplanar support samples (common on a cylinder generator) do not
    // define a reliable inside point for orienting an EPA tetrahedron.
    let scale2 = max_f32(
        u.length_squared(),
        max_f32(v.length_squared(), w.length_squared()),
    );
    if det * det <= 1.0e-12 * scale2 * scale2 * scale2 {
        return None;
    }
    let x = (-a).dot(v.cross(w)) / det;
    let y = u.dot((-a).cross(w)) / det;
    let z = u.dot(v.cross(-a)) / det;
    Some([1.0 - x - y - z, x, y, z])
}
impl Simplex {
    // Project onto each affine subspace. Nonnegative barycentrics select the Voronoi
    // region and give the same interpolation weights for both surface witnesses.
    fn reduce(&mut self) -> Vertex {
        let mut best = self.v[0];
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
            let [a, b, c, _] = p;
            let u = b - a;
            let v = c - a;
            let weights = match sub.n {
                1 => [1.0, 0.0, 0.0, 0.0],
                2 => {
                    let t = -a.dot(u) / u.length_squared();
                    [1.0 - t, t, 0.0, 0.0]
                }
                3 => {
                    let n = u.cross(v);
                    let d = n.length_squared();
                    let x = v.cross(a).dot(n) / d;
                    let y = a.cross(u).dot(n) / d;
                    [1.0 - x - y, x, y, 0.0]
                }
                _ => {
                    let Some(w) = tetra_weights(p) else { continue };
                    w
                }
            };
            if weights.iter().any(|&w| w < 0.0 || !w.is_finite()) {
                continue;
            }
            let mut q = Vertex::default();
            for (s, w) in sub.v.iter().zip(weights) {
                q.a += s.a * w;
                q.b += s.b * w;
                q.p += s.p * w
            }
            if sub.n == 4 {
                q.p = Vec3::ZERO
            }
            if q.p.length_squared() < best.p.length_squared() {
                best = q;
                kept = sub
            }
        }
        *self = kept;
        best
    }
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
        let p = ta.p + v.a + n * min_f32(len, a.radius());
        Some((p, p))
    } else {
        Some((ta.p + v.a + n * a.radius(), ta.p + v.b - n * b.radius()))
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
        let mut n = (b - a).cross(c - a).normalize_or_zero();
        if n == Vec3::ZERO {
            return None;
        }
        if n.dot(inside - a) > 0.0 {
            n = -n;
            ids.swap(0, 1)
        }
        Some(Self {
            ids,
            n,
            d: n.dot(a),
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
    let axis = if s.n > 1 {
        unit_or(s.v[1].p - s.v[0].p, Vec3::X)
    } else {
        Vec3::X
    };
    let u = if s.n == 3 {
        unit_or(axis.cross(s.v[2].p - s.v[0].p), perpendicular(axis))
    } else {
        perpendicular(axis)
    };
    let w = axis.cross(u);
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
    let mut score = -1.0e-6;
    for i in 0..count {
        for j in 0..i {
            for k in 0..j {
                for l in 0..k {
                    let tet = [i, j, k, l].map(|x| candidates[x]);
                    if let Some(weights) = tetra_weights(tet.map(|x| x.p)) {
                        let min = weights.into_iter().fold(1.0, min_f32);
                        if min > score {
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
    for i in 4..=MAX_POINTS {
        let mut face = *faces[..count].first()?;
        for &f in &faces[..count] {
            if f.d < face.d {
                face = f
            }
        }
        let next = pair.sample(face.n)?;
        let result = || Some((face.n, face.witness(&v)));
        if i == MAX_POINTS
            || next.p.dot(face.n) - face.d <= 1.0e-6 * max_f32(1.0, face.d)
            || v[..i].iter().any(|x| x.p == next.p)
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
    let (n, v) = if closest.p.length_squared() > 1.0e-12 {
        (unit_or(-closest.p, Vec3::X), closest)
    } else {
        epa(&pair, simplex).unwrap_or((unit_or(tb.p - ta.p, Vec3::X), closest))
    };
    m.normal = n;
    m.add(
        ta,
        tb,
        ta.p + v.a + n * a.radius(),
        ta.p + v.b - n * b.radius(),
        FeatureId3d::new(8, 0, 0, false),
        speculative_distance,
    );
    m
}
#[cfg(test)]
mod tests {
    use super::*;
    use baryx_foundation::math::{Aabb3, abs_f32};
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
