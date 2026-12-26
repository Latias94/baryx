//! Displaced volume and first moment of convex solids below a plane.
use crate::{
    Shape3d,
    hull::{BOX_FACES, box_vertex},
    precision::{Vector64, atan_tail, wide},
    valid_tf,
};
use baryx_foundation::{
    error::PhysicsError,
    math::{DQuat, DVec3, Transform3, Vec3, abs_f64, clamp_f64, sqrt_f64},
};
use core::f64::consts::PI;

/// Fluid occupies the side where `(x - point) · normal <= 0`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct FluidPlane3d<P = Vec3> {
    /// A point on the free surface, in the same frame as the shape pose.
    pub point: P,
    /// Unit normal pointing out of the fluid.
    pub normal: Vec3,
}

impl<P: Copy + Into<DVec3>> FluidPlane3d<P> {
    /// Checks finiteness and unit length (within 1e-6 in squared length).
    pub fn try_new(point: P, normal: Vec3) -> Result<Self, PhysicsError> {
        if !point.into().is_finite() || !normal.is_finite() {
            return Err(PhysicsError::NonFinite);
        }
        if abs_f64(wide(normal).length_squared() - 1.) > 1e-6 {
            return Err(PhysicsError::InvalidParameter);
        }
        Ok(Self { point, normal })
    }
}

/// Volume in cubic metres and centroid in metres, for uniform displacement.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SubmergedVolume3d {
    /// Volume of the entire solid.
    pub total_volume: f64,
    /// Volume on the fluid side of the plane.
    pub submerged_volume: f64,
    /// Submerged volume divided by total volume.
    pub submerged_fraction: f32,
    /// Centroid of the wet part, or the whole solid's centroid when dry.
    pub center_of_buoyancy: Vec3,
    /// True for the actual solid (including numerical integration of exact
    /// circular slices). False for the polyhedral core of a rounded hull.
    pub exact: bool,
}

/// Clips a solid in shape coordinates and returns its buoyancy center in the
/// input transform's parent frame. No allocation is needed, even for large hulls.
///
/// Rounded hulls exclude their spherical margin from both volumes. Scaled assets
/// use their baked shape. Open and concave surfaces return [PhysicsError::InvalidParameter],
/// as do non-unit normals and malformed rotations.
///
/// Boxes and hulls use signed tetrahedra after half-space clipping. Spheres
/// use the analytic spherical cap. Cylinders, capsules and tapered capsules split at slice
/// tangencies and integrate exact disk segments with bounded, deterministic
/// 16-point Gauss-Legendre refinement. No tessellation is involved.
pub fn submerged_volume_3d(
    shape: &Shape3d,
    tf: Transform3,
    plane_point: Vec3,
    plane_normal: Vec3,
) -> Result<SubmergedVolume3d, PhysicsError> {
    Ok(submerged_volume_and_waterplane_3d(shape, tf, plane_point, plane_normal)?.0)
}

/// Return the displacement and the area of its free-surface cap in m².
pub fn submerged_volume_and_waterplane_3d(
    shape: &Shape3d,
    tf: Transform3,
    plane_point: Vec3,
    plane_normal: Vec3,
) -> Result<(SubmergedVolume3d, f64), PhysicsError> {
    let plane = FluidPlane3d::try_new(plane_point, plane_normal)?;
    if !tf.p.is_finite() || !tf.q.is_finite() {
        return Err(PhysicsError::NonFinite);
    }
    if !valid_tf(tf) {
        return Err(PhysicsError::InvalidParameter);
    }
    let mut waterplane_area = 0.;
    let (total, wet, local_cob, _full_center, exact) = submerged_local_f64(
        shape,
        wide(tf.p),
        Transform3 {
            p: Vec3::ZERO,
            q: tf.q,
        },
        wide(plane.point),
        plane.normal,
        &mut waterplane_area,
    )?;
    let q = DQuat::from_f32(tf.q).normalize_or_identity();
    let center_of_buoyancy = (wide(tf.p) + q * local_cob).narrow();
    if !center_of_buoyancy.is_finite() || !total.is_finite() || !wet.is_finite() || total <= 0. {
        return Err(PhysicsError::NonFinite);
    }
    let submerged_volume = clamp_f64(wet, 0., total);
    Ok((
        SubmergedVolume3d {
            total_volume: total,
            submerged_volume,
            submerged_fraction: (submerged_volume / total) as f32,
            center_of_buoyancy,
            exact,
        },
        waterplane_area,
    ))
}

/// Clips a solid at world pose `(origin + rel_tf.p, rel_tf.q)` against an `f64` fluid plane and
/// returns [`SubmergedVolume3d`] with `center_of_buoyancy` expressed **relative to `origin`**
/// in world orientation (`world_cob - origin`).
///
/// Shifting the plane in `f64` avoids `f32` cancellation far from the world origin (e.g.
/// `x = 1_000_000 m`) so callers can compute exact moment arms `relative_cob - rot * local_com`,
/// and performs an `f64` bounding-sphere early-out so extremely distant dry/immersed planes
/// (e.g. `1e39 m`) resolve cleanly without `f32` overflow.
pub fn submerged_volume_relative_3d(
    shape: &Shape3d,
    origin: DVec3,
    rel_tf: Transform3,
    plane_point: DVec3,
    plane_normal: Vec3,
) -> Result<SubmergedVolume3d, PhysicsError> {
    Ok(submerged_volume_and_waterplane_relative_3d(
        shape,
        origin,
        rel_tf,
        plane_point,
        plane_normal,
    )?
    .0)
}

/// Like [submerged_volume_relative_3d], returning the waterplane area in m²
/// alongside displacement. Dry and fully immersed solids have zero cut area.
pub fn submerged_volume_and_waterplane_relative_3d(
    shape: &Shape3d,
    origin: DVec3,
    rel_tf: Transform3,
    plane_point: DVec3,
    plane_normal: Vec3,
) -> Result<(SubmergedVolume3d, f64), PhysicsError> {
    let mut waterplane_area = 0.;
    let (total, wet, rel_cob, _full_rel, exact) = measure_relative(
        shape,
        origin,
        rel_tf,
        plane_point,
        plane_normal,
        &mut waterplane_area,
    )?;
    let center_of_buoyancy = rel_cob.narrow();
    if !center_of_buoyancy.is_finite() || !total.is_finite() || !wet.is_finite() || total <= 0. {
        return Err(PhysicsError::NonFinite);
    }
    let submerged_volume = clamp_f64(wet, 0., total);
    Ok((
        SubmergedVolume3d {
            total_volume: total,
            submerged_volume,
            submerged_fraction: (submerged_volume / total) as f32,
            center_of_buoyancy,
            exact,
        },
        waterplane_area,
    ))
}

/// Internal `f64` relative submerged-volume kernel returning
/// `(total_volume, submerged_volume, cob_rel_f64, full_centroid_rel_f64, exact)`.
pub(crate) fn submerged_relative_f64(
    shape: &Shape3d,
    origin: DVec3,
    rel_tf: Transform3,
    plane_point: DVec3,
    plane_normal: Vec3,
) -> Result<(f64, f64, DVec3, DVec3, bool), PhysicsError> {
    measure_relative(shape, origin, rel_tf, plane_point, plane_normal, &mut 0.)
}

fn measure_relative(
    shape: &Shape3d,
    origin: DVec3,
    rel_tf: Transform3,
    plane_point: DVec3,
    plane_normal: Vec3,
    area: &mut f64,
) -> Result<(f64, f64, DVec3, DVec3, bool), PhysicsError> {
    let plane = FluidPlane3d::try_new(plane_point, plane_normal)?;
    if !origin.is_finite() || !rel_tf.p.is_finite() || !rel_tf.q.is_finite() {
        return Err(PhysicsError::NonFinite);
    }
    if !valid_tf(rel_tf) {
        return Err(PhysicsError::InvalidParameter);
    }
    let (total, wet, local_cob, local_full, exact) =
        submerged_local_f64(shape, origin, rel_tf, plane.point, plane.normal, area)?;
    let q = DQuat::from_f32(rel_tf.q).normalize_or_identity();
    let p = wide(rel_tf.p);
    let rel_cob = p + q * local_cob;
    let rel_full = p + q * local_full;
    if !rel_cob.is_finite() || !rel_full.is_finite() || !total.is_finite() || !wet.is_finite() {
        return Err(PhysicsError::NonFinite);
    }
    Ok((total, clamp_f64(wet, 0., total), rel_cob, rel_full, exact))
}

fn plane_signed_offset_f64(normal: DVec3, plane_point: DVec3, origin: DVec3, rel_p: Vec3) -> f64 {
    let mut d = 0.0;
    if normal.x != 0.0 {
        d += normal.x * ((plane_point.x - origin.x) - f64::from(rel_p.x));
    }
    if normal.y != 0.0 {
        d += normal.y * ((plane_point.y - origin.y) - f64::from(rel_p.y));
    }
    if normal.z != 0.0 {
        d += normal.z * ((plane_point.z - origin.z) - f64::from(rel_p.z));
    }
    d
}

fn submerged_local_f64(
    shape: &Shape3d,
    origin: DVec3,
    rel_tf: Transform3,
    plane_point: DVec3,
    plane_normal: Vec3,
    area: &mut f64,
) -> Result<(f64, f64, DVec3, DVec3, bool), PhysicsError> {
    let shape = shape.baked();
    shape.validate()?;
    let q = DQuat::from_f32(rel_tf.q).normalize_or_identity();
    let normal = wide(plane_normal).normalize_or_zero();
    let n = (q.conjugate() * normal).normalize_or_zero();
    let d = plane_signed_offset_f64(normal, plane_point, origin, rel_tf.p);
    if d.is_nan() {
        return Err(PhysicsError::NonFinite);
    }
    let exact = !matches!(shape, Shape3d::ConvexHull(h) if h.radius() > 0.);
    let (total, wet, wet_center, full_center) = match shape {
        Shape3d::Box(b) => {
            let (hx, hy, hz) = (
                f64::from(b.half_extents.x),
                f64::from(b.half_extents.y),
                f64::from(b.half_extents.z),
            );
            let total = 8.0 * hx * hy * hz;
            let bound = sqrt_f64(hx * hx + hy * hy + hz * hz);
            if d <= -bound {
                (total, 0.0, DVec3::ZERO, DVec3::ZERO)
            } else if d >= bound {
                (total, total, DVec3::ZERO, DVec3::ZERO)
            } else {
                let vertices =
                    core::array::from_fn::<_, 8, _>(|i| wide(box_vertex(b.half_extents, i)));
                let mut poly = Polyhedron::new(n, d, vertices.iter().copied());
                for face in BOX_FACES {
                    poly.face(face.into_iter().map(|i| vertices[i]));
                }
                *area = poly.area.abs();
                let (t, w, mut c) = poly.finish();
                // Preserve reflection symmetry. A residual transverse moment
                // would seed rotation on an exactly level floating box.
                if n.x == 0. {
                    c.x = 0.;
                }
                if n.y == 0. {
                    c.y = 0.;
                }
                if n.z == 0. {
                    c.z = 0.;
                }
                (t, w, c, DVec3::ZERO)
            }
        }
        Shape3d::ConvexHull(h) => {
            let vertex = |i: u16| wide(h.vertices()[i as usize]);
            let mut poly = Polyhedron::new(n, d, h.vertices().iter().copied().map(wide));
            for face in h.faces() {
                let mut edge = face.first_edge;
                poly.face((0..face.edge_count).map(|_| {
                    let e = h.half_edges()[edge as usize];
                    edge = e.next;
                    vertex(e.origin)
                }));
            }
            let full_c = poly.full.center();
            *area = poly.area.abs();
            let (t, w, c) = poly.finish();
            (t, w, c, full_c)
        }
        Shape3d::Sphere(s) => {
            let center = wide(s.center);
            let r = f64::from(s.radius);
            let total = 4.0 * PI * r * r * r / 3.0;
            let proj = n.dot(center);
            if d <= proj - r {
                (total, 0.0, center, center)
            } else if d >= proj + r {
                (total, total, center, center)
            } else {
                *area = PI * (r - (d - proj)) * (r + (d - proj));
                let (t, w, c) = sphere(center, r, n, d);
                (t, w, c, center)
            }
        }
        Shape3d::TaperedCapsule(c) => {
            if let Some(simple) = c.simple() {
                return submerged_local_f64(
                    &simple,
                    origin,
                    rel_tf,
                    plane_point,
                    plane_normal,
                    area,
                );
            }
            let a = wide(c.a);
            let b = wide(c.b);
            let (ra, rb) = (f64::from(c.radius_a), f64::from(c.radius_b));
            let lo = baryx_foundation::math::min_f64(n.dot(a) - ra, n.dot(b) - rb);
            let hi = baryx_foundation::math::max_f64(n.dot(a) + ra, n.dot(b) + rb);
            let [total, m1, _, _] = c.moments();
            let full_c = a + (b - a).normalize_or_zero() * (m1 / total);
            if d <= lo {
                (total, 0.0, full_c, full_c)
            } else if d >= hi {
                (total, total, full_c, full_c)
            } else {
                let (t, w, wet_c) = tapered(*c, n, d, area);
                (t, w, wet_c, full_c)
            }
        }
        Shape3d::Cylinder(c) => {
            let hh = f64::from(c.half_height);
            let r = f64::from(c.radius);
            let total = 2.0 * PI * r * r * hh;
            let bound = sqrt_f64(hh * hh + r * r);
            if d <= -bound {
                (total, 0.0, DVec3::ZERO, DVec3::ZERO)
            } else if d >= bound {
                (total, total, DVec3::ZERO, DVec3::ZERO)
            } else {
                let (t, w, wet_c) = revolution(DVec3::ZERO, DVec3::Y, hh, r, false, n, d, area);
                (t, w, wet_c, DVec3::ZERO)
            }
        }
        Shape3d::TaperedCylinder(c) => {
            let hh = f64::from(c.half_height);
            let rt = f64::from(c.top_radius);
            let rb = f64::from(c.bottom_radius);
            let total = c.volume();
            let full_c = DVec3::new(0.0, c.center_of_mass_y(), 0.0);
            let cy = n.y;
            let transverse = DVec3::new(n.x, 0.0, n.z);
            let s = transverse.length();
            let lo = baryx_foundation::math::min_f64(cy * hh - s * rt, -cy * hh - s * rb);
            let hi = baryx_foundation::math::max_f64(cy * hh + s * rt, -cy * hh + s * rb);
            if d <= lo {
                (total, 0.0, full_c, full_c)
            } else if d >= hi {
                (total, total, full_c, full_c)
            } else {
                let core = c.core_frustum();
                let (nx, ny) = core.tangent_normal();
                let r = core.margin;
                let bot = core.y_bot + r * ny;
                let height = core.y_top - core.y_bot;
                let mut v = DVec3::ZERO;
                if height > 0. {
                    v = Slices {
                        c: cy,
                        s,
                        r: core.r_bot + r * nx,
                    }
                    .profile(
                        0.,
                        height,
                        d - cy * bot,
                        false,
                        (core.r_top - core.r_bot) / height,
                        area,
                    );
                    v.y += bot * v.x;
                }
                if r > 0. {
                    let slices = Slices { c: cy, s, r };
                    v += slices.rim(core.y_bot, core.r_bot, -r, r * ny, d, area);
                    v += slices.rim(core.y_top, core.r_top, r * ny, r, d, area);
                }
                let wet_c = if v.x > 0.0 {
                    DVec3::new(0.0, v.y / v.x, 0.0) + transverse.normalize_or_zero() * (v.z / v.x)
                } else {
                    full_c
                };
                (total, v.x, wet_c, full_c)
            }
        }
        Shape3d::Capsule(c) => {
            let (a, b) = (wide(c.a), wide(c.b));
            let r = f64::from(c.radius);
            let center = (a + b) * 0.5;
            let axis = b - a;
            let hh = axis.length() * 0.5;
            let total = PI * r * r * (2.0 * hh + 4.0 * r / 3.0);
            let proj = n.dot(center);
            let bound = hh + r;
            if d <= proj - bound {
                (total, 0.0, center, center)
            } else if d >= proj + bound {
                (total, total, center, center)
            } else if a == b {
                *area = PI * (r - (d - proj)) * (r + (d - proj));
                let (t, w, wet_c) = sphere(a, r, n, d);
                (t, w, wet_c, center)
            } else {
                let (t, w, wet_c) =
                    revolution(center, axis.normalize_or_zero(), hh, r, true, n, d, area);
                (t, w, wet_c, center)
            }
        }
        _ => return Err(PhysicsError::InvalidParameter),
    };
    Ok((total, wet, wet_center, full_center, exact))
}

impl Shape3d {
    /// Computes submerged volume and world center of buoyancy below the fluid plane
    /// `(x - plane_point) · plane_normal <= 0`.
    pub fn submerged_volume(
        &self,
        tf: Transform3,
        plane_point: Vec3,
        plane_normal: Vec3,
    ) -> Result<SubmergedVolume3d, PhysicsError> {
        submerged_volume_3d(self, tf, plane_point, plane_normal)
    }

    /// Computes submerged volume and center of buoyancy relative to `origin` in world orientation
    /// (`world_cob - origin`), shifting the plane in `f64` for large-world precision and
    /// far-plane early-out.
    pub fn submerged_volume_relative(
        &self,
        origin: DVec3,
        rel_tf: Transform3,
        plane_point: DVec3,
        plane_normal: Vec3,
    ) -> Result<SubmergedVolume3d, PhysicsError> {
        submerged_volume_relative_3d(self, origin, rel_tf, plane_point, plane_normal)
    }
}

// Six times signed volume and 24 times first moment about a nearby apex.
#[derive(Default)]
struct Integral {
    apex: DVec3,
    volume: f64,
    moment: DVec3,
}
impl Integral {
    fn triangle(&mut self, a: DVec3, b: DVec3, c: DVec3) {
        let [a, b, c] = [a, b, c].map(|v| v - self.apex);
        let det = a.dot(b.cross(c));
        self.volume += det;
        self.moment += (a + b + c) * det;
    }
    fn center(&self) -> DVec3 {
        self.apex + self.moment / (4. * self.volume)
    }
}

// Streaming fan: only the first and most recently emitted vertices are live.
#[derive(Default)]
struct Fan {
    first: Option<DVec3>,
    last: DVec3,
}
impl Fan {
    fn push(&mut self, v: DVec3, sum: &mut Integral) {
        if let Some(a) = self.first {
            if self.last != a && self.last != v && v != a {
                sum.triangle(a, self.last, v);
            }
        } else {
            self.first = Some(v);
        }
        self.last = v;
    }
}

struct Polyhedron {
    n: DVec3,
    d: f64,
    full: Integral,
    wet: Integral,
    area: f64,
    cap: Option<DVec3>,
    partial: bool,
    immersed: bool,
}
impl Polyhedron {
    fn new(n: DVec3, d: f64, vertices: impl Iterator<Item = DVec3>) -> Self {
        let mut lo = f64::INFINITY;
        let mut hi = f64::NEG_INFINITY;
        let mut apex = DVec3::ZERO;
        let mut origin = DVec3::ZERO;
        for v in vertices {
            origin = v;
            let z = n.dot(v);
            if z < lo {
                lo = z;
                apex = v;
            }
            if z > hi {
                hi = z;
            }
        }
        Self {
            n,
            d,
            full: Integral {
                apex: origin,
                ..Default::default()
            },
            wet: Integral {
                apex,
                ..Default::default()
            },
            area: 0.,
            cap: None,
            partial: lo < d && d < hi,
            immersed: d >= hi,
        }
    }
    fn face(&mut self, mut vertices: impl Iterator<Item = DVec3>) {
        let Some(first) = vertices.next() else { return };
        let mut full = Fan::default();
        let mut wet = Fan::default();
        let mut enter = None;
        let mut exit = None;
        let mut a = first;
        let mut za = self.n.dot(a) - self.d;
        for b in vertices.chain(core::iter::once(first)) {
            full.push(a, &mut self.full);
            if !self.partial {
                a = b;
                continue;
            }
            // One Sutherland-Hodgman pass. Classify boundary vertices as
            // outside so a coincident edge is contributed by its wet face only.
            let zb = self.n.dot(b) - self.d;
            if za < 0. {
                wet.push(a, &mut self.wet);
            }
            if (za < 0.) != (zb < 0.) {
                // Always interpolate from the same endpoint on both twin edges.
                let (out, inside, zo, zi) = if za < 0. {
                    (b, a, zb, za)
                } else {
                    (a, b, za, zb)
                };
                let p = if zo == 0. {
                    out
                } else if zo < -zi {
                    out + (inside - out) * (zo / (zo - zi))
                } else {
                    inside + (out - inside) * (-zi / (zo - zi))
                };
                wet.push(p, &mut self.wet);
                if za < 0. {
                    exit = Some(p);
                } else {
                    enter = Some(p);
                }
            }
            a = b;
            za = zb;
        }
        // Each clipped face closes from exit to entry. Reverse that edge
        // for the outward cap. A common fan pole makes edge order immaterial:
        // interior spokes cancel, including at collinear subdivisions.
        if let (Some(u), Some(v)) = (enter, exit)
            && u != v
        {
            let pole = *self.cap.get_or_insert(u);
            if pole != u && pole != v {
                self.area += 0.5 * (u - pole).cross(v - pole).dot(self.n);
                self.wet.triangle(pole, u, v);
            }
        }
    }
    fn finish(self) -> (f64, f64, DVec3) {
        let total = self.full.volume / 6.;
        if self.immersed {
            (total, total, self.full.center())
        } else if self.wet.volume > 0. {
            (total, self.wet.volume / 6., self.wet.center())
        } else {
            (total, 0., self.full.center())
        }
    }
}

fn sphere(center: DVec3, r: f64, n: DVec3, d: f64) -> (f64, f64, DVec3) {
    let total = 4. * PI * r * r * r / 3.;
    let h = (d - n.dot(center)) + r;
    if h <= 0. {
        return (total, 0., center);
    }
    if h >= 2. * r {
        return (total, total, center);
    }
    // Integrate pi (r²-z²) and z times that area from -r to h-r.
    let v = PI / 3. * h * h * (3. * r - h);
    let offset = 0.75 * (2. * r - h) * (2. * r - h) / (3. * r - h);
    (total, v, center - n * offset)
}

// Disk x <= cut. Return area and signed first moment along the projected
// normal. With theta = acos(|cut|/r), the smaller segment has area
// r²(theta - sin(theta) cos(theta)) and moment -2/3 (r²-cut²)^(3/2).
fn segment(r: f64, cut: f64) -> (f64, f64) {
    if cut <= -r {
        return (0., 0.);
    }
    if cut >= r {
        return (PI * r * r, 0.);
    }
    let a = abs_f64(cut);
    let chord = sqrt_f64((r - a) * (r + a));
    let t = chord / (r + a); // tan(theta/2)
    let small = if t <= core::f64::consts::SQRT_2 - 1. {
        // Factor out t³ to retain relative accuracy near tangency.
        let u = t * t;
        2. * t * u * ((3. + u) / ((1. + u) * (1. + u)) - atan_tail(u)) * r * r
    } else {
        let z = (1. - t) / (1. + t);
        let theta = PI * 0.5 - 2. * (z - z * z * z * atan_tail(z * z));
        theta * r * r - a * chord
    };
    (
        if cut > 0. { PI * r * r - small } else { small },
        -2. / 3. * chord * chord * chord,
    )
}

// Positive abscissae and weights of the symmetric 16-point Gauss-Legendre rule.
const GL: [(f64, f64); 8] = [
    (0.09501250983763744, 0.1894506104550685),
    (0.2816035507792589, 0.18260341504492358),
    (0.45801677765722737, 0.16915651939500254),
    (0.6178762444026438, 0.14959598881657674),
    (0.755404408355003, 0.12462897125553388),
    (0.8656312023878318, 0.09515851168249279),
    (0.9445750230732326, 0.06225352393864789),
    (0.9894009349916499, 0.027152459411754096),
];

// The components carry volume, axial moment and transverse moment. The
// cubic substitution t²(3-2t) removes square-root endpoint singularities.
fn gauss(lo: f64, hi: f64, f: &impl Fn(f64) -> DVec3) -> DVec3 {
    let mut sum = DVec3::ZERO;
    for (x, w) in GL {
        let t = (1. - x) * 0.5;
        let offset = (hi - lo) * t * t * (3. - 2. * t);
        sum += (f(lo + offset) + f(hi - offset)) * (w * 3. * t * (1. - t));
    }
    sum * (hi - lo)
}

fn refine(
    lo: f64,
    hi: f64,
    f: &impl Fn(f64) -> DVec3,
    coarse: DVec3,
    tolerance: DVec3,
    depth: u8,
) -> DVec3 {
    let mid = (lo + hi) * 0.5;
    let left = gauss(lo, mid, f);
    let right = gauss(mid, hi, f);
    let delta = (left + right - coarse).abs();
    if depth == 0 || (delta.x <= tolerance.x && delta.y <= tolerance.y && delta.z <= tolerance.z) {
        left + right
    } else {
        refine(lo, mid, f, left, tolerance, depth - 1)
            + refine(mid, hi, f, right, tolerance, depth - 1)
    }
}

// In axial coordinates the cut is c*y + s*x <= d. A barrel has radius
// r, a hemisphere has radius sqrt(r²-y²). Split exactly at both roots of
// (d-c*y)² = s² radius(y)² so no narrow wet band can fall between nodes.
struct Slices {
    c: f64,
    s: f64,
    r: f64,
}
impl Slices {
    // Revolve an offset circular arc. Each signed generator intersects the
    // waterline at most twice. Splitting at both pairs of roots makes even
    // a grazing wet crescent visible to the quadrature.
    fn rim(&self, center: f64, base: f64, lo: f64, hi: f64, d: f64, area: &mut f64) -> DVec3 {
        let Self { c, s, r } = *self;
        let d = d - center * c;
        if base == 0. {
            let mut v = self.integrate(lo, hi, d, true, area);
            v.y += center * v.x;
            return v;
        }
        let radius = |y: f64| base + sqrt_f64((r - y) * (r + y));
        if s <= 1e-14 && lo <= d / c && d / c < hi {
            let a = radius(d / c);
            *area += PI * a * a;
        }
        let roots = |offset: f64| {
            let span = s * sqrt_f64(clamp_f64((r - offset) * (r + offset), 0., r * r));
            [
                clamp_f64(c * offset - span, lo, hi),
                clamp_f64(c * offset + span, lo, hi),
            ]
        };
        let [a, b] = roots(d - s * base);
        let [e, f] = roots(d + s * base);
        let mut cuts = [lo, a, b, e, f, hi];
        cuts.sort_unstable_by(f64::total_cmp);
        let mut sum = DVec3::ZERO;
        for span in cuts.windows(2) {
            let (l, h) = (span[0], span[1]);
            if h <= l {
                continue;
            }
            let slice = |y: f64| {
                let rad = radius(y);
                let (a, m) = if s <= 1e-14 {
                    if c * y <= d {
                        (PI * rad * rad, 0.)
                    } else {
                        (0., 0.)
                    }
                } else {
                    segment(rad, (d - c * y) / s)
                };
                DVec3::new(a, (y + center) * a, m)
            };
            let coarse = gauss(l, h, &slice);
            let scale = DVec3::new(1., abs_f64(center) + r, base + r);
            sum += refine(l, h, &slice, coarse, scale * (coarse.x * 2e-13), 10);
            if s > 1e-14 {
                let chord = |y: f64| {
                    let rad = radius(y);
                    let x = (d - c * y) / s;
                    DVec3::X * (2. * sqrt_f64(clamp_f64(rad * rad - x * x, 0., rad * rad)) / s)
                };
                let coarse = gauss(l, h, &chord);
                *area += refine(l, h, &chord, coarse, coarse * 2e-13, 10).x;
            }
        }
        sum
    }

    fn integrate(&self, lo: f64, hi: f64, d: f64, spherical: bool, area: &mut f64) -> DVec3 {
        self.profile(lo, hi, d, spherical, 0., area)
    }
    fn profile(
        &self,
        lo: f64,
        hi: f64,
        d: f64,
        spherical: bool,
        slope: f64,
        area: &mut f64,
    ) -> DVec3 {
        let Self { c, s, r } = *self;
        let (a, b) = if spherical {
            let span = s * sqrt_f64(clamp_f64((r - d) * (r + d), 0., r * r));
            (c * d - span, c * d + span)
        } else {
            // The cut meets each straight generator at most once.
            let root = |sign: f64| {
                let speed = c + sign * s * slope;
                if speed == 0. {
                    lo
                } else {
                    (d - sign * s * r) / speed
                }
            };
            let (a, b) = (root(1.), root(-1.));
            if a < b { (a, b) } else { (b, a) }
        };
        let a = clamp_f64(a, lo, hi);
        let b = clamp_f64(b, lo, hi);
        let radius2 = |y| {
            if spherical {
                (r - y) * (r + y)
            } else {
                let x = r + slope * y;
                x * x
            }
        };
        // Half-open axial spans share a seam exactly once.
        if s <= 1e-14 {
            let y = d / c;
            if lo <= y && y < hi {
                *area += PI * radius2(y);
            }
        }
        let mut sum = DVec3::ZERO;
        for (l, h) in [(lo, a), (a, b), (b, hi)] {
            if h <= l {
                continue;
            }
            let mid = (l + h) * 0.5;
            let distance = d - c * mid;
            let bound = s * sqrt_f64(radius2(mid));
            if distance >= bound {
                // A full slice is quadratic, its first moment cubic.
                let v = |y| DVec3::new(1., y, 0.) * radius2(y);
                sum += (v(l) + v(mid) * 4. + v(h)) * (PI * (h - l) / 6.);
            } else if distance > -bound {
                if s > 1e-14 {
                    // The waterplane element is the exact chord times dy/s.
                    // gauss already smooths the square-root endpoints.
                    let chord = |y: f64| {
                        let x = (d - c * y) / s;
                        let half =
                            sqrt_f64(baryx_foundation::math::max_f64(radius2(y) - x * x, 0.));
                        DVec3::X * (2. * half / s)
                    };
                    let coarse = gauss(l, h, &chord);
                    *area += refine(l, h, &chord, coarse, coarse * 2e-13, 10).x;
                }
                let slice = |y| {
                    let (area, moment) = segment(sqrt_f64(radius2(y)), (d - c * y) / s);
                    DVec3::new(area, y * area, moment)
                };
                let coarse = gauss(l, h, &slice);
                let max_r = baryx_foundation::math::max_f64(
                    r,
                    baryx_foundation::math::max_f64(abs_f64(r + slope * l), abs_f64(r + slope * h)),
                );
                let scale = DVec3::new(1., abs_f64(l) + abs_f64(h), max_r);
                sum += refine(l, h, &slice, coarse, scale * (coarse.x * 2e-13), 10);
            }
        }
        sum
    }
}

// Split at both cap tangencies before clipping the exact disk profiles.
fn tapered(t: crate::TaperedCapsule3d, n: DVec3, d: f64, area: &mut f64) -> (f64, f64, DVec3) {
    let a = wide(t.a);
    let ab = wide(t.b) - a;
    let l = ab.length();
    let u = ab / l;
    let d = d - n.dot(a);
    let c = n.dot(u);
    let transverse = u.cross(n).cross(u);
    let s = transverse.length();
    let (ra, rb) = (t.radius_a as f64, t.radius_b as f64);
    let [total, m1, _, _] = t.moments();
    let center = a + u * (m1 / total);
    if d <= -ra && d - c * l <= -rb {
        return (total, 0., center);
    }
    if d >= ra && d - c * l >= rb {
        return (total, total, center);
    }
    let k = (rb - ra) / l;
    let cos = sqrt_f64((1. - k) * (1. + k));
    let mut sum = Slices { c, s, r: ra }.integrate(-ra, -ra * k, d, true, area);
    for (base, mut v) in [
        (
            -ra * k,
            Slices { c, s, r: ra * cos }.profile(
                0.,
                l * cos * cos,
                d + c * ra * k,
                false,
                k / cos,
                area,
            ),
        ),
        (
            l,
            Slices { c, s, r: rb }.integrate(-rb * k, rb, d - c * l, true, area),
        ),
    ] {
        v.y += base * v.x;
        sum += v;
    }
    if sum.x <= 0. {
        return (total, 0., center);
    }
    (
        total,
        sum.x,
        a + (u * sum.y + transverse.normalize_or_zero() * sum.z) / sum.x,
    )
}
#[allow(clippy::too_many_arguments)]
fn revolution(
    center: DVec3,
    mut axis: DVec3,
    half: f64,
    r: f64,
    rounded: bool,
    n: DVec3,
    d: f64,
    area: &mut f64,
) -> (f64, f64, DVec3) {
    let d = d - n.dot(center);
    if axis.dot(n) < 0. {
        axis = -axis;
    }
    let transverse = axis.cross(n).cross(axis);
    let c = axis.dot(n);
    let s = transverse.length();
    let end_extent = if rounded { r } else { s * r };
    let total = PI * r * r * (2. * half + if rounded { 4. * r / 3. } else { 0. });
    if d + c * half <= -end_extent {
        return (total, 0., center);
    }
    if d - c * half >= end_extent {
        return (total, total, center);
    }
    // Below the lower equator the entire wet region is a spherical cap.
    // Avoid quadrature on a vanishingly thin band near tangency.
    if rounded && d + c * half <= -s * r {
        let z = d + c * half;
        *area = PI * (r - z) * (r + z);
        let (_, volume, offset) = sphere(DVec3::ZERO, r, n, d + c * half);
        return (total, volume, center - axis * half + offset);
    }
    let slices = Slices { c, s, r };
    // Measure barrel coordinates from the nearer end. An almost axial cut
    // through that end can be much thinner than one ulp of the half-height.
    // Central symmetry preserves the first moment under complementary cuts.
    let mut integral = slices.integrate(0., 2. * half, c * half - abs_f64(d), false, area);
    integral.y -= half * integral.x;
    if d > 0. {
        integral.x = 2. * PI * r * r * half - integral.x;
    }
    if rounded {
        for (base, lo, hi) in [(-half, -r, 0.), (half, 0., r)] {
            let mut cap = slices.integrate(lo, hi, d - c * base, true, area);
            cap.y += base * cap.x;
            integral += cap;
        }
    }
    if rounded && s <= 1e-14 && abs_f64(d) == c * half {
        *area = PI * r * r;
    }
    if integral.x <= 0. {
        return (total, 0., center);
    }
    let moment = axis * integral.y + transverse.normalize_or_zero() * integral.z;
    (total, integral.x, center + moment / integral.x)
}
