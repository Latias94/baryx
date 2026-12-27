//! Analytic displaced areas and first moments in the solid's local frame.
use crate::{
    Shape2d,
    precision::{narrow, wide},
};
use baryx_foundation::{
    error::PhysicsError,
    math::{DVec2, Transform2, Vec2, abs_f64, clamp_f64, sqrt_f64},
};
use core::f64::consts::{FRAC_PI_2, PI};

/// Fluid occupies the half-plane where (x - point) dot normal is nonpositive.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct FluidLine2d<P = Vec2> {
    /// A point on the free surface.
    pub point: P,
    /// Unit outward normal.
    pub normal: Vec2,
}
impl<P: Copy + Into<DVec2>> FluidLine2d<P> {
    /// Checks finiteness and unit length.
    pub fn try_new(point: P, normal: Vec2) -> Result<Self, PhysicsError> {
        if !point.into().is_finite() || !normal.is_finite() {
            return Err(PhysicsError::NonFinite);
        }
        if abs_f64(wide(normal).length_squared() - 1.) > 1e-6 {
            return Err(PhysicsError::InvalidParameter);
        }
        Ok(Self { point, normal })
    }
}
/// Uniform displacement in square metres.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SubmergedArea2d {
    /// Full area.
    pub total_area: f64,
    /// Area inside the fluid.
    pub submerged_area: f64,
    /// Length of the waterline chord in metres.
    pub waterline_width: f64,
    /// Wet area divided by full area.
    pub submerged_fraction: f32,
    /// Centroid of the wet area, or the whole solid when dry.
    pub center_of_buoyancy: Vec2,
    /// False when a polygon's collision margin is excluded.
    pub exact: bool,
}
impl Shape2d {
    /// Displaced area and world center of buoyancy below the fluid line.
    pub fn submerged_area(
        &self,
        tf: Transform2,
        line_point: Vec2,
        line_normal: Vec2,
    ) -> Result<SubmergedArea2d, PhysicsError> {
        submerged_area_2d(self, tf, line_point, line_normal)
    }
    /// Evaluate a relative pose and center about a double-precision origin.
    pub fn submerged_area_relative(
        &self,
        origin: DVec2,
        rel_tf: Transform2,
        line_point: DVec2,
        line_normal: Vec2,
    ) -> Result<SubmergedArea2d, PhysicsError> {
        submerged_area_relative_2d(self, origin, rel_tf, line_point, line_normal)
    }
}
/// Clips baked solid geometry against a fluid line. Polygon margins are excluded
/// consistently with mass properties. Open segments have no displacement.
pub fn submerged_area_2d(
    shape: &Shape2d,
    tf: Transform2,
    line_point: Vec2,
    line_normal: Vec2,
) -> Result<SubmergedArea2d, PhysicsError> {
    submerged_area_relative_2d(shape, DVec2::ZERO, tf, wide(line_point), line_normal)
}
/// As [submerged_area_2d], with a double-precision origin and a world-oriented
/// transform and centroid relative to that origin.
pub fn submerged_area_relative_2d(
    shape: &Shape2d,
    origin: DVec2,
    rel_tf: Transform2,
    line_point: DVec2,
    line_normal: Vec2,
) -> Result<SubmergedArea2d, PhysicsError> {
    measure(
        shape,
        origin,
        rel_tf,
        FluidLine2d::try_new(line_point, line_normal)?,
    )?
    .finish()
}
pub(crate) fn valid_tf(tf: Transform2) -> bool {
    tf.p.is_finite() && abs_f64(wide(Vec2::new(tf.q.cos, tf.q.sin)).length_squared() - 1.) <= 1e-5
}
#[derive(Default, Clone, Copy)]
struct Moment {
    area: f64,
    m: DVec2,
}
impl Moment {
    fn add(&mut self, rhs: Self) {
        self.area += rhs.area;
        self.m += rhs.m;
    }
    fn translated(self, p: DVec2) -> Self {
        Self {
            m: self.m + p * self.area,
            ..self
        }
    }
    fn signed_triangle(a: DVec2, b: DVec2, c: DVec2) -> Self {
        let area = (b - a).perp_dot(c - a) * 0.5;
        Self {
            area,
            m: (a + b + c) * (area / 3.),
        }
    }
    fn unsigned(mut self) -> Self {
        if self.area < 0. {
            self.area = -self.area;
            self.m = self.m * -1.;
        }
        self
    }
}
#[derive(Default)]
pub(crate) struct Areas {
    full: Moment,
    wet: Moment,
    width: f64,
    margin: bool,
}
impl Areas {
    pub(crate) fn merge(&mut self, rhs: Self) {
        self.width += rhs.width;
        self.full.add(rhs.full);
        self.wet.add(rhs.wet);
        self.margin |= rhs.margin;
    }
    pub(crate) fn finish(self) -> Result<SubmergedArea2d, PhysicsError> {
        let total_area = self.full.area;
        let submerged_area = clamp_f64(self.wet.area, 0., total_area);
        let part = if submerged_area > 0. {
            self.wet
        } else {
            self.full
        };
        let center = if part.area > 0. {
            narrow(part.m * (1. / part.area))
        } else {
            Vec2::ZERO
        };
        if !center.is_finite() || !total_area.is_finite() || !self.wet.area.is_finite() {
            return Err(PhysicsError::NonFinite);
        }
        Ok(SubmergedArea2d {
            total_area,
            submerged_area,
            waterline_width: self.width,
            submerged_fraction: if total_area > 0. {
                (submerged_area / total_area) as f32
            } else {
                0.
            },
            center_of_buoyancy: center,
            exact: !self.margin,
        })
    }
}
fn polygon(points: &[DVec2], n: DVec2, h: f64) -> Areas {
    fn integrate(v: &[DVec2]) -> Moment {
        let mut sum = Moment::default();
        for i in 2..v.len() {
            sum.add(Moment::signed_triangle(v[0], v[i - 1], v[i]));
        }
        sum.unsigned()
    }
    // Even nearly collinear edges accepted by the convexity tolerance can
    // cross the line more than twice. Each input edge emits at most two points.
    let mut clipped = [DVec2::ZERO; 2 * crate::shape::MAX_POLYGON_VERTICES_2D];
    let mut k = 0;
    let mut a = points[points.len() - 1];
    let mut width = 0.;
    let mut dry = false;
    let mut da = a.dot(n) - h;
    for &b in points {
        let db = b.dot(n) - h;
        dry |= db > 0.;
        // Signed crossings pair up even for nearly collinear notches.
        if (da < 0.) != (db < 0.) {
            let cut = a + (b - a) * (da / (da - db));
            width += if da < 0. {
                n.perp_dot(cut)
            } else {
                -n.perp_dot(cut)
            };
        }
        if (da < 0. && db > 0.) || (da > 0. && db < 0.) {
            clipped[k] = a + (b - a) * (da / (da - db));
            k += 1;
        }
        if db <= 0. {
            clipped[k] = b;
            k += 1;
        }
        a = b;
        da = db;
    }
    Areas {
        width: if dry { width.abs() } else { 0. },
        full: integrate(points),
        wet: integrate(&clipped[..k]),
        margin: false,
    }
}
fn perp(a: DVec2) -> DVec2 {
    DVec2::new(-a.y, a.x)
}
fn unit(a: DVec2) -> DVec2 {
    a * (1. / sqrt_f64(a.length_squared()))
}
// First-quadrant angle. Two half-angle reductions bound the alternating
// series argument by tan(pi/16), retaining f64 precision at tangencies.
fn angle(y: f64, x: f64) -> f64 {
    if y > x {
        return FRAC_PI_2 - angle(x, y);
    }
    let mut z = y / x;
    for _ in 0..2 {
        z /= 1. + sqrt_f64(1. + z * z);
    }
    let mut p = 0.;
    for i in (0..12).rev() {
        p = 1. / (2 * i + 1) as f64 - z * z * p;
    }
    4. * z * p
}
// Minor circular segment in the unit disk. The half-chord is s, and the
// chord midpoint lies at distance c along the outward bisector.
fn segment(dir: DVec2, s: f64, c: f64) -> Moment {
    let area = if s < 1e-3 {
        s * s * s * (2. / 3. + s * s * (1. / 5. + s * s * 3. / 28.))
    } else {
        angle(s, c) - s * c
    };
    Moment {
        area,
        m: dir * (2. / 3. * s * s * s),
    }
}
fn minor(dir: DVec2, c: f64, axis: Option<DVec2>) -> Moment {
    if c >= 1. {
        return Moment::default();
    }
    let s = sqrt_f64((1. - c) * (1. + c));
    let Some(u) = axis else {
        return segment(dir, s, c);
    };
    // Intersect with the outward half-disk of a capsule end. When the
    // diameter splits the chord, one triangle and a smaller segment remain.
    let mid = dir * c;
    let side = perp(dir) * s;
    let (a, b) = (mid + side, mid - side);
    let (da, db) = (a.dot(u), b.dot(u));
    if da == 0. && db == 0. {
        return if dir.dot(u) > 0. {
            segment(dir, s, c)
        } else {
            Moment::default()
        };
    }
    if da <= 0. && db <= 0. {
        return Moment::default();
    }
    if da >= 0. && db >= 0. {
        return segment(dir, s, c);
    }
    let cut = a + (b - a) * (da / (da - db));
    let end = if da > 0. { a } else { b };
    let mut rim = perp(u);
    if rim.dot(dir) < 0. {
        rim = rim * -1.;
    }
    let bisector = end + rim;
    let mut part = segment(
        unit(bisector),
        0.5 * sqrt_f64((end - rim).length_squared()),
        0.5 * sqrt_f64(bisector.length_squared()),
    );
    part.add(Moment::signed_triangle(cut, end, rim).unsigned());
    part
}
fn disk(center: DVec2, r: f64, axis: Option<DVec2>, n: DVec2, h: f64) -> Areas {
    let full = axis.map_or(
        Moment {
            area: PI,
            m: DVec2::ZERO,
        },
        |u| segment(u, 1., 0.),
    );
    let d = (h - center.dot(n)) / r;
    let wet = if d <= 0. {
        minor(n * -1., -d, axis)
    } else {
        let dry = minor(n, d, axis);
        Moment {
            area: full.area - dry.area,
            m: full.m - dry.m,
        }
    };
    let place = |p: Moment| {
        Moment {
            area: p.area * r * r,
            m: p.m * (r * r * r),
        }
        .translated(center)
    };
    Areas {
        width: if d.abs() < 1. {
            let half = sqrt_f64((1. - d) * (1. + d));
            // Clip to the outward half of the capsule end.
            r * axis.map_or(2. * half, |u| {
                let slope = u.dot(perp(n)).abs();
                let offset = d * n.dot(u);
                if slope == 0. {
                    if offset >= 0. { 2. * half } else { 0. }
                } else {
                    half + clamp_f64(offset / slope, -half, half)
                }
            })
        } else {
            0.
        },
        full: place(full),
        wet: place(wet),
        margin: false,
    }
}
pub(crate) fn measure(
    shape: &Shape2d,
    origin: DVec2,
    tf: Transform2,
    line: FluidLine2d<DVec2>,
) -> Result<Areas, PhysicsError> {
    shape.validate()?;
    if !origin.is_finite() || !tf.p.is_finite() || !tf.q.is_finite() {
        return Err(PhysicsError::NonFinite);
    }
    if !valid_tf(tf) {
        return Err(PhysicsError::InvalidParameter);
    }
    let q = unit(wide(Vec2::new(tf.q.cos, tf.q.sin)));
    let normal = unit(wide(line.normal));
    let n = unit(DVec2::new(q.dot(normal), q.perp_dot(normal)));
    let h = (line.point - origin - wide(tf.p)).dot(normal);
    if h.is_nan() {
        return Err(PhysicsError::NonFinite);
    }
    let poly = |p: crate::ConvexPolygon2d| {
        let mut result = polygon(&p.vertices.map(wide)[..p.count as usize], n, h);
        result.margin = p.radius > 0.;
        result
    };
    let mut sum = match shape.primitive() {
        Shape2d::Circle(c) => disk(wide(c.center), c.radius as f64, None, n, h),
        Shape2d::Box(b) => {
            let mut a = poly(b.to_polygon());
            // Enforce the exact reflection symmetries of the clipped box.
            if n.x == 0. {
                a.wet.m.x = 0.;
            }
            if n.y == 0. {
                a.wet.m.y = 0.;
            }
            a
        }
        Shape2d::Polygon(p) => poly(*p),
        Shape2d::Capsule(c) => {
            let (a, b, r) = (wide(c.a), wide(c.b), c.radius as f64);
            if a == b {
                disk(a, r, None, n, h)
            } else {
                let u = unit(b - a);
                let v = perp(u) * r;
                let mut strip = polygon(&[a + v, a - v, b - v, b + v], n, h);
                strip.merge(disk(a, r, Some(u * -1.), n, h));
                strip.merge(disk(b, r, Some(u), n, h));
                strip
            }
        }
        _ => return Err(PhysicsError::InvalidParameter),
    };
    for p in [&mut sum.full, &mut sum.wet] {
        p.m = q * p.m.x + perp(q) * p.m.y + wide(tf.p) * p.area;
    }
    Ok(sum)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{Capsule2d, Circle2d, Segment2d};
    #[test]
    fn shallow_notch_splits_the_wet_region() {
        // Construct directly because a hull builder would remove the notch.
        let mut p = crate::Box2d::try_new(Vec2::splat(0.5))
            .unwrap()
            .to_polygon();
        p.count = 5;
        p.vertices[..5].copy_from_slice(&[
            Vec2::ZERO,
            Vec2::new(0.5, 0.00004),
            Vec2::X,
            Vec2::splat(1.),
            Vec2::Y,
        ]);
        for i in 0..5 {
            let edge = p.vertices[(i + 1) % 5] - p.vertices[i];
            p.normals[i] = Vec2::new(edge.y, -edge.x).normalize_or_zero();
        }
        p.validate().unwrap();
        let a = submerged_area_2d(
            &Shape2d::Polygon(p),
            Transform2::IDENTITY,
            Vec2::Y * 0.00002,
            Vec2::Y,
        )
        .unwrap();
        assert!(abs_f64(a.total_area - 0.99998) < 1e-6);
        assert!(abs_f64(a.submerged_area - 0.000005) < 1e-6);
        assert!(abs_f64(f64::from(a.center_of_buoyancy.x) - 0.5) < 1e-6);
        assert!(abs_f64(f64::from(a.center_of_buoyancy.y) - 0.00004 / 3.) < 1e-9);
    }
    #[test]
    fn chord_cuts_both_caps_and_the_strip() {
        let circle = Shape2d::Circle(Circle2d::try_new(1.).unwrap());
        let capsule = Shape2d::Capsule(Capsule2d::try_vertical(1., 1.).unwrap());
        let cap = PI / 3. - sqrt_f64(3.) / 4.;
        let moment = -sqrt_f64(3.) / 4.;
        for (s, area, m) in [(circle, cap, moment), (capsule, cap + 1., moment - 0.75)] {
            let a = submerged_area_2d(&s, Transform2::IDENTITY, -Vec2::X * 0.5, Vec2::X).unwrap();
            assert!(abs_f64(a.submerged_area - area) < 1e-12);
            assert!(abs_f64(a.center_of_buoyancy.x as f64 - m / area) < 1e-7);
            assert!(abs_f64(a.center_of_buoyancy.y as f64) < 1e-7);
        }
    }
    #[test]
    fn oblique_cut_through_cap_center_includes_a_circular_sector() {
        let s = Shape2d::Capsule(Capsule2d::try_vertical(1., 1.).unwrap());
        let n = Vec2::new(0.6, 0.8);
        // Wet triangle in the strip plus a sector of angle pi-atan(3/4).
        let a = submerged_area_2d(&s, Transform2::IDENTITY, -Vec2::Y, n).unwrap();
        let expected = 0.375 + (PI - 0.6435011087932844) * 0.5;
        assert!(abs_f64(a.submerged_area - expected) < 1e-8);
    }
    #[test]
    fn distant_lines_invalid_normals_and_open_segments() {
        let s = Shape2d::Circle(Circle2d::try_new(1.).unwrap());
        for (y, fraction) in [(1e39, 1.), (-1e39, 0.)] {
            let a = submerged_area_relative_2d(
                &s,
                DVec2::ZERO,
                Transform2::IDENTITY,
                DVec2::new(0., y),
                Vec2::Y,
            )
            .unwrap();
            assert_eq!(a.submerged_fraction, fraction);
        }
        assert_eq!(
            FluidLine2d::try_new(Vec2::ZERO, Vec2::ZERO),
            Err(PhysicsError::InvalidParameter)
        );
        let edge = Shape2d::Segment(Segment2d::try_new(Vec2::ZERO, Vec2::X).unwrap());
        assert_eq!(
            submerged_area_2d(&edge, Transform2::IDENTITY, Vec2::ZERO, Vec2::Y),
            Err(PhysicsError::InvalidParameter)
        );
    }
}
