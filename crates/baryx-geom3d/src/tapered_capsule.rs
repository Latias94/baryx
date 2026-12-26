//! Convex hull of two balls and its analytic moments of revolution.
use crate::{
    Capsule3d, ConvexSupport3d, MassProperties3d, Shape3d, Sphere3d, perpendicular,
    precision::{narrow, unit, wide},
};
use baryx_foundation::{
    error::PhysicsError,
    math::{DVec3, SymMat3, Vec3, clamp_f64, sqrt_f64},
};
use core::f64::consts::PI;

/// Hull of two balls. Containment, including internal tangency, gives the larger ball.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct TaperedCapsule3d {
    /// First ball center.
    pub a: Vec3,
    /// Second ball center.
    pub b: Vec3,
    /// First radius.
    pub radius_a: f32,
    /// Second radius.
    pub radius_b: f32,
}
impl TaperedCapsule3d {
    /// Constructs the hull of two finite, positive-thickness balls.
    pub fn try_new(a: Vec3, b: Vec3, radius_a: f32, radius_b: f32) -> Result<Self, PhysicsError> {
        let c = Self {
            a,
            b,
            radius_a,
            radius_b,
        };
        c.validate()?;
        Ok(c)
    }
    /// Constructs a Y-aligned taper with centers at ±half_height.
    pub fn try_vertical(
        half_height: f32,
        radius_bottom: f32,
        radius_top: f32,
    ) -> Result<Self, PhysicsError> {
        if !half_height.is_finite() {
            return Err(PhysicsError::NonFinite);
        }
        if half_height < 0. {
            return Err(PhysicsError::DegenerateShape);
        }
        Self::try_new(
            -Vec3::Y * half_height,
            Vec3::Y * half_height,
            radius_bottom,
            radius_top,
        )
    }
    /// Checks both radii and the segment.
    pub fn validate(&self) -> Result<(), PhysicsError> {
        Capsule3d::try_from_segment(self.a, self.b, self.radius_a)?;
        Sphere3d::try_new(self.radius_b)?;
        Ok(())
    }
    pub(crate) fn simple(self) -> Option<Shape3d> {
        let Self {
            a,
            b,
            radius_a: ra,
            radius_b: rb,
        } = self;
        if ra == rb {
            return Some(Shape3d::Capsule(Capsule3d { a, b, radius: ra }));
        }
        let dr = rb as f64 - ra as f64;
        if (wide(b) - wide(a)).length_squared() <= dr * dr {
            let (center, radius) = if ra > rb { (a, ra) } else { (b, rb) };
            return Some(Shape3d::Sphere(Sphere3d { center, radius }));
        }
        None
    }
    // Minimize distance to the linearly interpolated ball. At an interior
    // optimum the outward normal has fixed axial component -dr / length.
    pub(crate) fn project(self, p: Vec3) -> (Vec3, Vec3, bool) {
        let (q, n, inside) = self.project_wide(wide(p));
        (narrow(q), n, inside)
    }
    pub(crate) fn project_wide(self, p: DVec3) -> (DVec3, Vec3, bool) {
        let a = wide(self.a);
        let v = wide(self.b) - a;
        let l = v.length();
        let dr = self.radius_b as f64 - self.radius_a as f64;
        let u = v.normalize_or_zero();
        let w = p - a;
        let y = u.dot(w);
        let t = if l <= dr.abs() {
            if dr > 0. { 1. } else { 0. }
        } else {
            clamp_f64(
                (y + dr * (w - u * y).length() / sqrt_f64((l - dr) * (l + dr))) / l,
                0.,
                1.,
            )
        };
        let r = self.radius_a as f64 + dr * t;
        let delta = w - v * t;
        let n = if delta.length_squared() > 0. && (t == 0. || t == 1.) {
            delta.normalize_or_zero()
        } else if l <= dr.abs() {
            DVec3::Y
        } else if t > 0. && t < 1. {
            let k = dr / l;
            let radial = w - u * y;
            let axis = if radial.length_squared() > 0. {
                radial.normalize_or_zero()
            } else {
                wide(perpendicular(narrow(u)))
            };
            axis * sqrt_f64(1. - k * k) - u * k
        } else if t == 0. {
            -u
        } else {
            u
        };
        (
            a + v * t + n * r,
            narrow(n),
            delta.length_squared() <= r * r,
        )
    }
    pub(crate) fn moments(self) -> [f64; 4] {
        let l = (wide(self.b) - wide(self.a)).length();
        let (a, b) = (self.radius_a as f64, self.radius_b as f64);
        let k = (b - a) / l;
        let s2 = (1. - k) * (1. + k);
        let ha = a * (1. - k);
        let hb = b * (1. + k);
        // On each interval y=y0+h*t, radius squared is a quadratic in t.
        // Integrate area, first and second axial moments and polar inertia.
        let mut sum = [0.; 4];
        for (y, h, q) in [
            (-a, ha, [0., 2. * a * ha, -ha * ha]),
            (
                -a * k,
                l * s2,
                [s2 * a * a, 2. * s2 * a * (b - a), s2 * (b - a) * (b - a)],
            ),
            (l + b, -hb, [0., 2. * b * hb, -hb * hb]),
        ] {
            for (i, x) in q.iter().enumerate() {
                let f = |j: usize| PI * h.abs() * x / ((i + j + 1) as f64);
                sum[0] += f(0);
                sum[1] += y * f(0) + h * f(1);
                sum[2] += y * y * f(0) + 2. * h * y * f(1) + h * h * f(2);
                for (j, z) in q.iter().enumerate() {
                    sum[3] += 0.5 * z * f(j)
                }
            }
        }
        sum
    }
    pub(crate) fn mass(self, density: f32) -> MassProperties3d {
        if let Some(s) = self.simple() {
            return s.compute_mass_properties(density);
        }
        let [v, m1, m2, polar] = self.moments();
        let rho = density as f64;
        let u = (wide(self.b) - wide(self.a)).normalize_or_zero();
        let center = wide(self.a) + u * (m1 / v);
        let cross = rho * (m2 - m1 * m1 / v + polar * 0.5);
        let delta = rho * polar - cross;
        let diag = |x: f64| (cross * (1. - x * x) + rho * polar * x * x) as f32;
        MassProperties3d::new(
            (v * rho) as f32,
            narrow(center),
            SymMat3 {
                xx: diag(u.x),
                yy: diag(u.y),
                zz: diag(u.z),
                xy: (delta * u.x * u.y) as f32,
                xz: (delta * u.x * u.z) as f32,
                yz: (delta * u.y * u.z) as f32,
            },
        )
    }
    pub(crate) fn support_core(&self, dir: Vec3, margin: f32) -> Vec3 {
        let d = wide(dir);
        let len = d.length();
        let (center, r) = if (wide(self.b) - wide(self.a)).dot(d)
            + (self.radius_b as f64 - self.radius_a as f64) * len
            > 0.
        {
            (self.b, self.radius_b)
        } else {
            (self.a, self.radius_a)
        };
        if r == margin {
            center
        } else {
            center + unit(d) * (r - margin)
        }
    }
}
impl ConvexSupport3d for TaperedCapsule3d {
    fn support(&self, dir: Vec3) -> Vec3 {
        self.support_core(dir, 0.)
    }
    fn is_valid(&self) -> bool {
        self.validate().is_ok()
    }
}
