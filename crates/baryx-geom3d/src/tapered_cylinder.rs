//! Right circular frustum (tapered cylinder / cone) along local Y and its exact analytic geometry.
use crate::{
    ConvexSupport3d, Cylinder3d, MIN_SHAPE_THICKNESS_3D, MassProperties3d, Shape3d,
    precision::{sqrt, unit, wide},
};
use baryx_foundation::{
    error::PhysicsError,
    math::{
        DVec3, SymMat3, Vec3, abs_f64, clamp_f64, flush_subnormal_f32, max_f32, max_f64, min_f32,
        min_f64, sqrt_f64,
    },
};
use core::f64::consts::PI;

/// Shrunken frustum core of a [`TaperedCylinder3d`] before Minkowski spherical dilation by
/// `convex_radius`. When `convex_radius == 0.0`, equals the exact outer frustum.
#[derive(Clone, Copy, Debug)]
pub(crate) struct CoreFrustum {
    pub(crate) y_bot: f64,
    pub(crate) y_top: f64,
    pub(crate) r_bot: f64,
    pub(crate) r_top: f64,
    pub(crate) margin: f64,
}

// Integrals of radius^2, y*radius^2, y^2*radius^2 and radius^4 over y.
// Multiplying by pi gives volume and the moments needed for both inertias.
#[derive(Default)]
struct DiskMoments {
    area: f64,
    first: f64,
    second: f64,
    fourth: f64,
}
impl DiskMoments {
    fn line(&mut self, y: f64, h: f64, a: f64, b: f64) {
        let (aa, ab, bb) = (a * a, a * b, b * b);
        let area = h * (aa + ab + bb) / 3.;
        let first = h * h * (aa + 2. * ab + 3. * bb) / 12.;
        self.area += area;
        self.first += y * area + first;
        self.second += y * y * area + 2. * y * first + h * h * h * (aa + 3. * ab + 6. * bb) / 30.;
        self.fourth += h * (aa * aa + aa * ab + aa * bb + ab * bb + bb * bb) / 5.;
    }
    // Radius a + r*sqrt(1-z^2), y = center + r*z. The only non-polynomial
    // primitives needed are integrals of z^k sqrt(1-z^2) for k = 0,1,2.
    fn arc(&mut self, center: f64, a: f64, r: f64, lo: f64, hi: f64) {
        let primitive = |z: f64| {
            let q = sqrt_f64(max_f64(0., 1. - z * z));
            // Half-angle reduction keeps the atan series within tan(pi/8).
            let angle = if a == 0. {
                0.
            } else {
                let t = z / (1. + q);
                let u = t / (1. + sqrt_f64(1. + t * t));
                4. * (u - u * u * u * crate::precision::atan_tail(u * u))
            };
            let i0 = (angle + z * q) * 0.5;
            let i1 = -q * q * q / 3.;
            let i2 = (angle - z * q * (1. - 2. * z * z)) / 8.;
            let z2 = z * z;
            let z3 = z * z2;
            let z5 = z2 * z3;
            let (aa, ar, rr) = (a * a, a * r, r * r);
            let area = aa * z + 2. * ar * i0 + rr * (z - z3 / 3.);
            let first = aa * z2 / 2. + 2. * ar * i1 + rr * (z2 / 2. - z2 * z2 / 4.);
            let second = aa * z3 / 3. + 2. * ar * i2 + rr * (z3 / 3. - z5 / 5.);
            let fourth = aa * aa * z
                + 4. * aa * ar * i0
                + 6. * aa * rr * (z - z3 / 3.)
                + 4. * ar * rr * (i0 - i2)
                + rr * rr * (z - 2. * z3 / 3. + z5 / 5.);
            [area, first, second, fourth]
        };
        let [a0, b0, c0, d0] = primitive(lo);
        let [a1, b1, c1, d1] = primitive(hi);
        let area = r * (a1 - a0);
        let first = r * r * (b1 - b0);
        self.area += area;
        self.first += center * area + first;
        self.second += center * center * area + 2. * center * first + r * r * r * (c1 - c0);
        self.fourth += r * (d1 - d0);
    }
}
impl CoreFrustum {
    // Unit outward normal at the line/arc tangencies in (radius, y).
    pub(crate) fn tangent_normal(self) -> (f64, f64) {
        let h = max_f64(0., self.y_top - self.y_bot);
        let d = self.r_bot - self.r_top;
        let len = sqrt_f64(h * h + d * d);
        if len == 0. {
            (1., 0.)
        } else {
            (h / len, d / len)
        }
    }
    fn moments(self) -> DiskMoments {
        let mut m = DiskMoments::default();
        let r = self.margin;
        if r == 0.0 {
            m.line(self.y_bot, self.y_top - self.y_bot, self.r_bot, self.r_top);
            return m;
        }
        let (nx, ny) = self.tangent_normal();
        m.arc(self.y_bot, self.r_bot, r, -1., ny);
        m.arc(self.y_top, self.r_top, r, ny, 1.);
        m.line(
            self.y_bot + r * ny,
            max_f64(0., self.y_top - self.y_bot),
            self.r_bot + r * nx,
            self.r_top + r * nx,
        );
        m
    }

    /// Exact local support point of the shrunken core frustum.
    fn support_point(&self, dir: Vec3) -> Vec3 {
        let dx = f64::from(dir.x);
        let dy = f64::from(dir.y);
        let dz = f64::from(dir.z);
        let o = sqrt_f64(dx * dx + dz * dz);
        let height = self.y_top - self.y_bot;
        if o > 0.0 {
            let inv_o = 1.0 / o;
            let diff = (self.r_top - self.r_bot) * o + height * dy;
            if diff > 0.0 {
                Vec3::new(
                    (self.r_top * dx * inv_o) as f32,
                    self.y_top as f32,
                    (self.r_top * dz * inv_o) as f32,
                )
                .flush_subnormal()
            } else if diff < 0.0 {
                Vec3::new(
                    (self.r_bot * dx * inv_o) as f32,
                    self.y_bot as f32,
                    (self.r_bot * dz * inv_o) as f32,
                )
                .flush_subnormal()
            } else if self.r_top == self.r_bot {
                Vec3::new(
                    (self.r_top * dx * inv_o) as f32,
                    (0.5 * (self.y_top + self.y_bot)) as f32,
                    (self.r_top * dz * inv_o) as f32,
                )
                .flush_subnormal()
            } else if self.r_top >= self.r_bot {
                Vec3::new(
                    (self.r_top * dx * inv_o) as f32,
                    self.y_top as f32,
                    (self.r_top * dz * inv_o) as f32,
                )
                .flush_subnormal()
            } else {
                Vec3::new(
                    (self.r_bot * dx * inv_o) as f32,
                    self.y_bot as f32,
                    (self.r_bot * dz * inv_o) as f32,
                )
                .flush_subnormal()
            }
        } else if dy > 0.0 {
            Vec3::new(0.0, self.y_top as f32, 0.0).flush_subnormal()
        } else if dy < 0.0 {
            Vec3::new(0.0, self.y_bot as f32, 0.0).flush_subnormal()
        } else {
            Vec3::new(0.0, (0.5 * (self.y_top + self.y_bot)) as f32, 0.0).flush_subnormal()
        }
    }

    /// Exact projection of `p` onto the shrunken core frustum in `f64`.
    /// Returns `(closest_point, outward_unit_normal, inside)`.
    fn project_f64(&self, p: DVec3) -> (DVec3, DVec3, bool) {
        let yt = self.y_top;
        let yb = self.y_bot;
        let rt = self.r_top;
        let rb = self.r_bot;
        let rho = sqrt_f64(p.x * p.x + p.z * p.z);
        let (rx, rz) = if rho > 0.0 {
            (p.x / rho, p.z / rho)
        } else {
            (1.0, 0.0)
        };
        let height = yt - yb;
        let dr = rt - rb;
        // Degenerate single-point core (inscribed sphere limit).
        if height <= 1.0e-12 && rt <= 1.0e-12 && rb <= 1.0e-12 {
            let c = DVec3::new(0.0, 0.5 * (yt + yb), 0.0);
            let delta = p - c;
            let n = if delta.length_squared() > 0.0 {
                delta * (1.0 / sqrt(delta.length_squared()))
            } else {
                DVec3::new(0.0, 1.0, 0.0)
            };
            return (c, n, delta.length_squared() == 0.0);
        }
        // Degenerate thin horizontal disk core (y_top == y_bot, r > 0).
        if height <= 1.0e-12 {
            let r_max = max_f64(rt, rb);
            let yc = 0.5 * (yt + yb);
            if rho <= r_max {
                // Keep exact radial coordinates so `p - q` cannot acquire radial ULP noise.
                let q = DVec3::new(p.x, yc, p.z);
                let dy = p.y - yc;
                let n = if dy >= 0.0 {
                    DVec3::new(0.0, 1.0, 0.0)
                } else {
                    DVec3::new(0.0, -1.0, 0.0)
                };
                return (q, n, dy == 0.0);
            }
            let q = DVec3::new(rx * r_max, yc, rz * r_max);
            let delta = p - q;
            let d2 = delta.length_squared();
            let n = if d2 > 0.0 {
                delta * (1.0 / sqrt(d2))
            } else {
                DVec3::new(rx, 0.0, rz)
            };
            return (q, n, false);
        }

        let side_len = sqrt_f64(dr * dr + height * height);
        let n_side_r = height / side_len;
        let n_side_y = -dr / side_len;

        let d_top = p.y - yt;
        let d_bot = yb - p.y;
        let d_side = (rho - rb) * n_side_r + (p.y - yb) * n_side_y;

        let inside = d_top <= 0.0 && d_bot <= 0.0 && d_side <= 0.0;
        let side_normal = DVec3::new(rx * n_side_r, n_side_y, rz * n_side_r);

        if inside {
            let depth_top = -d_top;
            let depth_bot = -d_bot;
            let depth_side = -d_side;
            if depth_top <= depth_bot && depth_top <= depth_side {
                return (DVec3::new(p.x, yt, p.z), DVec3::new(0.0, 1.0, 0.0), true);
            } else if depth_bot <= depth_side {
                return (DVec3::new(p.x, yb, p.z), DVec3::new(0.0, -1.0, 0.0), true);
            } else {
                let qr = rho + depth_side * n_side_r;
                let qy = p.y + depth_side * n_side_y;
                return (DVec3::new(rx * qr, qy, rz * qr), side_normal, true);
            }
        }

        let top_r = clamp_f64(rho, 0.0, rt);
        let top_d2 = (rho - top_r) * (rho - top_r) + (p.y - yt) * (p.y - yt);

        let bot_r = clamp_f64(rho, 0.0, rb);
        let bot_d2 = (rho - bot_r) * (rho - bot_r) + (p.y - yb) * (p.y - yb);

        let t_side = clamp_f64(
            ((rho - rb) * dr + (p.y - yb) * height) / (side_len * side_len),
            0.0,
            1.0,
        );
        let side_r = rb + dr * t_side;
        let side_y = yb + height * t_side;
        let side_d2 = (rho - side_r) * (rho - side_r) + (p.y - side_y) * (p.y - side_y);

        let (qr, qy, fallback_n) = if side_d2 <= top_d2 && side_d2 <= bot_d2 {
            (side_r, side_y, side_normal)
        } else if top_d2 <= bot_d2 {
            (top_r, yt, DVec3::new(0.0, 1.0, 0.0))
        } else {
            (bot_r, yb, DVec3::new(0.0, -1.0, 0.0))
        };
        let q = DVec3::new(rx * qr, qy, rz * qr);
        let delta = p - q;
        let n = if delta.length_squared() > 0.0 {
            delta * (1.0 / sqrt(delta.length_squared()))
        } else {
            fallback_n
        };
        (q, n, false)
    }

    /// Exact local-space ray intersection for a sharp frustum (`margin == 0`).
    fn raycast_sharp(&self, o: DVec3, d: DVec3) -> Option<(f64, Vec3)> {
        let yt = self.y_top;
        let yb = self.y_bot;
        let rt = self.r_top;
        let rb = self.r_bot;
        let height = yt - yb;
        let y_eps = 1.0e-9 * max_f64(1.0, height);
        let mut best: Option<(f64, Vec3)> = None;
        let mut keep = |cand: Option<(f64, Vec3)>| {
            if let Some((t, _)) = cand
                && t.is_finite()
                && t >= 0.0
                && best.is_none_or(|(b, _)| t < b)
            {
                best = cand;
            }
        };

        // Top and bottom planar caps.
        if d.y < 0.0 && rt > 0.0 {
            let t = (yt - o.y) / d.y;
            if t >= 0.0 {
                let p = o + (d * t);
                if p.x * p.x + p.z * p.z <= rt * rt {
                    keep(Some((t, Vec3::Y)));
                }
            }
        } else if d.y > 0.0 && rb > 0.0 {
            let t = (yb - o.y) / d.y;
            if t >= 0.0 {
                let p = o + (d * t);
                if p.x * p.x + p.z * p.z <= rb * rb {
                    keep(Some((t, -Vec3::Y)));
                }
            }
        }

        // Explicit cone apex tests when top_radius == 0 or bottom_radius == 0 so axial rays
        // cannot miss due to catastrophic discriminant cancellation at b^2 - a*c == 0.
        let d_len2 = d.length_squared();
        if d_len2 > 0.0 {
            if rt == 0.0 && d.y <= 0.0 {
                let apex = DVec3::new(0.0, yt, 0.0);
                let rel = apex - o;
                let t_ap = rel.dot(d) / d_len2;
                if t_ap >= 0.0 {
                    let miss2 = ((o + (d * t_ap)) - apex).length_squared();
                    if miss2 <= 1.0e-18 * max_f64(1.0, rel.length_squared()) {
                        let n = if d.x * d.x + d.z * d.z <= 1.0e-18 * d_len2 {
                            Vec3::Y
                        } else {
                            let radial_in = DVec3::new(-d.x, 0.0, -d.z);
                            let side_slope = rb / height;
                            let r_len = sqrt_f64(radial_in.length_squared());
                            unit(DVec3::new(radial_in.x, side_slope * r_len, radial_in.z))
                        };
                        keep(Some((t_ap, n)));
                    }
                }
            }
            if rb == 0.0 && d.y >= 0.0 {
                let apex = DVec3::new(0.0, yb, 0.0);
                let rel = apex - o;
                let t_ap = rel.dot(d) / d_len2;
                if t_ap >= 0.0 {
                    let miss2 = ((o + (d * t_ap)) - apex).length_squared();
                    if miss2 <= 1.0e-18 * max_f64(1.0, rel.length_squared()) {
                        let n = if d.x * d.x + d.z * d.z <= 1.0e-18 * d_len2 {
                            -Vec3::Y
                        } else {
                            let radial_in = DVec3::new(-d.x, 0.0, -d.z);
                            let side_slope = rt / height;
                            let r_len = sqrt_f64(radial_in.length_squared());
                            unit(DVec3::new(radial_in.x, -side_slope * r_len, radial_in.z))
                        };
                        keep(Some((t_ap, n)));
                    }
                }
            }
        }

        if height <= 1.0e-12 {
            return best;
        }

        // Conical/frustum side surface: x(t)^2 + z(t)^2 = r(y(t))^2, y(t) in [yb, yt].
        let slope = (rt - rb) / height;
        let r0 = rb + slope * (o.y - yb);
        let k = slope * d.y;
        let a = d.x * d.x + d.z * d.z - k * k;
        let b = o.x * d.x + o.z * d.z - r0 * k;
        let c = o.x * o.x + o.z * o.z - r0 * r0;

        let mut test_root = |t: f64| {
            if !t.is_finite() || t < 0.0 {
                return;
            }
            let p = o + (d * t);
            if p.y < yb - y_eps || p.y > yt + y_eps {
                return;
            }
            let radial = sqrt_f64(p.x * p.x + p.z * p.z);
            let n_d = if radial > 1.0e-12 {
                DVec3::new(p.x, -slope * radial, p.z)
            } else if rt == 0.0 && p.y >= 0.5 * (yb + yt) {
                DVec3::new(0.0, 1.0, 0.0)
            } else if rb == 0.0 && p.y <= 0.5 * (yb + yt) {
                DVec3::new(0.0, -1.0, 0.0)
            } else {
                DVec3::new(1.0, 0.0, 0.0)
            };
            if n_d.dot(d) <= 0.0 {
                keep(Some((t, unit(n_d))));
            }
        };

        let disc = b * b - a * c;
        let disc_scale = max_f64(b * b, abs_f64(a * c));
        if disc >= -1.0e-12 * disc_scale {
            let sd = sqrt(max_f64(0.0, disc));
            if a == 0.0 {
                if b != 0.0 {
                    test_root(-0.5 * c / b);
                }
            } else {
                let q = if b < 0.0 { -b + sd } else { -b - sd };
                test_root(q / a);
                if q != 0.0 {
                    test_root(c / q);
                }
            }
        }
        best
    }
}

/// Right circular frustum along local Y with bottom cap at `-half_height` and top cap at
/// `+half_height`.
///
/// Supports equal radii (reducing to a regular cylinder), `top_radius == 0.0` (upright cone),
/// `bottom_radius == 0.0` (inverted cone), and genuine Minkowski spherical rounding via
/// `convex_radius` (inset frustum core dilated by a sphere of radius `convex_radius`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct TaperedCylinder3d {
    /// Half-height along local Y (`>= MIN_SHAPE_THICKNESS_3D * 0.5`).
    pub half_height: f32,
    /// Top cap radius at `y = +half_height` (`>= 0.0`).
    pub top_radius: f32,
    /// Bottom cap radius at `y = -half_height` (`>= 0.0`).
    pub bottom_radius: f32,
    /// Nonnegative convex rounding margin (`0.0 <= convex_radius <= inradius`).
    pub convex_radius: f32,
}

impl TaperedCylinder3d {
    /// Constructs a validated tapered cylinder (frustum or cone) centered at the local origin.
    pub fn try_new(
        half_height: f32,
        top_radius: f32,
        bottom_radius: f32,
        convex_radius: f32,
    ) -> Result<Self, PhysicsError> {
        let s = Self {
            half_height: flush_subnormal_f32(half_height),
            top_radius: flush_subnormal_f32(top_radius),
            bottom_radius: flush_subnormal_f32(bottom_radius),
            convex_radius: flush_subnormal_f32(convex_radius),
        };
        s.validate()?;
        Ok(s)
    }

    /// Constructs a sharp frustum (`convex_radius = 0.0`).
    pub fn try_sharp(
        half_height: f32,
        top_radius: f32,
        bottom_radius: f32,
    ) -> Result<Self, PhysicsError> {
        Self::try_new(half_height, top_radius, bottom_radius, 0.0)
    }

    /// Constructs an upright cone (`top_radius = 0.0`, `bottom_radius = radius`, `convex_radius = 0.0`).
    pub fn try_cone(half_height: f32, bottom_radius: f32) -> Result<Self, PhysicsError> {
        Self::try_new(half_height, 0.0, bottom_radius, 0.0)
    }

    /// Computes the inset core frustum so `MinkowskiSum(core, Sphere(convex_radius))` is tangent
    /// to the outer frustum's caps and slanted wall.
    pub(crate) fn core_frustum(&self) -> CoreFrustum {
        let h = f64::from(self.half_height);
        let rt = f64::from(self.top_radius);
        let rb = f64::from(self.bottom_radius);
        let r = f64::from(self.convex_radius);
        if r <= 0.0 {
            return CoreFrustum {
                y_bot: -h,
                y_top: h,
                r_bot: rb,
                r_top: rt,
                margin: 0.0,
            };
        }
        // Equal caps include the disk, segment and point limits of a rounded cylinder.
        if rt == rb {
            return CoreFrustum {
                y_bot: -(h - r),
                y_top: h - r,
                r_bot: rb - r,
                r_top: rt - r,
                margin: r,
            };
        }
        let height = 2.0 * h;
        let dr = rt - rb;
        let side_len = sqrt_f64(dr * dr + height * height);
        let n_r = height / side_len;
        let n_y = -dr / side_len;

        let mut y_top = h - r;
        let mut r_top = rt - r * (1.0 - n_y) / n_r;
        if r_top < 0.0 {
            r_top = 0.0;
            if n_y > 0.0 {
                y_top = h + (rt * n_r - r) / n_y;
            }
        }

        let mut y_bot = -h + r;
        let mut r_bot = rb - r * (1.0 + n_y) / n_r;
        if r_bot < 0.0 {
            r_bot = 0.0;
            if n_y < 0.0 {
                y_bot = -h + (rb * n_r - r) / n_y;
            }
        }

        CoreFrustum {
            y_bot,
            y_top,
            r_bot,
            r_top,
            margin: r,
        }
    }

    /// Revalidates all public fields.
    pub fn validate(&self) -> Result<(), PhysicsError> {
        if !self.half_height.is_finite()
            || !self.top_radius.is_finite()
            || !self.bottom_radius.is_finite()
            || !self.convex_radius.is_finite()
        {
            return Err(PhysicsError::NonFinite);
        }
        let min_half = MIN_SHAPE_THICKNESS_3D * 0.5;
        let max_r = max_f32(self.top_radius, self.bottom_radius);
        if self.half_height < min_half
            || self.top_radius < 0.0
            || self.bottom_radius < 0.0
            || max_r < min_half
        {
            return Err(PhysicsError::DegenerateShape);
        }
        if self.convex_radius < 0.0 || self.convex_radius > min_f32(self.half_height, max_r) {
            return Err(PhysicsError::InvalidParameter);
        }
        if self.convex_radius > 0.0 {
            let core = self.core_frustum();
            if !core.y_bot.is_finite()
                || !core.y_top.is_finite()
                || !core.r_bot.is_finite()
                || !core.r_top.is_finite()
                || core.y_bot > core.y_top + 1.0e-7
            {
                return Err(PhysicsError::InvalidParameter);
            }
        }
        Ok(())
    }

    /// Returns a regular [`Cylinder3d`] when both cap radii match exactly and `convex_radius == 0`.
    #[inline]
    pub(crate) fn simple(self) -> Option<Shape3d> {
        if self.top_radius == self.bottom_radius && self.convex_radius == 0.0 {
            Some(Shape3d::Cylinder(Cylinder3d {
                half_height: self.half_height,
                radius: self.top_radius,
            }))
        } else {
            None
        }
    }

    /// Volume of the solid including its circular fillets.
    pub fn volume(&self) -> f64 {
        PI * self.core_frustum().moments().area
    }

    /// Axial center of mass of the complete solid in local coordinates.
    pub fn center_of_mass_y(&self) -> f64 {
        let m = self.core_frustum().moments();
        if m.area > 0. { m.first / m.area } else { 0. }
    }

    /// Radius of the actual revolved profile, including the rounded rims.
    pub fn radius_at_y(&self, y: f64) -> f64 {
        let core = self.core_frustum();
        let (nx, ny) = core.tangent_normal();
        let r = core.margin;
        let local = y - r * ny;
        if local <= core.y_bot || local >= core.y_top {
            let (center, a) = if local <= core.y_bot {
                (core.y_bot, core.r_bot)
            } else {
                (core.y_top, core.r_top)
            };
            let h = y - center;
            if abs_f64(h) > r {
                return 0.;
            }
            return a + sqrt_f64(max_f64(0., (r - h) * (r + h)));
        }
        let u = (local - core.y_bot) / (core.y_top - core.y_bot);
        core.r_bot * (1. - u) + core.r_top * u + r * nx
    }

    /// Exact analytic support point on the outer surface (shrunken core + spherical
    /// `convex_radius` dilation) along local direction `dir`.
    pub fn support_point(&self, dir: Vec3) -> Vec3 {
        let core = self.core_frustum();
        let base = core.support_point(dir);
        if self.convex_radius > 0.0 {
            let n = dir.normalize_or_zero();
            (base + n * self.convex_radius).flush_subnormal()
        } else {
            base
        }
    }

    /// Exact analytic mass, center of mass, and principal inertia tensor about the COM.
    pub(crate) fn mass(&self, density: f32) -> MassProperties3d {
        let m = self.core_frustum().moments();
        let factor = PI * f64::from(density);
        let mass = factor * m.area;
        let y_cm = m.first / m.area;
        let i_yy = factor * m.fourth * 0.5;
        let i_xx = factor * (m.second - y_cm * m.first) + 0.5 * i_yy;
        MassProperties3d::new(
            mass as f32,
            Vec3::new(0.0, flush_subnormal_f32(y_cm as f32), 0.0),
            SymMat3::from_diagonal(Vec3::new(i_xx as f32, i_yy as f32, i_xx as f32)),
        )
    }

    /// Exact containment check in local space (inclusive of boundary), honoring `convex_radius`.
    pub(crate) fn contains_local(&self, p: Vec3) -> bool {
        if self.convex_radius <= 0.0 {
            let h = f64::from(self.half_height);
            let py = f64::from(p.y);
            if py < -h || py > h {
                return false;
            }
            let r = self.radius_at_y(py);
            let px = f64::from(p.x);
            let pz = f64::from(p.z);
            return px * px + pz * pz <= r * r;
        }
        let core = self.core_frustum();
        let pd = wide(p);
        let (q, _, inside_core) = core.project_f64(pd);
        inside_core || (pd - q).length_squared() <= core.margin * core.margin
    }

    /// Closest boundary point, outward unit normal, and containment flag in local space,
    /// honoring Minkowski `convex_radius` dilation.
    pub(crate) fn project_wide(&self, p: DVec3) -> (DVec3, Vec3, bool) {
        let core = self.core_frustum();
        let (q, n_core, inside) = core.project_f64(p);
        let delta = if inside { q - p } else { p - q };
        let d2 = delta.length_squared();
        let n = if d2 > 0. {
            delta * (1. / sqrt(d2))
        } else {
            n_core
        };
        (
            q + n * core.margin,
            unit(n),
            inside || d2 <= core.margin * core.margin,
        )
    }

    /// Exact local-space ray intersection for a ray starting outside the frustum, honoring
    /// Minkowski `convex_radius` rounding and exact cone-apex incidence.
    pub(crate) fn raycast_local(&self, o: DVec3, d: DVec3) -> Option<(f64, Vec3)> {
        let core = self.core_frustum();
        if core.margin <= 0.0 {
            return core.raycast_sharp(o, d);
        }
        let d_len2 = d.length_squared();
        if d_len2 <= 0.0 || !d_len2.is_finite() {
            return None;
        }
        let d_len = sqrt(d_len2);
        let inv_d_len = 1.0 / d_len;
        let r = core.margin;

        // Clip ray against local AABB of MinkowskiSum(core, Sphere(r)) in f64.
        let max_rad = max_f64(core.r_top, core.r_bot) + r;
        let lo = [-max_rad, core.y_bot - r, -max_rad];
        let hi = [max_rad, core.y_top + r, max_rad];
        let mut t_lo = 0.0_f64;
        let mut t_hi = f64::INFINITY;
        for (oi, di, l, h) in [
            (o.x, d.x, lo[0], hi[0]),
            (o.y, d.y, lo[1], hi[1]),
            (o.z, d.z, lo[2], hi[2]),
        ] {
            if di == 0.0 {
                if oi < l || oi > h {
                    return None;
                }
            } else {
                let a = (l - oi) / di;
                let b = (h - oi) / di;
                let (e0, e1) = if a <= b { (a, b) } else { (b, a) };
                t_lo = max_f64(t_lo, e0);
                t_hi = min_f64(t_hi, e1);
                if t_lo > t_hi {
                    return None;
                }
            }
        }
        if !t_hi.is_finite() {
            return None;
        }

        // Convex 1-Lipschitz distance function g(t) = dist(o + t*d, core) - r.
        let eval = |t: f64| -> (f64, DVec3) {
            let p = o + (d * t);
            let (q, n, inside) = core.project_f64(p);
            if inside {
                (-r, n)
            } else {
                let delta = p - q;
                let dist = sqrt(delta.length_squared());
                let out_n = if dist > 0.0 { delta * (1.0 / dist) } else { n };
                (dist - r, out_n)
            }
        };

        let tol = 1.0e-12 * max_f64(1.0, max_f64(max_rad, core.y_top - core.y_bot));
        let mut t = t_lo;
        // Phase 1: fast exact sphere-tracing (guaranteed never to overshoot convex surface).
        for _ in 0..32 {
            let (sd, n) = eval(t);
            if sd <= tol {
                if n.dot(d) <= 1.0e-9 * d_len {
                    return Some((t, unit(n)));
                }
                return None;
            }
            // Convexity early-out: if already moving away from core, g(t) strictly increases.
            if n.dot(d) >= 0.0 {
                return None;
            }
            t += sd * inv_d_len;
            if t > t_hi + tol * inv_d_len {
                return None;
            }
        }

        // Phase 2 (grazing tangency fallback): g(t) is convex on [t, t_hi], so its derivative
        // g'(t) = n(t) · d is monotonically non-decreasing. Bisect g'(t) = 0 to find the
        // exact closest point along the ray, then bisect the entry root if g(t_min) <= 0.
        let mut a = t;
        let mut b = t_hi;
        for _ in 0..54 {
            let mid = 0.5 * (a + b);
            let (sd, n) = eval(mid);
            if sd <= 0.0 {
                // Strictly inside or on surface: bracketed entry root on [t, mid]!
                b = mid;
                break;
            }
            if n.dot(d) < 0.0 {
                a = mid;
            } else {
                b = mid;
            }
        }
        let (sd_end, _) = eval(b);
        if sd_end > tol {
            return None;
        }
        // Bisect root g(t) = 0 on [t, b] where g(t) > 0 and g(b) <= tol.
        let mut lo_t = t;
        let mut hi_t = b;
        for _ in 0..54 {
            let mid = 0.5 * (lo_t + hi_t);
            let (sd, _) = eval(mid);
            if sd > 0.0 {
                lo_t = mid;
            } else {
                hi_t = mid;
            }
        }
        let hit_t = 0.5 * (lo_t + hi_t);
        let (_, n) = eval(hit_t);
        Some((hit_t, unit(n)))
    }

    /// Outward side normal for a given horizontal unit direction `(nx, 0, nz)`.
    pub(crate) fn side_normal_from_xz(&self, xz: Vec3) -> Vec3 {
        let tan_alpha = (self.bottom_radius - self.top_radius) / (2.0 * self.half_height);
        unit(wide(Vec3::new(xz.x, tan_alpha, xz.z)))
    }
}

impl ConvexSupport3d for TaperedCylinder3d {
    fn support(&self, dir: Vec3) -> Vec3 {
        self.core_frustum().support_point(dir)
    }

    fn radius(&self) -> f32 {
        self.convex_radius
    }

    fn is_valid(&self) -> bool {
        self.validate().is_ok()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        Box3d, Cylinder3d, EmptyShape3d, OffsetCenterOfMassShape3d, RayCastOptions3d, Shape3d,
        Sphere3d, cast_shape_3d, collide_shapes_3d, point_in_shape_3d, project_point_3d,
        raycast_shape_3d, raycast_shape_3d_with_options, submerged_volume_3d,
    };
    use alloc::sync::Arc;
    use baryx_foundation::{
        bvh::Ray3d,
        math::{Aabb3, Quat, Transform3, abs_f32},
        simd::SimdMode,
    };

    #[test]
    fn frustum_and_cone_volume_com_and_inertia_match_analytical_formulas() {
        let h = 1.5_f32;
        let rt = 0.4_f32;
        let rb = 1.2_f32;
        let tc = TaperedCylinder3d::try_sharp(h, rt, rb).unwrap();
        let expected_v = (PI / 3.0)
            * (2.0 * h as f64)
            * (rb as f64 * rb as f64 + rb as f64 * rt as f64 + rt as f64 * rt as f64);
        assert!((tc.volume() - expected_v).abs() < 1.0e-12);
        let props = Shape3d::TaperedCylinder(tc).compute_mass_properties(2.0);
        assert!(abs_f32(props.mass - (expected_v * 2.0) as f32) < 1.0e-5);
        let expected_y_cm = (h as f64 / 2.0)
            * ((rb as f64 * rb as f64 + 2.0 * rb as f64 * rt as f64 + 3.0 * rt as f64 * rt as f64)
                / (rb as f64 * rb as f64 + rb as f64 * rt as f64 + rt as f64 * rt as f64))
            - h as f64;
        assert!((tc.center_of_mass_y() - expected_y_cm).abs() < 1.0e-12);
        assert!(abs_f32(props.center.y - expected_y_cm as f32) < 1.0e-6);

        // Upright cone (top_radius == 0): V = 1/3 pi H r^2, y_cm = -h/2, Iyy = 3/10 m r^2,
        // Ixx = 3/20 m r^2 + 3/80 m H^2.
        let cone = TaperedCylinder3d::try_cone(2.0, 1.0).unwrap();
        let cp = Shape3d::TaperedCylinder(cone).compute_mass_properties(1.0);
        let m = cp.mass as f64;
        let h_full = 4.0_f64;
        assert!((m - PI * h_full / 3.0).abs() < 1.0e-5);
        assert!(abs_f32(cp.center.y + 1.0) < 1.0e-6);
        assert!((cp.inertia.yy as f64 - 0.3 * m).abs() < 1.0e-5);
        assert!((cp.inertia.xx as f64 - (0.15 * m + 0.0375 * m * h_full * h_full)).abs() < 1.0e-5);
        assert_eq!(cp.inertia.xx, cp.inertia.zz);

        // Inverted cone (bottom_radius == 0): y_cm = +h/2.
        let inv_cone = TaperedCylinder3d::try_new(2.0, 1.0, 0.0, 0.0).unwrap();
        let icp = Shape3d::TaperedCylinder(inv_cone).compute_mass_properties(1.0);
        assert!(abs_f32(icp.center.y - 1.0) < 1.0e-6);
        assert!(abs_f32(icp.mass - cp.mass) < 1.0e-5);
        assert!(abs_f32(icp.inertia.xx - cp.inertia.xx) < 1.0e-5);
        assert!(abs_f32(icp.inertia.yy - cp.inertia.yy) < 1.0e-5);

        // Equal radii match regular Cylinder3d.
        let eq = TaperedCylinder3d::try_sharp(1.2, 0.7, 0.7).unwrap();
        let cyl = Cylinder3d::try_new(1.2, 0.7).unwrap();
        let ep = Shape3d::TaperedCylinder(eq).compute_mass_properties(3.0);
        let yp = Shape3d::Cylinder(cyl).compute_mass_properties(3.0);
        assert!(abs_f32(ep.mass - yp.mass) < 1.0e-5);
        assert!(abs_f32(ep.inertia.xx - yp.inertia.xx) < 1.0e-5);
        assert!(abs_f32(ep.inertia.yy - yp.inertia.yy) < 1.0e-5);
    }

    #[test]
    fn tapered_cylinder_support_raycast_projection_buoyancy_and_collision() {
        // Sharp frustum (`try_sharp` => convex_radius == 0.0) preserves exact sharp corners.
        let sharp = TaperedCylinder3d::try_sharp(1.0, 0.25, 1.0).unwrap();
        let sharp_shape = Shape3d::TaperedCylinder(sharp);
        let tf = Transform3::IDENTITY;

        assert_eq!(sharp.support_point(Vec3::Y), Vec3::new(0.0, 1.0, 0.0));
        assert_eq!(sharp.support_point(-Vec3::Y), Vec3::new(0.0, -1.0, 0.0));
        assert_eq!(sharp.support_point(Vec3::X), Vec3::new(1.0, -1.0, 0.0));
        let p_up = sharp.support_point(Vec3::new(0.1, 1.0, 0.0));
        assert!((p_up - Vec3::new(0.25, 1.0, 0.0)).length() < 1.0e-5);

        // Rounded frustum (`convex_radius = 0.08`) has genuine Minkowski-rounded corners:
        // flat top/bottom caps still sit at +/-half_height, while the sharp bottom rim corner
        // (1.0, -1.0, 0.0) is outside the rounded surface.
        let tc = TaperedCylinder3d::try_new(1.0, 0.25, 1.0, 0.08).unwrap();
        let shape = Shape3d::TaperedCylinder(tc);
        assert!((tc.support_point(Vec3::Y) - Vec3::new(0.0, 1.0, 0.0)).length() < 1.0e-5);
        assert!((tc.support_point(-Vec3::Y) - Vec3::new(0.0, -1.0, 0.0)).length() < 1.0e-5);
        let sup_x = tc.support_point(Vec3::X);
        assert!(sup_x.x < 1.0 - 1.0e-3 && sup_x.y > -1.0 + 0.07, "{sup_x:?}");
        assert!(point_in_shape_3d(
            &sharp_shape,
            tf,
            Vec3::new(0.99, -0.99, 0.0)
        ));
        assert!(!point_in_shape_3d(&shape, tf, Vec3::new(0.99, -0.99, 0.0)));
        // Slanted wall midpoint still lies on the exact outer wall.
        let side_n = tc.side_normal_from_xz(Vec3::X);
        let wall_mid = Vec3::new(0.625, 0.0, 0.0);
        assert!(point_in_shape_3d(&shape, tf, wall_mid - side_n * 1.0e-4));
        assert!(!point_in_shape_3d(&shape, tf, wall_mid + side_n * 1.0e-3));

        // Containment & projection.
        assert!(point_in_shape_3d(&shape, tf, Vec3::ZERO));
        assert!(!point_in_shape_3d(&shape, tf, Vec3::new(0.5, 0.9, 0.0)));
        let proj = project_point_3d(&shape, tf, Vec3::new(0.0, 2.0, 0.0), SimdMode::Auto);
        assert!(!proj.inside);
        assert!(abs_f32(proj.distance - 1.0) < 1.0e-5);
        assert!((proj.normal - Vec3::Y).length() < 1.0e-5);

        // Raycast from side (y = 0 => radius = 0.625 on both sharp and rounded walls).
        let ray = Ray3d {
            origin: Vec3::new(3.0, 0.0, 0.0),
            dir: -Vec3::X,
            max_t: 10.0,
        };
        for s in [&sharp_shape, &shape] {
            let hit = raycast_shape_3d(s, tf, ray, SimdMode::Auto).unwrap();
            assert!(abs_f32(hit.t - (3.0 - 0.625)) < 1.0e-4, "{hit:?}");
            assert!(hit.normal.x > 0.0 && hit.normal.y > 0.0);

            // Interior exit raycast.
            let exit = raycast_shape_3d_with_options(
                s,
                tf,
                Ray3d {
                    origin: Vec3::ZERO,
                    dir: Vec3::X,
                    max_t: 10.0,
                },
                RayCastOptions3d {
                    treat_convex_as_solid: false,
                    ..Default::default()
                },
                SimdMode::Auto,
            )
            .unwrap();
            assert!(exit.back_face);
            assert!(abs_f32(exit.t - 0.625) < 1.0e-4, "{exit:?}");
        }

        // Axial cone apex raycasts (both Gemini's (0.3, 0.7) and Codex's (1.5, 1.0) + inverted).
        for (h, r) in [(0.3_f32, 0.7_f32), (1.5_f32, 1.0_f32)] {
            let upright = Shape3d::TaperedCylinder(TaperedCylinder3d::try_cone(h, r).unwrap());
            let hit = raycast_shape_3d(
                &upright,
                tf,
                Ray3d {
                    origin: Vec3::new(0.0, h + 3.0, 0.0),
                    dir: -Vec3::Y,
                    max_t: 10.0,
                },
                SimdMode::Auto,
            )
            .expect("axial ray must hit upright cone apex");
            assert!(abs_f32(hit.t - 3.0) < 1.0e-5, "{hit:?}");
            assert!((hit.normal - Vec3::Y).length() < 1.0e-5);

            let inverted =
                Shape3d::TaperedCylinder(TaperedCylinder3d::try_new(h, r, 0.0, 0.0).unwrap());
            let inv_hit = raycast_shape_3d(
                &inverted,
                tf,
                Ray3d {
                    origin: Vec3::new(0.0, -h - 3.0, 0.0),
                    dir: Vec3::Y,
                    max_t: 10.0,
                },
                SimdMode::Auto,
            )
            .expect("axial ray must hit inverted cone apex");
            assert!(abs_f32(inv_hit.t - 3.0) < 1.0e-5, "{inv_hit:?}");
            assert!((inv_hit.normal + Vec3::Y).length() < 1.0e-5);
        }

        // Tilted TaperedCylinder3d vs HalfSpace3d with real ~2.76 mm rim penetration must never
        // return an empty manifold.
        let floor_plane = Shape3d::HalfSpace(crate::HalfSpace3d::try_new(Vec3::Y, 0.0).unwrap());
        let tilt = Quat::from_axis_angle(Vec3::Z, 0.04)
            * Quat::from_axis_angle(Vec3::Y, ::core::f32::consts::FRAC_PI_8);
        let probe_tc = TaperedCylinder3d::try_sharp(0.5, 0.4, 1.0).unwrap();
        let lowest = tilt
            .rotate(probe_tc.support_point(tilt.inv_rotate(-Vec3::Y)))
            .y;
        let tc_tf = Transform3 {
            p: Vec3::new(0.0, -lowest - 0.00276, 0.0),
            q: tilt,
        };
        let plane_m = collide_shapes_3d(
            &Shape3d::TaperedCylinder(probe_tc),
            tc_tf,
            &floor_plane,
            Transform3::IDENTITY,
            0.0,
            SimdMode::Auto,
        );
        assert!(plane_m.point_count >= 1, "tilted frustum missed HalfSpace");
        assert!(
            plane_m.points().iter().any(|p| p.separation < -0.0025),
            "expected ~2.76mm penetration, got {plane_m:?}"
        );

        // Buoyancy half-immersed up to y = 0 matches lower frustum volume (and inverted cone).
        let wet = submerged_volume_3d(&sharp_shape, tf, Vec3::ZERO, Vec3::Y).unwrap();
        let lower = TaperedCylinder3d::try_sharp(0.5, 0.625, 1.0).unwrap();
        assert!((wet.total_volume - sharp.volume()).abs() < 1.0e-6);
        assert!((wet.submerged_volume - lower.volume()).abs() < 1.0e-6);

        let inv_cone =
            Shape3d::TaperedCylinder(TaperedCylinder3d::try_new(1.0, 1.0, 0.0, 0.0).unwrap());
        let inv_wet = submerged_volume_3d(
            &inv_cone,
            Transform3 {
                p: Vec3::ZERO,
                q: Quat::from_axis_angle(Vec3::Z, 0.5),
            },
            Vec3::ZERO,
            Vec3::Y,
        )
        .unwrap();
        assert!(inv_wet.submerged_volume > 0.0 && inv_wet.submerged_volume < inv_wet.total_volume);

        // Collision against box floor yields multi-point cap contact.
        let floor = Shape3d::Box(Box3d::try_new(Vec3::new(5.0, 0.5, 5.0)).unwrap());
        let manifold = collide_shapes_3d(
            &shape,
            Transform3 {
                p: Vec3::new(0.0, 0.99, 0.0),
                q: Quat::IDENTITY,
            },
            &floor,
            Transform3 {
                p: Vec3::new(0.0, -0.5, 0.0),
                q: Quat::IDENTITY,
            },
            0.02,
            SimdMode::Auto,
        );
        assert!(manifold.point_count >= 3, "{manifold:?}");
    }

    #[test]
    fn offset_com_and_empty_shape_contracts() {
        let sphere = Arc::new(Shape3d::Sphere(Sphere3d::try_new(1.0).unwrap()));
        let offset = Vec3::new(0.0, -0.5, 0.0);
        let ocm = Shape3d::OffsetCenterOfMass(Arc::new(
            OffsetCenterOfMassShape3d::try_new(sphere.clone(), offset).unwrap(),
        ));
        let base_mp = sphere.compute_mass_properties(1.0);
        let ocm_mp = ocm.compute_mass_properties(1.0);
        assert_eq!(ocm_mp.mass, base_mp.mass);
        assert!((ocm_mp.center - offset).length() < 1.0e-6);
        // Parallel-axis theorem along Y shifts Ixx and Izz by m * d^2, leaves Iyy unchanged.
        assert!(abs_f32(ocm_mp.inertia.yy - base_mp.inertia.yy) < 1.0e-5);
        assert!(abs_f32(ocm_mp.inertia.xx - (base_mp.inertia.xx + base_mp.mass * 0.25)) < 1.0e-5);
        // Geometry AABB stays unshifted.
        assert_eq!(
            ocm.compute_aabb(Transform3::IDENTITY),
            sphere.compute_aabb(Transform3::IDENTITY)
        );

        // EmptyShape3d generates zero contacts, ray hits, casts, or projections.
        let empty = Shape3d::Empty(EmptyShape3d::try_new(Vec3::new(0.1, -0.2, 0.3)).unwrap());
        assert!(empty.is_empty());
        assert_eq!(empty.compute_aabb(Transform3::IDENTITY), Aabb3::EMPTY);
        assert!(
            raycast_shape_3d(
                &empty,
                Transform3::IDENTITY,
                Ray3d {
                    origin: Vec3::new(-2.0, 0.0, 0.0),
                    dir: Vec3::X,
                    max_t: 10.0,
                },
                SimdMode::Auto
            )
            .is_none()
        );
        assert_eq!(
            collide_shapes_3d(
                &empty,
                Transform3::IDENTITY,
                &sphere,
                Transform3::IDENTITY,
                0.02,
                SimdMode::Auto
            )
            .point_count,
            0
        );
        assert!(
            cast_shape_3d(
                &sphere,
                Transform3::IDENTITY,
                Vec3::X,
                &empty,
                Transform3::IDENTITY,
                1.0,
                SimdMode::Auto
            )
            .is_none()
        );
        assert!(
            !project_point_3d(&empty, Transform3::IDENTITY, Vec3::ZERO, SimdMode::Auto)
                .distance
                .is_finite()
        );
        let emp = empty.compute_mass_properties(1.0);
        assert_eq!(emp.mass, 1.0);
        assert_eq!(emp.center, Vec3::new(0.1, -0.2, 0.3));
    }

    #[test]
    fn disk_core_rounded_cylinder_projects_interior_points_to_caps() {
        let cyl = Cylinder3d::try_new(0.4, 0.6)
            .unwrap()
            .rounded_support(0.4)
            .unwrap();
        let shape = Shape3d::from(cyl);
        // Exact Audit B counterexample where `(p.x / rho) * rho` introduced ~3.5e-18 X residual.
        for (pt, expected_ny) in [
            (Vec3::new(0.03, 0.0, 0.07), 1.0_f32),
            (Vec3::new(0.03, 1.0e-6, 0.07), 1.0_f32),
            (Vec3::new(0.03, -1.0e-6, 0.07), -1.0_f32),
        ] {
            let proj = project_point_3d(&shape, Transform3::IDENTITY, pt, SimdMode::Auto);
            assert!(proj.is_inside, "point {pt:?} must be inside");
            assert!(
                abs_f32(proj.point.x - pt.x) < 1.0e-6 && abs_f32(proj.point.z - pt.z) < 1.0e-6,
                "disk-core interior projection drifted radially: {proj:?}"
            );
            assert!(
                abs_f32(proj.point.y - expected_ny * 0.4) < 1.0e-5,
                "disk-core interior projection must land on cap y=+/-0.4: {proj:?}"
            );
            assert!(
                abs_f32(proj.normal.y - expected_ny) < 1.0e-5,
                "disk-core interior normal must be axial: {proj:?}"
            );
        }
        // Outside the core rim (rho > r_max = 0.2) should project radially onto the torus rim.
        let rim = project_point_3d(
            &shape,
            Transform3::IDENTITY,
            Vec3::new(0.45, 0.0, 0.0),
            SimdMode::Auto,
        );
        assert!(rim.is_inside);
        assert!(abs_f32(rim.point.x - 0.6) < 1.0e-5 && abs_f32(rim.point.y) < 1.0e-5);
    }
}
