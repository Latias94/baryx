//! Right circular frustum (tapered cylinder / cone) along local Y and its exact analytic geometry.
use crate::{
    ConvexSupport3d, Cylinder3d, MIN_SHAPE_THICKNESS_3D, MassProperties3d, Shape3d,
    precision::{Vector64, sqrt, wide},
    unit_or,
};
use baryx_foundation::{
    error::PhysicsError,
    math::{
        Aabb3, DVec3, Quat, SymMat3, Vec3, clamp_f64, flush_subnormal_f32, max_f32, min_f32,
        sqrt_f32, sqrt_f64,
    },
};
use core::f64::consts::PI;

/// Right circular frustum along local Y with bottom cap at `-half_height` and top cap at
/// `+half_height`.
///
/// Supports equal radii (reducing to a regular cylinder), `top_radius == 0.0` (upright cone),
/// and `bottom_radius == 0.0` (inverted cone).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct TaperedCylinder3d {
    /// Half-height along local Y (`>= MIN_SHAPE_THICKNESS_3D * 0.5`).
    pub half_height: f32,
    /// Top cap radius at `y = +half_height` (`>= 0.0`).
    pub top_radius: f32,
    /// Bottom cap radius at `y = -half_height` (`>= 0.0`).
    pub bottom_radius: f32,
    /// Nonnegative convex rounding margin (`0.0 <= convex_radius <= min(half_height, max_radius)`).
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
        Ok(())
    }

    /// Returns a regular [`Cylinder3d`] when both cap radii match exactly.
    #[inline]
    pub(crate) fn simple(self) -> Option<Shape3d> {
        if self.top_radius == self.bottom_radius {
            Some(Shape3d::Cylinder(Cylinder3d {
                half_height: self.half_height,
                radius: self.top_radius,
            }))
        } else {
            None
        }
    }

    /// Exact analytic volume `V = (1/3) * pi * (2 * half_height) * (r_b^2 + r_b * r_t + r_t^2)`.
    #[inline]
    pub fn volume(&self) -> f64 {
        let h = f64::from(self.half_height);
        let rt = f64::from(self.top_radius);
        let rb = f64::from(self.bottom_radius);
        (PI / 3.0) * (2.0 * h) * (rb * rb + rb * rt + rt * rt)
    }

    /// Exact center-of-mass Y offset in local coordinates (`y in [-half_height, +half_height]`).
    ///
    /// Equals `0.0` for a cylinder, `-half_height / 2` for an upright cone (`top_radius == 0`),
    /// and `+half_height / 2` for an inverted cone (`bottom_radius == 0`).
    #[inline]
    pub fn center_of_mass_y(&self) -> f64 {
        let h = f64::from(self.half_height);
        let rt = f64::from(self.top_radius);
        let rb = f64::from(self.bottom_radius);
        let denom = rb * rb + rb * rt + rt * rt;
        if denom <= 0.0 {
            0.0
        } else {
            0.5 * h * (rt * rt - rb * rb) / denom
        }
    }

    /// Cross-section radius at local coordinate `y in [-half_height, +half_height]`.
    #[inline]
    pub fn radius_at_y(&self, y: f64) -> f64 {
        let h = f64::from(self.half_height);
        let u = clamp_f64((y + h) / (2.0 * h), 0.0, 1.0);
        f64::from(self.bottom_radius) * (1.0 - u) + f64::from(self.top_radius) * u
    }

    /// Exact analytic support point on the frustum surface along local direction `dir`.
    pub fn support_point(&self, dir: Vec3) -> Vec3 {
        let dx = f64::from(dir.x);
        let dy = f64::from(dir.y);
        let dz = f64::from(dir.z);
        let o = sqrt_f64(dx * dx + dz * dz);
        let h = f64::from(self.half_height);
        let rt = f64::from(self.top_radius);
        let rb = f64::from(self.bottom_radius);
        if o > 0.0 {
            let inv_o = 1.0 / o;
            let diff = (rt - rb) * o + (2.0 * h) * dy;
            if diff > 0.0 {
                Vec3::new(
                    (rt * dx * inv_o) as f32,
                    self.half_height,
                    (rt * dz * inv_o) as f32,
                )
                .flush_subnormal()
            } else if diff < 0.0 {
                Vec3::new(
                    (rb * dx * inv_o) as f32,
                    -self.half_height,
                    (rb * dz * inv_o) as f32,
                )
                .flush_subnormal()
            } else if self.top_radius == self.bottom_radius {
                Vec3::new((rt * dx * inv_o) as f32, 0.0, (rt * dz * inv_o) as f32).flush_subnormal()
            } else if rt >= rb {
                Vec3::new(
                    (rt * dx * inv_o) as f32,
                    self.half_height,
                    (rt * dz * inv_o) as f32,
                )
                .flush_subnormal()
            } else {
                Vec3::new(
                    (rb * dx * inv_o) as f32,
                    -self.half_height,
                    (rb * dz * inv_o) as f32,
                )
                .flush_subnormal()
            }
        } else if dy > 0.0 {
            Vec3::new(0.0, self.half_height, 0.0)
        } else if dy < 0.0 {
            Vec3::new(0.0, -self.half_height, 0.0)
        } else {
            Vec3::ZERO
        }
    }

    /// Tight rotated local bounds (before adding translation `tf.p`).
    pub(crate) fn rotated_bounds(&self, q: Quat) -> Aabb3 {
        let [ex, ey, ez] = [Vec3::X, Vec3::Y, Vec3::Z].map(|v| q.rotate(v));
        let top_c = ey * self.half_height;
        let bot_c = -top_c;
        let disk_ext = Vec3::new(
            sqrt_f32(ex.x * ex.x + ez.x * ez.x),
            sqrt_f32(ex.y * ex.y + ez.y * ez.y),
            sqrt_f32(ex.z * ex.z + ez.z * ez.z),
        );
        let et = disk_ext * self.top_radius;
        let eb = disk_ext * self.bottom_radius;
        Aabb3::new(top_c - et, top_c + et).union(Aabb3::new(bot_c - eb, bot_c + eb))
    }

    /// Exact analytic mass, center of mass, and principal inertia tensor about the COM.
    pub(crate) fn mass(&self, density: f32) -> MassProperties3d {
        let rho = f64::from(density);
        let h = f64::from(self.half_height);
        let rt = f64::from(self.top_radius);
        let rb = f64::from(self.bottom_radius);
        let vol = self.volume();
        let mass = vol * rho;
        let y_cm = self.center_of_mass_y();
        let t = h - y_cm;
        let b = -h - y_cm;
        let t2 = t * t;
        let b2 = b * b;
        let rb2 = rb * rb;
        let rt2 = rt * rt;
        let rb3 = rb2 * rb;
        let rt3 = rt2 * rt;
        let rb4 = rb2 * rb2;
        let rt4 = rt2 * rt2;

        let height = 2.0 * h;
        let i_yy = (PI / 10.0) * rho * height * (rb4 + rt * rb3 + rt2 * rb2 + rt3 * rb + rt4);
        let i_xx_delta = (PI / 30.0)
            * rho
            * height
            * ((6.0 * b2 + 3.0 * b * t + t2) * rb2
                + (3.0 * b2 + 4.0 * b * t + 3.0 * t2) * rb * rt
                + (b2 + 3.0 * b * t + 6.0 * t2) * rt2);
        let i_xx = i_xx_delta + 0.5 * i_yy;
        MassProperties3d::new(
            mass as f32,
            Vec3::new(0.0, flush_subnormal_f32(y_cm as f32), 0.0),
            SymMat3::from_diagonal(Vec3::new(i_xx as f32, i_yy as f32, i_xx as f32)),
        )
    }

    /// Exact containment check in local space (inclusive of boundary).
    pub(crate) fn contains_local(&self, p: Vec3) -> bool {
        let h = f64::from(self.half_height);
        let py = f64::from(p.y);
        if py < -h || py > h {
            return false;
        }
        let r = self.radius_at_y(py);
        let px = f64::from(p.x);
        let pz = f64::from(p.z);
        px * px + pz * pz <= r * r
    }

    /// Closest boundary point, outward unit normal, and containment flag in local space.
    pub(crate) fn project(&self, p: Vec3) -> (Vec3, Vec3, bool) {
        let h = f64::from(self.half_height);
        let rt = f64::from(self.top_radius);
        let rb = f64::from(self.bottom_radius);
        let px = f64::from(p.x);
        let py = f64::from(p.y);
        let pz = f64::from(p.z);
        let rho = sqrt_f64(px * px + pz * pz);
        let (rx, rz) = if rho > 0.0 {
            (px / rho, pz / rho)
        } else {
            (1.0, 0.0)
        };
        let dr = rt - rb;
        let height = 2.0 * h;
        let side_len = sqrt_f64(dr * dr + height * height);
        let n_side_r = height / side_len;
        let n_side_y = -dr / side_len;

        let d_top = py - h;
        let d_bot = -h - py;
        let d_side = (rho - rb) * n_side_r + (py + h) * n_side_y;

        let inside = d_top <= 0.0 && d_bot <= 0.0 && d_side <= 0.0;
        let side_normal = Vec3::new(
            (rx * n_side_r) as f32,
            n_side_y as f32,
            (rz * n_side_r) as f32,
        )
        .normalize_or_zero();

        if inside {
            let depth_top = -d_top;
            let depth_bot = -d_bot;
            let depth_side = -d_side;
            if depth_top <= depth_bot && depth_top <= depth_side {
                return (Vec3::new(p.x, self.half_height, p.z), Vec3::Y, true);
            } else if depth_bot <= depth_side {
                return (Vec3::new(p.x, -self.half_height, p.z), -Vec3::Y, true);
            } else {
                let qr = rho + depth_side * n_side_r;
                let qy = py + depth_side * n_side_y;
                return (
                    Vec3::new((rx * qr) as f32, qy as f32, (rz * qr) as f32).flush_subnormal(),
                    side_normal,
                    true,
                );
            }
        }

        // Exterior: minimum distance to the 3 meridian boundary segments:
        // 1) top cap (0, +h) -> (rt, +h)
        // 2) bottom cap (0, -h) -> (rb, -h)
        // 3) slanted side (rb, -h) -> (rt, +h)
        let top_r = clamp_f64(rho, 0.0, rt);
        let top_d2 = (rho - top_r) * (rho - top_r) + (py - h) * (py - h);

        let bot_r = clamp_f64(rho, 0.0, rb);
        let bot_d2 = (rho - bot_r) * (rho - bot_r) + (py + h) * (py + h);

        let t_side = clamp_f64(
            ((rho - rb) * dr + (py + h) * height) / (side_len * side_len),
            0.0,
            1.0,
        );
        let side_r = rb + dr * t_side;
        let side_y = -h + height * t_side;
        let side_d2 = (rho - side_r) * (rho - side_r) + (py - side_y) * (py - side_y);

        let (qr, qy, fallback_n) = if side_d2 <= top_d2 && side_d2 <= bot_d2 {
            (side_r, side_y, side_normal)
        } else if top_d2 <= bot_d2 {
            (top_r, h, Vec3::Y)
        } else {
            (bot_r, -h, -Vec3::Y)
        };
        let q = Vec3::new((rx * qr) as f32, qy as f32, (rz * qr) as f32).flush_subnormal();
        let n = unit_or(p - q, fallback_n);
        (q, n, false)
    }

    /// Exact local-space ray intersection for a ray starting outside the frustum.
    pub(crate) fn raycast_local(&self, o: DVec3, d: DVec3) -> Option<(f64, Vec3)> {
        let h = f64::from(self.half_height);
        let rt = f64::from(self.top_radius);
        let rb = f64::from(self.bottom_radius);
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
            let t = (h - o.y) / d.y;
            if t >= 0.0 {
                let p = o.add(d.scale(t));
                if p.x * p.x + p.z * p.z <= rt * rt {
                    keep(Some((t, Vec3::Y)));
                }
            }
        } else if d.y > 0.0 && rb > 0.0 {
            let t = (-h - o.y) / d.y;
            if t >= 0.0 {
                let p = o.add(d.scale(t));
                if p.x * p.x + p.z * p.z <= rb * rb {
                    keep(Some((t, -Vec3::Y)));
                }
            }
        }

        // Conical/frustum side surface: x(t)^2 + z(t)^2 = r(y(t))^2, y(t) in [-h, +h].
        let slope = (rt - rb) / (2.0 * h);
        let r0 = rb + slope * (o.y + h);
        let k = slope * d.y;
        let a = d.x * d.x + d.z * d.z - k * k;
        let b = o.x * d.x + o.z * d.z - r0 * k;
        let c = o.x * o.x + o.z * o.z - r0 * r0;

        let mut test_root = |t: f64| {
            if !t.is_finite() || t < 0.0 {
                return;
            }
            let p = o.add(d.scale(t));
            if p.y < -h || p.y > h {
                return;
            }
            let radial = sqrt_f64(p.x * p.x + p.z * p.z);
            let n_d = if radial > 1.0e-12 {
                DVec3::new(p.x, -slope * radial, p.z)
            } else if rt == 0.0 && p.y >= 0.0 {
                DVec3::Y
            } else if rb == 0.0 && p.y <= 0.0 {
                DVec3::new(0.0, -1.0, 0.0)
            } else {
                DVec3::X
            };
            if n_d.dot(d) <= 0.0 {
                keep(Some((t, n_d.unit())));
            }
        };

        let disc = b * b - a * c;
        if disc >= 0.0 {
            if a == 0.0 {
                if b != 0.0 {
                    test_root(-0.5 * c / b);
                }
            } else {
                let q = if b < 0.0 {
                    -b + sqrt(disc)
                } else {
                    -b - sqrt(disc)
                };
                test_root(q / a);
                if q != 0.0 {
                    test_root(c / q);
                }
            }
        }
        best
    }

    /// Outward side normal for a given horizontal unit direction `(nx, 0, nz)`.
    pub(crate) fn side_normal_from_xz(&self, xz: Vec3) -> Vec3 {
        let tan_alpha = (self.bottom_radius - self.top_radius) / (2.0 * self.half_height);
        wide(Vec3::new(xz.x, tan_alpha, xz.z)).unit()
    }
}

impl ConvexSupport3d for TaperedCylinder3d {
    fn support(&self, dir: Vec3) -> Vec3 {
        self.support_point(dir)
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
        math::{Transform3, abs_f32},
        simd::SimdMode,
    };

    #[test]
    fn frustum_and_cone_volume_com_and_inertia_match_analytical_formulas() {
        let h = 1.5_f32;
        let rt = 0.4_f32;
        let rb = 1.2_f32;
        let tc = TaperedCylinder3d::try_new(h, rt, rb, 0.05).unwrap();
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
        let tc = TaperedCylinder3d::try_new(1.0, 0.25, 1.0, 0.02).unwrap();
        let shape = Shape3d::TaperedCylinder(tc);
        let tf = Transform3::IDENTITY;

        // Support checks.
        assert_eq!(tc.support_point(Vec3::Y), Vec3::new(0.0, 1.0, 0.0));
        assert_eq!(tc.support_point(-Vec3::Y), Vec3::new(0.0, -1.0, 0.0));
        assert_eq!(tc.support_point(Vec3::X), Vec3::new(1.0, -1.0, 0.0));
        let p_up = tc.support_point(Vec3::new(0.1, 1.0, 0.0));
        assert!((p_up - Vec3::new(0.25, 1.0, 0.0)).length() < 1.0e-5);

        // Containment & projection.
        assert!(point_in_shape_3d(&shape, tf, Vec3::ZERO));
        assert!(!point_in_shape_3d(&shape, tf, Vec3::new(0.5, 0.9, 0.0)));
        let proj = project_point_3d(&shape, tf, Vec3::new(0.0, 2.0, 0.0), SimdMode::Auto);
        assert!(!proj.inside);
        assert!(abs_f32(proj.distance - 1.0) < 1.0e-5);
        assert!((proj.normal - Vec3::Y).length() < 1.0e-5);

        // Raycast from side (y = 0 => radius = 0.625).
        let ray = Ray3d {
            origin: Vec3::new(3.0, 0.0, 0.0),
            dir: -Vec3::X,
            max_t: 10.0,
        };
        let hit = raycast_shape_3d(&shape, tf, ray, SimdMode::Auto).unwrap();
        assert!(abs_f32(hit.t - (3.0 - 0.625)) < 1.0e-5, "{hit:?}");
        assert!(hit.normal.x > 0.0 && hit.normal.y > 0.0);

        // Interior exit raycast.
        let exit = raycast_shape_3d_with_options(
            &shape,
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
        assert!(abs_f32(exit.t - 0.625) < 1.0e-5);

        // Buoyancy half-immersed up to y = 0 matches lower frustum volume.
        let wet = submerged_volume_3d(&shape, tf, Vec3::ZERO, Vec3::Y).unwrap();
        let lower = TaperedCylinder3d::try_sharp(0.5, 0.625, 1.0).unwrap();
        assert!((wet.total_volume - tc.volume()).abs() < 1.0e-6);
        assert!((wet.submerged_volume - lower.volume()).abs() < 1.0e-6);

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
}
