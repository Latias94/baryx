use super::*;

#[derive(Clone, Copy, Default)]
pub(super) struct Point {
    pub(super) local: [Vec3; 2],
    pub(super) ra: Vec3,
    pub(super) rb: Vec3,
    pub(super) arm: f32,
    pub(super) diag: f32,
    pub(super) mass: f32,
    pub(super) lambda: f32,
    pub(super) incoming: f32,
    pub(super) force_delta: f32,
}

/// Scalar material and warm-start cache. Anchor pairs are body-local and feature ordered.
#[derive(Clone, Copy, Default)]
pub(super) struct Contact {
    pub(super) speed: f32,
    /// World unit normal, updated by the caller when the manifold changes.
    pub normal: Vec3,
    /// Sliding coefficient.
    pub friction: f32,
    /// Twist resistance length in metres.
    pub twist: f32,
    /// Rolling resistance length in metres.
    pub rolling: f32,
    /// Poisson coefficient in [0,1].
    pub restitution: f32,
    pub(super) rad_a: f32,
    pub(super) rad_b: f32,
    pub(super) points: [Point; 4],
    pub(super) count: usize,
    pub(super) base: f32,
    pub(super) soft: Softness,
    pub(super) center: Point,
    pub(super) tangent: Vec3,
    pub(super) roll: Vec3,
    pub(super) spin: f32,
    pub(super) u: Vec3,
    pub(super) v: Vec3,
    pub(super) tangent_mass: SymMat2,
    pub(super) roll_mass: SymMat2,
    pub(super) spin_mass: f32,
    pub(super) measure: bool,
    pub(super) balanced: bool,
    pub(super) paired: bool,
    pub(super) coupling: [f32; 2],
}
#[inline]
pub(in crate::world) fn meets_hit_event_threshold(cfg: SolverConfig, speed: f32) -> bool {
    if cfg.hit_event_speed_threshold > 0.0 {
        speed >= cfg.hit_event_speed_threshold
    } else {
        speed >= cfg.restitution_threshold
    }
}

pub(in crate::world) fn conveyor_axis(n: Vec3) -> Vec3 {
    let a = n.abs();
    let major = if a.x >= a.y && a.x >= a.z {
        n.x
    } else if a.y >= a.z {
        n.y
    } else {
        n.z
    };
    build_orthonormal_basis(if major < 0. { -n } else { n }).0
}

pub(super) fn rolling_skin_radius(shape: &Shape3d) -> f32 {
    match shape.baked() {
        Shape3d::Sphere(s) => s.radius,
        Shape3d::Capsule(c) => c.radius,
        Shape3d::TaperedCapsule(c) => min_f32(c.radius_a, c.radius_b),
        _ => 0.0,
    }
}
pub(super) fn plane_mass(u: Vec3, v: Vec3, k: impl Fn(Vec3) -> Vec3) -> SymMat2 {
    let x = k(u);
    let y = k(v);
    let m = SymMat2 {
        xx: u.dot(x),
        xy: v.dot(x),
        yy: v.dot(y),
    };
    if m.xx.is_finite() && m.xy.is_finite() && m.yy.is_finite() {
        crate::mass::solve_spd2(m)
    } else {
        SymMat2::default()
    }
}
pub(super) fn project(x: Vec3, n: Vec3) -> Vec3 {
    (x - n * n.dot(x)).flush_subnormal()
}
pub(super) fn inv(x: f32) -> f32 {
    if x > 0.0 { 1.0 / x } else { 0.0 }
}

pub(super) fn contact_softness(config: SolverConfig, h: f32) -> [Softness; 2] {
    let hz = config.contact_hertz;
    let zeta = config.contact_damping_ratio;
    [
        Softness::from_hertz_zeta(hz, zeta, h),
        Softness::from_hertz_zeta_with_cap(hz * config.static_hertz_multiplier, zeta, h, 0.25),
    ]
}
#[inline]
pub(super) fn centroid(
    n: Vec3,
    mut ra: Vec3,
    mut rb: Vec3,
    sum: f32,
    count: usize,
) -> (Vec3, Vec3) {
    ra = ra * (1.0 / sum);
    rb = rb * (1.0 / sum);
    // A clipped face translated along a plane can lose a few ulps when its
    // local anchors are reconstructed. Remove only roundoff-scale moments.
    if count == 4 {
        let centered = |r: Vec3| {
            let axial = n * n.dot(r);
            if (r - axial).length_squared()
                <= 64.0 * f32::EPSILON * f32::EPSILON * r.length_squared()
            {
                axial
            } else {
                r
            }
        };
        ra = centered(ra);
        rb = centered(rb);
    }
    (ra, rb)
}
#[inline]
pub(super) fn lever_arms(
    n: Vec3,
    ra: Vec3,
    rb: Vec3,
    count: usize,
    mode: SimdMode,
    point: impl Fn(usize) -> (Vec3, Vec3),
) -> [f32; 4] {
    if count <= 1 {
        return [0.; 4];
    }
    // Measure in-plane lever arm from the contact centroid using the
    // smaller-magnitude endpoint so distant static COMs avoid cancellation.
    let use_a = ra.length_squared() <= rb.length_squared();
    let mut sq = [0.0f32; 4];
    for (k, value) in sq.iter_mut().enumerate().take(count) {
        let (x, y) = point(k);
        let d = if use_a { x - ra } else { y - rb };
        let planar = d - n * n.dot(d);
        *value = planar.length_squared();
    }
    struct Sqrt4([f32; 4]);
    impl Simd4Dispatch for Sqrt4 {
        type Output = [f32; 4];
        #[inline(always)]
        fn call<S: Simd4>(self, s: S) -> [f32; 4] {
            let mut out = [0.0f32; 4];
            s.store_f32s(s.sqrt(s.load_f32s(&self.0)), &mut out);
            out
        }
    }
    dispatch_simd4(mode, Sqrt4(sq))
}
#[inline]
pub(super) fn project_range(p: Vec3, m: SymMat2, n: Vec3, u: Vec3, v: Vec3) -> Vec3 {
    let p = project(p, n);
    if p == Vec3::ZERO {
        return p;
    }
    let [a, b, d] = [m.xx, m.xy, m.yy].map(f64::from);
    let trace = a + d;
    if trace <= 0. {
        return Vec3::ZERO;
    }
    // The equilibrated 2x2 determinant is 1 - b*b/(a*d).
    if a * d - b * b > 32. * f32::EPSILON as f64 * a * d {
        return p;
    }
    // For rank one M / tr(M) is the projector onto the free axis.
    let x = f64::from(u.dot(p));
    let y = f64::from(v.dot(p));
    (u * (((a * x + b * y) / trace) as f32) + v * (((b * x + d * y) / trace) as f32))
        .flush_subnormal()
}
impl Contact {
    #[allow(clippy::too_many_arguments)]
    pub(super) fn prepare(
        &mut self,
        a: &Rigid,
        b: &Rigid,
        base: Vec3,
        soft: Softness,
        static_a: bool,
        iso_a: f32,
        iso_b: f32,
        mode: SimdMode,
    ) {
        let n = self.normal;
        self.base = n.dot(base);
        self.soft = soft;
        let rot_a = a.rotation != Quat::IDENTITY;
        let rot_b = b.rotation != Quat::IDENTITY;
        let linear = if static_a {
            n.dot(product(n, b.inv_mass))
        } else {
            n.dot(product(n, a.inv_mass + b.inv_mass))
        };
        let mut sum = 0.0;
        let mut ra = Vec3::ZERO;
        let mut rb = Vec3::ZERO;
        let mut ra_x_n = [Vec3::ZERO; 4];
        let mut rb_x_n = [Vec3::ZERO; 4];
        let mut ia_vec = [Vec3::ZERO; 4];
        let mut ib_vec = [Vec3::ZERO; 4];
        for (idx, p) in self.points[..self.count].iter_mut().enumerate() {
            p.ra = if rot_a {
                a.rotation.rotate(p.local[0])
            } else {
                p.local[0]
            };
            p.rb = if rot_b {
                b.rotation.rotate(p.local[1])
            } else {
                p.local[1]
            };
            let gap = self.base + n.dot(p.rb - p.ra);
            // Continuous positive tail avoids a discontinuity when the last point lifts off.
            let weight = if gap > 0.0 {
                1.0 / (1.0 + gap * 1000.0)
            } else {
                1.0
            };
            sum += weight;
            ra += p.ra * weight;
            rb += p.rb * weight;
            let rbxn = p.rb.cross(n);
            let ib = if iso_b >= 0.0 {
                rbxn * iso_b
            } else {
                b.inv_i.mul_vec3(rbxn)
            };
            let k = if static_a {
                linear + rbxn.dot(ib)
            } else {
                let raxn = p.ra.cross(n);
                let ia = if iso_a >= 0.0 {
                    raxn * iso_a
                } else {
                    a.inv_i.mul_vec3(raxn)
                };
                if self.paired {
                    ra_x_n[idx] = raxn;
                    ia_vec[idx] = ia;
                }
                linear + raxn.dot(ia) + rbxn.dot(ib)
            };
            if self.paired {
                p.diag = if k > 0.0 && k.is_finite() { k } else { 0.0 };
                if p.diag == 0.0 {
                    p.lambda = 0.0;
                }
                rb_x_n[idx] = rbxn;
                ib_vec[idx] = ib;
            } else {
                p.mass = inv(k);
                if p.mass == 0.0 {
                    p.lambda = 0.0;
                }
            }
        }
        let (ra, rb) = centroid(n, ra, rb, sum, self.count);
        self.center.ra = ra;
        self.center.rb = rb;
        let arms = lever_arms(n, ra, rb, self.count, mode, |i| {
            (self.points[i].ra, self.points[i].rb)
        });
        for (p, arm) in self.points[..self.count].iter_mut().zip(arms) {
            p.arm = arm;
        }
        // Preserve the extrusion axis exactly for planar motion. Conveyor speed
        // uses the same world tangent when endpoints are exchanged.
        self.u = if self.speed != 0. {
            conveyor_axis(n)
        } else if n.z == 0. {
            Vec3::new(n.y, -n.x, 0.)
        } else {
            build_orthonormal_basis(n).0
        };
        self.v = n.cross(self.u).flush_subnormal();
        if self.paired {
            for (k, dst) in self.coupling.iter_mut().enumerate() {
                let i0 = k * 2;
                let i1 = i0 + 1;
                *dst = if static_a {
                    linear + rb_x_n[i0].dot(ib_vec[i1])
                } else {
                    linear + ra_x_n[i0].dot(ia_vec[i1]) + rb_x_n[i0].dot(ib_vec[i1])
                };
            }
        }
        self.refresh_plane_mass(a, b, static_a, iso_a, iso_b);
        self.tangent = project_range(self.tangent, self.tangent_mass, n, self.u, self.v);
        if self.rolling > 0. || self.roll != Vec3::ZERO {
            self.roll = project_range(self.roll, self.roll_mass, n, self.u, self.v);
        }
        if self.spin_mass == 0. {
            self.spin = 0.;
        }
    }
    #[inline(always)]
    pub(super) fn refresh_plane_mass(
        &mut self,
        a: &Rigid,
        b: &Rigid,
        static_a: bool,
        iso_a: f32,
        iso_b: f32,
    ) {
        let (n, ra, rb) = (self.normal, self.center.ra, self.center.rb);
        self.tangent_mass = if static_a {
            plane_mass(self.u, self.v, |x| {
                let rbx = rb.cross(x);
                let ib = if iso_b >= 0.0 {
                    rbx * iso_b
                } else {
                    b.inv_i.mul_vec3(rbx)
                };
                product(x, b.inv_mass) + ib.cross(rb)
            })
        } else if iso_a >= 0.0 && iso_b >= 0.0 {
            let lin_m = a.inv_mass + b.inv_mass;
            plane_mass(self.u, self.v, |x| {
                product(x, lin_m)
                    + (ra.cross(x) * iso_a).cross(ra)
                    + (rb.cross(x) * iso_b).cross(rb)
            })
        } else {
            plane_mass(self.u, self.v, |x| response(a, b, ra, rb, x))
        };
        if static_a {
            if self.rolling > 0. || self.roll != Vec3::ZERO {
                self.roll_mass = plane_mass(self.u, self.v, |x| b.inv_i.mul_vec3(x));
            }
            self.spin_mass = if iso_b >= 0.0 {
                inv(n.dot(n * iso_b))
            } else {
                inv(n.dot(b.inv_i.mul_vec3(n)))
            };
            self.balanced = self.paired
                && n.dot(product(n, b.inv_mass)) > 0.0
                && if iso_b >= 0.0 {
                    rb.cross(n) * iso_b == Vec3::ZERO
                } else {
                    b.inv_i.mul_vec3(rb.cross(n)) == Vec3::ZERO
                };
        } else if iso_a >= 0.0 && iso_b >= 0.0 {
            let k_iso = iso_a + iso_b;
            if self.rolling > 0. || self.roll != Vec3::ZERO {
                self.roll_mass = plane_mass(self.u, self.v, |x| x * k_iso);
            }
            self.spin_mass = inv(n.dot(n * k_iso));
            self.balanced = self.paired
                && n.dot(product(n, a.inv_mass + b.inv_mass)) > 0.0
                && ra.cross(n) * iso_a == Vec3::ZERO
                && rb.cross(n) * iso_b == Vec3::ZERO;
        } else {
            let k = a.inv_i + b.inv_i;
            if self.rolling > 0. || self.roll != Vec3::ZERO {
                self.roll_mass = plane_mass(self.u, self.v, |x| k.mul_vec3(x));
            }
            self.spin_mass = inv(n.dot(k.mul_vec3(n)));
            self.balanced = self.paired
                && n.dot(product(n, a.inv_mass + b.inv_mass)) > 0.0
                && a.inv_i.mul_vec3(ra.cross(n)) == Vec3::ZERO
                && b.inv_i.mul_vec3(rb.cross(n)) == Vec3::ZERO;
        }
    }
}
