use super::*;
use crate::joint::{Joint, Phase, angular_error};
use ::core::array::from_fn;
use ::core::ops::{Add, Div, Mul, Neg, Sub};
#[derive(Clone, Copy, Default)]
struct Point {
    local: [Vec3; 2],
    ra: Vec3,
    rb: Vec3,
    arm: f32,
    diag: f32,
    mass: f32,
    lambda: f32,
    incoming: f32,
    force_delta: f32,
}

/// Scalar material and warm-start cache. Anchor pairs are body-local and feature ordered.
#[derive(Clone, Copy, Default)]
struct Contact {
    speed: f32,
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
    rad_a: f32,
    rad_b: f32,
    points: [Point; 4],
    count: usize,
    base: f32,
    soft: Softness,
    center: Point,
    tangent: Vec3,
    roll: Vec3,
    spin: f32,
    u: Vec3,
    v: Vec3,
    tangent_mass: SymMat2,
    roll_mass: SymMat2,
    spin_mass: f32,
    measure: bool,
    balanced: bool,
    paired: bool,
    coupling: [f32; 2],
}
#[inline]
pub(super) fn meets_hit_event_threshold(cfg: SolverConfig, speed: f32) -> bool {
    if cfg.hit_event_speed_threshold > 0.0 {
        speed >= cfg.hit_event_speed_threshold
    } else {
        speed > cfg.restitution_threshold
    }
}

pub(super) fn conveyor_axis(n: Vec3) -> Vec3 {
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

fn rolling_skin_radius(shape: &Shape3d) -> f32 {
    match shape.baked() {
        Shape3d::Sphere(s) => s.radius,
        Shape3d::Capsule(c) => c.radius,
        Shape3d::TaperedCapsule(c) => min_f32(c.radius_a, c.radius_b),
        _ => 0.0,
    }
}
fn plane_mass(u: Vec3, v: Vec3, k: impl Fn(Vec3) -> Vec3) -> SymMat2 {
    let x = k(u);
    let y = k(v);
    crate::mass::solve_spd2(SymMat2 {
        xx: u.dot(x),
        xy: v.dot(x),
        yy: v.dot(y),
    })
}
fn project(x: Vec3, n: Vec3) -> Vec3 {
    (x - n * n.dot(x)).flush_subnormal()
}
fn inv(x: f32) -> f32 {
    if x > 0.0 { 1.0 / x } else { 0.0 }
}

fn contact_softness(config: SolverConfig, h: f32) -> [Softness; 2] {
    let hz = config.contact_hertz;
    let zeta = config.contact_damping_ratio;
    [
        Softness::from_hertz_zeta(hz, zeta, h),
        Softness::from_hertz_zeta_with_cap(hz * config.static_hertz_multiplier, zeta, h, 0.25),
    ]
}
impl Contact {
    #[allow(clippy::too_many_arguments)]
    fn prepare(
        &mut self,
        a: &Rigid,
        b: &Rigid,
        base: Vec3,
        soft: Softness,
        static_a: bool,
        iso_a: f32,
        iso_b: f32,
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
        ra = ra * (1.0 / sum);
        rb = rb * (1.0 / sum);
        // A clipped face translated along a plane can lose a few ulps when its
        // local anchors are reconstructed. Remove only roundoff-scale moments.
        if self.count == 4 {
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
        self.center.ra = ra;
        self.center.rb = rb;
        if self.count > 1 {
            // Measure in-plane lever arm from the contact centroid using the
            // smaller-magnitude endpoint so distant static COMs avoid cancellation.
            let use_a = ra.length_squared() <= rb.length_squared();
            for p in &mut self.points[..self.count] {
                let d = if use_a { p.ra - ra } else { p.rb - rb };
                let planar = d - n * n.dot(d);
                p.arm = sqrt_f32(planar.length_squared());
            }
        } else if self.count == 1 {
            self.points[0].arm = 0.0;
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
        let project_range = |p: Vec3, m: SymMat2| {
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
            let x = f64::from(self.u.dot(p));
            let y = f64::from(self.v.dot(p));
            (self.u * (((a * x + b * y) / trace) as f32)
                + self.v * (((b * x + d * y) / trace) as f32))
                .flush_subnormal()
        };
        self.tangent = project_range(self.tangent, self.tangent_mass);
        if self.rolling > 0. || self.roll != Vec3::ZERO {
            self.roll = project_range(self.roll, self.roll_mass);
        }
        if self.spin_mass == 0. {
            self.spin = 0.;
        }
    }
    #[inline(always)]
    fn refresh_plane_mass(&mut self, a: &Rigid, b: &Rigid, static_a: bool, iso_a: f32, iso_b: f32) {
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
// Batch storage is backend-independent SoA. Only the dispatch-local values
// below contain native vector types. Tails have zero inverse mass and load.
#[derive(Clone, Copy)]
struct Column<const W: usize>([f32; W]);
impl<const W: usize> Default for Column<W> {
    fn default() -> Self {
        Self([0.; W])
    }
}
impl<const W: usize> Column<W> {
    #[inline(always)]
    fn read<S: Simd>(&self, s: S) -> X<S> {
        X(s, s.load_f32s(&self.0))
    }
}
#[derive(Clone, Copy, Default)]
struct Triplet<const W: usize>([Column<W>; 3]);
impl<const W: usize> Triplet<W> {
    fn set(&mut self, i: usize, v: Vec3) {
        self.0[0].0[i] = v.x;
        self.0[1].0[i] = v.y;
        self.0[2].0[i] = v.z;
    }
    fn get(&self, i: usize) -> Vec3 {
        Vec3::new(self.0[0].0[i], self.0[1].0[i], self.0[2].0[i])
    }
    #[inline(always)]
    fn read<S: Simd>(&self, s: S) -> V<S> {
        V(self.0[0].read(s), self.0[1].read(s), self.0[2].read(s))
    }
}
#[derive(Clone, Copy, Default)]
struct PointColumns<const W: usize> {
    ra: Triplet<W>,
    rb: Triplet<W>,
    arm: Column<W>,
    mass: Column<W>,
    lambda: Column<W>,
}
#[derive(Default)]
struct PatchCold<const W: usize> {
    balanced: Column<W>,
    soft_bias_rate: Column<W>,
    soft_mass_scale: Column<W>,
    soft_impulse_scale: Column<W>,
    incoming: [Column<W>; 4],
    force_delta: [Column<W>; 4],
    propagate_lambda: Column<W>,
    propagate_twist_load: Column<W>,
    approach: Column<W>,
    restitution: Column<W>,
    measure: Column<W>,
    speed: Column<W>,
    twist: Column<W>,
    rolling: Column<W>,
    roll_mass_xx: Column<W>,
    roll_mass_xy: Column<W>,
    roll_mass_yy: Column<W>,
    roll: Triplet<W>,
    rad_a: Column<W>,
    rad_b: Column<W>,
}
#[derive(Default)]
struct Patch<const W: usize> {
    // Hot normal + sliding + twist columns accessed every Push/Relax pass.
    // Basis vector `v` is reconstructed on the fly as `n.cross(u)` (-96 B).
    points: [PointColumns<W>; 4],
    normal: Triplet<W>,
    center_ra: Triplet<W>,
    center_rb: Triplet<W>,
    u: Triplet<W>,
    tangent_u: Column<W>,
    tangent_v: Column<W>,
    base: Column<W>,
    spin: Column<W>,
    friction: Column<W>,
    coupling: [Column<W>; 2],
    peak: Column<W>,
    count: Column<W>,
    paired: Column<W>,
    // Relax-only hot columns grouped together (untouched during Warm and Push).
    tangent_mass_xx: Column<W>,
    tangent_mass_xy: Column<W>,
    tangent_mass_yy: Column<W>,
    spin_mass: Column<W>,
    // Uniform softness scalar [bias_rate, mass_scale, impulse_scale]; falls back
    // to `cold` per-lane columns only when lanes mix different softness rates.
    soft_scalar: [f32; 3],
    max_points: usize,
    has_soft: bool,
    uniform_soft: bool,
    any_measure: bool,
    has_restitution: bool,
    has_balanced: bool,
    has_paired: bool,
    has_skin_radius: bool,
    resistance: bool,
    has_rolling: bool,
    has_twist: bool,
    has_speed: bool,
    // Cold columns kept out-of-line so hot contact batches stay compact in L2/L3.
    // Lazily allocated once and retained across ticks for zero steady-state allocs.
    cold: Option<Box<PatchCold<W>>>,
}
impl<const W: usize> Patch<W> {
    // Refresh only mass columns directly in place without materializing a temporary Contact.
    fn refresh_mass(&mut self, i: usize, a: &Rigid, b: &Rigid, static_a: bool, static_b: bool) {
        let count = self.count.0[i] as usize;
        if count == 0 {
            return;
        }
        let n = self.normal.get(i);
        let u = self.u.get(i);
        let v = n.cross(u).flush_subnormal();
        let paired = self.has_paired && self.paired.0[i] != 0.;
        let balanced = if static_a {
            let linear = n.dot(product(n, b.inv_mass));
            let mut rb_x_n = [Vec3::ZERO; 4];
            let mut ib_vec = [Vec3::ZERO; 4];
            for k in 0..count {
                let rbxn = self.points[k].rb.get(i).cross(n);
                let ib = b.inv_i.mul_vec3(rbxn);
                let diag = linear + rbxn.dot(ib);
                self.points[k].mass.0[i] = if paired {
                    if diag > 0.0 && diag.is_finite() {
                        diag
                    } else {
                        0.0
                    }
                } else {
                    inv(diag)
                };
                if paired {
                    rb_x_n[k] = rbxn;
                    ib_vec[k] = ib;
                }
            }
            if paired {
                for (k, dst) in self.coupling.iter_mut().enumerate() {
                    dst.0[i] = linear + rb_x_n[k * 2].dot(ib_vec[k * 2 + 1]);
                }
            }
            let rb = self.center_rb.get(i);
            let tm = plane_mass(u, v, |x| {
                product(x, b.inv_mass) + b.inv_i.mul_vec3(rb.cross(x)).cross(rb)
            });
            self.tangent_mass_xx.0[i] = tm.xx;
            self.tangent_mass_xy.0[i] = tm.xy;
            self.tangent_mass_yy.0[i] = tm.yy;
            if self.has_rolling
                && let Some(cold) = self.cold.as_deref_mut()
                && (cold.rolling.0[i] > 0. || cold.roll.get(i) != Vec3::ZERO)
            {
                let rm = plane_mass(u, v, |x| b.inv_i.mul_vec3(x));
                cold.roll_mass_xx.0[i] = rm.xx;
                cold.roll_mass_xy.0[i] = rm.xy;
                cold.roll_mass_yy.0[i] = rm.yy;
            }
            self.spin_mass.0[i] = inv(n.dot(b.inv_i.mul_vec3(n)));
            paired && linear > 0.0 && b.inv_i.mul_vec3(rb.cross(n)) == Vec3::ZERO
        } else if static_b {
            let linear = n.dot(product(n, a.inv_mass));
            let mut ra_x_n = [Vec3::ZERO; 4];
            let mut ia_vec = [Vec3::ZERO; 4];
            for k in 0..count {
                let raxn = self.points[k].ra.get(i).cross(n);
                let ia = a.inv_i.mul_vec3(raxn);
                let diag = linear + raxn.dot(ia);
                self.points[k].mass.0[i] = if paired {
                    if diag > 0.0 && diag.is_finite() {
                        diag
                    } else {
                        0.0
                    }
                } else {
                    inv(diag)
                };
                if paired {
                    ra_x_n[k] = raxn;
                    ia_vec[k] = ia;
                }
            }
            if paired {
                for (k, dst) in self.coupling.iter_mut().enumerate() {
                    dst.0[i] = linear + ra_x_n[k * 2].dot(ia_vec[k * 2 + 1]);
                }
            }
            let ra = self.center_ra.get(i);
            let tm = plane_mass(u, v, |x| {
                product(x, a.inv_mass) + a.inv_i.mul_vec3(ra.cross(x)).cross(ra)
            });
            self.tangent_mass_xx.0[i] = tm.xx;
            self.tangent_mass_xy.0[i] = tm.xy;
            self.tangent_mass_yy.0[i] = tm.yy;
            if self.has_rolling
                && let Some(cold) = self.cold.as_deref_mut()
                && (cold.rolling.0[i] > 0. || cold.roll.get(i) != Vec3::ZERO)
            {
                let rm = plane_mass(u, v, |x| a.inv_i.mul_vec3(x));
                cold.roll_mass_xx.0[i] = rm.xx;
                cold.roll_mass_xy.0[i] = rm.xy;
                cold.roll_mass_yy.0[i] = rm.yy;
            }
            self.spin_mass.0[i] = inv(n.dot(a.inv_i.mul_vec3(n)));
            paired && linear > 0.0 && a.inv_i.mul_vec3(ra.cross(n)) == Vec3::ZERO
        } else {
            let linear = n.dot(product(n, a.inv_mass + b.inv_mass));
            let mut ra_x_n = [Vec3::ZERO; 4];
            let mut rb_x_n = [Vec3::ZERO; 4];
            let mut ia_vec = [Vec3::ZERO; 4];
            let mut ib_vec = [Vec3::ZERO; 4];
            for k in 0..count {
                let raxn = self.points[k].ra.get(i).cross(n);
                let rbxn = self.points[k].rb.get(i).cross(n);
                let ia = a.inv_i.mul_vec3(raxn);
                let ib = b.inv_i.mul_vec3(rbxn);
                let diag = linear + raxn.dot(ia) + rbxn.dot(ib);
                self.points[k].mass.0[i] = if paired {
                    if diag > 0.0 && diag.is_finite() {
                        diag
                    } else {
                        0.0
                    }
                } else {
                    inv(diag)
                };
                if paired {
                    ra_x_n[k] = raxn;
                    rb_x_n[k] = rbxn;
                    ia_vec[k] = ia;
                    ib_vec[k] = ib;
                }
            }
            if paired {
                for (k, dst) in self.coupling.iter_mut().enumerate() {
                    let i0 = k * 2;
                    let i1 = i0 + 1;
                    dst.0[i] = linear + ra_x_n[i0].dot(ia_vec[i1]) + rb_x_n[i0].dot(ib_vec[i1]);
                }
            }
            let ra = self.center_ra.get(i);
            let rb = self.center_rb.get(i);
            let tm = plane_mass(u, v, |x| response(a, b, ra, rb, x));
            self.tangent_mass_xx.0[i] = tm.xx;
            self.tangent_mass_xy.0[i] = tm.xy;
            self.tangent_mass_yy.0[i] = tm.yy;
            let k_sum = a.inv_i + b.inv_i;
            if self.has_rolling
                && let Some(cold) = self.cold.as_deref_mut()
                && (cold.rolling.0[i] > 0. || cold.roll.get(i) != Vec3::ZERO)
            {
                let rm = plane_mass(u, v, |x| k_sum.mul_vec3(x));
                cold.roll_mass_xx.0[i] = rm.xx;
                cold.roll_mass_xy.0[i] = rm.xy;
                cold.roll_mass_yy.0[i] = rm.yy;
            }
            self.spin_mass.0[i] = inv(n.dot(k_sum.mul_vec3(n)));
            paired
                && linear > 0.0
                && a.inv_i.mul_vec3(ra.cross(n)) == Vec3::ZERO
                && b.inv_i.mul_vec3(rb.cross(n)) == Vec3::ZERO
        };
        if balanced {
            let cold = self.cold.get_or_insert_with(Box::default);
            cold.balanced.0[i] = 1.;
            self.has_balanced = true;
        } else if self.has_balanced
            && let Some(cold) = self.cold.as_deref_mut()
        {
            cold.balanced.0[i] = 0.;
        }
    }
    fn record_point_speeds<S: Simd>(&mut self, speeds: &[X<S>; 4], active: &[bool; W]) {
        let Some(cold) = self.cold.as_deref_mut() else {
            return;
        };
        let count = self.max_points;
        for (k, sp) in speeds.iter().enumerate().take(count) {
            let inc = (*sp + cold.force_delta[k].read(sp.0).min(X::splat(sp.0, 0.))).lanes::<W>();
            for i in 0..W {
                if active[i] && cold.measure.0[i] != 0. && inc[i] > 0.0 {
                    cold.incoming[k].0[i] = max_f32(cold.incoming[k].0[i], inc[i]);
                    cold.approach.0[i] = max_f32(cold.approach.0[i], inc[i]);
                }
            }
        }
    }
    fn reset(&mut self, len: usize) {
        if let Some(cold) = self.cold.as_deref_mut() {
            if self.has_balanced {
                cold.balanced = Default::default();
            }
            if !self.uniform_soft {
                cold.soft_bias_rate = Default::default();
                cold.soft_mass_scale = Default::default();
                cold.soft_impulse_scale = Default::default();
            }
            if self.any_measure {
                cold.force_delta = Default::default();
                cold.incoming = Default::default();
                cold.approach = Default::default();
                cold.measure = Default::default();
            }
            if self.has_restitution {
                cold.restitution = Default::default();
            }
            if self.has_speed {
                cold.speed = Default::default();
            }
            if self.has_twist {
                cold.twist = Default::default();
            }
            if self.has_rolling {
                cold.rolling = Default::default();
                cold.roll_mass_xx = Default::default();
                cold.roll_mass_xy = Default::default();
                cold.roll_mass_yy = Default::default();
                cold.roll = Default::default();
            }
            if self.has_skin_radius {
                cold.rad_a = Default::default();
                cold.rad_b = Default::default();
            }
        }
        if self.has_paired {
            self.paired = Default::default();
            self.coupling = Default::default();
        }
        self.soft_scalar = [0.; 3];
        self.max_points = 0;
        self.has_soft = false;
        self.uniform_soft = true;
        self.any_measure = false;
        self.has_restitution = false;
        self.has_balanced = false;
        self.has_paired = false;
        self.has_skin_radius = false;
        self.resistance = false;
        self.has_rolling = false;
        self.has_twist = false;
        self.has_speed = false;
        // pack writes every hot column, including unused points. Only inactive
        // lanes lack a new contact. Clear them before any wide predicate.
        for i in len..W {
            self.pack(i, &Contact::default());
        }
    }
    fn pack(&mut self, i: usize, c: &Contact) {
        self.peak.0[i] = 0.;
        self.friction.0[i] = c.friction;
        self.base.0[i] = c.base;
        self.spin.0[i] = c.spin;
        self.count.0[i] = c.count as f32;
        self.max_points = self.max_points.max(c.count);

        let measure = c.measure || c.restitution > 0.;
        let rolling = c.rolling != 0. || c.roll != Vec3::ZERO;
        let skin = c.rad_a > 0. || c.rad_b > 0.;
        if measure || c.restitution > 0. || c.speed != 0. || c.twist != 0. || rolling || skin {
            let cold = self.cold.get_or_insert_with(Box::default);
            if measure {
                let mut max_inc = 0.0;
                for k in 0..4 {
                    let v = if k < c.count {
                        c.points[k].incoming
                    } else {
                        0.0
                    };
                    cold.incoming[k].0[i] = v;
                    cold.force_delta[k].0[i] = c.points[k].force_delta;
                    max_inc = max_f32(max_inc, v);
                }
                cold.approach.0[i] = max_inc;
                cold.measure.0[i] = 1.;
                self.any_measure = true;
            }
            if c.restitution > 0. {
                cold.restitution.0[i] = c.restitution;
                cold.propagate_lambda.0[i] = 0.;
                cold.propagate_twist_load.0[i] = 0.;
                self.has_restitution = true;
            } else {
                cold.restitution.0[i] = 0.;
                cold.propagate_lambda.0[i] = 0.;
                cold.propagate_twist_load.0[i] = 0.;
            }
            if c.speed != 0. {
                cold.speed.0[i] = c.speed;
                self.has_speed = true;
            }
            if c.twist != 0. {
                cold.twist.0[i] = c.twist;
                self.has_twist = true;
            }
            if rolling {
                cold.rolling.0[i] = c.rolling;
                cold.roll.set(i, c.roll);
                self.has_rolling = true;
            }
            if skin {
                cold.rad_a.0[i] = c.rad_a;
                cold.rad_b.0[i] = c.rad_b;
                self.has_skin_radius = true;
            }
        }
        let patch_twist = c.count > 1 && c.friction > 0.;
        self.resistance |= rolling || c.twist != 0. || c.spin != 0. || patch_twist;
        self.pack_mass(i, c);
        if c.count > 0 {
            let soft_arr = [c.soft.bias_rate, c.soft.mass_scale, c.soft.impulse_scale];
            if !self.has_soft {
                self.soft_scalar = soft_arr;
                self.has_soft = true;
            } else if self.uniform_soft && soft_arr != self.soft_scalar {
                let cold = self.cold.get_or_insert_with(Box::default);
                cold.soft_bias_rate = Column([self.soft_scalar[0]; W]);
                cold.soft_mass_scale = Column([self.soft_scalar[1]; W]);
                cold.soft_impulse_scale = Column([self.soft_scalar[2]; W]);
                cold.soft_bias_rate.0[i] = soft_arr[0];
                cold.soft_mass_scale.0[i] = soft_arr[1];
                cold.soft_impulse_scale.0[i] = soft_arr[2];
                self.uniform_soft = false;
            } else if !self.uniform_soft {
                let cold = self.cold.get_or_insert_with(Box::default);
                cold.soft_bias_rate.0[i] = soft_arr[0];
                cold.soft_mass_scale.0[i] = soft_arr[1];
                cold.soft_impulse_scale.0[i] = soft_arr[2];
            }
        } else if !self.uniform_soft
            && let Some(cold) = self.cold.as_deref_mut()
        {
            cold.soft_bias_rate.0[i] = 0.;
            cold.soft_mass_scale.0[i] = 0.;
            cold.soft_impulse_scale.0[i] = 0.;
        }
        self.normal.set(i, c.normal);
        self.u.set(i, c.u);
        self.tangent_u.0[i] = flush_subnormal_f32(c.u.dot(c.tangent));
        self.tangent_v.0[i] = flush_subnormal_f32(c.v.dot(c.tangent));
        self.center_ra.set(i, c.center.ra);
        self.center_rb.set(i, c.center.rb);
        for (p, v) in self.points.iter_mut().zip(c.points) {
            p.ra.set(i, v.ra);
            p.rb.set(i, v.rb);
            p.arm.0[i] = v.arm;
            p.lambda.0[i] = v.lambda;
        }
    }
    fn pack_mass(&mut self, i: usize, c: &Contact) {
        self.spin_mass.0[i] = c.spin_mass;
        if c.balanced {
            let cold = self.cold.get_or_insert_with(Box::default);
            cold.balanced.0[i] = 1.;
            self.has_balanced = true;
        } else if self.has_balanced
            && let Some(cold) = self.cold.as_deref_mut()
        {
            cold.balanced.0[i] = 0.;
        }
        if c.paired {
            self.has_paired = true;
            self.paired.0[i] = 1.;
            for (dst, &val) in self.coupling.iter_mut().zip(&c.coupling) {
                dst.0[i] = val;
            }
        } else if self.has_paired {
            self.paired.0[i] = 0.;
            for dst in &mut self.coupling {
                dst.0[i] = 0.;
            }
        }
        self.tangent_mass_xx.0[i] = c.tangent_mass.xx;
        self.tangent_mass_xy.0[i] = c.tangent_mass.xy;
        self.tangent_mass_yy.0[i] = c.tangent_mass.yy;
        if self.has_rolling
            && let Some(cold) = self.cold.as_deref_mut()
        {
            cold.roll_mass_xx.0[i] = c.roll_mass.xx;
            cold.roll_mass_xy.0[i] = c.roll_mass.xy;
            cold.roll_mass_yy.0[i] = c.roll_mass.yy;
        }
        for (p, v) in self.points.iter_mut().zip(c.points) {
            // Paired rows consume K directly; point rows consume its inverse.
            p.mass.0[i] = if c.paired { v.diag } else { v.mass };
        }
    }
}
// Values exist only inside a backend dispatch. No vector registers cross a worker boundary.
#[derive(Clone, Copy)]
struct X<S: Simd>(S, S::F32s);
impl<S: Simd> Add for X<S> {
    type Output = Self;
    #[cfg_attr(not(debug_assertions), inline(always))]
    fn add(self, b: Self) -> Self {
        Self(self.0, self.0.add(self.1, b.1))
    }
}
impl<S: Simd> Sub for X<S> {
    type Output = Self;
    #[cfg_attr(not(debug_assertions), inline(always))]
    fn sub(self, b: Self) -> Self {
        Self(self.0, self.0.sub(self.1, b.1))
    }
}
impl<S: Simd> Mul for X<S> {
    type Output = Self;
    #[cfg_attr(not(debug_assertions), inline(always))]
    fn mul(self, b: Self) -> Self {
        Self(self.0, self.0.mul(self.1, b.1))
    }
}
impl<S: Simd> Div for X<S> {
    type Output = Self;
    #[cfg_attr(not(debug_assertions), inline(always))]
    fn div(self, b: Self) -> Self {
        Self(self.0, self.0.div(self.1, b.1))
    }
}
impl<S: Simd> Neg for X<S> {
    type Output = Self;
    #[cfg_attr(not(debug_assertions), inline(always))]
    fn neg(self) -> Self {
        Self(self.0, self.0.neg(self.1))
    }
}
impl<S: Simd> X<S> {
    #[cfg_attr(not(debug_assertions), inline(always))]
    fn splat(s: S, v: f32) -> Self {
        Self(s, s.splat_f32(v))
    }
    #[cfg_attr(not(debug_assertions), inline(always))]
    fn load<const W: usize>(s: S, f: impl Fn(usize) -> f32) -> Self {
        Self(s, s.load_f32s(&from_fn::<_, W, _>(f)))
    }
    #[cfg_attr(not(debug_assertions), inline(always))]
    fn lanes<const W: usize>(self) -> [f32; W] {
        let mut a = [0.; W];
        self.0.store_f32s(self.1, &mut a);
        a
    }
    #[cfg_attr(not(debug_assertions), inline(always))]
    fn gt(self, b: Self) -> S::Mask {
        self.0.cmp_gt(self.1, b.1)
    }
    #[cfg_attr(not(debug_assertions), inline(always))]
    fn eq(self, b: Self) -> S::Mask {
        self.0.cmp_eq(self.1, b.1)
    }
    #[cfg_attr(not(debug_assertions), inline(always))]
    fn when(self, m: S::Mask, b: Self) -> Self {
        Self(self.0, self.0.select(m, self.1, b.1))
    }
    #[cfg_attr(not(debug_assertions), inline(always))]
    fn max(self, b: Self) -> Self {
        Self(self.0, self.0.max(self.1, b.1))
    }
    #[cfg_attr(not(debug_assertions), inline(always))]
    fn min(self, b: Self) -> Self {
        Self(self.0, self.0.min(self.1, b.1))
    }
    #[cfg_attr(not(debug_assertions), inline(always))]
    fn flush(self) -> Self {
        Self(self.0, self.0.flush_subnormal(self.1))
    }
}
#[derive(Clone, Copy)]
struct V<S: Simd>(X<S>, X<S>, X<S>);
impl<S: Simd> Add for V<S> {
    type Output = Self;
    #[cfg_attr(not(debug_assertions), inline(always))]
    fn add(self, b: Self) -> Self {
        Self(self.0 + b.0, self.1 + b.1, self.2 + b.2)
    }
}
impl<S: Simd> Sub for V<S> {
    type Output = Self;
    #[cfg_attr(not(debug_assertions), inline(always))]
    fn sub(self, b: Self) -> Self {
        Self(self.0 - b.0, self.1 - b.1, self.2 - b.2)
    }
}
impl<S: Simd> Mul<X<S>> for V<S> {
    type Output = Self;
    #[cfg_attr(not(debug_assertions), inline(always))]
    fn mul(self, b: X<S>) -> Self {
        Self(self.0 * b, self.1 * b, self.2 * b)
    }
}
impl<S: Simd> V<S> {
    #[cfg_attr(not(debug_assertions), inline(always))]
    fn load<const W: usize>(s: S, f: impl Fn(usize) -> Vec3) -> Self {
        Self(
            X::load::<W>(s, |i| f(i).x),
            X::load::<W>(s, |i| f(i).y),
            X::load::<W>(s, |i| f(i).z),
        )
    }
    #[cfg_attr(not(debug_assertions), inline(always))]
    fn lanes<const W: usize>(self) -> [Vec3; W] {
        let x = self.0.lanes::<W>();
        let y = self.1.lanes::<W>();
        let z = self.2.lanes::<W>();
        from_fn(|i| Vec3::new(x[i], y[i], z[i]))
    }
    #[cfg_attr(not(debug_assertions), inline(always))]
    fn dot(self, b: Self) -> X<S> {
        self.0 * b.0 + self.1 * b.1 + self.2 * b.2
    }
    #[cfg_attr(not(debug_assertions), inline(always))]
    fn cross(self, b: Self) -> Self {
        Self(
            self.1 * b.2 - self.2 * b.1,
            self.2 * b.0 - self.0 * b.2,
            self.0 * b.1 - self.1 * b.0,
        )
    }
    #[cfg_attr(not(debug_assertions), inline(always))]
    fn had(self, b: Self) -> Self {
        Self(self.0 * b.0, self.1 * b.1, self.2 * b.2)
    }
    #[cfg_attr(not(debug_assertions), inline(always))]
    fn when(self, m: S::Mask, b: Self) -> Self {
        Self(
            self.0.when(m, b.0),
            self.1.when(m, b.1),
            self.2.when(m, b.2),
        )
    }
    #[cfg_attr(not(debug_assertions), inline(always))]
    fn flush(self) -> Self {
        Self(self.0.flush(), self.1.flush(), self.2.flush())
    }
}
#[derive(Clone, Copy)]
struct M<S: Simd>(V<S>, V<S>, V<S>);
impl<S: Simd> M<S> {
    #[cfg_attr(not(debug_assertions), inline(always))]
    fn mul(&self, x: V<S>) -> V<S> {
        V(self.0.dot(x), self.1.dot(x), self.2.dot(x))
    }
}
trait ContactMass<S: Simd>: Copy {
    fn read<const W: usize>(s: S, r: &Mass<W>) -> Self;
    fn had(self, p: V<S>) -> V<S>;
    fn mul_i(self, t: V<S>) -> V<S>;
    fn normal_inv_mass(self, other: Self, n: V<S>) -> X<S>;
    fn single_normal_inv_mass(self, n: V<S>) -> X<S>;
}
#[derive(Clone, Copy)]
struct FullMass<S: Simd> {
    mass: V<S>,
    inertia: M<S>,
}
impl<S: Simd> ContactMass<S> for FullMass<S> {
    #[inline(always)]
    fn read<const W: usize>(s: S, r: &Mass<W>) -> Self {
        Self {
            mass: r.read_linear(s),
            inertia: r.read_inertia(s),
        }
    }
    #[inline(always)]
    fn had(self, p: V<S>) -> V<S> {
        self.mass.had(p)
    }
    #[inline(always)]
    fn mul_i(self, t: V<S>) -> V<S> {
        self.inertia.mul(t)
    }
    #[inline(always)]
    fn normal_inv_mass(self, other: Self, n: V<S>) -> X<S> {
        n.dot((self.mass + other.mass).had(n))
    }
    #[inline(always)]
    fn single_normal_inv_mass(self, n: V<S>) -> X<S> {
        n.dot(self.mass.had(n))
    }
}
#[derive(Clone, Copy)]
struct IsoMass<S: Simd> {
    inv_m: X<S>,
    inv_i: X<S>,
}
impl<S: Simd> ContactMass<S> for IsoMass<S> {
    #[inline(always)]
    fn read<const W: usize>(s: S, r: &Mass<W>) -> Self {
        Self {
            inv_m: r.linear_x.read(s),
            inv_i: r.angular_xx.read(s),
        }
    }
    #[inline(always)]
    fn had(self, p: V<S>) -> V<S> {
        p * self.inv_m
    }
    #[inline(always)]
    fn mul_i(self, t: V<S>) -> V<S> {
        t * self.inv_i
    }
    #[inline(always)]
    fn normal_inv_mass(self, other: Self, n: V<S>) -> X<S> {
        n.dot(n * (self.inv_m + other.inv_m))
    }
    #[inline(always)]
    fn single_normal_inv_mass(self, n: V<S>) -> X<S> {
        n.dot(n * self.inv_m)
    }
}
struct ContactBody<S: Simd, C: ContactMass<S>> {
    v: V<S>,
    w: V<S>,
    p: V<S>,
    q: V<S>,
    qw: X<S>,
    m: C,
}
impl<S: Simd, C: ContactMass<S>> ContactBody<S, C> {
    #[cfg_attr(not(debug_assertions), inline(always))]
    fn gather<const W: usize>(s: S, r: &Mass<W>, a: &[BodyState3d; W], pose: bool) -> Self {
        Self {
            v: V::load::<W>(s, |i| a[i].lin_vel),
            w: V::load::<W>(s, |i| a[i].ang_vel),
            p: if pose {
                V::load::<W>(s, |i| a[i].delta_pos)
            } else {
                let z = X::splat(s, 0.);
                V(z, z, z)
            },
            q: if pose {
                V::load::<W>(s, |i| {
                    let q = a[i].delta_rot;
                    Vec3::new(q.x, q.y, q.z)
                })
            } else {
                let z = X::splat(s, 0.);
                V(z, z, z)
            },
            qw: if pose {
                X::load::<W>(s, |i| a[i].delta_rot.w)
            } else {
                X::splat(s, 1.)
            },
            m: C::read(s, r),
        }
    }
    #[cfg_attr(not(debug_assertions), inline(always))]
    fn scatter<const W: usize>(&self, a: &mut [BodyState3d; W], active: &[bool; W]) {
        let v = self.v.lanes::<W>();
        let w = self.w.lanes::<W>();
        for i in 0..W {
            if active[i] {
                a[i].lin_vel = v[i];
                a[i].ang_vel = w[i];
            }
        }
    }
    #[cfg_attr(not(debug_assertions), inline(always))]
    fn rotate(&self, n: V<S>, inverse: bool) -> V<S> {
        let t = self.q.cross(n) * X::splat(self.qw.0, 2.0);
        n + t * if inverse { -self.qw } else { self.qw } + self.q.cross(t)
    }
    #[cfg_attr(not(debug_assertions), inline(always))]
    fn vel(&self, r: V<S>) -> V<S> {
        self.v + self.w.cross(r)
    }
}
trait SideA<S: Simd, C: ContactMass<S>> {
    fn gather<const W: usize>(s: S, r: &Mass<W>, a: &[BodyState3d; W], pose: bool) -> Self;
    fn scatter<const W: usize>(&self, a: &mut [BodyState3d; W], active: &[bool; W]);
    fn rotate_inv(&self, n: V<S>) -> V<S>;
    fn sub_p(&self, b_p: V<S>) -> V<S>;
    fn rel_vel(&self, b: &ContactBody<S, C>, ra: V<S>, rb: V<S>) -> V<S>;
    fn rel_w(&self, b_w: V<S>) -> V<S>;
    fn normal_inv_mass(&self, b: &ContactBody<S, C>, n: V<S>) -> X<S>;
    fn point_normal_inv_mass(&self, b: &ContactBody<S, C>, n: V<S>, ra: V<S>, rb: V<S>) -> X<S>;
    fn impulse_pair(&mut self, b: &mut ContactBody<S, C>, ra: V<S>, rb: V<S>, p: V<S>);
    fn impulse_pair_masked(
        &mut self,
        b: &mut ContactBody<S, C>,
        ra: V<S>,
        rb: V<S>,
        p: V<S>,
        mask: S::Mask,
    );
    fn impulse_block(
        &mut self,
        b: &mut ContactBody<S, C>,
        force: V<S>,
        ma: V<S>,
        mb: V<S>,
        n: V<S>,
    );
    fn impulse_torque(&mut self, b: &mut ContactBody<S, C>, torque: V<S>);
    fn impulse_torque_masked(&mut self, b: &mut ContactBody<S, C>, torque: V<S>, mask: S::Mask);
    #[allow(clippy::too_many_arguments)]
    fn finish_impulse(
        &mut self,
        b: &mut ContactBody<S, C>,
        n: V<S>,
        sum: X<S>,
        ta: V<S>,
        tb: V<S>,
        e: X<S>,
        incoming_gt: S::Mask,
    ) -> S::Mask;
}
struct StaticSideA;
impl<S: Simd, C: ContactMass<S>> SideA<S, C> for StaticSideA {
    #[inline(always)]
    fn gather<const W: usize>(_s: S, _r: &Mass<W>, _a: &[BodyState3d; W], _pose: bool) -> Self {
        Self
    }
    #[inline(always)]
    fn scatter<const W: usize>(&self, _a: &mut [BodyState3d; W], _active: &[bool; W]) {}
    #[inline(always)]
    fn rotate_inv(&self, n: V<S>) -> V<S> {
        n
    }
    #[inline(always)]
    fn sub_p(&self, b_p: V<S>) -> V<S> {
        b_p
    }
    #[inline(always)]
    fn rel_vel(&self, b: &ContactBody<S, C>, _ra: V<S>, rb: V<S>) -> V<S> {
        b.vel(rb)
    }
    #[inline(always)]
    fn rel_w(&self, b_w: V<S>) -> V<S> {
        b_w
    }
    #[inline(always)]
    fn normal_inv_mass(&self, b: &ContactBody<S, C>, n: V<S>) -> X<S> {
        b.m.single_normal_inv_mass(n)
    }
    #[inline(always)]
    fn point_normal_inv_mass(&self, b: &ContactBody<S, C>, n: V<S>, _ra: V<S>, rb: V<S>) -> X<S> {
        let rbn = rb.cross(n);
        b.m.single_normal_inv_mass(n) + rbn.dot(b.m.mul_i(rbn))
    }
    #[inline(always)]
    fn impulse_pair(&mut self, b: &mut ContactBody<S, C>, _ra: V<S>, rb: V<S>, p: V<S>) {
        b.v = b.v + b.m.had(p);
        b.w = b.w + b.m.mul_i(rb.cross(p));
    }
    #[inline(always)]
    fn impulse_pair_masked(
        &mut self,
        b: &mut ContactBody<S, C>,
        _ra: V<S>,
        rb: V<S>,
        p: V<S>,
        mask: S::Mask,
    ) {
        b.v = (b.v + b.m.had(p)).when(mask, b.v);
        b.w = (b.w + b.m.mul_i(rb.cross(p))).when(mask, b.w);
    }
    #[inline(always)]
    fn impulse_block(
        &mut self,
        b: &mut ContactBody<S, C>,
        force: V<S>,
        _ma: V<S>,
        mb: V<S>,
        n: V<S>,
    ) {
        b.v = b.v + b.m.had(force);
        b.w = b.w + b.m.mul_i(mb.cross(n));
    }
    #[inline(always)]
    fn impulse_torque(&mut self, b: &mut ContactBody<S, C>, torque: V<S>) {
        b.w = b.w + b.m.mul_i(torque);
    }
    #[inline(always)]
    fn impulse_torque_masked(&mut self, b: &mut ContactBody<S, C>, torque: V<S>, mask: S::Mask) {
        b.w = (b.w + b.m.mul_i(torque)).when(mask, b.w);
    }
    #[inline(always)]
    fn finish_impulse(
        &mut self,
        b: &mut ContactBody<S, C>,
        n: V<S>,
        sum: X<S>,
        _ta: V<S>,
        tb: V<S>,
        e: X<S>,
        incoming_gt: S::Mask,
    ) -> S::Mask {
        let s = sum.0;
        let z = X::splat(s, 0.);
        let one = X::splat(s, 1.);
        let wb = b.m.mul_i(tb);
        let k = sum * n.dot(b.m.had(n * sum)) + tb.dot(wb);
        let linear = sum * n.dot(b.v) + tb.dot(b.w) - k;
        let q = e * e * k;
        let alpha = (X::splat(s, -2.) * (e * linear) / q.when(q.gt(z), one)).min(one);
        let delta = (e * alpha - one)
            .max(z)
            .when(s.mask_and(q.gt(z), incoming_gt), z);
        let p = n * (delta * sum);
        b.v = b.v + b.m.had(p);
        b.w = b.w + wb * delta;
        delta.gt(z)
    }
}
struct DynSideA<S: Simd, C: ContactMass<S>>(ContactBody<S, C>);
impl<S: Simd, C: ContactMass<S>> SideA<S, C> for DynSideA<S, C> {
    #[inline(always)]
    fn gather<const W: usize>(s: S, r: &Mass<W>, a: &[BodyState3d; W], pose: bool) -> Self {
        Self(ContactBody::gather(s, r, a, pose))
    }
    #[inline(always)]
    fn scatter<const W: usize>(&self, a: &mut [BodyState3d; W], active: &[bool; W]) {
        self.0.scatter(a, active);
    }
    #[inline(always)]
    fn rotate_inv(&self, n: V<S>) -> V<S> {
        self.0.rotate(n, true)
    }
    #[inline(always)]
    fn sub_p(&self, b_p: V<S>) -> V<S> {
        b_p - self.0.p
    }
    #[inline(always)]
    fn rel_vel(&self, b: &ContactBody<S, C>, ra: V<S>, rb: V<S>) -> V<S> {
        b.vel(rb) - self.0.vel(ra)
    }
    #[inline(always)]
    fn rel_w(&self, b_w: V<S>) -> V<S> {
        b_w - self.0.w
    }
    #[inline(always)]
    fn normal_inv_mass(&self, b: &ContactBody<S, C>, n: V<S>) -> X<S> {
        self.0.m.normal_inv_mass(b.m, n)
    }
    #[inline(always)]
    fn point_normal_inv_mass(&self, b: &ContactBody<S, C>, n: V<S>, ra: V<S>, rb: V<S>) -> X<S> {
        let ran = ra.cross(n);
        let rbn = rb.cross(n);
        self.0.m.normal_inv_mass(b.m, n) + ran.dot(self.0.m.mul_i(ran)) + rbn.dot(b.m.mul_i(rbn))
    }
    #[inline(always)]
    fn impulse_pair(&mut self, b: &mut ContactBody<S, C>, ra: V<S>, rb: V<S>, p: V<S>) {
        self.0.v = self.0.v - self.0.m.had(p);
        b.v = b.v + b.m.had(p);
        self.0.w = self.0.w - self.0.m.mul_i(ra.cross(p));
        b.w = b.w + b.m.mul_i(rb.cross(p));
    }
    #[inline(always)]
    fn impulse_pair_masked(
        &mut self,
        b: &mut ContactBody<S, C>,
        ra: V<S>,
        rb: V<S>,
        p: V<S>,
        mask: S::Mask,
    ) {
        self.0.v = (self.0.v - self.0.m.had(p)).when(mask, self.0.v);
        b.v = (b.v + b.m.had(p)).when(mask, b.v);
        self.0.w = (self.0.w - self.0.m.mul_i(ra.cross(p))).when(mask, self.0.w);
        b.w = (b.w + b.m.mul_i(rb.cross(p))).when(mask, b.w);
    }
    #[inline(always)]
    fn impulse_block(
        &mut self,
        b: &mut ContactBody<S, C>,
        force: V<S>,
        ma: V<S>,
        mb: V<S>,
        n: V<S>,
    ) {
        self.0.v = self.0.v - self.0.m.had(force);
        b.v = b.v + b.m.had(force);
        self.0.w = self.0.w - self.0.m.mul_i(ma.cross(n));
        b.w = b.w + b.m.mul_i(mb.cross(n));
    }
    #[inline(always)]
    fn impulse_torque(&mut self, b: &mut ContactBody<S, C>, torque: V<S>) {
        self.0.w = self.0.w - self.0.m.mul_i(torque);
        b.w = b.w + b.m.mul_i(torque);
    }
    #[inline(always)]
    fn impulse_torque_masked(&mut self, b: &mut ContactBody<S, C>, torque: V<S>, mask: S::Mask) {
        self.0.w = (self.0.w - self.0.m.mul_i(torque)).when(mask, self.0.w);
        b.w = (b.w + b.m.mul_i(torque)).when(mask, b.w);
    }
    #[inline(always)]
    fn finish_impulse(
        &mut self,
        b: &mut ContactBody<S, C>,
        n: V<S>,
        sum: X<S>,
        ta: V<S>,
        tb: V<S>,
        e: X<S>,
        incoming_gt: S::Mask,
    ) -> S::Mask {
        let s = sum.0;
        let z = X::splat(s, 0.);
        let one = X::splat(s, 1.);
        let wa = self.0.m.mul_i(ta);
        let wb = b.m.mul_i(tb);
        let ns = n * sum;
        let k = sum * (n.dot(self.0.m.had(ns)) + n.dot(b.m.had(ns))) + ta.dot(wa) + tb.dot(wb);
        let linear = sum * n.dot(b.v - self.0.v) + tb.dot(b.w) - ta.dot(self.0.w) - k;
        let q = e * e * k;
        let alpha = (X::splat(s, -2.) * (e * linear) / q.when(q.gt(z), one)).min(one);
        let delta = (e * alpha - one)
            .max(z)
            .when(s.mask_and(q.gt(z), incoming_gt), z);
        let p = n * (delta * sum);
        self.0.v = self.0.v - self.0.m.had(p);
        b.v = b.v + b.m.had(p);
        self.0.w = self.0.w - wa * delta;
        b.w = b.w + wb * delta;
        delta.gt(z)
    }
}
struct Body<S: Simd> {
    v: V<S>,
    w: V<S>,
    p: V<S>,
    q: V<S>,
    qw: X<S>,
    mass: V<S>,
    inertia: M<S>,
}
impl<S: Simd> Body<S> {
    #[cfg_attr(not(debug_assertions), inline(always))]
    fn gather<const W: usize>(s: S, r: &Mass<W>, a: &[BodyState3d; W], pose: bool) -> Self {
        Self {
            v: V::load::<W>(s, |i| a[i].lin_vel),
            w: V::load::<W>(s, |i| a[i].ang_vel),
            p: if pose {
                V::load::<W>(s, |i| a[i].delta_pos)
            } else {
                let z = X::splat(s, 0.);
                V(z, z, z)
            },
            q: if pose {
                V::load::<W>(s, |i| {
                    let q = a[i].delta_rot;
                    Vec3::new(q.x, q.y, q.z)
                })
            } else {
                let z = X::splat(s, 0.);
                V(z, z, z)
            },
            qw: if pose {
                X::load::<W>(s, |i| a[i].delta_rot.w)
            } else {
                X::splat(s, 1.)
            },
            mass: r.read_linear(s),
            inertia: r.read_inertia(s),
        }
    }
    #[cfg_attr(not(debug_assertions), inline(always))]
    fn scatter<const W: usize>(&self, a: &mut [BodyState3d; W], active: &[bool; W]) {
        let v = self.v.lanes::<W>();
        let w = self.w.lanes::<W>();

        for i in 0..W {
            if active[i] {
                a[i].lin_vel = v[i];
                a[i].ang_vel = w[i];
            }
        }
    }
    #[cfg_attr(not(debug_assertions), inline(always))]
    fn rotate(&self, n: V<S>, inverse: bool) -> V<S> {
        let t = self.q.cross(n) * X::splat(self.qw.0, 2.0);
        n + t * if inverse { -self.qw } else { self.qw } + self.q.cross(t)
    }
    #[cfg_attr(not(debug_assertions), inline(always))]
    fn vel(&self, r: V<S>) -> V<S> {
        self.v + self.w.cross(r)
    }
}
#[cfg_attr(not(debug_assertions), inline(always))]
fn impulse<S: Simd>(a: &mut Body<S>, b: &mut Body<S>, ra: V<S>, rb: V<S>, p: V<S>) {
    a.v = a.v - a.mass.had(p);
    b.v = b.v + b.mass.had(p);
    a.w = a.w - a.inertia.mul(ra.cross(p));
    b.w = b.w + b.inertia.mul(rb.cross(p));
}
#[derive(Clone, Copy, PartialEq)]
pub(super) enum Pass {
    Warm,
    Push,
    Relax,
    Finish,
    Propagate,
}
#[cfg_attr(not(debug_assertions), inline(always))]
fn solve_anchor_simd<S: Simd, const W: usize>(
    a: &Body<S>,
    b: &Body<S>,
    ra: V<S>,
    rb: V<S>,
    rhs: V<S>,
    active: &[bool; W],
    isotropic: bool,
) -> V<S> {
    let s = rhs.0.0;
    let z = X::splat(s, 0.);
    let one = X::splat(s, 1.);
    let lin = a.mass + b.mass;
    let ax = V(z, ra.2, -ra.1);
    let ay = V(-ra.2, z, ra.0);
    let az = V(ra.1, -ra.0, z);
    let bx = V(z, rb.2, -rb.1);
    let by = V(-rb.2, z, rb.0);
    let bz = V(rb.1, -rb.0, z);
    // Scale before taking dot products, exactly as in the tensor path.
    let [ia_ax, ia_ay, ia_az, ib_bx, ib_by, ib_bz] = if isotropic {
        let ia = a.inertia.0.0;
        let ib = b.inertia.0.0;
        [ax * ia, ay * ia, az * ia, bx * ib, by * ib, bz * ib]
    } else {
        [
            a.inertia.mul(ax),
            a.inertia.mul(ay),
            a.inertia.mul(az),
            b.inertia.mul(bx),
            b.inertia.mul(by),
            b.inertia.mul(bz),
        ]
    };
    let kxx = lin.0 + ax.dot(ia_ax) + bx.dot(ib_bx);
    let kxy = ax.dot(ia_ay) + bx.dot(ib_by);
    let kxz = ax.dot(ia_az) + bx.dot(ib_bz);
    let kyy = lin.1 + ay.dot(ia_ay) + by.dot(ib_by);
    let kyz = ay.dot(ia_az) + by.dot(ib_bz);
    let kzz = lin.2 + az.dot(ia_az) + bz.dot(ib_bz);
    let scale = kxx.max(kyy.max(kzz));
    let entries = [kxx, kxy, kxz, kyy, kyz, kzz];
    let pos = entries
        .iter()
        .fold(scale.gt(z), |ok, k| s.mask_and(ok, s.is_finite(k.1)));
    let inv_s = one / scale.when(pos, one);
    let pos = s.mask_and(pos, s.is_finite(inv_s.1));
    let inv_s = inv_s.when(pos, z);
    let [xx, xy, xz, yy, yz, zz] = entries.map(|k| k.when(pos, z) * inv_s);
    let cxx = yy * zz - yz * yz;
    let cxy = xz * yz - xy * zz;
    let cxz = xy * yz - xz * yy;
    let cyy = xx * zz - xz * xz;
    let cyz = xy * xz - xx * yz;
    let czz = xx * yy - xy * xy;
    let t = xx + yy + zz;
    let cof_tr = cxx + cyy + czz;
    let det = xx * cxx + xy * cxy + xz * cxz;
    let full = s.mask_and(
        s.mask_and(
            pos,
            s.mask_and(det.gt(z), cof_tr.gt(X::splat(s, 1e-6) * t * t)),
        ),
        s.mask_and(det.gt(X::splat(s, 1e-3) * t * cof_tr), s.is_finite(det.1)),
    );
    let scaled_inverse = inv_s / det.when(full, one);
    let full = s.mask_and(full, s.is_finite(scaled_inverse.1));
    let inv_det = scaled_inverse.when(full, z);
    let out = V(
        (cxx * rhs.0 + cxy * rhs.1 + cxz * rhs.2) * inv_det,
        (cxy * rhs.0 + cyy * rhs.1 + cyz * rhs.2) * inv_det,
        (cxz * rhs.0 + cyz * rhs.1 + czz * rhs.2) * inv_det,
    );
    let act = X::load::<W>(s, |i| if active[i] { 1. } else { 0. }).gt(z);
    let need_fallback = s.mask_and(act, s.mask_not(full));
    if !s.any_true(need_fallback) {
        return out;
    }
    let fb = X::splat(s, 1.).when(need_fallback, z).lanes::<W>();
    let [lxx, lxy, lxz, lyy, lyz, lzz] = [
        kxx.lanes::<W>(),
        kxy.lanes::<W>(),
        kxz.lanes::<W>(),
        kyy.lanes::<W>(),
        kyz.lanes::<W>(),
        kzz.lanes::<W>(),
    ];
    let linear = lin.lanes::<W>();
    let [arm_a, arm_b] = [ra, rb].map(V::lanes::<W>);
    let [tensor_a, tensor_b] = [a.inertia, b.inertia].map(|m| {
        let [x, y, z] = [m.0, m.1, m.2].map(V::lanes::<W>);
        from_fn::<_, W, _>(|i| SymMat3 {
            xx: x[i].x,
            xy: x[i].y,
            xz: x[i].z,
            yy: y[i].y,
            yz: y[i].z,
            zz: z[i].z,
        })
    });
    let rhs_l = rhs.lanes::<W>();
    let mut res = out.lanes::<W>();
    for i in 0..W {
        if fb[i] > 0. {
            let m = crate::mass::anchor_inverse(
                linear[i],
                [arm_a[i], arm_b[i]],
                [tensor_a[i], tensor_b[i]],
            )
            .unwrap_or_else(|| {
                crate::mass::solve_spd3(SymMat3 {
                    xx: lxx[i],
                    xy: lxy[i],
                    xz: lxz[i],
                    yy: lyy[i],
                    yz: lyz[i],
                    zz: lzz[i],
                })
            });
            res[i] = m.mul_vec3(rhs_l[i]);
        }
    }
    V::load::<W>(s, |i| res[i])
}
#[cfg_attr(not(debug_assertions), inline(always))]
fn spherical<S: Simd, const W: usize>(
    s: S,
    j: &mut Anchors<W>,
    a: &mut Body<S>,
    b: &mut Body<S>,
    pass: Pass,
    active: &[bool; W],
) {
    let ra = a.rotate(j.ra.read(s), false);
    let rb = b.rotate(j.rb.read(s), false);
    let old = j.linear.read(s);
    let p = if pass == Pass::Warm {
        old
    } else {
        let v = b.vel(rb) - a.vel(ra);
        let d = if pass == Pass::Relax && !j.has_soft_relax {
            solve_anchor_simd::<S, W>(a, b, ra, rb, v * X::splat(s, -1.), active, j.isotropic)
        } else {
            let z = X::splat(s, 0.);
            let neg_one = X::splat(s, -1.);
            let (rate, scale, decay) = if pass == Pass::Relax {
                let soft = j.soft_relax.read(s).gt(z);
                (
                    j.rate.read(s).when(soft, z),
                    j.scale.read(s).when(soft, neg_one),
                    j.decay.read(s).when(soft, z),
                )
            } else {
                (j.rate.read(s), j.scale.read(s), j.decay.read(s))
            };
            let gap = j.base.read(s) + (b.p - a.p) + (rb - ra);
            solve_anchor_simd::<S, W>(a, b, ra, rb, v + gap * rate, active, j.isotropic) * scale
                - old * decay
        };
        let l = (old + d).flush().lanes::<W>();
        for i in 0..W {
            if active[i] {
                j.linear.set(i, l[i]);
            }
        }
        d
    };
    impulse(a, b, ra, rb, p);
}
#[inline(always)]
fn ge_simd<S: Simd>(a: X<S>, b: X<S>) -> S::Mask {
    a.0.mask_or(a.gt(b), a.eq(b))
}

// Scale before taking minors so the rank test remains relative to trace.
// Every choice, including the two single-row active sets, is lane-local.
#[inline(always)]
fn normal_block<S: Simd>(s: S, x: X<S>, c: X<S>, y: X<S>, r: X<S>, t: X<S>) -> [X<S>; 2] {
    let z = X::splat(s, 0.);
    let one = X::splat(s, 1.);
    #[inline(always)]
    fn safe<S: Simd>(v: X<S>) -> X<S> {
        v.when(v.gt(X::splat(v.0, 0.)), X::splat(v.0, 1.))
    }
    // inv_x and inv_y are independent (pipelined) and yield scale = min(inv_x, inv_y)
    // with zero extra division for scale and zero divisions for l, h, or fallback q.
    let inv_x = one / safe(x);
    let inv_y = one / safe(y);
    let scale = inv_x.when(x.gt(y), inv_y);
    let (a, b, d) = (x * scale, c * scale, y * scale);
    let trace = a + d;
    let det = a * d - b * b;
    let full = det.gt(X::splat(s, 8. * f32::EPSILON) * trace * trace);
    let inv = one / safe(det.when(full, trace * trace));
    let off = (-b).when(full, b) * inv;
    let (rx, ty) = (r * scale, t * scale);
    let u = d.when(full, a) * inv * rx + off * ty;
    let v = off * rx + a.when(full, d) * inv * ty;
    let l = (r * inv_x).when(x.gt(z), z);
    let h = (t * inv_y).when(y.gt(z), z);
    let left = s.mask_and(l.gt(z), ge_simd(c * l, t));
    let right = s.mask_and(h.gt(z), ge_simd(c * h, r));
    let both = s.mask_and(left, right);
    let mut minimum = s.mask_and(both, s.mask_and(c.gt(z), s.mask_not(full)));
    if s.any_true(minimum) {
        // A rank-truncated candidate must still satisfy both active equations.
        #[inline(always)]
        fn residual<S: Simd>(p: X<S>, q: X<S>, rhs: X<S>) -> S::Mask {
            #[inline(always)]
            fn abs<S: Simd>(v: X<S>) -> X<S> {
                v.max(-v)
            }
            let s = p.0;
            ge_simd(
                X::splat(s, 16. * f32::EPSILON) * (abs(p) + abs(q) + abs(rhs)),
                abs(p + q - rhs),
            )
        }
        minimum = s.mask_and(
            minimum,
            s.mask_and(residual(a * u, b * v, rx), residual(b * u, d * v, ty)),
        );
    }
    let empty = s.mask_and(ge_simd(z, r), ge_simd(z, t));
    let interior = s.mask_and(ge_simd(u, z), ge_simd(v, z));
    let single = s.mask_or(left, right);
    let use_pair = s.mask_and(
        interior,
        s.mask_or(minimum, s.mask_and(full, s.mask_not(single))),
    );
    let fallback = s.mask_not(s.mask_or(empty, s.mask_or(use_pair, single)));
    let p = l.max(z);
    let q = ((t - c * p) * inv_y).max(z).when(y.gt(z), z);
    [
        p.when(fallback, z.when(empty, u.when(use_pair, l.when(left, z))))
            .flush(),
        q.when(
            fallback,
            z.when(
                empty,
                v.when(use_pair, h.when(s.mask_and(right, s.mask_not(left)), z)),
            ),
        )
        .flush(),
    ]
}
impl<const W: usize> PointColumns<W> {
    #[inline(always)]
    fn arms<S: Simd>(&self, s: S) -> (V<S>, V<S>) {
        (self.ra.read(s), self.rb.read(s))
    }
}
struct Gap<S: Simd> {
    translation: X<S>,
    da: V<S>,
    db: V<S>,
    base: X<S>,
}
impl<S: Simd> Gap<S> {
    #[inline(always)]
    fn at(&self, x: V<S>, y: V<S>) -> X<S> {
        self.translation + (self.db.dot(y) - self.da.dot(x)) + self.base
    }
}
// Keep every vector operation inside the caller's target-feature boundary.
// In particular, outlining a row closure on baseline x86 loses AVX2.
struct Sweep<S: Simd> {
    h: X<S>,
    rate: X<S>,
    sm: X<S>,
    si: X<S>,
    limit: X<S>,
}
impl<S: Simd> Sweep<S> {
    #[inline(always)]
    fn update_push(
        &self,
        v: X<S>,
        d: X<S>,
        m: X<S>,
        inv_mass: X<S>,
        old: X<S>,
        inv_mult: X<S>,
    ) -> X<S> {
        let Self {
            h,
            rate,
            sm,
            si,
            limit,
        } = *self;
        let s = h.0;
        let z = X::splat(s, 0.);
        let one = X::splat(s, 1.);

        let spec = d.gt(z);
        let bias = (d / h).when(spec, (d * rate).max(limit));
        let mass = one.when(spec, sm);
        // Preserve exact linear-mode compliance when linear inv_mass > 0 (matching
        // wide/flat shapes & heavy-on-light stacks), and fall back to full angular
        // effective mass (m * inv_m == 1) when translation along the normal is locked.
        let k_scale = (m * inv_mass).when(inv_mass.gt(z), one);
        let decay = z.when(spec, si * k_scale * inv_mult);
        let denom = mass + decay;
        let safe_denom = denom.when(denom.gt(z), one);
        (old - (one / safe_denom) * (mass * m * (v + bias) + decay * old))
            .max(z)
            .when(s.mask_and(m.gt(z), denom.gt(z)), z)
            .flush()
    }
    #[inline(always)]
    fn update_relax(&self, v: X<S>, d: X<S>, m: X<S>, old: X<S>) -> X<S> {
        let s = self.h.0;
        let z = X::splat(s, 0.);
        // Keep the continuous Box2D v3 speculative bias `max(0, d / h)` across
        // `d = 0`. A touching witness (`d <= 0`) or one engaged in Push within
        // f32 integration roundoff (`old > 0 && d <= 1e-4`) solves freely; a
        // genuinely separated airborne witness may unload stale load but never
        // gains new compressive impulse mid-air.
        let spec = d.gt(z);
        let bias = (d / self.h).when(spec, z);
        let engaged = s.mask_or(
            s.mask_not(spec),
            s.mask_and(old.gt(z), s.mask_not(d.gt(X::splat(s, 1e-4)))),
        );
        let next = (old - m * (v + bias)).max(z);
        next.when(engaged, next.min(old)).when(m.gt(z), z).flush()
    }
    #[inline(always)]
    #[allow(clippy::too_many_arguments)]
    fn row<C: ContactMass<S>, A: SideA<S, C>, const W: usize>(
        &self,
        p: &PointColumns<W>,
        gap: &Gap<S>,
        a: &A,
        b: &ContactBody<S, C>,
        n: V<S>,
        inv_mass: X<S>,
        ratio: X<S>,
        zero_stiff: S::Mask,
        cross: X<S>,
        old: X<S>,
        other: X<S>,
        relax: bool,
    ) -> (X<S>, X<S>, V<S>, V<S>) {
        let s = self.h.0;
        let z = X::splat(s, 0.);
        let (x, y) = p.arms(s);
        let diag = p.mass.read(s);
        let d = gap.at(x, y);
        let spec = d.gt(z);
        let bias = if relax {
            (d / self.h).when(spec, z)
        } else {
            (d / self.h).when(spec, (d * self.rate).max(self.limit))
        };
        let active_row = if relax {
            diag.gt(z)
        } else {
            s.mask_and(diag.gt(z), s.mask_or(spec, s.mask_not(zero_stiff)))
        };
        let rhs = diag * old + cross * other - (n.dot(a.rel_vel(b, x, y)) + bias);
        let diag_eff = if relax {
            diag
        } else {
            // Use linear inv_mass when free along n (exact vertical-mode frequency
            // for wide/flat patches), falling back to 0.25 * diag when translation is locked.
            let k_scale = inv_mass.when(inv_mass.gt(z), diag * X::splat(s, 0.25));
            (diag + z.when(spec, k_scale * ratio)).when(active_row, z)
        };
        (diag_eff, rhs.when(active_row, z), x, y)
    }
}
#[inline(always)]
fn friction_limit<S: Simd>(load: X<S>, coefficient: X<S>) -> X<S> {
    let z = X::splat(load.0, 0.);
    (load * coefficient).when(load.gt(z), z)
}
#[inline(always)]
fn plane_clamp_uv<S: Simd>(
    x: X<S>,
    y: X<S>,
    cap: X<S>,
    need_rem: bool,
) -> (X<S>, X<S>, X<S>, S::Mask) {
    let s = cap.0;
    let z = X::splat(s, 0.);
    let one = X::splat(s, 1.);

    let scale = x.max(-x).max(y.max(-y));
    let nonzero = scale.gt(z);
    let positive = cap.gt(z);
    if !s.any_true(nonzero) {
        return (z, z, one.when(positive, z), z.gt(one));
    }
    let denom = scale.when(nonzero, one);
    let inv_denom = one / denom;
    let (sx, sy) = (x * inv_denom, y * inv_denom);
    let len = X(s, s.sqrt((sx * sx + sy * sy).1));
    let mag = scale * len;
    let clamp = mag.gt(cap);
    let (nx, ny) = if s.any_true(clamp) {
        let limit = cap / len.when(len.gt(z), one);
        (
            (sx * limit).when(clamp, x).when(positive, z).flush(),
            (sy * limit).when(clamp, y).when(positive, z).flush(),
        )
    } else {
        (x.when(positive, z).flush(), y.when(positive, z).flush())
    };
    let changed = s.mask_or(clamp, s.mask_and(s.mask_not(positive), nonzero));
    if !need_rem {
        return (nx, ny, z, changed);
    }
    // Normalize first to avoid overflow in cap^2. A clamped trial uses the
    // entire sliding budget, even if rounding shortens the result by an ulp.
    let inv_cap = one / cap.when(positive, one);
    let (rx, ry) = (nx * inv_cap, ny * inv_cap);
    let free = (one - (rx * rx + ry * ry)).max(z);
    let rem = X(s, s.sqrt(free.1)).when(s.mask_and(positive, s.mask_not(clamp)), z);
    (nx, ny, rem, changed)
}
#[inline(always)]
fn plane_clamp<S: Simd>(
    u: V<S>,
    v: V<S>,
    x: X<S>,
    y: X<S>,
    cap: X<S>,
    need_rem: bool,
) -> (V<S>, X<S>) {
    let (nx, ny, rem, _) = plane_clamp_uv(x, y, cap, need_rem);
    ((u * nx + v * ny).flush(), rem)
}
#[inline(always)]
fn plane<S: Simd>(
    u: V<S>,
    v: V<S>,
    old: V<S>,
    speed: V<S>,
    [xx, xy, yy]: [X<S>; 3],
    cap: X<S>,
    need_rem: bool,
) -> (V<S>, X<S>) {
    let dx = u.dot(speed);
    let dy = v.dot(speed);
    let x = u.dot(old) - (xx * dx + xy * dy);
    let y = v.dot(old) - (xy * dx + yy * dy);
    plane_clamp(u, v, x, y, cap, need_rem)
}
#[inline(always)]
fn plane_retract<S: Simd>(u: V<S>, v: V<S>, old: V<S>, cap: X<S>, need_rem: bool) -> (V<S>, X<S>) {
    plane_clamp(u, v, u.dot(old), v.dot(old), cap, need_rem)
}
#[cfg_attr(not(debug_assertions), inline(always))]
#[allow(clippy::too_many_arguments)]
fn patch_contact<S: Simd, C: ContactMass<S>, A: SideA<S, C>, const W: usize>(
    s: S,
    c: &mut Patch<W>,
    a: &mut A,
    b: &mut ContactBody<S, C>,
    pass: Pass,
    step: u32,
    iter: u32,
    h: X<S>,
    cfg: SolverConfig,
    active: &[bool; W],
    pose: bool,
) {
    let z = X::splat(s, 0.);
    let one = X::splat(s, 1.);
    let four = X::splat(s, 4.);
    let zero = V(z, z, z);
    let n = c.normal.read(s);
    let ra = c.center_ra.read(s);
    let rb = c.center_rb.read(s);

    let count = c.max_points;

    let mut lambda = c.points.each_ref().map(
        #[inline(always)]
        |p| p.lambda.read(s),
    );
    if pass == Pass::Propagate {
        if !c.has_restitution {
            return;
        }
        if iter == 0
            && let Some(cold_mut) = c.cold.as_deref_mut()
        {
            for (i, &is_active) in active.iter().enumerate() {
                if is_active {
                    cold_mut.propagate_lambda.0[i] = 0.0;
                    cold_mut.propagate_twist_load.0[i] = 0.0;
                }
            }
        }
        let Some(cold) = c.cold.as_deref() else {
            return;
        };
        let (da, db, translation) = if pose {
            (a.rotate_inv(n), b.rotate(n, true), n.dot(a.sub_p(b.p)))
        } else {
            (n, n, z)
        };
        let mut base = c.base.read(s);
        if pose && c.has_skin_radius {
            base = base
                + cold.rad_b.read(s) * (db.dot(n) - one)
                + cold.rad_a.read(s) * (da.dot(n) - one);
        }
        let gap = Gap {
            translation,
            da,
            db,
            base,
        };
        let thresh = X::splat(s, cfg.restitution_threshold);
        let e_col = cold.restitution.read(s);
        let has_e = e_col.gt(z);
        let mut sum_ra = zero;
        let mut sum_rb = zero;
        let mut sum_vn = z;
        let mut sum_arm = z;
        let mut hit_count = z;
        let mut max_speed = z;
        let mut any_hit = z.gt(one);
        for k in 0..count {
            let live = c.count.read(s).gt(X::splat(s, k as f32));
            let (x, y) = c.points[k].arms(s);
            let vn = n.dot(a.rel_vel(b, x, y));
            let g = gap.at(x, y);
            // Only pre-force approach and impulses propagated by other rows bounce.
            let impact = -vn + cold.force_delta[k].read(s).min(z);
            let closing = s.mask_and(
                live,
                s.mask_and(
                    has_e,
                    s.mask_and(impact.gt(thresh), s.mask_not((g + vn * h).gt(z))),
                ),
            );
            any_hit = s.mask_or(any_hit, closing);
            let w = one.when(closing, z);
            sum_ra = sum_ra + x * w;
            sum_rb = sum_rb + y * w;
            sum_vn = sum_vn + (-vn + e_col * impact).when(closing, z);
            sum_arm = sum_arm + c.points[k].arm.read(s).when(closing, z);
            hit_count = hit_count + w;
            max_speed = max_speed.max(impact.when(closing, z));
        }
        if !s.any_true(any_hit) {
            return;
        }
        let inv_n = one / hit_count.when(any_hit, one);
        let avg_ra = sum_ra * inv_n;
        let avg_rb = sum_rb * inv_n;
        let avg_speed = sum_vn * inv_n;
        let avg_arm = sum_arm * inv_n;
        let k_eff = a.point_normal_inv_mass(b, n, avg_ra, avg_rb);
        let valid = s.mask_and(any_hit, k_eff.gt(z));
        if !s.any_true(valid) {
            return;
        }
        let dp = (avg_speed / k_eff.when(valid, one)).when(valid, z).flush();
        a.impulse_pair_masked(b, avg_ra, avg_rb, n * dp, valid);
        let dp_l = dp.lanes::<W>();
        let arm_l = avg_arm.lanes::<W>();
        let spd_l = max_speed.lanes::<W>();
        let valid_l = one.when(valid, z).lanes::<W>();
        let Some(cold_mut) = c.cold.as_deref_mut() else {
            return;
        };
        for i in 0..W {
            if !active[i] || valid_l[i] == 0.0 {
                continue;
            }
            let total_prop = flush_subnormal_f32(cold_mut.propagate_lambda.0[i] + dp_l[i]);
            cold_mut.propagate_lambda.0[i] = total_prop;
            cold_mut.propagate_twist_load.0[i] =
                flush_subnormal_f32(cold_mut.propagate_twist_load.0[i] + dp_l[i] * arm_l[i]);
            c.peak.0[i] = max_f32(c.peak.0[i], total_prop);
            if c.any_measure {
                cold_mut.approach.0[i] = max_f32(cold_mut.approach.0[i], spd_l[i]);
            }
            for k in 0..count {
                cold_mut.incoming[k].0[i] = 0.0;
                c.points[k].lambda.0[i] = 0.0;
            }
            c.tangent_u.0[i] = 0.0;
            c.tangent_v.0[i] = 0.0;
            c.spin.0[i] = 0.0;
            if c.has_rolling {
                cold_mut.roll.set(i, Vec3::ZERO);
            }
        }
        return;
    }
    if pass == Pass::Finish {
        if iter == 0 {
            if cfg.enable_restitution_propagation || !c.has_restitution {
                return;
            }
            let Some(cold) = c.cold.as_deref() else {
                return;
            };
            let thresh = X::splat(s, cfg.restitution_threshold);
            let mut sum = z;
            let (mut ta, mut tb) = (zero, zero);
            let mut any_eligible = z.gt(one);
            for (k, &l) in lambda.iter().enumerate().take(count) {
                let eligible = cold.incoming[k].read(s).gt(thresh);
                let lk = l.when(eligible, z);
                let (x, y) = c.points[k].arms(s);
                sum = sum + lk;
                ta = ta + x.cross(n) * lk;
                tb = tb + y.cross(n) * lk;
                any_eligible = s.mask_or(any_eligible, s.mask_and(eligible, lk.gt(z)));
            }
            if !s.any_true(any_eligible) {
                return;
            }
            let e = one + cold.restitution.read(s);
            let bounced = a.finish_impulse(b, n, sum, ta, tb, e, any_eligible);
            if s.any_true(bounced) {
                let bounced_l = one.when(bounced, z).lanes::<W>();
                let Some(cold) = c.cold.as_deref_mut() else {
                    return;
                };
                for i in 0..W {
                    if !active[i] || bounced_l[i] == 0.0 {
                        continue;
                    }
                    let mut remaining_load = 0.0;
                    for k in 0..count {
                        if cold.incoming[k].0[i] > cfg.restitution_threshold {
                            cold.incoming[k].0[i] = 0.0;
                            c.points[k].lambda.0[i] = 0.0;
                        } else {
                            remaining_load += c.points[k].lambda.0[i];
                        }
                    }
                    if remaining_load <= 0.0 {
                        c.tangent_u.0[i] = 0.0;
                        c.tangent_v.0[i] = 0.0;
                        c.spin.0[i] = 0.0;
                        if c.has_rolling {
                            cold.roll.set(i, Vec3::ZERO);
                        }
                    }
                }
            }
            return;
        }
        // Pass 1 (iter == 1): pure inelastic non-penetration propagation so resting
        // lower contacts pushed down by an upper rebound never end the substep with v_n < 0.
        let (da, db, translation) = if pose {
            (a.rotate_inv(n), b.rotate(n, true), n.dot(a.sub_p(b.p)))
        } else {
            (n, n, z)
        };
        let mut base = c.base.read(s);
        if pose
            && c.has_skin_radius
            && let Some(cold) = c.cold.as_deref()
        {
            base = base
                + cold.rad_b.read(s) * (db.dot(n) - one)
                + cold.rad_a.read(s) * (da.dot(n) - one);
        }
        let gap = Gap {
            translation,
            da,
            db,
            base,
        };
        let paired = if c.has_paired {
            c.paired.read(s).gt(z)
        } else {
            z.gt(one)
        };
        // A symmetric four-point support must not acquire a torque from
        // the order of its corners in this final projection.
        let mut balanced = z.gt(one);
        if c.has_balanced
            && let Some(cold) = c.cold.as_deref()
        {
            let speed = n.dot(a.rel_vel(b, ra, rb));
            balanced = cold.balanced.read(s).gt(z);
            for pt in &c.points {
                let (x, y) = pt.arms(s);
                balanced = s.mask_and(
                    balanced,
                    s.mask_and(
                        n.dot(a.rel_vel(b, x, y)).eq(speed),
                        s.mask_not(gap.at(x, y).gt(z)),
                    ),
                );
            }
            let k = a.normal_inv_mass(b, n);
            let hit = s.mask_and(balanced, s.mask_and(z.gt(speed), k.gt(z)));
            let dp = (-speed / k.when(hit, one)).when(hit, z);
            a.impulse_pair_masked(b, ra, rb, n * dp, hit);
        }
        for k in 0..count {
            let (x, y) = c.points[k].arms(s);
            let d = gap.at(x, y);
            let v_rel = n.dot(a.rel_vel(b, x, y));
            let live = c.count.read(s).gt(X::splat(s, k as f32));
            let raw = c.points[k].mass.read(s);
            let m = if c.has_paired {
                let inv_diag = (one / raw.when(raw.gt(z), one)).when(raw.gt(z), z);
                inv_diag.when(paired, raw)
            } else {
                raw
            };
            let hit = s.mask_and(
                s.mask_and(live, s.mask_not(balanced)),
                s.mask_and(s.mask_not(d.gt(z)), s.mask_and(z.gt(v_rel), m.gt(z))),
            );
            if s.any_true(hit) {
                let dp = (-(m * v_rel)).max(z).when(hit, z).flush();
                a.impulse_pair_masked(b, x, y, n * dp, hit);
            }
        }
        // Clear propagated-bounce-only friction warm cache after Relax so velocities retain the
        // bounce friction impulse while the next substep/tick never warm-starts stale separation drag.
        if cfg.enable_restitution_propagation
            && c.has_restitution
            && let Some(cold_mut) = c.cold.as_deref_mut()
        {
            for (i, &is_active) in active.iter().enumerate() {
                if !is_active || cold_mut.propagate_lambda.0[i] <= 0.0 {
                    continue;
                }
                let mut remaining_load = 0.0;
                for pt in c.points.iter().take(count) {
                    remaining_load += pt.lambda.0[i];
                }
                if remaining_load <= 0.0 {
                    c.tangent_u.0[i] = 0.0;
                    c.tangent_v.0[i] = 0.0;
                    c.spin.0[i] = 0.0;
                    if c.has_rolling {
                        cold_mut.roll.set(i, Vec3::ZERO);
                    }
                }
                cold_mut.propagate_lambda.0[i] = 0.0;
                cold_mut.propagate_twist_load.0[i] = 0.0;
            }
        }
        return;
    }
    // Warming a pair uses its combined linear and angular impulses, just as
    // the paired push/relax sweep does. Keep the uniform centre path first.
    let mut uniform = if c.has_balanced
        && let Some(cold) = c.cold.as_deref()
    {
        cold.balanced.read(s).gt(z)
    } else {
        z.gt(one)
    };
    if pass == Pass::Warm {
        let mut speeds = [z; 4];
        if c.any_measure && step > 0 {
            let (da, db, translation) = if pose {
                (a.rotate_inv(n), b.rotate(n, true), n.dot(a.sub_p(b.p)))
            } else {
                (n, n, z)
            };
            let mut base = c.base.read(s);
            if pose
                && c.has_skin_radius
                && let Some(cold) = c.cold.as_deref()
            {
                base = base
                    + cold.rad_b.read(s) * (db.dot(n) - one)
                    + cold.rad_a.read(s) * (da.dot(n) - one);
            }
            let gap = Gap {
                translation,
                da,
                db,
                base,
            };
            for (k, &l) in lambda.iter().enumerate().take(count) {
                let (x, y) = c.points[k].arms(s);
                let v = n.dot(a.rel_vel(b, x, y));
                let g = gap.at(x, y);
                let live = c.count.read(s).gt(X::splat(s, k as f32));
                let mid_hit = s.mask_and(live, s.mask_and(l.eq(z), s.mask_not((g + v * h).gt(z))));
                speeds[k] = (-v).max(z).when(mid_hit, z);
                if c.has_balanced {
                    uniform = s.mask_and(uniform, l.eq(lambda[0]));
                }
            }
        } else if c.has_balanced {
            for l in &lambda[1..] {
                uniform = s.mask_and(uniform, l.eq(lambda[0]));
            }
        }
        let all_uniform =
            c.has_balanced && !s.any_true(s.mask_and(c.count.read(s).gt(z), s.mask_not(uniform)));
        if c.has_balanced {
            a.impulse_pair(b, ra, rb, n * ((four * lambda[0]).when(uniform, z)));
        }
        if !all_uniform {
            let paired = if c.has_paired {
                c.paired.read(s).gt(z)
            } else {
                z.gt(one)
            };
            if c.has_paired {
                let block = s.mask_and(paired, s.mask_not(uniform));
                if s.any_true(block) {
                    let mut sum = z;
                    let (mut moment_a, mut moment_b) = (zero, zero);
                    for (k, l) in lambda.iter().enumerate() {
                        let (x, y) = c.points[k].arms(s);
                        let l = l.when(block, z);
                        sum = sum + l;
                        moment_a = moment_a + x * l;
                        moment_b = moment_b + y * l;
                    }
                    a.impulse_block(b, n * sum, moment_a, moment_b, n);
                }
            }
            if !c.has_paired || s.any_true(s.mask_and(c.count.read(s).gt(z), s.mask_not(paired))) {
                for (k, &l) in lambda.iter().enumerate().take(count) {
                    let (x, y) = c.points[k].arms(s);
                    let w = if c.has_paired { z.when(paired, l) } else { l };
                    a.impulse_pair(b, x, y, n * w);
                }
            }
        }
        // Integrate the cached angular and linear friction impulses together.
        let tx = c.tangent_u.read(s);
        let ty = c.tangent_v.read(s);
        let has_t = s.mask_or(s.mask_not(tx.eq(z)), s.mask_not(ty.eq(z)));
        if s.any_true(has_t) {
            let u = c.u.read(s);
            let v = n.cross(u).flush();
            let tangent = (u * tx + v * ty).flush();
            a.impulse_pair_masked(b, ra, rb, tangent, has_t);
        }
        if c.resistance {
            let spin = c.spin.read(s);
            if c.has_rolling {
                if let Some(cold) = c.cold.as_deref() {
                    let p = cold.roll.read(s) + n * spin;
                    a.impulse_torque(b, p);
                }
            } else {
                let has_spin = s.mask_not(spin.eq(z));
                if s.any_true(has_spin) {
                    a.impulse_torque_masked(b, n * spin, has_spin);
                }
            }
        }
        if c.any_measure && step > 0 {
            c.record_point_speeds(&speeds, active);
        }
        return;
    }
    let inv_mass = a.normal_inv_mass(b, n);
    let (da, db, translation) = if pose {
        (a.rotate_inv(n), b.rotate(n, true), n.dot(a.sub_p(b.p)))
    } else {
        (n, n, z)
    };
    let mut base = c.base.read(s);
    if pose
        && c.has_skin_radius
        && let Some(cold) = c.cold.as_deref()
    {
        base =
            base + cold.rad_b.read(s) * (db.dot(n) - one) + cold.rad_a.read(s) * (da.dot(n) - one);
    }
    let gap = Gap {
        translation,
        da,
        db,
        base,
    };
    // Off-centre patches can never take the balanced four-point path.
    // Avoid a second walk over their velocities and gaps in Push and Relax.
    let (mut speed, mut d) = (z, z);
    if c.has_balanced {
        let (x, y) = c.points[0].arms(s);
        speed = n.dot(a.rel_vel(b, x, y));
        d = gap.at(x, y);
        for (k, &l) in lambda.iter().enumerate().take(count) {
            let (x, y) = c.points[k].arms(s);
            let v = n.dot(a.rel_vel(b, x, y));
            uniform = s.mask_and(uniform, s.mask_and(v.eq(speed), gap.at(x, y).eq(d)));
            uniform = s.mask_and(uniform, l.eq(lambda[0]));
        }
    }
    let all_uniform =
        c.has_balanced && !s.any_true(s.mask_and(c.count.read(s).gt(z), s.mask_not(uniform)));
    let relax = pass == Pass::Relax;
    let (rate, sm, si) = if !relax {
        if c.uniform_soft {
            (
                X::splat(s, c.soft_scalar[0]),
                X::splat(s, c.soft_scalar[1]),
                X::splat(s, c.soft_scalar[2]),
            )
        } else if let Some(cold) = c.cold.as_deref() {
            (
                cold.soft_bias_rate.read(s),
                cold.soft_mass_scale.read(s),
                cold.soft_impulse_scale.read(s),
            )
        } else {
            (z, one, z)
        }
    } else {
        (z, one, z)
    };
    let sweep = Sweep {
        h,
        rate,
        sm,
        si,
        limit: X::splat(s, -cfg.max_contact_push_speed),
    };
    let old = four * lambda[0];
    let next = if c.has_balanced {
        let m_bal = (one / inv_mass.when(inv_mass.gt(z), one)).when(inv_mass.gt(z), z);
        if relax {
            sweep.update_relax(speed, d, m_bal, old)
        } else {
            sweep.update_push(speed, d, m_bal, inv_mass, old, X::splat(s, 0.25))
        }
    } else {
        z
    };
    let share = (next * X::splat(s, 0.25)).flush();
    if c.has_balanced {
        let applied = four * share;
        a.impulse_pair(b, ra, rb, n * (applied - old).when(uniform, z));
    }
    let mut load = z;
    if all_uniform {
        lambda.fill(share);
    } else {
        let paired = if c.has_paired {
            c.paired.read(s).gt(z)
        } else {
            z.gt(one)
        };
        if c.has_paired {
            let block = s.mask_and(paired, s.mask_not(uniform));
            if s.any_true(block) {
                let eps = X::splat(s, 1e-20);
                let has_stiff = sm.gt(eps);
                let zero_stiff = s.mask_not(has_stiff);
                let ratio = if relax {
                    z
                } else {
                    si * (one / sm.when(has_stiff, one))
                };
                for k in [0, 2] {
                    let cross = c.coupling[k / 2].read(s);
                    // Both rows see the same pre-impulse velocities.
                    let (xx, r, x0, y0) = sweep.row(
                        &c.points[k],
                        &gap,
                        a,
                        b,
                        n,
                        inv_mass,
                        ratio,
                        zero_stiff,
                        cross,
                        lambda[k],
                        lambda[k + 1],
                        relax,
                    );
                    let (yy, t, x1, y1) = sweep.row(
                        &c.points[k + 1],
                        &gap,
                        a,
                        b,
                        n,
                        inv_mass,
                        ratio,
                        zero_stiff,
                        cross,
                        lambda[k + 1],
                        lambda[k],
                        relax,
                    );
                    let [mut l0, mut l1] = normal_block(s, xx, cross, yy, r, t);
                    if relax {
                        let tol = X::splat(s, 1e-4);
                        let d0 = gap.at(x0, y0);
                        let d1 = gap.at(x1, y1);
                        let engaged0 = s.mask_or(
                            s.mask_not(d0.gt(z)),
                            s.mask_and(lambda[k].gt(z), s.mask_not(d0.gt(tol))),
                        );
                        let engaged1 = s.mask_or(
                            s.mask_not(d1.gt(z)),
                            s.mask_and(lambda[k + 1].gt(z), s.mask_not(d1.gt(tol))),
                        );
                        l0 = l0.when(engaged0, l0.min(lambda[k]));
                        l1 = l1.when(engaged1, l1.min(lambda[k + 1]));
                    }
                    let u = (l0 - lambda[k]).when(block, z);
                    let v = (l1 - lambda[k + 1]).when(block, z);
                    a.impulse_block(b, n * (u + v), x0 * u + x1 * v, y0 * u + y1 * v, n);
                    lambda[k] = l0.when(block, lambda[k]);
                    lambda[k + 1] = l1.when(block, lambda[k + 1]);
                }
            }
        }
        let point = if c.has_paired {
            s.mask_and(c.count.read(s).gt(z), s.mask_not(paired))
        } else {
            c.count.read(s).gt(z)
        };
        if !c.has_paired || s.any_true(point) {
            for (k, l) in lambda.iter_mut().enumerate().take(count) {
                let (x, y) = c.points[k].arms(s);
                let mass = c.points[k].mass.read(s);
                let v_rel = n.dot(a.rel_vel(b, x, y));
                let g = gap.at(x, y);
                let new = if relax {
                    sweep.update_relax(v_rel, g, mass, *l)
                } else {
                    sweep.update_push(v_rel, g, mass, inv_mass, *l, one)
                };
                a.impulse_pair(b, x, y, n * (new - *l).when(point, z));
                *l = new.when(point, *l);
            }
        }
        if c.has_balanced {
            for l in &mut lambda {
                *l = share.when(uniform, *l);
            }
        }
    }
    for l in lambda {
        load = load + l;
    }
    let values = lambda.map(
        #[inline(always)]
        |l| l.lanes::<W>(),
    );
    // Only witnesses that reached the surface at the integrated pose
    // contribute to Hit or restitution. Keep the warm cache independent.
    let mut compression = z;
    if relax
        && c.any_measure
        && let Some(cold) = c.cold.as_deref_mut()
    {
        for (k, l) in lambda.iter().enumerate().take(count) {
            let (x, y) = c.points[k].arms(s);
            let d = gap.at(x, y);
            let separated = s.mask_or(
                d.gt(X::splat(s, 1e-4)),
                s.mask_and(d.gt(z), s.mask_not(l.gt(z))),
            );
            compression = compression + z.when(separated, *l);
            let inc = cold.incoming[k].read(s);
            let eligible = z.when(separated, inc).lanes::<W>();
            for (i, &live) in active.iter().enumerate() {
                if live {
                    cold.incoming[k].0[i] = eligible[i];
                }
            }
        }
    }
    let loads = compression.lanes::<W>();
    for i in 0..W {
        if active[i] {
            for (k, v) in values.iter().enumerate() {
                c.points[k].lambda.0[i] = v[i];
            }
            if relax {
                c.peak.0[i] = max_f32(c.peak.0[i], loads[i]);
            }
        }
    }
    // Push must retract stale friction before the pose is integrated. Only
    // Relax solves for new friction, using the same combined yield surface.
    // When Pass::Propagate already applied a normal bounce impulse, carry it
    // into Relax as a friction cone floor (`max(lambda, propagate_lambda)`).
    let tx = c.tangent_u.read(s);
    let ty = c.tangent_v.read(s);
    let friction = c.friction.read(s);
    let friction_load = if relax
        && c.has_restitution
        && let Some(cold) = c.cold.as_deref()
    {
        load.max(cold.propagate_lambda.read(s))
    } else {
        load
    };
    let slide_cap = friction_limit(friction_load, friction);
    if !relax {
        let spin = c.spin.read(s);
        let has_spin = c.resistance && s.any_true(s.mask_not(spin.eq(z)));
        let (nx, ny, remaining, t_changed) = plane_clamp_uv(tx, ty, slide_cap, has_spin);
        if s.any_true(t_changed) {
            let u = c.u.read(s);
            let v = n.cross(u).flush();
            let dt = (u * (nx - tx) + v * (ny - ty)).flush();
            a.impulse_pair_masked(b, ra, rb, dt, t_changed);
            let nx_l = nx.lanes::<W>();
            let ny_l = ny.lanes::<W>();
            for i in 0..W {
                if active[i] {
                    c.tangent_u.0[i] = nx_l[i];
                    c.tangent_v.0[i] = ny_l[i];
                }
            }
        }
        if !c.resistance {
            return;
        }
        if has_spin {
            let mut twist_load = z;
            for (k, &l) in lambda.iter().enumerate().take(count) {
                twist_load = twist_load + c.points[k].arm.read(s) * l;
            }
            let patch_cap = remaining * friction_limit(twist_load, friction);
            let cap = if c.has_twist {
                if let Some(cold) = c.cold.as_deref() {
                    friction_limit(load, cold.twist.read(s)) + patch_cap
                } else {
                    patch_cap
                }
            } else {
                patch_cap
            };
            let twist = spin.min(cap).max(-cap).flush();
            let tw_changed = s.mask_not(twist.eq(spin));
            if s.any_true(tw_changed) {
                a.impulse_torque_masked(b, n * (twist - spin), tw_changed);
                let tw_l = twist.lanes::<W>();
                for i in 0..W {
                    if active[i] {
                        c.spin.0[i] = tw_l[i];
                    }
                }
            }
        }
        if !c.has_rolling {
            return;
        }
        let Some(cold) = c.cold.as_deref_mut() else {
            return;
        };
        let u = c.u.read(s);
        let v = n.cross(u).flush();
        let roll = cold.roll.read(s);
        let roll_cap = friction_limit(load, cold.rolling.read(s));
        let (r, _) = plane_retract(u, v, roll, roll_cap, false);
        a.impulse_torque(b, r - roll);
        let r = r.lanes::<W>();
        for i in 0..W {
            if active[i] {
                cold.roll.set(i, r[i]);
            }
        }
        return;
    }
    let u = c.u.read(s);
    let v = n.cross(u).flush();
    let base_rel = a.rel_vel(b, ra, rb);
    let rel = if c.has_speed {
        if let Some(cold) = c.cold.as_deref() {
            base_rel - u * cold.speed.read(s)
        } else {
            base_rel
        }
    } else {
        base_rel
    };
    let dx = u.dot(rel);
    let dy = v.dot(rel);
    let trial_x = tx - (c.tangent_mass_xx.read(s) * dx + c.tangent_mass_xy.read(s) * dy);
    let trial_y = ty - (c.tangent_mass_xy.read(s) * dx + c.tangent_mass_yy.read(s) * dy);
    let (nx, ny, remaining, _) = plane_clamp_uv(trial_x, trial_y, slide_cap, c.resistance);
    let dt = (u * (nx - tx) + v * (ny - ty)).flush();
    a.impulse_pair(b, ra, rb, dt);
    let nx_l = nx.lanes::<W>();
    let ny_l = ny.lanes::<W>();
    if !c.resistance {
        for i in 0..W {
            if active[i] {
                c.tangent_u.0[i] = nx_l[i];
                c.tangent_v.0[i] = ny_l[i];
            }
        }
        return;
    }
    let spin = c.spin.read(s);
    let mut twist_load = z;
    for (k, &l) in lambda.iter().enumerate().take(count) {
        twist_load = twist_load + c.points[k].arm.read(s) * l;
    }
    if c.has_restitution
        && let Some(cold) = c.cold.as_deref()
    {
        twist_load = twist_load.max(cold.propagate_twist_load.read(s));
    }
    let patch_cap = remaining * friction_limit(twist_load, friction);
    let cap = if c.has_twist {
        if let Some(cold) = c.cold.as_deref() {
            friction_limit(friction_load, cold.twist.read(s)) + patch_cap
        } else {
            patch_cap
        }
    } else {
        patch_cap
    };
    let rel_w = a.rel_w(b.w);
    let trial = spin - c.spin_mass.read(s) * n.dot(rel_w);
    let twist = trial.min(cap).max(-cap).flush();
    a.impulse_torque(b, n * (twist - spin));
    let twist_l = twist.lanes::<W>();
    if !c.has_rolling {
        for i in 0..W {
            if active[i] {
                c.tangent_u.0[i] = nx_l[i];
                c.tangent_v.0[i] = ny_l[i];
                c.spin.0[i] = twist_l[i];
            }
        }
        return;
    }
    let Some(cold) = c.cold.as_deref_mut() else {
        return;
    };
    let roll = cold.roll.read(s);
    let roll_cap = friction_limit(friction_load, cold.rolling.read(s));
    let (r, _) = plane(
        u,
        v,
        roll,
        rel_w,
        [
            cold.roll_mass_xx.read(s),
            cold.roll_mass_xy.read(s),
            cold.roll_mass_yy.read(s),
        ],
        roll_cap,
        false,
    );
    a.impulse_torque(b, r - roll);
    let r = r.lanes::<W>();
    for i in 0..W {
        if active[i] {
            c.tangent_u.0[i] = nx_l[i];
            c.tangent_v.0[i] = ny_l[i];
            c.spin.0[i] = twist_l[i];
            cold.roll.set(i, r[i]);
        }
    }
}
const MAX_LINEAR_SPEED_3D: f32 = 400.0;
const MAX_BULLET_LINEAR_SPEED_3D: f32 = 5000.0;
const QUARANTINE_VELOCITY_LIMIT: f32 = 1e15;

#[inline(always)]
fn clamp_vec3_speed(v: Vec3, max_speed: f32) -> Vec3 {
    if !v.is_finite() {
        return v;
    }
    let m = max_f32(abs_f32(v.x), max_f32(abs_f32(v.y), abs_f32(v.z)));
    // Leave extreme velocities above QUARANTINE_VELOCITY_LIMIT untouched so the
    // quarantine firewall catches numerical overflow bombs, while rescaling via
    // infinity-norm so clamping never overflows intermediate squares.
    if m <= max_speed * 0.577_350_26 || m > QUARANTINE_VELOCITY_LIMIT {
        return v;
    }
    let inv_m = 1.0 / m;
    let sx = v.x * inv_m;
    let sy = v.y * inv_m;
    let sz = v.z * inv_m;
    let norm = sqrt_f32(sx * sx + sy * sy + sz * sz);
    if m * norm > max_speed {
        let scale = max_speed / norm;
        Vec3::new(sx * scale, sy * scale, sz * scale).flush_subnormal()
    } else {
        v
    }
}

#[derive(Clone, Copy, Default)]
struct Budget {
    h: f32,
    steps: u32,
    iters: u32,
    linear: Vec3,
    angular: Vec3,
    inv_i: SymMat3,
    local_inv_i: SymMat3,
    rot_epoch: u32,
    bits: u8,
    kinematic: bool,
    bullet: bool,
    rotating: bool,
}
impl Budget {
    #[inline(always)]
    fn integrate_velocity<P: WorldPos3>(&mut self, b: &BodySim3d<P>, v: &mut BodyState3d) {
        let h = self.h;
        v.lin_vel = mask(
            ((v.lin_vel + self.linear * h) * (1.0 / (1.0 + h * b.linear_damping)))
                .flush_subnormal(),
            self.bits,
        );
        let mut w = mask(
            (v.ang_vel + self.angular * h) * (1.0 / (1.0 + h * b.angular_damping)),
            self.bits >> 3,
        );
        let cap = ::core::f32::consts::FRAC_PI_2 / h;
        w = clamp_vec3_speed(w, cap);
        let w_max = max_f32(abs_f32(w.x), max_f32(abs_f32(w.y), abs_f32(w.z)));
        let m = b.inertia;
        if w != Vec3::ZERO
            && w_max <= QUARANTINE_VELOCITY_LIMIT
            && self.bits & 56 != 56
            && m.xx > 0.
            && m.yy > 0.
            && m.zz > 0.
            && (m.xx != m.yy || m.yy != m.zz || m.xy != 0. || m.xz != 0. || m.yz != 0.)
        {
            let q = v.delta_rot * b.rotation;
            let w0 = q.inv_rotate(w);
            if self.bits & 56 == 0 {
                w = q.rotate(gyro(m, w0, h));
            } else {
                // Project the gyroscopic torque through the restricted world inertia.
                let momentum = q.rotate(m.mul_vec3(w0));
                w += b.world_inv_i(self.bits, q).mul_vec3(momentum.cross(w)) * h;
            }
        }
        v.ang_vel = w.flush_subnormal();
    }

    #[inline(always)]
    fn integrate_position(&self, v: &mut BodyState3d) -> bool {
        let max_rot = ::core::f32::consts::FRAC_PI_2;
        if !self.kinematic {
            let lin_cap = if self.bullet {
                MAX_BULLET_LINEAR_SPEED_3D
            } else {
                MAX_LINEAR_SPEED_3D
            };
            v.lin_vel = clamp_vec3_speed(v.lin_vel, lin_cap);
            v.ang_vel = clamp_vec3_speed(v.ang_vel, max_rot / self.h);
        }
        v.delta_pos += v.lin_vel * self.h;
        let w = v.ang_vel;
        let speed = w.length();
        if speed > 1e-20 && speed.is_finite() {
            let prev = v.delta_rot;
            let dq = Quat::from_axis_angle(
                w * (1. / speed),
                if self.kinematic {
                    speed * self.h
                } else {
                    min_f32(speed * self.h, max_rot)
                },
            );
            v.delta_rot = (dq * v.delta_rot).normalize();
            v.delta_rot != prev
        } else {
            false
        }
    }
}

fn rotation_parts(angle: f32) -> Res<usize> {
    finite(angle.is_finite())?;
    let mut parts = 1;
    while angle > ::core::f32::consts::FRAC_PI_2 * parts as f32 {
        if parts >= 4096 {
            return Err(PhysicsError::CapacityExceeded);
        }
        parts *= 2;
    }
    Ok(parts)
}

pub(super) fn target_velocity<P: WorldPos3>(
    b: &BodySim3d<P>,
    p: P,
    q: Quat,
    dt: f32,
) -> (Vec3, Vec3) {
    (
        p.sub_to_f32(b.position) * (1. / dt),
        b.rotation.rotate(angular_error(b.rotation, q)) * (1. / dt),
    )
}

impl<P: WorldPos3> World3dCore<P> {
    pub(super) fn kinematic_spin_may_exceed_parts(&self, dt: f32) -> bool {
        let h = dt / self.s.config.substeps.max(1) as f32;
        for &id in &self.s.continuous {
            let Ok(slot) = self.s.slot(id) else {
                continue;
            };
            if slot.body_type() != BodyType::Kinematic || self.s.sim(slot).target.is_some() {
                continue;
            }
            if rotation_parts(self.s.state(slot).ang_vel.length() * h).is_err() {
                return true;
            }
        }
        false
    }

    pub(super) fn preflight_trajectories(&self, dt: f32) -> Res {
        // Detection may merge islands. Reject tracks that cannot fit even
        // with the maximum permitted extra budget, before publishing pairs.
        let h = dt / (self.s.config.substeps + 64) as f32;
        for &id in &self.s.continuous {
            let slot = self.s.slot(id)?;
            if slot.body_type() != BodyType::Kinematic {
                continue;
            }
            // Pose targets use the shortest arc (at most pi). Leave overflow
            // in their derived velocities to the normal quarantine path.
            if self.s.sim(slot).target.is_some() {
                continue;
            }
            let w = self.s.state(slot).ang_vel;
            rotation_parts(w.length() * h)?;
        }
        Ok(())
    }

    pub(super) fn predict_free(
        &self,
        b: &BodySim3d<P>,
        mut v: BodyState3d,
        bits: u8,
        h: f32,
        steps: u32,
    ) -> BodyState3d {
        let rigid = b.rigid(bits);
        let mut r = Budget {
            bits,
            h,
            linear: self.s.gravity * (if b.inv_mass > 0. { b.gravity_scale } else { 0. })
                + product(b.force, rigid.inv_mass),
            angular: rigid.inv_i.mul_vec3(b.torque),
            ..Default::default()
        };
        for step in 0..steps {
            if step != 0 && b.rotating_inertia(bits) {
                r.angular = b
                    .world_inv_i(bits, v.delta_rot * b.rotation)
                    .mul_vec3(b.torque);
            }
            r.integrate_velocity(b, &mut v);
            r.integrate_position(&mut v);
        }
        v.finish_velocities(bits);
        v
    }
    pub(super) fn predict_unconstrained(
        &self,
        b: &BodySim3d<P>,
        mut v: BodyState3d,
        slot: BodySlot,
        dt: f32,
    ) -> Res<BodyState3d> {
        let cfg = self.s.config;
        let steps = cfg.substeps + cfg.extra_substeps.max(b.steps);
        let mut r = Budget {
            h: dt / steps as f32,
            linear: self.s.gravity * (if b.inv_mass > 0. { b.gravity_scale } else { 0. })
                + Vec3::ZERO,
            bits: slot.locked_axes().0,
            kinematic: slot.body_type() == BodyType::Kinematic,
            bullet: slot.flags() & body_flags::IS_BULLET != 0,
            ..Default::default()
        };
        let gravity_only = BodySim3d {
            linear_damping: 0.,
            angular_damping: 0.,
            ..*b
        };
        for _ in 0..steps {
            if !r.kinematic {
                r.integrate_velocity(&gravity_only, &mut v);
            }
            r.integrate_position(&mut v);
        }
        finite(v.flags == 0 && v.lin_vel.is_finite() && v.ang_vel.is_finite())?;
        v.finish_velocities(r.bits);
        Ok(v)
    }
}

// Exact, ordered inputs to greedy coloring. Full generational handles and
// slots distinguish even a swap-remove followed by reuse of the same index.
#[derive(PartialEq)]
struct ContactKey {
    key: PairKey,
    shapes: [ShapeId; 2],
    bodies: [BodyId; 2],
    slots: [BodySlot; 2],
    sensor: Option<usize>,
    count: u8,
    concave: [bool; 2],
}
#[derive(PartialEq)]
struct JointKey {
    id: JointId,
    bodies: [BodyId; 2],
    slots: [BodySlot; 2],
    kind: Kind,
    collide_connected: bool,
}
#[derive(Default)]
struct Topology {
    valid: bool,
    body_epoch: u64,
    shape_epoch: u64,
    awake: Vec<(BodyId, BodySlot)>,
    contacts: Vec<ContactKey>,
    joints: Vec<JointKey>,
}
// Update in place, avoiding a second copy of the previous frame. A partial
// update on error is never eligible for reuse.
fn match_entry<T: PartialEq>(cache: &mut Vec<T>, index: usize, entry: T) -> bool {
    if let Some(old) = cache.get_mut(index) {
        if *old == entry {
            return true;
        }
        *old = entry;
    } else {
        cache.push(entry);
    }
    false
}
impl Topology {
    fn refresh<P: WorldPos3>(&mut self, s: &State<P>, persistent_contacts: bool) -> Res<bool> {
        let awake = &s.sets.awake_set.sims;
        let mut same = ::core::mem::take(&mut self.valid)
            && self.awake.len() == awake.len()
            && self.contacts.len() == s.contacts.pairs.len()
            && self.joints.len() == s.links.len();
        self.awake.truncate(awake.len());
        self.contacts.truncate(s.contacts.pairs.len());
        self.joints.truncate(s.links.len());
        for (i, b) in awake.iter().enumerate() {
            same &= match_entry(&mut self.awake, i, (b.id, s.slot(b.id)?));
        }
        let body_epoch = s.ids.body.epoch();
        let shape_epoch = s.ids.shape.epoch();
        let skip_contacts = same
            && persistent_contacts
            && self.body_epoch == body_epoch
            && self.shape_epoch == shape_epoch;
        if !skip_contacts {
            for (i, p) in s.contacts.pairs.iter().enumerate() {
                let [a, b] = p.bodies;
                let [x, y] = p.shapes;
                same &= match_entry(
                    &mut self.contacts,
                    i,
                    ContactKey {
                        key: p.key,
                        shapes: p.shapes,
                        bodies: p.bodies,
                        slots: [s.slot(a)?, s.slot(b)?],
                        sensor: p.sensor,
                        count: p.count,
                        concave: [
                            s.shape(x)?.data().shape.is_concave(),
                            s.shape(y)?.data().shape.is_concave(),
                        ],
                    },
                );
            }
            self.body_epoch = body_epoch;
            self.shape_epoch = shape_epoch;
        }
        for (i, l) in s.links.iter().enumerate() {
            let d = l.desc;
            same &= match_entry(
                &mut self.joints,
                i,
                JointKey {
                    id: l.id,
                    bodies: [d.body_a, d.body_b],
                    slots: [s.slot(d.body_a)?, s.slot(d.body_b)?],
                    kind: Kind::joint(d.kind),
                    collide_connected: d.collide_connected,
                },
            );
        }
        Ok(same)
    }
}
#[derive(Clone, Copy, Default)]
struct SlimBody<P> {
    com: P,
    inv_mass: Vec3,
    inv_i: SymMat3,
    rotation: Quat,
    encoded_state: u32,
    iso_inv_i: f32,
    isotropic: bool,
    is_static: bool,
}
impl<P: WorldPos3> SlimBody<P> {
    #[inline(always)]
    fn rigid(self) -> Rigid {
        Rigid {
            rotation: self.rotation,
            state: BodyState3d::default(),
            inv_mass: self.inv_mass,
            inv_i: self.inv_i,
        }
    }
}
#[derive(Default)]
struct Preparation<P> {
    topology: Topology,
    bodies: Vec<SlimBody<P>>,
    has_rotating: bool,
    // dt and material settings are constant within a tick. Index by substeps.
    soft: Vec<Option<[Softness; 2]>>,
}
impl<P: WorldPos3> Preparation<P> {
    #[inline(always)]
    fn endpoint(&self, slot: BodySlot, sim: &BodySim3d<P>) -> SlimBody<P> {
        if slot.set_index == SET_AWAKE {
            self.bodies[slot.local_index as usize]
        } else {
            let p = sim.prepared(slot.locked_axes().0, 0);
            let inv_mass = p.rigid.inv_mass;
            let inv_i = p.rigid.inv_i;
            let iso_i = isotropic(inv_i);
            SlimBody {
                com: p.com,
                inv_mass,
                inv_i,
                rotation: p.rigid.rotation,
                encoded_state: p.encoded_state,
                iso_inv_i: if iso_i { inv_i.xx } else { -1.0 },
                isotropic: iso_i && inv_mass.x == inv_mass.y && inv_mass.y == inv_mass.z,
                is_static: p.encoded_state == STATIC_DUMMY_ENCODED
                    && inv_mass == Vec3::ZERO
                    && inv_i == SymMat3::ZERO,
            }
        }
    }
}
#[derive(Default)]
pub(super) struct Scratch<P> {
    prepared: Preparation<P>,
    pub tracks: Tracks,
    graph: ConstraintGraph,
    proof: DisjointVerifier,
    budget: Vec<Budget>,
    read: Vec<BodyState3d>,
    w4: Pack<4>,
    w8: Pack<8>,
}
#[derive(Clone, Copy, Default, PartialEq)]
enum Kind {
    #[default]
    Contact,
    Spherical,
    Fixed,
    Hinge,
    Rail,
    Distance,
    Joint,
}
impl Kind {
    fn joint(k: JointKind3d) -> Self {
        match k {
            JointKind3d::Spherical => Self::Spherical,
            JointKind3d::Fixed => Self::Fixed,
            JointKind3d::Distance(..) => Self::Distance,
            JointKind3d::Revolute(None, None) => Self::Hinge,
            JointKind3d::Prismatic(None, None) => Self::Rail,
            _ => Self::Joint,
        }
    }
    // Only disjoint colors can be partitioned. Keep the original order
    // within each partition and across the entire overflow stage.
    fn partition<'a>(
        ids: &'a [u32],
        topology: &'a Topology,
        overflow: bool,
    ) -> impl Iterator<Item = (Kind, usize)> + 'a {
        const KINDS: [Kind; 6] = [
            Kind::Spherical,
            Kind::Fixed,
            Kind::Distance,
            Kind::Hinge,
            Kind::Rail,
            Kind::Joint,
        ];
        let kinds = if overflow { &KINDS[..1] } else { &KINDS[..] };
        kinds.iter().flat_map(move |&want| {
            ids.iter().filter_map(move |&id| {
                let kind = topology.joints[id as usize].kind;
                (overflow || kind == want).then_some((kind, id as usize))
            })
        })
    }
    fn storage(self) -> Self {
        match self {
            Self::Spherical | Self::Contact => self,
            _ => Self::Joint,
        }
    }
}
// Keep the ordinary, unbreakable path free of per-lane reaction work.
struct Peaks<const W: usize> {
    any: bool,
    lanes: [breakage::Peak; W],
}
impl<const W: usize> Default for Peaks<W> {
    fn default() -> Self {
        Self {
            any: false,
            lanes: [breakage::Peak::default(); W],
        }
    }
}
// Reaction is homogeneous in the impulse columns. Rescale by an exact
// power of two if a finite vector overflowed the f32 squared norm.
fn reaction_impulses(j: &Joint, linear: Vec3, qa: Quat, qb: Quat) -> (f64, f64) {
    let (f, t) = j.reaction(linear, qa, qb);
    if f.is_finite() && t.is_finite() {
        return (f.into(), t.into());
    }
    let scale = f32::from_bits((127 - 72) << 23);
    let mut scaled = *j;
    scaled.angular = j.angular * scale;
    scaled.rows = scaled.rows.map(|x| x * scale);
    let (fs, ts) = scaled.reaction(linear * scale, qa, qb);
    let recover = |v: f32, small: f32| {
        if v.is_finite() {
            f64::from(v)
        } else {
            f64::from(small) / f64::from(scale)
        }
    };
    (recover(f, fs), recover(t, ts))
}
impl<const W: usize> Peaks<W> {
    fn set(&mut self, i: usize, peak: breakage::Peak) {
        self.any = peak.enabled || (i != 0 && self.any);
        self.lanes[i] = peak;
    }
}
// The high-volume spherical path stores tick-start lever arms, bias,
// impulse columns and optional reaction peaks. Rotated lever arms and
// the instantaneous 3x3 effective mass are formed per substep.
#[derive(Default)]
struct Anchors<const W: usize> {
    peaks: Peaks<W>,
    isotropic: bool,
    has_soft_relax: bool,
    ra: Triplet<W>,
    rb: Triplet<W>,
    base: Triplet<W>,
    linear: Triplet<W>,
    rate: Column<W>,
    scale: Column<W>,
    decay: Column<W>,
    soft_relax: Column<W>,
}
impl<const W: usize> Anchors<W> {
    fn set(&mut self, i: usize, j: &Joint) {
        self.ra.set(i, j.ra);
        self.rb.set(i, j.rb);
        self.base.set(i, j.base);
        self.linear.set(i, j.linear);
        self.rate.0[i] = j.soft.bias_rate;
        self.scale.0[i] = -j.soft.mass_scale;
        self.decay.0[i] = j.soft.impulse_scale;
        let soft = j.is_soft();
        self.soft_relax.0[i] = if soft { 1.0 } else { 0.0 };
        self.has_soft_relax = (i != 0 && self.has_soft_relax) || soft;
    }
}
#[derive(Default)]
struct MassExtra<const W: usize> {
    linear_yz: [Column<W>; 2],
    angular_rest: [Column<W>; 5],
}
#[derive(Default)]
struct Mass<const W: usize> {
    linear_x: Column<W>,
    angular_xx: Column<W>,
    // Lazily allocated only when a lane has anisotropic mass or inertia (-216 B/side inline).
    extra: Option<Box<MassExtra<W>>>,
}
impl<const W: usize> Mass<W> {
    #[inline(always)]
    fn ensure_extra(&mut self) -> &mut MassExtra<W> {
        let lx = self.linear_x;
        let xx = self.angular_xx;
        self.extra.get_or_insert_with(|| {
            Box::new(MassExtra {
                linear_yz: [lx, lx],
                angular_rest: [
                    Column::default(),
                    Column::default(),
                    xx,
                    Column::default(),
                    xx,
                ],
            })
        })
    }
    #[inline(always)]
    fn read_linear<S: Simd>(&self, s: S) -> V<S> {
        let lx = self.linear_x.read(s);
        if let Some(ex) = self.extra.as_deref() {
            V(lx, ex.linear_yz[0].read(s), ex.linear_yz[1].read(s))
        } else {
            V(lx, lx, lx)
        }
    }
    #[inline(always)]
    fn read_inertia<S: Simd>(&self, s: S) -> M<S> {
        let xx = self.angular_xx.read(s);
        if let Some(ex) = self.extra.as_deref() {
            let [xy, xz, yy, yz, zz] = ex.angular_rest.map(|c| c.read(s));
            M(V(xx, xy, xz), V(xy, yy, yz), V(xz, yz, zz))
        } else {
            let z = X::splat(s, 0.);
            M(V(xx, z, z), V(z, xx, z), V(z, z, xx))
        }
    }
    fn rigid(&self, i: usize, rotation: Quat, state: BodyState3d) -> Rigid {
        let lx = self.linear_x.0[i];
        let xx = self.angular_xx.0[i];
        if let Some(ex) = self.extra.as_deref() {
            Rigid {
                inv_mass: Vec3::new(lx, ex.linear_yz[0].0[i], ex.linear_yz[1].0[i]),
                inv_i: SymMat3 {
                    xx,
                    xy: ex.angular_rest[0].0[i],
                    xz: ex.angular_rest[1].0[i],
                    yy: ex.angular_rest[2].0[i],
                    yz: ex.angular_rest[3].0[i],
                    zz: ex.angular_rest[4].0[i],
                },
                rotation,
                state,
            }
        } else {
            Rigid {
                inv_mass: Vec3::splat(lx),
                inv_i: SymMat3 {
                    xx,
                    xy: 0.,
                    xz: 0.,
                    yy: xx,
                    yz: 0.,
                    zz: xx,
                },
                rotation,
                state,
            }
        }
    }
    #[inline(always)]
    fn set_inv_i(&mut self, i: usize, m: SymMat3) {
        self.angular_xx.0[i] = m.xx;
        if self.extra.is_some() || !isotropic(m) {
            let ex = self.ensure_extra();
            ex.angular_rest[0].0[i] = m.xy;
            ex.angular_rest[1].0[i] = m.xz;
            ex.angular_rest[2].0[i] = m.yy;
            ex.angular_rest[3].0[i] = m.yz;
            ex.angular_rest[4].0[i] = m.zz;
        }
    }
    #[inline(always)]
    fn set_fast(&mut self, i: usize, r: &Rigid, iso: bool) {
        self.linear_x.0[i] = r.inv_mass.x;
        self.angular_xx.0[i] = r.inv_i.xx;
        if self.extra.is_some() || !iso {
            let ex = self.ensure_extra();
            ex.linear_yz[0].0[i] = r.inv_mass.y;
            ex.linear_yz[1].0[i] = r.inv_mass.z;
            ex.angular_rest[0].0[i] = r.inv_i.xy;
            ex.angular_rest[1].0[i] = r.inv_i.xz;
            ex.angular_rest[2].0[i] = r.inv_i.yy;
            ex.angular_rest[3].0[i] = r.inv_i.yz;
            ex.angular_rest[4].0[i] = r.inv_i.zz;
        }
    }
    #[inline(always)]
    fn set_zero(&mut self, i: usize) {
        self.linear_x.0[i] = 0.;
        self.angular_xx.0[i] = 0.;
        if let Some(ex) = self.extra.as_deref_mut() {
            ex.linear_yz[0].0[i] = 0.;
            ex.linear_yz[1].0[i] = 0.;
            for c in &mut ex.angular_rest {
                c.0[i] = 0.;
            }
        }
    }
}
#[derive(Default)]
struct Patches<const W: usize> {
    first: Patch<W>,
    extra: Vec<Patch<W>>,
    extra_len: usize,
}
struct Joints<const W: usize> {
    kind: Kind,
    anchors: Anchors<W>,
    joint: [Joint; W],
    a: [Quat; W],
    b: [Quat; W],
}
impl<const W: usize> Default for Joints<W> {
    fn default() -> Self {
        Self {
            kind: Kind::Joint,
            anchors: Default::default(),
            joint: [Joint::default(); W],
            a: [Quat::IDENTITY; W],
            b: [Quat::IDENTITY; W],
        }
    }
}
impl<const W: usize> Joints<W> {
    #[allow(clippy::too_many_arguments)]
    #[cfg_attr(not(debug_assertions), inline(always))]
    fn solve_wide<S: Simd>(
        &mut self,
        s: S,
        a: &mut Body<S>,
        b: &mut Body<S>,
        x: &[BodyState3d; W],
        y: &[BodyState3d; W],
        h: X<S>,
        pass: Pass,
        active: &[bool; W],
    ) {
        let z = X::splat(s, 0.);
        let one = X::splat(s, 1.);
        let warm = pass == Pass::Warm;
        let (rate, scale, decay) = if pass == Pass::Relax {
            if self.anchors.has_soft_relax {
                let soft = self.anchors.soft_relax.read(s).gt(z);
                (
                    self.anchors.rate.read(s).when(soft, z),
                    self.anchors.scale.read(s).when(soft, -one),
                    self.anchors.decay.read(s).when(soft, z),
                )
            } else {
                (z, -one, z)
            }
        } else {
            (
                self.anchors.rate.read(s),
                self.anchors.scale.read(s),
                self.anchors.decay.read(s),
            )
        };
        if matches!(self.kind, Kind::Hinge | Kind::Fixed) {
            spherical(s, &mut self.anchors, a, b, pass, active);
        }
        let mut ra = a.rotate(self.anchors.ra.read(s), false);
        let rb = b.rotate(self.anchors.rb.read(s), false);
        let gap = self.anchors.base.read(s) + (b.p - a.p) + (rb - ra);
        let mut qa = [Quat::IDENTITY; W];
        let mut err = [Vec3::ZERO; W];
        let mut hinge_axes = [[Vec3::ZERO; 2]; W];
        let mut hinge_errs = [[0.0; 2]; W];
        if self.kind != Kind::Distance && !(warm && self.kind == Kind::Fixed) {
            for i in 0..W {
                if active[i] {
                    qa[i] = (x[i].delta_rot * self.a[i]) * self.joint[i].frame.local_rot_a;
                    let qb = (y[i].delta_rot * self.b[i]) * self.joint[i].frame.local_rot_b;
                    if self.kind == Kind::Hinge {
                        (hinge_axes[i], hinge_errs[i]) =
                            crate::joint::hinge_perpendicular_rows(qa[i], qb);
                    } else {
                        err[i] = angular_error(qa[i], qb);
                    }
                }
            }
        }
        if matches!(self.kind, Kind::Fixed | Kind::Rail) {
            let old = V::load::<W>(s, |i| self.joint[i].angular);
            let p = if warm {
                old
            } else {
                let k = |i: usize| self.joint[i].angular_mass;
                let mass = M(
                    V::load::<W>(s, |i| Vec3::new(k(i).xx, k(i).xy, k(i).xz)),
                    V::load::<W>(s, |i| Vec3::new(k(i).xy, k(i).yy, k(i).yz)),
                    V::load::<W>(s, |i| Vec3::new(k(i).xz, k(i).yz, k(i).zz)),
                );
                let residual = from_fn::<_, W, _>(|i| qa[i].rotate(err[i]));
                let dp = mass.mul(b.w - a.w + V::load::<W>(s, |i| residual[i]) * rate) * scale
                    - old * decay;
                let next = (old + dp).flush().lanes::<W>();
                for i in 0..W {
                    if active[i] {
                        self.joint[i].angular = next[i];
                    }
                }
                dp
            };
            a.w = a.w - a.inertia.mul(p);
            b.w = b.w + b.inertia.mul(p);
            if self.kind == Kind::Fixed {
                return;
            }
            // The rail normal co-rotates with A, contributing omega_a x gap.
            ra = ra + gap;
        }
        let angular = self.kind == Kind::Hinge;
        let distance = self.kind == Kind::Distance;
        for axis in 0..if distance { 1 } else { 2 } {
            let index = if distance {
                0
            } else if angular {
                4 + axis
            } else {
                1 + axis
            };
            let old = X::load::<W>(s, |i| self.joint[i].rows[index]);
            let relative = if angular {
                b.w - a.w
            } else {
                b.vel(rb) - a.vel(ra)
            };
            let mut lo = X::splat(s, -f32::MAX);
            let mut hi = X::splat(s, f32::MAX);
            let mut target = z;
            let mut enabled = one.gt(z);
            let mut speculative = z.gt(one);
            let (n, error) = if distance {
                let len = X(s, s.sqrt(gap.dot(gap).1));
                let regular = len.gt(X::splat(s, 1e-8));
                let mut n = gap * (one / len.when(regular, one));
                let bounds = |i: usize| match self.joint[i].kind {
                    JointKind3d::Distance(l, u) => (l, u),
                    _ => (0., 0.),
                };
                let min = X::load::<W>(s, |i| bounds(i).0);
                let max = X::load::<W>(s, |i| bounds(i).1);
                // Coincident rope endpoints have no radial direction. Predict
                // the upper stop along the free relative velocity in those lanes.
                if s.any_true(s.mask_not(regular)) {
                    let mut normals = n.lanes::<W>();
                    let lengths = len.lanes::<W>();
                    let speeds = relative.lanes::<W>();
                    let mut live = [1.; W];
                    for i in 0..W {
                        if active[i] && lengths[i] <= 1e-8 {
                            let (l, _) = bounds(i);
                            if speeds[i].length_squared() > 1e-16 {
                                normals[i] = speeds[i].normalize_or_zero();
                            } else if l != 0. {
                                normals[i] = ((x[i].delta_rot * self.a[i])
                                    * self.joint[i].frame.local_rot_a)
                                    .rotate(Vec3::X);
                            } else {
                                live[i] = 0.;
                                normals[i] = Vec3::ZERO;
                            }
                        }
                    }
                    enabled = X::load::<W>(s, |i| live[i]).gt(z);
                    n = V::load::<W>(s, |i| normals[i]);
                }
                // A coincident pair already separating fast enough can reach the
                // interval this step. Enforce its far stop on the predicted ray.
                let separating =
                    s.mask_and(s.mask_not(regular), s.mask_not(min.gt(n.dot(relative) * h)));
                let lower = min.when(s.mask_and(min.gt(z), s.mask_not(separating)), lo);
                let fixed = lower.eq(max);
                let below = lower.gt(len);
                let above = len.gt(max);
                let inside = s.mask_not(s.mask_or(fixed, s.mask_or(below, above)));
                let dl = len - lower;
                let du = len - max;
                let travel = n.dot(relative) * h;
                let hit_lower = (-dl).gt(travel);
                let hit_upper = travel.gt(-du);
                speculative = inside;
                let active_inside =
                    s.mask_or(s.mask_or(hit_lower, hit_upper), s.mask_not(old.eq(z)));
                let inside_lower =
                    s.mask_or(hit_lower, s.mask_and(s.mask_not(hit_upper), old.gt(z)));
                if warm {
                    enabled = s.mask_and(enabled, s.mask_not(inside));
                } else {
                    enabled = s.mask_and(enabled, s.mask_or(s.mask_not(inside), active_inside));
                }
                let lower_side = s.mask_or(below, s.mask_and(inside, inside_lower));
                lo = lo.when(s.mask_or(fixed, s.mask_not(lower_side)), z);
                hi = hi.when(s.mask_or(fixed, lower_side), z);
                target = ((-dl).when(inside_lower, -du) / h).when(inside, z);
                (n, z.when(inside, dl.when(s.mask_or(fixed, below), du)))
            } else if angular {
                let n = V::load::<W>(s, |i| hinge_axes[i][axis]);
                (n, X::load::<W>(s, |i| hinge_errs[i][axis]))
            } else {
                let e = [Vec3::Y, Vec3::Z][axis];
                let normals = from_fn::<_, W, _>(|i| qa[i].rotate(e));
                let n = V::load::<W>(s, |i| normals[i]);
                (n, gap.dot(n))
            };
            let clamp = |v: X<S>| v.max(lo).min(hi);
            let (next, p) = if warm {
                let p = clamp(old).when(enabled, z);
                (p, p)
            } else {
                let k = if angular {
                    M(
                        a.inertia.0 + b.inertia.0,
                        a.inertia.1 + b.inertia.1,
                        a.inertia.2 + b.inertia.2,
                    )
                    .mul(n)
                } else {
                    n.had(a.mass + b.mass)
                        + a.inertia.mul(ra.cross(n)).cross(ra)
                        + b.inertia.mul(rb.cross(n)).cross(rb)
                };
                let den = n.dot(k);
                let valid = s.mask_and(enabled, den.gt(z));
                let dp = (-one).when(speculative, scale)
                    * (n.dot(relative) - target + rate * error)
                    / den.when(valid, one)
                    - z.when(speculative, decay) * old;
                let mut next = clamp(old + dp).flush().when(valid, old);
                if distance {
                    // A coincident slack rope explicitly drops its stale cache.
                    next = z.when(s.mask_and(s.mask_not(enabled), n.dot(n).eq(z)), next);
                }
                (next, (next - old).when(valid, z))
            };
            let cache = next.lanes::<W>();
            for i in 0..W {
                if active[i] {
                    self.joint[i].rows[index] = cache[i];
                }
            }
            let p = n * p;
            if angular {
                a.w = a.w - a.inertia.mul(p);
                b.w = b.w + b.inertia.mul(p);
            } else {
                impulse(a, b, ra, rb, p);
            }
        }
    }
}

// Only the transient borrow is tagged. Each backing vector has its own stride.
enum View<'a, const W: usize> {
    Contact(&'a mut Patches<W>),
    Spherical(&'a mut Anchors<W>),
    Joint(&'a mut Joints<W>),
}
trait Rows<const W: usize>: Default + Send {
    const KIND: Kind;
    fn view(&mut self) -> View<'_, W>;
}
impl<const W: usize> Rows<W> for Patches<W> {
    const KIND: Kind = Kind::Contact;
    #[inline(always)]
    fn view(&mut self) -> View<'_, W> {
        View::Contact(self)
    }
}
impl<const W: usize> Rows<W> for Anchors<W> {
    const KIND: Kind = Kind::Spherical;
    #[inline(always)]
    fn view(&mut self) -> View<'_, W> {
        View::Spherical(self)
    }
}
impl<const W: usize> Rows<W> for Joints<W> {
    const KIND: Kind = Kind::Joint;
    #[inline(always)]
    fn view(&mut self) -> View<'_, W> {
        View::Joint(self)
    }
}
#[derive(Clone, Copy, Default, PartialEq)]
struct Rate {
    steps: u32,
    iters: u32,
}
struct Batch<const W: usize, D> {
    a: Mass<W>,
    b: Mass<W>,
    h: Column<W>,
    rate: [Rate; W],
    uniform: bool,
    bounce: bool,
    static_a: bool,
    isotropic: bool,
    invalid: [bool; W],
    ids: [usize; W],
    states: ([u32; W], [u32; W]),
    error: Option<PhysicsError>,
    len: usize,
    data: D,
}
impl<const W: usize, D: Default> Default for Batch<W, D> {
    fn default() -> Self {
        Self {
            a: Default::default(),
            b: Default::default(),
            h: Column([1.; W]),
            rate: [Rate::default(); W],
            uniform: true,
            bounce: false,
            static_a: false,
            isotropic: false,
            invalid: [false; W],
            ids: [0; W],
            states: ([0; W], [0; W]),
            error: None,
            len: 0,
            data: Default::default(),
        }
    }
}
#[derive(Clone, Copy, Default)]
struct Stage {
    start: usize,
    end: usize,
    overflow: bool,
}
#[derive(Clone, Copy)]
struct Run {
    kind: Kind,
    first: usize,
    end: usize,
    count: usize,
    stage: usize,
    offset: usize,
    all_static_a: bool,
    all_isotropic: bool,
}
#[derive(Default)]
struct Storage<const W: usize, D> {
    active: usize,
    items: Vec<Batch<W, D>>,
    len: usize,
}
fn refresh_batches<const W: usize, D: Rows<W>>(
    budget: &[Budget],
    batches: &mut [Batch<W, D>],
    rot_epoch: u32,
) {
    for batch in batches {
        for i in 0..batch.len {
            let id_a = batch.states.0[i];
            let id_b = batch.states.1[i];
            let da =
                is_dynamic_state(id_a) && budget[decode_state_index(id_a)].rot_epoch == rot_epoch;
            let db =
                is_dynamic_state(id_b) && budget[decode_state_index(id_b)].rot_epoch == rot_epoch;
            if !da && !db {
                continue;
            }
            if da {
                batch.a.set_inv_i(i, budget[decode_state_index(id_a)].inv_i);
            }
            if db {
                batch.b.set_inv_i(i, budget[decode_state_index(id_b)].inv_i);
            }
            let a = batch.a.rigid(i, Quat::IDENTITY, Default::default());
            let b = batch.b.rigid(i, Quat::IDENTITY, Default::default());
            let static_a = batch.static_a
                || (id_a == STATIC_DUMMY_ENCODED
                    && a.inv_mass == Vec3::ZERO
                    && a.inv_i == SymMat3::ZERO);
            let static_b = id_b == STATIC_DUMMY_ENCODED
                && b.inv_mass == Vec3::ZERO
                && b.inv_i == SymMat3::ZERO;
            match batch.data.view() {
                View::Contact(p) => {
                    for patch in ::core::iter::once(&mut p.first).chain(&mut p.extra[..p.extra_len])
                    {
                        patch.refresh_mass(i, &a, &b, static_a, static_b);
                    }
                }
                View::Joint(j) => {
                    if matches!(
                        j.joint[i].kind,
                        JointKind3d::Fixed | JointKind3d::Prismatic(..) | JointKind3d::Motor(..)
                    ) {
                        j.joint[i].angular_mass = crate::mass::solve_spd3(a.inv_i + b.inv_i);
                    }
                }
                View::Spherical(j) => j.isotropic = false,
            }
        }
    }
}
impl<const W: usize, D: Rows<W>> Storage<W, D> {
    fn mass_chunk(&self, minimum: usize) -> usize {
        // Sparse batches can have as few as one active lane.
        if self.active < minimum.max(129) {
            self.len.max(1)
        } else {
            128 / W
        }
    }
    fn refresh_mass(
        &mut self,
        budget: &[Budget],
        rot_epoch: u32,
        scheduler: &dyn TaskScheduler,
        minimum: usize,
    ) -> Res {
        if self.len == 0 {
            return Ok(());
        }
        let chunk = self.mass_chunk(minimum);
        for_each_dense_chunk(
            &mut self.items[..self.len],
            chunk,
            TaskKind::SolverGang,
            scheduler,
            |_, batches| refresh_batches(budget, batches, rot_epoch),
        )
    }
    fn push_local(&mut self, id: usize, new: bool, a: u32, b: u32, dummy: u32) -> usize {
        let end = self.push(id, new);
        let batch = &mut self.items[end - 1];
        if new {
            batch.states = ([dummy; W], [dummy; W]);
        }
        batch.states.0[batch.len - 1] = a;
        batch.states.1[batch.len - 1] = b;
        end
    }
    fn push(&mut self, id: usize, new: bool) -> usize {
        self.active += 1;
        if new {
            if self.len == self.items.len() {
                self.items.push(Default::default());
            }
            self.items[self.len].len = 0;
            self.len += 1;
        }
        let b = &mut self.items[self.len - 1];
        b.ids[b.len] = id;
        b.len += 1;
        self.len
    }
}
#[derive(Clone, Copy)]
struct Writeback {
    batch: usize,
    lane: usize,
    // None means that the ordered store must handle a slab or empty pair.
    valid: Option<bool>,
}
impl<const W: usize> Patch<W> {
    fn write_warm(&self, i: usize, h: f32, w: &mut Warm) -> bool {
        w.lambda = from_fn(|k| self.points[k].lambda.0[i]);
        let u = self.u.get(i);
        let v = self.normal.get(i).cross(u).flush_subnormal();
        w.slide = (u * self.tangent_u.0[i] + v * self.tangent_v.0[i]).flush_subnormal();
        w.spin = self.spin.0[i];
        w.roll = if self.has_rolling {
            self.cold.as_deref().map_or(Vec3::ZERO, |c| c.roll.get(i))
        } else {
            Vec3::ZERO
        };
        w.last_h = h;
        w.lambda.iter().all(|v| v.is_finite())
            && w.slide.is_finite()
            && w.roll.is_finite()
            && w.spin.is_finite()
    }
}
// Persistent local storage. Only local indices enter the worker loop, so the
// global states and topology remain shared read-only until the ordered merge.
#[derive(Default)]
struct IslandGroupPlan<const W: usize> {
    built: bool,
    count: usize,
    groups: Vec<IslandGroup<W>>,
    order: Vec<usize>,
    local: Vec<(usize, usize)>,
}
#[derive(Default)]
struct IslandGroup<const W: usize> {
    global: Vec<usize>,
    states: Vec<BodyState3d>,
    budgets: Vec<Budget>,
    free: Vec<Vec3>,
    warm: Vec<BodyState3d>,
    spherical: Storage<W, Anchors<W>>,
    joints: Storage<W, Joints<W>>,
    runs: Vec<Run>,
    error: Option<PhysicsError>,
}
impl<const W: usize> IslandGroupPlan<W> {
    fn build<P: WorldPos3>(
        &mut self,
        s: &State<P>,
        topology: &Topology,
        graph: &ConstraintGraph,
        islands: &PersistentIslandGraph,
    ) {
        self.built = true;
        self.count = 0;
        let sims = &s.sets.awake_set.sims;
        // Apply logical limits before packing. They are independent of the
        // selected backend, the number of workers and the allocation-local roots.
        if sims.len() < 512
            || s.links.is_empty()
            || !s.contacts.pairs.is_empty()
            || topology
                .awake
                .iter()
                .any(|(_, slot)| slot.body_type() != BodyType::Dynamic)
        {
            return;
        }
        self.order.clear();
        self.order.extend(0..sims.len());
        self.order.sort_unstable_by_key(|&i| sims[i].id.raw());
        self.local.clear();
        self.local.resize(sims.len(), (usize::MAX, 0));
        let mut count = 0;
        let mut components = 0;
        for &i in &self.order {
            if self.local[i].0 != usize::MAX {
                continue;
            }
            let Some(root) = islands.island_of(sims[i].id.index) else {
                return;
            };
            let n = islands.body_count(root) as usize;
            if n == 0 || n > 64 {
                return;
            }
            components += 1;
            if count == 0 || self.groups[count - 1].global.len() + n > 128 {
                if count == self.groups.len() {
                    self.groups.push(Default::default());
                }
                let group = &mut self.groups[count];
                group.global.clear();
                group.runs.clear();
                group.spherical.active = 0;
                group.spherical.len = 0;
                group.joints.active = 0;
                group.joints.len = 0;
                count += 1;
            }
            let group = &mut self.groups[count - 1];
            let before = group.global.len();
            islands.visit_bodies(root, |k| {
                let Some(slot) = s.slots.get(k as usize) else {
                    return;
                };
                if slot.set_index == SET_AWAKE {
                    let index = slot.local_index as usize;
                    self.local[index] = (count - 1, group.global.len());
                    group.global.push(index);
                }
            });
            if group.global.len() != before + n {
                return;
            }
        }
        if components < 32 {
            return;
        }
        for (stage, (color, bucket)) in graph.ordered_color_stages().enumerate() {
            if matches!(
                color,
                ColorStage::DynamicOverflow | ColorStage::StaticOverflow
            ) && !bucket.joints.is_empty()
            {
                return;
            }
            for (kind, id) in Kind::partition(&bucket.joints, topology, false) {
                let key = &topology.joints[id];
                let [a, b] = key.slots;
                let (ids, n) = owners(a, b);
                let g = self.local[ids[0] as usize].0;
                if n == 0 || g >= count || (n == 2 && g != self.local[ids[1] as usize].0) {
                    return;
                }
                let group = &mut self.groups[g];
                // An extra state at the end is the immutable static/tail dummy.
                let dummy = group.global.len() as u32;
                let encode = |slot: BodySlot| {
                    if slot.set_index == SET_AWAKE {
                        encode_dynamic_state(self.local[slot.local_index as usize].1 as u32)
                    } else {
                        dummy
                    }
                };
                let fresh = group
                    .runs
                    .last()
                    .is_none_or(|r| r.stage != stage || r.kind != kind);
                let new = fresh || group.runs.last().is_some_and(|r| r.count.is_multiple_of(W));
                let end = if kind == Kind::Spherical {
                    group
                        .spherical
                        .push_local(id, new, encode(a), encode(b), dummy)
                } else {
                    group
                        .joints
                        .push_local(id, new, encode(a), encode(b), dummy)
                };
                if fresh {
                    group.runs.push(Run {
                        kind,
                        stage,
                        first: end - 1,
                        end,
                        count: 0,
                        offset: 0,
                        all_static_a: false,
                        all_isotropic: false,
                    });
                }
                if let Some(r) = group.runs.last_mut() {
                    r.count += 1;
                    r.end = end;
                }
            }
        }
        self.count = count;
    }
}
impl<const W: usize> IslandGroup<W> {
    fn solve<P: WorldPos3>(
        &mut self,
        s: &State<P>,
        broad: &Broad,
        prep: &Preparation<P>,
        budget: &[Budget],

        level: SimdLevel,
    ) -> Res {
        let awake = &s.sets.awake_set;
        self.states.clear();
        self.budgets.clear();
        for &i in &self.global {
            self.states.push(awake.states[i]);
            self.budgets.push(budget[i]);
        }
        self.states.push(BodyState3d::default());
        if s.config.enable_sleeping {
            self.free.resize(self.global.len(), Vec3::ZERO);
        }
        let s = &s;
        let paths = s.paths.as_ref();
        macro_rules! prepare {
            ($storage:ident) => {
                for batch in &mut self.$storage.items[..self.$storage.len] {
                    batch.prepare::<P, false>(
                        s,
                        broad,
                        budget,
                        prep,
                        hooks::MaterialCombiners::default(),
                        false,
                    )?;
                }
            };
        }
        prepare!(spherical);
        prepare!(joints);
        let sims = &awake.sims;
        let cfg = s.config;
        let g = self;
        let steps = g.budgets.iter().map(|r| r.steps).max().unwrap_or(0);
        let iters = g.budgets.iter().map(|r| r.iters).max().unwrap_or(1);
        for step in 0..steps {
            for (i, (v, r)) in g.states.iter_mut().zip(&mut g.budgets).enumerate() {
                if step < r.steps {
                    r.integrate_velocity(&sims[g.global[i]], v);
                    if cfg.enable_sleeping && step + 1 == r.steps {
                        g.free[i] = v.lin_vel;
                    }
                }
            }
            let mut run = |states: &mut [BodyState3d], pass, iter| {
                for r in &g.runs {
                    macro_rules! solve {
                        ($storage:ident) => {
                            dispatch_simd(
                                level,
                                LocalPass {
                                    states,
                                    batches: &mut g.$storage.items[r.first..r.end],
                                    pass,
                                    step,
                                    iter,
                                    cfg,
                                    paths,
                                },
                            )
                        };
                    }
                    if r.kind == Kind::Spherical {
                        solve!(spherical);
                    } else {
                        solve!(joints);
                    }
                }
            };
            if cfg.enable_warm_starting {
                run(&mut g.states, Pass::Warm, 0);
            }
            if step == 0 {
                sanitize(&mut g.states);
                if cfg.enable_determinism_log {
                    g.warm.clone_from(&g.states);
                }
            }
            for i in 0..iters {
                run(&mut g.states, Pass::Push, i);
            }
            for (v, r) in g.states.iter_mut().zip(&g.budgets) {
                if step < r.steps {
                    r.integrate_position(v);
                }
            }
            for i in 0..iters {
                run(&mut g.states, Pass::Relax, i);
            }
        }
        Ok(())
    }
}

// Keep the gather and the arithmetic in the same target-feature boundary.
// An out-of-line closure around batch.run would spill every AVX register.
struct LocalPass<'a, const W: usize, D> {
    states: &'a mut [BodyState3d],
    batches: &'a mut [Batch<W, D>],
    pass: Pass,
    step: u32,
    iter: u32,
    cfg: SolverConfig,
    paths: &'a crate::path::PathRegistry,
}
impl<const W: usize, D: Rows<W>> SimdDispatch for LocalPass<'_, W, D> {
    type Output = ();
    #[inline(always)]
    fn call<S: Simd>(self, s: S) {
        if S::LANES != W {
            return;
        }
        let states = self.states;
        for batch in self.batches {
            let get = |id| states[decode_state_index(id)];
            let mut a = batch.states.0.map(get);
            let mut b = batch.states.1.map(get);
            batch.run(
                s, &mut a, &mut b, self.pass, self.step, self.iter, self.cfg, self.paths,
            );
            for i in 0..batch.len {
                for (id, v) in [(batch.states.0[i], a[i]), (batch.states.1[i], b[i])] {
                    if is_dynamic_state(id) {
                        let dst = &mut states[decode_state_index(id)];
                        dst.lin_vel = v.lin_vel;
                        dst.ang_vel = v.ang_vel;
                    }
                }
            }
        }
    }
}
impl<const W: usize> Pack<W> {
    fn reserve(&mut self, pairs: usize) -> Res {
        reserve(&mut self.reverse, pairs)?;
        reserve(&mut self.runs, 33 * 6)?;
        let contact_slots = (pairs.div_ceil(W) + 33).min(512);
        reserve(&mut self.contacts.items, contact_slots)?;
        while self.contacts.items.len() < contact_slots {
            self.contacts.items.push(Default::default());
        }
        for b in &mut self.contacts.items[..contact_slots] {
            let _ = b.a.ensure_extra();
            let _ = b.b.ensure_extra();
            if b.data.first.cold.is_none() {
                b.data.first.cold = Some(Box::default());
            }
        }
        let joint_slots = (pairs.div_ceil(W) + 33).min(128);
        reserve(&mut self.joints.items, joint_slots)?;
        while self.joints.items.len() < joint_slots {
            self.joints.items.push(Default::default());
        }
        for b in &mut self.joints.items[..joint_slots] {
            let _ = b.a.ensure_extra();
            let _ = b.b.ensure_extra();
        }
        self.verified.rebuild(|indices| {
            reserve(indices, contact_slots + joint_slots)?;
            Ok(())
        })?;
        Ok(())
    }
}
impl<P> Scratch<P> {
    pub(super) fn reserve(&mut self, bodies: usize, pairs: usize, mode: SimdMode) -> Res {
        reserve(&mut self.prepared.topology.awake, bodies)?;
        reserve(&mut self.prepared.topology.contacts, pairs)?;
        reserve(&mut self.prepared.topology.joints, pairs)?;
        reserve(&mut self.prepared.bodies, bodies)?;
        reserve(&mut self.prepared.soft, 128)?;
        reserve(&mut self.tracks.offsets, bodies)?;
        reserve(&mut self.tracks.parts, bodies)?;
        reserve(&mut self.tracks.samples, bodies.saturating_mul(16))?;
        reserve(&mut self.budget, bodies)?;
        reserve(&mut self.read, bodies.saturating_add(1))?;
        if bodies > 0 {
            let last = (bodies - 1) as u32;
            let _ = self.graph.try_add_contact(0, &[last]);
            self.graph.clear_preserving_capacity();
            let pair = if bodies > 1 {
                &[0u32, 1][..]
            } else {
                &[0u32][..]
            };
            for _ in 0..32 {
                let _ = self.graph.try_add_contact(0, pair);
            }
            self.graph.clear_preserving_capacity();
            for _ in 0..32 {
                let _ = self.graph.try_add_contact(0, &[0]);
            }
            self.graph.clear_preserving_capacity();
            for _ in 0..32 {
                let _ = self.graph.try_add_rigid_mesh_contact(0, 1, pair);
            }
            self.graph.clear_preserving_capacity();
            for _ in 0..32 {
                let _ = self.graph.try_add_rigid_mesh_contact(0, 1, &[0]);
            }
            self.graph.clear_preserving_capacity();
            for _ in 0..32 {
                let _ = self.graph.try_add_joint(0, pair);
            }
            self.graph.clear_preserving_capacity();
            for _ in 0..32 {
                let _ = self.graph.try_add_joint(0, &[0]);
            }
            self.graph.clear_preserving_capacity();
        }
        #[cfg(target_arch = "x86_64")]
        if SimdLevel::resolve(mode) == SimdLevel::Avx2 {
            return self.w8.reserve(pairs);
        }
        let _ = mode;
        self.w4.reserve(pairs)
    }
}
struct Pack<const W: usize> {
    islands: IslandGroupPlan<W>,
    reverse: Vec<Writeback>,
    planned: bool,
    any_bounce: bool,
    contacts: Storage<W, Patches<W>>,
    spherical: Storage<W, Anchors<W>>,
    joints: Storage<W, Joints<W>>,

    verified: VerifiedColorTable<W>,
    stages: [Stage; 33],
    runs: Vec<Run>,
}
impl<const W: usize> Default for Pack<W> {
    fn default() -> Self {
        Self {
            islands: Default::default(),
            planned: false,
            any_bounce: false,
            reverse: Vec::new(),
            contacts: Default::default(),
            spherical: Default::default(),
            joints: Default::default(),

            verified: VerifiedColorTable::default(),
            stages: [Stage::default(); 33],
            runs: Vec::new(),
        }
    }
}
#[inline(always)]
fn contact_pass_early_out(pass: Pass, iter: u32, bounce: bool, cfg: SolverConfig) -> bool {
    (pass == Pass::Finish && iter == 0 && (!bounce || cfg.enable_restitution_propagation))
        || (pass == Pass::Propagate && !bounce)
}

#[inline(always)]
fn contact_pass_uses_pose(pass: Pass, step: u32, iter: u32) -> bool {
    (pass == Pass::Push && step != 0)
        || pass == Pass::Relax
        || (pass == Pass::Warm && step != 0)
        || (pass == Pass::Finish && iter != 0)
        || (pass == Pass::Propagate && step != 0)
}

/// Shared contact-patch execution kernel used by both the fast gang path (`run_contact`) and
/// the overflow / custom-constraint / articulation path (`Batch::run`), guaranteeing 0-bit
/// parity across all scheduling paths.
#[allow(clippy::too_many_arguments)]
#[cfg_attr(not(debug_assertions), inline(always))]
fn solve_contact_patches<S: Simd, C: ContactMass<S>, A: SideA<S, C>, const W: usize>(
    s: S,
    p: &mut Patches<W>,
    body_a: &Mass<W>,
    body_b: &Mass<W>,
    h_col: &Column<W>,
    len: usize,
    x: &mut [BodyState3d; W],
    y: &mut [BodyState3d; W],
    pass: Pass,
    step: u32,
    iter: u32,
    cfg: SolverConfig,
    active: &[bool; W],
    cold: bool,
) {
    let pose = contact_pass_uses_pose(pass, step, iter);
    let mut a = A::gather(s, body_a, x, pose);
    let mut b = ContactBody::<S, C>::gather(s, body_b, y, pose);
    let h = h_col.read(s);
    for c in ::core::iter::once(&mut p.first).chain(&mut p.extra[..p.extra_len]) {
        if cold {
            if c.any_measure && step > 0 {
                let n = c.normal.read(s);
                let z = X::splat(s, 0.);
                let one = X::splat(s, 1.);
                let (da, db, translation) = if pose {
                    (a.rotate_inv(n), b.rotate(n, true), n.dot(a.sub_p(b.p)))
                } else {
                    (n, n, z)
                };
                let mut base = c.base.read(s);
                if pose
                    && c.has_skin_radius
                    && let Some(cold_cols) = c.cold.as_deref()
                {
                    base = base
                        + cold_cols.rad_b.read(s) * (db.dot(n) - one)
                        + cold_cols.rad_a.read(s) * (da.dot(n) - one);
                }
                let gap = Gap {
                    translation,
                    da,
                    db,
                    base,
                };
                let mut speeds = [z; 4];
                for (k, pt) in c.points.iter().take(c.max_points).enumerate() {
                    let (ra, rb) = pt.arms(s);
                    let l = pt.lambda.read(s);
                    let v = n.dot(a.rel_vel(&b, ra, rb));
                    let g = gap.at(ra, rb);
                    let live = c.count.read(s).gt(X::splat(s, k as f32));
                    let mid_hit =
                        s.mask_and(live, s.mask_and(l.eq(z), s.mask_not((g + v * h).gt(z))));
                    speeds[k] = (-v).max(z).when(mid_hit, z);
                }
                c.record_point_speeds(&speeds, active);
            }
            for i in 0..len {
                if !active[i] {
                    continue;
                }
                c.tangent_u.0[i] = 0.;
                c.tangent_v.0[i] = 0.;
                if c.has_rolling
                    && let Some(cold_cols) = c.cold.as_deref_mut()
                {
                    cold_cols.roll.set(i, Vec3::ZERO);
                }
                c.spin.0[i] = 0.;
                for pt in &mut c.points {
                    pt.lambda.0[i] = 0.;
                }
            }
        }
        patch_contact(s, c, &mut a, &mut b, pass, step, iter, h, cfg, active, pose);
        // Rolling drag and the contact-plane impulse share angular DOFs.
        // Refine this coupled system locally before releasing the batch.
        if pass == Pass::Relax
            && c.has_rolling
            && let Some(cold_cols) = c.cold.as_deref()
        {
            let refine = from_fn(|i| active[i] && cold_cols.rolling.0[i] > 0. && c.count.0[i] > 1.);
            if refine.iter().any(|&v| v) {
                a.scatter(x, active);
                b.scatter(y, active);
                for _ in 0..3 {
                    patch_contact(
                        s, c, &mut a, &mut b, pass, step, iter, h, cfg, &refine, pose,
                    );
                }
                a.scatter(x, &refine);
                b.scatter(y, &refine);
                a = A::gather(s, body_a, x, pose);
                b = ContactBody::<S, C>::gather(s, body_b, y, pose);
            }
        }
    }
    a.scatter(x, active);
    b.scatter(y, active);
}

impl<const W: usize> Batch<W, Patches<W>> {
    #[allow(clippy::too_many_arguments)]
    #[cfg_attr(not(debug_assertions), inline(always))]
    fn run_contact<S: Simd, C: ContactMass<S>, A: SideA<S, C>>(
        &mut self,
        s: S,
        x: &mut [BodyState3d; W],
        y: &mut [BodyState3d; W],
        pass: Pass,
        step: u32,
        iter: u32,
        cfg: SolverConfig,
    ) {
        let enabled = |r: Rate| {
            step < r.steps && (pass == Pass::Finish || pass == Pass::Propagate || iter < r.iters)
        };
        if self.uniform && !enabled(self.rate[0]) {
            return;
        }
        if contact_pass_early_out(pass, iter, self.bounce, cfg) {
            return;
        }
        let mut active = [false; W];
        for (i, lane) in active.iter_mut().enumerate() {
            *lane = i < self.len && !self.invalid[i] && (self.uniform || enabled(self.rate[i]));
        }
        let cold = !cfg.enable_warm_starting && pass == Pass::Push && iter == 0;
        solve_contact_patches::<S, C, A, W>(
            s,
            &mut self.data,
            &self.a,
            &self.b,
            &self.h,
            self.len,
            x,
            y,
            pass,
            step,
            iter,
            cfg,
            &active,
            cold,
        );
    }
}
impl<const W: usize, D: Rows<W>> Batch<W, D> {
    #[allow(clippy::too_many_arguments)]
    #[cfg_attr(not(debug_assertions), inline(always))]
    fn run<S: Simd>(
        &mut self,
        s: S,
        x: &mut [BodyState3d; W],
        y: &mut [BodyState3d; W],
        pass: Pass,
        step: u32,
        iter: u32,
        cfg: SolverConfig,
        paths: &crate::path::PathRegistry,
    ) {
        let enabled = |r: Rate| {
            step < r.steps && (pass == Pass::Finish || pass == Pass::Propagate || iter < r.iters)
        };
        if self.uniform && !enabled(self.rate[0]) {
            return;
        }
        let mut active = [false; W];
        for (i, lane) in active.iter_mut().enumerate() {
            *lane = i < self.len && !self.invalid[i] && (self.uniform || enabled(self.rate[i]));
        }
        // Rate is lane-local, including extra sweeps and substeps. Sample
        // at final Push AND final Relax so stretch loads in Push and friction
        // loads in Relax are both captured for breakable joints.
        let final_push = |i: usize| pass == Pass::Push && iter + 1 == self.rate[i].iters;
        let final_relax = |i: usize| pass == Pass::Relax && iter + 1 == self.rate[i].iters;
        let cold = !cfg.enable_warm_starting && pass == Pass::Push && iter == 0;
        if let View::Joint(j) = self.data.view() {
            if j.kind != Kind::Joint {
                let mut a = Body::gather(s, &self.a, x, true);
                let mut b = Body::gather(s, &self.b, y, true);
                if cold {
                    for (i, &live) in active.iter().enumerate() {
                        if live {
                            j.anchors.linear.set(i, Vec3::ZERO);
                            j.joint[i].angular = Vec3::ZERO;
                            j.joint[i].rows.fill(0.);
                        }
                    }
                }
                j.solve_wide(s, &mut a, &mut b, x, y, self.h.read(s), pass, &active);
                if (pass == Pass::Push || pass == Pass::Relax) && j.anchors.peaks.any {
                    for i in 0..self.len {
                        let peak = &mut j.anchors.peaks.lanes[i];
                        if peak.enabled && active[i] && (final_push(i) || final_relax(i)) {
                            let reaction = reaction_impulses(
                                &j.joint[i],
                                j.anchors.linear.get(i),
                                x[i].delta_rot * j.a[i],
                                y[i].delta_rot * j.b[i],
                            );
                            peak.record(reaction, self.h.0[i]);
                        }
                    }
                }
                a.scatter(x, &active);
                b.scatter(y, &active);
                return;
            }
            let phase = match pass {
                Pass::Push => Phase::Push,
                Pass::Relax => Phase::Relax,
                Pass::Warm => Phase::Warm,
                _ => return,
            };
            for i in 0..self.len {
                if active[i] {
                    let mut a = self.a.rigid(i, j.a[i], x[i]);
                    let mut b = self.b.rigid(i, j.b[i], y[i]);
                    if cold {
                        j.joint[i].linear = Vec3::ZERO;
                        j.joint[i].angular = Vec3::ZERO;
                        j.joint[i].rows.fill(0.);
                    }
                    j.joint[i].solve(&mut a, &mut b, self.h.0[i], phase, paths);
                    let joint = &mut j.joint[i];
                    if final_relax(i) {
                        joint.advance_phase(&a, &b, self.h.0[i]);
                    }
                    if final_push(i) || final_relax(i) {
                        let peak = &mut j.anchors.peaks.lanes[i];
                        if peak.enabled {
                            peak.record(
                                reaction_impulses(
                                    joint,
                                    joint.linear,
                                    a.orientation(),
                                    b.orientation(),
                                ),
                                self.h.0[i],
                            );
                        }
                    }
                    x[i] = a.state;
                    y[i] = b.state;
                }
            }
            return;
        }
        if contact_pass_early_out(pass, iter, self.bounce, cfg) {
            return;
        }
        if D::KIND == Kind::Contact {
            if let View::Contact(p) = self.data.view() {
                solve_contact_patches::<S, FullMass<S>, DynSideA<S, FullMass<S>>, W>(
                    s, p, &self.a, &self.b, &self.h, self.len, x, y, pass, step, iter, cfg,
                    &active, cold,
                );
            }
            return;
        }
        let mut a = Body::gather(s, &self.a, x, true);
        let mut b = Body::gather(s, &self.b, y, true);
        if let View::Spherical(j) = self.data.view() {
            if cold {
                for (i, &enabled) in active.iter().enumerate() {
                    if enabled {
                        j.linear.set(i, Vec3::ZERO);
                    }
                }
            }
            spherical(s, j, &mut a, &mut b, pass, &active);
            if (pass == Pass::Push || pass == Pass::Relax) && j.peaks.any {
                for (i, &live) in active.iter().take(self.len).enumerate() {
                    let peak = &mut j.peaks.lanes[i];
                    if peak.enabled && live && (final_push(i) || final_relax(i)) {
                        peak.record((j.linear.get(i).to_dvec3().length(), 0.), self.h.0[i]);
                    }
                }
            }
        }
        a.scatter(x, &active);
        b.scatter(y, &active);
    }
}
fn owners(a: BodySlot, b: BodySlot) -> ([u32; 2], usize) {
    let mut ids = [0; 2];
    let mut n = 0;
    for s in [a, b] {
        if s.set_index == SET_AWAKE && s.body_type() == BodyType::Dynamic {
            ids[n] = s.local_index;
            n += 1;
        }
    }
    (ids, n)
}
impl<const W: usize, D: Rows<W>> Batch<W, D> {
    fn prepare<P: WorldPos3, const CUSTOM: bool>(
        &mut self,
        s: &State<P>,
        broad: &Broad,
        budget: &[Budget],
        prep: &Preparation<P>,
        combiners: hooks::MaterialCombiners,
        rebuild: bool,
    ) -> Res {
        let batch = self;
        let kind = D::KIND;
        if rebuild {
            batch.states = ([0; W], [0; W]);
        }
        batch.invalid.fill(false);
        batch.uniform = true;
        batch.bounce = false;
        batch.static_a = batch.len > 0;
        batch.isotropic = batch.len > 0;
        if let View::Contact(p) = batch.data.view() {
            p.first.reset(batch.len);
            p.extra_len = 0;
        }
        if rebuild && batch.len < W {
            for i in batch.len..W {
                batch.a.set_zero(i);
                batch.b.set_zero(i);
            }
        }
        for i in 0..batch.len {
            let k = batch.ids[i];
            // The exact topology comparison validated both generations and
            // dense slots this tick, before any solver workers were launched.
            let [sa, sb] = if kind == Kind::Contact {
                prep.topology.contacts[k].slots
            } else {
                prep.topology.joints[k].slots
            };
            let ba = s.sim(sa);
            let bb = s.sim(sb);
            let pa = prep.endpoint(sa, ba);
            let pb = prep.endpoint(sb, bb);
            if rebuild {
                batch.states.0[i] = pa.encoded_state;
                batch.states.1[i] = pb.encoded_state;
            }
            let (a, b) = (pa.rigid(), pb.rigid());
            batch.static_a &= pa.is_static;
            batch.isotropic &= pa.isotropic && pb.isotropic;
            batch.a.set_fast(i, &a, pa.isotropic);
            batch.b.set_fast(i, &b, pb.isotropic);
            let base = bb.com_delta(ba);
            let rate = budget[owners(sa, sb).0[0] as usize];
            batch.h.0[i] = rate.h;
            batch.rate[i] = Rate {
                steps: rate.steps,
                iters: rate.iters,
            };
            batch.uniform &= batch.rate[i] == batch.rate[0];
            if kind != Kind::Contact {
                let l = s.links[k];
                let d = l.desc;
                let mut frame = d.frame;
                frame.local_anchor_a -= ba.center;
                frame.local_anchor_b -= bb.center;
                let mut joint = Joint::new(frame, d.kind);
                joint.hertz = d.hertz;
                joint.zeta = d.zeta;
                if s.config.enable_warm_starting {
                    let warm_scale = if l.cache.last_h > 0.0 && l.cache.last_h != rate.h {
                        min_f32(rate.h / l.cache.last_h, 4.0)
                    } else {
                        1.0
                    };
                    if warm_scale == 1.0 {
                        joint.linear = l.cache.linear;
                        joint.angular = l.cache.angular;
                        joint.rows = l.cache.rows;
                    } else {
                        joint.linear = (l.cache.linear * warm_scale).flush_subnormal();
                        joint.angular = (l.cache.angular * warm_scale).flush_subnormal();
                        joint.rows = l.cache.rows;
                        if matches!(d.kind, JointKind3d::Pulley(_)) {
                            joint.rows[0] = flush_subnormal_f32(l.cache.rows[0] * warm_scale);
                        } else {
                            for r in &mut joint.rows {
                                *r = flush_subnormal_f32(*r * warm_scale);
                            }
                        }
                    }
                }
                joint.phase = l.cache.phase;
                if let JointKind3d::Pulley(p) = d.kind {
                    joint.spans = [
                        ba.com_relative_to(p.ground_anchor_a),
                        bb.com_relative_to(p.ground_anchor_b),
                    ];
                }
                joint.prepare(base, &a, &b, rate.h);
                let peak = breakage::Peak::new(&d);
                if !joint.spans.iter().all(|v| v.length_squared().is_finite())
                    || !joint.ra.length_squared().is_finite()
                    || !joint.rb.length_squared().is_finite()
                    || !(base + joint.rb - joint.ra).length_squared().is_finite()
                    || !finite_tensor(joint.mass)
                    || !finite_tensor(joint.angular_mass)
                    || !joint.soft.mass_scale.is_finite()
                    || !joint.soft.bias_rate.is_finite()
                    || !joint.soft.impulse_scale.is_finite()
                {
                    batch.invalid[i] = true;
                    joint = Joint::default();
                }
                match batch.data.view() {
                    View::Joint(j) => {
                        j.kind = Kind::joint(d.kind);
                        j.anchors.peaks.set(i, peak);
                        j.anchors.set(i, &joint);
                        j.joint[i] = joint;
                        j.a[i] = a.rotation;
                        j.b[i] = b.rotation;
                    }
                    View::Spherical(j) => {
                        j.isotropic =
                            (i == 0 || j.isotropic) && isotropic(a.inv_i) && isotropic(b.inv_i);
                        j.peaks.set(i, peak);
                        j.set(i, &joint);
                    }
                    _ => return Err(BAD),
                }
                continue;
            }
            let p = &s.contacts.pairs[k];
            let sha = s.shape(p.shapes[0])?;
            let shb = s.shape(p.shapes[1])?;
            let (da, db) = (sha.data(), shb.data());
            let (friction, restitution) = if CUSTOM {
                (0.0, 0.0)
            } else {
                hooks::combine_material_coeffs_ordered(
                    sha.id,
                    da,
                    sha.sqrt_friction,
                    shb.id,
                    db,
                    shb.sqrt_friction,
                    combiners,
                )?
            };
            let ground = sa.body_type() != BodyType::Dynamic || sb.body_type() != BodyType::Dynamic;
            let soft = prep.soft[rate.steps as usize].ok_or(BAD)?[ground as usize];
            // A mesh may promote from one to eight patches at the next tick.
            // Pre-size both the retained Patch slots and their cold-column boxes
            // so mid-run slab promotions perform zero heap allocations.
            if (da.shape.is_concave() || db.shape.is_concave())
                && let View::Contact(data) = batch.data.view()
            {
                if data.extra.len() < 7 {
                    reserve(&mut data.extra, 7)?;
                    while data.extra.len() < 7 {
                        data.extra.push(Patch::default());
                    }
                }
                for extra in &mut data.extra[..7] {
                    if extra.cold.is_none() {
                        extra.cold = Some(Box::default());
                    }
                }
            }
            for (t, w) in s.contacts.warm(p).iter().enumerate() {
                let m = broad.manifold(p.start + t);
                let shapes = (da.shape.baked(), db.shape.baked());
                let cap = matches!(
                    shapes,
                    (Shape3d::Cylinder(_) | Shape3d::TaperedCylinder(_), _)
                        | (_, Shape3d::Cylinder(_) | Shape3d::TaperedCylinder(_))
                );
                let corners = matches!(shapes, (Shape3d::Box(_), Shape3d::Box(_)))
                    || m.points[0].feature_id == FeatureId3d::new(1, 0x7f, 0xf0, false);
                let warm_scale = if w.last_h > 0.0 && w.last_h != rate.h {
                    min_f32(rate.h / w.last_h, 4.0)
                } else {
                    1.0
                };
                let (w_slide, w_roll, w_spin) = if warm_scale == 1.0 {
                    (w.slide, w.roll, w.spin)
                } else {
                    (
                        (w.slide * warm_scale).flush_subnormal(),
                        (w.roll * warm_scale).flush_subnormal(),
                        flush_subnormal_f32(w.spin * warm_scale),
                    )
                };
                let mut c = Contact {
                    normal: m.normal,
                    measure: da.enable_hit_events || db.enable_hit_events,
                    friction,
                    restitution,
                    rolling: max_f32(da.rolling_resistance, db.rolling_resistance),
                    twist: max_f32(da.twist_resistance, db.twist_resistance),
                    speed: da.tangent_speed - db.tangent_speed,
                    rad_a: rolling_skin_radius(shapes.0),
                    rad_b: rolling_skin_radius(shapes.1),
                    paired: m.point_count == 4
                        && (cap
                            || corners
                                && m.points.iter().enumerate().all(|(i, p)| {
                                    p.feature_id.0 & 0xffff00ff == 0x100f0 + i as u32
                                })),
                    count: m.point_count as usize,
                    tangent: w_slide,
                    roll: w_roll,
                    spin: w_spin,
                    ..Default::default()
                };
                if CUSTOM {
                    let edit = broad.modified(p.start + t);
                    c.friction = edit.friction;
                    c.speed = edit.tangent_velocity;
                    c.restitution = edit.restitution;
                }
                finite(c.friction.is_finite() && c.speed.is_finite())?;
                let id_a = da.local_transform.q == Quat::IDENTITY
                    && da.local_transform.p == Vec3::ZERO
                    && ba.center == Vec3::ZERO;
                let id_b = db.local_transform.q == Quat::IDENTITY
                    && db.local_transform.p == Vec3::ZERO
                    && bb.center == Vec3::ZERO;
                let local = |d: &ShapeDesc3d, x: Vec3, center: Vec3, identity: bool| {
                    if identity {
                        x
                    } else {
                        d.local_transform.p + d.local_transform.q.rotate(x) - center
                    }
                };
                for (l, v) in m.points().iter().enumerate() {
                    c.points[l].local = [
                        local(da, v.local_anchor_a, ba.center, id_a),
                        local(db, v.local_anchor_b, bb.center, id_b),
                    ];
                    c.points[l].lambda = if warm_scale == 1.0 {
                        w.lambda[l]
                    } else {
                        flush_subnormal_f32(w.lambda[l] * warm_scale)
                    };
                }
                // Static planes have zero response. Measure the finite COM
                // against the plane directly so a distant anchor cannot erase
                // the manifold's sub-millimetre gap during the solve.
                let mut base = base;
                let plane = match shapes {
                    (Shape3d::HalfSpace(_), _) => Some((0, ba, da, pb.com)),
                    (_, Shape3d::HalfSpace(_)) => Some((1, bb, db, pa.com)),
                    _ => None,
                };
                if let Some((side, body, desc, origin)) = plane
                    && let Some(Shape3d::HalfSpace(h)) =
                        planes::relative(body, desc, origin.to_dvec3())
                {
                    base = c.normal * (-h.offset);
                    for point in &mut c.points[..c.count] {
                        point.local[side] = Vec3::ZERO;
                    }
                }
                c.prepare(&a, &b, base, soft, pa.is_static, pa.iso_inv_i, pb.iso_inv_i);
                if c.measure || c.restitution > 0.0 {
                    // Capture tick-start per-point approach speed BEFORE integrate_velocity
                    // and Warm so resting contacts have incoming == 0 and graph color order
                    // cannot pollute impact speeds.
                    let va = s.state(sa);
                    let vb = s.state(sb);
                    let n = c.normal;
                    for pt in &mut c.points[..c.count] {
                        let v_a = va.lin_vel + va.ang_vel.cross(pt.ra);
                        let v_b = vb.lin_vel + vb.ang_vel.cross(pt.rb);
                        let force_step = |slot: BodySlot, arm: Vec3| {
                            if slot.set_index != SET_AWAKE || slot.body_type() != BodyType::Dynamic
                            {
                                return Vec3::ZERO;
                            }
                            let r = budget[slot.local_index as usize];
                            (mask(r.linear, r.bits) + r.angular.cross(arm)) * r.h
                        };
                        pt.force_delta = n.dot(force_step(sb, pt.rb) - force_step(sa, pt.ra));
                        pt.incoming = max_f32(0.0, -n.dot(v_b - v_a));
                    }
                }
                batch.bounce |= c.restitution > 0.;
                if let View::Contact(p) = batch.data.view() {
                    if t == 0 {
                        p.first.pack(i, &c);
                    } else {
                        while p.extra_len < t {
                            if p.extra.len() <= p.extra_len {
                                p.extra.push(Patch::default());
                            }
                            // Extra manifolds may be absent even in live lanes.
                            p.extra[p.extra_len].reset(0);
                            p.extra_len += 1;
                        }
                        p.extra[t - 1].pack(i, &c);
                    }
                }
            }
        }
        Ok(())
    }
}
impl<const W: usize> Pack<W> {
    #[allow(clippy::too_many_arguments)]
    fn build<P: WorldPos3>(
        &mut self,
        s: &State<P>,
        graph: &ConstraintGraph,
        broad: &Broad,
        budget: &[Budget],
        scheduler: &dyn TaskScheduler,
        prep: &Preparation<P>,
        combiners: hooks::MaterialCombiners,
    ) -> Res {
        let rebuild = !self.planned;
        if rebuild {
            let mut total_indices = 0usize;
            self.runs.clear();
            self.contacts.len = 0;
            self.contacts.active = 0;
            self.spherical.len = 0;
            self.spherical.active = 0;
            self.joints.len = 0;
            self.joints.active = 0;
            for (idx, (stage, bucket)) in graph.ordered_color_stages().enumerate() {
                let overflow = matches!(
                    stage,
                    ColorStage::DynamicOverflow | ColorStage::StaticOverflow
                );
                let start = total_indices;
                let mut fresh = true;
                let joint_rows = Kind::partition(&bucket.joints, &prep.topology, overflow);
                for (kind, k) in bucket
                    .contacts
                    .iter()
                    .chain(bucket.mesh_contacts.iter().map(|p| &p.0))
                    .map(|&i| (Kind::Contact, i as usize))
                    .chain(joint_rows)
                {
                    let next = fresh || self.runs.last().is_none_or(|r| r.kind != kind);
                    let new = next
                        || overflow
                        || self.runs.last().is_some_and(|r| r.count.is_multiple_of(W));
                    let end = match kind {
                        Kind::Contact => self.contacts.push(k, new),
                        Kind::Spherical => self.spherical.push(k, new),
                        _ => self.joints.push(k, new),
                    };
                    if next {
                        self.runs.push(Run {
                            kind,
                            first: end - 1,
                            end,
                            count: 0,
                            stage: idx,
                            offset: total_indices - start,
                            all_static_a: false,
                            all_isotropic: false,
                        });
                    }
                    let run = self.runs.last_mut().ok_or(BAD)?;
                    run.count += 1;
                    run.end = end;
                    fresh = false;
                    if new {
                        total_indices += 1;
                    }
                }
                self.stages[idx] = Stage {
                    start,
                    end: total_indices,
                    overflow,
                };
            }
            self.reverse.clear();
            self.reverse.resize(
                s.contacts.pairs.len(),
                Writeback {
                    batch: usize::MAX,
                    lane: 0,
                    valid: None,
                },
            );
            for (batch, b) in self.contacts.items[..self.contacts.len].iter().enumerate() {
                for (lane, &k) in b.ids[..b.len].iter().enumerate() {
                    debug_assert_eq!(self.reverse[k].batch, usize::MAX);
                    self.reverse[k] = Writeback {
                        batch,
                        lane,
                        valid: None,
                    };
                }
            }
            self.verified.rebuild(|indices| {
                indices.clear();
                indices.resize(total_indices, ([0; W], [0; W]));
                Ok(())
            })?;
        }
        macro_rules! fill {
            ($storage:ident) => {{
                let batches = &mut self.$storage.items[..self.$storage.len];
                let prepare = if !broad.modified_contacts {
                    Batch::<W, _>::prepare::<P, false>
                } else {
                    Batch::<W, _>::prepare::<P, true>
                };
                let chunk = if self.$storage.active <= 64
                    || self.$storage.active < s.config.min_parallel_color_constraints
                {
                    batches.len().max(1)
                } else {
                    64 / W
                };
                for_each_dense_chunk(
                    batches,
                    chunk,
                    TaskKind::SolverGang,
                    scheduler,
                    |_, batches| {
                        for batch in batches {
                            batch.error =
                                prepare(batch, s, broad, budget, prep, combiners, rebuild).err();
                        }
                    },
                )?;
                if let Some(err) = batches.iter().find_map(|b| b.error) {
                    return Err(err);
                }
            }};
        }
        fill!(contacts);
        fill!(spherical);
        fill!(joints);
        self.any_bounce = self.contacts.items[..self.contacts.len]
            .iter()
            .any(|b| b.bounce);
        for r in &mut self.runs {
            if r.kind == Kind::Contact {
                let slice = &self.contacts.items[r.first..r.end];
                r.all_static_a = !slice.is_empty() && slice.iter().all(|b| b.static_a);
                r.all_isotropic = !slice.is_empty() && slice.iter().all(|b| b.isotropic);
            }
        }
        if rebuild {
            let contacts = &self.contacts.items[..self.contacts.len];
            let spherical = &self.spherical.items[..self.spherical.len];
            let joints = &self.joints.items[..self.joints.len];
            let stages = &self.stages;
            let runs = &self.runs;
            self.verified.rebuild(|indices| {
                for r in runs {
                    let start = stages[r.stage].start + r.offset;
                    match r.kind.storage() {
                        Kind::Contact => {
                            for (dst, batch) in
                                indices[start..].iter_mut().zip(&contacts[r.first..r.end])
                            {
                                *dst = batch.states;
                            }
                        }
                        Kind::Spherical => {
                            for (dst, batch) in
                                indices[start..].iter_mut().zip(&spherical[r.first..r.end])
                            {
                                *dst = batch.states;
                            }
                        }
                        _ => {
                            for (dst, batch) in
                                indices[start..].iter_mut().zip(&joints[r.first..r.end])
                            {
                                *dst = batch.states;
                            }
                        }
                    }
                }
                Ok(())
            })?;
        }
        self.planned = true;
        Ok(())
    }
    fn store<P: WorldPos3>(
        &mut self,
        s: &mut State<P>,
        events: &mut StepEvents,
        scheduler: &dyn TaskScheduler,
    ) -> Res {
        // Each active inline pair has one lane. Ordered side effects still
        // follow color/batch/lane order, including mixed inline/slab batches.
        let parallel = scheduler.worker_count() > 1
            && self.contacts.active >= s.config.min_parallel_color_constraints.max(65);
        let mut need_serial_contacts = !parallel;
        if parallel {
            let batches = &self.contacts.items[..self.contacts.len];
            let cfg = s.config;
            let need_serial = ::core::sync::atomic::AtomicBool::new(false);
            for_each_dense_pair(
                &mut s.contacts.pairs,
                &mut self.reverse,
                64,
                TaskKind::SolverGang,
                scheduler,
                |_, pairs, map| {
                    let mut local_serial = false;
                    for (p, slot) in pairs.iter_mut().zip(map) {
                        if slot.batch != usize::MAX {
                            if let Some(w) = p.inline_warm_mut() {
                                let batch = &batches[slot.batch];
                                let first = &batch.data.first;
                                let ok = first.write_warm(slot.lane, batch.h.0[slot.lane], w);
                                slot.valid = Some(ok);
                                let peak = first.peak.0[slot.lane];
                                let speed = if first.any_measure {
                                    first
                                        .cold
                                        .as_deref()
                                        .map_or(0., |c| c.approach.0[slot.lane])
                                } else {
                                    0.
                                };
                                if !ok
                                    || !peak.is_finite()
                                    || !speed.is_finite()
                                    || (peak > 0.0 && meets_hit_event_threshold(cfg, speed))
                                {
                                    local_serial = true;
                                }
                            } else {
                                slot.valid = None;
                                local_serial = true;
                            }
                        }
                    }
                    if local_serial {
                        need_serial.store(true, ::core::sync::atomic::Ordering::Relaxed);
                    }
                },
            )?;
            need_serial_contacts = need_serial.load(::core::sync::atomic::Ordering::Relaxed);
        }
        if need_serial_contacts {
            self.contacts
                .store(s, events, if parallel { &self.reverse } else { &[] })?;
        }
        self.spherical.store(s, events, &[])?;
        self.joints.store(s, events, &[])
    }
}
impl<const W: usize, D: Rows<W>> Storage<W, D> {
    fn store<P: WorldPos3>(
        &mut self,
        s: &mut State<P>,
        events: &mut StepEvents,
        written: &[Writeback],
    ) -> Res {
        for b in &mut self.items[..self.len] {
            for i in 0..b.len {
                let k = b.ids[i];
                if let View::Contact(data) = b.data.view() {
                    let mut peak = 0.;
                    let mut speed = 0.;
                    let mut valid = true;
                    if let Some(ok) = written.get(k).and_then(|slot| slot.valid) {
                        valid = ok;
                        peak = max_f32(peak, data.first.peak.0[i]);
                        if data.first.any_measure
                            && let Some(cold) = data.first.cold.as_deref()
                        {
                            speed = max_f32(speed, cold.approach.0[i]);
                        }
                    } else {
                        let lane_h = b.h.0[i];
                        for (w, c) in s.contacts.warm_mut(k).iter_mut().zip(
                            ::core::iter::once(&data.first).chain(&data.extra[..data.extra_len]),
                        ) {
                            valid &= c.write_warm(i, lane_h, w);
                            peak = max_f32(peak, c.peak.0[i]);
                            if c.any_measure
                                && let Some(cold) = c.cold.as_deref()
                            {
                                speed = max_f32(speed, cold.approach.0[i]);
                            }
                        }
                    }
                    if !valid || !peak.is_finite() || !speed.is_finite() {
                        for w in s.contacts.warm_mut(k) {
                            w.lambda = [0.; 4];
                            w.slide = Vec3::ZERO;
                            w.roll = Vec3::ZERO;
                            w.spin = 0.;
                        }
                        quarantine_pair(s, s.contacts.pairs[k].bodies)?;
                        continue;
                    }
                    if peak > 0.0
                        && meets_hit_event_threshold(s.config, speed)
                        && (s
                            .shape(s.contacts.pairs[k].shapes[0])?
                            .data()
                            .enable_hit_events
                            || s.shape(s.contacts.pairs[k].shapes[1])?
                                .data()
                                .enable_hit_events)
                    {
                        if !s.contacts.pairs[k].touching {
                            s.contacts.pairs[k].touching = true;
                            s.contacts.pairs[k].event(events, ContactEventKind::Begin);
                        }
                        s.contacts.pairs[k].event(
                            events,
                            ContactEventKind::Hit {
                                normal_impulse: peak,
                                approach_speed: speed,
                            },
                        );
                    }
                } else {
                    let lane_h = b.h.0[i];
                    let (cache, peak) = match b.data.view() {
                        View::Spherical(j) => (
                            Cache {
                                linear: j.linear.get(i),
                                last_h: lane_h,
                                ..Default::default()
                            },
                            j.peaks.lanes[i],
                        ),
                        View::Joint(joints) => {
                            let j = joints.joint[i];
                            (
                                Cache {
                                    linear: if joints.kind == Kind::Joint {
                                        j.linear
                                    } else {
                                        joints.anchors.linear.get(i)
                                    },
                                    angular: j.angular,
                                    rows: j.rows,
                                    phase: j.phase,
                                    last_h: lane_h,
                                },
                                joints.anchors.peaks.lanes[i],
                            )
                        }
                        _ => return Err(BAD),
                    };
                    let d = s.links[k].desc;
                    if b.invalid[i]
                        || !peak.is_finite()
                        || !cache.phase.is_finite()
                        || !cache.linear.is_finite()
                        || !cache.angular.is_finite()
                        || !cache.rows.iter().all(|v| v.is_finite())
                    {
                        s.links[k].cache = Default::default();
                        quarantine_pair(s, [d.body_a, d.body_b])?;
                    } else {
                        s.links[k].cache = cache;
                        peak.collect(&s.links[k], events);
                    }
                }
            }
        }
        Ok(())
    }
}
// A worker callback is a fresh codegen boundary. Re-enter the selected
// target-feature context here so the whole arithmetic kernel can inline.
struct ContactKernel<'a, const W: usize, const PASS: u8, const STATIC_A: bool, const ISO: bool> {
    view: DisjointColorSlice<'a, BodyState3d, Batch<W, Patches<W>>, W>,
    step: u32,
    iter: u32,
    cfg: SolverConfig,
}
impl<const W: usize, const PASS: u8, const STATIC_A: bool, const ISO: bool> SimdDispatch
    for ContactKernel<'_, W, PASS, STATIC_A, ISO>
{
    type Output = ();
    #[inline(always)]
    fn call<S: Simd>(mut self, simd: S) {
        if W != S::LANES {
            return;
        }
        let pass = if PASS == Pass::Warm as u8 {
            Pass::Warm
        } else if PASS == Pass::Push as u8 {
            Pass::Push
        } else if PASS == Pass::Relax as u8 {
            Pass::Relax
        } else if PASS == Pass::Propagate as u8 {
            Pass::Propagate
        } else {
            Pass::Finish
        };
        if STATIC_A {
            let mut dummy = [BodyState3d::default(); W];
            if ISO {
                self.view.for_each_batch_b_only(
                    #[inline(always)]
                    |batch, y| {
                        batch.run_contact::<S, IsoMass<S>, StaticSideA>(
                            simd, &mut dummy, y, pass, self.step, self.iter, self.cfg,
                        )
                    },
                );
            } else {
                self.view.for_each_batch_b_only(
                    #[inline(always)]
                    |batch, y| {
                        batch.run_contact::<S, FullMass<S>, StaticSideA>(
                            simd, &mut dummy, y, pass, self.step, self.iter, self.cfg,
                        )
                    },
                );
            }
        } else if ISO {
            self.view.for_each_batch(
                #[inline(always)]
                |batch, x, y| {
                    batch.run_contact::<S, IsoMass<S>, DynSideA<S, IsoMass<S>>>(
                        simd, x, y, pass, self.step, self.iter, self.cfg,
                    )
                },
            );
        } else {
            self.view.for_each_batch(
                #[inline(always)]
                |batch, x, y| {
                    batch.run_contact::<S, FullMass<S>, DynSideA<S, FullMass<S>>>(
                        simd, x, y, pass, self.step, self.iter, self.cfg,
                    )
                },
            );
        }
    }
}
struct Kernel<'a, const W: usize, D, const PASS: u8> {
    view: DisjointColorSlice<'a, BodyState3d, Batch<W, D>, W>,
    step: u32,
    iter: u32,
    cfg: SolverConfig,
    paths: &'a crate::path::PathRegistry,
}
impl<const W: usize, D: Rows<W>, const PASS: u8> SimdDispatch for Kernel<'_, W, D, PASS> {
    type Output = ();
    #[inline(always)]
    fn call<S: Simd>(mut self, simd: S) {
        if W == S::LANES {
            let pass = if PASS == Pass::Warm as u8 {
                Pass::Warm
            } else if PASS == Pass::Push as u8 {
                Pass::Push
            } else if PASS == Pass::Relax as u8 {
                Pass::Relax
            } else if PASS == Pass::Propagate as u8 {
                Pass::Propagate
            } else {
                Pass::Finish
            };
            self.view.for_each_batch(
                #[inline(always)]
                |batch, x, y| {
                    batch.run(simd, x, y, pass, self.step, self.iter, self.cfg, self.paths)
                },
            );
        }
    }
}

struct Task<'a, const W: usize> {
    level: SimdLevel,
    states: &'a mut [BodyState3d],
    read: &'a [BodyState3d],
    indices: &'a [([u32; W], [u32; W])],
    proof: Option<VerifiedColorPairs<'a, W>>,
    pass: Pass,
    step: u32,
    iter: u32,
    cfg: SolverConfig,
    paths: &'a crate::path::PathRegistry,
    scheduler: &'a dyn TaskScheduler,
    count: usize,
}
impl<const W: usize> Task<'_, W> {
    fn execute<D: Rows<W>>(self, batches: &mut [Batch<W, D>]) -> Res {
        let Some(v) = self.proof.as_ref() else {
            return dispatch_simd(
                self.level,
                Overflow {
                    task: self,
                    batches,
                },
            );
        };
        let Self {
            level,
            states,
            read,
            pass,
            step,
            iter,
            cfg,
            paths,
            scheduler,
            count,
            ..
        } = self;
        baryx_core::disjoint::run_verified_color_stage_with_grain(
            states,
            read,
            v,
            batches,
            count,
            scheduler,
            cfg.min_parallel_color_constraints,
            if D::KIND == Kind::Spherical { 128 } else { 32 },
            |view| {
                // One target-feature function per pass, with no vector ABI
                // between the loop and its gather, solve and scatter.
                macro_rules! apply {
                    ($phase:ident) => {
                        dispatch_simd(
                            level,
                            Kernel::<W, D, { Pass::$phase as u8 }> {
                                view,
                                step,
                                iter,
                                cfg,
                                paths,
                            },
                        )
                    };
                }
                match pass {
                    Pass::Warm => apply!(Warm),
                    Pass::Push => apply!(Push),
                    Pass::Relax => apply!(Relax),
                    Pass::Finish => apply!(Finish),
                    Pass::Propagate => apply!(Propagate),
                }
            },
        )
    }
}

// Overflow has serial dependencies, but its arithmetic still needs the same
// target-feature boundary. Commit lane zero before gathering the next row.
struct Overflow<'a, 'b, const W: usize, D> {
    task: Task<'a, W>,
    batches: &'b mut [Batch<W, D>],
}
impl<const W: usize, D: Rows<W>> SimdDispatch for Overflow<'_, '_, W, D> {
    type Output = Res;
    #[inline(always)]
    fn call<S: Simd>(self, simd: S) -> Res {
        if S::LANES != W {
            return Err(BAD);
        }
        let Task {
            states,
            read,
            indices,
            pass,
            step,
            iter,
            cfg,
            paths,
            ..
        } = self.task;
        for (batch, (x, y)) in self.batches.iter_mut().zip(indices) {
            debug_assert_eq!(batch.len, 1);
            let get = |id| {
                if is_dynamic_state(id) {
                    states[decode_state_index(id)]
                } else {
                    read[decode_state_index(id)]
                }
            };
            let mut a = x.map(get);
            let mut b = y.map(get);
            batch.run(simd, &mut a, &mut b, pass, step, iter, cfg, paths);
            for (id, st) in [(x[0], a[0]), (y[0], b[0])] {
                if is_dynamic_state(id) {
                    states[decode_state_index(id)] = st;
                }
            }
        }
        Ok(())
    }
}
struct Context<'a, P> {
    #[cfg(feature = "articulation")]
    policy: trees::Policy<'a>,
    #[cfg(feature = "articulation")]
    awake_bvh: &'a DynamicBvh4_3d,
    #[cfg(feature = "articulation")]
    inactive_bvh: &'a DynamicBvh4_3d,
    tracks: &'a mut Tracks,
    prepared: &'a mut Preparation<P>,
    profile: &'a mut StepProfile3d,
    s: &'a mut State<P>,
    islands: &'a PersistentIslandGraph,
    graph: &'a ConstraintGraph,
    proof: &'a mut DisjointVerifier,
    budget: &'a mut [Budget],
    read: &'a mut Vec<BodyState3d>,
    broad: &'a Broad,
    combiners: hooks::MaterialCombiners,
    events: &'a mut StepEvents,
    log: &'a mut DeterminismLog,
    scheduler: &'a dyn TaskScheduler,
}
impl<P: WorldPos3> Context<'_, P> {
    fn run<const W: usize>(self, level: SimdLevel, pack: &mut Pack<W>) -> Res {
        // Select once before entering substep and iteration loops. The rigid-only
        // specialization contains no custom constraint calls or runtime checks.
        #[cfg(feature = "articulation")]
        if self.s.trees.any_awake() {
            return self.run_stages::<W, true, true>(level, pack);
        }
        if self.s.custom.is_empty() {
            self.run_stages::<W, false, false>(level, pack)
        } else {
            self.run_stages::<W, true, false>(level, pack)
        }
    }
    fn run_stages<const W: usize, const CUSTOM: bool, const TREES: bool>(
        self,
        level: SimdLevel,
        pack: &mut Pack<W>,
    ) -> Res {
        let s = self.s;
        let cfg = s.config;
        if !CUSTOM && !TREES && self.tracks.offsets.is_empty() && !self.prepared.has_rotating {
            let plan = &mut pack.islands;
            let cached = plan.built;
            if !cached {
                plan.build(s, &self.prepared.topology, self.graph, self.islands);
            }
            if plan.count != 0 {
                self.profile.reused_solver_plan = cached;
                self.profile.mark(4);
                let groups = &mut plan.groups[..plan.count];
                for_each_dense_chunk(
                    groups,
                    1,
                    TaskKind::SolverGang,
                    self.scheduler,
                    |_, chunk| {
                        for group in chunk {
                            group.error = group
                                .solve(s, self.broad, self.prepared, self.budget, level)
                                .err();
                        }
                    },
                )?;
                if let Some(err) = groups.iter().find_map(|g| g.error) {
                    return Err(err);
                }
                self.profile.mark(5);
                let states = &mut s.sets.awake_set.states;
                self.read.resize(states.len() + 1, Default::default());
                if cfg.enable_determinism_log {
                    for g in groups.iter() {
                        for (&index, v) in g.global.iter().zip(&g.warm) {
                            states[index] = *v;
                        }
                    }
                    log_state(
                        #[cfg(feature = "articulation")]
                        None::<&trees::Trees<P>>,
                        self.log,
                        s.tick + 1,
                        DeterminismStage::PostWarmStart,
                        states,
                    )?;
                }
                for g in groups.iter() {
                    for (i, &index) in g.global.iter().enumerate() {
                        states[index] = g.states[i];
                        if cfg.enable_sleeping {
                            self.read[index + 1].lin_vel = g.free[i];
                        }
                    }
                }
                for g in groups {
                    g.spherical.store(s, self.events, &[])?;
                    g.joints.store(s, self.events, &[])?;
                }
                let states = &mut s.sets.awake_set.states;
                sanitize(states);
                if cfg.enable_determinism_log {
                    log_state(
                        #[cfg(feature = "articulation")]
                        Some(&s.trees),
                        self.log,
                        s.tick + 1,
                        DeterminismStage::PostIntegration,
                        states,
                    )?;
                }
                self.profile.mark(6);
                return Ok(());
            }
        }
        self.profile.reused_solver_plan = pack.planned;
        pack.build(
            s,
            self.graph,
            self.broad,
            self.budget,
            self.scheduler,
            self.prepared,
            self.combiners,
        )?;
        let awake = &mut s.sets.awake_set;
        let read = self.read;
        read.resize(awake.states.len() + 1, Default::default());
        if !pack.verified.is_valid_for(awake.states.len(), read.len()) {
            let stage_ranges = pack.stages.map(|t| (t.start, t.end, !t.overflow));
            pack.verified.verify_stages(
                awake.states.len(),
                read.len(),
                &stage_ranges,
                self.proof,
            )?;
        }
        let all_indices = pack.verified.indices();
        let verified: [Option<VerifiedColorPairs<'_, W>>; 33] =
            from_fn(|stage| pack.verified.stage_proof(stage));
        let steps = self.budget.iter().map(|r| r.steps).max().unwrap_or(0);
        let iters = self.budget.iter().map(|r| r.iters).max().unwrap_or(1);
        #[cfg(feature = "articulation")]
        let (steps, iters) = if TREES {
            (
                steps.max(s.trees.steps),
                iters.max(1 + cfg.extra_solver_iterations),
            )
        } else {
            (steps, iters)
        };
        self.profile.mark(4);
        let epoch = s.tick + 1;
        if !CUSTOM && !TREES {
            let paths = s.paths.as_ref();
            let awake = &mut s.sets.awake_set;
            let sims = &awake.sims;
            let runs = &pack.runs;
            let stages = &pack.stages;
            let any_bounce = pack.any_bounce;
            let has_anisotropic = self.prepared.has_rotating;
            let c_chunk = pack.contacts.mass_chunk(cfg.min_parallel_color_constraints);
            let s_chunk = pack
                .spherical
                .mass_chunk(cfg.min_parallel_color_constraints);
            let j_chunk = pack.joints.mass_chunk(cfg.min_parallel_color_constraints);
            let has_tracks = !self.tracks.offsets.is_empty();
            let last_rot_epoch = ::core::sync::atomic::AtomicU32::new(0);
            let mut extra = (&mut *self.log, &mut *self.tracks);

            run_solver_gang(
                GangSlices {
                    states: &mut awake.states,
                    read,
                    budgets: self.budget,
                    s0: &mut pack.contacts.items[..pack.contacts.len],
                    s1: &mut pack.spherical.items[..pack.spherical.len],
                    s2: &mut pack.joints.items[..pack.joints.len],
                    extra: &mut extra,
                },
                self.scheduler,
                |gang| {
                    macro_rules! dispatch_pass {
                        ($pass:ident, $step:expr, $iter:expr) => {{
                            for r in runs {
                                if (Pass::$pass == Pass::Finish || Pass::$pass == Pass::Propagate)
                                    && r.kind != Kind::Contact
                                {
                                    continue;
                                }
                                let t = stages[r.stage];
                                let start = t.start + r.offset;
                                let len = r.end - r.first;
                                let proof = verified[r.stage]
                                    .as_ref()
                                    .map(|v| v.subview(r.offset..r.offset + len))
                                    .transpose()?;
                                if let Some(proof) = proof {
                                    let grain = if r.kind == Kind::Spherical { 128 } else { 32 };
                                    match r.kind {
                                        Kind::Contact => {
                                            if Pass::$pass == Pass::Finish
                                                || Pass::$pass == Pass::Propagate
                                            {
                                                gang.for_each_color_s0(
                                                    r.first..r.end,
                                                    &proof,
                                                    r.count,
                                                    cfg.min_parallel_color_constraints,
                                                    grain,
                                                    |view| {
                                                        dispatch_simd(
                                                            level,
                                                            ContactKernel::<
                                                                W,
                                                                { Pass::$pass as u8 },
                                                                false,
                                                                false,
                                                            > {
                                                                view,
                                                                step: $step,
                                                                iter: $iter,
                                                                cfg,
                                                            },
                                                        )
                                                    },
                                                )?
                                            } else {
                                                match (r.all_static_a, r.all_isotropic) {
                                                    (true, true) => gang.for_each_color_s0(
                                                        r.first..r.end,
                                                        &proof,
                                                        r.count,
                                                        cfg.min_parallel_color_constraints,
                                                        grain,
                                                        |view| {
                                                            dispatch_simd(
                                                                level,
                                                                ContactKernel::<
                                                                    W,
                                                                    { Pass::$pass as u8 },
                                                                    true,
                                                                    true,
                                                                > {
                                                                    view,
                                                                    step: $step,
                                                                    iter: $iter,
                                                                    cfg,
                                                                },
                                                            )
                                                        },
                                                    )?,
                                                    (true, false) => gang.for_each_color_s0(
                                                        r.first..r.end,
                                                        &proof,
                                                        r.count,
                                                        cfg.min_parallel_color_constraints,
                                                        grain,
                                                        |view| {
                                                            dispatch_simd(
                                                                level,
                                                                ContactKernel::<
                                                                    W,
                                                                    { Pass::$pass as u8 },
                                                                    true,
                                                                    false,
                                                                > {
                                                                    view,
                                                                    step: $step,
                                                                    iter: $iter,
                                                                    cfg,
                                                                },
                                                            )
                                                        },
                                                    )?,
                                                    (false, true) => gang.for_each_color_s0(
                                                        r.first..r.end,
                                                        &proof,
                                                        r.count,
                                                        cfg.min_parallel_color_constraints,
                                                        grain,
                                                        |view| {
                                                            dispatch_simd(
                                                                level,
                                                                ContactKernel::<
                                                                    W,
                                                                    { Pass::$pass as u8 },
                                                                    false,
                                                                    true,
                                                                > {
                                                                    view,
                                                                    step: $step,
                                                                    iter: $iter,
                                                                    cfg,
                                                                },
                                                            )
                                                        },
                                                    )?,
                                                    (false, false) => gang.for_each_color_s0(
                                                        r.first..r.end,
                                                        &proof,
                                                        r.count,
                                                        cfg.min_parallel_color_constraints,
                                                        grain,
                                                        |view| {
                                                            dispatch_simd(
                                                                level,
                                                                ContactKernel::<
                                                                    W,
                                                                    { Pass::$pass as u8 },
                                                                    false,
                                                                    false,
                                                                > {
                                                                    view,
                                                                    step: $step,
                                                                    iter: $iter,
                                                                    cfg,
                                                                },
                                                            )
                                                        },
                                                    )?,
                                                }
                                            }
                                        }
                                        Kind::Spherical => gang.for_each_color_s1(
                                            r.first..r.end,
                                            &proof,
                                            r.count,
                                            cfg.min_parallel_color_constraints,
                                            grain,
                                            |view| {
                                                dispatch_simd(
                                                    level,
                                                    Kernel::<W, Anchors<W>, { Pass::$pass as u8 }> {
                                                        view,
                                                        step: $step,
                                                        iter: $iter,
                                                        cfg,
                                                        paths,
                                                    },
                                                )
                                            },
                                        )?,
                                        _ => gang.for_each_color_s2(
                                            r.first..r.end,
                                            &proof,
                                            r.count,
                                            cfg.min_parallel_color_constraints,
                                            grain,
                                            |view| {
                                                dispatch_simd(
                                                    level,
                                                    Kernel::<W, Joints<W>, { Pass::$pass as u8 }> {
                                                        view,
                                                        step: $step,
                                                        iter: $iter,
                                                        cfg,
                                                        paths,
                                                    },
                                                )
                                            },
                                        )?,
                                    }
                                } else {
                                    let indices = &all_indices[start..start + len];
                                    gang.serial(|states, read, _, s0, s1, s2, _| {
                                        let task = Task {
                                            level,
                                            states,
                                            read,
                                            indices,
                                            proof: None,
                                            pass: Pass::$pass,
                                            step: $step,
                                            iter: $iter,
                                            cfg,
                                            paths,
                                            scheduler: &InlineScheduler,
                                            count: r.count,
                                        };
                                        match r.kind {
                                            Kind::Contact => task.execute(&mut s0[r.first..r.end]),
                                            Kind::Spherical => {
                                                task.execute(&mut s1[r.first..r.end])
                                            }
                                            _ => task.execute(&mut s2[r.first..r.end]),
                                        }
                                    })?;
                                }
                            }
                        }};
                    }

                    for step in 0..steps {
                        gang.for_each_dense_tri(128, |base, states, budgets, mirror| {
                            for (i, ((v, r), out)) in
                                states.iter_mut().zip(budgets).zip(mirror).enumerate()
                            {
                                if step >= r.steps {
                                    continue;
                                }
                                if r.kinematic {
                                    *out = *v;
                                } else {
                                    r.integrate_velocity(&sims[base + i], v);
                                    if cfg.enable_sleeping && step + 1 == r.steps {
                                        out.lin_vel = v.lin_vel;
                                    }
                                }
                            }
                        })?;
                        if cfg.enable_restitution_propagation
                            && any_bounce
                            && cfg.restitution_iterations > 0
                        {
                            for i in 0..cfg.restitution_iterations {
                                dispatch_pass!(Propagate, step, i);
                            }
                        }
                        if cfg.enable_warm_starting {
                            dispatch_pass!(Warm, step, 0);
                        }
                        if step == 0 {
                            gang.serial(|states, _, _, _, _, _, (log, _)| {
                                sanitize(states);
                                if cfg.enable_determinism_log {
                                    log_state(
                                        #[cfg(feature = "articulation")]
                                        None::<&trees::Trees<P>>,
                                        log,
                                        epoch,
                                        DeterminismStage::PostWarmStart,
                                        states,
                                    )?;
                                }
                                Ok(())
                            })?;
                        }
                        for i in 0..iters {
                            dispatch_pass!(Push, step, i);
                        }
                        let rot_epoch = step + 1;
                        gang.for_each_dense_tri(128, |base, states, budgets, mirror| {
                            let mut local_rotated = false;
                            for (i, ((v, r), out)) in
                                states.iter_mut().zip(budgets).zip(mirror).enumerate()
                            {
                                if step >= r.steps {
                                    continue;
                                }
                                let moved_rot = r.integrate_position(v);
                                if r.kinematic {
                                    *out = *v;
                                } else if has_anisotropic && moved_rot && r.rotating {
                                    let b = &sims[base + i];
                                    let q = v.delta_rot * b.rotation;
                                    let inv_i = if r.bits & 56 == 0 {
                                        SymMat3::rotate_sym(Mat3::from_quat(q), r.local_inv_i)
                                    } else {
                                        b.world_inv_i(r.bits, q)
                                    };
                                    if inv_i != r.inv_i {
                                        r.inv_i = inv_i;
                                        r.angular = inv_i.mul_vec3(b.torque);
                                        r.rot_epoch = rot_epoch;
                                        local_rotated = true;
                                    }
                                }
                            }
                            if local_rotated {
                                last_rot_epoch
                                    .store(rot_epoch, ::core::sync::atomic::Ordering::Relaxed);
                            }
                        })?;
                        if has_anisotropic
                            && last_rot_epoch.load(::core::sync::atomic::Ordering::Relaxed)
                                == rot_epoch
                        {
                            gang.for_each_dense_s0(c_chunk, |budgets, batches| {
                                refresh_batches(budgets, batches, rot_epoch);
                            })?;
                            gang.for_each_dense_s1(s_chunk, |budgets, batches| {
                                refresh_batches(budgets, batches, rot_epoch);
                            })?;
                            gang.for_each_dense_s2(j_chunk, |budgets, batches| {
                                refresh_batches(budgets, batches, rot_epoch);
                            })?;
                        }
                        if has_tracks {
                            gang.serial(|states, _, budgets, _, _, _, (_, tracks)| {
                                for (i, &offset) in tracks.offsets.iter().enumerate() {
                                    if step < budgets[i].steps {
                                        let v = states[i];
                                        let parts = tracks.parts[i];
                                        let end = offset + (step as usize + 1) * parts;
                                        if parts > 1 {
                                            let (p, q) = if step == 0 {
                                                (Vec3::ZERO, Quat::IDENTITY)
                                            } else {
                                                tracks.samples[end - parts - 1]
                                            };
                                            let angle = v.ang_vel.length() * budgets[i].h;
                                            let axis = v.ang_vel.normalize_or_zero();
                                            for j in 1..parts {
                                                let u = j as f32 / parts as f32;
                                                let rot = (Quat::from_axis_angle(axis, angle * u)
                                                    * q)
                                                    .normalize();
                                                tracks.samples[end - parts + j - 1] =
                                                    (p + (v.delta_pos - p) * u, rot);
                                            }
                                        }
                                        tracks.samples[end - 1] = (v.delta_pos, v.delta_rot);
                                    }
                                }
                                Ok(())
                            })?;
                        }
                        for i in 0..iters {
                            dispatch_pass!(Relax, step, i);
                        }
                        if any_bounce && !cfg.enable_restitution_propagation {
                            dispatch_pass!(Finish, step, 0);
                        }
                        // Fixed final projection: an unrelated island cannot change the iteration count.
                        dispatch_pass!(Finish, step, 1);
                    }
                    Ok(())
                },
            )?;
            self.profile.mark(5);
            pack.store(s, self.events, self.scheduler)?;
            let awake = &mut s.sets.awake_set;
            sanitize(&mut awake.states);
            if cfg.enable_determinism_log {
                if steps == 0 {
                    log_state(
                        #[cfg(feature = "articulation")]
                        None::<&trees::Trees<P>>,
                        self.log,
                        epoch,
                        DeterminismStage::PostWarmStart,
                        &[],
                    )?;
                }
                log_state(
                    #[cfg(feature = "articulation")]
                    Some(&s.trees),
                    self.log,
                    epoch,
                    DeterminismStage::PostIntegration,
                    &awake.states,
                )?;
            }
            self.profile.mark(6);
            return Ok(());
        }
        for step in 0..steps {
            #[cfg(feature = "articulation")]
            if TREES {
                if step != 0 {
                    s.refresh_link_passage()?;
                    s.tree_rows_with_bvh(
                        self.awake_bvh,
                        self.inactive_bvh,
                        self.policy,
                        false,
                        false,
                    )?;
                }
                s.prepare_trees(step, self.graph)?;
            }
            let paths = s.paths.as_ref();
            let awake = &mut s.sets.awake_set;
            let custom_blocks = &mut s.custom;
            #[cfg(feature = "articulation")]
            let trees = &mut s.trees;
            let tick = s.tick;
            let mut run = |contacts: &mut Storage<W, Patches<W>>,
                           spherical: &mut Storage<W, Anchors<W>>,
                           joints: &mut Storage<W, Joints<W>>,
                           states: &mut [BodyState3d],
                           read: &[BodyState3d],
                           #[cfg(feature = "articulation")] trees: &mut trees::Trees<P>,
                           pass: Pass,
                           iter: u32|
             -> Res {
                // Scalar blocks execute serially in the matching overflow stage.
                let mut dynamic_done = false;
                let run_custom =
                    CUSTOM && pass != Pass::Propagate && !(pass == Pass::Finish && iter != 0);
                let mut custom = |states: &mut [BodyState3d], ground| {
                    custom_blocks.run(
                        states,
                        &awake.sims,
                        tick,
                        step,
                        iter,
                        match pass {
                            Pass::Warm => custom::Stage::Warm,
                            Pass::Push => custom::Stage::Push,
                            Pass::Relax => custom::Stage::Relax,
                            Pass::Finish | Pass::Propagate => custom::Stage::Store,
                        },
                        cfg.enable_warm_starting,
                        ground,
                    )
                };
                #[cfg(feature = "articulation")]
                let mut cursor = 0;
                #[cfg(feature = "articulation")]
                let mut tree_pass = |states: &mut [BodyState3d], stage| -> Res {
                    if TREES
                        && !(pass == Pass::Finish
                            && iter == 0
                            && cfg.enable_restitution_propagation)
                    {
                        trees.run_until(&mut cursor, stage, states, cfg, pass, iter)?;
                    }
                    Ok(())
                };
                for r in &pack.runs {
                    #[cfg(feature = "articulation")]
                    tree_pass(states, r.stage)?;
                    if run_custom
                        && !dynamic_done
                        && r.stage > baryx_core::disjoint::DYNAMIC_COLOR_COUNT
                    {
                        custom(states, false)?;
                        dynamic_done = true;
                    }

                    if pass == Pass::Warm && !cfg.enable_warm_starting {
                        continue;
                    }
                    if pass == Pass::Propagate
                        && (r.kind != Kind::Contact
                            || !contacts.items[r.first..r.end].iter().any(|c| c.bounce))
                    {
                        continue;
                    }
                    if pass == Pass::Finish
                        && (r.kind != Kind::Contact
                            || (iter == 0
                                && (cfg.enable_restitution_propagation
                                    || !contacts.items[r.first..r.end].iter().any(|c| c.bounce))))
                    {
                        continue;
                    }
                    let t = pack.stages[r.stage];
                    let start = t.start + r.offset;
                    let len = r.end - r.first;
                    let indices = &all_indices[start..start + len];
                    let proof = verified[r.stage]
                        .as_ref()
                        .map(|v| v.subview(r.offset..r.offset + len))
                        .transpose()?;
                    let task = Task {
                        level,
                        states,
                        read,
                        indices,
                        proof,
                        pass,
                        step,
                        iter,
                        cfg,
                        paths,
                        scheduler: self.scheduler,
                        count: r.count,
                    };
                    match r.kind {
                        Kind::Contact => task.execute(&mut contacts.items[r.first..r.end]),
                        Kind::Spherical => task.execute(&mut spherical.items[r.first..r.end]),
                        _ => task.execute(&mut joints.items[r.first..r.end]),
                    }?;
                }
                #[cfg(feature = "articulation")]
                tree_pass(states, usize::MAX)?;
                if run_custom {
                    if !dynamic_done {
                        custom(states, false)?;
                    }
                    custom(states, true)?;
                }
                Ok(())
            };
            for_each_dense_indexed(
                &mut awake.states,
                self.budget,
                &mut read[1..],
                TaskKind::SolverGang,
                self.scheduler,
                |base, states, budgets, mirror| {
                    for (i, ((v, r), out)) in states.iter_mut().zip(budgets).zip(mirror).enumerate()
                    {
                        if step >= r.steps {
                            continue;
                        }
                        if r.kinematic {
                            *out = *v;
                        } else {
                            r.integrate_velocity(&awake.sims[base + i], v);
                            // Dynamic lanes never read the kinematic mirror. Retain
                            // their free velocity to detect an unsupported final
                            // substep even with speculative contacts or slack joints.
                            if cfg.enable_sleeping && step + 1 == r.steps {
                                out.lin_vel = v.lin_vel;
                            }
                        }
                    }
                },
            )?;
            // Custom and tree stages also perform substep preparation.
            #[cfg(feature = "articulation")]
            let any_bounce_prop = pack.any_bounce || (TREES && trees.has_bounce());
            #[cfg(not(feature = "articulation"))]
            let any_bounce_prop = pack.any_bounce;
            if cfg.enable_restitution_propagation
                && any_bounce_prop
                && cfg.restitution_iterations > 0
            {
                for i in 0..cfg.restitution_iterations {
                    run(
                        &mut pack.contacts,
                        &mut pack.spherical,
                        &mut pack.joints,
                        &mut awake.states,
                        read,
                        #[cfg(feature = "articulation")]
                        trees,
                        Pass::Propagate,
                        i,
                    )?;
                }
            }
            if cfg.enable_warm_starting || CUSTOM || TREES {
                run(
                    &mut pack.contacts,
                    &mut pack.spherical,
                    &mut pack.joints,
                    &mut awake.states,
                    read,
                    #[cfg(feature = "articulation")]
                    trees,
                    Pass::Warm,
                    0,
                )?;
            }
            if step == 0 {
                sanitize(&mut awake.states);
            }
            if step == 0 && cfg.enable_determinism_log {
                log_state(
                    #[cfg(feature = "articulation")]
                    None::<&trees::Trees<P>>,
                    self.log,
                    epoch,
                    DeterminismStage::PostWarmStart,
                    &awake.states,
                )?;
            }
            for i in 0..iters {
                run(
                    &mut pack.contacts,
                    &mut pack.spherical,
                    &mut pack.joints,
                    &mut awake.states,
                    read,
                    #[cfg(feature = "articulation")]
                    trees,
                    Pass::Push,
                    i,
                )?;
            }
            let has_anisotropic = self.prepared.has_rotating;
            let rot_epoch = step + 1;
            let any_rotated = ::core::sync::atomic::AtomicBool::new(false);
            for_each_dense_indexed(
                &mut awake.states,
                self.budget,
                &mut read[1..],
                TaskKind::SolverGang,
                self.scheduler,
                |base, states, budgets, mirror| {
                    let mut local_rotated = false;
                    for (i, ((v, r), out)) in states.iter_mut().zip(budgets).zip(mirror).enumerate()
                    {
                        if step >= r.steps {
                            continue;
                        }
                        let moved_rot = r.integrate_position(v);
                        if r.kinematic {
                            *out = *v;
                        } else if has_anisotropic && moved_rot && r.rotating {
                            let b = &awake.sims[base + i];
                            let q = v.delta_rot * b.rotation;
                            let inv_i = if r.bits & 56 == 0 {
                                SymMat3::rotate_sym(Mat3::from_quat(q), r.local_inv_i)
                            } else {
                                b.world_inv_i(r.bits, q)
                            };
                            if inv_i != r.inv_i {
                                r.inv_i = inv_i;
                                r.angular = inv_i.mul_vec3(b.torque);
                                r.rot_epoch = rot_epoch;
                                local_rotated = true;
                            }
                        }
                    }
                    if local_rotated {
                        any_rotated.store(true, ::core::sync::atomic::Ordering::Relaxed);
                    }
                },
            )?;
            if has_anisotropic && any_rotated.load(::core::sync::atomic::Ordering::Relaxed) {
                pack.contacts.refresh_mass(
                    self.budget,
                    rot_epoch,
                    self.scheduler,
                    cfg.min_parallel_color_constraints,
                )?;
                pack.spherical.refresh_mass(
                    self.budget,
                    rot_epoch,
                    self.scheduler,
                    cfg.min_parallel_color_constraints,
                )?;
                pack.joints.refresh_mass(
                    self.budget,
                    rot_epoch,
                    self.scheduler,
                    cfg.min_parallel_color_constraints,
                )?;
            }
            for (i, &offset) in self.tracks.offsets.iter().enumerate() {
                if step < self.budget[i].steps {
                    let v = awake.states[i];
                    let parts = self.tracks.parts[i];
                    let end = offset + (step as usize + 1) * parts;
                    if parts > 1 {
                        // Use the prescribed turn for interior CCD samples. Keep
                        // the solver endpoint exact for prediction and publication.
                        let (p, q) = if step == 0 {
                            (Vec3::ZERO, Quat::IDENTITY)
                        } else {
                            self.tracks.samples[end - parts - 1]
                        };
                        let angle = v.ang_vel.length() * self.budget[i].h;
                        let axis = v.ang_vel.normalize_or_zero();
                        for j in 1..parts {
                            let u = j as f32 / parts as f32;
                            let rot = (Quat::from_axis_angle(axis, angle * u) * q).normalize();
                            self.tracks.samples[end - parts + j - 1] =
                                (p + (v.delta_pos - p) * u, rot);
                        }
                    }
                    self.tracks.samples[end - 1] = (v.delta_pos, v.delta_rot);
                }
            }
            #[cfg(feature = "articulation")]
            if TREES {
                trees.integrate_poses(step, &awake.states)?;
            }
            for i in 0..iters {
                run(
                    &mut pack.contacts,
                    &mut pack.spherical,
                    &mut pack.joints,
                    &mut awake.states,
                    read,
                    #[cfg(feature = "articulation")]
                    trees,
                    Pass::Relax,
                    i,
                )?;
            }
            run(
                &mut pack.contacts,
                &mut pack.spherical,
                &mut pack.joints,
                &mut awake.states,
                read,
                #[cfg(feature = "articulation")]
                trees,
                Pass::Finish,
                0,
            )?;
            {
                run(
                    &mut pack.contacts,
                    &mut pack.spherical,
                    &mut pack.joints,
                    &mut awake.states,
                    read,
                    #[cfg(feature = "articulation")]
                    trees,
                    Pass::Finish,
                    1,
                )?;
            }
            #[cfg(feature = "articulation")]
            if TREES {
                trees.commit_substep(cfg, self.events)?;
            }
        }
        self.profile.mark(5);
        pack.store(s, self.events, self.scheduler)?;
        let awake = &mut s.sets.awake_set;
        sanitize(&mut awake.states);
        if cfg.enable_determinism_log {
            if steps == 0 {
                log_state(
                    #[cfg(feature = "articulation")]
                    None::<&trees::Trees<P>>,
                    self.log,
                    epoch,
                    DeterminismStage::PostWarmStart,
                    &[],
                )?;
            }
            log_state(
                #[cfg(feature = "articulation")]
                Some(&s.trees),
                self.log,
                epoch,
                DeterminismStage::PostIntegration,
                &awake.states,
            )?;
        }
        self.profile.mark(6);
        Ok(())
    }
}
fn quarantine_pair<P: WorldPos3>(s: &mut State<P>, bodies: [BodyId; 2]) -> Res {
    for id in bodies {
        let slot = s.slot(id)?;
        if slot.body_type() == BodyType::Dynamic && slot.set_index == SET_AWAKE {
            quarantine(&mut s.sets.awake_set.states[slot.local_index as usize]);
        }
    }
    Ok(())
}
fn quarantine(v: &mut BodyState3d) {
    *v = BodyState3d {
        flags: 1,
        ..Default::default()
    };
}
fn sanitize(states: &mut [BodyState3d]) {
    for v in states {
        if v.flags != 0
            || !v.lin_vel.is_finite()
            || !v.ang_vel.is_finite()
            || !v.delta_pos.is_finite()
            || !v.delta_rot.is_finite()
        {
            quarantine(v);
        }
    }
}
fn log_state(
    #[cfg(feature = "articulation")] trees: Option<&trees::Trees<impl WorldPos3>>,
    log: &mut DeterminismLog,
    t: u64,
    stage: DeterminismStage,
    states: &[BodyState3d],
) -> Res {
    let mut h = CanonicalHasher::new("solver");
    for v in states {
        h.push_vec3(v.lin_vel)?;
        h.push_vec3(v.ang_vel)?;
        h.push_vec3(v.delta_pos)?;
        h.push_quat(v.delta_rot)?;
    }
    #[cfg(feature = "articulation")]
    if let Some(trees) = trees {
        trees.hash(&mut h, true)?;
    }
    log.record(t, stage, h.finalize());
    Ok(())
}
impl<P: WorldPos3> World3dCore<P> {
    pub(super) fn solve(
        &mut self,
        dt: f32,
        scheduler: &dyn TaskScheduler,
        #[cfg(feature = "articulation")] policy: trees::Policy<'_>,
    ) -> Res {
        #[cfg(feature = "articulation")]
        if !self.s.trees.is_empty() {
            self.preflight_trees(dt)?;
        }
        let s = &mut self.s;
        let cfg = s.config;
        let g = &mut self.islands;
        let graph = &mut self.solver.graph;
        let topology = &mut self.solver.prepared.topology;
        // Custom blocks and awake articulated rows can reserve colors independently
        // of rigid endpoints. Rebuild throughout those epochs and on exit.
        let cacheable = s.custom.is_empty();
        #[cfg(feature = "articulation")]
        let cacheable = cacheable && !s.trees.any_awake();
        let reuse =
            topology.refresh(s, self.broad.persistent_contacts)? && cacheable && !self.broad.relink;
        if !reuse {
            self.solver.w4.islands.built = false;
            self.solver.w8.islands.built = false;
            self.solver.w4.planned = false;
            self.solver.w8.planned = false;
            self.solver.w4.verified.invalidate();
            self.solver.w8.verified.invalidate();
            graph.clear_for_awake_set(s.sets.awake_set.sims.len());
        }
        let edges = || {
            s.contacts
                .pairs
                .iter()
                .filter(|p| p.sensor.is_none())
                .map(|p| (p.bodies[0].index, p.bodies[1].index))
                .chain(
                    s.links
                        .iter()
                        .map(|l| (l.desc.body_a.index, l.desc.body_b.index)),
                )
                .chain(s.custom.edges(s))
        };
        self.profile.splits = 0;
        while g.next_split().is_some() {
            g.split_one_island([]);
            self.broad.relink = true;
            self.profile.splits += 1;
        }
        // Expand every dirty component first. Replay the surviving edges once
        // for the whole batch, including newly created or woken endpoints.
        self.profile.links = 0;
        if ::core::mem::take(&mut self.broad.relink) {
            for (a, b) in edges() {
                self.profile.links += 1;
                g.link_bodies(a, b);
            }
        }
        let mut any_extra_budget = false;
        for b in &s.sets.awake_set.sims {
            any_extra_budget |= b.steps != 0 || b.iters != 0;
            if let Some(id) = g.island_of(b.id.index) {
                g.set_state(
                    id,
                    true,
                    f32::MAX,
                    cfg.extra_substeps,
                    cfg.extra_solver_iterations,
                );
            }
        }
        let mut request = |a: BodyId, steps: u32, iters: u32| {
            if (steps != 0 || iters != 0)
                && let Some(id) = g.island_of(a.index)
                && let Some((_, t, x, y)) = g.state(id)
            {
                g.set_state(id, true, t, x.max(steps), y.max(iters));
            }
        };
        if any_extra_budget {
            for b in &s.sets.awake_set.sims {
                request(b.id, b.steps, b.iters);
            }
        }
        if !reuse {
            for (k, p) in topology.contacts.iter().enumerate() {
                if p.sensor.is_some() {
                    continue;
                }
                let [a, b] = p.slots;
                let (ids, n) = owners(a, b);
                if n == 0 {
                    continue;
                }
                if p.count > 1 || p.concave.contains(&true) {
                    graph.try_add_rigid_mesh_contact(k as u32, p.count, &ids[..n])?;
                } else {
                    graph.try_add_contact(k as u32, &ids[..n])?;
                }
            }
        }
        let mut breakable = 0;
        for (k, l) in s.links.iter().enumerate() {
            let d = l.desc;
            let [a, b] = topology.joints[k].slots;
            if a.set_index >= SET_DISABLED
                || b.set_index >= SET_DISABLED
                || (a.body_type() != BodyType::Dynamic && b.body_type() != BodyType::Dynamic)
            {
                continue;
            }
            let (ids, n) = owners(a, b);
            if n > 0 {
                if !reuse {
                    graph.try_add_joint(k as u32, &ids[..n])?;
                }
                breakable += usize::from(d.breakable());
                for id in [d.body_a, d.body_b] {
                    request(id, d.extra_substeps, d.extra_solver_iterations);
                }
            }
        }
        reserve(&mut self.events.broken_joints, breakable)?;
        if !s.custom.is_empty() {
            let mut blocks = ::core::mem::take(&mut s.custom);
            let result = blocks.prepare(s, graph, g, dt);
            s.custom = blocks;
            result?;
        }
        #[cfg(feature = "articulation")]
        if s.trees.any_awake() {
            s.trees.sync_connected_budgets(cfg, g);
        }
        if !reuse {
            graph.sort_mesh_contacts();
        }
        topology.valid = cacheable;
        if cfg.enable_determinism_log {
            let mut h = CanonicalHasher::new("colors");
            // Canonicalize allocation-local island IDs by their lowest live body.
            let awake = &s.sets.awake_set.sims;
            let labels = &mut self.broad.members;
            labels.clear();
            labels.resize(awake.len(), NULL_INDEX);
            h.push_u64(awake.len() as u64);
            for (i, b) in awake.iter().enumerate() {
                let root = g.island_of(b.id.index).ok_or(BAD)?;
                if labels[i] == NULL_INDEX {
                    let mut first = NULL_INDEX;
                    g.visit_bodies(root, |k| first = first.min(k));
                    g.visit_bodies(root, |k| {
                        if let Some(slot) = s.slots.get(k as usize) {
                            labels[slot.local_index as usize] = first;
                        }
                    });
                }
                let (_, _, steps, iters) = g.state(root).ok_or(BAD)?;
                h.push_u64(b.id.raw());
                h.push_u32(labels[i]);
                h.push_u32(steps + cfg.substeps);
                h.push_u32(iters + 1);
                h.push_u32(graph.body_color_masks().get(i).copied().unwrap_or(0));
            }
            for (stage, (_, bucket)) in graph.ordered_color_stages().enumerate() {
                h.push_u32(stage as u32);
                h.push_u64(bucket.contacts.len() as u64);
                h.push_u64(bucket.mesh_contacts.len() as u64);
                for &k in bucket
                    .contacts
                    .iter()
                    .chain(bucket.mesh_contacts.iter().map(|m| &m.0))
                {
                    let p = s.contacts.pairs[k as usize];
                    for id in p.shapes {
                        h.push_u64(id.raw());
                    }
                    h.push_u32(p.count as u32);
                }
                h.push_u64(bucket.joints.len() as u64);
                for &k in &bucket.joints {
                    h.push_u64(s.links[k as usize].id.raw());
                }
            }
            self.log.record(
                s.tick + 1,
                DeterminismStage::IslandsAndColoring,
                h.finalize(),
            );
        }
        let awake_len = s.sets.awake_set.sims.len();
        self.solver.budget.resize(awake_len, Budget::default());
        let prep = &mut self.solver.prepared;
        prep.bodies.resize(awake_len, SlimBody::default());
        prep.has_rotating = false;
        prep.soft.fill(None);
        let tracks = &mut self.solver.tracks;
        tracks.offsets.clear();
        tracks.parts.clear();
        tracks.bullets = false;
        tracks.samples.clear();
        tracks.kinematic = false;

        let gravity = s.gravity;
        let sims = &s.sets.awake_set.sims;
        let awake_slots = &prep.topology.awake;
        let islands = &*g;
        let any_rot = ::core::sync::atomic::AtomicBool::new(false);
        let max_steps = ::core::sync::atomic::AtomicU32::new(cfg.substeps);
        let uniform_steps = ::core::sync::atomic::AtomicBool::new(true);
        let expected_steps = cfg.substeps + cfg.extra_substeps;
        if awake_len >= cfg.min_parallel_color_constraints.max(256) && scheduler.worker_count() > 1
        {
            for_each_dense_indexed(
                &mut s.sets.awake_set.states,
                &mut prep.bodies,
                &mut self.solver.budget,
                TaskKind::SolverGang,
                scheduler,
                |base, states, bodies, budgets| {
                    let mut local_rot = false;
                    let mut local_max = cfg.substeps;
                    let mut local_uniform = true;
                    for (j, ((v, body_out), budget_out)) in
                        states.iter_mut().zip(bodies).zip(budgets).enumerate()
                    {
                        let i = base + j;
                        let b = &sims[i];
                        let slot = awake_slots[i].1;
                        let bits = slot.locked_axes().0;
                        let kinematic = slot.body_type() == BodyType::Kinematic;
                        let (_, _, x, y) = islands
                            .island_of(b.id.index)
                            .and_then(|id| islands.state(id))
                            .unwrap_or((true, 0., cfg.extra_substeps, cfg.extra_solver_iterations));
                        let steps = x + cfg.substeps;
                        local_max = local_max.max(steps);
                        local_uniform &= steps == expected_steps;
                        let encoded = if kinematic {
                            slot.local_index + 1
                        } else {
                            encode_dynamic_state(slot.local_index)
                        };
                        let rotating = b.rotating_inertia(bits);
                        local_rot |= rotating;
                        let inv_mass = mask(Vec3::splat(b.inv_mass), bits);
                        let (local_inv_i, inv_i) = if rotating && bits & 56 == 0 {
                            let local = b.inertia.inverse_or_zero();
                            (
                                local,
                                SymMat3::rotate_sym(Mat3::from_quat(b.rotation), local),
                            )
                        } else {
                            (SymMat3::ZERO, b.world_inv_i(bits, b.rotation))
                        };
                        let iso_i = isotropic(inv_i);
                        *body_out = SlimBody {
                            com: b.com(),
                            inv_mass,
                            inv_i,
                            rotation: b.rotation,
                            encoded_state: encoded,
                            iso_inv_i: if iso_i { inv_i.xx } else { -1.0 },
                            isotropic: iso_i
                                && inv_mass.x == inv_mass.y
                                && inv_mass.y == inv_mass.z,
                            is_static: encoded == STATIC_DUMMY_ENCODED
                                && inv_mass == Vec3::ZERO
                                && inv_i == SymMat3::ZERO,
                        };
                        let h = dt / steps as f32;
                        *budget_out = Budget {
                            h,
                            steps,
                            iters: y + 1,
                            linear: gravity * (if b.inv_mass > 0. { b.gravity_scale } else { 0. })
                                + product(b.force, inv_mass),
                            angular: inv_i.mul_vec3(b.torque),
                            inv_i,
                            local_inv_i,
                            rot_epoch: 0,
                            bits,
                            kinematic,
                            bullet: slot.flags() & body_flags::IS_BULLET != 0,
                            rotating,
                        };
                        if let Some((p, q)) = b.target
                            && kinematic
                        {
                            (v.lin_vel, v.ang_vel) = target_velocity(b, p, q, dt);
                        }
                    }
                    if local_rot {
                        any_rot.store(true, ::core::sync::atomic::Ordering::Relaxed);
                    }
                    if !local_uniform {
                        uniform_steps.store(false, ::core::sync::atomic::Ordering::Relaxed);
                    }
                    if local_max > cfg.substeps {
                        max_steps.fetch_max(local_max, ::core::sync::atomic::Ordering::Relaxed);
                    }
                },
            )?;
            prep.has_rotating = any_rot.load(::core::sync::atomic::Ordering::Relaxed);
            let peak = max_steps
                .load(::core::sync::atomic::Ordering::Relaxed)
                .max(expected_steps) as usize;
            if prep.soft.len() <= peak {
                prep.soft.resize(peak + 1, None);
            }
            if uniform_steps.load(::core::sync::atomic::Ordering::Relaxed) {
                let s_idx = expected_steps as usize;
                prep.soft[s_idx] = Some(contact_softness(cfg, dt / expected_steps as f32));
            } else {
                for r in &self.solver.budget {
                    let s_idx = r.steps as usize;
                    prep.soft[s_idx].get_or_insert_with(|| contact_softness(cfg, r.h));
                }
            }
        } else {
            for (i, b) in sims.iter().enumerate() {
                let slot = awake_slots[i].1;
                let bits = slot.locked_axes().0;
                let kinematic = slot.body_type() == BodyType::Kinematic;
                let (_, _, x, y) = islands
                    .island_of(b.id.index)
                    .and_then(|id| islands.state(id))
                    .unwrap_or((true, 0., cfg.extra_substeps, cfg.extra_solver_iterations));
                let steps = x + cfg.substeps;
                let encoded = if kinematic {
                    slot.local_index + 1
                } else {
                    encode_dynamic_state(slot.local_index)
                };
                let rotating = b.rotating_inertia(bits);
                prep.has_rotating |= rotating;
                let inv_mass = mask(Vec3::splat(b.inv_mass), bits);
                let (local_inv_i, inv_i) = if rotating && bits & 56 == 0 {
                    let local = b.inertia.inverse_or_zero();
                    (
                        local,
                        SymMat3::rotate_sym(Mat3::from_quat(b.rotation), local),
                    )
                } else {
                    (SymMat3::ZERO, b.world_inv_i(bits, b.rotation))
                };
                let iso_i = isotropic(inv_i);
                prep.bodies[i] = SlimBody {
                    com: b.com(),
                    inv_mass,
                    inv_i,
                    rotation: b.rotation,
                    encoded_state: encoded,
                    iso_inv_i: if iso_i { inv_i.xx } else { -1.0 },
                    isotropic: iso_i && inv_mass.x == inv_mass.y && inv_mass.y == inv_mass.z,
                    is_static: encoded == STATIC_DUMMY_ENCODED
                        && inv_mass == Vec3::ZERO
                        && inv_i == SymMat3::ZERO,
                };
                let h = dt / steps as f32;
                if prep.soft.len() <= steps as usize {
                    prep.soft.resize(steps as usize + 1, None);
                }
                prep.soft[steps as usize].get_or_insert_with(|| contact_softness(cfg, h));
                self.solver.budget[i] = Budget {
                    h,
                    steps,
                    iters: y + 1,
                    linear: gravity * (if b.inv_mass > 0. { b.gravity_scale } else { 0. })
                        + product(b.force, inv_mass),
                    angular: inv_i.mul_vec3(b.torque),
                    inv_i,
                    local_inv_i,
                    rot_epoch: 0,
                    bits,
                    kinematic,
                    bullet: slot.flags() & body_flags::IS_BULLET != 0,
                    rotating,
                };
                if let Some((p, q)) = b.target
                    && kinematic
                {
                    let v = &mut s.sets.awake_set.states[i];
                    (v.lin_vel, v.ang_vel) = target_velocity(b, p, q, dt);
                }
            }
        }
        // Retain bounded arcs for ordinary fast rotors too.
        for &id in &s.continuous {
            let slot = s.slot(id)?;
            let v = s.state(slot);
            if slot.body_type() == BodyType::Kinematic {
                tracks.kinematic |= v.lin_vel != Vec3::ZERO || v.ang_vel != Vec3::ZERO;
            } else {
                tracks.bullets = true;
            }
        }
        let mut sample = tracks.kinematic || tracks.bullets;
        if !sample {
            for (i, budget) in self.solver.budget.iter().enumerate() {
                if budget.steps <= 1 || budget.bits & 56 == 56 {
                    continue;
                }
                let b = &sims[i];
                let v = s.sets.awake_set.states[i];
                let angle = (v.ang_vel.length() + budget.angular.length() * dt) * dt;
                // Compound and eccentric shapes can pick up spin from a solver
                // impulse even if the initial angular velocity was small.
                if angle >= ::core::f32::consts::FRAC_PI_2
                    || b.head.is_some_and(|id| {
                        let sh = s.by_index(id.index);
                        sh.next.is_some() || sh.data().local_transform.p != b.center
                    })
                {
                    sample = true;
                    break;
                }
            }
        }
        if sample {
            for (i, budget) in self.solver.budget.iter().enumerate() {
                let parts = if budget.kinematic {
                    rotation_parts(s.sets.awake_set.states[i].ang_vel.length() * budget.h)?
                } else {
                    1
                };
                tracks.parts.push(parts);
                tracks.offsets.push(tracks.samples.len());
                let count = budget.steps as usize * parts;
                tracks
                    .samples
                    .try_reserve(count)
                    .map_err(|_| PhysicsError::CapacityExceeded)?;
                tracks
                    .samples
                    .resize(tracks.samples.len() + count, (Vec3::ZERO, Quat::IDENTITY));
            }
        }
        let overflow = graph.dynamic_overflow();
        self.profile.overflow = overflow.contacts.len() + overflow.mesh_contacts.len();
        self.profile.mark(3);
        // Resolve the width once. Only kernels enter a native SIMD boundary.
        let level = SimdLevel::resolve(solver_mode(cfg.simd_mode));
        let Scratch {
            prepared,
            tracks,
            graph,
            proof,
            budget,
            read,
            w4,
            w8,
        } = &mut self.solver;
        let ctx = Context {
            #[cfg(feature = "articulation")]
            policy,
            #[cfg(feature = "articulation")]
            awake_bvh: &self.awake,
            #[cfg(feature = "articulation")]
            inactive_bvh: &self.inactive,
            tracks,
            prepared,
            islands: g,
            profile: &mut self.profile,
            s,
            graph,
            proof,
            budget,
            read,
            broad: &self.broad,
            combiners: self.combiners,
            events: &mut self.events,
            log: &mut self.log,
            scheduler,
        };
        let result = if level.lanes() == 8 {
            ctx.run(level, w8)
        } else {
            ctx.run(level, w4)
        };
        result?;
        self.commit_breakage()?;
        #[cfg(feature = "articulation")]
        if !self.s.trees.is_empty() {
            self.s
                .trees
                .finish_tick(dt, self.s.config, self.s.gravity)?;
            self.commit_tree_wakes()?;
        }
        Ok(())
    }
}

#[derive(Default)]
pub(super) struct Tracks {
    pub bullets: bool,
    offsets: Vec<usize>,
    parts: Vec<usize>,
    samples: Vec<(Vec3, Quat)>,
    pub kinematic: bool,
}
impl<P> Scratch<P> {
    pub(super) fn prevents_sleep(&self, i: usize, velocity: Vec3) -> bool {
        // An articulated contact can wake a body after the rigid solve. It
        // has no substep sample yet and must stay awake for its first solve.
        let Some(b) = self.budget.get(i) else {
            return true;
        };
        self.read[i + 1].lin_vel == velocity && mask(b.linear, b.bits) != Vec3::ZERO
    }
    pub(super) fn invalidate_plan(&mut self) {
        self.prepared.topology.valid = false;
        self.w4.planned = false;
        self.w8.planned = false;
        self.w4.verified.invalidate();
        self.w8.verified.invalidate();
    }
    pub fn path(&self, i: usize) -> &[(Vec3, Quat)] {
        if let Some(&start) = self.tracks.offsets.get(i) {
            &self.tracks.samples
                [start..start + self.budget[i].steps as usize * self.tracks.parts[i]]
        } else {
            &[]
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn local_islands_match_global_stages_after_plan_reuse() {
        let mut world = World3d::try_with_config(
            -Vec3::Y * 9.81,
            SolverConfig {
                enable_sleeping: false,
                enable_determinism_log: true,
                simd_mode: SimdMode::Scalar4,
                ..Default::default()
            },
        )
        .unwrap();
        let ground = world
            .create_body(BodyDesc3d::static_at(Vec3::ZERO))
            .unwrap();
        for i in 0..512 {
            let p = Vec3::X * (i as f32 * 2.);
            let mut d = BodyDesc3d::dynamic_at(p);
            d.extra_substeps = i % 2;
            d.angular_velocity = Vec3::Z;
            let id = world.create_body(d).unwrap();
            world
                .attach_shape(
                    id,
                    ShapeDesc3d::new(Shape3d::Sphere(Sphere3d::try_new(0.4).unwrap())),
                )
                .unwrap();
            world
                .create_joint(JointDesc3d::spherical(
                    ground,
                    id,
                    JointFrame3d {
                        local_anchor_a: p + Vec3::Y * 0.2,
                        local_anchor_b: Vec3::Y * 0.2,
                        ..Default::default()
                    },
                ))
                .unwrap();
        }
        let dt = 1. / 60.;
        world.step(dt).unwrap();
        assert_eq!(world.solver.w4.islands.count, 4);
        let mut snap = World3dSnapshot::default();
        world.capture_snapshot(&mut snap);
        world.step(dt).unwrap();
        let expected = world.state_digest(DigestMode::ExactInternal).unwrap();
        let stages = world.last_determinism_log().entries().to_vec();
        world.restore_snapshot(&snap).unwrap();
        // Re-establish the same topology, then bypass the cached group plan
        // for a full color-by-color reference step at the same tick.
        world.step(dt).unwrap();
        assert_eq!(
            world.state_digest(DigestMode::ExactInternal).unwrap(),
            expected
        );
        assert_eq!(world.last_determinism_log().entries(), stages);
        world.solver.w4.islands.count = 0;
        world.step(dt).unwrap();
        assert!(world.solver.w4.planned);
        let reference = world.state_digest(DigestMode::ExactInternal).unwrap();
        let log = world.last_determinism_log().entries().to_vec();
        world.restore_snapshot(&snap).unwrap();
        world.step(dt).unwrap();
        world.step(dt).unwrap();
        assert_eq!(world.solver.w4.islands.count, 4);
        assert_eq!(
            world.state_digest(DigestMode::ExactInternal).unwrap(),
            reference
        );
        assert_eq!(world.last_determinism_log().entries(), log);
    }

    #[test]
    fn spherical_preset_keeps_positive_frequencies_soft() {
        let mut j = Joint::default();
        let a = Rigid::default();
        let b = Rigid {
            inv_mass: Vec3::splat(1.),
            ..Default::default()
        };
        for h in [1. / 120., 1. / 240., 1. / 480.] {
            for hz in [0., 12., 60., 200.] {
                j.hertz = hz;
                j.zeta = 0.65;
                j.prepare(Vec3::ZERO, &a, &b, h);
                let expected = if hz == 0. {
                    Softness::from_hertz_zeta_with_cap(60., 2., h, 0.25)
                } else {
                    Softness::from_hertz_zeta(hz, 0.65, h)
                };
                assert_eq!(j.soft, expected);
            }
        }
    }
    #[test]
    fn static_and_dynamic_nyquist_caps() {
        let cfg = SolverConfig::default();
        let h = 1. / 240.;
        let [dynamic, ground] = contact_softness(cfg, h);
        assert_eq!(
            dynamic,
            Softness::from_hertz_zeta_with_cap(
                cfg.contact_hertz,
                cfg.contact_damping_ratio,
                h,
                0.125
            )
        );
        assert_eq!(
            ground,
            Softness::from_hertz_zeta_with_cap(
                cfg.contact_hertz * 2.,
                cfg.contact_damping_ratio,
                h,
                0.25
            )
        );
        assert_ne!(dynamic, ground);
    }
    #[test]
    fn locked_cube_opposite_levers_have_inclusive_boundary() {
        // Unit inverse inertia about X, translation locked, opposing Z levers.
        let s = Scalar4Token;
        let one = X::splat(s, 1.);
        let [x, y] = normal_block(s, one, -one, one, one, -one);
        for (a, b) in x.lanes::<4>().into_iter().zip(y.lanes::<4>()) {
            assert_eq!((a, b), (1., 0.));
            assert_eq!((a - b - 1., b - a + 1.), (0., 0.));
        }
    }
    #[test]
    fn complementary_sets_are_lane_local() {
        let s = Scalar4Token;
        let cols = |v: [f32; 4]| X::load::<4>(s, |i| v[i]);
        let [x, y] = normal_block(
            s,
            cols([2.; 4]),
            cols([1.; 4]),
            cols([2.; 4]),
            cols([-1., 2., 0., 3.]),
            cols([0., 0., 2., 3.]),
        );
        assert_eq!(x.lanes::<4>(), [0., 1., 0., 1.]);
        assert_eq!(y.lanes::<4>(), [0., 0., 1., 1.]);
        let one = X::splat(s, 1.);
        let [x, y] = normal_block(s, one, one, one, one, one);
        assert_eq!(x.lanes::<4>(), [0.5; 4]);
        assert_eq!(y.lanes::<4>(), [0.5; 4]);
    }
    #[test]
    fn m2_02_block_lcp_f32_rounding_counterexample_never_drops_support() {
        // Exact f32 counterexample from M2-02 where interior and single-row rounding
        // previously caused both normal impulses to drop to (0, 0).
        fn run_with<S: Simd>(s: S) -> (f32, f32) {
            let [p, q] = normal_block(
                s,
                X::splat(s, 73.67348),
                X::splat(s, 54.841255),
                X::splat(s, 67.70228),
                X::splat(s, 8.78519),
                X::splat(s, 6.539543),
            );
            (p.lanes::<4>()[0], q.lanes::<4>()[0])
        }
        let scalar = run_with(Scalar4Token);
        assert!(
            scalar.0 > 0.1 && scalar.0 < 0.13 && scalar.1 >= 0.0,
            "unexpected LCP solution: {scalar:?}"
        );
        let res0 = 73.67348 * scalar.0 + 54.841255 * scalar.1 - 8.78519;
        let res1 = 54.841255 * scalar.0 + 67.70228 * scalar.1 - 6.539543;
        assert!(
            abs_f32(res0) < 1e-4 && res1 >= -1e-4,
            "res=({res0}, {res1})"
        );
        struct Parity;
        impl SimdDispatch for Parity {
            type Output = (f32, f32);
            fn call<S: Simd>(self, s: S) -> (f32, f32) {
                let [p, q] = normal_block(
                    s,
                    X::splat(s, 73.67348),
                    X::splat(s, 54.841255),
                    X::splat(s, 67.70228),
                    X::splat(s, 8.78519),
                    X::splat(s, 6.539543),
                );
                let mut pb = [0.; 8];
                let mut qb = [0.; 8];
                s.store_f32s(p.1, &mut pb[..S::LANES]);
                s.store_f32s(q.1, &mut qb[..S::LANES]);
                (pb[0], qb[0])
            }
        }
        for mode in [SimdMode::Scalar4, SimdMode::Wide4, SimdMode::Auto] {
            let out = dispatch_simd(SimdLevel::resolve(mode), Parity);
            assert_eq!(out, scalar, "SIMD parity mismatch for {mode:?}");
        }
    }
    #[test]
    fn prepare_counts_logical_rows_including_overflow() {
        fn counts<const W: usize>() -> (usize, usize) {
            let mut storage = Storage::<W, Anchors<W>>::default();
            for i in 0..9 {
                storage.push(i, i % W == 0 || i >= 7);
            }
            (storage.active, storage.len)
        }
        assert_eq!(counts::<4>(), (9, 4));
        assert_eq!(counts::<8>(), (9, 3));
    }
}

#[cfg(test)]
mod refresh_tests {
    use super::*;
    #[test]
    fn anisotropic_refresh_dispatch_counts_constraints_even_in_sparse_batches() {
        fn parallel<const W: usize>(active: usize, minimum: usize) -> bool {
            let mut storage = Storage::<W, Anchors<W>>::default();
            for i in 0..active {
                storage.push(i, i % 3 == 0);
            }
            storage.len > storage.mass_chunk(minimum)
        }
        for (count, minimum, expected) in [
            (90, 1, false),
            (128, 1, false),
            (129, 1, true),
            (160, 161, false),
            (161, 161, true),
        ] {
            assert_eq!(parallel::<4>(count, minimum), expected);
            assert_eq!(parallel::<8>(count, minimum), expected);
        }
    }
}
