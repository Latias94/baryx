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
    mass: f32,
    lambda: f32,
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
    fn prepare(&mut self, a: &Rigid, b: &Rigid, base: Vec3, soft: Softness) {
        let n = self.normal;
        self.base = n.dot(base);
        self.soft = soft;
        let mut sum = 0.0;
        let mut ra = Vec3::ZERO;
        let mut rb = Vec3::ZERO;
        for p in &mut self.points[..self.count] {
            p.ra = a.rotation.rotate(p.local[0]);
            p.rb = b.rotation.rotate(p.local[1]);
            let gap = self.base + n.dot(p.rb - p.ra);
            // Continuous positive tail avoids a discontinuity when the last point lifts off.
            let weight = 1.0 / (1.0 + max_f32(0.0, gap) * 1000.0);
            sum += weight;
            ra += p.ra * weight;
            rb += p.rb * weight;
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
        // is defined in the default basis, so keep that basis for conveyors.
        (self.u, self.v) = if n.z == 0. && self.speed == 0. {
            (Vec3::new(n.y, -n.x, 0.), -Vec3::Z)
        } else {
            build_orthonormal_basis(n)
        };
        self.refresh_mass(a, b);
        for p in &mut self.points[..self.count] {
            if p.mass == 0. {
                p.lambda = 0.;
            }
        }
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
        self.roll = project_range(self.roll, self.roll_mass);
        if self.spin_mass == 0. {
            self.spin = 0.;
        }
    }
    fn refresh_mass(&mut self, a: &Rigid, b: &Rigid) {
        let (n, ra, rb) = (self.normal, self.center.ra, self.center.rb);
        for p in &mut self.points[..self.count] {
            p.mass = inv(n.dot(response(a, b, p.ra, p.rb, n)));
        }
        if self.paired {
            let linear = n.dot(product(n, a.inv_mass + b.inv_mass));
            for (k, [p, q]) in self.points.as_chunks::<2>().0.iter().enumerate() {
                self.coupling[k] = linear
                    + p.ra.cross(n).dot(a.inv_i.mul_vec3(q.ra.cross(n)))
                    + p.rb.cross(n).dot(b.inv_i.mul_vec3(q.rb.cross(n)));
            }
        }
        self.tangent_mass = plane_mass(self.u, self.v, |x| response(a, b, ra, rb, x));
        let k = a.inv_i + b.inv_i;
        if self.rolling > 0. || self.roll != Vec3::ZERO {
            self.roll_mass = plane_mass(self.u, self.v, |x| k.mul_vec3(x));
        }
        self.spin_mass = inv(n.dot(k.mul_vec3(n)));
        self.balanced = self.paired
            && a.inv_i.mul_vec3(ra.cross(n)) == Vec3::ZERO
            && b.inv_i.mul_vec3(rb.cross(n)) == Vec3::ZERO;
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
struct Patch<const W: usize> {
    points: [PointColumns<W>; 4],
    incoming: Column<W>,
    peak: Column<W>,
    approach: Column<W>,
    friction: Column<W>,
    restitution: Column<W>,
    speed: Column<W>,
    base: Column<W>,
    rolling: Column<W>,
    twist: Column<W>,
    spin: Column<W>,
    spin_mass: Column<W>,
    balanced: Column<W>,
    paired: Column<W>,
    coupling: [Column<W>; 2],
    count: Column<W>,
    max_points: usize,
    measure: Column<W>,
    any_measure: bool,
    has_balanced: bool,
    resistance: bool,
    has_rolling: bool,
    soft_bias_rate: Column<W>,
    soft_mass_scale: Column<W>,
    soft_impulse_scale: Column<W>,
    tangent_mass_xx: Column<W>,
    tangent_mass_xy: Column<W>,
    tangent_mass_yy: Column<W>,
    roll_mass_xx: Column<W>,
    roll_mass_xy: Column<W>,
    roll_mass_yy: Column<W>,
    normal: Triplet<W>,
    u: Triplet<W>,
    v: Triplet<W>,
    tangent: Triplet<W>,
    roll: Triplet<W>,
    center_ra: Triplet<W>,
    center_rb: Triplet<W>,
}
impl<const W: usize> Patch<W> {
    // Refresh only mass columns. Frozen geometry, impulses and peak telemetry survive.
    fn refresh_mass(&mut self, i: usize, a: &Rigid, b: &Rigid) {
        let count = self.count.0[i] as usize;
        if count == 0 {
            return;
        }
        let mut c = Contact {
            count,
            normal: self.normal.get(i),
            u: self.u.get(i),
            v: self.v.get(i),
            paired: self.paired.0[i] != 0.,
            rolling: self.rolling.0[i],
            roll: self.roll.get(i),
            ..Default::default()
        };
        c.center.ra = self.center_ra.get(i);
        c.center.rb = self.center_rb.get(i);
        for (p, src) in c.points.iter_mut().zip(&self.points) {
            p.ra = src.ra.get(i);
            p.rb = src.rb.get(i);
        }
        c.refresh_mass(a, b);
        self.pack_mass(i, &c);
    }
    fn record_speed<S: Simd>(&mut self, approach: X<S>, active: &[bool; W]) {
        let inc = approach.lanes::<W>();
        for i in 0..W {
            if active[i] && self.measure.0[i] != 0. {
                self.incoming.0[i] = inc[i];
                self.approach.0[i] = max_f32(self.approach.0[i], inc[i]);
            }
        }
    }
    fn reset(&mut self, len: usize) {
        self.max_points = 0;
        self.any_measure = false;
        self.has_balanced = false;
        self.resistance = false;
        self.has_rolling = false;
        // pack writes every column, including unused points. Only inactive
        // lanes lack a new contact. Clear them before any wide predicate.
        for i in len..W {
            self.pack(i, &Contact::default());
        }
    }
    fn pack(&mut self, i: usize, c: &Contact) {
        self.incoming.0[i] = 0.;
        self.approach.0[i] = 0.;
        self.peak.0[i] = 0.;
        self.friction.0[i] = c.friction;
        self.restitution.0[i] = c.restitution;
        self.speed.0[i] = c.speed;
        self.base.0[i] = c.base;
        self.rolling.0[i] = c.rolling;
        self.twist.0[i] = c.twist;
        self.spin.0[i] = c.spin;
        self.pack_mass(i, c);
        self.count.0[i] = c.count as f32;
        self.max_points = self.max_points.max(c.count);

        let measure = c.measure || c.restitution > 0.;
        self.measure.0[i] = if measure { 1. } else { 0. };
        self.any_measure |= measure;
        let rolling = c.rolling != 0. || c.roll != Vec3::ZERO;
        let patch_twist = c.count > 1 && c.friction > 0.;
        self.has_rolling |= rolling;
        self.resistance |= rolling || c.twist != 0. || c.spin != 0. || patch_twist;
        self.soft_bias_rate.0[i] = c.soft.bias_rate;
        self.soft_mass_scale.0[i] = c.soft.mass_scale;
        self.soft_impulse_scale.0[i] = c.soft.impulse_scale;
        self.normal.set(i, c.normal);
        self.u.set(i, c.u);
        self.v.set(i, c.v);
        self.tangent.set(i, c.tangent);
        self.roll.set(i, c.roll);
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
        self.has_balanced |= c.balanced;
        self.spin_mass.0[i] = c.spin_mass;
        self.balanced.0[i] = if c.balanced { 1. } else { 0. };
        self.paired.0[i] = if c.paired { 1. } else { 0. };
        for (col, v) in self.coupling.iter_mut().zip(c.coupling) {
            col.0[i] = v;
        }
        self.tangent_mass_xx.0[i] = c.tangent_mass.xx;
        self.tangent_mass_xy.0[i] = c.tangent_mass.xy;
        self.tangent_mass_yy.0[i] = c.tangent_mass.yy;
        self.roll_mass_xx.0[i] = c.roll_mass.xx;
        self.roll_mass_xy.0[i] = c.roll_mass.xy;
        self.roll_mass_yy.0[i] = c.roll_mass.yy;
        for (p, v) in self.points.iter_mut().zip(c.points) {
            // Paired rows consume K, point rows consume its inverse. Form
            // the same reciprocal as the lab once, outside the substep loop.
            p.mass.0[i] = if c.paired { inv(v.mass) } else { v.mass };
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
    fn flush(self) -> Self {
        Self(self.0.flush(), self.1.flush(), self.2.flush())
    }
}
struct M<S: Simd>(V<S>, V<S>, V<S>);
impl<S: Simd> M<S> {
    #[cfg_attr(not(debug_assertions), inline(always))]
    fn read<const W: usize>(s: S, cols: &[Column<W>; 6]) -> Self {
        let [xx, xy, xz, yy, yz, zz] = cols.map(|v| v.read(s));
        Self(V(xx, xy, xz), V(xy, yy, yz), V(xz, yz, zz))
    }
    #[cfg_attr(not(debug_assertions), inline(always))]
    fn mul(&self, x: V<S>) -> V<S> {
        V(self.0.dot(x), self.1.dot(x), self.2.dot(x))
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
            mass: r.linear.read(s),
            inertia: M::read(s, &r.angular),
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
enum Pass {
    Warm,
    Push,
    Relax,
    Finish,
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
    let rhs_l = rhs.lanes::<W>();
    let mut res = out.lanes::<W>();
    for i in 0..W {
        if fb[i] > 0. {
            let m = crate::mass::solve_spd3(SymMat3 {
                xx: lxx[i],
                xy: lxy[i],
                xz: lxz[i],
                yy: lyy[i],
                yz: lyz[i],
                zz: lzz[i],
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
        let d = if pass == Pass::Relax {
            solve_anchor_simd::<S, W>(a, b, ra, rb, v * X::splat(s, -1.), active, j.isotropic)
        } else {
            let gap = j.base.read(s) + (b.p - a.p) + (rb - ra);
            solve_anchor_simd::<S, W>(a, b, ra, rb, v + gap * j.rate.read(s), active, j.isotropic)
                * j.scale.read(s)
                - old * j.decay.read(s)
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
    let scale = one / safe(x.max(y));
    let (a, b, d) = (x * scale, c * scale, y * scale);
    let trace = a + d;
    let det = a * d - b * b;
    let full = det.gt(X::splat(s, 8. * f32::EPSILON) * trace * trace);
    let inv = one / safe(det.when(full, trace * trace));
    let off = (-b).when(full, b) * inv;
    let (rx, ty) = (r * scale, t * scale);
    let u = d.when(full, a) * inv * rx + off * ty;
    let v = off * rx + a.when(full, d) * inv * ty;
    let l = (r / safe(x)).when(x.gt(z), z);
    let h = (t / safe(y)).when(y.gt(z), z);
    #[inline(always)]
    fn ge<S: Simd>(a: X<S>, b: X<S>) -> S::Mask {
        a.0.mask_or(a.gt(b), a.eq(b))
    }
    let left = s.mask_and(l.gt(z), ge(c * l, t));
    let right = s.mask_and(h.gt(z), ge(c * h, r));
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
            ge(
                X::splat(s, 16. * f32::EPSILON) * (abs(p) + abs(q) + abs(rhs)),
                abs(p + q - rhs),
            )
        }
        minimum = s.mask_and(
            minimum,
            s.mask_and(residual(a * u, b * v, rx), residual(b * u, d * v, ty)),
        );
    }
    let empty = s.mask_and(ge(z, r), ge(z, t));
    let interior = s.mask_and(ge(u, z), ge(v, z));
    let single = s.mask_or(left, right);
    let use_pair = s.mask_and(
        interior,
        s.mask_or(minimum, s.mask_and(full, s.mask_not(single))),
    );
    // If rank truncation leaves no feasible endpoint, sweep both rows
    // sequentially instead of silently discarding the load.
    let fallback = s.mask_not(s.mask_or(empty, s.mask_or(full, single)));
    let p = l.max(z);
    let q = ((t - c * p) / safe(y)).max(z).when(y.gt(z), z);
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
    inv_mass: X<S>,
    limit: X<S>,
}
impl<S: Simd> Sweep<S> {
    #[inline(always)]
    fn update(&self, v: X<S>, d: X<S>, m: X<S>, old: X<S>, mult: X<S>) -> X<S> {
        let Self {
            h,
            rate,
            sm,
            si,
            inv_mass,
            limit,
        } = *self;
        let z = X::splat(h.0, 0.);
        let one = X::splat(h.0, 1.);

        let spec = d.gt(z);
        let bias = (d / h).when(spec, (d * rate).max(limit));
        let decay = z.when(spec, si) * (m * inv_mass / mult);
        let mass = one.when(spec, sm);
        (old - (one / (mass + decay)) * (mass * m * (v + bias) + decay * old))
            .max(z)
            .when(m.gt(z), z)
            .flush()
    }
    #[inline(always)]
    #[allow(clippy::too_many_arguments)]
    fn row<const W: usize>(
        &self,
        p: &PointColumns<W>,
        gap: &Gap<S>,
        a: &Body<S>,
        b: &Body<S>,
        n: V<S>,
        gamma: X<S>,
        cross: X<S>,
        old: X<S>,
        other: X<S>,
    ) -> (X<S>, X<S>, V<S>, V<S>) {
        let s = self.h.0;
        let z = X::splat(s, 0.);
        let (x, y) = p.arms(s);
        let diag = p.mass.read(s);
        let d = gap.at(x, y);
        let bias = (d / self.h).when(d.gt(z), (d * self.rate).max(self.limit));
        let gamma = z.when(d.gt(z), gamma);
        let rhs = diag * old + cross * other - (n.dot(b.vel(y) - a.vel(x)) + bias);
        (
            (diag + gamma).when(diag.gt(z), z),
            rhs.when(diag.gt(z), z),
            x,
            y,
        )
    }
}
#[inline(always)]
fn friction_limit<S: Simd>(load: X<S>, coefficient: X<S>) -> X<S> {
    let z = X::splat(load.0, 0.);
    (load * coefficient).when(load.gt(z), z)
}
#[inline(always)]
fn plane<S: Simd>(
    u: V<S>,
    v: V<S>,
    old: V<S>,
    speed: V<S>,
    [xx, xy, yy]: [X<S>; 3],
    cap: X<S>,
) -> (V<S>, X<S>) {
    let s = cap.0;
    let z = X::splat(s, 0.);
    let one = X::splat(s, 1.);

    let dx = u.dot(speed);
    let dy = v.dot(speed);
    let x = u.dot(old) - (xx * dx + xy * dy);
    let y = v.dot(old) - (xy * dx + yy * dy);
    let scale = x.max(-x).max(y.max(-y));
    let denom = scale.when(scale.gt(z), one);
    let (sx, sy) = (x / denom, y / denom);
    let len = X(s, s.sqrt((sx * sx + sy * sy).1));
    let limit = cap / len.when(len.gt(z), one);
    let clamp = scale.gt(limit);
    let x = (sx * limit).when(clamp, x).when(cap.gt(z), z);
    let y = (sy * limit).when(clamp, y).when(cap.gt(z), z);
    // Normalize first to avoid overflow in cap^2. A clamped trial uses the
    // entire sliding budget, even if rounding shortens the result by an ulp.
    let positive = cap.gt(z);
    let safe_cap = cap.when(positive, one);
    let (rx, ry) = (x / safe_cap, y / safe_cap);
    let free = (one - (rx * rx + ry * ry)).max(z);
    let rem = X(s, s.sqrt(free.1)).when(s.mask_and(positive, s.mask_not(clamp)), z);
    ((u * x + v * y).flush(), rem)
}
#[cfg_attr(not(debug_assertions), inline(always))]
#[allow(clippy::too_many_arguments)]
fn patch<S: Simd, const W: usize>(
    s: S,
    c: &mut Patch<W>,
    a: &mut Body<S>,
    b: &mut Body<S>,
    pass: Pass,
    h: X<S>,
    cfg: SolverConfig,
    active: &[bool; W],
) {
    let z = X::splat(s, 0.);
    let one = X::splat(s, 1.);
    let four = X::splat(s, 4.);
    let zero = V(z, z, z);
    let n = c.normal.read(s);
    let ra = c.center_ra.read(s);
    let rb = c.center_rb.read(s);
    let tangent = c.tangent.read(s);

    let count = c.max_points;

    let mut lambda = c.points.each_ref().map(
        #[inline(always)]
        |p| p.lambda.read(s),
    );
    let inv_mass = n.dot((a.mass + b.mass).had(n));
    if pass == Pass::Finish {
        if !c.restitution.0.iter().any(|&e| e > 0.0) {
            return;
        }
        let mut sum = z;
        let (mut ta, mut tb) = (zero, zero);
        for (k, &l) in lambda.iter().enumerate().take(count) {
            let (x, y) = c.points[k].arms(s);
            sum = sum + l;
            ta = ta + x.cross(n) * l;
            tb = tb + y.cross(n) * l;
        }
        let wa = a.inertia.mul(ta);
        let wb = b.inertia.mul(tb);
        let k = sum * n.dot((a.mass + b.mass).had(n * sum)) + ta.dot(wa) + tb.dot(wb);
        let linear = sum * n.dot(b.v - a.v) + tb.dot(b.w) - ta.dot(a.w) - k;
        let e = one + c.restitution.read(s);
        let q = e * e * k;
        let alpha = (X::splat(s, -2.) * (e * linear) / q.when(q.gt(z), one)).min(one);
        let delta = (e * alpha - one).max(z).when(
            s.mask_and(
                q.gt(z),
                c.incoming
                    .read(s)
                    .gt(X::splat(s, cfg.restitution_threshold)),
            ),
            z,
        );
        let p = n * (delta * sum);
        a.v = a.v - a.mass.had(p);
        b.v = b.v + b.mass.had(p);
        a.w = a.w - wa * delta;
        b.w = b.w + wb * delta;
        return;
    }
    // Warming a pair uses its combined linear and angular impulses, just as
    // the paired push/relax sweep does. Keep the uniform centre path first.
    let mut uniform = c.balanced.read(s).gt(z);
    let da = a.rotate(n, true);
    let db = b.rotate(n, true);
    let translation = n.dot(b.p - a.p);
    let base = c.base.read(s);
    let gap = Gap {
        translation,
        da,
        db,
        base,
    };
    // Off-centre patches can never take the balanced four-point path.
    // Avoid a second walk over their velocities and gaps in Push and Relax.
    let (mut speed, mut d, mut approach) = (z, z, z);
    if pass == Pass::Warm && !c.any_measure {
        if c.has_balanced {
            for l in &lambda[1..] {
                uniform = s.mask_and(uniform, l.eq(lambda[0]));
            }
        }
    } else if pass == Pass::Warm || c.has_balanced {
        let (x, y) = c.points[0].arms(s);
        speed = n.dot(b.vel(y) - a.vel(x));
        d = gap.at(x, y);
        for (k, &l) in lambda.iter().enumerate().take(count) {
            let (x, y) = c.points[k].arms(s);
            let v = n.dot(b.vel(y) - a.vel(x));
            if pass == Pass::Warm {
                let live = c.count.read(s).gt(X::splat(s, k as f32));
                approach = approach.max((-v).when(live, z));
            } else {
                uniform = s.mask_and(uniform, s.mask_and(v.eq(speed), gap.at(x, y).eq(d)));
            }
            uniform = s.mask_and(uniform, l.eq(lambda[0]));
        }
    }
    // Tails are excluded from the uniform-mode predicate. Mixed batches
    // execute both paths under masks with the same per-lane operation order.
    let all_uniform = !s.any_true(s.mask_and(c.count.read(s).gt(z), s.mask_not(uniform)));
    if pass == Pass::Warm {
        if c.has_balanced {
            impulse(a, b, ra, rb, n * ((four * lambda[0]).when(uniform, z)));
        }
        if !all_uniform {
            let paired = c.paired.read(s).gt(z);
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
                let force = n * sum;
                a.v = a.v - a.mass.had(force);
                b.v = b.v + b.mass.had(force);
                a.w = a.w - a.inertia.mul(moment_a.cross(n));
                b.w = b.w + b.inertia.mul(moment_b.cross(n));
            }
            if s.any_true(s.mask_and(c.count.read(s).gt(z), s.mask_not(paired))) {
                for (k, &l) in lambda.iter().enumerate().take(count) {
                    let (x, y) = c.points[k].arms(s);
                    impulse(a, b, x, y, n * z.when(paired, l));
                }
            }
        }
        // Integrate the cached angular and linear friction impulses together.
        impulse(a, b, ra, rb, tangent);
        if c.resistance {
            let p = if c.has_rolling {
                c.roll.read(s) + n * c.spin.read(s)
            } else {
                n * c.spin.read(s)
            };
            a.w = a.w - a.inertia.mul(p);
            b.w = b.w + b.inertia.mul(p);
        }
        if !c.any_measure {
            return;
        }
        c.record_speed(approach, active);
        return;
    }
    let (rate, sm, si) = if pass == Pass::Push {
        (
            c.soft_bias_rate.read(s),
            c.soft_mass_scale.read(s),
            c.soft_impulse_scale.read(s),
        )
    } else {
        (z, one, z)
    };
    let sweep = Sweep {
        h,
        rate,
        sm,
        si,
        inv_mass,
        limit: X::splat(s, -cfg.max_contact_push_speed),
    };
    let old = four * lambda[0];
    let next = if c.has_balanced {
        sweep.update(
            speed,
            d,
            (one / inv_mass.when(inv_mass.gt(z), one)).when(inv_mass.gt(z), z),
            old,
            four,
        )
    } else {
        z
    };
    if c.has_balanced {
        impulse(a, b, ra, rb, n * (next - old).when(uniform, z));
    }
    let mut load = z;
    let share = next * X::splat(s, 0.25);
    if all_uniform {
        lambda.fill(share);
    } else {
        let paired = c.paired.read(s).gt(z);
        let block = s.mask_and(paired, s.mask_not(uniform));
        if s.any_true(block) {
            let gamma = inv_mass * si * (one / sm.when(sm.gt(z), one));
            for k in [0, 2] {
                let cross = c.coupling[k / 2].read(s);
                // Both rows see the same pre-impulse velocities.
                let (xx, r, x0, y0) = sweep.row(
                    &c.points[k],
                    &gap,
                    a,
                    b,
                    n,
                    gamma,
                    cross,
                    lambda[k],
                    lambda[k + 1],
                );
                let (yy, t, x1, y1) = sweep.row(
                    &c.points[k + 1],
                    &gap,
                    a,
                    b,
                    n,
                    gamma,
                    cross,
                    lambda[k + 1],
                    lambda[k],
                );
                let [l0, l1] = normal_block(s, xx, cross, yy, r, t);
                let u = (l0 - lambda[k]).when(block, z);
                let v = (l1 - lambda[k + 1]).when(block, z);
                let force = n * (u + v);
                a.v = a.v - a.mass.had(force);
                b.v = b.v + b.mass.had(force);
                a.w = a.w - a.inertia.mul((x0 * u + x1 * v).cross(n));
                b.w = b.w + b.inertia.mul((y0 * u + y1 * v).cross(n));
                lambda[k] = l0.when(block, lambda[k]);
                lambda[k + 1] = l1.when(block, lambda[k + 1]);
            }
        }
        let point = s.mask_and(c.count.read(s).gt(z), s.mask_not(paired));
        if s.any_true(point) {
            for (k, l) in lambda.iter_mut().enumerate().take(count) {
                let (x, y) = c.points[k].arms(s);
                let mass = c.points[k].mass.read(s);
                let new = sweep.update(n.dot(b.vel(y) - a.vel(x)), gap.at(x, y), mass, *l, one);
                impulse(a, b, x, y, n * (new - *l).when(point, z));
                *l = new.when(point, *l);
            }
        }
        for l in &mut lambda {
            *l = share.when(uniform, *l);
        }
    }
    for l in lambda {
        load = load + l;
    }
    let values = lambda.map(
        #[inline(always)]
        |l| l.lanes::<W>(),
    );
    let loads = load.lanes::<W>();
    for i in 0..W {
        if active[i] {
            for (k, v) in values.iter().enumerate() {
                c.points[k].lambda.0[i] = v[i];
            }
            c.peak.0[i] = max_f32(c.peak.0[i], loads[i]);
        }
    }
    // Push must retract stale friction before the pose is integrated. Only
    // Relax solves for new friction, using the same combined yield surface.
    let relax = pass == Pass::Relax;
    let spin = c.spin.read(s);
    let u = c.u.read(s);
    let v = c.v.read(s);
    let friction = c.friction.read(s);
    let slide_cap = friction_limit(load, friction);
    let (t, remaining) = plane(
        u,
        v,
        tangent,
        if relax {
            b.vel(rb) - a.vel(ra) - u * c.speed.read(s)
        } else {
            zero
        },
        [
            c.tangent_mass_xx.read(s),
            c.tangent_mass_xy.read(s),
            c.tangent_mass_yy.read(s),
        ],
        slide_cap,
    );
    impulse(a, b, ra, rb, t - tangent);
    if !c.resistance {
        let t = t.lanes::<W>();
        for i in 0..W {
            if active[i] {
                c.tangent.set(i, t[i]);
            }
        }
        return;
    }
    let mut twist_load = z;
    for (k, &l) in lambda.iter().enumerate().take(count) {
        twist_load = twist_load + c.points[k].arm.read(s) * l;
    }
    let cap =
        friction_limit(load, c.twist.read(s)) + remaining * friction_limit(twist_load, friction);
    let trial = if relax {
        spin - c.spin_mass.read(s) * n.dot(b.w - a.w)
    } else {
        spin
    };
    let twist = trial.min(cap).max(-cap).flush();
    let torque = n * (twist - spin);
    a.w = a.w - a.inertia.mul(torque);
    b.w = b.w + b.inertia.mul(torque);
    let t = t.lanes::<W>();
    let twist = twist.lanes::<W>();
    if !c.has_rolling {
        for i in 0..W {
            if active[i] {
                c.tangent.set(i, t[i]);
                c.spin.0[i] = twist[i];
            }
        }
        return;
    }
    let roll = c.roll.read(s);
    let (r, _) = plane(
        u,
        v,
        roll,
        if relax { b.w - a.w } else { zero },
        [
            c.roll_mass_xx.read(s),
            c.roll_mass_xy.read(s),
            c.roll_mass_yy.read(s),
        ],
        friction_limit(load, c.rolling.read(s)),
    );
    a.w = a.w - a.inertia.mul(r - roll);
    b.w = b.w + b.inertia.mul(r - roll);
    let r = r.lanes::<W>();
    for i in 0..W {
        if active[i] {
            c.tangent.set(i, t[i]);
            c.spin.0[i] = twist[i];
            c.roll.set(i, r[i]);
        }
    }
}
#[derive(Clone, Copy, Default)]
struct Budget {
    h: f32,
    steps: u32,
    iters: u32,
    offset: Vec3,
    linear: Vec3,
    angular: Vec3,
    bits: u8,
    kinematic: bool,
}
impl Budget {
    #[inline(always)]
    fn integrate_velocity<P>(&mut self, b: &BodySim3d<P>, v: &mut BodyState3d) {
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
        if w.length() > cap {
            w = w * (cap / w.length());
        }
        let m = b.inertia;
        self.offset = Vec3::ZERO;
        if w != Vec3::ZERO
            && self.bits & 56 == 0
            && m.xx > 0.
            && m.yy > 0.
            && m.zz > 0.
            && (m.xx != m.yy || m.yy != m.zz || m.xy != 0. || m.xz != 0. || m.yz != 0.)
        {
            let q = v.delta_rot * b.rotation;
            let w0 = q.inv_rotate(w);
            let w1 = gyro(m, w0, h);
            self.offset = q.rotate((w0 - w1) * 0.5);
            w = q.rotate(w1);
        }
        v.ang_vel = w.flush_subnormal();
    }

    #[inline(always)]
    fn integrate_position(&self, v: &mut BodyState3d) {
        v.delta_pos += v.lin_vel * self.h;
        let w = v.ang_vel + self.offset;
        let speed = w.length();
        if speed > 1e-20 {
            let dq = Quat::from_axis_angle(
                w * (1. / speed),
                if self.kinematic {
                    speed * self.h
                } else {
                    min_f32(speed * self.h, ::core::f32::consts::FRAC_PI_2)
                },
            );
            v.delta_rot = (dq * v.delta_rot).normalize();
            if self.offset != Vec3::ZERO {
                v.ang_vel = dq.rotate(v.ang_vel).flush_subnormal();
            }
        }
    }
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
            linear: self.s.gravity * b.gravity_scale + product(b.force, rigid.inv_mass),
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
        #[cfg(feature = "articulation")]
        let steps = if self.s.trees.is_empty() {
            steps
        } else {
            self.tree_substeps(dt)?
        };
        let mut r = Budget {
            h: dt / steps as f32,
            linear: self.s.gravity * b.gravity_scale + Vec3::ZERO,
            bits: slot.locked_axes().0,
            kinematic: slot.body_type() == BodyType::Kinematic,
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
    awake: Vec<(BodyId, BodyType)>,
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
    fn refresh<P: WorldPos3>(&mut self, s: &State<P>) -> Res<bool> {
        let awake = &s.sets.awake_set.sims;
        let mut same = ::core::mem::take(&mut self.valid)
            && self.awake.len() == awake.len()
            && self.contacts.len() == s.contacts.pairs.len()
            && self.joints.len() == s.links.len();
        self.awake.truncate(awake.len());
        self.contacts.truncate(s.contacts.pairs.len());
        self.joints.truncate(s.links.len());
        for (i, b) in awake.iter().enumerate() {
            same &= match_entry(&mut self.awake, i, (b.id, s.slot(b.id)?.body_type()));
        }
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
#[derive(Default)]
struct Preparation<P> {
    topology: Topology,
    bodies: Vec<PreparedBody<P>>,
    rotating: Vec<usize>,
    // dt and material settings are constant within a tick. Index by substeps.
    soft: Vec<Option<[Softness; 2]>>,
}
impl<P: WorldPos3> Preparation<P> {
    fn endpoint(&self, slot: BodySlot, sim: &BodySim3d<P>) -> PreparedBody<P> {
        if slot.set_index == SET_AWAKE {
            self.bodies[slot.local_index as usize]
        } else {
            sim.prepared(slot.locked_axes().0, 0)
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
    ra: Triplet<W>,
    rb: Triplet<W>,
    base: Triplet<W>,
    linear: Triplet<W>,
    rate: Column<W>,
    scale: Column<W>,
    decay: Column<W>,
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
    }
}
#[derive(Default)]
struct Mass<const W: usize> {
    linear: Triplet<W>,
    angular: [Column<W>; 6],
}
impl<const W: usize> Mass<W> {
    fn rigid(&self, i: usize, rotation: Quat, state: BodyState3d) -> Rigid {
        let [xx, xy, xz, yy, yz, zz] = self.angular.each_ref().map(|c| c.0[i]);
        Rigid {
            inv_mass: self.linear.get(i),
            inv_i: SymMat3 {
                xx,
                xy,
                xz,
                yy,
                yz,
                zz,
            },
            rotation,
            state,
        }
    }
    fn set(&mut self, i: usize, r: &Rigid) {
        self.linear.set(i, r.inv_mass);
        let m = r.inv_i;
        for (c, v) in self
            .angular
            .iter_mut()
            .zip([m.xx, m.xy, m.xz, m.yy, m.yz, m.zz])
        {
            c.0[i] = v;
        }
    }
}
#[derive(Default)]
struct Patches<const W: usize> {
    first: Patch<W>,
    extra: Vec<Patch<W>>,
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
            (z, -one, z)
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
        if self.kind != Kind::Distance && !(warm && self.kind == Kind::Fixed) {
            for i in 0..W {
                if active[i] {
                    qa[i] = (x[i].delta_rot * self.a[i]) * self.joint[i].frame.local_rot_a;
                    let qb = (y[i].delta_rot * self.b[i]) * self.joint[i].frame.local_rot_b;
                    err[i] = angular_error(qa[i], qb);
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
                    let dt = h.lanes::<W>();
                    let mut live = [1.; W];
                    for i in 0..W {
                        if active[i] && lengths[i] <= 1e-8 {
                            let (l, u) = bounds(i);
                            if l != 0. {
                                normals[i] = ((x[i].delta_rot * self.a[i])
                                    * self.joint[i].frame.local_rot_a)
                                    .rotate(Vec3::X);
                            } else if u <= 0. || speeds[i].length() * dt[i] <= u {
                                live[i] = 0.;
                                normals[i] = Vec3::ZERO;
                            } else {
                                normals[i] = speeds[i].normalize_or_zero();
                            }
                        }
                    }
                    enabled = X::load::<W>(s, |i| live[i]).gt(z);
                    n = V::load::<W>(s, |i| normals[i]);
                }
                let lower = min.when(min.gt(z), lo);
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
                if warm {
                    enabled = s.mask_and(enabled, s.mask_not(inside));
                } else {
                    enabled = s.mask_and(
                        enabled,
                        s.mask_or(s.mask_not(inside), s.mask_or(hit_lower, hit_upper)),
                    );
                }
                let lower_side = s.mask_or(below, s.mask_and(inside, hit_lower));
                lo = lo.when(s.mask_or(fixed, s.mask_not(lower_side)), z);
                hi = hi.when(s.mask_or(fixed, lower_side), z);
                target = ((-dl).when(hit_lower, -du) / h).when(inside, z);
                (n, z.when(inside, dl.when(s.mask_or(fixed, below), du)))
            } else {
                let e = [Vec3::Y, Vec3::Z][axis];
                let normals = from_fn::<_, W, _>(|i| {
                    qa[i].rotate(if angular {
                        crate::joint::log_gradient(err[i], e)
                    } else {
                        e
                    })
                });
                let n = V::load::<W>(s, |i| normals[i]);
                (
                    n,
                    if angular {
                        X::load::<W>(s, |i| err[i].dot(e))
                    } else {
                        gap.dot(n)
                    },
                )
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
}
#[derive(Default)]
struct Storage<const W: usize, D> {
    active: usize,
    items: Vec<Batch<W, D>>,
    len: usize,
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
    fn refresh_mass<P: WorldPos3>(
        &mut self,
        prep: &Preparation<P>,
        scheduler: &dyn TaskScheduler,
        minimum: usize,
    ) -> Res {
        let chunk = self.mass_chunk(minimum);
        for_each_dense_chunk(
            &mut self.items[..self.len],
            chunk,
            TaskKind::SolverGang,
            scheduler,
            |_, batches| {
                for batch in batches {
                    for i in 0..batch.len {
                        let update = |m: &mut Mass<W>, id: u32| {
                            if is_dynamic_state(id) {
                                let r = prep.bodies[decode_state_index(id)].rigid;
                                let changed =
                                    m.rigid(i, Quat::IDENTITY, Default::default()).inv_i != r.inv_i;
                                if changed {
                                    m.set(i, &r);
                                }
                                (r, changed)
                            } else {
                                (m.rigid(i, Quat::IDENTITY, Default::default()), false)
                            }
                        };
                        let (a, ca) = update(&mut batch.a, batch.states.0[i]);
                        let (b, cb) = update(&mut batch.b, batch.states.1[i]);
                        if !ca && !cb {
                            continue;
                        }
                        match batch.data.view() {
                            View::Contact(p) => {
                                for patch in ::core::iter::once(&mut p.first).chain(&mut p.extra) {
                                    patch.refresh_mass(i, &a, &b);
                                }
                            }
                            View::Joint(j) => {
                                if matches!(
                                    j.joint[i].kind,
                                    JointKind3d::Fixed
                                        | JointKind3d::Prismatic(..)
                                        | JointKind3d::Motor(..)
                                ) {
                                    j.joint[i].angular_mass =
                                        crate::mass::solve_spd3(a.inv_i + b.inv_i);
                                }
                            }
                            View::Spherical(j) => j.isotropic = false,
                        }
                    }
                }
            },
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
    fn write_warm(&self, i: usize, w: &mut Warm) -> bool {
        w.lambda = from_fn(|k| self.points[k].lambda.0[i]);
        w.slide = self.tangent.get(i);
        w.spin = self.spin.0[i];
        w.roll = self.roll.get(i);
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
                .any(|(_, ty)| *ty != BodyType::Dynamic)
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
        macro_rules! prepare {
            ($storage:ident) => {
                for batch in &mut self.$storage.items[..self.$storage.len] {
                    batch.prepare::<P, false>(s, broad, budget, prep, false)?;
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
            batch.run(s, &mut a, &mut b, self.pass, self.step, self.iter, self.cfg);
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
struct Pack<const W: usize> {
    islands: IslandGroupPlan<W>,
    reverse: Vec<Writeback>,
    planned: bool,
    contacts: Storage<W, Patches<W>>,
    spherical: Storage<W, Anchors<W>>,
    joints: Storage<W, Joints<W>>,

    indices: Vec<([u32; W], [u32; W])>,
    stages: [Stage; 33],
    runs: Vec<Run>,
}
impl<const W: usize> Default for Pack<W> {
    fn default() -> Self {
        Self {
            islands: Default::default(),
            planned: false,
            reverse: Vec::new(),
            contacts: Default::default(),
            spherical: Default::default(),
            joints: Default::default(),

            indices: Vec::new(),
            stages: [Stage::default(); 33],
            runs: Vec::new(),
        }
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
    ) {
        let enabled = |r: Rate| step < r.steps && iter < r.iters;
        if self.uniform && !enabled(self.rate[0]) {
            return;
        }
        let mut active = [false; W];
        for (i, lane) in active.iter_mut().enumerate() {
            *lane = i < self.len && !self.invalid[i] && (self.uniform || enabled(self.rate[i]));
        }
        // Rate is lane-local, including extra sweeps and substeps. Sample
        // exactly once per substep across global, overflow and island batches.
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
                if pass == Pass::Relax && j.anchors.peaks.any {
                    for i in 0..self.len {
                        let peak = &mut j.anchors.peaks.lanes[i];
                        if peak.enabled && active[i] && final_relax(i) {
                            let reaction = j.joint[i].reaction(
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
                    j.joint[i].solve(&mut a, &mut b, self.h.0[i], phase);
                    if final_relax(i) {
                        let joint = &mut j.joint[i];
                        joint.advance_phase(&a, &b);
                        let peak = &mut j.anchors.peaks.lanes[i];
                        if peak.enabled {
                            peak.record(
                                joint.reaction(joint.linear, a.orientation(), b.orientation()),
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
        if pass == Pass::Finish && !self.bounce {
            return;
        }
        let pose = pass == Pass::Push
            || D::KIND == Kind::Spherical
            || (D::KIND == Kind::Contact && pass == Pass::Relax);
        let mut a = Body::gather(s, &self.a, x, pose);
        let mut b = Body::gather(s, &self.b, y, pose);
        match self.data.view() {
            View::Spherical(j) => {
                if cold {
                    for (i, &enabled) in active.iter().enumerate() {
                        if enabled {
                            j.linear.set(i, Vec3::ZERO);
                        }
                    }
                }
                spherical(s, j, &mut a, &mut b, pass, &active);
                if pass == Pass::Relax && j.peaks.any {
                    for (i, &live) in active.iter().take(self.len).enumerate() {
                        let peak = &mut j.peaks.lanes[i];
                        if peak.enabled && live && final_relax(i) {
                            peak.record((j.linear.get(i).length(), 0.), self.h.0[i]);
                        }
                    }
                }
            }
            View::Contact(p) => {
                for c in ::core::iter::once(&mut p.first).chain(&mut p.extra) {
                    if cold {
                        for i in 0..self.len {
                            if !active[i] {
                                continue;
                            }
                            c.tangent.set(i, Vec3::ZERO);
                            c.roll.set(i, Vec3::ZERO);
                            c.spin.0[i] = 0.;
                            for p in &mut c.points {
                                p.lambda.0[i] = 0.;
                            }
                        }
                        if c.any_measure {
                            let n = c.normal.read(s);
                            let z = X::splat(s, 0.);
                            let mut speed = z;
                            for (k, p) in c.points.iter().take(c.max_points).enumerate() {
                                let (ra, rb) = p.arms(s);
                                let live = c.count.read(s).gt(X::splat(s, k as f32));
                                speed = speed.max((-n.dot(b.vel(rb) - a.vel(ra))).when(live, z));
                            }
                            c.record_speed(speed, &active);
                        }
                    }
                    patch(s, c, &mut a, &mut b, pass, self.h.read(s), cfg, &active);
                    // Rolling drag and the contact-plane impulse share angular DOFs.
                    // Refine this coupled system locally before releasing the batch.
                    if pass == Pass::Relax && c.has_rolling {
                        let refine =
                            from_fn(|i| active[i] && c.rolling.0[i] > 0. && c.count.0[i] > 1.);
                        if refine.iter().any(|&x| x) {
                            a.scatter(x, &active);
                            b.scatter(y, &active);
                            for _ in 0..3 {
                                patch(s, c, &mut a, &mut b, pass, self.h.read(s), cfg, &refine);
                            }
                            a.scatter(x, &refine);
                            b.scatter(y, &refine);
                            a = Body::gather(s, &self.a, x, pose);
                            b = Body::gather(s, &self.b, y, pose);
                        }
                    }
                }
            }
            View::Joint(_) => return,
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
        if let View::Contact(p) = batch.data.view() {
            p.first.reset(batch.len);
            p.extra.clear();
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
            let (a, b) = (pa.rigid, pb.rigid);
            batch.a.set(i, &a);
            batch.b.set(i, &b);
            let base = pb.com.sub_to_f32(pa.com);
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
                    joint.linear = l.cache.linear;
                    joint.angular = l.cache.angular;
                    joint.rows = l.cache.rows;
                }
                joint.phase = l.cache.phase;
                if let JointKind3d::Pulley(p) = d.kind {
                    joint.spans = [
                        pa.com.to_dvec3().sub_to_f32(p.ground_anchor_a),
                        pb.com.to_dvec3().sub_to_f32(p.ground_anchor_b),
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
            let friction = sha.sqrt_friction * shb.sqrt_friction;
            let ground = sa.body_type() != BodyType::Dynamic || sb.body_type() != BodyType::Dynamic;
            let soft = prep.soft[rate.steps as usize].ok_or(BAD)?[ground as usize];
            // A mesh may promote from one to eight patches at the next tick.
            if (da.shape.is_concave() || db.shape.is_concave())
                && let View::Contact(data) = batch.data.view()
            {
                reserve(&mut data.extra, 7)?;
            }
            for (t, w) in s.contacts.warm(p).iter().enumerate() {
                let m = broad.manifold(p.start + t);
                let shapes = (da.shape.baked(), db.shape.baked());
                let cap = matches!(
                    shapes,
                    (Shape3d::Cylinder(_), _) | (_, Shape3d::Cylinder(_))
                );
                let corners = matches!(shapes, (Shape3d::Box(_), Shape3d::Box(_)))
                    || m.points[0].feature_id == FeatureId3d::new(1, 0x7f, 0xf0, false);
                let mut c = Contact {
                    normal: m.normal,
                    measure: da.enable_hit_events || db.enable_hit_events,
                    friction,
                    restitution: max_f32(da.restitution, db.restitution),
                    rolling: max_f32(da.rolling_resistance, db.rolling_resistance),
                    twist: max_f32(da.twist_resistance, db.twist_resistance),
                    speed: da.tangent_speed - db.tangent_speed,
                    paired: m.point_count == 4
                        && (cap
                            || corners
                                && m.points.iter().enumerate().all(|(i, p)| {
                                    p.feature_id.0 & 0xffff00ff == 0x100f0 + i as u32
                                })),
                    count: m.point_count as usize,
                    tangent: w.slide,
                    roll: w.roll,
                    spin: w.spin,
                    ..Default::default()
                };
                if CUSTOM {
                    let edit = broad.modified(p.start + t);
                    c.friction = edit.friction;
                    c.speed = edit.tangent_velocity;
                    c.restitution = edit.restitution;
                }
                finite(c.friction.is_finite() && c.speed.is_finite())?;
                let local = |d: &ShapeDesc3d, x: Vec3, center: Vec3| {
                    d.local_transform.p + d.local_transform.q.rotate(x) - center
                };
                for (l, v) in m.points().iter().enumerate() {
                    c.points[l].local = [
                        local(da, v.local_anchor_a, ba.center),
                        local(db, v.local_anchor_b, bb.center),
                    ];
                    c.points[l].lambda = w.lambda[l];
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
                c.prepare(&a, &b, base, soft);
                batch.bounce |= c.restitution > 0.;
                if let View::Contact(p) = batch.data.view() {
                    if t == 0 {
                        p.first.pack(i, &c);
                    } else {
                        if p.extra.len() < t {
                            p.extra.push(Default::default());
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
    fn build<P: WorldPos3>(
        &mut self,
        s: &State<P>,
        graph: &ConstraintGraph,
        broad: &Broad,
        budget: &[Budget],
        scheduler: &dyn TaskScheduler,
        prep: &Preparation<P>,
    ) -> Res {
        let rebuild = !self.planned;
        if rebuild {
            self.indices.clear();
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
                let start = self.indices.len();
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
                            offset: self.indices.len() - start,
                        });
                    }
                    let run = self.runs.last_mut().ok_or(BAD)?;
                    run.count += 1;
                    run.end = end;
                    fresh = false;
                    if new {
                        self.indices.push(([0; W], [0; W]));
                    }
                }
                self.stages[idx] = Stage {
                    start,
                    end: self.indices.len(),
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
        }
        macro_rules! fill {
            ($storage:ident,$kind:ident) => {{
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
                            batch.error = prepare(batch, s, broad, budget, prep, rebuild).err();
                        }
                    },
                )?;
                if let Some(err) = batches.iter().find_map(|b| b.error) {
                    return Err(err);
                }
                if rebuild {
                    for r in self.runs.iter().filter(|r| r.kind.storage() == Kind::$kind) {
                        let start = self.stages[r.stage].start + r.offset;
                        for (indices, batch) in self.indices[start..]
                            .iter_mut()
                            .zip(&batches[r.first..r.end])
                        {
                            *indices = batch.states;
                        }
                    }
                }
            }};
        }
        fill!(contacts, Contact);
        fill!(spherical, Spherical);
        fill!(joints, Joint);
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
        if parallel {
            let batches = &self.contacts.items[..self.contacts.len];
            for_each_dense_pair(
                &mut s.contacts.pairs,
                &mut self.reverse,
                64,
                TaskKind::SolverGang,
                scheduler,
                |_, pairs, map| {
                    for (p, slot) in pairs.iter_mut().zip(map) {
                        if slot.batch != usize::MAX {
                            slot.valid = p
                                .inline_warm_mut()
                                .map(|w| batches[slot.batch].data.first.write_warm(slot.lane, w));
                        }
                    }
                },
            )?;
        }
        self.contacts
            .store(s, events, if parallel { &self.reverse } else { &[] })?;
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
                        speed = max_f32(speed, data.first.approach.0[i]);
                    } else {
                        for (w, c) in s
                            .contacts
                            .warm_mut(k)
                            .iter_mut()
                            .zip(::core::iter::once(&data.first).chain(&data.extra))
                        {
                            valid &= c.write_warm(i, w);
                            peak = max_f32(peak, c.peak.0[i]);
                            speed = max_f32(speed, c.approach.0[i]);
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
                        && speed > s.config.restitution_threshold
                        && (s
                            .shape(s.contacts.pairs[k].shapes[0])?
                            .data()
                            .enable_hit_events
                            || s.shape(s.contacts.pairs[k].shapes[1])?
                                .data()
                                .enable_hit_events)
                    {
                        s.contacts.pairs[k].event(
                            events,
                            ContactEventKind::Hit {
                                normal_impulse: peak,
                                approach_speed: speed,
                            },
                        );
                    }
                } else {
                    let (cache, peak) = match b.data.view() {
                        View::Spherical(j) => (
                            Cache {
                                linear: j.linear.get(i),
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
struct Kernel<'a, const W: usize, D, const PASS: u8> {
    view: DisjointColorSlice<'a, BodyState3d, Batch<W, D>, W>,
    step: u32,
    iter: u32,
    cfg: SolverConfig,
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
            } else {
                Pass::Finish
            };
            self.view.for_each_batch(
                #[inline(always)]
                |batch, x, y| batch.run(simd, x, y, pass, self.step, self.iter, self.cfg),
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
                            },
                        )
                    };
                }
                match pass {
                    Pass::Warm => apply!(Warm),
                    Pass::Push => apply!(Push),
                    Pass::Relax => apply!(Relax),
                    Pass::Finish => apply!(Finish),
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
            batch.run(simd, &mut a, &mut b, pass, step, iter, cfg);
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
    events: &'a mut StepEvents,
    log: &'a mut DeterminismLog,
    scheduler: &'a dyn TaskScheduler,
}
impl<P: WorldPos3> Context<'_, P> {
    fn run<const W: usize>(self, level: SimdLevel, pack: &mut Pack<W>) -> Res {
        // Select once before entering substep and iteration loops. The rigid-only
        // specialization contains no custom constraint calls or runtime checks.
        #[cfg(feature = "articulation")]
        if !self.s.trees.is_empty() {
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
        if !CUSTOM && !TREES && self.tracks.offsets.is_empty() && self.prepared.rotating.is_empty()
        {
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
        )?;
        let awake = &mut s.sets.awake_set;
        let read = self.read;
        read.resize(awake.states.len() + 1, Default::default());
        let mut verified: [Option<VerifiedColorPairs<'_, W>>; 33] = from_fn(|_| None);
        for (v, t) in verified.iter_mut().zip(pack.stages) {
            if !t.overflow && t.end > t.start {
                *v = Some(self.proof.verify_into_batch_view(
                    awake.states.len(),
                    read.len(),
                    &pack.indices[t.start..t.end],
                )?);
            }
        }
        let steps = self.budget.iter().map(|r| r.steps).max().unwrap_or(0);
        let iters = self.budget.iter().map(|r| r.iters).max().unwrap_or(1);
        #[cfg(feature = "articulation")]
        let (steps, iters) = if TREES {
            (s.trees.steps, iters.max(1 + cfg.extra_solver_iterations))
        } else {
            (steps, iters)
        };
        self.profile.mark(4);
        let epoch = s.tick + 1;
        for step in 0..steps {
            #[cfg(feature = "articulation")]
            if TREES {
                if step != 0 {
                    s.refresh_link_passage()?;
                    s.tree_rows(self.policy, false)?;
                }
                s.prepare_trees(self.graph)?;
            }
            let awake = &mut s.sets.awake_set;
            let mut run = |contacts: &mut Storage<W, Patches<W>>,
                           spherical: &mut Storage<W, Anchors<W>>,
                           joints: &mut Storage<W, Joints<W>>,
                           states: &mut [BodyState3d],
                           read: &[BodyState3d],
                           pass: Pass,
                           iter: u32|
             -> Res {
                // Scalar blocks execute serially in the matching overflow stage.
                let mut dynamic_done = false;
                let mut custom = |states: &mut [BodyState3d], ground| {
                    s.custom.run(
                        states,
                        &awake.sims,
                        s.tick,
                        step,
                        iter,
                        match pass {
                            Pass::Warm => custom::Stage::Warm,
                            Pass::Push => custom::Stage::Push,
                            Pass::Relax => custom::Stage::Relax,
                            Pass::Finish => custom::Stage::Store,
                        },
                        cfg.enable_warm_starting,
                        ground,
                    )
                };
                #[cfg(feature = "articulation")]
                let mut cursor = 0;
                #[cfg(feature = "articulation")]
                let mut tree_pass = |states: &mut [BodyState3d], stage| -> Res {
                    if TREES && matches!(pass, Pass::Warm | Pass::Push) {
                        s.trees
                            .run_until(&mut cursor, stage, states, cfg, pass == Pass::Warm)?;
                    }
                    Ok(())
                };
                for r in &pack.runs {
                    #[cfg(feature = "articulation")]
                    tree_pass(states, r.stage)?;
                    if CUSTOM
                        && !dynamic_done
                        && r.stage > baryx_core::disjoint::DYNAMIC_COLOR_COUNT
                    {
                        custom(states, false)?;
                        dynamic_done = true;
                    }

                    if pass == Pass::Warm && !cfg.enable_warm_starting {
                        continue;
                    }
                    if pass == Pass::Finish
                        && (r.kind != Kind::Contact
                            || !contacts.items[r.first..r.end].iter().any(|c| c.bounce))
                    {
                        continue;
                    }
                    let t = pack.stages[r.stage];
                    let start = t.start + r.offset;
                    let len = r.end - r.first;
                    let indices = &pack.indices[start..start + len];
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
                if CUSTOM {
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
            if cfg.enable_warm_starting || CUSTOM || TREES {
                run(
                    &mut pack.contacts,
                    &mut pack.spherical,
                    &mut pack.joints,
                    &mut awake.states,
                    read,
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
                    Pass::Push,
                    i,
                )?;
            }
            for_each_dense_indexed(
                &mut awake.states,
                self.budget,
                &mut read[1..],
                TaskKind::SolverGang,
                self.scheduler,
                |_, states, budgets, mirror| {
                    for ((v, r), out) in states.iter_mut().zip(budgets).zip(mirror) {
                        if step >= r.steps {
                            continue;
                        }
                        r.integrate_position(v);
                        if r.kinematic {
                            *out = *v;
                        }
                    }
                },
            )?;
            let has_anisotropic = !self.prepared.rotating.is_empty();
            if has_anisotropic {
                for &i in &self.prepared.rotating {
                    let r = &mut self.budget[i];
                    if step >= r.steps {
                        continue;
                    }
                    let b = &awake.sims[i];
                    let inv_i = b.world_inv_i(r.bits, awake.states[i].delta_rot * b.rotation);
                    self.prepared.bodies[i].rigid.inv_i = inv_i;
                    r.angular = inv_i.mul_vec3(b.torque);
                }
                pack.contacts.refresh_mass(
                    self.prepared,
                    self.scheduler,
                    cfg.min_parallel_color_constraints,
                )?;
                pack.spherical.refresh_mass(
                    self.prepared,
                    self.scheduler,
                    cfg.min_parallel_color_constraints,
                )?;
                pack.joints.refresh_mass(
                    self.prepared,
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
            for i in 0..iters {
                run(
                    &mut pack.contacts,
                    &mut pack.spherical,
                    &mut pack.joints,
                    &mut awake.states,
                    read,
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
                Pass::Finish,
                0,
            )?;
            #[cfg(feature = "articulation")]
            if TREES {
                s.trees.finish(self.events)?;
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
            self.s.tree_rows(policy, true)?;
            self.wake_tree_contacts()?;
            self.preflight_trees(dt)?;
        }
        let s = &mut self.s;
        let cfg = s.config;
        #[cfg(feature = "articulation")]
        let cfg = if s.trees.is_empty() {
            cfg
        } else {
            SolverConfig {
                extra_substeps: s.trees.steps - cfg.substeps,
                ..cfg
            }
        };
        let g = &mut self.islands;
        let graph = &mut self.solver.graph;
        let topology = &mut self.solver.prepared.topology;
        // Custom blocks and articulated rows can reserve colors independently
        // of rigid endpoints. Rebuild throughout those epochs and on exit.
        let cacheable = s.custom.is_empty();
        #[cfg(feature = "articulation")]
        let cacheable = cacheable && s.trees.is_empty();
        let reuse = topology.refresh(s)? && cacheable && !self.broad.relink;
        if !reuse {
            self.solver.w4.islands.built = false;
            self.solver.w8.islands.built = false;
            self.solver.w4.planned = false;
            self.solver.w8.planned = false;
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
            g.split_one_island(edges());
            self.profile.splits += 1;
        }
        // Splits replay surviving edges internally. New endpoints, wake,
        // restore and new constraints require a fresh ordered linking pass.
        self.profile.links = 0;
        if ::core::mem::take(&mut self.broad.relink) {
            for (a, b) in edges() {
                self.profile.links += 1;
                g.link_bodies(a, b);
            }
        }
        for b in &s.sets.awake_set.sims {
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
        for b in &s.sets.awake_set.sims {
            request(b.id, b.steps, b.iters);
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
            if a.set_index >= SET_DISABLED || b.set_index >= SET_DISABLED {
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
        self.solver.budget.clear();
        let prep = &mut self.solver.prepared;
        prep.bodies.clear();
        prep.rotating.clear();
        prep.soft.fill(None);
        let tracks = &mut self.solver.tracks;
        tracks.offsets.clear();
        tracks.parts.clear();
        tracks.bullets = false;
        tracks.samples.clear();
        tracks.kinematic = false;

        for (i, b) in s.sets.awake_set.sims.iter().enumerate() {
            let slot = s.slot(b.id)?;
            let bits = slot.locked_axes().0;
            let kinematic = slot.body_type() == BodyType::Kinematic;
            let (_, _, x, y) = g
                .island_of(b.id.index)
                .and_then(|id| g.state(id))
                .unwrap_or((true, 0., cfg.extra_substeps, cfg.extra_solver_iterations));
            let steps = x + cfg.substeps;
            let encoded = if kinematic {
                slot.local_index + 1
            } else {
                encode_dynamic_state(slot.local_index)
            };
            if b.rotating_inertia(bits) {
                prep.rotating.push(i);
            }
            let body = b.prepared(bits, encoded);
            let r = body.rigid;
            prep.bodies.push(body);
            let h = dt / steps as f32;
            if prep.soft.len() <= steps as usize {
                prep.soft.resize(steps as usize + 1, None);
            }
            prep.soft[steps as usize].get_or_insert_with(|| contact_softness(cfg, h));
            self.solver.budget.push(Budget {
                h,
                steps,
                iters: y + 1,
                offset: Vec3::ZERO,
                linear: s.gravity * b.gravity_scale + product(b.force, r.inv_mass),
                angular: r.inv_i.mul_vec3(b.torque),
                bits,
                kinematic,
            });
            if let Some((p, q)) = b.target
                && kinematic
            {
                let v = &mut s.sets.awake_set.states[i];
                (v.lin_vel, v.ang_vel) = target_velocity(b, p, q, dt);
            }
        }
        // Only continuous scenes need per-substep trajectories. The ordinary
        // rigid solver does no additional work in its body integration loop.
        for &id in &s.continuous {
            let slot = s.slot(id)?;
            let v = s.state(slot);
            if slot.body_type() == BodyType::Kinematic {
                tracks.kinematic |= v.lin_vel != Vec3::ZERO || v.ang_vel != Vec3::ZERO;
            } else {
                tracks.bullets = true;
            }
        }
        if tracks.kinematic || tracks.bullets {
            for (i, budget) in self.solver.budget.iter().enumerate() {
                let mut parts = 1;
                if budget.kinematic {
                    let angle = s.sets.awake_set.states[i].ang_vel.length() * budget.h;
                    finite(angle.is_finite())?;
                    // Bound work and memory even for pathological host velocities.
                    while angle > ::core::f32::consts::FRAC_PI_2 * parts as f32 {
                        if parts >= 4096 {
                            return Err(PhysicsError::CapacityExceeded);
                        }
                        parts *= 2;
                    }
                }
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
