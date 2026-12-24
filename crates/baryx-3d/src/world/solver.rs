use super::*;
use crate::joint::{Joint, Phase, angular_error};
use ::core::array::from_fn;
use ::core::ops::{Add, Div, Mul, Neg, Sub};
#[derive(Clone, Copy, Default)]
struct Point {
    local: [Vec3; 2],
    ra: Vec3,
    rb: Vec3,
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
    /// Dynamic contact frequency in Hz. Static contacts request twice this value.
    pub hertz: f32,
    /// Damping ratio.
    pub zeta: f32,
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

impl Contact {
    pub(crate) fn prepare(
        &mut self,
        a: &Rigid,
        b: &Rigid,
        h: f32,
        base: Vec3,
        config: SolverConfig,
        static_contact: bool,
    ) {
        let n = self.normal;
        self.base = n.dot(base);
        self.soft = if static_contact {
            Softness::from_hertz_zeta_with_cap(
                self.hertz * config.static_hertz_multiplier,
                self.zeta,
                h,
                0.25,
            )
        } else {
            Softness::from_hertz_zeta(self.hertz, self.zeta, h)
        };
        let mut sum = 0.0;
        let mut ra = Vec3::ZERO;
        let mut rb = Vec3::ZERO;
        for p in &mut self.points[..self.count] {
            p.ra = a.rotation.rotate(p.local[0]);
            p.rb = b.rotation.rotate(p.local[1]);
            p.mass = inv(n.dot(response(a, b, p.ra, p.rb, n)));
            if p.mass == 0. {
                p.lambda = 0.;
            }
            let gap = self.base + n.dot(p.rb - p.ra);
            // Continuous positive tail avoids a discontinuity when the last point lifts off.
            let weight = 1.0 / (1.0 + max_f32(0.0, gap) * 1000.0);
            sum += weight;
            ra += p.ra * weight;
            rb += p.rb * weight;
        }
        if self.paired {
            let linear = n.dot(product(n, a.inv_mass + b.inv_mass));
            for (k, [p, q]) in self.points.as_chunks::<2>().0.iter().enumerate() {
                self.coupling[k] = linear
                    + p.ra.cross(n).dot(a.inv_i.mul_vec3(q.ra.cross(n)))
                    + p.rb.cross(n).dot(b.inv_i.mul_vec3(q.rb.cross(n)));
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
        // Preserve the extrusion axis exactly for planar motion. Conveyor speed
        // is defined in the default basis, so keep that basis for conveyors.
        (self.u, self.v) = if n.z == 0. && self.speed == 0. {
            (Vec3::new(n.y, -n.x, 0.), -Vec3::Z)
        } else {
            build_orthonormal_basis(n)
        };
        self.tangent_mass = plane_mass(self.u, self.v, |x| response(a, b, ra, rb, x));
        let k = a.inv_i + b.inv_i;
        if self.rolling > 0. || self.roll != Vec3::ZERO {
            self.roll_mass = plane_mass(self.u, self.v, |x| k.mul_vec3(x));
        }
        self.spin_mass = inv(n.dot(k.mul_vec3(n)));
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
    fn pack(&mut self, i: usize, c: &Contact) {
        self.friction.0[i] = c.friction;
        self.restitution.0[i] = c.restitution;
        self.speed.0[i] = c.speed;
        self.base.0[i] = c.base;
        self.rolling.0[i] = c.rolling;
        self.twist.0[i] = c.twist;
        self.spin.0[i] = c.spin;
        self.spin_mass.0[i] = c.spin_mass;
        self.balanced.0[i] = if c.balanced { 1. } else { 0. };
        self.paired.0[i] = if c.paired { 1. } else { 0. };
        for (col, v) in self.coupling.iter_mut().zip(c.coupling) {
            col.0[i] = v;
        }
        self.count.0[i] = c.count as f32;
        self.max_points = self.max_points.max(c.count);
        self.has_balanced |= c.balanced;
        let measure = c.measure || c.restitution > 0.;
        self.measure.0[i] = if measure { 1. } else { 0. };
        self.any_measure |= measure;
        self.resistance |= c.rolling != 0. || c.twist != 0. || c.spin != 0. || c.roll != Vec3::ZERO;
        self.soft_bias_rate.0[i] = c.soft.bias_rate;
        self.soft_mass_scale.0[i] = c.soft.mass_scale;
        self.soft_impulse_scale.0[i] = c.soft.impulse_scale;
        self.tangent_mass_xx.0[i] = c.tangent_mass.xx;
        self.tangent_mass_xy.0[i] = c.tangent_mass.xy;
        self.tangent_mass_yy.0[i] = c.tangent_mass.yy;
        self.roll_mass_xx.0[i] = c.roll_mass.xx;
        self.roll_mass_xy.0[i] = c.roll_mass.xy;
        self.roll_mass_yy.0[i] = c.roll_mass.yy;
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
            // Paired rows consume K, point rows consume its inverse. Form
            // the same reciprocal as the lab once, outside the substep loop.
            p.mass.0[i] = if c.paired { inv(v.mass) } else { v.mass };
            p.lambda.0[i] = v.lambda;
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
fn spherical<S: Simd, const W: usize>(
    s: S,
    j: &mut Anchors<W>,
    a: &mut Body<S>,
    b: &mut Body<S>,
    pass: Pass,
    active: &[bool; W],
) {
    let ra = j.ra.read(s);
    let rb = j.rb.read(s);
    let old = j.linear.read(s);
    let p = if pass == Pass::Warm {
        old
    } else {
        let v = b.vel(rb) - a.vel(ra);
        let [xx, xy, xz, yy, yz, zz] = j.mass.map(|x| x.read(s));
        let m = M(V(xx, xy, xz), V(xy, yy, yz), V(xz, yz, zz));
        let d = if pass == Pass::Relax {
            m.mul(v) * X::splat(s, -1.)
        } else {
            let gap = j.base.read(s) + (b.p - a.p) + (b.rotate(rb, false) - a.rotate(ra, false));
            m.mul(v + gap * j.rate.read(s)) * j.scale.read(s) - old * j.decay.read(s)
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
    let safe = |v: X<S>| v.when(v.gt(z), one);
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
    let ge = |a: X<S>, b: X<S>| s.mask_or(a.gt(b), a.eq(b));
    let left = s.mask_and(l.gt(z), ge(c * l, t));
    let right = s.mask_and(h.gt(z), ge(c * h, r));
    let both = s.mask_and(left, right);
    let mut minimum = s.mask_and(both, s.mask_and(c.gt(z), s.mask_not(full)));
    if s.any_true(minimum) {
        // A rank-truncated candidate must still satisfy both active equations.
        let residual = |p: X<S>, q: X<S>, rhs: X<S>| {
            let abs = |v: X<S>| v.max(-v);
            ge(
                X::splat(s, 16. * f32::EPSILON) * (abs(p) + abs(q) + abs(rhs)),
                abs(p + q - rhs),
            )
        };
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
    [
        z.when(empty, u.when(use_pair, l.when(left, z))).flush(),
        z.when(
            empty,
            v.when(use_pair, h.when(s.mask_and(right, s.mask_not(left)), z)),
        )
        .flush(),
    ]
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
    let arm = |k: usize| (c.points[k].ra.read(s), c.points[k].rb.read(s));
    let mut lambda = from_fn::<_, 4, _>(|k| c.points[k].lambda.read(s));
    let inv_mass = n.dot((a.mass + b.mass).had(n));
    if pass == Pass::Finish {
        if !c.restitution.0.iter().any(|&e| e > 0.0) {
            return;
        }
        let mut sum = z;
        let (mut ta, mut tb) = (zero, zero);
        for (k, &l) in lambda.iter().enumerate().take(count) {
            let (x, y) = arm(k);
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
    let gap = |x: V<S>, y: V<S>| translation + (db.dot(y) - da.dot(x)) + base;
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
        let (x, y) = arm(0);
        speed = n.dot(b.vel(y) - a.vel(x));
        d = gap(x, y);
        for (k, &l) in lambda.iter().enumerate().take(count) {
            let (x, y) = arm(k);
            let v = n.dot(b.vel(y) - a.vel(x));
            if pass == Pass::Warm {
                let live = c.count.read(s).gt(X::splat(s, k as f32));
                approach = approach.max((-v).when(live, z));
            } else {
                uniform = s.mask_and(uniform, s.mask_and(v.eq(speed), gap(x, y).eq(d)));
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
                    let (x, y) = arm(k);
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
                    let (x, y) = arm(k);
                    impulse(a, b, x, y, n * z.when(paired, l));
                }
            }
        }
        // Integrate the cached angular and linear friction impulses together.
        impulse(a, b, ra, rb, tangent);
        if c.resistance {
            let p = c.roll.read(s) + n * c.spin.read(s);
            a.w = a.w - a.inertia.mul(p);
            b.w = b.w + b.inertia.mul(p);
        }
        if !c.any_measure {
            return;
        }
        let inc = approach.lanes::<W>();
        for i in 0..W {
            if active[i] && c.measure.0[i] != 0. {
                c.incoming.0[i] = inc[i];
                c.approach.0[i] = max_f32(c.approach.0[i], inc[i]);
            }
        }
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
    let update = |v: X<S>, d: X<S>, m: X<S>, old: X<S>, mult: X<S>| {
        let spec = d.gt(z);
        let bias = (d / h).when(
            spec,
            (d * rate).max(X::splat(s, -cfg.max_contact_push_speed)),
        );
        let decay = z.when(spec, si) * (m * inv_mass / mult);
        let mass = one.when(spec, sm);
        (old - (one / (mass + decay)) * (mass * m * (v + bias) + decay * old))
            .max(z)
            .when(m.gt(z), z)
            .flush()
    };
    let old = four * lambda[0];
    let next = if c.has_balanced {
        update(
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
                let row = |i: usize, other: X<S>| {
                    let (x, y) = arm(i);
                    let diag = c.points[i].mass.read(s);
                    let d = gap(x, y);
                    let bias = (d / h).when(
                        d.gt(z),
                        (d * rate).max(X::splat(s, -cfg.max_contact_push_speed)),
                    );
                    let gamma = z.when(d.gt(z), gamma);
                    let rhs =
                        diag * lambda[i] + cross * other - (n.dot(b.vel(y) - a.vel(x)) + bias);
                    (
                        (diag + gamma).when(diag.gt(z), z),
                        rhs.when(diag.gt(z), z),
                        x,
                        y,
                    )
                };
                let (xx, r, x0, y0) = row(k, lambda[k + 1]);
                let (yy, t, x1, y1) = row(k + 1, lambda[k]);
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
                let (x, y) = arm(k);
                let mass = c.points[k].mass.read(s);
                let new = update(n.dot(b.vel(y) - a.vel(x)), gap(x, y), mass, *l, one);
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
    let values = lambda.map(|l| l.lanes::<W>());
    let loads = load.lanes::<W>();
    for i in 0..W {
        if active[i] {
            for (k, v) in values.iter().enumerate() {
                c.points[k].lambda.0[i] = v[i];
            }
            c.peak.0[i] = max_f32(c.peak.0[i], loads[i]);
        }
    }
    if pass != Pass::Relax {
        return;
    }
    let roll = c.roll.read(s);
    let spin = c.spin.read(s);
    let u = c.u.read(s);
    let v = c.v.read(s);
    let plane = |old: V<S>, speed: V<S>, [xx, xy, yy]: [X<S>; 3], cap: X<S>| {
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
        let component = |v: X<S>, unit: X<S>| (unit * limit).when(clamp, v).when(cap.gt(z), z);
        (u * component(x, sx) + v * component(y, sy)).flush()
    };
    let budget = |coefficient: X<S>| (load * coefficient).when(load.gt(z), z);
    let t = plane(
        tangent,
        b.vel(rb) - a.vel(ra) - u * c.speed.read(s),
        [
            c.tangent_mass_xx.read(s),
            c.tangent_mass_xy.read(s),
            c.tangent_mass_yy.read(s),
        ],
        budget(c.friction.read(s)),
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
    let cap = budget(c.twist.read(s));
    let twist = (spin - c.spin_mass.read(s) * n.dot(b.w - a.w))
        .min(cap)
        .max(-cap)
        .flush();
    let torque = n * (twist - spin);
    a.w = a.w - a.inertia.mul(torque);
    b.w = b.w + b.inertia.mul(torque);
    let r = plane(
        roll,
        b.w - a.w,
        [
            c.roll_mass_xx.read(s),
            c.roll_mass_xy.read(s),
            c.roll_mass_yy.read(s),
        ],
        budget(c.rolling.read(s)),
    );
    a.w = a.w - a.inertia.mul(r - roll);
    b.w = b.w + b.inertia.mul(r - roll);
    let t = t.lanes::<W>();
    let r = r.lanes::<W>();
    let twist = twist.lanes::<W>();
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

#[derive(Default)]
pub(super) struct Scratch {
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
    Joint,
}
// Mutually exclusive prepared data. The high-volume spherical path keeps
// only the coupled mass block, lever arms, bias and three impulse columns.
#[derive(Default)]
struct Anchors<const W: usize> {
    ra: Triplet<W>,
    rb: Triplet<W>,
    base: Triplet<W>,
    linear: Triplet<W>,
    mass: [Column<W>; 6],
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
        let m = j.mass;
        for (c, v) in self
            .mass
            .iter_mut()
            .zip([m.xx, m.xy, m.xz, m.yy, m.yz, m.zz])
        {
            c.0[i] = v;
        }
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
    joint: [Joint; W],
    a: [Quat; W],
    b: [Quat; W],
}
impl<const W: usize> Default for Joints<W> {
    fn default() -> Self {
        Self {
            joint: [Joint::default(); W],
            a: [Quat::IDENTITY; W],
            b: [Quat::IDENTITY; W],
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
struct Pack<const W: usize> {
    prepare_proof: DisjointVerifier,
    contacts: Storage<W, Patches<W>>,
    spherical: Storage<W, Anchors<W>>,
    joints: Storage<W, Joints<W>>,
    dummy: Vec<([u32; W], [u32; W])>,
    indices: Vec<([u32; W], [u32; W])>,
    stages: [Stage; 33],
    runs: Vec<Run>,
}
impl<const W: usize> Default for Pack<W> {
    fn default() -> Self {
        Self {
            prepare_proof: Default::default(),
            contacts: Default::default(),
            spherical: Default::default(),
            joints: Default::default(),
            dummy: Vec::new(),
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
        let active = if self.uniform {
            if !enabled(self.rate[0]) {
                return;
            }
            from_fn(|i| i < self.len)
        } else {
            from_fn(|i| i < self.len && enabled(self.rate[i]))
        };
        if let View::Joint(j) = self.data.view() {
            let phase = match pass {
                Pass::Push => Phase::Push,
                Pass::Relax => Phase::Relax,
                Pass::Warm => Phase::Warm,
                _ => return,
            };
            for i in 0..self.len {
                if active[i] && !self.invalid[i] {
                    let mut a = self.a.rigid(i, j.a[i], x[i]);
                    let mut b = self.b.rigid(i, j.b[i], y[i]);
                    j.joint[i].solve(&mut a, &mut b, self.h.0[i], phase);
                    x[i] = a.state;
                    y[i] = b.state;
                }
            }
            return;
        }
        if pass == Pass::Finish && !self.bounce {
            return;
        }
        let pose = pass == Pass::Push || (D::KIND == Kind::Contact && pass == Pass::Relax);
        let mut a = Body::gather(s, &self.a, x, pose);
        let mut b = Body::gather(s, &self.b, y, pose);
        match self.data.view() {
            View::Spherical(j) => spherical(s, j, &mut a, &mut b, pass, &active),
            View::Contact(p) => {
                for c in ::core::iter::once(&mut p.first).chain(&mut p.extra) {
                    patch(s, c, &mut a, &mut b, pass, self.h.read(s), cfg, &active);
                    // Rolling drag and the contact-plane impulse share angular DOFs.
                    // Refine this coupled system locally before releasing the batch.
                    if pass == Pass::Relax && c.resistance {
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
    ) -> Res {
        let batch = self;
        let kind = D::KIND;
        batch.states = ([0; W], [0; W]);
        batch.invalid.fill(false);
        batch.uniform = true;
        batch.bounce = false;
        if let View::Contact(p) = batch.data.view() {
            p.first = Default::default();
            p.extra.clear();
        }
        for i in 0..batch.len {
            let k = batch.ids[i];
            let [a, b] = if kind == Kind::Contact {
                s.contacts.pairs[k].bodies
            } else {
                let d = s.links[k].desc;
                [d.body_a, d.body_b]
            };
            let sa = s.slot(a)?;
            let sb = s.slot(b)?;
            let ba = s.sim(sa);
            let bb = s.sim(sb);
            let encode = |s: BodySlot| {
                if s.body_type() == BodyType::Dynamic {
                    encode_dynamic_state(s.local_index)
                } else if s.set_index == SET_AWAKE {
                    s.local_index + 1
                } else {
                    0
                }
            };
            batch.states.0[i] = encode(sa);
            batch.states.1[i] = encode(sb);
            let a = ba.rigid(sa.locked_axes().0);
            let b = bb.rigid(sb.locked_axes().0);
            batch.a.set(i, &a);
            batch.b.set(i, &b);
            let base = bb.com().sub_to_f32(ba.com());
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
                joint.prepare(base, &a, &b, rate.h);
                if !joint.ra.length_squared().is_finite()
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
                        j.joint[i] = joint;
                        j.a[i] = a.rotation;
                        j.b[i] = b.rotation;
                    }
                    View::Spherical(j) => j.set(i, &joint),
                    _ => return Err(BAD),
                }
                continue;
            }
            let p = &s.contacts.pairs[k];
            let da = s.shape(p.shapes[0])?.data();
            let db = s.shape(p.shapes[1])?.data();
            // A mesh may promote from one to eight patches at the next tick.
            if (da.shape.is_concave() || db.shape.is_concave())
                && let View::Contact(data) = batch.data.view()
            {
                reserve(&mut data.extra, 7)?;
            }
            for (t, w) in s.contacts.warm(p).iter().enumerate() {
                let m = broad.manifold(p.start + t);
                let mut c = Contact {
                    normal: m.normal,
                    measure: da.enable_hit_events || db.enable_hit_events,
                    friction: sqrt_f32(da.friction) * sqrt_f32(db.friction),
                    restitution: max_f32(da.restitution, db.restitution),
                    rolling: max_f32(da.rolling_resistance, db.rolling_resistance),
                    twist: max_f32(da.twist_resistance, db.twist_resistance),
                    speed: da.tangent_speed - db.tangent_speed,
                    hertz: s.config.contact_hertz,
                    zeta: s.config.contact_damping_ratio,
                    paired: m.point_count == 4
                        && (matches!(
                            (da.shape.baked(), db.shape.baked()),
                            (Shape3d::Box(_), Shape3d::Box(_))
                        ) || m.points[0].feature_id == FeatureId3d::new(1, 0x7f, 0xf0, false))
                        && m.points
                            .iter()
                            .enumerate()
                            .all(|(i, p)| p.feature_id.0 & 0xffff00ff == 0x100f0 + i as u32),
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
                c.prepare(
                    &a,
                    &b,
                    rate.h,
                    base,
                    s.config,
                    sa.body_type() == BodyType::Static || sb.body_type() == BodyType::Static,
                );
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
    ) -> Res {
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
            for (kind, k) in bucket
                .contacts
                .iter()
                .chain(bucket.mesh_contacts.iter().map(|p| &p.0))
                .map(|&i| (Kind::Contact, i as usize))
                .chain(bucket.joints.iter().map(|&i| {
                    (
                        if matches!(s.links[i as usize].desc.kind, JointKind3d::Spherical) {
                            Kind::Spherical
                        } else {
                            Kind::Joint
                        },
                        i as usize,
                    )
                }))
            {
                // Keep contiguous runs in graph order, including mixed serial overflow.
                let next = fresh || self.runs.last().is_none_or(|r| r.kind != kind);
                let new =
                    next || overflow || self.runs.last().is_some_and(|r| r.count.is_multiple_of(W));
                let end = match kind {
                    Kind::Contact => self.contacts.push(k, new),
                    Kind::Spherical => self.spherical.push(k, new),
                    Kind::Joint => self.joints.push(k, new),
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
        self.dummy.resize(self.indices.len(), ([0; W], [0; W]));
        macro_rules! fill {
            ($storage:ident,$kind:ident) => {{
                let batches = &mut self.$storage.items[..self.$storage.len];
                Self::prepare(
                    batches,
                    s,
                    broad,
                    budget,
                    scheduler,
                    &mut self.prepare_proof,
                    &self.dummy[..batches.len()],
                    self.$storage.active,
                )?;
                for r in self.runs.iter().filter(|r| r.kind == Kind::$kind) {
                    let start = self.stages[r.stage].start + r.offset;
                    for (indices, batch) in self.indices[start..]
                        .iter_mut()
                        .zip(&batches[r.first..r.end])
                    {
                        if let Some(err) = batch.error {
                            return Err(err);
                        }
                        *indices = batch.states;
                    }
                }
            }};
        }
        fill!(contacts, Contact);
        fill!(spherical, Spherical);
        fill!(joints, Joint);
        Ok(())
    }
    #[allow(clippy::too_many_arguments)]
    fn prepare<P: WorldPos3, D: Rows<W>>(
        batches: &mut [Batch<W, D>],
        s: &State<P>,
        broad: &Broad,
        budget: &[Budget],
        scheduler: &dyn TaskScheduler,
        proof: &mut DisjointVerifier,
        indices: &[([u32; W], [u32; W])],
        active: usize,
    ) -> Res {
        // Preparation only reads the world. No dynamic state may be scattered
        // until every batch has computed its endpoint indices and Jacobians.
        let prepare = if !broad.modified_contacts {
            Batch::<W, D>::prepare::<P, false>
        } else {
            Batch::<W, D>::prepare::<P, true>
        };
        run_disjoint_color_stage(
            &mut [],
            &[()],
            indices,
            batches,
            active,
            proof,
            scheduler,
            s.config.min_parallel_color_constraints,
            |mut chunk| {
                chunk.for_each_batch(|batch, _, _| {
                    batch.error = prepare(batch, s, broad, budget).err();
                })
            },
        )?;
        Ok(())
    }
    fn store<P: WorldPos3>(&mut self, s: &mut State<P>, events: &mut StepEvents) -> Res {
        self.contacts.store(s, events)?;
        self.spherical.store(s, events)?;
        self.joints.store(s, events)
    }
}
impl<const W: usize, D: Rows<W>> Storage<W, D> {
    fn store<P: WorldPos3>(&mut self, s: &mut State<P>, events: &mut StepEvents) -> Res {
        for b in &mut self.items[..self.len] {
            for i in 0..b.len {
                let k = b.ids[i];
                if let View::Contact(data) = b.data.view() {
                    let mut peak = 0.;
                    let mut speed = 0.;
                    let mut valid = true;
                    for (w, c) in s
                        .contacts
                        .warm_mut(k)
                        .iter_mut()
                        .zip(::core::iter::once(&data.first).chain(&data.extra))
                    {
                        w.lambda = from_fn(|k| c.points[k].lambda.0[i]);
                        w.slide = c.tangent.get(i);
                        w.spin = c.spin.0[i];
                        w.roll = c.roll.get(i);
                        valid &= w.lambda.iter().all(|v| v.is_finite())
                            && w.slide.is_finite()
                            && w.roll.is_finite()
                            && w.spin.is_finite();
                        peak = max_f32(peak, c.peak.0[i]);
                        speed = max_f32(speed, c.approach.0[i]);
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
                    let cache = match b.data.view() {
                        View::Spherical(j) => Cache {
                            linear: j.linear.get(i),
                            ..Default::default()
                        },
                        View::Joint(joints) => {
                            let j = joints.joint[i];
                            Cache {
                                linear: j.linear,
                                angular: j.angular,
                                rows: j.rows,
                            }
                        }
                        _ => return Err(BAD),
                    };
                    let d = s.links[k].desc;
                    if b.invalid[i]
                        || !cache.linear.is_finite()
                        || !cache.angular.is_finite()
                        || !cache.rows.iter().all(|v| v.is_finite())
                    {
                        s.links[k].cache = Default::default();
                        quarantine_pair(s, [d.body_a, d.body_b])?;
                    } else {
                        s.links[k].cache = cache;
                    }
                }
            }
        }
        Ok(())
    }
}
// A worker callback is a fresh codegen boundary. Re-enter the selected
// target-feature context here so the whole arithmetic kernel can inline.
struct Kernel<'a, const W: usize, D> {
    view: DisjointColorSlice<'a, BodyState3d, Batch<W, D>, W>,
    pass: Pass,
    step: u32,
    iter: u32,
    cfg: SolverConfig,
}
impl<const W: usize, D: Rows<W>> SimdDispatch for Kernel<'_, W, D> {
    type Output = ();
    #[inline(always)]
    fn call<S: Simd>(mut self, simd: S) {
        if W == S::LANES {
            // Specialize the worker loop, keeping the pass test outside the
            // gather/scatter loop so dead fields and inactive rows disappear.
            macro_rules! apply {
                ($pass:expr) => {
                    self.view.for_each_batch(
                        #[inline(always)]
                        |batch, x, y| batch.run(simd, x, y, $pass, self.step, self.iter, self.cfg),
                    )
                };
            }
            match self.pass {
                Pass::Warm => apply!(Pass::Warm),
                Pass::Push => apply!(Pass::Push),
                Pass::Relax => apply!(Pass::Relax),
                Pass::Finish => apply!(Pass::Finish),
            }
        }
    }
}
struct Task<'a, S, const W: usize> {
    simd: S,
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
impl<S: Simd, const W: usize> Task<'_, S, W> {
    fn execute<D: Rows<W>>(self, batches: &mut [Batch<W, D>]) -> Res {
        let Self {
            simd,
            states,
            read,
            indices,
            proof,
            pass,
            step,
            iter,
            cfg,
            scheduler,
            count,
        } = self;
        if let Some(v) = proof {
            return run_verified_color_stage(
                states,
                read,
                &v,
                batches,
                count,
                scheduler,
                cfg.min_parallel_color_constraints,
                |view| {
                    dispatch_simd(
                        S::LEVEL,
                        Kernel {
                            view,
                            pass,
                            step,
                            iter,
                            cfg,
                        },
                    )
                },
            );
        }
        for (batch, (x, y)) in batches.iter_mut().zip(indices) {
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
struct Solve<'a, P> {
    profile: &'a mut StepProfile3d,
    s: &'a mut State<P>,
    scratch: &'a mut Scratch,
    broad: &'a Broad,
    events: &'a mut StepEvents,
    log: &'a mut DeterminismLog,
    scheduler: &'a dyn TaskScheduler,
    #[cfg(feature = "articulation")]
    policy: trees::Policy<'a>,
}
impl<P: WorldPos3> SimdDispatch for Solve<'_, P> {
    type Output = Res;
    fn call<S: Simd>(self, simd: S) -> Res {
        let Scratch {
            tracks,
            graph,
            proof,
            budget,
            read,
            w4,
            w8,
        } = self.scratch;
        let ctx = Context {
            #[cfg(feature = "articulation")]
            policy: self.policy,
            tracks,
            profile: self.profile,
            s: self.s,
            graph,
            proof,
            budget,
            read,
            broad: self.broad,
            events: self.events,
            log: self.log,
            scheduler: self.scheduler,
        };
        if S::LANES == 8 {
            ctx.run(simd, w8)
        } else {
            ctx.run(simd, w4)
        }
    }
}
struct Context<'a, P> {
    #[cfg(feature = "articulation")]
    policy: trees::Policy<'a>,
    tracks: &'a mut Tracks,
    profile: &'a mut StepProfile3d,
    s: &'a mut State<P>,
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
    fn run<S: Simd, const W: usize>(self, simd: S, pack: &mut Pack<W>) -> Res {
        // Select once before entering substep and iteration loops. The rigid-only
        // specialization contains no custom constraint calls or runtime checks.
        #[cfg(feature = "articulation")]
        if !self.s.trees.is_empty() {
            return self.run_stages::<S, W, true, true>(simd, pack);
        }
        if self.s.custom.is_empty() {
            self.run_stages::<S, W, false, false>(simd, pack)
        } else {
            self.run_stages::<S, W, true, false>(simd, pack)
        }
    }
    fn run_stages<S: Simd, const W: usize, const CUSTOM: bool, const TREES: bool>(
        self,
        simd: S,
        pack: &mut Pack<W>,
    ) -> Res {
        let s = self.s;
        let cfg = s.config;
        pack.build(s, self.graph, self.broad, self.budget, self.scheduler)?;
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
            let mut run = |states: &mut [BodyState3d],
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

                    if pass == Pass::Finish
                        && (r.kind != Kind::Contact
                            || !pack.contacts.items[r.first..r.end].iter().any(|c| c.bounce))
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
                        simd,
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
                        Kind::Contact => task.execute(&mut pack.contacts.items[r.first..r.end]),
                        Kind::Spherical => task.execute(&mut pack.spherical.items[r.first..r.end]),
                        Kind::Joint => task.execute(&mut pack.joints.items[r.first..r.end]),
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
            for (i, ((b, v), r)) in awake
                .sims
                .iter()
                .zip(&mut awake.states)
                .zip(self.budget.iter_mut())
                .enumerate()
            {
                if step >= r.steps {
                    continue;
                }
                if r.kinematic {
                    read[i + 1] = *v;
                    continue;
                }
                r.integrate_velocity(b, v);
            }
            run(&mut awake.states, read, Pass::Warm, 0)?;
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
                run(&mut awake.states, read, Pass::Push, i)?;
            }
            for (i, (v, r)) in awake.states.iter_mut().zip(self.budget.iter()).enumerate() {
                if step >= r.steps {
                    continue;
                }
                r.integrate_position(v);
                if r.kinematic {
                    read[i + 1] = *v;
                }
            }
            for (i, &offset) in self.tracks.offsets.iter().enumerate() {
                if step < self.budget[i].steps {
                    let v = awake.states[i];
                    self.tracks.samples[offset + step as usize] = (v.delta_pos, v.delta_rot);
                }
            }
            for i in 0..iters {
                run(&mut awake.states, read, Pass::Relax, i)?;
            }
            run(&mut awake.states, read, Pass::Finish, 0)?;
            #[cfg(feature = "articulation")]
            if TREES {
                s.trees.finish(self.events)?;
            }
        }
        self.profile.mark(5);
        pack.store(s, self.events)?;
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
        graph.clear_for_awake_set(s.sets.awake_set.sims.len());
        let edges = || {
            s.contacts
                .pairs
                .iter()
                // Sensor transitions share island lifetime, but receive no rows.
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
            self.profile.links = s.contacts.pairs.len() + s.links.len();
            for (a, b) in edges() {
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
        for (k, p) in s.contacts.pairs.iter().enumerate() {
            if p.sensor.is_some() {
                continue;
            }
            let (ids, n) = owners(s.slot(p.bodies[0])?, s.slot(p.bodies[1])?);
            if n == 0 {
                continue;
            }
            if p.count > 1
                || s.shape(p.shapes[0])?.data().shape.is_concave()
                || s.shape(p.shapes[1])?.data().shape.is_concave()
            {
                graph.add_mesh_contact(k as u32, p.count, &ids.map(SolverOwner::Rigid)[..n]);
            } else {
                graph.add_contact(k as u32, &ids[..n]);
            }
        }
        for (k, l) in s.links.iter().enumerate() {
            let d = l.desc;
            let a = s.slot(d.body_a)?;
            let b = s.slot(d.body_b)?;
            if a.set_index >= SET_DISABLED || b.set_index >= SET_DISABLED {
                continue;
            }
            let (ids, n) = owners(a, b);
            if n > 0 {
                graph.add_joint(k as u32, &ids[..n]);
                for id in [d.body_a, d.body_b] {
                    request(id, d.extra_substeps, d.extra_solver_iterations);
                }
            }
        }
        if !s.custom.is_empty() {
            let mut blocks = ::core::mem::take(&mut s.custom);
            let result = blocks.prepare(s, graph, g, dt);
            s.custom = blocks;
            result?;
        }
        graph.sort_mesh_contacts();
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
        let tracks = &mut self.solver.tracks;
        tracks.offsets.clear();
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
            let r = b.rigid(bits);
            self.solver.budget.push(Budget {
                h: dt / steps as f32,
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
            for budget in &self.solver.budget {
                tracks.offsets.push(tracks.samples.len());
                tracks.samples.resize(
                    tracks.samples.len() + budget.steps as usize,
                    (Vec3::ZERO, Quat::IDENTITY),
                );
            }
        }
        let overflow = graph.dynamic_overflow();
        self.profile.overflow = overflow.contacts.len() + overflow.mesh_contacts.len();
        self.profile.mark(3);
        let result = dispatch_simd(
            SimdLevel::resolve(solver_mode(cfg.simd_mode)),
            Solve {
                #[cfg(feature = "articulation")]
                policy,
                profile: &mut self.profile,
                s,
                scratch: &mut self.solver,
                broad: &self.broad,
                events: &mut self.events,
                log: &mut self.log,
                scheduler,
            },
        );
        result?;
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
    samples: Vec<(Vec3, Quat)>,
    pub kinematic: bool,
}
impl Scratch {
    pub fn path(&self, i: usize) -> &[(Vec3, Quat)] {
        if let Some(&start) = self.tracks.offsets.get(i) {
            &self.tracks.samples[start..start + self.budget[i].steps as usize]
        } else {
            &[]
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn static_and_dynamic_nyquist_caps() {
        let cfg = SolverConfig::default();
        let h = 1. / 240.;
        let dynamic = Rigid {
            inv_mass: Vec3::splat(1.),
            ..Default::default()
        };
        let mut c = Contact {
            hertz: cfg.contact_hertz,
            zeta: cfg.contact_damping_ratio,
            normal: Vec3::Y,
            count: 1,
            ..Default::default()
        };
        c.prepare(&dynamic, &dynamic, h, Vec3::ZERO, cfg, false);
        let soft = c.soft;
        assert_eq!(
            soft,
            Softness::from_hertz_zeta_with_cap(c.hertz, c.zeta, h, 0.125)
        );
        c.prepare(&Rigid::default(), &dynamic, h, Vec3::ZERO, cfg, false);
        assert_eq!(c.soft, soft);
        c.prepare(&Rigid::default(), &dynamic, h, Vec3::ZERO, cfg, true);
        assert_eq!(
            c.soft,
            Softness::from_hertz_zeta_with_cap(c.hertz * 2., c.zeta, h, 0.25)
        );
        assert_ne!(soft, c.soft);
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
