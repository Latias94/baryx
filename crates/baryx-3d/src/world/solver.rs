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
    balanced: bool,
}
fn plane_mass(u: Vec3, v: Vec3, k: impl Fn(Vec3) -> Vec3) -> SymMat2 {
    let x = k(u);
    let y = k(v);
    SymMat2 {
        xx: u.dot(x),
        xy: v.dot(x),
        yy: v.dot(y),
    }
    .inverse_or_zero()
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
    ) {
        let n = self.normal;
        self.base = n.dot(base);
        let factor = if a.inv_mass == Vec3::ZERO || b.inv_mass == Vec3::ZERO {
            config.static_hertz_multiplier
        } else {
            1.0
        };
        self.soft = Softness::from_hertz_zeta(self.hertz * factor, self.zeta, h);
        let mut sum = 0.0;
        let mut ra = Vec3::ZERO;
        let mut rb = Vec3::ZERO;
        for p in &mut self.points[..self.count] {
            p.ra = a.rotation.rotate(p.local[0]);
            p.rb = b.rotation.rotate(p.local[1]);
            p.mass = inv(n.dot(response(a, b, p.ra, p.rb, n)));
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
        (self.u, self.v) = build_orthonormal_basis(n);
        self.tangent_mass = plane_mass(self.u, self.v, |x| response(a, b, ra, rb, x));
        let k = a.inv_i + b.inv_i;
        self.roll_mass = plane_mass(self.u, self.v, |x| k.mul_vec3(x));
        self.spin_mass = inv(n.dot(k.mul_vec3(n)));
        self.tangent = project(self.tangent, n);
        self.roll = project(self.roll, n);
        self.balanced = self.count == 4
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
    count: Column<W>,
    max_points: usize,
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
        self.count.0[i] = c.count as f32;
        self.max_points = self.max_points.max(c.count);
        self.has_balanced |= c.balanced;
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
            p.mass.0[i] = v.mass;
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
    Slide,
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
#[allow(clippy::too_many_arguments)]
#[cfg_attr(not(debug_assertions), inline(always))]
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

    if pass == Pass::Slide {
        impulse(a, b, ra, rb, tangent);
        if !c.resistance {
            return;
        }
        let p = c.roll.read(s) + n * c.spin.read(s);
        a.w = a.w - a.inertia.mul(p);
        b.w = b.w + b.inertia.mul(p);
        return;
    }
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
    let mut uniform = c.balanced.read(s).gt(z);
    let da = a.rotate(n, true);
    let db = b.rotate(n, true);
    let translation = n.dot(b.p - a.p);
    let base = c.base.read(s);
    let gap = |x: V<S>, y: V<S>| translation + (db.dot(y) - da.dot(x)) + base;
    // Off-centre patches can never take the balanced four-point path.
    // Avoid a second walk over their velocities and gaps in Push and Relax.
    let (mut speed, mut d, mut approach) = (z, z, z);
    if pass == Pass::Warm || c.has_balanced {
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
        impulse(a, b, ra, rb, n * ((four * lambda[0]).when(uniform, z)));
        if !all_uniform {
            for (k, &l) in lambda.iter().enumerate().take(count) {
                let (x, y) = arm(k);
                impulse(a, b, x, y, n * z.when(uniform, l));
            }
        }
        let inc = approach.lanes::<W>();
        for i in 0..W {
            if active[i] {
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
            .flush()
    };
    let old = four * lambda[0];
    let next = update(
        speed,
        d,
        one / inv_mass.when(inv_mass.gt(z), one),
        old,
        four,
    );
    impulse(a, b, ra, rb, n * (next - old).when(uniform, z));
    let mut load = z;
    if all_uniform {
        lambda.fill(next * X::splat(s, 0.25));
        for l in lambda {
            load = load + l;
        }
    } else {
        for (k, l) in lambda.iter_mut().enumerate().take(count) {
            let (x, y) = arm(k);
            let mass = c.points[k].mass.read(s);
            let new = update(n.dot(b.vel(y) - a.vel(x)), gap(x, y), mass, *l, one);
            impulse(a, b, x, y, n * z.when(uniform, new - *l));
            *l = (next * X::splat(s, 0.25)).when(uniform, new);
            load = load + *l;
        }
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
        let len = X(s, s.sqrt((x * x + y * y).1));
        let k = (cap / len.when(len.gt(z), one)).when(len.gt(cap), one);
        (u * (x * k) + v * (y * k)).flush()
    };
    let t = plane(
        tangent,
        b.vel(rb) - a.vel(ra) - u * c.speed.read(s),
        [
            c.tangent_mass_xx.read(s),
            c.tangent_mass_xy.read(s),
            c.tangent_mass_yy.read(s),
        ],
        load * c.friction.read(s),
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
    let cap = load * c.twist.read(s);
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
        load * c.rolling.read(s),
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
#[derive(Default)]
pub(super) struct Scratch {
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
#[derive(Clone, Copy, Default)]
struct Terms {
    inv_mass: Vec3,
    inv_i: SymMat3,
    rotation: Quat,
}
impl Terms {
    fn rigid(self, state: BodyState3d) -> Rigid {
        Rigid {
            inv_mass: self.inv_mass,
            inv_i: self.inv_i,
            rotation: self.rotation,
            state,
        }
    }
}
impl From<Rigid> for Terms {
    fn from(r: Rigid) -> Self {
        Self {
            inv_mass: r.inv_mass,
            inv_i: r.inv_i,
            rotation: r.rotation,
        }
    }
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
    a: [Terms; W],
    b: [Terms; W],
}
impl<const W: usize> Default for Joints<W> {
    fn default() -> Self {
        Self {
            joint: [Joint::default(); W],
            a: [Terms::default(); W],
            b: [Terms::default(); W],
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
    items: Vec<Batch<W, D>>,
    len: usize,
}
impl<const W: usize, D: Rows<W>> Storage<W, D> {
    fn push(&mut self, id: usize, new: bool) -> usize {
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
                if active[i] {
                    let mut a = j.a[i].rigid(x[i]);
                    let mut b = j.b[i].rigid(y[i]);
                    j.joint[i].solve(&mut a, &mut b, self.h.0[i], phase);
                    x[i] = a.state;
                    y[i] = b.state;
                }
            }
            return;
        }
        if pass == Pass::Finish
            && let View::Contact(p) = self.data.view()
        {
            let mut a = V::load::<W>(s, |i| x[i].delta_pos);
            let mut b = V::load::<W>(s, |i| y[i].delta_pos);
            for c in ::core::iter::once(&p.first).chain(&p.extra) {
                let t = c.tangent.read(s) * self.h.read(s);
                a = a - self.a.linear.read(s).had(t);
                b = b + self.b.linear.read(s).had(t);
            }
            let a = a.lanes::<W>();
            let b = b.lanes::<W>();
            for i in 0..self.len {
                if active[i] {
                    x[i].delta_pos = a[i];
                    y[i].delta_pos = b[i];
                }
            }
            if !self.bounce {
                return;
            }
        }
        let pose = pass == Pass::Push || (D::KIND == Kind::Contact && pass == Pass::Relax);
        let mut a = Body::gather(s, &self.a, x, pose);
        let mut b = Body::gather(s, &self.b, y, pose);
        match self.data.view() {
            View::Spherical(j) => spherical(s, j, &mut a, &mut b, pass, &active),
            View::Contact(p) => {
                for c in ::core::iter::once(&mut p.first).chain(&mut p.extra) {
                    patch(s, c, &mut a, &mut b, pass, self.h.read(s), cfg, &active);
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
    fn prepare<P: WorldPos3>(&mut self, s: &State<P>, broad: &Broad, budget: &[Budget]) -> Res {
        let batch = self;
        let kind = D::KIND;
        batch.states = ([0; W], [0; W]);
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
                match batch.data.view() {
                    View::Joint(j) => {
                        j.joint[i] = joint;
                        j.a[i] = a.into();
                        j.b[i] = b.into();
                    }
                    View::Spherical(j) => j.set(i, &joint),
                    _ => return Err(BAD),
                }
                continue;
            }
            let p = &s.contacts.pairs[k];
            let da = s.shape(p.shapes[0])?.data();
            let db = s.shape(p.shapes[1])?.data();
            for (t, w) in s.contacts.warm(p).iter().enumerate() {
                let m = broad.manifold(p.start + t);
                let mut c = Contact {
                    normal: m.normal,
                    friction: sqrt_f32(da.friction * db.friction),
                    restitution: max_f32(da.restitution, db.restitution),
                    rolling: max_f32(da.rolling_resistance, db.rolling_resistance),
                    twist: max_f32(da.twist_resistance, db.twist_resistance),
                    speed: da.tangent_speed - db.tangent_speed,
                    hertz: s.config.contact_hertz,
                    zeta: s.config.contact_damping_ratio,
                    count: m.point_count as usize,
                    tangent: w.slide,
                    roll: w.roll,
                    spin: w.spin,
                    ..Default::default()
                };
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
                c.prepare(&a, &b, rate.h, base, s.config);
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
        self.spherical.len = 0;
        self.joints.len = 0;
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
    fn prepare<P: WorldPos3, D: Rows<W>>(
        batches: &mut [Batch<W, D>],
        s: &State<P>,
        broad: &Broad,
        budget: &[Budget],
        scheduler: &dyn TaskScheduler,
        proof: &mut DisjointVerifier,
        indices: &[([u32; W], [u32; W])],
    ) -> Res {
        let len = batches.len();
        // Preparation only reads the world. No dynamic state may be scattered
        // until every batch has computed its endpoint indices and Jacobians.
        run_disjoint_color_stage(
            &mut [],
            &[()],
            indices,
            batches,
            len * W,
            proof,
            scheduler,
            s.config.min_parallel_color_constraints,
            |mut chunk| {
                chunk.for_each_batch(|batch, _, _| {
                    batch.error = batch.prepare(s, broad, budget).err();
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
                    let p = s.contacts.pairs[k];
                    let mut peak = 0.;
                    let mut speed = 0.;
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
                        peak = max_f32(peak, c.peak.0[i]);
                        speed = max_f32(speed, c.approach.0[i]);
                    }
                    if peak > 0.0
                        && speed > s.config.restitution_threshold
                        && (s.shape(p.shapes[0])?.data().enable_hit_events
                            || s.shape(p.shapes[1])?.data().enable_hit_events)
                    {
                        p.event(
                            events,
                            ContactEventKind::Hit {
                                normal_impulse: peak,
                                approach_speed: speed,
                            },
                        );
                    }
                } else if let View::Spherical(j) = b.data.view() {
                    s.links[k].cache.linear = j.linear.get(i);
                } else if let View::Joint(joints) = b.data.view() {
                    let j = joints.joint[i];
                    s.links[k].cache = Cache {
                        linear: j.linear,
                        angular: j.angular,
                        rows: j.rows,
                    };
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
                Pass::Slide => apply!(Pass::Slide),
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
}
impl<P: WorldPos3> SimdDispatch for Solve<'_, P> {
    type Output = Res;
    fn call<S: Simd>(self, simd: S) -> Res {
        let Scratch {
            graph,
            proof,
            budget,
            read,
            w4,
            w8,
        } = self.scratch;
        let ctx = Context {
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
        self.profile.mark(4);
        let epoch = s.tick + 1;
        for step in 0..steps {
            let mut run =
                |states: &mut [BodyState3d], read: &[BodyState3d], pass: Pass, iter: u32| -> Res {
                    for r in &pack.runs {
                        if r.kind != Kind::Contact && matches!(pass, Pass::Slide | Pass::Finish) {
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
                            Kind::Spherical => {
                                task.execute(&mut pack.spherical.items[r.first..r.end])
                            }
                            Kind::Joint => task.execute(&mut pack.joints.items[r.first..r.end]),
                        }?;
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
                let h = r.h;
                if r.kinematic {
                    read[i + 1] = *v;
                    continue;
                }
                v.lin_vel = mask(
                    ((v.lin_vel + r.linear * h) * (1.0 / (1.0 + h * b.linear_damping)))
                        .flush_subnormal(),
                    r.bits,
                );
                let mut w = mask(
                    (v.ang_vel + r.angular * h) * (1.0 / (1.0 + h * b.angular_damping)),
                    r.bits >> 3,
                );
                let cap = ::core::f32::consts::FRAC_PI_2 / h;
                if w.length() > cap {
                    w = w * (cap / w.length());
                }
                let m = b.inertia;
                r.offset = Vec3::ZERO;
                if w != Vec3::ZERO
                    && r.bits & 56 == 0
                    && m.xx > 0.
                    && m.yy > 0.
                    && m.zz > 0.
                    && (m.xx != m.yy || m.yy != m.zz || m.xy != 0. || m.xz != 0. || m.yz != 0.)
                {
                    let q = v.delta_rot * b.rotation;
                    let w0 = q.inv_rotate(w);
                    let w1 = gyro(m, w0, h);
                    r.offset = q.rotate((w0 - w1) * 0.5);
                    w = q.rotate(w1);
                }
                v.ang_vel = w.flush_subnormal();
            }
            run(&mut awake.states, read, Pass::Warm, 0)?;
            if step == 0 && cfg.enable_determinism_log {
                log_state(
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
                v.delta_pos += v.lin_vel * r.h;
                let w = v.ang_vel + r.offset;
                let speed = w.length();
                if speed > 1e-20 {
                    let dq = Quat::from_axis_angle(
                        w * (1. / speed),
                        min_f32(speed * r.h, ::core::f32::consts::FRAC_PI_2),
                    );
                    v.delta_rot = (dq * v.delta_rot).normalize();
                    if r.offset != Vec3::ZERO {
                        v.ang_vel = dq.rotate(v.ang_vel).flush_subnormal();
                    }
                }
                if r.kinematic {
                    read[i + 1] = *v;
                }
            }
            run(&mut awake.states, read, Pass::Slide, 0)?;
            for i in 0..iters {
                run(&mut awake.states, read, Pass::Relax, i)?;
            }
            run(&mut awake.states, read, Pass::Finish, 0)?;
        }
        if cfg.enable_determinism_log {
            if steps == 0 {
                log_state(self.log, epoch, DeterminismStage::PostWarmStart, &[])?;
            }
            log_state(
                self.log,
                epoch,
                DeterminismStage::PostIntegration,
                &awake.states,
            )?;
        }
        self.profile.mark(5);
        pack.store(s, self.events)?;
        self.profile.mark(6);
        Ok(())
    }
}
fn log_state(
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
    log.record(t, stage, h.finalize());
    Ok(())
}
impl<P: WorldPos3> World3dCore<P> {
    pub(super) fn solve(&mut self, dt: f32, scheduler: &dyn TaskScheduler) -> Res {
        let s = &mut self.s;
        let cfg = s.config;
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
        graph.sort_mesh_contacts();
        if cfg.enable_determinism_log {
            let mut h = CanonicalHasher::new("colors");
            for &m in graph
                .body_color_masks()
                .iter()
                .take(s.sets.awake_set.sims.len())
            {
                h.push_u32(m);
            }
            self.log.record(
                s.tick + 1,
                DeterminismStage::IslandsAndColoring,
                h.finalize(),
            );
        }
        self.solver.budget.clear();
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
                v.lin_vel = p.sub_to_f32(b.position) * (1. / dt);
                v.ang_vel = b.rotation.rotate(angular_error(b.rotation, q)) * (1. / dt);
            }
        }
        let overflow = graph.dynamic_overflow();
        self.profile.overflow = overflow.contacts.len() + overflow.mesh_contacts.len();
        self.profile.mark(3);
        dispatch_simd(
            SimdLevel::resolve(solver_mode(cfg.simd_mode)),
            Solve {
                profile: &mut self.profile,
                s,
                scratch: &mut self.solver,
                broad: &self.broad,
                events: &mut self.events,
                log: &mut self.log,
                scheduler,
            },
        )
    }
}
