use super::*;

// Values exist only inside a backend dispatch. No vector registers cross a worker boundary.
#[derive(Clone, Copy)]
pub(super) struct X<S: Simd>(pub(super) S, pub(super) S::F32s);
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
    pub(super) fn splat(s: S, v: f32) -> Self {
        Self(s, s.splat_f32(v))
    }
    #[cfg_attr(not(debug_assertions), inline(always))]
    pub(super) fn load<const W: usize>(s: S, f: impl Fn(usize) -> f32) -> Self {
        Self(s, s.load_f32s(&from_fn::<_, W, _>(f)))
    }
    #[cfg_attr(not(debug_assertions), inline(always))]
    pub(super) fn lanes<const W: usize>(self) -> [f32; W] {
        let mut a = [0.; W];
        self.0.store_f32s(self.1, &mut a);
        a
    }
    #[cfg_attr(not(debug_assertions), inline(always))]
    pub(super) fn gt(self, b: Self) -> S::Mask {
        self.0.cmp_gt(self.1, b.1)
    }
    #[cfg_attr(not(debug_assertions), inline(always))]
    pub(super) fn eq(self, b: Self) -> S::Mask {
        self.0.cmp_eq(self.1, b.1)
    }
    #[cfg_attr(not(debug_assertions), inline(always))]
    pub(super) fn when(self, m: S::Mask, b: Self) -> Self {
        Self(self.0, self.0.select(m, self.1, b.1))
    }
    #[cfg_attr(not(debug_assertions), inline(always))]
    pub(super) fn max(self, b: Self) -> Self {
        Self(self.0, self.0.max(self.1, b.1))
    }
    #[cfg_attr(not(debug_assertions), inline(always))]
    pub(super) fn min(self, b: Self) -> Self {
        Self(self.0, self.0.min(self.1, b.1))
    }
    #[cfg_attr(not(debug_assertions), inline(always))]
    pub(super) fn flush(self) -> Self {
        Self(self.0, self.0.flush_subnormal(self.1))
    }
}
#[derive(Clone, Copy)]
pub(super) struct V<S: Simd>(pub(super) X<S>, pub(super) X<S>, pub(super) X<S>);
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
    pub(super) fn load<const W: usize>(s: S, f: impl Fn(usize) -> Vec3) -> Self {
        Self(
            X::load::<W>(s, |i| f(i).x),
            X::load::<W>(s, |i| f(i).y),
            X::load::<W>(s, |i| f(i).z),
        )
    }
    #[cfg_attr(not(debug_assertions), inline(always))]
    pub(super) fn lanes<const W: usize>(self) -> [Vec3; W] {
        let x = self.0.lanes::<W>();
        let y = self.1.lanes::<W>();
        let z = self.2.lanes::<W>();
        from_fn(|i| Vec3::new(x[i], y[i], z[i]))
    }
    #[cfg_attr(not(debug_assertions), inline(always))]
    pub(super) fn dot(self, b: Self) -> X<S> {
        self.0 * b.0 + self.1 * b.1 + self.2 * b.2
    }
    #[cfg_attr(not(debug_assertions), inline(always))]
    pub(super) fn cross(self, b: Self) -> Self {
        Self(
            self.1 * b.2 - self.2 * b.1,
            self.2 * b.0 - self.0 * b.2,
            self.0 * b.1 - self.1 * b.0,
        )
    }
    #[cfg_attr(not(debug_assertions), inline(always))]
    pub(super) fn had(self, b: Self) -> Self {
        Self(self.0 * b.0, self.1 * b.1, self.2 * b.2)
    }
    #[cfg_attr(not(debug_assertions), inline(always))]
    pub(super) fn when(self, m: S::Mask, b: Self) -> Self {
        Self(
            self.0.when(m, b.0),
            self.1.when(m, b.1),
            self.2.when(m, b.2),
        )
    }
    #[cfg_attr(not(debug_assertions), inline(always))]
    pub(super) fn flush(self) -> Self {
        Self(self.0.flush(), self.1.flush(), self.2.flush())
    }
}
#[derive(Clone, Copy)]
pub(super) struct M<S: Simd>(pub(super) V<S>, pub(super) V<S>, pub(super) V<S>);
impl<S: Simd> M<S> {
    #[cfg_attr(not(debug_assertions), inline(always))]
    pub(super) fn mul(&self, x: V<S>) -> V<S> {
        V(self.0.dot(x), self.1.dot(x), self.2.dot(x))
    }
}
pub(super) trait ContactMass<S: Simd>: Copy {
    fn read<const W: usize>(s: S, r: &Mass<W>) -> Self;
    fn had(self, p: V<S>) -> V<S>;
    fn mul_i(self, t: V<S>) -> V<S>;
    fn normal_inv_mass(self, other: Self, n: V<S>) -> X<S>;
    fn single_normal_inv_mass(self, n: V<S>) -> X<S>;
}
#[derive(Clone, Copy)]
pub(super) struct FullMass<S: Simd> {
    pub(super) mass: V<S>,
    pub(super) inertia: M<S>,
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
pub(super) struct IsoMass<S: Simd> {
    pub(super) inv_m: X<S>,
    pub(super) inv_i: X<S>,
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
pub(super) struct ContactBody<S: Simd, C: ContactMass<S>> {
    pub(super) v: V<S>,
    pub(super) w: V<S>,
    pub(super) p: V<S>,
    pub(super) q: V<S>,
    pub(super) qw: X<S>,
    pub(super) m: C,
}
impl<S: Simd, C: ContactMass<S>> ContactBody<S, C> {
    #[cfg_attr(not(debug_assertions), inline(always))]
    pub(super) fn gather<const W: usize>(
        s: S,
        r: &Mass<W>,
        a: &[BodyState3d; W],
        pose: bool,
    ) -> Self {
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
    pub(super) fn scatter<const W: usize>(&self, a: &mut [BodyState3d; W], active: &[bool; W]) {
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
    pub(super) fn rotate(&self, n: V<S>, inverse: bool) -> V<S> {
        let t = self.q.cross(n) * X::splat(self.qw.0, 2.0);
        n + t * if inverse { -self.qw } else { self.qw } + self.q.cross(t)
    }
    #[cfg_attr(not(debug_assertions), inline(always))]
    pub(super) fn vel(&self, r: V<S>) -> V<S> {
        self.v + self.w.cross(r)
    }
}
pub(super) trait SideA<S: Simd, C: ContactMass<S>> {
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
pub(super) struct StaticSideA;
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
pub(super) struct DynSideA<S: Simd, C: ContactMass<S>>(pub(super) ContactBody<S, C>);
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
pub(super) struct Body<S: Simd> {
    pub(super) v: V<S>,
    pub(super) w: V<S>,
    pub(super) p: V<S>,
    pub(super) q: V<S>,
    pub(super) qw: X<S>,
    pub(super) mass: V<S>,
    pub(super) inertia: M<S>,
}
impl<S: Simd> Body<S> {
    #[cfg_attr(not(debug_assertions), inline(always))]
    pub(super) fn gather<const W: usize>(
        s: S,
        r: &Mass<W>,
        a: &[BodyState3d; W],
        pose: bool,
    ) -> Self {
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
    pub(super) fn scatter<const W: usize>(&self, a: &mut [BodyState3d; W], active: &[bool; W]) {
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
    pub(super) fn rotate(&self, n: V<S>, inverse: bool) -> V<S> {
        let t = self.q.cross(n) * X::splat(self.qw.0, 2.0);
        n + t * if inverse { -self.qw } else { self.qw } + self.q.cross(t)
    }
    #[cfg_attr(not(debug_assertions), inline(always))]
    pub(super) fn vel(&self, r: V<S>) -> V<S> {
        self.v + self.w.cross(r)
    }
}
#[cfg_attr(not(debug_assertions), inline(always))]
pub(super) fn impulse<S: Simd>(a: &mut Body<S>, b: &mut Body<S>, ra: V<S>, rb: V<S>, p: V<S>) {
    a.v = a.v - a.mass.had(p);
    b.v = b.v + b.mass.had(p);
    a.w = a.w - a.inertia.mul(ra.cross(p));
    b.w = b.w + b.inertia.mul(rb.cross(p));
}
#[derive(Clone, Copy, PartialEq)]
pub(in crate::world) enum Pass {
    Warm,
    Push,
    Relax,
    Finish,
    Propagate,
}
