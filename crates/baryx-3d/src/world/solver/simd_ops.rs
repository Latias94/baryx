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
pub(super) trait StateIo<const W: usize> {
    fn visit_states(&self, f: impl FnMut(usize, &BodyState3d));
    #[allow(clippy::too_many_arguments)]
    fn scatter_velocities(
        &mut self,
        active: &[bool; W],
        all_active: bool,
        vx: &[f32; W],
        vy: &[f32; W],
        vz: &[f32; W],
        wx: &[f32; W],
        wy: &[f32; W],
        wz: &[f32; W],
    );
}
// Scalar joint rows additionally need indexed access to individual poses.
pub(super) trait LaneIo<const W: usize>: StateIo<W> {
    fn lane(&self, i: usize) -> BodyState3d;
    fn put(&mut self, i: usize, state: BodyState3d);
}
impl<const W: usize> LaneIo<W> for [BodyState3d; W] {
    fn lane(&self, i: usize) -> BodyState3d {
        self[i]
    }
    fn put(&mut self, i: usize, state: BodyState3d) {
        self[i] = state;
    }
}

// The two indexed views borrow the same worker-local slice. Cell lets each
// scatter update just its dynamic lanes, without aliasing mutable references.
pub(super) struct LocalIo<'a, const W: usize> {
    pub(super) states: &'a [::core::cell::Cell<BodyState3d>],
    pub(super) indices: [u32; W],
}
impl<const W: usize> LaneIo<W> for LocalIo<'_, W> {
    #[inline(always)]
    fn lane(&self, i: usize) -> BodyState3d {
        let id = self.indices[i];
        if is_dynamic_state(id) {
            self.states[decode_state_index(id)].get()
        } else {
            BodyState3d::default()
        }
    }
    #[inline(always)]
    fn put(&mut self, i: usize, state: BodyState3d) {
        let id = self.indices[i];
        if is_dynamic_state(id) {
            self.states[decode_state_index(id)].set(state);
        }
    }
}
impl<const W: usize> StateIo<W> for LocalIo<'_, W> {
    #[inline(always)]
    fn visit_states(&self, mut f: impl FnMut(usize, &BodyState3d)) {
        for i in 0..W {
            f(i, &self.lane(i));
        }
    }
    #[inline(always)]
    fn scatter_velocities(
        &mut self,
        active: &[bool; W],
        all_active: bool,
        vx: &[f32; W],
        vy: &[f32; W],
        vz: &[f32; W],
        wx: &[f32; W],
        wy: &[f32; W],
        wz: &[f32; W],
    ) {
        for i in 0..W {
            let id = self.indices[i];
            if (all_active || active[i]) && is_dynamic_state(id) {
                let cell = &self.states[decode_state_index(id)];
                let mut v = cell.get();
                v.lin_vel = Vec3::new(vx[i], vy[i], vz[i]);
                v.ang_vel = Vec3::new(wx[i], wy[i], wz[i]);
                cell.set(v);
            }
        }
    }
}
impl<const W: usize> StateIo<W> for [BodyState3d; W] {
    #[inline(always)]
    fn visit_states(&self, mut f: impl FnMut(usize, &BodyState3d)) {
        for (i, st) in self.iter().enumerate() {
            f(i, st);
        }
    }
    #[inline(always)]
    fn scatter_velocities(
        &mut self,
        active: &[bool; W],
        all_active: bool,
        vx: &[f32; W],
        vy: &[f32; W],
        vz: &[f32; W],
        wx: &[f32; W],
        wy: &[f32; W],
        wz: &[f32; W],
    ) {
        if all_active {
            for i in 0..W {
                self[i].lin_vel = Vec3::new(vx[i], vy[i], vz[i]);
                self[i].ang_vel = Vec3::new(wx[i], wy[i], wz[i]);
            }
        } else {
            for i in 0..W {
                if active[i] {
                    self[i].lin_vel = Vec3::new(vx[i], vy[i], vz[i]);
                    self[i].ang_vel = Vec3::new(wx[i], wy[i], wz[i]);
                }
            }
        }
    }
}
impl<const W: usize> StateIo<W> for BatchStates<'_, BodyState3d, W> {
    #[inline(always)]
    fn visit_states(&self, f: impl FnMut(usize, &BodyState3d)) {
        self.visit(f);
    }
    #[inline(always)]
    fn scatter_velocities(
        &mut self,
        active: &[bool; W],
        all_active: bool,
        vx: &[f32; W],
        vy: &[f32; W],
        vz: &[f32; W],
        wx: &[f32; W],
        wy: &[f32; W],
        wz: &[f32; W],
    ) {
        if all_active {
            self.scatter_all_with(
                #[inline(always)]
                |i, slot| {
                    slot.lin_vel = Vec3::new(vx[i], vy[i], vz[i]);
                    slot.ang_vel = Vec3::new(wx[i], wy[i], wz[i]);
                },
            );
        } else {
            self.scatter_with(
                active,
                #[inline(always)]
                |i, slot| {
                    slot.lin_vel = Vec3::new(vx[i], vy[i], vz[i]);
                    slot.ang_vel = Vec3::new(wx[i], wy[i], wz[i]);
                },
            );
        }
    }
}
pub(super) struct DummyIo;
impl<const W: usize> StateIo<W> for DummyIo {
    #[inline(always)]
    fn visit_states(&self, _f: impl FnMut(usize, &BodyState3d)) {}
    #[inline(always)]
    fn scatter_velocities(
        &mut self,
        _active: &[bool; W],
        _all_active: bool,
        _vx: &[f32; W],
        _vy: &[f32; W],
        _vz: &[f32; W],
        _wx: &[f32; W],
        _wy: &[f32; W],
        _wz: &[f32; W],
    ) {
    }
}
pub(super) trait ContactMass<S: Simd>: Copy {
    fn zero(s: S) -> Self;
    fn scaled(self, mass: X<S>, inertia: X<S>) -> Self;
    fn read<const W: usize>(s: S, r: &Mass<W>) -> Self;
    fn had(self, p: V<S>) -> V<S>;
    fn mul_i(self, t: V<S>) -> V<S>;
    fn normal_inv_mass(self, other: Self, n: V<S>) -> X<S>;
    fn single_normal_inv_mass(self, n: V<S>) -> X<S>;
    fn linear_vec(self) -> V<S>;
    fn rot_k(self, r: V<S>) -> [X<S>; 6];
    fn tensors<const W: usize>(self) -> [SymMat3; W];
}
#[derive(Clone, Copy)]
pub(super) struct FullMass<S: Simd> {
    pub(super) mass: V<S>,
    pub(super) inertia: M<S>,
}
impl<S: Simd> ContactMass<S> for FullMass<S> {
    fn zero(s: S) -> Self {
        let z = X::splat(s, 0.);
        let v = V(z, z, z);
        Self {
            mass: v,
            inertia: M(v, v, v),
        }
    }
    fn scaled(self, mass: X<S>, inertia: X<S>) -> Self {
        Self {
            mass: self.mass * mass,
            inertia: M(
                self.inertia.0 * inertia,
                self.inertia.1 * inertia,
                self.inertia.2 * inertia,
            ),
        }
    }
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
    #[inline(always)]
    fn linear_vec(self) -> V<S> {
        self.mass
    }
    #[inline(always)]
    fn rot_k(self, r: V<S>) -> [X<S>; 6] {
        let s = r.0.0;
        let z = X::splat(s, 0.);
        let rx = V(z, r.2, -r.1);
        let ry = V(-r.2, z, r.0);
        let rz = V(r.1, -r.0, z);
        let ix = self.inertia.mul(rx);
        let iy = self.inertia.mul(ry);
        let iz = self.inertia.mul(rz);
        [
            rx.dot(ix),
            rx.dot(iy),
            rx.dot(iz),
            ry.dot(iy),
            ry.dot(iz),
            rz.dot(iz),
        ]
    }
    #[inline(always)]
    fn tensors<const W: usize>(self) -> [SymMat3; W] {
        let [x, y, z] = [self.inertia.0, self.inertia.1, self.inertia.2].map(V::lanes::<W>);
        from_fn(|i| SymMat3 {
            xx: x[i].x,
            xy: x[i].y,
            xz: x[i].z,
            yy: y[i].y,
            yz: y[i].z,
            zz: z[i].z,
        })
    }
}
#[derive(Clone, Copy)]
pub(super) struct IsoMass<S: Simd> {
    pub(super) inv_m: X<S>,
    pub(super) inv_i: X<S>,
}
impl<S: Simd> ContactMass<S> for IsoMass<S> {
    fn zero(s: S) -> Self {
        let z = X::splat(s, 0.);
        Self { inv_m: z, inv_i: z }
    }
    fn scaled(self, mass: X<S>, inertia: X<S>) -> Self {
        Self {
            inv_m: self.inv_m * mass,
            inv_i: self.inv_i * inertia,
        }
    }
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
    #[inline(always)]
    fn linear_vec(self) -> V<S> {
        V(self.inv_m, self.inv_m, self.inv_m)
    }
    #[inline(always)]
    fn rot_k(self, r: V<S>) -> [X<S>; 6] {
        let i = self.inv_i;
        let irx = i * r.0;
        let iry = i * r.1;
        let irz = i * r.2;
        let rx2 = irx * r.0;
        let ry2 = iry * r.1;
        let rz2 = irz * r.2;
        [
            ry2 + rz2,
            -(irx * r.1),
            -(irx * r.2),
            rx2 + rz2,
            -(iry * r.2),
            rx2 + ry2,
        ]
    }
    #[inline(always)]
    fn tensors<const W: usize>(self) -> [SymMat3; W] {
        let d = self.inv_i.lanes::<W>();
        from_fn(|i| SymMat3 {
            xx: d[i],
            xy: 0.,
            xz: 0.,
            yy: d[i],
            yz: 0.,
            zz: d[i],
        })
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
    pub(super) fn gather<const W: usize, IO: StateIo<W>>(
        s: S,
        r: &Mass<W>,
        io: &IO,
        pose: bool,
    ) -> Self {
        let mut vx = [0.0f32; W];
        let mut vy = [0.0f32; W];
        let mut vz = [0.0f32; W];
        let mut wx = [0.0f32; W];
        let mut wy = [0.0f32; W];
        let mut wz = [0.0f32; W];
        if pose {
            let mut px = [0.0f32; W];
            let mut py = [0.0f32; W];
            let mut pz = [0.0f32; W];
            let mut qx = [0.0f32; W];
            let mut qy = [0.0f32; W];
            let mut qz = [0.0f32; W];
            let mut qw = [0.0f32; W];
            io.visit_states(
                #[inline(always)]
                |i, st| {
                    vx[i] = st.lin_vel.x;
                    vy[i] = st.lin_vel.y;
                    vz[i] = st.lin_vel.z;
                    wx[i] = st.ang_vel.x;
                    wy[i] = st.ang_vel.y;
                    wz[i] = st.ang_vel.z;
                    px[i] = st.delta_pos.x;
                    py[i] = st.delta_pos.y;
                    pz[i] = st.delta_pos.z;
                    qx[i] = st.delta_rot.x;
                    qy[i] = st.delta_rot.y;
                    qz[i] = st.delta_rot.z;
                    qw[i] = st.delta_rot.w;
                },
            );
            Self {
                v: V(
                    X(s, s.load_f32s(&vx)),
                    X(s, s.load_f32s(&vy)),
                    X(s, s.load_f32s(&vz)),
                ),
                w: V(
                    X(s, s.load_f32s(&wx)),
                    X(s, s.load_f32s(&wy)),
                    X(s, s.load_f32s(&wz)),
                ),
                p: V(
                    X(s, s.load_f32s(&px)),
                    X(s, s.load_f32s(&py)),
                    X(s, s.load_f32s(&pz)),
                ),
                q: V(
                    X(s, s.load_f32s(&qx)),
                    X(s, s.load_f32s(&qy)),
                    X(s, s.load_f32s(&qz)),
                ),
                qw: X(s, s.load_f32s(&qw)),
                m: C::read(s, r),
            }
        } else {
            io.visit_states(
                #[inline(always)]
                |i, st| {
                    vx[i] = st.lin_vel.x;
                    vy[i] = st.lin_vel.y;
                    vz[i] = st.lin_vel.z;
                    wx[i] = st.ang_vel.x;
                    wy[i] = st.ang_vel.y;
                    wz[i] = st.ang_vel.z;
                },
            );
            let z = X::splat(s, 0.);
            Self {
                v: V(
                    X(s, s.load_f32s(&vx)),
                    X(s, s.load_f32s(&vy)),
                    X(s, s.load_f32s(&vz)),
                ),
                w: V(
                    X(s, s.load_f32s(&wx)),
                    X(s, s.load_f32s(&wy)),
                    X(s, s.load_f32s(&wz)),
                ),
                p: V(z, z, z),
                q: V(z, z, z),
                qw: X::splat(s, 1.),
                m: C::read(s, r),
            }
        }
    }
    #[cfg_attr(not(debug_assertions), inline(always))]
    pub(super) fn scatter<const W: usize, IO: StateIo<W>>(
        &self,
        io: &mut IO,
        active: &[bool; W],
        all_active: bool,
    ) {
        let vx = self.v.0.lanes::<W>();
        let vy = self.v.1.lanes::<W>();
        let vz = self.v.2.lanes::<W>();
        let wx = self.w.0.lanes::<W>();
        let wy = self.w.1.lanes::<W>();
        let wz = self.w.2.lanes::<W>();
        io.scatter_velocities(active, all_active, &vx, &vy, &vz, &wx, &wy, &wz);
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
    const STATIC_B: bool = false;
    #[inline(always)]
    fn rotate_b(b: &ContactBody<S, C>, n: V<S>) -> V<S> {
        if Self::STATIC_B { n } else { b.rotate(n, true) }
    }
    fn set_mass(&mut self, mass: C);
    fn gather<const W: usize, IO: StateIo<W>>(s: S, r: &Mass<W>, io: &IO, pose: bool) -> Self;
    fn scatter<const W: usize, IO: StateIo<W>>(
        &self,
        io: &mut IO,
        active: &[bool; W],
        all_active: bool,
    );
    fn rotate_inv(&self, n: V<S>) -> V<S>;
    fn rotate_fwd(&self, n: V<S>) -> V<S>;
    fn sub_p(&self, b_p: V<S>) -> V<S>;
    fn rel_vel(&self, b: &ContactBody<S, C>, ra: V<S>, rb: V<S>) -> V<S>;
    fn rel_w(&self, b_w: V<S>) -> V<S>;
    fn normal_inv_mass(&self, b: &ContactBody<S, C>, n: V<S>) -> X<S>;
    fn point_normal_inv_mass(&self, b: &ContactBody<S, C>, n: V<S>, ra: V<S>, rb: V<S>) -> X<S>;
    fn anchor_k(&self, b: &ContactBody<S, C>, ra: V<S>, rb: V<S>) -> (V<S>, [X<S>; 6]);
    fn tensors_a<const W: usize>(&self) -> [SymMat3; W];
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
    ) -> (S::Mask, X<S>);
}
pub(super) struct StaticSideA;
impl<S: Simd, C: ContactMass<S>> SideA<S, C> for StaticSideA {
    fn set_mass(&mut self, _: C) {}
    #[inline(always)]
    fn gather<const W: usize, IO: StateIo<W>>(_s: S, _r: &Mass<W>, _io: &IO, _pose: bool) -> Self {
        Self
    }
    #[inline(always)]
    fn scatter<const W: usize, IO: StateIo<W>>(
        &self,
        _io: &mut IO,
        _active: &[bool; W],
        _all_active: bool,
    ) {
    }
    #[inline(always)]
    fn rotate_inv(&self, n: V<S>) -> V<S> {
        n
    }
    #[inline(always)]
    fn rotate_fwd(&self, n: V<S>) -> V<S> {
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
    fn anchor_k(&self, b: &ContactBody<S, C>, _ra: V<S>, rb: V<S>) -> (V<S>, [X<S>; 6]) {
        let lin = b.m.linear_vec();
        let kb = b.m.rot_k(rb);
        (
            lin,
            [
                lin.0 + kb[0],
                kb[1],
                kb[2],
                lin.1 + kb[3],
                kb[4],
                lin.2 + kb[5],
            ],
        )
    }
    #[inline(always)]
    fn tensors_a<const W: usize>(&self) -> [SymMat3; W] {
        [SymMat3::ZERO; W]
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
    ) -> (S::Mask, X<S>) {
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
        (delta.gt(z), delta)
    }
}
pub(super) struct DynSideA<S: Simd, C: ContactMass<S>, const FIXED_B: bool = false>(
    pub(super) ContactBody<S, C>,
);
impl<S: Simd, C: ContactMass<S>, const FIXED_B: bool> SideA<S, C> for DynSideA<S, C, FIXED_B> {
    const STATIC_B: bool = FIXED_B;
    fn set_mass(&mut self, mass: C) {
        self.0.m = mass;
    }
    #[inline(always)]
    fn gather<const W: usize, IO: StateIo<W>>(s: S, r: &Mass<W>, io: &IO, pose: bool) -> Self {
        Self(ContactBody::gather(s, r, io, pose))
    }
    #[inline(always)]
    fn scatter<const W: usize, IO: StateIo<W>>(
        &self,
        io: &mut IO,
        active: &[bool; W],
        all_active: bool,
    ) {
        self.0.scatter(io, active, all_active);
    }
    #[inline(always)]
    fn rotate_inv(&self, n: V<S>) -> V<S> {
        self.0.rotate(n, true)
    }
    #[inline(always)]
    fn rotate_fwd(&self, n: V<S>) -> V<S> {
        self.0.rotate(n, false)
    }
    #[inline(always)]
    fn sub_p(&self, b_p: V<S>) -> V<S> {
        b_p - self.0.p
    }
    #[inline(always)]
    fn rel_vel(&self, b: &ContactBody<S, C>, ra: V<S>, rb: V<S>) -> V<S> {
        if FIXED_B {
            b.v - self.0.vel(ra)
        } else {
            b.vel(rb) - self.0.vel(ra)
        }
    }
    #[inline(always)]
    fn rel_w(&self, b_w: V<S>) -> V<S> {
        b_w - self.0.w
    }
    #[inline(always)]
    fn normal_inv_mass(&self, b: &ContactBody<S, C>, n: V<S>) -> X<S> {
        if FIXED_B {
            self.0.m.single_normal_inv_mass(n)
        } else {
            self.0.m.normal_inv_mass(b.m, n)
        }
    }
    #[inline(always)]
    fn point_normal_inv_mass(&self, b: &ContactBody<S, C>, n: V<S>, ra: V<S>, rb: V<S>) -> X<S> {
        let ran = ra.cross(n);
        if FIXED_B {
            return self.0.m.single_normal_inv_mass(n) + ran.dot(self.0.m.mul_i(ran));
        }
        let rbn = rb.cross(n);
        self.0.m.normal_inv_mass(b.m, n) + ran.dot(self.0.m.mul_i(ran)) + rbn.dot(b.m.mul_i(rbn))
    }
    #[inline(always)]
    fn anchor_k(&self, b: &ContactBody<S, C>, ra: V<S>, rb: V<S>) -> (V<S>, [X<S>; 6]) {
        let lin = self.0.m.linear_vec() + b.m.linear_vec();
        let ka = self.0.m.rot_k(ra);
        let kb = b.m.rot_k(rb);
        (
            lin,
            [
                lin.0 + ka[0] + kb[0],
                ka[1] + kb[1],
                ka[2] + kb[2],
                lin.1 + ka[3] + kb[3],
                ka[4] + kb[4],
                lin.2 + ka[5] + kb[5],
            ],
        )
    }
    #[inline(always)]
    fn tensors_a<const W: usize>(&self) -> [SymMat3; W] {
        self.0.m.tensors::<W>()
    }
    #[inline(always)]
    fn impulse_pair(&mut self, b: &mut ContactBody<S, C>, ra: V<S>, rb: V<S>, p: V<S>) {
        self.0.v = self.0.v - self.0.m.had(p);
        if !FIXED_B {
            b.v = b.v + b.m.had(p);
        }
        self.0.w = self.0.w - self.0.m.mul_i(ra.cross(p));
        if !FIXED_B {
            b.w = b.w + b.m.mul_i(rb.cross(p));
        }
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
        if !FIXED_B {
            b.v = (b.v + b.m.had(p)).when(mask, b.v);
        }
        self.0.w = (self.0.w - self.0.m.mul_i(ra.cross(p))).when(mask, self.0.w);
        if !FIXED_B {
            b.w = (b.w + b.m.mul_i(rb.cross(p))).when(mask, b.w);
        }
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
        if !FIXED_B {
            b.v = b.v + b.m.had(force);
        }
        self.0.w = self.0.w - self.0.m.mul_i(ma.cross(n));
        if !FIXED_B {
            b.w = b.w + b.m.mul_i(mb.cross(n));
        }
    }
    #[inline(always)]
    fn impulse_torque(&mut self, b: &mut ContactBody<S, C>, torque: V<S>) {
        self.0.w = self.0.w - self.0.m.mul_i(torque);
        if !FIXED_B {
            b.w = b.w + b.m.mul_i(torque);
        }
    }
    #[inline(always)]
    fn impulse_torque_masked(&mut self, b: &mut ContactBody<S, C>, torque: V<S>, mask: S::Mask) {
        self.0.w = (self.0.w - self.0.m.mul_i(torque)).when(mask, self.0.w);
        if !FIXED_B {
            b.w = (b.w + b.m.mul_i(torque)).when(mask, b.w);
        }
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
    ) -> (S::Mask, X<S>) {
        let s = sum.0;
        let z = X::splat(s, 0.);
        let one = X::splat(s, 1.);
        let wa = self.0.m.mul_i(ta);
        let wb = if FIXED_B { V(z, z, z) } else { b.m.mul_i(tb) };
        let ns = n * sum;
        let k = if FIXED_B {
            sum * n.dot(self.0.m.had(ns)) + ta.dot(wa)
        } else {
            sum * (n.dot(self.0.m.had(ns)) + n.dot(b.m.had(ns))) + ta.dot(wa) + tb.dot(wb)
        };
        let linear = sum * n.dot(b.v - self.0.v) + tb.dot(b.w) - ta.dot(self.0.w) - k;
        let q = e * e * k;
        let alpha = (X::splat(s, -2.) * (e * linear) / q.when(q.gt(z), one)).min(one);
        let delta = (e * alpha - one)
            .max(z)
            .when(s.mask_and(q.gt(z), incoming_gt), z);
        let p = n * (delta * sum);
        self.0.v = self.0.v - self.0.m.had(p);
        if !FIXED_B {
            b.v = b.v + b.m.had(p);
        }
        self.0.w = self.0.w - wa * delta;
        if !FIXED_B {
            b.w = b.w + wb * delta;
        }
        (delta.gt(z), delta)
    }
}
#[derive(Clone, Copy, PartialEq)]
pub(in crate::world) enum Pass {
    Warm,
    Push,
    Relax,
    Finish,
    Propagate,
}
