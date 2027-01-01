use super::*;
// One out-of-line column. Never publish an element until its backing store exists.
#[derive(Default)]
pub(super) struct FallibleSlot<T>(Vec<T>);
impl<T: Default> FallibleSlot<T> {
    #[inline]
    pub(super) fn try_get_or_init(&mut self) -> Res<&mut T> {
        if self.0.is_empty() {
            self.allocate()?;
        }
        self.0.first_mut().ok_or(BAD)
    }
    #[cold]
    fn allocate(&mut self) -> Res {
        let count = 1;
        #[cfg(test)]
        let count = requested(Fault::Cold, count);
        self.0
            .try_reserve_exact(count)
            .map_err(|_| PhysicsError::CapacityExceeded)?;
        self.0.push(T::default());
        Ok(())
    }
    pub(super) fn as_deref(&self) -> Option<&T> {
        self.0.first()
    }
    pub(super) fn as_deref_mut(&mut self) -> Option<&mut T> {
        self.0.first_mut()
    }
    pub(super) fn is_some(&self) -> bool {
        !self.0.is_empty()
    }
}

// Batch storage is backend-independent SoA. Only the dispatch-local values
// below contain native vector types. Tails have zero inverse mass and load.
#[derive(Clone, Copy)]
pub(super) struct Column<const W: usize>(pub(super) [f32; W]);
impl<const W: usize> Default for Column<W> {
    fn default() -> Self {
        Self([0.; W])
    }
}
impl<const W: usize> Column<W> {
    #[inline(always)]
    pub(super) fn read<S: Simd>(&self, s: S) -> X<S> {
        X(s, s.load_f32s(&self.0))
    }
    #[inline(always)]
    pub(super) fn store<S: Simd>(&mut self, s: S, v: X<S>) {
        s.store_f32s(v.1, &mut self.0);
    }
}
#[derive(Clone, Copy, Default)]
pub(super) struct Triplet<const W: usize>(pub(super) [Column<W>; 3]);
impl<const W: usize> Triplet<W> {
    pub(super) fn set(&mut self, i: usize, v: Vec3) {
        self.0[0].0[i] = v.x;
        self.0[1].0[i] = v.y;
        self.0[2].0[i] = v.z;
    }
    pub(super) fn get(&self, i: usize) -> Vec3 {
        Vec3::new(self.0[0].0[i], self.0[1].0[i], self.0[2].0[i])
    }
    #[inline(always)]
    pub(super) fn read<S: Simd>(&self, s: S) -> V<S> {
        V(self.0[0].read(s), self.0[1].read(s), self.0[2].read(s))
    }
    #[inline(always)]
    pub(super) fn store<S: Simd>(&mut self, s: S, v: V<S>) {
        self.0[0].store(s, v.0);
        self.0[1].store(s, v.1);
        self.0[2].store(s, v.2);
    }
}
#[derive(Clone, Copy, Default)]
pub(super) struct PointColumns<const W: usize> {
    pub(super) separation: Column<W>,
    pub(super) ra: Triplet<W>,
    pub(super) rb: Triplet<W>,
    pub(super) arm: Column<W>,
    pub(super) mass: Column<W>,
    pub(super) lambda: Column<W>,
    pub(super) extra_load: Column<W>,
    pub(super) reported: Column<W>,
}
#[derive(Default)]
pub(super) struct PatchCold<const W: usize> {
    pub(super) balanced: Column<W>,
    pub(super) soft_bias_rate: Column<W>,
    pub(super) soft_mass_scale: Column<W>,
    pub(super) soft_impulse_scale: Column<W>,
    pub(super) incoming: [Column<W>; 4],
    pub(super) force_delta: [Column<W>; 4],
    pub(super) bounced: [bool; MAX_SIMD_LANES],
    pub(super) propagate_lambda: Column<W>,
    pub(super) propagate_twist_load: Column<W>,
    pub(super) approach: Column<W>,
    pub(super) restitution: Column<W>,
    pub(super) measure: Column<W>,
    pub(super) speed: Column<W>,
    pub(super) speed_v: Column<W>,
    pub(super) spin_speed: Column<W>,
    pub(super) mass_scale: [Column<W>; 2],
    pub(super) inertia_scale: [Column<W>; 2],
    pub(super) twist: Column<W>,
    pub(super) rolling: Column<W>,
    pub(super) roll_mass_xx: Column<W>,
    pub(super) roll_mass_xy: Column<W>,
    pub(super) roll_mass_yy: Column<W>,
    pub(super) roll: Triplet<W>,
    pub(super) rad_a: Column<W>,
    pub(super) rad_b: Column<W>,
}
#[derive(Default)]
pub(super) struct Patch<const W: usize> {
    // Hot normal + sliding + twist columns accessed every Push/Relax pass.
    // Basis vector `v` is reconstructed on the fly as `n.cross(u)` (-96 B).
    pub(super) points: [PointColumns<W>; 4],
    pub(super) normal: Triplet<W>,
    pub(super) center_ra: Triplet<W>,
    pub(super) center_rb: Triplet<W>,
    pub(super) u: Triplet<W>,
    pub(super) tangent_u: Column<W>,
    pub(super) tangent_v: Column<W>,
    pub(super) spin: Column<W>,
    pub(super) friction: Column<W>,
    pub(super) coupling: [Column<W>; 2],
    pub(super) peak: Column<W>,
    pub(super) substep_peak: Column<W>,
    pub(super) count: Column<W>,
    pub(super) paired: Column<W>,
    // Relax-only hot columns grouped together (untouched during Warm and Push).
    pub(super) tangent_mass_xx: Column<W>,
    pub(super) tangent_mass_xy: Column<W>,
    pub(super) tangent_mass_yy: Column<W>,
    pub(super) spin_mass: Column<W>,
    // Uniform softness scalar [bias_rate, mass_scale, impulse_scale]; falls back
    // to `cold` per-lane columns only when lanes mix different softness rates.
    pub(super) soft_scalar: [f32; 3],
    pub(super) max_points: usize,
    pub(super) has_soft: bool,
    pub(super) uniform_soft: bool,
    pub(super) any_measure: bool,
    pub(super) has_restitution: bool,
    pub(super) has_balanced: bool,
    pub(super) has_paired: bool,
    pub(super) has_skin_radius: bool,
    pub(super) resistance: bool,
    pub(super) has_rolling: bool,
    pub(super) has_twist: bool,
    pub(super) has_speed: bool,
    pub(super) scaled: bool,
    pub(super) disabled: [u8; MAX_SIMD_LANES],
    // Cold columns kept out-of-line so hot contact batches stay compact in L2/L3.
    // Lazily allocated once and retained across ticks for zero steady-state allocs.
    pub(super) cold: FallibleSlot<PatchCold<W>>,
}
impl<const W: usize> Patch<W> {
    // Both prepare paths use the same packed basis and weighted contact centre.
    pub(super) fn apply_edit<P: WorldPos3>(
        &mut self,
        i: usize,
        edit: &SolverContact3d,
        body: &BodySim3d<P>,
        second: bool,
    ) -> Res {
        let scale = edit.mass_scale;
        if !scale.is_identity() {
            let cold = self.cold.try_get_or_init()?;
            if !self.scaled {
                cold.mass_scale = [Column([1.; W]); 2];
                cold.inertia_scale = cold.mass_scale;
                self.scaled = true;
            }
            for side in 0..2 {
                cold.mass_scale[side].0[i] = scale.inv_mass[side];
                cold.inertia_scale[side].0[i] = scale.inv_inertia[side];
            }
        }
        self.disabled[i] = edit.disabled_points;
        let field = edit.surface_motion;
        if field != SurfaceMotion3d::default() {
            let arm = if second {
                self.center_rb.get(i)
            } else {
                self.center_ra.get(i)
            };
            let (velocity, spin) = edit.surface_at(
                body.position.to_dvec3(),
                body.rotation.rotate(body.center) + arm,
            )?;
            let u = self.u.get(i);
            let v = self.normal.get(i).cross(u).flush_subnormal();
            let cold = self.cold.try_get_or_init()?;
            cold.speed.0[i] = flush_subnormal_f32(edit.tangent_velocity + u.dot(velocity));
            cold.speed_v.0[i] = flush_subnormal_f32(v.dot(velocity));
            cold.spin_speed.0[i] = spin;
            finite(cold.speed.0[i].is_finite() && cold.speed_v.0[i].is_finite())?;
            self.has_speed = true;
        }
        Ok(())
    }
    // A static side contributes neither linear nor angular response. Resolve
    // the side once outside the point loop and retain the shared SPD2 policy.
    #[inline(always)]
    pub(super) fn static_basis<S: Simd>(&self, s: S, static_a: bool) -> StaticBasis<S> {
        let n = self.normal.read(s);
        let u = self.u.read(s);
        let arm = if static_a {
            self.center_rb.read(s)
        } else {
            self.center_ra.read(s)
        };
        let v = n.cross(u).flush();
        let mut moments = [arm; 4];
        for (dst, pt) in moments.iter_mut().zip(&self.points[..self.max_points]) {
            *dst = if static_a {
                pt.rb.read(s)
            } else {
                pt.ra.read(s)
            }
            .cross(n);
        }
        StaticBasis {
            n,
            u,
            v,
            arm,
            moments,
            ru: arm.cross(u),
            rv: arm.cross(v),
        }
    }

    #[inline(always)]
    pub(super) fn refresh_static<S: Simd>(
        &mut self,
        s: S,
        body: FullMass<S>,
        mask: S::Mask,
        changed: &[bool; W],
        basis: &StaticBasis<S>,
    ) {
        let StaticBasis {
            n,
            u,
            v,
            arm,
            moments,
            ru,
            rv,
        } = *basis;
        let z = X::splat(s, 0.);
        let one = X::splat(s, 1.);
        let linear = n.dot(n.had(body.mass));
        let count = self.count.read(s);
        for (k, pt) in self.points[..self.max_points].iter_mut().enumerate() {
            let r = moments[k];
            let diag = linear + r.dot(body.inertia.mul(r));
            let valid = diag.gt(z);
            let value = (one / diag.when(valid, one)).when(valid, z);
            let live = s.mask_and(mask, count.gt(X::splat(s, k as f32)));
            pt.mass.store(s, value.when(live, pt.mass.read(s)));
        }
        if self.resistance {
            let diag = n.dot(body.inertia.mul(n));
            let valid = diag.gt(z);
            let spin = (one / diag.when(valid, one)).when(valid, z);
            let live = s.mask_and(mask, count.gt(z));
            self.spin_mass
                .store(s, spin.when(live, self.spin_mass.read(s)));
        }
        let x = u.had(body.mass) + body.inertia.mul(ru).cross(arm);
        let y = v.had(body.mass) + body.inertia.mul(rv).cross(arm);
        let xx = u.dot(x).lanes::<W>();
        let xy = v.dot(x).lanes::<W>();
        let yy = v.dot(y).lanes::<W>();
        for (i, &update) in changed.iter().enumerate() {
            if update && self.count.0[i] != 0. {
                let tm = crate::mass::solve_spd2(SymMat2 {
                    xx: xx[i],
                    xy: xy[i],
                    yy: yy[i],
                });
                self.tangent_mass_xx.0[i] = tm.xx;
                self.tangent_mass_xy.0[i] = tm.xy;
                self.tangent_mass_yy.0[i] = tm.yy;
            }
        }
    }
    // Keep the scalar response order (linear, A, B). Only the final SPD2
    // factorization needs the shared double-precision singularity policy.
    #[cfg_attr(not(debug_assertions), inline(always))]
    pub(super) fn refresh_mass<S: Simd>(
        &mut self,
        s: S,
        mut a: Option<FullMass<S>>,
        mut b: Option<FullMass<S>>,
        mask: S::Mask,
        changed: &[bool; W],
    ) {
        if self.max_points == 0 {
            return;
        }
        if !self.has_paired && !self.has_rolling && !self.scaled {
            match (a, b) {
                (None, Some(m)) => {
                    return self.refresh_static(s, m, mask, changed, &self.static_basis(s, true));
                }
                (Some(m), None) => {
                    return self.refresh_static(s, m, mask, changed, &self.static_basis(s, false));
                }
                _ => {}
            }
        }
        if self.scaled
            && let Some(cold) = self.cold.as_deref()
        {
            if let Some(m) = a {
                a = Some(m.scaled(cold.mass_scale[0].read(s), cold.inertia_scale[0].read(s)));
            }
            if let Some(m) = b {
                b = Some(m.scaled(cold.mass_scale[1].read(s), cold.inertia_scale[1].read(s)));
            }
        }
        let z = X::splat(s, 0.);
        let one = X::splat(s, 1.);
        let zero = V(z, z, z);
        #[inline(always)]
        fn positive_inverse<S: Simd>(x: X<S>, z: X<S>, one: X<S>) -> X<S> {
            let valid = x.gt(z);
            (one / x.when(valid, one)).when(valid, z)
        }
        let (mass, tensor) = match (a, b) {
            (Some(x), Some(y)) => {
                let (p, q) = (x.inertia, y.inertia);
                (x.mass + y.mass, M(p.0 + q.0, p.1 + q.1, p.2 + q.2))
            }
            (Some(m), None) | (None, Some(m)) => (m.mass, m.inertia),
            (None, None) => return,
        };
        let n = self.normal.read(s);
        let u = self.u.read(s);
        let v = n.cross(u).flush();
        let linear = n.dot(n.had(mass));
        let count = self.count.read(s);
        let paired = if self.has_paired {
            self.paired.read(s).gt(z)
        } else {
            z.gt(one)
        };
        let mut prev = [zero; 2];
        for (k, pt) in self.points[..self.max_points].iter_mut().enumerate() {
            let mut diag = linear;
            let mut cross = linear;
            for (side, (body, arm)) in [(a, &pt.ra), (b, &pt.rb)].into_iter().enumerate() {
                if let Some(m) = body {
                    let r = arm.read(s).cross(n);
                    let ir = m.inertia.mul(r);
                    diag = diag + r.dot(ir);
                    if self.has_paired {
                        if k % 2 == 0 {
                            prev[side] = r;
                        } else {
                            cross = cross + prev[side].dot(ir);
                        }
                    }
                }
            }
            let mut value = positive_inverse(diag, z, one);
            if self.has_paired {
                let valid = s.mask_and(diag.gt(z), s.mask_not(diag.gt(X::splat(s, f32::MAX))));
                value = diag.when(valid, z).when(paired, value);
                if k % 2 == 1 {
                    let col = &mut self.coupling[k / 2];
                    col.store(s, cross.when(s.mask_and(paired, mask), col.read(s)));
                }
            }
            let live = s.mask_and(mask, count.gt(X::splat(s, k as f32)));
            pt.mass.store(s, value.when(live, pt.mass.read(s)));
        }
        let ra = match a {
            Some(m) => Some((m.inertia, self.center_ra.read(s))),
            None => None,
        };
        let rb = match b {
            Some(m) => Some((m.inertia, self.center_rb.read(s))),
            None => None,
        };
        // These transforms must stay inside the target-feature dispatch even
        // when the generic mass refresh is too large for closure inlining.
        #[inline(always)]
        fn response<S: Simd>(
            x: V<S>,
            mass: V<S>,
            ra: Option<(M<S>, V<S>)>,
            rb: Option<(M<S>, V<S>)>,
        ) -> V<S> {
            let mut r = x.had(mass);
            if let Some((t, arm)) = ra {
                r = r + t.mul(arm.cross(x)).cross(arm);
            }
            if let Some((t, arm)) = rb {
                r = r + t.mul(arm.cross(x)).cross(arm);
            }
            r
        }
        #[inline(always)]
        fn plane<S: Simd, const W: usize>(
            u: V<S>,
            v: V<S>,
            x: V<S>,
            y: V<S>,
        ) -> impl Fn(usize) -> SymMat2 {
            let xx = u.dot(x).lanes::<W>();
            let xy = v.dot(x).lanes::<W>();
            let yy = v.dot(y).lanes::<W>();
            move |i: usize| {
                crate::mass::solve_spd2(SymMat2 {
                    xx: xx[i],
                    xy: xy[i],
                    yy: yy[i],
                })
            }
        }
        let tangent = plane::<S, W>(u, v, response(u, mass, ra, rb), response(v, mass, ra, rb));
        let rolling = if self.has_rolling {
            Some(plane::<S, W>(u, v, tensor.mul(u), tensor.mul(v)))
        } else {
            None
        };
        for (i, &update) in changed.iter().enumerate() {
            if !update || self.count.0[i] == 0. {
                continue;
            }
            let tm = tangent(i);
            self.tangent_mass_xx.0[i] = tm.xx;
            self.tangent_mass_xy.0[i] = tm.xy;
            self.tangent_mass_yy.0[i] = tm.yy;
            if let Some(roll) = &rolling
                && let Some(cold) = self.cold.as_deref_mut()
                && (cold.rolling.0[i] > 0. || cold.roll.get(i) != Vec3::ZERO)
            {
                let rm = roll(i);
                cold.roll_mass_xx.0[i] = rm.xx;
                cold.roll_mass_xy.0[i] = rm.xy;
                cold.roll_mass_yy.0[i] = rm.yy;
            }
        }
        let live = s.mask_and(mask, count.gt(z));
        let spin = positive_inverse(n.dot(tensor.mul(n)), z, one);
        self.spin_mass
            .store(s, spin.when(live, self.spin_mass.read(s)));
        if self.has_paired {
            let mut balanced = s.mask_and(paired, linear.gt(z));
            for (t, arm) in [ra, rb].into_iter().flatten() {
                let r = t.mul(arm.cross(n));
                balanced = s.mask_and(
                    balanced,
                    s.mask_and(r.0.eq(z), s.mask_and(r.1.eq(z), r.2.eq(z))),
                );
            }
            if self.has_balanced || s.any_true(s.mask_and(live, balanced)) {
                // Paired lanes reserve this column before integration.
                let col = &mut self
                    .cold
                    .as_deref_mut()
                    .expect("prepared paired column")
                    .balanced;
                col.store(s, one.when(balanced, z).when(live, col.read(s)));
                self.has_balanced = true;
            }
        }
    }
    #[inline(always)]
    pub(super) fn record_point_speeds<S: Simd>(&mut self, speeds: &[X<S>; 4], active: &[bool; W]) {
        let Some(cold) = self.cold.as_deref_mut() else {
            return;
        };
        let count = self.max_points;
        for (k, sp) in speeds.iter().enumerate().take(count) {
            let inc = policy::impact_speed(*sp, cold.force_delta[k].read(sp.0)).lanes::<W>();
            for i in 0..W {
                if active[i] && cold.measure.0[i] != 0. && inc[i] > 0.0 {
                    cold.incoming[k].0[i] = max_f32(cold.incoming[k].0[i], inc[i]);
                    cold.approach.0[i] = max_f32(cold.approach.0[i], inc[i]);
                }
            }
        }
    }
    pub(super) fn reset(&mut self, len: usize) -> Res {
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
                cold.bounced.fill(false);
            }
            if self.has_speed {
                cold.speed = Default::default();
                cold.speed_v = Default::default();
                cold.spin_speed = Default::default();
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
        self.scaled = false;
        self.disabled.fill(0);
        for p in &mut self.points {
            p.extra_load = Default::default();
            p.reported = Default::default();
        }
        // pack writes every hot column, including unused points. Only inactive
        // lanes lack a new contact. Clear them before any wide predicate.
        for i in len..W {
            self.pack(i, &Contact::default())?;
        }
        Ok(())
    }
    #[inline]
    fn pack_soft(&mut self, i: usize, count: usize, soft: Softness) -> Res {
        if count > 0 {
            let soft_arr = [soft.bias_rate, soft.mass_scale, soft.impulse_scale];
            if !self.has_soft {
                self.soft_scalar = soft_arr;
                self.has_soft = true;
            } else if self.uniform_soft && soft_arr != self.soft_scalar {
                let cold = self.cold.try_get_or_init()?;
                cold.soft_bias_rate = Column([self.soft_scalar[0]; W]);
                cold.soft_mass_scale = Column([self.soft_scalar[1]; W]);
                cold.soft_impulse_scale = Column([self.soft_scalar[2]; W]);
                cold.soft_bias_rate.0[i] = soft_arr[0];
                cold.soft_mass_scale.0[i] = soft_arr[1];
                cold.soft_impulse_scale.0[i] = soft_arr[2];
                self.uniform_soft = false;
            } else if !self.uniform_soft {
                let cold = self.cold.try_get_or_init()?;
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
        Ok(())
    }

    // No rolling, restitution, hit sampling, point masking or local frame
    // conversion. Emit normal rows directly and keep only arms for the centroid.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn prepare_direct(
        &mut self,
        i: usize,
        m: &Manifold3d,
        a: &Rigid,
        b: &Rigid,
        static_a: bool,
        full_b: bool,
        soft: Softness,
        friction: f32,
        paired: bool,
        lambda: &[f32; 4],
        scale: f32,
        slide: Vec3,
        spin: f32,
        _mode: SimdMode,
    ) -> Res {
        let n = m.normal;
        let count = m.point_count as usize;
        let (ia, ib) = (a.inv_i.xx, b.inv_i.xx);
        let apply_b = |x: Vec3| if full_b { b.inv_i.mul_vec3(x) } else { x * ib };
        let linear_mass = if static_a {
            b.inv_mass
        } else {
            a.inv_mass + b.inv_mass
        };
        let linear = n.dot(product(n, linear_mass));
        let mut arms = [(Vec3::ZERO, Vec3::ZERO); 4];
        let (mut ra, mut rb, mut sum) = (Vec3::ZERO, Vec3::ZERO, 0.);
        let mut previous = (Vec3::ZERO, Vec3::ZERO);
        let rot_a = a.rotation != Quat::IDENTITY;
        let rot_b = b.rotation != Quat::IDENTITY;
        for (k, p) in m.points().iter().enumerate() {
            let x = if rot_a {
                a.rotation.rotate(p.local_anchor_a)
            } else {
                p.local_anchor_a
            };
            let y = if rot_b {
                b.rotation.rotate(p.local_anchor_b)
            } else {
                p.local_anchor_b
            };
            arms[k] = (x, y);
            let gap = p.separation;
            let weight = if gap > 0. {
                1. / (1. + gap * 1000.)
            } else {
                1.
            };
            sum += weight;
            ra += x * weight;
            rb += y * weight;
            let u = if static_a { Vec3::ZERO } else { x.cross(n) };
            let v = y.cross(n);
            let response = |ua: Vec3, vb: Vec3| {
                if static_a {
                    linear + vb.dot(apply_b(v))
                } else {
                    linear + ua.dot(u * ia) + vb.dot(v * ib)
                }
            };
            let diag = response(u, v);
            let mass = if paired {
                if k % 2 == 0 {
                    previous = (u, v);
                } else {
                    self.coupling[k / 2].0[i] = response(previous.0, previous.1);
                }
                if diag > 0. && diag.is_finite() {
                    diag
                } else {
                    0.
                }
            } else {
                inv(diag)
            };
            let dst = &mut self.points[k];
            dst.separation.0[i] = p.separation;
            dst.ra.set(i, x);
            dst.rb.set(i, y);
            dst.mass.0[i] = mass;
            dst.lambda.0[i] = if mass == 0. {
                0.
            } else if scale == 1. {
                lambda[k]
            } else {
                flush_subnormal_f32(lambda[k] * scale)
            };
        }
        for dst in &mut self.points[count..] {
            dst.separation.0[i] = 0.;
            dst.ra.set(i, Vec3::ZERO);
            dst.rb.set(i, Vec3::ZERO);
            dst.mass.0[i] = 0.;
            dst.lambda.0[i] = 0.;
        }
        let (ra, rb) = centroid(n, ra, rb, sum, count);
        let lengths = lever_arms(n, ra, rb, count, |k| arms[k]);
        for (dst, arm) in self.points.iter_mut().zip(lengths) {
            dst.arm.0[i] = arm;
        }
        let u = if n.z == 0. {
            Vec3::new(n.y, -n.x, 0.)
        } else {
            build_orthonormal_basis(n).0
        };
        let v = n.cross(u).flush_subnormal();
        let tm = plane_mass(u, v, |x| {
            let mut t = product(x, linear_mass);
            if !static_a {
                t += (ra.cross(x) * ia).cross(ra);
            }
            t + apply_b(rb.cross(x)).cross(rb)
        });
        let tangent = project_range(slide, tm, n, u, v);
        let spin_mass = inv(n.dot(if static_a { apply_b(n) } else { n * (ia + ib) }));
        let spin = if spin_mass == 0. { 0. } else { spin };
        self.spin_mass.0[i] = spin_mass;
        self.spin.0[i] = spin;
        self.resistance |= spin != 0. || (count > 1 && friction > 0.);
        self.normal.set(i, n);
        self.friction.0[i] = friction;
        self.peak.0[i] = 0.;
        self.substep_peak.0[i] = 0.;
        self.count.0[i] = count as f32;
        self.max_points = self.max_points.max(count);
        self.u.set(i, u);
        self.tangent_u.0[i] = flush_subnormal_f32(u.dot(tangent));
        self.tangent_v.0[i] = flush_subnormal_f32(v.dot(tangent));
        self.tangent_mass_xx.0[i] = tm.xx;
        self.tangent_mass_xy.0[i] = tm.xy;
        self.tangent_mass_yy.0[i] = tm.yy;
        self.center_ra.set(i, ra);
        self.center_rb.set(i, rb);
        self.pack_soft(i, count, soft)?;
        if paired {
            let cold = self.cold.try_get_or_init()?;
            self.has_paired = true;
            self.paired.0[i] = 1.;
            if linear > 0.
                && (static_a || ra.cross(n) * ia == Vec3::ZERO)
                && apply_b(rb.cross(n)) == Vec3::ZERO
            {
                self.has_balanced = true;
                cold.balanced.0[i] = 1.;
            }
        }
        Ok(())
    }
    pub(super) fn pack(&mut self, i: usize, c: &Contact) -> Res {
        self.peak.0[i] = 0.;
        self.substep_peak.0[i] = 0.;
        self.friction.0[i] = c.friction;
        self.spin.0[i] = c.spin;
        self.count.0[i] = c.count as f32;
        self.max_points = self.max_points.max(c.count);

        let measure = c.measure || c.restitution > 0.;
        let rolling = c.rolling != 0. || c.roll != Vec3::ZERO;
        let skin = c.rad_a > 0. || c.rad_b > 0.;
        if measure || c.restitution > 0. || c.speed != 0. || c.twist != 0. || rolling || skin {
            let cold = self.cold.try_get_or_init()?;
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
        self.pack_mass(i, c)?;
        self.pack_soft(i, c.count, c.soft)?;
        self.normal.set(i, c.normal);
        self.u.set(i, c.u);
        self.tangent_u.0[i] = flush_subnormal_f32(c.u.dot(c.tangent));
        self.tangent_v.0[i] = flush_subnormal_f32(c.v.dot(c.tangent));
        self.center_ra.set(i, c.center.ra);
        self.center_rb.set(i, c.center.rb);
        for (p, v) in self.points.iter_mut().zip(c.points) {
            p.separation.0[i] = v.separation;
            p.ra.set(i, v.ra);
            p.rb.set(i, v.rb);
            p.arm.0[i] = v.arm;
            p.lambda.0[i] = v.lambda;
        }
        Ok(())
    }
    pub(super) fn pack_mass(&mut self, i: usize, c: &Contact) -> Res {
        self.spin_mass.0[i] = c.spin_mass;
        if c.balanced {
            let cold = self.cold.try_get_or_init()?;
            cold.balanced.0[i] = 1.;
            self.has_balanced = true;
        } else if self.has_balanced
            && let Some(cold) = self.cold.as_deref_mut()
        {
            cold.balanced.0[i] = 0.;
        }
        if c.paired {
            self.cold.try_get_or_init()?;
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
        Ok(())
    }
}

impl<const W: usize> PointColumns<W> {
    #[inline(always)]
    pub(super) fn arms<S: Simd>(&self, s: S) -> (V<S>, V<S>) {
        (self.ra.read(s), self.rb.read(s))
    }
}

impl<const W: usize> Patch<W> {
    pub(super) fn write_warm(&self, i: usize, h: f32, w: &mut Warm) -> bool {
        w.bounced =
            self.has_restitution && self.cold.as_deref().is_some_and(|cold| cold.bounced[i]);
        let mask = self.disabled[i];
        let mut src = 0;
        for k in 0..4 {
            // Geometry keeps the original ordering even when a hook disables points.
            if mask & (1 << k) != 0 || src >= self.count.0[i] as usize {
                w.lambda[k] = 0.;
                w.reported[k] = 0.;
                continue;
            }
            let point = &self.points[src];
            w.lambda[k] = point.lambda.0[i];
            w.reported[k] = flush_subnormal_f32(point.reported.0[i]);
            src += 1;
        }
        let u = self.u.get(i);
        let v = self.normal.get(i).cross(u).flush_subnormal();
        w.slide = (u * self.tangent_u.0[i] + v * self.tangent_v.0[i]).flush_subnormal();
        w.spin = self.spin.0[i];
        w.roll = if self.has_rolling {
            self.cold.as_deref().map_or(Vec3::ZERO, |c| c.roll.get(i))
        } else {
            Vec3::ZERO
        };
        // A SIMD batch can mix scaled and ordinary contacts. Invalidate only this lane.
        let scaled = self.scaled
            && self.cold.as_deref().is_some_and(|c| {
                c.mass_scale
                    .iter()
                    .chain(&c.inertia_scale)
                    .any(|scale| scale.0[i] != 1.)
            });
        w.last_h = baryx_core::hooks::contact_cache_step(h, scaled);
        w.lambda.iter().chain(&w.reported).all(|v| v.is_finite())
            && w.slide.is_finite()
            && w.roll.is_finite()
            && w.spin.is_finite()
    }
}

// The contact frame is frozen during TGS. Only the world inertia changes.
pub(super) struct StaticBasis<S: Simd> {
    n: V<S>,
    u: V<S>,
    v: V<S>,
    arm: V<S>,
    moments: [V<S>; 4],
    ru: V<S>,
    rv: V<S>,
}
