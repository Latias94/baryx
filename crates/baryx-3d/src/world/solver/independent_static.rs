//! Fuse the substeps of disjoint, single-contact island components.
use super::*;

// The plan packs at most 128 states. Verify its existing lane ownership
// before changing loop order, without constructing another graph.
pub(super) fn eligible<const W: usize>(g: &IslandGroup<W>, cfg: SolverConfig) -> bool {
    if !cfg.enable_warm_starting
        || g.modified
        || cfg.enable_determinism_log
        || g.contacts.len == 0
        || g.spherical.len != 0
        || g.joints.len != 0
        || g.states.len() > 128
    {
        return false;
    }
    let mut seen = 0u128;
    for b in &g.contacts.items[..g.contacts.len] {
        let patches_ok = ::core::iter::once(&b.data.first)
            .chain(&b.data.extra[..b.data.extra_len])
            .all(|p| !p.scaled && !p.has_paired && !p.has_rolling);
        if b.static_a == b.static_b || !b.uniform || b.has_invalid || b.bounce || !patches_ok {
            return false;
        }
        let ids = if b.static_a { &b.states.1 } else { &b.states.0 };
        for &id in &ids[..b.len] {
            if !is_dynamic_state(id) {
                return false;
            }
            let i = decode_state_index(id);
            if i >= g.states.len() || seen & (1u128 << i) != 0 {
                return false;
            }
            let r = &g.budgets[i];
            if r.bits != 0
                || r.motion.linear != f32::MAX
                || r.motion.angular != f32::MAX
                || step::invalid_state(&g.states[i])
            {
                return false;
            }
            seen |= 1u128 << i;
        }
    }
    seen.count_ones() as usize == g.states.len()
}

pub(super) struct IndependentStaticBatch<'a, const W: usize> {
    pub(super) group: &'a mut IslandGroup<W>,
    pub(super) cfg: SolverConfig,
}
impl<const W: usize> SimdDispatch for IndependentStaticBatch<'_, W> {
    type Output = ();
    #[inline(always)]
    fn call<S: Simd>(self, s: S) {
        if S::LANES != W {
            return;
        }
        let Self { group: g, cfg } = self;
        #[cfg(test)]
        {
            g.fused = true;
        }
        for batch in &mut g.contacts.items[..g.contacts.len] {
            let mut lanes = [BodyState3d::default(); W];
            let mut indices = [0usize; W];
            let ids = if batch.static_a {
                &batch.states.1
            } else {
                &batch.states.0
            };
            for (lane, &id) in ids[..batch.len].iter().enumerate() {
                let i = decode_state_index(id);
                indices[lane] = i;
                lanes[lane] = g.states[i];
            }
            if batch.isotropic {
                solve::<S, IsoMass<S>, W>(
                    s,
                    cfg,
                    batch,
                    &mut lanes,
                    &indices,
                    &mut g.budgets,
                    &mut g.free,
                );
            } else {
                solve::<S, FullMass<S>, W>(
                    s,
                    cfg,
                    batch,
                    &mut lanes,
                    &indices,
                    &mut g.budgets,
                    &mut g.free,
                );
            }
            for (v, &i) in lanes.iter_mut().zip(&indices[..batch.len]) {
                g.budgets[i].finish_motion(v);
                g.states[i] = *v;
            }
        }
    }
}

// Only the gyro and axis-angle routines need a scalar angular view. The
// constraint passes operate directly on one wide body, including its pose.
struct IndependentStaticState<S: Simd, C: ContactMass<S>> {
    body: ContactBody<S, C>,
    dv: V<S>,
    damping: X<S>,
    basis: StaticBasis<S>,
}

#[cfg_attr(not(debug_assertions), inline(always))]
fn solve<S: Simd, C: ContactMass<S>, const W: usize>(
    s: S,
    cfg: SolverConfig,
    batch: &mut Batch<W, Patches<W>>,
    lanes: &mut [BodyState3d; W],
    indices: &[usize; W],
    budgets: &mut [Budget],
    free: &mut [(Vec3, Vec3)],
) {
    let live = &indices[..batch.len];
    let active = from_fn(|i| i < batch.len);
    let all = batch.len == W;
    let h = batch.h.read(s);
    let one = X::splat(s, 1.);
    let mass = if batch.static_a { &batch.b } else { &batch.a };
    let mut state = IndependentStaticState {
        body: ContactBody::<S, C>::gather(s, mass, lanes, true),
        dv: V::load::<W>(s, |i| budgets[indices[i]].linear) * h,
        damping: one / (one + h * X::load::<W>(s, |i| budgets[indices[i]].linear_damping)),
        basis: batch.data.first.static_basis(s, batch.static_a),
    };
    let z = X::splat(s, 0.);
    let zero = V(z, z, z);
    let mut fixed = ContactBody {
        v: zero,
        w: zero,
        p: zero,
        q: zero,
        qw: one,
        m: C::read(s, &Mass::<W>::default()),
    };
    let Rate { steps, iters } = batch.rate[0];
    for step in 0..steps {
        let body = &mut state.body;
        body.v = ((body.v + state.dv) * state.damping).flush();
        let mut omega = body.w.lanes::<W>();
        for (k, &i) in live.iter().enumerate() {
            omega[k] = budgets[i].angular_velocity(omega[k], lanes[k].delta_rot);
        }
        body.w = V::load::<W>(s, |k| omega[k]);
        if cfg.enable_sleeping && step + 1 == steps {
            let linear = body.v.lanes::<W>();
            for (k, &i) in live.iter().enumerate() {
                free[i] = (linear[k], omega[k]);
            }
        }
        // Move the vector value through the existing side policy. The static
        // endpoint has zero inverse mass and an identity rotation throughout.
        macro_rules! pass {
            ($kernel:ident, $($arg:expr),*) => {{
                if batch.data.extra_len == 0 {
                    let c = &mut batch.data.first;
                    if batch.static_a {
                        $kernel(s, c, &mut StaticSideA, &mut state.body, $($arg),*);
                    } else {
                        fixed.v = zero;
                        fixed.w = zero;
                        let mut a = DynSideA(state.body);
                        $kernel(s, c, &mut a, &mut fixed, $($arg),*);
                        state.body = a.0;
                    }
                } else {
                    for c in ::core::iter::once(&mut batch.data.first)
                        .chain(&mut batch.data.extra[..batch.data.extra_len])
                    {
                        if batch.static_a {
                            $kernel(s, c, &mut StaticSideA, &mut state.body, $($arg),*);
                        } else {
                            fixed.v = zero;
                            fixed.w = zero;
                            let mut a = DynSideA(state.body);
                            $kernel(s, c, &mut a, &mut fixed, $($arg),*);
                            state.body = a.0;
                        }
                    }
                }
            }};
        }
        pass!(patch_warm, step, h, &active, step != 0);
        // Preserve the same exceptional-lane quarantine as the shared path.
        let finite = |v: V<S>| {
            let d = v * z;
            s.mask_and(d.0.eq(z), s.mask_and(d.1.eq(z), d.2.eq(z)))
        };
        if step == 0
            && s.any_true(s.mask_not(s.mask_and(finite(state.body.v), finite(state.body.w))))
        {
            state.body.scatter(lanes, &active, all);
            sanitize(&mut lanes[..batch.len]);
            state.body = ContactBody::gather(s, mass, lanes, true);
        }
        for _ in 0..iters {
            pass!(patch_push, h, cfg, &active, all, step != 0);
        }
        let body = &mut state.body;
        let mut changed = [false; W];
        // This bound lies strictly inside every default linear and rigid
        // speed cap. Exceptional lanes use the original guarded integrator.
        let regular = s.mask_and(
            X::splat(s, MAX_LINEAR_SPEED_3D * MAX_LINEAR_SPEED_3D * 0.25).gt(body.v.dot(body.v)),
            X::splat(s, 1.0e28).gt(body.w.dot(body.w)),
        );
        if !s.any_true(s.mask_not(regular)) {
            body.p = body.p + body.v * h;
            let mut angular = body.w.lanes::<W>();
            for (k, &i) in live.iter().enumerate() {
                let r = &mut budgets[i];
                let v = &mut lanes[k];
                v.ang_vel = clamp_vec3_speed(angular[k], r.angular_cap());
                angular[k] = v.ang_vel;
                if integrate_rotation(v, r.h, false) && r.rotating && r.refresh_inertia(v, step + 1)
                {
                    changed[k] = true;
                }
            }
            body.w = V::load::<W>(s, |k| angular[k]);
            body.q = V::load::<W>(s, |k| {
                let q = lanes[k].delta_rot;
                Vec3::new(q.x, q.y, q.z)
            });
            body.qw = X::load::<W>(s, |k| lanes[k].delta_rot.w);
        } else {
            body.scatter(lanes, &active, all);
            let positions = body.p.lanes::<W>();
            for (k, &i) in live.iter().enumerate() {
                let r = &mut budgets[i];
                let v = &mut lanes[k];
                v.delta_pos = positions[k];
                if r.integrate_position(v) && r.rotating && r.refresh_inertia(v, step + 1) {
                    changed[k] = true;
                }
            }
            let previous = body.m;
            *body = ContactBody::gather(s, mass, lanes, true);
            body.m = previous;
        }
        if changed.contains(&true) {
            // Only the budget and this body own the evolving inertia. The
            // prepared columns are immutable until the next tick. Load each
            // symmetric component once, without allocating extra mass columns.
            let tensors = from_fn::<_, W, _>(|i| budgets[indices[i]].inv_i);
            let xx = X::load::<W>(s, |i| tensors[i].xx);
            let xy = X::load::<W>(s, |i| tensors[i].xy);
            let xz = X::load::<W>(s, |i| tensors[i].xz);
            let yy = X::load::<W>(s, |i| tensors[i].yy);
            let yz = X::load::<W>(s, |i| tensors[i].yz);
            let zz = X::load::<W>(s, |i| tensors[i].zz);
            let inertia = M(V(xx, xy, xz), V(xy, yy, yz), V(xz, yz, zz));
            body.m.set_inertia(inertia);
            let response = FullMass {
                mass: body.m.linear_vec(),
                inertia,
            };
            let mask = X::load::<W>(s, |i| u8::from(changed[i]) as f32).gt(z);
            batch
                .data
                .first
                .refresh_static(s, response, mask, &changed, &state.basis);
            for extra in &mut batch.data.extra[..batch.data.extra_len] {
                let extra_basis = extra.static_basis(s, batch.static_a);
                extra.refresh_static(s, response, mask, &changed, &extra_basis);
            }
        }
        for _ in 0..iters {
            pass!(patch_relax, h, cfg, &active, all, true);
        }
        pass!(patch_finish, 1, cfg, &active, true);
    }
    state.body.scatter(lanes, &active, all);
    for (v, p) in lanes.iter_mut().zip(state.body.p.lanes::<W>()) {
        v.delta_pos = p;
    }
}
