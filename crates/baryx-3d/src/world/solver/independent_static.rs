//! Fuse the substeps of disjoint, single-contact island components.
use super::*;

// The plan packs at most 128 states. Verify its existing lane ownership
// before changing loop order, without constructing another graph.
pub(super) fn eligible<const W: usize>(g: &IslandGroup<W>, cfg: SolverConfig) -> bool {
    if g.modified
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
        if b.static_a == b.static_b
            || !b.uniform
            || b.has_invalid
            || b.bounce
            || b.data.extra_len != 0
            || b.data.first.scaled
        {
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
            let live = &indices[..batch.len];
            let Rate { steps, iters } = batch.rate[0];
            for step in 0..steps {
                for (v, &i) in lanes.iter_mut().zip(live) {
                    g.budgets[i].integrate_velocity(v);
                    if cfg.enable_sleeping && step + 1 == steps {
                        g.free[i] = (v.lin_vel, v.ang_vel);
                    }
                }
                macro_rules! pass {
                    ($phase:ident,$iter:expr) => {{
                        macro_rules! solve {
                            ($mass:ty) => {
                                if batch.static_a {
                                    batch.run_contact::<S, $mass, StaticSideA, { Pass::$phase as u8 }, _, _>(
                                        s, &mut DummyIo, &mut lanes, step, $iter, cfg,
                                    );
                                } else {
                                    // Use the regular static read (identity rotation) for B.
                                    let mut fixed = LocalIo { states: &[], indices: [STATIC_DUMMY_ENCODED; W] };
                                    batch.run_contact::<S, $mass, DynSideA<S, $mass>, { Pass::$phase as u8 }, _, _>(
                                        s, &mut lanes, &mut fixed, step, $iter, cfg,
                                    );
                                }
                            };
                        }
                        if batch.isotropic {
                            solve!(IsoMass<S>);
                        } else {
                            solve!(FullMass<S>);
                        }
                    }};
                }
                if cfg.enable_warm_starting {
                    pass!(Warm, 0);
                }
                if step == 0 {
                    sanitize(&mut lanes[..batch.len]);
                }
                for iter in 0..iters {
                    pass!(Push, iter);
                }
                // Scatter the inertia directly while each integrated body is hot.
                // The ownership check above makes a second endpoint scan redundant.
                let mut changed = [false; W];
                let mass = if batch.static_a {
                    &mut batch.b
                } else {
                    &mut batch.a
                };
                for (lane, (v, &i)) in lanes.iter_mut().zip(live).enumerate() {
                    let r = &mut g.budgets[i];
                    if r.integrate_position(v) && r.rotating && r.refresh_inertia(v, step + 1) {
                        mass.set_inv_i(lane, r.inv_i);
                        changed[lane] = true;
                    }
                }
                if changed.contains(&true) {
                    let m = FullMass::read(s, mass);
                    let (a, b) = if batch.static_a {
                        (None, Some(m))
                    } else {
                        (Some(m), None)
                    };
                    let mask = X::load::<W>(s, |i| u8::from(changed[i]) as f32).gt(X::splat(s, 0.));
                    batch.data.first.refresh_mass(s, a, b, mask, &changed);
                }
                for iter in 0..iters {
                    pass!(Relax, iter);
                }
                pass!(Finish, 1);
            }
            for (v, &i) in lanes.iter_mut().zip(live) {
                g.budgets[i].finish_motion(v);
                g.states[i] = *v;
            }
        }
    }
}
