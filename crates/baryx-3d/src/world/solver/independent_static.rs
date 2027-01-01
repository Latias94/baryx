//! Fuse the substeps of disjoint island components with one body edge each.
//! A lane may have any number of child manifolds. Eligibility, execution and
//! inertia refresh all visit the full live prefix of the batch arena.
use super::*;

// The plan packs at most 128 states. Verify its existing lane ownership
// before changing loop order, without constructing another graph.
pub(super) fn eligible<const W: usize>(g: &IslandGroup<W>, cfg: SolverConfig) -> u128 {
    if !cfg.enable_warm_starting
        || g.modified
        || cfg.enable_determinism_log
        || g.contacts.len == 0
        || g.spherical.len != 0
        || g.joints.len != 0
        || g.states.len() > 128
    {
        return 0;
    }
    let mut seen = 0u128;
    let mut eligible = 0u128;
    for b in &g.contacts.items[..g.contacts.len] {
        // Prove disjointness across *all* batches, including those left on the
        // staged path. A special lane excludes only its own complete batch.
        if b.static_a == b.static_b {
            return 0;
        }
        let mut normal = b.uniform
            && !b.has_invalid
            && !b.bounce
            && ::core::iter::once(&b.data.first)
                .chain(&g.contacts.arena.extra_patches[b.data.range()])
                .all(|p| !p.scaled && !p.has_paired && !p.has_rolling);
        let ids = if b.static_a { &b.states.1 } else { &b.states.0 };
        let mut mask = 0;
        for &id in &ids[..b.len] {
            if !is_dynamic_state(id) {
                return 0;
            }
            let i = decode_state_index(id);
            if i >= g.states.len() || seen & (1u128 << i) != 0 {
                return 0;
            }
            let r = &g.budgets[i];
            normal &= r.bits == 0
                && !r.sample
                && r.motion.linear == f32::MAX
                && r.motion.angular == f32::MAX
                && !step::invalid_state(&g.states[i]);
            mask |= 1u128 << i;
            seen |= 1u128 << i;
        }
        if normal {
            eligible |= mask;
        }
    }
    eligible
}

#[inline(always)]
pub(super) fn selected<const W: usize>(batch: &Batch<W, Patches<W>>, states: u128) -> bool {
    if states == 0 {
        return false;
    }
    let first = if batch.static_a {
        batch.states.1[0]
    } else {
        batch.states.0[0]
    };
    states & (1 << decode_state_index(first)) != 0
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
        for mut work in g.contacts.work(0..g.contacts.len) {
            let batch = &*work.batch;
            let len = batch.len;
            if !selected(batch, g.fused_states) {
                continue;
            }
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
                    &mut work,
                    &mut lanes,
                    &indices,
                    &mut g.budgets,
                    &mut g.free,
                );
            } else {
                solve::<S, FullMass<S>, W>(
                    s,
                    cfg,
                    &mut work,
                    &mut lanes,
                    &indices,
                    &mut g.budgets,
                    &mut g.free,
                );
            }
            for (v, &i) in lanes.iter_mut().zip(&indices[..len]) {
                g.budgets[i].finish_motion(v);
                g.states[i] = *v;
            }
        }
    }
}

// Gyroscopic solves and exceptional speeds retain the scalar guarded path.
struct IndependentStaticState<S: Simd, C: ContactMass<S>> {
    body: DynSideA<S, C>,
    dv: V<S>,
    damping: X<S>,
    basis: StaticBasis<S>,
}

#[cfg_attr(not(debug_assertions), inline(always))]
fn vec_eq<S: Simd>(s: S, a: V<S>, b: V<S>) -> S::Mask {
    s.mask_and(a.0.eq(b.0), s.mask_and(a.1.eq(b.1), a.2.eq(b.2)))
}

#[cfg_attr(not(debug_assertions), inline(always))]
fn vec_finite<S: Simd>(s: S, v: V<S>, z: X<S>) -> S::Mask {
    let d = v * z;
    s.mask_and(d.0.eq(z), s.mask_and(d.1.eq(z), d.2.eq(z)))
}

// Keep every SIMD pass free of closures so Release builds inline completely
// inside the caller's AVX2 target-feature boundary while Debug builds isolate
// each pass into its own small stack frame.
#[cfg_attr(not(debug_assertions), inline(always))]
#[allow(clippy::too_many_arguments)]
fn run_contact_pass<S: Simd, C: ContactMass<S>, const W: usize, const PASS: u8>(
    s: S,
    work: &mut Work<'_, W, Patches<W>>,
    state: &mut IndependentStaticState<S, C>,
    fixed: &mut ContactBody<S, C>,
    zero: V<S>,
    step: u32,
    h: X<S>,
    cfg: SolverConfig,
    active: &[bool; W],
    all: bool,
) {
    let batch = &mut *work.batch;
    for (c, cold) in work.cols.patches(&mut batch.data.first) {
        if !batch.static_a {
            fixed.v = zero;
            fixed.w = zero;
        }
        match decode_pass(PASS) {
            Pass::Warm => {
                if batch.static_a {
                    patch_warm(
                        s,
                        c,
                        cold,
                        &mut StaticSideA,
                        &mut state.body.0,
                        step,
                        h,
                        active,
                        step != 0,
                    );
                } else {
                    patch_warm(
                        s,
                        c,
                        cold,
                        &mut state.body,
                        fixed,
                        step,
                        h,
                        active,
                        step != 0,
                    );
                }
            }
            Pass::Push => {
                if batch.static_a {
                    patch_push(
                        s,
                        c,
                        cold,
                        &mut StaticSideA,
                        &mut state.body.0,
                        h,
                        cfg,
                        active,
                        all,
                        step != 0,
                    );
                } else {
                    patch_push(
                        s,
                        c,
                        cold,
                        &mut state.body,
                        fixed,
                        h,
                        cfg,
                        active,
                        all,
                        step != 0,
                    );
                }
            }
            Pass::Relax => {
                if batch.static_a {
                    patch_relax(
                        s,
                        c,
                        cold,
                        &mut StaticSideA,
                        &mut state.body.0,
                        h,
                        cfg,
                        active,
                        all,
                        true,
                    );
                } else {
                    patch_relax(
                        s,
                        c,
                        cold,
                        &mut state.body,
                        fixed,
                        h,
                        cfg,
                        active,
                        all,
                        true,
                    );
                }
            }
            Pass::Finish => {
                if batch.static_a {
                    patch_finish(
                        s,
                        c,
                        cold,
                        &mut StaticSideA,
                        &mut state.body.0,
                        1,
                        cfg,
                        active,
                        true,
                    );
                } else {
                    patch_finish(s, c, cold, &mut state.body, fixed, 1, cfg, active, true);
                }
            }
            Pass::Propagate => {}
        }
    }
}

#[cfg_attr(not(debug_assertions), inline(always))]
#[allow(clippy::too_many_arguments)]
fn integrate_and_refresh_step<S: Simd, C: ContactMass<S>, const W: usize>(
    s: S,
    step: u32,
    h: X<S>,
    cap: X<S>,
    gyro: bool,
    wide: bool,
    all: bool,
    active: &[bool; W],
    live: &[usize],
    indices: &[usize; W],
    initial: Option<(V<S>, X<S>, M<S>)>,
    current: &mut M<S>,
    work: &mut Work<'_, W, Patches<W>>,
    state: &mut IndependentStaticState<S, C>,
    lanes: &mut [BodyState3d; W],
    budgets: &mut [Budget],
) {
    let z = X::splat(s, 0.);
    let batch = &mut *work.batch;
    let mass = if batch.static_a {
        batch.b.with_extra(&work.masses[1])
    } else {
        batch.a.with_extra(&work.masses[0])
    };
    let body = &mut state.body.0;
    let mut changed = [false; W];
    // This bound lies strictly inside every default linear and rigid
    // speed cap. Exceptional lanes use the original guarded integrator.
    let regular = s.mask_and(
        X::splat(s, MAX_LINEAR_SPEED_3D * MAX_LINEAR_SPEED_3D * 0.25).gt(body.v.dot(body.v)),
        X::splat(s, 1.0e28).gt(body.w.dot(body.w)),
    );
    let speed_sq = body.w.dot(body.w);
    let tiny = s.mask_and(
        X::splat(s, f32::MIN_POSITIVE).gt(speed_sq),
        s.mask_not(s.mask_and(body.w.0.eq(z), s.mask_and(body.w.1.eq(z), body.w.2.eq(z)))),
    );
    let integrated = !s.any_true(s.mask_or(s.mask_not(regular), tiny)) && below_cap(s, body.w, cap);
    let rotated = if integrated {
        body.p = body.p + body.v * h;
        let rotated = integrate_wide(s, body, speed_sq, h);
        if gyro || !wide {
            store_rotations(body, lanes);
        }
        rotated
    } else {
        body.scatter(lanes, active, all);
        store_rotations(body, lanes);
        let positions = body.p.lanes::<W>();
        for (k, &i) in live.iter().enumerate() {
            lanes[k].delta_pos = positions[k];
            changed[k] = budgets[i].integrate_position(&mut lanes[k]);
        }
        let previous = body.m;
        *body = ContactBody::gather(s, &mass, lanes, true);
        body.m = previous;
        X::load::<W>(s, |k| u8::from(changed[k]) as f32).gt(z)
    };
    let rotated = s.mask_and(rotated, s.active_lanes_mask(batch.len));
    if s.any_true(rotated) {
        let bits = s.bitmask(rotated);
        if let Some((base, w, local)) = initial {
            let (xyz, w) = compose(body.q, body.qw, base, w);
            let next = rotate_tensor(s, xyz, w, local);
            let equal = s.mask_and(
                vec_eq(s, next.0, current.0),
                s.mask_and(vec_eq(s, next.1, current.1), vec_eq(s, next.2, current.2)),
            );
            let update = s.mask_and(rotated, s.mask_not(equal));
            let updates = s.bitmask(update);
            changed = from_fn(|k| updates & (1 << k) != 0);
            *current = M(
                next.0.when(update, current.0),
                next.1.when(update, current.1),
                next.2.when(update, current.2),
            );
        } else {
            for (k, &i) in live.iter().enumerate() {
                let r = &mut budgets[i];
                changed[k] =
                    bits & (1 << k) != 0 && r.rotating && r.refresh_inertia(&lanes[k], step + 1);
            }
            if changed.contains(&true) {
                *current = tensor(s, indices, budgets, |r| r.inv_i);
            }
        }
    }
    if changed.contains(&true) {
        let inertia = *current;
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
        for extra in &mut *work.cols.extra {
            let extra_basis = extra.static_basis(s, batch.static_a);
            extra.refresh_static(s, response, mask, &changed, &extra_basis);
        }
    }
}

#[cfg_attr(not(debug_assertions), inline(always))]
fn solve<S: Simd, C: ContactMass<S>, const W: usize>(
    s: S,
    cfg: SolverConfig,
    work: &mut Work<'_, W, Patches<W>>,
    lanes: &mut [BodyState3d; W],
    indices: &[usize; W],
    budgets: &mut [Budget],
    free: &mut [(Vec3, Vec3)],
) {
    let batch = &*work.batch;
    let live = &indices[..batch.len];
    let active = from_fn(|i| i < batch.len);
    let all = batch.len == W;
    let h = batch.h.read(s);
    let one = X::splat(s, 1.);
    let mass = if batch.static_a {
        batch.b.with_extra(&work.masses[1])
    } else {
        batch.a.with_extra(&work.masses[0])
    };
    let mut state = IndependentStaticState {
        body: DynSideA(ContactBody::<S, C>::gather(s, &mass, lanes, true)),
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
        m: C::read(
            s,
            &MassBase::<W>::default().with_extra(&MassExtra::default()),
        ),
    };
    let Rate { steps, iters } = batch.rate[0];
    let cap = X::splat(s, ::core::f32::consts::FRAC_PI_2) / h;
    let gyro = live
        .iter()
        .any(|&i| budgets[i].rotating && budgets[i].motion.gyro);
    let angular_damping =
        one / (one + h * X::load::<W>(s, |k| budgets[indices[k]].angular_damping));
    let no_torque = live.iter().all(|&i| budgets[i].torque == Vec3::ZERO);
    // Tiny inverse inertias require the scalar f64 rescaling in rotate_sym.
    let wide = no_torque
        && live.iter().all(|&i| {
            let r = &budgets[i];
            let m = r.local_inv_i;
            r.rotating && (m.xx >= 1e-12 || m.yy >= 1e-12 || m.zz >= 1e-12)
        });
    let initial = if wide {
        let base = V::load::<W>(s, |k| {
            let q = budgets[indices[k]].rotation;
            Vec3::new(q.x, q.y, q.z)
        });
        let w = X::load::<W>(s, |k| budgets[indices[k]].rotation.w);
        Some((base, w, tensor(s, indices, budgets, |r| r.local_inv_i)))
    } else {
        None
    };
    let mut current = mass.read_inertia(s);
    for step in 0..steps {
        let body = &mut state.body.0;
        body.v = ((body.v + state.dv) * state.damping).flush();
        let damped = body.w * angular_damping;
        if !gyro && no_torque && below_cap(s, damped, cap) {
            body.w = damped.flush();
        } else {
            let mut omega = body.w.lanes::<W>();
            for (k, &i) in live.iter().enumerate() {
                omega[k] = budgets[i].angular_velocity(omega[k], lanes[k].delta_rot);
            }
            body.w = V::load::<W>(s, |k| omega[k]);
        }
        if cfg.enable_sleeping && step + 1 == steps {
            let linear = body.v.lanes::<W>();
            let omega = body.w.lanes::<W>();
            for (k, &i) in live.iter().enumerate() {
                free[i] = (linear[k], omega[k]);
            }
        }
        // Move the vector value through the existing side policy. The static
        // endpoint has zero inverse mass and an identity rotation throughout.
        run_contact_pass::<S, C, W, { Pass::Warm as u8 }>(
            s, work, &mut state, &mut fixed, zero, step, h, cfg, &active, all,
        );
        // Preserve the same exceptional-lane quarantine as the shared path.
        if step == 0
            && s.any_true(s.mask_not(s.mask_and(
                vec_finite(s, state.body.0.v, z),
                vec_finite(s, state.body.0.w, z),
            )))
        {
            state.body.0.scatter(lanes, &active, all);
            sanitize(&mut lanes[..work.batch.len]);
            let batch = &*work.batch;
            let mass = if batch.static_a {
                batch.b.with_extra(&work.masses[1])
            } else {
                batch.a.with_extra(&work.masses[0])
            };
            state.body.0 = ContactBody::gather(s, &mass, lanes, true);
        }
        for _ in 0..iters {
            run_contact_pass::<S, C, W, { Pass::Push as u8 }>(
                s, work, &mut state, &mut fixed, zero, step, h, cfg, &active, all,
            );
        }
        integrate_and_refresh_step(
            s,
            step,
            h,
            cap,
            gyro,
            wide,
            all,
            &active,
            live,
            indices,
            initial,
            &mut current,
            work,
            &mut state,
            lanes,
            budgets,
        );
        for _ in 0..iters {
            run_contact_pass::<S, C, W, { Pass::Relax as u8 }>(
                s, work, &mut state, &mut fixed, zero, step, h, cfg, &active, all,
            );
        }
        run_contact_pass::<S, C, W, { Pass::Finish as u8 }>(
            s, work, &mut state, &mut fixed, zero, step, h, cfg, &active, all,
        );
    }
    state.body.0.scatter(lanes, &active, all);
    store_rotations(&state.body.0, lanes);
    for (v, p) in lanes.iter_mut().zip(state.body.0.p.lanes::<W>()) {
        v.delta_pos = p;
    }
}

#[cfg_attr(not(debug_assertions), inline(always))]
fn below_cap<S: Simd>(s: S, v: V<S>, cap: X<S>) -> bool {
    // Strictly inside clamp_vec3_speed's component-wise early return.
    let limit = cap * X::splat(s, 0.5);
    !s.any_true(s.mask_not((limit * limit).gt(v.dot(v))))
}

#[cfg_attr(not(debug_assertions), inline(always))]
fn store_rotations<S: Simd, C: ContactMass<S>, const W: usize>(
    body: &ContactBody<S, C>,
    lanes: &mut [BodyState3d; W],
) {
    let xyz = body.q.lanes::<W>();
    let w = body.qw.lanes::<W>();
    for k in 0..W {
        lanes[k].delta_rot = Quat::from_xyzw(xyz[k].x, xyz[k].y, xyz[k].z, w[k]);
    }
}

// Preserve the exact addition order of verim's Hamilton product.
#[cfg_attr(not(debug_assertions), inline(always))]
fn compose<S: Simd>(V(x, y, z): V<S>, w: X<S>, V(a, b, c): V<S>, d: X<S>) -> (V<S>, X<S>) {
    (
        V(
            w * a + x * d + y * c - z * b,
            w * b - x * c + y * d + z * a,
            w * c + x * b - y * a + z * d,
        ),
        w * d - x * a - y * b - z * c,
    )
}

#[cfg_attr(not(debug_assertions), inline(always))]
fn integrate_wide<S: Simd, C: ContactMass<S>>(
    s: S,
    body: &mut ContactBody<S, C>,
    sq: X<S>,
    h: X<S>,
) -> S::Mask {
    let one = X::splat(s, 1.);
    let speed = X(s, s.sqrt(sq.1));
    let moving = speed.gt(X::splat(s, 1e-20));
    if !s.any_true(moving) {
        return moving;
    }
    let half = X::splat(s, 0.5) * (speed * h).min(X::splat(s, ::core::f32::consts::FRAC_PI_2));
    let (sin, cos) = sin_cos_simd(s, half.1);
    let axis = body.w * (one / speed.when(moving, one));
    let (v, w) = compose(axis * X(s, sin), X(s, cos), body.q, body.qw);
    let scale = one / X(s, s.sqrt((v.dot(v) + w * w).1));
    let v = (v * scale).flush();
    let w = (w * scale).flush();
    let same = s.mask_and(
        s.mask_and(body.q.0.eq(v.0), body.q.1.eq(v.1)),
        s.mask_and(body.q.2.eq(v.2), body.qw.eq(w)),
    );
    body.q = v.when(moving, body.q);
    body.qw = w.when(moving, body.qw);
    s.mask_and(moving, s.mask_not(same))
}

#[cfg_attr(not(debug_assertions), inline(always))]
fn tensor<S: Simd, const W: usize>(
    s: S,
    indices: &[usize; W],
    budgets: &[Budget],
    get: impl Fn(&Budget) -> SymMat3,
) -> M<S> {
    let t = indices.map(|i| get(&budgets[i]));
    let xx = X::load::<W>(s, |i| t[i].xx);
    let xy = X::load::<W>(s, |i| t[i].xy);
    let xz = X::load::<W>(s, |i| t[i].xz);
    let yy = X::load::<W>(s, |i| t[i].yy);
    let yz = X::load::<W>(s, |i| t[i].yz);
    let zz = X::load::<W>(s, |i| t[i].zz);
    M(V(xx, xy, xz), V(xy, yy, yz), V(xz, yz, zz))
}

// Rows of Mat3::from_quat followed by the six independent products in rotate_sym.
#[cfg_attr(not(debug_assertions), inline(always))]
fn rotate_tensor<S: Simd>(s: S, V(x, y, z): V<S>, w: X<S>, local: M<S>) -> M<S> {
    let one = X::splat(s, 1.);
    let (x2, y2, z2) = (x + x, y + y, z + z);
    let (xx, xy, xz, yy, yz, zz) = (x * x2, x * y2, x * z2, y * y2, y * z2, z * z2);
    let (wx, wy, wz) = (w * x2, w * y2, w * z2);
    let a = V(one - (yy + zz), xy - wz, xz + wy);
    let b = V(xy + wz, one - (xx + zz), yz - wx);
    let c = V(xz - wy, yz + wx, one - (xx + yy));
    let (u, v, t) = (local.mul(a), local.mul(b), local.mul(c));
    let (xy, xz, yz) = (a.dot(v).flush(), a.dot(t).flush(), b.dot(t).flush());
    M(
        V(a.dot(u).flush(), xy, xz),
        V(xy, b.dot(v).flush(), yz),
        V(xz, yz, c.dot(t).flush()),
    )
}

#[cfg(test)]
#[test]
fn independent_static_isolates_special_lanes_without_changing_results() {
    let run = |simd_mode, enable_determinism_log| {
        let mut w = World3d::try_with_config(
            -Vec3::Y * 9.81,
            SolverConfig {
                simd_mode,
                enable_determinism_log,
                ..Default::default()
            },
        )
        .unwrap();
        let ground = w
            .create_body(BodyDesc3d::static_at(-Vec3::Y * 0.5))
            .unwrap();
        w.attach_shape(
            ground,
            ShapeDesc3d::new(Shape3d::Box(
                Box3d::try_new(Vec3::new(32., 0.5, 3.)).unwrap(),
            )),
        )
        .unwrap();
        for k in 0..19 {
            let mut d = BodyDesc3d::dynamic_at(Vec3::new(k as f32, 0.2, 0.));
            if k == 0 {
                d.locked_axes = LockedAxes3d::LOCK_ANG_X;
            }
            d.angular_velocity = Vec3::new(0.02, 0.05, -0.07);
            let id = w.create_body(d).unwrap();
            w.attach_shape(
                id,
                ShapeDesc3d::new(Shape3d::Sphere(Sphere3d::try_new(0.2).unwrap())),
            )
            .unwrap();
        }
        for _ in 0..4 {
            w.step(1. / 60.).unwrap();
        }
        if !enable_determinism_log {
            let bits = if SimdLevel::resolve(solver_mode(simd_mode)).lanes() == 8 {
                w.solver.w8.islands.groups[0].fused_states
            } else {
                w.solver.w4.islands.groups[0].fused_states
            };
            assert!(bits != 0 && bits & 1 == 0);
        }
        w.state_digest(DigestMode::ExactInternal).unwrap()
    };
    let oracle = run(SimdMode::Scalar4, true);
    for mode in [
        SimdMode::Scalar4,
        SimdMode::Wide4,
        #[cfg(target_arch = "x86_64")]
        SimdMode::Avx2,
    ] {
        assert_eq!(oracle, run(mode, false));
    }
}
