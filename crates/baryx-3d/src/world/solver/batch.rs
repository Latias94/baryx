use super::*;

#[derive(Clone, Copy, Default, PartialEq)]
pub(super) struct Rate {
    pub(super) steps: u32,
    pub(super) iters: u32,
}
pub(super) struct Batch<const W: usize, D> {
    pub(super) a: Mass<W>,
    pub(super) b: Mass<W>,
    pub(super) h: Column<W>,
    pub(super) rate: [Rate; W],
    pub(super) uniform: bool,
    pub(super) bounce: bool,
    pub(super) static_a: bool,
    pub(super) static_b: bool,
    pub(super) isotropic: bool,
    pub(super) has_invalid: bool,
    pub(super) run_idx: usize,
    pub(super) invalid: [bool; W],
    pub(super) ids: [usize; W],
    pub(super) states: ([u32; W], [u32; W]),
    pub(super) error: Option<PhysicsError>,
    pub(super) len: usize,
    pub(super) data: D,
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
            static_b: false,
            isotropic: false,
            has_invalid: false,
            run_idx: 0,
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
pub(super) struct Stage {
    pub(super) start: usize,
    pub(super) end: usize,
    pub(super) overflow: bool,
}
#[derive(Clone, Copy)]
pub(super) struct Run {
    pub(super) kind: Kind,
    pub(super) first: usize,
    pub(super) end: usize,
    pub(super) count: usize,
    pub(super) stage: usize,
    pub(super) offset: usize,
    pub(super) grain: usize,
    pub(super) all_static_a: bool,
    pub(super) all_isotropic: bool,
}
#[derive(Default)]
pub(super) struct Storage<const W: usize, D> {
    pub(super) active: usize,
    pub(super) items: Vec<Batch<W, D>>,
    pub(super) len: usize,
}
struct Refresh<'a, const W: usize, D> {
    budget: &'a [Budget],
    batches: &'a mut [Batch<W, D>],
    rot_epoch: u32,
}
impl<const W: usize, D: Rows<W>> SimdDispatch for Refresh<'_, W, D> {
    type Output = ();
    #[inline(always)]
    fn call<S: Simd>(self, s: S) {
        if S::LANES != W {
            return;
        }
        let Self {
            budget,
            batches,
            rot_epoch,
        } = self;
        for batch in batches {
            let mut changed = [false; W];
            for (i, lane) in changed.iter_mut().enumerate().take(batch.len) {
                for (id, mass) in [
                    (batch.states.0[i], &mut batch.a),
                    (batch.states.1[i], &mut batch.b),
                ] {
                    if is_dynamic_state(id) {
                        let r = &budget[decode_state_index(id)];
                        if r.rot_epoch == rot_epoch {
                            mass.set_inv_i(i, r.inv_i);
                            *lane = true;
                        }
                    }
                }
            }
            if !changed.contains(&true) {
                continue;
            }
            match batch.data.view() {
                View::Contact(p) => {
                    let a = (!batch.static_a).then(|| FullMass::read(s, &batch.a));
                    let b = (!batch.static_b).then(|| FullMass::read(s, &batch.b));
                    let mask = X::load::<W>(s, |i| u8::from(changed[i]) as f32).gt(X::splat(s, 0.));
                    for patch in ::core::iter::once(&mut p.first).chain(&mut p.extra[..p.extra_len])
                    {
                        patch.refresh_mass(s, a, b, mask, &changed);
                    }
                }
                View::Spherical(j) => j.isotropic = false,
                View::Joint(j) => {
                    for (i, &lane) in changed.iter().enumerate().take(batch.len) {
                        if lane
                            && matches!(
                                j.joint[i].kind,
                                JointKind3d::Fixed
                                    | JointKind3d::Prismatic(..)
                                    | JointKind3d::Motor(..)
                            )
                        {
                            let a = batch.a.rigid(i, Quat::IDENTITY, Default::default());
                            let b = batch.b.rigid(i, Quat::IDENTITY, Default::default());
                            j.joint[i].angular_mass = crate::mass::solve_spd3(a.inv_i + b.inv_i);
                        }
                    }
                }
            }
        }
    }
}
fn refresh_batches_4<D: Rows<4>>(
    level: SimdLevel,
    budget: &[Budget],
    batches: &mut [Batch<4, D>],
    rot_epoch: u32,
) {
    dispatch_simd_w4(
        level,
        Refresh {
            budget,
            batches,
            rot_epoch,
        },
    );
}
#[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
fn refresh_batches_8<D: Rows<8>>(budget: &[Budget], batches: &mut [Batch<8, D>], rot_epoch: u32) {
    let _ = dispatch_simd_w8(Refresh {
        budget,
        batches,
        rot_epoch,
    });
}
impl<const W: usize, D: Rows<W>> Storage<W, D> {
    pub(super) fn mass_chunk(&self, minimum: usize) -> usize {
        // Sparse batches can have as few as one active lane.
        if self.active < minimum.max(129) {
            self.len.max(1)
        } else {
            128 / W
        }
    }
    pub(super) fn push_local(&mut self, id: usize, new: bool, a: u32, b: u32, dummy: u32) -> usize {
        let end = self.push(id, new);
        let batch = &mut self.items[end - 1];
        if new {
            batch.states = ([dummy; W], [dummy; W]);
        }
        batch.states.0[batch.len - 1] = a;
        batch.states.1[batch.len - 1] = b;
        end
    }
    pub(super) fn push(&mut self, id: usize, new: bool) -> usize {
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
pub(super) struct Writeback {
    pub(super) group: usize,
    pub(super) batch: usize,
    pub(super) lane: usize,
    // None means that the ordered store must handle a slab or empty pair.
    pub(super) valid: Option<bool>,
}

#[inline(always)]
pub(super) fn contact_pass_early_out(
    pass: Pass,
    iter: u32,
    bounce: bool,
    cfg: SolverConfig,
) -> bool {
    (pass == Pass::Finish && iter == 0 && (!bounce || cfg.enable_restitution_propagation))
        || (pass == Pass::Propagate && !bounce)
}

#[inline(always)]
pub(super) fn contact_pass_uses_pose(pass: Pass, step: u32, iter: u32) -> bool {
    (pass == Pass::Push && step != 0)
        || pass == Pass::Relax
        || (pass == Pass::Warm && step != 0)
        || (pass == Pass::Finish && iter != 0)
        || (pass == Pass::Propagate && step != 0)
}

/// Shared contact-patch execution kernel used by both the fast gang path (`run_contact`) and
/// the overflow path (`OverflowContact`), guaranteeing 0-bit parity across all scheduling paths.
/// Specialized by `const PASS: u8` so each pass compiles only its own small kernel.
#[allow(clippy::too_many_arguments)]
#[cfg_attr(not(debug_assertions), inline(always))]
pub(super) fn solve_contact_patches<
    S: Simd,
    C: ContactMass<S>,
    A: SideA<S, C>,
    const W: usize,
    const PASS: u8,
    IOA: StateIo<W>,
    IOB: StateIo<W>,
>(
    s: S,
    p: &mut Patches<W>,
    body_a: &Mass<W>,
    body_b: &Mass<W>,
    h_col: &Column<W>,
    len: usize,
    x: &mut IOA,
    y: &mut IOB,
    step: u32,
    iter: u32,
    cfg: SolverConfig,
    active: &[bool; W],
    all_active: bool,
    cold: bool,
) {
    let pass = decode_pass(PASS);
    let pose = contact_pass_uses_pose(pass, step, iter);
    let mut a = A::gather(s, body_a, x, pose);
    let mut b = ContactBody::<S, C>::gather(s, body_b, y, pose);
    let h = h_col.read(s);
    let mut prev_scaled = false;
    for c in ::core::iter::once(&mut p.first).chain(&mut p.extra[..p.extra_len]) {
        // Patches of the same pair can have independent response scales.
        if c.scaled
            && let Some(cols) = c.cold.as_deref()
        {
            a.set_mass(
                C::read(s, body_a)
                    .scaled(cols.mass_scale[0].read(s), cols.inertia_scale[0].read(s)),
            );
            b.m = C::read(s, body_b)
                .scaled(cols.mass_scale[1].read(s), cols.inertia_scale[1].read(s));
            prev_scaled = true;
        } else if prev_scaled {
            a.set_mass(C::read(s, body_a));
            b.m = C::read(s, body_b);
            prev_scaled = false;
        }
        if PASS == Pass::Push as u8 && cold {
            if c.any_measure && step > 0 {
                let n = c.normal.read(s);
                let z = X::splat(s, 0.);
                let gap = build_gap(s, c, &a, &b, n, pose);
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
        if PASS == Pass::Relax as u8 {
            let mut refine_left = 0u8;
            let mut refine_mask = [false; W];
            let mut use_refine = false;
            loop {
                let (lane_active, lane_all) = if use_refine {
                    (&refine_mask, false)
                } else {
                    (active, all_active)
                };
                patch_relax(s, c, &mut a, &mut b, h, cfg, lane_active, lane_all, pose);
                if use_refine {
                    refine_left -= 1;
                    if refine_left == 0 {
                        a.scatter(x, &refine_mask, false);
                        b.scatter(y, &refine_mask, false);
                        a = A::gather(s, body_a, x, pose);
                        b = ContactBody::<S, C>::gather(s, body_b, y, pose);
                        break;
                    }
                    continue;
                }
                // Rolling drag and the contact-plane impulse share angular DOFs.
                // Refine this coupled system locally before releasing the batch.
                if c.has_rolling
                    && let Some(cold_cols) = c.cold.as_deref()
                {
                    refine_mask = policy::rolling_lanes(active, &cold_cols.rolling.0, &c.count.0);
                    if refine_mask.iter().any(|&v| v) {
                        a.scatter(x, active, all_active);
                        b.scatter(y, active, all_active);
                        use_refine = true;
                        refine_left = policy::ROLLING_REFINEMENTS;
                        continue;
                    }
                }
                break;
            }
        } else {
            match pass {
                Pass::Warm => patch_warm(s, c, &mut a, &mut b, step, h, active, pose),
                Pass::Propagate => {
                    patch_propagate(s, c, &mut a, &mut b, iter, h, cfg, active, pose)
                }
                Pass::Finish => patch_finish(s, c, &mut a, &mut b, iter, cfg, active, pose),
                Pass::Push => patch_push(s, c, &mut a, &mut b, h, cfg, active, all_active, pose),
                Pass::Relax => {}
            }
        }
    }
    a.scatter(x, active, all_active);
    b.scatter(y, active, all_active);
}

#[allow(clippy::too_many_arguments)]
#[cfg_attr(not(debug_assertions), inline(always))]
pub(super) fn solve_spherical_batch<
    S: Simd,
    C: ContactMass<S>,
    A: SideA<S, C>,
    const W: usize,
    IOA: StateIo<W>,
    IOB: StateIo<W>,
>(
    s: S,
    j: &mut Anchors<W>,
    body_a: &Mass<W>,
    body_b: &Mass<W>,
    h_col: &Column<W>,
    rate: &[Rate; W],
    len: usize,
    x: &mut IOA,
    y: &mut IOB,
    pass: Pass,
    step: u32,
    iter: u32,
    active: &[bool; W],
    all_active: bool,
    cold: bool,
) {
    if pass == Pass::Warm
        && step == 0
        && j.linear
            .0
            .iter()
            .all(|c| c.0[..len].iter().all(|&x| x == 0.))
    {
        return;
    }
    let pose_id = step + u32::from(pass == Pass::Relax);
    let pose = pass != Pass::Warm && j.pose_epoch != pose_id;
    let mut a = A::gather(s, body_a, x, pose);
    let mut b = ContactBody::<S, C>::gather(s, body_b, y, pose);
    if cold {
        if all_active {
            let z = X::splat(s, 0.);
            j.linear.store(s, V(z, z, z));
        } else {
            for (i, &enabled) in active.iter().enumerate() {
                if enabled {
                    j.linear.set(i, Vec3::ZERO);
                }
            }
        }
    }
    spherical_kernel::<S, C, A, W>(s, j, &mut a, &mut b, pass, step, active, all_active);
    if (pass == Pass::Push || pass == Pass::Relax)
        && let Some(peaks) = j.peaks.as_deref_mut()
        && peaks.any
    {
        for (i, &live) in active.iter().take(len).enumerate() {
            let peak = &mut peaks.lanes[i];
            if peak.enabled && live && iter + 1 == rate[i].iters {
                peak.record((j.linear.get(i).to_dvec3().length(), 0.), h_col.0[i]);
            }
        }
    }
    a.scatter(x, active, all_active);
    b.scatter(y, active, all_active);
}

impl<const W: usize> Batch<W, Patches<W>> {
    #[allow(clippy::too_many_arguments)]
    #[cfg_attr(not(debug_assertions), inline(always))]
    pub(super) fn run_contact<
        S: Simd,
        C: ContactMass<S>,
        A: SideA<S, C>,
        const PASS: u8,
        IOA: StateIo<W>,
        IOB: StateIo<W>,
    >(
        &mut self,
        s: S,
        x: &mut IOA,
        y: &mut IOB,
        step: u32,
        iter: u32,
        cfg: SolverConfig,
    ) {
        let pass = decode_pass(PASS);
        let enabled = |r: Rate| {
            step < r.steps && (pass == Pass::Finish || pass == Pass::Propagate || iter < r.iters)
        };
        if self.uniform && !enabled(self.rate[0]) {
            return;
        }
        if contact_pass_early_out(pass, iter, self.bounce, cfg) {
            return;
        }
        let all_active = self.len == W && self.uniform && !self.has_invalid;
        let mut active = [true; W];
        if !all_active {
            for (i, lane) in active.iter_mut().enumerate() {
                *lane = i < self.len && !self.invalid[i] && (self.uniform || enabled(self.rate[i]));
            }
        }
        let cold = !cfg.enable_warm_starting && PASS == Pass::Push as u8 && iter == 0;
        solve_contact_patches::<S, C, A, W, PASS, IOA, IOB>(
            s,
            &mut self.data,
            &self.a,
            &self.b,
            &self.h,
            self.len,
            x,
            y,
            step,
            iter,
            cfg,
            &active,
            all_active,
            cold,
        );
    }
}

impl<const W: usize> Batch<W, Anchors<W>> {
    #[allow(clippy::too_many_arguments)]
    #[cfg_attr(not(debug_assertions), inline(always))]
    pub(super) fn run_spherical<
        S: Simd,
        C: ContactMass<S>,
        A: SideA<S, C>,
        IOA: StateIo<W>,
        IOB: StateIo<W>,
    >(
        &mut self,
        s: S,
        x: &mut IOA,
        y: &mut IOB,
        pass: Pass,
        step: u32,
        iter: u32,
        cfg: SolverConfig,
    ) {
        let enabled = |r: Rate| step < r.steps && iter < r.iters;
        if self.uniform && !enabled(self.rate[0]) {
            return;
        }
        let all_active = self.len == W && self.uniform && !self.has_invalid;
        let mut active = [true; W];
        if !all_active {
            for (i, lane) in active.iter_mut().enumerate() {
                *lane = i < self.len && !self.invalid[i] && (self.uniform || enabled(self.rate[i]));
            }
        }
        let cold = !cfg.enable_warm_starting && pass == Pass::Push && iter == 0;
        solve_spherical_batch::<S, C, A, W, IOA, IOB>(
            s,
            &mut self.data,
            &self.a,
            &self.b,
            &self.h,
            &self.rate,
            self.len,
            x,
            y,
            pass,
            step,
            iter,
            &active,
            all_active,
            cold,
        );
    }
}
impl<const W: usize, D: Rows<W>> Batch<W, D> {
    #[allow(clippy::too_many_arguments)]
    #[cfg_attr(not(debug_assertions), inline(always))]
    pub(super) fn run<S: Simd>(
        &mut self,
        s: S,
        x: &mut impl LaneIo<W>,
        y: &mut impl LaneIo<W>,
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
        let all_active = self.len == W && self.uniform && !self.has_invalid;
        let mut active = [true; W];
        if !all_active {
            for (i, lane) in active.iter_mut().enumerate() {
                *lane = i < self.len && !self.invalid[i] && (self.uniform || enabled(self.rate[i]));
            }
        }
        // Rate is lane-local, including extra sweeps and substeps. Sample
        // at final Push AND final Relax so stretch loads in Push and friction
        // loads in Relax are both captured for breakable joints.
        let final_push = |i: usize| pass == Pass::Push && iter + 1 == self.rate[i].iters;
        let final_relax = |i: usize| pass == Pass::Relax && iter + 1 == self.rate[i].iters;
        let cold = !cfg.enable_warm_starting && pass == Pass::Push && iter == 0;
        if let View::Joint(j) = self.data.view() {
            if j.kind != Kind::Joint {
                let mut a = DynSideA::<S, FullMass<S>>::gather(s, &self.a, x, true);
                let mut b = ContactBody::<S, FullMass<S>>::gather(s, &self.b, y, true);
                if cold {
                    for (i, &live) in active.iter().enumerate() {
                        if live {
                            j.anchors.linear.set(i, Vec3::ZERO);
                            j.joint[i].angular = Vec3::ZERO;
                            j.joint[i].rows.fill(0.);
                        }
                    }
                }
                j.solve_wide(
                    s,
                    &mut a,
                    &mut b,
                    x,
                    y,
                    self.h.read(s),
                    pass,
                    step,
                    &active,
                    all_active,
                );
                if (pass == Pass::Push || pass == Pass::Relax)
                    && let Some(peaks) = j.anchors.peaks.as_deref_mut()
                    && peaks.any
                {
                    for i in 0..self.len {
                        let peak = &mut peaks.lanes[i];
                        if peak.enabled && active[i] && (final_push(i) || final_relax(i)) {
                            let reaction = reaction_impulses(
                                &j.joint[i],
                                j.anchors.linear.get(i),
                                x.lane(i).delta_rot * j.a[i],
                                y.lane(i).delta_rot * j.b[i],
                            );
                            peak.record(reaction, self.h.0[i]);
                        }
                    }
                }
                a.scatter(x, &active, all_active);
                b.scatter(y, &active, all_active);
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
                    let mut a = self.a.rigid(i, j.a[i], x.lane(i));
                    let mut b = self.b.rigid(i, j.b[i], y.lane(i));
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
                    if (final_push(i) || final_relax(i))
                        && let Some(peaks) = j.anchors.peaks.as_deref_mut()
                        && peaks.any
                    {
                        let peak = &mut peaks.lanes[i];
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
                    x.put(i, a.state);
                    y.put(i, b.state);
                }
            }
            return;
        }
        if let View::Spherical(j) = self.data.view() {
            match (self.static_a, self.isotropic) {
                (true, true) => {
                    let mut dummy = DummyIo;
                    solve_spherical_batch::<S, IsoMass<S>, StaticSideA, W, _, _>(
                        s, j, &self.a, &self.b, &self.h, &self.rate, self.len, &mut dummy, y, pass,
                        step, iter, &active, all_active, cold,
                    );
                }
                (true, false) => {
                    let mut dummy = DummyIo;
                    solve_spherical_batch::<S, FullMass<S>, StaticSideA, W, _, _>(
                        s, j, &self.a, &self.b, &self.h, &self.rate, self.len, &mut dummy, y, pass,
                        step, iter, &active, all_active, cold,
                    );
                }
                (false, true) => {
                    solve_spherical_batch::<S, IsoMass<S>, DynSideA<S, IsoMass<S>>, W, _, _>(
                        s, j, &self.a, &self.b, &self.h, &self.rate, self.len, x, y, pass, step,
                        iter, &active, all_active, cold,
                    );
                }
                (false, false) => {
                    solve_spherical_batch::<S, FullMass<S>, DynSideA<S, FullMass<S>>, W, _, _>(
                        s, j, &self.a, &self.b, &self.h, &self.rate, self.len, x, y, pass, step,
                        iter, &active, all_active, cold,
                    );
                }
            }
        }
    }
}
pub(super) fn owners(a: BodySlot, b: BodySlot) -> ([u32; 2], usize) {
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
    pub(super) fn prepare<P: WorldPos3, const CUSTOM: bool>(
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
        batch.has_invalid = false;
        batch.uniform = true;
        batch.bounce = false;
        batch.static_a = batch.len > 0;
        batch.static_b = batch.len > 0;
        batch.isotropic = batch.len > 0;
        match batch.data.view() {
            View::Contact(p) => {
                p.first.reset(batch.len);
                p.extra_len = 0;
                // Every retained extra patch owns its cold columns from birth.
                // A mesh can promote from one to eight manifolds on any tick.
                if p.extra.len() < 7
                    && batch.ids[..batch.len].iter().any(|&k| {
                        let key = &prep.topology.contacts[k];
                        key.count > 1 || key.concave.contains(&true)
                    })
                {
                    reserve(&mut p.extra, 7)?;
                    p.extra.resize_with(7, || Patch {
                        cold: Some(Box::default()),
                        ..Default::default()
                    });
                }
            }
            View::Spherical(j) => j.reset(batch.len),
            View::Joint(j) => j.anchors.reset(batch.len),
        }
        if batch.len < W {
            for i in batch.len..W {
                batch.a.set_zero(i);
                batch.b.set_zero(i);
                batch.h.0[i] = 1.;
                batch.rate[i] = Rate::default();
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
            batch.static_b &= pb.is_static;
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
                let l = &s.links[k];
                let d = &l.desc;
                let mut frame = d.frame;
                frame.local_anchor_a -= ba.center;
                frame.local_anchor_b -= bb.center;
                let warm_scale = policy::warm_scale(rate.h, l.cache.last_h);
                if let View::Spherical(j) = batch.data.view() {
                    let linear = if !s.config.enable_warm_starting || l.cache.linear == Vec3::ZERO {
                        Vec3::ZERO
                    } else if warm_scale == 1.0 {
                        l.cache.linear
                    } else {
                        (l.cache.linear * warm_scale).flush_subnormal()
                    };
                    j.isotropic =
                        (i == 0 || j.isotropic) && pa.iso_inv_i >= 0. && pb.iso_inv_i >= 0.;
                    j.set_peak(i, breakage::Peak::new(d));
                    if !j.prepare_spherical(i, &a, &b, base, frame, linear, d, rate.h) {
                        batch.invalid[i] = true;
                        batch.has_invalid = true;
                        j.set(i, &Joint::default());
                    }
                    continue;
                }
                let mut joint = Joint::new(frame, d.kind);
                joint.hertz = d.hertz;
                joint.zeta = d.zeta;
                joint.limit_spring = d.limit_spring;
                if s.config.enable_warm_starting {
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
                let peak = breakage::Peak::new(d);
                if !joint.spans.iter().all(|v| v.length_squared().is_finite())
                    || !joint.ra.length_squared().is_finite()
                    || !joint.rb.length_squared().is_finite()
                    || !(base + joint.rb - joint.ra).length_squared().is_finite()
                    || !finite_tensor(joint.mass)
                    || !finite_tensor(joint.angular_mass)
                    || ![
                        joint.soft,
                        joint.st_cache.twist_soft,
                        joint.st_cache.swing_soft,
                    ]
                    .iter()
                    .all(|soft| {
                        soft.mass_scale.is_finite()
                            && soft.bias_rate.is_finite()
                            && soft.impulse_scale.is_finite()
                    })
                    || !joint.st_cache.twist_cfm.is_finite()
                    || !joint.st_cache.swing_cfm.is_finite()
                {
                    batch.invalid[i] = true;
                    batch.has_invalid = true;
                    joint = Joint::default();
                }
                match batch.data.view() {
                    View::Joint(j) => {
                        j.kind = Kind::joint(*d);
                        j.anchors.set_peak(i, peak);
                        j.anchors.set(i, &joint);
                        j.joint[i] = joint;
                        j.a[i] = a.rotation;
                        j.b[i] = b.rotation;
                    }
                    _ => return Err(BAD),
                }
                continue;
            }
            let p = &s.contacts.pairs[k];
            let sha = s.shape(p.shapes[0])?;
            let shb = s.shape(p.shapes[1])?;
            let (da, db) = (sha.data(), shb.data());
            let defaults = if CUSTOM {
                None
            } else {
                Some(SolverContact3d::from_slots(
                    sha,
                    shb,
                    Vec3::ZERO,
                    0.,
                    [da.material_id, db.material_id],
                    &s.materials,
                    combiners,
                )?)
            };
            let ground = sa.body_type() != BodyType::Dynamic || sb.body_type() != BodyType::Dynamic;
            let softness = prep.soft[rate.steps as usize].ok_or(BAD)?;
            let soft = policy::pair_softness(
                softness,
                ground,
                ba.inv_mass,
                bb.inv_mass,
                s.config.contact_hertz,
            );
            let shapes = (da.shape.baked(), db.shape.baked());
            let cap = matches!(
                shapes,
                (Shape3d::Cylinder(_) | Shape3d::TaperedCylinder(_), _)
                    | (_, Shape3d::Cylinder(_) | Shape3d::TaperedCylinder(_))
            );
            let id_a = da.local_transform.q == Quat::IDENTITY
                && da.local_transform.p == Vec3::ZERO
                && ba.center == Vec3::ZERO;
            let id_b = db.local_transform.q == Quat::IDENTITY
                && db.local_transform.p == Vec3::ZERO
                && bb.center == Vec3::ZERO;
            let rad_a = rolling_skin_radius(shapes.0);
            let rad_b = rolling_skin_radius(shapes.1);
            // A static fixture has no angular response. Use its own origin for
            // the gap so the static lever never cancels a huge COM delta.
            let static_a = P::DOUBLE
                && sa.body_type() == BodyType::Static
                && da.local_transform.p != Vec3::ZERO;
            let static_b = P::DOUBLE
                && sb.body_type() == BodyType::Static
                && db.local_transform.p != Vec3::ZERO;
            let second = CUSTOM && (static_a || matches!(shapes.0, Shape3d::HalfSpace(_)));
            let box_pair = matches!(shapes, (Shape3d::Box(_), Shape3d::Box(_)));
            for (t, w) in s.contacts.warm(p).iter().enumerate() {
                let m = broad.manifold(p.start + t);
                let edit = CUSTOM.then(|| broad.modified(p.start + t));
                let (mut a, mut b) = (a, b);
                let (mut iso_a, mut iso_b) = (pa.iso_inv_i, pb.iso_inv_i);
                let response = edit.or(defaults.as_ref()).ok_or(BAD)?;
                let (friction, restitution, speed) = (
                    response.friction,
                    response.restitution,
                    response.tangent_velocity,
                );
                let (rolling, twist) = (response.rolling_resistance, response.twist_resistance);
                let disabled = response.disabled_points;
                if let Some(edit) = edit {
                    let scale = edit.mass_scale;
                    if scale != ContactMassScale3d::default() {
                        scale.apply(&mut a, 0);
                        scale.apply(&mut b, 1);
                        finite(
                            a.inv_mass.is_finite()
                                && b.inv_mass.is_finite()
                                && finite_tensor(a.inv_i)
                                && finite_tensor(b.inv_i),
                        )?;
                        if iso_a >= 0. {
                            iso_a = a.inv_i.xx;
                        }
                        if iso_b >= 0. {
                            iso_b = b.inv_i.xx;
                        }
                    }
                }
                let apply_edit = |patch: &mut Patch<W>| -> Res {
                    if let Some(edit) = edit
                        && (disabled != 0
                            || edit.surface_motion != SurfaceMotion3d::default()
                            || edit.mass_scale != ContactMassScale3d::default())
                    {
                        patch.apply_edit(i, edit, if second { bb } else { ba }, second)?;
                    }
                    Ok(())
                };
                let corners =
                    box_pair || m.points[0].feature_id == FeatureId3d::new(1, 0x7f, 0xf0, false);
                let warm_scale = policy::warm_scale(rate.h, w.last_h);
                let (w_slide, w_roll, w_spin) = if warm_scale == 1.0 {
                    (w.slide, w.roll, w.spin)
                } else {
                    (
                        (w.slide * warm_scale).flush_subnormal(),
                        (w.roll * warm_scale).flush_subnormal(),
                        flush_subnormal_f32(w.spin * warm_scale),
                    )
                };
                let paired = m.point_count == 4 && (cap || corners && paired_corners(m));
                if disabled == 0
                    && p.count == 1
                    && (1..=4).contains(&m.point_count)
                    && id_a
                    && id_b
                    && pa.iso_inv_i >= 0.
                    && pb.iso_inv_i >= 0.
                    && restitution == 0.
                    && !da.enable_hit_events
                    && !db.enable_hit_events
                    && rolling == 0.
                    && w_roll == Vec3::ZERO
                    && twist == 0.
                    && speed == 0.
                    && rad_a == 0.
                    && rad_b == 0.
                    && !matches!(
                        shapes,
                        (Shape3d::HalfSpace(_), _) | (_, Shape3d::HalfSpace(_))
                    )
                    && let View::Contact(data) = batch.data.view()
                {
                    finite(friction.is_finite())?;
                    data.first.prepare_isotropic(
                        i,
                        m,
                        &a,
                        &b,
                        base,
                        pa.is_static,
                        soft,
                        friction,
                        paired,
                        &w.lambda,
                        warm_scale,
                        w_slide,
                        w_spin,
                        s.config.simd_mode,
                    );
                    apply_edit(&mut data.first)?;
                    continue;
                }
                let mut c = Contact {
                    normal: m.normal,
                    measure: da.enable_hit_events || db.enable_hit_events,
                    friction,
                    restitution,
                    rolling,
                    twist,
                    speed,
                    rad_a,
                    rad_b,
                    paired: paired && disabled == 0,
                    tangent: w_slide,
                    roll: w_roll,
                    spin: w_spin,
                    ..Default::default()
                };
                finite(c.friction.is_finite() && c.speed.is_finite())?;
                let local = |d: &ShapeDesc3d, x: Vec3, center: Vec3, identity: bool| {
                    if identity {
                        x
                    } else {
                        d.local_transform.p + d.local_transform.q.rotate(x) - center
                    }
                };
                for (index, v) in m.points().iter().enumerate() {
                    if disabled & (1 << index) != 0 {
                        continue;
                    }
                    let l = c.count;
                    c.count += 1;
                    c.points[l].local = [
                        if static_a {
                            da.local_transform.q.rotate(v.local_anchor_a)
                        } else {
                            local(da, v.local_anchor_a, ba.center, id_a)
                        },
                        if static_b {
                            db.local_transform.q.rotate(v.local_anchor_b)
                        } else {
                            local(db, v.local_anchor_b, bb.center, id_b)
                        },
                    ];
                    c.points[l].lambda = if warm_scale == 1.0 {
                        w.lambda[index]
                    } else {
                        flush_subnormal_f32(w.lambda[index] * warm_scale)
                    };
                }
                // Static planes have zero response. Measure the finite COM
                // against the plane directly so a distant anchor cannot erase
                // the manifold's sub-millimetre gap during the solve.
                let mut base = if static_a {
                    -query::instance_offset(ba, da, pb.com.to_dvec3()).sub_to_f32(DVec3::ZERO)
                } else if static_b {
                    query::instance_offset(bb, db, pa.com.to_dvec3()).sub_to_f32(DVec3::ZERO)
                } else {
                    base
                };
                let plane = match shapes {
                    (Shape3d::HalfSpace(_), _) => Some((0, ba, da, pb.com)),
                    (_, Shape3d::HalfSpace(_)) => Some((1, bb, db, pa.com)),
                    _ => None,
                };
                if !response.geometry_edited()
                    && let Some((side, body, desc, origin)) = plane
                    && let Some(Shape3d::HalfSpace(h)) =
                        planes::relative(body, desc, origin.to_dvec3())
                {
                    base = c.normal * (-h.offset);
                    for point in &mut c.points[..c.count] {
                        point.local[side] = Vec3::ZERO;
                    }
                }
                c.prepare(
                    &a,
                    &b,
                    base,
                    soft,
                    pa.is_static,
                    iso_a,
                    iso_b,
                    s.config.simd_mode,
                );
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
                        apply_edit(&mut p.first)?;
                    } else {
                        while p.extra_len < t {
                            if p.extra.len() <= p.extra_len {
                                return Err(PhysicsError::CapacityExceeded);
                            }
                            // Extra manifolds may be absent even in live lanes.
                            p.extra[p.extra_len].reset(0);
                            p.extra_len += 1;
                        }
                        p.extra[t - 1].pack(i, &c);
                        apply_edit(&mut p.extra[t - 1])?;
                    }
                }
            }
        }
        Ok(())
    }
}

// A worker callback is a fresh codegen boundary. Re-enter the selected
// target-feature context here so the whole arithmetic kernel can inline.
#[inline(always)]
pub(super) const fn decode_pass(pass: u8) -> Pass {
    if pass == Pass::Warm as u8 {
        Pass::Warm
    } else if pass == Pass::Push as u8 {
        Pass::Push
    } else if pass == Pass::Relax as u8 {
        Pass::Relax
    } else if pass == Pass::Propagate as u8 {
        Pass::Propagate
    } else {
        Pass::Finish
    }
}

trait PairPolicy {
    fn run_contact<S: Simd, const W: usize, const PASS: u8>(
        simd: S,
        view: DisjointColorSlice<'_, BodyState3d, Batch<W, Patches<W>>, W>,
        step: u32,
        iter: u32,
        cfg: SolverConfig,
    );
    fn run_spherical<S: Simd, const W: usize>(
        simd: S,
        view: DisjointColorSlice<'_, BodyState3d, Batch<W, Anchors<W>>, W>,
        pass: Pass,
        step: u32,
        iter: u32,
        cfg: SolverConfig,
    );
}
struct StaticIso;
struct StaticFull;
struct DynIso;
struct DynFull;

impl PairPolicy for StaticIso {
    #[inline(always)]
    fn run_contact<S: Simd, const W: usize, const PASS: u8>(
        simd: S,
        mut view: DisjointColorSlice<'_, BodyState3d, Batch<W, Patches<W>>, W>,
        step: u32,
        iter: u32,
        cfg: SolverConfig,
    ) {
        view.for_each_batch_b_only_io(
            #[inline(always)]
            |batch, mut y| {
                let mut dummy = DummyIo;
                batch.run_contact::<S, IsoMass<S>, StaticSideA, PASS, _, _>(
                    simd, &mut dummy, &mut y, step, iter, cfg,
                )
            },
        );
    }
    #[inline(always)]
    fn run_spherical<S: Simd, const W: usize>(
        simd: S,
        mut view: DisjointColorSlice<'_, BodyState3d, Batch<W, Anchors<W>>, W>,
        pass: Pass,
        step: u32,
        iter: u32,
        cfg: SolverConfig,
    ) {
        view.for_each_batch_b_only_io(
            #[inline(always)]
            |batch, mut y| {
                let mut dummy = DummyIo;
                batch.run_spherical::<S, IsoMass<S>, StaticSideA, _, _>(
                    simd, &mut dummy, &mut y, pass, step, iter, cfg,
                )
            },
        );
    }
}
impl PairPolicy for StaticFull {
    #[inline(always)]
    fn run_contact<S: Simd, const W: usize, const PASS: u8>(
        simd: S,
        mut view: DisjointColorSlice<'_, BodyState3d, Batch<W, Patches<W>>, W>,
        step: u32,
        iter: u32,
        cfg: SolverConfig,
    ) {
        view.for_each_batch_b_only_io(
            #[inline(always)]
            |batch, mut y| {
                let mut dummy = DummyIo;
                batch.run_contact::<S, FullMass<S>, StaticSideA, PASS, _, _>(
                    simd, &mut dummy, &mut y, step, iter, cfg,
                )
            },
        );
    }
    #[inline(always)]
    fn run_spherical<S: Simd, const W: usize>(
        simd: S,
        mut view: DisjointColorSlice<'_, BodyState3d, Batch<W, Anchors<W>>, W>,
        pass: Pass,
        step: u32,
        iter: u32,
        cfg: SolverConfig,
    ) {
        view.for_each_batch_b_only_io(
            #[inline(always)]
            |batch, mut y| {
                let mut dummy = DummyIo;
                batch.run_spherical::<S, FullMass<S>, StaticSideA, _, _>(
                    simd, &mut dummy, &mut y, pass, step, iter, cfg,
                )
            },
        );
    }
}
impl PairPolicy for DynIso {
    #[inline(always)]
    fn run_contact<S: Simd, const W: usize, const PASS: u8>(
        simd: S,
        mut view: DisjointColorSlice<'_, BodyState3d, Batch<W, Patches<W>>, W>,
        step: u32,
        iter: u32,
        cfg: SolverConfig,
    ) {
        view.for_each_batch_io(
            #[inline(always)]
            |batch, mut x, mut y| {
                batch.run_contact::<S, IsoMass<S>, DynSideA<S, IsoMass<S>>, PASS, _, _>(
                    simd, &mut x, &mut y, step, iter, cfg,
                )
            },
        );
    }
    #[inline(always)]
    fn run_spherical<S: Simd, const W: usize>(
        simd: S,
        mut view: DisjointColorSlice<'_, BodyState3d, Batch<W, Anchors<W>>, W>,
        pass: Pass,
        step: u32,
        iter: u32,
        cfg: SolverConfig,
    ) {
        view.for_each_batch_io(
            #[inline(always)]
            |batch, mut x, mut y| {
                batch.run_spherical::<S, IsoMass<S>, DynSideA<S, IsoMass<S>>, _, _>(
                    simd, &mut x, &mut y, pass, step, iter, cfg,
                )
            },
        );
    }
}
impl PairPolicy for DynFull {
    #[inline(always)]
    fn run_contact<S: Simd, const W: usize, const PASS: u8>(
        simd: S,
        mut view: DisjointColorSlice<'_, BodyState3d, Batch<W, Patches<W>>, W>,
        step: u32,
        iter: u32,
        cfg: SolverConfig,
    ) {
        view.for_each_batch_io(
            #[inline(always)]
            |batch, mut x, mut y| {
                batch.run_contact::<S, FullMass<S>, DynSideA<S, FullMass<S>>, PASS, _, _>(
                    simd, &mut x, &mut y, step, iter, cfg,
                )
            },
        );
    }
    #[inline(always)]
    fn run_spherical<S: Simd, const W: usize>(
        simd: S,
        mut view: DisjointColorSlice<'_, BodyState3d, Batch<W, Anchors<W>>, W>,
        pass: Pass,
        step: u32,
        iter: u32,
        cfg: SolverConfig,
    ) {
        view.for_each_batch_io(
            #[inline(always)]
            |batch, mut x, mut y| {
                batch.run_spherical::<S, FullMass<S>, DynSideA<S, FullMass<S>>, _, _>(
                    simd, &mut x, &mut y, pass, step, iter, cfg,
                )
            },
        );
    }
}

struct ContactKernel<'a, const W: usize, const PASS: u8, Pol> {
    view: DisjointColorSlice<'a, BodyState3d, Batch<W, Patches<W>>, W>,
    step: u32,
    iter: u32,
    cfg: SolverConfig,
    _policy: ::core::marker::PhantomData<Pol>,
}
impl<const W: usize, const PASS: u8, Pol: PairPolicy> SimdDispatch
    for ContactKernel<'_, W, PASS, Pol>
{
    type Output = ();
    #[inline(always)]
    fn call<S: Simd>(self, simd: S) {
        if W != S::LANES {
            return;
        }
        Pol::run_contact::<S, W, PASS>(simd, self.view, self.step, self.iter, self.cfg);
    }
}

struct SphericalKernel<'a, const W: usize, const PASS: u8, Pol> {
    view: DisjointColorSlice<'a, BodyState3d, Batch<W, Anchors<W>>, W>,
    step: u32,
    iter: u32,
    cfg: SolverConfig,
    _policy: ::core::marker::PhantomData<Pol>,
}
impl<const W: usize, const PASS: u8, Pol: PairPolicy> SimdDispatch
    for SphericalKernel<'_, W, PASS, Pol>
{
    type Output = ();
    #[inline(always)]
    fn call<S: Simd>(self, simd: S) {
        if W != S::LANES {
            return;
        }
        Pol::run_spherical(
            simd,
            self.view,
            decode_pass(PASS),
            self.step,
            self.iter,
            self.cfg,
        );
    }
}

struct JointsKernel<'a, const W: usize, const PASS: u8> {
    view: DisjointColorSlice<'a, BodyState3d, Batch<W, Joints<W>>, W>,
    step: u32,
    iter: u32,
    cfg: SolverConfig,
    paths: &'a crate::path::PathRegistry,
}
impl<const W: usize, const PASS: u8> SimdDispatch for JointsKernel<'_, W, PASS> {
    type Output = ();
    #[inline(always)]
    fn call<S: Simd>(mut self, simd: S) {
        if W == S::LANES {
            let pass = decode_pass(PASS);
            self.view.for_each_batch(
                #[inline(always)]
                |batch, x, y| {
                    batch.run(simd, x, y, pass, self.step, self.iter, self.cfg, self.paths)
                },
            );
        }
    }
}

pub(super) struct OverflowArgs<'a, const W: usize> {
    pub(super) level: SimdLevel,
    pub(super) states: &'a mut [BodyState3d],
    pub(super) read: &'a [BodyState3d],
    pub(super) indices: &'a [([u32; W], [u32; W])],
    pub(super) pass: Pass,
    pub(super) step: u32,
    pub(super) iter: u32,
    pub(super) cfg: SolverConfig,
    pub(super) paths: &'a crate::path::PathRegistry,
}

// Overflow has serial dependencies, but its arithmetic still needs the same
// target-feature boundary. Commit lane zero before gathering the next row.
struct OverflowContact<'a, 'b, const W: usize, const PASS: u8> {
    args: OverflowArgs<'a, W>,
    batches: &'b mut [Batch<W, Patches<W>>],
}
impl<const W: usize, const PASS: u8> SimdDispatch for OverflowContact<'_, '_, W, PASS> {
    type Output = Res;
    #[inline(always)]
    fn call<S: Simd>(self, simd: S) -> Res {
        if S::LANES != W {
            return Err(BAD);
        }
        let OverflowArgs {
            states,
            read,
            indices,
            step,
            iter,
            cfg,
            ..
        } = self.args;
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
            batch.run_contact::<S, FullMass<S>, DynSideA<S, FullMass<S>>, PASS, _, _>(
                simd, &mut a, &mut b, step, iter, cfg,
            );
            for (id, st) in [(x[0], a[0]), (y[0], b[0])] {
                if is_dynamic_state(id) {
                    let dst = &mut states[decode_state_index(id)];
                    dst.lin_vel = st.lin_vel;
                    dst.ang_vel = st.ang_vel;
                }
            }
        }
        Ok(())
    }
}

struct Overflow<'a, 'b, const W: usize, D> {
    args: OverflowArgs<'a, W>,
    batches: &'b mut [Batch<W, D>],
}
impl<const W: usize, D: Rows<W>> SimdDispatch for Overflow<'_, '_, W, D> {
    type Output = Res;
    #[inline(always)]
    fn call<S: Simd>(self, simd: S) -> Res {
        if S::LANES != W {
            return Err(BAD);
        }
        let OverflowArgs {
            states,
            read,
            indices,
            pass,
            step,
            iter,
            cfg,
            paths,
            ..
        } = self.args;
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
                    let dst = &mut states[decode_state_index(id)];
                    dst.lin_vel = st.lin_vel;
                    dst.ang_vel = st.ang_vel;
                }
            }
        }
        Ok(())
    }
}

/// Non-generic crate-local solver dispatch boundary keyed by SIMD lane width.
/// Keeps every solver kernel monomorphized once inside `baryx-3d` rather than
/// re-instantiating per `<P: WorldPos3>` in downstream crates.
pub(super) struct Width<const W: usize>;

pub(super) trait LaneDispatch<const W: usize> {
    fn refresh_contacts(
        level: SimdLevel,
        budget: &[Budget],
        batches: &mut [Batch<W, Patches<W>>],
        rot_epoch: u32,
    );
    fn refresh_spherical(
        level: SimdLevel,
        budget: &[Budget],
        batches: &mut [Batch<W, Anchors<W>>],
        rot_epoch: u32,
    );
    fn refresh_joints(
        level: SimdLevel,
        budget: &[Budget],
        batches: &mut [Batch<W, Joints<W>>],
        rot_epoch: u32,
    );
    #[allow(clippy::too_many_arguments)]
    fn contact_slice(
        level: SimdLevel,
        view: DisjointColorSlice<'_, BodyState3d, Batch<W, Patches<W>>, W>,
        pass: Pass,
        step: u32,
        iter: u32,
        cfg: SolverConfig,
        static_a: bool,
        iso: bool,
    );
    #[allow(clippy::too_many_arguments)]
    fn spherical_slice(
        level: SimdLevel,
        view: DisjointColorSlice<'_, BodyState3d, Batch<W, Anchors<W>>, W>,
        pass: Pass,
        step: u32,
        iter: u32,
        cfg: SolverConfig,
        static_a: bool,
        iso: bool,
    );
    fn joints_slice(
        level: SimdLevel,
        view: DisjointColorSlice<'_, BodyState3d, Batch<W, Joints<W>>, W>,
        pass: Pass,
        step: u32,
        iter: u32,
        cfg: SolverConfig,
        paths: &crate::path::PathRegistry,
    );
    fn overflow_contacts(args: OverflowArgs<'_, W>, batches: &mut [Batch<W, Patches<W>>]) -> Res;
    fn overflow_spherical(args: OverflowArgs<'_, W>, batches: &mut [Batch<W, Anchors<W>>]) -> Res;
    fn overflow_joints(args: OverflowArgs<'_, W>, batches: &mut [Batch<W, Joints<W>>]) -> Res;
    fn solve_island_group(
        level: SimdLevel,
        group: &mut IslandGroup<W>,
        cfg: SolverConfig,
        paths: &crate::path::PathRegistry,
        sample: bool,
    );
}

#[inline(always)]
fn run_w4<F: SimdDispatch<Output = ()>>(level: SimdLevel, f: F) {
    dispatch_simd_w4(level, f);
}

#[inline(always)]
fn run_w4_res<F: SimdDispatch<Output = Res>>(level: SimdLevel, f: F) -> Res {
    dispatch_simd_w4(level, f)
}

#[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
#[inline(always)]
fn run_w8<F: SimdDispatch<Output = ()>>(_level: SimdLevel, f: F) {
    let _ = dispatch_simd_w8(f);
}

#[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
#[inline(always)]
fn run_w8_res<F: SimdDispatch<Output = Res>>(_level: SimdLevel, f: F) -> Res {
    dispatch_simd_w8(f).ok_or(BAD)?
}

macro_rules! dispatch_overflow_contacts {
    ($runner:ident, $W:literal, $args:expr, $batches:expr) => {{
        let level = $args.level;
        match $args.pass {
            Pass::Warm => $runner(
                level,
                OverflowContact::<$W, { Pass::Warm as u8 }> {
                    args: $args,
                    batches: $batches,
                },
            ),
            Pass::Push => $runner(
                level,
                OverflowContact::<$W, { Pass::Push as u8 }> {
                    args: $args,
                    batches: $batches,
                },
            ),
            Pass::Relax => $runner(
                level,
                OverflowContact::<$W, { Pass::Relax as u8 }> {
                    args: $args,
                    batches: $batches,
                },
            ),
            Pass::Finish => $runner(
                level,
                OverflowContact::<$W, { Pass::Finish as u8 }> {
                    args: $args,
                    batches: $batches,
                },
            ),
            Pass::Propagate => $runner(
                level,
                OverflowContact::<$W, { Pass::Propagate as u8 }> {
                    args: $args,
                    batches: $batches,
                },
            ),
        }
    }};
}

macro_rules! dispatch_contact_policy {
    ($runner:ident, $level:expr, $W:literal, $view:expr, $pass:expr, $step:expr, $iter:expr, $cfg:expr, $static_a:expr, $iso:expr) => {{
        macro_rules! go {
            ($phase:ident, $pol:ty) => {
                $runner(
                    $level,
                    ContactKernel::<$W, { Pass::$phase as u8 }, $pol> {
                        view: $view,
                        step: $step,
                        iter: $iter,
                        cfg: $cfg,
                        _policy: ::core::marker::PhantomData,
                    },
                )
            };
        }
        macro_rules! by_pol {
            ($phase:ident) => {
                match ($static_a, $iso) {
                    (true, true) => go!($phase, StaticIso),
                    (true, false) => go!($phase, StaticFull),
                    (false, true) => go!($phase, DynIso),
                    (false, false) => go!($phase, DynFull),
                }
            };
        }
        match $pass {
            Pass::Warm => by_pol!(Warm),
            Pass::Push => by_pol!(Push),
            Pass::Relax => by_pol!(Relax),
            Pass::Finish => by_pol!(Finish),
            Pass::Propagate => by_pol!(Propagate),
        }
    }};
}

macro_rules! dispatch_spherical_policy {
    ($runner:ident, $level:expr, $W:literal, $view:expr, $pass:expr, $step:expr, $iter:expr, $cfg:expr, $static_a:expr, $iso:expr) => {{
        macro_rules! go {
            ($phase:ident, $pol:ty) => {
                $runner(
                    $level,
                    SphericalKernel::<$W, { Pass::$phase as u8 }, $pol> {
                        view: $view,
                        step: $step,
                        iter: $iter,
                        cfg: $cfg,
                        _policy: ::core::marker::PhantomData,
                    },
                )
            };
        }
        macro_rules! by_pol {
            ($phase:ident) => {
                match ($static_a, $iso) {
                    (true, true) => go!($phase, StaticIso),
                    (true, false) => go!($phase, StaticFull),
                    (false, true) => go!($phase, DynIso),
                    (false, false) => go!($phase, DynFull),
                }
            };
        }
        match $pass {
            Pass::Warm => by_pol!(Warm),
            Pass::Push => by_pol!(Push),
            Pass::Relax => by_pol!(Relax),
            Pass::Finish | Pass::Propagate => {}
        }
    }};
}

macro_rules! dispatch_joints_pass {
    ($runner:ident, $level:expr, $W:literal, $view:expr, $pass:expr, $step:expr, $iter:expr, $cfg:expr, $paths:expr) => {{
        macro_rules! go {
            ($phase:ident) => {
                $runner(
                    $level,
                    JointsKernel::<$W, { Pass::$phase as u8 }> {
                        view: $view,
                        step: $step,
                        iter: $iter,
                        cfg: $cfg,
                        paths: $paths,
                    },
                )
            };
        }
        match $pass {
            Pass::Warm => go!(Warm),
            Pass::Push => go!(Push),
            Pass::Relax => go!(Relax),
            Pass::Finish | Pass::Propagate => {}
        }
    }};
}

impl LaneDispatch<4> for Width<4> {
    fn refresh_contacts(
        level: SimdLevel,
        budget: &[Budget],
        batches: &mut [Batch<4, Patches<4>>],
        rot_epoch: u32,
    ) {
        refresh_batches_4(level, budget, batches, rot_epoch);
    }
    fn refresh_spherical(
        level: SimdLevel,
        budget: &[Budget],
        batches: &mut [Batch<4, Anchors<4>>],
        rot_epoch: u32,
    ) {
        refresh_batches_4(level, budget, batches, rot_epoch);
    }
    fn refresh_joints(
        level: SimdLevel,
        budget: &[Budget],
        batches: &mut [Batch<4, Joints<4>>],
        rot_epoch: u32,
    ) {
        refresh_batches_4(level, budget, batches, rot_epoch);
    }
    fn contact_slice(
        level: SimdLevel,
        view: DisjointColorSlice<'_, BodyState3d, Batch<4, Patches<4>>, 4>,
        pass: Pass,
        step: u32,
        iter: u32,
        cfg: SolverConfig,
        static_a: bool,
        iso: bool,
    ) {
        dispatch_contact_policy!(run_w4, level, 4, view, pass, step, iter, cfg, static_a, iso);
    }
    fn spherical_slice(
        level: SimdLevel,
        view: DisjointColorSlice<'_, BodyState3d, Batch<4, Anchors<4>>, 4>,
        pass: Pass,
        step: u32,
        iter: u32,
        cfg: SolverConfig,
        static_a: bool,
        iso: bool,
    ) {
        dispatch_spherical_policy!(run_w4, level, 4, view, pass, step, iter, cfg, static_a, iso);
    }
    fn joints_slice(
        level: SimdLevel,
        view: DisjointColorSlice<'_, BodyState3d, Batch<4, Joints<4>>, 4>,
        pass: Pass,
        step: u32,
        iter: u32,
        cfg: SolverConfig,
        paths: &crate::path::PathRegistry,
    ) {
        dispatch_joints_pass!(run_w4, level, 4, view, pass, step, iter, cfg, paths);
    }
    fn overflow_contacts(args: OverflowArgs<'_, 4>, batches: &mut [Batch<4, Patches<4>>]) -> Res {
        dispatch_overflow_contacts!(run_w4_res, 4, args, batches)
    }
    fn overflow_spherical(args: OverflowArgs<'_, 4>, batches: &mut [Batch<4, Anchors<4>>]) -> Res {
        dispatch_simd_w4(args.level, Overflow { args, batches })
    }
    fn overflow_joints(args: OverflowArgs<'_, 4>, batches: &mut [Batch<4, Joints<4>>]) -> Res {
        dispatch_simd_w4(args.level, Overflow { args, batches })
    }
    fn solve_island_group(
        level: SimdLevel,
        group: &mut IslandGroup<4>,
        cfg: SolverConfig,
        paths: &crate::path::PathRegistry,
        sample: bool,
    ) {
        solve_island_group_4(level, group, cfg, paths, sample);
    }
}

#[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
impl LaneDispatch<8> for Width<8> {
    fn refresh_contacts(
        _level: SimdLevel,
        budget: &[Budget],
        batches: &mut [Batch<8, Patches<8>>],
        rot_epoch: u32,
    ) {
        refresh_batches_8(budget, batches, rot_epoch);
    }
    fn refresh_spherical(
        _level: SimdLevel,
        budget: &[Budget],
        batches: &mut [Batch<8, Anchors<8>>],
        rot_epoch: u32,
    ) {
        refresh_batches_8(budget, batches, rot_epoch);
    }
    fn refresh_joints(
        _level: SimdLevel,
        budget: &[Budget],
        batches: &mut [Batch<8, Joints<8>>],
        rot_epoch: u32,
    ) {
        refresh_batches_8(budget, batches, rot_epoch);
    }
    fn contact_slice(
        level: SimdLevel,
        view: DisjointColorSlice<'_, BodyState3d, Batch<8, Patches<8>>, 8>,
        pass: Pass,
        step: u32,
        iter: u32,
        cfg: SolverConfig,
        static_a: bool,
        iso: bool,
    ) {
        dispatch_contact_policy!(run_w8, level, 8, view, pass, step, iter, cfg, static_a, iso);
    }
    fn spherical_slice(
        level: SimdLevel,
        view: DisjointColorSlice<'_, BodyState3d, Batch<8, Anchors<8>>, 8>,
        pass: Pass,
        step: u32,
        iter: u32,
        cfg: SolverConfig,
        static_a: bool,
        iso: bool,
    ) {
        dispatch_spherical_policy!(run_w8, level, 8, view, pass, step, iter, cfg, static_a, iso);
    }
    fn joints_slice(
        level: SimdLevel,
        view: DisjointColorSlice<'_, BodyState3d, Batch<8, Joints<8>>, 8>,
        pass: Pass,
        step: u32,
        iter: u32,
        cfg: SolverConfig,
        paths: &crate::path::PathRegistry,
    ) {
        dispatch_joints_pass!(run_w8, level, 8, view, pass, step, iter, cfg, paths);
    }
    fn overflow_contacts(args: OverflowArgs<'_, 8>, batches: &mut [Batch<8, Patches<8>>]) -> Res {
        dispatch_overflow_contacts!(run_w8_res, 8, args, batches)
    }
    fn overflow_spherical(args: OverflowArgs<'_, 8>, batches: &mut [Batch<8, Anchors<8>>]) -> Res {
        dispatch_simd_w8(Overflow { args, batches }).ok_or(BAD)?
    }
    fn overflow_joints(args: OverflowArgs<'_, 8>, batches: &mut [Batch<8, Joints<8>>]) -> Res {
        dispatch_simd_w8(Overflow { args, batches }).ok_or(BAD)?
    }
    fn solve_island_group(
        _level: SimdLevel,
        group: &mut IslandGroup<8>,
        cfg: SolverConfig,
        paths: &crate::path::PathRegistry,
        sample: bool,
    ) {
        solve_island_group_8(group, cfg, paths, sample);
    }
}

fn paired_corners(m: &Manifold3d) -> bool {
    let first = m.points[0].feature_id;
    let faces = (first.0 >> 8) as u8;
    let from_a = first == FeatureId3d::box_corner(faces, true, 0);
    m.points
        .iter()
        .enumerate()
        .all(|(i, p)| p.feature_id == FeatureId3d::box_corner(faces, from_a, i as u8))
}

#[test]
fn paired_rows_accept_both_corner_domains_in_order() {
    for from_a in [false, true] {
        let mut m = Manifold3d::default();
        for (i, p) in m.points.iter_mut().enumerate() {
            p.feature_id = FeatureId3d::box_corner(26, from_a, i as u8);
        }
        assert!(paired_corners(&m));
        m.points.swap(1, 2);
        assert!(!paired_corners(&m));
    }
}
