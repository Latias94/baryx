use super::*;

#[derive(Clone, Copy, Default, PartialEq)]
pub(super) struct Rate {
    pub(super) steps: u32,
    pub(super) iters: u32,
}
pub(super) struct Batch<const W: usize, D> {
    pub(super) a: MassBase<W>,
    pub(super) b: MassBase<W>,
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
pub(super) struct ContactArena<const W: usize> {
    pub(super) first_cold: Vec<PatchCold<W>>,
    pub(super) start: usize,
    pub(super) count: usize,
    // Borrowed by ownership only while the independent static kernel runs.
    pub(super) extra: ExtraArena<W>,
}
impl<const W: usize> ::core::ops::Deref for ContactArena<W> {
    type Target = ExtraArena<W>;
    fn deref(&self) -> &Self::Target {
        &self.extra
    }
}
#[derive(Default)]
pub(super) struct ExtraArena<const W: usize> {
    pub(super) extra_patches: Vec<Patch<W>>,
    pub(super) extra_cold: Vec<PatchCold<W>>,
}
#[derive(Default)]
pub(super) struct AnchorArena<const W: usize> {
    pub(super) soft_cols: Vec<AnchorSoftCols<W>>,
    pub(super) peaks: Vec<Peaks<W>>,
}
pub(super) struct ContactCols<'a, const W: usize> {
    pub(super) first: &'a mut PatchCold<W>,
    pub(super) extra: &'a mut [Patch<W>],
    pub(super) cold: &'a mut [PatchCold<W>],
}
impl<const W: usize> ContactCols<'_, W> {
    #[inline(always)]
    pub(super) fn patches<'a>(
        &'a mut self,
        first: &'a mut Patch<W>,
    ) -> impl Iterator<Item = (&'a mut Patch<W>, &'a mut PatchCold<W>)> {
        ::core::iter::once((first, &mut *self.first))
            .chain(self.extra.iter_mut().zip(&mut *self.cold))
    }
}
pub(super) struct AnchorCols<'a, const W: usize> {
    pub(super) soft: &'a mut AnchorSoftCols<W>,
    pub(super) peaks: &'a mut Peaks<W>,
}
pub(super) struct Work<'a, const W: usize, D: Rows<W>> {
    pub(super) batch: &'a mut Batch<W, D>,
    pub(super) masses: &'a mut [MassExtra<W>; 2],
    pub(super) cols: D::Columns<'a>,
}
#[derive(Default)]
pub(super) struct Storage<const W: usize, D: Rows<W>> {
    pub(super) arena: D::Arena,
    pub(super) masses: Vec<[MassExtra<W>; 2]>,
    pub(super) active: usize,
    pub(super) items: Vec<Batch<W, D>>,
    pub(super) len: usize,
}
struct Refresh<'work, 'a, const W: usize, D: Rows<W>> {
    budget: &'a [Budget],
    batches: &'a mut [Work<'work, W, D>],
    rot_epoch: u32,
}
impl<const W: usize, D: Rows<W>> SimdDispatch for Refresh<'_, '_, W, D> {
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
        for work in batches {
            let batch = &mut *work.batch;
            let [extra_a, extra_b] = &mut *work.masses;
            let mut changed = [false; W];
            for (i, lane) in changed.iter_mut().enumerate().take(batch.len) {
                for (id, mass, extra) in [
                    (batch.states.0[i], &mut batch.a, &mut *extra_a),
                    (batch.states.1[i], &mut batch.b, &mut *extra_b),
                ] {
                    if is_dynamic_state(id) {
                        let r = &budget[decode_state_index(id)];
                        if r.rot_epoch == rot_epoch {
                            mass.set_inv_i(extra, i, r.inv_i);
                            *lane = true;
                        }
                    }
                }
            }
            if !changed.contains(&true) {
                continue;
            }
            match batch.data.view(&mut work.cols) {
                View::Contact(p, mut cols) => {
                    let a = if batch.static_a {
                        None
                    } else {
                        Some(FullMass::read(s, &batch.a.with_extra(extra_a)))
                    };
                    let b = if batch.static_b {
                        None
                    } else {
                        Some(FullMass::read(s, &batch.b.with_extra(extra_b)))
                    };
                    let mask = X::load::<W>(s, |i| u8::from(changed[i]) as f32).gt(X::splat(s, 0.));
                    for (patch, cold) in cols.patches(&mut p.first) {
                        patch.refresh_mass(cold, s, a, b, mask, &changed);
                    }
                }
                View::Spherical(j, _) => j.isotropic = false,
                View::Joint(j, _) => {
                    for (i, &lane) in changed.iter().enumerate().take(batch.len) {
                        if lane
                            && matches!(
                                j.joint[i].kind,
                                JointKind3d::Fixed
                                    | JointKind3d::Prismatic(..)
                                    | JointKind3d::Motor(..)
                            )
                        {
                            let a = batch.a.with_extra(extra_a).rigid(
                                i,
                                Quat::IDENTITY,
                                Default::default(),
                            );
                            let b = batch.b.with_extra(extra_b).rigid(
                                i,
                                Quat::IDENTITY,
                                Default::default(),
                            );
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
    batches: &mut [Work<'_, 4, D>],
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
fn refresh_batches_8<D: Rows<8>>(
    budget: &[Budget],
    batches: &mut [Work<'_, 8, D>],
    rot_epoch: u32,
) {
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
    pub(super) fn push_local(
        &mut self,
        id: usize,
        new: bool,
        a: u32,
        b: u32,
        dummy: u32,
    ) -> Res<usize> {
        let end = self.push(id, new)?;
        let batch = &mut self.items[end - 1];
        if new {
            batch.states = ([dummy; W], [dummy; W]);
        }
        batch.states.0[batch.len - 1] = a;
        batch.states.1[batch.len - 1] = b;
        Ok(end)
    }
    pub(super) fn push(&mut self, id: usize, new: bool) -> Res<usize> {
        if new {
            if self.len == self.items.len() {
                self.items
                    .try_reserve(1)
                    .map_err(|_| PhysicsError::CapacityExceeded)?;
                self.items.push(Default::default());
            }
            self.items[self.len].len = 0;
            self.len += 1;
        }
        self.active += 1;
        let b = &mut self.items[self.len - 1];
        b.ids[b.len] = id;
        b.len += 1;
        Ok(self.len)
    }
}
#[derive(Clone, Copy)]
pub(super) struct Writeback {
    pub(super) group: usize,
    pub(super) batch: usize,
    pub(super) lane: usize,
    pub(super) first_patch: usize,
    pub(super) patch_count: u8,
    pub(super) flipped: bool,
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
    cols: &mut ContactCols<'_, W>,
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
    let mut dirty = false;
    for (c, column) in cols.patches(&mut p.first) {
        // Patches of the same pair can have independent response scales.
        if c.scaled {
            a.set_mass(C::read(s, body_a).scaled(
                column.mass_scale[0].read(s),
                column.inertia_scale[0].read(s),
            ));
            b.m = C::read(s, body_b).scaled(
                column.mass_scale[1].read(s),
                column.inertia_scale[1].read(s),
            );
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
                let gap = build_gap(s, c, column, &a, &b, n, pose);
                let mut speeds = [z; 4];
                for (k, pt) in c.points.iter().take(c.max_points).enumerate() {
                    let (ra, rb) = pt.arms(s);
                    let l = pt.lambda.read(s);
                    let v = n.dot(a.rel_vel(&b, ra, rb));
                    let g = gap.at(ra, rb, pt.separation.read(s));
                    let live = c.count.read(s).gt(X::splat(s, k as f32));
                    let mid_hit =
                        s.mask_and(live, s.mask_and(l.eq(z), s.mask_not((g + v * h).gt(z))));
                    speeds[k] = (-v).max(z).when(mid_hit, z);
                }
                c.record_point_speeds(column, &speeds, active);
            }
            for i in 0..len {
                if !active[i] {
                    continue;
                }
                c.tangent_u.0[i] = 0.;
                c.tangent_v.0[i] = 0.;
                if c.has_rolling {
                    column.roll.set(i, Vec3::ZERO);
                }
                c.spin.0[i] = 0.;
                for pt in &mut c.points {
                    pt.lambda.0[i] = 0.;
                }
            }
        }
        if PASS == Pass::Relax as u8 {
            patch_relax(
                s, c, column, &mut a, &mut b, h, cfg, active, all_active, pose,
            );
            // Refine rolling lanes without spilling either endpoint. Inactive
            // lanes cannot scatter, and ordinary neighbors keep their first sweep.
            if c.has_rolling {
                let lanes = policy::rolling_lanes(active, &column.rolling.0, &c.count.0);
                let mask = s.mask_and(
                    column.rolling.read(s).gt(X::splat(s, 0.)),
                    c.count.read(s).gt(X::splat(s, 1.)),
                );
                if s.bitmask(mask) != 0 {
                    let saved_a = a.velocities(s);
                    let (v, w) = (b.v, b.w);
                    for _ in 0..policy::ROLLING_REFINEMENTS {
                        patch_relax(s, c, column, &mut a, &mut b, h, cfg, &lanes, false, pose);
                    }
                    a.merge_refinement(mask, saved_a);
                    b.v = b.v.when(mask, v);
                    b.w = b.w.when(mask, w);
                }
            }
            dirty = true;
        } else {
            match pass {
                Pass::Warm => {
                    dirty |= patch_warm(s, c, column, &mut a, &mut b, step, h, active, pose);
                }
                Pass::Propagate => {
                    dirty |=
                        patch_propagate(s, c, column, &mut a, &mut b, iter, h, cfg, active, pose);
                }
                Pass::Finish => {
                    dirty |= patch_finish(s, c, column, &mut a, &mut b, iter, cfg, active, pose);
                }
                Pass::Push => {
                    patch_push(
                        s, c, column, &mut a, &mut b, h, cfg, active, all_active, pose,
                    );
                    dirty = true;
                }
                Pass::Relax => {}
            }
        }
    }
    if dirty {
        a.scatter(x, active, all_active);
        b.scatter(y, active, all_active);
    }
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
    cols: &mut AnchorCols<'_, W>,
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
    spherical_kernel::<S, C, A, W>(
        s, j, cols.soft, &mut a, &mut b, pass, step, active, all_active,
    );
    if (pass == Pass::Push || pass == Pass::Relax) && cols.peaks.any {
        for (i, &live) in active.iter().take(len).enumerate() {
            let peak = &mut cols.peaks.lanes[i];
            if peak.enabled && live && iter + 1 == rate[i].iters {
                peak.record((j.linear.get(i).to_dvec3().length(), 0.), h_col.0[i]);
            }
        }
    }
    a.scatter(x, active, all_active);
    b.scatter(y, active, all_active);
}

impl<const W: usize> Work<'_, W, Patches<W>> {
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
        let batch = &mut *self.batch;
        let mass_a = batch.a.with_extra(&self.masses[0]);
        let mass_b = batch.b.with_extra(&self.masses[1]);
        let pass = decode_pass(PASS);
        let enabled = |r: Rate| {
            step < r.steps && (pass == Pass::Finish || pass == Pass::Propagate || iter < r.iters)
        };
        if batch.uniform && !enabled(batch.rate[0]) {
            return;
        }
        if contact_pass_early_out(pass, iter, batch.bounce, cfg) {
            return;
        }
        let all_active = batch.len == W && batch.uniform && !batch.has_invalid;
        let mut active = [true; W];
        if !all_active {
            for (i, lane) in active.iter_mut().enumerate() {
                *lane =
                    i < batch.len && !batch.invalid[i] && (batch.uniform || enabled(batch.rate[i]));
            }
        }
        let cold = !cfg.enable_warm_starting && PASS == Pass::Push as u8 && iter == 0;
        solve_contact_patches::<S, C, A, W, PASS, IOA, IOB>(
            s,
            &mut batch.data,
            &mut self.cols,
            &mass_a,
            &mass_b,
            &batch.h,
            batch.len,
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

impl<const W: usize> Work<'_, W, Anchors<W>> {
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
        let batch = &mut *self.batch;
        let mass_a = batch.a.with_extra(&self.masses[0]);
        let mass_b = batch.b.with_extra(&self.masses[1]);
        let enabled = |r: Rate| step < r.steps && iter < r.iters;
        if batch.uniform && !enabled(batch.rate[0]) {
            return;
        }
        let all_active = batch.len == W && batch.uniform && !batch.has_invalid;
        let mut active = [true; W];
        if !all_active {
            for (i, lane) in active.iter_mut().enumerate() {
                *lane =
                    i < batch.len && !batch.invalid[i] && (batch.uniform || enabled(batch.rate[i]));
            }
        }
        let cold = !cfg.enable_warm_starting && pass == Pass::Push && iter == 0;
        solve_spherical_batch::<S, C, A, W, IOA, IOB>(
            s,
            &mut batch.data,
            &mut self.cols,
            &mass_a,
            &mass_b,
            &batch.h,
            &batch.rate,
            batch.len,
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
impl<const W: usize, D: Rows<W>> Work<'_, W, D> {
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
        let batch = &mut *self.batch;
        let mass_a = batch.a.with_extra(&self.masses[0]);
        let mass_b = batch.b.with_extra(&self.masses[1]);
        let enabled = |r: Rate| {
            step < r.steps && (pass == Pass::Finish || pass == Pass::Propagate || iter < r.iters)
        };
        if batch.uniform && !enabled(batch.rate[0]) {
            return;
        }
        let all_active = batch.len == W && batch.uniform && !batch.has_invalid;
        let mut active = [true; W];
        if !all_active {
            for (i, lane) in active.iter_mut().enumerate() {
                *lane =
                    i < batch.len && !batch.invalid[i] && (batch.uniform || enabled(batch.rate[i]));
            }
        }
        // Rate is lane-local, including extra sweeps and substeps. Sample
        // at final Push AND final Relax so stretch loads in Push and friction
        // loads in Relax are both captured for breakable joints.
        let final_push = |i: usize| pass == Pass::Push && iter + 1 == batch.rate[i].iters;
        let final_relax = |i: usize| pass == Pass::Relax && iter + 1 == batch.rate[i].iters;
        let cold = !cfg.enable_warm_starting && pass == Pass::Push && iter == 0;
        if let View::Joint(j, cols) = batch.data.view(&mut self.cols) {
            if j.kind != Kind::Joint {
                let mut a = DynSideA::<S, FullMass<S>>::gather(s, &mass_a, x, true);
                let mut b = ContactBody::<S, FullMass<S>>::gather(s, &mass_b, y, true);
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
                    cols.soft,
                    s,
                    &mut a,
                    &mut b,
                    x,
                    y,
                    batch.h.read(s),
                    pass,
                    step,
                    &active,
                    all_active,
                );
                if (pass == Pass::Push || pass == Pass::Relax) && cols.peaks.any {
                    for i in 0..batch.len {
                        let peak = &mut cols.peaks.lanes[i];
                        if peak.enabled && active[i] && (final_push(i) || final_relax(i)) {
                            let reaction = reaction_impulses(
                                &j.joint[i],
                                j.anchors.linear.get(i),
                                x.lane(i).delta_rot * j.a[i],
                                y.lane(i).delta_rot * j.b[i],
                            );
                            peak.record(reaction, batch.h.0[i]);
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
            for i in 0..batch.len {
                if active[i] {
                    let mut a = mass_a.rigid(i, j.a[i], x.lane(i));
                    let mut b = mass_b.rigid(i, j.b[i], y.lane(i));
                    if cold {
                        j.joint[i].linear = Vec3::ZERO;
                        j.joint[i].angular = Vec3::ZERO;
                        j.joint[i].rows.fill(0.);
                    }
                    j.joint[i].solve(&mut a, &mut b, batch.h.0[i], phase, paths);
                    let joint = &mut j.joint[i];
                    if final_relax(i) {
                        joint.advance_phase(&a, &b, batch.h.0[i]);
                    }
                    if (final_push(i) || final_relax(i)) && cols.peaks.any {
                        let peak = &mut cols.peaks.lanes[i];
                        if peak.enabled {
                            peak.record(
                                reaction_impulses(
                                    joint,
                                    joint.linear,
                                    a.orientation(),
                                    b.orientation(),
                                ),
                                batch.h.0[i],
                            );
                        }
                    }
                    x.put(i, a.state);
                    y.put(i, b.state);
                }
            }
            return;
        }
        if let View::Spherical(j, mut cols) = batch.data.view(&mut self.cols) {
            match (batch.static_a, batch.isotropic) {
                (true, true) => {
                    let mut dummy = DummyIo;
                    solve_spherical_batch::<S, IsoMass<S>, StaticSideA, W, _, _>(
                        s,
                        j,
                        &mut cols,
                        &mass_a,
                        &mass_b,
                        &batch.h,
                        &batch.rate,
                        batch.len,
                        &mut dummy,
                        y,
                        pass,
                        step,
                        iter,
                        &active,
                        all_active,
                        cold,
                    );
                }
                (true, false) => {
                    let mut dummy = DummyIo;
                    solve_spherical_batch::<S, FullMass<S>, StaticSideA, W, _, _>(
                        s,
                        j,
                        &mut cols,
                        &mass_a,
                        &mass_b,
                        &batch.h,
                        &batch.rate,
                        batch.len,
                        &mut dummy,
                        y,
                        pass,
                        step,
                        iter,
                        &active,
                        all_active,
                        cold,
                    );
                }
                (false, true) => {
                    solve_spherical_batch::<S, IsoMass<S>, DynSideA<S, IsoMass<S>>, W, _, _>(
                        s,
                        j,
                        &mut cols,
                        &mass_a,
                        &mass_b,
                        &batch.h,
                        &batch.rate,
                        batch.len,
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
                (false, false) => {
                    solve_spherical_batch::<S, FullMass<S>, DynSideA<S, FullMass<S>>, W, _, _>(
                        s,
                        j,
                        &mut cols,
                        &mass_a,
                        &mass_b,
                        &batch.h,
                        &batch.rate,
                        batch.len,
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
mod prepare;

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
        view: DisjointColorSlice<'_, BodyState3d, Work<'_, W, Patches<W>>, W>,
        step: u32,
        iter: u32,
        cfg: SolverConfig,
    );
    fn run_spherical<S: Simd, const W: usize>(
        simd: S,
        view: DisjointColorSlice<'_, BodyState3d, Work<'_, W, Anchors<W>>, W>,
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
        mut view: DisjointColorSlice<'_, BodyState3d, Work<'_, W, Patches<W>>, W>,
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
        mut view: DisjointColorSlice<'_, BodyState3d, Work<'_, W, Anchors<W>>, W>,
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
        mut view: DisjointColorSlice<'_, BodyState3d, Work<'_, W, Patches<W>>, W>,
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
        mut view: DisjointColorSlice<'_, BodyState3d, Work<'_, W, Anchors<W>>, W>,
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
        mut view: DisjointColorSlice<'_, BodyState3d, Work<'_, W, Patches<W>>, W>,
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
        mut view: DisjointColorSlice<'_, BodyState3d, Work<'_, W, Anchors<W>>, W>,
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
        mut view: DisjointColorSlice<'_, BodyState3d, Work<'_, W, Patches<W>>, W>,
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
        mut view: DisjointColorSlice<'_, BodyState3d, Work<'_, W, Anchors<W>>, W>,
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

struct ContactKernel<'work, 'a, const W: usize, const PASS: u8, Pol> {
    view: DisjointColorSlice<'a, BodyState3d, Work<'work, W, Patches<W>>, W>,
    step: u32,
    iter: u32,
    cfg: SolverConfig,
    _policy: ::core::marker::PhantomData<Pol>,
}
impl<const W: usize, const PASS: u8, Pol: PairPolicy> SimdDispatch
    for ContactKernel<'_, '_, W, PASS, Pol>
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

struct SphericalKernel<'work, 'a, const W: usize, const PASS: u8, Pol> {
    view: DisjointColorSlice<'a, BodyState3d, Work<'work, W, Anchors<W>>, W>,
    step: u32,
    iter: u32,
    cfg: SolverConfig,
    _policy: ::core::marker::PhantomData<Pol>,
}
impl<const W: usize, const PASS: u8, Pol: PairPolicy> SimdDispatch
    for SphericalKernel<'_, '_, W, PASS, Pol>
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

struct JointsKernel<'work, 'a, const W: usize, const PASS: u8> {
    view: DisjointColorSlice<'a, BodyState3d, Work<'work, W, Joints<W>>, W>,
    step: u32,
    iter: u32,
    cfg: SolverConfig,
    paths: &'a crate::path::PathRegistry,
}
impl<const W: usize, const PASS: u8> SimdDispatch for JointsKernel<'_, '_, W, PASS> {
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
struct OverflowContact<'work, 'a, 'b, const W: usize, const PASS: u8> {
    args: OverflowArgs<'a, W>,
    batches: &'b mut [Work<'work, W, Patches<W>>],
}
impl<const W: usize, const PASS: u8> SimdDispatch for OverflowContact<'_, '_, '_, W, PASS> {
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
            debug_assert_eq!(batch.batch.len, 1);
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

struct Overflow<'work, 'a, 'b, const W: usize, D: Rows<W>> {
    args: OverflowArgs<'a, W>,
    batches: &'b mut [Work<'work, W, D>],
}
impl<const W: usize, D: Rows<W>> SimdDispatch for Overflow<'_, '_, '_, W, D> {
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
            debug_assert_eq!(batch.batch.len, 1);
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
        batches: &mut [Work<'_, W, Patches<W>>],
        rot_epoch: u32,
    );
    fn refresh_spherical(
        level: SimdLevel,
        budget: &[Budget],
        batches: &mut [Work<'_, W, Anchors<W>>],
        rot_epoch: u32,
    );
    fn refresh_joints(
        level: SimdLevel,
        budget: &[Budget],
        batches: &mut [Work<'_, W, Joints<W>>],
        rot_epoch: u32,
    );
    #[allow(clippy::too_many_arguments)]
    fn contact_slice(
        level: SimdLevel,
        view: DisjointColorSlice<'_, BodyState3d, Work<'_, W, Patches<W>>, W>,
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
        view: DisjointColorSlice<'_, BodyState3d, Work<'_, W, Anchors<W>>, W>,
        pass: Pass,
        step: u32,
        iter: u32,
        cfg: SolverConfig,
        static_a: bool,
        iso: bool,
    );
    fn joints_slice(
        level: SimdLevel,
        view: DisjointColorSlice<'_, BodyState3d, Work<'_, W, Joints<W>>, W>,
        pass: Pass,
        step: u32,
        iter: u32,
        cfg: SolverConfig,
        paths: &crate::path::PathRegistry,
    );
    fn overflow_contacts(args: OverflowArgs<'_, W>, batches: &mut [Work<'_, W, Patches<W>>])
    -> Res;
    fn overflow_spherical(
        args: OverflowArgs<'_, W>,
        batches: &mut [Work<'_, W, Anchors<W>>],
    ) -> Res;
    fn overflow_joints(args: OverflowArgs<'_, W>, batches: &mut [Work<'_, W, Joints<W>>]) -> Res;
    fn fuse(level: SimdLevel, group: &mut IslandGroup<W>, cfg: SolverConfig);
    fn local_pass(level: SimdLevel, group: &mut LocalRows<'_, W>, pass: Pass, step: u32, iter: u32);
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
        batches: &mut [Work<'_, 4, Patches<4>>],
        rot_epoch: u32,
    ) {
        refresh_batches_4(level, budget, batches, rot_epoch);
    }
    fn refresh_spherical(
        level: SimdLevel,
        budget: &[Budget],
        batches: &mut [Work<'_, 4, Anchors<4>>],
        rot_epoch: u32,
    ) {
        refresh_batches_4(level, budget, batches, rot_epoch);
    }
    fn refresh_joints(
        level: SimdLevel,
        budget: &[Budget],
        batches: &mut [Work<'_, 4, Joints<4>>],
        rot_epoch: u32,
    ) {
        refresh_batches_4(level, budget, batches, rot_epoch);
    }
    fn contact_slice(
        level: SimdLevel,
        view: DisjointColorSlice<'_, BodyState3d, Work<'_, 4, Patches<4>>, 4>,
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
        view: DisjointColorSlice<'_, BodyState3d, Work<'_, 4, Anchors<4>>, 4>,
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
        view: DisjointColorSlice<'_, BodyState3d, Work<'_, 4, Joints<4>>, 4>,
        pass: Pass,
        step: u32,
        iter: u32,
        cfg: SolverConfig,
        paths: &crate::path::PathRegistry,
    ) {
        dispatch_joints_pass!(run_w4, level, 4, view, pass, step, iter, cfg, paths);
    }
    fn overflow_contacts(
        args: OverflowArgs<'_, 4>,
        batches: &mut [Work<'_, 4, Patches<4>>],
    ) -> Res {
        dispatch_overflow_contacts!(run_w4_res, 4, args, batches)
    }
    fn overflow_spherical(
        args: OverflowArgs<'_, 4>,
        batches: &mut [Work<'_, 4, Anchors<4>>],
    ) -> Res {
        dispatch_simd_w4(args.level, Overflow { args, batches })
    }
    fn overflow_joints(args: OverflowArgs<'_, 4>, batches: &mut [Work<'_, 4, Joints<4>>]) -> Res {
        dispatch_simd_w4(args.level, Overflow { args, batches })
    }
    fn fuse(level: SimdLevel, group: &mut IslandGroup<4>, cfg: SolverConfig) {
        fuse_4(level, group, cfg);
    }
    fn local_pass(
        level: SimdLevel,
        group: &mut LocalRows<'_, 4>,
        pass: Pass,
        step: u32,
        iter: u32,
    ) {
        run_local_pass_4(level, group, pass, step, iter);
    }
}

#[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
impl LaneDispatch<8> for Width<8> {
    fn refresh_contacts(
        _level: SimdLevel,
        budget: &[Budget],
        batches: &mut [Work<'_, 8, Patches<8>>],
        rot_epoch: u32,
    ) {
        refresh_batches_8(budget, batches, rot_epoch);
    }
    fn refresh_spherical(
        _level: SimdLevel,
        budget: &[Budget],
        batches: &mut [Work<'_, 8, Anchors<8>>],
        rot_epoch: u32,
    ) {
        refresh_batches_8(budget, batches, rot_epoch);
    }
    fn refresh_joints(
        _level: SimdLevel,
        budget: &[Budget],
        batches: &mut [Work<'_, 8, Joints<8>>],
        rot_epoch: u32,
    ) {
        refresh_batches_8(budget, batches, rot_epoch);
    }
    fn contact_slice(
        level: SimdLevel,
        view: DisjointColorSlice<'_, BodyState3d, Work<'_, 8, Patches<8>>, 8>,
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
        view: DisjointColorSlice<'_, BodyState3d, Work<'_, 8, Anchors<8>>, 8>,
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
        view: DisjointColorSlice<'_, BodyState3d, Work<'_, 8, Joints<8>>, 8>,
        pass: Pass,
        step: u32,
        iter: u32,
        cfg: SolverConfig,
        paths: &crate::path::PathRegistry,
    ) {
        dispatch_joints_pass!(run_w8, level, 8, view, pass, step, iter, cfg, paths);
    }
    fn overflow_contacts(
        args: OverflowArgs<'_, 8>,
        batches: &mut [Work<'_, 8, Patches<8>>],
    ) -> Res {
        dispatch_overflow_contacts!(run_w8_res, 8, args, batches)
    }
    fn overflow_spherical(
        args: OverflowArgs<'_, 8>,
        batches: &mut [Work<'_, 8, Anchors<8>>],
    ) -> Res {
        dispatch_simd_w8(Overflow { args, batches }).ok_or(BAD)?
    }
    fn overflow_joints(args: OverflowArgs<'_, 8>, batches: &mut [Work<'_, 8, Joints<8>>]) -> Res {
        dispatch_simd_w8(Overflow { args, batches }).ok_or(BAD)?
    }
    fn fuse(_level: SimdLevel, group: &mut IslandGroup<8>, cfg: SolverConfig) {
        fuse_8(group, cfg);
    }
    fn local_pass(
        _level: SimdLevel,
        group: &mut LocalRows<'_, 8>,
        pass: Pass,
        step: u32,
        iter: u32,
    ) {
        run_local_pass_8(group, pass, step, iter);
    }
}

pub(super) fn paired_corners(m: &Manifold3d) -> bool {
    let first = m.points[0].feature_id;
    let faces = (first.0 >> 8) as u8;
    let from_a = first == FeatureId3d::box_corner(faces, true, 0);
    m.points
        .iter()
        .enumerate()
        .all(|(i, p)| p.feature_id == FeatureId3d::box_corner(faces, from_a, i as u8))
}
