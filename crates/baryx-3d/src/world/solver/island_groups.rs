use super::*;

const GLOBAL: usize = usize::MAX;
const UNASSIGNED: usize = GLOBAL - 1;

#[derive(Default)]
pub(super) struct PartitionedIslandPlan<const W: usize> {
    pub(super) built: bool,
    pub(super) count: usize,
    pub(super) global_count: usize,
    pub(super) large: bool,
    pub(super) groups: Vec<IslandGroup<W>>,
    pub(super) order: Vec<usize>,
    pub(super) body_owner: Vec<(usize, usize)>,
    pub(super) contact_order: Vec<usize>,
    pub(super) link_order: Vec<usize>,
}
#[derive(Default)]
pub(super) struct IslandGroup<const W: usize> {
    pub(super) global: Vec<usize>,
    pub(super) states: Vec<BodyState3d>,
    pub(super) budgets: Vec<Budget>,
    pub(super) free: Vec<(Vec3, Vec3)>,
    pub(super) warm: Vec<BodyState3d>,
    pub(super) samples: Vec<(Vec3, Quat)>,
    pub(super) contacts: Storage<W, Patches<W>>,
    pub(super) spherical: Storage<W, Anchors<W>>,
    pub(super) joints: Storage<W, Joints<W>>,
    pub(super) runs: Vec<Run>,
    pub(super) error: Option<PhysicsError>,
}

impl<const W: usize> PartitionedIslandPlan<W> {
    pub(super) fn build<P: WorldPos3>(
        &mut self,
        s: &State<P>,
        topology: &Topology,
        graph: &ConstraintGraph,
        islands: &PersistentIslandGraph,
    ) -> Res {
        self.built = false;
        self.count = 0;
        self.large = false;
        let sims = &s.sets.awake_set.sims;
        self.global_count = sims.len();
        self.body_owner.clear();
        self.body_owner.resize(sims.len(), (UNASSIGNED, 0));
        // Mark individual endpoints first. A single marked member excludes
        // the whole dynamic component, including one-ended custom rows.
        let mut exclude = |slot: BodySlot| {
            if slot.set_index == SET_AWAKE {
                self.body_owner[slot.local_index as usize].0 = GLOBAL;
            }
        };
        for id in s.custom.solver_bodies() {
            exclude(s.slot(id)?);
        }
        #[cfg(feature = "articulation")]
        if s.trees.any_awake() {
            // Later substeps can introduce new link contacts. Coupling writes
            // global velocities, so no local copy may overwrite those impulses.
            self.body_owner.fill((GLOBAL, 0));
            self.built = true;
            return Ok(());
        }
        for (_, slot) in &topology.awake {
            if slot.body_type() == BodyType::Kinematic {
                exclude(*slot);
            }
        }
        for (color, bucket) in graph.ordered_color_stages() {
            let overflow = matches!(
                color,
                ColorStage::DynamicOverflow | ColorStage::StaticOverflow
            );
            if !overflow && topology.kinematic_budgets.is_empty() {
                continue;
            }
            for slots in bucket
                .contacts
                .iter()
                .chain(bucket.mesh_contacts.iter().map(|p| &p.0))
                .map(|&k| topology.contacts[k as usize].slots)
                .chain(
                    bucket
                        .joints
                        .iter()
                        .map(|&k| topology.joints[k as usize].slots),
                )
            {
                if overflow || slots.iter().any(|s| s.body_type() == BodyType::Kinematic) {
                    for slot in slots {
                        exclude(slot);
                    }
                }
            }
        }
        self.order.clear();
        self.order.extend(0..sims.len());
        if !self.order.is_sorted_by_key(|&i| sims[i].id.raw()) {
            self.order.sort_unstable_by_key(|&i| sims[i].id.raw());
        }
        // The first unvisited member is the component's minimum BodyId.
        // Root numbers and the island graph's linked-list order are immaterial.
        for &i in &self.order {
            if self.body_owner[i].0 != UNASSIGNED {
                continue;
            }
            let root = islands.island_of(sims[i].id.index).ok_or(BAD)?;
            let n = islands.body_count(root) as usize;
            if n > 64 {
                self.large = true;
                self.body_owner[i].0 = GLOBAL;
                continue;
            }
            // Single-body islands dominate mesh drops. Their only member is
            // already known, so avoid traversing the island list and directory.
            let mut members = [0usize; 64];
            let mut len = 0;
            let mut blocked = false;
            if n == 1 {
                members[0] = i;
                len = 1;
            } else {
                islands.visit_bodies(root, |id| {
                    if let Some(slot) = s.slots.get(id as usize)
                        && slot.set_index == SET_AWAKE
                        && len < 64
                    {
                        let j = slot.local_index as usize;
                        blocked |= self.body_owner[j].0 == GLOBAL;
                        members[len] = j;
                        len += 1;
                    }
                });
            }
            if len != n || n == 0 {
                return Err(BAD);
            }
            if blocked {
                for &j in &members[..len] {
                    self.body_owner[j].0 = GLOBAL;
                }
                continue;
            }
            if self.count == 0 || self.groups[self.count - 1].global.len() + n > 128 {
                if self.groups.len() == self.count {
                    self.groups.push(Default::default());
                }
                let group = &mut self.groups[self.count];
                group.global.clear();
                group.runs.clear();
                group.contacts.len = 0;
                group.contacts.active = 0;
                group.spherical.len = 0;
                group.spherical.active = 0;
                group.joints.len = 0;
                group.joints.active = 0;
                self.count += 1;
            }
            let group = &mut self.groups[self.count - 1];
            for &j in &members[..len] {
                self.body_owner[j] = (self.count - 1, group.global.len());
                group.global.push(j);
            }
            self.global_count -= n;
        }
        self.built = true;
        Ok(())
    }

    pub(super) fn push(
        &mut self,
        kind: Kind,
        id: usize,
        stage: usize,
        [a, b]: [BodySlot; 2],
    ) -> Option<(usize, usize, usize)> {
        let (ids, n) = owners(a, b);
        let index = self.body_owner[ids[0] as usize].0;
        if index >= self.count {
            return None;
        }
        debug_assert!(n == 1 || self.body_owner[ids[1] as usize].0 == index);
        let encode = |slot: BodySlot| {
            if slot.set_index == SET_AWAKE {
                encode_dynamic_state(self.body_owner[slot.local_index as usize].1 as u32)
            } else {
                STATIC_DUMMY_ENCODED
            }
        };
        let g = &mut self.groups[index];
        let fresh = g
            .runs
            .last()
            .is_none_or(|r| r.stage != stage || r.kind != kind);
        let new = fresh || g.runs.last().is_some_and(|r| r.count.is_multiple_of(W));
        macro_rules! push {
            ($storage:ident) => {{
                let end =
                    g.$storage
                        .push_local(id, new, encode(a), encode(b), STATIC_DUMMY_ENCODED);
                (end, g.$storage.items[end - 1].len - 1)
            }};
        }
        let (end, lane) = match kind {
            Kind::Contact => push!(contacts),
            Kind::Spherical => push!(spherical),
            _ => push!(joints),
        };
        if fresh {
            g.runs.push(Run {
                kind,
                stage,
                first: end - 1,
                end,
                count: 0,
                offset: 0,
                grain: 0,
                all_static_a: false,
                all_isotropic: false,
            });
        }
        if let Some(r) = g.runs.last_mut() {
            r.count += 1;
            r.end = end;
        }
        Some((index, end - 1, lane))
    }
}

// Split contiguous SIMD batches only. Neither the color proof nor the order of
// successive writes to any owner depends on the scheduler's worker count.
#[derive(Clone, Copy)]
pub(super) struct LargeIslandSplitter {
    workers: usize,
}
impl LargeIslandSplitter {
    pub(super) fn new(large: bool, scheduler: &dyn TaskScheduler) -> Self {
        Self {
            workers: if large {
                scheduler.worker_count().clamp(1, 16)
            } else {
                1
            },
        }
    }
    pub(super) fn preparation(self, batches: usize, fallback: usize) -> (TaskKind, usize) {
        if self.workers > 1 && batches > 1 {
            (TaskKind::IslandSplit, batches.div_ceil(self.workers * 2))
        } else {
            (TaskKind::SolverGang, fallback)
        }
    }
    pub(super) fn grain<const W: usize>(self, r: &Run) -> usize {
        let default = if r.kind == Kind::Spherical { 128 } else { 32 };
        if self.workers <= 1 {
            return default;
        }
        ((r.end - r.first).div_ceil(self.workers * 2) * W).clamp(W, default)
    }
}

impl<const W: usize> IslandGroup<W>
where
    Width<W>: LaneDispatch<W>,
{
    #[allow(clippy::too_many_arguments)]
    pub(super) fn solve<P: WorldPos3>(
        &mut self,
        s: &State<P>,
        broad: &Broad,
        prep: &Preparation<P>,
        budget: &[Budget],
        tracks: &Tracks,
        combiners: hooks::MaterialCombiners,
        level: SimdLevel,
    ) -> Res {
        let awake = &s.sets.awake_set;
        let cfg = s.config;
        let paths = s.paths.as_ref();
        self.states.clear();
        self.budgets.clear();
        let mut samples = 0;
        for &i in &self.global {
            self.states.push(awake.states[i]);
            self.budgets.push(budget[i]);
            samples += budget[i].steps as usize;
        }
        if cfg.enable_sleeping {
            self.free
                .resize(self.global.len(), (Vec3::ZERO, Vec3::ZERO));
        }
        let sample = !tracks.offsets.is_empty();
        if sample {
            self.samples.resize(samples, (Vec3::ZERO, Quat::IDENTITY));
        }
        macro_rules! prepare {
            ($storage:ident) => {
                for batch in &mut self.$storage.items[..self.$storage.len] {
                    if broad.modified_contacts {
                        batch.prepare::<P, true>(s, broad, budget, prep, combiners, false)?;
                    } else {
                        batch.prepare::<P, false>(s, broad, budget, prep, combiners, false)?;
                    }
                }
            };
        }
        prepare!(contacts);
        prepare!(spherical);
        prepare!(joints);
        <Width<W> as LaneDispatch<W>>::solve_island_group(level, self, cfg, paths, sample);
        Ok(())
    }
}

fn solve_prepared<const W: usize>(
    level: SimdLevel,
    group: &mut IslandGroup<W>,
    cfg: SolverConfig,
    paths: &crate::path::PathRegistry,
    sample: bool,
    run_pass: fn(
        SimdLevel,
        &mut IslandGroup<W>,
        Pass,
        u32,
        u32,
        SolverConfig,
        &crate::path::PathRegistry,
    ),
) where
    Width<W>: LaneDispatch<W>,
{
    let bounce = group.contacts.items[..group.contacts.len]
        .iter()
        .any(|b| b.bounce);
    let steps = group.budgets.iter().map(|r| r.steps).max().unwrap_or(0);
    let iters = group.budgets.iter().map(|r| r.iters).max().unwrap_or(1);
    for step in 0..steps {
        for (i, (v, r)) in group.states.iter_mut().zip(&mut group.budgets).enumerate() {
            if step < r.steps {
                r.integrate_velocity(v);
                if cfg.enable_sleeping && step + 1 == r.steps {
                    group.free[i] = (v.lin_vel, v.ang_vel);
                }
            }
        }
        if cfg.enable_restitution_propagation && bounce {
            for i in 0..cfg.restitution_iterations {
                run_pass(level, group, Pass::Propagate, step, i, cfg, paths);
            }
        }
        if cfg.enable_warm_starting {
            run_pass(level, group, Pass::Warm, step, 0, cfg, paths);
        }
        if step == 0 {
            sanitize(&mut group.states);
            if cfg.enable_determinism_log {
                group.warm.clone_from(&group.states);
            }
        }
        for i in 0..iters {
            run_pass(level, group, Pass::Push, step, i, cfg, paths);
        }
        let mut rotated = false;
        let mut offset = 0;
        for (v, r) in group.states.iter_mut().zip(&mut group.budgets) {
            if step < r.steps {
                if r.integrate_position(v) && r.rotating {
                    rotated |= r.refresh_inertia(v, step + 1);
                }
                if sample {
                    group.samples[offset + step as usize] = (v.delta_pos, v.delta_rot);
                }
            }
            offset += r.steps as usize;
        }
        if rotated {
            <Width<W> as LaneDispatch<W>>::refresh_contacts(
                level,
                &group.budgets,
                &mut group.contacts.items[..group.contacts.len],
                step + 1,
            );
            <Width<W> as LaneDispatch<W>>::refresh_spherical(
                level,
                &group.budgets,
                &mut group.spherical.items[..group.spherical.len],
                step + 1,
            );
            <Width<W> as LaneDispatch<W>>::refresh_joints(
                level,
                &group.budgets,
                &mut group.joints.items[..group.joints.len],
                step + 1,
            );
        }
        for i in 0..iters {
            run_pass(level, group, Pass::Relax, step, i, cfg, paths);
        }
        if bounce && !cfg.enable_restitution_propagation {
            run_pass(level, group, Pass::Finish, step, 0, cfg, paths);
        }
        run_pass(level, group, Pass::Finish, step, 1, cfg, paths);
    }
    for (v, r) in group.states.iter_mut().zip(&group.budgets) {
        r.finish_motion(v);
    }
}

// Keep the gather and the arithmetic in the same target-feature boundary.
// An out-of-line closure around batch.run would spill every AVX register.
struct LocalPass<'a, const W: usize, const PASS: u8> {
    group: &'a mut IslandGroup<W>,
    step: u32,
    iter: u32,
    cfg: SolverConfig,
    paths: &'a crate::path::PathRegistry,
}
impl<const W: usize, const PASS: u8> SimdDispatch for LocalPass<'_, W, PASS> {
    type Output = ();
    #[inline(always)]
    fn call<S: Simd>(self, s: S) {
        if S::LANES != W {
            return;
        }
        let pass = decode_pass(PASS);
        let Self {
            group: g,
            step,
            iter,
            cfg,
            paths,
        } = self;
        let states = ::core::cell::Cell::from_mut(g.states.as_mut_slice()).as_slice_of_cells();
        let io = |indices| LocalIo { states, indices };
        for r in &g.runs {
            let range = r.first..r.end;
            if r.kind == Kind::Contact {
                for b in &mut g.contacts.items[range] {
                    let (mut x, mut y) = (io(b.states.0), io(b.states.1));
                    macro_rules! contact {
                        ($mass:ty) => {
                            if b.static_a {
                                b.run_contact::<S, $mass, StaticSideA, PASS, _, _>(
                                    s,
                                    &mut DummyIo,
                                    &mut y,
                                    step,
                                    iter,
                                    cfg,
                                );
                            } else {
                                b.run_contact::<S, $mass, DynSideA<S, $mass>, PASS, _, _>(
                                    s, &mut x, &mut y, step, iter, cfg,
                                );
                            }
                        };
                    }
                    if b.isotropic {
                        contact!(IsoMass<S>);
                    } else {
                        contact!(FullMass<S>);
                    }
                }
            } else if PASS != Pass::Finish as u8 && PASS != Pass::Propagate as u8 {
                macro_rules! joints {
                    ($storage:ident) => {
                        for b in &mut g.$storage.items[range] {
                            b.run(
                                s,
                                &mut io(b.states.0),
                                &mut io(b.states.1),
                                pass,
                                step,
                                iter,
                                cfg,
                                paths,
                            );
                        }
                    };
                }
                if r.kind == Kind::Spherical {
                    joints!(spherical);
                } else {
                    joints!(joints);
                }
            }
        }
    }
}

#[inline(always)]
fn run_local_w4<F: SimdDispatch<Output = ()>>(level: SimdLevel, f: F) {
    dispatch_simd_w4(level, f);
}

#[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
#[inline(always)]
fn run_local_w8<F: SimdDispatch<Output = ()>>(_level: SimdLevel, f: F) {
    let _ = dispatch_simd_w8(f);
}

macro_rules! dispatch_local_pass {
    ($runner:ident, $level:expr, $W:literal, $group:expr, $pass:expr, $step:expr, $iter:expr, $cfg:expr, $paths:expr) => {{
        macro_rules! go {
            ($phase:ident) => {
                $runner(
                    $level,
                    LocalPass::<$W, { Pass::$phase as u8 }> {
                        group: $group,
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
            Pass::Finish => go!(Finish),
            Pass::Propagate => go!(Propagate),
        }
    }};
}

fn run_local_pass_4(
    level: SimdLevel,
    group: &mut IslandGroup<4>,
    pass: Pass,
    step: u32,
    iter: u32,
    cfg: SolverConfig,
    paths: &crate::path::PathRegistry,
) {
    dispatch_local_pass!(run_local_w4, level, 4, group, pass, step, iter, cfg, paths);
}

pub(super) fn solve_island_group_4(
    level: SimdLevel,
    group: &mut IslandGroup<4>,
    cfg: SolverConfig,
    paths: &crate::path::PathRegistry,
    sample: bool,
) {
    solve_prepared(level, group, cfg, paths, sample, run_local_pass_4);
}

#[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
fn run_local_pass_8(
    _level: SimdLevel,
    group: &mut IslandGroup<8>,
    pass: Pass,
    step: u32,
    iter: u32,
    cfg: SolverConfig,
    paths: &crate::path::PathRegistry,
) {
    dispatch_local_pass!(
        run_local_w8,
        SimdLevel::Avx2,
        8,
        group,
        pass,
        step,
        iter,
        cfg,
        paths
    );
}

#[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
pub(super) fn solve_island_group_8(
    group: &mut IslandGroup<8>,
    cfg: SolverConfig,
    paths: &crate::path::PathRegistry,
    sample: bool,
) {
    solve_prepared(SimdLevel::Avx2, group, cfg, paths, sample, run_local_pass_8);
}
