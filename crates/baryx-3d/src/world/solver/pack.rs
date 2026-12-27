use super::*;

// Fixed awake ranges include unconstrained bodies. Within a range the global
// graph's color order is retained, even for owners resting on several fixtures.
const STATIC_GROUP_SIZE: usize = 64;
#[derive(Default)]
pub(super) struct StaticContactPlan<const W: usize> {
    pub(super) built: bool,
    pub(super) count: usize,
    pub(super) groups: Vec<StaticContactGroup<W>>,
    order: Vec<(usize, usize, usize)>,
    rows_per_group: Option<usize>,
}
#[derive(Default)]
pub(super) struct StaticContactGroup<const W: usize> {
    start: usize,
    states: Vec<BodyState3d>,
    budgets: Vec<Budget>,
    free: Vec<Vec3>,
    samples: Vec<(Vec3, Quat)>,
    batches: Storage<W, Patches<W>>,
    // Rows of one color are disjoint. Keep one open batch per dynamic side.
    open: [Option<usize>; 2],
    pub(super) error: Option<PhysicsError>,
}
impl<const W: usize> StaticContactPlan<W> {
    pub(super) fn build(&mut self, topology: &Topology, graph: &ConstraintGraph) {
        self.built = true;
        self.count = 0;
        if topology.contacts.is_empty()
            || !topology.joints.is_empty()
            || topology
                .awake
                .iter()
                .any(|(_, slot)| slot.body_type() != BodyType::Dynamic)
            || topology.contacts.iter().any(|p| {
                p.sensor.is_none()
                    && !matches!(
                        p.slots.map(|slot| slot.body_type()),
                        [BodyType::Dynamic, BodyType::Static]
                            | [BodyType::Static, BodyType::Dynamic]
                    )
            })
        {
            return;
        }
        let count = topology.awake.len().div_ceil(STATIC_GROUP_SIZE);
        while self.groups.len() < count {
            self.groups.push(Default::default());
        }
        for (i, group) in self.groups[..count].iter_mut().enumerate() {
            group.start = i * STATIC_GROUP_SIZE;
            group.batches.active = 0;
            group.batches.len = 0;
            group.open = [None; 2];
        }
        self.order.clear();
        for (stage, (color, bucket)) in graph.ordered_color_stages().enumerate() {
            if matches!(
                color,
                ColorStage::DynamicOverflow | ColorStage::StaticOverflow
            ) && (!bucket.contacts.is_empty() || !bucket.mesh_contacts.is_empty())
            {
                return;
            }
            for &k in bucket
                .contacts
                .iter()
                .chain(bucket.mesh_contacts.iter().map(|p| &p.0))
            {
                let [a, b] = topology.contacts[k as usize].slots;
                let (ids, n) = owners(a, b);
                if n != 1 {
                    return;
                }
                let index = ids[0] as usize;
                let g = index / STATIC_GROUP_SIZE;
                let local = encode_dynamic_state((index % STATIC_GROUP_SIZE) as u32);
                let group = &mut self.groups[g];
                let side = usize::from(a.body_type() == BodyType::Static);
                let batches = &mut group.batches;
                // A skewed layout can concentrate all pairs in one group.
                // Fall back to the reserved global pack before growing locally.
                if self
                    .rows_per_group
                    .is_some_and(|limit| batches.active >= limit)
                {
                    return;
                }
                let batch = if let Some(index) = group.open[side]
                    && batches.items[index].run_idx == stage
                    && batches.items[index].len < W
                {
                    let row = &mut batches.items[index];
                    row.ids[row.len] = k as usize;
                    row.len += 1;
                    batches.active += 1;
                    index
                } else {
                    let index = batches.push(k as usize, true) - 1;
                    let row = &mut batches.items[index];
                    row.run_idx = stage;
                    row.states = ([STATIC_DUMMY_ENCODED; W], [STATIC_DUMMY_ENCODED; W]);
                    group.open[side] = Some(index);
                    index
                };
                let row = &mut batches.items[batch];
                if side == 0 {
                    row.states.0[row.len - 1] = local;
                } else {
                    row.states.1[row.len - 1] = local;
                }
                self.order.push((g, batch, batches.items[batch].len - 1));
            }
        }
        if !self.order.is_empty() {
            self.count = count;
        }
    }
    pub(super) fn store<P: WorldPos3>(
        &self,
        s: &mut State<P>,
        read: &mut [BodyState3d],
        tracks: &mut Tracks,
        events: &mut StepEvents,
    ) -> Res {
        for g in &self.groups[..self.count] {
            let range = g.start..g.start + g.states.len();
            s.sets.awake_set.states[range.clone()].copy_from_slice(&g.states);
            if s.config.enable_sleeping {
                for (dst, &v) in read[1..][range].iter_mut().zip(&g.free) {
                    dst.lin_vel = v;
                }
            }
            if !tracks.offsets.is_empty() {
                let offset = tracks.offsets[g.start];
                tracks.samples[offset..offset + g.samples.len()].copy_from_slice(&g.samples);
            }
        }
        // Preserve the global order for hit events and quarantine, including slabs.
        for &(g, b, i) in &self.order {
            self.groups[g].batches.items[b].store_lane(i, s, events, &[])?;
        }
        Ok(())
    }
}
impl<const W: usize> StaticContactGroup<W> {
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
        let cfg = s.config;
        let end = (self.start + STATIC_GROUP_SIZE).min(budget.len());
        let range = self.start..end;
        let sims = &s.sets.awake_set.sims[range.clone()];
        self.states.clear();
        self.states
            .extend_from_slice(&s.sets.awake_set.states[range.clone()]);
        self.budgets.clear();
        self.budgets.extend_from_slice(&budget[range]);
        if cfg.enable_sleeping {
            self.free.resize(sims.len(), Vec3::ZERO);
        }
        let offsets = &tracks.offsets;
        if !offsets.is_empty() {
            // All owners are dynamic, so each substep has one CCD sample.
            let stop = offsets.get(end).copied().unwrap_or(tracks.samples.len());
            self.samples
                .resize(stop - offsets[self.start], (Vec3::ZERO, Quat::IDENTITY));
        }
        let batches = &mut self.batches.items[..self.batches.len];
        let mut bounce = false;
        for b in batches.iter_mut() {
            if broad.modified_contacts {
                b.prepare::<P, true>(s, broad, budget, prep, combiners, false)?;
            } else {
                b.prepare::<P, false>(s, broad, budget, prep, combiners, false)?;
            }
            bounce |= b.bounce;
        }
        let steps = self.budgets.iter().map(|r| r.steps).max().unwrap_or(0);
        let iters = self.budgets.iter().map(|r| r.iters).max().unwrap_or(1);
        let states = &mut self.states;
        for step in 0..steps {
            let run =
                |states: &mut [BodyState3d], batches: &mut [Batch<W, Patches<W>>], pass, iter| {
                    dispatch_simd(
                        level,
                        StaticPass {
                            states,
                            batches,
                            pass,
                            step,
                            iter,
                            cfg,
                        },
                    );
                };
            for (i, (v, r)) in states.iter_mut().zip(&mut self.budgets).enumerate() {
                if step < r.steps {
                    r.integrate_velocity(&sims[i], v);
                    if cfg.enable_sleeping && step + 1 == r.steps {
                        self.free[i] = v.lin_vel;
                    }
                }
            }
            if cfg.enable_restitution_propagation && bounce {
                for i in 0..cfg.restitution_iterations {
                    run(states, batches, Pass::Propagate, i);
                }
            }
            if cfg.enable_warm_starting {
                run(states, batches, Pass::Warm, 0);
            }
            if step == 0 {
                sanitize(states);
            }
            for i in 0..iters {
                run(states, batches, Pass::Push, i);
            }
            let mut rotated = false;
            for (i, (v, r)) in states.iter_mut().zip(&mut self.budgets).enumerate() {
                if step < r.steps {
                    if r.integrate_position(v) && r.rotating {
                        rotated |= r.refresh_inertia(&sims[i], v, step + 1);
                    }
                    if !offsets.is_empty() {
                        let start = offsets[self.start + i] - offsets[self.start];
                        self.samples[start + step as usize] = (v.delta_pos, v.delta_rot);
                    }
                }
            }
            if rotated {
                refresh_batches(level, &self.budgets, batches, step + 1);
            }
            for i in 0..iters {
                run(states, batches, Pass::Relax, i);
            }
            if bounce && !cfg.enable_restitution_propagation {
                run(states, batches, Pass::Finish, 0);
            }
            run(states, batches, Pass::Finish, 1);
        }
        sanitize(states);
        Ok(())
    }
}
struct StaticPass<'a, const W: usize> {
    states: &'a mut [BodyState3d],
    batches: &'a mut [Batch<W, Patches<W>>],
    pass: Pass,
    step: u32,
    iter: u32,
    cfg: SolverConfig,
}
impl<const W: usize> SimdDispatch for StaticPass<'_, W> {
    type Output = ();
    #[inline(always)]
    fn call<S: Simd>(self, s: S) {
        if S::LANES != W {
            return;
        }
        let states = ::core::cell::Cell::from_mut(self.states).as_slice_of_cells();
        for batch in self.batches {
            debug_assert!(batch.static_a ^ batch.static_b);
            let mut owner = LocalIo {
                states,
                indices: if batch.static_a {
                    batch.states.1
                } else {
                    batch.states.0
                },
            };
            macro_rules! contact {
                ($mass:ty) => {
                    if batch.static_a {
                        batch.run_contact::<S, $mass, StaticSideA, _, _>(
                            s,
                            &mut DummyIo,
                            &mut owner,
                            self.pass,
                            self.step,
                            self.iter,
                            self.cfg,
                        )
                    } else {
                        batch.run_contact::<S, $mass, DynSideA<S, $mass, true>, _, _>(
                            s,
                            &mut owner,
                            &mut DummyIo,
                            self.pass,
                            self.step,
                            self.iter,
                            self.cfg,
                        )
                    }
                };
            }
            if batch.isotropic {
                contact!(IsoMass<S>)
            } else {
                contact!(FullMass<S>)
            }
        }
    }
}

// Persistent local storage. Only local indices enter the worker loop, so the
// global states and topology remain shared read-only until the ordered merge.
#[derive(Default)]
pub(super) struct IslandGroupPlan<const W: usize> {
    pub(super) built: bool,
    pub(super) count: usize,
    pub(super) groups: Vec<IslandGroup<W>>,
    pub(super) order: Vec<usize>,
    pub(super) body_owner: Vec<(usize, usize)>,
    pub(super) joint_owner: Vec<GroupLink>,
    rows_per_group: Option<usize>,
}
#[derive(Default)]
pub(super) struct IslandGroup<const W: usize> {
    pub(super) global: Vec<usize>,
    pub(super) states: Vec<BodyState3d>,
    pub(super) budgets: Vec<Budget>,
    pub(super) free: Vec<Vec3>,
    pub(super) warm: Vec<BodyState3d>,
    pub(super) spherical: Storage<W, Anchors<W>>,
    pub(super) joints: Storage<W, Joints<W>>,
    pub(super) runs: Vec<Run>,
    pub(super) error: Option<PhysicsError>,
}
impl<const W: usize> IslandGroupPlan<W> {
    pub(super) fn build<P: WorldPos3>(
        &mut self,
        s: &State<P>,
        topology: &Topology,
        graph: &ConstraintGraph,
        islands: &PersistentIslandGraph,
    ) {
        self.built = true;
        self.count = 0;
        let sims = &s.sets.awake_set.sims;
        // Apply logical limits before packing. They are independent of the
        // selected backend, the number of workers and the allocation-local roots.
        if sims.len() < 512
            || s.links.is_empty()
            || !s.contacts.pairs.is_empty()
            || topology
                .awake
                .iter()
                .any(|(_, slot)| slot.body_type() != BodyType::Dynamic)
        {
            return;
        }
        self.order.clear();
        self.order.extend(0..sims.len());
        self.order.sort_unstable_by_key(|&i| sims[i].id.raw());
        self.body_owner.clear();
        self.body_owner.resize(sims.len(), (usize::MAX, 0));
        let mut count = 0;
        let mut components = 0;
        for &i in &self.order {
            if self.body_owner[i].0 != usize::MAX {
                continue;
            }
            let Some(root) = islands.island_of(sims[i].id.index) else {
                return;
            };
            let n = islands.body_count(root) as usize;
            if n == 0 || n > 64 {
                return;
            }
            components += 1;
            if count == 0 || self.groups[count - 1].global.len() + n > 128 {
                if count == self.groups.len() {
                    self.groups.push(Default::default());
                }
                let group = &mut self.groups[count];
                group.global.clear();
                group.runs.clear();
                group.spherical.active = 0;
                group.spherical.len = 0;
                group.joints.active = 0;
                group.joints.len = 0;
                count += 1;
            }
            let group = &mut self.groups[count - 1];
            let before = group.global.len();
            islands.visit_bodies(root, |k| {
                let Some(slot) = s.slots.get(k as usize) else {
                    return;
                };
                if slot.set_index == SET_AWAKE {
                    let index = slot.local_index as usize;
                    self.body_owner[index] = (count - 1, group.global.len());
                    group.global.push(index);
                }
            });
            if group.global.len() != before + n {
                return;
            }
        }
        if components < 32 {
            return;
        }
        self.joint_owner.clear();
        self.joint_owner.resize_with(s.links.len(), || GroupLink {
            group: usize::MAX,
            slot: LinkWriteback {
                batch: 0,
                lane: 0,
                spherical: false,
            },
            effects: false,
        });
        for (stage, (color, bucket)) in graph.ordered_color_stages().enumerate() {
            if matches!(
                color,
                ColorStage::DynamicOverflow | ColorStage::StaticOverflow
            ) && !bucket.joints.is_empty()
            {
                return;
            }
            for (kind, id) in Kind::partition(&bucket.joints, topology, false) {
                let key = &topology.joints[id];
                let [a, b] = key.slots;
                let (ids, n) = owners(a, b);
                let g = self.body_owner[ids[0] as usize].0;
                if n == 0 || g >= count || (n == 2 && g != self.body_owner[ids[1] as usize].0) {
                    return;
                }
                let group = &mut self.groups[g];
                if self
                    .rows_per_group
                    .is_some_and(|limit| group.spherical.active + group.joints.active >= limit)
                {
                    return;
                }
                let dummy = STATIC_DUMMY_ENCODED;
                let encode = |slot: BodySlot| {
                    if slot.set_index == SET_AWAKE {
                        encode_dynamic_state(self.body_owner[slot.local_index as usize].1 as u32)
                    } else {
                        dummy
                    }
                };
                let fresh = group
                    .runs
                    .last()
                    .is_none_or(|r| r.stage != stage || r.kind != kind);
                let new = fresh || group.runs.last().is_some_and(|r| r.count.is_multiple_of(W));
                let end = if kind == Kind::Spherical {
                    group
                        .spherical
                        .push_local(id, new, encode(a), encode(b), dummy)
                } else {
                    group
                        .joints
                        .push_local(id, new, encode(a), encode(b), dummy)
                };
                let spherical = kind == Kind::Spherical;
                let lane = if spherical {
                    group.spherical.items[end - 1].len
                } else {
                    group.joints.items[end - 1].len
                } - 1;
                self.joint_owner[id] = GroupLink {
                    group: g,
                    slot: LinkWriteback {
                        batch: end - 1,
                        lane,
                        spherical,
                    },
                    effects: false,
                };
                if fresh {
                    group.runs.push(Run {
                        kind,
                        stage,
                        first: end - 1,
                        end,
                        count: 0,
                        offset: 0,
                        all_static_a: false,
                        all_isotropic: false,
                    });
                }
                if let Some(r) = group.runs.last_mut() {
                    r.count += 1;
                    r.end = end;
                }
            }
        }
        self.count = count;
    }
}
impl<const W: usize> IslandGroup<W> {
    pub(super) fn solve<P: WorldPos3>(
        &mut self,
        s: &State<P>,
        broad: &Broad,
        prep: &Preparation<P>,
        budget: &[Budget],

        level: SimdLevel,
    ) -> Res {
        let awake = &s.sets.awake_set;
        self.states.clear();
        self.budgets.clear();
        for &i in &self.global {
            self.states.push(awake.states[i]);
            self.budgets.push(budget[i]);
        }
        if s.config.enable_sleeping {
            self.free.resize(self.global.len(), Vec3::ZERO);
        }
        let s = &s;
        let paths = s.paths.as_ref();
        macro_rules! prepare {
            ($storage:ident) => {
                for batch in &mut self.$storage.items[..self.$storage.len] {
                    batch.prepare::<P, false>(
                        s,
                        broad,
                        budget,
                        prep,
                        hooks::MaterialCombiners::default(),
                        false,
                    )?;
                }
            };
        }
        prepare!(spherical);
        prepare!(joints);
        let sims = &awake.sims;
        let cfg = s.config;
        let g = self;
        let steps = g.budgets.iter().map(|r| r.steps).max().unwrap_or(0);
        let iters = g.budgets.iter().map(|r| r.iters).max().unwrap_or(1);
        for step in 0..steps {
            for (i, (v, r)) in g.states.iter_mut().zip(&mut g.budgets).enumerate() {
                if step < r.steps {
                    r.integrate_velocity(&sims[g.global[i]], v);
                    if cfg.enable_sleeping && step + 1 == r.steps {
                        g.free[i] = v.lin_vel;
                    }
                }
            }
            let mut run = |states: &mut [BodyState3d], pass, iter| {
                for r in &g.runs {
                    macro_rules! solve {
                        ($storage:ident) => {
                            dispatch_simd(
                                level,
                                LocalPass {
                                    states,
                                    batches: &mut g.$storage.items[r.first..r.end],
                                    pass,
                                    step,
                                    iter,
                                    cfg,
                                    paths,
                                },
                            )
                        };
                    }
                    if r.kind == Kind::Spherical {
                        solve!(spherical);
                    } else {
                        solve!(joints);
                    }
                }
            };
            if cfg.enable_warm_starting {
                run(&mut g.states, Pass::Warm, 0);
            }
            if step == 0 {
                sanitize(&mut g.states);
                if cfg.enable_determinism_log {
                    g.warm.clone_from(&g.states);
                }
            }
            for i in 0..iters {
                run(&mut g.states, Pass::Push, i);
            }
            for (v, r) in g.states.iter_mut().zip(&g.budgets) {
                if step < r.steps {
                    r.integrate_position(v);
                }
            }
            for i in 0..iters {
                run(&mut g.states, Pass::Relax, i);
            }
        }
        Ok(())
    }
}

// Keep the gather and the arithmetic in the same target-feature boundary.
// An out-of-line closure around batch.run would spill every AVX register.
pub(super) struct LocalPass<'a, const W: usize, D> {
    pub(super) states: &'a mut [BodyState3d],
    pub(super) batches: &'a mut [Batch<W, D>],
    pub(super) pass: Pass,
    pub(super) step: u32,
    pub(super) iter: u32,
    pub(super) cfg: SolverConfig,
    pub(super) paths: &'a crate::path::PathRegistry,
}
impl<const W: usize, D: Rows<W>> SimdDispatch for LocalPass<'_, W, D> {
    type Output = ();
    #[inline(always)]
    fn call<S: Simd>(self, s: S) {
        if S::LANES != W {
            return;
        }
        let states = ::core::cell::Cell::from_mut(self.states).as_slice_of_cells();
        for batch in self.batches {
            let mut a = LocalIo {
                states,
                indices: batch.states.0,
            };
            let mut b = LocalIo {
                states,
                indices: batch.states.1,
            };
            batch.run(
                s, &mut a, &mut b, self.pass, self.step, self.iter, self.cfg, self.paths,
            );
        }
    }
}
#[derive(Clone, Copy)]
pub(super) struct LinkWriteback {
    pub(super) batch: usize,
    pub(super) lane: usize,
    pub(super) spherical: bool,
}

pub(super) struct GroupLink {
    pub(super) group: usize,
    pub(super) slot: LinkWriteback,
    pub(super) effects: bool,
}
impl LinkWriteback {
    // Return whether ordered quarantine or breakage collection is needed.
    pub(super) fn write<const W: usize>(
        &self,
        link: &mut Link,
        spherical_batches: &[Batch<W, Anchors<W>>],
        joint_batches: &[Batch<W, Joints<W>>],
    ) -> bool {
        let i = self.lane;
        let (invalid, cache, peak) = if self.spherical {
            let b = &spherical_batches[self.batch];
            (
                b.invalid[i],
                Cache {
                    linear: b.data.linear.get(i),
                    last_h: b.h.0[i],
                    ..Default::default()
                },
                b.data.peak_lane(i),
            )
        } else {
            let b = &joint_batches[self.batch];
            let joints = &b.data;
            let j = &joints.joint[i];
            (
                b.invalid[i],
                Cache {
                    linear: if joints.kind == Kind::Joint {
                        j.linear
                    } else {
                        joints.anchors.linear.get(i)
                    },
                    angular: j.angular,
                    rows: j.rows,
                    phase: j.phase,
                    last_h: b.h.0[i],
                },
                joints.anchors.peak_lane(i),
            )
        };
        let ok = !invalid
            && peak.is_finite()
            && cache.phase.is_finite()
            && cache.linear.is_finite()
            && cache.angular.is_finite()
            && cache.rows.iter().all(|v| v.is_finite());

        link.cache = if ok { cache } else { Cache::default() };
        !ok || peak.enabled
    }
}

impl<const W: usize, D: Default> Storage<W, D> {
    fn reserve_batches(&mut self, slots: usize, prepare: impl Fn(&mut D)) -> Res {
        reserve(&mut self.items, slots)?;
        while self.items.len() < slots {
            self.items.push(Batch::default());
        }
        for batch in &mut self.items[..slots] {
            batch.a.ensure_extra();
            batch.b.ensure_extra();
            prepare(&mut batch.data);
        }
        Ok(())
    }
}

impl<const W: usize> Anchors<W> {
    fn reserve_columns(&mut self) {
        self.soft_cols.get_or_insert_with(Box::default);
        self.peaks.get_or_insert_with(Box::default);
    }
}

impl<const W: usize> Patches<W> {
    fn reserve_columns(&mut self) {
        self.first.cold.get_or_insert_with(Box::default);
        for patch in &mut self.extra {
            patch.cold.get_or_insert_with(Box::default);
        }
    }
}

impl<const W: usize> Pack<W> {
    pub(super) fn reserve(&mut self, pairs: usize) -> Res {
        reserve(&mut self.reverse, pairs)?;
        reserve(&mut self.reverse_links, pairs)?;
        // Overflow colors preserve insertion order and can require one batch
        // per constraint, even on a wide backend. Kinds may alternate too.
        reserve(&mut self.runs, pairs.saturating_mul(2))?;
        reserve(&mut self.run_bad, pairs.saturating_mul(2))?;
        self.contacts
            .reserve_batches(pairs, Patches::reserve_columns)?;
        self.spherical
            .reserve_batches(pairs, Anchors::reserve_columns)?;
        self.joints
            .reserve_batches(pairs, |j| j.anchors.reserve_columns())?;
        self.verified
            .rebuild(|indices| reserve(indices, pairs.saturating_mul(3)))?;
        reserve(&mut self.statics.order, pairs)?;
        reserve(&mut self.islands.joint_owner, pairs)
    }

    fn reserve_groups(&mut self, bodies: usize, pairs: usize) -> Res {
        if pairs == 0 || bodies == 0 {
            return Ok(());
        }
        // Budget by logical rows so a skewed group takes the same path for
        // every SIMD width. Allow one extra row per owner above the mean.
        let count = bodies.div_ceil(STATIC_GROUP_SIZE);
        let rows = (pairs.div_ceil(count) + STATIC_GROUP_SIZE).min(pairs);
        self.statics.rows_per_group = Some(rows);
        reserve(&mut self.statics.groups, count)?;
        while self.statics.groups.len() < count {
            self.statics.groups.push(Default::default());
        }
        for group in &mut self.statics.groups[..count] {
            reserve(&mut group.states, STATIC_GROUP_SIZE)?;
            reserve(&mut group.budgets, STATIC_GROUP_SIZE)?;
            reserve(&mut group.free, STATIC_GROUP_SIZE)?;
            reserve(&mut group.samples, STATIC_GROUP_SIZE * 16)?;
            // Two orientations per color can leave partially filled batches.
            let slots = (rows.div_ceil(W) + 2 * 33).min(rows);
            group
                .batches
                .reserve_batches(slots, Patches::reserve_columns)?;
        }
        if bodies < 512 {
            return Ok(());
        }
        reserve(&mut self.islands.order, bodies)?;
        reserve(&mut self.islands.body_owner, bodies)?;
        // Each completed group has at least 65 bodies since components have at most 64.
        let count = bodies.div_ceil(65);
        let rows = (pairs.div_ceil(bodies.div_ceil(128)) + 128).min(pairs);
        self.islands.rows_per_group = Some(rows);
        reserve(&mut self.islands.groups, count)?;
        while self.islands.groups.len() < count {
            self.islands.groups.push(Default::default());
        }
        for group in &mut self.islands.groups[..count] {
            reserve(&mut group.global, 128)?;
            reserve(&mut group.states, 128)?;
            reserve(&mut group.budgets, 128)?;
            reserve(&mut group.free, 128)?;
            reserve(&mut group.warm, 128)?;
            reserve(&mut group.runs, 33 * 6)?;
            let slots = rows.div_ceil(W);
            group
                .spherical
                .reserve_batches((slots + 33).min(rows), Anchors::reserve_columns)?;
            group
                .joints
                .reserve_batches((slots + 33 * 5).min(rows), |j| j.anchors.reserve_columns())?;
        }
        Ok(())
    }
}

impl<P> Scratch<P> {
    pub(in crate::world) fn reserve_groups(
        &mut self,
        bodies: usize,
        pairs: usize,
        mode: SimdMode,
    ) -> Res {
        #[cfg(target_arch = "x86_64")]
        if SimdLevel::resolve(mode) == SimdLevel::Avx2 {
            return self.w8.reserve_groups(bodies, pairs);
        }
        let _ = mode;
        self.w4.reserve_groups(bodies, pairs)
    }
}

impl<const W: usize> Batch<W, Patches<W>> {
    fn store_lane<P: WorldPos3>(
        &self,
        i: usize,
        s: &mut State<P>,
        events: &mut StepEvents,
        written: &[Writeback],
    ) -> Res {
        let k = self.ids[i];
        store_contact(&self.data, k, i, self.h.0[i], s, events, written)
    }
}

fn store_contact<P: WorldPos3, const W: usize>(
    data: &Patches<W>,
    k: usize,
    i: usize,
    lane_h: f32,
    s: &mut State<P>,
    events: &mut StepEvents,
    written: &[Writeback],
) -> Res {
    let mut peak = 0.;
    let mut speed = 0.;
    let mut valid = true;
    if let Some(ok) = written.get(k).and_then(|slot| slot.valid) {
        valid = ok;
        peak = max_f32(peak, data.first.peak.0[i]);
        if data.first.any_measure
            && let Some(cold) = data.first.cold.as_deref()
        {
            speed = max_f32(speed, cold.approach.0[i]);
        }
    } else {
        for (w, c) in s
            .contacts
            .warm_mut(k)
            .iter_mut()
            .zip(::core::iter::once(&data.first).chain(&data.extra[..data.extra_len]))
        {
            valid &= c.write_warm(i, lane_h, w);
            peak = max_f32(peak, c.peak.0[i]);
            if c.any_measure
                && let Some(cold) = c.cold.as_deref()
            {
                speed = max_f32(speed, cold.approach.0[i]);
            }
        }
    }
    if !valid || !peak.is_finite() || !speed.is_finite() {
        for w in s.contacts.warm_mut(k) {
            w.lambda = [0.; 4];
            w.reported = [0.; 4];
            w.slide = Vec3::ZERO;
            w.roll = Vec3::ZERO;
            w.spin = 0.;
        }
        quarantine_pair(s, s.contacts.pairs[k].bodies)?;
        return Ok(());
    }
    if peak > 0.0
        && meets_hit_event_threshold(s.config, speed)
        && (s
            .shape(s.contacts.pairs[k].shapes[0])?
            .data()
            .enable_hit_events
            || s.shape(s.contacts.pairs[k].shapes[1])?
                .data()
                .enable_hit_events)
    {
        if !s.contacts.pairs[k].touching {
            s.contacts.pairs[k].touching = true;
            s.contacts.pairs[k].event(events, ContactEventKind::Begin);
        }
        s.contacts.pairs[k].event(
            events,
            ContactEventKind::Hit {
                normal_impulse: peak,
                approach_speed: speed,
            },
        );
    }
    Ok(())
}

pub(super) struct Pack<const W: usize> {
    pub(super) statics: StaticContactPlan<W>,
    pub(super) islands: IslandGroupPlan<W>,
    pub(super) reverse: Vec<Writeback>,
    pub(super) reverse_links: Vec<LinkWriteback>,
    pub(super) run_bad: Vec<::core::sync::atomic::AtomicU8>,
    pub(super) planned: bool,
    pub(super) any_bounce: bool,
    pub(super) breakable_count: usize,
    pub(super) contacts: Storage<W, Patches<W>>,
    pub(super) spherical: Storage<W, Anchors<W>>,
    pub(super) joints: Storage<W, Joints<W>>,

    pub(super) verified: VerifiedColorTable<W>,
    pub(super) stages: [Stage; 33],
    pub(super) runs: Vec<Run>,
}
impl<const W: usize> Default for Pack<W> {
    fn default() -> Self {
        Self {
            islands: Default::default(),
            statics: Default::default(),
            planned: false,
            any_bounce: false,
            breakable_count: 0,
            reverse: Vec::new(),
            reverse_links: Vec::new(),
            run_bad: Vec::new(),
            contacts: Default::default(),
            spherical: Default::default(),
            joints: Default::default(),

            verified: VerifiedColorTable::default(),
            stages: [Stage::default(); 33],
            runs: Vec::new(),
        }
    }
}

impl<const W: usize> Pack<W> {
    #[allow(clippy::too_many_arguments)]
    pub(super) fn build<P: WorldPos3>(
        &mut self,
        s: &State<P>,
        graph: &ConstraintGraph,
        broad: &Broad,
        budget: &[Budget],
        scheduler: &dyn TaskScheduler,
        prep: &Preparation<P>,
        combiners: hooks::MaterialCombiners,
    ) -> Res {
        let rebuild = !self.planned;
        if rebuild {
            let mut total_indices = 0usize;
            self.runs.clear();
            self.contacts.len = 0;
            self.contacts.active = 0;
            self.spherical.len = 0;
            self.spherical.active = 0;
            self.joints.len = 0;
            self.joints.active = 0;
            for (idx, (stage, bucket)) in graph.ordered_color_stages().enumerate() {
                let overflow = matches!(
                    stage,
                    ColorStage::DynamicOverflow | ColorStage::StaticOverflow
                );
                let start = total_indices;
                let mut fresh = true;
                let joint_rows = Kind::partition(&bucket.joints, &prep.topology, overflow);
                for (kind, k) in bucket
                    .contacts
                    .iter()
                    .chain(bucket.mesh_contacts.iter().map(|p| &p.0))
                    .map(|&i| (Kind::Contact, i as usize))
                    .chain(joint_rows)
                {
                    let next = fresh || self.runs.last().is_none_or(|r| r.kind != kind);
                    let new = next
                        || overflow
                        || self.runs.last().is_some_and(|r| r.count.is_multiple_of(W));
                    let end = match kind {
                        Kind::Contact => self.contacts.push(k, new),
                        Kind::Spherical => self.spherical.push(k, new),
                        _ => self.joints.push(k, new),
                    };
                    if next {
                        self.runs.push(Run {
                            kind,
                            first: end - 1,
                            end,
                            count: 0,
                            stage: idx,
                            offset: total_indices - start,
                            all_static_a: false,
                            all_isotropic: false,
                        });
                    }
                    let run_idx = self.runs.len() - 1;
                    if new {
                        match kind {
                            Kind::Contact => self.contacts.items[end - 1].run_idx = run_idx,
                            Kind::Spherical => self.spherical.items[end - 1].run_idx = run_idx,
                            _ => self.joints.items[end - 1].run_idx = run_idx,
                        }
                    }
                    let run = self.runs.last_mut().ok_or(BAD)?;
                    run.count += 1;
                    run.end = end;
                    fresh = false;
                    if new {
                        total_indices += 1;
                    }
                }
                self.stages[idx] = Stage {
                    start,
                    end: total_indices,
                    overflow,
                };
            }
            self.reverse.clear();
            self.reverse.resize(
                s.contacts.pairs.len(),
                Writeback {
                    batch: usize::MAX,
                    lane: 0,
                    valid: None,
                },
            );
            for (batch, b) in self.contacts.items[..self.contacts.len].iter().enumerate() {
                for (lane, &k) in b.ids[..b.len].iter().enumerate() {
                    debug_assert_eq!(self.reverse[k].batch, usize::MAX);
                    self.reverse[k] = Writeback {
                        batch,
                        lane,
                        valid: None,
                    };
                }
            }
            self.reverse_links.clear();
            self.reverse_links.resize(
                s.links.len(),
                LinkWriteback {
                    batch: usize::MAX,
                    lane: 0,
                    spherical: false,
                },
            );
            for (batch, b) in self.spherical.items[..self.spherical.len]
                .iter()
                .enumerate()
            {
                for (lane, &k) in b.ids[..b.len].iter().enumerate() {
                    debug_assert_eq!(self.reverse_links[k].batch, usize::MAX);
                    self.reverse_links[k] = LinkWriteback {
                        batch,
                        lane,
                        spherical: true,
                    };
                }
            }
            for (batch, b) in self.joints.items[..self.joints.len].iter().enumerate() {
                for (lane, &k) in b.ids[..b.len].iter().enumerate() {
                    debug_assert_eq!(self.reverse_links[k].batch, usize::MAX);
                    self.reverse_links[k] = LinkWriteback {
                        batch,
                        lane,
                        spherical: false,
                    };
                }
            }
            while self.run_bad.len() < self.runs.len() {
                self.run_bad.push(::core::sync::atomic::AtomicU8::new(0));
            }
            self.run_bad.truncate(self.runs.len());
            self.verified.rebuild(|indices| {
                indices.clear();
                indices.resize(total_indices, ([0; W], [0; W]));
                Ok(())
            })?;
        }
        for flag in &mut self.run_bad {
            *flag.get_mut() = 0;
        }
        let any_bounce = ::core::sync::atomic::AtomicBool::new(false);
        let breakable_total = ::core::sync::atomic::AtomicUsize::new(0);
        let run_bad = &self.run_bad;
        macro_rules! fill {
            ($storage:ident, $track_runs:expr, $track_bounce:expr, $track_break:expr) => {{
                let batches = &mut self.$storage.items[..self.$storage.len];
                let prepare = if !broad.modified_contacts {
                    Batch::<W, _>::prepare::<P, false>
                } else {
                    Batch::<W, _>::prepare::<P, true>
                };
                let chunk = if self.$storage.active <= 64
                    || self.$storage.active < s.config.min_parallel_color_constraints
                {
                    batches.len().max(1)
                } else {
                    64 / W
                };
                let any_err = ::core::sync::atomic::AtomicBool::new(false);
                for_each_dense_chunk(
                    batches,
                    chunk,
                    TaskKind::SolverGang,
                    scheduler,
                    |_, batches| {
                        let mut local_err = false;
                        let mut local_bounce = false;
                        let mut local_break = 0usize;
                        let mut cur_run = usize::MAX;
                        let mut cur_bad = 0u8;
                        for batch in batches {
                            batch.error =
                                prepare(batch, s, broad, budget, prep, combiners, rebuild).err();
                            local_err |= batch.error.is_some();
                            if $track_bounce {
                                local_bounce |= batch.bounce;
                            }
                            if $track_runs {
                                let bad = (!batch.static_a as u8) | ((!batch.isotropic as u8) << 1);
                                if batch.run_idx == cur_run {
                                    cur_bad |= bad;
                                } else {
                                    if cur_bad != 0 {
                                        run_bad[cur_run].fetch_or(
                                            cur_bad,
                                            ::core::sync::atomic::Ordering::Relaxed,
                                        );
                                    }
                                    cur_run = batch.run_idx;
                                    cur_bad = bad;
                                }
                            }
                            if $track_break {
                                local_break += batch.breakable_lanes();
                            }
                        }
                        if $track_runs && cur_bad != 0 {
                            run_bad[cur_run]
                                .fetch_or(cur_bad, ::core::sync::atomic::Ordering::Relaxed);
                        }
                        if $track_bounce && local_bounce {
                            any_bounce.store(true, ::core::sync::atomic::Ordering::Relaxed);
                        }
                        if $track_break && local_break != 0 {
                            breakable_total
                                .fetch_add(local_break, ::core::sync::atomic::Ordering::Relaxed);
                        }
                        if local_err {
                            any_err.store(true, ::core::sync::atomic::Ordering::Relaxed);
                        }
                    },
                )?;
                if any_err.load(::core::sync::atomic::Ordering::Relaxed)
                    && let Some(err) = batches.iter().find_map(|b| b.error)
                {
                    return Err(err);
                }
            }};
        }
        fill!(contacts, true, true, false);
        fill!(spherical, true, false, true);
        fill!(joints, false, false, true);
        self.any_bounce = any_bounce.load(::core::sync::atomic::Ordering::Relaxed);
        self.breakable_count = breakable_total.load(::core::sync::atomic::Ordering::Relaxed);
        for (ri, r) in self.runs.iter_mut().enumerate() {
            if r.kind == Kind::Contact || r.kind == Kind::Spherical {
                let bad = *self.run_bad[ri].get_mut();
                let non_empty = r.end > r.first;
                r.all_static_a = non_empty && (bad & 1) == 0;
                r.all_isotropic = non_empty && (bad & 2) == 0;
            }
        }
        if rebuild {
            let contacts = &self.contacts.items[..self.contacts.len];
            let spherical = &self.spherical.items[..self.spherical.len];
            let joints = &self.joints.items[..self.joints.len];
            let stages = &self.stages;
            let runs = &self.runs;
            self.verified.rebuild(|indices| {
                for r in runs {
                    let start = stages[r.stage].start + r.offset;
                    match r.kind.storage() {
                        Kind::Contact => {
                            for (dst, batch) in
                                indices[start..].iter_mut().zip(&contacts[r.first..r.end])
                            {
                                *dst = batch.states;
                            }
                        }
                        Kind::Spherical => {
                            for (dst, batch) in
                                indices[start..].iter_mut().zip(&spherical[r.first..r.end])
                            {
                                *dst = batch.states;
                            }
                        }
                        _ => {
                            for (dst, batch) in
                                indices[start..].iter_mut().zip(&joints[r.first..r.end])
                            {
                                *dst = batch.states;
                            }
                        }
                    }
                }
                Ok(())
            })?;
        }
        self.planned = true;
        Ok(())
    }
    pub(super) fn store<P: WorldPos3>(
        &mut self,
        s: &mut State<P>,
        events: &mut StepEvents,
        scheduler: &dyn TaskScheduler,
    ) -> Res {
        // Each active inline pair has one lane. Ordered side effects still
        // follow color/batch/lane order, including mixed inline/slab batches.
        let parallel = scheduler.worker_count() > 1
            && self.contacts.active >= s.config.min_parallel_color_constraints.max(65);
        let mut need_serial_contacts = !parallel;
        if parallel {
            let batches = &self.contacts.items[..self.contacts.len];
            let cfg = s.config;
            let need_serial = ::core::sync::atomic::AtomicBool::new(false);
            for_each_dense_pair(
                &mut s.contacts.pairs,
                &mut self.reverse,
                64,
                TaskKind::SolverGang,
                scheduler,
                |_, pairs, map| {
                    let mut local_serial = false;
                    for (p, slot) in pairs.iter_mut().zip(map) {
                        if slot.batch != usize::MAX {
                            if let Some(w) = p.inline_warm_mut() {
                                let batch = &batches[slot.batch];
                                let first = &batch.data.first;
                                let ok = first.write_warm(slot.lane, batch.h.0[slot.lane], w);
                                slot.valid = Some(ok);
                                let peak = first.peak.0[slot.lane];
                                let speed = if first.any_measure {
                                    first
                                        .cold
                                        .as_deref()
                                        .map_or(0., |c| c.approach.0[slot.lane])
                                } else {
                                    0.
                                };
                                if !ok
                                    || !peak.is_finite()
                                    || !speed.is_finite()
                                    || (peak > 0.0 && meets_hit_event_threshold(cfg, speed))
                                {
                                    local_serial = true;
                                }
                            } else {
                                slot.valid = None;
                                local_serial = true;
                            }
                        }
                    }
                    if local_serial {
                        need_serial.store(true, ::core::sync::atomic::Ordering::Relaxed);
                    }
                },
            )?;
            need_serial_contacts = need_serial.load(::core::sync::atomic::Ordering::Relaxed);
        }
        if need_serial_contacts {
            self.contacts
                .store(s, events, if parallel { &self.reverse } else { &[] })?;
        }
        let parallel_links = scheduler.worker_count() > 1
            && (self.spherical.active + self.joints.active)
                >= s.config.min_parallel_color_constraints.max(65)
            && self.reverse_links.len() == s.links.len();
        if parallel_links {
            let spherical_batches = &self.spherical.items[..self.spherical.len];
            let joint_batches = &self.joints.items[..self.joints.len];
            let need_serial = ::core::sync::atomic::AtomicBool::new(false);
            for_each_dense_pair(
                &mut s.links,
                &mut self.reverse_links,
                128,
                TaskKind::SolverGang,
                scheduler,
                |_, links, map| {
                    let mut local_serial = false;
                    for (link, slot) in links.iter_mut().zip(map) {
                        if slot.batch == usize::MAX {
                            continue;
                        }
                        local_serial |= slot.write(link, spherical_batches, joint_batches);
                    }
                    if local_serial {
                        need_serial.store(true, ::core::sync::atomic::Ordering::Relaxed);
                    }
                },
            )?;
            if need_serial.load(::core::sync::atomic::Ordering::Relaxed) {
                self.spherical.store_link_effects(s, events)?;
                self.joints.store_link_effects(s, events)?;
            }
            return Ok(());
        }
        self.spherical.store(s, events, &[])?;
        self.joints.store(s, events, &[])
    }
}
impl<const W: usize, D: Rows<W>> Batch<W, D> {
    pub(super) fn breakable_lanes(&mut self) -> usize {
        match self.data.view() {
            View::Spherical(j) => j.peaks.as_deref().map_or(0, |p| {
                if p.any {
                    p.lanes[..self.len].iter().filter(|x| x.enabled).count()
                } else {
                    0
                }
            }),
            View::Joint(j) => j.anchors.peaks.as_deref().map_or(0, |p| {
                if p.any {
                    p.lanes[..self.len].iter().filter(|x| x.enabled).count()
                } else {
                    0
                }
            }),
            View::Contact(_) => 0,
        }
    }
}
impl<const W: usize, D: Rows<W>> Storage<W, D> {
    pub(super) fn store<P: WorldPos3>(
        &mut self,
        s: &mut State<P>,
        events: &mut StepEvents,
        written: &[Writeback],
    ) -> Res {
        for b in &mut self.items[..self.len] {
            for i in 0..b.len {
                let k = b.ids[i];
                if let View::Contact(data) = b.data.view() {
                    store_contact(data, k, i, b.h.0[i], s, events, written)?;
                } else {
                    let lane_h = b.h.0[i];
                    let (cache, peak) = match b.data.view() {
                        View::Spherical(j) => (
                            Cache {
                                linear: j.linear.get(i),
                                last_h: lane_h,
                                ..Default::default()
                            },
                            j.peak_lane(i),
                        ),
                        View::Joint(joints) => {
                            let j = joints.joint[i];
                            (
                                Cache {
                                    linear: if joints.kind == Kind::Joint {
                                        j.linear
                                    } else {
                                        joints.anchors.linear.get(i)
                                    },
                                    angular: j.angular,
                                    rows: j.rows,
                                    phase: j.phase,
                                    last_h: lane_h,
                                },
                                joints.anchors.peak_lane(i),
                            )
                        }
                        _ => return Err(BAD),
                    };
                    let d = s.links[k].desc;
                    if b.invalid[i]
                        || !peak.is_finite()
                        || !cache.phase.is_finite()
                        || !cache.linear.is_finite()
                        || !cache.angular.is_finite()
                        || !cache.rows.iter().all(|v| v.is_finite())
                    {
                        s.links[k].cache = Default::default();
                        quarantine_pair(s, [d.body_a, d.body_b])?;
                    } else {
                        s.links[k].cache = cache;
                        peak.collect(&s.links[k], events);
                    }
                }
            }
        }
        Ok(())
    }
    pub(super) fn store_link_effects<P: WorldPos3>(
        &mut self,
        s: &mut State<P>,
        events: &mut StepEvents,
    ) -> Res {
        for b in &mut self.items[..self.len] {
            let has_break = match b.data.view() {
                View::Spherical(j) => j.has_breakable(),
                View::Joint(j) => j.anchors.has_breakable(),
                View::Contact(_) => false,
            };
            for i in 0..b.len {
                let k = b.ids[i];
                let (cache, peak) = match b.data.view() {
                    View::Spherical(j) => (
                        Cache {
                            linear: j.linear.get(i),
                            last_h: b.h.0[i],
                            ..Default::default()
                        },
                        j.peak_lane(i),
                    ),
                    View::Joint(joints) => {
                        let j = joints.joint[i];
                        (
                            Cache {
                                linear: if joints.kind == Kind::Joint {
                                    j.linear
                                } else {
                                    joints.anchors.linear.get(i)
                                },
                                angular: j.angular,
                                rows: j.rows,
                                phase: j.phase,
                                last_h: b.h.0[i],
                            },
                            joints.anchors.peak_lane(i),
                        )
                    }
                    _ => return Err(BAD),
                };
                let ok = !b.invalid[i]
                    && peak.is_finite()
                    && cache.phase.is_finite()
                    && cache.linear.is_finite()
                    && cache.angular.is_finite()
                    && cache.rows.iter().all(|v| v.is_finite());
                if !ok {
                    let d = s.links[k].desc;
                    quarantine_pair(s, [d.body_a, d.body_b])?;
                } else if has_break && peak.enabled {
                    peak.collect(&s.links[k], events);
                }
            }
        }
        Ok(())
    }
}

#[cfg(test)]
#[test]
fn reserved_batches_include_cold_columns_and_local_plans() {
    fn check<const W: usize>() {
        let mut pack = Pack::<W>::default();
        let pairs = 513 * W;
        pack.reserve(pairs).unwrap();
        pack.reserve_groups(512, pairs).unwrap();
        for contacts in [&pack.contacts, &pack.statics.groups[0].batches] {
            assert!(!contacts.items.is_empty());
            assert!(contacts.items.iter().all(|b| b.a.extra.is_some()
                && b.b.extra.is_some()
                && b.data.first.cold.is_some()));
        }
        assert!(pack.contacts.items.len() > 512 && pack.joints.items.len() > 128);
        for spherical in [&pack.spherical, &pack.islands.groups[0].spherical] {
            assert!(!spherical.items.is_empty());
            assert!(spherical.items.iter().all(|b| b.a.extra.is_some()
                && b.b.extra.is_some()
                && b.data.soft_cols.is_some()
                && b.data.peaks.is_some()));
        }
        for joints in [&pack.joints, &pack.islands.groups[0].joints] {
            assert!(
                joints
                    .items
                    .iter()
                    .all(|b| b.data.anchors.soft_cols.is_some() && b.data.anchors.peaks.is_some())
            );
        }
        pack.verified
            .rebuild(|indices| {
                assert!(indices.capacity() >= pairs * 3);
                Ok(())
            })
            .unwrap();
    }
    check::<4>();
    check::<8>();
}
