use super::*;

// Separate the global prefix first, then split the remaining columns in
// group order. Rank stripe scratch by demand, never by the group identity.
fn solve_groups<const W: usize>(
    groups: &mut [IslandGroup<W>],
    mut extra: ExtraSlices<'_, W>,
    scratch: &mut [ExtraArena<W>; 16],
    cfg: SolverConfig,
    scheduler: &dyn TaskScheduler,
    solve: impl Fn(&mut IslandGroup<W>, ExtraSlices<'_, W>, &mut ExtraArena<W>) -> Res + Sync,
) -> Res {
    let n = groups.len().min(scratch.len());
    let mut rest = groups;
    let mut stripes: [_; 16] = from_fn(|i| {
        let len = rest.len().div_ceil(n.saturating_sub(i).max(1));
        let (stripe, tail) = ::core::mem::take(&mut rest).split_at_mut(len);
        rest = tail;
        let count = stripe.iter().map(|g| g.contacts.arena.count).sum();
        let demand = stripe
            .iter()
            .map(|g| g.fused_capacity(cfg))
            .max()
            .unwrap_or(0);
        (stripe, extra.take(count), demand)
    });
    let stripes = &mut stripes[..n];
    stripes.sort_unstable_by_key(|s| ::core::cmp::Reverse(s.2));
    for ((_, _, demand), buffer) in stripes.iter().zip(scratch.iter_mut()) {
        buffer.ensure(*demand)?;
    }
    baryx_core::disjoint::for_each_dense_pair(
        stripes,
        &mut scratch[..n],
        1,
        TaskKind::SolverGang,
        scheduler,
        |_, chunk, buffers| {
            for ((groups, extra, _), buffer) in chunk.iter_mut().zip(buffers) {
                for group in groups.iter_mut() {
                    let span = extra.take(group.contacts.arena.count);
                    group.error = solve(group, span, buffer).err();
                }
            }
        },
    )
}

pub(super) struct Context<'a, P> {
    #[cfg(feature = "articulation")]
    pub(super) policy: trees::Policy<'a>,
    #[cfg(feature = "articulation")]
    pub(super) layers: &'a SpatialLayers3d,
    pub(super) started: &'a mut bool,
    pub(super) tracks: &'a mut Tracks,
    pub(super) prepared: &'a mut Preparation,
    pub(super) profile: &'a mut StepProfile3d,
    pub(super) s: &'a mut State<P>,
    pub(super) graph: &'a ConstraintGraph,
    pub(super) proof: &'a mut DisjointVerifier,
    pub(super) budget: &'a mut [Budget],
    pub(super) read: &'a mut Vec<BodyState3d>,
    pub(super) broad: &'a Broad,
    pub(super) combiners: hooks::MaterialCombiners,
    pub(super) events: &'a mut StepEvents,
    pub(super) log: &'a mut DeterminismLog,
    pub(super) scheduler: &'a dyn TaskScheduler,
}
impl<P: WorldPos3> Context<'_, P> {
    pub(super) fn run<const W: usize>(self, level: SimdLevel, pack: &mut Pack<W>) -> Res
    where
        Width<W>: LaneDispatch<W>,
    {
        // Select once before entering substep and iteration loops. The rigid-only
        // specialization contains no custom constraint calls or runtime checks.
        #[cfg(feature = "articulation")]
        if self.s.trees.any_awake() {
            return self.run_stages::<W, true, true>(level, pack);
        }
        if !self.s.custom.has_prepared_rows() {
            self.run_stages::<W, false, false>(level, pack)
        } else {
            self.run_stages::<W, true, false>(level, pack)
        }
    }
    pub(super) fn run_stages<const W: usize, const CUSTOM: bool, const TREES: bool>(
        self,
        level: SimdLevel,
        pack: &mut Pack<W>,
    ) -> Res
    where
        Width<W>: LaneDispatch<W>,
    {
        let s = self.s;
        let cfg = s.config;
        #[cfg(feature = "articulation")]
        if TREES
            && s.sets.awake_set.sims.is_empty()
            && s.contacts.pairs.is_empty()
            && s.links.is_empty()
            && !s.custom.has_prepared_rows()
            && s.trees.can_run_fused_independent()
        {
            self.profile.island_groups = 0;
            self.profile.reused_solver_plan = pack.planned;
            self.profile.mark(4);
            *self.started = true;
            let epoch = s.next_tick()?;
            s.trees
                .run_fused_independent(self.scheduler, s.gravity, self.events)?;
            self.profile.mark(5);
            if cfg.enable_determinism_log {
                log_rigid_state(self.log, epoch, DeterminismStage::PostWarmStart, &[])?;
                log_state(
                    Some(&s.trees),
                    self.log,
                    epoch,
                    DeterminismStage::PostIntegration,
                    &[],
                )?;
            }
            self.profile.mark(6);
            return Ok(());
        }
        if !pack.islands.built {
            pack.islands.build(s, &self.prepared.topology, self.graph)?;
        }
        self.profile.island_groups = pack.islands.count;
        self.profile.reused_solver_plan = pack.planned;
        pack.build(
            s,
            self.graph,
            self.broad,
            self.budget,
            self.scheduler,
            self.prepared,
            self.combiners,
        )?;
        if pack.breakable_count > 0 {
            reserve(&mut self.events.broken_joints, pack.breakable_count)?;
        }
        let c_chunk = pack.contacts.mass_chunk(cfg.min_parallel_color_constraints);
        let s_chunk = pack
            .spherical
            .mass_chunk(cfg.min_parallel_color_constraints);
        let j_chunk = pack.joints.mass_chunk(cfg.min_parallel_color_constraints);
        let mut local_extra = pack.extra.slices();
        let global_extra = local_extra.take(pack.contacts.arena.count);
        let mut contact_list = WorkList::new(
            &mut pack.contact_work,
            pack.contacts.work_in(0..pack.contacts.len, global_extra),
        )?;
        let mut spherical_list = WorkList::new(
            &mut pack.spherical_work,
            pack.spherical.anchor_work(0..pack.spherical.len),
        )?;
        let mut joint_list = WorkList::new(
            &mut pack.joint_work,
            pack.joints.anchor_work(0..pack.joints.len),
        )?;
        let contacts = contact_list.entries.as_mut_slice();
        let spherical = spherical_list.entries.as_mut_slice();
        let joints = joint_list.entries.as_mut_slice();
        let awake = &mut s.sets.awake_set;
        let read = self.read;
        // The static dummy never changes. Kinematics are copied before each
        // read and dynamic sleep velocities are overwritten on the final step.
        read.resize(awake.states.len() + 1, Default::default());
        let plan = &mut pack.islands;
        let groups = &mut plan.groups[..plan.count];
        if !groups.is_empty() {
            self.profile.mark(4);
            solve_groups(
                groups,
                local_extra,
                &mut pack.fused_scratch,
                cfg,
                self.scheduler,
                |group, extra, scratch| {
                    group.solve(
                        s,
                        self.broad,
                        self.prepared,
                        self.budget,
                        self.tracks,
                        self.combiners,
                        level,
                        extra,
                        scratch,
                    )
                },
            )?;
            if let Some(err) = groups.iter().find_map(|g| g.error) {
                return Err(err);
            }
            // Local solvers only touched group-owned copies until now.
            *self.started = true;
            if cfg.enable_determinism_log {
                let states = &mut s.sets.awake_set.states;
                for g in groups.iter() {
                    for (&i, v) in g.global.iter().zip(&g.warm) {
                        states[i] = *v;
                    }
                }
            }
            if plan.global_count == 0 && !CUSTOM && !TREES {
                if cfg.enable_determinism_log {
                    log_rigid_state(
                        self.log,
                        s.next_tick()?,
                        DeterminismStage::PostWarmStart,
                        &s.sets.awake_set.states,
                    )?;
                }
                self.profile.mark(5);
                drop((contact_list, spherical_list, joint_list));
                pack.store(
                    s,
                    self.events,
                    self.scheduler,
                    read,
                    self.tracks,
                    self.budget,
                )?;
                if cfg.enable_determinism_log {
                    log_state(
                        #[cfg(feature = "articulation")]
                        Some(&s.trees),
                        self.log,
                        s.next_tick()?,
                        DeterminismStage::PostIntegration,
                        &s.sets.awake_set.states,
                    )?;
                }
                self.profile.mark(6);
                return Ok(());
            }
        }
        let awake = &mut s.sets.awake_set;
        let local = |i: usize| plan.count != 0 && plan.body_owner[i].0 < plan.count;
        if !pack.verified.is_valid_for(awake.states.len(), read.len()) {
            let stage_ranges = pack.stages.map(|t| (t.start, t.end, !t.overflow));
            pack.verified.verify_stages(
                awake.states.len(),
                read.len(),
                &stage_ranges,
                self.proof,
            )?;
        }
        *self.started = true;
        let all_indices = pack.verified.indices();
        let verified: [Option<VerifiedColorPairs<'_, W>>; 33] =
            from_fn(|stage| pack.verified.stage_proof(stage));
        let steps = self.budget.iter().map(|r| r.steps).max().unwrap_or(0);
        // Local groups already ran their own iteration loops.
        let iters = self
            .budget
            .iter()
            .enumerate()
            .filter(|(i, _)| !local(*i))
            .map(|(_, r)| r.iters)
            .max()
            .unwrap_or(1);
        #[cfg(feature = "articulation")]
        let (steps, iters) = if TREES {
            (
                steps.max(s.trees.steps),
                iters.max(1 + cfg.extra_solver_iterations),
            )
        } else {
            (steps, iters)
        };
        if plan.count == 0 {
            self.profile.mark(4);
        }
        let epoch = s.next_tick()?;
        let paths = s.paths.as_ref();
        let tick = s.tick;
        #[cfg(feature = "articulation")]
        let gravity = s.gravity;
        #[cfg(feature = "articulation")]
        let sleeping = s.sets.sleeping_directory().clone();
        let awake = &mut s.sets.awake_set;
        let sims = &awake.sims;
        #[cfg(feature = "articulation")]
        let rigid = trees::RigidBodies {
            storage: BodyStorageView {
                config: cfg,
                ids: &s.ids,
                slots: &s.slots,
                shapes: &s.shapes,
                sims,
                directory: &sleeping,
                cold: &s.cold,
                chunks: &s.chunks,
            },
            pending_moves: &s.pending_moves,
            materials: &s.materials,
        };
        let runs = &pack.runs;
        let stages = &pack.stages;
        let any_bounce = pack.any_bounce;
        let has_anisotropic = self.prepared.has_rotating;
        let has_tracks = !self.tracks.offsets.is_empty();
        let last_rot_epoch = ::core::sync::atomic::AtomicU32::new(0);
        let states = &mut awake.states;
        let budgets = &mut *self.budget;
        if budgets.len() != states.len() {
            return Err(PhysicsError::InvalidHandle);
        }
        let custom = &mut s.custom;
        let tracks = &mut *self.tracks;
        #[cfg(feature = "articulation")]
        let trees = &mut s.trees;
        #[cfg(feature = "articulation")]
        let passage = &mut s.passage;
        #[cfg(feature = "articulation")]
        let events = &mut *self.events;

        run_solver_gang(self.scheduler, |gang| {
            macro_rules! custom_pass {
                ($step:expr, $pass:expr, $iter:expr, $ground:expr) => {
                    gang.serial(|| {
                        custom.run(
                            #[cfg(feature = "articulation")]
                            trees,
                            states,
                            sims,
                            tick,
                            $step,
                            $iter,
                            match $pass {
                                Pass::Warm => custom::Stage::Warm,
                                Pass::Push => custom::Stage::Push,
                                Pass::Relax => custom::Stage::Relax,
                                Pass::Finish | Pass::Propagate => custom::Stage::Store,
                            },
                            cfg.enable_warm_starting,
                            $ground,
                        )
                    })?
                };
            }
            #[cfg(feature = "articulation")]
            macro_rules! tree_pass {
                ($cursor:expr, $stage:expr, $pass:expr, $iter:expr) => {
                    if TREES
                        && !($pass == Pass::Finish
                            && $iter == 0
                            && cfg.enable_restitution_propagation)
                    {
                        gang.serial(|| {
                            trees.run_until($cursor, $stage, states, cfg, $pass, $iter, events)
                        })?;
                    }
                };
            }
            macro_rules! dispatch_pass {
                ($pass:ident, $step:expr, $iter:expr) => {{
                    let run_custom = CUSTOM
                        && Pass::$pass != Pass::Propagate
                        && !(Pass::$pass == Pass::Finish && $iter != 0);
                    let mut dynamic_done = false;
                    #[cfg(feature = "articulation")]
                    let mut cursor = 0;
                    for r in runs {
                        if run_custom && !dynamic_done && r.stage > DYNAMIC_COLOR_COUNT {
                            #[cfg(feature = "articulation")]
                            tree_pass!(&mut cursor, DYNAMIC_COLOR_COUNT + 1, Pass::$pass, $iter);
                            custom_pass!($step, Pass::$pass, $iter, false);
                            dynamic_done = true;
                        }
                        #[cfg(feature = "articulation")]
                        tree_pass!(&mut cursor, r.stage, Pass::$pass, $iter);
                        if Pass::$pass == Pass::Warm && !cfg.enable_warm_starting {
                            continue;
                        }
                        if (Pass::$pass == Pass::Finish || Pass::$pass == Pass::Propagate)
                            && r.kind != Kind::Contact
                        {
                            continue;
                        }
                        let t = stages[r.stage];
                        let start = t.start + r.offset;
                        let len = r.end - r.first;
                        let proof = verified[r.stage]
                            .as_ref()
                            .map(|v| v.subview(r.offset..r.offset + len))
                            .transpose()?;
                        if let Some(proof) = proof {
                            let grain = r.grain;
                            match r.kind {
                                Kind::Contact => gang.for_each_color(
                                    states,
                                    read,
                                    &proof,
                                    contacts
                                        .get_mut(r.first..r.end)
                                        .ok_or(PhysicsError::InvalidHandle)?,
                                    r.count,
                                    cfg.min_parallel_color_constraints,
                                    grain,
                                    |view| {
                                        <Width<W> as LaneDispatch<W>>::contact_slice(
                                            level,
                                            view,
                                            Pass::$pass,
                                            $step,
                                            $iter,
                                            cfg,
                                            r.all_static_a,
                                            r.all_isotropic,
                                        )
                                    },
                                )?,
                                Kind::Spherical => gang.for_each_color(
                                    states,
                                    read,
                                    &proof,
                                    spherical
                                        .get_mut(r.first..r.end)
                                        .ok_or(PhysicsError::InvalidHandle)?,
                                    r.count,
                                    cfg.min_parallel_color_constraints,
                                    grain,
                                    |view| {
                                        <Width<W> as LaneDispatch<W>>::spherical_slice(
                                            level,
                                            view,
                                            Pass::$pass,
                                            $step,
                                            $iter,
                                            cfg,
                                            r.all_static_a,
                                            r.all_isotropic,
                                        )
                                    },
                                )?,
                                _ => gang.for_each_color(
                                    states,
                                    read,
                                    &proof,
                                    joints
                                        .get_mut(r.first..r.end)
                                        .ok_or(PhysicsError::InvalidHandle)?,
                                    r.count,
                                    cfg.min_parallel_color_constraints,
                                    grain,
                                    |view| {
                                        <Width<W> as LaneDispatch<W>>::joints_slice(
                                            level,
                                            view,
                                            Pass::$pass,
                                            $step,
                                            $iter,
                                            cfg,
                                            paths,
                                        )
                                    },
                                )?,
                            }
                        } else {
                            let indices = &all_indices[start..start + len];
                            gang.serial(|| {
                                let args = OverflowArgs {
                                    level,
                                    states,
                                    read,
                                    indices,
                                    pass: Pass::$pass,
                                    step: $step,
                                    iter: $iter,
                                    cfg,
                                    paths,
                                };
                                match r.kind {
                                    Kind::Contact => {
                                        <Width<W> as LaneDispatch<W>>::overflow_contacts(
                                            args,
                                            &mut contacts[r.first..r.end],
                                        )
                                    }
                                    Kind::Spherical => {
                                        <Width<W> as LaneDispatch<W>>::overflow_spherical(
                                            args,
                                            &mut spherical[r.first..r.end],
                                        )
                                    }
                                    _ => <Width<W> as LaneDispatch<W>>::overflow_joints(
                                        args,
                                        &mut joints[r.first..r.end],
                                    ),
                                }
                            })?;
                        }
                    }
                    if run_custom && !dynamic_done {
                        #[cfg(feature = "articulation")]
                        tree_pass!(&mut cursor, DYNAMIC_COLOR_COUNT + 1, Pass::$pass, $iter);
                        custom_pass!($step, Pass::$pass, $iter, false);
                    }
                    #[cfg(feature = "articulation")]
                    tree_pass!(&mut cursor, usize::MAX, Pass::$pass, $iter);
                    if run_custom {
                        custom_pass!($step, Pass::$pass, $iter, true);
                    }
                }};
            }

            for step in 0..steps {
                #[cfg(feature = "articulation")]
                let mut tree_bounce = false;
                #[cfg(feature = "articulation")]
                if TREES {
                    if step != 0 {
                        gang.serial(|| {
                            trees.refresh_link_passage(&rigid, states, passage)?;
                            trees.tree_rows_with_bvh(
                                &rigid,
                                states,
                                passage,
                                self.layers,
                                self.policy,
                                step as f32 / steps as f32,
                            )
                        })?;
                    }
                    // Contact and native loop owners must both remain global.
                    // A local group already owns its entire tick. Verify
                    // the envelope invariant before any global scatter.
                    debug_assert!(trees.coupled_bodies().all(|id| {
                        rigid.slot(id).is_ok_and(|slot| {
                            slot.set_index != SET_AWAKE || !local(slot.local_index as usize)
                        })
                    }));
                    let rigid_edges = dynamic_batch_edges(contacts)
                        .chain(dynamic_batch_edges(spherical))
                        .chain(dynamic_batch_edges(joints));
                    trees.prepare_trees_with_gang(
                        gang,
                        step,
                        self.graph,
                        custom,
                        &rigid,
                        states,
                        budgets,
                        rigid_edges,
                        gravity,
                        events,
                    )?;
                    gang.serial(|| {
                        trees.prepare_loop_responses(states, events)?;
                        tree_bounce = trees.has_bounce();
                        Ok(())
                    })?;
                }
                #[cfg(feature = "articulation")]
                let any_propagation = any_bounce || tree_bounce;
                #[cfg(not(feature = "articulation"))]
                let any_propagation = any_bounce;
                gang.for_each_dense_triple(
                    states,
                    budgets,
                    &mut read[1..],
                    128,
                    |base, states, budgets, mirror| {
                        for (i, ((v, r), out)) in
                            states.iter_mut().zip(budgets).zip(mirror).enumerate()
                        {
                            if step >= r.steps || local(base + i) {
                                continue;
                            }
                            if r.kinematic {
                                *out = *v;
                            } else {
                                r.integrate_velocity(v);
                                if cfg.enable_sleeping && step + 1 == r.steps {
                                    out.lin_vel = v.lin_vel;
                                    out.ang_vel = v.ang_vel;
                                }
                            }
                        }
                    },
                )?;
                #[cfg(feature = "articulation")]
                if TREES {
                    gang.serial(|| {
                        trees.snapshot_coupled_rigid(states);
                        Ok(())
                    })?;
                }
                if cfg.enable_restitution_propagation
                    && any_propagation
                    && cfg.restitution_iterations > 0
                {
                    #[cfg(feature = "articulation")]
                    if TREES && tree_bounce {
                        gang.serial(|| trees.measure_force_delta(states, events))?;
                    }
                    for i in 0..cfg.restitution_iterations {
                        dispatch_pass!(Propagate, step, i);
                    }
                }
                if cfg.enable_warm_starting || CUSTOM || TREES {
                    dispatch_pass!(Warm, step, 0);
                }
                if step == 0 {
                    gang.for_each_dense(states, 256, |_, states| sanitize(states))?;
                    if cfg.enable_determinism_log {
                        gang.serial(|| {
                            log_rigid_state(
                                self.log,
                                epoch,
                                DeterminismStage::PostWarmStart,
                                states,
                            )
                        })?;
                    }
                }
                for i in 0..iters {
                    dispatch_pass!(Push, step, i);
                }
                #[cfg(feature = "articulation")]
                if TREES && trees.any_body_failed() {
                    gang.serial(|| {
                        clear_rolled_back_rigid_batches(contacts, spherical, joints, |idx| {
                            trees.body_failed(idx)
                        });
                        trees.restore_failed_bodies(states);
                        Ok(())
                    })?;
                }
                let rot_epoch = step + 1;
                gang.for_each_dense_triple(
                    states,
                    budgets,
                    &mut read[1..],
                    128,
                    |base, states, budgets, mirror| {
                        let mut local_rotated = false;
                        for (i, ((v, r), out)) in
                            states.iter_mut().zip(budgets).zip(mirror).enumerate()
                        {
                            if step >= r.steps || local(base + i) {
                                continue;
                            }
                            let moved_rot = r.integrate_position(v);
                            if r.kinematic {
                                *out = *v;
                            } else if has_anisotropic
                                && moved_rot
                                && r.rotating
                                && r.refresh_inertia(v, rot_epoch)
                            {
                                local_rotated = true;
                            }
                        }
                        if local_rotated {
                            last_rot_epoch
                                .store(rot_epoch, ::core::sync::atomic::Ordering::Relaxed);
                        }
                    },
                )?;
                if has_anisotropic
                    && last_rot_epoch.load(::core::sync::atomic::Ordering::Relaxed) == rot_epoch
                {
                    gang.for_each_dense(contacts, c_chunk, |_, batches| {
                        <Width<W> as LaneDispatch<W>>::refresh_contacts(
                            level, budgets, batches, rot_epoch,
                        );
                    })?;
                    gang.for_each_dense(spherical, s_chunk, |_, batches| {
                        <Width<W> as LaneDispatch<W>>::refresh_spherical(
                            level, budgets, batches, rot_epoch,
                        );
                    })?;
                    gang.for_each_dense(joints, j_chunk, |_, batches| {
                        <Width<W> as LaneDispatch<W>>::refresh_joints(
                            level, budgets, batches, rot_epoch,
                        );
                    })?;
                }
                if has_tracks {
                    gang.serial(|| {
                        for (i, budget) in budgets.iter().enumerate() {
                            if budget.sample && step < budget.steps && !local(i) {
                                let v = states[i];
                                tracks.record(i, step, &v, budget.h);
                            }
                        }
                        Ok(())
                    })?;
                }
                #[cfg(feature = "articulation")]
                if TREES {
                    trees.integrate_poses_with_gang(gang, step, states, events, &rigid)?;
                    gang.serial(|| {
                        if trees.any_body_failed() {
                            clear_rolled_back_rigid_batches(contacts, spherical, joints, |idx| {
                                trees.body_failed(idx)
                            });
                            trees.restore_failed_bodies(states);
                        }
                        trees.prepare_loop_responses(states, events)
                    })?;
                }
                for i in 0..iters {
                    dispatch_pass!(Relax, step, i);
                }
                if CUSTOM || TREES || (any_bounce && !cfg.enable_restitution_propagation) {
                    dispatch_pass!(Finish, step, 0);
                }
                // Fixed final projection: an unrelated island cannot change the iteration count.
                dispatch_pass!(Finish, step, 1);
                #[cfg(feature = "articulation")]
                if TREES {
                    gang.serial(|| {
                        if trees.any_body_failed() {
                            clear_rolled_back_rigid_batches(contacts, spherical, joints, |idx| {
                                trees.body_failed(idx)
                            });
                            trees.restore_failed_bodies(states);
                        }
                        trees.commit_substep(step, steps, cfg, events)?;
                        if self.policy.hooks.is_some() {
                            trees.capture_solved();
                        }
                        Ok(())
                    })?;
                }
            }
            Ok(())
        })?;
        drop((contact_list, spherical_list, joint_list));
        #[cfg(feature = "articulation")]
        if TREES && steps > 0 {
            s.trees.dedup_hits(cfg, self.events);
        }
        self.profile.mark(5);
        pack.store(
            s,
            self.events,
            self.scheduler,
            read,
            self.tracks,
            self.budget,
        )?;
        let awake = &mut s.sets.awake_set;
        if cfg.enable_determinism_log {
            if steps == 0 {
                log_rigid_state(self.log, epoch, DeterminismStage::PostWarmStart, &[])?;
            }
            log_state(
                #[cfg(feature = "articulation")]
                Some(&s.trees),
                self.log,
                epoch,
                DeterminismStage::PostIntegration,
                &awake.states,
            )?;
        }
        self.profile.mark(6);
        Ok(())
    }
}

#[cfg(feature = "articulation")]
fn dynamic_batch_edges<'a, const W: usize, D: Rows<W>>(
    batches: &'a [Work<'_, W, D>],
) -> impl Iterator<Item = (usize, usize)> + 'a {
    batches.iter().flat_map(|work| {
        let b = &work.batch;
        (0..b.len)
            .filter(|&i| is_dynamic_state(b.states.0[i]) && is_dynamic_state(b.states.1[i]))
            .map(|i| {
                (
                    decode_state_index(b.states.0[i]),
                    decode_state_index(b.states.1[i]),
                )
            })
    })
}

#[cfg(feature = "articulation")]
fn clear_rolled_back_rigid_batches<const W: usize>(
    contacts: &mut [Work<'_, W, Patches<W>>],
    spherical: &mut [Work<'_, W, Anchors<W>>],
    joints: &mut [Work<'_, W, Joints<W>>],
    failed: impl Fn(usize) -> bool,
) {
    let touches = |a: u32, b: u32| {
        (is_dynamic_state(a) && failed(decode_state_index(a)))
            || (is_dynamic_state(b) && failed(decode_state_index(b)))
    };
    let clear_patch = |p: &mut Patch<W>, cold: &mut PatchCold<W>, lane: usize| {
        p.disabled[lane] = 1;
        for pt in &mut p.points {
            pt.lambda.0[lane] = 0.0;
        }
        p.tangent_u.0[lane] = 0.0;
        p.tangent_v.0[lane] = 0.0;
        p.spin.0[lane] = 0.0;
        p.peak.0[lane] = 0.0;
        p.substep_peak.0[lane] = 0.0;
        {
            cold.roll.set(lane, Vec3::ZERO);
        }
    };
    for work in contacts {
        let batch = &mut *work.batch;
        for lane in 0..batch.len {
            if touches(batch.states.0[lane], batch.states.1[lane]) {
                for (patch, cold) in work.cols.patches(&mut batch.data.first) {
                    clear_patch(patch, cold, lane);
                }
            }
        }
    }
    for work in spherical {
        let batch = &mut *work.batch;
        for lane in 0..batch.len {
            if touches(batch.states.0[lane], batch.states.1[lane]) {
                batch.data.linear.set(lane, Vec3::ZERO);
                work.cols.peaks.lanes[lane] = breakage::Peak::default();
            }
        }
    }
    for work in joints {
        let batch = &mut *work.batch;
        for lane in 0..batch.len {
            if touches(batch.states.0[lane], batch.states.1[lane]) {
                batch.data.anchors.linear.set(lane, Vec3::ZERO);
                work.cols.peaks.lanes[lane] = breakage::Peak::default();
                let j = &mut batch.data.joint[lane];
                j.linear = Vec3::ZERO;
                j.angular = Vec3::ZERO;
                j.rows = [0.0; 7];
            }
        }
    }
}
