use super::*;

pub(super) struct Context<'a, P> {
    #[cfg(feature = "articulation")]
    pub(super) policy: trees::Policy<'a>,
    #[cfg(feature = "articulation")]
    pub(super) awake_bvh: &'a DynamicBvh4_3d,
    #[cfg(feature = "articulation")]
    pub(super) inactive_bvh: &'a DynamicBvh4_3d,
    pub(super) tracks: &'a mut Tracks,
    pub(super) prepared: &'a mut Preparation<P>,
    pub(super) profile: &'a mut StepProfile3d,
    pub(super) s: &'a mut State<P>,
    pub(super) islands: &'a PersistentIslandGraph,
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
    pub(super) fn run<const W: usize>(self, level: SimdLevel, pack: &mut Pack<W>) -> Res {
        // Select once before entering substep and iteration loops. The rigid-only
        // specialization contains no custom constraint calls or runtime checks.
        #[cfg(feature = "articulation")]
        if self.s.trees.any_awake() {
            return self.run_stages::<W, true, true>(level, pack);
        }
        if self.s.custom.is_empty() {
            self.run_stages::<W, false, false>(level, pack)
        } else {
            self.run_stages::<W, true, false>(level, pack)
        }
    }
    pub(super) fn run_stages<const W: usize, const CUSTOM: bool, const TREES: bool>(
        self,
        level: SimdLevel,
        pack: &mut Pack<W>,
    ) -> Res {
        let s = self.s;
        let cfg = s.config;
        let rigid_only = !CUSTOM && !TREES;
        #[cfg(feature = "articulation")]
        let rigid_only = rigid_only && s.trees.is_empty();
        if rigid_only && !cfg.enable_determinism_log && s.links.is_empty() {
            let plan = &mut pack.statics;
            let cached = plan.built;
            if !cached {
                plan.build(&self.prepared.topology, self.graph);
            }
            if plan.count > 0 {
                self.profile.reused_solver_plan = cached;
                self.profile.mark(4);
                let groups = &mut plan.groups[..plan.count];
                for_each_dense_chunk(
                    groups,
                    1,
                    TaskKind::SolverGang,
                    self.scheduler,
                    |_, chunk| {
                        for group in chunk {
                            group.error = group
                                .solve(
                                    s,
                                    self.broad,
                                    self.prepared,
                                    self.budget,
                                    self.tracks,
                                    self.combiners,
                                    level,
                                )
                                .err();
                        }
                    },
                )?;
                if let Some(err) = groups.iter().find_map(|g| g.error) {
                    return Err(err);
                }
                self.profile.mark(5);
                self.read
                    .resize(s.sets.awake_set.states.len() + 1, Default::default());
                plan.store(s, self.read, self.tracks, self.events)?;
                self.profile.mark(6);
                return Ok(());
            }
        }
        if !CUSTOM && !TREES && self.tracks.offsets.is_empty() && !self.prepared.has_rotating {
            let plan = &mut pack.islands;
            let cached = plan.built;
            if !cached {
                plan.build(s, &self.prepared.topology, self.graph, self.islands);
            }
            if plan.count != 0 {
                self.profile.reused_solver_plan = cached;
                self.profile.mark(4);
                let groups = &mut plan.groups[..plan.count];
                for_each_dense_chunk(
                    groups,
                    1,
                    TaskKind::SolverGang,
                    self.scheduler,
                    |_, chunk| {
                        for group in chunk {
                            group.error = group
                                .solve(s, self.broad, self.prepared, self.budget, level)
                                .err();
                        }
                    },
                )?;
                if let Some(err) = groups.iter().find_map(|g| g.error) {
                    return Err(err);
                }
                self.profile.mark(5);
                let states = &mut s.sets.awake_set.states;
                self.read.resize(states.len() + 1, Default::default());
                if cfg.enable_determinism_log {
                    for g in groups.iter() {
                        for (&index, v) in g.global.iter().zip(&g.warm) {
                            states[index] = *v;
                        }
                    }
                    log_state(
                        #[cfg(feature = "articulation")]
                        None::<&trees::Trees<P>>,
                        self.log,
                        s.tick + 1,
                        DeterminismStage::PostWarmStart,
                        states,
                    )?;
                }
                // Destination order is dense. No worker writes another worker's
                // state, sleep mirror or joint cache, even for interleaved islands.
                for_each_dense_pair(
                    states,
                    &mut self.read[1..],
                    128,
                    TaskKind::SolverGang,
                    self.scheduler,
                    |start, dst, mirror| {
                        for (i, (v, out)) in dst.iter_mut().zip(mirror).enumerate() {
                            let (g, local) = plan.body_owner[start + i];
                            *v = groups[g].states[local];
                            if cfg.enable_sleeping {
                                out.lin_vel = groups[g].free[local];
                            }
                        }
                    },
                )?;
                for_each_dense_pair(
                    &mut s.links,
                    &mut plan.joint_owner,
                    128,
                    TaskKind::SolverGang,
                    self.scheduler,
                    |_, links, owners| {
                        for (link, owner) in links.iter_mut().zip(owners) {
                            if let Some(g) = groups.get(owner.group) {
                                owner.effects =
                                    owner.slot.write(link, &g.spherical.items, &g.joints.items);
                            }
                        }
                    },
                )?;
                if plan.joint_owner.iter().any(|owner| owner.effects) {
                    for g in groups {
                        let mut breakable = 0;
                        for b in &mut g.spherical.items[..g.spherical.len] {
                            breakable += b.breakable_lanes();
                        }
                        for b in &mut g.joints.items[..g.joints.len] {
                            breakable += b.breakable_lanes();
                        }
                        if breakable > 0 {
                            reserve(&mut self.events.broken_joints, breakable)?;
                        }
                        g.spherical.store_link_effects(s, self.events)?;
                        g.joints.store_link_effects(s, self.events)?;
                    }
                }
                let states = &mut s.sets.awake_set.states;
                sanitize_parallel(states, self.scheduler, cfg.min_parallel_color_constraints)?;
                if cfg.enable_determinism_log {
                    log_state(
                        #[cfg(feature = "articulation")]
                        Some(&s.trees),
                        self.log,
                        s.tick + 1,
                        DeterminismStage::PostIntegration,
                        states,
                    )?;
                }
                self.profile.mark(6);
                return Ok(());
            }
        }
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
        let awake = &mut s.sets.awake_set;
        let read = self.read;
        read.resize(awake.states.len() + 1, Default::default());
        if !pack.verified.is_valid_for(awake.states.len(), read.len()) {
            let stage_ranges = pack.stages.map(|t| (t.start, t.end, !t.overflow));
            pack.verified.verify_stages(
                awake.states.len(),
                read.len(),
                &stage_ranges,
                self.proof,
            )?;
        }
        let all_indices = pack.verified.indices();
        let verified: [Option<VerifiedColorPairs<'_, W>>; 33] =
            from_fn(|stage| pack.verified.stage_proof(stage));
        let steps = self.budget.iter().map(|r| r.steps).max().unwrap_or(0);
        let iters = self.budget.iter().map(|r| r.iters).max().unwrap_or(1);
        #[cfg(feature = "articulation")]
        let (steps, iters) = if TREES {
            (
                steps.max(s.trees.steps),
                iters.max(1 + cfg.extra_solver_iterations),
            )
        } else {
            (steps, iters)
        };
        self.profile.mark(4);
        let epoch = s.tick + 1;
        if !CUSTOM && !TREES {
            let paths = s.paths.as_ref();
            let awake = &mut s.sets.awake_set;
            let sims = &awake.sims;
            let runs = &pack.runs;
            let stages = &pack.stages;
            let any_bounce = pack.any_bounce;
            let has_anisotropic = self.prepared.has_rotating;
            let c_chunk = pack.contacts.mass_chunk(cfg.min_parallel_color_constraints);
            let s_chunk = pack
                .spherical
                .mass_chunk(cfg.min_parallel_color_constraints);
            let j_chunk = pack.joints.mass_chunk(cfg.min_parallel_color_constraints);
            let has_tracks = !self.tracks.offsets.is_empty();
            let last_rot_epoch = ::core::sync::atomic::AtomicU32::new(0);
            let mut extra = (&mut *self.log, &mut *self.tracks);

            run_solver_gang(
                GangSlices {
                    states: &mut awake.states,
                    read,
                    budgets: self.budget,
                    s0: &mut pack.contacts.items[..pack.contacts.len],
                    s1: &mut pack.spherical.items[..pack.spherical.len],
                    s2: &mut pack.joints.items[..pack.joints.len],
                    extra: &mut extra,
                },
                self.scheduler,
                |gang| {
                    macro_rules! dispatch_pass {
                        ($pass:ident, $step:expr, $iter:expr) => {{
                            for r in runs {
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
                                    let grain = if r.kind == Kind::Spherical { 128 } else { 32 };
                                    match r.kind {
                                        Kind::Contact => match (r.all_static_a, r.all_isotropic) {
                                            (true, true) => gang.for_each_color_s0(
                                                r.first..r.end,
                                                &proof,
                                                r.count,
                                                cfg.min_parallel_color_constraints,
                                                grain,
                                                |view| {
                                                    dispatch_simd(
                                                        level,
                                                        ContactKernel::<
                                                            W,
                                                            { Pass::$pass as u8 },
                                                            true,
                                                            true,
                                                        > {
                                                            view,
                                                            step: $step,
                                                            iter: $iter,
                                                            cfg,
                                                        },
                                                    )
                                                },
                                            )?,
                                            (true, false) => gang.for_each_color_s0(
                                                r.first..r.end,
                                                &proof,
                                                r.count,
                                                cfg.min_parallel_color_constraints,
                                                grain,
                                                |view| {
                                                    dispatch_simd(
                                                        level,
                                                        ContactKernel::<
                                                            W,
                                                            { Pass::$pass as u8 },
                                                            true,
                                                            false,
                                                        > {
                                                            view,
                                                            step: $step,
                                                            iter: $iter,
                                                            cfg,
                                                        },
                                                    )
                                                },
                                            )?,
                                            (false, true) => gang.for_each_color_s0(
                                                r.first..r.end,
                                                &proof,
                                                r.count,
                                                cfg.min_parallel_color_constraints,
                                                grain,
                                                |view| {
                                                    dispatch_simd(
                                                        level,
                                                        ContactKernel::<
                                                            W,
                                                            { Pass::$pass as u8 },
                                                            false,
                                                            true,
                                                        > {
                                                            view,
                                                            step: $step,
                                                            iter: $iter,
                                                            cfg,
                                                        },
                                                    )
                                                },
                                            )?,
                                            (false, false) => gang.for_each_color_s0(
                                                r.first..r.end,
                                                &proof,
                                                r.count,
                                                cfg.min_parallel_color_constraints,
                                                grain,
                                                |view| {
                                                    dispatch_simd(
                                                        level,
                                                        ContactKernel::<
                                                            W,
                                                            { Pass::$pass as u8 },
                                                            false,
                                                            false,
                                                        > {
                                                            view,
                                                            step: $step,
                                                            iter: $iter,
                                                            cfg,
                                                        },
                                                    )
                                                },
                                            )?,
                                        },
                                        Kind::Spherical => {
                                            match (r.all_static_a, r.all_isotropic) {
                                                (true, true) => gang.for_each_color_s1(
                                                    r.first..r.end,
                                                    &proof,
                                                    r.count,
                                                    cfg.min_parallel_color_constraints,
                                                    grain,
                                                    |view| {
                                                        dispatch_simd(
                                                            level,
                                                            SphericalKernel::<
                                                                W,
                                                                { Pass::$pass as u8 },
                                                                true,
                                                                true,
                                                            > {
                                                                view,
                                                                step: $step,
                                                                iter: $iter,
                                                                cfg,
                                                            },
                                                        )
                                                    },
                                                )?,
                                                (true, false) => gang.for_each_color_s1(
                                                    r.first..r.end,
                                                    &proof,
                                                    r.count,
                                                    cfg.min_parallel_color_constraints,
                                                    grain,
                                                    |view| {
                                                        dispatch_simd(
                                                            level,
                                                            SphericalKernel::<
                                                                W,
                                                                { Pass::$pass as u8 },
                                                                true,
                                                                false,
                                                            > {
                                                                view,
                                                                step: $step,
                                                                iter: $iter,
                                                                cfg,
                                                            },
                                                        )
                                                    },
                                                )?,
                                                (false, true) => gang.for_each_color_s1(
                                                    r.first..r.end,
                                                    &proof,
                                                    r.count,
                                                    cfg.min_parallel_color_constraints,
                                                    grain,
                                                    |view| {
                                                        dispatch_simd(
                                                            level,
                                                            SphericalKernel::<
                                                                W,
                                                                { Pass::$pass as u8 },
                                                                false,
                                                                true,
                                                            > {
                                                                view,
                                                                step: $step,
                                                                iter: $iter,
                                                                cfg,
                                                            },
                                                        )
                                                    },
                                                )?,
                                                (false, false) => gang.for_each_color_s1(
                                                    r.first..r.end,
                                                    &proof,
                                                    r.count,
                                                    cfg.min_parallel_color_constraints,
                                                    grain,
                                                    |view| {
                                                        dispatch_simd(
                                                            level,
                                                            SphericalKernel::<
                                                                W,
                                                                { Pass::$pass as u8 },
                                                                false,
                                                                false,
                                                            > {
                                                                view,
                                                                step: $step,
                                                                iter: $iter,
                                                                cfg,
                                                            },
                                                        )
                                                    },
                                                )?,
                                            }
                                        }
                                        _ => gang.for_each_color_s2(
                                            r.first..r.end,
                                            &proof,
                                            r.count,
                                            cfg.min_parallel_color_constraints,
                                            grain,
                                            |view| {
                                                dispatch_simd(
                                                    level,
                                                    Kernel::<W, Joints<W>, { Pass::$pass as u8 }> {
                                                        view,
                                                        step: $step,
                                                        iter: $iter,
                                                        cfg,
                                                        paths,
                                                    },
                                                )
                                            },
                                        )?,
                                    }
                                } else {
                                    let indices = &all_indices[start..start + len];
                                    gang.serial(|states, read, _, s0, s1, s2, _| {
                                        let task = Task {
                                            level,
                                            states,
                                            read,
                                            indices,
                                            proof: None,
                                            pass: Pass::$pass,
                                            step: $step,
                                            iter: $iter,
                                            cfg,
                                            paths,
                                            scheduler: &InlineScheduler,
                                            count: r.count,
                                        };
                                        match r.kind {
                                            Kind::Contact => task.execute(&mut s0[r.first..r.end]),
                                            Kind::Spherical => {
                                                task.execute(&mut s1[r.first..r.end])
                                            }
                                            _ => task.execute(&mut s2[r.first..r.end]),
                                        }
                                    })?;
                                }
                            }
                        }};
                    }

                    for step in 0..steps {
                        gang.for_each_dense_tri(128, |base, states, budgets, mirror| {
                            for (i, ((v, r), out)) in
                                states.iter_mut().zip(budgets).zip(mirror).enumerate()
                            {
                                if step >= r.steps {
                                    continue;
                                }
                                if r.kinematic {
                                    *out = *v;
                                } else {
                                    r.integrate_velocity(&sims[base + i], v);
                                    if cfg.enable_sleeping && step + 1 == r.steps {
                                        out.lin_vel = v.lin_vel;
                                    }
                                }
                            }
                        })?;
                        if cfg.enable_restitution_propagation
                            && any_bounce
                            && cfg.restitution_iterations > 0
                        {
                            for i in 0..cfg.restitution_iterations {
                                dispatch_pass!(Propagate, step, i);
                            }
                        }
                        if cfg.enable_warm_starting {
                            dispatch_pass!(Warm, step, 0);
                        }
                        if step == 0 {
                            gang.for_each_dense_tri(256, |_, states, _, _| sanitize(states))?;
                            if cfg.enable_determinism_log {
                                gang.serial(|states, _, _, _, _, _, (log, _)| {
                                    log_state(
                                        #[cfg(feature = "articulation")]
                                        None::<&trees::Trees<P>>,
                                        log,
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
                        let rot_epoch = step + 1;
                        gang.for_each_dense_tri(128, |base, states, budgets, mirror| {
                            let mut local_rotated = false;
                            for (i, ((v, r), out)) in
                                states.iter_mut().zip(budgets).zip(mirror).enumerate()
                            {
                                if step >= r.steps {
                                    continue;
                                }
                                let moved_rot = r.integrate_position(v);
                                if r.kinematic {
                                    *out = *v;
                                } else if has_anisotropic && moved_rot && r.rotating {
                                    let b = &sims[base + i];
                                    if r.refresh_inertia(b, v, rot_epoch) {
                                        local_rotated = true;
                                    }
                                }
                            }
                            if local_rotated {
                                last_rot_epoch
                                    .store(rot_epoch, ::core::sync::atomic::Ordering::Relaxed);
                            }
                        })?;
                        if has_anisotropic
                            && last_rot_epoch.load(::core::sync::atomic::Ordering::Relaxed)
                                == rot_epoch
                        {
                            gang.for_each_dense_s0(c_chunk, |budgets, batches| {
                                refresh_batches(budgets, batches, rot_epoch);
                            })?;
                            gang.for_each_dense_s1(s_chunk, |budgets, batches| {
                                refresh_batches(budgets, batches, rot_epoch);
                            })?;
                            gang.for_each_dense_s2(j_chunk, |budgets, batches| {
                                refresh_batches(budgets, batches, rot_epoch);
                            })?;
                        }
                        if has_tracks {
                            gang.serial(|states, _, budgets, _, _, _, (_, tracks)| {
                                for (i, &offset) in tracks.offsets.iter().enumerate() {
                                    if step < budgets[i].steps {
                                        let v = states[i];
                                        let parts = tracks.parts[i];
                                        let end = offset + (step as usize + 1) * parts;
                                        if parts > 1 {
                                            let (p, q) = if step == 0 {
                                                (Vec3::ZERO, Quat::IDENTITY)
                                            } else {
                                                tracks.samples[end - parts - 1]
                                            };
                                            let angle = v.ang_vel.length() * budgets[i].h;
                                            let axis = v.ang_vel.normalize_or_zero();
                                            for j in 1..parts {
                                                let u = j as f32 / parts as f32;
                                                let rot = (Quat::from_axis_angle(axis, angle * u)
                                                    * q)
                                                    .normalize();
                                                tracks.samples[end - parts + j - 1] =
                                                    (p + (v.delta_pos - p) * u, rot);
                                            }
                                        }
                                        tracks.samples[end - 1] = (v.delta_pos, v.delta_rot);
                                    }
                                }
                                Ok(())
                            })?;
                        }
                        for i in 0..iters {
                            dispatch_pass!(Relax, step, i);
                        }
                        if any_bounce && !cfg.enable_restitution_propagation {
                            dispatch_pass!(Finish, step, 0);
                        }
                        // Fixed final projection: an unrelated island cannot change the iteration count.
                        dispatch_pass!(Finish, step, 1);
                    }
                    Ok(())
                },
            )?;
            self.profile.mark(5);
            pack.store(s, self.events, self.scheduler)?;
            let awake = &mut s.sets.awake_set;
            sanitize_parallel(
                &mut awake.states,
                self.scheduler,
                cfg.min_parallel_color_constraints,
            )?;
            if cfg.enable_determinism_log {
                if steps == 0 {
                    log_state(
                        #[cfg(feature = "articulation")]
                        None::<&trees::Trees<P>>,
                        self.log,
                        epoch,
                        DeterminismStage::PostWarmStart,
                        &[],
                    )?;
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
            return Ok(());
        }
        for step in 0..steps {
            #[cfg(feature = "articulation")]
            if TREES {
                if step != 0 {
                    s.refresh_link_passage()?;
                    s.tree_rows_with_bvh(
                        self.awake_bvh,
                        self.inactive_bvh,
                        self.policy,
                        false,
                        false,
                    )?;
                }
                s.prepare_trees(step, self.graph)?;
            }
            let paths = s.paths.as_ref();
            let awake = &mut s.sets.awake_set;
            let custom_blocks = &mut s.custom;
            #[cfg(feature = "articulation")]
            let trees = &mut s.trees;
            let tick = s.tick;
            let mut run = |contacts: &mut Storage<W, Patches<W>>,
                           spherical: &mut Storage<W, Anchors<W>>,
                           joints: &mut Storage<W, Joints<W>>,
                           states: &mut [BodyState3d],
                           read: &[BodyState3d],
                           #[cfg(feature = "articulation")] trees: &mut trees::Trees<P>,
                           pass: Pass,
                           iter: u32|
             -> Res {
                // Scalar blocks execute serially in the matching overflow stage.
                let mut dynamic_done = false;
                let run_custom =
                    CUSTOM && pass != Pass::Propagate && !(pass == Pass::Finish && iter != 0);
                let mut custom = |states: &mut [BodyState3d], ground| {
                    custom_blocks.run(
                        states,
                        &awake.sims,
                        tick,
                        step,
                        iter,
                        match pass {
                            Pass::Warm => custom::Stage::Warm,
                            Pass::Push => custom::Stage::Push,
                            Pass::Relax => custom::Stage::Relax,
                            Pass::Finish | Pass::Propagate => custom::Stage::Store,
                        },
                        cfg.enable_warm_starting,
                        ground,
                    )
                };
                #[cfg(feature = "articulation")]
                let mut cursor = 0;
                #[cfg(feature = "articulation")]
                let mut tree_pass = |states: &mut [BodyState3d], stage| -> Res {
                    if TREES
                        && !(pass == Pass::Finish
                            && iter == 0
                            && cfg.enable_restitution_propagation)
                    {
                        trees.run_until(&mut cursor, stage, states, cfg, pass, iter)?;
                    }
                    Ok(())
                };
                for r in &pack.runs {
                    #[cfg(feature = "articulation")]
                    tree_pass(states, r.stage)?;
                    if run_custom
                        && !dynamic_done
                        && r.stage > baryx_core::disjoint::DYNAMIC_COLOR_COUNT
                    {
                        custom(states, false)?;
                        dynamic_done = true;
                    }

                    if pass == Pass::Warm && !cfg.enable_warm_starting {
                        continue;
                    }
                    if pass == Pass::Propagate
                        && (r.kind != Kind::Contact
                            || !contacts.items[r.first..r.end].iter().any(|c| c.bounce))
                    {
                        continue;
                    }
                    if pass == Pass::Finish
                        && (r.kind != Kind::Contact
                            || (iter == 0
                                && (cfg.enable_restitution_propagation
                                    || !contacts.items[r.first..r.end].iter().any(|c| c.bounce))))
                    {
                        continue;
                    }
                    let t = pack.stages[r.stage];
                    let start = t.start + r.offset;
                    let len = r.end - r.first;
                    let indices = &all_indices[start..start + len];
                    let proof = verified[r.stage]
                        .as_ref()
                        .map(|v| v.subview(r.offset..r.offset + len))
                        .transpose()?;
                    let task = Task {
                        level,
                        states,
                        read,
                        indices,
                        proof,
                        pass,
                        step,
                        iter,
                        cfg,
                        paths,
                        scheduler: self.scheduler,
                        count: r.count,
                    };
                    match r.kind {
                        Kind::Contact => task.execute(&mut contacts.items[r.first..r.end]),
                        Kind::Spherical => task.execute(&mut spherical.items[r.first..r.end]),
                        _ => task.execute(&mut joints.items[r.first..r.end]),
                    }?;
                }
                #[cfg(feature = "articulation")]
                tree_pass(states, usize::MAX)?;
                if run_custom {
                    if !dynamic_done {
                        custom(states, false)?;
                    }
                    custom(states, true)?;
                }
                Ok(())
            };
            for_each_dense_indexed(
                &mut awake.states,
                self.budget,
                &mut read[1..],
                TaskKind::SolverGang,
                self.scheduler,
                |base, states, budgets, mirror| {
                    for (i, ((v, r), out)) in states.iter_mut().zip(budgets).zip(mirror).enumerate()
                    {
                        if step >= r.steps {
                            continue;
                        }
                        if r.kinematic {
                            *out = *v;
                        } else {
                            r.integrate_velocity(&awake.sims[base + i], v);
                            // Dynamic lanes never read the kinematic mirror. Retain
                            // their free velocity to detect an unsupported final
                            // substep even with speculative contacts or slack joints.
                            if cfg.enable_sleeping && step + 1 == r.steps {
                                out.lin_vel = v.lin_vel;
                            }
                        }
                    }
                },
            )?;
            // Custom and tree stages also perform substep preparation.
            #[cfg(feature = "articulation")]
            let any_bounce_prop = pack.any_bounce || (TREES && trees.has_bounce());
            #[cfg(not(feature = "articulation"))]
            let any_bounce_prop = pack.any_bounce;
            if cfg.enable_restitution_propagation
                && any_bounce_prop
                && cfg.restitution_iterations > 0
            {
                for i in 0..cfg.restitution_iterations {
                    run(
                        &mut pack.contacts,
                        &mut pack.spherical,
                        &mut pack.joints,
                        &mut awake.states,
                        read,
                        #[cfg(feature = "articulation")]
                        trees,
                        Pass::Propagate,
                        i,
                    )?;
                }
            }
            if cfg.enable_warm_starting || CUSTOM || TREES {
                run(
                    &mut pack.contacts,
                    &mut pack.spherical,
                    &mut pack.joints,
                    &mut awake.states,
                    read,
                    #[cfg(feature = "articulation")]
                    trees,
                    Pass::Warm,
                    0,
                )?;
            }
            if step == 0 {
                sanitize_parallel(
                    &mut awake.states,
                    self.scheduler,
                    cfg.min_parallel_color_constraints,
                )?;
            }
            if step == 0 && cfg.enable_determinism_log {
                log_state(
                    #[cfg(feature = "articulation")]
                    None::<&trees::Trees<P>>,
                    self.log,
                    epoch,
                    DeterminismStage::PostWarmStart,
                    &awake.states,
                )?;
            }
            for i in 0..iters {
                run(
                    &mut pack.contacts,
                    &mut pack.spherical,
                    &mut pack.joints,
                    &mut awake.states,
                    read,
                    #[cfg(feature = "articulation")]
                    trees,
                    Pass::Push,
                    i,
                )?;
            }
            let has_anisotropic = self.prepared.has_rotating;
            let rot_epoch = step + 1;
            let any_rotated = ::core::sync::atomic::AtomicBool::new(false);
            for_each_dense_indexed(
                &mut awake.states,
                self.budget,
                &mut read[1..],
                TaskKind::SolverGang,
                self.scheduler,
                |base, states, budgets, mirror| {
                    let mut local_rotated = false;
                    for (i, ((v, r), out)) in states.iter_mut().zip(budgets).zip(mirror).enumerate()
                    {
                        if step >= r.steps {
                            continue;
                        }
                        let moved_rot = r.integrate_position(v);
                        if r.kinematic {
                            *out = *v;
                        } else if has_anisotropic && moved_rot && r.rotating {
                            let b = &awake.sims[base + i];
                            let q = v.delta_rot * b.rotation;
                            let inv_i = if r.bits & 56 == 0 {
                                SymMat3::rotate_sym(Mat3::from_quat(q), r.local_inv_i)
                            } else {
                                b.world_inv_i(r.bits, q)
                            };
                            if inv_i != r.inv_i {
                                r.inv_i = inv_i;
                                r.angular = inv_i.mul_vec3(b.torque);
                                r.rot_epoch = rot_epoch;
                                local_rotated = true;
                            }
                        }
                    }
                    if local_rotated {
                        any_rotated.store(true, ::core::sync::atomic::Ordering::Relaxed);
                    }
                },
            )?;
            if has_anisotropic && any_rotated.load(::core::sync::atomic::Ordering::Relaxed) {
                pack.contacts.refresh_mass(
                    self.budget,
                    rot_epoch,
                    self.scheduler,
                    cfg.min_parallel_color_constraints,
                )?;
                pack.spherical.refresh_mass(
                    self.budget,
                    rot_epoch,
                    self.scheduler,
                    cfg.min_parallel_color_constraints,
                )?;
                pack.joints.refresh_mass(
                    self.budget,
                    rot_epoch,
                    self.scheduler,
                    cfg.min_parallel_color_constraints,
                )?;
            }
            for (i, &offset) in self.tracks.offsets.iter().enumerate() {
                if step < self.budget[i].steps {
                    let v = awake.states[i];
                    let parts = self.tracks.parts[i];
                    let end = offset + (step as usize + 1) * parts;
                    if parts > 1 {
                        // Use the prescribed turn for interior CCD samples. Keep
                        // the solver endpoint exact for prediction and publication.
                        let (p, q) = if step == 0 {
                            (Vec3::ZERO, Quat::IDENTITY)
                        } else {
                            self.tracks.samples[end - parts - 1]
                        };
                        let angle = v.ang_vel.length() * self.budget[i].h;
                        let axis = v.ang_vel.normalize_or_zero();
                        for j in 1..parts {
                            let u = j as f32 / parts as f32;
                            let rot = (Quat::from_axis_angle(axis, angle * u) * q).normalize();
                            self.tracks.samples[end - parts + j - 1] =
                                (p + (v.delta_pos - p) * u, rot);
                        }
                    }
                    self.tracks.samples[end - 1] = (v.delta_pos, v.delta_rot);
                }
            }
            #[cfg(feature = "articulation")]
            if TREES {
                trees.integrate_poses(step, &awake.states)?;
            }
            for i in 0..iters {
                run(
                    &mut pack.contacts,
                    &mut pack.spherical,
                    &mut pack.joints,
                    &mut awake.states,
                    read,
                    #[cfg(feature = "articulation")]
                    trees,
                    Pass::Relax,
                    i,
                )?;
            }
            run(
                &mut pack.contacts,
                &mut pack.spherical,
                &mut pack.joints,
                &mut awake.states,
                read,
                #[cfg(feature = "articulation")]
                trees,
                Pass::Finish,
                0,
            )?;
            {
                run(
                    &mut pack.contacts,
                    &mut pack.spherical,
                    &mut pack.joints,
                    &mut awake.states,
                    read,
                    #[cfg(feature = "articulation")]
                    trees,
                    Pass::Finish,
                    1,
                )?;
            }
            #[cfg(feature = "articulation")]
            if TREES {
                trees.commit_substep(cfg, self.events)?;
            }
        }
        self.profile.mark(5);
        pack.store(s, self.events, self.scheduler)?;
        let awake = &mut s.sets.awake_set;
        sanitize_parallel(
            &mut awake.states,
            self.scheduler,
            cfg.min_parallel_color_constraints,
        )?;
        if cfg.enable_determinism_log {
            if steps == 0 {
                log_state(
                    #[cfg(feature = "articulation")]
                    None::<&trees::Trees<P>>,
                    self.log,
                    epoch,
                    DeterminismStage::PostWarmStart,
                    &[],
                )?;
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
