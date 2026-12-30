use super::*;

// A centered rod can sweep a large distance even with a stationary COM.
// Use the integrated angular budget, never the endpoint quaternion.
fn sample_rotation(sh: &ShapeSlot3d, center: Vec3, angle: f32, threshold: f32) -> bool {
    let d = sh.data();
    if sh.next.is_some() || d.local_transform.p != center {
        return true;
    }
    if angle == 0. || d.is_sensor || d.shape.is_empty() {
        return false;
    }
    if let Shape3d::Box(cube) = d.shape.baked() {
        let h = cube.half_extents;
        let radius = max_f32(h.x, max_f32(h.y, h.z));
        return radius > 2. * min_f32(h.x, min_f32(h.y, h.z)) && angle * radius >= threshold;
    }
    false
}

pub(super) fn quarantine_pair<P: WorldPos3>(s: &mut State<P>, bodies: [BodyId; 2]) -> Res {
    for id in bodies {
        let slot = s.slot(id)?;
        if slot.body_type() == BodyType::Dynamic && slot.set_index == SET_AWAKE {
            quarantine(&mut s.sets.awake_set.states[slot.local_index as usize]);
        }
    }
    Ok(())
}
pub(super) fn quarantine(v: &mut BodyState3d) {
    *v = BodyState3d {
        flags: 1,
        ..Default::default()
    };
}
#[inline]
pub(super) fn invalid_state(v: &BodyState3d) -> bool {
    v.flags != 0
        || !v.lin_vel.is_finite()
        || !v.ang_vel.is_finite()
        || !v.delta_pos.is_finite()
        || !v.delta_rot.is_finite()
}
pub(super) fn sanitize(states: &mut [BodyState3d]) {
    for v in states {
        if invalid_state(v) {
            quarantine(v);
        }
    }
}
pub(super) fn log_rigid_state(
    log: &mut DeterminismLog,
    t: u64,
    stage: DeterminismStage,
    states: &[BodyState3d],
) -> Res {
    let mut h = CanonicalHasher::new("solver");
    for v in states {
        h.push_vec3(v.lin_vel)?;
        h.push_vec3(v.ang_vel)?;
        h.push_vec3(v.delta_pos)?;
        h.push_quat(v.delta_rot)?;
    }
    log.record(t, stage, h.finalize());
    Ok(())
}
pub(super) fn log_state(
    #[cfg(feature = "articulation")] trees: Option<&trees::Trees<impl WorldPos3>>,
    log: &mut DeterminismLog,
    t: u64,
    stage: DeterminismStage,
    states: &[BodyState3d],
) -> Res {
    #[cfg(feature = "articulation")]
    if let Some(trees) = trees {
        let mut h = CanonicalHasher::new("solver");
        for v in states {
            h.push_vec3(v.lin_vel)?;
            h.push_vec3(v.ang_vel)?;
            h.push_vec3(v.delta_pos)?;
            h.push_quat(v.delta_rot)?;
        }
        trees.hash(&mut h, true)?;
        log.record(t, stage, h.finalize());
        return Ok(());
    }
    log_rigid_state(log, t, stage, states)
}
impl<P: WorldPos3> World3dCore<P> {
    pub(in crate::world) fn refresh_islands(&mut self) -> Res<bool> {
        let mut split = false;
        while self.islands.next_split().is_some() {
            split = true;
            self.islands.split_one_island([]);
            self.broad.relink = true;
            self.profile.splits += 1;
        }
        let relinked = ::core::mem::take(&mut self.broad.relink) || split;
        if relinked {
            self.solver.invalidate_plan();
            for p in self.s.contacts.live_pairs().filter(|p| p.sensor.is_none()) {
                self.profile.links += 1;
                self.islands
                    .link_bodies(p.bodies[0].index, p.bodies[1].index);
            }
            for link in &self.s.links {
                self.profile.links += 1;
                self.islands
                    .link_bodies(link.desc.body_a.index, link.desc.body_b.index);
            }
            for (a, b) in self.s.custom.edges(&self.s) {
                self.profile.links += 1;
                self.islands.link_bodies(a, b);
            }
        }
        Ok(relinked)
    }

    pub(in crate::world) fn solve(
        &mut self,
        dt: f32,
        scheduler: &dyn TaskScheduler,
        #[cfg(feature = "articulation")] policy: trees::Policy<'_>,
    ) -> Res {
        #[cfg(feature = "articulation")]
        if !self.s.trees.is_empty() {
            self.preflight_trees(dt, false)?;
        }
        let relinked = self.refresh_islands()?;
        let s = &mut self.s;
        let cfg = s.config;
        let g = &mut self.islands;
        let graph = &mut self.solver.graph;
        let topology = &mut self.solver.prepared.topology;
        // Custom blocks and awake articulated rows can reserve colors independently
        // of rigid endpoints. Rebuild throughout those epochs and on exit.
        let active_custom = s.custom.has_active(s);
        let cacheable = !active_custom;
        #[cfg(feature = "articulation")]
        let cacheable = cacheable && !s.trees.any_awake();
        let reuse = topology.refresh(s, self.broad.persistent_contacts)? && cacheable && !relinked;
        if !reuse {
            topology
                .components
                .build(s, &topology.contacts, &topology.joints)?;
            self.solver.w4.islands.built = false;
            self.solver.w8.islands.built = false;
            self.solver.w4.planned = false;
            self.solver.w8.planned = false;
            self.solver.w4.verified.invalidate();
            self.solver.w8.verified.invalidate();
        }
        self.profile.reused_color_rows = if reuse {
            self.solver.colors.len()
        } else {
            self.solver.colors.update(graph, topology, cacheable)?
        };
        topology.components.reset_requests(cfg);
        let budgets = &mut topology.components.budgets;
        for (i, b) in s.sets.awake_set.sims.iter().enumerate() {
            if let Some(root) = g.island_of(b.id.index) {
                g.set_state(root, true, f32::MAX, 0, 0);
            }
            if b.steps != 0 || b.iters != 0 {
                budgets.raise(i, b.steps, b.iters);
            }
        }
        let mut breakable = 0;
        for (l, key) in s.links.iter().zip(&topology.joints) {
            let d = l.desc;
            let [a, b] = key.slots;
            if a.set_index >= SET_DISABLED || b.set_index >= SET_DISABLED || owners(a, b).1 == 0 {
                continue;
            }
            breakable += usize::from(d.breakable());
            if d.extra_substeps != 0 || d.extra_solver_iterations != 0 {
                for slot in [a, b] {
                    if slot.set_index == SET_AWAKE {
                        budgets.raise(
                            slot.local_index as usize,
                            d.extra_substeps,
                            d.extra_solver_iterations,
                        );
                    }
                }
            }
        }
        reserve(&mut self.events.broken_joints, breakable)?;
        #[cfg(feature = "articulation")]
        if s.trees.any_awake() {
            loop {
                s.trees.sync_connected_budgets(cfg, budgets, &s.slots);
                if !s
                    .custom
                    .sync_link_budgets(&mut s.trees, cfg, budgets, &s.slots)
                {
                    break;
                }
            }
        }
        if !s.custom.is_empty() {
            let mut blocks = ::core::mem::take(&mut s.custom);
            let result = blocks.prepare(s, graph, budgets, dt);
            s.custom = blocks;
            result?;
        }

        if !reuse {
            graph.sort_mesh_contacts();
        }
        topology.valid = cacheable;
        if cfg.enable_determinism_log {
            let mut h = CanonicalHasher::new("colors");
            // Canonicalize allocation-local island IDs by their lowest live body.
            let awake = &s.sets.awake_set.sims;
            let labels = &mut self.broad.members;
            labels.clear();
            labels.resize(awake.len(), NULL_INDEX);
            for (i, b) in awake.iter().enumerate() {
                let root = topology.components.root(i);
                labels[root] = labels[root].min(b.id.index);
            }
            h.push_u64(awake.len() as u64);
            for (i, b) in awake.iter().enumerate() {
                let (steps, iters) = topology.components.budgets.get(i);
                h.push_u64(b.id.raw());
                h.push_u32(labels[topology.components.root(i)]);
                h.push_u32(steps + cfg.substeps);
                h.push_u32(iters + 1);
                h.push_u32(graph.body_color_masks().get(i).copied().unwrap_or(0));
            }
            for (stage, (_, bucket)) in graph.ordered_color_stages().enumerate() {
                h.push_u32(stage as u32);
                h.push_u64(bucket.contacts.len() as u64);
                h.push_u64(bucket.mesh_contacts.len() as u64);
                for &k in bucket
                    .contacts
                    .iter()
                    .chain(bucket.mesh_contacts.iter().map(|m| &m.0))
                {
                    let p = s.contacts.pairs[k as usize];
                    for id in p.shapes {
                        h.push_u64(id.raw());
                    }
                    h.push_u32(p.count as u32);
                }
                h.push_u64(bucket.joints.len() as u64);
                for &k in &bucket.joints {
                    h.push_u64(s.links[k as usize].id.raw());
                }
            }
            self.log.record(
                s.next_tick()?,
                DeterminismStage::IslandsAndColoring,
                h.finalize(),
            );
        }
        let awake_len = s.sets.awake_set.sims.len();
        self.solver.budget.resize(awake_len, Budget::default());
        let prep = &mut self.solver.prepared;
        let requests = &prep.topology.components.budgets;
        prep.bodies.resize(awake_len, SlimBody::default());
        prep.has_rotating = false;
        prep.soft.fill(None);
        let tracks = &mut self.solver.tracks;
        tracks.offsets.clear();
        tracks.parts.clear();
        tracks.bullets = false;
        tracks.samples.clear();
        tracks.kinematic = false;

        let gravity = s.gravity;
        let sims = &s.sets.awake_set.sims;
        let shapes = &s.shapes;
        let awake_slots = &prep.topology.awake;
        let any_rot = ::core::sync::atomic::AtomicBool::new(false);
        let any_sample = ::core::sync::atomic::AtomicBool::new(false);
        let max_steps = ::core::sync::atomic::AtomicU32::new(cfg.substeps);
        let uniform_steps = ::core::sync::atomic::AtomicBool::new(true);
        let expected_steps = cfg.substeps + cfg.extra_substeps;
        // Each worker owns its outputs and reduces only the scheduling hints.
        let prepare_body = |i: usize,
                            v: &mut BodyState3d,
                            body_out: &mut SlimBody,
                            budget_out: &mut Budget,
                            sample: &mut bool| {
            let b = &sims[i];
            let slot = awake_slots[i].1;
            let bits = slot.locked_axes().0;
            let kinematic = slot.body_type() == BodyType::Kinematic;
            let (x, y) = requests.get(i);
            let steps = x + cfg.substeps;
            let encoded = if kinematic {
                slot.local_index + 1
            } else {
                encode_dynamic_state(slot.local_index)
            };
            let rotating = b.rotating_inertia(bits);
            let inv_mass = mask(Vec3::splat(b.inv_mass), bits);
            let (local_inv_i, inv_i) = if rotating && bits & 56 == 0 {
                let local = b.inertia.inverse_or_zero();
                (
                    local,
                    SymMat3::rotate_sym(Mat3::from_quat(b.rotation), local),
                )
            } else {
                (SymMat3::ZERO, b.world_inv_i(bits, b.rotation))
            };
            let iso_i = isotropic(inv_i);
            *body_out = SlimBody {
                inv_mass,
                inv_i,
                rotation: b.rotation,
                encoded_state: encoded,
                iso_inv_i: if iso_i { inv_i.xx } else { -1.0 },
                isotropic: iso_i && inv_mass.x == inv_mass.y && inv_mass.y == inv_mass.z,
                is_static: encoded == STATIC_DUMMY_ENCODED
                    && inv_mass == Vec3::ZERO
                    && inv_i == SymMat3::ZERO,
            };
            let h = dt / steps as f32;
            let angular = inv_i.mul_vec3(b.torque);
            *budget_out = Budget {
                h,
                steps,
                iters: y + 1,
                linear: gravity * (if b.inv_mass > 0. { b.gravity_scale } else { 0. })
                    + product(b.force, inv_mass),
                angular,
                inv_i,
                local_inv_i,
                inertia: b.inertia,
                torque: b.torque,
                rotation: b.rotation,
                inv_mass: b.inv_mass,
                linear_damping: b.linear_damping,
                angular_damping: b.angular_damping,
                rot_epoch: 0,
                bits,
                motion: b.motion,
                kinematic,
                sample: false,
                bullet: slot.flags() & body_flags::IS_BULLET != 0,
                rotating,
            };
            if let Some((p, q)) = b.target
                && kinematic
            {
                (v.lin_vel, v.ang_vel) = target_velocity(b, p, q, dt);
            }
            if steps > 1 {
                let angle = if bits & 56 != 56 {
                    (v.ang_vel.length() + angular.length() * dt) * dt
                } else {
                    0.
                };
                budget_out.sample = if kinematic {
                    // Constant-velocity/target kinematics with dtheta < pi/2 are
                    // already exact constant-twist arcs with an empty path.
                    angle >= ::core::f32::consts::FRAC_PI_2
                } else {
                    angle >= ::core::f32::consts::FRAC_PI_2
                        || b.head.is_some_and(|id| {
                            let sh = shapes.get(id.index as usize).expect("live proxy");
                            let threshold = ccd::sweep_threshold(&sh.data().shape, cfg);
                            if bits & 56 != 56 && sample_rotation(sh, b.center, angle, threshold) {
                                return true;
                            }
                            // Under semi-implicit Euler with any damping >= 0, free linear
                            // chord sagitta / reversal overshoot is <= (1/8) * |a| * dt^2 and
                            // round-trip excess travel is <= (1/4) * |a| * dt^2, independent
                            // of initial linear velocity.
                            let arc = budget_out.linear * (0.25 * dt * dt);
                            let arc_sq = arc.length_squared();
                            if arc_sq == 0. {
                                return false;
                            }
                            let mut min_threshold = if sh.data().shape.is_empty() {
                                f32::INFINITY
                            } else {
                                threshold
                            };
                            let mut next = sh.next;
                            while let Some(nid) = next {
                                let nsh = shapes.get(nid.index as usize).expect("live proxy");
                                let d = nsh.data();
                                if !d.shape.is_empty() {
                                    min_threshold =
                                        min_f32(min_threshold, ccd::sweep_threshold(&d.shape, cfg));
                                }
                                next = nsh.next;
                            }
                            arc_sq >= min_threshold * min_threshold
                        })
                };
                *sample |= budget_out.sample;
            }
        };
        if awake_len >= cfg.min_parallel_color_constraints.max(256) && scheduler.worker_count() > 1
        {
            for_each_dense_indexed(
                &mut s.sets.awake_set.states,
                &mut prep.bodies,
                &mut self.solver.budget,
                TaskKind::SolverGang,
                scheduler,
                |base, states, bodies, budgets| {
                    let mut local_rot = false;
                    let mut local_sample = false;
                    let mut local_max = cfg.substeps;
                    let mut local_uniform = true;
                    for (j, ((v, body_out), budget_out)) in
                        states.iter_mut().zip(bodies).zip(budgets).enumerate()
                    {
                        let i = base + j;
                        prepare_body(i, v, body_out, budget_out, &mut local_sample);
                        local_max = local_max.max(budget_out.steps);
                        local_uniform &= budget_out.steps == expected_steps;
                        local_rot |= budget_out.rotating;
                    }
                    if local_rot {
                        any_rot.store(true, ::core::sync::atomic::Ordering::Relaxed);
                    }
                    if local_sample {
                        any_sample.store(true, ::core::sync::atomic::Ordering::Relaxed);
                    }
                    if !local_uniform {
                        uniform_steps.store(false, ::core::sync::atomic::Ordering::Relaxed);
                    }
                    if local_max > cfg.substeps {
                        max_steps.fetch_max(local_max, ::core::sync::atomic::Ordering::Relaxed);
                    }
                },
            )?;
            prep.has_rotating = any_rot.load(::core::sync::atomic::Ordering::Relaxed);
            let peak = max_steps
                .load(::core::sync::atomic::Ordering::Relaxed)
                .max(expected_steps) as usize;
            if prep.soft.len() <= peak {
                prep.soft.resize(peak + 1, None);
            }
            if uniform_steps.load(::core::sync::atomic::Ordering::Relaxed) {
                let s_idx = expected_steps as usize;
                prep.soft[s_idx] = Some(contact_softness(cfg, dt / expected_steps as f32));
            } else {
                for r in &self.solver.budget {
                    let s_idx = r.steps as usize;
                    prep.soft[s_idx].get_or_insert_with(|| contact_softness(cfg, r.h));
                }
            }
        } else {
            let mut local_sample = false;
            for (i, v) in s.sets.awake_set.states.iter_mut().enumerate() {
                let budget = &mut self.solver.budget[i];
                prepare_body(i, v, &mut prep.bodies[i], budget, &mut local_sample);
                prep.has_rotating |= budget.rotating;
                let index = budget.steps as usize;
                if prep.soft.len() <= index {
                    prep.soft.resize(index + 1, None);
                }
                prep.soft[index].get_or_insert_with(|| contact_softness(cfg, budget.h));
            }
            if local_sample {
                any_sample.store(true, ::core::sync::atomic::Ordering::Relaxed);
            }
        }
        // Retain bounded arcs for ordinary fast rotors too.
        let mut any_kin_sample = false;
        for &id in &s.continuous {
            let slot = s.slot(id)?;
            let v = s.state(slot);
            if slot.body_type() == BodyType::Kinematic {
                tracks.kinematic |= v.lin_vel != Vec3::ZERO || v.ang_vel != Vec3::ZERO;
                if v.ang_vel.length() * dt >= ::core::f32::consts::FRAC_PI_2 {
                    any_kin_sample = true;
                }
            } else {
                tracks.bullets = true;
            }
        }
        // Bullets need the full awake substep grid. Smooth constant-twist
        // kinematics (< pi/2 per tick) are already exact with an empty path,
        // and non-bullet dynamics stay driven by their own arc predicate.
        let need_tracks = tracks.bullets
            || any_kin_sample
            || any_sample.load(::core::sync::atomic::Ordering::Relaxed);
        if need_tracks {
            reserve(&mut tracks.parts, self.solver.budget.len())?;
            reserve(&mut tracks.offsets, self.solver.budget.len())?;
            let mut total_samples = 0usize;
            for (i, budget) in self.solver.budget.iter_mut().enumerate() {
                if tracks.bullets {
                    budget.sample = true;
                } else if budget.kinematic {
                    budget.sample = s.sets.awake_set.states[i].ang_vel.length() * dt
                        >= ::core::f32::consts::FRAC_PI_2;
                }
                let parts = if !budget.sample {
                    0
                } else if budget.kinematic {
                    rotation_parts(s.sets.awake_set.states[i].ang_vel.length() * budget.h)?
                } else {
                    1
                };
                tracks.parts.push(parts);
                tracks.offsets.push(total_samples);
                let count = budget
                    .steps
                    .checked_mul(parts as u32)
                    .map(|n| n as usize)
                    .ok_or(PhysicsError::CapacityExceeded)?;
                total_samples = total_samples
                    .checked_add(count)
                    .ok_or(PhysicsError::CapacityExceeded)?;
            }
            reserve(&mut tracks.samples, total_samples)?;
            tracks
                .samples
                .resize(total_samples, (Vec3::ZERO, Quat::IDENTITY));
        }
        let overflow = graph.dynamic_overflow();
        self.profile.overflow = overflow.contacts.len() + overflow.mesh_contacts.len();
        self.profile.mark(3);
        // Resolve the width once. Only kernels enter a native SIMD boundary.
        let level = SimdLevel::resolve(solver_mode(cfg.simd_mode));
        let Scratch {
            prepared,
            colors: _,
            tracks,
            graph,
            proof,
            budget,
            read,
            w4,
            w8,
        } = &mut *self.solver;
        let ctx = Context {
            #[cfg(feature = "articulation")]
            policy,
            #[cfg(feature = "articulation")]
            layers: &self.layers,
            tracks,
            prepared,
            profile: &mut self.profile,
            s,
            graph,
            proof,
            budget,
            read,
            broad: &self.broad,
            combiners: self.combiners,
            events: &mut self.events,
            log: &mut self.log,
            scheduler,
        };
        #[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
        let result = if level.lanes() == 8 {
            ctx.run(level, w8)
        } else {
            ctx.run(level, w4)
        };
        #[cfg(not(all(target_arch = "x86_64", target_feature = "sse2")))]
        let result = {
            let _ = w8;
            ctx.run(level, w4)
        };
        result?;
        self.commit_breakage()?;
        #[cfg(feature = "articulation")]
        self.commit_tree_wakes()?;
        Ok(())
    }
}
