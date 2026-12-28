use super::*;

// A centered rod can sweep a large distance even with a stationary COM.
// Use the integrated angular budget, never the endpoint quaternion (a whole
// turn has indistinguishable endpoints). Both preparation paths use this test.
fn sample_rotation(sh: &ShapeSlot3d, center: Vec3, angle: f32, cfg: SolverConfig) -> bool {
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
        return radius > 2. * min_f32(h.x, min_f32(h.y, h.z))
            && angle * radius >= ccd::sweep_threshold(&d.shape, cfg);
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
pub(in crate::world) fn kinematic_index(
    slots: &PagedCowVec<BodySlot, 256>,
    index: u32,
) -> Option<usize> {
    let slot = slots.get(index as usize)?;
    (slot.body_type() == BodyType::Kinematic && slot.set_index == SET_AWAKE)
        .then_some(slot.local_index as usize)
}

fn sync_kinematic_budgets<P: WorldPos3>(
    s: &State<P>,
    contacts: &[ContactKey],
    joints: &[JointKey],
    kinematics: &mut [(u32, u32)],
    g: &mut PersistentIslandGraph,
) -> bool {
    let mut changed = false;
    let edges = contacts
        .iter()
        .filter(|p| p.sensor.is_none())
        .map(|p| p.bodies)
        .chain(joints.iter().map(|j| j.bodies))
        .chain(s.custom.kinematic_edges(s));
    for bodies in edges {
        let indices = bodies.map(|id| kinematic_index(&s.slots, id.index));
        if indices == [None, None] {
            continue;
        }
        let roots = bodies.map(|id| g.island_of(id.index));
        let mut budget = (s.config.extra_substeps, s.config.extra_solver_iterations);
        for (i, root) in indices.into_iter().zip(roots) {
            if let Some((x, y)) = i
                .map(|i| kinematics[i])
                .or_else(|| root.and_then(|r| g.state(r)).map(|(_, _, x, y)| (x, y)))
            {
                budget = (budget.0.max(x), budget.1.max(y));
            }
        }
        for (i, root) in indices.into_iter().zip(roots) {
            if let Some(i) = i {
                if kinematics[i] != budget {
                    kinematics[i] = budget;
                    changed = true;
                }
            } else if let Some(root) = root
                && let Some((awake, time, x, y)) = g.state(root)
                && (x, y) != budget
            {
                g.set_state(root, awake, time, budget.0, budget.1);
                changed = true;
            }
        }
    }
    changed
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
        let cacheable = !s.custom.has_active(s);
        #[cfg(feature = "articulation")]
        let cacheable = cacheable && !s.trees.any_awake();
        let reuse = topology.refresh(s, self.broad.persistent_contacts)? && cacheable && !relinked;
        if !reuse {
            self.solver.w4.islands.built = false;
            self.solver.w8.islands.built = false;
            self.solver.w4.planned = false;
            self.solver.w8.planned = false;
            self.solver.w4.verified.invalidate();
            self.solver.w8.verified.invalidate();
        }
        let awake_len = s.sets.awake_set.sims.len();
        let islands_stable = reuse && !relinked && topology.islands_cached;
        let single_island = if awake_len > 0 {
            g.island_of(s.sets.awake_set.sims[0].id.index)
                .filter(|&id| g.body_count(id) as usize == awake_len)
        } else {
            None
        };
        let request = |g: &mut PersistentIslandGraph, a: BodyId, steps: u32, iters: u32| {
            if (steps != 0 || iters != 0)
                && let Some(id) = g.island_of(a.index)
                && let Some((_, t, x, y)) = g.state(id)
            {
                g.set_state(id, true, t, x.max(steps), y.max(iters));
            }
        };
        if let Some(only_id) = single_island {
            g.set_state(
                only_id,
                true,
                f32::MAX,
                cfg.extra_substeps,
                cfg.extra_solver_iterations,
            );
            if !islands_stable {
                topology.unique_islands.clear();
                topology.unique_islands.push(only_id);
                topology.extra_budget_bodies.clear();
                for b in &s.sets.awake_set.sims {
                    if b.steps != 0 || b.iters != 0 {
                        topology.extra_budget_bodies.push((b.id, b.steps, b.iters));
                    }
                }
            }
            if !topology.extra_budget_bodies.is_empty() {
                let mut x = cfg.extra_substeps;
                let mut y = cfg.extra_solver_iterations;
                for &(_, steps, iters) in &topology.extra_budget_bodies {
                    x = x.max(steps);
                    y = y.max(iters);
                }
                g.set_state(only_id, true, f32::MAX, x, y);
            }
        } else if islands_stable {
            for &id in &topology.unique_islands {
                g.set_state(
                    id,
                    true,
                    f32::MAX,
                    cfg.extra_substeps,
                    cfg.extra_solver_iterations,
                );
            }
            for &(id, steps, iters) in &topology.extra_budget_bodies {
                request(g, id, steps, iters);
            }
        } else {
            topology.unique_islands.clear();
            topology.extra_budget_bodies.clear();
            let mut last_id = NULL_INDEX;
            for b in &s.sets.awake_set.sims {
                if b.steps != 0 || b.iters != 0 {
                    topology.extra_budget_bodies.push((b.id, b.steps, b.iters));
                }
                if let Some(id) = g.island_of(b.id.index)
                    && id != last_id
                {
                    last_id = id;
                    topology.unique_islands.push(id);
                }
            }
            topology.unique_islands.sort_unstable();
            topology.unique_islands.dedup();
            for &id in &topology.unique_islands {
                g.set_state(
                    id,
                    true,
                    f32::MAX,
                    cfg.extra_substeps,
                    cfg.extra_solver_iterations,
                );
            }
            for &(id, steps, iters) in &topology.extra_budget_bodies {
                request(g, id, steps, iters);
            }
        }
        topology.islands_cached = cacheable;
        self.profile.reused_color_rows = if reuse {
            self.solver.colors.len()
        } else {
            self.solver.colors.update(graph, topology, cacheable)?
        };
        if reuse {
            for &(body_a, body_b, steps, iters) in &topology.extra_budget_joints {
                request(g, body_a, steps, iters);
                request(g, body_b, steps, iters);
            }
            reserve(&mut self.events.broken_joints, topology.breakable_count)?;
        } else {
            let mut breakable = 0;
            topology.extra_budget_joints.clear();
            for (k, l) in s.links.iter().enumerate() {
                let d = l.desc;
                let [a, b] = topology.joints[k].slots;
                if a.set_index >= SET_DISABLED
                    || b.set_index >= SET_DISABLED
                    || (a.body_type() != BodyType::Dynamic && b.body_type() != BodyType::Dynamic)
                {
                    continue;
                }
                if owners(a, b).1 > 0 {
                    breakable += usize::from(d.breakable());
                    if d.extra_substeps != 0 || d.extra_solver_iterations != 0 {
                        topology.extra_budget_joints.push((
                            d.body_a,
                            d.body_b,
                            d.extra_substeps,
                            d.extra_solver_iterations,
                        ));
                        request(g, d.body_a, d.extra_substeps, d.extra_solver_iterations);
                        request(g, d.body_b, d.extra_substeps, d.extra_solver_iterations);
                    }
                }
            }
            topology.breakable_count = breakable;
            reserve(&mut self.events.broken_joints, breakable)?;
        }
        let base_budget = (cfg.extra_substeps, cfg.extra_solver_iterations);
        let kinematics = &mut topology.kinematic_budgets;
        kinematics.clear();
        if topology
            .awake
            .iter()
            .any(|(_, slot)| slot.body_type() == BodyType::Kinematic)
        {
            kinematics.resize(awake_len, base_budget);
            for &(id, steps, iters) in &topology.extra_budget_bodies {
                if let Some(i) = kinematic_index(&s.slots, id.index) {
                    kinematics[i] = (base_budget.0.max(steps), base_budget.1.max(iters));
                }
            }
            for &(a, b, steps, iters) in &topology.extra_budget_joints {
                for id in [a, b] {
                    if let Some(i) = kinematic_index(&s.slots, id.index) {
                        kinematics[i] = (kinematics[i].0.max(steps), kinematics[i].1.max(iters));
                    }
                }
            }
        }
        loop {
            #[cfg(feature = "articulation")]
            if s.trees.any_awake() {
                s.trees.sync_connected_budgets(cfg, g, &s.slots, kinematics);
            }
            let uniform = kinematics.is_empty()
                || (topology.unique_islands.iter().all(|&root| {
                    g.state(root)
                        .is_some_and(|(_, _, x, y)| (x, y) == base_budget)
                }) && kinematics.iter().all(|&budget| budget == base_budget));
            if uniform
                || !sync_kinematic_budgets(s, &topology.contacts, &topology.joints, kinematics, g)
            {
                break;
            }
        }
        if !s.custom.is_empty() {
            let mut blocks = ::core::mem::take(&mut s.custom);
            let result = blocks.prepare(s, graph, g, &topology.kinematic_budgets, dt);
            s.custom = blocks;
            result?;
        }
        let kinematics = &topology.kinematic_budgets;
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
            h.push_u64(awake.len() as u64);
            for (i, b) in awake.iter().enumerate() {
                let (steps, iters) = if let Some(root) = g.island_of(b.id.index) {
                    if labels[i] == NULL_INDEX {
                        let mut first = NULL_INDEX;
                        g.visit_bodies(root, |k| first = first.min(k));
                        g.visit_bodies(root, |k| {
                            if let Some(slot) = s.slots.get(k as usize) {
                                labels[slot.local_index as usize] = first;
                            }
                        });
                    }
                    let (_, _, steps, iters) = g.state(root).ok_or(BAD)?;
                    (steps, iters)
                } else {
                    labels[i] = b.id.index;
                    kinematics[i]
                };
                h.push_u64(b.id.raw());
                h.push_u32(labels[i]);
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
                s.tick + 1,
                DeterminismStage::IslandsAndColoring,
                h.finalize(),
            );
        }
        let awake_len = s.sets.awake_set.sims.len();
        self.solver.budget.resize(awake_len, Budget::default());
        let prep = &mut self.solver.prepared;
        let kinematics = &prep.topology.kinematic_budgets;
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
        let islands = &*g;
        let uniform_budget = if let Some(only_id) = single_island {
            islands.state(only_id).map(|(_, _, x, y)| (x, y))
        } else if cacheable
            && kinematics.is_empty()
            && prep.topology.extra_budget_bodies.is_empty()
            && prep.topology.extra_budget_joints.is_empty()
        {
            Some((cfg.extra_substeps, cfg.extra_solver_iterations))
        } else {
            None
        };
        let any_rot = ::core::sync::atomic::AtomicBool::new(false);
        let any_sample = ::core::sync::atomic::AtomicBool::new(false);
        let max_steps = ::core::sync::atomic::AtomicU32::new(cfg.substeps);
        let uniform_steps = ::core::sync::atomic::AtomicBool::new(true);
        let expected_steps = cfg.substeps + cfg.extra_substeps;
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
                        let b = &sims[i];
                        let slot = awake_slots[i].1;
                        let bits = slot.locked_axes().0;
                        let kinematic = slot.body_type() == BodyType::Kinematic;
                        let (x, y) = if kinematic {
                            kinematics[i]
                        } else {
                            uniform_budget.unwrap_or_else(|| {
                                islands
                                    .island_of(b.id.index)
                                    .and_then(|id| islands.state(id))
                                    .map_or(
                                        (cfg.extra_substeps, cfg.extra_solver_iterations),
                                        |(_, _, x, y)| (x, y),
                                    )
                            })
                        };
                        let steps = x + cfg.substeps;
                        local_max = local_max.max(steps);
                        local_uniform &= steps == expected_steps;
                        let encoded = if kinematic {
                            slot.local_index + 1
                        } else {
                            encode_dynamic_state(slot.local_index)
                        };
                        let rotating = b.rotating_inertia(bits);
                        local_rot |= rotating;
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
                            com: b.com(),
                            inv_mass,
                            inv_i,
                            rotation: b.rotation,
                            encoded_state: encoded,
                            iso_inv_i: if iso_i { inv_i.xx } else { -1.0 },
                            isotropic: iso_i
                                && inv_mass.x == inv_mass.y
                                && inv_mass.y == inv_mass.z,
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
                            bullet: slot.flags() & body_flags::IS_BULLET != 0,
                            rotating,
                        };
                        if let Some((p, q)) = b.target
                            && kinematic
                        {
                            (v.lin_vel, v.ang_vel) = target_velocity(b, p, q, dt);
                        }
                        if !local_sample && steps > 1 && bits & 56 != 56 {
                            let angle = (v.ang_vel.length() + angular.length() * dt) * dt;
                            if angle >= ::core::f32::consts::FRAC_PI_2
                                || b.head.is_some_and(|id| {
                                    let sh = shapes.get(id.index as usize).expect("live proxy");
                                    sample_rotation(sh, b.center, angle, cfg)
                                })
                            {
                                local_sample = true;
                            }
                        }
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
            for (i, b) in sims.iter().enumerate() {
                let slot = awake_slots[i].1;
                let bits = slot.locked_axes().0;
                let kinematic = slot.body_type() == BodyType::Kinematic;
                let (x, y) = if kinematic {
                    kinematics[i]
                } else {
                    uniform_budget.unwrap_or_else(|| {
                        islands
                            .island_of(b.id.index)
                            .and_then(|id| islands.state(id))
                            .map_or(
                                (cfg.extra_substeps, cfg.extra_solver_iterations),
                                |(_, _, x, y)| (x, y),
                            )
                    })
                };
                let steps = x + cfg.substeps;
                let encoded = if kinematic {
                    slot.local_index + 1
                } else {
                    encode_dynamic_state(slot.local_index)
                };
                let rotating = b.rotating_inertia(bits);
                prep.has_rotating |= rotating;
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
                prep.bodies[i] = SlimBody {
                    com: b.com(),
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
                if prep.soft.len() <= steps as usize {
                    prep.soft.resize(steps as usize + 1, None);
                }
                prep.soft[steps as usize].get_or_insert_with(|| contact_softness(cfg, h));
                let angular = inv_i.mul_vec3(b.torque);
                self.solver.budget[i] = Budget {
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
                    bullet: slot.flags() & body_flags::IS_BULLET != 0,
                    rotating,
                };
                let v = &mut s.sets.awake_set.states[i];
                if let Some((p, q)) = b.target
                    && kinematic
                {
                    (v.lin_vel, v.ang_vel) = target_velocity(b, p, q, dt);
                }
                if !local_sample && steps > 1 && bits & 56 != 56 {
                    let angle = (v.ang_vel.length() + angular.length() * dt) * dt;
                    if angle >= ::core::f32::consts::FRAC_PI_2
                        || b.head.is_some_and(|id| {
                            let sh = shapes.get(id.index as usize).expect("live proxy");
                            sample_rotation(sh, b.center, angle, cfg)
                        })
                    {
                        local_sample = true;
                    }
                }
            }
            if local_sample {
                any_sample.store(true, ::core::sync::atomic::Ordering::Relaxed);
            }
        }
        // Retain bounded arcs for ordinary fast rotors too.
        for &id in &s.continuous {
            let slot = s.slot(id)?;
            let v = s.state(slot);
            if slot.body_type() == BodyType::Kinematic {
                tracks.kinematic |= v.lin_vel != Vec3::ZERO || v.ang_vel != Vec3::ZERO;
            } else {
                tracks.bullets = true;
            }
        }
        let sample = tracks.kinematic
            || tracks.bullets
            || any_sample.load(::core::sync::atomic::Ordering::Relaxed);
        if sample {
            for (i, budget) in self.solver.budget.iter().enumerate() {
                let parts = if budget.kinematic {
                    rotation_parts(s.sets.awake_set.states[i].ang_vel.length() * budget.h)?
                } else {
                    1
                };
                tracks.parts.push(parts);
                tracks.offsets.push(tracks.samples.len());
                let count = budget.steps as usize * parts;
                tracks
                    .samples
                    .try_reserve(count)
                    .map_err(|_| PhysicsError::CapacityExceeded)?;
                tracks
                    .samples
                    .resize(tracks.samples.len() + count, (Vec3::ZERO, Quat::IDENTITY));
            }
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
        } = &mut self.solver;
        let ctx = Context {
            #[cfg(feature = "articulation")]
            policy,
            #[cfg(feature = "articulation")]
            layers: &self.layers,
            tracks,
            prepared,
            islands: g,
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
        if !self.s.trees.is_empty() {
            self.s.trees.finish_tick(
                dt,
                self.s.config,
                self.s.gravity,
                &mut self.events,
                &mut self.s.sets.awake_set.states,
            )?;
            self.commit_tree_wakes()?;
        }
        Ok(())
    }
}
