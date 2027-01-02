use super::*;

// Bound each child's arc about the COM, including offset fixtures that
// orbit even when the body has no linear motion.
fn sample_rotation<P: WorldPos3>(
    b: &BodySim3d<P>,
    d: &ShapeDesc3d,
    axis: Vec3,
    angle: f32,
    threshold: f32,
) -> bool {
    angle > 0. && angle * ccd::rotation_radius(b, d, axis) >= threshold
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
        self.solver_started = false;
        let result = self.solve_inner(
            dt,
            scheduler,
            #[cfg(feature = "articulation")]
            policy,
        );
        if result.is_err() {
            // Covers every early return from topology, partitioning, packing,
            // local preparation and the stage executor, including pull steps.
            self.solver.invalidate_colors();
            self.solver.w4.islands.built = false;
            self.solver.w8.islands.built = false;
        }
        result
    }

    fn solve_inner(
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
        let free = s.contacts.pairs.is_empty() && s.links.is_empty() && s.custom.is_empty();
        #[cfg(feature = "articulation")]
        let free = free && s.trees.is_empty();
        // Logging observes the intermediate warm state and canonical colors.
        let direct = free && !cfg.enable_determinism_log;
        let g = &mut self.islands;
        let graph = &mut self.solver.graph;
        let topology = &mut self.solver.prepared.topology;
        // Tree rows reserve colors on a private graph copy. Custom blocks
        // reserve on the live graph, so refresh those colors independently.
        let active_custom = s.custom.has_active(s);
        let cacheable = !active_custom;
        #[cfg(feature = "articulation")]
        let (plan_cacheable, refresh_custom) = {
            // Custom memberships may change even if the rigid graph is the
            // same. Recompute components and color reservations on each such
            // tick and on exit. All custom writers are global, so unchanged
            // ownership still permits reuse of rigid batches and lane proofs.
            let previous =
                ::core::mem::replace(&mut topology.components.scope.custom_colors, active_custom);
            (cacheable || s.trees.any_awake(), previous || active_custom)
        };
        #[cfg(not(feature = "articulation"))]
        let (plan_cacheable, refresh_custom) = (cacheable, active_custom);
        let same_rigids =
            topology.refresh(s, self.broad.persistent_contacts)? && plan_cacheable && !relinked;
        let reuse = same_rigids && !refresh_custom;
        if !reuse && !direct {
            topology
                .components
                .build(s, &topology.groups.edges, &topology.joints)?;
        }
        #[cfg(feature = "articulation")]
        let scope_changed = !direct && topology.components.refresh_tree_scope(s, dt)?;
        #[cfg(not(feature = "articulation"))]
        let scope_changed = false;
        if !same_rigids || scope_changed {
            self.solver.w4.islands.built = false;
            self.solver.w8.islands.built = false;
            self.solver.w4.planned = false;
            self.solver.w8.planned = false;
            self.solver.w4.verified.invalidate();
            self.solver.w8.verified.invalidate();
        }
        self.profile.reused_color_rows = if direct {
            self.solver.colors.invalidate();
            0
        } else if reuse {
            self.solver.colors.len()
        } else {
            self.solver.colors.update(graph, topology, cacheable)?
        };
        if !direct {
            topology.components.reset_requests(cfg);
        }
        let budgets = &mut topology.components.budgets;
        for (i, b) in s.sets.awake_set.sims.iter().enumerate() {
            if let Some(root) = g.island_of(b.id.index) {
                g.set_state(root, true, f32::MAX, 0, 0);
            }
            if !direct && (b.steps != 0 || b.iters != 0) {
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

        topology.valid = plan_cacheable && !direct;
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
                    let edge = &topology.groups.edges[k as usize];
                    for member in topology.groups.members(edge) {
                        let p = &s.contacts.pairs[member.pair];
                        for id in p.shapes {
                            h.push_u64(id.raw());
                        }
                        h.push_u32(p.count as u32);
                    }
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
        // A one-way surface decides eligibility from the starting side.
        // Missing first contact can turn a landing into a pass-through.
        let shell = max_f32(cfg.linear_slop, cfg.speculative_distance);
        tracks.passage_limit = (!s.passage.surfaces.is_empty()).then_some(shell);
        // A reversal can cross the static shell and return to its starting pose.
        // Sampling and final sweep admission must use the same shell width for
        // finite convex/plane static shapes. When every static fixture is
        // concave terrain without contact hooks, keep `body_needs_sweep`
        // at the Box3D `0.25 * width` core threshold (`static_limit = Some(INF)`).
        let has_static = !s.cold.static_set.sims.is_empty() || !s.chunks.entries.is_empty();
        let all_static_concave_terrain = has_static
            && s.ids.planes.is_empty()
            && s.chunks.entries.is_empty()
            && s.cold.static_set.sims.len() <= 32
            && s.cold.static_set.sims.iter().all(|b| {
                let mut cursor = b.head;
                while let Some(id) = cursor {
                    let Some(sh) = s.shapes.get(id.index as usize) else {
                        return false;
                    };
                    cursor = sh.next;
                    let d = sh.data();
                    if d.is_sensor || d.shape.is_empty() {
                        continue;
                    }
                    if d.enable_contact_hooks || !ccd::is_concave_terrain(&d.shape) {
                        return false;
                    }
                }
                true
            });
        tracks.static_limit = if !has_static {
            None
        } else if all_static_concave_terrain {
            Some(f32::INFINITY)
        } else {
            Some(shell)
        };

        let gravity = s.gravity;
        let sims = &s.sets.awake_set.sims;
        let shapes = &s.shapes;
        let awake_slots = &prep.topology.awake;
        let fine_paths =
            !s.sensors.ids.is_empty() || !s.continuous.is_empty() || tracks.passage_limit.is_some();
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
            let (x, y) = if direct {
                (
                    cfg.extra_substeps.max(b.steps),
                    cfg.extra_solver_iterations.max(b.iters),
                )
            } else {
                requests.get(i)
            };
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
                initial_travel_sq: (v.lin_vel * dt).length_squared(),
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
            if budget_out.multipart() {
                budget_out.sample = true;
                *sample = true;
            } else if steps > 1 {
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
                    // Acceleration and damping bend translation and spin away from the
                    // single constant-twist chord. Ordinary constant-spin tumbling is
                    // already represented exactly by one constant-twist sweep unless
                    // sensors, one-way surfaces, torque/damping reversals, or gyroscopic
                    // precession require finer substep tracks.
                    let linear_accel =
                        budget_out.linear.length() + v.lin_vel.length() * b.linear_damping;
                    let arc = linear_accel * (0.25 * dt * dt);
                    let precesses = budget_out.precesses();
                    // Bound Euler gyroscopic precession directly from |I^-1 (w x I w)|
                    // rather than treating all spin of anisotropic bodies as curved precession.
                    let gyro_accel = if precesses && v.ang_vel != Vec3::ZERO {
                        if bits & 56 == 0 {
                            let w_local = b.rotation.inv_rotate(v.ang_vel);
                            let iw = b.inertia.mul_vec3(w_local);
                            local_inv_i.mul_vec3(w_local.cross(iw)).length()
                        } else {
                            let m = SymMat3::rotate_sym(Mat3::from_quat(b.rotation), b.inertia);
                            inv_i
                                .mul_vec3(v.ang_vel.cross(m.mul_vec3(v.ang_vel)))
                                .length()
                        }
                    } else {
                        0.
                    };
                    let angular_accel =
                        angular.length() + v.ang_vel.length() * b.angular_damping + gyro_accel;
                    let angular_arc = angular_accel * (0.25 * dt * dt);
                    let mut sample = angle >= ::core::f32::consts::FRAC_PI_2;
                    if !sample && (angle != 0. || arc != 0. || angular_arc != 0.) {
                        let rot_axis = if free && gyro_accel == 0. && b.torque == Vec3::ZERO {
                            v.ang_vel
                        } else {
                            Vec3::ZERO
                        };
                        let mut cursor = b.head;
                        while let Some(id) = cursor {
                            let sh = shapes.get(id.index as usize).expect("live proxy");
                            cursor = sh.next;
                            let d = sh.data();
                            if d.is_sensor || d.shape.is_empty() {
                                continue;
                            }
                            let base_threshold = if fine_paths {
                                ccd::path_threshold(&d.shape, cfg)
                            } else {
                                ccd::sweep_threshold(&d.shape)
                            };
                            let static_threshold = tracks
                                .static_limit
                                .map_or(base_threshold, |limit| min_f32(base_threshold, limit));
                            if (arc != 0. && arc >= static_threshold)
                                || (angular_arc != 0.
                                    && sample_rotation(
                                        b,
                                        d,
                                        Vec3::ZERO,
                                        angular_arc,
                                        static_threshold,
                                    ))
                                || sample_rotation(b, d, rot_axis, angle, base_threshold)
                            {
                                sample = true;
                                break;
                            }
                        }
                    }
                    sample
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
        // In a free solve no row can change velocity between increments. Only
        // collapse translation with no acceleration, damping, spin or torque.
        // Keep all other bullet targets on their original solver grid.
        let need_tracks = tracks.bullets
            || any_kin_sample
            || any_sample.load(::core::sync::atomic::Ordering::Relaxed);
        if need_tracks {
            reserve(&mut tracks.parts, self.solver.budget.len())?;
            reserve(&mut tracks.offsets, self.solver.budget.len())?;
            let mut total_samples = 0usize;
            for (i, budget) in self.solver.budget.iter_mut().enumerate() {
                if tracks.bullets {
                    let v = &s.sets.awake_set.states[i];
                    if budget.kinematic {
                        budget.sample = v.ang_vel.length() * dt >= ::core::f32::consts::FRAC_PI_2;
                    } else if !free || budget.bounded_linear(v.lin_vel) != v.lin_vel {
                        budget.sample = true;
                    }
                } else if budget.kinematic {
                    budget.sample = s.sets.awake_set.states[i].ang_vel.length() * dt
                        >= ::core::f32::consts::FRAC_PI_2;
                }
                let parts = if !budget.sample {
                    0
                } else if budget.kinematic {
                    rotation_parts(s.sets.awake_set.states[i].ang_vel.length() * budget.h)?
                } else if budget.multipart() {
                    // Unrepresentable actual turns are quarantined at integration.
                    let cap = if free && !budget.precesses() && budget.torque == Vec3::ZERO {
                        min_f32(
                            budget.angular_cap(),
                            s.sets.awake_set.states[i].ang_vel.length(),
                        )
                    } else {
                        budget.angular_cap()
                    };
                    rotation_parts(cap * budget.h).unwrap_or(4096)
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
            if total_samples == 0 {
                tracks.parts.clear();
                tracks.offsets.clear();
            }
            reserve(&mut tracks.samples, total_samples)?;
            tracks
                .samples
                .resize(total_samples, (Vec3::ZERO, Quat::IDENTITY));
        }
        if direct {
            self.profile.overflow = 0;
            self.profile.island_groups = self
                .solver
                .budget
                .iter()
                .filter(|b| !b.kinematic)
                .count()
                .div_ceil(MAX_ISLAND_GROUP_BODIES);
            self.profile.mark(3);
            let awake = &mut s.sets.awake_set;
            let read = &mut self.solver.read;
            read.clear();
            read.resize(awake_len + 1, Default::default());
            self.profile.mark(4);
            self.solver_started = true;
            // Fuse the empty graph's substeps per body. Sampled paths own
            // variable-length slices, so keep their publication in dense order.
            if tracks.samples.is_empty() {
                for_each_dense_indexed(
                    &mut awake.states,
                    &mut self.solver.budget,
                    &mut read[1..],
                    TaskKind::SolverGang,
                    scheduler,
                    |_, states, budgets, mirror| {
                        for ((v, r), out) in states.iter_mut().zip(budgets).zip(mirror) {
                            r.integrate_free(v, out, |_, _| {});
                        }
                    },
                )?;
            } else {
                for (i, (v, r)) in awake
                    .states
                    .iter_mut()
                    .zip(&mut self.solver.budget)
                    .enumerate()
                {
                    let h = r.h;
                    r.integrate_free(v, &mut read[i + 1], |step, v| tracks.record(i, step, v, h));
                }
            }
            self.profile.mark(5);
            self.profile.mark(6);
            return Ok(());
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
        let multipart = tracks
            .parts
            .iter()
            .zip(&*budget)
            .any(|(&parts, b)| parts > 1 && !b.kinematic);
        let ctx = Context {
            started: &mut self.solver_started,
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
            run_with_tracks(ctx, level, w8, multipart)
        } else {
            run_with_tracks(ctx, level, w4, multipart)
        };
        #[cfg(not(all(target_arch = "x86_64", target_feature = "sse2")))]
        let result = {
            let _ = w8;
            run_with_tracks(ctx, level, w4, multipart)
        };
        result?;
        self.commit_breakage()?;
        #[cfg(feature = "articulation")]
        self.commit_tree_wakes()?;
        Ok(())
    }
}

// Local islands store exactly one pose per solver increment. Route ticks
// requiring intermediate dynamic poses through the global stages, whose
// record callback sees the actual post-constraint velocity before Relax.
fn run_with_tracks<P: WorldPos3, const W: usize>(
    ctx: Context<'_, P>,
    level: SimdLevel,
    pack: &mut Pack<W>,
    multipart: bool,
) -> Res
where
    Width<W>: LaneDispatch<W>,
{
    if !multipart {
        return ctx.run(level, pack);
    }
    pack.islands.count = 0;
    pack.islands.global_count = ctx.budget.len();
    pack.islands.large = false;
    pack.islands.built = true;
    pack.planned = false;
    pack.verified.invalidate();
    let result = ctx.run(level, pack);
    pack.islands.built = false;
    pack.planned = false;
    pack.verified.invalidate();
    result
}

impl Budget {
    fn integrate_free(
        &mut self,
        v: &mut BodyState3d,
        mirror: &mut BodyState3d,
        mut record: impl FnMut(u32, &BodyState3d),
    ) {
        for step in 0..self.steps {
            if !self.kinematic {
                self.integrate_velocity(v);
                if step + 1 == self.steps {
                    mirror.lin_vel = v.lin_vel;
                    mirror.ang_vel = v.ang_vel;
                }
            }
            if step == 0 && invalid_state(v) {
                quarantine(v);
            }
            if self.integrate_position(v) && self.rotating && !self.kinematic {
                self.refresh_inertia(v, step + 1);
            }
            if self.sample {
                record(step, v);
            }
        }
        self.finish_motion(v);
    }
}

impl Tracks {
    pub(super) fn record(&mut self, i: usize, step: u32, v: &BodyState3d, h: f32) {
        let offset = self.offsets[i];
        let parts = self.parts[i];
        let end = offset + (step as usize + 1) * parts;
        if parts > 1 {
            let (p, q) = if step == 0 {
                (Vec3::ZERO, Quat::IDENTITY)
            } else {
                self.samples[end - parts - 1]
            };
            let angle = v.ang_vel.length() * h;
            let axis = v.ang_vel.normalize_or_zero();
            for j in 1..parts {
                let u = j as f32 / parts as f32;
                let rot = (Quat::from_axis_angle(axis, angle * u) * q).normalize();
                self.samples[end - parts + j - 1] = (p + (v.delta_pos - p) * u, rot);
            }
        }
        self.samples[end - 1] = (v.delta_pos, v.delta_rot);
    }
}
