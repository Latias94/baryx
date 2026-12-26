use super::*;

pub(super) fn extent<P: WorldPos3>(b: &BodySim3d<P>, d: &ShapeDesc3d) -> f32 {
    if d.is_sensor || matches!(d.shape.baked(), Shape3d::HalfSpace(_)) || d.shape.is_empty() {
        return 0.;
    }
    let a = d.shape.compute_aabb(d.local_transform);
    (a.max - b.center)
        .abs()
        .max((a.min - b.center).abs())
        .length()
}
pub(super) fn finish_body<P: WorldPos3>(
    b: BodySim3d<P>,
    mut v: BodyState3d,
    slot: BodySlot,
    c: SolverConfig,
    dt: f32,
    extent: f32,
) -> (BodySim3d<P>, BodyState3d, Vec3, bool) {
    let mut quarantined = false;
    let (p, q) = b.integrated_pose(v);
    let mut sim = b;
    if v.flags == 0
        && valid_pos(p)
        && q.is_finite()
        && v.ang_vel.is_finite()
        && v.lin_vel.is_finite()
    {
        sim.position = p;
        sim.rotation = q;
        v.finish_velocities(slot.locked_axes().0);
    } else {
        quarantined = true;
        sim.target = None;
        v = Default::default();
    }
    if let Some((p, q)) = sim.target.take()
        && slot.body_type() == BodyType::Kinematic
    {
        sim.position = p;
        sim.rotation = q;
        v = Default::default();
    }
    sim.clear_forces();
    let movement = sim.position.sub_to_f32(b.position);
    let turn = 2. * Vec3::new(v.delta_rot.x, v.delta_rot.y, v.delta_rot.z).length();
    let drift = v.delta_pos.length() + turn * extent;
    v.delta_pos = Vec3::ZERO;
    v.delta_rot = Quat::IDENTITY;
    if c.enable_sleeping
        && slot.body_type() == BodyType::Dynamic
        && slot.flags() & body_flags::ENABLE_SLEEP != 0
        && drift <= 2. * dt * c.sleep_linear_threshold
        && v.lin_vel.length() + v.ang_vel.length() * extent <= c.sleep_linear_threshold
        && v.ang_vel.length_squared() <= c.sleep_angular_threshold * c.sleep_angular_threshold
    {
        sim.sleep += dt;
    } else {
        sim.sleep = 0.0;
    }
    (sim, v, movement, quarantined)
}

impl<P: WorldPos3> World3dCore<P> {
    // Prescribed endpoints synchronize integration budgets but never join
    // independent stacks for sleeping. Reuse the graph's node storage.
    pub(in crate::world) fn sleep_components(&mut self) -> Res {
        let g = &mut self.broad.sleep_graph;
        for i in self.broad.sleep_nodes.drain(..) {
            g.remove_body(i);
        }
        for b in &self.s.sets.awake_set.sims {
            if self.s.slot(b.id)?.body_type() == BodyType::Dynamic {
                let root = g.try_add_body(b.id.index, true)?;
                g.set_state(root, true, f32::MAX, 0, 0);
                self.broad.sleep_nodes.push(b.id.index);
            }
        }
        for p in self.s.contacts.live_pairs().filter(|p| p.sensor.is_none()) {
            g.link_bodies(p.bodies[0].index, p.bodies[1].index);
        }
        for j in &self.s.links {
            g.link_bodies(j.desc.body_a.index, j.desc.body_b.index);
        }
        for (a, b) in self.s.custom.edges(&self.s) {
            g.link_bodies(a, b);
        }
        Ok(())
    }
    pub(in crate::world) fn finalize(
        &mut self,
        dt: f32,
        filter: &dyn PureParallelContactFilter,
        scheduler: &dyn TaskScheduler,
        hooks: Option<&dyn PhysicsHooks3d>,
    ) -> Res {
        let c = self.s.config;
        self.broad.sleep.clear();
        let staged = self.stage_sweeps(filter, scheduler, hooks)?;
        let awake = &mut self.s.sets.awake_set;
        let slots = &self.s.slots;
        let shapes = &self.s.shapes;
        let proxies = &self.proxies_by_shape;
        let output = &mut self.finalized;
        output.resize(awake.sims.len(), None);
        for_each_dense_range(
            &mut awake.sims,
            &mut awake.states,
            output,
            scheduler,
            |sims, states, results| {
                for ((sim, v), result) in sims.iter_mut().zip(states).zip(results) {
                    *result = None;
                    let Some(slot) = slots.get(sim.id.index as usize).copied() else {
                        continue;
                    };
                    let Some(sh) = sim.head.and_then(|id| shapes.get(id.index as usize)) else {
                        continue;
                    };
                    let Some(proxy) = proxies[sh.id.index as usize] else {
                        continue;
                    };
                    if sh.next.is_some() {
                        continue;
                    }
                    let d = sh.data();
                    if !staged
                        && slot.body_type() == BodyType::Dynamic
                        && !d.is_sensor
                        && !self.solver.path(slot.local_index as usize).is_empty()
                    {
                        // The endpoints alone cannot bound a sampled arc, even
                        // when a full turn returns to the original orientation.
                        continue;
                    }
                    if !staged
                        && slot.body_type() == BodyType::Dynamic
                        && (v.delta_pos != Vec3::ZERO || v.delta_rot != Quat::IDENTITY)
                        && !d.is_sensor
                    {
                        if slot.flags() & body_flags::IS_BULLET != 0 {
                            continue;
                        }
                        let dist_sq = v.delta_pos.length_squared();
                        let centered_sphere = matches!(
                            d.shape.baked(),
                            Shape3d::Sphere(s) if s.center == Vec3::ZERO && d.local_transform.p == sim.center
                        );
                        let tip_travel = if v.delta_rot != Quat::IDENTITY && !centered_sphere {
                            let sin_half =
                                Vec3::new(v.delta_rot.x, v.delta_rot.y, v.delta_rot.z).length();
                            let angle_bound = max_f32(
                                ::core::f32::consts::PI * sin_half,
                                v.ang_vel.length() * dt,
                            );
                            if angle_bound >= 0.25 {
                                continue;
                            }
                            angle_bound * extent(sim, d)
                        } else {
                            0.0
                        };
                        let travel = if tip_travel > 0.0 {
                            sqrt_f32(dist_sq) + tip_travel
                        } else {
                            0.0
                        };
                        let threshold = ccd::sweep_threshold(&d.shape, c);
                        if dist_sq >= threshold * threshold || travel >= threshold {
                            continue;
                        }
                    }
                    let (next, state, movement, quarantined) =
                        finish_body(*sim, *v, slot, c, dt, extent(sim, d));
                    let bounds = proxy_bounds(&next, d, c.speculative_distance);
                    if bounds.min.is_finite()
                        && bounds.max.is_finite()
                        && bounds.intersects(bounds)
                        && movement.is_finite()
                        && valid_pos(next.com())
                    {
                        *result = Some(Finalized {
                            sim: next,
                            state,
                            single: Some((proxy, bounds)),
                            movement,
                            quarantined,
                        });
                    }
                }
            },
        )?;
        // Complete CCD and validate every compound before publishing any pose.
        for i in 0..self.finalized.len() {
            if self.finalized[i].is_some() {
                continue;
            }
            let b = self.s.sets.awake_set.sims[i];
            let mut v = self.s.sets.awake_set.states[i];
            let slot = self.s.slot(b.id)?;
            if !staged && slot.body_type() == BodyType::Dynamic {
                self.sweep(&b, &mut v, filter, hooks)?;
            }
            let (mut sim, mut state, mut movement, mut quarantined) =
                finish_body(b, v, slot, c, dt, {
                    let mut e = 0.;
                    let mut cursor = b.head;
                    while let Some(id) = cursor {
                        let sh = self.s.shape(id)?;
                        cursor = sh.next;
                        e = max_f32(e, extent(&b, sh.data()));
                    }
                    e
                });
            if !movement.is_finite()
                || self
                    .validate_pose(&sim, sim.position, sim.rotation)
                    .is_err()
            {
                sim = b;
                sim.target = None;
                sim.clear_forces();
                state = BodyState3d::default();
                movement = Vec3::ZERO;
                quarantined = true;
            }
            self.finalized[i] = Some(Finalized {
                sim,
                state,
                single: None,
                movement,
                quarantined,
            });
        }
        self.sensor_sweeps(filter, staged)?;
        // Relax has accumulated the predicted substep motion. Apply only
        // the residual from that prediction to the final CCD pose, once per
        // endpoint, before replacing the tick-start sims.
        for link in &mut self.s.links {
            if !matches!(
                link.desc.kind,
                JointKind3d::Gear(_) | JointKind3d::RackAndPinion(_)
            ) {
                continue;
            }
            for id in [link.desc.body_a, link.desc.body_b] {
                let slot = self.s.slots.get(id.index as usize).ok_or(BAD)?;
                if slot.set_index != SET_AWAKE || slot.body_type() != BodyType::Dynamic {
                    continue;
                }
                let i = slot.local_index as usize;
                let awake = &self.s.sets.awake_set;
                let predicted = if staged {
                    self.broad.ccd.predicted(i)
                } else {
                    awake.states[i]
                };
                let mut before = awake.sims[i];
                (before.position, before.rotation) = before.integrated_pose(predicted);
                let actual = self.finalized[i].ok_or(BAD)?.sim;
                if before.position != actual.position || before.rotation != actual.rotation {
                    link.adjust_phase(
                        id == link.desc.body_a,
                        before.rotation,
                        actual.rotation,
                        actual.com().sub_to_f32(before.com()),
                    );
                }
            }
        }
        if c.enable_sleeping {
            self.sleep_components()?;
        }
        // Publish in awake index order. Mark dirty before any fallible proxy write.
        let mut dirty = self.dirty;
        self.dirty = true;
        for i in 0..self.finalized.len() {
            let Finalized {
                mut sim,
                state,
                single,
                movement,
                quarantined,
            } = self.finalized[i].ok_or(BAD)?;
            if let Some((proxy, bounds)) = single {
                dirty |= self.awake.try_update_proxy(proxy, bounds, movement)?;
            } else {
                let mut next = sim.head;
                while let Some(id) = next {
                    let sh = self.s.shape(id)?;
                    next = sh.next;
                    if sh.data().shape.is_empty() {
                        continue;
                    }
                    dirty |= self.awake.try_update_proxy(
                        self.proxies_by_shape[sh.id.index as usize].ok_or(BAD)?,
                        proxy_bounds(&sim, sh.data(), c.speculative_distance),
                        movement,
                    )?;
                }
            }
            if sim.sleep > 0. && self.solver.prevents_sleep(i, state.lin_vel) {
                sim.sleep = 0.;
            }
            self.s.sets.awake_set.sims[i] = sim;
            self.s.sets.awake_set.states[i] = state;
            if quarantined {
                self.events.quarantined.push(QuarantineEvent {
                    body_id: sim.id,
                    reason: PhysicsError::NonFinite,
                });
            }
            if c.enable_sleeping
                && let Some(root) = self.broad.sleep_graph.island_of(sim.id.index)
            {
                let (_, time, steps, iters) = self.broad.sleep_graph.state(root).ok_or(BAD)?;
                self.broad.sleep_graph.set_state(
                    root,
                    true,
                    min_f32(time, sim.sleep),
                    steps,
                    iters,
                );
                if sim.sleep > 0.0 && sim.sleep >= c.sleep_time_threshold {
                    self.broad.sleep.push(root);
                }
            }
        }
        self.dirty = dirty;
        if c.enable_sleeping {
            for k in 0..self.s.links.len() {
                let d = self.s.links[k].desc;
                let sa = self.s.slot(d.body_a)?;
                let sb = self.s.slot(d.body_b)?;
                if sa.set_index >= SET_DISABLED || sb.set_index >= SET_DISABLED {
                    continue;
                }
                let a = self.s.sim(sa);
                let b = self.s.sim(sb);
                if d.prevents_sleep(
                    a,
                    b,
                    self.s.links[k].cache.phase,
                    c.linear_slop,
                    &self.s.paths,
                ) {
                    for slot in [sa, sb] {
                        if slot.set_index != SET_AWAKE {
                            continue;
                        }
                        let sim = self.s.sim_mut(slot);
                        sim.sleep = 0.;
                        if let Some(id) = self.broad.sleep_graph.island_of(sim.id.index)
                            && let Some((_, _, x, y)) = self.broad.sleep_graph.state(id)
                        {
                            self.broad.sleep_graph.set_state(id, true, 0., x, y);
                        }
                    }
                }
            }
        }
        for body in self.s.custom.sleep_preventing_bodies().chain(
            self.events
                .broken_joints
                .iter()
                .flat_map(|e| [e.body_a, e.body_b]),
        ) {
            if let Some(id) = self.broad.sleep_graph.island_of(body.index)
                && let Some((_, _, x, y)) = self.broad.sleep_graph.state(id)
            {
                self.broad.sleep_graph.set_state(id, true, 0., x, y);
            }
        }
        self.broad.sleep.sort_unstable();
        self.broad.sleep.dedup();

        let islands = &self.broad.sleep_graph;
        self.broad.sleep.retain(|&root| {
            islands
                .state(root)
                .is_some_and(|(_, t, _, _)| t > 0.0 && t >= c.sleep_time_threshold)
        });
        if !self.broad.sleep.is_empty() {
            // Only newly parked islands generate a transition. A soft pose
            // correction can also stage a body that was already asleep.
            for record in &mut self.staging {
                if let Some(root) = self.broad.sleep_graph.island_of(record.body_id.index)
                    && self.broad.sleep.binary_search(&root).is_ok()
                {
                    record.went_to_sleep = true;
                }
            }
            self.freeze_ready()?;
        }
        if self.broad.contact_index.used_by_edits {
            self.broad
                .contact_index
                .update(&self.s.contacts.pairs, self.s.slots.len());
        }
        Ok(())
    }
    // A body can accumulate at most dt of quiet time. Reserve writes for
    // every possible migration and swap-remove tail before integrating.
    // Bodies woken during detection already have private pages.
    pub(in crate::world) fn preflight_sleep(&mut self, dt: f32) -> Res {
        let cfg = self.s.config;
        if self.limits.is_none() || !cfg.enable_sleeping {
            return Ok(());
        }
        let count = self.s.sets.awake_set.sims.len();
        let mut eligible = 0;
        for i in 0..count {
            let b = &self.s.sets.awake_set.sims[i];
            if b.sleep + dt < cfg.sleep_time_threshold {
                continue;
            }
            let slot = self.s.slot(b.id)?;
            if slot.body_type() == BodyType::Dynamic && slot.flags() & body_flags::ENABLE_SLEEP != 0
            {
                self.preflight_body(b.id)?;
                eligible += 1;
            }
        }
        for i in count - eligible..count {
            self.slot_mut(self.s.sets.awake_set.sims[i].id.index)?;
        }
        Ok(())
    }
    // Partition constraints once even if thousands of independent stacks
    // fall asleep together. Island graph node IDs are allocation-local, so
    // assign sleeping set IDs in order of the lowest member handle.
    pub(in crate::world) fn freeze_ready(&mut self) -> Res {
        self.solver.invalidate_plan();
        let graph = &self.broad.sleep_graph;
        let members = &mut self.broad.members;
        members.clear();
        members.resize(self.s.sets.awake_set.sims.len(), NULL_INDEX);
        let jobs = &mut self.pools.freezing;
        jobs.clear();
        for &root in &self.broad.sleep {
            let mut slab = self.pools.sleep.pop().unwrap_or_default();
            let dst = Arc::get_mut(&mut slab).ok_or(BAD)?;
            dst.bodies.clear();
            dst.joints.clear();
            dst.contacts.clear();
            graph.visit_bodies(root, |i| {
                if let Some(s) = self.s.slots.get(i as usize) {
                    dst.bodies.push(*self.s.sim(*s));
                    members[s.local_index as usize] = jobs.len() as u32;
                }
            });
            dst.bodies.sort_unstable_by_key(|b| b.id);
            jobs.push(slab);
        }
        let job = |id: BodyId| {
            let s = self.s.slots.get(id.index as usize)?;
            if s.set_index != SET_AWAKE {
                return None;
            }
            let i = members[s.local_index as usize];
            (i != NULL_INDEX).then_some(i as usize)
        };
        let retained = &mut self.broad.next;
        retained.clear();
        let contacts = &mut self.s.contacts;
        for &p in contacts.live_pairs() {
            let w = contacts.warm(&p);
            if let Some(i) = p.bodies.into_iter().find_map(job) {
                Arc::get_mut(&mut jobs[i]).ok_or(BAD)?.contacts.add(p, w);
            } else {
                retained.add(p, w);
            }
        }
        ::core::mem::swap(contacts, retained);
        self.broad.contact_index.reset();
        self.s.links.retain(|j| {
            if let Some(i) = job(j.desc.body_a).or_else(|| job(j.desc.body_b))
                && let Some(dst) = Arc::get_mut(&mut jobs[i])
            {
                dst.joints.push(*j);
                false
            } else {
                true
            }
        });
        jobs.sort_unstable_by_key(|s| ::core::cmp::Reverse(s.bodies[0].id));
        while let Some(slab) = self.pools.freezing.pop() {
            self.install_slab(slab)?;
        }
        Ok(())
    }
    pub(in crate::world) fn freeze_single(&mut self, id: BodyId) -> Res {
        self.solver.invalidate_plan();
        let mut slab = self.pools.sleep.pop().unwrap_or_default();
        let dst = Arc::get_mut(&mut slab).ok_or(BAD)?;
        dst.bodies.clear();
        dst.contacts.clear();
        dst.joints.clear();
        dst.bodies.push(*self.s.sim(self.s.slot(id)?));
        self.install_slab(slab)
    }
    fn install_slab(&mut self, slab: Arc<SleepingIslandSlab3d<P>>) -> Res {
        self.index_slab(&slab, true);
        members_for_slab(&slab, &mut self.broad.members);
        for b in &slab.bodies {
            let s = self.s.slot(b.id)?;
            self.forget(b.id.index, None);
            self.proxies(s, false)?;
            self.take(s)?;
        }
        self.s.sets.prepare_sleeping_write(&mut self.pools.roots);
        let set = self.s.sets.alloc_sleeping_set(slab);
        for k in 0..self.broad.members.len() {
            let s = self.slot_mut(self.broad.members[k])?;
            s.set_index = set;
            s.local_index = k as u32;
            let s = *s;
            self.proxies(s, true)?;
        }
        Ok(())
    }
}

pub(super) fn members_for_slab<P>(slab: &SleepingIslandSlab3d<P>, members: &mut Vec<u32>) {
    members.clear();
    members.extend(slab.bodies.iter().map(|b| b.id.index));
}
