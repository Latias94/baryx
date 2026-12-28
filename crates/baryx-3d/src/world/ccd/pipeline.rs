use super::*;

impl<P: WorldPos3> World3dCore<P> {
    // The discrete table owns endpoint overlaps. Only publish complete passes
    // through a sensor on the open interval preceding the first solid impact.
    pub(in crate::world) fn sensor_sweeps(
        &mut self,
        filter: &dyn PureParallelContactFilter,
        staged: bool,
    ) -> Res {
        // A hook can turn either endpoint into the canonical sensor. Ignore
        // provisional casts beyond a solid stop and leave endpoint overlaps
        // to the discrete table. publish_passes orders and deduplicates hits.
        for &(time, e) in &self.broad.hook_cache.swept_sensors {
            if self
                .s
                .sensors
                .prev
                .binary_search_by_key(&sensors::key(&e), sensors::key)
                .is_ok()
            {
                continue;
            }
            let endpoint = |id| -> Res<_> {
                let slot = self.s.slot(id)?;
                if slot.set_index == SET_AWAKE {
                    let index = slot.local_index as usize;
                    Ok((
                        &self.finalized[index].as_ref().ok_or(BAD)?.sim,
                        self.broad.ccd.solid_time[index],
                    ))
                } else {
                    Ok((self.s.sim(slot), 1.))
                }
            };
            let (a, ta) = endpoint(e.sensor_body)?;
            let (b, tb) = endpoint(e.visitor_body)?;
            if time >= min_f32(ta, tb) {
                continue;
            }
            let da = self.s.shape(e.sensor_shape)?.data();
            let db = self.s.shape(e.visitor_shape)?.data();
            let origin = instance(a, da);
            if !geom::overlap_shape_3d(
                &da.shape,
                relative_instance(a, da, origin),
                &db.shape,
                relative_instance(b, db, origin),
                self.s.config.simd_mode,
            ) {
                self.s.sensors.passes.push((time, e));
            }
        }
        if self.s.sensors.ids.is_empty() {
            return Ok(());
        }
        let mode = self.s.config.simd_mode;
        let limit = self.limits.map_or(baryx_core::MAX_DENSE_SLOTS, |v| v.2);
        let moving = &mut self.broad.ccd.moving_sensors;
        moving.clear();
        // A visitor can cross a sensor that starts and ends outside its own
        // swept box. Index the complete sensor paths, including target rotations.
        for (i, b) in self.s.sets.awake_set.sims.iter().enumerate() {
            let mut next = b.head;
            while let Some(id) = next {
                let sh = self.s.shape(id)?;
                next = sh.next;
                let d = sh.data();
                if !d.is_sensor || d.shape.is_empty() {
                    continue;
                }
                let v = if staged {
                    self.broad.ccd.states[i]
                } else {
                    self.s.sets.awake_set.states[i]
                };
                let end = [(v.delta_pos, v.delta_rot)];
                let path = self.solver.path(i);
                let path = if path.is_empty() { &end[..] } else { path };
                let q = b.rotation * d.local_transform.q;
                let arm = b.rotation.rotate(d.local_transform.p - b.center);
                let area = d.shape.compute_aabb(Transform3 { p: Vec3::ZERO, q });
                let swept = swept_shape(&d.shape, q, arm, area, path);
                let bounds = Aabb3::from_f64_offset(swept.bounds, instance(b, d));
                if bounds.min.is_finite() && bounds.max.is_finite() {
                    moving.push(Bvh4Leaf3d {
                        bounds,
                        leaf_id: id.index,
                        tie_key: id.raw(),
                        filter: d.filter,
                    });
                }
            }
        }
        let tree = &mut self.broad.ccd.sensor_tree;
        if moving.len() > LINEAR_TARGETS {
            tree.try_rebuild_sah_with_scratch(moving, &mut self.broad.ccd.sensor_build)?;
        }
        let candidates = &mut self.broad.ccd.sensor_candidates;
        for (i, b) in self.s.sets.awake_set.sims.iter().enumerate() {
            let slot = self.s.slot(b.id)?;

            let v = if staged {
                self.broad.ccd.states[i]
            } else {
                self.s.state(slot)
            };
            let path = self.solver.path(i);
            let cutoff = self.broad.ccd.solid_time[i];
            if cutoff <= 0. || v.flags != 0 {
                continue;
            }
            let mut cursor = b.head;
            while let Some(id) = cursor {
                let a = self.s.shapes.get(id.index as usize).ok_or(BAD)?;
                cursor = a.next;
                let da = a.data();
                if da.shape.is_concave() || da.shape.is_empty() {
                    continue;
                }
                let arm = b.rotation.rotate(da.local_transform.p - b.center);
                let origin = instance(b, da);
                let base = b.rotation * da.local_transform.q;
                let initial = Transform3 {
                    p: Vec3::ZERO,
                    q: base,
                };
                let bounds = da.shape.compute_aabb(initial);
                let end = [(v.delta_pos, v.delta_rot)];
                let path = if path.is_empty() { &end[..] } else { path };
                let swept = swept_shape(&da.shape, base, arm, bounds, path);
                let scan_static = da.is_sensor
                    || slot.flags() & body_flags::IS_BULLET != 0
                    || swept.travel >= sweep_threshold(&da.shape, self.s.config);
                if !scan_static && moving.is_empty() {
                    continue;
                }
                let area = Aabb3::from_f64_offset(swept.bounds, origin);
                candidates.clear();
                if scan_static {
                    let mut add = |i| {
                        let sh = self.s.by_index(i);
                        if sh.data().is_sensor || da.is_sensor {
                            candidates.push(sh.id);
                        }
                    };
                    for tree in [&self.layers.sleeping, &self.layers.static_tree] {
                        tree.committed()
                            .query_aabb_with(area, da.filter, mode, &mut add);
                    }
                    if da.is_sensor {
                        self.s.chunks.visit(area, da.filter, mode, &mut add);
                        self.layers
                            .awake
                            .committed()
                            .query_aabb_with(area, da.filter, mode, &mut add);
                    }
                    for plane in &self.s.ids.planes {
                        add(plane.index);
                    }
                }
                if moving.len() > LINEAR_TARGETS {
                    tree.query_aabb_with(area, da.filter, mode, |i| {
                        candidates.push(self.s.by_index(i).id)
                    });
                } else {
                    for leaf in moving.iter() {
                        if leaf.filter.matches(da.filter) && leaf.bounds.intersects(area) {
                            candidates.push(self.s.by_index(leaf.leaf_id).id);
                        }
                    }
                }
                candidates.sort_unstable();
                candidates.dedup();
                for &other in candidates.iter() {
                    let sh = self.s.shape(other)?;
                    let ds = sh.data();
                    let ss = self.s.slot(sh.owner)?;
                    // The moving visitor handles awake solid vs awake sensor.
                    if da.is_sensor
                        && ss.set_index == SET_AWAKE
                        && !ds.shape.is_concave()
                        && (!ds.is_sensor || id.index > other.index)
                    {
                        continue;
                    }
                    let (sensor, visitor) =
                        if da.is_sensor && (!ds.is_sensor || id.index < other.index) {
                            (a, sh)
                        } else {
                            (sh, a)
                        };
                    if sh.owner == b.id
                        || ss.set_index == SET_DISABLED
                        || !da.filter.matches(ds.filter)
                        || self.s.ignored.contains(b.id, sh.owner)
                        || self
                            .broad
                            .suppressed
                            .binary_search(&sorted(b.id, sh.owner))
                            .is_ok()
                        || self
                            .s
                            .sensors
                            .prev
                            .binary_search_by_key(&(sensor.id, visitor.id), sensors::key)
                            .is_ok()
                    {
                        continue;
                    }
                    if ss.set_index != SET_AWAKE
                        && !matches!(ds.shape.baked(), Shape3d::HalfSpace(_))
                        && !area.intersects(self.s.bounds(sh))
                    {
                        continue;
                    }
                    let (x, y) = if id < other { (a, sh) } else { (sh, a) };
                    if !filter.should_collide(
                        x.id,
                        x.owner,
                        x.data().user_data,
                        y.id,
                        y.owner,
                        y.data().user_data,
                    ) {
                        continue;
                    }
                    let target = self.s.sim(ss);
                    let tb = relative_instance(target, ds, origin);
                    let final_target = if ss.set_index == SET_AWAKE {
                        &self.finalized[ss.local_index as usize]
                            .as_ref()
                            .ok_or(BAD)?
                            .sim
                    } else {
                        target
                    };
                    let final_source = &self.finalized[i].as_ref().ok_or(BAD)?.sim;
                    if geom::overlap_shape_3d(
                        &da.shape,
                        relative_instance(final_source, da, origin),
                        &ds.shape,
                        relative_instance(final_target, ds, origin),
                        mode,
                    ) {
                        continue;
                    }
                    let other_arm = target.rotation.rotate(ds.local_transform.p - target.center);
                    let delta = final_target.com_delta(target);
                    let spin = final_target.rotation * target.rotation.conjugate();
                    let target_path = if ss.set_index == SET_AWAKE
                        && self.broad.ccd.solid_time[ss.local_index as usize] >= 1.
                    {
                        self.solver.path(ss.local_index as usize)
                    } else {
                        &[]
                    };
                    let mut prev = (Vec3::ZERO, Quat::IDENTITY);
                    let mut other_prev = prev;
                    let mut time = cutoff;
                    let mut t = 0.;
                    let (mut vi, mut si) = (1, 1);
                    while t < time {
                        let vt = vi as f32 / path.len() as f32;
                        let st = si as f32 / target_path.len().max(1) as f32;
                        let next = min_f32(vt, st);
                        let (p, q) = sample_path(path, vi, next, v.delta_pos, v.delta_rot);
                        let target_next = sample_path(target_path, si, next, delta, spin);
                        let dt = next - t;
                        let r = prev.1.rotate(arm);
                        let start = Transform3 {
                            p: prev.0 + (r - arm),
                            q: prev.1 * base,
                        };
                        let rot = other_prev.1;
                        let rt = rot.rotate(other_arm);
                        let other = Transform3 {
                            p: tb.p + other_prev.0 + (rt - other_arm),
                            q: rot * tb.q,
                        };
                        geom::visit_pivot_hits_3d(
                            &da.shape,
                            start,
                            p - prev.0 - (target_next.0 - other_prev.0),
                            turn(prev.1, q),
                            r,
                            &ds.shape,
                            other,
                            turn(rot, target_next.1),
                            rt,
                            min_f32(1., (time - t) / dt),
                            mode,
                            |hit| {
                                if hit.status == ShapeCastStatus::Hit {
                                    time = min_f32(time, t + dt * hit.fraction);
                                }
                            },
                        );
                        prev = (p, q);
                        other_prev = target_next;
                        vi += usize::from(vt == next);
                        si += usize::from(st == next);
                        t = next;
                    }
                    let e = SensorEvent {
                        sensor_shape: sensor.id,
                        visitor_shape: visitor.id,
                        sensor_body: sensor.owner,
                        visitor_body: visitor.owner,
                        entered: true,
                    };
                    if time < cutoff {
                        if self.s.sensors.passes.len() >= limit {
                            return Err(PhysicsError::CapacityExceeded);
                        }
                        self.s.sensors.passes.push((time, e));
                    }
                }
            }
        }
        Ok(())
    }
    // A previously empty cast can acquire a hit when a moving target stops.
    // Reverse-query the original swept bounds with the newly occupied pose.
    fn reschedule_bullets(
        &mut self,
        index: usize,
        filter: &dyn PureParallelContactFilter,
        hooks: Option<&dyn PhysicsHooks3d>,
    ) -> Res {
        let c = &mut self.broad.ccd;
        let mut target = self.s.sets.awake_set.sims[index];
        (target.position, target.rotation) = target.integrated_pose(c.states[index]);
        c.recasts.clear();
        let mut cursor = target.head;
        while let Some(id) = cursor {
            let shape = self.s.shape(id)?;
            cursor = shape.next;
            let d = shape.data();
            if d.is_sensor || d.shape.is_empty() {
                continue;
            }
            let bounds = proxy_bounds(&target, d, self.s.config.speculative_distance);
            c.moving.visit(
                self.layers.awake.committed(),
                bounds,
                d.filter,
                self.s.config.simd_mode,
                true,
                |i, _| {
                    if let Ok(slot) = self.s.slot(self.s.by_index(i).owner)
                        && slot.flags() & body_flags::IS_BULLET != 0
                        && !c.clamped[slot.local_index as usize]
                    {
                        c.recasts.push(slot.local_index as usize);
                    }
                },
            );
        }
        c.recasts.sort_unstable();
        c.recasts.dedup();
        // Invalidate replaced entries by generation, including equal-time ties.
        // Scanning the entire heap on every impact would cost quadratic work.
        for k in 0..self.broad.ccd.recasts.len() {
            let i = self.broad.ccd.recasts[k];
            if !self.broad.ccd.allow_recast(i) {
                continue;
            }
            let b = self.s.sets.awake_set.sims[i];
            let v = self.broad.ccd.states[i];
            if v.flags != 0 {
                continue;
            }
            let next = self.search_ordered(&b, &v, filter, hooks, None)?;
            self.broad.ccd.hits[i] = Ok(next);
            if let Some(h) = next {
                self.broad.ccd.enqueue(h, i, false);
            }
        }
        Ok(())
    }

    // The ordinary CCD stage cleared moving targets and initialized solid_time.
    // Keep the tick-start scene immutable until all searches and responses finish.
    pub(in crate::world) fn stage_static_sweeps(
        &mut self,
        filter: &dyn PureParallelContactFilter,
        scheduler: &dyn TaskScheduler,
        dt: f32,
    ) -> Res {
        debug_assert!(self.s.continuous.is_empty());
        debug_assert!(self.s.passage.surfaces.is_empty());
        let scratch = &mut self.broad.ccd;
        let scene = SweepScene {
            s: &self.s,
            solver: &self.solver,
            sleeping: self.layers.sleeping.committed(),
            static_tree: self.layers.static_tree.committed(),
            awake: self.layers.awake.committed(),
            moving: &scratch.moving,
            versions: &[],
            cutoffs: &[],
            finals: &[],
            suppressed: &self.broad.suppressed,
            filter,
            combiners: self.combiners,
        };
        let awake = &self.s.sets.awake_set;
        let len = awake.sims.len();
        scratch.states.resize(len, BodyState3d::default());
        scratch.static_impacts.resize(len, Ok([None; 2]));
        for_each_dense_indexed(
            &mut scratch.states,
            &mut scratch.solid_time,
            &mut scratch.static_impacts,
            TaskKind::FinalizeBodies,
            scheduler,
            |base, states, times, results| {
                for (k, ((v, time), result)) in
                    states.iter_mut().zip(times).zip(results).enumerate()
                {
                    let i = base + k;
                    *v = awake.states[i];
                    *result = scene.sweep_static(&awake.sims[i], v, time, dt);
                }
            },
        )?;
        // Publish the first and optional sliding impact together in awake order.
        for result in &scratch.static_impacts {
            for impact in (*result)?.into_iter().flatten() {
                self.s.contacts.impact(
                    &mut self.broad.contact_index,
                    self.s.slots.len(),
                    impact,
                    &mut self.events,
                );
            }
        }
        ::core::mem::swap(&mut self.s.sets.awake_set.states, &mut scratch.states);
        Ok(())
    }

    pub(in crate::world) fn stage_sweeps(
        &mut self,
        filter: &dyn PureParallelContactFilter,
        scheduler: &dyn TaskScheduler,
        hooks: Option<&dyn PhysicsHooks3d>,
    ) -> Res<bool> {
        self.broad.ccd.moving.clear();
        let n = self.s.sets.awake_set.sims.len();
        let scratch = &mut self.broad.ccd;
        scratch.versions.clear();
        scratch.versions.resize(n, 0);
        scratch.solid_time.clear();
        scratch.solid_time.resize(n, 1.);

        if !self.solver.tracks.kinematic && !self.solver.tracks.bullets {
            return Ok(false);
        }
        scratch.pushes.clear();
        scratch.pushes.resize(n, None);
        // Host edits and passage latches are observed in their original order.
        let ordered = hooks.is_some() || !self.s.passage.surfaces.is_empty();
        self.broad.ccd.moving.prepare(
            &self.s,
            &self.solver,
            (!self.dirty && !ordered).then(|| self.layers.awake.committed()),
        )?;
        let len = self.s.sets.awake_set.sims.len();
        self.broad.ccd.states.resize(len, BodyState3d::default());
        self.broad.ccd.hits.resize(len, Ok(None));
        if ordered {
            for i in 0..len {
                let b = self.s.sets.awake_set.sims[i];
                let v = self.s.sets.awake_set.states[i];
                self.broad.ccd.states[i] = v;
                self.broad.ccd.hits[i] =
                    if v.flags == 0 && self.s.slot(b.id)?.body_type() == BodyType::Dynamic {
                        self.search_ordered(&b, &v, filter, hooks, None)
                    } else {
                        Ok(None)
                    };
                self.broad.ccd.hits[i]?;
            }
        } else {
            let b = &mut self.broad;
            let scene = SweepScene {
                s: &self.s,
                solver: &self.solver,
                sleeping: self.layers.sleeping.committed(),
                static_tree: self.layers.static_tree.committed(),
                awake: self.layers.awake.committed(),
                moving: &b.ccd.moving,
                versions: &[],
                cutoffs: &[],
                finals: &[],
                suppressed: &b.suppressed,
                filter,
                combiners: self.combiners,
            };
            let awake = &self.s.sets.awake_set;
            for_each_dense_pair(
                &mut b.ccd.states,
                &mut b.ccd.hits,
                CCD_BLOCK,
                TaskKind::ContinuousCcd,
                scheduler,
                |start, states, hits| {
                    for (i, (v, hit)) in states.iter_mut().zip(hits).enumerate() {
                        let b = &awake.sims[start + i];
                        *v = awake.states[start + i];
                        *hit = (|| {
                            let slot = scene.s.slot(b.id)?;
                            if v.flags == 0 && slot.body_type() == BodyType::Dynamic {
                                return scene.search(b, v, slot, None, None);
                            }
                            Ok(None)
                        })();
                    }
                },
            )?;
        }
        // Search the same immutable trajectories on every worker. Publish in TOI
        // order so a second bullet cannot move an already stopped target forward.
        let scratch = &mut self.broad.ccd;
        scratch.order.clear();
        scratch.recast_count.clear();
        scratch.recast_count.resize(len, 0);
        scratch.carried_bodies.clear();
        scratch.carried_bodies.resize(len, false);
        scratch.clamped.clear();
        scratch.clamped.resize(len, false);
        for (i, result) in scratch.hits.iter().enumerate() {
            if let Some(hit) = (*result)? {
                scratch.order.push(hit.order(i, false, 0));
            }
        }
        let max_pops = len.saturating_mul(4).max(64);
        for _ in 0..max_pops {
            let Some(Reverse(entry)) = self.broad.ccd.order.pop() else {
                break;
            };
            let i = entry.source;
            if entry.generation != self.broad.ccd.recast_count[i]
                || (self.broad.ccd.clamped[i] && !entry.secondary)
            {
                continue;
            }
            let Some(hit) = self.broad.ccd.hits[i]? else {
                continue;
            };
            if hit.key != entry.key || hit.time.to_bits() != entry.time {
                continue;
            }
            let b = self.s.sets.awake_set.sims[i];
            let mut v = self.broad.ccd.states[i];
            if let Ok(sh) = self.s.shape(hit.key.1)
                && let target = self.s.slot(sh.owner)?
                && target.set_index == SET_AWAKE
                && self.broad.ccd.versions[target.local_index as usize] != hit.target_version
            {
                if !self.broad.ccd.allow_recast(i) {
                    continue;
                }
                // Only the retained source interval is eligible for a fresh cast.
                let push = self.broad.ccd.pushes[i];
                let next = self.search_ordered(&b, &v, filter, hooks, push.as_ref())?;
                self.broad.ccd.hits[i] = Ok(next);
                if let Some(h) = next {
                    self.broad.ccd.enqueue(h, i, entry.secondary);
                } else if let Some(h) = push {
                    self.broad.ccd.states[i].delta_pos = h.motion.0 + h.carry;
                }
                continue;
            }
            // Recast any remaining motion from the contact pose so sliding or
            // being carried cannot move a bullet through a second obstacle.
            let mut hit = hit;
            let blocker = if !entry.secondary && hit.carry != Vec3::ZERO && hit.time < 1. {
                if self.broad.ccd.recast_count[i] >= MAX_CCD_RECASTS_PER_BODY {
                    hit.carry = Vec3::ZERO;
                    None
                } else {
                    self.broad.ccd.recast_count[i] += 1;
                    self.search_ordered(&b, &v, filter, hooks, Some(&hit))?
                }
            } else {
                None
            };
            if !entry.secondary && hit.carry != Vec3::ZERO {
                self.broad.ccd.carried_bodies[i] = true;
            }
            self.commit_hit(hit, &b, &mut v)?;
            self.broad.ccd.versions[i] += 1;
            self.broad.ccd.solid_time[i] = min_f32(self.broad.ccd.solid_time[i], hit.time);
            if let Some(stop) = blocker {
                self.broad.ccd.pushes[i] = Some(hit);
                self.broad.ccd.hits[i] = Ok(Some(stop));
                self.broad.ccd.enqueue(stop, i, true);
            } else if !entry.secondary {
                v.delta_pos += hit.carry;
            }
            self.broad.ccd.states[i] = v;
            self.broad.ccd.clamped[i] = true;
            // Conservatively re-sweep a dynamic target's retained motion too,
            // so two-body skin carry can never push the target through a wall.
            if !entry.secondary && hit.target_carry != Vec3::ZERO && hit.time < 1. {
                let target_owner = self.s.shape(hit.key.1)?.owner;
                let tslot = self.s.slot(target_owner)?;
                if tslot.body_type() == BodyType::Dynamic
                    && tslot.set_index == SET_AWAKE
                    && self.broad.ccd.allow_recast(tslot.local_index as usize)
                {
                    let j = tslot.local_index as usize;
                    let tb = self.s.sets.awake_set.sims[j];
                    let tv = self.broad.ccd.states[j];
                    let target_push = SweepHit {
                        key: (hit.key.1, hit.key.0, 0),
                        target_version: 0,
                        #[cfg(feature = "articulation")]
                        link: None,
                        time: hit.time,
                        capped: false,
                        motion: hit.target_motion,
                        carry: hit.target_carry,
                        target_motion: hit.motion,
                        target_carry: Vec3::ZERO,
                        lever: hit.target_lever,
                        target_lever: hit.lever,
                        normal: -hit.normal,
                        bounce: hit.bounce,
                        friction: hit.friction,
                        tangent_speed: -hit.tangent_speed,
                        surface_velocity: -hit.surface_velocity,
                        scale: hit.scale.reversed(),
                    };
                    if let Some(stop) =
                        self.search_ordered(&tb, &tv, filter, hooks, Some(&target_push))?
                    {
                        self.broad.ccd.pushes[j] = Some(target_push);
                        self.broad.ccd.hits[j] = Ok(Some(stop));
                        self.broad.ccd.enqueue(stop, j, true);
                    } else {
                        self.broad.ccd.states[j].delta_pos += hit.target_carry;
                    }
                }
            }
            if self.s.config.enable_dynamic_ccd && self.solver.tracks.bullets {
                self.reschedule_bullets(i, filter, hooks)?;
                if let Ok(shape) = self.s.shape(hit.key.1)
                    && let slot = self.s.slot(shape.owner)?
                    && slot.body_type() == BodyType::Dynamic
                    && slot.set_index == SET_AWAKE
                    && hit.target_version == 0
                {
                    self.reschedule_bullets(slot.local_index as usize, filter, hooks)?;
                }
            }
        }
        let scratch = &mut self.broad.ccd;
        for k in 0..scratch.order.len() {
            let entry = &scratch.order.as_slice()[k].0;
            if scratch.recast_count[entry.source] == entry.generation {
                scratch.stop_recasts(entry.source);
            }
        }
        scratch.order.clear();
        if self.solver.tracks.kinematic {
            self.limit_carried_pairs(filter, hooks)?;
        }
        ::core::mem::swap(
            &mut self.broad.ccd.states,
            &mut self.s.sets.awake_set.states,
        );
        Ok(true)
    }

    // A moving support can drive a chain of non-bullets together beyond
    // the speculative contact range. Recheck the swept candidates at their
    // published endpoints. Spend only the excess normal displacement, with
    // the same inverse-mass split and axis locks as for an impact.
    fn limit_carried_pairs(
        &mut self,
        filter: &dyn PureParallelContactFilter,
        hooks: Option<&dyn PhysicsHooks3d>,
    ) -> Res {
        let scratch = &mut self.broad.ccd;
        let moving = &scratch.moving;
        // Also seed awake dynamic bodies that are already in discrete contact
        // with a moving kinematic body (e.g. a rotating tumbler wall).
        for pair in self.s.contacts.live_pairs() {
            if pair.sensor.is_some() {
                continue;
            }
            let (Ok(sa), Ok(sb)) = (self.s.slot(pair.bodies[0]), self.s.slot(pair.bodies[1]))
            else {
                continue;
            };
            let is_moving_kin = |slot: BodySlot| {
                slot.body_type() == BodyType::Kinematic
                    && slot.set_index == SET_AWAKE
                    && scratch
                        .states
                        .get(slot.local_index as usize)
                        .is_some_and(|st| {
                            st.delta_pos != Vec3::ZERO || st.delta_rot != Quat::IDENTITY
                        })
            };
            if is_moving_kin(sa)
                && sb.body_type() == BodyType::Dynamic
                && sb.set_index == SET_AWAKE
                && (sb.local_index as usize) < scratch.carried_bodies.len()
            {
                scratch.carried_bodies[sb.local_index as usize] = true;
            } else if is_moving_kin(sb)
                && sa.body_type() == BodyType::Dynamic
                && sa.set_index == SET_AWAKE
                && (sa.local_index as usize) < scratch.carried_bodies.len()
            {
                scratch.carried_bodies[sa.local_index as usize] = true;
            }
        }
        let Some(region) = moving.moving_kinematic_bounds else {
            return Ok(());
        };
        let mode = self.s.config.simd_mode;
        let state_len = scratch.states.len();
        scratch.before_projection.clear();
        scratch
            .before_projection
            .extend(scratch.states.iter().map(|v| v.delta_pos));
        scratch.carried_moved.clone_from(&scratch.carried_bodies);
        // A discrete contact may transmit a wall impulse before the solver's
        // endpoint is projected. Seed the immediate support neighbours too.
        for pair in self.s.contacts.live_pairs() {
            if pair.sensor.is_some() {
                continue;
            }
            let [a, b] = pair.bodies;
            let (sa, sb) = (self.s.slot(a)?, self.s.slot(b)?);
            if sa.set_index == SET_AWAKE
                && sb.set_index == SET_AWAKE
                && sa.body_type() == BodyType::Dynamic
                && sb.body_type() == BodyType::Dynamic
            {
                let (i, j) = (sa.local_index as usize, sb.local_index as usize);
                scratch.carried_moved[i] |= scratch.carried_bodies[j];
                scratch.carried_moved[j] |= scratch.carried_bodies[i];
            }
        }
        scratch.carried_next.resize(state_len, false);
        for iter in 0..16 {
            let mut worst = 0.;
            self.broad.ccd.carried_next.fill(false);
            // The wall pass uses the current endpoints, including bodies first
            // reached in this iteration. Probe all walls once for deep starts.
            for walls in [false, true] {
                let scratch = &mut self.broad.ccd;
                let moving = &scratch.moving;
                let pairs = &mut scratch.carried;
                pairs.clear();
                for (leaf, &(index, _)) in moving.leaves.iter().zip(&moving.targets) {
                    let sh = self.s.by_index(index);
                    let slot = self.s.slot(sh.owner)?;
                    let i = slot.local_index as usize;
                    if slot.body_type() != BodyType::Dynamic
                        || slot.flags() & body_flags::IS_BULLET != 0
                        || (!(iter == 0
                            && (walls
                                || region.intersects(leaf.bounds)
                                    && moving.kinematic_leaves.iter().any(|kin| {
                                        moving.targets[kin.leaf_id as usize].1 > 0.
                                            && kin.filter.matches(leaf.filter)
                                            && kin.bounds.intersects(leaf.bounds)
                                    })))
                            && !scratch.carried_moved[i])
                    {
                        continue;
                    }
                    let mut body = *self.s.sim(slot);
                    (body.position, body.rotation) = body.integrated_pose(scratch.states[i]);
                    let area = proxy_bounds(&body, sh.data(), self.s.config.linear_slop);
                    moving.visit(
                        self.layers.awake.committed(),
                        area,
                        leaf.filter,
                        mode,
                        !walls,
                        |j, _| {
                            let other = self.s.by_index(j);
                            let Ok(target) = self.s.slot(other.owner) else {
                                return;
                            };
                            if sh.owner == other.owner
                                || target.flags() & body_flags::IS_BULLET != 0
                                || (target.body_type() == BodyType::Kinematic) != walls
                            {
                                return;
                            }
                            // A diagonal wall covers much of the scene in world space.
                            // Cull in the wall frame before sorting or invoking hooks.
                            if walls && let Shape3d::Box(cube) = other.data().shape.baked() {
                                let wall = self.s.sim(target);
                                let (p, q) = wall.target.unwrap_or_else(|| {
                                    wall.integrated_pose(
                                        scratch.states[target.local_index as usize],
                                    )
                                });
                                let t = other.data().local_transform;
                                let center = q.inv_rotate(body.position.sub_to_f32(p)) - t.p;
                                let local = Transform3 {
                                    p: t.q.inv_rotate(
                                        center
                                            + q.inv_rotate(
                                                body.rotation.rotate(sh.data().local_transform.p),
                                            ),
                                    ),
                                    q: (q * t.q).conjugate()
                                        * (body.rotation * sh.data().local_transform.q),
                                };
                                let h = cube.half_extents + Vec3::splat(self.s.config.linear_slop);
                                if !sh
                                    .data()
                                    .shape
                                    .compute_aabb(local)
                                    .intersects(Aabb3::new(-h, h))
                                {
                                    return;
                                }
                            }
                            let (a, b) = if sh.id < other.id {
                                (sh, other)
                            } else {
                                (other, sh)
                            };
                            if !self.s.ignored.contains(a.owner, b.owner)
                                && self
                                    .broad
                                    .suppressed
                                    .binary_search(&sorted(a.owner, b.owner))
                                    .is_err()
                                && filter.should_collide(
                                    a.id,
                                    a.owner,
                                    a.data().user_data,
                                    b.id,
                                    b.owner,
                                    b.data().user_data,
                                )
                            {
                                pairs.push((a.id, b.id));
                            }
                        },
                    );
                }
                pairs.sort_unstable();
                pairs.dedup();
                for k in 0..self.broad.ccd.carried.len() {
                    let (a, b) = self.broad.ccd.carried[k];
                    let (a, b) = (self.s.shape(a)?, self.s.shape(b)?);
                    let (sa, sb) = (self.s.slot(a.owner)?, self.s.slot(b.owner)?);
                    let (i, j) = (sa.local_index as usize, sb.local_index as usize);
                    let origin = self.s.sim(sa).com();
                    let pose = |slot: BodySlot, shape: &ShapeDesc3d| {
                        let idx = slot.local_index as usize;
                        let body = self.s.sim(slot);
                        let state = self.broad.ccd.states[idx];
                        let mut endpoint = *body;
                        (endpoint.position, endpoint.rotation) =
                            body.target.unwrap_or_else(|| body.integrated_pose(state));
                        let tf = relative_instance(&endpoint, shape, origin.to_dvec3());
                        (tf, mask(Vec3::splat(body.inv_mass), slot.locked_axes().0))
                    };
                    let (ta, ma) = pose(sa, a.data());
                    let (tb, mb) = pose(sb, b.data());
                    let (da, db) = (&a.data().shape, &b.data().shape);
                    if !da.compute_aabb(ta).intersects(db.compute_aabb(tb)) {
                        continue;
                    }
                    if self.s.passage.ignores(a.id, b.owner)
                        || self.s.passage.ignores(b.id, a.owner)
                        || self
                            .s
                            .passage
                            .behind(a.id, ta, db, tb, self.s.config.linear_slop)
                        || self
                            .s
                            .passage
                            .behind(b.id, tb, da, ta, self.s.config.linear_slop)
                    {
                        continue;
                    }
                    let patch = geom::collide_shape_3d(da, ta, db, tb, 0., mode);
                    let depth = patch
                        .points()
                        .iter()
                        .map(|p| -p.separation)
                        .fold(0., max_f32);
                    let budget = penetration_budget(da, db, self.s.config.linear_slop);
                    let mut excess = depth - budget;
                    let mut n = patch.normal;
                    let (mut ma, mut mb) = (ma, mb);
                    let mut mass = n.dot(product(ma + mb, n));
                    if excess > 0. && (mass > 0. || hooks.is_some()) {
                        if let Some(h) = hooks {
                            let contact = SolverContact3d::from_slots(
                                a,
                                b,
                                n,
                                -depth,
                                [
                                    contact_material(a.data(), patch.points[0].subshape_a),
                                    contact_material(b.data(), patch.points[0].subshape_b),
                                ],
                                &self.s.materials,
                                self.combiners,
                            )?;
                            let mut contact = contact;
                            contact.geometry(&patch, origin.to_dvec3());
                            let edit = self.broad.hook_cache.apply(
                                h,
                                contact,
                                0,
                                self.s.passage.get(contact.shapes),
                            )?;
                            if !edit.solves() {
                                continue;
                            }
                            excess = -edit.separation - budget;
                            n = edit.normal;
                            ma = ma * edit.mass_scale.inv_mass[0];
                            mb = mb * edit.mass_scale.inv_mass[1];
                            mass = n.dot(product(ma + mb, n));
                            if excess <= 0. || mass <= 0. {
                                continue;
                            }
                        }
                        worst = max_f32(worst, excess);
                        let distance = excess / mass;
                        finite(distance.is_finite())?;
                        let shift = n * distance;
                        finite(shift.is_finite() && ma.is_finite() && mb.is_finite())?;
                        let da_shift = product(ma, shift);
                        let db_shift = product(mb, shift);
                        finite(
                            da_shift.is_finite()
                                && db_shift.is_finite()
                                && (self.broad.ccd.states[i].delta_pos - da_shift).is_finite()
                                && (self.broad.ccd.states[j].delta_pos + db_shift).is_finite(),
                        )?;
                        if da_shift != Vec3::ZERO {
                            self.broad.ccd.states[i].delta_pos -= da_shift;
                            self.broad.ccd.carried_next[i] = true;
                            self.broad.ccd.carried_moved[i] = true;
                        }
                        if db_shift != Vec3::ZERO {
                            self.broad.ccd.states[j].delta_pos += db_shift;
                            self.broad.ccd.carried_next[j] = true;
                            self.broad.ccd.carried_moved[j] = true;
                        }
                    }
                }
            }
            if worst <= 1e-4 {
                break;
            }
            ::core::mem::swap(
                &mut self.broad.ccd.carried_moved,
                &mut self.broad.ccd.carried_next,
            );
        }
        // Projection can drive a chain beyond its original swept bounds.
        // Static containment takes precedence over a prescribed pusher.
        let static_tree = self.layers.static_tree.committed();
        let has_static = static_tree.leaf_count() != 0
            || !self.s.ids.planes.is_empty()
            || !self.s.chunks.entries.is_empty();
        for i in 0..state_len {
            let start = self.broad.ccd.before_projection[i];
            let v = self.broad.ccd.states[i];
            let delta = v.delta_pos - start;
            if delta == Vec3::ZERO {
                continue;
            }
            let body = self.s.sets.awake_set.sims[i];
            let rotation = v.delta_rot * body.rotation;
            let origin = body.com().to_dvec3().offset(start);
            let mut cursor = body.head;
            let mut fraction = 1.;
            while let Some(id) = cursor {
                let sh = self.s.shape(id)?;
                cursor = sh.next;
                let d = sh.data();
                if d.is_sensor || d.shape.is_concave() || d.shape.is_empty() {
                    continue;
                }
                let ta = Transform3 {
                    p: rotation.rotate(d.local_transform.p - body.center),
                    q: rotation * d.local_transform.q,
                };
                let bb = d.shape.compute_aabb(ta);
                let area = Aabb3::from_f64_offset(
                    bb.union(Aabb3::new(bb.min + delta, bb.max + delta)),
                    origin,
                );
                let mut error = None;
                let mut test = |j| {
                    let other = self.s.by_index(j);
                    let dc = other.data();
                    let Ok(slot) = self.s.slot(other.owner) else {
                        return;
                    };
                    if dc.is_sensor
                        || !dc.filter.matches(d.filter)
                        || self.s.ignored.contains(body.id, other.owner)
                        || self
                            .broad
                            .suppressed
                            .binary_search(&sorted(body.id, other.owner))
                            .is_ok()
                    {
                        return;
                    }
                    let (a, b) = if sh.id < other.id {
                        (sh, other)
                    } else {
                        (other, sh)
                    };
                    if !filter.should_collide(
                        a.id,
                        a.owner,
                        a.data().user_data,
                        b.id,
                        b.owner,
                        b.data().user_data,
                    ) {
                        return;
                    }
                    let mut wall = *self.s.sim(slot);
                    match slot.body_type() {
                        BodyType::Static => (),
                        BodyType::Kinematic if slot.set_index == SET_AWAKE => {
                            (wall.position, wall.rotation) = wall.target.unwrap_or_else(|| {
                                wall.integrated_pose(
                                    self.broad.ccd.states[slot.local_index as usize],
                                )
                            });
                        }
                        _ => return,
                    }
                    let tb = relative_instance(&wall, dc, origin);
                    if self.s.passage.ignores(other.id, sh.owner)
                        || self.s.passage.behind(
                            other.id,
                            tb,
                            &d.shape,
                            ta,
                            self.s.config.linear_slop,
                        )
                    {
                        return;
                    }
                    // Endpoint contacts were resolved in the wall pass. A short
                    // correction cannot traverse a box wall, and recasting it from
                    // an initial overlap can undo the other wall's corner correction.
                    if slot.body_type() == BodyType::Kinematic
                        && matches!(dc.shape.baked(), Shape3d::Box(_))
                        && delta.length_squared() < width(&dc.shape) * width(&dc.shape)
                    {
                        return;
                    }
                    geom::visit_pivot_hits_3d(
                        &d.shape,
                        ta,
                        delta,
                        Vec3::ZERO,
                        Vec3::ZERO,
                        &dc.shape,
                        tb,
                        Vec3::ZERO,
                        Vec3::ZERO,
                        fraction,
                        mode,
                        |h| {
                            if delta.dot(h.contact_normal) >= 0. || h.fraction >= fraction {
                                return;
                            }
                            if let Some(hook) = hooks {
                                let edit = match SolverContact3d::from_slots(
                                    a,
                                    b,
                                    if a.id == id {
                                        -h.contact_normal
                                    } else {
                                        h.contact_normal
                                    },
                                    h.separation,
                                    [a, b].map(|slot| {
                                        if slot.id == id {
                                            slot.data().material_id
                                        } else {
                                            subshape_material(slot.data(), h.subshape)
                                        }
                                    }),
                                    &self.s.materials,
                                    self.combiners,
                                ) {
                                    Ok(mut e) => {
                                        e.positions[0] = origin.offset(
                                            h.witness_query
                                                + (h.witness_target - h.witness_query) * 0.5,
                                        );
                                        e
                                    }
                                    Err(e) => {
                                        error = Some(e);
                                        return;
                                    }
                                };
                                match self.broad.hook_cache.apply(
                                    hook,
                                    edit,
                                    0,
                                    self.s.passage.get(edit.shapes),
                                ) {
                                    Ok(e) if !e.solves() => return,
                                    Err(e) => {
                                        error = Some(e);
                                        return;
                                    }
                                    _ => (),
                                }
                            }
                            fraction = h.fraction;
                        },
                    );
                };
                self.broad.ccd.moving.visit(
                    self.layers.awake.committed(),
                    area,
                    d.filter,
                    mode,
                    false,
                    |j, _| test(j),
                );
                if has_static {
                    static_tree.query_aabb_with(area, d.filter, mode, &mut test);
                    for plane in &self.s.ids.planes {
                        test(plane.index);
                    }
                    self.s.chunks.visit(area, d.filter, mode, test);
                }
                if let Some(e) = error {
                    return Err(e);
                }
            }
            if fraction < 1. {
                self.broad.ccd.states[i].delta_pos = start + delta * fraction;
            }
        }
        Ok(())
    }

    fn commit_hit(&mut self, hit: SweepHit, b: &BodySim3d<P>, v: &mut BodyState3d) -> Res {
        #[cfg(feature = "articulation")]
        if let Some(link) = hit.link {
            (v.delta_pos, v.delta_rot) = hit.motion;
            if hit.capped {
                return Ok(());
            }
            let n = hit.normal.normalize_or_zero();
            if n == Vec3::ZERO {
                return Ok(());
            }
            let p = b.com().add_f32(v.delta_pos + hit.lever);
            let locks = self.s.slot(b.id)?.locked_axes().0;
            let mut candidate = *v;
            let mut approach_speed = 0.;
            let mut load = 0.;
            let mut friction = Vec3::ZERO;
            if self
                .s
                .trees
                .solve_ccd_contact(link, p, &mut self.events, |tree, point| {
                    let v = &mut candidate;
                    let velocity = tree.link_velocity_at_point(link.1, point)?;
                    let other_mass = tree.link_impulse_response(link.1, point, n)?;
                    let relative = v.lin_vel + v.ang_vel.cross(hit.lever) - velocity;
                    let speed = relative.dot(n);
                    let mut rigid = BodySim3d {
                        rotation: v.delta_rot * b.rotation,
                        ..*b
                    }
                    .rigid(locks);
                    hit.scale.apply(&mut rigid, 0);
                    let response = |dir: Vec3, link_mass: f32| {
                        let linear = product(rigid.inv_mass, dir);
                        let axis = hit.lever.cross(dir);
                        let angular = rigid.inv_i.mul_vec3(axis);
                        let mass =
                            link_mass * hit.scale.inv_mass[1] + linear.dot(dir) + angular.dot(axis);
                        (linear, angular, mass)
                    };
                    let (linear, angular, mass) = response(n, other_mass);
                    if speed > 0. && mass > 0. {
                        let bounce = if speed > self.s.config.restitution_threshold {
                            hit.bounce
                        } else {
                            0.
                        };
                        let impulse = (1. + bounce) * speed / mass;
                        load = impulse;
                        approach_speed = speed;
                        let mut transmitted = n * (impulse * hit.scale.inv_mass[1]);
                        v.lin_vel -= linear * impulse;
                        v.ang_vel -= angular * impulse;
                        if hit.friction > 0. {
                            let (tangent, slip) = hit.tangent(n, relative)?;
                            if tangent != Vec3::ZERO {
                                let kt = tree.link_impulse_response(link.1, point, tangent)?;
                                let (linear, angular, mass) = response(tangent, kt);
                                if mass > 0. {
                                    let jt = min_f32(hit.friction * impulse, slip / mass);
                                    friction = tangent * jt;
                                    transmitted += tangent * (jt * hit.scale.inv_mass[1]);
                                    v.lin_vel -= linear * jt;
                                    v.ang_vel -= angular * jt;
                                }
                            }
                        }
                        finite(
                            v.lin_vel.is_finite()
                                && v.ang_vel.is_finite()
                                && transmitted.is_finite(),
                        )?;
                        return Ok(Some(transmitted));
                    }
                    Ok(None)
                })?
            {
                *v = candidate;
                let (a, c, _) = hit.key;
                let first = a < c;
                let bodies = if first {
                    [b.id, link.0.body()]
                } else {
                    [link.0.body(), b.id]
                };
                if load > 0.
                    && solver::meets_hit_event_threshold(self.s.config, approach_speed)
                    && (self.s.shape(a)?.data().enable_hit_events
                        || self.s.trees.shape_desc(c)?.enable_hit_events)
                {
                    self.events.contacts.push(ContactEvent {
                        body_a: bodies[0],
                        body_b: bodies[1],
                        shape_a: a.min(c),
                        shape_b: a.max(c),
                        kind: ContactEventKind::Hit {
                            normal_impulse: load,
                            approach_speed,
                        },
                    });
                }
                self.broad.hook_cache.record(
                    [a.min(c), a.max(c)],
                    bodies,
                    0,
                    true,
                    ContactImpulse3d {
                        normal: if first { n } else { -n },
                        point_loads: [load, 0., 0., 0.],
                        load,
                        friction: if first { friction } else { -friction },
                        rolling: Vec3::ZERO,
                        twist: 0.,
                    },
                );
            }
            return Ok(());
        }
        let target = self.s.shape(hit.key.1)?.owner;
        let mut slot = self.s.slot(target)?;
        let other = if slot.body_type() == BodyType::Dynamic {
            if slot.set_index >= FIRST_SLEEPING_SET {
                self.wake_body(target)?;
                slot = self.s.slot(target)?;
                let n = self.s.sets.awake_set.sims.len();
                self.broad.ccd.states.resize(n, BodyState3d::default());
                self.broad.ccd.hits.resize(n, Ok(None));
                self.broad.ccd.carried_bodies.resize(n, false);
                self.broad.ccd.clamped.resize(n, false);
                self.broad.ccd.recast_count.resize(n, 0);
                self.broad.ccd.versions.resize(n, 0);
                self.broad.ccd.solid_time.resize(n, 1.);
                self.broad.ccd.pushes.resize(n, None);
            }
            let j = slot.local_index as usize;
            if self.broad.ccd.clamped[j] {
                // A versioned recast sees the stopped endpoint as immovable.
                None
            } else {
                self.broad.ccd.clamped[j] = true;
                self.broad.ccd.versions[j] += 1;
                self.broad.ccd.solid_time[j] = hit.time;
                Some(&mut self.broad.ccd.states[j])
            }
        } else {
            None
        };
        if let Some(impact) = hit.resolve(&self.s, b, v, other)? {
            self.broad
                .hook_cache
                .record(impact.shapes, impact.bodies, 0, true, impact.impulse);
            self.s.contacts.impact(
                &mut self.broad.contact_index,
                self.s.slots.len(),
                impact,
                &mut self.events,
            );
        }
        Ok(())
    }

    pub(in crate::world) fn sweep(
        &mut self,
        b: &BodySim3d<P>,
        v: &mut BodyState3d,
        filter: &dyn PureParallelContactFilter,
        hooks: Option<&dyn PhysicsHooks3d>,
    ) -> Res {
        // With no tracked bullets or kinematics only static hits are possible.
        if let Some(hit) = self.search_ordered(b, v, filter, hooks, None)? {
            self.broad.ccd.solid_time[self.s.slot(b.id)?.local_index as usize] = hit.time;
            self.commit_hit(hit, b, v)?;
            if hit.carry != Vec3::ZERO && hit.time < 1. {
                if let Some(stop) = self.search_ordered(b, v, filter, hooks, Some(&hit))? {
                    self.commit_hit(stop, b, v)?;
                } else {
                    v.delta_pos += hit.carry;
                }
            }
        }
        Ok(())
    }

    fn search_ordered(
        &mut self,
        b: &BodySim3d<P>,
        v: &BodyState3d,
        filter: &dyn PureParallelContactFilter,
        hooks: Option<&dyn PhysicsHooks3d>,
        push: Option<&SweepHit>,
    ) -> Res<Option<SweepHit>> {
        let slot = self.s.slot(b.id)?;
        let passed = &mut self.broad.ccd.passed;
        passed.clear();
        let mut effects = SerialEffects {
            hooks: hooks.map(|h| (h, &mut self.broad.hook_cache)),
            passed,
        };
        let scene = SweepScene {
            s: &self.s,
            solver: &self.solver,
            sleeping: self.layers.sleeping.committed(),
            static_tree: self.layers.static_tree.committed(),
            awake: self.layers.awake.committed(),
            moving: &self.broad.ccd.moving,
            versions: &self.broad.ccd.versions,
            cutoffs: &self.broad.ccd.solid_time,
            finals: &self.broad.ccd.states,
            suppressed: &self.broad.suppressed,
            filter,
            combiners: self.combiners,
        };
        let ordered = hooks.is_some() || !self.s.passage.surfaces.is_empty();
        let hit = scene.search(b, v, slot, ordered.then_some(&mut effects), push)?;
        let truncated = hit.as_ref().map_or((v.delta_pos, v.delta_rot), |h| {
            (h.motion.0 + h.carry, h.motion.1)
        });
        for &(platform, child) in &*passed {
            let instance = self.s.shape(child)?.data();
            let surface = self.s.shape(platform)?;
            let slot = self.s.slot(surface.owner)?;
            let target = self.s.sim(slot);
            let motion = self.s.state(slot);
            let transform = |sim: &BodySim3d<P>, desc: &ShapeDesc3d, p: Vec3, q: Quat| {
                let rotation = q * sim.rotation;
                Transform3 {
                    p: sim.com().sub_to_f32(b.com())
                        + p
                        + rotation.rotate(desc.local_transform.p - sim.center),
                    q: rotation * desc.local_transform.q,
                }
            };
            if geom::overlap_shape_3d(
                &instance.shape,
                transform(b, instance, truncated.0, truncated.1),
                &surface.data().shape,
                transform(target, surface.data(), motion.delta_pos, motion.delta_rot),
                self.s.config.simd_mode,
            ) {
                self.s.passage.latch(platform, b.id, child);
            }
        }
        Ok(hit)
    }
}

// Interpolate only within a single bounded solver increment.
pub(super) fn sample_path(
    path: &[(Vec3, Quat)],
    index: usize,
    t: f32,
    d: Vec3,
    rot: Quat,
) -> (Vec3, Quat) {
    if path.is_empty() {
        return (
            d * t,
            rotate_by(Quat::IDENTITY, turn(Quat::IDENTITY, rot), t),
        );
    }
    if t == 0. {
        return (Vec3::ZERO, Quat::IDENTITY);
    }
    if t == index as f32 / path.len() as f32 {
        return path[index - 1];
    }
    let (p, q) = if index == 1 {
        (Vec3::ZERO, Quat::IDENTITY)
    } else {
        path[index - 2]
    };
    let (end, rot) = path[index - 1];
    let alpha = t * path.len() as f32 - (index - 1) as f32;
    (p + (end - p) * alpha, rotate_by(q, turn(q, rot), alpha))
}
