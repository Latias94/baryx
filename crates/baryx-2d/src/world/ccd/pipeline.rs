//! Initial sweeps, bounded TOI queue and sensor publication.
use super::*;

impl<Pos: WorldPos2> storage::World2d<Pos> {
    fn stop_at(&mut self, i: usize, t: f32) {
        let slot = decode_state_index(self.solver_scratch.body_to_encoded[i]);
        let state = &mut self.solver_scratch.awake_states[slot];
        match self.sweep_segments[i] {
            Segment::Free => {
                self.blocked_slots.push(i);
                self.final_solid_time[i] = t;
                clamp_pose(state, t);
            }
            Segment::Slide(id) => {
                let slide = &mut self.slides[id];
                slide.end = t;
                state.delta_pos += slide.displacement(t);
            }
            Segment::Parked => return,
        }
        self.sweep_segments[i] = Segment::Parked;
    }

    // Commit only the dequeued prefix. Any retained motion is a fresh
    // prediction, so both participants must finish transitioning before casts.
    fn commit_impact(&mut self, i: usize, j: usize, hit: Impact) {
        let t = hit.hit.fraction;
        let enc = self.solver_scratch.body_to_encoded[i];
        let slot = decode_state_index(enc);
        let free = match hit.segments[0] {
            Segment::Slide(id) => self.slides[id].free,
            _ => self.motion(i).0.delta_pos,
        };
        self.stop_at(i, t);
        let mut st = self.solver_scratch.awake_states[slot];
        let other = self.motion(j).0.delta_pos;
        let sleeping = !is_dynamic_state(self.solver_scratch.body_to_encoded[j]);
        let dynamic = self
            .body_slots
            .get(j)
            .is_some_and(|s| s.body_type() == BodyType::Dynamic);
        if dynamic {
            self.ensure_sweep_body(j);
            self.stop_at(j, t);
        }
        let mut target = self.motion(j).0;
        if let Some((impulse, approach)) = hit.apply(
            &self.bodies[i],
            &mut st,
            &self.bodies[j],
            &mut target,
            self.config.restitution_threshold,
        ) {
            self.record_ccd_contact(hit, impulse, approach);
        }
        if dynamic {
            if matches!(hit.segments[0], Segment::Slide(_)) {
                self.follow_support(i, &st, hit, free);
            } else if sleeping && hit.hit.status != ShapeCastStatus2d::IterationCap {
                let n = hit.hit.contact_normal;
                let remaining = free - st.delta_pos;
                let slide = free - n * remaining.dot(n);
                self.follow_support(i, &st, hit, slide);
            } else if !sleeping && hit.segments[1] == Segment::Free {
                // At a continuing contact only the closing component is
                // constrained. Keep the shared and tangential translation.
                let a = &self.shapes[hit.trigger.index as usize].shape;
                let b = &self.shapes[hit.surface.index as usize].shape;
                let n = hit.hit.contact_normal;
                let budget = penetration_budget(a, b, self.config.linear_slop);
                if n.dot(st.delta_pos - target.delta_pos).abs() <= budget
                    && hit.hit.status != ShapeCastStatus2d::IterationCap
                {
                    let (ma, mb) = (self.bodies[i].mobility(), self.bodies[j].mobility());
                    let mass =
                        self.bodies[i].inverse_mass_along(n) + self.bodies[j].inverse_mass_along(n);
                    let shift = if mass > 0. {
                        n * (max_f32(0., n.dot(other - free)) * (1. - t) / mass)
                    } else {
                        Vec2::ZERO
                    };
                    self.follow_support(i, &st, hit, free + crate::body::response(shift, ma));
                    let mut reverse = hit;
                    core::mem::swap(&mut reverse.trigger, &mut reverse.surface);
                    reverse.hit.contact_normal = -reverse.hit.contact_normal;
                    self.follow_support(
                        j,
                        &target,
                        reverse,
                        other - crate::body::response(shift, mb),
                    );
                }
            }
            let target_slot = decode_state_index(self.solver_scratch.body_to_encoded[j]);
            self.solver_scratch.awake_states[target_slot] = target;
        } else {
            self.follow_support(i, &st, hit, free);
        }
        self.solver_scratch.awake_states[slot] = st;
    }

    pub(in crate::world) fn wake_swept_sleepers(
        &mut self,
        dt: f32,
        filter: &dyn PureParallelContactFilter,
    ) {
        if self.sleeping_bvh.committed().leaf_count() == 0 {
            return;
        }
        let mut wakes = core::mem::take(&mut self.wake_queue);
        for leaf in self.awake_bvh.committed().leaves() {
            let s = &self.shapes[leaf.leaf_id as usize];
            let i = s.body_id.index as usize;
            if !s.alive
                || !self
                    .body_slots
                    .get(i)
                    .is_some_and(|v| v.body_type() == BodyType::Kinematic)
            {
                continue;
            }
            let k = self.bodies[i];
            if k.quarantined || (k.lin_vel == Vec2::ZERO && k.ang_vel == 0.) {
                continue;
            }
            let (delta, travel) = prediction::target_for(&self.targets, i).map_or_else(
                || (k.lin_vel * dt, abs_f32(k.ang_vel) * dt),
                |t| (t.displacement, abs_f32(t.angle(k.transform.q))),
            );
            let swept = bounds(s.aabb, k.world_center, delta, travel);
            self.sleeping_bvh.committed().query_aabb_with(
                swept,
                s.filter,
                self.config.simd_mode,
                |other| {
                    let o = &self.shapes[other as usize];
                    let j = o.body_id.index as usize;
                    if !s.is_sensor
                        && !o.is_sensor
                        && contacts::padded_bounds(o.aabb, &self.config).intersects(swept)
                        && self
                            .allowed_pair(ContactKey2d::new(leaf.leaf_id, other), filter)
                            .is_some()
                        && !self.bodies[j].awake
                        && self
                            .body_slots
                            .get(j)
                            .is_some_and(|v| v.body_type() == BodyType::Dynamic)
                    {
                        wakes.push(j);
                    }
                },
            );
        }
        self.wake_queue = wakes;
        self.flush_wakes();
    }
    pub(in crate::world) fn resolve_sweeps(
        &mut self,
        _dt: f32,
        filter: &dyn PureParallelContactFilter,
        hooks: Option<&dyn PhysicsHooks2d>,
    ) -> Result<(), PhysicsError> {
        self.ccd_contacts.clear();
        self.ccd_hook_start = self.hook_cache.len();
        let fast_thresh = max_f32(self.config.speculative_distance, self.config.linear_slop);
        let has_fast = self
            .solver_scratch
            .dynamic_awake_bodies
            .iter()
            .any(|&body_idx| {
                let i = body_idx as usize;
                let (st, angular_travel) = self.motion(i);
                let tip_travel = st.delta_pos.length()
                    + min_f32(2.0, angular_travel) * self.bodies[i].max_extent;
                tip_travel > fast_thresh
            });
        if !self.solver_scratch.need_sweep
            && !has_fast
            && self.solver_scratch.readonly_states.len() == 1
        {
            return Ok(());
        }
        // BVHs contain start poses. Include target travel even if neither
        // body's individual sweep intersects the other's starting box.
        let mut region: Option<Aabb2> = None;
        let mut kin_pad = 0.;
        // Each target contributes
        // its own swept box (including angular travel) to the temporary tree.
        self.sweep_leaves.clear();
        for leaf in self.awake_bvh.committed().leaves() {
            let s = &self.shapes[leaf.leaf_id as usize];
            let i = s.body_id.index as usize;
            let (st, travel) = self.motion(i);
            let pad = st.delta_pos.length()
                + min_f32(travel, 2.) * radius(s.aabb, self.bodies[i].world_center);
            let area = bounds(s.aabb, self.bodies[i].world_center, st.delta_pos, travel);
            self.sweep_leaves.push(Bvh4Leaf2d {
                bounds: area,
                ..*leaf
            });
            if !is_dynamic_state(self.solver_scratch.body_to_encoded[i]) && pad > 0. {
                // Sensor motion expands relative queries but cannot carry solids.
                kin_pad = max_f32(kin_pad, pad);
                if !s.is_sensor {
                    region = Some(region.map_or(area, |r| r.union(area)));
                }
            }
        }
        self.sweep_bvh
            .rebuild_sah_with_scratch(&self.sweep_leaves, &mut self.sweep_scratch);
        // Dynamic targets can park between sweeps. Reset only slots written by
        // the previous sweep, including those no longer in the active list.
        for i in self.blocked_slots.drain(..) {
            self.sweep_segments[i] = Segment::Free;
            self.final_solid_time[i] = 1.;
        }
        self.sweep_segments.resize(self.bodies.len(), Segment::Free);
        self.slides.clear();
        self.final_solid_time.resize(self.bodies.len(), 1.0);
        let mut bullets = 0;
        let mut hits = core::mem::take(&mut self.sweep_hits);
        hits.clear();
        let mut sensor_hits = core::mem::take(&mut self.sweep_sensor_hits);
        sensor_hits.clear();
        // Parked bodies have no solver trajectory and must not be woken just
        // to detect a kinematic trigger crossing. Sweep from the moving side.
        if kin_pad > 0. {
            for leaf in &self.sweep_leaves {
                let shape = &self.shapes[leaf.leaf_id as usize];
                let i = shape.body_id.index as usize;
                if is_dynamic_state(self.solver_scratch.body_to_encoded[i]) {
                    continue;
                }
                let (st, angular_travel) = self.motion(i);
                if st.delta_pos == Vec2::ZERO && angular_travel == 0. {
                    continue;
                }
                let body = &self.bodies[i];
                let path = Motion {
                    center: body.world_center,
                    rotation: Rot2::IDENTITY,
                    delta: st.delta_pos,
                    angle: st.signed_angle,
                    elapsed: 0.,
                    last: None,
                };
                let sweep = path.fixture(leaf.leaf_id, shape, body);
                for (tree, kinematic_only) in [
                    (self.sleeping_bvh.committed(), false),
                    (self.static_bvh.committed(), false),
                    (&self.sweep_bvh, true),
                ] {
                    tree.query_aabb_with(
                        leaf.bounds,
                        shape.filter,
                        self.config.simd_mode,
                        |other| {
                            // Awake dynamics already sweep the relative motion below.
                            if kinematic_only
                                && self.body_type(self.shapes[other as usize].body_id)
                                    != Some(BodyType::Kinematic)
                            {
                                return;
                            }
                            if let Some(hit) = self.sensor_sweep_hit(i, sweep, other, filter) {
                                sensor_hits.push(hit);
                            }
                        },
                    );
                }
            }
        }
        for &id in &self.solver_scratch.dynamic_awake_bodies {
            let i = id as usize;
            let bullet = self.is_bullet(i);
            let (st, angular_travel) = self.motion(i);
            if !st.delta_pos.is_finite() {
                continue;
            }
            let tip_travel =
                st.delta_pos.length() + min_f32(2.0, angular_travel) * self.bodies[i].max_extent;
            let fast_static = !bullet && tip_travel > fast_thresh;
            if !bullet && !fast_static && self.one_way_count == 0 && kin_pad == 0. {
                continue;
            }
            bullets += usize::from(bullet);
            let opt = SweepOptions {
                filter,
                hooks,
                bullet,
                fast_static,
                angular_travel,
            };
            let path = Motion {
                center: self.bodies[i].world_center,
                rotation: Rot2::IDENTITY,
                delta: st.delta_pos,
                angle: st.signed_angle,
                elapsed: 0.,
                last: None,
            };
            self.collect_impacts(i, path, &opt, |hit| hits.push(hit), &mut sensor_hits);
        }
        // Heapify once. Newly clamped targets add individual O(log M) entries
        // without repeatedly sorting the remaining M initial predictions.
        let mut hits = BinaryHeap::from(hits);
        let mut recasts = core::mem::take(&mut self.recasts);
        recasts.counts.resize(self.bodies.len(), 0);
        // Only bodies active at the start of this sweep can spend recasts.
        for &i in &self.active {
            recasts.counts[i] = 0;
        }
        // Stale entries consume the same budget as accepted hits (ADR-0022).
        let max_pops = self
            .solver_scratch
            .awake_states
            .len()
            .saturating_mul(4)
            .max(64);
        let mut frontier = 0.;
        for _ in 0..max_pops {
            let Some(hit) = hits.pop() else {
                break;
            };
            let i = self.shapes[hit.trigger.index as usize].body_id.index as usize;
            let j = self.shapes[hit.surface.index as usize].body_id.index as usize;
            frontier = hit.hit.fraction;
            if [self.sweep_segments[i], self.sweep_segments[j]] != hit.segments {
                continue;
            }
            if !is_dynamic_state(self.solver_scratch.body_to_encoded[i]) {
                continue;
            }
            let Some(hit) = self.accept_impact(hit, hooks)? else {
                continue;
            };
            let t = frontier;
            let first_slide = self.slides.len();
            self.commit_impact(i, j, hit);

            // Both endpoints now have their new segments. Do not run hooks,
            // wake targets or apply impulses for a future slide prediction.
            for slide in &self.slides[first_slide..] {
                let path = self.remaining_motion(slide.body, t);
                let opt = SweepOptions {
                    filter,
                    hooks,
                    bullet: self.is_bullet(slide.body),
                    fast_static: false,
                    angular_travel: 0.,
                };
                self.collect_impacts(
                    slide.body,
                    path,
                    &opt,
                    |hit| hits.push(hit),
                    &mut sensor_hits,
                );
            }
            if t < 1. && ((bullets > 0 && self.config.enable_dynamic_ccd) || self.sensor_count > 0)
            {
                let opt = SweepOptions {
                    filter,
                    hooks,
                    bullet: true,
                    fast_static: false,
                    angular_travel: 0.,
                };
                for body in [i, j] {
                    if self.sweep_segments[body] == Segment::Parked
                        && (body == i || hit.segments[1] != Segment::Parked)
                    {
                        self.recast_clamped(
                            body,
                            t,
                            &opt,
                            &mut hits,
                            &mut recasts,
                            &mut sensor_hits,
                        );
                    }
                }
                // A budget stop is at this dequeue's time, never a cast's
                // predicted TOI. Each stopped body becomes a target once.
                while let Some(body) = recasts.stopped.pop() {
                    self.stop_at(body, t);
                    self.recast_clamped(body, t, &opt, &mut hits, &mut recasts, &mut sensor_hits);
                }
            }
        }
        // Only the last popped time has been verified when the queue jams.
        for hit in hits.iter() {
            for (shape, segment) in [hit.trigger, hit.surface].into_iter().zip(hit.segments) {
                let i = self.shapes[shape.index as usize].body_id.index as usize;
                if self.sweep_segments[i] == segment
                    && is_dynamic_state(self.solver_scratch.body_to_encoded[i])
                {
                    self.stop_at(i, frontier);
                }
            }
        }
        for id in 0..self.slides.len() {
            let i = self.slides[id].body;
            if self.sweep_segments[i] == Segment::Slide(id) {
                self.stop_at(i, 1.);
            }
        }
        self.sweep_hits = hits.into_vec();
        self.merge_ccd_contacts();
        if self.hook_cache.len() > self.ccd_hook_start {
            self.hook_cache.sort_unstable_by_key(|e| e.0);
        }
        self.recasts = recasts;
        if let Some(region) = region {
            self.limit_carried_pairs(region, kin_pad, filter, hooks)?;
        }
        // Validate both sampled segments before deduplication. Parking ends
        // free flight but leaves the stationary fixtures present through tick end.
        let end = |body: u32, segment| match segment {
            Segment::Free => self.final_solid_time[body as usize],
            Segment::Slide(id) => self.slides[id].end,
            Segment::Parked => 1.,
        };
        sensor_hits.retain(|sh| {
            sh.toi < end(sh.moving_body, sh.segments[0])
                && sh.toi < end(sh.other_body, sh.segments[1])
        });
        if !sensor_hits.is_empty() {
            sensor_hits.sort_unstable_by(|a, b| {
                a.sensor_shape
                    .raw()
                    .cmp(&b.sensor_shape.raw())
                    .then(a.visitor_shape.raw().cmp(&b.visitor_shape.raw()))
                    .then(a.toi.to_bits().cmp(&b.toi.to_bits()))
            });
            sensor_hits.dedup_by(|b, a| {
                a.sensor_shape == b.sensor_shape && a.visitor_shape == b.visitor_shape
            });
            sensor_hits.sort_unstable_by(|a, b| {
                a.toi
                    .to_bits()
                    .cmp(&b.toi.to_bits())
                    .then(a.sensor_shape.raw().cmp(&b.sensor_shape.raw()))
                    .then(a.visitor_shape.raw().cmp(&b.visitor_shape.raw()))
            });
            for sh in &sensor_hits {
                let key = ContactKey2d::new(sh.sensor_idx, sh.visitor_idx);
                if self
                    .contacts
                    .binary_search_by_key(&key, |c| c.key)
                    .is_ok_and(|idx| self.contacts[idx].touching)
                {
                    continue;
                }
                let end_tf = |shape_idx: u32| {
                    let s = &self.shapes[shape_idx as usize];
                    let bi = s.body_id.index as usize;
                    let b = &self.bodies[bi];
                    let st = self.motion(bi).0;
                    let q = (st.delta_rot * b.transform.q).normalize() * s.local_transform.q;
                    Transform2 {
                        p: b.world_center + st.delta_pos + q.rotate(arm(s, b)),
                        q,
                    }
                };
                let ss = &self.shapes[sh.sensor_idx as usize];
                let sv = &self.shapes[sh.visitor_idx as usize];
                let end_m = collide_shapes_2d(
                    &ss.shape,
                    end_tf(sh.sensor_idx),
                    &sv.shape,
                    end_tf(sh.visitor_idx),
                    0.0,
                );
                let end_touching =
                    end_m.point_count > 0 && end_m.points().iter().any(|p| p.separation <= 0.0);
                if !end_touching {
                    self.events.sensors.push(SensorEvent {
                        sensor_shape: sh.sensor_shape,
                        visitor_shape: sh.visitor_shape,
                        sensor_body: sh.sensor_body,
                        visitor_body: sh.visitor_body,
                        entered: true,
                    });
                    self.events.sensors.push(SensorEvent {
                        sensor_shape: sh.sensor_shape,
                        visitor_shape: sh.visitor_shape,
                        sensor_body: sh.sensor_body,
                        visitor_body: sh.visitor_body,
                        entered: false,
                    });
                }
            }
        }
        self.sweep_sensor_hits = sensor_hits;
        Ok(())
    }

    // Wake publishes the entire circular sleep list into the awake tree.
    // Append the same suffix to the solver so finalization consumes each wake once.
    fn ensure_sweep_body(&mut self, index: usize) {
        if !is_dynamic_state(self.solver_scratch.body_to_encoded[index]) {
            let start = self.active.len();
            self.wake_body_internal(index);
            let scratch = &mut self.solver_scratch;
            for &i in &self.active[start..] {
                scratch.body_to_encoded[i] =
                    encode_dynamic_state(scratch.awake_states.len() as u32);
                scratch.dynamic_awake_bodies.push(i as u32);
                scratch.awake_states.push(BodyState2d::default());
                if !scratch.awake_travel.is_empty() {
                    scratch.awake_travel.push(0.);
                }
            }
        }
    }
}

#[test]
fn stale_predictions_consume_queue_budget_and_stop_unchecked_motion() {
    let mut world = World2d::try_with_config(Vec2::ZERO, SolverConfig::default()).unwrap();
    let disk = || {
        ShapeDesc2d::new(Shape2d::Circle(
            baryx_geom2d::Circle2d::try_new(0.05).unwrap(),
        ))
    };
    let mut add = |desc| {
        let body = world.create_body(desc).unwrap();
        world.attach_shape(body, disk()).unwrap();
        body
    };
    // The first bullet stops at the first disk. Its other predictions go stale
    // ahead of the second bullet's only obstacle in the queue.
    for i in 0..70 {
        add(BodyDesc2d::static_at(Vec2::X * (0.5 + i as f32 * 0.05)));
    }
    add(BodyDesc2d::static_at(Vec2::new(5., 2.)));
    let mut bullet = |y| {
        add(BodyDesc2d {
            is_bullet: true,
            linear_velocity: Vec2::X * 360.,
            ..BodyDesc2d::dynamic_at(Vec2::Y * y)
        })
    };
    bullet(0.);
    let later = bullet(2.);
    world
        .step_with_scheduler(1. / 60., &baryx_core::scheduler::InlineScheduler)
        .unwrap();
    assert_eq!(world.sweep_hits.len(), 71 - 64);
    let x = world.body_transform(later).unwrap().p.x;
    assert!(x > 0. && x < 5., "unchecked travel to {x}");
}
