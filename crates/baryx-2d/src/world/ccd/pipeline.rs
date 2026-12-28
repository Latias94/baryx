//! Initial sweeps, bounded TOI queue and sensor publication.
use super::*;

impl<Pos: WorldPos2> storage::World2d<Pos> {
    pub(super) fn block_sweep(&mut self, i: usize, time: f32) {
        if !self.sweep_blocked[i] {
            self.blocked_slots.push(i);
            self.sweep_blocked[i] = true;
        }
        self.final_solid_time[i] = min_f32(self.final_solid_time[i], time);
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
            self.sweep_blocked[i] = false;
            self.final_solid_time[i] = 1.;
        }
        self.sweep_blocked.resize(self.bodies.len(), false);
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
            let bullet = self
                .body_slots
                .get(i)
                .is_some_and(|s| s.flags() & body_flags::IS_BULLET != 0);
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
            self.collect_impacts(i, path, &opt, &mut hits, &mut sensor_hits);
        }
        // Heapify once. Newly clamped targets add individual O(log M) entries
        // without repeatedly sorting the remaining M initial predictions.
        let mut hits = BinaryHeap::from(hits);
        let mut recasts = core::mem::take(&mut self.recasts);
        recasts.counts.resize(self.bodies.len(), 0);
        // Recasts originate exclusively from the awake sweep tree.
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
        for _ in 0..max_pops {
            let Some(hit) = hits.pop() else {
                break;
            };
            let i = self.shapes[hit.trigger.index as usize].body_id.index as usize;
            let j = self.shapes[hit.surface.index as usize].body_id.index as usize;
            if self.sweep_blocked[i] || self.sweep_blocked[j] != hit.frozen_target {
                continue;
            }
            let enc = self.solver_scratch.body_to_encoded[i];
            if !is_dynamic_state(enc) {
                continue;
            }
            let Some(hit) = self.accept_impact(hit, hooks)? else {
                continue;
            };
            let slot = decode_state_index(enc);
            let mut st = self.solver_scratch.awake_states[slot];
            let t = hit.hit.fraction;
            self.block_sweep(i, t);
            recasts.follow_stops.clear();
            let mut follow = FollowContext {
                filter,
                hooks,
                sensors: &mut sensor_hits,
                stopped: &mut recasts.follow_stops,
            };
            let free = st.delta_pos;
            clamp_pose(&mut st, t);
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
            if self
                .body_slots
                .get(j)
                .is_some_and(|s| s.body_type() == BodyType::Dynamic)
            {
                self.block_sweep(j, t);
                let parked = !is_dynamic_state(self.solver_scratch.body_to_encoded[j]);
                let target_slot = self.ensure_sweep_body(j);
                if parked && hit.hit.status != ShapeCastStatus2d::IterationCap {
                    // Keep only the tangential slide past a previously stationary
                    // obstacle. Recast it against the rest of the newly awake island.
                    let n = hit.hit.contact_normal;
                    let remaining = free - st.delta_pos;
                    let slide = free - n * remaining.dot(n);
                    self.follow_support(i, &mut st, hit, slide, &mut follow)?;
                } else if !parked && !hit.frozen_target {
                    let other = target.delta_pos;
                    clamp_pose(&mut target, t);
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
                        let mass = self.bodies[i].inverse_mass_along(n)
                            + self.bodies[j].inverse_mass_along(n);
                        let shift = if mass > 0. {
                            n * (max_f32(0., n.dot(other - free)) * (1. - t) / mass)
                        } else {
                            Vec2::ZERO
                        };
                        // Recast the retained translation before publishing it.
                        self.follow_support(
                            i,
                            &mut st,
                            hit,
                            free + crate::body::response(shift, ma),
                            &mut follow,
                        )?;
                        // The other half of a grazing pair also retained translation.
                        // Reverse the support identity so its own path is validated.
                        let mut reverse = hit;
                        core::mem::swap(&mut reverse.trigger, &mut reverse.surface);
                        reverse.hit.contact_normal = -reverse.hit.contact_normal;
                        self.follow_support(
                            j,
                            &mut target,
                            reverse,
                            other - crate::body::response(shift, mb),
                            &mut follow,
                        )?;
                    }
                }
                self.solver_scratch.awake_states[target_slot] = target;
            } else {
                self.follow_support(i, &mut st, hit, free, &mut follow)?;
            }
            self.solver_scratch.awake_states[slot] = st;
            if bullets > 0 && t < 1. && self.config.enable_dynamic_ccd {
                let opt = SweepOptions {
                    filter,
                    hooks,
                    bullet: true,
                    fast_static: false,
                    angular_travel: 0.,
                };
                self.recast_clamped(i, t, &opt, &mut hits, &mut recasts);
                if self.sweep_blocked[j] && !hit.frozen_target {
                    self.recast_clamped(j, t, &opt, &mut hits, &mut recasts);
                }
                for k in 0..recasts.follow_stops.len() {
                    let (body, elapsed) = recasts.follow_stops[k];
                    self.recast_clamped(body, elapsed, &opt, &mut hits, &mut recasts);
                }
                // Discard unchecked travel. Each newly stopped body becomes a
                // frozen target exactly once, even when a whole queue jams.
                while let Some((body, t)) = recasts.stopped.pop() {
                    let slot = decode_state_index(self.solver_scratch.body_to_encoded[body]);
                    clamp_pose(&mut self.solver_scratch.awake_states[slot], t);
                    self.block_sweep(body, t);
                    self.recast_clamped(body, t, &opt, &mut hits, &mut recasts);
                }
            }
        }
        // Stop unresolved trajectories conservatively at the queue frontier.
        if let Some(front) = hits.peek() {
            let t = front.hit.fraction;
            for hit in hits.iter() {
                let i = self.shapes[hit.trigger.index as usize].body_id.index as usize;
                let enc = self.solver_scratch.body_to_encoded[i];
                if !self.sweep_blocked[i] && is_dynamic_state(enc) {
                    clamp_pose(
                        &mut self.solver_scratch.awake_states[decode_state_index(enc)],
                        t,
                    );
                    self.block_sweep(i, t);
                }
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
        // Emit continuous pseudo-hit sensor events (`M4-P0-2`) filtered by finalized solid TOI.
        // Reject discarded free travel before deduplication. A later, real pass
        // on a retained segment must survive a stale earlier prediction.
        sensor_hits.retain(|sh| {
            let end = sh
                .segment_end
                .unwrap_or(self.final_solid_time[sh.moving_body as usize]);
            sh.toi < min_f32(end, self.final_solid_time[sh.other_body as usize])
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
    pub(super) fn ensure_sweep_body(&mut self, index: usize) -> usize {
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
        decode_state_index(self.solver_scratch.body_to_encoded[index])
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
