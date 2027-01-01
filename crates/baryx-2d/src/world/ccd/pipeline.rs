//! Initial sweeps, bounded TOI queue and sensor publication.
use super::*;

impl<Pos: WorldPos2> storage::World2d<Pos> {
    fn impact_bodies(&self, hit: &Impact) -> [usize; 2] {
        [hit.trigger, hit.surface].map(|id| self.shapes[id.index as usize].body_id.index as usize)
    }

    fn current_impact_bodies(&self, hit: &Impact) -> Option<[usize; 2]> {
        let bodies = self.impact_bodies(hit);
        (bodies.map(|i| self.sweep_segments[i]) == hit.segments).then_some(bodies)
    }

    fn stop_at(&mut self, i: usize, t: f32, record_bounds: bool) {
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
        if record_bounds {
            self.recasts.extra.blocked_bounds[i] = self.body_aabb_at_swept_pose(i);
        }
    }

    // Commit only the dequeued prefix. Any retained motion is a fresh
    // prediction, so both participants must finish transitioning before casts.
    fn commit_impact(
        &mut self,
        i: usize,
        j: usize,
        hit: Impact,
        recasts: &mut ActiveRecasts,
        record_bounds: bool,
    ) -> Result<(), PhysicsError> {
        let t = hit.hit.fraction;
        let enc = self.solver_scratch.body_to_encoded[i];
        let slot = decode_state_index(enc);
        let free = match hit.segments[0] {
            Segment::Slide(id) => self.slides[id].free,
            _ => self.motion(i).0.delta_pos,
        };
        self.stop_at(i, t, record_bounds);
        let mut st = self.solver_scratch.awake_states[slot];
        let other = self.motion(j).0.delta_pos;
        let sleeping = !is_dynamic_state(self.solver_scratch.body_to_encoded[j]);
        let dynamic = self
            .body_slots
            .get(j)
            .is_some_and(|s| s.body_type() == BodyType::Dynamic);
        if dynamic {
            self.ensure_sweep_body(j, recasts);
            self.stop_at(j, t, true);
        }
        let mut target = self.motion(j).0;
        if let Some((impulse, friction, approach)) = hit.apply(
            &self.bodies[i],
            &mut st,
            &self.bodies[j],
            &mut target,
            self.config.restitution_threshold,
        ) {
            self.record_ccd_contact(hit, impulse, friction, approach, false)?;
        }
        if dynamic {
            let n = hit.hit.contact_normal;
            let scale = hit.moving_scale();
            let ma = self.bodies[i].mobility() * scale.inv_mass[0];
            let mb = self.bodies[j].mobility() * scale.inv_mass[1];
            let mass = crate::body::projected_mass(ma, n) + crate::body::projected_mass(mb, n);
            // A continuation excludes this target. With no normal mobility,
            // leave both bodies parked at TOI, including hits during a slide.
            if mass == 0. {
                self.solver_scratch.awake_states[slot] = st;
                let target_slot = decode_state_index(self.solver_scratch.body_to_encoded[j]);
                self.solver_scratch.awake_states[target_slot] = target;
                return Ok(());
            }
            if matches!(hit.segments[0], Segment::Slide(_)) {
                self.follow_support(i, &st, hit, free);
            } else if sleeping && hit.hit.status != ShapeCastStatus2d::IterationCap {
                let remaining = free - st.delta_pos;
                let slide = free - n * remaining.dot(n);
                self.follow_support(i, &st, hit, slide);
            } else if !sleeping && matches!(hit.segments[1], Segment::Free | Segment::Parked) {
                // At a continuing contact only the closing component is
                // constrained. Keep the shared and tangential translation.
                let a = &self.shapes[hit.trigger.index as usize].shape;
                let b = &self.shapes[hit.surface.index as usize].shape;
                let budget = penetration_budget(a, b, self.config.linear_slop);
                if n.dot(st.delta_pos - target.delta_pos).abs() <= budget
                    && hit.hit.status != ShapeCastStatus2d::IterationCap
                {
                    if hit.segments[1] == Segment::Free {
                        let shift = n * (max_f32(0., n.dot(other - free)) * (1. - t) / mass);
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
                    } else {
                        // Already-parked dynamic target is immovable for carry (`mb = 0`):
                        // preserve tangential grazing without pinning, while normal slams
                        // (`|n · Δp| > budget`) still stop cleanly at TOI.
                        let mass_a = crate::body::projected_mass(ma, n);
                        if mass_a > 0. {
                            let shift = n * (max_f32(0., n.dot(st.delta_pos - free)) / mass_a);
                            self.follow_support(
                                i,
                                &st,
                                hit,
                                free + crate::body::response(shift, ma),
                            );
                        }
                    }
                }
            }
            let target_slot = decode_state_index(self.solver_scratch.body_to_encoded[j]);
            self.solver_scratch.awake_states[target_slot] = target;
        } else {
            self.follow_support(i, &st, hit, free);
        }
        self.solver_scratch.awake_states[slot] = st;
        Ok(())
    }

    pub(in crate::world) fn wake_swept_sleepers(
        &mut self,
        dt: f32,
        filter: &dyn PureParallelContactFilter,
        hooks: Option<&dyn PhysicsHooks2d>,
    ) -> Result<(), PhysicsError> {
        if self.sleeping_bvh.committed().leaf_count() == 0 {
            return Ok(());
        }
        // gather_pairs rebuilds this buffer immediately after the wake pass.
        let mut pending = core::mem::take(&mut self.candidate_pairs);
        pending.clear();
        let scope = hooks.map(PhysicsHooks2d::hook_scope);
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
                        let key = ContactKey2d::new(leaf.leaf_id, other);
                        if scope.is_some_and(|s| hooks::dispatch(s, &self.shapes, key)) {
                            pending.push((key.shape_a, key.shape_b));
                        } else {
                            wakes.push(j);
                        }
                    }
                },
            );
        }
        self.candidate_pairs = pending;
        self.wake_queue = wakes;
        if let Some(hooks) = hooks {
            self.candidate_pairs.sort_unstable();
            for i in 0..self.candidate_pairs.len() {
                let (a, b) = self.candidate_pairs[i];
                self.check_swept_wake(ContactKey2d::new(a, b), dt, hooks)?;
            }
        }
        self.flush_wakes();
        Ok(())
    }
    // OR is monotone in both operands of matches. A negative result rules
    // out every eligible fixture pair, including compounds with mixed masks.
    fn bullets_can_hit_awake(&self) -> bool {
        let root = self.awake_bvh.committed().root_filter();
        if !root.matches(root) {
            return false;
        }
        let mut bullets = CollisionFilter::NONE;
        let mut dynamics = CollisionFilter::NONE;
        for leaf in self.awake_bvh.committed().leaves() {
            let shape = &self.shapes[leaf.leaf_id as usize];
            let i = shape.body_id.index as usize;
            if shape.is_sensor || !is_dynamic_state(self.solver_scratch.body_to_encoded[i]) {
                continue;
            }
            let f = shape.filter;
            dynamics.memberships |= f.memberships;
            dynamics.filters |= f.filters;
            if self.is_bullet(i) {
                bullets.memberships |= f.memberships;
                bullets.filters |= f.filters;
            }
            if bullets.matches(dynamics) {
                return true;
            }
        }
        false
    }

    fn ensure_sweep_bvh(&mut self, built: &mut bool, include_hooks: bool) {
        if *built {
            return;
        }
        *built = true;
        self.sweep_leaves.clear();
        let include_kinematics = self.sensor_count > 0 || include_hooks;
        for leaf in self.awake_bvh.committed().leaves() {
            let s = &self.shapes[leaf.leaf_id as usize];
            let i = s.body_id.index as usize;
            // Exclude mid-sweep wakes so lazy builds match the initial awake set.
            if self.dense[i] == u32::MAX {
                continue;
            }
            let is_dyn = is_dynamic_state(self.solver_scratch.body_to_encoded[i]);
            if !is_dyn && !include_kinematics {
                continue;
            }
            let (st, travel) = self.motion(i);
            let area = bounds(s.aabb, self.bodies[i].world_center, st.delta_pos, travel);
            self.sweep_leaves.push(Bvh4Leaf2d {
                bounds: area,
                ..*leaf
            });
        }
        self.sweep_bvh
            .rebuild_sah_with_scratch(&self.sweep_leaves, &mut self.sweep_scratch);
    }

    fn commit_static_hit(&mut self, hit: Impact, unique: bool) -> Result<(), PhysicsError> {
        // Search already excluded latched passages. Without rear hits or
        // hooks the decisions cannot change between search and commit.
        hit.material.validate_material()?;
        let [i, j] = self.impact_bodies(&hit);
        self.stop_at(i, hit.hit.fraction, false);
        let slot = decode_state_index(self.solver_scratch.body_to_encoded[i]);
        let state = &mut self.solver_scratch.awake_states[slot];
        let shape = &self.shapes[hit.trigger.index as usize];
        let body = &self.bodies[i];
        let centered = circle_orbit(shape, body) == Some(0.);
        if let Some((impulse, friction, approach)) = hit.apply_static(
            body,
            state,
            &self.bodies[j],
            self.config.restitution_threshold,
            centered,
        ) {
            self.record_ccd_contact(hit, impulse, friction, approach, unique)?;
        }
        Ok(())
    }

    fn commit_static_batch<'a>(
        &mut self,
        hits: impl Iterator<Item = &'a Impact>,
        unique: bool,
    ) -> Result<(), PhysicsError> {
        for &hit in hits {
            self.commit_static_hit(hit, unique)?;
        }
        self.merge_ccd_contacts();
        Ok(())
    }

    // A compressed stack can accumulate penetration over many individually
    // sub-threshold steps. Keep existing, load-bearing static contacts inside
    // the same band without another broadphase pass. Only remove *additional*
    // intrusion, never depenetrate a pre-existing spawn overlap in one step.
    fn limit_static_compression(&mut self, skin: f32) {
        for c in &self.contacts {
            if c.is_sensor || !c.has_manifold || c.total_normal_impulse <= 0. {
                continue;
            }
            let a = c.body_a.index as usize;
            let b = c.body_b.index as usize;
            let enc = &self.solver_scratch.body_to_encoded;
            let (i, k, sign, scale) = if is_dynamic_state(enc[a]) {
                (a, b, -1., c.mass_scale.inv_mass[0])
            } else {
                (b, a, 1., c.mass_scale.inv_mass[1])
            };
            if !is_dynamic_state(enc[i])
                || enc[k] != STATIC_DUMMY_ENCODED
                || scale == 0.
                || self.is_bullet(i)
                || self
                    .body_slots
                    .get(k)
                    .is_none_or(|slot| slot.body_type() != BodyType::Static)
            {
                continue;
            }
            let sa = &self.shapes[c.key.shape_a as usize];
            let sb = &self.shapes[c.key.shape_b as usize];
            if sa.one_way.is_some() || sb.one_way.is_some() {
                continue;
            }
            let depth = c
                .manifold
                .points()
                .iter()
                .map(|p| -p.separation)
                .fold(0., max_f32);
            let travel = self.tip_travel(i);
            if travel > skin || depth + travel <= skin {
                continue;
            }
            let (_, ta, tb) = self.swept_fixture_pair(sa, sb);
            let patch = collide_validated_shapes_2d(&sa.shape, ta, &sb.shape, tb, 0.);
            let end = patch
                .points()
                .iter()
                .map(|p| -p.separation)
                .fold(0., max_f32);
            let excess = end - max_f32(depth, skin);
            if excess > 0. {
                let mobility = self.bodies[i].mobility();
                let mass = crate::body::projected_mass(mobility, patch.normal);
                if mass > 0. {
                    let slot = decode_state_index(enc[i]);
                    let shift = patch.normal * (sign * excess / mass);
                    let correction = crate::body::response(shift, mobility);
                    // A nearly locked axis must not amplify a small normal error.
                    if correction.length() <= skin {
                        self.solver_scratch.awake_states[slot].delta_pos += correction;
                    }
                }
            }
        }
    }

    pub(in crate::world) fn resolve_sweeps(
        &mut self,
        dt: f32,
        scheduler: &dyn TaskScheduler,
        filter: &dyn PureParallelContactFilter,
        hooks: Option<&dyn PhysicsHooks2d>,
    ) -> Result<(), PhysicsError> {
        self.ccd_contacts.clear();
        self.recasts.extra.contact_order.clear();
        self.ccd_hook_start = self.hook_cache.len();
        if [&self.awake_bvh, &self.static_bvh, &self.sleeping_bvh]
            .into_iter()
            .all(|tree| tree.active_count() == 0 && !tree.has_pending())
            && self.changed_shapes.is_empty()
            && self.one_way_count == 0
        {
            return Ok(());
        }
        let fine_thresh = max_f32(self.config.speculative_distance, self.config.linear_slop);
        let has_static = self.static_bvh.committed().leaf_count() != 0;
        if has_static {
            self.limit_static_compression(fine_thresh);
        }
        let fine_hooks = hooks.is_some() && self.hooked_shape_count > 0;
        let motion_bound = |body: &BodyData2d, st: &BodyState2d, travel: f32| {
            max_f32(
                st.delta_pos.length() + min_f32(2., travel) * body.sweep_extent,
                (body.lin_vel * dt).length(),
            )
        };
        let scratch = &self.solver_scratch;
        let bullets = scratch.need_sweep && scratch.awake_allow_fast_rot.contains(&true);
        // A transient overlap can be much shorter than the solid CCD slop.
        // Only solid-only worlds may use the solver's cached threshold gate.
        let sensor_pass = self.sensor_count != 0 || hooks.is_some();
        if !sensor_pass && !scratch.need_sweep && scratch.readonly_states.len() == 1 {
            // The solver caches only the width test. A negative cache entry
            // cannot rule out a crossing of the narrower speculative band.
            let fast = scratch.fast_static == Some(true)
                || ((has_static || scratch.fast_static.is_none())
                    && scratch.dynamic_awake_bodies.iter().any(|&id| {
                        let i = id as usize;
                        let (st, angle) = self.motion(i);
                        let body = &self.bodies[i];
                        let limit = if has_static {
                            min_f32(body.sweep_threshold, fine_thresh)
                        } else {
                            body.sweep_threshold
                        };
                        st.delta_pos.is_finite() && motion_bound(body, &st, angle) > limit
                    }));
            if !fast {
                return Ok(());
            }
        }
        // Build compact kinematic leaf table (and optional kinematic BVH when > 16 shapes).
        let mut has_stationary_kinematic = false;
        let mut has_moving_kinematic = false;
        self.recasts.extra.kinematic_leaves.clear();
        if self.solver_scratch.readonly_states.len() > 1 {
            for &i in &self.active {
                let enc = self.solver_scratch.body_to_encoded[i];
                if enc == STATIC_DUMMY_ENCODED || is_dynamic_state(enc) {
                    continue;
                }
                let (st, travel) = self.motion(i);
                let body_com = self.bodies[i].world_center;
                let mut id = self.bodies[i].first_shape;
                while let Some(s) = self.shapes.get(id as usize) {
                    let next = s.next_body_shape;
                    if s.alive && s.filter.matches(CollisionFilter::ALL) {
                        let start_pose = self.sweep_pose(s, Rot2::IDENTITY, Vec2::ZERO).0;
                        let start_aabb =
                            baryx_geom2d::compute_validated_aabb_2d(&s.shape, start_pose);
                        let pad = st.delta_pos.length()
                            + min_f32(travel, 2.) * radius(start_aabb, body_com);
                        let area = bounds(start_aabb, body_com, st.delta_pos, travel);
                        if !s.is_sensor {
                            has_moving_kinematic |= pad > 0.;
                            has_stationary_kinematic |= pad == 0.;
                            let (end_pose, end_position) = self.swept_fixture(s);
                            let end_aabb = if pad > 0. {
                                swept::fixture_bounds::<Pos>(
                                    s,
                                    end_pose,
                                    end_position,
                                    self.local_origin(),
                                )
                            } else {
                                start_aabb
                            };
                            let offset = arm(s, &self.bodies[i]);
                            let box_half_extents = match s.shape.primitive() {
                                Shape2d::Box(b) => Some(b.half_extents),
                                _ => None,
                            };
                            let local_com = start_pose.p - start_pose.q.rotate(offset);
                            let local_offset = start_pose.q.inv_rotate(start_pose.p - local_com);
                            self.recasts.extra.kinematic_leaves.push(KinematicLeaf {
                                shape_id: id,
                                filter: s.filter,
                                moving: pad > 0.,
                                swept_aabb: area,
                                end_aabb,
                                body_center: local_com,
                                delta: st.delta_pos,
                                signed_angle: st.signed_angle,
                                start_pose,
                                end_pose,
                                box_half_extents,
                                local_offset,
                                arm_len: offset.length(),
                            });
                        }
                    }
                    id = next;
                }
            }
            if self.recasts.extra.kinematic_leaves.len() > 1 {
                self.recasts
                    .extra
                    .kinematic_leaves
                    .sort_unstable_by_key(|leaf| leaf.shape_id);
            }
            if self.recasts.extra.kinematic_leaves.len() > KINEMATIC_LINEAR_LIMIT {
                self.recasts.extra.kinematic_bvh_leaves.clear();
                for (ki, leaf) in self.recasts.extra.kinematic_leaves.iter().enumerate() {
                    self.recasts.extra.kinematic_bvh_leaves.push(Bvh4Leaf2d {
                        bounds: leaf.swept_aabb,
                        filter: leaf.filter,
                        leaf_id: ki as u32,
                        tie_key: leaf.shape_id.into(),
                    });
                }
                self.recasts.extra.kinematic_bvh.rebuild_sah_with_scratch(
                    &self.recasts.extra.kinematic_bvh_leaves,
                    &mut self.sweep_scratch,
                );
            }
        }
        if has_moving_kinematic {
            self.screen_moving_walls(fine_thresh);
        }
        // Only build `sweep_bvh` when bullets (with dynamic CCD) or sensors need it;
        // fast slides and recasts build it lazily inside the TOI loop if triggered.
        let mut sweep_bvh_built = false;
        let dynamic_pairs = bullets && self.bullets_can_hit_awake();
        let query_awake = dynamic_pairs && self.config.enable_dynamic_ccd;
        if query_awake || sensor_pass {
            self.ensure_sweep_bvh(&mut sweep_bvh_built, hooks.is_some());
        }
        // Dynamic targets can park between sweeps. Reset only slots written by
        // the previous sweep, including those no longer in the active list.
        for i in self.blocked_slots.drain(..) {
            self.sweep_segments[i] = Segment::Free;
            self.final_solid_time[i] = 1.;
        }
        self.sweep_segments.resize(self.bodies.len(), Segment::Free);
        self.slides.clear();
        self.final_solid_time.resize(self.bodies.len(), 1.0);
        self.recasts
            .extra
            .blocked_bounds
            .resize(self.bodies.len(), empty_aabb());
        let dyn_count = self.solver_scratch.dynamic_awake_bodies.len();
        use core::sync::atomic::{AtomicBool, Ordering};
        let static_batch = !dynamic_pairs
            && hooks.is_none()
            && self.one_way_count == 0
            && self.sensor_count == 0
            && self.recasts.extra.kinematic_leaves.is_empty();
        let dependent = AtomicBool::new(false);
        let compound = AtomicBool::new(!self.compounds.0.is_empty());
        let initial = |world: &Self, id: u32| {
            let i = id as usize;
            let bullet = world.is_bullet(i);
            let (st, angular_travel) = world.motion(i);
            if !st.delta_pos.is_finite() {
                return None;
            }
            let body = &world.bodies[i];

            // The speculative-band extension only applies to static geometry.
            // Stationary kinematics keep their original width and hook gates.
            let bound = motion_bound(body, &st, angular_travel);
            let fast_stationary_kinematic =
                !bullet && (bound > body.sweep_threshold || (fine_hooks && bound > fine_thresh));
            let fast_static =
                fast_stationary_kinematic || (!bullet && has_static && bound > fine_thresh);
            let near_wall = has_moving_kinematic && world.recasts.extra.near_kinematic[i];
            if !bullet
                && !near_wall
                && world.one_way_count == 0
                && !(fast_static && has_static)
                && !(fast_stationary_kinematic && has_stationary_kinematic)
            {
                return None;
            }

            let path = Motion {
                travelled: Vec2::ZERO,
                rotation: Rot2::IDENTITY,
                delta: st.delta_pos,
                angle: st.signed_angle,
                elapsed: 0.,
                last: None,
            };
            Some((
                path,
                bullet,
                fast_static,
                fast_stationary_kinematic,
                angular_travel,
            ))
        };
        let parallel = hooks.is_none()
            && dyn_count >= self.config.min_parallel_color_constraints.max(CCD_BLOCK)
            && scheduler.worker_count() > 1;
        // One wall, one fixture per source, no dynamic targets. No second hit
        // can invalidate an earlier stop, so serial search needs no impact arena.
        if !parallel
            && static_batch
            && self.solver_scratch.single_fixture_sources
            && self.compounds.0.is_empty()
            && self.sleeping_bvh.committed().leaf_count() == 0
            && self.static_bvh.committed().leaf_count() == 1
        {
            for ordinal in 0..dyn_count {
                let id = self.solver_scratch.dynamic_awake_bodies[ordinal];
                if let Some((
                    path,
                    bullet,
                    fast_static,
                    fast_stationary_kinematic,
                    angular_travel,
                )) = initial(self, id)
                {
                    let opt = SweepOptions {
                        filter,
                        hooks: None,
                        bullet,
                        fast_static,
                        fast_stationary_kinematic,
                        angular_travel,
                        has_woken: false,
                        query_awake: false,
                    };
                    let mut only = None;
                    self.collect_impacts(id as usize, path, &opt, |hit| only = Some(hit));
                    if let Some(hit) = only {
                        self.commit_static_hit(hit, true)?;
                    }
                }
            }
            self.merge_ccd_contacts();
            return Ok(());
        }
        let mut hits = core::mem::take(&mut self.recasts.extra.impacts);
        hits.clear();
        let run_body =
            |world: &Self, id: u32, out: &mut Vec<Impact>, hooks: Option<&dyn PhysicsHooks2d>| {
                let Some((path, bullet, fast_static, fast_stationary_kinematic, angular_travel)) =
                    initial(world, id)
                else {
                    return;
                };
                let opt = SweepOptions {
                    filter,
                    hooks,
                    bullet,
                    fast_static,
                    fast_stationary_kinematic,
                    angular_travel,
                    has_woken: false,
                    query_awake,
                };
                let start = out.len();
                world.collect_impacts(id as usize, path, &opt, |hit| out.push(hit));
                if static_batch && start != out.len() {
                    let hit = &out[start];
                    if out.len() != start + 1 || !world.independent_static_hit(hit) {
                        dependent.store(true, Ordering::Relaxed);
                    } else if [hit.trigger, hit.surface].iter().any(|id| {
                        let shape = &world.shapes[id.index as usize];
                        shape.next_body_shape != u32::MAX
                            || world.bodies[shape.body_id.index as usize].first_shape != id.index
                    }) {
                        compound.store(true, Ordering::Relaxed);
                    }
                }
            };
        if parallel {
            let chunk_count = dyn_count.div_ceil(CCD_BLOCK);
            let mut chunks = core::mem::take(&mut self.recasts.extra.sweep_chunks);
            if chunks.len() < chunk_count {
                chunks.resize_with(chunk_count, Vec::new);
            }
            for chunk in &mut chunks[..chunk_count] {
                chunk.clear();
            }
            let par_res = baryx_core::disjoint::for_each_dense_chunk(
                &mut chunks[..chunk_count],
                1,
                baryx_core::scheduler::TaskKind::ContinuousCcd,
                scheduler,
                |base, slice| {
                    for (offset, out) in slice.iter_mut().enumerate() {
                        let start = (base + offset) * CCD_BLOCK;
                        let end = (start + CCD_BLOCK).min(dyn_count);
                        for &id in &self.solver_scratch.dynamic_awake_bodies[start..end] {
                            run_body(self, id, out, None);
                        }
                    }
                },
            );
            if let Err(err) = par_res {
                self.recasts.extra.sweep_chunks = chunks;
                self.recasts.extra.impacts = hits;
                return Err(err);
            }
            if static_batch && !dependent.load(Ordering::Relaxed) {
                // Preserve dense order and consume worker storage in place.
                let result = self.commit_static_batch(
                    chunks[..chunk_count].iter().flatten(),
                    !compound.load(Ordering::Relaxed),
                );
                self.recasts.extra.sweep_chunks = chunks;
                self.recasts.extra.impacts = hits;
                return result;
            }
            for chunk in &mut chunks[..chunk_count] {
                hits.append(chunk);
            }
            self.recasts.extra.sweep_chunks = chunks;
        } else {
            for &id in &self.solver_scratch.dynamic_awake_bodies {
                run_body(self, id, &mut hits, hooks);
            }
            if static_batch && !dependent.into_inner() {
                let result = self.commit_static_batch(hits.iter(), !compound.into_inner());
                self.recasts.extra.impacts = hits;
                return result;
            }
        }
        let mut order = core::mem::take(&mut self.sweep_hits);
        order.clear();
        order.extend(hits.iter().enumerate().map(|(i, h)| ImpactOrder::new(i, h)));
        let mut hits = ImpactQueue {
            order: BinaryHeap::from(order),
            arena: hits,
        };
        let mut recasts = self.recasts.take_active();
        recasts.counts.resize(self.bodies.len(), 0);
        recasts.charged.resize(self.bodies.len(), false);
        recasts.woken.clear();
        recasts.stopped.clear();
        recasts.touched.clear();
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
        let mut loop_err: Option<PhysicsError> = None;
        for _ in 0..max_pops {
            let Some(entry) = hits.order.pop() else {
                break;
            };
            let mut hit = hits.arena[entry.index];
            frontier = max_f32(frontier, hit.hit.fraction);
            hit.hit.fraction = frontier;
            let Some([i, j]) = self.current_impact_bodies(&hit) else {
                continue;
            };
            if !is_dynamic_state(self.solver_scratch.body_to_encoded[i]) {
                continue;
            }
            let hit = match self.accept_impact(hit, hooks) {
                Ok(Some(hit)) => hit,
                Ok(None) => continue,
                Err(err) => {
                    loop_err = Some(err);
                    break;
                }
            };
            let t = frontier;
            let first_slide = self.slides.len();
            if let Err(err) = self.commit_impact(i, j, hit, &mut recasts, true) {
                loop_err = Some(err);
                break;
            }

            // Both endpoints now have their new segments. Do not run hooks,
            // wake targets or apply impulses for a future slide prediction.
            let slide_count = self.slides.len();
            if first_slide < slide_count {
                self.ensure_sweep_bvh(&mut sweep_bvh_built, hooks.is_some());
            }
            for slide_idx in first_slide..slide_count {
                let slide_body = self.slides[slide_idx].body;
                let path = self.remaining_motion(slide_body, t);
                let bullet = self.is_bullet(slide_body);
                let opt = SweepOptions {
                    filter,
                    hooks,
                    bullet,
                    fast_static: true,
                    fast_stationary_kinematic: true,
                    angular_travel: 0.,
                    has_woken: !recasts.woken.is_empty(),
                    query_awake: true,
                };
                self.collect_impacts(slide_body, path, &opt, |hit| hits.push(hit));
            }
            if t < 1.
                && (query_awake
                    || !self.slides.is_empty()
                    || !recasts.woken.is_empty()
                    || (dynamic_pairs && self.is_bullet(j)))
            {
                self.ensure_sweep_bvh(&mut sweep_bvh_built, hooks.is_some());
                let opt = SweepOptions {
                    filter,
                    hooks,
                    bullet: true,
                    fast_static: false,
                    fast_stationary_kinematic: false,
                    angular_travel: 0.,
                    has_woken: !recasts.woken.is_empty(),
                    query_awake: true,
                };
                for body in [i, j] {
                    if self.sweep_segments[body] == Segment::Parked
                        && (body == i || hit.segments[1] != Segment::Parked)
                    {
                        self.recast_clamped(body, t, &opt, &mut hits, &mut recasts);
                    }
                }
                // A budget stop is at this dequeue's time, never a cast's
                // predicted TOI. Each stopped body becomes a target once.
                while let Some(body) = recasts.stopped.pop() {
                    // A conservative stop introduces another distinct obstacle.
                    recasts.finish_event();
                    self.stop_at(body, t, true);
                    self.recast_clamped(body, t, &opt, &mut hits, &mut recasts);
                }
            }
            recasts.finish_event();
        }
        if let Some(err) = loop_err {
            self.sweep_hits = hits.order.into_vec();
            self.recasts.extra.impacts = hits.arena;
            self.recasts.restore_active(recasts);
            return Err(err);
        }
        // Only the last popped time has been verified when the queue jams.
        // A newly frozen trajectory can obstruct a body with no queued hit.
        // Stop all unverified dynamics together before sampling the final suffix.
        if frontier < 1.
            && hits.order.iter().any(|entry| {
                self.current_impact_bodies(&hits.arena[entry.index])
                    .is_some()
            })
        {
            for k in 0..self.solver_scratch.dynamic_awake_bodies.len() {
                let i = self.solver_scratch.dynamic_awake_bodies[k] as usize;
                if self.sweep_segments[i] != Segment::Parked {
                    self.stop_at(i, frontier, false);
                }
            }
        }
        for id in 0..self.slides.len() {
            let i = self.slides[id].body;
            if self.sweep_segments[i] == Segment::Slide(id) {
                self.stop_at(i, 1., false);
            }
        }
        self.sweep_hits = hits.order.into_vec();
        self.recasts.extra.impacts = hits.arena;
        self.merge_ccd_contacts();
        if self.hook_cache.len() > self.ccd_hook_start {
            self.hook_cache.sort_unstable_by_key(|e| e.0);
        }
        self.recasts.restore_active(recasts);
        if self.config.enable_kinematic_containment && has_moving_kinematic {
            self.limit_carried_pairs(filter, hooks)?;
        }
        let mut sensor_hits = core::mem::take(&mut self.sweep_sensor_hits);
        self.collect_committed_sensors(filter, &mut sensor_hits, has_moving_kinematic, hooks);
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
            let pair_limit = self.limits.map_or(usize::MAX, |l| l.2);
            let mut emitted_passes = 0usize;
            for sh in &sensor_hits {
                let key = ContactKey2d::new(sh.sensor_idx, sh.visitor_idx);
                let existing = self.contacts.binary_search_by_key(&key, |c| c.key).ok();
                if existing.is_some_and(|idx| self.contacts[idx].touching) {
                    continue;
                }
                // A slow or non-bullet pair may never have entered the solid
                // queue. Resolve only confirmed crossings, once per pair, in
                // TOI order. Reuse all discrete and queued decisions.
                if let (Some(h), Some(normal)) = (hooks, sh.hook_normal) {
                    let material = match self.hook_cache.binary_search_by_key(&key, |e| e.0) {
                        Ok(i) => self.hook_cache[i].1,
                        Err(_) => {
                            let mut out = self.mix_contact_material(
                                &self.shapes[sh.sensor_idx as usize],
                                &self.shapes[sh.visitor_idx as usize],
                            );
                            let pair = ContactContext2d {
                                a: (sh.sensor_shape, sh.sensor_body),
                                b: (sh.visitor_shape, sh.visitor_body),
                                normal,
                                continuous: true,
                            };
                            if let Err(err) = self.run_impact_hooks(h, pair, &mut out) {
                                self.sweep_sensor_hits = sensor_hits;
                                return Err(err);
                            }
                            out
                        }
                    };
                    if material.mode != ContactResponseMode::Sensor {
                        continue;
                    }
                }
                let ss = &self.shapes[sh.sensor_idx as usize];
                let sv = &self.shapes[sh.visitor_idx as usize];
                let (sensor, ts, tv) = self.swept_fixture_pair(ss, sv);
                let mut end_m = collide_validated_shapes_2d(&ss.shape, ts, &sv.shape, tv, 0.0);
                let end_touching =
                    end_m.point_count > 0 && end_m.points().iter().any(|p| p.separation <= 0.0);
                if end_touching && !ss.is_sensor && !sv.is_sensor {
                    // A swept hook overlap that persists at the endpoint belongs
                    // in the same durable stream as a discrete sensor.
                    let was_touching = self
                        .next_contacts
                        .binary_search_by_key(&key, |c| c.key)
                        .is_ok_and(|i| self.next_contacts[i].is_sensor);
                    for p in end_m.points_mut() {
                        p.local_anchor_a =
                            ss.local_transform.p + ss.local_transform.q.rotate(p.local_anchor_a);
                        p.local_anchor_b =
                            sv.local_transform.p + sv.local_transform.q.rotate(p.local_anchor_b);
                        if Pos::DOUBLE {
                            p.point += sensor.local(self.local_origin());
                        }
                    }
                    let contact = ContactRecord2d {
                        key,
                        shape_a: sh.sensor_shape,
                        shape_b: sh.visitor_shape,
                        body_a: sh.sensor_body,
                        body_b: sh.visitor_body,
                        manifold: end_m,
                        touching: true,
                        was_touching,
                        is_sensor: true,
                        enable_hit_events: ss.enable_hit_events || sv.enable_hit_events,
                        ..Default::default()
                    };
                    if let Some(idx) = existing {
                        self.contacts[idx] = contact;
                    } else if let Err(err) = self.stage_ccd_contact(contact) {
                        self.sweep_sensor_hits = sensor_hits;
                        return Err(err);
                    }
                } else if !end_touching && (ss.is_sensor || sv.is_sensor || sh.toi < 1.) {
                    if emitted_passes >= pair_limit {
                        self.sweep_sensor_hits = sensor_hits;
                        return Err(PhysicsError::CapacityExceeded);
                    }
                    emitted_passes += 1;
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
        self.merge_ccd_contacts();
        Ok(())
    }

    // Wake publishes the entire circular sleep list into the awake tree.
    // Append the same suffix to the solver so finalization consumes each wake once.
    fn ensure_sweep_body(&mut self, index: usize, recasts: &mut ActiveRecasts) {
        if !is_dynamic_state(self.solver_scratch.body_to_encoded[index]) {
            let start = self.active.len();
            self.wake_body_internal(index);
            self.publish_edits();
            let scratch = &mut self.solver_scratch;
            for &i in &self.active[start..] {
                recasts.counts[i] = 0;
                recasts.woken.push(i);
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
    // This parallel follower has no predicted collision but would pass through
    // the leader if only the queued body stopped at the frontier.
    let follower = add(BodyDesc2d {
        linear_velocity: Vec2::X * 360.,
        ..BodyDesc2d::dynamic_at(Vec2::new(-1.5, 2.))
    });
    let sensor = world
        .create_body(BodyDesc2d {
            linear_velocity: Vec2::Y * 240.,
            ..BodyDesc2d::kinematic_at(Vec2::new(3.55, -1.2))
        })
        .unwrap();
    let mut sensor_shape = disk();
    sensor_shape.is_sensor = true;
    world.attach_shape(sensor, sensor_shape).unwrap();
    world
        .step_with_scheduler(1. / 60., &baryx_core::scheduler::InlineScheduler)
        .unwrap();
    assert_eq!(world.sweep_hits.len(), 71 - 64);
    let x = world.body_transform(later).unwrap().p.x;
    assert!(x > 0. && x < 5., "unchecked travel to {x}");
    assert!((world.body_transform(follower).unwrap().p.x - (x - 1.5)).abs() < 1e-5);
    assert!(
        world
            .events
            .sensors
            .iter()
            .filter(|e| e.visitor_body == later)
            .map(|e| e.entered)
            .eq([true, false]),
        "frontier x={x} {:?}",
        world.events.sensors
    );
}

#[test]
fn mid_sweep_wake_resets_recast_history_for_the_sleeping_component() {
    let mut w = World2d::try_with_config(Vec2::ZERO, SolverConfig::default()).unwrap();
    let mut disk = |desc| {
        let b = w.create_body(desc).unwrap();
        w.attach_shape(
            b,
            ShapeDesc2d::new(Shape2d::Circle(
                baryx_geom2d::Circle2d::try_new(0.1).unwrap(),
            )),
        )
        .unwrap();
        b
    };
    let sleeper = disk(BodyDesc2d::dynamic_at(Vec2::ZERO));
    let sibling = disk(BodyDesc2d::dynamic_at(Vec2::Y));
    disk(BodyDesc2d {
        is_bullet: true,
        linear_velocity: Vec2::X * 240.,
        ..BodyDesc2d::dynamic_at(-Vec2::X * 2.)
    });
    w.create_joint(JointDesc2d::distance(
        sleeper,
        sibling,
        Vec2::ZERO,
        Vec2::ZERO,
        1.,
    ))
    .unwrap();
    w.set_body_sleeping(sleeper, true).unwrap();
    w.recasts.counts.resize(w.bodies.len(), RECAST_BUDGET + 1);
    w.step(1. / 60.).unwrap();
    for id in [sleeper, sibling] {
        let i = id.index as usize;
        assert!(w.recasts.woken.contains(&i));
        assert_eq!(w.recasts.counts[i], 0);
    }
}

#[test]
fn non_bullet_rain_and_tumbler_skip_sweep_bvh_build() {
    // 1. RainChurn-like scene: thin static floor + 128 fast-falling non-bullet boxes.
    let mut rain = World2d::try_with_config(-Vec2::Y * 9.81, SolverConfig::default()).unwrap();
    let floor = rain
        .create_body(BodyDesc2d::static_at(Vec2::new(0., -0.05)))
        .unwrap();
    rain.attach_shape(
        floor,
        ShapeDesc2d::new(Shape2d::Box(
            baryx_geom2d::Box2d::try_new(Vec2::new(64., 0.05)).unwrap(),
        )),
    )
    .unwrap();
    let mut drops = Vec::new();
    for i in 0..128 {
        let x = ((i % 16) as f32 - 7.5) * 0.6;
        let y = 0.25 + (i / 16) as f32 * 0.55;
        let b = rain
            .create_body(BodyDesc2d {
                linear_velocity: -Vec2::Y * 12.,
                ..BodyDesc2d::dynamic_at(Vec2::new(x, y))
            })
            .unwrap();
        rain.attach_shape(
            b,
            ShapeDesc2d::new(Shape2d::Box(
                baryx_geom2d::Box2d::try_new(Vec2::splat(0.15)).unwrap(),
            )),
        )
        .unwrap();
        drops.push(b);
    }
    for _ in 0..6 {
        rain.step(1. / 60.).unwrap();
        assert!(
            rain.sweep_leaves.is_empty(),
            "static-only non-bullet rain should never build sweep_bvh"
        );
        assert_eq!(rain.sweep_bvh.leaf_count(), 0);
    }
    for b in drops {
        assert!(
            rain.body_transform(b).unwrap().p.y > 0.05,
            "drop tunneled through thin floor"
        );
    }

    // 2. Tumbler-like scene: 4 rotating kinematic walls + 128 dynamic bodies, 0 bullets, 0 sensors.
    let mut tumbler = World2d::try_with_config(-Vec2::Y * 9.81, SolverConfig::default()).unwrap();
    let rotor = tumbler
        .create_body(BodyDesc2d::kinematic_at(Vec2::ZERO))
        .unwrap();
    let side = 3.0_f32;
    for axis in [Vec2::X, Vec2::Y] {
        for sign in [-1., 1.] {
            let mut s = ShapeDesc2d::new(Shape2d::Box(
                baryx_geom2d::Box2d::try_new(Vec2::splat(side) - axis * (side - 0.25)).unwrap(),
            ));
            s.local_transform.p = axis * (sign * (side + 0.25));
            tumbler.attach_shape(rotor, s).unwrap();
        }
    }
    for i in 0..128 {
        let x = ((i % 16) as f32 - 7.5) * 0.34;
        let y = ((i / 16) as f32 - 3.5) * 0.34;
        let b = tumbler
            .create_body(BodyDesc2d::dynamic_at(Vec2::new(x, y)))
            .unwrap();
        tumbler
            .attach_shape(
                b,
                ShapeDesc2d::new(Shape2d::Box(
                    baryx_geom2d::Box2d::try_new(Vec2::splat(0.14)).unwrap(),
                )),
            )
            .unwrap();
    }
    for tick in 1..=6 {
        let angle = tick as f32 * (core::f32::consts::PI / 360.0);
        tumbler
            .set_kinematic_target(rotor, Vec2::ZERO, Rot2::from_radians(angle))
            .unwrap();
        tumbler.step(1. / 60.).unwrap();
        assert_eq!(tumbler.recasts.extra.kinematic_leaves.len(), 4);
        assert!(
            tumbler.sweep_leaves.is_empty(),
            "non-bullet 30 deg/s tumbler should skip sweep_bvh build"
        );
        assert_eq!(tumbler.sweep_bvh.leaf_count(), 0);
    }
}

#[test]
fn pure_spin_of_a_centered_disk_skips_static_sweeps() {
    let mut w = World2d::try_with_config(Vec2::ZERO, SolverConfig::default()).unwrap();
    let id = w.create_body(BodyDesc2d::dynamic_at(Vec2::ZERO)).unwrap();
    let disk = ShapeDesc2d::new(Shape2d::Circle(
        baryx_geom2d::Circle2d::try_new(0.5).unwrap(),
    ));
    w.attach_shape(id, disk.clone()).unwrap();
    w.set_body_velocity(id, Vec2::ZERO, 100.).unwrap();
    w.step(1. / 60.).unwrap();
    let b = &w.bodies[id.index as usize];
    assert!(b.max_extent > 0. && b.ang_vel > 0.);
    assert_eq!(b.sweep_extent, 0.);
    assert!(w.sweep_segments.is_empty());
    // Two offset disks rotate around their shared COM and must still sweep.
    let mut second = disk;
    second.local_transform.p = Vec2::X * 2.;
    w.attach_shape(id, second).unwrap();
    w.set_body_velocity(id, Vec2::ZERO, 100.).unwrap();
    w.step(1. / 60.).unwrap();
    assert!(w.bodies[id.index as usize].sweep_extent > 1.);
    assert!(!w.sweep_segments.is_empty());
}

#[test]
fn moving_wall_screen_rejects_interior_and_keeps_long_incoming_paths() {
    let mut world = World2d::try_with_config(Vec2::ZERO, SolverConfig::default()).unwrap();
    let mut k = BodyDesc2d::kinematic_at(Vec2::ZERO);
    k.rotation = Rot2::from_radians(core::f32::consts::FRAC_PI_4);
    k.angular_velocity = 0.5;
    let wall = world.create_body(k).unwrap();
    world
        .attach_shape(
            wall,
            ShapeDesc2d::new(Shape2d::Box(
                baryx_geom2d::Box2d::try_new(Vec2::new(8., 0.1)).unwrap(),
            )),
        )
        .unwrap();
    let disk = ShapeDesc2d::new(Shape2d::Circle(
        baryx_geom2d::Circle2d::try_new(0.1).unwrap(),
    ));
    let interior = world
        .create_body(BodyDesc2d::dynamic_at(Vec2::new(-2., 2.)))
        .unwrap();
    world.attach_shape(interior, disk.clone()).unwrap();
    let mut incoming = BodyDesc2d::dynamic_at(Vec2::new(-1., 1.));
    incoming.linear_velocity = Vec2::new(60., -60.);
    let fast = world.create_body(incoming).unwrap();
    world.attach_shape(fast, disk).unwrap();
    world.step(1. / 60.).unwrap();
    let mask = &world.recasts.extra.near_kinematic;
    assert!(!mask[interior.index as usize]);
    assert!(mask[fast.index as usize]);
    assert!(world.body_transform(fast).unwrap().p.length() > 0.18);
}
