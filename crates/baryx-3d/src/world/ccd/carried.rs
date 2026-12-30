use super::*;

impl<P: WorldPos3> World3dCore<P> {
    // A moving support can drive a chain of non-bullets together beyond
    // the speculative contact range. Recheck the swept candidates at their
    // published endpoints. Spend only the excess normal displacement, with
    // the same inverse-mass split and axis locks as for an impact.
    pub(super) fn limit_carried_pairs(
        &mut self,
        filter: &dyn PureParallelContactFilter,
        hooks: Option<&dyn PhysicsHooks3d>,
    ) -> Res {
        if self.broad.ccd.moving.moving_kinematic_bounds.is_none() {
            return Ok(());
        }
        self.seed_fast_carried_contacts();
        self.begin_carried_projection()?;
        let tol = max_f32(1e-4, self.s.config.linear_slop * 0.25);
        let mut any_projected = false;
        for iter in 0..16 {
            let mut worst = 0.;
            self.broad.ccd.carried_next.fill(false);
            // Iter 0: run wall pass FIRST from individual kinematic walls outward
            // (with local OBB culling for Box3d walls) plus any CCD-carried bodies.
            // Subsequent iterations only test bodies shifted in the dirty frontier.
            self.gather_carried_walls(iter == 0, filter)?;
            for k in 0..self.broad.ccd.carried.len() {
                let pair = self.broad.ccd.carried[k];
                let ex = self.project_carried_pair(pair, hooks)?;
                if ex > 0. {
                    any_projected = true;
                    worst = max_f32(worst, ex);
                }
            }
            if iter == 0 && !any_projected && !self.broad.ccd.carried_moved.iter().any(|&m| m) {
                return Ok(());
            }
            // Dynamic propagation: ONLY bodies in `carried_moved` (shifted by excess > 0
            // or CCD-carried) query dynamic neighbors, caching active-frontier pairs until
            // a body's cumulative shift since last gather exceeds speculative_distance * 0.5.
            self.gather_carried_dynamics(filter)?;
            for k in 0..self.broad.ccd.carried_dyn_pairs.len() {
                let pair = self.broad.ccd.carried_dyn_pairs[k];
                let (sa, sb) = (
                    self.s.slot(self.s.by_index(pair.0.index).owner)?,
                    self.s.slot(self.s.by_index(pair.1.index).owner)?,
                );
                let (ia, ib) = (sa.local_index as usize, sb.local_index as usize);
                if !self.broad.ccd.carried_moved[ia] && !self.broad.ccd.carried_moved[ib] {
                    continue;
                }
                let ex = self.project_carried_pair(pair, hooks)?;
                if ex > 0. {
                    any_projected = true;
                    worst = max_f32(worst, ex);
                }
            }
            if worst <= tol {
                break;
            }
            ::core::mem::swap(
                &mut self.broad.ccd.carried_moved,
                &mut self.broad.ccd.carried_next,
            );
        }
        if !any_projected {
            return Ok(());
        }
        self.clamp_carried_motion(filter, hooks)
    }

    // Seed awake dynamic bodies already in discrete contact with a moving kinematic
    // ONLY when the dynamic body's displacement exceeded speculative_distance (so
    // fast discrete-contact pistons propagate into neighbors without pulling resting
    // tumbler shells into the dynamic frontier unless the wall pass actually shifts them).
    fn seed_fast_carried_contacts(&mut self) {
        let scratch = &mut self.broad.ccd;
        let spec = max_f32(
            self.s.config.speculative_distance,
            self.s.config.linear_slop,
        );
        let spec_sq = spec * spec;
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
            let seed_dyn = |slot: BodySlot, scratch: &mut CcdScratch| {
                let idx = slot.local_index as usize;
                if slot.body_type() == BodyType::Dynamic
                    && slot.set_index == SET_AWAKE
                    && idx < scratch.carried_bodies.len()
                    && scratch.states[idx].delta_pos.length_squared() > spec_sq
                {
                    scratch.carried_bodies[idx] = true;
                }
            };
            if is_moving_kin(sa) {
                seed_dyn(sb, scratch);
            } else if is_moving_kin(sb) {
                seed_dyn(sa, scratch);
            }
        }
    }

    fn begin_carried_projection(&mut self) -> Res {
        let scratch = &mut self.broad.ccd;
        let state_len = scratch.states.len();
        scratch.before_projection.clear();
        scratch
            .before_projection
            .extend(scratch.states.iter().map(|v| v.delta_pos));
        scratch.carried_moved.clone_from(&scratch.carried_bodies);
        // Seed fast free-falling / high-relative-speed non-bullet dynamics inside
        // a matching-filter moving kinematic region whose displacement relative
        // to that specific matching moving kinematic exceeds 1.5x speculative_distance
        // (evaluating per matching kinematic avoids action-at-a-distance from unrelated
        // faraway kinematics while excluding bodies co-moving with a rotating tumbler).
        if let Some(region) = scratch.moving.moving_kinematic_bounds {
            let awake = &self.s.sets.awake_set;
            let fast_rel = max_f32(
                self.s.config.speculative_distance * 1.5,
                self.s.config.linear_slop * 2.0,
            );
            let fast_rel_sq = fast_rel * fast_rel;
            let kin_bodies = &scratch.moving.moving_kinematic_bodies;
            for (i, b) in awake.sims.iter().enumerate() {
                if scratch.carried_moved[i] {
                    continue;
                }
                let slot = self.s.slot(b.id)?;
                if slot.body_type() != BodyType::Dynamic
                    || slot.flags() & body_flags::IS_BULLET != 0
                {
                    continue;
                }
                let dp = scratch.states[i].delta_pos;
                let mut cursor = b.head;
                'shapes: while let Some(id) = cursor {
                    let sh = self.s.by_index(id.index);
                    cursor = sh.next;
                    let d = sh.data();
                    if d.is_sensor || d.shape.is_empty() {
                        continue;
                    }
                    let sb = self.s.bounds(sh);
                    if !region.intersects(sb) {
                        continue;
                    }
                    for &(bounds, filter, ki) in kin_bodies {
                        if !filter.matches(d.filter) || !bounds.intersects(sb) {
                            continue;
                        }
                        let kb = &awake.sims[ki];
                        if self.s.ignored.contains(b.id, kb.id)
                            || self
                                .broad
                                .suppressed
                                .binary_search(&sorted(b.id, kb.id))
                                .is_ok()
                        {
                            continue;
                        }
                        let kst = scratch.states[ki];
                        let r = b.position.sub_to_f32(kb.position);
                        let kin_step = kst.delta_pos + (kst.delta_rot.rotate(r) - r);
                        if (dp - kin_step).length_squared() > fast_rel_sq {
                            scratch.carried_moved[i] = true;
                            break 'shapes;
                        }
                    }
                }
            }
        }
        scratch.carried_next.clear();
        scratch.carried_next.resize(state_len, false);
        scratch.carried_gathered.clear();
        scratch.carried_gathered.resize(state_len, false);
        scratch.carried_gather_pos.clear();
        scratch.carried_gather_pos.resize(state_len, Vec3::ZERO);
        scratch.carried_gather_shift.clear();
        scratch.carried_gather_shift.resize(state_len, 0.0);
        scratch.carried_max_shift = 0.0;
        scratch.carried_dyn_pairs.clear();
        Ok(())
    }

    fn gather_carried_walls(&mut self, first: bool, filter: &dyn PureParallelContactFilter) -> Res {
        let mode = self.s.config.simd_mode;
        let slop = self.s.config.linear_slop;
        let scratch = &mut self.broad.ccd;
        let moving = &scratch.moving;
        let pairs = &mut scratch.carried;
        pairs.clear();
        let awake_sims = &self.s.sets.awake_set.sims;
        if first {
            // Query from individual kinematic walls outward (with exact Box3d local OBB cull
            // precomputed once per wall) instead of using the hollow union AABB of all walls.
            for kleaf in &moving.kinematic_leaves {
                let kidx = moving.targets[kleaf.leaf_id as usize].0;
                let wall_sh = self.s.by_index(kidx);
                let wall_slot = self.s.slot(wall_sh.owner)?;
                let wall_sim = self.s.sim(wall_slot);
                let mut wall_end = *wall_sim;
                (wall_end.position, wall_end.rotation) = wall_sim.target.unwrap_or_else(|| {
                    wall_sim.integrated_pose(scratch.states[wall_slot.local_index as usize])
                });
                let wall_area = proxy_bounds(&wall_end, wall_sh.data(), slop);
                let wall_box = match wall_sh.data().shape.baked() {
                    Shape3d::Box(cube) => {
                        let t = wall_sh.data().local_transform;
                        let h = cube.half_extents + Vec3::splat(slop);
                        Some((
                            wall_end.position,
                            wall_end.rotation,
                            t,
                            (wall_end.rotation * t.q).conjugate(),
                            Aabb3::new(-h, h),
                        ))
                    }
                    _ => None,
                };
                moving.visit(
                    self.layers.awake.committed(),
                    wall_area,
                    kleaf.filter,
                    mode,
                    true,
                    |j, _| {
                        let sh = self.s.by_index(j);
                        let Ok(slot) = self.s.slot(sh.owner) else {
                            return;
                        };
                        if sh.owner == wall_sh.owner
                            || slot.body_type() != BodyType::Dynamic
                            || slot.flags() & body_flags::IS_BULLET != 0
                        {
                            return;
                        }
                        let i = slot.local_index as usize;
                        let mut body = *self.s.sim(slot);
                        (body.position, body.rotation) = body.integrated_pose(scratch.states[i]);
                        if let Some((wp, wq, wt, inv_wq, local_box)) = wall_box {
                            let center = wq.inv_rotate(body.position.sub_to_f32(wp)) - wt.p;
                            let local = Transform3 {
                                p: wt.q.inv_rotate(
                                    center
                                        + wq.inv_rotate(
                                            body.rotation.rotate(sh.data().local_transform.p),
                                        ),
                                ),
                                q: inv_wq * (body.rotation * sh.data().local_transform.q),
                            };
                            if !sh.data().shape.compute_aabb(local).intersects(local_box) {
                                return;
                            }
                        }
                        let (a, b) = if sh.id < wall_sh.id {
                            (sh, wall_sh)
                        } else {
                            (wall_sh, sh)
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
        }
        // Also check bodies in the dirty frontier (`carried_moved`) against kinematic walls
        // at their current endpoints (covers CCD-carried bodies whose endpoints moved outside
        // their original swept AABBs on iter 0, and shifted bodies on iter > 0).
        for (i, b) in awake_sims.iter().enumerate() {
            if !scratch.carried_moved[i] {
                continue;
            }
            let slot = self.s.slot(b.id)?;
            if slot.body_type() != BodyType::Dynamic || slot.flags() & body_flags::IS_BULLET != 0 {
                continue;
            }
            let mut body = *b;
            (body.position, body.rotation) = body.integrated_pose(scratch.states[i]);
            let mut cursor = b.head;
            while let Some(id) = cursor {
                let sh = self.s.shape(id)?;
                cursor = sh.next;
                let d = sh.data();
                if d.is_sensor || d.shape.is_empty() {
                    continue;
                }
                let area = proxy_bounds(&body, d, slop);
                moving.visit(
                    self.layers.awake.committed(),
                    area,
                    d.filter,
                    mode,
                    false,
                    |j, _| {
                        let other = self.s.by_index(j);
                        let Ok(target) = self.s.slot(other.owner) else {
                            return;
                        };
                        if sh.owner == other.owner || target.body_type() != BodyType::Kinematic {
                            return;
                        }
                        if let Shape3d::Box(cube) = other.data().shape.baked() {
                            let wall = self.s.sim(target);
                            let (p, q) = wall.target.unwrap_or_else(|| {
                                wall.integrated_pose(scratch.states[target.local_index as usize])
                            });
                            let t = other.data().local_transform;
                            let center = q.inv_rotate(body.position.sub_to_f32(p)) - t.p;
                            let local = Transform3 {
                                p: t.q.inv_rotate(
                                    center
                                        + q.inv_rotate(body.rotation.rotate(d.local_transform.p)),
                                ),
                                q: (q * t.q).conjugate() * (body.rotation * d.local_transform.q),
                            };
                            let h = cube.half_extents + Vec3::splat(slop);
                            if !d.shape.compute_aabb(local).intersects(Aabb3::new(-h, h)) {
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
        }
        pairs.sort_unstable();
        pairs.dedup();
        Ok(())
    }

    fn gather_carried_dynamics(&mut self, filter: &dyn PureParallelContactFilter) -> Res {
        let mode = self.s.config.simd_mode;
        let spec = max_f32(
            self.s.config.linear_slop,
            self.s.config.speculative_distance,
        );
        // Re-gather when either this body moved > 0.25*spec since its last gather OR
        // the global max projection shift grew by > 0.25*spec (so opposing two-sided pushes
        // always expand the query against pre-projection swept leaves before colliding).
        let quarter_spec = spec * 0.25;
        let quarter_spec_sq = quarter_spec * quarter_spec;
        let scratch = &mut self.broad.ccd;
        let max_shift = scratch.carried_max_shift;
        // `proxy_bounds(d)` expands each side by `d * 0.5`; passing `2 * (spec + max_shift)`
        // guarantees per-side padding >= `spec + max_shift`, covering two-sided shifts.
        let gather_pad = 2.0 * (spec + max_shift);
        let moving = &scratch.moving;
        let pairs = &mut scratch.carried_dyn_pairs;
        let awake_sims = &self.s.sets.awake_set.sims;
        let mut added = false;
        for (i, b) in awake_sims.iter().enumerate() {
            if !scratch.carried_moved[i] {
                continue;
            }
            let cur_pos = scratch.states[i].delta_pos;
            if scratch.carried_gathered[i]
                && (cur_pos - scratch.carried_gather_pos[i]).length_squared() <= quarter_spec_sq
                && max_shift <= scratch.carried_gather_shift[i] + quarter_spec
            {
                continue;
            }
            let slot = self.s.slot(b.id)?;
            if slot.body_type() != BodyType::Dynamic || slot.flags() & body_flags::IS_BULLET != 0 {
                continue;
            }
            scratch.carried_gathered[i] = true;
            scratch.carried_gather_pos[i] = cur_pos;
            scratch.carried_gather_shift[i] = max_shift;
            let mut body = *b;
            (body.position, body.rotation) = body.integrated_pose(scratch.states[i]);
            let mut cursor = b.head;
            while let Some(id) = cursor {
                let sh = self.s.shape(id)?;
                cursor = sh.next;
                let d = sh.data();
                if d.is_sensor || d.shape.is_empty() {
                    continue;
                }
                let area = proxy_bounds(&body, d, gather_pad);
                moving.visit(
                    self.layers.awake.committed(),
                    area,
                    d.filter,
                    mode,
                    true,
                    |j, _| {
                        let other = self.s.by_index(j);
                        let Ok(target) = self.s.slot(other.owner) else {
                            return;
                        };
                        if sh.owner == other.owner
                            || target.body_type() != BodyType::Dynamic
                            || target.flags() & body_flags::IS_BULLET != 0
                        {
                            return;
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
                            added = true;
                        }
                    },
                );
            }
        }
        if added {
            pairs.sort_unstable();
            pairs.dedup();
        }
        Ok(())
    }

    // Resolve one ordered pair and return the excess used for the convergence test.
    fn project_carried_pair(
        &mut self,
        (a, b): (ShapeId, ShapeId),
        hooks: Option<&dyn PhysicsHooks3d>,
    ) -> Res<f32> {
        let mode = self.s.config.simd_mode;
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
            let tf = LocalFrameCollider3d::new(&endpoint, shape, origin.to_dvec3());
            (tf, mask(Vec3::splat(body.inv_mass), slot.locked_axes().0))
        };
        let (fa, ma) = pose(sa, a.data());
        let (fb, mb) = pose(sb, b.data());
        let (ta, tb) = (fa.pose, fb.pose);
        let (da, db) = (fa.shape(a.data()), fb.shape(b.data()));
        if !da.compute_aabb(ta).intersects(db.compute_aabb(tb)) {
            return Ok(0.);
        }
        if self.s.passage.ignores(a.id, b.owner)
            || self.s.passage.ignores(b.id, a.owner)
            || self.s.passage.behind_surface(
                a.id,
                fa.surface,
                fa.plane(),
                db,
                tb,
                self.s.config.linear_slop,
            )
            || self.s.passage.behind_surface(
                b.id,
                fb.surface,
                fb.plane(),
                da,
                ta,
                self.s.config.linear_slop,
            )
        {
            return Ok(0.);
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
                    return Ok(0.);
                }
                excess = -edit.separation - budget;
                n = edit.normal;
                ma = ma * edit.mass_scale.inv_mass[0];
                mb = mb * edit.mass_scale.inv_mass[1];
                mass = n.dot(product(ma + mb, n));
                if excess <= 0. || mass <= 0. {
                    return Ok(0.);
                }
            }
            self.shift_carried_endpoints(i, j, ma, mb, n, excess / mass)?;
            return Ok(excess);
        }
        Ok(0.)
    }

    fn shift_carried_endpoints(
        &mut self,
        i: usize,
        j: usize,
        ma: Vec3,
        mb: Vec3,
        n: Vec3,
        distance: f32,
    ) -> Res {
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
            let shift_a =
                (self.broad.ccd.states[i].delta_pos - self.broad.ccd.before_projection[i]).length();
            self.broad.ccd.carried_max_shift = max_f32(self.broad.ccd.carried_max_shift, shift_a);
        }
        if db_shift != Vec3::ZERO {
            self.broad.ccd.states[j].delta_pos += db_shift;
            self.broad.ccd.carried_next[j] = true;
            self.broad.ccd.carried_moved[j] = true;
            let shift_b =
                (self.broad.ccd.states[j].delta_pos - self.broad.ccd.before_projection[j]).length();
            self.broad.ccd.carried_max_shift = max_f32(self.broad.ccd.carried_max_shift, shift_b);
        }
        Ok(())
    }

    fn clamp_carried_motion(
        &mut self,
        filter: &dyn PureParallelContactFilter,
        hooks: Option<&dyn PhysicsHooks3d>,
    ) -> Res {
        let mode = self.s.config.simd_mode;
        let state_len = self.broad.ccd.states.len();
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
            // Recast the projection from the same compensated fixture frame
            // used by the primary sweep, including its integrated rotation.
            let mut cursor = body.head;
            let mut fraction = 1.;
            while let Some(id) = cursor {
                let sh = self.s.shape(id)?;
                cursor = sh.next;
                let d = sh.data();
                if d.is_sensor || d.shape.is_concave() || d.shape.is_empty() {
                    continue;
                }
                let (origin, mut ta) = sweep_frame(&body, d);
                let local = d.local_transform.p - body.center;
                ta.p += start + (rotation.rotate(local) - body.rotation.rotate(local));
                ta.q = rotation * d.local_transform.q;
                let bb = d.shape.compute_aabb(ta);
                let area = Aabb3::from_f64_offset(
                    bb.union(Aabb3::new(bb.min + delta, bb.max + delta)),
                    origin,
                );
                let mut error = None;
                let mut test = |j| {
                    let other = self.s.by_index(j);
                    let Some(wall) = carried_wall(
                        &self.s,
                        &self.broad.ccd.states,
                        &self.broad.suppressed,
                        sh,
                        other,
                        ta,
                        delta,
                        origin,
                        filter,
                    ) else {
                        return;
                    };
                    let dc = other.data();
                    geom::visit_pivot_hits_3d(
                        &d.shape,
                        ta,
                        delta,
                        Vec3::ZERO,
                        Vec3::ZERO,
                        wall.shape(dc),
                        wall.pose,
                        Vec3::ZERO,
                        Vec3::ZERO,
                        fraction,
                        mode,
                        |h| {
                            if delta.dot(h.contact_normal) >= 0. || h.fraction >= fraction {
                                return;
                            }
                            if let Some(hook) = hooks {
                                match carried_hit_solves(
                                    &self.s,
                                    self.combiners,
                                    &mut self.broad.hook_cache,
                                    hook,
                                    [sh, other],
                                    origin,
                                    h,
                                ) {
                                    Ok(true) => (),
                                    Ok(false) => return,
                                    Err(e) => {
                                        error = Some(e);
                                        return;
                                    }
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
}

#[allow(clippy::too_many_arguments)]
fn carried_wall<P: WorldPos3>(
    s: &State<P>,
    states: &[BodyState3d],
    suppressed: &[(BodyId, BodyId)],
    sh: &ShapeSlot3d,
    other: &ShapeSlot3d,
    ta: Transform3,
    delta: Vec3,
    origin: DVec3,
    filter: &dyn PureParallelContactFilter,
) -> Option<LocalFrameCollider3d> {
    let d = sh.data();
    let dc = other.data();
    let Ok(slot) = s.slot(other.owner) else {
        return None;
    };
    if dc.is_sensor
        || !dc.filter.matches(d.filter)
        || s.ignored.contains(sh.owner, other.owner)
        || suppressed
            .binary_search(&sorted(sh.owner, other.owner))
            .is_ok()
    {
        return None;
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
        return None;
    }
    let mut wall = *s.sim(slot);
    match slot.body_type() {
        BodyType::Static => (),
        BodyType::Kinematic if slot.set_index == SET_AWAKE => {
            (wall.position, wall.rotation) = wall
                .target
                .unwrap_or_else(|| wall.integrated_pose(states[slot.local_index as usize]));
        }
        _ => return None,
    }
    let tb = LocalFrameCollider3d::new(&wall, dc, origin);
    if s.passage.ignores(other.id, sh.owner)
        || s.passage.behind_surface(
            other.id,
            tb.surface,
            tb.plane(),
            &d.shape,
            ta,
            s.config.linear_slop,
        )
    {
        return None;
    }
    // Endpoint contacts were resolved in the wall pass. A short
    // correction cannot traverse a box wall, and recasting it from
    // an initial overlap can undo the other wall's corner correction.
    if slot.body_type() == BodyType::Kinematic
        && matches!(dc.shape.baked(), Shape3d::Box(_))
        && delta.length_squared() < width(&dc.shape) * width(&dc.shape)
    {
        return None;
    }
    Some(tb)
}

// Keep canonical shape order for the hook while the cast is query-first.
fn carried_hit_solves<P: WorldPos3>(
    s: &State<P>,
    combiners: hooks::MaterialCombiners,
    cache: &mut hooks::HookCache,
    hook: &dyn PhysicsHooks3d,
    [query, wall]: [&ShapeSlot3d; 2],
    origin: DVec3,
    hit: ShapeCastHit3d,
) -> Res<bool> {
    let (a, b, normal) = if query.id < wall.id {
        (query, wall, -hit.contact_normal)
    } else {
        (wall, query, hit.contact_normal)
    };
    let materials = [a, b].map(|slot| {
        if slot.id == query.id {
            slot.data().material_id
        } else {
            subshape_material(slot.data(), hit.subshape)
        }
    });
    let mut edit = SolverContact3d::from_slots(
        a,
        b,
        normal,
        hit.separation,
        materials,
        &s.materials,
        combiners,
    )?;
    edit.positions[0] =
        origin.offset(hit.witness_query + (hit.witness_target - hit.witness_query) * 0.5);
    Ok(cache
        .apply(hook, edit, 0, s.passage.get(edit.shapes))?
        .solves())
}
