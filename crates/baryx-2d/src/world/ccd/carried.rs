//! Prescribed support motion, follow-up sweeps and end-pose containment.
use super::*;
impl<Pos: WorldPos2> storage::World2d<Pos> {
    fn swept_pose(&self, s: &ShapeRecord2d) -> Transform2 {
        let i = s.body_id.index as usize;
        let body = &self.bodies[i];
        let st = self.motion(i).0;
        let q = st.delta_rot * body.transform.q * s.local_transform.q;
        Transform2 {
            p: body.world_center + st.delta_pos + q.rotate(arm(s, body)),
            q,
        }
    }

    // Motion of a prescribed support can close a whole chain of gaps after
    // the discrete rows were built. Limit excess *normal* displacement at
    // the proposed poses, distributing it by inverse mass, using per-pair
    // swept bounds and static-wall containment (`M4-P1-1`).
    pub(super) fn limit_carried_pairs(
        &mut self,
        region: Aabb2,
        kin_pad: f32,
        filter: &dyn PureParallelContactFilter,
        hooks: Option<&dyn PhysicsHooks2d>,
    ) -> Result<(), PhysicsError> {
        let mut pairs = core::mem::take(&mut self.candidate_pairs);
        let base = pairs.len();
        let spec_pad = Vec2::splat(max_f32(
            self.config.speculative_distance,
            self.config.linear_slop,
        ));
        // Compute local carried pad ONLY over non-bullet shapes near `region` so distant
        // bullets never bloat queries into O(N^2) all-pairs (`M4-P1-1`).
        let mut local_pad = kin_pad;
        let rough_region = Aabb2::new(
            region.min - Vec2::splat(kin_pad) - spec_pad,
            region.max + Vec2::splat(kin_pad) + spec_pad,
        );
        for leaf in self.awake_bvh.committed().leaves() {
            let s = &self.shapes[leaf.leaf_id as usize];
            if s.is_sensor || s.one_way.is_some() {
                continue;
            }
            let bi = s.body_id.index as usize;
            if self
                .body_slots
                .get(bi)
                .is_some_and(|slot| slot.flags() & body_flags::IS_BULLET != 0)
            {
                continue;
            }
            let (st, travel) = self.motion(bi);
            let swept = bounds(s.aabb, self.bodies[bi].world_center, st.delta_pos, travel);
            if rough_region.intersects(swept) {
                let p = st.delta_pos.length()
                    + min_f32(travel, 2.0) * radius(s.aabb, self.bodies[bi].world_center);
                local_pad = max_f32(local_pad, p);
            }
        }
        let query_pad = Vec2::splat(local_pad) + spec_pad;
        let active_region = Aabb2::new(region.min - query_pad, region.max + query_pad);

        for leaf in self.awake_bvh.committed().leaves() {
            let a = leaf.leaf_id;
            let sa = &self.shapes[a as usize];
            if sa.is_sensor || sa.one_way.is_some() {
                continue;
            }
            let bi_a = sa.body_id.index as usize;
            if self
                .body_slots
                .get(bi_a)
                .is_some_and(|slot| slot.flags() & body_flags::IS_BULLET != 0)
            {
                continue;
            }
            let (st_a, travel_a) = self.motion(bi_a);
            let swept_a = bounds(
                sa.aabb,
                self.bodies[bi_a].world_center,
                st_a.delta_pos,
                travel_a,
            );
            let swept_a_pad = Aabb2::new(swept_a.min - spec_pad, swept_a.max + spec_pad);
            if !active_region.intersects(swept_a_pad) {
                continue;
            }
            let search_a = Aabb2::new(swept_a_pad.min - query_pad, swept_a_pad.max + query_pad);
            self.awake_bvh.committed().query_aabb_with(
                search_a,
                sa.filter,
                self.config.simd_mode,
                |b| {
                    if a >= b {
                        return;
                    }
                    let sb = &self.shapes[b as usize];
                    let bi_b = sb.body_id.index as usize;
                    let key = ContactKey2d::new(a, b);
                    if sb.is_sensor
                        || sb.one_way.is_some()
                        || self
                            .body_slots
                            .get(bi_b)
                            .is_some_and(|slot| slot.flags() & body_flags::IS_BULLET != 0)
                        || self.allowed_pair(key, filter).is_none()
                    {
                        return;
                    }
                    if hooks.is_some() && self.disabled_pairs.binary_search(&key).is_ok() {
                        return;
                    }
                    let (st_b, travel_b) = self.motion(bi_b);
                    let swept_b = bounds(
                        sb.aabb,
                        self.bodies[bi_b].world_center,
                        st_b.delta_pos,
                        travel_b,
                    );
                    if !swept_a_pad.intersects(swept_b) {
                        return;
                    }
                    pairs.push((a, b));
                },
            );
            // Static-wall crusher containment: include static walls overlapping a carried dynamic
            // body's swept bounds so kinematic pistons cannot shove boxes through static walls.
            if is_dynamic_state(self.solver_scratch.body_to_encoded[bi_a]) {
                self.static_bvh.committed().query_aabb_with(
                    swept_a_pad,
                    sa.filter,
                    self.config.simd_mode,
                    |b| {
                        let sb = &self.shapes[b as usize];
                        let key = ContactKey2d::new(a, b);
                        if sb.is_sensor
                            || sb.one_way.is_some()
                            || !swept_a_pad.intersects(sb.aabb)
                            || self.allowed_pair(key, filter).is_none()
                        {
                            return;
                        }
                        if hooks.is_some() && self.disabled_pairs.binary_search(&key).is_ok() {
                            return;
                        }
                        pairs.push((key.shape_a, key.shape_b));
                    },
                );
            }
        }
        pairs[base..].sort_unstable();
        if pairs.len() > base {
            let mut write = base + 1;
            for read in (base + 1)..pairs.len() {
                if pairs[read] != pairs[write - 1] {
                    pairs[write] = pairs[read];
                    write += 1;
                }
            }
            pairs.truncate(write);
        }
        if let Some(hooks) = hooks {
            // The newly appended suffix is unique because the pairs are sorted and deduplicated.
            let cached = self.hook_cache.len();
            for &(a, b) in &pairs[base..] {
                let key = ContactKey2d::new(a, b);
                if let Ok(i) = self.hook_cache[..cached].binary_search_by_key(&key, |e| e.0) {
                    if !self.hook_cache[i].1.enabled {
                        self.disabled_pairs.push(key);
                    }
                    continue;
                }
                let sa = &self.shapes[a as usize];
                let sb = &self.shapes[b as usize];
                let ta = self.swept_pose(sa);
                let tb = self.swept_pose(sb);
                let patch = collide_shapes_2d(&sa.shape, ta, &sb.shape, tb, 0.);
                if patch.point_count == 0 {
                    continue;
                }
                let sid_a = ShapeId::from_raw(a, self.shape_ids.generation_of(a).unwrap_or(0));
                let sid_b = ShapeId::from_raw(b, self.shape_ids.generation_of(b).unwrap_or(0));
                let pair = ContactContext2d {
                    a: (sid_a, sa.body_id),
                    b: (sid_b, sb.body_id),
                    normal: patch.normal,
                    continuous: false,
                };
                let mut out = self.mix_contact_material(sa, sb);
                self.run_impact_hooks(hooks, pair, &mut out)?;
                self.hook_cache.push((key, out));
                if !out.enabled {
                    self.disabled_pairs.push(key);
                }
            }
            if self.hook_cache.len() > cached {
                self.hook_cache.sort_unstable_by_key(|e| e.0);
            }
            self.disabled_pairs.sort_unstable();
        }
        for _ in 0..16 {
            let mut worst = 0.;
            // Resolve dynamic pushes before prescribed walls, including rotating tumblers.
            for static_pass in [false, true] {
                for &(a, b) in &pairs[base..] {
                    if hooks.is_some()
                        && self
                            .disabled_pairs
                            .binary_search(&ContactKey2d::new(a, b))
                            .is_ok()
                    {
                        continue;
                    }
                    let (sa, sb) = (&self.shapes[a as usize], &self.shapes[b as usize]);
                    let has_wall = self
                        .body_slots
                        .get(sa.body_id.index as usize)
                        .is_some_and(|s| s.body_type() != BodyType::Dynamic)
                        || self
                            .body_slots
                            .get(sb.body_id.index as usize)
                            .is_some_and(|s| s.body_type() != BodyType::Dynamic);
                    if has_wall != static_pass {
                        continue;
                    }
                    let pose = |s: &ShapeRecord2d| {
                        let i = s.body_id.index as usize;
                        (
                            self.swept_pose(s),
                            self.solver_scratch.body_to_encoded[i],
                            self.bodies[i].mobility(),
                        )
                    };
                    let (ta, i, ma) = pose(sa);
                    let (tb, j, mb) = pose(sb);
                    if ma + mb == Vec2::ZERO
                        || !sa
                            .shape
                            .compute_aabb(ta)
                            .intersects(sb.shape.compute_aabb(tb))
                    {
                        continue;
                    }
                    let patch = collide_shapes_2d(&sa.shape, ta, &sb.shape, tb, 0.);
                    let depth = patch
                        .points()
                        .iter()
                        .map(|p| -p.separation)
                        .fold(0., max_f32);
                    let excess =
                        depth - penetration_budget(&sa.shape, &sb.shape, self.config.linear_slop);
                    if excess > 0. {
                        worst = max_f32(worst, excess);
                        let mass = crate::body::projected_mass(ma, patch.normal)
                            + crate::body::projected_mass(mb, patch.normal);
                        if mass == 0. {
                            continue;
                        }
                        let shift = patch.normal * (excess / mass);
                        let states = &mut self.solver_scratch.awake_states;
                        if is_dynamic_state(i) {
                            states[decode_state_index(i)].delta_pos -=
                                crate::body::response(shift, ma);
                        }
                        if is_dynamic_state(j) {
                            states[decode_state_index(j)].delta_pos +=
                                crate::body::response(shift, mb);
                        }
                    }
                }
            }
            if worst <= self.config.linear_slop {
                break;
            }
        }
        pairs.truncate(base);
        self.candidate_pairs = pairs;
        Ok(())
    }

    // A moving support may carry us into another obstacle. Sweep that
    // displacement too, stopping conservatively on an opposing plane.
    pub(super) fn follow_support(
        &mut self,
        i: usize,
        st: &mut BodyState2d,
        mut impact: Impact,
        free: Vec2,
        ctx: &mut FollowContext<'_>,
    ) -> Result<(), PhysicsError> {
        let opt = &SweepOptions {
            filter: ctx.filter,
            hooks: ctx.hooks,
            bullet: self
                .body_slots
                .get(i)
                .is_some_and(|slot| slot.flags() & body_flags::IS_BULLET != 0),
            fast_static: false,
            angular_travel: 0.,
        };
        let mut elapsed = impact.hit.fraction;
        for _ in 1..4 {
            let n = impact.hit.contact_normal;
            let j = self.shapes[impact.surface.index as usize].body_id.index as usize;
            let target = self.motion(j).0;
            let turn = Rot2::from_radians(target.signed_angle * (1. - elapsed));
            let remaining = target.delta_pos * (1. - elapsed) + turn.rotate(impact.support_arm)
                - impact.support_arm;
            let delta = match self.body_type(self.shapes[impact.surface.index as usize].body_id) {
                Some(BodyType::Dynamic) => free - st.delta_pos,
                Some(BodyType::Kinematic) => {
                    let motion = if impact.hit.status == ShapeCastStatus2d::IterationCap {
                        Vec2::ZERO
                    } else {
                        free - st.delta_pos
                    };
                    motion + n * max_f32(0., n.dot(remaining - motion))
                }
                _ => break,
            };
            let delta = self.bodies[i].linear_locks.mask(delta);
            if delta == Vec2::ZERO {
                break;
            }
            let path = Motion {
                center: self.bodies[i].world_center + st.delta_pos,
                rotation: st.delta_rot,
                delta,
                angle: 0.,
                elapsed,
                last: Some(impact.surface.index),
            };
            let mut hits = core::mem::take(&mut self.sweep_followups);
            hits.clear();
            let first = ctx.sensors.len();
            self.collect_impacts(i, path, opt, &mut hits, ctx.sensors);
            hits.sort_unstable_by(|a, b| b.cmp(a));
            self.sweep_followups = hits;
            let mut best = None;
            for k in 0..self.sweep_followups.len() {
                best = self.accept_impact(self.sweep_followups[k], opt.hooks)?;
                if best.is_some() {
                    break;
                }
            }
            let end = best.map_or(1., |next| elapsed + (1. - elapsed) * next.hit.fraction);
            for pass in &mut ctx.sensors[first..] {
                pass.segment_end = Some(end);
            }
            let Some(next) = best else {
                st.delta_pos += delta;
                break;
            };
            impact = next;
            let t = impact.hit.fraction;
            st.delta_pos += delta * t;
            elapsed = end;
            let j = self.shapes[impact.surface.index as usize].body_id.index as usize;
            let mut target = self.motion(j).0;
            if let Some((impulse, approach)) = impact.apply(
                &self.bodies[i],
                st,
                &self.bodies[j],
                &mut target,
                self.config.restitution_threshold,
            ) {
                self.record_ccd_contact(impact, impulse, approach);
            }
            if self
                .body_slots
                .get(j)
                .is_some_and(|s| s.body_type() == BodyType::Dynamic)
            {
                let slot = self.ensure_sweep_body(j);
                if !impact.frozen_target {
                    clamp_pose(&mut target, elapsed);
                    ctx.stopped.push((j, elapsed));
                }
                self.solver_scratch.awake_states[slot] = target;
                self.block_sweep(j, elapsed);
            }
            if delta.dot(impact.hit.contact_normal) < 0. {
                break;
            }
        }
        Ok(())
    }
}
