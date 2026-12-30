//! Prescribed support motion, follow-up sweeps and end-pose containment.
use super::*;
impl<Pos: WorldPos2> storage::World2d<Pos> {
    pub(super) fn swept_pose(&self, s: &ShapeRecord2d) -> Transform2 {
        let st = self.motion(s.body_id.index as usize).0;
        self.sweep_pose(s, st.delta_rot, st.delta_pos).0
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

    // Register only the proposed continuation. Its contacts and impulses
    // belong to the same chronological queue as the original free sweeps.
    pub(super) fn follow_support(
        &mut self,
        i: usize,
        st: &BodyState2d,
        impact: Impact,
        free: Vec2,
    ) {
        let start = impact.hit.fraction;
        let n = impact.hit.contact_normal;
        let depth = match impact.segments[0] {
            Segment::Slide(id) => {
                let prev = self.slides[id];
                if prev.depth >= 3 || prev.delta.dot(n) < 0. {
                    return;
                }
                prev.depth + 1
            }
            _ => 1,
        };
        if start >= 1. {
            return;
        }
        let support = self.shapes[impact.surface.index as usize].body_id;
        let delta = match self.body_type(support) {
            Some(BodyType::Dynamic) => free - st.delta_pos,
            Some(BodyType::Kinematic) => {
                let target = self.motion(support.index as usize).0;
                let turn = Rot2::from_radians(target.signed_angle * (1. - start));
                let remaining = target.delta_pos * (1. - start) + turn.rotate(impact.support_arm)
                    - impact.support_arm;
                let motion = if impact.hit.status == ShapeCastStatus2d::IterationCap {
                    Vec2::ZERO
                } else {
                    free - st.delta_pos
                };
                motion + n * max_f32(0., n.dot(remaining - motion))
            }
            _ => return,
        };
        let delta = self.bodies[i].linear_locks.mask(delta);
        if delta != Vec2::ZERO {
            let mut slide_bounds = empty_aabb();
            let lo_shift = delta.min(Vec2::ZERO);
            let hi_shift = delta.max(Vec2::ZERO);
            let mut id = self.bodies[i].first_shape;
            while let Some(s) = self.shapes.get(id as usize) {
                if s.alive {
                    let pose = self.sweep_pose(s, st.delta_rot, st.delta_pos).0;
                    let a = s.shape.compute_aabb(pose);
                    slide_bounds = Aabb2::new(
                        slide_bounds.min.min(a.min + lo_shift),
                        slide_bounds.max.max(a.max + hi_shift),
                    );
                }
                id = s.next_body_shape;
            }
            self.sweep_segments[i] = Segment::Slide(self.slides.len());
            self.slides.push(Slide {
                body: i,
                prefix: st.delta_pos,
                previous: impact.segments[0],
                start,
                end: 1.,
                delta,
                free,
                support: impact.surface.index,
                depth,
                bounds: slide_bounds,
            });
        }
    }
}
