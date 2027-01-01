//! Prescribed support motion, follow-up sweeps, and optional post-CCD kinematic containment.
//!
//! With kinematic containment enabled, first project moving walls at the proposed
//! poses. Handle simultaneous gap closures in the boundary layer directly, without
//! building a dynamic sweep tree. Carries, fast support contacts and actual
//! position corrections start propagation. Recheck the walls after each dynamic pass
//! so a last-iteration push cannot leave the boundary unchecked.
//!
//! The bounded projection adjusts positions only. Disabling it leaves ordinary
//! discrete solving, continuous impacts, and support slides enabled.
use super::*;

/// Reusable active-set state for post-CCD kinematic containment projection.
///
/// Keeps dense frontier/next masks, sparse active body lists, and initial
/// kinematic wall pairs synchronized so reservation, iteration swaps, and
/// cleanup remain atomic across steps.
#[derive(Clone, Debug, Default)]
pub(super) struct CarriedFrontier {
    frontier_mask: Vec<bool>,
    frontier: Vec<usize>,
    next_mask: Vec<bool>,
    next_list: Vec<usize>,
    pub(super) far: Vec<usize>,
    endpoints: Vec<Option<Aabb2>>,
    closure_mask: Vec<bool>,
    supported_mask: Vec<bool>,
    enclosures: Vec<(u32, Aabb2, u32)>,
    pub(super) closure_visitors: Vec<u32>,
    pub(super) wall_pairs: Vec<(u32, u32)>,
}

impl CarriedFrontier {
    pub(super) fn try_reserve(
        &mut self,
        bodies: usize,
        shapes: usize,
        pairs: usize,
    ) -> Result<(), PhysicsError> {
        reserve_vec(&mut self.frontier_mask, bodies)?;
        reserve_vec(&mut self.frontier, bodies)?;
        reserve_vec(&mut self.next_mask, bodies)?;
        reserve_vec(&mut self.next_list, bodies)?;
        reserve_vec(&mut self.far, bodies)?;
        reserve_vec(&mut self.endpoints, shapes)?;
        reserve_vec(&mut self.closure_mask, shapes)?;
        reserve_vec(&mut self.supported_mask, bodies)?;
        reserve_vec(&mut self.enclosures, shapes)?;
        reserve_vec(&mut self.closure_visitors, shapes)?;
        reserve_vec(&mut self.wall_pairs, pairs)?;
        Ok(())
    }

    fn prepare(&mut self, n_bodies: usize) {
        if self.frontier_mask.len() < n_bodies {
            self.frontier_mask.resize(n_bodies, false);
        }
        if self.next_mask.len() < n_bodies {
            self.next_mask.resize(n_bodies, false);
        }
        self.supported_mask.clear();
        self.supported_mask.resize(n_bodies, false);
        self.frontier.clear();
        self.next_list.clear();
        self.wall_pairs.clear();
    }

    #[inline]
    fn mark_frontier(&mut self, bi: usize) {
        mark_body(&mut self.frontier_mask, &mut self.frontier, bi);
    }

    fn promote_next_to_frontier(&mut self) {
        for bi in self.next_list.drain(..) {
            self.next_mask[bi] = false;
            mark_body(&mut self.frontier_mask, &mut self.frontier, bi);
        }
    }

    fn advance_iteration(&mut self) -> bool {
        for i in self.frontier.drain(..) {
            self.frontier_mask[i] = false;
        }
        core::mem::swap(&mut self.frontier_mask, &mut self.next_mask);
        core::mem::swap(&mut self.frontier, &mut self.next_list);
        !self.frontier.is_empty()
    }

    fn clear_masks(&mut self) {
        for i in self.frontier.drain(..) {
            self.frontier_mask[i] = false;
        }
        for i in self.next_list.drain(..) {
            self.next_mask[i] = false;
        }
    }
}

#[inline]
fn mark_body(mask: &mut [bool], list: &mut Vec<usize>, bi: usize) {
    if !mask[bi] {
        mask[bi] = true;
        list.push(bi);
    }
}

#[inline]
fn aabb_disjoint_from_obb(aabb: Aabb2, tf: Transform2, half: Vec2, pad: f32) -> bool {
    let center = (aabb.min + aabb.max) * 0.5;
    let ext = (aabb.max - aabb.min) * 0.5;
    let local = tf.q.inv_rotate(center - tf.p);
    let c = abs_f32(tf.q.cos);
    let s = abs_f32(tf.q.sin);
    let proj_x = c * ext.x + s * ext.y;
    let proj_y = s * ext.x + c * ext.y;
    let lim_x = half.x + proj_x + pad;
    let lim_y = half.y + proj_y + pad;
    local.is_finite()
        && lim_x.is_finite()
        && lim_y.is_finite()
        && (abs_f32(local.x) > lim_x || abs_f32(local.y) > lim_y)
}

fn sort_dedup_pairs(pairs: &mut Vec<(u32, u32)>, base: usize) {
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
}

impl<Pos: WorldPos2> storage::World2d<Pos> {
    fn near_kinematic(
        &self,
        sa: &ShapeRecord2d,
        leaf: &KinematicLeaf,
        cached_bounds: Option<Aabb2>,
        pad: Vec2,
    ) -> bool {
        let (a, b, tb) = if Pos::DOUBLE {
            let sb = &self.shapes[leaf.shape_id as usize];
            let (_, ta, tb) = self.swept_fixture_pair(sa, sb);
            (
                baryx_geom2d::compute_validated_aabb_2d(&sa.shape, ta),
                baryx_geom2d::compute_validated_aabb_2d(&sb.shape, tb),
                tb,
            )
        } else {
            (
                cached_bounds.unwrap_or_else(|| self.swept_bounds(sa)),
                leaf.end_aabb,
                leaf.end_pose,
            )
        };
        Aabb2::new(b.min - pad, b.max + pad).intersects(a)
            && !leaf
                .box_half_extents
                .is_some_and(|half| aabb_disjoint_from_obb(a, tb, half, pad.x))
    }

    fn run_carried_hooks(
        &mut self,
        slice: &[(u32, u32)],
        hooks: &dyn PhysicsHooks2d,
    ) -> Result<(), PhysicsError> {
        let cached = self.hook_cache.len();
        let disabled = self.disabled_pairs.len();
        let scope = hooks.hook_scope();
        for &(a, b) in slice {
            let key = ContactKey2d::new(a, b);
            if !hooks::dispatch(scope, &self.shapes, key) {
                continue;
            }
            if let Ok(i) = self.hook_cache[..cached].binary_search_by_key(&key, |e| e.0) {
                let out = self.hook_cache[i].1;
                if !out.solves() && self.disabled_pairs[..disabled].binary_search(&key).is_err() {
                    if out.mode == ContactResponseMode::Sensor {
                        let sid_a =
                            ShapeId::from_raw(a, self.shape_ids.generation_of(a).unwrap_or(0));
                        let sid_b =
                            ShapeId::from_raw(b, self.shape_ids.generation_of(b).unwrap_or(0));
                        self.sweep_sensor_hits
                            .push(self.hook_sensor_hit(sid_a, sid_b, 1.));
                    }
                    self.disabled_pairs.push(key);
                }
                continue;
            }
            let sa = &self.shapes[a as usize];
            let sb = &self.shapes[b as usize];
            let (_, ta, tb) = self.swept_fixture_pair(sa, sb);
            let patch = collide_validated_shapes_2d(&sa.shape, ta, &sb.shape, tb, 0.);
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
            out.validate_material()?;
            self.run_impact_hooks(hooks, pair, &mut out)?;
            if out.mode == ContactResponseMode::Sensor {
                self.sweep_sensor_hits
                    .push(self.hook_sensor_hit(sid_a, sid_b, 1.));
            }
            self.hook_cache.push((key, out));
            if !out.solves() {
                self.disabled_pairs.push(key);
            }
        }
        if self.hook_cache.len() > cached {
            self.hook_cache.sort_unstable_by_key(|e| e.0);
        }
        if disabled != self.disabled_pairs.len() {
            self.disabled_pairs.sort_unstable();
            self.disabled_pairs.dedup();
        }
        Ok(())
    }

    fn project_carried_pairs(
        &mut self,
        slice: &[(u32, u32)],
        scope: Option<ContactHookScope>,
        next_mask: &mut [bool],
        next_list: &mut Vec<usize>,
    ) -> f32 {
        let mut worst = 0.0_f32;
        for &(a, b) in slice {
            if scope.is_some()
                && self
                    .disabled_pairs
                    .binary_search(&ContactKey2d::new(a, b))
                    .is_ok()
            {
                continue;
            }
            let (sa, sb) = (&self.shapes[a as usize], &self.shapes[b as usize]);
            let bi_a = sa.body_id.index as usize;
            let bi_b = sb.body_id.index as usize;
            let (_, ta, tb) = self.swept_fixture_pair(sa, sb);
            let enc_a = self.solver_scratch.body_to_encoded[bi_a];
            let enc_b = self.solver_scratch.body_to_encoded[bi_b];
            let mut ma = self.bodies[bi_a].mobility();
            let mut mb = self.bodies[bi_b].mobility();
            if ma + mb == Vec2::ZERO
                || !baryx_geom2d::compute_validated_aabb_2d(&sa.shape, ta)
                    .intersects(baryx_geom2d::compute_validated_aabb_2d(&sb.shape, tb))
            {
                continue;
            }
            let patch = collide_validated_shapes_2d(&sa.shape, ta, &sb.shape, tb, 0.);
            let depth = patch
                .points()
                .iter()
                .map(|p| -p.separation)
                .fold(0., max_f32);
            let budget = penetration_budget(&sa.shape, &sb.shape, self.config.linear_slop);
            let excess = depth - budget;
            // Two dynamics can share a correction of one slop each. Keep
            // settling inside that tolerance out of the propagation frontier.
            let tolerance = if is_dynamic_state(enc_a) && is_dynamic_state(enc_b) {
                2. * budget
            } else {
                0.
            };
            if excess > tolerance {
                let key = ContactKey2d::new(a, b);
                if scope.is_some_and(|s| hooks::dispatch(s, &self.shapes, key)) {
                    if let Ok(index) = self.hook_cache.binary_search_by_key(&key, |e| e.0) {
                        let scale = self.hook_cache[index].1.mass_scale;
                        ma = ma * scale.inv_mass[0];
                        mb = mb * scale.inv_mass[1];
                    } else {
                        // Pair became overlapping mid-iteration after an earlier projection;
                        // defer shifting until the next pass runs hooks in canonical order.
                        worst = max_f32(worst, excess);
                        if is_dynamic_state(enc_a) {
                            mark_body(next_mask, next_list, bi_a);
                        }
                        if is_dynamic_state(enc_b) {
                            mark_body(next_mask, next_list, bi_b);
                        }
                        continue;
                    }
                }
                worst = max_f32(worst, excess);
                let mass = crate::body::projected_mass(ma, patch.normal)
                    + crate::body::projected_mass(mb, patch.normal);
                if mass == 0. {
                    continue;
                }
                let shift = patch.normal * (excess / mass);
                if is_dynamic_state(enc_a) {
                    let slot = decode_state_index(enc_a);
                    self.solver_scratch.awake_states[slot].delta_pos -=
                        crate::body::response(shift, ma);
                    mark_body(next_mask, next_list, bi_a);
                }
                if is_dynamic_state(enc_b) {
                    let slot = decode_state_index(enc_b);
                    self.solver_scratch.awake_states[slot].delta_pos +=
                        crate::body::response(shift, mb);
                    mark_body(next_mask, next_list, bi_b);
                }
            }
        }
        worst
    }

    fn gather_frontier_pairs(
        &self,
        state: &mut CarriedFrontier,
        filter: &dyn PureParallelContactFilter,
        has_hooks: bool,
        out: &mut Vec<(u32, u32)>,
    ) {
        let reach = Vec2::splat(self.local_sweep_reach());
        for &bi_a in &state.frontier {
            let mut a = self.bodies[bi_a].first_shape;
            while let Some(sa) = self.shapes.get(a as usize) {
                let next_shape = sa.next_body_shape;
                if sa.alive && !sa.is_sensor && sa.one_way.is_none() {
                    let aabb_a =
                        *state.endpoints[a as usize].get_or_insert_with(|| self.swept_bounds(sa));
                    let search_a = Aabb2::new(aabb_a.min - reach, aabb_a.max + reach);
                    // Dynamic neighbors overlapping this frontier body's end pose.
                    let mut check_dynamic = |b: u32| {
                        if a == b {
                            return;
                        }
                        let sb = &self.shapes[b as usize];
                        let bi_b = sb.body_id.index as usize;
                        if (state.frontier_mask[bi_b] && a > b)
                            || sb.is_sensor
                            || sb.one_way.is_some()
                            || !is_dynamic_state(self.solver_scratch.body_to_encoded[bi_b])
                            || self.is_bullet(bi_b)
                            || !aabb_a.intersects(
                                *state.endpoints[b as usize]
                                    .get_or_insert_with(|| self.swept_bounds(sb)),
                            )
                        {
                            return;
                        }
                        let key = ContactKey2d::new(a, b);
                        if self.allowed_pair(key, filter).is_none() {
                            return;
                        }
                        if has_hooks && self.disabled_pairs.binary_search(&key).is_ok() {
                            return;
                        }
                        out.push((key.shape_a, key.shape_b));
                    };
                    self.awake_bvh.committed().query_aabb_with(
                        search_a,
                        sa.filter,
                        self.config.simd_mode,
                        &mut check_dynamic,
                    );
                    for &i in &state.far {
                        let mut id = self.bodies[i].first_shape;
                        while let Some(s) = self.shapes.get(id as usize) {
                            if s.alive {
                                check_dynamic(id);
                            }
                            id = s.next_body_shape;
                        }
                    }
                }
                a = next_shape;
            }
        }
    }

    // Re-read the endpoint after dynamic corrections, including a neighbor
    // shifted for the first time on the last iteration.
    fn gather_shifted_walls(
        &self,
        shifted: &[usize],
        filter: &dyn PureParallelContactFilter,
        has_hooks: bool,
        out: &mut Vec<(u32, u32)>,
    ) {
        let has_statics = self.static_bvh.committed().leaf_count() > 0;
        let kin_leaves = &self.recasts.extra.kinematic_leaves;
        for &i in shifted {
            let mut a = self.bodies[i].first_shape;
            while let Some(sa) = self.shapes.get(a as usize) {
                let next_shape = sa.next_body_shape;
                if sa.alive && !sa.is_sensor && sa.one_way.is_none() {
                    let aabb_a = self.swept_bounds(sa);

                    if has_statics {
                        self.static_bvh.committed().query_aabb_with(
                            aabb_a,
                            sa.filter,
                            self.config.simd_mode,
                            |b| {
                                let sb = &self.shapes[b as usize];
                                let key = ContactKey2d::new(a, b);
                                if sb.is_sensor
                                    || sb.one_way.is_some()
                                    || !aabb_a.intersects(sb.aabb)
                                    || self.allowed_pair(key, filter).is_none()
                                {
                                    return;
                                }
                                if has_hooks && self.disabled_pairs.binary_search(&key).is_ok() {
                                    return;
                                }
                                out.push((key.shape_a, key.shape_b));
                            },
                        );
                    }
                    // Kinematic walls (per-wall OBB test, never hollow union AABB).
                    if !kin_leaves.is_empty() {
                        let mut check_kin = |leaf: &KinematicLeaf| {
                            if !sa.filter.matches(leaf.filter) {
                                return;
                            }
                            if !self.near_kinematic(sa, leaf, Some(aabb_a), Vec2::ZERO) {
                                return;
                            }
                            let sk = &self.shapes[leaf.shape_id as usize];
                            if sk.one_way.is_some() {
                                return;
                            }
                            let key = ContactKey2d::new(a, leaf.shape_id);
                            if self.allowed_pair(key, filter).is_none() {
                                return;
                            }
                            if has_hooks && self.disabled_pairs.binary_search(&key).is_ok() {
                                return;
                            }
                            out.push((key.shape_a, key.shape_b));
                        };
                        if kin_leaves.len() <= KINEMATIC_LINEAR_LIMIT {
                            for leaf in kin_leaves {
                                check_kin(leaf);
                            }
                        } else {
                            self.recasts.extra.kinematic_bvh.query_aabb_with(
                                aabb_a,
                                sa.filter,
                                self.config.simd_mode,
                                |ki| check_kin(&kin_leaves[ki as usize]),
                            );
                        }
                    }
                }
                a = next_shape;
            }
        }
    }

    // Keep direct contacts per wall. A boundary fixture only needs one eligible
    // wall to participate in the closure join, even for overlapping subshapes.
    fn gather_wall_visitors(
        &self,
        state: &mut CarriedFrontier,
        filter: &dyn PureParallelContactFilter,
        hooks: bool,
        skin: f32,
    ) -> Result<(), PhysicsError> {
        for a in state.closure_visitors.drain(..) {
            state.closure_mask[a as usize] = false;
        }
        let shapes = self.shapes.len();
        reserve_vec(&mut state.closure_mask, shapes)?;
        state.closure_mask.resize(shapes, false);
        reserve_vec(&mut state.closure_visitors, shapes)?;
        let mut result = Ok(());
        self.visit_moving_walls(skin, &mut state.far, true, |leaf, a, direct| {
            let marked = &mut state.closure_mask[a as usize];
            if result.is_err() || (*marked && !direct) {
                return;
            }
            let key = ContactKey2d::new(a, leaf.shape_id);
            if self.allowed_pair(key, filter).is_none()
                || (hooks && self.disabled_pairs.binary_search(&key).is_ok())
            {
                return;
            }
            if !*marked {
                *marked = true;
                state.closure_visitors.push(a);
            }
            if direct && self.near_kinematic(&self.shapes[a as usize], leaf, None, Vec2::ZERO) {
                if state.wall_pairs.try_reserve(1).is_err() {
                    result = Err(PhysicsError::CapacityExceeded);
                    return;
                }
                state.wall_pairs.push((key.shape_a, key.shape_b));
            }
        });
        result
    }

    // Closing speeds can add across a gap larger than the speculative skin
    // wherever a fast dynamic body strikes a moving-wall-supported component
    // (either directly at the wall boundary or through a resting stack resting
    // on that wall). By the triangle inequality, closing > skin requires at
    // least one body to have tip_travel > 0.5 * skin, so only fast bodies query
    // the awake tree and unrelated isolated bodies are never touched.
    fn gather_closures(
        &self,
        state: &mut CarriedFrontier,
        filter: &dyn PureParallelContactFilter,
        hooks: bool,
        skin: f32,
        pairs: &mut Vec<(u32, u32)>,
    ) -> Result<(), PhysicsError> {
        let enc = &self.solver_scratch.body_to_encoded;
        let reach = Vec2::splat(self.local_sweep_reach());
        let fast_threshold = (0.5 * skin) * (1.0 - 4.0 * f32::EPSILON);
        let CarriedFrontier {
            frontier,
            closure_visitors,
            supported_mask,
            enclosures,
            endpoints,
            far,
            ..
        } = state;
        // Group moving non-one-way wall leaves by owning kinematic body so only
        // a single multi-shape compound body (e.g. a rotating drum) defines an
        // enclosure; separate distant walls never merge into a global AABB.
        enclosures.clear();
        reserve_vec(enclosures, self.recasts.extra.kinematic_leaves.len())?;
        for leaf in &self.recasts.extra.kinematic_leaves {
            if !leaf.moving {
                continue;
            }
            let sw = &self.shapes[leaf.shape_id as usize];
            if sw.one_way.is_some() {
                continue;
            }
            enclosures.push((sw.body_id.index, leaf.swept_aabb, 1));
        }
        enclosures.sort_unstable_by_key(|e| e.0);
        let mut write = 0usize;
        for read in 0..enclosures.len() {
            let (bi, bounds, count) = enclosures[read];
            if write > 0 && enclosures[write - 1].0 == bi {
                enclosures[write - 1].1 = enclosures[write - 1].1.union(bounds);
                enclosures[write - 1].2 += count;
            } else {
                enclosures[write] = (bi, bounds, count);
                write += 1;
            }
        }
        enclosures.truncate(write);
        enclosures.retain(|e| e.2 >= 2);

        if closure_visitors.is_empty() && frontier.is_empty() && enclosures.is_empty() {
            return Ok(());
        }
        for &a in closure_visitors.iter() {
            supported_mask[self.shapes[a as usize].body_id.index as usize] = true;
        }
        for &bi in frontier.iter() {
            supported_mask[bi] = true;
        }
        // Propagate wall support along live non-sensor dynamic-dynamic contacts.
        for _ in 0..16 {
            let mut changed = false;
            for c in &self.contacts {
                if c.is_sensor || (!c.touching && c.total_normal_impulse <= 0.) {
                    continue;
                }
                let a = c.body_a.index as usize;
                let b = c.body_b.index as usize;
                if !is_dynamic_state(enc[a])
                    || !is_dynamic_state(enc[b])
                    || self.is_bullet(a)
                    || self.is_bullet(b)
                {
                    continue;
                }
                if supported_mask[a] && !supported_mask[b] {
                    supported_mask[b] = true;
                    changed = true;
                } else if supported_mask[b] && !supported_mask[a] {
                    supported_mask[a] = true;
                    changed = true;
                }
            }
            if !changed {
                break;
            }
        }
        let in_enclosure = |shape_id: u32, aabb: Aabb2| -> bool {
            for &(kin_body, bounds, _) in enclosures.iter() {
                if !aabb.intersects(bounds) {
                    continue;
                }
                let mut w = self.bodies[kin_body as usize].first_shape;
                while let Some(sw) = self.shapes.get(w as usize) {
                    if sw.alive && !sw.is_sensor && sw.one_way.is_none() {
                        let key = ContactKey2d::new(shape_id, w);
                        if self.allowed_pair(key, filter).is_some()
                            && !(hooks && self.disabled_pairs.binary_search(&key).is_ok())
                        {
                            return true;
                        }
                    }
                    w = sw.next_body_shape;
                }
            }
            false
        };
        for &id in &self.solver_scratch.dynamic_awake_bodies {
            let ia = id as usize;
            if self.is_bullet(ia) || self.tip_travel(ia) <= fast_threshold {
                continue;
            }
            let (ma, ta) = self.motion(ia);
            let mut a = self.bodies[ia].first_shape;
            while let Some(sa) = self.shapes.get(a as usize) {
                let next_shape = sa.next_body_shape;
                if sa.alive && !sa.is_sensor && sa.one_way.is_none() {
                    let aabb_a =
                        *endpoints[a as usize].get_or_insert_with(|| self.swept_bounds(sa));
                    let a_supported = supported_mask[ia] || in_enclosure(a, aabb_a);
                    let search_a = Aabb2::new(aabb_a.min - reach, aabb_a.max + reach);
                    let mut check_dynamic = |b: u32| {
                        if a == b {
                            return;
                        }
                        let sb = &self.shapes[b as usize];
                        let ib = sb.body_id.index as usize;
                        if ia == ib
                            || sb.is_sensor
                            || sb.one_way.is_some()
                            || !is_dynamic_state(enc[ib])
                            || self.is_bullet(ib)
                            || (a > b && self.tip_travel(ib) > fast_threshold)
                        {
                            return;
                        }
                        let (mb, tb) = self.motion(ib);
                        if (ma.delta_pos - mb.delta_pos).length()
                            + min_f32(2., ta) * self.bodies[ia].sweep_extent
                            + min_f32(2., tb) * self.bodies[ib].sweep_extent
                            <= skin
                        {
                            return;
                        }
                        let aabb_b =
                            *endpoints[b as usize].get_or_insert_with(|| self.swept_bounds(sb));
                        if !aabb_a.intersects(aabb_b) {
                            return;
                        }
                        if !(a_supported || supported_mask[ib] || in_enclosure(b, aabb_b)) {
                            return;
                        }
                        let key = ContactKey2d::new(a, b);
                        if self.allowed_pair(key, filter).is_some()
                            && !(hooks && self.disabled_pairs.binary_search(&key).is_ok())
                        {
                            pairs.push((key.shape_a, key.shape_b));
                        }
                    };
                    self.awake_bvh.committed().query_aabb_with(
                        search_a,
                        sa.filter,
                        self.config.simd_mode,
                        &mut check_dynamic,
                    );
                    for &i in far.iter() {
                        let mut id = self.bodies[i].first_shape;
                        while let Some(s) = self.shapes.get(id as usize) {
                            if s.alive {
                                check_dynamic(id);
                            }
                            id = s.next_body_shape;
                        }
                    }
                }
                a = next_shape;
            }
        }
        Ok(())
    }

    pub(super) fn limit_carried_pairs(
        &mut self,
        filter: &dyn PureParallelContactFilter,
        hooks: Option<&dyn PhysicsHooks2d>,
    ) -> Result<(), PhysicsError> {
        let mut pairs = core::mem::take(&mut self.candidate_pairs);
        let base = pairs.len();
        let mut state = core::mem::take(&mut self.recasts.extra.carried);
        state.prepare(self.bodies.len());
        let result = (|| -> Result<(), PhysicsError> {
            let skin = max_f32(self.config.speculative_distance, self.config.linear_slop);
            let scope = hooks.map(PhysicsHooks2d::hook_scope);
            self.gather_wall_visitors(&mut state, filter, hooks.is_some(), skin)?;
            // Project walls first. A nearby fixture alone never enters the frontier.
            sort_dedup_pairs(&mut state.wall_pairs, 0);
            if let Some(hooks) = hooks {
                self.run_carried_hooks(&state.wall_pairs, hooks)?;
            }
            self.project_carried_pairs(
                &state.wall_pairs,
                scope,
                &mut state.next_mask,
                &mut state.next_list,
            );
            state.promote_next_to_frontier();
            for &i in &self.blocked_slots {
                if !self.is_bullet(i) && is_dynamic_state(self.solver_scratch.body_to_encoded[i]) {
                    state.mark_frontier(i);
                }
            }
            // Discrete impulses can carry a visitor clear of the wall before CCD.
            for c in &self.contacts {
                if c.is_sensor || (!c.touching && c.total_normal_impulse <= 0.) {
                    continue;
                }
                let a = c.body_a.index as usize;
                let b = c.body_b.index as usize;
                let enc = &self.solver_scratch.body_to_encoded;
                let (i, k) = if is_dynamic_state(enc[a]) {
                    (a, b)
                } else {
                    (b, a)
                };
                if enc[k] == STATIC_DUMMY_ENCODED
                    || is_dynamic_state(enc[k])
                    || !is_dynamic_state(enc[i])
                    || self.is_bullet(i)
                    || self.tip_travel(i) <= skin
                {
                    continue;
                }
                let (st, angle) = self.motion(k);
                if st.delta_pos != Vec2::ZERO || angle != 0. {
                    state.mark_frontier(i);
                }
            }
            // Cache endpoints lazily for verified wall visitors, the frontier,
            // and their direct neighbors; never scan unrelated interior bodies.
            state.endpoints.clear();
            reserve_vec(&mut state.endpoints, self.shapes.len())?;
            state.endpoints.resize(self.shapes.len(), None);
            let reach = self.local_sweep_reach();
            for &i in &state.frontier {
                if self.tip_travel(i) > reach && !state.far.contains(&i) {
                    state.far.push(i);
                }
            }
            self.gather_closures(&mut state, filter, hooks.is_some(), skin, &mut pairs)?;
            if state.frontier.is_empty() {
                if pairs.len() > base {
                    sort_dedup_pairs(&mut pairs, base);
                    if let Some(hooks) = hooks {
                        self.run_carried_hooks(&pairs[base..], hooks)?;
                    }
                    self.project_carried_pairs(
                        &pairs[base..],
                        scope,
                        &mut state.next_mask,
                        &mut state.next_list,
                    );
                }
                if state.next_list.is_empty() {
                    return Ok(());
                }
                pairs.truncate(base);
                state.promote_next_to_frontier();
            }
            for iteration in 0..16 {
                // Only frontier bodies can have left the original reach bound.
                for &i in &state.frontier {
                    let mut id = self.bodies[i].first_shape;
                    while let Some(shape) = self.shapes.get(id as usize) {
                        state.endpoints[id as usize] = None;
                        id = shape.next_body_shape;
                    }
                    if self.tip_travel(i) > reach && !state.far.contains(&i) {
                        state.far.push(i);
                    }
                }
                self.gather_frontier_pairs(&mut state, filter, hooks.is_some(), &mut pairs);
                sort_dedup_pairs(&mut pairs, base);
                if let Some(hooks) = hooks {
                    self.run_carried_hooks(&pairs[base..], hooks)?;
                }
                let mut worst = self.project_carried_pairs(
                    &pairs[base..],
                    scope,
                    &mut state.next_mask,
                    &mut state.next_list,
                );
                state.wall_pairs.clear();
                self.gather_shifted_walls(
                    &state.next_list,
                    filter,
                    hooks.is_some(),
                    &mut state.wall_pairs,
                );
                if iteration == 0 {
                    self.gather_shifted_walls(
                        &state.frontier,
                        filter,
                        hooks.is_some(),
                        &mut state.wall_pairs,
                    );
                }
                sort_dedup_pairs(&mut state.wall_pairs, 0);
                if let Some(hooks) = hooks {
                    self.run_carried_hooks(&state.wall_pairs, hooks)?;
                }
                worst = max_f32(
                    worst,
                    self.project_carried_pairs(
                        &state.wall_pairs,
                        scope,
                        &mut state.next_mask,
                        &mut state.next_list,
                    ),
                );
                pairs.truncate(base);
                if (iteration > 0 && worst <= self.config.linear_slop) || !state.advance_iteration()
                {
                    break;
                }
            }
            Ok(())
        })();

        state.clear_masks();
        pairs.truncate(base);
        self.candidate_pairs = pairs;
        self.recasts.extra.carried = state;
        result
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
                    let a = baryx_geom2d::compute_validated_aabb_2d(&s.shape, pose);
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
