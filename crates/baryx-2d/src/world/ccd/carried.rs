//! Prescribed support motion, follow-up sweeps, and optional post-CCD kinematic containment.
//!
//! # Why `limit_carried_pairs` Exists (and Trade-offs vs Box2D v3 / Jolt)
//!
//! Standard TGS Soft with speculative contacts (`4 substeps`) solves gentle kinematic supports
//! inside the velocity solver. Under heavy multi-layer piles compressed by an infinite-mass
//! moving kinematic wall (e.g. crushers, compactors, or dense rotating tumblers), impulse
//! propagation across deep chains can lag within 4 substeps and allow transient wall intrusion
//! (`> 100 mm`) or escapes through thin walls—an intentional trade-off accepted by Box2D v3,
//! Box3D, Jolt, and PhysX, which omit a post-CCD position projection pass.
//!
//! When [`SolverConfig::enable_kinematic_containment`] is `true` (default), Baryx runs a
//! bounded (up to 16-iteration) wall-first dirty-frontier non-linear Gauss-Seidel (NGS)
//! projection over the proposed end poses:
//! - **Idle fast exit:** Moving kinematic walls are queried first with local OBB culling; if no
//!   pair exceeds `penetration_budget`, iteration 0 returns immediately with zero dynamic
//!   propagation.
//! - **Bounded active set:** Subsequent iterations expand only around bodies shifted on the
//!   previous iteration, keeping cost proportional to the compressed boundary layer.
//! - **Trade-offs & host control:** This guarantees hard containment (`<= linear_slop` excess,
//!   zero escapes) at the cost of extra post-CCD work when moving kinematics compress piles and
//!   position-only endpoint corrections. Hosts that prefer pure TGS Soft + bullet CCD throughput
//!   (using thick walls, higher `substeps`, or motorized dynamic bodies) can disable this pass
//!   via `SolverConfig { enable_kinematic_containment: false, ..Default::default() }`.
use super::*;

#[derive(Clone, Copy, PartialEq, Eq)]
enum KinFilter {
    None,
    StationaryOnly,
    All,
}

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
    wall_pairs: Vec<(u32, u32)>,
}

impl CarriedFrontier {
    pub(super) fn try_reserve(&mut self, bodies: usize, pairs: usize) -> Result<(), PhysicsError> {
        reserve_vec(&mut self.frontier_mask, bodies)?;
        reserve_vec(&mut self.frontier, bodies)?;
        reserve_vec(&mut self.next_mask, bodies)?;
        reserve_vec(&mut self.next_list, bodies)?;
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
        self.frontier.clear();
        self.next_list.clear();
        self.wall_pairs.clear();
    }

    #[inline]
    fn mark_frontier(&mut self, bi: usize) {
        mark_body(&mut self.frontier_mask, &mut self.frontier, bi);
    }

    #[inline]
    fn mark_next(&mut self, bi: usize) {
        mark_body(&mut self.next_mask, &mut self.next_list, bi);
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

    #[allow(clippy::too_many_arguments)]
    fn project_carried_pairs(
        &mut self,
        slice: &[(u32, u32)],
        scope: Option<ContactHookScope>,
        static_pass: Option<bool>,
        next_mask: &mut [bool],
        next_list: &mut Vec<usize>,
        dyn_pad: &mut f32,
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
            if let Some(want_wall) = static_pass {
                let has_wall = self
                    .body_slots
                    .get(bi_a)
                    .is_some_and(|s| s.body_type() != BodyType::Dynamic)
                    || self
                        .body_slots
                        .get(bi_b)
                        .is_some_and(|s| s.body_type() != BodyType::Dynamic);
                if has_wall != want_wall {
                    continue;
                }
            }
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
            let excess = depth - penetration_budget(&sa.shape, &sb.shape, self.config.linear_slop);
            if excess > 0. {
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
                    let (st, travel) = self.motion(bi_a);
                    let pad =
                        st.delta_pos.length() + min_f32(travel, 2.0) * self.bodies[bi_a].max_extent;
                    *dyn_pad = max_f32(*dyn_pad, pad);
                }
                if is_dynamic_state(enc_b) {
                    let slot = decode_state_index(enc_b);
                    self.solver_scratch.awake_states[slot].delta_pos +=
                        crate::body::response(shift, mb);
                    mark_body(next_mask, next_list, bi_b);
                    let (st, travel) = self.motion(bi_b);
                    let pad =
                        st.delta_pos.length() + min_f32(travel, 2.0) * self.bodies[bi_b].max_extent;
                    *dyn_pad = max_f32(*dyn_pad, pad);
                }
            }
        }
        worst
    }

    #[allow(clippy::too_many_arguments)]
    fn gather_frontier_pairs(
        &self,
        frontier: &[usize],
        frontier_mask: &[bool],
        kin_filter: KinFilter,
        dyn_pad: f32,
        spec_pad: Vec2,
        filter: &dyn PureParallelContactFilter,
        has_hooks: bool,
        out: &mut Vec<(u32, u32)>,
    ) {
        let dyn_pad_vec = Vec2::splat(dyn_pad);
        let has_statics = self.static_bvh.committed().leaf_count() > 0;
        let kin_leaves = &self.recasts.extra.kinematic_leaves;
        for &bi_a in frontier {
            let mut a = self.bodies[bi_a].first_shape;
            while let Some(sa) = self.shapes.get(a as usize) {
                let next_shape = sa.next_body_shape;
                if sa.alive && !sa.is_sensor && sa.one_way.is_none() {
                    let aabb_a = self.swept_bounds(sa);
                    let aabb_a_pad = Aabb2::new(aabb_a.min - spec_pad, aabb_a.max + spec_pad);
                    let search_a =
                        Aabb2::new(aabb_a_pad.min - dyn_pad_vec, aabb_a_pad.max + dyn_pad_vec);
                    // Dynamic neighbors overlapping this frontier body's end pose.
                    self.awake_bvh.committed().query_aabb_with(
                        search_a,
                        sa.filter,
                        self.config.simd_mode,
                        |b| {
                            if a == b {
                                return;
                            }
                            let sb = &self.shapes[b as usize];
                            let bi_b = sb.body_id.index as usize;
                            if (frontier_mask[bi_b] && a > b)
                                || sb.is_sensor
                                || sb.one_way.is_some()
                                || !is_dynamic_state(self.solver_scratch.body_to_encoded[bi_b])
                                || self.is_bullet(bi_b)
                            {
                                return;
                            }
                            let (st_b, travel_b) = self.motion(bi_b);
                            let rot_pad_b = Vec2::splat(
                                min_f32(travel_b, 2.0)
                                    * radius(sb.aabb, self.bodies[bi_b].world_center),
                            );
                            let shifted_b = Aabb2::new(
                                sb.aabb.min + st_b.delta_pos - rot_pad_b,
                                sb.aabb.max + st_b.delta_pos + rot_pad_b,
                            );
                            if !Pos::DOUBLE && !aabb_a_pad.intersects(shifted_b) {
                                return;
                            }
                            let (area, tb) = if Pos::DOUBLE {
                                let (_, ta, tb) = self.swept_fixture_pair(sa, sb);
                                let bounds = baryx_geom2d::compute_validated_aabb_2d(&sa.shape, ta);
                                (Aabb2::new(bounds.min - spec_pad, bounds.max + spec_pad), tb)
                            } else {
                                (aabb_a_pad, self.swept_pose(sb))
                            };
                            if !area
                                .intersects(baryx_geom2d::compute_validated_aabb_2d(&sb.shape, tb))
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
                        },
                    );
                    // Static-wall crusher containment for shifted/seeded bodies.
                    if has_statics {
                        self.static_bvh.committed().query_aabb_with(
                            aabb_a_pad,
                            sa.filter,
                            self.config.simd_mode,
                            |b| {
                                let sb = &self.shapes[b as usize];
                                let key = ContactKey2d::new(a, b);
                                if sb.is_sensor
                                    || sb.one_way.is_some()
                                    || !aabb_a_pad.intersects(sb.aabb)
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
                    if kin_filter != KinFilter::None && !kin_leaves.is_empty() {
                        let mut check_kin = |leaf: &KinematicLeaf| {
                            if kin_filter == KinFilter::StationaryOnly && leaf.moving {
                                return;
                            }
                            if !sa.filter.matches(leaf.filter) {
                                return;
                            }
                            if !self.near_kinematic(sa, leaf, Some(aabb_a), spec_pad) {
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
                                aabb_a_pad,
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

    // Motion of a prescribed support can close a whole chain of gaps after
    // the discrete rows were built. Limit excess *normal* displacement at
    // the proposed poses using wall-first dirty-frontier projection (`M4-P1-1`).
    pub(super) fn limit_carried_pairs(
        &mut self,
        region: Aabb2,
        kin_pad: f32,
        filter: &dyn PureParallelContactFilter,
        hooks: Option<&dyn PhysicsHooks2d>,
    ) -> Result<(), PhysicsError> {
        let mut pairs = core::mem::take(&mut self.candidate_pairs);
        let base = pairs.len();
        let mut state = core::mem::take(&mut self.recasts.extra.carried);
        state.prepare(self.bodies.len());

        let result = (|| -> Result<(), PhysicsError> {
            let spec_scalar = max_f32(self.config.speculative_distance, self.config.linear_slop);
            let spec_pad = Vec2::splat(spec_scalar);
            let rough_region = Aabb2::new(
                region.min - Vec2::splat(kin_pad) - spec_pad,
                region.max + Vec2::splat(kin_pad) + spec_pad,
            );
            // Compute local carried pad ONLY over non-bullet dynamic bodies near `region`
            // so distant fast bodies never bloat queries (`M4-P1-1`).
            let mut dyn_pad = kin_pad;
            for &body_idx in &self.solver_scratch.dynamic_awake_bodies {
                let bi = body_idx as usize;
                if self.is_bullet(bi) {
                    continue;
                }
                let (st, travel) = self.motion(bi);
                let upper = st.delta_pos.length()
                    + min_f32(travel, 2.0) * (1.42 * self.bodies[bi].max_extent);
                if upper <= dyn_pad {
                    continue;
                }
                let com = self.bodies[bi].world_center;
                let mut sid = self.bodies[bi].first_shape;
                while let Some(s) = self.shapes.get(sid as usize) {
                    if s.alive && !s.is_sensor && s.one_way.is_none() {
                        let swept = bounds(s.aabb, com, st.delta_pos, travel);
                        if rough_region.intersects(swept) {
                            let p =
                                st.delta_pos.length() + min_f32(travel, 2.0) * radius(s.aabb, com);
                            dyn_pad = max_f32(dyn_pad, p);
                        }
                    }
                    sid = s.next_body_shape;
                }
            }

            // 1. Seed frontier from bodies shifted by CCD carry/slide within `rough_region`.
            for &bi in &self.blocked_slots {
                if !self.is_bullet(bi) && is_dynamic_state(self.solver_scratch.body_to_encoded[bi])
                {
                    let (st, travel) = self.motion(bi);
                    let com = self.bodies[bi].world_center;
                    let mut sid = self.bodies[bi].first_shape;
                    while let Some(s) = self.shapes.get(sid as usize) {
                        if s.alive
                            && !s.is_sensor
                            && s.one_way.is_none()
                            && rough_region.intersects(bounds(s.aabb, com, st.delta_pos, travel))
                        {
                            state.mark_frontier(bi);
                            break;
                        }
                        sid = s.next_body_shape;
                    }
                }
            }

            // 1b. Seed awake dynamic bodies that had an active discrete or impulse-bearing
            // contact with a moving kinematic body (e.g. lifted/bounced off a rising wall
            // during TGS Soft, matching 3D `seed_fast_carried_contacts`).
            for c in &self.contacts {
                if c.is_sensor || (!c.touching && c.total_normal_impulse <= 0.0) {
                    continue;
                }
                let ba = c.body_a.index as usize;
                let bb = c.body_b.index as usize;
                let enc_a = self.solver_scratch.body_to_encoded[ba];
                let enc_b = self.solver_scratch.body_to_encoded[bb];
                let moving_kin = |bi: usize, enc: u32| {
                    enc != STATIC_DUMMY_ENCODED && !is_dynamic_state(enc) && {
                        let (st, travel) = self.motion(bi);
                        st.delta_pos != Vec2::ZERO || travel != 0.0
                    }
                };
                if moving_kin(ba, enc_a) && is_dynamic_state(enc_b) && !self.is_bullet(bb) {
                    state.mark_frontier(bb);
                } else if moving_kin(bb, enc_b) && is_dynamic_state(enc_a) && !self.is_bullet(ba) {
                    state.mark_frontier(ba);
                }
            }

            // 2. Seed frontier and initial wall pairs from each individual moving kinematic shape
            // using tight local-frame OBB (for Box2d walls) instead of the hollow union AABB.
            let mut has_stationary_kin = false;
            let dyn_pad_vec = Vec2::splat(dyn_pad);
            for ki in 0..self.recasts.extra.kinematic_leaves.len() {
                let leaf = self.recasts.extra.kinematic_leaves[ki];
                if !leaf.moving {
                    has_stationary_kin = true;
                    continue;
                }
                let sk = &self.shapes[leaf.shape_id as usize];
                if sk.is_sensor || sk.one_way.is_some() {
                    continue;
                }
                let end_pad =
                    Aabb2::new(leaf.end_aabb.min - spec_pad, leaf.end_aabb.max + spec_pad);
                if let Some(half) = leaf.box_half_extents {
                    let search_k = Aabb2::new(end_pad.min - dyn_pad_vec, end_pad.max + dyn_pad_vec);
                    self.awake_bvh.committed().query_aabb_with(
                        search_k,
                        leaf.filter,
                        self.config.simd_mode,
                        |a| {
                            let sa = &self.shapes[a as usize];
                            let bi_a = sa.body_id.index as usize;
                            if sa.is_sensor
                                || sa.one_way.is_some()
                                || !is_dynamic_state(self.solver_scratch.body_to_encoded[bi_a])
                                || self.is_bullet(bi_a)
                            {
                                return;
                            }
                            let (st_a, travel_a) = self.motion(bi_a);
                            let com_a = self.bodies[bi_a].world_center;
                            let rot_pad = min_f32(travel_a, 2.0) * radius(sa.aabb, com_a);
                            let shifted = Aabb2::new(
                                sa.aabb.min + st_a.delta_pos,
                                sa.aabb.max + st_a.delta_pos,
                            );
                            if !Pos::DOUBLE
                                && aabb_disjoint_from_obb(
                                    shifted,
                                    leaf.end_pose,
                                    half,
                                    spec_scalar + rot_pad,
                                )
                            {
                                return;
                            }
                            if !self.near_kinematic(sa, &leaf, None, spec_pad) {
                                return;
                            }
                            let key = ContactKey2d::new(a, leaf.shape_id);
                            if self.allowed_pair(key, filter).is_none() {
                                return;
                            }
                            if hooks.is_some() && self.disabled_pairs.binary_search(&key).is_ok() {
                                return;
                            }
                            state.mark_frontier(bi_a);
                            state.wall_pairs.push((key.shape_a, key.shape_b));
                        },
                    );
                } else {
                    let seed_pad = Vec2::splat(leaf.pad) + spec_pad;
                    let k_seed_box = Aabb2::new(
                        leaf.swept_aabb.min - seed_pad,
                        leaf.swept_aabb.max + seed_pad,
                    );
                    let search_k =
                        Aabb2::new(k_seed_box.min - dyn_pad_vec, k_seed_box.max + dyn_pad_vec);
                    self.awake_bvh.committed().query_aabb_with(
                        search_k,
                        leaf.filter,
                        self.config.simd_mode,
                        |a| {
                            let sa = &self.shapes[a as usize];
                            let bi_a = sa.body_id.index as usize;
                            if sa.is_sensor
                                || sa.one_way.is_some()
                                || !is_dynamic_state(self.solver_scratch.body_to_encoded[bi_a])
                                || self.is_bullet(bi_a)
                            {
                                return;
                            }
                            let (st_a, travel_a) = self.motion(bi_a);
                            let swept_a = bounds(
                                sa.aabb,
                                self.bodies[bi_a].world_center,
                                st_a.delta_pos,
                                travel_a,
                            );
                            if !k_seed_box.intersects(swept_a) {
                                return;
                            }
                            let key = ContactKey2d::new(a, leaf.shape_id);
                            if self.allowed_pair(key, filter).is_none() {
                                return;
                            }
                            if hooks.is_some() && self.disabled_pairs.binary_search(&key).is_ok() {
                                return;
                            }
                            state.mark_frontier(bi_a);
                            if !self.near_kinematic(sa, &leaf, None, spec_pad) {
                                return;
                            }
                            state.wall_pairs.push((key.shape_a, key.shape_b));
                        },
                    );
                }
            }

            // 3. A discrete or impulse-bearing speculative contact can transmit a moving wall's
            // impulse into the next layer during TGS Soft before CCD runs. Expand the iter 0
            // seed by one exact hop across active dynamic-dynamic contacts.
            if !state.frontier.is_empty() {
                for c in &self.contacts {
                    if c.is_sensor || (!c.touching && c.total_normal_impulse <= 0.0) {
                        continue;
                    }
                    let ba = c.body_a.index as usize;
                    let bb = c.body_b.index as usize;
                    if state.frontier_mask[ba]
                        && !state.frontier_mask[bb]
                        && !self.is_bullet(bb)
                        && is_dynamic_state(self.solver_scratch.body_to_encoded[bb])
                    {
                        state.mark_next(bb);
                    } else if state.frontier_mask[bb]
                        && !state.frontier_mask[ba]
                        && !self.is_bullet(ba)
                        && is_dynamic_state(self.solver_scratch.body_to_encoded[ba])
                    {
                        state.mark_next(ba);
                    }
                }
                state.promote_next_to_frontier();
            }

            // 4. Any dynamic-dynamic pair without a discrete contact (`dist_0 > spec_scalar`)
            // that closes to overlap (`dist_1 < 0`) in one tick satisfies
            // `tip_travel_a + tip_travel_b > spec_scalar`, so at least one body must satisfy
            // `tip_travel > 0.5 * spec_scalar`. Seed those bodies inside `rough_region` on iter 0
            // only (slower interior bodies stay untouched unless reached by the dirty frontier).
            let half_spec = 0.5 * spec_scalar;
            for &body_idx in &self.solver_scratch.dynamic_awake_bodies {
                let bi = body_idx as usize;
                if state.frontier_mask[bi] || self.is_bullet(bi) {
                    continue;
                }
                let (st, travel) = self.motion(bi);
                let tip_travel =
                    st.delta_pos.length() + min_f32(travel, 2.0) * self.bodies[bi].max_extent;
                if tip_travel <= half_spec {
                    continue;
                }
                let com = self.bodies[bi].world_center;
                let mut sid = self.bodies[bi].first_shape;
                while let Some(s) = self.shapes.get(sid as usize) {
                    if s.alive
                        && !s.is_sensor
                        && s.one_way.is_none()
                        && rough_region.intersects(bounds(s.aabb, com, st.delta_pos, travel))
                    {
                        state.mark_frontier(bi);
                        break;
                    }
                    sid = s.next_body_shape;
                }
            }

            // Iter 0a: Project moving kinematic walls against overlapping dynamics first.
            let mut worst = 0.0_f32;
            sort_dedup_pairs(&mut state.wall_pairs, 0);
            if let Some(hooks) = hooks {
                self.run_carried_hooks(&state.wall_pairs, hooks)?;
            }
            worst = max_f32(
                worst,
                self.project_carried_pairs(
                    &state.wall_pairs,
                    hooks.map(PhysicsHooks2d::hook_scope),
                    None,
                    &mut state.next_mask,
                    &mut state.next_list,
                    &mut dyn_pad,
                ),
            );

            // Iter 0b: Check dynamic-dynamic and static pairs touching seeded bodies.
            if !state.frontier.is_empty() {
                let iter0_kin = if has_stationary_kin {
                    KinFilter::StationaryOnly
                } else {
                    KinFilter::None
                };
                pairs.truncate(base);
                self.gather_frontier_pairs(
                    &state.frontier,
                    &state.frontier_mask,
                    iter0_kin,
                    dyn_pad,
                    spec_pad,
                    filter,
                    hooks.is_some(),
                    &mut pairs,
                );
                sort_dedup_pairs(&mut pairs, base);
                if let Some(hooks) = hooks {
                    self.run_carried_hooks(&pairs[base..], hooks)?;
                }
                for static_pass in [false, true] {
                    worst = max_f32(
                        worst,
                        self.project_carried_pairs(
                            &pairs[base..],
                            hooks.map(PhysicsHooks2d::hook_scope),
                            Some(static_pass),
                            &mut state.next_mask,
                            &mut state.next_list,
                            &mut dyn_pad,
                        ),
                    );
                }
            }

            // Zero-work fast exit when no pair exceeded penetration_budget on iter 0.
            if worst <= 0.0 || state.next_list.is_empty() {
                return Ok(());
            }

            // Iterations 1..16: Dirty-frontier Gauss-Seidel over only shifted bodies.
            for _ in 1..16 {
                if !state.advance_iteration() {
                    break;
                }
                pairs.truncate(base);
                self.gather_frontier_pairs(
                    &state.frontier,
                    &state.frontier_mask,
                    KinFilter::All,
                    dyn_pad,
                    spec_pad,
                    filter,
                    hooks.is_some(),
                    &mut pairs,
                );
                sort_dedup_pairs(&mut pairs, base);
                if let Some(hooks) = hooks {
                    self.run_carried_hooks(&pairs[base..], hooks)?;
                }
                let mut iter_worst = 0.0_f32;
                // Resolve dynamic pushes before prescribed/static walls so walls win last.
                for static_pass in [false, true] {
                    iter_worst = max_f32(
                        iter_worst,
                        self.project_carried_pairs(
                            &pairs[base..],
                            hooks.map(PhysicsHooks2d::hook_scope),
                            Some(static_pass),
                            &mut state.next_mask,
                            &mut state.next_list,
                            &mut dyn_pad,
                        ),
                    );
                }
                if iter_worst <= self.config.linear_slop || state.next_list.is_empty() {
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
