//! Optional post-CCD wall-first dirty-frontier kinematic containment projection.
//!
//! # Why `limit_carried_pairs` Exists (and Trade-offs vs Box3D / Jolt / PhysX)
//!
//! Standard TGS Soft with speculative contacts (`4 substeps`) resolves gentle kinematic supports
//! inside the velocity solver. Under dense multi-layer dynamic piles compressed by an
//! infinite-mass moving kinematic wall (e.g. crushers, compactors, or rotating tumblers),
//! 4 substeps cannot instantaneously propagate wall impulses across deep chains, which in
//! Box3D, Jolt, PhysX, and Rapier leads to transient wall intrusion (`> 150 mm`) or escapes
//! through thin walls.
//!
//! When [`SolverConfig::enable_kinematic_containment`] is `true` (default), Baryx runs a
//! bounded (up to 16-iteration) wall-first dirty-frontier non-linear Gauss-Seidel (NGS)
//! projection over the proposed end poses, followed by a wall recast on projected bodies:
//! - **Idle fast exit:** Moving kinematic walls are queried first with exact `Box3d` local OBB
//!   culling; when no wall pair exceeds `penetration_budget` and no body was seeded, iteration 0
//!   exits immediately with zero dynamic propagation.
//! - **Local seeds:** CCD carries and fast discrete wall contacts enter the frontier
//!   alongside actual wall corrections. Free flight inside a compound adds no work.
//! - **Trade-offs & host control:** Prioritizes wall containment at the cost of
//!   extra post-CCD work when moving kinematics actively compress piles
//!   and position-only endpoint adjustments. Hosts that prefer pure TGS Soft + bullet CCD
//!   throughput (using thick walls, higher `substeps`, or motorized dynamic bodies) can disable
//!   this pass via `SolverConfig { enable_kinematic_containment: false, ..Default::default() }`.
use super::carried_fast::LinearContact;
use super::*;

// An overlap sampled by the iterative wall pass may lie off the final path.
// Retain its primitive and the two poses before any projection corrections.
struct ProjectionOverlap {
    indices: [usize; 2],
    start: [Transform3; 2],
    primitive: u32,
    event: SensorEvent,
}

/// Reusable active-set state for post-CCD kinematic containment projection.
///
/// Encapsulates CCD-carried marks, pre-projection baselines, dirty frontier
/// masks, two-sided dynamic gather invalidation metadata, and candidate pair
/// buffers so reservation, per-step resets, shift tracking, and iteration swaps
/// remain atomic across steps.
#[derive(Default)]
pub(super) struct CarriedFrontier {
    pub(super) ccd_carried: Vec<bool>,
    pub(super) projection_sensors: Vec<(f32, SensorEvent)>,
    endpoint_sensors: Vec<ProjectionOverlap>,
    pub(super) wall_pairs: Vec<(ShapeId, ShapeId)>,
    pub(super) dyn_pairs: Vec<(ShapeId, ShapeId)>,
    pub(super) before_projection: Vec<Vec3>,
    pub(super) moved: Vec<bool>,
    pub(super) next: Vec<bool>,
    pub(super) supports: Vec<bool>,
    pub(super) gather_pos: Vec<Option<Vec3>>,
    pub(super) wall_gather_pos: Vec<Option<Vec3>>,
    pub(super) index_pad: f32,
    pub(super) end_pos: Vec<DVec3>,
    pub(super) end_rot: Vec<Quat>,
    pub(super) end_inv_mass: Vec<Vec3>,
    pub(super) end_aabb_targets: Vec<Aabb3>,
    pub(super) end_aabb_base: Vec<Aabb3>,
    pub(super) end_aabb: Vec<Aabb3>,
    pub(super) wall_contacts: Vec<LinearContact>,
    pub(super) dyn_contacts: Vec<LinearContact>,
    pub(super) new_pairs: Vec<(ShapeId, ShapeId)>,
    pub(super) merged_pairs: Vec<(ShapeId, ShapeId)>,
    pub(super) merged_contacts: Vec<LinearContact>,
    pub(super) dirty_pair_indices: Vec<usize>,
    pub(super) dirty_eval_out: Vec<LinearContact>,
    pub(super) wall_hit_masks: Vec<u32>,
    pub(super) iter_shift: Vec<Vec3>,
    pub(super) endpoint_tree: Bvh4Tree3d,
    pub(super) endpoint_leaves: Vec<Bvh4Leaf3d>,
}

impl CarriedFrontier {
    pub(super) fn reserve(&mut self, bodies: usize, shapes: usize) -> Res {
        reserve(&mut self.ccd_carried, bodies)?;
        reserve(&mut self.before_projection, bodies)?;
        reserve(&mut self.moved, bodies)?;
        reserve(&mut self.next, bodies)?;
        reserve(&mut self.supports, bodies)?;
        reserve(&mut self.gather_pos, bodies)?;
        reserve(&mut self.wall_gather_pos, bodies)?;
        reserve(&mut self.end_pos, bodies)?;
        reserve(&mut self.end_rot, bodies)?;
        reserve(&mut self.end_inv_mass, bodies)?;
        reserve(&mut self.wall_hit_masks, bodies)?;
        reserve(&mut self.iter_shift, bodies)?;
        reserve(&mut self.end_aabb_targets, shapes)?;
        reserve(&mut self.end_aabb_base, shapes)?;
        reserve(&mut self.end_aabb, shapes)?;
        reserve(&mut self.endpoint_leaves, shapes)?;
        reserve(&mut self.wall_contacts, shapes)?;
        reserve(&mut self.dyn_contacts, shapes)?;
        reserve(&mut self.new_pairs, shapes)?;
        reserve(&mut self.merged_pairs, shapes)?;
        reserve(&mut self.merged_contacts, shapes)?;
        reserve(&mut self.dirty_pair_indices, shapes)?;
        reserve(&mut self.dirty_eval_out, shapes)?;
        reserve(&mut self.projection_sensors, shapes)?;
        reserve(&mut self.endpoint_sensors, shapes)?;
        reserve(&mut self.wall_pairs, shapes)?;
        reserve(&mut self.dyn_pairs, shapes)?;
        Ok(())
    }

    pub(super) fn reset_ccd_marks(&mut self, len: usize) {
        self.ccd_carried.clear();
        self.ccd_carried.resize(len, false);
    }

    pub(super) fn resize_ccd_marks(&mut self, len: usize) {
        self.ccd_carried.resize(len, false);
    }

    #[inline]
    pub(super) fn mark_ccd_carried(&mut self, idx: usize) {
        if let Some(slot) = self.ccd_carried.get_mut(idx) {
            *slot = true;
        }
    }

    pub(super) fn begin_projection(&mut self, states: &[BodyState3d]) {
        let len = states.len();
        self.endpoint_sensors.clear();
        self.before_projection.clear();
        self.before_projection
            .extend(states.iter().map(|v| v.delta_pos));
        self.moved.clone_from(&self.ccd_carried);
        self.next.clear();
        self.next.resize(len, false);
        self.supports.clear();
        self.supports.resize(len, false);
        self.gather_pos.clear();
        self.gather_pos.resize(len, None);
        self.index_pad = 0.0;
        self.dyn_pairs.clear();
    }

    #[inline]
    pub(super) fn begin_iteration(&mut self) {
        self.next.fill(false);
    }

    #[inline]
    pub(super) fn advance_iteration(&mut self) {
        ::core::mem::swap(&mut self.moved, &mut self.next);
    }

    #[inline]
    pub(super) fn any_moved(&self) -> bool {
        self.moved.iter().any(|&m| m)
    }

    #[inline]
    pub(super) fn record_shift(&mut self, idx: usize, new_delta_pos: Vec3) {
        self.next[idx] = true;
        self.moved[idx] = true;
        let shift = (new_delta_pos - self.before_projection[idx]).length();
        self.index_pad = max_f32(self.index_pad, shift);
    }

    #[inline]
    pub(super) fn needs_dynamic_gather(
        &self,
        idx: usize,
        cur_pos: Vec3,
        quarter_spec_sq: f32,
    ) -> bool {
        self.gather_pos[idx].is_none_or(|p| (cur_pos - p).length_squared() > quarter_spec_sq)
    }
}

impl<P: WorldPos3> World3dCore<P> {
    // A moving support can drive a chain of non-bullets together beyond
    // the speculative contact range. Recheck the swept candidates at their
    // published endpoints. Spend only the excess normal displacement, with
    // the same inverse-mass split and axis locks as for an impact.
    pub(super) fn limit_carried_pairs(
        &mut self,
        filter: &dyn PureParallelContactFilter,
        scheduler: &dyn TaskScheduler,
        hooks: Option<&dyn PhysicsHooks3d>,
    ) -> Res {
        if self.broad.ccd.moving.moving_kinematic_bounds.is_none() {
            return Ok(());
        }
        self.seed_fast_carried_contacts();
        if hooks.is_some() || !self.s.passage.surfaces.is_empty() {
            return self.limit_carried_pairs_serial(filter, hooks);
        }
        self.limit_carried_pairs_fast(filter, scheduler)
    }

    fn limit_carried_pairs_serial(
        &mut self,
        filter: &dyn PureParallelContactFilter,
        hooks: Option<&dyn PhysicsHooks3d>,
    ) -> Res {
        let scratch = &mut self.broad.ccd;
        // The index still describes the pre-CCD trajectories. Measure escaped
        // endpoints per fixture, including off-center shapes after a recast.
        // Later projection translations are relative to these endpoints.
        let mut carry = SweepInflation::default();
        for (i, &clamped) in scratch.clamped.iter().enumerate() {
            if !clamped {
                continue;
            }
            let mut body = self.s.sets.awake_set.sims[i];
            (body.position, body.rotation) = body.integrated_pose(scratch.states[i]);
            let mut cursor = body.head;
            while let Some(id) = cursor {
                let sh = self.s.shape(id)?;
                cursor = sh.next;
                let index = scratch.moving.by_shape[sh.id.index as usize];
                if let Some(leaf) = scratch.moving.leaves.get(index) {
                    carry.include(leaf.bounds, proxy_bounds(&body, sh.data(), 0.));
                }
            }
        }
        scratch.carried.begin_projection(&scratch.states);
        let tol = max_f32(1e-4, self.s.config.linear_slop * 0.25);
        let mut any_projected = false;
        for iter in 0..16 {
            let mut worst = 0.;
            self.broad.ccd.carried.begin_iteration();
            // Iter 0: run wall pass FIRST from individual kinematic walls outward
            // (with local OBB culling for Box3d walls) plus any CCD-carried bodies.
            // Subsequent iterations only test bodies shifted in the dirty frontier.
            self.gather_carried_walls(iter == 0, filter)?;
            for k in 0..self.broad.ccd.carried.wall_pairs.len() {
                let pair = self.broad.ccd.carried.wall_pairs[k];
                let ex = self.project_carried_pair(pair, tol, hooks)?;
                if ex > 0. {
                    any_projected = true;
                    worst = max_f32(worst, ex);
                }
            }
            if iter == 0 {
                if !self.broad.ccd.carried.any_moved() {
                    return Ok(());
                }
                self.include_carried_supports();
            }
            // The first gather includes the far side of local supports. Later
            // passes visit only pairs incident to a real endpoint correction.
            self.gather_carried_dynamics(iter == 0, &carry, filter)?;
            for k in 0..self.broad.ccd.carried.dyn_pairs.len() {
                let pair = self.broad.ccd.carried.dyn_pairs[k];
                if iter != 0 {
                    let (sa, sb) = (
                        self.s.slot(self.s.by_index(pair.0.index).owner)?,
                        self.s.slot(self.s.by_index(pair.1.index).owner)?,
                    );
                    let (ia, ib) = (sa.local_index as usize, sb.local_index as usize);
                    if !self.broad.ccd.carried.moved[ia] && !self.broad.ccd.carried.moved[ib] {
                        continue;
                    }
                }
                let ex = self.project_carried_pair(pair, tol, hooks)?;
                if ex > 0. {
                    any_projected = true;
                    worst = max_f32(worst, ex);
                }
            }
            if worst <= tol {
                break;
            }
            self.broad.ccd.carried.advance_iteration();
        }
        if !any_projected {
            return Ok(());
        }
        self.clamp_carried_motion(filter, hooks)
    }

    // A wall impulse may already have stopped the next body through the
    // discrete solver. Its far side can meet an incoming body outside the
    // original contact shell, even when its near side needs no projection.
    // Read a frozen frontier so pair order cannot flood an entire island.
    pub(super) fn include_carried_supports(&mut self) {
        let scratch = &mut self.broad.ccd;
        let frontier = &mut scratch.carried;
        let moving = &scratch.moving;
        let spec = max_f32(
            self.s.config.linear_slop,
            self.s.config.speculative_distance,
        );
        // A rotating support can lose its discrete edge before the far-side
        // impact. Cover one further fixture span around the original seeds,
        // querying only fast incoming neighbors of those individual fixtures.
        for (i, body) in self.s.sets.awake_set.sims.iter().enumerate() {
            if !frontier.moved[i] {
                continue;
            }
            let mut cursor = body.head;
            while let Some(id) = cursor {
                let shape = self.s.by_index(id.index);
                cursor = shape.next;
                let Some(leaf) = moving.leaves.get(moving.by_shape[id.index as usize]) else {
                    continue;
                };
                let a = leaf.bounds;
                let span = a.max - a.min;
                let area = Aabb3::new(a.min - span, a.max + span);
                moving.visit_targets(
                    (self.layers.awake.committed(), &self.s.shapes),
                    area,
                    leaf.filter,
                    self.s.config.simd_mode,
                    MovingTargets::Dynamic,
                    |j, travel| {
                        if travel <= spec {
                            return;
                        }
                        let neighbor = self.s.by_index(j);
                        let Ok(slot) = self.s.slot(neighbor.owner) else {
                            return;
                        };
                        if slot.body_type() == BodyType::Dynamic
                            && slot.flags() & body_flags::IS_BULLET == 0
                        {
                            frontier.supports[slot.local_index as usize] = true;
                        }
                    },
                );
            }
        }
        for pair in self.s.contacts.live_pairs() {
            if pair.sensor.is_some() {
                continue;
            }
            let [Ok(a), Ok(b)] = pair.bodies.map(|id| self.s.slot(id)) else {
                continue;
            };
            if [a, b].iter().any(|slot| {
                slot.set_index != SET_AWAKE
                    || slot.body_type() != BodyType::Dynamic
                    || slot.flags() & body_flags::IS_BULLET != 0
            }) {
                continue;
            }
            let (i, j) = (a.local_index as usize, b.local_index as usize);
            frontier.supports[i] |= frontier.moved[j];
            frontier.supports[j] |= frontier.moved[i];
        }
    }

    // Seed awake dynamic bodies already in discrete contact with a moving kinematic
    // ONLY when the wall advances inward along the contact normal or the dynamic body
    // was driven inward past speculative_distance (avoiding tangential slide false seeds
    // on rotating tumblers while preserving pistons and eccentric paddles).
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
                    && (self.s.sim(slot).target.is_some()
                        || scratch
                            .states
                            .get(slot.local_index as usize)
                            .is_some_and(|st| {
                                st.delta_pos != Vec3::ZERO || st.delta_rot != Quat::IDENTITY
                            }))
            };
            let (kin_slot, kin_side, dyn_slot) = if is_moving_kin(sa) {
                (sa, 0usize, sb)
            } else if is_moving_kin(sb) {
                (sb, 1usize, sa)
            } else {
                continue;
            };
            if dyn_slot.body_type() != BodyType::Dynamic || dyn_slot.set_index != SET_AWAKE {
                continue;
            }
            let dyn_idx = dyn_slot.local_index as usize;
            let Some(dyn_state) = scratch.states.get(dyn_idx) else {
                continue;
            };
            let dyn_delta = dyn_state.delta_pos;
            let warm = self.s.contacts.warm(pair);
            if warm.is_empty() {
                if dyn_delta.length_squared() > spec_sq {
                    scratch.carried.mark_ccd_carried(dyn_idx);
                }
                continue;
            }
            let kin_sim = self.s.sim(kin_slot);
            let (kin_end_pos, kin_end_rot) = kin_sim.target.unwrap_or_else(|| {
                kin_sim.integrated_pose(scratch.states[kin_slot.local_index as usize])
            });
            let kin_sh = self.s.by_index(pair.shapes[kin_side].index);
            let kin_d = kin_sh.data();
            let kin_pos_delta = kin_end_pos.sub_to_f32(kin_sim.position);
            let mut inward = false;
            for w in warm {
                if w.count == 0 {
                    continue;
                }
                let n_to_dyn = if kin_side == 0 { w.normal } else { -w.normal };
                if n_to_dyn.dot(dyn_delta) > spec {
                    inward = true;
                    break;
                }
                for anchors in &w.anchors[..w.count] {
                    let anchor = anchors[kin_side];
                    let p_body = kin_d.local_transform.p + kin_d.local_transform.q.rotate(anchor);
                    let kin_contact_delta = kin_pos_delta
                        + (kin_end_rot.rotate(p_body) - kin_sim.rotation.rotate(p_body));
                    if n_to_dyn.dot(kin_contact_delta) > spec * 0.5 {
                        inward = true;
                        break;
                    }
                }
                if inward {
                    break;
                }
            }
            if inward {
                scratch.carried.mark_ccd_carried(dyn_idx);
            }
        }
    }

    fn gather_carried_walls(&mut self, first: bool, filter: &dyn PureParallelContactFilter) -> Res {
        let mode = self.s.config.simd_mode;
        let slop = self.s.config.linear_slop;
        let scratch = &mut self.broad.ccd;
        let moving = &scratch.moving;
        let pairs = &mut scratch.carried.wall_pairs;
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
                moving.visit_targets(
                    (self.layers.awake.committed(), &self.s.shapes),
                    wall_area,
                    kleaf.filter,
                    mode,
                    MovingTargets::Dynamic,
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
        // Also check bodies in the dirty frontier (`carried.moved`) against kinematic walls
        // at their current endpoints (covers CCD-carried bodies whose endpoints moved outside
        // their original swept AABBs on iter 0, and shifted bodies on iter > 0).
        for (i, b) in awake_sims.iter().enumerate() {
            if !scratch.carried.moved[i] {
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
                    (self.layers.awake.committed(), &self.s.shapes),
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

    fn gather_carried_dynamics(
        &mut self,
        first: bool,
        carry: &SweepInflation,
        filter: &dyn PureParallelContactFilter,
    ) -> Res {
        let mode = self.s.config.simd_mode;
        let spec = max_f32(
            self.s.config.linear_slop,
            self.s.config.speculative_distance,
        );
        // A pair can enter the contact band only if one endpoint leaves its
        // cached neighborhood. That endpoint queries in both directions by
        // inserting a canonical pair. A distant correction never invalidates it.
        let quarter_spec = spec * 0.25;
        let quarter_spec_sq = quarter_spec * quarter_spec;
        let scratch = &mut self.broad.ccd;
        // The index holds the original sweeps. This bound only expands new
        // spatial queries, never the invalidation threshold or accepted pairs.
        let index_pad = scratch.carried.index_pad;
        // `proxy_bounds(d)` expands each side by `d * 0.5`; passing `2 * (spec + index_pad)`
        // guarantees per-side padding >= `spec + index_pad`, covering two-sided shifts.
        let gather_pad = 2.0 * (spec + index_pad);
        let moving = &scratch.moving;
        let awake_sims = &self.s.sets.awake_set.sims;
        let mut added = false;
        for (i, b) in awake_sims.iter().enumerate() {
            if !(scratch.carried.moved[i] || first && scratch.carried.supports[i]) {
                continue;
            }
            let cur_pos = scratch.states[i].delta_pos;
            if !scratch
                .carried
                .needs_dynamic_gather(i, cur_pos, quarter_spec_sq)
            {
                continue;
            }
            let slot = self.s.slot(b.id)?;
            if slot.body_type() != BodyType::Dynamic || slot.flags() & body_flags::IS_BULLET != 0 {
                continue;
            }
            scratch.carried.gather_pos[i] = Some(cur_pos);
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
                let area = carry.search_area(proxy_bounds(&body, d, gather_pad));
                let neighborhood = proxy_bounds(&body, d, 2. * spec);
                moving.visit_targets(
                    (self.layers.awake.committed(), &self.s.shapes),
                    area,
                    d.filter,
                    mode,
                    MovingTargets::Dynamic,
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
                        let mut endpoint = *self.s.sim(target);
                        (endpoint.position, endpoint.rotation) =
                            endpoint.integrated_pose(scratch.states[target.local_index as usize]);
                        if !proxy_bounds(&endpoint, other.data(), 0.).intersects(neighborhood) {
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
                            scratch.carried.dyn_pairs.push((a.id, b.id));
                            added = true;
                        }
                    },
                );
            }
        }
        if added {
            scratch.carried.dyn_pairs.sort_unstable();
            scratch.carried.dyn_pairs.dedup();
        }
        Ok(())
    }

    // Resolve one ordered pair and return the excess used for the convergence test.
    fn project_carried_pair(
        &mut self,
        (a, b): (ShapeId, ShapeId),
        tol: f32,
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
        let budget = penetration_budget(da, db, self.s.config.linear_slop);
        let hooks = hooks.filter(|&h| hooks::accepts(h, a.data(), b.data()));
        let mut best = None;
        let mut worst = 0.;
        let mut consider = |primitive: u32, patch: Manifold3d| -> Res {
            let depth = patch
                .points()
                .iter()
                .map(|p| -p.separation)
                .fold(0., max_f32);
            if depth <= budget {
                return Ok(());
            }
            let (mut n, mut excess, mut ma, mut mb) = (patch.normal, depth - budget, ma, mb);
            if let Some(h) = hooks {
                let mut contact = SolverContact3d::from_slots(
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
                contact.geometry(&patch, origin.to_dvec3());
                let side = usize::from(db.is_concave());
                let cache = &mut self.broad.hook_cache;
                let key = sweep_patch(cache, &contact, [da, db][side], primitive);
                let edit =
                    cache.apply_immediate(h, contact, key, self.s.passage.get(contact.shapes))?;
                if let Some(event) = edit.sensor_event() {
                    if edit.separation <= 0. {
                        let scratch = &mut self.broad.ccd;
                        let shift = |k: usize| {
                            scratch.states[k].delta_pos - scratch.carried.before_projection[k]
                        };
                        let start = [
                            Transform3 {
                                p: ta.p - shift(i),
                                ..ta
                            },
                            Transform3 {
                                p: tb.p - shift(j),
                                ..tb
                            },
                        ];
                        scratch.carried.endpoint_sensors.push(ProjectionOverlap {
                            indices: [i, j],
                            start,
                            primitive,
                            event,
                        });
                    }
                    return Ok(());
                }
                if !edit.solves() {
                    return Ok(());
                }
                excess = -edit.separation - budget;
                n = edit.normal;
                ma = ma * edit.mass_scale.inv_mass[0];
                mb = mb * edit.mass_scale.inv_mass[1];
            }
            let mass = n.dot(product(ma + mb, n));
            if excess > worst && mass > 0. {
                worst = excess;
                // Leave room for the last sub-tolerance correction by a neighbor.
                // Only actual excess activates a pair or prolongs the iteration.
                let correction = excess + min_f32(tol, budget);
                best = Some((ma, mb, n, correction / mass));
            }
            Ok(())
        };
        if hooks.is_some() && (da.is_concave() || db.is_concave()) {
            // Select the deepest *solving* face. A deeper ignored neighbor cannot mask it.
            let flip = da.is_concave();
            let (x, tx, y, ty) = if flip {
                (db, tb, da, ta)
            } else {
                (da, ta, db, tb)
            };
            let mut result = Ok(());
            geom::manifold::visit_contact_patches_3d(x, tx, y, ty, 0., mode, |primitive, m, _| {
                if result.is_ok() {
                    result = consider(primitive, if flip { m.flip() } else { m });
                }
            });
            result?;
        } else {
            consider(0, geom::collide_shape_3d(da, ta, db, tb, 0., mode))?;
        }
        if let Some((ma, mb, n, distance)) = best {
            self.shift_carried_endpoints(i, j, ma, mb, n, distance)?;
        }
        Ok(worst)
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
            let new_pos = self.broad.ccd.states[i].delta_pos;
            self.broad.ccd.carried.record_shift(i, new_pos);
        }
        if db_shift != Vec3::ZERO {
            self.broad.ccd.states[j].delta_pos += db_shift;
            let new_pos = self.broad.ccd.states[j].delta_pos;
            self.broad.ccd.carried.record_shift(j, new_pos);
        }
        Ok(())
    }

    pub(super) fn clamp_carried_motion(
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
            let start = self.broad.ccd.carried.before_projection[i];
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
            let sensors = &mut self.broad.ccd.carried.projection_sensors;
            sensors.clear();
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
                    geom::sweep::visit_pivot_hits_3d_with_cutoff(
                        &d.shape,
                        ta,
                        delta,
                        Vec3::ZERO,
                        Vec3::ZERO,
                        wall.shape(dc),
                        wall.pose,
                        Vec3::ZERO,
                        Vec3::ZERO,
                        1.,
                        fraction,
                        mode,
                        |h| {
                            if delta.dot(h.contact_normal) >= 0. || h.fraction >= fraction {
                                return;
                            }
                            if let Some(hook) = hooks
                                && hooks::accepts(hook, d, dc)
                            {
                                match carried_hit_edit(
                                    &self.s,
                                    self.combiners,
                                    &mut self.broad.hook_cache,
                                    hook,
                                    [sh, other],
                                    origin,
                                    h,
                                ) {
                                    Ok(edit) if edit.solves() => (),
                                    Ok(edit) => {
                                        if h.status == ShapeCastStatus::Hit
                                            && (!edit.geometry_edited() || edit.separation <= 0.)
                                            && let Some(event) = edit.sensor_event()
                                        {
                                            sensors.push((h.fraction, event));
                                        }
                                        return;
                                    }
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
                    (self.layers.awake.committed(), &self.s.shapes),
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
            // Projection runs at the tick endpoint. Only the retained prefix was traversed.
            for &(at, event) in sensors.iter() {
                if at < fraction {
                    self.broad
                        .hook_cache
                        .swept_sensors
                        .push((1., event, SensorLeg::Projection));
                }
            }
        }
        // A later iteration or a wall clamp may retract a tentative endpoint.
        let scratch = &self.broad.ccd;
        let shift = |k: usize| scratch.states[k].delta_pos - scratch.carried.before_projection[k];
        for sample in &scratch.carried.endpoint_sensors {
            let [i, j] = sample.indices;
            let relative = shift(i) - shift(j);
            if relative == Vec3::ZERO {
                continue;
            }
            let event = sample.event;
            let a = &self.s.shape(event.sensor_shape)?.data().shape;
            let b = &self.s.shape(event.visitor_shape)?.data().shape;
            let [ta, tb] = sample.start;
            let (query, start, delta, target, end) = if a.is_concave() {
                (b, tb, -relative, a, ta)
            } else {
                (a, ta, relative, b, tb)
            };
            // Both bodies may have been clamped independently. Only their committed
            // relative motion can confirm a transient overlap between two dynamics.
            geom::visit_pivot_hits_3d(
                query,
                start,
                delta,
                Vec3::ZERO,
                Vec3::ZERO,
                target,
                end,
                Vec3::ZERO,
                Vec3::ZERO,
                1.,
                mode,
                |hit| {
                    if hit.subshape == sample.primitive
                        && hit.fraction < 1.
                        && matches!(
                            hit.status,
                            ShapeCastStatus::Hit | ShapeCastStatus::InitialOverlap
                        )
                    {
                        self.broad.hook_cache.swept_sensors.push((
                            1.,
                            event,
                            SensorLeg::Projection,
                        ));
                    }
                },
            );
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
fn carried_hit_edit<P: WorldPos3>(
    s: &State<P>,
    combiners: hooks::MaterialCombiners,
    cache: &mut hooks::HookCache,
    hook: &dyn PhysicsHooks3d,
    [query, wall]: [&ShapeSlot3d; 2],
    origin: DVec3,
    hit: ShapeCastHit3d,
) -> Res<SolverContact3d> {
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
    let side = usize::from(a.id == query.id);
    edit.subshapes[0][side] = contact_subshape(&wall.data().shape, hit.subshape);
    let patch = sweep_patch(cache, &edit, &wall.data().shape, hit.subshape);
    cache.apply_immediate(hook, edit, patch, s.passage.get(edit.shapes))
}

#[test]
fn kinematic_mesh_projection_selects_the_solving_face() {
    use ::core::cell::RefCell;
    struct Policy(u32, RefCell<Vec<u32>>);
    impl PhysicsHooks3d for Policy {
        fn modify_solver_contacts(&self, c: &mut SolverContact3d) {
            let face = c.subshapes[0][1];
            self.1.borrow_mut().push(face);
            if face != self.0 {
                c.mode = ContactResponseMode::Ignore;
            }
        }
    }
    // Both wings of a moving V penetrate the sphere at the prescribed pose.
    // Swapping which wing is solid must reverse the lateral correction.
    let shifts = [0, 1].map(|solid| {
        let mut w = World3d::new();
        let body = w
            .create_body(BodyDesc3d::dynamic_at(Vec3::Y * 0.4))
            .unwrap();
        let child = w
            .attach_shape(
                body,
                ShapeDesc3d::new(Shape3d::Sphere(Sphere3d::try_new(0.5).unwrap())),
            )
            .unwrap();
        let piston = w.create_body(BodyDesc3d::kinematic_at(-Vec3::Y)).unwrap();
        let mesh = geom::TriMesh3d::try_new(
            alloc::vec![
                Vec3::new(0., 0., -2.),
                Vec3::new(0., 0., 2.),
                Vec3::new(2., 1., 0.),
                Vec3::new(-2., 1., 0.),
            ],
            alloc::vec![[0, 1, 2], [1, 0, 3]],
        )
        .unwrap();
        let mut d = ShapeDesc3d::new(Shape3d::TriMesh(mesh.into()));
        d.enable_contact_hooks = true;
        let wall = w.attach_shape(piston, d).unwrap();
        let h = Policy(solid, RefCell::default());
        w.broad.ccd.states.clone_from(&w.s.sets.awake_set.states);
        w.broad.ccd.states[1].delta_pos = Vec3::Y;
        w.broad.ccd.carried.reset_ccd_marks(2);
        w.broad.ccd.carried.begin_projection(&w.broad.ccd.states);
        w.project_carried_pair((child, wall), 0., Some(&h)).unwrap();
        h.1.borrow_mut().sort_unstable();
        assert_eq!(*h.1.borrow(), [0, 1]);
        w.broad.ccd.states[0].delta_pos.x
    });
    assert!(shifts[0] < 0. && shifts[1] > 0., "{shifts:?}");
}

#[test]
fn hollow_drum_free_flight_has_no_wall_candidates_or_carried_projection() {
    let mut w = World3d::new();
    let frame = w.create_body(BodyDesc3d::kinematic_at(Vec3::ZERO)).unwrap();
    for axis in [Vec3::X, Vec3::Y, Vec3::Z] {
        for sign in [-1., 1.] {
            let mut wall = ShapeDesc3d::new(Shape3d::Box(
                Box3d::try_new(Vec3::splat(6.) - axis * 5.75).unwrap(),
            ));
            wall.local_transform.p = axis * (sign * 6.25);
            w.attach_shape(frame, wall).unwrap();
        }
    }
    let shape = ShapeDesc3d::new(Shape3d::Sphere(Sphere3d::try_new(0.15).unwrap()));
    for i in 0..512 {
        let mut body = BodyDesc3d::dynamic_at(
            (Vec3::new((i % 8) as f32, (i / 8 % 8) as f32, (i / 64) as f32) - Vec3::splat(3.5))
                * 0.32,
        );
        body.linear_velocity = -Vec3::Y * 6.;
        let id = w.create_body(body).unwrap();
        w.attach_shape(id, shape.clone()).unwrap();
    }
    w.set_body_transform(frame, Vec3::ZERO, Quat::from_axis_angle(Vec3::Z, 0.78))
        .unwrap();
    w.set_kinematic_target(frame, Vec3::ZERO, Quat::from_axis_angle(Vec3::Z, 0.79))
        .unwrap();
    w.step(1. / 60.).unwrap();
    let near = &w.broad.ccd.moving.near_kinematic;
    assert_eq!(near.len(), 513);
    assert!(!near.iter().any(|&hit| hit));
    assert!(!w.solver.tracks.bullets);
    assert!(w.broad.ccd.carried.gather_pos.iter().all(Option::is_none));
    assert!(w.broad.ccd.carried.dyn_pairs.is_empty());
}

#[test]
fn projection_gather_invalidation_is_local() {
    let mut frontier = CarriedFrontier::default();
    frontier.reset_ccd_marks(2);
    frontier.begin_projection(&[BodyState3d::default(); 2]);
    frontier.gather_pos.fill(Some(Vec3::ZERO));
    frontier.record_shift(0, Vec3::X);
    assert!(frontier.needs_dynamic_gather(0, Vec3::X, 0.005 * 0.005));
    assert!(!frontier.needs_dynamic_gather(1, Vec3::ZERO, 0.005 * 0.005));
}
