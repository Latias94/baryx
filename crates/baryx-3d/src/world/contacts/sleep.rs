use super::*;

pub(in crate::world) fn extent<P: WorldPos3>(b: &BodySim3d<P>, d: &ShapeDesc3d) -> f32 {
    if d.is_sensor || matches!(d.shape.baked(), Shape3d::HalfSpace(_)) || d.shape.is_empty() {
        return 0.;
    }
    let a = d.shape.compute_aabb(d.local_transform);
    (a.max - b.center)
        .abs()
        .max((a.min - b.center).abs())
        .length()
}
// Integrate relative motion at three non-collinear points. This keeps the
// window invariant under origin shifts and preserves small deltas far from zero.
fn within_window<P: WorldPos3>(
    sim: &mut BodySim3d<P>,
    start: Quat,
    delta: Vec3,
    extent: f32,
    c: SolverConfig,
    dt: f32,
) -> bool {
    let radius = baryx_core::sleep::sleep_window_radius(c.linear_slop);
    // Ignore translation-only solver jitter while the window is empty.
    // Even persistent jitter consumes at most half the radius over one timeout.
    let jitter = radius * 0.5 * (dt / max_f32(dt, c.sleep_time_threshold));
    if sim.sleep_drift == [Vec3::ZERO; 3]
        && sim.rotation == start
        && delta.length_squared() <= jitter * jitter
    {
        return true;
    }
    for (drift, axis) in sim
        .sleep_drift
        .iter_mut()
        .zip([Vec3::ZERO, Vec3::X, Vec3::Y])
    {
        let change = (sim.rotation.rotate(axis) - start.rotate(axis)) * extent;
        *drift = (*drift + delta + change).flush_subnormal();
        if !drift.is_finite() || drift.length_squared() > radius * radius {
            return false;
        }
    }
    true
}

pub(super) fn finish_body<P: WorldPos3>(
    b: BodySim3d<P>,
    mut v: BodyState3d,
    slot: BodySlot,
    c: SolverConfig,
    dt: f32,
    extent: f32,
) -> (BodySim3d<P>, BodyState3d, Vec3, bool) {
    let mut quarantined = false;
    let (p, q) = b.integrated_pose(v);
    let mut sim = b;
    if v.flags == 0
        && valid_pos(p)
        && q.is_finite()
        && v.ang_vel.is_finite()
        && v.lin_vel.is_finite()
    {
        sim.position = p;
        sim.rotation = q;
        v.finish_velocities(slot.locked_axes().0);
        if slot.body_type() == BodyType::Dynamic {
            b.motion.clamp(&mut v);
        }
    } else {
        quarantined = true;
        sim.target = None;
        v = Default::default();
    }
    if let Some((p, q)) = sim.target.take()
        && slot.body_type() == BodyType::Kinematic
    {
        sim.position = p;
        sim.rotation = q;
        v = Default::default();
    }
    sim.clear_forces();
    let movement = sim.position.sub_to_f32(b.position);
    if c.enable_sleeping
        && !quarantined
        && World3dCore::<P>::sleep_eligible(slot)
        && {
            let turn = 2. * Vec3::new(v.delta_rot.x, v.delta_rot.y, v.delta_rot.z).length();
            v.delta_pos.length() + turn * extent <= 2. * dt * c.sleep_linear_threshold
        }
        && v.lin_vel.length() + v.ang_vel.length() * extent <= c.sleep_linear_threshold
        && v.ang_vel.length_squared() <= c.sleep_angular_threshold * c.sleep_angular_threshold
        && within_window(&mut sim, b.rotation, v.delta_pos, extent, c, dt)
    {
        sim.sleep = baryx_core::sleep::advance_sleep_time(sim.sleep, dt, true);
    } else {
        sim.reset_sleep();
    }
    v.delta_pos = Vec3::ZERO;
    v.delta_rot = Quat::IDENTITY;
    (sim, v, movement, quarantined)
}

const FIN_SERIAL: u8 = 1 << 0;
const FIN_TIGHT_ONLY: u8 = 1 << 1;
const FIN_ESCAPED: u8 = 1 << 2;
const FIN_QUARANTINED: u8 = 1 << 3;
const FIN_MULTI_CHILD: u8 = 1 << 4;

fn children<'a, P>(
    shapes: &'a PagedCowVec<ShapeSlot3d, 256>,
    sim: &BodySim3d<P>,
) -> impl Iterator<Item = Res<&'a ShapeSlot3d>> + use<'a, P> {
    let mut cursor = sim.head;
    let owner = sim.id;
    ::core::iter::from_fn(move || {
        let id = cursor.take()?;
        let child = shapes
            .get(id.index as usize)
            .filter(|sh| sh.id == id && sh.owner == owner && sh.desc.is_some())
            .ok_or(BAD);
        if let Ok(sh) = child {
            cursor = sh.next;
        }
        Some(child)
    })
}

fn valid_bounds(bounds: Aabb3) -> bool {
    bounds.min.is_finite() && bounds.max.is_finite() && bounds.intersects(bounds)
}

fn proxy_flags(tree: &DynamicBvh4_3d, proxy: DynamicProxyId, bounds: Aabb3) -> u8 {
    if tree.proxy(proxy).is_some_and(|p| p.tight_aabb == bounds) {
        0
    } else if tree.proxy_contains(proxy, bounds) {
        FIN_TIGHT_ONLY
    } else {
        FIN_ESCAPED
    }
}

fn commit_proxy(
    tree: &mut DynamicBvh4_3d,
    proxy: DynamicProxyId,
    bounds: Aabb3,
    movement: Vec3,
    flags: u8,
) -> Res<bool> {
    if flags & (FIN_TIGHT_ONLY | FIN_ESCAPED) == 0
        || (flags & FIN_TIGHT_ONLY != 0 && tree.try_update_proxy_tight_contained(proxy, bounds))
    {
        return Ok(false);
    }
    tree.try_update_proxy(proxy, bounds, movement)
}

impl<P: WorldPos3> World3dCore<P> {
    pub(in crate::world) fn body_needs_sweep(
        sim: &BodySim3d<P>,
        v: &BodyState3d,
        slot: BodySlot,
        shapes: &PagedCowVec<ShapeSlot3d, 256>,
        solver: &solver::Scratch,
        dt: f32,
    ) -> bool {
        let mut motion = None;
        children(shapes, sim).any(|child| {
            let Ok(sh) = child else { return true };
            let d = sh.data();
            if slot.body_type() != BodyType::Dynamic || d.is_sensor || d.shape.is_empty() {
                return false;
            }
            let i = slot.local_index as usize;
            let path = solver.path(i);
            if path.is_empty() && v.delta_pos == Vec3::ZERO && v.delta_rot == Quat::IDENTITY {
                return false;
            }
            let threshold = ccd::sweep_threshold(&d.shape);
            let threshold = solver
                .tracks
                .passage_limit
                .map_or(threshold, |limit| min_f32(threshold, limit));
            if slot.flags() & body_flags::IS_BULLET != 0
                || solver.fast_translation(i, v.delta_pos, threshold)
            {
                return true;
            }
            // For broad fixtures the speculative shell ends before the core
            // threshold. Only actual motion can cross that uncovered interval.
            let threshold = solver
                .tracks
                .static_limit
                .map_or(threshold, |limit| min_f32(threshold, limit.next_up()));
            if v.delta_pos.length_squared() >= threshold * threshold {
                return true;
            }
            // A sampled arc can return to its start. Never use an endpoint bound here.
            if !path.is_empty() {
                return ccd::sampled_travel(sim, d, path) >= threshold;
            }
            if v.delta_rot == Quat::IDENTITY {
                return false;
            }
            let (spin, angle, travel, axis) = *motion.get_or_insert_with(|| {
                let spin = ccd::turn(Quat::IDENTITY, v.delta_rot);
                (
                    spin,
                    max_f32(spin.length(), v.ang_vel.length() * dt),
                    v.delta_pos.length(),
                    sim.rotation.inv_rotate(spin).normalize_or_zero().abs(),
                )
            });
            if angle < 0.25
                && let Shape3d::Box(b) = d.shape.baked()
                && d.local_transform.q == Quat::IDENTITY
                && travel
                    + angle
                        * ccd::box_radius_bound(
                            sim.center,
                            d.local_transform.p,
                            b.half_extents,
                            axis,
                        )
                    < threshold
            {
                return false;
            }
            let radius = ccd::rotation_radius(sim, d, spin);
            radius > 0. && (angle >= 0.25 || travel + angle * radius >= threshold)
        })
    }

    pub(in crate::world) fn sleep_eligible(slot: BodySlot) -> bool {
        slot.set_index == SET_AWAKE
            && slot.body_type() == BodyType::Dynamic
            && slot.flags() & body_flags::ENABLE_SLEEP != 0
    }

    fn count_sleep_eligible(&self) -> usize {
        self.s
            .sets
            .awake_set
            .body_indices
            .iter()
            .filter(|&&i| {
                self.s
                    .slots
                    .get(i as usize)
                    .is_some_and(|slot| Self::sleep_eligible(*slot))
            })
            .count()
    }

    pub(in crate::world) fn has_sleep_eligible_awake(&self) -> bool {
        let count = self
            .awake_sleep_eligible_count
            .unwrap_or_else(|| self.count_sleep_eligible());
        debug_assert_eq!(count, self.count_sleep_eligible());
        count != 0
    }

    fn finalize_compound(
        &self,
        b: BodySim3d<P>,
        v: BodyState3d,
        slot: BodySlot,
        dt: f32,
        sleeping: bool,
    ) -> Res<Finalized<P>> {
        let c = self.s.config;
        let (mut sim, mut state, mut movement, mut quarantined) = finish_body(
            b,
            v,
            slot,
            c,
            dt,
            if sleeping && Self::sleep_eligible(slot) {
                children(&self.s.shapes, &b).try_fold(0., |e, sh| -> Res<f32> {
                    Ok(max_f32(e, extent(&b, sh?.data())))
                })?
            } else {
                0.
            },
        );
        if !movement.is_finite()
            || self
                .validate_pose(&sim, sim.position, sim.rotation)
                .is_err()
        {
            sim = b;
            sim.target = None;
            sim.clear_forces();
            state = BodyState3d::default();
            movement = Vec3::ZERO;
            quarantined = true;
        }
        Ok(Finalized {
            sim,
            state,
            single: None,
            movement,
            quarantined,
        })
    }

    pub(in crate::world) fn finalize_ccd_contacts(&mut self, prev_contacts: usize) {
        if self.s.contacts.pairs.len() != prev_contacts && self.s.contacts.materialize() {
            self.broad.contact_index.reset();
        }
    }

    pub(in crate::world) fn finalize(
        &mut self,
        dt: f32,
        filter: &dyn PureParallelContactFilter,
        scheduler: &dyn TaskScheduler,
        hooks: Option<&dyn PhysicsHooks3d>,
    ) -> Res {
        let c = self.s.config;
        let has_phase_joints = !self.solver.has_no_phase_joints(&self.s)
            && self.s.links.iter().any(|l| {
                matches!(
                    l.desc.kind,
                    JointKind3d::Gear(_) | JointKind3d::RackAndPinion(_)
                )
            });
        let in_place_base = self.s.sensors.ids.is_empty()
            && !has_phase_joints
            && self.s.passage.surfaces.is_empty();
        #[cfg(feature = "articulation")]
        let in_place_base = in_place_base && self.s.trees.is_empty();
        let has_static =
            !self.s.cold.static_set.sims.is_empty() || !self.s.chunks.entries.is_empty();
        self.solver.tracks.static_limit =
            has_static.then_some(max_f32(c.speculative_distance, c.linear_slop));
        let static_only = in_place_base
            && self.s.continuous.is_empty()
            && !self.solver.tracks.kinematic
            && !self.solver.tracks.bullets
            && has_static;
        let awake = &self.s.sets.awake_set;
        let needs_static = |i: usize| {
            let sim = &awake.sims[i];
            let Ok(slot) = self.s.slot(sim.id) else {
                return true;
            };
            Self::body_needs_sweep(
                sim,
                &awake.states[i],
                slot,
                &self.s.shapes,
                &self.solver,
                dt,
            ) && self.s.static_sweep_candidate(
                self.layers.static_tree.committed(),
                &self.solver,
                i,
                children(&self.s.shapes, sim),
            )
        };
        let mut sweep = false;
        if ::core::mem::take(&mut self.broad.deferred_stage_moves) {
            let sims = &awake.sims;
            if scheduler.worker_count() > 1 && sims.len() >= 256 {
                use ::core::sync::atomic::{AtomicBool, Ordering};
                let any = AtomicBool::new(false);
                let deferred = AtomicBool::new(false);
                let margin_squared = c.speculative_distance * c.speculative_distance;
                let outside_shell =
                    |i: usize| awake.states[i].delta_pos.length_squared() > margin_squared;
                self.staging.resize(sims.len(), BodyMoveRecord3d::empty());
                for_each_dense_chunk(
                    &mut self.staging,
                    256,
                    TaskKind::FinalizeBodies,
                    scheduler,
                    |base, dst| {
                        let mut check = static_only && !any.load(Ordering::Relaxed);
                        for (k, rec) in dst.iter_mut().enumerate() {
                            *rec = BodyMoveRecord3d::initial(&sims[base + k]);
                            if !check {
                                continue;
                            }
                            if outside_shell(base + k) {
                                deferred.store(true, Ordering::Relaxed);
                            } else if needs_static(base + k) {
                                any.store(true, Ordering::Relaxed);
                                check = false;
                            }
                        }
                    },
                )?;
                if deferred.into_inner() && !any.load(Ordering::Relaxed) {
                    // Only visit deferred bodies. Every other child chain was
                    // already certified while staging its move record.
                    for_each_dense_chunk(
                        &mut self.staging,
                        256,
                        TaskKind::FinalizeBodies,
                        scheduler,
                        |base, chunk| {
                            if !any.load(Ordering::Relaxed)
                                && (base..base + chunk.len())
                                    .any(|i| outside_shell(i) && needs_static(i))
                            {
                                any.store(true, Ordering::Relaxed);
                            }
                        },
                    )?;
                }
                sweep = any.into_inner();
            } else {
                self.staging.clear();
                self.staging.extend(sims.iter().enumerate().map(|(i, b)| {
                    sweep = sweep || (static_only && needs_static(i));
                    BodyMoveRecord3d::initial(b)
                }));
            }
        } else if static_only {
            sweep = (0..awake.sims.len()).any(needs_static);
        }
        self.broad.sleep.clear();
        let awake_before_sweeps = awake.sims.len();
        let mut staged = self.time_ccd(|world| world.stage_sweeps(filter, scheduler, hooks, dt))?;
        // A force or constraint may accelerate a bullet after the initial wake sweep.
        // Rebuild from pending moves only if CCD actually migrated an island.
        if self.s.sets.awake_set.sims.len() != awake_before_sweeps {
            self.stage_moves();
        }
        // Staged impacts may have woken a sleeping target. Rebuilding the graph
        // on the next eligible tick drains all old nodes before adding new ones.
        let sleeping = c.enable_sleeping && self.has_sleep_eligible_awake();
        // Already staged moving CCD can still owe sensor passes from hook edits.
        let mut in_place = in_place_base && hooks.is_none();
        if !staged && in_place_base && self.s.continuous.is_empty() && (!sweep || hooks.is_none()) {
            if sweep {
                self.time_ccd(|world| world.stage_static_sweeps(filter, scheduler, dt))?;
            }
            // No remaining moving targets or untested static sweeps.
            staged = true;
            in_place = true;
        } else if !staged {
            self.broad
                .ccd
                .prepare_general(self.s.sets.awake_set.sims.len());
        }
        if !staged && !self.s.links.is_empty() && has_static {
            // Ordered hooks and sensors must see the same joint cutoffs as
            // the parallel static path, before any body is finalized.
            self.time_ccd(|world| world.stage_ordered_joint_sweeps(filter, hooks, dt))?;
            staged = true;
        }
        let len = self.s.sets.awake_set.sims.len();
        if in_place {
            self.broad
                .finalize_proxy
                .resize(len, FinalizeProxy::default());
            let single = self.awake_multi_shape_count == 0;
            if single {
                self.broad.finalize_children.clear();
            } else {
                self.layout_finalize_children();
            }
            let pending = ::core::sync::atomic::AtomicU8::new(0);
            {
                let awake = &mut self.s.sets.awake_set;
                let slots = &self.s.slots;
                let shapes = &self.s.shapes;
                let proxies = &self.proxies_by_shape;
                let awake_tree = &self.layers.awake;
                let solver = &self.solver;
                // Returning None leaves the initial pose and velocities intact
                // for ordered CCD or quarantine in the serial fallback.
                let finalize_one =
                    |i: usize,
                     sim: &mut BodySim3d<P>,
                     v: &mut BodyState3d,
                     dst: &mut FinalizeProxy,
                     output: Option<&mut [FinalizeChild]>| {
                        let slot = *slots.get(sim.id.index as usize)?;
                        if !staged && Self::body_needs_sweep(sim, v, slot, shapes, solver, dt) {
                            return None;
                        }
                        let head = sim.head?;
                        let sh = shapes.get(head.index as usize)?;
                        if sh.id != head || sh.owner != sim.id || sh.desc.is_none() {
                            return None;
                        }
                        let mut body_ext = 0.;
                        if sleeping && Self::sleep_eligible(slot) {
                            body_ext = extent(sim, sh.data());
                            if output.is_some() && sh.next.is_some() {
                                for child in children(shapes, sim).skip(1) {
                                    body_ext = max_f32(body_ext, extent(sim, child.ok()?.data()));
                                }
                            }
                        }
                        let (mut next, state, movement, quarantined) =
                            finish_body(*sim, *v, slot, c, dt, body_ext);
                        if !movement.is_finite() || !valid_pos(next.com()) {
                            return None;
                        }
                        let mut flags = if let Some(output) = output
                            && sh.next.is_some()
                        {
                            // No pose or BVH publication until the entire chain passes.
                            // A failed prefix is discarded before ordered CCD fallback.
                            let mut union = Aabb3::EMPTY;
                            let mut out = output.iter_mut();
                            for child in children(shapes, sim) {
                                let child = child.ok()?;
                                if child.data().shape.is_empty() {
                                    continue;
                                }
                                let proxy = (*proxies.get(child.id.index as usize)?)?;
                                let bounds =
                                    proxy_bounds(&next, child.data(), c.speculative_distance);
                                if !valid_bounds(bounds) {
                                    return None;
                                }
                                let item = out.next()?;
                                if item.shape != child.id.index {
                                    return None;
                                }
                                item.bounds = bounds;
                                if union == Aabb3::EMPTY {
                                    if awake_tree.proxy(proxy)?.leaf_id != child.id.index {
                                        return None;
                                    }
                                    dst.proxy = proxy;
                                } else if dst.proxy != proxy {
                                    return None;
                                }
                                union = union.union(bounds);
                            }
                            if union == Aabb3::EMPTY || out.next().is_some() {
                                return None;
                            }
                            dst.bounds = union;
                            let root_flags = proxy_flags(awake_tree, dst.proxy, union);
                            FIN_MULTI_CHILD | root_flags
                        } else {
                            let proxy = (*proxies.get(sh.id.index as usize)?)?;
                            let bounds = proxy_bounds(&next, sh.data(), c.speculative_distance);
                            if !valid_bounds(bounds) {
                                return None;
                            }
                            let flags = proxy_flags(awake_tree, proxy, bounds);
                            if flags != 0 {
                                dst.proxy = proxy;
                                dst.bounds = bounds;
                            }
                            flags
                        };
                        if next.sleep > 0. && solver.prevents_sleep(i, state.lin_vel, state.ang_vel)
                        {
                            next.reset_sleep();
                        }
                        *sim = next;
                        *v = state;
                        if quarantined {
                            flags |= FIN_QUARANTINED;
                        }
                        if flags != 0 {
                            dst.movement = movement;
                        }
                        Some(flags)
                    };
                let run = |base: usize,
                           sims: &mut [BodySim3d<P>],
                           states: &mut [BodyState3d],
                           out: &mut [FinalizeProxy],
                           mut children: &mut [FinalizeChild]| {
                    let mut flags = 0;
                    for (k, ((sim, v), dst)) in sims.iter_mut().zip(states).zip(out).enumerate() {
                        let i = base + k;
                        let count = children.iter().take_while(|child| child.body == i).count();
                        let (own, rest) = children.split_at_mut(count);
                        children = rest;
                        dst.flags = finalize_one(i, sim, v, dst, Some(own)).unwrap_or(FIN_SERIAL);
                        flags |= dst.flags;
                    }
                    if flags != 0 {
                        pending.fetch_or(flags, ::core::sync::atomic::Ordering::Relaxed);
                    }
                };
                let proxies = &mut self.broad.finalize_proxy;
                let children = &mut self.broad.finalize_children;
                if single {
                    for_each_dense_indexed(
                        &mut awake.sims,
                        &mut awake.states,
                        proxies,
                        TaskKind::FinalizeBodies,
                        scheduler,
                        |base, sims, states, out| {
                            let mut flags = 0;
                            for (k, ((sim, v), dst)) in
                                sims.iter_mut().zip(states).zip(out).enumerate()
                            {
                                dst.flags =
                                    finalize_one(base + k, sim, v, dst, None).unwrap_or(FIN_SERIAL);
                                flags |= dst.flags;
                            }
                            if flags != 0 {
                                pending.fetch_or(flags, ::core::sync::atomic::Ordering::Relaxed);
                            }
                        },
                    )?;
                } else if scheduler.worker_count() <= 1 || len <= 128 {
                    run(0, &mut awake.sims, &mut awake.states, proxies, children);
                } else {
                    // Split the variable-length child buffer at body boundaries.
                    // Borrowed ranges live on the stack for this fork/join only.
                    const RANGES: usize = 64;
                    let grain = len.div_ceil(RANGES).max(128);
                    let mut ranges = awake
                        .sims
                        .chunks_mut(grain)
                        .zip(awake.states.chunks_mut(grain))
                        .zip(proxies.chunks_mut(grain));
                    let mut tail = children.as_mut_slice();
                    let mut jobs: [_; RANGES] = ::core::array::from_fn(|k| {
                        let ((sims, states), out) = ranges.next()?;
                        let end = tail.partition_point(|child| child.body < (k + 1) * grain);
                        let own = tail.split_off_mut(..end)?;
                        Some((k * grain, sims, states, out, own))
                    });
                    for_each_dense_chunk(
                        &mut jobs[..len.div_ceil(grain)],
                        1,
                        TaskKind::FinalizeBodies,
                        scheduler,
                        |_, jobs| {
                            for (base, sims, states, out, own) in jobs.iter_mut().flatten() {
                                run(*base, sims, states, out, own);
                            }
                        },
                    )?;
                }
            }
            let pending = pending.into_inner();
            if pending & FIN_SERIAL != 0 {
                self.broad.finalize_children.retain(|child| {
                    self.broad.finalize_proxy[child.body].flags & FIN_MULTI_CHILD != 0
                });
                let prev_contacts = self.s.contacts.pairs.len();
                for i in 0..len {
                    if self.broad.finalize_proxy[i].flags & FIN_SERIAL == 0 {
                        continue;
                    }
                    let b = self.s.sets.awake_set.sims[i];
                    let mut v = self.s.sets.awake_set.states[i];
                    let slot = self.s.slot(b.id)?;
                    if !staged
                        && Self::body_needs_sweep(&b, &v, slot, &self.s.shapes, &self.solver, dt)
                    {
                        self.time_ccd(|world| world.sweep(&b, &mut v, filter, hooks))?;
                    }
                    let Finalized {
                        mut sim,
                        state,
                        movement,
                        quarantined,
                        ..
                    } = self.finalize_compound(b, v, slot, dt, sleeping)?;
                    if sim.sleep > 0. && self.solver.prevents_sleep(i, state.lin_vel, state.ang_vel)
                    {
                        sim.reset_sleep();
                    }
                    self.s.sets.awake_set.sims[i] = sim;
                    self.s.sets.awake_set.states[i] = state;
                    self.broad.finalize_proxy[i].movement = movement;
                    if quarantined {
                        self.broad.finalize_proxy[i].flags |= FIN_QUARANTINED;
                    }
                }
                self.finalize_ccd_contacts(prev_contacts);
            }
            if sleeping {
                let _ = self.refresh_islands()?;
            }
            if pending != 0 {
                let mut child_index = 0;
                let mut dirty = self.dirty;
                self.dirty = true;
                for i in 0..len {
                    let f = self.broad.finalize_proxy[i];
                    if f.flags == 0 {
                        continue;
                    }
                    if f.flags & FIN_SERIAL != 0 {
                        let sim = self.s.sets.awake_set.sims[i];
                        dirty |= self.refit_moving(&sim, ProxyOwner::Awake, f.movement, false)?;
                    } else {
                        if f.flags & FIN_MULTI_CHILD != 0 {
                            let start = child_index;
                            let body = self.s.sets.awake_set.sims[i].id.index;
                            let aggregate = self.layers.aggregates.has(body);
                            while let Some(child) = self.broad.finalize_children.get(child_index) {
                                if child.body != i {
                                    break;
                                }
                                if aggregate {
                                    self.layers.aggregates.put(
                                        body,
                                        child_index - start,
                                        child.shape,
                                        child.bounds,
                                    );
                                }
                                child_index += 1;
                            }
                        }
                        dirty |= commit_proxy(
                            &mut self.layers.awake,
                            f.proxy,
                            f.bounds,
                            f.movement,
                            f.flags,
                        )?;
                    }
                    if f.flags & FIN_QUARANTINED != 0 {
                        self.events.quarantined.push(QuarantineEvent {
                            body_id: self.s.sets.awake_set.sims[i].id,
                            reason: PhysicsError::NonFinite,
                        });
                    }
                }
                self.dirty = dirty;
            }
            if sleeping {
                for i in 0..len {
                    let sim = self.s.sets.awake_set.sims[i];
                    if let Some(root) = self.islands.island_of(sim.id.index) {
                        let (_, time, steps, iters) = self.islands.state(root).ok_or(BAD)?;
                        self.islands
                            .set_state(root, true, min_f32(time, sim.sleep), steps, iters);
                        if baryx_core::sleep::sleep_ready(sim.sleep, c.sleep_time_threshold) {
                            self.broad.sleep.push(root);
                        }
                    }
                }
            }
        } else {
            let awake = &mut self.s.sets.awake_set;
            let slots = &self.s.slots;
            let shapes = &self.s.shapes;
            let proxies = &self.proxies_by_shape;
            let output = &mut self.finalized;
            output.resize(len, None);
            for_each_dense_range(
                &mut awake.sims,
                &mut awake.states,
                output,
                scheduler,
                |sims, states, results| {
                    for ((sim, v), result) in sims.iter_mut().zip(states).zip(results) {
                        *result = None;
                        let Some(slot) = slots.get(sim.id.index as usize).copied() else {
                            continue;
                        };
                        let Some(sh) = sim.head.and_then(|id| shapes.get(id.index as usize)) else {
                            continue;
                        };
                        let Some(proxy) = proxies[sh.id.index as usize] else {
                            continue;
                        };
                        if sh.next.is_some() {
                            continue;
                        }
                        let d = sh.data();
                        if !staged && Self::body_needs_sweep(sim, v, slot, shapes, &self.solver, dt)
                        {
                            continue;
                        }
                        let (next, state, movement, quarantined) = finish_body(
                            *sim,
                            *v,
                            slot,
                            c,
                            dt,
                            if sleeping && Self::sleep_eligible(slot) {
                                extent(sim, d)
                            } else {
                                0.
                            },
                        );
                        let bounds = proxy_bounds(&next, d, c.speculative_distance);
                        if bounds.min.is_finite()
                            && bounds.max.is_finite()
                            && bounds.intersects(bounds)
                            && movement.is_finite()
                            && valid_pos(next.com())
                        {
                            *result = Some(Finalized {
                                sim: next,
                                state,
                                single: Some((proxy, bounds)),
                                movement,
                                quarantined,
                            });
                        }
                    }
                },
            )?;
            // Complete CCD and validate every compound before publishing any pose.
            let prev_contacts = self.s.contacts.pairs.len();
            let ordered = !staged && hooks.is_some();
            if ordered {
                self.broad.ccd.order_sources(&self.s.sets.awake_set.sims);
            }
            for rank in 0..self.finalized.len() {
                let i = if ordered {
                    self.broad.ccd.ordered_sources[rank]
                } else {
                    rank
                };
                if self.finalized[i].is_some() {
                    continue;
                }
                let b = self.s.sets.awake_set.sims[i];
                let mut v = self.s.sets.awake_set.states[i];
                let slot = self.s.slot(b.id)?;
                if !staged && Self::body_needs_sweep(&b, &v, slot, &self.s.shapes, &self.solver, dt)
                {
                    self.time_ccd(|world| world.sweep(&b, &mut v, filter, hooks))?;
                }
                self.finalized[i] = Some(self.finalize_compound(b, v, slot, dt, sleeping)?);
            }
            self.finalize_ccd_contacts(prev_contacts);
            self.time_ccd(|world| world.sensor_sweeps(filter, staged))?;
            #[cfg(feature = "articulation")]
            if !self.s.trees.is_empty() {
                let before = self.events.quarantined.len();
                self.s.trees.finish_tick(
                    dt,
                    self.s.config,
                    self.s.gravity,
                    &mut self.events,
                    &mut self.s.sets.awake_set.states,
                )?;
                if self.events.quarantined.len() != before {
                    self.broad.hook_cache.discard_failed(&self.s.trees);
                }
                // Rebuild any staged publication invalidated by a late tree fault.
                for &i in self.s.trees.restored_rigids() {
                    let awake = &self.s.sets.awake_set;
                    let b = awake.sims[i];
                    self.finalized[i] = Some(self.finalize_compound(
                        b,
                        awake.states[i],
                        self.s.slot(b.id)?,
                        dt,
                        sleeping,
                    )?);
                }
                self.s.custom.sync_live_articulation_supports(&self.s.trees);
            }
            // Relax has accumulated the predicted substep motion. Apply only
            // the residual from that prediction to the final CCD pose, once per
            // endpoint, before replacing the tick-start sims.
            if has_phase_joints {
                for link in &mut self.s.links {
                    if !matches!(
                        link.desc.kind,
                        JointKind3d::Gear(_) | JointKind3d::RackAndPinion(_)
                    ) {
                        continue;
                    }
                    for id in [link.desc.body_a, link.desc.body_b] {
                        let slot = self.s.slots.get(id.index as usize).ok_or(BAD)?;
                        if slot.set_index != SET_AWAKE || slot.body_type() != BodyType::Dynamic {
                            continue;
                        }
                        let i = slot.local_index as usize;
                        let awake = &self.s.sets.awake_set;
                        let predicted = if staged {
                            self.broad.ccd.predicted(i)
                        } else {
                            awake.states[i]
                        };
                        let mut before = awake.sims[i];
                        (before.position, before.rotation) = before.integrated_pose(predicted);
                        let actual = self.finalized[i].ok_or(BAD)?.sim;
                        if before.position != actual.position || before.rotation != actual.rotation
                        {
                            link.adjust_phase(
                                id == link.desc.body_a,
                                before.rotation,
                                actual.rotation,
                                actual.com().sub_to_f32(before.com()),
                            );
                        }
                    }
                }
            }
            if sleeping {
                let _ = self.refresh_islands()?;
            }
            // Publish in awake index order. Mark dirty before any fallible proxy write.
            let mut dirty = self.dirty;
            self.dirty = true;
            for i in 0..self.finalized.len() {
                let Finalized {
                    mut sim,
                    state,
                    single,
                    movement,
                    quarantined,
                } = self.finalized[i].ok_or(BAD)?;
                if let Some((proxy, bounds)) = single {
                    dirty |= self
                        .layers
                        .awake
                        .try_update_proxy(proxy, bounds, movement)?;
                } else {
                    dirty |= self.refit_moving(&sim, ProxyOwner::Awake, movement, false)?;
                }
                if sim.sleep > 0. && self.solver.prevents_sleep(i, state.lin_vel, state.ang_vel) {
                    sim.reset_sleep();
                }
                self.s.sets.awake_set.sims[i] = sim;
                self.s.sets.awake_set.states[i] = state;
                if quarantined {
                    self.events.quarantined.push(QuarantineEvent {
                        body_id: sim.id,
                        reason: PhysicsError::NonFinite,
                    });
                }
                if sleeping && let Some(root) = self.islands.island_of(sim.id.index) {
                    let (_, time, steps, iters) = self.islands.state(root).ok_or(BAD)?;
                    self.islands
                        .set_state(root, true, min_f32(time, sim.sleep), steps, iters);
                    if baryx_core::sleep::sleep_ready(sim.sleep, c.sleep_time_threshold) {
                        self.broad.sleep.push(root);
                    }
                }
            }
            self.dirty = dirty;
        }
        if sleeping {
            self.finish_sleep(c)?;
        }
        #[cfg(feature = "articulation")]
        if !sleeping {
            self.finish_loop_sleep(c)?;
        }
        Ok(())
    }
    fn layout_finalize_children(&mut self) {
        let out = &mut self.broad.finalize_children;
        out.clear();
        let shapes = &self.s.shapes;
        for (body, sim) in self.s.sets.awake_set.sims.iter().enumerate() {
            let Some(head) = sim.head.and_then(|id| shapes.get(id.index as usize)) else {
                continue;
            };
            if head.next.is_none() {
                continue;
            }
            // A malformed chain is handled by finalize_one and its serial fallback.
            for sh in children(shapes, sim).map_while(Result::ok) {
                if !sh.data().shape.is_empty() {
                    out.push(FinalizeChild {
                        body,
                        shape: sh.id.index,
                        bounds: Aabb3::EMPTY,
                    });
                }
            }
        }
    }

    fn finish_sleep(&mut self, c: SolverConfig) -> Res {
        for k in 0..self.s.links.len() {
            let d = self.s.links[k].desc;
            let sa = self.s.slot(d.body_a)?;
            let sb = self.s.slot(d.body_b)?;
            if sa.set_index >= SET_DISABLED || sb.set_index >= SET_DISABLED {
                continue;
            }
            let a = self.s.sim(sa);
            let b = self.s.sim(sb);
            if d.prevents_sleep(
                a,
                b,
                self.s.links[k].cache.phase,
                c.linear_slop,
                &self.s.paths,
            ) {
                for slot in [sa, sb] {
                    if slot.set_index != SET_AWAKE {
                        continue;
                    }
                    let sim = self.sim_mut(slot);
                    sim.reset_sleep();
                    let body_index = sim.id.index;
                    if let Some(id) = self.islands.island_of(body_index)
                        && let Some((_, _, x, y)) = self.islands.state(id)
                    {
                        self.islands.set_state(id, true, 0., x, y);
                    }
                }
            }
        }
        for body in self.s.custom.sleep_preventing_bodies(&self.s).chain(
            self.events
                .broken_joints
                .iter()
                .flat_map(|e| [e.body_a, e.body_b]),
        ) {
            if let Some(id) = self.islands.island_of(body.index)
                && let Some((_, _, x, y)) = self.islands.state(id)
            {
                self.islands.set_state(id, true, 0., x, y);
            }
        }
        #[cfg(feature = "articulation")]
        self.finish_loop_sleep(c)?;
        self.broad.sleep.sort_unstable();
        self.broad.sleep.dedup();

        let islands = &self.islands;
        self.broad.sleep.retain(|&root| {
            islands.state(root).is_some_and(|(_, t, _, _)| {
                baryx_core::sleep::sleep_ready(t, c.sleep_time_threshold)
            })
        });
        if !self.broad.sleep.is_empty() {
            // Only newly parked islands generate a transition. A soft pose
            // correction can also stage a body that was already asleep.
            for record in &mut self.staging {
                if let Some(root) = self.islands.island_of(record.body_id.index)
                    && self.broad.sleep.binary_search(&root).is_ok()
                {
                    record.went_to_sleep = true;
                }
            }
            self.freeze_ready()?;
        }
        Ok(())
    }
    // A body can accumulate at most dt of quiet time. Reserve writes for
    // every possible migration and swap-remove tail before integrating.
    // Bodies woken during detection already have private pages.
    pub(in crate::world) fn preflight_sleep(&mut self, dt: f32) -> Res {
        let cfg = self.s.config;
        if self.awake_sleep_eligible_count.is_none() {
            self.awake_sleep_eligible_count = Some(self.count_sleep_eligible());
        }
        if self.limits.is_none() || !cfg.enable_sleeping || !self.has_sleep_eligible_awake() {
            return Ok(());
        }
        let count = self.s.sets.awake_set.sims.len();
        let mut eligible = 0;
        for i in 0..count {
            let b = &self.s.sets.awake_set.sims[i];
            if !baryx_core::sleep::sleep_ready(
                baryx_core::sleep::advance_sleep_time(b.sleep, dt, true),
                cfg.sleep_time_threshold,
            ) {
                continue;
            }
            let slot = self.s.slot(b.id)?;
            if slot.body_type() == BodyType::Dynamic && slot.flags() & body_flags::ENABLE_SLEEP != 0
            {
                self.preflight_body(b.id)?;
                eligible += 1;
            }
        }
        for i in count - eligible..count {
            self.slot_mut(self.s.sets.awake_set.sims[i].id.index)?;
        }
        Ok(())
    }
    // Partition constraints once even if thousands of independent stacks
    // fall asleep together. Island graph node IDs are allocation-local, so
    // assign sleeping set IDs in order of the lowest member handle.
    pub(in crate::world) fn freeze_ready(&mut self) -> Res {
        self.solver.invalidate_plan();
        let graph = &self.islands;
        let members = &mut self.broad.members;
        members.clear();
        members.resize(self.s.sets.awake_set.sims.len(), NULL_INDEX);
        let jobs = &mut self.pools.freezing;
        jobs.clear();
        for &root in &self.broad.sleep {
            let mut slab = self.pools.sleep.pop().unwrap_or_default();
            let dst = Arc::get_mut(&mut slab).ok_or(BAD)?;
            dst.bodies.clear();
            dst.joints.clear();
            dst.contacts.clear();
            graph.visit_bodies(root, |i| {
                if let Some(s) = self.s.slots.get(i as usize) {
                    dst.bodies.push(*self.s.sim(*s));
                    members[s.local_index as usize] = jobs.len() as u32;
                }
            });
            for b in &mut dst.bodies {
                b.sleep_drift = [Vec3::ZERO; 3];
            }
            dst.bodies.sort_unstable_by_key(|b| b.id);
            jobs.push(slab);
        }
        let job = |id: BodyId| {
            let s = self.s.slots.get(id.index as usize)?;
            if s.set_index != SET_AWAKE {
                return None;
            }
            let i = members[s.local_index as usize];
            (i != NULL_INDEX).then_some(i as usize)
        };
        let retained = &mut self.broad.next;
        retained.clear();
        let contacts = &mut self.s.contacts;
        for &p in contacts.live_pairs() {
            let w = contacts.warm(&p);
            if let Some(i) = p.bodies.into_iter().find_map(job) {
                Arc::get_mut(&mut jobs[i]).ok_or(BAD)?.contacts.add(p, w);
            } else {
                retained.add(p, w);
            }
        }
        ::core::mem::swap(contacts, retained);
        self.broad.contact_index.reset();
        self.s.links.retain(|j| {
            if let Some(i) = job(j.desc.body_a).or_else(|| job(j.desc.body_b))
                && let Some(dst) = Arc::get_mut(&mut jobs[i])
            {
                dst.joints.push(*j);
                false
            } else {
                true
            }
        });
        let custom = self
            .s
            .custom
            .slab_supports(&self.s, |id| job(id).map(|i| jobs[i].bodies[0].id));
        Self::index_supports(&self.s, &mut self.broad.supports, custom);
        jobs.sort_unstable_by_key(|s| ::core::cmp::Reverse(s.bodies[0].id));
        while let Some(slab) = self.pools.freezing.pop() {
            self.index_slab_edges(&slab);
            self.install_slab(slab)?;
        }
        Ok(())
    }
    pub(in crate::world) fn freeze_single(&mut self, id: BodyId) -> Res {
        self.solver.invalidate_plan();
        let mut slab = self.pools.sleep.pop().unwrap_or_default();
        let dst = Arc::get_mut(&mut slab).ok_or(BAD)?;
        dst.bodies.clear();
        dst.contacts.clear();
        dst.joints.clear();
        dst.bodies.push(BodySim3d {
            sleep_drift: Default::default(),
            ..*self.s.sim(self.s.slot(id)?)
        });
        self.index_slab(&slab);
        self.install_slab(slab)
    }
    fn install_slab(&mut self, slab: Arc<SleepingIslandSlab3d<P>>) -> Res {
        members_for_slab(&slab, &mut self.broad.members);
        for b in &slab.bodies {
            let s = self.s.slot(b.id)?;
            self.forget(b.id.index, None);
            self.proxies(s, false)?;
            self.take(s)?;
        }
        self.s.sets.prepare_sleeping_write(&mut self.pools.roots);
        let set = self.s.sets.alloc_sleeping_set(slab);
        let frozen = self
            .s
            .sets
            .sleeping_directory()
            .get((set - FIRST_SLEEPING_SET) as usize)
            .and_then(Option::as_ref)
            .ok_or(BAD)?;
        self.s.links.park(set, &frozen.joints);
        for k in 0..self.broad.members.len() {
            let s = self.slot_mut(self.broad.members[k])?;
            s.set_index = set;
            s.local_index = k as u32;
            let s = *s;
            self.proxies(s, true)?;
        }
        Ok(())
    }
}

pub(super) fn members_for_slab<P>(slab: &SleepingIslandSlab3d<P>, members: &mut Vec<u32>) {
    members.clear();
    members.extend(slab.bodies.iter().map(|b| b.id.index));
}

#[cfg(all(test, feature = "std"))]
mod h1_tests {
    use super::*;

    #[test]
    fn compound_finalize_reuses_children_and_updates_contained_proxies_without_allocating() {
        extern crate std;
        let isolated = std::env::args().any(|arg| arg == "--exact");
        let mut world = World3d::try_with_config(Vec3::ZERO, SolverConfig::default()).unwrap();
        let pool = ResidentThreadPool::new(8);
        for i in 0..320 {
            let id = world
                .create_body(BodyDesc3d {
                    linear_velocity: Vec3::Y * 0.001,
                    ..BodyDesc3d::dynamic_at(Vec3::X * (i as f32 * 2.))
                })
                .unwrap();
            for offset in [Vec3::ZERO, Vec3::X, Vec3::Z] {
                let mut d =
                    ShapeDesc3d::new(Shape3d::Box(Box3d::try_new(Vec3::splat(0.25)).unwrap()));
                d.local_transform.p = offset * 0.5;
                world.attach_shape(id, d).unwrap();
            }
        }
        for _ in 0..8 {
            world.step_with_scheduler(1. / 60., &pool).unwrap();
        }
        let before = COUNTER.counts();
        for _ in 0..4 {
            world.step_with_scheduler(1. / 60., &pool).unwrap();
        }
        if isolated {
            assert_eq!(COUNTER.counts(), before);
        }
        assert!(
            world
                .broad
                .finalize_proxy
                .iter()
                .all(|f| f.flags == FIN_MULTI_CHILD | FIN_TIGHT_ONLY)
        );
        assert_eq!(world.broad.finalize_children.len(), 960);
        for child in &world.broad.finalize_children {
            assert_eq!(world.slab_bounds(child.shape), child.bounds);
        }
    }

    #[test]
    fn mixed_proxy_updates_follow_body_and_child_order_after_restore() {
        let mut world = World3d::try_with_config(Vec3::ZERO, SolverConfig::default()).unwrap();
        let mut expected = Vec::new();
        for i in 0..270 {
            let (speed, flags) = [(0., 0), (0.1, FIN_TIGHT_ONLY), (12., FIN_ESCAPED)][i % 3];
            let id = world
                .create_body(BodyDesc3d {
                    linear_velocity: Vec3::Y * speed,
                    ..BodyDesc3d::dynamic_at(Vec3::X * (i as f32 * 3.))
                })
                .unwrap();
            let count = if i % 2 == 0 { 3 } else { 1 };
            for k in 0..count {
                let mut d = ShapeDesc3d::new(Shape3d::Sphere(Sphere3d::try_new(0.2).unwrap()));
                d.local_transform.p = Vec3::Z * (k as f32 * 0.5);
                world.attach_shape(id, d).unwrap();
            }
            if count > 1 {
                let mut cursor = world.s.sets.awake_set.sims[i].head;
                while let Some(id) = cursor {
                    expected.push((i, id.index, flags));
                    cursor = world.s.shape(id).unwrap().next;
                }
            }
        }
        let mut snapshot = World3dSnapshot::default();
        world.capture_snapshot(&mut snapshot);
        let mut reference = None;
        for workers in [1, 4, 8] {
            if workers != 1 {
                world.restore_snapshot(&snapshot).unwrap();
            }
            world
                .step_with_scheduler(1. / 60., &ResidentThreadPool::new(workers))
                .unwrap();
            let children = &world.broad.finalize_children;
            assert_eq!(children.len(), expected.len());
            for (child, &entry) in children.iter().zip(&expected) {
                assert_eq!(
                    (
                        child.body,
                        child.shape,
                        world.broad.finalize_proxy[child.body].flags & !FIN_MULTI_CHILD
                    ),
                    entry
                );
                assert_eq!(world.slab_bounds(child.shape), child.bounds);
            }
            world.validate_invariants().unwrap();
            let digest = world.state_digest(DigestMode::ExactInternal).unwrap();
            assert_eq!(*reference.get_or_insert(digest), digest);
        }
    }

    #[test]
    fn parallel_merge_finalize_and_static_ccd_match_serial_bit_for_bit() {
        let run = |workers: usize| -> ([u8; 32], usize, usize) {
            let mut w = World3d::try_with_config(
                -Vec3::Y * 9.81,
                SolverConfig {
                    enable_sleeping: false,
                    min_parallel_color_constraints: 4,
                    ..Default::default()
                },
            )
            .unwrap();
            let floor = w
                .create_body(BodyDesc3d::static_at(-Vec3::Y * 0.5))
                .unwrap();
            w.attach_shape(
                floor,
                ShapeDesc3d::new(Shape3d::Box(
                    Box3d::try_new(Vec3::new(40., 0.5, 40.)).unwrap(),
                )),
            )
            .unwrap();
            // Mix fast-falling spheres (parallel static CCD with actual hits)
            // and stacked boxes (parallel non-persistent merge + persistent refresh).
            for i in 0..32 {
                let mut d = BodyDesc3d::dynamic_at(Vec3::new(
                    (i % 8) as f32 * 2.0 - 7.0,
                    2.0 + (i / 8) as f32 * 0.9,
                    -4.0,
                ));
                d.linear_velocity = Vec3::new(0.5, -18.0, 0.0);
                let id = w.create_body(d).unwrap();
                w.attach_shape(
                    id,
                    ShapeDesc3d::new(Shape3d::Sphere(Sphere3d::try_new(0.35).unwrap())),
                )
                .unwrap();
            }
            for i in 0..32 {
                let id = w
                    .create_body(BodyDesc3d::dynamic_at(Vec3::new(
                        (i % 8) as f32 * 1.2 - 4.0,
                        0.5 + (i / 8) as f32 * 1.02,
                        4.0,
                    )))
                    .unwrap();
                w.attach_shape(
                    id,
                    ShapeDesc3d::new(Shape3d::Box(Box3d::try_new(Vec3::splat(0.5)).unwrap())),
                )
                .unwrap();
            }
            let pool = ResidentThreadPool::new(workers);
            let mut total_events = 0usize;
            let mut total_moves = 0usize;
            for _ in 0..18 {
                w.step_with_scheduler(1. / 60., &pool).unwrap();
                total_events += w.events().contacts.len();
                total_moves += w.moved_bodies().len();
            }
            (
                w.state_digest(DigestMode::ExactInternal).unwrap(),
                total_events,
                total_moves,
            )
        };
        let expected = run(1);
        for workers in [2, 4, 8] {
            assert_eq!(run(workers), expected, "workers={workers}");
        }
    }
}

#[test]
fn reserves_finalize_and_pair_buffers() {
    let mut w = World3d::new();
    w.reserve_rollback_capacity(128, 384, 256, 2).unwrap();
    assert!(w.broad.finalize_proxy.capacity() >= 128);
    assert!(w.broad.finalize_children.capacity() >= 384);
    assert!(w.broad.found.capacity() >= 512);
}

impl Broad {
    pub(in crate::world) fn reserve_finalize(&mut self, bodies: usize, shapes: usize) -> Res {
        rollback::reserve(&mut self.finalize_proxy, bodies)?;
        rollback::reserve(&mut self.finalize_children, shapes)
    }
}

#[test]
fn batch_sleep_indexes_static_anchors_with_linear_custom_member_visits() {
    use ::core::sync::atomic::{AtomicUsize, Ordering};
    #[derive(Clone)]
    struct Anchor([BodyId; 2], Arc<AtomicUsize>);
    impl UserConstraint for Anchor {
        fn bodies(&self) -> &[BodyId] {
            self.1.fetch_add(1, Ordering::Relaxed);
            &self.0
        }
    }
    impl UserConstraint3d for Anchor {
        fn prevents_sleep(&self) -> bool {
            false
        }
        fn jacobian(&self, _: usize, _: BodyId) -> (Vec3, Vec3) {
            (Vec3::ZERO, Vec3::ZERO)
        }
        fn encode_deterministic(&self, _: &mut CanonicalHasher) -> Res {
            Ok(())
        }
    }
    let mut w = World3d::try_with_config(Vec3::ZERO, SolverConfig::default()).unwrap();
    let visits = Arc::new(AtomicUsize::new(0));
    let mut pairs = Vec::new();
    for i in 0..64 {
        let p = Vec3::X * i as f32;
        let b = w.create_body(BodyDesc3d::dynamic_at(p)).unwrap();
        let a = w.create_body(BodyDesc3d::static_at(p)).unwrap();
        w.register_user_constraint(Anchor([b, a], visits.clone()))
            .unwrap();
        pairs.push((b, a));
    }
    w.step(0.01).unwrap();
    w.broad.sleep.clear();
    for &(body, _) in &pairs {
        w.broad.sleep.push(w.islands.island_of(body.index).unwrap());
    }
    visits.store(0, Ordering::Relaxed);
    w.freeze_ready().unwrap();
    assert!(visits.load(Ordering::Relaxed) <= 3 * pairs.len());
    for (body, anchor) in pairs {
        assert_eq!(w.is_body_awake(body), Some(false));
        assert_eq!(w.broad.supports[anchor.index as usize], [body]);
    }
}

#[test]
fn compound_finalize_agrees_with_serial_pose_quarantine_and_sleep() {
    let mut world = World3d::try_with_config(Vec3::ZERO, SolverConfig::default()).unwrap();
    let id = world
        .create_body(BodyDesc3d::dynamic_at(Vec3::ZERO))
        .unwrap();
    for offset in [Vec3::ZERO, Vec3::X, Vec3::Y] {
        let mut d = ShapeDesc3d::new(Shape3d::Box(Box3d::try_new(Vec3::splat(0.25)).unwrap()));
        d.local_transform.p = offset;
        world.attach_shape(id, d).unwrap();
    }
    let dt = 1. / 60.;
    // Seed the solver's sleep budget before driving finalize directly.
    world.step(dt).unwrap();
    for flags in [0, 1, 0] {
        let slot = world.s.slot(id).unwrap();
        let b = *world.s.sim(slot);
        let v = BodyState3d {
            flags,
            delta_pos: Vec3::Y * 0.00001,
            ..Default::default()
        };
        world.s.sets.awake_set.states[slot.local_index as usize] = v;
        let expected = world.finalize_compound(b, v, slot, dt, true).unwrap();
        let events = world.events.quarantined.len();
        world
            .finalize(dt, &AllowAllContactFilter, &InlineScheduler, None)
            .unwrap();
        let actual = world.s.sim(slot);
        assert_eq!(actual.position, expected.sim.position);
        assert_eq!(actual.sleep.to_bits(), expected.sim.sleep.to_bits());
        assert_eq!(actual.sleep_drift, expected.sim.sleep_drift);
        assert_eq!(
            world.events.quarantined.len() - events,
            usize::from(expected.quarantined)
        );
        assert_eq!(world.broad.finalize_children.len(), 3);
        for child in &world.broad.finalize_children {
            let shape = world.s.by_index(child.shape).data();
            let bounds = proxy_bounds(&expected.sim, shape, world.s.config.speculative_distance);
            assert_eq!(child.bounds, bounds);
            assert_eq!(world.slab_bounds(child.shape), bounds);
        }
    }
}
