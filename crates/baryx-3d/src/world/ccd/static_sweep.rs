//! Independent static CCD. No motion versions, bends or recast heap.
use super::*;
use pipeline::trim_joint_paths;

const STATIC_CHUNK: usize = 32;

impl<P: WorldPos3> World3dCore<P> {
    pub(in crate::world) fn collect_static_candidates(
        &mut self,
        static_only: bool,
        dt: f32,
        scheduler: &dyn TaskScheduler,
    ) -> Res<bool> {
        let c = self.s.config;
        let awake = &self.s.sets.awake_set;
        let s = &self.s;
        let static_tree = self.layers.static_tree.committed();
        let solver = &self.solver;
        let needs_static = |i: usize| {
            let sim = &awake.sims[i];
            let Ok(slot) = s.slot(sim.id) else {
                return true;
            };
            let mut cursor = sim.head;
            let owner = sim.id;
            let children = ::core::iter::from_fn(move || {
                let id = cursor.take()?;
                let child = s
                    .shapes
                    .get(id.index as usize)
                    .filter(|sh| sh.id == id && sh.owner == owner && sh.desc.is_some())
                    .ok_or(BAD);
                if let Ok(sh) = child {
                    cursor = sh.next;
                }
                Some(child)
            });
            Self::body_needs_sweep(sim, &awake.states[i], slot, &s.shapes, solver, dt)
                && s.static_sweep_candidate(static_tree, solver, i, children)
        };
        let mut sweep = false;
        self.broad.ccd.static_candidates.clear();
        if ::core::mem::take(&mut self.broad.deferred_stage_moves) {
            let sims = &awake.sims;
            if scheduler.worker_count() > 1 && sims.len() >= 256 {
                self.staging.resize(sims.len(), BodyMoveRecord3d::empty());
                if static_only {
                    use ::core::sync::atomic::{AtomicBool, Ordering};
                    let deferred = AtomicBool::new(false);
                    let margin_squared = c.speculative_distance * c.speculative_distance;
                    let outside_shell =
                        |i: usize| awake.states[i].delta_pos.length_squared() > margin_squared;
                    self.broad.ccd.static_mask.resize(sims.len(), 0);
                    for_each_dense_pair(
                        &mut self.staging,
                        &mut self.broad.ccd.static_mask,
                        256,
                        TaskKind::FinalizeBodies,
                        scheduler,
                        |base, dst, flags| {
                            for (k, (rec, flag)) in dst.iter_mut().zip(flags).enumerate() {
                                let i = base + k;
                                *rec = BodyMoveRecord3d::initial(&sims[i]);
                                if outside_shell(i) {
                                    *flag = 0;
                                    deferred.store(true, Ordering::Relaxed);
                                } else {
                                    *flag = u8::from(needs_static(i));
                                }
                            }
                        },
                    )?;
                    if deferred.into_inner() {
                        for_each_dense_chunk(
                            &mut self.broad.ccd.static_mask,
                            256,
                            TaskKind::FinalizeBodies,
                            scheduler,
                            |base, flags| {
                                for (k, flag) in flags.iter_mut().enumerate() {
                                    let i = base + k;
                                    if outside_shell(i) {
                                        *flag = u8::from(needs_static(i));
                                    }
                                }
                            },
                        )?;
                    }
                    for (i, &m) in self.broad.ccd.static_mask.iter().enumerate() {
                        if m != 0 {
                            self.broad.ccd.static_candidates.push(i);
                        }
                    }
                    sweep = !self.broad.ccd.static_candidates.is_empty();
                } else {
                    for_each_dense_chunk(
                        &mut self.staging,
                        256,
                        TaskKind::FinalizeBodies,
                        scheduler,
                        |base, dst| {
                            for (k, rec) in dst.iter_mut().enumerate() {
                                *rec = BodyMoveRecord3d::initial(&sims[base + k]);
                            }
                        },
                    )?;
                }
            } else {
                self.staging.clear();
                for (i, b) in sims.iter().enumerate() {
                    if static_only && needs_static(i) {
                        self.broad.ccd.static_candidates.push(i);
                    }
                    self.staging.push(BodyMoveRecord3d::initial(b));
                }
                sweep = !self.broad.ccd.static_candidates.is_empty();
            }
        } else if static_only {
            if scheduler.worker_count() > 1 && awake.sims.len() >= 256 {
                self.broad.ccd.static_mask.resize(awake.sims.len(), 0);
                for_each_dense_chunk(
                    &mut self.broad.ccd.static_mask,
                    256,
                    TaskKind::FinalizeBodies,
                    scheduler,
                    |base, flags| {
                        for (k, flag) in flags.iter_mut().enumerate() {
                            *flag = u8::from(needs_static(base + k));
                        }
                    },
                )?;
                for (i, &m) in self.broad.ccd.static_mask.iter().enumerate() {
                    if m != 0 {
                        self.broad.ccd.static_candidates.push(i);
                    }
                }
            } else {
                for i in 0..awake.sims.len() {
                    if needs_static(i) {
                        self.broad.ccd.static_candidates.push(i);
                    }
                }
            }
            sweep = !self.broad.ccd.static_candidates.is_empty();
        }
        Ok(sweep)
    }

    // Keep the tick-start scene immutable until all searches and responses finish.
    pub(in crate::world) fn stage_static_sweeps(
        &mut self,
        filter: &dyn PureParallelContactFilter,
        scheduler: &dyn TaskScheduler,
        dt: f32,
        use_candidates: bool,
    ) -> Res {
        debug_assert!(self.broad.ccd.moving.leaves.is_empty());
        debug_assert!(self.s.passage.surfaces.is_empty());
        let scratch = &mut self.broad.ccd;
        let scene = SweepScene {
            s: &self.s,
            solver: &self.solver,
            sleeping: self.layers.sleeping.committed(),
            static_tree: self.layers.static_tree.committed(),
            awake: self.layers.awake.committed(),
            moving: &scratch.moving,
            #[cfg(feature = "articulation")]
            tree_versions: &scratch.tree_versions,
            versions: &[],
            cutoffs: &[],
            finals: &[],
            suppressed: &self.broad.suppressed,
            filter,
            combiners: self.combiners,
        };
        let awake = &self.s.sets.awake_set;
        let len = awake.sims.len();
        let trim_joints = !self.s.links.is_empty() && !self.solver.tracks.bullets;
        if use_candidates && !trim_joints {
            scratch.solid_time.resize(len, 1.);
            scratch.solid_time.fill(1.);
            let count = scratch.static_candidates.len();
            if count == 0 {
                return Ok(());
            }
            scratch.static_sparse_states.clear();
            scratch
                .static_sparse_states
                .extend(scratch.static_candidates.iter().map(|&i| awake.states[i]));
            scratch.static_impacts.resize(count, (1., Ok([None; 2])));
            let candidates = &scratch.static_candidates;
            if count >= STATIC_CHUNK && scheduler.worker_count() > 1 {
                for_each_dense_pair(
                    &mut scratch.static_sparse_states,
                    &mut scratch.static_impacts,
                    STATIC_CHUNK,
                    TaskKind::FinalizeBodies,
                    scheduler,
                    |base, states, results| {
                        for (k, (v, (time, result))) in states.iter_mut().zip(results).enumerate() {
                            let i = candidates[base + k];
                            *result = scene.sweep_static(&awake.sims[i], v, time, dt);
                        }
                    },
                )?;
            } else {
                for ((&i, v), (time, result)) in candidates
                    .iter()
                    .zip(&mut scratch.static_sparse_states)
                    .zip(&mut scratch.static_impacts)
                {
                    *result = scene.sweep_static(&awake.sims[i], v, time, dt);
                }
            }
            let prev_contacts = self.s.contacts.pairs.len();
            for (k, &i) in scratch.static_candidates.iter().enumerate() {
                let (time, result) = scratch.static_impacts[k];
                scratch.solid_time[i] = time;
                let pair = result?;
                if prev_contacts == 0
                    && let [Some(impact), None] = pair
                {
                    self.s
                        .contacts
                        .publish_impact(impact, None, &mut self.events);
                    continue;
                }
                for impact in pair.into_iter().flatten() {
                    self.s.contacts.impact(
                        &mut self.broad.contact_index,
                        self.s.slots.len(),
                        impact,
                        &mut self.events,
                    );
                }
            }
            for (&i, &state) in scratch
                .static_candidates
                .iter()
                .zip(&scratch.static_sparse_states)
            {
                self.s.sets.awake_set.states[i] = state;
            }
            self.finalize_ccd_contacts(prev_contacts);
            return Ok(());
        }
        // Both kernels overwrite every cutoff. Only initialize newly grown slots.
        scratch.solid_time.resize(len, 1.);
        scratch.states.resize(len, BodyState3d::default());
        scratch.static_impacts.resize(len, (1., Ok([None; 2])));
        if trim_joints {
            scratch.hits.resize(len, Ok(None));
            for_each_dense_pair(
                &mut scratch.states,
                &mut scratch.hits,
                STATIC_CHUNK,
                TaskKind::FinalizeBodies,
                scheduler,
                |base, states, hits| {
                    for (k, (v, slot)) in states.iter_mut().zip(hits).enumerate() {
                        let i = base + k;
                        *v = awake.states[i];
                        *slot = scene.search_static(&awake.sims[i], v, dt);
                    }
                },
            )?;
            for (time, hit) in scratch.solid_time.iter_mut().zip(&scratch.hits) {
                *time = (*hit)?.map_or(1., |h| h.time);
            }
            trim_joint_paths(
                &self.s,
                &self.solver,
                &mut scratch.states,
                &mut scratch.solid_time,
                &mut scratch.hits,
            )?;
            let hits = &scratch.hits;
            for_each_dense_pair(
                &mut scratch.states,
                &mut scratch.static_impacts,
                STATIC_CHUNK,
                TaskKind::FinalizeBodies,
                scheduler,
                |base, states, results| {
                    for (k, (v, result)) in states.iter_mut().zip(results).enumerate() {
                        let i = base + k;
                        result.1 = match hits[i] {
                            Ok(Some(hit)) => scene.resolve_static(&awake.sims[i], v, hit),
                            Ok(None) => Ok([None; 2]),
                            Err(e) => Err(e),
                        };
                    }
                },
            )?;
        } else {
            for_each_dense_pair(
                &mut scratch.states,
                &mut scratch.static_impacts,
                STATIC_CHUNK,
                TaskKind::FinalizeBodies,
                scheduler,
                |base, states, results| {
                    for (k, (v, (time, result))) in states.iter_mut().zip(results).enumerate() {
                        let i = base + k;
                        *v = awake.states[i];
                        *result = scene.sweep_static(&awake.sims[i], v, time, dt);
                    }
                },
            )?;
        }
        // Publish the first and optional sliding impact together in awake order.
        let prev_contacts = self.s.contacts.pairs.len();
        for (cutoff, (time, result)) in scratch.solid_time.iter_mut().zip(&scratch.static_impacts) {
            if !trim_joints {
                *cutoff = *time;
            }
            let pair = (*result)?;
            // A single hit per source against a static target gives distinct keys
            // even when every bullet shares a wall. An empty prefix proves novelty.
            if prev_contacts == 0
                && let [Some(impact), None] = pair
            {
                self.s
                    .contacts
                    .publish_impact(impact, None, &mut self.events);
                continue;
            }
            for impact in pair.into_iter().flatten() {
                self.s.contacts.impact(
                    &mut self.broad.contact_index,
                    self.s.slots.len(),
                    impact,
                    &mut self.events,
                );
            }
        }
        ::core::mem::swap(&mut self.s.sets.awake_set.states, &mut scratch.states);
        self.finalize_ccd_contacts(prev_contacts);
        Ok(())
    }
}

impl<P: WorldPos3> SweepScene<'_, P> {
    // A unique static leaf excludes competing times and seam welds. Reject
    // ambiguous paths before changing any state, including the cutoff.
    pub(super) fn direct_face(
        &self,
        b: &BodySim3d<P>,
        v: &mut BodyState3d,
        cutoff: &mut f32,
        slot: BodySlot,
    ) -> Res<Option<[Option<ImpactSeed>; 2]>> {
        if self.static_tree.leaf_count() != 1
            || !self.s.ids.planes.is_empty()
            || !self.s.chunks.entries.is_empty()
            || v.flags != 0
            || v.ang_vel != Vec3::ZERO
            || v.delta_rot != Quat::IDENTITY
            || b.inv_mass <= 0.
            || !b.inv_mass.is_finite()
        {
            return Ok(None);
        }
        #[cfg(feature = "articulation")]
        if !self.s.trees.is_empty() {
            return Ok(None);
        }
        let Some(id) = b.head else { return Ok(None) };
        let a = self.s.shape(id)?;
        let da = a.data();
        if a.next.is_some()
            || da.is_sensor
            || da.tangent_speed != 0.
            || !sphere_at_pivot(&da.shape, da.local_transform.p - b.center)
        {
            return Ok(None);
        }
        if slot.locked_axes().0 != 0 || !self.solver.path(slot.local_index as usize).is_empty() {
            return Ok(None);
        }
        let (origin, start) = sweep_frame(b, da);
        let d = v.delta_pos;
        let bounds = da.shape.compute_aabb(start);
        let swept = bounds.union(Aabb3::new(bounds.min + d, bounds.max + d));
        let mut index = None;
        self.static_tree.query_aabb_with(
            Aabb3::from_f64_offset(swept, origin),
            da.filter,
            self.s.config.simd_mode,
            |i| index = Some(i),
        );
        let Some(i) = index else { return Ok(None) };
        let wall = self.s.by_index(i);
        let dc = wall.data();
        let ws = self.s.slot(wall.owner)?;
        if ws.body_type() != BodyType::Static
            || dc.is_sensor
            || dc.tangent_speed != 0.
            || !da.filter.matches(dc.filter)
            || self.s.ignored.contains(b.id, wall.owner)
            || self
                .suppressed
                .binary_search(&sorted(b.id, wall.owner))
                .is_ok()
        {
            return Ok(None);
        }
        let other = relative_instance(self.s.sim(ws), dc, origin);
        let Some(Some(face)) = sphere_box_face(&da.shape, start, d, &dc.shape, other, 1.) else {
            return Ok(None);
        };
        let n = -face.normal;
        let speed = n.dot(v.lin_vel);
        if speed <= 0. || !speed.is_finite() || n * speed != v.lin_vel {
            return Ok(None);
        }
        let t = face.fraction;
        let budget = penetration_budget(&da.shape, &dc.shape, self.s.config.linear_slop);
        let fixed = (Vec3::ZERO, Quat::IDENTITY);
        let allow = fraction_plus_slop(
            (t, (d * t, Quat::IDENTITY), fixed),
            ::core::iter::once((1., (d, Quat::IDENTITY), fixed)),
            face.normal,
            Vec3::ZERO,
            Vec3::ZERO,
            None,
            budget,
        );
        if allow >= 1. {
            return Ok(None);
        }
        let advance = min_f32(1., t + min_f32(allow - t, 32. * f32::EPSILON / d.length()));
        let (first, second) = if id < wall.id { (a, wall) } else { (wall, a) };
        if !self.filter.should_collide(
            first.id,
            first.owner,
            first.data().user_data,
            second.id,
            second.owner,
            second.data().user_data,
        ) {
            return Ok(Some([None; 2]));
        }
        let material =
            hooks::resolve_pair_material_slots(first, second, &self.s.materials, self.combiners)?;
        let e = if speed > self.s.config.restitution_threshold {
            material.restitution
        } else {
            0.
        };
        // The unit coordinate normal and collinear lever give exactly zero
        // torque. Keep the division and subsequent multiply in solver order.
        let impulse = (1. + e) * speed / b.inv_mass;
        let velocity = v.lin_vel - (n * b.inv_mass) * impulse;
        if !impulse.is_finite() || !velocity.is_finite() {
            return Ok(None);
        }
        v.delta_pos = d * advance;
        v.lin_vel = velocity;
        *cutoff = advance;
        let hit = (da.enable_hit_events || dc.enable_hit_events)
            && solver::meets_hit_event_threshold(self.s.config, speed);
        Ok(Some([
            Some(ImpactSeed {
                source: b.id,
                shapes: [first.id, second.id],
                bodies: [first.owner, second.owner],
                hit: hit.then_some((speed, impulse)),
            }),
            None,
        ]))
    }
}

#[derive(Clone, Copy)]
pub(in crate::world) struct CompoundRotBasis {
    abs_basis: [DVec3; 3],
    rotated: bool,
    q: Quat,
}

impl CompoundRotBasis {
    #[inline]
    pub(in crate::world) fn new<P: WorldPos3>(q: Quat) -> Option<Self> {
        if P::DOUBLE {
            return None;
        }
        let n2 = q.x * q.x + q.y * q.y + q.z * q.z + q.w * q.w;
        if !n2.is_finite() || (n2 - 1.0).abs() > 0.005 {
            return None;
        }
        let rot_axis = |v: DVec3| {
            let axis = DVec3::new(q.x as f64, q.y as f64, q.z as f64);
            let t = axis.cross(v) * 2.;
            v + t * (q.w as f64) + axis.cross(t)
        };
        Some(Self {
            abs_basis: [
                rot_axis(DVec3::X).abs(),
                rot_axis(DVec3::Y).abs(),
                rot_axis(DVec3::Z).abs(),
            ],
            rotated: q.x != 0. || q.y != 0. || q.z != 0.,
            q,
        })
    }

    #[inline]
    pub(in crate::world) fn child_bounds<P: WorldPos3>(
        self,
        next: &BodySim3d<P>,
        d: &ShapeDesc3d,
        spec: f32,
    ) -> Aabb3 {
        if d.local_transform.q == Quat::IDENTITY
            && let Shape3d::Box(cube) = &d.shape
            && cube.validate().is_ok()
        {
            let p_f32 = if d.local_transform.p == Vec3::ZERO {
                Vec3::ZERO
            } else {
                self.q.rotate(d.local_transform.p)
            };
            if p_f32.is_finite() {
                let h = DVec3::new(
                    cube.half_extents.x as f64,
                    cube.half_extents.y as f64,
                    cube.half_extents.z as f64,
                );
                let mut e =
                    self.abs_basis[0] * h.x + self.abs_basis[1] * h.y + self.abs_basis[2] * h.z;
                if self.rotated {
                    e += DVec3::splat(12. * f32::EPSILON as f64 * max_f64(e.x, max_f64(e.y, e.z)));
                }
                let p = DVec3::new(p_f32.x as f64, p_f32.y as f64, p_f32.z as f64);
                let lo = p - e;
                let hi = p + e;
                let a = Aabb3::new(
                    Vec3::new(
                        narrow_down_f32(lo.x),
                        narrow_down_f32(lo.y),
                        narrow_down_f32(lo.z),
                    ),
                    Vec3::new(
                        narrow_up_f32(hi.x),
                        narrow_up_f32(hi.y),
                        narrow_up_f32(hi.z),
                    ),
                );
                let pad = Vec3::splat(spec * 0.5);
                let b = next
                    .position
                    .conservative_world_aabb(Aabb3::new(a.min - pad, a.max + pad));
                debug_assert_eq!(b, proxy_bounds(next, d, spec));
                return b;
            }
        }
        proxy_bounds(next, d, spec)
    }
}

pub(super) struct SweepContact {
    pub(super) capped: bool,
    pub(super) initial_overlap: bool,
    pub(super) fraction: f32,
    pub(super) normal: Vec3,
    pub(super) witness_query: Vec3,
    pub(super) witness_target: Vec3,
    pub(super) separation: f32,
    pub(super) subshape: u32,
}

// Axial casts with full transverse support have a centered face witness.
// Leave partial overlap, grazing and initial contact to the general cast.
pub(super) fn sphere_box_face(
    a: &Shape3d,
    ta: Transform3,
    d: Vec3,
    b: &Shape3d,
    tb: Transform3,
    limit: f32,
) -> Option<Option<SweepContact>> {
    face_cast(a, ta, d, b, tb, limit, false)
}

pub(super) fn face_cast(
    a: &Shape3d,
    ta: Transform3,
    d: Vec3,
    b: &Shape3d,
    tb: Transform3,
    limit: f32,
    allow_box: bool,
) -> Option<Option<SweepContact>> {
    let (footprint, support) = match a.baked() {
        Shape3d::Sphere(s) if s.center == Vec3::ZERO => (Vec3::ZERO, Vec3::splat(s.radius)),
        Shape3d::Box(cube) if allow_box && ta.q == Quat::IDENTITY => {
            (cube.half_extents, cube.half_extents)
        }
        _ => return None,
    };
    let Shape3d::Box(wall) = b.baked() else {
        return None;
    };
    if tb.q != Quat::IDENTITY {
        return None;
    }
    let h = wall.half_extents;
    let reach = (ta.p - tb.p).abs() + footprint;
    let axis = if d.x != 0. && d.y == 0. && d.z == 0. && reach.y < h.y && reach.z < h.z {
        Vec3::X
    } else if d.y != 0. && d.x == 0. && d.z == 0. && reach.x < h.x && reach.z < h.z {
        Vec3::Y
    } else if d.z != 0. && d.x == 0. && d.y == 0. && reach.x < h.x && reach.y < h.y {
        Vec3::Z
    } else {
        return None;
    };
    let speed = d.dot(axis);
    let half = h.dot(axis);
    let radius = support.dot(axis);
    let sign = if speed > 0. { -1. } else { 1. };
    let n = axis * sign;
    let gap = sign as f64 * (ta.p.dot(axis) as f64 - tb.p.dot(axis) as f64)
        - (half as f64 + radius as f64);
    if gap <= 8. * f32::EPSILON as f64 || !gap.is_finite() || !speed.is_finite() {
        return None;
    }
    let time = gap / speed.abs() as f64;
    if time > limit as f64 {
        return Some(None);
    }
    let fraction = narrow_down_f32(time);
    let witness = ta.p + d * fraction - n * radius;
    Some(Some(SweepContact {
        capped: false,
        initial_overlap: false,
        fraction,
        normal: n,
        witness_query: witness,
        witness_target: witness + n * (n.dot(tb.p - witness) + half),
        separation: 0.,
        subshape: 0,
    }))
}
