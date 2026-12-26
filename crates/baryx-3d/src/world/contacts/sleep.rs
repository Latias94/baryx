use super::*;

pub(super) fn extent<P: WorldPos3>(b: &BodySim3d<P>, d: &ShapeDesc3d) -> f32 {
    if d.is_sensor || matches!(d.shape.baked(), Shape3d::HalfSpace(_)) || d.shape.is_empty() {
        return 0.;
    }
    let a = d.shape.compute_aabb(d.local_transform);
    (a.max - b.center)
        .abs()
        .max((a.min - b.center).abs())
        .length()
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
    let turn = 2. * Vec3::new(v.delta_rot.x, v.delta_rot.y, v.delta_rot.z).length();
    let drift = v.delta_pos.length() + turn * extent;
    v.delta_pos = Vec3::ZERO;
    v.delta_rot = Quat::IDENTITY;
    if c.enable_sleeping
        && slot.body_type() == BodyType::Dynamic
        && slot.flags() & body_flags::ENABLE_SLEEP != 0
        && drift <= 2. * dt * c.sleep_linear_threshold
        && v.lin_vel.length() + v.ang_vel.length() * extent <= c.sleep_linear_threshold
        && v.ang_vel.length_squared() <= c.sleep_angular_threshold * c.sleep_angular_threshold
    {
        sim.sleep += dt;
    } else {
        sim.sleep = 0.0;
    }
    (sim, v, movement, quarantined)
}

const FIN_SERIAL: u8 = 1 << 0;
const FIN_TIGHT_ONLY: u8 = 1 << 1;
const FIN_ESCAPED: u8 = 1 << 2;
const FIN_QUARANTINED: u8 = 1 << 3;

fn shape_width(shape: &Shape3d) -> f32 {
    match shape.baked() {
        Shape3d::Box(b) => {
            2. * min_f32(
                b.half_extents.x,
                min_f32(b.half_extents.y, b.half_extents.z),
            )
        }
        Shape3d::Sphere(s) => 2. * s.radius,
        Shape3d::Capsule(c) => 2. * c.radius,
        Shape3d::HalfSpace(_)
        | Shape3d::TriMesh(_)
        | Shape3d::HeightField(_)
        | Shape3d::Voxels(_) => f32::INFINITY,
        Shape3d::TaperedCapsule(c) => 2. * min_f32(c.radius_a, c.radius_b),
        Shape3d::Cylinder(c) => 2. * min_f32(c.radius, c.half_height),
        Shape3d::TaperedCylinder(c) => {
            2. * min_f32(max_f32(c.top_radius, c.bottom_radius), c.half_height)
        }
        _ => geom::MIN_SHAPE_THICKNESS_3D,
    }
}

// Mirrors `ccd::search::sphere_box_face` for the read-only parallel static pre-screen.
fn sphere_box_face_clear(
    a: &Shape3d,
    ta: Transform3,
    d: Vec3,
    b: &Shape3d,
    tb: Transform3,
) -> Option<Option<(f32, Vec3)>> {
    let (Shape3d::Sphere(s), Shape3d::Box(b)) = (a.baked(), b.baked()) else {
        return None;
    };
    if s.center != Vec3::ZERO || tb.q != Quat::IDENTITY {
        return None;
    }
    let h = b.half_extents;
    let p = ta.p - tb.p;
    let (axis, speed, half) =
        if d.x != 0. && d.y == 0. && d.z == 0. && p.y.abs() < h.y && p.z.abs() < h.z {
            (Vec3::X, d.x, h.x)
        } else if d.y != 0. && d.x == 0. && d.z == 0. && p.x.abs() < h.x && p.z.abs() < h.z {
            (Vec3::Y, d.y, h.y)
        } else if d.z != 0. && d.x == 0. && d.y == 0. && p.x.abs() < h.x && p.y.abs() < h.y {
            (Vec3::Z, d.z, h.z)
        } else {
            return None;
        };
    let sign = if speed > 0. { -1. } else { 1. };
    let n = axis * sign;
    let gap = sign as f64 * (ta.p.dot(axis) as f64 - tb.p.dot(axis) as f64)
        - (half as f64 + s.radius as f64);
    if gap <= 8. * f32::EPSILON as f64 || !gap.is_finite() || !speed.is_finite() {
        return None;
    }
    let time = gap / speed.abs() as f64;
    if time > 1.0 {
        return Some(None);
    }
    Some(Some((narrow_down_f32(time), n)))
}

struct StaticCcdView<'a, P> {
    slots: &'a PagedCowVec<BodySlot, 256>,
    shapes: &'a PagedCowVec<ShapeSlot3d, 256>,
    static_sims: &'a [BodySim3d<P>],
    planes: &'a [ShapeId],
    chunks: &'a Chunks,
    ignored: &'a baryx_core::IgnoredPairs,
    inactive: &'a Bvh4Tree3d,
    suppressed: &'a [(BodyId, BodyId)],
    config: SolverConfig,
    filter: &'a dyn PureParallelContactFilter,
}

impl<P: WorldPos3> StaticCcdView<'_, P> {
    // Pure read-only static CCD pre-screen for a single-shape non-bullet dynamic body
    // with empty substep `path` when `!staged && hooks.is_none() && passage.is_empty()`.
    // Returns `true` iff `self.sweep` is mathematically guaranteed to find no static hit.
    // Any actual hit or ambiguous case returns `false` so canonical serial `self.sweep` runs.
    fn is_clear(&self, b: &BodySim3d<P>, v: &BodyState3d, sh_a: &ShapeSlot3d) -> bool {
        if v.flags != 0 {
            return false;
        }
        let d = sh_a.data();
        if d.shape.is_concave() || d.shape.is_empty() {
            return true;
        }
        if self.planes.is_empty()
            && self.inactive.leaf_count() == 0
            && self.chunks.entries.is_empty()
        {
            return true;
        }
        let origin = query::instance(b, d);
        let ta = Transform3 {
            p: Vec3::ZERO,
            q: b.rotation * d.local_transform.q,
        };
        let base = d.shape.compute_aabb(ta);
        let arm = b.rotation.rotate(d.local_transform.p - b.center);
        let centered_sphere = arm == Vec3::ZERO
            && matches!(d.shape.baked(), Shape3d::Sphere(sp) if sp.center == Vec3::ZERO);
        let (swept_bounds, angular) = if centered_sphere || v.delta_rot == Quat::IDENTITY {
            let end = Aabb3::new(base.min + v.delta_pos, base.max + v.delta_pos);
            (base.union(end), Vec3::ZERO)
        } else {
            let r = (base.min + arm).abs().max((base.max + arm).abs()).length();
            let sin2 = Vec3::new(v.delta_rot.x, v.delta_rot.y, v.delta_rot.z).length_squared();
            let offset = v.delta_rot.rotate(arm) - arm;
            let local = d.shape.compute_aabb(Transform3 {
                p: offset,
                q: v.delta_rot * ta.q,
            });
            let end = Aabb3::new(local.min + v.delta_pos, local.max + v.delta_pos);
            let span = base.union(end);
            let pad = Vec3::splat(r * (sin2 + 8. * f32::EPSILON));
            let ang = crate::joint::angular_error(Quat::IDENTITY, v.delta_rot);
            (Aabb3::new(span.min - pad, span.max + pad), ang)
        };
        let area = Aabb3::from_f64_offset(swept_bounds, origin);
        if !area.min.is_finite() || !area.max.is_finite() {
            return false;
        }
        let mode = self.config.simd_mode;
        let width_a = shape_width(&d.shape);
        let mut needs_serial = false;
        let test = |i: u32, needs_serial: &mut bool| {
            if *needs_serial {
                return;
            }
            let Some(sh) = self.shapes.get(i as usize) else {
                *needs_serial = true;
                return;
            };
            if sh.owner == b.id {
                return;
            }
            let Some(&target_slot) = self.slots.get(sh.owner.index as usize) else {
                return;
            };
            if !target_slot.is_alive() {
                return;
            }
            let dc = sh.data();
            if target_slot.body_type() == BodyType::Dynamic
                || dc.is_sensor
                || dc.shape.is_empty()
                || !d.filter.matches(dc.filter)
                || self.ignored.contains(b.id, sh.owner)
                || (!self.suppressed.is_empty()
                    && self
                        .suppressed
                        .binary_search(&sorted(b.id, sh.owner))
                        .is_ok())
            {
                return;
            }
            if target_slot.set_index != SET_STATIC {
                *needs_serial = true;
                return;
            }
            let (x, y) = if sh_a.id < sh.id {
                (sh_a, sh)
            } else {
                (sh, sh_a)
            };
            if !self.filter.should_collide(
                x.id,
                x.owner,
                x.data().user_data,
                y.id,
                y.owner,
                y.data().user_data,
            ) {
                return;
            }
            let Some(target_sim) = self.static_sims.get(target_slot.local_index as usize) else {
                *needs_serial = true;
                return;
            };
            let tb = query::relative_instance(target_sim, dc, origin);
            let width_b = shape_width(&dc.shape);
            let budget = min_f32(self.config.linear_slop, 0.25 * min_f32(width_a, width_b));
            if angular == Vec3::ZERO
                && let Some(face) = sphere_box_face_clear(&d.shape, ta, v.delta_pos, &dc.shape, tb)
            {
                if let Some((fraction, normal)) = face {
                    let rem = v.delta_pos - v.delta_pos * fraction;
                    let depth_end = -normal.dot(rem);
                    if !depth_end.is_finite() || depth_end > budget * 0.99 {
                        *needs_serial = true;
                    }
                }
                return;
            }
            geom::visit_pivot_hits_3d(
                &d.shape,
                ta,
                v.delta_pos,
                angular,
                arm,
                &dc.shape,
                tb,
                Vec3::ZERO,
                Vec3::ZERO,
                1.0,
                mode,
                |hit| {
                    if *needs_serial {
                        return;
                    }
                    match hit.status {
                        ShapeCastStatus::Hit => {
                            if angular != Vec3::ZERO {
                                *needs_serial = true;
                            } else {
                                let rem = v.delta_pos - v.delta_pos * hit.fraction;
                                let depth_end = -hit.contact_normal.dot(rem);
                                if !depth_end.is_finite() || depth_end > budget * 0.99 {
                                    *needs_serial = true;
                                }
                            }
                        }
                        ShapeCastStatus::IterationCap => {
                            *needs_serial = true;
                        }
                        ShapeCastStatus::InitialOverlap if hit.separation >= -budget => {
                            if angular != Vec3::ZERO {
                                *needs_serial = true;
                            } else {
                                let overlap_budget =
                                    max_f32(budget, 0.25 * min_f32(width_a, width_b));
                                let depth_end = -hit.contact_normal.dot(v.delta_pos);
                                if !depth_end.is_finite() || depth_end > overlap_budget * 0.99 {
                                    *needs_serial = true;
                                }
                            }
                        }
                        _ => {}
                    }
                },
            );
        };
        for plane in self.planes {
            test(plane.index, &mut needs_serial);
            if needs_serial {
                return false;
            }
        }
        self.inactive
            .query_aabb_with(area, d.filter, mode, |i| test(i, &mut needs_serial));
        if !needs_serial && !self.chunks.entries.is_empty() {
            self.chunks
                .visit(area, d.filter, mode, |i| test(i, &mut needs_serial));
        }
        !needs_serial
    }
}

impl<P: WorldPos3> World3dCore<P> {
    // Prescribed endpoints synchronize integration budgets but never join
    // independent stacks for sleeping. Reuse the graph's node storage.
    pub(in crate::world) fn sleep_components(&mut self) -> Res {
        let g = &mut self.broad.sleep_graph;
        for i in self.broad.sleep_nodes.drain(..) {
            g.remove_body(i);
        }
        for b in &self.s.sets.awake_set.sims {
            if self.s.slot(b.id)?.body_type() == BodyType::Dynamic {
                let root = g.try_add_body(b.id.index, true)?;
                g.set_state(root, true, f32::MAX, 0, 0);
                self.broad.sleep_nodes.push(b.id.index);
            }
        }
        for p in self.s.contacts.live_pairs().filter(|p| p.sensor.is_none()) {
            g.link_bodies(p.bodies[0].index, p.bodies[1].index);
        }
        for j in &self.s.links {
            g.link_bodies(j.desc.body_a.index, j.desc.body_b.index);
        }
        for (a, b) in self.s.custom.edges(&self.s) {
            g.link_bodies(a, b);
        }
        Ok(())
    }
    pub(in crate::world) fn finalize(
        &mut self,
        dt: f32,
        filter: &dyn PureParallelContactFilter,
        scheduler: &dyn TaskScheduler,
        hooks: Option<&dyn PhysicsHooks3d>,
    ) -> Res {
        if ::core::mem::take(&mut self.broad.deferred_stage_moves) {
            let sims = &self.s.sets.awake_set.sims;
            if scheduler.worker_count() > 1 && sims.len() >= 256 {
                self.staging.resize(sims.len(), BodyMoveRecord3d::empty());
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
            } else {
                self.staging.clear();
                self.staging
                    .extend(sims.iter().map(BodyMoveRecord3d::initial));
            }
        }
        let c = self.s.config;
        self.broad.sleep.clear();
        let staged = self.stage_sweeps(filter, scheduler, hooks)?;
        let has_phase_joints = !self.solver.has_no_phase_joints(&self.s)
            && self.s.links.iter().any(|l| {
                matches!(
                    l.desc.kind,
                    JointKind3d::Gear(_) | JointKind3d::RackAndPinion(_)
                )
            });
        let can_parallel_ccd = !staged && hooks.is_none() && self.s.passage.surfaces.is_empty();
        let in_place = self.s.sensors.ids.is_empty()
            && !has_phase_joints
            && hooks.is_none()
            && self.s.passage.surfaces.is_empty();
        let len = self.s.sets.awake_set.sims.len();
        if in_place {
            self.broad
                .finalize_proxy
                .resize(len, FinalizeProxy::default());
            let any_serial = ::core::sync::atomic::AtomicBool::new(false);
            let any_proxy_work = ::core::sync::atomic::AtomicBool::new(false);
            let any_quarantined = ::core::sync::atomic::AtomicBool::new(false);
            {
                let awake = &mut self.s.sets.awake_set;
                let slots = &self.s.slots;
                let shapes = &self.s.shapes;
                let proxies = &self.proxies_by_shape;
                let awake_tree = &self.awake;
                let solver = &self.solver;
                let ccd_view = StaticCcdView {
                    slots,
                    shapes,
                    static_sims: &self.s.cold.static_set.sims,
                    planes: &self.s.ids.planes,
                    chunks: &self.s.chunks,
                    ignored: &self.s.ignored,
                    inactive: self.inactive.committed(),
                    suppressed: &self.broad.suppressed,
                    config: c,
                    filter,
                };
                for_each_dense_indexed(
                    &mut awake.sims,
                    &mut awake.states,
                    &mut self.broad.finalize_proxy,
                    TaskKind::FinalizeBodies,
                    scheduler,
                    |base, sims, states, out| {
                        let mut local_serial = false;
                        let mut local_proxy_work = false;
                        let mut local_quarantined = false;
                        for (k, ((sim, v), dst)) in
                            sims.iter_mut().zip(states).zip(out.iter_mut()).enumerate()
                        {
                            let Some(slot) = slots.get(sim.id.index as usize).copied() else {
                                dst.flags = FIN_SERIAL;
                                local_serial = true;
                                continue;
                            };
                            let Some(sh) = sim.head.and_then(|id| shapes.get(id.index as usize))
                            else {
                                dst.flags = FIN_SERIAL;
                                local_serial = true;
                                continue;
                            };
                            let Some(proxy) = proxies[sh.id.index as usize] else {
                                dst.flags = FIN_SERIAL;
                                local_serial = true;
                                continue;
                            };
                            if sh.next.is_some() {
                                dst.flags = FIN_SERIAL;
                                local_serial = true;
                                continue;
                            }
                            let d = sh.data();
                            if !staged
                                && slot.body_type() == BodyType::Dynamic
                                && !d.is_sensor
                                && !solver.path(slot.local_index as usize).is_empty()
                            {
                                dst.flags = FIN_SERIAL;
                                local_serial = true;
                                continue;
                            }
                            let mut ext = None;
                            if !staged
                                && slot.body_type() == BodyType::Dynamic
                                && (v.delta_pos != Vec3::ZERO || v.delta_rot != Quat::IDENTITY)
                                && !d.is_sensor
                            {
                                if slot.flags() & body_flags::IS_BULLET != 0 {
                                    dst.flags = FIN_SERIAL;
                                    local_serial = true;
                                    continue;
                                }
                                let dist_sq = v.delta_pos.length_squared();
                                let centered_sphere = matches!(
                                    d.shape.baked(),
                                    Shape3d::Sphere(s) if s.center == Vec3::ZERO && d.local_transform.p == sim.center
                                );
                                let mut needs_sweep = false;
                                let tip_travel =
                                    if v.delta_rot != Quat::IDENTITY && !centered_sphere {
                                        let sin_half =
                                            Vec3::new(v.delta_rot.x, v.delta_rot.y, v.delta_rot.z)
                                                .length();
                                        let angle_bound = max_f32(
                                            ::core::f32::consts::PI * sin_half,
                                            v.ang_vel.length() * dt,
                                        );
                                        if angle_bound >= 0.25 {
                                            needs_sweep = true;
                                            0.0
                                        } else {
                                            let e = extent(sim, d);
                                            ext = Some(e);
                                            angle_bound * e
                                        }
                                    } else {
                                        0.0
                                    };
                                if !needs_sweep {
                                    let travel = if tip_travel > 0.0 {
                                        sqrt_f32(dist_sq) + tip_travel
                                    } else {
                                        0.0
                                    };
                                    let threshold = ccd::sweep_threshold(&d.shape, c);
                                    needs_sweep =
                                        dist_sq >= threshold * threshold || travel >= threshold;
                                }
                                if needs_sweep
                                    && !(can_parallel_ccd && ccd_view.is_clear(sim, v, sh))
                                {
                                    dst.flags = FIN_SERIAL;
                                    local_serial = true;
                                    continue;
                                }
                            }
                            let body_ext = ext.unwrap_or_else(|| extent(sim, d));
                            let (mut next, state, movement, quarantined) =
                                finish_body(*sim, *v, slot, c, dt, body_ext);
                            let bounds = proxy_bounds(&next, d, c.speculative_distance);
                            if !(bounds.min.is_finite()
                                && bounds.max.is_finite()
                                && bounds.intersects(bounds)
                                && movement.is_finite()
                                && valid_pos(next.com()))
                            {
                                dst.flags = FIN_SERIAL;
                                local_serial = true;
                                continue;
                            }
                            if next.sleep > 0. && solver.prevents_sleep(base + k, state.lin_vel) {
                                next.sleep = 0.;
                            }
                            *sim = next;
                            *v = state;
                            let mut flags = 0u8;
                            if let Some(p) = awake_tree.proxy(proxy) {
                                if p.tight_aabb != bounds {
                                    if awake_tree.proxy_contains(proxy, bounds) {
                                        flags |= FIN_TIGHT_ONLY;
                                    } else {
                                        flags |= FIN_ESCAPED;
                                    }
                                    local_proxy_work = true;
                                }
                            } else {
                                flags |= FIN_ESCAPED;
                                local_proxy_work = true;
                            }
                            if quarantined {
                                flags |= FIN_QUARANTINED;
                                local_quarantined = true;
                            }
                            if flags == 0 {
                                dst.flags = 0;
                            } else {
                                *dst = FinalizeProxy {
                                    proxy,
                                    bounds,
                                    movement,
                                    flags,
                                };
                            }
                        }
                        if local_serial {
                            any_serial.store(true, ::core::sync::atomic::Ordering::Relaxed);
                        }
                        if local_proxy_work {
                            any_proxy_work.store(true, ::core::sync::atomic::Ordering::Relaxed);
                        }
                        if local_quarantined {
                            any_quarantined.store(true, ::core::sync::atomic::Ordering::Relaxed);
                        }
                    },
                )?;
            }
            let has_serial = any_serial.load(::core::sync::atomic::Ordering::Relaxed);
            if has_serial {
                for i in 0..len {
                    if self.broad.finalize_proxy[i].flags & FIN_SERIAL == 0 {
                        continue;
                    }
                    let b = self.s.sets.awake_set.sims[i];
                    let mut v = self.s.sets.awake_set.states[i];
                    let slot = self.s.slot(b.id)?;
                    if !staged && slot.body_type() == BodyType::Dynamic {
                        self.sweep(&b, &mut v, filter, hooks)?;
                    }
                    let (mut sim, mut state, mut movement, mut quarantined) =
                        finish_body(b, v, slot, c, dt, {
                            let mut e = 0.;
                            let mut cursor = b.head;
                            while let Some(id) = cursor {
                                let sh = self.s.shape(id)?;
                                cursor = sh.next;
                                e = max_f32(e, extent(&b, sh.data()));
                            }
                            e
                        });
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
                    if sim.sleep > 0. && self.solver.prevents_sleep(i, state.lin_vel) {
                        sim.sleep = 0.;
                    }
                    self.s.sets.awake_set.sims[i] = sim;
                    self.s.sets.awake_set.states[i] = state;
                    self.broad.finalize_proxy[i].movement = movement;
                    if quarantined {
                        self.broad.finalize_proxy[i].flags |= FIN_QUARANTINED;
                    }
                }
            }
            if c.enable_sleeping {
                self.sleep_components()?;
            }
            let has_proxy_work = any_proxy_work.load(::core::sync::atomic::Ordering::Relaxed);
            let has_quarantined = any_quarantined.load(::core::sync::atomic::Ordering::Relaxed);
            if has_proxy_work || has_serial || has_quarantined {
                let mut dirty = self.dirty;
                self.dirty = true;
                for i in 0..len {
                    let f = self.broad.finalize_proxy[i];
                    if f.flags == 0 {
                        continue;
                    }
                    if f.flags & FIN_SERIAL != 0 {
                        let sim = self.s.sets.awake_set.sims[i];
                        let mut next = sim.head;
                        while let Some(id) = next {
                            let sh = self.s.shape(id)?;
                            next = sh.next;
                            if sh.data().shape.is_empty() {
                                continue;
                            }
                            dirty |= self.awake.try_update_proxy(
                                self.proxies_by_shape[sh.id.index as usize].ok_or(BAD)?,
                                proxy_bounds(&sim, sh.data(), c.speculative_distance),
                                f.movement,
                            )?;
                        }
                    } else if f.flags & FIN_TIGHT_ONLY != 0 {
                        if !self
                            .awake
                            .try_update_proxy_tight_contained(f.proxy, f.bounds)
                        {
                            dirty |= self.awake.try_update_proxy(f.proxy, f.bounds, f.movement)?;
                        }
                    } else if f.flags & FIN_ESCAPED != 0 {
                        dirty |= self.awake.try_update_proxy(f.proxy, f.bounds, f.movement)?;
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
            if c.enable_sleeping {
                for i in 0..len {
                    let sim = self.s.sets.awake_set.sims[i];
                    if let Some(root) = self.broad.sleep_graph.island_of(sim.id.index) {
                        let (_, time, steps, iters) =
                            self.broad.sleep_graph.state(root).ok_or(BAD)?;
                        self.broad.sleep_graph.set_state(
                            root,
                            true,
                            min_f32(time, sim.sleep),
                            steps,
                            iters,
                        );
                        if sim.sleep > 0.0 && sim.sleep >= c.sleep_time_threshold {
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
            let ccd_view = StaticCcdView {
                slots,
                shapes,
                static_sims: &self.s.cold.static_set.sims,
                planes: &self.s.ids.planes,
                chunks: &self.s.chunks,
                ignored: &self.s.ignored,
                inactive: self.inactive.committed(),
                suppressed: &self.broad.suppressed,
                config: c,
                filter,
            };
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
                        if !staged
                            && slot.body_type() == BodyType::Dynamic
                            && !d.is_sensor
                            && !self.solver.path(slot.local_index as usize).is_empty()
                        {
                            // The endpoints alone cannot bound a sampled arc, even
                            // when a full turn returns to the original orientation.
                            continue;
                        }
                        if !staged
                            && slot.body_type() == BodyType::Dynamic
                            && (v.delta_pos != Vec3::ZERO || v.delta_rot != Quat::IDENTITY)
                            && !d.is_sensor
                        {
                            if slot.flags() & body_flags::IS_BULLET != 0 {
                                continue;
                            }
                            let dist_sq = v.delta_pos.length_squared();
                            let centered_sphere = matches!(
                                d.shape.baked(),
                                Shape3d::Sphere(s) if s.center == Vec3::ZERO && d.local_transform.p == sim.center
                            );
                            let mut needs_sweep = false;
                            let tip_travel = if v.delta_rot != Quat::IDENTITY && !centered_sphere {
                                let sin_half =
                                    Vec3::new(v.delta_rot.x, v.delta_rot.y, v.delta_rot.z).length();
                                let angle_bound = max_f32(
                                    ::core::f32::consts::PI * sin_half,
                                    v.ang_vel.length() * dt,
                                );
                                if angle_bound >= 0.25 {
                                    needs_sweep = true;
                                    0.0
                                } else {
                                    angle_bound * extent(sim, d)
                                }
                            } else {
                                0.0
                            };
                            if !needs_sweep {
                                let travel = if tip_travel > 0.0 {
                                    sqrt_f32(dist_sq) + tip_travel
                                } else {
                                    0.0
                                };
                                let threshold = ccd::sweep_threshold(&d.shape, c);
                                needs_sweep =
                                    dist_sq >= threshold * threshold || travel >= threshold;
                            }
                            if needs_sweep && !(can_parallel_ccd && ccd_view.is_clear(sim, v, sh)) {
                                continue;
                            }
                        }
                        let (next, state, movement, quarantined) =
                            finish_body(*sim, *v, slot, c, dt, extent(sim, d));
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
            for i in 0..self.finalized.len() {
                if self.finalized[i].is_some() {
                    continue;
                }
                let b = self.s.sets.awake_set.sims[i];
                let mut v = self.s.sets.awake_set.states[i];
                let slot = self.s.slot(b.id)?;
                if !staged && slot.body_type() == BodyType::Dynamic {
                    self.sweep(&b, &mut v, filter, hooks)?;
                }
                let (mut sim, mut state, mut movement, mut quarantined) =
                    finish_body(b, v, slot, c, dt, {
                        let mut e = 0.;
                        let mut cursor = b.head;
                        while let Some(id) = cursor {
                            let sh = self.s.shape(id)?;
                            cursor = sh.next;
                            e = max_f32(e, extent(&b, sh.data()));
                        }
                        e
                    });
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
                self.finalized[i] = Some(Finalized {
                    sim,
                    state,
                    single: None,
                    movement,
                    quarantined,
                });
            }
            self.sensor_sweeps(filter, staged)?;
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
            if c.enable_sleeping {
                self.sleep_components()?;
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
                    dirty |= self.awake.try_update_proxy(proxy, bounds, movement)?;
                } else {
                    let mut next = sim.head;
                    while let Some(id) = next {
                        let sh = self.s.shape(id)?;
                        next = sh.next;
                        if sh.data().shape.is_empty() {
                            continue;
                        }
                        dirty |= self.awake.try_update_proxy(
                            self.proxies_by_shape[sh.id.index as usize].ok_or(BAD)?,
                            proxy_bounds(&sim, sh.data(), c.speculative_distance),
                            movement,
                        )?;
                    }
                }
                if sim.sleep > 0. && self.solver.prevents_sleep(i, state.lin_vel) {
                    sim.sleep = 0.;
                }
                self.s.sets.awake_set.sims[i] = sim;
                self.s.sets.awake_set.states[i] = state;
                if quarantined {
                    self.events.quarantined.push(QuarantineEvent {
                        body_id: sim.id,
                        reason: PhysicsError::NonFinite,
                    });
                }
                if c.enable_sleeping
                    && let Some(root) = self.broad.sleep_graph.island_of(sim.id.index)
                {
                    let (_, time, steps, iters) = self.broad.sleep_graph.state(root).ok_or(BAD)?;
                    self.broad.sleep_graph.set_state(
                        root,
                        true,
                        min_f32(time, sim.sleep),
                        steps,
                        iters,
                    );
                    if sim.sleep > 0.0 && sim.sleep >= c.sleep_time_threshold {
                        self.broad.sleep.push(root);
                    }
                }
            }
            self.dirty = dirty;
        }
        if c.enable_sleeping {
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
                        let sim = self.s.sim_mut(slot);
                        sim.sleep = 0.;
                        if let Some(id) = self.broad.sleep_graph.island_of(sim.id.index)
                            && let Some((_, _, x, y)) = self.broad.sleep_graph.state(id)
                        {
                            self.broad.sleep_graph.set_state(id, true, 0., x, y);
                        }
                    }
                }
            }
        }
        for body in self.s.custom.sleep_preventing_bodies().chain(
            self.events
                .broken_joints
                .iter()
                .flat_map(|e| [e.body_a, e.body_b]),
        ) {
            if let Some(id) = self.broad.sleep_graph.island_of(body.index)
                && let Some((_, _, x, y)) = self.broad.sleep_graph.state(id)
            {
                self.broad.sleep_graph.set_state(id, true, 0., x, y);
            }
        }
        self.broad.sleep.sort_unstable();
        self.broad.sleep.dedup();

        let islands = &self.broad.sleep_graph;
        self.broad.sleep.retain(|&root| {
            islands
                .state(root)
                .is_some_and(|(_, t, _, _)| t > 0.0 && t >= c.sleep_time_threshold)
        });
        if !self.broad.sleep.is_empty() {
            // Only newly parked islands generate a transition. A soft pose
            // correction can also stage a body that was already asleep.
            for record in &mut self.staging {
                if let Some(root) = self.broad.sleep_graph.island_of(record.body_id.index)
                    && self.broad.sleep.binary_search(&root).is_ok()
                {
                    record.went_to_sleep = true;
                }
            }
            self.freeze_ready()?;
        }
        if self.broad.contact_index.used_by_edits {
            self.broad
                .contact_index
                .update(&self.s.contacts.pairs, self.s.slots.len());
        }
        Ok(())
    }
    // A body can accumulate at most dt of quiet time. Reserve writes for
    // every possible migration and swap-remove tail before integrating.
    // Bodies woken during detection already have private pages.
    pub(in crate::world) fn preflight_sleep(&mut self, dt: f32) -> Res {
        let cfg = self.s.config;
        if self.limits.is_none() || !cfg.enable_sleeping {
            return Ok(());
        }
        let count = self.s.sets.awake_set.sims.len();
        let mut eligible = 0;
        for i in 0..count {
            let b = &self.s.sets.awake_set.sims[i];
            if b.sleep + dt < cfg.sleep_time_threshold {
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
        let graph = &self.broad.sleep_graph;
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
        jobs.sort_unstable_by_key(|s| ::core::cmp::Reverse(s.bodies[0].id));
        while let Some(slab) = self.pools.freezing.pop() {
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
        dst.bodies.push(*self.s.sim(self.s.slot(id)?));
        self.install_slab(slab)
    }
    fn install_slab(&mut self, slab: Arc<SleepingIslandSlab3d<P>>) -> Res {
        self.index_slab(&slab, true);
        members_for_slab(&slab, &mut self.broad.members);
        for b in &slab.bodies {
            let s = self.s.slot(b.id)?;
            self.forget(b.id.index, None);
            self.proxies(s, false)?;
            self.take(s)?;
        }
        self.s.sets.prepare_sleeping_write(&mut self.pools.roots);
        let set = self.s.sets.alloc_sleeping_set(slab);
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
            // Mix fast-falling spheres (parallel static CCD pre-screen + actual hits)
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
