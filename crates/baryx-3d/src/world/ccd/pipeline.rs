use super::*;

#[derive(Clone, Copy)]
pub(super) struct Bend {
    time: f32,
    pose: Pose,
    until: f32,
}

// Both sides of a sensor cast follow their own solver grid up to impact,
// then translate to the published endpoint (possibly stopped a second time).
#[derive(Clone, Copy)]
struct SensorPath<'a> {
    grid: &'a [Pose],
    bend: Bend,
    end: Pose,
}
impl SensorPath<'_> {
    fn points(self) -> impl Iterator<Item = Pose> {
        self.grid
            .iter()
            .copied()
            .enumerate()
            .take_while(move |(i, _)| (i + 1) as f32 / (self.grid.len() as f32) < self.bend.time)
            .map(|(_, pose)| pose)
            .chain([self.bend.pose, self.end])
    }
    fn next(self, i: usize, t: f32) -> f32 {
        if t < self.bend.time {
            min_f32(self.bend.time, i as f32 / self.grid.len().max(1) as f32)
        } else if t < self.bend.until {
            self.bend.until
        } else {
            1.
        }
    }
    fn sample(self, i: usize, t: f32) -> Pose {
        let Bend { time, pose, until } = self.bend;
        if t >= until {
            return self.end;
        }
        if t >= time {
            return (
                pose.0 + (self.end.0 - pose.0) * ((t - time) / (until - time)),
                pose.1,
            );
        }
        if self.grid.is_empty() {
            return sample_stopped(self.grid, i, t, time, pose.0, pose.1);
        }
        sample_path(self.grid, i, t, pose.0, pose.1)
    }
}

// Return 1 when no segment contains a confirmed crossing before the endpoint.
fn sensor_fraction(
    (shape, initial, arm, path): (&Shape3d, Transform3, Vec3, SensorPath<'_>),
    (target, tb, other_arm, target_path): (&Shape3d, Transform3, Vec3, SensorPath<'_>),
    mode: SimdMode,
) -> f32 {
    let zero = (Vec3::ZERO, Quat::IDENTITY);
    let mut prev = zero;
    let mut other_prev = zero;
    let mut time = 1.;
    let mut t = 0.;
    let (mut vi, mut si) = (1, 1);
    while t < time {
        let vt = path.next(vi, t);
        let st = target_path.next(si, t);
        let next = min_f32(vt, st);
        let (p, q) = path.sample(vi, next);
        let target_next = target_path.sample(si, next);
        let dt = next - t;
        let r = prev.1.rotate(arm);
        let start = Transform3 {
            p: initial.p + prev.0 + (r - arm),
            q: prev.1 * initial.q,
        };
        let rot = other_prev.1;
        let rt = rot.rotate(other_arm);
        let other = Transform3 {
            p: tb.p + other_prev.0 + (rt - other_arm),
            q: rot * tb.q,
        };
        geom::visit_pivot_hits_3d(
            shape,
            start,
            p - prev.0 - (target_next.0 - other_prev.0),
            turn(prev.1, q),
            r,
            target,
            other,
            turn(rot, target_next.1),
            rt,
            min_f32(1., (time - t) / dt),
            mode,
            |hit| {
                if hit.status == ShapeCastStatus::Hit {
                    time = min_f32(time, t + dt * hit.fraction);
                }
            },
        );
        prev = (p, q);
        other_prev = target_next;
        vi += usize::from(vt == next);
        si += usize::from(st == next);
        t = next;
    }
    time
}

impl<P: WorldPos3> World3dCore<P> {
    // Sweeps can discover both complete passes and new endpoint overlaps.
    pub(in crate::world) fn sensor_sweeps(
        &mut self,
        filter: &dyn PureParallelContactFilter,
        staged: bool,
    ) -> Res {
        let limit = self.limits.map_or(baryx_core::MAX_DENSE_SLOTS, |v| v.2);
        // Resolve provisional casts only after the solid stops are known.
        let mut publish = |table: &mut sensors::SensorTable, time, e, overlap| -> Res {
            if overlap {
                if let Err(at) = table
                    .prev
                    .binary_search_by_key(&sensors::key(&e), sensors::key)
                {
                    if table.prev.len() >= limit {
                        return Err(PhysicsError::CapacityExceeded);
                    }
                    table.prev.insert(at, e);
                    self.events.sensors.push(e);
                }
            } else {
                if table.passes.len() >= limit {
                    return Err(PhysicsError::CapacityExceeded);
                }
                table.passes.push((time, e));
            }
            Ok(())
        };
        let mode = self.s.config.simd_mode;
        let path_for = |i: usize| -> Res<_> {
            let b = &self.s.sets.awake_set.sims[i];
            let v = self.s.sets.awake_set.states[i];
            let stop = self.broad.ccd.solid_time[i];
            let grid = self.solver.path(i);
            let end = if stop < 1. && !staged {
                let final_sim = &self.finalized[i].as_ref().ok_or(BAD)?.sim;
                (
                    final_sim.com_delta(b),
                    final_sim.rotation * b.rotation.conjugate(),
                )
            } else if stop < 1. {
                (v.delta_pos, v.delta_rot)
            } else {
                grid.last().copied().unwrap_or((v.delta_pos, v.delta_rot))
            };
            let bend = self.broad.ccd.bends[i].unwrap_or(Bend {
                time: stop,
                pose: end,
                until: stop,
            });
            Ok(SensorPath { grid, bend, end })
        };
        let body_path = |slot: BodySlot| -> Res<_> {
            if slot.set_index == SET_AWAKE {
                path_for(slot.local_index as usize)
            } else {
                let zero = (Vec3::ZERO, Quat::IDENTITY);
                Ok(SensorPath {
                    grid: &[],
                    bend: Bend {
                        time: 1.,
                        pose: zero,
                        until: 1.,
                    },
                    end: zero,
                })
            }
        };
        for &(time, e, leg) in &self.broad.hook_cache.swept_sensors {
            if self
                .s
                .sensors
                .prev
                .binary_search_by_key(&sensors::key(&e), sensors::key)
                .is_ok()
            {
                continue;
            }
            let endpoint = |id| -> Res<_> {
                let slot = self.s.slot(id)?;
                if slot.set_index == SET_AWAKE {
                    let index = slot.local_index as usize;
                    Ok((
                        &self.finalized[index].as_ref().ok_or(BAD)?.sim,
                        match leg {
                            SensorLeg::Slide(source) if source == id => {
                                self.broad.ccd.bends[index].map_or(0., |bend| bend.until)
                            }
                            _ => self.broad.ccd.solid_time[index],
                        },
                    ))
                } else {
                    Ok((self.s.sim(slot), 1.))
                }
            };
            #[cfg(feature = "articulation")]
            if e.sensor_shape.generation & 1 == 0 || e.visitor_shape.generation & 1 == 0 {
                let (link, body, rigid) = if e.sensor_shape.generation & 1 == 0 {
                    (e.sensor_shape, e.visitor_body, e.visitor_shape)
                } else {
                    (e.visitor_shape, e.sensor_body, e.sensor_shape)
                };
                let (sim, cutoff) = endpoint(body)?;
                if time < cutoff {
                    let desc = self.s.shape(rigid)?.data();
                    let origin = instance(sim, desc);
                    let (target, pose) = self.s.trees.collider_at(link, origin)?;
                    let overlap = hooks::sensor_overlap(
                        &desc.shape,
                        relative_instance(sim, desc, origin),
                        &target.shape,
                        pose,
                        self.s.config.simd_mode,
                    );
                    publish(&mut self.s.sensors, time, e, overlap)?;
                }
                continue;
            }
            let (a, ta) = endpoint(e.sensor_body)?;
            let (b, tb) = endpoint(e.visitor_body)?;
            if matches!(leg, SensorLeg::Initial | SensorLeg::Slide(_)) && time >= min_f32(ta, tb) {
                continue;
            }
            let da = self.s.shape(e.sensor_shape)?.data();
            let db = self.s.shape(e.visitor_shape)?.data();
            let origin = contact_origin(a, da, b, db);
            let x = LocalFrameCollider3d::new(a, da, origin);
            let y = LocalFrameCollider3d::new(b, db, origin);
            let overlap = hooks::sensor_overlap(
                x.shape(da),
                x.pose,
                y.shape(db),
                y.pose,
                self.s.config.simd_mode,
            );
            // A wake probe predicts motion before solving. Recast on both committed
            // paths, keeping the convex sleeper first even for a concave platform.
            let time = if let SensorLeg::Wake(platform) = leg
                && !overlap
            {
                let fixture = |id, d: &ShapeDesc3d| -> Res<_> {
                    let slot = self.s.slot(id)?;
                    let body = self.s.sim(slot);
                    let arm = body.rotation.rotate(d.local_transform.p - body.center);
                    Ok((relative_instance(body, d, origin), arm, body_path(slot)?))
                };
                let (pose, arm, path) = fixture(e.sensor_body, da)?;
                let left = (&da.shape, pose, arm, path);
                let (pose, arm, path) = fixture(e.visitor_body, db)?;
                let right = (&db.shape, pose, arm, path);
                let verified = if platform == e.sensor_body {
                    sensor_fraction(right, left, mode)
                } else {
                    sensor_fraction(left, right, mode)
                };
                if verified >= 1. {
                    continue;
                }
                verified
            } else {
                time
            };
            publish(&mut self.s.sensors, time, e, overlap)?;
        }
        if self.s.sensors.ids.is_empty() {
            return Ok(());
        }
        let moving = &mut self.broad.ccd.moving_sensors;
        moving.clear();
        let roots = &mut self.broad.ccd.sensor_roots;
        roots.clear();
        // A visitor can cross a sensor that starts and ends outside its own
        // swept box. Index the complete sensor paths, including target rotations.
        for (i, b) in self.s.sets.awake_set.sims.iter().enumerate() {
            let first = moving.len();
            let mut next = b.head;
            while let Some(id) = next {
                let sh = self.s.shape(id)?;
                next = sh.next;
                let d = sh.data();
                if !d.is_sensor || d.shape.is_empty() {
                    continue;
                }
                let path = path_for(i)?;
                let (origin, start) = sweep_frame(b, d);
                let arm = b.rotation.rotate(d.local_transform.p - b.center);
                let swept = swept_points(b, d, start, arm, path.points());
                let bounds = Aabb3::from_f64_offset(swept.bounds, origin);
                if bounds.min.is_finite() && bounds.max.is_finite() {
                    moving.push(Bvh4Leaf3d {
                        bounds,
                        leaf_id: id.index,
                        tie_key: id.raw(),
                        filter: d.filter,
                    });
                }
            }
            // Swept members are contiguous by owner. Index the owner first so
            // sibling sensors never traverse one another's paths.
            if let Some((&head, rest)) = moving[first..].split_first() {
                let mut root = Bvh4Leaf3d {
                    leaf_id: first as u32,
                    ..head
                };
                for leaf in rest {
                    root.bounds = root.bounds.union(leaf.bounds);
                    root.filter.memberships |= leaf.filter.memberships;
                    root.filter.filters |= leaf.filter.filters;
                }
                roots.push(root);
            }
        }
        let tree = &mut self.broad.ccd.sensor_tree;
        if roots.len() > LINEAR_TARGETS {
            tree.try_rebuild_sah_with_scratch(roots, &mut self.broad.ccd.sensor_build)?;
        }
        let candidates = &mut self.broad.ccd.sensor_candidates;
        for (i, b) in self.s.sets.awake_set.sims.iter().enumerate() {
            let slot = self.s.slot(b.id)?;

            let v = if staged {
                self.broad.ccd.states[i]
            } else {
                self.s.state(slot)
            };
            let path = path_for(i)?;
            if v.flags != 0 {
                continue;
            }
            let mut cursor = b.head;
            while let Some(id) = cursor {
                let a = self.s.shapes.get(id.index as usize).ok_or(BAD)?;
                cursor = a.next;
                let da = a.data();
                if da.shape.is_concave() || da.shape.is_empty() {
                    continue;
                }
                let arm = b.rotation.rotate(da.local_transform.p - b.center);
                let (origin, initial) = sweep_frame(b, da);
                let swept = swept_points(b, da, initial, arm, path.points());
                let scan_static = da.is_sensor
                    || slot.flags() & body_flags::IS_BULLET != 0
                    || swept.travel >= path_threshold(&da.shape, self.s.config);
                if !scan_static && moving.is_empty() {
                    continue;
                }
                let area = Aabb3::from_f64_offset(swept.bounds, origin);
                candidates.clear();
                if scan_static {
                    let mut add = |i| {
                        let sh = self.s.by_index(i);
                        if sh.owner != b.id
                            && (sh.data().is_sensor || da.is_sensor)
                            && da.filter.matches(sh.data().filter)
                            && (matches!(sh.data().shape.baked(), Shape3d::HalfSpace(_))
                                || area.intersects(self.s.bounds(sh)))
                        {
                            candidates.push(sh.id);
                        }
                    };
                    for tree in [&self.layers.sleeping, &self.layers.static_tree] {
                        tree.committed().query_shapes(
                            &self.s.shapes,
                            area,
                            da.filter,
                            mode,
                            &mut add,
                        );
                    }
                    if da.is_sensor {
                        self.s.chunks.visit(area, da.filter, mode, &mut add);
                    }
                    for plane in &self.s.ids.planes {
                        add(plane.index);
                    }
                    // Awake convex solids run their own visitor sweep. Only a
                    // concave solid needs the sensor as its moving visitor.
                    if da.is_sensor {
                        self.layers.awake.committed().query_aabb_with(
                            area,
                            da.filter,
                            mode,
                            |root| {
                                if self.s.by_index(root).owner == b.id {
                                    return;
                                }
                                for child in SpatialLeaf::members(&self.s.shapes, root) {
                                    let d = self.s.by_index(child).data();
                                    if !d.is_sensor && d.shape.is_concave() {
                                        add(child);
                                    }
                                }
                            },
                        );
                    }
                }
                let mut visit = |first: u32| {
                    let leaves = &moving[first as usize..];
                    let owner = self.s.by_index(leaves[0].leaf_id).owner;
                    if owner == b.id {
                        return;
                    }
                    for leaf in leaves {
                        let sh = self.s.by_index(leaf.leaf_id);
                        if sh.owner != owner {
                            break;
                        }
                        if leaf.filter.matches(da.filter)
                            && leaf.bounds.intersects(area)
                            && (!da.is_sensor
                                || sh.data().shape.is_concave()
                                || id.index < sh.id.index)
                        {
                            candidates.push(sh.id);
                        }
                    }
                };
                if roots.len() > LINEAR_TARGETS {
                    tree.query_aabb_with(area, da.filter, mode, visit);
                } else {
                    for leaf in roots.iter() {
                        if leaf.filter.matches(da.filter) && leaf.bounds.intersects(area) {
                            visit(leaf.leaf_id);
                        }
                    }
                }
                candidates.sort_unstable();
                debug_assert!(candidates.windows(2).all(|pair| pair[0] != pair[1]));
                for &other in candidates.iter() {
                    let sh = self.s.shape(other)?;
                    let ds = sh.data();
                    let ss = self.s.slot(sh.owner)?;
                    let (sensor, visitor) =
                        if da.is_sensor && (!ds.is_sensor || id.index < other.index) {
                            (a, sh)
                        } else {
                            (sh, a)
                        };
                    if sh.owner == b.id
                        || ss.set_index == SET_DISABLED
                        || !da.filter.matches(ds.filter)
                        || self.s.ignored.contains(b.id, sh.owner)
                        || self
                            .broad
                            .suppressed
                            .binary_search(&sorted(b.id, sh.owner))
                            .is_ok()
                        || self
                            .s
                            .sensors
                            .prev
                            .binary_search_by_key(&(sensor.id, visitor.id), sensors::key)
                            .is_ok()
                    {
                        continue;
                    }
                    let (x, y) = if id < other { (a, sh) } else { (sh, a) };
                    if !filter.should_collide(
                        x.id,
                        x.owner,
                        x.data().user_data,
                        y.id,
                        y.owner,
                        y.data().user_data,
                    ) {
                        continue;
                    }
                    let target = self.s.sim(ss);
                    let frame = LocalFrameCollider3d::new(target, ds, origin);
                    let tb = frame.pose;
                    let final_target = if ss.set_index == SET_AWAKE {
                        &self.finalized[ss.local_index as usize]
                            .as_ref()
                            .ok_or(BAD)?
                            .sim
                    } else {
                        target
                    };
                    let final_source = &self.finalized[i].as_ref().ok_or(BAD)?.sim;
                    let last = LocalFrameCollider3d::new(final_target, ds, origin);
                    if geom::overlap_shape_3d(
                        &da.shape,
                        relative_instance(final_source, da, origin),
                        last.shape(ds),
                        last.pose,
                        mode,
                    ) {
                        continue;
                    }
                    let other_arm = target.rotation.rotate(ds.local_transform.p - target.center);
                    let target_path = body_path(ss)?;
                    let time = sensor_fraction(
                        (&da.shape, initial, arm, path),
                        (frame.shape(ds), tb, other_arm, target_path),
                        mode,
                    );
                    let e = SensorEvent {
                        sensor_shape: sensor.id,
                        visitor_shape: visitor.id,
                        sensor_body: sensor.owner,
                        visitor_body: visitor.owner,
                        entered: true,
                    };
                    if time < 1. {
                        if self.s.sensors.passes.len() >= limit {
                            return Err(PhysicsError::CapacityExceeded);
                        }
                        self.s.sensors.passes.push((time, e));
                    }
                }
            }
        }
        Ok(())
    }
    // A previously empty cast can acquire a hit when a moving target stops.
    // Reverse-query the original swept bounds with the newly occupied pose.
    fn reschedule_bullets(
        &mut self,
        index: usize,
        #[cfg(feature = "articulation")] stopped_tree: Option<usize>,
        frontier: f32,
        filter: &dyn PureParallelContactFilter,
        hooks: Option<&dyn PhysicsHooks3d>,
    ) -> Res {
        let c = &mut self.broad.ccd;
        let bullet_bounds = c.moving.bullet_bounds;
        #[cfg(feature = "articulation")]
        let has_tree = stopped_tree.is_some();
        #[cfg(not(feature = "articulation"))]
        let has_tree = false;
        if bullet_bounds.is_none() && !has_tree {
            return Ok(());
        }
        let mut target = self.s.sets.awake_set.sims[index];
        let mut integrated = false;
        let bullets = c.moving.bullet_filter;
        c.recasts.clear();
        let mut collect = |bounds: Aabb3, shape_filter| {
            if let Some(bb) = bullet_bounds
                && !bounds.intersects(bb)
            {
                return;
            }
            c.moving.visit(
                (self.layers.awake.committed(), &self.s.shapes),
                bounds,
                shape_filter,
                self.s.config.simd_mode,
                true,
                |i, _| {
                    if let Ok(slot) = self.s.slot(self.s.by_index(i).owner)
                        && slot.flags() & body_flags::IS_BULLET != 0
                        && !c.clamped[slot.local_index as usize]
                    {
                        c.recasts.push(slot.local_index as usize);
                    }
                },
            );
        };
        let mut cursor = target.head;
        while let Some(id) = cursor {
            let shape = self.s.shape(id)?;
            cursor = shape.next;
            let d = shape.data();
            if !d.is_sensor && !d.shape.is_empty() && bullets.matches(d.filter) {
                if !integrated {
                    (target.position, target.rotation) = target.integrated_pose(c.states[index]);
                    integrated = true;
                }
                collect(
                    proxy_bounds(&target, d, self.s.config.speculative_distance),
                    d.filter,
                );
            }
        }
        #[cfg(feature = "articulation")]
        if let Some(tree) = stopped_tree {
            self.s
                .trees
                .visit_stopped_shapes(tree, self.s.config.speculative_distance, collect)?;
        }
        c.recasts.sort_unstable();
        c.recasts.dedup();
        // Invalidate replaced entries by generation, including equal-time ties.
        // Scanning the entire heap on every impact would cost quadratic work.
        for k in 0..self.broad.ccd.recasts.len() {
            let i = self.broad.ccd.recasts[k];
            if !self.broad.ccd.allow_recast(i) {
                self.broad
                    .ccd
                    .stop_recasts(i, frontier, self.solver.path(i));
                continue;
            }
            let b = self.s.sets.awake_set.sims[i];
            let v = self.broad.ccd.states[i];
            if v.flags != 0 {
                continue;
            }
            let next = self.search_ordered(&b, &v, filter, hooks, None)?;
            self.broad.ccd.hits[i] = Ok(next);
            if let Some(h) = next {
                self.broad.ccd.enqueue(h, i, false);
            }
        }
        Ok(())
    }

    pub(in crate::world) fn stage_ordered_joint_sweeps(
        &mut self,
        filter: &dyn PureParallelContactFilter,
        hooks: Option<&dyn PhysicsHooks3d>,
        dt: f32,
    ) -> Res {
        let prev_contacts = self.s.contacts.pairs.len();
        let awake = &self.s.sets.awake_set;
        let len = awake.sims.len();
        self.broad.ccd.states.resize(len, BodyState3d::default());
        self.broad.ccd.hits.resize(len, Ok(None));
        if hooks.is_some() {
            self.broad.ccd.order_sources(&awake.sims);
        }
        for rank in 0..len {
            let i = if hooks.is_some() {
                self.broad.ccd.ordered_sources[rank]
            } else {
                rank
            };
            let b = self.s.sets.awake_set.sims[i];
            let v = self.s.sets.awake_set.states[i];
            self.broad.ccd.states[i] = v;
            let hit = if v.flags == 0
                && Self::body_needs_sweep(
                    &b,
                    &v,
                    self.s.slot(b.id)?,
                    &self.s.shapes,
                    &self.solver,
                    dt,
                ) {
                self.search_ordered(&b, &v, filter, hooks, None)?
            } else {
                None
            };
            self.broad.ccd.solid_time[i] = hit.map_or(1., |h| h.time);
            self.broad.ccd.hits[i] = Ok(hit);
        }
        trim_joint_paths(
            &self.s,
            &self.solver,
            &mut self.broad.ccd.states,
            &mut self.broad.ccd.solid_time,
            &mut self.broad.ccd.hits,
        )?;
        for rank in 0..len {
            let i = if hooks.is_some() {
                self.broad.ccd.ordered_sources[rank]
            } else {
                rank
            };
            let Some(hit) = self.broad.ccd.hits[i]? else {
                continue;
            };
            let b = self.s.sets.awake_set.sims[i];
            let mut v = self.broad.ccd.states[i];
            self.commit_hit(hit, &b, &mut v)?;
            if hit.carry != Vec3::ZERO && hit.time < 1. {
                if let Some(stop) = self.search_ordered(&b, &v, filter, hooks, Some(&hit))? {
                    self.commit_hit(stop, &b, &mut v)?;
                } else {
                    v.delta_pos += hit.carry;
                }
            }
            self.broad.ccd.states[i] = v;
        }
        ::core::mem::swap(
            &mut self.s.sets.awake_set.states,
            &mut self.broad.ccd.states,
        );
        self.finalize_ccd_contacts(prev_contacts);
        Ok(())
    }

    pub(in crate::world) fn stage_sweeps(
        &mut self,
        filter: &dyn PureParallelContactFilter,
        scheduler: &dyn TaskScheduler,
        hooks: Option<&dyn PhysicsHooks3d>,
        dt: f32,
    ) -> Res<bool> {
        self.broad.ccd.moving.clear();
        let n = self.s.sets.awake_set.sims.len();
        let scratch = &mut self.broad.ccd;
        #[cfg(feature = "articulation")]
        {
            scratch.tree_versions.clear();
            scratch.tree_versions.resize(self.s.trees.len(), 0);
        }
        if !self.solver.tracks.kinematic && !self.solver.tracks.bullets {
            return Ok(false);
        }
        let ordered = hooks.is_some() || !self.s.passage.surfaces.is_empty();
        // Kinematic containment tracks carried dynamics against awake neighbors,
        // so it needs the moving index whenever moving kinematics are present.
        let containment =
            self.s.config.enable_kinematic_containment && self.solver.tracks.kinematic;
        // Without bullets, only the prescribed-motion pipeline reaches here.
        let indexed = !self.solver.tracks.bullets
            // needs_index also builds the bullet filter for reverse queries.
            || scratch.moving.needs_index(&self.s, self.layers.sleeping.committed())?
            || containment;
        if !indexed && !ordered && self.s.sensors.ids.is_empty() {
            // Each source owns its response and at most one tangent blocker.
            // Neither can invalidate another source or exhaust the pop budget.
            self.stage_static_sweeps(filter, scheduler, dt, false)?;
            return Ok(true);
        }
        scratch.prepare_general(n);
        scratch.pushes.clear();
        scratch.pushes.resize(n, None);
        if indexed {
            self.broad.ccd.moving.prepare(
                &self.s,
                &self.solver,
                (!self.dirty && !ordered).then(|| self.layers.awake.committed()),
                scheduler,
            )?;
        }
        // Bullets and ordered effects retain their complete search. Otherwise
        // only a nearby prescribed leaf or an independent static sweep can hit.
        let local = !self.solver.tracks.bullets && !ordered && self.s.sensors.ids.is_empty();
        #[cfg(feature = "articulation")]
        let local = local && self.s.trees.is_empty();
        if local {
            self.broad.ccd.moving.mark_near_kinematic(
                &self.s,
                &self.solver,
                self.layers.awake.committed(),
                scheduler,
            )?;
        }
        let len = self.s.sets.awake_set.sims.len();
        self.broad.ccd.states.resize(len, BodyState3d::default());
        self.broad.ccd.hits.resize(len, Ok(None));
        if ordered {
            self.broad.ccd.order_sources(&self.s.sets.awake_set.sims);
            for rank in 0..len {
                let i = self.broad.ccd.ordered_sources[rank];
                let b = self.s.sets.awake_set.sims[i];
                let v = self.s.sets.awake_set.states[i];
                self.broad.ccd.states[i] = v;
                self.broad.ccd.hits[i] =
                    if v.flags == 0 && self.s.slot(b.id)?.body_type() == BodyType::Dynamic {
                        self.search_ordered(&b, &v, filter, hooks, None)
                    } else {
                        Ok(None)
                    };
                self.broad.ccd.hits[i]?;
            }
        } else {
            let b = &mut self.broad;
            let scene = SweepScene {
                s: &self.s,
                solver: &self.solver,
                sleeping: self.layers.sleeping.committed(),
                static_tree: self.layers.static_tree.committed(),
                awake: self.layers.awake.committed(),
                moving: &b.ccd.moving,
                #[cfg(feature = "articulation")]
                tree_versions: &b.ccd.tree_versions,
                versions: &[],
                cutoffs: &[],
                finals: &[],
                suppressed: &b.suppressed,
                filter,
                combiners: self.combiners,
            };
            let awake = &self.s.sets.awake_set;
            // Bullets can occupy a short contiguous tail of the awake set.
            // Only split the independent searches. Publication stays ordered.
            const SEARCH_CHUNK: usize = 8;
            for_each_dense_pair(
                &mut b.ccd.states,
                &mut b.ccd.hits,
                SEARCH_CHUNK,
                TaskKind::ContinuousCcd,
                scheduler,
                |start, states, hits| {
                    for (i, (v, hit)) in states.iter_mut().zip(hits).enumerate() {
                        let b = &awake.sims[start + i];
                        *v = awake.states[start + i];
                        *hit = (|| {
                            let slot = scene.s.slot(b.id)?;
                            let resting_non_bullet = slot.flags() & body_flags::IS_BULLET == 0
                                && scene.moving.moving_kinematic_bounds.is_none();
                            if ((local && !scene.moving.near_kinematic[start + i])
                                || resting_non_bullet)
                                && (scene.solver.tracks.static_limit.is_none()
                                    || !Self::body_needs_sweep(
                                        b,
                                        v,
                                        slot,
                                        &scene.s.shapes,
                                        scene.solver,
                                        dt,
                                    ))
                            {
                                return Ok(None);
                            }
                            if v.flags == 0 && slot.body_type() == BodyType::Dynamic {
                                return scene.search(b, v, slot, None, None);
                            }
                            Ok(None)
                        })();
                    }
                },
            )?;
        }
        // Search the same immutable trajectories on every worker. Publish in TOI
        // order so a second bullet cannot move an already stopped target forward.
        let scratch = &mut self.broad.ccd;
        for result in &scratch.hits {
            (*result)?;
        }
        let mut order = ::core::mem::take(&mut scratch.order).into_vec();
        order.clear();
        scratch.recast_count.clear();
        scratch.recast_count.resize(len, 0);
        scratch.carried.reset_ccd_marks(len);
        scratch.clamped.clear();
        scratch.clamped.resize(len, false);
        for (i, result) in scratch.hits.iter().enumerate() {
            if let Ok(Some(hit)) = *result {
                order.push(hit.order(i, false, 0));
            }
        }
        let prev_contacts = self.s.contacts.pairs.len();
        scratch.order = BinaryHeap::from(order);
        let mut frontier = 0.0;
        let max_pops = len.saturating_mul(4).max(64);
        for _ in 0..max_pops {
            let Some(Reverse(entry)) = self.broad.ccd.order.pop() else {
                break;
            };
            let i = entry.source;
            if entry.generation != self.broad.ccd.recast_count[i]
                || (self.broad.ccd.clamped[i] && !entry.secondary)
            {
                continue;
            }
            let Some(hit) = self.broad.ccd.hits[i]? else {
                continue;
            };
            if hit.key != entry.key || hit.time.to_bits() != entry.time {
                continue;
            }
            let b = self.s.sets.awake_set.sims[i];
            let mut v = self.broad.ccd.states[i];
            let stale = if let Ok(shape) = self.s.shape(hit.key.1) {
                let target = self.s.slot(shape.owner)?;
                target.set_index == SET_AWAKE
                    && self.broad.ccd.versions[target.local_index as usize] != hit.target_version
            } else {
                false
            };
            #[cfg(feature = "articulation")]
            let tree = hit
                .link
                .map(|link| self.s.trees.index(link.0))
                .transpose()?;
            #[cfg(feature = "articulation")]
            let stale = stale
                || tree.is_some_and(|j| self.broad.ccd.tree_versions[j] != hit.target_version);
            if stale {
                if !self.broad.ccd.allow_recast(i) {
                    self.broad
                        .ccd
                        .stop_recasts(i, frontier, self.solver.path(i));
                    if indexed && self.s.config.enable_dynamic_ccd && self.solver.tracks.bullets {
                        self.reschedule_bullets(
                            i,
                            #[cfg(feature = "articulation")]
                            None,
                            frontier,
                            filter,
                            hooks,
                        )?;
                    }
                    continue;
                }
                // Only the retained source interval is eligible for a fresh cast.
                let push = self.broad.ccd.pushes[i];
                let next = self.search_ordered(&b, &v, filter, hooks, push.as_ref())?;
                self.broad.ccd.hits[i] = Ok(next);
                if let Some(h) = next {
                    self.broad.ccd.enqueue(h, i, entry.secondary);
                } else if let Some(h) = push {
                    self.broad.ccd.states[i].delta_pos = h.motion.0 + h.carry;
                }
                continue;
            }
            // Recast any remaining motion from the contact pose so sliding or
            // being carried cannot move a bullet through a second obstacle.
            frontier = max_f32(frontier, hit.time);
            let mut hit = hit;
            let blocker = if !entry.secondary && hit.carry != Vec3::ZERO && hit.time < 1. {
                if self.broad.ccd.recast_count[i] >= MAX_CCD_RECASTS_PER_BODY {
                    hit.carry = Vec3::ZERO;
                    None
                } else {
                    self.broad.ccd.recast_count[i] += 1;
                    self.search_ordered(&b, &v, filter, hooks, Some(&hit))?
                }
            } else {
                None
            };
            if !entry.secondary && hit.carry != Vec3::ZERO {
                self.broad.ccd.carried.mark_ccd_carried(i);
            }
            self.commit_hit(hit, &b, &mut v)?;
            self.broad.ccd.versions[i] += 1;
            self.broad.ccd.solid_time[i] = min_f32(self.broad.ccd.solid_time[i], hit.time);
            if let Some(stop) = blocker {
                self.broad.ccd.pushes[i] = Some(hit);
                self.broad.ccd.hits[i] = Ok(Some(stop));
                self.broad.ccd.enqueue(stop, i, true);
            } else if !entry.secondary {
                v.delta_pos += hit.carry;
            }
            self.broad.ccd.states[i] = v;
            self.broad.ccd.clamped[i] = true;
            // Conservatively re-sweep a dynamic target's retained motion too,
            // so two-body skin carry can never push the target through a wall.
            if !entry.secondary && hit.target_carry != Vec3::ZERO && hit.time < 1. {
                let target_owner = self.s.shape(hit.key.1)?.owner;
                let tslot = self.s.slot(target_owner)?;
                if tslot.body_type() == BodyType::Dynamic
                    && tslot.set_index == SET_AWAKE
                    && self.broad.ccd.allow_recast(tslot.local_index as usize)
                {
                    let j = tslot.local_index as usize;
                    let tb = self.s.sets.awake_set.sims[j];
                    let tv = self.broad.ccd.states[j];
                    let target_push = SweepHit {
                        report_solved: hit.report_solved,
                        key: (hit.key.1, hit.key.0, 0),
                        target_version: 0,
                        #[cfg(feature = "articulation")]
                        link: None,
                        time: hit.time,
                        capped: false,
                        motion: hit.target_motion,
                        carry: hit.target_carry,
                        target_motion: hit.motion,
                        target_carry: Vec3::ZERO,
                        lever: hit.target_lever,
                        target_lever: hit.lever,
                        normal: -hit.normal,
                        bounce: hit.bounce,
                        friction: hit.friction,
                        tangent_speed: -hit.tangent_speed,
                        surface_velocity: -hit.surface_velocity,
                        scale: hit.scale.reversed(),
                    };
                    if let Some(stop) =
                        self.search_ordered(&tb, &tv, filter, hooks, Some(&target_push))?
                    {
                        self.broad.ccd.pushes[j] = Some(target_push);
                        self.broad.ccd.hits[j] = Ok(Some(stop));
                        self.broad.ccd.enqueue(stop, j, true);
                    } else {
                        self.broad.ccd.states[j].delta_pos += hit.target_carry;
                    }
                }
            }
            if indexed && self.s.config.enable_dynamic_ccd && self.solver.tracks.bullets {
                // Only the first committed impulse truncates a tree's trajectory.
                #[cfg(feature = "articulation")]
                let stopped_tree = tree.filter(|&j| {
                    self.broad.ccd.tree_versions[j] == 0
                        && self.s.trees.sweep_stop(j).is_some_and(|stop| stop < 1.)
                });
                #[cfg(feature = "articulation")]
                if let Some(j) = stopped_tree {
                    self.broad.ccd.tree_versions[j] += 1;
                }
                self.reschedule_bullets(
                    i,
                    #[cfg(feature = "articulation")]
                    stopped_tree,
                    frontier,
                    filter,
                    hooks,
                )?;
                if let Ok(shape) = self.s.shape(hit.key.1)
                    && let slot = self.s.slot(shape.owner)?
                    && slot.body_type() == BodyType::Dynamic
                    && slot.set_index == SET_AWAKE
                    && hit.target_version == 0
                {
                    self.reschedule_bullets(
                        slot.local_index as usize,
                        #[cfg(feature = "articulation")]
                        None,
                        frontier,
                        filter,
                        hooks,
                    )?;
                }
            }
        }
        let scratch = &mut self.broad.ccd;
        // Only when the global pop budget itself runs out with pending hits do we
        // conservatively truncate remaining free dynamics at the certified frontier.
        if !scratch.order.is_empty() {
            for i in 0..len {
                if self.s.slot(self.s.sets.awake_set.sims[i].id)?.body_type() == BodyType::Dynamic {
                    scratch.clamp_free(i, frontier, self.solver.path(i));
                }
            }
        }
        scratch.order.clear();
        if self.s.config.enable_kinematic_containment && self.solver.tracks.kinematic {
            self.limit_carried_pairs(filter, scheduler, hooks)?;
        }
        self.finalize_ccd_contacts(prev_contacts);
        ::core::mem::swap(
            &mut self.broad.ccd.states,
            &mut self.s.sets.awake_set.states,
        );
        Ok(true)
    }

    fn commit_hit(&mut self, hit: SweepHit, b: &BodySim3d<P>, v: &mut BodyState3d) -> Res {
        #[cfg(feature = "articulation")]
        if let Some(link) = hit.link {
            (v.delta_pos, v.delta_rot) = hit.motion;
            if hit.capped {
                return Ok(());
            }
            let n = hit.normal.normalize_or_zero();
            if n == Vec3::ZERO {
                return Ok(());
            }
            let locks = self.s.slot(b.id)?.locked_axes().0;
            let mut candidate = *v;
            let mut approach_speed = 0.;
            let mut load = 0.;
            let mut friction = Vec3::ZERO;
            if self.s.trees.solve_ccd_contact(
                link,
                hit.time,
                hit.target_lever,
                &mut self.events,
                |tree, lever| {
                    let v = &mut candidate;
                    let twist = tree.link_velocity(link.1)?;
                    let velocity = twist.linear + twist.angular.cross(lever);
                    finite(velocity.is_finite())?;
                    let other_mass = tree.lever_response(link.1, lever, n)?;
                    let relative = v.lin_vel + v.ang_vel.cross(hit.lever) - velocity;
                    let speed = relative.dot(n);
                    let mut rigid = BodySim3d {
                        rotation: v.delta_rot * b.rotation,
                        ..*b
                    }
                    .rigid(locks);
                    hooks::apply_mass_scale(hit.scale, &mut rigid, 0);
                    let response = |dir: Vec3, link_mass: f32| {
                        let linear = product(rigid.inv_mass, dir);
                        let axis = hit.lever.cross(dir);
                        let angular = rigid.inv_i.mul_vec3(axis);
                        let mass =
                            link_mass * hit.scale.inv_mass[1] + linear.dot(dir) + angular.dot(axis);
                        (linear, angular, mass)
                    };
                    let (linear, angular, mass) = response(n, other_mass);
                    if speed > 0. && mass > 0. {
                        let bounce = if speed > self.s.config.restitution_threshold {
                            hit.bounce
                        } else {
                            0.
                        };
                        let impulse = (1. + bounce) * speed / mass;
                        load = impulse;
                        approach_speed = speed;
                        let mut transmitted = n * (impulse * hit.scale.inv_mass[1]);
                        v.lin_vel -= linear * impulse;
                        v.ang_vel -= angular * impulse;
                        if hit.friction > 0. {
                            let delta = tree.lever_velocity_delta(link.1, lever, transmitted)?;
                            let slip = v.lin_vel + v.ang_vel.cross(hit.lever) - (velocity + delta);
                            let (tangent, slip) = hit.tangent(n, slip)?;
                            if tangent != Vec3::ZERO {
                                let kt = tree.lever_response(link.1, lever, tangent)?;
                                let (linear, angular, mass) = response(tangent, kt);
                                if mass > 0. {
                                    let jt = min_f32(hit.friction * impulse, slip / mass);
                                    friction = tangent * jt;
                                    transmitted += tangent * (jt * hit.scale.inv_mass[1]);
                                    v.lin_vel -= linear * jt;
                                    v.ang_vel -= angular * jt;
                                }
                            }
                        }
                        finite(
                            v.lin_vel.is_finite()
                                && v.ang_vel.is_finite()
                                && transmitted.is_finite(),
                        )?;
                        return Ok(Some(transmitted));
                    }
                    Ok(None)
                },
            )? {
                *v = candidate;
                let (a, c, _) = hit.key;
                let first = a < c;
                let bodies = if first {
                    [b.id, link.0.body()]
                } else {
                    [link.0.body(), b.id]
                };
                if load > 0.
                    && solver::meets_hit_event_threshold(self.s.config, approach_speed)
                    && (self.s.shape(a)?.data().enable_hit_events
                        || self.s.trees.shape_desc(c)?.enable_hit_events)
                {
                    self.events.contacts.push(ContactEvent {
                        body_a: bodies[0],
                        body_b: bodies[1],
                        shape_a: a.min(c),
                        shape_b: a.max(c),
                        kind: ContactEventKind::Hit {
                            normal_impulse: load,
                            approach_speed,
                        },
                    });
                }
                if hit.report_solved {
                    self.broad.hook_cache.record(
                        [a.min(c), a.max(c)],
                        bodies,
                        0,
                        true,
                        ContactImpulse3d {
                            normal: if first { n } else { -n },
                            point_loads: [load, 0., 0., 0.],
                            load,
                            friction: if first { friction } else { -friction },
                            rolling: Vec3::ZERO,
                            twist: 0.,
                        },
                    );
                }
            }
            return Ok(());
        }
        let i = self.s.slot(b.id)?.local_index as usize;
        if let Some(bend) = &mut self.broad.ccd.bends[i] {
            bend.until = hit.time;
        } else if hit.carry != Vec3::ZERO && hit.time < 1. {
            self.broad.ccd.bends[i] = Some(Bend {
                time: hit.time,
                pose: hit.motion,
                until: 1.,
            });
        }
        let target = self.s.shape(hit.key.1)?.owner;
        let mut slot = self.s.slot(target)?;
        let other = if slot.body_type() == BodyType::Dynamic {
            if slot.set_index >= FIRST_SLEEPING_SET {
                self.wake_body(target)?;
                slot = self.s.slot(target)?;
                let n = self.s.sets.awake_set.sims.len();
                self.broad.ccd.states.resize(n, BodyState3d::default());
                self.broad.ccd.hits.resize(n, Ok(None));
                self.broad.ccd.carried.resize_ccd_marks(n);
                self.broad.ccd.clamped.resize(n, false);
                self.broad.ccd.recast_count.resize(n, 0);
                self.broad.ccd.versions.resize(n, 0);
                self.broad.ccd.solid_time.resize(n, 1.);
                self.broad.ccd.bends.resize(n, None);
                self.broad.ccd.pushes.resize(n, None);
            }
            let j = slot.local_index as usize;
            if self.broad.ccd.clamped[j] {
                // A versioned recast sees the stopped endpoint as immovable.
                None
            } else {
                self.broad.ccd.clamped[j] = true;
                self.broad.ccd.versions[j] += 1;
                self.broad.ccd.solid_time[j] = hit.time;
                if hit.target_carry != Vec3::ZERO && hit.time < 1. {
                    self.broad.ccd.bends[j] = Some(Bend {
                        time: hit.time,
                        pose: hit.target_motion,
                        until: 1.,
                    });
                }
                Some(&mut self.broad.ccd.states[j])
            }
        } else {
            None
        };
        if let Some(impact) = hit.resolve(&self.s, b, v, other)? {
            if hit.report_solved {
                self.broad
                    .hook_cache
                    .record(impact.shapes, impact.bodies, 0, true, impact.impulse);
            }
            self.s.contacts.impact(
                &mut self.broad.contact_index,
                self.s.slots.len(),
                impact.into(),
                &mut self.events,
            );
        }
        Ok(())
    }

    pub(in crate::world) fn sweep(
        &mut self,
        b: &BodySim3d<P>,
        v: &mut BodyState3d,
        filter: &dyn PureParallelContactFilter,
        hooks: Option<&dyn PhysicsHooks3d>,
    ) -> Res {
        // With no tracked bullets or kinematics only static hits are possible.
        if let Some(hit) = self.search_ordered(b, v, filter, hooks, None)? {
            self.broad.ccd.solid_time[self.s.slot(b.id)?.local_index as usize] = hit.time;
            self.commit_hit(hit, b, v)?;
            if hit.carry != Vec3::ZERO && hit.time < 1. {
                if let Some(stop) = self.search_ordered(b, v, filter, hooks, Some(&hit))? {
                    self.commit_hit(stop, b, v)?;
                } else {
                    v.delta_pos += hit.carry;
                }
            }
        }
        Ok(())
    }

    pub(super) fn search_ordered(
        &mut self,
        b: &BodySim3d<P>,
        v: &BodyState3d,
        filter: &dyn PureParallelContactFilter,
        hooks: Option<&dyn PhysicsHooks3d>,
        push: Option<&SweepHit>,
    ) -> Res<Option<SweepHit>> {
        let slot = self.s.slot(b.id)?;
        let passed = &mut self.broad.ccd.passed;
        passed.clear();
        let mut effects = SerialEffects {
            hooks: hooks.map(|h| (h, &mut self.broad.hook_cache)),
            passed,
        };
        let scene = SweepScene {
            s: &self.s,
            solver: &self.solver,
            sleeping: self.layers.sleeping.committed(),
            static_tree: self.layers.static_tree.committed(),
            awake: self.layers.awake.committed(),
            moving: &self.broad.ccd.moving,
            #[cfg(feature = "articulation")]
            tree_versions: &self.broad.ccd.tree_versions,
            versions: &self.broad.ccd.versions,
            cutoffs: &self.broad.ccd.solid_time,
            finals: &self.broad.ccd.states,
            suppressed: &self.broad.suppressed,
            filter,
            combiners: self.combiners,
        };
        let ordered = hooks.is_some() || !self.s.passage.surfaces.is_empty();
        let hit = scene.search(b, v, slot, ordered.then_some(&mut effects), push)?;
        let truncated = hit.as_ref().map_or((v.delta_pos, v.delta_rot), |h| {
            (h.motion.0 + h.carry, h.motion.1)
        });
        for &(platform, child) in &*passed {
            let instance = self.s.shape(child)?.data();
            let surface = self.s.shape(platform)?;
            let slot = self.s.slot(surface.owner)?;
            let target = self.s.sim(slot);
            let motion = self.s.state(slot);
            let transform = |sim: &BodySim3d<P>, desc: &ShapeDesc3d, p: Vec3, q: Quat| {
                let rotation = q * sim.rotation;
                Transform3 {
                    p: sim.com().sub_to_f32(b.com())
                        + p
                        + rotation.rotate(desc.local_transform.p - sim.center),
                    q: rotation * desc.local_transform.q,
                }
            };
            let frame = LocalFrameCollider3d::new(target, surface.data(), b.com().to_dvec3());
            if geom::overlap_shape_3d(
                &instance.shape,
                transform(b, instance, truncated.0, truncated.1),
                frame.shape(surface.data()),
                if frame.plane().is_some() {
                    frame.pose
                } else {
                    transform(target, surface.data(), motion.delta_pos, motion.delta_rot)
                },
                self.s.config.simd_mode,
            ) {
                self.s.passage.latch(platform, b.id, child);
            }
        }
        Ok(hit)
    }
}

// An early endpoint encodes the displacement to the stop, not a full-tick
// velocity. The caller inserts the stop itself into the merged time grid.
pub(super) fn sample_stopped(
    path: &[(Vec3, Quat)],
    index: usize,
    t: f32,
    stop: f32,
    delta: Vec3,
    spin: Quat,
) -> (Vec3, Quat) {
    if t >= stop {
        (delta, spin)
    } else {
        sample_path(path, index, t / stop, delta, spin)
    }
}

// Interpolate only within a single bounded solver increment.
pub(super) fn sample_path(
    path: &[(Vec3, Quat)],
    index: usize,
    t: f32,
    d: Vec3,
    rot: Quat,
) -> (Vec3, Quat) {
    if path.is_empty() {
        if t == 1. {
            return (d, rot);
        }
        return (
            d * t,
            rotate_by(Quat::IDENTITY, turn(Quat::IDENTITY, rot), t),
        );
    }
    if t == 0. {
        return (Vec3::ZERO, Quat::IDENTITY);
    }
    if t == index as f32 / path.len() as f32 {
        return path[index - 1];
    }
    let (p, q) = if index == 1 {
        (Vec3::ZERO, Quat::IDENTITY)
    } else {
        path[index - 2]
    };
    let (end, rot) = path[index - 1];
    let alpha = t * path.len() as f32 - (index - 1) as f32;
    (p + (end - p) * alpha, rotate_by(q, turn(q, rot), alpha))
}

// An isolated static TOI can stop one end of a rigid joint while its
// neighbor continues past it (either unimpeded or to a later phantom hit).
// Propagate the earlier stop along rigid joints before resolving impulses,
// discarding later hits that the trimmed path never reaches.
pub(super) fn trim_joint_paths<P: WorldPos3>(
    s: &State<P>,
    solver: &Scratch,
    states: &mut [BodyState3d],
    solid_time: &mut [f32],
    hits: &mut [Res<Option<SweepHit>>],
) -> Res {
    if s.links.is_empty() || !solid_time.iter().any(|&t| t < 1.) {
        return Ok(());
    }
    let awake = &s.sets.awake_set;
    // One pass in each direction propagates stops along ordered chains with
    // bounded work even for loops.
    for link in s.links.iter().rev().chain(&s.links) {
        let d = &link.desc;
        if d.hertz != 0.
            || !matches!(
                d.kind,
                JointKind3d::Spherical
                    | JointKind3d::Revolute(..)
                    | JointKind3d::Fixed
                    | JointKind3d::SwingTwist(_)
            )
        {
            continue;
        }
        let (a, b) = (s.slot(d.body_a)?, s.slot(d.body_b)?);
        if [a, b]
            .iter()
            .any(|slot| slot.set_index != SET_AWAKE || slot.body_type() != BodyType::Dynamic)
        {
            continue;
        }
        let mut i = a.local_index as usize;
        let mut j = b.local_index as usize;
        let mut ra = d.frame.local_anchor_a;
        let mut rb = d.frame.local_anchor_b;
        if solid_time[j] < solid_time[i] {
            ::core::mem::swap(&mut i, &mut j);
            ::core::mem::swap(&mut ra, &mut rb);
        }
        let t = solid_time[i];
        if t >= 1. {
            continue;
        }
        let (a, b) = (&awake.sims[i], &awake.sims[j]);
        let va = states[i];
        let vb = states[j];
        if va.flags != 0 || vb.flags != 0 {
            continue;
        }
        let pose_of = |idx: usize| -> Pose {
            if let Ok(Some(hit)) = hits[idx] {
                hit.motion
            } else {
                let st = states[idx];
                (st.delta_pos, st.delta_rot)
            }
        };
        let (va_pos, va_rot) = pose_of(i);
        let (vb_pos, vb_rot) = pose_of(j);
        let fixed = va_pos + va_rot.rotate(a.rotation.rotate(ra - a.center));
        let arm = b.rotation.rotate(rb - b.center);
        let base = b.com_delta(a) - fixed;
        let gap = |p: Vec3, q: Quat| (base + p + q.rotate(arm)).length_squared();
        // Carry is a second, independent slide after the stop. Once both
        // ends stop together, reject a slide that would pull their anchors
        // farther apart. The clipped primary collision still gets its impulse.
        let trim_slide = |hits: &mut [Res<Option<SweepHit>>], p: Vec3, q: Quat| {
            let carry = |idx: usize| hits[idx].ok().flatten().map_or(Vec3::ZERO, |h| h.carry);
            let after = gap(p + (carry(j) - carry(i)), q);
            if after > s.config.linear_slop * s.config.linear_slop && after > gap(p, q) {
                for idx in [i, j] {
                    if let Ok(Some(h)) = &mut hits[idx] {
                        h.carry = Vec3::ZERO;
                    }
                }
            }
        };
        if solid_time[j] == t {
            trim_slide(hits, vb_pos, vb_rot);
            continue;
        }
        let current = gap(vb_pos, vb_rot);
        if current <= s.config.linear_slop * s.config.linear_slop {
            continue;
        }
        let orig_vb = awake.states[j];
        let path = solver.path(j);
        let mut k = 1;
        while k < path.len() && k as f32 / (path.len() as f32) < t {
            k += 1;
        }
        let (p, q) = sample_path(path, k, t, orig_vb.delta_pos, orig_vb.delta_rot);
        if gap(p, q) < current {
            hits[j] = Ok(None);
            states[j].delta_pos = p;
            states[j].delta_rot = q;
            solid_time[j] = t;
            trim_slide(hits, p, q);
        }
    }
    Ok(())
}
