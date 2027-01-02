//! Build patches at the start of each common substep in a shared fixture frame.
use super::*;

#[derive(Clone, Copy)]
struct Instance<'a> {
    shape: ShapeId,
    body: BodyId,
    link: Option<ArticulationLinkId>,
    desc: &'a ShapeDesc3d,
    plane: Option<HalfSpace3d>,
    start_plane: Option<HalfSpace3d>,
    pose: Transform3,
    // Retain the original rotation for the configured one-way direction.
    surface_pose: Transform3,
    start_pose: Transform3,
    link_pose: Transform3,
    body_rot: Quat,
    end: End,
}
fn link_anchor<P: WorldPos3>(e: &Entry<P>, c: &Collider) -> Res<P> {
    let frame = e.tree.link_world_pose(c.link)?;
    Ok(P::from_dvec3(compensated_offset2_3d(
        e.origin.to_dvec3(),
        frame.p,
        frame.q.rotate(c.desc.local_transform.p),
        DVec3::ZERO,
    )))
}

impl<'a> Instance<'a> {
    fn link<P: WorldPos3>(tree: usize, e: &'a Entry<P>, c: &'a Collider, origin: P) -> Res<Self> {
        let link_pose = e.tree.link_world_pose(c.link)?;
        let local = c.desc.local_transform;
        let pose = Transform3 {
            p: compensated_offset2_3d(
                e.origin.to_dvec3(),
                link_pose.p,
                link_pose.q.rotate(local.p),
                origin.to_dvec3(),
            )
            .sub_to_f32(DVec3::ZERO),
            q: link_pose.q * local.q,
        };
        Ok(Self {
            shape: c.id,
            body: e.id.body(),
            link: Some(ArticulationLinkId(e.id, c.link)),
            desc: &c.desc,
            plane: None,
            start_plane: None,
            pose,
            surface_pose: pose,
            start_pose: pose,
            link_pose,
            body_rot: Quat::IDENTITY,
            end: End::Link {
                tree,
                link: c.link,
                pivot: link_pose.p,
                arm: -compensated_offset_3d(e.origin.to_dvec3(), link_pose.p, origin.to_dvec3())
                    .sub_to_f32(DVec3::ZERO),
                local_arm: Vec3::ZERO,
            },
        })
    }
    fn body<P: WorldPos3>(
        s: &RigidBodies<'a, P>,
        sh: &'a ShapeSlot3d,
        slot: BodySlot,
        state: BodyState3d,
        origin: DVec3,
    ) -> Self {
        let d = sh.data();
        let wide = P::DOUBLE || d.local_transform.p != Vec3::ZERO;
        let mut sim = *s.sim(slot);
        let base_rot = sim.rotation;
        let center = if wide {
            compensated_offset_3d(sim.position.to_dvec3(), base_rot.rotate(sim.center), origin)
                .sub_to_f32(DVec3::ZERO)
        } else {
            sim.com().to_dvec3().sub_to_f32(origin)
        } + state.delta_pos;
        sim.rotation = state.delta_rot * sim.rotation;
        let pose = Transform3 {
            p: if wide {
                // Rotations advance about the COM. Cancel the body and fixture
                // translations in wide precision before adding the step delta.
                let shift = base_rot.rotate(sim.center) - sim.rotation.rotate(sim.center);
                query::instance_offset(&sim, d, origin)
                    .offset(shift)
                    .offset(state.delta_pos)
                    .sub_to_f32(DVec3::ZERO)
            } else {
                center + sim.rotation.rotate(d.local_transform.p - sim.center)
            },
            q: sim.rotation * d.local_transform.q,
        };
        let start = hooks::passage_start(*s.sim(slot), s.pending_moves);
        let initial = LocalFrameCollider3d::new(&start, d, origin);
        let start_plane = initial.plane();
        let plane = LocalFrameCollider3d::new(&sim, d, origin).plane();
        let r = sim.rigid(slot.locked_axes().0);
        Self {
            shape: sh.id,
            body: sh.owner,
            link: None,
            desc: d,
            plane,
            start_plane,
            surface_pose: pose,
            start_pose: initial.surface,
            pose: if plane.is_some() {
                Transform3::IDENTITY
            } else {
                pose
            },
            link_pose: Transform3::default(),
            body_rot: sim.rotation,
            end: End::Body {
                id: sh.owner,
                index: None,
                arm: -center,
                local_arm: Vec3::ZERO,
                prev_delta_pos: state.delta_pos,
                base_rot,
                mass: r.inv_mass,
                inertia: r.inv_i,
            },
        }
    }
    fn at(self, p: Vec3, scale: ContactMassScale3d, side: usize) -> End {
        let mut end = self.end;
        match &mut end {
            End::Link { arm, local_arm, .. } => {
                *arm += p;
                *local_arm = self.link_pose.q.inv_rotate(*arm);
            }
            End::Body {
                arm,
                local_arm,
                mass,
                inertia,
                ..
            } => {
                if !scale.is_identity() {
                    let mut rigid = Rigid {
                        inv_mass: *mass,
                        inv_i: *inertia,
                        ..Default::default()
                    };
                    hooks::apply_mass_scale(scale, &mut rigid, side);
                    *mass = rigid.inv_mass;
                    *inertia = rigid.inv_i;
                }
                *arm += p;
                *local_arm = self.body_rot.inv_rotate(*arm);
            }
        }
        end
    }
}
#[derive(Clone, Copy)]
enum Other {
    Body(ShapeId),
    Link(usize),
}
#[derive(Default)]
pub(super) struct LinkBounds {
    bvh: Bvh4Tree3d,
    scratch: Bvh4BuildScratch3d,
    leaves: Vec<Bvh4Leaf3d>,
    indices: Vec<(usize, usize)>,
    candidates: Vec<([ShapeId; 2], usize, Other)>,
    hits: Vec<u32>,
    pub(super) edits: HookCache,
    overlaps: Vec<(f32, SensorEvent)>,
}
impl LinkBounds {
    // BVH order is private. Publish pairs in canonical handle order even
    // when the SAH split changes or a tree reuses an older slot.
    fn collect<P: WorldPos3>(
        &mut self,
        entries: &[Entry<P>],
        id: ShapeId,
        other: Other,
        area: Aabb3,
        filter: CollisionFilter,
        mode: SimdMode,
    ) -> Res {
        self.hits.clear();
        self.bvh.query_aabb(area, filter, mode, &mut self.hits);
        self.candidates
            .try_reserve(self.hits.len())
            .map_err(|_| PhysicsError::CapacityExceeded)?;
        for &leaf in &self.hits {
            let i = leaf as usize;
            if let Other::Link(j) = other {
                let (ti, si) = self.indices[i];
                let (tj, sj) = self.indices[j];
                if ti > tj {
                    continue;
                }
                if ti == tj {
                    if i >= j {
                        continue;
                    }
                    let la = entries[ti].shapes[si].link;
                    let lb = entries[tj].shapes[sj].link;
                    if !entries[ti].tree.is_self_collision_allowed(la, lb) {
                        continue;
                    }
                }
            }
            let raw = self.leaves[i].tie_key;
            let link = ShapeId::from_raw((raw >> 32) as u32, raw as u32);
            self.candidates
                .push(([id.min(link), id.max(link)], i, other));
        }
        Ok(())
    }
}
enum GatherPhase<'a, P: WorldPos3> {
    Capacity(&'a World3dCore<P>),
    Start,
    Substep,
    SleepingSupports,
}
struct Patches<'a> {
    policy: Policy<'a>,
    cfg: SolverConfig,
    rows: &'a mut Vec<Row>,
    passage: &'a mut Passage,
    pairs: usize,
    time: f32,
    edits: &'a mut HookCache,
    materials: &'a [(u16, PhysicsMaterial3d)],
    origin: DVec3,
}
impl Patches<'_> {
    fn pair(
        &mut self,
        overlaps: &mut Vec<(f32, SensorEvent)>,
        a: Instance<'_>,
        b: Instance<'_>,
        area: Aabb3,
    ) -> Res {
        if a.desc.shape.is_empty()
            || b.desc.shape.is_empty()
            || !a.desc.filter.matches(b.desc.filter)
            || (!matches!(b.desc.shape.baked(), Shape3d::HalfSpace(_))
                && !area.intersects(b.desc.shape.compute_aabb(b.pose)))
        {
            return Ok(());
        }
        let plane = b.plane.map(Shape3d::HalfSpace);
        let other = plane.as_ref().unwrap_or(&b.desc.shape);
        let reversed = a.shape > b.shape;
        let [x, y] = if reversed { [b, a] } else { [a, b] };
        if !self.policy.filter.should_collide(
            x.shape,
            x.body,
            x.desc.user_data,
            y.shape,
            y.body,
            y.desc.user_data,
        ) {
            return Ok(());
        }
        if b.link.is_none()
            && let Some(link) = a.link
        {
            let key = (b.shape, link);
            if let Err(i) = self.passage.links.binary_search(&key) {
                let behind = |surface, plane, mover| {
                    self.passage.behind_surface(
                        b.shape,
                        surface,
                        plane,
                        &a.desc.shape,
                        mover,
                        self.cfg.linear_slop,
                    )
                };
                if behind(b.surface_pose, b.plane, a.pose)
                    && behind(b.start_pose, b.start_plane, a.start_pose)
                {
                    if geom::overlap_shape_3d(
                        &a.desc.shape,
                        a.pose,
                        other,
                        b.pose,
                        self.cfg.simd_mode,
                    ) {
                        self.passage.links.insert(i, key);
                    }
                    return Ok(());
                }
            } else {
                return Ok(());
            }
        }
        let before = self.rows.len();
        let mut result = Ok(());
        geom::manifold::visit_contact_patches_3d(
            &a.desc.shape,
            a.pose,
            other,
            b.pose,
            self.cfg.speculative_distance,
            self.cfg.simd_mode,
            |sub, m, _| {
                if result.is_ok() {
                    result = self.emit(overlaps, [x, y], sub, if reversed { m.flip() } else { m });
                }
            },
        );
        result?;
        if self.rows.len() != before {
            if self.pairs >= self.policy.pairs {
                return Err(PhysicsError::CapacityExceeded);
            }
            self.pairs += 1;
        }
        Ok(())
    }
    fn emit(
        &mut self,
        overlaps: &mut Vec<(f32, SensorEvent)>,
        [a, b]: [Instance<'_>; 2],
        sub: u32,
        m: Manifold3d,
    ) -> Res {
        let shapes = [a.shape, b.shape];
        let bodies = [a.body, b.body];
        let gap = m
            .points()
            .iter()
            .fold(f32::INFINITY, |v, p| min_f32(v, p.separation));
        let mut edit = SolverContact3d::from_descriptors(
            shapes,
            bodies,
            [a.desc, b.desc],
            [sqrt_f32(a.desc.friction), sqrt_f32(b.desc.friction)],
            m.normal,
            gap,
            [
                contact_material(a.desc, m.points[0].subshape_a),
                contact_material(b.desc, m.points[0].subshape_b),
            ],
            self.materials,
            self.policy.combiners,
        )?;
        edit.geometry(&m, self.origin);
        edit.articulation_links = [a.link, b.link];
        edit.latch_state = self.passage.get(shapes);
        if let Some(h) = self.policy.hooks
            && hooks::accepts(h, a.desc, b.desc)
        {
            edit = self
                .edits
                .apply_immediate(h, edit, sub as usize, edit.latch_state)?;
            self.passage.set(shapes, edit.latch_state);
        } else {
            edit.validate()?;
        }
        if !edit.solves() {
            // The policy is cached, but the current gap can change on every rebuild.
            if edit.separation <= 0.
                && let Some(event) = edit.sensor_event()
            {
                overlaps.push((self.time, event));
            }
            return Ok(());
        }
        let conveyor = solver::conveyor_axis(edit.normal) * edit.tangent_velocity;
        self.rows
            .try_reserve(m.points().len())
            .map_err(|_| PhysicsError::CapacityExceeded)?;
        for (index, p) in m.points().iter().enumerate() {
            if edit.disabled_points & (1 << index) != 0 {
                continue;
            }
            let (velocity, spin_speed) = edit.surface_at(self.origin, p.point)?;
            let conveyor = (conveyor + velocity).flush_subnormal();
            finite(conveyor.is_finite())?;
            self.rows.push(Row {
                report_solved: edit.report_solved,
                point_index: index,
                extra_load: 0.,
                applied_tangent: Vec3::ZERO,
                applied_angular: Vec3::ZERO,
                cache: Impulse {
                    key: Key(shapes, sub, p.feature_id),
                    n: -edit.normal,
                    lambda: 0.,
                    tangent: Vec3::ZERO,
                    angular: Vec3::ZERO,
                    last_h: 0.,
                },
                ends: [
                    a.at(p.point, edit.mass_scale, 0),
                    b.at(p.point, edit.mass_scale, 1),
                ],
                scale: edit.mass_scale,
                gap: edit.separations[index],
                soft: Softness::RIGID,
                incoming: 0.,
                force_delta: 0.,
                propagate_lambda: 0.,
                bounced: false,
                friction: edit.friction,
                bounce: edit.restitution,
                conveyor,
                spin_speed,
                roll: edit.rolling_resistance,
                spin: edit.twist_resistance,
                hit: (a.desc.enable_hit_events || b.desc.enable_hit_events).then_some((bodies, 0.)),
            });
        }
        Ok(())
    }
}
pub(in crate::world) struct RigidBodies<'a, P> {
    pub storage: BodyStorageView<'a, P>,
    pub pending_moves: &'a [BodyMoveRecord3d<P>],
    pub materials: &'a [(u16, PhysicsMaterial3d)],
}
impl<'a, P> ::core::ops::Deref for RigidBodies<'a, P> {
    type Target = BodyStorageView<'a, P>;
    fn deref(&self) -> &Self::Target {
        &self.storage
    }
}
impl<'a, P: WorldPos3> RigidBodies<'a, P> {
    fn from_state(s: &'a State<P>) -> Self {
        Self {
            storage: s.body_storage(),
            pending_moves: &s.pending_moves,
            materials: &s.materials,
        }
    }
}
impl<P: WorldPos3> Trees<P> {
    fn body_state(&self, awake_states: &[BodyState3d], slot: BodySlot, id: BodyId) -> BodyState3d {
        match slot.set_index {
            SET_AWAKE => awake_states[slot.local_index as usize],
            FIRST_SLEEPING_SET.. => self
                .late
                .iter()
                .find(|x| x.0 == id)
                .map_or_else(BodyState3d::default, |x| x.1),
            _ => BodyState3d::default(),
        }
    }
    #[allow(clippy::too_many_arguments)]
    fn gather(
        &self,
        s: &RigidBodies<'_, P>,
        awake_states: &[BodyState3d],
        layers: &SpatialLayers3d,
        broad: &mut LinkBounds,
        patches: &mut Patches<'_>,
        phase: GatherPhase<'_, P>,
    ) -> Res {
        let step_zero = !matches!(phase, GatherPhase::Substep);
        let check_support = matches!(phase, GatherPhase::SleepingSupports);
        let count = self.shape_ids.live_count();
        if count == 0 || !self.any_collidable_links {
            return Ok(());
        }
        if count > CHILD_INDEX_MASK as usize / 2 {
            return Err(PhysicsError::CapacityExceeded);
        }
        let pad = Vec3::splat(s.config.speculative_distance);
        let mode = s.config.simd_mode;
        broad.leaves.clear();
        broad.indices.clear();
        broad.candidates.clear();
        rollback::reserve(&mut broad.leaves, count)?;
        rollback::reserve(&mut broad.indices, count)?;
        rollback::reserve(&mut broad.hits, count)?;
        let mut awake_trees = 0usize;
        let mut any_self_collision = false;
        let mut union_memberships = 0u32;
        let mut union_filters = 0u32;
        for (i, e) in self.entries.iter().enumerate() {
            if e.quarantined || e.sleeping != check_support || e.shapes.is_empty() {
                continue;
            }
            let mut tree_has_collidable = false;
            for (j, c) in e.shapes.iter().enumerate() {
                if !c.is_collidable() {
                    continue;
                }
                tree_has_collidable = true;
                union_memberships |= c.desc.filter.memberships;
                union_filters |= c.desc.filter.filters;
                let bounds = e.collider_bounds(c, pad.x)?;
                finite(bounds.min.is_finite() && bounds.max.is_finite())?;
                broad.leaves.push(Bvh4Leaf3d {
                    bounds,
                    leaf_id: broad.indices.len() as u32,
                    tie_key: c.id.raw(),
                    filter: c.desc.filter,
                });
                broad.indices.push((i, j));
            }
            if tree_has_collidable {
                awake_trees += 1;
                any_self_collision |= e.tree.self_collision();
            }
        }
        let active_leaves = broad.leaves.len();
        if active_leaves == 0 {
            return Ok(());
        }
        let can_link_collide =
            (awake_trees > 1 || any_self_collision) && (union_memberships & union_filters) != 0;
        let need_link_bvh = can_link_collide || (!step_zero && !s.sims.is_empty());
        if need_link_bvh {
            broad
                .bvh
                .try_rebuild_sah_with_scratch(&broad.leaves, &mut broad.scratch)?;
        }
        if can_link_collide {
            for j in 0..active_leaves {
                let (tree, shape) = broad.indices[j];
                let c = &self.entries[tree].shapes[shape];
                broad.collect(
                    &self.entries,
                    c.id,
                    Other::Link(j),
                    broad.leaves[j].bounds,
                    c.desc.filter,
                    mode,
                )?;
            }
        }
        // Query static & sleeping rigid shapes via O(log N) BVH4 and the mounted chunk TLAS
        // instead of scanning 0..high_water_mark().
        let has_static = layers.static_tree.active_count() > 0;
        let has_sleeping = layers.sleeping.active_count() > 0;
        let has_awake = step_zero && layers.awake.active_count() > 0;
        let has_chunks = !s.chunks.entries.is_empty();
        if matches!(phase, GatherPhase::Capacity(_))
            || has_static
            || has_sleeping
            || has_awake
            || has_chunks
        {
            let sleeping_tree = layers.sleeping.committed();
            let awake_snap = layers.awake.committed();
            let mut cap_err: Option<PhysicsError> = None;
            for (i, leaf) in broad.leaves.iter().enumerate() {
                let (tree, shape) = broad.indices[i];
                let link_id = self.entries[tree].shapes[shape].id;
                let mut visit_rigid = |sh_idx: u32| {
                    if cap_err.is_some() {
                        return;
                    }
                    let sh = s.shapes.get(sh_idx as usize).expect("live proxy");
                    if sh.id.is_null()
                        || sh.data().is_sensor
                        || !leaf.filter.matches(sh.data().filter)
                    {
                        return;
                    }
                    let Ok(slot) = s.slot(sh.owner) else {
                        return;
                    };
                    if slot.set_index == SET_DISABLED
                        || (slot.shape_count > 1
                            && slot.set_index != SET_STATIC
                            && !s.bounds(sh).intersects(leaf.bounds))
                    {
                        return;
                    }
                    if broad.candidates.try_reserve(1).is_err() {
                        cap_err = Some(PhysicsError::CapacityExceeded);
                        return;
                    }
                    broad.candidates.push((
                        [sh.id.min(link_id), sh.id.max(link_id)],
                        i,
                        Other::Body(sh.id),
                    ));
                };
                if let GatherPhase::Capacity(world) = phase {
                    // Pending proxies have not reached the committed BVHs yet.
                    let filter = QueryFilter3d {
                        collision: leaf.filter,
                        ..QueryFilter3d::ALL
                    };
                    world
                        .query_context()
                        .visit(leaf.bounds, filter, false, |sh, _| {
                            if !matches!(sh.data().shape.baked(), Shape3d::HalfSpace(_)) {
                                visit_rigid(sh.id.index);
                            }
                        });
                } else {
                    if has_static {
                        layers.static_tree.committed().query_aabb_with(
                            leaf.bounds,
                            leaf.filter,
                            mode,
                            &mut visit_rigid,
                        );
                    }
                    if has_sleeping {
                        sleeping_tree.query_shapes(
                            s.shapes,
                            leaf.bounds,
                            leaf.filter,
                            mode,
                            &mut visit_rigid,
                        );
                    }
                    if has_awake {
                        awake_snap.query_shapes(
                            s.shapes,
                            leaf.bounds,
                            leaf.filter,
                            mode,
                            &mut visit_rigid,
                        );
                    }
                }
                if has_chunks {
                    s.chunks.visit(
                        chunk_search(leaf.bounds, s.config.speculative_distance),
                        leaf.filter,
                        mode,
                        &mut visit_rigid,
                    );
                }
                if let Some(e) = cap_err {
                    return Err(e);
                }
            }
        }
        // Mid-tick (step > 0): awake rigid bodies have solver deltas relative to tick-start BVH.
        // Visit only the awake rigid set (never static/sleeping bodies) against the link BVH.
        if !step_zero {
            for b in s.sims {
                let slot = s.slot(b.id)?;
                if slot.set_index == SET_DISABLED {
                    continue;
                }
                let mut cur = b.head;
                while let Some(id) = cur {
                    let sh = s.shape(id)?;
                    cur = sh.next;
                    if sh.data().is_sensor
                        || matches!(sh.data().shape.baked(), Shape3d::HalfSpace(_))
                        || sh.data().shape.is_empty()
                    {
                        continue;
                    }
                    let origin = fixture_origin(s.sim(slot), sh.data());
                    let pose = Instance::body(
                        s,
                        sh,
                        slot,
                        self.body_state(awake_states, slot, sh.owner),
                        origin,
                    )
                    .pose;
                    let bounds = Aabb3::from_f64_offset(sh.data().shape.compute_aabb(pose), origin);
                    broad.collect(
                        &self.entries,
                        sh.id,
                        Other::Body(sh.id),
                        bounds,
                        sh.data().filter,
                        mode,
                    )?;
                }
            }
        }
        // Infinite HalfSpace shapes never enter any BVH; test only the small planes list.
        for &pid in &s.ids.planes {
            let sh = s.shape(pid)?;
            if sh.data().is_sensor {
                continue;
            }
            let slot = s.slot(sh.owner)?;
            if slot.set_index == SET_DISABLED {
                continue;
            }
            for (i, leaf) in broad.leaves.iter().enumerate() {
                if leaf.filter.matches(sh.data().filter)
                    && planes::intersects(s.sim(slot), sh.data(), leaf.bounds, 0.)
                {
                    let (tree, shape) = broad.indices[i];
                    let link = self.entries[tree].shapes[shape].id;
                    broad
                        .candidates
                        .try_reserve(1)
                        .map_err(|_| PhysicsError::CapacityExceeded)?;
                    broad.candidates.push((
                        [sh.id.min(link), sh.id.max(link)],
                        i,
                        Other::Body(sh.id),
                    ));
                }
            }
        }
        broad.candidates.sort_unstable_by_key(|x| x.0);
        broad.candidates.dedup_by_key(|x| x.0);
        for &(_, i, other) in &broad.candidates {
            let (tree, shape) = broad.indices[i];
            let e = &self.entries[tree];
            let anchor = link_anchor(e, &e.shapes[shape])?;
            let mut a = Instance::link(tree, e, &e.shapes[shape], anchor)?;
            if !step_zero
                && self.sampling
                && let Some(sample) = self.sweeps.get(a.shape.index as usize)
            {
                a.start_pose = Transform3 {
                    p: sample
                        .start
                        .offset(sample.rotation.rotate(a.desc.local_transform.p))
                        .sub_to_f32(anchor.to_dvec3()),
                    q: sample.rotation * a.desc.local_transform.q,
                };
            }
            let b = match other {
                Other::Link(j) => {
                    let (idx, c) = broad.indices[j];
                    let other = &self.entries[idx];
                    Instance::link(idx, other, &other.shapes[c], anchor)?
                }
                Other::Body(id) => {
                    let sh = s.shape(id)?;
                    {
                        let slot = s.slot(sh.owner)?;
                        Instance::body(
                            s,
                            sh,
                            slot,
                            self.body_state(awake_states, slot, sh.owner),
                            anchor.to_dvec3(),
                        )
                    }
                }
            };
            let area = a.desc.shape.compute_aabb(a.pose);
            patches.origin = anchor.to_dvec3();
            patches.pair(
                &mut broad.overlaps,
                a,
                b,
                Aabb3::new(area.min - pad, area.max + pad),
            )?;
        }
        Ok(())
    }
    pub(in crate::world) fn drain_initial_sensors(&mut self, out: &mut Vec<SensorEvent>) {
        if let Some(bounds) = self.bounds.as_deref_mut() {
            out.extend(bounds.overlaps.drain(..).map(|(_, e)| e));
        }
    }
    pub(in crate::world) fn pair_overlaps(&self, s: &State<P>, ids: [ShapeId; 2]) -> Res<bool> {
        self.pair_overlaps_with(&RigidBodies::from_state(s), &s.sets.awake_set.states, ids)
    }
    fn pair_overlaps_with(
        &self,
        s: &RigidBodies<'_, P>,
        awake_states: &[BodyState3d],
        ids: [ShapeId; 2],
    ) -> Res<bool> {
        let mut parts = [None; 2];
        // Preserve the original tree/collider traversal order for the shared frame.
        let link = ids
            .into_iter()
            .filter(|id| id.generation & 1 == 0)
            .min_by_key(|id| self.link_indices.get(id.index as usize))
            .ok_or(BAD)?;
        let (entry, collider) = self.collider(link)?;
        let origin = link_anchor(entry, collider)?;
        for (id, part) in ids.into_iter().zip(&mut parts) {
            if id.generation & 1 != 0 {
                let sh = s.shape(id)?;
                let slot = s.slot(sh.owner)?;
                if slot.set_index == SET_DISABLED {
                    return Ok(false);
                }
                *part = Some(Instance::body(
                    s,
                    sh,
                    slot,
                    self.body_state(awake_states, slot, sh.owner),
                    origin.to_dvec3(),
                ));
            } else {
                let (entry, collider) = self.collider(id)?;
                let (tree, _) = self.link_indices[id.index as usize];
                *part = Some(Instance::link(tree, entry, collider, origin)?);
            }
        }
        let [Some(a), Some(b)] = parts else {
            return Err(BAD);
        };
        let pa = a.plane.map(Shape3d::HalfSpace);
        let pb = b.plane.map(Shape3d::HalfSpace);
        Ok(hooks::sensor_overlap(
            pa.as_ref().unwrap_or(&a.desc.shape),
            a.pose,
            pb.as_ref().unwrap_or(&b.desc.shape),
            b.pose,
            s.config.simd_mode,
        ))
    }
}
impl<P: WorldPos3> State<P> {
    pub(in crate::world) fn commit_link_sensors(&mut self, events: &mut StepEvents) -> Res {
        let Some(bounds) = self.trees.bounds.as_deref_mut() else {
            return Ok(());
        };
        if bounds.overlaps.is_empty() {
            return Ok(());
        }
        let mut samples = ::core::mem::take(&mut bounds.overlaps);
        samples.sort_unstable_by_key(|(t, e)| (sensors::key(e), t.to_bits()));
        samples.dedup_by_key(|(_, e)| sensors::key(e));
        let initial = self.sensors.prev.len();
        for (time, e) in samples.drain(..) {
            let key = sensors::key(&e);
            if self.sensors.prev[..initial]
                .binary_search_by_key(&key, sensors::key)
                .is_ok()
                || self.trees.failed_pair([e.sensor_body, e.visitor_body])
                || events
                    .quarantined
                    .iter()
                    .any(|q| [e.sensor_body, e.visitor_body].contains(&q.body_id))
            {
                continue;
            }
            if self.trees.pair_overlaps(self, [key.0, key.1])? {
                self.sensors.prev.push(e);
                events.sensors.push(e);
            } else {
                self.sensors.passes.push((time, e));
            }
        }
        if self.sensors.prev.len() != initial {
            self.sensors.prev.sort_unstable_by_key(sensors::key);
        }
        if let Some(bounds) = self.trees.bounds.as_deref_mut() {
            bounds.overlaps = samples;
        }
        Ok(())
    }
    pub(in crate::world) fn refresh_link_passage(&mut self) -> Res {
        let mut passage = ::core::mem::take(&mut self.passage);
        let result = self.trees.refresh_link_passage(
            &RigidBodies::from_state(self),
            &self.sets.awake_set.states,
            &mut passage,
        );
        self.passage = passage;
        result
    }
    pub(in crate::world) fn tree_rows_with_bvh(
        &mut self,
        layers: &SpatialLayers3d,
        policy: Policy<'_>,
    ) -> Res {
        let rigid = RigidBodies {
            storage: BodyStorageView {
                config: self.config,
                ids: &self.ids,
                slots: &self.slots,
                shapes: &self.shapes,
                sims: &self.sets.awake_set.sims,
                directory: self.sets.sleeping_directory(),
                cold: &self.cold,
                chunks: &self.chunks,
            },
            pending_moves: &self.pending_moves,
            materials: &self.materials,
        };
        self.trees.tree_rows_with_bvh(
            &rigid,
            &self.sets.awake_set.states,
            &mut self.passage,
            layers,
            policy,
            0.,
        )
    }
}
impl<P: WorldPos3> Trees<P> {
    pub(in crate::world) fn refresh_link_passage(
        &self,
        rigid: &RigidBodies<'_, P>,
        awake_states: &[BodyState3d],
        passage: &mut hooks::Passage,
    ) -> Res {
        for i in (0..passage.links.len()).rev() {
            let (platform, id) = passage.links[i];
            let e = self.get(id.0)?;
            let mut overlap = false;
            for c in e.shapes.iter().filter(|c| c.link == id.1 && c.is_solid()) {
                if self.pair_overlaps_with(rigid, awake_states, [platform, c.id])? {
                    overlap = true;
                    break;
                }
            }
            if !overlap {
                passage.links.remove(i);
            }
        }
        while let Some(key) = passage.requested_links.pop() {
            if let Err(i) = passage.links.binary_search(&key) {
                passage.links.insert(i, key);
            }
        }
        Ok(())
    }
    #[allow(clippy::too_many_arguments)]
    pub(in crate::world) fn tree_rows_with_bvh(
        &mut self,
        rigid: &RigidBodies<'_, P>,
        awake_states: &[BodyState3d],
        passage: &mut hooks::Passage,
        layers: &SpatialLayers3d,
        policy: Policy<'_>,
        time: f32,
    ) -> Res {
        let step_zero = time == 0.;
        if !self.any_collidable_links {
            self.rows.clear();
            self.rows_ready = step_zero;
            self.pairs_emitted = 0;
            return Ok(());
        }
        let mut rows = ::core::mem::take(&mut self.rows);
        rows.clear();
        let mut bounds = self.bounds.take().unwrap_or_default();
        let mut edits = ::core::mem::take(&mut bounds.edits);
        let mut patches = Patches {
            policy,
            cfg: rigid.config,
            rows: &mut rows,
            passage,
            pairs: 0,
            time,
            edits: &mut edits,
            materials: rigid.materials,
            origin: DVec3::ZERO,
        };
        let result = self.gather(
            rigid,
            awake_states,
            layers,
            &mut bounds,
            &mut patches,
            if step_zero {
                GatherPhase::Start
            } else {
                GatherPhase::Substep
            },
        );
        let pairs_emitted = patches.pairs;
        bounds.edits = edits;
        self.bounds = Some(bounds);
        rows.sort_unstable_by_key(|r| r.cache.key);
        self.rows = rows;
        self.rows_ready = step_zero && result.is_ok();
        self.pairs_emitted = pairs_emitted;
        result
    }
}
impl<P: WorldPos3> World3dCore<P> {
    // Count only pairs which actually emit rows, using the same filters, link
    // self-collision rules and speculative contact geometry as the first substep.
    pub(in crate::world) fn count_tree_pairs(&self, limit: usize) -> Res<usize> {
        let s = &self.s;
        let mut passage = Passage::default();
        s.passage.copy_to(&mut passage);
        let mut patches = Patches {
            policy: Policy {
                filter: &AllowAllContactFilter,
                hooks: None,
                combiners: self.combiners,
                pairs: limit,
            },
            cfg: s.config,
            materials: &s.materials,
            origin: DVec3::ZERO,
            rows: &mut Vec::new(),
            passage: &mut passage,
            pairs: 0,
            time: 0.,
            edits: &mut HookCache::default(),
        };
        s.trees.gather(
            &RigidBodies::from_state(s),
            &s.sets.awake_set.states,
            &self.layers,
            &mut LinkBounds::default(),
            &mut patches,
            GatherPhase::Capacity(self),
        )?;
        Ok(patches.pairs)
    }
    // Revalidate only sleeping colliders against the current BVHs. This also
    // covers filtered, moved and retired supports after snapshot restoration,
    // without persisting dense indices or relying on last frame's impulses.
    fn check_sleeping_supports(&mut self, policy: Policy<'_>) -> Res {
        let s = &mut self.s;
        if !s.trees.entries.iter().any(|e| {
            e.sleeping
                && (policy.hooks.is_some() || (s.gravity != Vec3::ZERO && e.tree.is_floating()))
        }) {
            return Ok(());
        }
        let mut rows = ::core::mem::take(&mut s.trees.rows);
        rows.clear();
        let mut bounds = s.trees.bounds.take().unwrap_or_default();
        let mut edits = ::core::mem::take(&mut bounds.edits);
        let mut passage = ::core::mem::take(&mut s.passage);
        let mut patches = Patches {
            policy,
            cfg: s.config,
            materials: &s.materials,
            origin: DVec3::ZERO,
            rows: &mut rows,
            passage: &mut passage,
            pairs: 0,
            time: 0.,
            edits: &mut edits,
        };
        let result = s.trees.gather(
            &RigidBodies::from_state(s),
            &s.sets.awake_set.states,
            &self.layers,
            &mut bounds,
            &mut patches,
            GatherPhase::SleepingSupports,
        );
        bounds.edits = edits;
        s.trees.bounds = Some(bounds);
        s.passage = passage;
        for row in &rows {
            if row.gap > s.config.linear_slop {
                continue;
            }
            for (side, end) in row.ends.iter().enumerate() {
                if let End::Link { tree, .. } = end
                    && !matches!(row.ends[1-side],End::Link{tree:other,..} if other==*tree)
                    && row.cache.n.dot(s.gravity) * if side == 0 { 1. } else { -1. } < 0.
                {
                    s.trees.entries[*tree].supported = true;
                }
            }
        }
        rows.clear();
        s.trees.rows = rows;
        result?;
        // Active linear closed loops anchored to static/kinematic bodies, fixed-base
        // trees, or already-supported trees keep sleeping floating trees supported.
        if !s.trees.loops.joints.is_empty() {
            loop {
                let mut changed = false;
                for j in &s.trees.loops.joints {
                    if !j.desc.is_linear_active() {
                        continue;
                    }
                    let mut grounded = false;
                    let mut trees = [None; 2];
                    for (side, end) in j.desc.endpoints.into_iter().enumerate() {
                        match end {
                            ArticulationLoopEndpoint3d::Link(l) => {
                                if let Ok(idx) = s.trees.index(l.0) {
                                    let e = &s.trees.entries[idx];
                                    if !e.quarantined {
                                        trees[side] = Some(idx);
                                        if !e.tree.is_floating() || e.supported {
                                            grounded = true;
                                        }
                                    }
                                }
                            }
                            ArticulationLoopEndpoint3d::Body(id) => {
                                if let Ok(slot) = s.slot(id)
                                    && slot.set_index != SET_DISABLED
                                    && slot.flags() & body_flags::QUARANTINED == 0
                                    && (slot.body_type() != BodyType::Dynamic
                                        || slot.set_index >= FIRST_SLEEPING_SET)
                                {
                                    grounded = true;
                                }
                            }
                        }
                    }
                    if grounded {
                        for idx in trees.into_iter().flatten() {
                            if !s.trees.entries[idx].supported {
                                s.trees.entries[idx].supported = true;
                                changed = true;
                            }
                        }
                    }
                }
                if !changed {
                    break;
                }
            }
        }
        for e in &mut s.trees.entries {
            if s.gravity != Vec3::ZERO && e.sleeping && e.tree.is_floating() && !e.supported {
                e.wake();
            }
        }
        Ok(())
    }
    // Wake sleeping articulation trees overlapped by awake rigid bodies or awake trees,
    // then sweep awake moving links against sleeping rigid bodies BEFORE rigid narrowphase.
    pub(in crate::world) fn wake_tree_swept(
        &mut self,
        dt: f32,
        filter: &dyn PureParallelContactFilter,
        hooks: Option<&dyn PhysicsHooks3d>,
    ) -> Res {
        if self.s.trees.is_empty() {
            return Ok(());
        }
        let mode = self.s.config.simd_mode;
        let pad = self.s.config.speculative_distance;
        // Support probes, newly awake rows and substeps share one hook decision per patch.
        if let Some(bounds) = self.s.trees.bounds.as_deref_mut() {
            bounds.edits.clear();
            bounds.overlaps.clear();
        }
        // 1. Wake any sleeping tree if sleeping is disabled, external wrench exists,
        //    or an awake rigid body / awake tree overlaps its cached AABB.
        if !self.s.config.enable_sleeping {
            self.wake_all()?;
        } else if self.s.trees.has_sleepers() {
            self.check_sleeping_supports(Policy {
                filter,
                hooks,
                combiners: self.combiners,
                pairs: usize::MAX,
            })?;
            self.broad.wakes.clear();
            let awake_snap = self.layers.awake.committed();
            // Refresh AABBs for awake trees so we can test sleeping-tree overlap accurately.
            for e in &mut self.s.trees.entries {
                if !e.sleeping
                    && !e.quarantined
                    && let Err(error) = e.refresh_aabb(pad)
                {
                    if !coupling::numerical_tree_error(error) {
                        return Err(error);
                    }
                    e.tree.checkpoint_step();
                    e.quarantine(&mut self.events);
                }
            }
            for i in 0..self.s.trees.entries.len() {
                if !self.s.trees.entries[i].sleeping {
                    continue;
                }
                if self.s.trees.entries[i].tree.has_external_wrench() {
                    self.broad.wakes.trees.push(i);
                    continue;
                }
                let aabb = self.s.trees.entries[i].cached_aabb;
                if !aabb.intersects(aabb) {
                    continue;
                }
                let sleeper = &self.s.trees.entries[i];
                let mut touched = false;
                for collider in sleeper.shapes.iter() {
                    if !collider.is_solid() {
                        continue;
                    }
                    let area = sleeper.collider_bounds(collider, pad)?;
                    let accepts = |shape: ShapeId, body: BodyId, desc: &ShapeDesc3d| {
                        if desc.is_sensor || !collider.desc.filter.matches(desc.filter) {
                            return false;
                        }
                        let a = (collider.id, sleeper.id.body(), collider.desc.user_data);
                        let b = (shape, body, desc.user_data);
                        let (a, b) = if a.0 < b.0 { (a, b) } else { (b, a) };
                        filter.should_collide(a.0, a.1, a.2, b.0, b.1, b.2)
                    };
                    awake_snap.query_shapes(
                        &self.s.shapes,
                        area,
                        collider.desc.filter,
                        mode,
                        |sh_idx| {
                            if !touched {
                                let sh = self.s.by_index(sh_idx);
                                touched = !sh.id.is_null()
                                    && self.s.bounds(sh).intersects(area)
                                    && accepts(sh.id, sh.owner, sh.data());
                            }
                        },
                    );
                    touched = touched
                        || self.s.trees.entries.iter().any(|other| {
                            !other.sleeping
                                && !other.quarantined
                                && area.intersects(other.cached_aabb)
                                && other.shapes.iter().any(|c| {
                                    accepts(c.id, other.id.body(), &c.desc)
                                        && other
                                            .collider_bounds(c, pad)
                                            .is_ok_and(|b| area.intersects(b))
                                })
                        });
                    if touched {
                        break;
                    }
                }
                if touched {
                    self.broad.wakes.trees.push(i);
                }
            }
            self.commit_wakes()?;
        }
        // 2. Sweep moving awake tree links against sleeping rigid bodies BEFORE rigid narrowphase.
        if !self.s.config.enable_dynamic_ccd
            || !self.s.trees.any_collidable_links
            || self.layers.sleeping.active_proxy(0).is_none()
        {
            return Ok(());
        }
        self.broad.wakes.clear();
        let sleeping_tree = self.layers.sleeping.committed();
        let mut error: Option<PhysicsError> = None;
        let expand = Vec3::splat(pad);
        for index in 0..self.s.trees.entries.len() {
            let e = &self.s.trees.entries[index];
            if e.sleeping || e.quarantined || e.shapes.is_empty() {
                continue;
            }
            for c in e.shapes.iter() {
                if !c.is_solid() {
                    continue;
                }
                let motion = e.tree.link_velocity(c.link).and_then(|v| {
                    let d = v.linear * dt;
                    let spin = v.angular * dt;
                    finite(d.is_finite() && spin.is_finite())?;
                    Ok((d, spin))
                });
                let (d, spin) = match motion {
                    Ok(motion) => motion,
                    Err(error) if coupling::numerical_tree_error(error) => {
                        let entry = &mut self.s.trees.entries[index];
                        entry.tree.checkpoint_step();
                        entry.quarantine(&mut self.events);
                        break;
                    }
                    Err(error) => return Err(error),
                };
                if d == Vec3::ZERO && spin == Vec3::ZERO {
                    continue;
                }
                let link_pose = e.tree.link_world_pose(c.link)?;
                let local = c.desc.local_transform;
                let arm = link_pose.q.rotate(local.p);
                let origin =
                    compensated_offset2_3d(e.origin.to_dvec3(), link_pose.p, arm, DVec3::ZERO);
                let pose = Transform3 {
                    p: Vec3::ZERO,
                    q: link_pose.q * local.q,
                };
                let local_aabb = c.desc.shape.compute_aabb(pose);
                let base_world = Aabb3::from_f64_offset(
                    Aabb3::new(local_aabb.min - expand, local_aabb.max + expand),
                    origin,
                );
                let mut swept =
                    base_world.union(Aabb3::new(base_world.min + d, base_world.max + d));
                if spin != Vec3::ZERO {
                    let radius = (arm + local_aabb.min)
                        .abs()
                        .max((arm + local_aabb.max).abs())
                        .length();
                    let rot_pad = Vec3::splat(radius * min_f32(spin.length(), 2.0));
                    swept = Aabb3::new(swept.min - rot_pad, swept.max + rot_pad);
                }
                let link_id = ArticulationLinkId(e.id, c.link);
                let link_body = e.id.body();
                let mut edits = ::core::mem::take(
                    &mut self
                        .s
                        .trees
                        .bounds
                        .get_or_insert_with(Default::default)
                        .edits,
                );
                sleeping_tree.query_shapes(&self.s.shapes, swept, c.desc.filter, mode, |sh_idx| {
                    if error.is_some() {
                        return;
                    }
                    let other = self.s.by_index(sh_idx);
                    if other.id.is_null() || other.data().is_sensor {
                        return;
                    }
                    let Ok(slot) = self.s.slot(other.owner) else {
                        return;
                    };
                    if slot.set_index < FIRST_SLEEPING_SET
                        || (slot.shape_count > 1 && !self.s.bounds(other).intersects(swept))
                        || !c.desc.filter.matches(other.data().filter)
                    {
                        return;
                    }
                    if self
                        .s
                        .passage
                        .links
                        .binary_search(&(other.id, link_id))
                        .is_ok()
                    {
                        return;
                    }
                    let (sa, ba, ua, sb, bb, ub) = if c.id < other.id {
                        (
                            c.id,
                            link_body,
                            c.desc.user_data,
                            other.id,
                            other.owner,
                            other.data().user_data,
                        )
                    } else {
                        (
                            other.id,
                            other.owner,
                            other.data().user_data,
                            c.id,
                            link_body,
                            c.desc.user_data,
                        )
                    };
                    if !filter.should_collide(sa, ba, ua, sb, bb, ub) {
                        return;
                    }
                    // If hooks are active, defer waking to `tree_rows` + `wake_tree_contacts`
                    // when shapes already overlap, or skip if hooks reject swept contact.
                    if let Some(h) = hooks
                        && hooks::accepts(h, &c.desc, other.data())
                    {
                        let link_first = c.id < other.id;
                        let descriptors = if link_first {
                            [&c.desc, other.data()]
                        } else {
                            [other.data(), &c.desc]
                        };
                        let target =
                            LocalFrameCollider3d::new(self.s.sim(slot), other.data(), origin);
                        let mut sample = None;
                        geom::visit_pivot_hits_3d(
                            &c.desc.shape,
                            pose,
                            d,
                            spin,
                            arm,
                            target.shape(other.data()),
                            target.pose,
                            Vec3::ZERO,
                            Vec3::ZERO,
                            1.,
                            mode,
                            |hit| {
                                if sample.as_ref().is_none_or(|previous| {
                                    geom::cmp_cast_hit_3d(&hit, previous).is_lt()
                                }) {
                                    sample = Some(hit);
                                }
                            },
                        );
                        let Some(hit) = sample else {
                            return;
                        };
                        let sweep_n = -hit.contact_normal;
                        let result = SolverContact3d::from_descriptors(
                            [sa, sb],
                            [ba, bb],
                            descriptors,
                            descriptors.map(|d| sqrt_f32(d.friction)),
                            if link_first { sweep_n } else { -sweep_n },
                            hit.separation,
                            descriptors.map(|d| d.material_id),
                            &self.s.materials,
                            self.combiners,
                        )
                        .and_then(|mut edit| {
                            edit.positions[0] = origin.offset(
                                hit.witness_query + (hit.witness_target - hit.witness_query) * 0.5,
                            );
                            edit.articulation_links = if link_first {
                                [Some(link_id), None]
                            } else {
                                [None, Some(link_id)]
                            };
                            edit.latch_state = self.s.passage.get([sa, sb]);
                            edits.apply_immediate(h, edit, 0, edit.latch_state)
                        });
                        let edit = match result {
                            Ok(e) => e,
                            Err(err) => {
                                error = Some(err);
                                return;
                            }
                        };
                        if !edit.solves() {
                            return;
                        }
                    }
                    self.broad.wakes.bodies.push(other.owner);
                });
                self.s
                    .trees
                    .bounds
                    .get_or_insert_with(Default::default)
                    .edits = edits;
                if let Some(err) = error {
                    return Err(err);
                }
            }
        }
        self.preflight_wakes()?;
        self.commit_wakes()
    }
    /// Ignore this platform until the last solid collider of the link separates.
    pub fn request_articulation_drop_through(
        &mut self,
        link: ArticulationLinkId,
        platform: ShapeId,
    ) -> Res {
        let e = self.s.trees.get(link.0)?;
        check(
            e.shapes.iter().any(|c| c.link == link.1)
                && self.s.passage.surfaces.iter().any(|x| x.0 == platform),
        )?;
        self.s.trees.get_mut(link.0)?.wake();
        let requests = &mut self.s.passage.requested_links;
        if let Err(i) = requests.binary_search(&(platform, link)) {
            requests.insert(i, (platform, link));
        }
        Ok(())
    }
}
