use super::*;

// A single source, target and preceding grid pose. Overflow only invalidates
// negative lookups. The filling traversal also answers its own lookup exactly.
pub(super) enum PriorTouching {
    Uncomputed,
    Ready {
        ids: [u32; 16],
        len: u8,
        overflowed: bool,
    },
}

impl PriorTouching {
    pub(super) fn contains(
        &mut self,
        id: u32,
        query: impl FnOnce(&mut dyn FnMut(ShapeCastHit3d)),
    ) -> bool {
        let touching = |old: ShapeCastHit3d| {
            old.separation <= 0. && old.status != ShapeCastStatus::IterationCap
        };
        let mut found = false;
        match self {
            Self::Ready {
                ids,
                len,
                overflowed,
            } => {
                if ids[..usize::from(*len)].contains(&id) {
                    return true;
                }
                if *overflowed {
                    query(&mut |old| found |= old.subshape == id && touching(old));
                }
            }
            Self::Uncomputed => {
                let mut ids = [0; 16];
                let mut len = 0u8;
                let mut overflowed = false;
                query(&mut |old| {
                    if touching(old) {
                        found |= old.subshape == id;
                        let n = usize::from(len);
                        if !overflowed && !ids[..n].contains(&old.subshape) {
                            if let Some(slot) = ids.get_mut(n) {
                                *slot = old.subshape;
                                len += 1;
                            } else {
                                overflowed = true;
                            }
                        }
                    }
                });
                *self = Self::Ready {
                    ids,
                    len,
                    overflowed,
                };
            }
        }
        found
    }
}

impl<P: WorldPos3> SweepScene<'_, P> {
    // A grazing sweep may never emit the resting support as a TOI. Probe only
    // its seam neighborhood at the candidate pose, independent of BVH visit order.
    #[allow(clippy::too_many_arguments)]
    fn hidden_seam(
        &self,
        mover: ShapeId,
        at: Transform3,
        target: &ShapeSlot3d,
        tb: Transform3,
        origin: DVec3,
        travel: Vec3,
        mut edge: ShapeCastHit3d,
        decisions: Option<(&dyn PhysicsHooks3d, &hooks::HookCache)>,
        mut candidates: Option<&mut geom::trimesh::MeshCandidateCache3d>,
    ) -> bool {
        let td = target.data();
        if !ContactWelder::recover(&mut edge, &td.shape, tb)
            || !ContactWelder::can_be_hidden(&edge, &td.shape)
        {
            return false;
        }
        let query = self.s.by_index(mover.index);
        let d = query.data();
        let bounds = d.shape.compute_aabb(at);
        let welder = ContactWelder {
            radius: (bounds.max - bounds.min).length() * 0.5,
            movement: Some(travel),
        };
        edge.target_id = target.id.raw();
        // Both witnesses below are evaluated at this same instant.
        edge.fraction = 0.;
        let mat = subshape_material(td, edge.subshape);
        let margin = self.s.config.linear_slop;
        let pad = Vec3::splat(margin);
        let area = Aabb3::from_f64_offset(
            Aabb3::new(edge.witness_target - pad, edge.witness_target + pad),
            origin,
        );
        let mode = self.s.config.simd_mode;
        let hidden = ::core::cell::Cell::new(false);
        let mut probed = false;
        let mut test = |i| {
            if hidden.get()
                || (i == target.id.index && probed)
                || (i == target.id.index && !matches!(td.shape.baked(), Shape3d::TriMesh(_)))
            {
                return;
            }
            let face = self.s.by_index(i);
            let fd = face.data();
            let Ok(slot) = self.s.slot(face.owner) else {
                return;
            };
            if slot.body_type() != BodyType::Static
                || fd.is_sensor
                || td.filter != fd.filter
                || self.s.ignored.contains(query.owner, face.owner)
                || self
                    .s
                    .passage
                    .suppresses(self.s, face, query)
                    .unwrap_or(true)
                || self
                    .suppressed
                    .binary_search(&sorted(query.owner, face.owner))
                    .is_ok()
            {
                return;
            }
            let (a, b) = if mover < face.id {
                (query, face)
            } else {
                (face, query)
            };
            if !self.filter.should_collide(
                a.id,
                a.owner,
                a.data().user_data,
                b.id,
                b.owner,
                b.data().user_data,
            ) {
                return;
            }
            let face_frame = LocalFrameCollider3d::new(self.s.sim(slot), fd, origin);
            let tf = face_frame.pose;
            let cache = if i == target.id.index {
                probed = true;
                candidates.as_deref_mut()
            } else {
                None
            };
            geom::manifold::visit_oriented_cached(
                &d.shape,
                at,
                face_frame.shape(fd),
                tf,
                margin,
                ShapeQueryOptions3d {
                    active_edge_movement_direction: Some(travel),
                    ..Default::default()
                },
                mode,
                cache,
                |sub, m, _, _| {
                    if subshape_material(fd, sub) != mat
                        || decisions.is_some_and(|(h, cache)| {
                            if !hooks::accepts(h, a.data(), b.data()) {
                                return false;
                            }
                            let shapes = [a.id, b.id];
                            if !fd.shape.is_concave() {
                                return !cache.can_occlude(shapes, 0);
                            }
                            let side = usize::from(a.id == mover);
                            let mut ids = [0; 2];
                            ids[side] = contact_subshape(&fd.shape, sub);
                            let mut materials = [a.data().material_id, b.data().material_id];
                            materials[side] = mat;
                            !cache.can_occlude_mesh_primitive(shapes, ids, materials)
                        })
                    {
                        return;
                    }
                    for j in 0..m.point_count as usize {
                        if let Some(mut h) = ShapeCastHit3d::from_manifold(&m, j, at, tf, sub) {
                            h.target_id = face.id.raw();
                            hidden.set(
                                hidden.get()
                                    || ContactWelder::recover(&mut h, face_frame.shape(fd), tf)
                                        && welder.hides(
                                            h,
                                            edge,
                                            (face_frame.shape(fd), tf),
                                            (&td.shape, tb),
                                        ),
                            );
                        }
                    }
                },
            );
        };
        if matches!(td.shape.baked(), Shape3d::TriMesh(_)) {
            test(target.id.index);
            if hidden.get() {
                return true;
            }
        }
        self.static_tree
            .query_aabb_with(area, d.filter, mode, &mut test);
        for plane in &self.s.ids.planes {
            test(plane.index);
        }
        self.s.chunks.visit(area, d.filter, mode, test);
        hidden.get()
    }
    pub(super) fn search(
        &self,
        b: &BodySim3d<P>,
        v: &BodyState3d,
        slot: BodySlot,
        mut effects: Option<&mut SerialEffects<'_>>,
        push: Option<&SweepHit>,
    ) -> Res<Option<SweepHit>> {
        let d = push.map_or(v.delta_pos, |h| h.motion.0 + h.carry);
        let is_bullet = slot.flags() & body_flags::IS_BULLET != 0;
        let kinematic_push = push.is_some_and(|h| {
            self.s
                .shape(h.key.1)
                .and_then(|p| self.s.slot(p.owner))
                .is_ok_and(|ps| ps.body_type() == BodyType::Kinematic)
        });
        let sweep_dynamics = self.s.config.enable_dynamic_ccd
            && (kinematic_push || (is_bullet && self.solver.tracks.bullets));
        let bullet = push.is_some() || is_bullet;
        let body_index = slot.local_index as usize;
        let passage_limit = self.solver.tracks.passage_limit;
        let surfaces = &self.s.passage.surfaces;
        let path = if push.is_some() {
            &[][..]
        } else {
            self.solver.path(body_index)
        };
        let ordered = effects.is_some();
        if !bullet
            && d == Vec3::ZERO
            && v.delta_rot == Quat::IDENTITY
            && path.is_empty()
            && self.moving.moving_kinematic_bounds.is_none()
        {
            return Ok(None);
        }
        let mut next = b.head;
        let mut fraction = 1.;
        let mut best = None;
        let mut error = None;
        while let Some(id) = next {
            let a = self.s.shape(id)?;
            next = a.next;
            let da = a.data();
            if da.is_sensor || da.shape.is_concave() || da.shape.is_empty() {
                continue;
            }
            let (origin, ta) = sweep_frame(b, da);
            let thresh = sweep_threshold(&da.shape);
            let arm = b.rotation.rotate(da.local_transform.p - b.center);
            let cached = if push.is_none()
                && slot.set_index == SET_AWAKE
                && self
                    .s
                    .sets
                    .awake_set
                    .states
                    .get(body_index)
                    .is_some_and(|st| st.delta_pos == v.delta_pos && st.delta_rot == v.delta_rot)
            {
                let idx = self
                    .moving
                    .by_shape
                    .get(id.index as usize)
                    .copied()
                    .unwrap_or(usize::MAX);
                (idx < self.moving.local_bounds.len() && self.moving.targets[idx].0 == id.index)
                    .then(|| {
                        (
                            SweptShape {
                                bounds: self.moving.local_bounds[idx],
                                travel: self.moving.targets[idx].1,
                            },
                            self.moving.leaves[idx].bounds,
                        )
                    })
            } else {
                None
            };
            let (swept, area) = if let Some(pair) = cached {
                pair
            } else {
                let end = [
                    push.map_or((d, v.delta_rot), |h| h.motion),
                    (d, push.map_or(v.delta_rot, |h| h.motion.1)),
                ];
                let swept = swept_points(
                    b,
                    da,
                    ta,
                    arm,
                    if push.is_some() {
                        &end
                    } else if path.is_empty() {
                        &end[1..]
                    } else {
                        path
                    }
                    .iter()
                    .copied(),
                );
                let area = Aabb3::from_f64_offset(swept.bounds, origin);
                (swept, area)
            };
            let core_sweep = bullet
                || self.solver.fast_translation(body_index, d, thresh)
                || swept.travel >= thresh;
            let sweep_static = core_sweep
                || self
                    .solver
                    .tracks
                    .static_limit
                    .is_some_and(|limit| swept.travel > limit);
            let check_passage =
                !sweep_static && passage_limit.is_some_and(|limit| swept.travel >= limit);
            if !sweep_static && !check_passage && self.moving.moving_kinematic_bounds.is_none() {
                continue;
            }
            let mode = self.s.config.simd_mode;
            // Thickness is not a clearance certificate: even a short grazing
            // chord can enter and leave between two disjoint endpoint poses.
            let mut test = |i, travel: Option<f32>| {
                let sh = self.s.by_index(i);
                if sh.owner == b.id
                    || (travel.is_none()
                        && !sweep_static
                        && surfaces.binary_search_by_key(&sh.id, |x| x.0).is_err())
                {
                    return;
                }
                let Ok(s) = self.s.slot(sh.owner) else { return };
                let dc = sh.data();
                let j = s.local_index as usize;
                let version = if s.set_index == SET_AWAKE {
                    self.versions.get(j).copied().unwrap_or(0)
                } else {
                    0
                };
                let target = self.s.state(s);
                let stopped = (version != 0).then(|| (self.cutoffs[j], self.finals[j]));
                if (s.set_index >= FIRST_SLEEPING_SET
                    && s.shape_count > 1
                    && !self.s.bounds(sh).intersects(area))
                    || (!sweep_dynamics && s.body_type() == BodyType::Dynamic)
                    || (s.body_type() == BodyType::Dynamic
                        && push.is_some_and(|h| {
                            self.s.shape(h.key.1).is_ok_and(|p| p.owner == sh.owner)
                        }))
                    || dc.is_sensor
                    || dc.shape.is_empty()
                    || !da.filter.matches(dc.filter)
                    || self.s.ignored.contains(b.id, sh.owner)
                    || self
                        .suppressed
                        .binary_search(&sorted(b.id, sh.owner))
                        .is_ok()
                {
                    return;
                }
                let frame = LocalFrameCollider3d::new(self.s.sim(s), dc, origin);
                let tb = frame.pose;
                if !core_sweep
                    && !ordered
                    && s.set_index == SET_STATIC
                    && frame.plane().is_none()
                    && !swept.can_cross(&da.shape, ta, &dc.shape, tb, self.s.config.linear_slop)
                {
                    return;
                }
                let target_path = if s.set_index == SET_AWAKE {
                    self.solver.path(s.local_index as usize)
                } else {
                    &[]
                };
                let target_arm = self
                    .s
                    .sim(s)
                    .rotation
                    .rotate(dc.local_transform.p - self.s.sim(s).center);
                // Static targets have identity motion and no sampled path.
                if let Shape3d::Box(cube) = dc.shape.baked()
                    && box_wall_disjoint(
                        *cube,
                        tb,
                        swept.bounds,
                        travel.unwrap_or(0.),
                        target.delta_pos,
                        target.delta_rot,
                        target_arm,
                        target_path.is_empty() && stopped.is_none(),
                    )
                {
                    return;
                }
                let (a, c) = if a.id < sh.id { (a, sh) } else { (sh, a) };
                if !self.filter.should_collide(
                    a.id,
                    a.owner,
                    a.data().user_data,
                    c.id,
                    c.owner,
                    c.data().user_data,
                ) {
                    return;
                }
                if let Some(effects) = &mut effects {
                    match self
                        .s
                        .passage
                        .suppresses(self.s, sh, self.s.by_index(id.index))
                    {
                        Ok(false) => {}
                        Ok(true) => {
                            if !self.s.passage.ignores(sh.id, b.id) {
                                effects.passed.push((sh.id, id));
                            }
                            return;
                        }
                        Err(e) => {
                            error = Some(e);
                            return;
                        }
                    }
                }
                if target.flags != 0 {
                    return;
                }
                let budget =
                    penetration_budget(&da.shape, frame.shape(dc), self.s.config.linear_slop);
                // Merge both substep grids without folding full-turn rotations.
                let mut t0 = push.map_or(0., |h| h.time);
                let mut prev = push.map_or((Vec3::ZERO, Quat::IDENTITY), |h| h.motion);
                let mut i = 1;
                let mut j = 1;
                let sample_target = |index, t| {
                    if let Some((cut, final_state)) = stopped
                        && t >= cut
                    {
                        return (final_state.delta_pos, final_state.delta_rot);
                    }
                    sample_path(target_path, index, t, target.delta_pos, target.delta_rot)
                };
                let mut cut = stopped.map_or(1., |x| x.0);
                if cut <= t0 {
                    cut = 1.;
                }
                let mut other_prev = (Vec3::ZERO, Quat::IDENTITY);
                if push.is_some() && t0 < 1. {
                    while j < target_path.len() && j as f32 / target_path.len() as f32 <= t0 {
                        j += 1;
                    }
                    other_prev = sample_target(j, t0);
                }
                let mut grid = ::core::iter::from_fn(move || {
                    if i > path.len().max(1) || j > target_path.len().max(1) {
                        return None;
                    }
                    let a_end = i as f32 / path.len().max(1) as f32;
                    let b_end = j as f32 / target_path.len().max(1) as f32;
                    let t1 = min_f32(cut, min_f32(a_end, b_end));
                    if t1 == cut {
                        cut = 1.;
                    }
                    let pose = if let Some(h) = push {
                        (
                            h.motion.0 + h.carry * ((t1 - h.time) / (1. - h.time)),
                            h.motion.1,
                        )
                    } else {
                        sample_path(path, i, t1, d, v.delta_rot)
                    };
                    let other = sample_target(j, t1);
                    if t1 == a_end {
                        i += 1;
                    }
                    if t1 == b_end {
                        j += 1;
                    }
                    Some((t1, pose, other))
                });
                // For smooth supporting terrain, certify the entire sampled
                // path against the existing penetration budget in one query.
                if !bullet
                    && !ordered
                    && !b.motion.enhanced_edges
                    && s.body_type() == BodyType::Static
                    && !path.is_empty()
                    && arm == Vec3::ZERO
                    && tb.q == Quat::IDENTITY
                    && let Shape3d::Box(cube) = da.shape.baked()
                    && let Shape3d::TriMesh(mesh) = frame.shape(dc).baked()
                    && smooth_support_within_budget(
                        mesh,
                        swept.bounds,
                        ta,
                        tb.p,
                        cube.half_extents,
                        path,
                        budget,
                        mode,
                    )
                {
                    return;
                }
                // Retain the ordered packet neighborhood across substeps.
                let mut mesh_context = None;
                let mut prior: Option<Sample> = None;
                while t0 < 1. && t0 <= fraction {
                    let Some(sample @ (t1, pose, other_pose)) = grid.next() else {
                        break;
                    };
                    let (p, q) = prev;
                    let (tp, tq) = other_prev;
                    prev = pose;
                    other_prev = other_pose;
                    let (end, rot) = prev;
                    let (te, tr) = other_prev;
                    let target_rotation = turn(tq, tr);
                    let rotation = turn(q, rot);
                    // A centered sphere's spin changes its pose but not its support.
                    let sweep_spin = |shape: &Shape3d, arm: Vec3, spin: Vec3| {
                        if sphere_at_pivot(shape, arm) {
                            Vec3::ZERO
                        } else {
                            spin
                        }
                    };
                    let target_spin = sweep_spin(frame.shape(dc), target_arm, target_rotation);
                    let angular = sweep_spin(&da.shape, arm, rotation);
                    let arm0 = q.rotate(arm);
                    let start = Transform3 {
                        p: ta.p + p + (arm0 - arm),
                        q: q * ta.q,
                    };
                    let relative = end - p - (te - tp);
                    let target_arm0 = tq.rotate(target_arm);
                    let other = Transform3 {
                        p: tb.p + tp + (target_arm0 - target_arm),
                        q: tq * tb.q,
                    };
                    let bound = min_f32(1., ((fraction - t0) / (t1 - t0)).next_up());
                    let mut prior_touching = PriorTouching::Uncomputed;
                    let accepted = ::core::cell::Cell::new(bound);
                    let mut accept = |mut hit: SweepContact,
                                      effects: Option<&mut SerialEffects>,
                                      mut edge: Option<ShapeCastHit3d>,
                                      candidates: Option<
                        &mut geom::trimesh::MeshCandidateCache3d,
                    >| {
                        // Suppress only the starting face of the retained interval.
                        if push.is_some_and(|h| {
                            h.key == (id, sh.id, hit.subshape)
                                && (hit.initial_overlap || hit.fraction <= f32::EPSILON)
                                && h.normal.dot(-hit.normal) > 0.999
                        }) {
                            return;
                        }
                        // Test this primitive at the preceding grid pose. A
                        // mesh has arbitrarily many simultaneous contacts and
                        // traversal order says nothing about their continuity.
                        let continuing = hit.initial_overlap
                            && (hit.separation < -budget
                                || (!bullet && s.body_type() != BodyType::Dynamic))
                            && prior.is_some_and(|(_, a, b)| {
                                let pose = |base: Transform3, arm: Vec3, (p, q): Pose| Transform3 {
                                    p: base.p + p + (q.rotate(arm) - arm),
                                    q: q * base.q,
                                };
                                prior_touching.contains(hit.subshape, |emit| {
                                    geom::sweep::visit_cast_hits_3d(
                                        &da.shape,
                                        pose(ta, arm, a),
                                        Vec3::ZERO,
                                        Vec3::ZERO,
                                        frame.shape(dc),
                                        pose(tb, target_arm, b),
                                        0.,
                                        1,
                                        mode,
                                        emit,
                                    )
                                })
                            });
                        // A new deep overlap at a grid boundary means the prior
                        // arc did not return its entry. Retain its start without
                        // synthesizing an impulse at the penetrated endpoint.
                        let rewind: Option<Sample> = prior.filter(|_| {
                            hit.initial_overlap && !continuing && hit.separation < -budget
                        });
                        hit.capped |= rewind.is_some();
                        let mut r = arm0 + (hit.witness_query - start.p - relative * hit.fraction);
                        let mut target_lever = hit.witness_target - other.p + target_arm0;
                        let mut toi = t0 + (t1 - t0) * hit.fraction;
                        let at = |u| {
                            (
                                (p + (end - p) * u, rotate_by(q, rotation, u)),
                                (tp + (te - tp) * u, rotate_by(tq, target_rotation, u)),
                            )
                        };
                        // A cap certifies only the last safe pose, never extra travel.
                        let (advance, support_arm) = {
                            let (a_hit, b_hit) = at(hit.fraction);
                            let support =
                                |shape: &Shape3d, arm: Vec3, base: Quat, delta: Quat, lever| {
                                    match shape.baked() {
                                        Shape3d::Sphere(s) => {
                                            delta.rotate(arm + base.rotate(s.center))
                                        }
                                        _ => lever,
                                    }
                                };
                            let ra = support(&da.shape, arm, ta.q, a_hit.1, r);
                            let mut rb =
                                support(frame.shape(dc), target_arm, tb.q, b_hit.1, target_lever);
                            let u = if rewind.is_some()
                                || (hit.capped && bullet && s.body_type() != BodyType::Dynamic)
                            {
                                hit.fraction
                            } else {
                                // Against an infinite HalfSpace every corner sees the plane,
                                // and `half_space_entry` advances past a lifting/grazing start.
                                // Against finite flat targets (`Box`, `TriMesh`, `HeightField`),
                                // only track full support height when the witness `ra` itself
                                // is approaching (`dot < 0`); a grazing/pivoting witness at
                                // `sep = +1e-6` must behave continuously with `sep = -1e-6`
                                // rather than pinning rotation at `t ~ 0`.
                                let plane_query = (matches!(
                                    dc.shape.baked(),
                                    Shape3d::HalfSpace(_)
                                        | Shape3d::Box(_)
                                        | Shape3d::TriMesh(_)
                                        | Shape3d::HeightField(_)
                                ) && target_spin == Vec3::ZERO
                                    && (matches!(dc.shape.baked(), Shape3d::HalfSpace(_))
                                        || hit.normal.dot(relative + angular.cross(ra)) < 0.))
                                    .then_some(Support {
                                        shape: &da.shape,
                                        arm,
                                        base: ta.q,
                                    });
                                // Stage 1 (Core Gate): non-bullet InitialOverlap uses Box2D v3's
                                // `0.25 * min_width` core tolerance to skip benign TGS Soft
                                // resting/rolling compression while still catching core-crossing
                                // violent, thin-wall, or high-spin impacts.
                                if hit.initial_overlap
                                    && (t0 == 0. || continuing)
                                    && !bullet
                                    && s.body_type() != BodyType::Dynamic
                                {
                                    let core_budget = initial_overlap_budget(
                                        &da.shape,
                                        frame.shape(dc),
                                        budget,
                                        -hit.separation,
                                    );
                                    // This certifies only the starting normal. A later arc
                                    // can leave an edge and re-enter on a different face.
                                    if core_budget > budget
                                        && fraction_plus_slop(
                                            (toi, a_hit, b_hit),
                                            ::core::iter::once(sample).chain(grid.clone()),
                                            hit.normal,
                                            ra,
                                            rb,
                                            plane_query,
                                            core_budget,
                                        ) >= 1.
                                    {
                                        return;
                                    }
                                }
                                // Stage 2 (Skin Resolve): once CCD engages, resolve cleanly at
                                // `linear_slop` so thin walls and violent impacts clamp tightly.
                                let allow = fraction_plus_slop(
                                    (toi, a_hit, b_hit),
                                    ::core::iter::once(sample).chain(grid.clone()),
                                    hit.normal,
                                    ra,
                                    rb,
                                    plane_query,
                                    budget,
                                );
                                if allow >= 1. {
                                    return;
                                }
                                // On a finite target, if this witness `ra` itself never crosses
                                // `budget` and even the full convex support stays safe through
                                // the end of this substep (`allow > t1`), do not pin rotation
                                // at `toi` on a grazing pivot; let the later substep sweep
                                // discover the actual entering corner and its true lever.
                                if plane_query.is_some()
                                    && !matches!(dc.shape.baked(), Shape3d::HalfSpace(_))
                                    && allow > t1
                                    && fraction_plus_slop(
                                        (toi, a_hit, b_hit),
                                        ::core::iter::once(sample).chain(grid.clone()),
                                        hit.normal,
                                        ra,
                                        rb,
                                        None,
                                        budget,
                                    ) >= 1.
                                {
                                    return;
                                }
                                if !hit.capped
                                    && hit.fraction == 0.
                                    && angular != Vec3::ZERO
                                    && s.body_type() == BodyType::Static
                                    && matches!(dc.shape.baked(), Shape3d::HalfSpace(_))
                                    && hit.normal.dot(relative + angular.cross(ra)) >= 0.
                                    && let Some(mut query) = plane_query
                                {
                                    query.arm = arm0;
                                    query.base = start.q;
                                    let Some(entry) = half_space_entry(
                                        query,
                                        start,
                                        relative,
                                        angular,
                                        frame.shape(dc),
                                        other,
                                        hit.normal,
                                        hit.separation,
                                        bound,
                                        mode,
                                    ) else {
                                        return;
                                    };
                                    hit.fraction = entry.fraction;
                                    hit.witness_query = entry.witness_query;
                                    hit.witness_target = entry.witness_target;
                                    hit.separation = entry.separation;
                                    hit.normal = entry.contact_normal;
                                    hit.initial_overlap = false;
                                    edge = Some(entry);
                                    toi = t0 + (t1 - t0) * hit.fraction;
                                    r = arm0
                                        + (hit.witness_query - start.p - relative * hit.fraction);
                                    target_lever = hit.witness_target - other.p + target_arm0;
                                    rb = target_lever;
                                    hit.fraction
                                } else if hit.capped {
                                    hit.fraction
                                } else {
                                    // Step just inside the skin to retain the discrete pair.
                                    let speed = relative.length()
                                        + angular.length() * ra.length()
                                        + target_spin.length() * rb.length();
                                    let extra = min_f32(
                                        (allow - toi) / (t1 - t0),
                                        32. * f32::EPSILON / speed,
                                    );
                                    min_f32(1., hit.fraction + extra)
                                }
                            };
                            (u, rb)
                        };
                        if let Some(edge) = edge
                            && s.body_type() == BodyType::Static
                            && !hit.capped
                        {
                            let delta = rotate_by(Quat::IDENTITY, angular, hit.fraction);
                            let at = Transform3 {
                                p: start.p + relative * hit.fraction + (delta.rotate(arm0) - arm0),
                                q: delta * start.q,
                            };
                            let decisions = effects
                                .as_ref()
                                .and_then(|e| e.hooks.as_ref())
                                .map(|(h, c)| (*h, &**c));
                            if self.hidden_seam(
                                id, at, sh, other, origin, relative, edge, decisions, candidates,
                            ) {
                                return;
                            }
                        }
                        let time = rewind.map_or(t0 + (t1 - t0) * advance, |x| x.0);
                        let first = a.id == id;
                        let side = usize::from(first);
                        let primitive = hit.subshape;
                        let mut ids = [a.data().material_id, c.data().material_id];
                        ids[side] = subshape_material(dc, primitive);
                        let mut material = match SolverContact3d::from_slots(
                            a,
                            c,
                            if first { -hit.normal } else { hit.normal },
                            hit.separation,
                            ids,
                            &self.s.materials,
                            self.combiners,
                        ) {
                            Ok(c) => c,
                            Err(e) => {
                                error = Some(e);
                                return;
                            }
                        };
                        material.positions[0] = origin.offset(
                            hit.witness_query
                                + (hit.witness_target - hit.witness_query) * 0.5
                                + (te - tp) * hit.fraction,
                        );
                        material.subshapes[0][side] = contact_subshape(&dc.shape, primitive);
                        if let Some((h, cache)) = effects.and_then(|e| e.hooks.as_mut())
                            && hooks::accepts(*h, a.data(), c.data())
                        {
                            let patch = sweep_patch(cache, &material, &dc.shape, primitive);
                            material = match cache.apply_immediate(
                                *h,
                                material,
                                patch,
                                self.s.passage.get(material.shapes),
                            ) {
                                Ok(edit) => edit,
                                Err(e) => {
                                    error = Some(e);
                                    return;
                                }
                            };
                            if !material.solves() {
                                if !hit.capped
                                    && !hit.initial_overlap
                                    && (!material.geometry_edited() || material.separation <= 0.)
                                    && let Some(event) = material.sensor_event()
                                {
                                    let leg = if push.is_some() {
                                        SensorLeg::Slide(b.id)
                                    } else {
                                        SensorLeg::Initial
                                    };
                                    cache.swept_sensors.push((toi, event, leg));
                                }
                                return;
                            }
                        }
                        let scale = if first {
                            material.mass_scale
                        } else {
                            material.mass_scale.reversed()
                        };
                        let key = (id, sh.id, hit.subshape);
                        if time < fraction
                            || (time == fraction
                                && best.as_ref().is_none_or(|old: &SweepHit| key < old.key))
                        {
                            fraction = time;
                            accepted.set(time);
                            let (motion, target_motion) =
                                rewind.map_or_else(|| at(advance), |x| (x.1, x.2));
                            // A prescribed target keeps moving. Sweep the remaining
                            // tangent too, so a support cannot pin an otherwise free body.
                            let mut target_carry = Vec3::ZERO;
                            // A capped rotation must stop. Translation tangent to a
                            // separating face of a fixed convex box remains safe.
                            let planar_cap = rewind.is_none()
                                && hit.capped
                                && !bullet
                                && s.body_type() == BodyType::Static
                                && matches!(
                                    dc.shape.baked(),
                                    Shape3d::Box(_) | Shape3d::HalfSpace(_)
                                )
                                && {
                                    let n = tb.q.inv_rotate(hit.normal).abs();
                                    max_f32(n.x, max_f32(n.y, n.z)) > 1. - 4. * f32::EPSILON
                                };
                            let target_end = stopped
                                .map_or((target.delta_pos, target.delta_rot), |(_, f)| {
                                    (f.delta_pos, f.delta_rot)
                                });
                            let prescribed = s.body_type() != BodyType::Dynamic;
                            let carry =
                                if prescribed && (!hit.capped || planar_cap) && push.is_none() {
                                    let remaining = target_end.0 - target_motion.0
                                        + (target_end.1 * target_motion.1.conjugate())
                                            .rotate(support_arm)
                                        - support_arm;
                                    let free = d - motion.0;
                                    let axis = mask(hit.normal, slot.locked_axes().0);
                                    let weight = hit.normal.dot(axis);
                                    if weight > 0. {
                                        free + axis
                                            * (max_f32(0., hit.normal.dot(remaining - free))
                                                / weight)
                                    } else {
                                        free
                                    }
                                } else if s.body_type() == BodyType::Dynamic
                                    && !hit.capped
                                    && push.is_none()
                                    && hit.normal.dot(motion.0 - target_motion.0).abs() <= budget
                                {
                                    // Continuing/tangential dynamic contact (|n · Δp| <= budget):
                                    // free targets (`version == 0`) split excess by inverse mass;
                                    // already-clamped targets (`version != 0`) are immovable
                                    // (`mb = 0`, matching `commit_hit`) at `target_end` so grazing
                                    // carries without pinning while normal slams stop at TOI.
                                    let n = hit.normal;
                                    let ma = mask(
                                        n * (b.inv_mass * scale.inv_mass[0]),
                                        slot.locked_axes().0,
                                    );
                                    let mb = if version == 0 {
                                        mask(
                                            n * (self.s.sim(s).inv_mass * scale.inv_mass[1]),
                                            s.locked_axes().0,
                                        )
                                    } else {
                                        Vec3::ZERO
                                    };
                                    let mass = n.dot(ma + mb);
                                    let free = d - motion.0;
                                    let other = if version == 0 {
                                        target.delta_pos - target_motion.0
                                    } else {
                                        target_end.0 - target_motion.0
                                            + (target_end.1 * target_motion.1.conjugate())
                                                .rotate(support_arm)
                                            - support_arm
                                    };
                                    let excess = max_f32(0., n.dot(other - free));
                                    if mass > 0. {
                                        if version == 0 {
                                            target_carry = other - mb * (excess / mass);
                                        }
                                        free + ma * (excess / mass)
                                    } else {
                                        Vec3::ZERO
                                    }
                                } else {
                                    Vec3::ZERO
                                };
                            best = Some(SweepHit {
                                report_solved: material.report_solved,
                                target_version: version,
                                #[cfg(feature = "articulation")]
                                link: None,
                                key,
                                time,
                                capped: hit.capped,
                                carry,
                                motion,
                                target_motion,
                                target_carry,
                                target_lever,
                                lever: r,
                                scale,
                                surface_velocity: {
                                    let (velocity, _) = match material.surface_at(
                                        b.position.to_dvec3(),
                                        b.rotation.rotate(b.center) + motion.0 + r,
                                    ) {
                                        Ok(value) => value,
                                        Err(e) => {
                                            error = Some(e);
                                            return;
                                        }
                                    };
                                    if first { velocity } else { -velocity }
                                },
                                bounce: material.restitution,
                                friction: material.friction,
                                tangent_speed: if a.id == id {
                                    material.tangent_velocity
                                } else {
                                    flush_subnormal_f32(-material.tangent_velocity)
                                },
                                normal: if first {
                                    material.normal
                                } else {
                                    -material.normal
                                },
                            });
                        }
                    };
                    let face = if !ordered && angular == Vec3::ZERO && target_spin == Vec3::ZERO {
                        face_cast(
                            &da.shape,
                            start,
                            relative,
                            frame.shape(dc),
                            other,
                            bound,
                            !bullet && s.body_type() == BodyType::Static,
                        )
                    } else {
                        None
                    };
                    if let Some(face) = face {
                        if let Some(hit) = face {
                            let at = Transform3 {
                                p: start.p + relative * hit.fraction,
                                ..start
                            };
                            let mut patch = Manifold3d {
                                normal: -hit.normal,
                                point_count: 1,
                                ..Default::default()
                            };
                            patch.points[0].local_anchor_a =
                                at.q.inv_rotate(hit.witness_query - at.p);
                            patch.points[0].local_anchor_b =
                                other.q.inv_rotate(hit.witness_target - other.p);
                            if s.body_type() != BodyType::Static
                                || !ShapeCastHit3d::from_manifold(
                                    &patch,
                                    0,
                                    at,
                                    other,
                                    hit.subshape,
                                )
                                .is_some_and(|edge| {
                                    self.hidden_seam(
                                        id, at, sh, other, origin, relative, edge, None, None,
                                    )
                                })
                            {
                                accept(hit, None, None, None);
                            }
                        }
                    } else {
                        let enhanced = b.motion.enhanced_edges;
                        let mut visit = |hit: ShapeCastHit3d,
                                         candidates: Option<
                            &mut geom::trimesh::MeshCandidateCache3d,
                        >| {
                            if !matches!(
                                hit.status,
                                ShapeCastStatus::Hit
                                    | ShapeCastStatus::IterationCap
                                    | ShapeCastStatus::InitialOverlap
                            ) {
                                return;
                            }

                            // A deep start with unrepresentable relative speed
                            // cannot produce a finite response (locked axes in
                            // particular can have zero effective normal mass).
                            if hit.status == ShapeCastStatus::InitialOverlap
                                && hit.separation < -budget
                                && !relative.length_squared().is_finite()
                            {
                                return;
                            }
                            accept(
                                SweepContact {
                                    capped: hit.status == ShapeCastStatus::IterationCap,
                                    initial_overlap: hit.status == ShapeCastStatus::InitialOverlap,
                                    fraction: hit.fraction,
                                    normal: hit.contact_normal,
                                    witness_query: hit.witness_query,
                                    witness_target: hit.witness_target,
                                    separation: hit.separation,
                                    subshape: hit.subshape,
                                },
                                effects.as_deref_mut(),
                                Some(hit),
                                candidates,
                            );
                        };
                        if let Shape3d::TriMesh(mesh) = frame.shape(dc).baked()
                            && s.body_type() == BodyType::Static
                        {
                            // On the final arc the remaining motion of every box
                            // point bounds any possible closing distance. Below
                            // the existing slop budget even a hit at u=0 cannot
                            // clamp this path. Keep the initial interval intact.
                            if !bullet
                                && t0 > 0.
                                && t1 == 1.
                                && let Shape3d::Box(cube) = da.shape.baked()
                            {
                                let radius = cube.half_extents.length() + arm0.length();
                                let angle = angular.length();
                                let travel = relative.length() + radius * angle;
                                let roundoff = 64. * f32::EPSILON * (1. + radius + travel);
                                if angle < 0.25 && travel + roundoff < budget {
                                    break;
                                }
                            }
                            let context = mesh_context
                                .get_or_insert_with(geom::sweep::MeshSweepContext::default);
                            let options = ShapeQueryOptions3d {
                                active_edge_movement_direction: (enhanced
                                    && (angular == Vec3::ZERO || arm0 == Vec3::ZERO))
                                    .then_some(relative),
                                ..Default::default()
                            };
                            // Mesh triangles can change between substeps. A new
                            // overlap must be examined even at a grid boundary.
                            if !ordered
                                && !enhanced
                                && t0 == 0.
                                && t1 == 1.
                                && arm0 == Vec3::ZERO
                                && angular != Vec3::ZERO
                                && let Shape3d::Box(cube) = da.shape.baked()
                            {
                                context.visit_closest_box(
                                    *cube,
                                    start,
                                    relative,
                                    angular,
                                    mesh,
                                    other,
                                    bound,
                                    mode,
                                    |hit, candidates| {
                                        visit(hit, candidates);
                                        accepted.get()
                                    },
                                );
                            } else {
                                context.visit(
                                    &da.shape, start, relative, angular, arm0, mesh, other, bound,
                                    options, mode, visit,
                                );
                            }
                        } else if enhanced
                            && target_spin == Vec3::ZERO
                            && (angular == Vec3::ZERO || arm0 == Vec3::ZERO)
                        {
                            let options = ShapeQueryOptions3d {
                                active_edge_movement_direction: Some(relative),
                                ..Default::default()
                            };
                            geom::sweep::visit_cast_hits_3d_with_options(
                                &da.shape,
                                start,
                                relative,
                                angular,
                                frame.shape(dc),
                                other,
                                bound,
                                128,
                                options,
                                mode,
                                |hit| visit(hit, None),
                            );
                        } else {
                            geom::visit_pivot_hits_3d(
                                &da.shape,
                                start,
                                relative,
                                angular,
                                arm0,
                                frame.shape(dc),
                                other,
                                target_spin,
                                target_arm0,
                                bound,
                                mode,
                                |hit| visit(hit, None),
                            );
                        }
                    }
                    prior = Some((t0, (p, q), (tp, tq)));
                    t0 = t1;
                }
            };
            if sweep_static || check_passage {
                for plane in &self.s.ids.planes {
                    test(plane.index, None)
                }
                // A force integrated after the wake prepass can drive a bullet
                // or a kinematically carried body into a still-parked dynamic
                // target. It is never a static wall.
                if sweep_dynamics {
                    self.sleeping
                        .query_shapes(&self.s.shapes, area, da.filter, mode, |i| test(i, None));
                }
                self.static_tree
                    .query_aabb_with(area, da.filter, mode, |i| test(i, None));
            }
            if sweep_dynamics
                || self
                    .moving
                    .moving_kinematic_bounds
                    .is_some_and(|a| a.intersects(area))
            {
                self.moving.visit(
                    (self.awake, &self.s.shapes),
                    area,
                    da.filter,
                    mode,
                    sweep_dynamics,
                    |i, travel| {
                        if i != id.index {
                            test(i, Some(travel));
                        }
                    },
                );
            }
            if sweep_static || check_passage {
                self.s
                    .chunks
                    .visit(area, da.filter, mode, |i| test(i, None));
            }
            #[cfg(feature = "articulation")]
            if bullet
                && self.s.config.enable_dynamic_ccd
                && push.is_none()
                && !self.s.trees.is_empty()
            {
                self.s
                    .trees
                    .ccd_link_sweeps(area, |link, sid, desc, target_path| {
                        let owner = link.0.body();
                        let rigid = (id, b.id, da.user_data);
                        let target = (sid, owner, desc.user_data);
                        let (a, c) = if id <= sid {
                            (rigid, target)
                        } else {
                            (target, rigid)
                        };
                        if !da.filter.matches(desc.filter)
                            || !self.filter.should_collide(a.0, a.1, a.2, c.0, c.1, c.2)
                        {
                            return Ok(());
                        }
                        // Merge the two substep grids. Shortest-arc interpolation
                        // is valid within a solver increment, not across a full turn.
                        let (mut i, mut j) = (1, 1);
                        let mut t = 0.;
                        let mut prev = (Vec3::ZERO, Quat::IDENTITY);
                        let tree_origin = target_path.origin();
                        let mut pivot = target_path.at(0.)?;
                        while i <= path.len().max(1) && j <= target_path.len() && t < fraction {
                            let a_end = i as f32 / path.len().max(1) as f32;
                            let b_end = j as f32 / target_path.len() as f32;
                            let mut next = min_f32(a_end, b_end);
                            if let Some(stop) = target_path.stop()
                                && stop > t
                            {
                                next = min_f32(next, stop);
                            }
                            let (p, q) = sample_path(path, i, next, d, v.delta_rot);
                            let target_end = target_path.at(next)?;
                            let target_spin = turn(pivot.q, target_end.q);
                            let r = prev.1.rotate(arm);
                            let spin = turn(prev.1, q);
                            let start = Transform3 {
                                p: ta.p + prev.0 + (r - arm),
                                q: prev.1 * ta.q,
                            };
                            let target_step = target_end.p - pivot.p;
                            let relative = (p - prev.0) - target_step;

                            let target_arm = pivot.q.rotate(desc.local_transform.p);
                            let other = Transform3 {
                                p: baryx_foundation::math::compensated_offset2_3d(
                                    tree_origin,
                                    pivot.p,
                                    target_arm,
                                    origin,
                                )
                                .sub_to_f32(DVec3::ZERO),
                                q: pivot.q * desc.local_transform.q,
                            };
                            let mut result = None;
                            geom::visit_pivot_hits_3d(
                                &da.shape,
                                start,
                                relative,
                                spin,
                                r,
                                &desc.shape,
                                other,
                                target_spin,
                                target_arm,
                                min_f32(1., (fraction - t) / (next - t)),
                                mode,
                                |h| {
                                    if matches!(
                                        h.status,
                                        ShapeCastStatus::Hit | ShapeCastStatus::IterationCap
                                    ) {
                                        result = Some(h);
                                    }
                                },
                            );
                            if let Some(h) = result {
                                let time = t + (next - t) * h.fraction;
                                let key = (id, sid, h.subshape);
                                if time < fraction
                                    || (time == fraction
                                        && best.as_ref().is_none_or(|old| key < old.key))
                                {
                                    let normal = -h.contact_normal;
                                    let rigid_first = id <= sid;
                                    let descs = if rigid_first { [da, desc] } else { [desc, da] };
                                    let mut edit = SolverContact3d::from_descriptors(
                                        [id.min(sid), id.max(sid)],
                                        if rigid_first {
                                            [b.id, owner]
                                        } else {
                                            [owner, b.id]
                                        },
                                        descs,
                                        descs.map(|d| sqrt_f32(d.friction)),
                                        if rigid_first { normal } else { -normal },
                                        h.separation,
                                        descs.map(|d| d.material_id),
                                        &self.s.materials,
                                        self.combiners,
                                    )?;
                                    // Cast witnesses are in the translating pivot frame.
                                    let contact = h.witness_query
                                        + (h.witness_target - h.witness_query) * 0.5;
                                    let world_contact = contact + target_step * h.fraction;
                                    edit.positions[0] = origin.offset(world_contact);
                                    edit.articulation_links = if rigid_first {
                                        [None, Some(link)]
                                    } else {
                                        [Some(link), None]
                                    };
                                    if let Some((hook, cache)) =
                                        effects.as_mut().and_then(|x| x.hooks.as_mut())
                                        && hooks::accepts(*hook, da, desc)
                                    {
                                        edit = cache.apply_immediate(
                                            *hook,
                                            edit,
                                            0,
                                            self.s.passage.get(edit.shapes),
                                        )?;
                                        if h.status == ShapeCastStatus::Hit
                                            && (!edit.geometry_edited() || edit.separation <= 0.)
                                            && let Some(event) = edit.sensor_event()
                                        {
                                            cache.swept_sensors.push((
                                                time,
                                                event,
                                                SensorLeg::Initial,
                                            ));
                                        }
                                    }
                                    let hit_tangent_speed = if rigid_first {
                                        edit.tangent_velocity
                                    } else {
                                        flush_subnormal_f32(-edit.tangent_velocity)
                                    };
                                    if edit.solves() {
                                        fraction = time;
                                        let motion = (
                                            prev.0 + (p - prev.0) * h.fraction,
                                            rotate_by(prev.1, spin, h.fraction),
                                        );
                                        let lever = arm + (world_contact - ta.p - motion.0);
                                        let impact = target_path.at(time)?;
                                        let impact_rel =
                                            baryx_foundation::math::compensated_offset2_3d(
                                                tree_origin,
                                                impact.p,
                                                Vec3::ZERO,
                                                origin,
                                            );
                                        let (velocity, _) = edit.surface_at(
                                            b.position.to_dvec3(),
                                            b.rotation.rotate(b.center) + motion.0 + lever,
                                        )?;
                                        best = Some(SweepHit {
                                            time,
                                            key,
                                            motion,
                                            normal: if rigid_first {
                                                edit.normal
                                            } else {
                                                -edit.normal
                                            },
                                            report_solved: edit.report_solved,
                                            link: Some(link),
                                            target_version: self.tree_versions
                                                [self.s.trees.index(link.0)?],
                                            capped: h.status == ShapeCastStatus::IterationCap,
                                            lever,
                                            carry: Vec3::ZERO,
                                            target_motion: (
                                                impact_rel.sub_to_f32(DVec3::ZERO),
                                                impact.q,
                                            ),
                                            target_carry: Vec3::ZERO,
                                            target_lever: (DVec3::from(world_contact) - impact_rel)
                                                .sub_to_f32(DVec3::ZERO),
                                            bounce: edit.restitution,
                                            friction: edit.friction,
                                            scale: if rigid_first {
                                                edit.mass_scale
                                            } else {
                                                edit.mass_scale.reversed()
                                            },
                                            surface_velocity: if rigid_first {
                                                velocity
                                            } else {
                                                -velocity
                                            },
                                            tangent_speed: hit_tangent_speed,
                                        });
                                    }
                                }
                            }
                            prev = (p, q);
                            pivot = target_end;
                            t = next;
                            i += usize::from(next == a_end);
                            j += usize::from(next == b_end);
                        }
                        Ok(())
                    })?;
            }
        }
        error.map_or(Ok(best), Err)
    }
}

pub(super) struct SweepContact {
    capped: bool,
    initial_overlap: bool,
    pub(super) fraction: f32,
    pub(super) normal: Vec3,
    witness_query: Vec3,
    witness_target: Vec3,
    separation: f32,
    subshape: u32,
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

fn face_cast(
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
