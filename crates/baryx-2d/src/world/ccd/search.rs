//! Candidate casts, frozen-target recasts and impact selection.
use super::swept::{Support, fraction_plus_slop};
use super::*;
fn span(
    start: f32,
    end: f32,
    from: Vec2,
    to: Vec2,
    turn: f32,
    final_turn: f32,
    t: f32,
) -> (Motion, f32) {
    let parked = t >= end;
    let u = if parked {
        1.
    } else {
        (t - start) / (end - start)
    };
    let travelled = if parked { to } else { from + (to - from) * u };
    let angle = if parked {
        final_turn
    } else {
        turn + (final_turn - turn) * u
    };
    (
        Motion {
            travelled,
            rotation: Rot2::from_radians(angle),
            delta: to - travelled,
            angle: final_turn - angle,
            elapsed: t,
            last: None,
        },
        if parked { 1. } else { end },
    )
}
fn fixture_relative_to_fixture(target: WidePosition2d, query: WidePosition2d) -> DVec2 {
    target.relative(query)
}

// The geometry cast requires a convex query. Reverse only the geometric
// frame, then transport the witnesses back into the original target frame.
#[allow(clippy::too_many_arguments)]
fn cast_pair_symmetric(
    a: &ValidatedShape2d,
    start: Transform2,
    arm: Vec2,
    d: Vec2,
    angle: f32,
    b: &ValidatedShape2d,
    relative: DVec2,
    q: Rot2,
    other_arm: Vec2,
    other_angle: f32,
    end: f32,
    iterations: u32,
) -> Option<ShapeCastHit2d> {
    if !matches!(
        a.primitive(),
        Shape2d::Segment(_) | Shape2d::ChainSegment(_)
    ) {
        return baryx_geom2d::cast_validated_relative_2d(
            a,
            start,
            arm,
            d,
            angle,
            b,
            relative,
            q,
            other_arm,
            other_angle,
            end,
            iterations,
        );
    }
    let other = Transform2 {
        p: relative.offset(start.p).sub_to_f32(DVec2::ZERO),
        q,
    };
    let mut hit = baryx_geom2d::cast_validated_relative_2d(
        b,
        other,
        other_arm,
        -d,
        other_angle,
        a,
        -relative,
        start.q,
        arm,
        angle,
        end,
        iterations,
    )?;
    let shift = d * hit.fraction;
    (hit.witness_query, hit.witness_target) =
        (hit.witness_target + shift, hit.witness_query + shift);
    hit.contact_normal = -hit.contact_normal;
    hit.surface_normal = -hit.surface_normal;
    Some(hit)
}

// A long rotating arm can exhaust the speed-bound iterations near its pivot.
// Restart in chronological order from exact fractions of the original motion.
// Only an interior restart can turn an initial overlap into evidence of transit.
fn sensor_fraction(cast: impl Fn(f32, f32) -> Option<ShapeCastHit2d>) -> Option<(f32, Vec2)> {
    use ShapeCastStatus2d::{Hit, InitialOverlap, IterationCap};
    let hit = cast(0., 1.)?;
    match hit.status {
        Hit => return Some((hit.fraction, hit.contact_normal)),
        IterationCap => (),
        _ => return None,
    }
    const PARTS: u32 = 32;
    const SPAN: f32 = 1. / PARTS as f32;
    for i in 0..PARTS {
        let start = i as f32 * SPAN;
        if let Some(hit) = cast(start, SPAN) {
            match hit.status {
                Hit => return Some((start + hit.fraction * SPAN, hit.contact_normal)),
                InitialOverlap if i > 0 => return Some((start, hit.contact_normal)),
                _ => (),
            }
        }
    }
    None
}

// Exact Peano chord-error cull of a moving body's bounding ball against a
// moving/rotating kinematic `Box2d` in the wall's local frame over `u in [0, 1]`.
// Guaranteed zero false negatives for arbitrary angle and relative translation.
#[inline]
pub(super) fn moving_disjoint_from_kinematic_box(
    leaf: &KinematicLeaf,
    half: Vec2,
    c_m0: Vec2,
    d_m: Vec2,
    r_m: f32,
    extra_pad: f32,
) -> bool {
    let v0 = c_m0 - leaf.body_center;
    let rel = d_m - leaf.delta;
    let v1 = v0 + rel;
    let p0 = leaf.start_pose.q.inv_rotate(v0) - leaf.local_offset;
    let p1 = leaf.end_pose.q.inv_rotate(v1) - leaf.local_offset;
    let r_max = max_f32(v0.length(), v1.length());
    let rel_len = rel.length();
    let abs_angle = abs_f32(leaf.signed_angle);
    let sagitta = 0.125 * (abs_angle * abs_angle * r_max + 2.0 * abs_angle * rel_len)
        + 16.0
            * f32::EPSILON
            * (1.0
                + r_max
                + rel_len
                + leaf.arm_len
                + c_m0.length()
                + leaf.body_center.length()
                + d_m.length()
                + leaf.delta.length());
    let pad = r_m + sagitta + extra_pad;
    let lo = p0.min(p1) - Vec2::splat(pad);
    let hi = p0.max(p1) + Vec2::splat(pad);
    if !lo.is_finite() || !hi.is_finite() {
        return false;
    }
    hi.x < -half.x || lo.x > half.x || hi.y < -half.y || lo.y > half.y
}

// In wall coordinates the COM follows R(-w t)(p + t d). A fixture point
// adds R((v-w)t)r. Bound each coordinate's departure from its chord by
// max |x''| / 8, then take the support envelope over the whole fixture.
// This also covers switching corners and off-centre compound fixtures.
fn clears_wall_face(
    leaf: &KinematicLeaf,
    half: Vec2,
    shape: &ShapeRecord2d,
    sweep: FixtureSweep,
    radius: f32,
    allowance: f32,
) -> bool {
    let wall = leaf.signed_angle;
    let spin = sweep.angle - wall;
    let p = sweep.pivot.p - leaf.body_center;
    let d = sweep.delta - leaf.delta;
    let dist = max_f32(p.length(), (p + d).length());
    let speed = d.length();
    let error = 0.125 * (wall * wall * dist + 2. * abs_f32(wall) * speed + spin * spin * radius)
        + 32.
            * f32::EPSILON
            * (1.
                + dist
                + speed
                + radius
                + leaf.arm_len
                + leaf.body_center.length()
                + sweep.pivot.p.length());
    let envelope = |q: Rot2, center: Vec2, body_q: Rot2| {
        let rotation = q.inv_mul(body_q);
        let position = q.inv_rotate(center) - leaf.local_offset + rotation.rotate(sweep.offset);
        baryx_geom2d::compute_validated_aabb_2d(
            &shape.shape,
            Transform2 {
                p: position,
                q: rotation,
            },
        )
    };
    let start = envelope(leaf.start_pose.q, p, sweep.pivot.q);
    let end = envelope(
        leaf.end_pose.q,
        p + d,
        Rot2::from_radians(sweep.angle) * sweep.pivot.q,
    );
    let area = start.union(end);
    let limit = half + Vec2::splat(error - allowance);
    area.min.x > limit.x || area.min.y > limit.y || area.max.x < -limit.x || area.max.y < -limit.y
}

impl<Pos: WorldPos2> storage::World2d<Pos> {
    // TOI screening also covers one-way walls and runs without a pair filter.
    pub(super) fn screen_moving_walls(&mut self, skin: f32) {
        let mut near = core::mem::take(&mut self.recasts.extra.near_kinematic);
        near.clear();
        near.resize(self.bodies.len(), false);
        let mut far = core::mem::take(&mut self.recasts.extra.carried.far);
        self.visit_moving_walls(skin, &mut far, false, |_, a, _| {
            near[self.shapes[a as usize].body_id.index as usize] = true;
        });
        self.recasts.extra.carried.far = far;
        self.recasts.extra.near_kinematic = near;
    }

    // Containment runs on the committed CCD paths, with the pair filter available.
    // Include the boundary layer only then. Keep long paths separate so a single
    // fast visitor cannot enlarge every wall and propagation query.
    pub(super) fn visit_moving_walls(
        &self,
        skin: f32,
        far: &mut Vec<usize>,
        containment: bool,
        mut visit: impl FnMut(&KinematicLeaf, u32, bool),
    ) {
        let reach = self.local_sweep_reach();
        far.clear();
        let mut neighbor_radius = 0.;
        for &id in &self.solver_scratch.dynamic_awake_bodies {
            let i = id as usize;
            if self.is_bullet(i) {
                continue;
            }
            if containment {
                neighbor_radius = max_f32(neighbor_radius, self.bodies[i].max_extent);
            }
            if self.tip_travel(i) > reach {
                far.push(i);
            }
        }
        for leaf in &self.recasts.extra.kinematic_leaves {
            if !leaf.moving
                || (containment && self.shapes[leaf.shape_id as usize].one_way.is_some())
            {
                continue;
            }
            let mut check = |a: u32| {
                let sa = &self.shapes[a as usize];
                let i = sa.body_id.index as usize;
                if sa.is_sensor
                    || (containment && sa.one_way.is_some())
                    || !is_dynamic_state(self.solver_scratch.body_to_encoded[i])
                    || self.is_bullet(i)
                    || !sa.filter.matches(leaf.filter)
                {
                    return;
                }
                let (st, travel) = self.motion(i);
                let center = self.bodies[i].world_center;
                let r = radius(sa.aabb, center);
                let pad = Vec2::splat(min_f32(travel, 2.) * r);
                let swept = Aabb2::new(
                    sa.aabb.min + st.delta_pos.min(Vec2::ZERO) - pad,
                    sa.aabb.max + st.delta_pos.max(Vec2::ZERO) + pad,
                );
                let can_reach = |margin: f32| {
                    let pad = Vec2::splat(margin);
                    Aabb2::new(swept.min - pad, swept.max + pad).intersects(leaf.swept_aabb)
                        && (Pos::DOUBLE
                            || leaf.box_half_extents.is_none_or(|half| {
                                !moving_disjoint_from_kinematic_box(
                                    leaf,
                                    half,
                                    center,
                                    st.delta_pos,
                                    r,
                                    margin,
                                )
                            }))
                };
                let direct = can_reach(0.);
                if direct || (containment && can_reach(self.bodies[i].max_extent)) {
                    visit(leaf, a, direct);
                }
            };
            let pad = Vec2::splat(reach + skin + neighbor_radius);
            let area = Aabb2::new(leaf.swept_aabb.min - pad, leaf.swept_aabb.max + pad);
            self.awake_bvh.committed().query_aabb_with(
                area,
                leaf.filter,
                self.config.simd_mode,
                &mut check,
            );
            for &i in far.iter() {
                let mut id = self.bodies[i].first_shape;
                while let Some(s) = self.shapes.get(id as usize) {
                    if s.alive {
                        check(id);
                    }
                    id = s.next_body_shape;
                }
            }
        }
    }

    // Other bullets may now strike a body that stopped short of its
    // predicted path. Recast just the unconsumed interval against its TOI pose.
    pub(super) fn recast_clamped(
        &self,
        index: usize,
        t: f32,
        opt: &SweepOptions<'_>,
        hits: &mut ImpactQueue,
        recasts: &mut ActiveRecasts,
    ) {
        let body = &self.bodies[index];
        let mut cursor = body.first_shape;
        while let Some(target) = self.shapes.get(cursor as usize) {
            let other = cursor;
            cursor = target.next_body_shape;
            let frozen = self.swept_pose(target);
            let frozen_bounds = baryx_geom2d::compute_validated_aabb_2d(&target.shape, frozen);
            let woken = core::mem::take(&mut recasts.woken);
            let mut recast = |id| {
                let moving = &self.shapes[id as usize];
                let i = moving.body_id.index as usize;
                let is_slide = matches!(self.sweep_segments[i], Segment::Slide(_));
                if i == index
                    || moving.is_sensor
                    || target.is_sensor
                    || !is_dynamic_state(self.solver_scratch.body_to_encoded[i])
                    || recasts.counts[i] > RECAST_BUDGET
                    || !(self.is_bullet(i) || self.is_bullet(index) || is_slide)
                {
                    return;
                }
                let path = self.remaining_motion(i, t);
                let sweep = path.fixture(id, self);
                if !frozen_bounds.intersects(bounds(
                    baryx_geom2d::compute_validated_aabb_2d(&moving.shape, sweep.start),
                    sweep.pivot.p,
                    path.delta,
                    abs_f32(path.angle),
                )) {
                    return;
                }
                if let Some(hit) = self.fixture_impact(sweep, other, opt, Some(recasts)) {
                    hits.push(hit);
                }
            };
            self.sweep_bvh.query_aabb_with(
                frozen_bounds,
                target.filter,
                self.config.simd_mode,
                |id| {
                    let i = self.shapes[id as usize].body_id.index as usize;
                    if self.sweep_segments[i] == Segment::Free {
                        recast(id);
                    }
                },
            );
            // Wakes occurred after the immutable sweep tree was built.
            for &i in &woken {
                if self.sweep_segments[i] != Segment::Free {
                    continue;
                }
                let mut fixture = self.bodies[i].first_shape;
                while let Some(shape) = self.shapes.get(fixture as usize) {
                    recast(fixture);
                    fixture = shape.next_body_shape;
                }
            }
            // Slides may leave their original swept boxes.
            for (id, slide) in self.slides.iter().enumerate() {
                // A new slide already queried the support's other fixtures.
                let support = self.shapes[slide.support as usize].body_id;
                if self.sweep_segments[slide.body] == Segment::Slide(id)
                    && slide.bounds.intersects(frozen_bounds)
                    && !(slide.start == t && support.index as usize == index)
                {
                    let mut fixture = self.bodies[slide.body].first_shape;
                    while let Some(shape) = self.shapes.get(fixture as usize) {
                        recast(fixture);
                        fixture = shape.next_body_shape;
                    }
                }
            }
            recasts.woken = woken;
        }
    }

    pub(super) fn is_bullet(&self, i: usize) -> bool {
        self.body_slots
            .get(i)
            .is_some_and(|slot| slot.flags() & body_flags::IS_BULLET != 0)
    }

    // Each dynamic body owns a disjoint set of trigger IDs. With only static
    // targets, one emitted hit per source also proves unique unordered keys.
    pub(super) fn independent_static_hit(&self, hit: &Impact) -> bool {
        !hit.rear
            && self
                .body_slots
                .get(self.shapes[hit.surface.index as usize].body_id.index as usize)
                .is_some_and(|s| s.body_type() == BodyType::Static)
    }

    pub(super) fn collect_impacts(
        &self,
        idx: usize,
        path: Motion,
        opt: &SweepOptions<'_>,
        mut emit: impl FnMut(Impact),
    ) {
        let body = self.bodies[idx];
        let mut cursor = body.first_shape;
        while let Some(moving) = self.shapes.get(cursor as usize) {
            let id = cursor;
            cursor = moving.next_body_shape;
            if !moving.alive {
                continue;
            }
            let sweep = path.fixture(id, self);
            let start_aabb = baryx_geom2d::compute_validated_aabb_2d(&moving.shape, sweep.start);
            let swept = bounds(start_aabb, sweep.pivot.p, path.delta, opt.angular_travel);

            let mut query = |other| {
                let candidate = &self.shapes[other as usize];
                if moving.is_sensor || candidate.is_sensor {
                    return;
                }
                if let Some(hit) = self.fixture_impact(sweep, other, opt, None) {
                    emit(hit);
                }
            };
            let slide_dynamic = path.last.is_some();
            let query_dynamic = (opt.bullet && self.config.enable_dynamic_ccd) || slide_dynamic;
            if (path.last.is_some() || opt.bullet || opt.fast_static || self.one_way_count != 0)
                && self.static_bvh.committed().leaf_count() > 0
            {
                self.static_bvh.committed().query_aabb_with(
                    swept,
                    moving.filter,
                    self.config.simd_mode,
                    &mut query,
                );
            }
            if query_dynamic && self.sleeping_bvh.committed().leaf_count() > 0 {
                self.sleeping_bvh.committed().query_aabb_with(
                    swept,
                    moving.filter,
                    self.config.simd_mode,
                    &mut query,
                );
            }
            if !moving.is_sensor && !self.recasts.extra.kinematic_leaves.is_empty() {
                let r_m = radius(start_aabb, sweep.pivot.p);
                let mut check_kinematic = |leaf: &KinematicLeaf| {
                    if leaf.moving
                        && !opt.bullet
                        && !slide_dynamic
                        && !self.recasts.extra.near_kinematic[idx]
                    {
                        return;
                    }
                    if !moving.filter.matches(leaf.filter) || !swept.intersects(leaf.swept_aabb) {
                        return;
                    }
                    if path.elapsed == 0.0
                        && let Some(half) = leaf.box_half_extents
                        && moving_disjoint_from_kinematic_box(
                            leaf,
                            half,
                            sweep.pivot.p,
                            path.delta,
                            r_m,
                            0.0,
                        )
                    {
                        return;
                    }
                    if leaf.moving
                        && !Pos::DOUBLE
                        && !slide_dynamic
                        && !opt.bullet
                        && let Some(half) = leaf.box_half_extents
                    {
                        let target = &self.shapes[leaf.shape_id as usize];
                        let allowance = if self.config.enable_kinematic_containment
                            && opt.hooks.is_none()
                            && target.one_way.is_none()
                            && moving.one_way.is_none()
                        {
                            penetration_budget(
                                &moving.shape,
                                &target.shape,
                                self.config.linear_slop,
                            )
                        } else {
                            0.
                        };
                        if clears_wall_face(leaf, half, moving, sweep, r_m, allowance) {
                            return;
                        }
                    }
                    query(leaf.shape_id);
                };
                if self.recasts.extra.kinematic_leaves.len() <= KINEMATIC_LINEAR_LIMIT {
                    for leaf in &self.recasts.extra.kinematic_leaves {
                        check_kinematic(leaf);
                    }
                } else {
                    self.recasts.extra.kinematic_bvh.query_aabb_with(
                        swept,
                        moving.filter,
                        self.config.simd_mode,
                        |ki| check_kinematic(&self.recasts.extra.kinematic_leaves[ki as usize]),
                    );
                }
            }
            // A slide may leave its original swept bounds, even after parking.
            // Query free dynamic trajectories in `sweep_bvh` and changed ones separately.
            if query_dynamic && opt.query_awake {
                let mut free = |other: u32| {
                    let i = self.shapes[other as usize].body_id.index as usize;
                    if is_dynamic_state(self.solver_scratch.body_to_encoded[i])
                        && self.sweep_segments[i] == Segment::Free
                    {
                        query(other);
                    }
                };
                if slide_dynamic && opt.has_woken {
                    // CCD wakes were added to the awake tree after the sweep tree was built.
                    self.awake_bvh.committed().query_aabb_with(
                        swept,
                        moving.filter,
                        self.config.simd_mode,
                        |other| {
                            let i = self.shapes[other as usize].body_id.index as usize;
                            if self.dense[i] == u32::MAX
                                && is_dynamic_state(self.solver_scratch.body_to_encoded[i])
                            {
                                free(other);
                            }
                        },
                    );
                }
                self.sweep_bvh
                    .query_aabb_with(swept, moving.filter, self.config.simd_mode, free);
            }
            if slide_dynamic {
                for &i in &self.blocked_slots {
                    if i == idx {
                        continue;
                    }
                    let target_bounds = match self.sweep_segments[i] {
                        Segment::Slide(id) => self.slides[id].bounds,
                        _ => self.recasts.extra.blocked_bounds[i],
                    };
                    if !swept.intersects(target_bounds) {
                        continue;
                    }
                    let target = self.remaining_motion(i, path.elapsed);
                    let mut other = self.bodies[i].first_shape;
                    while let Some(s) = self.shapes.get(other as usize) {
                        let fixture = target.fixture(other, self);
                        if swept.intersects(bounds(
                            baryx_geom2d::compute_validated_aabb_2d(&s.shape, fixture.start),
                            fixture.pivot.p,
                            target.delta,
                            0.,
                        )) {
                            query(other);
                        }
                        other = s.next_body_shape;
                    }
                }
            }
        }
    }

    // Walk the bounded slide chain backwards. A parked suffix is a stationary
    // segment, so a moving sensor may still cross it after the last impact.
    fn committed_motion(&self, i: usize, t: f32) -> (Motion, f32) {
        let st = self.motion(i).0;
        let mut end_pos = st.delta_pos;
        let mut slide_id = self.recasts.last_slide[i];
        while let Some(id) = slide_id {
            let slide = self.slides[id];
            if t >= slide.start {
                return span(
                    slide.start,
                    slide.end,
                    slide.prefix,
                    end_pos,
                    st.signed_angle,
                    st.signed_angle,
                    t,
                );
            }
            end_pos = slide.prefix;
            slide_id = match slide.previous {
                Segment::Slide(prev) => Some(prev),
                _ => None,
            };
        }
        span(
            0.,
            self.final_solid_time[i],
            Vec2::ZERO,
            end_pos,
            0.,
            st.signed_angle,
            t,
        )
    }

    pub(super) fn collect_committed_sensors(
        &mut self,
        filter: &dyn PureParallelContactFilter,
        hits: &mut Vec<SensorSweepHit>,
        contained: bool,
        hooks: Option<&dyn PhysicsHooks2d>,
    ) {
        if self.sensor_count == 0 && hooks.is_none() && !hits.iter().any(|h| h.verify_transit) {
            return;
        }
        self.recasts.last_slide.clear();
        self.recasts.last_slide.resize(self.bodies.len(), None);
        for (id, slide) in self.slides.iter().enumerate() {
            self.recasts.last_slide[slide.body] = Some(id);
        }
        for hit in hits.iter_mut().filter(|h| h.verify_transit) {
            // Keep an unconfirmed pair for the independent endpoint overlap test.
            hit.toi = self
                .committed_sensor_fraction(hit.sensor_idx, hit.visitor_idx)
                .map_or(1., |(t, _)| t);
        }
        if self.sensor_count == 0 && hooks.is_none() {
            return;
        }
        // Free-flight bounds already contain every clamped prefix. A slide or
        // containment correction can leave that envelope, as can a new wake.
        if contained || !self.slides.is_empty() || !self.recasts.woken.is_empty() {
            self.sweep_leaves.clear();
            for &i in &self.active {
                let mut id = self.bodies[i].first_shape;
                while let Some(s) = self.shapes.get(id as usize) {
                    let mut t = 0.;
                    let mut area = s.aabb;
                    while t < 1. {
                        let (path, end) = self.committed_motion(i, t);
                        let sweep = path.fixture(id, self);
                        area = area.union(bounds(
                            baryx_geom2d::compute_validated_aabb_2d(&s.shape, sweep.start),
                            sweep.pivot.p,
                            path.delta,
                            abs_f32(path.angle),
                        ));
                        t = end;
                    }
                    self.sweep_leaves.push(Bvh4Leaf2d {
                        bounds: area,
                        filter: s.filter,
                        leaf_id: id,
                        tie_key: id.into(),
                    });
                    id = s.next_body_shape;
                }
            }
            self.sweep_bvh
                .rebuild_sah_with_scratch(&self.sweep_leaves, &mut self.sweep_scratch);
        }
        for leaf in &self.sweep_leaves {
            for (tree, active) in [
                (&*self.sweep_bvh, true),
                (self.sleeping_bvh.committed(), false),
                (self.static_bvh.committed(), false),
            ] {
                tree.query_aabb_with(leaf.bounds, leaf.filter, self.config.simd_mode, |other| {
                    if (!active || leaf.leaf_id < other)
                        && let Some(hit) = self.sensor_sweep_hit(leaf.leaf_id, other, filter, hooks)
                    {
                        hits.push(hit);
                    }
                });
            }
        }
    }

    fn sensor_sweep_hit(
        &self,
        id: u32,
        other: u32,
        filter: &dyn PureParallelContactFilter,
        hooks: Option<&dyn PhysicsHooks2d>,
    ) -> Option<SensorSweepHit> {
        let moving = &self.shapes[id as usize];
        let target = &self.shapes[other as usize];
        let native = moving.is_sensor || target.is_sensor;
        let key = ContactKey2d::new(id, other);
        if target.body_id == moving.body_id
            || (!native
                && (!hooks.is_some_and(|h| hooks::dispatch(h.hook_scope(), &self.shapes, key))
                    || self.disabled_pairs.binary_search(&key).is_ok()))
        {
            return None;
        }
        let (sid_a, sid_b) = self.allowed_pair(key, filter)?;
        let (toi, normal) = self.committed_sensor_fraction(id, other)?;
        if !native {
            let mut hit = self.hook_sensor_hit(sid_a, sid_b, toi);
            // The cast normal points from target to query. Hooks use A to B.
            hit.hook_normal = Some(if id == key.shape_a { -normal } else { normal });
            return Some(hit);
        }
        let (sensor_idx, visitor_idx, sensor_shape, visitor_shape, sensor_body, visitor_body) =
            if self.sensor_is_b(key) == (id == key.shape_b) {
                let (sm, st) = if id == key.shape_a {
                    (sid_a, sid_b)
                } else {
                    (sid_b, sid_a)
                };
                (id, other, sm, st, moving.body_id, target.body_id)
            } else {
                let (st, sm) = if other == key.shape_a {
                    (sid_a, sid_b)
                } else {
                    (sid_b, sid_a)
                };
                (other, id, st, sm, target.body_id, moving.body_id)
            };
        Some(SensorSweepHit {
            verify_transit: false,
            hook_normal: None,
            toi,
            sensor_shape,
            visitor_shape,
            sensor_body,
            visitor_body,
            sensor_idx,
            visitor_idx,
        })
    }

    // Native sensors and unconverged hook sweeps must both prove transit on
    // the final trajectory, including any clamped or sliding segments.
    fn committed_sensor_fraction(&self, id: u32, other: u32) -> Option<(f32, Vec2)> {
        let moving = &self.shapes[id as usize];
        let moving_body = moving.body_id.index as usize;
        let target = &self.shapes[other as usize];
        let ti = target.body_id.index as usize;
        let mut elapsed = 0.;
        loop {
            let (a, ea) = self.committed_motion(moving_body, elapsed);
            let (b, eb) = self.committed_motion(ti, elapsed);
            let end = min_f32(ea, eb);
            let trim = |mut path: Motion, until: f32| {
                let fraction = (end - elapsed) / (until - elapsed);
                path.delta = path.delta * fraction;
                path.angle *= fraction;
                path
            };
            let mut a = trim(a, ea).fixture(id, self);
            a.angle = a.geometric_angle();
            let mut b = trim(b, eb).fixture(other, self);
            b.angle = b.geometric_angle();
            let (pivot, arm, center) = a.cast_frame::<Pos>(a.angle);
            let (other_pivot, other_arm, other_center) = b.cast_frame::<Pos>(b.angle);
            let delta = a.delta - b.delta;
            if delta == Vec2::ZERO && a.angle == 0. && b.angle == 0. {
                if end >= 1. {
                    return None;
                }
                elapsed = end;
                continue;
            }
            let relative = fixture_relative_to_fixture(other_center, center);
            let cast = |from: f32, span: f32| {
                let turn = |q, angle: f32| {
                    if from == 0. || angle == 0. {
                        q
                    } else {
                        (Rot2::from_radians(angle * from) * q).normalize()
                    }
                };
                let shift = delta * from;
                cast_pair_symmetric(
                    &moving.shape,
                    Transform2 {
                        p: pivot.p + shift,
                        q: turn(pivot.q, a.angle),
                    },
                    arm,
                    delta * span,
                    a.angle * span,
                    &target.shape,
                    relative.offset(-shift),
                    turn(other_pivot.q, b.angle),
                    other_arm,
                    b.angle * span,
                    1.,
                    64,
                )
            };
            if let Some((t, normal)) = sensor_fraction(cast)
                && (t < 1. || end < 1.)
            {
                return Some((elapsed + (end - elapsed) * t, normal));
            }
            if end >= 1. {
                return None;
            }
            elapsed = end;
        }
    }

    // A swept AABB alone cannot establish a hook response. Cast from the
    // sleeper toward the prescribed fixture so the normal matches later CCD.
    pub(super) fn check_swept_wake(
        &mut self,
        key: ContactKey2d,
        dt: f32,
        hooks: &dyn PhysicsHooks2d,
    ) -> Result<(), PhysicsError> {
        let sa = &self.shapes[key.shape_a as usize];
        let sb = &self.shapes[key.shape_b as usize];
        let kin_a = self.body_type(sa.body_id) == Some(BodyType::Kinematic);
        let (kin, sleeper) = if kin_a {
            (key.shape_a, key.shape_b)
        } else {
            (key.shape_b, key.shape_a)
        };
        let k = self.shapes[kin as usize].body_id.index as usize;
        let j = self.shapes[sleeper as usize].body_id.index as usize;
        let body = &self.bodies[k];
        let (delta, angle) = prediction::target_for(&self.targets, k).map_or_else(
            || (body.lin_vel * dt, body.ang_vel * dt),
            |t| (t.displacement, t.angle(body.transform.q)),
        );
        let stationary = Motion {
            travelled: Vec2::ZERO,
            rotation: Rot2::IDENTITY,
            delta: Vec2::ZERO,
            angle: 0.,
            elapsed: 0.,
            last: None,
        };
        let (pivot, arm, center) = stationary.fixture(sleeper, self).cast_frame::<Pos>(0.);
        let (target, other_arm, other_center) =
            stationary.fixture(kin, self).cast_frame::<Pos>(angle);
        let Some(hit) = cast_pair_symmetric(
            &self.shapes[sleeper as usize].shape,
            pivot,
            arm,
            -delta,
            0.,
            &self.shapes[kin as usize].shape,
            other_center.relative(center),
            target.q,
            other_arm,
            angle,
            1.,
            128,
        ) else {
            return Ok(());
        };
        // Existing overlaps go through the ordinary discrete hooks and wake pass.
        if !matches!(
            hit.status,
            ShapeCastStatus2d::Hit | ShapeCastStatus2d::IterationCap
        ) {
            return Ok(());
        }
        let id = |i| ShapeId::from_raw(i, self.shape_ids.generation_of(i).unwrap_or(0));
        let (a, b) = (id(key.shape_a), id(key.shape_b));
        let pair = ContactContext2d {
            a: (a, sa.body_id),
            b: (b, sb.body_id),
            normal: if kin_a {
                hit.contact_normal
            } else {
                -hit.contact_normal
            },
            continuous: true,
        };
        let mut out = self.mix_contact_material(sa, sb);
        out.validate_material()?;
        self.run_impact_hooks(hooks, pair, &mut out)?;
        self.hook_cache.push((key, out));
        if out.solves() {
            self.wake_queue.push(j);
        } else if out.mode == ContactResponseMode::Sensor {
            let mut sensor = self.hook_sensor_hit(a, b, hit.fraction);
            sensor.verify_transit = true;
            self.sweep_sensor_hits.push(sensor);
        }
        Ok(())
    }

    fn fixture_impact(
        &self,
        sweep: FixtureSweep,
        other: u32,
        opt: &SweepOptions<'_>,
        recasts: Option<&mut ActiveRecasts>,
    ) -> Option<Impact> {
        let FixtureSweep {
            id,
            offset,
            start,
            pivot,
            delta,
            angle,
            elapsed,
            last,
            ..
        } = sweep;
        let moving = &self.shapes[id as usize];
        let center = pivot.p;
        let target = &self.shapes[other as usize];
        let ti = target.body_id.index as usize;
        let segments = [
            self.sweep_segments[moving.body_id.index as usize],
            self.sweep_segments[ti],
        ];
        let slot = self.body_slots.get(ti)?;
        let allow_dynamic = if last.is_none() {
            self.config.enable_dynamic_ccd && opt.bullet
        } else {
            true
        };
        if target.is_sensor
            || Some(other) == last
            || target.body_id == moving.body_id
            || (slot.body_type() == BodyType::Dynamic && !allow_dynamic)
        {
            return None;
        }
        // Only one direction owns a pair of awake bullets. A parked or
        // already clamped target does not initiate a sweep of its own.
        if opt.bullet
            && last.is_none()
            && segments[1] == Segment::Free
            && slot.flags() & body_flags::IS_BULLET != 0
            && is_dynamic_state(self.solver_scratch.body_to_encoded[ti])
            && target.body_id.index < moving.body_id.index
        {
            return None;
        }
        let (motion, travel) = self.motion(ti);
        if last.is_none()
            && !opt.bullet
            && !(if slot.body_type() == BodyType::Static {
                opt.fast_static
            } else {
                opt.fast_stationary_kinematic
            })
            && target.one_way.is_none()
            && motion.delta_pos == Vec2::ZERO
            && travel == 0.
        {
            return None;
        }
        let key = ContactKey2d::new(id, other);
        let (a, b) = self.allowed_pair(key, opt.filter)?;
        let (surface, trigger) = if other == key.shape_a { (a, b) } else { (b, a) };
        if hooks::passing(&self.passages, moving.body_id, surface)
            || (opt.hooks.is_some() && self.disabled_pairs.binary_search(&key).is_ok())
        {
            return None;
        }
        // Both endpoints of one accepted event can expose many fixtures.
        let i = moving.body_id.index as usize;
        if let Some(recasts) = recasts
            && !recasts.charged[i]
        {
            recasts.charged[i] = true;
            recasts.touched.push(i);
            recasts.counts[i] += 1;
            if recasts.counts[i] > RECAST_BUDGET {
                recasts.stopped.push(i);
                return None;
            }
        }
        let motion = self.remaining_motion(ti, elapsed);
        let other_sweep = motion.fixture(other, self);
        let target_center = other_sweep.pivot.p;
        let q = other_sweep.pivot.q;
        let target_arm = other_sweep.offset;
        let tf = other_sweep.start;
        let rear = target.one_way.is_some_and(|p| {
            let (ts, tm) = if Pos::DOUBLE {
                (
                    Transform2 {
                        p: Vec2::ZERO,
                        q: tf.q,
                    },
                    Transform2 {
                        p: sweep
                            .fixture_position
                            .relative(other_sweep.fixture_position)
                            .sub_to_f32(DVec2::ZERO),
                        q: start.q,
                    },
                )
            } else {
                (tf, start)
            };
            hooks::behind(target, ts, moving, tm, p, &self.bodies, self.local_origin())
        });
        let rel = delta - motion.delta;
        // Rotation of a centered disk changes surface velocity but cannot
        // separate and re-enter. Keep spin in the impulse calculation only.
        let query_angle = angle;
        let angle = sweep.geometric_angle();
        let other_angle = other_sweep.geometric_angle();
        let two_sided;
        let shape = if rear {
            two_sided = hooks::two_sided(&target.shape);
            &two_sided
        } else {
            &target.shape
        };
        let (cast_pivot, cast_arm, cast_center) = sweep.cast_frame::<Pos>(angle);
        let (_, other_arm, other_center) = other_sweep.cast_frame::<Pos>(other_angle);
        let relative_center = fixture_relative_to_fixture(other_center, cast_center);
        let cast = |from: f32| {
            let rest = 1. - from;
            let shift = rel * from;
            let mut origin = cast_pivot;
            let mut orientation = q;
            if from != 0. {
                origin.p += shift;
                origin.q = (Rot2::from_radians(angle * from) * pivot.q).normalize();
                orientation = (Rot2::from_radians(other_angle * from) * q).normalize();
            }
            let mut hit = cast_pair_symmetric(
                &moving.shape,
                origin,
                cast_arm,
                rel * rest,
                angle * rest,
                shape,
                relative_center.offset(-shift),
                orientation,
                other_arm,
                other_angle * rest,
                1.,
                128,
            )?;
            hit.fraction = from + rest * hit.fraction;
            Some(hit)
        };
        let mut hit = cast(0.)?;
        // A cast starting just inside the skin reports InitialOverlap even
        // when moving out. Advance only through that connected overlap, then
        // let the ordinary angular cast find a later re-entry.
        if !rear
            && hit.status == ShapeCastStatus2d::InitialOverlap
            && (angle != 0. || other_angle != 0.)
        {
            let speed = rel.length()
                + radius(moving.aabb, center) * abs_f32(angle)
                + radius(target.aabb, target_center) * abs_f32(other_angle);
            for _ in 0..32 {
                let r = hit.witness_query - center - rel * hit.fraction;
                let rt = hit.witness_target - target_center;
                if hit.status != ShapeCastStatus2d::InitialOverlap
                    || (rel + spin(r, angle) - spin(rt, other_angle)).dot(hit.contact_normal) <= 0.
                {
                    break;
                }
                let from = hit.fraction + max_f32(-hit.separation, 8e-6) / speed;
                if from >= 1. {
                    return None;
                }
                hit = cast(from)?;
            }
        }
        if matches!(
            hit.status,
            ShapeCastStatus2d::Separating | ShapeCastStatus2d::ZeroMotion
        ) || (rear && hit.status == ShapeCastStatus2d::IterationCap)
        {
            return None;
        }
        let n = hit.contact_normal;
        let t = hit.fraction;
        let mut r = hit.witness_query - center - rel * t;
        let mut rt = hit.witness_target - target_center;
        // The cast holds the target center fixed. Save body-local witnesses before
        // adjusting solver arms, then restore the shared translation for world points.
        let local_anchor = |s: &ShapeRecord2d, q: Rot2, r: Vec2| {
            let body = &self.bodies[s.body_id.index as usize];
            body.local_center + s.local_transform.q.rotate(q.inv_rotate(r))
        };
        let mut local_query =
            local_anchor(moving, Rot2::from_radians(query_angle * t) * pivot.q, r);
        let mut local_target = local_anchor(target, Rot2::from_radians(motion.angle * t) * q, rt);
        let translation = motion.delta * t;
        hit.witness_query += translation;
        hit.witness_target += translation;
        // A cached sensor needs the geometric crossing, even inside the solid skin.
        let sensor = opt.hooks.is_some()
            && self
                .cached_material(key)
                .is_some_and(|m| m.mode == ContactResponseMode::Sensor);
        if !sensor
            && slot.body_type() == BodyType::Static
            && self.static_bvh.committed().leaf_count() > 1
            && !rear
        {
            let q = Rot2::from_radians(angle * t) * pivot.q;
            let pose = Transform2 {
                p: if Pos::DOUBLE {
                    cast_center
                        .shifted(-DVec2::from(q.rotate(cast_arm)))
                        .shifted(-DVec2::from(delta * t))
                        .local(self.local_origin())
                } else {
                    center + delta * t + q.rotate(offset)
                },
                q,
            };
            if self.hidden_edge(id, pose, other, hit, |neighbor| {
                self.allowed_pair(neighbor, opt.filter).is_some()
                    && opt.hooks.is_none_or(|h| {
                        !hooks::dispatch(h.hook_scope(), &self.shapes, neighbor)
                            || self
                                .cached_material(neighbor)
                                .is_some_and(SolverContact2d::solves)
                    })
            }) {
                return None;
            }
        }
        let mut switched_corner = false;
        let mut support_arm = rt;
        if rear {
            if t == 0. && (rel + spin(r, angle) - spin(rt, other_angle)).dot(n) >= 0. {
                return None;
            }
        } else if !sensor {
            let support = |s: &ShapeRecord2d, offset: Vec2, q: Rot2, angle, lever| match s
                .shape
                .primitive()
            {
                Shape2d::Circle(c) => (Rot2::from_radians(angle * t) * q).rotate(offset + c.center),
                _ => lever,
            };
            let ra = support(moving, offset, pivot.q, angle, r);
            support_arm = support(target, target_arm, q, other_angle, rt);
            let plane_query = (other_angle == 0.
                && slot.body_type() == BodyType::Static
                && matches!(
                    shape.primitive(),
                    Shape2d::Box(_)
                        | Shape2d::Segment(_)
                        | Shape2d::ChainSegment(_)
                        | Shape2d::Polygon(_)
                ))
            .then_some(Support {
                shape: &moving.shape,
                offset,
                rotation: pivot.q,
                angle,
            });
            let budget = penetration_budget(&moving.shape, shape, self.config.linear_slop);
            // Kinematic supports have a separate end-pose projection. Static
            // boundaries do not. Once a fast static sweep is needed, use the
            // skin even for an initial overlap. Otherwise a rolling corner can
            // spend a fresh width-based compression allowance on each tick.
            if hit.status == ShapeCastStatus2d::InitialOverlap
                && !opt.bullet
                && last.is_none()
                && slot.body_type() == BodyType::Kinematic
            {
                let core_budget =
                    swept::initial_overlap_budget(&moving.shape, shape, budget, -hit.separation);
                if core_budget > budget
                    && fraction_plus_slop(
                        &hit,
                        rel,
                        (ra, angle),
                        (support_arm, other_angle),
                        plane_query,
                        core_budget,
                    ) >= 1.
                {
                    return None;
                }
            }
            let allow = fraction_plus_slop(
                &hit,
                rel,
                (ra, angle),
                (support_arm, other_angle),
                plane_query,
                budget,
            );
            if allow >= 1. {
                return None;
            }
            // If a witness is stationary or lifting while rotation swings a different
            // corner into a static surface, advance to the switching corner's impact
            // fraction and transfer the impulse lever arm to that plunging corner.
            if let Some(sup) = plane_query
                && angle != 0.
                && allow > t
            {
                let dt_allow = allow - t;
                let dr = Rot2::from_radians(angle * dt_allow).rotate(ra) - ra;
                let witness_intrusion = -n.dot(rel * dt_allow + dr);
                if witness_intrusion < budget * 0.5 {
                    hit.fraction = allow;
                    r = sup.support_arm(-n, allow);
                    switched_corner = true;
                }
            }
            // Keep the shared TOI pose to within the discrete contact skin.
            let speed = rel.length()
                + abs_f32(angle) * ra.length()
                + abs_f32(other_angle) * support_arm.length();
            if !switched_corner && hit.status != ShapeCastStatus2d::IterationCap {
                hit.fraction = min_f32(allow, t + 32. * f32::EPSILON / speed);
            }
        }
        // The cast returns one witness, often the first corner of a flat
        // face. Rebuild the patch at TOI in the query cast frame.
        if !rear
            && !matches!(moving.shape.primitive(), Shape2d::Circle(_))
            && !matches!(shape.primitive(), Shape2d::Circle(_))
        {
            let t = if switched_corner { hit.fraction } else { t };
            let qa = Rot2::from_radians(angle * t) * pivot.q;
            let qb = Rot2::from_radians(other_angle * t) * q;
            let ta = Transform2 {
                p: qa.rotate(cast_arm),
                q: qa,
            };
            let tb = Transform2 {
                p: if Pos::DOUBLE {
                    relative_center
                        .offset(qb.rotate(other_arm))
                        .sub_to_f32((rel * t).into())
                } else {
                    (target_center - center) - rel * t + qb.rotate(target_arm)
                },
                q: qb,
            };
            let patch = collide_validated_shapes_2d(&moving.shape, ta, shape, tb, 1.0e-5);
            if switched_corner {
                // The infinite support plane only predicts a switch. Without a
                // finite patch at that time there is no contact to resolve.
                let point = patch.points().iter().min_by(|a, b| {
                    a.separation.total_cmp(&b.separation).then_with(|| {
                        let distance = |v: Vec2| (ta.p + qa.rotate(v) - r).length_squared();
                        distance(a.local_anchor_a).total_cmp(&distance(b.local_anchor_a))
                    })
                })?;
                rt = qb.rotate(target_arm + point.local_anchor_b);
                r = qa.rotate(offset + point.local_anchor_a);
                support_arm = rt;
                local_query = local_anchor(moving, qa, r);
                local_target = local_anchor(target, qb, rt);
                hit.witness_query = center + delta * t + r;
                hit.witness_target = if Pos::DOUBLE {
                    other_center
                        .shifted(-DVec2::from(qb.rotate(other_arm + point.local_anchor_b)))
                        .local(self.local_origin())
                } else {
                    target_center + rt
                };
            } else if patch.point_count == 2
                && angle == other_angle
                && patch.normal.dot(n) < -0.9999
                && abs_f32(patch.points[0].separation - patch.points[1].separation) <= 1e-5
            {
                let [a, b] = patch.points;
                r = qa.rotate(offset + (a.local_anchor_a + b.local_anchor_a) * 0.5);
                rt = qb.rotate(target_arm + (a.local_anchor_b + b.local_anchor_b) * 0.5);
            }
        }
        hit.fraction = elapsed + (1. - elapsed) * hit.fraction;
        hit.target_id = surface.raw();
        let material = self.mix_contact_material(
            &self.shapes[a.index as usize],
            &self.shapes[b.index as usize],
        );
        Some(Impact {
            local_query,
            local_target,
            hit,
            a,
            b,
            surface,
            trigger,
            rear,
            material,
            segments,
            target_arm: rt,
            support_arm,
            arm: r,
        })
    }
}

#[test]
fn switching_corner_preserves_plunging_arm() {
    check_switching_corner(2., 0.85, 0.);
}

#[test]
fn switching_corner_stays_on_finite_platform() {
    check_switching_corner(0.2, 0.18, 0.);
}

#[test]
fn sliding_off_finite_platform_drops_unsupported_corner() {
    check_switching_corner(0.2, 0., 180.);
}

#[cfg(test)]
fn check_switching_corner(width: f32, min_arm: f32, speed: f32) {
    let mut w = World2d::try_with_config(Vec2::ZERO, Default::default()).unwrap();
    let mut add = |d, x, y| {
        let b = w.create_body(d).unwrap();
        w.attach_shape(
            b,
            ShapeDesc2d::new(Shape2d::Box(
                baryx_geom2d::Box2d::try_new(Vec2::new(x, y)).unwrap(),
            )),
        )
        .unwrap()
    };
    let floor = add(BodyDesc2d::static_at(Vec2::new(0., -0.5)), width, 0.5);
    let s = add(BodyDesc2d::dynamic_at(Vec2::Y * 0.5), 1., 0.5);
    w.solver_scratch
        .body_to_encoded
        .resize(2, STATIC_DUMMY_ENCODED);
    w.solver_scratch
        .readonly_states
        .push(BodyState2d::default());
    w.solver_scratch.readonly_travel.push(0.);
    w.sweep_segments.resize(2, Segment::Free);
    // The sliding case reaches the angular penetration budget just before
    // tick end, after travelling almost three metres beyond the platform.
    let travel = if speed == 0. {
        0.3
    } else {
        w.config.linear_slop * 1.02
    };
    let opt = SweepOptions {
        filter: &AllowAllContactFilter,
        hooks: None,
        bullet: true,
        fast_static: false,
        fast_stationary_kinematic: false,
        angular_travel: travel,
        has_woken: false,
        query_awake: true,
    };
    for angle in [-travel, travel] {
        let path = Motion {
            travelled: Vec2::ZERO,
            // On a wide platform tilt the lifting corner into initial contact.
            rotation: Rot2::from_radians(if width > 1. { -angle * 0.002 } else { 0. }),
            delta: Vec2::X * (speed / 60.),
            angle,
            elapsed: 0.,
            last: None,
        };

        let sweep = path.fixture(s.index, &w);
        let impact = w.fixture_impact(sweep, floor.index, &opt, None);
        if speed != 0. {
            if let Some(hit) = impact {
                assert!(
                    hit.local_query.x.abs() <= 1. && hit.arm.x.abs() <= 1.,
                    "{hit:?}"
                );
            }
            continue;
        }
        let impact = impact.unwrap();
        assert!(impact.hit.fraction > 0.001, "{impact:?}");
        assert!(impact.arm.x * angle.signum() < -min_arm, "{impact:?}");
        assert!(impact.arm.x.abs() <= width, "{impact:?}");
    }
}
