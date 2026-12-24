//! Compound CCD. Collect rear traversals and blocking hits on the same timeline.
use super::*;
use baryx_foundation::math::clamp_f32;
use baryx_geom2d::{
    MIN_SHAPE_THICKNESS_2D, ShapeCastHit2d, ShapeCastStatus2d, cast_relative_2d, cmp_cast_hit_2d,
};
#[derive(Clone, Copy, Debug)]
pub(super) struct Impact {
    hit: ShapeCastHit2d,
    a: ShapeId,
    b: ShapeId,
    surface: ShapeId,
    trigger: ShapeId,
    rear: bool,
    material: SolverContact2d,
    frozen_target: bool,
    target_arm: Vec2,
    arm: Vec2,
}
struct SweepOptions<'a> {
    filter: &'a dyn PureParallelContactFilter,
    hooks: Option<&'a dyn PhysicsHooks2d>,
    bullet: bool,
    pad: Vec2,
    angular_travel: f32,
}
#[derive(Clone, Copy)]
struct Motion {
    center: Vec2,
    rotation: Rot2,
    delta: Vec2,
    angle: f32,
    elapsed: f32,
    last: Option<u32>,
}
#[derive(Clone, Copy)]
struct FixtureSweep {
    id: u32,
    offset: Vec2,
    start: Transform2,
    pivot: Transform2,
    delta: Vec2,
    angle: f32,
    elapsed: f32,
    last: Option<u32>,
}
impl Motion {
    fn fixture(self, id: u32, shape: &ShapeRecord2d, body: &BodyData2d) -> FixtureSweep {
        let q = self.rotation * body.transform.q * shape.local_transform.q;
        let offset = arm(shape, body);
        FixtureSweep {
            id,
            offset,
            pivot: Transform2 { p: self.center, q },
            start: Transform2 {
                p: self.center + q.rotate(offset),
                q,
            },
            delta: self.delta,
            angle: self.angle,
            elapsed: self.elapsed,
            last: self.last,
        }
    }
}
fn spin(v: Vec2, w: f32) -> Vec2 {
    Vec2::new(-v.y, v.x) * w
}
fn radius(b: Aabb2, c: Vec2) -> f32 {
    (b.max - c).abs().max((b.min - c).abs()).length()
}
fn arm(s: &ShapeRecord2d, b: &BodyData2d) -> Vec2 {
    s.local_transform
        .q
        .inv_rotate(s.local_transform.p - b.local_center)
}
fn bounds(b: Aabb2, c: Vec2, d: Vec2, angle: f32) -> Aabb2 {
    let r = Vec2::splat(radius(b, c) * min_f32(2., angle));
    Aabb2::new(b.min - r + d.min(Vec2::ZERO), b.max + r + d.max(Vec2::ZERO))
}
impl World2d {
    pub(super) fn wake_swept_sleepers(&mut self, dt: f32) {
        if self.sleeping_bvh.leaf_count() == 0 {
            return;
        }
        for leaf in &self.awake_leaves_scratch {
            let s = &self.shapes[leaf.leaf_id as usize];
            let i = s.body_id.index as usize;
            if !s.alive
                || s.is_sensor
                || !self
                    .body_slots
                    .get(i)
                    .is_some_and(|v| v.body_type() == BodyType::Kinematic)
            {
                continue;
            }
            let k = self.bodies[i];
            if k.quarantined || (k.lin_vel == Vec2::ZERO && k.ang_vel == 0.) {
                continue;
            }
            let (delta, travel) = prediction::target_for(&self.targets, i).map_or_else(
                || (k.lin_vel * dt, abs_f32(k.ang_vel) * dt),
                |t| (t.displacement, abs_f32(t.angle(k.transform.q))),
            );
            let swept = bounds(s.aabb, k.world_center, delta, travel);
            self.sleeping_bvh
                .query_aabb_with(swept, s.filter, self.config.simd_mode, |other| {
                    let o = &self.shapes[other as usize];
                    let j = o.body_id.index as usize;
                    if !o.is_sensor
                        && !self.ignored.contains(s.body_id, o.body_id)
                        && !self.bodies[j].awake
                        && self
                            .body_slots
                            .get(j)
                            .is_some_and(|v| v.body_type() == BodyType::Dynamic)
                    {
                        self.wake_queue.push(j);
                    }
                });
        }
        self.flush_wakes();
    }
    fn motion(&self, index: usize) -> (BodyState2d, f32) {
        let scratch = &self.solver_scratch;
        let enc = scratch.body_to_encoded[index];
        let i = decode_state_index(enc);
        if is_dynamic_state(enc) {
            (scratch.awake_states[i], scratch.awake_travel[i])
        } else {
            (scratch.readonly_states[i], scratch.readonly_travel[i])
        }
    }

    pub(super) fn resolve_sweeps(
        &mut self,
        dt: f32,
        filter: &dyn PureParallelContactFilter,
        hooks: Option<&dyn PhysicsHooks2d>,
    ) -> Result<(), PhysicsError> {
        if !self.solver_scratch.need_sweep && self.solver_scratch.readonly_states.len() == 1 {
            return Ok(());
        }
        // BVHs contain start poses. Include target travel even if neither
        // body's individual sweep intersects the other's starting box.
        let (mut kin_pad, mut dynamic_pad) = (0., 0.);
        for leaf in &self.awake_leaves_scratch {
            let s = &self.shapes[leaf.leaf_id as usize];
            if s.is_sensor {
                continue;
            }
            let i = s.body_id.index as usize;
            let (st, travel) = self.motion(i);
            let pad = st.delta_pos.length()
                + min_f32(travel, 2.) * radius(s.aabb, self.bodies[i].world_center);
            if is_dynamic_state(self.solver_scratch.body_to_encoded[i]) {
                dynamic_pad = max_f32(dynamic_pad, pad);
            } else {
                kin_pad = max_f32(kin_pad, pad);
            }
        }
        self.sweep_blocked.clear();
        self.sweep_blocked.resize(self.bodies.len(), false);
        let mut bullets = 0;
        let mut hits = core::mem::take(&mut self.sweep_hits);
        hits.clear();
        for &id in &self.solver_scratch.dynamic_awake_bodies {
            let i = id as usize;
            let bullet = self
                .body_slots
                .get(i)
                .is_some_and(|s| s.flags() & body_flags::IS_BULLET != 0);
            if !bullet && self.one_way_count == 0 && kin_pad == 0. {
                continue;
            }
            let (st, angular_travel) = self.motion(i);
            if !st.delta_pos.is_finite() {
                continue;
            }
            bullets += usize::from(bullet);
            let pad = Vec2::splat(if bullet {
                max_f32(kin_pad, dynamic_pad)
            } else {
                kin_pad
            });
            let opt = SweepOptions {
                filter,
                hooks,
                bullet,
                pad,
                angular_travel,
            };
            let path = Motion {
                center: self.bodies[i].world_center,
                rotation: Rot2::IDENTITY,
                delta: st.delta_pos,
                angle: st.signed_angle,
                elapsed: 0.,
                last: None,
            };
            self.collect_impacts(i, path, &opt, &mut hits);
        }
        Self::sort_hits(&mut hits);
        self.sweep_hits = hits;
        // Resolve on one timeline before committing any transforms. In
        // particular, a bullet pair must receive just one reciprocal impulse.
        let mut k = 0;
        while k < self.sweep_hits.len() {
            let hit = self.sweep_hits[k];
            k += 1;
            let i = self.shapes[hit.trigger.index as usize].body_id.index as usize;
            let j = self.shapes[hit.surface.index as usize].body_id.index as usize;
            if self.sweep_blocked[i] || self.sweep_blocked[j] != hit.frozen_target {
                continue;
            }
            let Some(hit) = self.accept_impact(hit, hooks)? else {
                continue;
            };
            self.sweep_blocked[i] = true;
            let slot = decode_state_index(self.solver_scratch.body_to_encoded[i]);
            let mut st = self.solver_scratch.awake_states[slot];
            let t = hit.hit.fraction;
            clamp_pose(&mut st, t);
            let mut target = self.motion(j).0;
            hit.apply(&self.bodies[i], &mut st, &self.bodies[j], &mut target);
            if self
                .body_slots
                .get(j)
                .is_some_and(|s| s.body_type() == BodyType::Dynamic)
            {
                self.sweep_blocked[j] = true;
                let enc = self.solver_scratch.body_to_encoded[j];
                if is_dynamic_state(enc) {
                    if !hit.frozen_target {
                        clamp_pose(&mut target, t);
                    }
                    self.solver_scratch.awake_states[decode_state_index(enc)] = target;
                } else {
                    // No prior trajectory. Publish and validate the new velocity
                    // through the same writeback path as the original awake set.
                    self.wake_body_internal(j);
                    let scratch = &mut self.solver_scratch;
                    scratch.body_to_encoded[j] =
                        encode_dynamic_state(scratch.awake_states.len() as u32);
                    scratch.dynamic_awake_bodies.push(j as u32);
                    scratch.awake_states.push(target);
                    scratch.awake_travel.push(0.);
                }
            } else {
                let opt = SweepOptions {
                    filter,
                    hooks,
                    bullet: false,
                    pad: Vec2::splat(kin_pad),
                    angular_travel: 0.,
                };
                self.follow_support(i, &mut st, hit, dt, &opt)?;
            }
            self.solver_scratch.awake_states[slot] = st;
            if bullets > 1 && t < 1. {
                let mut hits = core::mem::take(&mut self.sweep_hits);
                let old_len = hits.len();
                let opt = SweepOptions {
                    filter,
                    hooks,
                    bullet: true,
                    pad: Vec2::splat(dynamic_pad),
                    angular_travel: 0.,
                };
                self.recast_clamped(i, t, &opt, &mut hits);
                if self.sweep_blocked[j] && !hit.frozen_target {
                    self.recast_clamped(j, t, &opt, &mut hits);
                }
                if hits.len() != old_len {
                    Self::sort_hits(&mut hits[k..]);
                }
                self.sweep_hits = hits;
            }
        }
        Ok(())
    }

    // Other bullets may now strike a body that stopped short of its
    // predicted path. Recast just the unconsumed interval against its TOI pose.
    fn recast_clamped(&self, index: usize, t: f32, opt: &SweepOptions<'_>, hits: &mut Vec<Impact>) {
        let body = &self.bodies[index];
        let state = self.motion(index).0;
        let mut cursor = body.first_shape;
        while let Some(target) = self.shapes.get(cursor as usize) {
            let other = cursor;
            cursor = target.next_body_shape;
            if target.is_sensor {
                continue;
            }
            let q = state.delta_rot * body.transform.q * target.local_transform.q;
            let p = body.world_center + state.delta_pos + q.rotate(arm(target, body));
            let bounds = target.shape.compute_aabb(Transform2 { p, q });
            self.awake_bvh.query_aabb_with(
                Aabb2::new(bounds.min - opt.pad, bounds.max + opt.pad),
                target.filter,
                self.config.simd_mode,
                |id| {
                    let moving = &self.shapes[id as usize];
                    let i = moving.body_id.index as usize;
                    if moving.is_sensor
                        || self.sweep_blocked[i]
                        || !self.body_slots.get(i).is_some_and(|s| {
                            s.flags() & body_flags::IS_BULLET != 0
                                && s.body_type() == BodyType::Dynamic
                        })
                    {
                        return;
                    }
                    let st = self.motion(i).0;
                    let b = &self.bodies[i];
                    let path = Motion {
                        center: b.world_center + st.delta_pos * t,
                        rotation: Rot2::from_radians(st.signed_angle * t),
                        delta: st.delta_pos * (1. - t),
                        angle: st.signed_angle * (1. - t),
                        elapsed: t,
                        last: None,
                    };
                    let sweep = path.fixture(id, moving, b);
                    if let Some(mut hit) = self.fixture_impact(sweep, other, opt) {
                        hit.hit.fraction = t + (1. - t) * hit.hit.fraction;
                        hits.push(hit);
                    }
                },
            );
        }
    }

    fn sort_hits(hits: &mut [Impact]) {
        hits.sort_unstable_by(|a, b| {
            a.hit
                .fraction
                .total_cmp(&b.hit.fraction)
                .then(b.rear.cmp(&a.rear))
                .then(cmp_cast_hit_2d(&a.hit, &b.hit))
                .then(a.trigger.raw().cmp(&b.trigger.raw()))
        });
    }
    fn collect_impacts(
        &self,
        idx: usize,
        path: Motion,
        opt: &SweepOptions<'_>,
        hits: &mut Vec<Impact>,
    ) {
        let body = self.bodies[idx];
        let mut cursor = body.first_shape;
        while let Some(moving) = self.shapes.get(cursor as usize) {
            let id = cursor;
            cursor = moving.next_body_shape;
            if !moving.alive || moving.is_sensor {
                continue;
            }
            let sweep = path.fixture(id, moving, &body);
            let swept = bounds(
                moving.shape.compute_aabb(sweep.start),
                path.center,
                path.delta,
                opt.angular_travel,
            );
            let mut visit = |other| {
                if let Some(hit) = self.fixture_impact(sweep, other, opt) {
                    hits.push(hit)
                }
            };
            self.static_bvh.query_aabb_with(
                swept,
                moving.filter,
                self.config.simd_mode,
                &mut visit,
            );
            self.sleeping_bvh.query_aabb_with(
                swept,
                moving.filter,
                self.config.simd_mode,
                &mut visit,
            );
            self.awake_bvh.query_aabb_with(
                Aabb2::new(swept.min - opt.pad, swept.max + opt.pad),
                moving.filter,
                self.config.simd_mode,
                visit,
            );
        }
    }

    // A moving support may carry us into another obstacle. Sweep that
    // displacement too, stopping conservatively on an opposing plane.
    fn follow_support(
        &mut self,
        i: usize,
        st: &mut BodyState2d,
        mut impact: Impact,
        dt: f32,
        opt: &SweepOptions<'_>,
    ) -> Result<(), PhysicsError> {
        let mut elapsed = impact.hit.fraction;
        for _ in 1..4 {
            let n = impact.hit.contact_normal;
            let j = self.shapes[impact.surface.index as usize].body_id.index as usize;
            let target = self.motion(j).0;
            let push = (target.lin_vel + spin(impact.target_arm, target.ang_vel)).dot(n)
                * dt
                * (1. - elapsed);
            if push <= 0. {
                break;
            }
            let delta = n * push;
            let path = Motion {
                center: self.bodies[i].world_center + st.delta_pos,
                rotation: st.delta_rot,
                delta,
                angle: 0.,
                elapsed,
                last: Some(impact.surface.index),
            };
            let mut hits = core::mem::take(&mut self.sweep_followups);
            hits.clear();
            self.collect_impacts(i, path, opt, &mut hits);
            Self::sort_hits(&mut hits);
            self.sweep_followups = hits;
            let mut best = None;
            for k in 0..self.sweep_followups.len() {
                best = self.accept_impact(self.sweep_followups[k], opt.hooks)?;
                if best.is_some() {
                    break;
                }
            }
            let Some(next) = best else {
                st.delta_pos += delta;
                break;
            };
            impact = next;
            let t = impact.hit.fraction;
            st.delta_pos += delta * t;
            elapsed += t * (1. - elapsed);
            let j = self.shapes[impact.surface.index as usize].body_id.index as usize;
            impact.apply(&self.bodies[i], st, &self.bodies[j], &mut self.motion(j).0);
            if delta.dot(impact.hit.contact_normal) < 0. {
                break;
            }
        }
        Ok(())
    }

    fn fixture_impact(
        &self,
        sweep: FixtureSweep,
        other: u32,
        opt: &SweepOptions<'_>,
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
        } = sweep;
        let moving = &self.shapes[id as usize];
        let center = pivot.p;
        let target = &self.shapes[other as usize];
        let ti = target.body_id.index as usize;
        let frozen_target = self.sweep_blocked[ti];
        let remaining = if frozen_target { 0. } else { 1. - elapsed };
        let slot = self.body_slots.get(ti)?;
        if target.is_sensor
            || Some(other) == last
            || target.body_id == moving.body_id
            || (slot.body_type() == BodyType::Dynamic && !opt.bullet)
        {
            return None;
        }
        // Only one direction owns a pair of awake bullets. A parked or
        // already clamped target does not initiate a sweep of its own.
        if opt.bullet
            && !frozen_target
            && slot.flags() & body_flags::IS_BULLET != 0
            && is_dynamic_state(self.solver_scratch.body_to_encoded[ti])
            && target.body_id.index < moving.body_id.index
        {
            return None;
        }
        let (motion, travel) = self.motion(ti);
        if last.is_none()
            && !opt.bullet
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
        let tb = &self.bodies[ti];
        let elapsed = if frozen_target { 1. } else { elapsed };
        let target_center = tb.world_center + motion.delta_pos * elapsed;
        let q = Rot2::from_radians(motion.signed_angle * elapsed)
            * tb.transform.q
            * target.local_transform.q;
        let target_arm = arm(target, tb);
        let tf = Transform2 {
            q,
            p: target_center + q.rotate(target_arm),
        };
        let rear = target
            .one_way
            .is_some_and(|p| hooks::behind(target, tf, moving, start, p, &self.bodies));
        let rel = delta - motion.delta_pos * remaining;
        // Rotation of a centered disk changes surface velocity but cannot
        // separate and re-enter. Keep spin in the impulse calculation only.
        let sweep_angle = |s: &ShapeRecord2d, arm: Vec2, angle: f32| {
            if matches!(s.shape.primitive(), Shape2d::Circle(c) if c.center + arm == Vec2::ZERO) {
                0.
            } else {
                angle
            }
        };
        let angle = sweep_angle(moving, offset, angle);
        let other_angle = sweep_angle(target, target_arm, motion.signed_angle * remaining);
        let two_sided;
        let shape = if rear {
            two_sided = hooks::two_sided(&target.shape);
            &two_sided
        } else {
            &target.shape
        };
        let relative_center = DVec2::new(
            target_center.x as f64 - center.x as f64,
            target_center.y as f64 - center.y as f64,
        );
        let cast = |from: f32| {
            let rest = 1. - from;
            let shift = rel * from;
            let mut origin = pivot;
            let mut orientation = q;
            if from != 0. {
                origin.p += shift;
                origin.q = (Rot2::from_radians(angle * from) * pivot.q).normalize();
                orientation = (Rot2::from_radians(other_angle * from) * q).normalize();
            }
            let mut hit = cast_relative_2d(
                &moving.shape,
                origin,
                offset,
                rel * rest,
                angle * rest,
                shape,
                relative_center.offset(-shift),
                orientation,
                target_arm,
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
        let approach = (rel + spin(r, angle) - spin(rt, other_angle)).dot(n);
        if last.is_none() && !rear {
            let safe = 0.25 * MIN_SHAPE_THICKNESS_2D;
            let slop_tol = min_f32(0.2 * self.config.linear_slop, safe);
            if angle == 0. && other_angle == 0. && -approach <= slop_tol {
                return None;
            }
            if t == 0. {
                // The discrete solve owns resting contacts only if no point
                // can intrude significantly. A centered disk spins in place.
                let reach = |s: &ShapeRecord2d, arm: Vec2, c: Vec2, angle: f32| {
                    if angle == 0. {
                        return 0.;
                    }
                    let radius = match s.shape.primitive() {
                        Shape2d::Circle(circle) => (arm + circle.center).length(),
                        _ => radius(s.aabb, c),
                    };
                    radius * min_f32(abs_f32(angle), 2.)
                };
                let intrusion = reach(moving, offset, center, angle)
                    + reach(target, target_arm, target_center, other_angle)
                    - rel.dot(n);
                if intrusion <= 0.5 * MIN_SHAPE_THICKNESS_2D {
                    return None;
                }
            }
        } else if t == 0. && approach >= 0. {
            return None;
        }
        // The cast returns one witness, often the first corner of a flat
        // face. Rebuild the patch at TOI in the query COM frame.
        if !rear
            && !matches!(moving.shape.primitive(), Shape2d::Circle(_))
            && !matches!(shape.primitive(), Shape2d::Circle(_))
        {
            let qa = Rot2::from_radians(angle * t) * pivot.q;
            let qb = Rot2::from_radians(other_angle * t) * q;
            let ta = Transform2 {
                p: qa.rotate(offset),
                q: qa,
            };
            let tb = Transform2 {
                p: (target_center - center) - rel * t + qb.rotate(target_arm),
                q: qb,
            };
            let patch = collide_shapes_2d(&moving.shape, ta, shape, tb, 1.0e-5);
            if patch.point_count == 2
                && patch.normal.dot(n) < -0.9999
                && abs_f32(patch.points[0].separation - patch.points[1].separation) <= 1e-5
            {
                let [a, b] = patch.points;
                r = qa.rotate(offset + (a.local_anchor_a + b.local_anchor_a) * 0.5);
                rt = qb.rotate(target_arm + (a.local_anchor_b + b.local_anchor_b) * 0.5);
            }
        }
        hit.target_id = surface.raw();
        let material = SolverContact2d::mixed(
            &self.shapes[a.index as usize],
            &self.shapes[b.index as usize],
        );
        Some(Impact {
            hit,
            a,
            b,
            surface,
            trigger,
            rear,
            material,
            frozen_target,
            target_arm: rt,
            arm: r,
        })
    }
    // Resolve equal-time rear passages before choosing a blocking fixture.
    fn accept_impact(
        &mut self,
        mut impact: Impact,
        hooks: Option<&dyn PhysicsHooks2d>,
    ) -> Result<Option<Impact>, PhysicsError> {
        let s = impact.surface;
        let owner = self.shapes[impact.trigger.index as usize].body_id;
        if hooks::passing(&self.passages, owner, s) {
            return Ok(None);
        }
        if impact.rear {
            self.latch(owner, s, Some(impact.trigger));
            return Ok(None);
        }
        if let Some(h) = hooks {
            let (a, b) = (impact.a, impact.b);
            let n = impact.hit.contact_normal;
            let out = &mut impact.material;
            out.latch_state = hooks::latch_value(&self.latches, a, b);
            h.modify_solver_contacts(
                ContactContext2d {
                    a: (a, self.shapes[a.index as usize].body_id),
                    b: (b, self.shapes[b.index as usize].body_id),
                    normal: if a == s { n } else { -n },
                    continuous: true,
                },
                out,
            );
            out.validate()?;
            hooks::set_latch(&mut self.latches, a, b, out.latch_state);
            if !out.enabled {
                return Ok(None);
            }
        }
        Ok(Some(impact))
    }
}

fn clamp_pose(st: &mut BodyState2d, t: f32) {
    st.delta_pos = st.delta_pos * t;
    st.signed_angle *= t;
    st.delta_rot = Rot2::from_radians(st.signed_angle);
}

impl Impact {
    fn apply(self, a: &BodyData2d, sa: &mut BodyState2d, b: &BodyData2d, sb: &mut BodyState2d) {
        let n = self.hit.contact_normal;
        let (r, rt) = (self.arm, self.target_arm);
        let speed = |sa: &BodyState2d, sb: &BodyState2d| {
            sa.lin_vel + spin(r, sa.ang_vel) - (sb.lin_vel + spin(rt, sb.ang_vel))
        };
        let mass = |v: Vec2| {
            let (x, y) = (r.perp_dot(v), rt.perp_dot(v));
            a.inv_mass + b.inv_mass + a.inv_inertia * x * x + b.inv_inertia * y * y
        };
        let apply = |sa: &mut BodyState2d, sb: &mut BodyState2d, axis: Vec2, impulse: f32| {
            sa.lin_vel += axis * (a.inv_mass * impulse);
            sa.ang_vel += r.perp_dot(axis) * a.inv_inertia * impulse;
            sb.lin_vel -= axis * (b.inv_mass * impulse);
            sb.ang_vel -= rt.perp_dot(axis) * b.inv_inertia * impulse;
        };
        let vn = speed(sa, sb).dot(n);
        if vn < 0. && mass(n) > 0. {
            let impulse = -(1. + self.material.restitution) * vn / mass(n);
            apply(sa, sb, n, impulse);
            let tangent = Vec2::new(n.y, -n.x);
            let limit = self.material.friction * impulse;
            let jt = clamp_f32(
                (self.material.tangent_velocity - speed(sa, sb).dot(tangent)) / mass(tangent),
                -limit,
                limit,
            );
            apply(sa, sb, tangent, jt);
        }
    }
}
