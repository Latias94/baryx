//! Compound CCD. Collect rear traversals and blocking hits on the same timeline.
use super::*;
use baryx_foundation::math::clamp_f32;
use baryx_geom2d::{ShapeCastHit2d, ShapeCastStatus2d, cast_relative_2d, cmp_cast_hit_2d};
#[derive(Clone, Copy, Debug)]
pub(super) struct Impact {
    hit: ShapeCastHit2d,
    a: ShapeId,
    b: ShapeId,
    surface: ShapeId,
    trigger: ShapeId,
    rear: bool,
    material: SolverContact2d,
    target_velocity: Vec2,
    arm: Vec2,
}
pub(super) struct SweepOptions<'a> {
    pub dt: f32,
    pub filter: &'a dyn PureParallelContactFilter,
    pub hooks: Option<&'a dyn PhysicsHooks2d>,
    pub bullet: bool,
    pub kinematic_pad: Vec2,
    pub angular_travel: f32,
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
    pub(super) fn kinematic_padding(&self) -> Vec2 {
        let mut pad = 0.;
        if self.solver_scratch.readonly_states.len() > 1 {
            for leaf in &self.awake_leaves_scratch {
                let s = &self.shapes[leaf.leaf_id as usize];
                if s.is_sensor {
                    continue;
                }
                let i = s.body_id.index as usize;
                let enc = self.solver_scratch.body_to_encoded[i];
                if is_dynamic_state(enc) || enc == STATIC_DUMMY_ENCODED {
                    continue;
                }
                let st = self.solver_scratch.readonly_states[decode_state_index(enc)];
                pad = max_f32(
                    pad,
                    st.delta_pos.length()
                        + min_f32(
                            self.solver_scratch.readonly_travel[decode_state_index(enc)],
                            2.,
                        ) * radius(s.aabb, self.bodies[i].world_center),
                );
            }
        }
        Vec2::splat(pad)
    }
    pub(super) fn sweep_motion(
        &mut self,
        idx: usize,
        mut st: BodyState2d,
        opt: SweepOptions<'_>,
    ) -> Result<BodyState2d, PhysicsError> {
        let body = self.bodies[idx];
        let mut delta = st.delta_pos;
        let mut angle = st.signed_angle;
        let mut elapsed = 0.;
        let mut last = None;
        st.delta_pos = Vec2::ZERO;
        let mut rotation = Rot2::IDENTITY;
        for pass in 0..4 {
            let remaining = 1. - elapsed;
            let center = body.world_center + st.delta_pos;
            let mut hits = core::mem::take(&mut self.sweep_hits);
            hits.clear();
            let mut cursor = body.first_shape;
            while let Some(moving) = self.shapes.get(cursor as usize) {
                let id = cursor;
                cursor = moving.next_body_shape;
                if !moving.alive || moving.is_sensor {
                    continue;
                }
                let pivot = Transform2 {
                    p: center,
                    q: rotation * body.transform.q * moving.local_transform.q,
                };
                let offset = arm(moving, &body);
                let start = Transform2 {
                    p: center + pivot.q.rotate(offset),
                    q: pivot.q,
                };
                let swept = bounds(
                    moving.shape.compute_aabb(start),
                    center,
                    delta,
                    if pass == 0 { opt.angular_travel } else { 0. },
                );
                let sweep = FixtureSweep {
                    id,
                    offset,
                    start,
                    pivot,
                    delta,
                    angle,
                    elapsed,
                    last,
                };
                let mut visit = |other| {
                    if let Some(hit) = self.fixture_impact(sweep, other, &opt) {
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
                    Aabb2::new(swept.min - opt.kinematic_pad, swept.max + opt.kinematic_pad),
                    moving.filter,
                    self.config.simd_mode,
                    visit,
                );
            }
            self.sweep_hits = hits;
            self.sweep_hits.sort_unstable_by(|a, b| {
                a.hit
                    .fraction
                    .total_cmp(&b.hit.fraction)
                    .then(b.rear.cmp(&a.rear))
                    .then(cmp_cast_hit_2d(&a.hit, &b.hit))
                    .then(a.trigger.raw().cmp(&b.trigger.raw()))
            });
            let best = self.first_impact(opt.hooks)?;
            let Some(impact) = best else {
                st.delta_pos += delta;
                break;
            };
            let t = impact.hit.fraction;
            let n = impact.hit.contact_normal;
            st.delta_pos += delta * t;
            if pass == 0 {
                rotation = Rot2::from_radians(angle * t);
                st.delta_rot = rotation;
            }
            elapsed += t * remaining;
            impact.apply(&body, &mut st);
            // A moving support may carry us into another obstacle. Sweep that
            // displacement too, stopping conservatively on an opposing plane.
            let push = impact.target_velocity.dot(n) * opt.dt * (1. - elapsed);
            if push <= 0. || (pass > 0 && delta.dot(n) < 0.) {
                break;
            }
            delta = n * push;
            angle = 0.;
            last = Some(impact.surface.index);
        }
        Ok(st)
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
        let remaining = 1. - elapsed;
        let center = pivot.p;
        let target = &self.shapes[other as usize];
        let ti = target.body_id.index as usize;
        let enc = self.solver_scratch.body_to_encoded[ti];
        if target.is_sensor
            || Some(other) == last
            || self
                .body_slots
                .get(ti)
                .is_none_or(|s| s.body_type() == BodyType::Dynamic)
        {
            return None;
        }
        let motion = self.solver_scratch.readonly_states[decode_state_index(enc)];
        let travel = self.solver_scratch.readonly_travel[decode_state_index(enc)];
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
        if last.is_none()
            && !opt.bullet
            && !rear
            && travel == 0.
            && motion.delta_pos == Vec2::ZERO
            && moving.aabb.intersects(target.aabb)
            && collide_shapes_2d(&moving.shape, start, &target.shape, tf, 0.).point_count > 0
        {
            return None;
        }
        let rel = delta - motion.delta_pos * remaining;
        let other_angle = motion.signed_angle * remaining;
        let two_sided;
        let shape = if rear {
            two_sided = hooks::two_sided(&target.shape);
            &two_sided
        } else {
            &target.shape
        };
        let mut hit = cast_relative_2d(
            &moving.shape,
            pivot,
            offset,
            rel,
            angle,
            shape,
            DVec2::new(
                target_center.x as f64 - center.x as f64,
                target_center.y as f64 - center.y as f64,
            ),
            q,
            target_arm,
            other_angle,
            1.,
            128,
        )?;
        if matches!(
            hit.status,
            ShapeCastStatus2d::Separating | ShapeCastStatus2d::ZeroMotion
        ) || (rear && hit.status == ShapeCastStatus2d::IterationCap)
        {
            return None;
        }
        let n = hit.contact_normal;
        let r = hit.witness_query - center - rel * hit.fraction;
        let rt = hit.witness_target - target_center;
        if hit.fraction == 0. && (rel + spin(r, angle) - spin(rt, other_angle)).dot(n) >= 0. {
            return None;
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
            target_velocity: motion.lin_vel + spin(rt, motion.ang_vel),
            arm: r,
        })
    }
    // Resolve equal-time rear passages before choosing a blocking fixture.
    fn first_impact(
        &mut self,
        hooks: Option<&dyn PhysicsHooks2d>,
    ) -> Result<Option<Impact>, PhysicsError> {
        for i in 0..self.sweep_hits.len() {
            let mut impact = self.sweep_hits[i];
            let s = impact.surface;
            let owner = self.shapes[impact.trigger.index as usize].body_id;
            if hooks::passing(&self.passages, owner, s) {
                continue;
            }
            if impact.rear {
                self.latch(owner, s, Some(impact.trigger));
                continue;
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
                    continue;
                }
            }
            return Ok(Some(impact));
        }
        Ok(None)
    }
}
impl Impact {
    fn apply(self, body: &BodyData2d, st: &mut BodyState2d) {
        let n = self.hit.contact_normal;
        let contact = self.material;
        let r = self.arm;
        let speed = |st: BodyState2d| st.lin_vel + spin(r, st.ang_vel) - self.target_velocity;
        let mass = |v: Vec2| {
            let cross = r.perp_dot(v);
            body.inv_mass + body.inv_inertia * cross * cross
        };
        let vn = speed(*st).dot(n);
        if vn < 0. && mass(n) > 0. {
            let impulse = -(1. + contact.restitution) * vn / mass(n);
            st.lin_vel += n * (body.inv_mass * impulse);
            st.ang_vel += r.perp_dot(n) * body.inv_inertia * impulse;
            let tangent = Vec2::new(n.y, -n.x);
            let limit = contact.friction * impulse;
            let jt = clamp_f32(
                (contact.tangent_velocity - speed(*st).dot(tangent)) / mass(tangent),
                -limit,
                limit,
            );
            st.lin_vel += tangent * (body.inv_mass * jt);
            st.ang_vel += r.perp_dot(tangent) * body.inv_inertia * jt;
        }
    }
}
