//! Compound CCD. Collect rear traversals and blocking hits on the same timeline.
use super::*;
use alloc::collections::BinaryHeap;

use baryx_foundation::math::clamp_f32;
use baryx_geom2d::{
    MIN_SHAPE_THICKNESS_2D, ShapeCastHit2d, ShapeCastStatus2d, cast_relative_2d, cmp_cast_hit_2d,
};

// Each clamped fixture can invalidate predictions of many other bullets.
// Bound the extra casts per moving body, including all its compound fixtures.
const RECAST_BUDGET: u8 = 16;

#[derive(Clone, Debug, Default)]
pub(super) struct RecastScratch {
    counts: Vec<u8>,
    stopped: Vec<usize>,
}

#[derive(Clone, Copy, Debug)]
pub(super) struct SensorSweepHit {
    pub toi: f32,
    pub moving_body: u32,
    pub other_body: u32,
    pub sensor_shape: ShapeId,
    pub visitor_shape: ShapeId,
    pub sensor_body: BodyId,
    pub visitor_body: BodyId,
    pub sensor_idx: u32,
    pub visitor_idx: u32,
}

#[derive(Clone, Copy, Debug)]
pub(super) struct Impact {
    hit: ShapeCastHit2d,
    local_query: Vec2,
    local_target: Vec2,
    a: ShapeId,
    b: ShapeId,
    surface: ShapeId,
    trigger: ShapeId,
    rear: bool,
    material: SolverContact2d,
    frozen_target: bool,
    target_arm: Vec2,
    support_arm: Vec2,
    arm: Vec2,
}
// BinaryHeap pops the earliest impact, using the same total order as follow-ups.
impl Ord for Impact {
    fn cmp(&self, other: &Self) -> core::cmp::Ordering {
        other
            .hit
            .fraction
            .total_cmp(&self.hit.fraction)
            .then(self.rear.cmp(&other.rear))
            .then_with(|| cmp_cast_hit_2d(&other.hit, &self.hit))
            .then_with(|| other.trigger.raw().cmp(&self.trigger.raw()))
            .then(self.frozen_target.cmp(&other.frozen_target))
    }
}
impl PartialOrd for Impact {
    fn partial_cmp(&self, other: &Self) -> Option<core::cmp::Ordering> {
        Some(self.cmp(other))
    }
}
impl PartialEq for Impact {
    fn eq(&self, other: &Self) -> bool {
        self.cmp(other).is_eq()
    }
}
impl Eq for Impact {}
struct SweepOptions<'a> {
    filter: &'a dyn PureParallelContactFilter,
    hooks: Option<&'a dyn PhysicsHooks2d>,
    bullet: bool,
    fast_static: bool,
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
fn penetration_budget(a: &Shape2d, b: &Shape2d, slop: f32) -> f32 {
    let width = |s: &Shape2d| match s.primitive() {
        Shape2d::Circle(c) => 2. * c.radius,
        Shape2d::Box(b) => 2. * min_f32(b.half_extents.x, b.half_extents.y),
        Shape2d::Capsule(c) => 2. * c.radius,
        // Zero-thickness surfaces allow half the minimum solid thickness,
        // still capped by a quarter of the actual moving shape's width.
        Shape2d::Segment(_) | Shape2d::ChainSegment(_) => 2. * MIN_SHAPE_THICKNESS_2D,
        _ => MIN_SHAPE_THICKNESS_2D,
    };
    min_f32(slop, 0.25 * min_f32(width(a), width(b)))
}

// A separating witness can switch corners during a rotation. Track the
// support envelope in the original contact normal throughout the sweep.
#[derive(Clone, Copy)]
struct Support<'a> {
    shape: &'a Shape2d,
    offset: Vec2,
    rotation: Rot2,
    angle: f32,
}
impl Support<'_> {
    fn local_support(&self, d: Vec2) -> Vec2 {
        match self.shape.primitive() {
            Shape2d::Circle(c) => c.center,
            Shape2d::Box(b) => Vec2::new(
                if d.x >= 0. {
                    b.half_extents.x
                } else {
                    -b.half_extents.x
                },
                if d.y >= 0. {
                    b.half_extents.y
                } else {
                    -b.half_extents.y
                },
            ),
            Shape2d::Capsule(c) => {
                if d.dot(c.a) >= d.dot(c.b) {
                    c.a
                } else {
                    c.b
                }
            }
            Shape2d::Segment(s) => {
                if d.dot(s.a) >= d.dot(s.b) {
                    s.a
                } else {
                    s.b
                }
            }
            Shape2d::ChainSegment(s) => {
                if d.dot(s.a) >= d.dot(s.b) {
                    s.a
                } else {
                    s.b
                }
            }
            Shape2d::Polygon(p) => {
                let mut best = p.vertices()[0];
                let mut best_d = d.dot(best);
                for &v in &p.vertices()[1..] {
                    let dv = d.dot(v);
                    if dv > best_d {
                        best_d = dv;
                        best = v;
                    }
                }
                best
            }
            Shape2d::Scaled(s) => Self {
                shape: s.shape(),
                ..*self
            }
            .local_support(d),
        }
    }
    fn height(&self, n: Vec2, t: f32) -> f32 {
        let q = Rot2::from_radians(self.angle * t) * self.rotation;
        let d = q.inv_rotate(n);
        // Round radii cancel in the difference of two support heights.
        d.dot(self.offset + self.local_support(d))
    }
    fn support_arm(&self, n: Vec2, t: f32) -> Vec2 {
        let q = Rot2::from_radians(self.angle * t) * self.rotation;
        let d = q.inv_rotate(n);
        q.rotate(self.offset + self.local_support(d))
    }
    fn curvature(&self) -> f32 {
        if self.angle == 0. {
            return 0.;
        }
        let bounds = self.shape.compute_aabb(Transform2 {
            p: self.offset,
            q: Rot2::IDENTITY,
        });
        self.angle * self.angle * radius(bounds, Vec2::ZERO)
    }
}
fn fraction_plus_slop(
    hit: &ShapeCastHit2d,
    relative: Vec2,
    (arm, angle): (Vec2, f32),
    (target_arm, target_angle): (Vec2, f32),
    plane_query: Option<Support<'_>>,
    budget: f32,
) -> f32 {
    let rest = 1. - hit.fraction;
    let n = hit.contact_normal;
    if let Some(a) = plane_query {
        let ha = a.height(-n, hit.fraction);
        let intrusion = |u: f32| {
            let t = u * rest;
            let at = hit.fraction + t;
            let dt = Rot2::from_radians(target_angle * t).rotate(target_arm) - target_arm;
            -n.dot(relative * t - dt) + (a.height(-n, at) - ha)
        };
        // Each vertex arc lies below its chord plus this error. Taking the
        // maximum over vertices preserves that upper bound across switches.
        let error = (a.curvature() + target_angle * target_angle * target_arm.length())
            * rest
            * rest
            * 0.125;
        first_crossing(&intrusion, budget, (0., 0.), (1., intrusion(1.)), error, 16)
            .map_or(1., |u| hit.fraction + rest * u)
    } else {
        let intrusion = |u: f32| {
            let t = u * rest;
            let dr = Rot2::from_radians(angle * t).rotate(arm) - arm;
            let dt = Rot2::from_radians(target_angle * t).rotate(target_arm) - target_arm;
            -n.dot(relative * t + dr - dt)
        };
        let error = (angle * angle * arm.length()
            + target_angle * target_angle * target_arm.length())
            * rest
            * rest
            * 0.125;
        first_crossing(&intrusion, budget, (0., 0.), (1., intrusion(1.)), error, 16)
            .map_or(1., |u| hit.fraction + rest * u)
    }
}

// First crossing of a normal displacement budget on one constant-twist arc.
// Linear motion gives Jolt's budget / closing_distance exactly. For rotation,
// the chord error is bounded by max |d''| / 8. Split only ambiguous arcs,
// left first, so an excursion that returns before the endpoint still blocks.
fn first_crossing(
    at: &impl Fn(f32) -> f32,
    budget: f32,
    lo: (f32, f32),
    hi: (f32, f32),
    error: f32,
    depth: u32,
) -> Option<f32> {
    if max_f32(lo.1, hi.1) + error <= budget {
        return None;
    }
    if error == 0. {
        return Some(lo.0 + (hi.0 - lo.0) * ((budget - lo.1) / (hi.1 - lo.1)));
    }
    if depth == 0 {
        return Some(lo.0);
    }
    let t = (lo.0 + hi.0) * 0.5;
    let mid = (t, at(t));
    first_crossing(at, budget, lo, mid, error * 0.25, depth - 1)
        .or_else(|| first_crossing(at, budget, mid, hi, error * 0.25, depth - 1))
}

impl World2d {
    pub(super) fn wake_swept_sleepers(&mut self, dt: f32) {
        if self.sleeping_bvh.committed().leaf_count() == 0 {
            return;
        }
        for leaf in self.awake_bvh.committed().leaves() {
            let s = &self.shapes[leaf.leaf_id as usize];
            let i = s.body_id.index as usize;
            if !s.alive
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
            self.sleeping_bvh.committed().query_aabb_with(
                swept,
                s.filter,
                self.config.simd_mode,
                |other| {
                    let o = &self.shapes[other as usize];
                    let j = o.body_id.index as usize;
                    if !s.is_sensor
                        && !o.is_sensor
                        && contacts::padded_bounds(o.aabb, &self.config).intersects(swept)
                        && !self.ignored.contains(s.body_id, o.body_id)
                        && !self.bodies[j].awake
                        && self
                            .body_slots
                            .get(j)
                            .is_some_and(|v| v.body_type() == BodyType::Dynamic)
                    {
                        self.wake_queue.push(j);
                    }
                },
            );
        }
        self.flush_wakes();
    }
    fn motion(&self, index: usize) -> (BodyState2d, f32) {
        let scratch = &self.solver_scratch;
        let enc = scratch.body_to_encoded[index];
        let i = decode_state_index(enc);
        if is_dynamic_state(enc) {
            let st = scratch.awake_states[i];
            let travel = scratch
                .awake_travel
                .get(i)
                .copied()
                .unwrap_or_else(|| abs_f32(st.signed_angle));
            (st, travel)
        } else {
            (scratch.readonly_states[i], scratch.readonly_travel[i])
        }
    }

    pub(super) fn resolve_sweeps(
        &mut self,
        _dt: f32,
        filter: &dyn PureParallelContactFilter,
        hooks: Option<&dyn PhysicsHooks2d>,
    ) -> Result<(), PhysicsError> {
        let fast_thresh = max_f32(self.config.speculative_distance, self.config.linear_slop);
        let has_fast = self
            .solver_scratch
            .dynamic_awake_bodies
            .iter()
            .any(|&body_idx| {
                let i = body_idx as usize;
                let (st, angular_travel) = self.motion(i);
                let tip_travel = st.delta_pos.length()
                    + min_f32(2.0, angular_travel) * self.bodies[i].max_extent;
                tip_travel > fast_thresh
            });
        if !self.solver_scratch.need_sweep
            && !has_fast
            && self.solver_scratch.readonly_states.len() == 1
        {
            return Ok(());
        }
        // BVHs contain start poses. Include target travel even if neither
        // body's individual sweep intersects the other's starting box.
        let mut region: Option<Aabb2> = None;
        let mut kin_pad = 0.;
        // Each target contributes
        // its own swept box (including angular travel) to the temporary tree.
        self.sweep_leaves.clear();
        for leaf in self.awake_bvh.committed().leaves() {
            let s = &self.shapes[leaf.leaf_id as usize];
            let i = s.body_id.index as usize;
            let (st, travel) = self.motion(i);
            let pad = st.delta_pos.length()
                + min_f32(travel, 2.) * radius(s.aabb, self.bodies[i].world_center);
            let area = bounds(s.aabb, self.bodies[i].world_center, st.delta_pos, travel);
            self.sweep_leaves.push(Bvh4Leaf2d {
                bounds: area,
                ..*leaf
            });
            if !is_dynamic_state(self.solver_scratch.body_to_encoded[i]) && pad > 0. {
                // Sensor motion expands relative queries but cannot carry solids.
                kin_pad = max_f32(kin_pad, pad);
                if !s.is_sensor {
                    region = Some(region.map_or(area, |r| r.union(area)));
                }
            }
        }
        self.sweep_bvh
            .rebuild_sah_with_scratch(&self.sweep_leaves, &mut self.sweep_scratch);
        self.sweep_blocked.clear();
        self.sweep_blocked.resize(self.bodies.len(), false);
        self.final_solid_time.clear();
        self.final_solid_time.resize(self.bodies.len(), 1.0);
        let mut bullets = 0;
        let mut hits = core::mem::take(&mut self.sweep_hits);
        hits.clear();
        let mut sensor_hits = core::mem::take(&mut self.sweep_sensor_hits);
        sensor_hits.clear();
        // Parked bodies have no solver trajectory and must not be woken just
        // to detect a kinematic trigger crossing. Sweep from the moving side.
        if kin_pad > 0. {
            for leaf in &self.sweep_leaves {
                let shape = &self.shapes[leaf.leaf_id as usize];
                let i = shape.body_id.index as usize;
                if is_dynamic_state(self.solver_scratch.body_to_encoded[i]) {
                    continue;
                }
                let (st, angular_travel) = self.motion(i);
                if st.delta_pos == Vec2::ZERO && angular_travel == 0. {
                    continue;
                }
                let body = &self.bodies[i];
                let path = Motion {
                    center: body.world_center,
                    rotation: Rot2::IDENTITY,
                    delta: st.delta_pos,
                    angle: st.signed_angle,
                    elapsed: 0.,
                    last: None,
                };
                let sweep = path.fixture(leaf.leaf_id, shape, body);
                for (tree, kinematic_only) in [
                    (self.sleeping_bvh.committed(), false),
                    (self.static_bvh.committed(), false),
                    (&self.sweep_bvh, true),
                ] {
                    tree.query_aabb_with(
                        leaf.bounds,
                        shape.filter,
                        self.config.simd_mode,
                        |other| {
                            // Awake dynamics already sweep the relative motion below.
                            if kinematic_only
                                && self.body_type(self.shapes[other as usize].body_id)
                                    != Some(BodyType::Kinematic)
                            {
                                return;
                            }
                            if let Some(hit) = self.sensor_sweep_hit(i, sweep, other, filter) {
                                sensor_hits.push(hit);
                            }
                        },
                    );
                }
            }
        }
        for &id in &self.solver_scratch.dynamic_awake_bodies {
            let i = id as usize;
            let bullet = self
                .body_slots
                .get(i)
                .is_some_and(|s| s.flags() & body_flags::IS_BULLET != 0);
            let (st, angular_travel) = self.motion(i);
            if !st.delta_pos.is_finite() {
                continue;
            }
            let tip_travel =
                st.delta_pos.length() + min_f32(2.0, angular_travel) * self.bodies[i].max_extent;
            let fast_static = !bullet && tip_travel > fast_thresh;
            if !bullet && !fast_static && self.one_way_count == 0 && kin_pad == 0. {
                continue;
            }
            bullets += usize::from(bullet);
            let opt = SweepOptions {
                filter,
                hooks,
                bullet,
                fast_static,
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
            self.collect_impacts(i, path, &opt, &mut hits, Some(&mut sensor_hits));
        }
        // Heapify once. Newly clamped targets add individual O(log M) entries
        // without repeatedly sorting the remaining M initial predictions.
        let mut hits = BinaryHeap::from(hits);
        let mut recasts = core::mem::take(&mut self.recasts);
        recasts.counts.clear();
        recasts.counts.resize(self.bodies.len(), 0);
        while let Some(hit) = hits.pop() {
            let i = self.shapes[hit.trigger.index as usize].body_id.index as usize;
            let j = self.shapes[hit.surface.index as usize].body_id.index as usize;
            if self.sweep_blocked[i] || self.sweep_blocked[j] != hit.frozen_target {
                continue;
            }
            let enc = self.solver_scratch.body_to_encoded[i];
            if !is_dynamic_state(enc) {
                continue;
            }
            let Some(hit) = self.accept_impact(hit, hooks)? else {
                continue;
            };
            self.sweep_blocked[i] = true;
            let slot = decode_state_index(enc);
            let mut st = self.solver_scratch.awake_states[slot];
            let t = hit.hit.fraction;
            self.final_solid_time[i] = min_f32(self.final_solid_time[i], t);
            let free = st.delta_pos;
            clamp_pose(&mut st, t);
            let mut target = self.motion(j).0;
            if let Some((impulse, approach)) = hit.apply(
                &self.bodies[i],
                &mut st,
                &self.bodies[j],
                &mut target,
                self.config.restitution_threshold,
            ) {
                self.record_ccd_contact(hit, impulse, approach);
            }
            if self
                .body_slots
                .get(j)
                .is_some_and(|s| s.body_type() == BodyType::Dynamic)
            {
                self.sweep_blocked[j] = true;
                self.final_solid_time[j] = min_f32(self.final_solid_time[j], t);
                let parked = !is_dynamic_state(self.solver_scratch.body_to_encoded[j]);
                let target_slot = self.ensure_sweep_body(j);
                if parked && hit.hit.status != ShapeCastStatus2d::IterationCap {
                    // Keep only the tangential slide past a previously stationary
                    // obstacle. Recast it against the rest of the newly awake island.
                    let n = hit.hit.contact_normal;
                    let remaining = free - st.delta_pos;
                    let slide = free - n * remaining.dot(n);
                    self.follow_support(i, &mut st, hit, slide, filter, hooks)?;
                } else if !parked && !hit.frozen_target {
                    let other = target.delta_pos;
                    clamp_pose(&mut target, t);
                    // At a continuing contact only the closing component is
                    // constrained. Keep the shared and tangential translation.
                    let a = &self.shapes[hit.trigger.index as usize].shape;
                    let b = &self.shapes[hit.surface.index as usize].shape;
                    let n = hit.hit.contact_normal;
                    let budget = penetration_budget(a, b, self.config.linear_slop);
                    if n.dot(st.delta_pos - target.delta_pos).abs() <= budget
                        && hit.hit.status != ShapeCastStatus2d::IterationCap
                    {
                        let (ma, mb) = (self.bodies[i].mobility(), self.bodies[j].mobility());
                        let mass = self.bodies[i].inverse_mass_along(n)
                            + self.bodies[j].inverse_mass_along(n);
                        let shift = if mass > 0. {
                            n * (max_f32(0., n.dot(other - free)) * (1. - t) / mass)
                        } else {
                            Vec2::ZERO
                        };
                        // Recast the retained translation before publishing it.
                        self.follow_support(
                            i,
                            &mut st,
                            hit,
                            free + crate::body::response(shift, ma),
                            filter,
                            hooks,
                        )?;
                        // The other half of a grazing pair also retained translation.
                        // Reverse the support identity so its own path is validated.
                        let mut reverse = hit;
                        core::mem::swap(&mut reverse.trigger, &mut reverse.surface);
                        reverse.hit.contact_normal = -reverse.hit.contact_normal;
                        self.follow_support(
                            j,
                            &mut target,
                            reverse,
                            other - crate::body::response(shift, mb),
                            filter,
                            hooks,
                        )?;
                    }
                }
                self.solver_scratch.awake_states[target_slot] = target;
            } else {
                self.follow_support(i, &mut st, hit, free, filter, hooks)?;
            }
            self.solver_scratch.awake_states[slot] = st;
            if bullets > 0 && t < 1. && self.config.enable_dynamic_ccd {
                let opt = SweepOptions {
                    filter,
                    hooks,
                    bullet: true,
                    fast_static: false,
                    angular_travel: 0.,
                };
                self.recast_clamped(i, t, &opt, &mut hits, &mut recasts);
                if self.sweep_blocked[j] && !hit.frozen_target {
                    self.recast_clamped(j, t, &opt, &mut hits, &mut recasts);
                }
                // Discard unchecked travel. Each newly stopped body becomes a
                // frozen target exactly once, even when a whole queue jams.
                while let Some(body) = recasts.stopped.pop() {
                    let slot = decode_state_index(self.solver_scratch.body_to_encoded[body]);
                    clamp_pose(&mut self.solver_scratch.awake_states[slot], t);
                    self.final_solid_time[body] = t;
                    self.sweep_blocked[body] = true;
                    self.recast_clamped(body, t, &opt, &mut hits, &mut recasts);
                }
            }
        }
        self.sweep_hits = hits.into_vec();
        self.recasts = recasts;
        if let Some(region) = region {
            self.limit_carried_pairs(region, kin_pad, filter, hooks)?;
        }
        // Emit continuous pseudo-hit sensor events (`M4-P0-2`) filtered by finalized solid TOI.
        if !sensor_hits.is_empty() {
            sensor_hits.sort_unstable_by(|a, b| {
                a.sensor_shape
                    .raw()
                    .cmp(&b.sensor_shape.raw())
                    .then(a.visitor_shape.raw().cmp(&b.visitor_shape.raw()))
                    .then(a.toi.to_bits().cmp(&b.toi.to_bits()))
            });
            sensor_hits.dedup_by(|b, a| {
                a.sensor_shape == b.sensor_shape && a.visitor_shape == b.visitor_shape
            });
            sensor_hits.sort_unstable_by(|a, b| {
                a.toi
                    .to_bits()
                    .cmp(&b.toi.to_bits())
                    .then(a.sensor_shape.raw().cmp(&b.sensor_shape.raw()))
                    .then(a.visitor_shape.raw().cmp(&b.visitor_shape.raw()))
            });
            for sh in &sensor_hits {
                let solid_limit = min_f32(
                    self.final_solid_time[sh.moving_body as usize],
                    self.final_solid_time[sh.other_body as usize],
                );
                if sh.toi >= solid_limit {
                    continue;
                }
                let key = ContactKey2d::new(sh.sensor_idx, sh.visitor_idx);
                if self
                    .contacts
                    .binary_search_by_key(&key, |c| c.key)
                    .is_ok_and(|idx| self.contacts[idx].touching)
                {
                    continue;
                }
                let end_tf = |shape_idx: u32| {
                    let s = &self.shapes[shape_idx as usize];
                    let bi = s.body_id.index as usize;
                    let b = &self.bodies[bi];
                    let st = self.motion(bi).0;
                    let q = (st.delta_rot * b.transform.q).normalize() * s.local_transform.q;
                    Transform2 {
                        p: b.world_center + st.delta_pos + q.rotate(arm(s, b)),
                        q,
                    }
                };
                let ss = &self.shapes[sh.sensor_idx as usize];
                let sv = &self.shapes[sh.visitor_idx as usize];
                let end_m = collide_shapes_2d(
                    &ss.shape,
                    end_tf(sh.sensor_idx),
                    &sv.shape,
                    end_tf(sh.visitor_idx),
                    0.0,
                );
                let end_touching =
                    end_m.point_count > 0 && end_m.points().iter().any(|p| p.separation <= 0.0);
                if !end_touching {
                    self.events.sensors.push(SensorEvent {
                        sensor_shape: sh.sensor_shape,
                        visitor_shape: sh.visitor_shape,
                        sensor_body: sh.sensor_body,
                        visitor_body: sh.visitor_body,
                        entered: true,
                    });
                    self.events.sensors.push(SensorEvent {
                        sensor_shape: sh.sensor_shape,
                        visitor_shape: sh.visitor_shape,
                        sensor_body: sh.sensor_body,
                        visitor_body: sh.visitor_body,
                        entered: false,
                    });
                }
            }
        }
        self.sweep_sensor_hits = sensor_hits;
        Ok(())
    }

    fn swept_pose(&self, s: &ShapeRecord2d) -> Transform2 {
        let i = s.body_id.index as usize;
        let body = &self.bodies[i];
        let st = self.motion(i).0;
        let q = st.delta_rot * body.transform.q * s.local_transform.q;
        Transform2 {
            p: body.world_center + st.delta_pos + q.rotate(arm(s, body)),
            q,
        }
    }

    // Motion of a prescribed support can close a whole chain of gaps after
    // the discrete rows were built. Limit excess *normal* displacement at
    // the proposed poses, distributing it by inverse mass, using per-pair
    // swept bounds and static-wall containment (`M4-P1-1`).
    fn limit_carried_pairs(
        &mut self,
        region: Aabb2,
        kin_pad: f32,
        filter: &dyn PureParallelContactFilter,
        hooks: Option<&dyn PhysicsHooks2d>,
    ) -> Result<(), PhysicsError> {
        let mut pairs = core::mem::take(&mut self.candidate_pairs);
        let base = pairs.len();
        let spec_pad = Vec2::splat(max_f32(
            self.config.speculative_distance,
            self.config.linear_slop,
        ));
        // Compute local carried pad ONLY over non-bullet shapes near `region` so distant
        // bullets never bloat queries into O(N^2) all-pairs (`M4-P1-1`).
        let mut local_pad = kin_pad;
        let rough_region = Aabb2::new(
            region.min - Vec2::splat(kin_pad) - spec_pad,
            region.max + Vec2::splat(kin_pad) + spec_pad,
        );
        for leaf in self.awake_bvh.committed().leaves() {
            let s = &self.shapes[leaf.leaf_id as usize];
            if s.is_sensor || s.one_way.is_some() {
                continue;
            }
            let bi = s.body_id.index as usize;
            if self
                .body_slots
                .get(bi)
                .is_some_and(|slot| slot.flags() & body_flags::IS_BULLET != 0)
            {
                continue;
            }
            let (st, travel) = self.motion(bi);
            let swept = bounds(s.aabb, self.bodies[bi].world_center, st.delta_pos, travel);
            if rough_region.intersects(swept) {
                let p = st.delta_pos.length()
                    + min_f32(travel, 2.0) * radius(s.aabb, self.bodies[bi].world_center);
                local_pad = max_f32(local_pad, p);
            }
        }
        let query_pad = Vec2::splat(local_pad) + spec_pad;
        let active_region = Aabb2::new(region.min - query_pad, region.max + query_pad);

        for leaf in self.awake_bvh.committed().leaves() {
            let a = leaf.leaf_id;
            let sa = &self.shapes[a as usize];
            if sa.is_sensor || sa.one_way.is_some() {
                continue;
            }
            let bi_a = sa.body_id.index as usize;
            if self
                .body_slots
                .get(bi_a)
                .is_some_and(|slot| slot.flags() & body_flags::IS_BULLET != 0)
            {
                continue;
            }
            let (st_a, travel_a) = self.motion(bi_a);
            let swept_a = bounds(
                sa.aabb,
                self.bodies[bi_a].world_center,
                st_a.delta_pos,
                travel_a,
            );
            let swept_a_pad = Aabb2::new(swept_a.min - spec_pad, swept_a.max + spec_pad);
            if !active_region.intersects(swept_a_pad) {
                continue;
            }
            let search_a = Aabb2::new(swept_a_pad.min - query_pad, swept_a_pad.max + query_pad);
            self.awake_bvh.committed().query_aabb_with(
                search_a,
                sa.filter,
                self.config.simd_mode,
                |b| {
                    if a >= b {
                        return;
                    }
                    let sb = &self.shapes[b as usize];
                    let bi_b = sb.body_id.index as usize;
                    let key = ContactKey2d::new(a, b);
                    if sb.is_sensor
                        || sb.one_way.is_some()
                        || self
                            .body_slots
                            .get(bi_b)
                            .is_some_and(|slot| slot.flags() & body_flags::IS_BULLET != 0)
                        || self.allowed_pair(key, filter).is_none()
                    {
                        return;
                    }
                    if hooks.is_some() && self.disabled_pairs.binary_search(&key).is_ok() {
                        return;
                    }
                    let (st_b, travel_b) = self.motion(bi_b);
                    let swept_b = bounds(
                        sb.aabb,
                        self.bodies[bi_b].world_center,
                        st_b.delta_pos,
                        travel_b,
                    );
                    if !swept_a_pad.intersects(swept_b) {
                        return;
                    }
                    pairs.push((a, b));
                },
            );
            // Static-wall crusher containment: include static walls overlapping a carried dynamic
            // body's swept bounds so kinematic pistons cannot shove boxes through static walls.
            if is_dynamic_state(self.solver_scratch.body_to_encoded[bi_a]) {
                self.static_bvh.committed().query_aabb_with(
                    swept_a_pad,
                    sa.filter,
                    self.config.simd_mode,
                    |b| {
                        let sb = &self.shapes[b as usize];
                        let key = ContactKey2d::new(a, b);
                        if sb.is_sensor
                            || sb.one_way.is_some()
                            || !swept_a_pad.intersects(sb.aabb)
                            || self.allowed_pair(key, filter).is_none()
                        {
                            return;
                        }
                        if hooks.is_some() && self.disabled_pairs.binary_search(&key).is_ok() {
                            return;
                        }
                        pairs.push((key.shape_a, key.shape_b));
                    },
                );
            }
        }
        pairs[base..].sort_unstable();
        if pairs.len() > base {
            let mut write = base + 1;
            for read in (base + 1)..pairs.len() {
                if pairs[read] != pairs[write - 1] {
                    pairs[write] = pairs[read];
                    write += 1;
                }
            }
            pairs.truncate(write);
        }
        if let Some(hooks) = hooks {
            // The newly appended suffix is unique because the pairs are sorted and deduplicated.
            let cached = self.hook_cache.len();
            for &(a, b) in &pairs[base..] {
                let key = ContactKey2d::new(a, b);
                if let Ok(i) = self.hook_cache[..cached].binary_search_by_key(&key, |e| e.0) {
                    if !self.hook_cache[i].1.enabled {
                        self.disabled_pairs.push(key);
                    }
                    continue;
                }
                let sa = &self.shapes[a as usize];
                let sb = &self.shapes[b as usize];
                let ta = self.swept_pose(sa);
                let tb = self.swept_pose(sb);
                let patch = collide_shapes_2d(&sa.shape, ta, &sb.shape, tb, 0.);
                if patch.point_count == 0 {
                    continue;
                }
                let sid_a = ShapeId::from_raw(a, self.shape_ids.generation_of(a).unwrap_or(0));
                let sid_b = ShapeId::from_raw(b, self.shape_ids.generation_of(b).unwrap_or(0));
                let pair = ContactContext2d {
                    a: (sid_a, sa.body_id),
                    b: (sid_b, sb.body_id),
                    normal: patch.normal,
                    continuous: false,
                };
                let mut out = self.mix_contact_material(sa, sb);
                self.run_impact_hooks(hooks, pair, &mut out)?;
                self.hook_cache.push((key, out));
                if !out.enabled {
                    self.disabled_pairs.push(key);
                }
            }
            if self.hook_cache.len() > cached {
                self.hook_cache.sort_unstable_by_key(|e| e.0);
            }
            self.disabled_pairs.sort_unstable();
        }
        for _ in 0..16 {
            let mut worst = 0.;
            // Resolve dynamic pushes before prescribed walls, including rotating tumblers.
            for static_pass in [false, true] {
                for &(a, b) in &pairs[base..] {
                    if hooks.is_some()
                        && self
                            .disabled_pairs
                            .binary_search(&ContactKey2d::new(a, b))
                            .is_ok()
                    {
                        continue;
                    }
                    let (sa, sb) = (&self.shapes[a as usize], &self.shapes[b as usize]);
                    let has_wall = self
                        .body_slots
                        .get(sa.body_id.index as usize)
                        .is_some_and(|s| s.body_type() != BodyType::Dynamic)
                        || self
                            .body_slots
                            .get(sb.body_id.index as usize)
                            .is_some_and(|s| s.body_type() != BodyType::Dynamic);
                    if has_wall != static_pass {
                        continue;
                    }
                    let pose = |s: &ShapeRecord2d| {
                        let i = s.body_id.index as usize;
                        (
                            self.swept_pose(s),
                            self.solver_scratch.body_to_encoded[i],
                            self.bodies[i].mobility(),
                        )
                    };
                    let (ta, i, ma) = pose(sa);
                    let (tb, j, mb) = pose(sb);
                    if ma + mb == Vec2::ZERO
                        || !sa
                            .shape
                            .compute_aabb(ta)
                            .intersects(sb.shape.compute_aabb(tb))
                    {
                        continue;
                    }
                    let patch = collide_shapes_2d(&sa.shape, ta, &sb.shape, tb, 0.);
                    let depth = patch
                        .points()
                        .iter()
                        .map(|p| -p.separation)
                        .fold(0., max_f32);
                    let excess =
                        depth - penetration_budget(&sa.shape, &sb.shape, self.config.linear_slop);
                    if excess > 0. {
                        worst = max_f32(worst, excess);
                        let mass = crate::body::projected_mass(ma, patch.normal)
                            + crate::body::projected_mass(mb, patch.normal);
                        if mass == 0. {
                            continue;
                        }
                        let shift = patch.normal * (excess / mass);
                        let states = &mut self.solver_scratch.awake_states;
                        if is_dynamic_state(i) {
                            states[decode_state_index(i)].delta_pos -=
                                crate::body::response(shift, ma);
                        }
                        if is_dynamic_state(j) {
                            states[decode_state_index(j)].delta_pos +=
                                crate::body::response(shift, mb);
                        }
                    }
                }
            }
            if worst <= self.config.linear_slop {
                break;
            }
        }
        pairs.truncate(base);
        self.candidate_pairs = pairs;
        Ok(())
    }

    // Other bullets may now strike a body that stopped short of its
    // predicted path. Recast just the unconsumed interval against its TOI pose.
    fn recast_clamped(
        &self,
        index: usize,
        t: f32,
        opt: &SweepOptions<'_>,
        hits: &mut BinaryHeap<Impact>,
        recasts: &mut RecastScratch,
    ) {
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
            let frozen_bounds = target.shape.compute_aabb(Transform2 { p, q });
            let recast = |id| {
                let moving = &self.shapes[id as usize];
                let i = moving.body_id.index as usize;
                if moving.is_sensor
                    || self.sweep_blocked[i]
                    || !is_dynamic_state(self.solver_scratch.body_to_encoded[i])
                    || !self
                        .body_slots
                        .get(i)
                        .is_some_and(|slot| slot.flags() & body_flags::IS_BULLET != 0)
                {
                    return;
                }
                if recasts.counts[i] > RECAST_BUDGET {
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
                if !frozen_bounds.intersects(bounds(
                    moving.shape.compute_aabb(sweep.start),
                    path.center,
                    path.delta,
                    abs_f32(path.angle),
                )) {
                    return;
                }
                if let Some(mut hit) = self.fixture_impact(sweep, other, opt, Some(recasts)) {
                    hit.hit.fraction = t + (1. - t) * hit.hit.fraction;
                    hits.push(hit);
                }
            };
            self.sweep_bvh.query_aabb_with(
                frozen_bounds,
                target.filter,
                self.config.simd_mode,
                recast,
            );
        }
    }

    fn collect_impacts(
        &self,
        idx: usize,
        path: Motion,
        opt: &SweepOptions<'_>,
        hits: &mut Vec<Impact>,
        mut sensor_hits: Option<&mut Vec<SensorSweepHit>>,
    ) {
        let body = self.bodies[idx];
        let mut cursor = body.first_shape;
        while let Some(moving) = self.shapes.get(cursor as usize) {
            let id = cursor;
            cursor = moving.next_body_shape;
            if !moving.alive {
                continue;
            }
            if moving.is_sensor && sensor_hits.is_none() {
                continue;
            }
            let sweep = path.fixture(id, moving, &body);
            let swept = bounds(
                moving.shape.compute_aabb(sweep.start),
                path.center,
                path.delta,
                opt.angular_travel,
            );
            let sweep_sensors = sensor_hits.is_some();
            let mut query = |other| {
                let candidate = &self.shapes[other as usize];
                let i = candidate.body_id.index as usize;
                let st = self.motion(i).0;
                if moving.is_sensor || candidate.is_sensor {
                    if let Some(sh_out) = sensor_hits.as_deref_mut()
                        && (opt.bullet
                            || opt.fast_static
                            || (self
                                .body_slots
                                .get(i)
                                .is_some_and(|slot| slot.body_type() == BodyType::Kinematic)
                                && (st.delta_pos != Vec2::ZERO || st.signed_angle != 0.)))
                        && let Some(sh) = self.sensor_sweep_hit(idx, sweep, other, opt.filter)
                    {
                        sh_out.push(sh);
                    }
                    return;
                }

                if let Some(hit) = self.fixture_impact(sweep, other, opt, None) {
                    hits.push(hit);
                }
            };
            if path.last.is_some() || opt.bullet || opt.fast_static || self.one_way_count != 0 {
                self.static_bvh.committed().query_aabb_with(
                    swept,
                    moving.filter,
                    self.config.simd_mode,
                    &mut query,
                );
            }
            if (opt.bullet && self.config.enable_dynamic_ccd) || (opt.fast_static && sweep_sensors)
            {
                self.sleeping_bvh.committed().query_aabb_with(
                    swept,
                    moving.filter,
                    self.config.simd_mode,
                    &mut query,
                );
            }
            // The sweep tree predates CCD wakes. Their zero-travel leaves now
            // live in the awake tree but have no discrete island index.
            if path.last.is_some() && opt.bullet && self.config.enable_dynamic_ccd {
                self.awake_bvh.committed().query_aabb_with(
                    swept,
                    moving.filter,
                    self.config.simd_mode,
                    |other| {
                        let i = self.shapes[other as usize].body_id.index as usize;
                        if self.dense[i] == u32::MAX
                            && is_dynamic_state(self.solver_scratch.body_to_encoded[i])
                        {
                            query(other);
                        }
                    },
                );
            }
            self.sweep_bvh
                .query_aabb_with(swept, moving.filter, self.config.simd_mode, query);
        }
    }

    fn sensor_sweep_hit(
        &self,
        moving_body: usize,
        sweep: FixtureSweep,
        other: u32,
        filter: &dyn PureParallelContactFilter,
    ) -> Option<SensorSweepHit> {
        let moving = &self.shapes[sweep.id as usize];
        let target = &self.shapes[other as usize];
        let ti = target.body_id.index as usize;
        if target.body_id == moving.body_id || (!moving.is_sensor && !target.is_sensor) {
            return None;
        }
        let key = ContactKey2d::new(sweep.id, other);
        let (sid_a, sid_b) = self.allowed_pair(key, filter)?;
        let (motion, _) = self.motion(ti);
        let tb = &self.bodies[ti];
        let target_arm = arm(target, tb);
        let q = tb.transform.q * target.local_transform.q;
        let rel = sweep.delta - motion.delta_pos;
        let relative_center = DVec2::new(
            tb.world_center.x as f64 - sweep.pivot.p.x as f64,
            tb.world_center.y as f64 - sweep.pivot.p.y as f64,
        );
        let hit = cast_relative_2d(
            &moving.shape,
            sweep.pivot,
            sweep.offset,
            rel,
            sweep.angle,
            &target.shape,
            relative_center,
            q,
            target_arm,
            motion.signed_angle,
            1.0,
            64,
        )?;
        if hit.status != ShapeCastStatus2d::Hit || hit.fraction >= 1.0 {
            return None;
        }
        let (sensor_idx, visitor_idx, sensor_shape, visitor_shape, sensor_body, visitor_body) =
            if self.sensor_is_b(key) == (sweep.id == key.shape_b) {
                let (sm, st) = if sweep.id == key.shape_a {
                    (sid_a, sid_b)
                } else {
                    (sid_b, sid_a)
                };
                (sweep.id, other, sm, st, moving.body_id, target.body_id)
            } else {
                let (st, sm) = if other == key.shape_a {
                    (sid_a, sid_b)
                } else {
                    (sid_b, sid_a)
                };
                (other, sweep.id, st, sm, target.body_id, moving.body_id)
            };
        Some(SensorSweepHit {
            toi: hit.fraction,
            moving_body: moving_body as u32,
            other_body: ti as u32,
            sensor_shape,
            visitor_shape,
            sensor_body,
            visitor_body,
            sensor_idx,
            visitor_idx,
        })
    }

    // Wake publishes the entire circular sleep list into the awake tree.
    // Append the same suffix to the solver so finalization consumes each wake once.
    fn ensure_sweep_body(&mut self, index: usize) -> usize {
        if !is_dynamic_state(self.solver_scratch.body_to_encoded[index]) {
            let start = self.active.len();
            self.wake_body_internal(index);
            let scratch = &mut self.solver_scratch;
            for &i in &self.active[start..] {
                scratch.body_to_encoded[i] =
                    encode_dynamic_state(scratch.awake_states.len() as u32);
                scratch.dynamic_awake_bodies.push(i as u32);
                scratch.awake_states.push(BodyState2d::default());
                if !scratch.awake_travel.is_empty() {
                    scratch.awake_travel.push(0.);
                }
            }
        }
        decode_state_index(self.solver_scratch.body_to_encoded[index])
    }

    // A moving support may carry us into another obstacle. Sweep that
    // displacement too, stopping conservatively on an opposing plane.
    fn follow_support(
        &mut self,
        i: usize,
        st: &mut BodyState2d,
        mut impact: Impact,
        free: Vec2,
        filter: &dyn PureParallelContactFilter,
        hooks: Option<&dyn PhysicsHooks2d>,
    ) -> Result<(), PhysicsError> {
        let opt = &SweepOptions {
            filter,
            hooks,
            bullet: self
                .body_slots
                .get(i)
                .is_some_and(|slot| slot.flags() & body_flags::IS_BULLET != 0),
            fast_static: false,
            angular_travel: 0.,
        };
        let mut elapsed = impact.hit.fraction;
        for _ in 1..4 {
            let n = impact.hit.contact_normal;
            let j = self.shapes[impact.surface.index as usize].body_id.index as usize;
            let target = self.motion(j).0;
            let turn = Rot2::from_radians(target.signed_angle * (1. - elapsed));
            let remaining = target.delta_pos * (1. - elapsed) + turn.rotate(impact.support_arm)
                - impact.support_arm;
            let delta = match self.body_type(self.shapes[impact.surface.index as usize].body_id) {
                Some(BodyType::Dynamic) => free - st.delta_pos,
                Some(BodyType::Kinematic) => {
                    let motion = if impact.hit.status == ShapeCastStatus2d::IterationCap {
                        Vec2::ZERO
                    } else {
                        free - st.delta_pos
                    };
                    motion + n * max_f32(0., n.dot(remaining - motion))
                }
                _ => break,
            };
            let delta = self.bodies[i].linear_locks.mask(delta);
            if delta == Vec2::ZERO {
                break;
            }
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
            self.collect_impacts(i, path, opt, &mut hits, None);
            hits.sort_unstable_by(|a, b| b.cmp(a));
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
            let mut target = self.motion(j).0;
            if let Some((impulse, approach)) = impact.apply(
                &self.bodies[i],
                st,
                &self.bodies[j],
                &mut target,
                self.config.restitution_threshold,
            ) {
                self.record_ccd_contact(impact, impulse, approach);
            }
            if self
                .body_slots
                .get(j)
                .is_some_and(|s| s.body_type() == BodyType::Dynamic)
            {
                let slot = self.ensure_sweep_body(j);
                if !impact.frozen_target {
                    clamp_pose(&mut target, elapsed);
                }
                self.solver_scratch.awake_states[slot] = target;
                self.sweep_blocked[j] = true;
                self.final_solid_time[j] = min_f32(self.final_solid_time[j], elapsed);
            }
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
        recasts: Option<&mut RecastScratch>,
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
            || (slot.body_type() == BodyType::Dynamic
                && (!opt.bullet || !self.config.enable_dynamic_ccd))
        {
            return None;
        }
        // Only one direction owns a pair of awake bullets. A parked or
        // already clamped target does not initiate a sweep of its own.
        if opt.bullet
            && last.is_none()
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
            && !opt.fast_static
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
        // Charge only eligible pairs, including the one that triggers a conservative stop.
        if let Some(recasts) = recasts {
            let i = moving.body_id.index as usize;
            recasts.counts[i] += 1;
            if recasts.counts[i] > RECAST_BUDGET {
                recasts.stopped.push(i);
                return None;
            }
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
        let query_angle = angle;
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
        // The cast holds the target center fixed. Save body-local witnesses before
        // adjusting solver arms, then restore the shared translation for world points.
        let local_anchor = |s: &ShapeRecord2d, q: Rot2, r: Vec2| {
            let body = &self.bodies[s.body_id.index as usize];
            body.local_center + s.local_transform.q.rotate(q.inv_rotate(r))
        };
        let mut local_query =
            local_anchor(moving, Rot2::from_radians(query_angle * t) * pivot.q, r);
        let local_target = local_anchor(
            target,
            Rot2::from_radians(motion.signed_angle * remaining * t) * q,
            rt,
        );
        let translation = motion.delta_pos * (remaining * t);
        hit.witness_query += translation;
        hit.witness_target += translation;
        if slot.body_type() == BodyType::Static
            && self.static_bvh.committed().leaf_count() > 1
            && !rear
        {
            let q = Rot2::from_radians(angle * t) * pivot.q;
            let pose = Transform2 {
                p: center + delta * t + q.rotate(offset),
                q,
            };
            if self.hidden_edge(id, pose, other, hit, opt.filter) {
                return None;
            }
        }
        let mut switched_corner = false;
        let mut support_arm = rt;
        if rear {
            if t == 0. && (rel + spin(r, angle) - spin(rt, other_angle)).dot(n) >= 0. {
                return None;
            }
        } else {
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
                    local_query =
                        local_anchor(moving, Rot2::from_radians(query_angle * allow) * pivot.q, r);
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
        // face. Rebuild the patch at TOI in the query COM frame.
        if !rear
            && !switched_corner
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
            frozen_target,
            target_arm: rt,
            support_arm,
            arm: r,
        })
    }
    // Only run these callbacks once a pair reaches the front of the TOI queue
    // or a carried pair actually intersects at the end of the sweep.
    fn run_impact_hooks(
        &mut self,
        hooks: &dyn PhysicsHooks2d,
        pair: ContactContext2d,
        out: &mut SolverContact2d,
    ) -> Result<(), PhysicsError> {
        let (a, b) = (pair.a.0, pair.b.0);
        out.latch_state = hooks::latch_value(&self.latches, a, b);
        hooks.modify_solver_contacts(pair, out);
        out.validate()?;
        if out.enabled {
            let mut latch = out.latch_state;
            hooks.ordered_pre_solve(pair, out, &mut latch);
            out.latch_state = latch;
            out.validate()?;
        }
        hooks::set_latch(&mut self.latches, a, b, out.latch_state);
        Ok(())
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
            let key = ContactKey2d::new(a.index, b.index);
            // A moving support may also reach the carried-pair pass. Keep the
            // decision (including a veto) in the same sorted cache as discrete pairs.
            match self.hook_cache.binary_search_by_key(&key, |e| e.0) {
                Ok(i) => impact.material = self.hook_cache[i].1,
                Err(i) => {
                    let pair = ContactContext2d {
                        a: (a, self.shapes[a.index as usize].body_id),
                        b: (b, self.shapes[b.index as usize].body_id),
                        normal: impact.normal(),
                        continuous: true,
                    };
                    self.run_impact_hooks(h, pair, &mut impact.material)?;
                    self.hook_cache.insert(i, (key, impact.material));
                }
            }
            if !impact.material.enabled {
                return Ok(None);
            }
        }
        Ok(Some(impact))
    }

    fn record_ccd_contact(&mut self, impact: Impact, impulse: f32, approach: f32) {
        let key = ContactKey2d::new(impact.a.index, impact.b.index);
        match self.contacts.binary_search_by_key(&key, |c| c.key) {
            Ok(idx) => {
                let c = &mut self.contacts[idx];
                c.touching = true;
                c.total_normal_impulse += impulse;
                c.max_approach_speed = max_f32(c.max_approach_speed, approach);
            }
            Err(idx) => {
                let (sa, sb) = (
                    &self.shapes[impact.a.index as usize],
                    &self.shapes[impact.b.index as usize],
                );
                let was_touching = self
                    .next_contacts
                    .binary_search_by_key(&key, |c| c.key)
                    .ok()
                    .is_some_and(|prev| self.next_contacts[prev].touching);
                self.contacts.insert(
                    idx,
                    ContactRecord2d {
                        last_h: 0.0,
                        retired: false,
                        key,
                        shape_a: impact.a,
                        shape_b: impact.b,
                        body_a: sa.body_id,
                        body_b: sb.body_id,
                        manifold: impact.manifold(),
                        friction: impact.material.friction,
                        restitution: impact.material.restitution,
                        rolling_resistance: max_f32(sa.rolling_resistance, sb.rolling_resistance),
                        tangent_speed: impact.material.tangent_velocity,
                        has_manifold: true,
                        touching: true,
                        was_touching,
                        is_sensor: false,
                        sensor_is_b: false,
                        enable_hit_events: sa.enable_hit_events || sb.enable_hit_events,
                        max_approach_speed: approach,
                        total_normal_impulse: impulse,
                    },
                );
            }
        }
    }
}

fn clamp_pose(st: &mut BodyState2d, t: f32) {
    st.delta_pos = st.delta_pos * t;
    st.signed_angle *= t;
    st.delta_rot = Rot2::from_radians(st.signed_angle);
}

impl Impact {
    fn normal(&self) -> Vec2 {
        if self.a == self.surface {
            self.hit.contact_normal
        } else {
            -self.hit.contact_normal
        }
    }

    fn manifold(&self) -> baryx_geom2d::Manifold2d {
        let (local_anchor_a, local_anchor_b) = if self.a == self.trigger {
            (self.local_query, self.local_target)
        } else {
            (self.local_target, self.local_query)
        };
        let point = baryx_geom2d::ManifoldPoint2d {
            local_anchor_a,
            local_anchor_b,
            point: self.hit.witness_query * 0.5 + self.hit.witness_target * 0.5,
            separation: self.hit.separation,
            feature_id: self.hit.feature,
            ..Default::default()
        };
        baryx_geom2d::Manifold2d {
            normal: self.normal(),
            point_count: 1,
            points: [point, Default::default()],
            ..Default::default()
        }
    }

    fn apply(
        self,
        a: &BodyData2d,
        sa: &mut BodyState2d,
        b: &BodyData2d,
        sb: &mut BodyState2d,
        threshold: f32,
    ) -> Option<(f32, f32)> {
        let n = self.hit.contact_normal;
        let (r, rt) = (self.arm, self.target_arm);
        let speed = |sa: &BodyState2d, sb: &BodyState2d| {
            sa.lin_vel + spin(r, sa.ang_vel) - (sb.lin_vel + spin(rt, sb.ang_vel))
        };
        let mass = |v: Vec2| {
            let (x, y) = (r.perp_dot(v), rt.perp_dot(v));
            a.inverse_mass_along(v)
                + b.inverse_mass_along(v)
                + a.inv_inertia * x * x
                + b.inv_inertia * y * y
        };
        let apply = |sa: &mut BodyState2d, sb: &mut BodyState2d, axis: Vec2, impulse: f32| {
            sa.lin_vel += a.linear_locks.mask(axis) * (a.inv_mass * impulse);
            sa.ang_vel += r.perp_dot(axis) * a.inv_inertia * impulse;
            sb.lin_vel -= b.linear_locks.mask(axis) * (b.inv_mass * impulse);
            sb.ang_vel -= rt.perp_dot(axis) * b.inv_inertia * impulse;
        };
        let vn = speed(sa, sb).dot(n);
        if vn < 0. && mass(n) > 0. {
            let e = if -vn >= threshold {
                self.material.restitution
            } else {
                0.
            };
            let impulse = -(1. + e) * vn / mass(n);
            apply(sa, sb, n, impulse);
            let tangent = Vec2::new(n.y, -n.x);
            let limit = self.material.friction * impulse;
            if mass(tangent) == 0. {
                return Some((impulse, -vn));
            }
            let jt = clamp_f32(
                (self.material.tangent_velocity - speed(sa, sb).dot(tangent)) / mass(tangent),
                -limit,
                limit,
            );
            apply(sa, sb, tangent, jt);
            return Some((impulse, -vn));
        }
        None
    }
}
#[test]
fn switching_corner_preserves_plunging_arm() {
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
    let floor = add(BodyDesc2d::static_at(Vec2::new(0., -0.5)), 0.2, 0.5);
    let s = add(BodyDesc2d::dynamic_at(Vec2::Y * 0.5), 1., 0.5);
    w.solver_scratch
        .body_to_encoded
        .resize(2, STATIC_DUMMY_ENCODED);
    w.solver_scratch
        .readonly_states
        .push(BodyState2d::default());
    w.solver_scratch.readonly_travel.push(0.);
    w.sweep_blocked.resize(2, false);
    let opt = SweepOptions {
        filter: &AllowAllContactFilter,
        hooks: None,
        bullet: true,
        fast_static: false,
        angular_travel: 0.3,
    };
    for angle in [-0.3, 0.3] {
        let path = Motion {
            center: Vec2::Y * 0.5,
            rotation: Rot2::IDENTITY,
            delta: Vec2::ZERO,
            angle,
            elapsed: 0.,
            last: None,
        };
        let shape = &w.shapes[s.index as usize];
        let sweep = path.fixture(s.index, shape, &w.bodies[shape.body_id.index as usize]);
        let impact = w.fixture_impact(sweep, floor.index, &opt, None).unwrap();
        assert!(impact.hit.fraction > 0.001);
        assert!(impact.arm.x * angle < -0.25, "{impact:?}");
    }
}
