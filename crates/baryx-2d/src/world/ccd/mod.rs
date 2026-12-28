//! Compound CCD. Collect rear traversals and blocking hits on the same timeline.
use super::*;
use alloc::collections::BinaryHeap;

use baryx_foundation::math::clamp_f32;
use baryx_geom2d::{
    MIN_SHAPE_THICKNESS_2D, ShapeCastHit2d, ShapeCastStatus2d, cast_relative_2d, cmp_cast_hit_2d,
};

mod carried;
mod merge;
mod pipeline;
mod search;
mod swept;
use swept::penetration_budget;
// Each clamped fixture can invalidate predictions of many other bullets.
// Bound the extra casts per moving body, including all its compound fixtures.
const RECAST_BUDGET: u8 = 4;

#[derive(Clone, Debug, Default)]
pub(super) struct RecastScratch {
    counts: Vec<u8>,
    stopped: Vec<usize>,
}

// A queued prediction is valid only while both trajectory segments survive.
// Each new slide has a distinct index, even for two impacts at the same TOI.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub(super) enum Segment {
    Free,
    Slide(usize),
    Parked,
}

#[derive(Clone, Copy, Debug)]
pub(super) struct Slide {
    body: usize,
    start: f32,
    end: f32,
    delta: Vec2,
    free: Vec2,
    support: u32,
    depth: u8,
}
impl Slide {
    fn displacement(self, t: f32) -> Vec2 {
        self.delta * ((t - self.start) / (1. - self.start))
    }
}

#[derive(Clone, Copy, Debug)]
pub(super) struct SensorSweepHit {
    pub toi: f32,
    segments: [Segment; 2],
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
    segments: [Segment; 2],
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
            .then(self.segments.cmp(&other.segments))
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
impl<Pos: WorldPos2> storage::World2d<Pos> {
    // Solver displacement is the full prediction in free flight, then the
    // committed prefix at a slide's start or at the final parked pose.
    fn remaining_motion(&self, i: usize, elapsed: f32) -> Motion {
        let st = self.motion(i).0;
        let mut path = Motion {
            center: self.bodies[i].world_center,
            rotation: st.delta_rot,
            delta: Vec2::ZERO,
            angle: 0.,
            elapsed,
            last: None,
        };
        match self.sweep_segments[i] {
            Segment::Free => {
                path.center += st.delta_pos * elapsed;
                path.rotation = Rot2::from_radians(st.signed_angle * elapsed);
                path.delta = st.delta_pos * (1. - elapsed);
                path.angle = st.signed_angle * (1. - elapsed);
            }
            Segment::Slide(id) => {
                let slide = self.slides[id];
                let used = slide.displacement(elapsed);
                path.center += st.delta_pos + used;
                path.delta = slide.delta - used;
                path.last = Some(slide.support);
            }
            Segment::Parked => path.center += st.delta_pos,
        }
        path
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
}

fn clamp_pose(st: &mut BodyState2d, t: f32) {
    st.delta_pos = st.delta_pos * t;
    st.signed_angle *= t;
    st.delta_rot = Rot2::from_radians(st.signed_angle);
}
