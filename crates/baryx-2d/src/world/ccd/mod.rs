//! Compound CCD. Collect rear traversals and blocking hits on the same timeline.
use super::precision::WidePosition2d;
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
// One impact may park multiple compound fixtures. Charge each other
// trajectory once per event, independent of the fixture count.
const RECAST_BUDGET: u8 = 4;

#[derive(Clone, Debug, Default)]
pub(super) struct RecastScratch {
    counts: Vec<u8>,
    charged: Vec<bool>,
    touched: Vec<usize>,
    woken: Vec<usize>,
    last_slide: Vec<Option<usize>>,
    stopped: Vec<usize>,
}

impl RecastScratch {
    fn finish_event(&mut self) {
        for i in self.touched.drain(..) {
            self.charged[i] = false;
        }
    }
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
    prefix: Vec2,
    previous: Segment,
}
impl Slide {
    fn displacement(self, t: f32) -> Vec2 {
        self.delta * ((t - self.start) / (1. - self.start))
    }
}

#[derive(Clone, Copy, Debug)]
pub(super) struct SensorSweepHit {
    pub toi: f32,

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
    travelled: Vec2,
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
    fixture_position: WidePosition2d,
    delta: Vec2,
    angle: f32,
    elapsed: f32,
    last: Option<u32>,
}
impl FixtureSweep {
    // Rotation requires a COM pivot. For translation the fixture origin is an
    // equivalent pivot and keeps both cores small in the cast's local frame.
    // The physical COM and arm remain untouched for impulse resolution.
    fn cast_frame<P: WorldPos2>(&self, angle: f32) -> (Transform2, Vec2, WidePosition2d) {
        if !P::DOUBLE {
            return (self.pivot, self.offset, DVec2::from(self.pivot.p).into());
        }
        if angle == 0. {
            return (self.start, Vec2::ZERO, self.fixture_position);
        }
        (
            self.pivot,
            self.offset,
            self.fixture_position
                .shifted(self.pivot.q.rotate(self.offset).into()),
        )
    }
}
impl Motion {
    fn fixture<P: WorldPos2>(self, id: u32, w: &World2dCore<P>) -> FixtureSweep {
        let shape = &w.shapes[id as usize];
        let body = &w.bodies[shape.body_id.index as usize];
        let offset = arm(shape, body);
        let (start, fixture_position) = w.sweep_pose(shape, self.rotation, self.travelled);
        let center = if P::DOUBLE {
            fixture_position
                .shifted(start.q.rotate(offset).into())
                .local(w.local_origin())
        } else {
            body.world_center + self.travelled
        };
        FixtureSweep {
            id,
            offset,
            pivot: Transform2 {
                p: center,
                q: start.q,
            },
            fixture_position,
            start,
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
    // Compose before narrowing at free, sliding and frozen poses alike.
    fn sweep_pose(
        &self,
        s: &ShapeRecord2d,
        rotation: Rot2,
        travelled: Vec2,
    ) -> (Transform2, WidePosition2d) {
        let i = s.body_id.index as usize;
        let body = &self.bodies[i];
        let orientation = rotation * body.transform.q;
        let q = orientation * s.local_transform.q;
        if !Pos::DOUBLE {
            let p = body.world_center + travelled + q.rotate(arm(s, body));
            return (Transform2 { p, q }, DVec2::from(p).into());
        }
        let mut frame = self.bodies.fixture_frame(i, self.local_origin(), false);
        frame.body.q = orientation;
        let motion = travelled
            + (body.transform.q.rotate(body.local_center) - orientation.rotate(body.local_center));
        let p = frame
            .wide_position(s.local_transform.p)
            .shifted(-DVec2::from(motion));
        (
            Transform2 {
                p: p.local(self.local_origin()),
                q,
            },
            p,
        )
    }

    // Solver displacement is the full prediction in free flight, then the
    // committed prefix at a slide's start or at the final parked pose.
    fn remaining_motion(&self, i: usize, elapsed: f32) -> Motion {
        let st = self.motion(i).0;
        let mut path = Motion {
            travelled: Vec2::ZERO,
            rotation: st.delta_rot,
            delta: Vec2::ZERO,
            angle: 0.,
            elapsed,
            last: None,
        };
        match self.sweep_segments[i] {
            Segment::Free => {
                path.travelled = st.delta_pos * elapsed;
                path.rotation = Rot2::from_radians(st.signed_angle * elapsed);
                path.delta = st.delta_pos * (1. - elapsed);
                path.angle = st.signed_angle * (1. - elapsed);
            }
            Segment::Slide(id) => {
                let slide = self.slides[id];
                let used = slide.displacement(elapsed);
                path.travelled = st.delta_pos + used;
                path.delta = slide.delta - used;
                path.last = Some(slide.support);
            }
            Segment::Parked => path.travelled = st.delta_pos,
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
