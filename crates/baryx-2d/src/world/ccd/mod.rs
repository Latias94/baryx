//! Compound CCD. Collect rear traversals and blocking hits on the same timeline.
use super::precision::WidePosition2d;
use super::*;
use alloc::collections::BinaryHeap;

use baryx_foundation::math::clamp_f32;
#[cfg(test)]
use baryx_geom2d::cast_relative_2d;
use baryx_geom2d::{MIN_SHAPE_THICKNESS_2D, ShapeCastHit2d, ShapeCastStatus2d};

#[cfg(test)]
mod audit_tests;
mod carried;
mod merge;
mod pipeline;
mod search;
mod swept;
#[cfg(test)]
mod tests;
use swept::penetration_budget;
// One impact may park multiple compound fixtures. Charge each other
// trajectory once per event, independent of the fixture count.
const RECAST_BUDGET: u8 = 4;
pub(super) const CCD_BLOCK: usize = 64;
pub(super) const KINEMATIC_LINEAR_LIMIT: usize = 16;

#[inline]
pub(super) fn empty_aabb() -> Aabb2 {
    Aabb2::new(Vec2::splat(f32::INFINITY), Vec2::splat(f32::NEG_INFINITY))
}

/// Static solid CCD threshold matching Box2D v3 (`0.5 * minExtent = 0.25 * width`)
/// and 3D `ccd::sweep_threshold`.
pub(in crate::world) fn sweep_threshold_2d(shape: &Shape2d) -> f32 {
    shape_width_2d(shape) * 0.25
}

fn shape_width_2d(shape: &Shape2d) -> f32 {
    match shape.baked() {
        Shape2d::Circle(c) => 2.0 * c.radius,
        Shape2d::Box(b) => 2.0 * min_f32(b.half_extents.x, b.half_extents.y),
        Shape2d::Capsule(c) => 2.0 * c.radius,
        Shape2d::Polygon(p) => {
            let verts = p.vertices();
            if verts.len() < 3 {
                return 0.0;
            }
            let mut min_w = f32::INFINITY;
            for i in 0..verts.len() {
                let n = p.normals[i];
                let mut lo = f32::INFINITY;
                let mut hi = f32::NEG_INFINITY;
                for &v in verts {
                    let d = v.dot(n);
                    lo = min_f32(lo, d);
                    hi = max_f32(hi, d);
                }
                min_w = min_f32(min_w, (hi - lo) + 2.0 * p.radius);
            }
            min_w
        }
        Shape2d::Segment(_) | Shape2d::ChainSegment(_) | Shape2d::Scaled(_) => f32::INFINITY,
    }
}

#[derive(Clone, Copy, Debug)]
pub(super) struct KinematicLeaf {
    pub shape_id: u32,
    pub filter: CollisionFilter,
    pub moving: bool,
    pub swept_aabb: Aabb2,
    pub end_aabb: Aabb2,
    pub body_center: Vec2,
    pub delta: Vec2,
    pub signed_angle: f32,
    pub start_pose: Transform2,
    pub end_pose: Transform2,
    pub box_half_extents: Option<Vec2>,
    pub local_offset: Vec2,
    pub arm_len: f32,
}

#[derive(Clone, Debug, Default)]
pub(super) struct ActiveRecasts {
    pub counts: Vec<u8>,
    pub charged: Vec<bool>,
    pub touched: Vec<usize>,
    pub woken: Vec<usize>,
    pub stopped: Vec<usize>,
}

impl ActiveRecasts {
    pub(super) fn finish_event(&mut self) {
        for i in self.touched.drain(..) {
            self.charged[i] = false;
        }
    }
}

#[derive(Clone, Debug, Default)]
pub(super) struct CcdExtraScratch {
    near_kinematic: Vec<bool>,
    wall_visitors: Vec<(usize, u32)>,
    pub kinematic_leaves: Vec<KinematicLeaf>,
    pub kinematic_bvh_leaves: Vec<Bvh4Leaf2d>,
    pub kinematic_bvh: Bvh4Tree2d,
    pub sweep_chunks: Vec<Vec<Impact>>,
    pub(super) solved: Vec<(ContactContext2d, Option<ContactImpulse2d>)>,
    impacts: Vec<Impact>,
    contact_order: Vec<(ContactKey2d, usize)>,
    pub blocked_bounds: Vec<Aabb2>,
    carried: carried::CarriedFrontier,
}

#[derive(Clone, Debug, Default)]
pub(super) struct RecastScratch {
    pub(super) counts: Vec<u8>,
    charged: Vec<bool>,
    touched: Vec<usize>,
    pub(super) woken: Vec<usize>,
    last_slide: Vec<Option<usize>>,
    stopped: Vec<usize>,
    pub(super) extra: Box<CcdExtraScratch>,
}

fn reserve_vec<T>(v: &mut Vec<T>, count: usize) -> Result<(), PhysicsError> {
    v.try_reserve(count.saturating_sub(v.len()))
        .map_err(|_| PhysicsError::CapacityExceeded)
}

impl RecastScratch {
    pub(super) fn take_active(&mut self) -> ActiveRecasts {
        ActiveRecasts {
            counts: core::mem::take(&mut self.counts),
            charged: core::mem::take(&mut self.charged),
            touched: core::mem::take(&mut self.touched),
            woken: core::mem::take(&mut self.woken),
            stopped: core::mem::take(&mut self.stopped),
        }
    }

    pub(super) fn restore_active(&mut self, active: ActiveRecasts) {
        self.counts = active.counts;
        self.charged = active.charged;
        self.touched = active.touched;
        self.woken = active.woken;
        self.stopped = active.stopped;
    }

    pub(in crate::world) fn try_reserve(
        &mut self,
        bodies: usize,
        shapes: usize,
        pairs: usize,
    ) -> Result<(), PhysicsError> {
        reserve_vec(&mut self.counts, bodies)?;
        reserve_vec(&mut self.charged, bodies)?;
        reserve_vec(&mut self.touched, bodies)?;
        reserve_vec(&mut self.woken, bodies)?;
        reserve_vec(&mut self.last_slide, bodies)?;
        reserve_vec(&mut self.stopped, bodies)?;
        reserve_vec(&mut self.extra.near_kinematic, bodies)?;
        reserve_vec(&mut self.extra.wall_visitors, pairs)?;
        reserve_vec(&mut self.extra.kinematic_leaves, shapes)?;
        reserve_vec(&mut self.extra.kinematic_bvh_leaves, shapes)?;
        reserve_vec(&mut self.extra.impacts, pairs)?;
        reserve_vec(&mut self.extra.solved, pairs)?;
        reserve_vec(&mut self.extra.contact_order, pairs)?;
        reserve_vec(&mut self.extra.blocked_bounds, bodies)?;
        reserve_vec(&mut self.extra.sweep_chunks, bodies.div_ceil(CCD_BLOCK))?;
        self.extra.carried.try_reserve(bodies, shapes, pairs)?;
        Ok(())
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
    bounds: Aabb2,
}
impl Slide {
    fn displacement(self, t: f32) -> Vec2 {
        self.delta * ((t - self.start) / (1. - self.start))
    }
}

#[derive(Clone, Copy, Debug)]
pub(super) struct SensorSweepHit {
    verify_transit: bool,
    // Unclassified hook candidate on the final, committed path.
    hook_normal: Option<Vec2>,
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
// Mirror cmp_cast_hit_2d, including signed-zero normalization after the
// primary time comparison. The arena index never participates in a tie.
#[derive(Clone, Copy, Debug)]
pub(super) struct ImpactOrder {
    time: f32,
    rear: bool,
    depth: f32,
    target: u64,
    alignment: f32,
    subshape: u32,
    feature: u16,
    trigger: u64,
    segments: [usize; 2],
    index: usize,
}
impl ImpactOrder {
    fn new(index: usize, impact: &Impact) -> Self {
        let hit = &impact.hit;
        Self {
            time: hit.fraction,
            rear: impact.rear,
            depth: hit.separation + 0.,
            target: hit.target_id,
            alignment: hit.surface_normal.dot(hit.contact_normal) + 0.,
            subshape: hit.subshape,
            feature: hit.feature.0,
            trigger: impact.trigger.raw(),
            segments: impact.segments.map(|segment| match segment {
                Segment::Free => 0,
                Segment::Slide(id) => id + 1,
                Segment::Parked => usize::MAX,
            }),
            index,
        }
    }
}
impl Ord for ImpactOrder {
    fn cmp(&self, other: &Self) -> core::cmp::Ordering {
        other
            .time
            .total_cmp(&self.time)
            .then(self.rear.cmp(&other.rear))
            .then_with(|| other.depth.total_cmp(&self.depth))
            .then_with(|| other.target.cmp(&self.target))
            .then_with(|| self.alignment.total_cmp(&other.alignment))
            .then_with(|| other.subshape.cmp(&self.subshape))
            .then_with(|| other.feature.cmp(&self.feature))
            .then_with(|| other.trigger.cmp(&self.trigger))
            .then_with(|| self.segments.cmp(&other.segments))
    }
}
impl PartialOrd for ImpactOrder {
    fn partial_cmp(&self, other: &Self) -> Option<core::cmp::Ordering> {
        Some(self.cmp(other))
    }
}
impl PartialEq for ImpactOrder {
    fn eq(&self, other: &Self) -> bool {
        self.cmp(other).is_eq()
    }
}
impl Eq for ImpactOrder {}
struct ImpactQueue {
    order: BinaryHeap<ImpactOrder>,
    arena: Vec<Impact>,
}
impl ImpactQueue {
    fn push(&mut self, hit: Impact) {
        self.order.push(ImpactOrder::new(self.arena.len(), &hit));
        self.arena.push(hit);
    }
}
struct SweepOptions<'a> {
    filter: &'a dyn PureParallelContactFilter,
    hooks: Option<&'a dyn PhysicsHooks2d>,
    bullet: bool,
    fast_static: bool,
    fast_stationary_kinematic: bool,
    angular_travel: f32,
    has_woken: bool,
    query_awake: bool,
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
    centered: bool,
    start: Transform2,
    pivot: Transform2,
    fixture_position: WidePosition2d,
    delta: Vec2,
    angle: f32,
    elapsed: f32,
    last: Option<u32>,
}
impl FixtureSweep {
    fn geometric_angle(&self) -> f32 {
        if self.centered { 0. } else { self.angle }
    }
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
        let SweepArm { offset, orbit } = SweepArm::new(shape, body);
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
            centered: orbit == Some(0.),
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
// Fixture offset in cast axes, plus the circular core's conservative orbit
// radius. A non-circular core always retains its angular sweep.
struct SweepArm {
    offset: Vec2,
    orbit: Option<f32>,
}
impl SweepArm {
    fn new(s: &ShapeRecord2d, b: &BodyData2d) -> Self {
        let local = s.local_transform;
        let relative = local.p - b.local_center;
        let offset = local.q.inv_rotate(relative);
        let orbit = if let Shape2d::Circle(c) = s.shape.primitive() {
            // Subtract the COM before adding the center. The kernel works in
            // fixture axes, so require cancellation in both frames. Bound the
            // residual of rounded products/subtractions on long opposing arms.
            let arm = relative + local.q.rotate(c.center);
            let kernel = offset + c.center;
            let magnitude = relative.abs().max(c.center.abs());
            let scale = max_f32(magnitude.x, magnitude.y);
            // Only a zero offset and zero center eliminate both rotations
            // exactly. A tiny nonzero arm may underflow when squared.
            Some(if relative == Vec2::ZERO && c.center == Vec2::ZERO {
                0.
            } else {
                let residual = max_f32(f32::MIN_POSITIVE, 8. * f32::EPSILON * scale);
                max_f32(arm.length(), kernel.length()) + residual
            })
        } else {
            None
        };
        Self { offset, orbit }
    }
}
pub(super) fn circle_orbit(s: &ShapeRecord2d, b: &BodyData2d) -> Option<f32> {
    SweepArm::new(s, b).orbit
}
fn arm(s: &ShapeRecord2d, b: &BodyData2d) -> Vec2 {
    SweepArm::new(s, b).offset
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

    fn swept_fixture(&self, s: &ShapeRecord2d) -> (Transform2, WidePosition2d) {
        let st = self.motion(s.body_id.index as usize).0;
        self.sweep_pose(s, st.delta_rot, st.delta_pos)
    }

    fn swept_pose(&self, s: &ShapeRecord2d) -> Transform2 {
        self.swept_fixture(s).0
    }

    // Re-read motion after each projection. The next pair must see the correction.
    fn swept_fixture_pair(
        &self,
        sa: &ShapeRecord2d,
        sb: &ShapeRecord2d,
    ) -> (WidePosition2d, Transform2, Transform2) {
        let (mut ta, a) = self.swept_fixture(sa);
        let (mut tb, b) = self.swept_fixture(sb);
        if Pos::DOUBLE {
            ta.p = Vec2::ZERO;
            tb.p = b.relative(a).sub_to_f32(DVec2::ZERO);
        }
        (a, ta, tb)
    }

    fn swept_bounds(&self, s: &ShapeRecord2d) -> Aabb2 {
        let (tf, p) = self.swept_fixture(s);
        swept::fixture_bounds::<Pos>(s, tf, p, self.local_origin())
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

    pub(super) fn body_aabb_at_swept_pose(&self, body_idx: usize) -> Aabb2 {
        let mut out = empty_aabb();
        let mut id = self.bodies[body_idx].first_shape;
        while let Some(s) = self.shapes.get(id as usize) {
            if s.alive {
                let a = self.swept_bounds(s);
                out = Aabb2::new(out.min.min(a.min), out.max.max(a.max));
            }
            id = s.next_body_shape;
        }
        out
    }

    // A query budget only. Longer paths are tested separately so they cannot
    // enlarge unrelated queries or be missed.
    fn local_sweep_reach(&self) -> f32 {
        4. * self.config.awake_bvh_margin()
    }

    fn tip_travel(&self, i: usize) -> f32 {
        let (st, travel) = self.motion(i);
        st.delta_pos.length() + min_f32(2., travel) * self.bodies[i].sweep_extent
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
