use super::*;
use crate::{DebugColorMode, DebugDrawFlags};
use baryx_core::solver_sets::BodyType;
use baryx_foundation::{
    bvh::{Bvh4Node2d, EMPTY_SLOT},
    math::{clamp_f32, max_f32, min_f32, sin_cos},
};
use baryx_geom2d::Manifold2d;
use core::f32::consts::TAU;

/// Immediate-mode debug geometry sink. Colors are packed RGBA, most significant byte first.
pub trait DebugDraw2d {
    /// Draw a line segment in world units.
    fn line(&mut self, a: Vec2, b: Vec2, color: u32);
    /// Draw a marker with a screen-space diameter.
    fn point(&mut self, p: Vec2, size: f32, color: u32);
    /// Draw a counter-clockwise solid triangle in world units.
    ///
    /// Default is a no-op so wireframe-only sinks do not need to implement solid fills.
    fn triangle(&mut self, _a: Vec2, _b: Vec2, _c: Vec2, _color: u32) {}
}

/// Live entity, constraint, island, and broadphase counters for a 2D world.
#[derive(Clone, Copy, Default, Debug, PartialEq, Eq)]
pub struct WorldStats2d {
    /// Total live rigid bodies (static + kinematic + dynamic + disabled).
    pub body_count: usize,
    /// Live enabled static bodies.
    pub static_body_count: usize,
    /// Live enabled kinematic bodies.
    pub kinematic_body_count: usize,
    /// Live enabled dynamic bodies (awake + sleeping + quarantined).
    pub dynamic_body_count: usize,
    /// Live enabled awake dynamic bodies.
    pub awake_dynamic_body_count: usize,
    /// Live enabled sleeping dynamic bodies.
    pub sleeping_dynamic_body_count: usize,
    /// Live disabled bodies.
    pub disabled_body_count: usize,
    /// Total live attached shapes (solid + sensor).
    pub shape_count: usize,
    /// Live sensor shapes.
    pub sensor_shape_count: usize,
    /// Live joints (active + sleeping).
    pub joint_count: usize,
    /// Live cached contact pairs (active + sleeping, excluding retired).
    pub contact_pair_count: usize,
    /// Total manifold contact points across all live contact pairs.
    pub contact_point_count: usize,
    /// Awake dynamic simulation islands.
    pub awake_island_count: usize,
    /// Sleeping dynamic simulation islands.
    pub sleeping_island_count: usize,
    /// Published 4-wide BVH internal nodes across static, sleeping, and awake trees.
    pub broadphase_node_count: usize,
    /// Lifetime full static SAH builds, including the first nonempty publication.
    pub static_bvh_rebuilds: u64,
}

const BODY_STATIC: u32 = 0x90a4aeff;
const BODY_KINEMATIC: u32 = 0xc792eaff;
const BODY_DYNAMIC: u32 = 0x57c4ffff;
const BODY_AWAKE: u32 = 0x5ee08aff;
const BODY_SLEEPING: u32 = 0x5c7aa8ff;
const BODY_DISABLED: u32 = 0x666e78ff;

const SHAPE_CIRCLE: u32 = 0x4fc3f7ff;
const SHAPE_BOX: u32 = 0x81c784ff;
const SHAPE_POLYGON: u32 = 0xffd54fff;
const SHAPE_CAPSULE: u32 = 0xba68c8ff;
const SHAPE_SEGMENT: u32 = 0xff8a65ff;
const SHAPE_CHAIN: u32 = 0xf06292ff;

const SENSOR: u32 = 0xffb040ff;
const CONTACT: u32 = 0xff4660ff;
const CONTACT_IMPULSE: u32 = 0xff7b29ff;
const JOINT: u32 = 0x78ee88ff;
const JOINT_LIMIT: u32 = 0xffd166ff;
const VELOCITY: u32 = 0xffe066ff;
const COM_X: u32 = 0xff5555ff;
const COM_Y: u32 = 0x55ee77ff;
const BOUNDS: u32 = 0xad94ffff;
const TREE: u32 = 0x8095a580;

const PALETTE: [u32; 16] = [
    0x4fc3f7ff, 0x81c784ff, 0xffd54fff, 0xff8a65ff, 0xba68c8ff, 0x4db6acff, 0xf06292ff, 0xaed581ff,
    0x64b5f6ff, 0xffb74dff, 0x9575cdff, 0x4dd0e1ff, 0xe57373ff, 0xdce775ff, 0x7986cbff, 0xa1887fff,
];

impl World2d {
    /// Collect live body, shape, joint, contact, island, and broadphase counters without heap allocation.
    pub fn stats(&self) -> WorldStats2d {
        let mut s = WorldStats2d::default();
        for (idx, b) in self.bodies.iter().enumerate() {
            let Some(slot) = self.body_slots.get(idx) else {
                continue;
            };
            if !slot.is_alive() {
                continue;
            }
            s.body_count += 1;
            if b.disabled {
                s.disabled_body_count += 1;
                continue;
            }
            match slot.body_type() {
                BodyType::Static => s.static_body_count += 1,
                BodyType::Kinematic => s.kinematic_body_count += 1,
                BodyType::Dynamic => {
                    s.dynamic_body_count += 1;
                    if b.quarantined {
                        continue;
                    }
                    if b.awake {
                        s.awake_dynamic_body_count += 1;
                        let root = b.island_root;
                        if root == u32::MAX || root == idx as u32 {
                            s.awake_island_count += 1;
                        } else {
                            let root_alive_awake = (root as usize) < self.bodies.len()
                                && self.body_slots.get(root as usize).is_some_and(|rs| {
                                    rs.is_alive() && rs.body_type() == BodyType::Dynamic
                                })
                                && self.bodies[root as usize].awake
                                && !self.bodies[root as usize].disabled
                                && !self.bodies[root as usize].quarantined;
                            if !root_alive_awake {
                                let seen_earlier = (0..idx).any(|j| {
                                    self.body_slots.get(j).is_some_and(|js| {
                                        js.is_alive() && js.body_type() == BodyType::Dynamic
                                    }) && self.bodies[j].awake
                                        && !self.bodies[j].disabled
                                        && !self.bodies[j].quarantined
                                        && self.bodies[j].island_root == root
                                });
                                if !seen_earlier {
                                    s.awake_island_count += 1;
                                }
                            }
                        }
                    } else {
                        s.sleeping_dynamic_body_count += 1;
                        let root = b.island_root;
                        if root == u32::MAX || root == idx as u32 {
                            s.sleeping_island_count += 1;
                        }
                    }
                }
            }
        }
        for sh in &self.shapes {
            if sh.alive {
                s.shape_count += 1;
                if sh.is_sensor {
                    s.sensor_shape_count += 1;
                }
            }
        }
        for j in &self.joints {
            if j.alive {
                s.joint_count += 1;
            }
        }
        for c in self.contacts.iter().chain(&self.sleeping_contacts) {
            if !c.retired {
                s.contact_pair_count += 1;
                s.contact_point_count += c.manifold.points().len();
            }
        }
        s.static_bvh_rebuilds = self.static_bvh.rebuild_count();
        s.broadphase_node_count = self.static_bvh.committed().nodes().len()
            + self.sleeping_bvh.committed().nodes().len()
            + self.awake_bvh.committed().nodes().len();
        s
    }

    /// Visit live handles and poses, including disabled and sleeping bodies.
    pub fn visit_bodies(&self, mut f: impl FnMut(BodyId, Transform2)) {
        for (i, b) in self.bodies.iter().enumerate() {
            if self.body_slots.get(i).is_some_and(|s| s.is_alive())
                && let Some(g) = self.body_ids.generation_of(i as u32)
            {
                f(BodyId::from_raw(i as u32, g), b.transform);
            }
        }
    }
    /// Visit each live fixture, owner and physical descriptor.
    pub fn visit_shapes(&self, mut f: impl FnMut(ShapeId, BodyId, &ShapeDesc2d)) {
        for (i, s) in self.shapes.iter().enumerate() {
            if s.alive
                && let Some(g) = self.shape_ids.generation_of(i as u32)
            {
                let id = ShapeId::from_raw(i as u32, g);
                if let Some(d) = self.shape(id) {
                    f(id, s.body_id, &d);
                }
            }
        }
    }
    /// Visit every joint, including sleeping islands.
    pub fn visit_joints(&self, mut f: impl FnMut(JointId, &JointDesc2d)) {
        self.visit_breakable_joints(|id, d| f(id, &d.joint));
    }
    /// Visit every live joint with its optional reaction limits, in slot order.
    pub fn visit_breakable_joints(&self, mut f: impl FnMut(JointId, &BreakableJointDesc2d)) {
        for (i, j) in self.joints.iter().enumerate() {
            if j.alive
                && let Some(g) = self.joint_ids.generation_of(i as u32)
            {
                f(JointId::from_raw(i as u32, g), &j.desc);
            }
        }
    }
    /// Visit cached narrowphase manifolds, including sleeping contacts.
    pub fn visit_contact_manifolds(&self, mut f: impl FnMut(ShapeId, ShapeId, &Manifold2d)) {
        for c in self.contacts.iter().chain(&self.sleeping_contacts) {
            if !c.retired {
                f(c.shape_a, c.shape_b, &c.manifold);
            }
        }
    }
    /// Visit the last published static, sleeping and awake BVH nodes.
    pub fn visit_bvh_nodes(&self, mut f: impl FnMut(&Bvh4Node2d)) {
        for t in [&self.static_bvh, &self.sleeping_bvh, &self.awake_bvh] {
            for node in t.committed().nodes() {
                f(node);
            }
        }
    }
    /// Emit selected layers without mutating simulation or query state.
    pub fn debug_draw(&self, flags: DebugDrawFlags, sink: &mut dyn DebugDraw2d) {
        self.debug_draw_in_bounds(None, flags, sink);
    }

    /// Emit selected layers, optionally culling geometry outside `bounds` (world coordinates).
    pub fn debug_draw_in_bounds(
        &self,
        bounds: Option<Aabb2>,
        flags: DebugDrawFlags,
        sink: &mut dyn DebugDraw2d,
    ) {
        self.debug_draw_relative_to_in_bounds(Vec2::ZERO, bounds, flags, sink);
    }

    /// Emit selected debug layers relative to `origin`, subtracting `origin` from world coordinates.
    pub fn debug_draw_relative_to(
        &self,
        origin: Vec2,
        flags: DebugDrawFlags,
        sink: &mut dyn DebugDraw2d,
    ) {
        self.debug_draw_relative_to_in_bounds(origin, None, flags, sink);
    }

    /// Emit selected debug layers relative to `origin`, optionally culling geometry outside
    /// `bounds` (specified in the `origin`-relative frame).
    pub fn debug_draw_relative_to_in_bounds(
        &self,
        origin: Vec2,
        bounds: Option<Aabb2>,
        flags: DebugDrawFlags,
        sink: &mut dyn DebugDraw2d,
    ) {
        self.debug_draw_core(
            bounds,
            flags,
            sink,
            |i| self.bodies[i].transform.p - origin,
            origin,
        );
    }

    fn body_color(&self, body_idx: usize, mode: DebugColorMode) -> u32 {
        let b = &self.bodies[body_idx];
        let body_type = self
            .body_slots
            .get(body_idx)
            .map_or(BodyType::Static, |s| s.body_type());
        match mode {
            DebugColorMode::MotionType => match body_type {
                BodyType::Static => BODY_STATIC,
                BodyType::Kinematic => BODY_KINEMATIC,
                BodyType::Dynamic => BODY_DYNAMIC,
            },
            DebugColorMode::SleepState => {
                if b.disabled {
                    BODY_DISABLED
                } else if body_type == BodyType::Static {
                    BODY_STATIC
                } else if b.awake {
                    BODY_AWAKE
                } else {
                    BODY_SLEEPING
                }
            }
            DebugColorMode::Island => {
                if b.disabled || body_type != BodyType::Dynamic {
                    BODY_STATIC
                } else {
                    let island_id = if b.island_root != u32::MAX {
                        b.island_root
                    } else {
                        body_idx as u32
                    };
                    PALETTE[(island_id as usize) % PALETTE.len()]
                }
            }
            DebugColorMode::ShapeType => BODY_DYNAMIC,
        }
    }

    fn shape_color(
        &self,
        body_idx: usize,
        shape: &Shape2d,
        is_sensor: bool,
        mode: DebugColorMode,
    ) -> u32 {
        if is_sensor {
            return SENSOR;
        }
        match mode {
            DebugColorMode::ShapeType => shape_type_color_2d(shape),
            _ => self.body_color(body_idx, mode),
        }
    }

    fn contact_graph_color(&self, contact_idx: usize, ba: u32, bb: u32) -> u32 {
        let key = contact_idx as u32;
        for (c, bucket) in self
            .graph
            .colors()
            .iter()
            .chain([self.graph.dynamic_overflow(), self.graph.static_overflow()])
            .enumerate()
        {
            if bucket.contacts.binary_search(&key).is_ok() {
                return PALETTE[c.min(baryx_core::disjoint::OVERFLOW_COLOR_INDEX) % PALETTE.len()];
            }
        }
        PALETTE[((ba ^ bb) as usize) % PALETTE.len()]
    }

    fn joint_graph_color(&self, joint_idx: usize, ba: u32, bb: u32) -> u32 {
        let key = joint_idx as u32;
        for (c, bucket) in self
            .graph
            .colors()
            .iter()
            .chain([self.graph.dynamic_overflow(), self.graph.static_overflow()])
            .enumerate()
        {
            if bucket.joints.binary_search(&key).is_ok() {
                return PALETTE[c.min(baryx_core::disjoint::OVERFLOW_COLOR_INDEX) % PALETTE.len()];
            }
        }
        PALETTE[((ba ^ bb) as usize) % PALETTE.len()]
    }

    pub(super) fn debug_draw_core(
        &self,
        clip: Option<Aabb2>,
        flags: DebugDrawFlags,
        sink: &mut dyn DebugDraw2d,
        body_pos: impl Fn(usize) -> Vec2,
        bvh_offset: Vec2,
    ) {
        if flags.bodies || flags.center_of_mass || flags.velocities {
            for (i, b) in self.bodies.iter().enumerate() {
                if !self.body_slots.get(i).is_some_and(|s| s.is_alive()) {
                    continue;
                }
                let p = body_pos(i);
                if flags.bodies && flags.shape_mode.draws_wireframe() && point_in_bounds(clip, p) {
                    sink.point(p, 3.0, self.body_color(i, flags.color_mode));
                }
                let com = p + b.transform.q.rotate(b.local_center);
                if flags.center_of_mass && point_in_bounds(clip, com) {
                    let s = 0.12;
                    let ex = b.transform.q.rotate(Vec2::X * s);
                    let ey = b.transform.q.rotate(Vec2::Y * s);
                    sink.line(com - ex, com + ex, COM_X);
                    sink.line(com - ey, com + ey, COM_Y);
                }
                if flags.velocities && b.lin_vel.length_squared() > 1e-12 {
                    let tip = com + b.lin_vel * 0.25;
                    if seg_in_bounds(clip, com, tip) {
                        draw_arrow_2d(com, tip, VELOCITY, sink);
                    }
                }
            }
        }
        if flags.bodies || flags.sensors || flags.aabbs {
            for s in &self.shapes {
                if !s.alive {
                    continue;
                }
                let bi = s.body_id.index as usize;
                let tf = compose_transform_2d(
                    Transform2 {
                        p: body_pos(bi),
                        q: self.bodies[bi].transform.q,
                    },
                    s.local_transform,
                );
                let shape_aabb = s.shape.compute_aabb(tf);
                if !aabb_in_bounds(clip, shape_aabb) {
                    continue;
                }
                if flags.aabbs {
                    draw_bounds(shape_aabb, BOUNDS, sink);
                }
                let draw_shape = if s.is_sensor {
                    flags.sensors
                } else {
                    flags.bodies
                };
                if draw_shape {
                    let color = self.shape_color(bi, &s.shape, s.is_sensor, flags.color_mode);
                    if flags.shape_mode.draws_solid() {
                        solid_2d(
                            &s.shape,
                            tf,
                            color,
                            !flags.shape_mode.draws_wireframe(),
                            sink,
                        );
                    }
                    if flags.shape_mode.draws_wireframe() {
                        wire_2d(&s.shape, tf, color, sink);
                    }
                }
            }
        }
        if flags.joints || flags.joint_limits {
            for (ji, rec) in self.joints.iter().enumerate() {
                if !rec.alive {
                    continue;
                }
                let j = &rec.desc;
                let ia = j.body_a.index as usize;
                let ib = j.body_b.index as usize;
                let a = Transform2 {
                    p: body_pos(ia),
                    q: self.bodies[ia].transform.q,
                };
                let b = Transform2 {
                    p: body_pos(ib),
                    q: self.bodies[ib].transform.q,
                };
                let (x, y) = match j.kind {
                    JointKind2d::Revolute {
                        local_anchor_a,
                        local_anchor_b,
                        ..
                    }
                    | JointKind2d::Prismatic {
                        local_anchor_a,
                        local_anchor_b,
                        ..
                    }
                    | JointKind2d::Distance {
                        local_anchor_a,
                        local_anchor_b,
                        ..
                    }
                    | JointKind2d::Weld {
                        local_anchor_a,
                        local_anchor_b,
                        ..
                    }
                    | JointKind2d::Wheel {
                        local_anchor_a,
                        local_anchor_b,
                        ..
                    }
                    | JointKind2d::Pogo {
                        local_anchor_a,
                        local_anchor_b,
                        ..
                    } => (local_anchor_a, local_anchor_b),
                    JointKind2d::Motor { linear_offset, .. } => (linear_offset, Vec2::ZERO),
                    JointKind2d::Filter | JointKind2d::Mover { .. } => (Vec2::ZERO, Vec2::ZERO),
                };
                let (p, q) = (a.p + a.q.rotate(x), b.p + b.q.rotate(y));
                let joint_aabb = Aabb2::new(
                    Vec2::new(
                        min_f32(min_f32(a.p.x, b.p.x), min_f32(p.x, q.x)) - 0.5,
                        min_f32(min_f32(a.p.y, b.p.y), min_f32(p.y, q.y)) - 0.5,
                    ),
                    Vec2::new(
                        max_f32(max_f32(a.p.x, b.p.x), max_f32(p.x, q.x)) + 0.5,
                        max_f32(max_f32(a.p.y, b.p.y), max_f32(p.y, q.y)) + 0.5,
                    ),
                );
                if !aabb_in_bounds(clip, joint_aabb) {
                    continue;
                }
                let color = if flags.graph_colors {
                    self.joint_graph_color(ji, j.body_a.index, j.body_b.index)
                } else {
                    JOINT
                };
                if flags.joints {
                    sink.line(a.p, p, color);
                    sink.line(p, q, color);
                    sink.line(q, b.p, color);
                    sink.point(p, 4.0, color);
                    sink.point(q, 4.0, color);
                }
                if flags.joint_limits {
                    draw_joint_limits_2d(a, b, p, q, j.kind, sink);
                }
            }
        }
        if flags.contacts || flags.contact_impulses {
            for (ci, c) in self.contacts.iter().enumerate() {
                if c.retired {
                    continue;
                }
                let color = if flags.graph_colors {
                    self.contact_graph_color(ci, c.body_a.index, c.body_b.index)
                } else {
                    CONTACT
                };
                self.draw_contact_2d(c, clip, flags, color, &body_pos, sink);
            }
            for c in &self.sleeping_contacts {
                if c.retired {
                    continue;
                }
                let color = if flags.graph_colors {
                    PALETTE[((c.body_a.index ^ c.body_b.index) as usize) % PALETTE.len()]
                } else {
                    CONTACT
                };
                self.draw_contact_2d(c, clip, flags, color, &body_pos, sink);
            }
        }
        if flags.bvh {
            self.visit_bvh_nodes(|n| {
                for i in 0..4 {
                    if n.child_id[i] != EMPTY_SLOT {
                        let min = Vec2::new(n.min_x[i], n.min_y[i]);
                        let max = Vec2::new(n.max_x[i], n.max_y[i]);
                        if !min.is_finite() || !max.is_finite() || min.x > max.x || min.y > max.y {
                            continue;
                        }
                        let b = Aabb2::new(min - bvh_offset, max - bvh_offset);
                        if aabb_in_bounds(clip, b) {
                            draw_bounds(b, TREE, sink);
                        }
                    }
                }
            });
        }
    }

    fn draw_contact_2d(
        &self,
        c: &ContactRecord2d,
        clip: Option<Aabb2>,
        flags: DebugDrawFlags,
        color: u32,
        body_pos: &impl Fn(usize) -> Vec2,
        sink: &mut dyn DebugDraw2d,
    ) {
        let ba = c.body_a.index as usize;
        let bb = c.body_b.index as usize;
        let qa = self.bodies[ba].transform.q;
        let qb = self.bodies[bb].transform.q;
        let pa_origin = body_pos(ba);
        let pb_origin = body_pos(bb);
        let n = c.manifold.normal;
        for pt in c.manifold.points() {
            let wa = pa_origin + qa.rotate(pt.local_anchor_a);
            let wb = pb_origin + qb.rotate(pt.local_anchor_b);
            let p = (wa + wb) * 0.5;
            if !point_in_bounds(clip, p) {
                continue;
            }
            if flags.contacts {
                sink.point(p, 4.0, color);
                sink.line(p, p + n * 0.25, color);
            }
            if flags.contact_impulses && pt.normal_impulse > 0.0 {
                let len = clamp_f32(pt.normal_impulse * 0.1, 0.05, 2.0);
                draw_arrow_2d(p, p + n * len, CONTACT_IMPULSE, sink);
            }
        }
    }
}

#[cfg(feature = "f64-world")]
impl World2dF64 {
    /// Draw in absolute world coordinates. Use debug_draw_relative_to for distant cameras.
    pub fn debug_draw(&self, flags: DebugDrawFlags, sink: &mut dyn DebugDraw2d) {
        self.debug_draw_relative_to(DVec2::ZERO, flags, sink);
    }
    /// Draw with optional absolute world bounds.
    pub fn debug_draw_in_bounds(
        &self,
        bounds: Option<Aabb2>,
        flags: DebugDrawFlags,
        sink: &mut dyn DebugDraw2d,
    ) {
        self.debug_draw_relative_to_in_bounds(DVec2::ZERO, bounds, flags, sink);
    }

    /// Emit selected debug layers relative to `origin`, subtracting in `f64` before narrowing to `f32`.
    pub fn debug_draw_relative_to(
        &self,
        origin: DVec2,
        flags: DebugDrawFlags,
        sink: &mut dyn DebugDraw2d,
    ) {
        self.debug_draw_relative_to_in_bounds(origin, None, flags, sink);
    }

    /// Emit selected debug layers relative to `origin`, optionally culling geometry outside
    /// `bounds` (specified in the `origin`-relative `f32` frame).
    pub fn debug_draw_relative_to_in_bounds(
        &self,
        origin: DVec2,
        bounds: Option<Aabb2>,
        flags: DebugDrawFlags,
        sink: &mut dyn DebugDraw2d,
    ) {
        let bvh_offset = origin.sub_to_f32(self.origin);
        self.inner.debug_draw_core(
            bounds,
            flags,
            sink,
            |i| {
                self.world_positions
                    .get(i)
                    .copied()
                    .unwrap_or_else(|| self.origin.offset(self.inner.bodies[i].transform.p))
                    .sub_to_f32(origin)
            },
            bvh_offset,
        );
    }
}

fn shape_type_color_2d(shape: &Shape2d) -> u32 {
    match shape {
        Shape2d::Scaled(s) => shape_type_color_2d(s.shape()),
        Shape2d::Circle(_) => SHAPE_CIRCLE,
        Shape2d::Box(_) => SHAPE_BOX,
        Shape2d::Polygon(_) => SHAPE_POLYGON,
        Shape2d::Capsule(_) => SHAPE_CAPSULE,
        Shape2d::Segment(_) => SHAPE_SEGMENT,
        Shape2d::ChainSegment(_) => SHAPE_CHAIN,
    }
}

fn point_in_bounds(clip: Option<Aabb2>, p: Vec2) -> bool {
    clip.is_none_or(|b| p.x >= b.min.x && p.x <= b.max.x && p.y >= b.min.y && p.y <= b.max.y)
}

fn aabb_in_bounds(clip: Option<Aabb2>, a: Aabb2) -> bool {
    clip.is_none_or(|b| a.intersects(b))
}

fn seg_in_bounds(clip: Option<Aabb2>, a: Vec2, b: Vec2) -> bool {
    clip.is_none_or(|box_b| {
        Aabb2::new(
            Vec2::new(min_f32(a.x, b.x), min_f32(a.y, b.y)),
            Vec2::new(max_f32(a.x, b.x), max_f32(a.y, b.y)),
        )
        .intersects(box_b)
    })
}

fn draw_arrow_2d(from: Vec2, to: Vec2, color: u32, sink: &mut dyn DebugDraw2d) {
    sink.line(from, to, color);
    let d = to - from;
    let len = d.length();
    if len > 1e-5 {
        let dir = d * (1.0 / len);
        let perp = Vec2::new(-dir.y, dir.x);
        let head = min_f32(len * 0.25, 0.12);
        let base = to - dir * head;
        sink.line(to, base + perp * (head * 0.5), color);
        sink.line(to, base - perp * (head * 0.5), color);
    }
}

fn draw_joint_limits_2d(
    a: Transform2,
    b: Transform2,
    p: Vec2,
    q: Vec2,
    kind: JointKind2d,
    sink: &mut dyn DebugDraw2d,
) {
    match kind {
        JointKind2d::Revolute {
            reference_angle,
            enable_limit: true,
            lower_angle,
            upper_angle,
            ..
        } => {
            let r = 0.35;
            let base = a.q * Rot2::from_radians(reference_angle);
            let lo_dir = (base * Rot2::from_radians(lower_angle)).rotate(Vec2::X);
            let hi_dir = (base * Rot2::from_radians(upper_angle)).rotate(Vec2::X);
            sink.line(p, p + lo_dir * r, JOINT_LIMIT);
            sink.line(p, p + hi_dir * r, JOINT_LIMIT);
            let span = if lower_angle > upper_angle {
                (upper_angle - lower_angle) + TAU
            } else {
                upper_angle - lower_angle
            };
            let steps = 12usize;
            let mut prev = p + lo_dir * r;
            for i in 1..=steps {
                let ang = lower_angle + span * (i as f32 / steps as f32);
                let dir = (base * Rot2::from_radians(ang)).rotate(Vec2::X);
                let next = p + dir * r;
                sink.line(prev, next, JOINT_LIMIT);
                prev = next;
            }
            let cur_dir = b.q.rotate(Vec2::X);
            sink.line(p, p + cur_dir * (r * 0.85), JOINT);
        }
        JointKind2d::Prismatic {
            local_axis_a,
            enable_limit: true,
            lower_translation,
            upper_translation,
            ..
        }
        | JointKind2d::Wheel {
            local_axis_a,
            enable_limit: true,
            lower_translation,
            upper_translation,
            ..
        } => {
            let axis = a.q.rotate(local_axis_a).normalize_or_zero();
            if axis != Vec2::ZERO {
                let perp = Vec2::new(-axis.y, axis.x) * 0.08;
                let lo = p + axis * lower_translation;
                let hi = p + axis * upper_translation;
                sink.line(lo, hi, JOINT_LIMIT);
                sink.line(lo - perp, lo + perp, JOINT_LIMIT);
                sink.line(hi - perp, hi + perp, JOINT_LIMIT);
                sink.point(q, 3.0, JOINT_LIMIT);
            }
        }
        JointKind2d::Distance {
            min_length,
            max_length,
            ..
        } => {
            let dir = (q - p).normalize_or_zero();
            let dir = if dir == Vec2::ZERO { Vec2::X } else { dir };
            let perp = Vec2::new(-dir.y, dir.x) * 0.06;
            let lo = p + dir * min_length;
            let hi = p + dir * max_length;
            sink.line(lo, hi, JOINT_LIMIT);
            sink.line(lo - perp, lo + perp, JOINT_LIMIT);
            sink.line(hi - perp, hi + perp, JOINT_LIMIT);
        }
        _ => {}
    }
}

fn solid_2d(
    shape: &Shape2d,
    tf: Transform2,
    color: u32,
    segment_fallback: bool,
    sink: &mut dyn DebugDraw2d,
) {
    let point = |p: Vec2| tf.p + tf.q.rotate(p);
    let mut tri = |a: Vec2, b: Vec2, c: Vec2| sink.triangle(point(a), point(b), point(c), color);
    match shape {
        Shape2d::Scaled(s) => solid_2d(s.shape(), tf, color, segment_fallback, sink),
        Shape2d::Box(b) => polygon_fan_2d(b.to_polygon().vertices(), &mut tri),
        Shape2d::Polygon(p) => polygon_fan_2d(p.vertices(), &mut tri),
        Shape2d::Segment(s) => {
            if segment_fallback {
                sink.line(point(s.a), point(s.b), color);
            }
        }
        Shape2d::ChainSegment(s) => {
            if segment_fallback {
                sink.line(point(s.a), point(s.b), color);
            }
        }
        Shape2d::Circle(c) => {
            let steps = 24usize;
            let mut prev = c.center + Vec2::X * c.radius;
            for i in 1..=steps {
                let (s, cos) = sin_cos(i as f32 * (TAU / steps as f32));
                let next = c.center + Vec2::new(cos, s) * c.radius;
                tri(c.center, prev, next);
                prev = next;
            }
        }
        Shape2d::Capsule(c) => {
            if c.a == c.b {
                return solid_2d(
                    &Shape2d::Circle(baryx_geom2d::Circle2d {
                        center: c.a,
                        radius: c.radius,
                    }),
                    tf,
                    color,
                    segment_fallback,
                    sink,
                );
            }
            let x = (c.b - c.a).normalize_or_zero();
            let y = Vec2::new(-x.y, x.x);
            let r = c.radius;
            let a0 = c.a - y * r;
            let b0 = c.b - y * r;
            let b1 = c.b + y * r;
            let a1 = c.a + y * r;
            tri(a0, b0, b1);
            tri(a0, b1, a1);
            let steps = 12usize;
            for (center, sign) in [(c.b, 1.0_f32), (c.a, -1.0_f32)] {
                let mut prev = center - y * (r * sign);
                for i in 1..=steps {
                    let (s, cos) = sin_cos(i as f32 * (core::f32::consts::PI / steps as f32));
                    let next = center + (x * s - y * cos) * (r * sign);
                    tri(center, prev, next);
                    prev = next;
                }
            }
        }
    }
}

fn polygon_fan_2d(v: &[Vec2], tri: &mut impl FnMut(Vec2, Vec2, Vec2)) {
    if v.len() < 3 {
        return;
    }
    let v0 = v[0];
    for pair in v[1..].windows(2) {
        tri(v0, pair[0], pair[1]);
    }
}

fn wire_2d(shape: &Shape2d, tf: Transform2, color: u32, sink: &mut dyn DebugDraw2d) {
    let point = |p: Vec2| tf.p + tf.q.rotate(p);
    let mut line = |a: Vec2, b: Vec2| sink.line(point(a), point(b), color);
    match shape {
        Shape2d::Scaled(s) => wire_2d(s.shape(), tf, color, sink),
        Shape2d::Box(b) => polygon(b.to_polygon().vertices(), line),
        Shape2d::Polygon(p) => polygon(p.vertices(), line),
        Shape2d::Segment(s) => line(s.a, s.b),
        Shape2d::ChainSegment(s) => line(s.a, s.b),
        Shape2d::Circle(c) => capsule(c.center, c.center, c.radius, line),
        Shape2d::Capsule(c) => capsule(c.a, c.b, c.radius, line),
    }
}

fn polygon(v: &[Vec2], mut line: impl FnMut(Vec2, Vec2)) {
    for (a, b) in v.iter().zip(v.iter().cycle().skip(1)) {
        line(*a, *b);
    }
}

fn draw_bounds(b: Aabb2, color: u32, sink: &mut dyn DebugDraw2d) {
    polygon(
        &[
            b.min,
            Vec2::new(b.max.x, b.min.y),
            b.max,
            Vec2::new(b.min.x, b.max.y),
        ],
        |a, b| sink.line(a, b, color),
    );
}

fn capsule(a: Vec2, b: Vec2, r: f32, mut line: impl FnMut(Vec2, Vec2)) {
    let x = if a == b {
        Vec2::X
    } else {
        (b - a).normalize_or_zero()
    };
    let y = Vec2::new(-x.y, x.x);
    for (c, sign) in [(a, -1.0), (b, 1.0)] {
        let mut last = c - y * (r * sign);
        for i in 1..=12 {
            let (s, cos) = sin_cos(i as f32 * (core::f32::consts::PI / 12.0));
            let p = c + (x * s - y * cos) * (r * sign);
            line(last, p);
            last = p;
        }
        if a != b {
            line(a + y * (r * sign), b + y * (r * sign));
        }
    }
}
