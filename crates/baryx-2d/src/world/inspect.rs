use super::*;
use crate::DebugDrawFlags;
/// Immediate-mode debug geometry sink. Colors are packed RGBA, most significant byte first.
pub trait DebugDraw2d {
    /// Draw a line segment in world units.
    fn line(&mut self, a: Vec2, b: Vec2, color: u32);
    /// Draw a marker with a screen-space diameter.
    fn point(&mut self, p: Vec2, size: f32, color: u32);
}
const BODY: u32 = 0x57c4ffff;
const SENSOR: u32 = 0xffb040ff;
const CONTACT: u32 = 0xff4660ff;
const JOINT: u32 = 0x78ee88ff;
const BOUNDS: u32 = 0xad94ffff;
const TREE: u32 = 0x8095a580;

use baryx_foundation::{
    bvh::{Bvh4Node2d, EMPTY_SLOT},
    math::sin_cos,
};
use baryx_geom2d::Manifold2d;
impl World2d {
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
    /// Visit the last published static, sleeping and awake BVH nodes. Sync after edits.
    pub fn visit_bvh_nodes(&self, mut f: impl FnMut(&Bvh4Node2d)) {
        for t in [&self.static_bvh, &self.sleeping_bvh, &self.awake_bvh] {
            for node in t.nodes() {
                f(node);
            }
        }
    }
    /// Emit selected layers without mutating simulation or query state.
    pub fn debug_draw(&self, flags: DebugDrawFlags, sink: &mut dyn DebugDraw2d) {
        if flags.bodies {
            self.visit_bodies(|_, tf| sink.point(tf.p, 3., BODY));
        }
        if flags.bodies || flags.sensors || flags.aabbs {
            self.visit_shapes(|_, id, d| {
                let tf = compose_transform_2d(
                    self.bodies[id.index as usize].transform,
                    d.local_transform,
                );
                if flags.aabbs {
                    bounds(d.shape.compute_aabb(tf), BOUNDS, sink);
                }
                if !(if d.is_sensor {
                    flags.sensors
                } else {
                    flags.bodies
                }) {
                    return;
                }
                let color = if d.is_sensor { SENSOR } else { BODY };
                let point = |p| tf.p + tf.q.rotate(p);
                let mut line = |a, b| sink.line(point(a), point(b), color);
                match d.shape.primitive() {
                    Shape2d::Box(b) => polygon(b.to_polygon().vertices(), line),
                    Shape2d::Polygon(p) => polygon(p.vertices(), line),
                    Shape2d::Segment(s) => line(s.a, s.b),
                    Shape2d::ChainSegment(s) => line(s.a, s.b),
                    Shape2d::Circle(c) => capsule(c.center, c.center, c.radius, line),
                    Shape2d::Capsule(c) => capsule(c.a, c.b, c.radius, line),
                    Shape2d::Scaled(_) => {}
                }
            });
        }
        if flags.joints {
            self.visit_joints(|_, j| {
                let a = self.bodies[j.body_a.index as usize].transform;
                let b = self.bodies[j.body_b.index as usize].transform;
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
                    } => (local_anchor_a, local_anchor_b),
                    JointKind2d::Motor { linear_offset, .. } => (linear_offset, Vec2::ZERO),
                };
                let (p, q) = (a.p + a.q.rotate(x), b.p + b.q.rotate(y));
                sink.line(a.p, p, JOINT);
                sink.line(p, q, JOINT);
                sink.line(q, b.p, JOINT);
                sink.point(p, 4., JOINT);
                sink.point(q, 4., JOINT);
            });
        }
        if flags.contacts {
            self.visit_contact_manifolds(|_, _, m| {
                for p in m.points() {
                    sink.point(p.point, 4., CONTACT);
                    sink.line(p.point, p.point + m.normal * 0.25, CONTACT);
                }
            });
        }
        if flags.bvh {
            self.visit_bvh_nodes(|n| {
                for i in 0..4 {
                    if n.child_id[i] != EMPTY_SLOT {
                        bounds(
                            Aabb2::new(
                                Vec2::new(n.min_x[i], n.min_y[i]),
                                Vec2::new(n.max_x[i], n.max_y[i]),
                            ),
                            TREE,
                            sink,
                        );
                    }
                }
            });
        }
    }
}
fn polygon(v: &[Vec2], mut line: impl FnMut(Vec2, Vec2)) {
    for (a, b) in v.iter().zip(v.iter().cycle().skip(1)) {
        line(*a, *b);
    }
}
fn bounds(b: Aabb2, color: u32, sink: &mut dyn DebugDraw2d) {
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
    for (c, sign) in [(a, -1.), (b, 1.)] {
        let mut last = c - y * (r * sign);
        for i in 1..=12 {
            let (s, cos) = sin_cos(i as f32 * (core::f32::consts::PI / 12.));
            let p = c + (x * s - y * cos) * (r * sign);
            line(last, p);
            last = p;
        }
        if a != b {
            line(a + y * (r * sign), b + y * (r * sign));
        }
    }
}
