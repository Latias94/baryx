use super::*;
use crate::DebugDrawFlags;
/// Immediate-mode debug geometry sink. Colors are packed RGBA, most significant byte first.
pub trait DebugDraw3d {
    /// Draw a line segment in world units.
    fn line(&mut self, a: Vec3, b: Vec3, color: u32);
    /// Draw a marker with a screen-space diameter.
    fn point(&mut self, p: Vec3, size: f32, color: u32);
}
const BODY: u32 = 0x57c4ffff;
const SENSOR: u32 = 0xffb040ff;
const CONTACT: u32 = 0xff4660ff;
const JOINT: u32 = 0x78ee88ff;
const BOUNDS: u32 = 0xad94ffff;
const TREE: u32 = 0x8095a580;

impl<P: WorldPos3> World3dCore<P> {
    /// Visit every live rigid body, including disabled and frozen bodies.
    pub fn visit_bodies(&self, mut f: impl FnMut(BodyId, BodyPose3d<P>)) {
        for i in 0..self.s.ids.body.high_water_mark() {
            if let Some(&slot) = self.s.slots.get(i)
                && slot.is_alive()
            {
                let b = self.s.sim(slot);
                f(b.id, BodyPose3d::new(b.position, b.rotation));
            }
        }
    }
    /// Visit all rigid shape descriptors and owners, including mounted instances.
    pub fn visit_shapes(&self, mut f: impl FnMut(ShapeId, BodyId, &ShapeDesc3d)) {
        for i in 0..self.s.ids.shape.high_water_mark() {
            let sh = self.s.by_index(i as u32);
            if !sh.id.is_null() {
                f(sh.id, sh.owner, sh.data());
            }
        }
    }
    /// Visit active and parked joints.
    pub fn visit_joints(&self, mut f: impl FnMut(JointId, &JointDesc3d)) {
        for j in self.s.links.iter().chain(
            self.s
                .sets
                .sleeping_directory()
                .iter()
                .flatten()
                .flat_map(|s| &s.joints),
        ) {
            f(j.id, &j.desc);
        }
    }
    /// Visit cached patches with local witnesses transformed to current world coordinates.
    pub fn visit_contact_manifolds(&self, f: impl FnMut(ShapeId, ShapeId, &Manifold3d)) {
        self.visit_relative_contacts(P::default(), f);
    }
    fn visit_relative_contacts(&self, o: P, mut f: impl FnMut(ShapeId, ShapeId, &Manifold3d)) {
        for c in ::core::iter::once(&self.s.contacts).chain(
            self.s
                .sets
                .sleeping_directory()
                .iter()
                .flatten()
                .map(|s| &s.contacts),
        ) {
            for pair in c.live_pairs() {
                let frame = |id| {
                    let sh = self.s.shape(id).ok()?;
                    Some(pose(self.s.sim(self.s.slot(sh.owner).ok()?), o, sh.data()))
                };
                let [Some(a), Some(b)] = pair.shapes.map(frame) else {
                    continue;
                };
                for w in c.warm(pair) {
                    let mut m = Manifold3d {
                        normal: w.normal,
                        point_count: w.count as u8,
                        friction_impulse: w.slide,
                        rolling_impulse: w.roll,
                        twist_impulse: w.spin,
                        ..Default::default()
                    };
                    for (i, p) in m.points_mut().iter_mut().enumerate() {
                        [p.local_anchor_a, p.local_anchor_b] = w.anchors[i];
                        let x = a.transform_point(p.local_anchor_a);
                        let y = b.transform_point(p.local_anchor_b);
                        p.point = x + (y - x) * 0.5;
                        p.separation = (y - x).dot(w.normal);
                        p.normal_impulse = w.lambda[i];
                        p.feature_id = FeatureId3d(w.ids[i]);
                    }
                    f(pair.shapes[0], pair.shapes[1], &m);
                }
            }
        }
    }
    /// Visit published world-space nodes of both dynamic trees and the static chunk directory.
    pub fn visit_bvh_nodes(&self, mut f: impl FnMut(&Bvh4Node3d)) {
        for tree in [
            self.awake.committed(),
            self.inactive.committed(),
            &self.s.chunks.tree,
        ] {
            for node in tree.nodes() {
                f(node);
            }
        }
    }
    /// Emit selected layers relative to the world origin.
    pub fn debug_draw(&self, flags: DebugDrawFlags, sink: &mut dyn DebugDraw3d) {
        self.debug_draw_relative_to(P::default(), flags, sink);
    }
    /// Subtract the camera origin before narrowing poses and contact witnesses to f32.
    /// BVH bounds are conservative f32 world bounds and retain their original rounding.
    pub fn debug_draw_relative_to(
        &self,
        origin: P,
        flags: DebugDrawFlags,
        sink: &mut dyn DebugDraw3d,
    ) {
        if flags.bodies {
            self.visit_bodies(|_, p| sink.point(p.p.sub_to_f32(origin), 3., BODY));
        }
        if flags.bodies || flags.sensors || flags.aabbs {
            self.visit_shapes(|_, id, d| {
                let Ok(s) = self.s.slot(id) else { return };
                let tf = pose(self.s.sim(s), origin, d);
                if flags.aabbs && !matches!(d.shape, Shape3d::HalfSpace(_)) {
                    bounds(d.shape.compute_aabb(tf), BOUNDS, sink);
                }
                if if d.is_sensor {
                    flags.sensors
                } else {
                    flags.bodies
                } {
                    wire(&d.shape, tf, if d.is_sensor { SENSOR } else { BODY }, sink);
                }
            });
        }
        if flags.joints {
            self.visit_joints(|_, j| {
                let (Some(a), Some(b)) =
                    (self.body_transform(j.body_a), self.body_transform(j.body_b))
                else {
                    return;
                };
                let (x, y) = (a.p.sub_to_f32(origin), b.p.sub_to_f32(origin));
                let (p, q) = (
                    x + a.q.rotate(j.frame.local_anchor_a),
                    y + b.q.rotate(j.frame.local_anchor_b),
                );
                sink.line(x, p, JOINT);
                sink.line(p, q, JOINT);
                sink.line(q, y, JOINT);
                sink.point(p, 4., JOINT);
                sink.point(q, 4., JOINT);
            });
        }
        if flags.contacts {
            self.visit_relative_contacts(origin, |_, _, m| {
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
                        let offset = origin.sub_to_f32(P::default());
                        bounds(
                            Aabb3::new(
                                Vec3::new(n.min_x[i], n.min_y[i], n.min_z[i]) - offset,
                                Vec3::new(n.max_x[i], n.max_y[i], n.max_z[i]) - offset,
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
fn bounds(b: Aabb3, color: u32, sink: &mut dyn DebugDraw3d) {
    box_edges(b, |a, b| sink.line(a, b, color));
}
fn box_edges(b: Aabb3, mut line: impl FnMut(Vec3, Vec3)) {
    let p = |i: usize| {
        Vec3::new(
            if i & 1 == 0 { b.min.x } else { b.max.x },
            if i & 2 == 0 { b.min.y } else { b.max.y },
            if i & 4 == 0 { b.min.z } else { b.max.z },
        )
    };
    for i in 0..8 {
        for k in [1, 2, 4] {
            if i & k == 0 {
                line(p(i), p(i | k));
            }
        }
    }
}
fn ring(c: Vec3, x: Vec3, y: Vec3, line: &mut impl FnMut(Vec3, Vec3)) {
    let mut last = c + x;
    for i in 1..=24 {
        let (s, t) = sin_cos(i as f32 * (::core::f32::consts::TAU / 24.));
        let p = c + x * t + y * s;
        line(last, p);
        last = p;
    }
}
fn wire(shape: &Shape3d, tf: Transform3, color: u32, sink: &mut dyn DebugDraw3d) {
    let mut line = |a, b| sink.line(tf.transform_point(a), tf.transform_point(b), color);
    match shape.baked() {
        Shape3d::HalfSpace(h) => {
            let p = h.normal * h.offset;
            let x = h
                .normal
                .cross(if abs_f32(h.normal.x) < 0.9 {
                    Vec3::X
                } else {
                    Vec3::Z
                })
                .normalize_or_zero();
            ring(p, x, h.normal.cross(x), &mut line);
            line(p, p + h.normal);
        }
        Shape3d::TaperedCapsule(c) => {
            let v = c.b - c.a;
            let length = v.length();
            let dr = c.radius_b - c.radius_a;
            if length <= abs_f32(dr) {
                let (center, radius) = if dr > 0. {
                    (c.b, c.radius_b)
                } else {
                    (c.a, c.radius_a)
                };
                return wire(
                    &Shape3d::Sphere(Sphere3d { center, radius }),
                    tf,
                    color,
                    sink,
                );
            }
            let axis = v.normalize_or_zero();
            let x = axis
                .cross(if abs_f32(axis.x) < 0.9 {
                    Vec3::X
                } else {
                    Vec3::Z
                })
                .normalize_or_zero();
            let y = axis.cross(x);
            let k = dr / length;
            let s = sqrt_f32(1. - k * k);
            for (p, r, pole) in [(c.a, c.radius_a, -axis), (c.b, c.radius_b, axis)] {
                ring(p - axis * (r * k), x * (s * r), y * (s * r), &mut line);
                for dir in [x, y, -x, -y] {
                    let n = dir * s - axis * k;
                    let mut last = p + n * r;
                    for i in 1..=12 {
                        let t = i as f32 / 12.;
                        let next = p + (n * (1. - t) + pole * t).normalize_or_zero() * r;
                        line(last, next);
                        last = next;
                    }
                }
            }
            for dir in [x, y, -x, -y] {
                let n = dir * s - axis * k;
                line(c.a + n * c.radius_a, c.b + n * c.radius_b)
            }
        }
        Shape3d::Box(b) => box_edges(Aabb3::new(-b.half_extents, b.half_extents), line),
        Shape3d::Sphere(s) => {
            for (x, y) in [(Vec3::X, Vec3::Y), (Vec3::Y, Vec3::Z), (Vec3::Z, Vec3::X)] {
                ring(s.center, x * s.radius, y * s.radius, &mut line);
            }
        }
        Shape3d::Capsule(_) | Shape3d::Cylinder(_) => {
            let (a, b, r, round) = match shape.baked() {
                Shape3d::Capsule(c) => (c.a, c.b, c.radius, true),
                Shape3d::Cylinder(c) => (
                    -Vec3::Y * c.half_height,
                    Vec3::Y * c.half_height,
                    c.radius,
                    false,
                ),
                _ => return,
            };
            let axis = if a == b {
                Vec3::Y
            } else {
                (b - a).normalize_or_zero()
            };
            let x = axis
                .cross(if abs_f32(axis.x) < 0.9 {
                    Vec3::X
                } else {
                    Vec3::Z
                })
                .normalize_or_zero()
                * r;
            let y = axis.cross(x);
            for (c, n) in [(a, -axis), (b, axis)] {
                ring(c, x, y, &mut line);
                if round {
                    for v in [x, y] {
                        let mut last = c + v;
                        for i in 1..=12 {
                            let (s, t) = sin_cos(i as f32 * (::core::f32::consts::PI / 12.));
                            let p = c + v * t + n * (s * r);
                            line(last, p);
                            last = p;
                        }
                    }
                }
            }
            for d in [x, y, -x, -y] {
                line(a + d, b + d);
            }
        }
        Shape3d::ConvexHull(h) => {
            for (i, e) in h.half_edges().iter().enumerate() {
                if i < e.twin as usize {
                    let twin = h.half_edges()[e.twin as usize];
                    line(
                        h.vertices()[e.origin as usize],
                        h.vertices()[twin.origin as usize],
                    );
                }
            }
        }
        Shape3d::TriMesh(m) => {
            for face in m.indices() {
                let [a, b, c] = face.map(|i| m.vertices()[i as usize]);
                line(a, b);
                line(b, c);
                line(c, a);
            }
        }
        Shape3d::Voxels(v) => v.visit_triangles(|_, [a, b, c]| {
            line(a, b);
            line(b, c);
            line(c, a);
        }),
        Shape3d::HeightField(h) => {
            for z in 0..h.rows() - 1 {
                for x in 0..h.cols() - 1 {
                    for t in 0..2 {
                        if let Some([a, b, c]) = h.triangle(x, z, t) {
                            line(a, b);
                            line(b, c);
                            line(c, a);
                        }
                    }
                }
            }
        }
        Shape3d::Scaled(_) => {}
    }
}
