//! Zero-allocation debug draw helpers for 2D and 3D virtual characters.

use crate::GroundState;
use baryx_foundation::math::{min_f32, sin_cos};

const GROUND_ON: u32 = 0x5ee08aff;
const GROUND_STEEP: u32 = 0xffd54fff;
const GROUND_UNSUPPORTED: u32 = 0xff8a65ff;
const GROUND_AIR: u32 = 0x57c4ffff;
const SUPPORT_NORMAL: u32 = 0x45efb5ff;
const CONTACT_SOLID: u32 = 0xff4660ff;
const CONTACT_SENSOR: u32 = 0xffb040ff;
const VELOCITY: u32 = 0xffe066ff;
const UP_AXIS: u32 = 0x78ee88ff;

fn state_color(state: GroundState) -> u32 {
    match state {
        GroundState::OnGround => GROUND_ON,
        GroundState::OnSteepGround => GROUND_STEEP,
        GroundState::NotSupported => GROUND_UNSUPPORTED,
        GroundState::InAir => GROUND_AIR,
    }
}

#[cfg(feature = "2d")]
mod draw2d {
    use super::*;
    use crate::d2::CharacterVirtual2d;
    #[cfg(feature = "f64-world")]
    use crate::d2::CharacterVirtual2dF64;
    use baryx_2d::{DebugDraw2d, Shape2d, Transform2, Vec2};
    #[cfg(feature = "f64-world")]
    use baryx_foundation::math::DVec2;
    use core::f32::consts::PI;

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

    fn polygon_2d(v: &[Vec2], mut line: impl FnMut(Vec2, Vec2)) {
        for (a, b) in v.iter().zip(v.iter().cycle().skip(1)) {
            line(*a, *b);
        }
    }

    fn capsule_2d(a: Vec2, b: Vec2, r: f32, mut line: impl FnMut(Vec2, Vec2)) {
        let x = if a == b {
            Vec2::X
        } else {
            (b - a).normalize_or_zero()
        };
        let y = Vec2::new(-x.y, x.x);
        for (c, sign) in [(a, -1.0), (b, 1.0)] {
            let mut last = c - y * (r * sign);
            for i in 1..=12 {
                let (s, cos) = sin_cos(i as f32 * (PI / 12.0));
                let p = c + (x * s - y * cos) * (r * sign);
                line(last, p);
                last = p;
            }
            if a != b {
                line(a + y * (r * sign), b + y * (r * sign));
            }
        }
    }

    fn wire_2d(shape: &Shape2d, tf: Transform2, color: u32, sink: &mut dyn DebugDraw2d) {
        let pt = |p: Vec2| tf.p + tf.q.rotate(p);
        let mut line = |a: Vec2, b: Vec2| sink.line(pt(a), pt(b), color);
        match shape {
            Shape2d::Scaled(s) => wire_2d(s.shape(), tf, color, sink),
            Shape2d::Box(b) => polygon_2d(b.to_polygon().vertices(), line),
            Shape2d::Polygon(p) => polygon_2d(p.vertices(), line),
            Shape2d::Segment(s) => line(s.a, s.b),
            Shape2d::ChainSegment(s) => line(s.a, s.b),
            Shape2d::Circle(c) => capsule_2d(c.center, c.center, c.radius, line),
            Shape2d::Capsule(c) => capsule_2d(c.a, c.b, c.radius, line),
        }
    }

    impl CharacterVirtual2d {
        /// Emit character wireframe, support normal, active contacts, velocity, and up axis
        /// without heap allocations.
        pub fn debug_draw(&self, sink: &mut dyn DebugDraw2d) {
            self.debug_draw_relative_to(Vec2::ZERO, sink);
        }

        /// Emit character debug geometry relative to `origin` without heap allocations.
        pub fn debug_draw_relative_to(&self, origin: Vec2, sink: &mut dyn DebugDraw2d) {
            let pos = self.position() - origin;
            let rot = self.rotation();
            let color = state_color(self.ground_state());
            let shape_tf = Transform2 {
                p: pos + rot.rotate(self.shape_offset()),
                q: rot,
            };
            wire_2d(self.shape(), shape_tf, color, sink);
            sink.point(pos, 4.0, color);

            let up = self.up();
            if up.length_squared() > 1e-12 {
                draw_arrow_2d(pos, pos + up * 0.5, UP_AXIS, sink);
            }
            let vel = self.linear_velocity();
            if vel.length_squared() > 1e-12 {
                draw_arrow_2d(pos, pos + vel * 0.25, VELOCITY, sink);
            }
            if let Some(support) = self.ground_contact() {
                let sp = support.position - origin;
                sink.point(sp, 5.0, SUPPORT_NORMAL);
                draw_arrow_2d(sp, sp + support.surface_normal * 0.4, SUPPORT_NORMAL, sink);
            }
            for i in 0..self.active_contact_count() {
                if let Some(c) = self.active_contact(i) {
                    let cp = c.position - origin;
                    let cc = if c.is_sensor {
                        CONTACT_SENSOR
                    } else {
                        CONTACT_SOLID
                    };
                    sink.point(cp, 4.0, cc);
                    sink.line(cp, cp + c.normal * 0.25, cc);
                }
            }
        }
    }

    #[cfg(feature = "f64-world")]
    impl CharacterVirtual2dF64 {
        /// Emit character debug geometry relative to the world origin without heap allocations.
        pub fn debug_draw(&self, sink: &mut dyn DebugDraw2d) {
            self.debug_draw_relative_to(DVec2::ZERO, sink);
        }

        /// Emit character debug geometry relative to `origin`, subtracting in `f64` before
        /// narrowing to `f32`, without heap allocations.
        pub fn debug_draw_relative_to(&self, origin: DVec2, sink: &mut dyn DebugDraw2d) {
            let pos = self.position().sub_to_f32(origin);
            let rot = self.rotation();
            let color = state_color(self.ground_state());
            let shape_tf = Transform2 {
                p: pos + rot.rotate(self.shape_offset()),
                q: rot,
            };
            wire_2d(self.shape(), shape_tf, color, sink);
            sink.point(pos, 4.0, color);

            let up = self.up();
            if up.length_squared() > 1e-12 {
                draw_arrow_2d(pos, pos + up * 0.5, UP_AXIS, sink);
            }
            let vel = self.linear_velocity();
            if vel.length_squared() > 1e-12 {
                draw_arrow_2d(pos, pos + vel * 0.25, VELOCITY, sink);
            }
            if let Some(support) = self.ground_contact() {
                let sp = support.position.sub_to_f32(origin);
                sink.point(sp, 5.0, SUPPORT_NORMAL);
                draw_arrow_2d(sp, sp + support.surface_normal * 0.4, SUPPORT_NORMAL, sink);
            }
            for i in 0..self.active_contact_count() {
                if let Some(c) = self.active_contact(i) {
                    let cp = c.position.sub_to_f32(origin);
                    let cc = if c.is_sensor {
                        CONTACT_SENSOR
                    } else {
                        CONTACT_SOLID
                    };
                    sink.point(cp, 4.0, cc);
                    sink.line(cp, cp + c.normal * 0.25, cc);
                }
            }
        }
    }
}

#[cfg(feature = "3d")]
mod draw3d {
    use super::*;
    use crate::d3::CharacterVirtual3d;
    use baryx_3d::{Aabb3, DebugDraw3d, Shape3d, Sphere3d, Transform3, Vec3, WorldPos3};
    use baryx_foundation::math::{abs_f32, sqrt_f32};
    use core::f32::consts::{PI, TAU};

    fn draw_arrow_3d(from: Vec3, to: Vec3, color: u32, sink: &mut dyn DebugDraw3d) {
        sink.line(from, to, color);
        let d = to - from;
        let len = d.length();
        if len > 1e-5 {
            let dir = d * (1.0 / len);
            let side = dir
                .cross(if abs_f32(dir.x) < 0.9 {
                    Vec3::X
                } else {
                    Vec3::Z
                })
                .normalize_or_zero();
            let head = min_f32(len * 0.25, 0.12);
            let base = to - dir * head;
            sink.line(to, base + side * (head * 0.45), color);
            sink.line(to, base - side * (head * 0.45), color);
        }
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
            let (s, t) = sin_cos(i as f32 * (TAU / 24.0));
            let p = c + x * t + y * s;
            line(last, p);
            last = p;
        }
    }

    fn wire_3d(shape: &Shape3d, tf: Transform3, color: u32, sink: &mut dyn DebugDraw3d) {
        let mut line =
            |a: Vec3, b: Vec3| sink.line(tf.transform_point(a), tf.transform_point(b), color);
        match shape {
            Shape3d::Scaled(s) => wire_3d(s.shape(), tf, color, sink),
            Shape3d::Box(b) => box_edges(Aabb3::new(-b.half_extents, b.half_extents), line),
            Shape3d::Sphere(s) => {
                for (x, y) in [(Vec3::X, Vec3::Y), (Vec3::Y, Vec3::Z), (Vec3::Z, Vec3::X)] {
                    ring(s.center, x * s.radius, y * s.radius, &mut line);
                }
            }
            Shape3d::Capsule(_) | Shape3d::Cylinder(_) => {
                let (a, b, r, round) = match shape {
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
                                let (s, t) = sin_cos(i as f32 * (PI / 12.0));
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
            Shape3d::TaperedCylinder(c) => {
                let top = Vec3::Y * c.half_height;
                for (center, radius) in [(top, c.top_radius), (-top, c.bottom_radius)] {
                    if radius > 0. {
                        ring(center, Vec3::X * radius, Vec3::Z * radius, &mut line);
                    }
                }
                for d in [Vec3::X, Vec3::Z, -Vec3::X, -Vec3::Z] {
                    line(-top + d * c.bottom_radius, top + d * c.top_radius);
                }
            }
            Shape3d::TaperedCapsule(c) => {
                let v = c.b - c.a;
                let length = v.length();
                let dr = c.radius_b - c.radius_a;
                if length <= abs_f32(dr) {
                    let (center, radius) = if dr > 0.0 {
                        (c.b, c.radius_b)
                    } else {
                        (c.a, c.radius_a)
                    };
                    return wire_3d(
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
                let s = sqrt_f32(1.0 - k * k);
                for (p, r, pole) in [(c.a, c.radius_a, -axis), (c.b, c.radius_b, axis)] {
                    ring(p - axis * (r * k), x * (s * r), y * (s * r), &mut line);
                    for dir in [x, y, -x, -y] {
                        let n = dir * s - axis * k;
                        let mut last = p + n * r;
                        for i in 1..=12 {
                            let t = i as f32 / 12.0;
                            let next = p + (n * (1.0 - t) + pole * t).normalize_or_zero() * r;
                            line(last, next);
                            last = next;
                        }
                    }
                }
                for dir in [x, y, -x, -y] {
                    let n = dir * s - axis * k;
                    line(c.a + n * c.radius_a, c.b + n * c.radius_b);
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
            _ => {
                box_edges(shape.compute_aabb(Transform3::IDENTITY), line);
            }
        }
    }

    impl<P: WorldPos3> CharacterVirtual3d<P> {
        /// Emit character wireframe, support normal, active contacts, velocity, and up axis
        /// relative to the world origin without heap allocations.
        pub fn debug_draw(&self, sink: &mut dyn DebugDraw3d) {
            self.debug_draw_relative_to(P::default(), sink);
        }

        /// Emit character debug geometry relative to `origin`, subtracting in world precision
        /// before narrowing to `f32`, without heap allocations.
        pub fn debug_draw_relative_to(&self, origin: P, sink: &mut dyn DebugDraw3d) {
            let pos = self.position().sub_to_f32(origin);
            let rot = self.rotation();
            let color = state_color(self.ground_state());
            let shape_tf = Transform3 {
                p: pos + rot.rotate(self.shape_offset()),
                q: rot,
            };
            wire_3d(self.shape(), shape_tf, color, sink);
            sink.point(pos, 4.0, color);

            let up = self.up();
            if up.length_squared() > 1e-12 {
                draw_arrow_3d(pos, pos + up * 0.5, UP_AXIS, sink);
            }
            let vel = self.linear_velocity();
            if vel.length_squared() > 1e-12 {
                draw_arrow_3d(pos, pos + vel * 0.25, VELOCITY, sink);
            }
            if let Some(support) = self.ground_contact() {
                let sp = support.position.sub_to_f32(origin);
                sink.point(sp, 5.0, SUPPORT_NORMAL);
                draw_arrow_3d(sp, sp + support.surface_normal * 0.4, SUPPORT_NORMAL, sink);
            }
            for i in 0..self.active_contact_count() {
                if let Some(c) = self.active_contact(i) {
                    let cp = c.position.sub_to_f32(origin);
                    let cc = if c.is_sensor {
                        CONTACT_SENSOR
                    } else {
                        CONTACT_SOLID
                    };
                    sink.point(cp, 4.0, cc);
                    sink.line(cp, cp + c.normal * 0.25, cc);
                }
            }
        }
    }
}
