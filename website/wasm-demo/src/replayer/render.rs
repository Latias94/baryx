use super::diff::{body_diverges_2d, body_diverges_3d};
use super::track::WorldSlot;
use crate::draw::Geometry;
use baryx::core::rollback::DigestMode;
use baryx_2d::{DebugDraw2d, DebugDrawFlags, Shape2d, Vec2};
use baryx_3d::{DebugDraw3d, Shape3d, Vec3};

const GHOST_COLOR: u32 = 0xff46_60ff;
const GHOST_PRIMARY: u32 = 0xffb0_40ff;
const DELTA_ARROW: u32 = 0xffe0_66ff;

pub(super) fn draw_world_slot(slot: &WorldSlot, flags: DebugDrawFlags, g: &mut Geometry) {
    match slot {
        WorldSlot::D2(w) => w.debug_draw(flags, g),
        WorldSlot::D3(w) => w.debug_draw(flags, g),
    }
}

fn draw_box_wire_3d(g: &mut Geometry, min: Vec3, max: Vec3, color: u32) {
    let c = [
        Vec3::new(min.x, min.y, min.z),
        Vec3::new(max.x, min.y, min.z),
        Vec3::new(max.x, max.y, min.z),
        Vec3::new(min.x, max.y, min.z),
        Vec3::new(min.x, min.y, max.z),
        Vec3::new(max.x, min.y, max.z),
        Vec3::new(max.x, max.y, max.z),
        Vec3::new(min.x, max.y, max.z),
    ];
    for (u, v) in [
        (0, 1),
        (1, 2),
        (2, 3),
        (3, 0),
        (4, 5),
        (5, 6),
        (6, 7),
        (7, 4),
        (0, 4),
        (1, 5),
        (2, 6),
        (3, 7),
    ] {
        DebugDraw3d::line(g, c[u], c[v], color);
    }
}

fn draw_box_wire_2d(g: &mut Geometry, min: Vec2, max: Vec2, color: u32) {
    let a = Vec2::new(min.x, min.y);
    let b = Vec2::new(max.x, min.y);
    let c = Vec2::new(max.x, max.y);
    let d = Vec2::new(min.x, max.y);
    DebugDraw2d::line(g, a, b, color);
    DebugDraw2d::line(g, b, c, color);
    DebugDraw2d::line(g, c, d, color);
    DebugDraw2d::line(g, d, a, color);
}

fn draw_ring_3d(g: &mut Geometry, center: Vec3, u: Vec3, v: Vec3, r: f32, color: u32) {
    const SEG: usize = 16;
    let step = core::f32::consts::TAU / SEG as f32;
    let mut prev = center + u * r;
    for i in 1..=SEG {
        let (s, c) = verim::math::sin_cos(i as f32 * step);
        let cur = center + u * (c * r) + v * (s * r);
        DebugDraw3d::line(g, prev, cur, color);
        prev = cur;
    }
}

fn ortho_basis(axis: Vec3) -> (Vec3, Vec3) {
    let n = axis.normalize_or_zero();
    let ref_v = if verim::math::abs_f32(n.y) < 0.9 {
        Vec3::Y
    } else {
        Vec3::X
    };
    let u = n.cross(ref_v).normalize_or_zero();
    let v = n.cross(u);
    (u, v)
}

fn draw_shape_wire_3d(g: &mut Geometry, shape: &Shape3d, tf: baryx_3d::Transform3, color: u32) {
    match shape {
        Shape3d::Box(b) => {
            let h = b.half_extents;
            let pts = [
                Vec3::new(-h.x, -h.y, -h.z),
                Vec3::new(h.x, -h.y, -h.z),
                Vec3::new(h.x, h.y, -h.z),
                Vec3::new(-h.x, h.y, -h.z),
                Vec3::new(-h.x, -h.y, h.z),
                Vec3::new(h.x, -h.y, h.z),
                Vec3::new(h.x, h.y, h.z),
                Vec3::new(-h.x, h.y, h.z),
            ]
            .map(|p| tf.transform_point(p));
            for (u, v) in [
                (0, 1),
                (1, 2),
                (2, 3),
                (3, 0),
                (4, 5),
                (5, 6),
                (6, 7),
                (7, 4),
                (0, 4),
                (1, 5),
                (2, 6),
                (3, 7),
            ] {
                DebugDraw3d::line(g, pts[u], pts[v], color);
            }
        }
        Shape3d::Sphere(s) => {
            let c = tf.transform_point(s.center);
            let ax = tf.q.rotate(Vec3::X);
            let ay = tf.q.rotate(Vec3::Y);
            let az = tf.q.rotate(Vec3::Z);
            draw_ring_3d(g, c, ax, ay, s.radius, color);
            draw_ring_3d(g, c, ay, az, s.radius, color);
            draw_ring_3d(g, c, az, ax, s.radius, color);
        }
        Shape3d::Capsule(cap) => {
            let wa = tf.transform_point(cap.a);
            let wb = tf.transform_point(cap.b);
            let axis = wb - wa;
            let (u, v) = if axis.length_squared() > 1e-12 {
                ortho_basis(axis)
            } else {
                (tf.q.rotate(Vec3::X), tf.q.rotate(Vec3::Z))
            };
            draw_ring_3d(g, wa, u, v, cap.radius, color);
            draw_ring_3d(g, wb, u, v, cap.radius, color);
            for dir in [u, -u, v, -v] {
                DebugDraw3d::line(g, wa + dir * cap.radius, wb + dir * cap.radius, color);
            }
        }
        Shape3d::Cylinder(cyl) => {
            let top = tf.transform_point(Vec3::new(0.0, cyl.half_height, 0.0));
            let bot = tf.transform_point(Vec3::new(0.0, -cyl.half_height, 0.0));
            let u = tf.q.rotate(Vec3::X);
            let v = tf.q.rotate(Vec3::Z);
            draw_ring_3d(g, top, u, v, cyl.radius, color);
            draw_ring_3d(g, bot, u, v, cyl.radius, color);
            for dir in [u, -u, v, -v] {
                DebugDraw3d::line(g, top + dir * cyl.radius, bot + dir * cyl.radius, color);
            }
        }
        _ => {
            let aabb = shape.compute_aabb(tf);
            draw_box_wire_3d(g, aabb.min, aabb.max, color);
        }
    }
}

fn draw_circle_2d(g: &mut Geometry, center: Vec2, radius: f32, color: u32) {
    const SEG: usize = 20;
    let step = core::f32::consts::TAU / SEG as f32;
    let mut prev = center + Vec2::new(radius, 0.0);
    for i in 1..=SEG {
        let (s, c) = verim::math::sin_cos(i as f32 * step);
        let cur = center + Vec2::new(c * radius, s * radius);
        DebugDraw2d::line(g, prev, cur, color);
        prev = cur;
    }
}

fn draw_shape_wire_2d(g: &mut Geometry, shape: &Shape2d, tf: baryx_2d::Transform2, color: u32) {
    match shape {
        Shape2d::Box(b) => {
            let h = b.half_extents;
            let pts = [
                Vec2::new(-h.x, -h.y),
                Vec2::new(h.x, -h.y),
                Vec2::new(h.x, h.y),
                Vec2::new(-h.x, h.y),
            ]
            .map(|p| tf.transform_point(p));
            for (u, v) in [(0, 1), (1, 2), (2, 3), (3, 0)] {
                DebugDraw2d::line(g, pts[u], pts[v], color);
            }
        }
        Shape2d::Circle(c) => {
            draw_circle_2d(g, tf.transform_point(c.center), c.radius, color);
        }
        Shape2d::Capsule(cap) => {
            let wa = tf.transform_point(cap.a);
            let wb = tf.transform_point(cap.b);
            let d = wb - wa;
            let n = if d.length_squared() > 1e-12 {
                let u = d.normalize_or_zero();
                Vec2::new(-u.y, u.x)
            } else {
                Vec2::Y
            };
            DebugDraw2d::line(g, wa + n * cap.radius, wb + n * cap.radius, color);
            DebugDraw2d::line(g, wa - n * cap.radius, wb - n * cap.radius, color);
            draw_circle_2d(g, wa, cap.radius, color);
            draw_circle_2d(g, wb, cap.radius, color);
        }
        Shape2d::Segment(seg) => {
            DebugDraw2d::line(
                g,
                tf.transform_point(seg.a),
                tf.transform_point(seg.b),
                color,
            );
        }
        Shape2d::Polygon(poly) => {
            let n = poly.count as usize;
            if n >= 3 {
                for i in 0..n {
                    let a = tf.transform_point(poly.vertices[i]);
                    let b = tf.transform_point(poly.vertices[(i + 1) % n]);
                    DebugDraw2d::line(g, a, b, color);
                }
            }
        }
        _ => {
            let aabb = shape.compute_aabb(tf);
            draw_box_wire_2d(g, aabb.min, aabb.max, color);
        }
    }
}

pub(super) fn draw_diff_overlay(
    a: &WorldSlot,
    b: &WorldSlot,
    primary_body_raw: Option<u64>,
    g: &mut Geometry,
) {
    match (a, b) {
        (WorldSlot::D3(wa), WorldSlot::D3(wb)) => {
            if wa.state_digest(DigestMode::ExactInternal).ok()
                == wb.state_digest(DigestMode::ExactInternal).ok()
            {
                return;
            }
            wb.visit_shapes(|_, owner, desc| {
                let Some(pb) = wb.body_transform(owner) else {
                    return;
                };
                if !body_diverges_3d(wa, wb, owner).0 {
                    return;
                }
                let tf = baryx_3d::Transform3 {
                    p: pb.p + pb.q.rotate(desc.local_transform.p),
                    q: pb.q * desc.local_transform.q,
                };
                let is_primary = primary_body_raw == Some(owner.raw());
                draw_shape_wire_3d(
                    g,
                    &desc.shape,
                    tf,
                    if is_primary {
                        GHOST_PRIMARY
                    } else {
                        GHOST_COLOR
                    },
                );
            });

            wa.visit_bodies(|id, pa| {
                let Some(pb) = wb.body_transform(id) else {
                    return;
                };
                let is_primary = primary_body_raw == Some(id.raw());
                let dp = (pb.p - pa.p).length();
                if dp > 1e-4 {
                    DebugDraw3d::line(g, pa.p, pb.p, DELTA_ARROW);
                    DebugDraw3d::point(g, pb.p, 6.0, GHOST_COLOR);
                }
                if is_primary {
                    let half = Vec3::splat(0.62);
                    draw_box_wire_3d(g, pa.p - half, pa.p + half, GHOST_PRIMARY);
                    DebugDraw3d::point(g, pa.p, 7.0, GHOST_PRIMARY);
                }
            });
        }
        (WorldSlot::D2(wa), WorldSlot::D2(wb)) => {
            if wa.canonical_digest(DigestMode::ExactInternal).ok()
                == wb.canonical_digest(DigestMode::ExactInternal).ok()
            {
                return;
            }
            wb.visit_shapes(|_, owner, desc| {
                let Some(pb) = wb.body_transform(owner) else {
                    return;
                };
                if !body_diverges_2d(wa, wb, owner).0 {
                    return;
                }
                let tf = baryx_2d::Transform2 {
                    p: pb.transform_point(desc.local_transform.p),
                    q: pb.q * desc.local_transform.q,
                };
                let is_primary = primary_body_raw == Some(owner.raw());
                draw_shape_wire_2d(
                    g,
                    &desc.shape,
                    tf,
                    if is_primary {
                        GHOST_PRIMARY
                    } else {
                        GHOST_COLOR
                    },
                );
            });

            wa.visit_bodies(|id, pa| {
                let Some(pb) = wb.body_transform(id) else {
                    return;
                };
                let is_primary = primary_body_raw == Some(id.raw());
                let dp = (pb.p - pa.p).length();
                if dp > 1e-4 {
                    DebugDraw2d::line(g, pa.p, pb.p, DELTA_ARROW);
                    DebugDraw2d::point(g, pb.p, 6.0, GHOST_COLOR);
                }
                if is_primary {
                    let half = Vec2::splat(0.62);
                    draw_box_wire_2d(g, pa.p - half, pa.p + half, GHOST_PRIMARY);
                    DebugDraw2d::point(g, pa.p, 7.0, GHOST_PRIMARY);
                }
            });
        }
        _ => {}
    }
}
