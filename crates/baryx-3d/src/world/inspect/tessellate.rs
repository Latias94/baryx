use super::*;
pub(super) fn draw_triad_3d(p: Vec3, q: Quat, len: f32, sink: &mut dyn DebugDraw3d) {
    sink.line(p, p + q.rotate(Vec3::X * len), AXIS_X);
    sink.line(p, p + q.rotate(Vec3::Y * len), AXIS_Y);
    sink.line(p, p + q.rotate(Vec3::Z * len), AXIS_Z);
}

pub(super) fn draw_arrow_3d(from: Vec3, to: Vec3, color: u32, sink: &mut dyn DebugDraw3d) {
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

pub(super) fn draw_angle_arc_3d(
    origin: Vec3,
    axis: Vec3,
    ref_dir: Vec3,
    lo: f32,
    hi: f32,
    radius: f32,
    sink: &mut dyn DebugDraw3d,
) {
    let lo_q = Quat::from_axis_angle(axis, lo);
    let hi_q = Quat::from_axis_angle(axis, hi);
    let lo_dir = lo_q.rotate(ref_dir);
    let hi_dir = hi_q.rotate(ref_dir);
    sink.line(origin, origin + lo_dir * radius, JOINT_LIMIT);
    sink.line(origin, origin + hi_dir * radius, JOINT_LIMIT);
    let span = if lo > hi { (hi - lo) + TAU } else { hi - lo };
    let steps = 16usize;
    let mut prev = origin + lo_dir * radius;
    for i in 1..=steps {
        let ang = lo + span * (i as f32 / steps as f32);
        let next = origin + Quat::from_axis_angle(axis, ang).rotate(ref_dir) * radius;
        sink.line(prev, next, JOINT_LIMIT);
        prev = next;
    }
}

pub(super) fn draw_swing_cone_3d(
    apex: Vec3,
    qa: Quat,
    qb: Quat,
    normal_half: f32,
    plane_half: f32,
    length: f32,
    sink: &mut dyn DebugDraw3d,
) {
    let sn = sin(0.5 * clamp_f32(normal_half, 0.0, PI));
    let sp = sin(0.5 * clamp_f32(plane_half, 0.0, PI));
    let rim_point = |phi: f32| -> Vec3 {
        let (s, c) = sin_cos(phi);
        let sy = sp * c;
        let sz = sn * s;
        let sq = sy * sy + sz * sz;
        let sw = sqrt_f32(max_f32(0.0, 1.0 - sq));
        let q_swing = Quat::from_xyzw(0.0, sy, sz, sw).normalize();
        apex + qa.rotate(q_swing.rotate(Vec3::X)) * length
    };
    let steps = 24usize;
    let mut prev = rim_point(0.0);
    for i in 1..=steps {
        let phi = i as f32 * (TAU / steps as f32);
        let next = rim_point(phi);
        sink.line(prev, next, JOINT_LIMIT);
        prev = next;
    }
    for k in 0..4 {
        let phi = k as f32 * (TAU * 0.25);
        sink.line(apex, rim_point(phi), JOINT_LIMIT);
    }
    // Current child twist axis
    sink.line(apex, apex + qb.rotate(Vec3::X) * (length * 0.9), JOINT);
}

pub(super) fn draw_joint_limits_3d(
    p: Vec3,
    q: Vec3,
    qa: Quat,
    qb: Quat,
    kind: JointKind3d,
    sink: &mut dyn DebugDraw3d,
) {
    match kind {
        JointKind3d::Revolute(crate::RevoluteJoint3d {
            limits: Some((lo, hi)),
            ..
        }) => {
            let axis = qa.rotate(Vec3::X);
            let ref_y = qa.rotate(Vec3::Y);
            draw_arrow_3d(p, p + axis * 0.25, AXIS_X, sink);
            draw_angle_arc_3d(p, axis, ref_y, lo, hi, 0.35, sink);
            sink.line(p, p + qb.rotate(Vec3::Y) * 0.3, JOINT);
        }
        JointKind3d::Prismatic(Some((lo, hi)), _) => {
            let axis = qa.rotate(Vec3::X);
            let tick = qa.rotate(Vec3::Y) * 0.08;
            let a_pt = p + axis * lo;
            let b_pt = p + axis * hi;
            sink.line(a_pt, b_pt, JOINT_LIMIT);
            sink.line(a_pt - tick, a_pt + tick, JOINT_LIMIT);
            sink.line(b_pt - tick, b_pt + tick, JOINT_LIMIT);
            sink.point(q, 3.0, JOINT_LIMIT);
        }
        JointKind3d::Distance(min_d, max_d) => {
            let dir = (q - p).normalize_or_zero();
            let dir = if dir == Vec3::ZERO { Vec3::X } else { dir };
            let side = dir
                .cross(if abs_f32(dir.x) < 0.9 {
                    Vec3::X
                } else {
                    Vec3::Z
                })
                .normalize_or_zero()
                * 0.06;
            let lo_pt = p + dir * min_d;
            let hi_pt = p + dir * max_d;
            sink.line(lo_pt, hi_pt, JOINT_LIMIT);
            sink.line(lo_pt - side, lo_pt + side, JOINT_LIMIT);
            sink.line(hi_pt - side, hi_pt + side, JOINT_LIMIT);
        }
        JointKind3d::SwingTwist(st) => {
            draw_swing_cone_3d(
                p,
                qa,
                qb,
                st.normal_half_cone_angle,
                st.plane_half_cone_angle,
                0.35,
                sink,
            );
            if let AngularLimitRange3d::Limited(lo, hi) =
                normalize_angular_limits(st.twist_min, st.twist_max)
            {
                draw_angle_arc_3d(
                    p,
                    qa.rotate(Vec3::X),
                    qa.rotate(Vec3::Y),
                    lo,
                    hi,
                    0.22,
                    sink,
                );
            }
        }
        JointKind3d::Generic6Dof(axes) => {
            let basis = [Vec3::X, Vec3::Y, Vec3::Z];
            for (k, &axis_rule) in axes[..3].iter().enumerate() {
                if let JointAxis3d::Limited(lo, hi) = axis_rule {
                    let dir = qa.rotate(basis[k]);
                    let perp = qa.rotate(basis[(k + 1) % 3]) * 0.06;
                    let a_pt = p + dir * lo;
                    let b_pt = p + dir * hi;
                    sink.line(a_pt, b_pt, JOINT_LIMIT);
                    sink.line(a_pt - perp, a_pt + perp, JOINT_LIMIT);
                    sink.line(b_pt - perp, b_pt + perp, JOINT_LIMIT);
                }
            }
            for (k, &axis_rule) in axes[3..6].iter().enumerate() {
                if let JointAxis3d::Limited(lo, hi) = axis_rule {
                    let axis = qa.rotate(basis[k]);
                    let ref_dir = qa.rotate(basis[(k + 1) % 3]);
                    draw_angle_arc_3d(p, axis, ref_dir, lo, hi, 0.28, sink);
                }
            }
        }
        _ => {}
    }
}

pub(super) fn draw_bounds_3d(b: Aabb3, color: u32, sink: &mut dyn DebugDraw3d) {
    box_edges(b, |a, b| sink.line(a, b, color));
}
pub(super) fn box_edges(b: Aabb3, mut line: impl FnMut(Vec3, Vec3)) {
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
pub(super) fn ring(c: Vec3, x: Vec3, y: Vec3, line: &mut impl FnMut(Vec3, Vec3)) {
    let mut last = c + x;
    for i in 1..=24 {
        let (s, t) = sin_cos(i as f32 * (TAU / 24.0));
        let p = c + x * t + y * s;
        line(last, p);
        last = p;
    }
}
pub(super) fn solid_3d(
    shape: &Shape3d,
    tf: Transform3,
    color: u32,
    halfspace_normal_line: bool,
    sink: &mut dyn DebugDraw3d,
) {
    let mut tri = |a: Vec3, b: Vec3, c: Vec3| {
        sink.triangle(
            tf.transform_point(a),
            tf.transform_point(b),
            tf.transform_point(c),
            color,
        );
    };
    match shape {
        Shape3d::Scaled(s) => solid_3d(s.shape(), tf, color, halfspace_normal_line, sink),
        Shape3d::OffsetCenterOfMass(o) => {
            solid_3d(o.inner(), tf, color, halfspace_normal_line, sink)
        }
        Shape3d::Empty(_) => {}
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
            let y = h.normal.cross(x);
            let steps = 16usize;
            let r = 2.0_f32;
            let mut prev = p + x * r;
            for i in 1..=steps {
                let (s, c) = sin_cos(i as f32 * (TAU / steps as f32));
                let next = p + (x * c + y * s) * r;
                tri(p, prev, next);
                prev = next;
            }
            if halfspace_normal_line {
                sink.line(
                    tf.transform_point(p),
                    tf.transform_point(p + h.normal),
                    color,
                );
            }
        }
        Shape3d::Box(b) => {
            let h = b.half_extents;
            let v = [
                Vec3::new(-h.x, -h.y, -h.z),
                Vec3::new(h.x, -h.y, -h.z),
                Vec3::new(h.x, h.y, -h.z),
                Vec3::new(-h.x, h.y, -h.z),
                Vec3::new(-h.x, -h.y, h.z),
                Vec3::new(h.x, -h.y, h.z),
                Vec3::new(h.x, h.y, h.z),
                Vec3::new(-h.x, h.y, h.z),
            ];
            for [i0, i1, i2, i3] in [
                [4, 5, 6, 7], // +Z
                [1, 0, 3, 2], // -Z
                [5, 1, 2, 6], // +X
                [0, 4, 7, 3], // -X
                [7, 6, 2, 3], // +Y
                [0, 1, 5, 4], // -Y
            ] {
                tri(v[i0], v[i1], v[i2]);
                tri(v[i0], v[i2], v[i3]);
            }
        }
        Shape3d::Sphere(s) => {
            let rings = 6usize;
            let sectors = 12usize;
            let top = s.center + Vec3::Y * s.radius;
            let bot = s.center - Vec3::Y * s.radius;
            let pt = |ring: usize, sec: usize| -> Vec3 {
                let lat = -0.5 * PI + PI * (ring as f32 / rings as f32);
                let (sl, cl) = sin_cos(lat);
                let lon = (sec % sectors) as f32 * (TAU / sectors as f32);
                let (so, co) = sin_cos(lon);
                s.center + Vec3::new(cl * co, sl, cl * so) * s.radius
            };
            for r in 0..rings {
                for sec in 0..sectors {
                    let next = (sec + 1) % sectors;
                    if r == 0 {
                        tri(bot, pt(1, sec), pt(1, next));
                    } else if r + 1 == rings {
                        tri(pt(r, sec), top, pt(r, next));
                    } else {
                        let p00 = pt(r, sec);
                        let p01 = pt(r, next);
                        let p10 = pt(r + 1, sec);
                        let p11 = pt(r + 1, next);
                        tri(p00, p10, p11);
                        tri(p00, p11, p01);
                    }
                }
            }
        }
        Shape3d::Cylinder(c) => {
            let sectors = 12usize;
            let top = Vec3::Y * c.half_height;
            let bot = -Vec3::Y * c.half_height;
            let ring_pt = |y: f32, sec: usize| -> Vec3 {
                let (so, co) = sin_cos((sec % sectors) as f32 * (TAU / sectors as f32));
                Vec3::new(co * c.radius, y, so * c.radius)
            };
            for sec in 0..sectors {
                let next = (sec + 1) % sectors;
                let b0 = ring_pt(-c.half_height, sec);
                let b1 = ring_pt(-c.half_height, next);
                let t0 = ring_pt(c.half_height, sec);
                let t1 = ring_pt(c.half_height, next);
                tri(b0, t0, t1);
                tri(b0, t1, b1);
                tri(top, t1, t0);
                tri(bot, b0, b1);
            }
        }
        Shape3d::TaperedCylinder(c) => {
            let sectors = 12usize;
            let top = Vec3::Y * c.half_height;
            let bot = -Vec3::Y * c.half_height;
            let ring_pt = |y: f32, r: f32, sec: usize| -> Vec3 {
                let (so, co) = sin_cos((sec % sectors) as f32 * (TAU / sectors as f32));
                Vec3::new(co * r, y, so * r)
            };
            for sec in 0..sectors {
                let next = (sec + 1) % sectors;
                let b0 = ring_pt(-c.half_height, c.bottom_radius, sec);
                let b1 = ring_pt(-c.half_height, c.bottom_radius, next);
                let t0 = ring_pt(c.half_height, c.top_radius, sec);
                let t1 = ring_pt(c.half_height, c.top_radius, next);
                if c.top_radius > 0.0 && c.bottom_radius > 0.0 {
                    tri(b0, t0, t1);
                    tri(b0, t1, b1);
                    tri(top, t1, t0);
                    tri(bot, b0, b1);
                } else if c.top_radius == 0.0 {
                    tri(b0, top, b1);
                    tri(bot, b0, b1);
                } else {
                    tri(bot, t0, t1);
                    tri(top, t1, t0);
                }
            }
        }
        Shape3d::Capsule(c) => {
            if c.a == c.b {
                return solid_3d(
                    &Shape3d::Sphere(Sphere3d {
                        center: c.a,
                        radius: c.radius,
                    }),
                    tf,
                    color,
                    halfspace_normal_line,
                    sink,
                );
            }
            let axis = (c.b - c.a).normalize_or_zero();
            let x = axis
                .cross(if abs_f32(axis.x) < 0.9 {
                    Vec3::X
                } else {
                    Vec3::Z
                })
                .normalize_or_zero();
            let y = axis.cross(x);
            let sectors = 12usize;
            let cap_bands = 3usize;
            let r = c.radius;
            let dir = |sec: usize| -> Vec3 {
                let (s, co) = sin_cos((sec % sectors) as f32 * (TAU / sectors as f32));
                x * co + y * s
            };
            let cap_pt = |center: Vec3, pole: Vec3, band: usize, sec: usize| -> Vec3 {
                let lat = (band as f32 / cap_bands as f32) * (0.5 * PI);
                let (sl, cl) = sin_cos(lat);
                center + (dir(sec) * cl + pole * sl) * r
            };
            let top_pole = c.b + axis * r;
            let bot_pole = c.a - axis * r;
            for sec in 0..sectors {
                let next = (sec + 1) % sectors;
                let a0 = c.a + dir(sec) * r;
                let a1 = c.a + dir(next) * r;
                let b0 = c.b + dir(sec) * r;
                let b1 = c.b + dir(next) * r;
                tri(a0, a1, b1);
                tri(a0, b1, b0);
                // Top hemisphere (+axis)
                for band in 0..cap_bands {
                    let p00 = cap_pt(c.b, axis, band, sec);
                    let p01 = cap_pt(c.b, axis, band, next);
                    if band + 1 == cap_bands {
                        tri(p00, p01, top_pole);
                    } else {
                        let p10 = cap_pt(c.b, axis, band + 1, sec);
                        let p11 = cap_pt(c.b, axis, band + 1, next);
                        tri(p00, p01, p11);
                        tri(p00, p11, p10);
                    }
                }
                // Bottom hemisphere (-axis)
                for band in 0..cap_bands {
                    let hi0 = cap_pt(c.a, -axis, band, sec);
                    let hi1 = cap_pt(c.a, -axis, band, next);
                    if band + 1 == cap_bands {
                        tri(bot_pole, hi1, hi0);
                    } else {
                        let lo0 = cap_pt(c.a, -axis, band + 1, sec);
                        let lo1 = cap_pt(c.a, -axis, band + 1, next);
                        tri(lo0, lo1, hi1);
                        tri(lo0, hi1, hi0);
                    }
                }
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
                return solid_3d(
                    &Shape3d::Sphere(Sphere3d { center, radius }),
                    tf,
                    color,
                    halfspace_normal_line,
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
            let s = sqrt_f32(max_f32(0.0, 1.0 - k * k));
            let sectors = 12usize;
            let cap_bands = 3usize;
            let tang_n = |sec: usize| -> Vec3 {
                let (sn, cn) = sin_cos((sec % sectors) as f32 * (TAU / sectors as f32));
                (x * cn + y * sn) * s - axis * k
            };
            let cap_pt = |center: Vec3, r: f32, pole: Vec3, band: usize, sec: usize| -> Vec3 {
                let t = band as f32 / cap_bands as f32;
                let n = tang_n(sec);
                center + (n * (1.0 - t) + pole * t).normalize_or_zero() * r
            };
            let top_pole = c.b + axis * c.radius_b;
            let bot_pole = c.a - axis * c.radius_a;
            for sec in 0..sectors {
                let next = (sec + 1) % sectors;
                let a0 = c.a + tang_n(sec) * c.radius_a;
                let a1 = c.a + tang_n(next) * c.radius_a;
                let b0 = c.b + tang_n(sec) * c.radius_b;
                let b1 = c.b + tang_n(next) * c.radius_b;
                tri(a0, a1, b1);
                tri(a0, b1, b0);
                // Top cap (+axis)
                for band in 0..cap_bands {
                    let p00 = cap_pt(c.b, c.radius_b, axis, band, sec);
                    let p01 = cap_pt(c.b, c.radius_b, axis, band, next);
                    if band + 1 == cap_bands {
                        tri(p00, p01, top_pole);
                    } else {
                        let p10 = cap_pt(c.b, c.radius_b, axis, band + 1, sec);
                        let p11 = cap_pt(c.b, c.radius_b, axis, band + 1, next);
                        tri(p00, p01, p11);
                        tri(p00, p11, p10);
                    }
                }
                // Bottom cap (-axis)
                for band in 0..cap_bands {
                    let hi0 = cap_pt(c.a, c.radius_a, -axis, band, sec);
                    let hi1 = cap_pt(c.a, c.radius_a, -axis, band, next);
                    if band + 1 == cap_bands {
                        tri(bot_pole, hi1, hi0);
                    } else {
                        let lo0 = cap_pt(c.a, c.radius_a, -axis, band + 1, sec);
                        let lo1 = cap_pt(c.a, c.radius_a, -axis, band + 1, next);
                        tri(lo0, lo1, hi1);
                        tri(lo0, hi1, hi0);
                    }
                }
            }
        }
        Shape3d::ConvexHull(h) => {
            let verts = h.vertices();
            for fi in 0..h.faces().len() {
                let mut it = h.face_vertex_indices(fi);
                let Some(i0) = it.next() else { continue };
                let Some(mut prev) = it.next() else { continue };
                let v0 = verts[i0 as usize];
                for cur in it {
                    tri(v0, verts[prev as usize], verts[cur as usize]);
                    prev = cur;
                }
            }
        }
        Shape3d::TriMesh(m) => {
            for face in m.indices() {
                let [a, b, c] = face.map(|i| m.vertices()[i as usize]);
                tri(a, b, c);
            }
        }
        Shape3d::Voxels(v) => v.visit_triangles(|_, [a, b, c]| tri(a, b, c)),
        Shape3d::HeightField(h) => {
            for z in 0..h.rows().saturating_sub(1) {
                for x in 0..h.cols().saturating_sub(1) {
                    for t in 0..2 {
                        if let Some([a, b, c]) = h.triangle(x, z, t) {
                            tri(a, b, c);
                        }
                    }
                }
            }
        }
    }
}

pub(super) fn wire(shape: &Shape3d, tf: Transform3, color: u32, sink: &mut dyn DebugDraw3d) {
    let mut line = |a, b| sink.line(tf.transform_point(a), tf.transform_point(b), color);
    match shape {
        Shape3d::Scaled(s) => wire(s.shape(), tf, color, sink),
        Shape3d::OffsetCenterOfMass(o) => wire(o.inner(), tf, color, sink),
        Shape3d::Empty(e) => {
            let c = e.center_of_mass;
            let r = 0.08;
            line(c - Vec3::X * r, c + Vec3::X * r);
            line(c - Vec3::Y * r, c + Vec3::Y * r);
            line(c - Vec3::Z * r, c + Vec3::Z * r);
        }
        Shape3d::TaperedCylinder(c) => {
            let bot = -Vec3::Y * c.half_height;
            let top = Vec3::Y * c.half_height;
            if c.bottom_radius > 0.0 {
                ring(
                    bot,
                    Vec3::X * c.bottom_radius,
                    Vec3::Z * c.bottom_radius,
                    &mut line,
                );
            }
            if c.top_radius > 0.0 {
                ring(
                    top,
                    Vec3::X * c.top_radius,
                    Vec3::Z * c.top_radius,
                    &mut line,
                );
            }
            for d in [Vec3::X, Vec3::Z, -Vec3::X, -Vec3::Z] {
                line(bot + d * c.bottom_radius, top + d * c.top_radius);
            }
        }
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
                let (center, radius) = if dr > 0.0 {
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
            for z in 0..h.rows().saturating_sub(1) {
                for x in 0..h.cols().saturating_sub(1) {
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
    }
}
