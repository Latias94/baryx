use super::{
    cylinder::{OCT, cap_id},
    types::{
        CYLINDER_TILT_ALIGN_TAN_SQ, FeatureId3d, Manifold3d, ManifoldPoint3d, reduce_cluster_points,
    },
};
use crate::{
    ConvexSupport3d, Shape3d, gjk::convex, hull::box_vertex, local, precision::wide, unit_or,
};
use baryx_foundation::{
    math::{Transform3, Vec3, abs_f32, sqrt_f32},
    simd::SimdMode,
};

// Use the finite shape as origin even when the plane was supplied first.
pub(super) fn plane_patch(
    a: &Shape3d,
    ta: Transform3,
    h: crate::HalfSpace3d,
    tb: Transform3,
    limit: f32,
    extra: f32,
    mode: SimdMode,
) -> Manifold3d {
    let Some(core) = convex(a, mode) else {
        return Manifold3d::default();
    };
    let origin = ta.p;
    let world_n = unit_or(tb.q.rotate(h.normal), Vec3::Y);
    let world_plane_gap = (wide(origin) - wide(tb.p)).dot(wide(world_n)) - h.offset as f64;
    let (ta, tb) = crate::relative_pair(ta, tb);
    let n = world_n;
    let d = ta.q.inv_rotate(-n);
    let deepest = core.support(d) + d * (core.radius() + extra);

    let mut cands = [ManifoldPoint3d::default(); 64];
    let mut cand_count = 0usize;
    let mut add = |i: usize, v: Vec3| {
        let x = ta.q.rotate(v);
        let gap = (world_plane_gap + wide(n).dot(wide(x))) as f32;
        if gap <= limit && gap.is_finite() && x.is_finite() {
            let b_pt = x - n * gap;
            if b_pt.is_finite() {
                let pt = ManifoldPoint3d {
                    subshape_a: 0,
                    subshape_b: 0,
                    local_anchor_a: local(ta, x),
                    local_anchor_b: local(tb, b_pt),
                    point: x + (b_pt - x) * 0.5,
                    separation: gap + 0.0,
                    normal_impulse: 0.0,
                    feature_id: FeatureId3d::new(11, (i >> 8) as u8, i as u8, false),
                };
                if cand_count == cands.len() {
                    cand_count = reduce_cluster_points(&mut cands, cand_count, -n);
                }
                cands[cand_count] = pt;
                cand_count += 1;
            }
        }
    };
    let inflate = d * extra;
    match a {
        Shape3d::Box(b) => {
            for i in 0..8 {
                add(i, box_vertex(b.half_extents, i) + inflate);
            }
        }
        Shape3d::ConvexHull(h) => {
            let r_shift = d * (h.radius() + extra);
            for (i, &v) in h.vertices().iter().enumerate() {
                add(i, v + r_shift);
            }
        }
        Shape3d::Capsule(c) => {
            let r_shift = d * (c.radius + extra);
            add(0, c.a + r_shift);
            add(1, c.b + r_shift);
        }
        Shape3d::TaperedCapsule(c) => {
            if let Some(Shape3d::Sphere(s)) = c.simple() {
                add(0, s.center + d * (s.radius + extra));
            } else {
                add(0, c.a + d * (c.radius_a + extra));
                add(1, c.b + d * (c.radius_b + extra));
            }
        }
        Shape3d::Cylinder(c) => {
            // Match Jolt CylinderShape::GetSupportingFace: 8-vertex cap up to 45 deg,
            // aligned to tilt only beyond 5 deg; 2-vertex barrel line beyond 45 deg.
            let xz_sq = d.x * d.x + d.z * d.z;
            let y_sq = d.y * d.y;
            if y_sq >= xz_sq {
                let end = Vec3::Y
                    * if d.y >= 0.0 {
                        c.half_height
                    } else {
                        -c.half_height
                    };
                let aligned = xz_sq > CYLINDER_TILT_ALIGN_TAN_SQ * y_sq;
                let u = if aligned {
                    Vec3::new(d.x, 0.0, d.z) * (1.0 / sqrt_f32(xz_sq))
                } else {
                    Vec3::X
                };
                let v = Vec3::new(-u.z, 0.0, u.x);
                for (i, &(cx, sy)) in OCT.iter().enumerate() {
                    add(
                        cap_id(d, aligned, i),
                        end + (u * cx + v * sy) * c.radius + inflate,
                    );
                }
                // The octagon can miss the entire shallow circular contact.
                if xz_sq > 0.0 {
                    add(cap_id(d, aligned, OCT.len()), deepest);
                }
            } else {
                let v = Vec3::new(d.x, 0.0, d.z) * (c.radius / sqrt_f32(xz_sq));
                let cap = Vec3::Y * c.half_height;
                add(0, v - cap + inflate);
                add(1, v + cap + inflate);
            }
        }
        Shape3d::TaperedCylinder(c) => {
            let core = c.core_frustum();
            let r_shift = d * (c.convex_radius + extra);
            let xz_sq = d.x * d.x + d.z * d.z;
            let y_sq = d.y * d.y;
            let normal_xz = if xz_sq > 0.0 {
                Vec3::new(d.x, 0.0, d.z) * (1.0 / sqrt_f32(xz_sq))
            } else {
                Vec3::X
            };
            let side_n = c.side_normal_from_xz(normal_xz);
            let y_top = core.y_top as f32;
            let y_bot = core.y_bot as f32;
            let r_top = core.r_top as f32;
            let r_bot = core.r_bot as f32;
            if abs_f32(side_n.dot(d)) > abs_f32(d.y) {
                add(0, normal_xz * r_bot + Vec3::Y * y_bot + r_shift);
                add(1, normal_xz * r_top + Vec3::Y * y_top + r_shift);
                add(2, deepest);
            } else {
                let (cap_y, cap_r) = if d.y >= 0.0 {
                    (y_top, r_top)
                } else {
                    (y_bot, r_bot)
                };
                if cap_r <= 1.0e-3 {
                    add(0, deepest);
                } else {
                    let aligned = xz_sq > CYLINDER_TILT_ALIGN_TAN_SQ * y_sq;
                    let u = if aligned { normal_xz } else { Vec3::X };
                    let v = Vec3::new(-u.z, 0.0, u.x);
                    let end = Vec3::Y * cap_y;
                    for (i, &(cx, sy)) in OCT.iter().enumerate() {
                        add(
                            cap_id(d, aligned, i),
                            end + (u * cx + v * sy) * cap_r + r_shift,
                        );
                    }
                    // Always include the exact deepest support witness so small tilts below the
                    // octagon alignment threshold never miss real circular-rim penetration.
                    add(cap_id(d, aligned, OCT.len()), deepest);
                }
            }
        }
        _ => add(0, deepest),
    }
    if cand_count == 0 {
        return Manifold3d::default();
    }
    let kept = reduce_cluster_points(&mut cands, cand_count, -n);
    let mut m = Manifold3d::with_normal(-n);
    m.point_count = kept as u8;
    m.points[..kept].copy_from_slice(&cands[..kept]);
    m.translated(origin)
}
