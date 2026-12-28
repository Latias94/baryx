//! Circle, capsule, and segment narrowphase manifold builders and segment distance helpers.

use baryx_foundation::math::{Transform2, Vec2, clamp_f32, max_f32, min_f32, sqrt_f32};

use crate::shape::{Capsule2d, Circle2d, Segment2d};

use super::{FeatureId, Manifold2d, local_to_world, make_point};

pub(super) fn collide_circles(
    a: Circle2d,
    tf_a: Transform2,
    b: Circle2d,
    tf_b: Transform2,
    speculative: f32,
) -> Manifold2d {
    let ca = local_to_world(tf_a, a.center);
    let cb = local_to_world(tf_b, b.center);
    let d = cb - ca;
    let dist_sq = d.length_squared();
    let sum_r = a.radius + b.radius;
    let max_dist = sum_r + speculative;
    if dist_sq > max_dist * max_dist {
        return Manifold2d::default();
    }
    let dist = sqrt_f32(dist_sq);
    let normal = if dist > 1.0e-7 {
        d * (1.0 / dist)
    } else {
        Vec2::Y
    };
    let sep = dist - sum_r;
    let pa = ca + normal * a.radius;
    let pb = cb - normal * b.radius;
    let mut m = Manifold2d {
        normal,
        point_count: 1,
        ..Manifold2d::default()
    };
    m.points[0] = make_point(tf_a, tf_b, pa, pb, sep, FeatureId::CONSTANT);
    m
}

/// Closest point on segment `[a, b]` to `p` and its parameter `t in [0, 1]`.
#[inline]
fn closest_point_on_segment(a: Vec2, b: Vec2, p: Vec2) -> (Vec2, f32) {
    let ab = b - a;
    let len_sq = ab.length_squared();
    if len_sq <= 1.0e-20 {
        return (a, 0.0);
    }
    let t = clamp_f32((p - a).dot(ab) / len_sq, 0.0, 1.0);
    (a + ab * t, t)
}

pub(super) fn closest_points_segments_2d_params(
    a0: Vec2,
    a1: Vec2,
    b0: Vec2,
    b1: Vec2,
) -> (Vec2, Vec2, f32, f32) {
    let h = crate::segment_distance_2d(a0, a1, b0, b1);
    (h.point_a, h.point_b, h.s, h.t)
}

/// Exact cancellation-free closest points `(pa, pb)` between two 2D segments `[a0, a1]` and `[b0, b1]`.
///
/// Tests exact 2D cross-product intersection first (eliminating `a*e - b*b` Gram cancellation on
/// long shallowly crossing segments), then evaluates the 4 endpoint-to-segment candidates.
pub(super) fn closest_points_segments_2d(a0: Vec2, a1: Vec2, b0: Vec2, b1: Vec2) -> (Vec2, Vec2) {
    let (pa, pb, _, _) = closest_points_segments_2d_params(a0, a1, b0, b1);
    (pa, pb)
}

#[inline(always)]
fn segment_feature_tag(t: f32) -> u8 {
    if t <= 1.0e-4 {
        0
    } else if t >= 1.0 - 1.0e-4 {
        2
    } else {
        1
    }
}

pub(super) fn collide_capsule_circle(
    cap: Capsule2d,
    tf_a: Transform2,
    circle: Circle2d,
    tf_b: Transform2,
    speculative: f32,
) -> Manifold2d {
    let wa = local_to_world(tf_a, cap.a);
    let wb = local_to_world(tf_a, cap.b);
    let wc = local_to_world(tf_b, circle.center);
    let (closest, t_param) = closest_point_on_segment(wa, wb, wc);
    let d = wc - closest;
    let sum_r = cap.radius + circle.radius;
    let max_d = sum_r + speculative;
    let dist_sq = d.length_squared();
    if dist_sq > max_d * max_d {
        return Manifold2d::default();
    }
    let dist = sqrt_f32(dist_sq);
    let normal = if dist > 1.0e-7 {
        d * (1.0 / dist)
    } else {
        let e = wb - wa;
        let perp = Vec2::new(-e.y, e.x).normalize_or_zero();
        if perp.length_squared() > 0.5 {
            perp
        } else {
            Vec2::Y
        }
    };
    let pa = closest + normal * cap.radius;
    let pb = wc - normal * circle.radius;
    let mut m = Manifold2d {
        normal,
        point_count: 1,
        ..Manifold2d::default()
    };
    m.points[0] = make_point(
        tf_a,
        tf_b,
        pa,
        pb,
        dist - sum_r,
        FeatureId::new(segment_feature_tag(t_param), 0, false),
    );
    m
}

pub(super) fn collide_capsules(
    a: Capsule2d,
    tf_a: Transform2,
    b: Capsule2d,
    tf_b: Transform2,
    speculative: f32,
) -> Manifold2d {
    let a0 = local_to_world(tf_a, a.a);
    let a1 = local_to_world(tf_a, a.b);
    let b0 = local_to_world(tf_b, b.a);
    let b1 = local_to_world(tf_b, b.b);
    let sum_r = a.radius + b.radius;
    let max_d = sum_r + speculative;

    let (mut pa_c, mut pb_c) = closest_points_segments_2d(a0, a1, b0, b1);
    let d = pb_c - pa_c;
    let dist_sq = d.length_squared();
    if dist_sq > max_d * max_d {
        return Manifold2d::default();
    }
    let dist = sqrt_f32(dist_sq);

    // Parallel overlapping capsules emit 2 symmetric points for stable flat resting.
    let d1 = a1 - a0;
    let d2 = b1 - b0;
    let len1_sq = d1.length_squared();
    let len2_sq = d2.length_squared();
    if len1_sq > 1.0e-10 && len2_sq > 1.0e-10 {
        let cross = f64::from(d1.x) * f64::from(d2.y) - f64::from(d1.y) * f64::from(d2.x);
        if (dist > 1.0e-7 || cross == 0.0)
            && (cross * cross) <= (1.0e-4 * f64::from(len1_sq) * f64::from(len2_sq))
        {
            let len1 = sqrt_f32(len1_sq);
            let u_a = d1 * (1.0 / len1);
            let u0 = (b0 - a0).dot(u_a);
            let u1 = (b1 - a0).dot(u_a);
            let lo = max_f32(0.0, min_f32(u0, u1));
            let hi = min_f32(len1, max_f32(u0, u1));
            if (hi - lo) > 1.0e-4 {
                let mut n_perp = Vec2::new(-u_a.y, u_a.x);
                let mid = (lo + hi) * 0.5;
                let mid_diff = b0 + d2 * ((mid - u0) / (u1 - u0)) - (a0 + u_a * mid);
                let side = mid_diff.dot(n_perp);
                if side < 0.0
                    || (side == 0.0 && (n_perp.y < 0.0 || (n_perp.y == 0.0 && n_perp.x < 0.0)))
                {
                    n_perp = -n_perp;
                }
                let mut m = Manifold2d {
                    normal: n_perp,
                    point_count: 0,
                    ..Manifold2d::default()
                };
                for (k, u_val) in [lo, hi].iter().copied().enumerate() {
                    let pa_c = a0 + u_a * u_val;
                    let (pb_c, _) = closest_point_on_segment(b0, b1, pa_c);
                    let sep = (pb_c - pa_c).dot(n_perp) - sum_r;
                    if sep <= speculative {
                        let pa = pa_c + n_perp * a.radius;
                        let pb = pb_c - n_perp * b.radius;
                        m.points[m.point_count as usize] = make_point(
                            tf_a,
                            tf_b,
                            pa,
                            pb,
                            sep,
                            FeatureId::new(10 + k as u8, 10 + k as u8, false),
                        );
                        m.point_count += 1;
                    }
                }
                if m.point_count > 0 {
                    return m;
                }
            }
        }
    }

    let (normal, gap) = if dist > 1.0e-7 {
        (d * (1.0 / dist), dist)
    } else {
        // Test both escape directions on both core normals. Canonicalize
        // ties so reversing either endpoint order preserves the result.
        let mut best = f32::NEG_INFINITY;
        let mut normal = Vec2::Y;
        for (edge, on_a) in [(d1, true), (d2, false)] {
            let mut axis = Vec2::new(-edge.y, edge.x).normalize_or_zero();
            if axis == Vec2::ZERO {
                continue;
            }
            if axis.y < 0.0 || (axis.y == 0.0 && axis.x < 0.0) {
                axis = -axis;
            }
            for n in [axis, -axis] {
                let gap = min_f32((b0 - a0).dot(n), (b1 - a0).dot(n)) - max_f32(0., d1.dot(n));
                if gap > best {
                    best = gap;
                    normal = n;
                    if on_a {
                        pb_c = if d2.dot(n) > 0.0 { b0 } else { b1 };
                        pa_c = closest_point_on_segment(a0, a1, pb_c).0;
                    } else {
                        pa_c = if d1.dot(n) > 0.0 { a1 } else { a0 };
                        pb_c = closest_point_on_segment(b0, b1, pa_c).0;
                    }
                }
            }
        }
        (normal, if best.is_finite() { best } else { 0.0 })
    };
    let (_, ta) = closest_point_on_segment(a0, a1, pa_c);
    let (_, tb) = closest_point_on_segment(b0, b1, pb_c);
    let pa = pa_c + normal * a.radius;
    let pb = pb_c - normal * b.radius;
    let mut m = Manifold2d {
        normal,
        point_count: 1,
        ..Manifold2d::default()
    };
    m.points[0] = make_point(
        tf_a,
        tf_b,
        pa,
        pb,
        gap - sum_r,
        FeatureId::new(segment_feature_tag(ta), segment_feature_tag(tb), false),
    );
    m
}

pub(super) fn collide_segment_circle(
    seg: Segment2d,
    tf_a: Transform2,
    circle: Circle2d,
    tf_b: Transform2,
    speculative: f32,
) -> Manifold2d {
    let cap = Capsule2d {
        a: seg.a,
        b: seg.b,
        radius: 0.0,
    };
    collide_capsule_circle(cap, tf_a, circle, tf_b, speculative)
}

pub(super) fn collide_segment_capsule(
    seg: Segment2d,
    tf_a: Transform2,
    cap: Capsule2d,
    tf_b: Transform2,
    speculative: f32,
) -> Manifold2d {
    let seg_cap = Capsule2d {
        a: seg.a,
        b: seg.b,
        radius: 0.0,
    };
    collide_capsules(seg_cap, tf_a, cap, tf_b, speculative)
}
