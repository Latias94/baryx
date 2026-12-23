//! Analytic 2D shape raycasts and point-containment queries (ADR-0005, ADR-0006).

use baryx_foundation::bvh::Ray2d;
use baryx_foundation::math::{Transform2, Vec2, abs_f32, clamp_f32, min_f32, sqrt_f32};

use crate::shape::{Capsule2d, Circle2d, ConvexPolygon2d, Segment2d, Shape2d};

/// Exact surface hit returned by [`raycast_shape_2d`].
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct ShapeRayHit2d {
    /// Ray hit parameter `t` in `[0.0, ray.max_t]`.
    pub t: f32,
    /// Outward unit surface normal in world space.
    pub normal: Vec2,
    /// Hit point in world space (`ray.origin + ray.dir * t`).
    pub point: Vec2,
}

/// Performs an exact analytic raycast against `shape` positioned at `tf`.
pub fn raycast_shape_2d(shape: &Shape2d, tf: Transform2, ray: Ray2d) -> Option<ShapeRayHit2d> {
    if let Shape2d::Scaled(s) = shape {
        return s.raycast(tf, ray);
    }
    if !ray.origin.is_finite() || !ray.dir.is_finite() || !ray.max_t.is_finite() || ray.max_t < 0.0
    {
        return None;
    }
    let dir_len_sq = ray.dir.length_squared();
    if dir_len_sq <= 1.0e-20 {
        if point_in_shape_2d(shape, tf, ray.origin) {
            return Some(ShapeRayHit2d {
                t: 0.0,
                normal: Vec2::Y,
                point: ray.origin,
            });
        }
        return None;
    }

    // Normalize ray direction once so all analytic kernels run with unit `|dir| == 1` regardless
    // of caller direction magnitude.
    let dir_len = sqrt_f32(dir_len_sq);
    let inv_dir_len = 1.0 / dir_len;
    let unit_world_dir = ray.dir * inv_dir_len;
    let scaled_max_t = min_f32(ray.max_t * dir_len, f32::MAX);

    let local_origin = tf.q.inv_rotate(ray.origin - tf.p);
    let local_dir = tf.q.inv_rotate(unit_world_dir);

    let local_hit = match *shape {
        Shape2d::Scaled(ref s) => return s.raycast(tf, ray),
        Shape2d::Circle(c) => raycast_circle(c, local_origin, local_dir, scaled_max_t),
        Shape2d::Box(b) => raycast_polygon(&b.to_polygon(), local_origin, local_dir, scaled_max_t),
        Shape2d::Polygon(p) => raycast_polygon(&p, local_origin, local_dir, scaled_max_t),
        Shape2d::Capsule(c) => raycast_capsule(c, local_origin, local_dir, scaled_max_t),
        Shape2d::Segment(s) => raycast_segment(s, local_origin, local_dir, scaled_max_t, false),
        Shape2d::ChainSegment(c) => raycast_segment(
            Segment2d { a: c.a, b: c.b },
            local_origin,
            local_dir,
            scaled_max_t,
            true,
        ),
    }?;

    let t = clamp_f32(local_hit.t * inv_dir_len, 0.0, ray.max_t);
    Some(ShapeRayHit2d {
        t,
        normal: tf.q.rotate(local_hit.normal).normalize_or_zero(),
        point: ray.origin + ray.dir * t,
    })
}

/// Returns `true` if world `point` lies inside or on the boundary of `shape` at `tf`.
pub fn point_in_shape_2d(shape: &Shape2d, tf: Transform2, point: Vec2) -> bool {
    if !point.is_finite() {
        return false;
    }
    let p = tf.q.inv_rotate(point - tf.p);
    match *shape {
        Shape2d::Circle(c) => (p - c.center).length_squared() <= c.radius * c.radius,
        Shape2d::Box(b) => abs_f32(p.x) <= b.half_extents.x && abs_f32(p.y) <= b.half_extents.y,
        Shape2d::Polygon(poly) => point_in_polygon_local(&poly, p),
        Shape2d::Capsule(c) => {
            let ab = c.b - c.a;
            let len_sq = ab.length_squared();
            let t = if len_sq > 1.0e-20 {
                clamp_f32((p - c.a).dot(ab) / len_sq, 0.0, 1.0)
            } else {
                0.0
            };
            let closest = c.a + ab * t;
            (p - closest).length_squared() <= c.radius * c.radius
        }
        Shape2d::Scaled(ref s) => point_in_shape_2d(s.shape(), tf, point),
        Shape2d::Segment(_) | Shape2d::ChainSegment(_) => false,
    }
}

fn point_in_polygon_local(poly: &ConvexPolygon2d, p: Vec2) -> bool {
    let verts = poly.vertices();
    let norms = poly.normals();
    if verts.is_empty() {
        return false;
    }
    let mut inside_core = true;
    for i in 0..verts.len() {
        if norms[i].dot(p - verts[i]) > 0.0 {
            inside_core = false;
            break;
        }
    }
    if inside_core {
        return true;
    }
    if poly.radius <= 0.0 {
        return false;
    }
    // Exact Minkowski rounded-polygon containment via minimum distance to core edges.
    let mut min_dist_sq = f32::INFINITY;
    for i in 0..verts.len() {
        let a = verts[i];
        let b = verts[(i + 1) % verts.len()];
        let ab = b - a;
        let len_sq = ab.length_squared();
        let t = if len_sq > 1.0e-20 {
            clamp_f32((p - a).dot(ab) / len_sq, 0.0, 1.0)
        } else {
            0.0
        };
        let closest = a + ab * t;
        min_dist_sq = min_f32(min_dist_sq, (p - closest).length_squared());
    }
    min_dist_sq <= poly.radius * poly.radius
}

struct LocalRayHit {
    t: f32,
    normal: Vec2,
}

/// Cancellation-free analytic circle raycast for unit-length `dir`.
fn raycast_circle(c: Circle2d, origin: Vec2, unit_dir: Vec2, max_t: f32) -> Option<LocalRayHit> {
    let s = origin - c.center;
    let r_sq = c.radius * c.radius;
    if s.dot(s) <= r_sq {
        return Some(LocalRayHit {
            t: 0.0,
            normal: if s.length_squared() > 1.0e-12 {
                s.normalize_or_zero()
            } else {
                Vec2::Y
            },
        });
    }
    let proj = -s.dot(unit_dir);
    if proj < 0.0 {
        return None;
    }
    // Perpendicular offset from circle center to closest point on ray line: eliminates `s.s - r^2`
    // catastrophic cancellation for distant small circles.
    let perp = s + unit_dir * proj;
    let disc = r_sq - perp.dot(perp);
    if disc < 0.0 {
        return None;
    }
    let t = proj - sqrt_f32(disc);
    if t < 0.0 || t > max_t {
        return None;
    }
    let hit = origin + unit_dir * t;
    Some(LocalRayHit {
        t,
        normal: (hit - c.center).normalize_or_zero(),
    })
}

fn raycast_polygon(
    poly: &ConvexPolygon2d,
    origin: Vec2,
    unit_dir: Vec2,
    max_t: f32,
) -> Option<LocalRayHit> {
    let verts = poly.vertices();
    let norms = poly.normals();
    if verts.is_empty() {
        return None;
    }

    if poly.radius > 0.0 {
        // Exact Minkowski rounded-polygon raycast: interior check + offset face segments + corner arcs.
        if point_in_polygon_local(poly, origin) {
            return Some(LocalRayHit {
                t: 0.0,
                normal: Vec2::Y,
            });
        }
        let mut best: Option<LocalRayHit> = None;
        let mut best_t = max_t;
        for i in 0..verts.len() {
            let v0 = verts[i];
            let v1 = verts[(i + 1) % verts.len()];
            let n = norms[i];
            let seg = Segment2d {
                a: v0 + n * poly.radius,
                b: v1 + n * poly.radius,
            };
            if let Some(h) = raycast_segment(seg, origin, unit_dir, best_t, false)
                && h.normal.dot(n) > 0.0
            {
                best_t = h.t;
                best = Some(LocalRayHit { t: h.t, normal: n });
            }
            if let Some(h) = raycast_circle(
                Circle2d {
                    center: v0,
                    radius: poly.radius,
                },
                origin,
                unit_dir,
                best_t,
            ) {
                best_t = h.t;
                best = Some(h);
            }
        }
        return best;
    }

    let mut lower = 0.0f32;
    let mut upper = max_t;
    let mut hit_index: Option<usize> = None;

    for i in 0..verts.len() {
        let num = norms[i].dot(verts[i] - origin);
        let den = norms[i].dot(unit_dir);
        if abs_f32(den) <= 1.0e-20 {
            if num < 0.0 {
                return None;
            }
        } else if den < 0.0 && num < lower * den {
            lower = num / den;
            hit_index = Some(i);
        } else if den > 0.0 && num < upper * den {
            upper = num / den;
        }
        if upper < lower {
            return None;
        }
    }
    let normal = match hit_index {
        Some(idx) => norms[idx],
        None => Vec2::Y,
    };
    Some(LocalRayHit { t: lower, normal })
}

fn raycast_segment(
    seg: Segment2d,
    origin: Vec2,
    unit_dir: Vec2,
    max_t: f32,
    one_sided: bool,
) -> Option<LocalRayHit> {
    let e = seg.b - seg.a;
    let e_len_sq = e.length_squared();
    if e_len_sq <= 1.0e-20 {
        return None;
    }
    let normal = Vec2::new(-e.y, e.x).normalize_or_zero();
    let denom = normal.dot(unit_dir);
    if one_sided && denom >= 0.0 {
        return None;
    }
    if abs_f32(denom) <= 1.0e-20 {
        return None;
    }
    let t = normal.dot(seg.a - origin) / denom;
    if t < 0.0 || t > max_t {
        return None;
    }
    let hit = origin + unit_dir * t;
    let u = (hit - seg.a).dot(e) / e_len_sq;
    if !(0.0..=1.0).contains(&u) {
        return None;
    }
    let out_n = if denom < 0.0 { normal } else { -normal };
    Some(LocalRayHit { t, normal: out_n })
}

fn raycast_capsule(c: Capsule2d, origin: Vec2, unit_dir: Vec2, max_t: f32) -> Option<LocalRayHit> {
    // Interior containment check consistent with circle and polygon raycasts.
    let axis = c.b - c.a;
    let axis_len_sq = axis.length_squared();
    let t_seg = if axis_len_sq > 1.0e-20 {
        clamp_f32((origin - c.a).dot(axis) / axis_len_sq, 0.0, 1.0)
    } else {
        0.0
    };
    let closest = c.a + axis * t_seg;
    let diff = origin - closest;
    if diff.length_squared() <= c.radius * c.radius {
        let n = if diff.length_squared() > 1.0e-12 {
            diff.normalize_or_zero()
        } else {
            Vec2::Y
        };
        return Some(LocalRayHit { t: 0.0, normal: n });
    }

    // Test both end caps and the cylindrical side strips, taking the earliest positive hit.
    let mut best: Option<LocalRayHit> = None;
    let mut best_t = max_t;

    for center in [c.a, c.b] {
        if let Some(h) = raycast_circle(
            Circle2d {
                center,
                radius: c.radius,
            },
            origin,
            unit_dir,
            best_t,
        ) {
            best_t = h.t;
            best = Some(h);
        }
    }

    let axis_len = sqrt_f32(axis_len_sq);
    if axis_len > 1.0e-7 {
        let u = axis * (1.0 / axis_len);
        let n = Vec2::new(-u.y, u.x);
        for sign in [1.0f32, -1.0f32] {
            let side_n = n * sign;
            let s_a = c.a + side_n * c.radius;
            let s_b = c.b + side_n * c.radius;
            if let Some(h) = raycast_segment(
                Segment2d { a: s_a, b: s_b },
                origin,
                unit_dir,
                best_t,
                false,
            ) {
                best_t = h.t;
                best = Some(LocalRayHit {
                    t: h.t,
                    normal: side_n,
                });
            }
        }
    }
    best
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::shape::{Box2d, Circle2d};
    use baryx_foundation::math::Rot2;

    #[test]
    fn analytic_raycasts_hit_circle_and_rotated_box() {
        let circle = Shape2d::Circle(Circle2d::try_new(1.0).unwrap());
        let ray = Ray2d {
            origin: Vec2::new(-5.0, 0.0),
            dir: Vec2::X,
            max_t: 10.0,
        };
        let hit = raycast_shape_2d(&circle, Transform2::default(), ray).unwrap();
        assert!(abs_f32(hit.t - 4.0) < 1.0e-5);
        assert!(abs_f32(hit.normal.x + 1.0) < 1.0e-5);

        let b = Shape2d::Box(Box2d::try_new(Vec2::new(1.0, 1.0)).unwrap());
        let tf = Transform2 {
            p: Vec2::ZERO,
            q: Rot2::from_radians(core::f32::consts::FRAC_PI_4),
        };
        let hit_b = raycast_shape_2d(&b, tf, ray).unwrap();
        assert!(abs_f32(hit_b.t - (5.0 - sqrt_f32(2.0))) < 1.0e-4);
        assert!(point_in_shape_2d(&b, tf, Vec2::new(0.0, 0.0)));
        assert!(!point_in_shape_2d(&b, tf, Vec2::new(2.0, 0.0)));
    }

    #[test]
    fn raycast_handles_distant_small_circle_capsule_interior_rounded_polygon_and_nan() {
        // Distant small circle: `(-128, 0)` -> `(0, 0)`, `r = 1/64` (cancellation test).
        let tiny = Shape2d::Circle(Circle2d::try_new(1.0 / 64.0).unwrap());
        let ray = Ray2d {
            origin: Vec2::new(-128.0, 0.0),
            dir: Vec2::X,
            max_t: 200.0,
        };
        let hit = raycast_shape_2d(&tiny, Transform2::default(), ray)
            .expect("distant small circle must not miss due to s.s - r^2 cancellation");
        assert!(abs_f32(hit.t - (128.0 - 1.0 / 64.0)) < 1.0e-3);

        // Capsule interior ray starts at t = 0.0.
        let cap = Shape2d::Capsule(Capsule2d::try_vertical(1.0, 0.5).unwrap());
        let inside_hit = raycast_shape_2d(
            &cap,
            Transform2::default(),
            Ray2d {
                origin: Vec2::new(0.1, 0.0),
                dir: Vec2::X,
                max_t: 5.0,
            },
        )
        .expect("interior capsule ray must hit at t = 0");
        assert_eq!(inside_hit.t, 0.0);

        // Rounded polygon corner: point at `(1.0 + 0.45, 1.0 + 0.45)` is outside radius 0.5 circle
        // centered at `(1, 1)` (`sqrt(0.45^2 + 0.45^2) = 0.636 > 0.5`), even though mitered halfspace
        // would falsely accept it!
        let rpoly = Shape2d::Polygon(
            ConvexPolygon2d::try_from_points(
                &[
                    Vec2::new(-1.0, -1.0),
                    Vec2::new(1.0, -1.0),
                    Vec2::new(1.0, 1.0),
                    Vec2::new(-1.0, 1.0),
                ],
                0.5,
            )
            .unwrap(),
        );
        assert!(!point_in_shape_2d(
            &rpoly,
            Transform2::default(),
            Vec2::new(1.45, 1.45)
        ));
        assert!(point_in_shape_2d(
            &rpoly,
            Transform2::default(),
            Vec2::new(1.3, 1.3)
        ));

        // NaN max_t must be rejected safely.
        assert!(
            raycast_shape_2d(
                &tiny,
                Transform2::default(),
                Ray2d {
                    origin: Vec2::ZERO,
                    dir: Vec2::X,
                    max_t: f32::NAN,
                },
            )
            .is_none()
        );
    }
}
