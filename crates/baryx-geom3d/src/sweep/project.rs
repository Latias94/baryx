use super::types::PointProjection3d;
use crate::{
    FeatureId3d, Shape3d,
    precision::{closest_segment, narrow, rotate, sqrt, unit, wide},
    unit_or, valid_tf,
};
use baryx_foundation::{
    math::{DVec3, Transform3, Vec3, abs_f64, clamp_f64, flush_subnormal_f32, min_f64},
    simd::SimdMode,
};

/// Fallible boundary projection. Empty shapes and invalid queries have no result.
pub fn try_project_point_3d(
    shape: &Shape3d,
    tf: Transform3,
    point: Vec3,
    mode: SimdMode,
) -> Option<PointProjection3d> {
    let hit = project_point_3d(shape, tf, point, mode);
    hit.distance.is_finite().then_some(hit)
}
/// Unsigned distance to the closest boundary, including from inside a solid.
pub fn distance_to_point_3d(
    shape: &Shape3d,
    tf: Transform3,
    point: Vec3,
    mode: SimdMode,
) -> Option<f32> {
    Some(try_project_point_3d(shape, tf, point, mode)?.distance)
}
/// Projects onto the nearest boundary. Triangle soups are two-sided with no interior.
pub fn project_point_3d(
    shape: &Shape3d,
    tf: Transform3,
    point: Vec3,
    mode: SimdMode,
) -> PointProjection3d {
    project_point_bounded_3d(shape, tf, point, f32::INFINITY, mode)
}
/// Projects onto the nearest boundary within `max_distance` using best-first QBVH/BVH pruning
/// on concave meshes, heightfields, and voxel grids (steady-state zero allocations).
/// Returns an invalid projection (`distance == f32::INFINITY`) if nothing lies within `max_distance`.
pub fn project_point_bounded_3d(
    shape: &Shape3d,
    tf: Transform3,
    point: Vec3,
    max_distance: f32,
    mode: SimdMode,
) -> PointProjection3d {
    if max_distance.is_nan() || max_distance < 0. {
        return PointProjection3d::invalid();
    }
    let limit = (max_distance as f64 * max_distance as f64).next_up();
    project_precise(shape, tf, point, limit, mode)
        .map_or_else(PointProjection3d::invalid, |(h, _)| h)
}

// Keep the squared distance through both levels of scene traversal.
pub(crate) fn project_precise(
    shape: &Shape3d,
    tf: Transform3,
    point: Vec3,
    max_d2: f64,
    mode: SimdMode,
) -> Option<(PointProjection3d, f64)> {
    if !valid_tf(tf) || !point.is_finite() || shape.validate().is_err() {
        return None;
    }
    let p = rotate(tf.q.conjugate(), wide(point) - wide(tf.p));
    let shape = shape.baked();
    let (q, n, inside, feature_id) = match shape {
        Shape3d::TriMesh(_) | Shape3d::HeightField(_) | Shape3d::Voxels(_) => {
            let (best_d2, best_q, best_n, subshape) = match shape {
                Shape3d::TriMesh(m) => m.project_point_bounded(p, max_d2, mode),
                Shape3d::HeightField(h) => h.project_point_bounded(p, max_d2, mode),
                Shape3d::Voxels(v) => v.project_point_bounded(p, max_d2, mode),
                _ => None,
            }?;
            let distance = crate::precision::sqrt(best_d2) as f32;
            let point = narrow(crate::precision::rotate(tf.q, best_q) + wide(tf.p));
            if !point.is_finite() || !distance.is_finite() || best_d2 > max_d2 {
                return None;
            }
            let triangle_index = match shape {
                Shape3d::TriMesh(m) => m.originals.binary_search(&subshape).ok().map(|i| i as u32),
                _ => Some(subshape),
            };
            let is_inside = matches!(shape,Shape3d::Voxels(v) if v.contains_cell_point(narrow(p)));
            let best_n = if is_inside && distance > 0. {
                -best_n
            } else {
                best_n
            };
            return Some((
                PointProjection3d {
                    point,
                    is_inside,
                    feature_id: FeatureId3d(subshape),
                    triangle_index,
                    subshape_id: subshape,
                    normal: unit_or(tf.q.rotate(best_n), Vec3::Y),
                    distance: flush_subnormal_f32(distance),
                    inside: is_inside,
                    subshape,
                },
                best_d2,
            ));
        }
        _ => project_convex_local(shape, p)?,
    };
    let d2 = (q - p).length_squared();
    let distance = sqrt(d2) as f32;
    let q = narrow(wide(tf.p) + rotate(tf.q, q));
    if !q.is_finite() || !distance.is_finite() || d2 > max_d2 {
        return None;
    }
    Some((
        PointProjection3d {
            point: q.flush_subnormal(),
            normal: unit_or(tf.q.rotate(n), Vec3::Y),
            distance: flush_subnormal_f32(distance),
            inside,
            is_inside: inside,
            feature_id,
            triangle_index: None,
            subshape_id: 0,
            subshape: 0,
        },
        d2,
    ))
}

/// Local boundary point, outward normal, containment and feature on a baked convex.
pub(crate) fn project_convex_local(
    shape: &Shape3d,
    p: DVec3,
) -> Option<(DVec3, Vec3, bool, FeatureId3d)> {
    let rounded = |q: DVec3, r: f32, fallback: Vec3| {
        let delta = p - q;
        let n = if delta.length_squared() > 0. {
            delta.normalize_or_zero()
        } else {
            wide(fallback)
        };
        (
            q + n * r as f64,
            narrow(n),
            delta.length_squared() <= r as f64 * r as f64,
        )
    };
    let mut feature_id = FeatureId3d(0);
    let (q, n, inside) = match shape {
        Shape3d::Empty(_) => return None,
        Shape3d::HalfSpace(h) => {
            let n = wide(h.normal);
            let gap = p.dot(n) - h.offset as f64;
            (p - n * (gap / n.length_squared()), h.normal, gap <= 0.)
        }
        Shape3d::TaperedCapsule(c) => c.project_wide(p),
        Shape3d::TaperedCylinder(c) => c.project_wide(p),
        Shape3d::Sphere(s) => rounded(wide(s.center), s.radius, Vec3::Y),
        Shape3d::Capsule(c) => rounded(
            closest_segment(wide(c.a), wide(c.b), p),
            c.radius,
            crate::perpendicular(c.b - c.a),
        ),
        Shape3d::Box(b) => {
            let h = wide(b.half_extents);
            let q = p.min(h).max(-h);
            let v = h - p.abs();
            let inside = q == p;
            let axis = if v.x <= v.y && v.x <= v.z {
                DVec3::X
            } else if v.y <= v.z {
                DVec3::Y
            } else {
                DVec3::Z
            };
            let n = if axis.dot(p) < 0. { -axis } else { axis };
            let mut mask = 0;
            for (idx, a) in [DVec3::X, DVec3::Y, DVec3::Z].into_iter().enumerate() {
                if (inside && axis == a) || (!inside && v.dot(a) <= 0.) {
                    mask |= 1 << (2 * idx + usize::from(a.dot(p) > 0.));
                }
            }
            feature_id = FeatureId3d(mask);
            if inside {
                (p + n * axis.dot(v), narrow(n), true)
            } else {
                (q, unit(p - q), false)
            }
        }
        Shape3d::Cylinder(c) => {
            let radial = DVec3::new(p.x, 0., p.z);
            let axis = if radial.length_squared() > 0. {
                radial.normalize_or_zero()
            } else {
                DVec3::X
            };
            let side = c.radius as f64 - radial.length();
            let cap = c.half_height as f64 - abs_f64(p.y);
            let inside = side >= 0. && cap >= 0.;
            let up = if p.y < 0. { -DVec3::Y } else { DVec3::Y };
            if inside {
                if cap <= side {
                    (p + up * cap, narrow(up), true)
                } else {
                    (p + axis * side, narrow(axis), true)
                }
            } else {
                let q = axis * min_f64(radial.length(), c.radius as f64)
                    + DVec3::Y * clamp_f64(p.y, -c.half_height as f64, c.half_height as f64);
                (q, unit(p - q), false)
            }
        }
        Shape3d::ConvexHull(h) => {
            let mut best = (f64::NEG_INFINITY, 0, Vec3::Y);
            for (i, plane) in h.planes().iter().enumerate() {
                let d = wide(plane.normal).dot(p) - plane.offset as f64;
                if d > best.0 {
                    best = (d, i, plane.normal)
                }
            }
            let (d, i, n) = best;
            feature_id = FeatureId3d(i as u32);
            if d <= 0. || crate::query::in_face(h, i, narrow(p)) {
                (
                    p + wide(n) * (h.radius() as f64 - d),
                    n,
                    d <= h.radius() as f64,
                )
            } else {
                let mut closest = p;
                let mut dist = f64::INFINITY;
                for (k, e) in h.half_edges().iter().enumerate() {
                    if k > e.twin as usize {
                        continue;
                    }
                    let end = h.half_edges()[e.twin as usize].origin;
                    let a = h.vertices()[e.origin as usize];
                    let b = h.vertices()[end as usize];
                    let (a, b) = (wide(a), wide(b));
                    let q = closest_segment(a, b, p);
                    let d = (q - p).length_squared();
                    if d < dist {
                        dist = d;
                        feature_id = FeatureId3d(if q == a {
                            0x20000 + e.origin as u32
                        } else if q == b {
                            0x20000 + end as u32
                        } else {
                            0x10000 + k as u32
                        });
                        closest = q
                    }
                }
                rounded(closest, h.radius(), n)
            }
        }
        _ => return None,
    };
    Some((q, n, inside, feature_id))
}
