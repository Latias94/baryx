//! Scale-invariant raycasts and local point predicates for built-in shapes.
use crate::{
    ConvexHull3d, RayCastOptions3d, Shape3d, local,
    manifold::segment_point,
    precision::{closest_segment, narrow, rotate, sqrt, unit, wide},
    unit_or, valid_tf,
};
use baryx_foundation::{
    bvh::Ray3d,
    math::{DVec3, Transform3, Vec3, abs_f32, max_f32, min_f64},
    simd::SimdMode,
};

/// Closest confirmed surface intersection, in world coordinates.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ShapeRayHit3d {
    /// Parameter in units of the original ray direction.
    pub t: f32,
    /// Outward unit normal. Mesh normals face the incoming ray.
    pub normal: Vec3,
    /// World intersection point.
    pub point: Vec3,
    /// Compacted mesh index or packed terrain triangle ID.
    pub triangle_index: Option<u32>,
    /// Stable original triangle ordinal or packed terrain triangle ID. Zero for solids.
    pub subshape_id: u32,
    /// True when the intersection hit the reverse side of a triangle or exited a convex solid.
    pub back_face: bool,
}
/// Tests containment including boundaries. Open triangle surfaces have no solid interior.
pub fn point_in_shape_3d(shape: &Shape3d, tf: Transform3, point: Vec3) -> bool {
    if !point.is_finite() || !valid_tf(tf) || shape.validate().is_err() {
        return false;
    }
    let shape = shape.baked();
    let precise = || rotate(tf.q.conjugate(), wide(point) - wide(tf.p));
    let p = local(tf, point);
    match shape {
        Shape3d::HalfSpace(h) => {
            let n = rotate(tf.q, wide(h.normal));
            (wide(point) - wide(tf.p)).dot(n) <= h.offset as f64
        }
        Shape3d::TaperedCapsule(c) => c.project_wide(precise()).2,
        Shape3d::TaperedCylinder(c) => c.contains_local(p),
        Shape3d::Sphere(s) => {
            (precise() - wide(s.center)).length_squared() <= s.radius as f64 * s.radius as f64
        }
        Shape3d::Box(b) => {
            let d = p.abs() - b.half_extents;
            d.x <= 0.0 && d.y <= 0.0 && d.z <= 0.0
        }
        Shape3d::Capsule(c) => {
            let p = precise();
            (p - closest_segment(wide(c.a), wide(c.b), p)).length_squared()
                <= c.radius as f64 * c.radius as f64
        }
        Shape3d::Cylinder(c) => {
            abs_f32(p.y) <= c.half_height && p.x * p.x + p.z * p.z <= c.radius * c.radius
        }
        Shape3d::ConvexHull(h) => {
            let mut worst = (0, 0.0);
            for (i, plane) in h.planes().iter().enumerate() {
                let d = plane.separation(p);
                if d > h.radius() {
                    return false;
                }
                if d > worst.1 {
                    worst = (i, d)
                }
            }
            worst.1 == 0.0
                || in_face(h, worst.0, p)
                || hull_edges(h).any(|(a, b)| {
                    (p - segment_point(a, b, p)).length_squared() <= h.radius() * h.radius()
                })
        }
        Shape3d::Scaled(_)
        | Shape3d::OffsetCenterOfMass(_)
        | Shape3d::Empty(_)
        | Shape3d::HeightField(_)
        | Shape3d::Voxels(_)
        | Shape3d::TriMesh(_) => false,
    }
}
pub(crate) fn hull_edges(h: &ConvexHull3d) -> impl Iterator<Item = (Vec3, Vec3)> + '_ {
    h.half_edges()
        .iter()
        .enumerate()
        .filter(|(i, e)| *i < (e.twin as usize))
        .map(|(_, e)| {
            (
                h.vertices()[e.origin as usize],
                h.vertices()[h.half_edges()[e.twin as usize].origin as usize],
            )
        })
}
pub(crate) fn in_face(h: &ConvexHull3d, i: usize, p: Vec3) -> bool {
    let f = h.faces()[i];
    let mut j = f.first_edge;
    for _ in 0..f.edge_count {
        let e = h.half_edges()[j as usize];
        let a = h.vertices()[e.origin as usize];
        j = e.next;
        let b = h.vertices()[h.half_edges()[j as usize].origin as usize];
        if (wide(b) - wide(a))
            .cross(wide(p) - wide(a))
            .dot(wide(h.planes()[i].normal))
            < 0.
        {
            return false;
        }
    }
    true
}
/// Casts against a solid or two-sided triangle mesh. A solid containing the origin hits at zero.
pub fn raycast_shape_3d(
    shape: &Shape3d,
    tf: Transform3,
    ray: Ray3d,
    simd_mode: SimdMode,
) -> Option<ShapeRayHit3d> {
    raycast_shape_3d_with_options(shape, tf, ray, RayCastOptions3d::default(), simd_mode)
}
/// Casts a ray honoring `options.back_face_mode` and `options.treat_convex_as_solid`.
pub fn raycast_shape_3d_with_options(
    shape: &Shape3d,
    tf: Transform3,
    ray: Ray3d,
    options: RayCastOptions3d,
    simd_mode: SimdMode,
) -> Option<ShapeRayHit3d> {
    raycast_shape_3d_precise(shape, tf, ray, options, simd_mode).map(|(hit, _)| hit)
}
pub(crate) fn raycast_shape_3d_precise(
    shape: &Shape3d,
    tf: Transform3,
    ray: Ray3d,
    options: RayCastOptions3d,
    simd_mode: SimdMode,
) -> Option<(ShapeRayHit3d, f64)> {
    if !ray.origin.is_finite()
        || !ray.dir.is_finite()
        || !ray.max_t.is_finite()
        || ray.max_t < 0.0
        || !valid_tf(tf)
        || shape.validate().is_err()
    {
        return None;
    }
    let shape = shape.baked();
    let abs = ray.dir.abs();
    let scale = max_f32(abs.x, max_f32(abs.y, abs.z));
    if scale == 0.0 {
        return (options.treat_convex_as_solid && point_in_shape_3d(shape, tf, ray.origin))
            .then_some((
                ShapeRayHit3d {
                    point: ray.origin,
                    t: 0.0,
                    normal: Vec3::Y,
                    triangle_index: None,
                    subshape_id: 0,
                    back_face: false,
                },
                0.,
            ));
    }
    let scaled = Vec3::new(ray.dir.x / scale, ray.dir.y / scale, ray.dir.z / scale);
    let len = scaled.length();
    let dir = scaled * (1.0 / len);
    // Preserve the original parameterization. Rounding a unit direction
    // before projection can move a distant ray by more than the shape radius.
    let inv_rotate = |v| crate::precision::rotate(tf.q.conjugate(), v);
    let o = inv_rotate(wide(ray.origin) - wide(tf.p));
    let d = inv_rotate(wide(ray.dir));
    let mut triangle_index = None;
    let mut back_face = false;
    let (t, n) = if point_in_shape_3d(shape, tf, ray.origin) {
        if options.treat_convex_as_solid {
            (0.0, -tf.q.inv_rotate(dir))
        } else {
            back_face = true;
            convex_exit_hit(shape, o, d, ray.max_t as f64)?
        }
    } else {
        match shape {
            Shape3d::Empty(_) => return None,
            Shape3d::HalfSpace(h) => slabs(o, d, [(h.normal, h.offset)])?,
            Shape3d::TaperedCapsule(c) => taper(o, d, *c)?,
            Shape3d::TaperedCylinder(c) => c.raycast_local(o, d)?,
            Shape3d::Sphere(s) => sphere(o - wide(s.center), d, s.radius)?,
            Shape3d::Box(b) => {
                let h = b.half_extents;
                slabs(
                    o,
                    d,
                    [
                        (Vec3::X, h.x),
                        (-Vec3::X, h.x),
                        (Vec3::Y, h.y),
                        (-Vec3::Y, h.y),
                        (Vec3::Z, h.z),
                        (-Vec3::Z, h.z),
                    ],
                )?
            }
            Shape3d::Capsule(c) => capsule(o, d, c.a, c.b, c.radius)?,
            Shape3d::Cylinder(c) => cylinder_hit(o, d, *c)?,
            Shape3d::ConvexHull(h) => hull_hit(o, d, h)?,
            Shape3d::Scaled(s) => {
                return raycast_shape_3d_precise(s.shape(), tf, ray, options, simd_mode);
            }
            Shape3d::OffsetCenterOfMass(ocm) => {
                return raycast_shape_3d_precise(ocm.inner(), tf, ray, options, simd_mode);
            }
            Shape3d::HeightField(h) => {
                return crate::heightfield::raycast_grid_3d(
                    crate::heightfield::Grid::Heights(h),
                    tf,
                    ray,
                    ray.max_t,
                    options.back_face_mode,
                    simd_mode,
                );
            }
            Shape3d::Voxels(v) => {
                return crate::heightfield::raycast_grid_3d(
                    crate::heightfield::Grid::Voxels(v),
                    tf,
                    ray,
                    ray.max_t,
                    options.back_face_mode,
                    simd_mode,
                );
            }
            Shape3d::TriMesh(m) => {
                let (t, n, i, back) = m.closest_local_with_mode(
                    o,
                    d,
                    ray.max_t as f64,
                    options.back_face_mode,
                    simd_mode,
                )?;
                triangle_index = Some(i);
                back_face = back;
                (t, n)
            }
        }
    };
    if !t.is_finite() || t < 0.0 || t > ray.max_t as f64 {
        return None;
    }
    Some((
        ShapeRayHit3d {
            t: t as f32 + 0.0,
            normal: unit_or(tf.q.rotate(n), -dir),
            point: narrow(wide(ray.origin) + (wide(ray.dir) * t)),
            subshape_id: match (shape, triangle_index) {
                (Shape3d::TriMesh(m), Some(i)) => m.original_subshape_id(i)?,
                _ => 0,
            },
            triangle_index,
            back_face,
        },
        t + 0.,
    ))
}
fn cylinder_hit(o: DVec3, d: DVec3, c: crate::Cylinder3d) -> Hit {
    let h = c.half_height as f64;
    let r = c.radius;
    let mut best = barrel(o, d, wide(Vec3::Y), -h, h, r);
    if d.y != 0.0 {
        let sign = if d.y < 0.0 { 1.0 } else { -1.0 };
        let t = (sign * h - o.y) / d.y;
        let p = o + (d * t);
        if t >= 0.0 && p.x * p.x + p.z * p.z <= r as f64 * r as f64 {
            keep(&mut best, Some((t, Vec3::Y * sign as f32)))
        }
    }
    best
}
fn hull_hit(o: DVec3, d: DVec3, h: &ConvexHull3d) -> Hit {
    if h.radius() == 0.0 {
        slabs(o, d, h.planes().iter().map(|p| (p.normal, p.offset)))
    } else {
        // Offset face interiors, cylindrical edges and spherical vertex patches.
        let mut best = None;
        for (i, p) in h.planes().iter().enumerate() {
            let normal = wide(p.normal);
            let denom = normal.dot(d);
            if denom < 0.0 {
                let t = (h.radius() as f64 + p.offset as f64 - normal.dot(o)) / denom;
                if t >= 0.0 && in_face(h, i, narrow(o + (d * t))) {
                    keep(&mut best, Some((t, p.normal)))
                }
            }
        }
        for (a, b) in hull_edges(h) {
            keep(&mut best, capsule(o, d, a, b, h.radius()))
        }
        best
    }
}
/// Exact exit intersection for a ray starting inside a convex solid (Jolt inverted-ray method).
fn convex_exit_hit(shape: &Shape3d, o: DVec3, d: DVec3, max_t: f64) -> Hit {
    if let Shape3d::HalfSpace(h) = shape {
        let speed = wide(h.normal).dot(d);
        if speed > 0.0 {
            let t = (h.offset as f64 - wide(h.normal).dot(o)) / speed;
            if t >= 0.0 && t <= max_t {
                return Some((t, h.normal));
            }
        }
        return None;
    }
    let bounds = shape.compute_aabb(Transform3::IDENTITY);
    if !bounds.min.is_finite() || !bounds.max.is_finite() {
        return None;
    }
    // Find a point strictly outside the convex shape's AABB along the ray. Only the exit is range-limited.
    let mut t_far = f64::INFINITY;
    for (ox, dx, lo, hi) in [
        (o.x, d.x, bounds.min.x as f64, bounds.max.x as f64),
        (o.y, d.y, bounds.min.y as f64, bounds.max.y as f64),
        (o.z, d.z, bounds.min.z as f64, bounds.max.z as f64),
    ] {
        if dx > 0.0 {
            t_far = min_f64(t_far, (hi - ox) / dx);
        } else if dx < 0.0 {
            t_far = min_f64(t_far, (lo - ox) / dx);
        }
    }
    let d_len = sqrt(d.length_squared());
    if !t_far.is_finite() || d_len <= 0.0 {
        return None;
    }
    let span = (bounds.max - bounds.min).length() as f64;
    let margin_t = (span + 1.0) / d_len;
    let start_t = baryx_foundation::math::max_f64(0.0, t_far) + margin_t;
    let end_local = o + (d * start_t);
    let inv_d = d * (-1.0);
    let (inv_t, normal) = match shape {
        Shape3d::TaperedCapsule(c) => taper(end_local, inv_d, *c)?,
        Shape3d::TaperedCylinder(c) => c.raycast_local(end_local, inv_d)?,
        Shape3d::Sphere(s) => sphere(end_local - wide(s.center), inv_d, s.radius)?,
        Shape3d::Box(b) => {
            let h = b.half_extents;
            slabs(
                end_local,
                inv_d,
                [
                    (Vec3::X, h.x),
                    (-Vec3::X, h.x),
                    (Vec3::Y, h.y),
                    (-Vec3::Y, h.y),
                    (Vec3::Z, h.z),
                    (-Vec3::Z, h.z),
                ],
            )?
        }
        Shape3d::Capsule(c) => capsule(end_local, inv_d, c.a, c.b, c.radius)?,
        Shape3d::Cylinder(c) => cylinder_hit(end_local, inv_d, *c)?,
        Shape3d::ConvexHull(h) => hull_hit(end_local, inv_d, h)?,
        _ => return None,
    };
    let exit_t = start_t - inv_t;
    (exit_t >= 0.0 && exit_t <= max_t).then_some((exit_t, normal))
}
type Hit = Option<(f64, Vec3)>;
fn keep(best: &mut Hit, candidate: Hit) {
    if let Some((t, _)) = candidate
        && t >= 0.0
        && best.is_none_or(|(b, _)| t < b)
    {
        *best = candidate
    }
}
fn slabs(o: DVec3, d: DVec3, planes: impl IntoIterator<Item = (Vec3, f32)>) -> Hit {
    let mut near = 0.0;
    let mut far = f64::MAX;
    let mut normal = -unit(d);
    for (n, offset) in planes {
        let speed = wide(n).dot(d);
        let gap = offset as f64 - wide(n).dot(o);
        if speed < 0.0 {
            let t = gap / speed;
            if t > near {
                near = t;
                normal = n
            }
        } else if speed > 0.0 {
            far = min_f64(far, gap / speed)
        } else if gap < 0.0 {
            return None;
        }
        if near > far {
            return None;
        }
    }
    Some((near, normal))
}
// Project first to avoid subtracting the two large squared lengths in the discriminant.
fn sphere(o: DVec3, d: DVec3, r: f32) -> Hit {
    let speed2 = d.length_squared();
    if speed2 == 0.0 {
        return None;
    }
    let t = -o.dot(d) / speed2;
    let perp = o + (d * t);
    let chord2 = r as f64 * r as f64 - perp.length_squared();
    if chord2 < 0.0 {
        return None;
    }
    let dt = sqrt(chord2 / speed2);
    (t >= dt).then(|| (t - dt, unit(perp - (d * dt))))
}
fn taper(o: DVec3, d: DVec3, c: crate::TaperedCapsule3d) -> Hit {
    if c.radius_a == c.radius_b {
        return capsule(o, d, c.a, c.b, c.radius_a);
    }
    let mut best = sphere(o - wide(c.a), d, c.radius_a);
    keep(&mut best, sphere(o - wide(c.b), d, c.radius_b));
    let axis = wide(c.b) - wide(c.a);
    let l = axis.length();
    let (ra, rb) = (c.radius_a as f64, c.radius_b as f64);
    if l <= (rb - ra).abs() {
        return best;
    }
    let u = axis / l;
    let k = (rb - ra) / l;
    let s2 = (1. - k) * (1. + k);
    let v = o - wide(c.a);
    let y = v.dot(u);
    let dy = d.dot(u);
    let x = v - u * y;
    let dx = d - u * dy;
    // Intersect s² |x|² = (ra+k*y)², clipping to the tangent rings.
    let r = ra + k * y;
    let dr = k * dy;
    let a = s2 * dx.length_squared() - dr * dr;
    let b = s2 * x.dot(dx) - r * dr;
    let z = s2 * x.length_squared() - r * r;
    let disc = b * b - a * z;
    if disc >= 0. {
        let q = if b < 0. {
            -b + sqrt(disc)
        } else {
            -b - sqrt(disc)
        };
        // A generator-parallel ray leaves a linear equation. A double
        // root at the origin is already covered by the containment test.
        let roots = [(a != 0.).then(|| q / a), (q != 0.).then(|| z / q)];
        for t in roots.into_iter().flatten() {
            let h = y + t * dy;
            if t.is_finite() && h >= -k * ra && h <= l - k * rb {
                let n = (x + dx * t) * s2 - u * (k * (ra + k * h));
                keep(&mut best, Some((t, unit(n))))
            }
        }
    }
    best
}
fn barrel(o: DVec3, d: DVec3, axis: DVec3, lo: f64, hi: f64, r: f32) -> Hit {
    // An unnormalized axis keeps the capsule end tests in squared-length units.
    let radial = |v: DVec3| v - (axis * (v.dot(axis) / axis.length_squared()));
    let (t, n) = sphere(radial(o), radial(d), r)?;
    let height = axis.dot(o + (d * t));
    (height >= lo && height <= hi).then_some((t, n))
}
fn capsule(o: DVec3, d: DVec3, a: Vec3, b: Vec3, r: f32) -> Hit {
    let [a, b] = [a, b].map(wide);
    let mut best = sphere(o - a, d, r);
    keep(&mut best, sphere(o - b, d, r));
    if a != b {
        let axis = b - a;
        keep(
            &mut best,
            barrel(o - a, d, axis, 0.0, axis.length_squared(), r),
        );
    }
    best
}
#[cfg(test)]
mod tests {
    use super::*;
    use crate::{Box3d, Capsule3d, Cylinder3d, Sphere3d, TriMesh3d};
    use alloc::{sync::Arc, vec};
    use baryx_foundation::math::Quat;
    fn cast(s: &Shape3d, o: Vec3, d: Vec3, max_t: f32) -> Option<ShapeRayHit3d> {
        raycast_shape_3d(
            s,
            Transform3::default(),
            Ray3d {
                origin: o,
                dir: d,
                max_t,
            },
            SimdMode::Auto,
        )
    }
    #[test]
    fn distant_tiny_sphere_scale_and_input_checks() {
        let s = Shape3d::Sphere(Sphere3d::try_new(1.0 / 64.0).unwrap());
        let o = -Vec3::X * 128.0;
        for scale in [0.0009765625, 1.0, 16.0, 65536.0] {
            let h = cast(&s, o, Vec3::X * scale, 129.0 / scale).unwrap();
            assert_eq!(h.t * scale, 128.0 - 1.0 / 64.0);
            assert_eq!(h.point, -Vec3::X * (1.0 / 64.0));
            assert_eq!(h.normal, -Vec3::X)
        }
        assert!(cast(&s, o + Vec3::Z * 0.016, Vec3::X, 130.0).is_none());
        assert!(cast(&s, o, Vec3::X, 127.0).is_none());
        for bad in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
            assert!(cast(&s, Vec3::splat(bad), Vec3::X, 1.0).is_none());
            assert!(cast(&s, o, Vec3::splat(bad), 1.0).is_none());
            assert!(cast(&s, o, Vec3::X, bad).is_none())
        }
        assert!(cast(&s, o, Vec3::X, -1.0).is_none());
        assert!(cast(&s, o, Vec3::ZERO, 100.0).is_none());
    }
    #[test]
    fn convex_interiors_sides_caps_and_rounded_corners() {
        let h = Vec3::new(0.5, 1.0, 0.5);
        let tf = Transform3::default();
        for s in [
            Shape3d::Box(Box3d::try_new(h).unwrap()),
            Shape3d::Cylinder(Cylinder3d::try_new(1.0, 0.5).unwrap()),
            Shape3d::Capsule(Capsule3d::try_vertical(0.5, 0.5).unwrap()),
            Shape3d::ConvexHull(Arc::new(ConvexHull3d::from_box(h).unwrap())),
        ] {
            assert!(point_in_shape_3d(&s, tf, Vec3::ZERO));
            assert!(!point_in_shape_3d(&s, tf, Vec3::Z));
            assert_eq!(cast(&s, Vec3::Y * 0.25, Vec3::X, 1.0).unwrap().t, 0.0);
            for (n, t) in [(Vec3::X, 1.5), (-Vec3::Y, 1.0), (Vec3::Z, 1.5)] {
                let hit = cast(&s, n * 2.0, -n, 2.0).unwrap();
                assert_eq!(hit.t, t);
                assert_eq!(hit.normal, n);
                assert_eq!(hit.triangle_index, None)
            }
        }
        let v = ConvexHull3d::from_box(h).unwrap();
        let rounded = Shape3d::ConvexHull(Arc::new(
            ConvexHull3d::try_from_points(v.vertices(), 0.25).unwrap(),
        ));
        assert!(!point_in_shape_3d(&rounded, tf, h + Vec3::splat(0.2)));
        let n = Vec3::splat(1.0).normalize_or_zero();
        let hit = cast(&rounded, h + n, -n, 2.0).unwrap();
        assert!(abs_f32(hit.t - 0.75) < 1.0e-5);
        assert!(hit.normal.dot(n) > 0.99999)
    }
    #[test]
    fn bvh_refines_aabbs_and_breaks_triangle_ties() {
        let v = vec![Vec3::ZERO, Vec3::Z, Vec3::X, Vec3::Z + Vec3::X];
        let mesh = Shape3d::TriMesh(Arc::new(
            TriMesh3d::try_new(v, vec![[0, 0, 1], [0, 1, 2], [2, 1, 3]]).unwrap(),
        ));
        for (x, idx) in [(0.25, 0), (0.5, 0), (0.75, 1)] {
            let o = Vec3::new(x, 2.0, x);
            let hit = cast(&mesh, o, -Vec3::Y * 2.0, 1.0).unwrap();
            assert_eq!(hit.t, 1.0);
            assert_eq!(hit.triangle_index, Some(idx));
            assert_eq!(hit.normal, Vec3::Y)
        }
        let tf = Transform3 {
            p: Vec3::X * 4.0,
            q: Quat::from_axis_angle(Vec3::X, 0.6),
        };
        let n = tf.q.rotate(Vec3::Y);
        let ray = Ray3d {
            origin: crate::world(tf, Vec3::new(0.2, 2.0, 0.2)),
            dir: -n,
            max_t: 3.0,
        };
        let hit = raycast_shape_3d(&mesh, tf, ray, SimdMode::Scalar4).unwrap();
        assert!(hit.normal.dot(n) > 0.99999);
        assert!(abs_f32(hit.t - 2.0) < 1.0e-5);
    }
}
