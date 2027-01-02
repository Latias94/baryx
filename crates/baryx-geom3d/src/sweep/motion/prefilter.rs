use super::*;
use crate::gjk::ConvexSupport3d;

// Keep the relative origin out of both edge differences and vertex dots.
// A small translation can be less than one ulp of a mesh vertex.
pub(in crate::sweep) struct BoxTriangle {
    pub(in crate::sweep) vertices: [DVec3; 3],
    offset: DVec3,
    pub(super) error: f64,
}

impl BoxTriangle {
    pub(super) fn new(vertices: [DVec3; 3], offset: DVec3, travel: Vec3) -> Self {
        // Bound absolute roundoff in the rotation, projection and relative
        // translation even when the final dot cancels to zero. All axes in
        // the SAT are proposals, so scale this bound by their actual length.
        let magnitude = |v: DVec3| v.x.abs() + v.y.abs() + v.z.abs();
        let extent = vertices.map(magnitude).into_iter().fold(0., max_f64);
        let error = 64. * f64::EPSILON * (extent + magnitude(offset) + magnitude(wide(travel)));
        Self {
            vertices,
            offset,
            error,
        }
    }

    #[inline]
    pub(in crate::sweep) fn project(&self, n: DVec3) -> (f64, f64) {
        let [x, y, z] = self.vertices.map(|v| v.dot(n));
        let shift = self.offset.dot(n);
        (
            min_f64(x, min_f64(y, z)) + shift,
            max_f64(x, max_f64(y, z)) + shift,
        )
    }
}

// A swept interval belongs to an axis, not to a triangle. Keep endpoint poses
// and plane spans local to this substep across all convex query shapes.
#[derive(Default)]
pub(in crate::sweep) struct ArcFaceCache {
    end_pose: Option<(Quat, Vec3)>,
    start_axes: Option<[DVec3; 3]>,
    end_axes: Option<[DVec3; 3]>,
    spans: [Option<(Vec3, DVec3, f64, f64)>; 3],
    next: usize,
    pub(in crate::sweep) swept_bounds: Option<Aabb3>,
}

impl ArcFaceCache {
    #[inline]
    pub(in crate::sweep) fn with_bounds(bounds: Aabb3) -> Self {
        Self {
            swept_bounds: Some(bounds),
            ..Self::default()
        }
    }

    #[inline]
    pub(super) fn ensure_end_pose(&mut self, motion: &Motion<'_>) -> (Quat, Vec3) {
        *self.end_pose.get_or_insert_with(|| {
            let angle = motion.angular.length();
            motion.rotation_at(angle, f64::from(motion.end))
        })
    }

    #[inline]
    pub(super) fn ensure_box_endpoints(
        &mut self,
        motion: &Motion<'_>,
    ) -> ([DVec3; 3], (Quat, Vec3), [DVec3; 3]) {
        let start_axes = *self.start_axes.get_or_insert_with(|| {
            [DVec3::X, DVec3::Y, DVec3::Z].map(|v| rotate(motion.start.q, v))
        });
        let end_pose = self.ensure_end_pose(motion);
        let end_axes = *self
            .end_axes
            .get_or_insert_with(|| [DVec3::X, DVec3::Y, DVec3::Z].map(|v| rotate(end_pose.0, v)));
        (start_axes, end_pose, end_axes)
    }

    fn box_separated(
        &mut self,
        motion: &Motion<'_>,
        half: Vec3,
        normal: Vec3,
        tri: &BoxTriangle,
    ) -> bool {
        let (_, axis, lo, hi) =
            if let Some(&span) = self.spans.iter().flatten().find(|s| s.0 == normal) {
                span
            } else {
                let (start_axes, end_pose, end_axes) = self.ensure_box_endpoints(motion);
                let angle = motion.angular.length();
                let end = f64::from(motion.end);
                let phi = f64::from(angle) * end;
                let axis = rotate(motion.target.q, wide(normal));
                let first = motion.box_span_with_axes(half, axis, 0., motion.arm, &start_axes);
                let last = motion.box_span_with_axes(half, axis, end, end_pose.1, &end_axes);
                let radius = f64::from(motion.radius);
                let pad = (phi * phi * 0.125 * radius
                    + motion.initial_rotation_defect()
                    + 32. * f64::from(f32::EPSILON) * (1. + radius)
                    + f64::from(4. * EPS))
                    * axis.length();
                let span = (
                    normal,
                    axis,
                    min_f64(first.0, last.0) - pad,
                    max_f64(first.1, last.1) + pad,
                );
                self.spans[self.next] = Some(span);
                self.next = (self.next + 1) % self.spans.len();
                span
            };
        let (min, max) = tri.project(axis);
        let pad = tri.error * axis.length();
        max + pad < lo || min - pad > hi
    }
}

// Exact support interval of a convex query shape along `axis` (which may be
// slightly non-unit; spherical margins scale by `axis_len >= |axis|`).
#[inline]
fn convex_span(
    shape: &Shape3d,
    extra: f32,
    q: Quat,
    shift: DVec3,
    axis: DVec3,
    axis_len: f64,
) -> Option<(f64, f64)> {
    let local = rotate(q.conjugate(), axis);
    let center = shift.dot(axis);
    let extra_r = f64::from(extra) * axis_len;
    let (lo, hi) = match shape {
        Shape3d::Sphere(s) => {
            let c = wide(s.center).dot(local);
            let r = f64::from(s.radius) * axis_len;
            (c - r, c + r)
        }
        Shape3d::Capsule(c) => {
            let da = wide(c.a).dot(local);
            let db = wide(c.b).dot(local);
            let r = f64::from(c.radius) * axis_len;
            (min_f64(da, db) - r, max_f64(da, db) + r)
        }
        Shape3d::TaperedCapsule(c) => {
            let da = wide(c.a).dot(local);
            let db = wide(c.b).dot(local);
            let ra = f64::from(c.radius_a) * axis_len;
            let rb = f64::from(c.radius_b) * axis_len;
            (min_f64(da - ra, db - rb), max_f64(da + ra, db + rb))
        }
        Shape3d::ConvexHull(h) => {
            let mut lo = f64::INFINITY;
            let mut hi = f64::NEG_INFINITY;
            for &v in h.vertices() {
                let d = wide(v).dot(local);
                lo = min_f64(lo, d);
                hi = max_f64(hi, d);
            }
            let r = f64::from(h.radius()) * axis_len;
            (lo - r, hi + r)
        }
        Shape3d::Cylinder(c) => {
            let axial = local.y.abs() * f64::from(c.half_height);
            let radial =
                crate::precision::sqrt(local.x * local.x + local.z * local.z) * f64::from(c.radius);
            let r = axial + radial;
            (-r, r)
        }
        Shape3d::TaperedCylinder(c) => {
            let lo = wide(c.support(narrow(-local))).dot(local);
            let hi = wide(c.support(narrow(local))).dot(local);
            let r = f64::from(c.convex_radius) * axis_len;
            (lo - r, hi + r)
        }
        _ => return None,
    };
    Some((center + lo - extra_r, center + hi + extra_r))
}

impl Motion<'_> {
    // Project the entire box on a fixed world axis using precomputed box axes,
    // avoiding repeated quaternion rotations per triangle/axis.
    #[inline]
    pub(super) fn box_span_with_axes(
        &self,
        half: Vec3,
        n: DVec3,
        t: f64,
        arm: Vec3,
        axes: &[DVec3; 3],
    ) -> (f64, f64) {
        let mut r = axes[0].dot(n).abs() * f64::from(half.x)
            + axes[1].dot(n).abs() * f64::from(half.y)
            + axes[2].dot(n).abs() * f64::from(half.z);
        if self.options.extra_convex_radius > 0. {
            r += f64::from(self.options.extra_convex_radius) * n.length();
        }
        let center = (wide(self.d) * t + (wide(arm) - wide(self.arm))).dot(n);
        (center - r, center + r)
    }

    // Separating-axis lower bound for a box and a finite triangle. Work in
    // the current box frame so the nine cross axes each have one zero
    // component. The direction is only a proposal. Advancement uses a fresh
    // world support-plane query and keeps GJK for numerical ties.
    pub(super) fn box_separator(
        half: Vec3,
        q: Quat,
        tri: [DVec3; 3],
        offset: DVec3,
    ) -> Option<Vec3> {
        let p = tri.map(|v| rotate(q.conjugate(), v));
        let local = BoxTriangle::new(p, rotate(q.conjugate(), offset), Vec3::ZERO);
        let h = wide(half);
        let edges = [p[1] - p[0], p[2] - p[1], p[0] - p[2]];
        let mut best = f64::from(4. * EPS) * f64::from(4. * EPS);
        let mut axis = DVec3::ZERO;
        let mut test = |n: DVec3| {
            let (lo, hi) = local.project(n);
            let gap = max_f64(lo, -hi) - (h.x * n.x.abs() + h.y * n.y.abs() + h.z * n.z.abs());
            if gap > 0. && gap * gap > best * n.length_squared() {
                best = gap * gap / n.length_squared();
                axis = if lo > 0. { -n } else { n };
            }
        };
        test(edges[0].cross(edges[1]));
        for a in [DVec3::X, DVec3::Y, DVec3::Z] {
            test(a);
            for e in edges {
                test(a.cross(e));
            }
        }
        (axis != DVec3::ZERO).then(|| narrow(rotate(q, axis.normalize_or_zero())))
    }

    // Walk the dyadic intervals from left to right without recursion or a pose
    // stack. None means every interval had a separating plane. Otherwise the
    // returned time is a safe lower bound, never an assumed contact.
    #[cfg(test)]
    pub(super) fn box_arc_prefix(
        &self,
        half: Vec3,
        tri: &[DVec3; 3],
        normal: Vec3,
    ) -> Option<(f64, bool)> {
        let tri = BoxTriangle::new(*tri, DVec3::ZERO, self.d);
        self.box_arc_prefix_cached(half, &tri, normal, &mut ArcFaceCache::default())
    }

    fn box_arc_prefix_cached(
        &self,
        half: Vec3,
        tri: &BoxTriangle,
        normal: Vec3,
        planes: &mut ArcFaceCache,
    ) -> Option<(f64, bool)> {
        let angle = self.angular.length();
        let end = f64::from(self.end);
        if angle == 0. || end == 0. {
            return Some((0., false));
        }
        let (start_axes, full_end_pose, full_end_axes) = planes.ensure_box_endpoints(self);
        let omega = wide(self.angular);
        let spin_axis = omega * (1. / omega.length());
        let radius = f64::from(self.radius);
        let defect = self.initial_rotation_defect();
        let error = 16. * f64::from(f32::EPSILON) * (radius + 1.) + defect + tri.error;
        let plane = rotate(self.target.q, wide(normal));
        let [a, b, c] = tri.vertices;
        let edges = [b - a, c - b, a - c];
        const STEPS: u32 = 64;
        let mut index = 0;
        let mut width = STEPS;
        let mut left = 0.;
        let mut first = (self.start.q, self.arm);
        let mut first_axes = start_axes;
        loop {
            let right = end * (f64::from(index + width) / f64::from(STEPS));
            let (last, last_axes) = if index == 0 && width == STEPS {
                (full_end_pose, full_end_axes)
            } else {
                let pose = self.rotation_at(angle, right);
                let axes = [DVec3::X, DVec3::Y, DVec3::Z].map(|v| rotate(pose.0, v));
                (pose, axes)
            };
            let phi = f64::from(angle) * (right - left);
            let curvature = phi * phi * 0.125 * radius;
            let mut prefix = left;
            // If all thirteen axes overlap strictly at the original pose,
            // the common contact patch can classify the start directly. Keep
            // GJK for uncertain boundaries, non-unit poses and inflated boxes.
            let mut interior = left == 0.
                && self.options.extra_convex_radius == 0.
                && defect <= f64::from(f32::EPSILON) * 8. * radius;
            let mut clear = |n: DVec3| {
                let (lo, hi) = tri.project(n);
                let (a, b) = self.box_span_with_axes(half, n, left, first.1, &first_axes);
                let gap = max_f64(a - hi, lo - b);
                if interior && n != DVec3::ZERO && gap >= -error * n.length() {
                    interior = false;
                }
                if gap <= 0. {
                    return false;
                }
                // Unnormalized edge axes scale both the error and the sagitta.
                let pad = error * n.length();
                let start = gap - pad;
                if start <= 0. {
                    return false;
                }
                let (c, d) = self.box_span_with_axes(half, n, right, last.1, &last_axes);
                let finish = (if a > hi { c - hi } else { lo - d }) - pad;
                // Every material point lies within 4*sag*s*(1-s) of its
                // chord. This remains valid when the support corner changes.
                let sag = curvature * spin_axis.cross(n).length();
                // A steeply receding chord can certify the whole interval even
                // when one endpoint is much closer than the peak chord error.
                if min_f64(start, finish) > sag
                    || (finish > 0. && max_f64(start, finish) >= 4. * sag)
                {
                    return true;
                }
                let drop = start - finish + 4. * sag;
                if drop >= start {
                    prefix = max_f64(prefix, (left + (right - left) * (start / drop)).next_down());
                }
                false
            };
            // Try face normals before the nine edge pairs. Hold each axis
            // fixed for both endpoints, then recompute after a certified arc.
            let separated = clear(plane)
                || first_axes.into_iter().any(&mut clear)
                || edges
                    .iter()
                    .any(|&edge| first_axes.into_iter().any(|axis| clear(axis.cross(edge))));
            if separated {
                index += width;
                if index == STEPS {
                    return None;
                }
                first = last;
                first_axes = last_axes;
                left = right;
                width = 1 << index.trailing_zeros();
            } else if width > 1 && prefix > left && curvature > f64::from(EPS) {
                width /= 2;
            } else {
                // The stored normal is rounded. Verify the true triangle
                // plane as well before eliding the distance query.
                if interior {
                    let n = edges[0].cross(edges[1]);
                    let (lo, hi) = self.box_span_with_axes(half, n, 0., first.1, &first_axes);
                    let (min, max) = tri.project(n);
                    let pad = error * n.length();
                    interior = lo + pad < min && max < hi - pad;
                }
                return Some((prefix, interior));
            }
        }
    }

    // Universal triangle-prism (face plane + 3 outward edge planes) pre-filter
    // and parabolic lower-bound entry time for any non-box convex query
    // (Capsule, ConvexHull, Cylinder, TaperedCapsule, TaperedCylinder, Sphere).
    // Rejects separated face and side-neighbor triangles without GJK and seeds
    // `advance` at the tightest plane/edge lower bound `t_start`.
    fn convex_face_start(
        &self,
        f: SurfaceTriangle,
        cache: &mut ArcFaceCache,
    ) -> Option<Option<(f64, bool)>> {
        let offset = self.target_position - wide(self.start.p);
        let vertices = f.vertices.map(|v| rotate(self.target.q, wide(v)));
        let tri = BoxTriangle::new(vertices, offset, self.d);
        let end = f64::from(self.end);
        let (end_q, end_arm) = cache.ensure_end_pose(self);
        let end_shift = wide(self.d) * end + (wide(end_arm) - wide(self.arm));
        let angle = self.angular.length();
        let radius = f64::from(self.radius);
        let rotating = angle > 0. && end > 0.;
        let (spin_axis, sag_coeff, defect_base) = if rotating {
            let omega = wide(self.angular);
            let phi = f64::from(angle) * end;
            (
                omega * (1. / omega.length()),
                phi * phi * 0.125 * radius,
                self.initial_rotation_defect(),
            )
        } else {
            (DVec3::ZERO, 0., 0.)
        };
        let eps_base = 32. * f64::from(f32::EPSILON) * (1. + radius) + f64::from(4. * EPS);

        // Test one separating half-space direction `axis`. When `two_sided` is
        // true (the triangle plane), both +axis and -axis can separate; for the
        // 3 outward edge planes only the outward side (`s_lo > tri_hi`) separates.
        let mut t_start = 0.0_f64;
        let mut test_axis = |axis: DVec3, two_sided: bool| -> Option<bool> {
            let axis_len = ((1. + axis.length_squared()) * 0.5).next_up();
            if !axis_len.is_finite() || axis_len == 0. {
                return Some(false);
            }
            let (tri_lo, tri_hi) = tri.project(axis);
            let sag = if rotating {
                sag_coeff * spin_axis.cross(axis).length()
            } else {
                0.
            };
            let pad = (tri.error + defect_base + eps_base) * axis_len;
            if !pad.is_finite() || !sag.is_finite() {
                return Some(false);
            }
            // Fast O(1) bounding-sphere reject before rotating/scanning hull vertices.
            let c1 = end_shift.dot(axis);
            let r_bound = radius * axis_len + sag + pad;
            if min_f64(0., c1) - r_bound > tri_hi
                || (two_sided && max_f64(0., c1) + r_bound < tri_lo)
            {
                return None;
            }
            let Some((s0_lo, s0_hi)) = convex_span(
                self.shape,
                self.options.extra_convex_radius,
                self.start.q,
                DVec3::ZERO,
                axis,
                axis_len,
            ) else {
                return Some(false);
            };
            let Some((s1_lo, s1_hi)) = convex_span(
                self.shape,
                self.options.extra_convex_radius,
                end_q,
                end_shift,
                axis,
                axis_len,
            ) else {
                return Some(false);
            };
            if min_f64(s0_lo, s1_lo) - sag - pad > tri_hi
                || (two_sided && max_f64(s0_hi, s1_hi) + sag + pad < tri_lo)
            {
                return None;
            }
            let plane_time = |g0: f64, g1: f64| -> Option<f64> {
                let drop = (g0 - g1) + 4. * sag;
                if drop < g0 {
                    return None;
                }
                Some(max_f64(0., (end * (g0 / drop)).next_down()))
            };
            if s0_lo - tri_hi > pad {
                let t = plane_time(s0_lo - tri_hi - pad, s1_lo - tri_hi - pad)?;
                t_start = max_f64(t_start, t);
            } else if two_sided && tri_lo - s0_hi > pad {
                let t = plane_time(tri_lo - s0_hi - pad, tri_lo - s1_hi - pad)?;
                t_start = max_f64(t_start, t);
            }
            Some(true)
        };

        // 1. Triangle face plane (two-sided).
        let face_axis = rotate(self.target.q, wide(f.normal));
        if !test_axis(face_axis, true)? {
            return Some(None);
        }
        // 2. Three outward edge planes in the triangle plane — rejects side-neighbor
        // triangles on terrain meshes without entering GJK.
        let [v0, v1, v2] = vertices;
        let tri_n = (v1 - v0).cross(v2 - v0);
        for edge in [v1 - v0, v2 - v1, v0 - v2] {
            let raw = edge.cross(tri_n);
            let len2 = raw.length_squared();
            if len2 > 0. && len2.is_finite() {
                let inv = 1. / crate::precision::sqrt(len2);
                if inv.is_finite() {
                    test_axis(raw * inv, false)?;
                }
            }
        }
        Some(Some((t_start, false)))
    }

    pub(in crate::sweep) fn face_start(
        &self,
        f: SurfaceTriangle,
        back_face_mode: BackFaceMode,
        planes: &mut ArcFaceCache,
        ignore_initial_penetration: bool,
    ) -> Option<Option<(f64, bool)>> {
        if !f.normal.is_finite() || f.normal == Vec3::ZERO {
            return None;
        }
        // Use the same geometric validity criterion for both windings.
        // Back-face culling is a directional test, independent of area.
        let area2 = crate::trimesh::area_vector(f.vertices).length_squared();
        if !area2.is_finite() || area2 == 0. {
            return None;
        }
        if self.target_angular != Vec3::ZERO {
            return Some(None);
        }
        // Fast f32 triangle-AABB vs swept-AABB reject before f64 vertex rotation
        // and 4-plane prism projection (eliminates non-overlapping QBVH leaf siblings).
        let [va, vb, vc] = f.vertices;
        let tri_min = va.min(vb).min(vc);
        let tri_max = va.max(vb).max(vc);
        let swept = *planes.swept_bounds.get_or_insert_with(|| self.bounds());
        if tri_max.x < swept.min.x
            || tri_min.x > swept.max.x
            || tri_max.y < swept.min.y
            || tri_min.y > swept.max.y
            || tri_max.z < swept.min.z
            || tri_min.z > swept.max.z
        {
            return None;
        }
        if let Shape3d::Box(cube) = self.shape {
            let offset = self.target_position - wide(self.start.p);
            let vertices = f.vertices.map(|v| rotate(self.target.q, wide(v)));
            let tri = BoxTriangle::new(vertices, offset, self.d);
            if self.angular == Vec3::ZERO && self.options.extra_convex_radius == 0. {
                // The linear slab solver goes directly to a contact patch.
                // If its rejection band cannot cover projection roundoff,
                // require conservative advancement from the original pose.
                return Some(Some(if tri.error <= f64::from(EPS) {
                    (self.linear_box_time(cube.half_extents, &tri)?, true)
                } else {
                    (0., false)
                }));
            } else if self.angular != Vec3::ZERO {
                if planes.box_separated(self, cube.half_extents, f.normal, &tri) {
                    return None;
                }
                let (t, interior) =
                    self.box_arc_prefix_cached(cube.half_extents, &tri, f.normal, planes)?;
                // Strict overlap on every SAT axis (including the true face
                // plane) is required. A back entry can re-arm later in the arc.
                if interior
                    && ignore_initial_penetration
                    && back_face_mode != BackFaceMode::IgnoreBackFaces
                {
                    return None;
                }
                return Some(Some((
                    t,
                    interior && back_face_mode != BackFaceMode::IgnoreBackFaces,
                )));
            }
            return Some(None);
        }
        if let Shape3d::Sphere(sphere) = self.shape
            && self.angular == Vec3::ZERO
        {
            let offset = self.target_position - wide(self.start.p);
            let tri = f.vertices.map(|v| offset + rotate(self.target.q, wide(v)));
            let t = super::super::linear_sphere_triangle_time(
                self.start.q,
                self.d,
                self.end,
                self.options.extra_convex_radius,
                EPS,
                self.target.q,
                *sphere,
                tri,
                f.normal,
                back_face_mode,
            )?;
            return Some(Some((t, true)));
        }
        self.convex_face_start(f, planes)
    }
}
