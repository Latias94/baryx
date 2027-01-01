use super::{
    rounded_box::LinearRoundedBoxSweep3d,
    types::{ShapeCastHit3d, ShapeCastStatus, cmp_cast_hit_3d},
};
use crate::{
    BackFaceMode, FeatureId3d, Shape3d, ShapeQueryOptions3d,
    gjk::{CastCache, ConvexSupport3d, InflatedSupport, ShapeSupport, convex},
    manifold::{collide_shapes_3d_with_options, triangle_patch_with_options},
    precision::{narrow, rotate, wide},
    trimesh::SurfaceTriangle,
    unit_or, valid_tf, world,
};
use baryx_foundation::{
    math::{
        Aabb3, DVec3, Quat, Transform3, Vec3, abs_f32, flush_subnormal_f32, max_f64, min_f64,
        narrow_down_f32,
    },
    simd::SimdMode,
};
use core::cmp::Ordering;

// Only the segment of a capsule and the center of a sphere rotate.
// Evaluate their levers at the normalized right limit, including the pivot.
fn angular_speed(shape: &Shape3d, pose: Transform3, omega: Vec3, arm: Vec3, radius: f32) -> f64 {
    if omega == Vec3::ZERO {
        return 0.;
    }
    let speed = |v| {
        wide(omega)
            .cross(wide(arm) + rotate(pose.q.normalize(), wide(v)))
            .length()
    };
    match shape.baked() {
        Shape3d::Sphere(s) => speed(s.center),
        Shape3d::Capsule(c) => max_f64(speed(c.a), speed(c.b)),
        _ => wide(omega).length() * f64::from(radius),
    }
}

impl Motion<'_> {
    pub(super) fn visit(&self, b: &Shape3d, mut emit: impl FnMut(ShapeCastHit3d)) {
        let mode = self.mode;
        let default_bf = match b {
            Shape3d::HeightField(h) => h.back_face_mode(),
            Shape3d::Voxels(v) => v.back_face_mode(),
            Shape3d::TriMesh(m) => m.back_face_mode(),
            _ => BackFaceMode::CollideWithBackFaces,
        };
        let bf_mode = self.options.back_face_mode.unwrap_or(default_bf);
        let motion = Motion {
            mesh: if let Shape3d::TriMesh(m) = b {
                Some(m.as_ref())
            } else {
                None
            },
            ..*self
        };
        let face = |f: SurfaceTriangle| {
            if let Some(hit) = motion.cast_face(f, bf_mode) {
                emit(hit)
            }
        };
        match b {
            Shape3d::Empty(_) => {}
            Shape3d::HalfSpace(h) => {
                if let Some(hit) = self.plane(*h) {
                    emit(hit)
                }
            }
            Shape3d::HeightField(h) => h.visit(self.bounds(), mode, face),
            Shape3d::Voxels(v) => v.visit(self.bounds(), mode, face),
            Shape3d::TriMesh(m) => m.visit_packets(self.bounds(), mode, true, None, face),
            Shape3d::Box(cube)
                if self.angular == Vec3::ZERO && self.target_angular == Vec3::ZERO =>
            {
                if let Some(sweep) = LinearRoundedBoxSweep3d::new_with_extra(
                    self.shape,
                    self.start,
                    self.d,
                    self.options.extra_convex_radius,
                ) && let Some(hit) =
                    sweep.cast_box(*cube, self.target_position, self.target.q, self.end as f64)
                {
                    if let Some(hit) = hit {
                        emit(hit);
                    }
                    return;
                }
                if let Some(target) = convex(b, mode)
                    && let Some(hit) = self.advance(&target, Some(b), None, bf_mode, None)
                {
                    emit(hit);
                }
            }
            _ => {
                if !self.convex_separated(b)
                    && let Some(target) = convex(b, mode)
                    && let Some(hit) = self.advance(&target, Some(b), None, bf_mode, None)
                {
                    emit(hit)
                }
            }
        }
    }

    // A fixed axis is sufficient. Never infer clearance from thickness, the
    // endpoint distances, or the velocity of just the current support point.
    fn convex_separated(&self, b: &Shape3d) -> bool {
        if self.angular == Vec3::ZERO && self.target_angular == Vec3::ZERO {
            return false;
        }
        let a = self.shape;
        let offset = self.target_position - wide(self.start.p);
        let velocity = wide(self.d);
        let end = f64::from(self.end);
        let ra = f64::from(self.radius); // already includes arm and extra skin
        let rb = if self.target_angular != Vec3::ZERO {
            // target_radius can be only the perpendicular lever. Normalization
            // can move a vertex even along the spin axis, so use the full one.
            f64::from(self.target_full_radius) + wide(self.target_arm).length()
        } else {
            match b {
                Shape3d::Box(c) => wide(c.half_extents).length(),
                Shape3d::Sphere(s) => wide(s.center).length() + f64::from(s.radius),
                Shape3d::Capsule(c) => {
                    max_f64(wide(c.a).length(), wide(c.b).length()) + f64::from(c.radius)
                }
                Shape3d::ConvexHull(_) => {
                    let bounds = b.compute_aabb(Transform3::IDENTITY);
                    wide(bounds.min.abs().max(bounds.max.abs())).length()
                }
                _ => return false,
            }
        };
        let wa = wide(self.angular);
        let wb = wide(self.target_angular);
        let travel = end * (velocity.length() + wa.length() * ra + wb.length() * rb);
        // Include the raw-to-normalized jump at zero, the contact band and
        // rounded f32 pose/lever arithmetic, including cancellation at large
        // offsets. The remaining projections and bounds stay in f64.
        let scale = 1. + offset.length() + travel + ra + rb;
        let pad = self.initial_rotation_defect()
            + Self::rotation_defect(self.target.q, self.target_full_radius)
            + 128. * f64::from(f32::EPSILON) * scale
            + f64::from(4. * EPS);
        if !pad.is_finite() {
            return false;
        }
        let clear = |axis: DVec3| {
            let n = if offset.dot(axis) < 0. { -axis } else { axis };
            // (1 + |n|^2)/2 >= |n| even for a non-unit proposal. Project
            // cores in double precision, dilate spherical margins only once.
            let len = ((1. + n.length_squared()) * 0.5).next_up();
            let support = |shape: &Shape3d, q: Quat, dir: DVec3| {
                let local = rotate(q.conjugate(), dir);
                match shape {
                    Shape3d::Box(c) => local.abs().dot(wide(c.half_extents)),
                    Shape3d::Sphere(s) => local.dot(wide(s.center)) + len * f64::from(s.radius),
                    Shape3d::Capsule(c) => {
                        max_f64(local.dot(wide(c.a)), local.dot(wide(c.b)))
                            + len * f64::from(c.radius)
                    }
                    Shape3d::ConvexHull(h) => {
                        h.vertices()
                            .iter()
                            .map(|&v| local.dot(wide(v)))
                            .fold(f64::NEG_INFINITY, max_f64)
                            + len * f64::from(h.radius())
                    }
                    _ => f64::INFINITY,
                }
            };
            let gap = (offset.dot(n)
                - support(a, self.start.q, n)
                - support(b, self.target.q, -n)
                - len * f64::from(self.options.extra_convex_radius))
            .next_down();
            // n . (omega x r) = (n x omega) . r for every material point.
            let spin = n.cross(wa).length() * ra + n.cross(wb).length() * rb;
            let close = (end * (max_f64(0., n.dot(velocity)) + spin) + len * pad).next_up();
            gap.is_finite() && close.is_finite() && gap > close
        };
        let faces = |q| {
            [DVec3::X, DVec3::Y, DVec3::Z]
                .into_iter()
                .any(|e| clear(rotate(q, e)))
        };
        (matches!(b, Shape3d::Box(_)) && faces(self.target.q))
            || (matches!(a, Shape3d::Box(_)) && faces(self.start.q))
            || clear(offset.normalize_or_zero())
    }
}

// Keep the relative origin out of both edge differences and vertex dots.
// A small translation can be less than one ulp of a mesh vertex.
pub(super) struct BoxTriangle {
    pub(super) vertices: [DVec3; 3],
    offset: DVec3,
    error: f64,
}

impl BoxTriangle {
    fn new(vertices: [DVec3; 3], offset: DVec3, travel: Vec3) -> Self {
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
    pub(super) fn project(&self, n: DVec3) -> (f64, f64) {
        let [x, y, z] = self.vertices.map(|v| v.dot(n));
        let shift = self.offset.dot(n);
        (
            min_f64(x, min_f64(y, z)) + shift,
            max_f64(x, max_f64(y, z)) + shift,
        )
    }
}

// A swept interval belongs to an axis, not to a triangle. Keep it local
// to this substep, and project all three vertices even on rounded planes.
#[derive(Default)]
pub(super) struct BoxArcPlanes {
    end_pose: Option<(Quat, Vec3)>,
    start_axes: Option<[DVec3; 3]>,
    end_axes: Option<[DVec3; 3]>,
    spans: [Option<(Vec3, DVec3, f64, f64)>; 3],
    next: usize,
}
impl BoxArcPlanes {
    #[inline]
    fn ensure_endpoints(&mut self, motion: &Motion<'_>) -> ([DVec3; 3], (Quat, Vec3), [DVec3; 3]) {
        let start_axes = *self.start_axes.get_or_insert_with(|| {
            [DVec3::X, DVec3::Y, DVec3::Z].map(|v| rotate(motion.start.q, v))
        });
        let end_pose = *self.end_pose.get_or_insert_with(|| {
            let angle = motion.angular.length();
            motion.rotation_at(angle, f64::from(motion.end))
        });
        let end_axes = *self
            .end_axes
            .get_or_insert_with(|| [DVec3::X, DVec3::Y, DVec3::Z].map(|v| rotate(end_pose.0, v)));
        (start_axes, end_pose, end_axes)
    }

    fn separated(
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
                let (start_axes, end_pose, end_axes) = self.ensure_endpoints(motion);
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

pub(super) const EPS: f32 = 2.0e-6;
pub(super) struct Motion<'a> {
    pub(super) mesh: Option<&'a crate::TriMesh3d>,
    shape: &'a Shape3d,
    start: Transform3,
    d: Vec3,
    angular: Vec3,
    target: Transform3,
    pub(super) target_position: DVec3,
    pub(super) target_arm: Vec3,
    pub(super) target_angular: Vec3,
    pub(super) target_radius: f32,
    pub(super) target_full_radius: f32,
    end: f32,
    iterations: u32,
    mode: SimdMode,
    pub(super) radius: f32,
    pub(super) arm: Vec3,
    options: ShapeQueryOptions3d,
}
impl<'a> Motion<'a> {
    #[allow(clippy::too_many_arguments)]
    pub(super) fn new(
        shape: &'a Shape3d,
        start: Transform3,
        d: Vec3,
        angular: Vec3,
        target: Transform3,
        end: f32,
        iterations: u32,
        mode: SimdMode,
    ) -> Option<Self> {
        Self::new_with_options(
            shape,
            start,
            d,
            angular,
            target,
            end,
            iterations,
            ShapeQueryOptions3d::default(),
            mode,
        )
    }
    #[allow(clippy::too_many_arguments)]
    pub(super) fn new_with_options(
        shape: &'a Shape3d,
        start: Transform3,
        d: Vec3,
        angular: Vec3,
        target: Transform3,
        end: f32,
        iterations: u32,
        options: ShapeQueryOptions3d,
        mode: SimdMode,
    ) -> Option<Self> {
        let shape = shape.baked();
        let extra = options.extra_convex_radius;
        if matches!(shape, Shape3d::HalfSpace(_) | Shape3d::Empty(_))
            || shape.is_concave()
            || shape.validate().is_err()
            || !valid_tf(start)
            || !valid_tf(target)
            || !d.is_finite()
            || !angular.is_finite()
            || !extra.is_finite()
            || extra < 0.0
            || !(0.0..=1.).contains(&end)
            || iterations == 0
        {
            return None;
        }
        let b = shape.compute_aabb(Transform3::default());
        let radius = b.min.abs().max(b.max.abs()).length() + extra;
        if !(angular.length() * radius).is_finite() {
            return None;
        }
        Some(Self {
            mesh: None,
            shape,
            start,
            d,
            angular,
            target,
            target_position: wide(target.p),
            target_arm: Vec3::ZERO,
            target_angular: Vec3::ZERO,
            target_radius: 0.,
            target_full_radius: 0.,
            end,
            iterations: iterations.min(4096),
            mode,
            radius,
            arm: Vec3::ZERO,
            options,
        })
    }
    // The raw quaternion is used only at t=0. The cross-product rotation
    // formula is I + |q|^2 (R - I), so normalizing can move a point by
    // up to 2 * abs(1 - |q|^2) * radius, even with an infinitesimal spin.
    fn rotation_defect(q: Quat, radius: f32) -> f64 {
        let [x, y, z, w] = [q.x, q.y, q.z, q.w].map(f64::from);
        let norm_sq = (x * x + y * y) + (z * z + w * w);
        2. * (1. - norm_sq).abs() * f64::from(radius)
    }

    fn initial_rotation_defect(&self) -> f64 {
        Self::rotation_defect(self.start.q, self.radius)
    }

    fn rotation_at(&self, angle: f32, t: f64) -> (Quat, Vec3) {
        if angle == 0. || t == 0. {
            return (self.start.q, self.arm);
        }
        let dq = Quat::from_axis_angle(
            self.angular.normalize_or_zero(),
            (f64::from(angle) * t) as f32,
        );
        ((dq * self.start.q).normalize(), dq.rotate(self.arm))
    }
    pub(super) fn bounds(&self) -> Aabb3 {
        if self.target_angular != Vec3::ZERO {
            // A rotating target can expose any of its faces to this path.
            let r = Vec3::splat(self.target_radius + self.target_arm.length());
            return Aabb3::new(-r, r);
        }
        let q = self.target.q.conjugate();
        // For the raw rotation M, conjugation gives M^T. On the plane
        // perpendicular to q.xyz, M^T M = I + 4 (|q|² - 1) |q.xyz|² I.
        // valid_tf keeps the smallest singular value above 0.997. Allow
        // 8 times the norm defect for inversion and endpoint composition.
        let inverse_error = 4. * Self::rotation_defect(q, 1.);
        let start = (wide(self.start.p) - self.target_position) - wide(self.arm);
        let end = start + (wide(self.d) * (self.end as f64));
        let angle = self.angular.length();
        let phi = f64::from(angle) * f64::from(self.end);
        let radius = f64::from(self.radius);
        // Each material point follows a sinusoid plus linear pivot motion.
        // Its second derivative in unit time is bounded by phi^2 R, so the
        // chord error is at most phi^2 R / 8. For a short arc the circular
        // segment also fits within R of its chord. Pivot casts already include
        // the arm length in self.radius, and we rotate it at both endpoints.
        let rotating = self.angular != Vec3::ZERO;
        let spherical = rotating && phi >= core::f64::consts::PI;
        let sagitta = if rotating && !spherical {
            min_f64(radius, phi * phi * 0.125 * radius + f64::from(EPS))
                + self.initial_rotation_defect()
        } else {
            0.
        };
        let endpoint = |rotation, arm| {
            if spherical {
                let e = Vec3::splat(self.radius);
                return Aabb3::new(-e, e);
            }
            let b = self.shape.compute_aabb(Transform3 {
                p: q.rotate(arm),
                q: q * rotation,
            });
            let extra = Vec3::splat(self.options.extra_convex_radius);
            Aabb3::new(b.min - extra, b.max + extra)
        };
        let first = endpoint(self.start.q, self.arm);
        let last = if rotating && !spherical {
            let (rotation, arm) = self.rotation_at(angle, f64::from(self.end));
            endpoint(rotation, arm)
        } else {
            first
        };
        let mut swept = Aabb3::EMPTY;
        for (v, bounds) in [(start, first), (end, last)] {
            let center = rotate(q, v);
            let scale = v.x.abs() + v.y.abs() + v.z.abs() + self.radius as f64;
            let pad = sagitta + EPS as f64 + (16. * f32::EPSILON as f64 + inverse_error) * scale;
            let e = DVec3::new(pad, pad, pad);
            swept = swept.union(crate::precision::outward(
                (center + wide(bounds.min)) - e,
                (center + wide(bounds.max)) + e,
            ));
        }
        swept
    }
    pub(super) fn test_face(
        &self,
        f: SurfaceTriangle,
        back_face_mode: BackFaceMode,
        best: &mut Option<ShapeCastHit3d>,
    ) {
        // Keep all ties at the public (down-rounded) fraction. The all-hit
        // visitor above must still sweep the full caller-specified interval.
        let end = best.as_ref().map_or(self.end, |h| {
            baryx_foundation::math::min_f32(self.end, h.fraction.next_up())
        });
        let motion = Self { end, ..*self };
        if let Some(h) = motion.cast_face(f, back_face_mode)
            && best
                .as_ref()
                .is_none_or(|old| cmp_cast_hit_3d(&h, old).is_lt())
        {
            *best = Some(h)
        }
    }
    fn plane(&self, h: crate::HalfSpace3d) -> Option<ShapeCastHit3d> {
        let shape = InflatedSupport {
            inner: convex(self.shape, self.mode)?,
            extra: self.options.extra_convex_radius,
        };
        let angle = self.angular.length();
        let target_angle = self.target_angular.length();
        let raw_n = unit_or(self.target.q.rotate(h.normal), Vec3::Y);
        let initial_n = if target_angle > 0. && self.end > 0. {
            unit_or(self.target.q.normalize().rotate(h.normal), Vec3::Y)
        } else {
            raw_n
        };
        let start_q = if angle > 0. && self.end > 0. {
            self.start.q.normalize()
        } else {
            self.start.q
        };
        let support =
            |q: Quat, n: Vec3| q.rotate(shape.support(q.inv_rotate(-n))) - n * shape.radius();
        let motion = wide(self.d);
        // In the target pivot frame the arm and plane normal co-rotate, so
        // their dot product is invariant even when the plane origin moves.
        let pivot = self.target_position - wide(self.target_arm);
        let offset = f64::from(h.offset) + wide(self.target_arm).dot(wide(initial_n));
        let spin = angular_speed(self.shape, self.start, self.angular, self.arm, self.radius);
        let fixed_normal = self.target_angular.cross(initial_n) == Vec3::ZERO;
        let fixed_height =
            fixed_normal && (spin == 0. || self.angular.cross(initial_n) == Vec3::ZERO);
        let speed = if fixed_normal {
            let transverse = wide(self.angular).cross(wide(initial_n)).length();
            let projected = if angle > 0.0 {
                spin * transverse / wide(self.angular).length()
            } else {
                0.0
            };
            projected - motion.dot(wide(initial_n))
        } else {
            // Bound the normal derivative against every possible query point.
            let start = wide(self.start.p) - wide(self.arm) - pivot;
            let reach = max_f64(
                start.length(),
                (start + motion * f64::from(self.end)).length(),
            ) + f64::from(self.radius);
            spin + motion.length()
                + wide(self.target_angular).cross(wide(initial_n)).length() * reach
        };
        let mut t = 0.;
        let mut last = None;
        for _ in 0..self.iterations {
            let (q, arm) = if t == 0. {
                (start_q, self.arm)
            } else {
                self.rotation_at(angle, t)
            };
            let mut n = if target_angle > 0.0 && t > 0.0 {
                let rot = Quat::from_axis_angle(
                    self.target_angular.normalize_or_zero(),
                    (f64::from(target_angle) * t) as f32,
                );
                unit_or(rot.rotate(initial_n), initial_n)
            } else {
                initial_n
            };
            let v = support(q, n);
            let mut x = wide(self.start.p) + motion * t + (wide(arm) - wide(self.arm)) + wide(v);
            let mut gap = (x - pivot).dot(wide(n)) - offset;
            // Preserve an existing overlap at the caller's raw pose. All
            // analytic motion bounds start at the normalized right limit.
            if t == 0. && (initial_n != raw_n || start_q != self.start.q) {
                let raw = wide(self.start.p) + wide(support(self.start.q, raw_n));
                let raw_gap = (raw - self.target_position).dot(wide(raw_n)) - f64::from(h.offset);
                if raw_gap < 0. {
                    (n, x, gap) = (raw_n, raw, raw_gap);
                }
            }
            if fixed_height && gap > 0. {
                if speed <= 0. || gap > speed * self.end as f64 {
                    return None;
                }
                // Match the conservative one-ulp rounding used by convex and axial casts.
                let time = gap / speed;
                t = max_f64(time.next_down(), 0.);
                if spin > 0. {
                    // Parallel-axis spin preserves height but moves the witness.
                    let rotation = Quat::from_axis_angle(
                        self.angular.normalize_or_zero(),
                        (angle as f64 * time) as f32,
                    );
                    let lever = arm + v;
                    x += wide(rotation.rotate(lever) - lever);
                }
                x += motion * time;
                gap = 0.;
            }
            let y = x - wide(n) * gap;
            if !narrow(x).is_finite() || !narrow(y).is_finite() {
                return None;
            }
            let status = if gap > 0. && (t == 0. || gap > EPS as f64) {
                ShapeCastStatus::IterationCap
            } else if t == 0. && gap < 0. {
                ShapeCastStatus::InitialOverlap
            } else if angle == 0. && target_angle == 0. && self.d == Vec3::ZERO {
                ShapeCastStatus::ZeroMotion
            } else if t == 0. && fixed_height && n.dot(self.d) > 0. {
                ShapeCastStatus::Separating
            } else {
                ShapeCastStatus::Hit
            };
            last = Some(ShapeCastHit3d {
                fraction: flush_subnormal_f32(narrow_down_f32(t)),
                precise_fraction: t,
                precise_witnesses: [x, y],
                witness_query: narrow(x),
                witness_target: narrow(y),
                contact_normal: n,
                surface_normal: n,
                separation: flush_subnormal_f32(gap as f32),
                translation: (angle == 0. && target_angle == 0.).then_some(self.d),
                target_id: 0,
                subshape: 0,
                feature: FeatureId3d::new(11, 0, 0, false),
                status,
                back_face: false,
            });
            if status != ShapeCastStatus::IterationCap {
                return last;
            }
            if speed <= 0. || gap > speed * (self.end as f64 - t) {
                return None;
            }
            t += gap / speed;
        }
        last
    }
    fn linear_box_time(&self, half: Vec3, tri: &BoxTriangle) -> Option<f64> {
        super::linear_box_triangle_time(self.start.q, self.d, self.end, EPS, half, tri)
    }

    // Project the entire box on a fixed world axis using precomputed box axes,
    // avoiding repeated quaternion rotations per triangle/axis.
    #[inline]
    fn box_span_with_axes(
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
    fn box_separator(half: Vec3, q: Quat, tri: [DVec3; 3], offset: DVec3) -> Option<Vec3> {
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
    fn box_arc_prefix(&self, half: Vec3, tri: &[DVec3; 3], normal: Vec3) -> Option<(f64, bool)> {
        let tri = BoxTriangle::new(*tri, DVec3::ZERO, self.d);
        self.box_arc_prefix_cached(half, &tri, normal, &mut BoxArcPlanes::default())
    }

    fn box_arc_prefix_cached(
        &self,
        half: Vec3,
        tri: &BoxTriangle,
        normal: Vec3,
        planes: &mut BoxArcPlanes,
    ) -> Option<(f64, bool)> {
        let angle = self.angular.length();
        let end = f64::from(self.end);
        if angle == 0. || end == 0. {
            return Some((0., false));
        }
        let (start_axes, full_end_pose, full_end_axes) = planes.ensure_endpoints(self);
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

    pub(super) fn cast_face(
        &self,
        f: SurfaceTriangle,
        back_face_mode: BackFaceMode,
    ) -> Option<ShapeCastHit3d> {
        self.cast_mesh_face(f, back_face_mode, &mut BoxArcPlanes::default(), false)
    }

    pub(super) fn cast_mesh_face(
        &self,
        f: SurfaceTriangle,
        back_face_mode: BackFaceMode,
        planes: &mut BoxArcPlanes,
        ignore_initial_penetration: bool,
    ) -> Option<ShapeCastHit3d> {
        let seed = self.face_start(f, back_face_mode, planes, ignore_initial_penetration)?;
        self.advance_face(f, back_face_mode, seed)
    }

    pub(super) fn face_start(
        &self,
        f: SurfaceTriangle,
        back_face_mode: BackFaceMode,
        planes: &mut BoxArcPlanes,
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
        let mut initial_time = None;
        if self.target_angular == Vec3::ZERO {
            if let Shape3d::Box(cube) = self.shape {
                let offset = self.target_position - wide(self.start.p);
                let vertices = f.vertices.map(|v| rotate(self.target.q, wide(v)));
                let tri = BoxTriangle::new(vertices, offset, self.d);
                if self.angular == Vec3::ZERO && self.options.extra_convex_radius == 0. {
                    // The linear slab solver goes directly to a contact patch.
                    // If its rejection band cannot cover projection roundoff,
                    // require conservative advancement from the original pose.
                    initial_time = Some(if tri.error <= f64::from(EPS) {
                        (self.linear_box_time(cube.half_extents, &tri)?, true)
                    } else {
                        (0., false)
                    });
                } else if self.angular != Vec3::ZERO {
                    if planes.separated(self, cube.half_extents, f.normal, &tri) {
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
                    initial_time = Some((
                        t,
                        interior && back_face_mode != BackFaceMode::IgnoreBackFaces,
                    ));
                }
            } else if let Shape3d::Sphere(sphere) = self.shape
                && self.angular == Vec3::ZERO
            {
                let offset = self.target_position - wide(self.start.p);
                let tri = f.vertices.map(|v| offset + rotate(self.target.q, wide(v)));
                let t = super::linear_sphere_triangle_time(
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
                initial_time = Some((t, true));
            }
        }
        Some(initial_time)
    }

    pub(super) fn advance_face(
        &self,
        f: SurfaceTriangle,
        back_face_mode: BackFaceMode,
        initial_time: Option<(f64, bool)>,
    ) -> Option<ShapeCastHit3d> {
        self.advance(
            &ShapeSupport::Triangle(&f.vertices),
            None,
            Some(f),
            back_face_mode,
            initial_time,
        )
    }

    pub(super) fn advance(
        &self,
        b: &ShapeSupport<'_>,
        solid: Option<&Shape3d>,
        face: Option<SurfaceTriangle>,
        back_face_mode: BackFaceMode,
        initial_time: Option<(f64, bool)>,
    ) -> Option<ShapeCastHit3d> {
        let a = InflatedSupport {
            inner: convex(self.shape, self.mode)?,
            extra: self.options.extra_convex_radius,
        };
        let angle = self.angular.length();
        let target_angle = self.target_angular.length();
        let spin_a = angular_speed(self.shape, self.start, self.angular, self.arm, self.radius);
        let spin_b = solid.map_or(
            f64::from(target_angle) * f64::from(self.target_radius),
            |shape| {
                angular_speed(
                    shape,
                    self.target,
                    self.target_angular,
                    self.target_arm,
                    self.target_radius,
                )
            },
        );
        let spin = spin_a + spin_b;
        let motion = wide(self.d);
        let start = wide(self.start.p);
        let offset = self.target_position - start;
        let end = self.end as f64;
        let (mut time, direct_patch) = initial_time.unwrap_or((0., false));
        let linear_toi = direct_patch && self.angular == Vec3::ZERO;
        let box_face = match (self.shape, face) {
            (Shape3d::Box(cube), Some(f))
                if (angle > 0. || (initial_time.is_some() && !linear_toi))
                    && target_angle == 0.
                    && self.options.extra_convex_radius == 0. =>
            {
                let tri = f.vertices.map(|v| rotate(self.target.q, wide(v)));
                let axis = (tri[1] - tri[0]).cross(tri[2] - tri[0]).normalize_or_zero();
                Some((cube, tri, axis))
            }
            _ => None,
        };
        let mut last = None;
        // Preserve the last-safe-pose contract of axial box-on-box casts.
        // A spin about the translation axis can change the tied face witnesses
        // without changing their height. Keep the original step budget for
        // these casts, while still rejecting provably separated intervals.
        let axial_boxes = matches!(self.shape, Shape3d::Box(_))
            && matches!(solid, Some(Shape3d::Box(_)))
            && self.d != Vec3::ZERO
            && wide(self.angular).cross(motion) == DVec3::ZERO
            && wide(self.target_angular).cross(motion) == DVec3::ZERO;
        let mut endpoint = None;
        let pose_at = |time| {
            let (q, arm) = self.rotation_at(angle, time);
            let shift = motion * time + (wide(arm) - wide(self.arm));
            let mut relative = offset - shift;
            let mut target_q = self.target.q;
            if target_angle > 0. && time > 0. {
                let dq = Quat::from_axis_angle(
                    self.target_angular.normalize_or_zero(),
                    (target_angle as f64 * time) as f32,
                );
                relative += wide(dq.rotate(self.target_arm)) - wide(self.target_arm);
                target_q = (dq * target_q).normalize();
            }
            (q, arm, shift, relative, target_q)
        };
        let mut separating = None;
        let mut right_limit = false;
        let mut passing_back = false;
        let mut cache = CastCache::default();
        for iteration in 0..self.iterations {
            let (q, arm, shift, relative, target_q) = pose_at(time);
            let qa = Transform3 { p: Vec3::ZERO, q };
            let origin = start + shift;
            let tb = Transform3 {
                p: narrow(relative),
                q: target_q,
            };
            // Keep the moving origins separate from the rotated support points.
            let support_plane = |n: Vec3, q: Quat, tq: Quat, relative: DVec3| {
                if let Some((cube, tri, _)) = box_face {
                    // Keep cancellation out of the advancement bound, even
                    // when the triangle is far from the mesh origin.
                    let axis = wide(n);
                    let local = rotate(q.conjugate(), axis);
                    let h = wide(cube.half_extents);
                    let radius = local.abs().dot(h);
                    let mut far = tri[0];
                    for v in &tri[1..] {
                        if v.dot(axis) > far.dot(axis) {
                            far = *v;
                        }
                    }
                    let near = rotate(q, wide(cube.support(narrow(-local))));
                    let projection = far.dot(axis) + relative.dot(axis);
                    return (-radius - projection, narrow(near), narrow(far + relative));
                }
                let axis = wide(n);
                let near = wide(q.rotate(a.support(q.inv_rotate(-n))));
                let far = wide(tq.rotate(b.support(tq.inv_rotate(n))));
                let len = (1. + axis.length_squared()) * 0.5;
                let lower = ((near - far) - relative).dot(axis)
                    - (a.radius() as f64 + b.radius() as f64) * len;
                (lower, narrow(near), narrow(far + relative))
            };
            let plane = |n| support_plane(n, qa.q, tb.q, relative);
            // SAT already found the first common instant. Go straight to the
            // shared contact patch for feature IDs, seam filtering and witnesses.
            let (delta, core_a, core_b) = if linear_toi
                || (direct_patch && time == 0. && !passing_back)
            {
                (Vec3::ZERO, Vec3::ZERO, Vec3::ZERO)
            } else {
                // A support vertex projecting inside the finite face is
                // the exact closest pair. Edge and vertex regions can still
                // provide a separating axis before falling back to GJK.
                let witness = box_face.and_then(|(cube, tri, axis)| {
                    let dist = -(tri[0].dot(axis) + relative.dot(axis));
                    let dir = if dist < 0. { -axis } else { axis };
                    let local = rotate(q.conjugate(), -dir);
                    let corner = cube.support(narrow(local));
                    let near = rotate(q, wide(corner));
                    let gap = dist.abs() + near.dot(dir);
                    if gap <= 0. || !gap.is_finite() {
                        return None;
                    }
                    let far = near - dir * gap;
                    let point = far - relative;
                    if (0..3)
                        .all(|k| (tri[(k + 1) % 3] - tri[k]).cross(point - tri[k]).dot(axis) > 0.)
                    {
                        Some((narrow(dir * gap), narrow(near), narrow(far)))
                    } else {
                        None
                    }
                });
                let witness = witness.or_else(|| {
                    // At the iteration cap return closest witnesses, not
                    // just the endpoints of the separating projections.
                    if iteration + 1 == self.iterations {
                        return None;
                    }
                    let (cube, tri, _) = box_face?;
                    let n = Self::box_separator(cube.half_extents, q, tri, relative)?;
                    let (distance, near, far) = plane(n);
                    (distance > f64::from(4. * EPS)).then_some((n * (distance as f32), near, far))
                });
                match witness {
                    Some(pair) => pair,
                    None => cache.project(a.inner, qa, *b, tb)?,
                }
            };
            let mut gap = delta.length() - a.radius() - b.radius();
            if !gap.is_finite() {
                return None;
            }
            let mut n = unit_or(delta, unit_or(qa.p - tb.p, Vec3::Y));
            let mut x = core_a - n * a.radius();
            let mut y = core_b + n * b.radius();
            let mut feature = FeatureId3d::new(8, 0, 0, false);
            let mut unresolved = false;
            if gap > EPS * 4. {
                passing_back = false;
            } else {
                let m = if let Some(f) = face {
                    triangle_patch_with_options(
                        self.shape,
                        qa,
                        f,
                        tb,
                        EPS * 4.,
                        self.mode,
                        // Discrete one-sided recovery can flip a back entry to
                        // a front contact. Classify the actual cast witness first.
                        if time > 0. || passing_back || angle > 0. || target_angle > 0. {
                            BackFaceMode::DoubleSided
                        } else {
                            back_face_mode
                        },
                        self.options.active_edge_movement_direction,
                        self.options.extra_convex_radius,
                        self.mesh,
                    )
                } else {
                    collide_shapes_3d_with_options(
                        self.shape,
                        qa,
                        solid?,
                        tb,
                        EPS * 4.,
                        self.options,
                        self.mode,
                    )
                };
                let speed = |point: &crate::ManifoldPoint3d| {
                    (-m.normal).dot(
                        self.d + self.angular.cross(arm + world(qa, point.local_anchor_a))
                            - self
                                .target_angular
                                .cross(self.target_arm + tb.q.rotate(point.local_anchor_b)),
                    )
                };
                // Prefer a short lever arm among equally deep box witnesses.
                // Breaking ties by feature alone can turn a centered impact on
                // a shared vertex into a tipping impulse.
                let centered = face.is_some()
                    && angle == 0.
                    && target_angle == 0.
                    && matches!(self.shape, Shape3d::Box(_));
                let lever = |anchor| (arm + world(qa, anchor)).length_squared();
                if let Some(p) = m.points().iter().min_by(|p, q| {
                    let initial = if time == 0. {
                        (p.separation >= 0.)
                            .cmp(&(q.separation >= 0.))
                            .then_with(|| speed(p).total_cmp(&speed(q)))
                    } else {
                        Ordering::Equal
                    };
                    initial
                        .then(p.separation.total_cmp(&q.separation))
                        .then_with(|| {
                            if centered {
                                lever(p.local_anchor_a).total_cmp(&lever(q.local_anchor_a))
                            } else {
                                Ordering::Equal
                            }
                        })
                        .then(p.feature_id.cmp(&q.feature_id))
                }) {
                    x = world(qa, p.local_anchor_a);
                    y = world(tb, p.local_anchor_b);
                    n = -m.normal;
                    feature = p.feature_id;
                    gap = p.separation;
                    // Keep the feature for ordering, but center equal-depth solid
                    // patches with uniform normal velocity. A single terrain triangle
                    // may cover only part of a patch at a shared vertex.
                    if face.is_none()
                        && m.points().len() > 1
                        && self.angular.cross(n) == Vec3::ZERO
                        && self.target_angular.cross(n) == Vec3::ZERO
                    {
                        let mut count = 0.;
                        let mut sum_a = Vec3::ZERO;
                        let mut sum_b = Vec3::ZERO;
                        for point in m.points() {
                            if abs_f32(point.separation - gap) <= 8. * f32::EPSILON {
                                sum_a += point.local_anchor_a;
                                sum_b += point.local_anchor_b;
                                count += 1.;
                            }
                        }
                        if count > 1. {
                            x = world(qa, sum_a * (1. / count));
                            y = world(tb, sum_b * (1. / count));
                        }
                    }
                } else if let Some(f) = face {
                    if !(passing_back
                        || back_face_mode == BackFaceMode::IgnoreBackFaces
                            && tb.q.rotate(f.normal).dot(n) < -1.0e-5)
                    {
                        return None;
                    }
                } else {
                    // A scale-dependent GJK zero is not proof of penetration.
                    // Recover a separating support plane on either body's axes; if still
                    // overlapping, resolve the true geometric MTD normal (never `-self.d`).
                    unresolved = true;
                    let mut best_overlap_lower = f64::NEG_INFINITY;
                    let mut best_overlap_axis = n;
                    let mut best_overlap_near = core_a;
                    let mut best_overlap_far = core_b;
                    for axis in [Vec3::X, Vec3::Y, Vec3::Z] {
                        for dir in [qa.q.rotate(axis), tb.q.rotate(axis)] {
                            for axis in [dir, -dir] {
                                let (lower, near, far) = plane(axis);
                                if lower > max_f64(gap as f64, 4. * EPS as f64) {
                                    n = axis;
                                    gap = lower as f32;
                                    x = near - n * a.radius();
                                    y = far + n * b.radius();
                                    unresolved = false;
                                } else if lower > best_overlap_lower {
                                    best_overlap_lower = lower;
                                    best_overlap_axis = axis;
                                    best_overlap_near = near;
                                    best_overlap_far = far;
                                }
                            }
                        }
                    }
                    if unresolved {
                        let epa_m = crate::gjk::collide_supports(&a, qa, b, tb, f32::MAX);
                        if let Some(p) = epa_m.points().first()
                            && epa_m.normal != Vec3::ZERO
                            && epa_m.normal.is_finite()
                        {
                            n = -epa_m.normal;
                            gap = p.separation;
                            x = world(qa, p.local_anchor_a);
                            y = world(tb, p.local_anchor_b);
                            unresolved = false;
                        } else if best_overlap_lower.is_finite() {
                            n = best_overlap_axis;
                            gap = best_overlap_lower as f32;
                            x = best_overlap_near - n * a.radius();
                            y = best_overlap_far + n * b.radius();
                        }
                    }
                }
            }
            let back = face.is_some_and(|f| tb.q.rotate(f.normal).dot(n) < -1.0e-5);
            if (back || passing_back)
                && back_face_mode == BackFaceMode::IgnoreBackFaces
                && gap <= EPS * 4.
            {
                // Linear convex intersection is a single time interval. On an
                // arc, walk through this overlap and re-arm only after separation.
                // A tolerance-sized minimum step escapes exact touching samples.
                let speed = spin + motion.length();
                if (angle == 0. && target_angle == 0.) || time >= end || speed <= 0. {
                    return None;
                }
                passing_back = true;
                last = None;
                let step = max_f64(f64::from(-gap), f64::from(4. * EPS)) / speed;
                time = min_f64(end, max_f64(time.next_up(), time + step));
                continue;
            }
            let surface = face.map_or(n, |f| {
                let r = tb.q.rotate(f.normal);
                if back { -r } else { r }
            });
            let initial = time == 0. || (right_limit && time == f64::MIN_POSITIVE);
            let normal_speed = || {
                n.dot(
                    self.d + self.angular.cross(arm + x)
                        - self.target_angular.cross(y - tb.p + self.target_arm),
                )
            };
            let lifting = initial && normal_speed() > 0.;
            let status = if unresolved
                || gap > EPS * 4.
                || (!linear_toi
                    && time == 0.
                    && gap > 8. * f32::EPSILON
                    && angle == 0.
                    && self.d != Vec3::ZERO
                    && plane(n).0 > 0.)
            {
                ShapeCastStatus::IterationCap
            } else if initial && gap < 0. {
                ShapeCastStatus::InitialOverlap
            } else if angle == 0. && target_angle == 0. && self.d == Vec3::ZERO {
                ShapeCastStatus::ZeroMotion
            } else if lifting {
                ShapeCastStatus::Separating
            } else {
                ShapeCastStatus::Hit
            };
            let hit = ShapeCastHit3d {
                target_id: 0,
                translation: (angle == 0. && target_angle == 0.).then_some(self.d),
                fraction: flush_subnormal_f32(narrow_down_f32(time)),
                precise_fraction: time,
                precise_witnesses: [(origin + wide(x)), (origin + wide(y))],
                witness_query: narrow(origin + wide(x)),
                witness_target: narrow(origin + wide(y)),
                contact_normal: n.flush_subnormal(),
                surface_normal: surface.flush_subnormal(),
                separation: flush_subnormal_f32(gap),
                subshape: face.map_or(0, |f| f.id),
                feature,
                status,
                back_face: back,
            };
            if !hit.witness_query.is_finite()
                || !hit.witness_target.is_finite()
                || !gap.is_finite()
                || !n.is_finite()
            {
                return None;
            }
            // At zero the caller's raw pose is observable. On the open
            // interval both levers, support planes and curvature must use
            // the normalized pose. Reclassify a touching witness there
            // before using its velocity, even on an invariant spin axis.
            if time == 0.
                && end > 0.
                && gap.abs() <= 4. * EPS
                && ((angle > 0. && self.start.q.normalize() != self.start.q)
                    || (target_angle > 0. && self.target.q.normalize() != self.target.q))
            {
                last = Some(ShapeCastHit3d {
                    status: ShapeCastStatus::IterationCap,
                    ..hit
                });
                right_limit = true;
                time = f64::MIN_POSITIVE;
                continue;
            }
            if lifting
                && end > 0.
                && spin > 0.
                && matches!(
                    status,
                    ShapeCastStatus::Separating | ShapeCastStatus::InitialOverlap
                )
            {
                // A lifting witness says nothing about the next support feature.
                // Certify an opening prefix, then resume the finite-shape cast.
                separating = Some(hit);
                last = Some(ShapeCastHit3d {
                    status: ShapeCastStatus::IterationCap,
                    ..hit
                });
                // A fixed normal sees no curvature from axial spin. The
                // bound applies to every pair even when support changes.
                let curvature = spin_a * wide(self.angular).cross(wide(n)).length()
                    + spin_b * wide(self.target_angular).cross(wide(n)).length();
                let Some(t) = super::opening_prefix(end, curvature, gap, |t| {
                    let (q, _, _, rel, tq) = pose_at(t);
                    support_plane(n, q, tq, rel).0
                }) else {
                    if status == ShapeCastStatus::InitialOverlap {
                        return Some(hit);
                    }
                    break;
                };
                if t == end {
                    return separating;
                }
                time = t;
                continue;
            }
            // Just after departure a positive gap can be well inside the
            // manifold tolerance. A certified support gap still permits
            // advancement and is not a second impact.
            let lower = plane(n).0;
            if status != ShapeCastStatus::IterationCap
                && !(separating.is_some() && lower > 0. && time < end && normal_speed() >= 0.)
            {
                return Some(hit);
            }
            last = Some(ShapeCastHit3d {
                status: ShapeCastStatus::IterationCap,
                ..hit
            });
            if lower <= 0. {
                break;
            }
            let axis = wide(n);
            // Both the speed bound and the chord assume continuous rotation.
            // Lower the initial support before either separation proof. If the
            // jump consumes the gap, sample the normalized right limit first.
            let lower = if time == 0. && (angle > 0. || target_angle > 0.) {
                let target_defect = if target_angle > 0. {
                    Self::rotation_defect(self.target.q, self.target_full_radius)
                } else {
                    0.
                };
                let defect = (if angle > 0. {
                    self.initial_rotation_defect()
                } else {
                    0.
                }) + target_defect;
                let safe = lower - defect * (1. + axis.length_squared()) * 0.5;
                if safe <= 0. && end > 0. {
                    time = f64::MIN_POSITIVE;
                    continue;
                }
                safe
            } else {
                lower
            };
            let mut chord_step = 0.;
            let projected = if angle > 0. || target_angle > 0. {
                let transverse_a = if angle > 0. {
                    let omega = wide(self.angular);
                    omega.cross(axis).length() / omega.length()
                } else {
                    0.
                };
                let transverse_b = if target_angle > 0. {
                    let omega = wide(self.target_angular);
                    omega.cross(axis).length() / omega.length()
                } else {
                    0.
                };
                // Fix n for the whole interval. Both endpoint support minima
                // bound every point, even if the minimizing support switches.
                let (q_end, target_q_end, relative_end) = *endpoint.get_or_insert_with(|| {
                    let (q, _, _, rel, tq) = pose_at(end);
                    (q, tq, rel)
                });
                let lower_end = support_plane(n, q_end, target_q_end, relative_end).0;
                let rem = end - time;
                let radius_a = f64::from(self.radius) + f64::from(self.arm.length());
                let sag_a = if angle > 0. {
                    let phi_a = f64::from(angle) * rem;
                    phi_a * phi_a * 0.125 * radius_a * min_f64(transverse_a, 1.)
                        + 16. * f64::from(f32::EPSILON) * (radius_a + 1.)
                } else {
                    0.
                };
                let sag_b = if target_angle > 0. {
                    let phi_b = f64::from(target_angle) * rem;
                    let radius_b = f64::from(self.target_radius);
                    phi_b * phi_b * 0.125 * radius_b * min_f64(transverse_b, 1.)
                        + 16.
                            * f64::from(f32::EPSILON)
                            * (radius_b + f64::from(self.target_arm.length()) + 1.)
                } else {
                    0.
                };
                let sagitta = sag_a + sag_b;
                if min_f64(lower, lower_end) - sagitta > f64::from(EPS) {
                    return separating;
                }
                if box_face.is_some() || separating.is_some() {
                    // At normalized time u the support gap is at least
                    // (1-u)*lower + u*lower_end - 4*sag*u*(1-u).
                    // Use the lower tangent of this parabola, with both
                    // endpoint roundoff allowances subtracted first.
                    let error = 32. * f64::from(f32::EPSILON) * (1. + radius_a);
                    let drop = lower - lower_end + 4. * sagitta;
                    if lower > error && drop > 0. {
                        chord_step = (rem * ((lower - error) / drop)).next_down();
                    }
                }
                if axial_boxes {
                    spin * (1. + axis.length_squared()) * 0.5
                } else {
                    spin_a * transverse_a + spin_b * transverse_b
                }
            } else {
                spin * (1. + axis.length_squared()) * 0.5
            };
            if unresolved {
                break;
            }
            let speed = projected - motion.dot(axis);
            if speed <= 0. || time >= end || lower > (end - time) * speed + EPS as f64 {
                return separating;
            }
            let next = min_f64((time + max_f64(lower / speed, chord_step)).next_down(), end);
            if next <= time {
                break;
            }
            time = next;
        }
        last
    }
}

#[cfg(test)]
mod tests;
