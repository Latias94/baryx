use super::{
    rounded_box::LinearRoundedBoxSweep3d,
    types::{ShapeCastHit3d, ShapeCastStatus, cmp_cast_hit_3d},
};
use crate::{
    BackFaceMode, FeatureId3d, Shape3d, ShapeQueryOptions3d,
    gjk::{ConvexSupport3d, InflatedSupport, cast_core, convex},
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

// A sphere sweeps only its center. The cross product includes the exact
// perpendicular lever arm without dividing by a possibly tiny angular speed.
fn angular_speed(shape: &Shape3d, pose: Transform3, omega: Vec3, arm: Vec3, radius: f32) -> f64 {
    if let Shape3d::Sphere(s) = shape.baked() {
        wide(omega)
            .cross(wide(arm) + rotate(pose.q, wide(s.center)))
            .length()
    } else {
        wide(omega).length() * f64::from(radius)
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
        let face = |f: SurfaceTriangle| {
            if let Some(hit) = self.cast_face(f, bf_mode) {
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
                if let Some(target) = convex(b, mode)
                    && let Some(hit) = self.advance(&target, Some(b), None, bf_mode, None)
                {
                    emit(hit)
                }
            }
        }
    }
}

const EPS: f32 = 2.0e-6;
pub(super) struct Motion<'a> {
    shape: &'a Shape3d,
    start: Transform3,
    d: Vec3,
    angular: Vec3,
    target: Transform3,
    pub(super) target_position: DVec3,
    pub(super) target_arm: Vec3,
    pub(super) target_angular: Vec3,
    pub(super) target_radius: f32,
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
            shape,
            start,
            d,
            angular,
            target,
            target_position: wide(target.p),
            target_arm: Vec3::ZERO,
            target_angular: Vec3::ZERO,
            target_radius: 0.,
            end,
            iterations: iterations.min(4096),
            mode,
            radius,
            arm: Vec3::ZERO,
            options,
        })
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
            let pad = sagitta + EPS as f64 + 16. * f32::EPSILON as f64 * scale;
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
        let initial_n = unit_or(self.target.q.rotate(h.normal), Vec3::Y);
        let angle = self.angular.length();
        let target_angle = self.target_angular.length();
        let motion = wide(self.d);
        // In the target pivot frame the arm and plane normal co-rotate, so
        // their dot product is invariant even when the plane origin moves.
        let pivot = self.target_position - wide(self.target_arm);
        let offset = f64::from(h.offset) + wide(self.target_arm).dot(wide(initial_n));
        let spin = angular_speed(self.shape, self.start, self.angular, self.arm, self.radius);
        let speed = if target_angle == 0.0 {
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
            let dq = if angle == 0. {
                Quat::IDENTITY
            } else {
                Quat::from_axis_angle(self.angular.normalize_or_zero(), (angle as f64 * t) as f32)
            };
            let n = if target_angle > 0.0 && t > 0.0 {
                let rot = Quat::from_axis_angle(
                    self.target_angular.normalize_or_zero(),
                    (f64::from(target_angle) * t) as f32,
                );
                unit_or(rot.rotate(initial_n), initial_n)
            } else {
                initial_n
            };
            let q = dq * self.start.q;
            let arm = dq.rotate(self.arm);
            let v = q.rotate(shape.support(q.inv_rotate(-n))) - n * shape.radius();
            let mut x = wide(self.start.p) + motion * t + wide(arm - self.arm) + wide(v);
            let mut gap = (x - pivot).dot(wide(n)) - offset;
            if target_angle == 0. && (spin == 0. || self.angular.cross(n) == Vec3::ZERO) && gap > 0.
            {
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
                    x += wide(rotation.rotate(arm + v) - (arm + v));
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
            // A rotating support can switch to another point on a tied face
            // before the selected witness moves away. Keep the cast
            // conservative whenever angular motion is present. The plane
            // advancement above supplies the finite closing bound.
            } else if t == 0. && angle == 0. && target_angle == 0. && n.dot(self.d) > 0. {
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
    // Intersect the time slabs of all 13 Minkowski face normals. The padded
    // interval is only for rejection near a grazing tie, never for an early TOI.
    fn linear_box_time(&self, half: Vec3, tri: [DVec3; 3]) -> Option<f64> {
        let axes = [Vec3::X, Vec3::Y, Vec3::Z].map(|v| rotate(self.start.q, wide(v)));
        let edges = [tri[1] - tri[0], tri[2] - tri[1], tri[0] - tri[2]];
        let end = f64::from(self.end);
        let (mut enter, mut exit) = (0., end);
        let (mut padded_enter, mut padded_exit) = (0., end);
        let velocity = wide(self.d);
        let mut clip = |n: DVec3| {
            let [x, y, z] = tri.map(|v| v.dot(n));
            let r = axes[0].dot(n).abs() * f64::from(half.x)
                + axes[1].dot(n).abs() * f64::from(half.y)
                + axes[2].dot(n).abs() * f64::from(half.z);
            let lo = min_f64(x, min_f64(y, z)) - r;
            let hi = max_f64(x, max_f64(y, z)) + r;
            let speed = velocity.dot(n);
            let pad = f64::from(EPS) * (n.x.abs() + n.y.abs() + n.z.abs());
            if speed == 0. {
                return lo <= pad && hi >= -pad;
            }
            let (a, b) = if speed > 0. { (lo, hi) } else { (-hi, -lo) };
            let s = speed.abs();
            enter = max_f64(enter, a / s);
            exit = min_f64(exit, b / s);
            padded_enter = max_f64(padded_enter, (a - pad) / s);
            padded_exit = min_f64(padded_exit, (b + pad) / s);
            padded_enter <= padded_exit
        };
        if !clip(edges[0].cross(edges[1])) {
            return None;
        }
        for axis in axes {
            if !clip(axis) {
                return None;
            }
        }
        for edge in edges {
            for axis in axes {
                if !clip(axis.cross(edge)) {
                    return None;
                }
            }
        }
        Some(if enter <= exit {
            enter
        } else {
            min_f64(enter, padded_exit)
        })
    }

    // Project the entire box on a fixed world axis, including pivot motion.
    // Keep the origin in f64, as in the support-plane advancement below.
    fn box_span(&self, half: Vec3, n: DVec3, t: f64, pose: (Quat, Vec3)) -> (f64, f64) {
        let (q, arm) = pose;
        let a = rotate(q.conjugate(), n);
        let mut r = a.x.abs() * f64::from(half.x)
            + a.y.abs() * f64::from(half.y)
            + a.z.abs() * f64::from(half.z);
        if self.options.extra_convex_radius > 0. {
            r += f64::from(self.options.extra_convex_radius) * n.length();
        }
        let center = (wide(self.d) * t + (wide(arm) - wide(self.arm))).dot(n);
        (center - r, center + r)
    }

    fn box_arc_clear(&self, half: Vec3, tri: [DVec3; 3], normal: Vec3) -> bool {
        let angle = self.angular.length();
        if angle == 0. {
            return false;
        }
        let end = f64::from(self.end);
        let last = self.rotation_at(angle, end);
        let first = (self.start.q, self.arm);
        let omega = wide(self.angular);
        let phi = f64::from(angle) * end;
        let radius = f64::from(self.radius);
        let clear = |axis: Vec3| {
            let n = wide(axis);
            let [x, y, z] = tri.map(|v| v.dot(n));
            let lo = min_f64(x, min_f64(y, z));
            let hi = max_f64(x, max_f64(y, z));
            let (a, b) = self.box_span(half, n, 0., first);
            if a <= hi && b >= lo {
                return false;
            }
            let (c, d) = self.box_span(half, n, end, last);
            let gap = max_f64(min_f64(a, c) - hi, lo - max_f64(b, d));
            if gap <= f64::from(EPS) {
                return false;
            }
            let transverse = omega.cross(n).length() / omega.length();
            let sag = phi * phi * 0.125 * transverse * radius;
            gap > sag + f64::from(EPS) + 16. * f64::from(f32::EPSILON) * (radius + 1.)
        };
        let clear_faces = |q: Quat| {
            [Vec3::X, Vec3::Y, Vec3::Z]
                .into_iter()
                .any(|v| clear(q.rotate(v)))
        };
        clear(self.target.q.rotate(normal))
            || clear_faces(first.0)
            || clear_faces(last.0)
            || clear_faces(self.rotation_at(angle, end * 0.5).0)
    }

    // A lower bound for every material point is also one for the minimum
    // support, even when the minimizing corner switches. On a subinterval
    // the chord error is at most 4*sag*s*(1-s), s in [0,1]. The linear
    // envelope 4*sag*s gives a safe prefix even on the first uncertain arc.
    fn box_safe_until(&self, half: Vec3, tri: [Vec3; 3], n: DVec3, time: f64, angle: f32) -> f64 {
        let offset = self.target_position - wide(self.start.p);
        let [x, y, z] = tri.map(|p| (offset + rotate(self.target.q, wide(p))).dot(n));
        let far = max_f64(x, max_f64(y, z));
        let radius = f64::from(self.radius);
        let error = 16. * f64::from(f32::EPSILON) * (radius + 1.);
        let gap = |t| self.box_span(half, n, t, self.rotation_at(angle, t)).0 - far - error;
        let mut left = time;
        let mut start_gap = gap(left);
        if start_gap <= 0. {
            return time;
        }
        let omega = wide(self.angular);
        let end = f64::from(self.end);
        let phi = f64::from(angle) * (end - time);
        let mut sag = phi * phi * 0.125 * radius * omega.cross(n).length() / omega.length();
        let mut pieces = 1;
        // If curvature can consume most of the initial gap, the midpoint
        // may be much closer than either endpoint. Resolve it in this sample.
        let threshold = if start_gap <= 2. * sag {
            f64::from(EPS * 4.)
        } else {
            start_gap
        };
        while pieces < 16 && sag > threshold {
            pieces *= 2;
            sag *= 0.25;
        }
        for i in 1..=pieces {
            let right = if i == pieces {
                end
            } else {
                time + (end - time) * (f64::from(i) / f64::from(pieces))
            };
            let end_gap = gap(right);
            if min_f64(start_gap, end_gap) <= sag {
                let drop = start_gap - end_gap + 4. * sag;
                if drop >= start_gap {
                    return max_f64(
                        left,
                        (left + (right - left) * (start_gap / drop)).next_down(),
                    );
                }
            }
            left = right;
            start_gap = end_gap;
        }
        end
    }

    pub(super) fn cast_face(
        &self,
        f: SurfaceTriangle,
        back_face_mode: BackFaceMode,
    ) -> Option<ShapeCastHit3d> {
        if !f.normal.is_finite() || f.normal == Vec3::ZERO {
            return None;
        }
        // Use the same geometric validity criterion for both windings.
        // Back-face culling is a directional test, independent of area.
        let area2 = crate::trimesh::area_vector(f.vertices).length_squared();
        if !area2.is_finite() || area2 == 0. {
            return None;
        }
        let mut linear_toi = None;
        if let Shape3d::Box(cube) = self.shape
            && self.target_angular == Vec3::ZERO
        {
            let offset = self.target_position - wide(self.start.p);
            let tri = f.vertices.map(|v| offset + rotate(self.target.q, wide(v)));
            if self.angular == Vec3::ZERO && self.options.extra_convex_radius == 0. {
                linear_toi = Some(self.linear_box_time(cube.half_extents, tri)?);
            } else if self.angular != Vec3::ZERO
                && self.box_arc_clear(cube.half_extents, tri, f.normal)
            {
                return None;
            }
        }
        self.advance(&f.vertices, None, Some(f), back_face_mode, linear_toi)
    }

    pub(super) fn advance(
        &self,
        b: &dyn ConvexSupport3d,
        solid: Option<&Shape3d>,
        face: Option<SurfaceTriangle>,
        back_face_mode: BackFaceMode,
        linear_toi: Option<f64>,
    ) -> Option<ShapeCastHit3d> {
        let a = InflatedSupport {
            inner: convex(self.shape, self.mode)?,
            extra: self.options.extra_convex_radius,
        };
        let angle = self.angular.length();
        let target_angle = self.target_angular.length();
        let spin = angular_speed(self.shape, self.start, self.angular, self.arm, self.radius)
            + solid.map_or(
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
        let motion = wide(self.d);
        let start = wide(self.start.p);
        let offset = self.target_position - start;
        let end = self.end as f64;
        let mut time = linear_toi.unwrap_or(0.);
        let mut last = None;
        // Preserve the last-safe-pose contract of axial box-on-box casts.
        // A spin about the translation axis can change the tied face witnesses
        // without changing their height. Keep the original step budget for
        // these casts, while still rejecting provably separated intervals.
        let axial_boxes = matches!(self.shape, Shape3d::Box(_))
            && matches!(solid, Some(Shape3d::Box(_)))
            && self.d != Vec3::ZERO
            && wide(self.angular).cross(motion) == DVec3::ZERO;
        let mut endpoint = None;
        let mut passing_back = false;
        'advance: for _ in 0..self.iterations {
            let (q, arm) = self.rotation_at(angle, time);
            let qa = Transform3 { p: Vec3::ZERO, q };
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
            let origin = start + shift;
            let tb = Transform3 {
                p: narrow(relative),
                q: target_q,
            };
            // Keep the moving origins separate from the rotated support points.
            let support_plane = |n: Vec3, q: Quat, relative: DVec3| {
                let axis = wide(n);
                let near = wide(q.rotate(a.support(q.inv_rotate(-n))));
                let far = wide(tb.q.rotate(b.support(tb.q.inv_rotate(n))));
                let len = (1. + axis.length_squared()) * 0.5;
                let lower = ((near - far) - relative).dot(axis)
                    - (a.radius() as f64 + b.radius() as f64) * len;
                (lower, narrow(near), narrow(far + relative))
            };
            let plane = |n| support_plane(n, qa.q, relative);
            // SAT already found the first common instant. Go straight to the
            // shared contact patch for feature IDs, seam filtering and witnesses.
            let (delta, core_a, core_b) = if linear_toi.is_some() {
                (Vec3::ZERO, Vec3::ZERO, Vec3::ZERO)
            } else {
                cast_core(&a, qa, b, tb)?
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
                let speed =
                    |anchor| (-m.normal).dot(self.d + self.angular.cross(arm + world(qa, anchor)));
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
                            .then_with(|| {
                                speed(p.local_anchor_a).total_cmp(&speed(q.local_anchor_a))
                            })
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
                        let epa_m = crate::gjk::collide_convex_gjk_epa(&a, qa, b, tb, f32::MAX);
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
            let status = if unresolved
                || gap > EPS * 4.
                || (linear_toi.is_none()
                    && time == 0.
                    && gap > 8. * f32::EPSILON
                    && angle == 0.
                    && self.d != Vec3::ZERO
                    && plane(n).0 > 0.)
            {
                ShapeCastStatus::IterationCap
            } else if time == 0. && gap < 0. {
                ShapeCastStatus::InitialOverlap
            } else if angle == 0. && target_angle == 0. && self.d == Vec3::ZERO {
                ShapeCastStatus::ZeroMotion
            } else if time == 0.
                && n.dot(
                    self.d + self.angular.cross(arm + x)
                        - self.target_angular.cross(y - tb.p + self.target_arm),
                ) > 0.
            {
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
            if status != ShapeCastStatus::IterationCap {
                return Some(hit);
            }
            last = Some(hit);
            if let (Shape3d::Box(cube), Some(f)) = (self.shape, face)
                && angle > 0.
                && self.target_angular == Vec3::ZERO
                && time < end
            {
                // Near tangency the simplex direction can be noisy. Try the
                // geometric face first, then the actual witness direction.
                let normal = tb.q.rotate(f.normal);
                let normal = if n.dot(normal) < 0. { -normal } else { normal };
                for dir in [normal, n] {
                    let safe =
                        self.box_safe_until(cube.half_extents, f.vertices, wide(dir), time, angle);
                    if safe >= end {
                        return None;
                    }
                    if safe > time {
                        time = safe;
                        continue 'advance;
                    }
                }
            }
            let lower = plane(n).0;
            if lower <= 0. {
                break;
            }
            let axis = wide(n);
            let projected = if target_angle == 0. && angle > 0. {
                let omega = wide(self.angular);
                let transverse = omega.cross(axis).length() / omega.length();
                // Fix n for the whole interval. Both endpoint support minima
                // bound every point, even if the minimizing support switches.
                let (q_end, relative_end) = *endpoint.get_or_insert_with(|| {
                    let (q, arm) = self.rotation_at(angle, end);
                    let shift = motion * end + (wide(arm) - wide(self.arm));
                    (q, offset - shift)
                });
                let lower_end = support_plane(n, q_end, relative_end).0;
                let phi = f64::from(angle) * (end - time);
                let radius = f64::from(self.radius) + f64::from(self.arm.length());
                let sagitta = phi * phi * 0.125 * radius * min_f64(transverse, 1.)
                    + 16. * f64::from(f32::EPSILON) * (radius + 1.);
                if min_f64(lower, lower_end) - sagitta > f64::from(EPS) {
                    return None;
                }
                if axial_boxes {
                    spin * (1. + axis.length_squared()) * 0.5
                } else {
                    spin * transverse
                }
            } else {
                spin * (1. + axis.length_squared()) * 0.5
            };
            if unresolved {
                break;
            }
            let speed = projected - motion.dot(axis);
            if speed <= 0. || time >= end || lower > (end - time) * speed + EPS as f64 {
                return None;
            }
            let next = min_f64((time + lower / speed).next_down(), end);
            if next <= time {
                break;
            }
            time = next;
        }
        last
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{Box3d, Sphere3d};

    #[test]
    fn short_arc_separation_is_certified_in_one_iteration() {
        let shape = Shape3d::Box(Box3d::try_new(Vec3::new(0.18, 0.65, 0.18)).unwrap());
        let ground = Shape3d::Box(Box3d::try_new(Vec3::new(2., 0.1, 2.)).unwrap());
        let cast = Motion::new(
            &shape,
            Transform3 {
                p: Vec3::Y * 0.754,
                ..Transform3::IDENTITY
            },
            Vec3::ZERO,
            Vec3::Z * 0.01,
            Transform3::IDENTITY,
            1.,
            1,
            SimdMode::Scalar4,
        )
        .unwrap();
        let bounds = cast.bounds();
        assert!(bounds.min.y > 0.1 && bounds.max.x < 0.19);
        cast.visit(&ground, |hit| panic!("separated arc returned {hit:?}"));
    }

    #[test]
    fn eccentric_arc_keeps_interior_hits_with_clear_endpoints() {
        let shape = Shape3d::Sphere(Sphere3d::try_new(0.1).unwrap());
        let arm = Quat::from_axis_angle(Vec3::Z, -0.6).rotate(-Vec3::Y);
        let mut cast = Motion::new(
            &shape,
            Transform3 {
                p: Vec3::Y * 1.04 + arm,
                ..Transform3::IDENTITY
            },
            Vec3::ZERO,
            Vec3::Z * 1.2,
            Transform3::IDENTITY,
            1.,
            128,
            SimdMode::Scalar4,
        )
        .unwrap();
        cast.arm = arm;
        cast.radius += arm.length();
        assert!(cast.bounds().min.y <= -0.06);
        let ground = Shape3d::Box(Box3d::try_new(Vec3::new(2., 0.01, 2.)).unwrap());
        let mut result = None;
        cast.visit(&ground, |hit| result = Some(hit));
        let hit = result.unwrap();
        assert_eq!(hit.status, ShapeCastStatus::Hit);
        assert!(hit.fraction > 0. && hit.fraction < 0.5);
    }
}
