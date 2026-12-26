use super::{
    rounded_box::LinearRoundedBoxSweep3d,
    types::{ShapeCastHit3d, ShapeCastStatus, cmp_cast_hit_3d},
};
use crate::{
    BackFaceMode, FeatureId3d, Shape3d, ShapeQueryOptions3d,
    gjk::{ConvexSupport3d, InflatedSupport, cast_core, convex},
    manifold::{collide_shapes_3d_with_options, triangle_patch_with_options},
    precision::{Vector64, rotate, wide},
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
            if let Some(hit) = self.advance(&f.vertices, None, Some(f), bf_mode) {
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
            Shape3d::TriMesh(m) => m.visit_packets(self.bounds(), mode, false, None, face),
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
                    && let Some(hit) = self.advance(&target, Some(b), None, bf_mode)
                {
                    emit(hit);
                }
            }
            _ => {
                if let Some(target) = convex(b, mode)
                    && let Some(hit) = self.advance(&target, Some(b), None, bf_mode)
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
    pub(super) fn bounds(&self) -> Aabb3 {
        if self.target_angular != Vec3::ZERO {
            // A rotating target can expose any of its faces to this path.
            let r = Vec3::splat(self.target_radius + self.target_arm.length());
            return Aabb3::new(-r, r);
        }
        let q = self.target.q.conjugate();
        let start = wide(self.start.p)
            .sub(self.target_position)
            .sub(wide(self.arm));
        let end = start.add(wide(self.d).scale(self.end as f64));
        let extra = Vec3::splat(self.options.extra_convex_radius);
        let bounds = if self.angular == Vec3::ZERO {
            let b = self.shape.compute_aabb(Transform3 {
                p: Vec3::ZERO,
                q: q * self.start.q,
            });
            Aabb3::new(b.min - extra, b.max + extra)
        } else {
            let e = Vec3::splat(self.radius);
            Aabb3::new(-e, e)
        };
        let mut swept = Aabb3::EMPTY;
        for v in [start, end] {
            let center = crate::precision::rotate(q, v);
            let scale = v.x.abs() + v.y.abs() + v.z.abs() + self.radius as f64;
            let pad = EPS as f64 + 16. * f32::EPSILON as f64 * scale;
            let e = DVec3::new(pad, pad, pad);
            swept = swept.union(crate::precision::outward(
                center.add(wide(bounds.min)).sub(e),
                center.add(wide(bounds.max)).add(e),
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
        if let Some(h) = self.advance(&f.vertices, None, Some(f), back_face_mode)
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
            if !x.narrow().is_finite() || !y.narrow().is_finite() {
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
                witness_query: x.narrow(),
                witness_target: y.narrow(),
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
    pub(super) fn advance(
        &self,
        b: &dyn ConvexSupport3d,
        solid: Option<&Shape3d>,
        face: Option<SurfaceTriangle>,
        back_face_mode: BackFaceMode,
    ) -> Option<ShapeCastHit3d> {
        if let Some(f) = face {
            if !f.normal.is_finite() || f.normal == Vec3::ZERO {
                return None;
            }
            // Use the same geometric validity criterion for both windings.
            // Back-face culling is a directional test, independent of area.
            let area2 = crate::trimesh::area_vector(f.vertices).norm2();
            if !area2.is_finite() || area2 == 0. {
                return None;
            }
        }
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
        let offset = self.target_position.sub(start);
        let end = self.end as f64;
        let mut time = 0.0_f64;
        let mut last = None;
        for _ in 0..self.iterations {
            let mut shift = motion.scale(time);
            let mut arm = self.arm;
            let mut qa = Transform3 {
                p: Vec3::ZERO,
                ..self.start
            };
            if angle > 0. && time > 0. {
                let dq = Quat::from_axis_angle(
                    self.angular.normalize_or_zero(),
                    (angle as f64 * time) as f32,
                );
                qa.q = (dq * qa.q).normalize();
                arm = dq.rotate(self.arm);
                shift = shift.add(wide(arm).sub(wide(self.arm)));
            }
            let mut relative = offset.sub(shift);
            let mut target_q = self.target.q;
            if target_angle > 0. && time > 0. {
                let dq = Quat::from_axis_angle(
                    self.target_angular.normalize_or_zero(),
                    (target_angle as f64 * time) as f32,
                );
                relative =
                    relative.add(wide(dq.rotate(self.target_arm)).sub(wide(self.target_arm)));
                target_q = (dq * target_q).normalize();
            }
            let origin = start.add(shift);
            let tb = Transform3 {
                p: relative.narrow(),
                q: target_q,
            };
            // Keep the moving origins separate from the rotated support points.
            let plane = |n: Vec3| {
                let axis = wide(n);
                let near = wide(qa.q.rotate(a.support(qa.q.inv_rotate(-n))));
                let far = wide(tb.q.rotate(b.support(tb.q.inv_rotate(n))));
                let len = (1. + axis.norm2()) * 0.5;
                let lower = near.sub(far).sub(relative).dot(axis)
                    - (a.radius() as f64 + b.radius() as f64) * len;
                (lower, near.narrow(), far.add(relative).narrow())
            };
            let (delta, core_a, core_b) = cast_core(&a, qa, b, tb)?;
            let mut gap = delta.length() - a.radius() - b.radius();
            if !gap.is_finite() {
                return None;
            }
            let mut n = unit_or(delta, unit_or(qa.p - tb.p, Vec3::Y));
            let mut x = core_a - n * a.radius();
            let mut y = core_b + n * b.radius();
            let mut feature = FeatureId3d::new(8, 0, 0, false);
            let mut unresolved = false;
            if gap <= EPS * 4. {
                let m = if let Some(f) = face {
                    triangle_patch_with_options(
                        self.shape,
                        qa,
                        f,
                        tb,
                        EPS * 4.,
                        self.mode,
                        back_face_mode,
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
                } else if face.is_some() {
                    return None;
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
            if back && back_face_mode == BackFaceMode::IgnoreBackFaces {
                return None;
            }
            let surface = face.map_or(n, |f| {
                let r = tb.q.rotate(f.normal);
                if back { -r } else { r }
            });
            let status = if unresolved
                || gap > EPS * 4.
                || (time == 0.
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
                precise_witnesses: [origin.add(wide(x)), origin.add(wide(y))],
                witness_query: origin.add(wide(x)).narrow(),
                witness_target: origin.add(wide(y)).narrow(),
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
            let lower = plane(n).0;
            if unresolved || lower <= 0. {
                break;
            }
            let speed = spin * (1. + wide(n).norm2()) * 0.5 - motion.dot(wide(n));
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
