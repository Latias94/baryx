//! Bounded conservative advancement, geometric projections and moving-query contacts.

mod motion;
mod planes;
mod project;
mod rounded_box;
mod types;

#[cfg(test)]
mod tests;

pub use planes::{ConstraintPlane3d, InternalEdgeRemovingCollector3d, solve_planes_3d};
pub use project::{
    distance_to_point_3d, project_point_3d, project_point_bounded_3d, try_project_point_3d,
};
pub(crate) use project::{project_convex_local, project_precise};
pub use rounded_box::LinearRoundedBoxSweep3d;
pub use types::{PointProjection3d, ShapeCastHit3d, ShapeCastStatus, cmp_cast_hit_3d};

/// Dimension-qualified status for 3D shape casts.
pub type ShapeCastStatus3d = ShapeCastStatus;

use motion::Motion;

/// Fixed-capacity neighborhood shared by a static mesh cast and its seam probes.
#[derive(Default)]
pub struct MeshSweepContext {
    candidates: crate::trimesh::MeshCandidateCache3d,
}
impl MeshSweepContext {
    /// Cast about the query pivot and retain the packet order for follow-up probes.
    #[allow(clippy::too_many_arguments)]
    pub fn visit(
        &mut self,
        a: &Shape3d,
        start: Transform3,
        d: Vec3,
        angular: Vec3,
        arm: Vec3,
        mesh: &crate::TriMesh3d,
        target: Transform3,
        end: f32,
        options: ShapeQueryOptions3d,
        mode: SimdMode,
        emit: impl FnMut(ShapeCastHit3d, Option<&mut crate::trimesh::MeshCandidateCache3d>),
    ) {
        self.visit_filtered(
            a, start, d, angular, arm, mesh, target, end, options, mode, false, emit,
        );
    }

    /// Cast about the query pivot with an incumbent early-exit `cutoff <= end`
    /// while preserving the fixed motion interval `end` for subdivision and chord bounds.
    #[doc(hidden)]
    #[allow(clippy::too_many_arguments)]
    pub fn visit_with_cutoff(
        &mut self,
        a: &Shape3d,
        start: Transform3,
        d: Vec3,
        angular: Vec3,
        arm: Vec3,
        mesh: &crate::TriMesh3d,
        target: Transform3,
        end: f32,
        cutoff: f32,
        options: ShapeQueryOptions3d,
        mode: SimdMode,
        emit: impl FnMut(ShapeCastHit3d, Option<&mut crate::trimesh::MeshCandidateCache3d>),
    ) {
        self.visit_filtered_with_cutoff(
            a, start, d, angular, arm, mesh, target, end, cutoff, options, mode, false, emit,
        );
    }

    /// Batch unordered closest-hit searches across all convex shapes by the
    /// exact prefilter lower bound used by advancement. The caller supplies its
    /// initial `cutoff` and returns the updated accepted cutoff in segment time.
    /// Keep the original interval `end` for every cast so subdivision, chord
    /// steps and witnesses remain identical while terminating advancement as
    /// soon as time exceeds the accepted cutoff.
    #[doc(hidden)]
    #[allow(clippy::too_many_arguments)]
    pub fn visit_closest(
        &mut self,
        a: &Shape3d,
        start: Transform3,
        d: Vec3,
        angular: Vec3,
        arm: Vec3,
        mesh: &crate::TriMesh3d,
        target: Transform3,
        end: f32,
        cutoff: f32,
        mode: SimdMode,
        mut emit: impl FnMut(ShapeCastHit3d, Option<&mut crate::trimesh::MeshCandidateCache3d>) -> f32,
    ) {
        if !cutoff.is_finite() || cutoff < 0.0 {
            return;
        }
        let Some(mut motion) = Motion::new(a, start, d, angular, target, end, 128, mode) else {
            return;
        };
        let mut limit = baryx_foundation::math::min_f32(end, cutoff);
        motion.cutoff = limit;
        if angular != Vec3::ZERO {
            motion.arm = arm;
            motion.radius += arm.length();
        }
        if !motion.radius.is_finite() {
            return;
        }
        motion.mesh = Some(mesh);
        let side = mesh.back_face_mode();
        let mut planes = motion::ArcFaceCache::default();
        let mut pending = [(0., 0u32, false); 32];
        let mut count = 0;
        let mut flush =
            |batch: &mut [(f64, u32, bool)],
             limit: &mut f32,
             mut cache: Option<&mut crate::trimesh::MeshCandidateCache3d>| {
                batch.sort_unstable_by(|a, b| a.0.total_cmp(&b.0).then(a.1.cmp(&b.1)));
                for &(time, id, interior) in batch.iter() {
                    let lower = baryx_foundation::math::narrow_down_f32(time);
                    if baryx_foundation::math::flush_subnormal_f32(lower) > *limit {
                        break;
                    }
                    let face = mesh.surface_face(id);
                    if let Some(hit) =
                        motion.advance_face_bounded(face, side, Some((time, interior)), *limit)
                    {
                        *limit = baryx_foundation::math::min_f32(
                            *limit,
                            emit(hit, cache.as_deref_mut()),
                        );
                    }
                }
            };
        mesh.visit_packets(
            motion.bounds(),
            mode,
            true,
            Some(&mut self.candidates),
            |face| {
                if let Some(seed) = motion.face_start(face, side, &mut planes, false) {
                    let (time, interior) = seed.unwrap_or((0., false));
                    let lower = baryx_foundation::math::narrow_down_f32(time);
                    if baryx_foundation::math::flush_subnormal_f32(lower) > limit {
                        return;
                    }
                    if count == pending.len() {
                        flush(&mut pending, &mut limit, None);
                        count = 0;
                    }
                    pending[count] = (time, face.tri_idx, interior);
                    count += 1;
                }
            },
        );
        flush(
            &mut pending[..count],
            &mut limit,
            Some(&mut self.candidates),
        );
    }

    /// As in [Self::visit], with optional suppression of certified initial
    /// penetration for a solver that has already budgeted that overlap.
    #[allow(clippy::too_many_arguments)]
    pub fn visit_filtered(
        &mut self,
        a: &Shape3d,
        start: Transform3,
        d: Vec3,
        angular: Vec3,
        arm: Vec3,
        mesh: &crate::TriMesh3d,
        target: Transform3,
        end: f32,
        options: ShapeQueryOptions3d,
        mode: SimdMode,
        ignore_initial_penetration: bool,
        emit: impl FnMut(ShapeCastHit3d, Option<&mut crate::trimesh::MeshCandidateCache3d>),
    ) {
        self.visit_filtered_with_cutoff(
            a,
            start,
            d,
            angular,
            arm,
            mesh,
            target,
            end,
            end,
            options,
            mode,
            ignore_initial_penetration,
            emit,
        );
    }

    #[allow(clippy::too_many_arguments)]
    fn visit_filtered_with_cutoff(
        &mut self,
        a: &Shape3d,
        start: Transform3,
        d: Vec3,
        angular: Vec3,
        arm: Vec3,
        mesh: &crate::TriMesh3d,
        target: Transform3,
        end: f32,
        cutoff: f32,
        options: ShapeQueryOptions3d,
        mode: SimdMode,
        ignore_initial_penetration: bool,
        mut emit: impl FnMut(ShapeCastHit3d, Option<&mut crate::trimesh::MeshCandidateCache3d>),
    ) {
        if !cutoff.is_finite() || cutoff < 0.0 {
            return;
        }
        let Some(mut motion) =
            Motion::new_with_options(a, start, d, angular, target, end, 128, options, mode)
        else {
            return;
        };
        motion.cutoff = baryx_foundation::math::min_f32(end, cutoff);
        if angular != Vec3::ZERO {
            motion.arm = arm;
            motion.radius += arm.length();
        }
        if !motion.radius.is_finite() {
            return;
        }
        motion.mesh = Some(mesh);
        let side = options
            .back_face_mode
            .unwrap_or_else(|| mesh.back_face_mode());
        // Defer only the small common case until the traversal certificate is
        // complete. On overflow stream the prefix and remainder in visit order.
        let mut pending = [None; 8];
        let mut count = 0;
        let mut planes = motion::ArcFaceCache::default();
        mesh.visit_packets(
            motion.bounds(),
            mode,
            true,
            Some(&mut self.candidates),
            |face| {
                if let Some(hit) =
                    motion.cast_mesh_face(face, side, &mut planes, ignore_initial_penetration)
                {
                    if let Some(slot) = pending.get_mut(count) {
                        *slot = Some(hit);
                    } else {
                        if count == pending.len() {
                            for saved in pending.iter().flatten() {
                                emit(*saved, None);
                            }
                        }
                        emit(hit, None);
                    }
                    count += 1;
                }
            },
        );
        if count <= pending.len() {
            for hit in pending.into_iter().flatten() {
                emit(hit, Some(&mut self.candidates));
            }
        }
    }
}

use crate::{
    BackFaceMode, HeightField3d, Manifold3d, Shape3d, ShapeQueryOptions3d,
    manifold::collide_shapes_3d, precision::narrow,
};
use baryx_foundation::{
    math::{DVec3, Quat, Transform3, Vec3},
    simd::SimdMode,
};

/// Deepest predictive patch with the standard manifold orientation (A to B).
pub fn collide_shape_3d(
    a: &Shape3d,
    ta: Transform3,
    b: &Shape3d,
    tb: Transform3,
    margin: f32,
    mode: SimdMode,
) -> Manifold3d {
    collide_shapes_3d(a, ta, b, tb, margin, mode)
}
/// Tests for penetrating or touching surfaces, including convex versus mesh.
pub fn overlap_shape_3d(
    a: &Shape3d,
    ta: Transform3,
    b: &Shape3d,
    tb: Transform3,
    mode: SimdMode,
) -> bool {
    collide_shapes_3d(a, ta, b, tb, 0., mode).point_count != 0
}
/// Linear convex cast against a solid or a two-sided mesh. Time is a fraction,
/// independent of displacement length. Static meshes cannot be moving queries.
pub fn cast_shape_3d(
    a: &Shape3d,
    ta: Transform3,
    d: Vec3,
    b: &Shape3d,
    tb: Transform3,
    max_fraction: f32,
    mode: SimdMode,
) -> Option<ShapeCastHit3d> {
    cast_shape_nonlinear_3d(a, ta, d, Vec3::ZERO, b, tb, max_fraction, 64, mode)
}
/// Cast with a world-space rotation vector in radians about the moving local origin.
/// Each step uses a support-plane lower bound and the maximum angular point speed.
#[allow(clippy::too_many_arguments)]
pub fn cast_shape_nonlinear_3d(
    a: &Shape3d,
    ta: Transform3,
    d: Vec3,
    angular: Vec3,
    b: &Shape3d,
    tb: Transform3,
    max_fraction: f32,
    max_iterations: u32,
    mode: SimdMode,
) -> Option<ShapeCastHit3d> {
    let mut best = None;
    visit_cast_hits_3d(
        a,
        ta,
        d,
        angular,
        b,
        tb,
        max_fraction,
        max_iterations,
        mode,
        |hit| {
            if best
                .as_ref()
                .is_none_or(|old| cmp_cast_hit_3d(&hit, old).is_lt())
            {
                best = Some(hit);
            }
        },
    );
    best
}
/// Linear convex cast against a solid or a triangle surface honoring `options`.
#[allow(clippy::too_many_arguments)]
pub fn cast_shape_3d_with_options(
    a: &Shape3d,
    ta: Transform3,
    d: Vec3,
    b: &Shape3d,
    tb: Transform3,
    max_fraction: f32,
    options: ShapeQueryOptions3d,
    mode: SimdMode,
) -> Option<ShapeCastHit3d> {
    let mut best = None;
    visit_cast_hits_3d_with_options(
        a,
        ta,
        d,
        Vec3::ZERO,
        b,
        tb,
        max_fraction,
        64,
        options,
        mode,
        |hit| {
            if best
                .as_ref()
                .is_none_or(|old| cmp_cast_hit_3d(&hit, old).is_lt())
            {
                best = Some(hit);
            }
        },
    );
    best
}
/// Visit every candidate primitive so rejecting one triangle cannot hide its neighbors.
#[allow(clippy::too_many_arguments)]
pub fn visit_cast_hits_3d(
    a: &Shape3d,
    ta: Transform3,
    d: Vec3,
    angular: Vec3,
    b: &Shape3d,
    tb: Transform3,
    max_fraction: f32,
    max_iterations: u32,
    mode: SimdMode,
    emit: impl FnMut(ShapeCastHit3d),
) {
    visit_cast_hits_3d_with_options(
        a,
        ta,
        d,
        angular,
        b,
        tb,
        max_fraction,
        max_iterations,
        ShapeQueryOptions3d::default(),
        mode,
        emit,
    )
}
/// Visit every candidate primitive honoring `options` (`back_face_mode`, `extra_convex_radius`,
/// and `active_edge_movement_direction`).
#[allow(clippy::too_many_arguments)]
pub fn visit_cast_hits_3d_with_options(
    a: &Shape3d,
    ta: Transform3,
    d: Vec3,
    angular: Vec3,
    b: &Shape3d,
    tb: Transform3,
    max_fraction: f32,
    max_iterations: u32,
    options: ShapeQueryOptions3d,
    mode: SimdMode,
    emit: impl FnMut(ShapeCastHit3d),
) {
    visit_cast_hits_3d_with_cutoff(
        a,
        ta,
        d,
        angular,
        b,
        tb,
        max_fraction,
        max_fraction,
        max_iterations,
        options,
        mode,
        emit,
    );
}

/// Like [visit_cast_hits_3d_with_options], keeping the fixed motion interval
/// `max_fraction` for chord/subdivision invariance while terminating early once
/// time exceeds `cutoff`.
#[doc(hidden)]
#[allow(clippy::too_many_arguments)]
pub fn visit_cast_hits_3d_with_cutoff(
    a: &Shape3d,
    ta: Transform3,
    d: Vec3,
    angular: Vec3,
    b: &Shape3d,
    tb: Transform3,
    max_fraction: f32,
    cutoff: f32,
    max_iterations: u32,
    options: ShapeQueryOptions3d,
    mode: SimdMode,
    emit: impl FnMut(ShapeCastHit3d),
) {
    let b = b.baked();
    if b.validate().is_err() || !cutoff.is_finite() || cutoff < 0.0 {
        return;
    }
    let Some(mut motion) = Motion::new_with_options(
        a,
        ta,
        d,
        angular,
        tb,
        max_fraction,
        max_iterations,
        options,
        mode,
    ) else {
        return;
    };
    motion.cutoff = baryx_foundation::math::min_f32(max_fraction, cutoff);
    motion.visit(b, emit)
}
/// Sweep a compound child about a moving center of mass. The arm runs from the
/// pivot to the child's initial origin, expressed in world axes.
#[allow(clippy::too_many_arguments)]
pub fn cast_shape_about_pivot_3d(
    a: &Shape3d,
    ta: Transform3,
    d: Vec3,
    angular: Vec3,
    arm: Vec3,
    b: &Shape3d,
    tb: Transform3,
    end: f32,
    mode: SimdMode,
) -> Option<ShapeCastHit3d> {
    if angular == Vec3::ZERO {
        return cast_shape_3d(a, ta, d, b, tb, end, mode);
    }
    let mut best = None;
    visit_pivot_hits_3d(
        a,
        ta,
        d,
        angular,
        arm,
        b,
        tb,
        Vec3::ZERO,
        Vec3::ZERO,
        end,
        mode,
        |hit| {
            if best
                .as_ref()
                .is_none_or(|old| cmp_cast_hit_3d(&hit, old).is_lt())
            {
                best = Some(hit)
            }
        },
    );
    best
}

/// Linear convex cast against a triangle mesh in its own frame.
pub fn cast_shape_trimesh_3d(
    a: &Shape3d,
    ta: Transform3,
    d: Vec3,
    mesh: &crate::TriMesh3d,
    tb: Transform3,
    max_fraction: f32,
    mode: SimdMode,
) -> Option<ShapeCastHit3d> {
    let mut motion = Motion::new(a, ta, d, Vec3::ZERO, tb, max_fraction, 64, mode)?;
    motion.mesh = Some(mesh);
    let mut best = None;
    let bf = mesh.back_face_mode();
    mesh.visit_packets(motion.bounds(), mode, true, None, |f| {
        motion.test_face(f, bf, &mut best)
    });
    best
}
/// Linear convex cast against non-hole terrain triangles.
pub fn cast_shape_heightfield_3d(
    a: &Shape3d,
    ta: Transform3,
    d: Vec3,
    hf: &HeightField3d,
    tb: Transform3,
    max_fraction: f32,
    mode: SimdMode,
) -> Option<ShapeCastHit3d> {
    let motion = Motion::new(a, ta, d, Vec3::ZERO, tb, max_fraction, 64, mode)?;
    let mut best = None;
    let bf = hf.back_face_mode();
    hf.visit(motion.bounds(), mode, |f| {
        motion.test_face(f, bf, &mut best)
    });
    best
}
/// Linear convex cast against exposed voxel faces.
pub fn cast_shape_voxels_3d(
    a: &Shape3d,
    ta: Transform3,
    d: Vec3,
    grid: &crate::VoxelGrid3d,
    tb: Transform3,
    max_fraction: f32,
    mode: SimdMode,
) -> Option<ShapeCastHit3d> {
    let motion = Motion::new(a, ta, d, Vec3::ZERO, tb, max_fraction, 64, mode)?;
    let mut best = None;
    let bf = grid.back_face_mode();
    grid.visit(motion.bounds(), mode, |f| {
        motion.test_face(f, bf, &mut best)
    });
    best
}

/// Visit each primitive in a relative compound sweep. Translation is the
/// difference of COM displacements. Both arms run from COM to shape origin.
#[allow(clippy::too_many_arguments)]
pub fn visit_pivot_hits_3d(
    a: &Shape3d,
    ta: Transform3,
    d: Vec3,
    angular: Vec3,
    arm: Vec3,
    b: &Shape3d,
    tb: Transform3,
    target_angular: Vec3,
    target_arm: Vec3,
    end: f32,
    mode: SimdMode,
    emit: impl FnMut(ShapeCastHit3d),
) {
    visit_pivot_hits_3d_with_cutoff(
        a,
        ta,
        d,
        angular,
        arm,
        b,
        tb,
        target_angular,
        target_arm,
        end,
        end,
        mode,
        emit,
    );
}

/// Like [visit_pivot_hits_3d], preserving the fixed motion interval `end` for
/// chord/subdivision invariance while terminating early once time exceeds `cutoff`.
#[doc(hidden)]
#[allow(clippy::too_many_arguments)]
pub fn visit_pivot_hits_3d_with_cutoff(
    a: &Shape3d,
    ta: Transform3,
    d: Vec3,
    angular: Vec3,
    arm: Vec3,
    b: &Shape3d,
    tb: Transform3,
    target_angular: Vec3,
    target_arm: Vec3,
    end: f32,
    cutoff: f32,
    mode: SimdMode,
    emit: impl FnMut(ShapeCastHit3d),
) {
    let b = b.baked();
    if b.validate().is_err() || !cutoff.is_finite() || cutoff < 0.0 {
        return;
    }
    let Some(mut motion) = Motion::new(a, ta, d, angular, tb, end, 128, mode) else {
        return;
    };
    motion.cutoff = baryx_foundation::math::min_f32(end, cutoff);
    if angular != Vec3::ZERO {
        motion.arm = arm;
        motion.radius += arm.length();
    }
    if target_angular != Vec3::ZERO {
        motion.target_arm = target_arm;
        motion.target_angular = target_angular;
        if matches!(b, Shape3d::Empty(_)) {
            return;
        }
        if matches!(b, Shape3d::HalfSpace(_)) {
            if target_arm.is_finite()
                && target_angular.length().is_finite()
                && motion.radius.is_finite()
            {
                motion.visit(b, emit);
            }
            return;
        }
        let full_bounds = b.compute_aabb(Transform3::default());
        motion.target_full_radius = full_bounds.min.abs().max(full_bounds.max.abs()).length();
        if b.is_concave() {
            motion.target_radius = motion.target_full_radius + target_arm.length();
        } else {
            // Exact maximum perpendicular lever radius around `target_angular`
            // (eliminates triangle-inequality inflation on offset rotating walls).
            let q = tb.q.normalize();
            let u = target_angular.normalize_or_zero();
            let perp_sq = |c: Vec3| (c - u * c.dot(u)).length_squared();
            let r_sq = match b {
                Shape3d::Box(cube) => {
                    let h = cube.half_extents;
                    let ax = q.rotate(Vec3::X) * h.x;
                    let ay = q.rotate(Vec3::Y) * h.y;
                    let az = q.rotate(Vec3::Z) * h.z;
                    let mut best = 0.0f32;
                    for sx in [-1.0, 1.0] {
                        for sy in [-1.0, 1.0] {
                            for sz in [-1.0, 1.0] {
                                best = baryx_foundation::math::max_f32(
                                    best,
                                    perp_sq(target_arm + ax * sx + ay * sy + az * sz),
                                );
                            }
                        }
                    }
                    best
                }
                _ => {
                    let bounds = b.compute_aabb(Transform3 { p: target_arm, q });
                    let mut best = 0.0f32;
                    for x in [bounds.min.x, bounds.max.x] {
                        for y in [bounds.min.y, bounds.max.y] {
                            for z in [bounds.min.z, bounds.max.z] {
                                best = baryx_foundation::math::max_f32(
                                    best,
                                    perp_sq(Vec3::new(x, y, z)),
                                );
                            }
                        }
                    }
                    best
                }
            };
            let r = baryx_foundation::math::sqrt_f32(r_sq);
            motion.target_radius = r + 8.0 * f32::EPSILON * (r + 1.0);
        }
        if !(target_angular.length() * motion.target_radius).is_finite() {
            return;
        }
    }
    if motion.radius.is_finite() {
        motion.visit(b, emit);
    }
}

/// Sweep with an exact target translation in query-relative coordinates. Each
/// advancement sample subtracts the motion in double precision before GJK.
#[allow(clippy::too_many_arguments)]
pub fn visit_wide_cast_hits_3d(
    a: &Shape3d,
    ta: Transform3,
    d: Vec3,
    angular: Vec3,
    b: &Shape3d,
    target: DVec3,
    q: Quat,
    mode: SimdMode,
    emit: impl FnMut(ShapeCastHit3d),
) {
    visit_wide_cast_hits_3d_with_options(
        a,
        ta,
        d,
        angular,
        b,
        target,
        q,
        ShapeQueryOptions3d::default(),
        mode,
        emit,
    );
}
/// Like [visit_wide_cast_hits_3d], honoring `options` (`back_face_mode`, `extra_convex_radius`,
/// and `active_edge_movement_direction`).
#[allow(clippy::too_many_arguments)]
pub fn visit_wide_cast_hits_3d_with_options(
    a: &Shape3d,
    ta: Transform3,
    d: Vec3,
    angular: Vec3,
    b: &Shape3d,
    target: DVec3,
    q: Quat,
    options: ShapeQueryOptions3d,
    mode: SimdMode,
    emit: impl FnMut(ShapeCastHit3d),
) {
    let b = b.baked();
    if b.validate().is_err() {
        return;
    }
    let Some(mut motion) = Motion::new_with_options(
        a,
        ta,
        d,
        angular,
        Transform3 {
            p: narrow(target),
            q,
        },
        1.,
        64,
        options,
        mode,
    ) else {
        return;
    };
    motion.target_position = target;
    motion.visit(b, emit);
}

pub(crate) fn cast_index(
    a: &Shape3d,
    ta: Transform3,
    d: Vec3,
    index: &crate::TriangleBvh3d,
    tb: Transform3,
    end: f32,
    mode: SimdMode,
) -> Option<ShapeCastHit3d> {
    let motion = Motion::new(a, ta, d, Vec3::ZERO, tb, end, 64, mode)?;
    let mut best = None;
    index.bvh().query_aabb_with(
        motion.bounds(),
        baryx_foundation::bvh::CollisionFilter::ALL,
        mode,
        |id| {
            motion.test_face(index.face(id), BackFaceMode::DoubleSided, &mut best);
        },
    );
    best
}

// Intersect the time slabs of all 13 Minkowski face normals. The padded
// interval is only for rejection near a grazing tie, never for an early TOI.
fn linear_box_triangle_time(
    start_q: Quat,
    d: Vec3,
    end: f32,
    eps: f32,
    half: Vec3,
    tri: &motion::BoxTriangle,
) -> Option<f64> {
    use crate::precision::{rotate, wide};
    use baryx_foundation::math::{max_f64, min_f64};
    let axes = [Vec3::X, Vec3::Y, Vec3::Z].map(|v| rotate(start_q, wide(v)));
    let [a, b, c] = tri.vertices;
    let edges = [b - a, c - b, a - c];
    let end = f64::from(end);
    let (mut enter, mut exit) = (0., end);
    let (mut padded_enter, mut padded_exit) = (0., end);
    let velocity = wide(d);
    let mut clip = |n: DVec3| {
        let (min, max) = tri.project(n);
        let r = axes[0].dot(n).abs() * f64::from(half.x)
            + axes[1].dot(n).abs() * f64::from(half.y)
            + axes[2].dot(n).abs() * f64::from(half.z);
        let lo = min - r;
        let hi = max + r;
        let speed = velocity.dot(n);
        let pad = f64::from(eps) * (n.x.abs() + n.y.abs() + n.z.abs());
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

// Analytic linear sphere-vs-triangle TOI in double precision: plane slab
// early-out, face-plane intersection, then exact edge/vertex quadratics.
#[allow(clippy::too_many_arguments)]
pub(super) fn linear_sphere_triangle_time(
    start_q: Quat,
    d: Vec3,
    end: f32,
    extra: f32,
    eps: f32,
    target_q: Quat,
    sphere: crate::Sphere3d,
    tri_world: [DVec3; 3],
    normal: Vec3,
    back_face_mode: BackFaceMode,
) -> Option<f64> {
    use crate::precision::{rotate, wide};
    use baryx_foundation::math::{max_f64, min_f64};
    let c0 = rotate(start_q, wide(sphere.center));
    let tri = tri_world.map(|v| v - c0);
    let r = f64::from(sphere.radius) + f64::from(extra);
    let vel = wide(d);
    let end = f64::from(end);
    let e0 = tri[1] - tri[0];
    let e1 = tri[2] - tri[0];
    let n_raw = e0.cross(e1);
    let n_len = crate::precision::sqrt(n_raw.length_squared());
    if !n_len.is_finite() || n_len == 0.0 {
        return None;
    }
    let mut n = n_raw * (1.0 / n_len);
    let fn_w = rotate(target_q, wide(normal));
    if n.dot(fn_w) < 0.0 {
        n = -n;
    }
    let dist0 = -tri[0].dot(n);
    let vn = vel.dot(n);
    let pad = f64::from(4. * eps);
    let slab = r + pad;
    if back_face_mode == BackFaceMode::IgnoreBackFaces && max_f64(dist0, dist0 + vn * end) <= -slab
    {
        return None;
    }
    let t_enter = if vn == 0.0 {
        if dist0.abs() > slab {
            return None;
        }
        0.0
    } else {
        let a = (-slab - dist0) / vn;
        let b = (slab - dist0) / vn;
        let lo = max_f64(0.0, min_f64(a, b));
        let hi = min_f64(end, max_f64(a, b));
        if lo > hi {
            return None;
        }
        lo
    };
    let r2 = r * r;
    let tol_r2 = (r + 1.0e-12 * (1.0 + r)) * (r + 1.0e-12 * (1.0 + r));
    if t_enter == 0.0 {
        let (q, _) =
            crate::precision::closest_point_on_triangle_f64(DVec3::ZERO, tri[0], tri[1], tri[2]);
        if q.length_squared() <= tol_r2 {
            return Some(0.0);
        }
    }
    if vn != 0.0 && dist0.abs() > r {
        let target_d = if dist0 > 0.0 { r } else { -r };
        let t_face = (target_d - dist0) / vn;
        if t_face >= 0.0 && t_face <= end {
            let p_face = vel * t_face - n * target_d;
            let tri_n = e0.cross(e1);
            let inside = (tri[1] - tri[0]).cross(p_face - tri[0]).dot(tri_n) >= 0.0
                && (tri[2] - tri[1]).cross(p_face - tri[1]).dot(tri_n) >= 0.0
                && (tri[0] - tri[2]).cross(p_face - tri[2]).dot(tri_n) >= 0.0;
            if inside {
                return Some(max_f64(0.0, t_face.next_down()));
            }
        }
    }
    let v2 = vel.length_squared();
    if v2 == 0.0 {
        return None;
    }
    let mut best = f64::INFINITY;
    for &vk in &tri {
        // Shift quadratic to closest-approach time `t_mid` so `r^2 - |res|^2`
        // preserves full f64 precision even at very large sweep distances.
        let t_mid = vel.dot(vk) / v2;
        let res = vel * t_mid - vk;
        let rem = r2 - res.length_squared();
        if rem >= -1.0e-12 * (1.0 + r2) {
            let dt = crate::precision::sqrt(max_f64(0.0, rem) / v2);
            let t = t_mid - dt;
            if t >= 0.0 && t <= end && t < best {
                best = t;
            }
        }
    }
    let edges = [(tri[0], tri[1]), (tri[1], tri[2]), (tri[2], tri[0])];
    for (u, w) in edges {
        let e = w - u;
        let e2 = e.length_squared();
        if e2 == 0.0 {
            continue;
        }
        let inv_e2 = 1.0 / e2;
        let v_dot_e = vel.dot(e);
        let u_dot_e = (-u).dot(e);
        let vp = vel - e * (v_dot_e * inv_e2);
        let up = -u - e * (u_dot_e * inv_e2);
        let a = vp.length_squared();
        if a <= 1.0e-24 * v2 {
            continue;
        }
        let t_mid = -up.dot(vp) / a;
        let res = up + vp * t_mid;
        let rem = r2 - res.length_squared();
        if rem >= -1.0e-12 * (1.0 + r2) {
            let dt = crate::precision::sqrt(max_f64(0.0, rem) / a);
            let t = t_mid - dt;
            if t >= 0.0 && t <= end && t < best {
                let s = (u_dot_e + v_dot_e * t) * inv_e2;
                if (0.0..=1.0).contains(&s) {
                    best = t;
                }
            }
        }
    }
    (best <= end).then(|| max_f64(0.0, best.next_down()))
}

// The minimum gap on a fixed axis is bounded below by its chord minus
// C*t*(width-t)/2, including at changes of support. A sufficiently rising
// chord certifies departure even from an initially penetrating patch. Grow
// the certified interval until finite-shape advancement can take over.
fn opening_prefix(end: f64, curvature: f64, raw: f32, gap: impl Fn(f64) -> f64) -> Option<f64> {
    use baryx_foundation::math::{min_f32, min_f64};
    let initial = gap(f64::MIN_POSITIVE);
    if initial < f64::from(min_f32(raw, 0.)) - 8. * f64::from(f32::EPSILON) {
        return None;
    }
    let mut left = 0.;
    let mut lower = initial;
    let mut width = end;
    let mut cleared = None;
    for _ in 0..64 {
        let right = min_f64(left + width, end);
        let last = gap(right);
        let bend = curvature * (right - left) * (right - left);
        if last > lower + 0.5 * bend || min_f64(lower, last) > 0.125 * bend {
            if last > 0. {
                cleared = Some(right);
            }
            // Prefer a restart outside the contact skin. If the opening is
            // smaller, keep the certified exit instead of rejecting it.
            if right == end || last > f64::from(4. * motion::EPS) {
                return cleared;
            }
            left = right;
            lower = last;
            width *= 2.;
        } else {
            width *= 0.5;
        }
    }
    cleared
}
