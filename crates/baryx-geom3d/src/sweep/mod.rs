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
        mut emit: impl FnMut(ShapeCastHit3d, Option<&mut crate::trimesh::MeshCandidateCache3d>),
    ) {
        let Some(mut motion) =
            Motion::new_with_options(a, start, d, angular, target, end, 128, options, mode)
        else {
            return;
        };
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
        let mut planes = motion::BoxArcPlanes::default();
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
    let b = b.baked();
    if b.validate().is_err() {
        return;
    }
    let Some(motion) = Motion::new_with_options(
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
    let b = b.baked();
    if b.validate().is_err() {
        return;
    }
    let Some(mut motion) = Motion::new(a, ta, d, angular, tb, end, 128, mode) else {
        return;
    };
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
        let bounds = b.compute_aabb(Transform3::default());
        motion.target_radius =
            bounds.min.abs().max(bounds.max.abs()).length() + target_arm.length();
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
