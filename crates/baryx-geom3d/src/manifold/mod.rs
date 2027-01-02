//! Analytic primitive contacts, polyhedral SAT, clipping and active-edge mesh traversal.

mod capsule;
mod clip;
mod interface;
pub use interface::{ConvexInterface3d, convex_interface_3d};
mod cylinder;
mod hull_sat;
mod mesh;
mod plane;
mod poly;
mod sat;
mod triangle;
mod types;

#[cfg(test)]
mod tests;

pub(crate) use capsule::segment_point;
pub use mesh::{
    MeshContactScratch3d, collide_shape_trimesh_3d, collide_surface_3d,
    collide_surface_3d_with_options, collide_surface_3d_with_options_and_scratch,
    visit_cached_trimesh_3d, visit_cached_trimesh_3d_with_scratch, visit_contact_patches_3d,
    visit_oriented_cached, visit_oriented_patches_3d, visit_oriented_patches_3d_with_options,
};
pub(crate) use triangle::{WeldPlane, triangle_patch_with_options};
pub use types::{FeatureId3d, Manifold3d, ManifoldPoint3d, box_corner_from_a};

use capsule::{Sweep, poly_sweep, sweeps};
use clip::{clip_supporting_faces, supporting_face_along};

use plane::plane_patch;
use poly::Poly;
use sat::{collide_boxes_3d, polys};

use crate::{
    Box3d, Shape3d, ShapeQueryOptions3d,
    gjk::{InflatedSupport, collide_supports, convex},
    valid_tf,
};
use baryx_foundation::{
    math::{Transform3, Vec3},
    simd::SimdMode,
};

/// Transient rejection hint. Boxes use faces 0..3 and encode their nine
/// cross axes in the unused FaceA range 3..12. Hulls use faces and separating edges.
#[doc(hidden)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum AxisHint {
    #[default]
    None,
    FaceA(u8),
    FaceB(u8),
    Edge {
        a: u8,
        b: u8,
    },
}

/// Transient active SAT feature. Indices are hints only, never contact identities.
#[doc(hidden)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum HullFeature {
    #[default]
    None,
    Face {
        on_b: bool,
        index: u8,
        support: u8,
        incident: u8,
    },
    Edge {
        a: u8,
        b: u8,
    },
}

impl AxisHint {
    // Keep the shared two-byte hint and the exhaustive hull dispatch intact.
    fn box_edge(i: usize, j: usize) -> Self {
        Self::FaceA((3 + 3 * i + j) as u8)
    }
}

/// Direct analytic OBB contact query for pre-validated boxes and transforms.
///
/// Skips redundant shape/transform validation and skips post-translation when
/// `tf_a.p == Vec3::ZERO`.
pub fn collide_boxes_3d_direct(
    a: Box3d,
    tf_a: Transform3,
    b: Box3d,
    tf_b: Transform3,
    speculative_distance: f32,
) -> Manifold3d {
    collide_boxes_with_hint(a, tf_a, b, tf_b, speculative_distance, &mut AxisHint::None)
}

/// Same contract as the direct box query. The hint never selects a contact axis.
#[doc(hidden)]
pub fn collide_boxes_with_hint(
    a: Box3d,
    tf_a: Transform3,
    b: Box3d,
    tf_b: Transform3,
    speculative_distance: f32,
    hint: &mut AxisHint,
) -> Manifold3d {
    collide_boxes_cached(
        a,
        tf_a,
        b,
        tf_b,
        speculative_distance,
        hint,
        &mut BoxRotation::default(),
    )
}

#[doc(hidden)]
pub use sat::BoxRotation;

/// Box SAT with a shared relative rotation for consecutive child queries.
#[doc(hidden)]
pub fn collide_boxes_cached(
    a: Box3d,
    tf_a: Transform3,
    b: Box3d,
    tf_b: Transform3,
    speculative_distance: f32,
    hint: &mut AxisHint,
    rotation: &mut BoxRotation,
) -> Manifold3d {
    let origin = tf_a.p;
    if origin == Vec3::ZERO {
        sat::boxes_cached(a, tf_a, b, tf_b, speculative_distance, hint, rotation)
    } else {
        let (ta, tb) = crate::relative_pair(tf_a, tf_b);
        sat::boxes_cached(a, ta, b, tb, speculative_distance, hint, rotation).translated(origin)
    }
}

/// Returns the contact patch from A toward B, retaining speculative gaps up to the limit.
/// For a mesh pair this returns the deepest patch. Use [collide_shape_trimesh_3d] for all patches.
pub fn collide_shapes_3d(
    shape_a: &Shape3d,
    tf_a: Transform3,
    shape_b: &Shape3d,
    tf_b: Transform3,
    speculative_distance: f32,
    simd_mode: SimdMode,
) -> Manifold3d {
    collide_shapes_3d_with_options(
        shape_a,
        tf_a,
        shape_b,
        tf_b,
        speculative_distance,
        ShapeQueryOptions3d::default(),
        simd_mode,
    )
}
/// Contact patch from A toward B honoring `options` (`back_face_mode`, `extra_convex_radius`,
/// and `active_edge_movement_direction`).
pub fn collide_shapes_3d_with_options(
    shape_a: &Shape3d,
    tf_a: Transform3,
    shape_b: &Shape3d,
    tf_b: Transform3,
    speculative_distance: f32,
    options: ShapeQueryOptions3d,
    simd_mode: SimdMode,
) -> Manifold3d {
    collide_with_hint(
        shape_a,
        tf_a,
        shape_b,
        tf_b,
        speculative_distance,
        options,
        simd_mode,
        &mut AxisHint::None,
        &mut HullFeature::None,
    )
}

/// Hull pair query with an optional previous separating face. Other shapes use ordinary dispatch.
#[doc(hidden)]
pub fn collide_hulls_with_hint(
    a: &Shape3d,
    ta: Transform3,
    b: &Shape3d,
    tb: Transform3,
    limit: f32,
    mode: SimdMode,
    hint: &mut AxisHint,
) -> Manifold3d {
    collide_hulls_cached(a, ta, b, tb, limit, mode, hint, &mut HullFeature::None)
}

/// Hull/hull or hull/box SAT with transient rejection and contact hints.
#[doc(hidden)]
#[allow(clippy::too_many_arguments)]
pub fn collide_hulls_cached(
    a: &Shape3d,
    ta: Transform3,
    b: &Shape3d,
    tb: Transform3,
    limit: f32,
    mode: SimdMode,
    hint: &mut AxisHint,
    feature: &mut HullFeature,
) -> Manifold3d {
    if let (Shape3d::ConvexHull(ha), Shape3d::ConvexHull(hb)) = (a.baked(), b.baked())
        && ha.tier() == crate::HullDispatchTier::FastSimdSat
        && hb.tier() == crate::HullDispatchTier::FastSimdSat
        && valid_tf(ta)
        && valid_tf(tb)
        && limit.is_finite()
        && limit >= 0.0
    {
        return collide_hulls_direct(ha, ta, hb, tb, limit, mode, hint, feature);
    }
    collide_with_hint(
        a,
        ta,
        b,
        tb,
        limit,
        ShapeQueryOptions3d::default(),
        mode,
        hint,
        feature,
    )
}

/// Direct convex-hull-vs-convex-hull SAT entry point for pre-validated transforms and hulls.
///
/// Skips redundant shape dispatch, `valid_tf` checks, and box-corner scratch initialization.
/// Falls back cleanly to GJK/EPA + face clipping when either hull is `LargeGjkEpa`.
#[doc(hidden)]
#[allow(clippy::too_many_arguments)]
pub fn collide_hulls_direct(
    a: &crate::ConvexHull3d,
    ta: Transform3,
    b: &crate::ConvexHull3d,
    tb: Transform3,
    limit: f32,
    mode: SimdMode,
    hint: &mut AxisHint,
    feature: &mut HullFeature,
) -> Manifold3d {
    if a.tier() == crate::HullDispatchTier::FastSimdSat
        && b.tier() == crate::HullDispatchTier::FastSimdSat
    {
        return hull_sat::collide_hulls_direct(a, ta, b, tb, limit, mode, hint, feature);
    }
    *hint = AxisHint::None;
    *feature = HullFeature::None;
    let origin = ta.p;
    let (ta_rel, tb_rel) = crate::relative_pair(ta, tb);
    let sa = crate::gjk::ShapeSupport::Hull(a, mode);
    let sb = crate::gjk::ShapeSupport::Hull(b, mode);
    let base = collide_supports(
        &InflatedSupport {
            inner: sa,
            extra: 0.0,
        },
        ta_rel,
        &sb,
        tb_rel,
        limit,
    );
    if base.point_count == 0 {
        return Manifold3d::default();
    }
    let mut fa = clip::SupportingFace::EMPTY;
    let mut fb = clip::SupportingFace::EMPTY;
    clip::hull_supporting_face(a, ta_rel, base.normal, 0.0, mode, &mut fa);
    clip::hull_supporting_face(b, tb_rel, -base.normal, 0.0, mode, &mut fb);
    let m = clip_supporting_faces(ta_rel, tb_rel, &fa, &fb, base, limit);
    if m.point_count == 0 {
        Manifold3d::default()
    } else {
        m.translated(origin)
    }
}

#[allow(clippy::too_many_arguments)]
fn collide_with_hint(
    shape_a: &Shape3d,
    tf_a: Transform3,
    shape_b: &Shape3d,
    tf_b: Transform3,
    speculative_distance: f32,
    options: ShapeQueryOptions3d,
    simd_mode: SimdMode,
    hint: &mut AxisHint,
    feature: &mut HullFeature,
) -> Manifold3d {
    let active = core::mem::take(feature);
    let previous = core::mem::take(hint);
    let (a, b, ta, tb, limit, mode) = (
        shape_a.baked(),
        shape_b.baked(),
        tf_a,
        tf_b,
        speculative_distance,
        simd_mode,
    );
    let extra = options.extra_convex_radius;
    if !valid_tf(ta)
        || !valid_tf(tb)
        || !limit.is_finite()
        || limit < 0.0
        || !extra.is_finite()
        || extra < 0.0
        || a.validate().is_err()
        || b.validate().is_err()
    {
        return Manifold3d::default();
    }
    if matches!(a, Shape3d::Empty(_)) || matches!(b, Shape3d::Empty(_)) {
        return Manifold3d::default();
    }
    if let Shape3d::TaperedCapsule(c) = a
        && let Some(s) = c.simple()
    {
        return collide_shapes_3d_with_options(&s, ta, b, tb, limit, options, mode);
    }
    if let Shape3d::TaperedCapsule(c) = b
        && let Some(s) = c.simple()
    {
        return collide_shapes_3d_with_options(a, ta, &s, tb, limit, options, mode);
    }
    if let Shape3d::TaperedCylinder(c) = a
        && let Some(s) = c.simple()
    {
        return collide_shapes_3d_with_options(&s, ta, b, tb, limit, options, mode);
    }
    if let Shape3d::TaperedCylinder(c) = b
        && let Some(s) = c.simple()
    {
        return collide_shapes_3d_with_options(a, ta, &s, tb, limit, options, mode);
    }
    if let Shape3d::HalfSpace(h) = b {
        return plane_patch(a, ta, *h, tb, limit, extra, mode);
    }
    if let Shape3d::HalfSpace(h) = a {
        return plane_patch(b, tb, *h, ta, limit, extra, mode).flip();
    }
    if b.is_concave() {
        return mesh::deepest_patch(a, ta, b, tb, limit, mode, options);
    }
    if a.is_concave() {
        return collide_shapes_3d_with_options(b, tb, a, ta, limit, options, mode).flip();
    }
    // Keep all witness arithmetic and patch reduction relative to A.
    let origin = ta.p;
    let (ta, tb) = crate::relative_pair(ta, tb);
    if extra == 0.0
        && let (Shape3d::Box(x), Shape3d::Box(y)) = (a, b)
    {
        return collide_boxes_3d(*x, ta, *y, tb, limit).translated(origin);
    }
    let enrich = |base: Manifold3d| {
        let mut fa = clip::SupportingFace::EMPTY;
        let mut fb = clip::SupportingFace::EMPTY;
        supporting_face_along(a, ta, base.normal, extra, mode, &mut fa);
        supporting_face_along(b, tb, -base.normal, 0., mode, &mut fb);
        if matches!(a, Shape3d::Cylinder(_))
            && matches!(b, Shape3d::Box(_) | Shape3d::ConvexHull(_))
        {
            clip_supporting_faces(tb, ta, &fb, &fa, base.flip(), limit).flip()
        } else {
            clip_supporting_faces(ta, tb, &fa, &fb, base, limit)
        }
    };
    let m = match (
        Sweep::new_with_extra(a, ta, extra),
        Sweep::new(b, tb),
        Poly::new_with_extra(a, ta, mode, extra),
        Poly::new(b, tb, mode),
    ) {
        (Some(x), Some(y), _, _) => sweeps(x, y, limit),
        (_, Some(y), Some(x), _) => poly_sweep(x, y, limit),
        (Some(x), _, _, Some(y)) => poly_sweep(y, x, limit).flip(),
        (_, _, Some(x), Some(y))
            if matches!(
                (x.core, y.core),
                (poly::Core::Hull(..), _) | (_, poly::Core::Hull(..))
            ) =>
        {
            *hint = previous;
            *feature = active;
            hull_sat::collide_with_hint(x, y, limit, hint, feature)
        }
        (_, _, Some(x), Some(y)) => polys(x, y, limit),
        _ => {
            let (Some(x), Some(y)) = (convex(a, mode), convex(b, mode)) else {
                return Manifold3d::default();
            };
            let base = collide_supports(&InflatedSupport { inner: x, extra }, ta, &y, tb, limit);
            if base.point_count == 0 {
                base
            } else {
                enrich(base)
            }
        }
    };
    if m.point_count == 0 {
        Manifold3d::default()
    } else {
        m.translated(origin)
    }
}
