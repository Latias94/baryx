//! Analytic primitive contacts, polyhedral SAT, clipping and active-edge mesh traversal.

mod capsule;
mod clip;
mod cylinder;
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
    collide_surface_3d_with_options, visit_cached_trimesh_3d, visit_cached_trimesh_3d_with_scratch,
    visit_contact_patches_3d, visit_oriented_patches_3d, visit_oriented_patches_3d_with_options,
};
pub(crate) use triangle::triangle_patch_with_options;
pub use types::{FeatureId3d, Manifold3d, ManifoldPoint3d};

use capsule::{Sweep, poly_sweep, sweeps};
use clip::{clip_supporting_faces, supporting_face_along};
use cylinder::{enrich_cylinder_pair, enrich_poly_cylinder};
use mesh::visit_clustered_with_options;
use plane::plane_patch;
use poly::Poly;
use sat::{collide_boxes_3d, polys};

use crate::{
    Box3d, Shape3d, ShapeQueryOptions3d,
    gjk::{InflatedSupport, collide_convex_gjk_epa, convex},
    valid_tf,
};
use baryx_foundation::{
    math::{Transform3, Vec3},
    simd::SimdMode,
};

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
    let origin = tf_a.p;
    if origin == Vec3::ZERO {
        collide_boxes_3d(a, tf_a, b, tf_b, speculative_distance)
    } else {
        let (ta, tb) = crate::relative_pair(tf_a, tf_b);
        collide_boxes_3d(a, ta, b, tb, speculative_distance).translated(origin)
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
        let mut result = Manifold3d::default();
        visit_clustered_with_options(
            a,
            ta,
            b,
            tb,
            limit,
            mode,
            options,
            None,
            &mut MeshContactScratch3d::default(),
            |m| {
                if m.depth() < result.depth() {
                    result = m
                }
            },
        );
        return result;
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
    let m = match (
        Sweep::new_with_extra(a, ta, extra),
        Sweep::new(b, tb),
        Poly::new_with_extra(a, ta, mode, extra),
        Poly::new(b, tb, mode),
    ) {
        (Some(x), Some(y), _, _) => sweeps(x, y, limit),
        (_, Some(y), Some(x), _) => poly_sweep(x, y, limit),
        (Some(x), _, _, Some(y)) => poly_sweep(y, x, limit).flip(),
        (_, _, Some(x), Some(y)) => polys(x, y, limit),
        (_, _, Some(x), None) => {
            let base = if let (Some(sa), Some(sb)) = (convex(a, mode), convex(b, mode)) {
                let ia = InflatedSupport { inner: sa, extra };
                collide_convex_gjk_epa(&ia, ta, &sb, tb, limit)
            } else {
                Manifold3d::default()
            };
            if let Shape3d::Cylinder(cyl) = b
                && extra == 0.0
            {
                let enriched = enrich_poly_cylinder(x, *cyl, tb, base, limit);
                if enriched.point_count > 1 {
                    enriched
                } else {
                    let fa = supporting_face_along(a, ta, base.normal, extra, mode);
                    let fb = supporting_face_along(b, tb, -base.normal, 0.0, mode);
                    clip_supporting_faces(ta, tb, fa, fb, base, limit)
                }
            } else if base.point_count > 0 {
                let fa = supporting_face_along(a, ta, base.normal, extra, mode);
                let fb = supporting_face_along(b, tb, -base.normal, 0.0, mode);
                clip_supporting_faces(ta, tb, fa, fb, base, limit)
            } else {
                base
            }
        }
        (_, _, None, Some(y)) => {
            let base = if let (Some(sa), Some(sb)) = (convex(a, mode), convex(b, mode)) {
                let ia = InflatedSupport { inner: sa, extra };
                collide_convex_gjk_epa(&ia, ta, &sb, tb, limit)
            } else {
                Manifold3d::default()
            };
            if let Shape3d::Cylinder(cyl) = a
                && extra == 0.0
            {
                let enriched = enrich_poly_cylinder(y, *cyl, ta, base.flip(), limit).flip();
                if enriched.point_count > 1 {
                    enriched
                } else {
                    let fa = supporting_face_along(a, ta, base.normal, extra, mode);
                    let fb = supporting_face_along(b, tb, -base.normal, 0.0, mode);
                    clip_supporting_faces(ta, tb, fa, fb, base, limit)
                }
            } else if base.point_count > 0 {
                let fa = supporting_face_along(a, ta, base.normal, extra, mode);
                let fb = supporting_face_along(b, tb, -base.normal, 0.0, mode);
                clip_supporting_faces(ta, tb, fa, fb, base, limit)
            } else {
                base
            }
        }
        _ => {
            if let (Some(x), Some(y)) = (convex(a, mode), convex(b, mode)) {
                let ix = InflatedSupport { inner: x, extra };
                let base = collide_convex_gjk_epa(&ix, ta, &y, tb, limit);
                if base.point_count == 0 {
                    base
                } else if let (Shape3d::Cylinder(ca), Shape3d::Cylinder(cb)) = (a, b)
                    && extra == 0.0
                {
                    let cap_pair = enrich_cylinder_pair(*ca, ta, *cb, tb, base, limit);
                    if cap_pair.point_count > 1 {
                        cap_pair
                    } else {
                        let fa = supporting_face_along(a, ta, base.normal, 0.0, mode);
                        let fb = supporting_face_along(b, tb, -base.normal, 0.0, mode);
                        clip_supporting_faces(ta, tb, fa, fb, base, limit)
                    }
                } else {
                    let fa = supporting_face_along(a, ta, base.normal, extra, mode);
                    let fb = supporting_face_along(b, tb, -base.normal, 0.0, mode);
                    clip_supporting_faces(ta, tb, fa, fb, base, limit)
                }
            } else {
                Manifold3d::default()
            }
        }
    };
    if m.point_count == 0 {
        Manifold3d::default()
    } else {
        m.translated(origin)
    }
}
