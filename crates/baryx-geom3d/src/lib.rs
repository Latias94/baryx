//! Deterministic 3D collision geometry and queries without a simulation world.
//!
//! Choose this crate for offline geometry checks, narrowphase contacts or standalone
//! shape casts. It sits on `baryx-foundation` and supplies `baryx-3d` with [Shape3d]
//! and [Manifold3d]. Cook meshes once and share them across queries. Open triangles have no solid interior.
//!
//! ## Standalone geometry
//!
//! - [try_project_point_3d] returns an optional boundary witness. [project_point_3d]
//!   retains its infinite-distance miss sentinel for existing simulation queries.
//! - [shape_distance_3d] returns unsigned separation. Use [closest_points_3d] for both
//!   witnesses. These queries and [intersection_test_3d] treat voxels as occupied cells.
//!   [TriMesh3d] and [HeightField3d] represent open, two-sided surfaces.
//! - [TriangleBvh3d] skips adjacency cooking for picking. Stable original triangle
//!   ordinals are available through [ShapeRayHit3d::subshape_id].
//! - [StaticScene3d] shares picking meshes and collision shapes across instances.
//! - [get_triangles_in_aabb_3d] selects complete intersecting triangles for tile baking.
//!   [split_mesh_by_plane_3d] creates new cut vertices and optionally caps closed loops.
//! - [RoundedCylinder3d] (via [Cylinder3d::rounded_support]), [TaperedCylinder3d],
//!   [OffsetCenterOfMassShape3d], and [EmptyShape3d] extend convex and mass-property modeling
//!   alongside [FluidPlane3d] / [submerged_volume_3d] hydrostatics.
//! - [HeightField3d::try_modify_samples] and [VoxelGrid3d::try_modify_cells] support local
//!   in-place terrain edits with localized BVH4 refits. [VoxelBoundaryHalo3d] supplies six
//!   face bitmaps and optional strips for twelve diagonal edges to weld chunk seams.
//!   All-air and fully halo-sealed [VoxelGrid3d] chunks are valid and return `Aabb3::EMPTY`
//!   from `local_aabb()`. A sealed chunk can still contain solid cells.
//! - Respect `MIN_SHAPE_THICKNESS_3D = 0.005 m` for boxes and compound children. Merge
//!   thinner plates or use a beveled convex wedge to keep contact generation stable.
//! - [CookedMeshBlob] checks `BARYXMSH` v1 meshes with BLAKE3 and enforces cumulative
//!   resource ceilings via [CookedMeshBlob::load_bytes_with_budget].
//!
//! ```rust
//! use baryx_foundation::{bvh::Ray3d, math::Vec3, simd::SimdMode};
//! use baryx_geom3d::{BackFaceMode, TriangleBvh3d};
//! let mesh = TriangleBvh3d::from_f32_arrays(
//!     &[[0., 0., 0.], [1., 0., 0.], [0., 1., 0.]], &[[0, 0, 0], [0, 1, 2]],
//! ).unwrap();
//! let ray = Ray3d { origin: Vec3::new(0.2, 0.3, 4.), dir: -Vec3::Z, max_t: 5. };
//! let hit = mesh.raycast_closest(ray, BackFaceMode::Cull, SimdMode::Auto).unwrap();
//! assert_eq!((hit.precise_t, hit.subshape_id), (4., 1));
//! ```
//!
//! ## Ray origins
//!
//! [point_in_shape_3d] includes solid boundaries. The engine uses containment to
//! populate `started_inside` on world hits. The lower-level [ShapeRayHit3d] carries
//! geometry data, so use the containment test directly when you need this distinction.
//!
//! ## First steps
//!
//! ```rust
//! use baryx_foundation::math::{Transform3, Vec3};
//! use baryx_geom3d::{Sphere3d, Shape3d, point_in_shape_3d};
//! let shape = Shape3d::Sphere(Sphere3d::try_new(1.0).unwrap());
//! assert!(point_in_shape_3d(&shape, Transform3::IDENTITY, Vec3::X));
//! assert!(!point_in_shape_3d(&shape, Transform3::IDENTITY, Vec3::X * 2.0));
//! ```
//!
//! ## Cargo features
//!
//! | Feature | Effect |
//! | --- | --- |
//! | `std` (default) | Enable native runtime SIMD detection and standard library support. |
//! | `glam` | Provide component conversions at the math boundary. |
//! | `bytemuck` | Implement `Pod` and `Zeroable` for supported plain data types. |
//! | `serde` | Enable `no_std` zero-allocation `Serialize`/`Deserialize` on math types. |
//!
//! [Guide](https://frankorz.com/baryx/) | [Workspace architecture](https://github.com/Latias94/baryx/blob/main/ARCHITECTURE.md)

#![no_std]
#![cfg_attr(docsrs, feature(doc_cfg))]
#![doc(html_logo_url = "https://frankorz.com/baryx/mark.svg")]
#![doc(html_favicon_url = "https://frankorz.com/baryx/mark.svg")]
#![forbid(unsafe_code)]
#![warn(missing_docs)]

extern crate alloc;

mod export;
pub use export::*;
mod picking;
pub use picking::*;
mod scene;
pub use scene::*;
mod separation;
pub use separation::*;
mod cutting;
pub use cutting::*;
mod compound;
pub use compound::*;
mod half_space;
mod offset_com;
mod tapered_capsule;
mod tapered_cylinder;
pub use half_space::*;
pub use offset_com::*;
pub use tapered_capsule::*;
pub use tapered_cylinder::*;
pub mod cooked;
pub mod gjk;
pub mod heightfield;
pub mod hull;
pub mod manifold;
mod precision;
pub mod query;
pub mod quickhull;
pub mod scaled;
pub mod shape;
pub mod softbody;
pub mod submerged;
pub mod sweep;
pub mod trimesh;
pub mod voxels;

pub use cooked::*;
pub use gjk::{ConvexSupport3d, closest_points, collide_convex_gjk_epa, distance};
pub use heightfield::*;
pub use hull::{ConvexHull3d, HullFace, HullHalfEdge, Plane3};
pub use manifold::{
    FeatureId3d, Manifold3d, ManifoldPoint3d, MeshContactScratch3d, collide_shape_trimesh_3d,
    collide_shapes_3d, collide_shapes_3d_with_options, collide_surface_3d,
    collide_surface_3d_with_options, collide_surface_3d_with_options_and_scratch,
};
pub use query::{
    ShapeRayHit3d, point_in_shape_3d, raycast_shape_3d, raycast_shape_3d_with_options,
};
pub use scaled::*;
pub use shape::*;
pub use softbody::{SoftBodyVertexHit3d, collide_softbody_vertex_custom_convex};
pub use submerged::{
    FluidPlane3d, SubmergedVolume3d, submerged_volume_3d, submerged_volume_and_waterplane_3d,
    submerged_volume_and_waterplane_relative_3d, submerged_volume_relative_3d,
};
pub use sweep::*;
/// Dimension-specific name for the outcome of a 3D shape cast.
pub type ShapeCastStatus3d = ShapeCastStatus;
pub use trimesh::TriMesh3d;
pub use voxels::*;

use baryx_foundation::math::{Transform3, Vec3, abs_f32};

fn valid_tf(t: Transform3) -> bool {
    let q = t.q;
    t.p.is_finite()
        && q.is_finite()
        && abs_f32(q.x * q.x + q.y * q.y + q.z * q.z + q.w * q.w - 1.0) < 0.001
}
// Preserve orientations and express both translations relative to the first body.
fn relative_pair(a: Transform3, b: Transform3) -> (Transform3, Transform3) {
    (
        Transform3 { p: Vec3::ZERO, ..a },
        Transform3 { p: b.p - a.p, ..b },
    )
}
fn world(t: Transform3, v: Vec3) -> Vec3 {
    t.p + t.q.rotate(v)
}
fn local(t: Transform3, v: Vec3) -> Vec3 {
    t.q.inv_rotate(v - t.p)
}
fn unit_or(v: Vec3, fallback: Vec3) -> Vec3 {
    let n = v.normalize_or_zero();
    if n == Vec3::ZERO || !n.is_finite() {
        fallback
    } else {
        n.flush_subnormal()
    }
}
fn perpendicular(v: Vec3) -> Vec3 {
    let a = v.abs();
    let axis = if a.x <= a.y && a.x <= a.z {
        Vec3::X
    } else if a.y <= a.z {
        Vec3::Y
    } else {
        Vec3::Z
    };
    unit_or(v.cross(axis), Vec3::X)
}
#[cfg(test)]
mod tests {
    use super::*;
    use baryx_foundation::error::PhysicsError;

    #[test]
    fn shared_query_types_and_empty_scene() {
        let mode: baryx_foundation::BackFaceMode = BackFaceMode::default();
        assert_eq!(mode, BackFaceMode::DoubleSided);
        assert_eq!(BackFaceMode::Cull, BackFaceMode::IgnoreBackFaces);
        let status: ShapeCastStatus3d = ShapeCastStatus::Hit;
        assert_eq!(status, ShapeCastStatus3d::Hit);
        assert!(StaticScene3d::default().items().is_empty());
    }

    #[test]
    fn distance_matches_witnesses_for_separation_and_overlap() {
        use baryx_foundation::simd::SimdMode;
        let s = Shape3d::Sphere(Sphere3d::try_new(1.).unwrap());
        let t = Transform3::IDENTITY;
        for (x, expected) in [(3., 1.), (2., 0.), (1., 0.)] {
            let other = Transform3 {
                p: Vec3::X * x,
                ..t
            };
            let h = closest_points_3d(&s, t, &s, other, SimdMode::Scalar4).unwrap();
            assert_eq!(
                shape_distance_3d(&s, t, &s, other, SimdMode::Scalar4),
                Some(h.distance)
            );
            assert_eq!(h.distance, expected);
            assert_eq!((h.point_b - h.point_a).length(), expected);
        }
    }

    #[test]
    fn waterplane_queries_agree_at_the_origin() {
        use baryx_foundation::math::DVec3;
        let s = Shape3d::Sphere(Sphere3d::try_new(1.).unwrap());
        let t = Transform3::IDENTITY;
        let (_, area) = submerged_volume_and_waterplane_3d(&s, t, Vec3::ZERO, Vec3::Y).unwrap();
        let (_, relative) =
            submerged_volume_and_waterplane_relative_3d(&s, DVec3::ZERO, t, DVec3::ZERO, Vec3::Y)
                .unwrap();
        assert_eq!(area, relative);
        assert!((area - core::f64::consts::PI).abs() < 1e-6);
    }

    #[test]
    fn hull_tier_enforces_edge_cap_before_vertex_cap() {
        // 64-vertex triangulated hull has 186 edges -> must NOT enter 8-bit SIMD SAT!
        assert_eq!(
            classify_hull_tier(64, 124, 186),
            HullDispatchTier::LargeGjkEpa
        );
        assert_eq!(
            classify_hull_tier(32, 60, 89),
            HullDispatchTier::FastSimdSat
        );
    }

    #[test]
    fn box3d_accepts_thin_plate_and_rejects_degenerate() {
        assert!(Box3d::try_new(Vec3::new(15.0, 0.005, 5.0)).is_ok());
        assert_eq!(
            Box3d::try_new(Vec3::new(1.0, 0.001, 1.0)),
            Err(PhysicsError::DegenerateShape)
        );
    }
}
