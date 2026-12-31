//! Deterministic 2D collision geometry and queries without a simulation world.
//!
//! Choose this crate for offline geometry checks, narrowphase contacts, concave polygon
//! decomposition, ghost-connected chains, buoyancy clipping, or standalone shape casts. It sits
//! on `baryx-foundation` and supplies `baryx-2d` with [Shape2d] and [Manifold2d].
//!
//! ## World-free queries & geometry builders
//!
//! - Use [try_project_point_2d] for checked unsigned boundary distances and
//!   [PointProjection2d::signed_distance] to distinguish the solid interior.
//!   [shape_distance_2d] instead measures separation between closed sets, so touching and
//!   penetrating pairs both return zero. [MutableCompoundShape2d] participates through its
//!   independently placed child shapes (keyed by [CompoundChildId]).
//! - Use [decompose_polygon_2d] / [decompose_polygon_2d_with_radius] to deterministically split
//!   simple concave polygons into validated CCW [ConvexPolygon2d] pieces invariant to winding
//!   and cyclic start vertex, [build_chain_segments_2d] for smooth ghost-vertex terrain chains,
//!   and [submerged_area_2d] / [submerged_area_relative_2d] for exact fluid displacement.
//! - [StaticScene2d] indexes placed shapes. [PolylineBvh2d] and [TriangleMesh2d] also support
//!   borrowed vertex buffers with their respective `from_slice` constructors. These types share
//!   [QueryCollector2d] ray policies.
//!
//! ```rust
//! use baryx_foundation::{bvh::{CollisionFilter, Ray2d}, math::{Transform2, Vec2}, simd::SimdMode};
//! use baryx_geom2d::{Circle2d, Shape2d, StaticScene2d, StaticSceneItem2d};
//! let mut builder = StaticScene2d::builder();
//! builder.add(StaticSceneItem2d {
//!     shape: Shape2d::Circle(Circle2d::try_new(0.5).unwrap()),
//!     transform: Transform2::IDENTITY,
//!     filter: CollisionFilter::ALL,
//!     user_data: 42,
//! });
//! let scene = builder.build().unwrap();
//! let ray = Ray2d { origin: -Vec2::X, dir: Vec2::X, max_t: 2.0 };
//! let hit = scene.raycast_closest(ray, CollisionFilter::ALL, SimdMode::Auto).unwrap();
//! assert_eq!((hit.t, hit.user_data), (0.5, 42));
//! ```
//!
//! ## Concave decomposition & ghost chains
//!
//! ```rust
//! use baryx_foundation::{error::PhysicsError, math::Vec2};
//! use baryx_geom2d::{build_chain_segments_2d, decompose_polygon_2d};
//! # fn main() -> Result<(), PhysicsError> {
//! let l_shape = [
//!     Vec2::new(0.0, 0.0), Vec2::new(2.0, 0.0), Vec2::new(2.0, 1.0),
//!     Vec2::new(1.0, 1.0), Vec2::new(1.0, 2.0), Vec2::new(0.0, 2.0),
//! ];
//! let convex_parts = decompose_polygon_2d(&l_shape)?;
//! assert_eq!(convex_parts.len(), 2);
//!
//! let chain = build_chain_segments_2d(&[Vec2::ZERO, Vec2::X, Vec2::new(2.0, 0.5)], false, None, None)?;
//! assert_eq!(chain.len(), 2);
//! # Ok(()) }
//! ```
//!
//! ## Ray origins
//!
//! [point_in_shape_2d] includes solid boundaries. The engine uses containment to
//! populate `started_inside` on world hits. The lower-level [ShapeRayHit2d] carries
//! geometry data, so use the containment test directly when you need this distinction.
//!
//! ## First steps
//!
//! ```rust
//! use baryx_foundation::math::{Transform2, Vec2};
//! use baryx_geom2d::{Circle2d, Shape2d, point_in_shape_2d};
//! let shape = Shape2d::Circle(Circle2d::try_new(1.0).unwrap());
//! assert!(point_in_shape_2d(&shape, Transform2::default(), Vec2::X));
//! assert!(!point_in_shape_2d(&shape, Transform2::default(), Vec2::X * 2.0));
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

mod chain;
mod compound;
pub mod decomp;
mod submerged;
#[cfg(test)]
mod validated_tests;
pub use baryx_foundation::BackFaceMode;
pub use chain::build_chain_segments_2d;
pub use compound::*;
pub use decomp::{decompose_polygon_2d, decompose_polygon_2d_with_radius};
pub use submerged::*;
pub mod manifold;
mod precision;
pub mod query;
pub mod scaled;
pub mod shape;
pub mod sweep;

pub use manifold::{FeatureId, Manifold2d, ManifoldPoint2d, collide_shapes_2d};
#[doc(hidden)]
pub use manifold::{
    PreparedPolygon2d, collide_prepared_shapes_2d, collide_validated_shapes_2d, prepare_polygon_2d,
};
pub use query::{ShapeRayHit2d, point_in_shape_2d, raycast_shape_2d};
pub use scaled::*;
pub use shape::{
    Box2d, Capsule2d, ChainSegment2d, Circle2d, ConvexPolygon2d, MAX_POLYGON_VERTICES_2D,
    MIN_SHAPE_THICKNESS_2D, MassProperties2d, Segment2d, Shape2d,
};
pub use sweep::*;

mod distance;
pub use distance::*;
mod outline;
pub use outline::*;
mod bounds;
pub use bounds::*;
mod terrain;
pub use terrain::*;
mod indexed;
pub use indexed::*;
mod scene;
pub use scene::*;
mod collector;
use baryx_foundation::math::{Transform2, abs_f32};
pub use collector::*;

fn valid_tf(t: Transform2) -> bool {
    t.p.is_finite()
        && t.q.is_finite()
        && abs_f32(t.q.cos * t.q.cos + t.q.sin * t.q.sin - 1.) < 0.001
}

// The validated entry points still guard indices derived from public fields.
#[inline]
fn valid_core_count(shape: &Shape2d) -> bool {
    match shape {
        Shape2d::Polygon(p) => (3..=MAX_POLYGON_VERTICES_2D).contains(&(p.count as usize)),
        _ => true,
    }
}
