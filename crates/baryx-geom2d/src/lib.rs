//! Deterministic 2D collision geometry and queries without a simulation world.
//!
//! Choose this crate for offline geometry checks, narrowphase contacts or standalone
//! shape casts. It sits on `baryx-foundation` and supplies `baryx-2d` with [Shape2d]
//! and [Manifold2d]. Use one-sided chain segments for connected terrain and constraint planes for sliding.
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
pub use query::{ShapeRayHit2d, point_in_shape_2d, raycast_shape_2d};
pub use scaled::*;
pub use shape::{
    Box2d, Capsule2d, ChainSegment2d, Circle2d, ConvexPolygon2d, MIN_SHAPE_THICKNESS_2D,
    MassProperties2d, Segment2d, Shape2d,
};
pub use sweep::*;
