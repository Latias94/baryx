//! Stateless 2D collision geometry, ghost-free `ChainSegment2d`, exact narrowphase manifolds,
//! and analytic ray/point queries (ADR-0003, ADR-0006).

#![no_std]
#![forbid(unsafe_code)]
#![warn(missing_docs)]

extern crate alloc;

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
