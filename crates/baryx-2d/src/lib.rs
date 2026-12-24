//! Concrete 2D rigid-body physics engine (`World2d` and additive `World2dF64`, ADR-0002, ADR-0003).

#![no_std]
#![warn(missing_docs)]
#![forbid(unsafe_code)]

extern crate alloc;

pub use baryx_core as core;
pub use baryx_foundation as foundation;
pub use baryx_geom2d as geom;

pub mod body;
mod contact;
pub mod joint;
mod solver;
pub mod world;

pub use baryx_geom2d::{
    ConstraintPlane2d, InternalEdgeRemovingCollector2d, ScaledShape2d, ShapeCastHit2d,
    ShapeCastStatus2d, solve_planes_2d,
};
pub use body::{BodyDesc2d, BodyMoveRecord2d, ShapeDesc2d};
pub use joint::{JointDesc2d, JointKind2d};
pub use world::*;

pub use baryx_core::dim::Dim2f32;
#[cfg(feature = "f64-world")]
pub use baryx_core::dim::Dim2f64;
pub use baryx_core::rollback::DigestMode;
// Keep each import independent so exposing any single record fails its own test.
#[cfg(doctest)]
/// ```compile_fail
/// use baryx_2d::body::BodyData2d;
/// ```
///
/// ```compile_fail
/// use baryx_2d::body::ShapeRecord2d;
/// ```
///
/// ```compile_fail
/// use baryx_2d::joint::JointRecord2d;
/// ```
///
/// ```compile_fail
/// use baryx_2d::contact::ContactRecord2d;
/// ```
///
/// ```compile_fail
/// use baryx_2d::contact::ContactKey2d;
/// ```
///
/// ```compile_fail
/// use baryx_2d::body::BodyState2d;
/// ```
mod private_records {}

pub use baryx_core::{DebugDrawFlags, SensorMode};
/// Common world, descriptor and query types for host applications.
pub mod prelude {
    pub use crate::*;
}

pub use baryx_core::{
    scheduler::InlineScheduler,
    solver_sets::{BodyType, SolverConfig},
};
pub use foundation::{
    bvh::{CollisionFilter, Ray2d},
    error::PhysicsError,
    id::{BodyId, JointId, ShapeId},
    math::{Aabb2, Rot2, Transform2, Vec2},
};
pub use geom::{Box2d, Capsule2d, Circle2d, Shape2d};
