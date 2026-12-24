//! Fixed-tick 2D rigid bodies, contacts and scene queries.
//!
//! Depend on this crate for a 2D-only game. It joins `baryx-core` scheduling and rollback
//! with `baryx-geom2d` collision geometry. Import [prelude] for the world and descriptors.
//!
//! ## Host contract
//!
//! - Use identical fixed inputs for bit-exact replay across supported SIMD backends and
//!   worker counts. Reuse scratch and snapshot slots for allocation-free steady-state
//!   stepping, capture, restore and ray casts after warm-up.
//! - Synchronize queries after editing topology. A ray starting inside a solid or on its
//!   boundary returns `t = 0` with `started_inside` set. Read `moved_bodies()` and
//!   `events()` after each step to update the host incrementally.
//! - [World2d] always uses f32. `f64-world` adds `World2dF64` for precise positions.
//!   `World2dF64::shift_origin` takes a new absolute origin. The f32 world subtracts a delta.
//!
//! ## First steps
//!
//! ```rust
//! use baryx_2d::prelude::*;
//! # fn main() -> Result<(), PhysicsError> {
//! let mut world = World2d::new();
//! let id = world.create_body(BodyDesc2d::dynamic_at(Vec2::Y))?;
//! world.attach_shape(id, ShapeDesc2d::new(Shape2d::Circle(Circle2d::try_new(0.5)?)))?;
//! world.step_default(1.0 / 60.0)?;
//! let center = world.body_transform(id).unwrap().p;
//! let ray = Ray2d { origin: center, dir: Vec2::X, max_t: 2.0 };
//! let hit = world.cast_ray(ray, QueryFilter2d::ALL).unwrap();
//! assert!(hit.started_inside && hit.t == 0.0);
//! # Ok(()) }
//! ```
//!
//! To record checkpoints, set [SolverConfig::enable_determinism_log]
//! to `true` at runtime. Determinism is always on.
//!
//! ## Cargo features
//!
//! | Feature | Effect |
//! | --- | --- |
//! | `std` (default) | Enable native runtime SIMD detection and standard library support. |
//! | `f64-world` | Add double-precision position types alongside the f32 API. |
//! | `glam` | Provide component conversions at the math boundary. |
//! | `bytemuck` | Implement `Pod` and `Zeroable` for supported plain data types. |
//!
//! [Guide](https://latias94.github.io/baryx/) | [Workspace architecture](https://github.com/Latias94/baryx/blob/main/ARCHITECTURE.md)

#![no_std]
#![cfg_attr(docsrs, feature(doc_cfg))]
#![doc(html_logo_url = "https://latias94.github.io/baryx/mark.svg")]
#![doc(html_favicon_url = "https://latias94.github.io/baryx/mark.svg")]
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
