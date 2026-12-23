//! Concrete 2D rigid-body physics engine (`World2d` and additive `World2dF64`, ADR-0002, ADR-0003).

#![no_std]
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

pub use body::{BodyDesc2d, BodyMoveRecord2d, ShapeDesc2d};
pub use joint::{JointDesc2d, JointKind2d};
pub use world::{World2d, World2dSnapshot, WorldRayHit2d};

#[cfg(feature = "f64-world")]
pub use world::{World2dF64, World2dF64Snapshot, WorldRayHit2dF64};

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
