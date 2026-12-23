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

use baryx_core::dim::DimSpec;
use baryx_foundation::math::{Rot2, Vec2};

#[cfg(feature = "f64-world")]
use baryx_foundation::math::DVec2;

/// Dimension layout marker for `f32` 2D simulation.
#[derive(Copy, Clone, Debug, Default)]
pub struct Dim2f32;

impl DimSpec for Dim2f32 {
    type Pos = Vec2;
    type Vec = Vec2;
    type Rot = Rot2;
}

/// Additive hybrid double-precision (`f64` world position, `f32` local solver) 2D marker.
#[cfg(feature = "f64-world")]
#[derive(Copy, Clone, Debug, Default)]
pub struct Dim2f64;

#[cfg(feature = "f64-world")]
impl DimSpec for Dim2f64 {
    type Pos = DVec2;
    type Vec = Vec2;
    type Rot = Rot2;
}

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
