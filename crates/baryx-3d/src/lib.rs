//! Concrete 3D rigid-body physics engine (`World3d` and additive `World3dF64`, ADR-0002, ADR-0003).

//!
//! A fixed tick uses the calling thread unless a scheduler is supplied.
//! Snapshot slots can be reused directly or managed by a [RollbackRing].
//!
//! ```rust
//! use baryx_3d::{BodyDesc3d, PhysicsError, Shape3d, ShapeDesc3d, Sphere3d, Vec3,
//!                World3d, World3dSnapshot};
//! # fn main() -> Result<(), PhysicsError> {
//! let mut world = World3d::new();
//! let ball = world.create_body(BodyDesc3d::dynamic_at(Vec3::Y))?;
//! world.attach_shape(ball, ShapeDesc3d::new(Shape3d::Sphere(Sphere3d::try_new(0.5)?)))?;
//! let mut before = World3dSnapshot::default();
//! world.capture_snapshot(&mut before);
//! world.step(1.0 / 60.0)?;
//! assert!(world.body_transform(ball).unwrap().p.y < 1.0);
//! world.restore_snapshot(&before)?;
//! assert_eq!(world.body_transform(ball).unwrap().p, Vec3::Y);
//! # Ok(()) }
//! ```

#![no_std]
#![forbid(unsafe_code)]
#![warn(missing_docs)]
extern crate alloc;

pub use baryx_core as core;
pub use baryx_foundation as foundation;
pub use baryx_geom3d as geom;

use baryx_core::dim::DimSpec;
pub use baryx_foundation::math::{Aabb3, DVec3, Quat, Transform3, Vec3};

/// Dimension layout marker for `f32` 3D simulation.
#[derive(Copy, Clone, Debug, Default)]
pub struct Dim3f32;

impl DimSpec for Dim3f32 {
    type Pos = Vec3;
    type Vec = Vec3;
    type Rot = Quat;
}

/// Additive hybrid double-precision (`f64` world position, `f32` local solver) 3D world.
#[cfg(feature = "f64-world")]
#[derive(Copy, Clone, Debug, Default)]
pub struct Dim3f64;

#[cfg(feature = "f64-world")]
impl DimSpec for Dim3f64 {
    type Pos = DVec3;
    type Vec = Vec3;
    type Rot = Quat;
}

pub use baryx_core::{
    events::*,
    extension::WorldExtension,
    rollback::{RollbackRing, RollbackSnapshot},
    scheduler::*,
    solver_sets::{BodyType, LockedAxes3d, SolverConfig},
};
pub use foundation::{
    bvh::{CollisionFilter, Ray3d, StaticChunkBvh4_3d},
    error::PhysicsError,
    id::{BodyId, JointId, ShapeId},
    simd::SimdMode,
};
pub use geom::{Box3d, Capsule3d, ConvexHull3d, Cylinder3d, Shape3d, Sphere3d, TriMesh3d};
mod body;
mod joint;
mod world;
pub use body::*;
pub use joint::{JointAxis3d, JointDesc3d, JointDrive3d, JointFrame3d, JointKind3d};
pub use world::*;
