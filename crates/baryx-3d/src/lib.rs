//! Fixed-tick 3D rigid bodies, contacts and scene queries.
//!
//! Depend on this crate for a 3D-only game. It joins `baryx-core` scheduling and rollback
//! with `baryx-geom3d` collision geometry. Import [prelude] for the world and descriptors.
//!
//! ## Host contract
//!
//! - Use identical fixed inputs for bit-exact replay across supported SIMD backends and
//!   worker counts. Reuse scratch and snapshot slots for allocation-free steady-state
//!   stepping, capture, restore and ray casts after warm-up.
//! - Synchronize queries after editing topology. A ray starting inside a solid or on its
//!   boundary returns `t = 0` with `started_inside` set. Read `moved_bodies()` and
//!   `events()` after each step to update the host incrementally.
//! - [World3d] always uses f32. `f64-world` adds `World3dF64` for precise positions.
//!   `shift_origin` subtracts a displacement in world precision and preserves velocities.
//!
//! ## Fixed tick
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
//!
//! To record checkpoints, set [SolverConfig::enable_determinism_log]
//! to `true` at runtime. Determinism is always on.
//!
//! ## Cargo features
//!
//! | Feature | Effect |
//! | --- | --- |
//! | `articulation` | Enable reduced-coordinate trees in the selected 3D crates. |
//! | `std` (default) | Enable native runtime SIMD detection and standard library support. |
//! | `f64-world` | Add double-precision position types alongside the f32 API. |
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

pub use baryx_core as core;
pub use baryx_foundation as foundation;
pub use baryx_geom3d as geom;

pub use baryx_core::dim::Dim3f32;
#[cfg(feature = "f64-world")]
pub use baryx_core::dim::Dim3f64;
pub use baryx_core::graph::SolverOwner;
pub use baryx_core::rollback::DigestMode;
pub use baryx_core::{
    BodyChangeFlags, CoefficientCombineRule, ReconcileOutcome, ReconcilePolicy,
    events::*,
    extension::WorldExtension,
    rollback::{RollbackRing, RollbackSnapshot},
    scheduler::*,
    solver_sets::{BodyType, LockedAxes3d, SolverConfig},
};
pub use foundation::{
    bvh::{CollisionFilter, Ray3d, StaticChunkBvh4_3d},
    error::{BinaryLimitKind, PhysicsError},
    id::{BodyId, JointId, ShapeId},
    simd::SimdMode,
};
pub use geom::{
    Box3d, Capsule3d, CompoundChild3d, CompoundChildId, ConvexHull3d, Cylinder3d, EmptyShape3d,
    HalfSpace3d, MutableCompoundShape3d, OffsetCenterOfMassShape3d, Shape3d, Sphere3d,
    TaperedCapsule3d, TaperedCylinder3d, TriMesh3d, VoxelGrid3d,
};
#[cfg(feature = "articulation")]
pub mod articulation;
#[cfg(feature = "articulation")]
pub use articulation::{
    ArticulationJoint, ArticulationJointDynamics, ArticulationSoftLimit, ArticulationTree, Base,
    Drive, IkResult3d, IkSettings3d, IkTarget3d, JointState, LinkBody, SpatialVec6,
};
pub use geom::{
    BackFaceMode, ConstraintPlane3d, CookedMeshBlob, FeatureId3d, HeightField3d,
    InternalEdgeRemovingCollector3d, RayCastOptions3d, ScaledHeightField3d, ScaledShape3d,
    ShapeCastHit3d, ShapeCastStatus, ShapeQueryOptions3d, solve_planes_3d,
};
#[cfg(feature = "articulation")]
pub use world::{
    ArticulationId, ArticulationLinkId, QueryTarget3d, UnifiedRayHit3d, UnifiedShapeCastHit3d,
};
mod body;
mod joint;
mod mass;
mod path;
mod world;
pub use baryx_foundation::math::{Aabb3, DVec3, Quat, SymMat3, Transform3, Vec3};
pub use body::{BodyDesc3d, ShapeDesc3d, WorldPos3};
pub use joint::{
    AngularLimitRange3d, AngularMotor3d, AngularMotorSpring3d, GearJoint3d, JointAxis3d,
    JointDesc3d, JointDrive3d, JointFrame3d, JointKind3d, PulleyJoint3d, RackAndPinionJoint3d,
    SwingTwistJoint3d, normalize_angular_limits,
};
pub use path::{
    PathConstraint3d, PathConstraintPathHermite3d, PathHermitePoint3d, PathId, PathMotor3d,
    PathRotationMode3d, PathSample3d,
};
pub use world::{
    BodyMoveRecord3d, BodyPose3d, BodyRef3d, BodyWrite3d, CastControl3d, CommandBuffer3d,
    CompoundHandle3d, ConstraintRow, ConstraintStageContext, ContactCollector3d, ContactImpulse3d,
    CoreCheckpoint3d, CustomConstraintRegistry3d, DebugDraw3d, DecodedConstraint3d,
    ExplosionDesc3d, MAX_USER_CONSTRAINT_ROWS_3D, MaterialCombiner3d, OneWaySurface3d,
    PhysicsHooks3d, QueryEpoch3d, QueryFilter3d, QueryView3d, ShapeCastScratch3d, Snapshot,
    SolverContact3d, StaticChunkBlob3d, StaticChunkId, StaticMeshSource3d, StepProfile3d,
    UserConstraint, UserConstraint3d, UserConstraintCodec3d, UserConstraintId, World3d,
    World3dCore, World3dCoreCheckpoint, World3dSnapshot, WorldPointProjection3d, WorldRayHit3d,
    WorldShapeCastHit3d, WorldStateDiff3d, WorldStats3d, WorldStep3d, WorldStepExecutor3d,
    diff_world_state_3d, prepare_static_chunk_heightfield, prepare_static_chunk_mesh,
    prepare_static_chunk_voxels, solve_tgs_row,
};
pub use world::{BuoyancyResult3d, BuoyancySurface3d, BuoyancyWakePolicy};
#[cfg(feature = "f64-world")]
pub use world::{
    BuoyancySurface3dF64, ExplosionDesc3dF64, World3dF64, World3dF64CoreCheckpoint,
    World3dF64Snapshot,
};
#[cfg(doctest)]
/// ```compile_fail
/// use baryx_3d::BodyState3d;
/// ```
/// ```compile_fail
/// use baryx_3d::BodySim3d;
/// ```
/// ```compile_fail
/// use baryx_3d::ShapeSlot3d;
/// ```
/// ```compile_fail
/// use baryx_3d::Link;
/// ```
/// ```compile_fail
/// use baryx_3d::Rigid;
/// ```
mod private_records {}

pub use baryx_core::{DebugColorMode, DebugDrawFlags, DebugShapeMode, SensorMode};
/// Common world, descriptor and query types for host applications.
pub mod prelude {
    pub use crate::*;
}
