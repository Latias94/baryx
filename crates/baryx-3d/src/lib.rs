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
//! - Batch scene or wave topology edits (`create_bodies_batch` / `destroy_bodies_batch`) and call
//!   `sync_queries()` once before read-only queries so the static BVH builds a single optimal SAH
//!   tree; uncommitted `&self` queries still observe pending edits via fallback. Capture a detached
//!   [ReadOnlyQuerySnapshot3d] before stepping for lock-free concurrent queries while the live
//!   world steps. A ray starting inside a solid or on its boundary returns `t = 0` with
//!   `started_inside` set. Read `moved_bodies()` and `events()` (including `quarantined`) after
//!   each step to update the host incrementally.
//! - [World3d] always uses f32. `f64-world` adds `World3dF64` for precise positions.
//!   `shift_origin` subtracts a displacement in world precision and preserves velocities.
//!
//! ## Rollback and streamed terrain
//!
//! Call [World3dCore::validate_rollback_capacity] after importing a checkpoint. Reuse
//! [SyncTransactionScratch3d] with [World3dCore::try_sync_transaction_with_scratch] for atomic
//! edits. With [OverThresholdAction::RejectWithoutMutation], [World3dCore::reconcile_body_state_with_sleep]
//! returns [ReconcileOutcome::ExceededThreshold] on large corrections without changing the world.
//!
//! Pass `VoxelBoundaryHalo3d` to [World3dCore::modify_voxel_cells_with_halo] when editing cells
//! or [World3dCore::set_voxel_boundary_halo] when only neighbors change. All-air and fully
//! sealed chunks have no exposed surface and retain their `ShapeId` across edits and rollback.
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
//! ## Capabilities & pull-model stepping
//!
//! - **Pull-model stepping & hooks**: [World3dCore::begin_step], [World3dCore::begin_step_with_hooks],
//!   and [WorldStep3d] drive the fixed tick step-by-step with bit-exact parity to
//!   [World3dCore::step] and transactional rollback on drop or error, alongside composable
//!   `PureParallelContactFilter` combinators (`FilterAnd`, `AllFilters`, `GroupFilterTable`),
//!   opt-in per-shape [ShapeDesc3d::enable_contact_hooks] / [ShapeDesc3d::with_contact_hooks]
//!   under [ContactHookScope::OptInShapes], per-contact [ContactMassScale3d], and
//!   [SolverContact3d::report_solved] -> [PhysicsHooks3d::on_contact_solved].
//! - **Joints, cables & custom constraints**: 12 joint families including [RevoluteJoint3d] and
//!   [SwingTwistJoint3d] with passive joint friction ([JointDesc3d::with_max_friction_torque],
//!   [RevoluteJoint3d::with_max_friction_torque]), breakable limits
//!   (`set_joint_break_limits` / `joint_break_limits`), cubic Hermite [PathConstraint3d]
//!   ([PathConstraintPathHermite3d]), obstacle-wrapping [Cable3d] winches, and world-owned
//!   [UserConstraint3d] blocks (`register_user_constraint`).
//! - **Terrain, shapes, streaming, areas & hydrostatics**: [RoundedCylinder3d] sweeps and
//!   colliders, localized CoW [World3dCore::modify_heightfield_samples] and
//!   [World3dCore::modify_voxel_cells], off-thread halo-patched static chunk streaming
//!   (`commit_static_chunks_with_halos`), [OneWaySurface3d], priority [PhysicsAreaSystem3d]
//!   force/gravity fields, occluded radial [ExplosionDesc3d] blasts, [BuoyancySurface3d] /
//!   [submerged_volume_3d], and in-place [World3dCore::set_shape_tangent_speed].
//! - **Articulations (`articulation` feature)**: Featherstone ABA trees with soft limits, RNEA
//!   [ArticulationTree::compute_inverse_dynamics], DLS [ArticulationTree::solve_ik_target], native
//!   world-owned closed loops ([ArticulationLoopDesc3d::spherical] / [ArticulationLoopDesc3d::weld],
//!   [World3dCore::create_articulation_loop]), and collider traversal via
//!   [World3dCore::visit_articulation_shapes].
//! - **Lock-free queries, bounded binary state & telemetry**: detached [ReadOnlyQuerySnapshot3d],
//!   borrowed slice exclusions on [QueryFilter3d], cumulative [BinaryLimits] `BARYXWLD` v1 codecs,
//!   [WorldStats3d], and [ReconcilePolicy] rollback diagnostics.
//!
//! ```rust
//! use baryx_3d::{
//!     BodyDesc3d, DigestMode, PhysicsError, Shape3d, ShapeDesc3d, Sphere3d, Vec3, World3d,
//!     World3dSnapshot,
//! };
//! # fn main() -> Result<(), PhysicsError> {
//! let mut pull = World3d::new();
//! let ball = pull.create_body(BodyDesc3d::dynamic_at(Vec3::Y * 2.0))?;
//! pull.attach_shape(ball, ShapeDesc3d::new(Shape3d::Sphere(Sphere3d::try_new(0.5)?)))?;
//! let mut snap = World3dSnapshot::default();
//! pull.capture_snapshot(&mut snap);
//! let mut direct = World3d::new();
//! direct.restore_snapshot(&snap)?;
//!
//! direct.step(1.0 / 60.0)?;
//! let mut step = pull.begin_step(1.0 / 60.0)?;
//! while step.continue_step()? {}
//! step.finish_step()?;
//! assert_eq!(
//!     pull.state_digest(DigestMode::ExactInternal)?,
//!     direct.state_digest(DigestMode::ExactInternal)?,
//! );
//! # Ok(()) }
//! ```
//!
//! ```rust
//! use baryx_3d::{BodyDesc3d, Box3d, ExplosionDesc3d, PhysicsError, Shape3d, ShapeDesc3d, Vec3, World3d};
//! # fn main() -> Result<(), PhysicsError> {
//! const BLAST: ExplosionDesc3d = ExplosionDesc3d::new(Vec3::ZERO, 3.0, 2.0, 12.0);
//! let mut world = World3d::new();
//! let crate_body = world.create_body(BodyDesc3d::dynamic_at(Vec3::new(1.5, 0.5, 0.0)))?;
//! world.attach_shape(crate_body, ShapeDesc3d::new(Shape3d::Box(Box3d::try_new(Vec3::splat(0.5))?)))?;
//! world.sync_queries()?;
//! let affected = world.explode(BLAST)?;
//! assert_eq!(affected, 1);
//! assert!(world.body_velocity(crate_body).unwrap().0.x > 0.0);
//! # Ok(()) }
//! ```
//!
//! Use `world.set_determinism_log_enabled(true)` during replay to record stage checkpoints.
//! Pass `false` to disable logging in O(1). Determinism is always on.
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

pub use baryx_core as core;
pub use baryx_core::RollbackParticipant;
pub use baryx_core::{ContactHookScope, ContactResponseMode};
pub use baryx_foundation as foundation;
pub use baryx_geom3d as geom;

pub use baryx_core::graph::SolverOwner;
pub use baryx_core::rollback::DigestMode;
pub use baryx_core::{
    BodyChangeFlags, CoefficientCombineRule, OverThresholdAction, ReconcileOutcome,
    ReconcilePolicy, TransactionError,
    events::*,
    rollback::{RollbackRing, RollbackSnapshot},
    scheduler::*,
    solver_sets::{BodyType, LockedAxes3d, SolverConfig},
};
pub use foundation::{
    binary::BinaryLimits,
    bvh::{CollisionFilter, Ray3d, StaticChunkBvh4_3d},
    error::{BinaryLimitKind, PhysicsError},
    id::{BodyId, JointId, ShapeId},
    simd::SimdMode,
};
pub use geom::{
    Box3d, Capsule3d, CompoundChild3d, CompoundChildId, ConvexHull3d, Cylinder3d, EmptyShape3d,
    HalfSpace3d, MutableCompoundShape3d, OffsetCenterOfMassShape3d, RoundedCylinder3d, Shape3d,
    Sphere3d, TaperedCapsule3d, TaperedCylinder3d, TriMesh3d, VoxelBoundaryHalo3d, VoxelGrid3d,
};
#[cfg(feature = "articulation")]
pub mod articulation;
#[cfg(feature = "articulation")]
pub use articulation::{
    ArticulationJoint, ArticulationJointDynamics, ArticulationPredictScratch,
    ArticulationResponseScratch, ArticulationSoftLimit, ArticulationTree, Base, Drive, IkResult3d,
    IkSettings3d, IkTarget3d, JointState, LinkBody, SpatialVec6,
};
pub use geom::{
    BackFaceMode, ConstraintPlane3d, CookedMeshBlob, FeatureId3d, FluidPlane3d, HeightField3d,
    InternalEdgeRemovingCollector3d, RayCastOptions3d, ScaledShape3d, ShapeCastHit3d,
    ShapeCastStatus, ShapeCastStatus3d, ShapeQueryOptions3d, SubmergedVolume3d, solve_planes_3d,
    submerged_volume_3d, submerged_volume_relative_3d,
};
#[cfg(feature = "articulation")]
pub use world::{
    ArticulationId, ArticulationLinkId, ArticulationLoopDesc3d, ArticulationLoopEndpoint3d,
    ArticulationLoopId, ArticulationLoopKind3d, ArticulationWrite3d, QueryTarget3d,
    UnifiedRayHit3d, UnifiedShapeCastHit3d,
};
mod body;
mod joint;
mod mass;
mod path;
mod world;
pub use world::{ImpulseTarget3d, PointImpulse3d, ResolvedQueryTarget3d};
/// Collider-preserving query targets. The root QueryTarget3d with articulation
/// enabled remains the owner-only target used by unified ray and shape casts.
pub mod query {
    pub use crate::ResolvedQueryTarget3d as QueryTarget3d;
}
pub use baryx_foundation::math::{
    Aabb3, DVec3, Quat, SymMat3, Transform3, Vec3, WorldTransform3F64,
};
pub use body::{BodyDesc3d, ShapeDesc3d, WorldPos3};
pub use joint::{
    AngularLimitRange3d, AngularMotor3d, AngularMotorSpring3d, BreakableJointDesc3d, GearJoint3d,
    JointAxis3d, JointDesc3d, JointDrive3d, JointFrame3d, JointKind3d, JointOptions3d,
    LimitSpring3d, PulleyJoint3d, RackAndPinionJoint3d, RevoluteJoint3d, SwingTwistJoint3d,
    normalize_angular_limits,
};
pub use path::{
    PathConstraint3d, PathConstraintPathHermite3d, PathHermitePoint3d, PathId, PathMotor3d,
    PathRotationMode3d, PathSample3d,
};
#[cfg(not(feature = "articulation"))]
pub use query::QueryTarget3d;
pub use world::areas::*;
/// Default defensive budgets for 3D worlds, including a 4096 by 4096 cell
/// heightfield. Each cell and each of its shared corner samples uses four bytes.
pub fn default_binary_limits_3d() -> BinaryLimits {
    BinaryLimits {
        max_vertices: 4097 * 4097,
        max_triangles: 4096 * 4096,
        max_total_bytes: 160 << 20,
        ..BinaryLimits::default()
    }
}
pub use world::JointWarmStart3d;
pub use world::cable::*;
pub use world::{
    BodyBatchItem3d, BodyMoveRecord3d, BodyPose3d, BodyRef3d, BodyWrite3d, CastControl3d,
    CellCapacityRequirements3d, CellKey3d, CommandBuffer3d, CompoundHandle3d, ConstraintRow,
    ConstraintStageContext, ContactCollector3d, ContactContext3d, ContactImpulse3d,
    ContactMassScale3d, CoreCheckpoint3d, CustomConstraintRegistry3d, DebugDraw3d,
    DecodedConstraint3d, ExplosionDesc3d, LocalBodyId, LocalJointId, LocalShapeId,
    MAX_USER_CONSTRAINT_ROWS_3D, MaterialCombineMode, MaterialCombiner3d, MaterialId,
    MountedCellHandle3d, OneWaySurface3d, PhysicsHooks3d, PhysicsMaterial3d, PreparedBody3d,
    PreparedHaloPatch3d, PreparedJoint3d, PreparedPhysicsCell3d, PreparedShape3d, QueryEpoch3d,
    QueryFilter3d, QueryView3d, ReadOnlyQuerySnapshot3d, ShapeCastScratch3d, Snapshot,
    SolverContact3d, StaticChunkBlob3d, StaticChunkId, StaticMeshSource3d, StepProfile3d,
    StreamingBudget3d, StreamingMemoryStats3d, SurfaceMotion3d, SyncTransactionScratch3d,
    UserConstraint, UserConstraint3d, UserConstraintCodec3d, UserConstraintId, World3d,
    World3dCore, World3dCoreCheckpoint, World3dSnapshot, WorldPointProjection3d, WorldRayHit3d,
    WorldShapeCastHit3d, WorldStateDiff3d, WorldStats3d, WorldStep3d, WorldStepExecutor3d,
    diff_world_state_3d, prepare_static_chunk_halo, prepare_static_chunk_heightfield,
    prepare_static_chunk_mesh, prepare_static_chunk_voxels, solve_tgs_row,
};
pub use world::{BuoyancyResult3d, BuoyancySurface3d, BuoyancyWakePolicy, sample_submerged_shapes};
#[cfg(feature = "f64-world")]
pub use world::{
    BuoyancySurface3dF64, ExplosionDesc3dF64, SyncTransactionScratch3dF64, World3dF64,
    World3dF64CoreCheckpoint, World3dF64Snapshot,
};
pub use world::{
    DebrisEvent3d, DebrisHandle3d, DebrisLod3d, DebrisPool3d, DebrisPoolState3d,
    ExplosionDamageSample3d, ExplosionReport3d, ExplosionSample3d, ExplosionScratch3d,
    FractureAsset3d, FractureBondDesc3d, FractureChunkDesc3d, FractureDamageEvent3d,
    FractureEvent3d, FractureGraph3d, FractureInstance3d, FractureState3d, FractureSystem3d,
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

/// Double-precision world positions for [PreparedPhysicsCell3d].
#[cfg(feature = "f64-world")]
pub type PreparedPhysicsCell3dF64 = PreparedPhysicsCell3d<DVec3>;

/// Double-precision world positions for [PreparedBody3d].
#[cfg(feature = "f64-world")]
pub type PreparedBody3dF64 = PreparedBody3d<DVec3>;

/// Double-precision world positions for [ExplosionDamageSample3d].
#[cfg(feature = "f64-world")]
pub type ExplosionDamageSample3dF64 = ExplosionDamageSample3d<DVec3>;

/// Double-precision world positions for [ExplosionScratch3d].
#[cfg(feature = "f64-world")]
pub type ExplosionScratch3dF64 = ExplosionScratch3d<DVec3>;

/// Double-precision pull-model step guard for [World3dF64].
#[cfg(feature = "f64-world")]
pub type WorldStep3dF64<'a> = WorldStep3d<'a, DVec3>;

/// Double-precision pull-model step executor for [World3dF64].
#[cfg(feature = "f64-world")]
pub type WorldStepExecutor3dF64<'a> = WorldStepExecutor3d<'a, DVec3>;

/// Double-precision raycast hit for [World3dF64].
#[cfg(feature = "f64-world")]
pub type WorldRayHit3dF64 = WorldRayHit3d<DVec3>;

/// Double-precision lock-free read-during-step query snapshot for [World3dF64].
#[cfg(feature = "f64-world")]
pub type ReadOnlyQuerySnapshot3dF64 = ReadOnlyQuerySnapshot3d<DVec3>;
