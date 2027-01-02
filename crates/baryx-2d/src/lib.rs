//! Fixed-tick 2D rigid bodies, joints, contacts, scene queries, and pull-model stepping.
//!
//! Depend on this crate for a 2D-only game. It joins `baryx-core` scheduling and rollback
//! with `baryx-geom2d` collision geometry. Import [prelude] for the world and descriptors.
//!
//! ## Host contract
//!
//! - Use identical fixed inputs for bit-exact replay across supported SIMD backends and
//!   worker counts. Reuse scratch and snapshot slots for allocation-free steady-state
//!   stepping, pull-stepping ([WorldStep2d]), capture, restore, and ray casts after warm-up.
//! - Batch scene or wave topology edits (`create_bodies_batch` / `destroy_bodies_batch`) and call
//!   `sync_queries()` once before read-only queries so the static BVH builds a single optimal SAH
//!   tree; direct `&self` queries still observe pending edits via fallback. A ray starting inside
//!   a solid or on its boundary returns `t = 0` with `started_inside` set. Read `moved_bodies()`
//!   and `events()` (including `quarantined`) after each step to update the host incrementally.
//! - [World2d] always uses f32. Both precisions translate authoritative positions with
//!   `shift_origin`. The optional double-precision world also provides `rebase_local_origin`
//!   and `set_origin` to move only the local solver frame.
//! - Supports ghost-vertex terrain chains ([ChainDesc2d]), radial explosions ([ExplosionDesc2d]),
//!   aerodynamic wind ([WindDesc2d]), fluid buoyancy ([BuoyancySurface2d]), unified joint springs
//!   ([JointSpring2d]), passive revolute joint friction ([JointDesc2d::with_max_friction_torque]),
//!   opt-in per-shape contact hooks ([ShapeDesc2d::enable_contact_hooks] /
//!   [ShapeDesc2d::with_contact_hooks], [ContactHookScope::OptInShapes], [ContactMassScale2d], and
//!   [SolverContact2d::report_solved] -> [PhysicsHooks2d::on_contact_solved]), custom constraints
//!   ([UserConstraint2d]), transactional `BARYXWLD` binary state frames ([BinaryLimits]), and RAII
//!   pull-model stepping ([WorldStep2d]).
//!
//! ## Rollback across precisions
//!
//! `World2dCore<Pos>` backs both [World2d] and the optional `World2dF64`. After importing a
//! checkpoint, call [World2dCore::validate_rollback_capacity] to check next-step pair budgets.
//! Use [World2dCore::try_sync_transaction_with_scratch] with [SyncTransactionScratch2d] for
//! atomic edits. [World2dCore::reconcile_body_state_with_sleep] accepts an optional sleep
//! decision. Set `OverThresholdAction::RejectWithoutMutation` to defer large corrections to replay.
//!
//! ## First steps
//!
//! ```rust
//! use baryx_2d::prelude::*;
//! # fn main() -> Result<(), PhysicsError> {
//! let mut world = World2d::new();
//! let id = world.create_body(BodyDesc2d::dynamic_at(Vec2::Y))?;
//! world.attach_shape(id, ShapeDesc2d::new(Shape2d::Circle(Circle2d::try_new(0.5)?)))?;
//! world.step(1.0 / 60.0)?;
//! let center = world.body_transform(id).unwrap().p;
//! let ray = Ray2d { origin: center, dir: Vec2::X, max_t: 2.0 };
//! let hit = world.cast_ray(ray, QueryFilter2d::ALL)?.unwrap();
//! assert!(hit.started_inside && hit.t == 0.0);
//! # Ok(()) }
//! ```
//!
//! ## Pull-model stepping & ghost chains
//!
//! ```rust
//! use baryx_2d::prelude::*;
//! # fn main() -> Result<(), PhysicsError> {
//! let mut world = World2d::new();
//! let ground = world.create_body(BodyDesc2d::static_at(Vec2::ZERO))?;
//! world.attach_chain(
//!     ground,
//!     &ChainDesc2d::open([Vec2::new(-5.0, 0.0), Vec2::ZERO, Vec2::new(5.0, 0.0)]),
//! )?;
//! let ball = world.create_body(BodyDesc2d::dynamic_at(Vec2::Y))?;
//! world.attach_shape(ball, ShapeDesc2d::new(Shape2d::Circle(Circle2d::try_new(0.4)?)))?;
//!
//! let mut step = world.begin_step(1.0 / 60.0)?;
//! while step.continue_step_batched(2)? {}
//! step.finish_step()?;
//! assert!(world.body_transform(ball).unwrap().p.y < 1.0);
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
#![warn(missing_docs)]
#![forbid(unsafe_code)]

extern crate alloc;

pub use baryx_core as core;
pub use baryx_core::{
    OverThresholdAction, RollbackParticipant, TransactionError,
    extension::{ConstraintRow, ConstraintStageContext, UserConstraint},
    graph::SolverOwner,
};
pub use baryx_foundation as foundation;
pub use baryx_geom2d as geom;

pub mod body;
mod contact;
pub mod joint;
mod solver;
pub mod world;

pub use baryx_core::{ContactHookScope, ContactResponseMode};
pub use baryx_geom2d::{
    CompoundChild2d, CompoundChildId, ConstraintPlane2d, FluidLine2d,
    InternalEdgeRemovingCollector2d, MutableCompoundShape2d, ScaledShape2d, ShapeCastHit2d,
    ShapeCastStatus2d, SubmergedArea2d, build_chain_segments_2d, decompose_polygon_2d,
    decompose_polygon_2d_with_radius, solve_planes_2d, submerged_area_2d,
    submerged_area_relative_2d,
};
pub use body::{BodyBatchItem2d, BodyDesc2d, BodyMoveRecord2d, LockedAxes2d, ShapeDesc2d};
pub use joint::{JointDesc2d, JointKind2d, JointSpring2d, LimitSpring2d};
pub use world::*;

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

pub use baryx_core::{
    CoefficientCombineRule, DebugColorMode, DebugDrawFlags, DebugShapeMode, SensorMode,
};
/// Common world, descriptor and query types for host applications.
pub mod prelude {
    pub use crate::*;
}

pub use baryx_core::{
    events::*,
    rollback::{RollbackRing, RollbackSnapshot},
    scheduler::*,
    solver_sets::{BodyType, SolverConfig},
};
pub use foundation::{
    binary::BinaryLimits,
    bvh::{CollisionFilter, Ray2d},
    error::{BinaryLimitKind, PhysicsError},
    id::{BodyId, JointId, ShapeId},
    math::{Aabb2, DVec2, Rot2, Transform2, Vec2, WorldTransform2F64},
    simd::SimdMode,
};
pub use geom::{
    Box2d, Capsule2d, ChainSegment2d, Circle2d, ConvexPolygon2d, FeatureId, Segment2d, Shape2d,
};

#[cfg(test)]
mod reexport_tests {
    #[test]
    fn crate_root_and_prelude_expose_ergonomic_types() {
        use crate::prelude::{
            ChainSegment2d, ContactEvent, ContactEventKind, ConvexPolygon2d, DVec2,
            InlineScheduler, RollbackRing, RollbackSnapshot, Segment2d, SimdMode, StepEvents,
            TaskScheduler, World2dSnapshot, WorldTransform2F64,
        };
        let _: SimdMode = SimdMode::Auto;
        let _: DVec2 = DVec2::ZERO;
        let _: WorldTransform2F64 = WorldTransform2F64::IDENTITY;
        let _: InlineScheduler = InlineScheduler;
        let _: ContactEventKind = ContactEventKind::Begin;
        let _events = StepEvents::default();
        let _ring = RollbackRing::<World2dSnapshot>::try_with_capacity(2).unwrap();
        fn assert_traits<S: RollbackSnapshot, T: TaskScheduler>() {}
        assert_traits::<World2dSnapshot, InlineScheduler>();
        let _ = core::any::type_name::<ContactEvent>();
        let _ = core::any::type_name::<ConvexPolygon2d>();
        let _ = core::any::type_name::<Segment2d>();
        let _ = core::any::type_name::<ChainSegment2d>();
    }
}
