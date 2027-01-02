//! Deterministic 2D and 3D rigid bodies, rollback and gameplay controllers.
//!
//! Use this facade for one set of imports across dimensions. It always exposes [crate::core],
//! [foundation], [math], [delta] (`BARYXDLT` v1 quantized incremental snapshots), [recording]
//! (`BARYXREC` / `BARYXSTR` v1 offline & streaming recording, command replay, and 1-ULP dual-peer
//! diffing), and [live_inspector] (two-way binary `BARYXLI1` v1 + JSON debug export and `std`-gated
//! zero-dependency RFC 6455 WebSocket broadcaster), alongside top-level [RollbackParticipant],
//! [PureParallelContactFilter], [GroupFilterTable], [GroupFilterTag], [FilterAnd], and
//! [AllFilters]. Select `d2` or `d3` with Cargo features, or depend directly on `baryx-2d` or
//! `baryx-3d` to ship a single engine. All libraries are `#![no_std]`; physics crates use `alloc`,
//! while `verim` works without an allocator.
//!
//! ## Module map
//!
//! | Need | Module / Re-export | Feature |
//! | --- | --- | --- |
//! | 2D & 3D worlds, joints, queries, pull-step | `d2`, `d3` | `2d`, `3d` *(default)* |
//! | World-free geometry, picking & meshes | `geom2d`, `geom3d` | `2d`, `3d` *(default)* |
//! | Kinematic character controller | `character` | `character` |
//! | Wheeled, motorcycle & tracked vehicles | `vehicle` | `vehicle` |
//! | Pooled & Featherstone articulated ragdolls | `ragdoll` | `ragdoll` (+ `articulation`) |
//! | XPBD cloth, Cosserat hair & Neo-Hookean FEM | `softbody` | `softbody` |
//! | Offline pure-Rust convex decomposition | `vhacd` | `vhacd` |
//! | Rollback, schedulers & contact hooks | [crate::core], [core::hooks], [RollbackParticipant], [GroupFilterTable], [FilterAnd], [AllFilters] | always |
//! | Network deltas, recording & live inspector | [delta], [recording], [live_inspector] | always |
//! | Deterministic math, BVH4, CoW & binary limits | [math], [foundation] | always |
//!
//! ## A tick in a rollback game
//!
//! 1. Batch scene or wave topology edits (`create_bodies_batch` / `destroy_bodies_batch`) and
//!    call `sync_queries()` once before parallel read-only queries so static and dynamic BVHs
//!    publish in one optimal SAH pass. In 3D, capture a detached `ReadOnlyQuerySnapshot3d`
//!    before stepping if readers run concurrently with `step()`.
//! 2. Submit stable, ordered input (`CommandBuffer`) and advance by a fixed duration (`step`,
//!    `step_with_hooks`, or RAII pull-model `begin_step`). Flag individual colliders with
//!    `ShapeDesc::with_contact_hooks` to stay on the [core::ContactHookScope::OptInShapes] fast
//!    path while selectively editing [core::ContactMassScale] or requesting `report_solved`
//!    impulses. Supported SIMD widths and worker counts from 1 through 16 preserve the same
//!    result bits.
//! 3. Read `moved_bodies()` and `events()` (including `quarantined` `QuarantineEvent` records)
//!    before stepping again. A solid ray starting within a collider or on its boundary reports
//!    `started_inside` at `t = 0`.
//! 4. Capture and restore host-owned controllers (`CharacterVirtual` with enclosed crush
//!    detection `is_crushed()`, `RagdollPool3d`, `ArticulatedRagdoll3d` with native world-owned
//!    closed loops via `ArticulationLoopDesc3d` / `ClosedLoopJoint3d::attach_native`,
//!    `SoftBodyController3d`) alongside world snapshots via zero-lock [RollbackParticipant], and
//!    persist world-owned vehicles (`WheelProbeMode::MultiRayPatch`, rounded-shoulder
//!    `CylinderCast`) via `VehicleCodec3d` + `rebind`. Passive revolute friction
//!    (`RevoluteJoint3d`, `with_max_friction_torque`) and `RoundedCylinder3d` geometry work
//!    across snapshots and binary codecs. With warmed scratch and `reserve_rollback_capacity`,
//!    steps, snapshot capture/restore, and ray casts allocate nothing in steady state.
//!
//! Keep local coordinates small with `shift_origin` or select `f64-world` for large
//! absolute positions. Both approaches keep local solver arithmetic in `f32`.
//!
//! ## Checkpoints and authoritative corrections
//!
//! Use `World2dCore<P>` or `World3dCore<P>` for precision-generic host code. After importing
//! `BARYXWLD`, call `validate_rollback_capacity` to include next-step candidate pairs.
//! For atomic edits, `try_sync_transaction_with_scratch` reuses snapshot storage and
//! returns [core::TransactionError] to distinguish an aborted operation from a failed restore.
//! Capture `CharacterSnapshot2d` or `CharacterSnapshot3d` alongside the world for local replay.
//!
//! Use `reconcile_body_state_with_sleep` for small corrections that retain contact warm-starts.
//! With [core::OverThresholdAction::RejectWithoutMutation], a large correction returns
//! [core::ReconcileOutcome::ExceededThreshold] and leaves the host free to rewind.
//!
//! ## Streaming voxel terrain
//!
//! Supply `VoxelBoundaryHalo3d` to cull shared faces without editing neighboring chunks.
//! Empty and fully sealed `VoxelGrid3d` chunks keep their shape handles. `BARYXWLD` omits
//! all-zero cell material arrays, so a material-free `16^3` chunk takes about 550 bytes.
//!
//! ## First steps
//!
//! ```rust
//! # #[cfg(feature = "3d")]
//! # fn main() -> Result<(), baryx::d3::PhysicsError> {
//! use baryx::d3::prelude::*;
//! let mut world = World3d::new();
//! let id = world.create_body(BodyDesc3d::dynamic_at(Vec3::Y))?;
//! world.attach_shape(
//!     id,
//!     ShapeDesc3d::new(Shape3d::Sphere(Sphere3d::try_new(0.5)?)),
//! )?;
//! world.step(1.0 / 60.0)?;
//! assert_eq!(world.moved_bodies()[0].body_id, id);
//! # Ok(()) }
//! # #[cfg(not(feature = "3d"))]
//! # fn main() {}
//! ```
//!
//! ### Incremental delta snapshots (`baryx::delta`)
//!
//! ```rust
//! # #[cfg(feature = "3d")]
//! # fn main() -> Result<(), baryx::d3::PhysicsError> {
//! use baryx::d3::prelude::*;
//! use baryx::delta::{DeltaDecoder3d, DeltaEncoder3d};
//! let mut server = World3d::new();
//! let mut client = World3d::new();
//! for w in [&mut server, &mut client] {
//!     let b = w.create_body(BodyDesc3d::dynamic_at(Vec3::Y))?;
//!     w.attach_shape(b, ShapeDesc3d::new(Shape3d::Sphere(Sphere3d::try_new(0.5)?)))?;
//! }
//! let mut enc = DeltaEncoder3d::new();
//! let dec = DeltaDecoder3d::new();
//! let mut checkpoint = World3dCoreCheckpoint::default();
//! enc.sync_baseline(&server);
//! server.step(1.0 / 60.0)?;
//! let mut packet = Vec::new();
//! enc.encode_delta(&server, &mut packet)?;
//! let frame = dec.apply_delta_with_checkpoint(&mut client, &packet, &mut checkpoint)?;
//! assert_eq!(frame.bodies.len(), 1);
//! # Ok(()) }
//! # #[cfg(not(feature = "3d"))]
//! # fn main() {}
//! ```
//!
//! ### Offline recording and 1-ULP diffing (`baryx::recording`)
//!
//! ```rust
//! # #[cfg(feature = "3d")]
//! # fn main() -> Result<(), baryx::d3::PhysicsError> {
//! use baryx::d3::prelude::*;
//! use baryx::recording::{WorldRecorder3d, WorldReplayer3d, diff_recordings_3d};
//! let dt = 1.0 / 60.0;
//! let mut world = World3d::new();
//! let b = world.create_body(BodyDesc3d::dynamic_at(Vec3::Y))?;
//! world.attach_shape(b, ShapeDesc3d::new(Shape3d::Sphere(Sphere3d::try_new(0.5)?)))?;
//! let mut rec = WorldRecorder3d::try_new(dt, "demo")?;
//! rec.record_frame(&world, Some("t0"))?;
//! world.step(dt)?;
//! rec.record_frame(&world, None)?;
//! let bytes = rec.to_bytes()?;
//! assert!(diff_recordings_3d(&bytes, &bytes)?.is_none());
//! let replayer = WorldReplayer3d::from_bytes(&bytes)?;
//! let mut restored = World3d::new();
//! assert_eq!(replayer.restore_frame(1, &mut restored)?, 1);
//! # Ok(()) }
//! # #[cfg(not(feature = "3d"))]
//! # fn main() {}
//! ```
//!
//! ### Live Inspector JSON capture (`baryx::live_inspector`)
//!
//! ```rust
//! # #[cfg(feature = "3d")]
//! # fn main() -> Result<(), baryx::d3::PhysicsError> {
//! use baryx::d3::prelude::*;
//! use baryx::live_inspector::capture_live_frame_3d;
//! let mut world = World3d::new();
//! let b = world.create_body(BodyDesc3d::dynamic_at(Vec3::Y))?;
//! world.attach_shape(b, ShapeDesc3d::new(Shape3d::Sphere(Sphere3d::try_new(0.5)?)))?;
//! let frame = capture_live_frame_3d(&world, "live", 1.0 / 60.0)?;
//! assert_eq!(frame.bodies.len(), 1);
//! assert!(frame.to_json().contains("\"label\":\"live\""));
//! # Ok(()) }
//! # #[cfg(not(feature = "3d"))]
//! # fn main() {}
//! ```
//!
//! Use `world.set_determinism_log_enabled(true)` during replay to record stage checkpoints.
//! Pass `false` to disable logging in O(1). Determinism is always on.
//!
//! ## Safety & Unsafe Confinement
//!
//! Eleven of the thirteen workspace library crates—including this facade, [foundation],
//! both geometry crates, both physics engines, `baryx-vhacd`, and all four gameplay
//! extensions—enforce `#![forbid(unsafe_code)]`, checked mechanically in CI by
//! `ci/check_boundaries.py`.
//!
//! Library `unsafe` is strictly confined to two leaf/infrastructure crates:
//!
//! - `verim`: `core::arch` hardware SIMD intrinsics (`simd/`) and CPU floating-point
//!   control register guards (`fp_guard/`).
//! - [crate::core]: [core::disjoint] for graph-colored disjoint state gather/scatter via
//!   `&[UnsafeCell<T>]` raw pointers after whole-color uniqueness verification
//!   (`DisjointVerifier`), plus the lock-free resident thread pool (`ResidentThreadPool`).
//!
//! Every `unsafe` block requires a `// SAFETY:` justification (`undocumented_unsafe_blocks`
//! and `unsafe_op_in_unsafe_fn` are denied workspace-wide), and both confined crates are
//! continuously audited with `cargo +nightly miri test --locked --lib -p verim -p baryx-core`.
//!
//! ## Cargo features
//!
//! | Feature | Effect |
//! | --- | --- |
//! | `std` (default) | Enable native runtime SIMD detection and standard library support. |
//! | `2d` (default) | Include the 2D engine and the 2D controller when `character` is set. |
//! | `3d` (default) | Include the 3D engine and the 3D controller when `character` is set. |
//! | `f64-world` | Add double-precision position types alongside the f32 API. |
//! | `articulation` | Enable reduced-coordinate trees in the selected 3D crates. |
//! | `character` | Expose virtual characters for each enabled dimension. |
//! | `vehicle` | Include the 3D engine and wheeled, motorcycle, and tracked vehicle controllers. |
//! | `ragdoll` | Include the 3D engine and ragdoll pool. |
//! | `softbody` | Include the 3D engine and deterministic XPBD cloth/soft-body extension. |
//! | `vhacd` | Include deterministic pure-Rust offline convex decomposition (`baryx-vhacd`). |
//! | `glam` | Provide component conversions at the math boundary. |
//! | `bytemuck` | Implement `Pod` and `Zeroable` for supported plain data types. |
//! | `serde` | Forward `serde` to `verim` math and enabled geometry crates for `no_std` serialization of supported types. |
//!
//! [Guide](https://frankorz.com/baryx/) | [Workspace architecture](https://github.com/Latias94/baryx/blob/main/ARCHITECTURE.md)

#![no_std]
#![cfg_attr(docsrs, feature(doc_cfg))]
#![doc(html_logo_url = "https://frankorz.com/baryx/mark.svg")]
#![doc(html_favicon_url = "https://frankorz.com/baryx/mark.svg")]
#![forbid(unsafe_code)]

extern crate alloc;
#[cfg(feature = "std")]
extern crate std;

pub use baryx_core as core;
pub use baryx_core::{
    AllFilters, FilterAnd, GroupFilterTable, GroupFilterTag, OverThresholdAction,
    PureParallelContactFilter, RollbackParticipant, TransactionError,
};
pub use baryx_foundation as foundation;

/// Incremental quantized delta snapshots (`BARYXDLT` v1) wired to 2D and 3D worlds.
pub mod delta;

/// Live Inspector two-way binary `BARYXLI1` v1 (plus JSON debug export) protocol and `std`-gated
/// zero-dependency WebSocket bridge.
pub mod live_inspector;

/// Offline deterministic `BARYXREC` v1 & streaming `BARYXSTR` v1 recording, command-stream
/// replay, keyframe seeking, and dual-peer 1-ULP diffing.
pub mod recording;

/// 2D rigid-body physics and geometry re-exports.
#[cfg(feature = "2d")]
pub use baryx_2d as d2;

/// 3D rigid-body physics and geometry re-exports.
#[cfg(feature = "3d")]
pub use baryx_3d as d3;

/// Optional composable 2D/3D kinematic virtual character controller (`CharacterVirtual`).
#[cfg(feature = "character")]
pub use baryx_character as character;

/// Optional composable 3D wheeled, motorcycle, and tracked vehicle suspension and tire extension.
#[cfg(feature = "vehicle")]
pub use baryx_vehicle as vehicle;

/// Optional composable 3D multi-body ragdoll and active-pose extension.
#[cfg(feature = "ragdoll")]
pub use baryx_ragdoll as ragdoll;

/// Optional deterministic XPBD cloth and volumetric soft-body extension.
#[cfg(feature = "softbody")]
pub use baryx_softbody as softbody;

/// Optional deterministic pure-Rust offline convex decomposition (VHACD).
#[cfg(feature = "vhacd")]
pub use baryx_vhacd as vhacd;

#[cfg(feature = "2d")]
pub use baryx_2d::geom as geom2d;
#[cfg(feature = "3d")]
pub use baryx_3d::geom as geom3d;
pub use baryx_foundation::math;

#[cfg(all(
    doctest,
    feature = "std",
    feature = "2d",
    feature = "3d",
    feature = "f64-world",
    feature = "character",
    feature = "softbody"
))]
#[doc = include_str!("../docs/host-integration.md")]
mod host_integration_guide_doctests {}

#[cfg(test)]
mod public_reexport_tests {
    #[test]
    fn root_exposes_debug_draw_stats_profile_and_diff_apis() {
        let _: crate::core::DebugColorMode = crate::core::DebugColorMode::MotionType;
        let _: crate::core::DebugShapeMode = crate::core::DebugShapeMode::Solid;
        let _: crate::core::DebugDrawFlags = crate::core::DebugDrawFlags::ALL;
        let _: crate::core::ContactHookScope = crate::core::ContactHookScope::OptInShapes;
        let _: crate::core::ContactResponseMode = crate::core::ContactResponseMode::Solve;
        let _: crate::core::ContactMassScale = crate::core::ContactMassScale::default();
        #[cfg(feature = "2d")]
        {
            let _: crate::d2::ContactHookScope = crate::d2::ContactHookScope::OptInShapes;
            let _: crate::d2::ContactResponseMode = crate::d2::ContactResponseMode::Solve;
            let _: crate::d2::ContactMassScale2d = crate::d2::ContactMassScale2d::default();
            let _: crate::d2::LockedAxes2d = crate::d2::LockedAxes2d::NONE;
            let _: crate::d2::DebugColorMode = crate::d2::DebugColorMode::Island;
            let _: crate::d2::DebugShapeMode = crate::d2::DebugShapeMode::SolidWithWireframe;
            let _ = ::core::any::type_name::<crate::d2::StepProfile2d>();
            let _ = ::core::any::type_name::<crate::d2::WorldStats2d>();
            let _ = ::core::any::type_name::<crate::d2::WorldStateDiff2d>();
            let _: fn(
                &crate::d2::World2d,
                &crate::d2::World2d,
            ) -> Option<crate::d2::WorldStateDiff2d> = crate::d2::diff_world_state_2d;
            #[cfg(feature = "f64-world")]
            {
                let _: fn(
                    &crate::d2::World2dF64,
                    &crate::d2::World2dF64,
                )
                    -> Option<crate::d2::WorldStateDiff2d<crate::math::DVec2>> =
                    crate::d2::diff_world_state_2d_f64;
                let _ = ::core::any::type_name::<crate::recording::WorldRecorder2dF64>();
                let _ = ::core::any::type_name::<crate::recording::WorldReplayer2dF64<'_>>();
                let _ = crate::recording::diff_recordings_2d_f64 as fn(&[u8], &[u8]) -> _;
                let _ = crate::live_inspector::capture_live_frame_2d_f64
                    as fn(&crate::d2::World2dF64, crate::math::DVec2, &str, f32) -> _;
            }
        }
        #[cfg(feature = "3d")]
        {
            let _: crate::d3::ContactHookScope = crate::d3::ContactHookScope::OptInShapes;
            let _: crate::d3::ContactResponseMode = crate::d3::ContactResponseMode::Solve;
            let _: crate::d3::ContactMassScale3d = crate::d3::ContactMassScale3d::default();
            let _: crate::d3::DebugColorMode = crate::d3::DebugColorMode::ShapeType;
            let _: crate::d3::DebugShapeMode = crate::d3::DebugShapeMode::Solid;
            let _ = ::core::any::type_name::<crate::d3::WorldStats3d>();
            let _ = ::core::any::type_name::<crate::d3::WorldStateDiff3d>();
            let _: fn(
                &crate::d3::World3d,
                &crate::d3::World3d,
            ) -> Option<crate::d3::WorldStateDiff3d> = crate::d3::diff_world_state_3d;
            let _ = ::core::any::type_name::<crate::delta::DeltaEncoder3dCore<crate::d3::Vec3>>();
            let _ = ::core::any::type_name::<crate::delta::DeltaDecoder3dCore<crate::d3::Vec3>>();
            let _ = crate::live_inspector::capture_live_frame_3d_relative::<crate::d3::Vec3>
                as fn(&crate::d3::World3d, crate::math::DVec3, &str, f32) -> _;
            #[cfg(feature = "f64-world")]
            {
                let _ = ::core::any::type_name::<crate::recording::WorldRecorder3dF64>();
                let _ = ::core::any::type_name::<crate::recording::WorldReplayer3dF64<'_>>();
                let _ = crate::recording::diff_recordings_3d_f64 as fn(&[u8], &[u8]) -> _;
                let _ = crate::live_inspector::capture_live_frame_3d_f64
                    as fn(&crate::d3::World3dF64, crate::math::DVec3, &str, f32) -> _;
            }
        }
    }
}
