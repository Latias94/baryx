//! Pool, animate, and simulate jointed characters in a `baryx-3d` world.
//!
//! Use this extension for animation handoffs, passive falls, dual-space `PhysicsControl`
//! active ragdolls, localized hit reactions, partial limb simulation, limb detachment, and
//! closed-loop attachments. [`RagdollAsset3d`] stores a parent-first hierarchy with optional
//! mass stabilization ([`RagdollAsset3d::stabilized`]), topological constraint priorities
//! ([`RagdollAsset3d::calculate_constraint_priorities`]), and separation-based overlap
//! filtering ([`RagdollAsset3d::disable_parent_child_collisions_with_separation`]).
//!
//! ## Choosing a backend and drive
//!
//! - [`RagdollPool3d`] manages preallocated maximal-coordinate rigid ragdolls with
//!   [`RagdollMode::ActiveDrive`], dual-space [`PhysicsControlSettings3d`]
//!   ([`WorldSpaceControl3d`] + per-bone [`BoneControl3d`]), [`HitReactionBlend3d`]
//!   relaxation, runtime [`RagdollPool3d::set_subtree_mode`], and
//!   [`RagdollPool3d::detach_limb`].
//! - Enabling the `articulation` feature adds `ArticulatedRagdoll3d` with Featherstone
//!   reduced coordinates, RNEA gravity compensation, damped least-squares IK, and native
//!   world-owned closed loops via [`ClosedLoopJoint3d`] (`attach_native`, backed by
//!   `ArticulationLoopDesc3d::spherical` / `weld` and `create_articulation_loop`, with
//!   `ClosedLoopEndpoint3d::ArticulationLink` or [`ClosedLoopEndpoint3d::RigidBody`] endpoints).
//! - For `f64-world` skinning, subtract a nearby render origin before narrowing translations.
//!
//! ## Fixed tick and rollback
//!
//! Capture the pool's [participant state](baryx_core::RollbackParticipant) alongside
//! each host snapshot. Restore the world first, then use [`RagdollPool3d::restore_with_world`]
//! to check the saved joint bindings against that world before installing the pool state.
//! Call [`RagdollPool3d::step`] to publish active targets and advance
//! the world. For a shared world, call [`RagdollPool3d::prepare_step`] on every pool,
//! step the world once, then call [`RagdollPool3d::finish_step`] on every pool before
//! capturing snapshots. This reconciles any joints broken by the host step.
//!
//! ```rust
//! use baryx_3d::{BodyPose3d, PhysicsError, Quat, Vec3, World3d};
//! use baryx_core::RollbackParticipant;
//! use baryx_ragdoll::{
//!     PhysicsControlSettings3d, RagdollAsset3d, RagdollMode, RagdollPool3d, WorldSpaceControl3d,
//! };
//! # fn main() -> Result<(), PhysicsError> {
//! let mut world = World3d::new();
//! let asset = RagdollAsset3d::humanoid_preset()?
//!     .calculate_constraint_priorities(1)?
//!     .disable_parent_child_collisions_with_separation(None, 0.01)?;
//! let origin = BodyPose3d::new(Vec3::Y * 2.0, Quat::IDENTITY);
//! let mut animation = vec![origin; asset.bones().len()];
//! asset.write_bind_poses(origin, &mut animation)?;
//! let mut pool = RagdollPool3d::new(&mut world, asset, 2, origin)?;
//! let mode = RagdollMode::ActiveDrive { stiffness: 120.0, damping: 12.0, max_torque: 150.0 };
//! let slot = pool.spawn(&mut world, mode, &animation, &animation, 1.0 / 60.0)?;
//! pool.set_physics_control(
//!     slot,
//!     PhysicsControlSettings3d {
//!         enabled: true,
//!         gravity_compensation: 1.0,
//!         world_controls: vec![WorldSpaceControl3d::upright_pelvis()],
//!         bone_controls: Vec::new(),
//!     },
//! )?;
//! pool.set_world_control_poses(slot, &animation)?;
//! pool.apply_hit_reaction(&mut world, slot, 2, Vec3::Z * 4.0, 0.7, 0.25)?;
//! let mut host = baryx_3d::World3dSnapshot::default();
//! let mut payload = Vec::new();
//! world.capture_snapshot(&mut host);
//! pool.capture_state(&mut payload);
//! pool.step(&mut world, 1.0 / 60.0)?;
//! pool.project_joint_positions(&mut world, 2)?;
//! pool.validate_state(&payload)?;
//! world.restore_snapshot(&host)?;
//! pool.restore_with_world(&world, &payload)?;
//! pool.set_subtree_mode(&mut world, slot, 3, RagdollMode::Dynamic)?;
//! pool.detach_limb(&mut world, slot, 3)?;
//! pool.park(&mut world, slot)?;
//! # Ok(()) }
//! ```
//!
//! ## Errors
//!
//! Fallible asset builders, pool mutations, control setters, and step methods return
//! `baryx_3d::PhysicsError`:
//!
//! - `PhysicsError::NonFinite` on `NaN` or infinite poses, impulses, gains, or timesteps.
//! - `PhysicsError::InvalidParameter` on invalid bone hierarchies, mismatched slice lengths,
//!   out-of-range control parameters, duplicate same-tick preparations, or incompatible
//!   snapshot payloads.
//! - `PhysicsError::InvalidHandle` on out-of-range pool slots or invalid world body/link
//!   handles.
//!
//! ## Cargo features
//!
//! | Feature | Effect |
//! | --- | --- |
//! | `std` (default) | Enable native runtime SIMD detection and standard library support. |
//! | `f64-world` | Add double-precision position types alongside the f32 API. |
//! | `articulation` | Enable reduced-coordinate `ArticulatedRagdoll3d` and articulation closed loops. |
//! | `glam` | Forward `glam` math conversions through `baryx-3d` and foundation crates. |
//! | `bytemuck` | Forward `bytemuck` `Pod`/`Zeroable` derives on core math types. |
//! | `serde` | Forward `#![no_std]` zero-allocation `serde` serialization on `verim` math types. |
//!
//! [Guide](https://frankorz.com/baryx/) | [Workspace architecture](https://github.com/Latias94/baryx/blob/main/ARCHITECTURE.md)

#![no_std]
#![cfg_attr(docsrs, feature(doc_cfg))]
#![doc(html_logo_url = "https://frankorz.com/baryx/mark.svg")]
#![doc(html_favicon_url = "https://frankorz.com/baryx/mark.svg")]
#![forbid(unsafe_code)]
#![warn(missing_docs)]

extern crate alloc;

mod asset;
mod control;
mod debug;
mod drive;
mod filter;
mod mapper;
mod pose_blend;
mod recovery;
pub use pose_blend::*;
pub use recovery::*;
/// Three-dimensional bind-pose mapper.
pub type SkeletonMapper3d = SkeletonMapper;
mod math;
pub use mapper::SkeletonMapper;
mod pool;
mod preset;
mod state;

#[cfg(feature = "articulation")]
mod articulated;

#[cfg(feature = "articulation")]
pub use articulated::ArticulatedRagdoll3d;
/// Reduced-coordinate articulated ragdoll with double-precision world positions.
#[cfg(all(feature = "articulation", feature = "f64-world"))]
pub type ArticulatedRagdoll3dF64 = ArticulatedRagdoll3d<baryx_3d::DVec3>;
pub use asset::{
    AdditionalJointDesc3d, RagdollAsset3d, RagdollBoneDesc3d, RagdollDrive3d, RagdollJointDesc3d,
    RagdollJointLimits3d, RagdollMaterial3d, StabilizeParams,
};
pub use control::{
    BoneControl3d, ClosedLoopEndpoint3d, ClosedLoopJoint3d, HitReactionBlend3d,
    PhysicsControlSettings3d, WorldSpaceControl3d, attach_closed_loop_joint,
};
pub use filter::RagdollCollisionFilter;
pub use pool::{RagdollInstance3d, RagdollPool3d};
/// Ragdoll pool with double-precision world positions.
#[cfg(feature = "f64-world")]
pub type RagdollPool3dF64 = RagdollPool3d<baryx_3d::DVec3>;
pub use state::RagdollMode;

#[cfg(all(test, feature = "f64-world"))]
mod f64_alias_tests {
    use super::*;
    use alloc::vec;
    use baryx_3d::{BodyPose3d, DVec3, Quat, World3dF64};

    #[test]
    fn ragdoll_pool_f64_alias_spawns_and_steps() {
        let mut world = World3dF64::new();
        let asset = RagdollAsset3d::humanoid_preset().unwrap();
        let origin = BodyPose3d::new(DVec3::new(25_000.0, 2.0, -25_000.0), Quat::IDENTITY);
        let mut poses = vec![origin; asset.bones().len()];
        asset.write_bind_poses(origin, &mut poses).unwrap();
        let mut pool: RagdollPool3dF64 =
            RagdollPool3dF64::new(&mut world, asset, 1, origin).unwrap();
        let slot = pool
            .spawn(&mut world, RagdollMode::Dynamic, &poses, &poses, 1.0 / 60.0)
            .unwrap();
        pool.step(&mut world, 1.0 / 60.0).unwrap();
        assert_eq!(pool.instance(slot).unwrap().mode(), RagdollMode::Dynamic);
    }
}
