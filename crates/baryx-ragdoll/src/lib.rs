//! Pool, animate and simulate jointed characters in a `baryx-3d` world.
//!
//! Use this extension for animation handoffs, passive falls or active pose tracking.
//! [RagdollAsset3d] stores a parent-first hierarchy. Parking a pooled instance retains
//! its bodies and handles. Reuse pose buffers for steady-state readback. The world
//! snapshot captures occupancy, drive mode and cached targets for deterministic replay.
//!
//! ## Choosing a drive
//!
//! [RagdollMode::ActiveDrive] tracks joint-relative rotations. Supply host balance forces
//! for an upright pelvis. The `articulation` feature also exposes `ArticulatedRagdoll3d`
//! with a floating base and reduced-coordinate links. For `f64-world` skinning, subtract
//! the render origin before narrowing translations.
//!
//! ## Fixed tick
//!
//! Preallocate and register a [RagdollPool3d] before taking rollback snapshots. Use
//! [RagdollPool3d::step] to publish active targets and advance the world. With multiple
//! pools call [RagdollPool3d::prepare_step] on each, then step once. The world owns
//! swing-twist limits and collision exclusions, including during passive simulation.
//!
//! ```rust
//! use baryx_3d::{BodyPose3d, PhysicsError, Quat, Vec3, World3d};
//! use baryx_ragdoll::{RagdollAsset3d, RagdollMode, RagdollPool3d};
//! # fn main() -> Result<(), PhysicsError> {
//! let mut world = World3d::new();
//! let asset = RagdollAsset3d::humanoid_preset()?;
//! let origin = BodyPose3d::new(Vec3::Y * 2.0, Quat::IDENTITY);
//! let mut animation = vec![origin; asset.bones().len()];
//! asset.write_bind_poses(origin, &mut animation)?;
//! let mut pool = RagdollPool3d::new(&mut world, asset, 2, origin)?;
//! let slot = pool.spawn(&mut world, RagdollMode::Dynamic, &animation, &animation, 1.0 / 60.0)?;
//! pool.step(&mut world, 1.0 / 60.0)?;
//! pool.park(&mut world, slot)?;
//! # Ok(()) }
//! ```
//!
//! ## Cargo features
//!
//! | Feature | Effect |
//! | --- | --- |
//! | `std` (default) | Enable native runtime SIMD detection and standard library support. |
//! | `f64-world` | Add double-precision position types alongside the f32 API. |
//! | `articulation` | Enable reduced-coordinate trees in the selected 3D crates. |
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
mod math;
pub use mapper::SkeletonMapper;
mod pool;
mod preset;
mod state;

#[cfg(feature = "articulation")]
mod articulated;

#[cfg(feature = "articulation")]
pub use articulated::ArticulatedRagdoll3d;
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
