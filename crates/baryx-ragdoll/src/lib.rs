//! Composable 3D ragdolls built on the public Baryx world APIs (ADR-0013).
//!
//! Preallocate and register a [RagdollPool3d] before taking rollback snapshots. Use
//! [RagdollPool3d::step] to run the pool's drives, swing limits and contact filter,
//! or compose those stages with other gameplay extensions on the same world.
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

#![no_std]
#![forbid(unsafe_code)]
#![warn(missing_docs)]

extern crate alloc;

mod asset;
mod drive;
mod filter;
mod math;
mod pool;
mod preset;
mod state;

#[cfg(feature = "articulation")]
mod articulated;

#[cfg(feature = "articulation")]
pub use articulated::ArticulatedRagdoll3d;
pub use asset::{
    RagdollAsset3d, RagdollBoneDesc3d, RagdollDrive3d, RagdollJointDesc3d, RagdollJointLimits3d,
    RagdollMaterial3d,
};
pub use filter::RagdollCollisionFilter;
pub use pool::{RagdollInstance3d, RagdollPool3d};
pub use state::RagdollMode;
