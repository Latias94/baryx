//! Kinematic 2D and 3D characters with support tracking, slope limits, stairs, floor snap,
//! ledge probing, swimming buoyancy, enclosed crush detection, bidirectional knockback, and
//! contact policy hooks.
//!
//! Choose this extension to move a player against a published query view from either
//! engine. Select only the dimensions you need. A virtual character can run without a
//! rigid proxy, or drive an optional kinematic proxy via `sync_inner_body`.
//!
//! ## Tick order and command streams
//!
//! Set kinematic platform targets first. Supply ground-relative velocity, run
//! `extended_update` (or `extended_update_with` for peer characters and
//! [`CharacterContactListener`] hooks including `on_adjust_body_velocity` and
//! `on_contact_solve`), inspect `is_crushed()` when enclosed multi-plane compression occurs,
//! apply the ordered command stream (`baryx_3d::CommandBuffer3d` in 3D, covering both rigid
//! bodies and articulated links, or `baryx_2d::CommandBuffer2d` in 2D), then step the world.
//! Reuse the controller and buffers to retain sweep capacity with zero steady-state
//! allocations. For deterministic replay, capture and restore the controller as a
//! `baryx_core::RollbackParticipant` alongside the world. Compare `state_digest()`
//! independently of the world digest. Use the same fixed step for both so a
//! moving inner proxy receives its intended kinematic velocity.
//!
//! ## Local replay and wire checkpoints
//!
//! Use `capture_snapshot` and `restore_snapshot` with a reusable `CharacterSnapshot2d` or
//! `CharacterSnapshot3d` for allocation-free rollback. Use `encode_binary_state` and
//! `decode_binary_state` to exchange bytes. With `OverThresholdAction::RejectWithoutMutation`,
//! `reconcile_state` returns `ReconcileOutcome::ExceededThreshold` on a large correction
//! and leaves the predicted character unchanged.
//!
//! ## First steps
//!
//! ```rust
//! # #[cfg(feature = "3d")]
//! # fn main() -> Result<(), baryx_3d::PhysicsError> {
//! use baryx_3d::{BuoyancySurface3d, CommandBuffer3d, Vec3, World3d};
//! use baryx_character::{
//!     CharacterSettings3d, CharacterVirtual3d, KnockbackSettings, LedgeProbeSettings,
//!     SwimmingSettings, UpdateSettings,
//! };
//! let mut world = World3d::new();
//! world.sync_queries()?;
//! let settings = CharacterSettings3d {
//!     enhanced_internal_edge_removal: true,
//!     knockback: KnockbackSettings {
//!         enable_dynamic_knockback: true,
//!         ..Default::default()
//!     },
//!     ..Default::default()
//! };
//! let mut player = CharacterVirtual3d::new(settings, Vec3::Y)?;
//! let mut commands = CommandBuffer3d::default();
//! let dt = 1.0 / 60.0;
//! player.set_relative_velocity(Vec3::X)?;
//! {
//!     let view = world.query_view()?;
//!     player.extended_update(dt, -Vec3::Y * 9.81, UpdateSettings::default(), &view, &mut commands)?;
//!     let _ledge = player.probe_ledge(Vec3::X, LedgeProbeSettings::default(), &view)?;
//! }
//! let water = BuoyancySurface3d::try_new(Vec3::ZERO, Vec3::Y, 1000.0)?;
//! let swim = player.sample_swimming_state(&water, SwimmingSettings::default())?;
//! assert!(!swim.is_swimming);
//! world.apply_batch_ordered(&mut [commands])?;
//! world.step(dt)?;
//! assert!(player.position().x > 0.0);
//! # Ok(()) }
//! # #[cfg(not(feature = "3d"))]
//! # fn main() {}
//! ```
//!
//! ## Errors
//!
//! Fallible constructors, queries, shape switches, and update methods return
//! `PhysicsError` (from `baryx_2d` or `baryx_3d`):
//!
//! - `PhysicsError::NonFinite` on `NaN` or infinite positions, velocities, gravity, or
//!   timesteps.
//! - `PhysicsError::InvalidParameter` on invalid settings, out-of-range tolerances or
//!   offsets, mismatched shape palettes, or invalid snapshot bytes.
//! - `PhysicsError::InvalidHandle` when a registered inner-body proxy handle is missing
//!   or no longer matches the world.
//!
//! ## Cargo features
//!
//! | Feature | Effect |
//! | --- | --- |
//! | `std` (default) | Enable native runtime SIMD detection and standard library support. |
//! | `2d` (default) | Enable the 2D engine, platformer, and top-down controller. |
//! | `3d` (default) | Enable the 3D engine and virtual character. |
//! | `f64-world` | Add double-precision position types alongside the f32 API. |
//! | `glam` | Forward `glam` math conversions through enabled engine and foundation crates. |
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

#[cfg(any(feature = "2d", feature = "3d"))]
mod debug;
#[cfg(any(feature = "2d", feature = "3d"))]
mod motion;
#[cfg(any(feature = "2d", feature = "3d"))]
mod peer_sweep;
#[cfg(any(feature = "2d", feature = "3d"))]
mod state;

#[cfg(any(feature = "2d", feature = "3d"))]
#[macro_use]
mod api;

#[cfg(feature = "2d")]
pub mod d2;
#[cfg(feature = "3d")]
pub mod d3;

#[cfg(feature = "2d")]
pub use d2::*;
#[cfg(feature = "3d")]
pub use d3::*;
#[cfg(any(feature = "2d", feature = "3d"))]
pub use state::{
    CharacterAngular, CharacterContact, CharacterContactListener, CharacterContactSettings,
    CharacterShapeId, DefaultContactListener, GroundState, KnockbackSettings, LedgeHit,
    LedgeProbeSettings, MAX_ACTIVE_CONTACTS, SupportingPlane, SwimmingSettings, SwimmingState,
    UpdateSettings,
};
