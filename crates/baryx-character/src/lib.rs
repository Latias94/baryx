//! Kinematic characters with support tracking, slope limits, stairs and floor snap.
//!
//! Choose this extension to move a player against a published query view from either
//! engine. Select only the dimensions you need. A virtual character can run without a
//! rigid proxy. Register a kinematic proxy if other bodies should see it.
//!
//! ## Tick order
//!
//! Set platform targets first. Supply ground-relative velocity, run `extended_update` (or
//! `extended_update_with` for character-vs-character peers and contact policy hooks),
//! apply the ordered command stream, then step the world. Reuse the controller and
//! buffers to retain sweep capacity. For deterministic replay, snapshot externally owned
//! controllers alongside the world and notify them when shifting the origin.
//!
//! ## First steps
//!
//! ```rust
//! # #[cfg(feature = "3d")]
//! # fn main() -> Result<(), baryx_3d::PhysicsError> {
//! use baryx_3d::{CommandBuffer3d, Vec3, World3d};
//! use baryx_character::{CharacterSettings3d, CharacterVirtual3d, UpdateSettings};
//! let mut world = World3d::new();
//! world.sync_queries()?;
//! let mut player = CharacterVirtual3d::new(CharacterSettings3d::default(), Vec3::Y)?;
//! let mut commands = CommandBuffer3d::default();
//! let dt = 1.0 / 60.0;
//! player.set_relative_velocity(Vec3::X)?;
//! player.extended_update(dt, -Vec3::Y * 9.81, UpdateSettings::default(),
//!                        &world.query_view()?, &mut commands)?;
//! world.apply_batch_ordered(&mut [commands])?;
//! world.step(dt)?;
//! assert!(player.position().x > 0.0);
//! # Ok(()) }
//! # #[cfg(not(feature = "3d"))]
//! # fn main() {}
//! ```
//!
//! ## Cargo features
//!
//! | Feature | Effect |
//! | --- | --- |
//! | `std` (default) | Enable native runtime SIMD detection and standard library support. |
//! | `2d` (default) | Enable the 2D engine, platformer and top-down controller. |
//! | `3d` (default) | Enable the 3D engine and virtual character. |
//! | `f64-world` | Add double-precision position types alongside the f32 API. |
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
