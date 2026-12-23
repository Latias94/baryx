//! Composable deterministic 2D and 3D `CharacterVirtual` controllers (ADR-0010).

#![no_std]
#![forbid(unsafe_code)]
#![warn(missing_docs)]

extern crate alloc;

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
pub use state::{CharacterContact, CharacterShapeId, GroundState, UpdateSettings};
