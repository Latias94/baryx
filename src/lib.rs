//! Thin facade crate re-exporting Baryx 2D and 3D physics engines.
//!
//! For strict 2D-only or 3D-only shipping builds, depend directly on `baryx-2d` or `baryx-3d`,
//! or enable only the `"2d"` or `"3d"` feature on `baryx`.

#![no_std]
#![forbid(unsafe_code)]

pub use baryx_core as core;
pub use baryx_foundation as foundation;

/// 2D rigid-body physics and geometry re-exports.
#[cfg(feature = "2d")]
pub use baryx_2d as d2;

/// 3D rigid-body physics and geometry re-exports.
#[cfg(feature = "3d")]
pub use baryx_3d as d3;

/// Optional composable 2D/3D kinematic virtual character controller (`CharacterVirtual`).
#[cfg(feature = "character")]
pub use baryx_character as character;

/// Optional composable 3D wheeled vehicle suspension and tire extension.
#[cfg(feature = "vehicle")]
pub use baryx_vehicle as vehicle;

/// Optional composable 3D multi-body ragdoll and active-pose extension.
#[cfg(feature = "ragdoll")]
pub use baryx_ragdoll as ragdoll;

#[cfg(feature = "2d")]
pub use baryx_2d::geom as geom2d;
#[cfg(feature = "3d")]
pub use baryx_3d::geom as geom3d;
pub use baryx_foundation::math;
