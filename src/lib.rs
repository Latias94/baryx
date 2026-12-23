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
