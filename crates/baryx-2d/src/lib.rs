//! Concrete 2D rigid-body physics engine (`World2d` and additive `World2dF64`, ADR-0002, ADR-0003).

#![no_std]
#![forbid(unsafe_code)]

extern crate alloc;

pub use baryx_core as core;
pub use baryx_foundation as foundation;
pub use baryx_geom2d as geom;

use baryx_core::dim::DimSpec;
use baryx_foundation::math::{Rot2, Vec2};
use baryx_foundation::simd::{Provenance, default_provenance};

#[cfg(feature = "f64-world")]
use baryx_foundation::math::DVec2;

/// Dimension layout marker for `f32` 2D simulation.
#[derive(Copy, Clone, Debug, Default)]
pub struct Dim2f32;

impl DimSpec for Dim2f32 {
    type Pos = Vec2;
    type Vec = Vec2;
    type Rot = Rot2;
}

/// Concrete `f32` 2D physics world.
///
/// Enabling `f64-world` never mutates `World2d`; it additively exposes `World2dF64`.
#[derive(Debug, Default)]
pub struct World2d {
    step_index: u64,
}

impl World2d {
    /// Creates an empty 2D physics world.
    #[inline]
    pub fn new() -> Self {
        Self::default()
    }

    /// Returns deterministic build and runtime provenance metadata.
    #[inline]
    pub const fn provenance(&self) -> Provenance {
        default_provenance()
    }

    /// Current fixed simulation tick index.
    #[inline]
    pub const fn step_index(&self) -> u64 {
        self.step_index
    }
}

/// Additive hybrid double-precision (`f64` world position, `f32` local solver) 2D world.
#[cfg(feature = "f64-world")]
#[derive(Copy, Clone, Debug, Default)]
pub struct Dim2f64;

#[cfg(feature = "f64-world")]
impl DimSpec for Dim2f64 {
    type Pos = DVec2;
    type Vec = Vec2;
    type Rot = Rot2;
}

/// Concrete hybrid `f64`-position 2D physics world enabled additively by `feature = "f64-world"`.
#[cfg(feature = "f64-world")]
#[derive(Debug, Default)]
pub struct World2dF64 {
    step_index: u64,
}

#[cfg(feature = "f64-world")]
impl World2dF64 {
    /// Creates an empty hybrid-precision 2D physics world.
    #[inline]
    pub fn new() -> Self {
        Self::default()
    }

    /// Current fixed simulation tick index.
    #[inline]
    pub const fn step_index(&self) -> u64 {
        self.step_index
    }
}
