//! Concrete 3D rigid-body physics engine (`World3d` and additive `World3dF64`, ADR-0002, ADR-0003).

#![no_std]
#![forbid(unsafe_code)]

extern crate alloc;

pub use baryx_core as core;
pub use baryx_foundation as foundation;
pub use baryx_geom3d as geom;

use baryx_core::dim::DimSpec;
use baryx_foundation::math::{Quat, Vec3};
use baryx_foundation::simd::{Provenance, SimdMode, runtime_provenance};

#[cfg(feature = "f64-world")]
use baryx_foundation::math::DVec3;

/// Dimension layout marker for `f32` 3D simulation.
#[derive(Copy, Clone, Debug, Default)]
pub struct Dim3f32;

impl DimSpec for Dim3f32 {
    type Pos = Vec3;
    type Vec = Vec3;
    type Rot = Quat;
}

/// Concrete `f32` 3D physics world.
///
/// Enabling `f64-world` never mutates `World3d`; it additively exposes `World3dF64`.
#[derive(Debug, Default)]
pub struct World3d {
    step_index: u64,
}

impl World3d {
    /// Creates an empty 3D physics world.
    #[inline]
    pub fn new() -> Self {
        Self::default()
    }

    /// Returns deterministic build and runtime provenance metadata.
    #[inline]
    pub fn provenance(&self) -> Provenance {
        runtime_provenance(SimdMode::Auto)
    }

    /// Current fixed simulation tick index.
    #[inline]
    pub const fn step_index(&self) -> u64 {
        self.step_index
    }
}

/// Additive hybrid double-precision (`f64` world position, `f32` local solver) 3D world.
#[cfg(feature = "f64-world")]
#[derive(Copy, Clone, Debug, Default)]
pub struct Dim3f64;

#[cfg(feature = "f64-world")]
impl DimSpec for Dim3f64 {
    type Pos = DVec3;
    type Vec = Vec3;
    type Rot = Quat;
}

/// Concrete hybrid `f64`-position 3D physics world enabled additively by `feature = "f64-world"`.
#[cfg(feature = "f64-world")]
#[derive(Debug, Default)]
pub struct World3dF64 {
    step_index: u64,
}

#[cfg(feature = "f64-world")]
impl World3dF64 {
    /// Creates an empty hybrid-precision 3D physics world.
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
