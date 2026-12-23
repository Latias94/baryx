//! Data-only dimension layout specification trait (`DimSpec`, ADR-0003).

/// Data-only marker trait parameterizing `WorldCore<D>` without introducing hot-loop generics.
///
/// ```compile_fail
/// struct External;
/// impl baryx_core::dim::DimSpec for External {
///     type Pos = ();
///     type Vec = ();
///     type Rot = ();
/// }
/// ```
pub trait DimSpec: sealed::Sealed + 'static {
    /// World-space position type (`Vec2`/`DVec2`/`Vec3`/`DVec3`).
    type Pos: Copy + Default;
    /// Local `f32` vector type (`Vec2`/`Vec3`).
    type Vec: Copy + Default;
    /// Local `f32` rotation type (`Rot2`/`Quat`).
    type Rot: Copy + Default;
}

mod sealed {
    pub trait Sealed {}
}
use baryx_foundation::math::{DVec2, DVec3, Quat, Rot2, Vec2, Vec3};
/// Dimension layout marker for `f32` 2D simulation.
#[derive(Copy, Clone, Debug, Default)]
pub struct Dim2f32;

impl DimSpec for Dim2f32 {
    type Pos = Vec2;
    type Vec = Vec2;
    type Rot = Rot2;
}

/// Additive hybrid double-precision (`f64` world position, `f32` local solver) 2D marker.
#[derive(Copy, Clone, Debug, Default)]
pub struct Dim2f64;

impl DimSpec for Dim2f64 {
    type Pos = DVec2;
    type Vec = Vec2;
    type Rot = Rot2;
}

impl sealed::Sealed for Dim2f32 {}
impl sealed::Sealed for Dim2f64 {}
/// Dimension layout marker for `f32` 3D simulation.
#[derive(Copy, Clone, Debug, Default)]
pub struct Dim3f32;

impl DimSpec for Dim3f32 {
    type Pos = Vec3;
    type Vec = Vec3;
    type Rot = Quat;
}

/// Additive hybrid double-precision (`f64` world position, `f32` local solver) 3D world.
#[derive(Copy, Clone, Debug, Default)]
pub struct Dim3f64;

impl DimSpec for Dim3f64 {
    type Pos = DVec3;
    type Vec = Vec3;
    type Rot = Quat;
}

impl sealed::Sealed for Dim3f32 {}
impl sealed::Sealed for Dim3f64 {}
