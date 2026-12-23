//! Data-only dimension layout specification trait (`DimSpec`, ADR-0003).

/// Data-only marker trait parameterizing `WorldCore<D>` without introducing hot-loop generics.
pub trait DimSpec: 'static {
    /// World-space position type (`Vec2`/`DVec2`/`Vec3`/`DVec3`).
    type Pos: Copy + Default;
    /// Local `f32` vector type (`Vec2`/`Vec3`).
    type Vec: Copy + Default;
    /// Local `f32` rotation type (`Rot2`/`Quat`).
    type Rot: Copy + Default;
}
