//! Route-A `#[repr(C)]` deterministic POD math value types (ADR-0001, ADR-0002).

mod aabb;
mod mat;
mod rot;
mod transform;
mod vec;

#[cfg(test)]
mod tests;

pub use super::dvec::{DVec2, DVec3};
pub use aabb::{Aabb2, Aabb3};
pub use mat::{Mat2, Mat3, SymMat2, SymMat3, build_orthonormal_basis};
pub use rot::{Quat, Rot2};
pub use transform::{Transform2, Transform3, WorldTransform2F64, WorldTransform3F64};
pub use vec::{Vec2, Vec3, Vec4};
