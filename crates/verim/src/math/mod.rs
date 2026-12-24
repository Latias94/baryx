//! Deterministic math types, scalar IEEE-754 primitives, and lane-wise transcendentals.

mod dmat;
mod dmat3;
mod dmat4;
mod dquat;
mod dvec;
#[cfg(feature = "glam")]
mod interop;
mod mat4;
mod scalar;
mod transcendental;
mod trig;
mod types;

pub use dmat3::DMat3;
pub use dmat4::DMat4;
pub use dquat::DQuat;
pub use dvec::DVec4;
pub use mat4::Mat4;
pub use scalar::*;
pub use transcendental::*;
pub use trig::*;
pub use types::*;
