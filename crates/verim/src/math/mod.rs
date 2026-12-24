//! Deterministic math types, scalar IEEE-754 primitives, and lane-wise transcendentals.

#[cfg(feature = "glam")]
mod interop;
mod mat4;
mod scalar;
mod transcendental;
mod trig;
mod types;

pub use mat4::Mat4;
pub use scalar::*;
pub use transcendental::*;
pub use trig::*;
pub use types::*;
