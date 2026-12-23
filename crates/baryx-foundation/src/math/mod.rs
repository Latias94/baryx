//! Route-A deterministic POD math types, scalar IEEE-754 primitives, and Cephes SIMD trig.

#[cfg(feature = "glam")]
mod interop;
mod scalar;
mod trig;
mod types;

pub use scalar::*;
pub use trig::*;
pub use types::*;
