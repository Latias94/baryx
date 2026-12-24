//! Allocation-free deterministic math, wide SIMD, and network quantization.
//!
//! All arithmetic uses separate multiply and add operations. Finite results are reproducible
//! under IEEE-754 round-to-nearest-even with gradual underflow. When embedding in a native host,
//! see [`fp_guard::DeterministicFpGuard`] for the per-thread floating-point control contract.

#![no_std]
#![warn(missing_docs)]
#![doc = include_str!("../README.md")]

#[cfg(feature = "std")]
extern crate std;

pub mod fp_guard;
pub mod math;
mod parity;
pub mod quant;
pub mod simd;

pub use math::*;
pub use parity::parity_digest;
