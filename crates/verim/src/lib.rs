//! Deterministic arithmetic for a single value, a SIMD batch or a network packet.
//!
//! Use this leaf of the Baryx dependency graph directly in a game, replay validator or
//! embedded build. The physics layers share these kernels through `baryx-foundation`.
//! At native thread entry, scope [fp_guard::DeterministicFpGuard] around deterministic work.
//!
//! [Guide](https://latias94.github.io/baryx/) | [Workspace architecture](https://github.com/Latias94/baryx/blob/main/ARCHITECTURE.md)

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
