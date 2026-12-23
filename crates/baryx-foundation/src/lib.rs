//! Deterministic math, wide SIMD backends, `Bvh4`, `PagedCowVec`, generational IDs, and hashing.
//!
//! `baryx-foundation` is `#![no_std]` + `alloc`. All simulation arithmetic follows ADR-0001 and
//! ADR-0002 (no FMA, no OS `libm`, canonical `-0.0 -> +0.0`, and software subnormal flushing at
//! `1e-20`).

#![no_std]

extern crate alloc;
#[cfg(feature = "std")]
extern crate std;

pub mod bvh;
pub mod cow;
pub mod error;
pub mod fp_guard;
pub mod hash;
pub mod id;
pub mod math;
pub mod simd;
