//! Deterministic math, wide SIMD backends, `Bvh4` primitives, generational IDs, and errors.
//!
//! `baryx-foundation` is `#![no_std]` + `alloc` with zero mandatory third-party dependencies.
//! All simulation arithmetic follows ADR-0001 and ADR-0002 (no FMA, no OS `libm`, canonical
//! `-0.0 -> +0.0`, and software subnormal flushing at `1e-20`).

#![no_std]

extern crate alloc;

pub mod error;
pub mod fp_guard;
pub mod id;
pub mod math;
pub mod simd;
