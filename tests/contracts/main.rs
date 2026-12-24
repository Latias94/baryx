//! Unified 2D/3D integration contract suite (single linked binary, domain submodules).
//!
//! Covers:
//! - Ordered command submission across producer and solver thread counts.
//! - `lifecycle_matrix`: 2D/3D Cartesian sleep/static/origin/snapshot & event-continuity contracts.
//! - `stateful_fuzz`: SplitMix64 interleaved sequence fuzzing, Jolt-style Contact/Sensor pairing,
//!   teardown zero-leak checks, rollback replay, and cross-SIMD bit-exactness.
//! - `hostile_input`: Box2D-style NaN/Inf/out-of-range/stale-handle atomic rejection gauntlet.
//! - `physics_laws`: analytical kinematics, restitution energy bounds, momentum, friction, and
//!   optional `f64-world` large-coordinate precision parity.

#![cfg(all(feature = "std", feature = "2d", feature = "3d"))]
#![forbid(unsafe_code)]

mod command_buffer;
mod hostile_input;
mod lifecycle_matrix;
mod physics_laws;
mod stateful_fuzz;

pub(crate) const DT: f32 = 1.0 / 60.0;
