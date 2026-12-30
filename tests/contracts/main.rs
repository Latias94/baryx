//! Unified 2D/3D integration contract suite (single linked binary, domain submodules).
//!
//! Covers:
//! - Ordered command submission across producer and solver thread counts.
//! - `ccd_dynamics`: 2D/3D bullet rolling under gravity, ramps, sliding friction, dynamic momentum
//!   transfer, and thin-wall anti-tunneling.
//! - `contact_mechanics`: 3D multi-point torsional friction, turntable coupling, single-point
//!   spin/rolling isolation, inclined-plane static/kinetic friction, tall stacks, and restitution.
//! - `joint_stability`: 2D/3D catenary bridges (Revolute, Spherical, wide PinKernel), loaded decks,
//!   undamped pendulum energy passivity, high mass ratios, and driven joints.
//! - `lifecycle_matrix`: 2D/3D Cartesian sleep/static/origin/snapshot & event-continuity contracts.
//! - `snapshot_algebra` checks byte-exact rollback, binary replay, and large-world rebasing.
//! - `stateful_fuzz`: SplitMix64 interleaved sequence fuzzing, Jolt-style Contact/Sensor pairing,
//!   teardown zero-leak checks, rollback replay, and cross-SIMD bit-exactness.
//! - `hostile_input`: Box2D-style NaN/Inf/out-of-range/stale-handle atomic rejection gauntlet.
//! - `physics_invariants` covers per-tick progress, penetration, rolling, settling and seeded CCD scenarios.
//! - `physics_laws`: analytical kinematics, restitution energy bounds, momentum, friction, and
//!   optional `f64-world` large-coordinate precision parity.
//! - `passivity_and_dos`: mechanical energy bounds, worst-case workloads, and archive limits.
//! - `binary_compat_fuzz`: frozen `BARYXWLD` v1 golden compatibility corpus, header/section
//!   framing matrix, `BARYXMSH` hostile mesh corpus, OOM-bomb bounds, real-extension atomicity,
//!   and deterministic BLAKE3-reframed hostile mutation fuzzing.

#![cfg(all(feature = "std", feature = "2d", feature = "3d"))]
#![forbid(unsafe_code)]

mod behavior_zoo;
mod binary_compat_fuzz;
mod ccd_dynamics;
mod command_buffer;
mod contact_mechanics;
mod debug_stack_budget;
mod hostile_input;
mod joint_stability;
mod lifecycle_matrix;
mod passivity_and_dos;
mod physics_invariants;
mod physics_laws;
mod reelback_integration;
mod shape_lifecycle_matrix;
mod snapshot_algebra;
mod stateful_fuzz;
mod voxel_halo_and_empty;

pub(crate) const DT: f32 = 1.0 / 60.0;
