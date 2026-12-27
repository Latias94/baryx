//! Facade allocation and steady-state regression tests.

#![forbid(unsafe_code)]

#[cfg(feature = "std")]
use baryx::core::disjoint::CountingSystem;
use std::sync::Mutex;

#[cfg(feature = "std")]
#[global_allocator]
static COUNTER: CountingSystem = CountingSystem::new();

// The counter includes other test threads, even during setup and teardown.
static MEASURE: Mutex<()> = Mutex::new(());

#[cfg(any(feature = "2d", feature = "3d"))]
mod delta_sync_regressions;
#[cfg(all(
    feature = "std",
    feature = "2d",
    feature = "3d",
    feature = "character",
    feature = "softbody",
    feature = "articulation"
))]
mod orthogonal_torture;
#[cfg(feature = "2d")]
mod parity_2d_v04;
#[cfg(feature = "softbody")]
mod softbody_tearing;
