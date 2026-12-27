//! Character controller allocation and steady-state regression tests.

#![forbid(unsafe_code)]
#![cfg(all(feature = "std", any(feature = "2d", feature = "3d")))]

use baryx_core::disjoint::CountingSystem;
use std::sync::Mutex;

#[global_allocator]
static COUNTER: CountingSystem = CountingSystem::new();

// The counter includes other test threads, even during setup and teardown.
static MEASURE: Mutex<()> = Mutex::new(());

#[cfg(all(feature = "std", feature = "3d"))]
mod dense_sweeps;
#[cfg(all(feature = "std", any(feature = "2d", feature = "3d")))]
mod steady_state;
#[cfg(all(feature = "3d", feature = "std"))]
mod v05_character_3a;
