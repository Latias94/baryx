//! Soft body allocation and steady-state regression tests.

#![forbid(unsafe_code)]
#![cfg(feature = "std")]

use baryx_core::disjoint::CountingSystem;
use std::sync::Mutex;

#[global_allocator]
static COUNTER: CountingSystem = CountingSystem::new();

// The counter includes other test threads, even during setup and teardown.
static MEASURE: Mutex<()> = Mutex::new(());

mod cloth;
#[cfg(feature = "std")]
mod field_forces_alloc;
#[cfg(feature = "std")]
mod steady_alloc;
