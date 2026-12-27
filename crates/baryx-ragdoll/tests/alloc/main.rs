//! Ragdoll allocation and steady-state regression tests.

#![forbid(unsafe_code)]
#![cfg(feature = "std")]

use baryx_core::disjoint::CountingSystem;
use std::sync::Mutex;

#[global_allocator]
static COUNTER: CountingSystem = CountingSystem::new();

// The counter includes other test threads, even during setup and teardown.
static MEASURE: Mutex<()> = Mutex::new(());

#[cfg(feature = "std")]
mod allocations;
#[cfg(feature = "std")]
mod v05_ragdoll_3a;
