//! Dimension-agnostic orchestration core for Baryx (ADR-0003, ADR-0004, ADR-0007, ADR-0008).
//!
//! Houses unified handle storage, `SolverSets`, intrusive `IslandGraph`, 32-color `ConstraintGraph`,
//! Miri-clean `DisjointBodyStates`, pluggable `TaskScheduler`, Two-Tier CoW rollback snapshots,
//! and modular extension seams.

#![no_std]
#![warn(missing_docs)]

extern crate alloc;
#[cfg(feature = "std")]
extern crate std;

pub mod dim;
pub mod disjoint;
pub mod events;
pub mod extension;
pub mod graph;
pub mod island;
pub mod pair_table;
pub mod rollback;
pub mod scheduler;
pub mod solver_sets;

/// Maximum number of dense slots addressable by caller-supplied indices.
pub const MAX_DENSE_SLOTS: usize = 1 << 24;

use baryx_foundation::error::PhysicsError;

#[inline]
fn check_dense_len(len: usize) -> Result<(), PhysicsError> {
    if len > MAX_DENSE_SLOTS {
        return Err(PhysicsError::CapacityExceeded);
    }
    Ok(())
}

#[inline]
fn dense_len(index: u32) -> Result<usize, PhysicsError> {
    if index as usize >= MAX_DENSE_SLOTS {
        return Err(PhysicsError::CapacityExceeded);
    }
    Ok(index as usize + 1)
}

/// Preflight growth without changing any logical lengths or contents.
#[inline]
fn reserve_to<T>(slots: &mut alloc::vec::Vec<T>, len: usize) -> Result<(), PhysicsError> {
    slots
        .try_reserve(len.saturating_sub(slots.len()))
        .map_err(|_| PhysicsError::CapacityExceeded)
}
