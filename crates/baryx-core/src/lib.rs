//! Dimension-agnostic orchestration core for Baryx (ADR-0003, ADR-0004, ADR-0007, ADR-0008).
//!
//! Houses unified handle storage, `SolverSets`, intrusive `IslandGraph`, 32-color `ConstraintGraph`,
//! Miri-clean `DisjointBodyStates`, pluggable `TaskScheduler`, Two-Tier CoW rollback snapshots,
//! and modular extension seams.

#![no_std]

extern crate alloc;

pub mod dim;
pub mod disjoint;
pub mod extension;
pub mod scheduler;
