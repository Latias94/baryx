//! Ragdoll integration and regression tests.

#![forbid(unsafe_code)]

mod anti_goodhart_invariants;
#[cfg(feature = "articulation")]
mod native_loops;
mod rollback_recovery_and_articulation_regressions;
mod scenarios;
mod v04_ragdoll_parity;
