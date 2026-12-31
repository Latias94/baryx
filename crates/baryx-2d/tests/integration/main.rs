//! Integration tests for 2D rigid-body dynamics.

#![forbid(unsafe_code)]

mod anti_goodhart_invariants;
mod audit;
mod binary_state;
mod broadphase_and_contact_regressions_2d;
mod contact_hooks;
mod host_ccd_and_joint_regressions;
mod host_motion;
mod impact_lifecycle_and_joints;
mod physics_2d_gates;
mod solver_and_joints_2d;
mod spatial_and_solver_determinism_2d;
#[cfg(feature = "std")]
mod v04_parity_full;
mod world_interactions;
mod world_seams;

// Keep non-std cases from mixed suites when the alloc binary is disabled.
#[cfg(not(feature = "std"))]
#[path = "../alloc/netcode_reconcile.rs"]
mod netcode_reconcile;
#[cfg(not(feature = "std"))]
#[path = "../alloc/symmetry_2d_regressions.rs"]
mod symmetry_2d_regressions;
#[cfg(not(feature = "std"))]
#[path = "../alloc/transactional_sleep_and_f64_regressions.rs"]
mod transactional_sleep_and_f64_regressions;
