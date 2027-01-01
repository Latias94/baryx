//! Integration tests for 3D rigid-body dynamics.

#![forbid(unsafe_code)]

mod anti_goodhart_invariants;
#[cfg(feature = "articulation")]
mod articulation_lifecycle_oracles;
mod binary_state;
mod ccd_rollback_and_persistence_oracles;
mod contact_sleep_and_streaming_regressions;
mod host_debug_and_ffi_layout_regressions;
mod passive_friction;
mod physics_3d_gates;
mod rain_churn;
mod rotated_stack_oracles;
mod solver_restitution_and_terrain_regressions;
mod spatial_queries_and_commands_3d;
mod tumbler;
mod v04_parity_full;

// Keep non-std cases from mixed suites when the alloc binary is disabled.
#[cfg(not(feature = "std"))]
#[path = "../alloc/analytic_shapes_and_compounds.rs"]
mod analytic_shapes_and_compounds;
mod body_proxy;
#[cfg(not(feature = "std"))]
#[path = "../alloc/buoyancy.rs"]
mod buoyancy;
#[cfg(not(feature = "std"))]
#[path = "../alloc/netcode_reconcile.rs"]
mod netcode_reconcile;
#[cfg(not(feature = "std"))]
#[path = "../alloc/solver_joints_and_articulation_gates.rs"]
mod solver_joints_and_articulation_gates;
#[cfg(not(feature = "std"))]
#[path = "../alloc/v05_cable_winch.rs"]
mod v05_cable_winch;
#[cfg(not(feature = "std"))]
#[path = "../alloc/v05_core_streaming_broadphase.rs"]
mod v05_core_streaming_broadphase;
#[cfg(not(feature = "std"))]
#[path = "../alloc/v05_destruction_debris.rs"]
mod v05_destruction_debris;
#[cfg(not(feature = "std"))]
#[path = "../alloc/v05_phase_h2_ccd_sleep.rs"]
mod v05_phase_h2_ccd_sleep;
#[cfg(not(feature = "std"))]
#[path = "../alloc/v05_physics_areas.rs"]
mod v05_physics_areas;
#[cfg(not(feature = "std"))]
#[path = "../alloc/world_core_edge_cases.rs"]
mod world_core_edge_cases;
