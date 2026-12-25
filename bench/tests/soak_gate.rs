//! Isolated integration test for the long-horizon open-world soak gate.
//!
//! Kept in its own test binary so the process-wide `CountingSystem` allocator
//! observes zero cross-test noise during steady-state allocation audits.
#![forbid(unsafe_code)]

use baryx::d3::SimdMode;
use baryx_bench::{SMOKE_SOAK_TICKS, run_soak};

#[test]
fn open_world_soak_smoke_holds_all_four_flat_drift_curves() {
    let report = run_soak(SMOKE_SOAK_TICKS, SimdMode::Auto);
    assert!(
        report.simulation_ok,
        "simulation invariants failed: rollback_mismatches={}, churn=({}, {}), chunks={}, shifts={}, rollbacks={}",
        report.rollback_mismatches,
        report.churn_recycled_3d,
        report.churn_recycled_2d,
        report.chunk_rotations,
        report.origin_shifts,
        report.rollback_cycles,
    );
    assert!(
        report.alloc_flat,
        "steady-state allocations leaked: allocs={}, reallocs={}",
        report.total_steady_allocs, report.total_steady_reallocs,
    );
    assert!(
        report.query_flat,
        "query latency degraded: 3D early={:.2}us late={:.2}us, 2D early={:.2}us late={:.2}us",
        report.early_ray3d_median_us,
        report.late_ray3d_median_us,
        report.early_ray2d_median_us,
        report.late_ray2d_median_us,
    );
    assert!(
        report.watermark_flat,
        "watermarks grew: bodies3d {}->{}, slot3d {}->{}, slot2d {}->{}, tier1_bytes {}->{}",
        report.early_max_bodies_3d,
        report.late_max_bodies_3d,
        report.early_max_slot_3d,
        report.late_max_slot_3d,
        report.early_max_slot_2d,
        report.late_max_slot_2d,
        report.early_max_tier1_bytes,
        report.late_max_tier1_bytes,
    );
    assert!(
        report.sleeper_flat,
        "sleepers unstable: drift3d={:.6}m drift2d={:.6}m wakes3d={} wakes2d={}",
        report.max_sleeper_drift_3d_m,
        report.max_sleeper_drift_2d_m,
        report.spurious_wakes_3d,
        report.spurious_wakes_2d,
    );
    assert!(report.passed());
}
