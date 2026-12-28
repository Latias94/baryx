//! A single process-wide allocator audit so parallel libtest cases cannot skew the counts.
#![forbid(unsafe_code)]
#![cfg(feature = "extensions")]

use baryx_bench::{ExtensionRecord, extensions_smoke_records};

fn metric(row: &ExtensionRecord, key: &str) -> f64 {
    row.metrics
        .iter()
        .find(|(name, _)| *name == key)
        .unwrap_or_else(|| panic!("{} missing {key}", row.id))
        .1
}

#[test]
fn quick_physics_is_stable_repeatable_and_allocation_free_after_warmup() {
    const EXPECTED_IDS: [&str; 16] = [
        "E1", "E2", "E3", "E4", "E5", "E6", "E7", "E8", "E9", "E10", "E11", "E12", "E13", "E14",
        "E15", "V1",
    ];
    let rows = extensions_smoke_records();
    let repeat = extensions_smoke_records();
    assert_eq!(rows.len(), EXPECTED_IDS.len());
    assert_eq!(rows.len(), repeat.len());
    for (expected_id, (row, other)) in EXPECTED_IDS.into_iter().zip(rows.iter().zip(&repeat)) {
        assert_eq!(row.id, expected_id);
        assert!(row.stable && other.stable, "{row:?} / {other:?}");
        if row.id == "E10" {
            let deterministic = |r: &ExtensionRecord| {
                r.metrics
                    .iter()
                    .filter(|(k, _)| *k != "encode_mib_s" && *k != "decode_mib_s")
                    .copied()
                    .collect::<Vec<_>>()
            };
            assert_eq!(deterministic(row), deterministic(other), "E10");
        } else {
            assert_eq!(row.metrics, other.metrics, "{}", row.id);
        }
        assert_eq!(row.active_cores, 1);
        assert_eq!(row.ms_times_cores, row.p50_ms);
        assert!(
            row.samples >= 2 && row.p50_ms > 0. && row.p99_ms >= row.p50_ms && row.mean_ms > 0.
        );
        if matches!(row.id, "E9" | "E10" | "V1") {
            assert!(row.peak_calls > 0 && row.allocations + row.reallocations >= row.peak_calls);
        } else {
            assert_eq!(
                (row.allocations, row.reallocations, row.peak_calls),
                (0, 0, 0),
                "{row:?}"
            );
        }
    }
    // Require positive observations of the intended events as well as upper bounds.
    let by_id = |id: &str| {
        rows.iter()
            .find(|r| r.id == id)
            .unwrap_or_else(|| panic!("missing record {id}"))
    };
    let get = |id: &str, key: &str| metric(by_id(id), key);
    assert_eq!(get("E1", "characters"), 16.);
    assert!(
        get("E1", "climb_m") > 0.45 && get("E1", "ramp_m") > 0.15 && get("E1", "travel_m") > 0.5
    );
    assert!(get("E1", "penetration_m") < 0.01 && get("E1", "drift_m") < 0.025);
    assert_eq!(get("E2", "vehicles"), 6.);
    assert!(
        get("E2", "max_load_n") > 0.
            && get("E2", "min_up") > 0.8
            && get("E2", "min_travel_m") > 0.5
    );
    assert_eq!(get("E3", "ragdolls"), 6.);
    assert!(get("E3", "anchor_m") < 0.05 && get("E3", "drop_m") > 0.3);
    assert_eq!(get("E4", "particles"), 81.);
    assert!(get("E4", "sway_m") > 0.01 && get("E4", "max_strain") < 0.05);
    assert_eq!(get("E5", "tets"), 48.);
    assert_eq!(get("E5", "inversions"), 0.);
    assert!(get("E5", "max_volume_drift") < 0.02 && get("E5", "min_bounce_m_s") > 0.5);
    assert_eq!(get("E6", "replay_mismatches"), 0.);
    assert!(
        get("E6", "min_deflection_m") > 0.015
            && get("E6", "min_rebound_m_s") > 0.1
            && get("E6", "min_impulse_ns") > 0.3
    );
    assert_eq!(get("E7", "bodies"), 12.);
    assert!(
        get("E7", "draft_error") < 0.02
            && get("E7", "dissipated_j") > 0.
            && get("E7", "drag_gain_j") == 0.
    );
    assert_eq!(get("E8", "planks"), 6.);
    assert!(
        get("E8", "breaks") >= 2. && get("E8", "break_ticks") >= 2. && get("E8", "collapsed") >= 2.
    );
    assert!(get("E8", "impact_tick") > 0. && get("E8", "first_tick") >= get("E8", "impact_tick"));
    assert_eq!(get("E8", "first_tick"), get("E8", "replay_tick"));
    assert!(get("E9", "min_unsplit_concavity") > 0. && get("E9", "arch_reduction") >= 0.9);
    assert!((2.0..=24.).contains(&get("E9", "max_hulls")));
    assert!(get("E10", "encoded_bytes") > 1024.);
    assert!(get("E10", "encode_mib_s") > 0. && get("E10", "decode_mib_s") > 0.);
    assert_eq!(get("E10", "reencode_diff_bytes"), 0.);
    assert_eq!(get("E10", "replay_mismatches"), 0.);
    assert!(get("E11", "max_penetration_m") <= 0.002);
    assert!(get("E11", "min_layer_sep_m") > 0. && get("E11", "layer_penetrations") == 0.);
    assert!(get("E11", "max_strand_stretch") < 0.02 && get("E11", "sway_m") > 0.02);
    assert!(
        get("E11", "angle_limits") > 0.
            && get("E11", "angle_limit_activations") > 0.
            && get("E11", "max_angle_violation_rad") <= 0.03
    );
    assert_eq!(get("E11", "replay_mismatches"), 0.);
    assert!(get("E12", "min_chassis_y_m") > 0.35 && get("E12", "aero_load_delta_n") > 1500.);
    assert!(get("E12", "min_travel_m") > 5.0 && get("E12", "peak_aligning_nm") > 0.);
    assert!(get("E12", "min_rubble_contacts") >= 1. && get("E12", "min_abs_activations") >= 1.);
    assert_eq!(get("E12", "replay_mismatches"), 0.);
    assert!(get("E13", "pivot_sep_m") < 0.02 && get("E13", "loop_sep_m") < 0.03);
    assert!(get("E13", "arm_sag_m") < 1.0e-3 && get("E13", "ik_err_m") < 1.0e-3);
    assert!(
        get("E13", "min_ik_iterations") >= 1.
            && get("E13", "ik_iterations") >= 64.
            && get("E13", "min_ik_delta_norm") > 0.05
    );
    assert_eq!(get("E13", "replay_mismatches"), 0.);
    assert_eq!(get("E14", "capacity_errors"), 0.);
    assert_eq!(get("E14", "replay_mismatches"), 0.);
    assert!(get("E14", "live_snapshots") >= 36.);
    assert!(get("E14", "sleep_events") > 0. && get("E14", "wake_events") > 0.);
    assert!(get("E14", "verified_replay_ticks") >= 80.);
    assert!(
        get("E15", "cradle_transfer") >= 0.90
            && get("E15", "path_err_m") < 0.005
            && get("E15", "path_travel_m") >= 0.5
    );
    assert!(get("E15", "roly_up_y") > 0.95 && get("E15", "exposed_speed_m_s") > 1.0);
    assert_eq!(get("E15", "blast_deterministic"), 1.);
    assert_eq!(get("E15", "shielded_speed_m_s"), 0.);
    assert!(get("E15", "car2d_x_m") > 6.5 && get("E15", "car2d_y_m") > 1.35);
    assert_eq!(get("E15", "replay_mismatches"), 0.);
    assert_eq!(get("V1", "false_hole_hits"), 0.);
    assert_eq!(get("V1", "solid_probe_hits"), 14.);
    assert_eq!(get("V1", "fast_sat_ok"), 1.);
    assert_eq!(get("V1", "blob_roundtrip_ok"), 1.);
    assert!(
        get("V1", "torus_meshcut_bloat") >= 0.85
            && get("V1", "torus_voxel_bloat") >= 0.85
            && get("V1", "arch_meshcut_bloat") >= 0.85
    );
    assert!(get("V1", "torus_meshcut_bloat") <= 1.09 && get("V1", "torus_voxel_bloat") <= 1.12);
    assert!(
        (get("V1", "arch_meshcut_bloat") - 1.0).abs() < 0.01
            && (get("V1", "arch_voxel_bloat") - 1.0).abs() < 0.01
    );
}
