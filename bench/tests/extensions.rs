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
    let rows = extensions_smoke_records();
    let repeat = extensions_smoke_records();
    assert_eq!(rows.len(), 10);
    assert_eq!(rows.len(), repeat.len());
    for (i, (row, other)) in rows.iter().zip(&repeat).enumerate() {
        assert_eq!(row.id, format!("E{}", i + 1));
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
        if matches!(row.id, "E9" | "E10") {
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
    let get = |i: usize, key: &str| metric(&rows[i - 1], key);
    assert_eq!(get(1, "characters"), 16.);
    assert!(get(1, "climb_m") > 0.45 && get(1, "ramp_m") > 0.15 && get(1, "travel_m") > 0.5);
    assert!(get(1, "penetration_m") < 0.01 && get(1, "drift_m") < 0.025);
    assert_eq!(get(2, "vehicles"), 6.);
    assert!(get(2, "max_load_n") > 0. && get(2, "min_up") > 0.8 && get(2, "min_travel_m") > 0.5);
    assert_eq!(get(3, "ragdolls"), 6.);
    assert!(get(3, "anchor_m") < 0.05 && get(3, "drop_m") > 0.3);
    assert_eq!(get(4, "particles"), 81.);
    assert!(get(4, "sway_m") > 0.01 && get(4, "max_strain") < 0.05);
    assert_eq!(get(5, "tets"), 48.);
    assert_eq!(get(5, "inversions"), 0.);
    assert!(get(5, "max_volume_drift") < 0.02 && get(5, "min_bounce_m_s") > 0.5);
    assert_eq!(get(6, "replay_mismatches"), 0.);
    assert!(
        get(6, "min_deflection_m") > 0.015
            && get(6, "min_rebound_m_s") > 0.1
            && get(6, "min_impulse_ns") > 0.3
    );
    assert_eq!(get(7, "bodies"), 12.);
    assert!(
        get(7, "draft_error") < 0.02 && get(7, "dissipated_j") > 0. && get(7, "drag_gain_j") == 0.
    );
    assert_eq!(get(8, "planks"), 6.);
    assert!(get(8, "breaks") >= 2. && get(8, "break_ticks") >= 2. && get(8, "collapsed") >= 2.);
    assert!(get(8, "impact_tick") > 0. && get(8, "first_tick") >= get(8, "impact_tick"));
    assert_eq!(get(8, "first_tick"), get(8, "replay_tick"));
    assert!(get(9, "min_unsplit_concavity") > 0. && get(9, "arch_reduction") >= 0.9);
    assert!((2.0..=24.).contains(&get(9, "max_hulls")));
    assert!(get(10, "encoded_bytes") > 1024.);
    assert!(get(10, "encode_mib_s") > 0. && get(10, "decode_mib_s") > 0.);
    assert_eq!(get(10, "reencode_diff_bytes"), 0.);
    assert_eq!(get(10, "replay_mismatches"), 0.);
}
