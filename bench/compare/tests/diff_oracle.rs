//! Integration tests for `--diff-oracle` scene generation, cross-engine parity,
//! and automatic delta-debugging shrinking.

use baryx_compare::diff_oracle::{
    DiffOracleConfig, DimSelection, RefBackend,
    compare::{shrink_scene_2d, shrink_scene_3d},
    run_oracle,
    scene::{Category, generate_2d, generate_3d},
};

#[test]
fn diff_oracle_smoke_seeds_pass_both_dimensions() {
    let cfg = DiffOracleConfig {
        seeds: 4,
        seed_start: 0,
        dim: DimSelection::Both,
        shrink: true,
        json: false,
        ref_backend: RefBackend::Rapier,
        jolt_bin: None,
        box2d_bin: None,
    };
    let report = run_oracle(&cfg).expect("oracle run succeeded");
    assert_eq!(report.total_cases, 4 * 4 * 2);
    for c in &report.cases {
        assert!(
            c.summary.passed,
            "failed dim={} seed={} cat={} ref={}: {:?} shrunk={:?}",
            c.dim, c.seed, c.category, c.ref_engine, c.summary.reasons, c.shrunk
        );
    }
}

#[test]
fn delta_shrinker_reduces_3d_sim_to_minimal_2_body_repro() {
    let scene = generate_3d(7, Category::DropBounce);
    assert!(scene.bodies.len() >= 6);
    // Inject synthetic failure triggered only by dynamic body id == 4 at tick >= 17.
    let shrunk = shrink_scene_3d(&scene, "synthetic", |probe| {
        if probe.ticks >= 17 && probe.bodies.iter().any(|b| b.id == 4) {
            Some("synthetic body 4 failure at tick >= 17".into())
        } else {
            None
        }
    });
    assert_eq!(shrunk.shrunk_bodies, 2, "expected floor + 1 dynamic body");
    assert_eq!(shrunk.shrunk_ticks, 17);
    assert!(shrunk.json.contains("\"id\":4"));
    assert!(shrunk.rust_snippet.contains("World3d::try_with_config"));
}

#[test]
fn delta_shrinker_reduces_3d_queries_to_single_shape_and_single_query() {
    let scene = generate_3d(3, Category::SpatialQueries);
    assert_eq!(scene.queries.len(), 100);
    assert!(scene.bodies.len() >= 10);
    // Inject synthetic failure triggered only when body id == 5 and query index 42's origin appear.
    let target_origin = match &scene.queries[42] {
        baryx_compare::diff_oracle::scene::QuerySpec3d::Raycast { origin, .. }
        | baryx_compare::diff_oracle::scene::QuerySpec3d::CapsuleSweep { origin, .. } => *origin,
    };
    let shrunk = shrink_scene_3d(&scene, "synthetic", |probe| {
        let has_body = probe.bodies.iter().any(|b| b.id == 5);
        let has_query = probe.queries.iter().any(|q| match q {
            baryx_compare::diff_oracle::scene::QuerySpec3d::Raycast { origin, .. }
            | baryx_compare::diff_oracle::scene::QuerySpec3d::CapsuleSweep { origin, .. } => {
                *origin == target_origin
            }
        });
        if has_body && has_query {
            Some("synthetic single-query mismatch".into())
        } else {
            None
        }
    });
    assert_eq!(shrunk.shrunk_queries, 1);
    assert_eq!(shrunk.shrunk_bodies, 1);
    assert!(shrunk.json.contains("\"id\":5"));
}

#[test]
fn delta_shrinker_reduces_2d_queries_to_single_shape_and_single_query() {
    let scene = generate_2d(5, Category::SpatialQueries);
    assert_eq!(scene.queries.len(), 100);
    let target_origin = match &scene.queries[77] {
        baryx_compare::diff_oracle::scene::QuerySpec2d::Raycast { origin, .. }
        | baryx_compare::diff_oracle::scene::QuerySpec2d::CircleSweep { origin, .. } => *origin,
    };
    let shrunk = shrink_scene_2d(&scene, "synthetic", |probe| {
        let has_body = probe.bodies.iter().any(|b| b.id == 3);
        let has_query = probe.queries.iter().any(|q| match q {
            baryx_compare::diff_oracle::scene::QuerySpec2d::Raycast { origin, .. }
            | baryx_compare::diff_oracle::scene::QuerySpec2d::CircleSweep { origin, .. } => {
                *origin == target_origin
            }
        });
        if has_body && has_query {
            Some("synthetic 2d query mismatch".into())
        } else {
            None
        }
    });
    assert_eq!(shrunk.shrunk_queries, 1);
    assert_eq!(shrunk.shrunk_bodies, 1);
    assert!(shrunk.rust_snippet.contains("World2d::try_with_config"));
}
