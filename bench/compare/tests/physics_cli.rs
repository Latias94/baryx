use std::process::Command;

fn run(args: &[&str]) -> (bool, String) {
    let output = Command::new(env!("CARGO_BIN_EXE_physics-compare"))
        .args(["--json", "--quick", "--engine", "baryx"])
        .args(args)
        .output()
        .unwrap();
    (
        output.status.success(),
        String::from_utf8(output.stdout).unwrap(),
    )
}

#[test]
fn selection_and_presets() {
    for (suite, preset) in [
        ("extended", "matched"),
        ("queries", "default"),
        ("all", "matched"),
    ] {
        let (ok, json) = run(&[
            "--suite",
            suite,
            "--scenario",
            "3D-RayMeshDiag-128k",
            "--preset",
            preset,
        ]);
        assert!(ok && json.contains(&format!(r#""preset":"{preset}""#)));
        assert!(json.contains(r#""status":"passed""#), "{json}");
        assert_eq!(json.matches(r#""scenario":"#).count(), 1);
    }
    let (ok, json) = run(&["--scenario", "2D-Raycast-10k"]);
    assert!(ok && json.contains(r#""preset":"default""#));
    for scenario in [
        "3D-BroadphaseChurn-10k",
        "3D-WakeStorm-20k",
        "3D-IrregularTerrain-2k",
        "3D-JointChain-100",
        "3D-ArticulationChain-100",
        "2D-SmallScene-100",
        "2D-ConvexPolyPile-2k",
    ] {
        for suite in ["core", "queries"] {
            assert!(!run(&["--suite", suite, "--scenario", scenario]).0);
        }
    }
    let (ok, json) = run(&["--suite", "extended", "--scenario", "2D-SmallScene-100"]);
    assert!(ok && json.contains(r#""status":"passed""#), "{json}");
    assert_eq!(json.matches(r#""workload":"simulation""#).count(), 1);
    assert!(json.contains(r#""samples":1800,"tick_hz":60,"first_step_ms":"#));
    assert!(!run(&["--preset", "unknown"]).0);
    assert!(!run(&["--suite", "core", "--scenario", "3D-RayDiagonal-50k"]).0);
    assert!(!run(&["--suite", "extended", "--scenario", "3D-Raycast-50k"]).0);
    assert!(!run(&["--suite", "sim", "--scenario", "3D-RayDiagonal-50k"]).0);
}
