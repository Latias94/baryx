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
    assert!(!run(&["--preset", "unknown"]).0);
    assert!(!run(&["--suite", "core", "--scenario", "3D-RayDiagonal-50k"]).0);
    assert!(!run(&["--suite", "extended", "--scenario", "3D-Raycast-50k"]).0);
    assert!(!run(&["--suite", "sim", "--scenario", "3D-RayDiagonal-50k"]).0);
}
