//! Cross-engine differential oracle (`physics-compare --diff-oracle`).
//!
//! Runs deterministic SplitMix64-seeded randomized 3D and 2D workloads across Baryx and
//! independent reference physics engines:
//! - Built-in **Rapier3D 0.36.1** (3D) and **Rapier2D 0.36.1** (2D) compiled directly into `physics-compare`;
//! - Optional external native **JoltPhysics 5.7.0** (3D, via `jolt_bench --diff-worker`) and
//!   **Box2D 3.3.0** (2D, via `box2d_bench --diff-worker`) when provided via CLI flags or env vars.

pub mod compare;
pub mod engines;
pub mod rng;
pub mod scene;

use compare::{
    ComparisonSummary, ShrunkRepro, compare_2d, compare_3d, shrink_scene_2d, shrink_scene_3d,
};
use engines::{
    run_baryx_2d, run_baryx_3d, run_box2d_native_2d, run_jolt_native_3d, run_rapier_2d,
    run_rapier_3d,
};
use scene::{Category, generate_2d, generate_3d};
use std::path::PathBuf;
use verim::math::max_f32;

/// Dimension filter for `--diff-oracle`.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum DimSelection {
    D2,
    D3,
    Both,
}

/// Reference engine backend selection.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum RefBackend {
    /// Use built-in Rapier (2D/3D) plus any supplied native Jolt/Box2D binaries.
    Auto,
    /// Built-in Rapier3D / Rapier2D only.
    Rapier,
    /// Native Jolt (3D) and Box2D v3 (2D) only.
    Native,
    /// Both Rapier and Native (errors if native binaries are not provided).
    All,
}

/// Configuration parsed from CLI arguments.
#[derive(Clone, Debug)]
pub struct DiffOracleConfig {
    pub seeds: u64,
    pub seed_start: u64,
    pub dim: DimSelection,
    pub shrink: bool,
    pub json: bool,
    pub ref_backend: RefBackend,
    pub jolt_bin: Option<PathBuf>,
    pub box2d_bin: Option<PathBuf>,
}

impl Default for DiffOracleConfig {
    fn default() -> Self {
        Self {
            seeds: 32,
            seed_start: 0,
            dim: DimSelection::Both,
            shrink: false,
            json: false,
            ref_backend: RefBackend::Auto,
            jolt_bin: std::env::var_os("BARYX_JOLT_BENCH").map(PathBuf::from),
            box2d_bin: std::env::var_os("BARYX_BOX2D_BENCH").map(PathBuf::from),
        }
    }
}

/// Result row for a single `(dim, seed, category, ref_engine)` check.
#[derive(Clone, Debug)]
pub struct OracleCaseResult {
    pub dim: &'static str,
    pub seed: u64,
    pub category: &'static str,
    pub ref_engine: String,
    pub summary: ComparisonSummary,
    pub shrunk: Option<ShrunkRepro>,
}

/// Complete differential oracle run report.
#[derive(Clone, Debug)]
pub struct DiffOracleReport {
    pub total_cases: usize,
    pub passed_cases: usize,
    pub failed_cases: usize,
    pub cases: Vec<OracleCaseResult>,
}

impl DiffOracleReport {
    /// True iff every executed differential case passed.
    pub fn all_passed(&self) -> bool {
        self.failed_cases == 0 && self.total_cases > 0
    }
}

/// Execute the differential oracle suite for the given configuration.
pub fn run_oracle(cfg: &DiffOracleConfig) -> Result<DiffOracleReport, String> {
    let use_rapier = matches!(
        cfg.ref_backend,
        RefBackend::Auto | RefBackend::Rapier | RefBackend::All
    );
    let want_native = matches!(cfg.ref_backend, RefBackend::Native | RefBackend::All);
    let jolt_bin = cfg.jolt_bin.as_deref().filter(|p| p.exists());
    let box2d_bin = cfg.box2d_bin.as_deref().filter(|p| p.exists());

    if want_native {
        if matches!(cfg.dim, DimSelection::D3 | DimSelection::Both) && jolt_bin.is_none() {
            return Err(
                "native 3D oracle requested, but --jolt-bin / BARYX_JOLT_BENCH not found".into(),
            );
        }
        if matches!(cfg.dim, DimSelection::D2 | DimSelection::Both) && box2d_bin.is_none() {
            return Err(
                "native 2D oracle requested, but --box2d-bin / BARYX_BOX2D_BENCH not found".into(),
            );
        }
    }

    let mut cases = Vec::new();
    let end_seed = cfg.seed_start.saturating_add(cfg.seeds);

    for seed in cfg.seed_start..end_seed {
        if matches!(cfg.dim, DimSelection::D3 | DimSelection::Both) {
            for category in Category::ALL {
                let s = generate_3d(seed, category);
                let baryx_out = run_baryx_3d(&s)?;

                let mut ref_runs: Vec<(&str, Result<engines::RunOutcome3d, String>)> = Vec::new();
                if use_rapier {
                    ref_runs.push(("rapier3d", run_rapier_3d(&s)));
                }
                if let Some(bin) = jolt_bin
                    && matches!(
                        cfg.ref_backend,
                        RefBackend::Auto | RefBackend::Native | RefBackend::All
                    )
                {
                    ref_runs.push(("jolt", run_jolt_native_3d(bin, &s)));
                }

                for (ref_name, ref_res) in ref_runs {
                    let ref_out = ref_res?;
                    let summary = compare_3d(&s, &baryx_out, &ref_out);
                    let shrunk = if !summary.passed && cfg.shrink {
                        Some(shrink_scene_3d(&s, ref_name, |probe| {
                            let bo = match run_baryx_3d(probe) {
                                Ok(v) => v,
                                Err(e) => return Some(e),
                            };
                            let ro = match ref_name {
                                "jolt" => match run_jolt_native_3d(jolt_bin.unwrap(), probe) {
                                    Ok(v) => v,
                                    Err(e) => return Some(e),
                                },
                                _ => match run_rapier_3d(probe) {
                                    Ok(v) => v,
                                    Err(e) => return Some(e),
                                },
                            };
                            let cmp = compare_3d(probe, &bo, &ro);
                            if cmp.passed {
                                None
                            } else {
                                Some(cmp.reasons.join("; "))
                            }
                        }))
                    } else {
                        None
                    };
                    cases.push(OracleCaseResult {
                        dim: "3d",
                        seed,
                        category: category.as_str(),
                        ref_engine: ref_name.to_string(),
                        summary,
                        shrunk,
                    });
                }
            }
        }

        if matches!(cfg.dim, DimSelection::D2 | DimSelection::Both) {
            for category in Category::ALL {
                let s = generate_2d(seed, category);
                let baryx_out = run_baryx_2d(&s)?;

                let mut ref_runs: Vec<(&str, Result<engines::RunOutcome2d, String>)> = Vec::new();
                if use_rapier {
                    ref_runs.push(("rapier2d", run_rapier_2d(&s)));
                }
                if let Some(bin) = box2d_bin
                    && matches!(
                        cfg.ref_backend,
                        RefBackend::Auto | RefBackend::Native | RefBackend::All
                    )
                {
                    ref_runs.push(("box2d", run_box2d_native_2d(bin, &s)));
                }

                for (ref_name, ref_res) in ref_runs {
                    let ref_out = ref_res?;
                    let summary = compare_2d(&s, &baryx_out, &ref_out);
                    let shrunk = if !summary.passed && cfg.shrink {
                        Some(shrink_scene_2d(&s, ref_name, |probe| {
                            let bo = match run_baryx_2d(probe) {
                                Ok(v) => v,
                                Err(e) => return Some(e),
                            };
                            let ro = match ref_name {
                                "box2d" => match run_box2d_native_2d(box2d_bin.unwrap(), probe) {
                                    Ok(v) => v,
                                    Err(e) => return Some(e),
                                },
                                _ => match run_rapier_2d(probe) {
                                    Ok(v) => v,
                                    Err(e) => return Some(e),
                                },
                            };
                            let cmp = compare_2d(probe, &bo, &ro);
                            if cmp.passed {
                                None
                            } else {
                                Some(cmp.reasons.join("; "))
                            }
                        }))
                    } else {
                        None
                    };
                    cases.push(OracleCaseResult {
                        dim: "2d",
                        seed,
                        category: category.as_str(),
                        ref_engine: ref_name.to_string(),
                        summary,
                        shrunk,
                    });
                }
            }
        }
    }

    let total_cases = cases.len();
    let passed_cases = cases.iter().filter(|c| c.summary.passed).count();
    let failed_cases = total_cases - passed_cases;
    Ok(DiffOracleReport {
        total_cases,
        passed_cases,
        failed_cases,
        cases,
    })
}

fn json_escape(s: &str) -> String {
    let mut out = String::with_capacity(s.len() + 2);
    out.push('"');
    for ch in s.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => out.push(' '),
            c => out.push(c),
        }
    }
    out.push('"');
    out
}

/// CLI entrypoint when `--diff-oracle` is passed to `physics-compare`.
pub fn run_cli(args: &[String]) -> i32 {
    let mut cfg = DiffOracleConfig::default();
    let mut i = 0usize;
    while i < args.len() {
        match args[i].as_str() {
            "--diff-oracle" => {}
            "--shrink" => cfg.shrink = true,
            "--json" => cfg.json = true,
            "--seeds" => {
                i += 1;
                let Some(val) = args
                    .get(i)
                    .and_then(|s| s.parse::<u64>().ok())
                    .filter(|&n| n > 0)
                else {
                    eprintln!("Invalid --seeds value");
                    return 2;
                };
                cfg.seeds = val;
            }
            "--seed-start" => {
                i += 1;
                let Some(val) = args.get(i).and_then(|s| s.parse::<u64>().ok()) else {
                    eprintln!("Invalid --seed-start value");
                    return 2;
                };
                cfg.seed_start = val;
            }
            "--dim" => {
                i += 1;
                cfg.dim = match args.get(i).map(String::as_str) {
                    Some("2d") => DimSelection::D2,
                    Some("3d") => DimSelection::D3,
                    Some("both") => DimSelection::Both,
                    _ => {
                        eprintln!("Invalid --dim (expected 2d|3d|both)");
                        return 2;
                    }
                };
            }
            "--ref" => {
                i += 1;
                cfg.ref_backend = match args.get(i).map(String::as_str) {
                    Some("auto") => RefBackend::Auto,
                    Some("rapier") => RefBackend::Rapier,
                    Some("native") => RefBackend::Native,
                    Some("all") => RefBackend::All,
                    _ => {
                        eprintln!("Invalid --ref (expected auto|rapier|native|all)");
                        return 2;
                    }
                };
            }
            "--jolt-bin" => {
                i += 1;
                let Some(p) = args.get(i) else {
                    eprintln!("Missing path after --jolt-bin");
                    return 2;
                };
                cfg.jolt_bin = Some(PathBuf::from(p));
            }
            "--box2d-bin" => {
                i += 1;
                let Some(p) = args.get(i) else {
                    eprintln!("Missing path after --box2d-bin");
                    return 2;
                };
                cfg.box2d_bin = Some(PathBuf::from(p));
            }
            "--help" | "-h" => {
                println!(
                    "physics-compare --diff-oracle [--seeds N] [--seed-start S] [--dim 2d|3d|both] [--ref auto|rapier|native|all] [--jolt-bin PATH] [--box2d-bin PATH] [--shrink] [--json]"
                );
                return 0;
            }
            other => {
                eprintln!("Unknown --diff-oracle option: {other}");
                return 2;
            }
        }
        i += 1;
    }

    let report = match run_oracle(&cfg) {
        Ok(r) => r,
        Err(e) => {
            eprintln!("diff-oracle error: {e}");
            return 2;
        }
    };

    if cfg.json {
        println!("{{");
        println!("  \"total_cases\": {},", report.total_cases);
        println!("  \"passed_cases\": {},", report.passed_cases);
        println!("  \"failed_cases\": {},", report.failed_cases);
        println!("  \"cases\": [");
        for (idx, c) in report.cases.iter().enumerate() {
            let comma = if idx + 1 < report.cases.len() {
                ","
            } else {
                ""
            };
            let reason = c.summary.reasons.join("; ");
            print!(
                "    {{\"dim\":\"{}\",\"seed\":{},\"category\":\"{}\",\"ref\":\"{}\",\"passed\":{},\"baryx_pen_mm\":{:.4},\"ref_pen_mm\":{:.4},\"com_delta_m\":{:.4},\"query_mismatches\":{},\"query_max_err_mm\":{:.4},\"reason\":{}",
                c.dim,
                c.seed,
                c.category,
                c.ref_engine,
                c.summary.passed,
                c.summary.baryx_max_pen_m * 1000.0,
                c.summary.ref_max_pen_m * 1000.0,
                c.summary.com_delta_m,
                c.summary.query_mismatches,
                c.summary.query_max_t_err_m * 1000.0,
                json_escape(&reason)
            );
            if let Some(sh) = &c.shrunk {
                print!(
                    ",\"shrunk\":{{\"bodies\":{},\"queries\":{},\"ticks\":{},\"scene\":{},\"rust\":{}}}",
                    sh.shrunk_bodies,
                    sh.shrunk_queries,
                    sh.shrunk_ticks,
                    sh.json,
                    json_escape(&sh.rust_snippet)
                );
            }
            println!("}}{comma}");
        }
        println!("  ]");
        println!("}}");
    } else {
        println!(
            "# Cross-Engine Differential Oracle (seeds={}..{}, dim={:?}, ref={:?})",
            cfg.seed_start,
            cfg.seed_start + cfg.seeds,
            cfg.dim,
            cfg.ref_backend
        );
        // Aggregate per (dim, ref_engine, category) summary table.
        println!(
            "| Dim | Ref | Category | Passed | Peak Baryx Pen (mm) | Peak Ref Pen (mm) | Max COM Δ (m) | Max Query Err (mm) | Query Mismatches |"
        );
        println!("|---|---|---|---:|---:|---:|---:|---:|---:|");
        let mut keys: Vec<(&'static str, String, &'static str)> = Vec::new();
        for c in &report.cases {
            let key = (c.dim, c.ref_engine.clone(), c.category);
            if !keys.contains(&key) {
                keys.push(key);
            }
        }
        for (dim, ref_engine, cat) in &keys {
            let group: Vec<&OracleCaseResult> = report
                .cases
                .iter()
                .filter(|c| c.dim == *dim && c.ref_engine == *ref_engine && c.category == *cat)
                .collect();
            let pass_n = group.iter().filter(|c| c.summary.passed).count();
            let peak_b_pen = group
                .iter()
                .map(|c| c.summary.baryx_max_pen_m * 1000.0)
                .fold(0.0f32, max_f32);
            let peak_r_pen = group
                .iter()
                .map(|c| c.summary.ref_max_pen_m * 1000.0)
                .fold(0.0f32, max_f32);
            let max_com = group
                .iter()
                .map(|c| c.summary.com_delta_m)
                .fold(0.0f32, max_f32);
            let max_q_err = group
                .iter()
                .map(|c| c.summary.query_max_t_err_m * 1000.0)
                .fold(0.0f32, max_f32);
            let q_mis: usize = group.iter().map(|c| c.summary.query_mismatches).sum();
            println!(
                "| {dim} | {ref_engine} | {cat} | {pass_n}/{} | {peak_b_pen:.3} | {peak_r_pen:.3} | {max_com:.4} | {max_q_err:.4} | {q_mis} |",
                group.len()
            );
        }
        println!(
            "\ndiff_oracle_summary passed={}/{} failed={}",
            report.passed_cases, report.total_cases, report.failed_cases
        );
        for c in report.cases.iter().filter(|c| !c.summary.passed) {
            println!(
                "\nFAIL dim={} seed={} category={} ref={}: {}",
                c.dim,
                c.seed,
                c.category,
                c.ref_engine,
                c.summary.reasons.join(" | ")
            );
            if let Some(sh) = &c.shrunk {
                println!(
                    "  SHRUNK bodies {}->{}, queries {}->{}, ticks {}->{}",
                    sh.original_bodies,
                    sh.shrunk_bodies,
                    sh.original_queries,
                    sh.shrunk_queries,
                    sh.original_ticks,
                    sh.shrunk_ticks
                );
                println!("  SHRUNK_JSON: {}", sh.json);
                println!("  SHRUNK_RUST:\n{}", sh.rust_snippet);
            }
        }
    }

    if report.all_passed() { 0 } else { 1 }
}
