//! Stability-gated benchmark and verification harness (ADR-0007, ADR-0008).
//!
//! Run with --full for the formal protocol. --soak uses one reference-scheduler
//! run at full length. --quick uses short samples for performance diagnosis.
//! Use --profile for instrumented timings, --simd-compare for both native widths,
//! and repeat --gate to select workloads. A failed gate sets a nonzero exit code.
//! B6 uses the solver-lab 10-substep component hint by default.

#![forbid(unsafe_code)]

use baryx::d2::World2d;
use baryx::d3::*;
use baryx::foundation::bvh::Bvh4Leaf3d;
use baryx::foundation::math::{max_f32, max_f64};
use baryx::foundation::simd::SimdLevel;

mod allocation;
mod arena;
mod cold;
#[cfg(feature = "extensions")]
pub mod extensions;
mod parity;
mod physics;
pub mod soak;
mod spatial;

#[cfg(feature = "extensions")]
pub use extensions::ExtensionRecord;

pub use soak::{DEFAULT_SOAK_TICKS, SMOKE_SOAK_TICKS, SoakReport, SoakSample, run_soak};

/// Run the compact E1-E15 and V1 extension smoke protocol.
#[cfg(feature = "extensions")]
pub fn extensions_smoke_records() -> Vec<ExtensionRecord> {
    extensions::smoke_records()
}

pub use allocation::{ALLOCATOR, allocation_gate};

/// Mandatory stability gate verdict for a benchmark execution.
#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub enum StabilityVerdict {
    /// All physical stability bounds passed.
    Pass,
    /// Run diverged or exceeded penetration/energy ceilings; speed numbers are invalid.
    Invalid,
}

/// Canonical summary emitted by each benchmark workload.
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct BenchmarkRecord {
    /// Workload identifier.
    pub name: &'static str,
    /// Stability verdict.
    pub verdict: StabilityVerdict,
    /// Median step wall-clock duration in milliseconds.
    pub p50_ms: f64,
    /// 99th-percentile step wall-clock duration in milliseconds.
    pub p99_ms: f64,
    /// Mean active worker cores during stepping (`core_ms = p50_ms * active_cores`).
    pub active_cores: f64,
}

/// Smoke harness verifying both 2D and 3D worlds coexist inside the benchmark arena.
pub fn smoke_coexistence() -> BenchmarkRecord {
    let w2 = World2d::new();
    let w3 = World3d::new();
    let verdict = if w2.provenance().deterministic && w3.provenance().deterministic {
        StabilityVerdict::Pass
    } else {
        StabilityVerdict::Invalid
    };
    BenchmarkRecord {
        name: "m0_coexistence_smoke",
        verdict,
        p50_ms: 0.0,
        p99_ms: 0.0,
        active_cores: 1.0,
    }
}

const DT: f32 = 1. / 60.;
fn world(gravity: Vec3, simd_mode: SimdMode) -> World3d {
    World3d::try_with_config(
        gravity,
        SolverConfig {
            simd_mode,
            enable_sleeping: false,
            ..Default::default()
        },
    )
    .unwrap()
}
fn cube(h: Vec3) -> ShapeDesc3d {
    ShapeDesc3d::new(Shape3d::Box(Box3d::try_new(h).unwrap()))
}
fn unit() -> ShapeDesc3d {
    cube(Vec3::splat(0.5))
}
fn sphere(r: f32) -> ShapeDesc3d {
    ShapeDesc3d::new(Shape3d::Sphere(Sphere3d::try_new(r).unwrap()))
}
fn add(w: &mut World3d, d: BodyDesc3d, shape: ShapeDesc3d) -> (BodyId, ShapeId) {
    let id = w.create_body(d).unwrap();
    (id, w.attach_shape(id, shape).unwrap())
}
fn floor(w: &mut World3d) -> (BodyId, ShapeId) {
    add(
        w,
        BodyDesc3d::static_at(-Vec3::Y * 0.5),
        cube(Vec3::new(256., 0.5, 256.)),
    )
}
fn pos(w: &World3d, id: BodyId) -> Vec3 {
    w.body_transform(id).unwrap().p
}
fn finite(w: &World3d, id: BodyId) -> bool {
    let p = w.body_transform(id).unwrap();
    let (v, u) = w.body_velocity(id).unwrap();
    p.p.is_finite() && p.q.is_finite() && v.is_finite() && u.is_finite()
}
#[derive(Debug, Default)]
struct Outcome {
    physical: Option<bool>,
    perf: Option<bool>,
    coverage: Option<bool>,
}
impl Outcome {
    fn timed(ok: bool, perf: Option<bool>) -> Self {
        Self {
            physical: Some(ok),
            perf,
            coverage: None,
        }
    }
    fn passed(&self) -> bool {
        ![self.physical, self.perf, self.coverage].contains(&Some(false))
    }
}

fn status(value: Option<bool>) -> &'static str {
    match value {
        Some(true) => "Pass",
        Some(false) => "Fail",
        None => "N/A",
    }
}
fn provenance(mode: SimdMode) -> (SimdLevel, SimdLevel, SimdLevel) {
    (
        world(Vec3::ZERO, mode).provenance().simd_level,
        SimdLevel::resolve(mode),
        SimdLevel::resolve(if mode == SimdMode::Scalar4 {
            mode
        } else {
            SimdMode::Wide4
        }),
    )
}
fn backend_modes() -> impl Iterator<Item = SimdMode> {
    [
        SimdMode::Scalar4,
        SimdMode::Wide4,
        #[cfg(target_arch = "x86_64")]
        SimdMode::Avx2,
    ]
    .into_iter()
}
fn available(mode: SimdMode, actual: SimdLevel) -> bool {
    match mode {
        SimdMode::Wide4 => actual != SimdLevel::Scalar4 && actual.lanes() == 4,
        #[cfg(target_arch = "x86_64")]
        SimdMode::Avx2 => actual == SimdLevel::Avx2,
        _ => true,
    }
}
// Read process CPU time only at loop boundaries. Include the entire measured
// loop (validation and scheduler spin too), never attribute it to a suboperation.
fn cpu_ms() -> Option<u64> {
    #[cfg(not(target_arch = "wasm32"))]
    {
        use sysinfo::{ProcessRefreshKind, ProcessesToUpdate, System, get_current_pid};
        let pid = get_current_pid().ok()?;
        let mut system = System::new();
        system.refresh_processes_specifics(
            ProcessesToUpdate::Some(&[pid]),
            false,
            ProcessRefreshKind::nothing().with_cpu(),
        );
        Some(system.process(pid)?.accumulated_cpu_time())
    }
    #[cfg(target_arch = "wasm32")]
    None
}
fn report_cpu(start: Option<u64>, n: usize) {
    if let Some(ms) = start
        .zip(cpu_ms())
        .and_then(|(a, b)| b.checked_sub(a))
        .filter(|v| *v > 0)
    {
        println!("loop_mean_cpu_core_ms={:.5}", ms as f64 / n as f64);
    } else {
        println!("loop_mean_cpu_core_ms=unavailable");
    }
}
fn stats(times: &mut [f64], cores: usize) -> (f64, f64) {
    times.sort_unstable_by(f64::total_cmp);
    let p = |n: usize| times[(times.len() * n).div_ceil(100) - 1];
    println!(
        "worker_limit={cores} samples={} p50_ms={:.5} p95_ms={:.5} p99_ms={:.5} max_ms={:.5} wall_budget_core_ms={:.5}",
        times.len(),
        p(50),
        p(95),
        p(99),
        p(100),
        p(50) * cores as f64
    );
    (p(50), p(99))
}
/// Measurement protocol and diagnostics.
#[derive(Debug, Default, Clone, Copy)]
pub struct Options {
    /// Three independent formal runs.
    pub full: bool,
    /// One full-length diagnostic run on the reference scheduler.
    pub soak: bool,
    /// Sample phase timings.
    pub profile: bool,
    /// Exercise both native SIMD widths.
    pub compare: bool,
    /// Compatibility alias for selecting the solver-lab B6 benchmark.
    pub lab_grid: bool,
    /// Select the versioned digest workloads by default.
    pub dump_parity: bool,
    /// Optional tick override for the `soak20k` long-horizon gate (default 20,000).
    pub soak_ticks: Option<usize>,
}
const GATES: [&str; 22] = [
    "b1", "b2", "b3", "b4", "b5", "b6", "b7", "b8", "b9", "b10", "b11", "b12", "d1", "d2", "d3",
    "d4", "d5", "d6", "d7", "d8", "d9", "d10",
];
fn select(opt: Options, mut gates: Vec<String>) -> Option<Vec<String>> {
    let allowed: &[&str] = match (opt.lab_grid, opt.dump_parity) {
        (true, true) => return None,
        (true, false) => &["b6"],
        (false, true) => &["d1", "d2", "d9", "d10"],
        _ => &GATES,
    };
    let allow_opt_in = !opt.lab_grid && !opt.dump_parity;
    if gates.is_empty() {
        gates.extend(allowed.iter().map(|g| g.to_string()));
    }
    let mut unique = Vec::with_capacity(allowed.len() + 1);
    for g in gates {
        let is_opt_in = allow_opt_in && g == "soak20k";
        if !allowed.contains(&g.as_str()) && !is_opt_in {
            return None;
        }
        if !unique.contains(&g) {
            unique.push(g);
        }
    }
    Some(unique)
}
fn execute(g: &str, opt: Options, mode: SimdMode, cores: usize) -> Outcome {
    let pool;
    let s: &dyn TaskScheduler = if cores == 1 {
        &InlineScheduler
    } else {
        pool = ResidentThreadPool::new(cores);
        &pool
    };
    assert_eq!(s.worker_count(), cores);
    match g {
        "b1" | "b2" | "b6" => return arena::throughput(g, opt, mode, s),
        "b3" | "b4" | "b5" | "d4" | "d5" | "d6" => return cold::run(g, opt, mode, s),
        "b7" => return Outcome::timed(physics::heavy_on_light(mode), None),
        "b8" => return Outcome::timed(physics::flat_restitution(mode), None),
        "b9" => return Outcome::timed(physics::spinning_rigid_body(mode), None),
        "b10" => return Outcome::timed(physics::friction(mode), None),
        "b11" => return Outcome::timed(physics::mesh_patches_and_seam(mode), None),
        "b12" => return Outcome::timed(physics::sweeps(mode), None),
        "d1" | "d2" => return parity::verify(g),
        "d3" => parity::replay(mode),
        "d7" | "d8" => {
            return Outcome {
                coverage: Some(allocation_gate(g == "d8", mode)),
                ..Default::default()
            };
        }
        "d9" => spatial::islands(mode),
        "d10" => spatial::ray(mode),
        "soak20k" => return soak::gate(opt, mode),
        _ => unreachable!(),
    }
    Outcome {
        coverage: Some(true),
        ..Default::default()
    }
}
/// Execute the selected gates. Failures do not suppress subsequent gates.
pub fn run(opt: Options, gates: Vec<String>) -> bool {
    let Some(gates) = select(opt, gates) else {
        eprintln!("invalid gate or conflicting selection");
        return false;
    };
    let mut passed = 0;
    for g in &gates {
        let g = g.as_str();
        let mut success = true;
        let throughput = matches!(g, "b1" | "b2" | "b6");
        let timed = throughput || matches!(g, "b3" | "b4" | "b5" | "d4" | "d5" | "d6");
        let threads: &[usize] = if timed && (opt.full || (throughput && !opt.soak)) {
            &[8, 1]
        } else if throughput {
            &[8]
        } else {
            &[1]
        };
        let modes = if opt.compare && !matches!(g, "d1" | "d2") {
            backend_modes().skip(1).collect()
        } else {
            vec![SimdMode::Auto]
        };
        let protocol = if opt.full {
            "full"
        } else if opt.soak {
            "soak"
        } else {
            "quick"
        };
        for mode in modes {
            let (solver, geometry, bvh) = provenance(mode);
            if !available(mode, solver) {
                println!("{g} requested={mode:?} solver={solver:?} coverage_status=Uncovered");
                success = false;
                continue;
            }
            for run in 1..=if opt.full && timed { 3 } else { 1 } {
                for &cores in threads {
                    println!(
                        "{g} run={run} protocol={protocol} configured_threads={cores} requested={mode:?} solver={solver:?} narrowphase={geometry:?} bvh={bvh:?}"
                    );
                    match std::panic::catch_unwind(|| execute(g, opt, mode, cores)) {
                        Ok(o) => {
                            println!(
                                "{g} physical_status={} perf_status={} coverage_status={} execution_error=none",
                                status(o.physical),
                                status(o.perf),
                                status(o.coverage)
                            );
                            success &= o.passed();
                        }
                        Err(e) => {
                            let msg = e
                                .downcast_ref::<String>()
                                .map(String::as_str)
                                .or_else(|| e.downcast_ref::<&str>().copied())
                                .unwrap_or("panic");
                            println!(
                                "{g} physical_status=Unknown perf_status=Unknown coverage_status=Unknown execution_error={msg:?}"
                            );
                            success = false;
                        }
                    }
                }
            }
        }
        passed += usize::from(success);
        println!("{g} result={}", status(Some(success)));
    }
    println!(
        "gates_passed={passed}/{} (suite={})",
        gates.len(),
        GATES.len()
    );
    passed == gates.len()
}
fn chunk(o: DVec3, h: Vec3) -> StaticChunkBvh4_3d {
    StaticChunkBvh4_3d::prepare(
        o,
        vec![Bvh4Leaf3d {
            bounds: Aabb3::new(-h, h),
            leaf_id: 7,
            tie_key: 0,
            filter: CollisionFilter::ALL,
        }],
    )
}
fn planes(count: usize) -> Shape3d {
    plane_groups(&[(Vec3::ZERO, count)])
}
fn plane_groups(groups: &[(Vec3, usize)]) -> Shape3d {
    let mut v = vec![];
    let mut idx = vec![];
    for &(origin, count) in groups {
        for i in 0..count {
            let n = Quat::from_axis_angle(Vec3::Y, i as f32 * std::f32::consts::FRAC_PI_4)
                .rotate(Vec3::X);
            let u = Vec3::Y * 0.3;
            let t = n.cross(u);
            let p = origin + n * (-0.499);
            let k = v.len() as u32;
            v.extend([p - u - t, p + u - t, p + t]);
            idx.push([k, k + 1, k + 2]);
        }
    }
    Shape3d::TriMesh(TriMesh3d::try_new(v, idx).unwrap().into())
}
fn ball() -> ShapeDesc3d {
    ShapeDesc3d::new(Shape3d::Sphere(Sphere3d::try_new(0.5).unwrap()))
}
fn digest(w: &World3d) -> [u8; 32] {
    w.state_digest(DigestMode::ExactInternal).unwrap()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn gate_selection_is_unique_and_preserves_first_occurrence() {
        assert_eq!(
            select(
                Options::default(),
                ["b3", "b1", "b3"].map(String::from).into()
            )
            .unwrap(),
            ["b3", "b1"]
        );
        assert_eq!(select(Options::default(), vec![]).unwrap().len(), 22);
    }
    #[test]
    fn bvh_uses_four_lanes_even_for_wide_geometry() {
        for mode in backend_modes().chain([SimdMode::Auto]) {
            let (_, _, bvh) = provenance(mode);
            assert_eq!(
                bvh,
                if mode == SimdMode::Scalar4 {
                    SimdLevel::Scalar4
                } else {
                    SimdLevel::resolve(SimdMode::Wide4)
                }
            );
            assert_eq!(bvh.lanes(), 4);
        }
    }
    #[test]
    fn aliases_and_fallbacks_do_not_expand_coverage() {
        let lab = Options {
            lab_grid: true,
            ..Default::default()
        };
        assert_eq!(select(lab, vec![]).unwrap(), ["b6"]);
        assert_eq!(
            select(
                Options {
                    dump_parity: true,
                    ..Default::default()
                },
                vec![]
            )
            .unwrap(),
            ["d1", "d2", "d9", "d10"]
        );
        assert!(!available(SimdMode::Wide4, SimdLevel::Scalar4));
        #[cfg(target_arch = "x86_64")]
        assert!(!available(SimdMode::Avx2, SimdLevel::Sse2));
        let slow = Outcome::timed(true, Some(false));
        assert!(!slow.passed());
        assert_eq!(status(slow.physical), "Pass");
        assert_eq!(status(slow.perf), "Fail");
    }

    #[test]
    fn nearest_rank_keeps_outliers_and_handles_small_samples() {
        let mut times: Vec<_> = (1..=100).rev().map(f64::from).collect();
        assert_eq!(stats(&mut times, 8), (50., 99.));
        assert_eq!(stats(&mut [5., 2., 8.], 1), (5., 8.));
        assert_eq!(stats(&mut [9.], 1), (9., 9.));
    }

    #[test]
    fn invalid_gate_selection_fails_before_any_measurements() {
        assert!(!run(Options::default(), vec!["b1".into(), "b13".into()]));
        assert!(!run(
            Options {
                lab_grid: true,
                ..Default::default()
            },
            vec!["b1".into()]
        ));
    }

    #[test]
    fn bench_arena_coexistence_smoke_passes() {
        let rec = smoke_coexistence();
        assert_eq!(rec.verdict, StabilityVerdict::Pass);
    }
}
