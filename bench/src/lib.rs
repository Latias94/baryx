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

mod allocation;
mod arena;
mod cold;
mod parity;
mod physics;
mod spatial;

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
fn verdict(ok: bool) -> StabilityVerdict {
    if ok {
        StabilityVerdict::Pass
    } else {
        StabilityVerdict::Invalid
    }
}
fn stats(times: &mut [f64], cores: usize) -> (f64, f64) {
    times.sort_unstable_by(f64::total_cmp);
    let p = |n: usize| times[(times.len() * n).div_ceil(100) - 1];
    println!(
        "{cores}T samples={} p50_ms={:.5} p95_ms={:.5} p99_ms={:.5} max_ms={:.5} core_ms={:.5}",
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
}
#[cfg(target_arch = "x86_64")]
const WIDE: SimdMode = SimdMode::Avx2;
#[cfg(not(target_arch = "x86_64"))]
const WIDE: SimdMode = SimdMode::Auto;
const GATES: [&str; 22] = [
    "b1", "b2", "b3", "b4", "b5", "b6", "b7", "b8", "b9", "b10", "b11", "b12", "d1", "d2", "d3",
    "d4", "d5", "d6", "d7", "d8", "d9", "d10",
];
/// Execute the selected gates. Failures do not suppress subsequent gates.
pub fn run(opt: Options, mut gates: Vec<String>) -> bool {
    if gates.is_empty() {
        gates.extend(GATES.map(str::to_owned));
    }
    if gates.iter().any(|g| !GATES.contains(&g.as_str())) {
        eprintln!("expected b1..b12 or d1..d10");
        return false;
    }
    if opt.lab_grid && gates.iter().any(|g| g != "b6") {
        eprintln!("--lab-grid requires --gate b6 alone");
        return false;
    }
    let mut all = true;
    for g in gates {
        let g = g.as_str();
        let timed = matches!(
            g,
            "b1" | "b2" | "b3" | "b4" | "b5" | "b6" | "d4" | "d5" | "d6"
        );
        for run in 1..=if opt.full && timed { 3 } else { 1 } {
            for &mode in if opt.compare && !matches!(g, "d1" | "d2") {
                &[SimdMode::Wide4, WIDE][..]
            } else {
                &[SimdMode::Auto][..]
            } {
                println!(
                    "{g} run={run} protocol={} backend={:?}",
                    if opt.full {
                        "full"
                    } else if opt.soak {
                        "soak (diagnostic)"
                    } else {
                        "quick (diagnostic)"
                    },
                    world(Vec3::ZERO, mode).provenance().simd_level
                );
                let result = std::panic::catch_unwind(|| {
                    if timed {
                        let mut ok = true;
                        for &cores in if opt.full || (!opt.soak && matches!(g, "b1" | "b2" | "b6"))
                        {
                            &[8, 1][..]
                        } else if matches!(g, "b1" | "b2" | "b6") {
                            &[8][..]
                        } else {
                            &[1][..]
                        } {
                            let pool;
                            let s: &dyn TaskScheduler = if cores == 1 {
                                &InlineScheduler
                            } else {
                                pool = ResidentThreadPool::new(8);
                                &pool
                            };
                            assert_eq!(s.worker_count(), cores);
                            ok &= if matches!(g, "b1" | "b2" | "b6") {
                                arena::throughput(g, opt, mode, s)
                            } else {
                                cold::run(g, opt, mode, s)
                            };
                        }
                        return ok;
                    }
                    match g {
                        "b7" => physics::heavy_on_light(mode),
                        "b8" => physics::flat_restitution(mode),
                        "b9" => physics::spinning_rigid_body(mode),
                        "b10" => physics::friction(mode),
                        "b11" => physics::mesh_patches_and_seam(mode),
                        "b12" => physics::sweeps(mode),
                        "d1" | "d2" => parity::verify(g == "d2"),
                        "d3" => parity::replay(mode),
                        "d7" | "d8" => return allocation_gate(g == "d8", mode),
                        "d9" => spatial::islands(mode),
                        "d10" => spatial::ray(mode),
                        _ => unreachable!(),
                    }
                    true
                })
                .unwrap_or(false);
                println!("{g} result={:?}", verdict(result));
                all &= result;
            }
        }
    }
    all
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
