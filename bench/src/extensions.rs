//! Extension benchmarks. Run in isolation because the allocator is process-wide.
//! Frame times include controller updates and one inline world step. Validation,
//! reference trajectories, scene construction and report formatting are outside samples.
//! E6 and E8 time the restored trajectory. E7 includes per-body energy probes
//! around drag. Each E9 sample cooks one mesh on the calling thread.
use crate::{ALLOCATOR, DT, add, cube, digest, finite, floor, pos, sphere, world};
use baryx::d3::*;
use baryx::foundation::math::{max_f32, max_f64, min_f32, min_f64};
use std::{process::ExitCode, time::Instant};

mod binary;
mod controllers;
mod rigid;
mod soft;
mod vhacd;

/// Both sizes use the same physical tests and thresholds.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Scale {
    /// Compact CI scenes.
    Quick,
    /// Production workloads, the release CLI default.
    Full,
}
impl Scale {
    fn size(self, quick: usize, full: usize) -> usize {
        match self {
            Self::Quick => quick,
            Self::Full => full,
        }
    }
    fn frames(self) -> usize {
        self.size(64, 108)
    }
}

/// Validated timing row. Failed rows expose diagnostics with no usable timings.
#[derive(Debug, Clone)]
pub struct ExtensionRecord {
    /// Stable workload ID.
    pub id: &'static str,
    /// Cumulative verdict including warmup and terminal checks.
    pub stable: bool,
    /// Physical observations and coverage counters.
    pub metrics: Vec<(&'static str, f64)>,
    /// First named observation.
    pub stability_metric: f64,
    /// Timed steps or offline cooks.
    pub samples: usize,
    /// Inline worker count (serial for VHACD).
    pub active_cores: usize,
    /// Median wall time in milliseconds.
    pub p50_ms: f64,
    /// Nearest-rank 99th percentile in milliseconds.
    pub p99_ms: f64,
    /// Average wall time in milliseconds.
    pub mean_ms: f64,
    /// Median time times active cores.
    pub ms_times_cores: f64,
    /// Total alloc calls during sampled operations.
    pub allocations: usize,
    /// Total realloc calls during sampled operations.
    pub reallocations: usize,
    /// Highest combined call count in one sample.
    pub peak_calls: usize,
}

#[derive(Default)]
struct Meter {
    times: Vec<f64>,
    alloc: usize,
    realloc: usize,
    peak: usize,
    failed: bool,
}
impl Meter {
    fn sample<T>(&mut self, f: impl FnOnce() -> T) -> T {
        let before = ALLOCATOR.counts();
        let start = Instant::now();
        let value = f();
        let ms = start.elapsed().as_secs_f64() * 1000.;
        let after = ALLOCATOR.counts();
        let (a, r) = (after.0 - before.0, after.1 - before.1);
        self.alloc += a;
        self.realloc += r;
        self.peak = self.peak.max(a + r);
        self.times.push(ms);
        value
    }
    fn check(&mut self, ok: bool) {
        self.failed |= !ok;
    }
    fn frame(&mut self, w: &mut World3d, i: usize, advance: impl FnOnce(&mut World3d)) {
        let tick = w.step_index();
        if i < WARM {
            advance(w);
        } else {
            self.sample(|| advance(w));
        }
        self.check(w.step_index() == tick + 1 && w.events().quarantined.is_empty());
    }
    fn finish(
        mut self,
        id: &'static str,
        passed: bool,
        metrics: Vec<(&'static str, f64)>,
    ) -> ExtensionRecord {
        let samples = self.times.len();
        let allocation_free = matches!(id, "E9" | "E10" | "V1") || self.peak == 0;
        let stable = passed
            && !self.failed
            && allocation_free
            && samples > 0
            && metrics.iter().all(|(_, v)| v.is_finite());
        let (p50_ms, p99_ms, mean_ms) = if stable {
            self.times.sort_unstable_by(f64::total_cmp);
            let rank = |p: usize| self.times[(samples * p).div_ceil(100) - 1];
            (
                rank(50),
                rank(99),
                self.times.iter().sum::<f64>() / samples as f64,
            )
        } else {
            (0., 0., 0.)
        };
        let active_cores = InlineScheduler.worker_count();
        ExtensionRecord {
            id,
            stable,
            stability_metric: metrics[0].1,
            metrics,
            samples,
            active_cores,
            p50_ms,
            p99_ms,
            mean_ms,
            ms_times_cores: p50_ms * active_cores as f64,
            allocations: self.alloc,
            reallocations: self.realloc,
            peak_calls: self.peak,
        }
    }
}
fn metric_number(x: f64) -> String {
    if x.is_finite() {
        x.to_string()
    } else {
        "null".into()
    }
}
fn json_metric(stable: bool, name: &str, x: f64) -> String {
    let value = if !stable && matches!(name, "encode_mib_s" | "decode_mib_s") {
        "null".into()
    } else {
        metric_number(x)
    };
    format!(r#""{name}":{value}"#)
}
fn markdown_metric(stable: bool, name: &str, x: f64) -> String {
    if !stable && matches!(name, "encode_mib_s" | "decode_mib_s") {
        format!("{name}=—")
    } else {
        format!("{name}={x:.6}")
    }
}
const WARM: usize = 8;
fn scene() -> World3d {
    world(-Vec3::Y * 9.81, SimdMode::Auto)
}
fn energy(w: &World3d, id: BodyId, m: geom::MassProperties3d, current: Vec3) -> f32 {
    let (v, omega) = w.body_velocity(id).unwrap();
    let local = w.body_transform(id).unwrap().q.conjugate().rotate(omega);
    0.5 * (m.mass * (v - current).length_squared() + local.dot(m.inertia.mul_vec3(local)))
}

type Workload = fn(Scale) -> ExtensionRecord;
const CASES: [(&str, Workload); 16] = [
    ("E1", controllers::crowd),
    ("E2", controllers::fleet),
    ("E3", controllers::ragdolls),
    ("E4", soft::cloth),
    ("E5", soft::volume),
    ("E6", soft::coupling),
    ("E7", rigid::buoyancy),
    ("E8", rigid::bridge),
    ("E9", vhacd::cook),
    ("E10", binary::codec),
    ("E11", soft::anime_secondary_motion),
    ("E12", controllers::vehicle_v04),
    ("E13", controllers::active_ragdoll_v04),
    ("E14", rigid::deep_rollback),
    ("E15", rigid::core_v04_showcase),
    ("V1", vhacd::meshcut_quality_gate),
];
fn records(scale: Scale, ids: &[String]) -> Vec<ExtensionRecord> {
    CASES
        .into_iter()
        .filter(|(id, _)| ids.is_empty() || ids.iter().any(|s| s.eq_ignore_ascii_case(id)))
        .map(|(id, run)| {
            std::panic::catch_unwind(|| run(scale)).unwrap_or_else(|_| {
                Meter::default().finish(id, false, vec![("execution_error", 1.)])
            })
        })
        .collect()
}
/// Exercise every compact workload in order.
pub fn smoke_records() -> Vec<ExtensionRecord> {
    records(Scale::Quick, &[])
}

/// Run selected workloads. Validate the entire selection before constructing scenes.
pub fn run_suite(scale: Scale, json: bool, ids: &[String]) -> ExitCode {
    if ids
        .iter()
        .any(|s| !CASES.iter().any(|(id, _)| s.eq_ignore_ascii_case(id)))
    {
        eprintln!("Expected E1 through E15 or V1");
        return ExitCode::from(2);
    }
    let rows = records(scale, ids);
    if json {
        print!(
            r#"{{"suite":"extensions","scale":"{scale:?}","active_cores":{},"records":["#,
            InlineScheduler.worker_count()
        );
    } else {
        println!(
            "# Extension benchmarks ({scale:?}, active_cores={})",
            InlineScheduler.worker_count()
        );
        println!(
            "| ID | Gate | Samples | p50 ms | p99 ms | Mean ms | ms × cores | Alloc | Realloc | Peak calls | Metrics |"
        );
        println!("|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|");
    }
    for (i, r) in rows.iter().enumerate() {
        let timings = [r.p50_ms, r.p99_ms, r.mean_ms, r.ms_times_cores];
        if json {
            if i > 0 {
                print!(",");
            }
            print!(
                r#"{{"id":"{}","stable":{},"samples":{},"active_cores":{},"allocations":{},"reallocations":{},"peak_calls":{},"metrics":{{"#,
                r.id,
                r.stable,
                r.samples,
                r.active_cores,
                r.allocations,
                r.reallocations,
                r.peak_calls
            );
            for (j, (name, x)) in r.metrics.iter().enumerate() {
                if j > 0 {
                    print!(",");
                }
                print!("{}", json_metric(r.stable, name, *x));
            }
            print!(
                r#"}},"stability_metric":{}"#,
                metric_number(r.stability_metric)
            );
            for (key, x) in ["p50_ms", "p99_ms", "mean_ms", "ms_times_cores"]
                .into_iter()
                .zip(timings)
            {
                print!(
                    r#", "{key}":{}"#,
                    if r.stable {
                        metric_number(x)
                    } else {
                        "null".into()
                    }
                );
            }
            print!("}}");
        } else {
            print!(
                "| {} | {} | {} |",
                r.id,
                if r.stable { "PASS" } else { "FAIL" },
                r.samples
            );
            for x in timings {
                if r.stable {
                    print!(" {x:.5} |");
                } else {
                    print!(" — |");
                }
            }
            print!(
                " {} | {} | {} |",
                r.allocations, r.reallocations, r.peak_calls
            );
            for (key, x) in &r.metrics {
                print!(" {}", markdown_metric(r.stable, key, *x));
            }
            println!(" |");
        }
    }
    if json {
        println!("]}}");
    }
    if rows.iter().all(|r| r.stable) {
        ExitCode::SUCCESS
    } else {
        ExitCode::FAILURE
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_transient_failure_invalidates_the_whole_timing_window() {
        let mut meter = Meter::default();
        meter.sample(|| ());
        meter.check(false);
        meter.sample(|| ());
        meter.check(true);
        let row = meter.finish("test", true, vec![("observations", 2.)]);
        assert!(!row.stable);
        assert_eq!(row.samples, 2);
        assert_eq!(
            [row.p50_ms, row.p99_ms, row.mean_ms, row.ms_times_cores],
            [0.; 4]
        );
    }

    #[test]
    fn invalid_extension_does_not_run_a_partial_selection() {
        assert_eq!(
            run_suite(Scale::Quick, true, &["E1".into(), "E99".into()]),
            ExitCode::from(2)
        );
    }

    #[test]
    fn allocation_in_e1_to_e8_invalidates_the_record() {
        let mut meter = Meter::default();
        meter.sample(|| vec![0_u8; 1]);
        let row = meter.finish("E1", true, vec![("observation", 1.)]);
        assert!(row.peak_calls > 0);
        assert!(!row.stable);
    }

    #[test]
    fn failed_e10_masks_throughput_in_json_and_markdown() {
        let row = ExtensionRecord {
            id: "E10",
            stable: false,
            metrics: vec![("encode_mib_s", 12.), ("decode_mib_s", 13.)],
            stability_metric: 1.,
            samples: 1,
            active_cores: 1,
            p50_ms: 0.,
            p99_ms: 0.,
            mean_ms: 0.,
            ms_times_cores: 0.,
            allocations: 1,
            reallocations: 0,
            peak_calls: 1,
        };
        let json = row
            .metrics
            .iter()
            .map(|(key, value)| json_metric(row.stable, key, *value))
            .collect::<Vec<_>>()
            .join(",");
        let markdown = row
            .metrics
            .iter()
            .map(|(key, value)| markdown_metric(row.stable, key, *value))
            .collect::<Vec<_>>()
            .join(" ");
        assert!(json.contains(r#""encode_mib_s":null"#));
        assert!(json.contains(r#""decode_mib_s":null"#));
        assert_eq!(markdown, "encode_mib_s=— decode_mib_s=—");
    }
}
