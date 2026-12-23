//! Stability-gated cross-engine benchmark harness scaffold (ADR-0007, ADR-0008).
//!
//! Every benchmark run records stability metrics (max penetration, peak kinetic energy,
//! constraint residual) alongside wall-clock `ms`, active core count, and `ms * active_cores`.
//! Unstable runs are marked `INVALID` and excluded from throughput rankings.

#![forbid(unsafe_code)]

use baryx::d2::World2d;
use baryx::d3::World3d;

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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bench_arena_coexistence_smoke_passes() {
        let rec = smoke_coexistence();
        assert_eq!(rec.verdict, StabilityVerdict::Pass);
    }
}
