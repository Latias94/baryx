//! Allocation audits and related regression tests for 3D rigid-body dynamics.

#![cfg(feature = "std")]
#![forbid(unsafe_code)]

use std::sync::{
    Condvar, MutexGuard, OnceLock,
    atomic::{AtomicUsize, Ordering},
};

#[global_allocator]
pub(crate) static ALLOC: baryx_3d::core::disjoint::CountingSystem =
    baryx_3d::core::disjoint::CountingSystem::new();
pub(crate) static MEASURE: std::sync::Mutex<()> = std::sync::Mutex::new(());

// CountingSystem includes every test thread and its workers. Keep the lock
// through libtest's result reporting, which can allocate after the test returns.
fn measure() {
    thread_local! {
        static GUARD: MutexGuard<'static, ()> = enter_test();
    }
    GUARD.with(|_| {});
}

fn enter_test() -> MutexGuard<'static, ()> {
    static PLAN: OnceLock<(usize, usize)> = OnceLock::new();
    static STARTED: AtomicUsize = AtomicUsize::new(0);
    static DRAIN: Condvar = Condvar::new();

    let guard = crate::MEASURE.lock().unwrap_or_else(|e| e.into_inner());
    let &(slots, total) = PLAN.get_or_init(test_plan);
    let started = STARTED.fetch_add(1, Ordering::Relaxed) + 1;

    // Libtest allocates output buffers BEFORE calling each test. Park all but
    // one slot so no new thread can start during a measurement. Once the last
    // test has entered, the parked tests can drain under the same mutex.
    if started == total {
        DRAIN.notify_all();
    } else if started < slots {
        // A new test missing measure() must fail the suite instead of hanging it.
        let (guard, timeout) = DRAIN
            .wait_timeout_while(guard, std::time::Duration::from_secs(120), |_| {
                STARTED.load(Ordering::Relaxed) < total
            })
            .unwrap_or_else(|e| e.into_inner());
        assert!(
            !timeout.timed_out(),
            "not all allocation tests entered measure()"
        );
        return guard;
    }
    guard
}

fn test_plan() -> (usize, usize) {
    use std::{env, process::Command, thread};
    if env::var_os("NEXTEST").is_some() {
        return (1, 1);
    }
    let args: Vec<_> = env::args().skip(1).collect();
    let slots = args
        .iter()
        .enumerate()
        .find_map(|(i, arg)| match arg.as_str() {
            "--test-threads" => args.get(i + 1)?.parse().ok(),
            _ => arg.strip_prefix("--test-threads=")?.parse().ok(),
        })
        .or_else(|| env::var("RUST_TEST_THREADS").ok()?.parse().ok())
        .unwrap_or_else(|| thread::available_parallelism().map_or(1, usize::from));
    if slots == 1 {
        return (1, 1);
    }

    // Ask libtest to apply the same filters. Listing runs no test bodies.
    let list = Command::new(env::current_exe().unwrap())
        .arg("--list")
        .args(args)
        .output()
        .unwrap();
    assert!(list.status.success());
    let total = String::from_utf8(list.stdout)
        .unwrap()
        .lines()
        .filter(|line| line.ends_with(": test"))
        .count();
    assert!(total > 0);
    (slots.min(total), total)
}

mod analytic_shapes_and_compounds;
#[cfg(feature = "std")]
mod breakable_and_mechanical_joints;
mod buoyancy;
#[cfg(feature = "std")]
mod ccd_and_sleep_alloc;
#[cfg(feature = "std")]
mod host_ergonomics;
#[cfg(feature = "std")]
mod internal_edge_welding_alloc;
#[cfg(feature = "std")]
mod journal_surface_and_solver_regressions;
mod netcode_reconcile;
#[cfg(feature = "std")]
mod parallel_solver_h4_alloc;
#[cfg(feature = "std")]
mod perf_pipeline;
#[cfg(feature = "std")]
mod reelback_cow_regression;
#[cfg(feature = "std")]
mod seam_alloc;
#[cfg(all(feature = "std", feature = "articulation"))]
mod solver_invariants_alloc;
mod solver_joints_and_articulation_gates;
#[cfg(feature = "std")]
mod spatial_layers_and_batches_alloc;
#[cfg(feature = "std")]
mod spatial_queries_zero_alloc_3d;
#[cfg(feature = "std")]
mod streaming_alloc;
#[cfg(feature = "std")]
mod v04_parity_alloc;
mod v05_cable_winch;
mod v05_core_streaming_broadphase;
mod v05_destruction_debris;
#[cfg(feature = "std")]
mod v05_materials_and_hooks;
mod v05_phase_h2_ccd_sleep;
#[cfg(feature = "std")]
mod v05_phase_h2_solver;
mod v05_physics_areas;
mod world_core_edge_cases;
