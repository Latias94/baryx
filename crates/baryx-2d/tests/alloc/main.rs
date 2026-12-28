//! Allocation audits and related regression tests for 2D rigid-body dynamics.

#![cfg(feature = "std")]
#![forbid(unsafe_code)]

use std::sync::{
    Condvar, MutexGuard, OnceLock,
    atomic::{AtomicUsize, Ordering},
};

#[global_allocator]
pub(crate) static ALLOC: baryx_2d::core::disjoint::CountingSystem =
    baryx_2d::core::disjoint::CountingSystem::new();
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

// Keep filters intact, but never let the enumeration child write to the parent's log.
fn enumeration_args(args: &[String]) -> (Option<usize>, Vec<&str>) {
    let mut threads = None;
    let mut list = Vec::new();
    let mut iter = args.iter().map(String::as_str);
    while let Some(arg) = iter.next() {
        let (flag, value) = arg
            .split_once('=')
            .map_or((arg, None), |(k, v)| (k, Some(v)));
        match flag {
            "--" => {
                list.push(arg);
                list.extend(iter);
                break;
            }
            "--test-threads" | "--logfile" | "--format" | "--color" => {
                let value = value.or_else(|| iter.next());
                if flag == "--test-threads"
                    && let Some(n) = value.and_then(|s| s.parse().ok()).filter(|&n| n > 0)
                {
                    threads = Some(n);
                }
            }
            "--quiet" | "-q" => (),
            "--skip" if value.is_none() => {
                list.push(arg);
                list.extend(iter.next());
            }
            _ => list.push(arg),
        }
    }
    (threads, list)
}

#[test]
fn enumeration_preserves_filters_and_uses_last_valid_thread_count() {
    measure();
    let args = [
        "--test-threads=1",
        "--logfile",
        "out",
        "--test-threads",
        "4",
        "--logfile=other",
        "--test-threads=invalid",
        "--format=terse",
        "--skip",
        "slow",
        "fast",
    ]
    .map(String::from);
    assert_eq!(
        enumeration_args(&args),
        (Some(4), vec!["--skip", "slow", "fast"])
    );
    assert_eq!(
        enumeration_args(&["--test-threads=3".into(), "--test-threads=1".into()]).0,
        Some(1)
    );
}

fn test_plan() -> (usize, usize) {
    use std::{env, process::Command, thread};
    if env::var_os("NEXTEST").is_some() {
        return (1, 1);
    }
    let args: Vec<_> = env::args().skip(1).collect();
    let (threads, list_args) = enumeration_args(&args);
    let slots = threads
        .or_else(|| env::var("RUST_TEST_THREADS").ok()?.parse().ok())
        .unwrap_or_else(|| thread::available_parallelism().map_or(1, usize::from));
    if slots == 1 {
        return (1, 1);
    }

    // Ask libtest to apply the same filters. Listing runs no test bodies.
    let list = Command::new(env::current_exe().unwrap())
        .arg("--list")
        .args(list_args)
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

#[cfg(feature = "std")]
mod host_ergonomics;
#[cfg(feature = "std")]
mod incremental_bvh_and_sleep_alloc;
mod netcode_reconcile;
#[cfg(feature = "std")]
mod steady_state;
mod symmetry_2d_regressions;
mod transactional_sleep_and_f64_regressions;
#[cfg(feature = "std")]
mod v04_steady_state;
