//! Command line entry point for the benchmark arena.
#![forbid(unsafe_code)]
use std::{env, process::ExitCode};
fn main() -> ExitCode {
    let mut args = env::args().skip(1);
    let mut gates = Vec::new();
    let mut options = baryx_bench::Options::default();
    while let Some(a) = args.next() {
        match a.as_str() {
            "--full" | "--quick" | "--soak" => {
                options.full = a == "--full";
                options.soak = a == "--soak";
            }
            "--dump-parity" => options.dump_parity = true,
            "--lab-grid" => options.lab_grid = true,
            "--profile" => options.profile = true,
            "--simd-compare" => options.compare = true,
            "--gate" => {
                if let Some(g) = args.next() {
                    gates.push(g.to_ascii_lowercase())
                } else {
                    return ExitCode::from(2);
                }
            }
            _ => {
                eprintln!(
                    "baryx-bench [--quick|--soak|--full] [--gate b1 ...] [--profile] [--simd-compare] [--lab-grid|--dump-parity]"
                );
                return ExitCode::from(if a == "--help" { 0 } else { 2 });
            }
        }
    }
    if baryx_bench::run(options, gates) {
        ExitCode::SUCCESS
    } else {
        ExitCode::FAILURE
    }
}
