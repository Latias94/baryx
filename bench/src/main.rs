//! Command line entry point for the benchmark arena.
#![forbid(unsafe_code)]
use std::{env, process::ExitCode};
fn main() -> ExitCode {
    let mut args = env::args().skip(1);
    let mut gates = Vec::new();
    let mut options = baryx_bench::Options::default();
    let mut extensions = false;
    let mut quick = cfg!(debug_assertions);
    let mut json = false;
    while let Some(a) = args.next() {
        match a.as_str() {
            "--full" | "--quick" | "--soak" => {
                quick = a == "--quick";
                options.full = a == "--full";
                options.soak = a == "--soak";
            }
            "--scale" => {
                let Some(scale) = args.next() else {
                    return ExitCode::from(2);
                };
                match scale.to_ascii_lowercase().as_str() {
                    "quick" => {
                        quick = true;
                        options.full = false;
                        options.soak = false;
                    }
                    "full" => {
                        quick = false;
                        options.full = true;
                        options.soak = false;
                    }
                    _ => return ExitCode::from(2),
                }
            }
            "--dump-parity" => options.dump_parity = true,
            "--lab-grid" => options.lab_grid = true,
            "--suite" => {
                if args.next().as_deref() == Some("extensions") {
                    extensions = true;
                } else {
                    return ExitCode::from(2);
                }
            }
            "--extension" => {
                if let Some(extension) = args.next() {
                    extensions = true;
                    gates.push(extension.to_ascii_lowercase());
                } else {
                    return ExitCode::from(2);
                }
            }
            "--json" => json = true,
            "--profile" => options.profile = true,
            "--simd-compare" => options.compare = true,
            "--gate" => {
                if let Some(g) = args.next() {
                    gates.push(g.to_ascii_lowercase())
                } else {
                    return ExitCode::from(2);
                }
            }
            "--soak-ticks" => {
                let Some(raw) = args.next() else {
                    return ExitCode::from(2);
                };
                let Ok(ticks) = raw.parse::<usize>() else {
                    return ExitCode::from(2);
                };
                if ticks < 200 {
                    eprintln!("--soak-ticks must be >= 200");
                    return ExitCode::from(2);
                }
                options.soak_ticks = Some(ticks);
            }
            _ => {
                eprintln!(
                    "baryx-bench [--quick|--soak|--full|--scale quick|full] [--gate b1 ... | --gate soak20k] [--soak-ticks N] [--suite extensions] [--extension E1 ...] [--json] [--profile] [--simd-compare] [--lab-grid|--dump-parity]"
                );
                return ExitCode::from(if a == "--help" { 0 } else { 2 });
            }
        }
    }
    if extensions {
        if options.compare
            || options.lab_grid
            || options.dump_parity
            || options.profile
            || options.soak
        {
            return ExitCode::from(2);
        }
        #[cfg(feature = "extensions")]
        {
            use baryx_bench::extensions::{Scale, run_suite};
            let scale = if quick { Scale::Quick } else { Scale::Full };
            return run_suite(scale, json, &gates);
        }
        #[cfg(not(feature = "extensions"))]
        {
            let _ = quick;
            eprintln!("Enable the extensions feature to run this suite");
            return ExitCode::from(2);
        }
    }
    if json {
        return ExitCode::from(2);
    }
    if baryx_bench::run(options, gates) {
        ExitCode::SUCCESS
    } else {
        ExitCode::FAILURE
    }
}
