#[path = "../physics/baryx_engine.rs"]
mod baryx_engine;
#[cfg(feature = "physx")]
#[path = "../physics/physx_engine.rs"]
mod physx_engine;
#[path = "../physics/protocol.rs"]
mod protocol;
#[path = "../physics/rapier_engine.rs"]
mod rapier_engine;

use std::ffi::CString;
use std::process::ExitCode;

use protocol::{BoxSpec, Engine, Error, Output, Scene};

const USAGE: &str =
    "physics-compare [--engine all|baryx|rapier|physx] [--scenario NAME] [--soak] [--json]";

#[derive(PartialEq, Eq, Clone, Copy)]
enum Selection {
    All,
    Baryx,
    Rapier,
    Physx,
}

struct Options {
    engine: Selection,
    scenario: Option<String>,
    json: bool,
    soak: bool,
}

impl Options {
    fn parse() -> Result<Option<Self>, Error> {
        let mut options = Self {
            engine: Selection::All,
            scenario: None,
            json: false,
            soak: false,
        };
        let mut args = std::env::args().skip(1);
        while let Some(arg) = args.next() {
            match arg.as_str() {
                "--help" | "-h" => {
                    println!("{USAGE}");
                    return Ok(None);
                }
                "--engine" => {
                    options.engine = match args.next().as_deref() {
                        Some("all") => Selection::All,
                        Some("baryx") => Selection::Baryx,
                        Some("rapier") => Selection::Rapier,
                        Some("physx") if cfg!(feature = "physx") => Selection::Physx,
                        Some("physx") => {
                            return Err("rebuild with --features physx to select PhysX".into());
                        }
                        _ => return Err("expected an engine after --engine".into()),
                    }
                }
                "--scenario" => {
                    options.scenario = Some(args.next().ok_or("expected a name after --scenario")?)
                }
                "--json" => options.json = true,
                "--soak" => options.soak = true,
                _ => return Err(format!("unknown argument {arg}").into()),
            }
        }
        Ok(Some(options))
    }
}

type Build = fn(&Scene, &[BoxSpec], u32) -> Result<Box<dyn Engine>, Error>;

fn run() -> Result<u8, Error> {
    let Some(options) = Options::parse()? else {
        return Ok(0);
    };
    let scenes: Vec<_> = Scene::all()
        .iter()
        .enumerate()
        .filter(|(_, scene)| {
            options
                .scenario
                .as_deref()
                .is_none_or(|name| name == scene.name())
                && (options.engine != Selection::Physx || scene.dimensions == 3)
        })
        .collect();
    if scenes.is_empty() {
        return Err("no matching scenario for the selected engine".into());
    }

    let mut output = Output::new(options.json, options.soak);
    let mut exit = 0;
    for (index, scene) in scenes {
        let boxes = scene.boxes();
        let engines: &[(Selection, &str, u32, Build)] = &[
            (Selection::Baryx, "Baryx", 8, baryx_engine::build),
            (
                Selection::Rapier,
                rapier_engine::LABEL,
                rapier_engine::MAX_THREADS,
                rapier_engine::build,
            ),
            #[cfg(feature = "physx")]
            (
                Selection::Physx,
                physx_engine::LABEL,
                8,
                physx_engine::build,
            ),
        ];
        for &(engine, label, max_threads, build) in engines {
            if (options.engine != Selection::All && options.engine != engine)
                || (engine == Selection::Physx && scene.dimensions != 3)
            {
                continue;
            }
            let c_label = CString::new(label)?;
            for threads in [1, 8]
                .into_iter()
                .filter(|&n| n <= max_threads.min(scene.max_threads))
            {
                eprintln!("{label} {} {threads}T", scene.name());
                let mut measure = || {
                    let scene = &Scene::all()[index];
                    let mut world = build(scene, &boxes, threads)?;
                    output.measure(scene, &boxes, &c_label, threads, world.as_mut())
                };
                let result = if engine == Selection::Rapier && scene.ray_count == 0 {
                    rapier_engine::with_pool(threads, measure)
                } else {
                    measure()
                };
                match result {
                    Ok(true) => {}
                    Ok(false) if exit == 0 => exit = 2,
                    Ok(false) => {}
                    Err(err) => {
                        eprintln!("measurement error: {err}");
                        exit = 1;
                    }
                }
            }
        }
    }
    Ok(exit)
}

fn main() -> ExitCode {
    match run() {
        Ok(code) => ExitCode::from(code),
        Err(err) => {
            eprintln!("{err}\n{USAGE}");
            ExitCode::FAILURE
        }
    }
}
