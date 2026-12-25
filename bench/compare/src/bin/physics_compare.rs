#[path = "../physics/baryx_engine.rs"]
mod baryx_engine;
#[cfg(feature = "physx")]
#[path = "../physics/physx_engine.rs"]
mod physx_engine;
#[path = "../physics/protocol.rs"]
mod protocol;
#[path = "../physics/rapier_engine.rs"]
mod rapier_engine;

#[cfg(not(feature = "physx"))]
fn physx(_: &protocol::Fixture, _: u32) -> protocol::Result<Box<dyn protocol::Engine>> {
    Err("missing: rebuild with --features physx".into())
}
#[cfg(feature = "physx")]
use physx_engine::build as physx;
fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    if args.iter().any(|a| a == "--diff-oracle") {
        std::process::exit(baryx_compare::diff_oracle::run_cli(&args));
    }
    use protocol::adapter;
    std::process::exit(protocol::run(&[
        adapter!(c"baryx", 3, baryx_engine::build),
        adapter!(c"baryx", 2, baryx_engine::build),
        adapter!(c"rapier3d", 3, rapier_engine::build),
        adapter!(c"rapier2d", 2, rapier_engine::build),
        adapter!(c"physx", 3, physx),
    ]));
}
