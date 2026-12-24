<div align="center">

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/logo-dark.svg">
  <source media="(prefers-color-scheme: light)" srcset="docs/assets/logo-light.svg">
  <img alt="Baryx" src="docs/assets/logo-dark.svg" width="76">
</picture>

# Baryx

**Deterministic 2D and 3D rigid-body physics in Rust**

Run the same fixed ticks on desktop, mobile and WebAssembly. Replay them bit for bit with wide SIMD enabled.

[![CI](https://github.com/Latias94/baryx/actions/workflows/ci.yml/badge.svg)](https://github.com/Latias94/baryx/actions/workflows/ci.yml)
[![License](https://img.shields.io/badge/license-MIT%20or%20Apache--2.0-45efb5)](#license)
[![Rust](https://img.shields.io/badge/Rust-1.88%2B%20(verim%201.85%2B)-ffb454)](Cargo.toml)
[![no_std](https://img.shields.io/badge/no__std-%2B%20alloc-38bdf8)](#features)
[![WASM](https://img.shields.io/badge/WASM-simd128-7965d6)](#features)
[![Docs](https://img.shields.io/badge/docs-guide-0e7490)](https://latias94.github.io/baryx/)

[**Guide**](https://latias94.github.io/baryx/) · [Host integration](docs/host-integration.md) · [API reference](https://docs.rs/baryx) · [Quickstart](#30-second-quickstart) · [Examples](#examples) · [Benchmarks](#benchmarks)

</div>

| [3D · Stack impact](examples/hello_3d.rs) | [Netcode · Restore and replay](examples/rollback_netcode.rs) |
| :---: | :---: |
| ![A ball strikes a settling pyramid of boxes. Coral points mark contacts.](docs/assets/gifs/pyramid-3d.gif) | ![An alternate impulse changes the hash. Restoring the snapshot and replaying the original input matches the reference.](docs/assets/gifs/rollback-replay.gif) |
| **[Character · Stairs and lift](examples/character_virtual.rs)** | **[2D · Rotating tumbler](tools/record-gifs/src/scenes.rs)** |
| ![A virtual capsule climbs four steps and rides a moving platform.](docs/assets/gifs/character-stairs.gif) | ![A rotating drum mixes boxes, circles and capsules.](docs/assets/gifs/tumbler-2d.gif) |

These [recordings](tools/record-gifs/) come from the engines' debug draw callbacks. The replay checks all 32 bytes of the BLAKE3 digest at each displayed replay tick. The HUD shows the first four.

## Why Baryx?

- **Keep SIMD on during rollback.** Engines that require disabling SIMD for deterministic play give up throughput. Baryx keeps the same result bits across Scalar4, SSE2, AVX2, NEON and Wasm SIMD128 and across 1–16 workers for identical fixed inputs and configuration.
- **Pay for the dimension you ship.** The two engines share scheduling, island management and rollback. Each has its own geometry and solver. Use either one with an existing ECS or a simple game loop.
- **Rewind without copying a whole world.** Two-tier copy-on-write snapshots share unchanged storage. Reuse snapshot slots and warm up pools and scratch buffers to keep stepping, capture, restore and ray casts allocation-free in steady state.
- **Choose your coordinate frame.** Use `shift_origin` to keep f32 coordinates near the action. Enable `f64-world` for precise absolute positions while retaining f32 local dynamics and the existing f32 API.
- **Add gameplay systems as needed.** `CharacterVirtual` handles stairs and moving supports. Vehicles probe terrain with virtual wheels. Ragdolls support passive motion, active pose drives and reduced-coordinate articulations.
- **Use the math independently.** [verim](crates/verim/README.md) provides deterministic vector, quaternion and SIMD kernels and network quantization with zero mandatory dependencies and no allocator.

## 30-second quickstart

From a checkout, run either example with Rust 1.88 or newer (`verim` alone supports Rust 1.85+).

```sh
cargo run --locked --example hello_2d
cargo run --locked --example hello_3d
```

Both build a 21-box pyramid. Watch `moved` drop as the stack sleeps and compare the cumulative contact event count with the current debug geometry.

To use the facade in a new project, run `cargo add baryx@0.1`. Each snippet is a complete program.

### 2D · Step a falling circle

```rust
use baryx::d2::prelude::*;

fn main() -> Result<(), PhysicsError> {
    let mut world = World2d::new();
    let ball = world.create_body(BodyDesc2d::dynamic_at(Vec2::Y))?;
    let shape = Shape2d::Circle(Circle2d::try_new(0.25)?);
    world.attach_shape(ball, ShapeDesc2d::new(shape))?;
    world.step_default(1.0 / 60.0)?;
    println!("moved={}", world.moved_bodies().len());
    Ok(())
}
```

### 3D · Rewind a falling sphere

```rust
use baryx::d3::prelude::*;

fn main() -> Result<(), PhysicsError> {
    let mut world = World3d::new();
    let ball = world.create_body(BodyDesc3d::dynamic_at(Vec3::Y))?;
    let shape = Shape3d::Sphere(Sphere3d::try_new(0.25)?);
    world.attach_shape(ball, ShapeDesc3d::new(shape))?;
    let mut before = World3dSnapshot::default();
    world.capture_snapshot(&mut before);
    world.step(1.0 / 60.0)?;
    world.restore_snapshot(&before)?;
    assert_eq!(world.body_transform(ball).unwrap().p, Vec3::Y);
    Ok(())
}
```

Read events and `moved_bodies()` after each fixed tick. Call `sync_queries()` after topology edits if you query before stepping. A ray starting inside a solid or on its boundary reports `started_inside` at `t = 0`.

## Benchmarks

Selected passing results from Benchmark v1 on commit `290d78d` (Windows x64, 8C/16T AVX2, sequential idle-CPU release runs across 7 engines: Baryx, Rapier 0.36.1, PhysX 5.1.3 TGS, Jolt 5.7.0, Box3D 0.2.0, Box2D 3.3.0). Times are median step duration unless marked otherwise. Throughput depends on hardware, scene and solver settings.

| Workload | Budget | Baryx | Field context |
| --- | ---: | ---: | --- |
| `3D-Pyramid-5k` | 8T | **6.11 ms** | 5k boxes, **1.05 mm** penetration (PhysX 3.30, Jolt 4.07, Rapier3D 4.86, Box3D 2.65) |
| `3D-ManyIslands-4k` | 1T / 8T | **5.44 / 2.47 ms** | 4k bodies; 1T beats Jolt (6.38 ms) and Box3D (17.19 ms) |
| `3D-Sleeping-50k` | 1T | **0.442 ms** | 50k sleeping, 200 awake; beats PhysX (0.549 ms) and Jolt (0.868 ms); Rapier3D fails |
| `3D-HeavyOnLight-100` | 8T | **0.326 ms** | 100:1 mass ratio; **only passing 3D engine** (all 4 competitors fail gate) |
| `3D-CCD-Wall` | 1T | **17.28 ms** | 10k high-speed bullets, 0 tunnels; beats PhysX (31.27 ms); Box3D & Rapier3D fail |
| `3D-MeshDrop-4k` | 8T | **15.60 ms** | 4k slender boxes on 32k-tri ridge mesh, 0 escapes (Jolt fails gate) |
| `3D-Raycast-50k` / `BoxOverlap-50k` | 1T | **576 / 684 ns** | Ray beats Rapier3D, Jolt & Box3D; overlap beats Box3D (918 ns) & Jolt (1626 ns) |
| `2D-JointGrid-10k` | 1T / 8T | **2.92 / 2.29 ms** | 19,800 revolute joints, 9.76 mm RMS; **#1 at 1T** (Box2D 6.18 ms; Rapier2D fails) |
| `2D-HeavyOnLight-100` / `2D-CCD-Wall` | 1T | **0.164 / 13.39 ms** | **Only passing 2D engine** on both scenes (Box2D & Rapier2D fail gates) |
| `2D-Pyramid-500` / `2D-Sleeping-10k` | 1T | **0.328 / 0.066 ms** | Pyramid beats Rapier2D (0.370 ms); Sleeping passes (Rapier2D fails) |
| `2D-Raycast-10k` / `BoxOverlap-10k` | 1T | **261 / 206 ns** | **#1 raycast** (Rapier2D 341 ns, Box2D 402 ns); 2.3× faster overlap than Box2D |

In the companion `verim-bench` AVX2 (8-lane) run, `verim` reached **1.10 ns** `sin_cos` (**13.5×** faster than `std` libm, ≤ 1 ULP), **1.86 ns** `atan2` (**10.2×**, ≤ 3 ULP), **1.44 ns** `exp`, and **1.48 ns** `ln`, with backend parity digest `0x97a74f318212cca7` and an exhaustive 2³² `f32` sweep proving 0-bit parity across `Scalar4`, `Sse2`, and `Avx2`. See the [full comparison methodology](website/src/content/docs/benchmarks/overview.mdx) and [math comparison](crates/verim/README.md#performance).

[Stability gates and fixtures](bench/README.md) · [Cross-engine protocol](bench/compare/README.md) · [Architecture](ARCHITECTURE.md)

## Choose a crate

The dependency graph runs from standalone math at depth 0 to the facade at depth 5. The engine crates never depend on the other dimension.

| Depth | Crate | Choose it for | Workspace inputs |
| ---: | --- | --- | --- |
| 5 | [baryx](src/lib.rs) | One import path for a game | Core, foundation, selected engines and extensions |
| 4 | [baryx-character](crates/baryx-character/) | Sweeps, steps, sliding and supports | Selected engines and geometry, core, foundation |
| 4 | [baryx-vehicle](crates/baryx-vehicle/) | Suspension, steering and tire grip | 3D engine and geometry, core, foundation |
| 4 | [baryx-ragdoll](crates/baryx-ragdoll/) | Pooled skeletons and pose drives | 3D engine and geometry, core, foundation |
| 3 | [baryx-2d](crates/baryx-2d/) | `World2d`, contacts and CCD | geom2d, core, foundation |
| 3 | [baryx-3d](crates/baryx-3d/) | `World3d`, joints and streaming | geom3d, core, foundation |
| 2 | [baryx-geom2d](crates/baryx-geom2d/) | Planar shapes, manifolds and casts | Foundation |
| 2 | [baryx-geom3d](crates/baryx-geom3d/) | Convex queries, meshes and heightfields | Foundation |
| 2 | [baryx-core](crates/baryx-core/) | Scheduling, islands and rollback rings | Foundation |
| 1 | [baryx-foundation](crates/baryx-foundation/) | BVH4, generational IDs, CoW pages and digests | verim |
| 0 | [verim](crates/verim/) | Deterministic math and packet formats | None |

## Features

All 11 libraries declare `#![no_std]`. Physics uses `alloc`. For a 3D-only build with an allocator, select the dimension explicitly.

```toml
[dependencies]
baryx = { version = "0.1", default-features = false, features = ["3d"] }
```

| Facade feature | Effect |
| --- | --- |
| `std` (default) | Native runtime SIMD detection and scoped thread scheduler |
| `2d`, `3d` (both default) | Independent engines at `baryx::d2` and `baryx::d3` |
| `character` | Controller for each selected dimension |
| `vehicle`, `ragdoll` | Corresponding extension, each enables `3d` |
| `articulation` | Reduced-coordinate trees in enabled 3D and ragdoll crates |
| `f64-world` | Additional `World2dF64` or `World3dF64` types in selected engines |
| `detlog` | Forward the determinism log feature. Turn on recording in the solver configuration. |
| `glam` | Conversions at the public math boundary |
| `bytemuck` | Plain-data traits for supported types |

For WebAssembly, build for `wasm32-unknown-unknown`. Set `-C target-feature=+simd128` in Rust flags when the deployment supports SIMD128. The portable fallback uses Scalar4.

## Examples

Run any facade example with `cargo run --locked --all-features --example <name>`. The table lists the minimum features for `--no-default-features`. The last row belongs to the standalone math package.

| Example | Required features | What to check |
| --- | --- | --- |
| [hello_2d](examples/hello_2d.rs) | `2d` | Sleeping boxes, contact events and debug draw counts |
| [hello_3d](examples/hello_3d.rs) | `3d` | 3D pyramid and incremental motion records |
| [joints_3d](examples/joints_3d.rs) | `3d` | Suspended revolute bridge, motorized rotor and limited prismatic piston |
| [scene_queries](examples/scene_queries.rs) | `3d` | Rays, inside-solid fallback projection, convex sweeps and sensor overlaps |
| [character_virtual](examples/character_virtual.rs) | `3d,character` | Riser clearance, slope gain, moving support and a mesh seam |
| [vehicle_3d](examples/vehicle_3d.rs) | `3d,vehicle` | Ride height, wheel load, steering and braking on uneven terrain |
| [ragdoll_active](examples/ragdoll_active.rs) | `3d,ragdoll,articulation` | Passive fall, host-assisted recovery and articulated links |
| [rollback_netcode](examples/rollback_netcode.rs) | `3d` | Divergent prediction, exact replay and a four-byte orientation |
| [large_world_f64](examples/large_world_f64.rs) | `3d,f64-world` | Background terrain preparation and 30 mm of travel at 50 km |
| [ecs_custom_scheduler](examples/ecs_custom_scheduler.rs) | `3d` | Custom worker dispatch, ordered commands, filtered ray and ECS updates |
| [verim_simd_parity](crates/verim/examples/verim_simd_parity.rs) | None | `cargo run --locked -p verim --example verim_simd_parity` |

| [3D · Vehicle suspension](examples/vehicle_3d.rs) | [3D · Revolute bridge](examples/joints_3d.rs) |
| :---: | :---: |
| ![Four virtual wheels compress over speed bumps with Ackermann steering.](docs/assets/gifs/vehicle-3d.gif) | ![A seven-plank revolute suspension bridge flexes under a heavy sphere.](docs/assets/gifs/joints-bridge.gif) |
| **[Passive fall and host-assisted pose recovery](examples/ragdoll_active.rs)** | **[Same kinematic target at 50 km](examples/large_world_f64.rs)** |
| ![One ragdoll stays down while the second recovers using joint motors and a pelvis spring.](docs/assets/gifs/ragdoll-active.gif) | ![Sub-centimeter motion with f64 positions compared with an unshifted f32 world.](docs/assets/gifs/large-world-f64.gif) |

## Documentation and contributing

Start with the [guide](https://latias94.github.io/baryx/), [host integration best practices](docs/host-integration.md), or the [API reference](https://docs.rs/baryx).
For implementation changes, read the [architecture map](ARCHITECTURE.md) and [decision records](docs/adr/README.md), then run the [workspace checks](AGENTS.md#verified-commands). Include the fixed input sequence, enabled features and first differing tick when [reporting a replay mismatch](https://github.com/Latias94/baryx/issues).

## License

Dual-licensed under [MIT](LICENSE-MIT) or [Apache-2.0](LICENSE-APACHE) at your option.
