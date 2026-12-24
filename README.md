<div align="center">

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/Latias94/baryx/main/docs/assets/logo-dark.svg">
  <source media="(prefers-color-scheme: light)" srcset="https://raw.githubusercontent.com/Latias94/baryx/main/docs/assets/logo-light.svg">
  <img alt="Baryx" src="https://raw.githubusercontent.com/Latias94/baryx/main/docs/assets/logo-dark.svg" width="76">
</picture>

# Baryx

**Deterministic 2D and 3D rigid-body physics in pure Rust**

Bit-exact fixed-step simulation across x86-64, AArch64, and WebAssembly—with wide SIMD and multithreading kept on during rollback.

[![CI](https://github.com/Latias94/baryx/actions/workflows/ci.yml/badge.svg)](https://github.com/Latias94/baryx/actions/workflows/ci.yml)
[![License](https://img.shields.io/badge/license-MIT%20or%20Apache--2.0-45efb5)](#license)
[![Rust](https://img.shields.io/badge/Rust-1.88%2B%20(verim%201.85%2B)-ffb454)](https://github.com/Latias94/baryx/blob/main/Cargo.toml)
[![no_std](https://img.shields.io/badge/no__std-%2B%20alloc-38bdf8)](#cargo-features)
[![WASM](https://img.shields.io/badge/WASM-simd128-7965d6)](#cargo-features)
[![Docs](https://img.shields.io/badge/docs-guide-0e7490)](https://frankorz.com/baryx/)

[**Live WASM Playground**](https://frankorz.com/baryx/showcase/playground/) · [**Guide**](https://frankorz.com/baryx/) · [**Host Integration**](https://github.com/Latias94/baryx/blob/main/docs/host-integration.md) · [API Reference](https://docs.rs/baryx) · [Benchmarks](#benchmarks) · [Examples](#examples)

</div>

| [3D · Stack impact](https://github.com/Latias94/baryx/blob/main/examples/hello_3d.rs) ([Play live ↗](https://frankorz.com/baryx/showcase/playground/?scene=pyramid)) | [2D · Rotating tumbler](https://github.com/Latias94/baryx/blob/main/examples/joints_and_terrain_2d.rs) ([Play live ↗](https://frankorz.com/baryx/showcase/playground/?scene=tumbler)) |
| :---: | :---: |
| ![A ball strikes a settling pyramid of boxes. Coral points mark contacts.](https://raw.githubusercontent.com/Latias94/baryx/main/docs/assets/gifs/pyramid-3d.gif) | ![A rotating drum mixes 2D boxes, circles, and capsules.](https://raw.githubusercontent.com/Latias94/baryx/main/docs/assets/gifs/tumbler-2d.gif) |
| **[Rollback · 0-bit exact replay](https://github.com/Latias94/baryx/blob/main/examples/rollback_netcode.rs)** ([Play live ↗](https://frankorz.com/baryx/showcase/playground/?scene=rollback)) | **[Character · Stairs & moving lift](https://github.com/Latias94/baryx/blob/main/examples/character_virtual.rs)** ([Play live ↗](https://frankorz.com/baryx/showcase/playground/?scene=character)) |
| ![An alternate impulse changes the hash. Restoring the snapshot and replaying the original input matches the reference.](https://raw.githubusercontent.com/Latias94/baryx/main/docs/assets/gifs/rollback-replay.gif) | ![A virtual capsule climbs four steps and rides a moving platform.](https://raw.githubusercontent.com/Latias94/baryx/main/docs/assets/gifs/character-stairs.gif) |

All recordings are generated directly from Baryx's `DebugDraw` callbacks ([tools/record-gifs](https://github.com/Latias94/baryx/tree/main/tools/record-gifs)). The rollback HUD checks all 32 bytes of the internal BLAKE3 state digest at every tick.

## Why Baryx?

- **SIMD stays on during rollback.** Bit-identical simulation across `Scalar4`, `Sse2`, `Avx2` (8-wide), `Neon`, and `Wasm128`, and across 1–16 worker threads for identical fixed inputs and configuration—verified across Windows x86-64, Apple Silicon AArch64, and WebAssembly.
- **Pay only for the crates you ship.** `baryx-2d` and `baryx-3d` are dimension-isolated (`#![no_std]` + `alloc`), `#![forbid(unsafe_code)]` covers 9 of the 11 libraries (the remaining SIMD and disjoint-slice internals pass Miri with 0 UB), and there is no C++ toolchain or mandatory ECS coupling.
- **Zero-allocation steady state & fast rewind.** Two-tier copy-on-write snapshots (`capture_snapshot`, `restore_snapshot`, `RollbackRing`) share unchanged pages. Once pools and scratch buffers are warmed, stepping, rollback, and ray/sweep queries perform zero heap allocations.
- **First-class 2D & 3D geometry and terrain.** `baryx-2d` pairs an 8-wide SIMD contact & revolute-joint solver with ghost-vertex `ChainSegment2d` terrain, one-way platforms, and `World2d::shift_origin`; `baryx-3d` adds active-edge `TriMesh3d` (with 1-ring ghost halos), perforated `HeightField3d`, native **`VoxelGrid3d`** (6-face internal culling, 12-edge seam suppression, per-voxel materials, and `4×4×4` BVH4), baked `ScaledShape3d`, Featherstone articulations, and custom `UserConstraint3d` rows.
- **Open-world coordinates without sacrificing SIMD.** Rebase `f32` worlds with `shift_origin(delta)` or enable `f64-world` (`World2dF64` / `World3dF64`) for double-precision absolute positions with `f32` local solving, background static terrain/voxel chunk streaming, and built-in relative-origin readback.
- **Gameplay controllers out of the box.** Composable `baryx-character` (`CharacterVirtual2d`/`3d`), `baryx-vehicle` (ray/sphere/cylinder wheel probes, Ackermann steering, differentials), and `baryx-ragdoll` (preallocated pools, active pose drives, and Featherstone `ArticulatedRagdoll3d`).
- **Standalone deterministic math (`verim`).** [verim](https://github.com/Latias94/baryx/blob/main/crates/verim/README.md) ships separately with `#![no_std]`, zero allocator, zero mandatory dependencies, MSRV 1.85, wide-SIMD transcendentals, and 4-byte quaternion quantization—ready for lockstep netcode and animation pipelines.

## 30-second quickstart

Requires Rust **1.88+** (`verim` alone supports Rust **1.85+**). From a checkout, run any example immediately:

```sh
cargo run --locked --example hello_2d
cargo run --locked --features character --example joints_and_terrain_2d
cargo run --locked --example hello_3d
```

To add the facade crate to a project:

```toml
[dependencies]
baryx = "0.1"
```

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

### 3D · Capture, step, and rewind a sphere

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

> Integrating into a game engine, ECS loop, or animation/IK stack? Read the single-source [**Host Engine Integration Best Practices**](https://github.com/Latias94/baryx/blob/main/docs/host-integration.md) for canonical fixed-tick ordering, `render_origin` precision bridging, `started_inside` / `ShapeCastStatus` semantics, and rollback state hygiene.

## Benchmarks

Sequential idle-CPU release measurements from the [cross-engine benchmark suite](https://github.com/Latias94/baryx/tree/main/bench/compare) (Windows x64, 8C/16T AVX2, Rust 1.100.0, `v0.1.0` codebase). All seven engine columns share one C17 fixture generator and an independent `f64` stability oracle. **Lower is faster**; **`FAIL`** means the engine violated the shared penetration, drift, joint, tunnel, or sleep gate (not a crash) and is excluded from winners.

### Physics pass-rate summary (Tier-1 stability-gated workloads)

| Dimension | Workloads | Baryx | Box3D / Box2D | PhysX 5.1.3 TGS | Jolt 5.7.0 | Rapier 0.36.1 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| **2D** | 10 | **8 / 10 (1st)** | 6 / 10 (Box2D 3.3.0) | — | — | 4 / 10 |
| **3D** | 16 | **10 / 16 (tied 1st)** | **10 / 16** (Box3D 0.2.0) | 9 / 16 | 8 / 16 | 8 / 16 |

### Selected physics workloads (medians)

| Workload | Threads | Baryx | Passing field medians (for context) |
| --- | ---: | ---: | --- |
| `2D-JointGrid-10k` (19.8k joints) | 1T / 8T | **2.56** / 1.91 ms | **#1 at 1T** (2.36× Box2D 6.04 / **1.44** ms; Rapier2D FAIL) |
| `2D-HeavyOnLight-100` (100:1) | 1T | **0.151 ms** | **Only passing 2D engine** (Box2D & Rapier2D FAIL) |
| `2D-CCD-Wall` (10k bullets) | 1T | **15.86 ms** | **Only passing 2D engine** (Box2D & Rapier2D FAIL) |
| `2D-Pyramid-500` / `Sleeping-10k` | 1T | 0.294 / 0.057 ms | Beats Rapier2D (0.345 / FAIL); Box2D **0.166 / 0.035** ms |
| `2D-Raycast-10k` / `BoxOverlap-10k` | 1T | **251 / 153 ns** | **#1 in both** (Rapier2D 257 / 179, Box2D 332 / 442 ns) |
| `3D-HeavyOnLight-100` (100:1) | 1T / 8T | **0.524 / 0.278 ms** | **Only passing 3D engine** (all 4 competitors FAIL) |
| `3D-Sleeping-50k` (50k sleep) | 1T | 0.264 ms | ~2× faster than PhysX (0.514) & Jolt (0.544); Box3D **0.104**; Rapier3D FAIL |
| `3D-Pyramid-5k` (5k boxes) | 8T | 3.60 ms | Beats Rapier3D (3.93) & Jolt (3.93) with **1.04 mm** pen; Box3D **1.96**, PhysX 2.62 |
| `3D-CCD-Wall` (10k bullets) | 1T | 20.32 ms | Beats PhysX (29.17); Jolt **9.59**; Box3D & Rapier3D FAIL |
| `3D-ManyIslands-4k` (4k bodies) | 1T / 8T | 6.92 / 2.30 ms | Jolt **4.26 / 1.13**, PhysX 4.31 / 1.23, Box3D 4.91 / 1.39, Rapier3D 5.67 / 1.31 |
| `3D-MeshDrop-4k` (32k-tri mesh) | 8T | 12.64 ms | 0 escapes PASS (Jolt FAIL); Box3D **0.81**, PhysX 1.49, Rapier3D 2.01 |
| `3D-Raycast-50k` / `BoxOverlap-50k` | 1T | 364 / 477 ns | Ray beats PhysX (382), Jolt (440), Box3D (699); Rapier3D **364** / 440; PhysX **420** |

### Standalone `verim` math (`verim-bench`, ns/op, 16,384 items/batch)

`verim` enforces bit-exact cross-ISA parity (`Scalar4 == Sse2 == Avx2 == Neon` digest `0x3b8b5e0c68403439`, zero FMA, zero `libm`). Linear-algebra rows compare scalar batches against `glam 0.34.4` (16-byte SSE, host `libm` in `slerp`) and `nalgebra 0.35.0` (unchecked `normalize`); transcendental rows show both **1× scalar** and **8× AVX2** against scalar `std` (`libm`).

| Linear algebra (`f32`) | verim | glam 0.34.4 | nalgebra 0.35.0 | Transcendentals (`f32`) | verim 1× | verim AVX2 8× | `std` (`libm`, 1×) |
| --- | ---: | ---: | ---: | --- | ---: | ---: | ---: |
| `Quat` mul + rotate `Vec3` | 2.93 | 4.56 | **2.56** | `sin_cos` (≤ 2 ULP) | 8.34 | **0.88** (14.6×) | 12.83 |
| `Quat::slerp` | 26.99 | **18.07** | 27.84 | `atan2` (≤ 3 ULP) | 2.56 | **1.28** (13.0×) | 16.65 |
| `Mat4` multiply | 4.71 | **3.69** | 7.84 | `exp` (≤ 1 ULP) | 1.68 | **0.76** (3.4×) | 2.57 |
| `Mat4` inverse (`_or_zero`) | 10.32 | **6.89** | 34.43 | `ln` (≤ 1 ULP) | 1.62 | **1.07** (2.7×) | 2.91 |
| `Vec3` dot+cross+norm | 3.56 | 2.25 | **1.89** | `powf` (1 ULP) | 20.09 | **3.07** (2.3×) | 7.18 |

Full methodology, p99 tail metrics, quantization timings (`u32` pack/unpack **13.1 / 6.9 ns**), and reproduction commands live in the [Benchmark Methodology Guide](https://frankorz.com/baryx/benchmarks/overview/).

**Transparent roadmap (`v0.2` focus)**: `3D-JointGrid-10k` and `3D-OneIsland-4k` (porting the 8-wide SIMD rigid joint path from `baryx-2d` to `baryx-3d`), dense `TriMesh` narrowphase throughput (`3D-MeshDrop-4k` / `3D-RayMesh-128k`), and 3D joint-island throughput (`3D-ManyIslands-4k`).

[Full benchmark methodology](https://frankorz.com/baryx/benchmarks/overview/) · [`verim` math benchmarks](https://github.com/Latias94/baryx/blob/main/crates/verim/README.md#performance) · [Fixtures & gates](https://github.com/Latias94/baryx/blob/main/bench/README.md) · [Cross-engine harness](https://github.com/Latias94/baryx/blob/main/bench/compare/README.md)

## Workspace architecture

The 11 publishable crates form a strict DAG from zero-dependency math at depth 0 to the unified facade at depth 5. `baryx-2d` never pulls 3D code, and `baryx-3d` never pulls 2D code.

| Depth | Crate | Role | MSRV | `unsafe` |
| ---: | --- | --- | ---: | --- |
| 5 | [baryx](https://github.com/Latias94/baryx/blob/main/src/lib.rs) | Unified facade across dimensions and extensions | 1.88 | Forbidden |
| 4 | [baryx-character](https://github.com/Latias94/baryx/tree/main/crates/baryx-character) | 2D/3D `CharacterVirtual` (stairs, slopes, moving supports) | 1.88 | Forbidden |
| 4 | [baryx-vehicle](https://github.com/Latias94/baryx/tree/main/crates/baryx-vehicle) | 3D wheeled suspension, steering, and tire grip | 1.88 | Forbidden |
| 4 | [baryx-ragdoll](https://github.com/Latias94/baryx/tree/main/crates/baryx-ragdoll) | Pooled ragdolls, active pose drives, and articulations | 1.88 | Forbidden |
| 3 | [baryx-2d](https://github.com/Latias94/baryx/tree/main/crates/baryx-2d) | 2D rigid-body world, 8-wide SIMD contacts & joints, CCD | 1.88 | Forbidden |
| 3 | [baryx-3d](https://github.com/Latias94/baryx/tree/main/crates/baryx-3d) | 3D rigid-body world, 6DOF joints, streaming, articulations | 1.88 | Forbidden |
| 2 | [baryx-geom2d](https://github.com/Latias94/baryx/tree/main/crates/baryx-geom2d) | Stateless 2D shapes, manifolds, rays, and sweeps | 1.88 | Forbidden |
| 2 | [baryx-geom3d](https://github.com/Latias94/baryx/tree/main/crates/baryx-geom3d) | Stateless 3D shapes, active-edge TriMesh, heightfields, voxels, casts | 1.88 | Forbidden |
| 2 | [baryx-core](https://github.com/Latias94/baryx/tree/main/crates/baryx-core) | Scheduler, islands, 32-color graph, rollback rings | 1.88 | `disjoint` only (Miri) |
| 1 | [baryx-foundation](https://github.com/Latias94/baryx/tree/main/crates/baryx-foundation) | BVH4, min-heap `IdPool`, CoW pages, BLAKE3 digests | 1.88 | Forbidden |
| 0 | [verim](https://github.com/Latias94/baryx/tree/main/crates/verim) | Standalone `no_std`, zero-alloc deterministic math & SIMD | **1.85** | `simd` / `fp_guard` (Miri) |

## Cargo features

For a lean 3D-only `no_std` + `alloc` build:

```toml
[dependencies]
baryx = { version = "0.1", default-features = false, features = ["3d"] }
```

| Feature | Effect |
| --- | --- |
| `std` *(default)* | Runtime AVX2 detection and `ScopedThreadScheduler` |
| `2d`, `3d` *(default)* | Independent engines at `baryx::d2` and `baryx::d3` |
| `f64-world` | Adds `World2dF64` / `World3dF64` alongside existing `f32` worlds |
| `character` | Exposes `baryx::character` for each enabled dimension |
| `vehicle`, `ragdoll` | Exposes 3D vehicle / ragdoll extensions (each enables `3d`) |
| `articulation` | Adds Featherstone `ArticulationTree` and `ArticulatedRagdoll3d` |
| `glam` | `From`/`Into` conversions at the math boundary (uses `glam/nostd-libm`) |
| `bytemuck` | `Pod` and `Zeroable` derives for supported plain-data types |

Set `SolverConfig::enable_determinism_log` to `true` at runtime to record checkpoints for the latest step. Determinism is always on.

For WebAssembly, compile for `wasm32-unknown-unknown` and pass `-C target-feature=+simd128` when SIMD128 is available (otherwise `Scalar4` produces bit-identical results).

## Examples

Run any example with `cargo run --locked --all-features --example <name>` (or pass only the minimum features listed below). Browse all cards and live recordings in the [Example Gallery](https://frankorz.com/baryx/showcase/examples/).

| Example | Min features | What it demonstrates |
| --- | --- | --- |
| [hello_2d](https://github.com/Latias94/baryx/blob/main/examples/hello_2d.rs) | `2d` | Sleeping 2D pyramid, contact events, and debug draw counts |
| [joints_and_terrain_2d](https://github.com/Latias94/baryx/blob/main/examples/joints_and_terrain_2d.rs) | `2d,character` | Box2D-style `ChainSegment2d` hillside, 2D revolute bridge, motor, `CharacterVirtual2d`, and `shift_origin` |
| [hello_3d](https://github.com/Latias94/baryx/blob/main/examples/hello_3d.rs) | `3d` | 3D pyramid and incremental `moved_bodies()` records |
| [joints_3d](https://github.com/Latias94/baryx/blob/main/examples/joints_3d.rs) | `3d` | Pre-sagged revolute bridge, motorized rotor, and limited prismatic piston |
| [custom_constraints](https://github.com/Latias94/baryx/blob/main/examples/custom_constraints.rs) | `3d` | Custom `UserConstraint3d` gear ratio, Atwood counterweight pulley, rack-and-pinion, and exact rollback |
| [scene_queries](https://github.com/Latias94/baryx/blob/main/examples/scene_queries.rs) | `3d` | Rays, `started_inside` fallback projection, convex sweeps, and sensor overlaps |
| [character_virtual](https://github.com/Latias94/baryx/blob/main/examples/character_virtual.rs) | `3d,character` | Stair climbing, slope limits, moving support, and mesh seams |
| [vehicle_3d](https://github.com/Latias94/baryx/blob/main/examples/vehicle_3d.rs) | `3d,vehicle` | Ride height, wheel loads, Ackermann steering, and braking on bumps |
| [ragdoll_active](https://github.com/Latias94/baryx/blob/main/examples/ragdoll_active.rs) | `3d,ragdoll,articulation` | Passive fall, active pose recovery, and reduced-coordinate links |
| [rollback_netcode](https://github.com/Latias94/baryx/blob/main/examples/rollback_netcode.rs) | `3d` | Divergent prediction, exact CoW replay, and 4-byte orientation packing |
| [large_world_f64](https://github.com/Latias94/baryx/blob/main/examples/large_world_f64.rs) | `3d,f64-world` | Background terrain chunk prep and sub-centimeter motion at 50 km |
| [ecs_custom_scheduler](https://github.com/Latias94/baryx/blob/main/examples/ecs_custom_scheduler.rs) | `3d` | Custom `TaskScheduler`, ordered `CommandBuffer`, and sparse ECS writeback |
| [verim_simd_parity](https://github.com/Latias94/baryx/blob/main/crates/verim/examples/verim_simd_parity.rs) | None (`-p verim`) | Cross-backend SIMD bit parity and quaternion quantization |

<details>
<summary>More recordings (Joints bridge, 3D Vehicle, Active Ragdoll, 50 km f64)</summary>

| [Joints · Revolute suspension bridge](https://github.com/Latias94/baryx/blob/main/examples/joints_3d.rs) ([Play live ↗](https://frankorz.com/baryx/showcase/playground/?scene=joints)) | [Vehicle · 4-wheel suspension](https://github.com/Latias94/baryx/blob/main/examples/vehicle_3d.rs) ([Play live ↗](https://frankorz.com/baryx/showcase/playground/?scene=vehicle)) |
| :---: | :---: |
| ![An eight-plank catenary revolute suspension bridge catches a heavy sphere.](https://raw.githubusercontent.com/Latias94/baryx/main/docs/assets/gifs/joints-bridge.gif) | ![Four virtual wheels compress over speed bumps with Ackermann steering.](https://raw.githubusercontent.com/Latias94/baryx/main/docs/assets/gifs/vehicle-3d.gif) |
| **[Ragdoll · Passive vs active pose recovery](https://github.com/Latias94/baryx/blob/main/examples/ragdoll_active.rs)** ([Play live ↗](https://frankorz.com/baryx/showcase/playground/?scene=ragdoll)) | **[Large world · 50 km `f64` vs `f32`](https://github.com/Latias94/baryx/blob/main/examples/large_world_f64.rs)** |
| ![One ragdoll stays down while the second recovers using joint motors and a pelvis spring.](https://raw.githubusercontent.com/Latias94/baryx/main/docs/assets/gifs/ragdoll-active.gif) | ![Sub-centimeter motion with f64 positions compared with an unshifted f32 world.](https://raw.githubusercontent.com/Latias94/baryx/main/docs/assets/gifs/large-world-f64.gif) |

</details>

## Documentation & contributing

- **User Guide & Live Playground**: [frankorz.com/baryx](https://frankorz.com/baryx/)
- **Host Integration Guide**: [docs/host-integration.md](https://github.com/Latias94/baryx/blob/main/docs/host-integration.md)
- **Architecture & ADRs**: [ARCHITECTURE.md](https://github.com/Latias94/baryx/blob/main/ARCHITECTURE.md) · [docs/adr/README.md](https://github.com/Latias94/baryx/blob/main/docs/adr/README.md)
- **Release History**: [CHANGELOG.md](https://github.com/Latias94/baryx/blob/main/CHANGELOG.md)
- **Workspace Verification**: Run the gates in [AGENTS.md](https://github.com/Latias94/baryx/blob/main/AGENTS.md#verified-commands) before opening a PR. When reporting a replay mismatch on [GitHub Issues](https://github.com/Latias94/baryx/issues), include the fixed input sequence, enabled features, and first differing tick.

## License

Dual-licensed under [MIT](https://github.com/Latias94/baryx/blob/main/LICENSE-MIT) or [Apache-2.0](https://github.com/Latias94/baryx/blob/main/LICENSE-APACHE) at your option.
