<div align="center">

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/Latias94/baryx/main/docs/assets/logo-dark.svg">
  <source media="(prefers-color-scheme: light)" srcset="https://raw.githubusercontent.com/Latias94/baryx/main/docs/assets/logo-light.svg">
  <img alt="Baryx" src="https://raw.githubusercontent.com/Latias94/baryx/main/docs/assets/logo-dark.svg" width="76">
</picture>

# Baryx

**Same inputs, same physics—on every platform, every replay.**

Pure-Rust 2D & 3D physics with built-in characters, vehicles, ragdolls, cables, physics areas, and soft bodies—fast wide-SIMD simulation that stays bit-identical across Windows, macOS, ARM, and WebAssembly.

[![CI](https://github.com/Latias94/baryx/actions/workflows/ci.yml/badge.svg)](https://github.com/Latias94/baryx/actions/workflows/ci.yml)
[![License](https://img.shields.io/badge/license-MIT%20or%20Apache--2.0-45efb5)](#license)
[![Rust](https://img.shields.io/badge/Rust-1.88%2B%20(verim%201.85%2B)-ffb454)](https://github.com/Latias94/baryx/blob/main/Cargo.toml)
[![no_std](https://img.shields.io/badge/no__std-%2B%20alloc-38bdf8)](#cargo-features)
[![WASM](https://img.shields.io/badge/WASM-simd128-7965d6)](#cargo-features)
[![Docs](https://img.shields.io/badge/docs-guide-0e7490)](https://frankorz.com/baryx/)

[**Live WASM Playground (18 Scenes)**](https://frankorz.com/baryx/showcase/playground/) · [**Dual-Peer Replayer & Live Inspector**](https://frankorz.com/baryx/showcase/replayer/) · [**Ecosystem**](https://frankorz.com/baryx/showcase/ecosystem/) · [**Guide**](https://frankorz.com/baryx/) · [**Host Integration**](https://github.com/Latias94/baryx/blob/main/docs/host-integration.md) · [API Reference](https://docs.rs/baryx) · [Benchmarks](#benchmarks) · [Examples](#examples)

**English** · [简体中文](https://github.com/Latias94/baryx/blob/main/README.zh-CN.md)

</div>

| [3D · Stack impact](https://github.com/Latias94/baryx/blob/main/examples/hello_3d.rs) ([Play live ↗](https://frankorz.com/baryx/showcase/playground/?scene=pyramid)) | [2D · Rotating tumbler](https://github.com/Latias94/baryx/blob/main/examples/joints_and_terrain_2d.rs) ([Play live ↗](https://frankorz.com/baryx/showcase/playground/?scene=tumbler)) |
| :---: | :---: |
| ![A ball strikes a settling pyramid of boxes. Coral points mark contacts.](https://raw.githubusercontent.com/Latias94/baryx/main/docs/assets/gifs/pyramid-3d.gif) | ![A rotating drum mixes 2D boxes, circles, and capsules.](https://raw.githubusercontent.com/Latias94/baryx/main/docs/assets/gifs/tumbler-2d.gif) |
| **[Rollback · 0-bit exact replay](https://github.com/Latias94/baryx/blob/main/examples/rollback_netcode.rs)** ([Play live ↗](https://frankorz.com/baryx/showcase/playground/?scene=rollback)) | **[Character · Stairs & moving lift](https://github.com/Latias94/baryx/blob/main/examples/character_virtual.rs)** ([Play live ↗](https://frankorz.com/baryx/showcase/playground/?scene=character)) |
| ![An alternate impulse changes the hash. Restoring the snapshot and replaying the original input matches the reference.](https://raw.githubusercontent.com/Latias94/baryx/main/docs/assets/gifs/rollback-replay.gif) | ![A virtual capsule climbs four steps and rides a moving platform.](https://raw.githubusercontent.com/Latias94/baryx/main/docs/assets/gifs/character-stairs.gif) |

All recordings are generated directly from Baryx's `DebugDraw` callbacks ([tools/record-gifs](https://github.com/Latias94/baryx/tree/main/tools/record-gifs)). The rollback HUD checks all 32 bytes of the internal BLAKE3 state digest at every tick.

<details>
<summary>More recordings &amp; live scenes (Joints, Vehicle, Ragdoll, 50 km f64, SoftBody, Buoyancy, Breakable Bridge, Voxel &amp; VHACD, Anime Cloth/Hair, 2D Suspension Car)</summary>

| [Joints · Revolute suspension bridge](https://github.com/Latias94/baryx/blob/main/examples/joints_3d.rs) ([Play live ↗](https://frankorz.com/baryx/showcase/playground/?scene=joints)) | [Vehicle · 4-wheel suspension](https://github.com/Latias94/baryx/blob/main/examples/vehicle_3d.rs) ([Play live ↗](https://frankorz.com/baryx/showcase/playground/?scene=vehicle)) |
| :---: | :---: |
| ![An eight-plank catenary revolute suspension bridge catches a heavy sphere.](https://raw.githubusercontent.com/Latias94/baryx/main/docs/assets/gifs/joints-bridge.gif) | ![Four virtual wheels compress over speed bumps with Ackermann steering.](https://raw.githubusercontent.com/Latias94/baryx/main/docs/assets/gifs/vehicle-3d.gif) |
| **[Ragdoll · Passive vs active pose recovery](https://github.com/Latias94/baryx/blob/main/examples/ragdoll_active.rs)** ([Play live ↗](https://frankorz.com/baryx/showcase/playground/?scene=ragdoll)) | **[Large world · 50 km `f64` vs `f32`](https://github.com/Latias94/baryx/blob/main/examples/large_world_f64.rs)** |
| ![One ragdoll stays down while the second recovers using joint motors and a pelvis spring.](https://raw.githubusercontent.com/Latias94/baryx/main/docs/assets/gifs/ragdoll-active.gif) | ![Sub-centimeter motion with f64 positions compared with an unshifted f32 world.](https://raw.githubusercontent.com/Latias94/baryx/main/docs/assets/gifs/large-world-f64.gif) |
| **[SoftBody · Cloth &amp; volume cube](https://github.com/Latias94/baryx/blob/main/examples/softbody_cloth_and_volume.rs)** ([Play live ↗](https://frankorz.com/baryx/showcase/playground/?scene=8)) | **[Buoyancy · Floating raft &amp; crates](https://github.com/Latias94/baryx/blob/main/examples/buoyancy_and_destruction.rs)** ([Play live ↗](https://frankorz.com/baryx/showcase/playground/?scene=9)) |
| ![XPBD cloth sheet billowing under wind beside a bouncing tetrahedral soft-body cube.](https://raw.githubusercontent.com/Latias94/baryx/main/docs/assets/gifs/softbody-cloth.gif) | ![A multi-pontoon raft and crates bob and tilt on a BuoyancySurface3d water plane.](https://raw.githubusercontent.com/Latias94/baryx/main/docs/assets/gifs/buoyancy-raft.gif) |
| **[Breakable · Bridge snapping under impact](https://github.com/Latias94/baryx/blob/main/examples/breakable_and_mechanical_joints.rs)** ([Play live ↗](https://frankorz.com/baryx/showcase/playground/?scene=10)) | **[Voxel &amp; VHACD · Concave arch over voxels](https://github.com/Latias94/baryx/blob/main/examples/voxel_and_vhacd.rs)** ([Play live ↗](https://frankorz.com/baryx/showcase/playground/?scene=11)) |
| ![A heavy load drops onto a breakable bridge, fracturing the center revolute joints cleanly.](https://raw.githubusercontent.com/Latias94/baryx/main/docs/assets/gifs/breakable-bridge.gif) | ![A VHACD-decomposed concave arch stands on VoxelGrid3d terrain as dynamic shapes pass through the opening.](https://raw.githubusercontent.com/Latias94/baryx/main/docs/assets/gifs/voxel-vhacd.gif) |
| **[Anime Skirt &amp; Twin-Tails (VRM)](https://github.com/Latias94/baryx/blob/main/examples/anime_hair_and_skirt.rs)** ([Play live ↗](https://frankorz.com/baryx/showcase/playground/?scene=anime-cloth)) | **[2D Suspension Car &amp; Wind](https://github.com/Latias94/baryx/blob/main/examples/wheel_car_and_wind_2d.rs)** ([Play live ↗](https://frankorz.com/baryx/showcase/playground/?scene=wheel-car-2d)) |
| Real-time WASM Cosserat hair strands + 2-layer pleated skirt + tapered-capsule proxies + vortex wind + 0-bit rollback. | `WheelJoint2d` sprung suspension over ghost-free `ChainDesc2d` hills with interactive radial `explode` blasts. |

</details>

## Why Baryx?

- **Replay across platforms with SIMD enabled.** Identical fixed inputs and configuration produce bit-identical results across `Scalar4`, `Sse2`, `Avx2` (8-wide), `Neon` and `Wasm128` with 1–16 workers.
- **Use one adapter for four worlds.** `World2dCore<P>` and `World3dCore<P>` share stepping, query, recording and rollback conventions. Default worlds use `f32` and `f64-world` adds double-precision positions. Each engine builds independently with `no_std` + `alloc`, without a C++ toolchain or required ECS.
- **Rewind worlds and characters together.** Preallocated copy-on-write snapshots and typed `CharacterSnapshot2d` / `CharacterSnapshot3d` support allocation-free steady-state rollback. Check next-step pair budgets with `validate_rollback_capacity` after import. `try_sync_transaction_with_scratch` reuses buffers and `TransactionError` distinguishes a clean rollback from a failed restore.
- **Choose when to replay.** `reconcile_body_state_with_sleep` preserves contact warm-starts for small corrections. With `OverThresholdAction::RejectWithoutMutation`, large corrections return `ReconcileOutcome::ExceededThreshold` and leave predictions intact. Send compact `BARYXDLT` updates and trace desyncs on demand with `set_determinism_log_enabled`.
- **Edit streamed voxel terrain.** `VoxelBoundaryHalo3d` provides neighboring occupancy for seam culling and edge welding. Empty or fully sealed `VoxelGrid3d` chunks retain their `ShapeId`. A `16^3` chunk with no nonzero materials takes about 550 B in `BARYXWLD`.
- **Tune moving boundaries and contact hooks.** Both engines pair 8-wide SIMD contact and joint solvers with passive joint friction (`RevoluteJoint3d`, `SwingTwistJoint3d`) and `SolverConfig::enable_kinematic_containment` for crushers or open platforms. Contact hooks opt in per shape (`ShapeDesc::with_contact_hooks`) and gate post-solve callbacks per manifold for zero unused hook overhead.
- **Combine gameplay extensions.** Characters add enclosed multi-plane crush detection, vehicles add `MultiRayPatch` and `RoundedCylinder3d` wheel probes, and ragdolls add native world-owned articulation closed loops (`create_articulation_loop`) alongside XPBD soft bodies. Query during a step with a lock-free `ReadOnlyQuerySnapshot3d` and inspect divergent runs with `BARYXREC` or the browser Live Inspector.
- **Use deterministic math independently.** [verim](https://github.com/Latias94/baryx/blob/main/crates/verim/README.md) supports Rust 1.85+ and `no_std` without an allocator or mandatory dependencies. It provides `f32` / `f64` SIMD, quaternion quantization and optional `serde`.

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
baryx = "0.8"
```

### 2D · Step a falling circle

```rust
use baryx::d2::prelude::*;

fn main() -> Result<(), PhysicsError> {
    let mut world = World2d::new();
    let ball = world.create_body(BodyDesc2d::dynamic_at(Vec2::Y))?;
    let shape = Shape2d::Circle(Circle2d::try_new(0.25)?);
    world.attach_shape(ball, ShapeDesc2d::new(shape))?;
    world.step(1.0 / 60.0)?;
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

All results below were measured on an idle Intel Core i7-11700 (8C/16T, AVX2, Windows 11 x64, Rust 1.100.0, MSVC Release; Jolt 5.7.0 with `CROSS_PLATFORM_DETERMINISTIC=ON`) using the [comparison harness](https://github.com/Latias94/baryx/tree/main/bench/compare). Every scenario runs with default solver settings, shared C17 fixtures, and an independent `f64` stability oracle (`FAIL` excludes runs that missed a stability gate; lower times are faster). All runs keep `SolverConfig::enable_kinematic_containment = true` (default) for bounded post-CCD containment in crushers and tumblers, while open platforms can disable it for higher throughput.

### Stability summary (7 engines)

| Suite | Baryx 0.8 | Box3D / Box2D | Rapier | PhysX (3D) | Jolt (3D) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Spatial queries (core, 7) | **7 / 7** *(7/7 #1)* | 7 / 7 | 7 / 7 | 4 / 4 | 4 / 4 |
| Spatial queries (all, 9) | **9 / 9** *(8/9 #1)* | 9 / 9 | 9 / 9 | 5 / 6 | 6 / 6 |
| 3D core simulation (22) | **22 / 22** | 11 / 22 | 8 / 22 | 8 / 22 | 6 / 22 |
| 2D core simulation (12) | **12 / 12** | 5 / 12 | 2 / 12 | — | — |
| **Combined core simulation (34)** | **34 / 34 (100%)** | 16 / 34 | 10 / 34 | 8 / 22 | 6 / 22 |
| Full 40-scenario simulation (57 runs) | **55 / 57** | 31 / 57 | 29 / 57 | 18 / 42 | 16 / 42 |

Across all 40 scenarios (57 simulation runs across 1T and 8T), Baryx passes **55 / 57**—its only misses are 1T and 8T `3D-ConvexHullPile-2k`, where all five 3D engines exceed the `2 m/s` rolling speed gate.

### Spatial queries (1T, ns/query)

| Workload | Baryx 0.8 | PhysX | Rapier | Jolt | Box3D / Box2D |
| --- | ---: | ---: | ---: | ---: | ---: |
| `3D-Raycast-50k` *(core)* | **231.3** | 423.7 | 301.1 | 410.9 | 722.1 |
| `3D-RayMesh-128k` *(core)* | **224.1** | 290.9 | 344.2 | 419.6 | 552.9 |
| `3D-CapsuleSweep-50k` *(core)* | **577.8** | 696.3 | 1426.5 | 794.5 | 1016.0 |
| `3D-BoxOverlap-50k` *(core)* | **170.0** | 412.2 | 428.6 | 1236.5 | 905.3 |
| `2D-Raycast-10k` *(core)* | **207.0** | — | 404.8 | — | 532.1 |
| `2D-CapsuleSweep-10k` *(core)* | **221.9** | — | 741.8 | — | 659.0 |
| `2D-BoxOverlap-10k` *(core)* | **146.3** | — | 229.0 | — | 351.1 |
| `3D-RayDiagonal-50k` | **292.7** | FAIL | 360.5 | 328.1 | 917.9 |
| `3D-RayMeshDiag-128k` | 455.7 | **333.6** | 642.4 | 426.4 | 488.2 |

Baryx leads **7 / 7** core queries and **8 / 9** total—surpassing PhysX on `3D-RayMesh-128k` (`224.1` vs `290.9 ns`, `-56.7%` vs v0.7) and `3D-CapsuleSweep-50k` (`577.8` vs `696.3 ns`, `-27.8%` vs v0.7), with `3D-BoxOverlap-50k` down to `170.0 ns` (`-32.2%` vs v0.7).

### Selected simulations (p50 ms/step)

Pairs show `1T / 8T` (sleeping, small-scene, and CCD rows show `1T` only). Bold marks the fastest passing time shown.

#### 3D simulation

| Workload | Baryx 0.8 | PhysX | Rapier | Jolt | Box3D |
| --- | ---: | ---: | ---: | ---: | ---: |
| `3D-ManyIslands-4k` | 5.34 / **1.11** | 4.26 / 1.33 | 4.90 / 1.78 | **4.25** / 1.15 | 4.71 / 1.37 |
| `3D-OneIsland-4k` | **4.92 / 1.35** | FAIL | 18.25 / 2.83 | FAIL | 15.98 / 3.04 |
| `3D-JointGrid-10k` | **11.12 / 3.82** | FAIL | FAIL | FAIL | 15.93 / 4.08 |
| `3D-Pyramid-5k` | 14.32 / 4.15 | 9.90 / 2.44 | 14.05 / 3.96 | 14.85 / 3.56 | **5.18 / 1.95** |
| `3D-Stacks-5k` | **7.48 / 2.42** | FAIL | FAIL | FAIL | FAIL |
| `3D-Sleeping-50k` | 0.335 | 0.508 | FAIL | 0.524 | **0.104** |
| `3D-MeshDrop-4k` | 10.38 / 2.83 | 4.83 / 1.90 | 5.92 / 2.22 | FAIL | **2.45 / 0.82** |
| `3D-MixedMesh-2k` | **18.47 / 5.85** | FAIL | FAIL | FAIL | FAIL |
| `3D-IrregularTerrain-2k` | 18.48 / 4.76 | FAIL | 11.05 / 3.68 | **5.66 / 1.47** | FAIL |
| `3D-RainChurn-2k` | **3.19 / 1.15** | FAIL | FAIL | FAIL | FAIL |
| `3D-HeavyOnLight-100` | **0.622 / 0.324** | FAIL | FAIL | FAIL | FAIL |
| `3D-RagdollPile-100` | **7.99 / 3.74** | FAIL | FAIL | FAIL | FAIL |
| `3D-CCD-Wall` | 15.02 | 26.48 | FAIL | **11.41** | FAIL |

`3D-MixedMesh-2k` achieves `6.80 mm` tail penetration (down from `12.19 mm` in v0.7) as the only passing engine, `3D-CCD-Wall` drops `-52.0%` vs v0.7 (`15.02` vs `31.31 ms`), and `3D-ManyIslands-4k` 8T (`1.11 ms`) leads all five 3D engines.

#### 2D simulation

| Workload | Baryx 0.8 | Rapier | Box2D |
| --- | ---: | ---: | ---: |
| `2D-JointGrid-10k` | **2.74 / 0.96** | FAIL | 5.54 / 1.55 |
| `2D-Pyramid-500` | 0.294 / 0.267 | 0.341 / 0.318 | **0.173 / 0.077** |
| `2D-Sleeping-10k` | 0.069 | FAIL | **0.050** |
| `2D-SmallScene-100` | 0.041 | 0.055 | **0.015** |
| `2D-HeavyOnLight-100` | **0.167 / 0.192** | FAIL | FAIL |
| `2D-RainChurn-1k` | **1.69 / 1.53** | FAIL | FAIL |
| `2D-Tumbler-1k` | **4.13 / 3.79** | FAIL | FAIL |
| `2D-CCD-Wall` | **13.78** | FAIL | FAIL |

`2D-CCD-Wall` drops `-58.4%` vs v0.7 (`13.78` vs `33.14 ms`) as the only passing 2D engine, and `2D-JointGrid-10k` (`2.74 / 0.96 ms`) runs `2.02×` faster than Box2D at 1T and `1.62×` faster at 8T.

### Extensions, soak & standalone `verim`

- **Full-scale extensions (`E1–E15, V1`, 16 / 16 PASS)**: All 13 runtime workloads (`E1–E8`, `E11–E15`) run with **0 steady-state heap allocations** and 0-bit replay parity (`E1` 256 characters `3.68 ms`, `E2` 24 vehicles `5.46 ms`, `E3` 24 ragdolls `5.61 ms`, `E4` cloth `1.13 ms`, `E5` 1,296-tet FEM `3.42 ms`, `E7` 64-body buoyancy `1.34 ms`, `E11` anime hair/skirt `1.82 ms`, `E13` articulated IK `2.68 ms`, `E14` 36-slot rollback `1.41 ms`); `E10` `BARYXWLD` v1 streams at `330.0 / 255.1 MiB/s` (encode/decode, `0` diff) and `V1` `baryx-vhacd` passes with `0` false hole hits.
- **Long-horizon soak (`b1` / `b5` / `b6`, 3 / 3 PASS)**: 3,600-tick `b1` 8T stacks (`p50 = 4.55 ms`, `p99 = 5.85 ms`, `0.16 mm` tail drift), `b5` 50k sleep/wake (`p50 = 0.39 ms`, `0` full BVH rebuilds), and 3,600-tick `b6` 10k joint grid 8T (`p50 = 5.76 ms`, `p99 = 7.52 ms`, `3.56 mm` RMS) all pass.
- **Standalone `verim` math (`verim-bench`, `Scalar4 == Auto` parity)**: 16,384-item batch medians on AVX2 hit `sin_cos 1.235 ns`, `atan2 1.449 ns`, `exp 1.143 ns`, `ln 1.237 ns`, `powf 2.487 ns`, `f64 distance 0.762 ns`, and `f64 slab_aabb 0.807 ns` with zero FMA and zero `libm`; see [`crates/verim/README.md`](https://github.com/Latias94/baryx/blob/main/crates/verim/README.md#performance) for full linear-algebra and quantization tables.

[Full benchmark methodology](https://frankorz.com/baryx/benchmarks/overview/) · [`verim` math benchmarks](https://github.com/Latias94/baryx/blob/main/crates/verim/README.md#performance) · [Fixtures & gates](https://github.com/Latias94/baryx/blob/main/bench/README.md) · [Cross-engine harness](https://github.com/Latias94/baryx/blob/main/bench/compare/README.md)

## Workspace architecture

The 13 publishable crates form a strict DAG from zero-dependency math at depth 0 to the unified facade at depth 5. `baryx-2d` never pulls 3D code, and `baryx-3d` never pulls 2D code.

| Depth | Crate | Role | MSRV | `unsafe` |
| ---: | --- | --- | ---: | --- |
| 5 | [baryx](https://github.com/Latias94/baryx/blob/main/src/lib.rs) | Unified facade across dimensions and extensions | 1.88 | Forbidden |
| 4 | [baryx-character](https://github.com/Latias94/baryx/tree/main/crates/baryx-character) | 2D/3D `CharacterVirtual` (stairs, slopes, moving supports) | 1.88 | Forbidden |
| 4 | [baryx-vehicle](https://github.com/Latias94/baryx/tree/main/crates/baryx-vehicle) | 3D wheeled, motorcycle, and tracked vehicle controllers | 1.88 | Forbidden |
| 4 | [baryx-ragdoll](https://github.com/Latias94/baryx/tree/main/crates/baryx-ragdoll) | Pooled ragdolls, active pose drives, and articulations | 1.88 | Forbidden |
| 4 | [baryx-softbody](https://github.com/Latias94/baryx/tree/main/crates/baryx-softbody) | Deterministic XPBD cloth & volumetric soft bodies | 1.88 | Forbidden |
| 3 | [baryx-2d](https://github.com/Latias94/baryx/tree/main/crates/baryx-2d) | 2D rigid-body world, 8-wide SIMD contacts & joints, CCD, binary codec | 1.88 | Forbidden |
| 3 | [baryx-3d](https://github.com/Latias94/baryx/tree/main/crates/baryx-3d) | 3D rigid-body world, 8-wide joints, buoyancy, streaming, binary codec | 1.88 | Forbidden |
| 3 | [baryx-vhacd](https://github.com/Latias94/baryx/tree/main/crates/baryx-vhacd) | Deterministic pure-Rust offline convex decomposition | 1.88 | Forbidden |
| 2 | [baryx-geom2d](https://github.com/Latias94/baryx/tree/main/crates/baryx-geom2d) | Stateless 2D shapes, manifolds, rays, and sweeps | 1.88 | Forbidden |
| 2 | [baryx-geom3d](https://github.com/Latias94/baryx/tree/main/crates/baryx-geom3d) | Stateless 3D shapes, QBVH4 TriMesh, planes, voxels, casts | 1.88 | Forbidden |
| 2 | [baryx-core](https://github.com/Latias94/baryx/tree/main/crates/baryx-core) | Scheduler, islands, 32-color graph, rollback, `BARYXWLD` framing | 1.88 | `disjoint` only (Miri) |
| 1 | [baryx-foundation](https://github.com/Latias94/baryx/tree/main/crates/baryx-foundation) | BVH4, min-heap `IdPool`, CoW pages, BLAKE3 digests | 1.88 | Forbidden |
| 0 | [verim](https://github.com/Latias94/baryx/tree/main/crates/verim) | Standalone `no_std`, zero-alloc deterministic `f32`/`f64` math & SIMD | **1.85** | `simd` / `fp_guard` (Miri) |

## Cargo features

For a lean 3D-only `no_std` + `alloc` build:

```toml
[dependencies]
baryx = { version = "0.8", default-features = false, features = ["3d"] }
```

| Feature | Effect |
| --- | --- |
| `std` *(default)* | Runtime AVX2 detection and `ScopedThreadScheduler` |
| `2d`, `3d` *(default)* | Independent engines at `baryx::d2` and `baryx::d3` |
| `f64-world` | Adds `World2dF64` / `World3dF64` alongside existing `f32` worlds |
| `character` | Exposes `baryx::character` for each enabled dimension |
| `vehicle`, `ragdoll`, `softbody` | Exposes 3D vehicle / ragdoll / XPBD soft-body extensions (each enables `3d`) |
| `vhacd` | Exposes deterministic offline convex decomposition (`baryx::vhacd`) |
| `articulation` | Adds Featherstone `ArticulationTree` and `ArticulatedRagdoll3d` |
| `glam` | `From`/`Into` conversions at the math boundary (uses `glam/nostd-libm`) |
| `bytemuck` | `Pod` and `Zeroable` derives for supported plain-data types |
| `serde` | `#![no_std]` zero-allocation `Serialize`/`Deserialize` across workspace math and geometry crates |

Call `world.set_determinism_log_enabled(true)` to record six stage checkpoints for the latest step. Pass `false` to turn logging off in O(1). Simulation stays deterministic throughout.

For WebAssembly, compile for `wasm32-unknown-unknown` and pass `-C target-feature=+simd128` when SIMD128 is available (otherwise `Scalar4` produces bit-identical results).

## Examples

Run any example with `cargo run --locked --all-features --example <name>` (or pass only the minimum features listed below). Browse all cards, live recordings, and all 18 browser demos in the [Example Gallery](https://frankorz.com/baryx/showcase/examples/) and [Live WASM Playground](https://frankorz.com/baryx/showcase/playground/).

| Example | Min features | What it demonstrates |
| --- | --- | --- |
| [hello_2d](https://github.com/Latias94/baryx/blob/main/examples/hello_2d.rs) | `2d` | Sleeping 2D pyramid, contact events, and debug draw counts |
| [joints_and_terrain_2d](https://github.com/Latias94/baryx/blob/main/examples/joints_and_terrain_2d.rs) | `2d,character` | Box2D-style `ChainSegment2d` hillside, 2D revolute bridge, motor, `CharacterVirtual2d`, and `shift_origin` |
| [wheel_car_and_wind_2d](https://github.com/Latias94/baryx/blob/main/examples/wheel_car_and_wind_2d.rs) | `2d` | `WheelJoint2d` suspension car over `ChainDesc2d` hills, `decompose_polygon_2d`, `JointSpring2d`, `apply_wind`, `ContactEventKind::Hit`, and radial `explode` |
| [hello_3d](https://github.com/Latias94/baryx/blob/main/examples/hello_3d.rs) | `3d` | 3D pyramid and incremental `moved_bodies()` records |
| [joints_3d](https://github.com/Latias94/baryx/blob/main/examples/joints_3d.rs) | `3d` | Pre-sagged revolute bridge, motorized rotor, and limited prismatic piston |
| [breakable_and_mechanical_joints](https://github.com/Latias94/baryx/blob/main/examples/breakable_and_mechanical_joints.rs) | `3d` | Native `Gear`, `RackAndPinion`, `Pulley`, `SwingTwist`, and breakable bridge (`JointBrokenEvent`) |
| [buoyancy_and_destruction](https://github.com/Latias94/baryx/blob/main/examples/buoyancy_and_destruction.rs) | `3d` | `MutableCompoundShape3d` pontoon raft on `BuoyancySurface3d` detaching a damaged part mid-run |
| [voxel_and_vhacd](https://github.com/Latias94/baryx/blob/main/examples/voxel_and_vhacd.rs) | `3d,vhacd` | Offline `baryx-vhacd` (`FastSimdSat`) concave arch over `VoxelGrid3d` terrain with dynamic shapes |
| [softbody_cloth_and_volume](https://github.com/Latias94/baryx/blob/main/examples/softbody_cloth_and_volume.rs) | `3d,softbody` | XPBD cloth (geodesic LRA + wind) and tetrahedral volume cube coupled with rigid floor and crate |
| [anime_hair_and_skirt](https://github.com/Latias94/baryx/blob/main/examples/anime_hair_and_skirt.rs) | `3d,softbody` | Local-space 2-layer pleated skirt, Cosserat hair rods with gravity preload & cone limits, tapered-capsule proxies, vortex wind, LOD, and 0-bit rollback |
| [custom_constraints](https://github.com/Latias94/baryx/blob/main/examples/custom_constraints.rs) | `3d` | Custom `UserConstraint3d` gear ratio, Atwood counterweight pulley, rack-and-pinion, and exact rollback |
| [scene_queries](https://github.com/Latias94/baryx/blob/main/examples/scene_queries.rs) | `3d` | Rays, `started_inside` fallback projection, convex sweeps, and sensor overlaps |
| [character_virtual](https://github.com/Latias94/baryx/blob/main/examples/character_virtual.rs) | `3d,character` | Stair climbing, slope limits, moving support, and mesh seams |
| [vehicle_3d](https://github.com/Latias94/baryx/blob/main/examples/vehicle_3d.rs) | `3d,vehicle` | Ride height, wheel loads, Ackermann steering, and braking on bumps |
| [motorcycle_and_tracked](https://github.com/Latias94/baryx/blob/main/examples/motorcycle_and_tracked.rs) | `3d,vehicle` | Leaning `MotorcycleController3d` turn and ramp-climbing, pivot-turning `TrackedVehicleController3d` |
| [ragdoll_active](https://github.com/Latias94/baryx/blob/main/examples/ragdoll_active.rs) | `3d,ragdoll,articulation` | Passive fall, active pose recovery, and reduced-coordinate links |
| [physics_control_ragdoll_ik](https://github.com/Latias94/baryx/blob/main/examples/physics_control_ragdoll_ik.rs) | `3d,ragdoll,articulation` | Dual-space `PhysicsControl` on `ArticulatedRagdoll3d` (RNEA gravity comp + multibody IK), `ClosedLoopJoint3d`, partial ragdoll, and `detach_limb` |
| [rollback_netcode](https://github.com/Latias94/baryx/blob/main/examples/rollback_netcode.rs) | `3d` | Divergent prediction, exact CoW replay, and 4-byte orientation packing |
| [binary_persistence_and_reconcile](https://github.com/Latias94/baryx/blob/main/examples/binary_persistence_and_reconcile.rs) | `3d` | `BARYXWLD` v1 late-join sync, `reconcile_body_state`, `BodyChangeFlags`, and `RollbackRing` exact replay |
| [delta_netcode_and_live_inspector](https://github.com/Latias94/baryx/blob/main/examples/delta_netcode_and_live_inspector.rs) | `std,3d` | `BARYXREC` v1 + `BXLZ` + `RecordingStepProfile`, `BARYXSTR` v1 streaming, `BARYXDLT` quantized deltas (92-byte idle), and `LiveInspectorServer` |
| [offline_recording_diff](https://github.com/Latias94/baryx/blob/main/examples/offline_recording_diff.rs) | `3d` | Dual-peer `BARYXREC` v1 recording and offline 1-ULP desync isolation via `diff_recordings_3d` |
| [large_world_f64](https://github.com/Latias94/baryx/blob/main/examples/large_world_f64.rs) | `3d,f64-world` | Background terrain chunk prep and sub-centimeter motion at 50 km |
| [ecs_custom_scheduler](https://github.com/Latias94/baryx/blob/main/examples/ecs_custom_scheduler.rs) | `3d` | Custom `TaskScheduler`, ordered `CommandBuffer`, and sparse ECS writeback |
| [debug_and_diagnostics](https://github.com/Latias94/baryx/blob/main/examples/debug_and_diagnostics.rs) | `2d,3d,character` | `DebugColorMode`, AABB-culled & extension debug draw, `WorldStats`, `StepProfile2d`, and 1-ULP `diff_world_state_3d` |
| [verim_simd_parity](https://github.com/Latias94/baryx/blob/main/crates/verim/examples/verim_simd_parity.rs) | None (`-p verim`) | Cross-backend SIMD bit parity and quaternion quantization |

## Documentation & contributing

- **User Guide & Live Playground**: [frankorz.com/baryx](https://frankorz.com/baryx/) · [Ecosystem](https://frankorz.com/baryx/showcase/ecosystem/)
- **Host Integration Guide**: [docs/host-integration.md](https://github.com/Latias94/baryx/blob/main/docs/host-integration.md)
- **Architecture & ADRs**: [ARCHITECTURE.md](https://github.com/Latias94/baryx/blob/main/ARCHITECTURE.md) · [docs/adr/README.md](https://github.com/Latias94/baryx/blob/main/docs/adr/README.md)
- **Release History**: [CHANGELOG.md](https://github.com/Latias94/baryx/blob/main/CHANGELOG.md)
- **Workspace Verification**: Run the gates in [AGENTS.md](https://github.com/Latias94/baryx/blob/main/AGENTS.md#verified-commands) before opening a PR. When reporting a replay mismatch on [GitHub Issues](https://github.com/Latias94/baryx/issues), include the fixed input sequence, enabled features, and first differing tick.

## License

Dual-licensed under [MIT](https://github.com/Latias94/baryx/blob/main/LICENSE-MIT) or [Apache-2.0](https://github.com/Latias94/baryx/blob/main/LICENSE-APACHE) at your option.
