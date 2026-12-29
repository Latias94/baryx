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

- **SIMD stays on during rollback.** Bit-identical simulation across `Scalar4`, `Sse2`, `Avx2` (8-wide), `Neon`, and `Wasm128`, and across 1–16 worker threads for identical fixed inputs and configuration—verified by **3,090+** passing workspace tests, **118/118** Miri-clean checks (`verim` + `baryx-core`), **26/26** bit-identical `parity_v1` BLAKE3 digests across Windows x86-64 AVX2 and Apple Silicon AArch64 NEON, real 3-platform `verim` hardware parity (`x86_64`, Apple Silicon `aarch64`, and `wasm32-wasip1 +simd128` via `wasmtime`), 53 real-world studio regressions, a **256 KiB** unoptimized Debug thread stack-budget gate, and **18/18** WebAssembly scenes.
- **Pay only for the crates you ship.** `baryx-2d` and `baryx-3d` are dimension-isolated (`#![no_std]` + `alloc`), `#![forbid(unsafe_code)]` covers 11 of the 13 workspace libraries (CI-enforced via `ci/check_boundaries.py`; library `unsafe` is strictly confined to `verim`'s SIMD/`fp_guard` and `baryx-core`'s `disjoint` graph-colored scatter & resident pool, audited under Miri with 0 UB), zero internal spin-locks or hidden mirrors (`ADR-0021`), compact heap-backed inline footprints (`World3d` = 920 B, `World3dSnapshot` = 56 B), and no C++ toolchain or mandatory ECS coupling.
- **Zero-allocation rollback, lock-free Read-During-Step, netcode reconcile & binary persistence.** Two-tier CoW snapshots (`capture_snapshot`, `restore_snapshot`, `recycle_snapshot`, `RollbackRing`, dynamic CoW directory pool sizing via `reserve_rollback_capacity`) share unchanged pages with 0 steady-state allocations across Windows, Linux, and macOS; `ReadOnlyQuerySnapshot3d` enables lock-free concurrent queries while stepping; host-owned controllers (`CharacterVirtual`, `RagdollPool3d`, `ArticulatedRagdoll3d`, `SoftBodyController3d`) integrate via zero-lock `RollbackParticipant<P>`; non-destructive `reconcile_body_state` + `BodyChangeFlags` preserve contact warm-starts; `BARYXDLT` quantized deltas serve constrained-bandwidth sync; and flat canonical `BARYXWLD` v1 `encode_binary_state` / `decode_binary_state` (enforcing safe-default `BinaryLimits` automatically; ~260+ MiB/s encode, ~220+ MiB/s decode on `E10` full) plus `BARYXREC`/`BARYXSTR` offline diff replay and two-way binary `BARYXLI1` Live WebSocket Inspector close late-join and 1-ULP desync diagnosis.
- **First-class 2D & 3D geometry, terrain & wide-SIMD solvers.** Both `baryx-2d` and `baryx-3d` run 8-wide SIMD contact and rigid joint solvers, unified RAII pull-model stepping (`WorldStep2d` / `WorldStep3d` with `begin_step`/`continue_step`/`continue_step_batched`/`finish_step` and automatic drop rollback), world-free pure-geometry suites (`StaticScene2d`/`3d`, `PolylineBvh2d`, `TriangleBvh3d`, `try_project_point`, `shape_distance`, `split_mesh_by_plane_3d`), `ContactEventKind::Hit` speed thresholds, radial `explode`, `CoefficientCombineRule` + custom material combiners, `enable_restitution_propagation`, `enable_dynamic_ccd`, breakable joints (`JointBrokenEvent`), buoyancy, and mutable compounds. `baryx-2d` adds `Wheel`, `Filter`, `Mover`, `Pogo` joints, unified `JointSpring2d`, `UserConstraint2d`, `ChainDesc2d`, `decompose_polygon_2d`, and `apply_wind`; `baryx-3d` adds `PathConstraint3d`, `TaperedCylinder3d`, `OffsetCenterOfMassShape3d`, `EmptyShape3d`, hot-refit `HeightField3d`/`VoxelGrid3d`, QBVH4 `TriMesh3d`, `HalfSpace3d`, `TaperedCapsule3d`, Featherstone RNEA/IK articulations, and `baryx-vhacd` (`Voxel` + CoACD-style `MeshCut` + `BARYXVHC` cache).
- **Open-world coordinates without sacrificing SIMD.** Rebase `f32` or `f64` worlds with uniform relative `shift_origin(delta)` or enable `f64-world` (`World2dF64` / `World3dF64`) for double-precision positions, `f64` queries across rigid bodies and articulations (`cast_ray_f64_all_targets`), background terrain/voxel chunk streaming, and built-in relative-origin readback.
- **Gameplay, anime secondary motion & mature-engine observability out of the box.** Composable `baryx-character` (Jolt-parity contact hooks, knockback, ledge probe, stance switching, swimming), `baryx-vehicle` (wheeled/motorcycle/tracked, Pacejka/custom tire callbacks, 3-stage hooks, ABS/TCS/ESC, aero, self-righting, trailers), `baryx-ragdoll` (RNEA/IK articulations, dual-space physics control, closed loops, partial ragdoll & limb detachment), and `baryx-softbody` (local-space reference frames, Cosserat rod twin-tails/hair, `LocalCollider3d` proxies, anisotropic multilayer cloth, `ClothProxySkinning3d`, `WindZone3d`, `TearMode::VertexSplit`, plasticity, Neo-Hookean FEM, and LOD)—paired with `DebugColorMode`, `DebugShapeMode`, `StepProfile2d`/`StepProfile3d`, `BARYXREC` 1-ULP diffing, and the browser Live WebSocket Inspector.
- **Standalone deterministic math (`verim`).** [verim](https://github.com/Latias94/baryx/blob/main/crates/verim/README.md) ships on an independent release cadence (`verim-vX.Y.Z`) with `#![no_std]`, zero allocator, zero mandatory dependencies, MSRV 1.85, optional zero-alloc `serde`, 5-backend `f32`/`f64` SIMD, virtual 8-lane slice reducers & safe-domain slice maps, domain-agnostic `_eps` overloads, wide-SIMD transcendentals, 4-byte quaternion quantization, dyadic `i64` large-world lattice quantization, and 3-platform verified hardware parity (`0x3c70ddd09aecfda7` / `0xaa2e6373e1605cbe`).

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
baryx = "0.5"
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

Sequential idle-CPU release measurements from the [cross-engine benchmark suite](https://github.com/Latias94/baryx/tree/main/bench/compare) (Windows x64, 8C/16T AVX2, Rust 1.100.0). All seven engine columns share one C17 fixture generator and an independent `f64` stability oracle. **Lower is faster**; **`FAIL`** means the engine violated the shared penetration, drift, joint, tunnel, or sleep gate (not a crash) and is excluded from winners.

### Physics pass-rate summary (Tier-1 stability-gated workloads)

| Dimension | Workloads | Baryx | Box3D / Box2D | PhysX 5.1.3 TGS | Jolt 5.7.0 | Rapier 0.36.1 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| **2D** | 10 | **8 / 10 (1st)** | 6 / 10 (Box2D 3.3.0) | — | — | 4 / 10 |
| **3D** | 16 | **12 / 16 (1st)** | 10 / 16 (Box3D 0.2.0) | 9 / 16 | 8 / 16 | 8 / 16 |

### Selected physics workloads (3-run idle medians)

| Workload | Threads | Baryx | Passing field medians (for context) |
| --- | ---: | ---: | --- |
| `2D-JointGrid-10k` (19.8k joints) | 1T / 8T | **2.46 / 1.09 ms** | **#1 at both 1T & 8T** (Box2D 6.04 / 1.44 ms; Rapier2D FAIL) |
| `2D-HeavyOnLight-100` (100:1) | 1T | **0.140 ms** | **Only passing 2D engine** (Box2D & Rapier2D FAIL) |
| `2D-CCD-Wall` (10k bullets) | 1T | **23.08 ms** | **Only passing 2D engine** (Box2D & Rapier2D FAIL) |
| `2D-Raycast-10k` / `BoxOverlap-10k` | 1T | **237** / 214 ns | **#1 on raycast** (Rapier2D 257 / **179**, Box2D 332 / 442 ns) |
| `3D-OneIsland-4k` (4k coupled island) | 8T | **2.47 ms** | **#1 in field** (Rapier3D 2.81, Box3D 3.04; PhysX & Jolt FAIL) |
| `3D-JointGrid-10k` (19.8k joints) | 8T | 6.63 ms | Passes 9.76 mm RMS (Box3D **4.01**; Rapier3D, PhysX & Jolt FAIL) |
| `3D-HeavyOnLight-100` (100:1) | 1T / 8T | **0.534 / 0.363 ms** | **Only passing 3D engine** (all 4 competitors FAIL) |
| `3D-Sleeping-50k` (50k sleep) | 1T | 0.256 ms | ~2× faster than PhysX (0.514) & Jolt (0.544); Box3D **0.104**; Rapier3D FAIL |
| `3D-Pyramid-5k` (5k boxes) | 8T | 4.19 ms | Tightest stack precision (**1.04 mm** pen); Box3D **1.96**, PhysX 2.62, Jolt/Rapier 3.93 |
| `3D-ManyIslands-4k` (4k bodies) | 8T | 2.06 ms | Jolt **1.13**, PhysX 1.23, Rapier3D 1.31, Box3D 1.39 |
| `3D-MeshDrop-4k` (32k-tri mesh) | 8T | 5.91 ms | 2.14× speedup, 0 escapes (Jolt FAIL); Box3D **0.81**, PhysX 1.49, Rapier3D 2.01 |
| `3D-RayMesh-128k` / `Raycast-50k` | 1T | 380 / 389 ns | 1.69× faster QBVH4 mesh raycast (beats Box3D 451 / 699 ns; PhysX **296** / 382) |

### Phase H throughput gains & real extensions (`E1–E15`, `V1`)

Phase H optimization pass (measured on idle-CPU Windows x86-64 Intel i7-11700 AVX2 Release vs pre-Phase H baseline under `--quick --profile` and `--suite extensions --scale quick`, preserving 0-bit cross-ISA and 1–16 worker parity):

- **Core 3D gates**: `b1` (30×30 Box Pyramids, 9,265 contacts) 1T `21.44 → 11.64 ms` (**1.84×**, `narrow 8.60 → 1.98 ms`) and 8T `5.19 → 3.46 ms` (**1.50×**, `merge 0.93 → 0.12 ms`, `spread_z_m = 0.0000000`); `b2` (100×50 Box Stacks) 1T `6.81 → 5.45 ms` (**1.25×**) and 8T `3.05 → 1.94 ms` (**1.58×**); `b6` (Joint Grid, 10 substeps) 1T `39.25 → 30.49 ms` (**1.29×**) and 8T `12.40 → 7.89 ms` (**1.57×**, `graph 1.34 → 0.31 ms`, `store 0.61 → 0.14 ms`, `finalize 2.44 → 0.75 ms`).
- **Extension & quality gates (`16/16 PASS`, `E1–E8` & `E11–E15` at 0 steady-state allocs)**: `E4` Cloth `0.622 → 0.083 ms` (**7.51×**), `E6` Cloth-Rigid `1.491 → 0.200 ms` (**7.45×**), `E11` Anime Skirt+Twintails `2.329 → 0.574 ms` (**4.06×**), `E2` 6 Vehicles `2.840 → 0.863 ms` (**3.29×**), `E5` Neo-Hookean FEM `0.295 → 0.124 ms` (**2.39×**), `E3` 6 Ragdolls `1.752 → 1.277 ms` (**1.37×**), `E10` Binary Codec `0.347 → 0.253 ms` (encode `220 → 259 MiB/s`, decode `154 → 219 MiB/s`), and `E14` Deep Rollback `0.825 → 0.699 ms`. On the Release Full (`E1–E10`) baseline, all 8 runtime extensions sustain **0 steady-state allocations** (256 `CharacterVirtual3d` **2.24 ms**, 24 mixed vehicles **10.02 ms**, 24 ragdolls **6.48 ms**, 900-particle cloth **2.18 ms**, 1,296-tet FEM **3.48 ms**, `BARYXWLD` v1 **228.3 MiB/s** encode / **199.7 MiB/s** decode).

- **Phase H2/H3 (`v0.5`) 3D throughput & full extensions (`16/16 PASS`)**: On idle-CPU Release (`physics-compare --engine baryx` and `baryx-bench --suite extensions --scale full`, preserving bit-identical 1T == 8T oracle metrics and 0 steady-state allocations across `E1–E8` & `E11–E15`): `3D-MeshDrop-4k` 8T `p99` dropped **`4,084.4 → 9.71 ms` (421×)** and `mean` **`545.9 → 5.32 ms` (102.7×)** (1T `p99` `4,762.5 → 46.25 ms`, `mean` `773.9 → 24.98 ms`), eliminating the rotating-mesh CCD spike; `3D-ManyIslands-4k` 8T `2.04 → 1.42 ms` (**-30.4%**); `3D-OneIsland-4k` 8T `2.47 → 1.66 ms` (**-32.9%**); `3D-JointGrid-10k` 8T `4.94 → 4.12 ms` (**-16.5%**); `3D-Pyramid-5k` 1T/8T `13.36 / 3.48 → 11.39 / 3.34 ms`; `B3` sleeping `5k → 50k` stays flat `O(1)` (`0.167 → 0.165 ms`, 0 cold scans); and Full-scale extensions drop to `E2` 24 mixed vehicles **3.77 ms**, `E4` 900-particle cloth **1.11 ms**, `E6` cloth-rigid **0.86 ms**, and `E11` anime hair+skirt **2.47 ms** (0 penetrations, 0 allocs).

### Standalone `verim` math (`verim-bench`, ns/op, 3-run medians, 16,384 items/batch)

`verim` enforces bit-exact cross-ISA parity (`Scalar4 == Sse2 == Avx2 == Neon == Wasm128`, zero FMA, zero `libm`; verified on Windows x86-64, Apple Silicon `aarch64`, and `wasm32-wasip1 +simd128` via `wasmtime`: `0x3c70ddd09aecfda7` / `0xaa2e6373e1605cbe`). Three-run idle-CPU medians below match [`crates/verim/README.md`](https://github.com/Latias94/baryx/blob/main/crates/verim/README.md#performance) (Intel Core i7-11700 Windows x86-64, Rust 1.100.0, release + thin LTO, Tier A + Tier B kernels):

| Linear algebra (`f32`) | `verim` (ns/op) | Highlights vs `glam 0.34.4` / `nalgebra 0.35.0` | Transcendentals & `f64` | Scalar / S2 | AVX2 (8× / 4×) | Highlights |
| --- | ---: | --- | --- | ---: | ---: | --- |
| `Quat` mul + rotate `Vec3` | **3.006** | **1.61× faster than `glam`** (`4.837`) | `sin_cos` (`f32`) | `7.114` | **1.029** | **12.4× vs `std`**, **15.3× vs `simba + libm_force`** |
| `Quat::slerp` | **23.096** | **1.29× vs `nalgebra`** (`29.898`), zero `libm` | `atan2` (`f32`) | `1.838` | **0.992** | **16.1× vs `std`**, **19.0× vs `simba + libm_force`**, ≤ 2 ULP |
| `Mat4` multiply | **4.735** | **1.70× faster than `nalgebra`** (`8.039`) | `exp` / `ln` (`f32`) | `1.444` / `1.937` | **1.184** / **1.365** | **2.3× vs `std`**, ≤ 1 ULP |
| `Mat4` inverse (`_or_zero`) | **9.952** | **3.63× faster than `nalgebra`** (`36.136`) | `powf` (`f32`) | `11.859` | **2.831** | **2.59× vs `std`**, **17.7× vs `simba + libm_force`** |
| `Vec3::normalize_or_zero` | **1.574** | Overflow & subnormal safe (`glam` `1.505`) | `f64` distance / `slab_aabb` | `0.980` / `1.511` | **0.828** / **0.849** | 5-backend zero-FMA `Simd64` |

Full methodology, p99 tail metrics, `E1–E15` & `V1` breakdown, Phase H stage timings, `v0.3.0` GitHub Actions CI verification notes (`14 / 16` 3D Tier-1 stability pass rate with `3D-MixedMesh-2k` and `3D-RainChurn-2k` passing, 10,000-tick nested rollback `d3`, and 1..=16 worker cross-extension parity soak), quaternion wire quantization timings (`u32` pack/unpack **11.372 / 7.601 ns**, `u64` **10.594 / 7.778 ns**), and reproduction commands live in the [Benchmark Methodology Guide](https://frankorz.com/baryx/benchmarks/overview/).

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
baryx = { version = "0.5", default-features = false, features = ["3d"] }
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

Set `SolverConfig::enable_determinism_log` to `true` at runtime to record checkpoints for the latest step. Determinism is always on.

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
| [delta_netcode_and_live_inspector](https://github.com/Latias94/baryx/blob/main/examples/delta_netcode_and_live_inspector.rs) | `3d` | `BARYXREC` v1 + `BXLZ` + `RecordingStepProfile`, `BARYXSTR` v1 streaming, `BARYXDLT` quantized deltas (92-byte idle), and `LiveInspectorServer` |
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
