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

Baryx v0.8 passes **34 / 34** core simulations, **7 / 7** spatial queries, and **16 / 16** full-scale extensions with zero steady-state heap allocations. Every scenario runs with default solver settings, shared C17 fixtures, and an independent `f64` stability oracle (`FAIL` excludes runs that missed a stability gate; lower times are faster).

### v0.8 stability & throughput highlights

- **Stability milestone (Windows i7-11700 & `ubuntu-latest` CI)**: `physics-compare --suite core` climbed from **28 / 34** in v0.7 to **34 / 34 (100% PASS)** alongside **7 / 7** spatial queries, and deterministic `3D-MixedMesh-2k` tail penetration improved from `12.19 mm` to `6.80 mm`.
- **Spatial queries & CCD (`ubuntu-latest` CI, 1T)**: `3D-RayMesh-128k` hit **210.3 ns/query** (`2.38×` faster than Rapier3D's `500.6 ns`), `3D-CapsuleSweep-50k` hit **505.1 ns/query** (`3.52×` faster than Rapier3D's `1777.3 ns`), `3D-CCD-Wall` ran in **13.39 ms**, and `2D-CCD-Wall` ran in **12.71 ms**.
- **Extensions & small scenes**: On `ubuntu-latest` CI, `E1–E15, V1` pass **16 / 16** with **0 steady-state allocations** across all runtime workloads (`E1` 256 characters `2.56 ms`, `E2` 24 vehicles `4.45 ms`, `E3` 24 ragdolls `5.80 ms`, `E4` cloth `1.22 ms`, `E10` `BARYXWLD` `314.5 / 240.5 MiB/s`, `E11` anime hair/skirt `1.76 ms`, `E14` 36-slot rollback `1.39 ms`), and `2D-SmallScene-100` runs in **0.069 ms** on Windows i7-11700.

### 7-engine baseline (v0.7, Windows i7-11700)

The tables below show the 7-engine v0.7 baseline on an idle Intel Core i7-11700 (8C/16T, AVX2, Windows 11 x64, Rust 1.100.0, MSVC Release; Jolt 5.7.0 with `CROSS_PLATFORM_DETERMINISTIC=ON`) using the [comparison harness](https://github.com/Latias94/baryx/tree/main/bench/compare). On that baseline Baryx passed **28 / 34** core simulations (while Box3D/Box2D, PhysX, Rapier, and Jolt passed 6–10 / 34) and **7 / 7** spatial queries; v0.8 closes the remaining three scenes (`3D-Tumbler-2k`, `2D-Tumbler-1k`, `2D-RainChurn-1k`) to **34 / 34**.

All runs keep `SolverConfig::enable_kinematic_containment = true` (default) for bounded post-CCD containment in crushers and tumblers. Open platforms can set it to `false` to skip post-CCD projection for higher throughput.

### Spatial queries (1T, ns/query, 7-engine baseline)

| Workload | Baryx 0.7 | PhysX | Rapier | Jolt | Box3D / Box2D |
| --- | ---: | ---: | ---: | ---: | ---: |
| `3D-Raycast-50k` | **255.3** | 489.5 | 592.9 | 728.0 | 818.8 |
| `3D-RayMesh-128k` | 517.8 | **299.9** | 599.9 | 454.3 | 615.2 |
| `3D-CapsuleSweep-50k` | 800.7 | **717.9** | 1605.3 | 1006.8 | 1026.3 |
| `3D-BoxOverlap-50k` | **250.7** | 520.0 | 506.7 | 1625.6 | 918.4 |
| `2D-Raycast-10k` | **201.5** | — | 340.8 | — | 402.0 |
| `2D-CapsuleSweep-10k` | **305.2** | — | 678.6 | — | 694.3 |
| `2D-BoxOverlap-10k` | **129.2** | — | 184.4 | — | 473.9 |

### Selected simulations (p50 ms/step, 7-engine baseline)

Pairs show `1T / 8T` (sleeping and CCD rows show `1T` only), and a dash means no figure is reported. Bold marks the fastest passing times shown.

#### 3D simulation

| Workload | Baryx 0.7 | PhysX | Rapier | Jolt | Box3D |
| --- | ---: | ---: | ---: | ---: | ---: |
| `3D-OneIsland-4k` | **4.49 / 1.50** | FAIL | 19.55 / 4.00 | FAIL | 20.72 / 3.85 |
| `3D-JointGrid-10k` | **12.22 / 4.25** | FAIL | FAIL | FAIL | 47.55 / 119.81 |
| `3D-Pyramid-5k` | 13.90 / 4.00 | **10.51** / 3.30 | — / 4.86 | — / 4.07 | 10.59 / **2.65** |
| `3D-Stacks-5k` | **7.75 / 2.16** | FAIL | FAIL | FAIL | FAIL |
| `3D-Sleeping-50k` | 0.330 | 0.55 | FAIL | 0.87 | **0.21** |
| `3D-ManyIslands-4k` | 5.15 / 1.54 | — / 1.36 | — / 1.96 | — / **1.29** | — / 34.91 |
| `3D-MeshDrop-4k` | 13.81 / 3.07 | 8.32 / 2.50 | 8.17 / 3.04 | FAIL | **3.22 / 0.84** |
| `3D-MixedMesh-2k` | **27.14 / 7.80** | FAIL | FAIL | FAIL | FAIL |
| `3D-RainChurn-2k` | **3.27 / 1.32** | FAIL | FAIL | FAIL | 4.69 / 1.50 |
| `3D-HeavyOnLight-100` | **0.579 / 0.412** | FAIL | FAIL | FAIL | FAIL |
| `3D-CCD-Wall` | 31.31 | 31.27 | FAIL | **10.71** | 17.48 |

Suite timings appear above; standalone Windows i7-11700 runs measured **11.08 / 2.42 ms** for `3D-MeshDrop-4k` (zero escapes) and **24.09 / 7.20 ms** for `3D-MixedMesh-2k`. On `3D-Sleeping-50k`, Baryx was 1.67× faster than PhysX and 2.64× faster than Jolt.

#### 2D simulation

| Workload | Baryx 0.7 | Rapier | Box2D |
| --- | ---: | ---: | ---: |
| `2D-JointGrid-10k` | **3.24 / 1.32** | FAIL | 6.18 / 1.48 |
| `2D-Pyramid-500` | 0.355 / 0.247 | 0.37 / 0.41 | **0.13 / 0.09** |
| `2D-Sleeping-10k` | 0.083 | FAIL | **0.04** |
| `2D-HeavyOnLight-100` | **0.184 / 0.225** | FAIL | FAIL |
| `2D-CCD-Wall` | 33.14 | FAIL | **6.68** |

### Full-scale extensions, persistence & soak (`baryx-bench`, **16 / 16 PASS**)

All 16 full-scale gates (`--suite extensions --scale full`) pass on `ubuntu-latest` CI with **0 steady-state heap allocations** across every runtime workload (`E1–E8`, `E11–E15`) and 0-bit cross-ISA / 1–16 worker parity:

- **Gameplay & soft-body runtime (`ubuntu-latest` CI, `p50 ms`, 0 steady allocs)**: `E1` 256 `CharacterVirtual3d` **2.56 ms**, `E2` 24 mixed vehicles **4.45 ms**, `E3` 24 ragdolls **5.80 ms**, `E4` 900-particle cloth **1.22 ms**, `E5` 1,296-tet Neo-Hookean FEM **3.57 ms** (0 inversions), `E6` 4 cloth sheets + sphere **0.85 ms**, `E7` 64-body buoyancy **1.51 ms**, `E11` anime hair + 2-layer skirt **1.76 ms** (0 penetrations), `E13` articulated `PhysicsControl` ragdolls **3.40 ms**, `E14` 36-slot deep rollback ring **1.39 ms** (0 mismatches).
- **Persistence, VHACD & long-horizon soak**: On `ubuntu-latest` CI, `E10` `BARYXWLD` v1 hits **314.5 MiB/s** encode / **240.5 MiB/s** decode (0 diff / 0 replay mismatch) and `V1` `baryx-vhacd` passes with 0 false hole hits; on Windows i7-11700, `B1`/`B5`/`B6` 3,600-tick soaks pass **3 / 3** with `B5` 50k sleep/wake at **0** awake/inactive full BVH rebuilds and `B6` 10k joint grid 8T `p99 = 9.24 ms` (`3.56 mm` RMS).

### Standalone `verim` math (`verim-bench`, ns/op, 3-run medians, 16,384 items/batch)

`verim` enforces bit-exact cross-ISA parity (`Scalar4 == Sse2 == Avx2 == Neon == Wasm128`, zero FMA, zero `libm`; verified on Windows x86-64, Apple Silicon `aarch64`, and `wasm32-wasip1 +simd128` via `wasmtime`: `0x3c70ddd09aecfda7` / `0xaa2e6373e1605cbe`). Three-run idle-CPU medians below match [`crates/verim/README.md`](https://github.com/Latias94/baryx/blob/main/crates/verim/README.md#performance) (Intel Core i7-11700 Windows x86-64, Rust 1.100.0, release + thin LTO):

| Linear algebra (`f32`) | `verim` (ns/op) | Highlights vs `glam 0.34.4` / `nalgebra 0.35.0` | Transcendentals & `f64` | Scalar / S2 | AVX2 (8× / 4×) | Highlights |
| --- | ---: | --- | --- | ---: | ---: | --- |
| `Quat` mul + rotate `Vec3` | **3.006** | **1.61× faster than `glam`** (`4.837`) | `sin_cos` (`f32`) | `7.114` | **1.029** | **12.4× vs `std`**, **15.3× vs `simba + libm_force`** |
| `Quat::slerp` | **23.096** | **1.29× vs `nalgebra`** (`29.898`), zero `libm` | `atan2` (`f32`) | `1.838` | **0.992** | **16.1× vs `std`**, **19.0× vs `simba + libm_force`**, ≤ 2 ULP |
| `Mat4` multiply | **4.735** | **1.70× faster than `nalgebra`** (`8.039`) | `exp` / `ln` (`f32`) | `1.444` / `1.937` | **1.184** / **1.365** | **2.3× vs `std`**, ≤ 1 ULP |
| `Mat4` inverse (`_or_zero`) | **9.952** | **3.63× faster than `nalgebra`** (`36.136`) | `powf` (`f32`) | `11.859` | **2.831** | **2.59× vs `std`**, **17.7× vs `simba + libm_force`** |
| `Vec3::normalize_or_zero` | **1.574** | Overflow & subnormal safe (`glam` `1.505`) | `f64` distance / `slab_aabb` | `0.980` / `1.511` | **0.828** / **0.849** | 5-backend zero-FMA `Simd64` |

Full methodology, p99 tail metrics, `E1–E15` & `V1` breakdown, quaternion wire quantization timings (`u32` pack/unpack **11.372 / 7.601 ns**, `u64` **10.594 / 7.778 ns**), and reproduction commands live in the [Benchmark Methodology Guide](https://frankorz.com/baryx/benchmarks/overview/).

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
