# Cross-Engine Physics Benchmark

This isolated workspace compares seven engine columns using six adapters. The C17 driver owns
26 core and fourteen extended workloads, commands, timing, independent double-precision checks and output.
Rust and CMake compile the same [source list](common/sources.txt). The Rust lockfile is local to
this workspace. No root workspace features or dependencies are changed.

| Dimension | Engines |
|---|---|
| 3D | Baryx, Rapier3D 0.36.1, PhysX 5.1.3, Jolt 5.7.0, Box3D 0.2.0 |
| 2D | Baryx, Rapier2D 0.36.1, Box2D 3.3.0 |

The workloads adapt ideas from Box3D and Box2D v3 joint grids, tumblers, mesh drops and rain,
Jolt PerformanceTest mesh and high-speed scenes, Rapier stress tests and PEEL query and
mass-ratio tests. Results describe these fixtures and settings only.

## Build and run

Start at the repository root with the pinned Rust toolchain, a C17 compiler, a C++17 compiler
and CMake 3.22+. Set `CARGO_TARGET_DIR`, `NATIVE_BUILD` and `RESULTS` to separate external
directories. Set `REF_ROOT` to the parent of the three read-only source trees if they are outside
`repo-ref/`. Use one Cargo invocation at a time per target directory.

```powershell
$manifest = 'bench/compare/Cargo.toml'
cargo build --release --locked --manifest-path $manifest --bins --features physx
cmake -S bench/compare-native -B $env:NATIVE_BUILD `
  "-DJOLT_DIR=$env:REF_ROOT/joltphysics" "-DBOX3D_DIR=$env:REF_ROOT/box3d" "-DBOX2D_DIR=$env:REF_ROOT/box2d"
cmake --build $env:NATIVE_BUILD --config Release --target jolt_bench box3d_bench box2d_bench --parallel
$rust = "$env:CARGO_TARGET_DIR/release"
$native = "$env:NATIVE_BUILD/Release"
New-Item -ItemType Directory -Force $env:RESULTS | Out-Null
& "$rust/physics-compare" --engine baryx --scenario 3D-JointGrid-10k --quick --json
& "$native/jolt_bench" --scenario 3D-RayMesh-128k --quick --json
```

For single-configuration generators use the native build directory directly. CMake skips targets
whose source trees are absent. PhysX is optional. Without `--features physx` the Rust runner
reports `missing` for PhysX. Default Cargo features enable Rapier parallelism and SIMD8. Disabling
parallelism emits a missing 8T row. Baryx uses the inline scheduler or a resident pool. Rapier
steps in a dedicated Rayon pool. Jolt counts the calling thread in its job budget. Box2D and
Box3D verify the SDK worker count and use four substeps. PhysX uses its TGS solver (`PxSolverType::Tgs`)
with an inline dispatcher for 1T or eight dispatcher workers for 8T.

All physics executables accept `--suite core|quick|queries|sim|extended|all`,
`--preset default|matched`, `--scenario NAME`, `--quick`,
`--soak` and `--json`. The Rust runner accepts `--engine all|baryx|rapier|physx`. A native
executable selects its own engine. Scenario names are case sensitive. With no flags the runner
prints the core suite in Markdown. A completed invocation returns zero even when a gate rejects
a row. Inspect every status. Invalid options and empty selections return a nonzero exit code.

The default `core` suite keeps the original 26 scenarios. `quick` selects the same 26 with the short
profile. `extended` selects the 14 additional scenarios and `all` selects all 40.
`queries` and `sim` select all nine standalone query and 31 simulation scenarios respectively.
A scenario name alone searches both suites. An explicit suite also filters a named scenario.

## Solver presets

The default preset keeps the adapter's stock solver budget. The matched preset increases selected
budgets to target comparable stability. Both tracks use the same geometry, commands, timing and gates.
Iteration counts have different meanings across engines. Compare speeds within a track and inspect
quality before drawing conclusions.

| Adapter | default | matched |
|---|---|---|
| Baryx | Default TGS Soft, four substeps | Same |
| Jolt | One collision step | Four collision steps per update |
| PhysX | TGS, 4 position and 1 velocity iteration | TGS, 8 and 4 iterations, two half-duration simulate/fetch pairs |
| Rapier 2D and 3D | Default integration parameters | 8 solver iterations, 2 internal PGS iterations |
| Box2D and Box3D | Four substeps | Same |

For both presets Jolt uses `min(0.05 m, 0.25 × minimum half-extent)` for box convex radius,
preserving outer dimensions including the 20 mm wall. Hull radius uses the minimum full extent
of the vertex bounds in the same formula. CMake defaults `CROSS_PLATFORM_DETERMINISTIC` to `ON`.
Configure with `-DCROSS_PLATFORM_DETERMINISTIC=OFF` to disable it. Jolt prints the compiled mode
to stderr. Keep these builds in separate reports.

## Timing contract

All adapters receive the [same descriptors](common/protocol.h) in metres, kilograms and seconds.
Simulation uses f32 at 60 Hz (240 Hz for both cantilever chains), gravity along negative Y at 9.81 m/s², friction 0.6, zero restitution
and zero damping. The original CCD-Wall uses zero gravity. Sleep and bullet flags are scenario-specific. Shape
vertices and triangle indices are borrowed during setup. A compound uses one body with multiple
local shapes. C issues commands against stable slots and assigns each new generation a unique ID.

| Profile | Warm-up ticks | Timed ticks | Tail ticks | Timed query batches |
|---|---:|---:|---:|---:|
| Core, sim or queries | 60 | 120 | 60 | 9 |
| Quick | 2 | 12 | 6 | 3 |
| Soak | 300 | 1,800 | 600 | 31 |

Quick keeps the full population, geometry and thread matrix. Use it for smoke checks only.
It may end before terrain impact or a full rotation. `--suite quick` selects the whole short
core matrix. `--quick` also works with a single scenario or suite filter. Soak and quick are mutually
exclusive. Core Tumbler measures 720 ticks for a full turn. Core and soak RainChurn warm up for
320 ticks to replace every slot. CCD-Wall measures one simultaneous 10,000-projectile step in every
profile. Its p50 and p99 describe that single sample.

The timer covers target submission, destruction, insertion, attachment and a completed step.
`mutation_us` is the mean command cost on timed command frames. Setup, cooking, readback and
Oracle work are outside the timer. Each query run validates one untimed warm-up batch and every
timed batch. `ns_per_query` is median batch duration divided by 10,000. Run Release binaries
serially under comparable conditions and keep different builds in separate reports.

## Simulation matrix

The [fixture generator](common/fixtures.c) and [simulation Oracle](common/oracle.c) are independent
of adapter implementations. Every tick checks identity, finite pose and velocities, rotation norm
and static position. Stack tests use oriented-box SAT, including cross-product axes in 3D. Drift
is the maximum Euclidean displacement from the initial centres in the tail. Joint tests transform
both local anchors to world space, then take the worst per-frame RMS and maximum over the tail.

| Scenario | Threads | Fixture and gate |
|---|---|---|
| 3D-Pyramid-5k | 1, 8 | 16 layers, 5,000 unit boxes. Tail penetration ≤10 mm and drift ≤0.1 m |
| 3D-Stacks-5k | 1, 8 | 10×10 stacks, 50 high. Same penetration and drift limits |
| 3D-Sleeping-50k | 1 | 50,000 asleep and exactly 200 awake. Check each ID and stack stability |
| 3D-JointGrid-10k | 1, 8 | 100×100 spheres, fixed top row, 19,701 spherical joints. RMS ≤10 mm, maximum ≤50 mm |
| 3D-ManyIslands-4k | 1, 8 | 256 independent 4×4 islands, 4,096 dynamics, 256 supports, 6,400 joints. Grid limits |
| 3D-OneIsland-4k | 1, 8 | Same nodes and joint count. Replace 255 non-bridge edges to connect one island. Grid limits |
| 3D-Tumbler-2k | 1, 8 | 2,000 boxes, spheres and capsules in six kinematic walls. Zero escapes, wall depth ≤25 mm, ≥80% moving |
| 3D-MixedMesh-2k | 1, 8 | 512 each of boxes, spheres, capsules and convex octahedra on 32,768 triangles. Zero fall-through, tail depth ≤20 mm |
| 3D-MeshDrop-4k | 1, 8 | 4,096 slender boxes collide only with terrain. Zero fall-through, tail depth ≤10 mm, no sustained unsupported rest |
| 3D-HeavyOnLight-100 | 1, 8 | 256 stacks, 100 kg over 1 kg. Tail depth ≤10 mm, peak ≤25 mm, drop ≤50 mm |
| 3D-RainChurn-2k | 1, 8 | 2,048 dynamic slots. Replace oldest 64 every 10 ticks. Exact live IDs and zero stale proxies |
| 3D-CCD-Wall | 1 | 10,000 spheres at 120 or 240 m/s against a 20 mm wall. All impacts required, zero tunnels, normal speed ≤0.1 m/s |
| 2D-Pyramid-500 | 1, 8 | 32 layers, 528 unit boxes. Tail penetration ≤10 mm and drift ≤0.1 m |
| 2D-Sleeping-10k | 1 | 10,000 asleep and exactly 200 awake. Check each ID and stack stability |
| 2D-JointGrid-10k | 1, 8 | 100×100 circles, fixed top row, 19,701 revolute joints. RMS ≤10 mm, maximum ≤50 mm |
| 2D-Tumbler-1k | 1, 8 | 1,024 boxes, circles and capsules in four walls. Same containment and motion limits |
| 2D-HeavyOnLight-100 | 1, 8 | 256 stacks with the same mass ratio, depth and drop limits |
| 2D-RainChurn-1k | 1, 8 | 1,024 slots. Replace oldest 32 every 10 ticks. Exact live IDs and zero stale proxies |
| 2D-CCD-Wall | 1 | 10,000 circles. Same wall, speeds, impact and tunnel checks |

All engines initialize sleeping bodies via their native sleep-start API and must preserve the
exact sleep partition. RainChurn enumerates the arena with a native overlap query each frame and checks
the entire generation set. CCD requires the centre to reach the impact region, checks the final
side of the wall and rejects energy growth. Tumbler checks the actual container pose against a
30°/s target, projects each shape's support radius on the wall axes and requires travel in both
world and container frames. The motion threshold is 0.5 m per rotation, scaled down for a
measurement window shorter than one second.

Simulation terrain uses 128×128 unit cells with alternating diagonals and quantized ridges
extruded along Z. The Oracle computes vertical penetration on each intersected slope strip by
clipping projected box or hull edges and evaluating circular support for spheres and capsules.
A MeshDrop body resting more than 30 mm above support for 60 tail ticks fails.

## Extended scenarios

Run `physics-compare --engine rapier --suite extended --preset matched --quick --json` for a short
run. Simulations run at 1T and 8T except SmallScene (1T). Each standalone query runs at 1T. Every simulated
body undergoes the same per-tick identity, finite state and rotation checks as the core suite.

| Scenario | Workload and acceptance |
|---|---|
| 3D-ConvexHullPile-2k | 2,000 hulls on a 50 × 50 m floor. Sixteen irregular 32-vertex variants with volume-derived density. No escapes. At the end of normal and soak runs each centre must be ≤5 m high and speed ≤2 m/s. |
| 3D-CompoundPile-2k | 2,000 L-shaped compounds with three offset boxes apiece. Same floor and escape bounds. |
| 3D-RagdollPile-100 | Four staggered layers of 25 ragdolls. Each has a two-box pelvis/torso rigid body, head and eight limb segments. Five spherical joints at the neck, shoulders and hips, four limited hinges at elbows and knees. Only connected pairs suppress contact. All 900 anchors are checked every tick for RMS ≤15 mm and maximum ≤60 mm. |
| 3D-HighSpeed-DynamicWall | 64 bullet spheres and boxes at 120 m/s strike 500 dynamic bricks. No centre below the floor or past the rear wall. At least 20 bricks must move horizontally over 0.1 m in one frame relative to spawn. The peak count is recorded in `impacts`. Timing starts with tick one. |
| 3D-RayDiagonal-50k | 10,000 normalized diagonal rays of 20–80 m against the 50,000-box grid. 34.75% misses. Double-precision 3D grid DDA and slab intersections. |
| 3D-RayMeshDiag-128k | 10,000 oblique and grazing rays over the original 256 × 256 terrain. Double-precision XZ grid DDA and Möller–Trumbore intersections against both indexed triangles. |
| 3D-QueryChurn-2k | 2,048 moving boxes in a walled arena. Each timed sample includes one step and 1,000 diagonal rays. Readback and double-precision ray tests against post-step oriented boxes, walls and floor run outside timing, including during warm-up. Reported in ms per tick. |

BroadphaseChurn times 20 free-flight ticks and audits moving proxies outside timing. WakeStorm
includes the first impulse and wake step in the timing and checks the awake count by tick two.
IrregularTerrain and ConvexPolyPile run 90 quick ticks, 300 normal ticks or 1,800 soak ticks.
Their peak and tail penetration limits are 50/20 mm and 100/50 mm respectively. SmallScene
runs at 1T with 120 warm-up and 1,800 measured ticks and a 10 mm peak penetration limit.

JointChain and ArticulationChain use identical ten-link cantilevers for 600 ticks at 240 Hz.
Each chain must swing down over 1 m at the tip and gain at most 5% of the potential energy
available from falling to vertical. Anchor RMS and maximum limits are 10 and 50 mm every tick.
Only Baryx and Rapier implement the reduced-coordinate row. JSON includes the simulation
frequency in tick_hz and the first timed sample in first_step_ms.

The hull, compound and ragdoll piles require all centres within ±25 m horizontally and 0–12 m vertically at every tick.
Quick runs can end during the fall. All three ray workloads require exact hit/miss parity and
absolute closest-distance error ≤1 mm on every ray.

## Spatial queries

Each standalone row is 1T with 10,000 deterministic queries per batch. The [query Oracle](common/queries.c)
uses double precision and fixture geometry only. Downward casts select the nearest surface across
candidate layers. Misses, unexpected hits, non-finite distances, duplicate IDs and overflow fail.

| Scenario | Targets | Acceptance |
|---|---|---|
| 3D-Raycast-50k | 50,000 boxes | 100% hit parity, ≤1 mm absolute distance error |
| 3D-RayMesh-128k | 256×256 cells, 131,072 triangles | Indexed triangle barycentrics, 100% parity, ≤1 mm |
| 3D-CapsuleSweep-50k | 50,000 boxes | Vertical segment plus radius against boxes, 100% parity, ≤10 mm |
| 3D-BoxOverlap-50k | 50,000 boxes and spheres | Exact fixture ID set, including corner rejections |
| 2D-Raycast-10k | 10,000 boxes | 100% hit parity, ≤1 mm |
| 2D-CapsuleSweep-10k | 10,000 boxes | 100% hit parity, ≤10 mm |
| 2D-BoxOverlap-10k | 10,000 boxes and circles | Exact fixture ID set |

## Seven-engine report

`--json` writes an array of rows with engine, dimension, scenario, threads, preset, profile,
workload, status, sample count, p50/p99/mean milliseconds, mutation microseconds, nanoseconds
per query, numeric quality metrics and a gate reason. Unused numeric fields are zero. A missing
measurement has zero samples. Only `passed` qualifies. `failed_quality` records physical or query
failures, `failed_setup` records construction or execution errors, `partial` indicates an unmet
capability contract and `missing` indicates unavailable support.

```powershell
& "$rust/physics-compare" --engine all --suite queries --json > "$env:RESULTS/rust.json"
& "$native/jolt_bench" --suite queries --json > "$env:RESULTS/jolt.json"
& "$native/box3d_bench" --suite queries --json > "$env:RESULTS/box3d.json"
& "$native/box2d_bench" --suite queries --json > "$env:RESULTS/box2d.json"
python bench/compare/tools/report.py "$env:RESULTS/rust.json" "$env:RESULTS/jolt.json" `
  "$env:RESULTS/box3d.json" "$env:RESULTS/box2d.json" -o "$env:RESULTS/queries.md"
```

[report.py](tools/report.py) uses Python 3.9+ and the standard library. Omit `-o` for stdout.
It separates profiles, presets, workloads and thread counts, takes medians over repeated runs
and excludes the whole entry if any repeat failed. Bold marks the lowest eligible value among
at least two passing engines. An absent applicable column shows MISSING. Inapplicable dimensions
show a dash. The excluded-results table preserves reasons, including setup failures.
Each timed quality failure remains visible in its cell, for example `FAIL (1.2900 / 1.5200; pen=22.4mm)`
or `FAIL (454.30; mis=12)`. These raw measurements never qualify for bold. Failures without usable
timing retain their status label. The JSON keeps all numeric metrics for each repeat.

## Verim math

```powershell
& "$rust/verim-bench" --quick
& "$rust/verim-bench" --mode dependency --json > "$env:RESULTS/math.json"
cargo run --locked --release --manifest-path $manifest --bin verim-bench --features simba-deterministic -- --mode batch
```

The default runs all modes. `--mode batch|dependency|cold-single|all` selects one or all.

- **batch** measures throughput over 16,384 contiguous items, including matrices, `simba` wide
  transcendentals (`WideF32x4`, plus `libm_force` deterministic mode when built separately with
  `--features simba-deterministic` so Cargo feature unification does not alter default runs), and
  5-backend `f64` SIMD geometry (`f64 distance` dot+sqrt and `f64 slab_aabb` over 10M-centered
  coordinates across `Scalar2`, `SSE2 ×2`, and `AVX2 ×4`). Explicit SIMD implementations appear
  only here. Wide powf maps the scalar function per lane.
- **dependency** feeds output bits into the next input index. This serialized measurement
  includes the dependent load, index mixing and compiler barrier.
- **cold-single** perturbs 32 MiB of cache lines outside the timer before each isolated call.
  The result includes clock overhead. Cache residency and clock resolution depend on hardware.

Each median uses 11 rounds after 3 warm-ups, with 32 batches per throughput round. Quick uses
3 rounds after one warm-up and one batch per round. Separate glam normalize and normalize_or_zero
rows identify the matching Verim contract. For sin_cos, atan2, exp, ln and powf the maximum ULP
is computed outside timing over the common input corpus against platform f64 results rounded
to f32. Both sin_cos components count. The JSON object contains `results` and Scalar4/Auto
`parity` checks (for both `f32` and `f64` corpora). Math JSON is separate from the physics report.

## Verification

```powershell
cargo fmt --manifest-path $manifest -- --check
cargo clippy --locked --manifest-path $manifest --all-targets -- -D warnings
cargo test --locked --manifest-path $manifest
cargo check --locked --manifest-path $manifest --features physx --all-targets
python -B -m unittest discover -s bench/compare/tools
```
