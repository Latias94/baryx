# Baryx and Verim Comparisons

This standalone Cargo workspace has its own lockfile. It shares a small C17 physics protocol
with the optional CMake harness in [compare-native](../compare-native/CMakeLists.txt); neither
suite changes the dependencies of Baryx or the main benchmark workspace.

## Run

Use the repository's Rust toolchain, a C compiler, and an external `CARGO_TARGET_DIR`. From the
repository root:

```powershell
cargo run --locked --release --manifest-path bench/compare/Cargo.toml --bin verim-bench
cargo run --locked --release --manifest-path bench/compare/Cargo.toml --bin physics-compare -- --engine all
cargo run --locked --release --manifest-path bench/compare/Cargo.toml --features physx --bin physics-compare -- --engine physx
```

Add `--offline` to Cargo when the dependencies are cached. Run one Release benchmark process at
a time, without builds or other benchmarks in the background. Physics accepts `--scenario NAME`,
`--json`, and `--soak`; `--engine` selects `all`, `baryx`, `rapier`, or, when built in, `physx`.
Exit status `0` means all measured rows passed, `2` means at least one quality gate failed, and
`1` means a usage, setup, or measurement error. Keep failed rows for diagnosis, not rankings.

PhysX is off by default. The optional `physx` feature builds the bundled PhysX 5.1.3 SDK from
`physx-sys 0.11.5`, so a supported C++ toolchain is required. Both the Release check and the
full Release build/run were verified with `physx 0.19.0` on Visual Studio 18 (MSVC 19.51).
Rapier 0.36.1 exposes `simd8` rather than `simd-stable`. The workspace defaults to `simd8`
and `parallel` for both dimensions. Pass `--no-default-features` for Rapier's default SIMD and
1T only, or re-enable either feature separately. Baryx still runs its full worker matrix.

## Physics Protocol

| Scenario | Fixture | Threads |
| --- | --- | --- |
| 3D-Pyramid-5k | B1: 16 layers, `(21-i) × (35-2i)` boxes per layer | 1, 8 |
| 3D-Stacks-5k | B2: `10 × 10` 50-high stacks | 1, 8 |
| 3D-Sleeping-50k | B3: 50,000 cold and 200 active boxes in ten-high stacks | 1 |
| 3D-Raycast-50k | 10,000 closest-hit rays against 50,000 static boxes | 1 |
| 2D-Pyramid-500 | 32 layers and 528 boxes | 1, 8 |
| 2D-Sleeping-10k | 10,000 cold and 200 active boxes in ten-high stacks | 1 |
| 2D-Raycast-10k | 10,000 closest-hit rays against 10,000 static boxes | 1 |

- All engines get the same fixture order and positions, unit boxes of mass 1, gravity of
  `-9.81 m/s²` on Y, friction 0.6, zero restitution, zero damping, and `dt = 1/60 s`.
  Sleep is disabled for active bodies. Baryx settles cold bodies during warmup; engines with
  a sleep-at-creation API seed them asleep. The gate checks the intended cold/active partition.
- Time one step at a time after 120 warmup ticks for 300 samples (300 and 1,800 with `--soak`).
  P50 and P99 use nearest rank. Setup, pose sampling, and quality checks are not timed.
  Thread counts are simulation budgets: Baryx, Jolt, and Box use caller + helpers when parallel;
  Rapier runs the entire measurement on a fixed-size Rayon pool (no per-tick cross-thread
  submission from the harness), and PhysX uses its CPU dispatcher.
- Internal solver work is not equivalent to a fixed iteration count across engines. Baryx uses
  its default solver (four substeps), Box2D/Box3D use four substeps, Jolt uses its default solver
  with one collision step, Rapier uses its default integration parameters, and PhysX uses TGS
  with 4 position and 1 velocity iterations. Read throughput together with measured quality.
- Starting at the end of warmup, sample every 30 ticks including the final tick. A shared SAT
  check estimates the maximum overlap of the nominal oriented boxes (including the floor) in
  the last 120 ticks (600 with `--soak`). Pass requires overlap ≤ 10 mm, drift ≤ 0.1 m from the
  tail-start pose (horizontal distance plus absolute vertical motion), no top box dropping more
  than 0.5 m from its initial Y, all poses/velocities finite, and the expected sleep state.
  `top_y` is the lowest final center Y of the designated top boxes; `alive_finite` is the minimum
  count of live, finite dynamic bodies at the observation points. These are sampled stability
  checks, not continuous bounds or the main benchmark's B1–B3 acceptance gates.
- Raycasts warm up with one identical untimed batch, time the next 10,000 closest-hit queries,
  and require all 8,000 hits and 2,000 misses to match the fixture oracle within 1 mm.

## Native Sources

Use CMake 3.22+ and C17/C++17 toolchains (individual upstream projects may require newer CMake).
Set the native build directory outside the checkout and all upstream sources. See the
[benchmark overview](../README.md#cross-engine-comparisons) for the commands. CMake looks in
`repo-ref/{joltphysics,box3d,box2d}` at the repository root. Set `JOLT_DIR`, `BOX3D_DIR`, and
`BOX2D_DIR` with `-D` to locate separate read-only checkouts; absent sources are skipped.

Tested source revisions are Jolt 5.7.0 (`84ee17ce`), Box3D 0.2.0 (`804557e`), and Box2D 3.3.0
(`1b7aa84`). The Box adapters use revisions with built-in task schedulers. Jolt defaults to
`CROSS_PLATFORM_DETERMINISTIC=ON`; configure with `-DCROSS_PLATFORM_DETERMINISTIC=OFF` for a
separate run. The native output includes the engine version and build configuration.

## Math Protocol

The math workloads take `f32` inputs. Each row has 3 warmup and 11 measured rounds of 32
batches. Input conversions and output allocation are outside timing; `black_box` protects each
batch and its outputs. One operation is one item through the named kernel. Vector, quaternion,
and transcendental batches have 16,384 items; matrix batches have 8,192.

The transcendental rows compare Verim scalar, host-supported SIMD backends, and Rust's platform
math. Only `sin_cos` and `atan2` use Verim's vector math kernels here. `exp_simd` and `ln_simd` work
per lane, and `powf` has no wide kernel; all three are labeled as scalar-lane measurements.
Quaternion compression measures pack and unpack separately in M quats/s. The final parity
line compares Verim's `Scalar4` and `Auto` digests on this host, not across unrelated libraries.
