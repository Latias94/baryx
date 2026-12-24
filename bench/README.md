# Baryx Benchmark & Verification Gate Contract

This workspace hosts head-to-head stability-gated benchmarks and zero-allocation / rollback /
determinism verification suites (isolated from the root `Cargo.lock`).

## Cross-Engine Comparisons

[Compare](compare/README.md) is a separate workspace for Verim vs. glam and nalgebra, and
Baryx vs. Rapier with optional PhysX. The native harness adds Jolt, Box3D, and Box2D v3 using
the same physics fixtures and stability gates. These shorter comparisons do not replace B1–B12.

From the repository root, set `CARGO_TARGET_DIR` to a scratch directory outside the checkout:

```powershell
cargo run --locked --release --manifest-path bench/compare/Cargo.toml --bin verim-bench
cargo run --locked --release --manifest-path bench/compare/Cargo.toml --bin physics-compare -- --engine all
$nativeBuild = Join-Path $env:CARGO_TARGET_DIR native
cmake -S bench/compare-native -B "$nativeBuild"
cmake --build "$nativeBuild" --config Release --parallel
& "$nativeBuild/Release/jolt_bench.exe"
& "$nativeBuild/Release/box3d_bench.exe"
& "$nativeBuild/Release/box2d_bench.exe"
```

CMake skips missing source checkouts. Override their locations with `-DJOLT_DIR`, `-DBOX3D_DIR`,
and `-DBOX2D_DIR`. With a single-config generator, run the binaries directly from the build
directory. Physics comparisons accept `--json` and `--soak`; failed stability rows are reported
but do not qualify for performance rankings.

## Measurement Protocol

- Fixed timestep `dt = 1/60 s`, default `4` TGS Soft substeps.
- Warmup `300` ticks; measure at least `1,800` ticks across `3` independent runs.
- Use `--soak --profile` for one full-length run on the reference scheduler. Use `--full` for
  three runs on both the inline scheduler and the resident pool. `--lab-grid` selects only B6.
- Percentiles measure wall time. `configured_threads` describes the scheduler, and `worker_limit`
  caps the operation at one thread for serial capture and restore. `wall_budget_core_ms` multiplies
  median wall time by this limit. `loop_mean_cpu_core_ms` uses process CPU time across the entire
  measured loop, including checks, scheduler spin and any replay steps, divided by iterations.
  Coarse or unavailable CPU samples can yield `unavailable`.
- Each run reports physical, performance and coverage outcomes independently. `N/A` denotes an
  inapplicable check. Execution errors fail the run. Only passing runs qualify for rankings.
- B1 and B2 track peak X and Z displacement and horizontal distance from each box's starting
  center across all layers. Top height and drop also cover settling. Initial settlement measures
  peak absolute vertical displacement of the top centers at the first committed tail pose.
  Tail drift uses horizontal distance plus absolute vertical motion from that same pose.
  B2 also measures horizontal distance from the initial XZ position plus the same tail Y motion.
  Both drift measurements must stay within 0.1 m. The tail starts at tick 3,001 for soak/full
  and tick 1 for quick. Penetration is sampled before
  integration, with an independent AABB sweep and geometry check after the final commit.
  The first crossing includes warmup. The 10 mm gate covers the tail and final recheck.

## Cross-host parity

Run `cargo run --locked --release --manifest-path bench/Cargo.toml -- --dump-parity`.
Compare lines starting with `parity_v1 ` by gate, branch and checkpoint. The two 64-character
lowercase hex fields encode canonical BLAKE3 digests. D1 and D2 emit the same six mixed-world
states, with tick six labeled `final`. D9 and D10 emit three world states per coordinate sign.
Their final digests cover both signed branches in order, including all D10 ray witnesses and the
tie query. Compare matching versions only. Solver, narrowphase and BVH resolution appear separately
from the digest records. Unsupported backends are uncovered. D2's resident worker matrix requires
a threaded host. A local pass covers only the verified host backends.

## Physics & Throughput Gates (B1–B12)

| Gate | Workload | Acceptance Bar (Reference x86_64 8C Release) |
| --- | --- | --- |
| **B1** | 5,000-Box 3D Pyramid (16 layers: `i=0..15`, `(21-i) x (35-2i)`, unit cubes, sleep off) | 8T `p50 <= 8 ms`, `p99 <= 12 ms`; 3,600 ticks stable, last-600 max penetration `<= 10 mm`. |
| **B2** | 5,000-Box Stack (`10 x 10` independent 50-high unit stacks, sleep off) | 8T `p99 <= 12 ms`; last-600 top drift `<= 0.1 m`, max penetration `<= 10 mm`. |
| **B3** | Sleeping Ceiling (5,000 ten-high sleeping stacks = 50k sleeping + 200 awake) | 1T `p50 <= 0.50 ms`, `p99 <= 1.00 ms`; zero full-world static/sleeping scans. |
| **B4** | Scaling Slope (fixed 200 awake + `{0, 5k, 20k, 50k}` sleeping) | `T_50k_p99 <= 1.25 * T_5k_p99 + 0.05 ms`; zero full-tree rebuilds. |
| **B5** | Wake Churn (B3 + wake one 100-body island every 30 ticks) | `p99 <= 2.0 ms`; atomic whole-island wake, zero missed contacts or spurious `End`. |
| **B6** | `Joint Grid` (`100 x 100` spheres, 19,800 spherical joints, sleep off) | 3,600 ticks finite & non-diverging; last-600 RMS anchor err `<= 10 mm`, max `<= 50 mm`; 8T `p99 <= 16.67 ms`. |
| **B7** | Heavy-on-Light (`1 kg` under `100 kg` / `1,000 kg`, sleep off) | `100:1` default `<= 10 mm` pen; `1,000:1` with explicit `<= 16` substeps `<= 20 mm` pen. |
| **B8** | 4-Point Restitution (`e in {0, 0.5, 1}`, `v in {2, 10, 50} m/s`, flat drop) | `E_out / E_in <= 1.001`; `e = 1` rebound error `<= 1%`, spurious `|w| <= 0.01 rad/s`. |
| **B9** | Gyroscopic Precession & Dzhanibekov (axisymmetric + asymmetric, 10 s) | Normal spin energy & `|L|` drift `<= 1%`, precession amplitude err `<= 2%`; high spin finite. |
| **B10** | 3D Friction / Twist / Rolling (slider, slope, spinning disk, top, 1..4 pts) | `|f_t| <= mu * sum(lambda_n) + 1e-5`; zero passive energy gain; top 10 s COM drift `<= 10 mm`. |
| **B11** | Multi-Manifold `TriMesh` (1/2/4/8 manifolds, 1-ring seams, mirror/non-uniform scale) | Zero NaN, ghost hits, or duplicate events; `ExactInternal` invariant to `triangle_cache` reset. |
| **B12** | Thin-Wall Swept CCD (`250:1..3000:1` walls, orthogonal/oblique/grazing, cross-chunk) | `>= 10,000` deterministic sweeps with zero tunneling and zero duplicate hits. |

## Determinism, Rollback & Soundness Gates (D1–D11)

| Gate | Requirement |
| --- | --- |
| **D1 — SIMD Parity** | 0-bit BLAKE3 diff across `Scalar4`, `Sse2`, `Avx2 (W8)`, `Neon`, and `Wasm128`. |
| **D2 — Worker Parity** | 0-bit diff across every integer worker count `1..=16` (covering cutoffs, tails, overflow, multi-manifold). |
| **D3 — Nested Replay** | 16-slot `RollbackRing`, 10,000 ticks, late inputs every 3..17 ticks with 1..8 tick nested rewinds matching oracle. |
| **D4 — GGPO Byte Budget** | 4,900 boxes (90% sleep): Tier-1 copy `<= 750,000 B/slot`, 16-slot ring `<= 12 MB`. |
| **D5 — GGPO Latency** | D4 `capture p99 <= 0.5 ms`, `restore p99 <= 0.5 ms`, `restore + 8 steps + 8 captures p99 <= 12 ms`. |
| **D6 — Cold-State Slope** | Fixed 200 awake, `5k -> 50k` sleeping: per-slot copy delta `<= 16 KiB`, O(1) Tier-0 capture. |
| **D7 — Zero Steady-State Alloc** | `1,000` steady ticks (`Inline` & resident 8T): `alloc == 0`, `realloc == 0` on `step/capture/restore/queries`. |
| **D8 — Lifecycle Zero-Alloc** | First entry into Slab2/4/8, alternating snapshot limits, repeated sleep/wake, slab promotions/demotions, contact churn, and ring wrap inside reserved capacity: 0 allocs; over-capacity returns typed `PhysicsError`. |
| **D9 — `World3dF64` Dual Islands** | Two islands 50 km apart at `+-1e8 m` moving `1 mm/tick` for 600 ticks: drift `<= 0.1 mm`, local contact matches origin. |
| **D10 — Far Chunk Raycast** | 50 km ray distinguishing `1 mm`-spaced surfaces across `>= 200` chunks (incl. negative coords & ties): error `<= 0.25 mm`. |
| **D11 — Miri Soundness** | `cargo +nightly miri` passes mini-step solver, duplicate-index rejection, static dummy lanes, and concurrent batch scatter. |
