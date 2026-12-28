# Baryx Benchmark & Verification Gate Contract

This workspace hosts head-to-head stability-gated benchmarks and zero-allocation / rollback /
determinism verification suites (isolated from the root `Cargo.lock`).

## Cross-Engine Comparisons

[Compare](compare/README.md) is a separate workspace for Verim vs. glam, nalgebra, and simba
(including `--features simba-deterministic` for `libm_force` deterministic transcendentals and
5-backend `f64` SIMD geometry timings), and Baryx vs. Rapier with optional PhysX. The native
harness adds Jolt, Box3D, and Box2D v3 using the same physics fixtures and stability gates. These
shorter comparisons do not replace B1–B12.

From the repository root, set `CARGO_TARGET_DIR` to a scratch directory outside the checkout:

```powershell
cargo run --locked --release --manifest-path bench/compare/Cargo.toml --bin verim-bench
cargo run --locked --release --manifest-path bench/compare/Cargo.toml --bin verim-bench --features simba-deterministic -- --mode batch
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

## Extension & v0.4 Stability-Gated Benchmarks (`--suite extensions`)

Run `cargo run --locked --release --manifest-path bench/Cargo.toml -- --suite extensions [--scale quick|full] [--extension ID ...] [--json]`.
Every simulation workload enforces steady-state zero heap allocations (`peak_calls == 0`, except offline cooking/codec workloads `E9`, `E10`, and `V1`) and physical stability bounds before timing numbers qualify.

| ID | Workload | Stability & Quality Gate |
| --- | --- | --- |
| **E1** | `CharacterVirtual3d` Crowd (stairs, ramp, moving platform) | Stair climb `> 0.45 m`, ramp rise `> 0.15 m`, penetration `< 10 mm`, platform drift `< 25 mm`, `0` steady-state allocs. |
| **E2** | Mixed Vehicle Fleet (wheeled + motorcycle + tracked on heightfield) | Every vehicle grounded & loaded during measured frames (`>= 1` loaded wheel per vehicle), forward travel `> 0.5 m` & speed `> 0.5 m/s` per vehicle, upright `> 0.8`, bounded slip/load/KE, `0` steady-state allocs. |
| **E3** | `RagdollPool3d` Dynamic + ActiveDrive Humanoids | Anchor error `< 50 mm`, active elbow tracks target vs passive fall, `0` steady-state allocs. |
| **E4** | XPBD Cloth Sheets under Wind | Max edge strain `< 5%`, bounded dihedral bend, visible wind sway, `0` steady-state allocs. |
| **E5** | Volumetric Tetrahedral Soft Bodies | Volume drift `< 2%`, `0` inverted tets, rebound `> 0.5 m/s`, `0` steady-state allocs. |
| **E6** | Two-Way Rigid-Soft Coupling + Rollback | Rebound/impulse/deflection verified, penetration `< 30 mm`, `0` replay mismatches, `0` allocs. |
| **E7** | Multi-Shape 3D Buoyancy & Fluid Drag | Draft error `< 2%`, zero passive drag energy gain, `0` steady-state allocs. |
| **E8** | Multi-Span Breakable Bridge + Rollback | Compressive impact precedes breaks, deterministic replay tick & events, `0` steady-state allocs. |
| **E9** | Offline `baryx-vhacd` Voxel Decomposition | `>= 90%` concavity reduction across corpus, bit-identical repeated cooks. |
| **E10** | `BARYXWLD` Binary State Codec & Forked Replay | `0` re-encode diff bytes, `0` replay mismatches after decode, positive MiB/s throughput. |
| **E11** | Anime Hair & Multi-Layer Pleated Skirt (`soft::anime_secondary_motion`) | `LocalSpaceConfig3d` sprint + spin + high kick, `TaperedCapsule` body proxies, 2-layer `cloth_anisotropic` + `VertexWeightMap3d` multilayer self-collision, Cosserat twin-tails (`gravity_preload_factor` + active `AngleLimit3d`): body penetration `<= 2 mm`, strict outer-over-inner skirt layer separation (`min_layer_sep_m > 0`, `0` cross-layer penetrations), strand stretch `< 2%`, active `AngleLimit3d` engagement with bounded angle violation (`<= 0.03 rad`), `0` replay mismatches, `0` steady-state allocs. |
| **E12** | Vehicle v0.4 Pacejka / Aero / ABS + Heavy-on-Light Rubble (`controllers::vehicle_v04`) | `PacejkaTireParams`, `AeroSettings` (downforce load delta `> 1,500 N` at speed), mixed-grip braking pulse triggering `AbsTcsEscAssist`, `load_sensitivity`/`pneumatic_trail`, `rubble_mass_ratio_threshold` over dynamic rubble: per-vehicle rubble contact (`>= 1`) and ABS activation (`>= 1`), upright (`> 0.85`), no chassis sink (`y in (0.35, 1.35)`), finite wheels, `0` replay mismatches, `0` steady-state allocs. |
| **E13** | Active `PhysicsControl` Ragdoll + RNEA Gravity Comp + Multibody IK (`controllers::active_ragdoll_v04`) | Humanoid `ArticulatedRagdoll3d` + `PhysicsControlSettings3d` (World-Space + Parent-Space PD + native RNEA `gravity_compensation` / `feedforward_tau`) + two-handed `ClosedLoopJoint3d` + fixed 3-link arm sag `< 1 mm` + alternating multi-pose `solve_ik_target` (`min_ik_iterations >= 1`, `min_ik_delta_norm > 0.05`, error `< 1 mm`, bit-exact replay), pivot sep `< 20 mm`, `0` replay mismatches, `0` steady-state allocs. |
| **E14** | Reelback Deep Rollback Ring (`rigid::deep_rollback`) | `World3d` with `reserve_rollback_capacity(..., 36)` retaining `>= 36` observed distinct-tick live `World3dSnapshot` slots BEFORE CoW sleep/wake mutation + `step()` and recycling oldest only afterwards, verifying per-tick `ExactInternal` digests across every replayed tick and positive sleep AND wake events inside the measured window, with all cycle snapshot/step/restore ops inside the allocation meter: `0` `CapacityExceeded`, `0` replay mismatches, `0` steady-state allocs. |
| **E15** | Core v0.4 Rigid / Joint / Explosion Showcase (`rigid::core_v04_showcase`) | 3D 5-ball Newton's cradle (`enable_restitution_propagation`, transfer `>= 90%`), `PathConstraintPathHermite3d` coaster (`< 5 mm` error, along-path progress `>= 0.5 m` Quick / `>= 1.0 m` Full), `TaperedCylinder3d` + `OffsetCenterOfMassShape3d` roly-poly recovery (`up.y > 0.95`), occluded `explode_3d` (verified bit-identical on velocities and post-blast digest from the pre-explosion snapshot during the setup phase before the zero-alloc stepped replay loop), and 2D `WheelJoint2d` + `Chain2d` hill climb: `0` replay mismatches, `0` steady-state allocs in the stepped replay loop. |
| **V1** | `baryx-vhacd` `MeshCut` vs `Voxel` Quality & Through-Hole Gate (`vhacd::meshcut_quality_gate`) | Hollow torus + doorway arch corpus: `FastSimdSat` tier (`V, F, E <= 128`), `0` false ray hits through holes, `14/14` solid probe hits across BOTH `MeshCut` and `Voxel` (left/right arch pillars, arch lintel, and 4 torus azimuths per mode), volume retention `>= 0.85` with tight absolute bloat caps (`MeshCut <= 1.09`, `Voxel <= 1.12`, arch exact within `1%` — after volume-minimizing outer half-space clipping improved both modes from `1.084`/`1.117` to `1.074` at 11 hulls and `1.052` at 16 hulls), and byte-exact `CookedCompoundBlob` decode + re-encode roundtrip verifying all persisted metadata and per-hull radius/topology/mass. |

## Cross-Engine Differential Oracle (`--diff-oracle`)

`physics-compare --diff-oracle` runs deterministic SplitMix64-seeded randomized 3D and 2D physics
scenes comparing Baryx against independent reference engines:

- **Built-in (always compiled)**: `rapier3d` 0.36.1 (3D) and `rapier2d` 0.36.1 (2D).
- **Optional native workers** (`--jolt-bin` / `--box2d-bin` or `BARYX_JOLT_BENCH` / `BARYX_BOX2D_BENCH`):
  `jolt_bench --diff-worker` (JoltPhysics 5.7.0, 3D) and `box2d_bench --diff-worker` (Box2D 3.3.0, 2D).

Each seed exercises four categories per dimension:

1. **Drop & Bounce** (`Box`, `Sphere`/`Circle`, `Capsule`, `Cylinder` 3D, `ConvexHull` 3D / `ConvexPolygon` 2D):
   randomized mass ratios (`1:1`–`100:1`), friction (`0.0`–`1.0`), restitution (`0.0`–`0.8`), poses, and velocities over 180 ticks.
2. **Inclined Ramp Friction**: randomized slope angles (`5°`–`45°`) and shared friction coefficients (`0.05`–`1.0`),
   plus rolling circle parity in 2D.
3. **Stack / Pyramid Stability & Sleep**: multi-layer stacks and pyramids checking penetration, COM envelope, and sleep convergence.
4. **Spatial Query Parity**: 100 randomized queries per seed (`Raycast` + `CapsuleSweep` in 3D against boxes/spheres/capsules/trimesh;
   `Raycast` + `CircleSweep` in 2D against boxes/circles/capsules/polygons), verifying hit/miss agreement and `t` tolerance.

```powershell
cargo run --locked --release --manifest-path bench/compare/Cargo.toml --bin physics-compare -- `
  --diff-oracle --seeds 16 --dim both --shrink
# Also include native Jolt (3D) and Box2D v3 (2D) when built in $nativeBuild:
cargo run --locked --release --manifest-path bench/compare/Cargo.toml --bin physics-compare -- `
  --diff-oracle --seeds 16 --dim both --ref all --shrink `
  --jolt-bin "$nativeBuild/Release/jolt_bench.exe" `
  --box2d-bin "$nativeBuild/Release/box2d_bench.exe"
```

When `--shrink` is enabled and any seed diverges beyond physical envelopes, an automatic
delta-debugging (`ddmin`) shrinker minimizes the tick horizon and body/query set to emit a minimal
reproducible JSON descriptor and copy-ready Rust snippet.

## Long-Horizon Multi-Minute Soak Gate (`--gate soak20k`)

`baryx-bench --gate soak20k [--soak-ticks N]` (default `20,000` ticks = 5.5+ minutes at 60 Hz;
fast smoke mode `--soak-ticks 1500` or automated test `1,200` ticks) runs a continuous open-world
stress loop across `World3d` and `World2d` simultaneously:

- Continuous dynamic body spawn and destroy churn (`Box`, `Sphere`/`Circle`, `Capsule`, `Cylinder`/`ConvexPolygon`);
- Streaming static `TriMesh` chunk mount and unmount (`World3d`);
- Periodic `shift_origin` floating-origin rebasing;
- Settled 3D and 2D sleeping stacks alongside active `VehicleController3d`, `CharacterVirtual3d`,
  `RagdollPool3d`, and `SoftBodyController3d` controllers interacting with dynamic props;
- Periodic `capture_snapshot` / `restore_snapshot` rollback cycles verified bit-exact via BLAKE3 digests.

Comparing the early window (`[20%..40%]`) against the late window (`[80%..100%]`), the gate asserts
four flat drift curves:

1. **Steady-State Allocations (`CountingSystem`)**: strictly `0` allocations and `0` reallocations
   during pure step / snapshot / restore / raycast audit bursts after warmup.
2. **Broadphase / Query Latency Stability**: fixed 1,000-raycast batches show no monotonic BVH
   degradation (`late_median <= 2.0 * early_median` for both 3D and 2D).
3. **Memory / Slot / Contact-Table Watermarks**: live body counts, peak recycled `BodyId` slot
   indices, and Tier-1 snapshot payload bytes remain strictly bounded across churn.
4. **Sleeper Stability**: settled 3D and 2D stacks exhibit `< 1 mm` logical drift across repeated
   origin shifts and `0` spurious wake oscillations.

```powershell
cargo run --locked --release --manifest-path bench/Cargo.toml --bin baryx-bench -- `
  --gate soak20k --soak-ticks 1500
# Full 20,000-tick (~5.5 min sim time) open-world soak:
cargo run --locked --release --manifest-path bench/Cargo.toml --bin baryx-bench -- --gate soak20k
```
