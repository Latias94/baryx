# Baryx Architecture Overview

`baryx` is a pure-Rust 2D and 3D rigid-body physics engine. Its `#![no_std] + alloc` physics
libraries combine wide-SIMD TGS Soft solving, bit-exact determinism across supported platforms
and worker counts, and copy-on-write (CoW) rollback snapshots without requiring an ECS.

## 1. Workspace Dependency DAG

`baryx` shares dimension-agnostic world orchestration without dimension-switching macros or
hot-loop virtual dispatch. The 11-crate workspace keeps its 2D and 3D engines independent, so
either can ship without the other. Dependency depth is measured from `verim`.

| Depth | Crate | Ownership and dependencies |
| ---: | --- | --- |
| 0 | `verim` | Allocation-free deterministic math, `verim::simd::Simd` backends, FP guard, and quantization with zero mandatory dependencies. |
| 1 | `baryx-foundation` | Shared BVHs, paged CoW storage, IDs, and state digests. Re-exports `verim` math and declares `#![forbid(unsafe_code)]`. |
| 2 | `baryx-core` | Dimension-agnostic orchestration, constraint graph, scheduling, and rollback on top of foundation. |
| 2 | `baryx-geom2d`, `baryx-geom3d` | Independent shapes, narrowphase, and static queries on top of foundation. |
| 3 | `baryx-2d`, `baryx-3d` | World APIs, TGS Soft solver, and CCD. Each depends on foundation, core, and its own geometry crate. |
| 4 | `baryx-character` | Composable kinematic controller for either engine, selected by Cargo features. |
| 4 | `baryx-vehicle`, `baryx-ragdoll` | Optional 3D vehicle suspension, ragdoll, and active pose extensions. |
| 5 | `baryx` | Thin facade for core, foundation, and feature-selected engines and extensions. |

Auxiliary excluded workspaces live outside the root `Cargo.lock`:
- `tools/solver-lab/`: stripped single-threaded scalar sandbox for rapid TGS Soft, joint, and
  articulation prototyping against analytical oracles and `Joint Grid`.
- `bench/`: isolated head-to-head cross-engine benchmark arena with mandatory stability gates.

## 2. Core Ownership & Data Flow

1. **Unified Handle & Three-Tier Body/Shape Storage (`ADR-0004`, `ADR-0011`)**:
   - Opaque `BodyId(u32 index, u32 gen)` indexes `PagedCowVec<BodySlot, 256>` (16 B/slot = 4 KB
     page, backed by a shared versioned directory root and pre-allocated CoW page pool).
   - Shapes split into three layers: Tier-0 immutable Geometry Assets (`Arc`), mutable Shape
     Instances with independent generations, and versioned Runtime Proxies (`ADR-0011`).
   - `SolverSets` separates `fixed_sets[3]` (`Static`, `Disabled`, `Awake`) from immutable
     `Arc<SleepingSetSlab>` islands. Static contact/joint edge heads live in Tier-1 side-tables so
     Tier-0 static storage stays 100% read-only during `step()`.
   - Hot awake velocity/delta state lives in cache-line-aligned AoS `BodyState` (32 B in 2D, 64 B
     in 3D) transposed in registers to/from W4/W8 SIMD lanes; static and sleeping bodies allocate
     zero `BodyState` memory.
   - `1 Body : N Shapes` topology attaches shapes with independent materials, sensors, and 32-bit
     bilateral collision masks while caching `encoded_body_sim_idx` directly on contacts for zero
     solver indirection.
2. **Two-Level Static + Dynamic `Bvh4` Broadphase & Epoch Queries (`ADR-0005`, `ADR-0009`..`0011`)**:
   - 128 B 4-wide SoA `Bvh4` nodes hold `memberships: [u32; 4]` (3D gates cold `node_filters` via
     `ALL_FILTERS_OPEN`; 2D stores both `memberships` and `filters` inline).
   - Static terrain uses a tiny CoW TLAS over immutable chunk-local `f32` `Arc<StaticChunkBlob>`
     BLAS blobs built off-thread, committed in deterministic `(tick, chunk_key, revision)` order,
     and queried with `f64` chunk-entry ray rebasing in `World3dF64`.
   - Dynamic/kinematic trees maintain persistent fat-AABB proxies and incremental refit/reinsert
     backed by epoch-coherent `Committed` vs `Synced` `QueryView`s (`ADR-0009`), powering shared
     `cast_shape` / `cast_shape_nonlinear` / `collide_shape` primitives (`ADR-0010`).
3. **Narrowphase, Ghost-Free Meshes & Tiered CCD (`ADR-0006`, `ADR-0010`, `ADR-0011`)**:
   - 2D uses analytic/SAT + 2-point clipping + `ChainSegment` ghost cones.
   - 3D uses Box3D-derived zero-EPA wide-SIMD SAT for hulls with `(V, F, E) <= 128` (plus a fast
     scalar/analytic path for 12-edge `Box–Box`), Shrunken-Core GJK + bounded safe EPA for smooth
     primitives, `LargeConvexHull`, and `CustomConvexShape`, plus versioned `CookedMeshBlob`
     quantized `edge_angles` (with 1-ring chunk ghost halos, `ScaledShape` mirror winding flips,
     and moving-body `InternalEdgeRemovingCollector`).
4. **32-Color TGS Soft Solver, `SolverOwner` & Pull `StepSession` (`ADR-0007`, `ADR-0009`, `ADR-0013`, `ADR-0014`)**:
   - Transposed per-owner `u32` mask over `SolverOwner::{Rigid, Articulation}` executes strict
     ground-last order (`Dynamic(0..23) -> DynamicOverflow -> Static(24..30) -> StaticOverflow`)
     with width-invariant inline serial cutoff for sparse high colors and pair-grouped multi-manifold
     `Inline1 / Slab2 / Slab4 / Slab8` buckets.
   - 3D numerics enforce scale-invariant inertia inversion, rank-aware energy-bounded 4-point
     restitution, trace-normalized gyroscopic torque, and Duff (2017) branchless tangent bases.
   - `DisjointBodyStates` downgrades `&mut [BodyState]` to `&[UnsafeCell<BodyState>]` before
     spawning workers, validates each color once per step into a `VerifiedBatchView`, performs
     raw-pointer-only gather/scatter, and routes static/kinematic dummy lanes to thread-local scratch.
   - Pull-model `StepSession` + completion-gated `StageSync` (with per-work-unit
     `DeterministicFpGuard`) drives both resident native pools and async WASM `Atomics.waitAsync`.
5. **Two-Tier CoW Rollback, Hooks, Streaming & Extension Seams (`ADR-0008`, `ADR-0012`, `ADR-0013`, `ADR-0014`)**:
   - Pre-allocated Tier-1 POD snapshot rings (`RollbackRing` with cursor rewind) share O(1) Tier-0
     versioned directory roots, `Arc<StaticChunkBlob>`s, and `Arc<SleepingSetSlab>` islands with
     zero steady-state allocations.
   - `World3d` (`Vec3`) and `World3dF64` (`DVec3`) share one sealed `WorldPos3` core with 100% API
     parity; `f32` worlds additionally support in-place `shift_origin`.
   - Extension seams include `CustomConvexShape`, ordered `UserConstraint` rows, versioned
     `WorldExtension` hooks, and `PhysicsHooks` with persistent `OneWaySurface` passage latches.
     The extension crates provide `CharacterVirtual`, wheeled `Vehicle`, and pooled `RagdollAsset3d`
     with optional Featherstone `ArticulatedSolverTree` support.

## 3. Verification

- **Determinism**: in-process differential tests on available backends, native CI on Windows,
  Linux, and macOS, and WebAssembly build checks. Simulation invariance covers 1–16 workers,
  with six `DeterminismLog` checkpoints for locating divergence.
- **Physics Oracles & Fuzzing**: conservation laws, 3D Dzhanibekov precession, Coulomb cone,
  `Joint Grid` pass/fail gate, `250:1..3000:1` thin-wall suite, stateful lifecycle + rollback
  fuzzing, and degenerate artist-geometry torture tests.
- **Soundness & Perf Hygiene**: `cargo miri` on unsafe primitives and mini-step harnesses,
  counting-allocator steady-state 0-alloc gate, `ci/check_boundaries.py`, `clippy.toml`,
  `deny.toml`, and stability-gated `ms * active_cores` benchmarks in `bench/`.
