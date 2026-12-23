# Baryx Architecture Overview

`baryx` is a pure-Rust (Edition 2024, `#![no_std] + alloc` core) 2D and 3D rigid-body physics
engine combining open-world broadphase scalability, wide-SIMD TGS Soft solving, always-on
cross-platform & cross-thread bit-exact determinism (`Windows x86_64`, `Linux x86_64`,
`macOS aarch64`, `wasm32`), sub-millisecond copy-on-write (CoW) rollback snapshots, and
ECS-agnostic component modularity.

## 1. Six-Crate Split-Orchestration DAG

`baryx` shares dimension-agnostic world orchestration without `#[cfg(dim2/dim3)]` macro mirrors or
hot-loop virtual dispatch. Both `baryx-2d` and `baryx-3d` compile in parallel, coexist cleanly in
the same binary, and stay strictly isolated in shipping 2D-only or 3D-only builds (max depth = 3).

```text
                       baryx-foundation (#![no_std] + alloc)
               Route-A POD math, SimdBackend (5 targets), Cephes trig,
               DeterministicFpGuard, 128B Bvh4, PagedCowVec, IdPool,
               CanonicalHasher (BLAKE3), DeterminismLog
                      /                  |                  \
                     v                   v                   v
          baryx-geom2d               baryx-core          baryx-geom3d
        (#![no_std]+alloc)       (#![no_std]+alloc)    (#![no_std]+alloc)
        Stateless 2D shapes,     WorldCore<D>,         Stateless 3D shapes,
        ChainSegment, SAT/GJK,   SolverSets, Intrusive Hull(V/F/E<=128),
        StaticScene2d,           IslandGraph, 32-color TriMesh+edge_angles,
        SolvePlanes2,            ConstraintGraph,      ScaledShape,
        CookedAsset2d            DisjointBodyStates,   StaticScene3d,
                |                TaskScheduler,        SolvePlanes3,
                |                Two-Tier CoW Ring,    CookedAsset3d
                |                shift_origin, Seams         |
                +----------->    /        \    <-------------+
                                v          v
                           baryx-2d      baryx-3d
                        World2d(+F64)  World3d(+F64)
                        Wide4/8 TGS    Wide4/8 TGS
                        CCD + opt-in   CCD + opt-in
                        gameplay mods  gameplay mods
                                \          /
                                 v        v
                              baryx (thin facade)
```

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
2. **Two-Level Static + Mode-A Dynamic `Bvh4` Broadphase & Epoch Queries (`ADR-0005`, `ADR-0009`..`0011`)**:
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
   - Modular seams keep core lean while unlocking AAA workflows: standalone `baryx-geom*`,
     `CustomConvexShape`, 7-stage `UserConstraint` rows, versioned `WorldExtension` hooks, 3-tier
     `PhysicsHooks` + persistent `OneWaySurface` passage latches, `CharacterVirtual`, wheeled/tracked
     `Vehicle`, `SET_DISABLED`-pooled `RagdollAsset3d`, and Phase-3 Featherstone `ArticulatedSolverTree`.

## 3. Verification & Quality Citadel

All invariants are gated mechanically rather than by convention:
- **Determinism**: in-process `Avx2 == Sse2 == Scalar4` differential tests, 4-target CI matrix
  (`Windows x64`, `Linux x64`, `macOS aarch64`, `wasm32`), `1T..16T` invariance, and 6-stage
  `DeterminismLog` bit-divergence bisection.
- **Physics Oracles & Fuzzing**: conservation laws, 3D Dzhanibekov precession, Coulomb cone,
  `Joint Grid` pass/fail gate, `250:1..3000:1` thin-wall suite, stateful lifecycle + rollback
  fuzzing, and degenerate artist-geometry torture tests.
- **Soundness & Perf Hygiene**: `cargo miri` on unsafe primitives and mini-step harnesses,
  counting-allocator steady-state 0-alloc gate, `ci/check_boundaries.py`, `clippy.toml`,
  `deny.toml`, and stability-gated `ms * active_cores` benchmarks in `bench/`.
