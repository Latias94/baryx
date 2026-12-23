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

1. **Unified Handle & Three-Tier Body Storage (`ADR-0004`)**:
   - Opaque `BodyId(u32 index, u32 gen)` indexes `PagedCowVec<BodySlot, 256>` (16 B/slot = 4 KB
     page, mutated only on lifecycle / sleep / `set_body_type` transitions).
   - `SolverSets` separates `fixed_sets[3]` (`Static`, `Disabled`, `Awake`) from immutable
     `Arc<SleepingSetSlab>` islands. Static contact/joint edge heads live in Tier-1 side-tables so
     Tier-0 static storage stays 100% read-only during `step()`.
   - Hot awake velocity/delta state lives in cache-line-aligned AoS `BodyState` (32 B in 2D, 64 B
     in 3D) transposed in registers to/from W4/W8 SIMD lanes; static and sleeping bodies allocate
     zero `BodyState` memory.
   - `1 Body : N Shapes` topology attaches shapes with independent materials, sensors, and 32-bit
     bilateral collision masks while caching `encoded_body_sim_idx` directly on contacts for zero
     solver indirection.
2. **Two-Level Static + Mode-A Dynamic `Bvh4` Broadphase (`ADR-0005`)**:
   - 128 B 4-wide SoA `Bvh4` nodes hold `memberships: [u32; 4]` (3D gates cold `node_filters` via
     `ALL_FILTERS_OPEN`; 2D stores both `memberships` and `filters` inline).
   - Static terrain uses a tiny CoW TLAS over immutable chunk-local `f32` `Arc<StaticChunkBvh4>`
     BLAS blobs built off-thread and anchored to global discrete `f64` chunk origins.
   - Dynamic/kinematic trees use Mode-A double-buffered immutable `front` snapshots (lock-free
     `&World` queries with non-atomic aligned SIMD loads) and mutable `back` buffers with adaptive
     DFS refit vs parallel median/Morton full rebuild.
3. **Narrowphase, Ghost-Free Meshes & Tiered CCD (`ADR-0006`)**:
   - 2D uses analytic/SAT + 2-point clipping + `ChainSegment` ghost cones.
   - 3D uses Box3D-derived zero-EPA wide-SIMD SAT for hulls with `(V, F, E) <= 128` (plus a fast
     scalar/analytic path for 12-edge `Box–Box`), Shrunken-Core GJK + bounded safe EPA for smooth
     primitives, `LargeConvexHull`, and `CustomConvexShape`, plus quantized `edge_angles` (with
     non-manifold Jolt rule and 1-ring chunk ghost halos) and deterministic per-body
     `InternalEdgeRemovingCollector`.
4. **32-Color TGS Soft Solver & Miri-Clean Concurrency (`ADR-0007`)**:
   - Transposed per-body `u32` mask (`0..23` dynamic ascending, `24..30` static/kinematic
     descending so ground contacts solve last, `31` serial scalar overflow) with width-invariant
     inline serial cutoff for sparse high colors.
   - `DisjointBodyStates` downgrades `&mut [BodyState]` to `&[UnsafeCell<BodyState>]` before
     spawning workers, performs raw-pointer-only gather/scatter, and routes static/kinematic dummy
     lanes to thread-local scratch.
   - `TaskScheduler` + pull-model `StepSession` + completion-gated `StageSync` decouples execution
     from `rayon`, supporting inline/WASM, `rayon`, `bevy_tasks`, and future WASM `SharedArrayBuffer`
     workers.
5. **Two-Tier CoW Rollback, Origin Rebase & Extension Seams (`ADR-0008`)**:
   - Pre-allocated Tier-1 POD snapshot rings share immutable Tier-0 static chunks, `BodySlot` pages,
     and `Arc<SleepingSetSlab>` islands in $O(1)$ with zero steady-state allocations.
   - Native `shift_origin` / `shift_origin_filtered` shifts poses and BVH bounds in place without
     waking sleepers or invalidating warm-starts.
   - Seven modular seams keep core lean while unlocking AAA workflows: standalone `baryx-geom*`,
     `CustomConvexShape`, `UserConstraint` rows, `WorldExtension` rollback/origin/digest hooks,
     deterministic contact filters/sorted `EventSink` + built-in `latch_state`, pluggable
     `TaskScheduler`/`DebugRenderer`/`CookedAsset`, and the Phase-3 parallel $O(N)$
     `ArticulatedSolverTree` seam.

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
