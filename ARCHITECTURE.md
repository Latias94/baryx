# Baryx Architecture Overview

`baryx` is a pure-Rust 2D and 3D rigid-body and soft-body physics engine. Its `#![no_std] + alloc`
physics libraries combine wide-SIMD TGS Soft solving, bit-exact determinism across supported
platforms and worker counts, copy-on-write (CoW) rollback snapshots, and canonical binary world
persistence without requiring an ECS.

## 1. Workspace Dependency DAG

`baryx` shares dimension-agnostic world orchestration without dimension-switching macros or
hot-loop virtual dispatch. The 13-crate workspace keeps its 2D and 3D engines independent, so
either can ship without the other. Dependency depth is measured from `verim`.

| Depth | Crate | Ownership and dependencies |
| ---: | --- | --- |
| 0 | `verim` | Allocation-free deterministic `f32`/`f64` math, `verim::simd::Simd` backends, FP guard, and quaternion/dyadic-`i64` quantization with zero mandatory dependencies. |
| 1 | `baryx-foundation` | Shared BVHs, paged CoW storage, IDs, and state digests. Re-exports `verim` math and declares `#![forbid(unsafe_code)]`. |
| 2 | `baryx-core` | Dimension-agnostic orchestration, constraint graph, scheduling, rollback, reconcile policies, and `BARYXWLD` v1 binary framing on top of foundation. |
| 2 | `baryx-geom2d`, `baryx-geom3d` | Independent shapes, narrowphase, QBVH4/voxel/heightfield/plane geometry, and static queries on top of foundation. |
| 3 | `baryx-2d`, `baryx-3d` | World APIs, wide-SIMD TGS Soft contact & joint solvers, CCD, buoyancy, and binary world codecs. Each depends on foundation, core, and its own geometry crate. |
| 3 | `baryx-vhacd` | Deterministic pure-Rust offline approximate convex decomposition on top of foundation and `baryx-geom3d`. |
| 4 | `baryx-character` | Composable kinematic controller for either engine, selected by Cargo features. |
| 4 | `baryx-vehicle`, `baryx-ragdoll` | Optional 3D wheeled/motorcycle/tracked vehicle suspension, ragdoll, and active pose extensions. |
| 4 | `baryx-softbody` | Optional deterministic XPBD cloth and volumetric tetrahedral soft bodies with two-way rigid coupling. |
| 5 | `baryx` | Thin facade for core, foundation, and feature-selected engines and extensions. |

Auxiliary excluded workspaces live outside the root `Cargo.lock`:
- `tools/solver-lab/`: stripped single-threaded scalar sandbox for rapid TGS Soft, joint, and
  articulation prototyping against analytical oracles and `Joint Grid`.
- `bench/`: isolated stability-gated core (`B1–B12`, `D1–D11`), extension (`E1–E10`), and
  cross-engine (`bench/compare`) benchmark arena.

## 2. Core Ownership & Data Flow

1. **Unified Handle & Three-Tier Body/Shape Storage (`ADR-0004`, `ADR-0011`, `ADR-0016`)**:
   - Opaque `BodyId(u32 index, u32 gen)` indexes `PagedCowVec<BodySlot, 256>` (16 B/slot = 4 KB
     page, backed by a shared versioned directory root and pre-allocated CoW page pool).
   - Shapes split into three layers: Tier-0 immutable Geometry Assets (`Arc`), mutable Shape
     Instances with independent generations, and versioned Runtime Proxies (`ADR-0011`).
     `MutableCompoundShape3d` adds incremental `CompoundChildId` editing with zero-alloc rollback,
     and `HalfSpace3d` infinite planes live in a dedicated registry outside finite BVH4 bounds
     (`ADR-0016`).
   - `SolverSets` separates `fixed_sets[3]` (`Static`, `Disabled`, `Awake`) from immutable
     `Arc<SleepingSetSlab>` islands. Static contact/joint edge heads live in Tier-1 side-tables so
     Tier-0 static storage stays 100% read-only during `step()`.
   - Hot awake velocity/delta state lives in cache-line-aligned AoS `BodyState` (32 B in 2D, 64 B
     in 3D) transposed in registers to/from W4/W8 SIMD lanes; static and sleeping bodies allocate
     zero `BodyState` memory.
2. **Two-Level Static + Dynamic `Bvh4` Broadphase & Epoch Queries (`ADR-0005`, `ADR-0009`..`0011`, `ADR-0015`)**:
   - 128 B 4-wide SoA `Bvh4` nodes hold `memberships: [u32; 4]` (3D gates cold `node_filters` via
     `ALL_FILTERS_OPEN`; 2D stores both `memberships` and `filters` inline).
   - Static terrain uses a tiny CoW TLAS over immutable chunk-local `f32` `Arc<StaticChunkBlob>`
     BLAS blobs built off-thread, committed in deterministic `(tick, chunk_key, revision)` order,
     and queried with `f64` chunk-entry ray rebasing in `World3dF64` (including unified
     `cast_ray_f64_all_targets` / `cast_shape_all_targets` across rigid bodies and articulations).
   - Dynamic/kinematic trees maintain persistent fat-AABB proxies and incremental refit/reinsert
     backed by epoch-coherent `Committed` vs `Synced` `QueryView`s (`ADR-0009`), powering shared
     `cast_shape` / `cast_shape_nonlinear` / `collide_shape` primitives (`ADR-0010`).
3. **Narrowphase, Ghost-Free Meshes, VHACD & Penetration-Budget CCD (`ADR-0006`, `ADR-0010`, `ADR-0011`, `ADR-0016`, `ADR-0018`)**:
   - 2D uses analytic/SAT + 2-point clipping + `ChainSegment` ghost cones.
   - 3D uses Box3D-derived zero-EPA wide-SIMD SAT for hulls with `(V, F, E) <= 128` (plus fast
     analytic Box-Box, dedicated Box-Triangle SAT with `f64` cancellation fallback, and analytic
     `TaperedCapsule3d` / `HalfSpace3d`), Shrunken-Core GJK + bounded safe EPA for smooth primitives
     and `CustomConvexShape`, plus 64 B quantized QBVH4 `CookedMeshBlob` with 4-triangle SIMD
     prefilter, quantized `edge_angles` (1-ring chunk ghost halos, `ScaledShape::from_baked` mirror
     winding flips, `InternalEdgeRemovingCollector`), native `VoxelGrid3d`, and offline `baryx-vhacd`.
   - 2D and 3D continuous collision detection share a penetration-budget contract across static,
     kinematic, and dynamic targets with conservative skin-carry re-sweeps.
4. **32-Color TGS Soft Solver, 8-Wide 2D/3D Joints & Pull `StepSession` (`ADR-0007`, `ADR-0009`, `ADR-0013`, `ADR-0014`, `ADR-0016`)**:
   - Transposed per-owner `u32` mask over `SolverOwner::{Rigid, Articulation}` executes strict
     ground-last order (`Dynamic(0..23) -> DynamicOverflow -> Static(24..30) -> StaticOverflow`)
     with width-invariant inline serial cutoff, small-island grouping, and pair-grouped
     multi-manifold `Inline1 / Slab2 / Slab4 / Slab8` buckets.
   - Both `baryx-2d` and `baryx-3d` run 8-wide SIMD contact and rigid joint kernels (`W8 == W4 ==
     Scalar4`), with built-in breakable joints (`JointBrokenEvent`), mechanical `Gear` /
     `RackAndPinion` / `Pulley` couplings, deterministic submerged-volume buoyancy, scale-invariant
     inertia inversion, energy-bounded 4-point restitution, trace-normalized gyroscopic torque, and
     Duff (2017) branchless tangent bases.
   - `DisjointBodyStates` downgrades `&mut [BodyState]` to `&[UnsafeCell<BodyState>]` before
     spawning workers, validates each color once per step into a `VerifiedBatchView`, performs
     raw-pointer-only gather/scatter, and routes static/kinematic dummy lanes to thread-local scratch.
5. **CoW Rollback, `BARYXWLD` v1 Persistence, Netcode Reconcile & Extensions (`ADR-0008`, `ADR-0012`..`0015`, `ADR-0017`)**:
   - Pre-allocated Tier-1 POD snapshot rings (`RollbackRing` + explicit `recycle_snapshot`) share
     O(1) Tier-0 versioned directory roots, `Arc<StaticChunkBlob>`s, and `Arc<SleepingSetSlab>`s
     with zero steady-state allocations.
   - Canonical `BARYXWLD` v1 `encode_binary` / `decode_binary` persists full 2D/3D (`f32` and `f64`)
     worlds, extensions, and registered `UserConstraint`s with bounded fallible decoding and 0-bit
     forked replay parity. Non-destructive `reconcile_body_state` and `BodyChangeFlags` serve
     authoritative netcode reconciliation.
   - `World3d` (`Vec3`) and `World3dF64` (`DVec3`) share one sealed `WorldPos3` core with 100% API
     parity; both 2D and 3D worlds support uniform relative `shift_origin(delta)`.
   - Extension crates provide `CharacterVirtual2d`/`3d`, wheeled/motorcycle/tracked `baryx-vehicle`,
     pooled/articulated `baryx-ragdoll`, and two-way coupled XPBD `baryx-softbody`.

## 3. Verification

- **Determinism**: in-process differential tests across `Scalar4`/`Sse2`/`Avx2`/`Neon`/`Wasm128`,
  native CI on Windows, Linux, and macOS, cross-host `parity_v1` BLAKE3 matching (x86-64 AVX2 vs
  Apple Silicon ARM64 NEON), 1–16 worker invariance, and 12-scene WASM exact-replay smoke tests.
- **Physics Oracles & Fuzzing**: conservation laws, 3D Dzhanibekov precession, Coulomb cone,
  `Joint Grid` pass/fail gate, `250:1..3000:1` thin-wall & rolling/tumbler invariant probes,
  stateful lifecycle + rollback + binary codec fuzzing, and degenerate artist-geometry torture tests.
- **Soundness & Perf Hygiene**: `cargo miri` on unsafe primitives (`verim` & `baryx-core`),
  counting-allocator steady-state 0-alloc gates (`D7`/`D8`, `E1–E8`), `ci/check_boundaries.py`,
  `clippy.toml`, `deny.toml`, and stability-gated cross-engine & extension benchmarks in `bench/`.
