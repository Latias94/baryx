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
| 0 | `verim` | Allocation-free deterministic `f32`/`f64` math (independent `verim-vX.Y.Z` cadence), optional zero-alloc `serde`, 5-backend `Simd` / `Simd64`, virtual 8-lane slice reducers & safe-domain slice maps, `_eps` overloads, `±qNaN` sign-escape guards, FP guard, and quaternion/dyadic-`i64` quantization with zero mandatory dependencies. |
| 1 | `baryx-foundation` | Unified 2D/3D DynamicBvh4 (`Bvh4Tree3d` + `VisitControl::{Continue, Clip, Stop}` ordered `visit_ray`/`visit_closest_point` visitors, `f64` slab fallback), paged CoW storage (`try_reserve_pages_only` + `try_reserve_directories`), generational IDs (`BodyId`/`ShapeId`/`JointId`/`CompoundChildId`), safe-default `BinaryLimits` / cumulative `BinaryBudget`, unified `BARYXDLT` / `BARYXREC` / `BARYXSTR` framing codecs, and BLAKE3 state digests. Re-exports `verim` math and declares `#![forbid(unsafe_code)]`. |
| 2 | `baryx-core` | Dimension-agnostic orchestration, 32-color constraint graph, single-owner `ResidentThreadPool` / zero-generic `SolverGang`, cache-packed `PersistentIslandGraph`, rollback, `CoefficientCombineRule`, `BuoyancyWakePolicy`, `UserConstraintId`, reconcile policies, and flat `SolverConfig` / `BARYXWLD` v1 records on top of foundation. |
| 2 | `baryx-geom2d`, `baryx-geom3d` | Independent shapes (`TaperedCylinder3d`, `OffsetCenterOfMassShape3d`, `EmptyShape3d`, `decompose_polygon_2d`), closed `ShapeSupport` narrowphase with unified `SupportingFace` clipper, shared twin-edge QuickHull, single quantized SAH BVH4 (`CookedTriMeshBlob` revision 2 direct $O(N)$ load), bounded dual-PGS plane solvers, flat 4-wide SIMD `MutableCompoundShape2d`/`3d`, $O(\text{dirty})$ voxel & heightfield edits, exact convex fracture bonds, world-free pure-geometry Suite 1–8 (`StaticScene2d`/`3d`, `PolylineBvh2d`, `TriangleMesh2d`, `TriangleBvh3d`, `try_project_point`, `shape_distance`, outline/triangulate/AABB export, `split_mesh_by_plane_3d`), and forwarded `verim/serde` math support on top of foundation. |
| 3 | `baryx-2d`, `baryx-3d` | Unified `World2dCore<P>` and `World3dCore<P>` (both backed by ADR-0004 `SolverSets`, `PagedCowVec`, `PersistentIslandGraph`, and `PersistentPairTable`), wide-SIMD TGS Soft contact & joint solvers (`Wheel`/`Filter`/`Mover`/`Pogo`, `PathConstraint3d`), Phase H parallel merge/finalize/graph/store, unified RAII pull-step (`WorldStep2d`/`WorldStep3d`), `World3dCore::{body_mobility_world, resolve_query_target, shape_sub_material_id, apply_paired_impulse}`, articulation-supporting `UserConstraint3d` rows, `explode`, buoyancy, RNEA/IK articulations, streaming, and flat `BARYXWLD` v1 binary codecs. Each depends on foundation, core, and its own geometry crate. |
| 3 | `baryx-vhacd` | Deterministic pure-Rust offline convex decomposition (`Voxel` and CoACD-style `MeshCut`), `sanitize_mesh`, `VhacdObserver` cancellation, and `BARYXVHC` `CookedCompoundBlob` cache (safe-default `BinaryLimits`) on top of foundation and `baryx-geom3d`. |
| 4 | `baryx-character` | Composable 2D/3D kinematic controller with contact solve hooks, knockback, enhanced seam removal, ledge probing, stance switching, and swimming. |
| 4 | `baryx-vehicle`, `baryx-ragdoll` | Optional 3D wheeled/motorcycle/tracked vehicles (Pacejka/custom tires, 3-stage hooks, ABS/TCS/ESC, aero, trailers) and ragdolls (dual-space control, RNEA/IK, closed loops, partial ragdoll & limb detachment). |
| 4 | `baryx-softbody` | Optional deterministic XPBD local-space cloth, Cosserat rod hair/ribbons, `LocalCollider3d` proxies, multilayer anisotropic cloth, `WindZone3d`, `VertexSplit` tearing, plasticity, Neo-Hookean FEM, and LOD. |
| 5 | `baryx` | Thin facade for core, foundation, recording/delta/live-inspector helpers, and feature-selected engines and extensions. |

Auxiliary excluded workspaces live outside the root `Cargo.lock`:
- `tools/solver-lab/`: stripped single-threaded scalar sandbox for rapid TGS Soft, joint, and
  articulation prototyping against analytical oracles and `Joint Grid`.
- `tools/record-gifs/`: headless `DebugDraw` recorder generating documentation showcase GIFs.
- `bench/` & `bench/compare/`: isolated stability-gated core (`B1–B12`, `D1–D11`), extension
  (`E1–E15`, `V1`), `verim-bench`, and 7-engine cross-engine benchmark arenas.
- `fuzz/`: 8 isolated LibFuzzer + deterministic seed targets (`baryxwld_decode`, `baryxmsh_decode`,
  `convex_hull_points`, `vhacd_decompose`, `gjk_epa_clouds`, `baryxrec_decode`, `baryxdlt_decode`,
  `baryxvhc_decode`) exercised weekly and on demand via `.github/workflows/fuzz.yml`.
- `website/wasm-demo/`: interactive 18-scene WebAssembly Playground and browser Replayer bridge.

## 2. Subsystem-to-Module-Directory Map

| Subsystem | Module directories |
| --- | --- |
| Math & cross-ISA SIMD | `crates/verim/src/{math/, simd/, simd/double/, simd/slice.rs}` |
| BVH4, CoW & binary wire codecs | `crates/baryx-foundation/src/{bvh/, cow.rs, binary/delta.rs, binary/recording/}`, `crates/baryx-core/src/binary/` |
| Disjoint worker access and scheduling | `crates/baryx-core/src/{disjoint/, scheduler.rs}` |
| 2D & 3D collision geometry | `crates/baryx-geom2d/src/manifold/`, `crates/baryx-geom3d/src/{manifold/, sweep/, trimesh/, heightfield/, quickhull.rs}` |
| 2D world, solver & joints | `crates/baryx-2d/src/{world/, world/{binary/, ccd/}, solver/, joint/}` |
| 3D world, solver, joints & articulations | `crates/baryx-3d/src/{world/, world/{binary/, ccd/, contacts/, diff/, inspect/, query/, rollback/, solver/, trees/}, joint/, articulation/}` |
| Offline convex decomposition | `crates/baryx-vhacd/src/{mesh_cut/, cache.rs}` |
| Gameplay extensions | `crates/baryx-character/src/{motion/, d2/, d3/}`, `crates/baryx-vehicle/src/{controller.rs, constraint.rs}`, `crates/baryx-ragdoll/src/{pool.rs, articulated.rs}`, `crates/baryx-softbody/src/{constraints/, coupling/, hair/, rollback/}` |
| Facade recording & telemetry | `src/recording/{archive.rs, wire.rs, session.rs, d2/, d3/}`, `src/delta.rs`, `src/live_inspector/{capture.rs, wire.rs, ws.rs}` |

## 3. Core Ownership & Data Flow

1. **Unified Handle & Three-Tier Body/Shape Storage (`ADR-0004`, `ADR-0011`, `ADR-0016`)**:
   - Opaque `BodyId(u32 index, u32 gen)` indexes `PagedCowVec<BodySlot, 256>` (16 B/slot = 4 KB
     heap-constructed `Arc<[T]>` page backed by a shared versioned directory root and pre-allocated
     CoW page pool, avoiding large stack arrays even in unoptimized Debug builds).
   - Heavy world subsystems (`State`, `Broad`, `solver::Scratch`, `SpatialLayers`, `ConstraintGraph`
     color buckets, `MeshContactScratch3d`, `Snapshot` state, `CoreCheckpoint3d`, and vehicle frame
     scratch) live behind heap indirection so public worlds, snapshots, checkpoints, and extension
     controllers keep compact inline footprints (`World3d` = 920 B, `World3dSnapshot` = 56 B) and
     execute cleanly within Windows' 1 MiB Debug main-thread stack.
   - Shapes split into three layers: Tier-0 immutable Geometry Assets (`Arc`), mutable Shape
     Instances with independent generations, and versioned Runtime Proxies (`ADR-0011`).
     `MutableCompoundShape2d` / `MutableCompoundShape3d` share `CompoundChildId` incremental editing
     with zero-alloc rollback, and `HalfSpace3d` infinite planes live in a dedicated registry
     outside finite BVH4 bounds (`ADR-0016`).
   - `SolverSets` (shared across both `baryx-2d` and `baryx-3d`) separates `fixed_sets[3]` (`Static`,
     `Disabled`, `Awake`) from immutable `Arc<SleepingSetSlab>` islands. Static contact/joint edge
     heads live in Tier-1 side-tables so Tier-0 static storage stays 100% read-only during `step()`.
   - Hot awake velocity/delta state lives in cache-line-aligned AoS `BodyState` (32 B in 2D, 64 B
     in 3D) transposed in registers to/from W4/W8 SIMD lanes; static and sleeping bodies allocate
     zero `BodyState` memory. `World3dCore::body_mobility_world` exposes O(1) axis-locked
     `(com, inv_mass_vec3, world_inv_inertia)` for vehicles, ragdolls, soft bodies, and custom rows.
2. **Incremental spatial layers and query epochs (ADR-0005, ADR-0009, ADR-0021)**
   - `baryx-foundation::bvh` provides `DynamicBvh4_2d` and `DynamicBvh4_3d`. In 3D,
     `SpatialLayers3d` separates `awake`, `sleeping` and `static_tree`. The 2D engine maintains
     equivalent layers. Movement refits or reinserts fat-AABB proxies. Sleep, wake and mobility
     changes transfer proxies across layers. Rollback reconstructs acceleration caches from the
     restored topology and poses.
   - Static terrain uses a tiny CoW TLAS over immutable chunk-local `f32` `Arc<StaticChunkBlob>`
     BLAS blobs built off-thread, committed in deterministic `(tick, chunk_key, revision)` order,
     and queried with `f64` chunk-entry ray rebasing in `World3dF64` (including unified
     `cast_ray_f64_all_targets` / `cast_shape_all_targets` across rigid bodies and articulations).
   - A borrowed `QueryView` observes a committed or explicitly synced epoch. For concurrent
     Read-During-Step, capture a `ReadOnlyQuerySnapshot3d<P>` before advancing the writer.
     It shares immutable trees and cold storage and retains the captured awake poses.
     Readers traverse that epoch lock-free, even after the live world changes or is dropped.
     World-free `StaticScene2d`/`StaticScene3d` and picking indices serve independent geometry.
3. **Narrowphase, Ghost-Free Meshes, VHACD & Penetration-Budget CCD (`ADR-0006`, `ADR-0010`, `ADR-0011`, `ADR-0016`, `ADR-0018`)**:
   - 2D uses analytic/SAT + 2-point clipping + `ChainSegment` ghost cones.
   - 3D uses Box3D-derived zero-EPA wide-SIMD SAT for hulls with `(V, F, E) <= 128` (plus fast
     analytic Box-Box narrowphase, dedicated Box-Triangle SAT with `f64` cancellation fallback,
     unified `SupportingFace` `f64` Sutherland–Hodgman clipping, and analytic `TaperedCapsule3d` /
     `TaperedCylinder3d` / `HalfSpace3d`), closed `ShapeSupport` Shrunken-Core GJK + min-heap EPA
     for smooth primitives and `CustomConvexShape3d`, plus a single 64 B quantized SAH QBVH4
     `CookedMeshBlob` (revision 2 direct $O(N)$ load, zero duplicate float BVH) with 4-triangle SIMD
     prefilter, quantized `edge_angles` (1-ring chunk ghost halos, `ScaledShape3d::from_baked`
     mirror winding flips, `InternalEdgeRemovingCollector3d`), native `VoxelGrid3d`, and offline
     `baryx-vhacd` (`Voxel` and CoACD-style `MeshCut` sharing `baryx-geom3d::quickhull`).
   - 2D and 3D continuous collision detection share a penetration-budget contract across static,
     kinematic, and dynamic targets with conservative skin-carry re-sweeps and bounded per-body
     recasts and queue pops (ADR-0022).
4. **32-Color TGS Soft Solver, Parallel Stages & Pull `StepSession` (`ADR-0007`, `ADR-0009`, `ADR-0013`, `ADR-0014`, `ADR-0016`)**:
   - Transposed per-owner `u32` mask over `SolverOwner::{Rigid, Articulation}` executes strict
     ground-last order (`Dynamic(0..23) -> DynamicOverflow -> Static(24..30) -> StaticOverflow`)
     with width-invariant inline serial cutoff, small-island grouping, and pair-grouped
     multi-manifold `Inline1 / Slab2 / Slab4 / Slab8` buckets.
   - Both `baryx-2d` and `baryx-3d` run 8-wide SIMD contact and rigid joint kernels (`W8 == W4 ==
     Scalar4`), with Phase H parallel contact merge, constraint graph construction, warm-start
     store, and body finalize on the single-owner `ResidentThreadPool` / zero-generic `SolverGang`
     alongside aligned rigid/articulation contact policies (`solver/policy.rs`), specialized
     spherical/`SwingTwist`/articulation limit kernels, built-in breakable joints, mechanical
     `Gear`/`RackAndPinion`/`Pulley` couplings, deterministic submerged-volume buoyancy,
     scale-invariant inertia inversion, energy-bounded 4-point restitution, trace-normalized
     gyroscopic torque, and Duff (2017) branchless tangent bases.
   - `DisjointBodyStates` downgrades `&mut [BodyState]` to `&[UnsafeCell<BodyState>]` before
     spawning workers, validates each color once per step into `VerifiedColorPairs` /
     `VerifiedColorTable`, performs raw-pointer-only gather/scatter, and routes static/kinematic
     dummy lanes to thread-local scratch.
   - `UserConstraint2d` rows share the 2D substep driver. The 3D `run_solver_gang` stages
     schedule `UserConstraint3d` rows—including rigid and articulation-coupled vehicle wheel
     support and cable blocks—alongside rigid constraints and `ArticulationTree` coupling.
     Numerical failures quarantine the affected tree and emit an event. Transactional 3D body
     batches publish in caller order (ADR-0022).
5. **Rollback and host ownership (ADR-0008, ADR-0015, ADR-0021)**
   - Pre-allocated Tier-1 POD snapshot rings (`RollbackRing` + explicit `recycle_snapshot`, with
     dynamic CoW directory-root scaling inside `reserve_rollback_capacity` via
     `CowPagePool::try_reserve_pages_only` and `try_reserve_directories`) share O(1) Tier-0
     versioned directory roots, `Arc<StaticChunkBlob>`s, and `Arc<SleepingSetSlab>`s with zero
     steady-state allocations.
   - The host owns `CharacterVirtual2d`/`CharacterVirtual3d`, `RagdollPool3d`,
     `ArticulatedRagdoll3d` and `SoftBodyController3d`. Each implements `RollbackParticipant<P>`
     with zero-lock access. The host captures their payloads alongside the world, validates them
     before restoring, rebases cached coordinates and hashes participants in a fixed order.
     Extensions resolve shape ownership through the O(1) `shape_owner` lookup.
   - `BARYXWLD` v1 serializes world data, published outputs and world-owned constraints. Cable
     support is built in. The host supplies the vehicle codec and rebinds its controller using
     the receiver's local constraint handle. Binary readers enforce `BinaryLimits` and cumulative
     `BinaryBudget` checks before committing state. Host participant payloads remain separate.
   - `World2d` (`Vec2`) / `World2dF64` (`DVec2`) share one sealed `WorldPos2` `World2dCore<P>`,
     and `World3d` (`Vec3`) / `World3dF64` (`DVec3`) share one sealed `WorldPos3` `World3dCore<P>`.
     Across all four worlds, `shift_origin(delta)` subtracts `delta` from authoritative world
     coordinates; `World2dF64::rebase_local_origin` shifts only the internal `f32` local solver
     frame while preserving authoritative `f64` positions.
     Both dimensions support generic RAII pull-model stepping (`WorldStep2d<'_, P>` and
     `WorldStep3d<'_, P>` via `begin_step` / `continue_step` / `continue_step_batched` /
     `finish_step`, with automatic transactional rollback on early drop).
6. **Replication, recording and inspection (ADR-0020, ADR-0021)**
   - `baryx-foundation::binary::delta` owns `BARYXDLT` v1 ordering, quantization, framing and
     zero-allocation codecs with reusable storage. The facade tracks body baselines on unified
     `World2dCore<P>` / `World3dCore<P>` paths and applies deltas atomically. Full binary
     checkpoints retain exact state for deterministic rewind.
   - `recording/{archive.rs, wire.rs, session.rs}` shares keyframes, commands, profiles, seek logic
     and `BARYXREC` v1 / chunked `BARYXSTR` v1 stream framing across both dimensions and precisions,
     with optional `BXLZ` compression. The `website/wasm-demo` browser Replayer delegates replay
     and divergence detection directly to the facade.
   - `live_inspector/` splits capture, wire and WebSocket transport. The two-way protocol sends
     `BARYXLI1` binary keyframes and incremental frames to the client. Typed commands carry
     pause, resume, step, scrub, selection and drag requests back to the host.

## 4. Verification

- **Determinism and rollback.** Compare exact BLAKE3 digests across `Scalar4`, SSE2, AVX2, NEON,
  Wasm128 and worker counts from 1 through 16. `tests/contracts/snapshot_algebra.rs` checks
  capture/restore and binary idempotency, prime-checkpoint replay with host participants, and
  50 km hybrid-precision sleep, wake, origin shift and reconciliation (ADR-0022).
- **Physics.** Exercise rotated and mixed stacks, alternating yaw, uneven masses and flush
  internal edges alongside conservation laws, Coulomb friction, `Joint Grid` and CCD probes.
  The 18-scene WASM Playground gates peak penetration via `telemetry_max_penetration()` and
  checks replay. Three-point sleep drift survives rollback through `SLP2` and `SLP3`.
- **Safety and performance.** Miri covers unsafe SIMD and disjoint worker primitives in `verim`
  and `baryx-core`. Stateful tests, binary corpora, fuzz targets, and a 256 KiB unoptimized Debug
  thread stack-budget gate (`tests/contracts/debug_stack_budget.rs`) exercise lifecycle, codec, and
  stack-footprint boundaries. Counting allocators check steady-state allocation budgets.
  `ci/check_boundaries.py`, Clippy and dependency policy protect the crate graph and ownership
  contracts. See [the benchmark guide](bench/README.md) for stability-gated throughput comparisons.
