# Changelog

All notable user-facing changes to the Baryx workspace are documented in this file.

This project follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/) and [Semantic Versioning](https://semver.org/).

## [Unreleased]

## [0.8.0] - 2027-01-02

Baryx v0.8 reaches **34/34 PASS** on core simulation stability (**55/57** across all 40 scenarios) and **7/7** #1 on core spatial queries on the 7-engine Windows i7-11700 benchmark, while adding opt-in contact hooks, passive joint friction, native world-owned articulation closed loops, and multi-ray / rounded-cylinder wheel probes. Hosts implementing `PhysicsHooks` should review the two silent behavioral defaults below before upgrading.

### Highlights

- **100% core stability & #1 spatial queries (`34/34` core PASS, `7/7` core queries #1)**: Reached `34/34` core simulation PASS (`55/57` across all 40 scenarios) and `7/7` core (`8/9` total) #1 spatial queries on Windows i7-11700—beating PhysX on `3D-RayMesh-128k` (`224.1 ns`, `-56.7%`) and `3D-CapsuleSweep-50k` (`577.8 ns`, `-27.8%`), while cutting `3D-CCD-Wall` to `15.02 ms` (`-52.0%`) and `2D-CCD-Wall` to `13.78 ms` (`-58.4%`).
- **Opt-in contact hooks with 2D/3D symmetry**: Contact hooks now opt in per shape (`ShapeDesc::with_contact_hooks(true)`) and gate post-solve callbacks per manifold, bringing `ContactResponseMode`, `ContactMassScale2d`, and 2D `on_contact_solved` to parity with 3D.
- **Passive joint friction**: Added configurable `max_friction_torque` on 2D/3D revolute joints, `SwingTwistJoint3d`, and ragdolls for naturally damped pivots without active motors.
- **Native articulation closed loops**: Added world-owned spherical and weld closed-loop constraints (`create_articulation_loop`, `ClosedLoopJoint3d::attach_native`) that step and roll back natively inside `World3dCore`.
- **Vehicle & character terrain upgrades**: Added `RoundedCylinder3d`, `WheelProbeMode::MultiRayPatch`, rounded-shoulder `CylinderCast`, and enclosed multi-plane crush detection (Farkas' lemma for 3+/4+ planes).

### Breaking Changes

- **Silent behavioral change — opt-in contact hook scope (`baryx-core`, `baryx-2d`, `baryx-3d`)**: Contact hooks now default to `ContactHookScope::OptInShapes`, so `modify_solver_contacts` only runs on shapes opted in via `ShapeDesc::with_contact_hooks(true)`, `ChainDesc2d::with_contact_hooks(true)`, or `set_shape_contact_hooks` (pass `ContactHookScope::All` to restore the previous global-hook behavior).
- **Silent behavioral change — opt-in post-solve callbacks (`baryx-2d`, `baryx-3d`)**: `SolverContact2d::report_solved` and `SolverContact3d::report_solved` now default to `false`, so `on_contact_solved` only fires for manifolds where `modify_solver_contacts` explicitly sets `report_solved = true`.
- **Revolute joint struct & passive friction fields (`baryx-2d`, `baryx-3d`, `baryx-ragdoll`)**: Changed `JointKind3d::Revolute` to `JointKind3d::Revolute(RevoluteJoint3d)` and added `max_friction_torque` fields on `JointKind2d::Revolute`, `SwingTwistJoint3d`, and ragdoll joint descriptors.
- **2D contact hook struct, wheel probe enum & input validation (`baryx-geom2d`, `baryx-2d`, `baryx-vehicle`)**: Marked `SolverContact2d` `#[non_exhaustive]` with new fields (`response_mode`, `mass_scale`, `report_solved`), added `WheelProbeMode::MultiRayPatch`, tightened `ConvexPolygon2d::validate` to reject degenerate polygons, and enforced a `1e6` edit cap on 2D contact hook modifications.
- **`BARYXWLD` v1 forward-flag compatibility (`baryx-core`, `baryx-2d`, `baryx-3d`)**: Existing `v0.7.0` `BARYXWLD` v1 checkpoints remain backward-compatible with v0.8 decoders, while frames encoded with new v0.8 flags require a v0.8 decoder.

### Added

- **Opt-in contact hooks & 2D/3D hook symmetry (`baryx-core`, `baryx-2d`, `baryx-3d`)**: Added `ShapeDesc::{with_contact_hooks, with_hit_events, with_sensor, with_user_data, with_density, with_filter}`, `ChainDesc2d::with_contact_hooks`, `set_shape_contact_hooks`, `ContactHookScope`, `ContactResponseMode`, `ContactMassScale2d` / `ContactMassScale3d`, and 2D `on_contact_solved`.
- **Passive joint friction (`baryx-2d`, `baryx-3d`, `baryx-ragdoll`)**: Added `RevoluteJoint3d`, `with_max_friction_torque`, `set_joint_max_friction_torque`, `RagdollAsset3d::with_passive_joint_friction`, and `RagdollAsset3d::humanoid_with_passive_friction`.
- **Native world-owned articulation closed loops (`baryx-3d`, `baryx-ragdoll`)**: Added `create_articulation_loop`, `destroy_articulation_loop`, `articulation_loop_count`, `ArticulationLoopDesc3d::spherical` / `weld`, `ArticulationLoopId::raw`, `ClosedLoopJoint3d::attach_native`, and `visit_articulation_shapes`.
- **Rounded cylinders & multi-ray wheel probes (`baryx-geom3d`, `baryx-3d`, `baryx-vehicle`)**: Added `RoundedCylinder3d` (`Cylinder3d::rounded_support`, re-exported from `baryx-3d`), `WheelProbeMode::MultiRayPatch`, and rounded-shoulder `CylinderCast`.
- **Soft-body LRA, mesh queries, diagnostics & dynamic BVH4 regrouping (`baryx-foundation`, `baryx-geom3d`, `baryx-2d`, `baryx-3d`, `baryx-softbody`)**: Added `SoftBodyAsset3d::with_default_geodesic_lra`, live `validate_invariants()`, `TriMesh3d::triangle_by_subshape` / `overlaps_local_aabb`, and dynamic BVH4 SAH sibling regrouping (`commit_updates_with_optimization`).

### Changed

- **Core stability & throughput (`baryx-foundation`, `baryx-core`, `baryx-geom2d`, `baryx-geom3d`, `baryx-2d`, `baryx-3d`)**: On Intel Core i7-11700 8C/16T AVX2 (Windows 11 x64, Rust 1.100.0 MSVC Release, 7-engine suite), raised core simulation stability from `28/34` to `34/34` (100% PASS; `55/57` across all 40 scenarios) and led `7/7` core (`8/9` total) spatial queries—beating PhysX on `3D-RayMesh-128k` (`224.1 ns`, `-56.7%`) and `3D-CapsuleSweep-50k` (`577.8 ns`, `-27.8%`) with `3D-BoxOverlap-50k` at `170.0 ns` (`-32.2%`); accelerated `3D-CCD-Wall` to `15.02 ms` (`-52.0%`), `2D-CCD-Wall` to `13.78 ms` (`-58.4%`), `3D-MixedMesh-2k` to `18.47 / 5.85 ms` (`tail_pen 6.80 mm`, down from `12.19 mm`), `3D-ManyIslands-4k` 8T to `1.11 ms` (#1), `2D-JointGrid-10k` to `2.74 / 0.96 ms` (#1), and `2D-SmallScene-100` to `0.041 ms`; passed `E1–E15, V1` `16/16` (`0` steady-state allocations across all 13 runtime workloads) and `b1`/`b5`/`b6` soak `3/3`.
- **5k cloth self-collision, VHACD caching & 3D hook ergonomics (`baryx-softbody`, `baryx-vhacd`, `baryx-3d`)**: Added 5k colored cloth self-collision with dynamic split-seam CSR, cached `VHACD` `MeshCut` intermediates, and added a default empty `PhysicsHooks3d::modify_solver_contacts` implementation.
- **Standalone `verim` dependency (`Cargo.toml`)**: Updated the workspace dependency on `verim` to `0.4.4` (`verim-v0.4.4`).

### Fixed

- **3D internal-edge welding & contact passivity (`baryx-geom3d`, `baryx-3d`)**: Fixed 3D convex-ridge and cliff-edge internal-edge welding via `face_extends_toward` and enforced contact passivity bounds.
- **2D rollback capacity limits & `f64-world` precision parity (`baryx-2d`, `baryx`)**: Enforced 2D `BARYXWLD` `META` rollback capacity limits and fixed 2D `f64-world` precision parity across pair geometry, CCD, raycasts, reconciliation, and relative `LiveInspector` capture.
- **Enclosed character crush detection & vehicle `f64-world` precision (`baryx-character`, `baryx-vehicle`)**: Fixed enclosed multi-plane character crush detection using Farkas' lemma for 3+/4+ planes, and fixed vehicle `f64-world` far-origin wheel probe tolerance and atomic edits.
- **BVH4 hardening & CCD lifecycle edge cases (`baryx-foundation`, `baryx-2d`, `baryx-3d`)**: Hardened BVH4 sibling partitioning against degenerate inputs and hostile-mesh DoS patterns, and fixed CCD carry, rotational re-entry, and intra-step contact event lifecycle edge cases.

## [0.7.0] - 2026-12-30

### Breaking Changes

- **2D/3D API & generic world unification (`baryx-foundation`, `baryx-core`, `baryx-geom2d`, `baryx-geom3d`, `baryx-2d`, `baryx-3d`, `baryx-character`, `baryx`)**: Unified `BackFaceMode` in `baryx-foundation` (removing `BackFaceMode2d` and `BackFaceMode3d`); refactored `World2d` and `World2dF64` onto generic `World2dCore<Pos: WorldPos2>` matching `World3dCore<P: WorldPos3>`; changed 2D `cast_ray`, `cast_ray_f64`, `project_point`, `query_aabb`, and `overlap_point` (and `QueryView2d`) to return `Result<_, PhysicsError>`; upgraded `QueryFilter2d<'a>` to borrowed `excluded_bodies: &'a [BodyId]` slices; aligned `ShapeDesc2d`/`BodyDesc2d`/`BodyMoveRecord2d`, `set_shape_material` / `set_shape_tangent_speed`, and `StaticScene2d`/`3d`; and unified generic precision parameters across `CharacterVirtual`, `DeltaEncoder`/`DeltaDecoder`, `WorldRecorder`/`StreamingWorldRecorder`/`WorldReplayer`, and `LiveInspector`.
- **Typed transaction errors & character snapshots (`baryx-core`, `baryx-2d`, `baryx-3d`, `baryx-character`)**: Changed `try_sync_transaction` to return `Result<T, TransactionError<E>>` (`TransactionError::Operation(E)` vs `TransactionError::RescueFailed { cause, rescue }`) without requiring `E: From<PhysicsError>`, and renamed `CharacterVirtual2d`/`3d` byte-stream serialization to `encode_binary_state` / `decode_binary_state` alongside new zero-allocation typed `CharacterSnapshot2d` / `CharacterSnapshot3d` (`capture_snapshot` / `restore_snapshot`).
- **Updated `BARYXWLD` v1 framing (`baryx-core`, `baryx-2d`, `baryx-3d`)**: Added `enable_kinematic_containment` to the flat `SolverConfig` payload (71 bytes), removed transient `DeterminismLog` from 2D `BARYXWLD` frames (matching 3D), and switched `VoxelGrid3d` encoding to a compact bit-flagged layout (`v0.6.0` frames must be re-encoded).

### Added

- **Non-destructive rollback-host reconciliation & capacity validation (`baryx-core`, `baryx-2d`, `baryx-3d`, `baryx-character`, `baryx-vehicle`)**: Added `OverThresholdAction::RejectWithoutMutation` and `ReconcileOutcome::ExceededThreshold` on `ReconcilePolicy`, `reconcile_body_state_with_sleep` across 2D and 3D, `VehicleController3d::reconcile_state_with_sleep` with `WheelReconcileTolerance`, native `count_awake_candidate_pairs_up_to` and `validate_rollback_capacity` (reusing engine broadphase and `HalfSpace` rules), reusable `SyncTransactionScratch2d` / `SyncTransactionScratch3d` (`try_sync_transaction_with_scratch`), and O(1) `set_determinism_log_enabled(bool)`.
- **Chunked `VoxelGrid3d` boundary halos, legal empty chunks & compact persistence (`baryx-geom3d`, `baryx-3d`)**: Added `VoxelBoundaryHalo3d` (6 face bitmaps + optional 12 diagonal chunk-edge strips) with `try_new_with_boundary_halo`, `with_boundary_halo`, `try_set_boundary_halo`, `try_modify_cells_with_halo`, `World3dCore::modify_voxel_cells_with_halo`, and `set_voxel_boundary_halo` for pure-function cross-chunk seam face culling and exact dihedral welding; legalized all-air (`is_empty()`) and 6-face halo-sealed (`!has_exposed_surface()`) `VoxelGrid3d` chunks (`local_aabb() == Aabb3::EMPTY`, O(1) skip, zero `ShapeId` churn across CoW hot-edits, streaming, and rollback); and omitted per-cell `u16` material arrays and `Vertices` budget charges when no cell carries a non-zero material (`16^3` no-material chunks drop from `~8.7 KiB` to `~550 B`).
- **Kinematic containment switch & `f64-world` convenience aliases (`baryx-core`, `baryx-2d`, `baryx-3d`, `baryx-ragdoll`)**: Added `SolverConfig::enable_kinematic_containment` (default `true`) so hosts can choose between zero-escape post-CCD containment for kinematic crushers/tumblers and lighter pure TGS Soft + CCD throughput for open kinematic platforms, and added `f64-world` aliases (`WorldStep3dF64`, `WorldStepExecutor3dF64`, `WorldRayHit3dF64`, `ReadOnlyQuerySnapshot3dF64`, `ExplosionDamageSample2dF64`, `ExplosionScratch2dF64`, `ArticulatedRagdoll3dF64`).

### Changed

- **2D & 3D spatial query, narrowphase, CCD & solver throughput (`baryx-foundation`, `baryx-core`, `baryx-geom2d`, `baryx-geom3d`, `baryx-2d`, `baryx-3d`)**: On Intel Core i7-11700 8C/16T AVX2 (`physics-compare --suite core`, default settings, vs `v0.6.0`/`v1` baseline), achieved **7/7** query pass and **28/34** core simulation pass: `3D-Raycast-50k` dropped to `255 ns` (`-55.7%`), `3D-BoxOverlap-50k` to `251 ns` (`-63.3%`), `3D-RayMesh-128k` to `518 ns` (`-37.6%`), `2D-CapsuleSweep-10k` to `305 ns` (`-60.8%`), `3D-MeshDrop-4k` 8T to `2.42 ms` standalone (`3.07 ms` suite, `-80.3%`), `3D-RainChurn-2k` 8T to `1.32 ms` (`-66.6%`), `3D-OneIsland-4k` 8T to `1.50 ms` (`-36.5%`), `3D-JointGrid-10k` 8T to `4.25 ms` (`-37.7%`), `3D-Pyramid-5k` 8T to `4.00 ms` (`-34.5%`), `2D-JointGrid-10k` 8T to `1.32 ms` (`-42.4%`), and `2D-Pyramid-500` 8T to `0.247 ms` (`-35.1%`) via slot-indexed `StaticQueryLeaf3d`, quantized `u16x4` QBVH4 mesh raycasts, fused independent static island lanes, vectorized 2D box SAT/clipping, wall-first dirty-frontier carried projection, and parallel 2D/3D CCD sweeps.
- **2D/3D runtime parity & zero-allocation reconcile paths (`baryx-2d`, `baryx-3d`, `baryx-vehicle`)**: Persisted 3D `QUARANTINED` body flags across rollback and binary decode (matching 2D), aligned `Semantic` digests, disabled-body mobility, inside-ray normals, and `closest_points` / `shape_distance` contracts across 2D and 3D; reused an internal heap checkpoint inside `World2dCore::reconcile_body_state_with_sleep` for zero steady-state allocations; and added a pre-checkpoint threshold reject fast path in `VehicleController3d::reconcile_state_with_sleep`.
- **Standalone `verim` dependency (`Cargo.toml`)**: Updated the workspace dependency on `verim` to `0.4.3` (`verim-v0.4.3`).

### Fixed

- **Rollback, CCD, narrowphase & documentation site polish (`baryx-geom2d`, `baryx-geom3d`, `baryx-2d`, `baryx-3d`, `website`)**: Fixed static query cache invalidation on 3D rollback, rotated 2D capsule sweep precision (`f64`), unplaced awake proxy tracking in 2D, initial quaternion norm-defect deduction and mesh weld preconditions in 3D narrowphase, `ConvexHull` CCD support width and resting overlap budgets on kinematic walls, `NONE`-filter 2D binary parity, island telemetry reset at step start, and dark-mode sidebar active-link contrast and table layout on the documentation website.

## [0.6.0] - 2026-12-29

### Breaking Changes

- **Zero-lock host ownership (`baryx-core`, `baryx-2d`, `baryx-3d`, extensions)**: Retired `WorldExtension`, the `EEXT` binary section, `BinaryLimits::max_extensions`, and all internal extension spin-locks. Hosts now own `CharacterVirtual2d`/`3d`, `RagdollPool3d`, `ArticulatedRagdoll3d`, and `SoftBodyController3d` directly and checkpoint, validate, and shift them via `RollbackParticipant<P>`.
- **World-owned vehicles & cables (`baryx-vehicle`, `baryx-3d`)**: `VehicleController3d`, `MotorcycleController3d`, and `TrackedVehicleController3d` now persist as world-owned `UserConstraint3d` blocks (`VEH3` v1 durable-only codec); register `VehicleCodec3d` when decoding `BARYXWLD` frames and call `rebind` using the saved ordinal. `Cable3d` now persists natively inside the world.
- **2D/3D API symmetry (`baryx-2d`, `baryx-3d`, `baryx-character`, `baryx-core`)**: Unified custom constraints to `register_user_constraint`, `remove_user_constraint`, `user_constraint`, `user_constraint_mut`, and `user_constraint_count`; renamed 3D `set_joint_break_thresholds` to `set_joint_break_limits`; made 3D `set_friction_combiner` and `set_restitution_combiner` return `Result<(), PhysicsError>` (removing `try_set_*` duplicates); removed 2D `step_default`, `canonical_digest`, and `CharacterCommandBuffer2d` aliases (use `step`, `state_digest`, and `CommandBuffer2d`); required `substeps` on `ConstraintStageContext`; and changed `GroupFilterTable::try_new` to return `Result<GroupFilterTable, PhysicsError>`.
- **Explicit `BARYXWLD` v1, `BARYXDLT` v1 & `BARYXLI1` v1 framing (`baryx-foundation`, `baryx-core`, `baryx-2d`, `baryx-3d`, `baryx`)**: Removed trailing-magic sniffing and the legacy 2D v0.4a shim in `BARYXWLD` v1 (snapshots from `v0.5.x` must be re-encoded); unified `BARYXDLT` v1 delta codecs with explicit `SleepTransition` records; upgraded `LiveInspector` to the two-way binary `BARYXLI1` v1 protocol with a 4 MiB incoming frame limit (`MAX_LIVE_MESSAGE_BYTES`); and switched `WorldStateDiff` values to typed `DiffValue` variants.

### Added

- **Lock-free Read-During-Step queries (`baryx-3d`)**: Added `ReadOnlyQuerySnapshot3d<P>` (`capture_query_snapshot` and zero-allocation `capture_query_snapshot_into`) so AI and rendering threads can run spatial queries concurrently while the live world steps.
- **Composable contact filters & unlimited query body exclusions (`baryx-core`, `baryx-2d`, `baryx-3d`)**: Added `GroupFilterTable`, `GroupFilterTag`, `FilterAnd`, and `AllFilters` for combining multiple `PureParallelContactFilter` policies (reading `GroupFilterTag` from `ShapeDesc::user_data`), plus borrowed `&[BodyId]` slices on `QueryFilter3d::exclude_bodies`.
- **Atomic batch ingestion & terrain streaming halos (`baryx-2d`, `baryx-3d`)**: Added transactional `create_bodies_batch` and `destroy_bodies_batch` publishing in caller order, plus off-thread `apply_prepared_halo_patches` and `commit_static_chunks_with_halos` for seam-free open-world terrain chunks.
- **3D one-way surfaces, post-solve contact hooks & symmetric helpers (`baryx-2d`, `baryx-3d`, `baryx-core`)**: Added `OneWaySurface3d` (`set_one_way_surface`), `PhysicsHooks3d::on_contact_solved`, `World3dCore::begin_step_with_hooks`, `joint_break_limits`, O(1) `shape_owner` lookup, and `ResidentThreadPool::shutdown`.

### Changed

- **Tiny stack footprint for Debug builds (`baryx-foundation`, `baryx-core`, `baryx-geom3d`, `baryx-2d`, `baryx-3d`, `baryx-vehicle`, `baryx-softbody`)**: Moved CoW pages, solver graphs, mesh scratch buffers, worlds, snapshots, checkpoints, and extension scratch storage to heap-backed containers (`World3d` `34.7 KiB -> 920 B`, `World3dSnapshot` `4.6 KiB -> 56 B`, `VehicleController3d` `9.7 KiB -> 856 B`, `RagdollPool3d` `9.9 KiB -> 1.0 KiB`, `World2d` `12.4 KiB -> 3.8 KiB`) with zero steady-state allocation regression.
- **Incremental broadphase & deferred batch BVH publication (`baryx-foundation`, `baryx-2d`, `baryx-3d`)**: Unified 2D and 3D around incremental $O(\log N)$ awake/sleeping/static spatial layers with deferred batch BVH publication on `sync_queries()` / `step()` and automatic geometric-doubling static SAH rebuilding (`B5` 50k sleep/wake drops from `140` full BVH rebuilds to `0`).
- **Large-island parallelism, 3-point sleep & throughput (`baryx-core`, `baryx-geom3d`, `baryx-2d`, `baryx-3d`, `baryx-softbody`)**: Added parallel large-island partitioning, separated sleep and solve islands, upgraded both 2D and 3D to 3-point bounding-sphere sleep drift persisted across rollback and binary codecs, and accelerated buoyancy (`E7` `3.2x` faster), 2D CCD (`2D-CCD-Wall` `3.0x` faster), `BARYXWLD` v1 codecs (`314 MiB/s` encode / `236 MiB/s` decode), and soft-body face CCD.
- **Standalone `verim` dependency (`Cargo.toml`)**: Updated the workspace dependency on `verim` to `0.4.2` (`verim-v0.4.2`).

### Fixed

- **Windows Debug 1 MiB main-thread stack overflow (`baryx-foundation`, `baryx-geom3d`, `baryx-3d`, `baryx-vehicle`)**: Eliminated oversized stack temporaries during world/snapshot initialization, mesh/heightfield/voxel narrowphase, and 32-wheel vehicle stepping so unoptimized Debug builds run directly on Windows' default 1 MiB main thread.
- **QuickHull, hostile-mesh DoS & geometry precision (`baryx-foundation`, `baryx-geom2d`, `baryx-geom3d`, `baryx-vhacd`)**: Fixed rotated subdivided-cube QuickHull failures, eliminated quadratic `BARYXMSH` adjacency and plane-solver DoS paths on malformed meshes, fixed 45-degree box feature-ID aliasing and saddle-vertex active-edge cones, hardened BVH slab bounds and `visit_ray` clipping, and eliminated `baryx-vhacd` inner-loop allocations.
- **CCD containment, solver ordering & rollback parity (`baryx-2d`, `baryx-3d`)**: Bounded CCD recasts across static, kinematic, and dynamic targets (fixing rotating-drum penetration and floating-tree CCD momentum jumps), preserved canonical contact and joint ordering across wakes and CCD hits, fixed spherical twist continuity and manual-sleep snapshot divergence, preserved wide pose history in `World2dF64`, and synchronized invalid-body quarantine atomically.
- **Gameplay extension edge cases (`baryx-character`, `baryx-vehicle`, `baryx-ragdoll`, `baryx-softbody`)**: Fixed character 33+ peer overflow and conveyor normal sampling; fixed vehicle brake/patch-velocity rollback and deck restore validation; fixed ragdoll parked-slot sync and COM-offset articulation responses; and enforced soft-body hard-limit passivity and multi-tree articulation coupling.

## [0.5.1] - 2026-12-27

### Fixed

- **Rotated 3D stack stability (`baryx-geom3d`, `baryx-3d`)**: Replaced the overly tight `1e-5` face-vs-edge SAT bias in box, convex-hull, and box-vs-mesh narrowphase with a scale-aware bias (`5 mm` at standard scale, scaled for miniature shapes) and an empty-face edge fallback, fixing vertical interpenetration in tilted rotated stacks.
- **Sleeping BVH debug draw finiteness (`baryx-2d`, `baryx-3d`)**: Filtered out empty (`±Infinity`) internal BVH slots in `debug_draw` when all dynamic bodies in an awake tree go to sleep.

## [0.5.0] - 2026-12-27

### Breaking Changes

- **Vehicle persistence schema (`baryx-vehicle`, `baryx`)**: Bumped vehicle rollback payload schema to persist `VehicleFeedbackEvent3d` telemetry across snapshots and `BARYXWLD` frames (`v0.4.0` vehicle archives must be re-encoded; core `2d`/`3d` world archives remain compatible).
- **2D `f64` recorder & zero-allocation delta APIs (`baryx`)**: Unified `WorldRecorder2dF64::step_and_record` and `StreamingWorldRecorder2dF64::step_and_record` to accept `&mut [CommandBuffer2dF64]`, and unified zero-allocation delta decoding via `decode_delta_2d_into`, `decode_delta_3d_into`, and `DeltaDecoder3dCore::apply_delta_with_checkpoint_into`.

### Added

- **Open-world cell streaming & local sensor queries (`baryx-3d`)**: Added off-thread `PreparedPhysicsCell3d`, atomic `commit_prepared_cell` / `unload_cell`, `StreamingBudget3d`, `StreamingMemoryStats3d`, batched TLAS rebuilds, `chunk_dirty_bounds`, and `O(local)` sensor BVH queries.
- **Per-triangle mesh materials & rich contact hooks (`baryx-geom3d`, `baryx-3d`, `baryx-vehicle`)**: Added per-triangle `TriMesh3d` materials with `CookedMeshBlob` V2 `MATI` persistence (V1 compatible), CoW `PhysicsMaterial3d` registry, `SurfaceMotion3d`, `ContactMassScale3d`, `disabled_points`, `ContactResponseMode::Sensor` (including CCD sensors), and automatic tire surface lookup.
- **Deterministic fracture, debris pooling & cooked fracture blobs (`baryx-3d`, `baryx-vhacd`)**: Added `ExplosionScratch3d`, momentum-preserving `split_compound_with_spares`, rollback-safe connectivity fracture graphs, fixed-capacity LRU/LOD `DebrisPool3d`, and BLAKE3-authenticated `BARYXFRC` `CookedFractureBlob`.
- **Priority physics areas & obstacle-wrapping cables (`baryx-3d`)**: Added priority-blended `PhysicsAreaSystem3d` force/gravity/damping/buoyancy volumes and analytical inextensible obstacle-wrapping `Cable3d` winches.
- **Gameplay & anime/VRM soft-body upgrades (`baryx-character`, `baryx-ragdoll`, `baryx-vehicle`, `baryx-softbody`)**: Added `RootMotion2d`/`3d`, `PeerBatch2d`/`3d`, and 3D `TaperedCylinder` characters; `PoseMixer3d` and `GetUpTransition3d` ragdoll blending; `VehicleSurfaceTable3d`, `VehicleFeedbackEvent3d`, and `AirControl3d`; and uncapped soft-body skinning (`>4,096` vertices), `SkinTargetLayout3d`, substep-swept local colliders, `SkeletonBinding3d`, `VrmSpringBoneParams3d`, and 16-byte-aligned `bytemuck::Pod` `RenderVertex3d` / `SkinMatrix3d` dirty-page GPU readback.
- **2D/3D symmetry & WebGL Playground (`baryx-2d`, `baryx-3d`, `baryx-character`, `baryx`, `website`)**: Added `CoreCheckpoint2d`, 2D shape mutators, `BodyMoveRecord2d::woke_up`, 2D character `follow_rotation`, `WorldReplayer3dCore::restore_frame_with_stepper`, and upgraded the live WASM Playground to hardware WebGL Z-buffering with 18 interactive scenes and an Ecosystem guide.

### Changed

- **3D rotating-mesh CCD & multithreaded throughput (`baryx-core`, `baryx-geom3d`, `baryx-3d`)**: Eliminated rotating-mesh CCD spikes via swept box-triangle SAT/interval CCD and parallel non-bullet static CCD (`3D-MeshDrop-4k` 8T `p99` dropped from `4,084 ms` to `9.71 ms`), added batched BVH4 refits, parallel island writeback, and oversubscription-aware pool spinning.
- **Standalone `verim` dependency (`Cargo.toml`)**: Updated the workspace dependency on `verim` to `0.4.1` (`verim-v0.4.1`).

### Fixed

- **Anime hair cone limits & soft-body coupling (`baryx-softbody`)**: Tightened Cosserat hair cone limit enforcement, preserved manual collar pins across skeleton binding restores, and removed phantom limb impulses when swept local colliders clear before contact.
- **Solver, rollback, recording & WebSocket hardening (`baryx-2d`, `baryx-3d`, `baryx-character`, `baryx-vehicle`, `baryx-ragdoll`, `baryx`)**: Fixed `World2dF64` previous-pose rollback, mixed-`dt` `HST2` persistence, 2D CCD manifold synthesis, 6-DOF Jacobian normalization, contact mass-scale isolation, ground-relative motorcycle balance, atomic character proxy sync, and RFC 6455 WebSocket close/frame validation in `LiveInspectorServer`.

## [0.4.0] - 2026-12-26

### Breaking Changes

- **Flat `BARYXWLD` v1 schema (`baryx-foundation`, `baryx-core`, `baryx-2d`, `baryx-3d`)**: Collapsed `BARYXWLD` v1 into a single flat wire schema (`v0.3.0` frames must be re-encoded).
- **Safe-default `BinaryLimits` on untrusted decoders (`baryx-foundation`, `baryx-core`, `baryx-geom3d`, `baryx-vhacd`, `baryx-2d`, `baryx-3d`, `baryx`)**: Enabled `BinaryLimits::default()` (`32 MiB`, `65,536` bodies/joints, `131,072` shapes, `1,048,576` vertices/triangles, `64` sections) automatically on `decode_binary_state`, `CookedMeshBlob`, `CookedCompoundBlob`, and `WorldReplayer::from_bytes`, returning `PhysicsError::BinaryLimitExceeded` on overruns; use `*_with_limits` or `*_unchecked` for trusted oversized archives.
- **Unified RAII pull-model stepping & defaults (`baryx-2d`, `baryx-3d`)**: Replaced stateful `World2d::cancel_step` with RAII `WorldStep2d` / `WorldStep2dF64` matching `WorldStep3d` (auto-rollback on drop), and changed `ExplosionDesc2d::new` to default `occlusion: true`.

### Added

- **World-free pure geometry & workspace `serde` (`baryx-geom2d`, `baryx-geom3d`, workspace)**: Added `StaticScene2d`/`3d`, `PolylineBvh2d`, `TriangleMesh2d`, `TriangleBvh3d`, `try_project_point`, `shape_distance`, `intersection_test`, `split_mesh_by_plane_3d`, and optional `#![no_std]` zero-allocation `serde` across workspace math and geometry crates.
- **Anime secondary motion, Cosserat hair, vertex-split tearing & Neo-Hookean FEM (`baryx-softbody`)**: Added `LocalSpaceConfig3d` character reference frames, Cosserat hair rods (`HairStrandDesc3d`, `AngleLimit3d`, `HairGridConfig3d`, `RenderStrandBinding3d`), `LocalCollider3d` body proxies, anisotropic multilayer cloth (`ClothProxySkinning3d`, `VertexWeightMap3d`), spatial `WindZone3d`, `TearMode::VertexSplit`, `PlasticityConfig3d`, `NeoHookeanTet3d`, and `SoftBodyLod3d`.
- **2D & 3D solver, terrain & shape parity (`baryx-geom2d`, `baryx-2d`, `baryx-geom3d`, `baryx-3d`)**: Added 2D `Wheel`/`Filter`/`Mover`/`Pogo` joints, `JointSpring2d`, `BreakableJointDesc2d`, `ChainDesc2d`, `decompose_polygon_2d`, `MutableCompoundShape2d`, `BuoyancySurface2d`, and `apply_wind`; added 3D `TaperedCylinder3d`, `OffsetCenterOfMassShape3d`, `EmptyShape3d`, `PathConstraint3d`, local hot-refit `modify_heightfield_samples` / `modify_voxel_cells`, and `body_mobility_world`; added symmetric `explode`, `CoefficientCombineRule`, `ContactEventKind::Hit`, `enable_restitution_propagation`, and `enable_dynamic_ccd`.
- **Character, vehicle, ragdoll & `MeshCut` VHACD upgrades (`baryx-character`, `baryx-vehicle`, `baryx-ragdoll`, `baryx-vhacd`)**: Added character `on_adjust_body_velocity`/`on_contact_solve`, `KnockbackSettings`, `probe_ledge`, `try_switch_shape_with_offset`, and swimming buoyancy; vehicle `PacejkaTireParams`, `TireForceCallback`, `VehicleStepHooks`, `AbsTcsEscAssist`, `AeroSettings`, `SelfRightingSettings`, and trailer coupling; ragdoll RNEA `compute_inverse_dynamics`, `solve_ik_target`, `PhysicsControlSettings3d`, `ClosedLoopJoint3d`, `set_subtree_mode`, and `detach_limb`; and `DecomposeMode::MeshCut`, `CookedCompoundBlob` (`BARYXVHC` v1), `VhacdObserver`, and `sanitize_mesh`.
- **Quantized deltas, recording & Live Inspector (`baryx-foundation`, `baryx`)**: Added `BARYXDLT` quantized network deltas (`DeltaEncoder`/`DeltaDecoder`), `BARYXREC` v1 archives with `BXLZ` compression and `RecordingStepProfile`, `BARYXSTR` v1 chunked streaming, and browser `LiveInspectorServer`.
- **Standalone `verim` `f64` SIMD, slice ops & `serde` (`verim`)**: Decoupled `verim` onto its independent release track (`verim-vX.Y.Z`) and added optional `#![no_std]` `serde`, 5-backend `Simd64`, virtual 8-lane slice reducers and safe-domain transcendental slice maps, and domain-agnostic `_eps` overloads.

### Changed

- **Core solver, narrowphase, soft-body & `verim` performance (`baryx-core`, `baryx-geom3d`, `baryx-3d`, extensions, `verim`)**: Parallelized contact merge, body finalize, graph construction, and warm-start store; accelerated analytic box-box narrowphase, `SwingTwist`/articulation limits, brush tires, and AVX2 cloth/FEM kernels; and accelerated `verim` `atan2`, `powf`, `Mat4`, `Quat`, and quaternion packing.

### Fixed

- **Deep CoW rollback capacity & transaction cleanup (`baryx-foundation`, `baryx-3d`)**: Scaled CoW directory reserves automatically in `reserve_rollback_capacity` and reclaimed replaced cold pages on rolled-back transactions.
- **Narrowphase, CCD, articulation & character stability (`verim`, `baryx-foundation`, `baryx-core`, `baryx-2d`, `baryx-3d`, `baryx-character`)**: Hardened `ResidentThreadPool` synchronization, added `f64` BVH slab fallback for extreme coordinates, fixed `W8`/`W4` extra-manifold parity, sliding warm-start retention, 2D/3D CCD recasts, articulation spherical soft-limit panics and friction passivity, and character V-groove/steep-slope/moving-platform edge cases.

## [0.3.0] - 2026-12-25

### Changed

- **Zero-mass dynamic body behavior (`baryx-3d`)**: Dynamic bodies with zero mass (no attached solid shape or only zero-density sensors without an explicit mass override) no longer accelerate under gravity, matching `baryx-2d` and Box2D v3.
- **Canonical `BARYXWLD` section order (`baryx-3d`)**: `decode_binary_state` now enforces canonical section order and rejects trailing bytes, matching `baryx-2d`.
- **3D solver gang & `SwingTwist` (`baryx-3d`, `baryx-core`)**: Added a persistent `SolverGang` pipeline, upgraded `SwingTwist` to native elliptical cone/twist limits solved angular-before-linear, and upgraded `ArticulationTree` to TGS stepping.
- **Gameplay extensions overhaul (`baryx-character`, `baryx-vehicle`, `baryx-ragdoll`, `baryx-softbody`, `baryx-vhacd`)**: Unified `CharacterVirtual2d`/`3d` around `MoveShape` with peer collisions and sensor passthrough; moved vehicles to in-solver wheel constraints; upgraded ragdolls to native `SwingTwist` and velocity feedforward; upgraded soft bodies with geodesic LRA, backstops, and split-impulse coupling; and tightened `baryx-vhacd` to produce `FastSimdSat` outer hulls.

### Added

- **Debug draw, solid triangles, stats & 1-ULP state diff (`baryx-core`, `baryx-2d`, `baryx-3d`, extensions)**: Added `DebugColorMode`, `DebugShapeMode`, outward-wound `DebugDraw::triangle` callbacks, `debug_draw_in_bounds`, `debug_draw_relative_to` across worlds and all extensions, `WorldStats2d`/`3d`, `StepProfile2d`, and offline `diff_world_state_2d`/`2d_f64`/`3d`.
- **2D live material & joint-collision mutators (`baryx-2d`)**: Added in-place `set_shape_material` (zero contact flicker) and `set_joint_collide_connected`.
- **Bilingual documentation (`README`, `docs`, `website`)**: Added full Simplified Chinese documentation (`README.zh-CN.md`, `docs/host-integration.zh-CN.md`, and Starlight `/zh-cn/` guides and Playground).

### Fixed

- **macOS parallel zero-allocation steps (`baryx-core`)**: Pre-warmed persistent OS synchronization primitives in `ResidentThreadPool` so macOS parallel steps sustain zero steady-state heap allocations.
- **Character stair-lip & sharp-ledge regressions (`baryx-character`)**: Preserved grounded support across passive stair-lip rolls and fell back to uninflated down-sweeps on sharp unwalkable ledge corners.
- **Solver, narrowphase, CCD, buoyancy & binary precision (`baryx-2d`, `baryx-3d`, `baryx-geom2d`, `baryx-geom3d`, `verim`)**: Fixed rolling sphere/capsule sink, tiny-inertia `SymMat3` precision, needle-triangle contacts, sleeping `HalfSpace` sensors, mirrored convex-hull binary round-trips, seabed buoyancy sleep, thin-wall speculative occlusion, and rotating-tumbler skin-carry.

## [0.2.0] - 2026-12-25

### Breaking Changes

- **Relative `World2dF64::shift_origin` (`baryx-2d`)**: `World2dF64::shift_origin(delta)` now shifts by a relative displacement `delta: DVec2` to match `World2d`, `World3d`, and `World3dF64`; use `World2dF64::set_origin(new_origin)` for absolute destination origins.

### Added

- **XPBD soft bodies (`baryx-softbody`, feature `softbody`)**: Added `#![no_std]` + `#![forbid(unsafe_code)]` cloth and volumetric Neo-Hookean soft bodies with two-way rigid coupling and CoW rollback.
- **Pure-Rust convex decomposition (`baryx-vhacd`, feature `vhacd`)**: Added `#![no_std]` + `#![forbid(unsafe_code)]` `decompose_mesh` and `decompose_trimesh` producing deterministic SAT-ready `ConvexHull3d` sets.
- **Binary world persistence (`baryx-core`, `baryx-2d`, `baryx-3d`)**: Added BLAKE3-verified `BARYXWLD` v1 `encode_binary_state` / `decode_binary_state` across `World2d`, `World2dF64`, `World3d`, and `World3dF64`.
- **Netcode reconciliation & snapshot ergonomics (`baryx-core`, `baryx-2d`, `baryx-3d`, `baryx-character`, `baryx-vehicle`)**: Added `reconcile_body_state` (`ReconcilePolicy` / `ReconcileOutcome`), `BodyChangeFlags`, read-only snapshot pose inspection, and `recycle_snapshot`.
- **3D shapes, buoyancy, breakable/mechanical joints & motorcycles/tracked vehicles (`baryx-geom3d`, `baryx-3d`, `baryx-vehicle`)**: Added `HalfSpace3d`, `TaperedCapsule3d`, `MutableCompoundShape3d`, `BuoyancySurface3d`, breakable joints (`JointBrokenEvent`), `Gear`/`RackAndPinion`/`Pulley` joints, `MotorcycleController3d`, and `TrackedVehicleController3d`.
- **Double-precision `verim` algebra & dyadic quantization (`verim`)**: Added `DVec4`, `DQuat`, `DMat3`, `DMat4`, `SymMat3F64`, `Transform3F64`, and `quantize_dyadic_i64` / `dequantize_dyadic_i64`.

### Changed

- **3D 8-wide SIMD rigid joints & QBVH4 triangle meshes (`baryx-geom3d`, `baryx-3d`, `baryx-2d`)**: Ported the 8-wide SIMD rigid joint solver to `baryx-3d`, upgraded `CookedMeshBlob` to a 64-byte quantized QBVH4 with dedicated box-triangle SAT (`2.14x` faster `3D-MeshDrop-4k`, `1.69x` faster `3D-RayMesh-128k`), and unified 2D/3D penetration-budget CCD.

### Fixed

- **Rolling bullets, rotating tumblers & `f64` queries (`baryx-2d`, `baryx-3d`)**: Fixed CCD penetration-budget over-consumption on tiled floors, rotating-tumbler skin-carry loss, `World3dF64` unified articulation ray/shape casts at 100 km+, and `World2dF64::restore_snapshot` interpolation pose reset.

## [0.1.0] - 2026-12-24

Initial release of the `#![no_std]` deterministic 2D/3D Baryx physics workspace (`baryx`, `baryx-2d`, `baryx-3d`, `baryx-geom2d`, `baryx-geom3d`, `baryx-core`, `baryx-foundation`, `baryx-character`, `baryx-vehicle`, `baryx-ragdoll`, and standalone `verim`).

### Added

- **Cross-ISA & worker-count deterministic engines (`baryx-2d`, `baryx-3d`)**: Added dimension-isolated `World2d` / `World3d` (plus opt-in `World2dF64` / `World3dF64`) with bit-identical simulation across `Scalar4`, `Sse2`, `Avx2` (8-wide), `Neon`, `Wasm128`, and 1–16 worker threads, TGS Soft substeps, speculative/bullet CCD, sleeping islands, `CommandBuffer`, `QueryView`, `shift_origin`, `moved_bodies()`, `DebugDraw`, background static chunk streaming, and Featherstone `ArticulationTree`s (`articulation`).
- **Zero-allocation rollback & scheduling (`baryx-foundation`, `baryx-core`)**: Added generational `IdPool` handles, 4-wide SAH BVH4 trees, `PagedCowVec` snapshots, `RollbackRing`, BLAKE3 `state_digest`, and pluggable `TaskScheduler` (`InlineScheduler`, `ScopedThreadScheduler`).
- **2D & 3D stateless geometry (`baryx-geom2d`, `baryx-geom3d`)**: Added convex primitives, compounds, scaled shapes, heightfields, `VoxelGrid3d`, `TriMesh3d` (`CookedMeshBlob` ghost-edge welding), raycasts (`started_inside`), point projection, overlaps, and linear/nonlinear convex sweeps.
- **Gameplay extensions (`baryx-character`, `baryx-vehicle`, `baryx-ragdoll`)**: Added `CharacterVirtual2d`/`3d`, `VehicleController3d`, and `RagdollPool3d` / `ArticulatedRagdoll3d`.
- **Standalone deterministic math (`verim`)**: Added `#![no_std]` zero-allocation, zero-dependency `f32`/`f64` linear algebra, 5-backend `Simd` with transcendentals, `DeterministicFpGuard`, and smallest-three quaternion quantization (`MSRV 1.85`; workspace `MSRV 1.88`).

[Unreleased]: https://github.com/Latias94/baryx/compare/v0.8.0...HEAD
[0.8.0]: https://github.com/Latias94/baryx/compare/v0.7.0...v0.8.0
[0.7.0]: https://github.com/Latias94/baryx/compare/v0.6.0...v0.7.0
[0.6.0]: https://github.com/Latias94/baryx/compare/v0.5.1...v0.6.0
[0.5.1]: https://github.com/Latias94/baryx/compare/v0.5.0...v0.5.1
[0.5.0]: https://github.com/Latias94/baryx/compare/v0.4.0...v0.5.0
[0.4.0]: https://github.com/Latias94/baryx/compare/v0.3.0...v0.4.0
[0.3.0]: https://github.com/Latias94/baryx/compare/v0.2.0...v0.3.0
[0.2.0]: https://github.com/Latias94/baryx/compare/v0.1.0...v0.2.0
[0.1.0]: https://github.com/Latias94/baryx/releases/tag/v0.1.0
