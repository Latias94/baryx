# ADR-0008: Two-Tier CoW Rollback, Deterministic Events, and Modular Extension Seams

- **Status**: Accepted (partially superseded by [ADR-0021](0021-zero-lock-ownership-and-clean-slate-rollback.md))
- **Date**: 2026-12-23

## Context & Decision Drivers
- 60 Hz GGPO rollback netcode requires sub-millisecond, zero-allocation snapshot capture/restore
  covering every piece of state that influences future ticks (warm-start impulses, sleep timers,
  island order, color masks, `IdPool` freelists, generations, and gameplay latches). Full-world
  serialization (e.g. 488 KB–140 MiB in Rapier) causes rollback death spirals on large worlds.
- Parallel narrowphase callbacks mutating external `Mutex` state break 1-vs-N thread determinism
  and leak state outside snapshots.
- Host engines (`nara`, Bevy, custom) need zero-scan ECS transform sync, rollback-safe gameplay
  modules (`CharacterVirtual`, `OneWaySurface`, `Vehicle`, `Ragdoll`), offline asset cooking, and
  extensibility without bloating the core solver.

## Decision Outcome
1. **Two-Tier CoW zero-allocation rollback ring & canonical BLAKE3 digest**:
   - **Tier 0 ($O(1)$ shared immutable / CoW)**: `Arc<ShapeAsset>`, `Arc<StaticChunkBvh4>`,
     `PagedCowVec<Bvh4Node, 32>` static TLAS, `PagedCowVec<BodySlot, 256>`, and immutable
     `Arc<SleepingSetSlab>` islands. Capturing Tier 0 copies ~64 B of handles + `static_epoch`;
     restoring when epochs match is a 0-ns no-op (~100 ns pointer swap after static edits).
   - **Tier 1 (pre-allocated in-place POD ring buffer)**: flat contiguous copies of `Awake`/`Disabled`
     `SolverSet`s, dynamic `BodySim`/`BodyState`, inline + `Slab{2,4,8}` manifolds, warm-start
     impulses, intrusive `IslandGraph`, `body_color_mask` & color lists, dynamic/kinematic trees,
     `static_{contact,joint}_heads`, `IdPool` min-heaps, and registered `WorldExtension` POD slabs.
     Steady-state capture/restore performs **0 heap allocations** (~14 KB for a 2D fighter with 20k
     static tiles; ~750 KB for 4,900 3D boxes at 90% sleep).
   - Built-in `canonical_digest(Semantic | ExactInternal, entity_order_key)` hashes finite,
     `+0.0`-canonicalized state via BLAKE3; two-chokepoint `Quarantine` NaN firewall isolates
     non-finite inputs/outputs before they enter `Bvh4` or corrupt digests.
2. **Deterministic event stream, lock-free hooks, and zero-scan ECS sync**:
   - Emit `ContactBegin/End/Hit`, `SensorBegin/End`, `JointThreshold`, `Quarantined`, and
     `MovedBodies` (`BodyMoveRecord` carrying `body_id`, `user_data`, `prev_transform`, `transform`,
     velocities, and sleep/teleport flags) into contiguous, canonically sorted buffers.
   - Support read-only spatial query predicates (`cast_ray_with_predicate`), stateless
     `PureParallelContactFilter` (`&self`), built-in Tier-1 per-contact `latch_state: u32`
     (lock-free, 1-vs-N deterministic, auto-rollback `OneWaySurface`), and an opt-in
     `contact_id`-sorted serial `ENABLE_PRE_SOLVE` pass.
   - `BodyWriteBatch` + `apply_batch_ordered` enable single-pass deterministic ECS push sync.
3. **Seven clean AAA extension seams (zero cost when unused)**:
   - Standalone `baryx-geom2d`/`baryx-geom3d` + `StaticScene` + versioned `CookedAsset` binary blobs
     (`magic + version + endianness + blake3 + alignment`).
   - `CustomConvexShape` trait escape hatch routed into Shrunken-Core GJK/EPA.
   - `UserConstraint` (`prepare_substep` / `solve_rows` producing 1–6 scalar Jacobian rows on
     `&[BodyId]`, participating natively in 32-color `ConstraintGraph` and TGS Soft substeps).
   - `WorldExtension` trait (`on_shift_origin`, `capture_tier1`, `restore_tier1`,
     `encode_deterministic`) making any gameplay module (`CharacterVirtual`, `TireJoint` Vehicle,
     `DISABLED_SET` rollback-safe `RagdollAsset3d`, `Areas`, or custom user physics) automatically
     rollback-safe, origin-rebase-safe, and hashable.
   - Zero-GPU `DebugRenderer` trait + deterministic binary `Recording`/`RecPlayer`.
   - Phase-3 parallel $O(N)$ `ArticulatedSolverTree` (Featherstone ABA / sparse tree $LDL^T$) seam
     running independent trees in parallel without serial worker-0 bottlenecks.

## Consequences & Trade-offs
- **Gains**: 20×–250× smaller snapshots than full-world serialization; rollback-compatible
  ragdolls/vehicles/one-way platforms; ~75% less ECS bridge glue in `nara`; clean AAA extensibility
  without OOP inheritance bloat.
- **Costs**: Static mutations bump `static_epoch` and CoW-copy touched 4 KB pages; `WorldExtension`
  authors must keep rollback state in flat POD slabs.

## Considered Options
- **Two-Tier CoW POD ring + sorted `EventSink` + `WorldExtension` seams**: Selected for 60 Hz GGPO
  budgets, strict 1-vs-N determinism, and zero-cost modularity.
- **Full-world `serde` / `memcpy` snapshots**: Rejected due to multi-megabyte per-frame copies and
  rollback death spirals in large worlds.
- **Arbitrary mutable parallel narrowphase callbacks**: Rejected due to `Mutex` contention,
  thread-order non-determinism, and un-snapshotted side effects.
