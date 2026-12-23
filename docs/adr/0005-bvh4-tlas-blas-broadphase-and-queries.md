# ADR-0005: 128-Byte Bvh4 Broadphase, TLAS/BLAS Static Chunks, and Deterministic Queries

- **Status**: Accepted
- **Date**: 2026-12-23

## Context & Decision Drivers
- Open worlds require sub-millisecond raycast/shapecast storms with 32-bit bilateral collision
  filtering (`memberships & filters`), off-thread terrain chunk streaming, zero overhead for static
  and sleeping proxies, and lock-free concurrent queries from `&World`.
- Rebuilding a single flat static tree in DFS pre-order shifts child indices across every right-hand
  node and shatters CoW snapshot page sharing; similarly, storing global `f32` coordinates in
  `World3dF64` broadphase causes ray-slab cancellation past ~100 km.
- Jolt's concurrent atomic-write / non-atomic-SIMD-load `QuadTree` is UB under Rust/LLVM, while
  atomic scalar bounds loads cause false CAS contention and ~3× slower traversal.

## Decision Outcome
1. **128-byte 4-wide SoA `Bvh4` node layout**:
   - **3D `Bvh4Node3D` (`#[repr(C, align(64))]`, 128 B = 2 cache lines)**: `6×[f32; 4]` AABBs
     (96 B), `child_id: [u32; 4]` (16 B; flags `IS_LEAF`, `MOVED`, `ALL_FILTERS_OPEN`), and
     `memberships: [u32; 4]` (16 B). Cold `parents[]`, `proxies[]`, and `node_filters: Vec<[u32; 4]>`
     live separately; bilateral BVTT reads `node_filters` only when `!ALL_FILTERS_OPEN`.
   - **2D `Bvh4Node2D` (`#[repr(C, align(64))]`, 128 B)**: stores `4×[f32; 4]` AABBs (64 B),
     `child_id: [u32; 4]` (16 B), `memberships: [u32; 4]` (16 B), and `filters: [u32; 4]` (16 B)
     inline with zero cold filter lookup.
   - Growable slab/Vec storage eliminates fixed-pool abort crashes.
2. **Two-level static broadphase (TLAS + chunk-local BLAS)**:
   - Off-thread `prepare_chunk(&[Bounds]) -> Arc<StaticChunkBvh4>` builds an immutable binned-SAH
     `Bvh4` in **chunk-local `f32` coordinates** anchored to a discrete global `f64` chunk origin.
   - The static TLAS (`PagedCowVec<Bvh4Node, 32>`, 32 × 128 B = 4 KB page) indexes chunk handles and
     loose static bodies. Attaching a chunk never rewrites BLAS indices, preserving $O(1)$ CoW
     snapshots and sub-millimeter `World3dF64` raycasts at >100 km.
3. **Mode-A double-buffered dynamic/kinematic trees & zero-duplicate dual-tree BVTT**:
   - Dynamic and kinematic trees use Mode-A double buffering: an immutable `front` snapshot served
     lock-freely to concurrent `&World` queries via aligned non-atomic SIMD loads (100% Miri-clean),
     paired with a mutable `back` buffer for stepping. Disabled and sleeping proxies never enter
     dynamic dirty lists.
   - Adaptive maintenance: sparse updates (`< 1/16` moved) use partial refit / SAH re-insertion;
     high churn (`> 35%` moved or SAH bloat) switches to parallel median/Morton full rebuild into
     DFS pre-order for linear backwards SIMD refit.
   - Dual-tree BVTT (`SelfPairsTask` over the 6 unordered child pairs `(i < j)` of moved nodes +
     `CrossPairsTask` from 64–128 BFS seeds) produces zero duplicate pairs, followed by canonical
     parallel sort on `(min_shape_id, max_shape_id, child_idx)` before narrowphase.
   - `world.sync_queries()` flushes dirty user transforms into `front` so mid-step gameplay queries
     (areas, vehicles, characters) observe fresh poses without touching broadphase internals.
4. **Single-pass deterministic spatial queries**:
   - Raycasts, shapecasts, and point projections prune strictly on `node_t_min > best_t` (never
     `>=`) and break equidistant ties deterministically by `(caller_tie_key, shape_id, subshape_id)`.
   - `baryx-geom2d::StaticScene2d` and `baryx-geom3d::StaticScene3d` expose standalone immutable
     `Bvh4` scenes with zero dynamics overhead.

## Consequences & Trade-offs
- **Gains**: ~1.7–2.2× faster raycast/shapecast storms than BVH2; internal-node bilateral layer
  pruning; $O(1)$ CoW chunk rollback; 100% Miri-clean lock-free `&World` queries; eliminates
  two-pass query tie-breaking overhead.
- **Costs**: Concurrent mutations while `&World` readers are active queue through command buffers
  and commit at sync points rather than mutating live tree nodes in place.

## Considered Options
- **128 B `Bvh4` + Static TLAS/BLAS + Mode-A Double Buffer**: Selected for raycast throughput, CoW
  integrity, `f64` ray precision, and Rust memory-model soundness.
- **Mode-B live atomic widening (`AtomicU64` bounds)**: Rejected due to false CAS contention, ~3×
  slower traversal, and redundancy with Mode A + command buffers.
- **Single unified BVH (Rapier style)**: Rejected because it lacks internal layer pruning and moves
  the tree out during deferred optimization, blocking mid-step queries.
