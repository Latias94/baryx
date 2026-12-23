# ADR-0011: Open-World Streaming, Three-Layer Shape Lifecycle, CookedMeshBlob, and ScaledShape

- **Status**: Accepted
- **Date**: 2026-12-23
- **Refines**: ADR-0002, ADR-0004, ADR-0005, ADR-0006

## Context & Decision Drivers
- Inlining heavy or `Arc`-backed geometry inside Tier-1 per-frame shape records bloats GGPO
  snapshots and causes hundreds of thousands of `Arc` atomic refcount operations per second.
- Real host engines (`nara`) detach, replace, re-filter, and re-type bodies/shapes at runtime, mount
  and unmount streamed static terrain chunks off-thread, and instantiate mirrored/scaled meshes.
- Wrapping `World3d` in a single-origin `f32` adapter loses sub-millimeter motion when two active
  islands sit 50 km apart, and naively demoting a 50 km ray origin before chunk traversal collapses
  millimeter surface separation into identical `f32` distances.

## Decision Outcome
1. **Three-layer Shape representation & unified lifecycle transactions**:
   - Separate **Tier-0 immutable Geometry Assets** (`ConvexHull`, `TriMesh`, `HeightField`,
     `Compound`, `CustomConvex`, `CookedMeshBlob`), **Shape Instances** (independent generation,
     asset handle, `BodyId`, local pose, scale, material, filter, sensor, user data), and
     **versioned Runtime Proxies** (BVH leaf, contact/subshape cache).
   - Provide full transactional mutators (`detach_shape`, `replace_shape`,
     `set_shape_{local_transform,filter,sensor,material,density}`, `set_body_type`, `set_enabled`,
     `set_kinematic_target`, `LockedAxes3d(u8)`, `apply_{force,impulse}_at_point`,
     `apply_{torque,angular_impulse}`, `set_joint_collide_connected`) routed through one validation,
     cache-invalidation, mass/inertia recomputation (zeroing mass cleanly when the last solid shape
     detaches), `SolverSet` migration, and island-wake pipeline.
   - Reconcile thickness validation cleanly: `MIN_SHAPE_THICKNESS_3D = 0.005 m` is an explicit
     absolute lower bound independent of mutable `SolverConfig::linear_slop`.
2. **Authoritative `WorldCore<P: WorldPos>` & far-distance `f64` chunk ray rebasing**:
   - Implement `World3d` (`Vec3`) and `World3dF64` (`DVec3`) over one internal sealed `WorldPos3`
     abstraction (never wrapping an `f32` world around a single mutable origin), achieving 100% API
     parity, pairwise `f64 -> f32` narrowphase/solver subtraction anchored to the 256 m discrete
     grid, direct `DVec3::offset(delta_pos)` integration, and `DVec3` query hits/point impulses.
   - For `StaticChunkBvh4_3d` raycasts in `f64-world`, clip the ray to each candidate chunk's entry
     interval `t_enter` in `f64`, rebase the local ray origin near the chunk for `f32` SIMD BLAS
     traversal, and reconstruct `t_global = t_enter + t_local` in `f64` before global comparison.
3. **Deterministic chunk streaming, `CookedMeshBlob`, `HeightField`, and `ScaledShape`**:
   - Build immutable `StaticChunkBlob`s off-thread via `prepare_static_chunk`; commit or unload at
     tick boundaries sorted by `(tick, chunk_key, revision)` independent of I/O completion order,
     waking dependent sleeping islands on unload and retaining old chunk `Arc`s in active snapshots.
   - Version `CookedMeshBlob` with `(magic, schema_ver, endianness, align, blake3, cook_params_ver)`
     and an extensible section directory storing vertices, triangles, stable original `SubShapeId`
     mapping (invariant to BVH/SIMD repacking), BLAS, quantized `edge_angles`, and 1-ring cross-chunk
     ghost halos. Document Baryx's explicit tested non-manifold (`>= 3`-triangle) edge rule
     independently rather than attributing it to Jolt's conservative all-active policy.
   - Define `HeightField` grid row/column convention, cell diagonal, hole mask, materials, edge
     activity, and `(cell_x, cell_z, tri)` subshape encoding.
   - Enforce a deterministic `ScaledShape` matrix: reject zero/non-finite/sub-thickness scales; on
     odd negative axes (`det(S) < 0`) flip triangle winding, remap edge indices/active bits, and
     transform normals by normalized inverse-transpose; re-evaluate or conservatively bypass baked
     `edge_angles` under non-uniform scale; assign mirror ownership to one layer (Baryx) so host
     adapters do not double-flip.

## Consequences & Trade-offs
- **Gains**: Zero `Arc` refcount churn during rollback; exact sub-mm physics simultaneously at 0 m
  and 100,000 km; load-order-independent open-world streaming; mirror-safe instanced meshes.
- **Costs**: Adds chunk revision bookkeeping and non-uniform scale handling on mesh dihedral edges.

## Considered Options
- **Three-layer shapes + sealed `WorldPos` + `f64` chunk-entry rebasing**: Selected to unify `f32`
  and `f64-world` APIs while hitting 60 Hz rollback and 100,000 km precision budgets.
- **Single-origin `World3d` wrapper for `World3dF64`**: Rejected because distant islands freeze at
  3.9 mm `f32` ULP and per-client origins break multiplayer determinism.
