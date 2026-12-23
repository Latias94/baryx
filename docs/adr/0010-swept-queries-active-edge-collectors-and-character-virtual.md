# ADR-0010: Swept Shape Queries, Active-Edge Collectors, and CharacterVirtual Contract

- **Status**: Accepted
- **Date**: 2026-12-23
- **Refines**: ADR-0005, ADR-0006

## Context & Decision Drivers
- AAA kinematic characters (`CharacterVirtual`), swept-cylinder vehicle suspensions, and Tier-1/2
  continuous collision detection all require convex shape sweeps, predictive contact gathering,
  bounded penetration recovery, and ghost-free surface normals.
- Centroid raycast + minimum-radius pullback CCD misses grazing thin walls and off-center compound
  extents; returning only a single `normal` without `subshape`, `surface_normal`, dual witnesses, or
  hit-rejection forces host engines to issue redundant `cast_ray_all` traversals.
- Flushing an internal-edge collector per static body (`OnBodyEnd`) fails to weld internal seams
  across compound children, adjacent static bodies, or neighboring streamed terrain chunks.

## Decision Outcome
1. **Unified geometric & world query primitives**:
   - Expose stateless primitives in `baryx-geom2d` / `baryx-geom3d` and epoch-coherent world queries
     on `QueryView` / `StaticScene`: `cast_ray`, `cast_shape` (linear convex sweep),
     `cast_shape_nonlinear` (rotational conservative advancement with bounded iterations),
     `collide_shape` (predictive `separation > 0` + penetrating `separation < 0` manifolds),
     `overlap_shape`, `project_point`, and `solve_planes`.
   - Pair these with world dynamics helpers `velocity_at_point` and `inverse_mass_at_point`
     (respecting locked axes and world inverse inertia) for moving platforms, wheels, and pushing.
   - Standardize `QueryFilter { collision, exclude_sensors, exclude_body, body_types }` and
     rejectable hit collectors so callers can discard non-walkable hits during a single BVH walk.
   - Share `cast_shape` / `cast_shape_nonlinear` directly as Tier-1/Tier-2 Bullet CCD swept TOI
     (replacing centroid-ray pullback).
2. **Rich, extensible hit results (`#[non_exhaustive]`)**:
   - Return `ShapeCastHit{2d,3d}` and `RayHit{2d,3d}` carrying `body`, `shape`, `subshape`,
     `feature`, `material`, `fraction` (`[0, 1]` on displacement, distinct from ray `t`),
     `witness_query`, `witness_target`, `contact_normal`, `surface_normal` (post-ActiveEdges),
     `separation`, `status` (clear handling of initial overlap, separating motion, zero motion,
     iteration cap), and `back_face`, with normal fixed from target toward query body.
   - Use canonical finite float total ordering (never raw signed `to_bits()` on negative depths)
     broken deterministically by `(shape_id, subshape_id, feature_id)`.
3. **Moving-body internal-edge welding & `CharacterVirtual` pipeline**:
   - Apply `ActiveEdges::FixNormal` with movement-direction hints during casts and contacts, and
     scope `InternalEdgeRemovingCollector` flush to the **moving query or dynamic body** so seams
     weld across compounds, multi-body tiles, and chunk boundaries under explicit material/layer
     compatibility rules.
   - Structure `CharacterVirtual` (2D platformer/top-down & 3D) as a pure consumer of `QueryView` +
     `CommandBuffer`: predictive `collide_shape` -> bounded penetration recovery -> active-edge /
     internal-edge filtering -> `solve_planes` -> `cast_shape` -> slope/ground evaluation + moving
     platform carry (`v + w x (p - com)`) -> eligible `walk_stairs` & `stick_to_floor` (never
     canceling active jumps) -> ordered push impulses via `CommandBuffer`.

## Consequences & Trade-offs
- **Gains**: One swept-shape kernel powers characters, vehicle wheels, and thin-wall CCD; eliminates
  host fallback `cast_ray_all` loops; enables rollback-safe, parallelizable character updates.
- **Costs**: Rich hit structs and moving-body edge collectors add bounded scratch buffer state.

## Considered Options
- **Unified convex cast/collide + moving-body collector + query-only `CharacterVirtual`**: Selected
  for zero-duplication reuse across CCD, vehicles, and 2D/3D characters.
- **Per-static-body collector flush & centroid-ray CCD**: Rejected because it fails cross-chunk
  welding and misses grazing thin-wall impacts.
