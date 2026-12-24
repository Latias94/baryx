# ADR-0016: Infinite Planes, Tapered Capsules, Mutable Compounds, Buoyancy, and Wide 3D Joints

- **Status**: Accepted
- **Date**: 2026-12-25
- **Refines**: ADR-0005, ADR-0006, ADR-0007, ADR-0011, ADR-0014

## Context & Decision Drivers
- Infinite ground/water planes cannot safely live in finite `f32` BVH4 AABBs without degrading SAH
  splits or overflowing `f64-world` coordinates; character torsos and destructible props need
  tapered capsules and in-place compound editing without reconstructing bodies from scratch.
- Large 3D joint networks (`3D-JointGrid-10k`, `3D-OneIsland-4k`) and dense `TriMesh` terrain
  (`3D-MeshDrop-4k`, `3D-RayMesh-128k`) require wide-SIMD joint solving, quantized mesh acceleration,
  and dedicated box-triangle SAT to remain competitive while preserving 0-bit cross-ISA parity.
- Gameplay scenes frequently need submerged-volume buoyancy, force/torque breakable joints, and
  built-in mechanical couplings (`Gear`, `RackAndPinion`, `Pulley`) with exact rollback support.

## Decision Outcome
1. **Dedicated `HalfSpace3d` registry, `TaperedCapsule3d`, and `MutableCompoundShape3d`**:
   - Store `HalfSpace3d` shapes in a dedicated world plane registry outside finite BVH4 bounds,
     evaluating plane signed distance in `f64` on `World3dF64`, supporting swept CCD, articulations,
     and spatial queries while rejecting `HalfSpace3d` inside compound children.
   - Add `TaperedCapsule3d` (analytic frustum + buried-cap filtering) and `MutableCompoundShape3d`
     with `CompoundChildId` incremental add/remove/re-mass updates and zero-allocation rollback
     replays when destructible props shed child shapes.
2. **Deterministic submerged-volume buoyancy (`baryx-3d`)**:
   - Provide `BuoyancySurface3d` / `BuoyancySurface3dF64` computing exact or clipped submerged volume,
     buoyancy center, and energy-passive linear/angular water drag impulses (`BuoyancyResult3d`)
     directly against rigid bodies while skipping infinite `HalfSpace3d` surfaces.
3. **8-wide 3D rigid joints, breakable joints, mechanical couplings, and QBVH4 TriMesh**:
   - Port the 8-wide SIMD rigid joint kernel to `baryx-3d` (covering spherical/revolute/distance
     paths with width-invariant 1/4 spherical stiffness cap, small-island grouping, and anisotropic
     inertia refresh), bringing `3D-JointGrid-10k` and `3D-OneIsland-4k` cleanly under stability
     gates while keeping `W8 == W4 == Scalar4` bit-identical.
   - Add `break_force` / `break_torque` thresholds emitting deterministic `JointBrokenEvent`s, plus
     built-in `GearJoint3d`, `RackAndPinionJoint3d`, and `PulleyJoint3d` with soft-reconcile and
     CCD phase tracking.
   - Upgrade `CookedMeshBlob` acceleration to a 64-byte quantized 4-wide QBVH4 with 4-triangle SIMD
     prefiltering, direct `closest_ray_f64` world wiring, and a dedicated Box-Triangle SAT path with
     `f64` cancellation fallback.

## Consequences & Trade-offs
- **Gains**: Unlocks 12/16 Tier-1 3D benchmark pass rate (sole #1), doubles `3D-MeshDrop-4k` and
  `3D-RayMesh-128k` throughput, and closes key gameplay geometry and joint gaps without breaking
  determinism or steady-state zero allocations.
- **Costs**: Plane registry adds an $O(P)$ plane loop per narrowphase/query (fast for typical small
  counts of infinite planes); quantized QBVH4 requires deterministic rebuild during mesh cooking.

## Considered Options
- **Dedicated plane registry + 64B QBVH4 + wide 3D joint kernel**: Selected to preserve BVH4 quality
  and cache density while eliminating 3D joint and dense mesh bottlenecks.
- **Huge finite proxy AABBs for planes & scalar-only 3D joints**: Rejected because giant AABBs poison
  broadphase SAH splits and scalar 3D joints stall on 10k-body joint grids.
