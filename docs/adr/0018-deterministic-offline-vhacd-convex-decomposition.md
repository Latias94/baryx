# ADR-0018: Deterministic Pure-Rust Offline VHACD Convex Decomposition

- **Status**: Accepted
- **Date**: 2026-12-25
- **Refines**: ADR-0003, ADR-0006

## Context & Decision Drivers
- Dynamic concave props (arches, chairs, vehicles, destructible chunks) cannot collide as raw
  `TriMesh3d` dynamic bodies and must be decomposed into compound `ConvexHull3d` primitives.
- Relying on C++ VHACD bindings breaks Baryx's pure-Rust, `#![no_std] + alloc`, WASM-compatible,
  and deterministic cross-platform asset cooking guarantees.

## Decision Outcome
1. **Dedicated `baryx-vhacd` crate at DAG depth 3 (`baryx::vhacd`)**:
   - Provide `decompose_mesh(vertices, indices, &VhacdParams) -> Result<VhacdOutput, PhysicsError>`
     and `decompose_trimesh(&TriMesh3d, &VhacdParams)` depending strictly on `baryx-foundation` and
     `baryx-geom3d` (`#![no_std] + alloc`, `#![forbid(unsafe_code)]`, zero C++ dependencies).
2. **Deterministic voxelization, concavity splitting, and SAT-ready hull cooking**:
   - Validate all limits up front (`VhacdParams::validate`: resolution `16..=128`, `max_voxels <= 2,097,152`,
     `max_convex_hulls <= 256`, `max_vertices_per_hull <= 128`), voxelize using deterministic
     `FillMode::FloodFill` or `FillMode::SurfaceOnly`, recursively split along axis-aligned planes
     minimizing digital concavity, merge compatible hulls within budget, optionally shrink-wrap
     corners within one voxel diagonal, and cook final `ConvexHull3d` solids in canonical
     lexicographic order of first occupied cell.
   - Default `max_vertices_per_hull = 32` keeps cooked hulls well inside `baryx-geom3d`'s fast
     zero-EPA wide-SIMD SAT envelope (`(V, F, E) <= 128`).

## Consequences & Trade-offs
- **Gains**: Identical convex decomposition across Windows, Linux, macOS, and WASM with zero C++
  toolchain requirements and guaranteed valid `ConvexHull3d` output ready for compound shapes.
- **Costs**: Offline cooking allocates voxel grids proportional to `resolution^3` and is intended
  for asset build pipelines or loading screens rather than per-tick runtime loops.

## Considered Options
- **Pure-Rust `#![no_std]` voxel VHACD crate**: Selected for cross-ISA reproducibility, WASM
  support, and direct `ConvexHull3d` output tuned for Baryx's SAT fast path.
- **FFI wrapper around C++ V-HACD**: Rejected because it reintroduces C++ toolchains, platform
  floating-point divergence, and `unsafe` FFI boundaries.
