# ADR-0003: Six-Crate Split-Orchestration DAG for 2D and 3D Unification

- **Status**: Accepted
- **Date**: 2026-12-23

## Context & Decision Drivers
- `baryx` must support both 2D and 3D physics with first-class quality, allow both to coexist in a
  single binary (editors, 2.5D games, benchmarks), and simultaneously enforce strict shipping
  isolation (2D-only profiles compile zero 3D code; 3D-only profiles compile zero 2D code).
- Standalone host subsystems (picking, navmesh baking, audio occlusion, stateless character queries)
  require pure geometry and `StaticScene` queries without pulling in the dynamics solver.
- Compiling one shared source tree twice via `#[cfg(feature = "dim2/dim3")]` creates hundreds of
  conditional guards, breaks `cargo publish` and doctests, and hurts IDE analysis; conversely, a
  9-crate serial chain slows builds and leaks internal boundaries.

## Decision Outcome
1. **Six-crate core DAG (max depth = 3) + optional thin `baryx` facade**:
   - `baryx-foundation` (`#![no_std] + alloc`): Route-A POD math, `SimdBackend`, Cephes trig,
     `DeterministicFpGuard`, `Bvh4`, `PagedCowVec`, `IdPool`, `CanonicalHasher`, `DeterminismLog`.
   - `baryx-core` (`#![no_std] + alloc`, depends on `baryx-foundation`): non-generic orchestration
     (~65% of code: `IdPool`, `BodySlot`, intrusive `IslandGraph`, 32-color `ConstraintGraph`,
     `TaskScheduler`, `StepSession`, `StageSync`, CoW rollback engine) + thin data-only
     `WorldCore<D: DimSpec>` (~35%).
   - `baryx-geom2d` & `baryx-geom3d` (`#![no_std] + alloc`, depend ONLY on `baryx-foundation`):
     stateless shapes, SAT/GJK/EPA, ghost-edge baking, `StaticScene2d`/`StaticScene3d`,
     `SolvePlanes2`/`3`, and offline `CookedAsset` codecs.
   - `baryx-2d` (`baryx-core` + `baryx-geom2d`) & `baryx-3d` (`baryx-core` + `baryx-geom3d`):
     concrete `World2d`/`World3d` (+ additive `World2dF64`/`World3dF64`), concrete wide-SIMD TGS
     Soft solvers, CCD, and zero-cost opt-in gameplay modules (`one-way`, `character`, `vehicle`,
     `ragdoll`, `areas`, `tilemap`).
   - Root `baryx` crate: thin optional facade re-exporting `d2` (`baryx-2d`) and `d3` (`baryx-3d`).
2. **Split-Orchestration trait boundary (`DimSpec` data-only)**:
   - `DimSpec` declares only associated `Copy` POD layout types (`Pos`, `Vec`, `Rot`, `Aabb`,
     `BodySim`, `BodyState`, `ShapeData`, `ContactPayload`, `JointSim`) with zero hot-loop virtual
     or generic solver methods.
   - Concrete 2D and 3D narrowphase, wide-SIMD contact kernels, and joint Jacobians live directly in
     `baryx-2d` and `baryx-3d`, eliminating both code duplication in world management and
     monomorphization/trait-bound walls in hot kernels.
3. **Excluded auxiliary workspaces**:
   - Keep `tools/solver-lab/` (minimal single-threaded scalar solver sandbox) and `bench/`
     (cross-engine benchmark comparator) excluded from the root `Cargo.lock` so core dependencies
     remain minimal.

## Consequences & Trade-offs
- **Gains**: Parallel compilation of `baryx-core`, `baryx-geom2d`, and `baryx-geom3d` (and of
  `baryx-2d` and `baryx-3d`); standard `cargo publish --workspace` and `doctest = true`; strict
  2D/3D shipping isolation verified by `ci/check_boundaries.py`; zero `#[cfg(dim2/dim3)]`.
- **Costs**: ~300 LOC of explicit step-driver wiring in each of `baryx-2d` and `baryx-3d`.

## Considered Options
- **6-crate Split-Orchestration DAG**: Selected for parallel builds, clean 2D/3D coexistence and
  isolation, zero hot-loop trait overhead, and standalone geometry reuse.
- **Rapier-style `#[cfg(dim2/dim3)]` mirrored crates**: Rejected due to conditional-compilation
  fragility, symlink publish hacks, and inability to cleanly share one codebase without macro gates.
- **Full `Dimension`-generic solver trait**: Rejected because 2D (2-pt inline manifold, scalar
  inertia, `Rot2`) and 3D (8×4 multi-manifold slabs, `SymMat3`, `Quat`, central twist+2×2 friction)
  diverge fundamentally in register layout and SIMD math.
