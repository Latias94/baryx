# ADR-0017: Deterministic XPBD SoftBody and Two-Way Rigid Coupling

- **Status**: Accepted (partially superseded by [ADR-0021](0021-zero-lock-ownership-and-clean-slate-rollback.md))
- **Date**: 2026-12-25
- **Refines**: ADR-0003, ADR-0008, ADR-0012

## Context & Decision Drivers
- Interactive cloth (banners, nets, sails) and deformable tetrahedral props (cushions, tires,
  destructible jelly) require two-way momentum exchange with rigid bodies, steady-state zero
  allocations, and bit-exact rollback—capabilities outside rigid-body joint chains alone.
- Adding soft-body simulation must preserve dimension isolation (`baryx-2d` unaffected),
  `#![no_std] + alloc`, `#![forbid(unsafe_code)]`, optional `f64-world`, and cross-ISA determinism.

## Decision Outcome
1. **Dedicated `baryx-softbody` crate at DAG depth 4 (`baryx::softbody`)**:
   - Implement `SoftBodyAsset3d` (immutable topology and rest metrics: `DistanceConstraint3d`,
     `BendingConstraint3d`, `VolumeConstraint3d`, plus deterministic graph-colored constraint batches)
     and `SoftBodyController3d` / `SoftBodyController3dF64` (mutable particle state, pins, and
     rollback snapshot buffers).
   - Keep `baryx-softbody` strictly `#![no_std] + alloc` and `#![forbid(unsafe_code)]`, depending
     only on `baryx-foundation`, `baryx-core`, `baryx-geom3d`, and `baryx-3d`.
2. **Deterministic XPBD integration and substep-consistent two-way rigid coupling**:
   - Solve distance, dihedral bending, and Neo-Hookean tetrahedral volume constraints using
     deterministic graph-colored XPBD with $h^2$-scaled compliance overflow guards, coincident
     rest-direction fallbacks, and bounded inversion recovery iterations.
   - Register the controller as a `WorldExtension` to capture/restore full particle state alongside
     rigid rollback snapshots and binary `BARYXWLD` checkpoints; apply substep-consistent rigid-body
     contact impulses using rotational sweep reach so fast spheres and spinning bodies bounce off
     cloth/softbodies with zero energy drift and zero steady-state allocations.

## Consequences & Trade-offs
- **Gains**: Delivers bit-exact, rollback-safe, two-way coupled cloth and volumetric soft bodies
  with zero allocations per step while keeping core `baryx-3d` lean for hosts that do not opt in.
- **Costs**: Soft-body particle counts are bounded per controller for predictable 60 Hz budgets;
  self-collision spatial hashing remains opt-in per workload cost profile.

## Considered Options
- **Separate `baryx-softbody` crate coupled via `WorldExtension`**: Selected so rigid-only builds
  pay zero compile/binary cost while soft-body hosts get native rollback and binary persistence.
- **Embedding soft bodies inside `baryx-3d`**: Rejected to avoid bloating `baryx-3d` and coupling
  XPBD particle pools into rigid-body `SolverSets`.
