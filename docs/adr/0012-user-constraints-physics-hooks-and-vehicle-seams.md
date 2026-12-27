# ADR-0012: UserConstraint Lifecycle, Three-Tier PhysicsHooks, and Modular Vehicle Physics

- **Status**: Accepted (partially superseded by [ADR-0021](0021-zero-lock-ownership-and-clean-slate-rollback.md))
- **Date**: 2026-12-23
- **Refines**: ADR-0007, ADR-0008

## Context & Decision Drivers
- Exposing minimal placeholder `WorldExtension` and `UserConstraint` traits before defining their
  full execution contracts locks in breaking changes as soon as vehicles, areas, or custom AAA
  constraints are added.
- Wheeled vehicles with anti-roll bars and tracked vehicles couple more than two bodies (chassis +
  left/right wheels/ground bodies + shared track angular velocity) and require deterministic tire
  friction budgets across longitudinal slip and lateral slip angles.
- One-way platforms (`OneWaySurface`) fail if `latch_state` is stored exclusively on active solver
  manifolds, because disabling a contact drops the manifold and forgets the body is mid-passage on
  the next frame or across CCD.

## Decision Outcome
1. **Seven-stage `UserConstraint` lifecycle & versioned `WorldExtension` contract**:
   - Define `UserConstraint` as an extensible 1–6 scalar Jacobian row block (with multi-block
     logical constraints declaring explicit block order) executing seven deterministic stages:
     `collect_dependencies` (declaring K-body / `SolverOwner` write-sets), `prepare_step`,
     `prepare_substep` (Jacobians, effective mass, bias, softness, limits), `warm_start`,
     `solve_rows` (distinguishing biased push vs unbiased relax), `store_impulses`, and `on_removed`.
   - Keep scheduling, stable IDs, write-set coloring, and rollback storage in `baryx-core`, while
     concrete 2D/3D Jacobian math lives in `baryx-2d` / `baryx-3d`.
   - Complete `WorldExtension` with `schema_version`, deterministic registration order,
     `on_shift_origin`, bounded zero-alloc `capture_tier1` / `restore_tier1`, and
     `encode_deterministic` (included in `ExactInternal`); keep unstable extension internals sealed
     until v0.1 contract verification passes.
2. **Three-tier deterministic `PhysicsHooks` & persistent passage latches**:
   - **Tier 1 (Broadphase / Pair)**: `PureParallelContactFilter` (`&self`, read-only).
   - **Tier 2 (Manifold)**: `modify_solver_contacts` mutating only the current contact's solver
     output (`friction`, `restitution`, `tangent_vel`, disable) and its own exclusive latch slot.
   - **Tier 3 (Ordered Pre-Solve)**: opt-in `ContactId`-sorted serial hook for complex registered
     Tier-1 state transitions.
   - Persist `OneWaySurface` passage state (natural pass-through, explicit drop-through request,
     overlapping subshape identity) in a rollback-safe Tier-1 table whose lifetime spans geometric
     overlap and CCD evaluation — outliving disabled solver manifolds and clearing strictly on full
     separation, detach, replace, or destroy.
3. **Modular opt-in Vehicle physics (`vehicle` feature)**:
   - Execute wheel probing in a dedicated pre-island sampling phase after `sync_queries()`, sharing
     raycast, sphere-cast, and oriented cylinder-cast probes from ADR-0010.
   - Implement wheeled suspension, anti-roll bars (K-body write-set), dynamic ground reaction
     impulses (`velocity_at_point` / `inverse_mass_at_point`), and decoupled Pacejka / brush tire
     models under a combined Coulomb friction circle budget, followed in M3 by tracked vehicles with
     shared track angular velocity — all stored in rollback-safe `WorldExtension` POD slabs.

## Consequences & Trade-offs
- **Gains**: Unlocks wheeled/tracked vehicles, anti-roll bars, areas, and rollback-exact one-way
  platforms with zero overhead when features are disabled; eliminates `nara` external force-saving
  and collision-group-flipping workarounds.
- **Costs**: K-body constraints and persistent passage tables require explicit lifecycle cleanup on
  shape detach/destroy and rollback audit coverage.

## Considered Options
- **7-stage `UserConstraint` + 3-tier hooks + independent passage table**: Selected to keep core
  rigid-body SIMD paths untouched while cleanly supporting vehicles and `OneWaySurface`.
- **Hardcoding vehicle & one-way logic inside the contact solver**: Rejected because it bloats core
  branches and blocks custom user constraints.
