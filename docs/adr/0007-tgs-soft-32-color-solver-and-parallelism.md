# ADR-0007: TGS Soft, 32-Color Graph, Miri-Clean Parallel Borrowing, and Pluggable Scheduling

- **Status**: Accepted
- **Date**: 2026-12-23

## Context & Decision Drivers
- Classic 1-wide PGS + separate NGS position passes suffer pointer chasing, trig-heavy position
  iterations, and heavy-on-light mass-ratio sag; conversely, dense `Joint Grid` scenes can diverge
  under uniform Soft Step unless per-body iteration hints and per-joint softness are supported.
- Parallel wide-SIMD contact solving requires writing disjoint `BodyState` entries across worker
  threads without Mutexes, without Rust/Tree Borrows aliasing UB, and without hardcoding `rayon`.
- Excessive graph colors trigger synchronization barrier storms on sparse tails, while too few
  colors spill into serial overflow.

## Decision Outcome
1. **Substepped TGS Soft (Soft Step) as the single unified solver**:
   - Parameterize contact and joint compliance via frequency (`hertz`, capped at `1/8` substep rate)
     and damping ratio (`zeta`), with 2× stiffer static contact softness.
   - Substep loop: `Prepare` (frozen lever arms, `TOI_RIGID_SEPARATION`, C0 friction center weights)
     -> per substep: `IntegrateVelocities` (Padé damping + 3D 1-iter implicit Newton-Raphson
     gyroscopic torque + `1e-20` software subnormal flush) -> `WarmStart` -> `PushContacts` &
     `SolveJoints(use_bias = true)` (**no friction in bias pass**) -> `IntegratePositions` ->
     `SolveContacts` (unbiased relax + rolling + central 2×2 tangent + twist friction, opt-in
     per-point Coulomb) & `SolveJoints(use_bias = false)` -> post-substep Poisson energy-bounded
     `Restitution` -> `StoreImpulses` (accumulated normal/tangent telemetry + `+0.0` canonicalize).
   - Support per-body extra substep/iteration hints, per-joint `softness` (`hertz`/`zeta`), and
     joint warm-starting to guarantee stability on dense `Joint Grid` workloads.
   - Prototype every solver and joint formulation in `tools/solver-lab` before wide-SIMD porting.
2. **Transposed per-body `u32` 32-color `ConstraintGraph` & intrusive flat POD `IslandGraph`**:
   - Store `body_color_mask: Vec<u32>` (4 B/body, 2 cache lines per edge insert): colors `0..23`
     dynamic–dynamic ascending; colors `24..30` dynamic–static/kinematic descending (ground solves
     strictly last); color `31` strictly scalar serial overflow.
   - Width-invariant & worker-count-invariant inline serial cutoff (`min_parallel_color_constraints`,
     default 32–64) runs sparse high colors directly on the orchestrator with zero thread barriers.
   - Color slices `&[BodyId]` cleanly (supporting 3-body constraints and Phase-3 articulated trees);
     route `Kinematic–Static` and `Kinematic–Kinematic` event pairs outside `ConstraintGraph`.
   - Maintain persistent islands strictly for sleeping via intrusive `u32` doubly-linked indices in
     flat POD Tier-1 arrays ($O(1)$ link/unlink/merge + amortized 1-island/step concurrent split).
   - Store contacts as inline 1-manifold slots (2D + 3D convex) plus segregated fixed-size POD slabs
     (`Slab2`, `Slab4`, `Slab8`) for 3D multi-manifold meshes; keep `triangle_cache` output-invariant
     and excluded from rollback snapshots.
3. **Miri-clean `DisjointBodyStates` (`unsafe` confined & audited)**:
   - Downgrade `&mut [BodyState]` to `&[UnsafeCell<BodyState>]` via safe
     `UnsafeCell::from_mut(slice).as_slice_of_cells()` before spawning workers (no function-arg
     `noalias`).
   - Derive all pointers strictly from `&[UnsafeCell<BodyState>]` via `cells[idx].get()`. Never
     materialize `&mut BodyState` in gather/scatter loops; keep static/kinematic states physically
     separate in read-only memory and redirect masked static scatter lanes to a thread-local 8-slot
     dummy array. Assert pairwise-distinct dynamic indices per SIMD batch in debug/Miri builds.
4. **Zero-dependency `TaskScheduler`, pull `StepSession`, and `StageSync`**:
   - Expose `TaskScheduler` (`worker_count`, `scope_workers`, `join_overlapped`) with built-in
     `InlineScheduler` (`#![no_std]`/WASM default) and optional `rayon`/`bevy_tasks` adapters.
   - Drive steps via a pull-model `StepSession` (enabling non-blocking async / future WASM
     `SharedArrayBuffer` `Atomics.waitAsync`) and completion-gated `StageSync` with dynamic
     orchestrator election (deadlock-immune even on saturated host pools).

## Consequences & Trade-offs
- **Gains**: Box3D-class wide-SIMD stacking throughput and stability; 2-cache-line coloring; zero
  Tree Borrows UB; zero mandatory `rayon`; deadlock-immune integration with `bevy_tasks`.
- **Costs**: Requires maintaining one audited `disjoint.rs` module under Miri + TSan CI gates.

## Considered Options
- **TGS Soft + 32-color `u32` + raw-pointer `UnsafeCell` + `TaskScheduler`**: Selected for peak
  throughput, L1 locality, Rust soundness, and host scheduler independence.
- **64-color `u64` graph**: Rejected because sparse tail colors `24..55` amplify barrier overhead.
- **CSR-packed islands & variable `ManifoldArena`**: Rejected because CSR breaks $O(1)$ incremental
  mutation and variable arenas fragment on sliding mesh contacts.
