# ADR-0013: Multi-Body Ragdolls, SolverOwner Coloring, and Featherstone Articulation Channel

- **Status**: Accepted
- **Date**: 2026-12-23
- **Refines**: ADR-0004, ADR-0007, ADR-0008

## Context & Decision Drivers
- Host engines (`nara`) need rollback-compatible ragdolls with kinematic-to-dynamic animation
  blending, motor-driven active ragdolls, and intra-skeleton collision filtering without spending a
  separate collision layer per ragdoll or spawning/destroying ECS proxy entities mid-rollback.
- High mass-ratio chains, robotic arms, and stiff skeletons stretch under maximal-coordinate impulse
  joints and benefit from a reduced-coordinate Featherstone Articulated Body Algorithm (ABA) channel.
- In a reduced-coordinate articulation, two contacts touching distinct links (e.g. `Link 1` and
  `Link 5`) of the same tree carry distinct `BodyId`s yet mutate the **same tree's generalized
  velocities**. Coloring strictly by `BodyId` would illegally schedule them in parallel.

## Decision Outcome
1. **Two-tier multi-body roadmap (Impulse Ragdolls in M2, Featherstone ABA in M3–M4)**:
   - **Tier 1 (`ragdoll` feature, M2)**: Deliver immutable `RagdollAsset3d` (bone map, bind poses,
     joint frames, limits, intra-ragdoll non-colliding pairs) backed by maximal-coordinate impulse
     joints and `SET_DISABLED` pre-allocated body pooling so activating, parking, or rewinding a
     ragdoll creates zero `IdPool` or ECS entity churn. Support kinematic, dynamic (with velocity
     transfer from animation pose delta), and motor-driven active modes.
   - **Tier 2 (Articulation channel, M3–M4)**: Prototype Featherstone $O(N)$ ABA and impulse-response
     coupling in `tools/solver-lab` before adding a dedicated `ArticulatedSolverTree` channel
     alongside impulse joints. Bound $O(N)$ complexity claims explicitly to internal tree dynamics;
     measure external-contact coupled iteration cost separately.
2. **`SolverOwner` conflict abstraction in `baryx-core` (baked in Wave 3B)**:
   - Model constraint-graph conflict units as `SolverOwner` rather than raw `BodyId`:
     - `SolverOwner::Rigid(BodyId)` for standard maximal-coordinate bodies.
     - `SolverOwner::Articulation(ArticulationId)` for every link belonging to a reduced-coordinate
       tree, paired with `SolverParticipant::{Rigid(BodyId), Link(ArticulationId, LinkId), ReadOnly(BodyId)}`.
   - Color all constraints (contacts, impulse joints, K-body `UserConstraint`s, and external contacts
     on articulated links) over their `SolverOwner` write-sets. Standard rigid-only batches remain on
     the direct wide-SIMD gather/scatter fast path; batches touching an articulation dispatch through
     the tree's impulse-response interface so independent trees solve in parallel while two contacts
     on the same tree never race.

## Consequences & Trade-offs
- **Gains**: Ships production-ready, rollback-safe ragdolls in M2 without blocking on Featherstone;
  prevents a costly `ConstraintGraph` / `DisjointBodyStates` rewrite when ABA arrives in M3–M4.
- **Costs**: Adds one lightweight `SolverOwner` tag in `baryx-core` graph coloring and disjoint
  verification during Wave 3B.

## Considered Options
- **Two-tier impulse `RagdollAsset3d` + `SolverOwner`-aware Featherstone channel**: Selected for
  immediate M2 gameplay delivery and zero-rewrite M3–M4 reduced-coordinate scaling.
- **Coloring solely by `BodyId` and deferring multi-link conflict modeling**: Rejected because it
  causes data races on shared generalized velocities and forces a core scheduler rewrite later.
- **Replacing all impulse joints with Featherstone ABA**: Rejected because loops, dynamic breaking,
  and simple ragdolls remain simpler and faster on maximal-coordinate wide-SIMD joints.
