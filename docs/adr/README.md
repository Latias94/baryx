# Architecture Decision Records (ADRs)

Accepted architectural contracts governing `baryx`. Once accepted, ADRs remain immutable; future
changes refine or supersede them via a new numbered ADR.

| ADR | Title | Status |
| --- | --- | --- |
| [ADR-0001](0001-math-boundary-and-deterministic-simd.md) | Route-A Public Math Boundary and Deterministic W4/W8 SIMD | Accepted |
| [ADR-0002](0002-cross-platform-determinism-and-large-world.md) | Always-On Cross-Platform Determinism and Large-World Precision | Accepted |
| [ADR-0003](0003-workspace-dag-and-2d-3d-unification.md) | Six-Crate Split-Orchestration DAG for 2D and 3D Unification | Accepted |
| [ADR-0004](0004-body-shape-topology-and-solver-sets.md) | Unified Handles, 1:N Shapes, and Three-Tier SolverSets | Accepted |
| [ADR-0005](0005-bvh4-tlas-blas-broadphase-and-queries.md) | 128-Byte Bvh4 Broadphase, TLAS/BLAS Static Chunks, and Deterministic Queries | Accepted |
| [ADR-0006](0006-narrowphase-sat-gjk-and-ghost-edges.md) | Hybrid Zero-EPA SAT / Shrunken-Core GJK, Ghost-Edge Elimination, and Tiered CCD | Accepted |
| [ADR-0007](0007-tgs-soft-32-color-solver-and-parallelism.md) | TGS Soft, 32-Color Graph, Miri-Clean Parallel Borrowing, and Pluggable Scheduling | Accepted |
| [ADR-0008](0008-cow-rollback-events-and-extension-seams.md) | Two-Tier CoW Rollback, Deterministic Events, and Modular Extension Seams | Accepted |
| [ADR-0009](0009-step-session-query-view-and-command-buffer.md) | Pull StepSession, Epoch-Coherent QueryView, and Ordered CommandBuffer | Accepted |
| [ADR-0010](0010-swept-queries-active-edge-collectors-and-character-virtual.md) | Swept Shape Queries, Active-Edge Collectors, and CharacterVirtual Contract | Accepted |
| [ADR-0011](0011-streaming-shape-lifecycle-cooked-mesh-and-scaled-shapes.md) | Open-World Streaming, Three-Layer Shape Lifecycle, CookedMeshBlob, and ScaledShape | Accepted |
| [ADR-0012](0012-user-constraints-physics-hooks-and-vehicle-seams.md) | UserConstraint Lifecycle, Three-Tier PhysicsHooks, and Modular Vehicle Physics | Accepted |
| [ADR-0013](0013-ragdolls-solver-owner-coloring-and-articulations.md) | Multi-Body Ragdolls, SolverOwner Coloring, and Featherstone Articulation Channel | Accepted |
| [ADR-0014](0014-3d-solver-numerics-ground-last-overflow-and-cow-rollback.md) | 3D Solver Numerics, Split Ground-Last Overflow, and Zero-Alloc CoW Rollback | Accepted |
