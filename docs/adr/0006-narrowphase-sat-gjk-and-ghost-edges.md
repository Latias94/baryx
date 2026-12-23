# ADR-0006: Hybrid Zero-EPA SAT / Shrunken-Core GJK, Ghost-Edge Elimination, and Tiered CCD

- **Status**: Accepted
- **Date**: 2026-12-23

## Context & Decision Drivers
- 3D convex polyhedra dominate game scenes, where EPA is prone to numerical degeneracy on thin
  slivers and deep overlap, whereas Box3D's SIMD SAT with inscribed-sphere culling and Gauss-map
  edge testing is faster and EPA-free.
- Smooth primitives (`Cylinder`, `TaperedCapsule`, `Cone`), large hulls, and user-defined
  `CustomConvexShape`s still require a general support-mapping solver.
- Ghost collisions on internal `TriMesh` / `HeightField` / `Compound` / `Chain` seams ruin
  character and vehicle feel; non-manifold T-seams, double-sided thin walls, and non-uniform/mirror
  scales break naive dihedral edge flags.
- Thin level geometry (e.g. 30 m × 0.1 m walls) must never be rejected by aspect-ratio heuristics.

## Decision Outcome
1. **Closed core shape enum + `ScaledShape` decorator + `CustomConvexShape` escape hatch**:
   - **2D (`baryx-geom2d`)**: `Circle`, `Capsule`, `Segment`, `Box`, `ConvexPolygon`, `ChainSegment`
     (`ghost1`/`ghost2`), `Compound`, `TileChunk`.
   - **3D (`baryx-geom3d`)**: `Sphere`, `Capsule`, `Box`, `ConvexHull`, `Cylinder`, `TaperedCapsule`,
     `Cone`, `TriMesh`, `HeightField`, `Compound`, `ScaledShape`, and `Custom(Arc<dyn CustomConvexShape>)`.
   - Validate shapes by **absolute minimum thickness** (`>= 2 * linear_slop`), never dimensionless
     aspect ratio, supporting `250:1` to `3000:1` thin walls cleanly.
   - Homogeneous pair bucketing dispatches built-in pairs with zero vtable overhead; `ScaledShape`
     enables zero-copy instanced scaling without cloning meshes.
2. **Hybrid 3D narrowphase (Zero-EPA SIMD SAT + Shrunken-Core GJK/EPA)**:
   - **Polyhedra (`Hull–Hull`, `Box–Hull`)** with **`V <= 128 && F <= 128 && E <= 128`** (enforcing
     all three Euler caps for 8-bit indices) use Box3D-derived zero-EPA SIMD SAT: inscribed-sphere
     culling, analytic Gauss-map arc culling, 7-bit mantissa-embedded SoA support padded to 8 lanes
     with `bias >= +0.0 + 16 * ulp`, sequential lane-order edge reduction, and Sutherland–Hodgman
     4-point clipping. Dedicated analytic/scalar fast path handles 12-edge `Box–Box` without SoA
     packing tax.
   - **Smooth shapes, `LargeConvexHull` (`V/F/E > 128`), and `CustomConvexShape`** use Jolt's
     two-stage Shrunken-Core GJK (resolving >99% of frames inside convex radius without EPA) with a
     bounded horizon-removing EPA fallback (`max_points = 64`).
   - **Scale-aware contact recycling & octant-balanced manifold reduction**: reuse cached manifolds
     within extent-scaled conservative-advancement bounds; cluster mesh manifolds (`cos > 0.996`)
     up to 8 per pair via 3D octant balancing and max-quad + deepest-point reduction; persist 3D
     friction warm-starts in world space.
3. **Three-tier ghost-collision elimination (2D & 3D)**:
   - **Tier A (M1 default)**: 2D `ChainSegment` Gauss-map (`Admit/Skip/Snap`); 3D quantized `i8`
     `edge_angles` baked into `CookedMeshBlob` with 1-ring ghost halos across chunk seams, Jolt's
     shallowest-exterior rule for `>= 3`-triangle non-manifold edges, mirror-scale winding flip,
     explicit `DoubleSided` mode, and non-uniform scale bake/bypass.
   - **Tier B (M2)**: Jolt `ActiveEdges::FixNormal` with movement hint for casts/dynamic meshes +
     sparse `VertexRing` Voronoi cones.
   - **Tier C (M2 opt-in)**: Per-dynamic-body deterministic `InternalEdgeRemovingCollector` sorted
     by `(depth_bits desc, body_id asc, subshape_id asc)` welding `Compound` and multi-body seams.
4. **Non-blocking four-tier CCD**:
   - **Tier 0**: Speculative contacts (always on).
   - **Tier 1 (M1 default for dynamic)**: Post-solve automatic anti-tunneling vs static tree using
     origin-recentered TOI, lost-gravity compensation, and next-step `TOI_RIGID_SEPARATION` lift.
   - **Tier 2 (M2 opt-in `Bullet`)**: Rotational conservative-advancement TOI vs all bodies +
     Jolt-style bullet-vs-bullet sweep + optional `ImmediateBounce`, honoring native `OneWaySurface`.
   - **Tier 3 (M2 opt-in)**: `max_ccd_substeps > 1` for specialized precision scenes.

## Consequences & Trade-offs
- **Gains**: EPA-free speed and stability on 95%+ of game polyhedra; zero silent 8-bit edge
  overflow; clean ghost-free traversal across meshes, chunks, and compounds; thin-wall resilience.
- **Costs**: Maintaining two 3D convex paths (SIMD SAT for `<= 128` polyhedra, Shrunken-Core GJK/EPA
  for smooth/large/custom shapes).

## Considered Options
- **Hybrid Zero-EPA SAT + Shrunken-Core GJK/EPA**: Selected to match Box3D polyhedron speed while
  preserving smooth primitives and `CustomConvexShape` extensibility.
- **GJK/EPA everywhere**: Rejected due to sliver-polyhedron EPA degeneracies and slower hull-pile
  throughput.
- **Tessellating all smooth shapes**: Rejected due to rolling facet chatter on cylinders/cones.
