# ADR-0004: Unified Handles, 1:N Shapes, and Three-Tier SolverSets

- **Status**: Accepted
- **Date**: 2026-12-23

## Context & Decision Drivers
- Host engines (`nara`) attach multiple shapes, materials, collision groups, and sensors to a single
  rigid body, convert bodies in place between `Static`, `Kinematic`, and `Dynamic`, and pool
  disabled bodies without waking or leaking stale contacts.
- Open worlds contain tens of thousands of static and sleeping bodies that must consume zero active
  solver bandwidth and zero per-frame rollback snapshot bytes.
- Splitting `BodyId` into static vs dynamic ID domains breaks stable handles on `set_body_type`;
  conversely, storing intrusive contact/joint heads on static body structs dirties Tier-0 CoW pages
  every tick.

## Decision Outcome
1. **Single cohesive `World` with unified opaque 64-bit handles**:
   - Every handle (`BodyId`, `ShapeId`, `ContactId`, `JointId`) carries a 32-bit `index` and a
     never-wrapping 32-bit `generation` managed by a deterministic min-heap `IdPool`
     (`BinaryHeap<Reverse<u32>>`, never shrinking `next_index`) so same-tick frees in any order
     yield identical slot reuse.
   - `BodyId` indexes a compact `PagedCowVec<BodySlot, 256>` (16 B/slot = 4 KB page:
     `{ set_index, local_index, type_and_flags, gen }`), mutated only on lifecycle, sleep/wake, or
     `set_body_type` transitions.
2. **Box3D-style `1 Body : N Shapes` with zero solver indirection**:
   - Each body owns an intrusive list of `ShapeId`s, each carrying its own local offset, material,
     sensor flag, one-way surface config, and 32-bit bilateral `CollisionGroups { memberships, filters }`.
   - `Compound`, `TriMesh`, `HeightField`, and `TileChunk` are first-class shapes so dense static
     clusters remain single proxies when desired.
   - Every contact caches `encoded_body_sim_idx` (`>= 0` awake `local_index`, `-(local + 2)` static
     `local_index`, `-1` disabled/sleeping) so narrowphase and solver never chase `Shape -> Body`.
3. **Three-tier hot/warm/cold `SolverSets` + strictly read-only Tier 0**:
   - `fixed_sets[3]` (`Static`, `Disabled`, `Awake`) are separated from
     `sleeping_sets: Vec<Option<Arc<SleepingSetSlab>>>` (preventing sleeping reallocation races with
     static queries). `SleepingSetSlab` is strictly immutable once wrapped in `Arc`; waking copies
     out to `Awake`.
   - **Cold**: `BodySlot` (16 B). **Warm**: `BodySim` (contiguous per set; includes both
     `persistent_force/torque` and auto-cleared `step_force/torque`). **Hot**: `BodyState` (32 B 2D
     / 64 B 3D, `Awake` dynamic/kinematic only; stores `delta_pos`/`delta_rot` so static bodies
     share a constant read-only identity state).
   - Both `static_contact_heads` AND `static_joint_heads` live in Tier-1 dynamic side-tables so
     Tier-0 `StaticSet` is 100% read-only during `step()`.
   - `set_body_type` transitions bodies in place with typed `Result<(), PhysicsError>` validation
     (rejecting concave dynamic shapes), unlinking contacts and re-coloring joints cleanly.
   - `set_enabled(false)` / `park_body` moves to `DisabledSet`; contact destruction never wakes a
     disabled body. Read-only views never set dirty flags; filter or joint-collision changes
     automatically invalidate affected pairs.

## Consequences & Trade-offs
- **Gains**: Stable handles across `Static <-> Kinematic <-> Dynamic`; native per-child sensors and
  materials; zero `BodyState` memory for static/sleeping bodies; $O(1)$ CoW rollback for Tier 0 and
  sleeping islands; zero solver indirection.
- **Costs**: Single-shape bodies carry one lightweight `Shape` entry in addition to `BodySlot`;
  static body destruction consults Tier-1 `static_{contact,joint}_heads`.

## Considered Options
- **Unified `BodyId` + `1:N` Shapes + `SolverSets`**: Selected to satisfy `nara`'s multi-collider
  hierarchies, runtime `set_body_type`, and read-only Tier-0 CoW snapshots simultaneously.
- **Jolt `1 Body : 1 Shape` (`MutableCompoundShape` only)**: Rejected because attaching sensors or
  distinct collision layers to a dynamic body requires sub-shape filter branching or extra proxy
  bodies.
- **Split static/dynamic `BodyId` domains**: Rejected because it invalidates handles on
  `set_body_type` transitions.
