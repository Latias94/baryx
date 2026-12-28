# ADR-0021: Zero-Lock Ownership and Clean-Slate Rollback

- **Status**: Accepted
- **Date**: 2026-12-28
- **Supersedes**: ADR-0008, ADR-0012, ADR-0015, ADR-0017, ADR-0019 (in part)

## Context and Decision Drivers

A rollback tick spans the host's gameplay controllers and the world's solver state. Each mutable
value needs one writer, one checkpoint owner and a deterministic position in the replay order.
The same ownership rule must work for a local rewind, a fresh binary receiver and a host reading
queries while the next tick is being solved.

## Decision Outcome

### Host-owned gameplay

The host owns `CharacterVirtual2d`, `CharacterVirtual3d`, `RagdollPool3d`,
`ArticulatedRagdoll3d` and `SoftBodyController3d` directly. Exclusive mutable access gives each
controller a zero-lock update path. The host chooses a stable order and drives their updates at
explicit tick boundaries. Rigid bodies, joints and articulation links remain in the world.

Each controller implements `RollbackParticipant<P>`. The host pairs the world checkpoint with
one payload per participant, using the same tick, assets and controller ordering on both peers.

1. Call `capture_state` into a cleared reusable buffer for each participant. Feed
   `encode_deterministic` to a canonical BLAKE3 hasher in the same order.
2. Call `validate_state` on every detached payload before committing the rewind. Restore the
   world and use `restore_state` to install the matching participant states before the next tick.
   The host coordinates failure recovery across this set of independently owned objects.
3. Apply `shift_origin` to cached controller coordinates when their coordinate frame moves.
   Rebind world-local constraint handles by ordinal on a new receiver.

`BARYXWLD` covers the world and its registered constraints. Host payloads travel alongside that
frame under the host's own framing and version policy. This clean break retires `WorldExtension`,
the `EEXT` section and all six internal `SpinLock` / `Arc<Shared>` mirrors. Historical extension
payloads require migration at the host boundary.

### World-owned solving

`UserConstraint2d` and `UserConstraint3d` declare their dependencies and participate in the world's
ordered warm start, solve, relaxation and impulse storage. The world owns persistent rows and
warm starts. The 2D substep driver orders custom rows with built-in rows. In 3D the constraint
behind `VehicleController3d`, the `Cable` block and `ArticulationTree` participate in the single
`run_solver_gang` path. Serial and parallel execution share the same stage order with no duplicate
fallback solver loop. Vehicle input and probes run before solving. The host registers the vehicle
codec for persistence, while the engine supplies the cable codec.

All four extension crates resolve a hit's owner with the generation-checked O(1) `shape_owner`
lookup. A query therefore costs one lookup per hit regardless of the number of unrelated shapes.

### Spatial publication

`baryx-foundation::bvh` owns the DynamicBvh4 implementations `DynamicBvh4_2d` and
`DynamicBvh4_3d`. `SpatialLayers3d` keeps `awake`, `sleeping` and `static_tree` separate.
Movement refits or reinserts affected proxies. Sleep, wake and topology edits migrate proxies
between layers. Rollback rebuilds or refits acceleration caches from authoritative state.

For Read-During-Step, publish an immutable `ReadOnlyQuerySnapshot3d<P>` before stepping.
Concurrent readers query that captured epoch lock-free while the writer advances the live world.
Readers see new edits on the next publication. A borrowed `QueryView` still serves synchronous
queries within a tick.

- **Unified rigid and articulated command stream**: `World3dCore::sync_queries` pre-factors
  Featherstone ABA impulse-response caches so read-only query views serve
  `articulation_link_impulse_response_with_scratch` (`&self`, caller-owned
  `ArticulationResponseScratch`, zero steady-state allocations). `CommandBuffer3d` carries both
  `BodyWrite3d` and `ArticulationWrite3d` in exact `(tick, phase, producer, sequence)` order, so
  `CharacterVirtual3d` submits rigid and articulation pushes through one unified command stream
  without a second-class post-update host helper. Native `ArticulationLink` endpoints inside
  `UserConstraint3d` remain a planned post-v0.6 milestone.

### Shared persistence and inspection

- `baryx-foundation::binary::delta` owns the canonical `BARYXDLT` framing and quantization.
  The `*_into` codecs reuse reserved buffers for zero-allocation steady-state operation.
  `src/delta.rs` adapts world baselines and applies updates transactionally.
- `src/recording/session.rs` shares recording, keyframes and seek across dimensions and precisions.
  Dimension adapters supply commands and world codecs for `BARYXREC` and `BARYXSTR`.
- `src/live_inspector/` separates capture, wire encoding and WebSocket transport. The two-way
  binary protocol sends `BARYXLI2` keyframes and deltas downstream and typed commands upstream.
  The host decides when to apply pause, resume, step, scrub, selection and drag requests.

## Considered Options

- **Explicit host participants and world-owned rows** (chosen). The writer also owns the
  checkpoint. Replay requires a host-side list of matching participants and assets.
- **In-world `WorldExtension`, `EEXT` and shared spin locks** (rejected). Mirrored mutable state
  couples persistence to registration order and makes solver progress depend on lock acquisition.
- **Unity DOTS-style stateless physics** (rejected). Rebuilding the world each tick discards
  the persistent contact, sleeping island and spatial caches that make incremental updates and
  cheap CoW rollback possible.

## Verification

`ci/check_boundaries.py` guards the production ownership rules. The snapshot algebra contracts
compare world bytes and participant bytes and digests independently across restore and replay.
