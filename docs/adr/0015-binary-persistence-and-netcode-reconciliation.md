# ADR-0015: Deterministic Binary World Persistence and Netcode Reconciliation

- **Status**: Accepted (partially superseded by [ADR-0021](0021-zero-lock-ownership-and-clean-slate-rollback.md))
- **Date**: 2026-12-25
- **Refines**: ADR-0002, ADR-0008, ADR-0012, ADR-0014

## Context & Decision Drivers
- In-memory copy-on-write snapshots (`capture_snapshot` / `restore_snapshot` / `RollbackRing`)
  serve sub-millisecond GGPO rewinds within one live process, but cannot transfer authoritative
  world state to a late-joining peer, persist checkpoints to disk, or validate untrusted byte
  streams without risking OOM amplification or cross-ISA drift.
- Client-side prediction and server reconciliation (`Mode B` soft/hard correction) need
  non-destructive state patching that preserves contact warm-starting, sleeping islands, moving-
  platform grounding, and vehicle suspension equilibrium when errors stay within tolerance.
- Large-world `f64-world` hosts need full `f64` ray/shape queries across both rigid bodies and
  `ArticulationTree` links, explicit `recycle_snapshot` pool reclamation, and uniform relative
  `shift_origin(delta)` semantics across 2D and 3D.

## Decision Outcome
1. **Canonical `BARYXWLD` v1 binary world codec (`baryx-core::binary`, `baryx-2d`, `baryx-3d`)**:
   - Frame world checkpoints with explicit magic (`BARYXWLD`), format version, dimension/precision
     flags, typed section directory, and whole-stream BLAKE3 integrity verification.
   - Canonicalize `-0.0` to `+0.0` on every encoded float, preserve `IdPool` generational free
     lists and `IgnoredPairs` in $O(K)$ sparse form, bake `ScaledShape` payloads via
     `ScaledShape::from_baked` (eliminating unscale rounding drift and payload amplification), and
     restore sleeping slabs, contacts, joints, streaming chunks, and articulations under
     `DeterministicFpGuard` so forked 1,000-tick replays match `ExactInternal` to 0 bits across
     SIMD widths and worker counts.
   - Guard decoding with explicit `BinaryLimits`, fallible `try_reserve` allocation, strict enum
     and unit-quaternion validation, rollback capacity caps, and typed `CustomConstraintRegistry` /
     `ExtensionCodec` registries for host-defined `UserConstraint` and `WorldExtension` state.
2. **Non-destructive netcode reconciliation and snapshot ergonomics**:
   - Provide `reconcile_body_state(&mut self, id, target, policy) -> Result<ReconcileOutcome>`
     governed by `ReconcilePolicy` (inclusive `f64` squared position tolerance, angular/velocity
     thresholds, and soft vs hard cutoffs), paired with `CharacterVirtual` and vehicle
     `reconcile_state` helpers that preserve ground contact and suspension state on soft blends.
   - Emit `BodyChangeFlags` on `moved_bodies()` so hosts observe pure velocity, sleep-state, and
     topology edits alongside pose changes; expose read-only snapshot body pose accessors and
     `recycle_snapshot(&mut self, snap)` to return CoW pages and `IdPool` buffers to pre-allocated
     pools without heap churn.
   - Align `shift_origin(delta)` across both 2D and 3D worlds to subtract a relative displacement,
     and provide `World3dF64::cast_ray_f64_all_targets` / `cast_shape_all_targets` with `f64` slab
     entry so articulated targets match rigid-body precision at 100 km+.

## Consequences & Trade-offs
- **Gains**: Completes the rollback + late-join + persistent replay loop with canonical re-encode
  equivalence, zero-UB untrusted decoding bounds, and jitter-free authoritative reconciliation.
- **Costs**: Binary format evolution requires explicit versioned decoders; custom constraints and
  host extensions participate in persistence only when registered via their typed codec registries.

## Considered Options
- **Custom canonical `BARYXWLD` v1 framed codec + explicit registries**: Selected to guarantee
  `#![no_std]`, zero serde derive bloat, canonical re-encode parity, and strict memory bounds.
- **`serde` + `bincode` over internal structs**: Rejected because internal SoA/CoW layouts change
  frequently, lack canonical float/collection guarantees, and allow unchecked allocation spikes.
