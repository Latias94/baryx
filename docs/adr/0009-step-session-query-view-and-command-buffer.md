# ADR-0009: Pull StepSession, Epoch-Coherent QueryView, and Ordered CommandBuffer

- **Status**: Accepted
- **Date**: 2026-12-23
- **Refines**: ADR-0005, ADR-0007, ADR-0008

## Context & Decision Drivers
- Spawning per-color scoped OS threads inside every TGS substep triggers hundreds of thread
  creations per tick, while re-verifying immutable disjoint pairs 17 times per step wastes serial
  orchestrator time.
- Browser `wasm32` `SharedArrayBuffer` workers (`Atomics.waitAsync`) and saturated host job pools
  cannot block inside a single synchronous `scope_workers` closure; furthermore,
  `DeterministicFpGuard` is `!Send + !Sync` and cannot be held across asynchronous worker hops.
- Reading raw `&World` directly while mutating shapes in the same tick allows stale BVH leaves to
  alias newly allocated shapes sharing a reused slot index, and emitting `destroy_body()` events
  into the same buffer cleared at `step()` start drops `ContactEnd`/`SensorEnd` in fixed-tick ECS
  loops (`retire -> sync -> step -> publish`).

## Decision Outcome
1. **Single pull-model `StepSession` state machine & resident `StageSync`**:
   - Drive both synchronous native resident worker pools and asynchronous WASM `Atomics.waitAsync`
     executors through one pull-based `StepSession` (`begin_step -> poll_work -> finish`).
   - Separate claim, execute, and complete counters per `(session_gen, stage_epoch)` via
     completion-gated `StageSync`, allowing callers to help drain work on saturated pools without
     barriers that assume all workers arrive simultaneously.
   - Enter and exit `DeterministicFpGuard` around every individual polled work unit rather than
     spanning an entire session.
   - Produce a topology-epoch-bound `VerifiedBatchView` once after coloring and packing per step
     (retaining full debug/Miri verification) so all substep passes reuse verified disjoint batches.
2. **Epoch-coherent immutable `QueryView` (`Committed` vs `Synced`)**:
   - Bind every spatial query to a single coherent snapshot of BVH trees, shape instances, poses,
     and slot generations — never reading live mutable shape slots through a stale BVH leaf.
   - Expose `Committed` (the published end-of-step world state for parallel gameplay/render reads)
     and `Synced` (explicitly refreshed after ordered mutations for same-tick Character, Area, and
     Vehicle sampling), retiring prior read-view epochs only after active readers drop.
3. **Deterministic `CommandBuffer`, `BodyWriteBatch`, and `pending_lifecycle_events`**:
   - Accept parallel producer mutations into per-producer `CommandBuffer`s and sort them strictly
     by `(tick, phase, stable_producer_key, local_sequence)` on `apply_batch_ordered` (independent
     of thread arrival order), supporting deferred handles within a batch and upfront pre-validation.
   - Provide `BodyWriteBatch` for high-frequency ECS pose, velocity, kinematic target, persistent
     force, and step-force updates.
   - Accumulate pre-step destruction and detach transitions in `pending_lifecycle_events` (preserving
     retired generations, user data, and sort keys) and publish them alongside post-solve contact
     transitions finalized strictly after solving (preventing speculative End-without-Begin pairs).

## Consequences & Trade-offs
- **Gains**: Eliminates per-color thread creation and redundant disjoint checks; unifies native and
  WASM async scheduling; eliminates BVH slot-reuse aliasing and lost destruction events in `nara`.
- **Costs**: Adds explicit `sync_queries()` discipline and epoch-tracked read-view reclamation.

## Considered Options
- **Unified pull `StepSession` + epoch `QueryView` + sorted `CommandBuffer`**: Selected to satisfy
  resident native threads, WASM async workers, and deterministic parallel ECS simultaneously.
- **Sync `ScopedThreadScheduler` + raw `&World` reads**: Rejected due to OS thread storms,
  saturated-pool deadlocks, and BVH/slot generation aliasing.
