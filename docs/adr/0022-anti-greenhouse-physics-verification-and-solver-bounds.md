# ADR-0022: Anti-Greenhouse Physics Verification and Solver Bounds

- **Status**: Accepted
- **Date**: 2026-12-28
- **Refines**: ADR-0002, ADR-0006, ADR-0007, ADR-0013, ADR-0014, ADR-0015, ADR-0021

## Context and Decision Drivers

A stable stack of equal, aligned boxes exercises a small fraction of contact feature selection.
Changing yaw, mass or the representation of a flat floor can change the chosen features and
warm starts. A deterministic replay can reproduce a physically bad result exactly. We therefore
require physical bounds, bounded work and exact replay as independent acceptance criteria.

## Decision Outcome

### Anti-greenhouse verification

Exercise everyday scenes across the boundaries where algorithms change behavior.

- Sweep rotated stacks over `0°..=90°`, sampling both sides of the `45°` feature-ID boundary
  and the boundary itself. Alternate yaw between tower levels. Vary the shape mix and use
  uneven mass ratios. Observe penetration, drift and settling throughout the run.
- Glide across flush internal edges made from Box, ConvexHull, TriMesh and HeightField surfaces.
  Check forward progress and vertical response against a continuous floor. A shared seam must
  support the moving body without catching it or launching it into the air.
- Run the 18-scene WASM Playground with `telemetry_max_penetration()` gates. Check finite peak
  penetration against scene budgets alongside replay parity. Keep failures attributable to a
  scene and tick so a transient spike remains visible even when the final pose looks correct.

### Bounded infallible stepping

Validate the request at the public boundary. Within an accepted step, bound iterative work and
isolate numerical failures so healthy bodies and islands can finish the tick.

- The 3D CCD queue limits each body to `MAX_CCD_RECASTS_PER_BODY = 4`. A separate global pop
  cap of `max(64, 4 * len)` bounds the whole pass, including stale entries. Exhausting one
  body's recasts cannot keep other queued bodies waiting indefinitely.
- Bound `ArticulationTree` integration and correction speeds. The coupling layer provides a
  quarantine firewall around numerical failures. It restores the affected tree's checkpoint,
  zeros velocities, clears wrenches and emits a quarantine event. The remaining solve skips
  the tree so healthy participants can finish. Invalid setup and resource errors still follow
  the public `Result` contract.
- Require `contact_hertz > 0` for 3D world configuration and binary admission. Use mass-ratio
  stability guards when light bodies support heavy loads. For example, the 2D two-point
  normal solve caps the gain from unequal dynamic masses at four times the base value.
- The three-point bounding-sphere sleep test tracks motion at the center of mass and two
  orthogonal radius endpoints. Accumulate relative drift across the rest window. Rotation
  alone can keep a body awake. Preserve the window in the digest, snapshot and `SLP2` / `SLP3`
  binary sections so a rewind or origin shift preserves the sleep decision.
- The 3D `create_bodies_batch` and `destroy_bodies_batch` APIs are transactional. Validate the batch before
  publishing changes and preserve caller order. A rejected batch leaves the previous topology
  and handles intact.

### Algebraic snapshot contracts

`tests/contracts/snapshot_algebra.rs` runs inside the existing `contracts` test binary. Let
`S_k` denote the world slot and ordered host payloads after tick `k`, and `B_k` the full world
frame paired with those payloads. Use exact internal digests and byte comparisons throughout.

1. **Idempotency.** `capture(restore(S)) == S` and `encode(decode(B)) == B`. Compare each
   snapshot's encoding in an equivalent fresh receiver. A public restore publishes a local query
   epoch and clears transient outputs. Independently re-encode the original binary frame in full,
   including its published outputs. Compare each participant's bytes and canonical BLAKE3 hash.
2. **Branch equivalence.** Replay identical inputs on all branches and require
   `step^m(S_k) == step^m(restore(S_k)) == step^m(decode(B_k))`.
   Fork at the primes `17`, `53` and `137` and replay `m = 23` ticks.
   Test `1T == 8T` in 3D and `1T == 4T` in 2D with `Scalar4 == W4 == W8` where available.
   Exercise allocation and removal, impulses, sleep and wake transitions, joints and controller
   state. A fixed SplitMix64 stream makes each suffix reproducible.
3. **Large-world precision.** At 50 km, settle one stack and wake another into contact. Exercise
   `shift_origin` and `reconcile_body_state` in both `f64-world` dimensions. Repeat both laws
   across the rebase and require 0-ULP agreement, including the authoritative coordinates.

## Considered Options

- **Physical limits and exact state laws** (chosen). Each gate detects a distinct failure mode.
- **Axis-aligned demonstrations alone** (rejected). They miss feature switches and seam contacts.
- **Unbounded retries** (rejected). Repeated recasts or a divergent link can consume a tick.
- **Pose tolerances alone** (rejected). They hide drift in warm starts, sleeping windows and
  participant state that can alter later contacts.
