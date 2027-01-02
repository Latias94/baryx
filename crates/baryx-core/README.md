# baryx-core

**Dimension-agnostic scheduling, 32-color constraint graph, rollback rings, reconciliation, contact hook contracts, and shared solver primitives for Baryx.**

`baryx-core` is the depth-2 orchestration layer shared by `baryx-2d`, `baryx-3d`, and Baryx's gameplay extensions. It depends only on `baryx-foundation`, declares `#![no_std]` + `alloc` (MSRV **1.88**, Edition 2024), and contains no concrete 2D or 3D world types.

[API Reference](https://docs.rs/baryx-core) · [User Guide](https://frankorz.com/baryx/) · [Workspace Architecture](https://github.com/Latias94/baryx/blob/main/ARCHITECTURE.md)

## What's Inside

| Module / Type | Responsibilities |
| --- | --- |
| `scheduler` | Pluggable `TaskScheduler` (`InlineScheduler`, `ScopedThreadScheduler`) and pull-model `StepSession` |
| `disjoint` | Miri-verified `DisjointBodyStates`, `DisjointVerifier`, and single-owner `ResidentThreadPool` / `SolverGang` |
| `hooks` | Shared deterministic contact-hook types: `ContactHookScope` (`OptInShapes` default vs `All`), `ContactResponseMode` (`Solve`, `Sensor`, `Ignore`), `ContactMassScale` (with automatic warm-start isolation), and `CONTACT_EDIT_LIMIT` (`1e6`) |
| `graph`, `island`, `pair_table` | Deterministic 32-color ground-last constraint graph, island partitioning, and contact pair tables |
| `solver_sets`, `material` | Three-tier `SolverSets`, `SolverConfig`, and `CoefficientCombineRule` |
| `rollback`, `reconcile` | Pre-allocated `RollbackRing`, `DigestMode`, `ReconcilePolicy`, `ReconcileOutcome`, and `BodyChangeFlags` |
| `binary`, `events`, `extension` | Solver configuration codecs, deterministic event queues, host-owned `RollbackParticipant` state, and world-owned `UserConstraint` blocks |
| Root types | Shared `BuoyancyWakePolicy`, `UserConstraintId`, `SensorMode`, `DebugDrawFlags`, `DebugColorMode`, `DebugShapeMode`, and `IgnoredPairs` |

## Safety & Unsafe Confinement

`baryx-core` is one of only two workspace libraries permitted to use `unsafe` (11 of 13 libraries enforce `#![forbid(unsafe_code)]`). All `unsafe` code is mechanically confined by `ci/check_boundaries.py` to `disjoint` (raw-pointer gather/scatter from `&[UnsafeCell<T>]` after `DisjointVerifier` uniqueness proofs and fork-join `ResidentThreadPool` workers), documented with `// SAFETY:` proofs, and verified continuously under Miri (`cargo +nightly miri test --locked --lib -p verim -p baryx-core`).

## Quickstart

```toml
[dependencies]
baryx-core = "0.8"
```

```rust
use baryx_core::scheduler::{InlineScheduler, TaskKind, TaskScheduler};
use std::sync::atomic::{AtomicUsize, Ordering};

let calls = AtomicUsize::new(0);
InlineScheduler.scope_workers(TaskKind::FinalizeBodies, 1, &|worker| {
    assert_eq!(worker, 0);
    calls.fetch_add(1, Ordering::Relaxed);
});
assert_eq!(calls.load(Ordering::Relaxed), 1);
```

## Cargo Features

| Feature | Effect |
| --- | --- |
| `std` *(default)* | Enables `ScopedThreadScheduler`, `ResidentThreadPool`, and runtime SIMD detection |
| `glam` | Forwards `From`/`Into` conversions via `baryx-foundation/glam` |
| `bytemuck` | Forwards `Pod`/`Zeroable` derives via `baryx-foundation/bytemuck` |
| `serde` | Forwards `#![no_std]` zero-allocation `Serialize`/`Deserialize` via `baryx-foundation/serde` |

## License

Dual-licensed under [MIT](https://github.com/Latias94/baryx/blob/main/LICENSE-MIT) or [Apache-2.0](https://github.com/Latias94/baryx/blob/main/LICENSE-APACHE) at your option.
