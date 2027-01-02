# baryx-foundation

**Shared `#![no_std]` + `alloc` storage, BVH4 trees, CoW paging, generational handles, and binary framing for Baryx.**

`baryx-foundation` is the depth-1 infrastructure layer shared by `baryx-core`, `baryx-geom2d`, `baryx-geom3d`, and every higher-level Baryx physics crate. It declares `#![no_std]` and `#![forbid(unsafe_code)]` (MSRV **1.88**, Edition 2024) and re-exports `verim::{fp_guard, math, quant, simd}`.

[API Reference](https://docs.rs/baryx-foundation) · [User Guide](https://frankorz.com/baryx/) · [Workspace Architecture](https://github.com/Latias94/baryx/blob/main/ARCHITECTURE.md)

## What's Inside

| Module | Responsibilities |
| --- | --- |
| `bvh` | 128-byte 4-wide SoA `Bvh4` trees (`Bvh4Tree2d`, `Bvh4Tree3d`, `DynamicBvh4_2d`, `DynamicBvh4_3d`) with incremental dynamic SAH sibling regrouping (`commit_updates_with_optimization`), tree `validate_invariants()`, `CollisionFilter`, and `f64` slab ray fallback |
| `cow` | Paged copy-on-write storage (`PagedCowVec`) and pre-allocated `CowPagePool` (`try_reserve_pages_only`, `try_reserve_directories`) for zero-allocation rollback |
| `id` | 64-bit generational handles (`BodyId`, `ShapeId`, `JointId`, `CompoundChildId`) backed by a deterministic min-heap `IdPool` |
| `binary` | Deterministic little-endian framing (`BARYXWLD`, `BARYXDLT`, `BARYXREC`, `BARYXSTR`, `BXLZ` block compression), safe-default `BinaryLimits`, cumulative `BinaryBudget`, and `RecordingLimits` |
| `hash` | Canonical BLAKE3 domain-separated state hashing (`CanonicalHasher`) |
| `error` | Typed zero-panic error enum (`PhysicsError`, `BinaryLimitKind`, including `BinaryLimitExceeded`) |

## Quickstart

```toml
[dependencies]
baryx-foundation = "0.8"
```

```rust
use baryx_foundation::cow::PagedCowVec;

let mut live = PagedCowVec::<u32, 64>::new();
let index = live.push(7);
let checkpoint = live.clone();
*live.get_mut(index).unwrap() = 9;
assert_eq!(checkpoint.get(index), Some(&7));
live.restore_from(&checkpoint);
assert_eq!(live.get(index), Some(&7));
```

## Cargo Features

| Feature | Effect |
| --- | --- |
| `std` *(default)* | Enables runtime SIMD detection and `std` streaming recording helpers |
| `glam` | Forwards `From`/`Into` conversions on re-exported `verim` math types |
| `bytemuck` | Forwards `Pod`/`Zeroable` derives on supported plain-data types |
| `serde` | Forwards `#![no_std]` zero-allocation `Serialize`/`Deserialize` on `verim` math types |

## License

Dual-licensed under [MIT](https://github.com/Latias94/baryx/blob/main/LICENSE-MIT) or [Apache-2.0](https://github.com/Latias94/baryx/blob/main/LICENSE-APACHE) at your option.
