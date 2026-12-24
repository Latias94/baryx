# verim

**Bit-exact math for Rust simulations, from scalar reference code to eight SIMD lanes.**

Use `verim` on its own for lockstep games, rollback clients and offline replay checks.
It is `#![no_std]` with zero mandatory dependencies and no `alloc`, even with `std` enabled.
Its deterministic kernels use separate multiply and add operations, with no FMA or
platform `libm` calls. Optional conversions let rendering code use its own math types.

[API reference](https://docs.rs/verim) · [Runnable parity check](https://github.com/Latias94/baryx/blob/main/crates/verim/examples/verim_simd_parity.rs) · [Benchmark harness](https://github.com/Latias94/baryx/tree/main/bench/compare)

## Quickstart

```toml
[dependencies]
verim = { version = "0.1", default-features = false }
```

```rust
use verim::{Mat4, Quat, Vec3, fp_guard::DeterministicFpGuard};

let _fp = DeterministicFpGuard::enter();
let facing = Quat::from_axis_angle(Vec3::Y, 1.0);
let pose = Quat::IDENTITY.slerp(facing, 0.5);
let position = Vec3::new(2.0, 0.0, -4.0);
let model = Mat4::from_rotation_translation(pose, position);
assert_eq!(model.transform_point3(Vec3::ZERO), position);
```

Use `Vec2`, `Vec3` and `Vec4` for components, `Rot2` and `Quat` for rotations,
`Transform2` and `Transform3` for rigid poses, and `Aabb2` and `Aabb3` for bounds.
`Mat4` uses column vectors and right-handed projections with depth in `[0, 1]`.
Scalar functions and generic SIMD kernels are exported through `verim::math` and at the crate root.

## Run the same math on five backends

| Backend | Lanes | Selection |
| --- | ---: | --- |
| `Scalar4` | 4 | Portable fallback and reference implementation |
| `Sse2` | 4 | x86-64 with baseline SSE2 |
| `Avx2` | 8 | x86-64 with AVX2 detected at runtime or enabled at compile time |
| `Neon` | 4 | AArch64 with NEON |
| `Wasm128` | 4 | WebAssembly with `-C target-feature=+simd128` |

Native code assumes IEEE-754 round-to-nearest-even and gradual underflow. Scope
`DeterministicFpGuard` on each worker when the host may change those settings.
Compare builds of the same crate version with the fixed math corpus.

```rust
use verim::{parity_digest, simd::SimdMode};

let reference = parity_digest(SimdMode::Scalar4);
assert_eq!(reference, parity_digest(SimdMode::Wide4));
assert_eq!(reference, parity_digest(SimdMode::Auto));
```

The measured digest was `0x97a74f318212cca7`. Parity compares the bits from verim
backends. Other libraries may round differently. The parity digest uses FNV-1a and
is separate from the physics world's BLAKE3 state digest.

## Four bytes per orientation

`quant` stores the three smaller quaternion components and the index of the omitted
component. Both signs of an orientation have one encoding. Send little-endian bytes
and compare orientations by absolute dot product after this lossy round trip.

```rust
use verim::{Quat, Vec3, quant};

let pose = Quat::from_axis_angle(Vec3::Y, 0.625);
let bytes = quant::pack_quat_smallest_three_u32(pose).to_le_bytes();
let received = quant::unpack_quat_smallest_three_u32(u32::from_le_bytes(bytes));
assert!(pose.dot(received).abs() > 0.99999);
```

A 64-bit smallest-three format is available for higher precision. Scalar grids and
XYZ triples of `u16` require matching bounds on both peers.

## Performance

Median **ns per item**, lower is faster. One x86-64 AVX2 release run of `verim-bench`
with Rust 1.100.0 on Windows used 3 warm-up and 11 timed rounds of 32 batches.
Each batch held 16,384 inputs for vectors, quaternions and functions, or 8,192 for
matrices. The last three verim rows use eight lanes. A dash means the harness did
not time that combination.

| f32 kernel | verim | std | glam 0.34.4 | nalgebra 0.35.0 |
| --- | ---: | ---: | ---: | ---: |
| Vec3 dot + cross + normalize | 3.161 | — | 1.710 | 1.733 |
| Quat multiply + rotate Vec3 | 2.674 | — | 4.560 | 2.623 |
| Quat slerp | 34.267 | — | 18.767 | 28.097 |
| Mat4 multiply | 9.960 | — | 4.171 | 8.707 |
| Mat4 inverse | 25.921 | — | 6.868 | 37.231 |
| `sin_cos` | 0.918 | 12.786 | — | — |
| `exp` | 0.792 | 3.097 | — | — |
| `ln` | 0.841 | 3.508 | — | — |

Timing varies by CPU, compiler and input distribution. To repeat both checks from the repository root, run

```sh
cargo run --locked -p verim --example verim_simd_parity
cargo run --locked --release --manifest-path bench/compare/Cargo.toml --bin verim-bench
```

## Cargo features

| Feature | Effect |
| --- | --- |
| `std` (default) | Runtime AVX2 detection on x86-64 and standard binary32 square root. Without it, AVX2 requires a compile-time target feature. |
| `glam` | Component-preserving `From` conversions for supported math types. |
| `bytemuck` | `Pod` and `Zeroable` for supported plain data types. |
