# verim

Deterministic math, wide SIMD, and network quantization for native and WebAssembly builds.
The library is `#![no_std]`, uses no allocator, and has no mandatory dependencies.

| Feature | Effect |
| --- | --- |
| `std` (default) | Runtime AVX2 detection on x86-64 and the standard binary32 square root. |
| `glam` | Component-preserving `From` conversions for supported math types. |
| `bytemuck` | `Pod` and `Zeroable` for supported plain-data types. |

Use `default-features = false` for core-only builds. AVX2 then requires the compile-time
AVX2 target feature. Targets without baseline SSE2 (x86-64) or NEON (AArch64) use Scalar4.
On WebAssembly, `-C target-feature=+simd128` enables the SIMD128 backend.

## Math and transforms

Vectors, quaternions, matrices, scalar functions, and generic SIMD transcendentals are
available through `verim::math` and at the crate root. Exponentials and logarithms share
lane-parallel binary32 kernels with bit-identical results across scalar and SIMD backends
and at most two ULP of error for finite results.
`Mat4` uses column vectors and right-handed projections with depth in `[0, 1]`.

```rust
use verim::{Mat4, Quat, Vec3};

let facing = Quat::from_axis_angle(Vec3::Y, 1.0);
let pose = Quat::IDENTITY.slerp(facing, 0.5);
let model = Mat4::from_rotation_translation(pose, Vec3::new(2.0, 0.0, -4.0));
let center = model.transform_point3(Vec3::ZERO);
assert_eq!(center, Vec3::new(2.0, 0.0, -4.0));
```

## Quantization

`verim::quant` packs orientations into 32-bit and 64-bit smallest-three words, scalars into
bounded integer grids, and XYZ vectors into three `u16` values. The quaternion formats share
one encoding for both signs of an orientation. Use identical bounds at both ends of a connection.

```rust
use verim::{Quat, Vec3, quant};

let pose = Quat::from_axis_angle(Vec3::Y, 0.625);
let bytes = quant::pack_quat_smallest_three_u32(pose).to_le_bytes();
let received = quant::unpack_quat_smallest_three_u32(u32::from_le_bytes(bytes));
assert!(pose.dot(received) > 0.99999);
```

## Determinism checks

Native math expects IEEE-754 round-to-nearest-even with gradual underflow. At native host
boundaries, `verim::fp_guard::DeterministicFpGuard` scopes the thread's FP control settings.
`verim::simd` dispatches across Scalar4, SSE2, AVX2, NEON, and Wasm SIMD128 where available.

```rust
use verim::{parity_digest, simd::SimdMode};

assert_eq!(parity_digest(SimdMode::Scalar4), parity_digest(SimdMode::Auto));
```

Compare these diagnostic digests across builds using the same crate version.
