# verim

**Bit-exact math for Rust simulations, from scalar reference code to eight SIMD lanes.**

Use `verim` on its own for lockstep games, rollback clients, animation pipelines, and offline replay checks.
It is `#![no_std]` with zero mandatory dependencies, no `alloc` (even with `std` enabled), and **MSRV 1.85** (Edition 2024).
Its deterministic kernels use separate multiply and add operations, with no FMA or
platform `libm` calls. Optional conversions let rendering code use its own math types.

[API reference](https://docs.rs/verim) · [Runnable parity check](https://github.com/Latias94/baryx/blob/main/crates/verim/examples/verim_simd_parity.rs) · [Benchmark harness](https://github.com/Latias94/baryx/tree/main/bench/compare)

## Quickstart

```toml
[dependencies]
verim = { version = "0.2", default-features = false }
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
Scalar functions and generic SIMD kernels (including transcendental math and animation/bit-packing helpers `i32_to_f32`, `sar_i32`, `neg_if`, `is_finite`, and `active_lanes_mask`) are exported through `verim::math`, `verim::simd`, and at the crate root.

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

The measured digest was `0x3b8b5e0c68403439`. Parity compares the bits from verim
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

Median **ns per item** (batch mode, 16,384 items per batch, lower is faster) from an idle-CPU x86-64 AVX2 release run of `verim-bench` on Windows with Rust 1.100.0 (3 warm-up and 11 timed rounds; `Scalar4 == Sse2 == Avx2 == Neon` digest `0x3b8b5e0c68403439`).

### Linear algebra (`f32`, scalar batch vs `glam` and `nalgebra`)

**Fairness note**: `verim` enforces bit-exact cross-ISA determinism (no hardware FMA, no platform `libm`), uses compact 4-byte-aligned `#[repr(C)]` types, rescales extreme vectors in `normalize_or_zero`, and routes ill-conditioned or extreme-scale `Mat4::inverse_or_zero` inputs to a binary64 fallback. `glam 0.34.4` uses 16-byte-aligned SSE for `Quat`/`Mat4` and platform `libm` (`acos`) in `slerp`; `nalgebra 0.35.0` uses unchecked `normalize()`.

| Kernel (`f32`) | verim (deterministic) | glam 0.34.4 | nalgebra 0.35.0 | Contract difference |
| --- | ---: | ---: | ---: | --- |
| `Vec3::normalize_or_zero` | 2.036 | **1.532** | — (`0.890` glam `normalize`) | `verim` rescales overflow/subnormal inputs safely |
| `Vec3` dot + cross + normalize | 3.557 | 2.254 (`normalize_or_zero`) | **1.885** (`normalize`) | `nalgebra` omits zero/overflow guard |
| `Quat` multiply + rotate `Vec3` | 2.927 | 4.555 | **2.560** | 1.56× faster than `glam` with zero FMA |
| `Quat::slerp` | 26.989 | **18.074** | 27.835 | Faster than `nalgebra`; `glam` calls host `libm::acos` |
| `Mat4` multiply | 4.710 | **3.685** | 7.835 | 1.66× faster than `nalgebra`; 4-byte packed `#[repr(C)]` |
| `Mat4` inverse (`inverse_or_zero`) | 10.315 | **6.894** | 34.429 | 3.34× faster than `nalgebra`; auto `f64` ill-conditioned fallback |

### Deterministic transcendentals (`f32`, scalar 1× through AVX2 8× vs `std` libm)

Both **1× scalar** (apples-to-apples against scalar `std`) and **4× SSE2 / 8× AVX2** batch timings are reported below. Every lane produces the **exact same bits** across `Scalar4`, `Sse2`, `Avx2`, `Neon`, and `Wasm128`. `glam` and `nalgebra` delegate transcendentals to `std` (platform `libm`), which can diverge across OSes and CPUs.

| Kernel (`f32`) | verim scalar (1×) | verim SSE2 (4×) | verim AVX2 (8×) | `std` f32 (`libm`, 1×) | AVX2 vs `std` | Max ULP |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| `sin_cos` | 8.341 | 1.786 | **0.880** | 12.831 | **14.6×** | ≤ 2 (1 on bench set) |
| `atan2` | 2.563 | 2.654 | **1.282** | 16.654 | **13.0×** | ≤ 3 |
| `exp` | 1.675 | 1.624 | **0.761** | 2.567 | **3.4×** | ≤ 1 |
| `ln` | 1.619 | 1.731 | **1.074** | 2.914 | **2.7×** | ≤ 1 |
| `powf` | 20.093 | 5.513 | **3.069** | 7.181 | **2.3×** | 1 on bench set |

> Scalar `verim::powf` evaluates binary64 range reduction per scalar call (slower than `std` for isolated single calls); batched `verim::powf_simd` packs the binary64 reduction across lanes and beats `std` by 2.3× at 1 ULP while remaining bit-identical to scalar `verim::powf`.

### Quaternion wire quantization (`verim::quant`, deterministic smallest-three)

`glam`, `nalgebra`, and `std` do not ship built-in quaternion bit-packing; these numbers show standalone encoding/decoding throughput for rollback snapshots and animation streams.

| Format | Wire size | Pack (ns/op) | Unpack (ns/op) |
| --- | ---: | ---: | ---: |
| `pack/unpack_quat_smallest_three_u32` | 4 bytes | **13.119** | **6.917** |
| `pack/unpack_quat_smallest_three_u64` | 8 bytes | **12.796** | **6.772** |

An exhaustive 16-thread release sweep over all 2³² (4,294,967,296) binary32 inputs verified **0-bit difference** across `Scalar4`, `Sse2`, and `Avx2` on all 11 unary SIMD kernels (`sin`, `cos`, `tan`, `asin`, `acos`, `atan`, `exp`, `exp2`, `ln`, `log2`, `sqrt`), with proven worst-case bounds `sqrt_f32 = 0 ULP`, `acos`/`exp`/`exp2`/`ln` ≤ 1 ULP, `sin`/`cos`/`asin`/`log2` ≤ 2 ULP, and `atan` ≤ 3 ULP.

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
