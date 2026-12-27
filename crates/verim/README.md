# verim

**Same math, every CPU—fast SIMD without cross-platform drift.**

Zero-dependency, `#![no_std]`, zero-allocation 2D/3D math and wide SIMD for Rust games, physics, AI, and rollback netcode.

[docs.rs](https://docs.rs/verim) · [crates.io](https://crates.io/crates/verim) · [Baryx Ecosystem](https://frankorz.com/baryx/showcase/ecosystem/) · [Cross-ISA Parity Example](https://github.com/Latias94/baryx/blob/main/crates/verim/examples/verim_simd_parity.rs) · [Benchmarks](https://github.com/Latias94/baryx/tree/main/bench/compare)

---

## Why `verim`?

- **0-bit cross-ISA reproducibility** — identical IEEE-754 output bits across `Scalar4`, x86-64 `Sse2` / `Avx2 (W8)`, AArch64 `Neon`, and WebAssembly `Wasm128`, verified on real hardware and `wasmtime`.
- **Truly self-contained** — `#![no_std]`, **zero mandatory dependencies**, **zero heap allocation** (even with `std` enabled), and **MSRV 1.85** (Edition 2024).
- **Fast wide deterministic kernels** — no hardware FMA, no platform `libm`, exact IEEE `div`/`sqrt`, and `AVX2 ×8` transcendentals (`sin_cos`, `atan2`, `exp`, `ln`, `powf`) running **1.0–2.8 ns/item** within **0–3 ULP**.
- **Clean render-boundary interop** — run your lockstep/rollback simulation in `verim` under `DeterministicFpGuard`, then convert zero-cost to `glam` (`features = ["glam"]`) once per rendered frame.

## Quickstart

```toml
[dependencies]
verim = { version = "0.4", default-features = false }
# Optional integrations:
# verim = { version = "0.4", default-features = false, features = ["glam", "serde", "bytemuck"] }
```

```rust
use verim::{
    Mat4, Quat, Vec3, dot_f32, fp_guard::DeterministicFpGuard, simd::SimdMode, sin_cos_slice,
};

let _fp = DeterministicFpGuard::enter();

// 1. Width-invariant wide SIMD slice math (W8 == W4 == Scalar4 for any length).
let angles = [0.25_f32, 0.5, -0.75, 1.0, 0.125];
let weights = [0.2_f32; 5];
let (mut sines, mut cosines) = ([0.0_f32; 5], [0.0_f32; 5]);
sin_cos_slice(SimdMode::Auto, &angles, &mut sines, &mut cosines).unwrap();
let heading = dot_f32(SimdMode::Auto, &sines, &weights).unwrap();

// 2. Deterministic rigid pose & matrix math.
let pose = Quat::IDENTITY.slerp(Quat::from_axis_angle(Vec3::Y, heading), 0.5);
let model = Mat4::from_rotation_translation(pose, Vec3::new(2.0, 0.0, -4.0));
assert_eq!(model.transform_point3(Vec3::ZERO), Vec3::new(2.0, 0.0, -4.0));

// With `features = ["glam"]`:
// let render_mat: glam::Mat4 = model.into();
```

## Types & Modules at a Glance

| Module / Area | Highlights |
| --- | --- |
| **2D / 3D / 4D Math** (`verim::math`, re-exported at root) | `Vec2`/`Vec3`/`Vec4`, `DVec2`/`DVec3`/`DVec4`, `Rot2`, `Quat`/`DQuat`, `Mat2`/`Mat3`/`Mat4`, `SymMat2`/`SymMat3`, `DMat3`/`DMat4`, `Transform2`/`Transform3`, `WorldTransform2F64`/`WorldTransform3F64`, `Aabb2`/`Aabb3`. Right-handed `Mat4`/`DMat4` with clip-space depth in `[0, 1]`. |
| **Wide SIMD** (`verim::simd`) | `Simd` (`f32`, 4 or 8 lanes) and `Simd64` (`f64`, 2 or 4 lanes) tokens via `dispatch_simd` / `dispatch_simd64`, plus `Simd::embed_index` / `min_index` for branchless 7-bit argmin sorting. |
| **SoA Slice Helpers** (`verim::simd`, crate root) | Virtual 8-Lane reducers (`sum_f32`, `sum_sq_f32`, `dot_f32`) with bit-exact results for every length `0..=N`, plus safe-domain batch maps (`sin_cos_slice`, `atan2_slice`, `exp_slice`, `ln_slice`, `powf_slice`, `sqrt_slice`, `map_f32_slice`, `zip_map_f32_slice`). |
| **FP Control Guard** (`verim::fp_guard`) | `DeterministicFpGuard` enforces IEEE-754 round-to-nearest-even (`RNE`) and gradual underflow (`FTZ=0, DAZ=0`) per thread/worker and restores host state on drop. |
| **Domain Thresholds (`_eps`)** | Default MKS subnormal flush (`1e-20`) plus explicit `_eps` overloads (`flush_subnormal_{f32,f64}_eps`, `normalize_or_zero_eps`, `normalize_or_identity_eps`) for micro-scale geometry, RL observations, or astronomical coordinates. |
| **Wire Quantization** (`verim::quant`) | 32-bit & 64-bit smallest-three quaternion packing, uniform `u16`/`u32` and unit `i16` grids, XYZ `u16` triples, and semi-open `i64` dyadic lattices (`quantize_dyadic_i64`) for lockstep snapshots and rollback netcode. |

## Cross-ISA Determinism Contract

### Five Verified Backends

| Backend | `f32` lanes | `f64` lanes | Selection |
| --- | ---: | ---: | --- |
| `Scalar4` | 4 | 2 | Portable reference implementation |
| `Sse2` | 4 | 2 | x86-64 baseline SSE2 |
| `Avx2` | 8 | 4 | x86-64 AVX2 (runtime-detected with `std`, or compile-time target feature) |
| `Neon` | 4 | 2 | AArch64 NEON |
| `Wasm128` | 4 | 2 | WebAssembly (`-C target-feature=+simd128`) |

### Guarantees & Verification Matrix

| Class | Contract Guarantee | Verification |
| --- | --- | --- |
| **Finite, `±0.0`, subnormals, `±Inf`** | **0-bit exact** across all 5 backends under `DeterministicFpGuard` (separate `mul` + `add`, no FMA, exact IEEE `div`/`sqrt`). | Exhaustive **2³²** (4,294,967,296) sweep on all 11 unary `f32` SIMD kernels + CI cross-ISA matrix (`x86_64`, `aarch64`, `wasm32-wasip1` via `wasmtime`). |
| **`NaN` inputs (`±qNaN`, `±payload`)** | Transcendentals, `sqrt`, `Simd64::{div, sqrt}`, `dot3_f64`, `Mat4::{mul_vec4, mul_mat4}`, and slice reducers converge to canonical `NAN`; dual-sign `±qNaN` escape guards prevent NaN sign bits from leaking into diverging finite values. | Dual-sign `±qNaN` & payload probes in `parity_digest` (`0x3c70ddd09aecfda7`) and `parity_digest_f64` (`0xaa2e6373e1605cbe`), verified bit-identical across Windows x86-64, Apple Silicon AArch64, and Wasm128. |
| **Slice reductions (`sum_f32`, `sum_sq_f32`, `dot_f32`)** | **Virtual 8-Lane (`BLOCK = 8`) reduction tree** initialized to `-0.0` with inactive tail lanes masked to `-0.0`, folded in identical order `((b0 + b2) + (b1 + b3))`. | Bit-exact across all backends for every slice length `0..=65`, signed-zero preservation, and cancellation corpora. |
| **Batch elementwise maps (`*_slice`)** | Safe-domain tail padding (`1.0`) prevents dummy lanes from triggering domain NaNs, Payne-Hanek fallbacks, or subnormal penalties while matching scalar bits lane-for-lane. | Verified across `Scalar4`, `Wide4`, `Auto`, and `Wasm128` on partial and multi-chunk slices. |

```rust
use verim::{parity_digest, parity_digest_f64, simd::SimdMode};

assert_eq!(parity_digest(SimdMode::Scalar4), parity_digest(SimdMode::Wide4));
assert_eq!(parity_digest(SimdMode::Scalar4), parity_digest(SimdMode::Auto));
assert_eq!(parity_digest_f64(SimdMode::Scalar4), parity_digest_f64(SimdMode::Auto));
```

## Micro-Scale Thresholds, Serde & Wire Packing

### Explicit `_eps` Thresholds

Default `flush_subnormal_f32` and `normalize_or_zero()` clamp magnitudes below `1e-20` (preventing native subnormal microcode stalls while preserving `FTZ=0` parity with WebAssembly). For micro-scale or normalized spaces, pass an explicit floor (`0.0` rescales every finite nonzero vector, including subnormals, without overflow or underflow):

```rust
use verim::{Vec3, flush_subnormal_f32_eps};

let micro = Vec3::new(1.0e-25, 0.0, 0.0);
assert_eq!(micro.normalize_or_zero(), Vec3::ZERO); // MKS 1e-20 floor
assert_eq!(micro.normalize_or_zero_eps(0.0), Vec3::X); // Micro-scale preserved
assert_eq!(flush_subnormal_f32_eps(1.0e-25, 1.0e-30), 1.0e-25);
```

### Fixed-Size `no_std` Serde & Netcode Quantization

- **`features = ["serde"]`**: serializes all 22 public math structs as fixed-length tuples in field-declaration order (`no_std`, zero allocation, preserves raw components without re-normalizing).
- **`verim::quant`**: deterministic bit-packing for snapshots and delta compression:

```rust
use verim::{Quat, Vec3, quant};

let pose = Quat::from_axis_angle(Vec3::Y, 0.625);
let packed = quant::pack_quat_smallest_three_u32(pose);
let unpacked = quant::unpack_quat_smallest_three_u32(packed);
assert!(pose.dot(unpacked).abs() > 0.99999);
```

## Performance

Median **nanoseconds per item** on Intel Core i7-11700 (Windows x86-64, Rust 1.100.0, `--release`, thin LTO). Each round processes 32 batches × 16,384 seeded items (3 warmup + median of 11 rounds, median of 3 runs). Lower is faster.

### Binary32 Transcendentals (with Exhaustive 2³² ULP Bounds)

| Kernel | Max ULP (2³²) | `verim` scalar | `Scalar4` | `SSE2 ×4` | `AVX2 ×8` | `simba` wide | `simba` + `libm_force` | `std` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `sin_cos` | ≤ 2 | 7.114 | 4.079 | 2.064 | **1.029** | 2.212 | 15.788 | 12.750 |
| `atan2` | ≤ 3 | 1.838 | 1.937 | 1.958 | **0.992** | 15.337 | 18.895 | 16.019 |
| `exp` | ≤ 1 | 1.444 | 1.548 | 1.642 | **1.184** | 2.693 | 4.755 | 2.762 |
| `ln` | ≤ 1 | 1.937 | 1.521 | 1.812 | **1.365** | 3.076 | 4.003 | 3.155 |
| `powf` | ≤ 1* | 11.859 | 5.041 | 5.496 | **2.831** | 7.606 | 50.047 | 7.320 |

*\*Observed corpus max error on `powf`; exhaustive 2³² unary sweep additionally verifies `sqrt_f32 = 0 ULP`, `acos`/`exp`/`exp2`/`ln` ≤ 1 ULP, `sin`/`cos`/`asin`/`log2` ≤ 2 ULP, and `atan` ≤ 3 ULP with 0-bit difference across `Scalar4`/`Sse2`/`Avx2`. `simba` uses `simba 0.10.2` (`WideF32x4`).*

### Binary64 Geometry & Linear Algebra & Wire Quantization

| Binary64 Kernel | `Scalar2` | `SSE2 ×2` | `AVX2 ×4` |
| --- | ---: | ---: | ---: |
| `f64` distance (`dot + sqrt` @ 10M origin) | 0.980 | 1.043 | **0.828** |
| `f64` `slab_aabb` (@ 10M origin) | 1.511 | 1.668 | **0.849** |

| Binary32 Linear Algebra | `verim` | `glam 0.34.4` | `nalgebra 0.35.0` |
| --- | ---: | ---: | ---: |
| `Vec3::normalize_or_zero` | 1.574 | 1.505 | — |
| `Vec3` dot + cross + `normalize_or_zero` | 3.612 | 2.224 | — |
| `Quat` multiply + rotate `Vec3` | 3.006 | 4.837 | 2.645 |
| `Quat::slerp` | 23.096 | 18.179 | 29.898 |
| `Mat4` multiply | 4.735 | 3.787 | 8.039 |
| `Mat4::inverse` | 9.952 | 7.245 | 36.136 |

| Quaternion Wire Quantization | Pack | Unpack |
| --- | ---: | ---: |
| 32-bit smallest-three | 11.372 | 7.601 |
| 64-bit smallest-three | 10.594 | 7.778 |

### Reproducing Parity & Benchmarks

```sh
cargo run --locked -p verim --example verim_simd_parity
cargo run --locked --release --manifest-path bench/compare/Cargo.toml --bin verim-bench -- --mode batch
cargo run --locked --release --manifest-path bench/compare/Cargo.toml --bin verim-bench --features simba-deterministic -- --mode batch
```

## Cargo Features

| Feature | Effect |
| --- | --- |
| `std` *(default)* | Runtime AVX2 detection on x86-64 and standard `f32::sqrt`. Without `std`, AVX2 requires a compile-time target feature. |
| `glam` | Zero-cost component-preserving `From` conversions with `glam`. |
| `serde` | `no_std`, zero-allocation fixed-tuple `Serialize` / `Deserialize` for all 22 public math structs. |
| `bytemuck` | `Pod` and `Zeroable` derives for supported plain data types. |

## License

Dual-licensed under [MIT](https://github.com/Latias94/baryx/blob/main/LICENSE-MIT) or
[Apache-2.0](https://github.com/Latias94/baryx/blob/main/LICENSE-APACHE), at your option.
