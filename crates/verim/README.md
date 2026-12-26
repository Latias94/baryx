# verim

**Bit-exact math for Rust simulations, from scalar reference code to eight SIMD lanes.**

Use `verim` on its own for lockstep games, rollback clients, animation pipelines, RL environments,
and offline replay verification. It is `#![no_std]` with zero mandatory dependencies, zero heap
allocation (even with `std` enabled), and **MSRV 1.85** (Edition 2024). Its deterministic kernels
use separate multiply and add operations, with no hardware FMA and no platform `libm` calls.
Optional conversions let rendering code keep using `glam` at the frame boundary.

[API reference](https://docs.rs/verim) · [Runnable parity check](https://github.com/Latias94/baryx/blob/main/crates/verim/examples/verim_simd_parity.rs) · [Benchmark harness](https://github.com/Latias94/baryx/tree/main/bench/compare)

## Cross-ISA Determinism Contract & Verification Matrix

| Input / Operation Class | Contract Guarantee | Cross-ISA Verification |
| --- | --- | --- |
| **Finite, `±0.0`, subnormals, `±Inf`** | **0-bit exact** across `Scalar4`, `Sse2`, `Avx2 (W8)`, `Neon`, and `Wasm128` under `DeterministicFpGuard` (`FTZ=0, DAZ=0, RNE`, zero FMA, exact IEEE `div`/`sqrt`). | Exhaustive 2³² sweep on all 11 unary `f32` SIMD kernels + CI matrix (`x86_64`, `aarch64` NEON, and `wasm32-wasip1` `Wasm128` via `wasmtime`). |
| **`NaN` inputs (`+qNaN` `0x7FC0_0000`, `-qNaN` `0xFFC0_0000`, `±payload`)** | Transcendentals, `sqrt`, `Simd64::{div, sqrt}`, `dot3_f64`, `Mat4::{mul_vec4, mul_mat4}`, and slice reducers converge to canonical `f32::NAN` / `f64::NAN`. Dual-sign `±qNaN` escape guards prevent NaN sign bits from leaking into diverging finite values or wire codes. | Dual-sign `±qNaN` & `±payload` probes in `parity_digest`, `parity_digest_f64`, and `nan_sign_does_not_escape_into_finite_values`. |
| **Horizontal slice reductions (`sum_f32`, `sum_sq_f32`, `dot_f32`)** | **Virtual 8-Lane (`BLOCK = 8`) reduction tree** (`W8` uses 1 × 8-lane accumulator; `W4`/`Scalar4` use 2 × 4-lane accumulators) initialized to `-0.0` with inactive tail lanes masked to `-0.0`, folded in identical order `((b0 + b2) + (b1 + b3))`. Bit-exact for every slice length `0..=N`. | Verified for every length `0..=65`, signed-zero preservation, cancellation, and non-multiple-of-8 corpus slices across all backends. |
| **Batch elementwise maps (`sin_cos_slice`, `atan2_slice`, `exp_slice`, `ln_slice`, `powf_slice`, `sqrt_slice`)** | Safe-domain tail padding (`1.0`) prevents dummy lanes from triggering domain NaNs, Payne-Hanek fallbacks, or subnormal penalties while producing lane-by-lane bits identical to scalar kernels. | Verified across `Scalar4`, `Wide4`, `Auto`, and `Wasm128` for partial and multi-chunk slice lengths. |

## Standard Layered Integration Pattern (Simulation -> `glam` Render)

Keep the deterministic tick in `verim` under `DeterministicFpGuard`, then convert at zero cost to
`glam` (`features = ["glam"]`) once per rendered frame:

```rust
use verim::{
    Mat4, Quat, Vec3, dot_f32, fp_guard::DeterministicFpGuard, simd::SimdMode, sin_cos_slice,
};

fn tick_and_build_render_matrix(angles: &[f32], weights: &[f32]) -> glam::Mat4 {
    let _fp = DeterministicFpGuard::enter();
    let mut sines = [0.0_f32; 8];
    let mut cosines = [0.0_f32; 8];
    let n = angles.len().min(8);
    sin_cos_slice(SimdMode::Auto, &angles[..n], &mut sines[..n], &mut cosines[..n]).unwrap();
    let heading = dot_f32(SimdMode::Auto, &sines[..n], &weights[..n]).unwrap();
    let pose = Quat::from_axis_angle(Vec3::Y, heading);
    let model = Mat4::from_rotation_translation(pose, Vec3::new(2.0, 0.0, -4.0));
    model.into() // Zero-cost conversion to `glam::Mat4` at the render boundary.
}
```

## Quickstart

```toml
[dependencies]
verim = { version = "0.4", default-features = false }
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

Use `Vec2`, `Vec3`, and `Vec4` for single-precision vectors, `DVec2`, `DVec3`, and `DVec4` for
binary64 coordinates, `Rot2`, `Quat`, and `DQuat` for rotations, `Transform2`, `Transform3`,
`WorldTransform2F64`, and `WorldTransform3F64` for rigid poses, and `Aabb2`/`Aabb3` for bounds.
`Mat4` and `DMat4` use column vectors and right-handed projections with clip-space depth in `[0, 1]`.

## Virtual 8-Lane Reducers & SoA Slice Helpers

For Structure-of-Arrays (SoA) data, `verim` provides 100% safe, zero-allocation slice reducers and
maps at both `verim::simd` and the crate root:

- **Virtual 8-Lane Reducers** (width-invariant `W8 == W4 == Scalar4` for every length `0..=N`):
  `sum_f32`, `sum_sq_f32`, `dot_f32` (plus `#[inline(always)]` `*_simd` forms for inside an active
  `SimdDispatch` stage).
- **Safe-Domain Batch Slice Maps**:
  `sin_cos_slice`, `atan2_slice`, `exp_slice`, `ln_slice`, `powf_slice`, `sqrt_slice`, plus generic
  `map_f32_slice`, `map_f32_in_place`, and `zip_map_f32_slice` over `SimdUnaryOp` / `SimdBinaryOp`.

```rust
use verim::{dot_f32, simd::SimdMode, sin_cos_slice, sum_f32, sum_sq_f32};

let xs = [-1.5_f32, 0.25, 0.5, 1.0, -0.75, 2.0, -0.0, 0.125, 3.0];
let ys = [0.5_f32, 2.0, -1.0, 1.5, 0.25, -0.5, 0.0, 4.0, -0.25];
assert_eq!(sum_f32(SimdMode::Auto, &xs).to_bits(), sum_f32(SimdMode::Scalar4, &xs).to_bits());
assert_eq!(sum_sq_f32(SimdMode::Auto, &xs).to_bits(), sum_sq_f32(SimdMode::Scalar4, &xs).to_bits());
assert_eq!(
    dot_f32(SimdMode::Auto, &xs, &ys).unwrap().to_bits(),
    dot_f32(SimdMode::Scalar4, &xs, &ys).unwrap().to_bits(),
);

let mut out_sin = [0.0_f32; 9];
let mut out_cos = [0.0_f32; 9];
sin_cos_slice(SimdMode::Auto, &xs, &mut out_sin, &mut out_cos).unwrap();
```

## Domain-Agnostic Threshold Overloads (`_eps`)

Default `flush_subnormal_f32`, `Simd::flush_subnormal`, `Simd64::flush_subnormal`, and
`normalize_or_zero()` use `SUBNORMAL_FLUSH_THRESHOLD = 1e-20`, which is tuned for MKS physics
simulations (meters, kilograms, seconds) to prevent native subnormal microcode stalls while
preserving `FTZ=0` parity with WebAssembly.

For **micro-scale geometry**, **normalized RL observation spaces**, or **astronomical coordinates**,
use the explicit-threshold `_eps` entry points without altering MKS defaults:

- `flush_subnormal_f32_eps(x, threshold)` / `flush_subnormal_f64_eps(x, threshold)`
- `Simd::flush_subnormal_eps(a, threshold)` / `Simd64::flush_subnormal_eps(a, threshold)`
- `normalize_or_zero_eps(min_len_sq)` on `Vec2`, `Vec3`, `Vec4`, `Quat`, `DVec2`, `DVec3`, `DVec4`,
  and `DQuat` (plus `normalize_or_identity_eps(min_len_sq)` on `Quat` and `DQuat`).

Passing `min_len_sq = 0.0` normalizes every finite nonzero vector (including subnormals) using
overflow- and underflow-safe rescaling. Negative or non-finite thresholds safely return zero.

```rust
use verim::{Vec3, flush_subnormal_f32_eps};

let micro = Vec3::new(1.0e-25, 0.0, 0.0);
assert_eq!(micro.normalize_or_zero(), Vec3::ZERO); // MKS 1e-20 floor
assert_eq!(micro.normalize_or_zero_eps(0.0), Vec3::X); // Micro-scale preserved
assert_eq!(flush_subnormal_f32_eps(1.0e-25, 1.0e-30), 1.0e-25);
```

### Fixed-size Serde tuples

Enable `serde` to serialize or deserialize all 22 public math structs, including
`WorldTransform2F64` and `WorldTransform3F64`. The implementation needs neither
the standard library nor a heap. A format may have its own requirements.

```toml
[dependencies]
verim = { version = "0.4", default-features = false, features = ["serde"] }
serde = { version = "1.0", default-features = false }
```

Each struct is a fixed tuple of its public fields in declaration order. Vectors and
quaternions use `x, y, z, w` (as applicable), `Rot2` uses `cos, sin`, and matrices
contain nested column vectors. `SymMat2` uses `xx, xy, yy` and `SymMat3` uses
`xx, yy, zz, xy, xz, yz`. Bounds use `(min, max)` and poses use `(p, q)`. World poses
retain binary64 translations and binary32 rotations. Decoding preserves the supplied
components without normalizing them. Choose a binary format that preserves IEEE bits
if signed zero and NaN payloads matter.

```rust
use serde::{Deserialize, Serialize, de::value::{Error, SeqDeserializer}};
use verim::DVec2;

let fields = [10_000_000.25, -0.0_f64];
let input = SeqDeserializer::<_, Error>::new(fields.into_iter());
let point = DVec2::deserialize(input).unwrap();
assert_eq!(point.x, fields[0]);
assert_eq!(point.y.to_bits(), fields[1].to_bits());
fn accepts_serializable(_: &impl Serialize) {}
accepts_serializable(&point);
```

## Run the same math on five backends

| Backend | f32 lanes | f64 lanes | Selection |
| --- | ---: | ---: | --- |
| `Scalar4` | 4 | 2 | Portable fallback and reference implementation |
| `Sse2` | 4 | 2 | x86-64 with baseline SSE2 |
| `Avx2` | 8 | 4 | x86-64 with AVX2 detected at runtime or enabled at compile time |
| `Neon` | 4 | 2 | AArch64 with NEON |
| `Wasm128` | 4 | 2 | WebAssembly with `-C target-feature=+simd128` |

Native code assumes IEEE-754 round-to-nearest-even and gradual underflow. Scope
`DeterministicFpGuard` on each worker when the host may change those settings.
Compare builds of the same crate version with the fixed math corpus.

```rust
use verim::{parity_digest, simd::SimdMode};

let reference = parity_digest(SimdMode::Scalar4);
assert_eq!(reference, parity_digest(SimdMode::Wide4));
assert_eq!(reference, parity_digest(SimdMode::Auto));
```

The measured binary32 corpus digest is `0x3c70ddd09aecfda7` (and binary64 `0xaa2e6373e1605cbe`),
verified **0-bit identical** across real hardware and JIT targets:

- **x86-64 Windows** (`Scalar4`, `Sse2` ×4, `Avx2` ×8): `0x3c70ddd09aecfda7` / `0xaa2e6373e1605cbe`
- **AArch64 Apple Silicon** (`Scalar4`, `Neon` ×4): `0x3c70ddd09aecfda7` / `0xaa2e6373e1605cbe`
- **WebAssembly SIMD128** (`wasm32-wasip1 -C target-feature=+simd128` via `wasmtime` ARM64 JIT): `0x3c70ddd09aecfda7` / `0xaa2e6373e1605cbe`

Other libraries may round differently. The parity digest uses FNV-1a and is separate from a physics
world's BLAKE3 state digest.

### Binary64 batches

`dispatch_simd64` uses the same `SimdLevel` and `SimdMode` as binary32.
`Scalar4` selects the two-lane `Scalar2Token`, `Wide4` selects a two-lane hardware
backend when available, and `Auto` can select four-lane AVX2. Use `S::LANES` in
binary64 loops. `load` and `store` return `SliceTooShort` for an incomplete vector.
`from_array` reads the active prefix of four values and `to_array` pads with zeros.

```rust
use verim::{parity_digest_f64, simd::{Simd64, Simd64Kernel, SimdLevel, SimdMode,
    dispatch_simd64, dot3_f64}};

struct Length;
impl Simd64Kernel for Length {
    type Output = f64;

    #[inline(always)]
    fn call<S: Simd64>(self, s: S) -> f64 {
        let xyz = [s.splat(3.0), s.splat(4.0), s.splat(0.0)];
        s.to_array(s.sqrt(dot3_f64(s, xyz, xyz)))[0]
    }
}

assert_eq!(dispatch_simd64(SimdLevel::detect(), Length), 5.0);
let reference = parity_digest_f64(SimdMode::Scalar4);
assert_eq!(parity_digest_f64(SimdMode::Wide4), reference);
assert_eq!(parity_digest_f64(SimdMode::Auto), reference);
```

The binary64 corpus digest is `0xaa2e6373e1605cbe`. It includes signed zeros,
subnormals, the flush threshold, explicit `_eps` flushing, coordinates near 10 million,
infinities, dual-sign `±qNaN` probes, and finite extremes. `mul_add_separate` rounds twice.
Only an explicit `flush_subnormal` / `flush_subnormal_eps` maps tiny magnitudes to positive zero.
Both `min` and `max` choose the second operand on ties and unordered comparisons.

## Optional Wire & Sorting Utilities (`quant` & `embed_index`)

Beyond core deterministic math and SIMD kernels, `verim` includes two self-contained utilities
that simulations can opt into without pulling extra crates:

- **`quant` (wire quantization)**: 32-bit and 64-bit smallest-three quaternion packing, uniform
  `u16`/`u32` and symmetric unit `i16` grids, XYZ `u16` triples, and semi-open `i64` dyadic
  lattices (`quantize_dyadic_i64`) for deterministic snapshots and rollback netcode.
- **`Simd::embed_index` / `Simd::min_index` (argmin sorting utility)**: embeds a 7-bit lane index
  into the low mantissa bits of non-negative `f32` keys so horizontal `min_index` recovers the
  winning lane index in a few instructions without branchy argmin tracking (useful for SAT axis
  selection, BVH candidate sorting, and argmin queries).

```rust
use verim::{Quat, Vec3, quant};

let pose = Quat::from_axis_angle(Vec3::Y, 0.625);
let bytes = quant::pack_quat_smallest_three_u32(pose).to_le_bytes();
let received = quant::unpack_quat_smallest_three_u32(u32::from_le_bytes(bytes));
assert!(pose.dot(received).abs() > 0.99999);
```

## Performance

Median **nanoseconds per item** on an Intel Core i7-11700 running Windows x86-64,
using Rust 1.100.0, release mode and thin LTO (post-Tier A + Tier B optimized kernels,
matching root `README.md` and `benchmarks/overview.mdx` with 3-platform verified digests
`0x3c70ddd09aecfda7` / `0xaa2e6373e1605cbe`). Each round processes 32 batches
of 16,384 items. The harness discards three warm-up rounds and reports the median
of 11 timed rounds. Each cell below is the median of three such runs. Inputs are seeded and shared across implementations. Lower is faster.

### Binary32 transcendentals

| Kernel | verim scalar | Scalar4 | SSE2 ×4 | AVX2 ×8 | simba wide | simba wide + libm_force | std |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `sin_cos` | 7.114 | 4.079 | 2.064 | 1.029 | 2.212 | 15.788 | 12.750 |
| `atan2` | 1.838 | 1.937 | 1.958 | 0.992 | 15.337 | 18.895 | 16.019 |
| `exp` | 1.444 | 1.548 | 1.642 | 1.184 | 2.693 | 4.755 | 2.762 |
| `ln` | 1.937 | 1.521 | 1.812 | 1.365 | 3.076 | 4.003 | 3.155 |
| `powf` | 11.859 | 5.041 | 5.496 | 2.831 | 7.606 | 50.047 | 7.320 |

The scalar column calls one function per item. Scalar4 uses the portable four-lane
kernel. Both simba columns use `simba 0.10.2` and `WideF32x4`. Only the
`libm_force` column comes from the second build, which enables `simba-deterministic`.
Cargo unifies features within a build, so run the two commands separately. The
default physics comparison keeps its existing math settings.

For the three verim vector backends the maximum observed errors were 1, 2, 1, 1, 1 ULP
in table order, relative to binary64 platform results rounded to binary32. These
sample errors and the cross-backend bit checks measure different properties.

### Binary64 geometry

| Kernel | Scalar2 | SSE2 ×2 | AVX2 ×4 |
| --- | ---: | ---: | ---: |
| f64 distance (dot + sqrt) | 0.980 | 1.043 | 0.828 |
| f64 slab_aabb | 1.511 | 1.668 | 0.849 |

The inputs are three coordinate arrays centered at 10 million. Distance subtracts
the common origin before the dot product and square root. The slab test casts a ray
from that origin against unit boxes, returning entry distance in ray parameters
or positive infinity on a miss. LLVM may vectorize the portable Scalar2 loops.

### Binary32 linear algebra

| Kernel | verim | glam 0.34.4 | nalgebra 0.35.0 |
| --- | ---: | ---: | ---: |
| `Vec3` normalize_or_zero | 1.574 | 1.505 | — |
| `Vec3` normalize | — | 0.948 | — |
| `Vec3` dot + cross + normalize_or_zero | 3.612 | 2.224 | — |
| `Vec3` dot + cross + normalize | — | 1.900 | 1.978 |
| Quat multiply + rotate Vec3 | 3.006 | 4.837 | 2.645 |
| Quat slerp | 23.096 | 18.179 | 29.898 |
| Mat4 multiply | 4.735 | 3.787 | 8.039 |
| Mat4 inverse | 9.952 | 7.245 | 36.136 |

A dash marks an unmeasured combination. The unchecked normalization paths assume
nonzero inputs. Verim rescales extreme vectors and can fall back to binary64 for
ill-conditioned inverses. The benchmark uses diagonally dominant matrices.

### Quaternion wire quantization

| Wire size | Pack | Unpack |
| --- | ---: | ---: |
| 32 bits | 11.372 | 7.601 |
| 64 bits | 10.594 | 7.778 |

An exhaustive 16-thread release sweep over all 2³² (4,294,967,296) binary32 inputs verified **0-bit difference** across `Scalar4`, `Sse2`, and `Avx2` on all 11 unary SIMD kernels (`sin`, `cos`, `tan`, `asin`, `acos`, `atan`, `exp`, `exp2`, `ln`, `log2`, `sqrt`), with proven worst-case bounds `sqrt_f32 = 0 ULP`, `acos`/`exp`/`exp2`/`ln` ≤ 1 ULP, `sin`/`cos`/`asin`/`log2` ≤ 2 ULP, and `atan` ≤ 3 ULP.

Timing varies by CPU, compiler and input distribution. To repeat the checks from the repository root, run

```sh
cargo run --locked -p verim --example verim_simd_parity
cargo run --locked --release --manifest-path bench/compare/Cargo.toml --bin verim-bench -- --mode batch
cargo run --locked --release --manifest-path bench/compare/Cargo.toml --bin verim-bench --features simba-deterministic -- --mode batch
```

## Cargo features

| Feature | Effect |
| --- | --- |
| `std` (default) | Runtime AVX2 detection on x86-64 and standard binary32 square root. Without it, AVX2 requires a compile-time target feature. |
| `serde` | Fixed tuples for all math structs, with no default Serde features. |
| `glam` | Component-preserving `From` conversions for supported math types. |
| `bytemuck` | `Pod` and `Zeroable` for supported plain data types. |
