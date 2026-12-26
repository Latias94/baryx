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
verim = { version = "0.3", default-features = false }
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

### Fixed-size Serde tuples

Enable `serde` to serialize or deserialize all 22 public math structs, including
`WorldTransform2F64` and `WorldTransform3F64`. The implementation needs neither
the standard library nor a heap. A format may have its own requirements.

```toml
[dependencies]
verim = { version = "0.3", default-features = false, features = ["serde"] }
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

The measured digest was `0xca112fd6544cc6e8`. Parity compares the bits from verim
backends. Other libraries may round differently. The parity digest uses FNV-1a and
is separate from the physics world's BLAKE3 state digest.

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

The binary64 corpus digest is `0x462c30ad39435842`. It includes signed zeros,
subnormals, the flush threshold, coordinates near 10 million, and finite extremes.
`mul_add_separate` rounds twice. Only an explicit `flush_subnormal` maps magnitudes
below `1e-20` to positive zero. Both `min` and `max` choose the second operand on ties
and unordered comparisons.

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

Median **nanoseconds per item** on an Intel Core i7-11700 running Windows x86-64,
using Rust 1.100.0, release mode and thin LTO. Each round processes 32 batches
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
