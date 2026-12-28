//! Deterministic math for simulations that must replay the same inputs on different CPUs.
//!
//! Use [math] for individual vectors, rotations and transforms (including domain-agnostic
//! `_eps` threshold overloads), [simd] for generic batches, Virtual 8-Lane slice reducers
//! ([sum_f32], [sum_sq_f32], [dot_f32]), and safe-domain transcendental slice maps
//! ([sin_cos_slice], [atan2_slice], [exp_slice], [ln_slice], [powf_slice], [sqrt_slice]), and
//! [quant] for optional wire quantization. You can use `verim` independently of the Baryx
//! physics engine.
//!
//! For double-precision transforms, use [DVec3], [DVec4], [DQuat], [DMat3] and [DMat4].
//! These types keep intermediate calculations in binary64 until an explicit conversion.
//!
//! [Determinism guide](https://frankorz.com/baryx/determinism/cross-isa-determinism/)
//! | [README and benchmarks](https://github.com/Latias94/baryx/blob/main/crates/verim/README.md)
//!
//! # Quickstart
//!
//! `verim` requires **Rust 1.85** or later (edition 2024). It is `no_std`, has zero
//! mandatory dependencies and never allocates, even with the default `std` feature.
//! For a target without a standard library, disable the defaults.
//!
//! ```toml
//! [dependencies]
//! verim = { version = "0.4", default-features = false }
//! ```
//!
//! A point at the local origin follows the translation of its model matrix.
//! [Mat4] multiplies column vectors, so the rotation acts before the translation.
//!
//! ```rust
//! use verim::{Mat4, Quat, Vec3, fp_guard::DeterministicFpGuard};
//!
//! let _guard = DeterministicFpGuard::enter();
//! let position = Vec3::new(2.0, 0.0, -4.0);
//! let heading = Quat::from_axis_angle(Vec3::Y, 0.5);
//! let model = Mat4::from_rotation_translation(heading, position);
//! assert_eq!(model.transform_point3(Vec3::ZERO), position);
//! ```
//!
//! # Choose a backend
//!
//! [simd::SimdMode::Auto] selects the fastest supported backend. Write one kernel
//! over [simd::Simd] and dispatch once per batch with [simd::dispatch_simd].
//!
//! | Backend | f32 lanes | Availability |
//! | --- | ---: | --- |
//! | `Scalar4` | 4 | Portable reference and fallback on every target |
//! | `Sse2` | 4 | x86-64 with baseline SSE2 |
//! | `Avx2` | 8 | x86-64 with SSE2 and runtime or compile-time AVX2 detection |
//! | `Neon` | 4 | AArch64 with NEON |
//! | `Wasm128` | 4 | wasm32 built with `-C target-feature=+simd128` |
//!
//! ## Check replay parity
//!
//! On each operation's valid finite domain, corresponding lanes produce identical
//! bits across backends. Multiply and add round separately. Scope a
//! [fp_guard::DeterministicFpGuard] on each native worker for round-to-nearest-even
//! and gradual underflow. Compare [parity_digest] across builds of the same version
//! to check the fixed math corpus. Use a world state digest to check a game replay.
//!
//! ```rust
//! use verim::{parity_digest, simd::SimdMode};
//!
//! let reference = parity_digest(SimdMode::Scalar4);
//! assert_eq!(parity_digest(SimdMode::Wide4), reference);
//! assert_eq!(parity_digest(SimdMode::Auto), reference);
//! ```
//!
//! # Send an orientation in four bytes
//!
//! [quant::pack_quat_smallest_three_u32] omits the largest component of a unit
//! quaternion and stores its index with the other three components. Quantization
//! loses precision, and either sign represents the same rotation. Compare the
//! absolute dot product to one to measure agreement after decoding.
//!
//! ```rust
//! use verim::{Quat, Vec3, quant};
//!
//! let pose = Quat::from_axis_angle(Vec3::Y, 0.625);
//! let bytes = quant::pack_quat_smallest_three_u32(pose).to_le_bytes();
//! let decoded = quant::unpack_quat_smallest_three_u32(u32::from_le_bytes(bytes));
//! assert!(pose.dot(decoded).abs() > 0.99999);
//! ```
//!
//! # Safety & Unsafe Confinement
//!
//! `verim` is one of only two workspace library crates permitted to contain `unsafe` code
//! (11 of 13 Baryx workspace libraries enforce `#![forbid(unsafe_code)]`). All `unsafe`
//! blocks in `verim` are mechanically restricted by `ci/check_boundaries.py` to two
//! low-level modules:
//!
//! - [simd]: `core::arch` hardware SIMD intrinsics (`Sse2`, `Avx2`, `Neon`, and `Wasm128`)
//!   backing the safe [simd::Simd] abstraction, alongside the 100% safe portable `Scalar4`
//!   reference backend.
//! - [fp_guard]: platform-specific CPU floating-point control register reads/writes
//!   (x86 MXCSR / AArch64 FPCR) encapsulated behind the RAII [fp_guard::DeterministicFpGuard].
//!
//! Every `unsafe` block carries an explicit `// SAFETY:` proof (`undocumented_unsafe_blocks`
//! and `unsafe_op_in_unsafe_fn` are denied), and the crate is continuously verified under
//! `cargo +nightly miri test --locked --lib -p verim -p baryx-core`.
//!
//! # Cargo features
//!
//! | Feature | Effect |
//! | --- | --- |
//! | `std` (default) | Detect AVX2 at runtime on x86-64 and use standard binary32 and binary64 square roots. Without it, AVX2 requires a compile-time target feature. |
//! | `serde` | Fixed tuples of public fields in declaration order, including nested column vectors. |
//! | `glam` | Convert supported math types with `From` at application boundaries. |
//! | `bytemuck` | Enable `Pod` and `Zeroable` for supported plain data types. |

#![no_std]
#![cfg_attr(docsrs, feature(doc_cfg))]
#![doc(html_logo_url = "https://frankorz.com/baryx/mark.svg")]
#![doc(html_favicon_url = "https://frankorz.com/baryx/mark.svg")]
#![warn(missing_docs)]

#[cfg(feature = "std")]
extern crate std;

pub mod fp_guard;
pub mod math;
mod parity;
pub mod quant;
pub mod simd;

pub use math::*;
pub use parity::{parity_digest, parity_digest_f64};
pub use simd::{
    SimdBinaryOp, SimdUnaryOp, SliceLengthMismatch, atan2_slice, dot_f32, dot_f32_simd, exp_slice,
    ln_slice, map_f32_in_place, map_f32_in_place_simd, map_f32_slice, map_f32_slice_simd,
    powf_slice, sin_cos_slice, sqrt_slice, sum_f32, sum_f32_simd, sum_sq_f32, sum_sq_f32_simd,
    zip_map_f32_slice, zip_map_f32_slice_simd,
};
