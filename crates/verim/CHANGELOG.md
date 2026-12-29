# Changelog

All notable changes to `verim` will be documented in this file.

This project follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/) and [Semantic Versioning](https://semver.org/). Starting after `0.3.0`, `verim` uses an independent release cadence (`verim-vX.Y.Z` tags) decoupled from the Baryx physics workspace lockstep.

## [Unreleased]

## [0.4.2]

### Added

- **Width-specific SIMD dispatch (`verim::simd`)**: Added `dispatch_simd_w4` and `dispatch_simd_w8` so 4-lane callers never monomorphize AVX2 and 8-lane x86-64 kernels never monomorphize 4-lane backends or non-`x86_64` codegen while preserving bit-exact `W8 == W4 == Scalar4` parity.

### Changed

- **Unified hardware `f64` square root, gated `Mat4` NaN canonicalization & math cleanup**: Unified `sqrt_f64` and `sqrt_f64_nonneg` across `std`, `wasm32`, and exact portable integer rounding (bit-exact across all binary64 exponent boundaries and 65,536 pseudo-random samples); gated `Mat4` column and vector-product canonical NaN writes to NaN lanes only; unified `SymMat3::inverse_or_zero` and `SymMat3::is_positive_definite_f64` around a shared scaled adjugate; routed `DVec*::normalize_or_zero` through `normalize_or_zero_eps(0.0)`; and simplified scalar trig helpers.

### Fixed

- **Small-vector `normalize_or_zero` threshold & subnormal flush consistency**: Flushed fast-path output components strictly below `SUBNORMAL_FLUSH_THRESHOLD` (`1e-20`) on `Vec2`, `Vec3`, and `Vec4` to match the rescaled path, and aligned zero-threshold comparisons with `length()` across all axis permutations.
- **Canonical NaN bits in parity digests**: Cleared raw NaN sign and payload bits in `parity_digest` and `parity_digest_f64` so cross-ISA checks never diverge on hardware NaN payload conventions.

## [0.4.1]

### Added

- **2D/3D math parity helpers**: Added `DVec2::X`, `DVec2::Y`, and unified `DVec2` vector algebra via the shared vector macro; added `Rot2::to_radians`, `dot`, `normalize_or_zero_eps`, `normalize_or_identity_eps`, `nlerp`, `slerp`, and `integrate_angular_velocity`; added `Mat2::from_rot2`, `transpose`, and `solve_or_zero` (with `f64` determinant scaling); added `SymMat2::ZERO`, `from_diagonal`, and `Add`; and added overflow-safe `Aabb2::center`.

### Fixed

- **Large-coordinate `Aabb3::center` overflow**: Computed `Aabb3::center` as `self.min * 0.5 + self.max * 0.5` so finite large-coordinate bounds cannot overflow to `±inf` during midpoint evaluation.
- **Release SIMD NaN canonicalization across AArch64 NEON & wide backends**: Kept fallback quiet NaNs opaque in `canonical_sqrt`, `Simd64::canonical`, `Mat4` column canonicalization, and slice reducers so LLVM release optimizers cannot fold `select` guards back into raw hardware instructions that leak `-qNaN` or non-canonical NaN payloads.

## [0.4.0]

### Changed

- **Linear algebra & quantization hot paths**: Added internal non-negative `sqrt` fast paths (`sqrt_f32_nonneg`) with cold fallback paths for `Vec2`/`Vec3`/`Vec4::normalize_or_zero` and `Quat::normalized_blend`, rewrote `Mat4::mul_mat4` and `Mat4::inverse_or_zero` around in-register 4-lane swizzles (`Simd4Ext`) with deferred NaN canonicalization and zero intermediate scalar spills, replaced scalar `sin_cos` and `Quat::slerp` interior trig with single-lane paths, and replaced dynamic component indexing in `pack_quat_smallest_three_u32`/`u64` and `unpack_quat_smallest_three_u32`/`u64` with explicit registerized 4-arm matches.
- **Single-division `atan2` & Estrin `powf`**: Replaced the 3-division `atan2_simd` / `atan2` path with a single-division first-octant fold (`min(|y|, |x|) / max(|y|, |x|)` + balanced degree-17 Estrin Remez polynomial, `<= 2 ULP` across 4.26B inputs, bit-exact across `Scalar4`, `Sse2`, `Avx2`, `Neon`, and `Wasm128`); fixed `powf_simd` to evaluate only `S::LANES` lanes on 4-lane backends, added a positive-normal fast branch to scalar `powf`, and switched `powf` binary64 polynomials to Estrin evaluation.
- **Independent release metadata**: Decoupled `crates/verim/Cargo.toml` from `version.workspace = true` and added standalone `verim-vX.Y.Z` release support.

### Added

- **Optional `#![no_std]` zero-allocation `serde`**: Added fixed-size tuple `Serialize`/`Deserialize` support behind the `serde` feature across all 22 public math structs (including `WorldTransform2F64` and `WorldTransform3F64`) with zero heap allocations.
- **5-backend zero-FMA `f64` SIMD**: Added `Simd64`, `Simd64Kernel`, `dispatch_simd64`, `dot3_f64`, and `parity_digest_f64` across `Scalar2`, `Sse2`, `Avx2` (4-wide), `Neon`, and `Wasm128`.
- **Virtual 8-lane slice reducers & safe-domain slice maps**: Added width-invariant `sum_f32`, `sum_sq_f32`, and `dot_f32` (matching `W8 == W4 == Scalar4` for every length `0..=N`) alongside `sin_cos_slice`, `atan2_slice`, `exp_slice`, `ln_slice`, `powf_slice`, `sqrt_slice`, `map_f32_slice`, `map_f32_in_place`, and `zip_map_f32_slice`.
- **Domain-agnostic `_eps` overloads, `DVec2` helpers & 3-platform real hardware parity**: Added explicit-threshold `flush_subnormal_*_eps` and `normalize_or_zero_eps` / `normalize_or_identity_eps` entry points, `DVec2` algebraic helpers, dual-sign `±qNaN` sign-escape guards, and verified bit-exact parity across Windows x86-64 (`Scalar4`/`Sse2`/`Avx2`), Apple Silicon `aarch64` (`Neon`), and `wasm32-wasip1 +simd128` (`Wasm128` on `wasmtime` ARM64 JIT: `parity_f32 = 0x3c70ddd09aecfda7`, `parity_f64 = 0xaa2e6373e1605cbe`).

### Fixed

- **Double-precision overflow NaN & `±qNaN` sign-escape canonicalization**: Canonicalized `dot3_f64` overflow NaNs and guarded transcendental/quantization paths so negative-sign `qNaN` payloads cannot escape into diverging finite values across ISAs.

## [0.3.0]

### Fixed

- **Small-inertia `SymMat3` precision**: Added pre-scaled `f64` Sylvester SPD validation (`SymMat3::is_positive_definite_f64`) and `f64`-rescaled tensor rotation (`SymMat3::rotate_sym` / `SymMat3::rotate_diagonal`) preserving valid tiny inertia tensors down to `1e-20` without emitting IEEE `f32` subnormals.

### Verification

- Verified `Scalar4 == Sse2 == Avx2 == Neon` bit-exact parity (`parity_digest`), zero heap allocations under all features (`std`, `glam`, `bytemuck`), MSRV 1.85, Miri UB-cleanliness, and `wasm32-unknown-unknown --no-default-features` compilation.

## [0.2.0]

### Added

- **Deterministic `f64` linear algebra**: Added `#![no_std]`, zero-allocation `DVec4`, `DQuat`, `DMat3`, `DMat4`, `SymMat3F64`, and `Transform3F64` with optional `glam` and `bytemuck` interop.
- **Dyadic `i64` lattice quantization**: Added `quantize_dyadic_i64` and `dequantize_dyadic_i64` for half-open large-world coordinate grids with exact round-to-nearest-even ties and saturation bounds.

## [0.1.0]

Initial standalone release of `verim` (`#![no_std]`, zero mandatory dependencies, zero heap allocations, MSRV 1.85, Edition 2024).

### Added

- **Deterministic scalar & vector math**: Added `Vec2`/`Vec3`/`Vec4`, `DVec2`/`DVec3`, `Rot2`, `Quat`, `Mat2`/`Mat3`/`Mat4`/`SymMat2`/`SymMat3`, `Transform2`/`Transform3`, `Aabb2`/`Aabb3`, overflow-safe normalization, single-`sin_cos` `Quat::slerp`, and 4-lane `Mat4` multiply/inverse with automatic `f64` ill-conditioned fallback.
- **5-backend bit-exact `Simd` abstraction**: Added `Scalar4`, `Sse2`, `Avx2` (8-wide), `Neon`, and `Wasm128` backends with zero FMA, exact IEEE `div`/`sqrt`, canonical `min`/`max`, software subnormal flush at `1e-20`, transcendental kernels (`sin_cos`, `tan`, `asin`, `acos`, `atan`, `atan2`, `exp`, `exp2`, `ln`, `log2`, `powf`), `DeterministicFpGuard`, and `parity_digest`.
- **Network quantization**: Added smallest-three quaternion packing (`pack_quat_smallest_three_u32` / `u64`), bounded uniform grids (`quantize_u16`, `quantize_u32`, `quantize_unit_i16`), and `pack_vec3_u16`.

[Unreleased]: https://github.com/Latias94/baryx/compare/verim-v0.4.2...HEAD
[0.4.2]: https://github.com/Latias94/baryx/compare/verim-v0.4.1...verim-v0.4.2
[0.4.1]: https://github.com/Latias94/baryx/compare/v0.4.0...verim-v0.4.1
[0.4.0]: https://github.com/Latias94/baryx/compare/v0.3.0...v0.4.0
[0.3.0]: https://github.com/Latias94/baryx/compare/v0.2.0...v0.3.0
[0.2.0]: https://github.com/Latias94/baryx/compare/v0.1.0...v0.2.0
[0.1.0]: https://github.com/Latias94/baryx/releases/tag/v0.1.0
