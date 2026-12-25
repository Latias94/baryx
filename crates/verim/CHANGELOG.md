# Changelog

All notable changes to `verim` will be documented in this file.

This project follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/) and [Semantic Versioning](https://semver.org/). Starting after `0.3.0`, `verim` uses an independent release cadence (`verim-vX.Y.Z` tags) decoupled from the Baryx physics workspace lockstep.

## [Unreleased]

### Changed

- **Linear algebra & quantization hot paths**: Added internal non-negative `sqrt` fast paths (`sqrt_f32_nonneg`) with cold fallback paths for `Vec2`/`Vec3`/`Vec4::normalize_or_zero` and `Quat::normalized_blend`, rewrote `Mat4::mul_mat4` and `Mat4::inverse_or_zero` around in-register 4-lane swizzles (`Simd4Ext`) with deferred NaN canonicalization and zero intermediate scalar spills, replaced scalar `sin_cos` and `Quat::slerp` interior trig with single-lane paths, and replaced dynamic component indexing in `pack_quat_smallest_three_u32`/`u64` and `unpack_quat_smallest_three_u32`/`u64` with explicit registerized 4-arm matches.
- **Single-division `atan2` & Estrin `powf`**: Replaced the 3-division `atan2_simd` / `atan2` path with a single-division first-octant fold (`min(|y|, |x|) / max(|y|, |x|)` + balanced degree-17 Estrin Remez polynomial, `<= 2 ULP` across all octants, bit-exact across `Scalar4`, `Sse2`, `Avx2`, `Neon`, and `Wasm128`); fixed `powf_simd` to evaluate only `S::LANES` lanes on 4-lane backends, added a positive-normal fast branch to scalar `powf`, and switched `powf` binary64 polynomials to Estrin evaluation.
- **Independent release metadata**: Decoupled `crates/verim/Cargo.toml` from `version.workspace = true` and added standalone `verim-vX.Y.Z` release support.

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
