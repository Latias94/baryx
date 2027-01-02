# Changelog

All notable user-facing changes to `verim` are documented in this file.

This project follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/) and [Semantic Versioning](https://semver.org/). Starting after `0.3.0`, `verim` uses an independent release cadence (`verim-vX.Y.Z` tags) decoupled from the Baryx physics workspace.

## [Unreleased]

## [0.4.4] - 2027-01-02

### Changed

- **Guaranteed AVX2 kernel inlining (`verim::simd`)**: Eliminated internal vector closures in the `transcendental` and `parity` SIMD kernels for guaranteed AVX2 inlining, with zero public API changes.

### Fixed

- **Non-`x86_64` test Clippy cleanliness (`verim`)**: Resolved test-target Clippy warnings on non-`x86_64` targets (such as `aarch64`).

## [0.4.3] - 2026-12-30

### Added

- **Quantized `u16x4` BVH SIMD primitives (`verim::simd`)**: Added `Simd4::aabb_overlap_u16x4` and `Simd4::load_u16x4_f32` across all 5 bit-exact backends (`Scalar4`, `Sse2`, `Avx2`, `Neon`, `Wasm128`) for quantized QBVH4 bounding-box overlap tests and zero-extended lane loads without unaligned UB.

## [0.4.2] - 2026-12-29

### Added

- **Width-specific SIMD dispatch (`verim::simd`)**: Added `dispatch_simd_w4` and `dispatch_simd_w8` so 4-lane callers avoid compiling AVX2 kernels and 8-lane x86-64 callers avoid compiling 4-lane backends while preserving bit-exact `W8 == W4 == Scalar4` parity.

### Changed

- **Hardware `f64` square root & `Mat4` NaN fast paths**: Unified `sqrt_f64` across `std`, `wasm32`, and exact portable integer rounding, and gated `Mat4` canonical NaN writes to NaN lanes only.

### Fixed

- **Small-vector `normalize_or_zero` consistency**: Flushed fast-path output components strictly below `SUBNORMAL_FLUSH_THRESHOLD` (`1e-20`) on `Vec2`, `Vec3`, and `Vec4` to match the rescaled path, and aligned zero-threshold comparisons with `length()` across axis permutations.
- **Canonical NaN bits in parity digests**: Cleared raw NaN sign and payload bits in `parity_digest` and `parity_digest_f64` so cross-ISA checks never diverge on hardware NaN payloads.

## [0.4.1] - 2026-12-27

### Added

- **2D/3D math parity helpers**: Added `DVec2::X`, `DVec2::Y`, and unified `DVec2` vector algebra; `Rot2::to_radians`, `dot`, `normalize_or_zero_eps`, `normalize_or_identity_eps`, `nlerp`, `slerp`, and `integrate_angular_velocity`; `Mat2::from_rot2`, `transpose`, and `solve_or_zero`; `SymMat2::ZERO`, `from_diagonal`, and `Add`; and overflow-safe `Aabb2::center`.

### Fixed

- **Large-coordinate `Aabb3::center` overflow**: Computed `Aabb3::center` as `self.min * 0.5 + self.max * 0.5` so large finite bounds cannot overflow to `±inf`.
- **Release SIMD NaN canonicalization**: Kept fallback quiet NaNs opaque in `canonical_sqrt`, `Simd64::canonical`, `Mat4`, and slice reducers so release optimizers cannot re-introduce non-canonical NaN payloads on AArch64 NEON or wide backends.

## [0.4.0] - 2026-12-26

### Added

- **Optional `#![no_std]` zero-allocation `serde`**: Added fixed-tuple `Serialize`/`Deserialize` behind the `serde` feature across all 22 public math structs with zero heap allocations.
- **5-backend zero-FMA `f64` SIMD**: Added `Simd64`, `Simd64Kernel`, `dispatch_simd64`, `dot3_f64`, and `parity_digest_f64` across `Scalar2`, `Sse2`, `Avx2` (4-wide), `Neon`, and `Wasm128`.
- **Virtual 8-lane slice reducers & safe-domain slice maps**: Added width-invariant `sum_f32`, `sum_sq_f32`, and `dot_f32` alongside `sin_cos_slice`, `atan2_slice`, `exp_slice`, `ln_slice`, `powf_slice`, `sqrt_slice`, `map_f32_slice`, `map_f32_in_place`, and `zip_map_f32_slice`.
- **Domain-agnostic `_eps` overloads**: Added `flush_subnormal_*_eps`, `normalize_or_zero_eps`, and `normalize_or_identity_eps` for non-MKS coordinate scales.

### Changed

- **Faster linear algebra, transcendentals & quaternion packing**: Switched `atan2` to a single-division polynomial (`<= 2 ULP`), accelerated `powf`, scalar `sin_cos`, `Mat4` multiply/inverse, and smallest-three quaternion packing, and decoupled `verim` onto its independent release track (`verim-vX.Y.Z`).

### Fixed

- **Overflow NaN & `±qNaN` sign-escape canonicalization**: Canonicalized `dot3_f64` overflow NaNs and guarded transcendental and quantization paths against negative-sign `qNaN` payloads escaping across ISAs.

## [0.3.0] - 2026-12-25

### Fixed

- **Small-inertia `SymMat3` precision**: Added pre-scaled `f64` SPD validation (`SymMat3::is_positive_definite_f64`) and `f64`-rescaled tensor rotation (`SymMat3::rotate_sym` / `rotate_diagonal`) preserving tiny inertia tensors down to `1e-20` without emitting subnormals.

## [0.2.0] - 2026-12-25

### Added

- **Deterministic `f64` linear algebra**: Added `#![no_std]`, zero-allocation `DVec4`, `DQuat`, `DMat3`, `DMat4`, `SymMat3F64`, and `Transform3F64` with optional `glam` and `bytemuck` interop.
- **Dyadic `i64` lattice quantization**: Added `quantize_dyadic_i64` and `dequantize_dyadic_i64` for half-open large-world coordinate grids with exact round-to-nearest-even ties.

## [0.1.0] - 2026-12-24

Initial standalone release of `verim` (`#![no_std]`, zero mandatory dependencies, zero heap allocations, MSRV 1.85, Edition 2024).

### Added

- **Deterministic scalar & vector math**: Added `Vec2`/`Vec3`/`Vec4`, `DVec2`/`DVec3`, `Rot2`, `Quat`, `Mat2`/`Mat3`/`Mat4`/`SymMat2`/`SymMat3`, `Transform2`/`Transform3`, `Aabb2`/`Aabb3`, overflow-safe normalization, single-`sin_cos` `Quat::slerp`, and 4-lane `Mat4` multiply/inverse with automatic `f64` ill-conditioned fallback.
- **5-backend bit-exact `Simd` abstraction**: Added `Scalar4`, `Sse2`, `Avx2` (8-wide), `Neon`, and `Wasm128` backends with zero FMA, exact IEEE `div`/`sqrt`, canonical `min`/`max`, software subnormal flush at `1e-20`, transcendental kernels, `DeterministicFpGuard`, and `parity_digest`.
- **Network quantization**: Added smallest-three quaternion packing (`pack_quat_smallest_three_u32` / `u64`), bounded uniform grids (`quantize_u16`, `quantize_u32`, `quantize_unit_i16`), and `pack_vec3_u16`.

[Unreleased]: https://github.com/Latias94/baryx/compare/verim-v0.4.4...HEAD
[0.4.4]: https://github.com/Latias94/baryx/compare/verim-v0.4.3...verim-v0.4.4
[0.4.3]: https://github.com/Latias94/baryx/compare/verim-v0.4.2...verim-v0.4.3
[0.4.2]: https://github.com/Latias94/baryx/compare/verim-v0.4.1...verim-v0.4.2
[0.4.1]: https://github.com/Latias94/baryx/compare/v0.4.0...verim-v0.4.1
[0.4.0]: https://github.com/Latias94/baryx/compare/v0.3.0...v0.4.0
[0.3.0]: https://github.com/Latias94/baryx/compare/v0.2.0...v0.3.0
[0.2.0]: https://github.com/Latias94/baryx/compare/v0.1.0...v0.2.0
[0.1.0]: https://github.com/Latias94/baryx/releases/tag/v0.1.0
