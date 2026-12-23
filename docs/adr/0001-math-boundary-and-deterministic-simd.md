# ADR-0001: Route-A Public Math Boundary and Deterministic W4/W8 SIMD

- **Status**: Accepted
- **Date**: 2026-12-23

## Context & Decision Drivers
- Physics simulation math requires cross-platform IEEE-754 bit-exactness across `x86_64`,
  `aarch64`, and `wasm32`, wide AoSoA vector types (`W4` and `W8`), and strict control over FMA,
  `-0.0`, and transcendental approximations.
- Exposing a fast-moving third-party math crate directly in public signatures creates semver lock-in
  and diamond dependencies (as observed when `glam` bumps versions independently across engines),
  and Cargo feature unification (e.g. `glam/fast-math` or `glam/scalar-math`) can silently alter
  external math alignment or contraction semantics.
- Relying on `nalgebra`/`simba` inflates build times and splits scalar vs SIMD math stacks, while
  `wide` lacks portable runtime AVX2 dispatch and `pulp` couples AVX2 with FMA.

## Decision Outcome
1. **Zero-dependency internal math & `#[repr(C)]` Route-A public POD types (`baryx-foundation`)**:
   - Define compact `#[repr(C)]` deterministic value types (`Vec2`, `Vec3`, `DVec2`, `DVec3`,
     `Rot2`, `Quat`, `Mat2`, `Mat3`, `SymMat2`, `SymMat3`, `Transform2`, `Transform3`, `Aabb2`,
     `Aabb3`) with zero external math dependencies and guaranteed layout compatibility with `glam`.
   - Provide additive `glam` (and `bytemuck`) features implementing zero-cost `From`/`Into` and
     zero-copy slice casting at the public boundary; keep all internal simulation code exclusively
     on `baryx-foundation` math.
2. **Custom thin `SimdBackend` (`W4` native + `W8` runtime AVX2, zero FMA)**:
   - Implement five sealed backends in `baryx-foundation::simd`: `Scalar4`, `Sse2` (`W4`),
     `Avx2` (`W8`, strictly `#[cfg(target_arch = "x86_64")]` and `#[target_feature(enable = "avx2")]`
     with no `+fma`), `Neon` (`W4`), and `Wasm128` (`W4`).
   - Dispatch AVX2 once per stage via a zero-sized `Avx2Token` witness into top-level
     `#[target_feature(enable = "avx2")]` entry points so LLVM flattens inner solver loops into pure
     VEX code without cross-feature call boundaries.
   - Enforce bit-exact semantics across all five backends: separate `(a * b) + c` (no FMA), exact
     `div`/`sqrt` (no `rsqrt`/`rcp`), sign-bit-clear `abs`, sign-bit-flip `neg`, canonical
     `simd_min`/`simd_max` (`f32x4_pmin(b, a)` on WASM128; `vcltq`+`vbslq` on NEON general min/max,
     1-instruction `vmaxq`/`vminq` for `max_zero` and distinct SAT), and canonical dot
     parenthesization `((a.x * b.x) + (a.y * b.y)) + (a.z * b.z)`.
3. **Cache-line AoS `BodyState` + register transposes**:
   - Store awake solver `BodyState` as 32 B (2D) / 64 B (3D) cache-line-aligned AoS structs and
     transpose in registers (4×4 / 8×8) during gather/scatter, reserving pure SoA layout for
     sequentially streamed `WideContactConstraint` blocks.
   - Stream 3D `W8` contact points in compact sub-blocks (normal, then tangent/twist) to stay within
     x86's 16 YMM registers; benchmark `W8` vs `W4` per 3D kernel so `Auto` picks the empirically
     fastest bit-exact width.

## Consequences & Trade-offs
- **Gains**: Zero `nalgebra`/`simba`/`glamx` weight; immunity to downstream `glam` version skew or
  `fast-math` unification; single generic SIMD kernel codebase yielding bit-exact `W8 == W4 == Scalar`;
  1 cache-line fetch per body during random contact gather/scatter.
- **Costs**: Maintaining ~1,500–2,000 LOC of internal math and SIMD intrinsics; standalone callers
  using `glam` apply `.into()` at API edges (zero runtime cost).

## Considered Options
- **Route-A POD + custom `SimdBackend`**: Selected for zero dependency lock-in, guaranteed
  determinism, portable runtime AVX2 dispatch, and optimal register/cache behavior.
- **Direct `glam` public API + `wide`/`pulp`**: Rejected due to `glam` semver lockstep, Cargo
  feature-unification hazards, missing runtime AVX2 dispatch (`wide`), and FMA coupling (`pulp`).
- **Logical 8-wide (`2×f32x4`) on 128-bit ISAs & column-SoA `BodyMotionSoA`**: Rejected because
  doubling `f32x4` spills registers in 3D contact solvers and column-SoA incurs 12–16 cache misses
  per random-indexed body gather.
