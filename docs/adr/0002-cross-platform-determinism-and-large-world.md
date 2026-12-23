# ADR-0002: Always-On Cross-Platform Determinism and Large-World Precision

- **Status**: Accepted
- **Date**: 2026-12-23

## Context & Decision Drivers
- Competitive rollback multiplayer (GGPO), deterministic replays, and automated regression tests
  require bit-identical simulation results across `Windows x86_64`, `Linux x86_64`, `macOS aarch64`,
  and `wasm32-unknown-unknown`, independent of SIMD width (`W4` vs `W8` vs `Scalar`) and worker
  thread count (`1..=16`).
- Making determinism an opt-in Cargo feature fragments builds and invites silent regressions in
  plugins and downstream integrations.
- Forcing `FTZ=0, DAZ=0` to match WebAssembly IEEE subnormals exposes native x86/ARM to severe
  subnormal microcode stalls unless subnormals are flushed deterministically in software.
- Large open worlds (>10 km) suffer `f32` position jitter and raycast cancellation unless supported
  without cutting SIMD solver throughput in half.

## Decision Outcome
1. **Uncompromising, always-on cross-platform determinism**:
   - Ship cross-platform bit-exact determinism as the single default behavior (no `fast-math` mode).
   - Replace all OS `libm` transcendentals in simulation paths with branchless Jolt-derived Cephes
     SIMD polynomials (~1–2 ULP, ~1 KB WASM) hardened with `(ax + ay) == 0 -> 0` in `atan2`, input
     clamping on `asin`/`acos`, and IEEE-754 magic-constant RNE rounding (`x + 12582912.0`) for
     quadrant reduction (2 single-cycle instructions across all backends, avoiding WASM's 8-inst
     `i32x4_trunc_sat_f32x4`).
   - Guard every `step()` and worker thread entry with an RAII `DeterministicFpGuard` setting
     `FTZ=0, DAZ=0, RNE` on x86 `MXCSR` / aarch64 `FPCR` (restored on exit) paired with a
     deterministic branchless software subnormal flush (`select(abs(v) < 1e-20, +0.0, v)`) at
     velocity, damping, and impulse writeback — eliminating subnormal CPU stalls and washing `-0.0`.
   - Enforce `clippy.toml` bans on `f32::min/max/clamp/mul_add`, `f64::mul_add`, `f32` std trig, and
     `std::collections::{HashMap, HashSet}`; use fixed-width `u32`/`u64` IDs and sentinels so 32-bit
     WASM matches 64-bit native; check at compile time / CI that zero hardware FMA (`vfmadd*`) leaks
     into deterministic kernels.
   - Provide `CanonicalHasher` (BLAKE3 over finite, `+0.0`-canonicalized, canonical-hemisphere
     quaternions) and an opt-in 6-stage `DeterminismLog` for cross-architecture bit bisection.
2. **Additive `f64-world` hybrid precision + native `shift_origin`**:
   - Keep `World2d`/`World3d` permanently `f32`; enabling the additive `f64-world` feature adds
     `World2dF64`/`World3dF64` without changing existing signatures.
   - In `f64-world`, only world positions (`Pos`) use `f64`; velocities, rotations, shapes,
     manifolds, and wide-SIMD solvers remain `f32`. Conservative `f32` AABBs use `f32::next_down()`
     / `f32::next_up()`.
   - Anchor `f64 -> f32` narrowphase and query demotion to a **global deterministic discrete chunk
     grid** (e.g. 256 m integer grid, choosing `min(chunk_a, chunk_b)` for cross-chunk pairs) rather
     than per-client camera positions, guaranteeing multiplayer parity.
   - Provide native in-place `shift_origin(delta)` and `shift_origin_filtered(...)` for `f32` worlds
     (preserving sleep states, warm-start impulses, and joint filters without waking sleepers).
3. **WASM speed & size discipline**:
   - Configure `[profile.wasm-release]` with per-package `opt-level = 3` on physics crates (avoiding
     global `-Oz` ~31% loop slowdowns) and finish browser builds with `wasm-opt -Os`.

## Consequences & Trade-offs
- **Gains**: Single deterministic contract across every platform and thread count; zero subnormal
  stalls on native; sub-millimeter precision at >100 km with full `f32` SIMD throughput; Cargo
  additive feature hygiene.
- **Costs**: Disabling FMA costs ~5–8% theoretical peak FLOPS on FMA-capable CPUs; ARMv7 32-bit NEON
  (hardware `FZ=1`) falls back to `Scalar4`.

## Considered Options
- **Always-on determinism + software subnormal flush + additive `World3dF64`**: Selected to prevent
  determinism rot, eliminate `Proton#10395`-class stalls, and keep Cargo features strictly additive.
- **Opt-in `enhanced-determinism` / mutating `double-precision` feature**: Rejected because opt-in
  determinism breaks downstream ecosystem parity and mutating features break Cargo unification.
- **Full `f64` solver**: Rejected because it halves SIMD throughput and doubles cache footprint.
