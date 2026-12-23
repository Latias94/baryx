# ADR-0014: 3D Solver Numerics, Split Ground-Last Overflow, and Zero-Alloc CoW Rollback

- **Status**: Accepted
- **Date**: 2026-12-23
- **Refines**: ADR-0001, ADR-0002, ADR-0007, ADR-0008

## Context & Decision Drivers
- Four-way pre-Wave-3B audits uncovered concrete numerical, scheduling, and rollback failure modes
  that would corrupt 3D stability or break 60 Hz GGPO budgets if left unaddressed:
  - Unscaled `abs(det) <= 1e-20` in `SymMat3::inverse_or_zero` silently zeroes valid inertia inverses
    on 1 cm cubes ($\det \approx 4.6 \times 10^{-24}$) and heavy ships ($\det \approx 8 \times 10^{-21}$).
  - Four coplanar 3D contact points have $\operatorname{rank}(K) \le 3$ (singular 4×4 inverse), and
    per-point Poisson allowances can still inject +0.72% kinetic energy on $e=1$ flat drops.
  - Unsplit overflow color 31 executes dynamic overflow constraints after static colors `24..30`,
    violating ground-last stability.
  - `PagedCowVec<T: Copy>` + `Arc::make_mut` + `Vec<Arc<Page>>` fails O(1) Tier-0 capture, blocks
    `Arc` 3D assets, and allocates during sleep transitions; `RollbackRing::truncate_after` fails to
    rewind its write cursor; `ExactInternal` omits fields affecting future steps; `no_std` scalar
    `sqrt_f32` runs 4×26 software loop iterations; and `glam::Quat` (16 B SSE2 align) cannot be
    blindly slice-cast from `baryx::Quat` (4 B align).

## Decision Outcome
1. **Scale-invariant 3D math, canonical basis, and solver-lab numerical gates**:
   - Pre-scale `SymMat2/3::inverse_or_zero` and `Mat3::solve_or_zero` by `max_abs` before checking
     relative determinant tolerance (`> 1e-12`); flush `< 1e-20` subnormals inside `rotate_sym` and
     `Quat::normalize`; canonicalize quaternion hemisphere on world ingress and `finalize_step`, and
     enforce explicit shortest-arc sign alignment in every 3D joint.
   - Implement canonical branchless, `sqrt`-free Duff (2017) `build_orthonormal_basis(n)` using
     `select(cmp_ge(nz, 0.0), 1.0, -1.0)` (never `f32::copysign`); persist 3D friction and rolling
     impulses in world space, clamp friction cones via `sqrt(fx^2 + fy^2) > max_f` (avoiding `max_f^2`
     underflow), and restrict default rolling resistance to the tangent plane so normal twist does not
     double-damp.
   - Replace `no_std` 4-lane scalar `sqrt_f32` with single-lane portable or IEEE-754 hardware scalar
     intrinsics (`_mm_sqrt_ss` / `vsqrtq_f32` / `f32x4_sqrt`); extend `clippy.toml` to ban
     non-deterministic `f64::*` and remaining `f32::*` std methods.
   - Validate in `tools/solver-lab` before 3D SIMD porting: (a) rank-aware / energy-bounded
     ($\Delta E(\alpha) = \alpha p^T v_n + \frac{1}{2}\alpha^2 p^T K p \le 0$) 4-point restitution,
     (b) trace-normalized ($\hat{I} = I / \operatorname{tr}(I)$) gyroscopic torque compared against
     conservation/midpoint oracles on axisymmetric precession and Dzhanibekov flips, (c) connected-
     component max extra substeps/iterations for 100:1–1000:1 mass ratios and `Joint Grid`.
2. **Split ground-last overflow, pair-grouped multi-manifold slabs, and per-kernel W4/W8**:
   - Execute color stages in strict ground-last order: `Dynamic(0..23) -> DynamicOverflow ->
     Static(24..30) -> StaticOverflow`, preserving one logical overflow bucket internally split by
     class.
   - Color 3D mesh contacts by **contact pair** (one pair's up to 8 manifolds stay in one lane),
     store manifolds in `Inline1 | Slab2 | Slab4 | Slab8` POD pools, and counting-sort by
     `manifold_count` inside each color to avoid W8 padding collapse.
   - Benchmark W4 vs W8 independently per 3D kernel (normal, friction/twist/rolling, joints) under
     16-YMM register pressure while preserving bit-exact `W8 == W4 == Scalar4` across all backends.
3. **O(1) zero-alloc Tier-0 CoW, fixed `RollbackRing`, complete `ExactInternal`, and safe `glam` API**:
   - Relax `PagedCowVec` to `T: Clone + Default` with an `Arc`-shared versioned page-directory root
     (true O(1) Tier-0 capture), a pre-allocated bounded CoW page pool (zero steady-state allocs on
     sleep migration), `IdPool` epoch gating, and static version identity (not bare numeric epoch)
     so cross-branch restores never alias.
   - Rewind `RollbackRing`'s write cursor on `truncate_after` so nested rollbacks never evict live
     history; encode every future-affecting field in `ExactInternal` (config, `gravity_scale`, full
     shape/joint descriptors, `IdPool`, extensions) while gating 6-stage `DeterminismLog` behind
     `config.enable_determinism_log` (default `false`; simulation determinism remains always-on).
   - Keep `From`/`Into` value conversions universal for `glam` (forward `glam`/`bytemuck`/`detlog`
     and weak `glam?/bytemuck` on `baryx-2d`/`baryx-3d`), expose `try_cast_slice` only for verified
     size+alignment POD types (never assuming `baryx::Quat` matches 16 B `glam::Quat`), hide internal
     `*Record`/`*Data` structs behind read-only views, seal `DimSpec`, and remove unvalidated
     `config_mut()`.

## Consequences & Trade-offs
- **Gains**: Eliminates small/heavy inertia collapse, 4-point energy injection, ground-last inversion,
  rollback history eviction, and steady-state CoW allocation spikes; secures 60 Hz GGPO (`<= 750 KB`
  at 4,900 boxes / 90% sleep).
- **Costs**: Requires pre-allocated CoW page pool capacity sizing and per-kernel W4/W8 profiling.

## Considered Options
- **Scale-invariant math + solver-lab proof + O(1) pooled CoW + split overflow**: Selected to solve
  every verified numerical and memory cliff before freezing `baryx-3d`.
- **Direct 4×4 Block LCP & unpooled `Arc::make_mut`**: Rejected because coplanar 4-point $K$ is
  rank-deficient ($\operatorname{rank} \le 3$) and `Arc::make_mut` violates zero-alloc steady state.
