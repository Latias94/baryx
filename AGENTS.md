# AGENTS.md

## Verified Commands

Run from the repository root with Rust `1.100.0` (pinned in `rust-toolchain.toml`). Keep one active
Cargo invocation per target directory and leave Cargo's default multi-core build parallelism intact.

```powershell
python ci/check_boundaries.py
cargo fmt --all -- --check
cargo clippy --locked --workspace --all-targets --all-features -- -D warnings
cargo nextest run --locked --workspace --all-features
cargo test --locked --workspace --doc --all-features
cargo doc --locked --workspace --no-deps --all-features
cargo check --locked --target wasm32-unknown-unknown -p verim --no-default-features
cargo check --locked --target wasm32-unknown-unknown -p baryx-2d --no-default-features
cargo check --locked --target wasm32-unknown-unknown -p baryx-3d --no-default-features
cargo check --locked --target wasm32-unknown-unknown -p baryx-geom2d --no-default-features
cargo check --locked --target wasm32-unknown-unknown -p baryx-geom3d --no-default-features
cargo check --locked --target wasm32-unknown-unknown -p baryx-vhacd --no-default-features
cargo check --locked --target wasm32-unknown-unknown -p baryx-softbody --no-default-features
cargo nextest run --locked --manifest-path tools/solver-lab/Cargo.toml --config-file .config/nextest.toml
cargo nextest run --locked --manifest-path bench/Cargo.toml --config-file .config/nextest.toml
```

For fast inner-loop test feedback, run `cargo nextest run --locked --workspace --profile fast`.
When verifying unsafe SIMD or parallel primitives, run
`cargo +nightly miri test --locked --lib -p verim -p baryx-core`.

## Hard Repository Invariants

- **Crate isolation & dependency purity.** Keep `baryx-2d` free of 3D crates and `baryx-3d` free of
  2D crates. All 13 workspace libraries declare `#![no_std]`, including `verim`, both engines,
  `baryx-vhacd`, and the `baryx-character`, `baryx-vehicle`, `baryx-ragdoll`, and `baryx-softbody`
  extensions. Physics crates may use `alloc`. Keep `verim` allocation-free even with `std` and keep
  its mandatory dependency count at zero. Keep `nalgebra`, `simba`, `glamx`, and `bevy_ecs` out per
  `ci/check_boundaries.py` and `deny.toml`.
- **Always-on determinism.** Use `verim::math` and `verim::simd::Simd` for simulation math. Avoid
  FMA, `libm` transcendentals, and `HashMap`/`HashSet`. Apply software subnormal flush at `1e-20`
  and canonicalize `-0.0` to `+0.0` where the math contract requires it. Keep `glam` at public
  conversion boundaries via `From`/`Into` and `bytemuck`. See `clippy.toml` and `ci/check_boundaries.py`.
- **Bit-exact `W8 == W4 == Scalar` & thread-count invariance.** Every solver/narrowphase change
  preserves bit-identical BLAKE3 state digests across `Scalar4`, `Sse2`, `Avx2 (W8)`, `Neon`, and
  `Wasm128`, and across `1..=16` workers. Keep graph coloring, serial cutoffs, and SAT heuristics
  independent of SIMD width and worker count. Compile `Avx2` only on `x86_64` with baseline SSE2.
- **Confined, Miri-clean `unsafe`.** Enforce `#![forbid(unsafe_code)]` on `baryx-foundation`, both
  geometry crates, both engines, `baryx-vhacd`, all four extensions, and the root facade. Confine
  library `unsafe` to `verim` (`simd` / `fp_guard`) and `baryx-core` (`disjoint`), with `// SAFETY:`
  proofs, raw-pointer-only SIMD scatter from `&[UnsafeCell<T>]` (never overlapping `&mut`), and
  debug disjoint-index assertions. Enforced by `ci/check_boundaries.py`.
- **Additive Cargo features & zero-panic public APIs.** Keep `World2d`/`World3d` always `f32`;
  enabling `f64-world` adds `World2dF64`/`World3dF64` without mutating existing signatures. Return
  typed `Result<_, PhysicsError>` (or route through `QuarantineEvent`) on invalid inputs rather than
  panicking or aborting in library code.
- **Steady-state zero allocations & solver-lab first.** Keep `step()`, `capture_snapshot()`,
  `restore_snapshot()`, and `cast_ray()` allocation-free in steady state. Prototype new solver or
  joint math in `tools/solver-lab` against analytical oracles and `Joint Grid` before porting to
  wide SIMD.
- **Durable-only extension persistence.** Persist only gameplay and warm-start state. Derive transient
  solver caches in `prepare_step`. Never serialize mobility or response matrices or ephemeral shadow worlds.
- **Zero-lock ownership (ADR-0021).** Host-owned gameplay controllers implement
  `RollbackParticipant<P>`. Keep solver rows in the world and `SpinLock`, `WorldExtension`, and
  `EEXT` out of production. Extensions resolve shape hits with O(1) `shape_owner`. Never scan
  `visit_shapes` to find an owner.
- **Bounded infallible stepping (ADR-0022).** Bound CCD retries and articulation updates, quarantine
  numerical failures, preserve sleep drift, and keep body batch creation and destruction atomic.
- **Anti-greenhouse verification (ADR-0022).** Exercise rotated and mixed stacks, mass ratios and
  flush seams. Check snapshot and binary idempotency, exact branch replay, and Playground peak
  penetration telemetry alongside deterministic digests.
- **Isolated external workspaces & read-only references.** Keep `bench/`, `bench/compare/`, `fuzz/`,
  `tools/solver-lab/`, `tools/record-gifs/`, and `website/wasm-demo/` out of the root `Cargo.lock`,
  and keep `repo-ref/` strictly read-only and untracked.
- **2D/3D API & runtime symmetry.** Keep shared `World`, `CharacterVirtual`, `Delta`, and
  `Recorder`/`Replayer` surfaces aligned across `2d`, `3d`, and `f64-world`. Any intentional
  single-dimension `pub fn` must be documented in `ci/symmetry_allowlist.toml` (enforced by
  `ci/check_boundaries.py`), and shared runtime invariants are verified in `tests/parity_2d_3d.rs`.

## Architecture Map

| Read for | Source |
| --- | --- |
| Enduring subsystem boundaries, 13-crate DAG, and dataflow | [ARCHITECTURE.md](ARCHITECTURE.md) |
| Accepted architectural contracts (ADR-0001 through ADR-0022) | [docs/adr/README.md](docs/adr/README.md) |
| Stability-gated throughput, extension, rollback, and determinism gates | [bench/README.md](bench/README.md) |
| Crate purity, `unsafe` confinement, 2D/3D symmetry, and doc checks | [ci/check_boundaries.py](ci/check_boundaries.py), [ci/symmetry_allowlist.toml](ci/symmetry_allowlist.toml) |
| Determinism clippy bans and supply-chain dependency policy | [clippy.toml](clippy.toml), [deny.toml](deny.toml) |
| Layered test profiles and anti-hang timeouts | [.config/nextest.toml](.config/nextest.toml) |
