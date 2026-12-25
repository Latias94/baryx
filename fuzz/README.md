# Baryx Fuzzing Harness (`fuzz/`)

Isolated workspace (excluded from the root `Cargo.lock`) containing 5 panic-free fuzz targets
for untrusted binary decoders and degenerate geometry pipelines:

| Target | Entry Point | What It Exercises |
| --- | --- | --- |
| `baryxwld_decode` | `World2d::decode_binary_state` & `World3d::decode_binary_state` | Forged/truncated/corrupted `BARYXWLD` wire states (plus re-encode parity on valid decodes) |
| `baryxmsh_decode` | `CookedMeshBlob::load_bytes` | Untrusted `BARYXMSH` cooked mesh directories, digests, BVH nodes, and ghost halos |
| `convex_hull_points` | `ConvexHull3d::try_from_points` | Hostile point clouds (NaN, Inf, slivers, duplicates, extreme scales, coplanar planes) |
| `vhacd_decompose` | `baryx_vhacd::decompose_mesh` | Small bounded-resolution triangle soups across all `FillMode` policies |
| `gjk_epa_clouds` | `collide_convex_gjk_epa`, `closest_points`, `collide_shapes_3d` | Degenerate & overlapping hull/primitive clouds and arbitrary orientations |

## Running With `cargo-fuzz` (Nightly + LibFuzzer)

```bash
cargo install cargo-fuzz
cargo +nightly fuzz run baryxwld_decode -- -max_total_time=60
cargo +nightly fuzz run baryxmsh_decode -- -max_total_time=60
cargo +nightly fuzz run convex_hull_points -- -max_total_time=60
cargo +nightly fuzz run vhacd_decompose -- -max_total_time=60
cargo +nightly fuzz run gjk_epa_clouds -- -max_total_time=60
```

## Running Deterministic Seed Harnesses (Stable Rust, All Platforms)

Without `--cfg fuzzing`, every target compiles as a standalone deterministic seed-corpus runner
(requiring no nightly compiler or C++ libFuzzer runtime):

```bash
cargo test --manifest-path fuzz/Cargo.toml
cargo run --manifest-path fuzz/Cargo.toml --bin baryxwld_decode
```

## Scheduled & On-Demand CI (`.github/workflows/fuzz.yml`)

GitHub Actions runs all 5 targets on a weekly schedule (Sunday 04:00 UTC, 120s per target under ASan)
and supports manual `workflow_dispatch` runs for a single target or `all` with custom duration and
sanitizer settings, uploading `fuzz/artifacts/<target>/` crash reproducers on failure.
