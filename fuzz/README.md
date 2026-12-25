# Baryx Fuzzing Harness (`fuzz/`)

Isolated workspace (excluded from the root `Cargo.lock`) containing 8 panic-free fuzz targets
for untrusted binary decoders and degenerate geometry pipelines:

| Target | Entry Point | What It Exercises |
| --- | --- | --- |
| `baryxwld_decode` | `World2d::decode_binary_state` & `World3d::decode_binary_state` | Forged/truncated/corrupted `BARYXWLD` wire states (plus re-encode parity on valid decodes) |
| `baryxmsh_decode` | `CookedMeshBlob::load_bytes` | Untrusted `BARYXMSH` cooked mesh directories, digests, BVH nodes, and ghost halos |
| `convex_hull_points` | `ConvexHull3d::try_from_points` | Hostile point clouds (NaN, Inf, slivers, duplicates, extreme scales, coplanar planes) |
| `vhacd_decompose` | `baryx_vhacd::decompose_mesh` | Small bounded-resolution triangle soups across all `FillMode` policies |
| `gjk_epa_clouds` | `collide_convex_gjk_epa`, `closest_points`, `collide_shapes_3d` | Degenerate & overlapping hull/primitive clouds and arbitrary orientations |
| `baryxrec_decode` | `decode_recording`, `decode_recording_owned`, `decompress_block`, `StreamingRecordingReader` | Untrusted `BARYXREC` v1 archives, `BXLZ` compressed payloads, and `BARYXSTR` v1 chunked streams |
| `baryxdlt_decode` | `decode_delta_header`, `decode_delta_2d`, `decode_delta_3d` | Untrusted `BARYXDLT` v1 quantized delta frames (plus canonical byte-exact re-encode parity) |
| `baryxvhc_decode` | `CookedCompoundBlob::decode_bytes` | Untrusted `BARYXVHC` v1 cooked VHACD compound hull caches and BLAKE3 checksums |

## Running With `cargo-fuzz` (Nightly + LibFuzzer)

```bash
cargo install cargo-fuzz
cargo +nightly fuzz run baryxwld_decode -- -max_total_time=60
cargo +nightly fuzz run baryxmsh_decode -- -max_total_time=60
cargo +nightly fuzz run convex_hull_points -- -max_total_time=60
cargo +nightly fuzz run vhacd_decompose -- -max_total_time=60
cargo +nightly fuzz run gjk_epa_clouds -- -max_total_time=60
cargo +nightly fuzz run baryxrec_decode -- -max_total_time=60
cargo +nightly fuzz run baryxdlt_decode -- -max_total_time=60
cargo +nightly fuzz run baryxvhc_decode -- -max_total_time=60
```

## Running Deterministic Seed Harnesses (Stable Rust, All Platforms)

Without `--cfg fuzzing`, every target compiles as a standalone deterministic seed-corpus runner
(requiring no nightly compiler or C++ libFuzzer runtime):

```bash
cargo test --manifest-path fuzz/Cargo.toml
cargo run --manifest-path fuzz/Cargo.toml --bin baryxrec_decode
```

## Scheduled & On-Demand CI (`.github/workflows/fuzz.yml`)

GitHub Actions runs all 8 targets on a weekly schedule (Sunday 04:00 UTC, 120s per target under ASan)
and supports manual `workflow_dispatch` runs for a single target or `all` with custom duration and
sanitizer settings, uploading `fuzz/artifacts/<target>/` crash reproducers on failure.
