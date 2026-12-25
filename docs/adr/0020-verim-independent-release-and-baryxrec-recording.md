# ADR-0020: Independent `verim` Release Cadence, `BARYXDLT`, `BARYXREC` / `BARYXSTR` v1, and Live Inspector

- **Status**: Accepted
- **Date**: 2026-12-25
- **Refines**: ADR-0001, ADR-0008, ADR-0015

## Context & Decision Drivers
- `verim` is a zero-dependency, allocation-free `#![no_std]` deterministic math crate (MSRV 1.85)
  with broad utility outside physics; coupling its SemVer cadence strictly to the 12 physics crates
  delays independent math performance releases (Tier A + Tier B vector, quaternion, `Mat4`, and
  1-division `atan2` / `powf` / `sin_cos` optimizations).
- Networked hosts need compact quantized body-delta synchronization (`BARYXDLT`) alongside full
  `BARYXWLD` snapshots, while studio debugging requires per-frame `StepProfile` telemetry, optional
  command-stream recording (`BARYXREC` v1 / `BARYXSTR` v1), and live out-of-process inspection over WebSocket
  without linking a GUI into headless game servers.

## Decision Outcome
1. **Independent `verim` release cadence (`verim-vX.Y.Z`)**:
   - Decouple `verim` releases via dedicated `verim-vX.Y.Z` Git tags while keeping physics workspace
     tags (`vX.Y.Z`) publishing the remaining crates against explicit Cargo SemVer bounds.
   - Maintain bit-exact `Scalar4 == Sse2 == Avx2 == Neon == Wasm128` parity across every Tier A +
     Tier B math optimization: single-host `verim-bench` measures batch latency and verifies local
     `Scalar4 == Auto` parity on the host ISA, while cross-architecture CI tests and exhaustive
     `f32` transcendental sweeps enforce full cross-ISA parity across x86-64, ARM64 NEON, and WASM
     SIMD128 targets.
2. **Deep CoW rollback directory pool budgeting**:
   - Separate `CowPagePool::try_reserve_pages_only` from `try_reserve_directories` and derive
     directory root counts via `dir_budget(pages)` inside `reserve_rollback_capacity` so deep
     multi-page rollback rings never exhaust directory slots or fall back to heap allocations.
3. **Quantized delta sync (`BARYXDLT`), `BARYXREC` v1 archives & `BARYXSTR` v1 streams**:
   - Standardize `BARYXDLT` v1 in `baryx-foundation::binary::delta` (`DeltaFrame2d` /
     `DeltaFrame3d`, dyadic fixed-point positions, `pack_rot2_u16`, `QuatPrecision::{Bits32,
     Bits64}`, `DeltaLimits`) with BLAKE3 integrity framing.
   - Standardize two recording container formats on schema `1.0`, unified on read by
     `decode_recording_owned`:
     - **`BARYXREC` v1 single-archive container (`b"BARYXREC"`)**: stores per-tick digests,
       optional `BARYXWLD` keyframes, UTF-8 notes, optional deterministic command streams
       (`RECORDING_FLAG_HAS_COMMANDS`), 64-byte `RecordingStepProfile` payloads
       (`RECORDING_FLAG_HAS_PROFILES`), and deterministic `BXLZ` block compression
       (`RECORDING_FLAG_COMPRESSED`). Uncompressed single-archive `BARYXREC` v1 streams support
       zero-copy borrowed decoding via `decode_recording`.
     - **`BARYXSTR` v1 streaming chunked container (`b"BARYXSTR"`)**: bounded-RAM incremental
       writer/reader (`ChunkedRecordingWriter` / `StreamingRecordingWriter` and
       `ChunkedRecordingDecoder` / `StreamingRecordingReader`) emitting domain-separated
       BLAKE3-authenticated chunks (`BARYXSTR.chunk.v1`) and a final stream-digest EOS footer
       (`BARYXSTR.footer.v1`), decoded seamlessly alongside `BARYXREC` v1 by
       `decode_recording_owned` and the browser Replayer.
4. **Live WebSocket Inspector protocol (`LiveInspectorFrame` v1)**:
   - Define a minimal JSON wire schema (`v: 1`, `dim`, `tick`, `digest`, `label`, `fixed_dt`,
     `profile`, `stats`, `bodies`) consumed by the browser Replayer's opt-in Live Inspector client
     (`ws://127.0.0.1:9001`, idle/offline by default on static hosting).

## Consequences & Trade-offs
- **Gains**: Downstream math users adopt `verim` improvements immediately; servers stream live
  physics and `StepProfile` breakdowns straight into any browser with zero editor dependencies;
  deep rollback rings stay strictly zero-allocation.
- **Costs**: Release automation maintains two tag streams (`verim-v*` and `v*`) and enforces SemVer
  compatibility between `verim` and `baryx-foundation`.

## Considered Options
- **Lockstep single workspace version only**: Rejected because pure math optimizations in `verim`
  should not force breaking or noisy releases across all 12 physics crates.
- **Native desktop debugger binary only**: Rejected in favor of reusing the existing zero-install
  browser Replayer canvas and `StepProfile` HUD over standard WebSocket.
