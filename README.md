# Baryx

Baryx is a deterministic 2D and 3D rigid-body physics engine written in Rust. It supports
`no_std` targets with an allocator and provides wide-SIMD solving and copy-on-write rollback.

- Use `baryx-2d` or `baryx-3d` for a single dimension, or the `baryx` facade for both.
- Add `baryx-character` for kinematic character control, `baryx-vehicle` for 3D vehicles, or
  `baryx-ragdoll` for 3D ragdolls.
- Use [`verim`](crates/verim/README.md) for allocation-free deterministic math, SIMD, and
  quantization without the physics engine.

See [Architecture](ARCHITECTURE.md) for the crate graph and simulation data flow, and
[Development checks](AGENTS.md#verified-commands) for the local verification commands.
