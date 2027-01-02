# baryx-2d

Deterministic 2D rigid-body physics engine built on `baryx-core` and `baryx-geom2d`, featuring a TGS Soft wide-SIMD solver, Two-Tier Copy-on-Write rollback snapshots, transactional `BARYXWLD` binary persistence, and an optional hybrid double-precision world (`World2dF64`). The crate is `#![no_std]` (`alloc`-backed) and `#![forbid(unsafe_code)]`.

## Capabilities

- **Bit-exact determinism**: identical BLAKE3 state digests across `Scalar4`, `SSE2`, `AVX2`, `NEON`, and `Wasm128`, and across `1..=16` worker threads.
- **Zero-allocation steady state**: `step`, RAII pull-model stepping (`WorldStep2d` / `WorldStep2dF64`), `capture_snapshot`, `restore_snapshot`, and `cast_ray` perform zero heap allocations after scratch warm-up.
- **Bodies, shapes & terrain**: `1:N` rigid fixtures, mutable compounds (`CompoundHandle2d`), ghost-vertex chains (`ChainDesc2d` with `with_contact_hooks`), one-way platforms with drop-through passages, bullet CCD, and deterministic island sleeping.
- **Opt-in contact hooks**: `PhysicsHooks2d::hook_scope()` defaults to `ContactHookScope::OptInShapes` (opt shapes in via `ShapeDesc2d::with_contact_hooks`, `ChainDesc2d::with_contact_hooks`, or `set_shape_contact_hooks`, or override to `ContactHookScope::All`). Hooks support `ContactResponseMode::{Solve, Sensor, Ignore}`, per-contact `ContactMassScale2d` with warm-start isolation, and post-commit `on_contact_solved` when `report_solved = true`.
- **Joints & custom constraints**: revolute (with passive friction via `with_max_friction_torque` / `set_joint_max_friction_torque`), distance, weld, prismatic, motor, wheel, pogo, mover, filter, breakable limits, unified damped springs (`JointSpring2d`), and registry-serializable K-body custom constraints (`UserConstraint2d`).
- **Forces, queries & verification**: radial occluded explosions (`ExplosionDesc2d`), aerodynamic wind drag/lift (`WindDesc2d`), hydrostatic buoyancy (`BuoyancySurface2d`), epoch-coherent raycasts, shape casts, point projections, `DebugDraw2d`, and structural `validate_invariants()`.
- **Hybrid `f64` world (`f64-world`)**: authoritative `DVec2` positions on `World2dF64` with lossless floating-origin rebasing (`shift_origin` / `set_origin`).

## Quick Start

```rust
use baryx_2d::prelude::*;

fn main() -> Result<(), PhysicsError> {
    let mut world = World2d::new();
    let ground = world.create_body(BodyDesc2d::static_at(Vec2::ZERO))?;
    world.attach_chain(
        ground,
        &ChainDesc2d::open([Vec2::new(-10.0, 0.0), Vec2::ZERO, Vec2::new(10.0, 0.0)]),
    )?;
    let ball = world.create_body(BodyDesc2d::dynamic_at(Vec2::Y * 2.0))?;
    world.attach_shape(
        ball,
        ShapeDesc2d::new(Shape2d::Circle(Circle2d::try_new(0.5)?)),
    )?;

    // Push-model or RAII pull-model stepping produce bit-identical state.
    let mut step = world.begin_step(1.0 / 60.0)?;
    while step.continue_step_batched(2)? {}
    step.finish_step()?;

    assert!(world.body_transform(ball).unwrap().p.y < 2.0);
    Ok(())
}
```

## Cargo Features

| Feature | Effect |
| --- | --- |
| `std` *(default)* | Enable native runtime SIMD detection and standard library support. |
| `f64-world` | Add `World2dF64`, `World2dF64Snapshot`, and `WorldStep2dF64` alongside `World2d`. |
| `glam` | Provide conversions at the `glam` math boundary. |
| `bytemuck` | Implement `Pod` and `Zeroable` for supported plain data types. |
| `serde` | Enable `no_std` zero-allocation `Serialize`/`Deserialize` on math types. |
