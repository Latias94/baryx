# baryx-3d

Deterministic 3D rigid-body physics engine built on `baryx-core` (TGS Soft wide SIMD solver,
32-color constraint graph, Two-Tier CoW rollback) and `baryx-geom3d`. The crate is `#![no_std]`
+ `alloc` and enforces `#![forbid(unsafe_code)]`.

## Core guarantees

- **Always-on cross-ISA determinism**: bit-identical BLAKE3 state digests across `Scalar4`,
  `Sse2`, `Avx2 (W8)`, `Neon`, and `Wasm128`, and across `1..=16` worker threads.
- **Zero steady-state allocations**: `step()`, pull-model `begin_step()`, `capture_snapshot()`,
  `restore_snapshot()`, and `cast_ray()` perform zero heap allocations after warm-up (use
  `reserve_rollback_capacity` to preallocate pools).
- **Additive hybrid precision**: `World3d` always uses `f32`; enabling `f64-world` adds
  `World3dF64` (`DVec3` world positions with `shift_origin`) without changing existing APIs.

## Capabilities

- **Rigid bodies, materials & terrain**: static/kinematic/dynamic bodies with per-axis locks,
  sleeping islands, CCD, per-shape `CoefficientCombineRule`, in-place `set_shape_tangent_speed`,
  `MutableCompoundShape3d` editing, localized CoW `modify_heightfield_samples` /
  `modify_voxel_cells`, and deterministic static chunk streaming (`StaticChunkBlob3d`).
- **Constraints & joints**: Spherical, Fixed, Distance, Revolute, Prismatic, Motor, Generic6Dof,
  Gear, RackAndPinion, Pulley, SwingTwist, cubic Hermite `PathConstraint3d`, and host-defined
  `UserConstraint3d` blocks.
- **Reduced-coordinate articulations (`articulation` feature)**: Featherstone ABA trees with
  drives, soft limits, gravity compensation, RNEA `compute_inverse_dynamics`, DLS
  `solve_ik_target`, and O(1) `set_articulation_link_external_wrench`.
- **Pull-model stepping & queries**: stage-by-stage `begin_step` / `WorldStep3d` with atomic
  rollback on drop, occluded radial `ExplosionDesc3d` blasts, `BuoyancySurface3d` hydrostatics,
  `WorldStats3d`, `DebugDraw3d`, and `ReconcilePolicy` rollback diagnostics.
- **Authenticated binary state (`BARYXWLD` v1)**: transactional BLAKE3-verified world save/load
  with cumulative `BinaryLimits` enforcement across all tables, shapes, trees, chunks, and paths.

## Quickstart

```rust
use baryx_3d::{
    BodyDesc3d, PhysicsError, Shape3d, ShapeDesc3d, Sphere3d, Vec3, World3d, World3dSnapshot,
};

fn step_and_rollback() -> Result<(), PhysicsError> {
    let mut world = World3d::new();
    let ball = world.create_body(BodyDesc3d::dynamic_at(Vec3::Y))?;
    world.attach_shape(ball, ShapeDesc3d::new(Shape3d::Sphere(Sphere3d::try_new(0.5)?)))?;

    let mut before = World3dSnapshot::default();
    world.capture_snapshot(&mut before);
    world.step(1.0 / 60.0)?;
    assert!(world.body_transform(ball).unwrap().p.y < 1.0);

    world.restore_snapshot(&before)?;
    assert_eq!(world.body_transform(ball).unwrap().p, Vec3::Y);
    Ok(())
}
```

## Cargo features

| Feature | Effect |
| --- | --- |
| `std` (default) | Enable native runtime SIMD detection and standard library support. |
| `articulation` | Enable Featherstone ABA reduced-coordinate articulation trees, RNEA, and IK. |
| `f64-world` | Add `World3dF64`, `World3dF64Snapshot`, and `f64`-position descriptors alongside `f32`. |
| `glam` | Provide component conversions at the math boundary. |
| `bytemuck` | Implement `Pod` and `Zeroable` for supported plain data types. |
| `serde` | Enable `no_std` zero-allocation `Serialize`/`Deserialize` on math types. |
