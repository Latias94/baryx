# baryx-vehicle

Deterministic 3D wheeled, motorcycle, and tracked vehicle physics for a host-owned
`baryx-3d` world. Ray, multi-ray, sphere, and cylinder probes support double-sided
triangle meshes and heightfields while respecting live gravity, axis locks, and pending kinematic
platform motion. The crate is `#![no_std]` with `alloc` and `#![forbid(unsafe_code)]`.

Use `WheelProbeMode::CylinderCast` with a positive `shoulder_radius` to sweep rounded
rims. A zero radius keeps the sharp cylinder. `WheelProbeMode::MultiRayPatch` samples
the center, both shoulders and two points on the tread arc every tick, even when
`probe_skip_ticks` is set. First contact sets travel and identifies the material for
sinkage and effects. Samples on that same body or articulation link contribute to the
contact point, normal and grip when their normal dot product is at least 0.95. Their
weight falls linearly to zero over a travel difference of 10% of the wheel radius.
The friction combiner runs per contributing sample. Each wheel still uses one load
and one tire force budget.

## Controllers and capabilities

- **Three chassis archetypes**: `VehicleController3d` (multi-axle wheeled cars/trucks
  with differentials and anti-roll bars), `MotorcycleController3d` (rear-driven two-wheel
  roll balance and counter-steering), and `TrackedVehicleController3d` (dual independent
  suspended roadwheel banks with neutral pivot turns).
- **Custom tire & surface hooks**: Supply per-surface friction laws via `FrictionCombiner`
  (`set_friction_combiner`), custom tire force models via `TireForceCallback`
  (`set_tire_force_callback`) including the built-in deterministic `PacejkaTireParams`
  Magic Formula with aligning torque, and three-stage `VehicleStepHooks`
  (`step_with_stage_hooks` / `prepare_step_with_hooks` / `set_step_hooks`) including the
  built-in `AbsTcsEscAssist` stability controller.
- **Aerodynamics, self-righting, trailers, and rubble stability**: Configure drag and
  speed-squared downforce with `AeroSettings`, low-speed rollover recovery with
  `SelfRightingSettings`, articulated tractor-trailer coupling with `TrailerHitchDesc3d`
  (`attach_trailer_hitch`, `couple_trailer_controllers`, `trailer_yaw_angle`), and light
  debris reaction attenuation with `VehicleDesc3d::rubble_mass_ratio_threshold`.

## Quick start

```rust
use std::sync::Arc;
use baryx_3d::{BodyDesc3d, Box3d, PhysicsError, Shape3d, ShapeDesc3d, Vec3, World3d};
use baryx_vehicle::{
    AbsTcsEscAssist, AeroSettings, PacejkaTireParams, SelfRightingSettings, VehicleController3d,
    VehicleDesc3d, VehicleInput, WheelDesc3d,
};

fn main() -> Result<(), PhysicsError> {
    let mut world = World3d::new();
    let chassis = world.create_body(BodyDesc3d::dynamic_at(Vec3::Y))?;
    let mut hull = ShapeDesc3d::new(Shape3d::Box(Box3d::try_new(Vec3::new(0.8, 0.2, 1.5))?));
    hull.density = 500.0;
    world.attach_shape(chassis, hull)?;

    let wheels = [(-0.8, 1.2), (0.8, 1.2), (-0.8, -1.2), (0.8, -1.2)]
        .map(|(x, z)| WheelDesc3d::new(Vec3::new(x, 0.0, z)));
    let mut desc = VehicleDesc3d::new(wheels.into());
    desc.aero = AeroSettings {
        drag_coefficient: 0.35,
        downforce_coefficient: 0.25,
        frontal_area: 2.0,
        ..Default::default()
    };
    desc.self_righting = SelfRightingSettings {
        enabled: true,
        torque: 4000.0,
        ..Default::default()
    };
    desc.rubble_mass_ratio_threshold = 4.0;

    let mut vehicle = VehicleController3d::register(&mut world, 1, chassis, desc)?;
    vehicle.set_tire_force_callback(Some(Arc::new(PacejkaTireParams::default())));
    let mut assist = AbsTcsEscAssist::default();
    vehicle.step_with_stage_hooks(
        &mut world,
        1.0 / 60.0,
        VehicleInput {
            throttle: 0.5,
            ..Default::default()
        },
        &mut assist,
    )?;
    assert!(vehicle.wheel_state(&world, 0)?.world_wheel_transform.p.y < 1.0);
    Ok(())
}
```

## Rollback and steady-state allocation

Register each controller with an enabled dynamic chassis before taking world snapshots.
In shared worlds, call `prepare_step` on each controller, step the world once, then call
`finish_step` on each controller before saving. Wheel telemetry filters quarantined links
immediately. The final call also removes their cached witnesses and pair blocks from the
world-owned constraint. For a single vehicle, `step` and `step_with_stage_hooks` handle all
three stages. Failed calls roll back
the core transaction, including all vehicle frames, solver caches, and published events. Reapply the same inputs when replaying.

Controllers reuse query, contact, and core checkpoint buffers after warm-up, including
convex sweep storage for dense terrain, and release checkpoint rollback pages at the end
of each call.

## World ownership and hot join

Each chassis uses one world-owned solver block with four rows per wheel and five body
rows. A 32-wheel model uses 133 rows. The integer passed to `register` orders the blocks.
The world assigns each instance a local handle. Use the same world for all state reads
and edits. After a world origin shift, call `shift_origin(&mut world, delta)` once on
each vehicle controller to rebase cached wheel poses and witnesses.

Use `set_excluded_bodies` to replace the wheel probe filter's additional body list.
The controller drops duplicates and the chassis, and rejects null handles. The filter
matches full handles, so reusing a body slot does not exclude its next generation.
Snapshots share the sorted list until it is replaced.

Register `VehicleCodec3d` once per registry. Its `VEH3` version 1 payload includes the
descriptor, surface table, controls, drivetrain, exclusions, wheel history and contact witnesses.
The exclusion list starts with a little-endian `u32` count followed by that many sorted
`(index, generation)` pairs of little-endian `u32` values. Send the raw
ordinal from `controller.constraint_id().raw()` alongside the application's vehicle
identity. Resolve it again after import and supply the local tire and hook callbacks.
The motorcycle and tracked controllers have the same `rebind` API.

When importing a binary checkpoint taken between `prepare_step` and the shared world
step, call `prepare_step` once on each already prepared controller after rebinding,
using the original duration. This rebuilds mobility and suspension data from the
restored world and reevaluates the local tire model. It ignores the new input and
leaves staged loads, hook effects and drivetrain progress intact. In-memory world
snapshots already retain the prepared solver data.

```rust
use baryx_3d::{CustomConstraintRegistry3d, PhysicsError, Vec3, World3d};
use baryx_vehicle::{VehicleCodec3d, VehicleController3d};

fn join(bytes: &[u8], ordinal: u64) -> Result<(World3d, VehicleController3d), PhysicsError> {
    let mut registry = CustomConstraintRegistry3d::new();
    registry.register(VehicleCodec3d::<Vec3>::default())?;
    let mut world = World3d::new();
    world.decode_binary_state_with_registry(bytes, &registry)?;
    let id = world.constraint_handle(ordinal).ok_or(PhysicsError::InvalidHandle)?;
    let controller = VehicleController3d::rebind(&world, id, Default::default())?;
    Ok((world, controller))
}
```

## Cargo features

| Feature | Effect |
| --- | --- |
| `std` (default) | Enable native runtime SIMD detection and standard library support. |
| `f64-world` | Add `VehicleController3dF64`, `MotorcycleController3dF64`, and `TrackedVehicleController3dF64`. |
| `glam` | Forward `glam` math conversions through `baryx-3d` and foundation crates. |
| `bytemuck` | Forward `bytemuck` `Pod`/`Zeroable` derives on core math types. |
| `serde` | Forward `#![no_std]` zero-allocation `serde` serialization on `verim` math types. |
