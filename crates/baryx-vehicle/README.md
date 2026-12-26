# baryx-vehicle

Deterministic 3D wheeled, motorcycle, and tracked vehicle physics for a host-owned
`baryx-3d` world. Ray, sphere, and cylinder wheel probes support double-sided triangle
meshes and heightfields while respecting live gravity, axis locks, and pending kinematic
platform motion. The crate is `#![no_std]` with `alloc` and `#![forbid(unsafe_code)]`.

## Controllers and v0.4 capabilities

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
    assert!(vehicle.wheel_state(0)?.world_wheel_transform.p.y < 1.0);
    Ok(())
}
```

## Rollback and steady-state allocation

Register each controller with an enabled dynamic chassis before taking world snapshots.
Call `prepare_step` once per controller per tick and then step the world, or call `step`
/ `step_with_stage_hooks` to advance one vehicle and the world together. Failed calls roll back
through a core transaction independently of other extensions and publish telemetry only on
success. Reapply the same inputs when replaying.

Controllers reuse query, contact, and core checkpoint buffers after warm-up, including
convex sweep storage for dense terrain, and release checkpoint rollback pages at the end
of each call.

## Cargo features

| Feature | Effect |
| --- | --- |
| `std` (default) | Enable native runtime SIMD detection and standard library support. |
| `f64-world` | Add `VehicleController3dF64`, `MotorcycleController3dF64`, and `TrackedVehicleController3dF64`. |
| `glam` | Forward `glam` math conversions through `baryx-3d` and foundation crates. |
| `bytemuck` | Forward `bytemuck` `Pod`/`Zeroable` derives on core math types. |
| `serde` | Forward `serde` serialization derives on core math and snapshot types. |
