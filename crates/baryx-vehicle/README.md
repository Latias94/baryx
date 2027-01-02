# baryx-vehicle

Deterministic 3D wheeled, motorcycle, and tracked vehicle physics for a host-owned `baryx-3d` world. Ray, multi-ray, sphere, and cylinder probes support double-sided triangle meshes and heightfields while respecting live gravity, axis locks, and pending kinematic platform motion. The crate is `#![no_std]` with `alloc` and `#![forbid(unsafe_code)]`.

## Wheel probe modes

Choose the contact probe mode that matches your terrain geometry and rim profile:

- **Rounded-shoulder `CylinderCast`**: Set a positive `shoulder_radius` on `WheelProbeMode::CylinderCast` to sweep a rounded rim (`RoundedCylinder3d`) over curbs without sharp-edge snags; a zero radius keeps a sharp cylinder.
- **`WheelProbeMode::MultiRayPatch`**: Samples five points every tick (center, both shoulders, and two tread-arc points), even when `probe_skip_ticks` is set.
- **Patch blending contract**: First contact sets travel and identifies the material for sinkage and effects, while same-body or same-link hits with normal dot product `>= 0.95` blend into contact point, normal, and grip with linear weight falloff across `10%` of wheel radius. The friction combiner runs per contributing sample while each wheel retains one load and one tire force budget.

## Controllers and capabilities

- **Three chassis archetypes**: `VehicleController3d` (multi-axle wheeled cars/trucks with differentials and anti-roll bars), `MotorcycleController3d` (rear-driven two-wheel roll balance and counter-steering), and `TrackedVehicleController3d` (dual independent suspended roadwheel banks with neutral pivot turns).
- **Custom tire & surface hooks**: Supply per-surface friction laws via `FrictionCombiner` (`set_friction_combiner`), custom tire force models via `TireForceCallback` (`set_tire_force_callback`, including deterministic `PacejkaTireParams` Magic Formula with aligning torque), and three-phase `VehicleStepHooks` (`step_with_stage_hooks` / `prepare_step_with_hooks` / `set_step_hooks`, including `AbsTcsEscAssist`).
- **Aerodynamics, self-righting, trailers & rubble stability**: Configure drag and speed-squared downforce with `AeroSettings`, low-speed rollover recovery with `SelfRightingSettings`, articulated tractor-trailer coupling with `TrailerHitchDesc3d` (`attach_trailer_hitch`, `couple_trailer_controllers`, `trailer_yaw_angle`), and light debris attenuation with `VehicleDesc3d::rubble_mass_ratio_threshold`.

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

Register each controller with an enabled dynamic chassis before capturing world snapshots, and reuse controllers across ticks so query, contact, sweep, and checkpoint scratch stay allocation-free:

- **Shared-world tick order**: Call `prepare_step` on each controller, advance the world once, then call `finish_step` on each controller before taking snapshots. For a single vehicle, `step` and `step_with_stage_hooks` run all three phases atomically.
- **Quarantine & atomic rollback**: Wheel telemetry filters quarantined links immediately, and `finish_step` removes their cached witnesses and pair blocks from the world-owned constraint. Failed calls roll back the core transaction—including vehicle frames, solver caches, and published events—and release checkpoint rollback pages at the end of each call.

## World ownership and hot join

Each vehicle chassis owns one world-side `UserConstraint3d` block with 4 rows per wheel plus 5 body rows (133 rows for a 32-wheel model), ordered deterministically by the integer passed to `register`:

- **World binding & origin shifts**: Always pass the same world to state reads and edits, and call `shift_origin(&mut world, delta)` once per controller after a world origin shift to rebase cached wheel poses and witnesses.
- **Wheel probe exclusions**: Call `set_excluded_bodies` to replace the wheel probe exclusion list. Duplicates and the chassis are dropped, null handles are rejected, full `(index, generation)` handles are matched, and snapshots share the sorted list until replaced.
- **Binary codec (`VEH3` v1) & rebinding**: Register `VehicleCodec3d` once per `CustomConstraintRegistry3d` to serialize the descriptor, surface table, controls, drivetrain, sorted exclusion list (`u32` count + `(index, generation)` pairs), wheel history, and contact witnesses. Send `controller.constraint_id().raw()` alongside your vehicle ID, resolve the handle after import, and call `rebind` (symmetric across wheeled, motorcycle, and tracked controllers) with local tire and hook callbacks.
- **Mid-tick binary checkpoint recovery**: If a binary checkpoint was captured between `prepare_step` and `world.step`, call `prepare_step` once with the original `dt` after rebinding to rebuild mobility and suspension caches and reevaluate the local tire model without altering staged loads, hook effects, or drivetrain progress. In-memory world snapshots already retain prepared solver data.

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
