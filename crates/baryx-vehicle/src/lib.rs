//! Wheeled, two-wheeled, and tracked vehicles with suspension, combined tire grip, and
//! deterministic stability hooks.
//!
//! [`VehicleController3d`] simulates multi-axle wheeled vehicles with differentials and
//! anti-roll bars, [`MotorcycleController3d`] drives the rear wheel with roll balancing,
//! and [`TrackedVehicleController3d`] drives two independent banks of suspended roadwheels.
//! All three share the same probe, contact, rollback, and origin-rebasing machinery.
//!
//! ## Custom tires, hooks, and chassis assists
//!
//! - Select per-wheel ground probes via [`WheelDesc3d::probe`]: centerline raycasts, sphere casts,
//!   rounded-shoulder [`WheelProbeMode::CylinderCast`] sweeps (`WheelDesc3d::shoulder_radius`), or
//!   five-ray [`WheelProbeMode::MultiRayPatch`] contact patches for smooth curb and bump traversal.
//! - Customize surface friction with [`FrictionCombiner`] and replace the built-in cubic
//!   brush tire curve with [`TireForceCallback`] or the deterministic [`PacejkaTireParams`]
//!   Magic Formula.
//! - Intercept pre-step, post-collide, and post-step stages with [`VehicleStepHooks`], or
//!   use the built-in [`AbsTcsEscAssist`] stability controller.
//! - Configure [`AeroSettings`], [`SelfRightingSettings`],
//!   [`VehicleDesc3d::rubble_mass_ratio_threshold`], and articulated trailers via
//!   [`TrailerHitchDesc3d`] / [`attach_trailer_hitch`].
//!
//! ## Authoritative corrections
//!
//! Call [VehicleController3d::reconcile_state_with_sleep] before preparing the tick to apply
//! chassis, optional sleep and wheel corrections together. When the chassis is skipped,
//! [WheelReconcileTolerance] lets wheel spin, angular velocity and suspension compression
//! stay within a deadband. With `OverThresholdAction::RejectWithoutMutation`, an oversized
//! chassis correction returns `ReconcileOutcome::ExceededThreshold` without changing the
//! world or the vehicle.
//!
//! ## Fixed tick
//!
//! Vehicles use `+Z` forward, `+Y` up, and `+X` right in chassis-local space. Wheels are
//! virtual and should have no corresponding collision shapes. Register every controller
//! before taking rollback snapshots. Use [`VehicleController3d::prepare_step`] before the
//! world's fixed tick and [`VehicleController3d::finish_step`] afterward to remove
//! quarantined link caches before saving a shared world. Use [`VehicleController3d::step`] /
//! [`VehicleController3d::step_with_stage_hooks`] for a single vehicle. Reapply the same tick
//! inputs when replaying a snapshot.
//!
//! ```rust
//! use std::sync::Arc;
//! use baryx_3d::{BodyDesc3d, Box3d, PhysicsError, Shape3d, ShapeDesc3d, Vec3, World3d};
//! use baryx_vehicle::{
//!     AbsTcsEscAssist, AeroSettings, PacejkaTireParams, VehicleController3d, VehicleDesc3d,
//!     VehicleInput, WheelDesc3d,
//! };
//! # fn main() -> Result<(), PhysicsError> {
//! let mut world = World3d::new();
//! let chassis = world.create_body(BodyDesc3d::dynamic_at(Vec3::Y))?;
//! let mut hull = ShapeDesc3d::new(Shape3d::Box(Box3d::try_new(Vec3::new(0.8, 0.2, 1.5))?));
//! hull.density = 500.0;
//! world.attach_shape(chassis, hull)?;
//! let wheels = [(-0.8, 1.2), (0.8, 1.2), (-0.8, -1.2), (0.8, -1.2)]
//!     .map(|(x, z)| WheelDesc3d::new(Vec3::new(x, 0.0, z)));
//! let mut desc = VehicleDesc3d::new(wheels.into());
//! desc.aero = AeroSettings {
//!     drag_coefficient: 0.35,
//!     downforce_coefficient: 0.25,
//!     frontal_area: 2.0,
//!     ..Default::default()
//! };
//! desc.rubble_mass_ratio_threshold = 4.0;
//! let mut vehicle = VehicleController3d::register(&mut world, 1, chassis, desc)?;
//! vehicle.set_tire_force_callback(Some(Arc::new(PacejkaTireParams::default())));
//! let mut assist = AbsTcsEscAssist::default();
//! vehicle.step_with_stage_hooks(&mut world, 1.0 / 60.0, VehicleInput::default(), &mut assist)?;
//! let pose = vehicle.wheel_state(&world, 0)?.world_wheel_transform;
//! assert!(pose.p.y < 1.0);
//! # Ok(())
//! # }
//! ```
//!
//! ## A shared motorcycle and tracked vehicle tick
//!
//! Use the registration order key to order the solver blocks. The following function
//! assumes both hulls and terrain have already been attached to the world.
//!
//! ```rust
//! use baryx_3d::{BodyId, PhysicsError, World3d};
//! use baryx_vehicle::{MotorcycleController3d, MotorcycleInput3d,
//!     TrackedVehicleController3d, TrackedVehicleInput3d};
//! fn simulate(world: &mut World3d, bike: BodyId, tank: BodyId) -> Result<(), PhysicsError> {
//!     let mut bike = MotorcycleController3d::register(world, 1, bike, Default::default())?;
//!     let mut tank = TrackedVehicleController3d::register(world, 2, tank, Default::default())?;
//!     let dt = 1.0 / 60.0;
//!     bike.set_input(world, MotorcycleInput3d { throttle: 0.5, ..Default::default() })?;
//!     let pivot = TrackedVehicleInput3d::from_throttle_steer(0.0, 0.6);
//!     for _ in 0..60 {
//!         bike.prepare_stored(world, dt)?;
//!         tank.prepare_step(world, dt, pivot)?;
//!         world.step(dt)?;
//!         bike.finish_step(world)?;
//!         tank.finish_step(world)?;
//!     }
//!     Ok(())
//! }
//! ```
//!
//! ## Errors
//!
//! Fallible registration, input, reconciliation, and stepping methods return
//! `baryx_3d::PhysicsError`:
//!
//! - `PhysicsError::NonFinite` on `NaN` or infinite descriptor values, inputs, hook outputs,
//!   or timesteps.
//! - `PhysicsError::InvalidParameter` on immobile/disabled chassis bodies, invalid wheel or
//!   drivetrain parameters, duplicate same-tick preparation, or incompatible snapshot data.
//! - `PhysicsError::InvalidHandle` on missing chassis, ground, or trailer body handles.
//!
//! ## Cargo features
//!
//! | Feature | Effect |
//! | --- | --- |
//! | `std` (default) | Enable native runtime SIMD detection and standard library support. |
//! | `f64-world` | Add double-precision position types alongside the f32 API. |
//! | `glam` | Forward `glam` math conversions through `baryx-3d` and foundation crates. |
//! | `bytemuck` | Forward `bytemuck` `Pod`/`Zeroable` derives on core math types. |
//! | `serde` | Forward `#![no_std]` zero-allocation `serde` serialization on `verim` math types. |
//!
//! [Guide](https://frankorz.com/baryx/) | [Workspace architecture](https://github.com/Latias94/baryx/blob/main/ARCHITECTURE.md)

#![no_std]
#![cfg_attr(docsrs, feature(doc_cfg))]
#![doc(html_logo_url = "https://frankorz.com/baryx/mark.svg")]
#![doc(html_favicon_url = "https://frankorz.com/baryx/mark.svg")]
#![forbid(unsafe_code)]
#![warn(missing_docs)]

extern crate alloc;

mod air_control;
mod feedback;
mod surface;
pub use air_control::*;
pub use feedback::*;
pub use surface::*;
mod callbacks;
mod codec;
mod constraint;
pub use codec::VehicleCodec3d;
mod controller;
mod debug;
mod desc;
mod drivetrain;
mod mobility;
mod motorcycle;
mod patch;
mod state;
mod tracked;
mod trailer;

pub use callbacks::{
    AbsTcsEscAssist, FrictionCombiner, PacejkaCurve, PacejkaTireParams, TireForceCallback,
    TireForceInput, TireForceOutput, VehicleHookContext, VehicleStepHooks, WheelSurfaceContact,
    evaluate_pacejka_magic_formula,
};
pub use controller::{
    Controller as VehicleController, ControllerState as VehicleControllerState, VehicleCallbacks3d,
    VehicleController3d, VehicleState3d, WheelCorrection3d, WheelReconcileTolerance,
};
/// Wheeled vehicle controller with double-precision world positions.
#[cfg(feature = "f64-world")]
pub type VehicleController3dF64 = VehicleController3d<baryx_3d::DVec3>;
pub use desc::{
    AeroSettings, AntiRollBarDesc, DifferentialDesc, DifferentialKind, EngineSettings, Gear,
    SelfRightingSettings, SlipCurve, SpringSettings, SteeringSettings, SuspensionSettings,
    TireSettings, TorquePoint, TransmissionMode, TransmissionSettings, VehicleDesc3d, VehicleInput,
    WheelDesc3d, WheelProbeMode, WheelProbeMode as WheelProbeMode3d,
};
pub use motorcycle::{
    MotorcycleController3d, MotorcycleDesc3d, MotorcycleInput3d, MotorcycleState3d,
    MotorcycleTelemetry3d,
};
/// Motorcycle controller with double-precision world positions.
#[cfg(feature = "f64-world")]
pub type MotorcycleController3dF64 = MotorcycleController3d<baryx_3d::DVec3>;
pub use state::{DrivetrainState, WheelState3d};
pub use tracked::{
    TrackTelemetry3d, TrackedVehicleController3d, TrackedVehicleDesc3d, TrackedVehicleInput3d,
    TrackedVehicleState3d, TrackedVehicleTelemetry3d,
};
/// Tracked vehicle controller with double-precision world positions.
#[cfg(feature = "f64-world")]
pub type TrackedVehicleController3dF64 = TrackedVehicleController3d<baryx_3d::DVec3>;
pub use trailer::{
    TrailerHitchDesc3d, TrailerHitchKind, attach_trailer_hitch, couple_trailer_controllers,
    trailer_yaw_angle,
};

use baryx_3d::PhysicsError;

type Result<T = ()> = core::result::Result<T, PhysicsError>;

fn require(condition: bool) -> Result {
    if condition {
        Ok(())
    } else {
        Err(PhysicsError::InvalidParameter)
    }
}

fn finite(condition: bool) -> Result {
    if condition {
        Ok(())
    } else {
        Err(PhysicsError::NonFinite)
    }
}

#[cfg(all(test, feature = "f64-world"))]
mod f64_alias_tests {
    use super::*;
    use alloc::vec;
    use baryx_3d::{BodyDesc3d, Box3d, DVec3, Shape3d, ShapeDesc3d, Vec3, World3dF64};

    fn chassis(world: &mut World3dF64, origin: DVec3) -> baryx_3d::BodyId {
        let body = world.create_body(BodyDesc3d::dynamic_at(origin)).unwrap();
        let hull = Shape3d::Box(Box3d::try_new(Vec3::new(0.8, 0.2, 1.5)).unwrap());
        world.attach_shape(body, ShapeDesc3d::new(hull)).unwrap();
        body
    }

    #[test]
    fn f64_controller_aliases_register_and_step() {
        let mut world = World3dF64::new();
        let origin = DVec3::new(10_000.0, 2.0, -10_000.0);
        let car_body = chassis(&mut world, origin);
        let bike_body = chassis(&mut world, origin + DVec3::new(10.0, 0.0, 0.0));
        let tank_body = chassis(&mut world, origin + DVec3::new(20.0, 0.0, 0.0));

        let wheels = vec![
            WheelDesc3d::new(Vec3::new(-0.8, 0.0, 1.2)),
            WheelDesc3d::new(Vec3::new(0.8, 0.0, 1.2)),
            WheelDesc3d::new(Vec3::new(-0.8, 0.0, -1.2)),
            WheelDesc3d::new(Vec3::new(0.8, 0.0, -1.2)),
        ];
        let mut car: VehicleController3dF64 =
            VehicleController3dF64::register(&mut world, 1, car_body, VehicleDesc3d::new(wheels))
                .unwrap();
        let mut bike: MotorcycleController3dF64 =
            MotorcycleController3dF64::register(&mut world, 2, bike_body, Default::default())
                .unwrap();
        let mut tank: TrackedVehicleController3dF64 =
            TrackedVehicleController3dF64::register(&mut world, 3, tank_body, Default::default())
                .unwrap();

        let dt = 1.0 / 60.0;
        car.prepare_step(&mut world, dt, VehicleInput::default())
            .unwrap();
        bike.prepare_step(&mut world, dt, MotorcycleInput3d::default())
            .unwrap();
        tank.prepare_step(&mut world, dt, TrackedVehicleInput3d::default())
            .unwrap();
        world.step(dt).unwrap();

        assert!(
            (car.wheel_state(&world, 0)
                .unwrap()
                .world_wheel_transform
                .p
                .x
                - 10_000.0)
                .abs()
                < 2.0
        );
        assert!(
            (bike
                .telemetry(&world)
                .unwrap()
                .front
                .world_wheel_transform
                .p
                .x
                - 10_010.0)
                .abs()
                < 2.0
        );
        assert!(
            (tank
                .telemetry(&world)
                .unwrap()
                .left
                .front
                .world_wheel_transform
                .p
                .x
                - 10_020.0)
                .abs()
                < 2.0
        );
    }
}
