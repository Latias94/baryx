//! Wheeled vehicles with suspension, steering and combined tire grip.
//!
//! Add this extension to a `baryx-3d` host for deterministic wheel loads and drivetrain
//! telemetry. Choose a ray, sphere or cylinder probe in [WheelProbeMode]. The host owns
//! the chassis, terrain and world clock. For a large scene, keep the chassis near the
//! local origin or enable `f64-world` for double-precision wheel positions.
//!
//! ## Fixed tick
//!
//! Vehicles use +Z forward, +Y up and +X to the right in chassis-local space.
//! Wheels are virtual and should have no corresponding collision shapes. Place
//! the chassis collider so it clears the ground at the loaded ride height.
//!
//! Register the controller before taking rollback snapshots. Use
//! [VehicleController3d::prepare_step] before the world's fixed tick to compose
//! several controllers or use custom world step options. For a single vehicle,
//! [VehicleController3d::step] runs both phases. Reapply the same tick inputs
//! when replaying a snapshot.
//!
//! The controller reuses its query, solve and core checkpoint storage on
//! steady ticks, including the hit buffer for densely tessellated terrain.
//!
//! ```rust
//! use baryx_3d::{BodyDesc3d, Box3d, PhysicsError, Shape3d, ShapeDesc3d, Vec3, World3d};
//! use baryx_vehicle::{VehicleController3d, VehicleDesc3d, VehicleInput, WheelDesc3d};
//! # fn main() -> Result<(), PhysicsError> {
//! let mut world = World3d::new();
//! let chassis = world.create_body(BodyDesc3d::dynamic_at(Vec3::Y))?;
//! let mut hull = ShapeDesc3d::new(Shape3d::Box(Box3d::try_new(Vec3::new(0.8, 0.2, 1.5))?));
//! hull.density = 500.0;
//! world.attach_shape(chassis, hull)?;
//! let wheels = [(-0.8, 1.2), (0.8, 1.2), (-0.8, -1.2), (0.8, -1.2)]
//!     .map(|(x, z)| WheelDesc3d::new(Vec3::new(x, 0.0, z)));
//! let desc = VehicleDesc3d::new(wheels.into());
//! let mut vehicle = VehicleController3d::register(&mut world, 1, chassis, desc)?;
//! vehicle.step(&mut world, 1.0 / 60.0, VehicleInput::default())?;
//! let pose = vehicle.wheel_state(0)?.world_wheel_transform;
//! assert!(pose.p.y < 1.0);
//! # Ok(())
//! # }
//! ```
//!
//! ## Cargo features
//!
//! | Feature | Effect |
//! | --- | --- |
//! | `std` (default) | Enable native runtime SIMD detection and standard library support. |
//! | `f64-world` | Add double-precision position types alongside the f32 API. |
//!
//! [Guide](https://latias94.github.io/baryx/) | [Workspace architecture](https://github.com/Latias94/baryx/blob/main/ARCHITECTURE.md)

#![no_std]
#![cfg_attr(docsrs, feature(doc_cfg))]
#![doc(html_logo_url = "https://latias94.github.io/baryx/mark.svg")]
#![doc(html_favicon_url = "https://latias94.github.io/baryx/mark.svg")]
#![forbid(unsafe_code)]
#![warn(missing_docs)]

extern crate alloc;

mod controller;
mod desc;
mod drivetrain;
mod patch;
mod state;

pub use controller::VehicleController3d;
pub use desc::{
    AntiRollBarDesc, DifferentialDesc, DifferentialKind, EngineSettings, Gear, SpringSettings,
    SteeringSettings, SuspensionSettings, TireSettings, TorquePoint, TransmissionMode,
    TransmissionSettings, VehicleDesc3d, VehicleInput, WheelDesc3d, WheelProbeMode,
};
pub use state::{DrivetrainState, WheelState3d};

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
