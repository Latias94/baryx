use crate::{
    Result, VehicleController3d, VehicleDesc3d, WheelDesc3d, WheelState3d,
    controller::{Drive, controller_api},
    desc::{MAX_WHEELS, nonnegative, positive},
    drivetrain::Drivetrain,
    finite, require,
    state::{Controls, Frame},
};
use alloc::vec::Vec;
use baryx_3d::{BodyId, BodyPose3d, CollisionFilter, PhysicsError, Vec3, World3dCore, WorldPos3};
use baryx_foundation::{
    fp_guard::DeterministicFpGuard,
    math::{abs_f32, max_f32},
};

// Sum in roadwheel order, including both raw limits and the belt-space
// coefficients used by the shared spin row. Only resolved wheels contribute.
#[derive(Clone, Copy, Default)]
pub(crate) struct TrackBank {
    pub inertia: f32,
    braking: f32,
    drag: f32,
}
impl TrackBank {
    pub fn resolve(wheels: &[WheelDesc3d]) -> Result<Self> {
        let mut bank = Self::default();
        let mut inertia = 0.;
        let mut torque = 0.;
        for w in wheels {
            inertia += w.inertia;
            torque += w.brake_torque;
            let r2 = w.radius * w.radius;
            bank.inertia += w.inertia / r2;
            bank.braking += w.brake_torque / w.radius;
            bank.drag += w.angular_damping * w.inertia / r2;
        }
        finite(
            [inertia, torque, bank.inertia, bank.braking, bank.drag]
                .into_iter()
                .all(f32::is_finite),
        )?;
        positive(&[bank.inertia])?;
        Ok(bank)
    }
}

/// Two parallel banks of equally spaced, independently suspended roadwheels.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct TrackedVehicleDesc3d {
    /// Optional individual wheel geometry, left then right, front to rear.
    pub wheels: [Option<WheelDesc3d>; MAX_WHEELS],
    /// Motor torque reduction ratio at the sprocket.
    pub reduction: f32,
    /// Longitudinal grouser grip multiplier.
    pub longitudinal_grip: f32,
    /// Couple belt velocities through the steering cross-shaft. A single unpowered
    /// track coasts independently when steering.
    pub synchronize: bool,
    /// Number of roadwheels on each track, from 2 through 16.
    pub roadwheels_per_side: usize,
    /// Distance between track centerlines, in metres.
    pub track_width: f32,
    /// Longitudinal distance from first to last roadwheel, in metres.
    pub track_length: f32,
    /// Wheel template. Its mount is the center of the entire array. Inertia and
    /// service brake torque sum per bank. Steering and handbrake are unused.
    pub roadwheel: WheelDesc3d,
    /// Maximum torque per track in N·m, available at zero speed.
    pub drive_torque: f32,
    /// No-load track angular speed in rad/s.
    pub max_angular_velocity: f32,
    /// Fraction of the friction budget available to resist lateral scrub, in [0, 1].
    pub lateral_grip: f32,
    /// Layers visible to the roadwheel probes.
    pub probe_filter: CollisionFilter,
    /// Replace the chassis gravity vector for suspension and balance.
    pub gravity_override: Option<Vec3>,
    /// Number of ticks between static plane refreshes, zero for every tick.
    pub probe_skip_ticks: u8,
}

impl Default for TrackedVehicleDesc3d {
    fn default() -> Self {
        Self::new(4, 1.8, 2.6)
    }
}

impl TrackedVehicleDesc3d {
    /// Builds a rectangular array centered on the chassis origin.
    pub fn new(roadwheels_per_side: usize, track_width: f32, track_length: f32) -> Self {
        Self {
            roadwheels_per_side,
            track_width,
            track_length,
            roadwheel: WheelDesc3d::new(Vec3::ZERO),
            drive_torque: 1600.0,
            max_angular_velocity: 42.0,
            wheels: [None; MAX_WHEELS],
            reduction: 1.9,
            longitudinal_grip: 1.6,
            synchronize: true,
            lateral_grip: 1.,
            probe_filter: CollisionFilter::ALL,
            gravity_override: None,
            probe_skip_ticks: 0,
        }
    }

    /// Checks geometry, motor, suspension and aggregate inertia and braking limits.
    pub fn validate(&self) -> Result {
        let _fp = DeterministicFpGuard::enter();
        self.vehicle()?.validate()
    }

    pub(crate) fn vehicle(&self) -> Result<VehicleDesc3d> {
        let n = self.roadwheels_per_side;
        require((2..=MAX_WHEELS / 2).contains(&n))?;
        positive(&[
            self.track_width,
            self.reduction,
            self.longitudinal_grip,
            self.roadwheel.radius,
            self.track_length,
            self.max_angular_velocity,
        ])?;
        nonnegative(&[self.drive_torque, self.lateral_grip])?;
        require(self.lateral_grip <= 1.0)?;
        let mut wheels = Vec::with_capacity(n * 2);
        for side in [-0.5, 0.5] {
            for i in 0..n {
                let mut wheel = self.roadwheel;
                wheel.steer = false;
                let z = (n as f32 - 1.0 - 2.0 * i as f32) / (2.0 * (n - 1) as f32);
                wheel.mount += Vec3::new(side * self.track_width, 0.0, z * self.track_length);
                wheel = self.wheels[wheels.len()].unwrap_or(wheel);
                wheel.steer = false;
                wheels.push(wheel);
            }
        }
        for bank in wheels.chunks_exact(n) {
            TrackBank::resolve(bank)?;
        }
        let mut desc = VehicleDesc3d::new(wheels);
        desc.probe_filter = self.probe_filter;
        desc.gravity_override = self.gravity_override;
        desc.probe_skip_ticks = self.probe_skip_ticks;
        Ok(desc)
    }

    pub(crate) fn fingerprint(&self, desc: &VehicleDesc3d, chassis: BodyId) -> Result<[u8; 32]> {
        desc.model_fingerprint(
            chassis,
            "baryx.tracked.v1",
            &[
                self.drive_torque,
                self.max_angular_velocity,
                self.lateral_grip,
                self.longitudinal_grip,
                self.reduction,
                self.roadwheel.radius,
                self.synchronize as u8 as f32,
            ],
        )
    }

    pub(crate) fn drive<P>(
        &self,
        drive: &mut Drivetrain,
        frame: &mut Frame<P>,
        input: TrackedVehicleInput3d,
        dt: f32,
    ) -> Result {
        frame.controls = Controls::Tracked(input);
        let ratios = if !self.synchronize
            || input.left_brake != input.right_brake
            || (input.left_drive == 0.) != (input.right_drive == 0.)
        {
            [0., 0.]
        } else if input.left_drive == 0. && input.right_drive == 0. {
            [1., 1.]
        } else {
            [input.left_drive, input.right_drive]
        };
        [frame.setup.shaft_left, frame.setup.shaft_right] = ratios;
        let n = self.roadwheels_per_side;
        for (start, throttle, brake) in [
            (0, input.left_drive, input.left_brake),
            (n, input.right_drive, input.right_brake),
        ] {
            let speed = if start == 0 {
                frame.setup.belt_left
            } else {
                frame.setup.belt_right
            };
            let bank = drive.banks[start / n];
            let speed = speed / (1. + dt * bank.drag / bank.inertia);
            drive.motor(
                start,
                speed,
                throttle * self.drive_torque * self.reduction
                    / (self.roadwheel.radius
                        * (1. + 0.4 * max_f32(0., -input.left_drive * input.right_drive))),
                self.max_angular_velocity * self.roadwheel.radius,
                bank.braking * brake,
                dt,
            )?;
        }
        drive.sync(n, ratios);
        frame.setup.belt_left = drive.wheel(0).angular_velocity;
        frame.setup.belt_right = drive.wheel(n).angular_velocity;
        for i in 0..2 * n {
            frame.wheels[i].angular_velocity =
                drive.wheel(i).angular_velocity / self.wheels[i].unwrap_or(self.roadwheel).radius;
        }
        Ok(())
    }
}

/// Independent, reversible track commands for one tick.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct TrackedVehicleInput3d {
    /// Signed left drive in [-1, 1].
    pub left_drive: f32,
    /// Signed right drive in [-1, 1].
    pub right_drive: f32,
    /// Left brake in [0, 1].
    pub left_brake: f32,
    /// Right brake in [0, 1].
    pub right_brake: f32,
}

impl TrackedVehicleInput3d {
    /// Mixes normalized throttle and steering, preserving the drive ratio at
    /// saturation. Positive steer turns right. Zero throttle pivots in place.
    pub fn from_throttle_steer(throttle: f32, steer: f32) -> Self {
        let _fp = DeterministicFpGuard::enter();
        let scale = max_f32(1.0, abs_f32(throttle) + abs_f32(steer));
        Self {
            left_drive: (throttle + steer) / scale,
            right_drive: (throttle - steer) / scale,
            ..Self::default()
        }
        .canonical()
    }

    pub(crate) fn validate(self) -> Result {
        finite(
            [
                self.left_drive,
                self.right_drive,
                self.left_brake,
                self.right_brake,
            ]
            .into_iter()
            .all(f32::is_finite),
        )?;
        require(
            (-1.0..=1.0).contains(&self.left_drive)
                && (-1.0..=1.0).contains(&self.right_drive)
                && (0.0..=1.0).contains(&self.left_brake)
                && (0.0..=1.0).contains(&self.right_brake),
        )
    }
}

/// Aggregate readings for one bank. Use the controller's wheel accessors for individual samples.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct TrackTelemetry3d<P = Vec3> {
    /// First roadwheel sample, including its world mesh pose.
    pub front: WheelState3d<P>,
    /// Last roadwheel sample.
    pub rear: WheelState3d<P>,
    /// Shared linear belt velocity in metres per second.
    pub belt_velocity: f32,
    /// Angular speed of the first wheel, in rad/s.
    pub angular_velocity: f32,
    /// Number of roadwheels with a supporting surface within probe range.
    pub grounded_wheels: usize,
    /// Total suspension load in newtons.
    pub suspension_force: f64,
    /// Net drive or braking force along the track in newtons.
    pub longitudinal_force: f64,
}

/// Both banks sampled at the same tick.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct TrackedVehicleTelemetry3d<P = Vec3> {
    /// Bank at negative chassis X relative to the array center.
    pub left: TrackTelemetry3d<P>,
    /// Bank at positive chassis X relative to the array center.
    pub right: TrackTelemetry3d<P>,
}

/// Skid-steered vehicle with a shared spin and brake budget per track.
/// Roadwheel indices run front to rear, first on the left and then on the right.
pub struct TrackedVehicleController3d<P: WorldPos3 = Vec3> {
    pub(crate) vehicle: VehicleController3d<P>,
    pub(crate) desc: TrackedVehicleDesc3d,
}
controller_api!(
    TrackedVehicleController3d,
    TrackedVehicleDesc3d,
    TrackedVehicleInput3d,
    TrackedVehicleState3d,
    Tracked,
    MAX_WHEELS
);

impl<P: WorldPos3 + 'static> TrackedVehicleController3d<P> {
    /// Reads both track banks including changes from rollback and origin shifts.
    pub fn telemetry(&self, world: &World3dCore<P>) -> Result<TrackedVehicleTelemetry3d<P>> {
        let _fp = DeterministicFpGuard::enter();
        let frame = self.vehicle.live_frame(world)?;
        let n = self.desc.roadwheels_per_side;
        let bank = |start: usize| {
            let wheels = &frame.wheels[start..start + n];
            TrackTelemetry3d {
                front: wheels[0],
                rear: wheels[n - 1],
                belt_velocity: if start == 0 {
                    frame.setup.belt_left
                } else {
                    frame.setup.belt_right
                },
                angular_velocity: wheels[0].angular_velocity,
                grounded_wheels: wheels.iter().filter(|w| w.grounded).count(),
                suspension_force: wheels.iter().map(|w| f64::from(w.suspension_force)).sum(),
                longitudinal_force: wheels.iter().map(|w| f64::from(w.longitudinal_force)).sum(),
            }
        };
        Ok(TrackedVehicleTelemetry3d {
            left: bank(0),
            right: bank(n),
        })
    }
}
