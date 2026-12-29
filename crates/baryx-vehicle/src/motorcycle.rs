use crate::{
    Result, VehicleController3d, VehicleDesc3d, WheelDesc3d, WheelState3d,
    controller::{Drive, controller_api},
    desc::{nonnegative, positive},
    drivetrain::Drivetrain,
    finite, require,
    state::{Controls, Frame},
};
use alloc::vec;
use baryx_3d::{BodyId, BodyPose3d, CollisionFilter, PhysicsError, Vec3, World3dCore, WorldPos3};
use baryx_foundation::{
    fp_guard::DeterministicFpGuard,
    math::{abs_f32, atan2, clamp_f32, sin_cos},
};

/// Inline front and rear suspension, rear motor and roll control settings.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct MotorcycleDesc3d {
    /// Steered front wheel (index zero). Steering flags are inferred from the axle.
    pub front: WheelDesc3d,
    /// Driven rear wheel (index one). Both wheels use their service brake torque.
    pub rear: WheelDesc3d,
    /// Layers visible to both probes.
    pub probe_filter: CollisionFilter,
    /// Replace the chassis gravity vector for suspension and balance.
    pub gravity_override: Option<Vec3>,
    /// Number of ticks between static plane refreshes, zero for every tick.
    pub probe_skip_ticks: u8,
    /// Rear wheel stall torque in N·m.
    pub drive_torque: f32,
    /// Rear wheel no-load speed in rad/s.
    pub max_angular_velocity: f32,
    /// Maximum steering lock in radians, below a quarter turn.
    pub max_steer_angle: f32,
    /// Maximum commanded inward lean in radians.
    pub max_lean_angle: f32,
    /// Roll angle in radians at which the rider stops balancing.
    pub crash_angle: f32,
    /// Proportional gain in N·m/rad.
    pub lean_stiffness: f32,
    /// Roll damping in N·m·s/rad.
    pub lean_damping: f32,
    /// Absolute torque limit in N·m.
    pub max_lean_torque: f32,
    /// Time constant in seconds for the lean command.
    pub lean_response_time: f32,
    /// Opposite steering angle per radian of transient lean demand.
    pub counter_steer: f32,
}

impl Default for MotorcycleDesc3d {
    fn default() -> Self {
        Self::new(
            WheelDesc3d::new(Vec3::Z * 0.8),
            WheelDesc3d::new(-Vec3::Z * 0.8),
        )
    }
}

impl MotorcycleDesc3d {
    /// Builds a rear-driven bike. The front mount must be ahead of the rear mount.
    pub fn new(mut front: WheelDesc3d, mut rear: WheelDesc3d) -> Self {
        front.steer = true;
        rear.steer = false;
        Self {
            front,
            rear,
            probe_filter: CollisionFilter::ALL,
            gravity_override: None,
            probe_skip_ticks: 0,
            drive_torque: 360.0,
            max_angular_velocity: 120.0,
            max_steer_angle: 0.5,
            max_lean_angle: 0.72,
            crash_angle: 1.1,
            lean_stiffness: 9500.0,
            lean_damping: 1400.0,
            max_lean_torque: 1800.0,
            lean_response_time: 0.14,
            counter_steer: 0.12,
        }
    }

    /// Validates wheel geometry, suspension, motor and roll settings.
    pub fn validate(&self) -> Result {
        let _fp = DeterministicFpGuard::enter();
        self.vehicle()?.validate()
    }

    pub(crate) fn vehicle(&self) -> Result<VehicleDesc3d> {
        positive(&[
            self.front.mount.z - self.rear.mount.z,
            self.max_angular_velocity,
            self.max_steer_angle,
            self.max_lean_angle,
            self.crash_angle,
        ])?;
        nonnegative(&[
            self.drive_torque,
            self.lean_stiffness,
            self.lean_damping,
            self.max_lean_torque,
            self.lean_response_time,
            self.counter_steer,
        ])?;
        require(
            self.max_steer_angle < core::f32::consts::FRAC_PI_2
                && self.max_lean_angle <= self.crash_angle
                && self.crash_angle < core::f32::consts::FRAC_PI_2,
        )?;
        let mut desc = VehicleDesc3d::new(vec![self.front, self.rear]);
        desc.wheels[0].steer = true;
        desc.wheels[1].steer = false;
        desc.probe_filter = self.probe_filter;
        desc.gravity_override = self.gravity_override;
        desc.probe_skip_ticks = self.probe_skip_ticks;
        Ok(desc)
    }

    pub(crate) fn fingerprint(&self, desc: &VehicleDesc3d, chassis: BodyId) -> Result<[u8; 32]> {
        desc.model_fingerprint(
            chassis,
            "baryx.motorcycle.v1",
            &[
                self.drive_torque,
                self.max_angular_velocity,
                self.max_steer_angle,
                self.max_lean_angle,
                self.crash_angle,
                self.lean_stiffness,
                self.lean_damping,
                self.max_lean_torque,
                self.lean_response_time,
                self.counter_steer,
            ],
        )
    }

    pub(crate) fn drive<P>(
        &self,
        drive: &mut Drivetrain,
        frame: &mut Frame<P>,
        input: MotorcycleInput3d,
        dt: f32,
    ) -> Result {
        let Controls::Motorcycle(command, _) = &mut frame.controls else {
            return Err(PhysicsError::InvalidParameter);
        };
        *command = input;
        for (i, desc) in [self.front, self.rear].iter().enumerate() {
            let wheel = &mut frame.wheels[i];
            let torque = if i == 1 {
                self.drive_torque * input.throttle
            } else {
                0.0
            };
            drive.motor(
                i,
                wheel.angular_velocity / (1. + dt * desc.angular_damping),
                torque,
                self.max_angular_velocity,
                desc.brake_torque * input.brake,
                dt,
            )?;
            wheel.angular_velocity = drive.wheel(i).angular_velocity;
        }
        Ok(())
    }

    pub(crate) fn balance<P: WorldPos3>(
        &self,
        context: &crate::patch::ProbeContext<'_, P>,
        frame: &mut Frame<P>,
        supports: [Option<crate::patch::Hit<P>>; 2],
    ) -> Result {
        let (world, chassis, pose, dt) = (context.world, context.chassis, context.pose, context.dt);
        let Controls::Motorcycle(input, lean) = &mut frame.controls else {
            return Err(PhysicsError::InvalidParameter);
        };
        let forward = pose.q.rotate(Vec3::Z);
        let up = pose.q.rotate(Vec3::Y);
        let right = pose.q.rotate(Vec3::X);
        let (velocity, omega) = world
            .body_velocity(chassis)
            .ok_or(PhysicsError::InvalidHandle)?;
        // Compare both rigid motions at the chassis COM. This also removes
        // the orbital velocity of an off-center bike on a turntable.
        let mut ground = Vec3::ZERO;
        let mut spin = Vec3::ZERO;
        let weight = if supports.iter().all(Option::is_some) {
            0.5
        } else {
            1.
        };
        for hit in supports.into_iter().flatten() {
            let body = hit.body;
            if let Some(baryx_3d::ResolvedQueryTarget3d::ArticulationLink { link, .. }) =
                world.resolve_query_target(hit.shape_id)
            {
                let (v, w) = crate::patch::link_motion(world, link, context.com)?;
                ground += v * weight;
                spin += w * weight;
                continue;
            }
            if world.body_type(body) == Some(baryx_3d::BodyType::Static) {
                continue;
            }
            let (v, w) = if world.pending_kinematic_target(body).is_some() {
                (
                    world.try_predicted_velocity_at_point(body, context.com, dt)?,
                    world.try_predicted_step_velocity(body, dt)?.1,
                )
            } else {
                (
                    world.try_velocity_at_point(body, context.com)?,
                    world
                        .body_velocity(body)
                        .ok_or(PhysicsError::InvalidHandle)?
                        .1,
                )
            };
            ground += v * weight;
            spin += w * weight;
        }
        let speed = (velocity - ground).dot(forward);
        let omega = omega - spin;
        let gravity = world.gravity()
            * world
                .body_gravity_scale(chassis)
                .ok_or(PhysicsError::InvalidHandle)?;
        let gravity = self.gravity_override.unwrap_or(gravity);
        let g = gravity.length();
        let vertical = if g > 1.0e-10 {
            -gravity * (1.0 / g)
        } else {
            Vec3::Y
        };
        let v2 = speed * speed;
        let gl = g * (self.front.mount.z - self.rear.mount.z);
        finite(v2.is_finite() && gl.is_finite())?;
        let steer = input.steer * self.max_steer_angle;
        let (sin, cos) = sin_cos(steer);
        // atan2 avoids dividing by gravity, wheelbase or the steering cosine.
        lean.target = if gl > 0.0 {
            clamp_f32(
                atan2(v2 * sin, gl * cos),
                -self.max_lean_angle,
                self.max_lean_angle,
            )
        } else {
            0.0
        };
        lean.angle = atan2(-right.dot(vertical), up.dot(vertical));
        // Feed back the last solved resultant, including bank and lateral slip.
        let resultant = lean.resultant;
        if resultant.dot(vertical) > 0. {
            let horizontal = vertical.cross(forward).normalize_or_zero();
            let measured = atan2(resultant.dot(horizontal), resultant.dot(vertical));
            lean.target = clamp_f32(
                0.2 * lean.target + 0.25 * measured + 0.55 * atan2(speed * omega.dot(vertical), g),
                -self.max_lean_angle,
                self.max_lean_angle,
            );
        }
        let filtered =
            lean.filtered + (lean.target - lean.filtered) * (dt / (dt + self.lean_response_time));
        lean.command = filtered;
        lean.active = false;
        lean.torque = 0.0;
        // As the rider leans in, unwind the transient opposite lock. Limit
        // sustained curvature to what the maximum bank angle can support.
        let (s, c) = sin_cos(self.max_lean_angle);
        let lock = if v2 > 0.0 && gl > 0.0 {
            baryx_foundation::math::min_f32(
                atan2(gl * s, v2 * c * abs_f32(self.front.steering_axis.y)),
                self.max_steer_angle,
            )
        } else {
            self.max_steer_angle
        };
        let counter = clamp_f32(
            self.counter_steer * (lean.target - filtered),
            -1.5 * lock,
            1.5 * lock,
        );
        frame.wheels[0].steer_angle =
            clamp_f32(clamp_f32(steer, -lock, lock) - counter, -lock, lock);
        finite(
            lean.angle.is_finite()
                && lean.filtered.is_finite()
                && frame.wheels[0].steer_angle.is_finite(),
        )?;

        self.setup_balance(&mut frame.setup, *lean, pose.q, gravity)
    }

    pub(crate) fn setup_balance(
        &self,
        setup: &mut crate::state::Setup,
        lean: Lean,
        rotation: baryx_3d::Quat,
        gravity: Vec3,
    ) -> Result {
        setup.roll_axis = rotation.rotate(Vec3::Z);
        setup.lean_limit = if gravity.length() > 1e-10
            && abs_f32(lean.angle) < self.crash_angle
            && rotation.rotate(Vec3::Y).dot(-gravity) > 0.
        {
            self.max_lean_torque
        } else {
            0.
        };
        setup.lean_spring = self.lean_stiffness * (lean.angle - lean.command);
        setup.lean_damping = self.lean_damping;
        finite(setup.lean_spring.is_finite() && setup.lean_damping.is_finite())
    }
    pub(crate) fn filter<P>(&self, frame: &mut Frame<P>, dt: f32, supported: bool) {
        if let Controls::Motorcycle(_, ref mut lean) = frame.controls {
            if !supported {
                lean.target = 0.;
            }
            lean.filtered += (lean.target - lean.filtered) * (dt / (dt + self.lean_response_time));
        }
    }
}

/// Driver command for one fixed tick.
#[derive(Clone, Copy, Default, Debug, PartialEq)]
pub struct MotorcycleInput3d {
    /// Rear drive in [0, 1].
    pub throttle: f32,
    /// Service brake for both wheels in [0, 1].
    pub brake: f32,
    /// Steering in [-1, 1], positive toward chassis +X.
    pub steer: f32,
}

impl MotorcycleInput3d {
    pub(crate) fn validate(self) -> Result {
        finite(self.throttle.is_finite() && self.brake.is_finite() && self.steer.is_finite())?;
        require(
            (0.0..=1.0).contains(&self.throttle)
                && (0.0..=1.0).contains(&self.brake)
                && (-1.0..=1.0).contains(&self.steer),
        )
    }
}

#[derive(Clone, Copy, Default, Debug, PartialEq)]
pub(crate) struct Lean {
    pub command: f32,
    pub resultant: Vec3,
    pub angle: f32,
    pub target: f32,
    pub filtered: f32,
    pub torque: f32,
    pub active: bool,
}

/// Probe and balance sample. Angles are measured before host integration.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct MotorcycleTelemetry3d<P = Vec3> {
    /// Front tire and steering sample.
    pub front: WheelState3d<P>,
    /// Rear tire and motor sample.
    pub rear: WheelState3d<P>,
    /// Actual roll in radians, positive when leaning right.
    pub lean_angle: f32,
    /// Speed and curvature based lean in radians, limited by the descriptor.
    pub target_lean_angle: f32,
    /// Smoothed lean used by the balance spring in radians.
    pub filtered_lean_angle: f32,
    /// Applied roll torque in N·m about chassis +Z.
    pub lean_torque: f32,
    /// Whether the rider is balancing on two loaded tires.
    pub balance_active: bool,
}

/// Rear-driven motorcycle with a bounded roll spring and transient counter-steering.
/// Positive steer requests a right turn and a right lean (negative rotation about +Z).
pub struct MotorcycleController3d<P: WorldPos3 = Vec3> {
    pub(crate) vehicle: VehicleController3d<P>,
    pub(crate) desc: MotorcycleDesc3d,
}
controller_api!(
    MotorcycleController3d,
    MotorcycleDesc3d,
    MotorcycleInput3d,
    MotorcycleState3d,
    Motorcycle
);

impl<P: WorldPos3 + 'static> MotorcycleController3d<P> {
    /// Reads a coherent sample including any rollback or origin shift.
    pub fn telemetry(&self, world: &World3dCore<P>) -> Result<MotorcycleTelemetry3d<P>> {
        let frame = self.vehicle.live_frame(world)?;
        let Controls::Motorcycle(_, lean) = frame.controls else {
            return Err(PhysicsError::InvalidParameter);
        };
        Ok(MotorcycleTelemetry3d {
            front: frame.wheels[0],
            rear: frame.wheels[1],
            lean_angle: lean.angle,
            target_lean_angle: lean.target,
            filtered_lean_angle: lean.filtered,
            lean_torque: lean.torque,
            balance_active: lean.active,
        })
    }
}
