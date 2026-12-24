use alloc::{boxed::Box, sync::Arc, vec::Vec};

use baryx_3d::{
    BodyId, BodyPose3d, BodyType, CoreCheckpoint3d, InlineScheduler, LockedAxes3d, PhysicsError,
    QueryFilter3d, ShapeCastScratch3d, TaskScheduler, Vec3, World3dCore, WorldPos3,
};
use baryx_foundation::{
    fp_guard::DeterministicFpGuard,
    math::{abs_f32, atan2, clamp_f32, flush_subnormal_f32, sin_cos},
};

use crate::{
    DrivetrainState, MotorcycleDesc3d, MotorcycleInput3d, Result, TrackedVehicleDesc3d,
    TrackedVehicleInput3d, VehicleDesc3d, VehicleInput, WheelState3d,
    drivetrain::{self, Drivetrain},
    finite,
    motorcycle::Balance,
    patch::{self, Patch, Probe, ProbeContext},
    require,
    state::{Controls, Frame, SharedState, VehicleExtension},
};

/// Authoritative wheel coordinates in descriptor order. The solver computes
/// damping from relative point velocity, so compression is a single sample.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct WheelCorrection3d {
    /// Wrapped spin angle in radians.
    pub spin_angle: f32,
    /// Spin rate in radians per second.
    pub angular_velocity: f32,
    /// Nonnegative compression from rest in metres, including bump travel.
    pub compression: f32,
}

const CONTACT_SWEEPS: usize = 24;
// The trial uses existing host impulse responses, then asks the core journal
// to discard them. Core restoration never attaches a dynamic shape.
const DISCARD_TRIAL: PhysicsError = PhysicsError::ConcaveDynamicBody;

/// Pre-island wheel contact solver and rollback state for one dynamic chassis.
///
/// Use with the world passed to [Self::register]. The position type is inferred
/// from that world, including double-precision positions under `f64-world`.
/// Contact and tire rows are solved in descriptor order. Reaction loads act at
/// the same world-space point on the chassis and on its dynamic support.
///
/// Keep a controller alongside its world throughout rollback. Registration
/// changes the world's extension schema, so take ring snapshots after setup.
///
/// Steady ticks reuse the probe buffers, tire solver and rollback checkpoint.
///
/// ```
/// # use baryx_3d::{World3d, BodyDesc3d, Shape3d, ShapeDesc3d, Box3d, PhysicsError, Vec3};
/// # use baryx_vehicle::{VehicleController3d, VehicleDesc3d, WheelDesc3d};
/// # fn main() -> Result<(), PhysicsError> {
/// let mut world = World3d::new();
/// let body = world.create_body(BodyDesc3d::dynamic_at(Vec3::Y))?;
/// let hull = Shape3d::Box(Box3d::try_new(Vec3::new(0.8, 0.2, 1.5))?);
/// world.attach_shape(body, ShapeDesc3d::new(hull))?;
/// let axle = [-0.8, 0.8].map(|x| WheelDesc3d::new(Vec3::X * x));
/// let mut car = VehicleController3d::register(&mut world, 1, body, VehicleDesc3d::new(axle.into()))?;
/// car.step(&mut world, 1.0 / 60.0, Default::default())?;
/// assert!(!car.wheel_state(0)?.grounded);
/// # Ok(()) }
/// ```
///
/// # Errors
///
/// Registration requires a movable dynamic chassis, valid axles and a unique extension ID.
/// A duplicate preparation fails. A failed [Self::step] restores both loads and telemetry.
pub struct VehicleController3d<P: WorldPos3 = Vec3> {
    chassis: BodyId,
    desc: VehicleDesc3d,
    pub(crate) shared: Arc<SharedState<P>>,
    drivetrain: Drivetrain,
    contacts: ContactScratch<P>,
    checkpoint: CoreCheckpoint3d<P>,
}

#[derive(Clone, Copy)]
pub(crate) enum Drive<'a> {
    Car(VehicleInput),
    Motorcycle(&'a MotorcycleDesc3d, MotorcycleInput3d),
    Tracked(&'a TrackedVehicleDesc3d, TrackedVehicleInput3d),
}

struct ContactScratch<P> {
    lateral_fraction: f32,
    balance: Option<Balance<P>>,
    probes: Vec<Probe>,
    patches: Vec<Option<Patch<P>>>,
    sweep: ShapeCastScratch3d,
    loads: Vec<BodyLoad<P>>,
}

struct BodyLoad<P> {
    body: BodyId,
    point: P,
    force: Vec3,
    moment: Vec3,
}

impl<P: WorldPos3 + 'static> VehicleController3d<P> {
    /// Validates the descriptor and registers a rollback extension under the
    /// caller's stable, world-unique ID. The chassis must have a movable degree
    /// of freedom. Its collision geometry can be a compound with an offset COM.
    pub fn register(
        world: &mut World3dCore<P>,
        extension_id: u32,
        chassis: BodyId,
        desc: VehicleDesc3d,
    ) -> Result<Self> {
        Self::build(
            world,
            extension_id,
            chassis,
            desc,
            Drive::Car(VehicleInput::default()),
        )
    }

    pub(crate) fn build(
        world: &mut World3dCore<P>,
        extension_id: u32,
        chassis: BodyId,
        desc: VehicleDesc3d,
        drive: Drive<'_>,
    ) -> Result<Self> {
        let _fp = DeterministicFpGuard::enter();
        desc.validate()?;
        let pose = world
            .body_transform(chassis)
            .ok_or(PhysicsError::InvalidHandle)?;
        check_mobility(world, chassis, pose.p)?;
        let (controls, drivetrain, lateral_fraction, fingerprint) = match drive {
            Drive::Car(_) => (
                Controls::Car,
                Drivetrain::new(&desc),
                1.0,
                desc.fingerprint(chassis)?,
            ),
            Drive::Motorcycle(bike, input) => (
                Controls::Motorcycle(input, Default::default()),
                Drivetrain::new(&desc),
                1.0,
                bike.fingerprint(&desc, chassis)?,
            ),
            Drive::Tracked(tracks, input) => (
                Controls::Tracked(input),
                Drivetrain::tracks(&desc, tracks.roadwheels_per_side)?,
                tracks.lateral_grip,
                tracks.fingerprint(&desc, chassis)?,
            ),
        };
        let shared = Arc::new(SharedState::new(
            extension_id,
            fingerprint,
            desc.transmission.forward_ratios.len(),
            desc.wheels.len(),
            controls,
        ));
        let mut frame = Frame::new(desc.engine.idle_rpm);
        frame.controls = controls;
        for (state, &wheel) in frame.wheels.iter_mut().zip(&desc.wheels) {
            state.suspension_length = wheel.suspension.max_length;
            state.world_wheel_transform = patch::mesh_pose(pose, wheel, state)?;
        }
        shared.store(&frame);
        let probes = desc
            .wheels
            .iter()
            .copied()
            .enumerate()
            .map(|(index, wheel)| Probe::new(wheel, drivetrain.wheel(index).inertia))
            .collect::<Result<Vec<_>>>()?;
        let contacts = ContactScratch {
            lateral_fraction,
            balance: None,
            probes,
            patches: Vec::with_capacity(desc.wheels.len()),
            sweep: ShapeCastScratch3d::default(),
            loads: Vec::with_capacity(desc.wheels.len() + 1),
        };
        world.register_extension(Box::new(VehicleExtension(Arc::clone(&shared))))?;
        Ok(Self {
            chassis,
            desc,
            shared,
            drivetrain,
            contacts,
            checkpoint: CoreCheckpoint3d::default(),
        })
    }

    /// Body currently controlled by this vehicle.
    pub fn chassis(&self) -> BodyId {
        self.chassis
    }

    /// Validated, immutable vehicle settings.
    pub fn descriptor(&self) -> &VehicleDesc3d {
        &self.desc
    }

    /// Last wheel sample, including the pose and contact state restored by rollback.
    pub fn wheel_state(&self, index: usize) -> Result<WheelState3d<P>> {
        self.shared.wheel(index)
    }

    /// Correct the chassis and wheel samples together before preparing a tick.
    /// Retain drivetrain and control history. The next probe uses the corrected
    /// chassis velocity for damping and never differentiates a network jump.
    pub fn reconcile_state(
        &mut self,
        world: &mut World3dCore<P>,
        pose: BodyPose3d<P>,
        lin_vel: Vec3,
        ang_vel: Vec3,
        wheels: &[WheelCorrection3d],
        policy: baryx_3d::ReconcilePolicy,
    ) -> Result<baryx_3d::ReconcileOutcome> {
        use baryx_3d::ReconcileOutcome;
        let _fp = DeterministicFpGuard::enter();
        require(wheels.len() == self.desc.wheels.len())?;
        let mut frame = self.shared.load()?;
        require(frame.prepared_tick != Some(world.step_index()))?;
        if matches!(frame.controls, Controls::Tracked(_)) {
            let side = wheels.len() / 2;
            for bank in wheels.chunks_exact(side) {
                let speed = bank.first().map_or(0., |w| w.angular_velocity);
                require(bank.iter().all(|w| w.angular_velocity == speed))?;
            }
        }
        check_mobility(world, self.chassis, pose.p)?;
        let old = world
            .body_transform(self.chassis)
            .ok_or(PhysicsError::InvalidHandle)?;
        let q = if pose.q == old.q {
            old.q
        } else {
            pose.q.normalize().canonical_hemisphere()
        };
        let mut changed = false;
        for ((state, &desc), sample) in frame.wheels.iter_mut().zip(&self.desc.wheels).zip(wheels) {
            finite(
                sample.spin_angle.is_finite()
                    && sample.angular_velocity.is_finite()
                    && sample.compression.is_finite(),
            )?;
            require(sample.compression >= 0. && sample.compression <= desc.suspension.rest_length)?;
            let before = *state;
            state.angular_velocity = flush_subnormal_f32(sample.angular_velocity);
            state.spin_angle = flush_subnormal_f32(sample.spin_angle % core::f32::consts::TAU);
            state.compression = flush_subnormal_f32(sample.compression);
            let s = desc.suspension;
            if state.compression != before.compression {
                state.suspension_length = clamp_f32(
                    s.rest_length - state.compression,
                    s.min_length,
                    s.max_length,
                );
            }
            state.world_wheel_transform =
                patch::mesh_pose(BodyPose3d::new(pose.p, q), desc, state)?;
            changed |= *state != before;
        }
        let result = world.reconcile_body_state(self.chassis, pose, lin_vel, ang_vel, policy)?;
        if result == ReconcileOutcome::Teleported {
            for (wheel, desc) in frame
                .wheels
                .iter_mut()
                .zip(&self.desc.wheels)
                .take(wheels.len())
            {
                wheel.suspension_length = desc.suspension.rest_length;
                wheel.compression = 0.;
                wheel.world_wheel_transform =
                    patch::mesh_pose(BodyPose3d::new(pose.p, q), *desc, wheel)?;
                *wheel = WheelState3d {
                    angular_velocity: wheel.angular_velocity,
                    spin_angle: wheel.spin_angle,
                    compression: 0.,
                    suspension_length: wheel.suspension_length,
                    steer_angle: wheel.steer_angle,
                    world_wheel_transform: wheel.world_wheel_transform,
                    ..Default::default()
                };
            }
        }
        self.shared.store(&frame);
        Ok(if changed && result == ReconcileOutcome::Skipped {
            ReconcileOutcome::SoftReconciled
        } else {
            result
        })
    }

    /// Last engine speed and gear, including state restored by rollback.
    pub fn drivetrain_state(&self) -> Result<DrivetrainState> {
        self.shared.drivetrain()
    }

    /// Evaluates the wheel mesh pose at the world's latest chassis pose, using
    /// the stored suspension length and spin. Useful after advancing a world
    /// separately from [Self::prepare_step].
    pub fn wheel_transform(&self, world: &World3dCore<P>, index: usize) -> Result<BodyPose3d<P>> {
        let _fp = DeterministicFpGuard::enter();
        let wheel = self.wheel_state(index)?;
        let pose = world
            .body_transform(self.chassis)
            .ok_or(PhysicsError::InvalidHandle)?;
        patch::mesh_pose(pose, self.desc.wheels[index], &wheel)
    }

    /// Rebases cached world witnesses and mesh poses by subtracting the origin
    /// delta. Call this when rebasing bodies through the public pose API.
    pub fn shift_origin(&self, delta: P) -> Result {
        self.shared.shift_origin(delta.to_dvec3())
    }

    /// Publishes queries, probes the wheels, and queues equal-and-opposite
    /// loads for one fixed world tick. Call once per controller per tick and
    /// use the same duration when advancing the world. Telemetry records the
    /// pre-integration mesh pose. Use [Self::wheel_transform] for the live pose.
    ///
    /// The predictive solve includes gravity for dynamic bodies and pending
    /// kinematic target motion. Rigid-body contacts, joints and externally
    /// queued loads act during the host solver step.
    pub fn prepare_step(
        &mut self,
        world: &mut World3dCore<P>,
        dt: f32,
        input: VehicleInput,
    ) -> Result {
        self.advance(world, dt, Drive::Car(input), None)
    }

    /// Prepares this vehicle and advances the world by a fixed tick. The
    /// published mesh poses follow the integrated chassis pose.
    pub fn step(&mut self, world: &mut World3dCore<P>, dt: f32, input: VehicleInput) -> Result {
        self.step_with_scheduler(world, dt, input, &InlineScheduler)
    }

    /// Like [Self::step], using a caller-provided scheduler for the world step.
    pub fn step_with_scheduler(
        &mut self,
        world: &mut World3dCore<P>,
        dt: f32,
        input: VehicleInput,
        scheduler: &dyn TaskScheduler,
    ) -> Result {
        self.advance(world, dt, Drive::Car(input), Some(scheduler))
    }

    pub(crate) fn advance(
        &mut self,
        world: &mut World3dCore<P>,
        dt: f32,
        drive: Drive<'_>,
        scheduler: Option<&dyn TaskScheduler>,
    ) -> Result {
        let _fp = DeterministicFpGuard::enter();
        finite(dt.is_finite())?;
        require((1.0e-8..=1.0e3).contains(&dt))?;
        match drive {
            Drive::Car(input) => input.validate(&self.desc.transmission)?,
            Drive::Motorcycle(_, input) => input.validate()?,
            Drive::Tracked(_, input) => input.validate()?,
        }
        let previous = self.shared.load()?;
        let mut frame = previous.clone();
        let tick = world.step_index();
        require(frame.prepared_tick != Some(tick))?;
        let pose = world
            .body_transform(self.chassis)
            .ok_or(PhysicsError::InvalidHandle)?;
        check_mobility(world, self.chassis, pose.p)?;

        self.contacts.balance = match drive {
            Drive::Car(input) => {
                drivetrain::advance(&self.desc, &mut frame, input, dt, &mut self.drivetrain)?;
                for (&desc, wheel) in self.desc.wheels.iter().zip(&mut frame.wheels) {
                    wheel.steer_angle = patch::steer(desc, self.desc.steering, input.steer);
                }
                None
            }
            Drive::Motorcycle(bike, input) => {
                bike.drive(&mut self.drivetrain, &mut frame, input, dt)?;
                Some(bike.balance(world, self.chassis, pose, &mut frame, dt)?)
            }
            Drive::Tracked(tracks, input) => {
                tracks.drive(&mut self.drivetrain, &mut frame, input, dt)?;
                None
            }
        };

        // The trial's impulses let every wheel see preceding rows on the same
        // bodies. Undo the trial, including any sleep changes, before committing
        // the resulting loads. Both transactions reuse the same released scratch.
        let mut solved = false;
        let trial = world.try_core_transaction(&mut self.checkpoint, |world| {
            self.contacts.solve(
                world,
                (self.chassis, pose),
                &self.desc,
                &mut frame,
                &mut self.drivetrain,
                dt,
            )?;
            solved = true;
            Err::<(), _>(DISCARD_TRIAL)
        });
        if !solved || trial != Err(DISCARD_TRIAL) {
            trial?;
        }

        if matches!(drive, Drive::Car(_)) {
            drivetrain::refresh_rpm(&self.desc, &mut frame)?;
        }
        for wheel in &mut frame.wheels[..self.desc.wheels.len()] {
            let angle = wheel.spin_angle + wheel.angular_velocity * dt;
            finite(angle.is_finite())?;
            let angle = if abs_f32(angle) > core::f32::consts::PI {
                let (sin, cos) = sin_cos(angle);
                atan2(sin, cos)
            } else {
                angle
            };
            wheel.spin_angle = flush_subnormal_f32(angle);
        }

        frame.prepared_tick = Some(tick);
        for (&desc, wheel) in self.desc.wheels.iter().zip(&mut frame.wheels) {
            wheel.world_wheel_transform = patch::mesh_pose(pose, desc, wheel)?;
        }
        let result = world.try_core_transaction(&mut self.checkpoint, |world| {
            world.commit_static_chunks()?;
            world.sync_queries()?;
            self.contacts.submit(world, self.chassis, &frame)?;
            // The host hashes extensions during the step. Publish the same sample as
            // prepare_step, then refresh only the render poses after integration.
            self.shared.store(&frame);
            if let Some(scheduler) = scheduler {
                world.step_with_scheduler(dt, scheduler)?;
                let final_pose = world
                    .body_transform(self.chassis)
                    .ok_or(PhysicsError::InvalidHandle)?;
                for (&desc, wheel) in self.desc.wheels.iter().zip(&mut frame.wheels) {
                    wheel.world_wheel_transform = patch::mesh_pose(final_pose, desc, wheel)?;
                }
                self.shared.store(&frame);
            }
            Ok(())
        });
        // Core checkpoints deliberately exclude registered extensions.
        if result.is_err() {
            self.shared.store(&previous);
        }
        result
    }
}

impl<P: WorldPos3> ContactScratch<P> {
    fn solve(
        &mut self,
        world: &mut World3dCore<P>,
        (chassis, pose): (BodyId, BodyPose3d<P>),
        desc: &VehicleDesc3d,
        frame: &mut Frame<P>,
        drivetrain: &mut Drivetrain,
        dt: f32,
    ) -> Result {
        world.commit_static_chunks()?;
        let query = world.sync_queries()?;
        let probe_context = ProbeContext {
            world: &query,
            chassis,
            pose,
            dt,
            filter: QueryFilter3d {
                collision: desc.probe_filter,
                sensor_mode: baryx_core::SensorMode::Exclude,
                exclude_body: Some(chassis),
                ..QueryFilter3d::ALL
            },
        };
        self.patches.clear();
        for ((probe, &desc), wheel) in self.probes.iter().zip(&desc.wheels).zip(&mut frame.wheels) {
            self.patches
                .push(probe.sample(&probe_context, desc, wheel, &mut self.sweep)?);
        }
        self.transfer_loads(desc)?;
        if self.patches.iter().all(Option::is_none) {
            return Ok(());
        }

        let push_limit = world.config().max_contact_push_speed;
        for _ in 0..CONTACT_SWEEPS {
            for patch in self.patches.iter_mut().flatten() {
                patch.solve_suspension(world, chassis, dt, push_limit)?;
            }
            for (index, patch) in self.patches.iter_mut().enumerate() {
                if let Some(patch) = patch {
                    patch.solve_tire(
                        world,
                        chassis,
                        dt,
                        desc.wheels[index],
                        drivetrain.wheel_mut(index),
                        self.lateral_fraction,
                    )?;
                }
            }
            if let Some(balance) = &self.balance
                && let Controls::Motorcycle(_, lean) = &mut frame.controls
            {
                let supported = self
                    .patches
                    .iter()
                    .all(|p| p.as_ref().is_some_and(Patch::supporting));
                balance.solve(world, chassis, dt, supported, lean)?;
            }
        }
        for (index, patch) in self.patches.iter().enumerate() {
            let wheel = &mut frame.wheels[index];
            wheel.angular_velocity = drivetrain.wheel(index).angular_velocity;
            if let Some(patch) = patch {
                patch.finish(world, chassis, desc.wheels[index], wheel, dt)?;
            }
        }
        Ok(())
    }

    fn transfer_loads(&mut self, desc: &VehicleDesc3d) -> Result {
        for bar in &desc.anti_roll_bars {
            let [left, right] = self
                .patches
                .get_disjoint_mut([bar.left, bar.right])
                .map_err(|_| PhysicsError::InvalidParameter)?;
            if let (Some(left), Some(right)) = (left, right) {
                let difference = left.compression - right.compression;
                let transfer = clamp_f32(
                    bar.stiffness * difference,
                    -left.available_load(),
                    right.available_load(),
                );
                left.load += transfer;
                right.load -= transfer;
                finite(left.load.is_finite() && right.load.is_finite())?;
            }
        }
        Ok(())
    }

    fn submit(&mut self, world: &mut World3dCore<P>, chassis: BodyId, frame: &Frame<P>) -> Result {
        if let Some(balance) = &self.balance
            && let Controls::Motorcycle(_, lean) = frame.controls
            && lean.torque != 0.0
        {
            world.apply_torque(chassis, balance.forward * lean.torque)?;
        }
        self.loads.clear();
        for (patch, wheel) in self.patches.iter().zip(&frame.wheels) {
            if let Some(patch) = patch
                && let force = patch.force(wheel)
                && force != Vec3::ZERO
            {
                add_load(&mut self.loads, chassis, patch.point, force);
                if patch.dynamic_ground {
                    add_load(&mut self.loads, patch.body, patch.point, -force);
                }
            }
        }
        // Integrate the final wrench across host substeps, together with gravity.
        for load in &self.loads {
            if load.force != Vec3::ZERO {
                world.apply_force_at_point(load.body, load.force, load.point)?;
            }
            if load.moment != Vec3::ZERO {
                world.apply_torque(load.body, load.moment)?;
            }
        }
        Ok(())
    }
}

fn add_load<P: WorldPos3>(loads: &mut Vec<BodyLoad<P>>, body: BodyId, point: P, force: Vec3) {
    if let Some(load) = loads.iter_mut().find(|load| load.body == body) {
        load.force += force;
        load.moment += point.sub_to_f32(load.point).cross(force);
    } else {
        loads.push(BodyLoad {
            body,
            point,
            force,
            moment: Vec3::ZERO,
        });
    }
}

fn check_mobility<P: WorldPos3>(world: &World3dCore<P>, chassis: BodyId, position: P) -> Result {
    require(
        world.body_type(chassis) == Some(BodyType::Dynamic)
            && world.is_body_enabled(chassis) == Some(true),
    )?;
    let locks = world
        .body_locked_axes(chassis)
        .ok_or(PhysicsError::InvalidHandle)?;
    for axis in [Vec3::X, Vec3::Y, Vec3::Z] {
        if world.try_inverse_mass_at_point(chassis, position, axis)? > 0.0 {
            return Ok(());
        }
    }
    // At the COM only translation contributes. Test a lever arm about each
    // unlocked rotation axis as well, including for a translation-locked hull.
    for (lock, arm, direction) in [
        (LockedAxes3d::LOCK_ANG_X, Vec3::Y, Vec3::Z),
        (LockedAxes3d::LOCK_ANG_Y, Vec3::Z, Vec3::X),
        (LockedAxes3d::LOCK_ANG_Z, Vec3::X, Vec3::Y),
    ] {
        if locks.0 & lock.0 == 0
            && world.try_inverse_mass_at_point(chassis, position.add_f32(arm), direction)? > 0.0
        {
            return Ok(());
        }
    }
    Err(PhysicsError::InvalidParameter)
}

// Keep the public tick and rollback contracts identical for both specializations.
macro_rules! controller_api {
    ($controller:ident, $desc:ident, $input:ident, $state:ident, $variant:ident) => {
        /// An allocation-free controller checkpoint. Restore the matching host
        /// body and pending loads separately, or use a world snapshot for both.
        #[derive(Clone, Debug, PartialEq)]
        pub struct $state<P = Vec3> {
            config: [u8; 32],
            frame: Frame<P>,
        }

        impl<P: WorldPos3 + 'static> $controller<P> {
            /// Validates and registers this controller with a world-unique ID.
            /// Register before taking snapshots and keep the controller with this world.
            pub fn register(
                world: &mut World3dCore<P>,
                extension_id: u32,
                chassis: BodyId,
                desc: $desc,
            ) -> Result<Self> {
                let _fp = DeterministicFpGuard::enter();
                let wheels = desc.vehicle()?;
                let vehicle = VehicleController3d::build(
                    world,
                    extension_id,
                    chassis,
                    wheels,
                    Drive::$variant(&desc, $input::default()),
                )?;
                Ok(Self { vehicle, desc })
            }

            /// Equivalent to [Self::register], including rollback registration.
            pub fn try_new(
                world: &mut World3dCore<P>,
                extension_id: u32,
                chassis: BodyId,
                desc: $desc,
            ) -> Result<Self> {
                Self::register(world, extension_id, chassis, desc)
            }

            /// Dynamic body receiving the wheel loads.
            pub fn chassis(&self) -> BodyId {
                self.vehicle.chassis()
            }

            /// Validated settings, immutable for the lifetime of the controller.
            pub fn descriptor(&self) -> &$desc {
                &self.desc
            }

            /// Last probe and tire sample at the given descriptor index.
            pub fn wheel_state(&self, index: usize) -> Result<WheelState3d<P>> {
                self.vehicle.wheel_state(index)
            }

            /// Evaluates the wheel mesh at the current chassis pose, including after a shared tick.
            pub fn wheel_transform(
                &self,
                world: &World3dCore<P>,
                index: usize,
            ) -> Result<BodyPose3d<P>> {
                self.vehicle.wheel_transform(world, index)
            }

            /// Reconcile the chassis and wheels while retaining controller history.
            pub fn reconcile_state(
                &mut self,
                world: &mut World3dCore<P>,
                pose: BodyPose3d<P>,
                lin_vel: Vec3,
                ang_vel: Vec3,
                wheels: &[crate::WheelCorrection3d],
                policy: baryx_3d::ReconcilePolicy,
            ) -> Result<baryx_3d::ReconcileOutcome> {
                self.vehicle
                    .reconcile_state(world, pose, lin_vel, ang_vel, wheels, policy)
            }

            /// Manually rebase cached positions when moving bodies individually.
            /// A world origin shift already does this through the registered extension.
            pub fn shift_origin(&self, delta: P) -> Result {
                self.vehicle.shift_origin(delta)
            }

            /// Saves input, wheel samples, control history and duplicate-tick protection.
            pub fn capture_state(&self) -> Result<$state<P>> {
                Ok($state {
                    config: self.vehicle.shared.config,
                    frame: self.vehicle.shared.load()?,
                })
            }

            /// Restores a checkpoint for this chassis and configuration.
            pub fn restore_state(&mut self, state: &$state<P>) -> Result {
                require(state.config == self.vehicle.shared.config)?;
                self.vehicle.shared.store(&state.frame);
                Ok(())
            }

            /// Validates and stores a command for [Self::prepare_stored] or [Self::step_stored].
            pub fn set_input(&mut self, value: $input) -> Result {
                let _fp = DeterministicFpGuard::enter();
                value.validate()?;
                let mut frame = self.vehicle.shared.load()?;
                let Controls::$variant(input, ..) = &mut frame.controls else {
                    return Err(PhysicsError::InvalidParameter);
                };
                *input = value;
                self.vehicle.shared.store(&frame);
                Ok(())
            }

            /// Returns the stored command, including changes made by a successful tick or rollback.
            pub fn input(&self) -> Result<$input> {
                let Controls::$variant(input, ..) = self.vehicle.shared.load()?.controls else {
                    return Err(PhysicsError::InvalidParameter);
                };
                Ok(input)
            }

            /// Queues loads with the stored command without advancing the world.
            pub fn prepare_stored(&mut self, world: &mut World3dCore<P>, dt: f32) -> Result {
                self.prepare_step(world, dt, self.input()?)
            }

            /// Advances one tick using the stored command.
            pub fn step_stored(&mut self, world: &mut World3dCore<P>, dt: f32) -> Result {
                self.step(world, dt, self.input()?)
            }

            /// Queues loads once per controller before a single shared world step of duration `dt`.
            /// Wheel samples describe the pre-integration pose.
            pub fn prepare_step(
                &mut self,
                world: &mut World3dCore<P>,
                dt: f32,
                input: $input,
            ) -> Result {
                self.vehicle
                    .advance(world, dt, Drive::$variant(&self.desc, input), None)
            }

            /// Prepares this controller and steps the world. A failed tick restores both.
            pub fn step(&mut self, world: &mut World3dCore<P>, dt: f32, input: $input) -> Result {
                self.step_with_scheduler(world, dt, input, &baryx_3d::InlineScheduler)
            }

            /// Like [Self::step], using the supplied world scheduler.
            pub fn step_with_scheduler(
                &mut self,
                world: &mut World3dCore<P>,
                dt: f32,
                input: $input,
                scheduler: &dyn baryx_3d::TaskScheduler,
            ) -> Result {
                self.vehicle.advance(
                    world,
                    dt,
                    Drive::$variant(&self.desc, input),
                    Some(scheduler),
                )
            }
        }
    };
}
pub(crate) use controller_api;
