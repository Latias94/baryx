use alloc::{boxed::Box, sync::Arc, vec::Vec};

use baryx_3d::{
    BodyId, BodyPose3d, BodyWrite3d, CommandBuffer3d, InlineScheduler, PhysicsError, QueryFilter3d,
    Snapshot, TaskScheduler, Vec3, World3dCore, WorldPos3,
};
use baryx_foundation::math::{
    abs_f32, atan2, clamp_f32, flush_subnormal_f32, max_zero_f32, sin_cos,
};

use crate::{
    DrivetrainState, Result, VehicleDesc3d, VehicleInput, WheelState3d,
    drivetrain::{self, Drivetrain},
    finite,
    patch::{self, Patch, Probe},
    require,
    state::{Frame, SharedState, VehicleExtension},
};

const CONTACT_SWEEPS: usize = 24;

/// Pre-island wheel contact solver and rollback state for one dynamic chassis.
///
/// Use with the world passed to [Self::register]. The position type is inferred
/// from that world, including double-precision positions under `f64-world`.
/// Contact and tire rows are solved in descriptor order. Reaction loads act at
/// the same world-space point on the chassis and on its dynamic support.
///
/// Keep a controller alongside its world throughout rollback. Registration
/// changes the world's extension schema, so take ring snapshots after setup.
pub struct VehicleController3d<P: WorldPos3 = Vec3> {
    chassis: BodyId,
    desc: VehicleDesc3d,
    shared: Arc<SharedState<P>>,
    drivetrain: Drivetrain,
    probes: Vec<Probe>,
    patches: Vec<Option<Patch<P>>>,
    velocities: Vec<(BodyId, Vec3, Vec3)>,
    commands: CommandBuffer3d<P>,
    checkpoint: Snapshot<P>,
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
        desc.validate()?;
        let pose = world
            .body_transform(chassis)
            .ok_or(PhysicsError::InvalidHandle)?;
        check_mobility(world, chassis, pose.p)?;
        let fingerprint = desc.fingerprint(chassis)?;
        let shared = Arc::new(SharedState::new(
            extension_id,
            fingerprint,
            desc.transmission.forward_ratios.len(),
            desc.wheels.len(),
        ));
        let mut frame = Frame::new(desc.engine.idle_rpm);
        for (state, &wheel) in frame.wheels.iter_mut().zip(&desc.wheels) {
            state.suspension_length = wheel.suspension.max_length;
            state.world_wheel_transform = patch::mesh_pose(pose, wheel, state)?;
        }
        shared.store(&frame);
        let drivetrain = Drivetrain::new(&desc);
        let probes = desc
            .wheels
            .iter()
            .copied()
            .enumerate()
            .map(|(index, wheel)| Probe::new(wheel, drivetrain.wheel(index).inertia))
            .collect::<Result<Vec<_>>>()?;
        let patches = Vec::with_capacity(desc.wheels.len());
        let velocities = Vec::with_capacity(desc.wheels.len() + 1);
        let commands = CommandBuffer3d::new(world.step_index(), 0, u64::from(extension_id));
        world.register_extension(Box::new(VehicleExtension(Arc::clone(&shared))))?;
        Ok(Self {
            chassis,
            desc,
            shared,
            drivetrain,
            probes,
            patches,
            velocities,
            commands,
            checkpoint: Snapshot::default(),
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

    /// Last engine speed and gear, including state restored by rollback.
    pub fn drivetrain_state(&self) -> Result<DrivetrainState> {
        self.shared.drivetrain()
    }

    /// Evaluates the wheel mesh pose at the world's latest chassis pose, using
    /// the stored suspension length and spin. Useful after advancing a world
    /// separately from [Self::prepare_step].
    pub fn wheel_transform(&self, world: &World3dCore<P>, index: usize) -> Result<BodyPose3d<P>> {
        let wheel = self.wheel_state(index)?;
        let pose = world
            .body_transform(self.chassis)
            .ok_or(PhysicsError::InvalidHandle)?;
        patch::mesh_pose(pose, self.desc.wheels[index], &wheel)
    }

    /// Rebases cached world witnesses and mesh poses by subtracting the origin
    /// delta. Call this when rebasing bodies through the public pose API.
    pub fn shift_origin(&self, delta: Vec3) -> Result {
        self.shared.shift_origin(delta)
    }

    /// Publishes queries, probes the wheels, and queues equal-and-opposite
    /// loads for one fixed world tick. Call once per controller per tick and
    /// use the same duration when advancing the world. Telemetry records the
    /// pre-integration mesh pose. Use [Self::wheel_transform] for the live pose.
    ///
    /// The predictive solve includes chassis gravity. Rigid-body contacts,
    /// joints and externally queued loads act during the host solver step.
    pub fn prepare_step(
        &mut self,
        world: &mut World3dCore<P>,
        dt: f32,
        input: VehicleInput,
    ) -> Result {
        self.advance(world, dt, input, None)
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
        self.advance(world, dt, input, Some(scheduler))
    }

    fn advance(
        &mut self,
        world: &mut World3dCore<P>,
        dt: f32,
        input: VehicleInput,
        scheduler: Option<&dyn TaskScheduler>,
    ) -> Result {
        finite(dt.is_finite())?;
        require((1.0e-8..=1.0e3).contains(&dt))?;
        input.validate(&self.desc.transmission)?;
        let mut frame = self.shared.load()?;
        let tick = world.step_index();
        require(frame.prepared_tick != Some(tick))?;
        let pose = world
            .body_transform(self.chassis)
            .ok_or(PhysicsError::InvalidHandle)?;
        check_mobility(world, self.chassis, pose.p)?;

        world.capture_snapshot(&mut self.checkpoint);
        let run = (|| {
            self.prepare(world, pose, &mut frame, dt, input)?;
            if let Some(scheduler) = scheduler {
                world.step_with_scheduler(dt, scheduler)?;
            }
            let final_pose = world
                .body_transform(self.chassis)
                .ok_or(PhysicsError::InvalidHandle)?;
            for (&desc, wheel) in self.desc.wheels.iter().zip(&mut frame.wheels) {
                wheel.world_wheel_transform = patch::mesh_pose(final_pose, desc, wheel)?;
            }
            Ok(())
        })();
        if let Err(error) = run {
            world.restore_snapshot(&self.checkpoint)?;
            return Err(error);
        }
        frame.prepared_tick = Some(tick);
        self.shared.store(&frame);
        Ok(())
    }

    fn prepare(
        &mut self,
        world: &mut World3dCore<P>,
        pose: BodyPose3d<P>,
        frame: &mut Frame<P>,
        dt: f32,
        input: VehicleInput,
    ) -> Result {
        drivetrain::advance(&self.desc, frame, input, dt, &mut self.drivetrain)?;
        world.commit_static_chunks()?;
        let query = world.sync_queries()?;
        let filter = QueryFilter3d {
            collision: self.desc.probe_filter,
            exclude_sensors: true,
            exclude_body: Some(self.chassis),
            ..QueryFilter3d::ALL
        };
        self.patches.clear();
        for ((probe, &desc), wheel) in self
            .probes
            .iter()
            .zip(&self.desc.wheels)
            .zip(&mut frame.wheels)
        {
            wheel.steer_angle = patch::steer(desc, self.desc.steering, input.steer);
            self.patches
                .push(probe.sample(&query, self.chassis, pose, desc, filter, wheel)?);
        }
        self.transfer_loads(frame)?;
        if self.patches.iter().any(Option::is_some) {
            self.solve_contacts(world, frame, dt)?;
        }
        drivetrain::refresh_rpm(&self.desc, frame)?;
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
        Ok(())
    }

    fn transfer_loads(&mut self, frame: &Frame<P>) -> Result {
        for bar in &self.desc.anti_roll_bars {
            let [left, right] = self
                .patches
                .get_disjoint_mut([bar.left, bar.right])
                .map_err(|_| PhysicsError::InvalidParameter)?;
            if let (Some(left), Some(right)) = (left, right) {
                let difference =
                    frame.wheels[bar.left].compression - frame.wheels[bar.right].compression;
                let transfer = clamp_f32(
                    bar.stiffness * difference,
                    -max_zero_f32(left.load),
                    max_zero_f32(right.load),
                );
                left.load += transfer;
                right.load -= transfer;
                finite(left.load.is_finite() && right.load.is_finite())?;
            }
        }
        Ok(())
    }

    fn solve_contacts(
        &mut self,
        world: &mut World3dCore<P>,
        frame: &mut Frame<P>,
        dt: f32,
    ) -> Result {
        let chassis = self.chassis;
        let (linear, angular) = world
            .body_velocity(chassis)
            .ok_or(PhysicsError::InvalidHandle)?;
        self.velocities.clear();
        self.velocities.push((chassis, linear, angular));
        for patch in self
            .patches
            .iter()
            .flatten()
            .filter(|patch| patch.dynamic_ground)
        {
            if !self.velocities.iter().any(|&(id, _, _)| id == patch.body) {
                let (linear, angular) = world
                    .body_velocity(patch.body)
                    .ok_or(PhysicsError::InvalidHandle)?;
                self.velocities.push((patch.body, linear, angular));
            }
        }

        // The point impulse API already knows the full inertia, locks and COM
        // of each body. Use it for the temporary end-of-tick velocities so
        // each row observes all previous wheels on the same chassis or ground.
        let predicted = linear + world.gravity() * (self.desc.gravity_scale * dt);
        self.commands.clear(world.step_index());
        self.commands
            .push(chassis, BodyWrite3d::Velocity(predicted, angular));
        for &(body, _, _) in &self.velocities[1..] {
            self.commands.push(body, BodyWrite3d::Wake);
        }
        world.apply_batch_ordered(core::slice::from_mut(&mut self.commands))?;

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
                        self.desc.wheels[index],
                        self.drivetrain.wheel_mut(index),
                    )?;
                }
            }
        }
        for (index, patch) in self.patches.iter().enumerate() {
            let wheel = &mut frame.wheels[index];
            wheel.angular_velocity = self.drivetrain.wheel(index).angular_velocity;
            if let Some(patch) = patch {
                patch.finish(world, chassis, self.desc.wheels[index], wheel, dt)?;
            }
        }

        // Restore velocities before submitting loads. The world integrates
        // the constant force across its substeps together with gravity. A
        // single up-front impulse would move even a car parked on a grade.
        for &(body, linear, angular) in &self.velocities {
            self.commands
                .push(body, BodyWrite3d::Velocity(linear, angular));
        }
        world.apply_batch_ordered(core::slice::from_mut(&mut self.commands))?;
        for (patch, wheel) in self.patches.iter().zip(&frame.wheels) {
            if let Some(patch) = patch {
                patch.submit(world, chassis, wheel)?;
            }
        }
        Ok(())
    }
}

fn check_mobility<P: WorldPos3>(world: &World3dCore<P>, chassis: BodyId, position: P) -> Result {
    for axis in [Vec3::X, Vec3::Y, Vec3::Z] {
        if world.try_inverse_mass_at_point(chassis, position, axis)? > 0.0 {
            return Ok(());
        }
    }
    Err(PhysicsError::InvalidParameter)
}
