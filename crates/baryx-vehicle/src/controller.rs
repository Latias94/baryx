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
    DrivetrainState, Result, VehicleDesc3d, VehicleInput, WheelState3d,
    drivetrain::{self, Drivetrain},
    finite,
    patch::{self, Patch, Probe, ProbeContext},
    require,
    state::{Frame, SharedState, VehicleExtension},
};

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
    shared: Arc<SharedState<P>>,
    drivetrain: Drivetrain,
    contacts: ContactScratch<P>,
    checkpoint: CoreCheckpoint3d<P>,
}

struct ContactScratch<P> {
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
        let _fp = DeterministicFpGuard::enter();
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
        let contacts = ContactScratch {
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
        let _fp = DeterministicFpGuard::enter();
        finite(dt.is_finite())?;
        require((1.0e-8..=1.0e3).contains(&dt))?;
        input.validate(&self.desc.transmission)?;
        let previous = self.shared.load()?;
        let mut frame = previous.clone();
        let tick = world.step_index();
        require(frame.prepared_tick != Some(tick))?;
        let pose = world
            .body_transform(self.chassis)
            .ok_or(PhysicsError::InvalidHandle)?;
        check_mobility(world, self.chassis, pose.p)?;

        drivetrain::advance(&self.desc, &mut frame, input, dt, &mut self.drivetrain)?;
        for (&desc, wheel) in self.desc.wheels.iter().zip(&mut frame.wheels) {
            wheel.steer_angle = patch::steer(desc, self.desc.steering, input.steer);
        }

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

        drivetrain::refresh_rpm(&self.desc, &mut frame)?;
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
                    )?;
                }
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
