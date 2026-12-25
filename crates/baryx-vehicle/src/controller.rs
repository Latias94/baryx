use alloc::{boxed::Box, sync::Arc, vec::Vec};

use baryx_3d::{
    BodyId, BodyPose3d, BodyType, CoreCheckpoint3d, InlineScheduler, LockedAxes3d, PhysicsError,
    QueryFilter3d, ShapeCastScratch3d, TaskScheduler, Vec3, World3dCore, WorldPos3,
};
use baryx_foundation::{
    fp_guard::DeterministicFpGuard,
    math::{abs_f32, atan2, clamp_f32, flush_subnormal_f32, max_f32, max_zero_f32},
};

use crate::{
    DrivetrainState, MotorcycleDesc3d, MotorcycleInput3d, Result, TrackedVehicleDesc3d,
    TrackedVehicleInput3d, VehicleDesc3d, VehicleInput, WheelState3d,
    constraint::Binding,
    drivetrain::{self, Drivetrain},
    finite,
    mobility::Mobility,
    patch::{self, Probe, ProbeContext},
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

/// In-solver vehicle constraint and rollback state for one dynamic chassis.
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
    desc: Arc<VehicleDesc3d>,
    binding: Binding<P>,
    pub(crate) shared: Arc<SharedState<P>>,
    drivetrain: Drivetrain,
    contacts: ContactScratch,
    checkpoint: CoreCheckpoint3d<P>,
}

#[derive(Clone, Copy)]
pub(crate) enum Drive<'a> {
    Car(VehicleInput),
    Motorcycle(&'a MotorcycleDesc3d, MotorcycleInput3d),
    Tracked(&'a TrackedVehicleDesc3d, TrackedVehicleInput3d),
}

struct ContactScratch {
    probes: Vec<Probe>,
    sweep: ShapeCastScratch3d,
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
        let (controls, drivetrain, tracks_mode, fingerprint) = match drive {
            Drive::Car(_) => (
                Controls::Car,
                Drivetrain::new(&desc),
                false,
                desc.fingerprint(chassis)?,
            ),
            Drive::Motorcycle(bike, input) => (
                Controls::Motorcycle(input, Default::default()),
                Drivetrain::new(&desc),
                false,
                bike.fingerprint(&desc, chassis)?,
            ),
            Drive::Tracked(tracks, input) => (
                Controls::Tracked(input),
                Drivetrain::tracks(&desc, tracks.roadwheels_per_side)?,
                true,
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
            .map(Probe::new)
            .collect::<Result<Vec<_>>>()?;
        let contacts = ContactScratch {
            probes,
            sweep: ShapeCastScratch3d::default(),
        };
        let desc = Arc::new(desc);
        let binding = Binding {
            shared: shared.clone(),
            desc: desc.clone(),
            chassis,
            drive: drivetrain,
            tracks: tracks_mode,
        };
        let mut checkpoint = CoreCheckpoint3d::default();
        world.try_core_transaction(&mut checkpoint, |world| {
            binding.install(world)?;
            world.register_extension(Box::new(VehicleExtension(shared.clone())))
        })?;
        Ok(Self {
            chassis,
            desc,
            binding,
            shared,
            drivetrain,
            contacts,
            checkpoint,
        })
    }
    /// Bind the controller to a local BARYXWLD registry for encoding or decoding.
    pub fn register_codec(&self, registry: &mut baryx_3d::CustomConstraintRegistry3d) -> Result {
        self.binding.register(registry)
    }
    /// Exclude up to four additional bodies from all wheel queries.
    pub fn set_excluded_bodies(&mut self, ids: &[BodyId]) -> Result {
        let mut frame = self.shared.load()?;
        frame.excluded = QueryFilter3d::ALL.exclude_bodies(ids)?.excluded_bodies;
        self.shared.store(&frame);
        Ok(())
    }
    /// Manual clutch pedal, from engaged (zero) to disconnected (one).
    pub fn set_clutch(&mut self, pedal: f32) -> Result {
        require((0.0..=1.).contains(&pedal))?;
        let mut frame = self.shared.load()?;
        frame.setup.clutch = pedal;
        self.shared.store(&frame);
        Ok(())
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
            for (k, bank) in wheels.chunks_exact(side).enumerate() {
                let speed = bank[0].angular_velocity * self.desc.wheels[k * side].radius;
                finite(speed.is_finite())?;
                for (j, sample) in bank.iter().enumerate() {
                    let v = sample.angular_velocity * self.desc.wheels[k * side + j].radius;
                    require(abs_f32(v - speed) <= 4. * f32::EPSILON * max_f32(1., abs_f32(speed)))?;
                }
                if k == 0 {
                    frame.setup.belt_left = speed;
                } else {
                    frame.setup.belt_right = speed;
                }
            }
        }
        for d in &self.desc.differentials {
            if d.kind == crate::DifferentialKind::Locked {
                require(wheels[d.left].angular_velocity == wheels[d.right].angular_velocity)?;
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
            require(
                sample.compression >= 0. && sample.compression <= crate::state::MAX_COMPRESSION,
            )?;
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
    /// Preparation reports elastic preload. The world publishes solved loads
    /// after coupling the rows with contacts and joints on every substep.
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

    /// Run a single world tick with stack-borrowed control callbacks.
    /// Pre-step edits the command before validation. Post-collision receives
    /// the probes and per-wheel longitudinal/lateral grip multipliers initially
    /// set to one. Multipliers must be finite and nonnegative. Post-step reads
    /// solved samples on success. Replay the same callbacks after rollback.
    pub fn step_with_hooks(
        &mut self,
        world: &mut World3dCore<P>,
        dt: f32,
        mut input: VehicleInput,
        pre_step: impl FnOnce(&mut VehicleInput),
        post_collide: impl FnOnce(&[WheelState3d<P>], &mut [[f32; 2]]),
        post_step: impl FnOnce(&[WheelState3d<P>]),
    ) -> Result {
        let _fp = DeterministicFpGuard::enter();
        pre_step(&mut input);
        self.advance_with_hooks(
            world,
            dt,
            Drive::Car(input),
            Some(&baryx_3d::InlineScheduler),
            post_collide,
            post_step,
        )
    }

    pub(crate) fn advance(
        &mut self,
        world: &mut World3dCore<P>,
        dt: f32,
        drive: Drive<'_>,
        scheduler: Option<&dyn TaskScheduler>,
    ) -> Result {
        self.advance_with_hooks(world, dt, drive, scheduler, |_, _| {}, |_| {})
    }

    pub(crate) fn advance_with_hooks(
        &mut self,
        world: &mut World3dCore<P>,
        dt: f32,
        drive: Drive<'_>,
        scheduler: Option<&dyn TaskScheduler>,
        post_collide: impl FnOnce(&[WheelState3d<P>], &mut [[f32; 2]]),
        post_step: impl FnOnce(&[WheelState3d<P>]),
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

        let desc = &self.desc;
        let (mass, com) = Mobility::sample(world, self.chassis, pose.p)?;
        let gravity = world.gravity()
            * world
                .body_gravity_scale(self.chassis)
                .ok_or(PhysicsError::InvalidHandle)?;
        let g = desc.gravity_override.unwrap_or(gravity);
        let vertical = if g.length_squared() > 1e-12 {
            -g.normalize_or_zero()
        } else {
            Vec3::Y
        };
        frame.setup.gravity_delta = g - gravity;
        frame.setup.dt = dt;
        frame.setup.chassis = mass;
        frame.setup.push_limit = world.config().max_contact_push_speed;
        if let Some(angle) = desc.max_pitch_roll_angle {
            let up = pose.q.rotate(Vec3::Y);
            let cross = up.cross(vertical);
            let excess = atan2(cross.length(), up.dot(vertical)) - angle;
            frame.setup.cone_axis = if excess > 0. {
                if cross == Vec3::ZERO {
                    pose.q.rotate(Vec3::X)
                } else {
                    cross.normalize_or_zero()
                }
            } else {
                Vec3::ZERO
            };
            frame.setup.cone_error = max_zero_f32(excess);
        }
        let (grip, active) = match drive {
            Drive::Car(mut input) => {
                if desc.transmission.auto_reverse && input.gear.is_none() && input.throttle != 0. {
                    input.gear = Some(if input.throttle < 0. {
                        crate::Gear::Reverse
                    } else {
                        crate::Gear::Forward(1)
                    });
                    input.throttle = abs_f32(input.throttle);
                }
                drivetrain::advance(desc, &mut frame, input, dt, &mut self.drivetrain)?;
                for (&d, w) in desc.wheels.iter().zip(&mut frame.wheels) {
                    w.steer_angle = patch::steer(d, desc.steering, input.steer);
                }
                ([1., 1.], input.throttle > 0. || frame.shift_time > 0.)
            }
            Drive::Motorcycle(bike, input) => {
                bike.drive(&mut self.drivetrain, &mut frame, input, dt)?;
                bike.balance(world, self.chassis, pose, &mut frame, dt)?;
                ([1., 1.], input.throttle > 0.)
            }
            Drive::Tracked(tracks, input) => {
                tracks.drive(&mut self.drivetrain, &mut frame, input, dt)?;
                let turn = abs_f32(input.left_drive - input.right_drive);
                let lateral = tracks.lateral_grip / (1. + 0.18 * turn * turn);
                (
                    [tracks.longitudinal_grip, lateral],
                    input.left_drive != 0. || input.right_drive != 0.,
                )
            }
        };
        frame.setup.drive_active = active as u8 as f32;
        let result = world.try_core_transaction(&mut self.checkpoint, |world| {
            world.commit_static_chunks()?;
            let query = world.sync_queries()?;
            let mut context = ProbeContext {
                world: &query,
                chassis: self.chassis,
                pose,
                dt,
                vertical,
                com,
                grip,
                min_dot: desc.min_support_dot,
                predict: false,
                filter: QueryFilter3d {
                    collision: desc.probe_filter,
                    sensor_mode: baryx_core::SensorMode::Exclude,
                    exclude_body: Some(self.chassis),
                    excluded_bodies: frame.excluded,
                    ..QueryFilter3d::ALL
                },
            };
            let mut wake = active;
            for (i, (&d, probe)) in desc.wheels.iter().zip(&self.contacts.probes).enumerate() {
                context.predict = !(tick
                    .wrapping_add(u64::from(self.chassis.index))
                    .wrapping_add(i as u64))
                .is_multiple_of(1 + u64::from(desc.probe_skip_ticks));
                let w = &mut frame.wheels[i];
                let mut c = probe.sample(&context, d, w, &mut self.contacts.sweep)?;
                let axis = self.drivetrain.wheel(i);
                c.brake = axis.limit;
                c.brake_used = axis.impulse;
                wake |= w.contact_body != previous.wheels[i].contact_body
                    || c.prescribed != Vec3::ZERO
                    || abs_f32(previous.wheels[i].compression - w.compression) > 0.001;
                frame.corners[i] = c;
                w.world_wheel_transform = patch::mesh_pose(pose, d, w)?;
                w.suspension_force = max_zero_f32(c.load);
            }
            for bar in &desc.anti_roll_bars {
                let (l, r) = (bar.left, bar.right);
                if frame.wheels[l].grounded && frame.wheels[r].grounded {
                    let delta = clamp_f32(
                        bar.stiffness
                            * (frame.corners[l].compression - frame.corners[r].compression),
                        -frame.wheels[l].suspension_force,
                        frame.wheels[r].suspension_force,
                    );
                    frame.wheels[l].suspension_force += delta;
                    frame.wheels[r].suspension_force -= delta;
                }
            }
            if let Drive::Motorcycle(bike, _) = drive {
                let supported = frame.wheels[..2].iter().all(|w| w.suspension_force > 0.);
                bike.filter(&mut frame, dt, supported);
            }
            let n = desc.wheels.len();
            let mut scales = [[1.; 2]; crate::desc::MAX_WHEELS];
            post_collide(&frame.wheels[..n], &mut scales[..n]);
            for (w, scale) in frame.wheels[..n].iter_mut().zip(scales) {
                for (grip, k) in w.grip.iter_mut().zip(scale) {
                    require(k >= 0.)?;
                    *grip *= k;
                    finite(grip.is_finite())?;
                }
            }
            frame.prepared_tick = Some(tick);
            if wake && world.is_body_awake(self.chassis) == Some(false) {
                world.wake_body(self.chassis)?;
            }
            self.shared.store(&frame);
            if let Some(scheduler) = scheduler {
                world.step_with_scheduler(dt, scheduler)?;
                frame = self.shared.load()?;
                let final_pose = world
                    .body_transform(self.chassis)
                    .ok_or(PhysicsError::InvalidHandle)?;
                for (&d, w) in desc.wheels.iter().zip(&mut frame.wheels) {
                    w.world_wheel_transform = patch::mesh_pose(final_pose, d, w)?;
                }
                self.shared.store(&frame);
                post_step(&frame.wheels[..n]);
            }
            Ok(())
        });
        if result.is_err() {
            self.shared.store(&previous);
        }
        result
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

            /// Bind this controller to a local BARYXWLD codec registry.
            pub fn register_codec(&self, r: &mut baryx_3d::CustomConstraintRegistry3d) -> Result {
                self.vehicle.register_codec(r)
            }
            /// Exclude up to four additional bodies from wheel queries.
            pub fn set_excluded_bodies(&mut self, ids: &[BodyId]) -> Result {
                self.vehicle.set_excluded_bodies(ids)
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

            /// Run a single world tick with stack-borrowed control callbacks.
            /// Pre-step edits the command before validation. Post-collision receives
            /// the probes and per-wheel longitudinal/lateral grip multipliers initially
            /// set to one. Multipliers must be finite and nonnegative. Post-step reads
            /// solved samples on success. Replay the same callbacks after rollback.
            pub fn step_with_hooks(
                &mut self,
                world: &mut World3dCore<P>,
                dt: f32,
                mut input: $input,
                pre_step: impl FnOnce(&mut $input),
                post_collide: impl FnOnce(&[WheelState3d<P>], &mut [[f32; 2]]),
                post_step: impl FnOnce(&[WheelState3d<P>]),
            ) -> Result {
                let _fp = DeterministicFpGuard::enter();
                pre_step(&mut input);
                self.vehicle.advance_with_hooks(
                    world,
                    dt,
                    Drive::$variant(&self.desc, input),
                    Some(&baryx_3d::InlineScheduler),
                    post_collide,
                    post_step,
                )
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
