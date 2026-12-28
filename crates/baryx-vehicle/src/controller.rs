use alloc::{boxed::Box, sync::Arc, vec::Vec};

use baryx_3d::{
    BodyId, BodyPose3d, BodyType, CoreCheckpoint3d, InlineScheduler, PhysicsError, QueryFilter3d,
    ShapeCastScratch3d, TaskScheduler, UserConstraint3d, Vec3, World3dCore, WorldPos3,
};
use baryx_foundation::{
    fp_guard::DeterministicFpGuard,
    math::{Vec2, abs_f32, atan2, clamp_f32, flush_subnormal_f32, max_f32, max_zero_f32},
};

use crate::{
    DrivetrainState, FrictionCombiner, MotorcycleDesc3d, MotorcycleInput3d, Result,
    TireForceCallback, TireForceInput, TrackedVehicleDesc3d, TrackedVehicleInput3d, VehicleDesc3d,
    VehicleHookContext, VehicleInput, VehicleStepHooks, WheelState3d,
    constraint::{Binding, Kind, VehicleConstraint},
    desc::MAX_WHEELS,
    drivetrain::{self, Drivetrain, DrivetrainModulation},
    finite,
    mobility::Mobility,
    patch::{self, Probe, ProbeContext},
    require,
    state::{Controls, Frame},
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

/// Host callbacks supplied locally when joining a world. They are never serialized.
#[derive(Default)]
pub struct VehicleCallbacks3d<P: WorldPos3 = Vec3> {
    /// Override surface friction mixing.
    pub friction_combiner: Option<Arc<dyn FrictionCombiner>>,
    /// Override tire force limits.
    pub tire_force_callback: Option<Arc<dyn TireForceCallback>>,
    /// Hooks for the wheeled controller's staged step.
    pub step_hooks: Option<Box<dyn VehicleStepHooks<P> + Send + Sync>>,
}

/// In-solver vehicle constraint and rollback state for one dynamic chassis.
///
/// Use with the world passed to [Self::register]. The position type is inferred
/// from that world, including double-precision positions under `f64-world`.
/// Contact and tire rows are solved in descriptor order. Reaction loads act at
/// the same world-space point on the chassis and on its dynamic support.
///
/// Keep a controller alongside its world throughout rollback. Registration
/// adds a world constraint, so take ring snapshots after setup.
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
/// assert!(!car.wheel_state(&world, 0)?.grounded);
/// # Ok(()) }
/// ```
///
/// # Errors
///
/// Registration requires a movable dynamic chassis, valid axles and a solver order.
/// A duplicate preparation fails. A failed [Self::step] restores both loads and telemetry.
pub struct VehicleController3d<P: WorldPos3 = Vec3> {
    chassis: BodyId,
    desc: Arc<VehicleDesc3d>,
    pub(crate) config: [u8; 32],
    constraint_id: baryx_3d::UserConstraintId,
    contacts: ContactScratch,
    checkpoint: CoreCheckpoint3d<P>,
    friction_combiner: Option<Arc<dyn FrictionCombiner>>,
    tire_force_callback: Option<Arc<dyn TireForceCallback>>,
    step_hooks: Option<Box<dyn VehicleStepHooks<P> + Send + Sync>>,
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
impl ContactScratch {
    fn new(desc: &VehicleDesc3d) -> Result<Self> {
        let probes = desc
            .wheels
            .iter()
            .copied()
            .map(Probe::new)
            .collect::<Result<Vec<_>>>()?;
        Ok(Self {
            probes,
            sweep: ShapeCastScratch3d::default(),
        })
    }
}
impl<P: WorldPos3 + 'static> VehicleController3d<P> {
    /// Attach to a decoded wheeled vehicle using the receiving world's local handle.
    pub fn rebind(
        world: &World3dCore<P>,
        id: baryx_3d::UserConstraintId,
        callbacks: VehicleCallbacks3d<P>,
    ) -> Result<Self> {
        let binding = Self::binding(world, id)?;
        require(matches!(binding.kind, Kind::Car))?;
        Self::bind(id, binding, callbacks)
    }
    pub(crate) fn binding(
        world: &World3dCore<P>,
        id: baryx_3d::UserConstraintId,
    ) -> Result<&Binding> {
        world
            .user_constraint::<VehicleConstraint<P>>(id)
            .map(|c| &c.binding)
            .ok_or(PhysicsError::InvalidHandle)
    }
    pub(crate) fn bind(
        id: baryx_3d::UserConstraintId,
        binding: &Binding,
        callbacks: VehicleCallbacks3d<P>,
    ) -> Result<Self> {
        let _fp = DeterministicFpGuard::enter();
        Ok(Self {
            chassis: binding.chassis,
            desc: binding.desc.clone(),
            config: binding.config,
            constraint_id: id,
            contacts: ContactScratch::new(&binding.desc)?,
            checkpoint: CoreCheckpoint3d::default(),
            friction_combiner: callbacks.friction_combiner,
            tire_force_callback: callbacks.tire_force_callback,
            step_hooks: callbacks.step_hooks,
        })
    }
    /// Local handle. Resolve its raw ordinal again after a binary import.
    pub fn constraint_id(&self) -> baryx_3d::UserConstraintId {
        self.constraint_id
    }
    pub(crate) fn frame<'a>(&self, world: &'a World3dCore<P>) -> Result<&'a Frame<P>> {
        load_constraint_frame(world, self.constraint_id)
    }
    pub(crate) fn store_frame(&self, world: &mut World3dCore<P>, frame: &Frame<P>) -> Result {
        store_constraint_frame(world, self.constraint_id, frame)
    }
    /// Validates the descriptor and registers a constraint at the
    /// specified solver order. The chassis must have a movable degree
    /// of freedom. Its collision geometry can be a compound with an offset COM.
    pub fn register(
        world: &mut World3dCore<P>,
        block_order: u32,
        chassis: BodyId,
        desc: VehicleDesc3d,
    ) -> Result<Self> {
        Self::build(
            world,
            block_order,
            chassis,
            desc,
            Drive::Car(VehicleInput::default()),
        )
    }

    pub(crate) fn build(
        world: &mut World3dCore<P>,
        block_order: u32,
        chassis: BodyId,
        desc: VehicleDesc3d,
        drive: Drive<'_>,
    ) -> Result<Self> {
        let _fp = DeterministicFpGuard::enter();
        let pose = world
            .body_transform(chassis)
            .ok_or(PhysicsError::InvalidHandle)?;
        let _ = check_mobility(world, chassis, pose.p)?;
        let (kind, controls) = match drive {
            Drive::Car(_) => (Kind::Car, Controls::Car),
            Drive::Motorcycle(bike, input) => (
                Kind::Motorcycle(Arc::new(*bike)),
                Controls::Motorcycle(input, Default::default()),
            ),
            Drive::Tracked(tracks, input) => {
                (Kind::Tracked(Arc::new(*tracks)), Controls::Tracked(input))
            }
        };
        let (binding, drivetrain) = Binding::new(block_order, chassis, kind, desc)?;
        let desc = binding.desc.clone();
        let mut frame = Frame::new(desc.engine.idle_rpm);
        frame.controls = controls;
        for (state, &wheel) in frame.wheels.iter_mut().zip(&desc.wheels) {
            state.suspension_length = wheel.suspension.max_length;
            state.world_wheel_transform = patch::mesh_pose(pose, wheel, state)?;
        }
        let contacts = ContactScratch::new(&desc)?;
        let mut checkpoint = CoreCheckpoint3d::default();
        let constraint_id = world.try_core_transaction(&mut checkpoint, |world| {
            world.register_user_constraint(binding.block(frame, drivetrain))
        })?;
        Ok(Self {
            chassis,
            desc,
            config: binding.config,
            constraint_id,
            contacts,
            checkpoint,
            friction_combiner: None,
            tire_force_callback: None,
            step_hooks: None,
        })
    }
    /// Sets or clears a custom per-wheel surface friction combiner callback
    /// (analogous to Jolt `SetCombineFriction`).
    ///
    /// Pass `None` to restore the default geometric-mean combiner `sqrt(tire * road)`.
    pub fn set_friction_combiner(&mut self, combiner: Option<Arc<dyn FrictionCombiner>>) {
        self.friction_combiner = combiner;
    }

    /// Sets or clears a custom per-wheel tire force callback (Pacejka Magic Formula, drift
    /// curves, or arcade models, analogous to Jolt `SetTireMaxImpulseCallback`).
    ///
    /// Pass `None` to restore the built-in anisotropic brush tire model.
    pub fn set_tire_force_callback(&mut self, callback: Option<Arc<dyn TireForceCallback>>) {
        self.tire_force_callback = callback;
    }

    /// Sets or clears persistent three-stage [`VehicleStepHooks`] invoked automatically by
    /// [`Self::prepare_step`], [`Self::step`], and [`Self::step_with_scheduler`].
    pub fn set_step_hooks(&mut self, hooks: Option<Box<dyn VehicleStepHooks<P> + Send + Sync>>) {
        self.step_hooks = hooks;
    }
    /// Register the codec once per registry for all vehicles of this precision.
    pub fn register_codec(&self, registry: &mut baryx_3d::CustomConstraintRegistry3d) -> Result {
        registry.register(crate::VehicleCodec3d::<P>::default())
    }
    /// Exclude up to four additional bodies from all wheel queries.
    pub fn set_excluded_bodies(&mut self, world: &mut World3dCore<P>, ids: &[BodyId]) -> Result {
        let mut frame = self.frame(world)?.clone();
        frame.excluded = QueryFilter3d::ALL.exclude_bodies(ids)?.excluded_bodies;
        self.store_frame(world, &frame)
    }

    pub(crate) fn plan_excluded_with(
        &self,
        world: &World3dCore<P>,
        extra: BodyId,
    ) -> Result<[Option<BodyId>; 4]> {
        let frame = self.frame(world)?;
        let mut list = [BodyId::NULL; 4];
        let mut len = 0usize;
        for id in frame.excluded.into_iter().flatten() {
            if !id.is_null() && !list[..len].contains(&id) {
                list[len] = id;
                len += 1;
            }
        }
        if !extra.is_null() && extra != self.chassis && !list[..len].contains(&extra) {
            if len >= list.len() {
                return Err(PhysicsError::CapacityExceeded);
            }
            list[len] = extra;
            len += 1;
        }
        Ok(QueryFilter3d::ALL
            .exclude_bodies(&list[..len])?
            .excluded_bodies)
    }

    pub(crate) fn store_excluded_bodies(
        &mut self,
        world: &mut World3dCore<P>,
        excluded: [Option<BodyId>; 4],
    ) -> Result {
        let mut frame = self.frame(world)?.clone();
        frame.excluded = excluded;
        self.store_frame(world, &frame)
    }
    /// Manual clutch pedal, from engaged (zero) to disconnected (one).
    pub fn set_clutch(&mut self, world: &mut World3dCore<P>, pedal: f32) -> Result {
        require((0.0..=1.).contains(&pedal))?;
        let mut frame = self.frame(world)?.clone();
        frame.setup.clutch = pedal;
        self.store_frame(world, &frame)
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
    pub fn wheel_state(&self, world: &World3dCore<P>, index: usize) -> Result<WheelState3d<P>> {
        self.frame(world)?.wheels[..self.desc.wheels.len()]
            .get(index)
            .copied()
            .ok_or(PhysicsError::InvalidParameter)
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
        let mut frame = self.frame(world)?.clone();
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
        let _ = check_mobility(world, self.chassis, pose.p)?;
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
        VehicleConstraint::<P>::edit_state(world, self.constraint_id, false)?.frame = frame;
        Ok(if changed && result == ReconcileOutcome::Skipped {
            ReconcileOutcome::SoftReconciled
        } else {
            result
        })
    }

    /// Last engine speed and gear, including state restored by rollback.
    pub fn drivetrain_state(&self, world: &World3dCore<P>) -> Result<DrivetrainState> {
        Ok(self.frame(world)?.drivetrain)
    }

    /// Evaluates the wheel mesh pose at the world's latest chassis pose, using
    /// the stored suspension length and spin. Useful after advancing a world
    /// separately from [Self::prepare_step].
    pub fn wheel_transform(&self, world: &World3dCore<P>, index: usize) -> Result<BodyPose3d<P>> {
        let _fp = DeterministicFpGuard::enter();
        let wheel = self.wheel_state(world, index)?;
        let pose = world
            .body_transform(self.chassis)
            .ok_or(PhysicsError::InvalidHandle)?;
        patch::mesh_pose(pose, self.desc.wheels[index], &wheel)
    }

    /// Rebases cached world witnesses and mesh poses by subtracting the origin
    /// delta. Call once per vehicle after shifting the world origin.
    pub fn shift_origin(&self, world: &mut World3dCore<P>, delta: P) -> Result {
        let mut frame = self.frame(world)?.clone();
        let d = delta.to_dvec3();
        finite(d.is_finite())?;
        for wheel in &mut frame.wheels[..self.desc.wheels.len()] {
            if wheel.grounded {
                let p = wheel.contact_point.to_dvec3();
                wheel.contact_point =
                    P::from_dvec3(baryx_3d::DVec3::new(p.x - d.x, p.y - d.y, p.z - d.z));
                finite(wheel.contact_point.to_dvec3().is_finite())?;
            }
            let p = wheel.world_wheel_transform.p.to_dvec3();
            wheel.world_wheel_transform.p =
                P::from_dvec3(baryx_3d::DVec3::new(p.x - d.x, p.y - d.y, p.z - d.z));
            finite(wheel.world_wheel_transform.p.to_dvec3().is_finite())?;
        }
        VehicleConstraint::<P>::edit_state(world, self.constraint_id, false)?.frame = frame;
        Ok(())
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

    /// Prepares one tick while invoking three-stage [`VehicleStepHooks`] (`pre_step`,
    /// `post_collide`, and `post_step`) without heap allocations.
    ///
    /// `post_step` runs at the end of preparation (before the caller invokes `world.step(dt)`),
    /// matching Jolt's `OnStep` callback order so multi-vehicle loops can apply mid-air attitude
    /// torques or boost impulses prior to world integration.
    pub fn prepare_step_with_hooks(
        &mut self,
        world: &mut World3dCore<P>,
        dt: f32,
        input: VehicleInput,
        hooks: &mut impl VehicleStepHooks<P>,
    ) -> Result {
        self.advance_with_stage_hooks(world, dt, input, None, hooks)
    }

    /// Prepares this vehicle and advances the world by one fixed tick while invoking three-stage
    /// [`VehicleStepHooks`] (`pre_step`, `post_collide`, and post-integration `post_step`).
    pub fn step_with_stage_hooks(
        &mut self,
        world: &mut World3dCore<P>,
        dt: f32,
        input: VehicleInput,
        hooks: &mut impl VehicleStepHooks<P>,
    ) -> Result {
        self.step_with_stage_hooks_and_scheduler(world, dt, input, hooks, &InlineScheduler)
    }

    /// Like [`Self::step_with_stage_hooks`], using a caller-provided task scheduler.
    pub fn step_with_stage_hooks_and_scheduler(
        &mut self,
        world: &mut World3dCore<P>,
        dt: f32,
        input: VehicleInput,
        hooks: &mut impl VehicleStepHooks<P>,
        scheduler: &dyn TaskScheduler,
    ) -> Result {
        self.advance_with_stage_hooks(world, dt, input, Some(scheduler), hooks)
    }

    pub(crate) fn advance(
        &mut self,
        world: &mut World3dCore<P>,
        dt: f32,
        drive: Drive<'_>,
        scheduler: Option<&dyn TaskScheduler>,
    ) -> Result {
        if let Drive::Car(input) = drive
            && let Some(mut hooks) = self.step_hooks.take()
        {
            let result = self.advance_with_stage_hooks(world, dt, input, scheduler, &mut *hooks);
            self.step_hooks = Some(hooks);
            return result;
        }
        self.advance_with_hooks(world, dt, drive, scheduler, |_, _| {}, |_| {})
    }

    fn advance_with_stage_hooks(
        &mut self,
        world: &mut World3dCore<P>,
        dt: f32,
        mut input: VehicleInput,
        scheduler: Option<&dyn TaskScheduler>,
        hooks: &mut (impl VehicleStepHooks<P> + ?Sized),
    ) -> Result {
        let _fp = DeterministicFpGuard::enter();
        finite(dt.is_finite())?;
        require((1.0e-8..=1.0e3).contains(&dt))?;
        let previous = load_constraint_frame(world, self.constraint_id)?.clone();
        let mut frame = previous.clone();
        let mut drivetrain = load_constraint_drive(world, self.constraint_id)?;
        let tick = world.step_index();
        require(frame.prepared_tick != Some(tick))?;
        let pose = world
            .body_transform(self.chassis)
            .ok_or(PhysicsError::InvalidHandle)?;
        let (mass, com) = check_mobility(world, self.chassis, pose.p)?;
        let (lin_vel, ang_vel) = world
            .body_velocity(self.chassis)
            .ok_or(PhysicsError::InvalidHandle)?;

        let n = self.desc.wheels.len();
        let mut pre_drive_omega = [0.0f32; MAX_WHEELS];
        for (slot, w) in pre_drive_omega.iter_mut().zip(&previous.wheels[..n]) {
            *slot = w.angular_velocity;
        }
        let mut grip_scales = [[1.0f32; 2]; MAX_WHEELS];
        let mut brake_torque_scales = [1.0f32; MAX_WHEELS];
        let mut extra_brake_torques = [0.0f32; MAX_WHEELS];
        let mut drive_torque_scales = [1.0f32; MAX_WHEELS];

        input = input.canonical();
        // Stage 1: pre_step
        let pre_wrenches = {
            let mut ctx = VehicleHookContext {
                dt,
                chassis: self.chassis,
                chassis_pose: pose,
                chassis_linear_velocity: lin_vel,
                chassis_angular_velocity: ang_vel,
                descriptor: &self.desc,
                drivetrain: frame.drivetrain,
                input,
                wheels: &previous.wheels[..n],
                pre_drive_angular_velocities: &pre_drive_omega[..n],
                grip_scales: &mut grip_scales[..n],
                brake_torque_scales: &mut brake_torque_scales[..n],
                extra_brake_torques: &mut extra_brake_torques[..n],
                drive_torque_scales: &mut drive_torque_scales[..n],
                extra_force: Vec3::ZERO,
                extra_torque: Vec3::ZERO,
                extra_impulse: Vec3::ZERO,
                extra_angular_impulse: Vec3::ZERO,
            };
            hooks.pre_step(&mut ctx);
            input = ctx.input;
            Wrenches {
                force: ctx.extra_force,
                torque: ctx.extra_torque,
                impulse: ctx.extra_impulse,
                angular_impulse: ctx.extra_angular_impulse,
            }
        };
        pre_wrenches.validate()?;
        input = input.canonical();
        input.validate(&self.desc.transmission)?;

        let desc = &self.desc;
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

        let mut effective_input = input;
        if desc.transmission.auto_reverse
            && effective_input.gear.is_none()
            && effective_input.throttle != 0.
        {
            effective_input.gear = Some(if effective_input.throttle < 0. {
                crate::Gear::Reverse
            } else {
                crate::Gear::Forward(1)
            });
            effective_input.throttle = abs_f32(effective_input.throttle);
        }
        for (&d, w) in desc.wheels.iter().zip(&mut frame.wheels) {
            w.steer_angle = patch::steer(d, desc.steering, effective_input.steer);
        }
        let active = effective_input.throttle > 0.;

        let mut run_stage = |world: &mut World3dCore<P>,
                             drivetrain: &mut Drivetrain,
                             contacts: &mut ContactScratch,
                             friction_combiner: Option<&dyn FrictionCombiner>,
                             tire_force_callback: Option<&dyn TireForceCallback>|
         -> Result {
            let mut wake = active || pre_wrenches.is_nonzero();
            pre_wrenches.apply(world, self.chassis)?;
            world.commit_static_chunks()?;
            let query = world.sync_queries()?;
            let mut context = ProbeContext {
                world: &query,
                chassis: self.chassis,
                pose,
                dt,
                vertical,
                com,
                grip: [1.0, 1.0],
                has_gravity_override: desc.gravity_override.is_some_and(|g| g != Vec3::ZERO),
                min_dot: desc.min_support_dot,
                predict: false,
                wheel_index: 0,
                chassis_mobility: mass,
                surfaces: desc.surface_table.as_deref(),
                rubble_mass_ratio_threshold: desc.rubble_mass_ratio_threshold,
                friction_combiner,
                filter: QueryFilter3d {
                    collision: desc.probe_filter,
                    back_face_mode: desc.probe_back_face_mode,
                    sensor_mode: baryx_core::SensorMode::Exclude,
                    exclude_body: Some(self.chassis),
                    excluded_bodies: frame.excluded,
                    ..QueryFilter3d::ALL
                },
            };
            let mut patch_vels = [Vec2::ZERO; MAX_WHEELS];
            for (i, (&d, probe)) in desc.wheels.iter().zip(&contacts.probes).enumerate() {
                context.wheel_index = i;
                context.predict = !(tick
                    .wrapping_add(u64::from(self.chassis.index))
                    .wrapping_add(i as u64))
                .is_multiple_of(1 + u64::from(desc.probe_skip_ticks));
                let w = &mut frame.wheels[i];
                let hit = probe.locate(&context, d, w, &mut contacts.sweep)?;
                let (c, ext, patch_v) = Probe::sample(&context, d, w, hit)?;
                wake |= contact_requires_wake(context.world, &previous.wheels[i], w, &c);
                frame.corners[i] = c;
                frame.ext_corners[i] = ext;
                patch_vels[i] = patch_v;
                w.world_wheel_transform = patch::mesh_pose(pose, d, w)?;
                w.suspension_force = max_zero_f32(c.load);
            }
            advance_after_probes(
                desc,
                &mut frame,
                &previous,
                effective_input,
                drivetrain,
                &patch_vels,
                None,
            )?;
            wake |= frame.setup.drive_active > 0.;
            estimate_bar_loads(desc, &mut frame);

            // Use pre-drive wheel speeds for slip, retaining the trial spin for ABS prediction.
            let hook_wheels = contact_samples(desc, &frame, &previous, &patch_vels);
            grip_scales[..n].fill([1.0, 1.0]);
            brake_torque_scales[..n].fill(1.0);
            extra_brake_torques[..n].fill(0.0);
            drive_torque_scales[..n].fill(1.0);
            let (cur_v, cur_w) = world
                .body_velocity(self.chassis)
                .ok_or(PhysicsError::InvalidHandle)?;
            let collide_wrenches = {
                let mut ctx = VehicleHookContext {
                    dt,
                    chassis: self.chassis,
                    chassis_pose: pose,
                    chassis_linear_velocity: cur_v,
                    chassis_angular_velocity: cur_w,
                    descriptor: desc,
                    drivetrain: frame.drivetrain,
                    input,
                    wheels: &hook_wheels[..n],
                    pre_drive_angular_velocities: &pre_drive_omega[..n],
                    grip_scales: &mut grip_scales[..n],
                    brake_torque_scales: &mut brake_torque_scales[..n],
                    extra_brake_torques: &mut extra_brake_torques[..n],
                    drive_torque_scales: &mut drive_torque_scales[..n],
                    extra_force: Vec3::ZERO,
                    extra_torque: Vec3::ZERO,
                    extra_impulse: Vec3::ZERO,
                    extra_angular_impulse: Vec3::ZERO,
                };
                hooks.post_collide(&mut ctx);
                Wrenches {
                    force: ctx.extra_force,
                    torque: ctx.extra_torque,
                    impulse: ctx.extra_impulse,
                    angular_impulse: ctx.extra_angular_impulse,
                }
            };
            collide_wrenches.validate()?;
            for (w, scale) in frame.wheels[..n].iter_mut().zip(&grip_scales[..n]) {
                for (grip, &k) in w.grip.iter_mut().zip(scale) {
                    finite(k.is_finite())?;
                    require(k >= 0.0)?;
                    *grip *= k;
                    finite(grip.is_finite())?;
                }
            }
            let mut modulated = false;
            for i in 0..n {
                let bs = brake_torque_scales[i];
                let eb = extra_brake_torques[i];
                let ds = drive_torque_scales[i];
                finite(bs.is_finite() && eb.is_finite() && ds.is_finite())?;
                require(bs >= 0.0 && eb >= 0.0 && (0.0..=1.0).contains(&ds))?;
                modulated |= bs != 1.0 || eb != 0.0 || ds != 1.0;
                wake |= eb > 0.0;
            }
            if modulated {
                advance_after_probes(
                    desc,
                    &mut frame,
                    &previous,
                    effective_input,
                    drivetrain,
                    &patch_vels,
                    Some(DrivetrainModulation {
                        drive_scales: &drive_torque_scales[..n],
                        brake_scales: &brake_torque_scales[..n],
                        extra_brakes: &extra_brake_torques[..n],
                    }),
                )?;
                wake |= frame.setup.drive_active > 0.;
            }
            wake |= collide_wrenches.is_nonzero();
            collide_wrenches.apply(world, self.chassis)?;

            let chassis_impulsed = collide_wrenches.impulse != Vec3::ZERO
                || collide_wrenches.angular_impulse != Vec3::ZERO;
            if chassis_impulsed {
                for (i, (&d, w)) in desc.wheels.iter().zip(&frame.wheels[..n]).enumerate() {
                    if !w.grounded {
                        continue;
                    }
                    let c = &mut frame.corners[i];
                    let force_point = d
                        .force_point
                        .map_or(w.contact_point, |p| pose.p.add_f32(pose.q.rotate(p)));
                    let ground_v = patch::support_velocity(world, w, w.contact_point, dt)?;
                    let v = world.try_velocity_at_point(self.chassis, force_point)? - ground_v;
                    patch_vels[i] = Vec2::new(v.dot(c.forward), v.dot(c.right));
                    c.update_speed(d, w.angular_velocity, patch_vels[i])?;
                }
            }

            apply_tire_callback(
                tire_force_callback,
                desc,
                &mut frame,
                &previous,
                &patch_vels[..n],
                dt,
            )?;
            wake |= contact_controls_changed(&frame, &previous, n);
            let (loads, assist_wake) = compute_chassis_assists(
                world,
                self.chassis,
                pose,
                vertical,
                desc,
                &mut frame,
                input,
            )?;
            loads.apply(world, self.chassis)?;
            wake |= assist_wake;

            frame.prepared_tick = Some(tick);
            validate_frame_finiteness(&frame, n, dt)?;
            commit_prepared(
                world,
                self.constraint_id,
                self.chassis,
                &mut frame,
                desc,
                wake,
            )?;

            // A parked island skips the solver. Keep the fresh probes for a possible post-step wake.
            let parked = world.is_body_awake(self.chassis) == Some(false);
            let final_pose = if let Some(scheduler) = scheduler {
                world.step_with_scheduler(dt, scheduler)?;
                if parked && world.is_body_awake(self.chassis) == Some(false) {
                    world
                        .body_transform(self.chassis)
                        .ok_or(PhysicsError::InvalidHandle)?
                } else {
                    refresh_meshes(world, self.constraint_id, self.chassis, desc, &mut frame)?
                }
            } else {
                pose
            };
            let (fv, fw) = world
                .body_velocity(self.chassis)
                .ok_or(PhysicsError::InvalidHandle)?;
            let post_wrenches = {
                let mut ctx = VehicleHookContext {
                    dt,
                    chassis: self.chassis,
                    chassis_pose: final_pose,
                    chassis_linear_velocity: fv,
                    chassis_angular_velocity: fw,
                    descriptor: desc,
                    drivetrain: frame.drivetrain,
                    input,
                    wheels: &frame.wheels[..n],
                    pre_drive_angular_velocities: &pre_drive_omega[..n],
                    grip_scales: &mut grip_scales[..n],
                    brake_torque_scales: &mut brake_torque_scales[..n],
                    extra_brake_torques: &mut extra_brake_torques[..n],
                    drive_torque_scales: &mut drive_torque_scales[..n],
                    extra_force: Vec3::ZERO,
                    extra_torque: Vec3::ZERO,
                    extra_impulse: Vec3::ZERO,
                    extra_angular_impulse: Vec3::ZERO,
                };
                hooks.post_step(&mut ctx);
                Wrenches {
                    force: ctx.extra_force,
                    torque: ctx.extra_torque,
                    impulse: ctx.extra_impulse,
                    angular_impulse: ctx.extra_angular_impulse,
                }
            };
            post_wrenches.validate()?;
            if post_wrenches.is_nonzero() && world.is_body_awake(self.chassis) == Some(false) {
                // Publish the probes without applying a second set of link loads on a sleep transition.
                wake_supports(world, &frame, n)?;
                store_constraint_frame(world, self.constraint_id, &frame)?;
                world.wake_body(self.chassis)?;
            }
            post_wrenches.apply(world, self.chassis)?;
            Ok(())
        };

        world.try_core_transaction(&mut self.checkpoint, |world| {
            run_stage(
                world,
                &mut drivetrain,
                &mut self.contacts,
                self.friction_combiner.as_deref(),
                self.tire_force_callback.as_deref(),
            )
        })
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
        let drive = match drive {
            Drive::Car(i) => Drive::Car(i.canonical()),
            Drive::Motorcycle(d, i) => Drive::Motorcycle(d, i.canonical()),
            Drive::Tracked(d, i) => Drive::Tracked(d, i.canonical()),
        };
        match drive {
            Drive::Car(input) => input.validate(&self.desc.transmission)?,
            Drive::Motorcycle(_, input) => input.validate()?,
            Drive::Tracked(_, input) => input.validate()?,
        }
        let previous = load_constraint_frame(world, self.constraint_id)?.clone();
        let mut frame = previous.clone();
        let mut drivetrain = load_constraint_drive(world, self.constraint_id)?;
        let tick = world.step_index();
        require(frame.prepared_tick != Some(tick))?;
        let pose = world
            .body_transform(self.chassis)
            .ok_or(PhysicsError::InvalidHandle)?;
        let (mass, com) = check_mobility(world, self.chassis, pose.p)?;

        let desc = &self.desc;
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
        let mut car_input = None;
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
                car_input = Some(input);
                for (&d, w) in desc.wheels.iter().zip(&mut frame.wheels) {
                    w.steer_angle = patch::steer(d, desc.steering, input.steer);
                }
                ([1., 1.], input.throttle > 0.)
            }
            Drive::Motorcycle(bike, input) => {
                bike.drive(&mut drivetrain, &mut frame, input, dt)?;
                ([1., 1.], input.throttle > 0.)
            }
            Drive::Tracked(tracks, input) => {
                tracks.drive(&mut drivetrain, &mut frame, input, dt)?;
                let turn = abs_f32(input.left_drive - input.right_drive);
                let lateral = tracks.lateral_grip / (1. + 0.18 * turn * turn);
                (
                    [tracks.longitudinal_grip, lateral],
                    input.left_drive != 0. || input.right_drive != 0.,
                )
            }
        };
        frame.setup.drive_active = active as u8 as f32;
        let n = desc.wheels.len();

        // Helper closure performing all read-only wheel probes, hooks, callbacks,
        // chassis assist computation, and frame finiteness validation against a coherent
        // `QueryView3d` without mutating `world`.
        let probe_and_validate = |query: &World3dCore<P>,
                                  frame: &mut Frame<P>,
                                  contacts: &mut ContactScratch|
         -> Result<(ChassisAssistLoads<P>, bool)> {
            let mut context = ProbeContext {
                world: query,
                chassis: self.chassis,
                pose,
                dt,
                vertical,
                com,
                grip,
                has_gravity_override: desc.gravity_override.is_some_and(|g| g != Vec3::ZERO),
                min_dot: desc.min_support_dot,
                predict: false,
                wheel_index: 0,
                chassis_mobility: mass,
                surfaces: desc.surface_table.as_deref(),
                rubble_mass_ratio_threshold: desc.rubble_mass_ratio_threshold,
                friction_combiner: self.friction_combiner.as_deref(),
                filter: QueryFilter3d {
                    collision: desc.probe_filter,
                    back_face_mode: desc.probe_back_face_mode,
                    sensor_mode: baryx_core::SensorMode::Exclude,
                    exclude_body: Some(self.chassis),
                    excluded_bodies: frame.excluded,
                    ..QueryFilter3d::ALL
                },
            };
            let mut wake = active || frame.controls != previous.controls;
            let mut patch_vels = [Vec2::ZERO; MAX_WHEELS];
            let predict = |i: usize| {
                !(tick
                    .wrapping_add(u64::from(self.chassis.index))
                    .wrapping_add(i as u64))
                .is_multiple_of(1 + u64::from(desc.probe_skip_ticks))
            };
            // Steering needs this tick's carriers even on the first landing. Reuse
            // the witnesses except when steering changes the swept geometry.
            let mut bike_hits = [None; 2];
            if let Drive::Motorcycle(bike, _) = drive {
                for (i, hit) in bike_hits.iter_mut().enumerate() {
                    context.predict = predict(i);
                    *hit = contacts.probes[i].locate(
                        &context,
                        desc.wheels[i],
                        &frame.wheels[i],
                        &mut contacts.sweep,
                    )?;
                }
                bike.balance(&context, frame, bike_hits)?;
            }
            for (i, (&d, probe)) in desc.wheels.iter().zip(&contacts.probes).enumerate() {
                context.wheel_index = i;
                context.predict = predict(i);
                let w = &mut frame.wheels[i];
                let hit = if matches!(drive, Drive::Motorcycle(..))
                    && (i == 1
                        || d.probe == crate::WheelProbeMode::Raycast
                        || w.steer_angle == previous.wheels[i].steer_angle)
                {
                    bike_hits[i]
                } else {
                    probe.locate(&context, d, w, &mut contacts.sweep)?
                };
                let (mut c, ext, patch_v) = Probe::sample(&context, d, w, hit)?;
                if car_input.is_none() {
                    let axis = drivetrain.wheel(i);
                    c.brake = axis.limit;
                    c.brake_used = axis.impulse;
                    if w.grounded {
                        c.update_speed(d, w.angular_velocity, patch_v)?;
                    }
                }
                wake |= contact_requires_wake(context.world, &previous.wheels[i], w, &c);
                frame.corners[i] = c;
                frame.ext_corners[i] = ext;
                patch_vels[i] = patch_v;
                w.world_wheel_transform = patch::mesh_pose(pose, d, w)?;
                w.suspension_force = max_zero_f32(c.load);
            }
            if let Some(input) = car_input {
                advance_after_probes(
                    desc,
                    frame,
                    &previous,
                    input,
                    &mut drivetrain,
                    &patch_vels,
                    None,
                )?;
                wake |= frame.setup.drive_active > 0.;
            }
            estimate_bar_loads(desc, frame);
            if let Drive::Motorcycle(bike, _) = drive {
                let supported = has_damped_support(query, self.chassis, pose, desc, frame)?;
                bike.filter(frame, dt, supported);
            }
            let mut scales = [[1.; 2]; crate::desc::MAX_WHEELS];
            let hook_wheels = contact_samples(desc, frame, &previous, &patch_vels);
            post_collide(&hook_wheels[..n], &mut scales[..n]);
            for (w, scale) in frame.wheels[..n].iter_mut().zip(scales) {
                for (grip, k) in w.grip.iter_mut().zip(scale) {
                    require(k >= 0.)?;
                    *grip *= k;
                    finite(grip.is_finite())?;
                }
            }
            apply_tire_callback(
                self.tire_force_callback.as_deref(),
                desc,
                frame,
                &previous,
                &patch_vels[..n],
                dt,
            )?;
            wake |= contact_controls_changed(frame, &previous, n);
            let (assists, assist_wake) = compute_chassis_assists(
                query,
                self.chassis,
                pose,
                vertical,
                desc,
                frame,
                match drive {
                    Drive::Car(input) => input,
                    _ => VehicleInput::default(),
                },
            )?;
            wake |= assist_wake;
            frame.prepared_tick = Some(tick);
            validate_frame_finiteness(frame, n, dt)?;
            Ok((assists, wake))
        };

        // The checkpoint includes all vehicle frames, row caches and published events.
        world.try_core_transaction(&mut self.checkpoint, |world| {
            world.commit_static_chunks()?;
            let (assists, wake) = {
                let query = world.sync_queries()?;
                probe_and_validate(&query, &mut frame, &mut self.contacts)?
            };
            assists.apply(world, self.chassis)?;
            commit_prepared(
                world,
                self.constraint_id,
                self.chassis,
                &mut frame,
                desc,
                wake,
            )?;
            if let Some(scheduler) = scheduler {
                world.step_with_scheduler(dt, scheduler)?;
                refresh_meshes(world, self.constraint_id, self.chassis, desc, &mut frame)?;
                post_step(&frame.wheels[..n]);
            }
            Ok(())
        })
    }
}

fn contact_requires_wake<P: WorldPos3>(
    world: &World3dCore<P>,
    previous: &WheelState3d<P>,
    wheel: &WheelState3d<P>,
    corner: &crate::state::Corner,
) -> bool {
    wheel.contact_body != previous.contact_body
        || (wheel.on_link() && wheel.shape_id != previous.shape_id)
        || corner.prescribed != Vec3::ZERO
        || abs_f32(previous.compression - wheel.compression) > 0.001
        || (corner.dynamic > 0.
            && wheel.contact_body.is_some_and(|id| {
                world.is_body_awake(id) == Some(true)
                    && world
                        .body_velocity(id)
                        .is_some_and(|(v, omega)| v != Vec3::ZERO || omega != Vec3::ZERO)
            }))
}

fn commit_prepared<P: WorldPos3 + 'static>(
    world: &mut World3dCore<P>,
    id: baryx_3d::UserConstraintId,
    chassis: BodyId,
    frame: &mut Frame<P>,
    desc: &VehicleDesc3d,
    wake: bool,
) -> Result {
    let n = desc.wheels.len();
    // Keep duplicate-tick protection in rollback state without waking a parked island.
    if !wake && world.is_body_awake(chassis) == Some(false) {
        let parked = &mut VehicleConstraint::<P>::edit_state(world, id, false)?.frame;
        parked.prepared_tick = frame.prepared_tick;
        parked.setup.dt = frame.setup.dt;
        return Ok(());
    }
    if frame.wheels[..n].iter().any(WheelState3d::on_link) {
        let drive = load_constraint_drive(world, id)?;
        crate::constraint::solve_link_contacts(world, chassis, desc, frame, drive)?;
        validate_frame_finiteness(frame, n, frame.setup.dt)?;
    }
    wake_supports(world, frame, n)?;
    store_constraint_frame(world, id, frame)
}

fn wake_supports<P: WorldPos3>(world: &mut World3dCore<P>, frame: &Frame<P>, n: usize) -> Result {
    for (c, w) in frame.corners[..n].iter().zip(&frame.wheels) {
        if let Some((link, _)) = w.shape_id.and_then(|sid| world.articulation_shape(sid))
            && world.is_articulation_sleeping(link.articulation()) == Some(true)
        {
            world.wake_articulation(link.articulation())?;
        }
        if c.dynamic > 0.
            && let Some(support) = w.contact_body
            && world.is_body_awake(support) == Some(false)
        {
            world.wake_body(support)?;
        }
    }
    Ok(())
}

fn refresh_meshes<P: WorldPos3 + 'static>(
    world: &mut World3dCore<P>,
    id: baryx_3d::UserConstraintId,
    chassis: BodyId,
    desc: &VehicleDesc3d,
    frame: &mut Frame<P>,
) -> Result<BodyPose3d<P>> {
    frame.clone_from(load_constraint_frame(world, id)?);
    let pose = world
        .body_transform(chassis)
        .ok_or(PhysicsError::InvalidHandle)?;
    for (&d, w) in desc.wheels.iter().zip(&mut frame.wheels) {
        w.world_wheel_transform = patch::mesh_pose(pose, d, w)?;
    }
    VehicleConstraint::<P>::edit_state(world, id, false)?
        .frame
        .clone_from(frame);
    Ok(pose)
}

pub(crate) fn load_constraint_frame<P: WorldPos3 + 'static>(
    world: &World3dCore<P>,
    id: baryx_3d::UserConstraintId,
) -> Result<&Frame<P>> {
    world
        .user_constraint::<VehicleConstraint<P>>(id)
        .map(|c| &c.frame)
        .ok_or(PhysicsError::InvalidHandle)
}
fn store_constraint_frame<P: WorldPos3 + 'static>(
    world: &mut World3dCore<P>,
    id: baryx_3d::UserConstraintId,
    frame: &Frame<P>,
) -> Result {
    VehicleConstraint::<P>::edit_state(world, id, true)?
        .frame
        .clone_from(frame);
    Ok(())
}
fn load_constraint_drive<P: WorldPos3 + 'static>(
    world: &World3dCore<P>,
    id: baryx_3d::UserConstraintId,
) -> Result<Drivetrain> {
    world
        .user_constraint::<VehicleConstraint<P>>(id)
        .map(VehicleConstraint::drivetrain)
        .ok_or(PhysicsError::InvalidHandle)
}
#[derive(Clone, Copy, Default)]
struct Wrenches {
    force: Vec3,
    torque: Vec3,
    impulse: Vec3,
    angular_impulse: Vec3,
}

impl Wrenches {
    fn is_nonzero(self) -> bool {
        self.force != Vec3::ZERO
            || self.torque != Vec3::ZERO
            || self.impulse != Vec3::ZERO
            || self.angular_impulse != Vec3::ZERO
    }

    fn validate(self) -> Result {
        finite(
            self.force.length_squared().is_finite()
                && self.torque.length_squared().is_finite()
                && self.impulse.length_squared().is_finite()
                && self.angular_impulse.length_squared().is_finite(),
        )
    }

    fn apply<P: WorldPos3>(self, world: &mut World3dCore<P>, chassis: BodyId) -> Result {
        if self.force != Vec3::ZERO {
            world.apply_force(chassis, self.force)?;
        }
        if self.torque != Vec3::ZERO {
            world.apply_torque(chassis, self.torque)?;
        }
        if self.impulse != Vec3::ZERO {
            world.apply_impulse(chassis, self.impulse)?;
        }
        if self.angular_impulse != Vec3::ZERO {
            world.apply_angular_impulse(chassis, self.angular_impulse)?;
        }
        Ok(())
    }
}

// A crest can unload a driven wheel on the shift tick. Use both epochs for
// traction, including when the post-collide hook requests a second solve.
fn advance_after_probes<P: WorldPos3>(
    desc: &VehicleDesc3d,
    frame: &mut Frame<P>,
    previous: &Frame<P>,
    input: VehicleInput,
    drivetrain: &mut Drivetrain,
    velocities: &[Vec2],
    modulation: Option<DrivetrainModulation<'_>>,
) -> Result {
    let dt = frame.setup.dt;
    frame.drivetrain = previous.drivetrain;
    frame.shift_time = previous.shift_time;
    frame.setup.previous_rpm = previous.setup.previous_rpm;
    let mut grounded = [false; MAX_WHEELS];
    for (i, old) in previous.wheels[..desc.wheels.len()].iter().enumerate() {
        let w = &mut frame.wheels[i];
        grounded[i] = w.grounded;
        w.grounded &= old.grounded;
        w.longitudinal_slip = old.longitudinal_slip;
        w.angular_velocity = old.angular_velocity;
    }
    if let Some(m) = modulation {
        drivetrain::advance_modulated(desc, frame, input, dt, drivetrain, m)?;
    } else {
        drivetrain::advance(desc, frame, input, dt, drivetrain)?;
    }
    frame.setup.drive_active = (input.throttle > 0. || frame.shift_time > 0.) as u8 as f32;
    for (i, d) in desc.wheels.iter().enumerate() {
        let w = &mut frame.wheels[i];
        w.grounded = grounded[i];
        w.longitudinal_slip = 0.;
        let c = &mut frame.corners[i];
        let axis = drivetrain.wheel(i);
        c.brake = axis.limit;
        c.brake_used = axis.impulse;
        if w.grounded {
            c.update_speed(*d, w.angular_velocity, velocities[i])?;
        }
    }
    Ok(())
}

// Compare final brake limits and grip after hook modulation in both preparation paths.
fn contact_controls_changed<P>(frame: &Frame<P>, previous: &Frame<P>, n: usize) -> bool {
    (0..n).any(|i| {
        frame.wheels[i].grounded
            && (frame.corners[i].brake < previous.corners[i].brake
                || frame.wheels[i].grip != previous.wheels[i].grip)
    })
}

fn estimate_bar_loads<P>(desc: &VehicleDesc3d, frame: &mut Frame<P>) {
    for bar in &desc.anti_roll_bars {
        let (l, r) = (bar.left, bar.right);
        if frame.wheels[l].grounded && frame.wheels[r].grounded {
            let delta =
                bar.stiffness * (frame.corners[l].compression - frame.corners[r].compression);
            frame.wheels[l].suspension_force =
                max_zero_f32(frame.wheels[l].suspension_force + delta);
            frame.wheels[r].suspension_force =
                max_zero_f32(frame.wheels[r].suspension_force - delta);
        }
    }
}

fn contact_samples<P: WorldPos3>(
    desc: &VehicleDesc3d,
    frame: &Frame<P>,
    previous: &Frame<P>,
    velocities: &[Vec2],
) -> [WheelState3d<P>; MAX_WHEELS] {
    let mut samples = frame.wheels;
    for (i, (&d, w)) in desc.wheels.iter().zip(&mut samples).enumerate() {
        if w.grounded {
            (w.longitudinal_slip, w.lateral_slip) =
                pre_solve_slip(d, previous.wheels[i].angular_velocity, velocities[i]);
        }
    }
    samples
}

fn pre_solve_slip(desc: crate::WheelDesc3d, angular_velocity: f32, patch_vel: Vec2) -> (f32, f32) {
    let speed = angular_velocity * desc.radius;
    let reference = max_f32(abs_f32(patch_vel.x), desc.tire.static_speed);
    let long_slip = (speed - patch_vel.x) / max_f32(reference, abs_f32(speed));
    let lat_slip = atan2(patch_vel.y, reference);
    (long_slip, lat_slip)
}

fn validate_frame_finiteness<P: WorldPos3>(frame: &Frame<P>, n: usize, dt: f32) -> Result {
    for i in 0..n {
        let w = &frame.wheels[i];
        let c = &frame.corners[i];
        let ext = &frame.ext_corners[i];
        finite(
            w.friction.is_finite()
                && w.grip[0].is_finite()
                && w.grip[1].is_finite()
                && w.suspension_length.is_finite()
                && w.compression.is_finite()
                && w.bump_impulse.is_finite()
                && w.suspension_force.is_finite()
                && w.longitudinal_slip.is_finite()
                && w.lateral_slip.is_finite()
                && w.angular_velocity.is_finite()
                && w.steer_angle.is_finite()
                && w.spin_angle.is_finite()
                && w.longitudinal_force.is_finite()
                && w.lateral_force.is_finite()
                && w.aligning_torque.is_finite()
                && (w.grip[0] * w.suspension_force).is_finite()
                && (w.grip[1] * w.suspension_force).is_finite()
                && (w.grip[0] * (w.suspension_force * dt)).is_finite()
                && (w.grip[1] * (w.suspension_force * dt)).is_finite()
                && c.load.is_finite()
                && c.brake.is_finite()
                && c.brake_used.is_finite()
                && c.reference_speed.is_finite()
                && c.blend.is_finite()
                && ext.rubble_attenuation.is_finite()
                && ext.custom_tire_active.is_finite()
                && ext.custom_long_impulse.is_finite()
                && ext.custom_lat_impulse.is_finite()
                && ext.custom_ref_suspension_impulse.is_finite()
                && ext.custom_aligning_torque.is_finite(),
        )?;
    }
    Ok(())
}

fn apply_tire_callback<P: WorldPos3>(
    callback: Option<&dyn TireForceCallback>,
    desc: &VehicleDesc3d,
    frame: &mut Frame<P>,
    previous: &Frame<P>,
    patch_vels: &[Vec2],
    dt: f32,
) -> Result {
    let Some(cb) = callback else {
        return Ok(());
    };
    for (i, ((&d, w), &patch_v)) in desc
        .wheels
        .iter()
        .zip(&mut frame.wheels[..desc.wheels.len()])
        .zip(patch_vels)
        .enumerate()
    {
        if !w.grounded {
            continue;
        }
        let omega = previous.wheels[i].angular_velocity;
        let (long_slip, lat_slip) = pre_solve_slip(d, omega, patch_v);
        let ls = d.tire.load_sensitivity_scale(w.suspension_force);
        let susp_imp = w.suspension_force * dt;
        let long_mu = w.grip[0] * ls;
        let lat_mu = w.grip[1] * ls;
        finite(
            susp_imp.is_finite()
                && long_mu.is_finite()
                && lat_mu.is_finite()
                && long_slip.is_finite()
                && lat_slip.is_finite(),
        )?;
        let speed = max_f32(
            abs_f32(omega * d.radius),
            max_f32(abs_f32(patch_v.x), abs_f32(patch_v.y)),
        );
        let out = cb.evaluate_with_speed(
            &TireForceInput {
                wheel_index: i,
                suspension_impulse: susp_imp,
                longitudinal_friction: long_mu,
                lateral_friction: lat_mu,
                longitudinal_slip: long_slip,
                lateral_slip: lat_slip,
                dt,
            },
            speed,
            d.tire.static_speed,
        );
        finite(
            out.max_longitudinal_impulse.is_finite()
                && out.max_lateral_impulse.is_finite()
                && out.aligning_torque.is_finite()
                && (out.max_longitudinal_impulse / dt).is_finite()
                && (out.max_lateral_impulse / dt).is_finite(),
        )?;
        require(out.max_longitudinal_impulse >= 0.0 && out.max_lateral_impulse >= 0.0)?;
        let ext = &mut frame.ext_corners[i];
        ext.custom_tire_active = 1.0;
        ext.custom_long_impulse = flush_subnormal_f32(out.max_longitudinal_impulse);
        ext.custom_lat_impulse = flush_subnormal_f32(out.max_lateral_impulse);
        ext.custom_ref_suspension_impulse = flush_subnormal_f32(susp_imp);
        ext.custom_aligning_torque = flush_subnormal_f32(out.aligning_torque);
        w.aligning_torque = ext.custom_aligning_torque;
    }
    Ok(())
}

#[derive(Clone, Copy)]
struct ChassisAssistLoads<P> {
    drag: Vec3,
    downforce: Option<(Vec3, P)>,
    self_righting_torque: Vec3,
}

impl<P: WorldPos3> ChassisAssistLoads<P> {
    const fn none() -> Self {
        Self {
            drag: Vec3::ZERO,
            downforce: None,
            self_righting_torque: Vec3::ZERO,
        }
    }

    fn apply(&self, world: &mut World3dCore<P>, chassis: BodyId) -> Result {
        if self.drag != Vec3::ZERO {
            world.apply_force(chassis, self.drag)?;
        }
        if let Some((downforce, cp)) = self.downforce {
            world.apply_force_at_point(chassis, downforce, cp)?;
        }
        if self.self_righting_torque != Vec3::ZERO {
            world.apply_torque(chassis, self.self_righting_torque)?;
        }
        Ok(())
    }
}

fn has_damped_support<P: WorldPos3>(
    world: &World3dCore<P>,
    chassis: BodyId,
    pose: BodyPose3d<P>,
    desc: &VehicleDesc3d,
    frame: &Frame<P>,
) -> Result<bool> {
    let dt = frame.setup.dt;
    for (i, d) in desc.wheels.iter().enumerate() {
        let w = frame.wheels[i];
        if !w.grounded {
            continue;
        }
        let point = d
            .force_point
            .map_or(w.contact_point, |p| pose.p.add_f32(pose.q.rotate(p)));
        let v = world.try_velocity_at_point(chassis, point)?
            - patch::support_velocity(world, &w, w.contact_point, dt)?;
        let speed = v.dot(w.contact_normal);
        let c = frame.corners[i];
        let damper = if speed < 0. { c.bump } else { c.rebound };
        let load = w.suspension_force - damper * speed;
        finite(load.is_finite())?;
        if load > 0. {
            return Ok(true);
        }
    }
    Ok(false)
}

fn compute_chassis_assists<P: WorldPos3>(
    world: &World3dCore<P>,
    chassis: BodyId,
    pose: BodyPose3d<P>,
    vertical: Vec3,
    desc: &VehicleDesc3d,
    frame: &mut Frame<P>,
    input: VehicleInput,
) -> Result<(ChassisAssistLoads<P>, bool)> {
    let mass = frame.setup.chassis;
    let dt = frame.setup.dt;
    let air = desc.air_control.enabled && !has_damped_support(world, chassis, pose, desc, frame)?;
    let aero_on = desc.aero.is_enabled();
    let sr_on = desc.self_righting.is_enabled();
    if !aero_on && !sr_on && !air && desc.surface_table.is_none() {
        return Ok((ChassisAssistLoads::none(), false));
    }
    let (lin_vel, ang_vel) = world
        .body_velocity(chassis)
        .ok_or(PhysicsError::InvalidHandle)?;
    let mut loads = ChassisAssistLoads::none();
    let mut wake = false;
    if aero_on {
        let aero = desc.aero;
        let q = 0.5 * f64::from(aero.air_density) * f64::from(aero.frontal_area);
        if aero.drag_coefficient > 0.0 {
            let speed = f64::from(lin_vel.length());
            if speed > 0.0 {
                // Implicitly stabilized quadratic drag:
                // f_eff = f_raw / (1 + f_raw * dt * inv_mass / speed),
                // so drag asymptotically brakes velocity toward 0 without reversing or adding KE.
                let k_drag = q * f64::from(aero.drag_coefficient);
                let inv_mass = f64::from(max_f32(
                    mass.linear.x,
                    max_f32(mass.linear.y, mass.linear.z),
                ));
                let coeff = (k_drag * speed) / (1.0 + k_drag * speed * f64::from(dt) * inv_mass);
                let drag = -lin_vel * (coeff as f32);
                finite(drag.length_squared().is_finite())?;
                if drag != Vec3::ZERO {
                    loads.drag = drag;
                }
            }
        }
        if aero.downforce_coefficient > 0.0 {
            let forward = pose.q.rotate(Vec3::Z);
            let up = pose.q.rotate(Vec3::Y);
            let v_fwd = f64::from(lin_vel.dot(forward));
            let mag = (q * f64::from(aero.downforce_coefficient) * v_fwd * v_fwd) as f32;
            finite(mag.is_finite())?;
            if mag > 0.0 {
                let downforce = -up * mag;
                finite(downforce.length_squared().is_finite())?;
                let cp = pose.p.add_f32(pose.q.rotate(aero.pressure_center_local));
                loads.downforce = Some((downforce, cp));
            }
        }
    }
    if sr_on {
        let sr = desc.self_righting;
        let up = pose.q.rotate(Vec3::Y);
        let cross = up.cross(vertical);
        let tilt = atan2(cross.length(), up.dot(vertical));
        if tilt > sr.trigger_angle && lin_vel.length() <= sr.max_speed {
            let axis = if cross.length_squared() > 1.0e-6 {
                cross.normalize_or_zero()
            } else {
                let roll = pose.q.rotate(Vec3::Z);
                if roll.length_squared() > 1.0e-6 {
                    roll.normalize_or_zero()
                } else {
                    Vec3::Z
                }
            };
            let strength = clamp_f32((tilt - sr.trigger_angle) / 0.35, 0.25, 1.0);
            let spin = ang_vel.dot(axis);
            let torque_mag = clamp_f32(
                sr.torque * strength - sr.damping * spin,
                -sr.torque,
                sr.torque,
            );
            let torque = axis * torque_mag;
            finite(torque.length_squared().is_finite())?;
            if torque != Vec3::ZERO {
                loads.self_righting_torque = torque;
                wake = true;
            }
        }
    }
    loads.drag = crate::surface::resistance(desc, frame, world, chassis, lin_vel, loads.drag)?;
    if air {
        let torque = desc.air_control.torque(input, pose.q, mass, ang_vel, dt)?;
        wake |= torque != Vec3::ZERO;
        loads.self_righting_torque += torque;
        finite(loads.self_righting_torque.is_finite())?;
    }
    Ok((loads, wake))
}

fn check_mobility<P: WorldPos3>(
    world: &World3dCore<P>,
    chassis: BodyId,
    position: P,
) -> Result<(Mobility, P)> {
    require(
        world.body_type(chassis) == Some(BodyType::Dynamic)
            && world.is_body_enabled(chassis) == Some(true),
    )?;
    let (mass, com) = Mobility::sample(world, chassis, position)?;
    require(
        mass.linear != Vec3::ZERO
            || mass.angular.xx > 0.0
            || mass.angular.yy > 0.0
            || mass.angular.zz > 0.0,
    )?;
    Ok((mass, com))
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
            /// Local handle of this vehicle in the current world.
            pub fn constraint_id(&self) -> baryx_3d::UserConstraintId {
                self.vehicle.constraint_id()
            }
            /// Attach to a decoded vehicle of this kind using a receiver-local handle.
            pub fn rebind(
                world: &World3dCore<P>,
                id: baryx_3d::UserConstraintId,
                callbacks: crate::VehicleCallbacks3d<P>,
            ) -> Result<Self> {
                let binding = VehicleController3d::binding(world, id)?;
                let crate::constraint::Kind::$variant(desc) = &binding.kind else {
                    return Err(baryx_3d::PhysicsError::InvalidParameter);
                };
                Ok(Self {
                    vehicle: VehicleController3d::bind(id, binding, callbacks)?,
                    desc: **desc,
                })
            }
            /// Validates and registers this controller with the given solver order.
            /// Register before taking snapshots and keep the controller with this world.
            pub fn register(
                world: &mut World3dCore<P>,
                block_order: u32,
                chassis: BodyId,
                desc: $desc,
            ) -> Result<Self> {
                let _fp = DeterministicFpGuard::enter();
                let wheels = desc.vehicle()?;
                let vehicle = VehicleController3d::build(
                    world,
                    block_order,
                    chassis,
                    wheels,
                    Drive::$variant(&desc, $input::default()),
                )?;
                Ok(Self { vehicle, desc })
            }

            /// Equivalent to [Self::register], including rollback registration.
            pub fn try_new(
                world: &mut World3dCore<P>,
                block_order: u32,
                chassis: BodyId,
                desc: $desc,
            ) -> Result<Self> {
                Self::register(world, block_order, chassis, desc)
            }

            /// Register the shared vehicle codec once per registry.
            pub fn register_codec(&self, r: &mut baryx_3d::CustomConstraintRegistry3d) -> Result {
                self.vehicle.register_codec(r)
            }
            /// Exclude up to four additional bodies from wheel queries.
            pub fn set_excluded_bodies(
                &mut self,
                world: &mut World3dCore<P>,
                ids: &[BodyId],
            ) -> Result {
                self.vehicle.set_excluded_bodies(world, ids)
            }
            /// Sets or clears a custom per-wheel surface friction combiner callback.
            pub fn set_friction_combiner(
                &mut self,
                combiner: Option<alloc::sync::Arc<dyn crate::FrictionCombiner>>,
            ) {
                self.vehicle.set_friction_combiner(combiner);
            }
            /// Sets or clears a custom per-wheel tire force callback.
            pub fn set_tire_force_callback(
                &mut self,
                callback: Option<alloc::sync::Arc<dyn crate::TireForceCallback>>,
            ) {
                self.vehicle.set_tire_force_callback(callback);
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
            pub fn wheel_state(
                &self,
                world: &World3dCore<P>,
                index: usize,
            ) -> Result<WheelState3d<P>> {
                self.vehicle.wheel_state(world, index)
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
            /// Call once after shifting the world origin.
            pub fn shift_origin(&self, world: &mut World3dCore<P>, delta: P) -> Result {
                self.vehicle.shift_origin(world, delta)
            }

            /// Saves input, wheel samples, control history and duplicate-tick protection.
            pub fn capture_state(&self, world: &World3dCore<P>) -> Result<$state<P>> {
                Ok($state {
                    config: self.vehicle.config,
                    frame: self.vehicle.frame(world)?.clone(),
                })
            }

            /// Restores a checkpoint for this chassis and configuration.
            pub fn restore_state(
                &mut self,
                world: &mut World3dCore<P>,
                state: &$state<P>,
            ) -> Result {
                require(state.config == self.vehicle.config)?;
                self.vehicle.store_frame(world, &state.frame)
            }

            /// Validates and stores a command for [Self::prepare_stored] or [Self::step_stored].
            pub fn set_input(&mut self, world: &mut World3dCore<P>, value: $input) -> Result {
                let _fp = DeterministicFpGuard::enter();
                let value = value.canonical();
                value.validate()?;
                let mut frame = self.vehicle.frame(world)?.clone();
                let Controls::$variant(input, ..) = &mut frame.controls else {
                    return Err(PhysicsError::InvalidParameter);
                };
                *input = value;
                self.vehicle.store_frame(world, &frame)?;
                Ok(())
            }

            /// Returns the stored command, including changes made by a successful tick or rollback.
            pub fn input(&self, world: &World3dCore<P>) -> Result<$input> {
                let Controls::$variant(input, ..) = self.vehicle.frame(world)?.controls else {
                    return Err(PhysicsError::InvalidParameter);
                };
                Ok(input)
            }

            /// Queues loads with the stored command without advancing the world.
            pub fn prepare_stored(&mut self, world: &mut World3dCore<P>, dt: f32) -> Result {
                self.prepare_step(world, dt, self.input(world)?)
            }

            /// Advances one tick using the stored command.
            pub fn step_stored(&mut self, world: &mut World3dCore<P>, dt: f32) -> Result {
                self.step(world, dt, self.input(world)?)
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
