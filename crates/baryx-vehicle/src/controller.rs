use alloc::{boxed::Box, sync::Arc, vec::Vec};

use baryx_3d::{
    ArticulationLinkId, BodyId, BodyPose3d, BodyType, CoreCheckpoint3d, InlineScheduler,
    PhysicsError, QueryFilter3d, ResolvedQueryTarget3d, ShapeCastScratch3d, TaskScheduler,
    UserConstraint3d, Vec3, World3dCore, WorldPos3,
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
    drivetrain::{self, DriveFrame, DriveWheel, Drivetrain, DrivetrainModulation},
    finite,
    mobility::{LinkPair, LinkSupport, Mobility, visit_pairs},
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
    pairs: Vec<LinkPair>,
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
            pairs: Vec::new(),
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

    // A current-tick checkpoint has already advanced the drivetrain and submitted
    // host loads. Only rebuild solver data from the durable contact witnesses.
    pub(crate) fn prepare_checkpoint(
        &mut self,
        world: &mut World3dCore<P>,
        mut frame: Frame<P>,
        wake: bool,
    ) -> Result {
        let _fp = DeterministicFpGuard::enter();
        let pairs = &mut self.contacts.pairs;
        pairs.clear();
        if frame.prepared_tick == Some(world.step_index()) {
            let dt = frame.drive.dt;
            let pose = world
                .body_transform(self.chassis)
                .ok_or(PhysicsError::InvalidHandle)?;
            let (mass, com) = check_mobility(world, self.chassis, pose.p)?;
            setup_chassis(world, self.chassis, pose, &self.desc, mass, &mut frame)?;
            if let Kind::Motorcycle(bike) = &Self::binding(world, self.constraint_id)?.kind
                && let Controls::Motorcycle(_, lean) = frame.controls
            {
                let gravity = bike.gravity_override.unwrap_or(
                    world.gravity()
                        * world
                            .body_gravity_scale(self.chassis)
                            .ok_or(PhysicsError::InvalidHandle)?,
                );
                bike.setup_balance(&mut frame.setup, lean, pose.q, gravity)?;
            }
            let mut ids = [None; MAX_WHEELS];
            for (i, &d) in self.desc.wheels.iter().enumerate() {
                let w = &frame.wheels[i];
                if !w.grounded {
                    continue;
                }
                let shape = w.shape_id.ok_or(PhysicsError::InvalidHandle)?;
                let owner = world
                    .shape_owner(shape)
                    .ok_or(PhysicsError::InvalidHandle)?;
                require(owner != self.chassis && w.contact_body == Some(owner))?;
                match world
                    .resolve_query_target(shape)
                    .ok_or(PhysicsError::InvalidHandle)?
                {
                    ResolvedQueryTarget3d::Rigid { body, .. } => {
                        require(body == owner && world.is_body_enabled(body) == Some(true))?
                    }
                    ResolvedQueryTarget3d::ArticulationLink { link, .. } => ids[i] = Some(link),
                }
                frame.corners[i] =
                    patch::contact_corner(d, pose, mass, com, w, frame.history[i].travel)?.0;
            }
            sample_links(world, &mut frame, &ids, pairs)?;
            let stage = HookStage {
                chassis: self.chassis,
                desc: &self.desc,
                dt,
                pre_drive_omega: frame.history.map(|h| h.initial_spin),
            };
            let mut speeds = [Vec2::ZERO; MAX_WHEELS];
            stage.refresh_contacts(world, pose, &mut frame, Some(&mut speeds))?;
            apply_tire_callback(
                self.tire_force_callback.as_deref(),
                &self.desc,
                &mut frame,
                &speeds,
                dt,
            )?;
            validate_frame_finiteness(&frame, self.desc.wheels.len(), dt)?;
        }
        let block = VehicleConstraint::<P>::edit_state(world, self.constraint_id, wake)?;
        block.frame = frame;
        block.pairs.clone_from(pairs);
        Ok(())
    }

    /// Local handle. Resolve its raw ordinal again after a binary import.
    pub fn constraint_id(&self) -> baryx_3d::UserConstraintId {
        self.constraint_id
    }
    pub(crate) fn frame<'a>(&self, world: &'a World3dCore<P>) -> Result<&'a Frame<P>> {
        load_constraint_frame(world, self.constraint_id)
    }
    // A tree can fail after the last solver callback. World snapshots restore
    // the tree's quarantine bit even when the event list has been cleared.
    pub(crate) fn live_frame(&self, world: &World3dCore<P>) -> Result<Frame<P>> {
        let mut frame = self.frame(world)?.clone();
        frame.retain_supports(&self.desc, |id| patch::live_link_pose(world, id).is_some());
        Ok(frame)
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
        if ids.len() > 4 {
            return Err(PhysicsError::CapacityExceeded);
        }
        self.store_excluded_bodies(world, ::core::array::from_fn(|i| ids.get(i).copied()))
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
        Ok(::core::array::from_fn(|i| list[..len].get(i).copied()))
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
        frame.drive.clutch = pedal;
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
        let frame = self.frame(world)?;
        require(index < self.desc.wheels.len())?;
        if let Some(link) = frame.links[index].map(|s| s.id)
            && patch::live_link_pose(world, link).is_none()
        {
            return Ok(self.live_frame(world)?.wheels[index]);
        }
        Ok(frame.wheels[index])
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
                    frame.drive.belt_left = speed;
                } else {
                    frame.drive.belt_right = speed;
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
            frame.links.fill(None);
            frame.corners.fill(Default::default());
            frame.history.fill(Default::default());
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
        let block = VehicleConstraint::<P>::edit_state(world, self.constraint_id, false)?;
        if result == ReconcileOutcome::Teleported {
            block.pairs.clear();
        }
        block.frame = frame;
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
    /// Call [Self::finish_step] after the shared world step to retire failed
    /// supports from the raw constraint cache before serialization.
    ///
    /// After importing an already prepared tick from binary, call this once with
    /// the original duration to rebuild the solver data. The staged command and
    /// loads are retained. The input is ignored and hooks are not repeated.
    pub fn prepare_step(
        &mut self,
        world: &mut World3dCore<P>,
        dt: f32,
        input: VehicleInput,
    ) -> Result {
        self.advance(world, dt, Drive::Car(input), None)
    }

    /// Remove lost link witnesses and their pair blocks after a shared world step.
    /// Wheel telemetry already excludes quarantined links without this call.
    pub fn finish_step(&self, world: &mut World3dCore<P>) -> Result {
        retire_failed_supports(world, self.constraint_id)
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
        input: VehicleInput,
        scheduler: Option<&dyn TaskScheduler>,
        hooks: &mut dyn VehicleStepHooks<P>,
    ) -> Result {
        self.advance_tick(
            world,
            dt,
            Drive::Car(input),
            scheduler,
            Some(hooks),
            |_, _| {},
            |_| {},
        )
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
        self.advance_tick(world, dt, drive, scheduler, None, post_collide, post_step)
    }

    #[allow(clippy::too_many_arguments)]
    fn advance_tick(
        &mut self,
        world: &mut World3dCore<P>,
        dt: f32,
        drive: Drive<'_>,
        scheduler: Option<&dyn TaskScheduler>,
        mut hooks: Option<&mut dyn VehicleStepHooks<P>>,
        post_collide: impl FnOnce(&[WheelState3d<P>], &mut [[f32; 2]]),
        post_step: impl FnOnce(&[WheelState3d<P>]),
    ) -> Result {
        let _fp = DeterministicFpGuard::enter();
        finite(dt.is_finite())?;
        require((1.0e-8..=1.0e3).contains(&dt))?;
        let previous = self.live_frame(world)?;
        let mut frame = previous.clone();
        let mut drivetrain = load_constraint_drive(world, self.constraint_id)?;
        let tick = world.step_index();
        if frame.prepared_tick == Some(tick) {
            require(scheduler.is_none() && !frame.setup.ready && frame.drive.dt == dt)?;
            return self.prepare_checkpoint(world, frame, false);
        }
        let pose = world
            .body_transform(self.chassis)
            .ok_or(PhysicsError::InvalidHandle)?;
        let (mass, com) = check_mobility(world, self.chassis, pose.p)?;
        let n = self.desc.wheels.len();
        let mut controls = HookControls::default();
        let pre_drive_omega =
            core::array::from_fn::<_, MAX_WHEELS, _>(|i| previous.wheels[i].angular_velocity);
        let mut input = match drive {
            Drive::Car(input) => input.canonical(),
            _ => VehicleInput::default(),
        };
        let hook_stage = HookStage {
            chassis: self.chassis,
            desc: &self.desc,
            dt,
            pre_drive_omega,
        };
        let mut pre_wrenches = Wrenches::default();
        if let Some(hook) = hooks.as_deref_mut() {
            (input, pre_wrenches) = hook_stage.call(
                world,
                pose,
                frame.drivetrain,
                input,
                &previous.wheels[..n],
                &mut controls,
                |ctx| hook.pre_step(ctx),
            )?;
            input = input.canonical();
            controls = HookControls::default();
        }
        let drive = match drive {
            Drive::Car(_) => {
                input.validate(&self.desc.transmission)?;
                Drive::Car(input)
            }
            Drive::Motorcycle(desc, input) => {
                let input = input.canonical();
                input.validate()?;
                Drive::Motorcycle(desc, input)
            }
            Drive::Tracked(desc, input) => {
                let input = input.canonical();
                input.validate()?;
                Drive::Tracked(desc, input)
            }
        };
        let desc = &self.desc;
        let vertical = setup_chassis(world, self.chassis, pose, &self.desc, mass, &mut frame)?;
        frame.drive.dt = dt;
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
        frame.drive.drive_active = active as u8 as f32;

        let contacts = &mut self.contacts;
        let friction_combiner = self.friction_combiner.as_deref();
        world.try_core_transaction(&mut self.checkpoint, |world| {
            pre_wrenches.apply(world, self.chassis)?;
            world.commit_static_chunks()?;
            let query = world.sync_queries()?;
            let excluded = frame.excluded.map(|id| id.unwrap_or(BodyId::NULL));
            let mut context = ProbeContext {
                world: &query,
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
                friction_combiner,
                filter: QueryFilter3d {
                    collision: desc.probe_filter,
                    back_face_mode: desc.probe_back_face_mode,
                    sensor_mode: baryx_core::SensorMode::Exclude,
                    exclude_body: Some(self.chassis),
                    excluded_bodies: &excluded,
                    ..QueryFilter3d::ALL
                },
            };
            let mut wake =
                active || frame.controls != previous.controls || pre_wrenches.is_nonzero();
            let mut link_ids = [None; MAX_WHEELS];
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
                bike.balance(&context, &mut frame, bike_hits)?;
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

                frame.history[i] = crate::state::WheelHistory {
                    initial_spin: pre_drive_omega[i],
                    ..Default::default()
                };
                let (mut c, ext, patch_v) =
                    Probe::sample(&context, d, w, hit, &mut frame.history[i])?;
                link_ids[i] = match w.shape_id.and_then(|id| query.resolve_query_target(id)) {
                    Some(ResolvedQueryTarget3d::ArticulationLink { link, .. }) => Some(link),
                    _ => None,
                };
                if car_input.is_none() {
                    let axis = drivetrain.wheel(i);
                    frame.history[i].brake = axis.limit;
                    frame.history[i].brake_used = axis.impulse;
                    if w.grounded {
                        c.update_speed(d, w.angular_velocity, patch_v)?;
                    }
                }
                wake |= contact_requires_wake(&query, &previous.wheels[i], w, &c, link_ids[i]);
                frame.corners[i] = c;
                frame.ext_corners[i] = ext;
                patch_vels[i] = patch_v;
                w.world_wheel_transform = patch::mesh_pose(pose, d, w)?;
                w.suspension_force = max_zero_f32(c.load);
            }
            if let Some(input) = car_input {
                advance_after_probes(
                    desc,
                    &mut frame,
                    &previous,
                    input,
                    &mut drivetrain,
                    &patch_vels,
                    None,
                )?;
                wake |= frame.drive.drive_active > 0.;
            }
            estimate_bar_loads(desc, &mut frame);
            if let Drive::Motorcycle(bike, _) = drive {
                let supported = has_damped_support(&query, self.chassis, pose, desc, &frame)?;
                bike.filter(&mut frame, dt, supported);
            }

            sample_links(world, &mut frame, &link_ids, &mut contacts.pairs)?;
            let hook_wheels = contact_samples(desc, &frame, &previous, &patch_vels);
            let mut collide_wrenches = Wrenches::default();
            if let Some(hook) = hooks.as_deref_mut() {
                (_, collide_wrenches) = hook_stage.call(
                    world,
                    pose,
                    frame.drivetrain,
                    input,
                    &hook_wheels[..n],
                    &mut controls,
                    |ctx| hook.post_collide(ctx),
                )?;
            } else {
                post_collide(&hook_wheels[..n], &mut controls.grip[..n]);
            }
            for (wheel, scale) in frame.wheels[..n].iter_mut().zip(controls.grip) {
                for (grip, scale) in wheel.grip.iter_mut().zip(scale) {
                    if hooks.is_some() {
                        finite(scale.is_finite())?;
                    }
                    require(scale >= 0.)?;
                    *grip *= scale;
                    finite(grip.is_finite())?;
                }
            }
            if let Some(car_input) = car_input {
                let mut modulated = false;
                for i in 0..n {
                    let brake = controls.brake[i];
                    let extra = controls.extra_brakes[i];
                    let drive = controls.drive[i];
                    finite(brake.is_finite() && extra.is_finite() && drive.is_finite())?;
                    require(brake >= 0. && extra >= 0. && (0.0..=1.).contains(&drive))?;
                    modulated |= brake != 1. || extra != 0. || drive != 1.;
                    wake |= extra > 0.;
                }
                if modulated {
                    advance_after_probes(
                        desc,
                        &mut frame,
                        &previous,
                        car_input,
                        &mut drivetrain,
                        &patch_vels,
                        Some(DrivetrainModulation {
                            drive_scales: &controls.drive[..n],
                            brake_scales: &controls.brake[..n],
                            extra_brakes: &controls.extra_brakes[..n],
                        }),
                    )?;
                    wake |= frame.drive.drive_active > 0.;
                }
            }
            wake |= collide_wrenches.is_nonzero();
            collide_wrenches.apply(world, self.chassis)?;
            let chassis_impulsed = collide_wrenches.impulse != Vec3::ZERO
                || collide_wrenches.angular_impulse != Vec3::ZERO;
            if chassis_impulsed {
                hook_stage.refresh_contacts(world, pose, &mut frame, Some(&mut patch_vels))?;
            }

            apply_tire_callback(
                self.tire_force_callback.as_deref(),
                desc,
                &mut frame,
                &patch_vels[..n],
                dt,
            )?;
            // In split stepping the final hook can still change this solve. Compute
            // drag and other assists once, after its velocity edits are visible.
            if scheduler.is_none()
                && let Some(hook) = hooks.take()
            {
                let (_, loads) = hook_stage.call(
                    world,
                    pose,
                    frame.drivetrain,
                    input,
                    &frame.wheels[..n],
                    &mut controls,
                    |ctx| hook.post_step(ctx),
                )?;
                wake |= loads.is_nonzero();
                loads.apply(world, self.chassis)?;
                if loads.impulse != Vec3::ZERO || loads.angular_impulse != Vec3::ZERO {
                    hook_stage.refresh_contacts(world, pose, &mut frame, Some(&mut patch_vels))?;
                    apply_tire_callback(
                        self.tire_force_callback.as_deref(),
                        desc,
                        &mut frame,
                        &patch_vels[..n],
                        dt,
                    )?;
                }
            }
            wake |= contact_controls_changed(&frame, &previous, n);
            let (assists, assist_wake) = compute_chassis_assists(
                world,
                self.chassis,
                pose,
                vertical,
                desc,
                &mut frame,
                input,
            )?;
            assists.apply(world, self.chassis)?;
            frame.prepared_tick = Some(tick);
            hook_stage.commit_prepared(
                world,
                self.constraint_id,
                pose,
                &mut frame,
                wake || assist_wake,
                &contacts.pairs,
            )?;

            let mut final_pose = pose;
            if let Some(scheduler) = scheduler {
                let staged_parked =
                    hooks.is_some() && world.is_body_awake(self.chassis) == Some(false);
                world.step_with_scheduler(dt, scheduler)?;
                // A tree can fail after the solver's initial live-link synchronization.
                if !world.events().quarantined.is_empty() {
                    retire_failed_supports(world, self.constraint_id)?;
                }
                if !staged_parked || world.is_body_awake(self.chassis) != Some(false) {
                    final_pose =
                        refresh_meshes(world, self.constraint_id, self.chassis, desc, &mut frame)?;
                } else {
                    final_pose = world
                        .body_transform(self.chassis)
                        .ok_or(PhysicsError::InvalidHandle)?;
                }
                post_step(&frame.wheels[..n]);
            }
            if let Some(hook) = hooks {
                let (_, loads) = hook_stage.call(
                    world,
                    final_pose,
                    frame.drivetrain,
                    input,
                    &frame.wheels[..n],
                    &mut controls,
                    |ctx| hook.post_step(ctx),
                )?;
                if loads.is_nonzero() && world.is_body_awake(self.chassis) == Some(false) {
                    wake_supports(world, &frame, n)?;
                    store_constraint_frame(world, self.constraint_id, &frame)?;
                    world.wake_body(self.chassis)?;
                }
                loads.apply(world, self.chassis)?;
            }
            Ok(())
        })
    }
}

fn retire_failed_supports<P: WorldPos3 + 'static>(
    world: &mut World3dCore<P>,
    id: baryx_3d::UserConstraintId,
) -> Result {
    let frame = load_constraint_frame(world, id)?;
    let lost = frame.links.map(|support| {
        support
            .map(|s| s.id)
            .filter(|&link| patch::live_link_pose(world, link).is_none())
    });
    if lost.iter().any(Option::is_some) {
        VehicleConstraint::<P>::edit_state(world, id, false)?
            .retain_supports(|link| !lost.contains(&Some(link)));
    }
    Ok(())
}

fn contact_requires_wake<P: WorldPos3>(
    world: &World3dCore<P>,
    previous: &WheelState3d<P>,
    wheel: &WheelState3d<P>,
    corner: &crate::state::Corner,
    link: Option<ArticulationLinkId>,
) -> bool {
    wheel.contact_body != previous.contact_body
        || link.is_some_and(|link| {
            wheel.shape_id != previous.shape_id
                || world
                    .articulation_link_velocity(link)
                    .is_ok_and(|velocity| {
                        velocity.linear != Vec3::ZERO || velocity.angular != Vec3::ZERO
                    })
        })
        || corner.prescribed != Vec3::ZERO
        || abs_f32(previous.compression - wheel.compression) > 0.001
        || (corner.support.requests_wake()
            && wheel.contact_body.is_some_and(|id| {
                world.is_body_awake(id) == Some(true)
                    && world
                        .body_velocity(id)
                        .is_some_and(|(v, omega)| v != Vec3::ZERO || omega != Vec3::ZERO)
            }))
}

impl HookStage<'_> {
    fn refresh_contacts<P: WorldPos3>(
        &self,
        world: &World3dCore<P>,
        pose: BodyPose3d<P>,
        frame: &mut Frame<P>,
        mut speeds: Option<&mut [Vec2; MAX_WHEELS]>,
    ) -> Result {
        for (i, (&d, w)) in self.desc.wheels.iter().zip(&frame.wheels).enumerate() {
            if !w.grounded {
                continue;
            }
            let force_point = d
                .force_point
                .map_or(w.contact_point, |p| pose.p.add_f32(pose.q.rotate(p)));
            let ground_v = patch::support_velocity(world, w, w.contact_point, self.dt)?;
            let v = world.try_velocity_at_point(self.chassis, force_point)? - ground_v;
            let c = &mut frame.corners[i];
            if frame.links[i].is_none()
                && let Some(body) = w.contact_body
            {
                let support = patch::RigidSupport::sample(
                    world,
                    body,
                    w,
                    ground_v,
                    v,
                    c.load,
                    self.desc.gravity_override.is_some_and(|g| g != Vec3::ZERO),
                )?;
                support.apply_to_corner(
                    c,
                    &mut frame.ext_corners[i],
                    frame.setup.chassis,
                    w.contact_normal,
                    self.desc.rubble_mass_ratio_threshold,
                );
            }
            let patch_v = Vec2::new(v.dot(c.forward), v.dot(c.right));
            c.update_speed(d, w.angular_velocity, patch_v)?;
            if let Some(speeds) = speeds.as_deref_mut() {
                speeds[i] = patch_v;
            }
        }
        Ok(())
    }

    fn commit_prepared<P: WorldPos3 + 'static>(
        &self,
        world: &mut World3dCore<P>,
        id: baryx_3d::UserConstraintId,
        pose: BodyPose3d<P>,
        frame: &mut Frame<P>,
        wake: bool,
        pairs: &[LinkPair],
    ) -> Result {
        // A parked chassis can move between ticks. Publish its full response even if asleep.
        let n = self.desc.wheels.len();
        let activate = wake || world.is_body_awake(self.chassis) != Some(false);
        if activate && wake_supports(world, frame, n)? {
            // A loaded wheel can wake the deck beneath an unloaded wheel.
            self.refresh_contacts(world, pose, frame, None)?;
        }
        validate_frame_finiteness(frame, n, self.dt)?;
        let block = VehicleConstraint::<P>::edit_state(world, id, activate)?;
        block.frame.clone_from(frame);
        block.pairs.clear();
        block.pairs.extend_from_slice(pairs);
        Ok(())
    }
}

fn wake_supports<P: WorldPos3>(
    world: &mut World3dCore<P>,
    frame: &Frame<P>,
    n: usize,
) -> Result<bool> {
    let mut woke = false;
    for (c, w) in frame.corners[..n].iter().zip(&frame.wheels) {
        if let Some(ResolvedQueryTarget3d::ArticulationLink { link, .. }) =
            w.shape_id.and_then(|sid| world.resolve_query_target(sid))
            && world.is_articulation_sleeping(link.articulation()) == Some(true)
        {
            world.wake_articulation(link.articulation())?;
        }
        if c.support.requests_wake()
            && let Some(support) = w.contact_body
            && world.is_body_awake(support) == Some(false)
        {
            world.wake_body(support)?;
            woke = true;
        }
    }
    Ok(woke)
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
    let block = VehicleConstraint::<P>::edit_state(world, id, true)?;
    if frame.links.iter().all(Option::is_none) {
        block.pairs.clear();
    }
    block.frame.clone_from(frame);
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

struct HookStage<'a> {
    chassis: BodyId,
    desc: &'a VehicleDesc3d,
    dt: f32,
    pre_drive_omega: [f32; MAX_WHEELS],
}

impl HookStage<'_> {
    #[allow(clippy::too_many_arguments)]
    fn call<P: WorldPos3>(
        &self,
        world: &World3dCore<P>,
        pose: BodyPose3d<P>,
        state: DrivetrainState,
        input: VehicleInput,
        wheels: &[WheelState3d<P>],
        controls: &mut HookControls,
        callback: impl FnOnce(&mut VehicleHookContext<'_, P>),
    ) -> Result<(VehicleInput, Wrenches)> {
        let n = wheels.len();
        let (lin_vel, ang_vel) = world
            .body_velocity(self.chassis)
            .ok_or(PhysicsError::InvalidHandle)?;
        let mut ctx = VehicleHookContext {
            dt: self.dt,
            chassis: self.chassis,
            chassis_pose: pose,
            chassis_linear_velocity: lin_vel,
            chassis_angular_velocity: ang_vel,
            descriptor: self.desc,
            drivetrain: state,
            input,
            wheels,
            pre_drive_angular_velocities: &self.pre_drive_omega[..n],
            grip_scales: &mut controls.grip[..n],
            brake_torque_scales: &mut controls.brake[..n],
            extra_brake_torques: &mut controls.extra_brakes[..n],
            drive_torque_scales: &mut controls.drive[..n],
            extra_force: Vec3::ZERO,
            extra_torque: Vec3::ZERO,
            extra_impulse: Vec3::ZERO,
            extra_angular_impulse: Vec3::ZERO,
        };
        callback(&mut ctx);
        let loads = Wrenches {
            force: ctx.extra_force,
            torque: ctx.extra_torque,
            impulse: ctx.extra_impulse,
            angular_impulse: ctx.extra_angular_impulse,
        };
        loads.validate()?;
        Ok((ctx.input, loads))
    }
}

struct HookControls {
    grip: [[f32; 2]; MAX_WHEELS],
    brake: [f32; MAX_WHEELS],
    extra_brakes: [f32; MAX_WHEELS],
    drive: [f32; MAX_WHEELS],
}

impl Default for HookControls {
    fn default() -> Self {
        Self {
            grip: [[1.; 2]; MAX_WHEELS],
            brake: [1.; MAX_WHEELS],
            extra_brakes: [0.; MAX_WHEELS],
            drive: [1.; MAX_WHEELS],
        }
    }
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
    let dt = frame.drive.dt;
    let mut drive_frame = DriveFrame {
        drivetrain: previous.drivetrain,
        shift_time: previous.shift_time,
        previous_rpm: previous.drive.previous_rpm,
        clutch: frame.drive.clutch,
        wheels: core::array::from_fn(|i| {
            let old = previous.wheels[i];
            DriveWheel {
                angular_velocity: old.angular_velocity,
                longitudinal_slip: old.longitudinal_slip,
                grounded: old.grounded && frame.wheels[i].grounded,
            }
        }),
    };
    if let Some(modulation) = modulation {
        drivetrain::advance_modulated(desc, &mut drive_frame, input, dt, drivetrain, modulation)?;
    } else {
        drivetrain::advance(desc, &mut drive_frame, input, dt, drivetrain)?;
    }
    frame.drivetrain = drive_frame.drivetrain;
    frame.shift_time = drive_frame.shift_time;
    frame.drive.previous_rpm = drive_frame.previous_rpm;
    frame.drive.drive_active = (input.throttle > 0. || frame.shift_time > 0.) as u8 as f32;
    for (i, d) in desc.wheels.iter().enumerate() {
        let w = &mut frame.wheels[i];
        w.angular_velocity = drive_frame.wheels[i].angular_velocity;
        w.longitudinal_slip = 0.;
        let c = &mut frame.corners[i];
        let axis = drivetrain.wheel(i);
        frame.history[i].brake = axis.limit;
        frame.history[i].brake_used = axis.impulse;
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
            && (frame.history[i].brake < previous.history[i].brake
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
                && frame.history[i].brake.is_finite()
                && frame.history[i].brake_used.is_finite()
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
        let omega = frame.history[i].initial_spin;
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
    let dt = frame.drive.dt;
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
    let dt = frame.drive.dt;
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

fn setup_chassis<P: WorldPos3>(
    world: &World3dCore<P>,
    chassis: BodyId,
    pose: BodyPose3d<P>,
    desc: &VehicleDesc3d,
    mass: Mobility,
    frame: &mut Frame<P>,
) -> Result<Vec3> {
    frame.setup = crate::state::Setup {
        ready: true,
        ..Default::default()
    };
    let gravity = world.gravity()
        * world
            .body_gravity_scale(chassis)
            .ok_or(PhysicsError::InvalidHandle)?;
    let g = desc.gravity_override.unwrap_or(gravity);
    let vertical = if g.length_squared() > 1e-12 {
        -g.normalize_or_zero()
    } else {
        Vec3::Y
    };
    frame.setup.gravity_delta = g - gravity;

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

    Ok(vertical)
}

fn sample_links<P: WorldPos3>(
    world: &mut World3dCore<P>,
    frame: &mut Frame<P>,
    link_ids: &[Option<ArticulationLinkId>; MAX_WHEELS],
    pairs: &mut Vec<LinkPair>,
) -> Result {
    for (i, &id) in link_ids.iter().enumerate() {
        frame.links[i] = if let Some(id) = id {
            let (support, arm) = LinkSupport::sample(world, id, frame.wheels[i].contact_point)?;
            frame.corners[i].ground_arm = arm;
            frame.corners[i].support = crate::state::SupportKind::ArticulationLink;
            Some(support)
        } else {
            None
        };
    }
    pairs.clear();
    visit_pairs(&frame.links, |wheels, a, b| {
        pairs.push(LinkPair::sample(world, wheels, a, b)?);
        Ok(())
    })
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
            frame: crate::state::Checkpoint<P>,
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

            /// Retire failed support links after the shared world step, before serialization.
            pub fn finish_step(&self, world: &mut World3dCore<P>) -> Result {
                self.vehicle.finish_step(world)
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
                    frame: self.vehicle.live_frame(world)?.checkpoint(),
                })
            }

            /// Restores a checkpoint for this chassis and configuration.
            pub fn restore_state(
                &mut self,
                world: &mut World3dCore<P>,
                state: &$state<P>,
            ) -> Result {
                require(state.config == self.vehicle.config)?;
                let current = self.vehicle.frame(world)?;
                let unchanged = current.checkpoint() == state.frame;
                if unchanged
                    && (current.setup.ready || current.prepared_tick != Some(world.step_index()))
                {
                    return Ok(());
                }
                self.vehicle.prepare_checkpoint(
                    world,
                    crate::state::Frame::from_checkpoint(&state.frame),
                    !unchanged,
                )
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
            /// After importing an already prepared tick from binary, call this once
            /// with the original duration. The staged command supersedes the input.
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

#[cfg(test)]
fn prepared_car() -> (baryx_3d::World3d, VehicleController3d) {
    let (mut world, mut car) = car_on_decks(&[0.]);
    car.prepare_step(&mut world, 1. / 60., Default::default())
        .unwrap();
    (world, car)
}

#[cfg(test)]
fn car_on_decks(offsets: &[f32]) -> (baryx_3d::World3d, VehicleController3d) {
    use baryx_3d::{
        ArticulationJoint, ArticulationTree, Base, BodyDesc3d, Box3d, JointState, LinkBody,
        Shape3d, ShapeDesc3d, Transform3, World3d,
    };
    let mut world = World3d::new();
    let body = LinkBody::from_diagonal(1., Vec3::ZERO, Vec3::ONE);
    let mut tree = ArticulationTree::new(Base::Floating(body), Transform3::IDENTITY).unwrap();
    tree.add_link(
        0,
        Transform3::IDENTITY,
        body,
        ArticulationJoint::Fixed,
        JointState::default(),
    )
    .unwrap();
    let shape = || ShapeDesc3d::new(Shape3d::Box(Box3d::try_new(Vec3::splat(0.1)).unwrap()));
    let chassis = world
        .create_body(BodyDesc3d::dynamic_at(Vec3::Y * 0.7))
        .unwrap();
    world.attach_shape(chassis, shape()).unwrap();
    let mut wheels = Vec::new();
    for &z in offsets {
        let tree = world.create_articulation(tree.clone()).unwrap();
        for (i, x) in [-1., 1.].into_iter().enumerate() {
            let link = world.articulation_link(tree, i).unwrap();
            let mut road = shape();
            road.local_transform.p = Vec3::new(x, 0., z);
            world.attach_articulation_shape(link, road).unwrap();
            let mut wheel = crate::WheelDesc3d::new(Vec3::new(x, 0., z));
            if z < 0. && i == 1 {
                wheel.probe = crate::WheelProbeMode::SphereCast;
            }
            wheels.push(wheel);
        }
    }
    let car =
        VehicleController3d::register(&mut world, 1, chassis, VehicleDesc3d::new(wheels)).unwrap();
    (world, car)
}

#[test]
fn teleport_discards_paired_articulation_witnesses() {
    let (mut world, mut car) = prepared_car();
    world.step(1. / 60.).unwrap();
    let id = car.constraint_id();
    assert_eq!(
        world
            .user_constraint::<VehicleConstraint<Vec3>>(id)
            .unwrap()
            .pairs
            .len(),
        1
    );
    let mut pose = world.body_transform(car.chassis()).unwrap();
    pose.p.x += 100.;
    assert_eq!(
        car.reconcile_state(
            &mut world,
            pose,
            Vec3::ZERO,
            Vec3::ZERO,
            &[WheelCorrection3d::default(); 2],
            Default::default()
        )
        .unwrap(),
        baryx_3d::ReconcileOutcome::Teleported
    );
    let block = world
        .user_constraint::<VehicleConstraint<Vec3>>(id)
        .unwrap();
    assert!(block.frame.links.iter().all(Option::is_none));
    assert!(block.pairs.is_empty());
}

#[test]
fn quarantining_one_deck_preserves_the_other_decks_wheels_and_pair() {
    check_deck_quarantine(false);
}

#[test]
fn split_step_quarantine_preserves_live_deck_and_exposes_floor() {
    check_deck_quarantine(true);
}

#[cfg(test)]
fn check_deck_quarantine(split: bool) {
    let (mut world, mut car) = car_on_decks(&[-1., 1.]);
    let dt = 1. / 60.;
    let mut before = baryx_3d::World3dSnapshot::default();
    world.capture_snapshot(&mut before);
    car.prepare_step(&mut world, dt, Default::default())
        .unwrap();
    let id = car.constraint_id();
    let block = world
        .user_constraint::<VehicleConstraint<Vec3>>(id)
        .unwrap();
    assert_eq!(block.pairs.len(), 2);
    let bad = block.frame.links[0].unwrap().id;
    let healthy = [2, 3].map(|i| block.frame.links[i].unwrap().id);
    let expected = block.pairs[1];
    let owner = block.frame.wheels[0].contact_body.unwrap();
    let mut filtered = block.clone();
    filtered.sync_live_articulation_supports(&healthy);
    assert_eq!(filtered.pairs, [expected]);
    assert!(filtered.frame.wheels[..2].iter().all(|w| !w.grounded));
    assert_eq!(&filtered.frame.wheels[2..4], &block.frame.wheels[2..4]);
    world.restore_snapshot(&before).unwrap();
    if split {
        car.prepare_step(&mut world, dt, Default::default())
            .unwrap();
    }
    world
        .set_articulation_link_external_wrench(
            bad,
            baryx_3d::SpatialVec6 {
                linear: -Vec3::Y * 1e24,
                angular: Vec3::ZERO,
            },
        )
        .unwrap();
    if split {
        world.step(dt).unwrap();
    } else {
        car.step(&mut world, dt, Default::default()).unwrap();
    }
    let events = &world.events().quarantined;
    assert_eq!(events.len(), 1, "{events:?}, failed deck {owner:?}");
    assert_eq!(events[0].body_id, owner);
    if split {
        world.capture_snapshot(&mut before);
        for restored in [false, true] {
            if restored {
                world.restore_snapshot(&before).unwrap();
            }
            for i in 0..4 {
                assert_eq!(car.wheel_state(&world, i).unwrap().grounded, i >= 2);
            }
            let block = world
                .user_constraint::<VehicleConstraint<Vec3>>(id)
                .unwrap();
            assert_eq!(block.pairs, [expected]);
            assert!(block.frame.wheels[..2].iter().all(|w| !w.grounded));
            assert!(block.frame.links[..2].iter().all(Option::is_none));
        }
        car.finish_step(&mut world).unwrap();
    }
    let block = world
        .user_constraint::<VehicleConstraint<Vec3>>(id)
        .unwrap();
    assert_eq!(block.pairs, [expected]);
    assert!(block.frame.wheels[..2].iter().all(|w| !w.grounded));
    assert!(block.frame.links[..2].iter().all(Option::is_none));
    assert!(block.frame.wheels[2..4].iter().all(|w| w.grounded));
    assert_eq!([2, 3].map(|i| block.frame.links[i].unwrap().id), healthy);
    if split {
        use baryx_3d::{BodyDesc3d, Box3d, Shape3d, ShapeDesc3d};
        let floor = world
            .create_body(BodyDesc3d::static_at(Vec3::new(0., -0.1, -1.)))
            .unwrap();
        world
            .attach_shape(
                floor,
                ShapeDesc3d::new(Shape3d::Box(
                    Box3d::try_new(Vec3::new(2., 0.1, 0.5)).unwrap(),
                )),
            )
            .unwrap();
        car.set_friction_combiner(Some(Arc::new(move |hit: &crate::WheelSurfaceContact| {
            assert_ne!(hit.ground_body, owner);
            (1., 1.)
        })));
        car.prepare_step(&mut world, dt, Default::default())
            .unwrap();
        for i in 0..2 {
            assert_eq!(
                car.wheel_state(&world, i).unwrap().contact_body,
                Some(floor)
            );
        }
    }
}

#[test]
fn tiny_hinge_modes_remain_coupled_in_live_double_precision_only() {
    use baryx_3d::{
        ArticulationJoint, ArticulationTree, Base, BodyDesc3d, Box3d, JointState, LinkBody,
        Shape3d, ShapeDesc3d, Transform3, World3d,
    };
    let mut world = World3d::new();
    let mut tree = ArticulationTree::new(Base::Fixed, Transform3::IDENTITY).unwrap();
    let hinge = ArticulationJoint::Revolute {
        axis: Vec3::Z,
        limits: None,
        drive: None,
    };
    let body = LinkBody::from_diagonal(1., Vec3::X * 1e-11, Vec3::ONE);
    tree.add_link(0, Transform3::IDENTITY, body, hinge, JointState::default())
        .unwrap();
    tree.add_link(
        1,
        Transform3::IDENTITY,
        body,
        ArticulationJoint::Fixed,
        JointState::default(),
    )
    .unwrap();
    let tree = world.create_articulation(tree).unwrap();
    let shape = || ShapeDesc3d::new(Shape3d::Box(Box3d::try_new(Vec3::splat(0.1)).unwrap()));
    let chassis = world
        .create_body(BodyDesc3d::dynamic_at(Vec3::Y * 0.7))
        .unwrap();
    world.attach_shape(chassis, shape()).unwrap();
    let mut wheels = Vec::new();
    for (i, x) in [-1., 1.].into_iter().enumerate() {
        let link = world.articulation_link(tree, i + 1).unwrap();
        let mut road = shape();
        road.local_transform.p = Vec3::X * x;
        world.attach_articulation_shape(link, road).unwrap();
        wheels.push(crate::WheelDesc3d::new(Vec3::X * x));
    }
    let mut car =
        VehicleController3d::register(&mut world, 1, chassis, VehicleDesc3d::new(wheels)).unwrap();
    car.prepare_step(&mut world, 1. / 60., Default::default())
        .unwrap();
    let block = world
        .user_constraint_mut::<VehicleConstraint<Vec3>>(car.constraint_id())
        .unwrap();
    for m in [
        block.frame.links[0].unwrap().inverse,
        block.frame.links[1].unwrap().inverse,
        block.pairs[0].cross,
    ] {
        assert!(m[1][1] > 0. && m[1][1] < 1e-20 && m[5][5] > 0.);
        assert!(m[1][5] * m[1][5] <= m[1][1] * m[5][5] * (1. + 1e-6));
    }
    let codec = crate::state::FrameCodec::new(car.config, &car.desc, block.frame.controls);
    let mut bytes = Vec::new();
    codec.visit(&block.frame, |x| bytes.extend_from_slice(&x.to_le_bytes()));
    let decoded = codec.decode(&bytes).unwrap();
    assert!(decoded.links.iter().all(Option::is_none));
    assert_eq!(decoded.checkpoint(), block.frame.checkpoint());
}

#[test]
fn prepared_checkpoint_rejects_mismatched_ground_owner_atomically() {
    let (mut world, mut car) = prepared_car();
    let original = car.frame(&world).unwrap().clone();
    let mut invalid = Frame::from_checkpoint(&original.checkpoint());
    invalid.wheels[0].contact_body = Some(car.chassis());
    assert!(car.prepare_checkpoint(&mut world, invalid, false).is_err());
    assert_eq!(car.frame(&world).unwrap(), &original);
    let mut rebuilt = Frame::from_checkpoint(&original.checkpoint());
    rebuilt.setup.chassis.angular.xx = f32::NAN;
    car.prepare_checkpoint(&mut world, rebuilt, false).unwrap();
    assert_eq!(car.frame(&world).unwrap(), &original);
}
