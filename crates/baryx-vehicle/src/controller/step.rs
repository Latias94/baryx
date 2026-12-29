//! A single transactional path for shared-world preparation and full ticks.
use super::model::Drive;
use super::*;
mod chassis;
mod contacts;
use chassis::*;
use contacts::*;

// FnOnce callbacks borrow caller storage. Their typed pre-step edit runs before
// conversion to a drive command, so all three models retain their native inputs.
pub(super) struct ClosureHooks<C, S> {
    collide: Option<C>,
    solved: Option<S>,
}
impl<C, S> ClosureHooks<C, S> {
    pub(super) fn new(collide: C, solved: S) -> Self {
        Self {
            collide: Some(collide),
            solved: Some(solved),
        }
    }
}
impl<P: WorldPos3, C, S> VehicleStepHooks<P> for ClosureHooks<C, S>
where
    C: FnOnce(&[WheelState3d<P>], &mut [[f32; 2]]),
    S: FnOnce(&[WheelState3d<P>]),
{
    fn post_collide(&mut self, ctx: &mut VehicleHookContext<'_, P>) {
        if let Some(call) = self.collide.take() {
            call(ctx.wheels, ctx.grip_scales);
        }
    }
    fn post_step(&mut self, ctx: &mut VehicleHookContext<'_, P>) {
        if let Some(call) = self.solved.take() {
            call(ctx.wheels);
        }
    }
}

impl<P: WorldPos3 + 'static> VehicleCore<P> {
    // A current-tick checkpoint has already advanced the drivetrain and submitted
    // host loads. Only rebuild solver data from the durable contact witnesses.
    pub(super) fn prepare_working_checkpoint(
        &mut self,
        world: &mut World3dCore<P>,
        wake: bool,
    ) -> Result {
        let _fp = DeterministicFpGuard::enter();
        let frame = &mut *self.contacts.working_frame;
        let pairs = &mut self.contacts.pairs;
        pairs.clear();
        if frame.prepared_tick == Some(world.step_index()) {
            let dt = frame.drive.dt;
            let pose = world
                .body_transform(self.chassis)
                .ok_or(PhysicsError::InvalidHandle)?;
            let (mass, com) = check_mobility(world, self.chassis, pose.p)?;
            setup_chassis(world, self.chassis, pose, &self.desc, mass, frame)?;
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
                // A host can remove a support between probing and island assembly.
                // A surviving shape must still belong to the recorded owner.
                let target = if let Some(owner) = world.shape_owner(shape) {
                    require(owner != self.chassis && w.contact_body == Some(owner))?;
                    world.resolve_query_target(shape)
                } else {
                    None
                };
                match target {
                    Some(ResolvedQueryTarget3d::Rigid { body, .. })
                        if world.is_body_enabled(body) == Some(true) =>
                    {
                        require(w.contact_body == Some(body))?;
                    }
                    Some(ResolvedQueryTarget3d::ArticulationLink { link, .. }) => {
                        ids[i] = Some(link)
                    }
                    _ => {
                        let h = frame.history[i];
                        frame.detach(i, d.suspension.max_length, h.brake, h.brake_used);
                        continue;
                    }
                }
                frame.corners[i] =
                    patch::contact_corner(d, pose, mass, com, w, frame.history[i].travel)?.0;
            }
            sample_links(world, frame, &ids, pairs)?;
            let stage = HookStage {
                chassis: self.chassis,
                desc: &self.desc,
                dt,
                pre_drive_omega: frame.history.map(|h| h.initial_spin),
            };
            stage.refresh_contacts(world, pose, frame, false)?;
            apply_tire_callback(self.tire_force_callback.as_deref(), &self.desc, frame, dt)?;
            validate_frame_finiteness(frame, self.desc.wheels.len(), dt)?;
        }
        let block = VehicleConstraint::<P>::edit_state(world, self.constraint_id, wake)?;
        (*block.frame).clone_from(frame);
        block.pairs.clone_from(pairs);
        Ok(())
    }

    #[cfg(test)]
    pub(super) fn prepare_checkpoint(
        &mut self,
        world: &mut World3dCore<P>,
        frame: Frame<P>,
        wake: bool,
    ) -> Result {
        (*self.contacts.working_frame).clone_from(&frame);
        self.prepare_working_checkpoint(world, wake)
    }

    pub(super) fn advance_tick(
        &mut self,
        world: &mut World3dCore<P>,
        dt: f32,
        drive: Drive<'_>,
        scheduler: Option<&dyn TaskScheduler>,
        mut hooks: Option<&mut dyn VehicleStepHooks<P>>,
    ) -> Result {
        let _fp = DeterministicFpGuard::enter();
        finite(dt.is_finite())?;
        require((1.0e-8..=1.0e3).contains(&dt))?;
        let live_src = load_constraint_frame(world, self.constraint_id)?;
        (*self.contacts.previous_frame).clone_from(live_src);
        self.contacts
            .previous_frame
            .retain_supports(&self.desc, |id| patch::live_link_pose(world, id).is_some());
        self.contacts
            .working_frame
            .clone_from(&self.contacts.previous_frame);
        let mut drivetrain = load_constraint_drive(world, self.constraint_id)?;
        let tick = world.step_index();
        if self.contacts.working_frame.prepared_tick == Some(tick) {
            require(
                scheduler.is_none()
                    && !self.contacts.working_frame.setup.ready
                    && self.contacts.working_frame.drive.dt == dt,
            )?;
            return self.prepare_working_checkpoint(world, false);
        }
        let previous = &*self.contacts.previous_frame;
        let frame = &mut *self.contacts.working_frame;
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
        let drive = drive.validated(&self.desc, input)?;
        let desc = &self.desc;
        let vertical = setup_chassis(world, self.chassis, pose, &self.desc, mass, frame)?;
        frame.drive.dt = dt;
        let (car_input, grip, active) = drive.begin(desc, &mut drivetrain, frame)?;

        let probes = &self.contacts.probes;
        let sweep = &mut self.contacts.sweep;
        let pairs = &mut self.contacts.pairs;
        let hook_wheels = &mut self.contacts.hook_wheels;
        let friction_combiner = self.friction_combiner.as_deref();
        world.try_core_transaction(&mut self.checkpoint, |world| {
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
                    ..QueryFilter3d::ALL
                }
                .exclude_bodies(&previous.excluded),
            };
            let mut wake =
                active || frame.controls != previous.controls || pre_wrenches.is_nonzero();
            let mut link_ids = [None; MAX_WHEELS];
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
                    *hit = probes[i].locate(&context, desc.wheels[i], &frame.wheels[i], sweep)?;
                }
                bike.balance(&context, frame, bike_hits)?;
            }
            for (i, (&d, probe)) in desc.wheels.iter().zip(probes).enumerate() {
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
                    probe.locate(&context, d, w, sweep)?
                };

                frame.history[i] = crate::state::WheelHistory {
                    initial_spin: pre_drive_omega[i],
                    ..Default::default()
                };
                let (mut c, ext, patch_v) =
                    Probe::sample(&context, d, w, hit, &mut frame.history[i])?;
                let patch_v = patch_v.flush_subnormal();
                frame.history[i].patch_velocity = patch_v;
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
                w.world_wheel_transform = patch::mesh_pose(pose, d, w)?;
                w.suspension_force = max_zero_f32(c.load);
            }
            if let Some(input) = car_input {
                advance_after_probes(desc, frame, previous, input, &mut drivetrain, None)?;
                wake |= frame.drive.drive_active > 0.;
            }
            estimate_bar_loads(desc, frame);
            if let Drive::Motorcycle(bike, _) = drive {
                let supported = has_damped_support(&query, self.chassis, pose, desc, frame)?;
                bike.filter(frame, dt, supported);
            }

            sample_links(world, frame, &link_ids, pairs)?;
            let mut collide_wrenches = Wrenches::default();
            if let Some(hook) = hooks.as_deref_mut() {
                contact_samples_into(desc, frame, previous, hook_wheels);
                (_, collide_wrenches) = hook_stage.call(
                    world,
                    pose,
                    frame.drivetrain,
                    input,
                    &hook_wheels[..n],
                    &mut controls,
                    |ctx| hook.post_collide(ctx),
                )?;
            }
            for (wheel, scale) in frame.wheels[..n].iter_mut().zip(controls.grip) {
                for (grip, scale) in wheel.grip.iter_mut().zip(scale) {
                    finite(scale.is_finite())?;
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
                        frame,
                        previous,
                        car_input,
                        &mut drivetrain,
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
                hook_stage.refresh_contacts(world, pose, frame, true)?;
            }

            apply_tire_callback(self.tire_force_callback.as_deref(), desc, frame, dt)?;
            // In split stepping the final hook can still change this solve. Compute
            // drag and other assists once, after its velocity edits are visible.
            if scheduler.is_none()
                && let Some(hook) = hooks.as_deref_mut()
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
                    hook_stage.refresh_contacts(world, pose, frame, true)?;
                    apply_tire_callback(self.tire_force_callback.as_deref(), desc, frame, dt)?;
                }
            }
            wake |= contact_controls_changed(frame, previous, n);
            let (assists, assist_wake) =
                compute_chassis_assists(world, self.chassis, pose, vertical, desc, frame, input)?;
            assists.apply(world, self.chassis)?;
            frame.prepared_tick = Some(tick);
            hook_stage.commit_prepared(
                world,
                self.constraint_id,
                pose,
                frame,
                wake || assist_wake,
                pairs,
            )?;

            let Some(scheduler) = scheduler else {
                return Ok(());
            };
            let staged_parked = hooks.is_some() && world.is_body_awake(self.chassis) == Some(false);
            world.step_with_scheduler(dt, scheduler)?;
            // A tree can fail after the solver's initial live-link synchronization.
            if !world.events().quarantined.is_empty() {
                retire_failed_supports(world, self.constraint_id)?;
            }
            let final_pose = if staged_parked && world.is_body_awake(self.chassis) == Some(false) {
                world
                    .body_transform(self.chassis)
                    .ok_or(PhysicsError::InvalidHandle)?
            } else {
                refresh_meshes(world, self.constraint_id, self.chassis, desc, frame)?
            };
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
                    wake_supports(world, frame, n)?;
                    store_constraint_frame(world, self.constraint_id, frame)?;
                    world.wake_body(self.chassis)?;
                }
                loads.apply(world, self.chassis)?;
            }
            Ok(())
        })
    }
}

pub(super) fn retire_failed_supports<P: WorldPos3 + 'static>(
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
            self.refresh_contacts(world, pose, frame, false)?;
        }
        validate_frame_finiteness(frame, n, self.dt)?;
        let block = VehicleConstraint::<P>::edit_state(world, id, activate)?;
        (*block.frame).clone_from(frame);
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
    (*VehicleConstraint::<P>::edit_state(world, id, false)?.frame).clone_from(frame);
    Ok(pose)
}

pub(super) fn load_constraint_frame<P: WorldPos3 + 'static>(
    world: &World3dCore<P>,
    id: baryx_3d::UserConstraintId,
) -> Result<&Frame<P>> {
    world
        .user_constraint::<VehicleConstraint<P>>(id)
        .map(|c| &*c.frame)
        .ok_or(PhysicsError::InvalidHandle)
}
pub(super) fn store_constraint_frame<P: WorldPos3 + 'static>(
    world: &mut World3dCore<P>,
    id: baryx_3d::UserConstraintId,
    frame: &Frame<P>,
) -> Result {
    let block = VehicleConstraint::<P>::edit_state(world, id, true)?;
    if frame.links.iter().all(Option::is_none) {
        block.pairs.clear();
    }
    (*block.frame).clone_from(frame);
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

pub(super) fn check_mobility<P: WorldPos3>(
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
